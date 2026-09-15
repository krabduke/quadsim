#!/usr/bin/env python3
"""Quadcopter rotational dynamics and PID tuning, simulated.

Tuning a quad on the bench means guessing, flying, looking at a log, and
guessing again. Each cycle costs a battery and sometimes an airframe. This
puts the same loop in software: a rigid-body model, a motor model with real
lag, the mixer, and the PID controller, stepped at the rate a flight controller
actually runs at.

The model is deliberately rotation-only. Position control is a separate outer
loop, and the thing that actually bites during tuning -- oscillation, prop
wash recovery, motor saturation -- all lives in the rate loop.

What it does model, because leaving any of them out makes tuning advice wrong:

    Motor lag         A motor cannot change thrust instantly. First-order lag
                      with a time constant is what turns a high D gain from
                      "crisp" into "oscillating".
    Saturation        Motors clamp to [0, 1]. A controller that assumes it can
                      always get the torque it asked for behaves very
                      differently from one that cannot.
    Gyroscopic coupling  A spinning body with unequal inertias couples its
                      axes. Yaw during a fast roll is not independent.
    Sensor noise      Gyros are noisy, and D-term gain multiplies that noise.
                      Without it, filtering looks free.
"""
from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass, field

# Quad X mixer. Rows are motors, columns are (roll, pitch, yaw) demand.
# Motor order: front-right, front-left, rear-left, rear-right.
# Roll right lifts the left side; pitch up lifts the rear; yaw right increases
# the counter-clockwise pair, because prop torque reacts against the airframe.
MIXER = (
    (-1.0, -1.0, +1.0),   # front-right, spins CCW
    (+1.0, -1.0, -1.0),   # front-left,  spins CW
    (+1.0, +1.0, +1.0),   # rear-left,   spins CCW
    (-1.0, +1.0, -1.0),   # rear-right,  spins CW
)


@dataclass
class Airframe:
    """Physical properties. Defaults are a 5-inch freestyle quad."""

    inertia: tuple[float, float, float] = (0.0080, 0.0080, 0.0150)  # kg m^2
    arm_length: float = 0.115          # m, motor to centre of mass
    max_thrust_per_motor: float = 9.5  # N
    motor_time_constant: float = 0.025  # s, thrust step to 63%
    torque_to_thrust: float = 0.016    # m, yaw torque per newton of thrust
    battery_sag: float = 0.0           # fraction of max thrust lost at full throttle

    def __post_init__(self) -> None:
        if any(i <= 0 for i in self.inertia):
            raise ValueError("inertia must be positive on every axis")
        if self.motor_time_constant <= 0:
            raise ValueError("motor time constant must be positive")
        if not 0.0 <= self.battery_sag < 1.0:
            raise ValueError("battery sag must be in [0, 1)")

    def pack_scale(self, mean_command: float) -> float:
        """Available thrust relative to a fresh pack, given how hard it is working.

        A pack sags under load, so the harder the motors run the less headroom
        is left. It is why a tune that feels crisp on a fresh battery feels soft
        and starts oscillating as the pack drains, and why that shows up exactly
        when the mixer is already close to clamping.
        """
        return 1.0 - self.battery_sag * max(0.0, min(1.0, mean_command))


@dataclass
class PIDGains:
    p: float = 0.0
    i: float = 0.0
    d: float = 0.0
    feedforward: float = 0.0


@dataclass
class Tune:
    roll: PIDGains = field(default_factory=PIDGains)
    pitch: PIDGains = field(default_factory=PIDGains)
    yaw: PIDGains = field(default_factory=PIDGains)
    d_cutoff_hz: float = 90.0       # low-pass on the derivative term
    gyro_cutoff_hz: float = 150.0   # low-pass on the gyro signal itself
    integral_limit: float = 0.35    # anti-windup clamp, in output units

    def axis(self, i: int) -> PIDGains:
        return (self.roll, self.pitch, self.yaw)[i]


class LowPass:
    """One-pole low-pass filter.

    Every real flight controller has several of these and they are the main
    reason a tune that looks good in theory oscillates in practice: each filter
    adds phase lag, and phase lag is what turns damping into excitation.
    """

    def __init__(self, cutoff_hz: float, dt: float) -> None:
        if cutoff_hz <= 0:
            self.alpha = 1.0            # disabled
        else:
            rc = 1.0 / (2 * math.pi * cutoff_hz)
            self.alpha = dt / (rc + dt)
        self.state = 0.0
        self.primed = False

    def __call__(self, value: float) -> float:
        if not self.primed:
            self.state = value
            self.primed = True
            return value
        self.state += self.alpha * (value - self.state)
        return self.state


class AxisController:
    """PID for one rotational axis.

    Two details that separate a working controller from a textbook one:

    The derivative is taken on the *measurement*, not the error. Differentiating
    the error makes the D term spike every time the setpoint moves -- derivative
    kick -- which on a quad is felt as a jolt on every stick input.

    The integrator stops accumulating while the output is saturated. Otherwise
    it winds up during a manoeuvre the quad physically cannot perform, and then
    has to unwind before the controller responds to anything, which reads as a
    long delay after a hard input.
    """

    def __init__(self, gains: PIDGains, dt: float, d_cutoff_hz: float,
                 integral_limit: float) -> None:
        self.gains = gains
        self.dt = dt
        self.integral = 0.0
        self.previous_measurement = 0.0
        self.d_filter = LowPass(d_cutoff_hz, dt)
        self.integral_limit = integral_limit
        self.primed = False

    def update(self, setpoint: float, measurement: float, saturated: bool = False) -> float:
        error = setpoint - measurement

        if not saturated:
            self.integral += error * self.dt * self.gains.i
            self.integral = max(-self.integral_limit,
                                min(self.integral_limit, self.integral))

        if not self.primed:
            derivative = 0.0
            self.primed = True
        else:
            derivative = -(measurement - self.previous_measurement) / self.dt
        self.previous_measurement = measurement
        derivative = self.d_filter(derivative)

        return (self.gains.p * error
                + self.integral
                + self.gains.d * derivative
                + self.gains.feedforward * setpoint)

    def reset(self) -> None:
        self.integral = 0.0
        self.primed = False


@dataclass
class State:
    """Angular velocity in rad/s and attitude in radians, body frame."""

    rates: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angles: tuple[float, float, float] = (0.0, 0.0, 0.0)
    motor_thrusts: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def mix(throttle: float, demands: tuple[float, float, float]) -> tuple[float, ...]:
    """Turn a throttle and three torque demands into four motor commands.

    Commands are clamped to [0, 1]. Clamping is not a detail: it is the
    nonlinearity that makes an aggressive tune behave differently at high
    throttle than on the bench.
    """
    roll, pitch, yaw = demands
    raw = [throttle + m[0] * roll + m[1] * pitch + m[2] * yaw for m in MIXER]
    return tuple(max(0.0, min(1.0, value)) for value in raw)


def is_saturated(throttle: float, demands: tuple[float, float, float]) -> bool:
    roll, pitch, yaw = demands
    raw = [throttle + m[0] * roll + m[1] * pitch + m[2] * yaw for m in MIXER]
    return any(value < 0.0 or value > 1.0 for value in raw)


def torques(thrusts: tuple[float, ...], frame: Airframe,
            pack_factor: float = 1.0) -> tuple[float, float, float]:
    """Body torques produced by four motor thrusts, in newton metres.

    `pack_factor` scales the thrust the pack can actually supply, which is 1.0
    on a fresh battery and falls as the motors load it.
    """
    roll = pitch = yaw = 0.0
    for thrust, (r, p, y) in zip(thrusts, MIXER):
        force = thrust * frame.max_thrust_per_motor * pack_factor
        roll += r * force * frame.arm_length
        pitch += p * force * frame.arm_length
        yaw += y * force * frame.torque_to_thrust
    return roll, pitch, yaw


def angular_acceleration(rates: tuple[float, float, float],
                         torque: tuple[float, float, float],
                         frame: Airframe) -> tuple[float, float, float]:
    """Euler's equations for a rigid body rotating about its principal axes.

        I_x * wx_dot = tau_x + (I_y - I_z) * wy * wz

    The cross term is gyroscopic coupling. Drop it and the axes look
    independent, which is exactly the assumption that fails during a fast roll.
    """
    ix, iy, iz = frame.inertia
    wx, wy, wz = rates
    tx, ty, tz = torque
    return (
        (tx + (iy - iz) * wy * wz) / ix,
        (ty + (iz - ix) * wz * wx) / iy,
        (tz + (ix - iy) * wx * wy) / iz,
    )


@dataclass
class Trace:
    """Everything recorded during a run, one entry per simulation step."""

    time: list[float] = field(default_factory=list)
    setpoint: list[float] = field(default_factory=list)
    rate: list[float] = field(default_factory=list)
    output: list[float] = field(default_factory=list)
    motors: list[tuple[float, ...]] = field(default_factory=list)
    saturated: list[bool] = field(default_factory=list)

    @property
    def dt(self) -> float:
        return self.time[1] - self.time[0] if len(self.time) > 1 else 0.0

    def saturation_fraction(self) -> float:
        """Share of steps where the mixer had to clamp.

        Read from the mixer rather than the motor thrusts: thrust approaches
        its limit asymptotically through the lag filter and never reaches it,
        so testing the thrust would report saturation as never happening.
        """
        if not self.saturated:
            return 0.0
        return sum(self.saturated) / len(self.saturated)


class Simulator:
    def __init__(self, frame: Airframe | None = None, tune: Tune | None = None,
                 dt: float = 1 / 8000, gyro_noise: float = 0.0,
                 seed: int | None = 1) -> None:
        self.frame = frame or Airframe()
        self.tune = tune or Tune()
        self.dt = dt
        self.gyro_noise = gyro_noise
        self.rng = random.Random(seed)

        self.controllers = [
            AxisController(self.tune.axis(i), dt, self.tune.d_cutoff_hz,
                           self.tune.integral_limit)
            for i in range(3)
        ]
        self.gyro_filters = [LowPass(self.tune.gyro_cutoff_hz, dt) for _ in range(3)]
        self.state = State()
        self._saturated = False
        self._last_demands = (0.0, 0.0, 0.0)

    def step(self, setpoints: tuple[float, float, float], throttle: float = 0.5,
             disturbance: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        # Sense: noisy, filtered gyro rather than the true state.
        measured = tuple(
            self.gyro_filters[i](self.state.rates[i]
                                 + self.rng.gauss(0, self.gyro_noise))
            for i in range(3)
        )

        # Anti-windup uses the *previous* step's saturation state. Computing
        # the output, noticing it saturates, and recomputing would advance the
        # derivative filter twice per step and corrupt the D term -- and a real
        # flight controller cannot see the current output before producing it
        # either.
        demands = tuple(
            self.controllers[i].update(setpoints[i], measured[i],
                                       saturated=self._saturated)
            for i in range(3)
        )
        self._saturated = is_saturated(throttle, demands)
        commands = mix(throttle, demands)

        # Motors respond with first-order lag rather than instantly.
        alpha = self.dt / (self.frame.motor_time_constant + self.dt)
        thrusts = tuple(
            current + alpha * (target - current)
            for current, target in zip(self.state.motor_thrusts, commands)
        )

        torque = torques(thrusts, self.frame,
                         self.frame.pack_scale(sum(commands) / len(commands)))
        torque = tuple(t + d for t, d in zip(torque, disturbance))
        accel = angular_acceleration(self.state.rates, torque, self.frame)

        rates = tuple(r + a * self.dt for r, a in zip(self.state.rates, accel))
        angles = tuple(a + r * self.dt for a, r in zip(self.state.angles, rates))
        self.state = State(rates, angles, thrusts)
        self._last_demands = demands

    def run_step_input(self, axis: int = 0, target_deg_s: float = 300.0,
                       duration: float = 0.5, throttle: float = 0.5,
                       settle: float = 0.05, disturbance_nm: float = 0.0) -> Trace:
        """Hold zero, then command a step. The standard way to judge a tune.

        `disturbance_nm` applies a constant unmodelled torque on the axis -- a
        bent arm, an offset centre of mass, a steady crosswind. It is the only
        condition under which the integral term earns its place, because
        without it a rate loop with no damping reaches its target on P alone.
        """
        target = math.radians(target_deg_s)
        trace = Trace()
        steps = int(duration / self.dt)
        settle_steps = int(settle / self.dt)
        disturbance = [0.0, 0.0, 0.0]
        disturbance[axis] = disturbance_nm

        for i in range(steps):
            active = i >= settle_steps
            setpoints = [0.0, 0.0, 0.0]
            setpoints[axis] = target if active else 0.0

            self.step(tuple(setpoints), throttle, tuple(disturbance))

            trace.time.append(i * self.dt - settle)
            trace.setpoint.append(math.degrees(setpoints[axis]))
            trace.rate.append(math.degrees(self.state.rates[axis]))
            trace.output.append(self._last_demands[axis])
            trace.motors.append(self.state.motor_thrusts)
            trace.saturated.append(self._saturated)

        return trace


@dataclass
class StepResponse:
    """The four numbers that describe a tune, extracted from a step response."""

    rise_time_ms: float          # 10% to 90% of target
    overshoot_pct: float         # peak above target
    settling_time_ms: float      # last excursion outside +/- 5%
    steady_state_error_pct: float
    oscillation_count: int       # sign changes in the error after the peak
    saturation_pct: float

    @property
    def stable(self) -> bool:
        return (self.overshoot_pct < 30
                and self.oscillation_count <= 4
                and math.isfinite(self.settling_time_ms))

    def describe(self) -> str:
        return (f"rise {self.rise_time_ms:>6.1f}ms   "
                f"overshoot {self.overshoot_pct:>5.1f}%   "
                f"settle {self.settling_time_ms:>7.1f}ms   "
                f"error {self.steady_state_error_pct:>5.1f}%   "
                f"osc {self.oscillation_count:>2}   "
                f"sat {self.saturation_pct:>4.0f}%")


def analyse(trace: Trace, tolerance: float = 0.05) -> StepResponse:
    """Reduce a step response to comparable numbers."""
    active = [i for i, t in enumerate(trace.time) if t >= 0]
    if not active:
        raise ValueError("trace contains no post-step samples")

    target = trace.setpoint[active[0]]
    if target == 0:
        raise ValueError("step target is zero; nothing to measure")

    times = [trace.time[i] for i in active]
    rates = [trace.rate[i] for i in active]

    # Rise time: first crossing of 10%, then first crossing of 90%.
    t10 = t90 = None
    for t, r in zip(times, rates):
        if t10 is None and r >= 0.1 * target:
            t10 = t
        if t90 is None and r >= 0.9 * target:
            t90 = t
            break
    rise = (t90 - t10) * 1000 if t10 is not None and t90 is not None else float("inf")

    peak = max(rates) if target > 0 else min(rates)
    overshoot = max(0.0, (peak - target) / target * 100)

    # Settling: the last moment the response was outside the tolerance band.
    band = abs(target) * tolerance
    settling = float("inf")
    for t, r in zip(reversed(times), reversed(rates)):
        if abs(r - target) > band:
            settling = t * 1000
            break
    else:
        settling = 0.0

    tail = rates[-max(1, len(rates) // 10):]
    steady = sum(tail) / len(tail)
    steady_error = (target - steady) / target * 100

    # Oscillation: sign changes in the error after the first peak, counting
    # only excursions bigger than the settling band. Without that floor this
    # counts numerical fuzz around zero and reports a settled tune as ringing.
    peak_index = rates.index(peak)
    errors = [target - r for r in rates[peak_index:]]
    floor = abs(target) * tolerance
    crossings = 0
    sign = 0
    excursion = 0.0
    for error in errors:
        current = 1 if error > 0 else (-1 if error < 0 else 0)
        if current == 0:
            continue
        if sign == 0:
            sign = current
            excursion = abs(error)
            continue
        if current == sign:
            excursion = max(excursion, abs(error))
        else:
            if excursion > floor:
                crossings += 1
            sign = current
            excursion = abs(error)

    return StepResponse(rise, overshoot, settling, steady_error,
                        crossings, trace.saturation_fraction() * 100)


def sparkline(trace: Trace, width: int = 72, height: int = 11) -> str:
    """A text plot of the step response, so the shape is visible at a glance."""
    rates = trace.rate
    target = max(trace.setpoint)
    if not rates:
        return ""

    lo = min(min(rates), 0.0)
    hi = max(max(rates), target) * 1.05 or 1.0
    span = (hi - lo) or 1.0

    bucket = max(1, len(rates) // width)
    sampled = [rates[i] for i in range(0, len(rates), bucket)][:width]

    grid = [[" "] * len(sampled) for _ in range(height)]
    target_row = height - 1 - int((target - lo) / span * (height - 1))
    for x in range(len(sampled)):
        grid[max(0, min(height - 1, target_row))][x] = "-"
    for x, value in enumerate(sampled):
        row = height - 1 - int((value - lo) / span * (height - 1))
        grid[max(0, min(height - 1, row))][x] = "#"

    lines = []
    for i, row in enumerate(grid):
        value = hi - (i / (height - 1)) * span
        lines.append(f"  {value:>7.0f} |{''.join(row)}")
    lines.append(f"  {'':>7} +{'-' * len(sampled)}")
    lines.append(f"  {'':>7}  0{' ' * (len(sampled) - 8)}{trace.time[-1] * 1000:.0f}ms")
    return "\n".join(lines)


def _tune(p: float, i: float, d: float) -> Tune:
    """Same gains on roll and pitch, a fixed sensible yaw tune."""
    return Tune(PIDGains(p, i, d), PIDGains(p, i, d), PIDGains(0.110, 1.40, 0.0))


# Each preset exists to demonstrate one thing, and the numbers below were
# chosen by sweeping rather than by guessing -- an earlier set was named
# "sluggish" while overshooting 39%, which taught nothing.
TUNES = {
    "sluggish":   _tune(0.050, 0.30, 0.0040),   # slow, but it gets there
    "balanced":   _tune(0.140, 0.80, 0.0025),   # a reasonable place to start
    "aggressive": _tune(0.250, 1.20, 0.0030),   # fast and still damped
    "too much P": _tune(1.800, 0.80, 0.0008),   # rings, and keeps ringing
    "no D":       _tune(0.250, 1.20, 0.0000),   # overshoots and oscillates
    "no I":       _tune(0.250, 0.00, 0.0030),   # fine here, fails under load
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Quadcopter rate-loop simulator.")
    ap.add_argument("--tune", choices=sorted(TUNES), default=None)
    ap.add_argument("--target", type=float, default=400.0, help="step target, deg/s")
    ap.add_argument("--noise", type=float, default=0.0, help="gyro noise, rad/s RMS")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--disturbance", type=float, default=0.0,
                    help="constant torque on the axis, Nm (a bent arm or a crosswind)")
    args = ap.parse_args()

    names = [args.tune] if args.tune else list(TUNES)

    print(f"\n  step to {args.target:.0f} deg/s on roll, "
          f"5-inch airframe, 8kHz loop"
          + (f", gyro noise {args.noise} rad/s" if args.noise else "") + "\n")

    for name in names:
        sim = Simulator(tune=TUNES[name], gyro_noise=args.noise)
        trace = sim.run_step_input(axis=0, target_deg_s=args.target, duration=0.7,
                                   disturbance_nm=args.disturbance)
        response = analyse(trace)
        flag = "" if response.stable else "   <-- unstable"
        print(f"  {name:<12} {response.describe()}{flag}")
        if args.plot or args.tune:
            print()
            print(sparkline(trace))
            print()

    if args.tune:
        return

    if args.disturbance:
        print(f"\n  Under a constant {args.disturbance} Nm torque, the tune with no I")
        print("  never closes the gap: proportional control needs an error to")
        print("  produce an output, so the error is what remains.\n")
    else:
        print("\n  'no D' against 'aggressive' is the row worth reading: identical P")
        print("  and I, the rise time barely moves, and the overshoot roughly")
        print("  quintuples. Try --disturbance 0.6 to see what I is for.\n")


if __name__ == "__main__":
    main()
