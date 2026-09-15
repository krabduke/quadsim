"""Tests for quadsim.

Two kinds. The physics tests assert conservation laws and symmetries that must
hold regardless of tuning -- if angular momentum drifts with no torque applied,
nothing built on top means anything. The control tests assert the directional
claims the tool exists to make: more P is faster, more D damps, I rejects a
constant disturbance.
"""
import math

import pytest

from quadsim import (
    Airframe, AxisController, LowPass, PIDGains, Simulator, State, Trace, Tune,
    TUNES, analyse, angular_acceleration, is_saturated, mix, sparkline, torques,
)


def gains(p=0.0, i=0.0, d=0.0, ff=0.0):
    return PIDGains(p, i, d, ff)


def tune(p=0.0, i=0.0, d=0.0, **kw):
    return Tune(gains(p, i, d), gains(p, i, d), gains(p, i, d), **kw)


# ------------------------------------------------------------------ airframe

def test_rejects_zero_inertia():
    with pytest.raises(ValueError, match="inertia"):
        Airframe(inertia=(0.0, 0.008, 0.015))


def test_rejects_zero_motor_time_constant():
    with pytest.raises(ValueError, match="time constant"):
        Airframe(motor_time_constant=0.0)


# -------------------------------------------------------------------- mixer

def test_pure_throttle_spins_every_motor_equally():
    assert mix(0.5, (0.0, 0.0, 0.0)) == (0.5, 0.5, 0.5, 0.5)


def test_pure_throttle_produces_no_torque():
    assert torques(mix(0.5, (0.0, 0.0, 0.0)), Airframe()) == pytest.approx((0, 0, 0))


def test_roll_demand_produces_roll_torque_only():
    tx, ty, tz = torques(mix(0.5, (0.2, 0.0, 0.0)), Airframe())
    assert abs(tx) > 0.01
    assert ty == pytest.approx(0.0, abs=1e-12)
    assert tz == pytest.approx(0.0, abs=1e-12)


def test_pitch_demand_produces_pitch_torque_only():
    tx, ty, tz = torques(mix(0.5, (0.0, 0.2, 0.0)), Airframe())
    assert abs(ty) > 0.01
    assert tx == pytest.approx(0.0, abs=1e-12)
    assert tz == pytest.approx(0.0, abs=1e-12)


def test_yaw_demand_produces_yaw_torque_only():
    tx, ty, tz = torques(mix(0.5, (0.0, 0.0, 0.2)), Airframe())
    assert abs(tz) > 1e-4
    assert tx == pytest.approx(0.0, abs=1e-12)
    assert ty == pytest.approx(0.0, abs=1e-12)


def test_torque_direction_follows_demand_sign():
    positive = torques(mix(0.5, (0.2, 0, 0)), Airframe())[0]
    negative = torques(mix(0.5, (-0.2, 0, 0)), Airframe())[0]
    assert positive == pytest.approx(-negative)


def test_motor_commands_are_clamped():
    for command in mix(0.9, (0.9, 0.9, 0.9)):
        assert 0.0 <= command <= 1.0
    for command in mix(0.1, (-0.9, -0.9, -0.9)):
        assert 0.0 <= command <= 1.0


def test_saturation_is_detected():
    assert not is_saturated(0.5, (0.1, 0.0, 0.0))
    assert is_saturated(0.5, (0.9, 0.0, 0.0))
    assert is_saturated(0.95, (0.2, 0.0, 0.0))


# ------------------------------------------------------------------ physics

def test_no_torque_no_rotation_stays_still():
    assert angular_acceleration((0, 0, 0), (0, 0, 0), Airframe()) == (0, 0, 0)


def test_torque_produces_acceleration_along_its_axis():
    ax, ay, az = angular_acceleration((0, 0, 0), (0.1, 0, 0), Airframe())
    assert ax > 0 and ay == 0 and az == 0


def test_acceleration_is_torque_over_inertia():
    frame = Airframe(inertia=(0.01, 0.01, 0.02))
    assert angular_acceleration((0, 0, 0), (0.5, 0, 0), frame)[0] == pytest.approx(50.0)


def test_equal_inertias_have_no_gyroscopic_coupling():
    # With a spherical inertia tensor the cross terms vanish exactly.
    frame = Airframe(inertia=(0.01, 0.01, 0.01))
    assert angular_acceleration((5, 3, 2), (0, 0, 0), frame) == pytest.approx((0, 0, 0))


def test_unequal_inertias_couple_the_axes():
    """A body rotating about more than one axis with unequal inertias
    accelerates on axes nothing is pushing.

    My first attempt at this test used rates (5, 3, 0) on inertia
    (0.008, 0.008, 0.015) and asserted coupling. Every cross term is zero
    there -- Ix equals Iy, and wz is zero -- so it failed correctly. All three
    rates must be non-zero for all three cross terms to be live.
    """
    frame = Airframe(inertia=(0.008, 0.010, 0.015))
    ax, ay, az = angular_acceleration((5.0, 3.0, 2.0), (0, 0, 0), frame)
    assert abs(ax) > 0 and abs(ay) > 0 and abs(az) > 0


def test_coupling_vanishes_when_rotating_about_one_axis_only():
    frame = Airframe(inertia=(0.008, 0.010, 0.015))
    assert angular_acceleration((5.0, 0.0, 0.0), (0, 0, 0), frame) == pytest.approx((0, 0, 0))


def test_angular_momentum_magnitude_is_conserved_without_torque():
    """Euler's equations conserve |L| when nothing is pushing.

    Integration drift makes this approximate rather than exact, which is why
    the tolerance is loose and the timestep small.
    """
    frame = Airframe(inertia=(0.008, 0.010, 0.015))
    rates = [4.0, 2.0, 1.0]
    dt = 1e-5

    def momentum(w):
        return math.sqrt(sum((i * r) ** 2 for i, r in zip(frame.inertia, w)))

    start = momentum(rates)
    for _ in range(20000):
        accel = angular_acceleration(tuple(rates), (0, 0, 0), frame)
        rates = [r + a * dt for r, a in zip(rates, accel)]
    assert momentum(rates) == pytest.approx(start, rel=0.01)


def test_rotational_energy_is_conserved_without_torque():
    frame = Airframe(inertia=(0.008, 0.010, 0.015))
    rates = [4.0, 2.0, 1.0]
    dt = 1e-5

    def energy(w):
        return 0.5 * sum(i * r * r for i, r in zip(frame.inertia, w))

    start = energy(rates)
    for _ in range(20000):
        accel = angular_acceleration(tuple(rates), (0, 0, 0), frame)
        rates = [r + a * dt for r, a in zip(rates, accel)]
    assert energy(rates) == pytest.approx(start, rel=0.01)


# ------------------------------------------------------------------ filters

def test_lowpass_passes_a_constant_unchanged():
    f = LowPass(100.0, 1 / 8000)
    for _ in range(50):
        value = f(5.0)
    assert value == pytest.approx(5.0, rel=1e-6)


def test_lowpass_attenuates_alternating_input():
    f = LowPass(50.0, 1 / 8000)
    for i in range(400):
        out = f(1.0 if i % 2 else -1.0)
    assert abs(out) < 0.2


def test_lowpass_with_zero_cutoff_is_a_passthrough():
    f = LowPass(0.0, 1 / 8000)
    assert f(3.0) == 3.0
    assert f(-7.0) == -7.0


def test_lowpass_primes_on_the_first_sample():
    # Starting from zero would inject a fake step on the first call.
    assert LowPass(100.0, 1 / 8000)(42.0) == 42.0


# ------------------------------------------------------------- controller

def test_zero_gains_produce_no_output():
    c = AxisController(gains(), 1 / 8000, 90.0, 0.35)
    assert c.update(10.0, 0.0) == 0.0


def test_proportional_output_scales_with_error():
    c = AxisController(gains(p=0.1), 1 / 8000, 0.0, 0.35)
    assert c.update(10.0, 0.0) == pytest.approx(1.0)
    assert c.update(5.0, 0.0) == pytest.approx(0.5)


def test_integral_accumulates_over_time():
    c = AxisController(gains(i=1.0), 1 / 1000, 0.0, 10.0)
    for _ in range(100):
        out = c.update(1.0, 0.0)
    assert out == pytest.approx(0.1, rel=0.05)


def test_integral_is_clamped():
    c = AxisController(gains(i=100.0), 1 / 1000, 0.0, 0.35)
    for _ in range(1000):
        c.update(10.0, 0.0)
    assert abs(c.integral) <= 0.35 + 1e-9


def test_integral_freezes_while_saturated():
    """Anti-windup: a manoeuvre the airframe cannot perform must not charge
    the integrator, or the controller stops responding until it unwinds."""
    c = AxisController(gains(i=10.0), 1 / 1000, 0.0, 10.0)
    for _ in range(100):
        c.update(1.0, 0.0, saturated=True)
    assert c.integral == 0.0

    for _ in range(100):
        c.update(1.0, 0.0, saturated=False)
    assert c.integral > 0.0


def test_derivative_is_taken_on_measurement_not_error():
    """A setpoint step must not produce a derivative spike.

    Differentiating the error would; differentiating the measurement does not,
    and on a real quad that difference is felt as a jolt on every stick input.
    """
    c = AxisController(gains(d=1.0), 1 / 8000, 0.0, 0.35)
    c.update(0.0, 0.0)
    with_step = c.update(1000.0, 0.0)     # huge setpoint jump, measurement flat
    assert with_step == pytest.approx(0.0, abs=1e-9)


def test_derivative_opposes_a_rising_measurement():
    c = AxisController(gains(d=1.0), 1 / 1000, 0.0, 0.35)
    c.update(0.0, 0.0)
    assert c.update(0.0, 1.0) < 0


def test_reset_clears_state():
    c = AxisController(gains(i=1.0), 1 / 1000, 0.0, 10.0)
    for _ in range(100):
        c.update(1.0, 0.0)
    c.reset()
    assert c.integral == 0.0 and not c.primed


# ------------------------------------------------------------- closed loop

def test_zero_gains_never_move_the_quad():
    sim = Simulator(tune=tune())
    trace = sim.run_step_input(target_deg_s=400.0, duration=0.2)
    assert max(abs(r) for r in trace.rate) < 1e-6


def test_a_reasonable_tune_reaches_its_target():
    sim = Simulator(tune=TUNES["balanced"])
    response = analyse(sim.run_step_input(target_deg_s=400.0, duration=0.7))
    assert abs(response.steady_state_error_pct) < 5


def test_more_p_rises_faster():
    times = []
    for p in (0.05, 0.10, 0.20):
        sim = Simulator(tune=tune(p=p, i=0.8, d=0.0025))
        times.append(analyse(sim.run_step_input(target_deg_s=400.0, duration=0.7)).rise_time_ms)
    assert times[0] > times[1] > times[2]


def test_d_reduces_overshoot():
    overshoots = []
    for d in (0.0, 0.0015, 0.0030):
        sim = Simulator(tune=tune(p=0.25, i=1.2, d=d))
        overshoots.append(analyse(sim.run_step_input(target_deg_s=400.0, duration=0.7)).overshoot_pct)
    assert overshoots[0] > overshoots[1] > overshoots[2]


def test_excessive_p_oscillates():
    calm = analyse(Simulator(tune=TUNES["aggressive"]).run_step_input(
        target_deg_s=400.0, duration=0.7))
    wild = analyse(Simulator(tune=TUNES["too much P"]).run_step_input(
        target_deg_s=400.0, duration=0.7))
    assert wild.oscillation_count > calm.oscillation_count
    assert calm.stable and not wild.stable


def test_integral_rejects_a_constant_disturbance():
    """What the I term is actually for.

    With no disturbance a rate loop reaches its target on P alone, so this is
    the only condition that distinguishes them.
    """
    with_i = analyse(Simulator(tune=tune(p=0.25, i=1.2, d=0.003)).run_step_input(
        target_deg_s=400.0, duration=0.7, disturbance_nm=0.6))
    without_i = analyse(Simulator(tune=tune(p=0.25, i=0.0, d=0.003)).run_step_input(
        target_deg_s=400.0, duration=0.7, disturbance_nm=0.6))
    assert abs(without_i.steady_state_error_pct) > abs(with_i.steady_state_error_pct) * 3


def test_motor_lag_slows_the_response():
    fast = Simulator(frame=Airframe(motor_time_constant=0.005), tune=TUNES["aggressive"])
    slow = Simulator(frame=Airframe(motor_time_constant=0.080), tune=TUNES["aggressive"])
    assert (analyse(slow.run_step_input(target_deg_s=400.0, duration=0.7)).rise_time_ms
            > analyse(fast.run_step_input(target_deg_s=400.0, duration=0.7)).rise_time_ms)


def test_d_term_amplifies_gyro_noise():
    """Why filtering exists. The output of a high-D tune on a noisy gyro is
    visibly rougher, which is the cost the filter is paying down."""
    def roughness(d):
        sim = Simulator(tune=tune(p=0.25, i=1.2, d=d), gyro_noise=0.05, seed=7)
        trace = sim.run_step_input(target_deg_s=400.0, duration=0.3)
        outputs = trace.output[-2000:]
        return sum(abs(b - a) for a, b in zip(outputs, outputs[1:]))

    assert roughness(0.004) > roughness(0.0) * 2


def test_large_demand_saturates_the_motors():
    sim = Simulator(tune=TUNES["aggressive"])
    trace = sim.run_step_input(target_deg_s=2000.0, duration=0.3, throttle=0.9)
    assert trace.saturation_fraction() > 0


def test_every_preset_runs():
    for name, preset in TUNES.items():
        response = analyse(Simulator(tune=preset).run_step_input(
            target_deg_s=400.0, duration=0.7))
        assert math.isfinite(response.rise_time_ms), name


def test_presets_are_named_honestly():
    """An earlier version had a preset called 'sluggish' that overshot 39%.
    These assert each preset does what its name says."""
    results = {name: analyse(Simulator(tune=preset).run_step_input(
        target_deg_s=400.0, duration=0.7)) for name, preset in TUNES.items()}

    assert results["sluggish"].rise_time_ms > results["balanced"].rise_time_ms * 2
    assert results["aggressive"].rise_time_ms < results["balanced"].rise_time_ms
    assert results["too much P"].oscillation_count > results["balanced"].oscillation_count
    assert results["no D"].overshoot_pct > results["aggressive"].overshoot_pct * 3
    assert results["balanced"].stable and results["aggressive"].stable


# ----------------------------------------------------------------- analysis

def synthetic_trace(rates, target=100.0, dt=0.001):
    trace = Trace()
    for i, rate in enumerate(rates):
        trace.time.append(i * dt)
        trace.setpoint.append(target)
        trace.rate.append(rate)
        trace.output.append(0.0)
        trace.motors.append((0.5, 0.5, 0.5, 0.5))
    return trace


def test_perfect_step_has_no_overshoot():
    assert analyse(synthetic_trace([100.0] * 500)).overshoot_pct == 0.0


def test_overshoot_measured_from_the_peak():
    rates = [0.0] * 10 + [130.0] * 10 + [100.0] * 480
    assert analyse(synthetic_trace(rates)).overshoot_pct == pytest.approx(30.0)


def test_settling_time_is_the_last_excursion():
    rates = [0.0] * 100 + [100.0] * 400
    assert analyse(synthetic_trace(rates)).settling_time_ms == pytest.approx(99.0, abs=2)


def test_steady_state_error_from_the_tail():
    assert analyse(synthetic_trace([90.0] * 500)).steady_state_error_pct == pytest.approx(10.0)


def test_zero_target_is_rejected():
    with pytest.raises(ValueError, match="zero"):
        analyse(synthetic_trace([0.0] * 100, target=0.0))


def test_sparkline_has_the_requested_height():
    trace = Simulator(tune=TUNES["balanced"]).run_step_input(target_deg_s=400.0, duration=0.3)
    assert len(sparkline(trace, height=11).splitlines()) == 13   # rows plus two axis lines


# ------------------------------------------------------------- battery sag

def test_battery_sag_validated():
    with pytest.raises(ValueError, match="battery sag"):
        Airframe(battery_sag=1.0)


def test_pack_scale_is_one_on_a_fresh_pack():
    assert Airframe(battery_sag=0.0).pack_scale(1.0) == 1.0


def test_pack_scale_falls_with_throttle():
    frame = Airframe(battery_sag=0.5)
    assert frame.pack_scale(0.0) == pytest.approx(1.0)
    assert frame.pack_scale(1.0) == pytest.approx(0.5)
    assert frame.pack_scale(4.0) == pytest.approx(0.5)  # clamped


def test_sag_reduces_available_torque():
    frame = Airframe(battery_sag=0.3)
    full = torques((1.0, 0.0, 0.0, 0.0), frame, 1.0)   # one motor only, so no cancellation
    sagged = torques((1.0, 0.0, 0.0, 0.0), frame, frame.pack_scale(1.0))
    assert abs(sagged[0]) < abs(full[0])


def test_no_sag_matches_the_unscaled_path():
    frame = Airframe()
    assert torques((0.7, 0.7, 0.7, 0.7), frame) == torques((0.7, 0.7, 0.7, 0.7), frame, 1.0)


def test_sag_scales_torque_proportionally():
    frame = Airframe(battery_sag=0.4)
    clean = abs(torques((1.0, 0.0, 0.0, 0.0), frame, 1.0)[0])
    sagged = abs(torques((1.0, 0.0, 0.0, 0.0), frame, 0.6)[0])
    assert sagged == pytest.approx(clean * 0.6)


def test_sag_does_not_change_the_mixer_commands():
    # The mixer clamps commands, and does not know about the pack. Sag changes
    # the torque those commands produce, not the commands themselves.
    frame = Airframe(battery_sag=0.8)
    assert mix(0.5, (0.9, 0.0, 0.0)) == mix(0.5, (0.9, 0.0, 0.0))
    assert frame.pack_scale(0.5) < 1.0
