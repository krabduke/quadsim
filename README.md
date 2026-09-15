# quadsim

Quadcopter rotational dynamics and PID tuning, simulated.

Tuning on the bench means guessing, flying, reading a log, guessing again. Each
cycle costs a battery and sometimes an airframe. This puts the loop in
software: rigid-body model, motor model with real lag, mixer, and PID, stepped
at 8kHz.

```
$ python3 quadsim.py

  sluggish     rise  116.5ms   overshoot  27.0%   settle  593.1ms   osc  0   sat   0%
  balanced     rise   44.1ms   overshoot   9.2%   settle  215.5ms   osc  0   sat   3%
  aggressive   rise   35.9ms   overshoot   5.4%   settle   83.5ms   osc  0   sat   4%
  too much P   rise   31.4ms   overshoot  25.0%   settle  158.6ms   osc  5   sat  20%   <-- unstable
  no D         rise   31.5ms   overshoot  28.0%   settle  200.6ms   osc  4   sat   6%
  no I         rise   36.6ms   overshoot   2.2%   settle   53.1ms   osc  0   sat   4%
```

`no D` against `aggressive` is the row worth reading: identical P and I, the
rise time barely moves, and the overshoot roughly quintuples.

## What it models, and why each matters

| | |
|---|---|
| Motor lag | A motor cannot change thrust instantly. First-order lag is what turns a high D gain from "crisp" into "oscillating". |
| Saturation | Motors clamp to [0,1]. A controller that assumes it always gets the torque it asked for behaves very differently from one that cannot. |
| Gyroscopic coupling | Euler's equations with the cross terms. Drop them and the axes look independent — exactly the assumption that fails during a fast roll. |
| Sensor noise | Gyros are noisy and D multiplies that noise. Without it, filtering looks free. |
| Battery sag | A pack sags under load, so available thrust falls as the motors work. Set `Airframe(battery_sag=0.4)` and a demanding step simply gets less torque for the same commands — the tune that felt crisp on a fresh pack goes soft as it drains. |

Two controller details that separate this from a textbook PID: the derivative
is taken on the **measurement**, not the error (differentiating the error makes
D spike on every stick input — derivative kick), and the integrator **freezes
while saturated**, so a manoeuvre the airframe cannot perform does not wind up
an integral that then has to unwind before anything responds.

## What the I term is actually for

With no disturbance, a rate loop with no damping reaches its target on P alone —
so the `no I` preset looks fine above. Add a load:

```
$ python3 quadsim.py --disturbance 0.6

  aggressive   ...  error  -0.5%
  no I         ...  error  -7.9%   settle 649.7ms   (never settles)
```

## Tests

Physics invariants that must hold regardless of tuning: angular momentum and
rotational energy conserved under zero torque, no coupling with a spherical
inertia tensor, pure throttle producing zero torque, each demand axis producing
torque only about itself.

Then the directional claims the tool exists to make: more P rises faster, more
D reduces overshoot, excessive P oscillates, I rejects a constant disturbance,
motor lag slows the response, D amplifies gyro noise.

There is also `test_presets_are_named_honestly`. An earlier version had a
preset called "sluggish" that overshot 39% — the presets are now chosen by
sweeping, not by guessing, and the test asserts each does what its name says.

Stdlib only. Tests: `python3 -m pytest test_quadsim.py` (54 tests)

## Not handled

Rotation only — no position, altitude, or translation. No aerodynamic damping,
no blade flapping, no prop wash, no propeller unloading in a descent. Battery
sag is a single linear term, not a pack model with internal resistance and
state of charge. Forward Euler integration (fine at 8kHz, visibly wrong if you
slow the loop down). **The airframe constants are plausible defaults, not
measurements of any real quad**, so treat a tune found here as a starting point
to test carefully, not a number to flash and launch.
