# C ankle audit

**Finding:** The settled pointed right toe imposed **+23.40 N m** about ankle pitch. The motor supplied **-23.05 N m** against a **+/-55 N m** limit. The live turn stopped on loaded-point slip, not ankle torque clipping or a live ankle ROM limit. The motor's headroom is not the same as the policy's direct trim authority.

Scope: `efaeebe`, baseline C (`directional-v1`), compact anchor, Native MuJoCo 3.14.0, 2 ms. The current stock and `toe-v1` XMLs match the saved probe XML hashes; compiled ankle parameters are identical. The pointed load results are for the **toe mesh**, not a stock box driven at the mesh pose (the box would penetrate about 9 mm there; it was not stepped). No GPU run or production change.

## Compiled Ankles

| Joint, both sides | Local axis | Compiled ROM | Gear and joint torque at `ctrl = +/-1` |
| --- | --- | --- | --- |
| Pitch | `+X`, positive raises toe in the canonical frame | -45 to +35 deg | 55, +/-55 N m |
| Roll | `+Y`, positive lowers the local `+X` edge in the canonical frame | -25 to +25 deg | 40, +/-40 N m |

The axes are transported by the articulated chain; they are neither fixed world axes nor sign-flipped across sides. Both hinges use the foot-body origin. There is **no ankle yaw**; turning the shoe depends on the rest of the chain as well. Each actuator is a direct, fixed-unit-gain scalar motor with no activation dynamics, actuator bias, or separate actuator/joint force limiter. The control range gives the torque cap. Each hinge has **2 N m s/rad passive damping**, **zero passive stiffness**, **0.01 kg m^2 armature**, and **zero DOF friction loss**. The software ankle impedance is `Kp = 40 N m/rad`, `Kd = 2 N m s/rad` ([runtime](../../src/boulder_v1/runtime.py#L144)); for a static reference the velocity terms together are `-4*qvel` N m, before any motor clamp. Neither the software gain nor the soft joint-limit constraint is a passive ankle spring throughout ROM.

## Measured Contact Moment

Replayed the saved cold reset and command/hand-intent tapes from `outputs/c-body-toe-yaw-final/{mesh_right_toe_anatomical,mesh_right_toe_yaw_pivot}` through the current Native owner. All 625 rest intervals and 1,191 pivot intervals reproduced the saved time, pose, velocity, controls, equality anchors/flags and clean mask exactly. Reset, first and last raw foot loads, reported slip and support also matched the archived report samples. No state was written after reset. These are **actual Native replay solves**, not a static load estimate, a Warp expectation or forces inferred from endpoint FK alone.

For each assembled positive-normal shoe/source-ledge row, transform `mj_contactForce` to the world wrench **on the shoe**, then project `sum((p - ankle_anchor) x F + row_couple)` onto that solve's world hinge axis. Normal and shear terms use the same solver contact points. Row couples were zero. The point-Jacobian projection independently matched the moment sum within `1e-10 N m`. The torque to oppose contact alone is the **negative** of that projected moment, not the full motor requirement.

| RF sample | Solve time (s) | Normal load (N) | Pitch moment on shoe: normal + shear = net (N m) | Roll moment on shoe (N m) | Actual motor pitch / roll (N m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold reset, no grips or motor | 0.000 | 17.93 | 1.397 - 0.099 = 1.298 | +0.005 | 0 / 0 |
| Tick 1 applied, grips acquired and preload on | 0.000 | 260.40 | 20.305 - 1.331 = 18.974 | +0.168 | -18.612 / 0.000 |
| Tick 1 endpoint/current | 0.002 | 263.99 | 20.584 - 1.406 = 19.179 | +0.168 | -18.612 / 0.000 |
| Final rest interval, applied | 1.248 | 284.29 | 25.340 - 1.944 = 23.396 | -0.038 | -23.049 / +0.038 |
| Final rest endpoint/current | 1.250 | 284.28 | 25.340 - 1.944 = 23.396 | -0.038 | -23.049 / +0.038 |

Applied is the solve that acts over `[t,t+2 ms]`, after grip/command handling; its axes and forces go with the **pre-step** velocity. Endpoint is Native's forward solve at `t+2 ms` with the interval's control still held, not the next controller command. Current equals endpoint here because no grip broke. The cold reset shares the first applied timestamp but not the command or grip set; it is not a settled support witness.

Over the last 0.50 s of the rest tape, endpoint RF pitch contact moment was +23.365 to +23.397 N m; opposing motor torque was -23.049 to -23.006 N m. The settled RF normal moment corresponds to an effective **89.1 mm** pitch lever (`25.340/284.285`); shear cancels 1.94 N m of it. The left-foot endpoint comparison was 302.65 N, pitch/roll contact moments **+18.274/-0.217 N m**, and motor **-17.916/+0.216 N m**. Normal load alone does not give the joint moment.

**Gravity and inertia are separate.** With no external applied forces, the per-hinge balance is `tau_required = M*qacc + velocity_bias - gravity_force - passive - other_constraints - contact`, where `gravity_force` is the foot COM gravity moment on the hinge and `velocity_bias = qfrc_bias + gravity_force`. `M*qacc` includes coupled whole-body acceleration; `other_constraints` is the remainder after removing the shoe/source projection. For RF pitch at 1.250 s, contact-only opposition was **-23.396 N m**. Gravity already supplied **-0.347 N m** in that direction; passive supplied **-0.00031 N m**, `M*qacc` was **-0.000057 N m**, velocity bias was about **+0.000001 N m**, and the other constraint term was negligible. Required motor torque was **-23.049 N m**, matching the actual motor. At the cold reset the RF pitch inertia term was **+0.970 N m** despite zero instantaneous velocity, so the reset wrench is not a static demand. Across both replays the reconstructed requirement agreed with measured actuator torque within `0.000053 N m` (maximum across all ankles/epochs).

In the live turn's terminal interval, RF slip was **9.99505 mm/s applied at 2.380 s**, then **10.00168 mm/s endpoint/current at 2.382 s** (limit 10), with 281.42 N at the failing endpoint. Endpoint RF contact pitch/roll was +22.956/+0.303 N m; the motor was -22.617/-0.017 N m, with passive roll damping contributing -0.287 N m. RF ankle angles were +9.17/+8.61 deg. Across the tape RF peak motor magnitudes were 23.05/2.12 N m, and none of the four ankles clipped. The separate [unstepped +30 deg scratch reset](c-body-toe.md#two-rf-yaw-tests) did hit the roll ROM; it is not the cause of this live stop.

## Controller Authority

- **Pointed Native replay:** `tau = clip(ff + 40*(ref-q) - 2*qvel, +/-cap)`. Nominal pitch preload was -18.612 N m per foot and roll preload was essentially zero. In the last RF pitch interval the +2.760 deg reference and +9.114 deg applied angle provided about -4.44 N m of additional PD torque. The resulting -23.05 N m uses 42% of pitch capacity, leaving about **31.95 N m** toward the negative cap. Without preload, that same torque would require about **33 deg** of static pitch error at this gain (ignoring the tiny damping term), not a small adjustment around the admitted reference.
- **Independent whole-body stance:** the [action map](../../src/boulder_v1/whole_body_env.py#L283) supplies +/-0.42 rad (+/-24.06 deg) of ankle target offset about the admitted reference, or an eventual **+/-16.8 N m** change in the proportional term at fixed measured pose, before ROM clipping. It does not replace the preload or command instantaneous torque; the [reference brake](../../src/boulder_v1/gpu_env.py#L82) limits reference speed/acceleration to 0.5 rad/s and 2 rad/s^2, not actual joint speed. Valid allocator corrections can add at most **1.2 N m** per motor in stance ([source](../../src/boulder_v1/unified_learning_env.py#L245)); the selected-arm ablation removes direct ankle trims.
- **C landing and detached foot motion (source only):** the [direct trims](../../src/boulder_v1/c_landing_env.py#L63) are +/-0.0006 rad RF and +/-0.00504 rad LF, equivalents of **+/-0.024 and +/-0.202 N m** at fixed pose once tracked by the reference, before clipping. The shared carrier uses only 2.5% of the valid allocator correction (**<=0.030 N m** per motor). Those are trim bounds, not bounds on total torque: the right leg also follows live pose IK and the knee action drives tread height or [path progress](../../src/boulder_v1/c_foot_motion_env.py#L83), not ankle torque directly. Landing's up-to-20 N virtual press is mapped by a Jacobian transpose into motor torque, not an injected force or a measured reaction; detached motion sets that press to zero.

## Unloaded Tracking

`outputs/c-motion-free` used a fixed base with zero gravity, contacts disabled, and no external loads. The archived 19 deg pitch references produced 19.02 deg actual span on each ankle; peak tracking errors were 0.748 deg LF / 0.757 deg RF and peak applied torques 0.546 / 0.554 N m, without clipping. Roll reference stayed at zero, so its 0.024 / 0.033 deg peak error shows disturbance rejection only.

Using that same archived diagnostic XML in memory, a fresh Native fixture excited one hinge at a time from zero with a 2.5 s quintic and 0.5 s hold, `ff=0`, the baseline gains and no target-rate feedforward. Values below agree for both sides; there were no clips or tested-hinge ROM violations. This is unloaded tracking, not a loaded reachability or slip result.

| Target | Final actual angle (deg) | Peak tracking error (deg) | Peak applied torque (N m) |
| --- | ---: | ---: | ---: |
| Pitch -35 deg | -34.9994 | 2.543 | 0.906 |
| Pitch +25 deg | +24.9996 | 1.816 | 0.647 |
| Roll -20 / +20 deg | -19.9997 / +19.9997 | 1.453 | 0.517 |

The measurements do not make a case for increasing the torque cap. For this pointed pose the open problem is changing pose or redistributing contact forces without violating the slip guard, not getting an unloaded ankle to move.

## Reproduce

Run from the C training worktree. The script reads the ignored local archives, verifies XML hashes, and emits JSON to stdout without writing artifacts. Torque vectors are ordered LF pitch, LF roll, RF pitch, RF roll.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts
"$PY" -B scripts/audit_c_ankle.py --outputs outputs
```
