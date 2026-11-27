# Unified body and contact source audit

## Scope and source pins

| Role | Verified revision and location |
| --- | --- |
| **A: Track A control** | `6abe9c39251b845f0ab2b94491d1e6375cfc4ea2` (`docs: Track A high-throughput rollout report`), original Track A HEAD and integration branch base. |
| **T: teammate source** | [`a9c6587400ad2782d8b9c5aeefa78d331283ba83`](https://github.com/GB-Industry/HYU_Graduation_Project/tree/a9c6587400ad2782d8b9c5aeefa78d331283ba83), detached in `/tmp/opencode/unified-teammate-source-20261127`. Live `git ls-remote` on `https://github.com/GB-Industry/HYU_Graduation_Project` returned this exact SHA for **both** `refs/heads/main` and `refs/heads/kgb-dev`. |
| Provenance only, **not** T | Original local `HYU_Graduation_Project-team` is on `feat/stage5.3-demo-import` at `f8f528b5edf05de9624fc0e9d4b993cae0a3d85f`, matching that remote branch, not remote `main`. It contains the older `physics_prototype/` import and interactive ascent viewer. It is a separate branch tip, not an ancestor of T; their merge base is `44562f6e154e29df6a610331d74ee46685119e66`. |

This compares the **committed** A and T trees. A source paths below are relative
to the Track A repository; `climber/` and T scripts refer to the teammate pin.
CPU results are labeled separately from source behavior and historical evidence.
Nothing here qualifies B or C, a policy, a GPU backend, or a human model.

## Body and motor contract

**Hierarchy.** A has a massless free `climber_root` above a fixed `pelvis`;
T puts the free joint directly on `pelvis`. Both branch from the pelvis into
`abdomen` (three co-located waist hinges) -> fixed `chest` -> fixed `head` and
both arms; both legs branch directly from `pelvis`. Each arm is upper arm
(three shoulder hinges) -> forearm (elbow, then T-only twist at the same
origin) -> hand (wrist). Each leg is thigh (three hip hinges) -> shin (knee)
-> foot (two co-located ankle hinges). T moves the waist pivot to `0.5 *
pelvis_h`, places the abdominal geom `0.45 * abdomen_h` above it and adds that
offset back at the chest. Chest/yoke are two geoms on one rigid body, not a
new joint. The shared root default is `(0, -.46, 1.25)` with identity `wxyz`.
The base XMLs both use `.002 s`, gravity `(0,0,-9.81)`, `implicitfast`, and
hinge armature `.01`. The H8 generator also pins 100 iterations and `1e-10`
tolerance. Sources: [`mjcf_builder.py`](../../src/boulder_v1/mjcf_builder.py)
and T `climber/model.py:41-99,112-205,258-315`.

**Compiled order, zero-based.** Both enumerate waist, left arm, right arm,
left leg, right leg, with joint and motor order matching after the free root.
`qpos[0:7]` is XYZ plus WXYZ, and `qvel[0:6]` is the unactuated free joint.
Motor `i` drives hinge `qpos[7+i]`, `qvel[6+i]`. A's motor blocks are
`0..2 / 3..7 / 8..12 / 13..18 / 19..24`; T's are
`0..2 / 3..8 / 9..14 / 15..20 / 21..26`. Left/right twist are T slots **7/13**;
left/right wrist move from A **7/12** to T **8/14**. Map by names and compiled
addresses, not by padding a vector at the end.

| Within each block, in order | Local positive axis | Baseline range (deg) | Gear / max torque (N m) | Damping |
| --- | --- | --- | --- | --- |
| Waist yaw, pitch, roll | `+Z, +X, +Y` | `[-35,35], [-25,45], [-25,25]` | `90, 110, 90` | `4, 4, 4` |
| Shoulder pitch, roll, yaw | `+X, +Y, +Z` | `[-120,160], [-80,80], [-80,80]` | `85, 85, 75` | `2, 2, 2` |
| Elbow, **forearm twist (T only)**, wrist | `+X, +Z, +X` | `[0,145], [-85,85], [-60,60]` | `65, 20, 35` | `1.5, 1, 1` |
| Hip pitch, roll, yaw | `+X, +Y, +Z` | `[-110,120], L[-50,60] / R[-60,50], [-45,45]` | `140, 110, 80` | `3, 3, 3` |
| Knee, ankle pitch, ankle roll | `-X, +X, +Y` | `[0,150], [-45,35], [-25,25]` | `130, 55, 40` | `2.5, 2, 2` |

Shared axes and nominal limits are identical, not left/right sign-flipped.
At the neutral pose, left origins are at negative X; positive elbow bends
toward +Y and positive knee toward -Y, while outward hip roll is positive on
the left and negative on the right. These are local right-hand axes, not world
axes at arbitrary poses; positive twist is about forearm local +Z (the limb
extends along -Z). All motors are normalized torque: `ctrl in [-1,1]`, positive
gear = table value times `strength_scale`, no root motor. XML ranges are degrees,
compiled ranges radians. Both multiply endpoints by `rom_scale`; A also caps
shoulder roll at +/-85 degrees and restricts scale to `[1e-6,1.2]`, T does not
apply that cap. These are technical model limits, not anatomical envelopes.

## Proportions, mass and inertia

| Baseline geometry (m unless noted) | A | T |
| --- | ---: | ---: |
| Torso profile parameter | .550 | .645 |
| Shoulder span; hip width parameter; hip joint span | .420; .300; .255 | .400; .220; .187 |
| Upper arm / forearm (joint to joint) | .310 / .270 | .325 / .255 |
| Thigh / shin (vertical body offsets) | .420 / .400 | .430 / .430 |
| Arm / leg profile reach (sums; not end-effector reach) | .580 / .820 | .580 / .860 |
| Ankle-to-sole depth | .036 | .060 |
| CPU upright sole-to-head; shoulder; hip height | 1.609500; 1.319500; .856000 | 1.750195; 1.463563; .920000 |
| CPU compiled actor mass (kg) | 78.300 | 70.000 |

A height is the neutral collidable head top minus the physical shoe-box
bottom; T uses `body_stats()` with feet dropped to the floor in its T-pose.
T's torso parameter is not a measured landmark distance. Both foot bodies
also have a `+.020 m` Y ankle offset from the shin axis. T's measured nominal
arm span is 1.747217 m. Its `short_limbs` / `long_limbs` scale the four limb
lengths by `.95` / `1.05`, not width, torso, strength or mass; measured heights
are 1.707195 / 1.793195 m and spans 1.690098 / 1.804336 m.

| Rigid body (limbs per side) | A kg | T fraction of total | T kg | A / T compiled principal inertia (kg m^2, rounded) |
| --- | ---: | ---: | ---: | --- |
| Pelvis | 10 | .1117 | 7.819 | (.02708,.04548,.05450) / (.02684,.02705,.02281) |
| Abdomen | 12 | .1633 | 11.431 | (.03274,.05047,.05490) / (.02781,.03376,.02709) |
| Chest incl. T yoke | 18 | .1246 + .0350 | 11.172 | (.09945,.17478,.17055) / (.10852,.08590,.05334) |
| Head incl. A neck mass | 5 | .0694 | 4.858 | (.02775,.02575,.01076) / (.01943,.01943,.01943) |
| Upper arm | 2.40 | .0271 | 1.897 | (.02705,.02705,.00168) / (.01251,.01251,.00119) |
| Forearm | 1.50 | .0162 | 1.134 | (.01255,.01255,.00070) / (.00467,.00467,.00049) |
| Hand | .55 | .0061 | .427 | (.000312,.000171,.000389) / (.000279,.000215,.000133) |
| Thigh | 7.50 | .1416 | 9.912 | (.15570,.15570,.00985) / (.12678,.12678,.01291) |
| Shin | 3.50 | .0433 | 3.031 | (.06075,.06075,.00247) / (.03856,.03856,.00236) |
| Foot | 1.20 | .0137 | .959 | (.003740,.000770,.004250) / (.002989,.000615,.003396) |

A scales fixed segment masses with `mass_scale` and explicitly generates
ellipsoid inertials at the three torso body origins; the other masses/inertias
come from primitive geoms. T uses profile `total_mass` times the source-labeled
de Leva (1996) fractions (sum 1 including both limbs); MuJoCo infers centers
and inertias from mass-bearing primitives, including the offset chest yoke.
The numbers are `body_inertia` in each model's inertial frame, not a shared
world frame. For example, chest COM Z relative to its body origin is 0 in A
and .01929 m in T. The de Leva weights and Winter-style lengths are source
choices, not validation of inertial tensors or a population. Sources:
`src/boulder_v1/schema.py:128-175`, `mjcf_builder.py:148-182,195-375`, T
`climber/profile.py:17-92`, `climber/model.py:61-68,112-205`, `climber/measure.py`.

## Geometry, frames and contact dynamics

Both use X along the wall, Z up, an axis-aligned wall face at Y=0, and the
actor on the negative-Y side. That shared frame does not make the fixtures
equivalent. A's synthetic H1-H7/TOP hold centers, sphere radii and friction
match T's `default_wall()` (centers at Y=-.02, radii .060-.075 m, friction
.80-.90); A also has a metadata-only `WALL_PATCH`. The Track A **H8** task is
different: four source plus four target regions, with four `.020 m` hand
spheres and four 15-degree foot boxes (half extents `.060,.075,.030 m`) on
`movement_anchor`, wall and region friction `.90`. Its source hand centers
are X=+/-.210, Z=1.47755 m; source foot centers are X=+/-.1275, Z=.23896 m.
T's **test wall** used for hangs has spherical feet at X=+/-.20, Z=.45 m
(radius .070, friction .90) and hands at X=+/-.30, Z=1.70 m (radius .065,
friction .85). T has no affordance registry: each sphere has a per-hold world
pull vector and cone, independently of its collision normal. A has
`GRASP`/`STEP`/`PRESS`/`SMEAR` metadata, `grip_quality` and oriented canonical
frames, but no T-style pull cone in the legacy grasp owner.

| Item | A | T |
| --- | --- | --- |
| Body collision | Physical limb/torso primitives plus separate zero-mask visual details; narrow forearm and shortened shin colliders; adjacent exclusions, not blanket self-disable. | Physical primitives double as visuals except the hidden sole box; joint balls and foot overlays have zero mass/masks. Body `(contype, conaffinity)=(2,1)`, world `(1,1)`: body-world but no body-body collision. |
| Hand and frame | Box half extents `(.026,.038,.016)` at `(0,0,-.030)`, END/grasp site at `(0,0,-.040)`. A interprets **minus** hand site Z as the facing vector; target hand frame +Z is outward, at hold front plus .006 m. | Ellipsoid half axes `(.020,.034,.046)` at `(0,.004,-.058)`, palm sites at `(L+.020/R-.020,.004,-.058)` with **plus** site Z facing inward at neutral. Hold marker is front plus .006 m, but neither marker defines the grip anchor. Hand XML has `margin=.005`, `gap=.005`. |
| Shoe and frame | Box half extents `(.040,.095,.018)` at `(0,.035,-.018)`, END at `(0,.090,-.025)`; support sensor compares shoe geom +Z with the surface-to-shoe normal. Canonical foot target is surface plus .011 m along its support normal (angled upper/front normal for spheres, tread top for boxes). | Same half extents at `(0,.035,-.042)`; sole site at `(0,.035,-.060)` with +Z pointing down. Foot check compares that direction with **minus** surface-to-foot normal. |
| Friction | Shoes declare 1.8 but explicit shoe/hold, shoe/wall and shoe/floor `condim=3` pairs use `min(1.8, surface_mu)` and zero torsional/rolling terms. | Sole declares `1.8 .05 .005`; wall `.95 .05 .005`, floor `1 .05 .005`, hold coefficients per row. No explicit shoe pairs. Do not read hold friction as solved pair friction: test-wall foot/wall contact had effective sliding mu=1.8 on CPU. |
| XML hand link | Inactive site-to-site point `connect` per hand/GRASP region, physical `solref=.004 1`, `solimp=.99 .99 .001`. No physical foot links; the old debug-only foot equals/exclusions are not a physical comparator. | Inactive body-to-body point `connect` per hand/hold, same solver parameters. `ContactModel` rewrites the two local anchors in **`MjModel.eq_data`**, then toggles **`MjData.eq_active`**. No foot equalities. |

**Acquisition and release.** A requests a particular hand/region, with
affordance, END distance <=1 mm, relative speed <=.05 m/s, facing within 30
degrees, signed geometry bounds and penetration <1 mm. Native tests a scratch
solve before committing the link (three finite equality rows, within capacity).
GPU also requires admitted movement and measured source separation for task
capture; it tests the activation solve. A's capacity is `profile.grip_capacity
* region.grip_quality`, times stamina when enabled. The release/load gate is
the magnitude of the equality reaction, with fresh endpoint and applied-epoch
checks where supplied (and a held-hand geometry guard). The GPU also measures
a signed *on-actor* external vector including collision and equality for
telemetry; that is not its legacy grip-capacity input.

T automatically chooses the deepest detected hand/hold contact per free hand.
It checks palm vs inward-facing contact direction within 20 degrees and cooldown,
then transforms `contact.pos` into each body frame. It does not require explicit
intent, an active collision row, a speed limit or a pre-activation force solve.
Its load convention is **hand on hold**:
`F = -(equality_force_on_hand + sum(same_hold_collision_forces_on_hand))`.
Collision vectors are transformed by `frame.T` with geom-order sign; solver
rows must be filtered by constraint type and equality ID (T returns zero if
the count is not three). No other region's contacts are included in this grip
load. It releases for `|F| > capacity`, or for load >30 N outside the region's
pull cone (default down `(0,0,-1)` +/-40 degrees), on 10 consecutive violating
updates. A clean sample clears the counter. Release sets 150 ticks of regrip
cooldown, decremented in `update` (about .3 s; violation window about .02 s at
500 Hz). T exposes manual `release`, but its shipped acquisition is automatic.
`mj_step` then `update` is the demo path, not an explicit applied/endpoint
pair. The cone is a break rule, not a unilateral force law or an in-solver
direction/force clamp.

**Feet.** Both physical models rely on unilateral collision and friction, not
foot attachment. T classifies the single largest positive normal-force contact
against any non-climber surface (including wall or floor). Support requires
>=10 N, sole facing within 20 degrees, and no near-friction-limit flag
(`|Ft| >= .95 * mu * Fn`); that flag is not measured slip velocity. A's Native
sensor groups admissible contacts by eligible surface (`STEP` holds or floor;
not the plain wall), uses >5 N summed normal force, both sole/surface dot
products >=.9, friction bound and tangential point speed <=.01 m/s on loaded
contacts of that surface. H8 adds task/region ownership, applied and endpoint
checks, unexpected-contact guards and measured sole-patch/force information.

Sources: [`contact_geometry.py`](../../src/boulder_v1/contact_geometry.py),
[`contact_task_layout.py`](../../src/boulder_v1/contact_task_layout.py),
[`contact.py`](../../src/boulder_v1/contact.py),
[`grasp.py`](../../src/boulder_v1/grasp.py),
[`support.py`](../../src/boulder_v1/support.py), `gpu_env.py:342-428`,
`gpu_fast_rollout.py:1482-1609`; T `climber/model.py:112-255`,
`climber/scene.py:16-80`, `climber/contact.py:132-284`.

## Fatigue, control and resets

| | A | T |
| --- | --- | --- |
| Hand endurance | Per-hand stamina `S`, rest `1-(1-S)*exp(-.05*dt)`, attached `max(0,S-.01*(load/base_capacity)^2*dt)` at default rates. Cap = `S * base_capacity`; default grip 850 N before region quality. Native fatigue is opt-in at the grasp owner, validates an authoritative completed interval and rejects duplicate/gap/changed-clock updates; the GPU task updates from its applied sample. | Per-hand capacity in N, default 850. Euler decay above floor `.30*base` at rate `(ln(2)/60)*clip(load/current_capacity,0,1)`, recovery toward base with time constant `30/3=10 s` (~95% deficit recovered in 30 s). `ContactModel.update` counts `model.opt.timestep` per call, even for a forward-only call; its previously-free branch recovers on the call that acquires. Reset clears fatigue, support state, counters and, if data is passed, link activation; not `eq_data`, qpos or solver history. |
| Controller | Native impedance and bounded motor feedforward from support allocation; H8 uses bounded task-space command mapping plus rate/acceleration/ROM limits and measured-contact allocation, with optional motor-only sole feedback. Reach20 maps the selected arm using the measured root XYZ/full SO(3); it does not write the root or inject allocated contact reactions. | `PoseHold`: fixed `qpos` target, gear-normalized clipped PD torque, `(Kp,Kd)=(100,10)` on shoulder/elbow/twist/wrist and `(400,25)` elsewhere. No root control, feedforward allocator, climbing sequence or task policy. Viewer `assist` separately adds a pelvis weld; `hang` and headless `hang()` do not activate a weld. |
| IK and reset | Source/target full END frames, name-ordered analytic FK/IK with explicit position/rotation and ROM rejection, not clip-to-fit. Native source admission solves contacts in fresh data and verifies explicit pose; H8 bank validates hashes, actual XML/scene/profile and `[32]` pose, `[25]` preload/feedforward vectors. It does source capture/preload, then 1,250 actual 2 ms GPU intervals per prepared start; sampled reset uses prepared qpos/qvel/ctrl/eq/stamina with fresh task clocks and per-world RNG. Invalid preparation rejects starts; a learner restore is not a physics continuation. | `climb_pose()` searches hand pairs and six pelvis placements per pair, then refines by weighted damped least squares of body/site position and site +Z alignment (`mj_jac*`, `mj_integratePos`, hinge clipping). Hands target the front, feet the angled top, both radius +1 mm. IK is kinematic, not collision-aware. Demo reset makes fresh `MjData`, sets the IK pose, forwards, calls contact update and begins stepping. |

Sources: [`fatigue.py`](../../src/boulder_v1/fatigue.py), `grasp.py:167-230,623-695`,
[`static_state.py`](../../src/boulder_v1/static_state.py), `runtime.py:145-215`,
[`contact_task_posture.py`](../../src/boulder_v1/contact_task_posture.py),
`gpu_contact_task_env.py:145-229,550-590`; T `climber/contact.py:68-105,132-160`,
`climber/control.py`, `climber/poses.py:28-92,140-187`, `scripts/view.py:38-95`.

## Observation, action, policy and backend boundary

- **A observations.** H8 `contact_task_observation_v1` is 636 floats: 64 task
  fields, 500 base fields, then 72 feedforward/command/cold-reference and
  goal/validity fields. The base covers qpos/qvel, motor reference/rate/torque
  and ranges, action history, END deltas and assigned/goal holds, grip state,
  load/capacity/stamina, foot force/slip/friction/sole patch, task clocks,
  profile and geometry-derived features. H8 assumes eight real hold slots,
  four source and four target, and `(nq,nv,nu,neq)=(32,31,25,8)`.
- **A actions.** Reach20 and target release use 10 active channels in a
  26-wide PPO carrier (inactive tail zero): 0:4 virtual-body XYZ/yaw, 4:7
  selected END progress/normal/tangent intents, 7 support fraction target
  `(1-a7)/2` with slew (zero is not hold), 8 selected hand grip intent, 9
  loaded-support sole feedback. Grip requests below -.5 / above +.5 mean
  release/acquire through guards, not unconditional attachment. Staged20
  changes 4:7 to slew-limited endpoint intents after *measured* separation.
  The separate `motor_rates` mode instead uses 25 rate channels plus one
  context-specific grip/support channel; neither is direct motor torque.
- **Policy.** A has normalized observations, JAX PPO with a tanh-Gaussian
  actor, and a bounded optional hybrid head with nine continuous channels
  plus categorical maintain/release/acquire. This historical hybrid pilot
  is not the proposed C implementation. T has 27 normalized torque control
  slots and `summary()` telemetry, not a versioned observation encoder,
  reward, RL environment, trained actor/checkpoint, or GPU rollout code at
  the pin. README references to RL describe intended use, not evidence.
- **GPU.** A's active worker requires a real GPU (no CPU fallback), with
  JAX + MJX/Warp and `JAX_DEFAULT_MATMUL_PRECISION=highest`. The inner
  environment period is .02 s, policy period .2 s (up to 100 physics intervals), horizon
  12 s release / 20 s Reach20. Optimized is default with reference retained;
  the fast code batches the FP64 allocator, reuses measurements, fuses the
  scan/PPO updates and can shrink Warp pools. This is not a generic 27-motor
  backend: `gpu_env.py` asserts shape, motor addresses, connect and contact-row
  assumptions; `gpu_fast_rollout.py` has 25-motor slabs, 31-DOF Jacobian
  reshapes, legacy arm lengths/offsets, box gap math and legacy load/anchor
  indexing. Host mutation of `MjModel.eq_data` is also not an implementation
  of independent per-world changing anchors in a shared device model.

Sources: `gpu_env.py:141-253,280-311,430-462`,
`gpu_contact_task_env.py:29-51,96-122,145-196`,
`gpu_fast_rollout.py:216-219,404-469,564-621,2052-2116`,
[`hybrid_contact_policy.py`](../../src/boulder_v1/hybrid_contact_policy.py),
[`local_gpu_worker.py`](../../scripts/local_gpu_worker.py) (device/config and
restore gates), [`contact_task_worker.py`](../../scripts/contact_task_worker.py)
(clocks, binding and checkpoint contract), T `climber/model.py:234-240` and
`climber/contact.py:287-298`.

## CPU evidence and comparison limits

CPU runs used Python 3.12.13, MuJoCo 3.14.0, NumPy 2.5.3, and
`OPENBLAS_NUM_THREADS=1`; no rendering or GPU was used. A focused suites
`test_mjcf_builder.py` (16 tests) and `test_contact_mechanics.py` (8) passed;
T `python -B -m unittest discover -s tests` passed 24 tests. These are not
full-system or port qualification runs.

| CPU XML compilation | `nq/nv/nu/njnt` | Bodies / geoms / sites | Equalities / explicit pairs / exclusions |
| --- | --- | --- | --- |
| A synthetic, physical | 32/31/25/26 | 27/74/21 | 16/20/15 |
| A source-derived H8 `movement_anchor` | 32/31/25/26 | 27/74/18 | 8/20/15 |
| T `build_model(BASELINE)` default wall | 34/33/27/28 | 25/44/12 | 16/0/0 |

For A synthetic, compile `build_mjcf(make_synthetic_scene(),
ClimberProfile('baseline'))` and read `body_subtreemass`, `body_mass`,
`body_inertia`, `jnt_*adr[actuator_trnid[:,0]]` and forward geometry. For H8,
the pinned cold bank under `outputs/` was absent in this worktree. Rebuild
the source with `natural_stance.make_fixture('symmetric_slope15')`; its XML
SHA-256 matches `configs/macro2_contact_task_layouts_v1.json`. Then use
`contact_task_layout.layout_candidate(scene.to_dict())`, `_scene` and
`_model_xml` to compile H8. This reproduces the source geometry, **not**
the authenticated bank or GPU-prepared episode pool. The cold nominal pose
passed `initialize_static_reference` there at `data.time=0`; each hand
equality reaction was 43.89 N and each `FootSupportSensor` reported
67.00 N and support in that forward-only sample. This is not an equilibrium
or a matched hang comparison.

For T, call `build_model(BASELINE, test_wall())`, set `climb_pose(...,
feet=('LF','RF'), hand_options=(('LH','RH'),))`, and call `mj_forward`.
The IK limb site residuals were <=31 nm and requested site-alignment errors
<=2e-6 degrees. Nevertheless, before activating the grips both hand/hold
contacts had **+1.00 mm** signed distance, active rows and about **29.62 N**
of normal force each (`mj_contactForce`, `includemargin=.005`). Thus the
teammate comment that the margin is detection-only is not borne out by this
MuJoCo build. The aligned hands auto-acquired; after another forward the
three positional residuals per point link had zero norm. That confirms
coincident local anchors in this CPU sample, not nonpenetration. The same
reset had shoe/wall penetration up to **58.30 mm**, shin/wall penetration
**10.74 mm**, and **neither foot classified supported** at the reset sample.
At t=1.0 s in unassisted `PoseHold`, both feet classified supported on LF/RF
(~259 N normal each) and both hands still held (~184 N net load each, ~23.7
degrees from down). These observations do not certify startup or transients.

T's in-memory `scripts.hang_test.hang(replace(BASELINE, grip_capacity=g), 250)`
reproduced the source's rough times without writing CSVs:

| Initial cap per hand | First lost hand (sim s, source function rounding) | Both off (sim s) | First reason |
| ---: | --- | ---: | --- |
| 350 N | left, 6.17 | 6.244 | capacity |
| 500 N | right, 59.43 | 59.486 | capacity |
| 850 N | right, 239.22 | 239.282 | capacity |

`compare_hang.py` is a side-by-side *within-T* grip-capacity comparison with
separate models/data, common load scale and the same IK/PD setup. `plot_hang.py`
and the tracked `renders/` CSV/PNG/MP4 summarize that fixture; no T ascent,
matched Track A experiment, or rendering portability was tested here.
Historical A evidence is separately reported in
[high-throughput rollout](track-a-high-throughput-rollout.md) (e.g. local GTX
1660 warm optimized 36.79 transitions/s at 12 worlds, not a CPU or 5090
result) and [lightweight learning](track-a-lightweight-learning-results.md)
(corrected Native stochastic release 9/9, mean 0/3, staged20 Native transfer
0/6 on those specific starts). The throughput report has short parity checks
and differing full-horizon Reach20 counts between reference and optimized.
Those are evidence for the old rig and task distributions only; seconds of
static hang, transfer success and PPO throughput are not interchangeable.

## Adoption decisions and gates

1. **A: preserve.** Keep the pinned rig, legacy physics/contact and reference
   and optimized rollout contracts, banks, checkpoints and historical reports
   unchanged as the control. Do not overwrite or reinterpret an A artifact.
2. **B: body-only integration.** Build a teammate-inspired **Track A XML**
    topology: preserve the Track A free-root and waist pivot, add two named
    forearm twists for a total of 27 motors,
   teammate proportions and de Leva mass weights with explicit, checked
   inertia generation. Retain **legacy Track A contact**: named canonical
   END/grasp sites and region frames, hand site-to-site grip/guards, physical
   foot support, friction policy and legacy fatigue/load semantics. Do not
   import T's auto-grab, margin rules, mutable anchors, foot classifier or PD
   as B's contact/control contract. Adapt geometry-dependent references and
   map tensors by names. Validate axes/order, FK/ROM, neutral geometry,
   mass/COM/inertias, clearances and source admission before running B.
3. **C: directional-grip treatment on the B body.** Add explicit per-region
   pull axes/cones with a declared frame and force sign. Keep guarded,
   selected-hand maintain/release/acquire intent: intent cannot bypass
   affordance, alignment, distance/penetration, speed, source separation,
   finite solve/capacity or support checks. No automatic touch-to-grasp and
   **no foot attachment**. Record signed region-scoped loads: collision
   contributions by limb/region and equality reaction only for its bound
   hand/region, with both applied and endpoint epochs and a declared
   on-hand/on-hold sign. Preserve raw components and opposing-force
   cancellation for the net direction/capacity check; never pool reactions
   from unrelated regions or substitute allocator estimates for contact
   measurements. Distinguish overload, direction, geometry, intent and
    invalid-sample releases. See the [integration report](unified-contact-results.md)
    for the separately executed runtime-anchor investigation, force frames and
    per-world isolation. The teammate
   fatigue law/timing are comparators, not automatic C defaults.
4. **No inherited controller or ABI.** B/C need explicit model, controller,
   observation/action, bank/reset and checkpoint bindings; old A policies
   are not valid restores even if a carrier width happens to match. Do not
   assume the optimized controller has been adapted. First check CPU-native
   FK/IK, bank regeneration/admission and matched-time holds/releases/
   reacquisition, force signs, unilateral feet, unsafe contact and fatigue
   clocks. Compare A vs B with matched contact semantics, then B vs C with
   matched body, separately reporting fixture/seed, capture/false-capture,
   applied and endpoint loads, slip, limits/saturation and failures. Only
   after a matching reference path exists, test device support, independent
   world state, numeric/trajectory parity and overflow at small batches,
   then measure valid throughput and policy outcomes separately. No such
   B/C GPU, training, robustness or transfer results are asserted here.
