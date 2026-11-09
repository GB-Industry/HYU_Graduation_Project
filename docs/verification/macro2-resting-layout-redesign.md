# Resting Layout Redesign

Base: `2c1641a`. **Geometry and benchmark preparation only.** No new physics
qualification budget was authorized, so this turn ran no integration, force solve,
numerical pose optimization, GPU/GL work or PPO. Historical accounts stay closed.
The new references are kinematically constructed, **not physically validated**.

## Geometry Diagnosis

The original world was authored as a high-reach/transfer fixture, not a seated
resting benchmark. The observation is supported quantitatively, but the scope
matters: the original pose already has about 20 degrees elbow flexion and 52
degrees knee flexion. It is not literally a straight-legged, fully flexed-arm
pose. Its hand anchors and available reach nevertheless prevent the substantially
lower resting reference developed here.

Coordinates are metres: X lateral, +Y into the wall, +Z up, wall front Y=0.
Baseline upper arm/forearm are 0.31/0.27 m; thigh/shin are 0.42/0.40 m. Actual
shoulder-center height above the pelvis is at most **0.4145 m**, not the profile's
0.55 m torso-length parameter. Actual hip joints are at X=+/-0.1275 m and 49 mm
below the root. The pelvis is rigidly coincident with the free-root frame.

| Original Source Quantity | Value |
| --- | ---: |
| Handhold centers | `(+/-0.210, -0.049, 1.895058)` |
| Canonical hand anchors | `(+/-0.210, -0.075, 1.895058)` |
| Foothold centers | `(+/-0.1275, -0.375180, 0.237934)` |
| Foothold top / canonical foot END height | 0.267934 / 0.278934 m |
| Hand-to-foot center vertical separation | **1.657124 m** |
| Hand anchor to foothold-top separation | **1.627124 m** |
| Pelvis | `(0, -0.481889, 1.099999)` |
| Shoulder height | 1.509067 m |
| Waist pitch / shoulder pitch | 11.46 / 111.73 degrees |
| Elbow / hip pitch / knee / ankle pitch | 20.05 / 25.78 / 51.57 / 25.78 degrees |

Hand centers are not anchors: radius 20 mm plus the 6 mm capture-site offset
puts the hand END site 26 mm outward from the center. Foot END sites are 11 mm
above the top plane and, in the recorded source, displaced 10 mm tangentially;
their location alone does not certify sole loading. The original one-micrometre
compression is retained only as historical metadata, not applied to new designs.

### Reach Bounds

The arm's shoulder-to-wrist maximum is **0.580 m**. Even ignoring palm orientation,
the shoulder-to-hand-END outer bound is only **0.620 m**, including the 40 mm
wrist/site offset. Recorded C0 uses 0.571184 m shoulder-to-wrist distance.

At the recorded fore-aft position and waist pitch, the exact-normal wrist-reach
bound gives a pelvis floor of **1.087070 m**: just **12.93 mm** below the recorded
pelvis. The original `C0_start_3` lowered/backward crouch requires shoulder-to-hand
distances about 0.635/0.640 m, beyond even the generous 0.620 m bound. A larger IK
iteration budget or reward change cannot fix that prescribed geometry.

A stronger necessary bound applies to the new seated height. The bilateral
shoulder lateral offsets cancel in their mean; the vertical shoulder-center chain
is bounded by `0.142 + 0.2725 = 0.4145 m` under any torso/root orientation. Hence,
for both original high hand anchors:

```text
mean(hand height) <= pelvis height + 0.4145 + 0.620
pelvis height >= 1.895057795 - 0.4145 - 0.620 = 0.860557795 m
```

The proposed 0.803934 m pelvis is below that floor even allowing arbitrary palm
orientation. Exact canonical palm normals strengthen the floor to 0.900558 m.
Thus **both original hand contacts cannot be retained at this new seated height**.
This does not prove every milder crouch or different fore-aft/torso posture is
impossible in the old world. It establishes that the old layout is unsuitable for
this substantially lowered reference without moving the handholds.

## New Layouts

`boulder_v1.resting_layouts` adds two independent fixed worlds. It never calls the
historical fixture, loads a trajectory, solves IK, captures hands or settles a
source. The default body, shoe, motor, ROM, friction and point-grasp builder remains
unchanged. Both layouts have only four supports and four inactive hand-connect
candidates, with no transfer targets, route or foot attachment. Body ABI remains
32/31/25. Changed profiles do not move holds or automatically retarget the seed.

| Quantity | Compact Symmetric | Compact Asymmetric |
| --- | --- | --- |
| Layout ID | `resting_symmetric_v1` | `resting_asymmetric_v1` |
| Pelvis position | `(0, -0.597647, 0.803934)` | Same |
| Handhold centers | `(+/-0.210, -0.020, 1.477549)` | Same |
| Left foothold center | `(-0.1275, -0.075, 0.237934)` | `(-0.124714, -0.075, 0.295334)` |
| Right foothold center | `(+0.1275, -0.075, 0.237934)` | `(+0.124714, -0.075, 0.237934)` |
| Foothold half-size | `(0.060, 0.075, 0.030)` | Same |
| Elbow flexion, left/right | 17.19 / 17.19 degrees | 17.19 / 17.19 degrees |
| Hip pitch coordinates, left/right | 82.98 / 82.98 degrees | 90.54 / 82.94 degrees |
| Knee flexion, left/right | 82.15 / 82.15 degrees | 86.34 / 86.07 degrees |
| Ankle pitch, left/right | -0.83 / -0.83 degrees | -4.19 / 2.98 degrees |
| Pelvis yaw / waist counter-yaw | 0 / 0 degrees | 12 / -12 degrees |
| Initial shoe yaw/tilt relative to top | 0 / 0 degrees | 0 / 0 degrees |
| Hand anchor to foot-top gap, left/right | 1.209615 / 1.209615 m | 1.152215 / 1.209615 m |

The hands are **417.51 mm lower**, the pelvis **296.06 mm lower** and 115.76 mm
farther back. The symmetric hand/top gap is 25.66% smaller. The larger wall-normal
pelvis offset is an explicit seated-back tradeoff, not proof of comfort.

The reference is constructed from the rig, not image offsets: choose 0.30 rad
elbow flexion, shoulder pitch 1.90 rad and wrist `pi/2 - shoulder - elbow` to retain
the canonical palm normal. Preserve original foothold top height. Set hip-to-ankle
vertical drop to 55% of the 0.82 m leg segment sum and solve the two-link leg by
the cosine law, including the actual 20 mm ankle offset. This yields moderate
knees without hyperextension or an extreme deep squat. These are technical proxy
joint ranges, not clinically validated human comfort envelopes.

The asymmetric left-foot rise is `0.07 * leg_reach = 57.4 mm`. A real 12-degree
pelvis rotation is countered above the waist. Hip Euler coordinates are solved
analytically so each global shoe remains flat; a pelvis turn is not mislabeled
as a forced foot turn or inside-edge support. Optimizers may later explore other
whole-body postures rather than treating this reference as an ideal teacher.

### Wall Placement

The old fixed source foothold boxes have a **325 mm gap from their rear face to
the wall**. They are legitimate world-fixed supports in that abstract fixture,
not evidence of an invalid historical simulation, but are unlike ordinary
wall-mounted footholds. The new spheres and boxes terminate flush at Y=0.

Foothold half-depth increases from 50 to 75 mm because the unchanged decorative
toe extends 53 mm beyond the forefoot END site: `53 + 10 + 12 = 75 mm` accounts
for the site/hold offset and a 12 mm toe/wall clearance. The physical shoe retains
its 80 x 190 x 36 mm BOX. Its wall clearance is 25 mm; all tested rig components
have at least 12 mm wall clearance at the authored baseline reference.

Geometric sole/tread overlap is 0.010 m^2 per shoe versus 0.008 m^2 in original C0.
This is an intersection area, **not a measured pressure patch, COP or load**. No
collision-freedom, equilibrium or safe motion certificate follows. Height, depth,
standoff and hold count all change, so future results are not a height-only causal
comparison. The complete fixed scenes and exact reference joints are in the
generated design report, and both backend implementations must share those XMLs.

## Evidence And Effort

No new resting pose has been physically admitted or integrated. Its arm/leg
torques, hand/foot loads, work, friction demand, sustained balance and ability to
unload a limb are all **UNMEASURED**. Lower hips and near-straight arms alone do
not establish that these layouts produce lower-effort support. Increased knee
flexion can increase leg/hip torque and hand tension; whole-body optimization and
real contact measurements are necessary to resolve that tradeoff.

The historical measurements are preserved, not rerun. From checkpoint192's
six-second C0 held-out comparison:

| Measured Quantity | Zero Reference Rates | Learned PPO192 |
| --- | ---: | ---: |
| Absolute arm aggregate RMS torque | 5.532 Nm | 16.598 Nm |
| Absolute leg aggregate RMS torque | 57.036 Nm | 58.169 Nm |
| Normalized arm / all-motor effort | 0.006490 / 0.57609 | 0.040390 / 0.51602 |
| Signed feet / hands vertical support | 696.86 / 71.27 N | 721.79 / 46.34 N |
| Mechanical work | 1.43 J | 30.35 J |
| Contact-valid / stable duration | 6 / 6 s | 6 / 6 s |

Aggregate RMS is `sqrt(sum(per-joint mean(torque^2)))`, not a per-joint mean or
metabolic expenditure. Arms comprise ten shoulder/elbow/wrist motors; legs twelve
hip/knee/ankle motors; waist is separate. Per-joint RMS and other original starts
are included in the read-only report. The difference between absolute Nm and
capacity-normalized costs matters: lower total normalized effort did not reduce
absolute arm or leg torque here. Greater foot loading and lower hand force were
not comfort evidence.

The new rows in `comparisons.csv` are explicitly unmeasured, not numerical zeros.
The prior neutral optimized candidate's physical evidence remains in Stage1;
it is not relabeled as a new compact-layout witness or silently used as training.

## Inside Edge

No shoe or contact-mechanics fix is justified by current evidence. A rigid BOX
can represent a loaded medial bottom edge, but has no compliant toe, anatomical
rand or articulated sole. Existing overlap-aware admission/allocation is already
implemented; duplicating that fix or increasing friction would not establish
resting-edge feasibility. Original support gates remain >5 N, slip <=0.01 m/s,
eligible friction and both normal alignments >=0.9, with bounded hand capacity.

The medial band is local +X on the left shoe and -X on the right. Existing
`contact_style` requires at least 70% eligible normal load in the outer-20% band,
normalized medial force centroid >=0.5 and total load >5 N. The proposed probe
adds a continuous 0.5-second both-epoch window; yaw is not required or sufficient.
Report absolute surface-relative yaw, initial yaw, excursion, tilt and actual
sole-local patch loads separately. Stage1's 6.5-6.8 degrees were yaw *ranges*, not
absolute orientation or measured medial load histories.

Both new reference shoes are flat and toe-forward. The foot inset marks anatomical
regions, not force. Existing Native edging evidence failed after one 2 ms interval;
the historical partially representable/unqualified B finding remains. New resting
and one-limb-unload evidence must distinguish layout failure, deficient force
control and insufficient contact mechanics, not assume any one cause beforehand.

## Front And Side

These deterministic **kinematic schematic renderings** use exact design/reference
joint points, the physical shoe boxes and finite hold outlines. Each view uses
the same metre scale across the historical reference and the two new designs.
They do not use a graphics context, interpolated trajectory, contact reconstruction
or dynamics. They are not physically validated photorealistic frames/videos.

![Front kinematic comparison](resting-layout-design-v1/front.svg)

![Side kinematic comparison](resting-layout-design-v1/side.svg)

![Sole and tread projections](resting-layout-design-v1/feet.svg)

The front is X-Z and the side Y-Z; side wall Y=0 and joint angles are labeled.
The upper limbs, pelvis, hips, knees and shoes are visible. The source foot inset
also makes the old wall standoff and new finite ledges explicit. Loaded patches
and force arrows are intentionally absent. Future GL/videos of real holds require
the separate export allocation and sealed integrated states.

## Restart Decision

**Do not restart PPO or Stage 1B optimization yet.** The redesigned references
resolve the demonstrated reach incompatibility at the desired seated height,
but have not established comfortable mechanical support or three-point readiness.

The [qualification protocol](../resting-benchmark-protocol.md) and
[unapproved 30-minute proposal](../../configs/macro2_resting_qualification_proposal_v1.json)
specify bounded whole-body search, two four-point holds, two genuine left-foot
unload tests, two medial-load probes, Native/MJX comparison and front/side exports.
All six Native starts are nonrefundable. No account or execution authorization
was created. Old unused time is not credit; all old halts remain binding.

Only after both layouts demonstrate sustained four-point support and real one-foot
unloading, with the other three supports valid and ready, should a separately
authorized teacher-free task learn to **reach and maintain** a resting region from
diverse valid starts. It must not imitate the old stiff controller or optimized
pose trajectories. Candidate references remain independent comparisons. Progress
requires measured arm/whole-body effort improvements against matched zero and
physical baselines, not a low pelvis, straight elbow or reward-only endpoint.

The current GPU stance class assumes eight holds/transfer targets. The new
four-hold worlds need a shared fixture selector, explicit new observation ABI and
strict model-bound qualification path before device use. Old checkpoint/model
hashes must not be bypassed. No sustained PPO, paid cloud, push, merge or Step 2
execution is authorized by this redesign.

## Reproduction

`scripts/analyze_resting_layouts.py` verifies 26 historical pins and sealed source
artifacts using immutable read-only SQLite access. Its CLI uses a private pure
geometry namespace to avoid the public package's eager physical imports. Analysis
generation ran with NumPy, MuJoCo, SciPy, JAX, Warp and PIL imports denied.

The new output directory `outputs/macro2-resting-layout-design-v1` contains
`report.json`, `comparisons.csv` and both shared MJCF XMLs. Report SHA-256:
`89bb21d6e59e3670099d364586f49e20a60d9017abf0c016b3c8b323c21857ed`.
The report binds source/proposal/XML/figure hashes and distinguishes measurements
from geometry. Existing evidence was never overwritten.

Fourteen tests passed with 43 guarded stepping/forward/inverse/related Native
entry points and filesystem writes denied. Checks cover exact FK versus authored
points, compiled ROM, inactive hand-only equalities, finite overlap, wall extents,
fixed worlds across profiles, reach proofs, pure SVGs and unapproved budget caps.
No force solve, integration, optimization, GPU or GL qualification ran. Independent
read-only review confirmed the geometry/proofs, provenance and evidence limits.
