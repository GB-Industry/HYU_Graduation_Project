# Resting Benchmark Protocol

**Status: proposed, not authorized.** The machine-readable companion is
[`macro2_resting_qualification_proposal_v1.json`](../configs/macro2_resting_qualification_proposal_v1.json).
Neither file is an authorization receipt, an executable Supervisor, or permission
to create an account. No physics, optimization, rendering, GPU work or training
is performed by this protocol change.

## Scope And Evidence

The question is whether two compact, independently fixed layouts can support a
real resting stance, a genuine one-foot unload, and a measured medial sole-load
probe without changing the rig or its physical gates. A desirable geometric pose
is not equilibrium, low effort, comfortable rest or a safe transition.

`src/boulder_v1/resting_layouts.py` provides:

- `layout_design('symmetric'|'asymmetric')`: fresh arithmetic design values.
- `resting_scene(layout)`: the fixed baseline-designed four-support world.
- `make_resting_fixture(profile=None, timestep=.002, layout=layout)`: compilation,
  fresh unadmitted data, a separate seed, and metadata. The returned data is not
  seeded, settled, captured or force-evaluated.

The reported existing verification is geometric construction, compiled ROM and
forward kinematics under strict no-force guards. It is not rerun or extended by
this documentation. Forces, effort, equilibrium, contact admission, unloading,
transitions and Native/MJX parity remain **UNMEASURED / UNQUALIFIED**. The factory
declares zero source compression and does not retarget changed profiles.

## Fixed Layouts

These are the current compact designs, not the earlier taller proposal. The
following values are approximate descriptions; the source arithmetic and its
hash, not rounded coordinates in this table, define construction. Coordinates
are right-handed world metres: X lateral, +Y into the wall, +Z up.

| Quantity | Symmetric | Asymmetric |
| --- | --- | --- |
| Root position | `(0, -0.597647056, 0.803934065)` | Same position |
| Hand-hold centers | `(+/-0.21, -0.020, 1.477549)` | Same centers |
| Hand-site anchors | `y=-0.046` | Same anchors |
| Foothold center Y / half-size | `-0.075` / `(0.060, 0.075, 0.030)` | Same depth and half-size |
| Foothold top Z | `0.267934065` both feet | Left raised `0.0574`; right unchanged |
| Pelvis yaw / waist counter-yaw | `0 / 0 deg` | `12 / -12 deg` |
| Surface-relative shoe yaw / sole tilt | `0 / 0 deg` both shoes | `0 / 0 deg` both shoes |
| Elbow flexion | About `17.19 deg` | About `17.19 deg` |
| Knee flexion, left / right | About `82.15 / 82.15 deg` | About `86.34 / 86.07 deg` |

The hand spheres and foothold boxes terminate flush with the wall front at
`y=0`. There are four support holds only, no transfer targets or route. The
shared builder retains the `nq/nv/nu=32/31/25` free-root rig and creates four
inactive hand point-connect candidates: two hands times two hand holds. There
are no foot equalities. These counts are structure, not physical qualification.

Freeze each layout's scene, hold order, contact intent, profile, XML and seed
identity before any approved search or evaluation. Whole-body candidates use the
same fixed scene; do not move holds per pose or morphology to manufacture reach.
Do not change the historical high-reach world, C0 starts, rejected starts, banks,
checkpoints or reports. New candidate IDs belong to these new layout IDs.

The body, box shoes, unilateral feet, bounded hand grasps, friction, compiled ROM,
torque/capacity, slip, reference-rate, acceleration and actual-speed limits remain
unchanged. No heuristic shoe-geometry fix is justified yet. Medial bottom-edge
loading is partly representable by the existing box; yaw alone does not establish
edging, and the rig does not supply specialized rand or deformable-toe mechanics.

## Authority And Budget

Execution requires explicit user approval bound to the final proposal, this
protocol and frozen input/source hashes. After approval, a **new Supervisor must
be implemented and independently verified nonphysically before account creation
or activation**. Existing Supervisors are not implicitly extended to this plan.
No new account or authorization receipt is created now.

| Work | Proposed active-runtime ceiling |
| --- | ---: |
| Bounded whole-body pose authoring / optimization | 420 s |
| Six Native qualification starts, at most 120 s each | 720 s |
| Matched GPU parity and qualification | 480 s |
| Future front/side GL or video export, including encoding | 180 s |
| Aggregate | **1,800 s** |

All ceilings are conjunctive. Charge process start through verified cleanup and
sealing, including imports, compilation, admission, optimization, failed starts,
preparation, evaluation and encoding. Keep five seconds of cleanup reserve inside
every job cap. Idle time outside jobs is not active runtime. Unspent stage time
does not authorize reassignment, retries or another campaign.

At most one expensive worker and one GPU job may run at once. At most two
application processes include that worker and one serial compiler/encoder child;
include the entire tree in accounting.
Tree RSS is at most 4 GiB; total-device VRAM at most 5 GiB with at least 1 GiB
free. Monitoring is sampled enforcement, not instantaneous memory isolation.
The proposed cost is zero. Cloud, paid resources, push, merge and all training,
including sustained PPO, BC and imitation, are excluded.

Native reservations are nonrefundable, including failed launch, admission or
reset. Each of at most six starts has a 120-second cleanup-inclusive wall cap
and at most 8,000 integrated intervals including preparation, at 2 ms. This is
at most 48,000 intervals overall, not six reusable slots. The fixture can compile
at 1 ms, but separate 1 ms confirmation is not in this six-start proposal.

Each trial includes 2.5 seconds of real preparation and at least six scored
seconds. Probe criteria must be demonstrated within an actually completed
scored window; a short failed prefix cannot win on lower effort or work. Runtime
and interval maxima are not promises of completion. Preserve failures and mark
dependent cases unrun when a cap or prerequisite prevents execution.

Any new resource, integrity, monitor or unknown-cleanup violation must stop all
heavy execution with a create-once persistent first-cause marker. No automatic
retry, halt clearing, budget reset or extra Native episode is permitted.

## Historical Preservation

Preserve 26 pins without copying a second large flattened inventory:

| Input | Expected SHA-256 |
| --- | --- |
| `configs/stage1_authorization_v1.json`, whose `old_account_sha256` contains 22 pins | `883d3aec26a5cf41027a9a9abd169bc7ddf4037e678cba50e993f50ec0791dc5` |
| `outputs/macro2-stance-stage1-v1/ledger.sqlite3` | `033ecdfcb3c1cb81995ddebd5c2c3f19350b2bad45fbd219c60258dfbad6479f` |
| `outputs/macro2-stance-stage1-v1/analysis-v1/report.json` | `804bac6b6910f4001e7b9e90f4fc378f635aad20f24ebbc885a0ec03f6a24dde` |
| `outputs/macro2-stance-stage1-v1/CLOSED.json` | `69791ecdcd4f17156d0f08998da609481b8f0665dd4c9e276269044ee8efd56f` |

The proposal records canonical absolute paths for these four additional pins.
Verify the inventory file's bytes, expand its 22 entries, and verify those entries
plus the four Stage1 pins before dispatch and after cleanup. Do not call a closed
account's `status`/`get` or write-capable ledger APIs. Read-only stdlib hashing is
sufficient; if SQL is needed, use `mode=ro&immutable=1` with no application imports.
Stage1's unused approximately 2,964 seconds are **not credit** for this proposal.

The layout source hash is separately pinned as an input. Approval must also bind
the final proposal/protocol, controller and new ABI implementation hashes. A source
change invalidates that frozen execution manifest; do not silently replace it.

## Pose Authoring Gate

Under a future approved 420-second stage, consider whole-body neutral,
left-hip-turned and right-hip-turned families for each layout. At most one bounded
optimizer invocation per layout/family is proposed, six total. Freeze finite pose
domains in the approval-bound manifest before any run. Each optimizer is capped
at six iterations and 40 objective evaluations, each IK solve at 48 iterations,
each bounded allocation estimate at 2,000 iterations and startup assessment at
four iterations. All body motors may contribute within their original limits.

Elbow flexion of 10-30 degrees and knee flexion of 70-110 degrees are **soft
posture diagnostics**, not additional mechanical success rules or reasons to
relax ROM. The authored asymmetric seed's 12-degree pelvis yaw and opposite waist
yaw are construction choices, not a prescribed optimal resting orientation.
Report upper/all/leg normalized effort estimates and tradeoffs rather than
maximizing foot force or enforcing straight arms or edging.

Exact finite overlap/capture, collision clearance, bounded support estimates and
startup assessment remain necessary authoring checks after approval. A planned
reaction or instantaneous torque estimate is not a measured physical force,
equilibrium proof or sustained readiness. Apply only legitimate bounded motor
control; never inject planned reactions, foot welds or a root wrench.

Freeze one four-point source per layout and the probe references before physical
evaluation; retain all candidate/rejection records and the declared selection
rule. Optimized static poses are comparison references only, not imitation labels,
an existing stiff trajectory, or proof that a transition to them is safe. Probe
motion must evolve through real integration, not state projection or teleporting.

## Native Qualification

| Case | Layout | Task | Prerequisite |
| --- | --- | --- | --- |
| `symmetric_four_point` | Symmetric | Four-point hold | Admitted frozen candidate |
| `asymmetric_four_point` | Asymmetric | Four-point hold | Admitted frozen candidate |
| `symmetric_left_unload` | Symmetric | Left-foot unload | Same-layout four-point pass |
| `asymmetric_left_unload` | Asymmetric | Left-foot unload | Same-layout four-point pass |
| `symmetric_left_medial` | Symmetric | Left medial-load probe | Same-layout four-point pass |
| `asymmetric_left_medial` | Asymmetric | Left medial-load probe | Same-layout four-point pass |

This is one case per layout in each category, not a grid of free retries. The
left foot is the declared probe limb in both layouts, including the raised left
foothold in the asymmetric layout. No right-foot or bilateral qualification follows.

### Four-Point Hold

Require a completed six-second scored hold after preparation, at least 99.9%
valid contact coverage at both applied and endpoint epochs, at least 90% stable
time, no physical or operational failure, and final continuous readiness of at
least 0.5 seconds. Both feet must provide real eligible support, with force >5 N,
slip <=0.01 m/s, friction compliance and both existing normal-alignment gates
>=0.9. Hands retain their original reaction/capacity and capture checks.

### One-Foot Unload

For at least 0.5 continuous seconds, require all of the following at both applied
and fresh-endpoint epochs:

- Genuine finite shoe/source-hold signed separation **>0.0002 m**; a moved site,
  infinite-plane clearance or changed assigned-contact label is not sufficient.
- Zero assembled physical contact rows for the unloaded foot, total measured foot
  normal force <=1 N, and measured external foot-force resultant norm <=1 N.
  Include all foot collisions, not just the named source or canceling vectors.
- Both hands and the right foot remain valid on their declared supports, with
  original capacity, >5 N supporting-foot load, friction, normal and slip gates.
- Sustained task-specific three-support readiness: root linear speed <=0.02 m/s,
  root angular speed <=0.05 rad/s, every hinge speed <=0.10 rad/s, and no unintended
  loaded contact, warning, nonfinite state or physical-limit violation.

Implement a separately named three-support readiness contract for this task. Do
not weaken or falsely report the legacy `ReadinessTracker`, which requires both
feet supporting. Record legacy four-point readiness and three-support readiness
separately. A commanded unload, preload estimate or one low-force endpoint is not
the required physical proof.

### Medial-Load Diagnostic

Use actual eligible sole contacts and `foot_realism.contact_style` semantics:
local +X is medial on the left, -X on the right; the outer 20% band starts at
normalized medial coordinate 0.6. For at least 0.5 continuous seconds at both
epochs require eligible normal load >5 N, medial load fraction >=70%, and
normalized medial force centroid >=0.5. Retain the sole-local bottom filter
`z_normalized <= -0.8`, availability flags, slip <=0.01 m/s, friction and both
normal-alignment gates. Maintain valid four-point support and sustained readiness.

The helper field `cop_normalized` is a normal-force-weighted sole-local centroid,
not a general COP/ZMP stability certificate. Balanced box corners, sidewall
contacts, ineligible points and requested angles cannot substitute for measured
medial load. **There is no yaw requirement.** Report surface-relative yaw, initial
yaw, excursion and sole tilt separately; Stage1's raw world-XY toe heading and
reported yaw range are not interchangeable with absolute surface-relative yaw.

Retain failed probes and unavailable measurements. Even a passing diagnostic
does not prove arm-efficiency benefit, comfortable rest or human-style naturalness.

## Native And MJX

Current `GpuStanceEnv` hardcodes the old eight-hold baseline path. It cannot load
these four-hold XMLs merely by changing a pose bank. Before approved GPU work,
implement and nonphysically verify a shared fixture selector, a resting-task path
without the old target assumptions, and an explicit **new observation ABI**.
Bind hold/equality order, observation layout/size, profile and model hashes. Never
bypass `validate_pose_bank`'s XML-hash check or reinterpret old checkpoints.

Match body and physical parameters, exact XML, controller/reference/rate history,
contact intent, per-native-interval sample-held controls, preparation protocol,
fatigue and metric definitions. Start from the same declared cold state, or a
separately documented matched preparation; do not copy a backend's settled state
and claim identical prior dynamics. Integrate MJX independently rather than
overwriting qpos from recorded Native histories. Use at most one GPU world and
zero training updates, within the aggregate 480-second stage.

Use all six recorded Native cases as reference histories, including negatives;
do not spend an unapproved seventh Native start on parity. Preserve the Native
CCD oracle and declare the backend collision options. Stage1 used native collision
mode; an older 0.2-second analytic-BOX frontal comparison does not qualify these
layouts or justify switching collision algorithms or solver settings silently.

Retain existing numerical tolerances: joint/root position 0.002 rad/m, hinge/root
linear velocity 0.05 rad/s or m/s, torque 0.001 Nm, foot normal force 30 N, loaded
slip 0.002 m/s, hand reaction 20 N, stamina 1e-4, and signed external-force component
30 N. Require matching physical pass/failure decisions, support identity, contact
presence and readiness. Both backends must independently satisfy the physical
gates: a 30 N parity tolerance cannot override the 1 N unloading limit.

New patch-location/medial-fraction comparisons need quantitative tolerances frozen
before approval; do not choose them after seeing discrepancies. Compare both
force epochs and record all differences. If software, instrumentation, resources
or parity is unresolved, stop and report missing coverage rather than weakening
the gate or assuming full qualification from shared XML.

## Measurement Contract

Record every actual Native interval, including preparation, failed/terminal
intervals and exact scored windows. Preserve applied-interval and fresh-endpoint
epochs separately. GPU comparisons use the same definitions and sampling.

- Identity: layout, candidate, task, limb, scene/XML/profile/controller/ABI/source
  hashes; native interval index, start/end times, actual durations and failures.
- State/control: qpos/qvel, accepted reference/rate/acceleration histories,
  commanded and applied motor torque, original limits and saturation.
- Effort: per-joint RMS torque in Nm; time-mean and integral of summed squared
  capacity-normalized torque for the ten upper motors, all 25 motors and twelve
  leg motors. Report waist separately. These are effort proxies, not metabolism.
- Foot geometry: both shoes' world poses and END sites, toe/sole axes, surface
  normals, surface-relative yaw and tilt; finite source gap and contact row counts.
- Contact patches: real points/normals, eligibility, world/normal force, slip and
  friction use; sole-local centroids, toe/heel/medial/lateral fractions and
  availability for both feet at both epochs.
- Support: signed four-limb world vectors and vertical forces, hand equality and
  collision contributions separately, bodyweight, COM acceleration and force
  closure. Planned reactions stay explicitly separate from measured forces.
- Posture/readiness: pelvis/root world poses, orientation in degrees with declared
  frame and Euler convention, displacement/speeds, elbow/knee angles, fatigue,
  capacities, physical violations and distinct four-/three-support readiness.
- Quality: mechanical work and native sampling provenance; do not infer zero
  effort from zero work, maximize foot share, or rank truncated failures as wins.

Use the same frozen source/controller/horizon for any within-layout comparator.
Different optimized initial poses are pose comparisons, not identical-start
policy comparisons. Historical Stage1 comparisons are descriptive: these layouts
change more than height, including root/hand geometry, foothold depth and four
versus eight holds. They cannot establish a same-world causal improvement.
Existing Stage1 GPU traces retain poses/controls and aggregate force/effort data,
not recoverable per-contact medial histories. Fresh force reconstruction requires
new authority and is not read-only historical replay.

## Front And Side

Separate pure offline SVG work may project the arithmetic design points into
X-Z frontal and Y-Z side views, with axis/wall direction, layout and dimensions
labeled. Label every such image **GEOMETRY ONLY; NOT PHYSICS; FORCES AND EFFORT
UNMEASURED**. It may show original versus new layout geometry, but no inferred
force arrows, equilibrium, unloading or efficiency. No SVG is generated here.

Future GL/video export has only the proposed 180-second ceiling and requires
approved supervision. Reuse saved-state kinematic display patterns, not simulation
renderers: no `mj_forward`, force reconstruction, integration, actor or optimizer.
Use shared framing across comparators within each view, literal past-sample
timing, original states and visible terminal freezes. Native/MJX panels must carry
their backend labels. Front/side images alone do not certify medial loading; a
shoe-local inset can display recorded patches when available. Label wall hiding
or transparency as display-only; physical geometry remains unchanged.

## Promotion And Checks

Task preparation remains inactive until **both layouts** pass physical four-point
holds, **both layouts** demonstrate genuine one-foot unloading with the other
three supports valid and ready, and approved Native/MJX parity passes. Medial
results remain a separate reported diagnostic, including negatives. A failed
medial trial is not silently dropped or relabeled as successful edging.

Only after those gates may a new bounded teacher-free phase be proposed. Training
requires **separate explicit authorization** even if qualification passes. No
existing stiff trajectory, optimized-pose imitation target, replay prior or
automatic Step 2 continuation is included.

Relevant existing interfaces for later reviewed implementation are
`initialize_static_reference`, `assess_static_startup`, `execute_static_hold`,
`ReadinessTracker`, `validate_pose_bank`, and the `foot_realism` helpers. Admission,
startup and hold APIs perform physical work and must not be invoked now.

`tests/test_resting_layouts.py` requires guards for forward/inverse/Skip and step
aliases before application imports. A stepping-only
`run_reliability_tests.install_guards()` is insufficient for this no-force scope.
Later CPU-math/fake-owner checks can extend `test_foot_realism`,
`test_gpu_stance_env`, `test_stage1_worker`, `test_stance_pose` and
`test_stage1_video` contracts without claiming physical evidence. Existing export
guards select EGL and are not permission to create a graphics context now.

Validation for this two-file change is ordinary stdlib JSON/document checks and
read-only hashes only. Do not run application imports, fixture compilation,
optimization, physical tests, GPU discovery, rendering, training, closed-account
APIs or account creation as a documentation check.
