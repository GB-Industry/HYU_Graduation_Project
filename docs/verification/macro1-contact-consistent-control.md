# Macro 1: Continuous Contact-Consistent Control

## Subsequent Native Outcome

The exact `10245cf` proposal below was subsequently approved and executed. Both
native LF/RF cases pass startup but reject alignment command 974; neither lifts
off, and the conditional chain is blocked. The campaign is now sealed and closed.
See [native results and the dynamics-aware formulation decision](macro1-contact-control-qualification.md).
The remaining sections preserve the **pre-qualification architecture/evidence
snapshot**: their "future", "not authorized" and deferred-controller statements
describe that earlier checkpoint, not current authority or physical success.

## Pre-Qualification Verdict

**Macro 1 remains IN PROGRESS.** The new explicit `tracking_mode="contact"` replaces
the independently filtered-root reference composition with a coupled motor/task
reference controller. Full changing-root foot protocols, moving-hand protocols,
and connected hand-to-foot and foot-to-hand reference prerequisites pass. This is
**nonphysical verification**, not new native transfer or climbing success.

No native episode, training, paid GPU work, simulator migration, push or merge was
performed. The last native campaign remains the two complete command-76 negatives
at `ef10278`, published before base `e681861`. All sealed evidence and spent
accounting are preserved. No milestone has been added.

The local **non-authorizing** source-bound proposal is
`outputs/macro1-contact-control-qualification-plan-v1/manifest.json`; its exact
checksum and verification handoff are recorded in
`outputs/macro1-contact-control-handoff-v1.json`. Neither artifact is approval.

`configs/functional_climbing_contact_control_v1.json` is a **future three-dispatch
proposal only**, with both authority flags false. There is no approval receipt or
new physical execution clock. The conditional chain remains blocked until both
new foot roles actually qualify in native physics.

## Architectural Decision

The old composition selected an independently smoothed root, solved essentially
exact foot IK there, and then asked the motor adapter and raw-root task gates to
accept that one candidate. It did not search the intersection of their constraints.
Separate translation and rotation bounds also omitted their combined foot-space
effect. Changing a filter gain or increasing a task tolerance would not repair
that composition or its capture/hold and phase-join problems.

The chosen replacement is a **raw-root-conditioned constrained reference layer**:

1. Author immutable phase-timed world tasks and a nominal posture/body guide.
2. Transport the accepted reference through measured root and desired task changes.
3. Select one motor knot inside reachable motor bounds and coupled contact/task
   tubes using bounded sequential convex projection.
4. Require exact nonlinear FK, the discrete motor/braking adapter and unchanged
   geometry gates before accepting a proposal.
5. Adopt reference history only after the authoritative interval completes.
6. Enforce exact motor stops and locked holds explicitly; physical acquisition,
   support, force epochs, fatigue and sustained readiness remain native-owned.

Alternatives considered:

| Alternative | Decision |
| --- | --- |
| Tune or separately tighten root-filter parameters | Rejected as the primary design: no coupled task/motor feasibility contract |
| Exact raw-root IK followed by clipping/shaping | Rejected: removes virtual-root lag but can still violate rate/acceleration or destroy contacts |
| Coupled projection of a virtual root | Viable narrower option, but retains unnecessary virtual dynamics and does not itself fix stop/hold/handoff semantics |
| Raw-root motor/task projection | Implemented; directly constrains executable coordinates and supports all four limbs |
| Inverse-dynamics QP or full nonlinear MPC | Deferred; higher force/model/solver cost is not yet justified by a native failure beyond the reference boundary |

The existing impedance controller, physical capability clamps and support allocator
are retained. No SciPy or accelerated backend was installed; the constrained
kernel uses NumPy and scratch MuJoCo FK/Jacobians. A local bounded solve can remain
unresolved even where another feasible solution exists. It is not a global
impossibility or globally optimal nearest-point certificate.

## Executable Contract

### Motor And Task Intersection

`src/boulder_v1/reference_control.py` provides `next_motor_bounds()`,
`validate_motor_knot()`, `ReferenceTask`, `ProjectionWorkspace` and
`project_reference()`. The decision variable is the next motor reference, **not an
actuated root**. Prospective waist/ancestor and limb coordinates are evaluated
together at the raw input root.

The reachable box preserves **0.5 rad/s speed**, **2 rad/s^2 acceleration**, compiled
ROM and the original **discrete** braking law. For rate `v`, interval `h` and
`A=2h`, the stopping distance is:

```text
N = max(1, ceil(abs(v) / A))
D_h(v) = h * (N * abs(v) - A * N * (N - 1) / 2)
```

The stopping goal must remain inside compiled ROM. Continuous `v^2/(2a)` braking
does not replace this law. A remaining fixed-horizon bound limits each motor's
ability to reach zero rate before the original stop deadline; the deadline is
not restarted after each measurement.

The bounded solver uses analytical Jacobians, affine vector-ball/halfspace
projections and the motor box during its search, followed by exact nonlinear
acceptance. No weighted penalty authorizes a hard-constraint violation. Stance
and landing retain **0.25 mm / 0.001 rad**; swing retains **2 mm / 0.01 rad**.
Feet use full SO(3); hands constrain point and normal, not a fictitious twist weld.
The original fixed-target normal/tangential and strict capture-normal bounds remain.

Emitted rates are exact scalar-motor secants. Unactuated reference rates are
exactly zero and nonmotor reference coordinates are retained. This also fixes a
real connected-replay bug: subtracting identical dense quaternion metadata through
`mj_differentiatePos` produced about `1e-17 rad/s` of fictitious root-reference rate.
Measured physical root velocity remains a separate input and is never zeroed.

### Persistent State And Phase Intent

`src/boulder_v1/contact_motion.py` carries immutable `ContactReferenceState`:
accepted motor/rate/derived-acceleration history, all-limb anchors and contact IDs,
clock/cursor, phase, continuation, departure and lock state. Unchanged anchors
survive hand/foot handoffs. `begin_contact_move()` requires the exact stopped
boundary; `finish_contact_move()` cannot replace motor history or another limb's
contact identity. Rebinding unactuated static-reference metadata is explicit and
does not substitute measured hinge positions or create physical contact evidence.

Resolved task transport compensates combined raw-root changes and follows the
authored next world task, with posture preference in the remaining freedom. For
timed preparation, root compensation preserves the nominal equilibrium bias
**inside the hard contact tubes** instead of projecting all six-task leg bias away.
`plan_timed_preparation(history_join=True)` joins the actual accepted reference
and nonzero reference rate, rather than requiring an old stopped geometric node.

`RootReferenceGuide` represents immutable **unactuated body intent** at the declared
phase clock. The same **20 mm / 0.05 rad correction limits** are checked against
that guide; they are not a permanent bound on total climbing displacement from a
source pose. This is an explicit new-mode semantic distinction from the old root
governor. The actual native **0.10 m/s linear / 0.50 rad/s angular root** and
**1 rad/s hinge** safety gates are unchanged. A guide is not achieved pelvis motion
or an injected root wrench, and cannot be replaced on each tick to conceal error.

### Complete Phase Joins

Alignment and capture in contact mode author world-frame task curves. Their
joint-space IK results are **nominal guides**, not pre-certified executable motor
sequences. Exact incoming motor history is retained separately and constrained by
the online kernel. Non-contact legacy modes keep their original representation.

Foot flight/reach bridges also use world tasks rather than misreading compensated
motor velocity at a frozen root. `reference_twist()` composes measured/declarative
free-root velocity with **reference**, not measured, motor rates. Timed world
bridge provenance is revalidated alongside nominal FK, full-shoe source progress
and the immutable bridge deadline.

Unloading transitions the moving source reference from its admitted compliant
geometry to a geometry-derived source-plane boundary before the original
`b >= 0.95` release window. The fixed anchor remains recorded. This is not a
manufactured actual release: native compression/contact identity still determines
separation, and any actual post-separation source contact remains an abort.
Late-UNLOAD pending departure and its rebind to the post-UNLOAD flight plan are
exercised by the full diagnostics. The source pair remains **unintended and
uncertified** during its bounded corridor; all other pairs retain their original
interval-clearance gates and the bridge-end clearance is at least 1 mm.

Hand release now checks **actual full-palm and reference interval clearance under
the post-detach mask before disabling the grasp**. Completing an outward reference
curve alone is not actual clearance. Failure leaves the source attached and the
move unqualified. THREE_POINT retains the authored world endpoint, not compensated
motors reinterpreted at a different root. REACH endpoint preference is authored at
its actual phase entry, consistently in production and diagnostics.

Capture preserves the original canonical target and all other anchors. The online
accepted motor sequence must reach **exactly zero rate** inside its fixed selected
stop horizon. Remaining foot LOAD time still uses the original **two-second blend**.
After lock, references stay bit-identical while changed-root tasks and geometry
are checked. Incompatible drift rejects; compensation cannot silently resume while
being called a stopped hold.

Both owners admit the **produced locked motors** at successful final readiness,
using the current root and current capacities on scratch. No measured-hinge IK
replacement is adopted. Returned intervals with valid time advancement retain
their executed reference history even if a warning or subsequent bookkeeping
rejects qualification. Discontinuous/recovered clocks instead retain explicit
issued-command information without inventing a valid reference-clock endpoint.

## Changing-Root Verification

All application imports and static queries run behind integration/split-step/
rollout, actor/checkpoint, child-process and protected-evidence write guards.
Only compilation, static FK/Jacobians, geometry and allocation queries are used.
No native transfer owner is run by the diagnostics.

Current binding: **233 source/config/dependency inputs**, **43 source modules**,
controller SHA-256:
`047d0200d3c400b7317c29974fabf6326bdf69f02461102bef966fb8cfe0b796`.
Full input-map SHA-256:
`c3188dbc59adfbe2b39748879a32930db2b8d0dcfa9a2684f9159b168b2977b9`.
Every successful row below matches this input map exactly, not only the controller.

| Current-Hierarchy Case | Accepted Reference Proposals | Interval Pair Checks | Wall |
| --- | --- | --- | --- |
| RH then LF | 35313 | 12642054 | 2303.307 s |
| LF then RH | 35311 | 12641338 | 2336.875 s |
| RF full protocol | 24300 | 9209700 | 1801.222 s |

Counts include the shared prefix once and **three alternative foot capture tails**;
they are not native intervals or one physical trajectory. Each case uses one worker,
at most 3600 s and 2 GiB sampled RSS. Peak RSS is below 300 MB for these cases.
Maximum emitted reference speed is approximately 0.31146 rad/s; peak acceleration
is `2.0000000000575 rad/s^2`, within the unchanged original floating-point acceptance
budget, not a newly widened limit.

Foot phases cover alignment, stabilization, unloading, lift, three-point support,
reach, landing, and early/middle/late capture followed by full LOAD, SETTLE and
final hold. All three capture branches stop in 1 s and retain the full 2 s LOAD.
Each departure includes **379 pending UNLOAD intervals** and **1100 bridge
intervals**, including descriptor rebinding and endpoint checks. Supporting hands
and the stance foot remain constrained throughout the reference protocol.

Moving-hand phases cover all-limb alignment, stabilization, load transfer, release
clearance and pre-detach admission, three-point support, the production
`endpoint_settle` approach policy, capture/stop, lock and final static admission.
Both connected orders retain exact motors, rates, derivatives, clock/cursor and
unchanged anchors at their handoff. These are **synthetic lifecycle declarations**,
not observed detachment, acquisition, compression or readiness.

The root prefix comes from the latest sealed native source and its five sparse
rows over 75 ms. Translation is linearly interpolated and quaternions use shortest
rotation interpolation; this is **not literal 1 ms native history or dynamics
replay**. The rest adds declared coupled multiaxis 0.3 mm translation / 0.2 mrad
rotation perturbations with a 7 s nominal period. Capture inputs explicitly return
to the capture-entry root through a declared 0.2 s C2 time warp, then remain fixed.
That settling is an **input assumption**, not a physical prediction or a command
to pause the actual body. Later primitives rebase relative perturbations continuously
at the exact generated handoff; no motor history or unchanged anchor is reset.

The post-initial measurement surrogate uses preceding accepted reference motors
and the declared root. It does **not** model attached-grasp compliance or actual
servo/contact dynamics. Support checks are same-pose constrained hypothetical
force-point allocations under the original 1 mm API, sole overlap/normal,
friction/capacity and motor checks; they do not manufacture actual support forces.
The legacy common inner banner mentions frozen-root diagnostics; the explicit
contact backend, changing-root input declaration and measurement law above define
the actual new protocol and do not grant physical authority.

### Adversarial And Plumbing Checks

`outputs/contact-control-locked-drift-v1/report.json` starts from the generated
stopped handoff and applies a smooth 1 mm root drift, peak speed **0.001875 m/s**,
well below the physical 0.10 m/s speed ceiling. The locked reference remains exact
for 360 proposals, then correctly rejects at **0.36 s** when its task tube is
exhausted. Rejection preserves the last accepted state and exposes no partial
command. It neither resumes compensation nor reports successful readiness.

The actual preflight wrapper at `outputs/contact-control-chain-wrapper-v1/`
completes in **2431.493 s**, with zero guard/resource errors and peak RSS
**299311104 bytes**. Startup/source construction, literal-source alignment,
complete changing-root connected reference protocol and handoff pass. Its status is
correctly **DIAGNOSTICS_COMPLETE_BLOCKED** solely because the two new native foot
prerequisite witnesses do not exist. This is a staged execution dependency,
not permission to reuse historical failures or synthetic success as those witnesses.

### Regression

`outputs/contact-control-nonphysical-v3/report.json` passes **997/997 selected
checks across 55 bounded shards / 48 explicit modules**, with **zero failures,
errors, skips, exclusions or guard violations**. Wall is **1437.558 s**; peak
sampled worker-tree RSS **1661759488 bytes**; longest shard **223.760 s**. The
unchanged limits remain 300 s/shard, 1800 s total and 2 GiB, one worker.

The campaign orchestration module is split by existing class while preserving
**every original test ID**, rather than extending its timeout or dropping tests.
The formerly excluded core-37 freeze test now validates the complete current
source inventory and is selected again. This is still **not** an unrestricted
repository/native-suite pass.

Earlier failed diagnostics remain preserved: the overly center-specific source
support-point check, the old literal-cap test assertion, the large-module timeout,
and the connected nonmotor-rate failure are not overwritten or promoted. Early
positive snapshots predate integration fixes and are superseded by the exact-map
cases above.

| Current Receipt | Raw File SHA-256 |
| --- | --- |
| Selected regression report | `a962c74a21050a940ddf0895d7ac38335c08528b51b5cee728f488d6a4302c54` |
| RH then LF report | `4a36103db559a1570c0e24292e72416597411119125c06732ef01a7432cb23e1` |
| LF then RH report | `652236dccaad19c11e52a219458de4e3ef14c73b99c2228bcbba537f9e0caeda` |
| RF report | `da54af9b2e05fe9bc33f4256393eac044b93233dba9d5c7d1a0e16ef7a6836d9` |
| Locked-drift negative report | `f9dcfb8728670a348ab6c7bfbe92aa7d106d829df6736103e7e9b02e200d085f` |
| Production chain wrapper summary | `d18685826163f3a38c9d0262cc3a3718fd5c9c9be086fbcf147aa2eaa001bd03` |

## Limits And Qualification Proposal

There is no universal contact-compatible future-stop proof for arbitrary changing
roots. The controller checks current nonlinear feasibility, motor stopping
viability and exact deadline/lock behavior. Future motion can invalidate that
intersection; the correct response is a terminal rejection, not a delayed clock
or relaxed tube. The positive capture tests assume settling; the locked-drift
counterexample demonstrates that limit explicitly.

Actual point-grasp response, unloaded source separation/non-recontact, touchdown,
two-second physical loading, slip, fatigue-adjusted support and fresh native
readiness remain **unverified for this controller**. Total impedance-plus-feedforward
torque headroom and dynamic body progress are not certified by static allocation.
Nonstationary preparation retains posture bias and bound body intent, but actual
pelvis/COM tracking and the prepared C/D and six/eight-move climbing tasks are not
qualified by the stationary prerequisite protocols.

Propose **one staged native qualification campaign**, only after new explicit
approval and a committed source-bound freeze:

1. `LF-contact-1ms`: one complete actual LF transfer.
2. `RF-contact-1ms`: one complete actual RF transfer.
3. `RH-LF-contact-chain-1ms`: only after both same-controller foot roles qualify;
   an actual no-reset hand then foot prerequisite, with exact reference/contact
   handoff and fresh readiness.

Maximum **3 dispatches / 6 h shared wall / 2 workers / 4 GiB whole-tree RSS /
5400 s per episode / 3600 s per preflight / 900 s publication reserve**, no retries
or controller refinement slots. These are **future proposed limits**, not an
extension of any prior approval or clock. The larger preflight allowance covers
the measured 2431 s connected reference assessment; the episode reservation covers
the complete two-transfer native contract rather than a short boundary probe.
All three roles are explicitly **prerequisites**, with no pelvis-rise claim; even
a positive chain cannot set `functional_demo_qualified=true`.

Acceptance still requires actual startup safety over the whole hold, admissible
native contacts, source release and no recontact, unchanged motor/ROM/rate/
acceleration/clearance gates, actual touchdown/acquisition/loading, supported
fatigue ownership and sustained final readiness. Preserve complete positives,
negatives and incomplete spend, independent audit and saved native recordings.
If either foot prerequisite fails, do not spend the conditional chain slot or
substitute another physical job.

Only after these prerequisites should prepared connected climbing with actual
root rise, longer sequences and a genuine native demonstration be qualified.
**Macro 1 stays open until continuous climbing is actually demonstrated.**

## Sealed Evidence Preservation

No closed native file was added, removed or edited. Inventories use relative-path
ordering and `file_sha256 + "  " + relative_path + "\n"` concatenation:

| Native Tree | Files / Bytes | Aggregate SHA-256 |
| --- | --- | --- |
| Latest alignment qualification | 54 / 15704099 | `2bde7705139dc3d025ea0fe98ba16aa9da941f36ec8498179954fc87482e2678` |
| Prior continuation | 53 / 15031699 | `7a59b7e0faeafa651f827d3fbd9e874c7588d16aed6e08d9d919d7ec2924a8d1` |
| Original qualification | 122 / 42175219 | `9f13b8fd4bef52f4f2ce39b458ec6961bbcfd1b4001fef9971ca42257ddbb97b` |

All three manifest hashes are explicitly execution/refreeze-denied. Future proposal
validation ceilings do not alter their original limits, approvals, clocks or spend.
Local ignored verification artifacts are not shipped by source commits; their
presence and hashes remain necessary for reproducing the data-dependent checks.
