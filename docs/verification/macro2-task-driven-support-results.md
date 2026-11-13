# Task-Driven Support Results

## Outcome

**The task redesign is implemented, but the physical/research campaign is incomplete.**
The one independently supervised account halted on its first Native qualification
attempt because of an adapter integrity-guard misuse. The error is fixed offline;
the STOP remains binding. No second account or expensive retry bypassed it.

Implemented work includes explicit limb/contact goals, real destination holds,
movement-specific layout candidates, static source admission, generic support
control, Native/GPU task owners, teacher-free learning/evaluation adapters, and
geometry-aware camera export. These interfaces and unit tests are **not dynamic
qualification, learned capability or a verified visible-camera result**.

Account: `outputs/macro2-task-driven-support-v1`.
[Machine-readable audit](../../outputs/macro2-task-driven-support-v1/analysis-v1/report.json),
[mechanical reassessment](macro2-contact-task-reassessment.md),
and [frozen protocol](macro2-contact-task-protocol.md).

## Fundamental Reassessment

The old compact symmetric 15-degree layout is a four-contact resting benchmark.
Its successful resting checkpoint does not determine which contact should move
next. Earlier controls demonstrate that foot release is possible under specific
controllers, not that isolated release is useful without a destination. Previous
PPO failures do not prove mechanical impossibility or that hand reaching is easy.

The previous 718-feature branch always selected a foot, treated prospective targets
as metadata and retained both hand endpoints in its posture primitive. A hand label
therefore did not implement actual hand reaching. The new task layer removes this
mismatch without deleting or retroactively redefining old release experiments.

Whether the compact arrangement supports a useful hand reach more robustly than a
foot move **remains physically unverified**. Geometry and static source admission
justify the comparison; they do not answer it.

## Task And Contact Definition

`contact_task_v1` declares the selected limb, actual compiled target, current source
contacts, required contacts during motion, and desired supported state afterward.
Measured contacts, desired support and planned force masks are separate.

| Task | Required Support | Goal |
| --- | --- | --- |
| Rest | Both hands and both feet; no moving limb | Acquire an explicit supported root region, then stabilize |
| Hand preparation/unload | Both feet and both attached hands | Actual selected-hand relief and destination-reference feasibility |
| Hand release/reach | Both feet and the other hand | Actual detach/separation; actual target capture for transfer |
| Foot preparation/unload | Both hands and both feet until release is required | Actual selected-foot relief and destination-reference feasibility |
| Foot release/target move | Both hands and the other foot | Actual separation; target acquisition/loading for transfer |

Rest/hand tasks do not require foot release; foot tasks do not require hand release.
Attached unloading is not release. No nonselected required support may be dropped.
Full endpoint/ROM feasibility is evaluated at both measured root poses without
fractional-target fallback or root projection. It is not path, collision, future
support or landing certification; actual continuation remains stronger evidence.

The observation has **636 features**: task/limb identity, real geometry, measured and
desired contacts, commands/windows, root-region intent and endpoint feasibility.
Zero-load hands encode finite unavailable policy ratios without fabricating relief.
Nine task-space coordinates control virtual body XYZ/yaw, target progress,
normal/tangent offsets, support intent and a separate grip request. Analytic
coordination outputs bounded hinge-rate requests, never root writes or reactions.
This is reduced task-space authority, **not independent 25-motor learning or a
mandatory named technique**. No positive-controller trajectories become BC labels.

## Actual Static Admission

The anchor preserves the old source four and adds four real targets. Hand targets
start 60 mm outward/40 mm upward; footholds start 130 mm outward/60 mm upward with
at least 25 mm authored lateral shoe-envelope clearance. The complete eight-hold
model is new; none inherits old dynamic qualification.

The foot-support/asymmetric candidate raises hands and nominal root by 100 mm,
narrows foot span to 0.90, and retains hand/foot height asymmetry. Less-crouched legs
and a greater hand-to-foot moment arm are hypotheses, not feasibility proofs.
There is no horizontal foot-between-hands veto: full force/moment equilibrium,
friction, grip capacity and motor bounds remain the physical screen.

| Job | Layout | Admitted Starts | Static Optimizer Calls | Dynamic Qualification |
| --- | --- | ---: | ---: | --- |
| `055ab1695fa643199b53ba089d46ae32` | `movement_anchor` | 3 | 17 | False |
| `2c5955bc887b4a13a9807ee35e4e9e84` | `asymmetric` | 3 | 18 | False |

Authoring really compiled Native models and performed geometric/static-force
admission. It did not integrate qualification trajectories. These are six cold
starts, not optimized motion labels or sustained three-point support. Independent
train/validation/test layouts were defined, but only the two banks above were
authored. No learned heldout-layout or pose-generalization result exists.

## Mechanics And Edging

The allocator uses explicit LH/RH/LF/RF-to-LF/RF/LH/RH conversion. Its low plan
excludes the selected hand or foot; topology/grip changes invalidate caches. Planned
forces only derive motor torques. Existing lifecycle owners detach/capture hands;
feet remain unilateral, not equalities.

Both-epoch separation, negligible selected load, legitimate remaining support and
continuous stability remain required for release. Foot transfer additionally
requires actual target support, 0.1 s acquisition and 2 s loading with a concurrent
final stable window of at least 0.5 s. Original ROM, strength, root/hinge speed,
friction, 0.9 alignment and 0.01 m/s loaded-slip limits are not weakened.

The 80 x 190 x 36 mm BOX shoe is unchanged. Proposed one-foot 3/5/8-degree roll
probes measure actual outer-band sole load: >=70% side fraction, signed centroid
>=0.50, >=15% actual body weight, and >=0.5 s both-epoch stable support. Medial is
local +X on LF and -X on RF, not a yaw angle. Neither edge is universally rewarded.
**No edge pose or loaded-edge dynamics was tested in this account.** Historical
short edge traces and sustained-support failures remain unchanged.

## Learning And Evaluation

The pipeline gates teacher-free scratch PPO on independent Native/GPU source/task
qualification. Initial hand/foot categories use their appropriate registered
layouts; expansion requires per-operation/per-limb competence on seen and distinct
validation geometry. Existing Natural Rest checkpoint100/459 remains an exact
original-world baseline; old Stage2/718 actors are separate evidence, never silent
636 migrations. Genuine new-ABI prior panels require authenticated frozen actors.

**No GPU physics, PPO job, learned checkpoint or learned interaction was admitted.**
The 35 optimizer calls are source authoring, not PPO. No new task-specific success,
effort/work/jerk, learned recovery, heldout generalization or Native/GPU conformance
measurement exists. Canonical/new actor interfaces are implementations, not results.
Native closed-loop 636 inference remains explicitly unsupported. Historical learning
counts are not attributed to this account.

## Cameras And Quality

The old 315-degree view can look through the opaque wall. The new `behind_climber`
eye is derived from the authenticated accessible wall plane/normal; `rear_oblique`
adds a lateral component on that side. Walls stay opaque. Shared framing and
wall-only landmark rays are tested. Export supports synchronized actual comparator
panels, recorded contact/load/phase labels, terminal freezes, and MP4-decoded PNGs.
It does not recompute forces or change physical states.

**No new video or decoded frame was exported or pixel-inspected.** The camera
implementation is not a verified visible fix, and old videos are not relabeled.
Task-matched quality gating rejects failed outcomes as cheap/naturalness wins.
Transient arm effort, body direction and hip rotation are not universal errors.
No new efficiency/naturalness result can be inferred without physical outcomes.

## Terminal Integrity Failure

The account has four admitted jobs: a monitor, two static authors, and failed Native
attempt `89c8ab183f9f412884ed8929f8dbe138`. Charged runtime is **87.784095 seconds**
against a 24-hour cap. The immutable STOP is:

```text
Stage1 worker: Worker must not precreate supervisor.json
```

The archived `_producer` called `supervisor.integrity(parent_job)` on sealed bank
producer `055ab1695fa643199b53ba089d46ae32`. That API checks **live worker output**
and forbids worker-created supervisor receipts. The terminal parent already had
its legitimate launcher-written receipt, so the wrong context raised
`HardViolation` before Native episode charging/backend setup. This was an adapter
implementation error, not evidence that the Native worker fabricated a receipt
or that the proposed layout failed dynamically.

No final Native worker counter/qualification receipt exists. Its accounting
counters remain unknown; the archived control path separately proves integration
was not reached. Missing artifacts are not treated as zero-meter receipts.

The offline fix validates terminal parent identity, source/config fingerprint,
requested seals, captured source archive and result without applying a live guard
to a completed parent. Tampering still raises `HardViolation`. Seven regressions
use real temporary supervisors and launcher-written parent receipts; a forbidden
receipt in a live child still triggers the unchanged original guard and temporary
STOP. Global lifecycle checks were not relaxed.

The real STOP remains intact. No second account, reset or expensive retry followed
the fix. Unused arithmetic time does not authorize reopening the account.

## Preservation And Reproducibility

Read-only analysis verifies **8006 historical byte pins**, four exact source archives
and their members, current artifact inventories and authority binding. SQL is
immutable/read-only SELECT-only; no stopped-account Supervisor API is used.

| Identity | Value |
| --- | --- |
| Task baseline commit | `e81019aa8432e2273ac6e78ab860c85ab106cc24` |
| Task source tree | `53ef5b9db1dff2a0376deea17d120945fe55a2f7` |
| Base source-inventory SHA256 | `f43b92cfea13d0c8578dbe1a15b7ccd46d095cb004b267000da152063206be95` |
| Authorization commit | `18d1876` |
| New ledger SHA256 | `7d297f2d9d9804ddf59ff84160a67c81c900b8f97609c24a7724ccba2c6c4a2b` |
| New STOP SHA256 | `09158c9552dd35919f530b1f027644daa66dab2a088893e7c6905889ff596565` |
| New authorization SHA256 | `4ec7072dc50ffdf83ce02220bb6c888328e83217b88ecde429d09fd31955ecf5` |

Per-job archives preserve the actually executed pre-fix code. The later fix is
not falsely claimed as executed. Saved peaks are 292147200 bytes RSS, 905969664
bytes device VRAM and 35 C, below the 8 GiB/5 GiB/83 C authority limits. Samples do
not prove continuous isolation; the stop was not a memory or thermal exceedance.

Frozen Macro1 and all old ledgers, quotas, stops, reports and source banks remain
unchanged. No paid compute, push, merge, legacy Stage3 or High-Level campaign ran.

## Readiness

The final offline regression groups pass **348 tests**: 104 CPU-JAX/pure geometry,
task/mapper/environment/allocator tests and 244 worker, Native-fake, edge, legacy,
camera/video, immutable-analysis and synthetic-supervisor tests. Seven sealed-
producer integration regressions use actual temporary supervisors, without real
workers or physics. None re-executes the halted real campaign. Whitespace checks
pass, and frozen Macro1 remains clean.

The conceptual mismatch is addressed in code and static candidates. Whether the
contact strategies are useful and dynamically feasible is still a physical research
question. Verified new three-point support, loaded edging, teacher-free capability,
multi-layout/heldout generalization, Native conformance and inspected corrected
videos are **not delivered**. Readiness for goal-directed transfer or later
High-Level integration is not established. The offline fix neither creates new
execution authority nor erases the terminal stop.
