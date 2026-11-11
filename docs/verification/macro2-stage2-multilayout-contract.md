# Stage 2 Multi-Layout Contract

**Historical preparation:** the sections below describe the earlier offline-only
turn. A later explicit grant created the Stage 2 implementation/account. See the
[campaign closeout](macro2-stage2-campaign.md): that account is now halted and its
partial results do not meet this contract's full unloading/generalization target.

Base `d2b6d83`. This is offline preparation for layout-conditioned weight shifting
and unloading, not a new campaign, resource authorization or physical result.
No Stage 2 physics, pose optimization, GPU work, training or rendering ran.

## Integration Status

This checkout has no Stage 2 worker or live Stage 2 account. The existing
`scripts/rest_campaign.py` owns the closed Natural Rest account. Its closure
explicitly excludes Step 2 and further expensive execution; its six Native starts
are spent. Unused time is not new authority. The hierarchical training plan and
old resting-qualification proposal are not operative Stage 2 authorization.
Read-only searches of scripts, configurations and documentation in the other eight
registered worktrees also found no matching Stage 2 weight-shifting worker,
campaign or authorization.

The requirements belong in the existing autonomous Stage 2 workflow when that
workflow is located. No replacement account was created, closed account reopened,
or routine intermediate approval requested. An integration owner still needs the
actual Stage 2 worker/worktree and its existing execution authority. This document
does not supply either.

## Implemented Contracts

- [Machine-readable requirements](../../configs/macro2_stage2_multilayout_contract_v1.json).
- [Pure curriculum and evidence helpers](../../src/boulder_v1/weight_shift_curriculum.py).
- [Synthetic tests](../../tests/test_weight_shift_curriculum.py).

The helpers use the standard library only and never construct an engine, optimize
a pose, apply a force, train a policy or authenticate a producer. The supervised
caller remains responsible for authority, exact source/model/profile/controller
bindings, sealed episode authentication and execution accounting. Passing these
structural checks alone does not certify physics.

## Foundation And Splits

The foundation is the exact `symmetric_slope15` geometry from the sealed Natural
Rest bank, not a reconstruction admitted by appearance or IK:

```text
outputs/macro2-natural-rest-v1/fdbe6b3ed7284014ad9371d9250c0781/bank.json
SHA256: 29e7ffa0271a312c541961a762669f7fd356fa5855286da7e96b204b8fa0dab3
Geometry: aa028d8dbf4c332dfb3f8bade4bc789320801c3dee7e68029aacdf64bc6537a5
```

The source bank hash was checked against its sealed ledger entry through SQLite
`mode=ro&immutable=1`. The [physical references](../../outputs/macro2-natural-rest-v1/analysis-v1/physical-references.json)
retain the independently sustained resting benchmark and its Native/MJX evidence.
That history qualifies resting support, **not left/right Stage 2 unloading**.

Four bounded proposal regions are registered. None is Stage 2 physically qualified:

| Region | Partition | Hand Span Scale | Foot Span Scale | Hand Height Shift | Left-Right Foot Height | Left-Right Hand Height |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `anchor15` | Train | 1.00 | 1.00 | 0 mm | 0 mm | 0 mm |
| `wide_stagger15` | Train | 1.04 | 1.08 | +8 mm | +16.4 mm | +5.8 mm |
| `validation_offset15` | Validation | 0.97 | 0.94 | -6 mm | +24.6 mm | -8 mm |
| `test_compact15` | Test | 0.92 | 1.02 | +12 mm | -20.5 mm | +11.6 mm |

Randomization half-widths are 0.005/0.01 in span scale and 2/2/1 mm in the three
height coordinates. Seeded proposals are reproducible. Region boxes are disjoint
across partitions, and the split validator checks that actual geometry matches
the declared parameters, seed and parent. A qualified center never qualifies its
randomized children. The target is approximately 2-4 validated configurations;
this table is a candidate registry, not four successful qualifications.

Geometry identity includes assigned support geometry and the surrounding world,
but excludes names, metadata, postures and body profiles. Equivalent integer/float
coordinates have the same identity. Friction-only changes also cannot manufacture
an unseen layout; unchanged physics must instead be enforced by the operative
model/profile bindings. The generator preserves its input normals, dimensions,
friction and contact semantics; it performs no reach/ROM/shoe/capture solve.

## Qualification And Curriculum

For each exact geometry, independently verify reach, compiled ROM, whole-shoe
clearance and capture geometry. Then require sealed full-window four-point hold,
left-foot unload and right-foot unload witnesses on every backend frozen by the
operative campaign. Backend coverage/conformance and its actual budget must be
settled before execution, not substituted or weakened after failures.

The v1 structural gate requires at least six scored seconds, actual integration
coverage at 1-2 ms, both applied/endpoint measurements, at least 99.9% required
support validity, at least 90% stability and 0.5 s final readiness. It preserves
loaded slip <=0.01 m/s, stance normal force >5 N, normal alignment >=0.9, friction,
motion/reference limits, hand capacities, ROM and torque bounds. Counter or
measurement omissions fail closed. Required supports must be measured according
to the current task phase; the intentionally unloaded foot is not a stance foot.

Unloading must sustain a strictly greater than 0.2 mm gap, normal and resultant
force <=1 N, **zero assembled target-foot contacts**, valid remaining supports
and three-support readiness for at least 0.5 s. It uses
`weight_shift_three_support_v1`, not the old four-support readiness rule. No foot
attachment, live root projection, root wrench or planned contact force is allowed.

`training_layouts` progresses through `anchor`, `layout_family` and
`qualified_randomization`. Expansion requires at least ten validation episodes
per target foot with >=80% genuine unload success on each side, plus at least two
independently qualified training seeds. Counts must be integers and rates finite
within [0,1]. Only exactly qualified children of qualified training seeds sample;
validation/test regions never enter the training sampler. The operative caller
must derive competence and qualified geometry IDs from authenticated evidence.

## Observation And Action

`relative_geometry_goal` defines an **86-feature extension**, not a complete policy
observation and not an old-checkpoint-compatible ABI. It includes body-relative
contact anchors, region/support normals, dimensions/shape, measured presence,
validity, signed forces/slip, target-foot one-hot and support/clearance/duration/
lateral goals. Full state still needs root/joint motion, motor references/history,
fatigue and retained support intent. No opaque layout label substitutes for geometry.

Its support order is **LH/RH/LF/RF**. Existing rest force diagnostics use
**LF/RF/LH/RH**, so the integration adapter must explicitly remap them. Evaluation
force vectors use the new declared order as well.

The old height/elbow-only `posture2` interface is insufficient. The Stage 2
controller must implement lateral pelvis goal, target support-intent rate and
target-foot clearance through ordinary bounded motor control. The new helper
checks the interface descriptor and requires sealed actual left/right unloading
plus bidirectional lateral displacement of at least 5 mm under its explicit
controller ABI. Holds, coordinate names and commanded low forces are not proof.
**This change does not implement that controller or connect the observation to PPO.**

## Evaluation And Claims

Freeze the exact policy after validation-layout selection and before learned
rollouts on test layouts. `training_geometry_ids` must describe the actual complete
training distribution, including randomized children, not just its named centers.
Keep whole configurations/disjoint geometry regions held out. New poses, labels,
body profiles or repeated episodes on seen geometry do not count as unseen layouts.

`summarize_evaluations` groups every attempt by seen/unseen/unregistered geometry
and target foot. It retains failed-episode metrics and separately reports raw and
authenticated attempts, successes and rates. Every `(receipt_id, episode_id)` must
identify one exact sealed episode; replaying the same pair is rejected. Distinct
vector episodes may share a producer receipt only when their actual sealed episode
IDs and contents are independently verified by the caller.

Reports retain stability/support, actual unload windows, signed force vectors,
absolute and normalized arm effort, total/leg/waist effort, work, jerk and physical
failure counters. Missing/nonfinite effort or force metrics cannot satisfy the
final objective. Four-point holds cannot count as unload success. Every registered
test geometry needs at least ten authenticated frozen-policy attempts **per foot**
and >=80% metric-complete valid unload success on each side; at least two actual
training geometries are required. A one-sided or one-layout win cannot hide behind
a pooled average. These are conditional reporting gates, not certification of the
caller-supplied training inventory or receipt set.

If only seen-layout acquisition succeeds, report `fixed_layout_only` and leave
layout generalization unmet. No Stage 2 success, learned unloading, physically
validated layout family or unseen-layout generalization is claimed here.

## Offline Verification

Eighteen synthetic tests pass with imports of MuJoCo, JAX, Warp, NumPy, SciPy and
Torch denied. They include 80 seeded geometry round trips, evidence/identity
failures, both-side authority, nonfinite competence, duplicate episodes, missing
metrics, per-layout/side coverage and same-layout non-generalization. They are
software contract tests, not physical trials.

The combined offline regression run also passes all 46 tests across the new
contracts, existing Natural Rest supervisor tests and pure resting analysis.
Supervisor tests use synthetic temporary accounts, not closed campaign accounts.

All 28 inherited historical pins plus the Natural Rest authorization, ledger,
report, frozen policy-selection receipt and foundation bank match their expected
hashes: **33 checks, zero mismatches**. Frozen Macro 1 remains clean. No mutable
supervisor status/get operation was used on a historical account.
