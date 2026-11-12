# Task-Conditioned Movement Amendment

This supersedes the universal supportward-pelvis and fixed-effort preferences of
the historical Stage2 task. It is an offline integration into the same Stage2
workflow, **not** a new account or permission to reopen the halted campaign.
No new physics, training, rendering or qualification was performed.

## Meaning Of Naturalness

Pelvis direction, hip rotation, unusual postures and temporary arm loading are
not inherently wrong. Their usefulness depends on the intended contact or declared
preparation objective. Successful unloading alone does not establish efficiency.
Physical validity and measured task attainment come first; compare movement
quality among matched valid strategies, retaining tradeoffs rather than imposing
one resting technique on every movement.

Earlier direction scores remain results under their historical objective. The
old left-foot force relief was physically real; its direction alone does not make
it unnatural for an unrecorded wide/cross-body target. Those trials contain no
next-contact/preparation goal, so usefulness for such movement is **unassessed**.
No old receipt, success count, selection, ledger or STOP is rewritten or promoted.

## Explicit Goals

`movement_preparation_goal_v1` adds target-foot identity plus exactly one of:

- `next_contact`: intended limb, world position, surface normal and hold dimensions.
- `preparation_region`: an explicitly declared oriented pelvis region, not one joint pose.

For example, this is a prospective cross-body goal, not a qualified hold or a
required Stage2 landing:

```json
{
  "schema": "movement_preparation_goal_v1",
  "id": "cross-body-left-foot-proposal",
  "scenario": "cross_body",
  "objective": "unload",
  "target_foot": "LF",
  "next_contact": {
    "limb": "LF",
    "position_m3": [0.28, -0.08, 0.36],
    "normal3": [0.0, -0.258819, 0.965926],
    "half_size_m3": [0.06, 0.075, 0.03]
  },
  "stable_window_s": 0.5,
  "target_landing_required": false,
  "physical_qualified": false
}
```

The goal hash binds its geometry, objective, context and thresholds. A different
target with the same unloading foot is a different task. Future High-Level control
can select this contact/objective; Low-Level control remains responsible for motor
coordination. No named technique or demonstrated trajectory is required.

The scenario catalog covers near-hold movement, wide lateral geometry, cross-body
geometry, asymmetric source support, resting and recovery. All templates are
**unqualified task-distribution proposals**. An asymmetric-support label does not
manufacture an asymmetric source layout or physical feasibility. Reach, ROM,
collision and sustained support still require independent qualification.

## Policy And Control

The new `movement_preparation_observation_v1` has **718 features**: a 47-feature
task/target/phase prefix and the retained 671-feature physical/controller state.
Targets, normals and frames are body-relative. Actual reach/region readiness and
the continuous goal window are visible. There is no supportward symmetry transform
that changes the meaning of the intended goal, nor any prescribed pelvis direction.
Old 671-feature policies/statistics are incompatible, not silently resumed.

The default action interface exposes all **25 bounded hinge-reference rates plus
one support-intent rate**. Hip rotation and leg coordination remain available to
the policy under physical limits. The optional `posture_goals` primitive exposes
signed world-lateral displacement, relief and clearance; its reduced authority is
explicit and is not the only allowed movement strategy. Zero action is a matched
controller baseline, not a named climbing technique.

Free motor control disables the optional cold-shoe pose servo. Thus a discovery
policy is not universally forced into the primitive's shoe orientation. Both
interfaces retain ordinary torque/reference integrators, capacities, unilateral
feet, hand grasps, ROM, slip/friction, wall and actual-speed checks. Neither writes
the physical root nor injects support forces.

## Phase-Aware Success And Quality

Measured phases are movement preparation, contact/load transition, and certified
post-movement stabilization. They depend on actual task-force/contact attainment
and readiness, not a clock schedule or technique label. The transition refers to
source-foot loading/release; it never certifies a new target contact or landing.

Redistribution requires the declared actual force ratio. Unloading retains gap
strictly greater than 0.2 mm, normal/resultant force at most 1 N, zero assembled
contacts, and a continuous stable window of at least 0.5 s. Resting/recovery require
all four original supports. The existing one-way source-recontact rule is retained;
recovery scenarios cover supported recovery, not an implemented release/relatch
cycle. A legacy code-14 task miss may be replaced by the new goal predicate;
mechanical failure codes are never cleared.

Preparation additionally requires either the measured pelvis inside its declared
region or a nonnegative necessary outer-reach margin to the intended contact.
That margin is only a conservative limb-length test. It does **not** certify future
ROM, shoe clearance, capture, target support or Stage3 landing.

The original hard motion limits remain unchanged. Stabilization uses the same
readiness velocity thresholds and at least 0.5 continuous seconds. The historical
90%-of-whole-episode readiness convention is not a universal movement-quality gate:
necessary preparation/transition acceleration is allowed within the hard bounds.
Whole-episode stable-time coverage is still reported, and old protocol results keep
their original qualification criteria.

The new learning reward contains physical validity, measured force/goal progress,
preparation readiness and sustained task attainment. Legacy direction, arm/total
effort, motion, work and jerk shaping is discarded in this new task branch. There
is **no universal arm, hip-angle, lateral-motion or posture penalty**. Effort/work/
jerk are not ignored: whole-motion and phase-specific integrals, group peak torque,
saturation, duration and final stable-state measurements remain reportable.

`compare_strategies` requires matched start-state, goal, layout and physical-limit
hashes plus physical/task success before an efficiency comparison. Missing phase
metrics remain unknown, not reconstructed from totals. It emits no scalar rank by
default. Explicit Pareto comparisons can show dominance or tradeoffs; a temporary
arm peak is not automatically an unnatural or inefficient result.

Evaluation now emits guarded zero/positive/PPO pair comparisons using those exact
signatures. Absolute and capacity-normalized torque integrals use actual applied
motor torque; group peaks are maximum-in-time L2 torque norms. Work and raw/filtered
jerk include failed movement intervals, with measurement definitions bound into
the comparison signature. No universal final-configuration scalar is invented:
`final_stable_quality` stays unknown, while actual final poses, support, effort and
the continuous stable window remain available. Strict release during admissible
motion is a transition even before it becomes stable; rest/recovery can reach the
stabilization phase without claiming unloading.

## Workflow Integration And Limits

The existing long supervisor accepts optional `movement_goals` and
`movement_action` only when supplied. Historical configurations normalize exactly
as before; no quota formula or resource ceiling changes. New validation/training
requires explicit goals. Legacy supportward-only interfaces remain available for
historical checkpoint replay, not as a universal new task definition.

The same worker dispatches the new branch to `movement_preparation_worker`.
Goal/seed/source/layout/controller-specific physical qualification must precede
PPO, including measured zero and independent geometric positive controls. Kinematic
mapping and old bank qualification never automatically qualify a new preparation
goal. Already-valid rest/recovery is labeled maintenance, not skill acquisition.

Qualification requires every source/goal pair; repeated ordering in a larger
training batch does not manufacture new evidence or invalidate covered pairs.
Only anchor-phase training, `repeats=1` and the default `model_variant=goal_relative`
entry are implemented; `movement_action` selects the new motor/primitive interface.
Expansion and unsupported inherited knobs fail before backend access. Validation
and evaluation require 6 or 8 worlds covering every source. A complete stable window
must fit inside the horizon after the first zero-duration readiness sample.

New Native/portable export, final selection, final test and video adapters remain
explicitly unsupported for the 718-feature task. They fail before backend access
rather than applying old direction gates or reinterpreting 671-feature policies.
Physical qualification, training and evaluation of all new scenarios remain
unexecuted because the existing account is permanently halted.

## Offline Verification

The affected regression suites pass **459 tests**: 40 goal/CPU-JAX task tests,
41 fake movement-worker tests, 18 immutable-analysis tests, 26 temporary-account
supervisor tests, 173 legacy worker/campaign/analysis tests, 68 frozen controller/
symmetry tests and 93 fake Native/portable-policy tests. Engine construction,
physics, optimizer execution and GPU execution are fenced or replaced by fakes;
supervisor subprocess tests use CPU toys in temporary accounts only.

Immutable read-only analysis reverified the 18 sealed long-campaign jobs, their
source archives/artifacts and all 99 historical pins without publishing a report.
Ledger, STOP, authorization, sealed analysis and source-bank hashes remain unchanged;
frozen Macro 1 remains clean. These tests and preservation checks are **not** new
physical qualification, training evidence or permission to resume execution.

Consolidation additionally binds perturbation enablement, pulse/recovery protocol
and production control-source hashes into qualification/comparison signatures.
Declared physical-context mismatches and structurally impossible single-batch
source/goal coverage fail before backend construction, with actual identity checks
retained afterward. This offline baseline precedes the separately authorized new
campaign; it never reopens either historical stopped account.
