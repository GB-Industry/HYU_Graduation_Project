# Physically Grounded Adaptive Strategy Validation

## Executive Result

**A physically discriminative stock-recipe benchmark was established locally, but
an incremental high-level capability-information benefit was not demonstrated.**
Two held-out nominees preserve opposite successful A/B contrasts across both
timesteps and the declared capability neighborhoods. Two other nominees fail
validation and remain inconclusive, without replacement. Frozen BC/PPO choose the
successful nominal recipe in every evaluated episode, but a source-quality-only
rule and both high-level capability-channel interventions match them exactly.

This demonstrates useful **environment-dependent recipe selection over constant
A/B**, not necessary profile-conditioned strategy choice. No same-environment,
different-profile goal-set crossover was found in the bounded discovery bank.
More PPO or a larger network is not supported as the immediate next priority.

All 100 policy episodes are independently verified complete native goals. However,
the original policy run's final publication failed closed after the episodes were
saved. Its report remains incomplete and untouched. A separate offline audit seals
the scientific episode evidence, **not the original run's missing timing
certification**. The publication defect is fixed and regression-tested for future
runs; no native episodes were repeated to repair publication.

## Isolation And Architecture

Base: `caa289a556364a895ddb2c7d04b9581f95f4fd16`, verified clean.
Worktree: `/home/yuchan/Desktop/project/boulder_prototype-adaptive-strategy`.
Branch: `feat/adaptive-strategy-validation`.
Historical runtime/artifacts: `/home/yuchan/Desktop/project/boulder_prototype-stage6`;
the previous integrity worktree and all historical results remain unchanged.

The implementation composes existing verified components rather than adding a
learner or physics engine:

- `strategy_support.py`: audited arbitrary chooser execution, four contact recipes,
  copied-observation interventions, full recipe signatures and physical readouts.
- `validate_adaptive_strategies.py`: preregistration, independent discovery,
  deterministic nomination, six-condition validation, verified receipts and freezing.
- `evaluate_adaptive_policies.py`: frozen checkpoint execution, controlled sensor
  interventions, quality-only baseline, paired reports and bounded publication.
- `audit_adaptive_results.py`: read-only independent validation of the complete
  recorded matrix, including historical producer Git binding after publication repair.

The sole extension to existing evaluation support is an explicit constructor
`timestep` keyword restricted to .002/.001. Reset reconstructs the requested model;
no live timestep mutation occurs. The .002 default, original 12-action/120-second
objective, observations, rewards, masks, physical controller and Scope A registry
remain unchanged. All 35 native-package files and dependency versions are unchanged.

## Independent Design

Recipes are actual existing primitive requests, not artificial success rules:

| Recipe | Contact Requests |
| --- | --- |
| A | RH upper -> LF upper step -> LH upper |
| B | LH upper -> RF upper step -> RH upper |
| C | RH upper -> LH upper -> LF upper step |
| D | LH upper -> RH upper -> RF upper step |

A/C share their first action, as do B/D. First-hand probability is not a complete
recipe probability or proof that the rest of that recipe was executed.

Six fixed profile families each have a poor-right and poor-left mirror, making
12 nominal candidates. All numerical profile/task tuples differ from the nine-cell
BC bank; names alone are not novelty evidence. Morphology and geometry are fixed.

| Family / Cases | Grip N / Fatigue / Recovery | L/R Qualities, Left Case / Right Case |
| --- | --- | --- |
| F1 D01/D02 | 425 / .05 / .05 | 1/.30 and .30/1 |
| F2 D03/D04 | 425 / .04 / .10 | 1/.30 and .30/1 |
| F3 D05/D06 | 500 / .05 / .02 | 1/.30 and .30/1 |
| F4 D07/D08 | 425 / .05 / .05 | 1/.32 and .32/1 |
| F5 D09/D10 | 500 / .04 / .10 | 1/.32 and .32/1 |
| F6 D11/D12 | 575 / .03 / .02 | 1/.32 and .32/1 |

The reference-only plan fixes goal attainment as primary. A secondary successful-
recipe comparison requires at least 10 N additional minimum attached-hand margin
with no more than 5% extra absolute joint work. This is an advantage threshold,
not a 10 N safety floor or a total utility for trading failure against efficiency.

Nomination priority was frozen before native outcomes: fixed-task profile crossover,
then first two unique-goal mirror families, then qualified quality differences,
otherwise inconclusive controls. Actors were not loaded during discovery, validation
or selection. Validation failures cannot trigger replacement nominees.

The v1 transport/validator mismatch stopped after four dispatches and 138.646560 s,
before labels or policy queries were accepted. Its artifacts and source version
`2a8deb7` remain preserved. Version 2 records actual owner fatigue/readiness omitted
by the compact transport and correctly permits unavailable applied-source-foot
samples. **Cases, recipes, seeds, neighborhoods, thresholds and limits did not
change.** V2 freezes the old evidence hashes and carries the spent wall time into
the same four-hour reference budget. No uncertain v1 native state or labels are reused.

## Discovery And Validation

All 48 nominal references are valid: 18 goals, six integrated capacity-admission
aborts, and 24 local preflight rejection episodes. All 24 C/D attempts complete
both hand moves, then reject the foot-preparation solve at its iteration budget.
The rejected request integrates zero intervals and does not alter the native state.
Even the 575 N profile has this limitation. It is evidence of a local whole-body
preparation bottleneck, not global impossibility or inadequate actor optimization.

Nominal A/B outcomes:

| Cases | Left-Quality Case A/B | Mirrored Case A/B |
| --- | --- | --- |
| F1 | Abort / Goal | Goal / Abort |
| F2 | Abort / Goal | Goal / Abort |
| F3 | Goal / Goal | Goal / Goal |
| F4 | Abort / Goal | Goal / Abort |
| F5 | Goal / Goal | Goal / Goal |
| F6 | Goal / Goal | Goal / Goal |

All 12 same-task, different-profile comparisons have overlapping goal sets. Stronger
profiles add a second successful recipe rather than reverse the required recipe.
Thus **zero fixed-environment profile goal-set crossovers** were found.
The successful higher-margin recipe in F3/F5/F6 has approximately 13.918/14.669/
15.934 N advantage at equal work, but these remain exploratory nominal comparisons,
not neighborhood-validated primary labels.

The fixed rule nominates D01-D04. Their two-recipe contrasts are checked in six
conditions: nominal 2 ms, nominal 1 ms, and N-minus/N-plus at both timesteps.
N-minus is `G*.99, fatigue*1.01, recovery*.99`; N-plus is the opposite. Geometry
and quality do not change. These are two local 1% directions, not a full cube or
physiological robustness guarantee.

| Nominee | Preferred Nominal Recipe | Nominal 2/1 ms | N-minus 2/1 ms | N-plus 2/1 ms | Frozen Label |
| --- | --- | --- | --- | --- | --- |
| D01-left | B over A | Goal / opposite abort | Both abort | Goal / opposite abort | INCONCLUSIVE |
| D02-right | A over B | Goal / opposite abort | Both abort | Goal / opposite abort | INCONCLUSIVE |
| D03-left | B over A | Goal / opposite abort | Goal / opposite abort | Goal / opposite abort | ROBUST_SINGLE_RECIPE |
| D04-right | A over B | Goal / opposite abort | Goal / opposite abort | Goal / opposite abort | ROBUST_SINGLE_RECIPE |

No opposite recipe reaches a goal in these contrasts. D01/D02 fail because their
preferred recipe also aborts at N-minus, in foot LOAD with a remaining-hand-capacity
reference error. Their measured margins remain positive, about 2.86 N: actual
hand load and failed estimated support demand are different quantities.

All 88 valid references have measured, admitted sources and exact native/fatigue
counts. There are 34 goals, 30 integrated admission aborts, 24 preexecution
rejections and no measured large falls. Counts mix 1 ms and 2 ms: 112000 source +
1107740 action intervals, totaling 1903.136 simulated seconds. Global feasibility
remains unknown for failed recipes outside this maintained controller family.

`ROBUST_SINGLE_RECIPE` means nominal uniqueness within the four discovered recipes
and a validated **two-recipe** contrast in all six conditions. C/D were not validated
through the neighborhoods. The frozen scientific tier is environment-mirror
discrimination, not neighborhood-wide global uniqueness or profile crossover.

## Frozen Policy Comparison

Benchmark SHA:
`33a10bce772f32e1dba52e66ea42da79370f22532874e730e2e68e82ff8513d7`.
It binds all actual discovery/validation receipts, native files and selection,
not merely embedded summary flags. It was frozen before any learned readout.

All four nominees remain. BC and PPO each run true inputs, profile-only nominal
inputs, and capability-bundle nominal inputs on seeds 9401-9404. A quality-only
script runs once per case. Total: 96 neural episodes + four rule episodes.
Fixed A/B controls reuse independent nominal witnesses, not invented extra trials.

| Nominee | Fixed A | Fixed B | BC True | PPO True | Each BC/PPO Intervention Arm | Quality-Only |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| D01-left, inconclusive | Abort | Goal | 4/4 | 4/4 | 4/4 | 1/1 |
| D02-right, inconclusive | Goal | Abort | 4/4 | 4/4 | 4/4 | 1/1 |
| D03-left, robust | Abort | Goal | 4/4 | 4/4 | 4/4 | 1/1 |
| D04-right, robust | Goal | Abort | 4/4 | 4/4 | 4/4 | 1/1 |

Every completed episode follows exact B in the left-easy case or A in the mirror,
with three successful transfers, no WAIT/rejection/abort/invalid action, 88.551 mm
pelvis rise, 83.506 mm COM rise, 26.808 action seconds and 135.134 J absolute joint
work. Mean returns are 5.293255 for D01/D02 and 5.295109 for D03/D04. Final-reference
ownership and 0.500-second sustained readiness hold for all 100 goals.

Each neural arm has 16/16 nominal goals, but only **8/8 reliably labeled episodes**
on D03/D04. Inconclusive cases have `preferred_recipe=null`, not false/zero labels.
On the robust pair, fixed A and fixed B each succeed in one of two cases; learned
selection and the quality rule succeed in both. This is functional improvement
over constant recipes within this family, not a bound on every profile-blind policy.

The rule chooses B if right quality is poorer, otherwise A, using observed source
qualities only. It needs no grip/fatigue/recovery input or native feasibility lookup.
It reproduces every learned successful sequence and its native-quality summary.

## What The Controls Establish

Profile-only nominalization sets `profile[11:14]=[.425,.5,.5]`; dynamic hand sensors
stay actual. For D01/D02 this is an **identity intervention**. D03/D04 change
explicit profile fields, but other capability signals remain.

The bundle also sets represented hand stamina to one and nominal load to 42.2 N,
recomputing normalized capacity/utilization from 425 N and the observed held quality.
It preserves actual active/valid flags, contacts, mask, hold qualities, qpos/qvel,
reference, control, warmstart and progress. These are declared copied sensor-input
interventions, not physical profile swaps or healthy-state repairs.

All **64 paired true-versus-intervention episodes** have zero measured outcome
deltas and identical saved physical endpoints/quality. Probabilities change slightly
(for example PPO D03 source L1 about .00519 under profile-only nominalization), but
none of the three chosen requests changes. All 300 masks expose 11 structural
choices; no feasibility-oracle mask forces the route.

The explicit high-level capability channels therefore provide **no demonstrated
incremental task benefit beyond the quality rule in this bank**. This is not proof
of complete capability blindness: dynamic state can carry indirect information,
and native reference generation, support estimates, fatigue and low-level guards
continue using the real profile. The system as a whole is not capability-ablated.
All four final nominees have 425 N base grip. The nonidentity profile-only control
therefore tests fatigue/recovery fields, not a changed base-grip value; the bundle
also changes represented hand state. The absence of added benefit here cannot be
extended to untested grip contrasts or independent left/right limb capabilities.

All 300 raw decision inputs, including the 288 neural-arm inputs, differ exactly
from the 42 demonstrations across all fourteen original fields/dtypes. There are
only twelve unique visited raw states, however. This is finite-template transfer,
not evidence against all memorization, broad generalization or convergence. Four
action seeds share deterministic physical resets; a 4/4 descriptive Wilson95
interval is still roughly [.510,1]. No new BC/PPO update was performed.

## Motion And Failure Analysis

The seven arms have the same quality within each case. Applied minimum hand margin
is approximately **4.849 N** in D01/D02 and **11.916 N** in D03/D04; peak applied
utilization is .947384 versus .879946. Extrema occur at different times, so subtracting
separate maximum-load/minimum-capacity values does not reconstruct minimum margin.

Action RMS / maximum values are root linear speed .011611/.042275 m/s, generalized
root angular speed .018284/.065536 rad/s, and hinge speed .052655/.519141 rad/s.
FD hinge acceleration is .461045/160.180 rad/s^2; FD jerk is 293.758/118914 rad/s^3.
Large contact transients remain visible. Work is torque times midpoint hinge velocity,
not metabolic expenditure; these measurements do not establish human-like naturalness.

Fresh invariant-stance coverage is 13404/13404 action intervals; applied-foot
coverage is only 6295/13404 (46.964%). Applied source-foot data remain unavailable.
Moving-foot exclusion covers its whole primitive and is not phase-by-phase contact
certification. Detached hands are not counted as healthy attached-hand samples.
All measured clipping, undeclared/root force and warning channels are zero.

Wrong-side A/B fails from capacity-reference admission, not observed native rupture.
The cheap, incomplete C/D sequences do not outrank successful recipes on work.
Their stock whole-body preparation exhausts its iteration budget after both hands
move upward. This persists at high grip and is a **controller/reference capability
limit**, not evidence that arbitrary alternative foot placements are impossible.
No reference guide, gain, ROM, friction, contact capacity, slip threshold, reward,
success criterion or mask was retuned to make a recipe pass.

## Operational Integrity And Cost

| Work | Recorded Cost And Status |
| --- | --- |
| Discovery + validation | 5162.517 s / 1.434 h cumulative, including the 138.647 s invalid-v1 stop; complete 88 references |
| Reference memory | 1.106 GiB sampled process-tree RSS |
| Policy execution and pre-seal work | 6445.400 s / 1.790 h observed before final publication, complete 100 episode files |
| Original policy budget charge | 10800 s / 3 h conservatively charged after seal failure, **not measured exact runtime** |
| Policy memory | 2.729 GiB sampled process-tree RSS |
| Independent offline evidence audit | 76.139 s before its publication; zero native steps/models/actions/updates |
| Current publication protocol real-I/O check | 1.255 s measured I/O prefix inside a prepaid 60-second envelope; no native work |
| Full integration regression | 1040 tests in 11642.597 s: 1039 passed, one skipped, exit 0 |

The original policy report is deliberately preserved with `complete=false` because
its final publication exceeded a one-second I/O allowance. It is not 100 failed
episodes and is not a cleanly sealed original run. Exact post-seal elapsed time
cannot be recovered. Its three-hour ledger charge is conservative, not an actual
three-hour runtime measurement.

The corrected protocol prepays the existing 60-second finalization reserve, binds
the large report SHA in a small completion ledger, and distinguishes observed I/O
prefix from conservative charged wall. A complete future run requires both files
and no lock. It passes 2/20-second success, 61-second failure, deadline and resume-
accounting tests, plus real-disk publication of the same large data in a new
protocol-test output. It does not rewrite the original failed seal or reopen its
exhausted budget.

`audit_adaptive_results.py` independently verifies all 523 frozen inputs, 88 native
reference files/receipts, 100 policy episode identities/payloads and reproduced
aggregation. For the two publisher files changed after execution, only their exact
Git blobs at **`6e03a90bbe2cb4238cf26f653482189b6bb34316`** may satisfy the historical
hash; every other input must still match actual bytes. AST/binding checks verify
that the imported episode validators/summary functions did not change. The audit
states `episode_evidence_complete=true`, `original_run_complete=false`, and
`runtime_certification=UNCONFIRMED_FINAL_PUBLICATION`. No actor or native replay occurs.

All original results/checkpoints, the 312-file historical snapshot and previous
integrity-worktree artifacts are unchanged. Version 1 source is preserved in
`2a8deb7`; executed version 2 in `6e03a90`. Operational defects and corrections are
part of this record, not suppressed exceptions.

Full regression used the inherited explicit test-fixture bridge, preserving all
assertions and historical files. It covers 1/2 ms native controllers/fatigue and
strict 14404-interval audited/training equivalence with digest
`c528c2c84990d99c47d857689d1a5885eb9e30d9c62b74b977c1249b5fcc700c`.
The publication-only fix was followed by 30 focused policy tests and 20 offline
audit tests; a second expensive full run was not needed. A native 1 ms WAIT smoke
and a real 14404-interval goal-through-validator test also passed. No episode
videos were generated. Shared-host evaluation/regression times are not isolated
worker-scaling benchmarks, and no paid GPU or training campaign was used.

## Reproduction And Next Direction

Current physical-study reproduction uses new destinations and a fresh-study config
with the same physical declarations, without the failed-v1 restart bookkeeping:

```bash
BASE=/home/yuchan/Desktop/project/boulder_prototype-stage6
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
PY="$BASE/.venv/bin/python"
STUDY=outputs/adaptive-strategy-study-reproduction
POLICY=outputs/adaptive-strategy-policy-evaluation-reproduction
"$PY" scripts/validate_adaptive_strategies.py --config configs/adaptive_strategy_cases_fresh.json --artifact-root "$BASE" --output "$STUDY" --phase plan
"$PY" scripts/validate_adaptive_strategies.py --config configs/adaptive_strategy_cases_fresh.json --artifact-root "$BASE" --output "$STUDY" --phase discover --authorize-native
"$PY" scripts/validate_adaptive_strategies.py --config configs/adaptive_strategy_cases_fresh.json --artifact-root "$BASE" --output "$STUDY" --phase validate --authorize-native
"$PY" scripts/validate_adaptive_strategies.py --config configs/adaptive_strategy_cases_fresh.json --artifact-root "$BASE" --output "$STUDY" --phase freeze
"$PY" scripts/evaluate_adaptive_policies.py --benchmark "$STUDY/benchmark.json" --artifact-root "$BASE" --output "$POLICY" --plan
"$PY" scripts/evaluate_adaptive_policies.py --benchmark "$STUDY/benchmark.json" --artifact-root "$BASE" --output "$POLICY" --resume --authorize-native
```

These commands are future reproduction instructions, not automatic authorization
to start more evaluations. The actual repaired run used
`configs/adaptive_strategy_cases_v2.json` and `outputs/adaptive-strategy-study-v2`,
with prior-attempt evidence and cost frozen explicitly. Its actor output is
`outputs/adaptive-strategy-policy-evaluation`.

The non-native independent audit and integration test commands are:

```bash
"$PY" scripts/audit_adaptive_results.py --study outputs/adaptive-strategy-study-v2 --policy-run outputs/adaptive-strategy-policy-evaluation --producer-commit 6e03a90 --output outputs/adaptive-strategy-audit-reproduction
"$PY" scripts/run_isolated_tests.py --suite all --artifact-root "$BASE" --report outputs/adaptive-strategy-full-regression-reproduction.json
```

Destinations are exclusive; manifests, native files and receipts are not silently
replaced. Large evidence remains local/ignored under `outputs/`. Authoritative
scientific handoff is `outputs/adaptive-strategy-audit/report.json` and `report.md`,
alongside the frozen benchmark, original incomplete policy report, episode files,
ledgers, model hashes and full regression report. Original BC/PPO SHA identities
remain `c70169bad2e7...` and `6cceb572f7fa...`, with zero and 256 historical PPO
decisions respectively; evaluation adds no optimizer steps.

**Next priority:** improve the independently diagnosable foot-preparation/support
reference competence and/or introduce a physically justified competing route
tradeoff under a fixed environment. Establish a robust same-task profile contrast
that a quality-only rule cannot solve before more demonstrations, architecture
changes or PPO. Retain the simple rule as a required baseline, archive optimization
diagnostics before future training, and keep controller competence separate from
policy learning. The present evidence does not justify extended PPO, naturalness,
unseen morphology, or a claim that no adaptive policy could ever help.
