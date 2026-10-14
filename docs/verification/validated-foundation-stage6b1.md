# Stage 6B1 Bounded Pretraining Foundation

## Status

**Stage6B1 verification COMPLETE. Scope A is ready; Scope B is not ready.
Training is NOT authorized or started.** Stage6B1
declares a finite baseline-geometry grip/endurance scope, the ordinary decision-time
PPO interface, current controller-reference observations and hardened provenance.
It is not a learner, policy/convergence result, morphology certification or trainer permission.

The authorized worktree is `/home/yuchan/Desktop/project/boulder_prototype-stage6`,
branch `feat/stage6b1-pretraining-gates`, starting from clean Stage6B0 commit
`a4c4a077b20fa201a7ef18eab2af39416f2503db`. All code/tests/producers were frozen
before the final full discovery and native evidence. Only documentation changed
after those runs. Runtime: local `.venv/bin/python`, Python 3.12.13, MuJoCo 3.14.0,
NumPy 2.5.3 and Gymnasium 1.4.0. No PPO dependency was installed.
Earlier [Stage6B0](validated-foundation-stage6b0.md),
[Stage6A](validated-foundation-stage6a.md), [Stage5.3](validated-foundation-stage5.3.md)
records and README claims remain historical and unchanged.

`outputs/stage6b1-readiness-final/report.json` contains an earlier positive
assessment, but its name and `training_ready=true` are not current certification.
It references older banks and predates the final provenance hardening. Similarly,
`outputs/stage6b1-mixed/report.json` is **pre-final preliminary evidence only**;
its numerical throughput/resource tables are intentionally not reproduced here.

## Verified Evidence

Every final native command and the readiness assessment exited zero. Source hashes
were stable during collection/assessment; morphology summary reports no changed
sources. Native coverage/preservation shared the host with full regression, so
their wall times are not throughput measurements. The sustained benchmark ran
after all of those jobs ended. Links are document-relative; `outputs/` artifacts
are offline/ignored, not committed files.

| Verification | Final Artifact | Verified Result |
| --- | --- | --- |
| Nine-cell native coverage | [outputs/stage6b1-readiness-coverage-provenance-v2/coverage.json](../../outputs/stage6b1-readiness-coverage-provenance-v2/coverage.json) | 18 valid episodes, 14 goals, every cell has a goal witness, no collection errors |
| Schema-2 native alias audit | [outputs/stage6b1-observation-provenance-v2.json](../../outputs/stage6b1-observation-provenance-v2.json) | 4.799999804462728 Nm counterfactual delta; five-action native route reaches GOAL |
| Independent Stage5.3 preservation | [outputs/stage6b1-ascent-preservation-provenance-v2/report.json](../../outputs/stage6b1-ascent-preservation-provenance-v2/report.json) | All 14 cases accepted; authority/negative acceptance and current provenance pass |
| Bounded morphology diagnosis | [outputs/stage6b1-morphology-provenance-v2/diagnostic_summary.json](../../outputs/stage6b1-morphology-provenance-v2/diagnostic_summary.json) | Three valid-source negative RL cases; fresh stock longer Stage5.3 succeeds; all humanoid-parity checks pass |
| Sustained mixed benchmark | [outputs/stage6b1-mixed-provenance-v2/report.json](../../outputs/stage6b1-mixed-provenance-v2/report.json) | 60 episodes / 480 decisions accepted, 1/4 independent workers, two repeats each |
| Final scoped readiness | [outputs/stage6b1-readiness-provenance-v2/report.json](../../outputs/stage6b1-readiness-provenance-v2/report.json) | All eight gates true, no Scope A blockers; A ready, B not ready; authorization/start false |

The final full discovery ran **686 tests in 10096.906 s: 685 passed, one skipped,
zero failures/errors, exit 0**. The skip is the missing-MuJoCo path, inapplicable
because MuJoCo is installed. Full tool log:
`/home/yuchan/.local/share/opencode/tool-output/tool_13943d96a001Bv3OqUpEr6CFH5`.
The earlier 674-test/9320.583 s run was before hardening and is superseded by this
new full run, not promoted by focused checks. The final suite includes native
fatigue, ownership, physical failure, corruption, discount/wrapper, provenance,
and strict audited/training equivalence checks. Expected Gym checker warnings
describe wrappers and unbounded Boxes, not nonfinite accepted observations.

## Scope A

`GRIP_PROFILES`, `SCOPE_TASKS`, and `SCOPE_A.case_index` in `pretraining.py` define
**exactly three named grip/endurance profiles x three quality tasks = nine cells**,
all at baseline geometry. Only grip capacity, fatigue/recovery rates and hand-column
quality vary; morphology, ROM, motors, gains and geometry are not sampled parameters.

| Exact Profile Key | Grip (N) | Fatigue Rate (s^-1) | Recovery Rate (s^-1) |
| --- | ---: | ---: | ---: |
| `typical_g850_f0.01_r0.05` | 850 | 0.01 | 0.05 |
| `typical_g425_f0.05_r0.02` | 425 | 0.05 | 0.02 |
| `typical_g425_f0.05_r0.1` | 425 | 0.05 | 0.10 |

| Exact Task Key | Left Quality | Right Quality | Poorer Hand |
| --- | ---: | ---: | --- |
| `symmetric` | 1.0 | 1.0 | Neither |
| `left_grip_easy` | 1.0 | 0.3 | RIGHT |
| `right_grip_easy` | 0.3 | 1.0 | LEFT |

The fresh Stage6B1 bank independently reproduces **18 valid native episodes and
14 physical goals**, with at least one goal witness in every cell. All six strong
profile routes succeed. Each weak profile has four goals and two honest
asymmetric support-admission failures. Valid failure records are not goals. Readiness requires actual
coverage of every cell, not merely a total of 14 goals; 14 is a comparison count,
not a hardcoded substitute for observed outcomes.

`make_scoped_env(profile_key, task_key)` constructs one immutable named Scope A
cell in native training execution mode, with fatigue enabled and a 2 ms timestep.
Construction selects the cell externally; reset seeds cannot switch it or sample
unvalidated poses. `SCOPE_A.training_ready` is definition-level historical
readiness, not final gate acceptance or authorization. Nonempty reset options
and Scope B factory requests fail.

Continuous sampling, 425 N / fatigue-rate **0.2** pressure combinations,
morphology/ROM crosses, new geometry and undeclared endurance combinations are
**excluded**. B0 extensions, including negative witnesses, remain historical
research, not additional cells in this training declaration.

## Native Choices

Training scopes A/B are unrelated to the two **external route witnesses**:
**route A: RH -> LF -> LH** and **route B: LH -> RF -> RH**, each to its own upper
targets. These scripts are neither learned policies nor environment prescriptions,
reward labels, predictive masks, or future-success oracles. Structural masks still
expose eligible cross-column and unreachable targets; admission is recomputed
from the actual native state, depleted capacities and current reference.

Fresh weak asymmetric cells reproduce the B0 useful preferences: with
`left_grip_easy`, route B succeeds while A fails during foot execution; with
`right_grip_easy`, A succeeds while B fails. Moving the poorer hand last avoids
the observed remaining-hand support-reference capacity admission failure. This is
`CONTROL_FAILURE`, **not native grasp rupture or a recorded guard release**.
Changing recovery from 0.02 to 0.10 changes measured stamina but not this ordering.

Scalar grip/fatigue/recovery changes on the symmetric task preserve mirror ties;
a swapped terminal LH/RH stamina vector or floating-point return noise is not
adaptation. Strong profiles complete both routes on all three tasks without a
meaningful reward preference. No new utility metric, route-specific reward,
physiological fit, or learned preference is claimed.

## Scope B

`SCOPE_B` independently declares `baseline`, `longer` (+5% upper-arm, forearm,
thigh and shin lengths), `shorter` (-5% of those lengths), and `typical_rom95`
(baseline lengths, `rom_scale=0.95`), on the symmetric task. Its controlled base
uses 850 N grip, fatigue 0.01 and recovery 0.10. These are four separate cases,
not combined limb/ROM variations or additional Scope A cells.

**Scope B remains exploratory and unresolved, with `training_ready=False`.**
Scope A's finite readiness does not require resolving B and cannot certify it.
Source admission is not goal coverage. Measurements below are from the fresh
provenance-v2 native diagnosis and separate stock Stage5.3 witness. All three
sources settle with native readiness and 1000 fatigue updates before any action.

The longer RL route A admits its source and first hand move, then fails during
the foot **LOAD** phase at **20.266 s absolute native time**. The remaining
RIGHT_FOOT has own-hold normal compression **372.3703 N**, friction utilization
**0.1361**, valid loaded-contact alignment (sole about 0.999998749, surface about
0.999999350), and valid measurements. Nevertheless, loaded stance-foot speed is
**0.0100867114 m/s > the unchanged 0.01 m/s gate**. It is classified
`NATIVE_STANCE_FOOT_SLIP` / `CONTACT_LOSS`; own compression is not safe support
when slip fails. These forces belong to the applied preintegration solve at
about 20.264 s, distinct from a fresh endpoint solve at 20.266 s.

The original Stage5.3 longer chain succeeds with about **88.81 mm** vertical gain.
That fixture's higher foot target is **105 mm outward**; the separate Stage6 RL
fixture has mirrored targets **145 mm outward**, including the extra 40 mm shoe
half-width clearance. Same humanoid mechanics do not imply identical scene
contacts or controller trajectory. Compiled parity is scoped to named bodies/geoms
in the `climber_root` subtree, not whole-scene arrays with different ledges.

Shorter limbs exhaust `default`, `neutral_yaw`, and `conservative` on the first
hand move with `ROM_LIMITED_SEARCH`, at the compiled `right_shoulder_yaw` range
**+/-1.3962634 rad**. The rejection is local and atomic, with zero climbing
intervals, not a global reach/impossibility proof. The ROM-0.95 case completes the
first hand and foot moves but rejects the final LH move locally: all three
candidates report `LOCAL_SEARCH_UNRESOLVED` after their iteration budgets, without
contact admission or native intervals for that rejected move. Do not relabel it
as a measured yaw-limit failure. No gate, friction, gain, ROM, reference or target
is retuned to erase these negatives; no global physical impossibility is asserted.

## Decision Contract

`PPO_CONTRACT` selects **ordinary per-action gamma=0.99 and GAE lambda=0.95**,
including zero-native-time invalid and atomic rejected decisions. Durations are
audited, not exponentiated. There is **no duration-aware SMDP return/GAE implementation**
and no learner/GAE routine in `pretraining.py`.
The existing physical-time penalty does not make this a physical-time discount.
A goal bonus on decision three has weight `gamma**2 = 0.9801`;
`gamma**3 = 0.970299` is the next-state weight, not that bonus weight.

Reward coefficients remain unchanged from Stage6A:

| Term | Existing Coefficient / Rule |
| --- | --- |
| Safe new pelvis high-water | +10 per newly gained meter, successful safe actions only |
| Native action duration / successful transfer | -0.05 per second / +0.25 |
| Terminal physical goal | +5 once |
| Invalid / atomic local rejection | -0.5 / -1 |
| Physical failure / large fall or corruption | -3 / -5 |
| Fatigue risk | `-0.1 * duration * max(0, last-interval effective_utilization - 0.5)**2` |

High-water credit cannot be recollected by moving down/up; it is not gamma-corrected
potential shaping and has no policy-invariance guarantee. Risk uses the last interval,
not peak/integrated exposure; native guards remain active. Negative WAIT/rejections
and bounded decisions are a scoped exploit audit, not a universal proof over policies.

The scoped horizon is intrinsically finite: **12 decisions / 120 native episode
seconds**, checked at action boundaries after two-second source settling. Source
settling still contributes fatigue. An indivisible transfer can overrun the native
time boundary; invalid/rejected actions consume decisions even at zero duration.

`BoundedGripEnv` changes only ending flags for native `ACTION_BUDGET` or
`TIME_BUDGET`: the base truncation becomes scoped `terminated=True`,
`truncated=False`, with **zero terminal critic bootstrap**. Original flags remain
in `native_terminated` / `native_truncated`; `scope_budget_terminal` identifies the
conversion. Native state, base ending behavior, reward and controller are unchanged.
Physical goals, failures and numerical corruption also receive zero bootstrap.
An **external nonterminal rollout cut or external TimeLimit truncation bootstraps**
normally, unlike an intrinsic scoped terminal horizon.

WAIT is one second of attached native work, retaining the exact complete current
reference, including after changed contacts. Attached hands do not recover;
detached recovery exists only during real detached transfer intervals. WAIT has
no transfer bonus, and **REST/RELEASE are unsupported**, not hidden recovery actions.

## Observation Contract

`BoulderEnv` schema **2** adds two current-only float32, unbounded, unclipped fields:

| Field | Shape | Normalization |
| --- | --- | --- |
| `control_reference` | 32 | Current admitted reference qpos: root xyz relative to settled source / leg reach; quaternion unchanged; motor hinges centered at compiled ROM midpoint / half-range |
| `warmstart` | 31 | Current `data.qacc_warmstart`: root linear acceleration / leg reach (s^-2); remaining angular/hinge entries in rad/s^2 |

The reference root is virtual metadata, not free-root actuation; all 25 actuators
are hinges. No future target reference or candidate outcome is exposed. Existing
native/profile/contact/hold/progress/mask fields remain. Queries do not integrate
time, advance fatigue, select future candidates, or repair state.

The fresh fixed-native-state alias audit admits an alternate reference on
independent scratch data with a 0.03 rad waist-pitch offset and unchanged contact
targets/root. **All old observation fields and physical info are exactly equal**,
but the first bounded scratch control command changes waist-pitch torque by
**4.7999998 Nm**. Live model/data/fatigue are unchanged and this counterfactual
integrates zero native steps; schema 2 distinguishes the current references.

This demonstrates controller relevance, **not equivalent natural histories**
reaching an identical state, and **not strict Markov completeness**. Float32
compression, unexposed moving-constraint/native internals and scratch-derived
foot-force points remain limitations. The final audit also checks an actual
WAIT/RH/WAIT/LF/LH native route, separately from the zero-step counterfactual;
all five actions return finite schema-2 observations and the final action reaches
GOAL with exact current-reference identity. Current source and producer hashes
match the final readiness manifest.

Malformed, missing, nonfinite or qpos/hinge-target-inconsistent references fail
closed before unsafe contact-intent dereference, masking, selection, control or
native integration. Native numerical corruption likewise ends the episode. The
returned last finite observation is explicitly stale (`observation_valid=0`,
zero action mask); info retains actual failure evidence. There is no reference
reconstruction, clipping-to-health, force clearing, scratch-state adoption or
other repair. Corruption terminal behavior passes in the new full run, including
invalid-action and WAIT requests, missing references, inconsistent setpoints,
malformed contact intents and string keys that would otherwise compare equal to
the `str`-derived `Limb` enum. Neither control nor native integration runs from
these corrupt sources; the numerical failure penalty is -5 and bootstrap is zero.

## Provenance Gates

The hardened readiness reader checks **current source AND relevant producer
hashes**, including required transitive evidence helpers. Coverage verifies
per-episode bytes against saved SHA-256 rather than trusting summary booleans;
observation evidence requires its producer hash and explicit run-end stability.
Missing/stale hashes, changed producers, incomplete banks and changed sources fail
closed. New readiness/coverage/observation/mixed artifacts use exclusive creation,
never overwriting prior reports or historical archives.

Stage5.3 freshness is **derived from provenance, never directory naming**:
`provenance.modules` maps back to current source files; `validator_sha256` and
`audit_dependencies` must match required producers/helpers. A renamed stale report
cannot pass. Independent `--suite all` preservation must accept all 14 records
(positive authority and negative cases), with stable hashes and no errors.

B0 mode reuse is a narrow historical exception, not a general stale-source waiver:
its saved `rl_env.py` hash must be present but may differ for the schema change;
`pretraining.py` may be absent because B0 predates it, but a present stale hash is
not exempt. All other required source and mode-producer hashes must match.
Reuse also needs fresh strong/symmetric/route-A native SHA equality to all three
B0 mode witnesses, current schema-2 alias mitigation, and strict native paired
regression evidence in the owner's verified full run. It does not constitute a
new three-mode benchmark or waive source checks for other evidence categories.

The fresh route-A benchmark-format digest is
`4893004e5077ae73f89626b6770871880a8fa637be0618ed63fce1824fb886cc`, matching B0.
The final paired native regression retains digest
`c528c2c84990d99c47d857689d1a5885eb9e30d9c62b74b977c1249b5fcc700c` in both modes
over all **14404 source/action intervals**. The formats hash different payloads
and must not be compared as interchangeable digests.

The final reader separates per-cell coverage, mixed acceptance, ordinary contract/
registry, observation alias mitigation, mode SHA equivalence, Stage5.3 preservation
and owner-attested regressions. `--regressions-passed` is an **attestation, not a
test runner**. All eight gates in the final assessment pass, with `blockers=[]`.
`training_ready=true` applies only to the nine-cell Scope A bank. Scope B remains
false and both `training_authorized` and `training_started` remain false.
The final JSON stores exact input paths/digests and the complete current source
manifest. Selected input SHA-256 values are:

| Input | SHA-256 |
| --- | --- |
| Mixed benchmark | `3ab15fa932e8dd2e2fe445db9ce9c5b657179c8c4533995cce3c3e646d9e1f18` |
| Observation audit | `69ad7ffae1af342d0cc5db8ff0b0b50e919881e8c1df32ae0d4bc72e9aa8f663` |
| Fresh preservation | `d060bf96e2a90ea924594967ee3844e2a49d99e5e5b1cea1f7ad68a6063cc081` |
| Morphology summary | `2b4277161ea0887bc8a3806dbd35845fad53921c95a2856d0c943e11176cd904` |

## Mixed Benchmark

The declared benchmark has **six equally repeated external scripts**, rotated by
worker rank, with **two complete repeats per worker** and seed 17:

| Script | Declared Workload | Verified Ending |
| --- | --- | --- |
| `mixed_success_A` | Occupied invalid, WAIT, far local rejection, external A | Goal |
| `mixed_success_B` | Occupied invalid, external B on weak fast left-easy | Goal |
| `fatigue_plan_failure` | External A on weak slow left-easy | Fatigue-related support admission failure, NOT rupture |
| `invalid_only` | 12 occupied-target invalid decisions | Intrinsic action-budget terminal |
| `wait_only` | 12 attached one-second WAIT decisions | Intrinsic action-budget terminal |
| `failed_only` | 12 structurally admitted far-target local rejections | Intrinsic action-budget terminal |

Independent **spawn** compares 1-worker and 4-worker groups, measured as **12
episodes / 96 decisions** and **48 / 384**, hence **60 / 480**. Workers own separate
model/data/manager/fatigue and warning-log locations, not shared native threads;
BLAS/OpenMP/MKL limits are one. Every episode's expected outcome is independently
verified; all groups are complete/accepted with stable sources. No heavy native
verification job ran concurrently with this benchmark.

| Workers | Episodes / Decisions | Wall (s) | Decisions / h | Episodes / h | Speedup | Efficiency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 / 96 | 1121.078 | 308.275 | 38.534 | 1.000 | 100% |
| 4 | 48 / 384 | 1200.985 | 1151.055 | 143.882 | 3.734 | 93.35% |

| Workers | CPU User / System (s) | Aggregate CPU (one core=100%) | Fraction Of 16 Affinity CPUs | Peak Concurrent Worker RSS (MiB) | Parent + Workers RSS (MiB) | Individual Lifetime `ru_maxrss` (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1119.373 / 1.171 | 99.95% | 6.25% | 191.293 | 218.438 | 190.637 |
| 4 | 4757.505 / 3.491 | 396.42% | 24.78% | 747.203 | 796.422 | 184.035-188.125 |

CPU includes worker lifetimes through checkpoints plus parent group CPU;
shutdown CPU may be slightly undercounted. RSS includes accumulated benchmark
evidence and shared pages per process, not only a bare live environment. Lifetime
peaks are not concurrent memory; 200 ms sampling can miss spikes. Wall cost
includes launch/imports, fresh construction/reset/source,
primitives, checks, evidence checkpoints and shutdown. Equal episode repetitions
are not equal decision-duration weights.

Actual one/four-worker endings are **4/16 goals**, **2/8 physical support-admission
failures**, and **6/24 intrinsic action-budget terminals**. Each of invalid-only,
WAIT-only and local-rejection-only contributes 2/8 episodes. Action statuses are
SUCCESS 40/160, INVALID_ACTION 28/112, bounded candidate exhaustion 26/104 and
CONTROL_FAILURE 2/8. All budget-only policies have negative returns.
The weak slow left-easy failure has estimated remaining-hand demand about
108.664 N against capacity 103.362 N; actual hands remain valid and below capacity
with no guard-triggered release. This is not measured native rupture.

Cheap invalid/local-rejection decisions can inflate decisions/hour. Keep the
measured-mixture estimate separate from the conservative goal-heavy envelope;
neither is arbitrary exploration throughput or a PPO runtime guarantee. Collection
estimates exclude **optimizer overhead**, trainer checkpoints and unmeasured
training/evaluation costs; a 25% reserve is a planning allowance, not a bound.

## Future Proposal

Only after final verification and **separate explicit authorization**, propose
**128-256 decisions first**, then a conditional **1024-decision** follow-up. No
trainer was installed/authorized or optimizer/training run started; this future
integration smoke is not convergence or a return to large budgets.

| Future Setting | Proposal Only |
| --- | --- |
| Environments / rollout | Four independent environments; `n_steps=32`, 128 decisions per update |
| Batch / epochs / learning rate | `batch_size=64`, `n_epochs=3`, `learning_rate=3e-4` |
| Gamma / GAE lambda | Ordinary per-action `0.99` / `0.95` |
| Clip / entropy / value coefficient | `0.2` / `0.01` / `0.5` |
| Maximum gradient norm / hidden layers | `0.5` / `64 x 64` |

Select named cells externally and cover the nine-cell bank deliberately; reset
cannot mutate an environment's genotype/task. Recreate or schedule environments
between episodes, never reset physical state within a sequence. Report per-cell
goals, return, failures, native progress/duration, WAIT/invalid/rejection frequency
and actual collection wall time before expanding beyond the first 1-2 updates.

| Decisions | Four-Worker Measured Mix With 25% Reserve | Four-Worker Goal-Heavy Envelope With 25% Reserve |
| --- | ---: | ---: |
| 128 | 8.34 min | 45.30 min |
| 256 | 16.68 min | 90.60 min |
| 1024 | 66.73 min / 1.112 h | 6.040 h |

The JSON's mix estimate uses `launch_envelope + 1.25 * N * group_wall / decisions`.
The conservative evaluation envelope uses the **worst observed full goal episode
cost per successful transfer**, including invalid/WAIT/rejection prefixes and
source, balanced over four workers, plus launch and reserve. This is a planning
envelope, not measured all-goal sustained throughput. The historical B0 all-goal
pilot separately projected about 6.098 h reserved for 1024 decisions. The cheap
mixture's 1.112 h must not replace the roughly six-hour goal-heavy budget when
planning a goal-dominated policy. Neither estimate includes optimizer overhead or
certifies an unmeasured random policy; no training was run to produce them.

## Reproduction

**Future reproduction instructions.** Use the existing local `.venv` from
`/home/yuchan/Desktop/project/boulder_prototype-stage6`, never the sibling runtime.
No installation or trainer command is included. Keep sources frozen. Outputs
are NEW `*-reproduction` destinations (JSON suffix where applicable); if one
exists, choose another new name and update every reader flag consistently.

```bash
export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/validate_scope_readiness.py --suite coverage --workers 4 --seed 17 --output outputs/stage6b1-readiness-coverage-provenance-v2-reproduction
.venv/bin/python scripts/audit_observation_reference.py --execution-mode audited --output outputs/stage6b1-observation-provenance-v2-reproduction.json
.venv/bin/python scripts/validate_ascent.py --suite all --output outputs/stage6b1-ascent-preservation-provenance-v2-reproduction
.venv/bin/python scripts/diagnose_morphology.py --output outputs/stage6b1-morphology-provenance-v2-reproduction
.venv/bin/python scripts/diagnose_morphology.py --summarize --output outputs/stage6b1-morphology-provenance-v2-reproduction
.venv/bin/python scripts/benchmark_mixed_rollouts.py --workers 1 4 --repeats 2 --output outputs/stage6b1-mixed-provenance-v2-reproduction

# Read the reproduced banks explicitly, never the historical default paths.
.venv/bin/python scripts/validate_scope_readiness.py --suite readiness \
  --coverage-report outputs/stage6b1-readiness-coverage-provenance-v2-reproduction/coverage.json \
  --observation-report outputs/stage6b1-observation-provenance-v2-reproduction.json \
  --preservation-report outputs/stage6b1-ascent-preservation-provenance-v2-reproduction/report.json \
  --morphology-report outputs/stage6b1-morphology-provenance-v2-reproduction/diagnostic_summary.json \
  --mixed-report outputs/stage6b1-mixed-provenance-v2-reproduction/report.json \
  --mode-equivalence-report outputs/stage6b0-throughput/report.json \
  --output outputs/stage6b1-readiness-provenance-v2-reproduction

# Alternatively read the verified FINAL banks into another NEW assessment.
.venv/bin/python scripts/validate_scope_readiness.py --suite readiness \
  --coverage-report outputs/stage6b1-readiness-coverage-provenance-v2/coverage.json \
  --observation-report outputs/stage6b1-observation-provenance-v2.json \
  --preservation-report outputs/stage6b1-ascent-preservation-provenance-v2/report.json \
  --morphology-report outputs/stage6b1-morphology-provenance-v2/diagnostic_summary.json \
  --mixed-report outputs/stage6b1-mixed-provenance-v2/report.json \
  --mode-equivalence-report outputs/stage6b0-throughput/report.json \
  --output outputs/stage6b1-readiness-final-reader-reproduction
```

Assessments launch no native rollouts. The example readers intentionally omit
`--regressions-passed` and therefore do not claim regression acceptance. Only
after verifying the full regression and strict contract tests for the frozen
reproduction sources may the owner add that flag to a new assessment. The final
owner run did supply it after verifying the 686-test result. Missing/stale
evidence or absent attestation cannot produce final readiness. The benchmark
records the actual checkout HEAD and requires the Stage6B0 baseline as an ancestor,
so committing Stage6B1 does not break read-only plans or future reproduction.
No evidence command or positive Scope A verdict authorizes PPO installation,
training, pushing or merging.
