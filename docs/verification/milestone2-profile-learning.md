# Milestone 2: Profile-Conditioned Learning

## Decision

**B. Imitation works; bounded PPO does not add meaningful measured value.**
BC-only and BC-initialized PPO each reach **36/36 goals with zero physical aborts**
across the nine Scope A cells. Both respond usefully to grip/hand-quality changes
in deterministic matched-state probes. That behavior comes from demonstrations;
PPO preserves it but does not demonstrate a new physical capability.

This is in-distribution capability-conditioned imitation, not convergence,
unseen-morphology generalization, or full completion of adaptive bouldering.
The experiment used **256 NEW PPO decisions**, deliberately below the authorized
1024 ceiling. No extended training, Scope B training, engine migration, push or
merge was performed.

Worktree: `/home/yuchan/Desktop/project/boulder_prototype-stage6`.
Branch: `feat/rl-profile-learning`, created after verifying the clean baseline
`a5684dcdb5a69bb878de614f11b02df8ddeb02f3`.
All 35 foundation source files, historical pilot scripts/configuration, dependency
lock and prior artifacts remain unchanged.

## Pilot Diagnosis

The existing 1024-decision checkpoint and logs were reused, not retrained.
Its 111 completed training episodes contained nine goals and 49 physical aborts;
670/1024 decisions were zero-time rejections. Native witness routes already reach
goals in every cell. Every live mask has **11 structural choices**, not a forced
single route and not a feasibility/success oracle.

The dominant older training aborts were:

| Cause | Count | Profile Counts P1/P2/P3 | Phase Evidence |
| --- | ---: | --- | --- |
| Hand returning to lower hold, unintended loaded contact with released upper hold | 26 | 8/12/6 | Immediately after release, timing consistent with THREE_POINT |
| Foot returning to lower hold, loaded moving-foot slip | 6 | 5/0/1 | Timing consistent with UNLOAD |
| Other hand/foot/WAIT slips | 4 | 2/0/2 | Preparation, reach, loading or WAIT localization |
| Remaining-hand-capacity support-reference failure | 13 | 0/5/8 | Three-point/reach timing |

Those older pilot rows omit exact executor phase labels; localization above uses
recorded timing/contact guards and source logic, not invented phase measurements.
There were zero recorded grip-guard releases. Capacity estimates are not native
reaction measurements, and an airborne moving foot at a controlled abort is not
evidence of foot slip, grasp rupture or a fall.

Credit is not entirely sparse: 177 decisions earned vertical-highwater credit and
207 earned transfer credit. But all 30 successful foot moves had **negative
immediate net reward**, approximately -0.140 to -0.129; later goal credit matters.
Only nine completed episodes reached the +5 goal, often after many -1 rejections.
The diagnosis supports exploration/temporal-credit inefficiency, not inaccessible
goals or a need to weaken safety masks. Rewards were not changed.

Offline probes of the old scratch policy hold dynamics, reference, warmstart,
contacts, progress and masks fixed. Initial matched-intervention L1 changes are
at most **0.001301**, and useful weak left/right preference signs hold in only
18/36 contrasts because the initial argmax always favors RH. Initial actor-layer
saturation was 0%; these probes do not support blaming initial Tanh saturation.
They do not diagnose every later visited state.

## Demonstrations And BC

Old artifacts contain validated action sequences but not complete per-decision
policy observations. We therefore **re-executed only the 14 already-validated
successful routes**, without route search, to record exact pre-action observations.
The dataset contains **42 rows, 14 native goals, all nine cells**, preserving both
routes in five dual-success cells and the sole validated route in four weak
asymmetric cells. These are three-action A=RH/LF/LH and B=LH/RF/RH sequences.

Each row stores the original schema-2 observation, original structural mask and
selected global action index. Profile/task/route/outcome and native telemetry are
separate metadata, never extra actor inputs. There are no future-state features,
feasibility labels, route IDs or teacher answers in the observation. Current
`control_reference` and native `warmstart` remain the existing legitimate inputs.

The actor is the original masked **402 -> 64 Tanh -> 64 Tanh -> 37** network.
A single fixed fit used 3000 full-batch masked-NLL epochs, Adam learning rate .001,
epsilon 1e-5, gradient norm .5 and seed 2027. No architecture/normalization change,
hyperparameter search or selection by later native evaluation was performed.
The best cloned actor was selected solely by training NLL; all cells are training
data, with **no held-out-state validation claim**.

NLL falls from **2.399170 to 0.165147**, close to the empirical floor **0.165035**.
Five identical source-observation groups have two valid teacher labels. Their
ambiguity explains the nonzero floor and 37/42 top-1 label agreement; those ties
must not be converted into invented unique optima.

All six critic tensors remain byte-identical to the historical initial model.
BC has zero PPO timesteps/updates and an unused empty PPO optimizer. Archive
roundtrip and transfer into freshly constructed checked PPO give **exact masked
probability parity on all 42 rows**. PPO starts at zero new decisions with fresh
Adam, not the BC optimizer or old scratch-PPO optimizer.

## Bounded PPO

The preregistered continuation plans **256 decisions**, two 128-decision rollouts,
rather than automatically consuming 1024 after an almost exact imitation fit.
It preserves four environments, `n_steps=32`, batch 64, three PPO epochs, gamma
.99, GAE lambda .95, learning rate .0003 and all other original PPO settings.
`configs/ppo_pilot.json` remains unchanged; BC and continuation settings are frozen
in their companion scripts and run manifests.

Stop rules retain the inherited numeric/mask/resource guards and add anchor-NLL
increase >.15 nats or physical-abort fraction >.10 after at least ten completed
episodes in a rollout. No additional native evaluation is spent on these checks.
Both updated checkpoints are validated before continuing; no stop triggered.

The final ledger reconciles **256 consumed/acknowledged/completed decisions**, no
pending or interrupted batches, two rollouts and 12 optimizer steps. Training
produced 84 completed three-transfer goals, zero rejections/aborts, and four
unfinished one-decision episodes discontinued at the planned cap without replay.
The latter are neither completed goals nor failures.

| Diagnostic | BC | PPO 128 | PPO 256 |
| --- | ---: | ---: | ---: |
| Demonstration anchor NLL | .165147 | .172437 | .181413 |
| Post-update KL | N/A | .006444 | .001463 |
| Completed goals in rollout | N/A | 40 | 44 |
| Physical-abort fraction | N/A | 0 | 0 |

PPO changes parameters and fits the critic, but slightly worsens imitation NLL.
That is not a native-performance improvement or a severe-degradation stop.
The unused 768 decisions were not spent on further runs or a search.

## Controlled Comparison

Six arms use four action seeds **8201-8204 per cell**, 36 episodes each, **216 total**.
Reference always executes A. The per-cell expert executes B only in weak left-easy
cells, otherwise A; it is an attainability benchmark, not a learned actor.
Random samples uniformly from the unchanged mask. Scratch is the existing immutable
1024-decision checkpoint. BC and BC+PPO are sampled policies with the same action
RNG conditions; no deterministic-action advantage is given to BC.

P1 = 850 N / fatigue .01 / recovery .05; P2 = 425 N / .05 / .02;
P3 = 425 N / .05 / .10. Left-easy has hand qualities L/R=1/.3; right-easy=.3/1.

| Cell | Ref A | Expert | Random | Scratch PPO | BC | BC+PPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 symmetric | 4/4 | 4/4 | 0/4 | 0/4 | 4/4 | 4/4 |
| P1 left-easy | 4/4 | 4/4 | 0/4 | 0/4 | 4/4 | 4/4 |
| P1 right-easy | 4/4 | 4/4 | 0/4 | 1/4 | 4/4 | 4/4 |
| P2 symmetric | 4/4 | 4/4 | 0/4 | 0/4 | 4/4 | 4/4 |
| P2 left-easy | 0/4 | 4/4 | 0/4 | 0/4 | 4/4 | 4/4 |
| P2 right-easy | 4/4 | 4/4 | 0/4 | 0/4 | 4/4 | 4/4 |
| P3 symmetric | 4/4 | 4/4 | 0/4 | 0/4 | 4/4 | 4/4 |
| P3 left-easy | 0/4 | 4/4 | 0/4 | 0/4 | 4/4 | 4/4 |
| P3 right-easy | 4/4 | 4/4 | 0/4 | 0/4 | 4/4 | 4/4 |

| Aggregate | Ref A | Expert | Random | Scratch | BC | BC+PPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Goals / 36 | 28 | 36 | 0 | 1 | 36 | 36 |
| Physical aborts | 8 | 0 | 18 | 20 | 0 | 0 |
| Mean pelvis gain (mm) | 83.347 | 88.551 | 61.076 | 60.701 | 88.551 | 88.551 |
| Mean climber COM gain (mm) | 79.232 | 83.506 | 55.973 | 55.050 | 83.506 | 83.506 |
| Mean native action seconds | 24.257 | 26.808 | 20.234 | 18.837 | 26.808 | 26.808 |
| Total decisions | 100 | 108 | 347 | 297 | 109 | 109 |
| Pre-execution rejections | 0 | 0 | 217 | 165 | 1 | 1 |
| Contact-invalid endpoints | 8 | 0 | 17 | 19 | 0 | 0 |
| Mean return | 3.381956 | 5.294137 | -7.415957 | -6.020194 | 5.266359 | 5.266359 |

Gains are actual final-minus-settled-source pelvis and climber-subtree COM, not
targets/highwater. Source settling is excluded from action seconds. All 1070
decisions had 11 structural choices and zero invalid selected actions. No measured
>0.15 m endpoint falls or grip-guard releases occurred. Rejections are not falls;
contact measurement validity does not imply contact safety at an abort.

BC and BC+PPO each execute 72 successful hand and 36 foot transfers. Both share
one zero-time PREFLIGHT foot rejection before a subsequent successful A route.
Their mean reward decomposition is goal +5, transfer +.75, highwater +.885509,
time -1.340400, risk -.000972 and rejection -.027778, with zero failure penalty.

All 36 paired BC/PPO goal, duration, rejection, contact and abort differences are
zero. Traces/native states match in 35 pairs; the remaining pair selects successful
mirrored B versus A in a symmetric cell. Its return delta, 7.24e-13, is roundoff,
not an improvement. Mean paired return delta is 2.01e-14. This supports decision
**B**, not a claim that a longer PPO run would necessarily help or never help.

Four action draws are still few: descriptive Wilson 95% intervals are [0,.490]
for 0/4 and [.510,1] for 4/4. Named physical resets are deterministic, all nine
cells were in BC training, and reference/expert repeats are identical trajectories.
These are action-sampling repeats, not unseen environments or independent training
runs. The scratch evaluation uses new seeds and therefore differs from its old
2/18 score. BC versus scratch is also an unequal training/data-information comparison.

## Aborts And Conditioning

New evaluation records selected primitive and executor phase where available:

| Arm | Abort Diagnosis |
| --- | --- |
| Reference | Eight capacity-reference failures during foot REACH; not native rupture |
| Random | Seven hand-return THREE_POINT contacts, one hand-REACH foot slip, seven foot-return UNLOAD slips, one WAIT guard, one foot-UNLOAD motor-reference failure, one foot-THREE_POINT capacity failure |
| Scratch | Eleven hand-return THREE_POINT contacts, one hand LOAD_TRANSFER foot slip, three foot-return UNLOAD slips, one foot LOAD stance slip, four hand-capacity reference failures in REACH/THREE_POINT |
| Expert / BC / BC+PPO | No physical aborts |

WAIT has no selected primitive phase. Uncollected phases remain unavailable.
One scratch native guard fails despite a valid fresh endpoint, so applied-solve
guards and endpoint validity are not interchangeable. Per-cell abort records and
full output-only diagnostics are in the evaluation JSON; none are actor features.

Final deterministic probes use 42 recorded rows, 37 unique observations. On each
of nine initial physical bases, capability/quality intervention copies keep native
dynamics/controller/reference/warmstart/contacts/progress/mask byte-identical.
Only declared capability/quality fields and algebraically consistent normalized
hand load/capacity/utilization change; observed loads and stamina are preserved.

| Initial Matched-State Probe | Scratch | BC | BC+PPO |
| --- | ---: | ---: | ---: |
| Useful weak left/right preference signs | 18/36 | 36/36 | 36/36 |
| Maximum matched probability L1 | .001301 | 1.999012 | 1.997623 |
| Correct first-hand probability in weak asymmetric cells | .146-.164 | .999495-.999557 | .998354-.999537 |

BC/PPO prefer LH for weak left-easy and RH for weak right-easy, without changing
physical state or drawing stochastic actions. This demonstrates meaningful input-
conditioned imitation in the trained bank, not merely different random samples.
PPO retains rather than originates it. Strong/symmetric ties have no invented
unique-correct label; postdecision probes have no oracle correctness label.

All 81 initial and 252 postdecision interventions pass the load-capacity check.
They remain **synthetic policy-input interventions**, not newly simulated physical
counterfactual trajectories or evolved-fatigue tests. The 36 sign contrasts reuse
nine bases and are not 36 independent native trials. Unseen morphology, continuous
capability ranges, source perturbations and independent training seeds are untested.

## Cost And Preservation

| Work | Observed Cost |
| --- | --- |
| Record validated demonstrations | 840.43 s; 201656 native/fatigue intervals |
| BC fit/export | Approx. 5.218 s by directory-birth/report timestamps; not monotonic runtime instrumentation |
| 256 new PPO decisions | 4522.64 s (75.38 min), 203.77 decisions/hour, 1.89 GiB peak summed RSS |
| Six-arm evaluation, including earlier BC-only collection | 11156.00 s (3.10 h), 2.04 GiB peak summed RSS |
| One final full regression | 10417.082 s; 840 passed, one skipped (841 total), exit 0 |

Evaluation worker-wall totals overlap: about 44290 s across workers, of which
42106 s is action execution; checkpoint loading totals only 5.39 s. Native
primitive/controller/reference/safety work dominates, not offline optimizer cost.
This does not mean `mj_step` alone is the bottleneck. Evaluation shared the host
with full regression, so its wall time is not a dedicated throughput benchmark.

The initial BC-only collection reported a worker-cleanup warning after all 36
episodes were saved. A process check confirmed no surviving evaluation workers;
checksum-only resume recovered all 36 without native reruns. Final six-arm evidence
is complete, stable and error-free. The progress file's always-true `incomplete`
flag is not the final verdict; `report.json` records 216/216 complete.

Foundation mechanics, slip/ROM/collision/contact limits, physical gains, fatigue,
reward, terminal/reset/mask contracts and schema 2 are unchanged. No videos were
rendered. Full regression repeats 14404-interval audited/training equivalence with
digest `c528c2c84990d99c47d857689d1a5885eb9e30d9c62b74b977c1249b5fcc700c`.
Log: `/home/yuchan/.local/share/opencode/tool-output/tool_13e1cb5b80012rsNN7QkA0G1mu`.
Scope B's longer-limb stance-foot slip, shorter-limb local ROM limitations and ROM
0.95 local candidate exhaustion remain unresolved; no global impossibility claim.

## Reproduction And Artifacts

The existing `requirements-ppo.lock` and local `.venv` were reused; no dependency
installation or version change was needed. Actual commands, from this worktree:

```bash
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
.venv/bin/python scripts/build_profile_demos.py --output outputs/profile-learning-demos --workers 4 --validated-report outputs/stage6b-ppo-mask-audit/report.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/train_profile_bc.py --dataset outputs/profile-learning-demos --output outputs/profile-learning-bc --initial outputs/stage6b-ppo-pilot/untrained.zip
.venv/bin/python scripts/probe_profile_policy.py --initial-observations outputs/stage6b-ppo-evaluation/episodes --checkpoints scratch=outputs/stage6b-ppo-pilot/model_1024.zip untrained=outputs/stage6b-ppo-pilot/untrained.zip --output outputs/profile-learning-probes-old
.venv/bin/python scripts/evaluate_profile_learning.py --policies bc --output outputs/profile-learning-evaluation --workers 4 --seeds 8201 8202 8203 8204
.venv/bin/python scripts/finetune_profile_ppo.py --bc outputs/profile-learning-bc/bc.zip --dataset outputs/profile-learning-demos --output outputs/profile-learning-ppo --config configs/ppo_pilot.json
.venv/bin/python scripts/evaluate_profile_learning.py --output outputs/profile-learning-evaluation --workers 4 --seeds 8201 8202 8203 8204
.venv/bin/python scripts/probe_profile_policy.py --dataset outputs/profile-learning-demos --checkpoints scratch=outputs/stage6b-ppo-pilot/model_1024.zip bc=outputs/profile-learning-bc/bc.zip bc_ppo=outputs/profile-learning-ppo/model_256.zip --output outputs/profile-learning-probes-final
.venv/bin/python -m unittest discover -s tests -v
```

Dataset, BC, continuation and probe destinations are exclusive. Evaluation resumes
only identical per-policy manifests and checksum-verified episodes; BC-only rows
are reused when the later BC+PPO arm is added. The continuation has no resume,
retry or budget-increase flag. These are reproduction records, not instructions
to automatically launch another experiment or spend the unused allowance.

Artifacts are local/offline under ignored `outputs/`: demonstrations and NPZ in
`profile-learning-demos`; `bc.zip`, NLL metrics/curve and provenance in
`profile-learning-bc`; authoritative `ledger.json`, `checkpoint_256.json`,
`model_256.zip`, metrics and worker logs in `profile-learning-ppo`; six-arm tables,
all pre-action observations/probabilities, native traces and aborts in
`profile-learning-evaluation`; deterministic probes in `profile-learning-probes-*`.

Dataset SHA: `0a43232f06daf3bf7872d1ba51f07e83176934d928d5326be8d172cbe71c64f6`.
BC SHA: `c70169bad2e7440f8f50d737120d1d23ecd5942de8d55a5a34dfdc71553c5e21`.
BC+PPO SHA: `6cceb572f7fa02a1ea8f9e53d2250ebc812bac88fae27ba8ed71af90eaf1a69b`.

**Recommended next experiment:** freeze BC as the incumbent and test held-out
capability/quality combinations and small declared source perturbations, comparing
native success/abort rate and matched-input sensitivity against the same baselines.
Improve demonstration coverage where imitation leaves its training distribution
before considering extra PPO. This requires separate scope approval; no new
experiment or Scope B expansion is performed here.
