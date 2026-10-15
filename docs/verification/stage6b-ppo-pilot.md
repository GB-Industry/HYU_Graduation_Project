# Stage 6B Integrated PPO Pilot

## Verdict

**One authorized Scope A pilot completed at exactly 1024 cumulative PPO decisions.**
There is a limited learning signal, but **useful capability-conditioned adaptation
is not established**. The frozen trained policy reached 2/18 evaluation goals,
versus 0/18 for random and untrained policies and 14/18 for fixed reference A.
Mean return and actual endpoint progress improved over the non-scripted baselines,
but physical aborts increased. Both trained goals came from one cell.

This is not convergence, morphology generalization, or completion of the graduation
project's morphology/capability-aware adaptive bouldering objective. No extended
training, Scope B training, engine migration, push, or merge was performed.

Worktree: `/home/yuchan/Desktop/project/boulder_prototype-stage6`.
Branch: `feat/stage6b-ppo-pilot`, created from verified clean
`95a9ea166dfecad4f3d03b607dc9439e456695cc`. All `src` files remain byte-identical
to that foundation. Historical pretraining authorization flags remain historical;
the new training manifest records the user's explicit authorization for this run.

## Nontriviality Audit

Before training, four spawned workers executed fresh reference routes A and B in
all nine cells: 18 episodes, 50 decisions, 14 native goals, four preserved
weak/asymmetric support-capacity aborts. Every decision had **11 structurally valid
actions**: 100% multiple-choice, zero empty masks, zero forced reference actions,
and zero singleton successful decisions. The preregistered stop threshold was
90% singleton successful decisions, with at least 50% multi-choice in every cell.

Structural validity is **not dynamic feasibility**. Masks do not test reach,
ROM, support admission, or future success; impossible targets remain selectable.
Native witnesses establish two successful routes in five cells and one in four.
Weak left-easy cells favor route B (LH -> RF -> RH), while weak right-easy cells
favor A (RH -> LF -> LH). Symmetric cells are mirror ties. Strong profiles complete
both routes even under quality asymmetry. No mask was weakened or made predictive.

The audit passed owned-state/reference handoffs and exact fatigue accounting over
236316 native intervals, including 1000 source intervals per episode. Its report
is `outputs/stage6b-ppo-mask-audit/report.json` and its readable per-cell audit is
`outputs/stage6b-ppo-mask-audit/report.md`.

## Configuration

| Setting | Executed Value |
| --- | --- |
| Algorithm / policy | SB3-Contrib MaskablePPO 2.9.0 / MultiInputPolicy |
| Runtime | Python 3.12.13, CPU Torch 2.10.0+cpu, SB3 2.9.0 |
| Native stack | MuJoCo 3.14.0, NumPy 2.5.3, Gymnasium 1.4.0 |
| Workers / rollout | Four independent spawned environments, 32 decisions each |
| Minibatch / epochs | 64 / 3; six optimizer steps per rollout |
| Gamma / GAE lambda | Ordinary per-action 0.99 / 0.95, including zero-time rejection |
| Learning rate / clip | 0.0003 / 0.2 |
| Entropy / value coefficient | 0.01 / 0.5 |
| Maximum gradient norm | 0.5 |
| Actor / critic | Standard two-layer 64 x 64 MLPs, unchanged SB3 Adam |
| Training seed | 314159 |
| Episode / integration | 12 actions, 120 native seconds, 2 ms timestep |
| Statistical normalization | None; original physically scaled schema-2 inputs retained |
| PPO target KL / post-update stop | 0.03 / 0.2 |
| Resource stops | 8 GiB summed process RSS, 12 active wall hours, 600 s native command |

Schema 2 includes current `control_reference` and native `warmstart`. Original
observations, rewards, structural masks and intrinsic-terminal bootstrap behavior
are forwarded unchanged. No duration-aware SMDP discounting or added rest action.
Cases cycle at episode boundaries through `(rank + 4 * episode_index) % 9`;
each change constructs a new named environment, never mutates an ongoing episode.

`configs/ppo_pilot.json` is frozen. `requirements-ppo.in` and generated
`requirements-ppo.lock` provide exact transitive versions/hashes and bind Torch
to its official CPU wheel for Python 3.12/Linux x86_64. Core native/render versions,
including fonttools 4.66.1, were preserved. SB3 2.9.0 supports Gymnasium 1.4.0;
no incompatible-version override or native-stack downgrade was used.

## Training Results

The run automatically passed 128 and 256 updated-decision checks and continued to
1024. Eight rollouts produced 48 optimizer steps. Every updated checkpoint,
including RNG state, was saved; no interruption or resume occurred. Consumed,
acknowledged, completed, durable receipt and action-row counts all equal 1024.
No pending batch, uncertain spent decision, numerical stop or resource stop exists.

Wall time was **11113.433 s (3 h 5 min 13 s)**, measured throughput **331.707
decisions/hour**. Sampled CPU was 17919.33 user + 116.80 system seconds; peak
summed parent/descendant RSS was **1922.223 MiB (1.877 GiB)**. RSS counts shared
pages per process. This is actual synchronous PPO cost, not the faster independent
scripted-mixture benchmark: slow transfers stall other workers at vector steps.

| Diagnostic | First Update | Last Update |
| --- | ---: | ---: |
| Entropy (nats; log(11) = 2.397895) | 2.397626 | 2.350777 |
| Post-update KL | 0.000904 | 0.002692 |
| Mean value estimate | -1.147176 | -4.410032 |
| Value loss | 14.323244 | 8.260162 |
| Logged loss | 5.457245 | 3.906817 |
| Mean completed rollout-episode return | -9.035135 | -5.355675 |

Losses and returns fluctuate; decreasing entropy or changed weights do not alone
prove useful learning. Post-update KL stayed in [0.000852, 0.002692]; both clipping
fractions were zero. Masked-action probabilities were exactly zero and maximum
probability-sum error was 1.79e-7. All 1024 live masks had 11 choices; no invalid
action was sampled. Focused checks at 128/256 reused the actual updated rollout,
verified checkpoint hashes, and consumed zero extra native decisions.

Training finished 111 episodes: nine goals, 49 terminal physical aborts, 53 action
budgets. Four unfinished episodes contain the remaining 20 decisions and were
discontinued at the collection cap, not counted as completed episodes. All nine
cells received decisions; the evolving training policy found goals in seven cells.
These training counts are not frozen-policy evaluation scores.

Of 1024 decisions, 670 were zero-time pre-execution rejections, 305 successful
actions (including WAIT), and 49 physical aborts. Rejections preserve state,
fatigue and reference; they are not falls. The 49 aborts comprise 36 contact-loss
and 13 remaining-hand-capacity control/admission failures, not 49 grasp ruptures.
Recorded endpoint drops never exceeded the 0.15 m large-fall criterion; absence
of a recorded large fall is not a claim of safe contacts throughout failed actions.

There were 975848 action intervals plus 115000 source-settling intervals, each
paired with exactly one owned fatigue update. No native state was replayed or
repaired. Native warnings, nonfinite values, undeclared/root forces and broken
reference/state handoffs fail closed rather than becoming training samples.

## Frozen Evaluation

Each policy was evaluated in all nine cells with action seeds **7001 and 7002**:
18 fresh episodes/policy, 72 total. Random is uniform over the structural mask;
both PPO policies are sampled, not deterministic. Untrained means the saved
zero-update initial checkpoint, not a separately initialized model. Reference is
preregistered **route A for every cell**, not the better route selected afterward.
Trained selection follows the ledger's immutable committed 1024-decision archive,
not a potentially stale latest-model mirror.

Named resets have deterministic physics. Seeds vary action RNG only, paired
between PPO checkpoints; they are not physical-source diversity. Two draws/cell
give very wide descriptive Wilson 95% intervals: 0/2 is [0, 0.658], 2/2 is
[0.342, 1]. Reference repetitions are identical trajectories, not independent
physical samples. There is one training seed, so no across-training-run uncertainty
estimate or robust statistical improvement claim is available.

P1 = 850 N / fatigue 0.01 / recovery 0.05;
P2 = 425 N / 0.05 / 0.02; P3 = 425 N / 0.05 / 0.10.
Left-easy means hand qualities L/R=1/0.3; right-easy means 0.3/1.

| Cell | Reference | Random | Untrained | Trained |
| --- | ---: | ---: | ---: | ---: |
| P1 symmetric | 2/2 | 0/2 | 0/2 | 0/2 |
| P1 left-easy | 2/2 | 0/2 | 0/2 | 0/2 |
| P1 right-easy | 2/2 | 0/2 | 0/2 | 0/2 |
| P2 symmetric | 2/2 | 0/2 | 0/2 | 0/2 |
| P2 left-easy | 0/2 | 0/2 | 0/2 | 0/2 |
| P2 right-easy | 2/2 | 0/2 | 0/2 | 0/2 |
| P3 symmetric | 2/2 | 0/2 | 0/2 | 0/2 |
| P3 left-easy | 0/2 | 0/2 | 0/2 | **2/2** |
| P3 right-easy | 2/2 | 0/2 | 0/2 | 0/2 |

| Aggregate (18 Episodes Each) | Reference | Random | Untrained | Trained |
| --- | ---: | ---: | ---: | ---: |
| Goals | 14 | 0 | 0 | 2 |
| Goal fraction, descriptive Wilson 95% | .778 [.548,.910] | 0 [0,.176] | 0 [0,.176] | .111 [.031,.328] |
| Mean return | 3.382 | -8.523 | -8.648 | -6.555 |
| Mean actual pelvis gain (mm) | 83.347 | 50.372 | 55.464 | 70.819 |
| Mean actual climber COM gain (mm) | 79.232 | 46.171 | 50.005 | 64.308 |
| Mean native action duration (s) | 24.257 | 13.504 | 16.071 | 22.687 |
| Mean action count | 2.778 | 10.500 | 11.000 | 9.722 |
| Rejected decisions (total) | 0 | 141 | 141 | 103 |
| Structurally invalid decisions | 0 | 0 | 0 | 0 |
| Contact-invalid decision endpoints | 4 | 5 | 4 | 8 |
| Physical-abort episodes | 4 | 5 | 6 | 9 |
| Recorded large-fall episodes | 0 | 0 | 0 | 0 |

Pelvis/COM values are measured final-minus-settled-source physical positions,
not target heights or reward highwater. Physical duration excludes two-second
source settling. Contact measurement validity differs from contact safety: all
measurements were valid, but failed contacts are retained as failures. All 385
evaluation rejections were zero-time and nonfall outcomes; all 21 contact-invalid
endpoints were terminal aborts. No grip-guard releases were recorded.

Mean reward components, in the same policy order:

| Component | Reference | Random | Untrained | Trained |
| --- | ---: | ---: | ---: | ---: |
| Vertical highwater | .775720 | .476712 | .547487 | .673747 |
| Valid transfer | .638889 | .361111 | .444444 | .583333 |
| Goal | 3.888889 | 0 | 0 | .555556 |
| Native elapsed time | -1.212867 | -.675178 | -.803528 | -1.134361 |
| Fatigue risk | -.042009 | -.019416 | -.002968 | -.011097 |
| Rejected transfer | 0 | -7.833333 | -7.833333 | -5.722222 |
| Physical failure | -.666667 | -.833333 | -1.000000 | -1.500000 |
| Invalid action | 0 | 0 | 0 | 0 |

Evaluation completed 612 decisions and 760668 native/fatigue intervals, including
72000 source intervals. All episode payloads/checkpoints/source freezes validate.
Observed evaluation wall was 3341.440 s (55.69 min), peak summed RSS 1.934 GiB.
Full regression shared the host; evaluation wall is not a dedicated throughput
benchmark. No training update occurred during evaluation.

## Learning Interpretation

Against untrained PPO, recorded paired mean return improves by **2.093** and
pelvis/COM gain by **15.355/14.303 mm**. Return improves in 11 pairs, ties in five,
worsens in two; success improves in two pairs and ties in 16. Against random,
mean return improves by 1.968. These are descriptive contrasts, not causal proof
or evidence across independent training runs. Physical-abort frequency increases
to 9/18 from untrained 6/18 and random 5/18. Fewer rejection penalties and greater
progress do not establish a safer policy. No positive-reward rejection/WAIT exploit
was observed; both trained goal episodes still have negative mean return (-1.232)
because their paths contain many rejected actions.

Same-initial-state checkpoint probability L1 changes are 0.3183-0.3190. Mean
probability of the two canonical hand targets rises from 18.15% to 31.03%; far-hand
target mass falls from 18.26% to 12.22%. This supports a broad learned action bias,
not merely a changed random seed or a mask-forced sequence.

However, the trained initial **argmax is RH -> reach_target in every cell**.
Maximum cross-cell single-action probability variation is just **0.043 percentage
points**; maximum cross-cell L1 is 0.001304. The useful weak left-easy/right-easy
LH/RH preference switch is absent, even slightly reversed. First sampled actions
match trained/untrained in 15/18 pairs; changing samples across cells is confounded
by case-specific RNG streams. Later physical states also differ. Thus useful
capability-conditioned adaptation is **not demonstrated**, and we cannot exclude
or establish conditioning at unprobed later states.

Next research recommendation, not executed or authorized here: preregister
matched-state capability/quality sensitivity probes and more independent short
training/evaluation seeds within Scope A, measuring goal rate **and** physical
abort rate. Investigate why 65% of training decisions are zero-time rejections
before considering larger training budgets. Do not hide these choices with a
future-success mask, retune physical gates, or infer any Scope B generalization.

## Preservation And Evidence

The expensive full discovery was run **once** near final integration: **769 tests
in 9580.590 s, 768 passed, one skipped, zero failures/errors, exit 0**. The skip is
the inapplicable missing-MuJoCo path. Log:
`/home/yuchan/.local/share/opencode/tool-output/tool_13cb60092001OGYeUqU9HpznyF`.
Focused implementation checks passed 83 tests, plus a native settled-source/WAIT
telemetry smoke. Checkpoint checks at 128/256 passed on actual updated data.

All 35 foundation `src` hashes equal Stage6B-1. Native PD gains, torque ceilings,
fatigue equations/capacities, ROM, collisions, strict capture, 0.01 m/s foot-slip
gate, sustained readiness, rewards, masks and reset contracts are unchanged.
Full regression repeats strict audited/training native equivalence over 14404
intervals in each mode, retaining digest
`c528c2c84990d99c47d857689d1a5885eb9e30d9c62b74b977c1249b5fcc700c`.
No unnecessary videos were generated.

Scope B remains exploratory: longer-limb native stance-foot slip, shorter-limb
local ROM limitations, and ROM 0.95 local candidate exhaustion. Original diagnoses
remain under `outputs/stage6b1-morphology-provenance-v2`; no global physical
impossibility or morphology-training success is asserted.

| Deliverable | Artifact |
| --- | --- |
| Training entrypoint / configuration | `scripts/train_ppo_pilot.py`, `configs/ppo_pilot.json` |
| Native transport / evaluation | `scripts/ppo_pilot_support.py`, `scripts/evaluate_ppo_pilot.py` |
| Dependency input / hash lock | `requirements-ppo.in`, `requirements-ppo.lock` |
| Audit | `outputs/stage6b-ppo-mask-audit/report.json`, `report.md`, `freeze.json` |
| Run provenance / budget | `outputs/stage6b-ppo-pilot/manifest.json`, `ledger.json`, `report.json` |
| Checkpoints / focused gates | `model_128.zip` through `model_1024.zip`, `checkpoint_*.json`, `rng_*.pt`, `focused_checks_128.json`, `focused_checks_256.json` under the run directory |
| Initial baseline | `outputs/stage6b-ppo-pilot/untrained.zip`, `untrained.json` |
| Metrics / curves / resources | `outputs/stage6b-ppo-pilot/metrics.csv`, `training_curves.png`, `session-000/resources.csv` |
| Native per-step/per-episode evidence | Run `session-000/worker-*/actions.jsonl`, `episodes.jsonl`, receipts and reset logs |
| Four-policy per-cell results / full traces | `outputs/stage6b-ppo-evaluation/report.json`, `report.md`, `episodes/*.json` |

Large outputs remain local/offline/ignored, not embedded in Git. Trained archive
SHA-256: `dd6f82d1f7589e8e7cf03f34eb186ee09ba50d69149cc947c111539310f63ddc`.
Untrained archive SHA-256:
`40ba0208fed3aeb7b72416e7f4ad34e230156812c39d528bb5455a731e1f7da2`.

## Commands And Resume

Executed from the authorized worktree, using only its local environment:

```bash
UV_SYSTEM_CERTS=true uv pip compile --quiet --python .venv/bin/python --generate-hashes requirements-ppo.in --output-file requirements-ppo.lock
UV_SYSTEM_CERTS=true uv pip install --python .venv/bin/python --require-hashes -r requirements-ppo.lock
uv pip check --python .venv/bin/python
export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
.venv/bin/python scripts/audit_pilot_masks.py --freeze
.venv/bin/python scripts/audit_pilot_masks.py --run
.venv/bin/python scripts/train_ppo_pilot.py --config configs/ppo_pilot.json --output outputs/stage6b-ppo-pilot --audit-report outputs/stage6b-ppo-mask-audit/report.json
.venv/bin/python scripts/evaluate_ppo_pilot.py --run outputs/stage6b-ppo-pilot --output outputs/stage6b-ppo-evaluation --workers 4 --seeds 7001 7002
.venv/bin/python -m unittest discover -s tests -v
```

Do not rerun these training commands as automatic extended training. New output
destinations are required for a separately authorized training reproduction. The
audit specifically uses the fixed exclusive path `outputs/stage6b-ppo-mask-audit`
and requires branch `feat/stage6b-ppo-pilot`; a new audit needs a fresh authorized
checkout/location where that path does not exist, not deletion or overwriting of
the preserved evidence. Audit and run manifests freeze code/config/dependencies;
installation requires Linux x86_64/glibc >=2.28 and the Python 3.12 CPU wheel.

For an externally interrupted, unfinished run on its frozen checkout, the training
command accepts `--resume`. The write-ahead ledger counts every dispatched action,
including uncertain interrupted requests, against the **same** 1024 cap. Updated
checkpoint/optimizer/RNG state can resume; native episode state cannot. Partial
episodes are explicitly discontinued, never replayed, and residual budgets below
one 128-decision rollout do not overshoot the cap. Numerical/resource/safety stops
are latched and cannot be cleared by ordinary resume. The completed run has no
remaining training budget. Evaluation can resume identical verified episode
artifacts without retraining; default evaluation requires the final immutable
1024-decision checkpoint. `--allow-partial` is explicit early-stop reporting only.
