# Policy Learning Integrity And Generalization

## Findings

**The previous BC-to-PPO experiment is valid: PPO updated the actor, changed its
distribution, and evaluation executed the correct distinct checkpoints.** Equal
training-bank outcomes do not imply a frozen actor or failed checkpoint loading.
The earlier conclusion remains valid only as **no meaningful additional measured
task performance on that bank**, not as optimization failure or identical policies.

Frozen BC/PPO policies also transfer successfully to six preregistered held-out
capability/quality cases: **24/24 goals each**. They fail in two extrapolation cases
where neither stock route reaches a goal. Global physical feasibility there remains
unknown. The positive result is limited transfer at fixed morphology and geometry;
it does not establish broad adaptive bouldering or necessary held-out conditioning.

No new BC/PPO training, demonstrations, optimizer updates, Scope B training, GPU
expenses, remote pushes or merges were used. All cases and checkpoints were fixed
before new native policy outputs; no case was replaced or used for model selection.

## Isolation And Architecture

Baseline: `feat/rl-profile-learning` at
`10d438d97df51e22298f8a756e5e72749de3faf0`, verified clean.
New worktree: `/home/yuchan/Desktop/project/boulder_prototype-policy-integrity`.
Development branch: `feat/policy-integrity-generalization`.

The historical worktree `/home/yuchan/Desktop/project/boulder_prototype-stage6`
remains a read-only artifact/runtime root. Its existing CPU `.venv/bin/python` is
used with explicit **active** source paths. No copied/symlinked output bank,
dependency installation, old ROOT rebinding in production, or native-source change
is needed. Historical source/blob identities and active package import paths are
checked independently of checkpoint hashes.

Additive components follow the existing repository's research-script structure:

- `audit_policy_integrity.py`: reproducible tensor/distribution/provenance/RNG audit,
  with reusable rollout-export, independent GAE and split-gradient diagnostics.
- `evaluation_support.py`: immutable declared cases and opt-in native quality
  metering, reusing original environment/reward/mask/terminal behavior. It does not
  expand the Scope A training registry.
- `evaluate_generalization.py`: explicit source/artifact/output roots, fixed case
  manifest, native witnesses, frozen actors, checksummed episodes, resumability,
  cumulative wall/RSS guards, and all-case/witness-supported reporting.
- `analyze_generalization.py`: offline matched-input controls, exact-demo novelty
  checks and correctly weighted quality aggregation. It does not change the cases.
- `run_isolated_tests.py`: explicit, per-test legacy fixture bridge; no production
  path changes, skipped assertions or changed historical files.

All original 35 package sources and historical producer scripts remain unchanged.
The 312-file profile-learning artifact snapshot is SHA-identical before/after,
aggregate hash `9f366734af9f1f499795a76a2082e0c6de4270b0b9ac517c30b94fbf928169da`.

## What PPO Changed

All six actor tensors changed, including both hidden layers and action head:

| Comparison | Changed Actor Scalars / 32357 | Actor Delta L2 | Relative L2 |
| --- | ---: | ---: | ---: |
| BC -> PPO-128 | 20290 | .061862729 | .282353% |
| PPO-128 -> PPO-256 | 20405 | .020401882 | .093117% |
| BC -> PPO-256 | 20684 | .081712595 | .372951% |

Actor Adam moments are nonzero and step counters are 6/12 at the updated
checkpoints. All six critic tensors also change; the historical parameter-delta
metric combines actor and critic and should not be called actor-only evidence.

Readouts below feed **exactly the same observations and masks** to both actors:

| Saved Input Set | Changed Distributions | Same Argmax | Mean / Maximum L1 |
| --- | ---: | ---: | ---: |
| Demonstrations | 42/42 | 38/42 | .066455 / .550267 |
| BC's evaluated decision states | 109/109 | 101/109 | .051305 / .550267 |
| PPO's evaluated decision states | 109/109 | 101/109 | .051305 / .550267 |
| All six prior arms' decision states | 1070/1070 | 922/1070 | .120331 / 1.789603 |

The last set is off-policy input analysis, not new native performance. For a
concrete unchanged-argmax example, P3 symmetric initial RH probability changes
**.500381 -> .694409 -> .775504**. Teacher NLL rises .165147 -> .172437 -> .181413,
principally because PPO reweights ambiguous valid routes rather than matching the
teacher's 50/50 frequency. That alone does not indicate RL failure.

All 216 old episode identities and checkpoint bindings validate. CPU single-input
inference reproduces saved probabilities bit-exactly, including all 218 BC/PPO
decisions and 297 scratch decisions. Torch RNG replay reproduces **218/218 sampled
BC/PPO actions**. Restoring the pre-action RNG and swapping actors yields the same
choice in 108/109 decisions for each arm.

Thus 35/36 old paired trajectories are identical; the remaining pair chooses two
successful mirror routes. Its return delta is 7.24e-13, roundoff. This supports:
effective actor optimization, parameter/distribution changes, some argmax/sampled
action changes, and no meaningful measured old-bank task delta. It does **not**
support a stale checkpoint or no-update diagnosis.

Batch/single kernels are not always bit-exact. The 5e-7 absolute parity gate holds
for demonstrations and BC/PPO visited states; some other-arm off-policy inputs
reach **1.37e-6**. Those exceedances are explicitly reported, not silently accepted
or misclassified as checkpoint corruption.

Historical transition log-probabilities, old values, advantages, GAE targets and
actual gradient tensors were not saved. Adam moments are not gradients, episode
return sums are not GAE targets, and loading a fresh empty rollout buffer cannot
recover history. The new tested `capture_rollout()`/`gradient_summary()` APIs
support hashed exports and actor/critic separation, but are **not retroactively
wired into the frozen trainer**. Exact historical surrogate/entropy/clipping
attribution remains unavailable and must be instrumented before another training run.

## Held-Out Experiment

`configs/generalization_cases.json` was frozen with zero models loaded and zero
native episodes started. Config SHA:
`adbae1887580015670c6d450e0b804e8cee71239d1cbe103a5ba42d464fb995d`.
All retain baseline morphology, mass, ROM, motor properties, world geometry,
friction, collision/capture/slip/readiness gates and reward definitions.

| Case | Category | Grip N / Fatigue / Recovery | Hand Qualities L/R |
| --- | --- | --- | --- |
| H1 | Profile interpolation | 637.5 / .030 / .055 | 1 / .3 |
| H2 | Profile interpolation, mirrored task | 637.5 / .030 / .055 | .3 / 1 |
| H3 | New combination of known capability levels | 850 / .050 / .020 | 1 / .3 |
| H4 | New combination of known capability levels | 425 / .010 / .100 | .3 / 1 |
| H5 | Grip extrapolation, 10% below training minimum | 382.5 / .050 / .020 | 1 / .3 |
| H6 | Fatigue extrapolation, 20% above training maximum | 425 / .060 / .100 | .3 / 1 |
| H7 | New joint environmental-quality combination | 425 / .050 / .020 | .65 / .45 |
| H8 | Mirrored joint environmental-quality combination | 425 / .050 / .020 | .45 / .65 |

H1/H2 interpolate the capability triples as .5 P1 + .25 P2 + .25 P3. H7/H8 are
individually in-range quality values but **outside the joint training-task convex
hull**: their quality sum is 1.10, below the hull minimum 1.30. Historical case IDs
containing "interpolation" do not imply joint interpolation. Quality is a real
capacity parameter, not decorative metadata; no geometry variation was tested.

The bank is held out from the nine-cell BC dataset, not claimed absent from every
historical declaration. A/B witnesses run once each from fresh sources and stop
on rejection/abort/three moves. Each frozen policy runs four matched action seeds,
9301-9304, per case. Total: **144 episodes, maximum 1584 macro decisions**. There
is no expert route choice or feasibility outcome fed into learned actor inputs.

| Case | Witness A/B | BC | PPO-256 | Scratch-1024 | Random |
| --- | --- | ---: | ---: | ---: | ---: |
| H1 | Goal / Goal | 4/4 | 4/4 | 1/4 | 0/4 |
| H2 | Goal / Goal | 4/4 | 4/4 | 1/4 | 0/4 |
| H3 | Goal / Goal | 4/4 | 4/4 | 1/4 | 0/4 |
| H4 | Goal / Goal | 4/4 | 4/4 | 0/4 | 0/4 |
| H5 | Abort / Abort | 0/4 | 0/4 | 0/4 | 0/4 |
| H6 | Abort / Abort | 0/4 | 0/4 | 0/4 | 0/4 |
| H7 | Goal / Goal | 4/4 | 4/4 | 0/4 | 1/4 |
| H8 | Goal / Goal | 4/4 | 4/4 | 1/4 | 0/4 |

All 144 sources admit and settle. All records are valid, with stable frozen inputs
and no runtime errors. H5/H6 witnesses abort during foot transfer because the
support reference exceeds remaining-hand capacity. Hands can remain under actual
native capacity while the estimator rejects; this is not native grasp rupture.
Neither a failed stock reference nor the four learned-policy failures establishes
global physical impossibility. No failed case was dropped.

Across all eight cases, BC/PPO each have **24/32 goals and eight aborts**; scratch
4/32 and 17 aborts; random 1/32 and 18 aborts. Separately, on the six cases with
goal witnesses:

| Policy | Goals | Mean Return | Pelvis / COM Gain mm | Mean Action Time s | Decisions / Rejections per Episode |
| --- | ---: | ---: | --- | ---: | --- |
| BC | 24/24 | 5.295109 | 88.551 / 83.506 | 26.808 | 3 / 0 |
| PPO | 24/24 | 5.295109 | 88.551 / 83.506 | 26.808 | 3 / 0 |
| Scratch | 4/24 | -4.970932 | 66.426 / 60.822 | 22.854 | 8.042 / 4.292 |
| Random | 1/24 | -7.882751 | 52.054 / 47.153 | 17.111 | 9.875 / 6.792 |

Shorter failed trajectories are not an efficiency improvement. BC/PPO paired goal,
decision-count and duration differences are zero; eight pairs choose different
successful mirrored routes. Maximum absolute return delta remains 7.24e-13.
Grip margins change nonuniformly: PPO-minus-BC mean minimum endpoint hand margin
is +11.885 N in H2 but -11.165 N in H7. Equal task scores therefore do not establish
equal risk, nor uniformly improved physical quality.

Four action draws are descriptive, not independent physical trials: source resets
are deterministic. Wilson 95% intervals remain wide, about [.510,1] for 4/4.
There is one historical BC fit/PPO continuation and no new model selection.

## Conditioning Versus Memorization

No actual held-out initial observation, nor any of the **88 BC or 88 PPO decision
inputs**, exactly matches a demonstration across all fourteen fields/dtypes.
Successful transfer therefore extends beyond exact saved examples. It does not
fully rule out route templates, interpolation or other shortcuts.

192 deterministic matched-input readouts hold each physical base's qpos/qvel,
warmstart, controller reference, control, progress, contacts and mask fixed. Only
capability/quality features and algebraically consistent normalized hand
load/capacity/utilization change. All tested cells are load-admissible.

| Policy | Maximum Within-Base Probability L1 | Argmax Changes From Actual Source |
| --- | ---: | ---: |
| BC | 1.999323 | 32 |
| PPO | 1.998596 | 24 |
| Scratch | .001345 | 0 |

This establishes actual input sensitivity rather than differences caused solely by
physical states or random samples. For H7, actual initial LH probability changes
from **.913442 BC to .209791 PPO**, flipping argmax, while both routes still work.
The interventions are synthetic policy inputs, not simulated physical
counterfactual trajectories or tests of evolved fatigue.

**Necessary/useful held-out adaptation remains unidentifiable in this bank:** both
stock routes succeed in all six supported cases, so a simple fixed A or B recipe
would also succeed there. Neither route succeeds in H5/H6. Do not assign a unique
correct held-out action, call confidence feasibility, or equate these results with
unseen morphology/geometry generalization. Training-bank conditioned imitation
remains supported; broad adaptive strategy selection remains an open research goal.

## Physical And Motion Quality

Opt-in metering taps original commands, integration, fatigue callbacks, contact
queries and owner readiness once. It adds no native steps or forward solves and
does not modify policy inputs. Source settling and climbing are separate; all
integrated abort intervals are counted. Nonfinite/exceptional intervals are marked
unavailable, not silently filled with healthy zeros.

There are **144000 source + 1572504 action intervals**, with identical fatigue
counts. All 65 goals have actual final-reference ownership and **0.500 s sustained
readiness**. There are zero measured >.15 m endpoint falls, not zero aborts. The
55 aborts include capacity/motor-reference failures, contact loss and one
pre-integration hand-grip failure; failures remain in all-case metrics.

For BC/PPO's 24 attainable successes each, pooled action RMS / maximum values are:

| Metric | RMS | Maximum Absolute |
| --- | ---: | ---: |
| Generalized root linear speed, m/s | .011611 | .042275 |
| Generalized root angular speed, rad/s | .018284 | .065536 |
| Hinge speed, rad/s | .052655 | .519141 |
| Native applied hinge acceleration, rad/s^2 | .529736 | 173.551 |
| Finite-difference hinge acceleration, rad/s^2 | .461045 | 160.180 |
| Finite-difference hinge jerk, rad/s^3 | 293.758 | 118914.1 |

Mean absolute actuator action work is **135.134 J per attained goal**. This is
native torque times midpoint hinge velocity times dt, not metabolic energy.
Requested clipping and applied-at-limit flags, root/external actuator-force
channels and warning counters are zero in measured intervals. Large acceleration/
jerk transients remain visible; low speeds and settled goals are not proof of
human-like naturalness or calibrated smoothness quality.

Fresh required-stance support is valid on every sampled action interval. Applied
feet have only **40.636% overall action coverage**, including one failing stance
sample out of 638999. Applied source-foot data are unavailable. An airborne moving
foot is excluded from the invariant-stance denominator **throughout** its primitive,
not phase-by-phase certification; raw both-feet support is also reported. Applied
and endpoint force epochs, hand load/capacity/margin and coverage counts remain
separate. There are 53 contact-invalid decision endpoints; required stance alone
does not certify every hand/moving-foot/body-contact guard.

Detailed primitive phase/tracking histories and failed-estimator demand are not
persisted by this runner. Some contact-guard epochs are unavailable. Reports retain
those gaps rather than inferring exact failure timing. No new episode videos or
independent naturalness assessment were produced.

## Cost And Verification

Before execution, historical cost scaling estimated 2.07 hours, planned 2-3 hours
with metering, and fixed a **4-hour cumulative ceiling**, 8 GiB RSS limit and
1800-second episode timeout. A 60-second finalization reserve is enforced.

| Work | Actual Cost |
| --- | --- |
| Reproducible historical integrity audit v2 | 17.811 s, no native steps |
| Held-out 144-episode run, including final publication | 8236.815 s / 2.288 h, peak sampled process RSS 1.993 GiB |
| Offline matched-input/novelty analysis | 10.16 s, no sampled actions or updates |
| Dedicated meter-on/off native equivalence | Two tests, 642.641 s |
| Raw full discovery | 921 tests, 12130.155 s, see fixture qualification below |

Native quality ON/OFF tests match integration states, forces, fatigue, observations,
masks, rewards, reference handoffs and owner readiness through source/WAIT/goal,
atomic rejection, and an abort including its last interval. The full run also
retains the strict historical 14404-interval native-equivalence digest
`c528c2c84990d99c47d857689d1a5885eb9e30d9c62b74b977c1249b5fcc700c`.
Full regression shared the host with evaluation; wall figures are not a dedicated
worker-scaling experiment. No fidelity shortcut was used.

**Full-test qualification:** raw isolated discovery produced 917 passes, two
failures, one error and one skip. All three failures were legacy path assumptions:
one read-only artifact test expected local ignored BC outputs; two synthetic resume
tests expected a worktree-local canonical interpreter. An explicit per-test fixture
bridge verifies both roots' baseline blobs and runtime, restores globals, keeps
temporary writes active-worktree-local and preserves original assertions. All
three reran successfully in 1.127 s; its 21 unit tests and 12 new offline-analysis
tests passed separately. No second expensive full run was made, and this is **not
reported as a new 921-pass invocation**.

Raw full log: `/home/yuchan/.local/share/opencode/tool-output/tool_142d3a746001B0HbMruTzwgYlv`.
Fixture report: `outputs/isolated-test-fixtures.json`. Historical artifacts and
production roots remain unchanged by the test-only contexts. No native physical
regression failed. Scope B diagnoses remain preserved, not solved by this work.

## Reproduction And Direction

From the new worktree, using the existing read-only CPU environment:

```bash
BASE=/home/yuchan/Desktop/project/boulder_prototype-stage6
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
"$BASE/.venv/bin/python" scripts/audit_policy_integrity.py --artifact-root "$BASE" --output outputs/policy-integrity-audit-v2
"$BASE/.venv/bin/python" scripts/evaluate_generalization.py --config configs/generalization_cases.json --artifact-root "$BASE" --output outputs/heldout-generalization --plan
"$BASE/.venv/bin/python" scripts/evaluate_generalization.py --config configs/generalization_cases.json --artifact-root "$BASE" --output outputs/heldout-generalization --resume --authorize-native
"$BASE/.venv/bin/python" scripts/analyze_generalization.py --evaluation outputs/heldout-generalization --output outputs/generalization-analysis --artifact-root "$BASE"
"$BASE/.venv/bin/python" -m unittest discover -s tests -v
"$BASE/.venv/bin/python" scripts/run_isolated_tests.py --artifact-root "$BASE"
```

These are executed-command records. Existing audit/analysis/fixture destinations
are exclusive; choose new destinations for reproduction. A held-out resume verifies
the complete manifest/episode hashes and never retries dispatched jobs or resets
the wall budget. A future full regression with explicit legacy fixtures can use
`run_isolated_tests.py --suite all --artifact-root "$BASE" --report outputs/regression-with-fixtures.json`;
that additional full run was not performed here.

All large evidence remains local/ignored under this new worktree's `outputs/`.
Authoritative audit: `policy-integrity-audit-v2/report.json`; held-out outcomes:
`heldout-generalization/report.json` and checksum-bound `episodes/`; matched controls
and quality aggregation: `generalization-analysis/report.json`. Original BC/PPO
archives were read from the baseline, never rewritten.

**Next direction:** retain BC as a strong finite-recipe incumbent, not a solved
adaptive climber. Independently map a small held-out envelope with a unique native
route witness or materially different risk/efficiency, then freeze it before
policy evaluation. Investigate reference/support limitations where both routes
fail rather than calling those cases globally impossible or blindly extending
PPO. Before any separately approved training, wire the tested rollout/gradient
exports into the new training run and preregister a physically meaningful objective
with measurable headroom. Morphology, new geometry and dynamic/recovery skills
remain separate future work.
