# Coordinated stance learning

This is a local bounded comparison from `7ea94fe`. The original attachment checkpoints, 30-coordinate independent stance defaults, Warp contact owners, and fused PPO are unchanged. All outcomes below are on exposed development layouts, not on an untouched test bank. A successful partial unload still has four contacts. A successful excursion also has four contacts, even if its posture changes substantially.

## Method and diagnosis

- Independent B-wide PPO at 300 ms (12,288 decisions) provided useful small excursions, but 121/1,250 endings breached physical guards and none sustained a 20% unload. Relevant Native controls measured same-leg hip pitch + knee flexion unloading by more than 20% for about two seconds, whereas lateral hip yaw/roll frequently lost shoes. Fast independent changes can oppose a load redistribution even with a correctly tracked reference. A lower failure rate by itself does not establish that commands reach the required amplitude or sustain the goal. Fixed-anchor near-touch does not exercise this controller.
- The opt-in `coordinated` action map is full rank with bounded row 1-norm and no post-sample random variable. Opposite-sign trim complements same-leg hip/knee flexion; ankle roll carries a small same-sign waist component; hip yaw/roll and arm trims have smaller amplitude. Grip and allocator are unchanged. The original independent cube is still selectable, and notably reaches larger single-coordinate amplitudes than the coordinated image. The conditioning here is a fixed mechanical basis, not state-dependent variance. In a matched Native noise probe, guard failures dropped 15/16 to 6/16, median peak slip 33.2 to 3.9 mm/s, with no sustained unload. Measured contact under the authoritative guard, not an inferred reaction, determines the outcome.
- PPO stores the Gaussian latent and the log density of its squashed policy coordinate `z`. Physics receives `M z` in both sampling and evaluation. In a physical-coordinate expression the constant `-log|det M|` cancels in the old/new ratio, and KL is invariant on the shared image. No density is carried across independently versioned maps. `standard`, `coherent`, and `persistent` hold a single action for up to 0.10, 0.30, and 0.60 seconds respectively. Persistence is action repeat over 2 ms control intervals, **not** autoregressive noise between policy decisions. A guard may terminate mid-hold; GAE receives the actual duration. Categorical phase, online hysteresis, and actor state-dependent covariance were not tested.
- BC records pre-step observations and executed policy-coordinate commands on the same Warp carrier. Only complete guard-passing lanes with the 0.50 s task window enter the archive; held-out lane IDs do not imply new poses. The fit uses tanh-mean MSE, training-only observation statistics, a fresh PPO optimizer and unchanged latent log standard deviations. BC rejects labels beyond the reachable bounded deterministic output. BC checkpoints pin the recorded sample archive and carry lineage and counters. The subsequent PPO data are counted separately. `clock` masks non-clock inputs during the BC fit only: it is explicitly a phase-based, open-loop imitation baseline, not feedback. PPO can update all inputs if subsequently resumed.
- Frozen telemetry reports command changes per decision in normalized physical motor coordinates (before joint spans and clamps), and mean absolute reference tracking error in radians. Neither is a direct measure of measured joint velocity. Coordination reduced command variability; it also reduced some action amplitudes, so it does not isolate correlation from scaling. Semi-Markov persistence changes samples per physical second, not actuator bandwidth. Historical records lack step-level commands, so missing old command-change statistics must not be filled in.

## Unloading comparison

B wide, right foot, coherent cadence, initial latent standard deviation 0.18. The original independent baseline was frozen with 32 lanes per seed; new arms use 24. All use seeds 3101-3103, repeated nominal geometry, each arm's own final-scale zero-mean random control, and no evaluation adaptation. Nominal lane counts should not be interpreted as independent environments.

| Method | PPO decisions | Physical failures / training endings | Frozen mean | Frozen Gaussian |
| --- | ---: | ---: | ---: | ---: |
| Independent scratch (historical) | 12,288 | 121/1,250 | 0/32 | 0/96 |
| Coordinated scratch | 12,288 | 24/1,221 | 0/24 | 0/72 |
| Independent BC only | 0 | No PPO | 24/24 | 0/72 |
| Independent BC then PPO | 12,288 | 548/1,456 | 0/24 | 0/72 |
| Coordinated BC only | 0 | No PPO | 24/24 | 5/72 |
| Coordinated BC then rollout/normalizer updates, default Adam step | 10,240 | 22/1,089 | 24/24 | 15/72 |
| Coordinated BC + smaller-step PPO, seed 42 | 10,240 | 17/1,110 | 24/24 | 33/72 |
| Coordinated BC + smaller-step PPO, seed 43 | 10,240 | 26/1,157 | 24/24 | 33/72 |

The two-channel Motor Witness on B wide previously passed 8/8 on Warp and ended near 229 N. The independent clone recorded 320 real decisions (315 fit and 5 held-out), no PPO. The held-out MSE was about 4.5e-9, which mainly shows reproduction of one fixed command. It did not survive sampled exploration. Independent fine-tuning retained the original 0.18 latent noise and accepted just 28/48 proposals; the successful deterministic behavior regressed, despite eligible proposals and longer sampling. Do not assume normalization drift, excess noise, and policy updates have been causally separated. Coordinated scratch delivered approximately 136.5 warm decisions/s, 20,444 warm rollout intervals/s, and 71.4 worker-inclusive decisions/s; the BC-initialized independent PPO arm ran at 144.9 warm and 92.3 worker-inclusive decisions/s. Coordinated frozen Gaussian command variation was ~0.076 per decision and average hinge tracking error ~0.0104 rad, with only 1/72 physical failures and zero successes. Initial and random outcomes are retained under the same arm-specific contract.

The default coordinated BC continuation yielded **235/1,089** sustained training completions and **15/72** frozen Gaussian completions, but **0/40** Adam proposals passed the unchanged KL guard. Observation statistics did update, and this result is not a gain attributable to PPO weight updates. It ran at 147.6 warm decisions/s, 21,846 warm active physics intervals/s, and 93.9 worker-inclusive decisions/s. Both coordinated BC evaluations had 0/72 random successes and two Gaussian physical failures.

Reducing the PPO learning rate from `2e-4` to `4e-5` accepted **40/40** proposals at the same KL limit. Seed 42 produced **325/1,110** sustained training completions and **33/72** Gaussian completions at seeds 3101-3103 (14, 8, and 11 successes), versus **0/72** matched random. Only 1/72 Gaussian episodes failed a physical guard; the other noncompletions were timeouts. Training used 320 executed demonstration decisions, of which 315 were used for fitting and five held out. The PPO budget was 10,240 new decisions, 1,508,936 active physics intervals, about 149 warm decisions/s, 21,934 warm intervals/s, and 75.8 worker-inclusive decisions/s, including admission and BC. This is true weight-updated PPO improvement over the same-source coordinated BC baseline, not a controlled isolation of weight updates from observation-statistics adaptation. No untouched-layout claim follows.

The frozen Gaussian success in seed 3101, world 3 sustained the criterion for 0.50 s with a 41.8 mm peak pelvis excursion, 35.1 mm peak COM displacement, 221.3 N terminal right-foot load, 5.02 mm/s peak reported slip, and 23.6 J absolute actuator work over 1.818 s. World 0 reached a 26% peak load reduction but only 0.29 s of sustained progress, then timed out. The example is not a held-out geometry, and the nominal controller did not lift either foot or discover a loaded edge technique.

Seed 43 independently fit the same-source demonstration and followed the same small-step recipe: **414/1,157** sustained training completions, 40/40 accepted PPO proposals, and 1,500,970 active physics intervals. Frozen counts by evaluation seed were 14, 10 and 9 successes, with **0/72** matched random completions and two Gaussian physical failures. This replicates across training seeds, not across poses, footholds, or body variants. Keep the setting bounded until a perturbation or multi-layout comparison passes.

| Small-step run | Checkpoint under `outputs/coordinated-v1` | Frozen eval directory under the same root |
| --- | --- | --- |
| Seed 42 | `20261130T082308Z-91d27c12983b/checkpoint-0000000010` | `evals/20261130T082529Z-521c31cb212e` |
| Seed 43 | `20261130T142305Z-797036b1cdec/checkpoint-0000000010` | `evals/20261130T142645Z-b131fcc01e3c` |

## Larger movement

`shift` requests 15 mm signed pelvis travel, `traverse` 50 mm, and `excursion` 100 mm. All require the same calm 0.50 s window and intact original supports. The larger tasks extend the waist-roll and elbow reference spans (1.30x and 1.70x respectively) only, still clipping to compiled ROM and keeping the 0.5 rad/s and 2 rad/s^2 reference envelopes. They have six seconds and no external root forces. Remaining motor commands can change at every policy decision. This is a widened source-relative workspace, not an incremental controller for continuous multi-contact climbing. The old span alone can sustain around 12 cm on the tested fixture; opening the full workspace safely after a contact change needs a new reference and observed support configuration. The joint basis used for unloading does not span the required large witness amplitudes inside its bounded cube, so large tasks currently use independent coordinates.

The [large-motion physical report](coordinated-transfer-evidence.md) documents guard-valid B/C excursions of 138-140 mm pelvis and 107-109 mm COM with real load transmission; both kept four supports. On the exact Warp large task, the full-observation teacher ran a 2.1 s joint-command ramp, then held, with no prescribed root/limb trajectory. Both B and C accepted the demonstrations, but full-observation BC from this single nominal trajectory failed closed-loop (0/24 deterministic and 0/72 Gaussian for each variant). Very small offline errors did not predict rollout behavior. The airborne C high-step trial traveled 67 mm and failed on the first destination touch; slowing the crossing did not fix it. Hand release, full destination support, and route-level climbing have not qualified. The next full-transfer experiment should isolate low-speed landing at a genuinely separated, guarded three-contact entry, then rejoin to approach; keep a reverse-curriculum reset explicitly distinct from continuous transfer evidence.

Clock-only B imitation **passed 24/24 mean**, with 122.6 mm signed lateral pelvis travel, 107.0 mm peak COM travel, 8.0/6.4 mm peak left/right shoe displacement, 23.0 degrees peak waist rotation, 31.3 J absolute work, and 4.02 mm/s peak foot slip in 3.24 s on average. It scored 0/72 Gaussian successes at original 0.18 noise, with 65/72 physical failures. The noisy episodes often reached large excursions but could not hold them. This is learned reproduction of the command ramp on the nominal source, not a feedback controller or RL success.

The matched C clock-only mean also passed **24/24**, reaching 124.9 mm lateral pelvis and 109.0 mm peak COM travel; Gaussian completed 0/72 with 67 physical failures. Neither result supports a B-versus-C learning-superiority claim. B and C both have physically validated large-motion starts on the nominal compact fixture and both need feedback demonstrations, wider successful perturbation coverage, and much more carefully calibrated stochastic exploration. The `traverse` configuration and 600 ms persistent schedule are provided as distinct development conditions; no matched PPO comparison was run for either.

## Reproduce

Use the existing GPU runner on a free local GPU; scratch roots below should not be shared with an active job. All directories and full JSON rows are under `outputs/coordinated-v1` for the recorded comparison; `campaign.sh` there records command sequencing. Use more than one training seed before a larger budget.

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-progressive-curriculum
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
track() { "$PY" -B scripts/train_track_a.py "$@"; }
R="$PWD/outputs/coordinated-replay-seed43"

# Teacher-free matched repeat. Substitute independent to reproduce the control.
track start --preset unified_stance_b_v1 --run-root "$R/scratch" --unified-layout wide \
  --stance-task unload --stance-schedule coherent --stance-exploration coordinated \
  --worlds 64 --horizon 16 --seed 43 --transitions 12288 --runtime-s 400

# Archive actual demonstrations and fit only BC. Omit --stance-exploration for the independent BC arm.
track start --preset unified_stance_b_v1 --run-root "$R/bc" --unified-layout wide \
  --stance-task unload --stance-schedule coherent --stance-exploration coordinated \
  --worlds 64 --horizon 16 --seed 43 --stance-bc-steps 280 --stance-bc-only --runtime-s 400
track status --run-root "$R/bc"
# Set CKPT to the absolute final checkpoint from the BC-only status, then freeze before PPO.
track eval --run-root "$R/bc-eval" --checkpoint "$CKPT" --worlds 24 --mode gaussian \
  --seeds 3101 3102 3103 --random-seed 3101 --random-seed 3102 --random-seed 3103 \
  --save-traces --runtime-s 300
track start --preset unified_stance_b_v1 --run-root "$R/bc-ppo" --resume "$CKPT" \
  --worlds 64 --horizon 16 --transitions 10240 --runtime-s 400

# Separate lower-step, BC-initialized PPO arm; it does not change the KL cap.
track start --preset unified_stance_b_v1 --run-root "$R/low-step" --unified-layout wide \
  --stance-task unload --stance-schedule coherent --stance-exploration coordinated \
  --worlds 64 --horizon 16 --seed 43 --stance-bc-steps 280 --stance-ppo-lr .00004 \
  --transitions 10240 --runtime-s 400

# Larger task. Change preset b to c for the matched directional model.
track eval --initial-policy --preset unified_stance_b_v1 --run-root "$R/large-witness" \
  --stance-task excursion --stance-schedule coherent --worlds 24 --mode positive --save-traces --runtime-s 300
track start --preset unified_stance_b_v1 --run-root "$R/large-bc" --stance-task excursion \
  --stance-schedule coherent --worlds 24 --seed 43 --stance-bc-steps 650 \
  --stance-bc-features clock --stance-bc-only --runtime-s 380
```

Use the [three-view recording setup](unified-mp4.md) with `render --unified --mp4 --speed 0.25 --run-root "$EXAMPLE" --output "$FRESH_MP4"`. The independent BC success and its PPO descendant's mean timeout are in `outputs/coordinated-v1/videos/`. B and C clock-only excursion videos are saved as `*-clock-bc-excursion-1x.mp4` and `*-clock-bc-excursion-quarter.mp4`, from `evals/20261130T081926Z-d4bad218df10/example-mean-success` and `evals/20261130T082135Z-f79426d8bb6e/example-mean-success` respectively. A failed full-observation B clone is `b-full-bc-excursion-timeout-quarter.mp4`. Motor Witness and flight/failure footage are linked from the physical report. Only scale to 50k or 100k after a frozen improvement replicates across seeds and perturbed conditions. Preserve the BC-only checkpoint and treat fine-tuning as a separate bounded experiment, not an automatic continuation of a validated climber.

The weight-updated PPO examples are `b-wide-coordinated-ppo-success-1x.mp4`, `b-wide-coordinated-ppo-success-quarter.mp4`, and `b-wide-coordinated-ppo-timeout-quarter.mp4` in the same video directory. Replay the corresponding `example-gaussian-success` and `example-gaussian-failure` directories inside seed 42's frozen evaluation.
