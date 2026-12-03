# C Toe-v1 mixed detached-foot training carrier

`unified_c_diverse_foot_v1` is an opt-in **detached right-foot motion** task. It runs one `directional-v1` C model with Toe-v1 on both feet and one calibrated `asymmetric_high_step` topology. It varies actual integration state, initial motor reference/rate, free-space goal vector and reference duration per episode. It does not vary wall geometry, morphology, moving limb or support assignment. It starts with the RF already detached and ends in free space. Nothing here qualifies takeoff, landing, load transfer or continuous climbing.

## Evidence and limits

| Stage | Result |
| --- | --- |
| E0: historical control | [Nominal archive audit](c-nominal-archive.md). Old nominal weights and learner remain unchanged and are incompatible with the new policy ABI. |
| E1: physical admission | 36/36 final candidates admitted on Warp (1 nominal, 15 train, 10 development, 10 final). An earlier design that moved the foot after a long settle rejected every moved start due to unexpected loaded contact. The final design retargets during the original 1.8 s preparation instead of accumulating extra time against the supports. No contact or slip guard changes. |
| E2: mixed execution | Real 8-lane Warp test exercised different restored qpos, RF sole centers, chords and durations. Alternating positive/zero actions produced 4 successful moves and 4 non-successes at the mixed endpoint. A selective reset switched finished lanes from level 4 to level 1, preserved all active-lane integration inputs, anchors, grip state, episode data and RNG keys, and advanced only reset-lane RNG keys. |
| E3: GPU scaling | Synchronized no-update collection at 64-1,024 worlds. A separate longer scan exercised real failure autoresets. See table below. |
| E4: learner plumbing | One 64 x 16 scratch PPO rollout: 1,024 training decisions, 51,200 active intervals, four of four finite proposals accepted, final proposal KL .00958. No episodes completed in the 1.6 s rollout. Separate 8-lane BC-only probe: 8/8 successful feedback episodes, 226 demonstration decisions, 199 fit and 27 lane-held-out samples, one accepted BC proposal and zero PPO decisions. Not a trained skill or BC generalization result. |
| E5: frozen evaluation and playback | Fresh process restored the PPO smoke checkpoint at 16 worlds rather than 64. Level-4 development feedback: 16/16 successes, eight on each of cases 24 and 25. Final level-4 checkpoint mean, Gaussian and matched random: 0/16 each (cases 34 and 35, all failed code 2 around 4.26 s). No statistics adaptation or optimizer updates. Eight verified H.264 clips from saved poses, anchors and recorded goal markers. |
| E6: continuous transfer | [Easy slab](c-easy-transfer.md) has a valid four-contact Native entry and a scratch clear path, but live unload exceeded retained-foot slip before RF lift. Native stock hand motion is not evidence for Toe-v1 Warp hands. Toe-v1 landing, dominant edge push, pivot, multi-transfer continuity and heterogeneous layouts remain unqualified. |

## Admission and goal conditioning

Each bank/level contains a small finite catalog of exact tuples. The five bands are approximately 59-64, 75-80, 92-97, 108-113 and 124-129 mm, with progressively shorter reference times (2.60 to 1.80 s before variant offsets of at most .16 s). Variants change the direction and height of the chord, not just a scalar difficulty tag. Nonzero start commands span about 2-10 mm of the same calibrated hover neighborhood. The catalog includes an unchanged nominal 140 mm / 1.8 s comparator goal. This is local interpolation on one support configuration, not independent fixtures or broad generalization.

Admission first acquires and holds the two real hand grips and retained left foot with bounded motor controls, retargets the RF during preparation, and checks a final .2 s settled window. A second, guarded closed-loop witness must finish the candidate goal; the recipe stores no playback actions. Each runtime reset gathers physics integration inputs, independent per-world anchors and contact/fatigue state, references and goal arrays on device, then performs a combined forward solve with the same physical guards. Native was not used as a substitute for the Warp admission. `environment.json` records each candidate's actual start qpos, sole center and LF load, goal chord/time, witness metrics and reject reason where applicable, as well as sampled lane case IDs. A missing/too-thin bank fails closed. Development/final cases are never selected by the training/BC reset distribution; admission metadata is visible, so this is not a secret blind test.

The 181-element observation includes goal error and chord in the tread frame and prescribed motion duration. The 30 action coordinates retain 27 bounded hinge trims (right knee also controls path rate), two grip intents and the allocator coordinate. Success requires completing the path and staying within 10 mm of the goal with rotation error at most 3 degrees, speed at most 5 mm/s, calm body and valid supports for .5 continuous seconds. Both hold clearances, three measurement epochs, directional grips, independent anchors, fatigue, loaded-point slip at **10 mm/s**, and the unactuated root remain in force. Success can be dominated by a controller running the correct path clock; this is not a learned planner benchmark.

| Reward term | Rule | Development feedback, by case |
| --- | --- | ---: |
| Progress | `+.4 * new_best_error_reduction / distance` | +.378 to +.379 |
| Dwell | `+.2/s` for a new longest contiguous dwell, not recrossings | +.100 |
| Completion | `+1` once | +1.000 |
| Work | `-.0007/J` absolute motor work | -.008 to -.009 |
| Time | `-.015/s` | -.042 to -.043 |
| Guard | `-.75` replaces other terms on the failure interval | 0 (final mean: -.75) |

Feedback traveled 122/125 mm with terminal error 7.43/7.05 mm and peak retained slip 9.12/9.13 mm/s on development cases 24/25. Mean policy return on the final bank was -.822 and peak movement was about 1 mm. Guard `1` = retained support/slip, `2` = unexpected loaded contact, `3` = joint or motor-reference violation, `5` = source clearance, `6` = destination/free-leg contact. Timeout is separate from a physical guard; solver/nonfinite aborts are not treated as training successes. The phase breakdown and per-case episode outcomes prevent high returns on a narrow repeated fixture from being mistaken for robust movement.

## Scaling and profile choice

GTX 1660 6 GiB, JAX 0.8.2, MuJoCo/MJX 3.14.0, Warp 1.17.0, highest matmul precision, no preallocation. Both columns use Toe-v1 and scratch exploration with std .12. Three synchronized timed calls after compile and warmup; the 16-decision scans replayed the same initial state/key per repeat and had no episode resets. Estimated GPU usage is device-wide, desktop included, and a timed sample maximum, not peak allocation or process VRAM.

| Worlds x horizon | Nominal decisions/s | Diverse decisions/s | Diverse active intervals/s | Diverse sampled max VRAM | Diverse mean GPU util |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 x 16 | 337 | 357 | 17,863 | 1,860 MiB | 93% |
| 128 x 16 | 528 | 533 | 26,635 | 1,930 MiB | 94% |
| 256 x 16 | 726 | 751 | 37,536 | 1,949 MiB | 96% |
| 512 x 16 | 883 | 919 | 45,966 | 1,998 MiB | 96% |
| 1,024 x 16 | 1,004 | 1,027 | 51,358 | 2,371 MiB | 98% |

Diverse cached setup took 29-30 s and collection compile 30-34 s, separate from timing. The single PPO smoke was cold (244 s worker attempt, only one rollout), so it gives no warm PPO rate. At the same 4,096-decision batch, 128 x 32 collected at 546/s vs 751/s for 256 x 16. Resident action replay at 128 x 32 achieved 551/s with the same recorded activity counts. At 64 x 48, collection was 353/s, replay 349/s; 64 guard failures and resets per measured call, no operational aborts, and per-lane interval counts differed slightly. Replay removes actor/critic, RNG and PPO buffers, but these measurements are **not** an additive inference/physics cost breakdown or trajectory equality check. Reports include sample durations, one-core CPU time and process max RSS (about 1.9 GiB in these diverse runs).

Use 64 x 16 for cheap workflow checks; 256 x 16 is a measured first throughput candidate for a **fresh** job, not a demonstrated learning-rate improvement. 512 and 1,024 give diminishing collection gains, change the PPO batch/gradient schedule, and should not be chosen solely on the table. Use a longer horizon only if comparing actual completed episodes justifies it. Check headroom and run one GPU job at a time.

After setting `PY` as below, reproduce the no-update benchmark under a fresh output root. Include 1,024 only after checking memory headroom from smaller runs. `--plan` previews cases without starting GPU work.

```bash
nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv
BENCH="$PWD/outputs/c-diverse-benchmark-user"
mkdir -p "$BENCH"
WARP_CACHE_PATH="$BENCH/warp-cache" JAX_COMPILATION_CACHE_DIR="$BENCH/jax-cache" \
  "$PY" -B scripts/benchmark_c_diverse.py --gpu "$GPU_UUID" --worlds 64 128 256 512 \
  --horizon 16 --repeats 3 --timeout-s 600 --no-feedback --output "$BENCH/summary.json"
```

## User-operated workflow

From the climbing worktree, not the historical training worktree:

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
track() { "$PY" -B scripts/train_track_a.py "$@"; }
P=unified_c_diverse_foot_v1
R=outputs/c-diverse-user

# Guarded feedback comparison; no optimizer. Change difficulty 0-4 to sweep bands.
track eval --preset "$P" --initial-policy --worlds 16 --mode positive --save-traces \
  --stance-eval-bank development --stance-difficulty 4 --runtime-s 400 --run-root "$R/dev-feedback"

# User-operated BC only, fixed band; keeps PPO decisions at zero.
track start --preset "$P" --worlds 64 --horizon 16 --seed 42 \
  --stance-bc-steps 24 --stance-bc-only --runtime-s 900 --run-root "$R/bc"
track status --run-root "$R/bc"

# BC is the checkpoint-0000000000 directory identified by status.
track eval --checkpoint "$BC" --worlds 24 --stance-eval-bank development \
  --mode gaussian --seeds 3101 3102 3103 --random-seed 3101 --save-traces --run-root "$R/dev-bc"

# Only if frozen development results justify a learning pilot. Scratch control omits --resume.
track start --preset "$P" --resume "$BC" --transitions 10240 --checkpoint-every 5 \
  --runtime-s 900 --run-root "$R/fixed" --tmux --session-name c-diverse-fixed
track status --run-root "$R/fixed"
"$HOME/.venvs/tensorboard/bin/tensorboard" --logdir "$R"
track stop --run-root "$R/fixed" --timeout-s 120

# Adaptive option starts fresh at band 0. Do not change a resumed job's distribution.
track start --preset "$P" --worlds 256 --horizon 16 --seed 42 --stance-distribution progressive \
  --stance-difficulty 4 --transitions 16384 --runtime-s 900 \
  --run-root "$R/progressive" --tmux --session-name c-diverse-progressive

# Freeze selection on development before using final. CKPT is the selected checkpoint directory.
track eval --checkpoint "$CKPT" --stance-distribution fixed --stance-eval-bank final \
  --stance-difficulty 4 --worlds 24 --mode gaussian --seeds 3101 3102 3103 \
  --random-seed 3101 --save-traces --run-root "$R/final"

# Conditional continuation template only; set BUDGET to 100000, 500000, 1000000 or 5000000
# and LIMIT_S to an explicit local wall limit. Budgets round down to full rollouts.
track start --preset "$P" --resume "$CKPT" --transitions "$BUDGET" --checkpoint-every 10 \
  --runtime-s "$LIMIT_S" --run-root "$R/continue-$BUDGET" --tmux --session-name c-diverse-continue
```

Fixed means uniform over the chosen level's admitted cases. Progressive promotes at rollout boundaries after two qualifying rollouts, with at least four completed episodes started at the active level, at least 80% guard-clean success, and at least two distinct cases above level 0. A sufficiently sampled miss clears the streak; an undersampled rollout does not change it. Live Warp reset with a dynamic level and worker promotion/resume logic were tested separately; no multi-level production PPO run was made. The checkpoint persists learner/normalizer/optimizer/RNG and curriculum level/streak. Resume requires the same condition, seed, worlds and horizon; it starts fresh admitted physics and fresh episode RNG streams, not a bitwise simulator continuation. Use a fresh run to change batch dimensions, or a frozen eval to change worlds/bank. No live paused-worker SIGUSR1 test was run on this carrier. Stop requests are handled at safe worker boundaries, not mid-compile or mid-step.

Keep substantial BC/PPO user-operated. Do not run the large templates based on this smoke alone. Compare positive, zero, random, frozen BC, scratch and post-PPO on every development band before choosing a checkpoint, then run the final bank once. Require meaningful per-case improvements in success, duration, guard failures and work, not just return. The one-rollout scratch policy has not closed the gap to feedback.

## Artifacts

Artifacts are local under `outputs/c-diverse-verification/`: `scaling-admitted-16.json`, `profile-128x32.json`, `profile-64x48.json`, `smoke/20261203T085909Z-6470da00ab64`, `bc-plumbing/20261203T093052Z-8083bab31bb5`, `dev-feedback/evals/20261203T090338Z-650c2c76760b`, `final-frozen/evals/20261203T090544Z-90f9f2489b3b` and `videos/`. Smoke checkpoint `checkpoint-0000000001` state SHA-256 is `bf6fb142b654e60daf8fbf12c810e382a5cf6411fabf83f4cdc8c99a91d9a8bc`. Earlier `scaling-16.json` and `diverse-8-first.json` are prequalification diagnostics, not presented as mixed-state results.

Video files cover `positive-success-case-24`, `positive-success-case-25`, `mean-failure-case-34` and `gaussian-3101-failure-case-35` at 1x and .25x. They use saved endpoints, not a second simulation; the yellow marker is the detached goal, not a hold. These are 1200 x 390 at 25 fps; see the [render environment](unified-mp4.md) for Pillow. Regenerate from a saved `example-*` directory with:

```bash
CUDA_VISIBLE_DEVICES= LP_NUM_THREADS=2 "$PY" -B scripts/render_unified_learning.py \
  --source "$EXAMPLE" --mp4 --fps 25 --speed .25 --focus-geom right_toe_shoe_geom \
  --output "$R/example-quarter.mp4"
```

Verification: 47 targeted CPU tests passed, 2 skipped in CPU mode; the new real-Warp mixed/admission/reset test passed on GPU. Total new PPO decisions: **1,024**, all from the single smoke. Feedback, admission, benchmarks, BC samples and frozen evaluation were counted separately.
