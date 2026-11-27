# Track A High-Throughput Rollout

**All measurements below are on the local GTX 1660 (6 GiB). No cloud instance was
rented and nothing was measured on an RTX 5090 in this work.** The first 5090
report (`track-a-first-5090.md`), the v1 archive
(`outputs/track-a-cloud-prep-v1/track-a-5090.tar.gz`, SHA-256 `3cba9d5c...e5f0b`,
re-verified unchanged), historical campaigns and frozen checkpoints are preserved.
Optimized results live under `outputs/track-a-throughput-v1/`; baselines are not
overwritten.

## Bottleneck found

The reference rollout serialized the support allocator over worlds
(`jax.lax.map`), ran multiple full-state selects and 5-6 Warp forwards per
substep, recomputed full phase telemetry, over-allocated Warp contact/constraint
pools, and looped over minibatches in Python. Component profile
(`component-profile-reference/` vs `component-profile-optimized/`):

| Worlds | Per-step rollout ms (ref -> opt) | Implied PPO trans/s | 2x allocator ms |
|---|---|---|---|
| 6 | 1737.40 -> 288.07 (6.03x) | 3.45 -> 20.83 | 909.81-1030.74 -> 27.98 |
| 12 | 3207.99 -> 320.29 (10.02x) | 3.74 -> 37.47 | 2155.13 -> 28.41 |

`jax.transfer_guard("disallow")` passed for `collect_rollout` and `ppo_minibatch`
(12 worlds).

## What changed

`src/boulder_v1/gpu_fast_rollout.py`: batched FP64 Dykstra allocator, deduplicated
reach requests, single-pass measurement, one Warp forward per substep, compact
Warp pools (`nworld >= 32`), fused PPO epoch updater. Selected with
`rollout_backend` (`optimized` default; `reference` kept). Physics timestep,
control rate, simulated duration, guards and `JAX_DEFAULT_MATMUL_PRECISION=highest`
are unchanged.

## Precision

`ORIENTATION_TOLERANCE = 8e-6`. Simulated 10-bit-mantissa TF32 rotation products
give max orthonormality error 4.41e-4 and fail 20/21 yaw poses; IEEE FP32 gives
1.19e-7. The GTX 1660 (sm_75) has no TF32, so the failure appears only on SM >= 8.0.
This is a simulation of TF32 rounding plus the earlier 5090 A/B result, not a
5090 measurement here. `highest` is retained.

## Scaling (GTX 1660, H=32, 3 updates, complete PPO)

| Worlds | Warm PPO trans/s | Job-inclusive trans/s | Peak VRAM (GB) |
|---|---|---|---|
| 1 | 3.89 | 0.40 | - |
| 6 | 20.67 | 2.51 | 1.57 |
| 12 | 36.79 | 4.34 | 1.63 |
| 24 | 65.09 | 8.53 | 1.66 |
| 48 | 112.97 | 15.79 | 1.58 |
| 64 | 150.22 | 21.24 | 1.61 |
| 128 | 226.23 | 41.02 | 1.65 |
| 256 | 315.58 | 73.18 | 2.02 |
| 512 | 377.80 | 110.88 | 2.42 |

Matched reference at 6 / 12 worlds: 2.316 / 2.693 warm trans/s, so 8.93x / 13.66x.
At 512 worlds: about 99.7 physics intervals per transition, 75.37 simulated s per
wall s, zero operational aborts. Larger batches change PPO batch size; this is
throughput, not learning efficiency. Physics-only at 512 worlds: MJX 357,915
intervals/s, MuJoCo Warp direct 235,629, optimized controller rollout 50,302.
Native MuJoCo CPU (equivalent trans/s = intervals/100): 1 worker 0.331, 2 workers
0.443, 4 workers 0.617. These are different workloads from physics-only numbers.

## Semantic regression

Component parity, 100- and 500-substep trajectories (zero, positive, staged20
actions): done/failure/abort/support/release/acquire flags match exactly; at 500
substeps qpos diff <= 6.62e-6, reward diff <= 1.08e-7. Full-horizon frozen eval,
reference vs optimized: NN32 release 6/18 succ, 14/18 valid, 9/18 released, both
(identical). staged20 on anchor: 3/24 vs 5/24 succ, 12/24 valid both; heldout:
2/24 vs 4/24 succ, 11/24 vs 12/24 valid. Long contact-rich trajectories are not
bitwise identical; outcome differences on Reach20 are within what this sample size
cannot separate and are reported, not dismissed. Eval wall time 2.7-2.9x lower.

## Real learning validation (`learning_validation_report.json`)

Optimized backend, staged20 start. 12 worlds x H64 x 8 updates (6,144
transitions): 32/32 proposals accepted, finite. +2 updates from a fresh process:
8/8. 64 worlds x H32 x 3 updates (6,144): 12/12, finite. Frozen evals (6 worlds x
3 Gaussian seeds, anchor and heldout) completed for both; counts are small and
no learning-quality difference is claimed. Hybrid grip: 4 updates 16/16, resume 8/8.
Reverse stage 0: 4 updates, 12/16 accepted, 4 rejected, `teacher_action_labels` 0.
BC samples 0 throughout.

## User-operated workflow

`scripts/train_track_a.py` (`presets|start|status|stop|eval|render`). Live test
(`user-workflow-test/`): tmux start, status showed 36.95 PPO trans/s and 99.83
intervals/transition, `stop` gave `interrupted_checkpointed`
(`checkpoint-0000000026`), resume of 2 updates, trace eval, three MP4s plus contact
sheet, TensorBoard tags `learner/ physical/ throughput/ eval/`. See
`deploy/track_a/README.md`.

## Package v2

`outputs/track-a-cloud-prep-v2/track-a-5090-v2.tar.gz`, SHA-256
`9a2f3cc5d3d504e88ac69923dc87c339c938f942dc8d0ce82c8a8a4f233b66ee`, commit
`d181522...`, clean tree, 161 files. Relocated verify passed, in-package run root
rejected, 6-world x H16 x 1-update GPU smoke succeeded (96 transitions, 4/4
accepted), package still verified afterward. 80 unit tests pass; macro2 baseline
audit passes.

## 5090 outlook (conditional, not measured)

The 5090's first-run throughput was limited by the same serialized path, so the
local 13.7x matched speedup suggests large gains there, but the factor on a 5090 is
unknown. Any cost per million transitions must come from a new bounded benchmark:
6-world smoke (expect ~99 intervals/transition), then scale worlds while VRAM
< 78% and warm throughput improves; report warm, job-inclusive and valid
throughput separately. Rental needs separate approval.
