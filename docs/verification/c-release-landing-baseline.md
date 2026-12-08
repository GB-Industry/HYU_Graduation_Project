# C release landing baseline

**Decision: neither `land_near` nor `land_approach` qualified for promotion from `100k` to `500k`.** Both completed the rounded budget: 12 rollouts x 256 worlds x 32 decisions = 98,304 committed decisions per family (100,000 requested, 1,696 rounded off, zero remaining). This is development-bank evidence for landing from admitted states on `asymmetric_high_step`, not a holdout result or evidence of source release, support shift, or end-to-end transfer.

## Verified records

Read-only source: `/home/yuchan/Desktop/project/boulder_prototype-c-transfer/outputs/transfer-user`. The training and evaluation runners record clean source commit `0e004eb4df69edf6990b65782644e33b25cceccf`. The final pins agree across `queue.jsonl`, each `100k/{budget,completed}.json`, the training commit ledger, and the frozen attempt. The training result and `latest.json` point to the same checkpoint; the frozen runner, result, and every frozen profile identify it by path and state hash. SHA-256 was recomputed from disk for both files in each listed training checkpoint, including the final pins below.

Final checkpoint paths are `<family>/100k/train/000001/cli/<training run>/checkpoint-0000000012`, relative to the source root.

| Family | Training run | `state.npz` SHA-256 | `manifest.json` SHA-256 |
| --- | --- | --- | --- |
| `land_near` | `20261207T091403Z-26cae9fac2e0` | `f393a5b9205622ef0c6955e967c3561924472b0b838ffe591a92ca5c150d4493` | `e7a049a1915693502dc118db574d2f58b52f6255e8f69608ac3c3fd9fa5ebbf6` |
| `land_approach` | `20261207T092139Z-e37349772b52` | `1d7fe84c338b5fff05af685f83fbfd18692223a1dc84d07830cc3ece68584aa5` | `89bf66b5815b370fe801ee21a810691f4fc9ca4c9a31aaa3a4fd0d33f7cc6228` |

Evaluation run IDs below are under `<family>/<stage>/000001/cli/evals/`. All six runs matched their stage and tier seals for `run.json`, `environment.json`, `result.json`, and `evaluation.json`. The result and evaluation profiles agree, and the per-case counts and means reconcile with the lane rows.

| Family | `feedback` (positive control) | `initial` (before) | `100k/frozen-dev` (after) |
| --- | --- | --- | --- |
| `land_near` | `20261207T091101Z-4fc4fd1b87e6` | `20261207T091257Z-5785724ac863` | `20261207T091737Z-bbf8f283508b` |
| `land_approach` | `20261207T091913Z-f57a16d293a2` | `20261207T092020Z-69135839097a` | `20261207T092502Z-31150470f4ad` |

Within each family the development contracts, case recipes, and ordered reset lanes matched (reset seed 42, 12 lanes per case, 24 per profile). The largest initial-to-frozen restored gap differences were 0.263 micrometers for `land_near` and 0.116 for `land_approach`, within the 5 micrometer tolerance. Both positive controls went 24/24. Before was the seeded, untrained policy with no checkpoint; after was the pinned scratch-PPO checkpoint. Both evaluations used deterministic mean plus Gaussian and random profiles at seeds 3101, 3102, and 3103, with zero training decisions, optimizer updates, or stats adaptation. Random matched the Gaussian latent standard deviation at each endpoint; the scale changed between endpoints.

## Per-case results

Values are before -> after means over the 12 deterministic lanes per case. Time is recorded simulated seconds to success, not wall time. Percent reductions in parentheses are the gate's time cost (`reward_time` magnitude) and absolute actuator work, respectively. The functional load threshold was 82.404 N.

| Family / case (nominal height) | Time (s) | Work (J) | Destination load: terminal / peak (N) | Retained left-foot load at terminal (N) | Terminal dwell (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `land_near` 302 (4.5 mm) | 2.366 -> 2.336 (1.27%) | 13.599 -> 13.292 (2.26%) | 86.00 -> 86.31 / 94.15 -> 93.62 | 431.49 -> 431.42 | 0.500 -> 0.500 |
| `land_near` 303 (5.5 mm) | 2.543 -> 2.515 (1.07%) | 14.048 -> 13.800 (1.77%) | 85.95 -> 86.32 / 94.11 -> 93.59 | 431.13 -> 431.02 | 0.500 -> 0.500 |
| `land_approach` 308 (9.5 mm) | 3.224 -> 3.208 (0.48%) | 15.892 -> 15.785 (0.67%) | 86.06 -> 86.41 / 94.19 -> 93.87 | 429.50 -> 429.34 | 0.500 -> 0.500 |
| `land_approach` 309 (10.5 mm) | 3.388 -> 3.370 (0.53%) | 16.367 -> 16.249 (0.72%) | 86.09 -> 86.45 / 94.21 -> 93.91 | 429.08 -> 428.93 | 0.500 -> 0.500 |

Every case stayed at 12/12 deterministic successes with zero guard failures and a 0.500 s longest task window. Peak root and center-of-mass displacement fell slightly on all four cases; peak loaded destination slip rose only on 303. The sampled columns pool three seeds (36 lanes per case and profile mode).

| Case | Peak root / COM displacement (mm) | Peak loaded destination slip (mm/s) | Gaussian success | Matched random success |
| --- | ---: | ---: | ---: | ---: |
| 302 | 12.66 -> 12.30 / 8.87 -> 8.62 | 2.532 -> 2.493 | 36/36 -> 36/36 | 36/36 -> 36/36 |
| 303 | 12.81 -> 12.52 / 9.13 -> 8.91 | 2.544 -> 2.614 | 35/36 -> 35/36 | 35/36 -> 35/36 |
| 308 | 13.37 -> 13.25 / 9.91 -> 9.83 | 2.671 -> 2.516 | 33/36 -> 33/36 | 33/36 -> 33/36 |
| 309 | 13.54 -> 13.42 / 10.12 -> 10.03 | 2.542 -> 2.513 | 32/36 -> 32/36 | 32/36 -> 32/36 |

## Promotion rationale

The ordinary gate requires strict gains over the initial mean and over both initial Gaussian and frozen matched random. Mean was 24/24 at both endpoints for both families. Frozen Gaussian tied both sampled comparators: 71/72 for `land_near` and 65/72 for `land_approach`. The ceiling gate allows those ties if no Gaussian case regresses, but also requires the **same** metric (time cost or work) to improve at least 5% on every case in the family, with at most 1% regression in the other metric. The success conditions held, but neither metric reached 5% on any case. The recomputed decision agrees with both queue records: `eligible: false`, `efficiency_at_ceiling: false` for each family.
