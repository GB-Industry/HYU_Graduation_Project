# Loaded RF release: archived case 420 replay

## What is matched

Frozen development evaluation `20261208T041323Z-e9fa4dc5e5d8`, from `../boulder_prototype-c-release/outputs/c-release-user/loaded/release_loaded/100k/frozen-dev/`. The single archived case 420 success was **world 22, Gaussian seed 3101**, using checkpoint `checkpoint-0000000004` (state SHA-256 `00855ebb1bcb0624cf9a02e4f690dee0ecfa2cd6d44a64b4fa49a7c090125945`). Case 420 was 1/36 over the three archived learned Gaussian seeds, versus 0/12 learned mean, 0/36 checkpoint-scale random and 0/12 positive feedback. The successful episode began with 82.331 N source load and ended at 1.196 s with zero source normal force, no source manifold, 2.455 mm conservative source clearance and 0.20 s dwell. It did not touch or load the destination.

The reconstruction uses the same live admission recipe, seed 42, lane order, original `(24,31)` JAX draws and frozen checkpoint normalizer. All interventions start from the same admitted batch and replace actions only in world 22; no phase reset or contact state edit. The archive did not save an integration snapshot/action tape for the successful world. Matching world, policy, RNG and success tick does **not** imply bitwise continuation; check archive and unprobed comparisons in `report.json`. The archive files were read only.

## Frozen controls and contact rows

Both unprobed and instrumented runs matched all seven archived outcomes on world 22. The positive matched the archive's 598 intervals, but failed timings differed by up to 28 ms in the instrumented replay. Readmitted RF load was 82.337 N rather than 82.331 N. Use the original evaluation for historical timings and this run for solved-row attribution.

| Profile | Archived elapsed (s) | Instrumented elapsed (s) | Result | Peak slip (mm/s) |
| --- | ---: | ---: | --- | ---: |
| Gaussian 3101 | 1.196 | 1.196 | Release | 9.835 |
| Mean | 0.778 | 0.772 | Code 2 | 10.707 |
| Gaussian 3102 | 0.772 | 0.778 | Code 2 | 11.218 |
| Gaussian 3103 | 0.792 | 0.786 | Code 2 | 10.529 |
| Matched random 3101 | 0.868 | 0.840 | Code 2 | 10.020 |
| Matched random 3102 | 0.764 | 0.780 | Code 2 | 11.912 |
| Matched random 3103 | 0.780 | 0.776 | Code 2 | 10.156 |
| Zero feedback | Not paired | 0.760 | Code 2 | 10.683 |

All seven failed controls tripped the **RF source-tread slip veto**, at endpoint and current, not applied. They still had both retained grips and LF support. At mean failure (tick 386, solver time 5.012002 s), `geom_rf_release_source` / `right_toe_shoe_geom` row 14 was at `(0.256459, -0.161841, 0.403835)` m, with -0.786 micrometers signed separation, 2.115 N normal, and 10.707 mm/s slip. The row passed alignment, friction and touch predicates; constraint addresses `[26,27,28,29]` carried `[0,2.041453,0.073603,0]` N. This was not wall contact, grip loss, or a destination strike. The other failed controls' veto rows carried 2.022 to 2.179 N.

Gaussian 3101 also developed intermittent, lightly loaded source rows; at tick 445 the endpoint row carried 1.752 N and slipped at 9.835 mm/s, only 0.165 mm/s under the limit. Tick 498 (0.996 s) was the first clean all-epoch clear dwell tick; the minimum gap then was 0.204 mm, with no source manifold and zero source force. At tick 598, all three solves remained clear (minimum gap 2.454 mm), with the full 0.20 s dwell. A momentary zero load or missing row before tick 498 did not count as release.

## Action ablations

All results below use world 22 and the 3101 draw. All failures are code 2. A dash means not run.

| Group | Group zeroed | Only this group's actions | Only this group's noise, all means retained |
| --- | ---: | ---: | ---: |
| All hinge trims | Fail, 0.834 s | Fail, 0.768 s | Fail, 0.776 s |
| Grip intents | Pass, 1.198 s | Fail, 0.758 s | Fail, 0.782 s |
| Unload depth | Pass, 1.194 s | Fail, 0.770 s | Fail, 0.782 s |
| Release rate | Fail, 0.764 s | Fail, 0.836 s | Fail, 0.860 s |
| Depth and rate | Fail, 0.770 s | Fail, 0.846 s | Fail, 0.852 s |
| RF hinge trims | Pass, 1.194 s | - | - |

The full 3101 sample passed with rate and hinge channels intact. Removing rate or all hinges broke that sample, but keeping only either group (or only its noise on top of the mean) did not reproduce the pass. Zeroing the RF-only trims, the grip intents, or depth individually preserved it; this suggests testing coordination with non-RF hinge trims, not assigning the effect to one joint or to exploration alone. Those three removals were not tested jointly, and these are single-lane interventions near a hard physical boundary, not independent successes or a reliability estimate.

## Next checks

1. Use this lane as a release regression witness, not a fixed seed selected for deployment or a reason to train more. Start with a controller-only test of rate modulation around the unload-to-lift boundary, paired with retained-body hinge trims. Record the RF shoe material-point slip and last loaded row before departure. Seek a repeatable margin below 10 mm/s on both loaded development cases and on small state/geometry perturbations, without relaxing the guard or counting a load-free, touching shoe as clear.
2. Only after a reproducible guarded departure, continue a swing on the same live owner and test retained LF wall clearance and actual destination admission. This run ended after release with zero destination load; neither the replay nor the ablations certify a connected transfer or a Native result.

## Reproduce

Run [the standalone script](../../scripts/replay_c_release_420.py) from `boulder_prototype-c-connected`, without a concurrent GPU run. Use a fresh name. If the checkout's carrier has moved on, use the unchanged `c-release` historical source tree on `PYTHONPATH`; the script checks the loaded source against `source.zip` and the live model/contracts against the archived evaluation.

```bash
PY=../boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 600s "$PY" -B scripts/replay_c_release_420.py --name repeat-420
```

The replay is bounded to the 62-decision release-only horizon per profile, with zero training decisions, optimizer updates, or normalization adaptation. The `zero-*` interventions replace the indicated post-tanh channels with zero (zero rate restores the default clock, not a hold). The `only-*` variants zero everything else. `noise-only-*` retains the frozen actor mean in all coordinates and the Gaussian perturbation only in the selected group. All ablations are closed-loop, not edits to a prerecorded trajectory.

## Artifacts

Under `outputs/c-release-case420/matched-v3/` (24 instrumented profiles, 1,372 saved intervals, 36,478 solved rows):

- `report.json`: provenance and hashes, archived versus unprobed versus instrumented outcomes, action masks, terminal metrics, and raw terminal solves.
- `initial.npz` and `model.xml`: readmitted batch, integration inputs including warmstart, contact-owner state, task state, motor references, raw observations, frozen normalization arrays, and exact model.
- `<profile>.npz`: world 22 decision-boundary states, task metrics, and proposed/applied actions. Row `k` of an action array advances frame `k` to frame `k+1`.
- `solved-rows.jsonl.gz`: world 22 at the first interval, every 20 ms, and qualification/guard/phase boundary events. Each record includes the original applied, endpoint and current solve and its assembled rows (including zero-load manifolds). `report.json` defines the `release` array columns. Contact points, frames, original row/constraint addresses and forces are from the live solve; foot slip uses the same velocity epoch as the guard. Applied solve time is the start of the interval, not its endpoint. Discarded solves after world 22 is done are omitted.
