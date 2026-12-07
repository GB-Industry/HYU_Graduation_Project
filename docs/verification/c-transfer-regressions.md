# C goal-control campaign regressions

Read-only campaign: `boulder_prototype-c-goal-control/outputs/c-goal-user/auto-20261207-103413`. These are controller-assisted **supported COM rise** and **already detached LH motion**, not learned contact transfers. The original checkpoints, logs and traces were not changed. No additional BC, PPO or normalization fitting ran.

## Archived results

Development bank, 24 worlds per profile; Gaussian totals combine seeds 3101/3102/3103. Random is seed 3101 with zero mean, using the associated checkpoint's latent std. The forward/guard, goal definition, and worker source in the archive matches the base checkout; the archived learner is the `168cb08` version (before the current learner edits).

| Fixture / policy | Mean or feedback | Gaussian | Random | Notes |
| --- | ---: | ---: | ---: | --- |
| Compact rise, zero feedback | 24/24 | - | 22/24 | Random std .18 |
| Compact rise, initial | 24/24 | 69/72 | 22/24 | Archive initial eval used .18, not training .12 |
| Compact rise, BC only | 24/24 | 72/72 | 24/24 | Random std .12 |
| Compact rise, scratch final | 11/24 | 35/72 | 24/24 | Final mean: case 42 11/11, case 43 0/13, all code 2 |
| Compact rise, BC+PPO final | 11/24 | 38/72 | 24/24 | Same mean case split and code 2 |
| Slab rise, scratch or BC+PPO final (baseline or grip_90) | 24/24 each | 72/72 each | 24/24 each | Slab feedback also 24/24; not evidence of a new skill |
| Detached LH, zero feedback / initial mean | 24/24 each | 0/72 initial | 0/24 | Initial random/Gaussian std .18 |
| Detached LH, scratch final | 0/24 | 0/72 | 0/24 | Mean: 23 code 2, 1 code 1; longest dwell averaged .1097 s |

Compact rise train goals are 6/12 mm signed COM elevation; development goals are 8/16 mm. The final scratch and BC+PPO training rollouts had 178 and 131 successes respectively, and no physical failures; the compact development far goal is a different threshold. The BC-only run used 5,755 controller decisions (256/256 passing), with no PPO. The fixed-task PPO runs each used 524,288 decisions: scratch rise accepted/rejected 207/305 proposals, BC+PPO 209/303, and hand 500/12. All logged rollout proposal groups report finite. Last **proposal**, not max or accepted KL: .04450/.04078/.01562 respectively. Mixed/adaptive achieved 24/24 mean and 71/72 vs 72/72 Gaussian on a shared development mixture; their separately sampled initial mixture is not a paired baseline.

The archived slab means are a target-achievement comparison, not equal-motion efficiency. Baseline feedback reaches 22.56 mm terminal COM elevation in 2.639 s using 18.15 J. Scratch mean reaches 16.45 mm in 2.377 s using 13.76 J; BC+PPO reaches 15.85 mm in 3.167 s using 14.45 J. All meet their paired case thresholds, but both policies do less physical rise on average. Grip-90 gives nearly the same pattern. The six training TensorBoard streams decode to last steps 524,288 / 0 / 524,288 / 524,288 / 1,048,576 / 1,048,576 respectively (rise scratch / BC-only / BC+PPO / hand / mixed / adaptive), consistent with the worktree campaign totals.

## Mechanism and limits

- [`c_goal_env.py`](../../src/boulder_v1/c_goal_env.py) gives action zero a moving controller, not an idle plant. The clock, hinge trims, pelvis/rotation, waypoint and load channels have different effects; in the detached-hand branch the waypoint, hinges and rate matter, but pelvis/rotation/load do not enter the target. Observation normalization is frozen during replay; PPO updates observation statistics at collection boundaries, before sampling and before its likelihood/KL calculations, not between behavior data and the proposal check.
- Rise pays up to .45 for reaching a **new best** normalized COM displacement but success requires 251 consecutive 2 ms clean, calm ticks at or above the actual goal (dwell reported as `(ticks-1)*dt`). A transient peak can collect progress without earning dwell. Detached LH additionally requires finished phase, <=10 mm position error and <=5 mm/s hand speed at all three solved epochs; retained supports must remain valid. A physical failure replaces that interval's reward with -.8. Terminal cause is outside contact (2), then ROM/reference (3), then retained support (1), distinct from timeout or nonphysical abort.
- [`gpu_learning.py`](../../src/boulder_v1/gpu_learning.py) checks the mean over the full rollout of the **sum** of active-coordinate Gaussian KL, against .02, per Adam proposal. Rejected proposals keep both parameters and optimizer state. This constrains local updates, not total policy drift or the longer development dwell. Hand failed despite accepting almost all PPO proposals. No optimizer or reward-factor intervention was performed, so neither the KL gate nor reward shaping is established as the cause of the learned behavior.

## Matched results

Updates 5 / 65 / 128 are 20,480 / 266,240 / 524,288 PPO decisions. Compact near case 42 passed all archived-policy mean and Gaussian replay lanes. Here are the far case 43 results (archive world 1). Peaks are measured from 100 ms trace samples; longest contiguous dwell is measured by the simulator at 2 ms.

| Policy | Mean elapsed / result | Peak COM rise | Longest dwell | Gaussian passes (3 seeds) |
| --- | ---: | ---: | ---: | ---: |
| Zero feedback | 2.934 s / pass | 17.654 mm | .500 s | - |
| Scratch 5 | 2.948 s / pass | 17.685 mm | .500 s | 3/3 |
| Scratch 65 | 5.414 s / code 2 | 16.195 mm | .480 s | 2/3 |
| Scratch 128 | 5.558 s / code 2 | 15.981 mm | .000 s | 0/3 |
| BC only | 2.916 s / pass | 17.837 mm | .500 s | 3/3 |
| BC+PPO 5 | 2.894 s / pass | 17.971 mm | .500 s | 3/3 |
| BC+PPO 65 | 3.318 s / pass | 18.101 mm | .500 s | 3/3 |
| BC+PPO 128 | 5.922 s / code 2 | 16.262 mm | .492 s | 0/3 |

Final compact policies still earned .44947/.45000 progress reward on case 43, with no clipped normalized features in these mean traces. Zeroing only the learned rate action (restoring the default clock, **not** freezing it) rescues both far means at 2.784/2.754 s; rate alone passes, pelvis alone fails, and removing hinges rescues scratch but not BC+PPO. These are closed-loop channel interventions: no single channel explains all regressions. Removing the learned mean while retaining its std and noise rescues both at 6/6; rerunning the learned means plus common .12 noise leaves both at 3/6. Pure random std .06/.12/.18 passes 6/6, 6/6, 5/6; the .18 failure is code 1 at .802 s, a commanded RH release (`-.54731` crosses `-.5`), not a slip or outside-contact event.

Detached LH mean: feedback, initial, scratch 5 and scratch 65 pass 3/3, while scratch 128 fails 0/3. Case 203 mean duration goes 2.826 s feedback, 2.830 s at update 5, 3.846 s at 65, and 5.838 s at 128, with longest dwell dropping from .500 to .190 s. Zeroing only learned waypoint or only hinges restores 3/3; zeroing rate restores case 203 but neither case-202 lane. Learned Gaussian (native or common .12), std-matched random, and pure random std .06/.12/.18 each fail all nine selected lanes. Lower random std changes the failure mix, not success. The exceptional archived case-202 mean world 18 had code 1 at 4.628 s; the matched replay of that world instead fails code 2 at 5.730 s. Do not assign the replay's pair to that archived exception.

### First failed Warp rows

All 25 compact and 66 hand code-2 replays had the same disallowed pair, `resting_wall_geom` / `right_toe_shoe_geom`. In the representative means below it first appears at endpoint/current, not applied. Both retained feet are still supported and retained grips valid at those solves. This is the **right shoe**, not the moving hand or a destination hold. Positions are world metres; separation is signed.

| Replay | Episode s / solve s | Point | Separation | Normal |
| --- | ---: | --- | ---: | ---: |
| Rise scratch 65, case 43 | 5.414 / 6.663882 | `(0.104607, 0.000002850, 0.298480)` and `(0.132607, 0.000000518, 0.298424)` | -5.703 / -1.032 um | 19.510 / 17.925 N |
| Rise scratch 128, case 43 | 5.558 / 6.807871 | `(0.130880, 0.000003781, 0.298212)` | -7.559 um | 29.931 N |
| Rise BC+PPO 128, case 43 | 5.922 / 7.171845 | `(0.103468, 0.000015449, 0.298948)` | -30.894 um | 31.533 N |
| Hand scratch 128, case 202 world 0 | 5.734 / 6.433898 | `(0.129656, -0.091712, 0.370937)` | -4.163 um | 31.639 N |
| Hand scratch 128, case 203 world 1 | 5.838 / 6.537891 | `(0.132116, -0.091710, 0.370948)` | -6.095 um | 31.972 N |

Code 1 is distinct: hand scratch 128, case 203/world 1, seed 3101, first failed at 5.390 s elapsed (endpoint solve 6.089923 s). `geom_right_foot` / `right_toe_shoe_geom`, point `(0.186039, -0.258772, 0.341327)` m, -0.379103 mm separation, 173.578 N; tread aligned but tangential slip **10.0437 mm/s**, so RF support fails while RH is still held. The JSON keeps the original row index, constraint addresses/forces, contact frame and epoch flags.

## Matched replay and playback

Run from this worktree, sequentially on the GPU. Use fresh `--name` values on rerun:

```bash
OLD=../boulder_prototype-c-goal-control/outputs/c-goal-user/auto-20261207-103413
PY=../boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for suite in archive rise hand; do
  "$PY" -B scripts/diagnose_c_transfer_regressions.py --campaign "$OLD" --suite "$suite" --name "repeat-$suite" || break
done
```

Local artifacts under `outputs/c-transfer-verification/`: `archived-campaign/archive.json` contains source hashes, original run paths, per-rollout diagnostics and archived evaluation summaries. `matched-rise-v3/` (148 lanes) and `matched-hand-v2/` (114 lanes) contain per-lane `report.json`, `initial.npz`, `normalizers.npz`, `actions.npz`, `frames.npz`, and the exact XML. The batches duplicate integration inputs (including warmstart), contact/anchor/fatigue state and motor references across variants, then bind the archived development case IDs. Each stochastic variant selects the archived world from the same `(24,40)` draws at seeds 3101/3102/3103. This is a subset replay, not a claim of bitwise continuation or additional independent outcomes. First guard records come from the existing `_inspect_step` hook on the actual applied, endpoint and current Warp solves, not a render or Native forward.

Six `archive-*-1x.mp4` clips (H.264, 1200x372, 25 fps) use recorded endpoints at normal speed with no re-simulation. Case 43: feedback 2.92 s, BC only 2.92 s, scratch 5.56 s, BC+PPO 5.92 s. Case 203: feedback 2.84 s, scratch 5.80 s. Video duration is quantized to the 25 fps display grid; the exact failure interval is reported by Warp, not by playback.
