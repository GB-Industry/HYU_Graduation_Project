# C contact-aware transfer

Base `13a9c5c`. **Complete, uninterrupted, loaded-source to loaded-destination RF transfer passed on Warp** on the new backed fixture. It is a controller-assisted physical result, not learned climbing. The return attempt starts at the actual loaded endpoint but remains unqualified. Historical worktrees, release checkpoint ABI and campaign decisions are unchanged.

## Historical release and case 420

- Release-ready: 98,304 committed decisions, 48/48 proposals accepted, identical archived mean/Gaussian success counts before and after. Approximately 0.43% mean work improvement per development case did not meet the existing promotion gate. No new unchanged release-ready campaign was started.
- Loaded release: 32,768 committed decisions, 16/16 proposals accepted. Matched development mean stayed 12/24; Gaussian rose from 12/72 to 19/72, versus matched random 12/72. The gain was concentrated in case 421 (12/36 to 18/36); case 420 had one learned Gaussian pass. Promotion remained ineligible. Archive and state pin `00855ebb1bcb0624cf9a02e4f690dee0ecfa2cd6d44a64b4fa49a7c090125945` are checked by the replay and replication preflight.
- The [case-420 replay](c-release-case420-replay.md) reproduced case 420, world 22, seed 3101 at **1.196 s** with zero source force/manifold, 2.454 mm conservative gap and .20 s dwell. Failed matched controls retained both grips and LF support but violated the RF source tread slip gate. Representative mean failure: 2.115 N on `geom_rf_release_source` / `right_toe_shoe_geom`, 10.707 mm/s. The successful lane peaked at 9.835 mm/s. Removing rate or all hinge trims broke the pass; removing grip, depth, or RF-only trims individually did not. Neither rate nor hinges alone reproduced it. This does not identify an independently learned strategy.

## Physical Results

The historical 36.25 N retained-LF wall collision is still a regression case, not an excluded pair. The new fixture has a collidable wall with a **45 mm recessed face** and individually collidable backing blocks below the treads. The destination is relocated by `(20,-8,-15) mm` in the original tread frame. Body, friction, physical Toe-v1 geometry, directional grips and limits are preserved. Native experiments demonstrate this fixture and a separate 25 mm recess with an 8 mm outward LF retarget. Warp demonstrated the default fixture and a separately compiled **40 mm recess**. Neither geometry changes during a rollout.

| Warp condition | Outcome |
| --- | --- |
| Default train / development feedback, 24 lanes each | 24/24 in each bank; source load about 83-84 N; 6.210 s total task time, 123 mm RF excursion, 102.3 N terminal destination load, 1.000 s continuous destination dwell |
| Development default, measured margins | Minimum LF wall gap 18.8 mm, minimum crossing destination gap 13.8 mm, peak reported slip 9.13 mm/s, first-touch normal speed 8.41 mm/s, terminal registration error 0.55 mm and orientation error 0.44 degrees |
| 40 mm recess, development feedback | 2/2, about 102.3 N and 1.0 s dwell; minimum LF wall gap 13.8 mm |
| Matched hold | 0/2 departure, zero destination load, ~78-79 N still carried by source at timeout |
| Support-ankle ablation | 0/2, retained-support guard during destination approach at about 4.05 s, despite positive wall clearance |
| Swing/body/clearance action intervention | 2/2 train, 1/2 development. Development COM excursion rose from ~25.1 to 26.5-27.1 mm and changed the support margins; the unsuccessful lane hit the guard in loading. This is physical action authority, not a robust policy. |
| Same-owner RF return | 0/2. First endpoint passed the full 1.0 s dwell. Physics advanced from ~10.210 to 10.896 s at the handoff with no reset; a retained-support guard stopped the return at ~25.08 N on its source, before the ~20.45 N gate. Peak recorded slip 10.005 mm/s. |

The qualified first transfer used about 24 J of absolute hinge work, 25 mm peak COM displacement from the cold fixture, 0.072 rad peak pelvis quaternion excursion from the cold orientation, and 0.107 rad left ankle excursion from the admitted reference. Retained LF at completion carried about 410 N; larger terminal hand demand was about 211 N. Native and Warp use the same physical success meaning, not a claim of bitwise trajectory parity. In the initial Warp landing attempt, load was present but actual registration was 7.6 mm off. Offsetting the **motor aim** corrected it while retaining the original 3 mm measured acceptance region and 2 degree orientation limit. The ankle-off test removes both the bias and the measured clearance correction, including during preparation. It establishes the value of that control package here, not the isolated effect of the online correction or its ability to recover a shoe already against the wall.

## Carrier

`unified_c_connected_v1` uses a separate 196-observation and 40-action ABI. Measured state includes source and destination forces/gaps, fixed loaded comparator, stage progress and dwell, goal position/orientation, and retained shoe wall clearance calculated from the vertices in the anatomical shoe frame and the **world** wall plane. Commands include 27 bounded hinge residuals, grip intents, unload relief and rate, swing offsets in three axes, pelvis translation/rotation and LF clearance bias. Zero gives feedback; rate `-1` pauses the path, not physics. A damped task Jacobian prioritizes retained hand/foot point stability over requested pelvis displacement, and drops all virtual-root columns before issuing hinge commands. The active LF ankle term supplements bounded hinge impedance; hypothetical support reactions are not physics inputs. No new collision filtering, adhesion, torque range, or contact/slip relaxation.

One owner carries the actual physics fields, references/rates, grip state and physical time from unloading through clearance, lift, crossing, approach, real contact and load ramp. Source gating uses the fixed **~86.69 N** comparator, .10 s under 20%, actual absence of the source mesh manifold and positive clearance for .20 s. Destination success uses at least **82.404 N** functional load, registration, actual support, calm motion and **1.00 s** uninterrupted dwell (the original .50 s plus .50 s stabilization). Command time alone cannot satisfy either. The step reward accounts separately for new-best unloading, first verified separation, new-best functional loading, one completion, work/time and a guard penalty. It never pays repeated progress from merely losing and regaining the previous best. `bind_transfer` reuses the actual loaded endpoint for a role-swapped RF attempt, with explicit target, retained supports and capability; it does not support arbitrary limb/hold combinations or constitute a high-level planner.

`improved_release` isolates release on the backed fixture and passed both training and both development cases with matched nondeparting holds. `connected_mixed` implements a two-load starting distribution, not a diverse moving-limb or target distribution. Final cases are separate and evaluation-only. No larger mixed queue is authorized on the present single goal. Correctness checks include lane-selective reset while finished and active worlds share the batch and exact historical checkpoint rejection across ABIs.

## Learning and Scaling

One connected smoke, **1,024 PPO decisions** at 16 x 64, recorded 50,794 active intervals, 10 successful endings, four guard failures, and 14 resets. Two optimizer proposals passed, two were finite KL rejects (maximum .02303 versus .02 gate). Grouped exploration `.045` default, `.02` grips, `.08` strategy channels; no dimensions were disabled and no learner gates changed. Frozen development at eight worlds: 8/8 mean, 12/24 Gaussian, 13/24 matched random. A separate seed-43 initial control at the preset std and 24 worlds was 23/24 mean, 20/72 Gaussian, 22/72 random. **These are not a matched learning-gain comparison.** No substantial BC/PPO ran. Smoke state SHA-256 `acdb99704986612f436bd7273e1b84c7db0407e02a4e9ffd3717cc2005cc90c3`.

| GTX 1660 no-update, equal 8,192-decision batches | Decisions/s | Active intervals/s | Device-wide sampled peak | Resets across 3 timed calls | Compilation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 x 32 | 819 | 40,919 | 1,517 MiB | 9 | 28.7 s |
| 512 x 16 | 962 | 48,058 | 1,709 MiB | 17 | 31.7 s |
| 128 x 64 | 588 | 29,194 | 1,476 MiB | 328 | 28.8 s |

Synchronized warm no-update collection, normalized starting observations, .12 latent std; setup ~22 s excluded. The longer 6.4 s span crosses more full sequences and does not have the same reset workload. Start with 256 x 32 for archived batch comparability; the 128 x 64 arm can span a nominal transfer when evaluating temporal credit. Do not infer learning efficiency from rollout throughput.

## Operator Handoff

The [queue runbook](../c-connected-queue.md) provides static preflight, launch, stop, resume and summary commands. Replications independently start scratch seeds 43 and 44 at 32,768 each. The physically improved release route is pinned to 98,304 and connected learning to a separate 32,768 pilot. The 524,288 mixed route remains blocked pending new physical evidence and earlier matched improvement. No larger run is auto-scheduled. Real connected readiness completed after an NVRTC temporary-path fix and a sampled-baseline deadline retry; the two completed 24/24 feedback stages were not duplicated. The new queue stores independent budgets, matched development results, and verified checkpoints. Neither final-bank data nor the smoke can authorize promotion.

Artifacts are under `outputs/c-connected-verification/`, `outputs/c-connected-readiness/` and `outputs/c-release-case420/matched-v3/`. Normal-speed clips in `outputs/c-connected-verification/videos/` show full connected motion, the same-state return stop, ankle-off failure, alternate body command and case-420 replay. Decoded destination-loading and case-420 frames were inspected. These are actual saved states, not a re-simulation or a concatenated reset. No new hand transfer qualified or was attempted after the RF return stop. The next sequential blocker is retained LF loaded-point slip during the return unload.

```bash
# CKPT is a committed checkpoint from the connected carrier. Select a fresh run root.
"$PY" -B scripts/train_track_a.py eval --checkpoint "$CKPT" --stance-eval-bank development \
  --worlds 24 --mode gaussian --seeds 3101 3102 3103 --random-seed 3101 --random-seed 3102 \
  --random-seed 3103 --save-traces --runtime-s 310 --run-root outputs/connected-frozen-dev
# After development selection only: substitute --stance-eval-bank final and a distinct run root.
```

## Readiness Matrix

| Capability | Verified evidence | Limit |
| --- | --- | --- |
| Improved release | Paired train and development positive and hold probes; 98,304-decision route pinned and statically checked | No new PPO in this isolated family |
| First connected transfer | Real loaded source, separation, 123 mm motion and 1 s destination dwell without phase resets; Warp feedback on two separately compiled wall geometries | RF only, same hold pair; no learned or generalization claim |
| Connected training | Selective reset, one finite PPO rollout, checkpoint and frozen evaluation, real no-update queue readiness | No substantial campaign or matched learned improvement |
| Second transfer | Same-owner return handoff from a genuinely loaded endpoint | Both stopped on retained support before separation |
| Mixed goal or hand transfer | No new physical task qualification | Larger mixed queue stays blocked |

Verification: 85 targeted CPU tests passed, one skipped. Physical results and queue readiness used real Warp, not test substitutes.
