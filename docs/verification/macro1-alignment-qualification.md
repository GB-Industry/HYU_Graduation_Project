# Macro 1: Native Alignment Retest And Coupled Task Budget

The [subsequent contact-consistent control redesign](macro1-contact-consistent-control.md)
has full changing-root reference evidence but **no new native qualification**.
The physical campaign below remains the latest native result and is immutable.

## Verdict

**Macro 1 remains IN PROGRESS.** Exactly two fresh LF/RF 1 ms attempts were
executed at `ef10278c3ced11d3b01e7067a4ab483e7b27d9ff`, independently audited and
sealed. Both source holds pass. Both moves execute 75 native alignment intervals,
then reject command 76 before liftoff. Neither foot completes a transfer.

The earlier nominal-envelope correction clears the former command-2 rejection,
but this is not a successful one-second alignment, unload, landing or climb.
Both new slots are spent. There were no retries, controller refinements,
additional physical jobs, training, paid GPU use, push, merge or simulator migration.
Post-publication engineering adds negative regressions and a coupled-error diagnosis,
not a changed controller or a new small milestone.

## Approval And Freeze

The initial instruction referred to an unspent pair. Before execution, the sealed
ledger was checked and the already-spent 4002 native steps were disclosed. The
user explicitly selected **"Two Additional Dispatches"** when asked whether to
authorize one new LF and one new RF beyond that spent campaign, on a new shared
three-hour clock. The exact instruction, clarification question and selection are
preserved in the new approval. No historical attempt or charge was refunded.

Pending documentation was committed as `ef10278`; the tree was clean before freeze.
Campaign root: `outputs/functional-macro1-alignment-native-v1/`.

| Binding | SHA-256 |
| --- | --- |
| Manifest file | `b9fca2f52ae6dbf804888ddda7f815eff36337eb4eae5ecb8eec0dd571041199` |
| Approval file | `ff93afcec45886d937bb52b9ce97b6e8222c84131892e3ea9faf2a05fb1644bc` |
| Unchanged two-job config | `9fcec7995ce6bb17cedf960ef97ab7629a8e8a100e220984f4e477b6b26f10cf` |
| Executed 41-module controller map | `586412f02f76ef73a1535bc7249553323bd136c3633c7fbf6dbb0b0cada21de0` |

All 225 source/config/dependency inputs matched the previous 948-check regression.
Jobs, seed, scene, profile, task/goals, model XML/binary hashes, timestep, startup
and limits matched the earlier campaign. Fresh source-only baselines bound both
physical families before fresh full preflights. Only the previously disclosed
alignment reference contract differs from the earlier executed controller.

The allowance is exactly **2 attempts / 10800 s shared / 2 workers / 4 GiB whole-tree
RSS / 3000 s per episode / 1800 s per preflight / 900 s publication reserve**.
No refinement slots exist; the approval explicitly denies controller revisions.
Fresh preflights pass in **1495.169 s LF / 1483.925 s RF**, without relaxing caps.

The outer clock observation is **2026-10-28 01:05:09.143808410 UTC**; its deadline
is **04:05:09.143808410 UTC**, including preparation, independent audit, publication
and nonphysical follow-up. The runner's immutable approved-start clock begins at
**01:08:21.424785 UTC**, monotonic **4637485.265185956**. Its internal deadline is
192.281 s later than the outer deadline and does not extend authorization.
An observed GNU timeout encloses the runner and is calculated at launch to stop
by the earlier **03:50:09 UTC execution cutoff**, reserving the final 900 s.
`outer-budget-enforcement.json` records the observed parent/runner chain and command.

## Actual Physical Outcome

| Measure | LF | RF |
| --- | --- | --- |
| Evidence status | Complete native negative | Complete native negative |
| Source status / native intervals | SUCCESS / 2000 | Same |
| Source whole-hold peak hinge speed | 0.094990813 rad/s | Same |
| Source peak root linear / angular speed | 0.007977723 m/s / 0.048001898 rad/s | Same |
| Source speed-exceedance / nonfinite intervals | 0 / 0 | Same |
| Source sustained final readiness | Approximately 1.999 s | Same |
| Source minimum endpoint normal force per foot | Approximately 195.259 N | Same |
| Action status / phase | REFERENCE_TRACKING_INFEASIBLE / SOURCE_ALIGNMENT | Same |
| Action native intervals | 75 | 75 |
| Native steps / fatigue updates | 2075 / 2075 | 2075 / 2075 |
| Final native time | 2.075 s | Same |
| Release / touchdown / acquisition / completed move | None | None |

Whole-source safety covers all 2000 returned endpoints, not only the final scoring
window. The original 1 rad/s hinge, 0.10 m/s root-linear and 0.50 rad/s root-angular
limits remain. Action peaks are 0.009683590 rad/s hinges, 0.002945169 m/s root
linear and 0.003522417 rad/s root angular. Recorded ROM/motor-limit, external-force,
root-actuation, warning and clock violations are zero; all metric intervals are
available. Endpoint observations do not certify continuous-time extrema.

Both feet remain supporting and non-slipping through all 75 applied and endpoint
action intervals. Terminal moving-foot source contact has four contacts and
**354.642195 N** normal force. No UNLOAD or later phase executes. The approximately
5 mm target-distance field is not evidence of separation from the source.
Final transfer readiness is false and goals are not reached. Stable original
support and successful startup are not a completed transfer.

## Root Cause: Coupled Governor Lag

Both cases reject proposed command **76** at 2.075 s; command 75 remains accepted.
The limiting foot is LEFT_FOOT, including RF where it is the stance foot.

| Rejected Proposal Quantity | Value |
| --- | --- |
| Raw-root reference-to-controller-task position error | 0.253544483 mm |
| Derived position-tracking reserve | Approximately 0.250000000 mm |
| Excess | 3.544483 micrometres |
| Governor translation lag | 0.117733827 mm |
| Governor rotation lag / task rotation error | 0.156296583 mrad |
| Rotation-induced foot displacement | 0.139870641 mm |
| Task-foot distance from generation root | 0.903942337 m |
| Recorded generation-root IK position error | Approximately 2.32e-14 m |

The proposed root is inside the separate 2 mm / 10 mrad governor lag bounds and
the 1 mrad task rotation bound. Nevertheless, root translation and the rotational
lever arm produce a combined foot displacement above the 0.25 mm task budget.
For the same motor pose and rigid free-root change:

```text
translation = p_raw - p_generated
rotation_effect = (R_raw R_generated^T - I) (x_generated - p_generated)
foot_displacement = translation + rotation_effect
```

Using the persisted controller target as `x_generated`, the combined norm is
**0.253544482619 mm**, agreeing with the rejected residual within IK roundoff.
Each component alone is below 0.25 mm; their vector sum is not. The error is
reference FK at the raw root versus a timed controller task, **not measured foot
displacement or lost support**. The separate terminal measured-foot/entry-anchor
error is approximately 0.154788 mm.

The previous fix correctly composes nominal anchor error with bounded online task
error. This run exposes a different limit: independent root-governor limits do
not ensure a feasible coupled two-foot task error. Frozen-root synthetic success
removes the continuing root drift and cannot establish this feedback property.
The rejection is correct under the current contract; loosening the success flag,
substituting measured joints, resetting history or widening physical gates would
not resolve that architectural mismatch.

## Audit And Coverage

One independent read-only auditor checked frozen inputs/baselines, LF evidence,
then RF and final publication. It performed no application/engine imports,
compilation, queries, steps, tests, writes or process interference. It verified
34 checksummed JSON files, eight worker request/result envelopes, both exact
dispatch/evidence/model/artifact chains and the final report/ledger/audit/render/seal
links. No qualification or integrity discrepancy was found.

- Exactly two fresh attempts, one invocation, no generations, retries, unconfirmed
  attempts or additional native artifacts. All **4150 native calls return**, with
  exactly **4150 fatigue updates**.
- Source endpoint contact coverage is 2000/2000 per case; source applied-foot
  snapshots are unavailable, 0/2000. Action foot coverage is 75/75 at both epochs.
- Applied attached-hand-validity coverage is unavailable. Separately, hand-load
  and capacity statistics cover all 2075 intervals per case at both epochs. Final
  fatigue-adjusted capacity is approximately 849.925625 N per hand.
- Source interval guards admit 2000/2000 intervals per case, with minimum
  conditional clearance approximately 2.376542 mm. Action geometry is recorded as
  clear/conditionally clear. Continuous actual-speed bounds remain assumptions,
  not endpoint-proved physical clearance or intended-support certification.
- Each NPZ has 106 finite, increasing native-grid rows through 2.075 s. Full
  per-tick raw states, contacts and reference histories are not persisted; sparse
  trajectories cannot reconstruct every aggregated extremum or unexecuted phase.

The failure MP4 is H.264, 1280x720, 63 frames at 30 fps, 2.1 s, literal sample-and-hold.
Its last cursor is 2.066666667 s and displays saved state 2.060 s; the separate final
PNG shows the exact 2.075 s terminal state. Endpoint PNGs were independently visually
inspected. The t=0 caption still says "Settled source" prematurely; it is not
readiness evidence. This recording is not a qualified climbing demonstration.

## Resources And Preservation

Raw native-call wall is **0.130356363 s LF / 0.124397771 s RF / 0.254754134 s total**,
including source 0.245282182 s and action 0.009471952 s. Charged episode wall is
**290.947407 s LF / 290.443838 s RF / 581.391245 s total**. Raw physics is about
0.043818% of charged episode wall in these early-rejected cases. The remainder
includes planning, control, contact processing, audit, imports and serialization;
it is not exclusive PD-controller time or a successful-rollout throughput measure.

Peak sampled whole-process-tree RSS is **494809088 bytes**. Seal preparation at
**02:04:02.083557 UTC**, monotonic **4640825.923957462**, is 3340.659 s after runner
start and 3532.940 s after the earlier outer clock observation. Publication through
seal preparation takes **18.443 s**. These satisfy the unchanged limits and earlier
outer deadline. RSS enforcement is sampled, not proof against an unsampled peak.

| Final File | SHA-256 |
| --- | --- |
| `execution.json` | `52fe94c0c35737d6fa297dec654ee77b39738c10ef970c2ce2b5e71ad872a0bd` |
| `reports/0001.json` | `d5076534655eb117372eceb91e0b2e47caa0043ca4f726fa4e6691f9bc6fff0a` |
| `seals/0001.json` | `f0bf14987b3aa7ec1a0b39c3fcb5cabcb616310bcb0c1ea5f3fecae7d07b894e` |
| `audits/0001/worker-result.json` | `143ea30e68a1455de05e6b355cdb81d70602aee2389879521771262ef168db74` |

The new closed native tree is **54 files / 15704099 bytes**, aggregate SHA-256
`2bde7705139dc3d025ea0fe98ba16aa9da941f36ec8498179954fc87482e2678`.
The previous 53-file/15031699-byte tree remains
`7a59b7e0faeafa651f827d3fbd9e874c7588d16aed6e08d9d919d7ec2924a8d1`;
the older 122-file/42175219-byte tree remains
`9f13b8fd4bef52f4f2ce39b458ec6961bbcfd1b4001fef9971ca42257ddbb97b`.
Inventory entries are ordered by **relative path**, then concatenated as
`file_sha256 + "  " + relative_path + "\n"` before hashing.

## Nonphysical Follow-Up

`tests/test_alignment_native_rejection.py` reconstructs only the persisted sampler
inputs at accepted command 75 and reproduces both command-76 rejections atomically.
It does not restore native integration state, infer missing history or advance
physics. A second regression verifies the rigid-root translation/rotation identity
and the resulting coupled budget excess. No controller source or parameter changes.

The first 950-check selection, at
`outputs/alignment-native-rejection-regression-v1/report.json`, stopped after 666
executed checks because the runner inventory assertion still expected 44 modules
after adding the 45th. Both new boundary tests passed; there were no guard violations.
The failed report is preserved. The inventory test now explicitly requires the new
module and 45 shards; no tests, guards, limits or legacy exclusions were removed.
The fresh frozen rerun at `outputs/alignment-native-rejection-regression-v2/`
passes **950/950 selected checks across 45 guarded shards**, with zero failures,
errors, skips or guard violations, in **1283.167 s**. Peak sampled worker-tree RSS
is **1722814464 bytes** and the longest shard **211.414 s**, within the unchanged
2 GiB / 300 s per shard / 1800 s total limits. This is not a green unrestricted
repository/native suite; the historical failure and named legacy core-37 exclusion
remain disclosed.

All **226** current source/config/dependency inputs match the rerun's before/after
maps. The added file is the negative-regression module; the only changed existing
inputs are its runner registration and the runner inventory test. All 41 controller
sources remain byte-identical to the executed producer, hash
`586412f02f76ef73a1535bc7249553323bd136c3633c7fbf6dbb0b0cada21de0`.
Current full source-map SHA-256:
`0b5c3a02e565fce2792b8531c2aae1421a7118a3e8010de6ab5e86649d792c6f`.
Passing raw regression-report SHA-256:
`49288b189d0ccbdd6163997302a959a9f25a258a3d6f715cec0e42a1adddd460`.
Preserved failed raw report SHA-256:
`b00383fb5fdb55a1f2fbcac7a3f89c74f12a81055c871f92f4516804808e9a13`.
All three native-tree inventories were independently checked again after regression.
No additional native step or physical success is implied by either static test run.

## Path To Continuous Climbing

1. Engineer a task-conditioned governor/reference contract that treats translation
   and rotational lever arms jointly for both feet and the remaining online reserve.
   Its root choice must also remain feasible under the unchanged motor, stopping-ROM,
   rate and acceleration gates. Smaller independent root bounds alone are not a
   proof, and the necessary feasible intersection has not been demonstrated.
2. Extend nonphysical feedback checks to recorded or explicitly bounded changing
   roots, preserving accepted motor/governor history and fixed phase clocks. Do not
   promote frozen-root full-curve success to physical feedback readiness.
3. Only with fresh explicit authorization, qualify real full alignment, unloading,
   liftoff, native source non-recontact, flight, touchdown, the original two-second
   loading blend and sustained final support/readiness. The current two slots
   cannot be reused or replenished by unused wall or negative outcomes.
4. Then implement/admit the connected continuation preflight and qualify continuous
   C/D hand/foot chains before conditional longer climbs and a recorded demonstration.
   None of these future physical jobs is currently authorized or admitted.

The same Macro 1 stays open. Native MuJoCo remains the oracle; neither a backend
migration nor additional learning explains or fixes this reference-contract failure.
