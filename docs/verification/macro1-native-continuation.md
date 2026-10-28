# Macro 1: Native Continuation Results And Feedback Budget

The [subsequent explicitly authorized retest](macro1-alignment-qualification.md)
at `ef10278` is the latest native result: both moves reach 75 alignment intervals,
then reject coupled task-position error before liftoff. The campaign below and
its sealed negative evidence remain historical and unchanged.

## Verdict

**Macro 1 remains IN PROGRESS.** Both approved LF/RF 1 ms native dispatches were
executed exactly once at producer `c4fbbd616e56e5e4556b4b05adfb08183268d61b`.
They are complete control-side negatives, not incomplete runs or successful feet.
Both native source holds pass; both moves stop during SOURCE_ALIGNMENT after one
action interval. Neither foot releases, lands, acquires its target or completes LOAD.

The two-dispatch allowance is exhausted. No retry, refinement, extra native episode,
training, paid GPU use, push, merge or simulator migration occurred. Subsequent
engineering uses only guarded static queries and tests. It does not alter or
retroactively qualify either negative result. This is the same Macro 1 milestone.

## Authorization And Provenance

Campaign root: `outputs/functional-macro1-continuation-native-v1/`.
The latest user instruction explicitly authorized rebinding and executing exactly
the two previously approved cases under their original shared limits.

| Binding | SHA-256 |
| --- | --- |
| New source-bound manifest | `37f74b1f4acedd029470fe108e742294396af2e900cfcee69906a6e3f1a208af` |
| Exact user-authorization receipt | `33980a132c3a8520837cb5b7e967b951353278f3430a087b35e955baad2d23b9` |
| Prior, unmodified plan manifest | `ca134d30aa5c4388dd5cff9cbd0a5df68692cc6fec7a7df6acf089bbd43c93a1` |
| Unchanged job/config bytes | `9fcec7995ce6bb17cedf960ef97ab7629a8e8a100e220984f4e477b6b26f10cf` |
| Executed controller's 41-source map | `f2d1e2788db534c3bf199c3aa55a7b9dd58cb14467bd72e985684321807d0c21` |

Jobs, goals, profiles, scenes, seeds, model hashes, timings and resource limits match
the approved plan. All 41 physical-source modules match `2085129`; the harness is
bound to `c4fbbd6`, including raw CPU-call timing. Both exact fixture baselines were
bound before any native dispatch. Both jobs then passed fresh full preflights.
Config authority flags remain false; the separate approval receipt is authoritative.

The campaign retained **2 total dispatches, 10800 s shared wall, 2 workers, 4 GiB
whole-tree RSS, 3000 s per episode, 1800 s per preflight and 900 s publication
reserve**. There were no refinement slots or automatic retries. The write-ahead
ledger marks an attempt spent before its worker launches.

Original start: **2026-10-27 05:47:53.320326 UTC**. Original deadline:
**08:47:53.320326 UTC**; ordinary work cutoff: **08:32:53.320326 UTC**.
No clock or budget was reset. Publication sealed at elapsed **3410.311 s**, well
inside the three-hour ceiling. Native workers are no longer active.

## Physical Outcome

| Measure | LF | RF |
| --- | --- | --- |
| Evidence completeness | Complete negative | Complete negative |
| Native source status | SUCCESS | SUCCESS |
| Source intervals / simulated duration | 2000 / 2 s | 2000 / 2 s |
| Source peak hinge speed | 0.094990813 rad/s | Same |
| Source peak root linear / angular speed | 0.007977723 m/s / 0.048001898 rad/s | Same |
| Returned-endpoint source speed-limit violations | 0 | 0 |
| Source final sustained readiness | True, 1.999 s | Same |
| Observed source endpoint foot normal minimum | 195.258659 N per foot | Same |
| Source support / slip fractions | 1 / 0 | Same |
| Action intervals before rejection | 1 | 1 |
| Move status | REFERENCE_TRACKING_INFEASIBLE | Same |
| Phase | SOURCE_ALIGNMENT | Same |
| Completed moves / releases / landings | 0 / 0 / 0 | Same |

The measured source endpoints meet the original **1 rad/s hinge, 0.10 m/s root
linear and 0.50 rad/s root angular limits**. All 4002 returned native endpoints are
counted and finite, with exactly **4002 fatigue updates**. Recorded ROM/motor
violations, external applied forces, root actuation, warnings and clock errors are
zero. The final 0.5 s source score has 501 endpoints per case; peak scored hinge
speed is about 0.002892 rad/s.

This is genuine physical startup progress in the new **1 ms/preloaded condition**.
The older 2 ms/zero-start result reached 1.498 rad/s, but it is not a matched
timestep/controller causal comparison. The source result does not establish a
foot transfer, dynamic support continuation, general robustness or climbing.

## Exact Blocker

Both cases fail before proposed SOURCE_ALIGNMENT command **2**, at native boundary
**2.001 s**. The first limiting component is the **LEFT_FOOT fixed-anchor rotation
envelope**, including RF where LEFT_FOOT is the stance foot:

| Quantity | Native Evidence |
| --- | --- |
| Frozen-root nominal rotation envelope | 0.004274550807381198 rad |
| Proposed raw-root reference residual | 0.004276958321493063 rad |
| Excess | 2.407514111865 microradians |
| Governor rotation lag | 2.407513976805 microradians |
| Actual reference-to-controller-task position / rotation error | 2.370499450 micrometres / 2.407514112 microradians |
| Ordinary stance task-tracking allowance | 0.25 mm / 0.001 rad |

Fixed-anchor position remains inside its transient envelope: about 0.798959 mm
against 0.801024 mm. Motor, root, contact and ordinary task-tracking gates do not
cause this rejection. The frozen-root planner consumed the entire nominal
fixed-anchor error budget, leaving no reserve for a permitted online correction.

The result is correctly recorded under the implemented gate. It is not a broken
success flag or an actual observed contact failure. Planned task, raw-root reference
FK and achieved measured foot pose are distinct; substituting the achieved pose
would conceal the controller rejection. Accepted knot 1 and its secant rate remain
unchanged, while rejected knot 2 is not adopted.

## Actual Timing

`NativeStepTiming` identifies the original synchronous CPU entry beneath audit and
recording wrappers. Entered/returned calls agree with native counts; none raised.

| Timing, Seconds | LF | RF | Total |
| --- | --- | --- | --- |
| Source raw native call wall | 0.137336672 | 0.120999000 | 0.258335672 |
| Action raw native call wall | 0.000061560 | 0.000082800 | 0.000144360 |
| Episode-worker charged wall | 302.450044 | 288.799532 | 591.249576 |

Raw native call wall totals **0.258480032 s**, about **0.0437%** of charged worker
wall in these early-rejected cases. The remainder includes imports, reference
planning/prevalidation, control, contact processing, safety/audit work and
serialization; it is **not exclusive PD-controller time**. Raw source calls average
68.668 microseconds for LF and 60.500 microseconds for RF. These are wall times,
not CPU time or a GPU benchmark.

This supplies the previously missing physics-step measurement and supports the
accepted backend decision: accelerating `mj_step` alone does not address the
observed reference/control architecture or dominate this job-level cost. It does
not predict the timing fraction of a successful full transfer or learning rollout.
No additional backend or isolated optimization investigation was launched.

Ledger wall is **3409.780 s**; peak sampled whole-process-tree RSS is
**493928448 bytes**, below 4 GiB. Publication to seal preparation takes about
19.492 s, within the 900 s reserve. Episode charges are not a replacement shared
clock; unused wall does not authorize additional dispatches.

## Independent Audit And Preservation

A single read-only independent auditor checked LF during RF preflight, then both
cases and final publication. It performed no MuJoCo import/query, model compilation,
simulation, tests or writes. It verified 34 checksummed JSON payloads, eight worker
request/result envelopes, both dispatch/evidence/artifact chains, embedded report
records and final seal links. No integrity or qualification discrepancy was found.
The built-in offline audit also reports complete, successful integrity verification
of both negative records. There are no unconfirmed attempts or missing jobs.

| Final Artifact | SHA-256 |
| --- | --- |
| `execution.json` | `9c2d6cf4403e70468bf3529e944aefe5be5269cdf389e4b97695fd1daa5e0b6b` |
| `reports/0001.json` | `94c2db5292f97a43c8709f572df1317977850d6e9b5fb127f5587162d509ae06` |
| `seals/0001.json` | `2f8fbee70815374e307eb1bd89c6d3d0e7c68e6c483f759f244b7d47844e86a3` |
| `audits/0001/worker-result.json` | `b9265c2266282a8deabf946b087b17b94f9d85aabbe2dd052978bb7f74f6b449` |

The entire new native tree is preserved: **53 files / 15031699 bytes**, aggregate
SHA-256 `7a59b7e0faeafa651f827d3fbd9e874c7588d16aed6e08d9d919d7ec2924a8d1`.
Aggregate format is sorted `file_sha256 + "  " + relative_path + "\n"` entries.
The older campaign remains **122 files / 42175219 bytes**, aggregate
`9f13b8fd4bef52f4f2ce39b458ec6961bbcfd1b4001fef9971ca42257ddbb97b`.
Both maps were independently rehashed and checked again after engineering.

Each NPZ contains 103 finite, increasing native-grid rows through 2.001 s. Source
endpoint contact coverage is 2000/2000 per case; source applied contact snapshots
are unavailable, 0/2000. Action foot coverage is 1/1 at both epochs; applied
attached-hand validity is unavailable. Full per-step raw states, references, forces,
fatigue, timing and rejected candidate arrays are not all persisted. Endpoint
extrema cannot establish continuous-time bounds or a per-step contact-count minimum.

The hashed failure video has 61 H.264 frames, 1280x720, 30 fps, 2.033333 s. It uses
literal sample-and-hold without simulation or force reconstruction. Its last video
sample is 2.000 s; the separate final PNG shows 2.001 s and was visually inspected.
The generic initial "Settled source" caption at t=0 remains misleading and is not
readiness evidence. This is a failure recording, not a climbing demonstration.

## Post-Run Engineering: Alignment Reserve

After sealing and independent audit, SOURCE_ALIGNMENT's reference-error contract
was corrected. It now distinguishes **nominal fixed-anchor error** from **online
task-tracking error**. For each position/projection norm and SO(3) distance:

```text
nominal_bound(k) = maximum remaining nominal error to the fixed anchor
reserve = unchanged_final_limit - terminal_nominal_error
total_bound(k) = nominal_bound(k) + reserve
online reference-to-controller-task error <= reserve
```

The triangle inequality composes these two bounded errors. The total envelope is
nonincreasing and ends at the **same** final 0.25 mm / 0.001 rad limits. Position
reserve uses the minimum of position/normal/tangential reserves. Both feet's source
task tracking is capped at the existing tight stance tolerance. Reserve provenance
is recomputed at plan binding; edited or enlarged reserves fail before execution.

This is not an arbitrary microradian tolerance increase. The reserve is derived
from the declared terminal budget, and actual raw-root FK error must satisfy it.
Nominal curve admission, motor/braking ROM, 0.5 rad/s / 2 rad/s^2, root limits,
clearance, physical contact/force gates and terminal requirements remain unchanged.
**Capture envelopes are numerically unchanged**; this patch does not claim a new
capture robustness result.

Guarded static regressions compile the exact archived worlds and reuse each
literal source/first-step boundary. They preserve the exact accepted knot-1 history
and admit the formerly rejected knot-2 proposal, without another physics step,
measured-joint reference reset or artifact edit. Excess task error and forged
reserves still reject atomically. This is a boundary-conditioned reference result,
not a physical continuation beyond 2.001 s or replay of missing native history.

The focused 22-check run passed in 181.830 s. Full selected guarded regression at
`outputs/continuation-feedback-regression-v1/report.json` passes **948/948 checks in
44 shards**, zero failures/errors/skips/guard violations, in **1309.690 s**. Peak
sampled worker-tree RSS is **1724325888 bytes**; longest shard **225.236 s**. All
remain under the unchanged 2 GiB, 300 s shard and 1800 s total caps. The historical
full-suite failure and named legacy core-37 exclusion remain disclosed.

Post-run source-map SHA-256 (225 inputs):
`6564f3dc071ea2360e53a9cb24a02db4180662ac514ad0f78ad2fbb7c967bdd6`.
Post-run controller hash:
`586412f02f76ef73a1535bc7249553323bd136c3633c7fbf6dbb0b0cada21de0`.
Regression raw report SHA-256:
`70390464fed72084eec94fc83bc9cb654f2f3ecc53e3fdae4afe6dab5916e92e`.

The executed producer remains `c4fbbd6`; the revised controller is **not native
validated**. No old failure is promoted, no current campaign is refrozen or resumed,
and no extra native step is authorized by this fix.

## Follow-Up: Full Synthetic Alignment

A subsequent guarded diagnostic at unchanged controller `9c56e70` extends the
two-command regression through **all 1000 SOURCE_ALIGNMENT commands and the first
20 SOURCE_STABILIZE commands per case**. Both LF and RF pass. The first accepted
reference and rate reproduce the sealed native boundary exactly; all subsequent
commands carry the accepted governor, fixed anchors, motor history and clock.
Both alignment endpoints and final handoffs have exactly zero reference velocity.

This diagnostic uses the literal source at command 1 and literal first native
endpoint at command 2. Thereafter, motor measurements equal the previous accepted
reference, with the last observed root frozen. This is an explicitly **synthetic
measurement law**, not a native replay, measured future motion, force/contact
evidence or readiness window. No native owner or fatigue clock advances. It does
not assess the complete transfer or establish native dispatch readiness.

| Diagnostic Measure | LF | RF |
| --- | --- | --- |
| Accepted alignment / stabilization commands | 1000 / 20 | 1000 / 20 |
| Peak reference speed | 0.0099182635 rad/s | Same |
| Peak reference acceleration | 0.0309886857 rad/s^2 | Same |
| Retained geometry pairs per command | 358 | 379 |
| Conditional interval pair checks | 365160 | 386580 |
| Case wall | 80.493 s | 89.421 s |

The original 0.5 rad/s / 2 rad/s^2 reference limits, terminal 0.25 mm / 0.001 rad
anchor limits and all retained geometry pairs remain enforced. Peak sampled
current-process RSS is **195661824 bytes**, below the shared diagnostic's 2 GiB
cap; both cases complete inside its **600 s** wall budget, one worker, no retries.
Integration/split-step/rollout, actor/checkpoint, child-process and sealed-artifact
write guards are installed before application or test imports, with zero guard
violations. The original actual-speed assumptions still condition interval geometry.

Artifacts are local ignored files at `outputs/alignment-continuation-followup-v1/`:
`run.py`, `inputs.json`, `LF.json`, `RF.json` and `report.json`. Diagnostic source
SHA-256 is `1b152b211200ffa185dfd8c19e9d92dd359c26abf9b1081174f930caa0a52aa8`;
raw report SHA-256 is
`380316098de411b726cff4791da81e4d43511f3b99adcfa620fe48708f061204`.
To reproduce, preserve the original artifact directory and place the diagnostic
script in a new sibling output directory before running it with the canonical
Stage6 runtime and environment; existing receipts are exclusive and never overwritten.

All **225** source/config/dependency hashes still match the prior 948-check
regression; that test selection was not rerun or enlarged. Both sealed native
trees were rehashed before and after and match the 53-file and 122-file anchors
above. No controller/config/test change, extra native step, approval or training
was made. This closes the static alignment-duration and phase-handoff check, not
the physical-continuation gap or the full revised-transfer preflight.

## Remaining Work And Authorization

- Native retesting of the modified alignment contract requires **new explicit,
  bounded authorization**, including fresh source binding and independent audit.
  Identical case names, zero completed transfers and unused wall do not refund the
  two spent attempts. No extra run or replacement approval is created automatically.
- Further alignment, unload, liftoff, touchdown and loading behavior under real root
  motion remains unverified. The patch only addresses the observed reserve defect.
- The departure corridor and interval-clearance assumptions retain their limits;
  actual force/capacity/fatigue/contact checks remain authoritative.
- Connected and longer continuation preflights remain unimplemented/admitted, and
  their native execution remains unauthorized. No continuous-climbing completion
  is claimed from successful startup or static reference proposals.
- Native MuJoCo remains the oracle. No backend migration, learning or further
  isolated optimization is needed to explain this failure. Actual movement results
  should continue to drive Macro 1 decisions.
