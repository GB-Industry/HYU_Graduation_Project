# Macro 2 Whole-Route Follow-Up Proposal

Proposal ID: `macro2-whole-route-followup-v1`.
Status: **PROPOSED, NOT AUTHORIZED; no jobs launched under this proposal.**

This is one consolidated request for further work on the SAME Macro 2 mission,
not a claim that another completed milestone exists. The current account is
closed at 12/12 native starts. Repeating the mission does not grant new numeric
resources or restore its unused runtime. Neither existing authorization is
changed. Approval must identify this proposal and its exact file SHA256 before
any new native, training or graphics job can start.

## Evidence And Decision

The frozen `b20be17` reference-impedance controller, not the experimental QP,
remains the strongest whole-route baseline. The new owner has qualified HOLD
and a nonlearning LF skill for BASE and known +5% limbs. Both deployed learned
candidates fail native contact guards. One successful teacher supplies only 542
BASE transitions; neither broad capability adaptation nor learned continuity
has been demonstrated. See the [closeout](../../verification/macro2-active-runtime-v2.md).

Existing end-to-end receipts yield 38.626 / 44.309 / 44.383 / 40.259 native
intervals per active second for the frozen route / BASE hybrid LF / failed PPO /
known-longer hybrid LF. At 2 ms this is 0.0773 / 0.0886 / 0.0888 / 0.0805
simulated seconds per active second, including startup, source, controller,
auditing, recording and cleanup. These are not matched kernel benchmarks.
The historical plan reports only 1.38 of approximately 571 seconds in raw CPU
`mj_step`; it does not profile the current owner. Faster raw integration alone
is therefore not an evidence-supported remedy for the complete bottleneck.

The proposed cycle first profiles the current CPU pipeline and extends qualified
continuous control beyond LF, then tests whether learning adds value. It does not
spend another campaign treating basic foot feasibility as the final objective.

## Conjunctive Ceilings

Every limit is cumulative across revisions, workers, failed starts, resumes,
teacher collection, source admission, training, benchmarks and evaluation. Stop
heavy execution at the first exhausted ceiling. Counts below are maxima, not
promised successful samples or independent extra budgets.

| Resource | Requested hard ceiling |
| --- | ---: |
| Verified process-start through cleanup runtime, summed across jobs | 86,400 s (24 active hours) |
| Expensive supervised job attempts, including failed launches | 128 |
| Training job attempts, including offline BC and ablations | 12 |
| Native episode starts/reservations, including failed source/reset | 160 |
| Diagnostics, frozen preservation and teacher native starts | 32 of the same 160 |
| Training native starts | 80 of the same 160 |
| Independent validation/held-out/known-regression starts | 48 of the same 160 |
| Attempted native intervals, including source and 1 ms work | 3,000,000 |
| Actual policy decisions | 300,000 |
| Actual `optimizer.step` calls, all algorithms/seeds | 100,000 |
| Summed CPU process-tree CPU time | 172,800 s (48 core-hours) |
| New artifact storage, excluding immutable old evidence | 10,737,418,240 bytes (10 GiB) |
| Graphics export jobs / cumulative graphics job runtime | 6 / 1,800 s, within all other ceilings |
| GPU physics or learner-GPU jobs | 0 |
| Paid cost | USD 0 |

Protect the 48 independent evaluation starts, 1.6 million native intervals and
11 active hours from discretionary training/diagnostics. If the qualification
gates fail, stop dependent learning and report the unspent allocation, rather
than consuming held-out capacity on another LF tuning loop. Do not silently move
held-out cases into training or expand category caps. Failure/reserved native
slots do not refund. Never reset an account, branch or counter to obtain retries.

## Hardware And Timing

Use local CPU MuJoCo and the existing read-only Stage6 Python environment.
Maximum two application workers, four compute threads total, one learner and
two environments total; count all descendant processes. Aggregate CPU-tree RSS
must remain at or below 4,294,967,296 bytes (4 GiB). No shared-runtime mutation or
dependency/backend migration. Any necessary new environment needs an isolated,
locked setup and may not displace the frozen runtime.

Maximum job runtime is 10,800 s for training and 1,800 s for native diagnostic,
teacher/evaluation batches or graphics export, including termination/cleanup.
Batching is allowed only across explicitly counted episodes; there is no reset
inside a measured route. Enforce CPU time, RSS, deadlines and storage externally
as well as native-tick/decision/update counters cooperatively.

The local GTX 1660 may be used only for the six offline graphics exports, with
total-device VRAM at most 5,368,709,120 bytes (5 GiB), including unrelated display
users, and at least 1 GiB device capacity reserved. No GPU physics, GPU learning,
paid/cloud compute, push, merge or destructive migration is requested.

Planning estimate, NOT additional authority: 4 active hours for preservation,
CPU profiling and multi-skill control; 6 for learning/comparators; 11 for frozen
evaluation; 1 for exports; 2 for contingency. Without a throughput improvement,
3 million intervals at roughly 40 intervals/s alone take approximately 20.8
hours. Reaching another cap can end the cycle before that many intervals.

## Execution And Acceptance

1. Before dispatch, freeze the local closeout commit, this proposal hash and a
   new explicit approval receipt. Implement and test a separately versioned
   supervisor/account with ALL approved counters and evaluation escrow. Keep
   both old accounts, their artifacts and the 12-start denial unchanged. A new
   account is permitted only by the new explicit grant, never as a workaround.
2. Preserve the four-transfer baseline at both clocks. Profile source, native
   integration, support allocation, actual contact/fatigue checks, observations,
   recorder and policy/update work separately. Reduce redundant scratch or
   storage work only while retaining force epochs, native guards, once-per-tick
   fatigue and source/state continuity. Requalify changed owners; a timing win
   is not physical acceptance.
3. Extend native-tested control to hands, right foot and a no-reset whole route.
   Use measured contact events and current-profile support feedback, not an
   online whole-transfer search oracle for every learned action. Do not freeze
   all coordination outside six LF joints and call the result whole-body motor
   learning. Keep handoff contracts explicit and retain genuine loading/final
   readiness. Defer dyno/deadpoint or safety-limit expansion.
4. Collect causal teacher data across physically varied training profiles,
   targets and contacts from `macro2_experiment_protocol.json`, rather than
   reusing a single profile with constant channels. Compare nonlearning hybrid,
   BC-only, scratch PPO and BC+PPO on validation, with matched decoder/masks when
   attributing a PPO gain. Include the profile-channel ablation only after
   learning is physically qualified. Weight unnecessary stationary imitation
   less without deleting real loading time or editing native timestamps.
5. Freeze checkpoint families and seeds using validation only. The 48 independent
   starts are 12 validation starts, 30 held-out starts, and six known-regression
   starts. The reduced held-out bank is profile-only (`test_arm_ratio`,
   `train_nominal`), world-only (`train_baseline`, `test_side`), and joint
   (`test_leg_ratio`, `test_contact`). For each cell evaluate two nonlearning
   comparators and the selected learned family at seeds 101/202/303 at both
   2 ms and 1 ms: 3 cells x 5 candidates x 2 clocks = 30. This replaces, and does
   not claim, the old unexecuted 96-start held-out matrix. These cells are held
   out from fitting, not externally secret tests.
6. The known +5% case is not blind. Its six starts cover the two deterministic
   comparators and three selected learned seeds at 2 ms, plus selected learned
   seed 101 at 1 ms. Source-admission or local planner/controller failure remains
   reported in the attempted-case denominator; never label it global physical
   impossibility. If no learned family qualifies, report those unrun cells
   explicitly rather than fabricating a complete comparison.
7. Measure matched task success, actual ROM/torque/speed/contact violations,
   source versus movement duration, raw and declared 50 ms filtered jerk,
   absolute mechanical work, stability/fatigue and profile/world outcomes.
   Targets remain 25% shorter route duration and 15% lower filtered jerk with
   no more than 10% extra work and no safety/success regression. These are
   targets, not asserted achievements; a changed handoff seam must be labeled.
8. Select on validation evidence, retain the strongest safe whole-route fallback
   if learning loses, export literal-state 1x demonstrations, audit all resource
   use and preserve negatives/checkpoints. Report incomplete coverage and
   descriptive seed variability, not statistical reliability from three seeds.

## GPU Decision

CPU component profiling is the prerequisite, not a GPU launch. This proposal
does not request a speculative MJWarp/MJX-Warp run or backend migration. If
profiling later supports a GPU experiment, report the measured bottleneck and
obtain a separate bounded amendment before ANY GPU computation. Require model,
grasp activation, applied/endpoint forces, friction, ROM/torque and fatigue parity
against CPU plus learner-inclusive throughput, compilation and transfer cost.
Source/API inspection or device discovery alone is not a parity qualification.

## Stop And Closeout

Idle editing/thinking/tool waiting with no expensive job running consumes no
active-runtime hours; waiting inside a job does. Sum concurrent job durations
separately. Charge confirmed starts through observed cleanup; unknown exposure
is conservatively upper-charged and blocks further dispatch until reconciled.
Kill owned descendants on a hard stop, preserve partial evidence and never
automatically resume. Ordinary nonphysical tests/documentation/local commits
remain permitted after the heavy stop. There are no per-run approval requests
inside an approved complete cycle and no implication that this document itself
approves one.
