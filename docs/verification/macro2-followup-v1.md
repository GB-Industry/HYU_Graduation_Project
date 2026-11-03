# Macro 2 Approved Whole-Route Follow-Up

## Final Status

**STOPPED: application-worker/descendant hard ceiling. Macro 2 is incomplete.**
All 34 jobs are closed, including two uncertain jobs; no owned worker remains.
The grant permits ordinary closeout/source fixes, NOT further heavy execution
after the hard stop. Remaining numeric capacity is blocked. The worker-cap halt
is NOT reconciled or cleared, and no old/new reservations are refunded.

The strongest preserved whole-route BASE controller is frozen reference
impedance. The new hybrid has genuine full-route BASE, lower-capacity and +5%
limb witnesses, including both clocks for BASE and +5%, but not one uniformly
qualified configuration. Learned candidates remain unqualified. Motion-quality
targets and blind profile/world evaluation are not achieved. The sections below
are chronological; the final closeout sections govern current status.

The user approved `macro2-whole-route-followup-v1` by replying `\u3131\u3131`
to the approval question naming proposal SHA256
`0ea10120b76175b76b2dbb757a0b403f7efc21eb88e0ed9df82b756d50b736af`.
The receipt is `configs/macro2_followup_authorization_v1.json`, starting at
`75eda8ec9701b92a092544b6c97085121d07ecdc`. This is a new explicit grant,
not a reset of either old account. The old 12-start account remains closed.

## Enforcement

`scripts/followup_budget.py` extends the existing process/watchdog accounting
through a dispatch hook; its old defaults and twelve-start denial stay intact.
The separate canonical account is `outputs/macro2-followup-v1/ledger.sqlite3`.
Limits are conjunctive: 128 jobs, twelve training jobs, 160 native reservations
(32 diagnostic, 80 training, 48 independent evaluation), three million attempted
native intervals, 300,000 policy decisions, 100,000 actual optimizer calls,
24 active process-hours, 48 conservatively bounded core-hours and 10 GiB new
artifacts. There are at most two application workers, one learner and two
environments. Independent evaluation retains 48 starts, 1.6 million native
intervals and eleven active hours against discretionary use.

Each job's launcher, worker and watchdog inherit two disjoint affinity CPUs;
BLAS/Torch compute threads are one. CPU accounting is the conservative upper
bound `2 * verified job runtime`, NOT measured utilization. Known jobs charge
verified process start through cleanup; no-job idle time is absent. Unknown
execution consumes upper bounds and blocks silent retries. Consumed native
reservations never refund. Final actual counters must be sealed even on handled
failures; missing reports are uncertainty, not zero use.

The external watchdog enforces 4 GiB aggregate RSS, runtime, affinity, application
descendant counts and storage. Worker artifact writes are flat/exclusive,
limited by file-count/per-file reservations, an I/O audit and `RLIMIT_FSIZE`.
This is trusted-local enforcement, not a hostile native-code sandbox; polled
resource monitors are not continuous hardware-peak measurement. No paid work,
GPU physics, learner GPU, dependency migration, push or merge is permitted.
Offline graphics remain bounded by the proposal, not yet implemented here.

## Candidate Contracts

The new route candidate uses one `MotorEnv` with opt-in `interrupt_on_move`:
decisions are at most 20 ms, with explicitly labeled event-interrupted partial
decisions. A measured move handoff retains native state, accepted reference
position/rate, contact timers and fatigue before the next policy decision.
Quality metering copies current contact intent and goal per native action
interval; source observations still require both intended stance feet.

Opt-in event guidance aligns nominal motor segments with accepted incoming
references using a bounded-duration quintic seam, keeps profile source offsets
separate, and gates landing/capture progression on actual evidence with a two-
second native waiting deadline. Released-arm peel uses a local moving-arm
Jacobian correction, not a whole-transfer oracle. Physical separation, capture,
foot >5 N support, acquisition/loading, actual readiness, ROM, torque, root speed
and once-per-interval fatigue constraints are unchanged. These are hypotheses,
not qualified whole-route results.

## Execution Gates

The initial `scripts/run_macro2_followup.py` dispatcher supports only guarded
runtime smoke, frozen BASE reproduction and nonlearning motor probes. CPU
profiling records actual operation wall/process CPU and overlapping cProfile
entries, not a purported partition or raw GPU benchmark. Training/checkpoints
and non-nominal worlds are rejected until their interfaces and prerequisites
are implemented. Every noncheck worker uses clean committed source inventories
and exact guide/input identities before launch. Each episode and failed source
attempt consumes the same new account; old guide artifacts are read-only.

The initial nonphysical checks cover new budget/escrow, old budget preservation,
event-interrupted joins, current-intent quality metering and dispatcher evidence
contracts. They do not constitute native qualification or a complete repository
test-suite run. Independent evaluation capacity must not be spent while the
multi-skill physical/learning gate is unresolved.

## Initial Native Evidence

All following jobs use committed producer `8326ef2`; no previous account changes.

| Job | Result | Native/fatigue | Charged active runtime |
| --- | --- | ---: | ---: |
| `9b1f6316119f4043935e20dd4d900137` | Guarded runtime import/compile/storage smoke; no physics | 0 | 2.070 s |
| `3bd13290b142447598d77cf118fb7da4` | BASE LF regression SUCCESS, 542 causal decisions | 6,414 / 6,414 | 190.426 s |
| `4fc9918adf2542ebb42668fceb9ae6a6` | Frozen BASE four-transfer 2 ms SUCCESS, actual rise 88.959371 mm | 23,926 / 23,926 | 659.605 s |
| `058fa34589024ac79b23a429dba239ad` | Frozen BASE four-transfer 1 ms SUCCESS, actual rise 88.965360 mm | 47,846 / 47,846 | 1,124.279 s |
| `10977549ed0d4b0fbdf5a71c6cf3bef2` | Event-guided route candidate NEGATIVE in LF endpoint foot/friction/slip at 10.408 s | 5,204 / 5,204 | 114.686 s |
| `56f7ba19c12240ab8e315c10515f0fec` | Legacy-schedule route candidate: LF completes, RH separates then source recontact NEGATIVE at 17.796 s | 8,898 / 8,898 | 212.739 s |

The successful LF retains the previous 10.828 s action-phase duration and actual
loading/readiness evidence. The first route candidate also adds a 2 mm foot
clearance command, so its LF failure does not isolate event guidance alone.
The comparison removes both those unqualified changes and preserves the known
LF behavior: actual LF handoff is at 12.828 s, RH release at 16.848 s and measured
separation at 16.868 s. Thus later-skill ownership is exercised without reset,
but neither route candidate completes RH or a whole route. No negative is
promoted to qualified teaching.

Both failed final intervals have exact fatigue/native counts. Their original
dispatcher additionally rejects the unavailable terminal cost as an invalid
causal transition, retaining only the earlier 420 / 790 usable rows while
reporting a counter/row mismatch. The native failure remains in `final_info`
and the raw physical metrics. A subsequent dispatcher revision records every
attempted decision separately from usable causal rows and preserves the native
failure reason without inventing terminal cost/reward supervision.

## CPU Findings

The BASE LF profile measures 188.220 s operation wall time / 187.454 s process
CPU, including profiler overhead. It records exactly 6,414 raw `mj_step` calls
and 0.461233 s inside them. It also records 54,421 `fresh_data` calls (17.063 s
cumulative), 63,133 `mj_forward` calls (4.016 s), and 17,330 model serializations
(0.301 s). Cumulative values overlap; this is not an additive partition or an
uninstrumented speedup measurement. Some long-lived Python parent frames are
absent from these profiler statistics, so complete call-tree coverage is NOT
claimed. The raw integration count is cross-checked with the native auditor.
The evidence favors CPU control/audit/scratch work before a GPU physics pilot.

## Gated Preparations

`motor_cases.py` constructs protocol-pinned profile/world cases without native
execution, preserving source holds and applying world changes independently of
morphology. Its 22 guarded tests cover transforms, compilation/FK and mocked
source solves, not physical reachability or native case success.

`motor_followup_learning.py` adds lazy-Torch multi-episode BC/PPO interfaces with
decoder-consistent effect labels, actual profile offsets, duration-aware returns,
physical split/provenance checks and all-25-hinge authority. Its 28 guarded pure
math/data tests import no Torch and perform no learning. Real actor/gradient/
checkpoint paths are untested, and no training dispatcher is enabled while the
whole-route physical gate remains unresolved.

The next hand-target revision requests 2 mm source-normal clearance immediately
after actual separation, tapering over 40..80 mm tangential travel so the new
hold's strict capture position remains reachable. This is motor-reference
feedback, not native pose adoption or separation credit; actual recontact still
fails. It leaves the successful LF controller unchanged. The revised combined
guarded selection passes 141 checks, with no native/actor guard violations.

That 2 mm hand-target revision (`2602aec`, job
`698c2c2032fb47cbb7aa96fa20bfdb9a`) remains a negative: the same 8,898 exact
native/fatigue intervals and source recontact at 17.796 s, charged 202.821 s.
Its dispatcher now retains the failed decision and native reason without a
counter/row mismatch, while excluding unavailable terminal cost from teaching.
Nonintegrating reconstruction shows why the small command floor did nothing:
the BASE guide already asks for approximately 9.5 mm outward palm displacement
near that clock, while the actual palm returns from 23 mm outward at 17.508 s
to 0.87 mm inside the source plane at failure. This is a measured/reference
tracking mismatch, not inadequate nominal 0.2 mm separation credit. The next
candidate raises only the declared temporary hand reference margin to 15 mm,
retaining the 40..80 mm tangential fade and every native guard. No outcome for
that revision is assumed before execution.

Job `f6587aa0b4c2428aa798e6cbeb21daea` (`bff96be`, 212.769 s) also fails
RH source recontact, now at 17.868 s after 8,934 exact native/fatigue intervals.
At 17.5 s the issued-reference FK at the actual root asks for approximately
30 mm outward palm displacement, then returns to roughly 1 mm before failure;
actual joints remain within a few hundredths of a radian of those references.
The problem therefore includes reference-history oscillation, not just a static
palm margin. The next candidate changes only actually detached, unacquired
hand motors to a 4/s position-error reference-rate servo, retaining the native
0.5 rad/s / 2 rad/s^2 bounds. Feet, attached hands, support-body guidance and all
physical gates are unchanged. No successful hand transfer is claimed yet.

## Qualified Whole Route

Job `ebd45138ea95417580d6f7a378d04ce9` at `f68edb9` succeeds on the BASE
2 ms no-reset LF/RH/RF/LH route: 23,466 matching native/fatigue intervals,
2,249 actual causal decisions, four measured MOVE_READY events, final actual
target contacts, 89.201895 mm pelvis rise and empty physical problems. Charged
runtime is 630.304 s. Native final time is 46.932 s, including the unchanged 2 s
source; action duration is 44.932 s versus the frozen 45.852 s. This approximately
2% duration difference is NOT the 25% target, a learned gain, or an unchanged
reference-seam comparison. The controller remains nonlearning and still waits
for actual loading/readiness at each transfer.

RH actual release/separation/capture/readiness are 16.848 / 16.868 / 24.620 /
25.132 s. RF separates at 28.810 s, has both-epoch >5 N support at 33.982 s,
and completes two seconds native loading/readiness at 35.982 s. LH releases at
40.002 s, separates at 40.026 s, captures at 46.420 s and is ready at 46.932 s.
Result SHA256 is `d9390d1e5ec2f79302c702ebc4a7a8d43558e03fe6d51b35eaf5abfdd46d91be`.
This is not yet 1 ms qualification, changed-profile success or blind evaluation.

Subsequent data collection records explicit compiled-case world parameters and
a direct applied-hand load-valid interval count from actual fatigue snapshots.
The latter is deliberately distinct from the live FOOT-query bucket, which
cannot certify an unqueried hand measurement. Source applied-foot query gaps
remain visible; no query coverage is invented. The first whole-route receipt is
preserved as qualified native evidence, not retroactively backfilled into the
stricter new learning-input schema.

The fixed-world factory is now connected before source admission for declared
training profiles/worlds only. Moving-limb world targets blend toward the
actual fixed case target; nominal-world offsets are zero. Held-out dispatch is
still disabled pending frozen candidate selection. The future learning decoder
was preregistered at +/-0.15 rad after offline measured successful route effects
reached -0.126497 / +0.102150 rad relative to guide plus profile offset. These
are command effects, not fabricated historical offset requests. Native motor
rate, acceleration, ROM and torque bounds remain authoritative. The offline BC
driver validates causal receipts before admission; no actor/optimizer has run yet.

## Accounting Interruption

Fresh stronger-schema BASE 2 ms teacher
`1956778df2aa47d1aebde24d32e75263` succeeds identically (23,466 exact native/
fatigue intervals, 89.201895 mm rise, 608.847 s). Its read-only learning preflight
passes with 2,249 causal rows, 2,245 full windows and four censored partial
windows. The known +5% whole-route attempt `6b62f9ea20b34497ac6070035bfe4281`
retains LF success but fails to capture RH by the intrinsic 60 s action deadline:
31,000 native/fatigue intervals, 761.390 s, no whole-route success. Endpoint-only
reconstruction finds approximately 1.367 mm palm-position error at the unchanged
1 mm gate. That local tracking failure is not physical impossibility.

Parallel BASE 1 ms teacher `221763862f93400ab269eaf81aeadfa2` and first offline
BC `311195eab8b344b89c6466aa6a12b914` are interrupted by the exact watchdog
stop `Resource accounting unavailable; fail closed: database is locked`.
The companion BC is terminated in the same cleanup cohort, approximately 0.229 s
before the primary. UTC receipt start/cleanup differences are about 684 / 678 s,
below each 1,800 s cap, and peak aggregate sampled RSS is 916,938,752 bytes,
below 4 GiB. This is an accounting availability fault, not a verified physical
failure, completed BC result or hardware-ceiling measurement.

Both attempts consume FULL upper reservations: 1,800 s runtime, 3,600 CPU-bound
seconds and 1 GiB artifacts EACH. The native attempt additionally consumes one
start, 62,000 native intervals and 3,004 decisions; BC consumes 12,000 optimizer
charges. Only 4,217 optimizer precharges were durably reported, so the exact
actual call total is UNKNOWN and no final checkpoint or BC qualification is
claimed. There is no refund to the persisted partial counters. Heavy execution
stops while the account is halted/uncertain. Before any reconciliation, its
totals are 13 attempts, eleven native starts, 8,319.936648382805 charged active
seconds, 250,052 charged native intervals and 12,000 upper-charged updates;
independent evaluation remains entirely protected.

The fix separates query-only reads from write transactions, decodes payloads
after releasing read locks, and reduces durable progress writes to the first
charge plus every 64 optimizer calls / 256 native intervals and exact finish.
Every operation is still precharged against its already atomically reserved
full quota. Watchdogs keep bounded busy retry, 250 ms polling and immediate
stop recording, rather than competing for a full-payload write on every sample.
Unknown jobs still consume full reservations. No WAL/data migration occurs.

Explicit reconciliation is restricted to this SQLite-lock cause and its tightly
bounded, same-source/same-boot/concurrent SIGTERM cleanup cohort. It requires
dead original identities, a complete token-process census, immutable supervisor
receipt hashes, sub-cap cleanup attestations, committed/tested fixes and safe
conservative totals/escrow. It appends original/new payloads and proof atomically,
never rewrites old supervisor receipts or changes any charge/attempt total.
It cannot clear actual RSS, VRAM, runtime, storage or unrelated unknown halts.

Future native probes also keep a flushed, bounded float64 sparse partial stream
and exact model XML. It includes provisional/pre-admission observations and is
explicitly NOT success evidence, a training episode, interpolation or a dynamics
restart. Future BC writes separate provisional weights every 1,000 completed
updates; without optimizer state or final receipts they are not exact training
restart/qualification checkpoints. These additions do not backfill either lost
attempt. Partial-recording and dispatcher/owner/case/learning checks pass 176
guarded nonphysical tests. The budget suites separately pass 90 lightweight tests.

## Reconciled Continuation

Committed fix `7a0065a` explicitly reconciles the two accounting-lock attempts
through append-only receipt `803d4dee2c5f4f008a17a74027959a0f`; the exclusive
JSON copy is `reconciliation-803d4dee2c5f4f008a17a74027959a0f.json` in the
same account, SHA256
`c36222eb76be7d6aaf7c9537f2c1f81063dedf2d95e9eeff26d5ee0d61d32829`.
All original supervisor bytes and ALL count/runtime/CPU/artifact/attempt totals
remain unchanged. Original PID/start identities and token processes are proved
dead; the companion link is explicitly bounded cohort inference, not a claim
to have directly observed the signal sender. Only the accounting-availability
halt is cleared; neither actual resource caps nor old accounts are reset.

The first resumed job runs alone: BC `2a974b798ed3424785e1866eb0cd4ef4` completes
12,000 ACTUAL optimizer calls in 84.602 s, with finite-gradient/weights checks
and exact checkpoint output roundtrip. Full-window imitation MSE decreases from
0.0218038 to 0.00000911524 on this single BASE route; that is fitting, not native
policy success or capability adaptation. The 12,000 unknown upper charges from
the interrupted run remain ADDITIONAL, never relabeled as confirmed calls.
Checkpoint SHA256 is
`5549f7dde17b9fd4dc77f3b3cc4eb328c3bca99cde15de1ebd5624fe76c9d102`.

Then BASE teacher `9925b57bfd634279979a92bdafcd7af5` succeeds at 1 ms:
46,955 matching native/fatigue intervals, four actual ready transfers, measured
89.199520 mm pelvis rise and empty physical problems. It charges 1,185.735 s.
Thus the new nonlearning whole route is now qualified for BASE at BOTH clocks,
not only the frozen controller. Its provisional partial stream is retained
alongside the complete normal recording; it is never substituted for success
evidence. Changed-morphology whole-route success remains unresolved.

Frozen learned-policy validation now has a separate driver and atomic reserved-
start subcaps (12 validation / 30 held-out / six known), within the existing
protected 48. The initial driver only exposes validation on training-bank cases;
it refuses partial/failed checkpoints, never deserializes actors in the launcher,
and uses no teacher Cartesian correction for learned action selection. Shared
native-pose support feedback and deterministic grip events remain nonlearning.
No frozen policy has yet passed native validation at this source freeze.

The next morphology candidate optionally takes the hand's single bounded
Jacobian step from ACCEPTED reference history, rather than restarting from the
nominal guide pose each decision. This allows iterative local error reduction
across real control decisions instead of a repeated nonlinear residual near the
1 mm capture gate. It neither adopts scratch/native poses nor relaxes capture,
ROM, actuator or motion bounds. Default BASE behavior is unchanged until that
option is explicitly selected and physically qualified.

The frozen-evaluation/refinement source freeze passes 203 guarded nonphysical
checks. Stage-cap admission also passes separate lightweight atomic-reservation
tests. Those checks do not execute actors or qualify the optional hand revision.

## Validation And V3 Amendment

Frozen v2 BC validation `e11547d9f22f4eb1a314a95a1f0be1e6` is a real native
negative at 4.432 s: LF endpoint foot/friction/slip, before the nominal 5.574 s
separation. It uses 2,216 exact native/fatigue intervals and 50.428 s, consuming
the FIRST protected validation slot. Imitation fit and numerical checkpoint
roundtrip do not qualify the learned policy.

Known +5% candidate `2f1acf7a0fe348f1ac2073cfb072ce40` with hand refinement
does solve RH capture: actual capture 25.276 s / readiness 25.784 s. RF separates
at 29.558 s but hits the TARGET'S SIDE at 30.056 s, with inadmissible horizontal
normal, 53.680 N endpoint force and 0.2423 m/s tangential speed. All 15,028 native/
fatigue intervals match; 394.942 s remain spent. This is a negative whole route,
not a successful morphology demonstration. Offline BASE-guide FK at the mapped
29.446 s asks for foot-site approximately (0.131, -0.237, 0.318) m; the actual
contact is near (0.188, -0.392, 0.292) m. A later-foot accepted-reference/4-s^-1
tracking revision is therefore opt-in for requalification, not a side-contact
guard waiver or an assertion of global physical infeasibility.

`configs/macro2_followup_learning_protocol_v3.json` preregisters the learning
amendment BEFORE v3 fitting/collection. One actual goal/contact-timer C2 scalar
activates ALL 25 motor offsets between 0.1 and 0.3 s after measured separation;
source/preparation, grip and support priors are explicitly nonlearning. This
is not the old six-LF-motor mask. Previous REQUEST features are excluded because
distinct held requests can have identical issued effects; raw requests stay in
the evidence, and actual reference history/physical observations remain visible.
BC actor fitting uses only full-window/full-authority real rows; critic returns
retain every actual duration and episode boundary.

The new changing-policy PPO pilot supports scratch ZERO residual or matched v3
BC initialization over the same hybrid prior. Inactive source rows are critic-
only, including Adam-momentum invariance; active rows govern actor advantage/KL.
The owner's proven returned -5 physical-terminal payoff is usable separately
from unavailable continuous costs, never pretending those costs were measured
as zero. Operational/resource aborts stop the batch without fabricated terminals
or autoreset. Default four scheduled BASE/nominal/2 ms episodes are explicitly
charged, and final weights need separate frozen validation. V2 negative results
are historical comparators, not causal PPO comparisons after this amendment.

The collector's replay/summary/numerical-history sidecars are now sealed in the
parent's completed artifact hash manifest. V2's receipt default stays unchanged.
If artifact sealing itself fails, process cleanup/account closeout still occur
and fail closed; invalid files cannot leave an apparently running orphan job.
The combined guarded selection passes 246 nonphysical checks; budget suites
pass 95 lightweight checks. V3 actor/collector numerical and native behavior
remain unqualified until actually dispatched.

## Additional Capability Evidence

Lower-capacity teacher `d8e6fc0d5f4f417ba22c8ff0c09d9166` succeeds at 2 ms
with physically compiled strength 0.9 / grip capacity 0.85: 23,563 matching
native/fatigue intervals, actual rise 89.280996 mm, empty problems, 639.028 s.
This is genuine nonlearning capability variation, not a renamed BASE profile,
and not learned adaptation or a blind case. Its command effects reach
0.195245 rad from the nominal anchor plus profile offset; the old 0.15 rad
learning-input check correctly REFUSES it before any training admission.
Before v3 training, the decoder bound is consequently amended to 0.25 rad on
this TRAINING evidence, with latent standard deviation 0.005 (approximately the
same initial physical request noise). No incompatible label is clipped and no
native rate, acceleration, ROM, torque or contact bound changes.

Known +5% tail-refined job `d4f8e148798343f5b914f73354b26c8e` now clears the
side collision and REALLY completes RF loading/readiness at 36.780 s, after
touchdown 34.562 s, >5 N support 34.780 s and two actual loading seconds. It then
fails RF stance slip at 37.004 s, only 0.224 s into LH source/preparation:
18,502 exact native/fatigue intervals, 464.845 s. Three ready transfers are
progress, not whole-route success. The next tail revision retains the accepted
completed-leg motor correction as a constant stance bias while following later
body-guide DELTAS; the physical initial profile offset remains separate and
unchanged. This avoids an abrupt reversion to an inappropriate nominal stance
after local refinement. It changes only motor reference targets and needs new
native qualification; real stance slip still terminates the route.

The pooled v3 BC `a237bf04249e47e996687b6899a9c58a` completes 12,000 real
updates on BASE at two clocks plus the lower-capacity route (86.727 s), with
finite gradients/weights and checkpoint roundtrip. Its active-window MSE is
0.00000245335, on 4,256 imitation windows; 2,489 source/ramp rows remain excluded
from actor fitting but retained for returns. Native qualification is pending.

Known +5% stance-retention job `5dbc5ade33ba498e99e9503270a01b08` gets past
the previous RF stance failure but later recontacts the LH source at 44.626 s:
22,313 matching native/fatigue intervals and 547.169 s, still a negative route.
The next hand-reference revision bases source-clearance fading on MEASURED
palm tangential progress, not an advancing desired guide point. A lagging palm
must not lose its outward reference margin merely because its goal has moved.
The extra scratch query is kinematics only and never adopted into native data;
actual old-source recontact remains forbidden. No whole +5% success is assumed.

Job `ac1b25ff27e149ce81bc5788feb0f9dd` retains the same negative LH recontact
despite measured-progress fading (546.859 s). Offline kinematics shows the palm
already 20.4 mm outward and 40.3 mm tangential from source, but its rotated BOX
proxy still intersects the source by 6.19 micrometres. A palm-point margin does
not bound the whole proxy. The refined-hand candidate now accounts for the
actual box's projected support extent behind the palm, retaining a 15 mm proxy
margin until measured tangential travel clears the source/proxy bounding span,
then fading before the new hold. This is reference geometry feedback, not a
contact exemption; default non-refined behavior and native physics are unchanged.

Pooled v3 BC validation `aa8785eb77b84dbab883149b4972feef` advances beyond
source separation but fails actual ROM at 7.012 s: 3,506 native/fatigue intervals,
135.971 s, second validation start. It does not qualify the policy. Matched
BC-initialized PPO `f3549ad8662340ef8318cfc232d50ff4` then executes FOUR
scheduled, charged BASE training episodes and 24 actual optimizer calls in
403.026 s. All four episodes terminate on actual ROM; no training success or
RL benefit is established. Request logp replay errors stay below 0.000092;
sampled KL can overshoot 0.02 on an applied minibatch (maximum 0.13935), after
which further minibatches stop. The history is preserved rather than described
as a guaranteed trust region. Actor request means change by RMS 0.001018 on
teacher probes; that is not decoded/native performance. Final checkpoint SHA256
is `ecbfd6b145d888608e8edac9c1174c8059e1d981d2373e5d9f5d359c9c342e2b`.
Its independently sealed policy/replay/numerical provenance preflight passes;
on-policy outcomes are not frozen-checkpoint evaluation.

## Known Morphology Full Success

At producer `a382e03`, known +5% job `286c7c6989634a148c3fdb01bfe4313c`
completes LF/RH/RF/LH at 2 ms with 24,535 exact native/fatigue intervals,
94.260440 mm measured pelvis rise, real final target contacts/readiness and no
physical problems. Runtime is 612.430 s; action duration is 47.070 s plus the
unchanged 2 s source. The 1 ms confirmation `0633216f40c5418d931dcaa100ee51bd`
also succeeds, with 47.151 s action duration / 49,151 exact native/fatigue
intervals and 1,185.059 s charged runtime. Both retain the same fixed world.
This resolves the known local +5% failure with a NONLEARNING hybrid, not learned
generalization or physical impossibility claims about earlier failed planners.

Witness result hashes: 2 ms
`a8235f71ca2ec8a059c04c94f5ddfa7ebf0c3ba938364e774cdbd526c63941ca`;
1 ms `a4fc1589144d0bd2b1ed9e4f175e1ee9796f0ec9989fa47cb08227fbcca3c89d`.
Producer/configuration details and literal saved states are pinned by the audit.
These options do NOT qualify BASE uniformly: the explicit all-options BASE
trial `72730142fede41b2a82a6c465cd2059f` fails LF slip at 10.408 s after 5,204
exact intervals (117.275 s). Its failed prefix is not an efficiency comparator.

## Learning Comparison

Pooled v3 BC seeds 202 / 303 (`53ddd62d90634034b5b60a559771fa8f` /
`f94ca627a6534343937e80b005d8b53c`) each complete 12,000 actual optimizer calls
and numerical roundtrip in 86.461 / 82.219 s. Together with seed 101, they use
the SAME three actual teacher episodes and matched v3 decoder/authority masks.
Their frozen BASE validations `dbbf0f718a444797b2a8443a8785a734` /
`63b03cd72e0043ca9ae654dbccff4a42` remain physical negatives. All three pooled
BC seeds and seed-101 BC+PPO fail actual ROM in completed frozen validation;
training fit/changed weights therefore establish no successful learned climber.

Seed-202 BC+PPO `b9cb6fc529ab4fe2affdc171cafa15eb` writes four physical
negative episode summaries and an artifact-reported 26 optimizer calls, but is
hard-stopped BEFORE final counters/result. Its `policy.pt` is NOT a successful
final checkpoint and is not deployed or counted as confirmed sealed training.
Remaining BC+PPO seeds and PPO-from-scratch are unrun, not silently replaced.
No profile-channel ablation or blind learned matrix is claimed.

## Full-Route Quality

Successful BASE action phases only, excluding 2 s source, matched profile/world/
compiled XML/native clock and the SAME midpoint-velocity mechanical-work and
raw native finite-difference jerk definitions:

| Clock / Controller | Duration (s) | Absolute Work (J) | Max Joint RMS Raw Jerk (rad/s^3) | Raw Peak (rad/s^3) |
| --- | ---: | ---: | ---: | ---: |
| 2 ms frozen impedance | 45.852 | 200.824 | 951.031 | 78,331.209 |
| 2 ms motor hybrid | 44.932 | 202.994 | 1,668.458 | 197,759.327 |
| 1 ms frozen impedance | 45.846 | 200.771 | 1,583.636 | 151,749.120 |
| 1 ms motor hybrid | 44.955 | 201.700 | 1,835.242 | 310,028.587 |

Hybrid duration decreases 2.01% / 1.94%, work increases 1.08% / 0.46%, and raw
max-joint RMS jerk increases 75.44% / 15.89%. Raw peaks increase 152.47% /
104.30%. Consequently the hybrid is NOT selected as a smoother BASE replacement.
Different reference-seam protocols/producers remain explicit; this is not an
unchanged stopped-reference contract or a causal learning comparison. All
compared successes retain genuine native contact/loading/readiness guards.

The hybrid's common 50 ms filtered max-joint jerk RMS is 45.387 / 36.739
rad/s^3, but the earlier fresh frozen witnesses have no corresponding filtered
metric. The attempted fresh matched baseline was interrupted below, so the
15% filtered improvement target is UNRESOLVED, never inferred from smoothing
only one side. Raw impulses are retained. Known +5% absolute work is 231.977 /
232.745 J at 2/1 ms; no successful frozen +5% full route exists for an efficiency
ratio. Known-profile success does not certify natural-looking motion.

## Worker-Cap Stop

While a frozen baseline diagnostic and the seed-202 PPO worker were live, the
watchdog stopped on:
`Resource accounting unavailable; fail closed: Aggregate application-worker hard limit including descendants`.
The extra PID was NOT captured by the historical receipt. Source inspection
does find a defect consistent with this: collector worker pre/post validation
used `archived_git=True`, allowing a token-inheriting `git archive` descendant.
It is a cause hypothesis, not a claim to have identified the historical process.
That descendant is not retroactively exempted from the approved worker cap.

The fix keeps archived-Git proof in the launcher and uses hash/manifest/source
validation without child processes inside the worker. Future cap diagnostics
retain counted PID/PPID/start/command/group/affinity/token context. Limits and
the existing SQLite-only reconciliation are unchanged; tests require refusal to
clear this actual worker-cap halt. No heavy job tests the fix in this account.

PPO `b9cb6fc529ab4fe2affdc171cafa15eb` and baseline
`085ac4ee5889498e870681d81fdddc87` remain UNCERTAIN. Their full reserved runtime
(7,200 / 1,800 s), CPU bounds, artifact allowances, starts and count quotas stay
charged despite shorter observed cleanup durations. Original supervisor files
are immutable. The earlier SQLite reconciliation remains a separate preserved
history and does not authorize clearing a worker-cap stop.

## Audited Closeout

Read-only report: [`outputs/macro2-followup-v1-closeout-v1.json`](../../outputs/macro2-followup-v1-closeout-v1.json),
SHA256 `93bf853b7f8d2cabe8aef8e1bdfa62df35c12a4f8354e30f718c0a43e3d99dec`.
It verifies all 34 requests/producers, sealed artifact hashes, native/fatigue
receipts, retained upper charges, append-only SQLite reconciliation and original
supervisor bytes. It independently checks the 32 historical artifacts / 45
Macro 1 controller sources and proves all three ledger byte hashes unchanged.
It performs NO admission, cancellation, reconciliation, actor deserialization,
native/FK, fitting, render, GPU or installation. Checks remain enabled under `-O`.

| Quantity | Confirmed Sealed Actual | Retained Unknown Upper Bound | Charged Total |
| --- | ---: | ---: | ---: |
| Native starts/reservations | 28 | 6 | 34 / 160 |
| Native intervals | 447,130 | 217,000 | 664,130 / 3,000,000 |
| Optimizer calls | 48,024 | 12,800 | 60,824 / 100,000 |

Confirmed updates are 48,000 BC + 24 PPO. The unsealed seed-202 PPO's 26
artifact-reported calls are NOT added to sealed actuals, nor substituted for
its 800 upper charges. There are 34 attempts, seven training attempts, native
pools 21 diagnostic / eight training / five evaluation, zero open jobs, zero
render jobs and zero paid/GPU compute. Charged runtime is 24,533.58551824279 s
(6 h 48 min 53.586 s), including upper bounds, NOT all measured process runtime.
The conservative CPU bound is 49,067.171 s and artifact charge 4,792,737,021
bytes. Nominal remaining 61,866.414 s and all remaining pool capacity are
BLOCKED by the hard halt, not available for silent retries or a renamed account.

The new blind profile/world matrix, scratch PPO, remaining frozen PPO seeds,
ablations, matched filtered baseline and new demonstration exports are missing.
Existing v2 videos remain clearly labeled baseline / LF success / PPO failure;
no new +5% movie is claimed from a saved trajectory alone. Source fixes and
static auditing do not restore execution authority. Any future heavy continuation
needs explicit authorization bound to this closeout and repaired source, with
retained charges and an agreed complete remaining cycle, not per-run exceptions.

## Final Verification

The post-stop source fix passes 249 guarded owner/case/learning/collector/evaluator
checks with zero native/actor guard violations. Accounting/source tests pass
100 lightweight checks, including descendant enforcement and refusal to apply
SQLite reconciliation to this worker-cap halt. The closeout auditor separately
passes 29 synthetic byte/ledger tests normally AND under `-O`. These are 378
distinct selected nonphysical tests, not a complete repository regression run.
The auditor's byte-only checkpoint hashing tests run separately from the actor
I/O fence; no checkpoint is deserialized or evaluated by those tests.

A second exclusive `macro2-followup-v1-closeout-confirmation-v1.json` report has
the SAME SHA256 as the first. Ledger SHA256 values remain:

- Follow-up: `5797551717191edd976d9181ade31761b75e2b823cc391bf132ed65caed79bdd`.
- Closed active v2: `c2f62cf282c527b220223ccc1069d6b0ab257c9ba72c580181f41d7a389f8bd3`.
- Expired calendar account: `02c71cc85527c9546e970766501928642c0ec66ae0552790acf6136b6654828c`.
- Earlier closed Macro 1 journal: `7d71762f7a521e4b002c8b38fd20c3ce452f1e7a2cecc0b29ff17ba90f621185`.

The frozen functional worktree remains clean at `b20be17`; its physical controller
sources are not replaced by the motor-learning modules. Negative/success witnesses
remain at their recorded producers, not relabeled as executions of the final HEAD.

Recommended next decisions, only with new explicit heavy-execution authority:

1. Requalify the repaired no-helper worker path and predeclared concurrency on
   tiny supervised probes before a complete continuation. Keep every old charge
   and both uncertain attempts; do not repurpose the SQL-only reconciliation.
2. Address actual ROM robustness and request-space KL overshoot before scaling
   PPO. Do not lower actual physical gates or treat more iterations as evidence
   of learning benefit. Preserve matched BC/PPO initialization, masks and decoder.
3. Select one supported configuration family using validation and qualify its
   source/contact joins across the declared cases before a frozen held-out bank.
   Preserve the stronger frozen BASE motion-quality baseline and the distinct
   lower-capacity/+5% hybrid extensions until such a unified family exists.
4. Obtain matched native filtered-jerk measurements, inspect full saved motion,
   and export new literal-state demonstrations within the approved graphics
   budget. No filtered comparison, visual naturalness, blind generalization or
   dynamic climbing achievement follows from the current sparse recordings alone.
