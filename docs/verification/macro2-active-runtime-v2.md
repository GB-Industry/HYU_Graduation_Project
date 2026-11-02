# Macro 2 Active-Runtime Continuation

## Final Qualification

**Closed at twelve of twelve native starts. Macro 2's learned, natural,
capability-adaptive whole-route goal is NOT complete.** No heavy job remains
active, and no further native, training or rendering job may use this grant.
Unused active runtime does not restore the consumed episode allowance.

| Candidate | Verified outcome | Scope and limits |
| --- | --- | --- |
| Frozen reference impedance baseline | Fresh BASE 2 ms four-transfer success, 88.959 mm pelvis rise | Strongest qualified whole-route controller; not a learned controller |
| New motor-owner zero action | HOLD success at 2 ms and 1 ms | Stationary owner path only |
| Nonlearning hybrid teacher | LF success for BASE and known +5% limbs at 2 ms | One foot skill, fixed world, current-profile feedback; known regression, not blind generalization |
| Frozen offset BC | Failed loaded source recontact | Good in-sample reference fit does not qualify contact transitions |
| Masked BC-initialized PPO | Failed endpoint foot/friction/slip guard after 14 optimizer calls | On-policy training, not independent frozen evaluation; no RL advantage |

The supervisor/accounting tests now pass 19 lightweight checks, including the
post-cap zero-episode training/render denial and rejection of optimized Python
for assertion-based auditing. Nineteen baseline-verifier checks and a fresh
closeout rerun of the 45 guarded motor-owner checks also pass. These are not the
entire repository suite or new native qualification of untested skills. The chronological sections
below retain what was known before each attempt; the closeout sections at the
end give final results, metrics and coverage limits.

## New Authority

Starting commit: `998ba885c369b4cf4c4b467dd8205a84d9e11389`.
`configs/macro2_resume_authorization_v2.json` records the new user grant.
The expired authorization, its stop marker, original ledger and historical
evidence remain unchanged. This is a separate account, not a refund.

Hard cumulative limits: 86,400 seconds of actual supervised expensive-job
runtime; twelve native episode starts; at most two application workers; 4 GiB
aggregate CPU process-tree RSS; at most 10,800 seconds per job; no paid cost.
GPU physics migration is not authorized, and this dispatcher uses CPU only
with CUDA hidden. Every native reset/teacher/training start is conservatively
charged to the same twelve slots. Episode reservations never refund.

## Accounting Contract

`scripts/active_budget.py` owns a separate SQLite account under
`outputs/macro2-active-v2`. Reservations, launch intent, verified PID/start,
watchdog identity, completions, failures, cancellations and uncertainty persist.
Atomic transactions prevent over-reserving runtime or worker/episode slots.
Sources, authorization and producer identity bind each request before launch.

Known job usage is elapsed Linux boot-clock time from verified process start
through group termination and supervisor cleanup. In-process waiting counts.
Completed durations are frozen. Idle thinking, editing, documentation and tool
waiting without a supervised job never enter the runtime sum. Overlapping jobs
contribute their separate durations. Runtime caps reserve capacity while a job
is open; releasing the verified unused portion is not refunding consumed time.

An independent watchdog checks cumulative active groups' RSS and deadlines;
cleanup reserve is included inside each job cap. Worker startup waits for the
watchdog/parent proof and installs Linux's parent-death signal. A leader exiting
does not excuse surviving descendants. Crash recovery kills token-owned workers;
known starts charge through observed cleanup, and unknown exposure consumes a
conservative upper bound and blocks silent retries. Authorization changes,
unknown jobs, duplicate identities and unmatched worker proofs fail closed.

This is enforcement for trusted local worker programs, not a hostile-code
sandbox. Worker descendants must retain the owned token/group; no daemonization,
foreign actor loads or unaudited backend stepping is part of the protocol.

## Initial Tests

Fifteen lightweight supervisor tests pass, including real sleeping/forked child
probes for leader exit, launcher death, runtime timeout, aggregate RSS stop and
concurrent accounting. Synthetic tests verify idle-calendar invariance, frozen
completed durations, atomic reservations, no episode refunds and uncertain
recovery. These tests do not import application physics or train models.

The first real account job `758bca33e41e453db2859bee8fd92e98` is a guarded,
nonphysical motor-interface test: 39 checks pass with no guard violations and
zero native episodes/intervals. Verified active runtime is 2.33944 seconds;
aggregate sampled RSS peak is 242,495,488 bytes. This also exercises the new
worker/watchdog launch handshake. It does not qualify HOLD or climbing.

## Execution Gates

Use `scripts/run_macro2_resume.py`, never the expired dispatcher. Start with a
fresh frozen-impedance ascent and dense observational legacy command guide.
Such a guide is material for a teacher, not exact 50 Hz policy-action labels.
Then validate the new owner's HOLD at each clock and controlled motor/contact
behavior. Only successful execution of a teacher through the new action ABI
can supply its causal BC labels. Substantial learning remains conditional on
physical/interface gates, not on available wall budget.

Twelve native slots cannot support the previous large held-out grid. Allocate
adaptively within this one account and report actual coverage rather than
claiming a broad comparison from a few episodes. Do not count HOLD success as
ascent, known +5% challenges as blind holdouts, or a failed local planner as
global physical impossibility. Stop dependent learning if the executable owner
or teacher fails its physical gate; investigate without blindly spending slots.

## Fresh Execution

Job `8059b992173343c8aa76ef7b95ee9004` freshly reproduces the frozen 2 ms
four-transfer ascent: 23,926 native/fatigue intervals, 88.959371 mm pelvis rise,
exact boundaries and target contacts, zero physical validation problems and
50.656 mm minimum visible wall clearance. Its charged active runtime is
619.424 s. The observed dense command guide is not relabeled as policy actions.

Job `58e42ddb1afb4af9a8105abe8bcbfda3` is a negative HOLD probe: source succeeds,
then the legacy QualityMeter misses the new owner's control entry and rejects
the next command/interval boundary. Its 1,002 native/fatigue intervals still
match; no HOLD qualification is claimed. The 11.639 s runtime and episode slot
remain spent. The correction routes the owner's unchanged impedance function
through the existing tapped runtime entry; no physical threshold is changed.

The corrected HOLD jobs `9911d38b6b34488e925e28b2ddd59f19` (2 ms) and
`ed0dbfc7355a4fa495da9a32057a453c` (1 ms) pass source plus fresh 0.5 s HOLD:
1,251 / 2,501 native intervals with identical fatigue counts, valid observations,
and zero physical audit problems. Charged runtimes are 16.865 / 33.075 s.
These certify the tested stationary owner path, not a transfer or learned policy.

The next explicit task is `first_foot`: LF separation, named-target acquisition,
0.1 s support persistence, two seconds uninterrupted native loading and fresh
readiness. Its success flag cannot claim a full route. A dense-command guide
teacher fits a new constant rate request through the acceleration ramp at 50 Hz;
the native motor adapter remains authoritative. Optional cached **hinge torque**
feedforward is clearly labeled a nonlearning prior, never measured/injected
contact support. The provider is checked for bounded values and no state/history
mutation. Actual per-interval contact, fatigue, ROM/torque and speed guards remain.
Only its actual new execution can supply causal observation/action transitions.
The expanded guarded interface selection passes 42 checks before that experiment.

Teacher attempt `366afdb7772041ee907a5aa2f16789b1` is retained as a physical
negative: 4,964 native/fatigue intervals, actual LF separation but no landing.
At native time 9.928 s the stance right knee crosses its lower ROM boundary by
0.000417 rad, despite a legal approximately 0.699 rad knee reference. Root
posture drifts away from the reference run. The 397 causal transitions are
failed-teacher evidence, not successful imitation labels. No training follows.
Its 93.194 s and fifth episode slot stay spent.

The feedback revision replaces open-loop cached torque replay with current
native-pose support estimates, blending four/three-contact unloading and genuine
target-loading torque estimates. Actual contacts still determine support
validity; planned loads are not physical evidence. The rate action interface
does not invoke task-space IK or a whole-transfer reference planner. This is
an explicitly hybrid low-level controller, not proof that learned rates alone
stabilize the body. Forty-three guarded algebra/owner checks pass; physical
qualification of this correction remains required before dependent learning.

Attempt `a6d8dd9aff0d48e6b06615019f584578` removes the ROM/root runaway but is
still a negative: at 11.990 s an unintended stance-foot/future-hold contact
terminates the skill before landing. It has 5,995 exact native/fatigue intervals
and no scalar speed/ROM/motor audit violations. A nonintegrating scratch endpoint
reconstruction identifies `right_foot_geom` / `geom_right_foot_target`; its force
is a fresh reconstructed solve, not claimed historical applied-force evidence.
The sixth slot and 130.767 s remain spent; the data are not successful teaching.

The next teacher adds one damped Jacobian correction at each 50 Hz decision,
using guide WORLD tasks computed with the pinned baseline model and current
profile kinematics. This is not a local-search admission oracle and never writes
the native root or accepted history. Stance tasks correct tangential creep and
orientation while leaving nominal normal-direction leg push intact. Moving-foot
tasks track full pose; native motor bounds/contacts remain authoritative. All
guide input files are byte-pinned, and held-world targets do not scale with
morphology. Forty-four guarded checks pass, including scratch error reduction
without state/reference adoption. No dependent training has started.

Attempt `637dfc127a1d4ed9925931c22915508a` is also negative: applying feedback to
planted legs interferes with the nominal support-body extension. At 4.516 s the
left wrist exceeds ROM by 0.0000217 rad; all 2,258 native/fatigue intervals match.
The seventh slot and 46.744 s remain spent. The next correction applies local
world feedback ONLY to the actually separated moving limb, retaining the nominal
support-body push. It is no longer an all-foot pose correction. Tests still
require error reduction and unchanged native/reference state. Training remains
gated on a real successful skill, not these failed teacher trajectories.

Motor-event handoff retains 0.5 s actual readiness but does not assert the old
exactly stopped reference seam. Reference positions/rates are retained and the
terminal maximum reference speed is recorded; this protocol distinction must
remain explicit in comparisons. It does not waive actual contact, loading,
readiness, speed, ROM or actuator gates.

Attempt `2a9119e2b225416589d3301bb9570c90` keeps body pose/ROM bounded and
tracks the moving foot's reference world pose, but does not establish target
load before the stance foot touches the neighboring future hold. It is negative
at 11.986 s, with 5,993 exact native/fatigue intervals; 138.501 s and slot eight
remain spent. Offline FK shows the new moving foot almost exactly follows the
zero-force landing reference, while the original foot was physically compressed
under load. Waiting for >5 N support BEFORE requesting loading creates a control
bootstrap deadlock; accurate trajectory tracking alone is insufficient.

The loading revision separates low-force native TOUCHDOWN from actual SUPPORT.
After a real admissible target contact it ramps a requested support torque
estimate, while a bounded 0.4 mm reference pressure can initiate contact near the
landing endpoint. This changes a motor command, never native pose or contact
state. Success still requires measured >5 N support at both force epochs,
0.1 s acquisition, two seconds uninterrupted loading and actual readiness.
New TOUCHDOWN/NATIVE_SUPPORT/LOAD_COMPLETE events retain the measured evidence;
a unit counterexample proves that low-force contact does not grant acquisition.
Forty-five guarded checks pass. No failed teacher is promoted and no learner
has been trained while the movement gate is unresolved.

## Qualified Motor Skill And Learning Gate

Job `483b5f75b8a94b02933c26505744ce3f` completes the LF motor skill: source
separation 5.574 s, actual touchdown 10.522 s at 0.566 N, both-epoch support
above 5 N at 10.828 s, acquisition 10.928 s, and two seconds uninterrupted
loading plus actual readiness at 12.828 s. All 6,414 native/fatigue intervals
match; physical audit problems are empty. It uses 144.755 s and slot nine.
The actual 542 pre-action observation/request transitions are now legitimate
causal supervision. No sparse torque/action relabeling is used.

Movement duration is 10.828 s versus the frozen LF primitive's 11.556 s, but
the new event handoff retains a nonzero 0.06493 rad/s reference rather than the
legacy stopped-reference seam. Actual readiness and stricter continuous >5 N
loading still hold. The difference is **not evidence of learning benefit,
whole-route speedup or naturalness**; this successful controller is nonlearning.

`configs/macro2_resume_learning_protocol_v2.json` preregisters the remaining
three native slots before training: BASE BC validation, one continuous BASE
BC-initialized PPO collection, then the known +5% regression with the strongest
qualified candidate selected only from BASE evidence. This is not the old broad
held-out grid and the known regression is not blind. No thirteenth native start
is permitted, even if much of the 24-hour compute budget remains.

The CPU policy learns 25 residual rate requests over cached guide velocities.
No teacher Jacobian is called for learned action selection. Its tanh-Gaussian
request density is separate from full-rate clipping/native projection. BC uses
actual executed requests transformed into residual coordinates; temporal blocks
are imitation-fit diagnostics only. Physical unit scaling and training-only
normalization mask unvaried channels rather than extrapolating random weights;
one-profile data cannot establish learned capability-channel conditioning.

The PPO pilot uses actual-duration discount and lambda, checks old log-probability
replay and finite gradients, and continues one native episode without autoreset
or physics/reference resets between updates. Optimizer calls are charged before
execution. Final checkpoint evaluation is distinct from on-policy collection;
training return is not an independent frozen-policy test. Checkpoint/result file
hashes are now recorded at supervisor completion for new jobs, without changing
earlier ledger records. Forty-five guarded owner checks remain passing; neural
training and native policy performance are still pending at this source freeze.

## Offline BC Pilot

Job `7dc8d8e165ab474c8ca147bfb6a63672` completes 4,000 real Adam calls with
zero native episodes/steps, using only the qualified causal teacher. Raw residual
MSE decreases from 0.0028340 to 0.0013319; the temporal diagnostic selects update
301, not necessarily the last optimizer state. Checkpoint save/load predictions
match exactly. Active runtime is 16.995 s, peak RSS 963,919,872 bytes. This is
imitation evidence only, not native policy success or capability generalization.

The next offline fit addresses a concrete identifiability issue before spending
a native validation slot: under the fixed acceleration ramp, many distinct
requests produce the same issued reference path. For example, from zero rate
over 20 ms, all positive requests above 0.08 normalized saturate the same
acceleration ramp. The conservative set-valued loss retains the ACTUAL labels
but accepts only request intervals proven equivalent under that ramp; it never
relabels unexecuted torques/actions as historical requests. One-decision
reference replay must reproduce the recorded teacher knots before deployment.
All teacher rows are used for this in-sample effect fit; temporal block scores
are explicitly no longer independent validation, and never physical holdouts.
No native policy test has informed this revision. All optimizer calls and runtime
remain in the same account; the first checkpoint/negative fitting evidence stay.

Effect-fit job `3dba946b1a6e4f858bfa3625d88a0f21` completes another 4,000
optimizer calls in 29.444 s without native steps. Approximately 1.085% of request
coordinates have a conservative equivalent interval. Recorded teacher reference
replay matches EXACTLY (0 rad error). Cloned one-decision reference error RMS is
0.0000666 rad, worst 0.000459 rad; this remains a reference-math diagnostic,
not a physical rollout. The physical validation slot has not been used yet.

A further offline robustness hypothesis perturbs ONLY controller reference
position/rate around the actual observations and queries a bounded constant
rate aimed at the recorded next reference. These are explicitly UNEXECUTED
model-generated requests, not actual teacher actions or successful trajectories.
They carry no synthetic rewards/outcomes and do not supervise the value model.
Incoming histories are screened by the deterministic motor bounds. Actual
teacher rows remain separately counted and dominate by weighting; checkpoint
selection uses actual-row effect error. This addresses closed-loop reference
drift before the single native BC test, without pretending to add physical
profiles or environmental holdout data.

The first augmented fit `86bfc9f448544fc58c422aa82c0c8119` fails before ANY
optimizer/native step because the actual-return vector was incorrectly sized
to include model queries. Its 11.370 s stays charged. The correction sizes GAE
only to the 542 actual transitions, with a separate zero value-loss mask for
unexecuted queries. No synthetic return is used as a real training outcome.

The corrected augmented job `f760d2bf62af4e058e3918d1e1da68fc` executes 8,000
optimizer calls in 48.474 s, with 542 actual rows and 4,336 explicitly model-only
queries. Its actual one-decision reference replay gets WORSE (0.000154 rad RMS),
so it is not selected for native deployment. Counterfactual augmentation is not
assumed beneficial merely because it increased dataset size.

The next representation clones observed NEXT-ISSUED motor-reference offsets
instead of velocity-request residuals. A bounded +/-0.05 rad learned offset is
decoded through the same held-rate fitter and native motor adapter. These are
effect targets derived from actual low-level commands, not claimed historical
offset requests. The decoded reference anchor prevents small rate biases from
accumulating open-loop. No teacher Jacobian is used during learned deployment.
The censored last partial action retains its real return but does not supervise
a full-window reference target. Native state is never assigned by this decoder;
the first native policy-validation slot is still unused at this revision.

Offset-fit job `2f9eac7481b1476791daae43b8a364c1` completes 8,000 optimizer
calls in 40.287 s. Normalized offset MSE decreases from 0.00044596 to 0.000000698;
teacher reference replay remains exact. It is selected without physical-test
feedback. Native BC validation `0eefd27a4de4488caacdd933284b1213` then FAILS:
premature LF separation at 5.386 s is followed by actual loaded source recontact
at 5.564 s. The 2,782 native/fatigue intervals match and no scalar limits are
waived; 59.022 s and slot ten remain spent. In-sample accuracy is not sufficient
for a stable hybrid contact transition.

The preregistered amendment `macro2_resume_learning_amendment_v3.json` narrows
learned authority to the six actual LF swing/landing motors. Qualified nominal
source/support-body control stays nonlearning. Learned authority ramps C2 from
0.1 to 0.3 native seconds after measured separation, avoiding a discontinuous
handoff near the 0.2 mm source-clearance threshold. Contact semantics are NOT
changed; no source recontact is allowed. The PPO request likelihood includes
only active dimensions; inactive source decisions still train value but cannot
introduce actor gradient through an ignored command.

Slot eleven will collect one on-policy episode of this amended hybrid. Masking
and PPO are confounded relative to ungated BC, so any success cannot establish
a causal PPO gain. Slot twelve remains a known-regression evaluation candidate
selected only from BASE results, or the qualified nonlearning fallback. Broad
blind holdouts and an independent masked-BC ablation do not fit the remaining
native allowance. The frozen full-ascent baseline remains preserved.

## On-Policy Result And Final Selection

PPO job `d308a0b67e8d45c7800181ded3589ab8` completes 14 actual Adam calls from
405 on-policy decisions in one uninterrupted native episode. All 5,048 native
intervals have exact fatigue callbacks. Replay errors are <=0.000504 log units,
sampled KL reaches 0.02026 and stops further updates. Actor parameters change;
active-output RMS change is 0.0001332. No autorestart or physical-state reset
fills the buffer. Source separation now matches the teacher at 5.574 s.

The task nevertheless FAILS at 10.096 s on an actual LF endpoint foot/friction/
slip guard, before qualified landing. Runtime 113.737 s and slot eleven remain
spent. Numerical PPO operation and changed weights do not qualify the policy.
No RL superiority, learned capability adaptation or naturalness is established.
Per the pre-final selection rule, the last known +5% case uses the qualified
NONLEARNING teacher fallback, not this unsuccessful learned checkpoint.

Publication exports are supervised zero-episode jobs from literal saved states.
Integration/actor guards and encoder/probe child restrictions remain enabled.
Graphics VRAM is checked for availability and monitored against a conservative
5 GiB TOTAL-device ceiling (including other graphics users); CPU process-tree
RSS includes supervisor/watchdog helper children. Graphics export is not GPU
physics migration or learner GPU execution. Historical input bytes are pinned;
negative clips remain explicitly negative recordings, never demonstrations of
task success. Preparation/calendar idle time still never enters active runtime.

Exports `94599915e803499c869dacf1c60d4e34` (fresh full baseline rear),
`bbf43612e0244aa6bfc5530fe59bfc7a` (qualified new LF teacher rear), and
`19eb0ad524f24d2a970f0ce6c21ab493` (FAILED PPO side) pass literal-state/timing
checks with zero native steps. Active runtimes are 11.976 / 3.825 / 4.049 s.
Conservative total-device VRAM peaks are <=1,239,416,832 bytes, well below 5 GiB;
these are display graphics, not physics migration or GPU learning.

Before the final known +5% test, nonphysical source construction confirms
different actual source joint angles (wrists approximately -0.854 rad, knees
0.971 rad), not a renamed BASE profile. The fallback preserves these admitted
source angles and uses guide deltas with current-profile support feedback and
moving-limb kinematics, keeping world holds fixed. A declared 2 mm commanded
source-clearance floor after actual separation prevents asking a newly free
foot to return to the source plane during a shifted event transition. It is a
reference command only, not physical separation/support credit. The new-profile
branch remains experimental until that last native result; no blind-case claim
or learned capability attribution is permitted.

## Known Morphology Result

Final native job `199e2d542cbe46348bca6416d4dfa2bc` succeeds on the known +5%
limb-length LF case with the NONLEARNING fallback. Actual source separation is
at 5.586 s with zero applied source contacts and a 0.204973 mm fresh gap.
Touchdown at 10.536 s has only 0.523 N endpoint load and grants no support credit.
Both-epoch >5 N support starts at 10.846 s (5.025 / 5.030 N), acquisition at
10.946 s, and load completion plus actual readiness at 12.846 s after two
uninterrupted native seconds. All 6,423 native/fatigue intervals match; physical
problems are empty. Charged runtime is 159.543 s, consuming slot twelve.

The final actual readiness sample reports 2 s duration, root linear/angular
speed 0.002037 m/s / 0.002853 rad/s, and maximum hinge speed 0.002940 rad/s.
The result SHA256 is
`352ab5d47c987220fbcc6f30aa995eca2c6cadc7e9ba7fbd637eae86957a23fd`.
Its literal `model.xml` / `trajectory.npz` hashes and static world geometry
match their recorded identities; BASE and longer models retain identical
world-attached hold geometry. The admitted source posture and body geometry
really differ. The 2 mm clearance floor is a declared motor-reference change,
not a relaxation of the unchanged measured 0.2 mm separation gate.

This repairs one known negative with source-aligned guide deltas, current-profile
kinematics and support/loading feedback. It is NOT a learned adaptation result,
a full +5% ascent or a blind test. No +5% video was exported after slot twelve.

## Recorded Quality

The closeout auditor reads native action-phase metrics without re-simulating.
"Action duration" excludes the initial 2 s source hold and includes native
loading/readiness before the final handoff. Work is the sum over joints of
absolute mechanical actuator work. Jerk is actual hinge acceleration's native
finite difference, not the reference-rate constraint or a visual rating.

| Case and scope | Action duration (s) | Absolute work (J) | Maximum joint RMS raw jerk (rad/s^3) | Maximum joint RMS filtered jerk (rad/s^3) |
| --- | ---: | ---: | ---: | ---: |
| Frozen BASE, all four transfers | 45.852 | 200.824 | 951.031 | Not available from equivalent saved interval rows |
| Nonlearning BASE, LF only | 10.828 | 54.425 | 119.923 | 7.880 |
| Nonlearning known +5%, LF only | 10.846 | 63.350 | 126.117 | 9.359 |
| BC, FAILED prefix | 3.564 | 35.259 | 899.696 | 38.928 |
| BC+PPO, FAILED prefix | 8.096 | 68.918 | 141.991 | 20.439 |

The added filtered diagnostic uses a 50 ms exponential acceleration filter and
then a 2 ms derivative, initialized to zero at action start. It covers every
saved successful action interval (5,414 / 5,423); the BC / PPO failure traces
omit the last failed frame (1,781 of 1,782 / 4,047 of 4,048), while raw physical
metrics retain it. This is a post-hoc diagnostic, not a preregistered acceptance
criterion. Raw jerk peaks for BASE / longer LF remain 2,787.857 / 2,312.939
rad/s^3; filtering does not erase those physical measurements.

Full-route and LF-only metrics are different workloads; failed prefixes are not
successful energy or smoothness comparisons. The BASE LF duration differs from
the frozen 11.556 s primitive under a different reference handoff seam, as noted
above. No matched first-foot work/jerk advantage or learned speedup is claimed.
Inspection of the existing BASE LF first/final PNGs confirms visible whole-body
framing and the changed left-foot placement, not continuous visual naturalness,
force reconstruction or a completed human-motion assessment.

## Resource Closeout

| Quantity | Audited usage / limit |
| --- | --- |
| Native starts, including failures | 12 / 12; no refunds |
| Supervised jobs | 28 closed, zero active or uncertain |
| Aggregate active runtime | 1,754.4822809025645 / 86,400 s (29 min 14.482 s) |
| Unused runtime | 84,645.51771909744 s; unavailable for further heavy work after native cap |
| Native intervals / fatigue callbacks | 68,557 / 68,557 |
| Actual policy decisions | 3,245 |
| Optimizer calls | 24,014: 24,000 BC + 14 PPO |
| Highest sampled aggregate CPU-tree RSS | 1,041,203,200 / 4,294,967,296 bytes |
| Highest sampled total-device graphics VRAM | 1,239,416,832 / 5,368,709,120 bytes |
| Longest actual job | Fresh baseline, 619.424 s; every job within its reservation and 10,800 s ceiling |
| Paid cost / learner GPU jobs / GPU physics jobs | $0 / 0 / 0 |

The 28 jobs comprise eight guarded checks, twelve native attempts (six teachers,
five evaluations and one PPO collection), five offline BC attempts (one fails
before updating), and three offline graphics exports. A normal process exit is
not a physical success; negative task receipts remain negative. Peak resource
figures are watchdog samples, not continuous hardware peak measurements. No
recorded hard-limit violation occurred. Lightweight closeout tests/auditing,
editing and idle calendar time are outside expensive-job hours as authorized.

Final supervisor hardening binds the real grant to its canonical account and
worktree and compares worker requests to their atomic persisted reservations.
Synthetic test accounts cannot dispatch expensive kinds or use native stepping.
Reaching the native ceiling also rejects zero-episode training and rendering,
not only a thirteenth rollout. The auditor tests those three denials against the
actual canonical account without creating a job/directory or changing a ledger
byte. Thus runtime remaining alone cannot silently extend this cycle.

## Throughput And Runtime

Recorded native counts divided by each job's verified active runtime give the
following end-to-end rates; this calculation runs no additional physics:

| Job | Native intervals / active second | Simulated seconds / active second |
| --- | ---: | ---: |
| Fresh frozen four-transfer BASE | 38.626 | 0.0773 |
| Qualified BASE hybrid LF | 44.309 | 0.0886 |
| Failed on-policy PPO LF | 44.383 | 0.0888 |
| Qualified known-longer hybrid LF | 40.259 | 0.0805 |

These rates include startup, source hold, control, native contact/fatigue audits,
recording and cleanup; PPO also includes its optimizer work. Different workloads
are not a controlled speed comparison. The current owner has no completed
component-time breakdown or MJWarp/MJX-Warp parity/throughput benchmark. The
historical raw-step timing in the architecture plan is not such a benchmark.
GPU migration is therefore not selected as an evidence-supported optimization.

The read-only runtime is Python 3.12.13, MuJoCo 3.14.0, NumPy 2.5.3,
Gymnasium 1.4.0, Torch 2.10.0+cpu, psutil 7.2.2, imageio 2.38.0 and
imageio-ffmpeg 0.6.0. `requirements-ppo.in` / `requirements-ppo.lock` pin the
CPU learning/native/render stack; no environment installation was done during
closeout. Exact experiment sources are the per-job `request.json` producer Git
commit and its full inventory, NOT a claim that every old receipt was produced
by the current HEAD. Guide/dataset/checkpoint identities are recorded alongside
those requests. Physical replay would require a newly approved account; offline
auditing and literal-state display are not dynamics restarts or policy tests.

## Closeout Audit

`scripts/audit_macro2_active_v2.py` verifies historical artifact/controller pins,
the expired authority/stop/proposal/supervisor/report against `998ba88`, every
request's reservation fields, non-check producer Git snapshots, completed output
hashes, native recording payload/XML/trajectory hashes, count quotas and actual
resource totals. Nonintegrating static kinematics checks the fixed world across
the BASE/longer models. Native integration and actor imports are guarded; no
checkpoint evaluation or training is performed. The canonical admission probes
leave the ledger and job directories unchanged.

The final exclusive local report is
[`outputs/macro2-active-v2-closeout-v2.json`](../../outputs/macro2-active-v2-closeout-v2.json),
SHA256 `7b71f5f901506891d125918592c20350521630ac0712fecd4652fa3c0e86b57c`.
Its ledger SHA256 is
`c2f62cf282c527b220223ccc1069d6b0ab257c9ba72c580181f41d7a389f8bd3`.
The earlier v1 audit remains as a narrower historical report; v2 adds native
recording hashes, per-job quota/cap checks and zero-episode post-cap denials.
Ignored local output bundles must be present to reproduce either artifact audit.
A fresh `outputs/macro2-active-v2-closeout-confirmation-v1.json` audit produces
the identical report SHA256 without changing the ledger. Optimized Python
(`-O` / `PYTHONOPTIMIZE`) is explicitly rejected before evidence access so that
disabled assertions cannot produce an apparent audit pass.

Lightweight verification commands, with the read-only Stage6 Python environment:

```bash
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl TMPDIR=/tmp/opencode
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/bin/python
"$PY" -B -m unittest tests.test_active_budget tests.test_macro2_baseline -v
"$PY" -B -c 'from scripts.run_macro2_resume import tests; result=tests(); assert result["complete"], result'
"$PY" -B scripts/audit_macro2_active_v2.py --output outputs/macro2-active-v2-closeout-v2.json
```

The combined budget/baseline-verifier tests pass 38/38; the separately guarded
motor-contract tests pass 45/45 with no failures, errors, skips or guard
violations. The audit command
passed with no native/actor guard violations and wrote the report above;
rerunning it requires a NEW output
filename because existing reports are never overwritten. The historical frozen
worktree remains clean at `b20be17585041e6558db4be42f48ad0c7bb8a925`.
The older closed Macro 1 ledger independently retains SHA256
`7d71762f7a521e4b002c8b38fd20c3ce452f1e7a2cecc0b29ff17ba90f621185`.

## Remaining Limits

There is no scratch-PPO comparison, independent frozen PPO BASE evaluation,
matched masked-BC-only native ablation, broad blind profile/environment matrix,
learned hand/right-foot skill, new 1 ms moving-skill qualification or new-owner
whole-route success. Masking and PPO changes are confounded; one-profile constant
channels were masked, so learned capability conditioning is unproven. Historical
full regression is not a fresh full-suite result for this branch.

The evidence supports keeping frozen impedance as the whole-route baseline and
retaining the nonlearning hybrid as a qualified, limited LF extension. It does
not support deploying either learned checkpoint as a successful climber. Further
heavy development needs separate explicit authority, not a renamed account or
reuse of the expired grant. This closeout changes no physical success threshold
and promotes no negative recording into success.

The [follow-up resource proposal](../superpowers/plans/2026-11-02-macro2-followup-resource-proposal.md)
defines one complete CPU-first cycle with explicit attempt, time, hardware and
cost ceilings and protected independent evaluation capacity. It is unapproved;
the renewed mission permits this planning/local commit, not a numeric budget
reset. No new experiment or new ledger was started for that proposal.
