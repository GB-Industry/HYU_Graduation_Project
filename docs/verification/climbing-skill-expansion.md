# Milestone 6B3 Climbing Skill Expansion

## Current Status

**PARTIAL, with the authorized recovery finished, not a completed climbing milestone.** The original bounded foot-reference expansion
has a three-transfer C witness at 2 ms and a mirrored D witness at 2 ms. Its 1 ms
C confirmation fails physically. Three longer v1 sequences fail after the same
one-transfer prefix. No full six/eight-transfer climb or profile adaptation is
demonstrated. Recovery exercised the staged right-foot request five times, with
**zero successful foot transfers**. Three D attempts recontact their source; two B
attempts stop at support-reference capacity limits. The longer fixture is rejected
before integration because added ledges intersect both shins. Of eight recovery
dispatches, six have complete records and two remain incomplete; no job was retried.
Frozen-policy evaluation is **UNRUN**. Full current-source regression is **not green**;
its twelve affected methods separately pass in fresh processes.

Offline snapshot: 2026-10-19. Source/scripts/tests stayed unchanged during full regression.
Its original report is preserved; separate focused results do not replace it.

## Isolation And Contract

Worktree: `/home/yuchan/Desktop/project/boulder_prototype-skill-adaptation`.
Branch: `feat/climbing-skill-profile-adaptation`; baseline: `fb445e9d38bd896fdb76ea3e7ca25994b70cc532`.
Related historical interpretation: [adaptive-strategy-validation.md](adaptive-strategy-validation.md).

| Commit | Implementation, Not A Completion Certificate |
| --- | --- |
| `52b71bc6b7b3d1a8c7625d5e9360167fce04164d` | Bounded foot references, independent continuous native session, diagnostic runner and sparse renderer |
| `28ef08c92dbd15476bd6efee55107f65c5487f64` | Registered long climbs, fixed-environment capability controls and frozen-policy comparison |
| `eb892f5314e7952ec525b713f98685b89bf1281c` | Optional staged separation, vertically separated upper ledges, request parity and current-source test harness |

Frozen manifests, not today's checkout or a filename, identify executed producers.
Runtime is the read-only `boulder_prototype-stage6/.venv/bin/python`, Python 3.12.13,
MuJoCo 3.14.0, NumPy 2.5.3, Gymnasium 1.4.0, Torch 2.10.0+cpu and SB3/sb3-contrib 2.9.0.
`PYTHONPATH` resolves this active worktree's `src` and root, not historical sources.

The original nine-hold Gym ABI stays schema 2: fourteen observation fields,
flattened size 402 and 37 actions (4 x 9 + WAIT). The separate thirteen-hold fixture
would require 53 choices; old checkpoint indices/masks are not remapped onto it.
`NativeClimbingSession` is independent of Gym termination, initializes once and
has no reset. Each move continues the same model/data/manager, integration state,
fatigue and exact incoming reference; failed sessions stop rather than repair.

Stock remains the default. Bounded selection uses scratch-only ordered local guides,
not feasibility labels or native state adoption. Physics/contact gates, free-root
nonactuation, force restrictions, motor/ROM/friction limits, readiness and fatigue
ownership are unchanged. V2 changes the opt-in path/added geometry, not those gates.
No new native-policy training or historical checkpoint update was performed. Regression
includes synthetic optimizer tests, not a new climbing-policy training campaign.

## V1 Reference Diagnosis

`outputs/skill-diagnostics-v1/results.json` is complete for two jobs. C is RH upper ->
LH upper -> LF step; stock C completes both hands, then rejects foot preparation as
`REACH_INFEASIBLE`: iteration budget exhausted, no contact admission and **zero native
intervals for that rejected foot request**. The hand prefix consumed 7109 action
intervals. This is local failure, not global impossibility or low grip (nominal 850 N).

The bounded selector tries `stock`, `stock_lateral_half_rise`, `stock_lateral_no_rise`,
`half_lateral_no_rise`, `no_translation`, `small_down`, stopping at the first pass.
It retains stock root orientation/waist and shrinks translations. Assessment uses
4 s / 81 scratch samples, original contact/ROM/capacity and three-/four-contact
support estimates. Static admission is not dynamic success.

In the C2 record, stock fails at preparation sample index 48, requested/solved root
height 1.2551155907608331 m, with `active_rom_limits=[]`. Foot tracking residuals
are 0.039887/0.130254 mm, while canonical offsets are 40.244052/40.219199 mm;
these are different residuals, not proof of a 40 mm tracking miss or active ROM bound.
`stock_lateral_half_rise` admits all 81 samples and genuinely executes **3/3** transfers
with final physical contacts/readiness. It is a bounded local fix.

## Recorded Outcomes

Raw sources: v1 `results.json` and `jobs/<id>/result.json` in the two output directories.
All eight records have `complete=true`, `error=null`, valid settled sources. The physical
study remains `complete=false`: six of seventeen completed; eleven unattempted jobs
were retired, not failures. Source is 2 s per row; source/action/total are native intervals,
total equals fatigue updates. Rise is settled-source to endpoint.

| V1 Job | dt ms | Successful Prefix | Status | Action s | Source / Action / Total | Pelvis / COM Rise mm |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| `C-stock-2ms` | 2 | 2/3 | REACH_INFEASIBLE | 14.218 | 1000 / 7109 / 8109 | 78.991656 / 69.911364 |
| `C-bounded-2ms` | 2 | 3/3 | SUCCESS | 26.722 | 1000 / 13361 / 14361 | 88.757080 / 82.854022 |
| `A-stock-preservation` | 2 | 3/3 | SUCCESS | 26.808 | 1000 / 13404 / 14404 | 88.550935 / 83.505828 |
| `D-bounded-mirror` | 2 | 3/3 | SUCCESS | 26.722 | 1000 / 13361 / 14361 | 88.757080 / 82.854022 |
| `C-bounded-1ms` | 1 | 2/3 | CONTACT_LOSS | 18.827 | 2000 / 18827 / 20827 | 93.120344 / 80.948073 |
| `six-foot-first` | 2 | 1/6 | CONTACT_LOSS | 12.704 | 1000 / 6352 / 7352 | 66.360496 / 63.818068 |
| `six-hand-first` | 2 | 1/6 | CONTACT_LOSS | 12.704 | 1000 / 6352 / 7352 | 66.360496 / 63.818068 |
| `eight-foot-first` | 2 | 1/8 | CONTACT_LOSS | 12.704 | 1000 / 6352 / 7352 | 66.360496 / 63.818068 |

A is RH -> LF -> LH; D mirrors C as LH -> RH -> RF. Both bounded C2/D2 select
`stock_lateral_half_rise`. Successful endpoints match declared contacts, exceed
70 mm rise and sustain readiness for 0.5 s (stored duration 0.4999999999997229 s).
Long jobs attempt two moves, not six/eight; later orderings never execute. All saved
boundary equality/query/owner audits are true, including failed moves. Positive rise
alone is not a goal; all four contact-loss endpoints are invalid.

## Exact Failure Guards

C1 passes the same half-rise selector, then fails in foot LIFT after 4613 foot
intervals / 4.613 s, absolute time 20.82700000000247 s. Separation at
20.822000000002465 s is followed by source recontact:
`guard_failure.force_epoch=fresh_endpoint_solve`, unintended pair
`[geom_left_foot, left_foot_geom]`, one source contact, 0.3603069715913573 N,
not supporting. Speed 0.001861757837478634 m/s is below the unchanged 0.01 m/s slip
gate. This is **post-release source bounce**, not stance-foot slip, grip rupture or
atomic preflight failure. Tracking error is 0.428263 mm.

All three long jobs fail in the shared LF LIFT after 2796 foot intervals / 5.592 s,
at 14.70400000000158 s absolute time. The same fresh-endpoint guard records
`[geom_foot_target_2, left_foot_geom]`: unintended upper-ledge contact, 39.07534068958925 N,
`admissible=false`, friction utilization 1.0, and tangential speed
0.09077656122879792 m/s > 0.01 m/s. The source has zero contacts. The remaining RF
has 696.3080047240704 N compression and 0.004979357221373113 m/s speed, without slip.
These are early collision failures, not completed climbs or global route negatives.

The actual foot site is not the shoe center: local site `(0,.09,-.025)` m,
collider center `(0,.035,-.018)` m, half-extents `(.04,.095,.018)` m. Center minus
site is `(0,-.055,.007)` m. V1's ideal flat-box forward gap was only 16.4 mm.
At the long failure, actual site y=-0.2446980086691111 m versus desired
y=-0.31631152241497884 m, about 71.614 mm drift; full tracking error is 74.637162 mm.
Pitch and site/collider offsets invalidate treating that flat gap as path clearance.
Motor-reference shaping stays bounded at 0.5 rad/s and 2 rad/s^2: desired Cartesian
motion is not actual shoe motion. This motivates fixes, not single-parameter causation.

## Physical Readouts

Action-only raw-JSON reductions: summed per-joint absolute work, minimum attached-hand
applied margin, maximum utilization/hinge speed. Long prefixes are identical, not goals.

| V1 Job | Absolute Work J | Min Margin N | Peak Hand Utilization | Peak Hinge rad/s | Applied-Foot Samples / Action Intervals |
| --- | ---: | ---: | ---: | ---: | --- |
| C stock 2 ms | 84.179224 | 760.202782 | 0.105347 | 0.410143 | 0 / 7109 |
| C bounded 2 ms | 119.982357 | 742.437735 | 0.125333 | 0.525735 | 6252 / 13361 |
| A stock 2 ms | 135.134466 | 742.110984 | 0.126191 | 0.519141 | 6295 / 13404 |
| D bounded 2 ms | 119.982357 | 742.437735 | 0.125333 | 0.525735 | 6252 / 13361 |
| C bounded 1 ms | 97.804455 | 753.581626 | 0.112601 | 0.383052 | 4613 / 18827 |
| Each long prefix | 76.411843 | 752.601333 | 0.114212 | 0.499145 | 2796 / 6352 |

C2 root linear RMS/max is 0.012498800/0.042275408 m/s; generalized angular RMS/max
is 0.022564073/0.069160783 rad/s. Peak FD hinge acceleration/jerk is
160.180024 rad/s^2 / 118914.114225 rad/s^3; C1 peaks are 168.041232 / 168696.694334.
The 0.5 rad/s shaping limit bounds references, not measured hinge speed. Work is torque
times midpoint hinge velocity, not metabolic energy; cheap failures do not outrank goals.

All eight action summaries have zero requested clipping, applied at-limit flags,
external/root actuator force and warnings. Fresh endpoint required-stance coverage is
100%, excluding the moving foot for its whole primitive; it cannot override that foot's
terminal guard. Applied-foot coverage is incomplete; applied source-foot data unavailable.
Detached hands are not healthy attached samples. Raw queries are not native intervals;
v2 counts are unknown. Large contact transients preclude a naturalness claim.

## V2 Revision Scope

`eb892f5` appends optional `separation_m/separation_s`, disabled at zero by default.
Bounded Gym and NativeClimbingSession requests now match: lift 3.0 s total,
10 mm vertical minimum-jerk separation over 0.3 s with orientation held, then
2.7 s remaining ascent/pitch toward -0.25 rad. Lift height is target rise + 20 mm
(102 mm first tier). Stock retains its original 1.5 s lift; invalid/nonintegral staging
rejects before integration. Path tests do not certify actual motion without bounce.

The v2 bank adds four fixed-world holds at common 0.18 m hand/foot first-to-second-tier
pitch, independent of profile. Upper feet return to original columns; the original nine
holds, source and humanoid mechanics stay unchanged. The ideal full-box sweep over
[-0.25,0] rad accounts for actual site offsets: roof 61.33340443094456 mm above the site,
ideal lift gap 27.666595569055437 mm (about 61.333/27.667 mm). These are analytic bounds,
**NOT native clearance, whole-body/wall or climb-success certification**.

A subsequent orchestration review found that the eight-transfer release condition was
prose-only. The runner now validates explicit `requires_success` dependencies and waits
for all three prerequisite records to have verified completion and literal physical
success. Failed or unattempted prerequisites leave that job unattempted, including when
`--jobs` is omitted. Cycles, self-dependencies and undeclared IDs are rejected. This
post-regression runner/config repair invalidates the interrupted plan; its original
inputs remain in the manifest and commit `eb892f5`, and no old job may resume.

## Unrun Policy Work

The complete six-case B/D reference set is unavailable: recovery now provides five
completed negative controls, but `cap-strong-B` remains interrupted without a result.
All use the same short scene and L=1/R=0.3 qualities, varying only grip/endurance:

| Case | Grip N | Fatigue / Recovery s^-1 | Scientific Scope |
| --- | ---: | --- | --- |
| strong | 850 | 0.01 / 0.05 | Training-bank control |
| weak | 425 | 0.05 / 0.10 | Training-bank control |
| low | 382.5 | 0.05 / 0.02 | Limited extrapolation |

`evaluate_skill_policies.py`: BC/PPO x stock/bounded x three cases, 12 deterministic
episodes, seed 9701, original 12-action/120-second horizon. It needs six complete current
references, including valid failures, not a complete long study. Fixed B/D and quality-only
B reuse references, not new rule episodes. The legacy `held_out` marker does not make
strong/weak held-out tests. Its 16 synthetic unit tests are **not policy results**.
No confidence-based feasibility, library benefit, crossover or adaptation is established.

## Interruption And Budget

The main execution mistakenly used a **120000 ms tool timeout** for the CLI request
selecting `C-bounded-1ms C-bounded-2ms six-foot-first`. At 120 s the parent and both
C workers were killed before results. Timing is from the owner's execution record,
not a recovered elapsed-time certificate. Artifacts confirm only C1/C2 dispatch/attempt
receipts; `six-foot-first` was **never dispatched**.

V2 has no `results.json`, neither C job has `result.json`, and `execution.lock`
remains stale. The ledger is preserved literally: `wall_reserved_s=10000.0`,
`wall_spent_s=0.0`, both states `dispatched`. Zero written spend is not a refund.
Conservatively the **entire 10000 s reservation is spent**, not measured runtime.
**NEVER delete the lock, reset/edit the ledger or retry these dispatched jobs.**

| Work / Limit | Cost Or Count | Interpretation |
| --- | ---: | --- |
| Separate v1 diagnostic phase | 290.0929189561866 s | Two complete episodes; separate 3600 s ceiling |
| Previous v1 physical phase | 644.4394998778589 s | Six complete episodes; study incomplete |
| Interrupted v2 reservation | 10000.0000 s | Full conservative charge; no confirmed outcomes |
| Cumulative physical charge | 10644.4395 / 10800 s | Only 155.5605 s arithmetic headroom; not a recovery authorization |
| Core attempts | 8 complete v1 + 2 unconfirmed v2 = 10 | Not ten physical failures; v1 has three goals, one local rejection, four contact losses |
| Overall core cap | 19 attempts | Numerical slots alone do not authorize more work |
| V2 registered / attempted | 11 / 2 | Nine unattempted, including long jobs, six B/D references and negative control |
| Later recovery authorization | Eight new jobs / one hour | Explicitly approved by the user; results below |

The user subsequently approved exactly eight remaining jobs within one additional
wall-hour, including collection/publication. This does not refund the table's earlier
costs or permit retrying interrupted diagnostics. The original v2 study stays preserved
and nonresumable. No ninth recovery job or additional resources were requested.

## Authorized Recovery

The shared clock starts at **2026-10-19 04:33:26 UTC**, deadline **05:33:26 UTC**.
`outputs/skill-recovery-preservation-v1.json` records the corresponding monotonic clock,
authorization, ten prior attempts and 362 preserved-file hashes. Continuation snapshot
`skill-recovery-preservation-v2.json` retains that exact clock, not another hour.
Final elapsed time, publication reserve, artifact hashes and commit identity are in
`outputs/climbing-skill-recovery-completion-v1.json`.

The eight jobs are the never-dispatched six-transfer climb, six fixed-environment B/D
controls and the unreachable-target negative. Controller, gains, source pose, fatigue,
contact/capture/readiness guards and compiled body are unchanged throughout recovery.
Two workers, one BLAS thread each, the existing 8 GiB process-tree limit and native
episode deadlines remain active. Tool timeouts exceed the respective driver limits.

### Scheduling And Source Admission

`configs/climbing_skill_recovery_v1.json`, frozen in commit `77795f2`, caps its driver
at 2400 s including publication, leaving shared-clock time for auditing. Its first
job, `six-foot-first`, fails with `InitialContactError` before initialization and
before **any native interval**. Its concurrently dispatched `cap-strong-B` is stopped
by the fail-closed parent and has no result. Both dispatches remain spent/unconfirmed;
the source-error receipt is incomplete, not a successfully collected physical negative.

The continuation registers only the **six never-dispatched jobs**, not replacements:
`configs/climbing_skill_recovery_remaining_v1.json`, producer commit `2c51664`, driver
cap 1800 s. All six complete evidence collection. The new accounting is
**10 earlier + 2 first-phase + 6 continuation = 18 cumulative spent attempts**, below
19 and exactly eight recovery attempts. Unknown strong-B integration work is not
invented, cached or refunded. Remaining time/one unused original slot is not spent
pursuing another result.

The eight-transfer trial is **withheld, not failed or successful**. Its C1/C2 success
prerequisites are unconfirmed and cannot be retried; the six-transfer prerequisite
also does not succeed. It is deliberately absent from both dispatchable recovery plans.

The source-geometry diagnostic identifies **28.208349 mm penetration** between
`geom_foot_target_2` / `left_shin_collider` and the mirrored right pair. Returning
the upper ledges to y=-0.36 at z=0.583219 m cleared the ideal shoe sweep but intersects
the unchanged shins. The old extended and short fixtures have no loaded unallowed
contacts in the same inspection. The saved diagnostic uses three isolated scratch
`mj_forward` calls, no step, reset, capture, controller or new episode. Its roughly
3.65 kN normal reactions are scratch estimates, **not applied climb forces** or an
exact recreation of post-capture admission. See
`outputs/climbing-skills-recovery-v1/source-geometry-diagnostic.json`.

### Native Outcomes

All continuation jobs use dt=2 ms and genuine 2 s native source settling. Source plus
action counts equal fatigue updates; complete evidence does not mean a completed goal.

| Recovery Job | Successful Moves | Source / Action / Total Intervals | Result And Interpretation |
| --- | ---: | --- | --- |
| `six-foot-first` | None attempted | 0 / 0 / 0 recorded | Incomplete source-admission error, not a native climb failure |
| `cap-strong-B` | Unknown | Unknown | Interrupted/unconfirmed, no result; never retried |
| `cap-strong-D` | 2/3 | 1000 / 9406 / 10406 | `CONTACT_LOSS`: moving RF recontacts source |
| `cap-weak-B` | 1/3 | 1000 / 8939 / 9939 | `CONTROL_FAILURE`: support-reference capacity estimate refuses continuation |
| `cap-weak-D` | 2/3 | 1000 / 9406 / 10406 | `CONTACT_LOSS`: same RF source recontact |
| `cap-low-B` | 1/3 | 1000 / 7350 / 8350 | `CONTROL_FAILURE`: support-reference capacity estimate refuses continuation |
| `cap-low-D` | 2/3 | 1000 / 9406 / 10406 | `CONTACT_LOSS`: same RF source recontact |
| `unreachable-negative` | 0/1 | 1000 / 0 / 1000 | Atomic `BOUNDED_CANDIDATE_SET_EXHAUSTED`; valid source, no transfer integration |

The six complete records account for **6000 source + 44507 action = 50507 known native
intervals**, and 50507 fatigue updates. Strong-B's unknown work is outside this known
total. There are **zero goals among six complete records**, not an eight-trial success
rate with incomplete runs silently treated as measured failures.

Each of the five executed foot requests actually contains `lift_s=3`, `separation_m=.01`,
`separation_s=.3`, and `airborne_pitch_rad=-.25`. None reaches touchdown, first support,
acquisition or full loading; none has terminal foot readiness.

The three D profiles have identical motion up to the guard: foot duration **4.594 s**,
including source stabilization .502 s, preparation 4 s and only **.092 s of LIFT**.
Separation at native time **20.808 s** has zero contacts/force and about **1.080 micrometre**
positive distance. At **20.812 s**, the fresh-endpoint guard sees one renewed RF/source
contact, **0.749594 N**, with pair `[geom_right_foot, right_foot_geom]`. This occurs
inside the first .3 s orientation-held segment, before scheduled toe-down. Delaying
pitch alone has therefore not solved early source bounce. The other foot supports
about 700 N without slipping, and hand decisions still say `maintain=true`.

Weak-B executes all 3 s of LIFT and .5 s three-point support, then stops .014 s into
LANDING at **19.878 s**. Low-B executes all LIFT but only .086 s of three-point support,
stopping at **16.700 s**. Both report `Support reference exceeds remaining-hand capacity`,
without `guard_failure` or grip release. Measured right-hand terminal load/capacity is
**87.8491 / 89.1708 N** for weak-B and **81.2233 / 81.9679 N** for low-B; the hands
remain attached and valid. These are **controller support-estimate limits after native
progress**, not measured grip rupture, atomic preflight rejection, or proof of global
physical impossibility. Raw statuses remain unchanged; the final auditor distinguishes
`controller_support_estimate_capacity_limit` from `native_physical_failure`.

### Stability And Interpretation

Eight hand transfers genuinely succeed with sustained .5 s readiness and the requested
contacts. The five foot attempts yield **0/5 successful transfers**, with no new LF
execution. Thus the staged implementation is **native-exercised but not physically
validated as a transfer skill**, and is not robustly separated even at 2 ms. No new
1 ms robustness result exists. No longer sequence succeeds: the new six-transfer
fixture cannot admit its source, and the eight-transfer trial is gated out.

| Complete Capability Job | Minimum Endpoint Hand Margin L/R, N | Foot-Phase Stance Slip Max m/s | Peak Motor Utilization | Applied Contact Coverage |
| --- | ---: | ---: | ---: | ---: |
| strong-D | 753.613 / 167.382 | .005132 | .5133 | 24.421% |
| weak-B | 308.782 / 1.32175 | .005284 | .7624 | 60.219% |
| weak-D | 321.518 / 27.8115 | .005132 | .5133 | 24.421% |
| low-B | 279.105 / .744606 | .005238 | .7624 | 51.619% |
| low-D | 277.947 / 13.2304 | .005132 | .5133 | 24.421% |

Required-stance endpoint validity is 100% but excludes the moving foot and cannot
override its recontact failure. Applied contact coverage is partial; source applied
contact coverage is unavailable. Recorded clipping, applied-at-limit flags, external
and root-actuator forces, and warning counts are zero. Sparse endpoint/event evidence
does not reconstruct every force epoch or establish human-like naturalness. D's
93.161 mm pelvis rise is not a goal without target contact/readiness; weak/low B rise
only 63.775/65.541 mm and also miss the 70 mm goal threshold.

Slip maxima in the table are scoped to the foot primitive; D's whole-job supporting
foot maximum is .005201 m/s during its first hand transfer, still below .01 m/s.

All five capability jobs have identical serialized geometry, full body, actuators and
ROM, and L=1/R=.3 qualities. Strong/weak remain training-bank controls; low is limited
extrapolation. The B capacity limits expose meaningful profile/endurance constraints,
but missing strong-B and zero complete recipes prevent a profile-dependent successful
strategy contrast. Learned-policy evaluation remains unrun and no training occurs.

### Independent Audit And Publication

The final offline audits are `outputs/climbing-skills-recovery-v1-audit-final.json`
and `outputs/climbing-skills-recovery-remaining-v1-audit-final.json`. The first must
remain incomplete; the continuation verifies six complete records, not six goals.
They check payload/file/dispatch hashes, exact serialized state/reference continuity,
native clocks, source/action/fatigue counts, readiness, contact goals, all 37 physical
source files and literal NPZ endpoints. Runtime object identity remains an in-process
claim, not independently recoverable from JSON. Five failed foot attempts are not
upgraded into successes by analytic geometry or a passing integrity audit.

The initial offline auditor needed receipt-schema corrections: its embedded-ledger
comparison incorrectly included an outer payload checksum, and its initial status
labels conflated positive-step capacity refusal with contact failure. Original reports
are preserved. Exact historical Git bindings cover **only the auditor and its test**
at `77795f2` / `2c51664`; native producer sources must still match their freezes.
Final classifications and source bindings are explicit, not a general stale-source waiver.

A separate raw-evidence review is `outputs/recovery-independent-review-v1.json`.
It independently checks hashes, native event chronology, physics distinctions, NPZ
endpoints, counters and geometry; its earlier source-comparison results are preserved
as observed. All 362 original preservation hashes and all 375 continuation preservation
hashes match, including historical checkpoints and the interrupted reservation. Final
audit counts include the snapshot files themselves (363 / 376). The two driver ledgers
charge **61.582063 + 528.531314 = 590.113377 s**, including their publication reserves;
this is not total shared-hour usage. Setup, diagnostics, tests, independent auditing
and final publication are additionally included by the unchanged shared clock and
completion receipt. Continuation peak process-tree RSS is **685752320 bytes**.

Focused audit/runner/policy-contract verification passes **61 tests**. This does not
rerun or repair the historical full-suite result below, which remains unsuccessful.
No new training, paid GPU, push, merge, physics retuning or extra episode was used.

The new kinematics-only recording is
`outputs/skill-demonstrations-recovery-v1/cap-weak-B-staged-capacity-limit.mp4`:
537 frames, 1280x720, 30 fps, encoded duration 17.900 s versus 17.878 s recorded
action time. It depicts the actual capacity-limited failure, not landing success.
The accompanying exact `_final.png` shows native time 19.878 s; that endpoint is
between video ticks. No interpolation, `mj_step`, `mj_forward` or force reconstruction
is used. Video evidence does not upgrade the failed foot primitive.

Read-only reproduction, from this worktree with the Stage6 runtime and active
`PYTHONPATH`, uses new output names because audits publish exclusively:

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
"$PY" -B scripts/audit_skill_recovery.py --input outputs/climbing-skills-recovery-v1 --output outputs/recovery-phase1-new-audit.json --producer-commit 77795f2
"$PY" -B scripts/audit_skill_recovery.py --input outputs/climbing-skills-recovery-remaining-v1 --output outputs/recovery-phase2-new-audit.json --producer-commit 2c51664
jq '{complete, errors, records: [.records[] | {id: .job.id, state, status: .result.status, prefix: .result.successful_prefix}]}' outputs/climbing-skills-recovery-v1/results.json outputs/climbing-skills-recovery-remaining-v1/results.json
jq . outputs/climbing-skill-recovery-completion-v1.json
```

The first audit intentionally exits 1 for an incomplete phase; the second exits 0
only for valid complete evidence, not goal success. After the shared deadline,
audits still check files but report expired timing and cannot issue an in-budget seal.
Do not resume either experiment or remove old locks to regenerate physics.

## Verification State

The single full run discovered 1199 methods, selected 1196 and excluded exactly three
historical-only integration methods. It completed in **10748.204322 s (2 h 59 min)**:
1183 methods passed, one skipped, nine failed methods (ten failure entries because of
subtests), and three errored methods. The invocation is **unsuccessful**, not relabeled
as a green suite. No native-physics regression test failed.

Failures concern synthetic PPO orchestration, synthetic fine-tuning, a tiny codec test,
and three skill-runner orchestration methods. Late-suite traces include process-tree
RSS exceeding 8 GiB, worker connection reset and `Cannot allocate memory`; later missing
fake receipts follow guard stops. All **12 affected methods pass separately in fresh,
sequential processes**, without weakening resource guards. That recheck takes 85.628 s;
maximum sampled concurrent process-tree RSS is 1725730816 bytes (1.607 GiB). This supports
resource accumulation as the monolithic-run explanation, not proof of a green full run.

Authoritative reports are `outputs/skill-tests-current-source-v2.json` (SHA-256
`4e37b6e25c3a0e2ed492750e1de270072b8262b341dd89de44c52dc4c7a7b16c`) and
`outputs/skill-tests-resource-recheck-v2.json`, with separate per-method logs. The full
report has no harness errors; all 164 selected source hashes and all **312 historical
profile-learning artifact hashes** remain unchanged during it. The artifact snapshot
SHA-256 is `9f366734af9f1f499795a76a2082e0c6de4270b0b9ac517c30b94fbf928169da`.

Default stock audited/training equivalence passes over **14404 native intervals**, with
the original digest `c528c2c84990d99c47d857689d1a5885eb9e30d9c62b74b977c1249b5fcc700c`.
This preserves default behavior; it does not validate the opt-in staged path.

Initial focused verification passed 132 distinct methods (89 + 43); three PlanTests
reruns are not additional unique methods. After the conditional-dispatch repair, the
32 skill-validator plus 16 policy-comparison tests pass (48 total). The raw full run
predates that repair, as explicitly recorded by the targeted recheck's source hashes.

A combined focused run reproduced RSS failures and exposed a test-fixture retention
problem: the scratch ownership guards used recording mocks, keeping every large
`MjData` argument alive in call histories. Those three wrappers now use non-recording
functions, preserving the exact same no-live-forward/reset/admission assertions.
Production code, resource limits and physical gates are not changed by this fix.
The final combined nine-module check passes **153 tests in 85.042 s**, peak resident
set 1524028 KiB (about 1.45 GiB), exit 0. Its exact command and kernel resource readout
are in `outputs/skill-focused-current-v2.log`. This includes the new dependency tests
and real scratch-only reference queries. The three-hour full suite was not rerun
after these test/orchestration repairs; its original failed result remains authoritative.

Exact historical-only exclusions (assertions/files unchanged):
- `test_profile_evaluation.FreezeAndResumeTests.test_common_real_artifacts_read_only_no_future_ppo_dependency_or_torch`
- `test_generalization_evaluation.ProvenanceTests.test_old_core_and_artifact_checksums_readonly_without_any_model_loading`
- `test_adaptive_discovery.ImportAndWorkerTests.test_actual_v2_preregistration_preserves_v1_files_cases_and_verified_cost_read_only`

Two retained methods in `test_validate_morphology_envelope.ValidateMorphologyEnvelopeTests`,
`test_resume_executes_only_missing_cases_once` and
`test_resume_reaudits_read_only_and_preserves_generation_provenance_without_nesting`,
bind only `scripts.validate_transfers.CANONICAL_PYTHON` to stage6. Production ROOT/guards
stay intact. This run checks current sources, not historical byte identity.

## Videos And Reproduction

Exact stems in `outputs/skill-demonstrations-v1/` are
`C-bounded-2ms-v1-original-experimental-success` and
`six-foot-first-v1-original-experimental-failure`, each with `.mp4`, `.json`, `_first.png`,
`_final.png`. These depict **v1 only**, not the staged revision.
Agent report JSON and independently read ffprobe agree: H.264/yuv420p, 1280x720,
30/1 fps; success 802 frames / 26.733333 s, failure 382 / 12.733333 s. Recorded action-only
native durations are 26.722/12.704 s. Both recordings start at native time 2 s, after
source settling; full source-plus-action durations are 28.722/14.704 s. Encoding
differences are within one 30 fps video frame, not one native interval. Sparse 0.05 s samples
are floor-selected at 1x with sample-and-hold, no interpolation, `mj_step` or `mj_forward`.
Neither video includes the exact last saved sample (`terminal_sample_in_video=false`);
use `_final.png` for that endpoint. This is kinematic display, not force/naturalness proof.
The failed video's move denominator counts its two attempted moves, not six completed
moves. Endpoint PNG inspection confirms full-body framing; the far arm is partly
self-occluded, and no frame-by-frame naturalness assessment is claimed.

Read-only reproduction from this worktree uses frozen JSON/XML/NPZ, not rerunning
old jobs on current v2. These commands start no native episode and write no files:

```bash
git show --stat 52b71bc 28ef08c eb892f5
jq '{complete, errors, ledger, records: [.records[] | {id: .job.id, state, status: .result.status, prefix: .result.successful_prefix}]}' outputs/skill-diagnostics-v1/results.json outputs/climbing-skills-physical/results.json
jq . outputs/climbing-skills-physical-v2/execution.json
sha256sum outputs/skill-diagnostics-v1/manifest.json outputs/climbing-skills-physical/manifest.json outputs/climbing-skills-physical-v2/manifest.json
ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=codec_name,width,height,pix_fmt,r_frame_rate,duration,nb_read_frames -of json outputs/skill-demonstrations-v1/C-bounded-2ms-v1-original-experimental-success.mp4
ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=codec_name,width,height,pix_fmt,r_frame_rate,duration,nb_read_frames -of json outputs/skill-demonstrations-v1/six-foot-first-v1-original-experimental-failure.mp4
```

**Remaining blockers:** full-body-safe source geometry, uninterrupted native source
clearance during lift, and a capacity-admissible continuation through landing/loading.
These precede longer sequences or additional learning. The authorized eight recovery
jobs are spent; no further resources are requested to pursue a positive result.
6B3 remains partial, not a validated long climb or learned adaptation.
