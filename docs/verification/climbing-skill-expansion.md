# Milestone 6B3 Climbing Skill Expansion

## Current Status

**PARTIAL / BLOCKED, not complete.** The original bounded foot-reference expansion
has a three-transfer C witness at 2 ms and a mirrored D witness at 2 ms. Its 1 ms
C confirmation fails physically. Three longer v1 sequences fail after the same
one-transfer prefix. No full six/eight-transfer climb or profile adaptation is
demonstrated. The staged-lift/geometry v2 revision has **no confirmed episode results**.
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

Six current B/D references are unavailable: `cap-{strong,weak,low}-{B,D}`.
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
| Proposed recovery | Eight new jobs / one hour | Permission request unanswered, NOT authorized; deferred |

No extra episodes may launch unilaterally. V2 is not resumable; retired v1 jobs cannot
replay under changed sources. Future native work needs an approved new plan/budget
and destination preserving spent work; a generic request to continue is not permission.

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
`_final.png`. These depict **v1 only**, not the unconfirmed revision.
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

**Next priority:** bounded physical verification of the staged path/clearance fix, then
justified continuous-climb and fixed-environment B/D checks, blocked by budget/permission.
More learning does not resolve that block. 6B3 remains partial, not full climb or adaptation.
