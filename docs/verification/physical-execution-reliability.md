# Milestone 6B-3R Physical Execution Reliability

## Handoff Status

**STATIC implementation and sampled preflight only; native reliability NOT verified.**
New native jobs/episodes: **0**. New policy training: **0**. No new native budget is
approved or requested automatically. The historical 18 spent attempts out of an
old 19-attempt ceiling confer no remaining authorization, retry, or budget refund.
Six/eight-transfer climbing, native landing/loading, timestep robustness, future
fatigue, and learned adaptation remain unverified. `native_verified=false` and
`native_validation_readiness=false` are the actual report values, not placeholders.

Worktree: `/home/yuchan/Desktop/project/boulder_prototype-physical-reliability`.
Branch: `feat/physical-execution-reliability`.
Base: `873bf1b978ba505eecd2f14b935374eed46d6bf0`; core feature snapshot: `8f6623c`.
Later runner/resource repairs have their own source hashes. All 40 physical source
hashes still match the static report; final harness checks are recorded separately.
The final local commit is available through `git log`, without amending the base.

Authoritative new evidence: `outputs/physical-reliability-final-v2/report.json` and
`outputs/physical-reliability-final-v2/metrics.csv`. The path grid is **0.002 s**,
but every solve is STATIC: no integration, episode, checkpoint loading, or scratch
state adoption. `complete=true`, `errors=[]` means evidence collection completed,
not a successful transfer. All recorded nonphysical guard violations are zero.
Model compilation, scratch contact queries/admission and static force solves remain
permitted; the no-step guards distinguish them from integrated physical episodes.

## Evidence Boundaries

Historical evidence root: `/home/yuchan/Desktop/project/boulder_prototype-skill-adaptation/outputs`.
Read alongside [climbing-skill-expansion.md](climbing-skill-expansion.md),
[policy-integrity-generalization.md](policy-integrity-generalization.md), and the
historical `recovery-independent-review-v1.json`, not as replacement outcomes.
That independent review retains zero successful foot landings in five RF attempts,
three D source-recontact failures, two B controller-capacity stops, an invalid long
source, and interrupted strong-B. Eight recovery dispatches were spent; six have
complete records. Known continuation dose is 50507 native/fatigue intervals;
unknown strong-B work is not zero or refunded. No successful long climb exists.

The new report rechecks literal JSON/NPZ endpoints, payload/artifact bindings, and
compiled model hashes for `cap-strong-D`, `cap-weak-B`, and `cap-low-B`. All **362**
original preservation paths match, including checkpoints, old locks, dispatches,
and ledgers. A separate read-only SHA-256 check during this handoff also matched
all 362. Historical paths and ignored outputs remain unchanged, not copied/rebuilt.

`outputs/physical-reliability-preflight-v2/report.json` remains preserved: its
0.02 s coarse-grid strong-D static pass and weak-B local-search negative are NOT
native-grid validation. The initial `outputs/physical-reliability-preflight/report.json`
also stays untouched. Neither is silently superseded into a physical success.
Old independent-audit source exceptions cover only named historical auditor/test
bindings; they are not a general producer-freeze waiver for this changed source.

The first native-grid static receipt, `outputs/physical-reliability-final-v1/`, and
the passing v5 selected-check run are also preserved. Final review found that their
alignment bridge could return an already-separated reference to its old contact
frame, a source-ordering gap not excluded by those geometry permissions. The v2
static report and v6 selected checks use the clearance-launch bridge and independent
source re-entry rejection. Earlier sampled admissions are not silently relabeled
as passing this added check, nor were they ever native-success evidence.

## Quantified Causes

**D liftoff:** fixed-root, orientation-held scratch IK for a 10 mm / 0.3 s rise
requires right-knee peak speed **0.981695901 rad/s** and acceleration
**11.999557112 rad/s^2**, versus unchanged **0.5 / 2** reference bounds: about
1.9634x / 5.9998x. At 1 s, the same geometric rise requires 0.294535505 rad/s and
1.080172223 rad/s^2. This isolates an infeasible reference clock, not weak grip.
The scratch source is native time 20.718 s, 2 ms before LIFT at 20.720 s;
lift-start `q_ref` was not serialized. Terminal references are a different epoch.

Per-hinge clipping of an IK sequence is not Cartesian path tracking: static
shaper experiments showed roughly **20 mm** Cartesian distortion. This is not
the native endpoint tracking error. Historical D actually separates at 20.808 s
with only 1.0796895 micrometres positive source distance, then recontacts at
20.812 s, **0.092 s into LIFT**, with 0.749594 N fresh-endpoint source reaction.
Actual site versus desired tracking error is about **1.77 mm**, before any planned
toe-down: the first 0.3 s holds orientation despite the request's later -0.25 rad
pitch. Delaying pitch alone did not solve bounce. The stance foot is supporting,
not slipping; hands remain attached. Rate mismatch is a diagnosed contributor,
not a uniquely established dynamical cause or a native fix certificate.

**B capacity:** legacy least-squares root balance minimizes force displacement
without contact/motor inequalities; one chosen allocation can exceed capacity
although another static allocation exists. At archived weak-B LANDING time
19.878 s it asks RH for **89.172458207 N > 89.170841755 N**, excess
**0.001616452 N**. At low-B THREE_POINT time 16.700 s it asks for
**81.968103139 N > 81.967876674 N**, excess **0.000226465 N**.

The constrained alternatives respect the same ceilings, with maximum six-row
root residual **7.15e-11 / 9.95e-11**, minimum motor margin **25.7506 / 19.5748 Nm**,
and only about **1e-9 N** predicted RH headroom. Actual fresh-endpoint RH loads
remain **87.849096269 / 81.223270303 N**, with measured margins
**1.321745486 / 0.744606371 N**; last guards still say `maintain=true`.
This preserves proof of actual underloaded hands, not grip rupture. Scratch
zero-velocity estimates with disabled equalities are not those native reactions,
nor proof of dynamic continuation, future endurance, or global feasibility.

**Long source:** archived two-level upper ledges penetrate both shins by
**28.208349 mm**. The old shoe-only pitch sweep missed whole-body geometry.
The negative is retained and now rejected before initialization/integration;
moving the ledges creates a new task, not a repaired historical outcome.

## Geometry And Task

`src/boulder_v1/geometry_preflight.py` exposes `contact_pairs()`,
`inspect_pose_geometry()`, and `inspect_path_geometry()`. It checks all **21**
moving colliders against eligible world and nonadjacent self pairs, not just shoes
or generated contacts. Compiled masks, explicit pairs, excludes, welded bodies,
parent filtering, and plane geometry are honored. Explicit pairs remain eligible
despite ordinary filters. Unsupported/custom/state-dependent geometry and ambiguous
convex distances fail closed; no force threshold hides a geometric obstruction.

Only exact intended geom identities receive phase-specific contact permission.
Unintended penetration tolerance is 1e-6 m, not a blanket 1 mm penetration waiver.
Intended pairs must stay strictly shallower than 1 mm penetration. Planned paths
separately request 1 mm clearance; nominal source permission ends at the launching
bridge's completion and target permission begins at landing. Interior samples intersect
adjacent permissions. The unchanged native guard revokes source permission at actual
separation immediately, even before that nominal knot; the planner cannot whitelist bounce.
Session `preflight_source()` gates `initialize()` before capture/source settling.
This gate protects the authoritative session; historical fixture constructors may
already have queried disposable scratch contacts while deriving their initial seed.
With session `foot_path`, selected full-body preparation and hand-reach samples
also receive geometry checks; nominal samples do not certify actual shaped motion.

`climbing_skills.build_skill_fixture(layout="outboard")` and session fixture
`"outboard_two_level"` explicitly identify geometry v3. Only added tier-2 feet move:
fixed baseline source-band body bound 0.1655 m, first-tier planted-shoe bound
0.3125 m, ledge half-width 0.06 m, construction margin 0.02 m give
`abs(x) = max(.1655, .3125) + .06 + .02 = .3925 m`.
This inequality is source/planted-envelope design, not whole-motion proof.
Geometry is identical across capability profiles and declared +/-5% arm/leg-length
source checks, with about **18 mm** minimum unintended source clearance. The new
right upper-ledge/shin distance is about **167 mm**. No per-actor hold repositioning,
body shrinkage, source-pose repair, or physics retuning is used. The legacy layout
still fails in all three length checks. Outboard six/eight motion is unexecuted.

## Timed References

`foot_planning.FootPathSpec` owns explicit position/orientation schedules on one
clock: normal separation, raised outward lift, swing, flatten, and descent to the
compiled canonical site including its existing offset. `retimed(scale)` uniformly
changes durations, not the geometric curve or limits; no automatic stretching or
failed-result retuning occurs. Durations must fit integral native ticks and the
20000-reference-sample budget. The declared flight bridge stops existing rates and
launches the reference to a source-normal clearance frame; initial acceleration is assumed
zero and explicitly reported, not recovered from history.

`foot_reference_goal()` inverts the unchanged `single_hand._shape_reference()`
stopping-goal convention using discrete braking distance. It validates ROM,
0.5 rad/s speed, 2 rad/s^2 acceleration, and reproduction of each common-clock
motor knot. It does not bypass the shaper or independently clip hinges. Full-pose
IK/geometry stay scratch-only; execution copies motor coordinates into the existing
reference owner, never adopts a scratch root or measured joints as a reset.

Real API names are `NativeClimbingSession(..., foot_reference_mode="bounded",
allocation_mode="constrained", foot_path=FootPathSpec(...))` and `FootRequest(..., path=spec)`.
Session `foot_path` is a default; an explicit `foot_request` retains its own path.
The flight bridge does not end back at the old contact frame: it ends at the
separated frame, followed by a `separation_s` clearance hold within LIFT. REACH-only
bridging still aligns the airborne measured frame. An independent full-shoe check
rejects nominal source re-entry after departure and requires bridge-end clearance.
It checks knots and position-space midpoints, not just END-site height or endpoints.
For the admitted saved-D path, minimum sampled source gap after departure is
26.341 micrometres and bridge-end gap is 9.999553 mm, above the declared 1 mm margin.
Both bench paths have 10.000000 mm bridge-end gap, but early sampled departure is
only about 1.027 micrometres: these are NOT native separation margins.
`execute_foot_transfer()` plans nominally, replans after unload using actual root
and continuous `q_ref`/`qd_ref`, then replans reach from the measured swing-start
frame after THREE_POINT. A failed replan stops, without state repair or continuation.
Between phase replans the joint knots assume a frozen measured root; actual root
drift can still displace the foot. Continuous Cartesian/root feedback is not validated.
The 18 s static flight clock is bridge 2 + lift 8 + reach 8, not full primitive time;
execution additionally includes support, a reach bridge, loading, and readiness.

`assess_foot_path_support()` checks at most **64** full poses, preserving endpoints
and both sides of joins. Current observed stance points and current capacity bounds
are frozen for those estimates. Geometry inspects native-grid poses and midpoints;
support is only 64 samples. Between-sample clearance, future fatigue, feedback torque
headroom, native tracking/contact, acquisition, and readiness remain unknown.
Every `continuous_certified` flag is **false**. Native contact/fatigue/force-epoch
guards remain authoritative; sparse desired/shaped/measured traces are not replay.

## Static Results

These are exact report sections, not native jobs. Each admitted 18 s path has
9000 reference ticks, 18001 geometry inspections, and 64/9001 support samples.

| Report Section | Status | Max Speed rad/s | Max Accel rad/s^2 | Min Geometry mm | Min Hand Margin N / Motor Utilization |
| --- | --- | ---: | ---: | ---: | --- |
| `bench_paths.LEFT_FOOT` | KINEMATICALLY_FEASIBLE | .172183315 | .558794635 | 5.000000 | 740.294767 / .933941742 |
| `bench_paths.RIGHT_FOOT` | KINEMATICALLY_FEASIBLE | .172183315 | .558794635 | 5.000000 | 740.294767 / .933941742 |
| `paths.cap-strong-D` | KINEMATICALLY_FEASIBLE | .228599454 | .284381112 | 3.367755 | 173.253109 / .560456404 |
| `paths.cap-weak-B` | PATH_PLAN_INFEASIBLE | .098353268* | .229678641* | Unassessed | Unassessed |

`*` Weak-B values cover only the inspected prefix, not a complete path. Its 2 ms
failure is `reach: Reference pose violates compiled ROM: right_ankle_pitch`,
sample index 1725; geometry/support remain null. The coarse predecessor instead
stalled locally at reach sample 172. Neither establishes global impossibility.
Strong-D really passes the current report's native-grid shaper checks; this is not
inferred from its coarse pass. It starts at the old failed endpoint, NOT a newly
executed two-hand prefix or a measured new lift-start state. There is no low-B
path result; low-B has an endpoint allocation comparison only.

Bench paths use zero pitch and canonical 850 N planning capacities, not measured
fatigue/loads. Archived D/B path comparisons explicitly use **-0.25 rad** and
archived terminal capacities. These scopes must not be pooled. LF/RF bench targets
are 20 mm up and 105 mm outboard; no new native small-step success is claimed.

## Allocation And Memory

`support_allocation.allocate_support_forces()` is opt-in bounded Dykstra projection
onto six-row root balance, unilateral foot normal **>5 N**, L1 friction pyramids,
hand Euclidean balls at fatigue-bounded `C_effective`, and original gear/control
motor ceilings in **Nm**. Tiny inward buffers do not enlarge capacity. An already
admissible legacy projection is returned byte-exactly. Exhausting 2000 iterations
means `ALLOCATION_UNRESOLVED`, not global infeasibility. Estimated contact forces
are never injected; only derived hinge feedforward torque can enter control.

`support_allocation_scope()` is exception-safe and nested execution-local context.
The selected mode is consistent through initialization, candidate preparation,
execution, and final-reference estimates in `motion_support`/`static_control`.
The default remains `legacy`; disabling the new path preserves old frame/shaper
branches. Static byte-equality tests are not a fresh native-equivalence campaign.

`contact_ik.FootReferenceWorkspace` owns one private, model-bound, sequential
scratch buffer, not borrowed `MjData`, live state, or a pose/force/result cache.
Each solve revalidates inputs/model/ROM, clears state/warmstart/forces/warnings,
and recomputes kinematics/Jacobians. `workspace=None` retains the fresh-data branch.
Guarded equality tests compare fresh/reused results byte-for-byte through success,
failure, and recovery; the unit allocation test uses 200 solves/one owned buffer.
The owner's additional guarded 1000-solve smoke measurement was about **70 MiB RSS /
2.19 s**; it is not a native rollout or an end-to-end performance guarantee.

Final static report resource values are **329.668979629 s** and peak **587120640
bytes** RSS, initial 151265280 and final 230453248 bytes. These are current-process
psutil samples at roughly 20 ms, 13237 samples, under 600 s / 2 GiB cooperative
caps. They are not inherited `ru_maxrss`, process-tree RSS, or hard OS limits.
Checks happen between bounded stages; publication serialization is outside the
reported analysis interval. Old coarse-report RSS semantics are not comparable.

## Regression And Freeze

High-volume recording mocks were replaced by checked non-recording functions or
compact values; class teardown releases retained model fixtures. Assertions and
native safety guards are not relaxed. A future full native regression is **NOT RUN**.
Legacy native/checkpoint producers remain schema/core-37 and reject this new
40-source tree as expected. The original nine-hold observation/action ABI remains
schema 2, 14 fields / flatten402 / action37; new geometry is not remapped onto old
actors. Checkpoints are preserved and hash-read only, never loaded or retrained.

`scripts/run_reliability_tests.py` selects explicit tests by AST without discovery
imports, then runs fresh sequential module children. Before application/test setup
it denies public/private `mj_step`, `mj_step1`, `mj_step2`, aliases, and rollout.
Sticky violations survive caught exceptions. Actor/training imports, checkpoint
reads, historical writes, and unguarded subprocesses are fenced. Parent monitoring
uses actual process-tree RSS and real wall time, one CPU/worker, no retries.
The runner is NONPHYSICAL selected verification, not a native-success/full-suite seal.

Preserved `outputs/reliability-nonphysical-v1/report.json`: **396 selected, 86 run,
0 assertion failures, 1 error**, incomplete after 22.709381 s. Geometry 25 and
allocation 27 pass; foot planning stops on its 34th method with MuJoCo allocation
failure. Its 2 GiB `RLIMIT_AS` limited virtual reservations despite only **223686656
bytes** sampled peak RSS. Removing that mistaken address-space proxy does not relax
the parent RSS cap. All dispatched v1 production native-step guard violations: **0**.
V1 is not overwritten or called green. Later cold-start synthetic dependencies also
needed explicit treatment, without granting integration or checkpoint access:

| Guarded Run | Selected / Executed | Outcome | Wall s | Peak Process-Tree RSS Bytes |
| --- | ---: | --- | ---: | ---: |
| v1 | 396 / 86 | Virtual-address cap confused with RSS; 1 error | 22.709381 | 223686656 |
| v2 | 397 / 345 | Synthetic FFmpeg discovery attempted real I/O; 1 error | 121.292624 | 1533624320 |
| v3 | 397 / 355 | Second synthetic encoder-discovery path; 1 error | 121.757352 | 1573941248 |
| v4 | 397 / 363 | Cold NumPy needed `ctypes.PyDLL(None)`; 1 error | 122.341902 | 1582153728 |
| v5 | 401 / 401 | Selected checks pass before bridge hardening | 144.789235 | 1607479296 |
| v6 | 405 / 405 | Final selected checks pass after source re-entry fix | 166.869097 | 1596481536 |

Every run has zero actual native-integration calls. V2/v3 retain their I/O guard
violations; v4 retains its guarded-child failure. All receipts remain under new output
names, not overwritten into a green result. The renderer fixture now mocks executable
discovery as well as encoding. The fence permits only the interpreter's exact stdlib
ZIP path and a self-process `dlopen(None)` handle; external library loads, engine-symbol
lookups, checkpoints, real actors, and native step/rollout calls remain blocked.

`outputs/reliability-nonphysical-v6/report.json` verifies **405/405** selected checks
across **22 fresh sequential shards**, sources unchanged, zero guard violations, no
RSS/deadline abort, one CPU and 2 GiB actual process-tree RSS cap. The largest shard
uses about 1.50 GiB, below that cap. Four added runner tests account for the final
selection-count increase to v5; four bridge/source-clearance tests account for v6.
No automatic retry occurs within any run; corrected source
versions receive new manifests and reports.

The named core-37 planning-integration exclusion is explicit, not a general stale
freeze exemption. The older failed monolithic regression also remains unsuccessful.
No full native regression has been run or declared green in this milestone.

## Requirement Coverage

| Requirement | Implementation / Evidence | Remaining Boundary |
| --- | --- | --- |
| R1 Diagnose failures | D derivative study, B independent balance, old recovery audit | No uniquely proven dynamic cause or global negative |
| R2 Whole geometry | All eligible world/self pairs, source gate, fixed outboard v3 | New task; no continuous or long-motion certificate |
| R3 Trackable path | `FootPathSpec`, shaper inversion, measured replans/bridges | Static admission only; weak-B reach blocked |
| R4 Bounded support | Constrained allocator, scoped estimates, original ceilings | Tiny headroom; future fatigue/feedback unknown |
| R5 Bounded scratch | Owned optional workspace, value outputs, byte-equality checks | Not a force cache or native state adoption |
| R6 Preserve contracts | 362 hashes, old ABI/producers/checkpoints retained | New producer needs a separate freeze |
| R7 Honest verification | 405 guarded selected passes, RSS accounting, v1-v5 retained | Full native suite unrun and not green |
| R8 Gate future work | Proposal-only eight-job maximum and dependencies | No authorization or native entry point |

## Proposal And Caveats

`configs/physical_reliability_native_proposal.json` is metadata only: proposed
maximum **8 episodes / 7200 s**, 2 workers, one BLAS thread each, **4 GiB** tree RSS,
1500 s/job and **900 s** publication/audit reserve, estimated 60-110 wall-minutes.
First are LF/RF bench 2 ms; each 1 ms confirmation depends on its 2 ms success.
Strong-D short depends on both benches; weak-B stays blocked until exact local
IK/reference checks pass. Six/eight outboard tasks are conditional on all declared
source/preparation/hand/flight/support preflights and preceding successes. No job
is retried/replaced to chase a result. No proposal execution entry point is supplied.
Separate explicit approval and a complete current producer/request freeze are
mandatory; no budget is needed now merely to finish this static handoff.

The proposal points to the actual `physical-reliability-final-v2/report.json`.
RF bench construction appends its target while retaining the LF target, so its
compiled world is not a mirror-only copy. The proposal explicitly names this variant;
freeze its exact two-target geometry rather than infer identical mirrored worlds.
`native_ready()` requires support coverage of every pose, whereas current paths
sample only 64/9001, so these reports cannot release native work even if weak-B
were fixed. That conservative false does not certify future fatigue or clearance.

## Read-Only Reproduction

From this worktree; these commands neither integrate nor write reports:
```bash
H=/home/yuchan/Desktop/project/boulder_prototype-skill-adaptation/outputs
R=outputs/physical-reliability-final-v2/report.json
jq '{complete,native_verified,native_validation_readiness,path_grid_s,guard_violations,preserved_paths,historical_inputs_unchanged}' "$R"
jq '[(.paths,.bench_paths)|to_entries[]|{path:.key,status:.value.classification,reason:.value.reason,rates:(.value.metadata|{max_speed_rad_s,max_acceleration_rad_s2}),support:(.value.support|{samples_checked,total_poses})}]' "$R"
jq '{selected_count,tests_run,failure_count,error_count,complete,selected_checks_passed,full_suite_passed,native_validation_passed}' outputs/reliability-nonphysical-v6/report.json
jq -r '.files_sha256|to_entries[]|"\(.value)  \(.key)"' "$H/skill-recovery-preservation-v1.json" | sha256sum --check --quiet
sha256sum "$R" outputs/physical-reliability-final-v2/metrics.csv
git show --stat 8f6623c
```

Report SHA-256: `d36b60f1231353019be173a6112996fd6fcf86d5da069fd3ea95a2a0a1295527`.
CSV SHA-256: `ec47e427e660c3edc62fee84b800a78a54272482e15b5de7bf10756288592351`.
Rehashing checkpoint bytes does not deserialize actors or grant old budget access.
Do not resume historical jobs, clear locks, edit ledgers, or regenerate ignored
evidence. Positive static samples and complete bookkeeping are not native success.

For fresh nonphysical reproduction, use new output names and the existing read-only
Stage6 environment. These commands enforce no-step guards and do not authorize native jobs:
```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
"$PY" -B scripts/run_reliability_tests.py --run --output outputs/reliability-nonphysical-new --artifact-root /home/yuchan/Desktop/project/boulder_prototype-skill-adaptation
timeout --signal=TERM --kill-after=10s 660s "$PY" -B scripts/preflight_physical_reliability.py --path-grid .002 --bench-paths --max-wall-s 600 --max-rss-gib 2 --output outputs/reliability-preflight-new/report.json --metrics-csv outputs/reliability-preflight-new/metrics.csv
```

**Recommended next milestone:** separately authorized gated native foot execution,
starting with the exact small-step bench variants, not an automatic long climb.
Resolve weak-B's deterministic fixed-root/reach limitation before releasing that job;
static force redistribution cannot substitute for an admissible full motion. Only
then progress through the declared timestep, contact-order, and continuous-climb gates.
