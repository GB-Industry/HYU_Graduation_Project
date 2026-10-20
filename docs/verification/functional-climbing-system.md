# Macro Milestone 1: Functional Physics Climbing System

## Current Verdict

**IN PROGRESS: engineering/preflight checkpoint; awaiting native authorization.**
This is one macro milestone, not a completed physical-climbing milestone or a new
milestone for each controller revision. No new native episode, training campaign,
checkpoint loading, paid GPU use, push or merge has occurred. The historical
18 spent attempts under an ended 19-attempt limit grant no remaining permission.

Branch: `feat/functional-climbing-system`.
Worktree: `/home/yuchan/Desktop/project/boulder_prototype-functional-climbing`.
Base: `ddd17bac82fafe614439a3f873f27c9112bb682e`.
The final source commit and frozen approval-plan hash are recorded in the checkpoint
artifact and the authorization request, not inferred from a passing static test.

The functional acceptance criteria still require a real connected hand/foot climb,
actual contact separation/acquisition/loading, continuous state and references,
valid support, stable final readiness and a native-recording-backed demonstration.
Those criteria are **not yet met**. No new video is presented as native evidence.

## Capabilities And Boundaries

| Capability | Starting Evidence | This Checkpoint | Still Required |
| --- | --- | --- | --- |
| Hands and legacy short climbs | Historical native successes in bounded fixtures | Existing owners retained; opt-in contact-consistent preparation | New controller's actual prefix qualification |
| Recent revised foot transfers | Prior recovery 0/5 successful transfers | Measured-root tracking, source/load gates, continuous references | Actual native liftoff, touchdown, loading and readiness |
| Foot timestep coverage | New controller unverified | Exact 1 ms and 2 ms nominal bench paths fully assessed | Independently qualified native counterparts |
| Connected execution | One-shot session with exact boundaries | Effective-request admission and nominal C/D three-move previews | Actual continuous C/D and conditional six/eight runs |
| Whole-body safety | Source gate and new outboard task | Strict geometry retained through preparation and motion checks | Dynamic tracking and actual collision qualification |
| Adaptive/dynamic movement | No incremental learned capability benefit shown | No additional learning or speculative skill hierarchy | Future STATIC, DEADPOINT/DYNO and adaptive/recovery work |

Historical successes belong to their old controller/model/request evidence. They
do not validate measured-root tracking, timed preparation or a new route.

## Architecture Decisions

The canonical scene/profile contracts remain `BoulderScene` and `ClimberProfile`.
The existing native owners remain responsible for integration, grasp lifecycle and
fatigue. No parallel simulator, hidden root wrench or pose-replay executor is added.
The existing Gym observation/action ABI and rewards are untouched; no old policy is
remapped onto the thirteen-hold outboard task.

The original M0 implementation plan is present under
`docs/superpowers/plans/2026-09-29-prototype-v1-mujoco-physics-foundation.md`.
Its referenced full design at `/mnt/data/2026-09-17-adaptive-bouldering-character-control-design.md`
is unavailable here. Roadmap skill names are not treated as implemented dynamics.
Reconstruction and high-level learning remain outside this worktree's critical path.

### Reference And Phase Contract

`FootPathSpec.tracking_mode="nominal"` preserves the previous fixed-root path mode.
The new opt-in `"measured_root"` mode evaluates world-frame foot targets against
the current measured root at each command boundary. It preserves incoming motor
`q_ref`/`qd_ref`; it does not substitute measured joints or assign a scratch root
into live state. Nominal non-swing knots remain continuous while swing-leg IK
corrects for the measured root. Corrections must satisfy the original ROM,
0.5 rad/s speed and 2 rad/s^2 acceleration limits through the maintained shaper.
Unachievable corrections reject locally rather than clip or silently retime.

Root correction is bounded by the declared 0.02 m / 0.05 rad generation-relative
limits. Virtual reference roots are not mistaken for actual generation roots.
LIFT, THREE_POINT, REACH and LOAD retain world targets and explicit generation
epochs. LOAD aligns all motor references continuously from their incoming rates;
SETTLE remains bounded joint-reference stabilization, not an unverified Cartesian
root servo. Native guards remain authoritative throughout.

Source separation is detected from actual contact absence and zero normal force,
not a distance epsilon or scheduled success flag. A finite signed distance at
first release may be zero; it is diagnostic evidence, not positive-clearance proof.
Any source recontact after release remains forbidden. The late-UNLOAD release gate
means **95% minimum-jerk load-transfer blend progress**, approximately 81% elapsed
unload time, not the last 5% of elapsed time. Actual own-source compression must be
at most 5 N before launch. Estimated allocation never substitutes for that observation.

UNLOAD/LOAD refresh three-/four-contact estimates at one current pose, point and
capacity epoch. Their convex torque blend is an estimate, not an injected force.
Zero requested fourth-contact weight skips the fourth allocation unconditionally.
Unloaded zero-force contact records do not create invented admissible force points
or fabricated separation. Other required stance contacts retain their original
support requirements. Current capacity bounds are not a future-fatigue certificate.

### Contact-Consistent Preparation

Ordinary stopping-target shaping of sparse whole-body IK references distorted
the nominal contact path. A full-clock shadow probe rejected the first hand's
sole overlap after 0.104 s. This is not a new native physical failure.

`WholeBodyMotion.reference_mode="timed"` now constructs a smooth C2 interpolation
of the geometric reference nodes and verifies every declared native-clock motor
knot through the same shaper. It never actuates root coordinates. The macro
explicitly declares four-second preparation; the old two-second hand default and
legacy interpolation remain available and unchanged outside this opt-in.

Both the hand LOAD_TRANSFER and foot UNLOAD consume this same timed contract.
Reference and rate histories are preserved across preparation and launch. A
failed preparation remains a local, structured rejection, not evidence of global
physical infeasibility. Geometry and static support are checked separately.

### Admission Parity

`NativeClimbingSession.move(..., preparation_mode="none")` is restricted to an
explicit matching foot request and is used by the canonical no-preparation benches.
It does not silently add the bounded preparation used by climbing jobs. The bench
RF variant retains the LF target and appends an RF target; it is not a mirror-only
world. Exact worlds, models, seeds and timesteps are frozen independently.

`preparation_mode="bounded"`, explicit `preparation_s`, and the effective foot path
govern selection, timed preparation, geometry, execution and reporting. An explicit
request overrides the session default without being rewritten. The bounded foot
selector evaluates each candidate's declared flight/support contract before first
passing selection; failed stock candidates remain recorded.

## Deterministic Preflight Evidence

These are static/FK/reference checks with native integration and rollout guards,
not simulated climbs or new source readiness histories.

| Evidence | Result | Cost / Scope |
| --- | --- | --- |
| `outputs/functional-bench-preflight-v1/` | 2 ms benches pass; both 1 ms paths rejected | Original 1 ms rejection preserved |
| `outputs/functional-bench-preflight-v2/summary.json` | All four exact LF/RF 1/2 ms paths pass | 709.849 s; peak current-process RSS 226906112 bytes |
| `outputs/functional-connected-preflight-v1/summary.json` | Nominal D and mirrored C previews pass | 595.835 s; peak current-process RSS 205398016 bytes |
| Baseline-only smoke | All eight exact source geometries/model bindings constructed | No native dispatch permission; long motion deferred |

The first 1 ms bench failed at lift sample 2143 with **2.008198812 rad/s^2**,
above the unchanged 2 rad/s^2 limit. IK stopping-error staircases were amplified
by finite differencing at 1 ms. Measured-root planning/tracking now uses stricter
**1e-10** IK accuracy rather than 1e-7. No physical capture tolerance, ROM, speed
or acceleration bound was enlarged. The exact LF curve then passed all 18000
knots and 36001 geometry inspections with maximum reference speed
0.172183587 rad/s and acceleration 0.296840342 rad/s^2. Nominal/legacy precision
and its reproducible rejection remain unchanged.

The final bench receipts check **9001/9001** static support poses at 2 ms and
**18001/18001** at 1 ms, including the initial reference. This replaces neither
64-sample evidence nor missing measurements with a renamed full-coverage flag.
Geometry includes native-grid reference knots and position-space midpoints.
Every `continuous_certified` and future-fatigue claim remains false.

The connected nominal handoffs use geometric contact closure and independently
bounded static balance, not observed source pressure. A disposable forward solve
can report zero foot force at an exact uncompressed reference pose with zero
control. Earlier blocked receipts retain that observation. It is not proof that
the future native stance cannot support weight, and no sensor state/force was
spoofed to proceed. Both final receipts state `native_source_support_observed=false`
and require real native source/handoff admission. Nominal C/D predicted pelvis rise
is about 0.09596 m; the actual 0.07 m goal remains a native acceptance requirement.

Six/eight-transfer jobs retain their original explicit 0.12/0.15 m rise and contact
goals. Cheap source/model baselines are available, but expensive complete motion
preflights and native release remain conditional on lower-level qualification.
No longer climb is called successful from source admission or a shadow chain.

## Qualification And Reproducibility

`scripts/validate_functional_climbing.py` provides pure `--plan`, guarded static
`--preflight`, separately authorized `--run`, versioned `--refreeze`, and offline
`--audit`. The plan inventories every current physical source, helper, test,
configuration and dependency file; it does not weaken historical core-37 freezes.

Execution requires both a manifest-bound approval receipt containing the user's
explicit authorization and `--authorize-native`. Neither is created by this
checkpoint. Config flags stay false. A command-line flag alone is not approval.

The campaign has one original boot identity/start/deadline. Setup, preflight,
imports, native source/actions, engineering revisions, collection, rendering,
audit and publication share that clock. Actual process-tree RSS, not address
space or inherited high-water memory, is monitored. Write-ahead reservations and
attempt IDs prevent retry/refund of unknown work. Complete physical negatives do
not automatically cancel independent eligible jobs.

Four provisioned refinement IDs are not executable jobs until an explicit clean,
committed generation binds an admissible concrete request. Protected physical
core/dependencies and exact model/seed/scene/profile/goal families cannot change.
Controller witnesses must match the new source epoch; role aliases do not rewrite
failed primary results. Refreeze cannot reset limits, time, attempts or replenish
slots, and cannot adopt interrupted physics. Active, unconfirmed or failed-closed
campaigns reject refreeze. Missing physical baselines cannot be invented after
the producer changes.

Actual native evidence will include source/action/fatigue counters, exact boundary
states/references, current readiness, positive foot lifecycle events, and every-tick
ROM/motion/forbidden-force measurements. Missing metrics are incomplete evidence.
Raw move status, physical success, independent qualification and demonstration
qualification remain separate. Videos are rendered from hashed literal recordings,
with no integration, pose repair, interpolation or force reconstruction, under the
same publication/RSS budget. A render/audit/publication failure cannot fabricate a
functional demonstration or erase valid raw physical progress.

## Regression Status

`outputs/functional-nonphysical-v4/report.json` records **688/688 selected checks**
in **28 fresh sequential shards**, 0 failures/errors/skips and 0 guard violations.
Wall time is **476.589362 s**; peak sampled process-tree RSS **1586356224 bytes**,
below the unchanged 2 GiB per-shard cap. Sources remained unchanged during the run.
Native integration, actor imports and checkpoint loading were fenced.

Earlier v1/v2 selected-run failures and the v3 685-check pass remain preserved: the pure-plan child needed
an explicit test-only Git-metadata stub, and the exact allowlist expectation needed
updating from 22 to 28 explicitly named modules. Their receipts were not relabeled
green. Three resource-contract tests account for the v4 increase to 688. This
passing selection is **not a green full repository/native regression**.
The old unsuccessful full regression remains untouched and unresolved as such.

## Consolidated Native Request

The old eight-episode/two-hour proposal remains preserved as an unapproved candidate.
The executable macro config is `configs/functional_climbing_qualification.json`:

| Primary Role | Exact Task | Release |
| --- | --- | --- |
| LF/RF bench, 2 ms | Complete small-step transfers, exact declared worlds | Full per-job preflight and new approval |
| LF/RF bench, 1 ms | Exact timestep counterparts | Qualified matching 2 ms parent plus exact 1 ms preflight |
| D/C connected, 2 ms | Three connected hand/hand/foot moves, mirrored qualities | All four bench qualifications under matching controller |
| Six outboard, 2 ms | Six actual moves, original explicit endpoint/rise | Both connected qualifications and full motion preflight |
| Eight outboard, 2 ms | All four tier-2 contacts through eight moves | Qualified six-transfer parent and tier-2 preflights |

Weak-B is not silently declared repaired or used as an executable primary while
its old deterministic local path failure remains unresolved. The macro substitutes
the explicit mirrored C task to prioritize physical contact-order/limb coverage,
not another profile-policy comparison. Historical weak-B negatives remain intact.

**Requested ceiling, not authorization:** 12 fresh native dispatches total, one
four-hour (14400 s) wall ceiling, at most two workers, one BLAS thread each, 4 GiB
sampled whole-tree RSS, 3000 s per episode, and 900 s publication/audit reserve.
Eight primaries plus at most four constrained controller-refinement attempts are
included, not twelve additional retries. Preflight has an 1800 s stage ceiling
within that same campaign clock. Refinements require explicit revision permission
and the same frozen physical task/safety/goal families; all failures stay visible.

An ordinary static cost smoke evaluates 500 stationary reference ticks in 4.446 s,
about 8.89 ms per reference tick without physics, with 163901440-byte peak RSS.
This is not simulation throughput. Long tasks also repeat phase preflight, support
and observation work. The former 1500 s episode ceiling could truncate a valid
eight-transfer run; the prospective 3000 s ceiling leaves the shared four-hour cap
unchanged and is not an extension of any approved or consumed budget.

The existing eight-job estimate was 60-110 minutes. Full-discrete support, measured
feedback, 1 ms execution, versioned engineering fixes and demonstration publication
add uncertainty; plan approximately 2-3 hours with a hard four-hour stop, not a
promise that all conditional jobs will run or that a positive result will occur.
Do not run a deterministically blocked case or add work merely to obtain success.
No training, paid GPU, push, merge, historical budget carry-over or physics-state
resume is included. No new resources are requested automatically by the software.

## Next Checkpoint

Freeze the committed producer and attach the plan hash to one explicit approval
request. Then pause. After authorization, qualify actual feet, compose the actual
connected tasks, collect stability/quality evidence and render genuine recordings.
Only that evidence can change the macro verdict to a scoped functional success.
If the budget ends first, report the highest native-validated capability and
remaining alternatives without declaring this macro complete.
