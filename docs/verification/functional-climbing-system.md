# Macro Milestone 1: Functional Physics Climbing System

## Current Verdict

**Macro 1 is incomplete, and its autonomous native allowance is exhausted.**
The [final autonomous report](macro1-autonomous-development.md) records 20 spent
slots: 19 known native dispatches and one conservatively spent, unsealed
hand-preflight reservation. There is no qualifying complete foot transfer or
connected climb for the new backend. The unchanged final controller's LF/RF
holdouts both terminate during UNLOAD at 5.014 s; LF reports a singular solve,
RF an unresolved bounded QP. Equal timing does not establish an identical
numerical mechanism or global physical infeasibility.

Earlier candidates achieve actual LF separation at 5.588 s, the 1 mm departure
deadline, and roughly 2.15 s of subsequent no-source-recontact motion. The longest
released prefix reaches 7.779 s while approaching safety ceilings. None lands,
completes full loading or obtains new transfer readiness. The independent hand
comparison never launches an episode: its preflight routes a hand to the foot
planner and fails closed. The post-budget routing correction passes guarded
nominal checks only; the spent reservation and unsealed failure remain unchanged.

**Engineering and verification:** the opt-in dynamics-aware whole-body controller
separates bounded motor-guide history, world-task intent and native physical
evidence. It adds native total-torque response control, correct `implicitfast`
velocity prediction, finite stance-patch protection, phase-consistent braking and
bounded numerical feasibility handling. Actual contact, force, fatigue, geometry,
ROM, actuator, speed and sustained readiness gates are retained. Native source
initialization is explicit; no reset or replacement of live integration state is
used to join movements.

The final source checkpoint `ac5c3ee` passes **1040/1040 selected guarded checks**
across 57 shards, plus eight pure budget tests, with zero failures/errors/skips or
guard violations. All 244 inputs remain unchanged during regression. Its 44
physical source files match the final native controller checkpoint `ec26339`;
the later hand-preflight fix changes verification routing, not physical control.
All four original campaign inventories and all 18 available child seals verify.
The failed hand campaign is explicitly not sealed. No dependent hand-foot or C
climb is released, no negative is promoted, and remaining wall time grants no
extra native permission. Historical Stage 5/controller successes retain their
original scope. This remains one incomplete Macro 1, not a new milestone per fix.

**Historical campaign context:**
This is one macro milestone, not a completed physical-climbing milestone or a new
milestone for each controller revision. The previous native campaign is closed with
three spent dispatches: one bootstrap-unconfirmed attempt and two complete native
negatives. The subsequent two-dispatch scope has now been executed exactly once
per case at `c4fbbd6`, with complete negative evidence and successful source holds.
Both slots were spent; only nonphysical engineering followed that campaign until
the fresh explicit approval below. No unapproved episode, training, checkpoint
loading, paid GPU, push, merge or migration occurred.
Neither unused wall nor any historical attempt count grants new native permission.

After disclosure that those two slots were already spent, the user explicitly
approved two additional fresh attempts on a new shared three-hour clock. Those
LF/RF retests execute at `ef10278`, each reaching 75 alignment intervals before
command 76 rejects the coupled task-position error. Both new slots are also spent;
the previous campaign and its accounting remain unchanged. No controller refinement
or extra native job was performed. See the [prior qualification and engineering
report](macro1-alignment-qualification.md).

Branch: `feat/functional-climbing-system`.
Worktree: `/home/yuchan/Desktop/project/boulder_prototype-functional-climbing`.
Base: `ddd17bac82fafe614439a3f873f27c9112bb682e`.
Engineering checkpoint: `2960a54c24c4e5c3c093fe58da01c7c0fc0549f3`.
Native producer: `973b755`; final publication-only producer:
`fd08b9c925ddc72bdb48e3936ffd938119ca7d9a`.
All 40 physical source files were byte-identical across those historical producers.
The earlier architecture checkpoint is `fe33256`, based on `fa93223`. That
continuation integrated a new `contact_reference.py` module, bringing its physical
source inventory to 41 modules. The latest contact-controller inventory has 43.
Compiled benchmark worlds, seeds, actuator/contact limits and closed results remain
unchanged. Reference protocols and timing variants are explicitly declared, not
retroactive revisions of the historical evaluation.

The functional acceptance criteria still require a real connected hand/foot climb,
actual contact separation/acquisition/loading, continuous state and references,
valid support, stable final readiness and a native-recording-backed demonstration.
Those criteria are **not met**. A literal native failure recording is available,
but it is not a qualified functional-climbing demonstration.

## Capabilities And Boundaries

| Capability | Starting Evidence | This Checkpoint | Still Required |
| --- | --- | --- | --- |
| Hands and legacy short climbs | Historical native successes in bounded fixtures | New hand source/nominal preflight verified; standalone native comparison blocked before launch | Freshly authorized native hand qualification; no inherited success |
| Recent revised foot transfers | Prior foot negatives remain preserved | Earlier dynamics candidates separate LF; final LF/RF fail UNLOAD at 5.014 s | Robust contact-mode/force-aware control, then complete landing/loading/readiness |
| Foot timestep coverage | Historical 2 ms negatives remain unchanged | Autonomous work uses declared 1 ms cases; no new foot transfer qualifies | New authorization and explicit timestep qualification |
| Connected execution | One-shot session with exact boundaries | Native dependent jobs remain blocked by failed foot qualifications | Same-controller complete foot parents and real connected goal execution |
| Whole-body safety | Source gate and new outboard task | Native gates remain authoritative; unsafe/unresolved commands fail closed | Predictive feasibility and successful sustained movement, not just bounded prefixes |
| Adaptive/dynamic movement | No incremental learned capability benefit shown | No additional learning or speculative skill hierarchy | Future STATIC, DEADPOINT/DYNO and adaptive/recovery work |

Historical successes belong to their old controller/model/request evidence. They
do not validate measured-root tracking, timed preparation or a new route.

## Historical Contact-Control Outcome

The [contact-control qualification and formulation report](macro1-contact-control-qualification.md)
records the preceding actual physics at unchanged producer `10245cf`, not synthetic
continuation. Each source owns 2000 native intervals and each action 973; total
native/fatigue ownership is **5946/5946**. Both return complete negatives before
issuing command 974, with 27 ms left in the immutable alignment horizon. Both feet
retain source contacts; no unloading, liftoff, target acquisition or transfer
readiness occurs. Neither safety-compliant motion nor a reference proposal is a
completed alignment or climb.

The campaign's 58-file / 188540707-byte tree is sealed, independently audited and
byte-preserved alongside all three historical native trees. Exactly two slots
were spent; the conditional third role is blocked, not permission for a retry or
another physical job. Original native calls cost 0.388572452 s versus 788.077101 s
of charged episode wall; runner-to-seal elapsed is 4316.400841 s, sampled whole-tree
peak RSS 763916288 bytes. No controller refinement occurred.

The post-publication directional FK bound excludes the original next-knot task
tube at the actual measured root by about 11.662 micrometres. Holding only the
previous input root admits the same motor/task/deadline contract. Instantaneous
force/torque braking witnesses suggest model-level body-control authority, but
do not establish compliant stopping or an executable future reference trajectory.
Investigate contact-consistent acceleration/force control with body-momentum
feedback and prospective stopping; do not relax limits or extend deadlines.

## Earlier Alignment Outcome

This physical result predates the subsequently approved contact-control campaign;
its failure artifacts and spent accounting remain unchanged.

The [earlier alignment qualification](macro1-alignment-qualification.md) at `ef10278`
remains preserved. Both exact preflights pass under 1800 s; both native
sources pass, then both moves reject command 76 after 75 accepted alignment intervals.
No release or later phase occurs. Native/fatigue ownership totals **4150/4150**.
The limiting LEFT_FOOT reference error is **0.253544 mm** against the unchanged
approximately **0.250000 mm** task budget, including RF's stance foot. Translation
lag of 0.117734 mm and rotation-induced displacement of 0.139871 mm combine beyond
the task budget despite each being individually smaller. This is not measured
foot error or lost support. No controller change is made after the run.

The campaign is sealed at `outputs/functional-macro1-alignment-native-v1/`, with
two complete negatives and no unconfirmed attempts. Its 54-file tree is preserved,
as are the prior 53-file and older 122-file trees. Independent auditing confirms
startup safety, retained source support, fatigue ownership, absent liftoff/landing/
loading/readiness and the final publication chains. Remaining work is a coupled
task/motor-admissible governor contract, then separately authorized full foot
qualification and connected execution, not another milestone or automatic retry.

Post-publication negative regressions reproduce both exact command-76 rejections
and the coupled rigid-root error without native stepping. That checkpoint's selection
passes **950/950 checks across 45 guarded shards**, zero failures/errors/skips/guard
violations, in 1283.167 s under unchanged limits. All 226 current inputs match the
before/after freeze; all 41 controller modules remain identical to the native
producer. An earlier static run stopped on the inventory assertion still expecting
44 modules after adding the 45th; its failed receipt remains preserved, and the
inventory test explicitly includes the new module. Neither run is a native retry
or a green unrestricted-suite claim.

## Prior Native Outcome

The [two-case physical result and feedback-budget report](macro1-native-continuation.md)
records source-bound execution, independent audit, timing, preserved evidence and
the subsequent static-only controller correction within this same Macro 1.

Both LF/RF source holds complete 2000 native intervals with peak hinge speed
**0.094991 rad/s**, below the unchanged 1 rad/s ceiling. Each move then integrates
one SOURCE_ALIGNMENT interval and rejects the next reference proposal. Neither
foot releases or lands. Total native/fatigue ownership is **4002/4002**, with no
recorded ROM/motor/external-force/root-actuation/warning/clock violations.

The immediate blocker is a nominal-only anchor rotation envelope with zero online
reserve. A **2.407514 microradian** governor lag exceeds that frozen-root envelope
despite passing ordinary task tracking. The post-run fix composes nominal alignment
error with a bounded tracking reserve and retains the same terminal 0.25 mm /
0.001 rad limits. Both actual rejected boundaries admit static proposals under the
revised contract; excess errors and forged reserves still reject. Capture envelopes
and physical success gates are unchanged. This is **not native validation of the
revised controller**.

That native campaign is sealed at `outputs/functional-macro1-continuation-native-v1/`:
**2/2 attempts spent**, one invocation, no retries or unconfirmed attempts, no
qualified transfer and no functional demonstration. Shared wall is **3409.780 s**,
below 10800 s. Its 53-file evidence tree and the older 122-file tree are byte-preserved.
No native worker remains active.

Raw physics-call wall totals **0.258480032 s** versus **591.249576 s** of charged
episode-worker wall; the non-step remainder includes planning, control, contacts,
audit, imports and serialization, not exclusive PD control. The new correction
passes **948/948 selected nonphysical checks in 44 guarded shards**, not a newly
green unrestricted native suite. Any native retest, including the same LF/RF cases,
requires fresh explicit authorization; remaining time does not replenish slots.

An additional guarded diagnostic at unchanged controller `9c56e70` passes all
1000 alignment commands and 20 source-stabilization commands per LF/RF case,
including exact stopped-reference handoffs. After the two literal boundaries it
uses previous-reference motors and a frozen last-observed root, not native motion
or support/readiness evidence. The 225-input regression binding and both sealed
native trees remain unchanged; no extra episode or approval was created. See the
full report's [synthetic alignment follow-up](macro1-native-continuation.md#follow-up-full-synthetic-alignment).

## Backend Architecture Decision

The [backend and performance audit](macro1-backend-architecture.md) is a major
architecture decision within this same Macro 1. Actual physics/control execution
uses native CPU MuJoCo; historical learning uses CPU PyTorch/SB3 with native MuJoCo
environments, not MJX, Isaac or Genesis. Dependencies and EGL are not backend-use
evidence.

Retain native MuJoCo as the validation oracle. A later device-resident learning
fork should evaluate MJWarp, directly or through headless Isaac Lab/Newton, with
Genesis as an alternative. The local GTX 1660 has 6 GiB / SM 7.5: Isaac Sim's
RTX/16 GiB stack is unsuitable, but current Isaac Lab's separate Newton-only path
must not be rejected on that basis. Software/driver compatibility and task memory
remain to be tested. No accelerated backend was installed, simulated or trained.

The earlier guarded static audit measured about 0.053 ms per forward solve (not a step),
38.087 ms for interval geometry and 41.400-54.093 ms per reference proposal.
Raw step time was unmeasured during that no-new-runs assessment. The subsequent
authorized execution collected it without extra physics calls, as reported above.
Cross-engine SPS remains unmeasured. All 41 source modules matched `2085129` at
executed producer `c4fbbd6`; the post-run static-only patch changes the reference
budget, not the benchmark model or actuator/contact limits.

The two dispatches stayed unspent during the audit, then were explicitly rebound
to the harness and executed under the latest user authorization. They are now
exhausted; no extra authorization or replacement episode is implied. The audit's
944-check result remains historical. Current post-run regression is the 948-check
selection above and still does not make the unrestricted full suite green.

## Historical Native Outcome

The user approved the exact ROOT manifest, twelve total dispatches, a shared
four-hour clock, two workers, 4 GiB whole-tree RSS, 3000 s per episode, and a final
900 s publication reserve. Four fresh, independently preflighted refinement slots
were included. This was execution authorization, not another proposal.

Campaign: `outputs/functional-qualification-plan-v1/`.
ROOT manifest SHA-256:
`19069720f26375cfa008a922b9471454cb6a056d039bce931b8354ed1609254a`.
Original start: `2026-10-26T00:57:41.342110+00:00`; original monotonic interval:
`4464045.182592009` to `4478445.182592009`.
The approval, start, failed attempt and original limits were not replaced.

| Dispatch | Outcome | Native Source / Action Intervals | Charged Wall |
| --- | --- | --- | --- |
| Original `LF-bench-2ms` | `UNCONFIRMED_SPENT`; bootstrap before model/session, no physical verdict | Zero integration inferred from archived source/log boundary, not a historical counter | 3000 s |
| `refinement-1`, role LF 2 ms | `REFERENCE_TRACKING_INFEASIBLE` during LIFT, plus whole-source speed failure | 1000 / 3128 | 273.969661 s |
| `RF-bench-2ms` | `CONTACT_LOSS` during LIFT, plus whole-source speed failure | 1000 / 1366 | 235.598298 s |

Both fresh jobs independently passed their exact static preflights with an explicit
one-second launch bridge. The spent original LF request retains its two-second
bridge. The refinement is not a retry, and there is no matched native two-second
result demonstrating that shortening the bridge improved or worsened execution.

The first worker failed because the nonphysical import fence rejected MuJoCo's
first `_functions` import. The pinned, independently audited administrative repair
preloads native exports only after verified episode authorization. Static/render
workers retain no-step guards; audit workers retain their native-import ban.
Workers now sample self RSS while the parent still checks the whole process tree.
Read-only canonical procfs metadata has a narrow fast path; checkpoint and write
fences remain in force. No generic native-crash recovery was introduced.

The original LF attempt remains unconfirmed, charged 3000 s, and cannot qualify a
role or dispatch again. A further **2995.921389 s nonrefundable debit** shortens the
effective deadline to `4475449.261202916`, approximately `04:07:45.420721 UTC`.
Generation 0001 preserved the failed ledger/log/audit and all physical sources;
it did not restore a budget or adopt interrupted physics.

### Measured Blockers

1. **Startup support loading:** both episodes share the identical two-second
   source history. Both ankle-pitch joints reach approximately **1.498097 rad/s**,
   above the unchanged **1 rad/s** whole-source qualification ceiling. The seed
   is geometrically admissible but not initially at force equilibrium: initial
   vertical reactions total about 239.505 N against 768.123 N body weight. The
   existing zero-start 0.2 s feedforward ramp leaves support compensation low
   during the initial motion. Final-window static convergence is real, but does
   not erase the transient. Longer settling alone cannot qualify this history.
2. **LF measured-root acceleration:** at absolute time **8.256 s**, the next
   `left_hip_roll` reference needs approximately **2.389608 rad/s^2**, exceeding
   **2 rad/s^2**. IK converges and declared root-correction limits pass; the
   controller correctly rejects before another interval rather than clip the
   joint or reset reference history. The rejected target is early ascent, not
   the landing endpoint. Its joint acceleration was reconstructed from saved
   reference/root inputs; the peak joint detail is not itself persisted in the
   original runtime error metadata.
3. **RF achieved stance geometry:** at absolute time **4.732 s**, the supporting
   left shoe contacts the retained LF target's side face, approximately **20.643 N**
   in the fresh endpoint solve. This is forbidden side support, not a valid STEP
   landing. Both targets remain in the exact declared RF world. Static reference
   clearance does not certify achieved stance clearance.

Both moving feet actually separate at approximately **4.618 s**, after the unload
gate, with no recorded source recontact. Neither reaches qualified touchdown,
loading or final readiness; zero moves complete. This is progress in observing
real liftoff, not a successful transfer or proof of global physical infeasibility.

The startup owner `static_control.py` was protected by that campaign's frozen refinement scope.
Changing that owner, widening its allowlist, duplicating an owner to evade the
scope, relaxing limits, or omitting startup samples was not attempted. A future
repair needs deliberate source-support startup control plus dynamically feasible
world-reference correction and achieved stance clearance. A duration-only change
does not address all three blockers. Remaining slots were not spent on known
unqualified sources; 1 ms, connected C/D and six/eight jobs stayed unreleased.

### Publication And Cost

Latest sealed report: `outputs/functional-qualification-plan-v1/reports/0003.json`.
Publication-only generation 0002 has manifest SHA-256
`af2133f68e4cfbb131788f398f37ef31881182df046b9843b4060012653911bb`.
It changes only the harness and regression test, not configuration or physics.
Invocation 0003 selects already-spent IDs and launches **no new native episode**.

The offline audit found report 0002's nested ledger checksum stale, although its
authoritative ledger, outer checksum and seal were valid. The fix embeds the exact
ledger read back after publication, rather than its mutable in-memory predecessor.
Report 0002 stays byte-for-byte preserved. Report 0003's nested ledger is identical
to authoritative `execution.json`, and both checksums and the final seal verify.

| Measurement | Final Sealed Value |
| --- | --- |
| Dispatches | 3/12; one unconfirmed, two complete negatives; zero qualified roles |
| Actual integration / fatigue ownership | 6494 native intervals / 6494 fatigue updates |
| Simulated time | 12.988 s; 2000 source and 4494 action intervals |
| Shared observed wall through ledger | 6262.172658 s, including engineering and publication |
| Conservative wall including bootstrap debit | 9258.094047 s; 9258.858611 s through seal preparation, below 14400 s |
| Sum of attempt wall charges | 3509.567960 s; not a replacement shared clock |
| Peak sampled whole-process-tree RSS | 531513344 bytes, about 506.9 MiB, below 4 GiB |
| Peak observed root speed | 0.067123 m/s linear; 0.238147 rad/s angular |
| Peak recorded actuator torque | 57.307267 Nm |
| Recorded ROM/motor violations, external/root force injection, warnings, clock errors | Zero |

Final ledger SHA-256:
`eff3413771cc16864e6a8bc421715b1d9fb9b207ca013f02db6a1c58f90b7937`.
Final report SHA-256:
`1b19c573fa840e589053bcffeee9af799c88d12ca142e0209ec6eaf3cbc22380`.
Final seal SHA-256:
`8aa579cc54f9ac1ffac46705fc5d9d9c207e9304f15b5e02582b6a18bd6413a1`.
All 100 generation-0002 preserved ancestral hashes and all 40 physical source
hashes independently match. The physical-source map remains
`56cfbc5c8484b94f28e7db2cab5383afa85c368b7812227f3bd1418b6b290569`.

The [representative LF failure video](../../outputs/functional-qualification-plan-v1/renders/0003/artifacts/representative-failure.mp4)
contains 248 frames at 30 fps, 1280x720, 1x time. Its SHA-256 is
`79013a0baa0a71ea685ec4ef4dd0fa855101ad20861abd4961fd8993135a0d09`.
Frames select literal native samples at or before their cursor, at most 20 ms old;
there is no interpolation, force reconstruction or integration during rendering.
The exact terminal state is in the separately hashed endpoint PNG, not necessarily
the last video frame. First/final PNGs were visually inspected: the full body and
feet fit the view. The first frame's generic **"Settled source"** caption at zero
seconds is misleading for the unsettled seed and must not be used as readiness
evidence. This is a failure demonstration, not naturalness or climbing certification.

Every-tick counters/extrema cover all integrated intervals, but full-rate states
are not archived; the two NPZs retain 654 literal samples. Source applied-contact
queries cover 0/2000 intervals, and applied hand-validity samples are absent during
actions. Endpoint contact coverage is complete. These declared gaps are not filled
by recomputing forces. Bootstrap zero integration is supported by source/log
ordering, not historical instrumentation. `evidence_complete=true` refers to the
sealed publication; `physical_evidence_complete=false` and
`functional_demo_qualified=false` remain authoritative.

The local machine-readable handoff is
`outputs/functional-climbing-completion-v1.json`, SHA-256
`a7f0121b900a50af3257023f77020289ac7443ec75b93542373179ceac1747e4`.
Outputs remain local ignored artifacts, not files shipped by the documentation commit.
The following read-only check verifies the entire closed artifact inventory without
applying its historical source freeze to the deliberately revised current sources:

```bash
PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 \
  /home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/bin/python -B -c \
  'from scripts.preflight_functional_architecture import OLD, OLD_ANCHOR, inventory; s=inventory(OLD); assert (s["file_count"], s["bytes"], s["aggregate_sha256"]) == OLD_ANCHOR; print("Closed native artifacts unchanged; no native execution")'
```

## Previous Continuation Checkpoint

This remains Macro 1. No native episode, integration, training, paid GPU experiment,
push or merge occurred during this integration. The previous native campaign stays
closed; none of its attempts, clock, charges or approvals is reused.

### Recovery And Decision

The stalled duplicate-geometry investigation was not restarted and no new subagent
was launched. Inspection found the completed reference/capture/load changes and
small already-written geometry-reporting changes in the worktree. All were preserved.
The geometry optimization is not a functional prerequisite; further optimization
and performance investigation are deferred. Existing edits were reviewed and tested,
not treated as evidence of physical motion or a reason to weaken resource limits.

Two stale assertions compared compact and full diagnostic metadata byte-for-byte.
They now verify identical physical bounds, verdicts, reference histories and pair
coverage while explicitly checking the diagnostic-contribution omission flag.
A full departure-window test was moved unchanged to its own guarded shard after
the combined module exceeded 300 seconds. Both feet, all samples, all pair checks
and all assertions remain; neither coverage nor timeout limits were reduced.

### Unified Reference Contract

The selected implementation uses one shared, nonintegrating continuation planner
and the production coordinated sampler. It does not introduce another stepping
owner, fabricate contact forces, or replace measured physical state with a plan.
The following alternatives were considered:

| Approach | Decision |
| --- | --- |
| Immediate measured-anchor/endpoint IK | Rejected: reproduces the approximately -1144 rad/s^2 source discontinuity and overwrites LOAD leg continuity |
| Constrained differential IK / whole-body reference optimization | Credible next extension for more difficult posture/contact tasks, but adds solver and task-priority work not required to resolve these demonstrated boundaries |
| Full inverse-dynamics contact control | Deferred: substantially larger compliant-contact and force-transition validation burden; not justified before testing the admitted reference pipeline |
| Explicit, globally checked continuation through the existing owners | Implemented: preserves incoming motor history and admits source alignment and event-time capture with exact nonlinear checks |

`ContactContinuationSpec` declares a one-second source alignment and a maximum
one-second capture-reference stopping budget. `plan_contact_alignment()` starts
from the exact incoming `q_ref`/`qd_ref`, not measured motor coordinates. Its
intermediate controller targets and nonincreasing reference-error envelopes are
bound to the checked curve and fixed physical anchors. The original physical
capture, compression, slip, support and readiness gates do not change. Both archived
source boundaries pass full one-second alignment on the 1 ms reference grid.

`plan_contact_capture()` carries incoming reference position, rate and supplied
acceleration. It tries a finite longest-first set of reference-stop horizons within
the declared maximum: 1, 1/2, 1/4 and 1/8, quantized to the native grid. Each
candidate passes motor/braking ROM, the unchanged 0.5 rad/s and 2 rad/s^2 adapter,
anchored reference envelopes, geometry and a stopped terminal hold. Rejected
candidates retain their offending knot, residual and budget. This is bounded
reference planning, not a guaranteed physical deceleration or a native retry.

The earliest evaluated capture retains its old one-second rejection at knot 371:
0.250164 mm exceeds the unchanged 0.25 mm reference envelope. Its selected
0.5-second stop passes, with a maximum reference position residual about 0.056484 mm.
Middle and late windows use a valid one-second stop. No candidate widens a physical
gate, clips the trajectory, changes the canonical target, or extends a deadline.

Crucially, **reference stopping is separate from physical loading**. LOAD always
retains the original **two seconds** and the full two-second three-/four-contact
feedforward blend. After the reference stops, the same accepted history holds for
the remaining LOAD intervals; it is not snapped to endpoint IK or reset to measured
joints. SETTLE admits the produced stopped reference instead of independently
retargeting a measured pose. Native acquisition and fresh final readiness remain
mandatory in any future physical execution.

The new candidate explicitly declares the 0.55 timing variant of the previous
18-second flight: 1.1 s bridge, 4.4 s lift including 1.1 s separation hold, and
4.4 s reach. Source alignment and maximum capture-reference budgets remain one
second; physical LOAD remains two seconds. Worlds, retained holds, seeds and final
contact goals are unchanged. This is not a relabeling of the previous slower run.

### Clearance Scope

The 20 mm root-correction allowance is not used as a tracking-error tube.
`assess_interval_clearance()` uses analytic primitive support planes, projected
hinge displacement bounds and ancestor-axis rotation remainders for one command
interval, retaining world/self pairs, masks, exclusions and unused holds.

At the canonical RF source, the original actual-speed caps of 0.10 m/s root-linear,
0.50 rad/s root-angular and 1 rad/s hinge produce a **2.376984 mm** minimum lower
bound at 1 ms, exceeding the required 1 mm margin. At 2 ms the lower bound is
**-0.250913 mm**; LF has one failing foot/hold pair and RF has two. Those negatives
remain, rather than removing the obstructing hold or changing the limits. The
focused proposal therefore uses the existing 1 ms benchmark worlds explicitly.

This guarantee is **conditional on the actual speed caps holding at every instant**,
pose continuity and the declared numerical allowance. Endpoint speed guards do not
prove those continuous assumptions. Intended contact pairs receive their existing
nominal geometry checks, not robust support certification.

The own-source departure corridor remains explicitly `UNCERTIFIED`. It is not an
intended contact/support permission: native source-recontact guards still abort,
reference gap progress is checked, only the original numerical allowance applies,
and the fixed bridge-end deadline requires at least 1 mm clearance. Other retained
unintended pairs retain the full interval-clearance check. In the synthetic runs,
both departure endpoints reach 10 mm. This does not prove physical non-recontact.

### Verified Current Tree

| Evidence | LF 1 ms | RF 1 ms |
| --- | --- | --- |
| Actual preflight wrapper | `READY_FOR_NATIVE_REVIEW` | `READY_FOR_NATIVE_REVIEW` |
| Wrapper wall time, below 1800 s | 1344.447 s | 1414.997 s |
| Peak sampled analysis-process RSS | 256512000 bytes | 252940288 bytes |
| Accepted reference commands, shared prefix plus three capture branches | 24300 | 24300 |
| Eligible pairs per interval | 358 | 379 |
| Interval-pair checks | 8699400 | 9209700 |
| Sampled support poses, including boundary repetitions | 1243 | 1243 |
| Maximum reference speed / acceleration | 0.313061 rad/s / 0.981287 rad/s^2 | Same |
| Maximum sampled support motor utilization | 0.933942 | Same |
| Capture-reference stops, early/middle/late | 0.5 / 1 / 1 s | Same |
| LOAD duration in every branch | 2 s | 2 s |
| Final reference rates in every branch | Exactly zero | Exactly zero |
| Native steps / episodes / guard violations | 0 / 0 / 0 | 0 / 0 / 0 |

Artifacts are `outputs/contact-continuation-lf-v4/` and
`outputs/contact-continuation-rf-v4/`. They exercise the actual future campaign
preflight wrapper, including startup assessment, source interval clearance, archived
alignment, the production reference sampler, capture windows and final holds.
Synthetic measured joints follow the prior accepted reference with a frozen root;
contact events are declared inputs, not observed contacts or replayed dynamics.

Support is independently assessed at **20 ms plus phase/event/end boundaries**,
not every reference knot. Some LOAD reference poses use explicitly hypothetical
canonical target-patch allocations inside the declared geometric tube. Those are
not applied forces, evidence of touching, native compression or contact maintenance.
The physical owner still requires real touchdown, admissible own-target pressure,
friction/slip, acquisition and readiness. All physical-success and native-verification
flags remain false in these nonphysical artifacts.

`outputs/contact-continuation-nonphysical-v5/report.json` records **933/933 selected
checks in 42 isolated sequential shards**, zero failures/errors/skips and zero guard
violations, in **1134.760 s**. Longest shard: **214.070 s**, below the unchanged
300 s cap. Peak sampled worker-tree RSS: **1821261824 bytes**, below 2 GiB; total
wall is below 1800 s. This is not a green unrestricted repository/native suite.
The named legacy core-37 integration exclusion remains disclosed.

All **222 current source/config/dependency inputs** match before/after snapshots
from both current preflights and the regression. Canonical source-map SHA-256:
`92260de1bae7c189ee7044cd8f7483d5071fc96d435452c9d045b0aebf096701`.
Sixteen current diagnostic payload checksums and fourteen listed artifact hashes
verify, as do exact job/goal bindings and the original fixture identities. Regression
JSON is source-bound but has no producer payload checksum; its raw audit-time SHA-256
is `e914c466364989e48062c136070085351f23067748e2b4763bd93a45c7ac4dbd`.
All 122 closed-campaign files remain byte-identical to the historical aggregate
`9f13b8fd4bef52f4f2ce39b458ec6961bbcfd1b4001fef9971ca42257ddbb97b`.

Earlier failed/incomplete reports are preserved: the slower timing's RF wall-cap
failure, the fixed-horizon capture rejections, stale metadata expectations, and
oversized test shards are not retroactively marked successful. The current capture
and LOAD changes postdate the earlier 923-check pass; the 933-check run covers them.
No further optimization or stalled investigation was restarted to obtain this result.

Reproduce only the current guarded nonphysical work from this worktree with fresh
output directories. These commands do not invoke the native campaign runner:

```bash
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/bin/python
"$PY" -B scripts/run_reliability_tests.py --run \
  --output outputs/contact-continuation-nonphysical-recheck
"$PY" -B scripts/preflight_contact_pipeline.py --run \
  --config configs/functional_climbing_native_continuation_v3.json \
  --jobs RF-bench-1ms --output outputs/contact-continuation-rf-recheck
"$PY" -B scripts/preflight_contact_pipeline.py --run \
  --config configs/functional_climbing_native_continuation_v3.json \
  --jobs LF-bench-1ms --output outputs/contact-continuation-lf-recheck
```

### Native Qualification Proposal

`configs/functional_climbing_native_continuation_v3.json` defines the focused
two-dispatch scope: exactly LF/RF 1 ms, with the tested worlds, goals and controller
settings. The user approved these two dispatches; they remained unspent during the
backend audit, then were executed under the separate binding reported above. The
original committed plan-only manifest remains
at `outputs/functional-macro1-continuation-v3-plan/manifest.json`; no execution
receipt, clock, attempt or ledger was created during the assessment.

| Proposed Bound | Limit |
| --- | --- |
| Total fresh dispatches | 2, including incomplete attempts; no refinement slots or automatic retries |
| Shared wall ceiling | 10800 s / 3 h, including setup, preflight, execution and publication |
| Episode / per-job preflight ceilings | 3000 s / 1800 s |
| Concurrency / BLAS | At most two workers, one BLAS thread each |
| Whole-process-tree RSS | 4 GiB |
| Publication/audit reserve | 900 s |

Measured preflights take about 22-24 minutes per job. Two full 50-minute episode
reservations, startup/control overhead and publication justify the conservative
three-hour ceiling; these are not measured simulation throughput or a success
promise. Actual execution, native traces and rendering remain subject to that
single future clock and explicit manifest-bound approval. No approval or native
start clock is created by this engineering work.

Acceptance must require real source safety throughout startup, actual release with
no recontact, admissible touchdown, uninterrupted two-second loading, native
acquisition and stable final readiness, with unchanged motor/contact/force limits
and exactly-once fatigue ownership. A raw status or a successful video is not
sufficient; incomplete work is spent and cannot be retried automatically.

Connected/longer continuation jobs in the broader engineering draft remain
non-executable: their full continuation preflight is not implemented/admitted.
No mixed-sequence capability, revised-controller native foot success, physical
tracking bound, naturalness or Macro 1 completion is claimed. After the backend
assessment, actual qualification should resume only with execution direction and
an appropriately frozen producer. Its physical outcomes must drive subsequent work.

## Previous Architecture Checkpoint

The `fe33256` checkpoint was a continuation of Macro 1, not another milestone or a
continuation of the closed native campaign. Its authorization permitted controller changes, static
compile/FK/IK/forward/inverse/distance diagnostics and guarded tests, but no native
integration, episodes or training. No new native budget is requested at this checkpoint.

### Root Cause And Assessment

The contact/physics ownership foundation is reusable: its native guards detected
real failures, state/reference boundaries remain explicit, and no alternative
simulator or artificial support is necessary. The current composition of geometric
references and impedance control is **not yet a reliable climbing architecture**.
The missing contract is dynamically feasible, contact-consistent reference
preparation and continuation, not another high-level benchmark-specific recipe.

| Pipeline Boundary | Failure Mechanism | Architectural Response |
| --- | --- | --- |
| Seed admission -> source control | Geometric contact admission does not establish equilibrium; zero-start support ramp leaves large initial acceleration | Assess the actual active-contact forward solve and bounded motor preload before integration |
| Measured root -> motor reference | Exact instantaneous Cartesian correction can exceed joint acceleration despite tiny displacement/IK error | Govern a coherent generation-root trajectory, correct both legs, report raw-root residuals, retain the hard motor gate |
| Nominal geometry -> achieved stance | A 5 mm retained-hold gap can disappear under supporting-shoe tracking error | Whole-body articulated error/segment envelopes and actual-geometry checks; reject insufficient evidence |
| Source reference -> fixed stance task | Settled measured joints need not equal the incoming impedance reference | Explicitly diagnose the handoff; do not jump references or recapture drifting anchors |
| Flight endpoint -> landing | A nominal endpoint does not establish a feasible lag-unwinding/capture/loading continuation | Keep continuation unresolved and native dispatch blocked until a contract is admitted |

The implementation therefore adds opt-in layers to the maintained owners rather
than replacing the simulator or weakening safety. A more substantial contact-aware
reference-preparation/continuation design is still needed at the last two boundaries.
Static evidence cannot decide whether the revised preload will settle to a suitably
compatible source; that future physical behavior remains unmeasured.

### Implemented Capabilities

**Startup:** `StaticStartupSpec` and `assess_static_startup()` in `static_control.py`
evaluate the unchanged admitted seed, actual hand equalities and native compliant
contacts on disposable copies. Full support preload and bounded finite-difference
motor optimization retain all free-root acceleration/residual rows. A **10% initial
total-torque reserve** is stricter than the original motor caps; it is not a changed
physical ceiling. A zero-reserve analytical comparison cannot execute a hold.

`execute_static_hold(..., startup=...)` remains the only static stepping owner.
An inadmissible assessment returns before a live command or integration. An admitted
preload has an explicitly nonzero first command, no invented prehistory, and a
declared 0.2 s smooth transition to the maintained feedforward with unchanged gains.
There is no claim of global torque slew, equilibrium, future reserve or stability.
Opt-in whole-source speed guards retain the original 0.10 m/s root-linear,
0.50 rad/s root-angular and 1 rad/s hinge ceilings. Separate interval accounting
retains extrema and bad intervals even when an endpoint guard aborts.

**References:** `FootPathSpec(tracking_mode="coordinated")` configures the new mode;
`CoordinatedFootState` carries its immutable accepted generation-root pose/rate and
fixed source foot anchors. The raw measured
root is checked against the original anchor **before** governance. A second-order
SE(3) proposal bounds generation-root rates, accelerations and lag, then solves both
legs at the same scratch root. It does not copy measured joints into `q_ref`, actuate
the root, move targets, delay the phase clock or clip motor coordinates.

`foot_reference_goal()` still enforces 0.5 rad/s, 2 rad/s^2, desired/braking ROM and
exact maintained-shaper reproduction. Root-trajectory bounds alone do not imply
motor feasibility. Original-target/raw-root position and full-SO(3) residuals remain
separate from governed-root IK error and achieved physical error. Stance/landing
reference envelopes are 0.25 mm / 0.001 rad; ordinary swing envelopes are 2 mm /
0.01 rad. These are new reference-rejection contracts, not enlarged native capture
or contact tolerances. Failures identify the limiting joint and rejected proposal.

The same contract is used through SOURCE_STABILIZE, UNLOAD, flight, LOAD and SETTLE.
Anchors are captured at admitted primitive entry, **before** local SOURCE_STABILIZE,
and retained through its phase joins/replans; they are not refreshed to follow drift.
There is deliberately no unverified initial-alignment bridge in this revision.

**Clearance:** `assess_pose_clearance_envelope()` and
`assess_segment_clearance_envelope()` retain all compiled eligible world/self pairs,
including unused holds. Global articulated lever/chord bounds cover root error,
ancestor hinges, body/joint-anchor offsets and full primitive collider radii.
Only a proven common rigid root cancels for self pairs. Unsupported geometry/chains
fail `UNCERTIFIED`; a failed bound is local insufficient evidence, not global impossibility.

Segment bounds cover only linear root translation, shortest-SO(3) root rotation
and unwrapped-linear hinges between the supplied endpoints. Intended contacts retain
their strict nominal penetration checks but acquire no robust support certificate.
The coordinated sampler checks actual geometry and this conditional reference
segment before a command. Its zero tracking-error assumption does **not** certify
zero achieved error or physical swept clearance.

**Preflight and closure:** exact configuration/startup/request provenance now reaches
session construction, selection, execution adapters and receipts. Coordinated
preflight separates `nominal_reference_feasible` from `native_dispatch_ready` and
names missing handoff/tracking/landing contracts. The original ROOT manifest is
explicitly denied native run/refreeze/authorization by current code, before clocks,
locks or writes. No archived approval, ledger, report or result is edited.

### Static Evidence

Final receipts: `outputs/functional-architecture-diagnostics-v4/summary.json`.
The guarded diagnostics forbid public/private integration and rollout, actor and
checkpoint access, execution-owner calls and writes outside their new directory.
Static initialization happens only on fresh scratch data, without fatigue or clock
advancement; it is not a native source episode or a restored checkpoint.

All four exact LF/RF 1/2 ms benchmark worlds preserve their original compiled XML,
seed, profiles, targets and contact/rise goals. The RF world retains the LF target.

| Static Startup Candidate, Same Four Sources | Peak Hinge qacc, rad/s^2 | Root Linear / Angular qacc | Peak Motor Utilization |
| --- | --- | --- | --- |
| Original zero-command boundary | 182.405481 | 7.614341 m/s^2 / 10.211289 rad/s^2 | 0 |
| Full support preload | 11.659347 | 0.966961 / 3.573893 | 0.468506 |
| Selected bounded preload | 2.883981 | 0.979389 / 0.625669 | 0.900000 |

The selected candidate's minimum physical motor margin is about **11 Nm**, but its
remaining margin to the already-reduced optimization bound is near zero. It improves
the weighted acceleration objective, not every component. These are **instantaneous
actual-model acceleration diagnostics**, not the reference-acceleration limit,
predicted peak speed, equilibrium or a validated repair of the 1.498 rad/s transient.
Free-root acceleration and inverse unactuated force requirements remain nonzero.

| Exact Clock, Both Sides | Nominal Reference Speed / Acceleration | Static Support Poses, Each Side | Geometry Samples, Each Side |
| --- | --- | --- | --- |
| 2 ms | 0.172183397 rad/s / 0.296837901 rad/s^2 | 9001/9001 | 18001 |
| 1 ms | 0.172183587 rad/s / 0.296840342 rad/s^2 | 18001/18001 | 36001 |

All four nominal curves/support assessments pass. Sampled minimum unintended
clearance is 5 mm; maximum static support motor utilization is about 0.933942.
Neither the nominal curves nor future fatigue/physical tracking are continuously certified.

Real-geometry synthetic reference tests use a **0.1 mm** minimum-jerk root-z change
over 0.1 s with fixed analytical fixture joints. LF/RF each accept 50/50 samples
at 2 ms and 100/100 at 1 ms, preserving both stance anchors and motor histories.
Maximum accepted motor speed/acceleration are approximately **0.013428 rad/s /
0.248563 rad/s^2**; maximum original-target/raw-root position residual is
**79.827 micrometres**. An abrupt 0.1 mm comparison rejects exact raw-root tracking
at the motor gate while the governed version accepts. This is a synthetic reference
stress test, **not a transfer, physical root response, or replay of missing native ticks**.

The same report preserves and reproduces the harder negative witnesses:

- LF's literal terminal boundary reconstructs `left_hip_roll` acceleration
  **2.389608186 rad/s^2**. The unchanged hard gate rejects it.
- Both literal post-source handoffs have incoming-reference/anchor mismatch about
  **0.633409 mm / 0.00383218 rad**. Immediate two-leg alignment requires
  `right_ankle_pitch` rate **-2.288822 rad/s**, acceleration **-1144.410770 rad/s^2**.
  It remains rejected before a command. No history reset or hidden alignment is added.
- The RF retained-target source gap is **5 mm**. A declared 20 mm translation-only
  error envelope gives a **-15.001 mm** lower bound, not robust clearance. The full
  20 mm / 0.05 rad stress allowance also fails other retained pairs. Correction
  allowance is not an achieved-tracking bound.
- RF's literal endpoint keeps its loaded side-contact negative. Its signed distance
  is about **-0.910 micrometres**; the strict envelope rejects it even though it is
  within the nominal inspector's 1 micrometre penetration tolerance. Actual archived
  side load, approximately 20.643 N, remains the authoritative native failure evidence.

The 20 ms archives are used only as literal boundary witnesses. There is no
interpolation, integration of saved velocities, dynamics restart, inferred new
fatigue/contact history or claim of full-rate archived measurement replay.

Final diagnostics take **758.069350 s**, with **243826688 bytes** peak sampled
current-process RSS and zero guard violations, under their 1800 s / 2 GiB caps.
The inherited 5.09 GiB `ru_maxrss` is launcher history, not analysis RSS. Caps are
cooperative sampled safe-point checks, not hard OS limits. All four jobs complete
their diagnostics but remain **BLOCKED**, with `native_budget_request_ready=false`.

### Regression And Preservation

`outputs/functional-architecture-nonphysical-v3/report.json` passes **793/793 selected
checks in 34 isolated sequential shards**, with no failures/errors/skips or guard
violations. Wall time: **514.989517 s**. Peak parent-sampled worker-tree RSS:
**1370279936 bytes**, below 2 GiB. Every shard stays below 300 s; total stays below
1800 s. Both this run and the diagnostics retain the same complete 210-file source
inventory before/after, canonical map SHA-256:
`487c6b599b2c8d216a77178d30dd794f589e49c248b8f9a72c1dd769c012e4e6`.

New coverage includes reserve/atomic startup rejection, interval/fatigue ownership,
governor epochs and immutable handoffs, both feet/clocks, quaternion double cover,
motor/braking constraints, retained-world geometry, segment interiors, conditional
envelope arithmetic, source/request plumbing, closed-campaign denial and plan-only
imports. Ordinary Gym construction still has nine holds, 37 actions, schema-2
observation shapes and no new engineering options; no learned-policy equivalence
under the new controller is asserted. Legacy startup, nominal/measured-root modes,
gains, model, capture/load/readiness limits and high-level ABI remain unchanged by default.

Earlier consolidated test runs remain failed: v1 stopped at 35/793 because a test
compared guard classes across `__main__`/module imports; v2 stopped at 54/793 because
a second stale class reference remained. Both guards were replaced with checks of
the installed marker/function identity, not weakened integration guards. The final
v3 run passes. Diagnostics v2/v3/v4 are preserved; only that test changed between
them, and the final v4 freeze matches the final regression exactly.

This remains **selected nonphysical regression**, not a newly green unrestricted
repository/native suite. The historical full-suite failure and one explicitly
excluded legacy core-37 plan test remain disclosed. No native test is silently
classified as nonphysical or run to improve the count.

All **122 closed-campaign files / 42175219 bytes** remain byte-identical, aggregate:
`9f13b8fd4bef52f4f2ce39b458ec6961bbcfd1b4001fef9971ca42257ddbb97b`.
The static diagnostic independently checks archived payloads and sealed links
without demanding that changed current sources equal their old producer freeze.
An independent read-only audit also recalculated 6957 stored unintended-pair lower
bounds with no discrepancy. That verifies stored arithmetic, not new physical distances.

The prior failure video was fully decoded again, its 248-frame/30-fps/1280x720
metadata checked, and a literal 5 s frame visually inspected. It stays failure-only;
no revised-controller video exists, and no new dynamics or forces were rendered.

To reproduce only the guarded nonphysical work from this worktree, use fresh output
directories. These commands install step/rollout fences before application imports;
they do not invoke the native campaign runner:

```bash
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/bin/python
"$PY" -B scripts/preflight_functional_architecture.py --plan
"$PY" -B scripts/preflight_functional_architecture.py --run \
  --output outputs/functional-architecture-diagnostics-reproduction \
  --config configs/functional_climbing_engineering_v2.json
"$PY" -B scripts/run_reliability_tests.py --run \
  --output outputs/functional-architecture-nonphysical-reproduction
```

### Consolidated Native Proposal

`configs/functional_climbing_engineering_v2.json` is a **new, unapproved campaign
draft within Macro 1**, not a new milestone or use of old slots. Its separate ID is
`functional-climbing-macro1-engineering-v2`; both authority flags remain false.
The plan-only source/request manifest location for the committed producer is
`outputs/functional-macro1-engineering-v2-plan/manifest.json`. It is generated only
after committing the implementation; no approval, native start clock, attempt,
ledger or episode is created for it.

The draft preserves exact benchmark families and goals, explicitly declares the
assessed startup/coordinated settings, and retains this staged release order:

1. Independently preflight LF/RF 2 ms sources and complete foot transfers.
2. Release each exact 1 ms counterpart only after its qualified 2 ms role.
3. Release connected D/C hand/hand/foot tasks only after all four feet qualify.
4. Release the original six/eight outboard tasks only after their declared native
   predecessors and full motion/clearance/support preflights qualify.

Prospective maximum ceiling: **12 total dispatches / four shared hours**, at most
two workers, one BLAS thread each, **4 GiB whole-tree RSS**, **3000 s per episode**,
**1800 s per preflight**, and **900 s publication reserve**. Eight primaries and at
most four explicitly preflighted refinement slots are included, not automatic retries.
These are proposal ceilings, **not a current budget request or authorization**.
Controller overhead and future dynamic tracking remain uncertain; long-job
admission must reserve their full caps rather than assume all jobs fit.

Before requesting any execution budget, engineering must admit a continuous
reference-to-stance initialization contract, a justified stance-conditioned error/
clearance envelope and a feasible original-target landing continuation. The current
preflight intentionally rejects readiness rather than using nominal green to skip
these obligations. A future request must refreeze the ready producer, name a fresh
output root, bind predecessor provenance and acceptance gates, and obtain explicit
approval. No training, paid GPU, physics resume, push or merge is proposed.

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
explicit authorization and `--authorize-native`. The later approval is preserved
at the campaign ROOT; config flags stay false. A command-line flag alone is not
approval, and the initial engineering checkpoint did not authorize itself.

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
campaigns reject ordinary refreeze. The single pinned pre-model bootstrap repair
above is an audited administrative exception, not general recovery permission.
Missing physical baselines cannot be invented after the producer changes.

Actual native evidence includes source/action/fatigue counters, exact boundary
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

At the final publication-only producer, all **136 pure orchestration tests** pass
in **204.034 s**, including a new first/later-publication nested-ledger regression.
These use fake workers/clocks and native-import traps, not new physics. The first
quiet verification invocation hit a 120 s tool timeout; its incomplete result is
not counted as a test pass or a native dispatch. The complete rerun above passed.
The earlier bootstrap/guard repair also passed 54 focused checks. These selections
do not retrospectively rerun the earlier 688-check selection or the full suite.

## Historical Approved Scope

The old eight-episode/two-hour proposal remains preserved as an unapproved candidate.
The executable macro config is `configs/functional_climbing_qualification.json`:

| Primary Role | Exact Task | Release |
| --- | --- | --- |
| LF/RF bench, 2 ms | Complete small-step transfers, exact declared worlds | Exact per-job preflight under the manifest-bound approval |
| LF/RF bench, 1 ms | Exact timestep counterparts | Qualified matching 2 ms parent plus exact 1 ms preflight |
| D/C connected, 2 ms | Three connected hand/hand/foot moves, mirrored qualities | All four bench qualifications under matching controller |
| Six outboard, 2 ms | Six actual moves, original explicit endpoint/rise | Both connected qualifications and full motion preflight |
| Eight outboard, 2 ms | All four tier-2 contacts through eight moves | Qualified six-transfer parent and tier-2 preflights |

Weak-B is not silently declared repaired or used as an executable primary while
its old deterministic local path failure remains unresolved. The macro substitutes
the explicit mirrored C task to prioritize physical contact-order/limb coverage,
not another profile-policy comparison. Historical weak-B negatives remain intact.

**Approved ceiling, not a success guarantee:** 12 fresh native dispatches total, one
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

The original eight-job estimate was 60-110 minutes. Full-discrete support, measured
feedback, 1 ms execution, versioned engineering fixes and demonstration publication
add uncertainty; plan approximately 2-3 hours with a hard four-hour stop, not a
promise that all conditional jobs will run or that a positive result will occur.
Do not run a deterministically blocked case or add work merely to obtain success.
No training, paid GPU, push, merge, historical budget carry-over or physics-state
resume is included. No new resources are requested automatically by the software.

## Next Checkpoint

The latest native campaign is sealed with exactly two complete negatives and both
approved slots spent. No worker remains active or further dispatch is scheduled.
Unused wall, incomplete movement and identical case names do not refund attempts.

The 1 ms condition passes native source safety but fails alignment continuation.
Its frozen-root preflight did not establish feedback robustness. The post-run
reserve correction admits the observed boundary statically, not physically, and
requires new explicit native authorization for any retest.
The historical requirement for 2 ms parents belonged to the closed proposal; the
new, separately authorized candidate explicitly prioritizes the valid 1 ms scope
and does not promote old 2 ms negatives. Connected/longer tasks remain blocked.
Only genuine native completion plus an audited recording can change this macro's
verdict to scoped functional success. No extra episode, training, paid GPU, full
simulator migration, push or merge is authorized. Connected and longer continuation
still require admitted preflights and actual physical qualification.
