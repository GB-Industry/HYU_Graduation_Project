# Macro 1: Dynamics-Aware Whole-Body Climbing Control

## Verdict And Scope

**Macro 1 remains IN PROGRESS.** This checkpoint implements a genuinely different
controller, not another command-974 reference repair. An explicit `DynamicsSpec`
selects a compliance-aware whole-body **total motor torque QP**, shared by source
holds, hands, feet and no-reset sessions. World contact/motion tasks, body intent,
angular momentum, native force authority, motor effort and braking authority are
considered together. The old raw-root motor-FK intersection is not its runtime
admission predicate.

No new native episode, integration, training, checkpoint loading, paid GPU work,
simulator migration, push or merge is authorized or performed. All current
evidence is bounded, guarded nonphysical work. **The new controller is not
native-qualified**, and no new liftoff, transfer, body rise or climb is claimed.
The last actual physics remains the two command-974 negatives at `10245cf`,
published at base `b76eb8c`; their evidence is immutable.

The implementation is in `src/boulder_v1/whole_body_control.py`. It is opt-in:
`NativeClimbingSession(..., dynamics=DynamicsSpec(), foot_path=<contact path>,
reference_continuation=<explicit deadlines>)`. Construction alone does not run
physics. Public sequence helpers propagate the same option, and an already
initialized dynamics continuation must supply its exact accepted history.

## Architectural Decision

| Approach | Assessment |
| --- | --- |
| More root filtering, IK, tube margins or solver iterations | Rejected: cannot repair absent body/force control; the old next-knot exclusion remains valid |
| Rigid-contact inverse-dynamics QP | Credible, but independently selected contact forces can disagree with the actual compliant feet and bounded point grasps |
| Full contact-constrained trajectory optimization / nonlinear MPC | Valuable for future contact/timing/stopping prediction, but substantially larger model/solver and contact-mode burden before basic feedback is qualified |
| Compliance-aware whole-body torque QP with native-owned hybrid phases | Implemented: uses the actual maintained contact model, fits the existing CPU/NumPy runtime, and closes body and force feedback without fictitious force authority |

The decision variable is the complete vector of **25 motor torques**, normalized
by original compiled capability. At each input the controller copies the exact
measured state, equality activations and warmstart to owned scratch, and queries
`mj_forward` under a baseline and bounded motor perturbations. This provides local
torque-to-acceleration and torque-to-contact-reaction maps. Every probe starts from
the same input; **none is a time step or a dynamics rollout**.

The QP penalizes root/body acceleration error, world effector acceleration error,
centroidal angular-momentum-rate error and a low-priority bounded posture guide.
Tasks use measured velocity, Jacobians and `Jdot qvel`. Angular momentum uses
MuJoCo's angular-momentum matrix; its configuration derivative is estimated by a
one-microsecond **kinematic** displacement on separate scratch. This does not
advance physical time. Hands have point/normal tasks, not a fictitious twist weld;
feet have full-orientation objectives, not welded contact constraints.

Hard inequalities include original motor effort, reserve, first-order velocity
and ROM barriers, compression/friction limits, measured hand capacities and an
instantaneous remaining-horizon braking-authority check. The QP uses QR-whitened
least squares and a bounded primal-dual predictor/corrector method. Supporting
planes handle hand-force and root-speed balls, with exact norm rechecks. At most
80 default QP iterations, eight cone refinements and three native-response
relinearizations are permitted. Unresolved results expose no consumable torque.

The candidate is then evaluated by another full, nonlinear copied-state native
solve. Actual predicted hand loads, foot admissibility/friction, unintended loads,
actuator effort and full floating-base dynamics balance must pass. There are no
freely chosen support-force variables, root actuators, foot moments or applied
body wrenches. A separated foot or unattached hand cannot be assigned fictitious
support. Predictions remain predictions, not observations from an owned interval.

The admitted **total** torque uses the existing validated direct-motor capability
path with zero additional impedance contribution. It is not added on top of
another PD term. This deliberately replaces the control law, not the motor gear,
strength, ROM, contact coefficients or numerical solver. Runtime instrumentation
still sees the actual live command; scratch validation does not count as a live
command or a native interval.

## Tolerance Rationale

The old 0.261662 mm lower bound versus 0.250000 mm limit proves something real:
there is no admissible **old-formulation next reference knot at that measured
root, motor history and deadline**. It does not prove that physically stabilizing
the body through admissible torque is impossible.

The 0.25 mm / 0.001 rad quantities are internal reference-construction/tracking
budgets. They are not observed physical tracking accuracy, a stiffness-derived
contact-compliance bound, or a native climbing-success requirement. The prior
terminal actual foot error was about 1.988 mm despite a much smaller reference
error; conflating those quantities was not a physical feasibility contract.

The new backend therefore **removes that internal hard motor-FK predicate**,
rather than changing its number or pretending to satisfy it. World poses are
servo objectives; the motor posture guide is separate intent. The old backend
and its original tube values remain intact. The new backend is explicitly frozen
in the job's `dynamics` field and reports its different reference contract.

| Quantity | Meaning And Treatment |
| --- | --- |
| 0.25 mm / 0.001 rad reference tube | Retained for legacy projection; not promoted to a physical law or silently widened |
| Very tight planner IK tolerance | Numerical geometric-target construction, not achieved physical accuracy |
| 1 mm actual canonical capture / penetration gates | Unchanged, with actual contact still authoritative |
| 1 mm unintended-pair clearance | Existing actual-pose/conditional interval gates retained; intended support is never certified by those checks |
| Foot load >5 N, slip <=0.01 m/s, alignment >=0.9 | Unchanged native support criteria |
| Hand capacity and retained compliant-grasp stretch | Unchanged native bounded-point-grasp semantics; capture and maintenance are different gates |
| 0.5 rad/s / 2 rad/s^2 reference limits | Retained for the persistent nominal motor guide, including discrete ROM braking and exact stopping history |
| Actual root 0.10 m/s / 0.50 rad/s, hinges 1 rad/s | Unchanged physical safety checks over actual owned intervals |
| Original compiled motor torque / ROM / native numerics | Unchanged |
| Sustained 0.5 s physical readiness | Unchanged; no query, prediction or nominal stop can accumulate it |

Actual hinge acceleration is not incorrectly equated to the motor-guide
acceleration limit. Actuator capability and actual state/contact guards constrain
the physical plant. New servo response times and objective weights are explicit
controller choices, not new physical capabilities or stability certificates.

## Program And History

`DynamicsReference` deliberately has `admitted=false`: it carries bounded
motor/body intent, **not a geometrically admitted static pose**. Final native
contact/acquisition/readiness evidence is separate. The handoff never replaces
accepted hinges with measurements to manufacture a stopped reference.

Reference selectors and body-preparation planners can form a separate canonical
geometric planning seed from that intent on scratch. That seed is not adopted.
This prevents the previous planner's `StaticReference` type/admission requirement
from rejecting every later dynamics move or forcing the nominal motor guide to
pretend to be the achieved contact pose. Geometric preparation waypoints and
bounded guide timing are checked separately.

Alignment and capture have a new immutable world-task settling program and a
separate motor-guide brake. It starts at the accepted world task and accepted
motor/rate history, retains all other anchors, and keeps the original phase
deadline. It does not perform per-knot all-limb IK or re-enter the old raw-root
projector. Capture is a physical-contact-triggered hybrid servo switch; no exact
C1/C2 world-task or future physical stopping claim is made.

Body intent persists across handoffs rather than being recaptured from drifting
measurements. Accepted desired task secants, not measured-root compensation
velocity, seed subsequent world-task bridges. A locked motor guide stays exact
while the torque controller continues stabilizing the real body.

The existing native owners still own `mj_step`, release/capture, contact masks,
actual collision checks, applied versus endpoint epochs, fatigue and readiness.
Proposals are adopted only after a returned native interval advances by its
actual `dt`, including completed intervals whose later bookkeeping fails. Failed
or discontinuous clocks do not create an accepted future history. Accepted motor
torque is carried too; an unexplained live-command change rejects.

### Continuous Contact Transitions

Foot UNLOAD uses an immutable **phase-entry** measured normal load and the
original minimum-jerk clock. It does not repeatedly multiply an already-unloaded
current force by the blend. LOAD sends its actual blend to the QP over the full
original two seconds, moving from touchdown load toward a nominal weight-share
goal. Target normal force is a command objective/bound, not observed support.
Actual sustained compression and acquisition remain mandatory.

Permitted late-UNLOAD separation removes the actually absent source from force
constraints. It does not demand a positive friction margin from a zero-force,
nonexistent contact. Source release/recontact checks remain unchanged, including
the foot owner's abort on any source contact record after separation.

The released-foot zero-gap departure corridor remains explicitly unintended and
uncertified. Current actual geometry is labelled as current geometry, not a
prospective reference knot. The completed endpoint owns the fixed bridge-end
1 mm clearance deadline, so it is not accidentally required one interval early.
Other pairs retain their original conditional interval-clearance checks.

Foot first touchdown is recorded once. Under the dynamics backend, contact
settling may continue inside the **original** contact timeout until the unchanged
canonical 1 mm gate is met; only then can capture/LOAD begin. This neither
shortens the full loading interval nor converts a first corner contact into
acquired support.

An active hand equality remains in the native response model until the manager
actually detaches it. LOAD_TRANSFER reduces desired hand load without pretending
that deleting a feedforward contact deletes the physical grasp. Actual full-palm
pre-detach clearance, manager-owned detach, strict target eligibility, bounded
activation and fresh readiness remain authoritative.

The original positive source-normal hand withdrawal is retained. A guarded
geometry query found the +10 mm direction clear with about 5 mm minimum gap;
the opposite sign penetrated the original source by about 9.997 mm. This is a
geometric direction check, not proof of compliant withdrawal under native load.

## Verification

All queries/tests install integration, split-step, rollout, actor/checkpoint,
child-process and closed-evidence write fences before application imports.
The read-only recorded-observation facade does not initialize a new episode,
activate a new grasp or update fatigue.

`scripts/verify_dynamics_control.py` assesses 11 saved observations from each LF/RF
record, covering source completion through the terminal negative. These are
**independent** current-state command queries, not a new trajectory: terminal
posture intent and terminal capacities are held for this ablation, warmstarts are
zero, and no predicted state or force is fed into the next observation.

The final trace receipt at `outputs/dynamics-control-traces-v5/report.json`
admits **22/22 independent instantaneous commands** across the two cases, with
zero guard/resource errors, in **4.236 s**, sampled peak RSS **303058944 bytes**.
At the terminal LF observation it requests root Y acceleration about -0.402914
m/s^2 and angular X acceleration -1.215714 rad/s^2, with angular-momentum rate
-0.931293 N m against existing momentum +0.190942 kg m^2/s. Maximum motor
utilization is 0.434771; full native dynamics residual 1.13687e-13. The weighted
acceleration objective decreases from 3.214340 to 1.363596. These are queried
predictions, not achieved braking or a new command-974 physical result.

The current-map C nominal program at `outputs/dynamics-program-C-v3.json` takes
**507.018 s**, peak RSS **218566656 bytes**. Its three-move nominal geometry and
static estimates pass, with **95.960 mm nominal reference pelvis rise** against
the 70 mm task requirement. No actual pelvis rise is observed. Its only blockers
are the three missing qualifying same-controller native parents; dispatch remains
false. It does not invent those witnesses to make a dependent preflight green.

Both receipts match **239 current source/config/test/dependency inputs** and
**44 controller source modules**. Controller SHA-256:
`2e886f6a125dbec5fd84f58e99cc783f8b048ee6827f62c670ab669a888e33cd`.
Input-map SHA-256:
`e074f43cbba4fa6f65ce0c3cebdf592aa763bc639cd1b61a7101775930613a93`.

`outputs/dynamics-control-nonphysical-v3/report.json` passes **1026/1026 selected
checks in 57 shards / 50 explicit modules**, with **zero failures, errors, skips,
exclusions or guard violations**. Wall is **1476.347 s**, sampled worker-tree
peak RSS **1769885696 bytes**, longest shard **223.529 s**. The unchanged limits
are one worker, 300 s/shard, 1800 s total and 2 GiB. Passing these checks is not a
native or unrestricted-suite pass.

Current-source standalone LF and RF nominal programs also pass without gaps,
taking **127.460 s / 137.631 s**. The stationary hand-foot nominal program passes
in **138.385 s**, blocked only by the two actual foot parents. Each uses about
201 MB peak RSS. The final receipt at
`outputs/macro1-dynamics-verification-v1.json` verifies every selected/executed ID,
all current source bindings, all four nominal programs, 22 trace commands and
all four complete historical native inventories/seals. No native worker remains.

| Current Receipt | Raw SHA-256 |
| --- | --- |
| Trace controller queries | `b894f7ea68a09871ab747217c78bd2701386f430a43bb41ad9aafef37f727453` |
| C nominal program | `028aa0478b1169405f13922dbd8fb444055d02b9567c3fb7de52c112ec0bff85` |
| LF nominal program | `e0726d54f2668ed6472ab5a76b64e62277eeb0b1a15b531da0f9de6d966e3bdb` |
| RF nominal program | `0f53b8b9e080e62a2d6b3c6da8d5a851d24c4ed89aaa792b3d017b6c59f0c05d` |
| Hand-foot nominal program | `d904083596d91aca4104c01d60d8308d05fd0351b64233e1cf8e9fafe588b056` |
| Selected regression report | `c96552309fb1b1e644a1fc7ed6dec86c11ccfd50ae13be9c1bb611f2cdd2d865` |
| Final verification/preservation | `1ede0aa6a05c50a738f0c0b1dff3f88bbd4e453bef89ecd99f497194b268fb3c` |

Earlier solver snapshots remain preserved. Bounded coordinate/active-set solves
left intermediate observations unresolved; QR whitening and a bounded
predictor/corrector QP resolve that numerical issue without widening physical
limits. A partial selected run was deliberately stopped before a final planning
type-boundary correction; its incomplete receipt is preserved, not promoted.
The 1025-check v2 run passed before the final optional-zero-force boundary
correction; v3 adds the explicit counterfactual zero-force regression and matches
the final source. Neither that test pose nor any nominal handoff is physical
liftoff/acquisition evidence. Analysis workers never exceed the selected two-worker
concurrency, and each has an explicit wall/RSS bound.

The four immutable native roots remain exactly 58/188540707, 54/15704099,
53/15031699 and 122/42175219 files/bytes, respectively. Their path-sorted
aggregate hashes are preserved in the final receipt and prior native report;
all four seals verify. Local ignored `outputs/` are not shipped by the commit.

## Consolidated Proposal

`configs/functional_climbing_dynamics_v1.json` is **one non-authorizing staged
proposal**, not permission to run. It freezes one unchanged controller and no
refinement slots:

1. `LF-dynamics-1ms`: original LF benchmark/model/goal and actual complete transfer.
2. `RF-dynamics-1ms`: original mirrored benchmark/model/goal and actual complete transfer.
3. `RH-LF-dynamics-chain-1ms`: actual no-reset hand then foot, only after both foot roles qualify.
4. `C-dynamics-climb-1ms`: the existing C task/profile/quality/three-move goals at the declared 1 ms clock, only after all three prerequisites qualify; at least **70 mm actual pelvis rise** is required.

Only the fourth role is a functional climbing demonstration. The first three
cannot set `functional_demo_qualified=true`. The C task retains the weak left
column and original goals; it is not replaced by an easier nominal-quality task.
This 1 ms/controller variant is explicit, not a rewrite of historical 2 ms data.
The new C variant declares the same 4.4 s lift/reach and 1.1 s bridge/separation
policy as the new foot prerequisites; the historical C 2 ms / 8 s policy is not
edited. Nominal feasibility under this declared timing is not a matched native
performance comparison. Source/capture clocks and full two-second LOAD remain
explicit rather than being extended after a rejected command.

Future proposed caps are **4 fresh dispatches, 6 shared hours, 2 workers, 4 GiB
whole-tree RSS, 5400 s/episode, 3600 s/preflight and 900 s publication reserve**.
The shared clock, not the sum of individual reservations, decides affordability.
Each job needs a fresh exact-source preflight; failures block dependent work.
There are no retries, reallocated conditional slots, controller revisions,
training, paid GPU, migration, push or merge rights. No approval/start/dispatch
receipt is created by preparing the proposal.

The committed source-bound manifest is prepared at
`outputs/macro1-dynamics-validation-plan-v1/manifest.json`; its exact commit and
checksum are bound by `outputs/macro1-dynamics-control-handoff-v1.json`. That
handoff also binds current verification and all protected native inventories.
Neither file is approval or permission to use an old campaign's remaining slot.

Preflight now checks the new controller's actual copied-state source response,
including the original initial 10% motor reserve when requested. It checks nominal
task geometry/support separately from controller predictions. Dependent nominal
geometry may be inspected without manufacturing native parent witnesses; actual
dispatch remains blocked until same-controller native parents qualify.

## Remaining Limits

The native response is local at one geometry. Relinearization handles current
nonlinearity, not unknown future contact modes or compliant servo dynamics.
`qvel + T*qacc` checks instantaneous braking authority against the original
remaining clock; it is not an executable stopping trajectory or a stability proof.
Endpoint speed checks do not prove continuous-time speed bounds used by geometry.

Full native unloading, separation/non-recontact, weak-grip hand withdrawal,
landing, loading, fatigue, actual handoff and climbing body rise remain unverified
for this controller. Nominal geometry cannot answer those questions. Nor is a
bounded QP failure a global infeasibility certificate.

The new backend explicitly rejects declared external-force disturbance/fault
combinations before integration; those legacy test paths remain available only
under their existing controller. There is no new recovery, DEADPOINT/DYNO or
adaptive capability claim. CPU cost and torque-command bandwidth require actual
qualification; original direct motors have no modeled torque-slew dynamics.

The next decision is **one bounded native qualification of this coherent
formulation**, not another local reference margin change. If compliant native
execution disproves its stopping/contact authority, the concrete next architecture
is a short-horizon contact-constrained body/contact-timing optimizer above this
torque feedback layer. Do not continue patching rejected knots or relaxing native
acceptance to obtain a nominal climb. Macro 1 ends only with actual validated
continuous climbing.
