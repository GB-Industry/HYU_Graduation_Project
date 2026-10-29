# Macro 1: Native Contact-Control Qualification And Formulation Decision

The [subsequent dynamics-aware formulation](macro1-dynamics-aware-control.md) is
now implemented without new physics. This report preserves the prior campaign
and `b76eb8c` assessment checkpoint; its unchanged-controller statements describe
that checkpoint, not native validation of the newer controller.

## Verdict

**Macro 1 remains IN PROGRESS.** The approved campaign at `10245cf` spent exactly
two fresh native dispatches. Both source holds pass, but both LF and RF transfers
fail before command 974 of SOURCE_ALIGNMENT. Neither foot lifts off. The
conditional right-hand then left-foot sequence is `BLOCKED_DEPENDENCY`, not a
third attempt or an unused slot available for substitution.

The integrated reference controller advances the observed failure from command
76 to 974, but this is **not a completed alignment, transfer or connected climb**.
The native evidence now justifies a fundamental dynamics-aware controller direction
rather than another local root/reference filter, tolerance or endpoint fix.
The assessment below is non-stepping endpoint analysis, **not an implemented or
qualified replacement controller**.

## Authority And Publication

Campaign: `outputs/macro1-contact-control-qualification-plan-v1/`. Its historical
name contains `plan`, but it is now executed, sealed and closed. The user approved
the exact source-bound producer `10245cff64d9aeb96a3a146d96e5b061df0b4047`:
maximum three fresh dispatches, six shared hours, two workers, 4 GiB whole-tree
RSS, 5400 s per episode, 3600 s per preflight and a final 900 s publication reserve.
The third role required both actual same-controller foot qualifications.

There was one invocation, two complete negative attempts, no unconfirmed attempt,
no retry, refinement, substituted job, training, checkpoint loading, paid GPU,
push, merge or simulator migration. All 233 executed source/config/dependency
inputs and all 43 physical source modules matched the committed freeze during
execution and publication. Neither a failed role nor unused time refunds spend.
The closed manifest is now also rejected by the orchestration entry points.

The earliest authorization observation was `2026-10-29T00:22:01.480775230Z`;
the authoritative deadline is `06:22:01.480775230Z`, with execution cutoff
`06:07:01Z`. The runner began at `00:24:23.337843Z`; its internal six-hour deadline
is 141.857 s later and grants no additional authority. An enclosing GNU timeout
enforced the earlier execution cutoff. The seal was prepared at
`01:36:19.738684Z`, well before both cutoffs. Post-publication assessment and
verification share this same original authorization clock.

The config's false authority flags and pre-approval
`outputs/macro1-contact-control-handoff-v1.json` remain historical proposal values,
not evidence that execution was unauthorized or that permission remains available.
The explicit `approval.json` binds the actual authorization and forbids controller
revisions during the campaign. No `src/boulder_v1/` file changed afterward.

## Actual Physical Outcome

| Role | Source / Action Intervals | Native Result | Qualification |
| --- | --- | --- | --- |
| `LF-contact-1ms` | 2000 / 973 | `REFERENCE_TRACKING_INFEASIBLE`, SOURCE_ALIGNMENT | Complete negative |
| `RF-contact-1ms` | 2000 / 973 | Same failure boundary | Complete negative |
| `RH-LF-contact-chain-1ms` | No physical preflight or episode | `BLOCKED_DEPENDENCY` | Not attempted |

Both episodes have `complete=true`, `physical_success=false`,
`qualification_passed=false`, `error=null` and qualification `issues=[]`.
This means the negative record is complete and internally admissible, not that
the transfer passed. Episode classification is `CONTROL_REFERENCE_SUPPORT_ERROR`.
The conditional role's baseline is zero-step fixture construction, not dispatch.

Each case owns 2973 native calls and 2973 fatigue updates: **5946/5946 total**,
5.946 simulated seconds. Both stop at `2.9729999999997836 s`; rejected command 974
would target `2.9739999999997835 s`, with 27 intervals left in the original 1 s
alignment horizon. The rejected proposal was not adopted, issued or integrated.
The accepted state remains index 973.

These extrema cover **every returned interval**, not just the source score window.
LF and RF are identical because neither reaches limb-specific transfer motion.

| Per-Case Measurement | Source | Alignment | Original Safety Ceiling |
| --- | --- | --- | --- |
| Root linear speed | 0.007977723 m/s | 0.021930396 m/s | 0.10 m/s |
| Root angular speed | 0.048001898 rad/s | 0.090904992 rad/s | 0.50 rad/s |
| Hinge speed | 0.094990813 rad/s | 0.106407621 rad/s | 1 rad/s |
| Absolute actuator torque | 99.009254 Nm | 23.934571 Nm | Compiled per-motor limits |
| Ready intervals | 1500/2000 | 0/973 | Sustained 0.5 s window |

Both have zero nonfinite/unavailable intervals, clock errors, warnings, ROM or
motor-limit violations, external applied force or root actuation. Safety ceilings
are not readiness thresholds: action motion exceeds the tighter readiness bounds
and terminal readiness duration is zero.

During alignment the root moves +16.079360 mm in Y and -1.392544 mm in Z,
16.139547 mm total, with maximum relative rotation 0.044662721 rad. Both source
feet retain four contacts, approximately 352.717121 N normal force each at the
terminal endpoint. Each hand carries approximately 42.847781 N against remaining
capacity 849.905511 N. These are recorded physical endpoint values, not the
counterfactual forces below.

No UNLOAD, liftoff, post-release non-recontact proof, touchdown, acquisition,
two-second LOAD, SETTLE or fresh transfer readiness occurs. Neither actual source
support nor an admissible reference proposal alone establishes transfer success.

### Tracking And Coverage

The last accepted generation-foot residual is approximately 0.248975 mm. The next
candidate reaches approximately **0.261727 mm**, exceeding the unchanged 0.250 mm
reference task tube. The terminal reference rate maximum is 0.054 rad/s and its
acceleration maximum is 1.999999999988 rad/s^2. The raw bounded solver correctly
reports **unresolved**, not global infeasibility.

Terminal current-task desired-to-achieved foot error is approximately 1.988074 mm,
desired-to-reference 0.323405 mm and reference-to-achieved 1.666905 mm. These are
different quantities; neither reference feasibility nor `max_tracking_error_m=null`
certifies zero actual tracking error. The endpoint analysis below uses the *next*
task, whose old-reference error is 0.323507 mm.

Startup has 0/2000 applied-foot query snapshots, but 2000/2000 fresh endpoint
contact summaries and 2000 applied hand-load/fatigue measurements. Alignment has
973/973 applied-foot and endpoint summaries and 973 applied hand-load/fatigue
measurements. Applied attached-hand validity booleans are not recorded. Force
epochs remain distinct; absent coverage is not silently filled from endpoints.
Startup passes 2000/2000 conditional interval-clearance gates, minimum about
2.376542 mm, not a continuous physical-clearance certificate.

Each saved NPZ has 151 finite numeric rows, maximum 20 ms spacing and exact
JSON boundary/endpoint agreement. LF/RF NPZ bytes are identical. The representative
LF video has 90 samples at 30 fps, 3.000 s encoded duration for 2.973 s of native
history, using literal sample-and-hold, not interpolation or dynamics replay.
Its last cursor selects saved state 149 near 2.960 s; terminal state 150 is absent
from the video and is represented by the separate final PNG. PNG/MP4 structure,
provenance and mappings were audited; no new decoder/pixel reproduction ran.

Two descriptive defects remain preserved in sealed evidence: legacy tracking text
says "governed-root two-foot reference" despite the explicit
`raw_root_constrained_motor_projection` backend; generic `functional_demo_scope`
describes a representative connected task despite none being selected. The
authoritative `functional_demo_qualified=false` and `qualified_connected=null`
remain correct. Neither defect is repaired by mutating the closed publication.

## Formulation Assessment

`scripts/assess_contact_formulation.py` reconstructs both frozen endpoint tasks
behind integration/split-step/rollout, actor/checkpoint, child and protected-write
guards. It uses owned scratch FK/Jacobians, mass/passive/bias queries and algebra,
with **zero additional episodes or integration calls**. It never applies torques,
adopts scratch poses or injects root wrenches.

Current receipt: `outputs/contact-formulation-assessment-v2/report.json`,
4.133 s analysis wall, sampled peak RSS 245764096 bytes, no guard/resource/errors.
All 235 current inputs match before/after; the 43-module controller SHA remains
`047d0200d3c400b7317c29974fabf6326bdf69f02461102bef966fb8cfe0b796`.
The additional inputs are diagnostic/test code, not a controller revision.
Assessment-v1 is preserved as an earlier source-map snapshot.

### Next-Knot Exclusion

For a fixed measured root, task and original reachable motor/deadline box, choose
the current task-error direction `u`. The scalar FK projection has lower bound:

```text
min_box u . (p(q) - target)
  >= u . error + min_box (u . J) dq - 0.5 L (sum_ancestor |dq|)^2 - 1e-10 m
```

`L` conservatively sums fixed body/site offsets and twice hinge-pivot offsets;
rigid rotations preserve lengths. The remainder covers the whole scalar-hinge
motor box, not only a sampled candidate. The numerical buffer is explicit; this
is not a formal interval-arithmetic or arbitrary-model certificate.

Both recorded endpoints give the same limiting foot task:

| Quantity | Value |
| --- | --- |
| Current old-reference error at next task | 0.323506799 mm |
| Directional linear minimum | 0.261691620 mm |
| Curvature remainder | 0.000029138 mm |
| Nonlinear directional lower bound, including buffer | **0.261662382 mm** |
| Original task limit | **0.249999992 mm** |
| Remaining original alignment horizon | 27 ms |

Thus the *current-input next-knot box* excludes the original task tube by at least
about **11.662 micrometres** in this model. Allowing up to 100 outer iterations
still returns unresolved at the same local boundary; merely increasing the solver
budget does not remove this box incompatibility.

Holding only the root input at its previous accepted generation pose, while
keeping the exact motor history, tasks and deadline, produces a feasible knot
with foot error about 0.189002 mm. This input ablation diagnoses continued body
motion; it is not permission to freeze, filter away or command the physical root.
The bound is not global dynamic infeasibility, a proof no earlier control could
have prevented the boundary, or a proof that a different future path must fail.

### Instantaneous Braking Witnesses

The counterfactual construction requests `qacc_root = -qvel_root / T`, then solves
motor accelerations for `J qacc + Jdot qvel = -(J qvel)/T` at recorded contacts.
It checks the full floating-base equation
`M qacc + bias - passive = J_force.T f + S.T tau`, frictional/unilateral foot
forces, measured hand capacities and compiled *total* motor torque limits.
The root is not actuated. A conservative 2 rad/s^2 motor-acceleration filter is
additional to this instantaneous construction, not a claim that actual acceleration
and reference acceleration are interchangeable.

| Diagnostic T | Maximum Motor Acceleration | Result |
| --- | --- | --- |
| 0.027 s | 2.392045 rad/s^2 | Construction unresolved under conservative filter |
| 0.100 s | 0.638762 rad/s^2 | Admissible instantaneous force/torque witness |
| 0.250 s | 0.249677 rad/s^2 | Admissible instantaneous force/torque witness |
| 0.500 s | 0.119982 rad/s^2 | Admissible instantaneous force/torque witness |

At 0.100 s the full dynamics residual is 1.12714e-13; maximum motor utilization
0.425022, minimum motor margin 31.623773 Nm. Each foot carries 354.117574 N with
L1 friction margin 286.716862 N; each hand uses 42.029363 N, leaving about
807.876149 N capacity. These are **hypothetical**, not observed forces.

This is evidence of instantaneous model-level braking authority beyond the
reference-only question, **not** a feasible stopping trajectory, compliant-contact
tracking, native friction realization, angular contact persistence, reference
history/deadline compatibility or stability guarantee. The 27 ms construction's
failure is not global acceleration infeasibility either. Longer diagnostic
horizons do not extend the actual alignment deadline; a future controller must
manage body momentum earlier and still satisfy the original phase contract.

## Engineering Decision

Move the next controller investigation from **reference projection plus
quasi-static feedforward/PD alone** toward **contact-consistent whole-body
acceleration and force/torque control with body-momentum feedback and prospective
stopping feasibility**. Retain the reference projector as an admissibility layer,
not a substitute for controlling the unactuated body's dynamics.

The missing coupling is physical: raw-root compensation can consume motor speed
while the body continues moving toward an immutable stop deadline. The body guide
is intent, not feedback authority. Earlier full-protocol diagnostics explicitly
assumed a settling root and reference-following surrogate hinges, so their
positive results never established this coupling. Native failure plus the bounded
next-knot exclusion makes the previously deferred inverse-dynamics direction
substantively justified now.

The next formulation should solve floating-base dynamics, unilateral/frictional
contact forces, actual point-grasp capacities, total feedforward-plus-feedback
actuator effort and task accelerations together. Foot angular tasks must not
invent welded supports or unconstrained contact moments. Desired body/centroidal
motion must be achieved through admissible contacts and motor torques, never a
root wrench. The exact reference history, 0.5 rad/s / 2 rad/s^2 reference limits,
discrete ROM braking, hard task tubes, original deadlines and lifecycle/clearance/
fatigue/readiness ownership must remain explicit constraints.

A bounded whole-body QP with body/contact feedback is the smallest useful next
implementation to investigate; it should expose full residuals, saturation and
headroom, and fail closed when unresolved. Assess whether a short predictive
terminal/stopping constraint is then necessary rather than immediately introducing
full nonlinear MPC. First use non-stepping recorded-endpoint and synthetic-input
algebra/adversarial tests; dynamic compliance and complete native transfers will
still need a **new explicit source-bound physical authorization**.

Do not treat this as approval to implement and dispatch a different controller
under the closed campaign. Do not widen 0.25 mm tubes, restart deadlines, suppress
root motion, replace accepted motors with measurements or relabel a retained
source as a completed transfer. No new milestone or learning hierarchy is needed.

## Computational Costs

| Cost | LF | RF |
| --- | --- | --- |
| Exact preflight helper wall | 1877.101397 s | 1922.293243 s |
| Charged dispatch-to-collection episode wall | 394.231772 s | 393.845329 s |
| Original native-call wall | 0.191959437 s | 0.196613015 s |
| Mean original native call | 64.567587 microseconds | 66.132867 microseconds |

Preflight helper-wall sum is 3799.394640 s; episode charge sum 788.077101 s;
original native-call wall **0.388572452 s**, about **0.049%** of episode charge.
The remainder includes planning/control/geometry, contacts, imports, serialization
and orchestration; it is not exclusively PD or a measured per-component profile.
Changing simulator backends would not directly remove this measured non-step cost.
Native CPU MuJoCo remains the oracle; no accelerator/backend experiment ran.

Runner-to-seal elapsed is **4316.400841 s**; earliest-observation-to-seal elapsed
4458.257909 s. Publication-to-seal is 60.803873 s. Worker walls overlap and must not
be summed as shared elapsed time. Maximum concurrency is two; sampled whole-tree
peak RSS **763916288 bytes**. The nine workers are three baseline, two preflight,
two episode, one render and one audit. The closed tree occupies 188540707 bytes.

## Verification And Preservation

Five new guarded tests cover whole-box FK samples and input preservation,
non-exclusion of a feasible foot, force/torque/unactuated balance, invalid horizons
and the literal native endpoint/root ablation. The recorded-evidence test requires
the ignored local campaign artifacts and explicitly skips when absent. Default
nonphysical I/O fences now forbid writes to all four closed native trees; the
existing fence regression checks each.

`outputs/contact-formulation-nonphysical-v1/report.json` passes **1002/1002 selected
checks across 56 shards / 49 explicit modules**, with zero failures, errors, skips,
exclusions or guard violations. Wall is **1454.092201 s**, sampled worker-tree
peak RSS **1760968704 bytes**, longest shard **228.148301 s**. All 235 inputs match
before/after. The original caps remain one worker, 300 s per shard, 1800 s total
and 2 GiB; no native suite or unrestricted repository pass is claimed.

The final guarded preservation check at
`outputs/macro1-contact-control-postpublication-v1.json` verifies all four complete
inventories and publication seals, exact selected/executed test IDs, the current
assessment/test source binding and unchanged controller. It takes 2.806 s and
confirms no campaign worker remains. A first read-only finalizer invocation through
`python -c` was rejected at runtime identity before application imports: implicit
cwd duplicated the explicit namespace path. Its corrected ordinary file entry
point passes without package, source, controller or evidence changes. That
administrative rejection is retained in the final receipt, not hidden or counted
as physics. No native integration follows publication.

| Artifact | Raw SHA-256 |
| --- | --- |
| Executed manifest | `dfefea530264c29b358cc1f39e820477c06a10a6bb0ec7a05a55515d3876f5d6` |
| Approval | `648832bf42f80429c8d7696666fc751a45384eb3da46422d73c3e0c1801af176` |
| Final ledger | `f4bea04cc065e78fa2c1aa7c90b0ef8774afb319a7d7f8620fc2a4b3f3f54933` |
| `reports/0001.json` | `87b53761a86d1ca44de82dcae6d8c587528519373ee20b5607eb811138e1d592` |
| `seals/0001.json` | `9cdaa309f229a89f711eb4bb02dcfb30e7ec9fc5a78b50a0aa19bdb173210af5` |
| Endpoint assessment-v2 report | `6cf7539c5e07561087db6fa548962950a9117c2908f8c501a7823f2b7f130e4e` |
| Selected 1002-check report | `973dd01cf799f63be551a88ff60acb2357840a11938703f4e525a1ab19ea3128` |
| Post-publication verification receipt | `461d087975efe0eafcf8ef9c9396c1be33dfff0006f4fce5c8649ffe26194ab7` |
| Current 235-input map | `8de012c1d0985152fd6ecf21c742dace61713ca0d701d70e473427e5db7a3e99` |

| Immutable Native Tree Under `outputs/` | Files / Bytes | Path-Sorted Aggregate SHA-256 |
| --- | --- | --- |
| `macro1-contact-control-qualification-plan-v1` | 58 / 188540707 | `535cc73d98be530dd09aa9c4cfa3ad179353fe240d4e41c0f265816c8b723616` |
| `functional-macro1-alignment-native-v1` | 54 / 15704099 | `2bde7705139dc3d025ea0fe98ba16aa9da941f36ec8498179954fc87482e2678` |
| `functional-macro1-continuation-native-v1` | 53 / 15031699 | `7a59b7e0faeafa651f827d3fbd9e874c7588d16aed6e08d9d919d7ec2924a8d1` |
| `functional-qualification-plan-v1` | 122 / 42175219 | `9f13b8fd4bef52f4f2ce39b458ec6961bbcfd1b4001fef9971ca42257ddbb97b` |

Aggregates hash `fileSHA + "  " + relative_POSIX_path + "\n"` in relative-path
order. Final seals/inventories, not matching old manifests against intentionally
newer diagnostic scripts, establish historical preservation. Evidence is local
ignored data, not shipped by the source/doc commit; missing artifacts must not
trigger automatic regeneration. No further native authority remains here.
