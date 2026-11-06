# Grounded Learning And Hybrid Hierarchy Recovery

Base: `cf1fe59`. This turn authorizes **nonphysical development and existing-evidence
analysis only**. No Native integration, GPU execution, real policy training, paid
action, or old-account reopening was performed. BC is imitation, not RL evidence.

## Engineering Decision

Do not extend the clearance-prefix PPO campaign. Anchor the next controlled task
to the **actual Native first-foot transfer**, with whole-body freedom, an explicit
target hold, persistent loading and an admissible continuation state. Use the
Native-qualified hybrid independently for High-Level development rather than
waiting for a learned Low-Level replacement.

The historical task is physically executable. The new support-intent controller,
its GPU implementation and meaningful planning branches still need qualification.
These are separate statements; no software or offline result is promoted into a
new physical success.

## Evidence And Diagnosis

`configs/macro2_hybrid_options_v1.json` byte-pins four complete Native causal
witnesses, including requests, models, source snapshots and supervisor receipts:

| Domain | Witness | Native implementation |
| --- | --- | --- |
| BASE, 2 ms | `1956778df2aa47d1aebde24d32e75263` | `5fdfe1808b250cb43bdf2b9c057be3411c719283` |
| BASE, 1 ms | `9925b57bfd634279979a92bdafcd7af5` | `7a0065a3bfcbed1b61fe21390864cd1866fafbe5` |
| Strength x0.9, grip x0.85, 2 ms | `d8e6fc0d5f4f417ba22c8ff0c09d9166` | `e374a7e99645fc8f16160fd12c93747d9b53c454` |
| Known longer limbs, 2 ms | `286c7c6989634a148c3fdb01bfe4313c` | `a382e0332e98953397211687724aeda0a24776d4` |

The catalog deliberately does not merge their controller flags into one universally
qualified recipe. BASE and longer-limb executions use different refinements.
An historical receipt sealed `result.json`, not every ancillary file; the new
catalog independently pins causal/model/source files rather than inventing old
receipt coverage. The source/config Git objects are checked against the recorded
snapshots, allowing an isolated pinned implementation to be reconstructed. Changed
current source does not automatically inherit that qualification.

The BASE first foot has **542 actual causal decisions**, 10.828 s after the source
hold, and completes at Native time 12.828 s. Its source separation is at 5.574 s,
touchdown at 10.522 s, both-epoch support >5 N at 10.828 s, acquisition at 10.928 s,
and two seconds of uninterrupted loading before actual readiness. Terminal END-site
error is about **1.264 mm**. RF terminal error is about 0.648 mm. Hand errors are
about 3.7 and 3.5 micrometres. These are recorded nonlearning successes, not new
executions or learned policy results.

At the first LF handoff, recorded endpoint foot normal forces are about
344.65/353.87 N and hand equality-force norms 47.12/44.62 N. Norms are not signed
vertical support or metabolic cost. Native-owner interval work over this option
is 54.416 J. The original all-interval whole-chain quality records provide another
capability-aware comparison, not an algorithm ranking:

| Recorded domain | All-motor absolute work | Upper-joint absolute work | Squared capacity-normalized upper torque integral |
| --- | ---: | ---: | ---: |
| BASE 2 ms | 202.994 J | 49.654 J | 11.342 s |
| BASE 1 ms | 201.700 J | 49.118 J | 11.336 s |
| Strength x0.9 / grip x0.85 | 184.945 J | 44.148 J | 14.265 s |
| Known longer limbs | 231.977 J | 60.440 J | 13.060 s |

Less absolute work does not imply less capacity-relative arm effort, and none of
these data establish biologically optimal posture or universally preferable yaw.

| Issue | Evidence / conclusion |
| --- | --- |
| Task feasibility | A complete target foot transfer exists in Native physics with original limits and ordinary feet. Failure of a different hover task does not refute that. |
| Frozen-root IK | The successful first transfer moves the actual root approximately +38.0 mm X, +11.1 mm Y and +26.5 mm Z. Fixing the root and shoe SO(3) solves a different, more constrained problem. |
| Incorrect transit height | The requested target is about 82.20 mm above the initial END site. The v3 comparator used source +50 mm for its crossing waypoint, about **32.20 mm below the destination**. Both transit waypoints now clear the higher endpoint. The repaired reference remains unqualified, not an accepted teacher. |
| Actuation representation | Recorded actions reconstruct the actual double-precision accepted reference/rate histories to about 1e-12 to 3.3e-12. The bounded joint-rate space can represent the successful commands. |
| Precision/state confusion | Reconstructing references from float32 observation fields instead of actual issued history fails one BASE 2 ms boundary. This is not evidence that float32 caused all PPO failures, but observation arrays are not exact restart/control state. |
| Controller mismatch | Native uses measured-posture, actual-contact support allocation, swing-limb Cartesian correction, low-force touchdown loading and retained reference history. GPU source-posture banks and inverse-PD guesses from measured poses do not implement that teacher. |
| Clearance reward/termination | The old controller could clear the source with zero reference-rate actions. Clearance, time-to-clear and imitation error are not target placement, loading or naturalness. |
| GPU/Native differences | The old short frontal parity probe did not qualify the three-contact controller, hovering, landing or whole-body dynamics. A new same-controller positive/zero comparison is mandatory before GPU training. |

The evidence archive contains **no matched Native zero-action first-foot or route
transfer control**. Guide-free Native successes are HOLD only. Earlier guided
first-foot failures (`366afdb7...`, ROM; `a6d8dd9a...`, unexpected contact) are
chronological controller evidence, not a zero-action ablation. The analysis runs
stationary-source and wrong-target **counterfactual predicate tests**, explicitly
not physical zero-control executions.

## Implemented Low-Level Candidate

`src/boulder_v1/target_control.py` implements:

- `FootTarget`: distinct real target, <=10 mm END-site error, actual valid support,
  >5 N applied and endpoint loading, <=0.01 m/s slip, >=0.1 s acquisition,
  >=2 s loading and >=0.5 s readiness. Clearance and guide time cannot substitute.
- `foot_waypoints`: both transit endpoints exceed the higher hold. The old
  `local_learning.py` comparator now uses it and no longer treats failed fixed-root
  IK as a task-infeasibility proof. Closed v3 results are untouched.
- `PolicySupportController`: the existing constrained Native motor allocator at
  current posture and actual sole points, not fixed source banks. Zero support
  request holds intent; there is no age-triggered unloading. Low-force target touch
  can request motor loading but earns no acquisition credit.
- `TargetControlEpisode`: one budget-guarded first-foot owner shared by teacher,
  scratch, BC and residual controls, with operational aborts excluded from RL.
  The teacher explicitly requests support intent; the policy receives no hidden
  guide clock or automatic guide action.

The new action ABI is **`boulder_target_motor_v1`**. Channels 0..24 remain bounded
joint-reference rates. During foot control, channel 25 is a bounded allocation
intent rate, not a foot attachment. The owner still applies only bounded hinge
motor torques, with a free unactuated root. No model geometry, friction, grip
capacity or physical speed/ROM threshold is weakened.

The candidate observation packs **362 features**: declared Native measurements
without absolute route/guide clocks, plus support fraction, request and availability.
Actual contact timers and physical phase remain observations. The old 500-feature
GPU ABI is not silently relabeled or used as if it supplied the new controller.

Historical foot channel 25 was ignored grip intent. Its value is **not** a support
intent label. `conditioned_demonstrations()` exports real issued motor-action
labels with that head explicitly masked and controller-state availability false.
`partial_imitation_mse()` ignores unavailable labels. These files are suitable for
joint-head imitation research only, not accepted full-action current-controller
BC or RL. Fresh candidate executions must collect the missing labels.

The BASE 2 ms and BASE 1 ms LF traces are separated by whole execution: 542 rows
each for training/validation projection. They share geometry and guide and are
not independent heldout-world evidence. No BC optimizer updates ran this turn.

**Readiness:** the historical positive task and new software are ready for bounded
same-dynamics positive/zero qualification. The new controller is not yet physically
qualified. A device measured-posture/contact controller and matching observation/
intent ABI remain prerequisites for sustained GPU PPO; the old source-bank backend
is not an acceptable substitute.

## Foot Contact Decision

Retain the ordinary rigid BOX shoe for the next controlled target-transfer task.
It can express yaw and actual toe/medial/lateral geometric contacts; current
evidence still does not establish robust sustained inside/outside resting.
No toe/rand/deformation redesign, prescribed-yaw reward or foot-force bonus is
introduced. Edging is not required on every movement and is not a prerequisite
for developing the existing hybrid hierarchy.

A concrete nonphysical defect in the tilted support prior is repaired:
`static_state._foot_residual()` previously chose the center of the entire projected
sole overlap even when only its low edge touched the hold. It now chooses the
low-height clipped patch. Flat soles retain the original reference. A 5-degree
geometry regression confirms the reference lies at the real low edge, not near
the footprint center. This is a geometric candidate, not measured COP or force
certification. Actual Native contact/friction/load guards remain authoritative.
No new loaded-edging success is claimed without physical qualification.

## Parallel High-Level Integration

`src/boulder_v1/hybrid_options.py` integrates **16 historical options in four
explicit physical domains**. Each option binds the model, actual capabilities,
timestep, controller recipe, guide/source hashes, predecessor contact map and
motor-history cursor. Default construction does not execute physics. Execution
requires the existing global Native meter; changed source is revalidation-only.

The versioned **`boulder_hybrid_contact_options_v1`** interface provides a Contact
Graph, candidate masks, physical state observations, a rule comparator, a live
Native hybrid session and a learned-LL replacement hook. It preserves one model,
data, manager, fatigue clock, guide and accepted q_ref/qd_ref across handoffs.
Boundary identity/history checks reject resets, external advancement and controller
changes. Sparse recordings never instantiate a graph node's physical state.

CONTINUE is admitted only for the same busy option; there is no unqualified
boundary WAIT. A selected alternative that the fixed-route owner cannot command
is rejected before stepping. The final MOVE_READY remains pending until actual
route success/failure, including the rise criterion. Operational aborts, unqualified
endpoints, nonfinite/zero durations and unresolved timeouts are not physical PPO
transitions. Learned replacements do not borrow hybrid qualification.

`gpu_hierarchy.py` now connects hybrid observations and execution receipts to
Masked PPO and physical-second SMDP GAE. Traces stop across different owners,
time gaps or contact-node discontinuities. Rule evaluation uses the same physical
backend/masks but does not masquerade as on-policy data. The no-explicit-capability
condition removes the profile vector and explicit hand-capacity channels, while
retaining safety masks and indirect physical cues; it is not total capability
blindness or an isolated causal ablation without common-safe-mask experiments.

HL observations deliberately exclude the Low-Level guide's next fixed-route goal,
absolute clocks and guide cursor. Per-domain, source-and-cursor branching checks
prevent another domain's fork from qualifying a one-action chain. A chain diagnostic
requires explicit opt-in and cannot silently become planning PPO.

**Existing physical evidence is only one qualified LF/RH/RF/LH chain per domain.**
There are no validated alternative outgoing target choices in this eight-hold
fixture. Synthetic forks and CPU PPO tests verify software only. Meaningful HL
learning needs branch qualification, not a learned LL replacement. That is why
the hierarchy can advance independently without claiming a fixed-route reward
score as adaptive planning.

## Consolidated Compute Proposal

`configs/macro2_grounded_hierarchy_compute_proposal_v1.json` is the **single,
unapproved 10-hour aggregate proposal**. It grants nothing and cannot dispatch.
It retains one expensive worker, local GTX 1660, measured 64-world GPU batches,
5 GiB total-device VRAM, 4 GiB process-tree RSS, sticky hard stops, a new account,
and bounded explicitly counted Native starts. No paid resources are proposed.

| Stage | Maximum | Admission and purpose |
| --- | ---: | --- |
| A | 2 h | Pinned Native positive, current-source requalification, same-candidate teacher/zero and explicit goal variation; bounded HL branch qualification |
| B | 1 h | Shared controller/intent implementation must exist before admission; then Native/MJX-Warp whole-body/contact/reference/loading conformance |
| C | 3 h | Only after positive and zero gates: scratch, BC-initialized and residual PPO, target 2M RL decisions each; BC <=100 updates separately counted |
| D | 3 h | Independent hybrid HL pilot, only on qualified branches: conditioned/no-explicit-capability Masked PPO versus rule, target 36 training and 12 paired evaluation options |
| E | 1 h | Frozen target/profile tests, matched completed-task effort/posture/contact quality, continuation and immutable closeout |

Recorded BASE hybrid execution costs about 608 seconds for four moves plus source,
roughly 24 options/hour. The proposal therefore does **not** promise thousands of
Native options in three hours. The 48-option HL pilot is deliberately underpowered
for an efficacy claim; a later parity-qualified batched hybrid backend would be
needed for scale. A missing branch stops planning admission, not LL development.
A failed LL/controller gate does not license another clearance-only PPO run.

The candidate is genuinely different from the failed campaign, but **not currently
dispatch-ready for sustained GPU training**. Its recorded physical anchor is
verified; its changed dynamics and backend parity are honestly pending. No new
resource grant was created or requested per routine source edit.

## Verification And Artifacts

`scripts/analyze_grounded_hierarchy.py` uses step/training guards, one CPU,
120-second and 2 GiB bounds. It checks the catalog, source objects, causal action
continuity and grounded terminal evidence, and exports masked imitation arrays.
It does not construct a live Native or GPU climbing owner.

Final analysis and test counts are recorded below at closeout. Existing failed
runs, closed ledgers/halts, Native witnesses and the frozen Macro 1 worktree remain
unchanged. Nothing was pushed or merged.

The final guarded analysis is
`outputs/macro2-grounded-hierarchy-analysis-v2/report.json`, SHA-256
`1e5772944e106066f81659af721991a48205fd7f7f71d9d3ddb8813f67d120f7`.
It took 11.804 seconds, checked all four witnesses and 330 pinned source/config
Git objects, and recorded zero guard violations, Native steps and GPU execution.
The earlier `analysis-v1` is retained without overwrite.

Partial imitation exports are `native-LF-train.npz` and
`native-LF-validation.npz` in the same directory. Their SHA-256 values are
`d81cbc5917dd4c8ce08714d3f0ef5cd5db5dbffd190cd41210f84d04792080d7` and
`c19ce0a137803d96593bb07d98c2143dedba0b478bbc17087cd98de38639b10c`.
They are **not** admitted full-action GPU demonstrations.

Final focused verification passed **87 tests**: 46 guarded nonphysical
target/library/Native-admission/geometry tests and 41 CPU-JAX hierarchy, learning
math and GPU-mechanics tests. Scripted fake-owner optimizer tests are software
checks, not physical RL. Review-driven regressions cover reference-history drift,
wrong target handoffs, unsupported alternative commands, final-route continuation,
cross-owner SMDP traces, zero/nonfinite durations and per-domain branching.
