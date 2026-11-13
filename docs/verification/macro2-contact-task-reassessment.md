# Task-Driven Support Reassessment

## Historical Meaning

The compact symmetric 15-degree arrangement is a four-contact resting benchmark.
Its qualified Natural Rest policy reduces arm effort under that historical rest
objective. This does not establish that moving a foot is the useful next action.

Earlier release experiments remain valid for their declared tasks. Independent
controls demonstrated physical foot release in that world; frozen PPO did not.
Those observations establish neither that foot release is impossible nor that it
is the appropriate goal of a resting climber. The previous 718-feature branch
always selected a foot, kept prospective destinations as metadata, and retained
both original hand endpoints in its posture primitive. A hand-labelled prospective
goal therefore did not create a genuine hand-reaching task.

The earlier 459-, 635-, 671- and 718-feature models, their layouts, quotas, source
archives and sticky stops remain unchanged. Their successful and failed outcomes
are not retrospectively reclassified under this new task contract.

## Contact Configuration

The new `contact_task_v1` separates measured contacts from desired support and
controller plans. Limb order is LH/RH/LF/RF; the force allocator uses an explicit
LF/RF/LH/RH permutation. A hold assignment is not proof that contact remains active.

| Task | Required Support | Measured Goal |
| --- | --- | --- |
| Rest | Both hands and both feet | Supported acquisition of an explicit body region, then stabilization |
| Hand preparation/unload | Both feet and both attached hands | Actual selected-hand relief and full destination-reference feasibility at measured root pose |
| Hand release/reach | Both feet and the other hand | Selected grasp detached and physically separated; target capture/stabilization for transfer |
| Foot preparation/unload | Both hands and both feet until release is required | Actual selected-foot relief and destination-reference feasibility |
| Foot release/target move | Both hands and the other foot | Real separation, actual destination support for transfer, loading and stabilization |

Three-point support is not synonymous with foot release. Rest has no placeholder
moving foot or destination. Attached unloading is distinct from release. No task
permits dropping a nonselected required contact. The final supported configuration
names real hold IDs, and moving tasks resolve an actual compiled destination rather
than a separately editable point.

Destination preparation is checked with the full analytic endpoint/ROM solve at
both measured root poses, without fractional-target fallback or root projection.
It is not a collision/path/landing certificate. Actual target capture or foot
loading is stronger continuation evidence and remains separately measured.

## Movement-Appropriate Candidates

These are preregistered candidates, **not physical qualification**:

- A: preserve the compact source four and its original resting reference. Rest
  starts 20-30 mm higher must acquire a finite supported region around the nominal
  body position; a stable elevated start is not automatically task completion.
- B: add real bilateral hand targets 60 mm outward and 40 mm upward. The seated
  arms have little frozen-root reach reserve, so whole-body preparation is allowed.
- C: use a more extended support candidate with hands and nominal root 100 mm
  higher, foot span scaled to 0.90, and a real foothold 130 mm outward/60 mm upward.
  Its less-crouched legs and greater hand-to-foot moment arm are hypotheses to test,
  not proof that one-foot support will work.
- D: retain explicit hand/foot height asymmetry and target variation. Validation
  and test geometries have independent height/span/target values and never train.

The anchor source geometry is not overwritten. Additional targets change the new
model and require fresh source/contact qualification. Whole-body six-row force
and moment equilibrium, actual friction, grip capacity, and motor limits screen
each candidate. There is no horizontal foot-between-hands ordering veto.

## Control And Learning

The new observation has 636 features with real geometry, selected limb, current and
desired contacts, commands, measured windows, root-region intent and full-endpoint
feasibility. Valid zero-load hands encode finite unavailable ratios for the policy
without manufacturing unloading evidence.

The initial actor exposes nine task-space coordinates through a 26-wide learner
carrier: virtual body XYZ/yaw, destination progress, normal/tangent offsets,
support intent and a separate grip request. Analytic coordination produces bounded
25-hinge requests; it never writes the physical root or injects reactions. This
is reduced task-space authority, not independent 25-motor learning or a named
technique. The full-motor alternative is explicitly separate.

The positive comparator uses measured load, support, root and endpoint feasibility.
Small hand-reference preload may precede detachment; actual release still requires
the existing physical lifecycle and separation deadline. No comparator trajectory
or optimized motion becomes a BC label. PPO learns only from its own interactions.

Training requires independent Native and GPU source/task qualification. Initial
hand and foot categories use their appropriate registered source layouts rather
than requiring a foot-release policy on the rest benchmark. Further layout
expansion requires frozen, per-operation/per-limb competence on seen and distinct
validation geometry. Compatible new actors may resume; older observation/action
ABIs remain independent baselines, never silent migrations.

## Edging Hypothesis

The existing rigid BOX can represent loaded sole-edge points. Prior short failed
probes do not prove sustained edging or its impossibility. Test one foot at a time
with 3/5/8-degree relative roll, initially without mandatory yaw. Medial means
local +X on LF and -X on RF, not a yaw angle.

Qualification requires actual admissible sole-bottom load, at least 70% in the
outer normalized side band, signed centroid at least 0.50, at least 15% actual body
weight on the probe foot, legitimate remaining supports, friction/slip compliance,
and 0.5 continuous stable seconds at both measurement epochs. Geometry, friction,
0.9 normal alignment and original actuator/ROM/speed limits are not weakened.

## Camera Hypothesis

The old 315-degree camera can sit behind the opaque wall. The new primary camera
is `behind_climber`, on the accessible side derived from the authenticated wall
plane/normal. `rear_oblique` adds lateral separation while staying on that side.
Wall opacity is retained; camera geometry and wall-only rays are checked against
recorded landmarks. Decoded MP4 keyframes must be inspected before claiming that
the visible result is corrected. Camera work cannot change simulated behavior.

## Execution Boundary

At this reassessment, no new physical qualification, PPO or rendered-frame
verification has occurred. One fresh independently supervised campaign is required
for all such work. Every historical account remains closed or halted. A new hard
safety/resource/integrity stop terminates all further expensive execution; unused
arithmetic time is not authority to reopen it.
