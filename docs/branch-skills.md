# Native Branch Candidates

This is bounded construction support, not physical qualification, an authorized
campaign runner, a trained controller or new qualified HL graph edges. Campaign
execution, metering and accounting remain external. No legacy library catalog,
authorization, GPU controller or frozen Macro1 input is changed.

## API

```python
from boulder_v1.branch_skills import build_branch_owner

env, guide, manifest = build_branch_owner(
    library, domain, budget,
    target_choice="alternative",  # "original" or "alternative"
    layout="near",               # "nominal", "near" or "far"
    foot_transit_clearance_m=.005, # default None: exact legacy guide behaviour
    foot_transit_lift_limit_m=.04,
)
```

`library.witnesses[domain]` supplies `config`, `capabilities`, `model_sha256` and
`source_pins`, using the existing `HybridOptionLibrary` witness structure. The
config supplies `profile`, `world`, `dt`, `episode_s`, `guide`, `guide_sha256`,
`guide_files`, `tempo`, `source_clearance`, `support_feedback`,
`cartesian_feedback`, `landing_load`, `event_guidance`, and optional `refine_hand`
and `refine_tail`. Support and Cartesian feedback must both be `True`; other
recipe values are retained. Case profile/model identity must match the supplied
domain before the extra hold is compiled. The library and its qualification are
not modified.

The budget must expose callable `charge` and `native_guard_installed is True`.
Construction does not charge counters or install/replace a meter. A true flag
alone does not authorize execution; the external campaign must own the real
global meter for every later reset/step, including failed source attempts.

Construction uses `motor_cases.case_fixture` and the maintained Native MJCF
author/compiler, adds the fixed hold before compilation, and copies the static
case source seed. It accepts no live pose/history. Returned `env.data` is fresh
at time zero; `manager`, `reference` and `q_ref` are unset. It does not reset,
settle, integrate, train or qualify a source. Case construction can reject scratch
source geometry. The new obstacle is additionally required to have more than
1 mm signed clearance from every climber geom at that static seed, including
masked proxy geoms. Failure raises without moving holds or retrying.

The owner is `mode="first_foot"`, `interrupt_on_move=True`, with one explicit
`LEFT_FOOT` target and `guide.feedforward` installed. Both choices in a layout
have identical compiled XML, physical world and static source seed. The original
`foot_target` and added `alternative_foot_target` both remain collidable.

The guide retains nominal first-LF samples. Its explicit nominal target sequence
is `("foot_target", "reach_target", "right_foot_target", "left_reach_target")`.
The existing minimum-jerk world shift uses the selected world's target site
minus the **nominal** target site in the pinned guide model. It never looks up
`alternative_foot_target` in that model. This is one bounded Cartesian reference
correction, not a newly solved trajectory, state adoption or force injection.

## Optional Sole Overflight

Both `build_branch_owner` and `CommandGuide` accept
`foot_transit_clearance_m=None, foot_transit_lift_limit_m=.04`. `None` bypasses
the transit correction entirely. The limit must be a finite real in `(0, .04]`
metres, and an enabled clearance must be finite with `0 < clearance < limit`.
Booleans are rejected. Cartesian feedback is required. This is an unqualified
controller-recipe change, not a new physical contact allowance.

`guide.prepare_foot_transit(env)` precomputes one scalar peak lift for the current
foot option without resetting, integrating or changing live data/reference. The
branch factory calls it during construction only when enabled. A guide used
directly prepares it lazily when needed. The calculation uses the pinned full
guide FK, its existing LIFT-to-LOAD world shift, the actual compiled shoe size
and site/center offset, and actual unselected STEP box poses/sizes. The selected
landing hold and moving limb's source are excluded. Only fixed boxes with
horizontal tops are supported; unsupported STEP geometry rejects the opt-in.

The corridor is sampled at no more than 10 ms guide-time spacing, bounded to
4096 samples. Adjacent projected full-shoe bounds are swept in each hold's local
tangent plane, expanded by the planning clearance. Rotated shoe half-extents,
not site/center height or the shoe's local thickness alone, determine clearance
above each intervening top plane. One peak height is derived to meet the sampled
clearance with a quintic LIFT-to-THREE_POINT rise. It is not accumulated per hold.
If the corridor intersects no unselected box, the correction is exactly zero;
the original branch's nonintersecting corridor is unchanged.

The lift remains at its peak after rising. Its quintic fade cannot begin before
the last sampled crossing plus one policy-period lookahead, and must wait until
the **whole measured shoe** has passed every crossed box's far edge, including
the planning margin. Exit evidence uses fresh FK of `env.data.qpos`, never
`q_ref`, the future guide goal, or the Cartesian scratch candidate. Reentry
during descent aborts. A new source-reference identity resets this runtime gate.

The fade ends with zero lift/rate/acceleration at the existing recorded LANDING
time; the landing endpoint, LOAD time and guide clock are not shifted. The latest
fade start reserves at least the existing LANDING-to-LOAD duration and two policy
periods. Excess required height, lack of a fade window, or a missed measured-exit
deadline raises `ValueError`. This is a controller/operational rejection, not
fabricated physical failure evidence, an RL transition or permission to retry.

The added height changes only the desired Cartesian foot position before the
existing single Jacobian correction. Motor rate/acceleration/ROM/torque bounds,
friction, contact auditing, support allocation and event/load/readiness rules
remain with their existing owners. Source/target geometry is never relocated.

`guide.foot_transit_diagnostics` returns a copied snapshot. The construction
manifest contains a snapshot under `foot_transit`; it is **not** updated as the
owner runs. Read the guide property for current runtime diagnostics. The recipe
records both numeric arguments and `foot_transit_source_version="sole_overflight_v1"`.
Default-disabled manifests retain the old recipe fields and omit `foot_transit`.

## Owner Overrides

`MotorEnv(..., route=None, fixture_factory=None)` keeps the exact default `ROUTE`
and legacy first-foot observation goals. An explicit `route` is an ordered
tuple/list of `(Limb, target_id)` pairs: four distinct limbs in route mode, or one
foot in first-foot mode. HOLD rejects an override. Explicit sources must be four
distinct physical supports; sources and targets must have physical HOLD geoms,
the limb's GRASP/STEP affordance and the corresponding compiled sites. Target
occupancy is checked in move order; moving to the limb's own source is rejected.
The first-foot distance uses the actual selected limb and target. Unmoved limbs
in an explicit first-foot task retain their source goals. This is not live route
switching or a sparse-state restart API.

`fixture_factory(profile, timestep_s, fixture="high_reach")` has the existing
six-value fixture ABI `(model, fresh_data, scene, profile, static_seed, metadata)`.
It is construction-only; source admission still belongs to `reset`.

`CommandGuide(..., nominal_target_ids=None)` keeps the legacy same-ID shift by
default. An explicit override requires Cartesian feedback and four nonempty IDs
in LF/RH/RF/LH guide-move order. Their sites must exist in the pinned base model.
This argument does not remap guide limbs or permit a nominal LF guide to serve a
different moving limb.

## Coordinates

The layout deltas below are fixed world metres relative to `foot_target`, never
scaled or selected by capability. Every original hold/source position is retained.
Case world offsets still apply once, before adding the alternative.

| Layout | Alternative Delta XYZ | Nominal-World Alternative Center XYZ |
| --- | --- | --- |
| `nominal` | `(-0.14, 0, 0)` | `(-0.3875, -0.3751804586846703, 0.3199340653885804)` |
| `near` | `(-0.14, 0, -0.02)` | `(-0.3875, -0.3751804586846703, 0.2999340653885804)` |
| `far` | `(-0.18, 0, 0.02)` | `(-0.4275, -0.3751804586846703, 0.3399340653885804)` |

In `train_nominal`, original LF target center XYZ is
`(-0.2475, -0.3751804586846703, 0.3199340653885804)`, with box half-size
`(0.06, 0.05, 0.03)` m. The added box inherits that half-size, normal and friction
and has only STEP affordance. Its foot site is 0.041 m above its center in this
world, as is the original's. The source LF box remains at
`(-0.1275, -0.3751804586846703, 0.23793406538858036)`.

The two target boxes have 0.02 m lateral edge separation in nominal/near layouts
and 0.06 m in far. This prevents static box overlap, not swing-path interference.
The alternative lies farther outboard than the original in all three layouts;
`near`/`far` are declared geometry labels, not measured reachability results.

## Manifest

The returned JSON-serializable dictionary has
`schema="boulder_native_branch_owner_v1"`. SHA256 values are lowercase hex.
Structured identity hashes use sorted-key, compact JSON with nonfinite values
forbidden; the implementation fingerprint uses the existing hybrid fingerprint.

| Fields | Meaning |
| --- | --- |
| `domain`, `target_choice`, `target_id`, `layout` | Requested candidate identity |
| `model_xml_sha256`, `compiled_model_sha256`, `mujoco_version`, `base_model_xml_sha256` | New XML, serialized model and originating case model identity |
| `profile`, `profile_sha256` | Full physical capability profile and identity |
| `world`, `world_sha256` | Full scene, including both targets, independent of choice/profile |
| `source`, `source_sha256` | Source contacts, static seed qpos, origin label and base model XML hash; not a live history snapshot |
| `recipe`, `recipe_sha256` | Guide paths/pins, nominal IDs, feedback/refinement settings, clearance, selected route, task clock/deadline and interrupt setting |
| `source_pins`, `implementation_sha256` | Current implementation bytes, including the new factory and maintained author/compiler, owner and teacher |
| `targets` | Both IDs mapped to `center_xyz_m`, `foot_site_xyz_m`, `half_size_m` |
| `extra_hold_seed_clearance_m` | Per-climber-geom signed distance to the added hold at the static seed only |
| `foot_transit` (enabled only) | Version, clearance/cap/peak height, bounded sample count/spacing, selected/source IDs, crossed obstacle IDs and exit directions, sampled before/after clearances, phase/fade deadlines, and construction-time runtime-gate snapshot |
| `episodes`, `native_steps` | Both zero at return; not later campaign accounting |
| `controller_qualified`, `physical_success` | Both `False` |
| `qualification`, `known_limitations` | Unexecuted-candidate status and explicit limitations |

For matched choices compare `model_xml_sha256`, `compiled_model_sha256`,
`world_sha256` and `source_sha256`. Recipe identities differ because the selected
route differs. Across capability profiles the physical world remains identical,
but the model, profile and source-seed identity may legitimately differ.

Transit diagnostics use `source_version`, `limb`, `source_id`, `target_id`,
`clearance_m`, `lift_limit_m`, `peak_lift_m`, `sample_count`,
`sample_period_max_s`, `continuous_certified=False`, `obstacles`, `phase_times_s`,
`fade_not_before_s`, `latest_fade_start_s`, `fade_start_s`, `measured_passed`,
and `last_lift_m`. Each obstacle records `id`, `crossing_start_s`,
`crossing_end_s`, `minimum_unlifted_clearance_m`, `minimum_planned_clearance_m`,
and `exit_direction_xyz`. Phase times are `lift`, `raised`, `landing`, and `load`.

## Limits

All existing native rate/acceleration/ROM/torque/speed guards, hand-only attachment
rules, friction checks, source-separation gates, both-epoch foot acquisition,
2 s loading, readiness and fatigue/event bookkeeping remain unchanged. The
first-foot owner claims no full-route success.

The unselected original hold can obstruct the alternative's shifted nominal
swing. Loaded-source drift can also consume the static extra-hold gap. There is
no continuous collision certificate, native landing/load result, robustness
result or capability-dependent HL benefit here. Separate real positive controls
for **both** choices in the **same** extra-hold world and compatible admitted
source/control/fatigue history are still required under parent-owned accounting.
Neither historical original-world success nor these CPU tests qualifies that
comparison. Live multi-option session/catalog development is out of scope.

Optional overflight is still sampled guide geometry, not a continuous rotation,
tracking or motor-timing certificate. Loaded root drift, a different realized
shoe rotation, or rate/acceleration projection can consume its margin. It does
not check shin/body collisions or make general obstacle detours. A feasible
scalar-height calculation does not establish Native support or physical success;
parent-owned positive controls remain necessary for the changed recipe.
