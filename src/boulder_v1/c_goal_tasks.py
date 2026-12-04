"""Grounded C/Toe-v1 cold starts and goal declarations, independent of the carrier.

No task is dynamically qualified here. Reset poses are scratch proposals; a
carrier must acquire the hands and establish measured support before task time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from types import MappingProxyType

import mujoco as mj
import numpy as np

from .contact_geometry import Frame
from .contact_ik import solve_foot_reference
from .schema import Limb, Vec3
from .unified_body import BODY_PROFILES, Variant
from .unified_contact import ContactModel, build_contact_model
from .unified_layouts import UnifiedLayout, make_unified_layout
from .unified_preparation import prepare_unified_source


# Axis order is part of the v1 case/condition ABI; never infer it by sorting.
SPLITS = ("train", "development", "final")
LAYOUTS = ("compact_anchor", "easy_slab", "easy_slab_offset")
PROFILES = ("baseline", "grip_90")
FAMILIES = ("shift", "rise", "heel", "unload", "contact_transition")
HAND_FAMILY = "detached_hand"
LEVELS = ("near", "far")
LIMBS = tuple(Limb)  # LH, RH, LF, RF; -1 in the condition means whole body.
RF = LIMBS.index(Limb.RIGHT_FOOT)
ENTRY_S = 1.25  # Historical CPU settle duration; not a support certificate.
_BASELINE = BODY_PROFILES["baseline"]
_BODY_PROFILES = (_BASELINE, replace(_BASELINE, name="grip_90", grip_capacity=.9 * _BASELINE.grip_capacity))


@dataclass(frozen=True, order=True)
class Case:
    case_id: int
    split: str
    layout: str
    profile: str
    family: str
    level: str
    moving_limb: Limb | None
    # COM displacement, heel rise and landing registration in metres;
    # partial unload is the fractional loss of source normal load.
    value: float

    @property
    def id(self) -> str:
        return ":".join((self.split, self.layout, self.profile, self.family, self.level))

    @property
    def categorical_ids(self) -> tuple[int, int, int, int, int, int]:
        """Split, layout, profile, family, level, moving limb (-1 for whole body)."""
        limb = -1 if self.moving_limb is None else LIMBS.index(self.moving_limb)
        return (SPLITS.index(self.split), LAYOUTS.index(self.layout), PROFILES.index(self.profile),
                FAMILIES.index(self.family), LEVELS.index(self.level), limb)


# Each row is a split with near/far pairs in FAMILIES order. These are commands,
# not a reachability study or scored successes. Both shift directions are used.
_VALUES = (
    ((-.010, .020), (.006, .012), (.008, .014), (.12, .18), (-.025, .025)),
    ((-.013, .023), (.008, .016), (.010, .016), (.13, .19), (-.015, .015)),
    ((-.016, .026), (.010, .020), (.012, .018), (.14, .20), (-.005, .005)),
)


def _catalog() -> tuple[Case, ...]:
    cases = []
    for split, family_values in zip(SPLITS, _VALUES, strict=True):
        layouts = LAYOUTS if split == "final" else LAYOUTS[:2]
        for layout in layouts:
            for profile in PROFILES:
                for family_index, family in enumerate(FAMILIES):
                    limb = None if family in ("shift", "rise") else Limb.RIGHT_FOOT
                    for level, value in zip(LEVELS, family_values[family_index], strict=True):
                        cases.append(Case(len(cases), split, layout, profile, family, level, limb, value))
    return tuple(cases)


CASES = _catalog()
CASE_BANKS = MappingProxyType({split: tuple(c for c in CASES if c.split == split) for split in SPLITS})
TRAIN_CASES = CASE_BANKS["train"]


def easy_slab(*, offset_variant: bool = False) -> UnifiedLayout:
    """The exact easy-transfer layout, or a real held-out RF destination variant."""
    layout = make_unified_layout("slab")
    source = layout.scene.region(layout.scene.start_configuration[Limb.RIGHT_FOOT])
    destination = layout.destinations[Limb.RIGHT_FOOT]
    tilt = np.deg2rad(9.)
    lateral, height = (.130, .030) if offset_variant else (.115, .022)
    offset = (lateral, height * np.sin(tilt), height * np.cos(tilt))
    regions = []
    for region in layout.scene.contact_regions:
        if region.id == destination:
            region = replace(region, position=tuple(np.add(source.position, offset)),
                             half_size=(.040, *source.half_size[1:]))
            if offset_variant:
                # Pitch only the destination about world X, not wall or supports.
                pitch = np.arctan2(-region.normal[2], -region.normal[1]) + np.deg2rad(4.)
                region = replace(region, normal=(0., -np.cos(pitch), -np.sin(pitch)))
        regions.append(region)
    name = "easy_slab_rf_offset_v1" if offset_variant else "easy_slab_rf_v1"
    scene = replace(layout.scene, contact_regions=tuple(regions),
                    metadata={**layout.scene.metadata, "layout_id": name})
    return replace(layout, name=name, scene=scene)


def _pointed_pose(cm: ContactModel, pose: np.ndarray) -> tuple[np.ndarray, dict]:
    """Minimal reproduction of probe_c_active_toe.pointed_setup's RF IK."""
    m = cm.native
    d = mj.MjData(m)
    d.qpos[:] = pose
    mj.mj_kinematics(m, d)
    box, site, hold = cm.limb_geoms[RF], cm.limb_sites[RF], cm.hold_geoms[cm.source[RF]]
    tread = d.geom_xmat[hold].reshape(3, 3)
    if m.geom_type[hold] != mj.mjtGeom.mjGEOM_BOX or not np.allclose(tread[:, 2], cm.foot_normals[cm.source[RF]]):
        raise ValueError("Pointed seed requires the compiled compact RF box tread")
    pitch_deg = -15.
    c, s = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
    rot = tread @ [[1., 0., 0.], [0., c, -s], [0., s, c]]
    toe_target = d.geom_xpos[hold] + tread @ [0., .015, m.geom_size[hold, 2] - .000020]
    site_local = (d.site_xpos[site] - d.geom_xpos[box]) @ d.geom_xmat[box].reshape(3, 3)
    target = Frame(tuple(toe_target + rot @ (site_local - (0., .060, -.018))), tuple(map(tuple, rot)))
    sol = solve_foot_reference(m, pose, Limb.RIGHT_FOOT, target, max_iterations=24)
    if not sol.converged:
        raise RuntimeError(f"Pointed RF seed IK did not converge: {sol.reason}")
    q = np.asarray(sol.qpos)
    changed = np.flatnonzero(q != pose)
    names = tuple(m.joint(i).name for i in range(m.njnt) if m.jnt_qposadr[i] in changed)
    if any(not n.startswith(("right_hip_", "right_ankle_", "right_knee")) for n in names):
        raise RuntimeError("Pointed RF seed changed a frozen coordinate")
    return q, dict(iterations=sol.iterations, changed_joints=names, pitch_deg=pitch_deg,
                   error_m=sol.position_error, error_rad=sol.orientation_error)


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def fixture_identity(cm: ContactModel) -> dict:
    """Exact XML/MJB identity plus the real, non-MJB contact-owner parameters.

    Call on the pristine model, before a runtime owner patches equality anchors.
    The MJB digest is MuJoCo-version-specific; no model is written to disk.
    """
    mjb = np.empty(mj.mj_sizeModel(cm.native), dtype=np.uint8)
    mj.mj_saveModel(cm.native, buffer=mjb)
    compiled = hashlib.sha256(mjb).hexdigest()
    contact_arrays = (
        "limb_geoms", "collision_geoms", "limb_bodies", "limb_sites", "capture_sites", "hold_geoms", "hold_sites",
        "eq_lookup", "eq_hands", "eq_holds", "eq_bodies", "stepable", "foot_normals", "pull_local", "cone_cos",
        "capacity", "source", "destinations",
    )
    contact = {key: getattr(cm, key).tolist() for key in contact_arrays}
    contact.update(schema="c-goal-contact-v1", compiled_model_sha256=compiled, hold_ids=cm.hold_ids,
                   shoe=cm.shoe, variant=cm.variant.value, rules=asdict(cm.rules))
    return dict(model_sha256=cm.model_sha256, compiled_model_sha256=compiled,
                contact_sha256=_digest(contact), profile_sha256=_digest(asdict(cm.profile)),
                mujoco_version=mj.__version__)


def build_fixture(layout: str, profile: str = "baseline") -> tuple[ContactModel, dict]:
    """Fresh C/Toe-v1 model and cold ``seed_qpos``, ``ref`` and ``feedforward_tau``.

    References (rad) and feedforward motor torques (Nm, before dividing by gear)
    are in actuator order. Each layout/profile separately fits the historical
    stock prior before substituting the mesh, with the same profile and unchanged
    articulated plant. No baseline prior is transplanted into reduced grip.
    """
    if (layout, profile) == ("slab_hand", "baseline"):
        from .c_goal_hand_seed import detached_hand_fixture
        cm, qpos, ref, tau, bias = detached_hand_fixture()
        return cm, dict(layout=layout, profile=profile, seed_qpos=qpos, ref=ref, feedforward_tau=tau,
                        gravity_bias=bias, seed_sha256=_digest([qpos.tolist(), ref.tolist(), tau.tolist(), bias.tolist()]),
                        **fixture_identity(cm))
    if layout not in LAYOUTS or profile not in PROFILES:
        raise ValueError(f"Unknown C-goal layout/profile: {layout!r}/{profile!r}")
    geometry = (make_unified_layout(layout) if layout == "compact_anchor"
                else easy_slab(offset_variant=layout == "easy_slab_offset"))
    body = _BODY_PROFILES[PROFILES.index(profile)]
    stock = build_contact_model(geometry, Variant.DIRECTIONAL, body)
    cm = build_contact_model(geometry, Variant.DIRECTIONAL, body, shoe="toe-v1")
    m = cm.native
    for field in ("qpos0", "jnt_qposadr", "jnt_dofadr", "jnt_range", "actuator_trnid", "actuator_gear",
                  "actuator_ctrlrange", "body_mass", "body_inertia", "body_ipos", "body_iquat"):
        if not np.array_equal(getattr(m, field), getattr(stock.native, field)):
            raise RuntimeError(f"Stock seed plant changed on mesh substitution: {field}")
    prep = prepare_unified_source(stock)
    if prep.failure_reason or prep.qpos is None or prep.torque_ff is None:
        raise RuntimeError(f"{layout}/{profile} stock preparation failed: {prep.failure_reason}")
    qpos, tau = np.asarray(prep.qpos), np.asarray(prep.torque_ff)
    ik = None
    if layout == "compact_anchor":
        qpos, ik = _pointed_pose(cm, qpos)
    ref = qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]]

    # The actual mesh must have all intended source manifolds and no other
    # penetrating pairs at its reset. This is collision screening, not support.
    data = mj.MjData(m)
    data.qpos[:] = qpos
    mj.mj_fwdPosition(m, data)
    pairs = tuple((int(g), int(h)) for g, h in zip(cm.collision_geoms, cm.hold_geoms[cm.source], strict=True))
    allowed = set(map(frozenset, pairs))
    present = set()
    for row in data.contact:
        pair = frozenset((row.geom1, row.geom2))
        if row.dist <= -cm.rules.max_penetration_m or (row.dist < -1e-6 and pair not in allowed):
            names = (m.geom(row.geom1).name, m.geom(row.geom2).name)
            raise RuntimeError(f"{layout}/{profile} unexpected reset penetration: {names}, {row.dist:g} m")
        if row.dist <= 0.:
            present.add(pair)
    if allowed - present:
        raise RuntimeError(f"{layout}/{profile} missing source manifold at reset")
    dst_geom = int(cm.hold_geoms[cm.destinations[RF]])
    dst_gap = float(mj.mj_geomDistance(m, data, pairs[RF][0], dst_geom, 1., None))
    if dst_gap <= .0002:
        raise RuntimeError(f"{layout}/{profile} RF destination is not clear at reset: {dst_gap:g} m")
    identity = fixture_identity(cm)
    seed = dict(seed_qpos=qpos, ref=ref, feedforward_tau=tau, layout=layout, profile=profile,
                source_holds=tuple(cm.hold_ids[h] for h in cm.source), stock_model_sha256=stock.model_sha256,
                seed_sha256=_digest([qpos.tolist(), ref.tolist(), tau.tolist()]), pointed_ik=ik,
                reset_destination_gap_m=dst_gap, **identity)
    return cm, seed


@dataclass(frozen=True)
class GoalCondition:
    family: str
    family_id: int
    level: str
    level_id: int
    moving_limb: int
    axis: str
    axis_world: Vec3
    value: float
    target_displacement_world: Vec3 | None = None
    target_scalar: float | None = None
    source_hold: int | None = None
    destination_hold: int | None = None
    target_site_world: Vec3 | None = None
    target_rotation_world: tuple[Vec3, Vec3, Vec3] | None = None


def goal_condition(case: Case, cm: ContactModel, seed_data: dict) -> GoalCondition:
    """Resolve a shared world-frame command; never authorize support/landing.

    COM/heel changes are relative to measured task entry, not the cold pose.
    Unload is a partial source-load reduction, with the source still carrying
    load. Full separation is a later phase. Contact transition requires the real
    destination, not merely a site displacement or proximity. Its displacement
    is from the cold RF site to the fixed target; use the absolute target after
    the carrier's settle instead of adding that displacement to a live site.
    """
    if (not 0 <= case.case_id < len(CASES) or CASES[case.case_id] != case
            or (case.layout, case.profile) != (seed_data["layout"], seed_data["profile"])
            or cm.model_sha256 != seed_data["model_sha256"]):
        raise ValueError("C-goal case, contact model and seed fixture do not match")
    _, _, _, family_id, level_id, limb = case.categorical_ids
    fields = (case.family, family_id, case.level, level_id, limb)
    if case.family in ("shift", "rise"):
        shift = case.family == "shift"
        axis = (1., 0., 0.) if shift else (0., 0., 1.)
        return GoalCondition(*fields, "world_x" if shift else "world_z", axis, case.value,
                             target_displacement_world=tuple(case.value * x for x in axis))

    src = int(cm.source[limb])
    if case.family == "unload":
        return GoalCondition(*fields, "source_normal_reduction_fraction", tuple(cm.foot_normals[src]), case.value,
                             target_scalar=case.value, source_hold=src)
    if case.family == "heel":
        return GoalCondition(*fields, "source_tread_normal", tuple(cm.foot_normals[src]), case.value,
                             target_scalar=case.value, source_hold=src)

    m = cm.native
    data = mj.MjData(m)
    data.qpos[:] = seed_data["seed_qpos"]
    mj.mj_kinematics(m, data)
    dst = int(cm.destinations[limb])
    geom = int(cm.hold_geoms[dst])
    rot = data.geom_xmat[geom].reshape(3, 3)
    site = int(cm.limb_sites[limb])
    # The actual anatomical foot site sits above its flat sole. Register it
    # over the compiled top face, with the authored longitudinal goal offset.
    box = int(cm.limb_geoms[limb])
    box_up = data.geom_xmat[box].reshape(3, 3)[:, 2]
    above_sole = (data.site_xpos[site] - data.geom_xpos[box]) @ box_up + m.geom_size[box, 2]
    target = data.geom_xpos[geom] + rot @ (0., case.value, m.geom_size[geom, 2] + above_sole)
    return GoalCondition(*fields, "destination_tread_forward", tuple(rot[:, 1]), case.value,
                         target_displacement_world=tuple(target - data.site_xpos[site]), source_hold=src,
                         destination_hold=dst, target_site_world=tuple(target),
                         target_rotation_world=tuple(map(tuple, rot)))


def _table(weights: tuple[float, ...]) -> dict[int, float]:
    counts = tuple(sum(c.family == family for c in TRAIN_CASES) for family in FAMILIES)
    by_family = dict(zip(FAMILIES, (w / n for w, n in zip(weights, counts, strict=True)), strict=True))
    return {case.case_id: by_family[case.family] for case in TRAIN_CASES}


def _stage(stage: int) -> None:
    if type(stage) is not int or not 0 <= stage < len(FAMILIES):
        raise ValueError("Invalid C-goal curriculum stage")


def fixed_probabilities(family: str = "shift") -> dict[int, float]:
    """Train only one fixed family, uniform over its cases."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown C-goal family: {family!r}")
    return _table(tuple(float(f == family) for f in FAMILIES))


def sequential_probabilities(stage: int) -> dict[int, float]:
    """Train the stage's family only, with no prior-family retention."""
    _stage(stage)
    return fixed_probabilities(FAMILIES[stage])


def mixed_probabilities(stage: int) -> dict[int, float]:
    """60% current family and 40% uniformly split among earlier families."""
    _stage(stage)
    if stage == 0:
        return sequential_probabilities(0)
    return _table(tuple(.6 if i == stage else .4 / stage if i < stage else 0. for i in range(len(FAMILIES))))


def adaptive_probabilities(stage: int, train_success: dict[int, float]) -> dict[int, float]:
    """Half mixed retention; half proportional to active family shortfall.

    Provide task success rates in [0, 1] keyed only by training case ID.
    Missing training measurements use the neutral rate 0.5. No development or
    final result can weight the training distribution.
    """
    mixed = mixed_probabilities(stage)
    if any(type(i) is not int or i not in mixed or isinstance(rate, (bool, np.bool_))
           or not isinstance(rate, (int, float, np.integer, np.floating)) or not 0. <= rate <= 1.
           for i, rate in train_success.items()):
        raise ValueError("Adaptive statistics must be [0, 1] rates keyed by training case IDs only")
    shortfalls = []
    for family in FAMILIES[:stage + 1]:
        rates = [train_success.get(c.case_id, .5) for c in TRAIN_CASES if c.family == family]
        shortfalls.append(1. - sum(rates) / len(rates))
    total = sum(shortfalls)
    if total == 0.:
        return mixed
    extra = _table(tuple(s / total for s in shortfalls) + (0.,) * (len(FAMILIES) - stage - 1))
    return {i: .5 * (mixed[i] + extra[i]) for i in mixed}
