"""Offline, CPU-only pose and motor feedforward proposals for unified sources."""
from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from .contact import CAPTURE_DISTANCE, CAPTURE_ORIENTATION
from .contact_geometry import Frame, canonical_geometry
from .contact_ik import CollisionResidual, ContactIKResidual
from .geometry_preflight import contact_pairs, inspect_pose_geometry
from .grasp import AttachmentStateError
from .mjcf_builder import END_EFFECTOR_SITES
from .resting_layouts import layout_design
from .schema import ClimberProfile, Limb
from .static_control import estimate_static_feedforward
from .static_state import (
    StaticReference, _canonical_surface, _finite_state, _foot_residual,
    _unexpected_loaded_contacts, initialize_static_reference,
)
from .support import FORCE_TOLERANCE
from .unified_body import Variant
from .unified_layouts import make_unified_layout
from .whole_body_reference import solve_whole_body_reference

__all__ = ["UnifiedSourcePreparation", "prepare_unified_source"]

_WAIST = ("waist_yaw", "waist_pitch", "waist_roll")
# Root proposals relative to the source's hand/foot displacement, not trajectories.
_ROOT_OFFSETS = ((0., 0., 0.), (0., .04, .035), (0., .02, -.035),
                 (0., .03, -.07), (0., -.015, .035), (0., .015, .065), (0., -.015, .065))
_IK_TOL = 2e-7
_C_TOUCH_DEPTH = 20e-6
_FOOT_TOUCH_DEPTH = 5e-6


@dataclass(frozen=True)
class UnifiedSourcePreparation:
    """A local seed result, not a reset command or a trajectory certificate.

    ``torque_ff`` is in Nm, in native actuator order (not normalized ctrl).
    It is present only when preparation succeeds. Failed qpos, if present,
    is diagnostic only. ``instantaneous_contacts`` means both A/B captures
    and both native feet were verified on scratch with the returned torque.
    C still requires its own guarded contact owner; planned reactions are not
    observed C loads. Even A/B instantaneous evidence is not qualification.
    """

    qpos: tuple[float, ...] | None = None
    torque_ff: tuple[float, ...] | None = None
    geometric_errors: tuple[ContactIKResidual, ...] = ()
    collisions: tuple[CollisionResidual, ...] = ()
    failure_reason: str | None = None
    planned_root_balance_residual: float | None = None
    instantaneous_contacts: bool = False
    hand_loads_n: tuple[float, ...] = ()
    foot_normal_forces_n: tuple[float, ...] = ()

    @property
    def physical_qualified(self) -> bool:
        """Preparation integrates zero steps and never qualifies a source."""
        return False


def _source_handles(contact_model, intent, variant):
    """Bind the IK and guard seams to the same legacy frames as the owner."""
    model = contact_model.native
    hold_ids = tuple(contact_model.hold_ids)
    if len(set(hold_ids)) != len(hold_ids):
        raise ValueError("duplicate hold IDs")
    geoms = np.asarray(contact_model.limb_geoms)
    bodies = np.asarray(contact_model.limb_bodies)
    sites = np.asarray(contact_model.limb_sites)
    hold_geoms = np.asarray(contact_model.hold_geoms)
    hold_sites = np.asarray(contact_model.hold_sites)
    eq_lookup = np.asarray(contact_model.eq_lookup)
    if (any(a.shape != (len(Limb),) for a in (geoms, bodies, sites))
            or hold_geoms.shape != (len(hold_ids),)
            or hold_sites.shape != (len(Limb), len(hold_ids))
            or eq_lookup.shape != (2, len(hold_ids))):
        raise ValueError("invalid limb/hold/equality handle shapes")
    if model.eq_active0.any():
        raise ValueError("source capture constraints must start inactive")
    for i, limb in enumerate(Limb):
        hold = intent[limb]
        h = hold_ids.index(hold)
        geom = model.geom(f"{limb.value.lower()}_geom").id
        site = model.site(END_EFFECTOR_SITES[limb]).id
        target = model.site(("site_" if limb.is_hand else "site_step_") + hold).id
        if (geoms[i] != geom or sites[i] != site or bodies[i] != model.geom_bodyid[geom]
                or bodies[i] != model.site_bodyid[site]
                or hold_geoms[h] != model.geom(f"geom_{hold}").id or hold_sites[i, h] != target):
            raise ValueError(f"{limb.value}: source handles disagree with compiled legacy frames")
        if limb.is_hand:
            eq = int(eq_lookup[i, h])
            if not 0 <= eq < model.neq or model.eq_type[eq] != mujoco.mjtEq.mjEQ_CONNECT:
                raise ValueError(f"{limb.value}: missing source point-connect")
            bound = (model.eq_obj1id[eq], model.eq_obj2id[eq])
            kind = model.eq_objtype[eq]
            if not (kind == mujoco.mjtObj.mjOBJ_SITE and bound == (site, target)
                    or variant == Variant.DIRECTIONAL and kind == mujoco.mjtObj.mjOBJ_BODY
                    and set(bound) == {bodies[i], model.geom_bodyid[hold_geoms[h]]}):
                raise ValueError(f"{limb.value}: source point-connect belongs to a different pair")


def _directional_targets(residuals, targets):
    """Use measured collider distance, not site gap, to put viable hands in touch."""
    adjusted = dict(targets)
    for r in residuals:
        if not r.limb.is_hand:
            continue
        distance = r.signed_geom_distance
        if not (r.canonical_position_error <= CAPTURE_DISTANCE and r.orientation_alignment >= CAPTURE_ORIENTATION
                and -CAPTURE_DISTANCE < distance <= CAPTURE_DISTANCE):
            raise ValueError(f"{r.limb.value}: nominal seed outside legacy capture bounds")
        if distance < -_IK_TOL:
            continue
        offset = distance + _C_TOUCH_DEPTH
        if offset >= CAPTURE_DISTANCE:
            raise ValueError(f"{r.limb.value}: correction would exceed sub-mm placement bound")
        frame = adjusted[r.limb]
        adjusted[r.limb] = Frame(tuple(np.asarray(frame.position) - offset * np.asarray(frame.normal)),
                                 frame.rotation)
    return adjusted


def _directional_reference(model, data, ik, intent, regions, surfaces):
    """Check the C capture prerequisites without trying or activating a grasp."""
    data.qpos[:] = ik.qpos
    mujoco.mj_forward(model, data)
    if any(w.number for w in data.warning) or not _finite_state(model, data):
        raise ValueError("nonfinite native solve or numerical warning")
    for r in ik.residuals:
        if not r.limb.is_hand:
            continue
        if not (-CAPTURE_DISTANCE < r.signed_geom_distance <= 0.
                and r.canonical_position_error <= CAPTURE_DISTANCE
                and r.orientation_alignment >= CAPTURE_ORIENTATION):
            raise ValueError(f"{r.limb.value}: actual distance, legacy gap or facing outside bounds")
        hand = model.geom(f"{r.limb.value.lower()}_geom").id
        hold = model.geom(f"geom_{r.region_id}").id
        approach = -data.site(END_EFFECTOR_SITES[r.limb]).xmat.reshape(3, 3)[:, 2]
        # The native contact frame points from geom1 to geom2.
        if not any({c.geom1, c.geom2} == {hand, hold} and 0 <= c.efc_address < data.nefc
                   and data.efc_id[c.efc_address] == i and -CAPTURE_DISTANCE < c.dist <= 0.
                   and (approach @ c.frame[:3]) * (1. if c.geom1 == hand else -1.) >= CAPTURE_ORIENTATION
                   for i, c in enumerate(data.contact)):
            raise ValueError(f"{r.limb.value}: no active native hand contact with eligible facing")
    feet = tuple(_foot_residual(model, data, limb, regions[limb], surfaces[limb]) for limb in Limb if limb.is_foot)
    return StaticReference(ik.qpos, ik.target_pose, intent, feet)


def prepare_unified_source(contact_model) -> UnifiedSourcePreparation:
    """Fit declared four-contact starts using the supplied native MjModel.

    The same named-posture prior and bounded root search are used for the three
    variants. Current support intent is taken only from the layout's starts,
    never inferred from a target or filled in for the intentionally free limb.
    A/B use unchanged native contact admission. C receives the same legacy END
    frame tasks (approach = -Z) and an actual-contact check, not an attachment.
    All evaluations use fresh scratch data. Neither the supplied model nor any
    runtime state or equality anchor is modified.
    """
    model = contact_model.native
    layout = contact_model.layout
    variant = Variant(contact_model.variant)
    scene = layout.scene
    intent = dict(scene.start_configuration)
    if set(intent) != set(Limb):
        return UnifiedSourcePreparation(failure_reason="four_contact_source_required: "
                                        "layout declares fewer than four supports")

    profile = getattr(contact_model, "profile", None)
    if not isinstance(profile, ClimberProfile):
        profile = ClimberProfile("baseline")  # Unified B/C keep the original grip capacity.
    try:
        _source_handles(contact_model, intent, variant)
        capacity = getattr(contact_model, "capacity", None)
        grip_capacities = None
        if capacity is not None:
            hold_ids = tuple(contact_model.hold_ids)
            if np.shape(capacity) != (len(hold_ids),):
                raise ValueError("invalid hold capacity shape")
            grip_capacities = {limb: float(capacity[hold_ids.index(hold)])
                               for limb, hold in intent.items() if limb.is_hand}
            if not all(np.isfinite(value) and value > 0. for value in grip_capacities.values()):
                raise ValueError("source hands require positive finite capacity")
        root = model.joint("root")
        if root.type[0] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("root must be a named free joint")
        design = layout_design("symmetric")
        seed = model.qpos0.copy()
        root_qa = int(root.qposadr[0])
        seed[root_qa:root_qa + 7] = (*design["root_position"], *design["root_quaternion"])
        for name, angle in design["joints"].items():
            joint = model.joint(name)
            seed[joint.qposadr[0]] = np.clip(angle, *joint.range) if joint.limited[0] else angle
        waist = {name: seed[model.joint(name).qposadr[0]] for name in _WAIST}
        motors = tuple(model.joint(int(j)).name for j in model.actuator_trnid[:, 0])
        motor_dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        root_dof = int(root.dofadr[0])
        if set(motor_dofs) != set(range(model.nv)) - set(range(root_dof, root_dof + 6)) or len(set(motors)) != model.nu:
            raise ValueError("expected distinct motors on every non-root DOF")

        data = mujoco.MjData(model)
        data.eq_active[:] = False
        mujoco.mj_kinematics(model, data)
        regions = {limb: scene.region(hold) for limb, hold in intent.items()}
        surfaces = {limb: _canonical_surface(model, data, r) for limb, r in regions.items()}
        compact = make_unified_layout("compact_anchor").scene
        targets, shifts = {}, {}
        for limb, geometry in surfaces.items():
            prior = canonical_geometry(compact.region(compact.start_configuration[limb]))
            frame, base = ((geometry.hand_frame, prior.hand_frame) if limb.is_hand
                           else (geometry.foot_frame, prior.foot_frame))
            shifts[limb] = np.asarray(frame.position) - base.position
            # Locate the forefoot site 1 cm into the canonical tread; the
            # micrometre sole compression makes tangent touch numerically robust.
            target = (np.asarray(frame.position) + np.asarray(frame.rotation) @ (0., .01, -_FOOT_TOUCH_DEPTH)
                      if limb.is_foot and geometry.shape == "box" else frame.position)
            targets[limb] = Frame(tuple(target), frame.rotation)
        shift = sum((.35 if limb.is_hand else .15) * delta for limb, delta in shifts.items())
        pairs = contact_pairs(model, intent)
    except (ValueError, KeyError, TypeError, IndexError) as error:
        return UnifiedSourcePreparation(failure_reason=f"model_or_layout_mismatch: {error}")

    best = UnifiedSourcePreparation(failure_reason="ik_unresolved: no candidate evaluated")
    best_rank = (-1, -np.inf)

    def record(ik, rank, reason):
        nonlocal best, best_rank
        score = max(r.position_error + .12 * r.orientation_error for r in ik.residuals)
        score += max((-c.signed_distance for c in ik.collisions), default=0.)
        if (rank, -score) > best_rank:
            best_rank = (rank, -score)
            best = UnifiedSourcePreparation(ik.qpos, geometric_errors=ik.residuals,
                                            collisions=ik.collisions, failure_reason=reason)

    for delta in _ROOT_OFFSETS:
        root_position = seed[root_qa:root_qa + 3] + shift + delta
        root_target = Frame(tuple(root_position), ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))

        def solve(qpos, frames):
            return solve_whole_body_reference(model, scene, profile, qpos, intent, root_target=root_target,
                                              waist_target=waist, support_frames=frames,
                                              max_iterations=80, tolerance=_IK_TOL)

        try:
            ik = solve(seed, targets)
        except (ValueError, KeyError, FloatingPointError, np.linalg.LinAlgError) as error:
            return UnifiedSourcePreparation(failure_reason=f"ik_setup_rejected: {error}")
        try:
            if not ik.converged:
                record(ik, 0, f"ik_unresolved: {ik.reason}")
                continue
            inspection = inspect_pose_geometry(model, ik.qpos, pairs)
            if not inspection.feasible:
                record(ik, 1, f"geometry_rejected: {inspection.reason}")
                continue

            if variant == Variant.DIRECTIONAL:
                try:
                    adjusted = _directional_targets(ik.residuals, targets)
                    data.qpos[:] = ik.qpos
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_collision(model, data)
                    for limb in Limb:
                        if limb.is_foot:
                            _foot_residual(model, data, limb, regions[limb], surfaces[limb])
                    if adjusted != targets:
                        ik = solve(ik.qpos, adjusted)
                        if not ik.converged or not inspect_pose_geometry(model, ik.qpos, pairs).feasible:
                            raise ValueError("sub-mm adjustment failed IK or clearance")
                    reference = _directional_reference(model, data, ik, intent, regions, surfaces)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                    record(ik, 2, f"directional_touch_rejected: {error}")
                    continue
            else:
                reference, manager = initialize_static_reference(model, data, scene, profile, ik.qpos, intent,
                                                                 grip_capacities=grip_capacities)
        except (ValueError, KeyError, AttachmentStateError, FloatingPointError, np.linalg.LinAlgError) as error:
            record(ik, 2, f"source_guard_rejected: {error}")
            continue

        for feet_fraction in (.8, .7, .6, .9):
            try:
                allocation = estimate_static_feedforward(model, scene, profile, reference,
                                                         grip_capacities=grip_capacities,
                                                         allocation_mode="constrained", nominal_feet_fraction=feet_fraction)
                torque = np.array([allocation["torques_Nm"][name] for name in motors])
                ctrl = torque / model.actuator_gear[:, 0]
                if not np.isfinite(ctrl).all() or np.any(np.abs(ctrl) > .9 * model.actuator_ctrlrange[:, 1]):
                    raise ValueError("feedforward exceeds 90% of a compiled motor limit")
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                record(ik, 3, f"support_allocation_unresolved: {error}")
                continue
            result = UnifiedSourcePreparation(ik.qpos, tuple(map(float, torque)), ik.residuals, ik.collisions,
                                              planned_root_balance_residual=allocation["max_root_balance_residual"])
            if variant == Variant.DIRECTIONAL:
                return result

            data.ctrl[:] = ctrl
            mujoco.mj_forward(model, data)
            try:
                if (any(w.number for w in data.warning) or not _finite_state(model, data)
                        or not np.allclose(data.qfrc_actuator[motor_dofs], torque, rtol=0., atol=1e-9)
                        or _unexpected_loaded_contacts(model, data, {frozenset(p) for p in pairs})):
                    raise ValueError("invalid native solve/actuation or unexpected loaded contact")
                snapshot = manager.contact_snapshot()
                for limb in Limb:
                    if limb.is_hand:
                        hand = snapshot.hands[limb]
                        if not (hand.active and hand.valid and hand.measurement_valid and hand.region_id == intent[limb]):
                            raise ValueError(f"{limb.value}: native hand capacity/geometry rejected")
                        if grip_capacities is not None and hand.load > grip_capacities[limb]:
                            raise ValueError(f"{limb.value}: native load exceeds declared grip capacity")
                    else:
                        foot = snapshot.feet[limb]
                        if (not foot.measurement_valid or not foot.supporting or foot.slipping
                                or foot.support_regions != (intent[limb],)
                                or any(c.normal_force > FORCE_TOLERANCE and not c.admissible for c in foot.contacts)):
                            raise ValueError(f"{limb.value}: native foot load/friction/slip rejected")
            except (ValueError, AttachmentStateError) as error:
                record(ik, 4, f"instantaneous_preload_rejected: {error}")
                continue
            return replace(result, instantaneous_contacts=True,
                           hand_loads_n=tuple(snapshot.hands[l].load for l in Limb if l.is_hand),
                           foot_normal_forces_n=tuple(snapshot.feet[l].normal_force for l in Limb if l.is_foot))
    return best
