"""Contact-aware executable reference state; never physical contact evidence."""
from dataclasses import asdict, dataclass, field, replace
import math
from types import MappingProxyType

import mujoco
import numpy as np

from .contact_geometry import Frame
from .contact_ik import _rotation_error
from .mjcf_builder import END_EFFECTOR_SITES
from .reference_control import ReferenceTask, project_reference
from .runtime import validate_reference_pose
from .schema import Limb


def reference_frames(model, pose, limbs=tuple(Limb)):
    validate_reference_pose(model, pose)
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    scratch.qpos[:] = pose
    mujoco.mj_kinematics(model, scratch)
    return MappingProxyType({limb: Frame(tuple(scratch.site(END_EFFECTOR_SITES[limb]).xpos),
        tuple(map(tuple, (scratch.site(END_EFFECTOR_SITES[limb]).xmat if limb.is_hand else
            scratch.geom(limb.value.lower() + "_geom").xmat).reshape(3, 3)))) for limb in limbs})


def unloading_source_frame(model, moving, anchor, source_geometry, elapsed_s, duration_s):
    """Unload compliant source-reference compression before the permitted release window.

    The fixed anchor is retained. Only the moving contact's declared task moves
    toward the source tangent plane. Actual release/forces remain native-owned.
    The existing b>=0.95 release window determines the deadline, not a new clock.
    """
    if not moving.is_foot or not math.isfinite(duration_s) or duration_s <= 0. or not math.isfinite(elapsed_s):
        raise ValueError("Require a foot and a finite declared unloading clock")
    shoe, site = model.geom(moving.value.lower() + "_geom"), model.site(END_EFFECTOR_SITES[moving])
    local_rotation = np.empty(9)
    mujoco.mju_quat2Mat(local_rotation, shoe.quat)
    rotation = np.asarray(anchor.rotation)
    center = np.asarray(anchor.position) + rotation @ local_rotation.reshape(3, 3).T @ (shoe.pos - site.pos)
    surface = source_geometry.foot_surface_frame
    normal = np.asarray(surface.normal)
    gap = float(normal @ (center - surface.position) - np.abs(normal @ rotation) @ shoe.size)
    distance = max(0., 1e-6 - gap)
    if distance > .001 + 1e-6:
        raise ValueError("Source reference lies beyond the original 1 mm compliant-contact envelope")
    lo, hi = 0., 1.
    for _ in range(40):
        x = (lo + hi) * .5
        if x ** 3 * (10. - 15. * x + 6. * x * x) < .95:
            lo = x
        else:
            hi = x
    s = min(1., max(0., elapsed_s / (hi * duration_s)))
    blend = s ** 3 * (10. - 15. * s + 6. * s * s)
    return Frame(tuple(np.asarray(anchor.position) + distance * blend * normal), anchor.rotation)


def reference_twist(model, measured_qpos, q_ref, qd_ref, moving, root_velocity):
    """World reference twist combines measured FREE-root and reference motor rates."""
    root_velocity = np.asarray(root_velocity, dtype=float)
    if root_velocity.shape != (6,) or not np.isfinite(root_velocity).all():
        raise ValueError("Require a finite measured/declarative root velocity, not measured hinge rates")
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    scratch.qpos[:] = q_ref
    scratch.qpos[:7] = np.asarray(measured_qpos)[:7]
    validate_reference_pose(model, scratch.qpos)
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    velocity = np.asarray(qd_ref).copy()
    velocity[:6] = root_velocity
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, scratch, jp, jr, model.site(END_EFFECTOR_SITES[moving]).id)
    return np.r_[jp @ velocity, jr @ velocity]


@dataclass(frozen=True)
class RootReferenceGuide:
    """Phase-authored unactuated body intent, not a root command or achieved pose."""
    roots: tuple
    dt: float
    start_time_s: float

    def __post_init__(self):
        roots = tuple(tuple(float(x) for x in q) for q in self.roots)
        if (not roots or len(roots) > 20001 or isinstance(self.dt, bool) or not math.isfinite(self.dt) or self.dt <= 0.
                or not math.isfinite(self.start_time_s) or self.start_time_s < 0.
                or any(len(q) != 7 or not all(math.isfinite(x) for x in q)
                       or not math.isclose(np.linalg.norm(q[3:]), 1., rel_tol=0, abs_tol=1e-8) for q in roots)):
            raise ValueError("Require a finite native-clock body guide with unit root quaternions")
        object.__setattr__(self, "roots", roots)

    def at(self, time_s):
        tick = (time_s - self.start_time_s) / self.dt
        if not math.isfinite(tick) or tick < -1e-6:
            raise ValueError("Body guide cannot move its declared phase clock")
        index = min(len(self.roots) - 1, max(0, int(math.floor(tick + 1e-7))))
        return self.roots[index]


@dataclass(frozen=True)
class ContactReferenceState:
    q_ref: tuple
    qd_ref: tuple
    anchors: object
    contact_ids: object
    anchor_root_qpos: tuple
    time_s: float
    anchor_time_s: float
    accepted_index: int = 0
    qdd_ref: tuple = ()
    generation_root_qpos: tuple = ()
    generation_root_input_time_s: float | None = None
    continuation_plan: object = None
    continuation_index: int = 0
    source_departure: object = None
    locked: bool = False
    nominal_q_ref: tuple = ()
    phase: str = ""
    root_guide: object = None
    task_frames: object = field(default_factory=dict)
    motor_torque_Nm: tuple = ()
    task_twists: object = field(default_factory=dict)

    def __post_init__(self):
        for name in ("q_ref", "qd_ref", "qdd_ref", "anchor_root_qpos", "generation_root_qpos", "nominal_q_ref", "motor_torque_Nm"):
            values = tuple(float(v) for v in getattr(self, name))
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Reference history must be finite")
            object.__setattr__(self, name, values)
        if (not math.isfinite(self.time_s) or not math.isfinite(self.anchor_time_s) or self.anchor_time_s < 0.
                or self.time_s < self.anchor_time_s or not isinstance(self.accepted_index, int)
                or isinstance(self.accepted_index, bool) or self.accepted_index < 0 or not isinstance(self.locked, bool)
                or set(self.anchors) != set(self.contact_ids)
                or any(not isinstance(l, Limb) for l in self.anchors)
                or any(not isinstance(h, str) or not h.strip() for h in self.contact_ids.values())):
            raise ValueError("Invalid reference clock or contact identities")
        anchors = {l: ReferenceTask(l, f, .00025, .001).frame for l, f in self.anchors.items()}
        object.__setattr__(self, "anchors", MappingProxyType(anchors))
        object.__setattr__(self, "contact_ids", MappingProxyType(dict(self.contact_ids)))
        object.__setattr__(self, "task_frames", MappingProxyType({l: ReferenceTask(l, f, .00025, .001).frame
                                                                for l, f in self.task_frames.items()}))
        twists = {l: tuple(float(v) for v in t) for l, t in self.task_twists.items()}
        if any(l not in self.anchors or len(t) != 6 or not all(math.isfinite(v) for v in t) for l, t in twists.items()):
            raise ValueError("Require finite accepted world-task twists")
        object.__setattr__(self, "task_twists", MappingProxyType(twists))

    def __deepcopy__(self, memo):
        return self

    @property
    def foot_anchors(self):
        return MappingProxyType({l: f for l, f in self.anchors.items() if l.is_foot})

    @property
    def reference_target_time_s(self):
        return self.time_s

def initialize_contact_reference(model, measured_qpos, q_ref, qd_ref, contacts, *, time_s):
    validate_reference_pose(model, q_ref)
    validate_reference_pose(model, measured_qpos)
    rate = np.asarray(qd_ref, dtype=float)
    if rate.shape != (model.nv,) or not np.isfinite(rate).all():
        raise ValueError("Require complete reference rates, not physical velocities")
    nonmotor = np.ones(model.nv, dtype=bool)
    nonmotor[model.jnt_dofadr[model.actuator_trnid[:, 0]]] = False
    if np.any(rate[nonmotor] != 0.):
        raise ValueError("Unactuated coordinates have no executable reference rate")
    return ContactReferenceState(tuple(q_ref), tuple(rate), reference_frames(model, measured_qpos, contacts),
        contacts, tuple(measured_qpos[:7]), float(time_s), float(time_s),
        generation_root_qpos=tuple(measured_qpos[:7]), generation_root_input_time_s=float(time_s))


def begin_contact_move(model, state, measured_qpos, reference, contacts, *, time_s):
    """Rebind unactuated metadata at an exact stopped primitive boundary, not anchors."""
    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    if (not isinstance(state, ContactReferenceState) or dict(state.contact_ids) != dict(contacts)
            or not math.isclose(state.time_s, time_s, rel_tol=0, abs_tol=1e-9)
            or np.any(np.asarray(state.qd_ref) != 0.)
            or not np.array_equal(np.asarray(state.q_ref)[qi], np.asarray(reference.qpos)[qi])):
        raise ValueError("Primitive handoff must retain contact identity and exact stopped motor history")
    from .whole_body_control import current_dynamics
    return replace(state, q_ref=tuple(reference.qpos),
        anchor_root_qpos=tuple(reference.qpos[:7]) if current_dynamics() is not None else tuple(measured_qpos[:7]),
        anchor_time_s=float(time_s), generation_root_qpos=tuple(measured_qpos[:7]),
        continuation_plan=None, continuation_index=0, source_departure=None, locked=False,
        nominal_q_ref=(), phase="", root_guide=None, task_frames={}, task_twists={})


def finish_contact_move(model, state, reference, moving, target_frame, contacts):
    """Reference-intent handoff only; the native owner must already verify acquisition."""
    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    if (np.any(np.asarray(state.qd_ref) != 0.)
            or not np.array_equal(np.asarray(state.q_ref)[qi], np.asarray(reference.qpos)[qi])
            or any(contacts.get(l) != h for l, h in state.contact_ids.items() if l != moving)):
        raise ValueError("Final admission cannot replace reference motors/rates or other contact identities")
    return replace(state, q_ref=tuple(reference.qpos), anchors={**state.anchors, moving: target_frame},
        contact_ids=dict(contacts), locked=True, continuation_plan=None, continuation_index=0, source_departure=None)


def _root_compensated_preference(model, measured, state, nominal, tasks, phase, plan, index, root_guide):
    """Resolved task transport plus a null-space posture preference, without lag.

    This is a first-order preference, NOT a command or a feasibility certificate.
    The constrained projection still decides the complete next executable knot.
    Incremental guide motion retains posture intent without returning each tick
    to stale frozen-root motor coordinates or waiting until a tube is exhausted.
    """
    joints = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    preferred = np.asarray(state.q_ref).copy()
    if plan is not None and index == 1:
        predecessor = plan.qpos[0]
    elif state.nominal_q_ref and (state.phase == phase or {state.phase, phase} <= {"REACH", "LANDING"}):
        predecessor = state.nominal_q_ref
    else:
        predecessor = state.q_ref
    if phase not in ("SOURCE_STABILIZE", "THREE_POINT", "SETTLE", "FINAL_HOLD"):
        preferred[qi] += np.asarray(nominal)[qi] - np.asarray(predecessor)[qi]
    if state.locked:
        return preferred
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    posture_bias = (phase in ("UNLOAD", "LOAD_TRANSFER") and root_guide is not None and len(root_guide.roots) > 1)
    # Preparation preferences may use the contact tubes; exact six-task leg
    # transport would otherwise cancel every intended equilibrium bias.
    scratch.qpos[:] = preferred if posture_bias else state.q_ref
    scratch.qpos[:7] = state.generation_root_qpos
    mujoco.mj_kinematics(model, scratch)
    limbs = tuple(dict.fromkeys(task.limb for task in tasks))
    previous = {l: (scratch.site(END_EFFECTOR_SITES[l]).xpos.copy(),
        (scratch.site(END_EFFECTOR_SITES[l]).xmat if l.is_hand else
         scratch.geom(l.value.lower() + "_geom").xmat).reshape(3, 3).copy()) for l in limbs}
    scratch.qpos[qi] = preferred[qi]
    scratch.qpos[:7] = measured[:7]
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    rows, errors = [], []
    targets = {}
    for task in tasks:
        targets.setdefault(task.limb, task.frame)
    for limb in limbs:
        site = scratch.site(END_EFFECTOR_SITES[limb])
        rotation = (site.xmat if limb.is_hand else scratch.geom(limb.value.lower() + "_geom").xmat).reshape(3, 3)
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, scratch, jp, jr, site.id)
        angular = jr[:, vi]
        if limb.is_hand:
            angular = (np.eye(3) - np.outer(rotation[:, 2], rotation[:, 2])) @ angular
        rows.append(np.vstack((jp[:, vi], .12 * angular)))
        fallback = targets[limb] if posture_bias else Frame(tuple(previous[limb][0]), tuple(map(tuple, previous[limb][1])))
        old_target = (plan.task_frames[0][limb] if plan is not None and index == 1 else
                      state.task_frames.get(limb, fallback))
        delta = np.asarray(targets[limb].position) - old_target.position
        angular_delta = _rotation_error(np.asarray(old_target.rotation), np.asarray(targets[limb].rotation), limb.is_hand)
        actual_delta = _rotation_error(previous[limb][1], rotation, limb.is_hand)
        errors.append(np.r_[previous[limb][0] + delta - site.xpos, .12 * (angular_delta - actual_delta)])
    if rows:
        error = np.concatenate(errors)
        if np.max(np.abs(error), initial=0.) > 1e-12:
            preferred[qi] += np.linalg.lstsq(np.vstack(rows), error, rcond=1e-9)[0]
    return preferred


def assess_reference_interval(model, measured_qpos, q_ref, *, dt, allowed_pairs, clearance_m=.001, details=False):
    """Actual interval and prospective-reference geometry, not native contact evidence."""
    from .geometry_preflight import assess_interval_clearance, inspect_pose_geometry

    measured = np.asarray(measured_qpos, dtype=float)
    validate_reference_pose(model, measured)
    reference = measured.copy()
    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    reference[qi] = np.asarray(q_ref)[qi]
    interval = assess_interval_clearance(model, measured, dt, allowed_pairs,
        clearance_m=clearance_m, retain_contributions=details)
    candidate = inspect_pose_geometry(model, reference, allowed_pairs, clearance_m=clearance_m)
    return dict(feasible=interval.feasible and candidate.feasible, actual_geometry=interval.nominal_result.to_dict(),
        candidate_geometry=candidate.to_dict(), geometry=interval.to_dict() if details or not interval.feasible else interval.to_summary())


def _bind_continuation(model, state, plan, index, phase, dt):
    from .contact_reference import ReferenceContinuationPlan, _continuation_bounds
    from .reference_control import validate_motor_knot

    expected = "alignment" if phase == "SOURCE_ALIGNMENT" else "capture" if phase in ("LOAD", "CAPTURE") else None
    if (not isinstance(plan, ReferenceContinuationPlan) or not plan.feasible
            or plan.metadata.get("phase") != expected or plan.metadata.get("dt_s") != dt
            or isinstance(index, bool) or not isinstance(index, int) or not 1 <= index < len(plan.qpos)
            or dict(plan.metadata.get("contact_anchors", {})) != dict(state.anchors)):
        raise ValueError("Require an immutable contact/phase/native-clock-bound continuation")
    if index != 1:
        if state.continuation_plan is not plan or state.continuation_index + 1 != index:
            raise ValueError("Continuation must follow the exact accepted plan and cursor")
        return
    if not np.array_equal(state.q_ref, plan.qpos[0]) or not np.array_equal(state.qd_ref, plan.qd_ref[0]):
        raise ValueError("Continuation cannot reset incoming motor history")
    if (not np.array_equal(plan.qpos[-1], plan.qpos[-2]) or any(plan.qd_ref[-1])
            or any(len(getattr(plan, name)) != len(plan.qpos) for name in
                   ("qd_ref", "task_frames", "residual_envelopes", "residuals"))):
        raise ValueError("Continuation requires its complete curve and budgeted stopped endpoint")
    targets = plan.metadata["original_targets"]
    derived = {l: [] for l in targets}
    previous, rate = state.q_ref, state.qd_ref
    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    for knot, pose in enumerate(plan.qpos):
        if knot:
            if plan.metadata.get("representation") == "world_task_curve":
                validate_reference_pose(model, pose)
                checked = np.zeros(model.nv)
                checked[vi] = (np.asarray(pose)[qi] - np.asarray(previous)[qi]) / dt
            else:
                _, _, checked = validate_motor_knot(model, pose, previous, rate, dt)
            if not np.allclose(checked, plan.qd_ref[knot], rtol=0, atol=1e-10):
                raise ValueError("Continuation motor rates differ from its curve")
            previous, rate = pose, plan.qd_ref[knot]
        raw = np.asarray(pose).copy()
        raw[:7] = plan.metadata["raw_root_qpos"]
        frames = reference_frames(model, raw, targets)
        for limb, target in targets.items():
            frame = frames[limb]
            task = plan.task_frames[knot][limb]
            if (np.linalg.norm(np.asarray(frame.position) - task.position) > 1e-10
                    or np.linalg.norm(_rotation_error(np.asarray(frame.rotation), np.asarray(task.rotation), limb.is_hand)) > 1e-10):
                raise ValueError("Continuation task differs from authored FK")
            offset = np.asarray(target.rotation).T @ (np.asarray(frame.position) - target.position)
            derived[limb].append((np.linalg.norm(offset), np.linalg.norm(_rotation_error(
                np.asarray(frame.rotation), np.asarray(target.rotation), limb.is_hand)), abs(offset[2]), np.linalg.norm(offset[:2])))
    limits = (plan.metadata["final_position_limit_m"], plan.metadata["final_rotation_limit_rad"])
    if limits[0] > .00025 or limits[1] > .001:
        raise ValueError("Continuation cannot enlarge the terminal contact budget")
    for limb, values in derived.items():
        if np.any(np.asarray(values) > np.maximum(values[0], (*limits, limits[0], limits[0])) + 1e-12):
            raise ValueError("Continuation leaves its original entry envelope")
        nominal, total, reserve = _continuation_bounds(values, (*limits, limits[0], limits[0]), expected)
        for knot, row in enumerate(total):
            envelope = plan.residual_envelopes[knot][limb]
            supplied = [envelope[k] for k in ("position_limit_m", "rotation_limit_rad", "normal_limit_m", "tangential_limit_m")]
            if envelope["anchor"] != targets[limb] or not np.allclose(supplied, row, rtol=0, atol=1e-12):
                raise ValueError("Continuation anchor envelope was changed")
            if expected == "alignment" and (not np.array_equal(envelope["nominal_bounds"], nominal[knot])
                    or envelope["position_tracking_reserve_m"] != min(reserve[0], reserve[2], reserve[3])
                    or envelope["rotation_tracking_reserve_rad"] != reserve[1]):
                raise ValueError("Continuation tracking reserve was changed")


def sample_contact_reference(model, measured_qpos, state, moving, desired, nominal, *, dt, spec,
                             phase, time_s, allowed_pairs, plan=None, index=None, landing=False,
                             stop=False, locked=False, workspace=None, source_departure=None,
                              geometry_details=False, root_guide=None, dynamics_data=None,
                              dynamics_manager=None, moving_weight=1., moving_normal_force_N=None):
    """One proposed reference interval. Native completion/adoption belongs to the owner."""
    from .whole_body_control import current_dynamics, sample_dynamics_reference
    if current_dynamics() is not None:
        if dynamics_data is None or dynamics_manager is None or not np.array_equal(measured_qpos, dynamics_data.qpos):
            raise ValueError("Dynamics control requires the exact measured data and bound contact owner")
        return sample_dynamics_reference(model, dynamics_data, dynamics_manager, state, moving, desired, nominal,
            dt=dt, spec=spec, phase=phase, time_s=time_s, allowed_pairs=allowed_pairs, plan=plan, index=index,
            stop=stop, locked=locked, source_departure=source_departure, geometry_details=geometry_details,
            root_guide=root_guide, moving_weight=moving_weight, moving_normal_force_N=moving_normal_force_N)
    from .foot_planning import FootReferenceSample, assess_source_departure_geometry
    from .geometry_preflight import assess_interval_clearance, inspect_pose_geometry

    metadata = dict(tracking_mode="contact", native_execution=False, continuous_certified=False,
        continuous_physical_certified=False, root_adopted=False, measured_joints_adopted=False,
        proposal_accepted=False, reference_backend="raw_root_constrained_motor_projection",
        generation_root_input_time_s=time_s, reference_time_s=time_s, reference_target_time_s=time_s + dt,
        anchor_capture_time_s=state.anchor_time_s, last_accepted_index=state.accepted_index)
    stage = "input"
    try:
        spec.validate(dt)
        if (not isinstance(state, ContactReferenceState) or spec.tracking_mode != "contact"
                or not math.isclose(state.time_s, time_s, rel_tol=0, abs_tol=1e-9)
                or not math.isclose(dt, float(model.opt.timestep), rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Require exact persistent contact-reference history and native clock")
        measured = np.asarray(measured_qpos, dtype=float)
        validate_reference_pose(model, measured)
        root = measured[:7]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, root[3:7])
        guide = root_guide if root_guide is not None else state.root_guide if state.phase == phase else None
        if guide is not None and (not isinstance(guide, RootReferenceGuide)
                or guide.dt != dt or state.phase == phase and state.root_guide is not guide):
            raise ValueError("Body intent must keep the immutable phase guide and native clock")
        root_origin = state.anchor_root_qpos if guide is None else guide.at(time_s)
        origin = np.empty(9)
        mujoco.mju_quat2Mat(origin, np.asarray(root_origin[3:7]))
        if (np.linalg.norm(root[:3] - root_origin[:3]) > spec.root_translation_limit_m
                or np.linalg.norm(_rotation_error(origin.reshape(3, 3), rotation.reshape(3, 3), False)) > spec.root_rotation_limit_rad):
            raise ValueError("Raw root exceeds the declared body-guide correction limits")
        metadata.update(root_guide_bound=guide is not None, root_is_actuated=False)
        targets = {**state.anchors, moving: desired}
        tasks, remaining = [], None
        if plan is not None:
            stage = "continuation_binding"
            if (plan.metadata.get("final_position_limit_m") != spec.landing_position_limit_m
                    or plan.metadata.get("final_rotation_limit_rad") != spec.landing_rotation_limit_rad
                    or plan.metadata.get("geometry", {}).get("clearance_m") != spec.clearance_margin_m):
                raise ValueError("Continuation differs from the configured terminal or geometry constraints")
            _bind_continuation(model, state, plan, index, phase, dt)
            if not np.array_equal(nominal, plan.qpos[index]):
                raise ValueError("Nominal knot differs from its bound continuation")
            expected = {**state.anchors, **({moving: desired} if plan.metadata["phase"] == "capture" else {})}
            if dict(plan.metadata["original_targets"]) != expected:
                raise ValueError("Continuation changed fixed anchors or the canonical acquisition target")
            remaining = (len(plan.qpos) - index) * dt
            stop = stop or index == len(plan.qpos) - 1
            for limb, target in plan.task_frames[index].items():
                envelope = plan.residual_envelopes[index][limb]
                pos = min(spec.landing_position_limit_m, envelope.get("position_tracking_reserve_m", spec.landing_position_limit_m))
                angle = min(spec.landing_rotation_limit_rad, envelope.get("rotation_tracking_reserve_rad", spec.landing_rotation_limit_rad))
                tasks.append(ReferenceTask(limb, target, pos, angle))
                tasks.append(ReferenceTask(limb, envelope["anchor"], envelope["position_limit_m"],
                    envelope["rotation_limit_rad"], normal_limit_m=envelope["normal_limit_m"],
                    tangential_limit_m=envelope["tangential_limit_m"],
                    normal_min_m=np.nextafter(-.001, 0.) if phase in ("LOAD", "CAPTURE") and limb == moving and limb.is_foot else None))
        else:
            for limb, target in targets.items():
                tight = limb != moving or landing or phase in ("SOURCE_STABILIZE", "UNLOAD", "LOAD_TRANSFER", "SETTLE", "FINAL_HOLD")
                tasks.append(ReferenceTask(limb, target,
                    spec.landing_position_limit_m if tight else spec.tracking_position_limit_m,
                    spec.landing_rotation_limit_rad if tight else spec.tracking_rotation_limit_rad))
        stage = "task_motor_intersection"
        preferred = _root_compensated_preference(model, measured, state, nominal, tasks, phase, plan, index, guide)
        projected = project_reference(model, measured, state.q_ref, state.qd_ref, preferred, tasks, dt=dt,
            stop=stop or locked or state.locked, remaining_s=remaining, workspace=workspace)
        metadata.update(projection=dict(projected.metadata), task_residuals=tuple(asdict(r) for r in projected.residuals),
            original_targets=targets, controller_targets=plan.task_frames[index] if plan is not None else targets,
            generation_root_qpos=tuple(root), raw_root_qpos=tuple(root), governor_lag_m=0., governor_lag_rad=0.)
        if not projected.feasible:
            raise ValueError(projected.reason)
        qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        raw_reference = measured.copy()
        raw_reference[qi] = np.asarray(projected.q_ref)[qi]
        stage = "geometry"
        departure = state.source_departure
        if source_departure is not None:
            from .foot_planning import initialize_source_departure
            if source_departure.limb != moving:
                raise ValueError("Source departure belongs to another limb")
            if departure is None:
                if source_departure.samples_checked != 0:
                    raise ValueError("Source departure cannot import another accepted history")
            elif departure is not source_departure:
                rebound = (departure.reference_index == 0 and departure.pending_samples > 0
                    and replace(source_departure, plan=departure.plan) == departure
                    and math.isclose(time_s, source_departure.bridge_start_time_s, rel_tol=0, abs_tol=1e-9))
                if not rebound:
                    raise ValueError("Source departure cannot reset its accepted cursor or cumulative gap budget")
                initialize_source_departure(model, measured, state.q_ref, moving, source_departure.plan,
                    bridge_start_time_s=source_departure.bridge_start_time_s,
                    release_time_s=source_departure.release_time_s, reference_index=0, time_s=time_s)
            pending = time_s + dt <= source_departure.bridge_start_time_s + 1e-9
            if not pending:
                if not 0 <= source_departure.reference_index < len(source_departure.plan.bridge_frames):
                    raise ValueError("Source departure expired at its fixed bridge deadline")
                expected = source_departure.plan.bridge_frames[source_departure.reference_index]
                if (np.linalg.norm(np.asarray(expected.position) - desired.position) > 1e-10
                        or np.linalg.norm(_rotation_error(np.asarray(expected.rotation), np.asarray(desired.rotation), False)) > 1e-10):
                    raise ValueError("Released source task differs from the fixed bridge clock")
            raw_previous = measured.copy()
            raw_previous[qi] = np.asarray(state.q_ref)[qi]
            assessment = assess_source_departure_geometry(model, measured, raw_reference, nominal,
                dt=dt, spec=spec, source_departure=source_departure, time_s=time_s,
                allowed_pairs=allowed_pairs, previous_reference_qpos=raw_previous, geometry_details=geometry_details)
            metadata.update({k: v for k, v in assessment.items() if k not in ("feasible", "reason", "next_state")})
            if not assessment["feasible"]:
                raise ValueError(assessment["reason"])
            departure = assessment["next_state"]
        else:
            assessment = assess_reference_interval(model, measured, projected.q_ref, dt=dt, allowed_pairs=allowed_pairs,
                clearance_m=spec.clearance_margin_m, details=geometry_details)
            metadata.update({k: v for k, v in assessment.items() if k != "feasible"})
            if not assessment["feasible"]:
                raise ValueError("Conditional actual interval or raw-root reference geometry rejected")
        next_state = replace(state, q_ref=projected.q_ref, qd_ref=projected.qd_ref,
            qdd_ref=tuple((np.asarray(projected.qd_ref) - state.qd_ref) / dt), time_s=time_s + dt,
            generation_root_qpos=tuple(root), generation_root_input_time_s=time_s,
            accepted_index=state.accepted_index + 1, continuation_plan=plan, continuation_index=index or 0,
            source_departure=departure, locked=bool(locked or state.locked), nominal_q_ref=tuple(nominal), phase=phase,
            root_guide=guide, task_frames={l: next(t.frame for t in tasks if t.limb == l) for l in targets})
        metadata["proposal_accepted"] = True
        return FootReferenceSample(True, "REFERENCE_TRACKING_FEASIBLE", "Raw-root motor/contact intersection admitted",
            projected.q_ref, projected.qd_ref, reference_frames(model, raw_reference, (moving,))[moving], None, metadata, next_state)
    except (ValueError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as error:
        return FootReferenceSample(False, "REFERENCE_TRACKING_INFEASIBLE", str(error), (), (), None,
            dict(stage=stage, reason=str(error)), metadata, state)
