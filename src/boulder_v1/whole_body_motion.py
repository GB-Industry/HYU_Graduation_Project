"""Explicit whole-body reference goals; no live root command or force channel."""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import math
from numbers import Real
from types import MappingProxyType

import mujoco
import numpy as np

from .contact_geometry import Frame
from .schema import Limb
from .whole_body_reference import _validated_frame, solve_whole_body_reference


@dataclass(frozen=True)
class WholeBodyMotion:
    root_target: Frame
    waist_target: Mapping[str, float]
    prepare_s: float = 4.
    reference_mode: str = "legacy"
    coordination: str = "simultaneous"
    hand_normal_cone_rad: float = 0.
    reach_root_target: Frame | None = None
    reach_waist_target: Mapping[str, float] | None = None

    def __post_init__(self):
        if not isinstance(self.reference_mode, str) or self.reference_mode not in ("legacy", "timed"):
            raise ValueError("reference_mode must be legacy or timed")
        if self.coordination not in ("simultaneous", "climber"):
            raise ValueError("coordination must be simultaneous or climber")
        if type(self.hand_normal_cone_rad) not in (int, float) or not 0 <= self.hand_normal_cone_rad <= math.radians(15.):
            raise ValueError("Nominal held-hand normal cone must remain within 15 degrees")
        if self.reach_root_target is not None:
            _validated_frame(self.reach_root_target, "reach_root_target")
            if self.reference_mode != "timed":
                raise ValueError("Coordinated reach requires timed preparation")
        if self.reach_waist_target is not None:
            if (self.reach_root_target is None or not isinstance(self.reach_waist_target, Mapping)
                    or set(self.reach_waist_target) != {"waist_yaw", "waist_pitch", "waist_roll"}
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in self.reach_waist_target.values())):
                raise ValueError("reach_waist_target requires a reach root and three finite waist angles")
        if isinstance(self.waist_target, Mapping):
            object.__setattr__(self, "waist_target", MappingProxyType(dict(self.waist_target)))
        if self.reach_waist_target is not None:
            object.__setattr__(self, "reach_waist_target", MappingProxyType(dict(self.reach_waist_target)))


def reference_frames(model, qpos):
    """Capture exact world frames from an admitted reference on isolated scratch."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.eq_active[:] = False
    mujoco.mj_forward(model, data)
    root = model.body("climber_root").id
    root_frame = Frame(tuple(data.xpos[root]), tuple(map(tuple, data.xmat[root].reshape(3, 3))))
    frames = {}
    for limb in Limb:
        name = limb.value.lower()
        site = data.site(f"{name}_site")
        rotation = site.xmat if limb.is_hand else data.geom(f"{name}_geom").xmat
        frames[limb] = Frame(tuple(site.xpos), tuple(map(tuple, rotation.reshape(3, 3))))
    return root_frame, frames


def prepare_whole_body(model, scene, profile, reference, motion, *, hand_target=None,
                       limb=None, target=None):
    """Preflight source/end geometry and sample a four-contact preparation path.

    All root goals live exclusively in scratch references. Consumers apply only
    motor hinge targets through the existing rate shaper and torque controller.
    A converged trajectory is not a dynamic support or capture certificate.
    """
    if not isinstance(motion, WholeBodyMotion):
        raise ValueError("Whole-body motion requires a WholeBodyMotion")
    from .whole_body_control import geometric_planning_reference
    reference = geometric_planning_reference(model, scene, profile, reference)
    _validated_frame(motion.root_target, "whole-body root target")
    dt = float(model.opt.timestep)
    if (isinstance(motion.prepare_s, bool) or not isinstance(motion.prepare_s, (float, int))
            or not math.isfinite(motion.prepare_s) or motion.prepare_s <= 0
            or abs(motion.prepare_s / dt - round(motion.prepare_s / dt)) > 1e-8):
        raise ValueError("Whole-body preparation needs positive integral native intervals")
    root, frames = reference_frames(model, reference.qpos)
    waist = {n: reference.target_pose[n] for n in ("waist_yaw", "waist_pitch", "waist_roll")}
    # Imports are local because maintained primitives own interpolation/shaping.
    from .single_hand import reach_frame
    from dataclasses import replace
    from .static_state import initialize_static_reference
    seed = np.array(reference.qpos)
    wrist_goals = {}
    if motion.hand_normal_cone_rad:
        for hand in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
            joint = model.joint(("left" if hand == Limb.LEFT_HAND else "right") + "_wrist")
            source = float(seed[int(joint.qposadr[0])])
            wrist_goals[hand] = (source, float(np.clip(source, joint.range[0] + .05, joint.range[1] - .05)))
    path = []
    count = max(1, math.ceil(motion.prepare_s / .05))
    for index in range(count + 1):
        time = motion.prepare_s * index / count
        s = time / motion.prepare_s
        b = s ** 3 * (10. + s * (-15. + 6. * s))
        frame = reach_frame(root, motion.root_target, time, motion.prepare_s, 0.)
        if motion.coordination == "climber":
            # Move laterally over support before extending the legs. Both channels are C2
            # at their start/finish; the timed motor planner checks the result.
            def blend(value):
                value = min(1., max(0., value))
                return value ** 3 * (10. - 15. * value + 6. * value ** 2)
            gravity = np.asarray(model.opt.gravity)
            up = -gravity / np.linalg.norm(gravity)
            delta = np.asarray(motion.root_target.position) - root.position
            lateral = np.cross(up, np.asarray(scene.walls[0].normal))
            lateral /= np.linalg.norm(lateral)
            transfer = (delta @ lateral) * lateral
            # Hip approach to the wall follows the push, not the early lateral
            # transfer; otherwise planted hands can exhaust wrist ROM first.
            frame = Frame(tuple(np.asarray(root.position) + blend(s / .65) * transfer
                + blend((s - .15) / .85) * (delta - transfer)), frame.rotation)
        solution = solve_whole_body_reference(
            model, scene, profile, seed, reference.contact_intent, root_target=frame,
            waist_target={n: (1. - b) * waist[n] + b * motion.waist_target[n] for n in waist},
            support_frames=frames, hand_normal_cone_rad=motion.hand_normal_cone_rad,
            hand_wrist_targets={hand: (1. - b) * source + b * goal for hand, (source, goal) in wrist_goals.items()})
        if not solution.converged:
            failure = ValueError("Whole-body preparation reference failed: " + solution.reason)
            failure.metadata = dict(sample_index=index, sample_time_s=time,
                collisions=[dict(geoms=c.geoms, distance_m=c.signed_distance) for c in solution.collisions],
                residuals={r.limb.value: dict(position_m=r.position_error, rotation_rad=r.orientation_error) for r in solution.residuals},
                active_rom=[model.joint(j).name for j in model.actuator_trnid[:, 0] if model.jnt_limited[j]
                    and min(abs(solution.qpos[model.jnt_qposadr[j]] - bound) for bound in model.jnt_range[j]) < 1e-5])
            raise failure
        seed = np.array(solution.qpos)
        initialize_static_reference(model, mujoco.MjData(model),
                                    replace(scene, start_configuration=dict(reference.contact_intent)),
                                    profile, seed, reference.contact_intent)
        path.append(seed.copy())
    endpoint = None
    if hand_target is not None:
        if motion.reach_root_target is not None:
            from .contact_ik import solve_hand_reference
            _, clear = hand_release_frames(model, seed, limb)
            detached = solve_hand_reference(model, seed, limb, clear)
            if not detached.converged:
                raise ValueError("Hand release geometry unresolved: " + detached.reason)
            seed = np.asarray(detached.qpos)
            seed = coordinated_reach_path(model, scene, profile, seed, reference.contact_intent,
                motion, limb, target, hand_target, motion.prepare_s, .02, frames)[-1]
        endpoint = solve_whole_body_reference(
            model, scene, profile, seed, {**reference.contact_intent, limb: target},
            root_target=motion.reach_root_target or motion.root_target,
            waist_target=motion.waist_target if motion.reach_waist_target is None else motion.reach_waist_target,
            support_frames=frames, hand_targets={limb: hand_target},
            allowed_hand_holds={limb: (reference.contact_intent[limb], target)},
            hand_normal_cone_rad=motion.hand_normal_cone_rad,
            hand_wrist_targets={hand: float(seed[model.joint(("left" if hand == Limb.LEFT_HAND else "right") + "_wrist").qposadr[0]])
                for hand in wrist_goals if hand != limb})
        if not endpoint.converged:
            raise ValueError("Whole-body reach reference failed: " + endpoint.reason)
    return frames, tuple(path), endpoint


def hand_release_frames(model, seed, limb):
    """Open the palm with wrist articulation instead of preserving a fake weld."""
    source = reference_frames(model, seed)[1][limb]
    pose = np.asarray(seed).copy()
    joint = model.joint(("left" if limb == Limb.LEFT_HAND else "right") + "_wrist")
    q = int(joint.qposadr[0])
    pose[q] = min(float(joint.range[1]), pose[q] + .12)
    rotation = reference_frames(model, pose)[1][limb].rotation
    return source, Frame(tuple(np.asarray(source.position) + .01 * np.asarray(source.normal)), rotation)


def coordinated_hand_frame(start, goal, time, duration, clearance):
    """C2 clearance follows reach progress, not an earlier quadratic excursion."""
    from .single_hand import reach_frame, minimum_jerk
    frame = reach_frame(start, goal, time, duration, 0.)
    b, _ = minimum_jerk(time, duration)
    arch = 16. * b ** 2 * (1. - b) ** 2
    # An open reaching palm need not face the hold throughout transit. Flex it
    # away from wrist extension while clearing, then restore strict facing.
    angle = .5 * arch
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.asarray(frame.rotation) @ np.asarray(((1., 0., 0.), (0., c, -s), (0., s, c)))
    return Frame(tuple(np.asarray(frame.position) + clearance * arch * np.asarray(goal.normal)),
        tuple(map(tuple, rotation)))


def coordinated_reach_path(model, scene, profile, seed, intent, motion, limb, target, frame,
                           duration, clearance, support_frames):
    """Sample virtual body push and free-hand reach together; never step/adopt.

    The runtime separately compensates the moving arm against its measured root.
    Held contacts retain world anchors. Physical acquisition remains the owner's
    unchanged native gate, not convergence of this sampled geometry.
    """
    from .single_hand import reach_frame, minimum_jerk
    root, frames = reference_frames(model, seed)
    waist = {name: float(seed[model.joint(name).qposadr[0]])
             for name in ("waist_yaw", "waist_pitch", "waist_roll")}
    goal_waist = motion.reach_waist_target or motion.waist_target
    poses = [np.asarray(seed).copy()]
    held_wrist = {}
    if motion.hand_normal_cone_rad:
        for hand in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
            if hand != limb:
                joint = model.joint(("left" if hand == Limb.LEFT_HAND else "right") + "_wrist")
                source = float(seed[int(joint.qposadr[0])])
                held_wrist[hand] = (source, max(float(joint.range[0]) + .05, source - .10))
    count = max(1, math.ceil(duration / .05))
    for index in range(1, count + 1):
        time = duration * index / count
        b, _ = minimum_jerk(time, duration)
        solution = solve_whole_body_reference(model, scene, profile, poses[-1],
            {**intent, limb: target},
            root_target=reach_frame(root, motion.reach_root_target, time, duration, 0.),
            waist_target={name: (1. - b) * waist[name] + b * goal_waist[name] for name in waist},
            support_frames=support_frames,
            hand_targets={limb: coordinated_hand_frame(frames[limb], frame, time, duration, clearance)},
            allowed_hand_holds={limb: (intent[limb], target)},
            hand_normal_cone_rad=motion.hand_normal_cone_rad,
            hand_wrist_targets={hand: (1. - b) * source + b * goal for hand, (source, goal) in held_wrist.items()})
        if not solution.converged:
            failure = ValueError("Coordinated reach geometry unresolved: " + solution.reason)
            endpoint = solve_whole_body_reference(model, scene, profile, poses[-1], {**intent, limb: target},
                root_target=motion.reach_root_target, waist_target=goal_waist, support_frames=support_frames,
                hand_targets={limb: frame}, allowed_hand_holds={limb: (intent[limb], target)},
                hand_normal_cone_rad=motion.hand_normal_cone_rad,
                hand_wrist_targets={hand: goal for hand, (_, goal) in held_wrist.items()})
            failure.metadata = dict(sample_index=index, sample_time_s=time,
                endpoint_feasible=endpoint.converged,
                endpoint_residuals={r.limb.value: dict(position_m=r.position_error, rotation_rad=r.orientation_error) for r in endpoint.residuals},
                collisions=[dict(geoms=c.geoms, distance_m=c.signed_distance) for c in solution.collisions],
                residuals={r.limb.value: dict(position_m=r.position_error, rotation_rad=r.orientation_error) for r in solution.residuals},
                active_rom=[model.joint(j).name for j in model.actuator_trnid[:, 0] if model.jnt_limited[j]
                    and min(abs(solution.qpos[model.jnt_qposadr[j]] - bound) for bound in model.jnt_range[j]) < 1e-5])
            raise failure
        poses.append(np.asarray(solution.qpos))
    return tuple(poses)


def preparation_reference(model, path, time, duration):
    """Interpolate sampled hinge references; root entries are never actuated."""
    fraction = min(1., max(0., time / duration)) * (len(path) - 1)
    index = min(len(path) - 2, int(fraction))
    b = fraction - index
    tangent = np.zeros(model.nv)
    mujoco.mj_differentiatePos(model, tangent, 1., path[index], path[index + 1])
    result = path[index].copy()
    mujoco.mj_integratePos(model, result, tangent, b)
    return result


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class TimedPreparationPlan:
    """Value-only native-clock references, including t=0, NOT physical admission.

    root_frames are virtual free-root frames (empty for a hinge-only model).
    metadata includes limits, source_hash and scope. Failed plans expose no
    usable knots. Geometry, sole overlap, support and fatigue are caller checks.
    """

    feasible: bool
    classification: str
    reason: str
    qpos: tuple[tuple[float, ...], ...]
    qd_ref: tuple[tuple[float, ...], ...]
    root_frames: tuple[Frame, ...]
    failure: Mapping | None
    metadata: Mapping

    def __post_init__(self):
        for name in ("qpos", "qd_ref"):
            object.__setattr__(self, name, tuple(tuple(float(v) for v in row)
                                                for row in getattr(self, name)))
        object.__setattr__(self, "root_frames", tuple(
            Frame(tuple(float(v) for v in frame.position),
                  tuple(tuple(float(v) for v in row) for row in frame.rotation))
            for frame in self.root_frames))
        object.__setattr__(self, "failure", _freeze(self.failure))
        object.__setattr__(self, "metadata", _freeze(self.metadata))


def plan_timed_preparation(model, path, duration, dt, initial_qref=None, initial_qdref=None, *, history_join=False):
    """C2 local quintics in one mj_differentiatePos chart anchored at path[0].

    Uniform geometric nodes retain their poses, with central-difference interior
    tangents/accelerations and zero endpoint derivatives. Every native knot AND
    the final hold junction must pass the existing stopping-goal shaper exactly
    (1e-10 motor tolerance), fixed ROM, 0.5 rad/s and 2 rad/s^2 bounds. No duration
    stretching, reference reset, live data, FK or native integration occurs here.
    Interpolated contact closure is approximate: callers must inspect full poses
    and interval geometry/sole overlap, not infer a continuous certificate.
    """
    # foot_planning imports single_hand, which consumes this planner at runtime.
    from .foot_planning import foot_reference_goal
    from .runtime import validate_reference_pose
    from .single_hand import _REFERENCE_ACCELERATION, _REFERENCE_SPEED

    metadata = {"scope": "timed PREPARATION motor references and virtual root metadata only; "
                         "geometry/sole overlap/support require caller assessment; no physical certificate",
                "native_execution": False, "continuous_certified": False,
                "geometry_checked": False, "support_checked": False,
                "root_actuated": False, "root_adopted": False, "automatic_retiming": False,
                "interpolation": "C2 local quintic Hermite in first-pose position chart",
                "limits": {"speed_rad_s": _REFERENCE_SPEED,
                           "acceleration_rad_s2": _REFERENCE_ACCELERATION},
                "source_hash": None, "source_hash_scope": "float64 geometric nodes, duration and dt; not model provenance",
                "endpoint_stop_checked": False}
    stage, origin, index = "input", "input", None
    diagnostic = {}
    poses, rates, frames = [], [], []

    def validate(pose, label):
        nonlocal origin, diagnostic
        origin = label
        try:
            validate_reference_pose(model, pose)
        except ValueError:
            for joint in range(model.njnt):
                if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE and model.jnt_limited[joint]:
                    q = int(model.jnt_qposadr[joint])
                    lo, hi = model.jnt_range[joint]
                    if not lo <= pose[q] <= hi:
                        diagnostic = {"joint": model.joint(joint).name,
                                      "bounds_rad": (float(lo), float(hi)), "desired_rad": float(pose[q])}
                        break
            raise

    try:
        for value, label in ((duration, "duration"), (dt, "dt")):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} requires a finite positive number")
        ticks = duration / dt
        if (not math.isfinite(ticks) or abs(ticks - round(ticks)) > 1e-8
                or not 1 <= round(ticks) <= 20000):
            raise ValueError("Preparation requires 1 through 20000 integral native intervals")
        if not math.isclose(dt, float(model.opt.timestep), rel_tol=0, abs_tol=1e-12):
            raise ValueError("dt must equal the compiled native timestep")
        ticks = round(ticks)
        nodes = np.asarray(path, dtype=float).copy()
        if nodes.ndim != 2 or nodes.shape[0] < 2 or nodes.shape[1] != model.nq or not np.isfinite(nodes).all():
            raise ValueError("path requires at least two complete finite model.nq poses")
        joints = model.actuator_trnid[:, 0]
        if (np.any(joints < 0) or np.any(joints >= model.njnt)
                or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
                or np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE)):
            raise ValueError("Timed preparation commands scalar hinge motors only, never a root")
        roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if (len(roots) > 1 or any(int(kind) not in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE)
                                  for kind in model.jnt_type)):
            raise ValueError("Timed preparation requires scalar hinges and at most one free root")
        qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        names = [model.joint(int(j)).name for j in joints]
        metadata.update(duration_s=float(duration), dt_s=float(dt), native_intervals=ticks,
                        node_count=len(nodes), node_times_s=tuple(np.linspace(0., duration, len(nodes))),
                        motor_joints=tuple(names))
        digest = hashlib.sha256()
        digest.update(np.asarray(nodes, dtype="<f8").tobytes())
        digest.update(np.asarray((duration, dt), dtype="<f8").tobytes())
        metadata["source_hash"] = digest.hexdigest()
        stage = "nodes"
        for index, pose in enumerate(nodes):
            validate(pose, "source_node")
        stage, origin, index = "seed", "initial_qref", 0
        previous = nodes[0].copy() if initial_qref is None else np.asarray(initial_qref, dtype=float).copy()
        if previous.shape != (model.nq,) or not np.isfinite(previous).all():
            raise ValueError("initial_qref requires a complete finite model.nq pose")
        validate(previous, "initial_qref")
        if not history_join and not np.allclose(previous, nodes[0], rtol=0, atol=1e-10):
            diagnostic = {"qpos_index": int(np.argmax(np.abs(previous - nodes[0])))}
            raise ValueError("initial_qref must match the first path pose; no reset or value adoption")
        origin = "initial_qdref"
        velocity = np.zeros(model.nv) if initial_qdref is None else np.asarray(initial_qdref, dtype=float).copy()
        if velocity.shape != (model.nv,) or not np.isfinite(velocity).all():
            raise ValueError("initial_qdref requires complete finite model.nv rates")
        if not history_join and np.max(np.abs(velocity), initial=0.) > 1e-10:
            dof = int(np.argmax(np.abs(velocity)))
            diagnostic = {"joint": model.joint(int(model.dof_jntid[dof])).name,
                          "incoming_rate_rad_s": float(velocity[dof])}
            raise ValueError("initial_qdref must match the stopped first pose; no rate reset")
        if history_join:
            if ticks < 3 or np.max(np.abs(velocity[vi]), initial=0.) > _REFERENCE_SPEED:
                raise ValueError("History join requires bounded incoming rates and motion plus a budgeted terminal hold")
            nodes[0] = previous
            metadata.update(history_join=True, initial_history_exact=True,
                source_hash_scope="original geometric guide and timing; executable first node is accepted reference history",
                terminal_hold_intervals=1)
        chart = np.empty((len(nodes), model.nv))
        for i, pose in enumerate(nodes):
            mujoco.mj_differentiatePos(model, chart[i], 1., nodes[0], pose)
        curve_ticks = ticks - 1 if history_join else ticks
        h = curve_ticks * dt / (len(nodes) - 1)
        if history_join:
            metadata.update(node_times_s=tuple(np.linspace(0., curve_ticks * dt, len(nodes))),
                            curve_duration_s=curve_ticks * dt)
        node_v, node_a = np.zeros_like(chart), np.zeros_like(chart)
        node_v[1:-1] = (chart[2:] - chart[:-2]) / (2. * h)
        node_a[1:-1] = (chart[2:] - 2. * chart[1:-1] + chart[:-2]) / h ** 2
        if history_join:
            node_v[0] = velocity
        delta = chart[1:] - chart[:-1]
        v0, v1, a0, a1 = node_v[:-1] * h, node_v[1:] * h, node_a[:-1] * h ** 2, node_a[1:] * h ** 2
        c0, c1, c2 = chart[:-1], v0, .5 * a0
        c3 = 10. * delta - 6. * v0 - 4. * v1 - 1.5 * a0 + .5 * a1
        c4 = -15. * delta + 8. * v0 + 7. * v1 + 1.5 * a0 - a1
        c5 = 6. * delta - 3. * v0 - 3. * v1 - .5 * a0 + .5 * a1
        metadata.update(max_speed_rad_s=0., max_acceleration_rad_s2=0.,
                        endpoint_derivatives="zero chart velocity and acceleration; discrete hold junction checked")
        stage = "reference"
        for index in range(ticks + (1 if history_join else 2)):
            # The extra final hold is validated but is not a duration extension.
            if index == 0:
                pose = nodes[0].copy()
            elif index >= curve_ticks:
                pose = nodes[-1].copy()
            else:
                fraction = index / curve_ticks * (len(nodes) - 1)
                segment = min(len(nodes) - 2, int(fraction))
                s = fraction - segment
                tangent = (c0[segment] + s * (c1[segment] + s * (c2[segment] + s * (
                    c3[segment] + s * (c4[segment] + s * c5[segment])))))
                pose = nodes[0].copy()
                mujoco.mj_integratePos(model, pose, tangent, 1.)
                # Keep original node values, including quaternion representation.
                nearest = round(fraction)
                if abs(fraction - nearest) <= 1e-10:
                    pose = nodes[nearest].copy()
            validate(pose, "desired_pose")
            if index == 0 and history_join:
                poses.append(tuple(previous))
                rates.append(tuple(velocity))
                if len(roots):
                    q = int(model.jnt_qposadr[roots[0]])
                    rotation = np.empty(9)
                    mujoco.mju_quat2Mat(rotation, pose[q + 3:q + 7])
                    frames.append(Frame(tuple(pose[q:q + 3]), tuple(map(tuple, rotation.reshape(3, 3)))))
                continue
            rate = (pose[qi] - previous[qi]) / dt
            acceleration = (rate - velocity[vi]) / dt
            origin = "endpoint_stop" if index > ticks else "native_knot"
            for values, limit, label, unit in ((rate, _REFERENCE_SPEED, "speed", "rad_s"),
                                                (acceleration, _REFERENCE_ACCELERATION, "acceleration", "rad_s2")):
                peak = float(np.max(np.abs(values), initial=0.))
                metadata[f"max_{label}_{unit}"] = max(metadata[f"max_{label}_{unit}"], peak)
                tolerance = 1e-10 if label == "speed" else 1e-10 / dt
                if peak > limit + tolerance:
                    joint_index = int(np.argmax(np.abs(values)))
                    diagnostic = {"joint": names[joint_index], "rate_kind": label,
                                  "value": float(values[joint_index]), "limit": limit,
                                  "incoming_rate_rad_s": float(velocity[vi[joint_index]])}
                    raise ValueError(f"Timed preparation exceeds fixed {label} bound")
            # At t=0 verify the actual incoming hold, without resetting history.
            _, shaped, next_velocity = foot_reference_goal(model, pose, previous, velocity, dt)
            previous, velocity = shaped, next_velocity
            if index <= ticks:
                poses.append(tuple(pose))
                rates.append(tuple(velocity))
                if len(roots):
                    q = int(model.jnt_qposadr[roots[0]])
                    rotation = np.empty(9)
                    mujoco.mju_quat2Mat(rotation, pose[q + 3:q + 7])
                    frames.append(Frame(tuple(pose[q:q + 3]), tuple(map(tuple, rotation.reshape(3, 3)))))
        metadata["endpoint_stop_checked"] = True
        return TimedPreparationPlan(True, "PREPARATION_REFERENCE_FEASIBLE",
                                    "Native-clock preparation references admitted; geometry/support/physics unverified",
                                    tuple(poses), tuple(rates), tuple(frames), None, metadata)
    except (ValueError, TypeError, OverflowError) as error:
        failure = {"stage": stage, "origin": origin, "sample_index": index,
                   "reason": str(error), **diagnostic, **getattr(error, "metadata", {})}
        return TimedPreparationPlan(False, "PREPARATION_REFERENCE_INFEASIBLE", str(error), (), (), (),
                                    failure, metadata)
