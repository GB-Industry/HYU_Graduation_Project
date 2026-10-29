"""Compliance-aware whole-body torque QP. Only motor torque may leave this module.

The response model is mj_forward on owned copies at ONE measured state, never a
rollout. Native compliant contacts and point grasps determine force authority;
there are no freely assignable contact forces, welded feet or root actuators.
Linear predictions are rechecked by a fresh nonlinear solve before admission.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import math
from types import MappingProxyType

import mujoco
import numpy as np

from . import runtime
from .runtime import validate_reference_pose
from .schema import Limb


@dataclass(frozen=True)
class DynamicsSpec:
    body_response_s: float = .25
    task_response_s: float = .12
    momentum_response_s: float = .2
    stopping_horizon_s: float = .25
    motor_reserve_fraction: float = .02
    linearization_step_Nm: float = .05
    trust_fraction: float = .35
    refinements: int = 3
    qp_iterations: int = 80
    force_schedule_hard: bool = True
    support_bias_fraction: float = 0.
    support_stabilization: bool = False

    def __post_init__(self):
        for name in ("body_response_s", "task_response_s", "momentum_response_s", "stopping_horizon_s", "linearization_step_Nm"):
            v = getattr(self, name)
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (type(self.motor_reserve_fraction) not in (int, float)
                or not 0 <= self.motor_reserve_fraction < .5
                or type(self.trust_fraction) not in (int, float) or not 0 < self.trust_fraction <= 1):
            raise ValueError("Invalid dynamics reserve/trust region")
        if type(self.refinements) is not int or not 1 <= self.refinements <= 4:
            raise ValueError("Require 1..4 bounded native-response refinements")
        if type(self.qp_iterations) is not int or not 1 <= self.qp_iterations <= 200:
            raise ValueError("Require 1..200 bounded QP iterations")
        if (type(self.force_schedule_hard) is not bool or type(self.support_stabilization) is not bool
                or type(self.support_bias_fraction) not in (int, float) or not 0 <= self.support_bias_fraction <= 1):
            raise ValueError("Invalid force-tracking/support-transfer policy")


_dynamics = ContextVar("boulder_whole_body_control", default=None)


def current_dynamics():
    return _dynamics.get()


@contextmanager
def dynamics_scope(spec):
    if spec is not None and not isinstance(spec, DynamicsSpec):
        raise ValueError("dynamics must be DynamicsSpec or None")
    token = _dynamics.set(spec)
    try:
        yield
    finally:
        _dynamics.reset(token)


def dynamics_boundary(function):
    @wraps(function)
    def call(self, *args, **kwargs):
        if self.dynamics is not self._bound_dynamics:
            raise ValueError("A live climbing session cannot switch dynamics formulation")
        with dynamics_scope(self.dynamics):
            return function(self, *args, **kwargs)
    return call


@dataclass(frozen=True)
class DynamicsCommand:
    feasible: bool
    reason: str
    torques_Nm: tuple = ()
    qacc: tuple = ()
    metadata: object = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class DynamicsReference:
    """Persistent motor/body intent, NOT a geometrically admitted static pose.

    Physical endpoint contact, acquisition and readiness evidence is separate and
    remains owned by the native primitive/session. No measured hinges are adopted.
    """
    qpos: tuple
    target_pose: object
    contact_intent: object
    residuals: tuple = ()
    admitted: bool = field(default=False, init=False)

    def __post_init__(self):
        object.__setattr__(self, "qpos", tuple(self.qpos))
        object.__setattr__(self, "target_pose", MappingProxyType(dict(self.target_pose)))
        object.__setattr__(self, "contact_intent", MappingProxyType(dict(self.contact_intent)))


def dynamics_reference(model, q_ref, contacts, root_target):
    pose = np.array(q_ref)
    pose[:7] = root_target
    validate_reference_pose(model, pose)
    joints = model.actuator_trnid[:, 0]
    return DynamicsReference(tuple(pose), {model.joint(int(j)).name: float(pose[model.jnt_qposadr[j]]) for j in joints}, contacts)


def nominal_world_seed(model, q_ref, measured_root, frames):
    """Geometric planning seed only; never emitted or adopted as motor history."""
    from .contact_ik import solve_foot_reference, solve_hand_reference
    seed = np.array(q_ref)
    seed[:7] = measured_root
    for limb, frame in frames.items():
        solver = solve_foot_reference if limb.is_foot else solve_hand_reference
        solution = solver(model, seed, limb, frame, tolerance=1e-10)
        if not solution.converged:
            raise ValueError("Nominal world-task geometry unresolved: " + solution.reason)
        seed = np.asarray(solution.qpos).copy()
    return seed


def geometric_planning_reference(model, scene, profile, reference, **capacity_kwargs):
    """Separate canonical planning pose; NEVER replace accepted motor/body history."""
    if not isinstance(reference, DynamicsReference):
        return reference
    if current_dynamics() is None:
        raise ValueError("A dynamics guide cannot silently become a legacy static source")
    from dataclasses import replace
    from .contact_geometry import canonical_geometry
    from .static_state import initialize_static_reference
    frames = {l: getattr(canonical_geometry(scene.region(h)), "hand_frame" if l.is_hand else "foot_frame")
              for l, h in reference.contact_intent.items()}
    seed = nominal_world_seed(model, reference.qpos, reference.qpos[:7], frames)
    planned, _ = initialize_static_reference(model, mujoco.MjData(model),
        replace(scene, start_configuration=dict(reference.contact_intent)), profile, seed,
        reference.contact_intent, **capacity_kwargs)
    return planned


def support_transfer_guide(model, data, manager, moving, roots, dt, duration, fraction):
    """Phase-authored horizontal COM transfer, not a recaptured feedback target."""
    from .contact_motion import RootReferenceGuide
    from .support import fresh_data
    from .single_hand import minimum_jerk
    from .contact_motion import reference_frames
    from .geometry_preflight import contact_pairs, inspect_pose_geometry
    base = RootReferenceGuide(roots, dt, float(data.time))
    count = round(duration / dt)
    roots = [np.asarray(base.at(float(data.time) + i * dt)).copy() for i in range(count + 1)]
    opposite = Limb.RIGHT_FOOT if moving == Limb.LEFT_FOOT else Limb.LEFT_FOOT
    stance = manager.contact_snapshot().feet[opposite]
    points = [c.point for c in stance.contacts if c.admissible]
    if not points:
        raise ValueError("Body load transfer requires observed admissible stance points")
    measured = fresh_data(model, data)
    com = measured.subtree_com[model.body("climber_root").id]
    delta = np.mean(points, axis=0) - com
    gravity = model.opt.gravity / np.linalg.norm(model.opt.gravity)
    delta = fraction * (delta - gravity * (gravity @ delta))
    base_speed = np.max(np.linalg.norm(np.diff(np.asarray(roots)[:, :3], axis=0), axis=1), initial=0.) / dt
    allowance = duration * max(0., .08 - base_speed) / 1.875
    if np.linalg.norm(delta) > allowance:
        delta *= allowance / np.linalg.norm(delta)
    frames = reference_frames(model, data.qpos)
    pairs = contact_pairs(model, manager.contact_snapshot().configuration)
    for scale in (1., .75, .5, .25, 0.):
        candidate = [p.copy() for p in roots]
        for i, root in enumerate(candidate):
            blend, _ = minimum_jerk(i * dt, duration)
            root[:3] += blend * scale * delta
        seed, clear = np.array(data.qpos), True
        try:
            for i in np.linspace(0, count, 9, dtype=int):
                seed = nominal_world_seed(model, seed, candidate[i], frames)
                if not inspect_pose_geometry(model, seed, pairs).feasible:
                    clear = False
                    break
        except ValueError:
            clear = False
        if clear:
            return RootReferenceGuide(tuple(tuple(p) for p in candidate), dt, float(data.time))
    raise ValueError("Support-transfer body intent has no clear nominal geometric candidate")


def plan_dynamics_continuation(model, measured, state, *, dt, spec, phase, moving=None, target=None, clearance_m=.001):
    """Decoupled world-task settling and bounded motor-guide braking.

    World positions join the last accepted task, not FK of an unrelated posture
    guide. Capture is an actual-contact-triggered servo mode switch; no C1/C2
    world-task or future physical stopping claim is made. Motor history is exact.
    """
    from .contact_motion import reference_frames
    from .contact_reference import ReferenceContinuationPlan
    from .reference_control import next_motor_bounds, validate_motor_knot
    from .single_hand import reach_frame
    spec.validate(dt)
    duration = float(getattr(spec, phase + "_s"))
    ticks = round(duration / dt)
    metadata = dict(phase=phase, representation="world_task_torque_curve", dt_s=dt, duration_s=duration,
        start_time_s=state.time_s, native_intervals=ticks, initial_history_exact=True,
        contact_anchors=dict(state.anchors), geometry=dict(clearance_m=clearance_m),
        endpoint_status="BOUNDED_MOTOR_GUIDE_STOP", endpoint_stop_checked=False,
        native_execution=False, continuous_certified=False, physical_success=False,
        nominal_motor_guides_only=True, task_velocity_contract="Hybrid contact-triggered servo goal; no C1/C2 world-task claim")
    try:
        if phase not in ("alignment", "capture") or dt != float(model.opt.timestep):
            raise ValueError("Require original alignment/capture native clock")
        targets = dict(state.anchors)
        if phase == "capture":
            if moving not in targets or target is None:
                raise ValueError("Capture requires its original limb and canonical target")
            actual = reference_frames(model, measured, (moving,))[moving]
            if np.linalg.norm(np.asarray(actual.position) - target.position) > .001:
                raise ValueError("Actual capture entry exceeds the unchanged canonical 1 mm gate")
            targets[moving] = target
        initial = dict(state.task_frames or state.anchors)
        metadata["original_targets"] = targets
        poses, rates, tasks = [state.q_ref], [state.qd_ref], []
        qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        for i in range(ticks + 1):
            tasks.append(dict(initial) if i == 0 else dict(targets) if i >= ticks - 1 else
                {l: reach_frame(initial[l], targets[l], i * dt, duration - dt, 0.) for l in targets})
            if i == 0:
                continue
            lo, hi = next_motor_bounds(model, poses[-1], rates[-1], dt, remaining_s=(ticks - i + 1) * dt)
            q = np.array(poses[-1])
            v = np.asarray(rates[-1])[vi]
            braking = np.sign(v) * np.maximum(0., np.abs(v) - 2. * dt)
            q[qi] = np.clip(q[qi] + dt * braking, lo, hi)
            _, q, rate = validate_motor_knot(model, q, poses[-1], rates[-1], dt)
            poses.append(tuple(q))
            rates.append(tuple(rate))
        if any(rates[-1]):
            raise ValueError("Motor guide did not stop on the original phase deadline")
        metadata["endpoint_stop_checked"] = True
        return ReferenceContinuationPlan(True, "DYNAMICS_WORLD_TASK_PLAN", "World tasks and exact motor-guide brake supplied",
            tuple(poses), tuple(rates), tuple(tasks), tuple({} for _ in tasks), tuple({} for _ in tasks), (), None, metadata)
    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as error:
        return ReferenceContinuationPlan(False, "DYNAMICS_PLAN_UNRESOLVED", str(error), (), (), (), (), (), (),
            dict(stage="dynamics_continuation", reason=str(error)), metadata)


def bind_dynamics_continuation(model, state, plan, index, phase, dt):
    """Validate clock, anchors, guide history and fixed world-task endpoints."""
    from .reference_control import validate_motor_knot
    expected = "alignment" if phase == "SOURCE_ALIGNMENT" else "capture" if phase in ("CAPTURE", "LOAD") else None
    if (not plan.feasible or plan.metadata.get("representation") != "world_task_torque_curve"
            or plan.metadata["phase"] != expected or plan.metadata["dt_s"] != dt
            or dict(plan.metadata["contact_anchors"]) != dict(state.anchors)
            or type(index) is not int or not 1 <= index < len(plan.qpos)
            or not math.isclose(plan.metadata["duration_s"], (len(plan.qpos) - 1) * dt, rel_tol=0, abs_tol=1e-10)
            or not math.isclose(plan.metadata["start_time_s"] + (index - 1) * dt, state.time_s, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("World-task plan differs from accepted phase, anchors or immutable clock")
    from .single_hand import reach_frame
    from .contact_ik import _rotation_error
    targets = plan.metadata["original_targets"]
    expected_tasks = (dict(targets) if index >= len(plan.qpos) - 2 else {
        l: reach_frame(plan.task_frames[0][l], targets[l], index * dt, plan.metadata["duration_s"] - dt, 0.) for l in targets})
    if any(np.linalg.norm(np.asarray(plan.task_frames[index][l].position) - f.position) > 1e-10
           or np.linalg.norm(_rotation_error(np.asarray(plan.task_frames[index][l].rotation), np.asarray(f.rotation), l.is_hand)) > 1e-10
           for l, f in expected_tasks.items()):
        raise ValueError("World-task knot differs from the immutable original curve")
    if index > 1:
        if state.continuation_plan is not plan or state.continuation_index + 1 != index:
            raise ValueError("World-task continuation cannot reset its accepted cursor")
        return
    if plan.qpos[0] != state.q_ref or plan.qd_ref[0] != state.qd_ref or any(plan.qd_ref[-1]):
        raise ValueError("World-task continuation changed accepted motor history")
    if dict(plan.task_frames[0]) != dict(state.task_frames or state.anchors) or dict(plan.task_frames[-1]) != dict(plan.metadata["original_targets"]):
        raise ValueError("World-task continuation changed accepted task or endpoint")
    for i in range(1, len(plan.qpos)):
        _, q, rate = validate_motor_knot(model, plan.qpos[i], plan.qpos[i - 1], plan.qd_ref[i - 1], dt)
        if not np.allclose(q, plan.qpos[i], rtol=0, atol=1e-10) or not np.allclose(rate, plan.qd_ref[i], rtol=0, atol=1e-10):
            raise ValueError("World-task nominal guide violates original motor/ROM braking bounds")


class QPUnresolved(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def solve_qp(matrix, target, inequalities, bounds, *, max_iterations=80):
    """Strictly convex least squares, A x <= b, via primal-dual interior point.

    Numerical failure exposes no command. A bounded unresolved solve is not an
    infeasibility certificate. Regularization is supplied by the caller.
    """
    matrix, target, a, b = (np.asarray(v, dtype=float) for v in (matrix, target, inequalities, bounds))
    if (matrix.ndim != 2 or target.shape != (len(matrix),) or a.ndim != 2
            or a.shape[1] != matrix.shape[1] or b.shape != (len(a),)
            or not all(np.isfinite(v).all() for v in (matrix, target, a, b))):
        raise ValueError("Invalid finite QP arrays")
    constant = np.all(a == 0., axis=1)
    if np.any(b[constant] < 0.):
        raise ValueError("DYNAMICS_UNRESOLVED: constant inequality has no authority")
    a, b = a[~constant], b[~constant]
    # Whiten objective coordinates with QR; do not invert an ill-conditioned
    # normal matrix. The objective Hessian is identity in these coordinates.
    q, r = np.linalg.qr(matrix, mode="reduced")
    free = np.linalg.solve(r, q.T @ target)
    transform = np.linalg.solve(r, np.eye(len(r)))
    rows = a @ transform
    scale = np.maximum(np.linalg.norm(rows, axis=1), 1e-12)
    rows, rhs = rows / scale[:, None], (b - a @ free) / scale
    z = np.zeros(len(r))
    slack, dual = np.maximum(1., rhs), np.ones(len(rows))
    def step_length(value, delta):
        negative = delta < 0
        return min(1., float(np.min(-value[negative] / delta[negative]))) if np.any(negative) else 1.
    def polish(feasible):
        # Feasible primal active-set method in whitened (identity Hessian)
        # coordinates. Unlike the barrier path it tolerates contact-boundary
        # degeneracy; every step is clipped by the ORIGINAL inequalities.
        point, working = feasible.copy(), []
        for count in range(4 * len(point) + 10):
            if working:
                active = rows[working]
                _, singular, vh = np.linalg.svd(active, full_matrices=True)
                rank = int(np.count_nonzero(singular > 1e-10))
                null = vh[rank:].T
                direction = -null @ (null.T @ point)
            else:
                direction = -point
            if np.linalg.norm(direction) <= 1e-9 * (1. + np.linalg.norm(point)):
                multipliers = np.linalg.lstsq(rows[working].T, -point, rcond=1e-12)[0] if working else np.zeros(0)
                if np.min(multipliers, initial=0.) >= -1e-8:
                    answer = free + transform @ point
                    residual = float(np.max(a @ answer - b, initial=0.))
                    if residual <= 1e-8:
                        stationarity = point + (rows[working].T @ multipliers if working else 0.)
                        return answer, dict(iterations=count + 1, primal_residual=residual,
                            dual_stationarity=float(np.max(np.abs(stationarity), initial=0.)),
                            duality_gap=0., optimality_converged=True, relative_objective_gap_bound=0.,
                            method="feasible_primal_active_set")
                    return None
                working.pop(int(np.argmin(multipliers)))
                continue
            derivative = rows @ direction
            candidates = [i for i in range(len(rows)) if i not in working and derivative[i] > 1e-12]
            ratios = [(max(0., float(rhs[i] - rows[i] @ point)) / derivative[i], i) for i in candidates]
            step, hit = min(ratios, default=(1., None))
            step = min(1., step)
            point += step * direction
            if hit is not None and step < 1. - 1e-10:
                working.append(hit)
        return None
    for iteration in range(max_iterations):
        primal, stationarity = rows @ z + slack - rhs, z + rows.T @ dual
        mu = float(slack @ dual / max(1, len(rows)))
        x = free + transform @ z
        violation = float(np.max(a @ x - b, initial=0.))
        if (violation <= 1e-8 and np.max(np.abs(primal), initial=0.) <= 1e-9
                and np.max(np.abs(stationarity), initial=0.) <= 1e-8 and mu <= 1e-9):
            return x, dict(iterations=iteration, primal_residual=violation,
                dual_stationarity=float(np.max(np.abs(stationarity), initial=0.)), duality_gap=mu,
                optimality_converged=True, relative_objective_gap_bound=0.)
        if iteration + 1 == max_iterations or np.min(slack, initial=1.) < 1e-20 or np.max(dual, initial=0.) > 1e20:
            break
        hessian = np.eye(len(z)) + rows.T @ ((dual / slack)[:, None] * rows)
        def newton(central):
            dz = np.linalg.solve(hessian, -stationarity + rows.T @ ((central - dual * primal) / slack))
            ds = -primal - rows @ dz
            dl = (-central - dual * ds) / slack
            return dz, ds, dl
        dz, ds, dl = newton(slack * dual)
        alpha, beta = step_length(slack, ds), step_length(dual, dl)
        affine_mu = float((slack + alpha * ds) @ (dual + beta * dl) / max(1, len(rows)))
        sigma = min(1., max(0., (affine_mu / max(mu, 1e-30)) ** 3))
        dz, ds, dl = newton(slack * dual + ds * dl - sigma * mu)
        # A common step contracts both infeasible-start KKT residuals. Separate
        # primal/dual steps can repeatedly reintroduce stationarity error.
        step = .995 * min(step_length(slack, ds), step_length(dual, dl))
        z += step * dz
        slack += step * ds
        dual += step * dl
        if not all(np.isfinite(v).all() for v in (z, slack, dual)) or np.min(slack, initial=1.) <= 0:
            break
    x = free + transform @ z
    stationarity = z + rows.T @ dual
    violation = float(np.max(a @ x - b, initial=0.))
    if np.isfinite(x).all() and violation <= 1e-8 and np.isfinite(dual).all() and np.min(dual, initial=0.) >= 0.:
        polished = polish(z)
        if polished is not None:
            return polished
        # Deadline AND numerical boundary exits use the same feasible objective
        # certificate. No actuator/contact/state inequality is relaxed.
        certificate = .5 * float(stationarity @ stationarity) + float(dual @ (rhs - rows @ z))
        objective_value = .5 * float(np.linalg.norm(matrix @ x - target) ** 2)
        relative_gap = max(0., certificate) / max(objective_value, 1e-30)
        if np.isfinite(relative_gap) and relative_gap <= .01:
            return x, dict(iterations=iteration + 1, primal_residual=violation,
                dual_stationarity=float(np.max(np.abs(stationarity), initial=0.)), duality_gap=certificate / max(1, len(rows)),
                optimality_converged=False, relative_objective_gap_bound=relative_gap)
    raise QPUnresolved(f"DYNAMICS_UNRESOLVED: bounded QP exhausted (primal {violation:.6g}); not global infeasibility",
        dict(primal_residual=violation, duality_gap=mu, dual_stationarity=float(np.max(np.abs(stationarity), initial=0.)),
            minimum_slack=float(np.min(slack, initial=1.)), maximum_dual=float(np.max(dual, initial=0.)),
            iterations=iteration + 1, candidate_diagnostics_only=tuple(x),
            objective=float(np.linalg.norm(matrix @ x - target)),
            matrix=matrix.tolist(), target=target.tolist(), inequalities=a.tolist(), bounds=b.tolist()))


def solve_whole_body(model, data, manager, frames, root_target, q_ref, qd_ref, *,
                     previous_frames=None, supports=None, moving=None, moving_weight=1.,
                     moving_normal_force_N=None, moving_support_required=None, root_velocity_target=None,
                     root_acceleration_target=None, allowed_pairs=None, remaining_s=None, stance_settled=True, spec=None):
    """Pure command proposal. Preserves all live state, attachments, and fatigue.

    World tasks are acceleration objectives, NOT raw-root reference-FK gates.
    Physical contact/capture/readiness gates remain native-owner responsibilities.
    No predicted force is reported as an observed support or acquisition.
    """
    from .contact_geometry import canonical_geometry
    from .contact_ik import _rotation_error
    from .static_state import _integration_state, _unexpected_loaded_contacts
    from .support import FootSupportSensor

    spec = spec or current_dynamics() or DynamicsSpec()
    if not isinstance(spec, DynamicsSpec):
        raise ValueError("Require DynamicsSpec")
    if type(stance_settled) is not bool:
        raise ValueError("Require an explicit native-owner stance settling policy")
    metadata = dict(backend="native_response_whole_body_qp", integration_calls=0,
        prediction_scope="instantaneous copied-state native response; no future-contact/stability certificate",
        task_contract="world acceleration objectives; nominal motor guide is not a hard FK tube",
        root_actuated=False, total_torque=True, physical_success=False)
    try:
        manager.require_session(model, data, manager.scene)
        validate_reference_pose(model, data.qpos)
        validate_reference_pose(model, q_ref)
        if (not np.isfinite(data.qvel).all() or not np.isfinite(data.ctrl).all()
                or np.any(data.qfrc_applied) or np.any(data.xfrc_applied)
                or any(w.number for w in data.warning)):
            raise ValueError("Invalid measured state, warnings or external force")
        joints = model.actuator_trnid[:, 0]
        qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        if set(vi) != set(range(6, model.nv)) or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Require the floating-base direct-hinge humanoid")
        names = tuple(model.joint(int(j)).name for j in joints)
        # Reuse actuator-layout/gain validation on scratch, never live controls.
        scratch = mujoco.MjData(model)
        mujoco.mj_copyData(scratch, model, data)
        physical = np.asarray(runtime.compute_pose_control(model, scratch, dict(zip(names, np.asarray(q_ref)[qi])),
            kp=0., kd=0.).limits_Nm)
        ceiling = physical * (1. - spec.motor_reserve_fraction)
        dt = float(model.opt.timestep)
        if not math.isfinite(dt) or dt <= 0 or not 0 <= moving_weight <= 1:
            raise ValueError("Invalid interval or contact transition weight")
        if moving_normal_force_N is not None and (not math.isfinite(moving_normal_force_N) or moving_normal_force_N < 0):
            raise ValueError("Invalid phase-entry-bound moving normal-force schedule")
        if remaining_s is not None and (not math.isfinite(remaining_s) or remaining_s < dt - 1e-12):
            raise ValueError("Stopping authority requires the original positive remaining phase clock")
        stop_horizon = None if remaining_s is None else min(spec.stopping_horizon_s, remaining_s)
        continuous_braking = spec.support_stabilization and stance_settled and remaining_s is None
        if continuous_braking:
            stop_horizon = spec.stopping_horizon_s
        snapshot = manager.contact_snapshot()
        supports = dict(snapshot.configuration if supports is None else supports)
        allowed = ({frozenset(pair) for pair in allowed_pairs} if allowed_pairs is not None else
                   {frozenset((l.value.lower() + "_geom", "geom_" + h)) for l, h in snapshot.configuration.items()})
        attachments = dict(manager.active_attachments())
        if set(np.flatnonzero(data.eq_active)) != {a.eq_id for a in attachments.values()}:
            raise ValueError("Actual point-grasp activation differs from the bound manager")
        if set(frames) != set(Limb) or np.asarray(qd_ref).shape != (model.nv,):
            raise ValueError("Require all-limb world tasks and complete guide history")
        frozen = _integration_state(model, data).tobytes()
        baseline_torque = np.asarray(data.ctrl) * model.actuator_gear[:, 0]
        if np.any(np.abs(baseline_torque) > physical):
            raise ValueError("Input motor command exceeds physical capability")
        # Each probe starts from identical integration/warmstart state.
        solves = numerical_restarts = 0
        def response(torque):
            nonlocal solves, numerical_restarts
            mujoco.mj_copyData(scratch, model, data)
            scratch.ctrl[:] = torque / model.actuator_gear[:, 0]
            # Native Newton may stop on cost decrement before its absolute force
            # gradient is tiny. Refine the SAME scratch solve with original
            # numerics, never change the model or adopt this warmstart live.
            for restart in range(3):
                mujoco.mj_forward(model, scratch)
                solves += 1
                product = np.empty(model.nv)
                mujoco.mj_mulM(model, scratch, product, scratch.qacc)
                residual = product - scratch.qfrc_smooth - scratch.qfrc_constraint
                if np.max(np.abs(residual)) <= 1e-6:
                    break
                if restart == 2:
                    raise ValueError("DYNAMICS_UNRESOLVED: original-settings native numerical refinement exhausted")
                scratch.qacc_warmstart[:] = scratch.qacc
                numerical_restarts += 1
            if any(w.number for w in scratch.warning) or not np.isfinite(scratch.qacc).all():
                raise ValueError("Native response warning/nonfinite acceleration")
            feet = FootSupportSensor().measure(model, scratch, manager.scene, fresh=False)
            forces = []
            for limb in Limb:
                if limb.is_hand:
                    forces.extend(manager._reaction(limb, scratch))
                else:
                    own = [c for c in feet[limb].contacts if c.admissible
                           and c.surface_geom == "geom_" + supports.get(limb, "")]
                    forces.extend(np.sum([c.force_world for c in own], axis=0) if own else np.zeros(3))
            return np.r_[scratch.qacc.copy(), forces]

        y = response(baseline_torque)
        if (model.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST or model.ntendon
                or model.nflex or model.nplugin or model.opt.viscosity or model.opt.density
                or np.any(model.dof_dampingpoly) or model.opt.disableflags):
            raise ValueError("Discrete response requires the original implicitfast linear-damping motor model")
        mass = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, scratch, mass)
        # implicitfast integrates (M + dt*B)^-1 M*qacc, not forward qacc.
        # This is same-state algebra, never a speculative native step.
        discrete_map = np.linalg.solve(mass + dt * np.diag(model.dof_damping), mass)
        # Force cones alone do not prevent compliant stance-point slip. Retain
        # observed contact kinematics, including edge points that can gain load.
        slip_maps, patch_maps, observed_points, patch_points, persistent_patch_points = [], [], 0, 0, 0
        for limb, hold in supports.items():
            if limb.is_hand:
                continue
            contacts = [c for c in snapshot.feet[limb].contacts if c.surface_geom == "geom_" + hold]
            observed_points += len(contacts)
            shoe = model.geom(limb.value.lower() + "_geom")
            rotation = scratch.geom(shoe.id).xmat.reshape(3, 3)
            geometry = canonical_geometry(manager.scene.region(hold))
            surface = geometry.foot_surface_frame
            normal = np.asarray(surface.normal)
            points = [(np.asarray(c.point), np.asarray(c.normal), False) for c in contacts]
            persistent = limb != moving or moving_weight == 1.
            if contacts:
                if shoe.type[0] != mujoco.mjtGeom.mjGEOM_BOX or geometry.shape != "box":
                    raise ValueError("Stance-patch guards require the original box shoes/holds")
                # Clip the sole to the hold footprint. Plane-gap constraints on
                # overhanging toes/heels would invent a nonexistent support.
                surface_rotation = np.asarray(surface.rotation)
                polygon = [surface_rotation.T @ (scratch.geom(shoe.id).xpos
                    + rotation @ (shoe.size * (sx, sy, -1.)) - surface.position)
                    for sx, sy in ((-1., -1.), (1., -1.), (1., 1.), (-1., 1.))]
                for axis in (0, 1):
                    for side in (-1., 1.):
                        clipped = []
                        for previous, current in zip(polygon[-1:] + polygon[:-1], polygon):
                            before, after = side * previous[axis] <= geometry.size[axis], side * current[axis] <= geometry.size[axis]
                            if before != after:
                                fraction = (side * geometry.size[axis] - previous[axis]) / (current[axis] - previous[axis])
                                clipped.append(previous + fraction * (current - previous))
                            if after:
                                clipped.append(current)
                        polygon = clipped
                points.extend((np.asarray(surface.position) + surface_rotation @ point, normal, True) for point in polygon)
                patch_points += len(polygon)
                persistent_patch_points += len(polygon) if persistent else 0
            for point, normal, patch in points:
                jac, drift = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                for name, sign in ((limb.value.lower() + "_geom", 1.), ("geom_" + hold, -1.)):
                    body = int(model.geom(name).bodyid[0])
                    jp, jr, dp, dr = (np.zeros_like(jac) for _ in range(4))
                    mujoco.mj_jac(model, scratch, jp, jr, point, body)
                    mujoco.mj_jacDot(model, scratch, dp, dr, point, body)
                    jac += sign * jp
                    drift += sign * dp
                tangent = np.linalg.svd(np.eye(3) - np.outer(normal, normal))[0][:, :2].T
                slip_maps.append((tangent @ jac, tangent @ drift @ data.qvel, persistent))
                if patch and limb != moving:
                    patch_maps.append((normal @ jac, float(normal @ drift @ data.qvel),
                        float(normal @ (point - surface.position))))
        metadata["stance_patch_input_gap_range_m"] = (min(p[2] for p in patch_maps), max(p[2] for p in patch_maps)) if patch_maps else None
        metadata["stance_patch_hold_enabled"] = stance_settled
        # Kinematics are torque independent at this input. No live qacc is used.
        acceleration_rows, demands, weights = [], [], []
        error = np.zeros(model.nv)
        desired_pose = np.array(data.qpos)
        desired_pose[:7] = root_target
        validate_reference_pose(model, desired_pose)
        mujoco.mj_differentiatePos(model, error, 1., data.qpos, desired_pose)
        root_velocity = np.zeros(6) if root_velocity_target is None else np.asarray(root_velocity_target)
        root_acceleration = np.zeros(6) if root_acceleration_target is None else np.asarray(root_acceleration_target)
        if root_velocity.shape != (6,) or root_acceleration.shape != (6,) or not np.isfinite(np.r_[root_velocity, root_acceleration]).all():
            raise ValueError("Require finite separate body-trajectory derivatives")
        root_demand = root_acceleration + error[:6] / spec.body_response_s ** 2 + 2. * (root_velocity - data.qvel[:6]) / spec.body_response_s
        acceleration_rows.append(np.eye(model.nv)[:6])
        demands.append(root_demand)
        weights.extend((10., 10., 10., 2., 2., 2.))
        velocity_rows, velocity_demands = [], []
        for limb, frame in frames.items():
            site = scratch.site(limb.value.lower() + "_site")
            jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            dp, dr = np.zeros_like(jp), np.zeros_like(jr)
            mujoco.mj_jacSite(model, scratch, jp, jr, site.id)
            mujoco.mj_jacDot(model, scratch, dp, dr, site.xpos, int(model.site_bodyid[site.id]))
            rotation = (site.xmat if limb.is_hand else scratch.geom(limb.value.lower() + "_geom").xmat).reshape(3, 3)
            angular = np.eye(3) - np.outer(rotation[:, 2], rotation[:, 2]) if limb.is_hand else np.eye(3)
            previous = (previous_frames or {}).get(limb, frame)
            task_velocity = np.r_[(np.asarray(frame.position) - previous.position) / dt,
                _rotation_error(np.asarray(previous.rotation), np.asarray(frame.rotation), limb.is_hand) / dt]
            task_error = np.r_[np.asarray(frame.position) - site.xpos,
                _rotation_error(rotation, np.asarray(frame.rotation), limb.is_hand)]
            jac = np.vstack((jp, angular @ jr))
            drift = np.r_[dp @ data.qvel, angular @ dr @ data.qvel]
            target = task_error / spec.task_response_s ** 2 + 2. * (task_velocity - jac @ data.qvel) / spec.task_response_s - drift
            acceleration_rows.append(jac)
            demands.append(target)
            if continuous_braking:
                velocity_rows.append(jac[:, vi])
                velocity_demands.append(task_velocity - jac[:, :6] @ root_velocity)
            stance = limb.is_foot and limb in supports and (limb != moving or moving_weight == 1.)
            angular_weight = 6. if spec.support_stabilization and stance else .6
            weights.extend((5., 5., 5., angular_weight, angular_weight, angular_weight))
        # Same-state world-task transport, NOT a motor-reference knot or measured
        # hinge-history adoption. Moving-body error braking needs this frame.
        velocity_intent = np.zeros(model.nv)
        if continuous_braking:
            velocity_intent[:6] = root_velocity
            velocity_intent[vi] = np.linalg.lstsq(np.vstack(velocity_rows), np.concatenate(velocity_demands), rcond=1e-9)[0]
        # Centroidal angular momentum, including its configuration derivative.
        body = model.body("climber_root").id
        momentum = np.empty((3, model.nv))
        mujoco.mj_angmomMat(model, scratch, momentum, body)
        shifted = mujoco.MjData(model)
        shifted.qpos[:] = data.qpos
        epsilon = 1e-6
        mujoco.mj_integratePos(model, shifted.qpos, data.qvel, epsilon)
        mujoco.mj_kinematics(model, shifted)
        mujoco.mj_comPos(model, shifted)
        derivative = np.empty_like(momentum)
        mujoco.mj_angmomMat(model, shifted, derivative, body)
        drift = ((derivative - momentum) / epsilon) @ data.qvel
        acceleration_rows.append(momentum)
        demands.append(-(momentum @ data.qvel) / spec.momentum_response_s - drift)
        weights.extend((.5, .5, .5))
        posture = np.eye(model.nv)[vi]
        acceleration_rows.append(posture)
        demands.append(4. * (np.asarray(q_ref)[qi] - data.qpos[qi]) + 4. * (np.asarray(qd_ref)[vi] - data.qvel[vi]))
        weights.extend([.05] * model.nu)
        task = np.vstack(acceleration_rows)
        demand = np.concatenate(demands)
        weights = np.asarray(weights)
        order = tuple(Limb)
        force_limits = []
        for limb in order:
            if limb.is_hand and limb in attachments:
                force_limits.append((limb, float(manager.grip_capacity(limb, attachments[limb].region))))
        last_reason = "No bounded nonlinear response admitted"
        x = np.clip(baseline_torque / physical, -ceiling / physical, ceiling / physical)
        trust_radius, feasibility_restorations = spec.trust_fraction, 0
        braking_reserve = np.full(model.nu, 1e-6)
        error_model_resets = 0
        for refinement in range(spec.refinements):
            y = response(x * physical)
            linearization_state = scratch.efc_state.copy()
            jacobian = np.empty((len(y), model.nu))
            for i in range(model.nu):
                delta = min(spec.linearization_step_Nm / physical[i], 1. - x[i])
                if delta < 1e-8:
                    delta = -min(spec.linearization_step_Nm / physical[i], 1. + x[i])
                probe = x.copy()
                probe[i] += delta
                jacobian[:, i] = (response(probe * physical) - y) / delta
            bias = y - jacobian @ x
            step_jacobian, step_bias = discrete_map @ jacobian[:model.nv], discrete_map @ bias[:model.nv]
            objective = weights[:, None] * (task @ jacobian[:model.nv])
            rhs = weights * (demand - task @ bias[:model.nv])
            objective = np.vstack((objective, .02 * np.eye(model.nu)))
            rhs = np.r_[rhs, .02 * x]
            if moving is not None and moving.is_hand and moving in attachments and moving_weight < 1.:
                start = model.nv + 3 * order.index(moving)
                weight = .02 * (1. - moving_weight)
                objective = np.vstack((objective, weight * jacobian[start:start + 3]))
                rhs = np.r_[rhs, -weight * bias[start:start + 3]]
            a, b = [], []
            def slab(row, offset, lo, hi):
                a.extend((row, -row))
                b.extend((hi - offset, offset - lo))
            for i in range(model.nu):
                slab(np.eye(model.nu)[i], 0., max(-ceiling[i] / physical[i], x[i] - trust_radius),
                     min(ceiling[i] / physical[i], x[i] + trust_radius))
            # One-interval velocity/ROM barriers, not certified future stopping.
            for motor, (q, v) in enumerate(zip(qi, vi)):
                slab(dt * step_jacobian[v], data.qvel[v] + dt * step_bias[v], -1., 1.)
                if stop_horizon is not None:
                    # Tighten the linearized bound; never widen nonlinear/native
                    # acceptance to hide response-map roundoff at a binding face.
                    slab(stop_horizon * step_jacobian[v], data.qvel[v] + stop_horizon * step_bias[v],
                        velocity_intent[v] - .10 + braking_reserve[motor], velocity_intent[v] + .10 - braking_reserve[motor])
                j = int(model.dof_jntid[v])
                if model.jnt_limited[j]:
                    slab(dt ** 2 * step_jacobian[v], data.qpos[q] + dt * data.qvel[v] + dt ** 2 * step_bias[v],
                         *model.jnt_range[j])
            if continuous_braking:
                # An inscribed L1 octahedron avoids a new iterative norm-cut
                # dependency for continuous body-trajectory error protection.
                center = root_velocity + stop_horizon * root_acceleration
                for begin, cap in ((0, .02), (3, .05)):
                    offset = data.qvel[begin:begin + 3] + stop_horizon * step_bias[begin:begin + 3] - center[begin:begin + 3]
                    for normal in ((1., 1., 1.), (1., 1., -1.), (1., -1., 1.), (1., -1., -1.)):
                        slab(stop_horizon * np.asarray(normal) @ step_jacobian[begin:begin + 3], np.asarray(normal) @ offset, -cap, cap)
            for limb in order:
                if limb.is_hand or limb not in supports:
                    continue
                start = model.nv + 3 * order.index(limb)
                rotation = np.asarray(canonical_geometry(manager.scene.region(supports[limb])).foot_surface_frame.rotation)
                f, offset = rotation.T @ jacobian[start:start + 3], rotation.T @ bias[start:start + 3]
                required = 5.000001 if limb != moving or moving_weight == 1. else 0.
                if limb == moving and moving_support_required is True:
                    required = 5.000001
                a.append(-f[2])
                b.append(offset[2] - required)
                mu = min(1.8, manager.scene.region(supports[limb]).friction)
                for sx, sy in ((1., 1.), (1., -1.), (-1., 1.), (-1., -1.)):
                    a.append(sx * f[0] + sy * f[1] - mu * f[2])
                    b.append(-sx * offset[0] - sy * offset[1] + mu * offset[2] - (1e-7 if required else 0.))
                if limb == moving and moving_normal_force_N is not None:
                    if spec.force_schedule_hard:
                        slab(f[2], offset[2], 0., max(5.00001, moving_normal_force_N))
                    objective = np.vstack((objective, .02 * f[2]))
                    rhs = np.r_[rhs, .02 * (moving_normal_force_N - offset[2])]
            # An inscribed octagon conservatively bounds the actual 2D speed
            # ball without a cutting-plane convergence dependency at each point.
            for slip_jac, slip_drift, persistent in slip_maps:
                for horizon in ((dt, spec.task_response_s) if persistent else (dt,)):
                    velocity_map = horizon * slip_jac @ step_jacobian
                    offset = slip_jac @ data.qvel + horizon * (slip_jac @ step_bias + slip_drift)
                    for direction in ((1., 0.), (math.sqrt(.5), math.sqrt(.5)), (0., 1.), (-math.sqrt(.5), math.sqrt(.5))):
                        cap = .01 * math.cos(math.pi / 8.)
                        slab(np.asarray(direction) @ velocity_map, np.asarray(direction) @ offset, -cap, cap)
            # Anticipate loss of the compressed stance patch, rather than only
            # reacting once the native manifold has collapsed to a pivot. The
            # native owner latches long-horizon holds after sustained readiness.
            for normal_jac, normal_drift, gap in patch_maps:
                for horizon in ((dt, spec.task_response_s) if stance_settled else (dt,)):
                    offset = gap + horizon * normal_jac @ data.qvel + horizon ** 2 * (normal_jac @ step_bias + .5 * normal_drift)
                    slab(horizon ** 2 * normal_jac @ step_jacobian, offset, -.001 + 1e-6, 1e-6)
            # Supporting planes are refined until exact hand balls/root norms pass.
            qp_failure = None
            for cuts in range(8):
                try:
                    candidate, qp = solve_qp(objective, rhs, a, b, max_iterations=spec.qp_iterations)
                except (QPUnresolved, np.linalg.LinAlgError) as error:
                    if trust_radius >= 1. or refinement + 1 == spec.refinements:
                        raise
                    # Restore the optimizer's domain, not a physical slew limit.
                    # The same torque/reserve and nonlinear physical checks hold.
                    qp_failure = error
                    trust_radius, feasibility_restorations = 1., feasibility_restorations + 1
                    break
                predicted = bias + jacobian @ candidate
                predicted_step_acceleration = step_bias + step_jacobian @ candidate
                violated = False
                for limb, capacity in force_limits:
                    start = model.nv + 3 * order.index(limb)
                    force = predicted[start:start + 3]
                    load = float(np.linalg.norm(force))
                    if load > capacity:
                        normal = force / max(load, 1e-30)
                        a.append(normal @ jacobian[start:start + 3])
                        b.append(capacity - min(1e-6, capacity * .5) - normal @ bias[start:start + 3])
                        violated = True
                speed_balls = [(0, .10, dt), (3, .50, dt)]
                if stop_horizon is not None and not continuous_braking:
                    speed_balls += [(0, .02, stop_horizon), (3, .05, stop_horizon)]
                for begin, cap, horizon in speed_balls:
                    velocity = data.qvel[begin:begin + 3] + horizon * predicted_step_acceleration[begin:begin + 3]
                    norm = float(np.linalg.norm(velocity))
                    if norm > cap:
                        normal = velocity / norm
                        a.append(horizon * normal @ step_jacobian[begin:begin + 3])
                        b.append(cap - 1e-7 - normal @ (data.qvel[begin:begin + 3] + horizon * step_bias[begin:begin + 3]))
                        violated = True
                if not violated:
                    break
            else:
                raise ValueError("DYNAMICS_UNRESOLVED: bounded cone cuts exhausted")
            if qp_failure is not None:
                continue
            evaluated = response(candidate * physical)
            active_set_changed = not np.array_equal(linearization_state, scratch.efc_state)
            step_acceleration = discrete_map @ evaluated[:model.nv]
            # Validate the actual nonlinear force response, never just affine forces.
            reasons = []
            if _unexpected_loaded_contacts(model, scratch, allowed):
                reasons.append("Copied-state unintended loaded contact")
            final_feet = FootSupportSensor().measure(model, scratch, manager.scene, fresh=False)
            if any(c.normal_force > 1e-6 and not c.admissible for foot in final_feet.values() for c in foot.contacts):
                reasons.append("Copied-state inadmissible loaded foot contact")
            for limb, cap in force_limits:
                start = model.nv + 3 * order.index(limb)
                if np.linalg.norm(evaluated[start:start + 3]) > cap:
                    reasons.append("Actual copied-state hand capacity")
            for limb in order:
                if limb.is_hand or limb not in supports:
                    continue
                start = model.nv + 3 * order.index(limb)
                geometry = canonical_geometry(manager.scene.region(supports[limb]))
                force = np.asarray(geometry.foot_surface_frame.rotation).T @ evaluated[start:start + 3]
                minimum = 5. if limb != moving or moving_weight == 1. else -1e-8
                if limb == moving and moving_support_required is True:
                    minimum = 5.
                if force[2] <= minimum or np.abs(force[:2]).sum() > min(1.8, manager.scene.region(supports[limb]).friction) * force[2] + 1e-7:
                    reasons.append("Actual copied-state unilateral/friction support")
                if spec.force_schedule_hard and limb == moving and moving_normal_force_N is not None and force[2] > max(5.00001, moving_normal_force_N) + 1e-7:
                    reasons.append("Actual copied-state contact-transition force schedule")
            next_velocity = data.qvel + dt * step_acceleration
            if (np.linalg.norm(next_velocity[:3]) > .10 or np.linalg.norm(next_velocity[3:6]) > .50
                    or np.max(np.abs(next_velocity[vi])) > 1.):
                reasons.append("Copied-state next-velocity heuristic exceeds physical safety")
            if stop_horizon is not None:
                braking_velocity = data.qvel + stop_horizon * step_acceleration
                if continuous_braking:
                    braking_velocity[:6] -= root_velocity + stop_horizon * root_acceleration
                    braking_velocity[vi] -= velocity_intent[vi]
                if (np.linalg.norm(braking_velocity[:3]) > .02 or np.linalg.norm(braking_velocity[3:6]) > .05
                        or np.max(np.abs(braking_velocity[vi])) > .10 + 1e-9):
                    reasons.append("Instantaneous braking authority fails the immutable remaining horizon")
            next_position = data.qpos[qi] + dt * next_velocity[vi]
            support_slip = max((float(np.linalg.norm(slip_jac @ data.qvel + horizon * (slip_jac @ step_acceleration + slip_drift)))
                for slip_jac, slip_drift, persistent in slip_maps
                for horizon in ((dt, spec.task_response_s) if persistent else (dt,))), default=0.)
            if support_slip > .01 + 1e-9:
                reasons.append("Copied-state stance-point tangential velocity exceeds no-slip barrier")
            patch_gaps = [gap + horizon * normal_jac @ data.qvel + horizon ** 2 * (normal_jac @ step_acceleration + .5 * normal_drift)
                for normal_jac, normal_drift, gap in patch_maps
                for horizon in ((dt, spec.task_response_s) if stance_settled else (dt,))]
            if any(gap < -.001 + 1e-6 - 1e-9 or gap > 1e-6 + 1e-9 for gap in patch_gaps):
                reasons.append("Copied-state stance patch leaves its original compliant-contact envelope")
            if any(model.jnt_limited[j] and not model.jnt_range[j, 0] <= p <= model.jnt_range[j, 1]
                   for j, p in zip(joints, next_position)):
                reasons.append("Copied-state next-ROM heuristic")
            mujoco.mj_fullM(model, scratch, mass)
            balance = mass @ scratch.qacc + scratch.qfrc_bias - scratch.qfrc_passive - scratch.qfrc_constraint - scratch.qfrc_actuator
            if np.max(np.abs(balance)) > 1e-6 or np.any(scratch.qfrc_actuator[:6]):
                reasons.append("Native dynamics balance/root actuation")
            metadata.update(native_forward_solves=solves, numerical_restarts=numerical_restarts,
                refinement=refinement + 1, qp=qp,
                qp_feasibility_restorations=feasibility_restorations, admitted_trust_radius=trust_radius,
                response_active_set_changed=active_set_changed, braking_error_model_resets=error_model_resets,
                candidate_torque_diagnostics_Nm=tuple(candidate * physical),
                acceleration_objective_before=float(np.linalg.norm(weights * (task @ y[:model.nv] - demand))),
                acceleration_objective_after=float(np.linalg.norm(weights * (task @ evaluated[:model.nv] - demand))),
                root_acceleration=tuple(evaluated[:6]), angular_momentum=tuple(momentum @ data.qvel),
                angular_momentum_rate=tuple(momentum @ evaluated[:model.nv] + drift),
                predicted_forces_world_N={l.value: tuple(evaluated[model.nv + 3 * order.index(l):model.nv + 3 * order.index(l) + 3]) for l in order},
                motor_utilization_max=float(np.max(np.abs(candidate))), dynamics_balance_residual=float(np.max(np.abs(balance))),
                nonlinear_response_error=float(np.max(np.abs(predicted - evaluated))),
                hard_force_and_actuator_limits=True, instantaneous_stop_horizon_s=stop_horizon,
                force_schedule_hard=spec.force_schedule_hard, root_velocity_target=tuple(root_velocity),
                root_acceleration_target=tuple(root_acceleration),
                support_contact_points=observed_points, support_patch_guard_points=patch_points,
                support_persistent_patch_guard_points=persistent_patch_points,
                transitioning_contact_prediction_horizon_s=dt if moving is not None and moving.is_foot and moving_weight < 1. else None,
                predicted_stance_patch_gap_range_m=(min(patch_gaps), max(patch_gaps)) if patch_gaps else None,
                support_slip_velocity_bound_m_s=support_slip,
                integration_acceleration=tuple(step_acceleration), predicted_next_velocity=tuple(next_velocity),
                integration_prediction="Original implicitfast linear-damping modified mass and semi-implicit position",
                support_stabilization=spec.support_stabilization, continuous_braking=continuous_braking,
                braking_hinge_numerical_reserve_rad_s=1e-6 if stop_horizon is not None else None,
                braking_hinge_tightening_rad_s=tuple(braking_reserve) if stop_horizon is not None else (),
                kinematic_velocity_intent=tuple(velocity_intent) if continuous_braking else (),
                braking_hinge_scope="World-task velocity error" if continuous_braking else "Absolute readiness velocity",
                braking_body_scope="Body-intent velocity error" if continuous_braking else "Absolute readiness velocity",
                support_slip_prediction_scope="Instantaneous contact-point acceleration over dt/task horizon; not future no-slip certification",
                future_stopping_certified=False)
            if not reasons:
                if _integration_state(model, data).tobytes() != frozen:
                    raise ValueError("Live integration state changed during command query")
                return DynamicsCommand(True, "Nonlinear instantaneous native response admitted", tuple(candidate * physical),
                                       tuple(evaluated[:model.nv]), metadata)
            if stop_horizon is not None:
                if active_set_changed:
                    # A discrepancy across native contact modes is not an error
                    # bound for the next mode's relinearized response map.
                    braking_reserve = np.full(model.nu, 1e-6)
                    error_model_resets += 1
                else:
                    braking_reserve = np.maximum(braking_reserve,
                        1e-6 + 2. * stop_horizon * np.abs(step_acceleration[vi] - predicted_step_acceleration[vi]))
            x, last_reason = candidate, "; ".join(reasons)
        raise ValueError("DYNAMICS_UNRESOLVED: " + last_reason)
    except (ValueError, TypeError, KeyError, FloatingPointError, np.linalg.LinAlgError) as error:
        if isinstance(error, QPUnresolved):
            metadata["qp_failure_diagnostics"] = error.diagnostics
        return DynamicsCommand(False, str(error), metadata=metadata)


def apply_dynamics_command(model, data, q_ref, proposal):
    """Validated TOTAL torque path; no second impedance term or force application."""
    if not isinstance(proposal, DynamicsCommand) or not proposal.feasible or len(proposal.torques_Nm) != model.nu:
        raise ValueError("No admitted complete dynamics command")
    joints = model.actuator_trnid[:, 0]
    names = tuple(model.joint(int(j)).name for j in joints)
    limits = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
    if not np.isfinite(proposal.torques_Nm).all() or np.any(np.abs(proposal.torques_Nm) > limits):
        raise ValueError("Dynamics command exceeds physical motor capability")
    return runtime.compute_pose_control(model, data, dict(zip(names, np.asarray(q_ref)[model.jnt_qposadr[joints]])),
        kp=0., kd=0., feedforward=dict(zip(names, proposal.torques_Nm)))


def sample_dynamics_reference(model, data, manager, state, moving, desired, nominal, *, dt, spec,
                              phase, time_s, allowed_pairs, plan=None, index=None, stop=False,
                              locked=False, source_departure=None, geometry_details=False,
                              root_guide=None, moving_weight=1., moving_normal_force_N=None):
    """Owner adapter: bounded posture history plus direct world-task torque control.

    The nominal motor guide never substitutes measured hinges. It is not required
    to geometrically compensate a free-root measurement before torque can act.
    Completed-interval adoption remains exclusively in the native owners.
    """
    from dataclasses import replace
    from .contact_motion import ContactReferenceState, _bind_continuation, reference_frames
    from .contact_ik import _rotation_error
    from .foot_planning import FootReferenceSample, assess_source_departure_geometry
    from .geometry_preflight import assess_interval_clearance
    from .reference_control import next_motor_bounds, validate_motor_knot

    metadata = dict(tracking_mode="contact", reference_backend="native_response_whole_body_qp",
        native_execution=False, continuous_certified=False, continuous_physical_certified=False,
        measured_joints_adopted=False, root_adopted=False, proposal_accepted=False,
        generation_root_input_time_s=time_s, reference_target_time_s=time_s + dt,
        anchor_capture_time_s=state.anchor_time_s, task_tubes_enforced_on_nominal_guide=False)
    try:
        spec.validate(dt)
        if (not isinstance(state, ContactReferenceState) or spec.tracking_mode != "contact"
                or current_dynamics() is None or not math.isclose(state.time_s, time_s, abs_tol=1e-9, rel_tol=0)
                or not math.isclose(float(data.time), time_s, abs_tol=1e-9, rel_tol=0)
                or dt != float(model.opt.timestep)):
            raise ValueError("Require bound dynamics scope and exact accepted native-clock history")
        if state.motor_torque_Nm and (len(state.motor_torque_Nm) != model.nu
                or not np.allclose(data.ctrl * model.actuator_gear[:, 0], state.motor_torque_Nm, rtol=0, atol=1e-10)):
            raise ValueError("Live command differs from accepted total-torque history")
        guide = root_guide if root_guide is not None else state.root_guide
        root_target = state.anchor_root_qpos if guide is None else guide.at(time_s + dt)
        body_velocity, body_acceleration = np.zeros(6), np.zeros(6)
        if guide is not None:
            poses = []
            for offset in (0., dt, 2. * dt):
                pose = np.array(state.q_ref)
                pose[:7] = guide.at(time_s + offset)
                poses.append(pose)
            v0, v1 = np.zeros(model.nv), np.zeros(model.nv)
            mujoco.mj_differentiatePos(model, v0, dt, poses[0], poses[1])
            mujoco.mj_differentiatePos(model, v1, dt, poses[1], poses[2])
            body_velocity, body_acceleration = v0[:6], (v1[:6] - v0[:6]) / dt
        rotation, origin = np.empty(9), np.empty(9)
        mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
        mujoco.mju_quat2Mat(origin, np.asarray(root_target[3:7]))
        if (np.linalg.norm(data.qpos[:3] - root_target[:3]) > spec.root_translation_limit_m
                or np.linalg.norm(_rotation_error(origin.reshape(3, 3), rotation.reshape(3, 3), False)) > spec.root_rotation_limit_rad):
            raise ValueError("Actual body exceeds unchanged declared body-intent correction bounds")
        frames = {**state.anchors, moving: desired}
        remaining = None
        if plan is not None:
            if plan.metadata.get("representation") == "world_task_torque_curve":
                expected_targets = dict(state.anchors)
                if plan.metadata["phase"] == "capture":
                    expected_targets[moving] = desired
                if dict(plan.metadata["original_targets"]) != expected_targets:
                    raise ValueError("Dynamics plan changed fixed anchors or canonical capture target")
                bind_dynamics_continuation(model, state, plan, index, phase, dt)
            else:
                _bind_continuation(model, state, plan, index, phase, dt)
            if not np.array_equal(nominal, plan.qpos[index]):
                raise ValueError("Nominal guide differs from immutable continuation")
            frames = dict(plan.task_frames[index])
            remaining = (len(plan.qpos) - index) * dt
            stop = stop or index == len(plan.qpos) - 1
        lower, upper = next_motor_bounds(model, state.q_ref, state.qd_ref, dt,
            stop=stop or locked or state.locked, remaining_s=remaining)
        qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        q = np.array(state.q_ref)
        q[qi] = np.clip(np.asarray(nominal)[qi], lower, upper)
        _, q, rate = validate_motor_knot(model, q, state.q_ref, state.qd_ref, dt)
        departure = state.source_departure
        if source_departure is not None:
            if departure is None:
                if source_departure.samples_checked:
                    raise ValueError("Departure cannot import another accepted history")
            elif departure is not source_departure and not (
                    departure.reference_index == 0 and departure.pending_samples > 0
                    and replace(source_departure, plan=departure.plan) == departure):
                raise ValueError("Departure cannot reset its accepted clock, cursor or geometry history")
            # Actual geometry is checked as actual geometry, not passed off as an
            # executable motor reference. This controller commands torque tasks.
            checked = assess_source_departure_geometry(model, data.qpos, data.qpos, nominal,
                dt=dt, spec=spec, source_departure=source_departure, time_s=time_s,
                allowed_pairs=allowed_pairs, previous_reference_qpos=None,
                geometry_details=geometry_details, actual_only=True)
            metadata.update({k: v for k, v in checked.items() if k not in ("feasible", "next_state")})
            if not checked["feasible"]:
                raise ValueError(checked["reason"])
            departure = checked["next_state"]
        else:
            geometry = assess_interval_clearance(model, data.qpos, dt, allowed_pairs,
                clearance_m=spec.clearance_margin_m, retain_contributions=geometry_details)
            metadata["geometry"] = geometry.to_dict() if geometry_details or not geometry.feasible else geometry.to_summary()
            if not geometry.feasible:
                raise ValueError("Conditional actual interval geometry: " + geometry.reason)
        snapshot = manager.contact_snapshot()
        supports = dict(snapshot.configuration)
        # A contacting moving foot is modelled but not required as support during
        # UNLOAD; after release no source force is credited or manufactured.
        if moving.is_foot and phase in ("UNLOAD", "LIFT"):
            own = [c for c in snapshot.feet[moving].contacts if c.surface_geom == "geom_" + state.contact_ids[moving]]
            if phase == "UNLOAD" and own:
                supports[moving] = state.contact_ids[moving]
            elif not own or not snapshot.feet[moving].supporting:
                supports.pop(moving, None)
        elif moving.is_foot and phase == "LOAD":
            permitted = {frozenset(pair) for pair in allowed_pairs}
            own = [c for c in snapshot.feet[moving].contacts if c.admissible
                   and frozenset((moving.value.lower() + "_geom", c.surface_geom)) in permitted]
            if own:
                supports[moving] = own[0].region_id
        previous = dict(plan.task_frames[0]) if plan is not None and index == 1 else state.task_frames
        control = solve_whole_body(model, data, manager, frames, root_target, q, rate,
            previous_frames=previous, supports=supports, moving=moving, moving_weight=moving_weight,
            moving_support_required=(phase == "UNLOAD" and moving_weight > .05
                if not current_dynamics().force_schedule_hard else None),
            root_velocity_target=body_velocity, root_acceleration_target=body_acceleration,
            moving_normal_force_N=moving_normal_force_N, allowed_pairs=allowed_pairs, remaining_s=remaining)
        metadata.update(dynamics=dict(control.metadata), total_motor_torque_Nm=control.torques_Nm,
            controller_targets=frames, original_targets={**state.anchors, moving: desired},
            generation_root_qpos=tuple(data.qpos[:7]), root_target=tuple(root_target))
        if not control.feasible:
            raise ValueError(control.reason)
        next_state = replace(state, q_ref=tuple(q), qd_ref=tuple(rate),
            qdd_ref=tuple((rate - state.qd_ref) / dt), time_s=time_s + dt,
            generation_root_qpos=tuple(data.qpos[:7]), generation_root_input_time_s=time_s,
            accepted_index=state.accepted_index + 1, continuation_plan=plan, continuation_index=index or 0,
            source_departure=departure, locked=bool(locked or state.locked), nominal_q_ref=tuple(nominal),
            phase=phase, root_guide=guide, task_frames=frames, motor_torque_Nm=control.torques_Nm,
            task_twists={l: tuple(np.r_[(np.asarray(f.position) - previous.get(l, f).position) / dt,
                _rotation_error(np.asarray(previous.get(l, f).rotation), np.asarray(f.rotation), l.is_hand) / dt])
                for l, f in frames.items()})
        metadata["proposal_accepted"] = True
        return FootReferenceSample(True, "DYNAMICS_COMMAND_FEASIBLE", control.reason, tuple(q), tuple(rate),
            reference_frames(model, q, (moving,))[moving], None, metadata, next_state)
    except (ValueError, TypeError, KeyError, FloatingPointError, np.linalg.LinAlgError) as error:
        return FootReferenceSample(False, "DYNAMICS_UNRESOLVED", str(error), (), (), None,
            dict(stage="whole_body_dynamics", reason=str(error)), metadata, state)
