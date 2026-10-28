"""NONPHYSICAL, scratch-only constrained motor reference knots.

Tasks constrain FK at the RAW measured root with all prospective reference
motors (including waist/ancestors) together. Returned nonmotor coordinates are
the incoming reference, not measured state. No root filtering or root rate
promise is made. The caller owns root allowed-drift, geometry, contact admission,
support, torque/dynamics certification and unchanged physical control clamps.
Motor stopping viability alone is NOT a contact-compatible stopping certificate.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from threading import Lock
from types import MappingProxyType
from typing import Mapping

import mujoco
import numpy as np

from .contact_geometry import Frame
from .mjcf_builder import END_EFFECTOR_SITES
from .runtime import compiled_numerical_issues, validate_reference_pose
from .schema import Limb, _finite_real


_SPEED = .5
_ACCELERATION = 2.


def _vector(value, size, label):
    try:
        if np.iscomplexobj(value):
            raise ValueError
        result = np.asarray(value, dtype=float).copy()
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} requires a finite one-dimensional vector of length {size}") from None
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} requires a finite one-dimensional vector of length {size}")
    return result


def _layout(model):
    if not isinstance(model, mujoco.MjModel):
        raise ValueError("Require a compiled model, never caller/live MjData")
    roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if (len(roots) != 1 or model.nu == 0 or model.nmocap or model.nplugin or model.nflex
            or model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP
            or np.any(~np.isin(model.jnt_type, (mujoco.mjtJoint.mjJNT_FREE,
                                               mujoco.mjtJoint.mjJNT_HINGE)))):
        raise ValueError("Require one free root, scalar hinges, rigid nonsleeping model")
    joints = model.actuator_trnid[:, 0]
    if (np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
            or np.any(joints < 0) or np.any(joints >= model.njnt)
            or len(np.unique(joints)) != model.nu
            or np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE)
            or not np.isfinite(model.jnt_range).all()
            or np.any(model.jnt_range[model.jnt_limited.astype(bool), 0]
                      >= model.jnt_range[model.jnt_limited.astype(bool), 1])):
        raise ValueError("Require distinct direct scalar hinge motors and finite compiled ROM")
    root = int(model.jnt_qposadr[roots[0]])
    return joints, model.jnt_qposadr[joints], model.jnt_dofadr[joints], slice(root, root + 7)


def _history(model, previous, previous_velocity, dt):
    dt = _finite_real(dt, "dt")
    if dt <= 0 or not math.isfinite(dt * dt) or dt * dt == 0:
        raise ValueError("dt must be positive with representable discrete acceleration distances")
    joints, qi, vi, root = _layout(model)
    previous = _vector(previous, model.nq, "previous")
    velocity = _vector(previous_velocity, model.nv, "previous_velocity")
    validate_reference_pose(model, previous)
    nonmotor = np.ones(model.nv, dtype=bool)
    nonmotor[vi] = False
    if np.any(velocity[nonmotor] != 0.):
        raise ValueError("Unactuated reference rates must be zero; measured root velocity is a separate input")
    if np.max(np.abs(velocity[vi]), initial=0.) > _SPEED + 1e-10:
        raise ValueError("Incoming motor reference rate exceeds fixed 0.5 rad/s")
    return previous, velocity, dt, joints, qi, vi, root


def _braking_speed(distance, dt):
    # EXACT discrete inverse from single_hand._shape_reference, not v^2/(2a).
    acceleration_step = _ACCELERATION * dt
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            ticks = np.maximum(1., np.ceil((np.sqrt(1. + 8. * distance / (acceleration_step * dt)) - 1.) / 2.))
            return (distance / dt + acceleration_step * ticks * (ticks - 1.) / 2.) / ticks
    except FloatingPointError:
        raise ValueError("Discrete braking calculation is not representable for this dt/distance") from None


def _remaining_intervals(remaining_s, dt):
    if remaining_s is None:
        return None
    remaining = _finite_real(remaining_s, "remaining_s")
    count = remaining / dt
    if not math.isfinite(count) or count < 1 or not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-7):
        raise ValueError("remaining_s must specify a positive integral number of dt intervals, including this knot")
    return round(count)


def next_motor_bounds(model, q_ref, qd_ref, dt, *, stop=False, remaining_s=None):
    """Return actuator-order position bounds for the NEXT knot, never a full pose.

    Intersect fixed speed/acceleration, compiled ROM and the legacy DISCRETE
    braking-ROM envelope. stop=True demands exactly unchanged motors and zero
    secant rate. remaining_s includes this next interval: N=1 demands zero now,
    N=2 allows at most a*dt now, etc. The caller must decrement its fixed deadline;
    this stateless helper neither starts nor restarts a clock.
    """
    previous, velocity, dt, joints, qi, vi, _ = _history(model, q_ref, qd_ref, dt)
    if not isinstance(stop, bool):
        raise ValueError("stop must be a bool")
    count = _remaining_intervals(remaining_s, dt)
    acceleration_step = _ACCELERATION * dt
    lower = np.maximum(-_SPEED, velocity[vi] - acceleration_step)
    upper = np.minimum(_SPEED, velocity[vi] + acceleration_step)
    limited = model.jnt_limited[joints].astype(bool)
    lower[limited] = np.maximum(lower[limited], -_braking_speed(
        np.maximum(0., previous[qi[limited]] - model.jnt_range[joints[limited], 0]), dt))
    upper[limited] = np.minimum(upper[limited], _braking_speed(
        np.maximum(0., model.jnt_range[joints[limited], 1] - previous[qi[limited]]), dt))
    if count is not None:
        terminal_rate = acceleration_step * (count - 1)
        lower = np.maximum(lower, -terminal_rate)
        upper = np.minimum(upper, terminal_rate)
    if stop:
        if np.any(np.abs(velocity[vi]) > acceleration_step):
            raise ValueError("Exact stop cannot respect incoming motor acceleration")
        lower[:] = upper[:] = 0.
    if np.any(lower > upper + 1e-10):
        raise ValueError("No next motor knot respects acceleration, discrete braking ROM and stopping deadline")
    lower = np.minimum(lower, upper)
    lo, hi = previous[qi] + dt * lower, previous[qi] + dt * upper
    lo[limited] = np.maximum(lo[limited], model.jnt_range[joints[limited], 0])
    hi[limited] = np.minimum(hi[limited], model.jnt_range[joints[limited], 1])
    # Inward rounding when a boundary's stopping goal or secant would round
    # outside exact ROM/deadline. The braking law itself is unchanged.
    for bound in (lo, hi):
        for _ in range(8):
            rate = (bound - previous[qi]) / dt
            ticks = np.maximum(1., np.ceil(np.abs(rate) / acceleration_step))
            distance = dt * (ticks * np.abs(rate) - acceleration_step * ticks * (ticks - 1.) / 2.)
            goal = previous[qi] + np.sign(rate) * distance
            bad = limited & ((goal < model.jnt_range[joints, 0]) | (goal > model.jnt_range[joints, 1]))
            if count is not None:
                bad |= np.abs(rate) > terminal_rate
            if not np.any(bad):
                break
            bound[bad] = np.nextafter(bound[bad], previous[qi[bad]])
    if np.any(lo > hi):
        raise ValueError("No representable next motor interval")
    return lo, hi


def validate_motor_knot(model, wanted, previous, previous_velocity, dt):
    """Legacy stopping-goal adapter and shaper, with validated reference history.

    Returns (stopping_goal, shaped_pose, actual_discrete_rate). Nonmotor wanted
    coordinates are ignored and remain previous; nonmotor secants are zero.
    No partial reference is returned on rejection. Motor math and acceptance
    tolerances are those of foot_reference_goal / _shape_reference.
    """
    previous, previous_velocity, dt, joints, qi, vi, _ = _history(
        model, previous, previous_velocity, dt)
    wanted_input = _vector(wanted, model.nq, "wanted")
    wanted = previous.copy()
    wanted[qi] = wanted_input[qi]
    validate_reference_pose(model, wanted)
    rate = (wanted[qi] - previous[qi]) / dt
    acceleration = _ACCELERATION * dt
    if (np.max(np.abs(rate), initial=0.) > _SPEED + 1e-10
            or np.max(np.abs(rate - previous_velocity[vi]), initial=0.) > acceleration + 1e-10):
        raise ValueError("Planned reference exceeds fixed 0.5 rad/s or 2 rad/s^2 bounds")
    ticks = np.maximum(1., np.ceil(np.abs(rate) / acceleration))
    distance = dt * (ticks * np.abs(rate) - acceleration * ticks * (ticks - 1.) / 2.)
    goal = wanted.copy()
    goal[qi] = previous[qi] + np.sign(rate) * distance
    validate_reference_pose(model, goal)

    error = goal[qi] - previous[qi]
    desired = np.sign(error) * np.minimum(_SPEED, _braking_speed(np.abs(error), dt))
    lower = np.maximum(-_SPEED, previous_velocity[vi] - acceleration)
    upper = np.minimum(_SPEED, previous_velocity[vi] + acceleration)
    limited = model.jnt_limited[joints].astype(bool)
    lower[limited] = np.maximum(lower[limited], -_braking_speed(
        np.maximum(0., previous[qi[limited]] - model.jnt_range[joints[limited], 0]), dt))
    upper[limited] = np.minimum(upper[limited], _braking_speed(
        np.maximum(0., model.jnt_range[joints[limited], 1] - previous[qi[limited]]), dt))
    if np.any(lower > upper + 1e-10):
        raise ValueError("Reference rate cannot respect compiled ROM and acceleration bounds")
    velocity = np.clip(desired, np.minimum(lower, upper), upper)
    shaped = goal.copy()
    shaped[qi] = previous[qi] + dt * velocity
    shaped[qi[limited]] = np.clip(shaped[qi[limited]], model.jnt_range[joints[limited], 0],
                                model.jnt_range[joints[limited], 1])
    validate_reference_pose(model, shaped)
    qd = np.zeros(model.nv)
    qd[vi] = (shaped[qi] - previous[qi]) / dt
    if (np.max(np.abs(qd[vi]), initial=0.) > _SPEED + 1e-10
            or np.max(np.abs(qd[vi] - previous_velocity[vi]), initial=0.) > acceleration + 1e-10):
        raise ValueError("Reference velocity/acceleration bounds failed")
    if not np.allclose(shaped[qi], wanted[qi], rtol=0, atol=1e-10):
        raise ValueError("Hard reference shaper would distort the planned common-clock path")
    return goal, shaped, qd


@dataclass(frozen=True)
class ReferenceTask:
    """END-site position tube and shoe SO(3) / hand +Z-normal angular tube.

    Hand twist is always free, even with normal_only=False (the default).
    Feet require full rotation, so normal_only=True is rejected for feet.
    Optional normal/tangent limits are ADDITIONAL position constraints in the
    target frame: |signed normal| <= normal_limit_m, signed normal >=
    normal_min_m, and tangent norm <= tangential_limit_m. No sole offset is added.
    """

    limb: Limb
    frame: Frame
    position_limit_m: float
    rotation_limit_rad: float
    normal_only: bool = False
    normal_limit_m: float | None = None
    tangential_limit_m: float | None = None
    normal_min_m: float | None = None

    def __post_init__(self):
        if not isinstance(self.limb, Limb) or not isinstance(self.normal_only, bool):
            raise ValueError("Require Limb and boolean normal_only")
        if self.limb.is_foot and self.normal_only:
            raise ValueError("Foot tasks require full rotation")
        try:
            if not isinstance(self.frame, Frame):
                raise ValueError
            p = _vector(self.frame.position, 3, "frame.position")
            if np.iscomplexobj(self.frame.rotation):
                raise ValueError
            r = np.asarray(self.frame.rotation, dtype=float)
            if (r.shape != (3, 3) or not np.isfinite(r).all()
                    or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-8)
                    or not math.isclose(float(np.linalg.det(r)), 1., rel_tol=0, abs_tol=1e-8)):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Task requires a finite world Frame with an SO(3) rotation") from None
        object.__setattr__(self, "frame", Frame(tuple(float(v) for v in p), tuple(map(tuple, r))))
        for name in ("position_limit_m", "rotation_limit_rad", "normal_limit_m", "tangential_limit_m", "normal_min_m"):
            value = getattr(self, name)
            if value is None and name not in ("position_limit_m", "rotation_limit_rad"):
                continue
            value = _finite_real(value, name)
            if name != "normal_min_m" and value < 0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        if self.rotation_limit_rad > math.pi:
            raise ValueError("rotation_limit_rad must not exceed pi")
        if self.normal_min_m is not None and self.normal_min_m > min(
                self.position_limit_m, self.normal_limit_m if self.normal_limit_m is not None else math.inf):
            raise ValueError("normal_min_m contradicts position/normal bounds")


@dataclass(frozen=True)
class ReferenceResidual:
    task_index: int
    limb: Limb
    position_m: float
    rotation_rad: float
    normal_m: float
    tangential_m: float
    feasible: bool


@dataclass(frozen=True)
class ProjectionResult:
    feasible: bool
    reason: str
    q_ref: tuple[float, ...]
    qd_ref: tuple[float, ...]
    residuals: tuple[ReferenceResidual, ...]
    metadata: Mapping


class ProjectionWorkspace:
    """Private, internally allocated FK/Jacobian storage, bound to one model.

    Sequential queries only. No live/supplied MjData, scratch accessors, episode
    state, pose cache or dynamics query. The compiled model is never modified.
    """

    __slots__ = ("__model", "__scratch", "__lock")

    def __init__(self, model):
        _layout(model)
        issues = compiled_numerical_issues(model)
        if issues:
            raise ValueError(f"Invalid compiled numerics: {', '.join(issues)}")
        self.__model = model
        self.__scratch = mujoco.MjData(model)
        self.__scratch.eq_active[:] = False
        self.__lock = Lock()

    @contextmanager
    def _lease(self, model):
        if model is not self.__model:
            raise ValueError("ProjectionWorkspace belongs to a different model object")
        if not self.__lock.acquire(blocking=False):
            raise ValueError("ProjectionWorkspace supports sequential use only")
        try:
            self.__scratch.eq_active[:] = False
            self.__scratch.qvel[:] = 0.
            yield self.__scratch
        finally:
            self.__lock.release()


def project_reference(model, measured_qpos, q_ref, qd_ref, nominal_qpos, tasks, *,
                      dt, stop=False, remaining_s=None, workspace=None, max_iterations=12):
    """Bounded local Euclidean nominal-motor projection onto HARD task tubes.

    The finite nominal motor guide need not be in ROM: it is only a preference.
    A clipped nominal that passes exact FK takes the fast path. Otherwise SQP
    linearizes vector errors using analytical MuJoCo Jacobians, projecting
    the nominal onto affine balls/halfspaces AND the reachable box using bounded
    Dykstra sweeps. Backtracking reduces actual nonlinear constraint violation;
    penalties never authorize a task violation. Every emitted knot passes the
    unchanged legacy adapter (including its 1e-10 reproduction tolerance), then
    exact nonlinear bounds. Emit the proposed knot, not the adapter's roundoff-
    shifted reproduction: exact zero knots/deadlines must remain exact. Rates
    are recomputed from the emitted coordinates, never copied from the adapter.

    max_iterations is 0..100; each iteration has at most 256 convex sweeps and
    10 nonlinear backtracks. Local success is not a global nearest-point proof;
    UNRESOLVED is not a global impossibility proof. Invalid inputs also return
    atomic failure: q_ref=qd_ref=(), never consumable partial references.
    """
    metadata = dict(scope="NONPHYSICAL raw-root FK knots only; caller owns root drift, geometry, contact and dynamics",
                    iterations=0, convex_sweeps=0, fk_evaluations=0, nominal_fast_path=False)
    residuals = ()

    def result(feasible, reason, pose=(), rate=()):
        return ProjectionResult(feasible, reason, tuple(float(v) for v in pose),
                                tuple(float(v) for v in rate), residuals,
                                MappingProxyType(dict(metadata)))

    try:
        previous, incoming, dt, _, qi, vi, root = _history(model, q_ref, qd_ref, dt)
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not 0 <= max_iterations <= 100:
            raise ValueError("max_iterations must be an integer in 0..100")
        measured = _vector(measured_qpos, model.nq, "measured_qpos")
        nominal = _vector(nominal_qpos, model.nq, "nominal_qpos")
        # Measured joints are neither reference history nor FK seed. Validate
        # only the measured root, using incoming reference joints everywhere else.
        raw = previous.copy()
        raw[root] = measured[root]
        validate_reference_pose(model, raw)
        tasks = tuple(tasks)
        if any(type(task) is not ReferenceTask for task in tasks):
            raise ValueError("tasks must contain ReferenceTask values")
        lower, upper = next_motor_bounds(model, previous, incoming, dt, stop=stop, remaining_s=remaining_s)
        metadata.update(remaining_intervals=_remaining_intervals(remaining_s, dt), stop=stop, task_count=len(tasks))
        if workspace is not None and type(workspace) is not ProjectionWorkspace:
            raise ValueError("workspace must be an internally owned ProjectionWorkspace, never MjData")
        issues = compiled_numerical_issues(model)
        if issues:
            raise ValueError(f"Invalid compiled numerics: {', '.join(issues)}")
        owner = ProjectionWorkspace(model) if workspace is None else workspace
        sites, geoms = {}, {}
        for task in tasks:
            limb = task.limb
            sites[limb] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, END_EFFECTOR_SITES[limb])
            if sites[limb] < 0:
                raise ValueError(f"Missing END site for {limb.value}")
            if limb.is_foot:
                geoms[limb] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{limb.value.lower()}_geom")
                if (geoms[limb] < 0 or model.geom_type[geoms[limb]] != mujoco.mjtGeom.mjGEOM_BOX
                        or model.geom_bodyid[geoms[limb]] != model.site_bodyid[sites[limb]]):
                    raise ValueError("Foot task requires a rigid END site and box shoe on the same body")

        with owner._lease(model) as scratch:
            def measure(x, jacobians=False):
                scratch.qpos[:] = raw
                scratch.qpos[qi] = x
                mujoco.mj_kinematics(model, scratch)
                mujoco.mj_comPos(model, scratch)
                metadata["fk_evaluations"] += 1
                evidence, values, rows = [], [], []

                def scalar(value, bound, gradient, constrain=True):
                    values.append(value - bound)
                    if jacobians and constrain:
                        # Strict inward target, never a relaxed success tolerance.
                        margin = min(1e-9, abs(bound) * 1e-4)
                        rows.append(("plane", gradient, value - bound + margin))

                def norm(vector, limit, jacobian, constrain=True):
                    length = float(np.linalg.norm(vector))
                    values.append(length - limit)
                    if jacobians and constrain:
                        rows.append(("ball", jacobian, (vector.copy(), max(0., limit - min(1e-9, limit * 1e-4)))))
                    return length

                for index, task in enumerate(tasks):
                    limb, site = task.limb, sites[task.limb]
                    rotation = (scratch.site_xmat[site] if limb.is_hand else scratch.geom_xmat[geoms[limb]]).reshape(3, 3)
                    target = np.asarray(task.frame.rotation)
                    delta = scratch.site_xpos[site] - task.frame.position
                    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                    if jacobians:
                        mujoco.mj_jacSite(model, scratch, jp, jr, site)
                    jp, jr = jp[:, vi], jr[:, vi]
                    position = norm(delta, task.position_limit_m, jp)
                    if limb.is_hand:
                        cross = np.cross(target[:, 2], rotation[:, 2])
                        sine = float(np.linalg.norm(cross))
                        cosine = float(np.clip(target[:, 2] @ rotation[:, 2], -1., 1.))
                        er = (cross * (math.atan2(sine, cosine) / sine) if sine > 1e-12 else
                              np.zeros(3) if cosine >= 0 else math.pi * target[:, 0])
                        if sine > 1e-8:
                            theta = math.atan2(sine, cosine)
                            normal_log = ((theta / sine) * (cosine * np.eye(3) - np.outer(rotation[:, 2], target[:, 2]))
                                          - ((theta * cosine - sine) / sine ** 3) * np.outer(cross, cross))
                        else:
                            normal_log = np.eye(3) - np.outer(rotation[:, 2], rotation[:, 2])
                        angular = normal_log @ jr
                    else:
                        quat, er = np.empty(4), np.empty(3)
                        mujoco.mju_mat2Quat(quat, (rotation @ target.T).ravel())
                        if quat[0] < 0:
                            quat *= -1
                        mujoco.mju_quat2Vel(er, quat, 1.)
                        theta = float(np.linalg.norm(er))
                        skew = np.array(((0., -er[2], er[1]), (er[2], 0., -er[0]), (-er[1], er[0], 0.)))
                        coefficient = ((1. - .5 * theta / math.tan(.5 * theta)) / theta ** 2
                                       if theta > 1e-4 else 1. / 12. + theta ** 2 / 720.)
                        angular = (np.eye(3) - .5 * skew + coefficient * skew @ skew) @ jr
                    angle = norm(er, task.rotation_limit_rad, angular)
                    local = target.T @ delta
                    normal, tangent = float(local[2]), float(np.linalg.norm(local[:2]))
                    if task.normal_limit_m is not None:
                        scalar(normal, task.normal_limit_m, target[:, 2] @ jp,
                               task.normal_limit_m < task.position_limit_m)
                        scalar(-normal, task.normal_limit_m, -target[:, 2] @ jp,
                               task.normal_limit_m < task.position_limit_m)
                    if task.normal_min_m is not None:
                        scalar(-normal, -task.normal_min_m, -target[:, 2] @ jp,
                               task.normal_min_m > -task.position_limit_m)
                    if task.tangential_limit_m is not None:
                        norm(local[:2], task.tangential_limit_m, target[:, :2].T @ jp,
                             task.tangential_limit_m < task.position_limit_m)
                    feasible = (position <= task.position_limit_m and angle <= task.rotation_limit_rad
                                and (task.normal_limit_m is None or abs(normal) <= task.normal_limit_m)
                                and (task.normal_min_m is None or normal >= task.normal_min_m)
                                and (task.tangential_limit_m is None or tangent <= task.tangential_limit_m))
                    evidence.append(ReferenceResidual(index, limb, position, angle, normal, tangent, feasible))
                return tuple(evidence), np.maximum(values, 0.), rows

            x = np.clip(nominal[qi], lower, upper)
            for iteration in range(max_iterations + 1):
                residuals, violation, rows = measure(x, True)
                if all(r.feasible for r in residuals):
                    wanted = previous.copy()
                    wanted[qi] = x
                    validate_motor_knot(model, wanted, previous, incoming, dt)
                    rates = np.zeros(model.nv)
                    # Identical non-unit-roundoff quaternion metadata can produce
                    # tiny mj_differentiatePos root rates. Root is not commanded.
                    rates[vi] = (wanted[qi] - previous[qi]) / dt
                    residuals, _, _ = measure(wanted[qi])
                    # Adapter tolerance cannot weaken exact tubes/deadlines.
                    count = metadata["remaining_intervals"]
                    terminal_ok = count is None or np.max(np.abs(rates[vi]), initial=0.) <= _ACCELERATION * dt * (count - 1)
                    if (all(r.feasible for r in residuals) and terminal_ok
                            and (not stop or (np.array_equal(wanted[qi], previous[qi]) and np.all(rates[vi] == 0.)))):
                        metadata["nominal_fast_path"] = iteration == 0
                        metadata["nominal_distance_rad"] = float(np.linalg.norm(wanted[qi] - nominal[qi]))
                        return result(True, "FEASIBLE: exact raw-root task bounds and legacy motor adapter passed", wanted, rates)
                if iteration == max_iterations:
                    break
                # Each affine ball keeps ALL vector components coupled, unlike
                # one scalar tangent plane to a norm. Its exact Euclidean
                # projection uses a <=3 dimensional SVD and bounded scalar solve.
                sets = []
                for kind, jacobian, value in rows:
                    if kind == "plane":
                        scale = float(np.linalg.norm(jacobian))
                        if scale > 1e-14:
                            sets.append((kind, jacobian / scale, float((jacobian @ x - value) / scale)))
                    else:
                        error, radius = value
                        u, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
                        rank = singular > max(1e-14, np.max(singular, initial=0.) * 1e-12)
                        u, singular, vt = u[:, rank], singular[rank], vt[rank]
                        perpendicular = error - u @ (u.T @ error)
                        available_squared = radius ** 2 - float(perpendicular @ perpendicular)
                        if available_squared < 0:
                            return result(False, "UNRESOLVED: empty local affine task tube; not a global infeasibility proof")
                        available = math.sqrt(available_squared)
                        sets.append((kind, vt, (singular, u.T @ error - singular * (vt @ x), available)))
                trial = nominal[qi].copy()
                box_correction = np.zeros(len(qi))
                corrections = np.zeros((len(sets), len(qi)))
                lo, hi = np.maximum(lower, x - .1), np.minimum(upper, x + .1)
                for sweep in range(256):
                    before = trial.copy()
                    z = trial + box_correction
                    trial = np.clip(z, lo, hi)
                    box_correction = z - trial
                    for i, (kind, a, b) in enumerate(sets):
                        z = trial + corrections[i]
                        if kind == "plane":
                            trial = z - max(0., float(a @ z - b)) * a
                        else:
                            singular, offset, radius = b
                            coefficients = singular * (a @ z) + offset
                            length = float(np.linalg.norm(coefficients))
                            if length <= radius or len(singular) == 0:
                                trial = z
                            elif radius == 0:
                                trial = z - a.T @ (coefficients / singular)
                            else:
                                low, high = 0., (length / radius) / float(np.min(singular ** 2))
                                for _ in range(36):
                                    multiplier = (low + high) * .5
                                    if np.linalg.norm(coefficients / (1. + multiplier * singular ** 2)) > radius:
                                        low = multiplier
                                    else:
                                        high = multiplier
                                trial = z - a.T @ ((coefficients / singular) * (1. - 1. / (1. + high * singular ** 2)))
                        corrections[i] = z - trial
                    metadata["convex_sweeps"] += 1
                    if (np.max(np.abs(trial - before), initial=0.) < 1e-14
                            and np.all(trial >= lo - 1e-14) and np.all(trial <= hi + 1e-14)):
                        break
                trial = np.clip(trial, lo, hi)
                score = float(violation @ violation)
                accepted = False
                for backtrack in range(10):
                    candidate = x + (trial - x) * .5 ** backtrack
                    evidence, error, _ = measure(candidate)
                    if all(r.feasible for r in evidence) or float(error @ error) < score:
                        x = candidate
                        accepted = True
                        metadata["iterations"] += 1
                        break
                if not accepted:
                    break
            residuals, _, _ = measure(x)
            return result(False, "UNRESOLVED: bounded local constrained search; not a global infeasibility proof")
    except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as error:
        return result(False, f"INVALID_OR_UNRESOLVED: {error}")
