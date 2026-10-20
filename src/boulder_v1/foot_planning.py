"""Opt-in timed foot references on disposable data, never native admission.

The declared clock drives position and orientation independently. IK samples
must already respect the maintained motor rate limits; clipping individual
hinges is not a path planner. All poses retain the supplied measured root only
as scratch metadata. No model, live data, contact owner or clock is modified.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from numbers import Integral, Real
from types import MappingProxyType

import mujoco
import numpy as np

from .contact_geometry import Frame
from .contact_ik import FootReferenceWorkspace, _rotation_error, solve_foot_reference
from .runtime import compiled_numerical_issues, validate_reference_pose
from .schema import Limb
from .single_hand import (_REFERENCE_ACCELERATION, _REFERENCE_SPEED,
                          _shape_reference, minimum_jerk, reach_frame)

_MAX_PATH_SAMPLES = 20000
MEASURED_ROOT_IK_TOLERANCE = 1e-10


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _number(value, label, *, positive=False):
    try:
        valid = (not isinstance(value, bool) and isinstance(value, Real)
                 and math.isfinite(value) and value >= 0 and (not positive or value > 0))
    except (OverflowError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"{label} requires a finite {'positive' if positive else 'nonnegative'} number")


def _frame(value, label):
    if not isinstance(value, Frame):
        raise ValueError(f"{label} requires a world Frame")
    try:
        p, r = np.asarray(value.position, dtype=float), np.asarray(value.rotation, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} requires finite position and SO(3) rotation") from None
    if (p.shape != (3,) or r.shape != (3, 3) or not np.isfinite(p).all() or not np.isfinite(r).all()
            or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-8)
            or not math.isclose(float(np.linalg.det(r)), 1., rel_tol=0, abs_tol=1e-8)):
        raise ValueError(f"{label} requires finite position and SO(3) rotation")


@dataclass(frozen=True)
class FootPathSpec:
    """Small clearance-first path, anchored to measured phase frames.

    This opt-in spec owns flight timing/geometry, instead of FootRequest's legacy
    lift/reach scalars. The flight bridge aligns references AND launches to the
    source-normal separated frame. lift_s includes separation_s, now a clearance
    hold AFTER that bridge, followed by ascent/outward motion. A reach-only bridge
    still aligns to the measured airborne begin frame. Declared totals do not
    change: bridge_s is additional to lift_s/reach_s.
    Position/orientation waypoint segments use minimum jerk with zero endpoint
    velocity and acceleration. The reference bridge preserves incoming rates.
    retimed() changes every duration together, preserving the flight curve and
    safety limits. The state-dependent reference bridge is always revalidated.
    """

    lift_s: float = 4.
    reach_s: float = 4.
    separation_s: float = 1.
    bridge_s: float = 1.
    separation_m: float = .01
    clearance_m: float = .02
    outward_m: float = .01
    airborne_pitch_rad: float = 0.
    clearance_margin_m: float = .001
    tracking_mode: str = "nominal"
    root_translation_limit_m: float = .02
    root_rotation_limit_rad: float = .05
    support_coverage: str = "sampled"

    def validate(self, dt):
        _number(dt, "dt", positive=True)
        if not isinstance(self.tracking_mode, str) or self.tracking_mode not in ("nominal", "measured_root"):
            raise ValueError("tracking_mode must be nominal or measured_root")
        if not isinstance(self.support_coverage, str) or self.support_coverage not in ("sampled", "all"):
            raise ValueError("support_coverage must be sampled or all")
        _number(self.root_translation_limit_m, "root_translation_limit_m")
        _number(self.root_rotation_limit_rad, "root_rotation_limit_rad")
        for name in ("lift_s", "reach_s", "separation_s", "bridge_s"):
            value = getattr(self, name)
            _number(value, name, positive=True)
            ticks = value / dt
            if not math.isfinite(ticks) or round(ticks) < 1 or abs(ticks - round(ticks)) > 1e-8:
                raise ValueError(f"{name} requires positive integral native intervals")
        if (self.separation_s >= self.lift_s or round((self.lift_s - self.separation_s) / dt) < 2
                or round(self.reach_s / dt) < 4 or round(self.reach_s / dt) % 4
                or round(self.bridge_s / dt) < 2):
            raise ValueError("Path segments require separation, ascent, bridge and three reach intervals")
        if sum(round(getattr(self, name) / dt) for name in ("bridge_s", "lift_s", "reach_s")) > _MAX_PATH_SAMPLES:
            raise ValueError(f"Path exceeds the {_MAX_PATH_SAMPLES}-sample reference planning budget")
        for name in ("separation_m", "clearance_m", "outward_m", "clearance_margin_m"):
            _number(getattr(self, name), name, positive=name == "separation_m")
        if self.separation_m < self.clearance_margin_m:
            raise ValueError("Separation must cover the declared source clearance margin")
        if isinstance(self.airborne_pitch_rad, bool) or not isinstance(self.airborne_pitch_rad, Real):
            raise ValueError("Airborne pitch must be finite and bounded by 30 degrees")
        _number(abs(self.airborne_pitch_rad), "airborne_pitch_rad")
        if abs(self.airborne_pitch_rad) > math.pi / 6:
            raise ValueError("Airborne pitch must be finite and bounded by 30 degrees")

    def retimed(self, scale):
        _number(scale, "time scale", positive=True)
        return replace(self, **{name: getattr(self, name) * scale
                                for name in ("lift_s", "reach_s", "separation_s", "bridge_s")})


@dataclass(frozen=True)
class FootPathPlan:
    feasible: bool
    classification: str
    reason: str
    bridge_qpos: tuple[tuple[float, ...], ...]
    lift_qpos: tuple[tuple[float, ...], ...]
    reach_qpos: tuple[tuple[float, ...], ...]
    bridge_frames: tuple[Frame, ...]
    lift_frames: tuple[Frame, ...]
    reach_frames: tuple[Frame, ...]
    metadata: Mapping

    def __post_init__(self):
        for name in ("bridge_qpos", "lift_qpos", "reach_qpos"):
            object.__setattr__(self, name, tuple(tuple(float(v) for v in pose)
                                                for pose in getattr(self, name)))
        for name in ("bridge_frames", "lift_frames", "reach_frames"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "metadata", _freeze(self.metadata))


def assess_foot_path_support(plan, checker, max_samples=64, *, budget_check=None):
    """Bounded static estimates on full poses, never applied-force evidence.

    checker(pose) uses the caller's allocation scope, observed stance points and
    frozen current capacities. Its estimate must include root_balance_residual;
    optional motor_utilization_max and hand_capacity_margins_N are summarized.
    Both sides of every phase join and all endpoints are mandatory. Remaining
    samples are evenly distributed. max_samples='all' streams every stored pose,
    including the initial reference. budget_check() runs before each estimate;
    cancellation exceptions propagate, never becoming a completed assessment.
    No force estimates or callback state escape.
    """
    if not isinstance(plan, FootPathPlan) or not callable(checker):
        raise ValueError("Require a FootPathPlan and a callable support checker")
    all_poses = isinstance(max_samples, str) and max_samples == "all"
    if not all_poses and (isinstance(max_samples, bool) or not isinstance(max_samples, Integral)
                          or not 1 <= max_samples <= 64):
        raise ValueError("max_samples must be an integer from 1 through 64 or 'all'")
    if budget_check is not None and not callable(budget_check):
        raise ValueError("budget_check must be callable or None")
    segments, mandatory, total = [], set(), 0
    if "initial_reference_qpos" in plan.metadata:
        segments.append(("initial", (plan.metadata["initial_reference_qpos"],)))
        mandatory.add(0)
        total = 1
    for phase in ("bridge", "lift", "reach"):
        poses = getattr(plan, phase + "_qpos")
        if poses:
            mandatory.update((total, total + len(poses) - 1))
            segments.append((phase, poses))
            total += len(poses)
    limit = total if all_poses else int(max_samples)
    report = {"feasible": False, "classification": "SUPPORT_PATH_UNRESOLVED",
              "reason": "Support path has not been assessed", "max_samples": "all" if all_poses else limit,
              "total_poses": total, "samples_checked": 0, "selected_indices": (), "failure": None,
              "coverage": "all" if all_poses else "sampled", "coverage_complete": False,
              "root_balance_residual_max": None, "motor_utilization_max": None,
              "hand_capacity_margins_min_N": {}, "allocation_modes": (),
              "continuous_certified": False, "native_execution": False,
              "future_fatigue_verified": False, "dynamic_feedback_verified": False,
              "scope": "bounded sampled quasi-static estimates with frozen current capacities; "
                       "future fatigue and dynamic feedback UNVERIFIED; not global physical infeasibility"}
    if not plan.feasible or not total or len(mandatory) > limit:
        report["reason"] = ("Require an admitted nonempty local reference path" if not plan.feasible or not total
                            else "Sample budget cannot cover all phase endpoints and joins")
        report["failure"] = {"phase": "sampling", "path_index": None, "phase_index": None,
                             "reason": report["reason"]}
        return _freeze(report)
    if all_poses:
        selected = range(total)
    else:
        remaining = [index for index in range(total) if index not in mandatory]
        count = min(limit, total) - len(mandatory)
        selected = sorted(mandatory | {remaining[index] for index in
                                      np.linspace(0, len(remaining) - 1, count, dtype=int)})
    report["selected_indices"] = tuple(selected)
    selected = set(selected) if not all_poses else range(total)
    modes = set()
    rows = ((phase, index, pose) for phase, poses in segments for index, pose in enumerate(poses))
    for index, (phase, phase_index, pose) in enumerate(rows):
        if index not in selected:
            continue
        if budget_check is not None:
            budget_check()
        report["samples_checked"] += 1
        try:
            estimate = checker(pose)
            if not isinstance(estimate, Mapping):
                raise ValueError("Support checker must return an estimate mapping")
            residual = estimate.get("root_balance_residual")
            _number(residual, "root_balance_residual")
            report["root_balance_residual_max"] = max(report["root_balance_residual_max"] or 0., float(residual))
            if residual > 1e-8:
                raise ValueError("Sampled support root balance exceeds the maintained tolerance")
            diagnostics = estimate.get("allocation_diagnostics", {})
            if not isinstance(diagnostics, Mapping):
                raise ValueError("Allocation diagnostics must be a mapping")
            utilization = estimate.get("motor_utilization_max", diagnostics.get("motor_utilization_max"))
            if utilization is not None:
                _number(utilization, "motor_utilization_max")
                report["motor_utilization_max"] = max(report["motor_utilization_max"] or 0., float(utilization))
                if utilization > 1.:
                    raise ValueError("Sampled support exceeds original motor capability")
            margins = estimate.get("hand_capacity_margins_N")
            if margins is None:
                hands = diagnostics.get("hands", {})
                if not isinstance(hands, Mapping) or any(not isinstance(v, Mapping) or "margin_N" not in v
                                                         for v in hands.values()):
                    raise ValueError("Allocation hand diagnostics must contain capacity margins")
                margins = {hand: value["margin_N"] for hand, value in hands.items()}
            if not isinstance(margins, Mapping):
                raise ValueError("Hand capacity margins must be a mapping")
            for hand, margin in margins.items():
                if isinstance(margin, bool) or not isinstance(margin, Real):
                    raise ValueError("Hand capacity margins must be finite")
                _number(abs(margin), "hand capacity margin")
                previous = report["hand_capacity_margins_min_N"].get(hand, float(margin))
                report["hand_capacity_margins_min_N"][hand] = min(previous, float(margin))
                if margin < 0:
                    raise ValueError("Sampled support exceeds frozen current hand capacity")
            mode = diagnostics.get("mode")
            if isinstance(mode, str):
                modes.add(mode)
            report["allocation_modes"] = tuple(sorted(modes))
        except (ValueError, np.linalg.LinAlgError) as error:
            report["reason"] = f"Local sampled support failed at {phase}[{phase_index}]: {error}"
            report["failure"] = {"phase": phase, "path_index": index, "phase_index": phase_index,
                                 "reason": str(error)}
            return _freeze(report)
    report.update(feasible=True, classification="SAMPLED_SUPPORT_FEASIBLE",
                  coverage_complete=report["samples_checked"] == total,
                  reason="Selected static support estimates passed under frozen current bounds; "
                         "continuous support, future fatigue and dynamic feedback remain UNVERIFIED")
    return _freeze(report)


def foot_path_frames(begin, target, spec, *, dt, phase="flight"):
    """Return explicit world knots and native samples; no model or IK required.

    Source +Z is the source sole normal; -Y is outward. The target uses its own
    corresponding axes. In reach-only replanning begin is the actual swing-start
    frame. Canonical target site offsets are already present and never added here.
    """
    if not isinstance(spec, FootPathSpec):
        raise ValueError("path requires a FootPathSpec")
    spec.validate(dt)
    _frame(begin, "begin")
    _frame(target, "target")
    begin = Frame(tuple(float(v) for v in begin.position), tuple(tuple(float(v) for v in row) for row in begin.rotation))
    target = Frame(tuple(float(v) for v in target.position), tuple(tuple(float(v) for v in row) for row in target.rotation))
    if phase not in ("flight", "reach"):
        raise ValueError("Path phase must be flight or reach")
    p0, pg = np.array(begin.position), np.array(target.position)
    r0, rg = np.array(begin.rotation), np.array(target.rotation)
    separated = p0 + spec.separation_m * r0[:, 2]
    approach = pg + spec.clearance_m * rg[:, 2]
    lift = max(spec.separation_m, float((approach - p0) @ r0[:, 2]))
    outward = p0 + lift * r0[:, 2] - spec.outward_m * r0[:, 1]
    c, s = math.cos(spec.airborne_pitch_rad), math.sin(spec.airborne_pitch_rad)
    flight_rotation = r0 @ np.array(((1., 0., 0.), (0., c, -s), (0., s, c)))
    swing = approach - spec.outward_m * rg[:, 1]
    reach_ticks = round(spec.reach_s / dt)
    swing_time, flat_time = (reach_ticks // 2) * dt, (3 * reach_ticks // 4) * dt
    reach_begin = p0 if phase == "reach" else outward
    reach_rotation = r0 if phase == "reach" else flight_rotation
    positions = {
        "lift": ((0., separated), (spec.separation_s, separated), (spec.lift_s, outward)),
        "reach": ((0., reach_begin), (swing_time, swing), (flat_time, approach), (spec.reach_s, pg)),
    }
    rotations = {
        "lift": ((0., r0), (spec.separation_s, r0), (spec.lift_s, flight_rotation)),
        "reach": ((0., reach_rotation), (swing_time, rg), (spec.reach_s, rg)),
    }

    def sample(knots, time, rotation=False):
        for (ta, a), (tb, b) in zip(knots, knots[1:]):
            if time <= tb + 1e-12:
                if rotation:
                    return reach_frame(Frame((0., 0., 0.), tuple(map(tuple, a))),
                                       Frame((0., 0., 0.), tuple(map(tuple, b))),
                                       time - ta, tb - ta, 0.).rotation
                fraction, _ = minimum_jerk(time - ta, tb - ta)
                return tuple((1. - fraction) * a + fraction * b)
        return tuple(map(tuple, knots[-1][1])) if rotation else tuple(knots[-1][1])

    frames = {}
    for name, duration in (("lift", spec.lift_s), ("reach", spec.reach_s)):
        frames[name] = (() if phase == "reach" and name == "lift" else tuple(
            Frame(sample(positions[name], i * dt), sample(rotations[name], i * dt, True))
            for i in range(1, round(duration / dt) + 1)))
    knots = {"position": {name: tuple((t, tuple(p)) for t, p in values)
                           for name, values in positions.items()},
             "orientation": {name: tuple((t, tuple(map(tuple, r))) for t, r in values)
                              for name, values in rotations.items()},
             "source": begin, "separated": Frame(tuple(separated), begin.rotation), "target": target,
             "outward_axis_world": tuple(-r0[:, 1]), "target_normal_world": target.normal}
    return frames["lift"], frames["reach"], knots


class FootReferenceROMError(ValueError):
    """Unchanged ROM rejection with value-only origin diagnostics."""

    def __init__(self, message, metadata):
        super().__init__(message)
        self.metadata = _freeze(metadata)


def foot_reference_goal(model, desired, previous, previous_velocity, dt):
    """Invert the legacy stopping-goal shaper without bypassing its hard bounds.

    The next trajectory knot is not a stopping target. Encode its discrete
    braking distance as the stopping goal instead, then REQUIRE the unchanged
    shaper to reproduce the desired knot. No per-hinge clipping is accepted.
    """
    _number(dt, "dt", positive=True)
    previous, previous_velocity = np.asarray(previous), np.asarray(previous_velocity)
    if (previous.shape != (model.nq,) or previous_velocity.shape != (model.nv,)
            or not np.isfinite(previous).all() or not np.isfinite(previous_velocity).all()):
        raise ValueError("Supply finite complete previous motor reference and velocity")
    joints = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    try:
        wanted = np.asarray(desired, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("desired requires a finite one-dimensional model.nq pose") from None
    if wanted.shape != (model.nq,) or not np.isfinite(wanted).all():
        raise ValueError("desired requires a finite one-dimensional model.nq pose")

    def validate(pose, origin):
        try:
            validate_reference_pose(model, pose)
        except ValueError as error:
            for joint in range(model.njnt):
                if not model.jnt_limited[joint] or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                    continue
                q, v = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
                lo, hi = model.jnt_range[joint]
                if not lo <= pose[q] <= hi:
                    raise FootReferenceROMError(str(error), {
                        "origin": origin, "joint": model.joint(joint).name,
                        "bounds_rad": (float(lo), float(hi)), "desired_rad": float(wanted[q]),
                        "stopping_goal_rad": float(pose[q]) if origin == "braking_goal" else None,
                        "incoming_rate_rad_s": float(previous_velocity[v])}) from error
            raise

    validate(wanted, "desired_pose")
    rate = (wanted[qi] - previous[qi]) / dt
    acceleration = _REFERENCE_ACCELERATION * dt
    if (np.max(np.abs(rate), initial=0.) > _REFERENCE_SPEED + 1e-10
            or np.max(np.abs(rate - previous_velocity[vi]), initial=0.) > acceleration + 1e-10):
        raise ValueError("Planned reference exceeds fixed 0.5 rad/s or 2 rad/s^2 bounds")
    ticks = np.maximum(1., np.ceil(np.abs(rate) / acceleration))
    distance = dt * (ticks * np.abs(rate) - acceleration * ticks * (ticks - 1.) / 2.)
    goal = wanted.copy()
    goal[qi] = previous[qi] + np.sign(rate) * distance
    validate(goal, "braking_goal")
    shaped, velocity = _shape_reference(model, goal, previous, previous_velocity, dt)
    if not np.allclose(shaped[qi], wanted[qi], rtol=0, atol=1e-10):
        raise ValueError("Hard reference shaper would distort the planned common-clock path")
    return goal, shaped, velocity


@dataclass(frozen=True)
class FootReferenceSample:
    feasible: bool
    classification: str
    reason: str
    q_ref: tuple[float, ...]
    qd_ref: tuple[float, ...]
    shaped_frame: Frame | None
    failure: Mapping | None
    metadata: Mapping

    def __post_init__(self):
        for name in ("q_ref", "qd_ref"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        object.__setattr__(self, "failure", _freeze(self.failure))
        object.__setattr__(self, "metadata", _freeze(self.metadata))


def sample_world_foot_reference(model, measured_qpos, q_ref, qd_ref, limb, desired_frame,
                                nominal_pose, *, dt, root_translation_limit_m=.02,
                                root_rotation_limit_rad=.05, measured_time_s=None,
                                reference_time_s=None, allowed_pairs=(), workspace=None,
                                ik_tolerance=MEASURED_ROOT_IK_TOLERANCE):
    """One nominal motor knot with measured-root swing correction, never a reset.

    Root limits are relative to nominal_pose's generation root. All motors follow
    nominal continuous knots; only swing-leg IK is corrected from the current
    reference seed. The unchanged shaper verifies all motor rates/accelerations.
    Root and nonmotor coordinates retain the incoming reference values.
    Geometry uses proposed swing joints over MEASURED other joints, not the
    reference pose, and certifies only this instantaneous predicted pose.
    ik_tolerance controls reference numerics, never physical capture tolerances.
    """
    metadata = {"native_execution": False, "root_adopted": False, "measured_joints_adopted": False,
                "non_swing_reference_policy": "nominal_continuous_knots",
                "ik_tolerance": None, "ik_calls": 0, "ik_iterations": 0,
                "ik_source_kind": None, "ik_position_error_m": None, "ik_orientation_error_rad": None,
                "generation_root_input_time_s": measured_time_s, "reference_time_s": reference_time_s,
                "reference_target_time_s": None, "geometry_scope":
                "instantaneous predicted swing leg over current measured other joints; not achieved or swept geometry"}
    stage = "input"
    try:
        _number(dt, "dt", positive=True)
        _number(ik_tolerance, "ik_tolerance", positive=True)
        metadata["ik_tolerance"] = float(ik_tolerance)
        for value, label in ((root_translation_limit_m, "root_translation_limit_m"),
                             (root_rotation_limit_rad, "root_rotation_limit_rad")):
            _number(value, label)
        for value, label in ((measured_time_s, "measured_time_s"), (reference_time_s, "reference_time_s")):
            if value is not None:
                _number(value, label)
        if reference_time_s is not None:
            metadata["reference_target_time_s"] = float(reference_time_s + dt)
        if not isinstance(limb, Limb) or not limb.is_foot:
            raise ValueError("Select an actual foot Limb")
        _frame(desired_frame, "desired_frame")
        measured, previous, nominal = (np.asarray(pose, dtype=float).copy()
                                       for pose in (measured_qpos, q_ref, nominal_pose))
        velocity = np.asarray(qd_ref, dtype=float).copy()
        for pose in (measured, previous, nominal):
            if pose.shape != (model.nq,):
                raise ValueError("Supply complete finite model.nq poses")
            validate_reference_pose(model, pose)
        if velocity.shape != (model.nv,) or not np.isfinite(velocity).all():
            raise ValueError("Supply finite complete model.nv reference rates")
        roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(roots) != 1:
            raise ValueError("Foot tracking requires exactly one free root")
        root_q = int(model.jnt_qposadr[roots[0]])
        root = slice(root_q, root_q + 7)
        side = limb.value.lower().removesuffix("_foot")
        leg = [model.joint(f"{side}_{name}").id for name in
               ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        leg_q = model.jnt_qposadr[leg]
        motor_q = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        stage = "root_correction"
        translation = float(np.linalg.norm(measured[root_q:root_q + 3] - nominal[root_q:root_q + 3]))
        a, b = measured[root_q + 3:root_q + 7], nominal[root_q + 3:root_q + 7]
        rotation = 2. * math.acos(float(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 0., 1.)))
        metadata.update(generation_root_qpos=tuple(measured[root]), nominal_root_qpos=tuple(nominal[root]),
                        root_translation_m=translation, root_rotation_rad=rotation)
        if translation > root_translation_limit_m or rotation > root_rotation_limit_rad:
            raise ValueError("Measured root exceeds declared translation/rotation correction limits")
        scratch = mujoco.MjData(model)
        scratch.eq_active[:] = False
        site = model.site(f"{limb.value.lower()}_site").id
        shoe = model.geom(f"{limb.value.lower()}_geom").id

        def frame_at(pose):
            scratch.qpos[:] = pose
            mujoco.mj_kinematics(model, scratch)
            return Frame(tuple(scratch.site_xpos[site]), tuple(map(tuple, scratch.geom_xmat[shoe].reshape(3, 3))))

        stage = "ik"
        candidate = previous.copy()
        candidate[motor_q] = nominal[motor_q]
        generation = candidate.copy()
        generation[root] = measured[root]
        nominal_frame = frame_at(generation)
        position_error = float(np.linalg.norm(np.asarray(nominal_frame.position) - desired_frame.position))
        orientation_error = float(np.linalg.norm(_rotation_error(np.asarray(nominal_frame.rotation),
                                                                np.asarray(desired_frame.rotation), False)))
        fast = (np.array_equal(measured[root], nominal[root])
                and position_error <= ik_tolerance and orientation_error <= ik_tolerance)
        metadata["nominal_fast_path"] = bool(fast)
        metadata.update(ik_source_kind="nominal_knot_fk", ik_position_error_m=position_error,
                        ik_orientation_error_rad=orientation_error)
        if not fast:
            seed = previous.copy()
            seed[root] = measured[root]
            metadata.update(ik_source_kind="measured_root_ik", ik_calls=1,
                            ik_position_error_m=None, ik_orientation_error_rad=None)
            solution = solve_foot_reference(model, seed, limb, desired_frame, workspace=workspace,
                                            tolerance=ik_tolerance)
            metadata.update(ik_iterations=int(solution.iterations), ik_position_error_m=float(solution.position_error),
                            ik_orientation_error_rad=float(solution.orientation_error))
            if not solution.converged:
                raise ValueError("Measured-root swing IK: " + solution.reason)
            candidate[leg_q] = np.asarray(solution.qpos)[leg_q]
        stage = "reference"
        _, shaped, rates = foot_reference_goal(model, candidate, previous, velocity, dt)
        generation = shaped.copy()
        generation[root] = measured[root]
        shaped_frame = frame_at(generation)
        stage = "geometry"
        predicted = measured.copy()
        predicted[leg_q] = shaped[leg_q]
        from .geometry_preflight import inspect_pose_geometry
        report = inspect_pose_geometry(model, predicted, allowed_pairs)
        metadata["geometry"] = report.to_dict()
        if not report.feasible:
            raise ValueError("Instantaneous predicted full-body geometry: " + report.reason)
        return FootReferenceSample(True, "REFERENCE_TRACKING_FEASIBLE", "Bounded instantaneous reference only",
                                   tuple(shaped), tuple(rates), shaped_frame, None, metadata)
    except (ValueError, TypeError, KeyError, OverflowError, ImportError, np.linalg.LinAlgError) as error:
        failure = {"stage": stage, "reason": str(error), **getattr(error, "metadata", {}),
                   **{key: metadata[key] for key in ("ik_tolerance", "ik_source_kind", "ik_calls", "ik_iterations",
                                                    "ik_position_error_m", "ik_orientation_error_rad")}}
        return FootReferenceSample(False, "REFERENCE_TRACKING_INFEASIBLE", str(error), (), (), None, failure, metadata)


def plan_foot_path(model, seed, limb, begin, target, spec, *, dt, initial_velocity=None,
                   measured_qpos=None, allowed_pairs=(), source_pair=None, target_pair=None,
                   phase="flight"):
    """Sample and admit a LOCAL reference, never an episode or physical outcome.

    seed is the existing q_ref, initial_velocity the existing qd_ref. Optional
    measured_qpos supplies the actual root and validates the actual begin frame;
    seed motor coordinates are never replaced with measured joints. A declared
    quintic flight bridge launches to source-normal separation while stopping
    initial reference rates; it never targets a return to the source begin frame.
    A reach-only bridge still aligns to the measured airborne begin frame.
    The geometry backend is deliberately required, and failure is fail-closed.
    target_pair binds target to its compiled canonical STEP site; omitting it
    permits a world-frame kinematic query, not a canonical target admission.
    """
    if not isinstance(limb, Limb) or not limb.is_foot:
        raise ValueError("Select an actual foot Limb")
    issues = compiled_numerical_issues(model)
    if issues:
        raise ValueError("Invalid compiled path model: " + ", ".join(issues))
    lift_frames, reach_frames, knots = foot_path_frames(begin, target, spec, dt=dt, phase=phase)
    seed = np.asarray(seed, dtype=float).copy()
    measured = seed.copy() if measured_qpos is None else np.asarray(measured_qpos, dtype=float).copy()
    if seed.shape != (model.nq,) or measured.shape != (model.nq,):
        raise ValueError("Path planning requires complete reference and measured model.nq poses")
    validate_reference_pose(model, seed)
    validate_reference_pose(model, measured)
    initial = np.zeros(model.nv) if initial_velocity is None else np.asarray(initial_velocity, dtype=float).copy()
    if initial.shape != (model.nv,) or not np.isfinite(initial).all():
        raise ValueError("initial_velocity requires finite model.nv reference rates")
    joints = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    if np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE):
        raise ValueError("Foot path references require scalar hinge motors, never a root actuator")
    if np.max(np.abs(initial[vi]), initial=0.) > _REFERENCE_SPEED + 1e-10:
        raise ValueError("Initial motor reference speed exceeds the maintained bound")
    root_joint = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(root_joint) != 1:
        raise ValueError("Path planning requires exactly one free root")
    root_q = int(model.jnt_qposadr[root_joint[0]])
    start = seed.copy()
    start[root_q:root_q + 7] = measured[root_q:root_q + 7]
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    site, shoe = model.site(f"{limb.value.lower()}_site").id, model.geom(f"{limb.value.lower()}_geom").id
    try:
        supports = tuple(tuple(pair) for pair in allowed_pairs)
    except TypeError:
        raise ValueError("allowed_pairs must contain exact compiled geom-name pairs") from None
    if any(len(pair) != 2 or any(not isinstance(name, str) or not name.strip() for name in pair)
           for pair in supports):
        raise ValueError("allowed_pairs must contain exact compiled geom-name pairs")
    if any(model.geom(shoe).name in pair for pair in supports):
        raise ValueError("Moving-shoe permissions must use phase-specific source_pair/target_pair, not allowed_pairs")
    source_geom = None
    if source_pair is not None:
        pair = tuple(source_pair)
        if (len(pair) != 2 or any(not isinstance(name, str) or not name.strip() for name in pair)
                or model.geom(shoe).name not in pair):
            raise ValueError("source_pair must identify this foot and its world-fixed HOLD geom")
        hold = pair[1] if pair[0] == model.geom(shoe).name else pair[0]
        if not hold.startswith("geom_") or model.body_weldid[model.geom(hold).bodyid[0]] != 0:
            raise ValueError("Foot source must be a world-fixed HOLD")
        source_geom = model.geom(hold).id

    def frame_at(pose):
        scratch.qpos[:] = pose
        mujoco.mj_forward(model, scratch)
        return Frame(tuple(scratch.site_xpos[site]), tuple(map(tuple, scratch.geom_xmat[shoe].reshape(3, 3))))

    actual = frame_at(measured)
    if (np.linalg.norm(np.array(actual.position) - begin.position) > 1e-7
            or not np.allclose(actual.rotation, begin.rotation, rtol=0, atol=1e-7)):
        raise ValueError("begin must be the supplied measured world's foot site and shoe frame")
    if target_pair is not None:
        pair = tuple(target_pair)
        if (len(pair) != 2 or any(not isinstance(name, str) or not name.strip() for name in pair)
                or model.geom(shoe).name not in pair):
            raise ValueError("target_pair must identify this foot and its canonical HOLD geom")
        hold = pair[1] if pair[0] == model.geom(shoe).name else pair[0]
        if not hold.startswith("geom_") or model.body_weldid[model.geom(hold).bodyid[0]] != 0:
            raise ValueError("Foot target must be a world-fixed canonical HOLD")
        canonical = scratch.site("site_step_" + hold.removeprefix("geom_"))
        if (not np.allclose(canonical.xpos, target.position, rtol=0, atol=1e-9)
                or not np.allclose(canonical.xmat.reshape(3, 3), target.rotation, rtol=0, atol=1e-9)):
            raise ValueError("Target must equal the compiled canonical foot-site Frame, including its offset")
    bridge_target = knots["separated"] if phase == "flight" else begin
    ik_tolerance = MEASURED_ROOT_IK_TOLERANCE if spec.tracking_mode == "measured_root" else 1e-7
    ik_options = {"tolerance": ik_tolerance} if spec.tracking_mode == "measured_root" else {}
    metadata = {"scope": "sampled scratch geometry and motor references only; no native validation",
                "native_execution": False, "root_adopted": False, "phase": phase,
                "continuous_certified": False,
                "timing_source": "FootPathSpec; legacy FootRequest flight scalars are not used",
                "automatic_retiming": False, "dt_s": float(dt),
                "ik_tolerance": ik_tolerance, "ik_source_kind": "six_hinge_leg_ik",
                "ik_calls": 0, "ik_iterations_total": 0, "ik_iterations_max": 0,
                "ik_position_error_max_m": 0., "ik_orientation_error_max_rad": 0., "ik_last_result": None,
                "assessment_complete": False,
                "canonical_target_checked": target_pair is not None,
                "reach_replan_required_at_execution": phase == "flight",
                "reference_sample_limit": _MAX_PATH_SAMPLES,
                "limits": {"speed_rad_s": _REFERENCE_SPEED, "acceleration_rad_s2": _REFERENCE_ACCELERATION},
                "durations_s": {"bridge": spec.bridge_s, "lift": spec.lift_s if phase == "flight" else 0.,
                                "reach": spec.reach_s, "LIFT": spec.bridge_s + spec.lift_s if phase == "flight" else 0.,
                                "REACH": spec.reach_s if phase == "flight" else spec.bridge_s + spec.reach_s},
                "measured_root_qpos": tuple(measured[root_q:root_q + 7]),
                "incoming_reference_root_qpos": tuple(seed[root_q:root_q + 7]),
                "initial_reference_qpos": tuple(start),
                "initial_motor_velocity_rad_s": tuple(initial[vi]),
                "bridge_initial_acceleration_assumed_rad_s2": 0.,
                "bridge_target_frame": bridge_target,
                "separation_s_scope": "clearance hold after the launching flight bridge",
                "source_reentry_checked": False, "source_reentry_check_complete": False,
                "source_reentry_passed": False,
                "source_clearance_margin_m": spec.clearance_margin_m, "source_gap_epsilon_m": 1e-6,
                "source_bridge_end_gap_m": None, "source_first_departure_parameter": None,
                "source_min_gap_after_departure_m": None, "source_samples_checked": 0,
                "source_reentry_failure": None,
                "source_reentry_scope": "SAMPLED full-shoe distance at reference knots and position-space midpoints; "
                                        "no continuous or native release certificate; unassessed without source_pair",
                "knots": knots, "geometry": None}
    paths, displays = {"bridge": [], "lift": [], "reach": []}, {"bridge": [], "lift": [], "reach": []}
    stage = "bridge"
    previous, velocity = start.copy(), initial.copy()
    max_speed = max_acceleration = 0.
    source_departed = False

    def check_source(pose, parameter, name, index):
        nonlocal source_departed
        if source_geom is None:
            return
        metadata["source_reentry_checked"] = True
        scratch.qpos[:] = pose
        mujoco.mj_kinematics(model, scratch)
        cap = max(1., float(np.linalg.norm(scratch.geom_xpos[shoe] - scratch.geom_xpos[source_geom])
                            + model.geom_rbound[shoe] + model.geom_rbound[source_geom] + spec.clearance_margin_m))
        gap = float(mujoco.mj_geomDistance(model, scratch, shoe, source_geom, cap, None))
        metadata["source_samples_checked"] += 1
        at_bridge_end = name == "bridge" and parameter == round(spec.bridge_s / dt)
        if at_bridge_end:
            metadata["source_bridge_end_gap_m"] = gap
        failure = None
        if not math.isfinite(gap) or gap >= cap:
            failure = "Full-shoe source distance is nonfinite or query-capped"
        elif source_departed and gap <= metadata["source_gap_epsilon_m"]:
            failure = "Nominal full-shoe source re-entry after sampled departure"
        else:
            if gap > metadata["source_gap_epsilon_m"]:
                if not source_departed:
                    metadata["source_first_departure_parameter"] = parameter
                    source_departed = True
                previous_gap = metadata["source_min_gap_after_departure_m"]
                metadata["source_min_gap_after_departure_m"] = min(previous_gap if previous_gap is not None else gap, gap)
            if at_bridge_end and phase == "flight" and gap < spec.clearance_margin_m:
                failure = "Flight bridge ends below the declared full-shoe source clearance margin"
        if failure is not None:
            metadata["source_reentry_failure"] = {"phase": name, "phase_index": index,
                "path_parameter": parameter, "distance_m": gap, "reason": failure}
            raise ValueError(f"{failure} at {name}[{index}], signed gap {gap:.9g} m")

    def append_pose(name, pose, frame):
        nonlocal previous, velocity, max_speed, max_acceleration
        rate = (pose[qi] - previous[qi]) / dt
        acceleration = (rate - velocity[vi]) / dt
        speed, accel = float(np.max(np.abs(rate), initial=0.)), float(np.max(np.abs(acceleration), initial=0.))
        if speed >= max_speed:
            max_speed = speed
            metadata["limiting_speed_joint"] = model.joint(int(joints[np.argmax(np.abs(rate))])).name
        if accel >= max_acceleration:
            max_acceleration = accel
            metadata["limiting_acceleration_joint"] = model.joint(int(joints[np.argmax(np.abs(acceleration))])).name
        metadata.update(max_speed_rad_s=max_speed, max_acceleration_rad_s2=max_acceleration,
                        sample_index=len(paths[name]), failed_stage=name)
        _, shaped, rates = foot_reference_goal(model, pose, previous, velocity, dt)
        parameter = 1 + sum(len(path) for path in paths.values())
        if source_geom is not None:
            tangent = np.zeros(model.nv)
            mujoco.mj_differentiatePos(model, tangent, 1., previous, shaped)
            midpoint = previous.copy()
            mujoco.mj_integratePos(model, midpoint, tangent, .5)
            check_source(midpoint, parameter - .5, name, len(paths[name]))
            check_source(shaped, parameter, name, len(paths[name]))
        previous, velocity = shaped, rates
        paths[name].append(pose)
        displays[name].append(frame)

    def finish(feasible, reason):
        return FootPathPlan(feasible, "KINEMATICALLY_FEASIBLE" if feasible else "PATH_PLAN_INFEASIBLE", reason,
                            *(tuple(paths[name]) for name in ("bridge", "lift", "reach")),
                             *(tuple(displays[name]) for name in ("bridge", "lift", "reach")), metadata)

    def solve_at(pose, frame, name, index):
        metadata["ik_calls"] += 1
        metadata["ik_last_result"] = {"phase": name, "sample_index": index}
        result = solve_foot_reference(model, pose, limb, frame, workspace=workspace, **ik_options)
        metadata["ik_iterations_total"] += int(result.iterations)
        metadata["ik_iterations_max"] = max(metadata["ik_iterations_max"], int(result.iterations))
        metadata["ik_position_error_max_m"] = max(metadata["ik_position_error_max_m"], float(result.position_error))
        metadata["ik_orientation_error_max_rad"] = max(metadata["ik_orientation_error_max_rad"], float(result.orientation_error))
        metadata["ik_last_result"].update(converged=result.converged, iterations=int(result.iterations),
            position_error_m=float(result.position_error), orientation_error_rad=float(result.orientation_error))
        return result

    try:
        check_source(start, 0, "initial", 0)
        workspace = FootReferenceWorkspace(model)
        solution = solve_at(start, bridge_target, "bridge", None)
        if not solution.converged:
            raise ValueError("Reference-start bridge IK: " + solution.reason)
        end = np.array(solution.qpos)
        delta, vt = end[qi] - start[qi], initial[vi] * spec.bridge_s
        for tick in range(1, round(spec.bridge_s / dt) + 1):
            s = tick * dt / spec.bridge_s
            pose = start.copy()
            pose[qi] += vt * s + (10 * delta - 6 * vt) * s ** 3 + (-15 * delta + 8 * vt) * s ** 4 + (6 * delta - 3 * vt) * s ** 5
            validate_reference_pose(model, pose)
            append_pose("bridge", pose, frame_at(pose))
        current = end
        for stage, frames in (("lift", lift_frames), ("reach", reach_frames)):
            for index, frame in enumerate(frames):
                solution = solve_at(current, frame, stage, index)
                if not solution.converged:
                    raise ValueError(f"{stage} sample {index}: " + solution.reason)
                current = np.array(solution.qpos)
                append_pose(stage, current, frame)
        for stage in ("bridge", "lift", "reach"):
            if paths[stage]:
                end_pose = paths[stage][-1]
                before = start if len(paths[stage]) == 1 and stage == "bridge" else None
                if len(paths[stage]) > 1:
                    before = paths[stage][-2]
                if before is not None:
                    end_rate = np.zeros(model.nv)
                    end_rate[vi] = (end_pose[qi] - before[qi]) / dt
                    stop_acceleration = float(np.max(np.abs(end_rate[vi]), initial=0.)) / dt
                    if stop_acceleration > max_acceleration:
                        max_acceleration = stop_acceleration
                        metadata["limiting_acceleration_joint"] = model.joint(int(joints[np.argmax(np.abs(end_rate[vi]))])).name
                    # Verify the junction to an endpoint hold without changing
                    # the real reference history used for subsequent samples.
                    foot_reference_goal(model, end_pose, end_pose, end_rate, dt)
        metadata.update(max_speed_rad_s=max_speed, max_acceleration_rad_s2=max_acceleration)
        metadata["source_reentry_check_complete"] = source_geom is not None
        metadata["source_reentry_passed"] = source_geom is not None
        stage = "geometry"
        from .geometry_preflight import inspect_path_geometry
        poses = [start, *paths["bridge"], *paths["lift"], *paths["reach"]]
        policies = []
        release_index = len(paths["bridge"])
        landing_index = len(paths["bridge"]) + len(paths["lift"]) + 3 * len(paths["reach"]) // 4
        for index in range(len(poses)):
            allowed = supports
            if phase == "flight" and source_pair is not None and index < release_index:
                allowed += (tuple(source_pair),)
            if target_pair is not None and index >= landing_index:
                allowed += (tuple(target_pair),)
            policies.append(allowed)
        geometry_budget = 2 * len(poses) - 1
        metadata["geometry_sample_budget"] = geometry_budget
        report = inspect_path_geometry(model, poses, allowed_pairs=supports, policies=policies,
                                       clearance_m=spec.clearance_margin_m, max_samples=geometry_budget)
        metadata["geometry"] = report.to_dict()
        if not report.feasible:
            raise ValueError("Full-body path geometry rejected: " + report.reason)
        metadata.update(failed_stage=None, sample_index=None,
                        assessment_complete=True,
                        sample_counts={name: len(path) for name, path in paths.items()})
        return finish(True, "Local timed reference and sampled geometry admitted; native tracking/support remain untested")
    except (ValueError, ImportError) as error:
        if isinstance(error, FootReferenceROMError):
            metadata["reference_failure"] = error.metadata
        metadata["failed_stage"] = "source_clearance" if metadata["source_reentry_failure"] is not None else stage
        return finish(False, f"{stage}: {error}. Local path failure is not global physical infeasibility")
