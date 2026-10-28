"""Nonintegrating two-foot motor/task continuations, not physical admission.

Consumers must carry the returned motor history, task frames AND anchored error
envelopes together. A frame along the bridge is actual FK of its motor knot, not
endpoint IK relabelled as a trajectory. Fixed contact anchors never move. All
geometry is conditional on the declared reference, not on future native tracking.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math

import mujoco
import numpy as np

from .contact_geometry import Frame
from .contact_ik import _rotation_error, solve_foot_reference, solve_hand_reference
from .foot_planning import (MEASURED_ROOT_IK_TOLERANCE, FootPathSpec, _frame,
                            _freeze, _number, foot_reference_goal)
from .runtime import compiled_numerical_issues, validate_reference_pose
from .schema import Limb
from .single_hand import _REFERENCE_ACCELERATION, _REFERENCE_SPEED

_FEET = (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)
_MAX_KNOTS = 20000


@dataclass(frozen=True)
class ContactContinuationSpec:
    """Alignment duration and maximum capture reference-stop time, including hold.

    capture_s bounds a finite horizon search, NOT physical LOAD duration. Each
    chosen reference budget includes its final native hold without extra time.
    """

    alignment_s: float = 1.
    capture_s: float = 1.
    numeric_uncertainty_m: float = 1e-6

    def __post_init__(self):
        for name in ("alignment_s", "capture_s", "numeric_uncertainty_m"):
            _number(getattr(self, name), name, positive=True)
        if max(self.alignment_s, self.capture_s) > 60.:
            raise ValueError("Continuation durations must not exceed 60 seconds")
        if self.numeric_uncertainty_m >= .001:
            raise ValueError("Numeric uncertainty must be strictly below the 1 mm contact allowance")

    def validate(self, dt):
        _number(dt, "dt", positive=True)
        for name in ("alignment_s", "capture_s"):
            ticks = getattr(self, name) / dt
            if (not math.isfinite(ticks) or abs(ticks - round(ticks)) > 1e-8
                    or not 2 <= round(ticks) < _MAX_KNOTS):
                raise ValueError(f"{name} requires integral native intervals, a motion interval and final hold; "
                                 f"at most {_MAX_KNOTS} knots including incoming")


@dataclass(frozen=True)
class ReferenceContinuationPlan:
    """Value-only plan. Failed plans expose no consumable partial motor path.

    qpos/qd_ref include incoming index 0 and N commands for N native intervals.
    qd_ref[1:] are adapter-validated DISCRETE secants, not exact polynomial
    derivatives. task_frames and residual_envelopes are indexed identically and
    map actual foot Limbs to world frames and fixed-target error limits. A runtime
    must revalidate changed measurements; this is not a reference-clock advance,
    native checkpoint, support result, or physical success flag.
    """

    feasible: bool
    classification: str
    reason: str
    qpos: tuple[tuple[float, ...], ...]
    qd_ref: tuple[tuple[float, ...], ...]
    task_frames: tuple[Mapping, ...]
    residual_envelopes: tuple[Mapping, ...]
    residuals: tuple[Mapping, ...]
    phase_records: tuple[Mapping, ...]
    failure: Mapping | None
    metadata: Mapping

    def __post_init__(self):
        for name in ("qpos", "qd_ref"):
            object.__setattr__(self, name, tuple(tuple(float(v) for v in row) for row in getattr(self, name)))
        for name in ("task_frames", "residual_envelopes", "residuals", "phase_records", "failure", "metadata"):
            object.__setattr__(self, name, _freeze(getattr(self, name)))

    @property
    def classif(self):
        return self.classification

    @property
    def duration_s(self):
        return self.metadata.get("duration_s")

    @property
    def endpoint_status(self):
        return self.metadata["endpoint_status"]


def _frames_at(model, scratch, pose, limbs=_FEET):
    scratch.qpos[:] = pose
    mujoco.mj_kinematics(model, scratch)
    return {foot: Frame(tuple(float(v) for v in scratch.site(foot.value.lower() + "_site").xpos),
                         tuple(tuple(float(v) for v in row) for row in
                              (scratch.site(foot.value.lower() + "_site").xmat if foot.is_hand else
                               scratch.geom(foot.value.lower() + "_geom").xmat).reshape(3, 3)))
            for foot in limbs}


def foot_reference_frames(model, pose):
    """Both actual foot-site/shoe frames on disposable FK; no data owner escapes."""
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (model.nq,) or not np.isfinite(pose).all():
        raise ValueError("Supply a finite complete model.nq pose")
    validate_reference_pose(model, pose)
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    return _freeze(_frames_at(model, scratch, pose))


def _continuation_bounds(values, final_limits, phase):
    """Compose source alignment's nominal error and bounded online FK error.

    The SO(3) distance and position/projection norms obey the triangle inequality.
    Subtract terminal nominal error from the reserve so final limits do not grow.
    Capture retains its previous envelope rather than gaining unverified slack.
    """
    values, limits = np.abs(np.asarray(values, dtype=float)), np.asarray(final_limits, dtype=float)
    if (phase not in ("alignment", "capture") or values.ndim != 2 or values.shape[1] != 4
            or len(values) < 2 or limits.shape != (4,) or not np.isfinite(values).all()
            or not np.isfinite(limits).all() or np.any(limits < 0.) or np.any(values[-1] > limits)):
        raise ValueError("Continuation bounds require finite nominal errors ending inside the original limits")
    nominal = np.maximum.accumulate(values[::-1], axis=0)[::-1].copy()
    reserve = limits - values[-1] if phase == "alignment" else np.zeros(4)
    total = nominal + reserve if phase == "alignment" else np.maximum(nominal, limits)
    if phase == "alignment":
        total[-1] = limits
    return nominal, total, reserve


def plan_contact_alignment(model, measured_qpos, q_ref, qd_ref, *, dt, spec,
                            foot_anchors=None, allowed_pairs=(), clearance_m=.001,
                            workspace=None, path_spec=None, incoming_qdd_ref=None, contact_anchors=None):
    """Align BOTH legs from incoming motors/rates to once-admitted anchors.

    Default anchors are measured FK captured once by this call. For subsequent
    calls pass the original admitted anchors, never recapture drifting contacts.
    Emitted root/nonmotor qpos retain incoming metadata; FK/IK/geometry use the
    fixed measured raw root only on scratch. No measured hinge is substituted.
    """
    return _plan_contact_continuation(model, measured_qpos, q_ref, qd_ref, dt=dt, spec=spec,
        phase="alignment", foot_anchors=foot_anchors, allowed_pairs=allowed_pairs,
        clearance_m=clearance_m, workspace=workspace, path_spec=path_spec,
        incoming_qdd_ref=incoming_qdd_ref, contact_anchors=contact_anchors)


def plan_contact_capture(model, measured_qpos, q_ref, qd_ref, limb, target_frame, *, dt, spec,
                          foot_anchors, allowed_pairs=(), clearance_m=.001, workspace=None,
                          path_spec=None, incoming_qdd_ref=None, contact_anchors=None):
    """Stop at the ORIGINAL canonical swing target within spec.capture_s.

    Try maximum * (1, 1/2, 1/4, 1/8), longest first. Quantize DOWN to native
    intervals, clamp to at least two intervals (motion plus terminal hold), and
    remove duplicates. Every selected candidate passes the complete fixed-horizon
    motor, anchored-tube and geometry kernel. No physical LOAD duration changes.

    Measured canonical-site proximity (<=1 mm) is a separate necessary geometric
    entry check, NOT physical contact evidence. Incoming reference error may be
    larger, but must fit path_spec's explicit tracking tube. Every native knot
    must stay strictly above -1 mm along target normal and inside nonincreasing
    normal/tangential/full-rotation reference envelopes. No endpoint target swap,
    physical acceleration assumption, or measured-joint reference reset occurs.
    """
    arguments = dict(dt=dt, spec=spec,
        phase="capture", foot_anchors=foot_anchors, allowed_pairs=allowed_pairs,
        clearance_m=clearance_m, workspace=workspace, path_spec=path_spec,
        incoming_qdd_ref=incoming_qdd_ref, limb=limb, target_frame=target_frame, contact_anchors=contact_anchors)
    candidate = _plan_contact_continuation(model, measured_qpos, q_ref, qd_ref, **arguments)
    if "allowed_pairs" not in candidate.metadata:
        return candidate  # Malformed input/deadline: never shorten it into validity.
    # The first kernel call validates the original spec and detaches permissions
    # once, including one-shot iterables, before any alternate horizon is tried.
    arguments["allowed_pairs"] = candidate.metadata["allowed_pairs"]
    maximum_ticks = candidate.metadata["native_intervals"]
    intervals = tuple(dict.fromkeys(max(2, maximum_ticks // divisor) for divisor in (1, 2, 4, 8)))
    durations = (float(spec.capture_s), *(count * dt for count in intervals[1:]))
    attempts = []
    for number, (count, duration) in enumerate(zip(intervals, durations)):
        if number:
            arguments["spec"] = replace(spec, capture_s=duration)
            candidate = _plan_contact_continuation(model, measured_qpos, q_ref, qd_ref, **arguments)
        attempts.append({"duration_s": duration, "native_intervals": count,
            "feasible": candidate.feasible, "classification": candidate.classification,
            "reason": candidate.reason, "failure": candidate.failure,
            "max_speed_rad_s": candidate.metadata["max_speed_rad_s"],
            "max_acceleration_rad_s2": candidate.metadata["max_acceleration_rad_s2"]})
        if candidate.feasible:
            break
    selection = {"deadline_s": float(spec.capture_s),
        "chosen_duration_s": candidate.duration_s if candidate.feasible else None,
        "fractions": (1., .5, .25, .125), "candidate_intervals": intervals,
        "candidate_durations_s": durations,
        "quantization": "floor maximum native interval count / (1, 2, 4, 8); minimum two; deduplicate longest first",
        "attempts": attempts, "exhausted": not candidate.feasible,
        "physical_load_duration_changed": False,
        "scope": "bounded reference-stop horizon not physical decel guarantee"}
    metadata = {**candidate.metadata, "capture_deadline_s": float(spec.capture_s),
                "capture_horizon_selection": selection}
    if candidate.feasible:
        return replace(candidate, metadata=metadata,
            reason=f"Selected {candidate.duration_s:g} s reference stop within {spec.capture_s:g} s maximum; " + candidate.reason)
    return replace(candidate, metadata=metadata,
        reason=f"All {len(attempts)} bounded capture reference-stop horizons rejected; last candidate: " + candidate.reason,
        failure={**candidate.failure, "capture_horizon_exhausted": True,
                 "capture_deadline_s": float(spec.capture_s), "attempted_durations_s": durations})


def _plan_contact_continuation(model, measured_qpos, q_ref, qd_ref, *, dt, spec, phase,
                                foot_anchors, allowed_pairs, clearance_m, workspace,
                                path_spec, incoming_qdd_ref, limb=None, target_frame=None, contact_anchors=None):
    metadata = {"phase": phase, "native_execution": False, "continuous_certified": False,
        "continuous_physical_certified": False, "intended_support_robust_certified": False,
        "support_checked": False, "root_adopted": False, "measured_joints_adopted": False,
        "automatic_retiming": False, "physical_time_advanced_s": 0., "reference_clock_advanced_s": 0.,
        "endpoint_status": "UNVALIDATED", "endpoint_stop_checked": False,
        "exact_C2_claim": False, "initial_history_exact": False,
        "rate_semantics": "incoming supplied history, then adapter-validated discrete secants; NOT exact polynomial derivatives",
        "geometry_condition": "Zero deviation from each specified reference interpolant is ASSUMED, "
                              "NOT measured or achieved tracking; numerical uncertainty is declared, not proved.",
        "geometry_scope": "actual pose, actual-to-incoming reference join, and every raw-root native reference segment; "
                          "linear unwrapped hinges, fixed raw root; NOT quintic between commands or physical motion",
        "production_reference": "piecewise-held native motor commands; the assessed linear interpolant is conditional only",
        "max_speed_rad_s": 0., "max_acceleration_rad_s2": 0., "ik": {}}
    stage, index = "input", None
    diagnostic = {}
    try:
        from .geometry_preflight import assess_segment_clearance_envelope, inspect_pose_geometry

        if not isinstance(spec, ContactContinuationSpec):
            raise ValueError("Require a ContactContinuationSpec")
        spec.validate(dt)
        if not math.isclose(dt, float(model.opt.timestep), rel_tol=0, abs_tol=1e-12):
            raise ValueError("dt must equal the compiled native timestep")
        _number(clearance_m, "clearance_m")
        if path_spec is None:
            path_spec = FootPathSpec(tracking_mode="coordinated")
        if not isinstance(path_spec, FootPathSpec):
            raise ValueError("path_spec must be a FootPathSpec")
        contact_mode = path_spec.tracking_mode == "contact"
        if contact_mode and (not isinstance(contact_anchors, Mapping) or set(contact_anchors) != set(Limb)):
            raise ValueError("Contact projection requires all four persistent limb anchors")
        for name in ("landing_position_limit_m", "landing_rotation_limit_rad",
                     "tracking_position_limit_m", "tracking_rotation_limit_rad"):
            _number(getattr(path_spec, name), name)
        pos_limit, rot_limit = path_spec.landing_position_limit_m, path_spec.landing_rotation_limit_rad
        if (pos_limit > min(.00025, path_spec.tracking_position_limit_m)
                or rot_limit > min(.001, path_spec.tracking_rotation_limit_rad)):
            raise ValueError("Final engineering envelope requires <=0.25 mm/0.001 rad within tracking bounds")
        issues = compiled_numerical_issues(model)
        if issues:
            raise ValueError("Invalid compiled numerics: " + ", ".join(issues))
        measured, previous = (np.asarray(pose, dtype=float).copy() for pose in (measured_qpos, q_ref))
        for pose in (measured, previous):
            if pose.shape != (model.nq,) or not np.isfinite(pose).all():
                raise ValueError("Supply complete finite model.nq measured and incoming reference poses")
            validate_reference_pose(model, pose)
        roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        joints = model.actuator_trnid[:, 0]
        if (len(roots) != 1 or not len(joints) or len(set(joints)) != len(joints)
                or any(int(kind) not in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE)
                       for kind in model.jnt_type)
                or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
                or np.any(joints < 0) or np.any(joints >= model.njnt)
                or np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE)):
            raise ValueError("Continuation requires one free root and distinct scalar hinge motors")
        qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        root_q = int(model.jnt_qposadr[roots[0]])
        root = slice(root_q, root_q + 7)
        velocity = np.asarray(qd_ref, dtype=float).copy()
        nonmotor = np.ones(model.nv, dtype=bool)
        nonmotor[vi] = False
        if (velocity.shape != (model.nv,) or not np.isfinite(velocity).all()
                or np.any(velocity[nonmotor] != 0.)
                or np.max(np.abs(velocity[vi]), initial=0.) > _REFERENCE_SPEED + 1e-10):
            raise ValueError("Incoming rates require finite model.nv history, bounded motors and zero nonmotor rates")
        acceleration = np.zeros(model.nv)
        if incoming_qdd_ref is not None:
            acceleration = np.asarray(incoming_qdd_ref, dtype=float).copy()
            if (acceleration.shape != (model.nv,) or not np.isfinite(acceleration).all()
                    or np.any(acceleration[nonmotor] != 0.)
                    or np.max(np.abs(acceleration[vi]), initial=0.) > _REFERENCE_ACCELERATION + 1e-10):
                raise ValueError("incoming_qdd_ref requires bounded finite model.nv motor acceleration and zero nonmotor values")
        duration = float(getattr(spec, phase + "_s"))
        ticks = round(duration / dt)
        motion_duration = (ticks - 1) * dt
        metadata.update(duration_s=duration, dt_s=float(dt), native_intervals=ticks,
            knot_count=ticks + 1, polynomial_duration_s=motion_duration, terminal_hold_intervals=1,
            initial_q_ref=tuple(previous), initial_qd_ref=tuple(velocity),
            initial_qdd_ref=None if incoming_qdd_ref is None else tuple(acceleration),
            initial_history_exact=True, incoming_acceleration_known=incoming_qdd_ref is not None,
            polynomial_initial_acceleration_assumption="supplied" if incoming_qdd_ref is not None else "zero construction choice; incoming acceleration UNKNOWN",
            raw_root_qpos=tuple(measured[root]), motor_qpos_indices=tuple(int(v) for v in qi),
            motor_dof_indices=tuple(int(v) for v in vi),
            limits={"speed_rad_s": _REFERENCE_SPEED, "acceleration_rad_s2": _REFERENCE_ACCELERATION},
            final_position_limit_m=pos_limit, final_rotation_limit_rad=rot_limit,
            max_speed_rad_s=float(np.max(np.abs(velocity[vi]), initial=0.)))
        allowed_pairs = tuple(allowed_pairs)
        metadata["allowed_pairs"] = allowed_pairs
        scratch = mujoco.MjData(model)
        scratch.eq_active[:] = False
        measured_frames = _frames_at(model, scratch, measured, tuple(Limb) if contact_mode else _FEET)
        if foot_anchors is None and phase == "alignment":
            foot_anchors = measured_frames
        if not isinstance(foot_anchors, Mapping) or set(foot_anchors) != set(_FEET):
            raise ValueError("Supply both once-admitted foot anchors with actual foot Limb keys")
        anchors = {}
        for foot, frame in foot_anchors.items():
            _frame(frame, "foot anchor")
            anchors[foot] = Frame(tuple(float(v) for v in frame.position), tuple(tuple(float(v) for v in row) for row in frame.rotation))
        if contact_mode:
            if any(contact_anchors[l] != anchors[l] for l in _FEET):
                raise ValueError("Persistent feet differ from the declared foot anchors")
            for hand in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
                _frame(contact_anchors[hand], "persistent hand anchor")
                anchors[hand] = contact_anchors[hand]
            metadata.update(contact_anchors=anchors, reference_backend="raw_root_constrained_motor_projection")
        targets = dict(anchors)
        if phase == "capture":
            if not isinstance(limb, Limb) or not (limb.is_foot or contact_mode and limb.is_hand):
                raise ValueError("Capture requires an actual foot Limb")
            _frame(target_frame, "canonical target_frame")
            targets[limb] = Frame(tuple(float(v) for v in target_frame.position),
                                  tuple(tuple(float(v) for v in row) for row in target_frame.rotation))
            stage = "capture_entry"
            distance = float(np.linalg.norm(np.asarray(measured_frames[limb].position) - target_frame.position))
            metadata["capture_entry"] = {"measured_canonical_site_error_m": distance,
                "physical_site_limit_m": .001, "physical_contact_verified": False,
                "reference_position_tube_m": path_spec.tracking_position_limit_m,
                "reference_rotation_tube_rad": path_spec.tracking_rotation_limit_rad,
                "strict_reference_normal_min_m": -.001}
            if distance > .001:
                raise ValueError("Measured capture entry is outside the original canonical 1 mm site gate")
        metadata.update(foot_anchors={l: f for l, f in anchors.items() if l.is_foot}, original_targets=targets)
        generation = previous.copy()
        generation[root] = measured[root]
        if phase == "capture":
            stage = "residual"
            incoming_frame = _frames_at(model, scratch, generation, targets)[limb]
            local = np.asarray(targets[limb].rotation).T @ (np.asarray(incoming_frame.position) - targets[limb].position)
            incoming_rotation = float(np.linalg.norm(_rotation_error(
                np.asarray(incoming_frame.rotation), np.asarray(targets[limb].rotation), limb.is_hand)))
            diagnostic = {"limb": limb.value, "incoming_position_m": float(np.linalg.norm(local)),
                          "incoming_normal_m": float(local[2]), "incoming_rotation_rad": incoming_rotation}
            if (np.linalg.norm(local) > path_spec.tracking_position_limit_m
                    or incoming_rotation > path_spec.tracking_rotation_limit_rad):
                raise ValueError("Incoming capture reference exceeds the explicit canonical capture tube")
            if limb.is_foot and local[2] <= -.001:
                raise ValueError("Capture reference goes below original target beyond the strict 1 mm allowance")
            diagnostic = {}
        stage = "ik"
        endpoint = generation.copy()
        for foot, target in targets.items():
            side = foot.value.lower().rsplit("_", 1)[0]
            names = (("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll") if foot.is_foot else
                     ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist"))
            leg_q = model.jnt_qposadr[[model.joint(f"{side}_{name}").id for name in names]]
            if not set(leg_q).issubset(set(qi)):
                raise ValueError("Both six-hinge legs must be motor-actuated")
            solution = (solve_foot_reference(model, endpoint, foot, target,
                tolerance=MEASURED_ROOT_IK_TOLERANCE, workspace=workspace) if foot.is_foot else
                solve_hand_reference(model, endpoint, foot, target, tolerance=MEASURED_ROOT_IK_TOLERANCE))
            metadata["ik"][foot.value] = {"iterations": int(solution.iterations),
                "position_error_m": float(solution.position_error), "rotation_error_rad": float(solution.orientation_error)}
            if not solution.converged:
                raise ValueError(f"{foot.value} endpoint IK: {solution.reason}")
            endpoint[leg_q] = np.asarray(solution.qpos)[leg_q]
        endpoint[root] = previous[root]
        delta = endpoint[qi] - previous[qi]
        v0, a0 = velocity[vi] * motion_duration, acceleration[vi] * motion_duration ** 2
        coefficients = np.array((previous[qi], v0, .5 * a0,
            10. * delta - 6. * v0 - 1.5 * a0,
            -15. * delta + 8. * v0 + 1.5 * a0,
            6. * delta - 3. * v0 - .5 * a0))
        if not np.isfinite(coefficients).all():
            raise ValueError("Quintic coefficients must remain finite")
        metadata["quintic_coefficients_motor"] = tuple(tuple(float(v) for v in row) for row in coefficients)
        metadata["polynomial_derivatives"] = {"initial_motor_velocity_rad_s": tuple(velocity[vi]),
            "initial_motor_acceleration_rad_s2": tuple(acceleration[vi]),
            "terminal_motor_velocity_rad_s": (0.,) * len(qi),
            "terminal_motor_acceleration_rad_s2": (0.,) * len(qi),
             "scope": "analytic quintic endpoint conditions only; NOT discrete qd_ref or an exact C2 history claim"}
        if contact_mode:
            from .single_hand import reach_frame
            initial_tasks = _frames_at(model, scratch, generation, targets)
            metadata.pop("quintic_coefficients_motor")
            metadata.pop("polynomial_derivatives")
            metadata.update(representation="world_task_curve", nominal_motor_guides_only=True,
                executable_motor_constraints_verified=False,
                world_task_interpolation="minimum jerk between fixed world frames; motor history is constrained online, never reset",
                rate_semantics="incoming executable history at index 0; later guide secants are NOT emitted reference rates")
        poses, rates, frames, residuals, records = [previous.copy()], [velocity.copy()], [], [], []
        stage = "reference"
        for index in range(ticks + 1):
            if index:
                desired = previous.copy()
                if index == ticks:
                    desired = poses[-1].copy()
                elif contact_mode:
                    desired = np.asarray(poses[-1]).copy()
                    desired[root] = measured[root]
                    for effector, target in targets.items():
                        frame = reach_frame(initial_tasks[effector], target, index * dt, motion_duration, 0.)
                        solution = (solve_foot_reference(model, desired, effector, frame,
                            tolerance=MEASURED_ROOT_IK_TOLERANCE, workspace=workspace) if effector.is_foot else
                            solve_hand_reference(model, desired, effector, frame, tolerance=MEASURED_ROOT_IK_TOLERANCE))
                        if not solution.converged:
                            raise ValueError(f"World contact task IK: {effector.value}: {solution.reason}")
                        desired = np.asarray(solution.qpos).copy()
                    desired[root] = previous[root]
                elif index == ticks - 1:
                    desired[qi] = endpoint[qi]
                else:
                    s = index / (ticks - 1)
                    desired[qi] = np.polynomial.polynomial.polyval(s, coefficients)
                if contact_mode:
                    shaped = desired.copy()
                    rate = np.zeros(model.nv)
                    rate[vi] = (desired[qi] - poses[-1][qi]) / dt
                else:
                    _, shaped, rate = foot_reference_goal(model, desired, poses[-1], rates[-1], dt)
                if not contact_mode and not np.array_equal(shaped, desired):
                    # The adapter may differ by roundoff, never by a clipped motor path.
                    if not np.allclose(shaped, desired, rtol=0, atol=1e-10):
                        raise ValueError("Hard adapter distorted the common joint polynomial")
                metadata["max_speed_rad_s"] = max(metadata["max_speed_rad_s"], float(np.max(np.abs(rate[vi]), initial=0.)))
                metadata["max_acceleration_rad_s2"] = max(metadata["max_acceleration_rad_s2"],
                    float(np.max(np.abs(rate[vi] - rates[-1][vi]), initial=0.) / dt))
                poses.append(shaped.copy())
                rates.append(rate.copy())
            raw_reference = poses[index].copy()
            raw_reference[root] = measured[root]
            task = _frames_at(model, scratch, raw_reference, targets)
            frames.append(task)
            residual = {}
            for foot, target in targets.items():
                local = np.asarray(target.rotation).T @ (np.asarray(task[foot].position) - target.position)
                residual[foot] = {"position_m": float(np.linalg.norm(local)),
                    "rotation_rad": float(np.linalg.norm(_rotation_error(np.asarray(task[foot].rotation), np.asarray(target.rotation), foot.is_hand))),
                    "normal_m": float(local[2]), "tangential_m": float(np.linalg.norm(local[:2])),
                    "position_offset_world_m": tuple(np.asarray(task[foot].position) - target.position)}
            residuals.append(residual)
            records.append({"index": index, "time_s": float(index * dt),
                "phase": "incoming" if index == 0 else "terminal_hold" if index == ticks else phase})
        stage = "terminal_stop"
        if not np.array_equal(poses[-1], poses[-2]) or np.any(rates[-1] != 0.):
            raise ValueError("Final budgeted native hold must stop the complete reference exactly")
        metadata.update(endpoint_stop_checked=True, endpoint_status="STOPPED_REFERENCE")
        if contact_mode:
            metadata.update(endpoint_status="STOPPED_NOMINAL_GUIDE", online_stop_required=True)
        stage = "residual"
        envelopes = [{} for _ in poses]
        for foot in targets:
            initial = residuals[0][foot]
            budget = {"position_m": max(pos_limit, initial["position_m"]),
                "rotation_rad": max(rot_limit, initial["rotation_rad"]),
                "normal_m": max(pos_limit, abs(initial["normal_m"])),
                "tangential_m": max(pos_limit, initial["tangential_m"])}
            if phase == "capture" and foot == limb and (
                    budget["position_m"] > path_spec.tracking_position_limit_m
                    or budget["rotation_rad"] > path_spec.tracking_rotation_limit_rad):
                diagnostic = {"limb": foot.value, "initial_reference_residual": initial}
                raise ValueError("Incoming capture reference exceeds the explicit canonical capture tube")
            for index, row in enumerate(residuals):
                diagnostic = {"limb": foot.value, "residual": row[foot], "initial_budget": budget}
                for key, limit in budget.items():
                    if abs(row[foot][key]) > limit + 1e-12:
                        raise ValueError(f"{foot.value} polynomial FK leaves the initial anchored {key} envelope")
                if phase == "capture" and foot == limb and foot.is_foot and row[foot]["normal_m"] <= -.001:
                    raise ValueError("Capture reference goes below original target beyond the strict 1 mm allowance")
            if (residuals[-1][foot]["position_m"] > pos_limit
                    or residuals[-1][foot]["rotation_rad"] > rot_limit):
                index = ticks
                raise ValueError(f"{foot.value} endpoint misses the ordinary final engineering envelope")
            values = [[row[foot][key] for key in ("position_m", "rotation_rad", "normal_m", "tangential_m")]
                      for row in residuals]
            nominal, total, reserve = _continuation_bounds(values, (pos_limit, rot_limit, pos_limit, pos_limit), phase)
            for index, remaining in enumerate(total):
                envelopes[index][foot] = {"position_limit_m": float(remaining[0]),
                    "rotation_limit_rad": float(remaining[1]),
                    "normal_limit_m": float(remaining[2]), "tangential_limit_m": float(remaining[3]),
                    "anchor": targets[foot], "scope": "fixed-target reference error only; physical gates unchanged"}
                if phase == "alignment":
                    envelopes[index][foot].update(nominal_bounds=tuple(float(v) for v in nominal[index]),
                        position_tracking_reserve_m=float(min(reserve[0], reserve[2], reserve[3])),
                        rotation_tracking_reserve_rad=float(reserve[1]),
                        composition="nominal suffix bound + bounded task tracking error; terminal limits unchanged")
        metadata["initial_reference_residuals"] = residuals[0]
        metadata["endpoint_reference_residuals"] = residuals[-1]
        diagnostic = {}
        stage, index = "geometry", None
        actual_report = inspect_pose_geometry(model, measured, allowed_pairs, clearance_m=clearance_m)
        metadata["actual_geometry"] = actual_report.to_dict()
        if not actual_report.feasible:
            raise ValueError("Actual pose geometry: " + actual_report.reason)
        geometry = {"assessments": 0, "subdivisions": 0, "segments_checked": 0,
                    "minimum_robust_clearance_m": None, "clearance_m": float(clearance_m),
                    "numeric_uncertainty_m": float(spec.numeric_uncertainty_m),
                    "conditional_only": True, "native_reference_knots_checked": 0}
        metadata["geometry"] = geometry

        def check_segment(start, end):
            pending = [(start, end, 0)]
            while pending:
                a, b, depth = pending.pop()
                if geometry["assessments"] >= 4 * _MAX_KNOTS:
                    raise ValueError("Conditional geometry assessment budget exhausted")
                report = assess_segment_clearance_envelope(model, a, b, allowed_pairs,
                    clearance_m=clearance_m, root_translation_error_m=0., root_rotation_error_rad=0.,
                    hinge_error_bounds_rad=0., numeric_uncertainty_m=spec.numeric_uncertainty_m)
                geometry["assessments"] += 1
                if report.feasible:
                    geometry["segments_checked"] += 1
                    minimum = report.minimum_robust_clearance_m
                    if minimum is not None:
                        old = geometry["minimum_robust_clearance_m"]
                        geometry["minimum_robust_clearance_m"] = minimum if old is None else min(old, minimum)
                    continue
                if (depth < 12 and report.classification == "INSUFFICIENT_ROBUST_CLEARANCE"
                        and all(row.feasible for row in report.nominal_results)):
                    # All segments here have the same raw root. Splitting hinges
                    # preserves the assessed linear interpolant, NOT the quintic.
                    middle = (a + b) * .5
                    middle[root] = a[root]
                    geometry["subdivisions"] += 1
                    pending.extend(((middle, b, depth + 1), (a, middle, depth + 1)))
                    continue
                diagnostic.update(geometry=report.to_dict(), subdivision_depth=depth)
                raise ValueError("Conditional linear-segment geometry: " + report.reason)

        prior = measured.copy()
        for index, pose in enumerate(poses):
            raw_reference = pose.copy()
            raw_reference[root] = measured[root]
            check_segment(prior, raw_reference)
            geometry["native_reference_knots_checked"] += 1
            prior = raw_reference
        metadata["geometry_checked"] = True
        return ReferenceContinuationPlan(True, "REFERENCE_CONTINUATION_FEASIBLE",
            "Full native-grid motor/task continuation and conditional linear geometry validated; not native admission",
            poses, rates, frames, envelopes, residuals, records, None, metadata)
    except (ValueError, TypeError, KeyError, OverflowError, ImportError, np.linalg.LinAlgError) as error:
        failure = {"stage": stage, "index": index, "reason": str(error),
                   **diagnostic, **getattr(error, "metadata", {})}
        metadata["endpoint_status"] = "REJECTED"
        return ReferenceContinuationPlan(False, "REFERENCE_CONTINUATION_INFEASIBLE", str(error),
                                         (), (), (), (), (), (), failure, metadata)
