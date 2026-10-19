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
from .contact_ik import FootReferenceWorkspace, solve_foot_reference
from .runtime import compiled_numerical_issues, validate_reference_pose
from .schema import Limb
from .single_hand import (_REFERENCE_ACCELERATION, _REFERENCE_SPEED,
                          _shape_reference, minimum_jerk, reach_frame)

_MAX_PATH_SAMPLES = 20000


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

    def validate(self, dt):
        _number(dt, "dt", positive=True)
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


def assess_foot_path_support(plan, checker, max_samples=64):
    """Bounded static estimates on full poses, never applied-force evidence.

    checker(pose) uses the caller's allocation scope, observed stance points and
    frozen current capacities. Its estimate must include root_balance_residual;
    optional motor_utilization_max and hand_capacity_margins_N are summarized.
    Both sides of every phase join and all endpoints are mandatory. Remaining
    samples are evenly distributed. No force estimates or callback state escape.
    """
    if not isinstance(plan, FootPathPlan) or not callable(checker):
        raise ValueError("Require a FootPathPlan and a callable support checker")
    if isinstance(max_samples, bool) or not isinstance(max_samples, Integral) or not 1 <= max_samples <= 64:
        raise ValueError("max_samples must be an integer from 1 through 64")
    rows, mandatory = [], set()
    if "initial_reference_qpos" in plan.metadata:
        rows.append(("initial", 0, tuple(plan.metadata["initial_reference_qpos"])))
        mandatory.add(0)
    for phase in ("bridge", "lift", "reach"):
        poses = getattr(plan, phase + "_qpos")
        if poses:
            mandatory.update((len(rows), len(rows) + len(poses) - 1))
            rows.extend((phase, index, pose) for index, pose in enumerate(poses))
    report = {"feasible": False, "classification": "SUPPORT_PATH_UNRESOLVED",
              "reason": "Support path has not been assessed", "max_samples": int(max_samples),
              "total_poses": len(rows), "samples_checked": 0, "selected_indices": (), "failure": None,
              "root_balance_residual_max": None, "motor_utilization_max": None,
              "hand_capacity_margins_min_N": {}, "allocation_modes": (),
              "continuous_certified": False, "native_execution": False,
              "future_fatigue_verified": False, "dynamic_feedback_verified": False,
              "scope": "bounded sampled quasi-static estimates with frozen current capacities; "
                       "future fatigue and dynamic feedback UNVERIFIED; not global physical infeasibility"}
    if not plan.feasible or not rows or len(mandatory) > max_samples:
        report["reason"] = ("Require an admitted nonempty local reference path" if not plan.feasible or not rows
                            else "Sample budget cannot cover all phase endpoints and joins")
        report["failure"] = {"phase": "sampling", "path_index": None, "phase_index": None,
                             "reason": report["reason"]}
        return _freeze(report)
    remaining = [index for index in range(len(rows)) if index not in mandatory]
    count = min(int(max_samples), len(rows)) - len(mandatory)
    selected = sorted(mandatory | {remaining[index] for index in
                                  np.linspace(0, len(remaining) - 1, count, dtype=int)})
    report["selected_indices"] = tuple(selected)
    modes = set()
    for index in selected:
        phase, phase_index, pose = rows[index]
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
                  reason="Selected static support estimates passed under frozen current bounds; "
                         "unsampled poses, future fatigue and dynamic feedback remain UNVERIFIED")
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
    validate_reference_pose(model, wanted)
    rate = (wanted[qi] - previous[qi]) / dt
    acceleration = _REFERENCE_ACCELERATION * dt
    if (np.max(np.abs(rate), initial=0.) > _REFERENCE_SPEED + 1e-10
            or np.max(np.abs(rate - previous_velocity[vi]), initial=0.) > acceleration + 1e-10):
        raise ValueError("Planned reference exceeds fixed 0.5 rad/s or 2 rad/s^2 bounds")
    ticks = np.maximum(1., np.ceil(np.abs(rate) / acceleration))
    distance = dt * (ticks * np.abs(rate) - acceleration * ticks * (ticks - 1.) / 2.)
    goal = wanted.copy()
    goal[qi] = previous[qi] + np.sign(rate) * distance
    validate_reference_pose(model, goal)
    shaped, velocity = _shape_reference(model, goal, previous, previous_velocity, dt)
    if not np.allclose(shaped[qi], wanted[qi], rtol=0, atol=1e-10):
        raise ValueError("Hard reference shaper would distort the planned common-clock path")
    return goal, shaped, velocity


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
    metadata = {"scope": "sampled scratch geometry and motor references only; no native validation",
                "native_execution": False, "root_adopted": False, "phase": phase,
                "continuous_certified": False,
                "timing_source": "FootPathSpec; legacy FootRequest flight scalars are not used",
                "automatic_retiming": False, "dt_s": float(dt),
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

    try:
        check_source(start, 0, "initial", 0)
        workspace = FootReferenceWorkspace(model)
        solution = solve_foot_reference(model, start, limb, bridge_target, workspace=workspace)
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
                solution = solve_foot_reference(model, current, limb, frame, workspace=workspace)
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
        metadata["failed_stage"] = "source_clearance" if metadata["source_reentry_failure"] is not None else stage
        return finish(False, f"{stage}: {error}. Local path failure is not global physical infeasibility")
