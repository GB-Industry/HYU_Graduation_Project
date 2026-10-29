"""Opt-in timed foot references on disposable data, never native admission.

The declared clock drives position and orientation independently. IK samples
must already respect the maintained motor rate limits; clipping individual
hinges is not a path planner. All poses retain the supplied measured root only
as scratch metadata. No model, live data, contact owner or clock is modified.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import math
from numbers import Integral, Real
from types import MappingProxyType
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from .contact_geometry import Frame
from .contact_ik import FootReferenceWorkspace, _rotation_error, solve_foot_reference
from .runtime import compiled_numerical_issues, validate_reference_pose
from .schema import Limb
from .single_hand import (_REFERENCE_ACCELERATION, _REFERENCE_SPEED,
                          _shape_reference, minimum_jerk, reach_frame)

if TYPE_CHECKING:
    from .contact_reference import ReferenceContinuationPlan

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

    coordinated is opt-in. Governor speed/acceleration norms are world linear
    and angular secant bounds, not joint-feasibility promises. governor_lag_*
    bounds generation-root pose lag, never a delayed path clock. tracking_*
    bounds raw-root reference FK error against the original timed world knot;
    landing_* also applies to fixed stance anchors at every tick. Neither is an
    achieved-error certificate. No duration or native capture gate is relaxed.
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
    governor_response_s: float = .1
    governor_lag_m: float = .002
    governor_lag_rad: float = .01
    governor_speed_m_s: float = .05
    governor_speed_rad_s: float = .25
    governor_acceleration_m_s2: float = .1
    governor_acceleration_rad_s2: float = .5
    tracking_position_limit_m: float = .002
    tracking_rotation_limit_rad: float = .01
    landing_position_limit_m: float = .00025
    landing_rotation_limit_rad: float = .001

    def validate(self, dt):
        _number(dt, "dt", positive=True)
        if not isinstance(self.tracking_mode, str) or self.tracking_mode not in ("nominal", "measured_root", "coordinated", "contact"):
            raise ValueError("tracking_mode must be nominal, measured_root, coordinated or contact")
        if not isinstance(self.support_coverage, str) or self.support_coverage not in ("sampled", "all"):
            raise ValueError("support_coverage must be sampled or all")
        _number(self.root_translation_limit_m, "root_translation_limit_m")
        _number(self.root_rotation_limit_rad, "root_rotation_limit_rad")
        for name in ("governor_response_s", "governor_lag_m", "governor_lag_rad", "governor_speed_m_s",
                     "governor_speed_rad_s", "governor_acceleration_m_s2", "governor_acceleration_rad_s2",
                     "tracking_position_limit_m", "tracking_rotation_limit_rad", "landing_position_limit_m",
                     "landing_rotation_limit_rad"):
            _number(getattr(self, name), name, positive=name == "governor_response_s")
        if self.tracking_mode in ("coordinated", "contact") and (
                self.landing_position_limit_m > min(.0005, self.tracking_position_limit_m)
                or self.landing_rotation_limit_rad > min(.001, self.tracking_rotation_limit_rad)):
            raise ValueError("Coordinated landing/stance residuals require <=0.5 mm and <=0.001 rad, within tracking bounds")
        if self.tracking_mode == "contact" and (
                self.landing_position_limit_m > .00025 or self.landing_rotation_limit_rad > .001
                or self.tracking_position_limit_m > .002 or self.tracking_rotation_limit_rad > .01
                or self.root_translation_limit_m > .02 or self.root_rotation_limit_rad > .05
                or self.clearance_margin_m < .001):
            raise ValueError("Contact mode preserves the original task, root correction and 1 mm clearance bounds")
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


@dataclass(frozen=True)
class SourceDepartureState:
    """Phase-owner release declaration and bounded reference cursor, NOT evidence.

    Construct with initialize_source_departure after the owner verifies actual
    release. A static driver may declare an analytical release boundary, but must
    not describe that as native contact/force evidence. The source remains an
    unintended pair and its continuous physical separation is NOT certified.
    """

    limb: Limb
    source_pair: tuple[str, str]
    plan: FootPathPlan
    bridge_start_time_s: float
    release_time_s: float
    reference_index: int
    reference_gap_high_water_m: float
    samples_checked: int = 0
    below_margin_samples: int = 0
    minimum_actual_gap_m: float | None = None
    minimum_reference_gap_m: float | None = None
    pending_samples: int = 0
    last_target_time_s: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "source_pair", tuple(self.source_pair))
        if (not isinstance(self.limb, Limb) or not self.limb.is_foot
                or not isinstance(self.plan, FootPathPlan) or not self.plan.feasible
                or not isinstance(self.plan.metadata, Mapping)
                or not isinstance(self.plan.metadata.get("source_departure"), Mapping)):
            raise ValueError("Departure descriptor requires its admitted opt-in foot bridge")
        info = self.plan.metadata["source_departure"]
        if (self.source_pair != tuple(info["source_pair"]) or info["limb"] != self.limb.value
                or not 0. < info["numeric_uncertainty_m"] <= 1e-6
                or self.plan.metadata["durations_s"]["bridge"] != info["path_spec"]["bridge_s"]):
            raise ValueError("Departure pair and numeric allowance are bound to the original source bridge")
        for name in ("bridge_start_time_s", "release_time_s"):
            _number(getattr(self, name), name)
        _number(self.plan.metadata["durations_s"]["bridge"], "departure bridge duration", positive=True)
        for name in ("reference_gap_high_water_m", "minimum_actual_gap_m", "minimum_reference_gap_m"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)):
                raise ValueError("Departure gap history requires finite scalar values")
        for name in ("reference_index", "samples_checked", "below_margin_samples", "pending_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 2 * len(self.plan.bridge_qpos):
                raise ValueError("Departure counters must be bounded nonnegative native-grid indices")
        if (self.reference_index > len(self.plan.bridge_qpos) or self.below_margin_samples > self.samples_checked
                or self.pending_samples > self.samples_checked):
            raise ValueError("Departure counters differ from the bounded accepted history")
        if self.last_target_time_s is not None:
            _number(self.last_target_time_s, "departure last_target_time_s")

    @property
    def deadline_time_s(self):
        return self.bridge_start_time_s + self.plan.metadata["durations_s"]["bridge"]


def _source_pair_gap(model, pose, pair, scratch=None):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (model.nq,):
        raise ValueError("Source departure requires a complete model.nq pose")
    validate_reference_pose(model, pose)
    scratch = mujoco.MjData(model) if scratch is None else scratch
    scratch.qpos[:] = pose
    scratch.eq_active[:] = False
    mujoco.mj_kinematics(model, scratch)
    a, b = (model.geom(name).id for name in pair)
    cap = max(1., float(np.linalg.norm(scratch.geom_xpos[a] - scratch.geom_xpos[b])
                        + model.geom_rbound[a] + model.geom_rbound[b] + .001))
    gap = float(mujoco.mj_geomDistance(model, scratch, a, b, cap, None))
    if not math.isfinite(gap) or gap >= cap or any(w.number for w in scratch.warning):
        raise ValueError("Full-shoe source distance is nonfinite, query-capped or warned")
    return gap


def initialize_source_departure(model, measured_qpos, q_ref, limb, plan, *, bridge_start_time_s,
                                release_time_s, reference_index=0, time_s=None):
    """Bind an owner-declared release to one opt-in flight bridge, on scratch only.

    The owner must FIRST reject any actual source contact/recontact or force. This
    function cannot verify that precondition. No deadline, pair or tolerance may
    be widened independently of the immutable plan. The deadline is bridge end,
    not release time plus a fresh bridge duration.
    """
    if (not isinstance(plan, FootPathPlan) or not plan.feasible or not isinstance(plan.metadata, Mapping)
            or not isinstance(limb, Limb) or not limb.is_foot):
        raise ValueError("Require an admitted opt-in flight plan and actual foot Limb")
    info = plan.metadata.get("source_departure")
    if (not isinstance(info, Mapping) or info.get("limb") != limb.value
            or plan.metadata.get("phase") != "flight"
            or plan.metadata.get("dt_s") != float(model.opt.timestep)):
        raise ValueError("Source departure requires its opt-in, limb/native-grid-bound flight plan")
    _number(bridge_start_time_s, "bridge_start_time_s")
    _number(release_time_s, "release_time_s")
    count, dt = len(plan.bridge_qpos), plan.metadata["dt_s"]
    duration = count * dt
    time_s = bridge_start_time_s + reference_index * dt if time_s is None else time_s
    _number(time_s, "source departure time_s")
    if (isinstance(reference_index, bool) or not isinstance(reference_index, Integral)
            or not 0 <= reference_index < count <= _MAX_PATH_SAMPLES
            or len(plan.bridge_frames) != count
            or not math.isclose(count * dt, plan.metadata["durations_s"]["bridge"], rel_tol=0, abs_tol=1e-10)
            or release_time_s > time_s + 1e-10
            or time_s < bridge_start_time_s - duration - 1e-10
            or time_s > bridge_start_time_s + reference_index * dt + 1e-10
            or reference_index != 0 and not math.isclose(time_s, bridge_start_time_s + reference_index * dt,
                                                        rel_tol=0, abs_tol=1e-9)):
        raise ValueError("Release/cursor must precede the next native bridge knot, without extending bridge end")
    pair = tuple(info["source_pair"])
    shoe = f"{limb.value.lower()}_geom"
    if len(pair) != 2 or pair[0] != shoe or not pair[1].startswith("geom_"):
        raise ValueError("Departure is restricted to the bound moving shoe and its original source HOLD")
    if model.body_weldid[int(model.geom(pair[1]).bodyid[0])] != 0:
        raise ValueError("Departure source must be world-fixed")
    uncertainty = info["numeric_uncertainty_m"]
    if not 0. < uncertainty <= 1e-6:
        raise ValueError("Departure cannot widen the original 1 um numerical allowance")
    initial = np.asarray(plan.metadata["initial_reference_qpos"])
    joints = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    velocity = np.asarray(plan.metadata["initial_motor_velocity_rad_s"])
    if velocity.shape != (len(vi),):
        raise ValueError("Departure plan requires its complete incoming motor rates")
    delta, vt = np.asarray(plan.bridge_qpos[-1])[qi] - initial[qi], velocity * duration
    scratch = mujoco.MjData(model)
    gaps = [_source_pair_gap(model, initial, pair, scratch)]
    for index, pose in enumerate(plan.bridge_qpos, 1):
        if info.get("representation") == "world_task_curve":
            scratch.qpos[:] = pose
            mujoco.mj_kinematics(model, scratch)
            task = plan.bridge_frames[index - 1]
            if (np.linalg.norm(scratch.site(limb.value.lower() + "_site").xpos - task.position) > 1e-10
                    or np.linalg.norm(_rotation_error(scratch.geom(limb.value.lower() + "_geom").xmat.reshape(3, 3),
                        np.asarray(task.rotation), False)) > 1e-10):
                raise ValueError("Departure guide differs from the bound world-task curve")
        else:
            s = index / count
            wanted = (initial[qi] + vt * s + (10 * delta - 6 * vt) * s ** 3
                      + (-15 * delta + 8 * vt) * s ** 4 + (6 * delta - 3 * vt) * s ** 5)
            if not np.allclose(np.asarray(pose)[qi], wanted, rtol=0, atol=1e-10):
                raise ValueError("Departure knots differ from the requested incoming-history joint quintic")
        gaps.append(_source_pair_gap(model, pose, pair, scratch))
    if (not -.001 < gaps[0] <= .001 or len(info["reference_gaps_m"]) != count + 1
            or not np.allclose(gaps, info["reference_gaps_m"], rtol=0, atol=1e-12)
            or np.any(np.asarray(gaps) < np.maximum.accumulate(gaps) - uncertainty)
            or gaps[-1] < max(.001, info["path_spec"]["clearance_margin_m"])):
        raise ValueError("Departure bridge must have bound monotone full-shoe FK gaps and end beyond 1 mm")
    actual_gap = _source_pair_gap(model, measured_qpos, pair, scratch)
    raw_reference = np.asarray(measured_qpos, dtype=float).copy()
    reference = np.asarray(q_ref, dtype=float)
    if reference.shape != (model.nq,):
        raise ValueError("Departure handoff requires complete incoming motor references")
    validate_reference_pose(model, reference)
    raw_reference[qi] = reference[qi]
    reference_gap = _source_pair_gap(model, raw_reference, pair, scratch)
    if min(actual_gap, reference_gap) < -uncertainty:
        raise ValueError("Declared release has penetrating actual/reference source geometry beyond numeric allowance")
    return SourceDepartureState(limb, pair, plan, float(bridge_start_time_s), float(release_time_s),
                                int(reference_index), reference_gap)


def _departure_pose_report(report, pair, uncertainty):
    """Remove ONLY this pair's sub-margin violation, never an unresolved query."""
    if report.classification == "UNCERTIFIED":
        return report
    retained = tuple(v for v in report.violations if not (
        frozenset(v.geoms) == frozenset(pair) and not v.intended
        and v.classification in ("CLEARANCE_VIOLATION", "PENETRATION")
        and v.distance_m is not None and v.distance_m >= -uncertainty))
    return replace(report, feasible=not retained, violations=retained,
        classification=retained[0].classification if retained else "DEPARTURE_CORRIDOR_UNCERTIFIED",
        reason="Other pairs retain their original geometry gates; source is independently zero-gap checked, NOT intended support")


def assess_source_departure_geometry(model, measured_qpos, reference_qpos, nominal_pose, *, dt, spec,
                                      source_departure, time_s, allowed_pairs=(), previous_reference_qpos=None,
                                      geometry_details=True, actual_only=False):
    """Partial interval admission, NOT continuous whole-body/source clearance.

    No pair is added to allowed_pairs. Only the bound shoe/source pair can use
    the temporary zero-gap boundary. Its full-speed interval bound remains in
    inventory, explicitly UNCERTIFIED; every OTHER unintended pair must still
    pass the unchanged full-speed 1 mm interval bound. Native contact/recontact
    guards belong to the owner and must execute before this scratch-only query.
    geometry_details=False summarizes admitted interval results, never rejected
    ones, without omitting any pair assessment.
    """
    from .geometry_preflight import assess_interval_clearance, inspect_pose_geometry

    departure = source_departure
    if not isinstance(geometry_details, bool) or type(actual_only) is not bool:
        raise ValueError("geometry_details must be boolean")
    if not isinstance(departure, SourceDepartureState) or not isinstance(spec, FootPathSpec):
        raise ValueError("Require a source-departure descriptor and its bound FootPathSpec")
    spec.validate(dt)
    info = departure.plan.metadata["source_departure"]
    index = departure.reference_index + 1
    _number(time_s, "source departure time_s")
    allowed_pairs = tuple(allowed_pairs)
    pending = time_s + dt <= departure.bridge_start_time_s + 1e-9 and departure.reference_index == 0
    if (info["limb"] != departure.limb.value or tuple(info["source_pair"]) != departure.source_pair
            or info["path_spec"] != asdict(spec) or departure.plan.metadata["dt_s"] != dt
            or dt != float(model.opt.timestep) or not 1 <= index <= len(departure.plan.bridge_qpos)
            or not pending and not math.isclose(time_s, departure.bridge_start_time_s + (index - 1) * dt,
                                                rel_tol=0, abs_tol=1e-9)
            or departure.last_target_time_s is not None and not math.isclose(time_s, departure.last_target_time_s,
                                                                            rel_tol=0, abs_tol=1e-9)
            or pending and time_s < departure.bridge_start_time_s - departure.plan.metadata["durations_s"]["bridge"] - 1e-9
            or departure.samples_checked >= 2 * len(departure.plan.bridge_qpos)
            or departure.release_time_s > time_s + 1e-10
            or time_s + dt > departure.deadline_time_s + 1e-9
            or not pending and not np.array_equal(nominal_pose, departure.plan.bridge_qpos[index - 1])):
        raise ValueError("Departure pair/parameters/clock must follow the next bound bridge knot before its fixed deadline")
    if any(frozenset(pair) == frozenset(departure.source_pair) for pair in allowed_pairs):
        raise ValueError("Released source pair must NOT be intended or allowed contact")
    uncertainty = info["numeric_uncertainty_m"]
    deadline_clearance = max(.001, spec.clearance_margin_m)
    scratch = mujoco.MjData(model)
    actual_gap = _source_pair_gap(model, measured_qpos, departure.source_pair, scratch)
    reference_gap = _source_pair_gap(model, reference_qpos, departure.source_pair, scratch)
    midpoint_gap = None
    if previous_reference_qpos is not None:
        previous = np.asarray(previous_reference_qpos, dtype=float)
        _source_pair_gap(model, previous, departure.source_pair, scratch)
        tangent = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, tangent, 1., previous, np.asarray(reference_qpos, dtype=float))
        midpoint = previous.copy()
        mujoco.mj_integratePos(model, midpoint, tangent, .5)
        midpoint_gap = _source_pair_gap(model, midpoint, departure.source_pair, scratch)
    diagnostic = {"classification": "DEPARTURE_CORRIDOR_UNCERTIFIED", "intended": False,
        "source_pair": departure.source_pair, "reference_index": 0 if pending else index,
        "phase": "UNLOAD_TAIL" if pending else "BRIDGE",
        "release_time_s": departure.release_time_s, "deadline_time_s": departure.deadline_time_s,
        "actual_gap_m": actual_gap, "reference_gap_m": reference_gap,
        "reference_midpoint_gap_m": midpoint_gap,
        "nominal_bridge_gap_m": info["reference_gaps_m"][0 if pending else index],
        "boundary_limit_m": 0., "required_clearance_at_deadline_m": deadline_clearance,
        "numeric_uncertainty_m": uncertainty,
        "actual_nonpenetration_residual_m": actual_gap + uncertainty,
        "reference_nonpenetration_residual_m": reference_gap + uncertainty,
        "reference_progress_residual_m": reference_gap - departure.reference_gap_high_water_m + uncertainty,
        "midpoint_progress_residual_m": (midpoint_gap - max(0., departure.reference_gap_high_water_m) + uncertainty
                                         if midpoint_gap is not None else None),
        "native_release_verified": False, "physical_continuous_certified": False,
        "reference_scope": "bound joint-quintic FK knots/midpoints and accepted-knot gap progress; NOT continuous physical proof",
        "owner_precondition": "phase owner verifies release and rejects ANY actual source contact/recontact before sampling",
        "guarantee_scope": "OTHER unintended pairs only: conditional full-speed interval separation; source is native-guarded and UNCERTIFIED"}
    reason = None
    # Near-zero geometry can round to zero; retain the fixed allowance and cumulative high-water budget.
    if actual_gap < -uncertainty:
        reason = "Actual released source geometry penetrates beyond original numeric allowance"
    elif not actual_only and (reference_gap < -uncertainty or reference_gap < departure.reference_gap_high_water_m - uncertainty):
        reason = "Released source reference must stay within the original numeric allowance and nondecreasing gap budget"
    elif midpoint_gap is not None and (midpoint_gap < max(0., departure.reference_gap_high_water_m) - uncertainty
                                      or reference_gap < midpoint_gap - uncertainty):
        reason = "Released source reference midpoint violates zero-gap/nondecreasing progress"
    elif not actual_only and not pending and index == len(departure.plan.bridge_qpos) and reference_gap < deadline_clearance:
        reason = "Source reference misses the fixed bridge-end 1 mm clearance deadline"
    if actual_only:
        diagnostic["reference_scope"] = "Actual pre-command boundary only; completed native endpoint owns deadline clearance; no prospective motor-reference claim"
    result = {"feasible": False, "reason": reason, "source_departure": diagnostic, "next_state": departure}
    if not geometry_details:
        result["geometry_details"] = True
    if reason is not None:
        return _freeze(result)
    same_pose = np.array_equal(measured_qpos, reference_qpos)
    candidate = None
    for retain_contributions in (geometry_details, True):
        interval = assess_interval_clearance(model, measured_qpos, dt, allowed_pairs,
            root_linear_speed_m_s=.10, root_angular_speed_rad_s=.50, hinge_speed_rad_s=1.,
            clearance_m=spec.clearance_margin_m, retain_contributions=retain_contributions)
        actual = _departure_pose_report(interval.nominal_result, departure.source_pair, uncertainty)
        if same_pose:
            candidate = actual
        elif candidate is None:
            candidate = _departure_pose_report(inspect_pose_geometry(model, reference_qpos, allowed_pairs,
                clearance_m=spec.clearance_margin_m), departure.source_pair, uncertainty)
        source_rows = [row for row in interval.pair_inventory if frozenset(row.geoms) == frozenset(departure.source_pair)]
        if len(source_rows) != 1 or source_rows[0].intended or interval.classification == "UNCERTIFIED":
            if not retain_contributions:
                continue
            result.update(reason="Departure source must remain a resolved, retained unintended interval pair",
                actual_geometry=actual.to_dict(), candidate_geometry=candidate.to_dict(), geometry=interval.to_dict())
            return _freeze(result)
        others = [row for row in interval.pair_inventory if row is not source_rows[0]]
        admitted = actual.feasible and candidate.feasible and all(
            row.intended or row.classification == "CONDITIONALLY_CLEAR" for row in others)
        # Raw source interval failure is expected; expand diagnostics only on a scoped rejection.
        if admitted or retain_contributions:
            break
    diagnostic.update(original_source_interval_classification=source_rows[0].classification,
                      source_interval_lower_bound_m=source_rows[0].projected_lower_bound_m)
    source_row = replace(source_rows[0], classification="DEPARTURE_CORRIDOR_UNCERTIFIED")
    limited = [row for row in others if not row.intended and row.projected_lower_bound_m is not None]
    worst = min(limited, key=lambda row: row.projected_lower_bound_m, default=None)
    scope = diagnostic["guarantee_scope"]
    interval = replace(interval, feasible=bool(admitted),
        classification="DEPARTURE_CORRIDOR_UNCERTIFIED" if admitted else interval.classification,
        reason=scope if admitted else "Other-pair geometry/interval clearance rejected; source exception cannot cover it",
        nominal_result=actual,
        pair_inventory=tuple(source_row if row is source_rows[0] else row for row in interval.pair_inventory),
        minimum_interval_clearance_m=worst.projected_lower_bound_m if worst is not None else None,
        worst_pair=worst.geoms if worst is not None else None,
        assumptions=tuple(value for value in interval.assumptions if not value.startswith("Whole-body guarantee")) + (scope,),
        conditional_interval_separation=False, guarantee_scope=scope)
    diagnostic.update(samples_checked=departure.samples_checked + int(admitted),
                      below_margin_samples=departure.below_margin_samples + int(admitted and actual_gap < .001),
                      endpoint_deadline_check_required=not pending and index == len(departure.plan.bridge_qpos))
    next_state = departure
    if admitted:
        next_state = replace(departure, reference_index=0 if pending else index,
            reference_gap_high_water_m=max(reference_gap, departure.reference_gap_high_water_m),
            samples_checked=diagnostic["samples_checked"], below_margin_samples=diagnostic["below_margin_samples"],
            pending_samples=departure.pending_samples + int(pending), last_target_time_s=float(time_s + dt),
            minimum_actual_gap_m=min(actual_gap, departure.minimum_actual_gap_m)
                if departure.minimum_actual_gap_m is not None else actual_gap,
            minimum_reference_gap_m=min(reference_gap, departure.minimum_reference_gap_m)
                if departure.minimum_reference_gap_m is not None else reference_gap)
    result.update(feasible=bool(admitted), reason=scope if admitted else "Other-pair geometry/interval clearance rejected",
        actual_geometry=actual.to_dict(), candidate_geometry=candidate.to_dict(),
        geometry=interval.to_dict() if geometry_details or not admitted else interval.to_summary(),
        next_state=next_state)
    if not geometry_details:
        result["geometry_details"] = not admitted
    return _freeze(result)


def check_source_departure_endpoint(model, measured_qpos, source_departure, *, time_s):
    """Measured FK boundary check only; native source-contact guards still run first."""
    if not isinstance(source_departure, SourceDepartureState):
        raise ValueError("Require the accepted source-departure descriptor")
    _number(time_s, "source departure endpoint time_s")
    uncertainty = source_departure.plan.metadata["source_departure"]["numeric_uncertainty_m"]
    gap = _source_pair_gap(model, measured_qpos, source_departure.source_pair)
    at_deadline = time_s >= source_departure.deadline_time_s - 1e-9
    minimum = (max(.001, source_departure.plan.metadata["source_departure"]["path_spec"]["clearance_margin_m"])
               if at_deadline else -uncertainty)
    return _freeze({"feasible": gap >= minimum, "source_pair": source_departure.source_pair,
        "actual_gap_m": gap, "minimum_gap_m": minimum, "gap_residual_m": gap - minimum,
        "time_s": float(time_s), "at_deadline": at_deadline, "native_contact_verified": False,
        "physical_continuous_certified": False})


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


class FootReferenceMotorError(ValueError):
    """Hard motor rejection, with the actual limiting joint and discrete rates."""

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
                         "incoming_rate_rad_s": float(previous_velocity[v]),
                         "rate_rad_s": float((wanted[q] - previous[q]) / dt),
                         "acceleration_rad_s2": float(((wanted[q] - previous[q]) / dt - previous_velocity[v]) / dt)}) from error
            raise

    validate(wanted, "desired_pose")
    rate = (wanted[qi] - previous[qi]) / dt
    acceleration = _REFERENCE_ACCELERATION * dt
    accel = (rate - previous_velocity[vi]) / dt
    if (np.max(np.abs(rate), initial=0.) > _REFERENCE_SPEED + 1e-10
            or np.max(np.abs(rate - previous_velocity[vi]), initial=0.) > acceleration + 1e-10):
        speed_failure = np.max(np.abs(rate), initial=0.) > _REFERENCE_SPEED + 1e-10
        index = int(np.argmax(np.abs(rate) if speed_failure else np.abs(accel)))
        raise FootReferenceMotorError("Planned reference exceeds fixed 0.5 rad/s or 2 rad/s^2 bounds", {
            "origin": "desired_pose", "constraint": "speed" if speed_failure else "acceleration",
            "joint": model.joint(int(joints[index])).name, "desired_rad": float(wanted[qi[index]]),
            "previous_rad": float(previous[qi[index]]), "rate_rad_s": float(rate[index]),
            "incoming_rate_rad_s": float(previous_velocity[vi[index]]),
            "acceleration_rad_s2": float(accel[index]), "speed_limit_rad_s": _REFERENCE_SPEED,
            "acceleration_limit_rad_s2": _REFERENCE_ACCELERATION})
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
    governor_state: CoordinatedFootState | None = None

    def __post_init__(self):
        for name in ("q_ref", "qd_ref"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        object.__setattr__(self, "failure", _freeze(self.failure))
        object.__setattr__(self, "metadata", _freeze(self.metadata))


@dataclass(frozen=True)
class CoordinatedFootState:
    """Accepted value-only handoff, never a live pose or a restart checkpoint.

    Carry this exact state AND q_ref/qd_ref through every phase/replan. Anchors
    are measured once at the admitted source boundary, not recaptured in flight.
    Velocity is the accepted generation root's world linear/angular secant rate.
    A rejected proposal returns this same state, with no reference-history reset.
    """

    anchor_root_qpos: tuple[float, ...]
    generation_root_qpos: tuple[float, ...]
    root_velocity_world: tuple[float, ...]
    foot_anchors: Mapping
    q_ref: tuple[float, ...]
    qd_ref: tuple[float, ...]
    accepted_index: int = 0
    anchor_time_s: float | None = None
    generation_root_input_time_s: float | None = None
    reference_target_time_s: float | None = None
    continuation_plan: ReferenceContinuationPlan | None = None
    continuation_index: int = 0
    qdd_ref: tuple[float, ...] = ()
    source_departure: SourceDepartureState | None = None

    def __post_init__(self):
        for name in ("anchor_root_qpos", "generation_root_qpos", "root_velocity_world", "q_ref", "qd_ref", "qdd_ref"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        anchors = {}
        for limb, frame in self.foot_anchors.items():
            _frame(frame, "foot anchor")
            anchors[limb] = Frame(tuple(float(v) for v in frame.position),
                                  tuple(tuple(float(v) for v in row) for row in frame.rotation))
        object.__setattr__(self, "foot_anchors", _freeze(anchors))


def _root_rotation(root):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(root[3:7]))
    return rotation.reshape(3, 3)


def initialize_coordinated_foot_reference(model, measured_qpos, q_ref, qd_ref, *, measured_time_s=None):
    """Capture fixed entry anchors, NOT motor alignment or fresh readiness.

    Actual source admission does not imply that incoming reference FK matches
    measured feet. No IK, reference reset or implicit alignment bridge occurs
    here. The first sample can reject that handoff under the unchanged bounds.
    """
    if measured_time_s is not None:
        _number(measured_time_s, "measured_time_s")
    measured, reference = (np.asarray(pose, dtype=float).copy() for pose in (measured_qpos, q_ref))
    for pose in (measured, reference):
        if pose.shape != (model.nq,):
            raise ValueError("Coordinated tracking requires complete model.nq poses")
        validate_reference_pose(model, pose)
    velocity = np.asarray(qd_ref, dtype=float)
    if velocity.shape != (model.nv,) or not np.isfinite(velocity).all():
        raise ValueError("Coordinated tracking requires finite model.nv rates")
    roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(roots) != 1:
        raise ValueError("Coordinated tracking requires exactly one free root")
    address = int(model.jnt_qposadr[roots[0]])
    root = tuple(measured[address:address + 7])
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = measured
    scratch.eq_active[:] = False
    mujoco.mj_kinematics(model, scratch)
    anchors = {foot: Frame(tuple(scratch.site(f"{foot.value.lower()}_site").xpos),
                          tuple(map(tuple, scratch.geom(f"{foot.value.lower()}_geom").xmat.reshape(3, 3))))
               for foot in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)}
    return CoordinatedFootState(root, root, (0.,) * 6, anchors, tuple(reference), tuple(velocity),
                                anchor_time_s=measured_time_s, generation_root_input_time_s=measured_time_s)


def sample_coordinated_foot_reference(model, measured_qpos, q_ref, qd_ref, limb, desired_frame,
                                      nominal_pose, *, dt, spec, state, landing=False,
                                      allowed_pairs=(), workspace=None, measured_time_s=None,
                                      reference_time_s=None, foot_tasks=None,
                                      continuation_plan=None, continuation_index=None,
                                      continuation_phase=None, interval_clearance=False,
                                      preserve_nominal_legs=False, source_departure=None, geometry_details=True,
                                      contact_phase=None, lock_reference=False, root_guide=None,
                                      dynamics_data=None, dynamics_manager=None, moving_weight=1., moving_normal_force_N=None):
    """Bounded SE(3) generation-root proposal plus two independent leg solves.

    The clock/target is NEVER delayed. Root lag is the virtual generation-root
    difference from raw measurement, not achieved foot error or a time offset.
    Raw-root FK residuals compare to the ORIGINAL timed target and fixed stance
    anchor, using position and full SO(3), not sole-normal alignment. Landing and
    stance use the tighter envelope; native 1 mm capture remains authoritative.
    Root acceleration bounds do not imply motor feasibility: the unchanged hard
    stopping-goal shaper must reproduce every candidate exactly or we reject.
    Geometry conditionally bounds the exact linear-hinge/root-geodesic segment
    from actual input to candidate under explicitly assumed zero tracking error.
    This is NOT achieved zero error, robust intended support or physical motion
    certification; arbitrary interpolation and continuation are not covered.

    Explicit two-foot tasks must be FK of the supplied nominal knot at its own
    generation root. They preserve joint-space bridges/preparation, not arbitrary
    Cartesian overrides. Transient anchor envelopes require an immutable contact
    continuation plan and a bound native-grid index; raw tolerances are not inputs.
    geometry_details=False summarizes accepted interval reports only. All pairs
    are still checked; rejected and non-interval reports retain full diagnostics.
    """
    if isinstance(spec, FootPathSpec) and spec.tracking_mode == "contact":
        from .contact_motion import ContactReferenceState, sample_contact_reference
        if (not isinstance(state, ContactReferenceState) or not np.array_equal(q_ref, state.q_ref)
                or not np.array_equal(qd_ref, state.qd_ref) or not interval_clearance
                or foot_tasks is not None or preserve_nominal_legs
                or reference_time_s is not None and not math.isclose(reference_time_s, state.time_s, rel_tol=0, abs_tol=1e-9)
                or contact_phase is None and continuation_phase is None):
            return FootReferenceSample(False, "REFERENCE_TRACKING_INFEASIBLE", "Contact mode requires exact history, phase and interval geometry",
                (), (), None, {"stage": "input"}, {}, state)
        return sample_contact_reference(model, measured_qpos, state, limb, desired_frame, nominal_pose,
            dt=dt, spec=spec, phase=contact_phase or continuation_phase,
            time_s=state.time_s if measured_time_s is None else measured_time_s,
            allowed_pairs=allowed_pairs, plan=continuation_plan, index=continuation_index,
            landing=landing, locked=lock_reference, workspace=workspace,
            source_departure=source_departure, geometry_details=geometry_details, root_guide=root_guide,
            dynamics_data=dynamics_data, dynamics_manager=dynamics_manager, moving_weight=moving_weight,
            moving_normal_force_N=moving_normal_force_N)
    metadata = {"tracking_mode": "coordinated", "native_execution": False, "continuous_certified": False,
                "continuous_physical_certified": False, "intended_support_robust_certified": False,
                "root_adopted": False, "measured_joints_adopted": False,
                "generation_root_input_time_s": measured_time_s, "reference_time_s": reference_time_s,
                "reference_target_time_s": None,
                "geometry_scope": "actual pose and conditional actual-to-raw-root-candidate segment envelope; "
                                  "linear root translation/unwrapped hinges and shortest SO(3) root geodesic only",
                "geometry_error_bounds": {"root_translation_error_m": 0., "root_rotation_error_rad": 0.,
                                          "hinge_error_bounds_rad": 0., "numeric_uncertainty_m": 1e-6},
                "geometry_condition": "zero deviation from the specified reference interpolant is ASSUMED at every "
                                      "parameter, NOT measured or achieved zero tracking error; numerical uncertainty "
                                      "is declared, not proved; intended support remains uncertified",
                "lag_semantics": "generation-root pose lag, not clock delay or achieved foot error",
                "last_accepted_generation_root_qpos": getattr(state, "generation_root_qpos", None),
                "last_accepted_index": getattr(state, "accepted_index", None), "proposal_accepted": False,
                "anchor_capture_time_s": getattr(state, "anchor_time_s", None),
                "last_accepted_generation_root_input_time_s": getattr(state, "generation_root_input_time_s", None),
                "last_accepted_reference_target_time_s": getattr(state, "reference_target_time_s", None),
                "last_accepted_kind": "incoming_handoff" if getattr(state, "accepted_index", None) == 0 else "coordinated_sample",
                "ik_tolerance": MEASURED_ROOT_IK_TOLERANCE, "ik": {}}
    stage = "input"
    try:
        if not isinstance(spec, FootPathSpec) or spec.tracking_mode != "coordinated":
            raise ValueError("Require an opt-in coordinated FootPathSpec")
        spec.validate(dt)
        if not isinstance(state, CoordinatedFootState) or set(state.foot_anchors) != {Limb.LEFT_FOOT, Limb.RIGHT_FOOT}:
            raise ValueError("Require the admitted source CoordinatedFootState")
        if not isinstance(limb, Limb) or not limb.is_foot or not isinstance(landing, bool):
            raise ValueError("Require a foot Limb and boolean landing envelope")
        if not isinstance(interval_clearance, bool):
            raise ValueError("interval_clearance must be boolean")
        if not isinstance(geometry_details, bool):
            raise ValueError("geometry_details must be boolean")
        if not geometry_details:
            metadata["geometry_details"] = False
        if not isinstance(preserve_nominal_legs, bool) or preserve_nominal_legs and foot_tasks is None:
            raise ValueError("Preserving nominal preparation legs requires explicit bound FK tasks")
        if source_departure is not None and (
                not isinstance(source_departure, SourceDepartureState) or not interval_clearance
                or landing or continuation_plan is not None
                or foot_tasks is None and (reference_time_s is None
                    or reference_time_s + dt > source_departure.bridge_start_time_s + 1e-9)):
            raise ValueError("Source departure requires its explicit bridge FK tasks and interval mode, outside capture/landing")
        _frame(desired_frame, "desired_frame")
        desired_frame = Frame(tuple(float(v) for v in desired_frame.position),
                              tuple(tuple(float(v) for v in row) for row in desired_frame.rotation))
        for value, label in ((measured_time_s, "measured_time_s"), (reference_time_s, "reference_time_s")):
            if value is not None:
                _number(value, label)
        if reference_time_s is not None:
            metadata["reference_target_time_s"] = float(reference_time_s + dt)
            if not math.isfinite(metadata["reference_target_time_s"]):
                raise ValueError("Reference target time must remain finite")
        measured, previous, nominal = (np.asarray(pose, dtype=float).copy()
                                       for pose in (measured_qpos, q_ref, nominal_pose))
        velocity = np.asarray(qd_ref, dtype=float).copy()
        for pose in (measured, previous, nominal):
            if pose.shape != (model.nq,):
                raise ValueError("Supply complete finite model.nq poses")
            validate_reference_pose(model, pose)
        if (velocity.shape != (model.nv,) or not np.isfinite(velocity).all()
                or not np.array_equal(previous, state.q_ref) or not np.array_equal(velocity, state.qd_ref)):
            raise ValueError("Coordinated handoff must preserve accepted q_ref/qd_ref history")
        roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(roots) != 1:
            raise ValueError("Coordinated tracking requires exactly one free root")
        root_q = int(model.jnt_qposadr[roots[0]])
        root = slice(root_q, root_q + 7)
        raw, anchor, accepted = measured[root], np.array(state.anchor_root_qpos), np.array(state.generation_root_qpos)
        for value in (anchor, accepted):
            if (value.shape != (7,) or not np.isfinite(value).all()
                    or not math.isclose(float(np.linalg.norm(value[3:])), 1., rel_tol=0, abs_tol=1e-8)):
                raise ValueError("Governor roots require finite seven-value poses with unit quaternions")
        if (len(state.root_velocity_world) != 6 or not np.isfinite(state.root_velocity_world).all()
                or isinstance(state.accepted_index, bool) or not isinstance(state.accepted_index, Integral)
                or state.accepted_index < 0):
            raise ValueError("Governor state requires finite six-value rates and an accepted knot index")
        raw_rotation, accepted_rotation = _root_rotation(raw), _root_rotation(accepted)
        stage = "root_correction"
        translation = float(np.linalg.norm(raw[:3] - anchor[:3]))
        rotation = float(np.linalg.norm(_rotation_error(_root_rotation(anchor), raw_rotation, False)))
        metadata.update(raw_root_qpos=tuple(raw), anchor_root_qpos=tuple(anchor),
                        root_translation_m=translation, root_rotation_rad=rotation)
        if translation > spec.root_translation_limit_m or rotation > spec.root_rotation_limit_rad:
            raise ValueError("Raw measured root exceeds original-anchor translation/rotation limits before governance")
        stage = "governor"
        error = np.r_[raw[:3] - accepted[:3], _rotation_error(accepted_rotation, raw_rotation, False)]
        incoming = np.asarray(state.root_velocity_world)
        omega = 2. / spec.governor_response_s
        if not math.isfinite(omega * omega):
            raise ValueError("Governor response is outside the finite numerical domain")
        acceleration = omega ** 2 * error - 2. * omega * incoming
        if not np.isfinite(acceleration).all():
            raise ValueError("Governor acceleration is outside the finite numerical domain")
        rates = incoming.copy()
        for part, speed, accel in ((slice(0, 3), spec.governor_speed_m_s, spec.governor_acceleration_m_s2),
                                   (slice(3, 6), spec.governor_speed_rad_s, spec.governor_acceleration_rad_s2)):
            if np.linalg.norm(incoming[part]) > speed + 1e-12:
                raise ValueError("Incoming governor rate exceeds the declared speed bound")
            a = acceleration[part]
            a = a * min(1., accel / max(float(np.linalg.norm(a)), 1e-30))
            v = incoming[part] + dt * a
            rates[part] = v * min(1., speed / max(float(np.linalg.norm(v)), 1e-30))
            if np.linalg.norm(rates[part] - incoming[part]) > accel * dt + 1e-12:
                raise ValueError("Generation-root speed and acceleration bounds have no coherent candidate")
        proposed = accepted.copy()
        proposed[:3] += dt * rates[:3]
        mujoco.mju_quatIntegrate(proposed[3:7], accepted_rotation.T @ rates[3:], dt)
        lag_m = float(np.linalg.norm(raw[:3] - proposed[:3]))
        lag_rad = float(np.linalg.norm(_rotation_error(_root_rotation(proposed), raw_rotation, False)))
        metadata.update(proposed_generation_root_qpos=tuple(proposed), generation_root_qpos=tuple(proposed),
                        proposed_root_velocity_world=tuple(rates),
                        proposed_root_acceleration_world=tuple((rates - incoming) / dt),
                        governor_lag_m=lag_m, governor_lag_rad=lag_rad)
        if lag_m > spec.governor_lag_m or lag_rad > spec.governor_lag_rad:
            raise ValueError("Generation-root lag exceeds declared pose envelope; no clock extension permitted")
        joints = model.actuator_trnid[:, 0]
        if np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("Coordinated motor references require scalar hinge actuators")
        qi = model.jnt_qposadr[joints]
        scratch = mujoco.MjData(model)
        scratch.eq_active[:] = False

        def frame_at(pose, foot):
            scratch.qpos[:] = pose
            mujoco.mj_kinematics(model, scratch)
            prefix = foot.value.lower()
            return Frame(tuple(scratch.site(prefix + "_site").xpos),
                          tuple(map(tuple, scratch.geom(prefix + "_geom").xmat.reshape(3, 3))))

        anchor_envelopes = None
        if continuation_plan is not None:
            from .contact_reference import ReferenceContinuationPlan, _continuation_bounds
            stage = "continuation_binding"
            plan = continuation_plan
            expected_phase = {"SOURCE_ALIGNMENT": "alignment", "LOAD": "capture"}.get(continuation_phase)
            if (not isinstance(plan, ReferenceContinuationPlan) or not plan.feasible
                    or not isinstance(plan.metadata, Mapping)
                    or expected_phase is None or plan.metadata.get("phase") != expected_phase
                    or plan.metadata.get("dt_s") != dt
                    or not isinstance(continuation_index, Integral) or isinstance(continuation_index, bool)
                    or not 1 <= continuation_index < len(plan.qpos) <= _MAX_PATH_SAMPLES
                    or any(len(getattr(plan, name)) != len(plan.qpos) for name in
                           ("qd_ref", "task_frames", "residuals", "residual_envelopes"))):
                raise ValueError("Require a feasible phase-bound continuation plan and native-grid index")
            physical = dict(state.foot_anchors)
            if expected_phase == "capture":
                physical[limb] = desired_frame
            elif desired_frame != physical[limb]:
                raise ValueError("Source alignment must retain its fixed measured source target")
            if dict(plan.metadata.get("foot_anchors", {})) != dict(state.foot_anchors):
                raise ValueError("Continuation must retain the original entry anchors")
            if dict(plan.metadata.get("original_targets", {})) != physical:
                raise ValueError("Continuation targets differ from fixed physical anchors/canonical target")
            if not isinstance(plan.metadata.get("geometry"), Mapping):
                raise ValueError("Continuation requires its bound geometry parameters")
            if (plan.metadata.get("final_position_limit_m") != spec.landing_position_limit_m
                    or plan.metadata.get("final_rotation_limit_rad") != spec.landing_rotation_limit_rad
                    or plan.metadata.get("geometry", {}).get("clearance_m") != spec.clearance_margin_m):
                raise ValueError("Continuation engineering limits/clearance differ from the bound path parameters")
            if expected_phase == "capture":
                entry = plan.metadata.get("capture_entry")
                if (not isinstance(entry, Mapping)
                        or entry.get("reference_position_tube_m") != spec.tracking_position_limit_m
                        or entry.get("reference_rotation_tube_rad") != spec.tracking_rotation_limit_rad):
                    raise ValueError("Continuation capture tube differs from the bound path parameters")
            if continuation_index == 1:
                if (not np.array_equal(previous, plan.qpos[0])
                        or not np.array_equal(velocity, plan.qd_ref[0])):
                    raise ValueError("Continuation entry must preserve exact incoming reference history")
                # Recompute the curve binding once, then carry its immutable identity
                # and bounded index. Neither raw envelopes nor edited metadata confer permission.
                derived = []
                prior, prior_rate = previous, velocity
                for index, pose in enumerate(plan.qpos):
                    generation = np.asarray(pose, dtype=float).copy()
                    validate_reference_pose(model, generation)
                    generation[root] = plan.metadata["raw_root_qpos"]
                    validate_reference_pose(model, generation)
                    if index:
                        _, shaped, checked_rate = foot_reference_goal(model, pose, prior, prior_rate, dt)
                        if not np.allclose(checked_rate, plan.qd_ref[index], rtol=0, atol=1e-10):
                            raise ValueError("Continuation rates differ from the hard-adapter history")
                        prior, prior_rate = shaped, checked_rate
                    row = {}
                    for foot, target in physical.items():
                        actual = frame_at(generation, foot)
                        task = plan.task_frames[index][foot]
                        _frame(task, "continuation foot task")
                        if (np.linalg.norm(np.asarray(actual.position) - task.position) > MEASURED_ROOT_IK_TOLERANCE
                                or np.linalg.norm(_rotation_error(np.asarray(actual.rotation),
                                    np.asarray(task.rotation), False)) > MEASURED_ROOT_IK_TOLERANCE):
                            raise ValueError("Continuation tasks differ from FK at the frozen plan root")
                        local = np.asarray(target.rotation).T @ (np.asarray(actual.position) - target.position)
                        row[foot] = np.array((np.linalg.norm(local), np.linalg.norm(_rotation_error(
                            np.asarray(actual.rotation), np.asarray(target.rotation), False)),
                            abs(local[2]), np.linalg.norm(local[:2])))
                        if expected_phase == "capture" and foot == limb and local[2] <= -.001:
                            raise ValueError("Capture reference violates the original strict 1 mm normal bound")
                    derived.append(row)
                if (not np.array_equal(plan.qpos[-1], plan.qpos[-2])
                        or np.any(np.asarray(plan.qd_ref[-1]) != 0.)):
                    raise ValueError("Continuation must include its budgeted final stopped reference")
                final_limits = np.array((spec.landing_position_limit_m, spec.landing_rotation_limit_rad,
                                         spec.landing_position_limit_m, spec.landing_position_limit_m))
                if final_limits[0] > .00025 or final_limits[1] > .001:
                    raise ValueError("Continuation final envelope requires <=0.25 mm/0.001 rad")
                for foot in physical:
                    initial = np.maximum(final_limits, derived[0][foot])
                    if expected_phase == "capture" and foot == limb and (
                            initial[0] > spec.tracking_position_limit_m or initial[1] > spec.tracking_rotation_limit_rad):
                        raise ValueError("Capture source reference exceeds the declared tracking tube")
                    nominal_bounds, total_bounds, reserve = _continuation_bounds(
                        [row[foot] for row in derived], final_limits, expected_phase)
                    for index in reversed(range(len(derived))):
                        if np.any(derived[index][foot] > initial + 1e-12):
                            raise ValueError("Continuation leaves its initial fixed-anchor reference envelope")
                        envelope = plan.residual_envelopes[index][foot]
                        supplied = [envelope[key] for key in ("position_limit_m", "rotation_limit_rad",
                                                               "normal_limit_m", "tangential_limit_m")]
                        if (envelope["anchor"] != physical[foot]
                                or not np.allclose(supplied, total_bounds[index], rtol=0, atol=1e-12)):
                            raise ValueError("Continuation envelopes must match their nominal/error-reserve composition")
                        if expected_phase == "alignment" and (
                                not np.array_equal(envelope.get("nominal_bounds"), nominal_bounds[index])
                                or envelope.get("position_tracking_reserve_m") != min(reserve[0], reserve[2], reserve[3])
                                or envelope.get("rotation_tracking_reserve_rad") != reserve[1]):
                            raise ValueError("Alignment tracking reserve must be derived from the unchanged terminal budget")
                    if np.any(derived[-1][foot] > final_limits + 1e-12):
                        raise ValueError("Continuation endpoint misses the ordinary final envelope")
            elif (state.continuation_plan is not plan or state.continuation_index + 1 != continuation_index):
                raise ValueError("Continuation index must follow the exact last accepted plan knot")
            if not np.array_equal(nominal, plan.qpos[continuation_index]):
                raise ValueError("Nominal knot differs from the bound continuation index")
            nominal[root] = plan.metadata["raw_root_qpos"]
            if foot_tasks is not None and dict(foot_tasks) != dict(plan.task_frames[continuation_index]):
                raise ValueError("Continuation tasks cannot override the bound plan FK")
            foot_tasks = plan.task_frames[continuation_index]
            anchor_envelopes = plan.residual_envelopes[continuation_index]
            metadata["reference_continuation"] = {
                "phase": continuation_phase, "plan_phase": expected_phase, "reference_index": int(continuation_index),
                "native_intervals": len(plan.qpos) - 1, "frozen_generation_root_qpos": plan.metadata["raw_root_qpos"],
                "provenance": "immutable joint quintic; FK tasks and monotone fixed-anchor envelopes revalidated at entry",
                "physical_capture_tolerances_changed": False}
        elif continuation_index is not None or continuation_phase is not None:
            raise ValueError("Continuation phase/index require their immutable plan")

        if state.accepted_index == 0:
            incoming_pose = previous.copy()
            incoming_pose[root] = raw
            residuals = {}
            for foot, target in state.foot_anchors.items():
                actual = frame_at(incoming_pose, foot)
                residuals[foot.value] = {
                    "position_m": float(np.linalg.norm(np.asarray(actual.position) - target.position)),
                    "rotation_rad": float(np.linalg.norm(_rotation_error(
                        np.asarray(actual.rotation), np.asarray(target.rotation), False))),
                    "position_limit_m": spec.landing_position_limit_m,
                    "rotation_limit_rad": spec.landing_rotation_limit_rad}
            metadata["initial_handoff"] = {
                "incoming_reference_residuals": residuals,
                "alignment_bridge_implemented": continuation_phase == "SOURCE_ALIGNMENT",
                "scope": "incoming reference motors at raw root versus fixed measured entry anchors; "
                         "diagnostic only, not an additional admission gate or achieved-error claim"}

        targets = dict(state.foot_anchors)
        targets[limb] = desired_frame
        metadata["original_targets"] = targets
        physical_targets = dict(targets)
        if foot_tasks is not None:
            if not isinstance(foot_tasks, Mapping) or set(foot_tasks) != set(state.foot_anchors):
                raise ValueError("Explicit nominal tasks require both foot Limb keys")
            for foot, target in foot_tasks.items():
                _frame(target, "nominal foot task")
                nominal_frame = frame_at(nominal, foot)
                if (np.linalg.norm(np.asarray(nominal_frame.position) - target.position) > MEASURED_ROOT_IK_TOLERANCE
                        or np.linalg.norm(_rotation_error(np.asarray(nominal_frame.rotation),
                            np.asarray(target.rotation), False)) > MEASURED_ROOT_IK_TOLERANCE):
                    raise ValueError("Explicit foot tasks must match FK at the nominal plan root")
            targets = dict(foot_tasks)
            metadata["controller_targets"] = targets
        stage = "ik"
        candidate = previous.copy()
        candidate[qi] = nominal[qi]
        candidate[root] = proposed
        for foot, target in targets.items():
            current_frame = frame_at(candidate, foot)
            fast = (np.linalg.norm(np.asarray(current_frame.position) - target.position) <= MEASURED_ROOT_IK_TOLERANCE
                    and np.linalg.norm(_rotation_error(np.asarray(current_frame.rotation),
                                                        np.asarray(target.rotation), False)) <= MEASURED_ROOT_IK_TOLERANCE)
            if fast:
                metadata["ik"][foot.value] = {"nominal_fast_path": True, "iterations": 0}
                continue
            if preserve_nominal_legs:
                metadata["ik"][foot.value] = {"nominal_fast_path": False, "iterations": 0,
                    "nominal_legs_preserved": True,
                    "scope": "timed preparation motors retained; raw-root task/contact residual gates still apply"}
                continue
            side = foot.value.lower().removesuffix("_foot")
            leg_q = model.jnt_qposadr[[model.joint(f"{side}_{name}").id for name in
                                      ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]]
            candidate[leg_q] = previous[leg_q]
            solution = solve_foot_reference(model, candidate, foot, target, workspace=workspace,
                                            tolerance=MEASURED_ROOT_IK_TOLERANCE)
            metadata["ik"][foot.value] = {"nominal_fast_path": False, "iterations": int(solution.iterations),
                "position_error_m": float(solution.position_error), "orientation_error_rad": float(solution.orientation_error)}
            if not solution.converged:
                raise ValueError(f"Coordinated {foot.value} IK: {solution.reason}")
            candidate[leg_q] = np.asarray(solution.qpos)[leg_q]
        stage = "reference"
        candidate[root] = previous[root]
        _, shaped, qd = foot_reference_goal(model, candidate, previous, velocity, dt)
        stage = "residual"
        raw_reference = measured.copy()
        raw_reference[qi] = shaped[qi]
        residuals = {}
        metadata["raw_root_reference_residuals"] = residuals
        for foot, target in targets.items():
            actual = frame_at(raw_reference, foot)
            position = float(np.linalg.norm(np.asarray(actual.position) - target.position))
            orientation = float(np.linalg.norm(_rotation_error(np.asarray(actual.rotation), np.asarray(target.rotation), False)))
            tight = landing or foot != limb or continuation_phase == "SOURCE_ALIGNMENT"
            pos_limit = spec.landing_position_limit_m if tight else spec.tracking_position_limit_m
            rot_limit = spec.landing_rotation_limit_rad if tight else spec.tracking_rotation_limit_rad
            if anchor_envelopes is not None and continuation_phase == "SOURCE_ALIGNMENT":
                pos_limit = min(pos_limit, anchor_envelopes[foot]["position_tracking_reserve_m"])
                rot_limit = min(rot_limit, anchor_envelopes[foot]["rotation_tracking_reserve_rad"])
            residuals[foot.value] = {"position_m": position, "rotation_rad": orientation,
                "position_limit_m": pos_limit, "rotation_limit_rad": rot_limit,
                "scope": "reference motors at raw input root, not achieved measured joints"}
            if position > pos_limit or orientation > rot_limit:
                raise ValueError(("Timed nominal preparation is unsupported at this raw root: "
                                  if preserve_nominal_legs else "")
                                 + f"Raw-root {foot.value} reference exceeds original-target full-pose residual envelope")
        if foot_tasks is not None:
            anchor_residuals = {}
            metadata["fixed_contact_reference_residuals"] = anchor_residuals
            for foot, target in physical_targets.items():
                actual = frame_at(raw_reference, foot)
                position = float(np.linalg.norm(np.asarray(actual.position) - target.position))
                orientation = float(np.linalg.norm(_rotation_error(
                    np.asarray(actual.rotation), np.asarray(target.rotation), False)))
                tight = landing or foot != limb
                pos_limit = spec.landing_position_limit_m if tight else spec.tracking_position_limit_m
                rot_limit = spec.landing_rotation_limit_rad if tight else spec.tracking_rotation_limit_rad
                if anchor_envelopes is not None:
                    pos_limit = anchor_envelopes[foot]["position_limit_m"]
                    rot_limit = anchor_envelopes[foot]["rotation_limit_rad"]
                anchor_residuals[foot.value] = {"position_m": position, "rotation_rad": orientation,
                    "position_limit_m": pos_limit, "rotation_limit_rad": rot_limit,
                    "scope": "reference motors at raw root versus fixed physical contact; not achieved contact evidence"}
                tolerance = 1e-12 if anchor_envelopes is not None else 0.
                if position > pos_limit + tolerance or orientation > rot_limit + tolerance:
                    raise ValueError(f"Raw-root {foot.value} reference exceeds fixed-contact residual envelope")
                if anchor_envelopes is not None:
                    local = np.asarray(target.rotation).T @ (np.asarray(actual.position) - target.position)
                    anchor_residuals[foot.value].update(normal_m=float(local[2]),
                        tangential_m=float(np.linalg.norm(local[:2])),
                        normal_limit_m=anchor_envelopes[foot]["normal_limit_m"],
                        tangential_limit_m=anchor_envelopes[foot]["tangential_limit_m"])
                    if (abs(local[2]) > anchor_envelopes[foot]["normal_limit_m"] + 1e-12
                            or np.linalg.norm(local[:2]) > anchor_envelopes[foot]["tangential_limit_m"] + 1e-12
                            or continuation_phase == "LOAD" and foot == limb and local[2] <= -.001):
                        raise ValueError("Raw-root reference exceeds the bound normal/tangential capture envelope")
        stage = "geometry"
        from .geometry_preflight import assess_segment_clearance_envelope, inspect_pose_geometry
        allowed_pairs = tuple(allowed_pairs)
        next_departure = state.source_departure
        if source_departure is not None:
            stage = "source_departure"
            prior_departure = state.source_departure
            rebound = (prior_departure is not None and prior_departure.reference_index == 0
                and prior_departure.pending_samples > 0 and source_departure.plan is not prior_departure.plan
                and replace(source_departure, plan=prior_departure.plan) == prior_departure
                and source_departure.plan.metadata["source_departure"]["path_spec"]
                    == prior_departure.plan.metadata["source_departure"]["path_spec"]
                and source_departure.plan.metadata["source_departure"]["numeric_uncertainty_m"]
                    == prior_departure.plan.metadata["source_departure"]["numeric_uncertainty_m"]
                and reference_time_s is not None
                and math.isclose(reference_time_s, source_departure.bridge_start_time_s, rel_tol=0, abs_tol=1e-9)
                and np.array_equal(np.asarray(source_departure.plan.metadata["initial_reference_qpos"])[qi], previous[qi])
                and np.array_equal(source_departure.plan.metadata["initial_motor_velocity_rad_s"], velocity[model.jnt_dofadr[joints]]))
            if (source_departure.limb != limb or reference_time_s is None
                    or prior_departure is not None and prior_departure is not source_departure and not rebound
                    or prior_departure is None and source_departure.samples_checked != 0):
                raise ValueError("Source departure must preserve the accepted descriptor/history and explicit clock")
            if rebound:
                initialize_source_departure(model, measured, previous, limb, source_departure.plan,
                    bridge_start_time_s=source_departure.bridge_start_time_s,
                    release_time_s=source_departure.release_time_s, reference_index=0, time_s=reference_time_s)
            pending = reference_time_s + dt <= source_departure.bridge_start_time_s + 1e-9
            if not pending:
                if not 0 <= source_departure.reference_index < len(source_departure.plan.bridge_frames):
                    raise ValueError("Source departure corridor expired at the fixed bridge deadline")
                expected = source_departure.plan.bridge_frames[source_departure.reference_index]
                if (np.linalg.norm(np.asarray(expected.position) - desired_frame.position) > MEASURED_ROOT_IK_TOLERANCE
                        or np.linalg.norm(_rotation_error(np.asarray(expected.rotation),
                            np.asarray(desired_frame.rotation), False)) > MEASURED_ROOT_IK_TOLERANCE):
                    raise ValueError("Departure target must remain the requested joint-bridge FK task")
            raw_previous = measured.copy()
            raw_previous[qi] = previous[qi]
            assessment = assess_source_departure_geometry(model, measured, raw_reference, nominal,
                dt=dt, spec=spec, source_departure=source_departure, time_s=reference_time_s,
                allowed_pairs=allowed_pairs, previous_reference_qpos=raw_previous, geometry_details=geometry_details)
            metadata.update({key: value for key, value in assessment.items() if key not in
                             ("feasible", "reason", "next_state")})
            metadata.update(geometry_scope=assessment["source_departure"]["guarantee_scope"],
                geometry_condition="OTHER unintended pairs obey the unchanged continuous actual speed assumptions; "
                "released source interval separation is UNCERTIFIED, with sampled reference progress and native guards only")
            metadata.pop("geometry_error_bounds")
            if not assessment["feasible"]:
                raise ValueError(assessment["reason"])
            next_departure = assessment["next_state"]
        elif interval_clearance:
            from .geometry_preflight import assess_interval_clearance
            same_pose = np.array_equal(measured, raw_reference)
            candidate_report = None
            for retain_contributions in (geometry_details, True):
                report = assess_interval_clearance(model, measured, dt, allowed_pairs,
                    root_linear_speed_m_s=.10, root_angular_speed_rad_s=.50, hinge_speed_rad_s=1.,
                    clearance_m=spec.clearance_margin_m, retain_contributions=retain_contributions)
                actual_report = report.nominal_result
                if same_pose:
                    candidate_report = actual_report
                elif candidate_report is None:
                    candidate_report = inspect_pose_geometry(model, raw_reference, allowed_pairs,
                                                              clearance_m=spec.clearance_margin_m)
                if retain_contributions or actual_report.feasible and candidate_report.feasible and report.feasible:
                    break
            metadata["actual_geometry"] = actual_report.to_dict()
            metadata["candidate_geometry"] = candidate_report.to_dict()
            metadata.update(geometry_scope="conditional actual-pose native interval under continuous actual speed caps; "
                            "separate instantaneous raw-root reference geometry, not actual-to-reference interpolation",
                            geometry_condition="Actual root linear/angular and hinge speeds obey 0.10 m/s, 0.50 rad/s "
                            "and 1.0 rad/s at EVERY instant of the interval. These are ASSUMED, NOT proved by endpoint "
                            "guards. Numerical uncertainty is declared, not proved; intended support remains uncertified.")
            metadata.pop("geometry_error_bounds")
            if not actual_report.feasible or not candidate_report.feasible:
                metadata["geometry"] = report.to_dict()
                if not actual_report.feasible:
                    raise ValueError("Actual full-body geometry: " + actual_report.reason)
                raise ValueError("Raw-root reference geometry: " + candidate_report.reason)
            metadata["geometry"] = report.to_dict() if geometry_details or not report.feasible else report.to_summary()
            if not report.feasible:
                raise ValueError("Conditional actual-pose interval clearance: " + report.reason)
        else:
            if not geometry_details:
                metadata["geometry_details"] = True
            actual_report = inspect_pose_geometry(model, measured, allowed_pairs, clearance_m=spec.clearance_margin_m)
            metadata["actual_geometry"] = actual_report.to_dict()
            if not actual_report.feasible:
                raise ValueError("Actual full-body geometry: " + actual_report.reason)
            report = assess_segment_clearance_envelope(model, measured, raw_reference, allowed_pairs,
                                                       clearance_m=spec.clearance_margin_m,
                                                       **metadata["geometry_error_bounds"])
            metadata["geometry"] = report.to_dict()
            if not report.feasible:
                raise ValueError("Conditional actual-to-candidate segment clearance envelope: " + report.reason)
        generation = shaped.copy()
        generation[root] = proposed
        shaped_frame = frame_at(generation, limb)
        next_state = replace(state, generation_root_qpos=tuple(proposed), root_velocity_world=tuple(rates),
                               q_ref=tuple(shaped), qd_ref=tuple(qd), accepted_index=state.accepted_index + 1,
                               generation_root_input_time_s=measured_time_s,
                               reference_target_time_s=metadata["reference_target_time_s"],
                               continuation_plan=continuation_plan, continuation_index=continuation_index or 0,
                               qdd_ref=tuple((qd - velocity) / dt), source_departure=next_departure)
        metadata["proposal_accepted"] = True
        return FootReferenceSample(True, "REFERENCE_TRACKING_FEASIBLE", "Bounded coordinated scratch reference only",
                                   tuple(shaped), tuple(qd), shaped_frame, None, metadata, next_state)
    except (ValueError, TypeError, KeyError, OverflowError, ImportError, np.linalg.LinAlgError) as error:
        if geometry_details is False:
            metadata["geometry_details"] = True
        failure = {"stage": stage, "reason": str(error), **getattr(error, "metadata", {})}
        return FootReferenceSample(False, "REFERENCE_TRACKING_INFEASIBLE", str(error), (), (), None,
                                   failure, metadata, state if isinstance(state, CoordinatedFootState) else None)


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
                   phase="flight", reference_continuation=None, reference_world_velocity=None):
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
    if reference_world_velocity is not None and spec.tracking_mode != "contact":
        raise ValueError("World-reference twist is supported only by the explicit contact planner")
    if reference_continuation is not None:
        from .contact_reference import ContactContinuationSpec
        if not isinstance(reference_continuation, ContactContinuationSpec) or spec.tracking_mode not in ("coordinated", "contact"):
            raise ValueError("Departure planning requires ContactContinuationSpec and coordinated tracking")
        reference_continuation.validate(dt)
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
    precise = spec.tracking_mode in ("measured_root", "coordinated", "contact")
    contact_mode = spec.tracking_mode == "contact"
    ik_tolerance = MEASURED_ROOT_IK_TOLERANCE if precise else 1e-7
    ik_options = {"tolerance": ik_tolerance} if precise else {}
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
    if contact_mode:
        metadata.update(nominal_motor_guides_only=True, executable_motor_constraints_verified=False,
            representation="world_task_curve", initial_world_velocity_assumption="supplied composed twist" if reference_world_velocity is not None else "zero base velocity with supplied motor rates")
    if reference_continuation is not None and phase == "flight" and source_pair is not None:
        metadata["source_departure"] = {
            "limb": limb.value, "source_pair": (model.geom(shoe).name, model.geom(source_geom).name),
            "path_spec": asdict(spec), "numeric_uncertainty_m": min(1e-6, reference_continuation.numeric_uncertainty_m),
            "reference_gaps_m": [], "monotone_knots_and_midpoints": True,
            "continuous_physical_certified": False, "physical_contact_permission": False,
            "scope": "bound native bridge curve only; runtime source is unintended after owner-verified release; "
                      "nominal pre-release path policies do NOT confer post-release contact permission"}
        if contact_mode:
            metadata["source_departure"].update(representation="world_task_curve",
                scope="immutable world-task guide and nominal FK gap provenance; emitted references checked independently, NOT a fixed joint quintic")
    paths, displays = {"bridge": [], "lift": [], "reach": []}, {"bridge": [], "lift": [], "reach": []}
    stage = "bridge"
    previous, velocity = start.copy(), initial.copy()
    max_speed = max_acceleration = 0.
    source_departed = False
    bridge_gap_high_water = -math.inf

    def check_source(pose, parameter, name, index):
        nonlocal source_departed, bridge_gap_high_water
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
        corridor = metadata.get("source_departure")
        if corridor is not None and name in ("initial", "bridge"):
            if gap < bridge_gap_high_water - corridor["numeric_uncertainty_m"]:
                failure = "Departure bridge full-shoe gap is not monotone at its knots/midpoints"
            bridge_gap_high_water = max(bridge_gap_high_water, gap)
            if float(parameter).is_integer():
                corridor["reference_gaps_m"].append(gap)
            if at_bridge_end and gap < max(.001, spec.clearance_margin_m):
                failure = "Departure bridge ends below its fixed minimum 1 mm clearance deadline"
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
        if contact_mode:
            shaped = pose.copy()
            rates = np.zeros(model.nv)
            rates[vi] = rate
        else:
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
        return FootPathPlan(feasible, ("WORLD_TASK_GUIDE_FEASIBLE" if contact_mode else "KINEMATICALLY_FEASIBLE") if feasible else "PATH_PLAN_INFEASIBLE", reason,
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
        if contact_mode:
            from .contact_motion import reference_twist
            world_velocity = (reference_twist(model, measured, start, initial, limb, np.zeros(6))
                              if reference_world_velocity is None else np.asarray(reference_world_velocity, dtype=float))
            if world_velocity.shape != (6,) or not np.isfinite(world_velocity).all():
                raise ValueError("Require a complete finite world reference twist")
            metadata["initial_world_reference_twist"] = tuple(world_velocity)
            start_frame = frame_at(start)
            q0, q1, relative, rotation_delta = np.empty(4), np.empty(4), np.empty(4), np.empty(3)
            mujoco.mju_mat2Quat(q0, np.asarray(start_frame.rotation).ravel())
            mujoco.mju_mat2Quat(q1, np.asarray(bridge_target.rotation).ravel())
            if q0 @ q1 < 0.:
                q1 *= -1
            conjugate = q0.copy()
            conjugate[1:] *= -1
            mujoco.mju_mulQuat(relative, conjugate, q1)
            mujoco.mju_quat2Vel(rotation_delta, relative, 1.)
            origin = np.r_[start_frame.position, np.zeros(3)]
            displacement = np.r_[np.asarray(bridge_target.position) - start_frame.position, rotation_delta]
            incoming_world = np.r_[world_velocity[:3], np.asarray(start_frame.rotation).T @ world_velocity[3:]] * spec.bridge_s
            coefficients = np.array((origin, incoming_world, np.zeros(6),
                10. * displacement - 6. * incoming_world,
                -15. * displacement + 8. * incoming_world, 6. * displacement - 3. * incoming_world))
            current = start.copy()
        for tick in range(1, round(spec.bridge_s / dt) + 1):
            s = tick * dt / spec.bridge_s
            if contact_mode:
                task = np.polynomial.polynomial.polyval(s, coefficients)
                quaternion = q0.copy()
                mujoco.mju_quatIntegrate(quaternion, task[3:], 1.)
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, quaternion)
                frame = Frame(tuple(task[:3]), tuple(map(tuple, rotation.reshape(3, 3))))
                solution = solve_at(current, frame, "bridge", tick)
                if not solution.converged:
                    raise ValueError("World-task bridge IK: " + solution.reason)
                pose = np.asarray(solution.qpos).copy()
                current = pose
            else:
                pose = start.copy()
                pose[qi] += vt * s + (10 * delta - 6 * vt) * s ** 3 + (-15 * delta + 8 * vt) * s ** 4 + (6 * delta - 3 * vt) * s ** 5
            validate_reference_pose(model, pose)
            append_pose("bridge", pose, frame if contact_mode else frame_at(pose))
        current = current if contact_mode else end
        for stage, frames in (("lift", lift_frames), ("reach", reach_frames)):
            for index, frame in enumerate(frames):
                solution = solve_at(current, frame, stage, index)
                if not solution.converged:
                    raise ValueError(f"{stage} sample {index}: " + solution.reason)
                current = np.array(solution.qpos)
                append_pose(stage, current, frame)
        for stage in (() if contact_mode else ("bridge", "lift", "reach")):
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
        if isinstance(error, (FootReferenceROMError, FootReferenceMotorError)):
            metadata["reference_failure"] = error.metadata
        metadata["failed_stage"] = "source_clearance" if metadata["source_reentry_failure"] is not None else stage
        return finish(False, f"{stage}: {error}. Local path failure is not global physical infeasibility")
