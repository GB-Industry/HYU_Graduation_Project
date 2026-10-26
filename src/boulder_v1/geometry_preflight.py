"""Scratch-only rigid geometry inspection, never admission or dynamic feasibility.

Distances ignore force, contact activation and constraint reactions. A path pass is
sampled evidence only: callers requiring continuous clearance must additionally
require ``continuous_certified``, which this bounded sampler never asserts.
The separate opt-in envelope APIs bound declared pose errors/interpolation only;
they do not establish future physical tracking or robust intended contact support.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
import math
from numbers import Real
from types import MappingProxyType

import mujoco
import numpy as np

from .runtime import compiled_numerical_issues
from .schema import Limb


@dataclass(frozen=True)
class GeometryViolation:
    geoms: tuple[str, str]
    bodies: tuple[str, str]
    distance_m: float | None
    classification: str
    category: str
    intended: bool
    explicit: bool
    reason: str
    path_parameter: float | None = None


@dataclass(frozen=True)
class GeometryPreflightResult:
    feasible: bool
    classification: str
    reason: str
    violations: tuple[GeometryViolation, ...]
    minimum_clearance_m: float | None
    pair_counts: Mapping[str, int]
    continuous_certified: bool = False
    samples_checked: int = 0
    sample_parameters: tuple[float, ...] = ()
    bounds: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "violations", tuple(self.violations))
        object.__setattr__(self, "sample_parameters", tuple(self.sample_parameters))
        object.__setattr__(self, "pair_counts", MappingProxyType(dict(self.pair_counts)))
        object.__setattr__(self, "bounds", MappingProxyType(dict(self.bounds)))

    def to_dict(self):
        return {"feasible": self.feasible, "classification": self.classification, "reason": self.reason,
                "violations": [asdict(v) for v in self.violations],
                "minimum_clearance_m": self.minimum_clearance_m, "pair_counts": dict(self.pair_counts),
                "continuous_certified": self.continuous_certified, "samples_checked": self.samples_checked,
                "sample_parameters": self.sample_parameters, "bounds": dict(self.bounds)}


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite {'positive' if positive else 'nonnegative'} real")
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} is outside the finite numerical domain") from None
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _pose(model, qpos):
    try:
        pose = np.array(qpos, dtype=float, copy=True)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("qpos must contain model.nq finite values") from None
    if pose.shape != (model.nq,) or not np.isfinite(pose).all():
        raise ValueError("qpos must be a one-dimensional model.nq finite pose")
    for kind, address in zip(model.jnt_type, model.jnt_qposadr):
        kind = int(kind)
        if kind in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_BALL):
            start = int(address) + (3 if kind == mujoco.mjtJoint.mjJNT_FREE else 0)
            if not math.isclose(math.hypot(*pose[start:start + 4]), 1., rel_tol=0, abs_tol=1e-8):
                raise ValueError("qpos quaternions must be unit length; no normalization is performed")
    return pose


def _allowed_pairs(model, pairs):
    if isinstance(pairs, (str, bytes, Mapping)):
        raise ValueError("allowed_pairs must contain exact pairs of compiled geom names")
    result = set()
    try:
        for pair in pairs:
            if (isinstance(pair, (str, bytes, Mapping)) or len(pair) != 2
                    or any(not isinstance(name, str) or not name.strip() for name in pair)):
                raise ValueError
            ids = tuple(model.geom(name).id for name in pair)
            if ids[0] == ids[1]:
                raise ValueError
            result.add(tuple(sorted(ids)))
    except (TypeError, ValueError, KeyError):
        raise ValueError("allowed_pairs must contain two distinct, exact compiled geom names per pair") from None
    return frozenset(result)


def contact_pairs(model, contacts):
    """Translate an explicit (possibly partial) Limb -> HOLD intent, never a blanket exemption."""
    if not isinstance(contacts, Mapping):
        raise ValueError("contacts must map actual Limb keys to HOLD ids")
    pairs = []
    for limb, hold in contacts.items():
        if not isinstance(limb, Limb) or not isinstance(hold, str) or not hold.strip():
            raise ValueError("contacts must map actual Limb keys to nonempty HOLD ids")
        names = (f"{limb.value.lower()}_geom", f"geom_{hold}")
        _allowed_pairs(model, (names,))
        moving, surface = (model.geom(name).id for name in names)
        if (model.body_weldid[model.geom_bodyid[moving]] == 0
                or model.body_weldid[model.geom_bodyid[surface]] != 0):
            raise ValueError("contact intent requires a moving limb geom and a world-fixed HOLD geom")
        pairs.append(names)
    return tuple(pairs)


def _inspector(model, clearance, tolerance, intended_limit, *, pair_records=None):
    """Compile pair eligibility once and own one reusable, nonescaping scratch buffer."""
    if compiled_numerical_issues(model):
        raise ValueError("Nonfinite or invalid compiled model numerics")
    explicit = {tuple(sorted((int(a), int(b)))) for a, b in zip(model.pair_geom1, model.pair_geom2)}
    bodies = model.geom_bodyid
    welds = model.body_weldid[bodies]
    active = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    for pair in explicit:
        active[list(pair)] = True
    counts = {"collidable_geoms": int(np.count_nonzero(active)),
              "moving_geoms": int(np.count_nonzero(active & (welds != 0))),
              "eligible": 0, "world": 0, "self": 0, "explicit": 0,
              "allowed": 0, "checked": 0, "unsupported": 0}
    excluded = set(map(int, model.exclude_signature))
    filter_parent = not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    pairs = []
    for a in range(model.ngeom):
        if not active[a]:
            continue
        for b in range(a + 1, model.ngeom):
            declared = (a, b) in explicit
            if not active[b] or not declared and welds[a] == welds[b] == 0:
                continue
            if not declared:
                w1, w2 = int(welds[a]), int(welds[b])
                if w1 == w2 or (model.body_dofnum[w1] == model.body_dofnum[w2] == 0):
                    continue
                if not ((int(model.geom_contype[a]) & int(model.geom_conaffinity[b]))
                        or (int(model.geom_contype[b]) & int(model.geom_conaffinity[a]))):
                    continue
                b1, b2 = sorted((int(bodies[a]), int(bodies[b])))
                if (b1 << 16) + b2 in excluded:
                    continue
                p1 = int(model.body_weldid[model.body_parentid[w1]])
                p2 = int(model.body_weldid[model.body_parentid[w2]])
                if filter_parent and w1 and w2 and (w1 == p2 or w2 == p1):
                    continue
            category = "world" if welds[a] == 0 or welds[b] == 0 else "self"
            pairs.append((a, b, category, declared))
            counts[category] += 1
            counts["explicit"] += int(declared)
    counts["eligible"] = len(pairs)
    if pair_records is not None:
        pair_records.update({(a, b): None for a, b, _, _ in pairs})
    unsupported = []
    if mujoco.get_mjcb_contactfilter() is not None:
        unsupported.append("custom contact-filter callback")
    if model.nflex or model.nmocap or model.nplugin:
        unsupported.append("flex, mocap or plugin geometry not determined by rigid qpos alone")
    if model.opt.disableflags & (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT):
        unsupported.append("contact or constraint detection disabled")
    if model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP:
        unsupported.append("state-dependent sleeping collision filters")
    supported = {int(kind) for kind in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_SPHERE,
                 mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                 mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX)}
    primitive_pairs = {(int(a), int(b)) for a, b in (
        (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_SPHERE),
        (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE),
        (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CYLINDER),
        (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_BOX),
        (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CAPSULE),
        (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_BOX),
        (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_BOX))}
    scratch = None if unsupported else mujoco.MjData(model)

    def inspect(pose, allowed):
        current = dict(counts)
        if pair_records is not None:
            pair_records.update(dict.fromkeys(pair_records))
        if unsupported:
            return GeometryPreflightResult(False, "UNCERTIFIED", "; ".join(unsupported), (), None, current)
        scratch.qpos[:] = pose
        scratch.eq_active[:] = False
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        if not np.isfinite(scratch.geom_xpos).all() or not np.isfinite(scratch.geom_xmat).all():
            return GeometryPreflightResult(False, "UNCERTIFIED", "Nonfinite scratch kinematics", (), None, current)
        # Collision generates geometry only; no constraints or force solve follows.
        mujoco.mj_collision(model, scratch)
        native = {}
        for contact in scratch.contact:
            if not math.isfinite(float(contact.dist)):
                return GeometryPreflightResult(False, "UNCERTIFIED", "Nonfinite native contact distance", (), None, current,
                                               samples_checked=1)
            pair = tuple(sorted((int(contact.geom1), int(contact.geom2))))
            native[pair] = min(native.get(pair, math.inf), float(contact.dist))
        violations, minimum = [], None
        for a, b, category, declared in pairs:
            intended = (a, b) in allowed
            current["allowed"] += int(intended)
            kinds = (int(model.geom_type[a]), int(model.geom_type[b]))
            distance, classification, reason = None, "", ""
            if (any(kind not in supported for kind in kinds)
                    or all(kind == mujoco.mjtGeom.mjGEOM_PLANE for kind in kinds)):
                classification, reason = "UNCERTIFIED", "Unsupported signed-distance geometry combination"
            else:
                delta = scratch.geom_xpos[a] - scratch.geom_xpos[b]
                cap = max(1., math.hypot(*delta) + float(model.geom_rbound[a] + model.geom_rbound[b])
                          + clearance + intended_limit)
                if math.isfinite(cap):
                    distance = float(mujoco.mj_geomDistance(model, scratch, a, b, cap, None))
                    current["checked"] += 1
                if distance is None or not math.isfinite(distance) or distance >= cap:
                    classification, reason = "UNCERTIFIED", "Signed distance is nonfinite or query-capped"
                    distance = None
                else:
                    distance = min(distance, native.get((a, b), math.inf))
                    # Convex CCD can return zero for deep coincident-center overlap
                    # (notably ellipsoid/box), with no native contact at all.
                    ambiguous = (min(kinds) != mujoco.mjtGeom.mjGEOM_PLANE
                                 and tuple(sorted(kinds)) not in primitive_pairs
                                 and abs(distance) <= max(tolerance, float(model.opt.ccd_tolerance)))
                    if ambiguous:
                        classification, reason = "UNCERTIFIED", "Convex distance is unresolved within CCD tolerance"
                        distance = None
                    else:
                        if not intended:
                            minimum = distance if minimum is None else min(minimum, distance)
                        if intended and distance <= -intended_limit:
                            classification, reason = "INTENDED_PENETRATION", "Intended penetration must be strictly below its limit"
                        elif not intended and distance < -tolerance:
                            classification, reason = "PENETRATION", "Unintended collidable solids penetrate"
                        elif not intended and distance + tolerance < clearance:
                            classification, reason = "CLEARANCE_VIOLATION", "Unintended pair falls below requested clearance"
            if classification or pair_records is not None:
                record = GeometryViolation(
                    (model.geom(a).name or f"geom#{a}", model.geom(b).name or f"geom#{b}"),
                    tuple(model.body(int(bodies[g])).name or f"body#{bodies[g]}" for g in (a, b)),
                    distance, classification or "CLEAR", category, intended, declared, reason)
                if pair_records is not None:
                    pair_records[a, b] = record
                if classification:
                    current["unsupported"] += int(classification == "UNCERTIFIED")
                    violations.append(record)
        if any(w.number for w in scratch.warning):
            return GeometryPreflightResult(False, "UNCERTIFIED", "Native geometry warning", violations, minimum, current,
                                           samples_checked=1)
        classification = ("UNCERTIFIED" if current["unsupported"] else violations[0].classification) if violations else "CLEAR"
        return GeometryPreflightResult(not violations, classification,
            "Rigid pose geometry only; no contact admission, ROM, support or dynamic certificate" if not violations
            else "; ".join(dict.fromkeys(v.reason for v in violations)), violations, minimum, current, samples_checked=1)

    return inspect


def inspect_pose_geometry(model, qpos, allowed_pairs=(), *, clearance_m=0.,
                          penetration_tolerance_m=1e-6, intended_penetration_m=.001):
    """Scan explicit pairs plus eligible moving/world and self pairs, including clearances.

    ``minimum_clearance_m`` excludes intended pairs (None if none were measured).
    Numeric penetration tolerance also bounds clearance roundoff. Intended pairs
    bypass clearance, NOT the strict penetration limit. Unresolved generic convex
    CCD distances fail closed, including coincident-center zero-distance cases.
    No force query is used.
    """
    clearance = _number(clearance_m, "clearance_m")
    tolerance = _number(penetration_tolerance_m, "penetration_tolerance_m")
    limit = _number(intended_penetration_m, "intended_penetration_m", positive=True)
    pose, allowed = _pose(model, qpos), _allowed_pairs(model, allowed_pairs)
    return _inspector(model, clearance, tolerance, limit)(pose, allowed)


def inspect_path_geometry(model, poses, allowed_pairs=(), *, clearance_m=0., max_samples=4096,
                          max_joint_step_rad=.05, max_root_step_m=.01, policies=None,
                          penetration_tolerance_m=1e-6, intended_penetration_m=.001):
    """Bounded bisection of full poses using native position-space interpolation.

    Always inspect segment midpoints, then subdivide to angular/translation limits.
    ``policies`` optionally supplies exact allowed pairs at EACH original pose;
    interior samples use the intersection of the two endpoint policies. Parameter
    i+f identifies fraction f of original segment i. A pass is SAMPLED_CLEAR, NEVER
    continuous clearance; exhausted sample budgets fail closed as UNCERTIFIED.
    Counts sum pose inspections, except geom counts. Bounds report original and
    terminal-subsegment maximum angular/translation deltas, not swept-clearance
    bounds. Root and ball rotations use SO(3) tangent norms; slides use metre limits.
    """
    clearance = _number(clearance_m, "clearance_m")
    tolerance = _number(penetration_tolerance_m, "penetration_tolerance_m")
    limit = _number(intended_penetration_m, "intended_penetration_m", positive=True)
    angular_limit = _number(max_joint_step_rad, "max_joint_step_rad", positive=True)
    linear_limit = _number(max_root_step_m, "max_root_step_m", positive=True)
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
        raise ValueError("max_samples must be a positive integer")
    try:
        rows = np.asarray(poses, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("poses must be a nonempty full-pose array") from None
    if rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] != model.nq:
        raise ValueError("poses must have shape (n >= 1, model.nq)")
    rows = tuple(_pose(model, row) for row in rows)
    allowed = _allowed_pairs(model, allowed_pairs)
    if policies is None:
        rules = (allowed,) * len(rows)
    else:
        try:
            rules = tuple(_allowed_pairs(model, policy) for policy in policies)
        except TypeError:
            raise ValueError("policies must contain one exact pair policy per original pose") from None
        if len(rules) != len(rows):
            raise ValueError("policies must contain one exact pair policy per original pose")
    inspect = _inspector(model, clearance, tolerance, limit)
    counts, parameters, violations, minimum = {}, [], [], None
    bounds = dict(largest_joint_delta_rad=0., largest_root_delta_m=0.,
                  largest_sample_joint_delta_rad=0., largest_sample_root_delta_m=0.,
                  max_joint_step_rad=angular_limit, max_root_step_m=linear_limit)

    def finish(classification, reason):
        return GeometryPreflightResult(classification == "SAMPLED_CLEAR", classification, reason,
            violations, minimum, counts, samples_checked=len(parameters),
            sample_parameters=tuple(parameters), bounds=bounds)

    def sample(pose, policy, parameter):
        nonlocal minimum
        if len(parameters) >= max_samples:
            return finish("UNCERTIFIED", "max_samples exhausted; remaining path geometry is unassessed")
        result = inspect(pose, policy)
        parameters.append(parameter)
        for key, value in result.pair_counts.items():
            counts[key] = max(counts.get(key, 0), value) if key.endswith("geoms") else counts.get(key, 0) + value
        if result.minimum_clearance_m is not None:
            minimum = result.minimum_clearance_m if minimum is None else min(minimum, result.minimum_clearance_m)
        violations.extend(replace(v, path_parameter=parameter) for v in result.violations)
        return None if result.feasible else finish(result.classification, result.reason)

    def delta_between(a, b):
        tangent = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, tangent, 1., a, b)
        angular = linear = 0.
        for kind, address in zip(model.jnt_type, model.jnt_dofadr):
            kind = int(kind)
            address = int(address)
            if kind == mujoco.mjtJoint.mjJNT_FREE:
                linear = max(linear, math.hypot(*tangent[address:address + 3]))
                angular = max(angular, math.hypot(*tangent[address + 3:address + 6]))
            elif kind == mujoco.mjtJoint.mjJNT_BALL:
                angular = max(angular, math.hypot(*tangent[address:address + 3]))
            elif kind == mujoco.mjtJoint.mjJNT_SLIDE:
                linear = max(linear, abs(float(tangent[address])))
            else:
                angular = max(angular, abs(float(tangent[address])))
        if not np.isfinite(tangent).all() or not math.isfinite(angular + linear):
            raise ValueError("Path tangent is outside the finite numerical domain")
        return tangent, angular, linear

    segments = []
    for index in range(len(rows) - 1):
        _, angular, linear = delta_between(rows[index], rows[index + 1])
        bounds["largest_joint_delta_rad"] = max(bounds["largest_joint_delta_rad"], angular)
        bounds["largest_root_delta_m"] = max(bounds["largest_root_delta_m"], linear)
        segments.append((rows[index], rows[index + 1], float(index), float(index + 1), rules[index] & rules[index + 1]))
    for index, pose in enumerate(rows):
        failure = sample(pose, rules[index], float(index))
        if failure is not None:
            return failure
    for segment in segments:
        pending = [segment]
        while pending:
            a, b, begin, end, policy = pending.pop()
            tangent, angular, linear = delta_between(a, b)
            middle = (begin + end) / 2
            if middle == begin or middle == end:
                return finish("UNCERTIFIED", "Path subdivision reached floating-point resolution")
            midpoint = a.copy()
            mujoco.mj_integratePos(model, midpoint, tangent, .5)
            failure = sample(midpoint, policy, middle)
            if failure is not None:
                return failure
            if angular > angular_limit or linear > linear_limit:
                pending.extend(((midpoint, b, middle, end, policy), (a, midpoint, begin, middle, policy)))
            else:
                bounds["largest_sample_joint_delta_rad"] = max(bounds["largest_sample_joint_delta_rad"], angular / 2)
                bounds["largest_sample_root_delta_m"] = max(bounds["largest_sample_root_delta_m"], linear / 2)
    return finish("SAMPLED_CLEAR", "Bounded sampled geometry only; continuous clearance and dynamic feasibility are NOT certified")


@dataclass(frozen=True)
class GeomClearanceEnvelope:
    geom: str
    bounding_radius_m: float | None
    root_joint: str | None
    root_lever_m: float
    hinge_levers_m: Mapping[str, float]
    tracking_error_m: float
    sample_gap_motion_m: float

    def __post_init__(self):
        object.__setattr__(self, "hinge_levers_m", MappingProxyType(dict(self.hinge_levers_m)))

    def to_dict(self):
        return dict(geom=self.geom, bounding_radius_m=self.bounding_radius_m, root_joint=self.root_joint,
                    root_lever_m=self.root_lever_m, hinge_levers_m=dict(self.hinge_levers_m),
                    tracking_error_m=self.tracking_error_m, sample_gap_motion_m=self.sample_gap_motion_m)


@dataclass(frozen=True)
class ClearanceEnvelopePair:
    geoms: tuple[str, str]
    category: str
    explicit: bool
    intended: bool
    nominal_distances_m: tuple[float | None, ...]
    lower_bound_m: float | None
    common_root_cancelled: bool
    classification: str


@dataclass(frozen=True)
class ClearanceEnvelopeResult:
    feasible: bool
    classification: str
    reason: str
    nominal_results: tuple[GeometryPreflightResult, ...]
    geom_bounds: tuple[GeomClearanceEnvelope, ...]
    pair_inventory: tuple[ClearanceEnvelopePair, ...]
    minimum_robust_clearance_m: float | None
    worst_pair: tuple[str, str] | None
    bounds: Mapping[str, float]
    reference_interpolation: str
    assumptions: tuple[str, ...]
    continuous_certified: bool = False

    def __post_init__(self):
        for name in ("nominal_results", "geom_bounds", "pair_inventory", "assumptions"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "bounds", MappingProxyType(dict(self.bounds)))

    def to_dict(self):
        return dict(feasible=self.feasible, classification=self.classification, reason=self.reason,
                    nominal_results=[r.to_dict() for r in self.nominal_results],
                    geom_bounds=[g.to_dict() for g in self.geom_bounds],
                    pair_inventory=[asdict(p) for p in self.pair_inventory],
                    minimum_robust_clearance_m=self.minimum_robust_clearance_m, worst_pair=self.worst_pair,
                    bounds=dict(self.bounds), reference_interpolation=self.reference_interpolation,
                    assumptions=self.assumptions, continuous_certified=self.continuous_certified)


def assess_pose_clearance_envelope(model, qpos, allowed_pairs=(), *, root_translation_error_m=0.,
                                   root_rotation_error_rad=0., hinge_error_bounds_rad=0., clearance_m=0.,
                                   numeric_uncertainty_m=1e-6, penetration_tolerance_m=1e-6,
                                   intended_penetration_m=.001):
    """Conditionally bound every retained unintended pair, never physical tracking.

    Root bounds apply to EACH top-level free joint: Euclidean position error and
    shortest SO(3) orientation error. Hinge bounds are absolute scalar qpos errors,
    either one uniform scalar or an exhaustive mapping of exact hinge names.
    Omitted bounds default to explicitly assumed zero, NOT measured zero error.
    Only rigid primitive geoms with fixed/hinge/top-level-free chains are supported.

    An unintended pair passes only if nominal distance - both point displacement
    bounds - numeric_uncertainty_m >= clearance_m, without a roundoff waiver.
    The declared numerical uncertainty must cover distance/FK/envelope arithmetic
    error; this API does not prove that assumption about the native engine.
    Intended pairs retain ONLY the original nominal strict penetration check.
    They never certify robust penetration, support, capture or contact maintenance.
    A failed bound is local insufficient evidence, not global infeasibility.
    """
    return _assess_clearance_envelope(model, (qpos,), allowed_pairs,
        root_translation_error_m, root_rotation_error_rad, hinge_error_bounds_rad, clearance_m,
        numeric_uncertainty_m, penetration_tolerance_m, intended_penetration_m)


def assess_segment_clearance_envelope(model, start_qpos, end_qpos, allowed_pairs=(), *,
                                      root_translation_error_m=0., root_rotation_error_rad=0.,
                                      hinge_error_bounds_rad=0., clearance_m=0., numeric_uncertainty_m=1e-6,
                                      penetration_tolerance_m=1e-6, intended_penetration_m=.001):
    """Bound one explicitly defined reference segment using two static inspections.

    Root translation is linear, root orientation follows a shortest SO(3) geodesic
    (either geodesic at exactly pi), and hinges interpolate raw, UNWRAPPED qpos
    linearly. Half the ACTUAL endpoint deltas bound motion to the nearest endpoint;
    the smaller endpoint distance is reduced by both geom motion/error bounds.
    Large hinge revolutions are never reduced modulo 2*pi. Arbitrary paths through
    these endpoints, including unrelated sampled midpoints, are NOT covered.
    Bounds must hold at EVERY interpolation parameter, not only at the endpoints.
    Use the intersection of endpoint contact permissions for allowed_pairs; never
    union source/target intentions. There is no automatic foot/target exemption.

    Continuous certification is conditional geometry only and is false if any
    intended pair exists: its strict penetration check is endpoint-only. A pass
    still bounds continuous UNINTENDED separation in that case, not robust support.
    No sample refinement, native step, force solve, or dynamic prediction is used.
    """
    return _assess_clearance_envelope(model, (start_qpos, end_qpos), allowed_pairs,
        root_translation_error_m, root_rotation_error_rad, hinge_error_bounds_rad, clearance_m,
        numeric_uncertainty_m, penetration_tolerance_m, intended_penetration_m)


def _assess_clearance_envelope(model, qposes, allowed_pairs, translation, rotation, hinge_errors,
                               clearance, uncertainty, tolerance, intended_limit):
    translation = _number(translation, "root_translation_error_m")
    rotation = _number(rotation, "root_rotation_error_rad")
    clearance = _number(clearance, "clearance_m")
    uncertainty = _number(uncertainty, "numeric_uncertainty_m")
    tolerance = _number(tolerance, "penetration_tolerance_m")
    intended_limit = _number(intended_limit, "intended_penetration_m", positive=True)
    poses = tuple(_pose(model, pose) for pose in qposes)
    allowed = _allowed_pairs(model, allowed_pairs)
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = {j: model.joint(j).name or f"joint#{j}" for j in range(model.njnt)}
    if isinstance(hinge_errors, Mapping):
        if (any(not model.joint(j).name for j in hinges)
                or set(hinge_errors) != {names[j] for j in hinges}):
            raise ValueError("hinge_error_bounds_rad must map EVERY exact compiled hinge name")
        errors = {j: _number(hinge_errors[names[j]], f"hinge error {names[j]}") for j in hinges}
    else:
        uniform = _number(hinge_errors, "hinge_error_bounds_rad")
        errors = dict.fromkeys(hinges, uniform)
    bounds = dict(root_translation_error_m=translation, root_rotation_error_rad=rotation,
                  clearance_m=clearance, numeric_uncertainty_m=uncertainty,
                  penetration_tolerance_m=tolerance, intended_penetration_m=intended_limit)
    bounds.update({f"hinge_error_rad/{names[j]}": error for j, error in errors.items()})
    segment = len(poses) == 2
    interpolation = ("t in [0,1]: root translation linear; root rotation shortest SO(3) geodesic; "
                     "hinges raw unwrapped linear qpos; nearest endpoint half-gap bound" if segment else "single pose")
    assumptions = (
        "Conditional rigid geometry for retained compiled masks/exclusions/explicit pairs only; not global infeasibility.",
        "Declared error bounds hold simultaneously at every assessed reference parameter; future physical tracking is NOT guaranteed.",
        "Declared numeric_uncertainty_m bounds signed-distance, FK and envelope arithmetic error; not established by this API.",
        "Global chain levers include body offsets, joint-anchor offsets and entire geom bounding radii, valid for all hinge angles.",
        "Intended pairs receive original strict nominal penetration checks only; NOT robust penetration/support/capture certificates.",
        "Only a proven common free-root rigid transform cancels for self pairs; hinge effects are safely overapproximated.",
        "Segment coverage applies ONLY to reference_interpolation, not arbitrary paths through samples or node midpoints.")
    records = {}
    inspect = _inspector(model, clearance, tolerance, intended_limit, pair_records=records)
    nominal, snapshots = [], []
    for pose in poses:
        nominal.append(inspect(pose, allowed))
        snapshots.append(dict(records))
    issues = []
    root_deltas, hinge_deltas = {}, dict.fromkeys(hinges, 0.)
    for j in range(model.njnt):
        kind, body = int(model.jnt_type[j]), int(model.jnt_bodyid[j])
        address = int(model.jnt_qposadr[j])
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            if model.body_parentid[body] != 0 or model.body_jntnum[body] != 1:
                issues.append("Free joints must be sole joints on world-child roots")
            linear = angular = 0.
            if segment:
                linear = math.hypot(*(poses[1][address:address + 3] - poses[0][address:address + 3]))
                a, b = (pose[address + 3:address + 7] for pose in poses)
                a, b = a / math.hypot(*a), b / math.hypot(*b)
                b = b if np.dot(a, b) >= 0 else -b
                angular = 4 * math.atan2(math.hypot(*(a - b)), math.hypot(*(a + b)))
            root_deltas[j] = (linear / 2, angular / 2)
            bounds[f"root_translation_delta_m/{names[j]}"] = linear
            bounds[f"root_rotation_delta_rad/{names[j]}"] = angular
        elif kind == mujoco.mjtJoint.mjJNT_HINGE:
            if not math.isclose(math.hypot(*model.jnt_axis[j]), 1., rel_tol=0., abs_tol=1e-8):
                issues.append("Hinge axes must be unit length")
            if segment:
                hinge_deltas[j] = abs(float(poses[1][address]) - float(poses[0][address])) / 2
            bounds[f"hinge_delta_rad/{names[j]}"] = 2 * hinge_deltas[j]
        else:
            issues.append("Only fixed, hinge and top-level free joint chains are supported")
    if not all(math.isfinite(value) for value in bounds.values()):
        raise ValueError("Envelope/interval bounds are outside the finite numerical domain")

    geom_bounds, contributions = {}, {}
    relevant = sorted({g for pair in records for g in pair})
    supported_chains = not issues
    for g in relevant:
        if not supported_chains:
            continue
        kind, size = int(model.geom_type[g]), model.geom_size[g]
        radius = None
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            radius = float(size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            radius = float(size[0]) + float(size[1])
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            radius = float(max(size))
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius = math.hypot(float(size[0]), float(size[1]))
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            radius = math.hypot(*size)
        body = int(model.geom_bodyid[g])
        fixed = model.body_weldid[body] == 0
        if radius is None and not (fixed and kind == mujoco.mjtGeom.mjGEOM_PLANE):
            issues.append(f"Unsupported bounding geometry: {model.geom(g).name or f'geom#{g}'}")
            continue
        if radius is not None:
            radius = max(radius, float(model.geom_rbound[g]))
        root, root_lever, levers = None, 0., {}
        reach = math.hypot(*model.geom_pos[g]) + (radius or 0.)
        while body and not fixed:
            start, count = int(model.body_jntadr[body]), int(model.body_jntnum[body])
            for j in reversed(range(start, start + count)):
                if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    root, root_lever = j, reach
                elif model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                    anchor = math.hypot(*model.jnt_pos[j])
                    # T(p) R T(-p): lever <= reach+|p|, new reach <= reach+2|p|.
                    # Reversing joint order includes all later same-body hinges.
                    levers[j] = reach + anchor
                    reach += 2 * anchor
            if root is not None:
                break
            reach += math.hypot(*model.body_pos[body])
            body = int(model.body_parentid[body])

        def displacement(linear, angular, angles):
            # A rotation through any angle <= theta has chord <= 2*r*sin(min(theta,pi)/2).
            try:
                return math.fsum([linear, 2 * root_lever * math.sin(min(angular, math.pi) / 2),
                    *(2 * lever * math.sin(min(angles[j], math.pi) / 2) for j, lever in levers.items())])
            except OverflowError:
                return math.inf

        error = displacement(translation if root is not None else 0., rotation if root is not None else 0., errors)
        linear, angular = root_deltas.get(root, (0., 0.))
        motion = displacement(linear, angular, hinge_deltas)
        # Compute root-free sums directly, avoiding subtraction/cancellation roundoff.
        internal_error = displacement(0., 0., errors)
        internal_motion = displacement(0., 0., hinge_deltas)
        values = (reach, root_lever, error, motion, internal_error, internal_motion, *levers.values())
        if not all(math.isfinite(value) for value in values):
            issues.append("Nonfinite articulated displacement bound")
            continue
        name = model.geom(g).name or f"geom#{g}"
        geom_bounds[g] = GeomClearanceEnvelope(name, radius, names[root] if root is not None else None,
            root_lever, {names[j]: lever for j, lever in levers.items()}, error, motion)
        contributions[g] = (root, internal_error + internal_motion)

    inventory, minimum, worst = [], None, None
    for a, b in records:
        samples = [snapshot[a, b] for snapshot in snapshots]
        distances = tuple(sample.distance_m if sample is not None else None for sample in samples)
        record = next((sample for sample in samples if sample is not None), None)
        intended = (a, b) in allowed
        category = ("world" if 0 in model.body_weldid[model.geom_bodyid[[a, b]]] else "self")
        explicit = bool(record.explicit) if record is not None else any(
            {int(x), int(y)} == {a, b} for x, y in zip(model.pair_geom1, model.pair_geom2))
        common = (a in contributions and b in contributions and contributions[a][0] is not None
                  and contributions[a][0] == contributions[b][0])
        lower = None
        classification = "INTENDED_NOMINAL_ONLY" if intended else "UNCERTIFIED"
        if not intended and a in geom_bounds and b in geom_bounds and all(d is not None for d in distances):
            shrink = (contributions[a][1] + contributions[b][1] if common else
                      sum(geom_bounds[g].tracking_error_m + geom_bounds[g].sample_gap_motion_m for g in (a, b)))
            lower = min(distances) - shrink - uncertainty
            if math.isfinite(lower):
                classification = "CONDITIONALLY_CLEAR" if lower >= clearance else "INSUFFICIENT_ROBUST_CLEARANCE"
                if minimum is None or lower < minimum:
                    minimum, worst = lower, (model.geom(a).name or f"geom#{a}", model.geom(b).name or f"geom#{b}")
            else:
                lower = None
                issues.append("Nonfinite pair clearance bound")
        if any(sample is None or sample.classification == "UNCERTIFIED" for sample in samples):
            classification = "UNCERTIFIED"
        inventory.append(ClearanceEnvelopePair(
            tuple(model.geom(g).name or f"geom#{g}" for g in (a, b)), category, explicit, intended,
            distances, lower, bool(common), classification))
    uncertified = (bool(issues) or any(r.classification == "UNCERTIFIED" for r in nominal)
                   or any(p.classification == "UNCERTIFIED" for p in inventory))
    if uncertified:
        minimum, worst = None, None
    clear = (not uncertified and all(r.feasible for r in nominal)
             and all(p.intended or p.classification == "CONDITIONALLY_CLEAR" for p in inventory))
    classification = "UNCERTIFIED" if uncertified else "CONDITIONALLY_CLEAR" if clear else "INSUFFICIENT_ROBUST_CLEARANCE"
    reason = ("Conditional clearance of retained unintended pairs under declared errors/interpolation only; "
              "intended checks are nominal only; no future tracking/support guarantee" if clear else
              "; ".join(dict.fromkeys([*issues, *(r.reason for r in nominal if not r.feasible)]))
              or "Declared error/sample-gap envelope does not establish the original clearance margin; not global infeasibility")
    return ClearanceEnvelopeResult(clear, classification, reason, tuple(nominal), tuple(geom_bounds.values()),
        tuple(inventory), minimum, worst, bounds, interpolation, assumptions,
        continuous_certified=bool(segment and clear and not any(p.intended for p in inventory)))
