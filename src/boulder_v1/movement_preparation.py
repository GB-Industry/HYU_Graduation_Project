"""Task-conditioned movement preparation contracts, with no engine dependencies.

Goals describe parameters, not measured state or a prescribed technique. Source
contacts/geometry are never edited. Scenario names are coverage labels only.
``validate_goal`` and ``goal_arrays`` run on the host; the feature, region and
phase arithmetic supports NumPy and jax.numpy, including jit/vmap. Before using
traced arithmetic, the caller must host-validate root frames and supply actual
measured readiness/support evidence. Nothing here certifies physical validity.

Frames have world-space columns (tangent, bitangent, normal); the tangent is the
projection of the least-normal-aligned Cartesian axis, ties X then Y then Z.
BOX half sizes use those axes. A prospective contact is metadata, NOT a target
collision object or a required landing. Its reach margin is only a NECESSARY
outer-reach check, never future ROM, collision or support certification.
"""

import hashlib
import json
import math
from numbers import Real

import numpy as np


SCHEMA = "movement_preparation_goal_v1"
SCENARIOS = ("near_hold", "wide_lateral", "cross_body", "asymmetric_support", "rest", "recovery")
OBJECTIVES = ("redistribution", "unload", "rest", "recovery")
GOAL_KINDS = ("next_contact", "preparation_region")
LIMBS = ("LH", "RH", "LF", "RF", "PELVIS")
TARGET_FEET = ("LF", "RF")
SOURCE_LIMBS = LIMBS[:4]
PHASE_NAMES = ("movement_preparation", "contact_transition", "post_movement_stabilization")
PHASE_INDICES = {name: index for index, name in enumerate(PHASE_NAMES)}
MOVEMENT_PREPARATION, CONTACT_TRANSITION, POST_MOVEMENT_STABILIZATION = range(3)
MIN_STABLE_WINDOW_S = 0.5
UNLOAD_GAP_MIN_M = 0.0002  # Strictly greater, not greater-or-equal.
UNLOAD_NORMAL_MAX_N = 1.0
UNLOAD_CONTACT_COUNT = 0
PERTURBATION = dict(kind="motor_only_waist_pulse", start_s=2., end_s=2.1,
    capacity_fraction=.05, recovery_ready_s=.5)
QUALITY_MEASUREMENTS = dict(id="movement_preparation_quality_v1",
    absolute_integrals="sum_integral_abs_actual_motor_torque_Nm_s",
    normalized_integrals="sum_integral_abs_actual_motor_torque_over_compiled_capacity_s",
    group_peaks="maximum_in_time_L2_norm_of_actual_group_motor_torque_Nm",
    jerk="integral_squared_joint_jerk_after_0.05s_exponential_acceleration_filter_rad2_s5",
    groups="compiled_upper_motor_mask_and_leg_motor_mask_waist_reported_separately",
    final_stable_quality="unknown_no_universal_configuration_score")

FEATURE_NAMES = (
    "kind_next_contact", "kind_preparation_region",
    "scenario_near_hold", "scenario_wide_lateral", "scenario_cross_body",
    "scenario_asymmetric_support", "scenario_rest", "scenario_recovery",
    "objective_redistribution", "objective_unload", "objective_rest", "objective_recovery",
    "next_limb_LH", "next_limb_RH", "next_limb_LF", "next_limb_RF", "next_limb_PELVIS",
    "target_foot_LF", "target_foot_RF",
    "phase_movement_preparation", "phase_contact_transition", "phase_post_movement_stabilization",
    "body_relative_position_x_m", "body_relative_position_y_m", "body_relative_position_z_m",
    "body_relative_normal_x", "body_relative_normal_y", "body_relative_normal_z",
    "body_relative_frame_r00", "body_relative_frame_r01", "body_relative_frame_r02",
    "body_relative_frame_r10", "body_relative_frame_r11", "body_relative_frame_r12",
    "body_relative_frame_r20", "body_relative_frame_r21", "body_relative_frame_r22",
    "half_size_x_m", "half_size_y_m", "half_size_z_m",
    "desired_force_ratio", "minimum_reach_margin_m", "stable_window_s", "contact_free_required",
    "reach_margin_m", "goal_ready_window_s", "preparation_region_valid",
)
FEATURE_SIZE = 47
FEATURE_INDICES = {name: index for index, name in enumerate(FEATURE_NAMES)}

_FALSE_FLAGS = ("target_landing_required", "target_collision_object", "physical_qualified",
                "future_rom_certified", "future_collision_certified", "support_certified")
_READINESS_KEYS = ("reach_margin_m", "goal_ready_window_s", "preparation_region_valid")
_CONTEXT_KEYS = ("layout_geometry_id", "source_contacts_sha256", "physical_constraints_sha256")


def movement_reward_spec(profile="v1", reward_scale=.02):
    """Return a fresh reward declaration; profiles never alter physical gates.

    V1 retains its original metadata exactly. progress_v2 replaces the dense
    force-level reward with discounted potential differences, with zero next
    potential at terminal outcomes. Quality costs remain reporting only.
    """
    if profile == "v1":
        return dict(id="movement_preparation_task_reward_v1", valid_support_per_s=1.,
            measured_force_progress_per_s=2., preparation_ready_per_s=1., attained_per_s=6.,
            physical_failure_base=100., physical_failure_remaining_per_s=50., task_miss=10.,
            learning_reward_scale=reward_scale, quality_costs="report_only_no_universal_penalties")
    if profile == "progress_v2":
        return dict(id="movement_preparation_progress_reward_v2", valid_support_per_s=1.,
            preparation_ready_per_s=1., attained_per_s=20., measured_force_potential_gain=30.,
            potential_discount_per_0_02s=.999, physical_failure_base=100.,
            physical_failure_remaining_per_s=0., task_miss=10.,
            learning_reward_scale=reward_scale, quality_costs="report_only_no_universal_penalties")
    raise ValueError("reward_profile must be 'v1' or 'progress_v2'")


def _keys(value, allowed, required, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a dict")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    unknown, missing = set(value) - set(allowed), set(required) - set(value)
    if unknown or missing:
        raise ValueError(f"{label}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")


def _number(value, label, minimum=None, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{label} must be a finite number") from error
    if not math.isfinite(result) or abs(result) > float(np.finfo(np.float32).max):
        raise ValueError(f"{label} must be finite and float32-representable")
    if ((minimum is not None and result < minimum)
            or (maximum is not None and result > maximum)):
        raise ValueError(f"{label} outside [{minimum}, {maximum}]")
    return 0.0 if result == 0 else result


def _vector(value, label):
    if not isinstance(value, (list, tuple, np.ndarray)) or np.shape(value) != (3,):
        raise ValueError(f"{label} must have shape (3,)")
    return [_number(item, label) for item in value]


def _identifier(value, label, sha256=False):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a nonempty, unpadded string")
    if sha256:
        if len(value) != 64 or any(char not in "0123456789abcdefABCDEF" for char in value):
            raise ValueError(f"{label} must be a SHA-256 hex digest")
        return value.lower()
    return value


def validate_goal(goal):
    """Return a new, strict, finite JSON dict; never mutate the input.

    Required: schema, id, scenario, objective, target_foot and exactly one target.
    next_contact: limb LH/RH/LF/RF, position_m3, normal3, half_size_m3.
    preparation_region: limb PELVIS, center_m3, normal3, half_size_m3.
    Optional target shape is BOX only. Nonzero normals are normalized.

    Optional desired_force_ratio defaults to .5 (0 for unload, 1 for rest/recovery),
    range [0, 1]; unload MUST be 0 and rest/recovery MUST be 1.
    stable_window_s defaults to .5 and cannot be smaller.
    minimum_reach_margin_m defaults to 0, range [0, .2]. contact_free_required
    is derived from objective and cannot override unload. Release requires ALL
    measured gap > .0002 m, normal resultant <= 1 N, assembled contacts == 0;
    those thresholds are constants, not accepted goal knobs.

    required_source_contacts is an initial-contact requirement, default all four;
    rest/recovery cannot weaken it. Main must check actual source/support contacts,
    stability, root state, and objective-specific reach/region readiness. The
    measured pelvis (not a virtual root target) must lie inside a declared region.

    Optional context accepts only layout_geometry_id, source_contacts_sha256 and
    physical_constraints_sha256. All supplied context/parameters, including the
    caller's id, are hashed by goal_id; measured state is deliberately not a goal
    parameter. Independent start-state matching belongs to compare_strategies.
    Qualification/landing flags are false-only. Unknown keys, including technique,
    direction, quality weights and editable physical thresholds, are rejected.
    """
    required = ("schema", "id", "scenario", "objective", "target_foot")
    optional = (*GOAL_KINDS, "desired_force_ratio", "stable_window_s", "minimum_reach_margin_m",
                "contact_free_required", "required_source_contacts", "context", "readiness_scope",
                *_FALSE_FLAGS)
    _keys(goal, (*required, *optional), required, "goal")
    if goal["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA}")
    result = {"schema": SCHEMA, "id": _identifier(goal["id"], "id")}
    for key, choices in (("scenario", SCENARIOS), ("objective", OBJECTIVES), ("target_foot", TARGET_FEET)):
        if not isinstance(goal[key], str) or goal[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
        result[key] = goal[key]
    kinds = [kind for kind in GOAL_KINDS if kind in goal]
    if len(kinds) != 1:
        raise ValueError("exactly one of next_contact or preparation_region is required")
    kind = kinds[0]
    position_key = "position_m3" if kind == "next_contact" else "center_m3"
    target = goal[kind]
    target_required = ("limb", position_key, "normal3", "half_size_m3")
    _keys(target, (*target_required, "shape"), target_required, kind)
    allowed_limbs = SOURCE_LIMBS if kind == "next_contact" else ("PELVIS",)
    if target["limb"] not in allowed_limbs or target.get("shape", "BOX") != "BOX":
        raise ValueError(f"{kind} requires limb in {allowed_limbs} and shape BOX")
    normal = np.asarray(_vector(target["normal3"], "normal3"), dtype=float)
    scale = np.max(np.abs(normal))
    if scale == 0:
        raise ValueError("normal3 cannot be zero")
    scaled = normal / scale
    scaled_norm = np.linalg.norm(scaled)
    norm = scale * scaled_norm
    # Preserve normalized JSON exactly on revalidation, hence stable hashes.
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-12):
        normal = scaled / scaled_norm
    half_size = _vector(target["half_size_m3"], "half_size_m3")
    if any(size <= 0 or np.float32(size) == 0 for size in half_size):
        raise ValueError("BOX half_size_m3 must be strictly positive")
    result[kind] = {"limb": target["limb"], position_key: _vector(target[position_key], position_key),
                    "normal3": [0.0 if item == 0 else float(item) for item in normal],
                    "half_size_m3": half_size, "shape": "BOX"}
    unload = result["objective"] == "unload"
    supported = result["objective"] in ("rest", "recovery")
    ratio = _number(goal.get("desired_force_ratio", 0.0 if unload else 1.0 if supported else 0.5), "desired_force_ratio", 0, 1)
    if unload and ratio != 0:
        raise ValueError("unload desired_force_ratio must be 0")
    if supported and ratio != 1:
        raise ValueError("rest/recovery require supported contact, not a force-reduction objective")
    result["desired_force_ratio"] = ratio
    result["minimum_reach_margin_m"] = _number(goal.get("minimum_reach_margin_m", 0),
                                               "minimum_reach_margin_m", 0, 0.2)
    result["stable_window_s"] = _number(goal.get("stable_window_s", MIN_STABLE_WINDOW_S),
                                        "stable_window_s", MIN_STABLE_WINDOW_S)
    if "contact_free_required" in goal and (type(goal["contact_free_required"]) is not bool
                                             or goal["contact_free_required"] != unload):
        raise ValueError("contact_free_required is derived from the objective")
    result["contact_free_required"] = unload
    source = goal.get("required_source_contacts", list(SOURCE_LIMBS))
    if (not isinstance(source, (list, tuple)) or not source
            or any(not isinstance(limb, str) or limb not in SOURCE_LIMBS for limb in source)
            or len(set(source)) != len(source)):
        raise ValueError("required_source_contacts must be distinct source limbs")
    if result["objective"] in ("rest", "recovery") and set(source) != set(SOURCE_LIMBS):
        raise ValueError("rest/recovery require all four source contacts")
    result["required_source_contacts"] = [limb for limb in SOURCE_LIMBS if limb in source]
    context = goal.get("context", {})
    _keys(context, _CONTEXT_KEYS, (), "context")
    result["context"] = {key: _identifier(context[key], key, key.endswith("sha256"))
                         for key in _CONTEXT_KEYS if key in context}
    scope = "outer_reach_only" if kind == "next_contact" else "measured_pelvis_inside_oriented_box"
    if goal.get("readiness_scope", scope) != scope:
        raise ValueError(f"readiness_scope must be {scope}")
    result["readiness_scope"] = scope
    for flag in _FALSE_FLAGS:
        if flag in goal and goal[flag] is not False:
            raise ValueError(f"{flag} must be false")
        result[flag] = False
    return result


def goal_id(goal):
    """SHA-256 of every normalized goal parameter/context, not runtime state."""
    encoded = json.dumps(validate_goal(goal), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _frame(normal):
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = axis - np.dot(axis, normal) * normal
    tangent /= np.linalg.norm(tangent)
    return np.stack((tangent, np.cross(normal, tangent), normal), axis=-1)


def goal_arrays(goals, xp=np):
    """Host-validate a sequence and pack numeric-only arrays, batch axis N.

    Exact keys/shapes: kind_codes, scenario_codes, objective_codes,
    next_limb_codes, target_foot_codes (N int32, ordered by module constants);
    target_positions_m, target_normals, target_half_sizes_m (N,3 float32);
    target_frames (N,3,3 float32, columns in world coordinates);
    desired_force_ratios, minimum_reach_margins_m, stable_windows_s (N float32);
    contact_free_required, requires_outer_reach, requires_preparation_region
    (N bool); required_source_contact_mask (N,4 bool, LH/RH/LF/RF).
    unload_gap_min_m, unload_normal_max_N (N float32), unload_contact_count
    (N int32) and unload_gap_strict (N bool) expose the immutable release spec.
    Goal digests are intentionally separate, not JAX-incompatible string arrays.
    This host packing function is not intended to be jitted.
    """
    normalized = [validate_goal(goal) for goal in goals]
    count = len(normalized)
    kinds = [0 if "next_contact" in goal else 1 for goal in normalized]
    targets = [goal[GOAL_KINDS[kind]] for goal, kind in zip(normalized, kinds)]
    result = {}
    for key, values in (
        ("kind_codes", kinds),
        ("scenario_codes", [SCENARIOS.index(goal["scenario"]) for goal in normalized]),
        ("objective_codes", [OBJECTIVES.index(goal["objective"]) for goal in normalized]),
        ("next_limb_codes", [LIMBS.index(target["limb"]) for target in targets]),
        ("target_foot_codes", [TARGET_FEET.index(goal["target_foot"]) for goal in normalized]),
    ):
        result[key] = xp.asarray(values, dtype=xp.int32)
    for key, values, shape in (
        ("target_positions_m", [target["position_m3" if kind == 0 else "center_m3"]
                                for target, kind in zip(targets, kinds)], (count, 3)),
        ("target_normals", [target["normal3"] for target in targets], (count, 3)),
        ("target_frames", [_frame(target["normal3"]) for target in targets], (count, 3, 3)),
        ("target_half_sizes_m", [target["half_size_m3"] for target in targets], (count, 3)),
        ("desired_force_ratios", [goal["desired_force_ratio"] for goal in normalized], (count,)),
        ("minimum_reach_margins_m", [goal["minimum_reach_margin_m"] for goal in normalized], (count,)),
        ("stable_windows_s", [goal["stable_window_s"] for goal in normalized], (count,)),
    ):
        result[key] = xp.asarray(np.asarray(values).reshape(shape), dtype=xp.float32)
    for key, values, shape in (
        ("contact_free_required", [goal["contact_free_required"] for goal in normalized], (count,)),
        ("requires_outer_reach", [kind == 0 for kind in kinds], (count,)),
        ("requires_preparation_region", [kind == 1 for kind in kinds], (count,)),
        ("required_source_contact_mask", [[limb in goal["required_source_contacts"] for limb in SOURCE_LIMBS]
                                          for goal in normalized], (count, 4)),
    ):
        result[key] = xp.asarray(np.asarray(values).reshape(shape), dtype=xp.bool_)
    result["unload_gap_min_m"] = xp.full((count,), UNLOAD_GAP_MIN_M, dtype=xp.float32)
    result["unload_normal_max_N"] = xp.full((count,), UNLOAD_NORMAL_MAX_N, dtype=xp.float32)
    result["unload_contact_count"] = xp.full((count,), UNLOAD_CONTACT_COUNT, dtype=xp.int32)
    result["unload_gap_strict"] = xp.ones((count,), dtype=xp.bool_)
    return result


def validate_root_frame(root_position, root_rotation):
    """Host-only: require finite (...,3) position and proper unit (...,3,3) R.

    R maps body to world. Reject reflections, scale, and invalid rotations rather
    than silently repairing measured state. JAX callers must call this outside jit.
    """
    position, rotation = np.asarray(root_position, dtype=float), np.asarray(root_rotation, dtype=float)
    if position.shape[-1:] != (3,) or rotation.shape[-2:] != (3, 3):
        raise ValueError("root_position/root_rotation must end in (3,)/(3,3)")
    np.broadcast_shapes(position.shape[:-1], rotation.shape[:-2])
    if (not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation))
            or np.any(np.abs(position) > float(np.finfo(np.float32).max))):
        raise ValueError("root frame must be finite and float32-representable")
    if (np.any(np.abs(rotation) > 1 + 1e-5)
            or not np.allclose(np.swapaxes(rotation, -1, -2) @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5, rtol=0)):
        raise ValueError("root_rotation must be proper orthonormal (determinant +1)")
    return position, rotation


def goal_features(arrays, root_position, root_rotation, phase, readiness=None, xp=np):
    """Return exactly FEATURE_SIZE=47 float32 features, with broadcast batch axes.

    The first 44 are goal/phase/body-relative geometry in FEATURE_NAMES order.
    Frame entries are row-major R_body.T @ R_target. No directional mirroring or
    universal arm penalty is applied. phase is a measured int index 0..2, NOT time.
    Readiness, when supplied, requires all three keys: reach_margin_m (possibly
    negative), goal_ready_window_s (nonnegative), preparation_region_valid (bool).
    These always occupy the final three slots; omitted readiness yields zeros,
    meaning unavailable evidence, NOT a success declaration. Region validity must
    be measured using the actual pelvis, e.g. preparation_region_contains.

    The NumPy path validates measured inputs on the host. The JAX path is solely
    array arithmetic and static shape/key handling; callers own host validation
    before tracing. Nonfinite evidence is never silently converted into readiness.
    """
    if readiness is not None:
        _keys(readiness, _READINESS_KEYS, _READINESS_KEYS, "readiness")
    if xp is np:
        validate_root_frame(root_position, root_rotation)
        phase_array = np.asarray(phase)
        if (phase_array.dtype.kind not in "iu" or np.any(phase_array < 0)
                or np.any(phase_array >= len(PHASE_NAMES))):
            raise ValueError("phase must be measured integer indices 0..2")
        if readiness is not None:
            for key in _READINESS_KEYS[:2]:
                value = np.asarray(readiness[key])
                if (value.dtype.kind not in "fiu" or not np.all(np.isfinite(value))
                        or np.any(np.abs(value) > float(np.finfo(np.float32).max))):
                    raise ValueError(f"{key} must be finite numeric evidence")
            if np.any(np.asarray(readiness["goal_ready_window_s"]) < 0):
                raise ValueError("goal_ready_window_s must be nonnegative")
            if np.asarray(readiness["preparation_region_valid"]).dtype.kind != "b":
                raise ValueError("preparation_region_valid must be boolean measured evidence")
    root = xp.asarray(root_position, dtype=xp.float32)
    rotation = xp.asarray(root_rotation, dtype=xp.float32)
    phase = xp.asarray(phase, dtype=xp.int32)
    body_rotation = xp.swapaxes(rotation, -1, -2)
    position = (body_rotation @ (arrays["target_positions_m"] - root)[..., None])[..., 0]
    normal = (body_rotation @ arrays["target_normals"][..., None])[..., 0]
    frame = body_rotation @ arrays["target_frames"]
    measured = [xp.asarray(0.0 if readiness is None else readiness[key], dtype=xp.float32)
                for key in _READINESS_KEYS]
    batch_shape = np.broadcast_shapes(position.shape[:-1], phase.shape, *(value.shape for value in measured))
    blocks = []
    for code, size in ((arrays["kind_codes"], 2), (arrays["scenario_codes"], 6),
                       (arrays["objective_codes"], 4), (arrays["next_limb_codes"], 5),
                       (arrays["target_foot_codes"], 2), (phase, 3)):
        blocks.append(xp.broadcast_to(xp.asarray(code)[..., None] == xp.arange(size), batch_shape + (size,)))
    blocks.extend((xp.broadcast_to(position, batch_shape + (3,)),
                   xp.broadcast_to(normal, batch_shape + (3,)),
                   xp.broadcast_to(frame, batch_shape + (3, 3)).reshape(batch_shape + (9,)),
                   xp.broadcast_to(arrays["target_half_sizes_m"], batch_shape + (3,))))
    scalars = [arrays[key] for key in ("desired_force_ratios", "minimum_reach_margins_m",
                                     "stable_windows_s", "contact_free_required")]
    blocks.extend(xp.broadcast_to(value, batch_shape)[..., None] for value in (*scalars, *measured))
    result = xp.concatenate(blocks, axis=-1).astype(xp.float32)
    if xp is np and not np.all(np.isfinite(result)):
        raise ValueError("features exceed finite float32 range")
    return result


def preparation_region_contains(arrays, pelvis_position, xp=np):
    """Measured pelvis inside the closed oriented BOX; false for next contacts.

    This geometric necessity does not certify source support, ROM or collisions.
    Nonfinite pelvis evidence is false (fail closed), never an inferred posture.
    """
    pelvis = xp.asarray(pelvis_position, dtype=xp.float32)
    if pelvis.shape[-1:] != (3,):
        raise ValueError("pelvis_position must end in (3,)")
    relative = pelvis - arrays["target_positions_m"]
    local = (xp.swapaxes(arrays["target_frames"], -1, -2) @ relative[..., None])[..., 0]
    return ((arrays["kind_codes"] == 1) & xp.all(xp.isfinite(pelvis), axis=-1)
            & xp.all(xp.abs(local) <= arrays["target_half_sizes_m"], axis=-1))


def classify_phase(objective, force_goal_met, contact_release_measured, stable_window_ready, xp=np):
    """Measured feedback only, int32 phase indices, with no clock progression.

    objective is an OBJECTIVES code array (or one static string). force_goal_met
    is the caller's measured objective predicate, including required reach/region
    and actual supports. For unload it is insufficient without measured release
    (strict gap > .0002 m, resultant <= 1 N, contacts == 0). Post stabilization
    needs the objective AND its continuous stable window >= goal.stable_window_s.
    A measured force-goal change or release indicates transition otherwise. These
    flags cannot be commands, virtual-root state or elapsed episode time.
    """
    if isinstance(objective, str):
        if objective not in OBJECTIVES:
            raise ValueError("unknown objective")
        objective = OBJECTIVES.index(objective)
    if xp is np:
        codes = np.asarray(objective)
        if codes.dtype.kind not in "iu" or np.any(codes < 0) or np.any(codes >= len(OBJECTIVES)):
            raise ValueError("objective must be integer OBJECTIVES codes")
        for flag in (force_goal_met, contact_release_measured, stable_window_ready):
            if np.asarray(flag).dtype.kind != "b":
                raise ValueError("phase feedback must be measured boolean flags")
    force = xp.asarray(force_goal_met, dtype=xp.bool_)
    released = xp.asarray(contact_release_measured, dtype=xp.bool_)
    actual = force & ((xp.asarray(objective) != OBJECTIVES.index("unload")) | released)
    return xp.where(actual & xp.asarray(stable_window_ready, dtype=xp.bool_), POST_MOVEMENT_STABILIZATION,
                    xp.where(force | released, CONTACT_TRANSITION, MOVEMENT_PREPARATION)).astype(xp.int32)


MATCH_SIGNATURE_FIELDS = ("start_state_sha256", "movement_goal_sha256", "layout_geometry_id",
                          "physical_constraints_sha256")
QUALITY_METRICS = (
    "arm_absolute_integral_Nm_s", "leg_absolute_integral_Nm_s",
    "arm_normalized_integral_s", "leg_normalized_integral_s",
    "arm_peak_Nm", "leg_peak_Nm", "total_work_J", "jerk_integral", "duration_s", "final_stable_quality",
)


def compare_strategies(a, b):
    """Compare like-for-like measured strategies, never a universal naturalness score.

    Each record has match_signature (all MATCH_SIGNATURE_FIELDS), physical_valid,
    task_success, optional phases {PHASE_NAMES: {QUALITY_METRICS: number/null}},
    optional totals {QUALITY_METRICS: number/null}, and optional pareto_metrics.
    Absolute integrals are integral(abs(torque)) in Nm*s; normalized integrals
    integrate abs(torque)/capacity in seconds; peaks are absolute Nm, work is
    whole-body absolute work in J. Jerk/quality definitions and normalization must
    be shared and bound by physical_constraints_sha256, never invented here.

    pareto_metrics must match in both records, e.g. {"totals.duration_s": "min",
    "totals.final_stable_quality": "max"}; phase paths are
    "phases.contact_transition.arm_peak_Nm", etc. Default {} reports measurements
    only. No weights, scalar ranking, or intrinsic judgment of arm peaks exists.
    Missing phase/whole metrics remain null/unknown, never reconstructed. Both
    physical_valid AND task_success must be exactly true before ANY efficiency
    deltas or Pareto comparison. Mismatched signatures always raise ValueError.

    Return keys: match_signature, eligible, ineligible_reasons, strategies (a/b,
    each retaining phases/totals/flags), metric_deltas_b_minus_a (null if ineligible,
    otherwise phases/totals with unknown deltas null), pareto_metrics and
    pareto_relation: ineligible/not_requested/unknown/equivalent/tradeoff/
    a_dominates/b_dominates. This is reporting, not physical qualification.
    """
    records, signatures, declarations = [], [], []
    for label, record in (("a", a), ("b", b)):
        _keys(record, ("match_signature", "physical_valid", "task_success", "phases", "totals", "pareto_metrics"),
              ("match_signature",), label)
        signature = record["match_signature"]
        _keys(signature, MATCH_SIGNATURE_FIELDS, MATCH_SIGNATURE_FIELDS, "match_signature")
        signatures.append({key: _identifier(signature[key], key, key.endswith("sha256"))
                           for key in MATCH_SIGNATURE_FIELDS})
        flags = {key: record.get(key) for key in ("physical_valid", "task_success")}
        if any(value is not None and type(value) is not bool for value in flags.values()):
            raise ValueError("physical_valid/task_success must be bool, or missing/unknown")
        phases = record.get("phases", {})
        _keys(phases, PHASE_NAMES, (), "phases")
        summary = dict(flags, phases={})
        for scope, metrics in [("totals", record.get("totals", {})),
                               *((phase, phases.get(phase, {})) for phase in PHASE_NAMES)]:
            _keys(metrics, QUALITY_METRICS, (), scope)
            normalized = {}
            for metric in QUALITY_METRICS:
                value = metrics.get(metric)
                normalized[metric] = None if value is None else _number(
                    value, metric, None if metric == "final_stable_quality" else 0)
            if scope == "totals":
                summary[scope] = normalized
            else:
                summary["phases"][scope] = normalized
        records.append(summary)
        declared = record.get("pareto_metrics", {})
        if not isinstance(declared, dict):
            raise ValueError("pareto_metrics must be a metric-path to min/max dict")
        valid_paths = {f"totals.{metric}" for metric in QUALITY_METRICS}
        valid_paths.update(f"phases.{phase}.{metric}" for phase in PHASE_NAMES for metric in QUALITY_METRICS)
        if any(path not in valid_paths or direction not in ("min", "max") for path, direction in declared.items()):
            raise ValueError("pareto_metrics requires known metric paths and min/max directions")
        declarations.append(dict(declared))
    if signatures[0] != signatures[1]:
        raise ValueError("match_signature mismatch: start state, task, layout and constraints must all match")
    if declarations[0] != declarations[1]:
        raise ValueError("pareto_metrics declarations must match")
    reasons = [f"{label}.{key}" for label, record in zip(("a", "b"), records)
               for key in ("physical_valid", "task_success") if record[key] is not True]
    result = dict(match_signature=signatures[0], eligible=not reasons, ineligible_reasons=reasons,
                  strategies=dict(zip(("a", "b"), records)), metric_deltas_b_minus_a=None,
                  pareto_metrics=declarations[0], pareto_relation="ineligible" if reasons else "not_requested")
    if reasons:
        return result
    deltas = {"totals": {}, "phases": {phase: {} for phase in PHASE_NAMES}}
    for scope in ("totals", *PHASE_NAMES):
        left = records[0]["totals"] if scope == "totals" else records[0]["phases"][scope]
        right = records[1]["totals"] if scope == "totals" else records[1]["phases"][scope]
        target = deltas["totals"] if scope == "totals" else deltas["phases"][scope]
        for metric in QUALITY_METRICS:
            target[metric] = None if left[metric] is None or right[metric] is None else right[metric] - left[metric]
    result["metric_deltas_b_minus_a"] = deltas
    signs = []
    for path, direction in declarations[0].items():
        value = deltas
        for part in path.split("."):
            value = value[part]
        if value is None:
            result["pareto_relation"] = "unknown"
            return result
        signs.append(value if direction == "min" else -value)
    if signs:
        if all(value == 0 for value in signs):
            relation = "equivalent"
        elif all(value >= 0 for value in signs):
            relation = "a_dominates"
        elif all(value <= 0 for value in signs):
            relation = "b_dominates"
        else:
            relation = "tradeoff"
        result["pareto_relation"] = relation
    return result
