"""Pure contact-task definitions and numeric observation ABI, not a controller.

All four-limb arrays use LH, RH, LF, RF. Goals are canonical END frames of
actual scene regions, never separately authored positions. No clock, command,
pose, or force estimate is evidence of a released or landed contact.
The policy ratio/availability pair encodes an unavailable or invalid selected
ratio as zero/unavailable; it does not repair sensor diagnostics or certify
physical evidence. Task predicates consume the original measured values.
"""
from copy import deepcopy
import hashlib
import json
import math

import numpy as np

from .contact_geometry import canonical_geometry
from .schema import Affordance, ContactRegion, SourceType
from .weight_shift_curriculum import geometry_id

SCHEMA = "contact_task_v1"
LIMBS = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
OPERATIONS = ("rest", "prepare", "unload", "release", "transfer", "recovery")
PHASES = ("prepare", "unloaded", "released", "landed", "stable")
POSITIVE_CONTROL_ABLATIONS = ("none", "body_only", "support_only", "combined")
POSITIVE_CONTROLLERS = ("fraction_v1", "force_feedback_v3")
ALLOCATOR_ORDER = (2, 3, 0, 1)
_FIELDS = frozenset(("schema", "id", "operation", "moving_limb", "target_hold",
    "source_contacts", "required_during", "desired_after", "desired_force_ratio",
    "stable_window_s", "target_tolerance_m", "target_landing_required"))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _identifier(value):
    return type(value) is str and bool(value) and value == value.strip()


def validate_task(task):
    """Return detached normalized JSON; reject unknown fields or forged masks.

    All fields except context/root_region are mandatory. An absent root_region
    normalizes to None; otherwise it is a world XYZ axis-aligned physical goal,
    not a joint pose or orientation prescription. Recovery retains/restores all four
    source contacts; like prepare it grants no permission to drop a support.
    Only unload fixes the ratio to .5 and release to zero; other ratios are
    explicit bounded intent, not universal foot-loading objectives.
    Context positive_control_ablation is diagnostic-only comparator metadata,
    allowed only for moving prepare/unload tasks, not a learned task feature.
    Absence preserves the existing combined comparator and task identity.
    completion_mode=event and positive_controller are moving-operation context
    only (prepare/unload/release/transfer), never actor features or constraints.
    """
    if type(task) is not dict or not _FIELDS <= task.keys() or task.keys() - _FIELDS - {"context", "root_region"}:
        raise ValueError("Require exactly the contact_task_v1 fields (optional context/root_region)")
    op, moving, source = task["operation"], task["moving_limb"], task["source_contacts"]
    if (type(task["schema"]) is not str or task["schema"] != SCHEMA or not _identifier(task["id"])
            or type(op) is not str or op not in OPERATIONS):
        raise ValueError("Invalid task schema, id or operation")
    if type(source) is not dict or set(source) != set(LIMBS) or not all(_identifier(h) for h in source.values()):
        raise ValueError("source_contacts must name all four actual hold IDs")
    if op == "rest":
        if moving is not None or task["target_hold"] is not None:
            raise ValueError("Rest has no selected limb or target")
    elif type(moving) is not str or moving not in LIMBS or not _identifier(task["target_hold"]):
        raise ValueError("Non-rest tasks require a limb and actual target hold ID")
    required = [l for l in LIMBS if op not in ("release", "transfer") or l != moving]
    desired = {l: source[l] for l in LIMBS if op != "release" or l != moving}
    if op == "transfer":
        desired[moving] = task["target_hold"]
    supplied = task["required_during"]
    if (type(supplied) is not list or any(type(l) is not str for l in supplied)
            or len(supplied) != len(required) or set(supplied) != set(required)
            or type(task["desired_after"]) is not dict
            or not all(_identifier(h) for h in task["desired_after"].values()) or task["desired_after"] != desired):
        raise ValueError("Required/desired supports must follow operation semantics; nonselected release forbidden")
    ratio, window, tolerance = (task[k] for k in
        ("desired_force_ratio", "stable_window_s", "target_tolerance_m"))
    if (not all(_number(v) for v in (ratio, window, tolerance)) or not 0 <= ratio <= 1
            or window < .5 or not 0 < tolerance <= .01
            or op == "unload" and ratio != .5 or op == "release" and ratio != 0):
        raise ValueError("Invalid force ratio, stable window or target tolerance")
    if type(task["target_landing_required"]) is not bool or task["target_landing_required"] != (op == "transfer"):
        raise ValueError("Target landing is required exactly for transfer")
    context = task.get("context", {})
    if type(context) is not dict or context.keys() - {"geometry_id", "model_sha256", "profile_sha256",
            "positive_control_ablation", "completion_mode", "positive_controller"}:
        raise ValueError("Unknown task context fields")
    for key, supported in (("completion_mode", ("event",)), ("positive_controller", POSITIVE_CONTROLLERS)):
        if key in context and (type(context[key]) is not str or context[key] not in supported
                or op not in ("prepare", "unload", "release", "transfer")):
            raise ValueError(key + " requires " + "/".join(supported) + " on moving operations only")
    if "positive_control_ablation" in context:
        ablation = context["positive_control_ablation"]
        if (type(ablation) is not str or ablation not in POSITIVE_CONTROL_ABLATIONS
                or op not in ("prepare", "unload")):
            raise ValueError("positive_control_ablation requires none/body_only/support_only/combined on moving prepare/unload tasks")
    if any(type(v) is not str or len(v) != 64 or any(c not in "0123456789abcdef" for c in v)
           for k, v in context.items() if k in ("geometry_id", "model_sha256", "profile_sha256")):
        raise ValueError("Context identities must be lowercase SHA256 digests")
    region = task.get("root_region")
    if region is not None:
        if (type(region) is not dict or set(region) != {"center_m3", "half_size_m3"}
                or any(type(region[k]) is not list or len(region[k]) != 3
                    or not all(_number(v) for v in region[k]) for k in ("center_m3", "half_size_m3"))
                or any(v <= 0 for v in region["half_size_m3"])):
            raise ValueError("root_region requires finite world center_m3[3] and positive half_size_m3[3]")
        region = {k: [float(v) if v else 0. for v in region[k]] for k in ("center_m3", "half_size_m3")}
    result = deepcopy(task)
    result.update(source_contacts={l: source[l] for l in LIMBS}, required_during=required,
        desired_after={l: desired[l] for l in LIMBS if l in desired},
        desired_force_ratio=float(ratio) if ratio else 0., stable_window_s=float(window), target_tolerance_m=float(tolerance))
    result["context"] = dict(context)
    result["root_region"] = region
    return result


def _regions(scene):
    document = scene.to_dict() if hasattr(scene, "to_dict") else scene
    try:
        regions = [ContactRegion(**(r | dict(source_type=SourceType(r["source_type"]),
            affordances=frozenset(Affordance(a) for a in r["affordances"]))))
            for r in document["contact_regions"]]
        if len({r.id for r in regions}) != len(regions):
            raise ValueError("Duplicate ContactRegion IDs")
        return document, {r.id: r for r in regions}
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed compiled scene dictionary") from error


def bind_task(task, scene_dict):
    """Bind IDs/affordances to the compiled scene; return JSON plus task_id.

    Context geometry is checked, not trusted. Model/profile hashes, when supplied,
    belong to the caller's compilation receipt. No editable END goal coordinates
    are added; an optional authored root region is included in the task hash.
    Targets must be unused, distinct physical HOLD regions.
    """
    result = validate_task(task)
    scene, regions = _regions(scene_dict)
    for limb, hold in result["source_contacts"].items():
        region = regions.get(hold)
        affordance = Affordance.GRASP if limb in LIMBS[:2] else Affordance.STEP
        if region is None or region.source_type != SourceType.HOLD or affordance not in region.affordances:
            raise ValueError("Source hold ID/affordance is not an actual compiled support")
    moving, target = result["moving_limb"], result["target_hold"]
    if moving is not None:
        region = regions.get(target)
        affordance = Affordance.GRASP if moving in LIMBS[:2] else Affordance.STEP
        if (region is None or region.source_type != SourceType.HOLD or affordance not in region.affordances
                or target in result["source_contacts"].values()
                or any(region.position == regions[h].position for h in result["source_contacts"].values())):
            raise ValueError("Target must be a distinct actual compiled hold with the selected affordance")
    identity = geometry_id(scene)
    if result["context"].get("geometry_id", identity) != identity:
        raise ValueError("Task geometry context differs from the compiled scene")
    result["context"]["geometry_id"] = identity
    result["task_id"] = _digest(result)
    return result


def task_id(task, scene):
    """Hash every normalized field, bound hold IDs and physical geometry context."""
    return bind_task(task, scene)["task_id"]


def task_arrays(tasks, scene, hold_ids, xp=np):
    """Host binding -> numeric arrays, with N tasks and four ordered limbs.

    IDs/codes are int32, masks bool, geometry/scalars float32. source_ids,
    target_ids, desired_after_ids/mask, required_mask, hand_mask and foot_mask
    are (N,4); target_ids is the prospective four-contact configuration even
    for prepare/unload/release. Missing desired supports are -1. hand/foot
    masks select ONLY the moving limb. Goal/source positions/normals/sizes are
    (N,3); spheres use (radius,radius,radius), boxes actual half extents. Rest
    has moving code -1 and zero goal/source vectors. root_region_centers/sizes
    are (N,3) float32, with sizes being half extents; root_region_required is
    (N,) bool. Absent regions use zero vectors and required=False. These keys
    are separate from the unchanged 64-feature prefix. No strings enter hot paths.
    positive_control_ablation_codes is (N,) int32 in POSITIVE_CONTROL_ABLATIONS
    order (absent context -> combined/3). Scalar row selection yields a scalar
    code. It gates only the diagnostic comparator, never features or actor actions.
    event_completion is (N,) bool, absent=False. positive_controller_codes is
    (N,) int32 in POSITIVE_CONTROLLERS order, absent=force_feedback_v3/1.
    """
    document, regions = _regions(scene)
    ids = tuple(hold_ids)
    if len(ids) != len(set(ids)) or set(ids) != set(regions):
        raise ValueError("hold_ids must enumerate the actual compiled regions exactly once")
    indices = {h: i for i, h in enumerate(ids)}
    rows = [bind_task(t, document) for t in tasks]
    n = len(rows)
    result = {}
    for key in ("source_ids", "target_ids", "desired_after_ids"):
        values = []
        for t in rows:
            contacts = dict(t["source_contacts"])
            if key == "desired_after_ids":
                contacts = t["desired_after"]
            elif key == "target_ids" and t["moving_limb"] is not None:
                contacts[t["moving_limb"]] = t["target_hold"]
            values.append([indices[contacts[l]] if l in contacts else -1 for l in LIMBS])
        result[key] = xp.asarray(values, dtype=xp.int32).reshape((n, 4))
    result["operation_codes"] = xp.asarray([OPERATIONS.index(t["operation"]) for t in rows], dtype=xp.int32)
    result["event_completion"] = xp.asarray([t["context"].get("completion_mode") == "event" for t in rows], dtype=xp.bool_)
    result["positive_controller_codes"] = xp.asarray([POSITIVE_CONTROLLERS.index(
        t["context"].get("positive_controller", "force_feedback_v3")) for t in rows], dtype=xp.int32)
    result["positive_control_ablation_codes"] = xp.asarray([POSITIVE_CONTROL_ABLATIONS.index(
        t["context"].get("positive_control_ablation", "combined")) for t in rows], dtype=xp.int32)
    result["moving_codes"] = xp.asarray([LIMBS.index(t["moving_limb"]) if t["moving_limb"] else -1
        for t in rows], dtype=xp.int32)
    result["required_mask"] = xp.asarray([[l in t["required_during"] for l in LIMBS] for t in rows],
        dtype=xp.bool_).reshape((n, 4))
    result["desired_after_mask"] = result["desired_after_ids"] >= 0
    selected = result["moving_codes"][:, None] == xp.arange(4)
    result["hand_mask"] = selected & (xp.arange(4) < 2)
    result["foot_mask"] = selected & (xp.arange(4) >= 2)
    for key, field in (("desired_force_ratios", "desired_force_ratio"), ("stable_windows", "stable_window_s"),
                       ("target_tolerances", "target_tolerance_m")):
        result[key] = xp.asarray([t[field] for t in rows], dtype=xp.float32)
    result["target_landing_required"] = xp.asarray([t["target_landing_required"] for t in rows], dtype=xp.bool_)
    result["root_region_required"] = xp.asarray([t["root_region"] is not None for t in rows], dtype=xp.bool_)
    for key, field in (("root_region_centers", "center_m3"), ("root_region_sizes", "half_size_m3")):
        result[key] = xp.asarray([t["root_region"][field] if t["root_region"] is not None else [0., 0., 0.]
            for t in rows], dtype=xp.float32).reshape((n, 3))
    vectors = {k: [] for k in ("target_positions", "target_normals", "target_sizes", "source_positions", "source_normals")}
    for t in rows:
        moving = t["moving_limb"]
        values = {k: (0., 0., 0.) for k in vectors}
        if moving is not None:
            for prefix, hold in (("target", t["target_hold"]), ("source", t["source_contacts"][moving])):
                region = regions[hold]
                geometry = canonical_geometry(region)
                frame = geometry.hand_frame if moving in LIMBS[:2] else geometry.foot_frame
                values[prefix + "_positions"], values[prefix + "_normals"] = frame.position, frame.normal
                if prefix == "target":
                    values["target_sizes"] = region.half_size or (region.radius,) * 3
        for key in vectors:
            vectors[key].append(values[key])
    result.update({k: xp.asarray(v, dtype=xp.float32).reshape((n, 3)) for k, v in vectors.items()})
    return result


FEATURE_NAMES = (
    *("operation_" + op for op in OPERATIONS),
    "moving_none", *("moving_" + l.lower() for l in LIMBS),
    *("desired_support_" + l.lower() for l in LIMBS),
    *("current_active_" + l.lower() for l in LIMBS),
    *("target_minus_limb_" + a + "_m" for a in "xyz"),
    *("target_normal_" + a for a in "xyz"),
    *("target_half_size_" + a + "_m" for a in "xyz"),
    "selected_measured_force_ratio", "target_distance_m", "measured_task_window_s",
    *("phase_" + p for p in PHASES),
    *("command_pelvis_delta_" + a + "_m" for a in "xyz"),
    "command_pelvis_yaw_rad", "command_target_progress", "command_normal_offset_m",
    "command_tangent_offset_m", "command_support_fraction", "command_grip",
    *("required_support_" + l.lower() for l in LIMBS),
    "desired_force_ratio", "stable_window_s", "target_tolerance_m", "target_landing_required",
    *("source_minus_limb_" + a + "_m" for a in "xyz"),
    *("source_normal_" + a for a in "xyz"),
    *("moving_limb_minus_root_" + a + "_m" for a in "xyz"),
    "source_distance_m", "force_baseline_available")
FEATURE_SIZE = 64
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
assert len(FEATURE_NAMES) == FEATURE_SIZE


def task_features(arrays, limb_positions, current_active, force_ratios, task_window_s,
                  phase, commands, root_position, force_baseline_available, *, xp=np):
    """Return (...,64) float32, NumPy/JAX-compatible numeric operations only.

    Exact slots: op [0:6], moving/none [6:11], desired [11:15], active
    [15:19], actual target-minus-selected-END [19:22], normal [22:25],
    half-size [25:28], measured ratio/distance/window [28:31], measured phase
    [31:36], nine explicit commands [36:45], required [45:49], desired ratio,
    stable window, tolerance, landing [49:53], actual source-minus-END [53:56],
    source normal [56:59], selected END-minus-root [59:62], source distance
    [62], effective policy ratio availability [63]. No padding or hidden policy.

    Positions (...,4,3), activity/ratios (...,4) use LIMBS order. Commands are
    (...,9) in FEATURE_NAMES order; all distances/time are unscaled SI. Phase
    is an integer measured PHASES index (0..4), NOT elapsed time or a one-hot
    vector. Its scalar/batch shape must broadcast to the existing state batch;
    it cannot introduce extra batch axes. Rest zeros selected geometry,
    ratio and baseline slots. Policy availability is the supplied baseline flag
    AND a selected limb AND a finite nonnegative selected ratio. When unavailable,
    ONLY ratio slot 28 is zeroed and availability slot 63 is false. This is policy
    encoding, not sensor validity or force-ratio/task credit: original diagnostics
    are not mutated and must remain the source of physical predicates. Other
    nonfinite measurements remain visible. This is not a full policy state.
    """
    positions, active, ratios, command, root = (xp.asarray(v) for v in
        (limb_positions, current_active, force_ratios, commands, root_position))
    for value, tail in ((positions, (4, 3)), (active, (4,)), (ratios, (4,)), (command, (9,)), (root, (3,))):
        if value.shape[-len(tail):] != tail:
            raise ValueError("Require END positions (...,4,3), limb activity/ratios (...,4), commands (...,9), root (...,3)")
    moving = xp.asarray(arrays["moving_codes"])
    shape = xp.broadcast_shapes(moving.shape, positions.shape[:-2], active.shape[:-1], ratios.shape[:-1],
        command.shape[:-1], root.shape[:-1], xp.asarray(task_window_s).shape,
        xp.asarray(force_baseline_available).shape)
    phase = xp.asarray(phase)
    if phase.dtype.kind not in "iu":
        raise ValueError("Phase must contain integer PHASES indices, not booleans, floats or names")
    try:
        phase = xp.broadcast_to(phase, shape)
    except ValueError as error:
        raise ValueError("Phase must broadcast to the existing state batch, not add a one-hot/extra axis") from error
    selected = moving[..., None] == xp.arange(4)
    exists = moving >= 0
    point = xp.sum(xp.where(selected[..., None], positions, 0.), axis=-2)
    target_delta = xp.where(exists[..., None], xp.asarray(arrays["target_positions"]) - point, 0.)
    source_delta = xp.where(exists[..., None], xp.asarray(arrays["source_positions"]) - point, 0.)
    ratio = xp.sum(xp.where(selected, ratios, 0.), axis=-1)
    available = xp.asarray(force_baseline_available) & exists & xp.isfinite(ratio) & (ratio >= 0.)
    ratio = xp.where(available, ratio, 0.)
    scalar = lambda value: xp.asarray(value)[..., None]
    parts = (
        xp.asarray(arrays["operation_codes"])[..., None] == xp.arange(6),
        (moving + 1)[..., None] == xp.arange(5), arrays["desired_after_mask"], active,
        target_delta, arrays["target_normals"], arrays["target_sizes"], scalar(ratio),
        scalar(xp.linalg.norm(target_delta, axis=-1)), scalar(task_window_s),
        phase[..., None] == xp.arange(5), command, arrays["required_mask"],
        scalar(arrays["desired_force_ratios"]), scalar(arrays["stable_windows"]),
        scalar(arrays["target_tolerances"]), scalar(arrays["target_landing_required"]),
        source_delta, arrays["source_normals"],
        xp.where(exists[..., None], point - root, 0.),
        scalar(xp.linalg.norm(source_delta, axis=-1)),
        scalar(available))
    widths = (6, 5, 4, 4, 3, 3, 3, 1, 1, 1, 5, 9, 4, 1, 1, 1, 1, 3, 3, 3, 1, 1)
    if any(part.shape[-1] != width for part, width in zip(parts, widths)):
        raise ValueError("Task arrays differ from the fixed 64-feature ABI")
    return xp.concatenate([xp.broadcast_to(part, shape + (width,)) for part, width in zip(parts, widths)],
        axis=-1).astype(xp.float32)


def allocator_mask(mask, *, xp=np):
    """Task LH/RH/LF/RF -> allocator LF/RF/LH/RH, on the final axis."""
    return xp.take(xp.asarray(mask), xp.asarray(ALLOCATOR_ORDER), axis=-1)


def phase_from_measurements(*, required_support_valid, force_ratio_met, source_released,
                            target_landed, stable_window_met):
    """Stateless descriptive phase, never authority to change contact state."""
    values = (required_support_valid, force_ratio_met, source_released, target_landed, stable_window_met)
    if any(type(v) is not bool for v in values):
        raise ValueError("Phase evidence must be measured booleans")
    if not required_support_valid:
        return "prepare"
    if stable_window_met:
        return "stable"
    if target_landed:
        return "landed"
    if source_released:
        return "released"
    return "unloaded" if force_ratio_met else "prepare"


def task_satisfied(task, *, active_contacts, force_ratio, stable_window_s,
                   source_released=False, target_distance_m=None,
                   target_reference_feasible=None, root_position=None):
    """Measured endpoint/window predicate, not physics qualification or a script.

    active_contacts contains actual supported hold IDs (None for no support).
    The caller owns measurement of the uninterrupted stable window and release,
    including continuous satisfaction of any declared root region. root_position
    is one finite world XYZ vector of exact shape (3,), not qpos or a batch.
    Rest without a region is maintenance only, not acquisition of a physical goal.
    Prepare/unload/release require explicit geometric future-END feasibility at
    the MEASURED root from the shared endpoint helper; this boolean is not a path
    certificate or landing evidence. Transfer instead requires actual target
    support plus distance. No endpoint solve or physics is performed here.
    """
    t = validate_task(task)
    if (type(active_contacts) is not dict or set(active_contacts) - set(LIMBS)
            or type(source_released) is not bool or not _number(stable_window_s)
            or stable_window_s < t["stable_window_s"]):
        return False
    if any(active_contacts.get(l) != h for l, h in t["desired_after"].items()):
        return False
    region = t["root_region"]
    if region is not None:
        try:
            position = np.asarray(root_position)
        except (TypeError, ValueError, OverflowError):
            return False
        if position.shape != (3,) or position.dtype.kind not in "fi" or not np.isfinite(position).all():
            return False
        with np.errstate(over="ignore", invalid="ignore"):
            center, half_size = np.asarray(region["center_m3"]), np.asarray(region["half_size_m3"])
            if not np.all((position >= center - half_size) & (position <= center + half_size)):
                return False
    op, moving = t["operation"], t["moving_limb"]
    if op in ("prepare", "unload", "release") and target_reference_feasible is not True:
        return False
    if op in ("unload", "release") and (not _number(force_ratio) or not 0 <= force_ratio <= t["desired_force_ratio"]):
        return False
    if op == "release" and (not source_released or active_contacts.get(moving) is not None):
        return False
    if op == "transfer" and (not source_released or not _number(target_distance_m)
            or not 0 <= target_distance_m <= t["target_tolerance_m"]):
        return False
    if op not in ("release", "transfer") and source_released:
        return False
    return True


def task_match_quality(left, right):
    """Comparability only: exact physical/task/support-type identities, no rank.

    Effort, aesthetics, naturalness and pose preferences cannot make physically
    different trials comparable or change the answer. Missing identities fail.
    """
    keys = ("geometry_id", "model_sha256", "profile_sha256", "task_id", "support_type")
    return (isinstance(left, dict) and isinstance(right, dict)
        and all(_identifier(left.get(k)) and left[k] == right.get(k) for k in keys))
