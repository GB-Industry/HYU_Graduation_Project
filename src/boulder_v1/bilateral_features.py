"""Pure task-first bilateral features shared by device and Native adapters.

Only this block uses goal-relative world X. It does not rotate, mirror or alter
the inherited physical observations, source geometry, references or history.
"""
import numpy as np


TASK_FEATURE_VERSION = "boulder_bilateral_task_features_v1"
TASK_FEATURE_NAMES = (
    "initial_target_normal_800N", "force_baseline_available",
    "applied_target_normal_800N", "current_target_normal_800N",
    "applied_target_initial_ratio", "current_target_initial_ratio",
    "current_stationary_normal_800N", "goal_force_ratio", "support_fraction",
    "support_request", "goal_lateral_command_0.1m", "goal_lateral_measured_0.1m",
    "goal_lateral_error_0.1m", "clearance_command_0.01m", "target_gap_0.01m",
    "three_support_ready_0.5s", "redistribution_window_0.5s", "unload_window_0.5s",
    "target_zero_contacts", "three_support_ready", "goal_raw_action0",
    "raw_action1", "raw_action2", "reference_delta_max_0.5rad",
    "target_relative_x_0.5m", "target_relative_y_0.5m", "target_relative_z_0.5m",
    "stationary_relative_x_0.5m", "stationary_relative_y_0.5m", "stationary_relative_z_0.5m",
    "target_normal_x", "target_normal_y", "target_normal_z",
    "stationary_normal_x", "stationary_normal_y", "stationary_normal_z")
TASK_FEATURE_SIZE = len(TASK_FEATURE_NAMES)


def goal_lateral_sign(source_positions, target_foot, *, xp=np):
    """World-X sign toward the remaining foot; LF/RF are indices 0/1.

    ``source_positions`` has shape (..., 2, 3), in LF/RF order. A normal
    LF-left-of-RF source gives +1 for LF targets and -1 for RF targets.
    Multiplication converts either direction exactly once (sign is its inverse).
    """
    points = xp.asarray(source_positions)
    foot = xp.asarray(target_foot, dtype=xp.int32)
    order = xp.where(points[..., 1, 0] >= points[..., 0, 0], 1., -1.)
    return order*xp.where(foot == 0, 1., -1.)


def task_features(root_position, cold_root_position, source_positions, source_normals,
                  target_foot, normal_forces, contact_counts, metrics, commands,
                  support_request, reference, cold_reference, *, xp=np):
    """Return exactly 36 float32 features, supporting NumPy or jax.numpy.

    All arrays may be unbatched or share leading batch dimensions. Roots are
    world XYZ (..., 3); source cold END positions and outward surface normals
    are (..., 2, 3), ordered LF/RF. ``target_foot`` is integer 0/1. Current
    measured source-normal forces and assembled contact counts are (..., 2),
    including zero-force contacts, never counts inferred from force thresholds.
    ``commands`` is (..., 3): WORLD lateral metres, support fraction, clearance
    metres. ``support_request`` is the parent's intent rate. References are
    (..., 25) current/cold motor angles, not normalized or mirrored.

    ``metrics`` supplies parent keys: intervals, target_force_initial_N,
    target_force_applied_N, target_ratio, target_gap_endpoint_m,
    three_support_ready_s, redistribution_window_s, unload_window_s,
    three_support_ready and raw_action (..., 3, WORLD first channel).
    The baseline is unavailable until the first applied interval; its ratios
    are then zero, while current measured force remains visible. Ratios divide
    by max(initial_N, 1). Nonfinite output values are replaced by zero.

    TASK_FEATURE_NAMES documents exact ordering/units. Positions are relative
    to the CURRENT root, target then stationary, divided by .5 m. Only world X
    in this new block is signed toward the stationary foot; Y/Z are untouched.
    No input is mutated. This is a new observation/normalization ABI.
    """
    root, cold = xp.asarray(root_position), xp.asarray(cold_root_position)
    points, normals = xp.asarray(source_positions), xp.asarray(source_normals)
    foot = xp.asarray(target_foot, dtype=xp.int32)
    forces, counts = xp.asarray(normal_forces), xp.asarray(contact_counts)
    commands, raw = xp.asarray(commands), xp.asarray(metrics["raw_action"])
    sign = goal_lateral_sign(points, foot, xp=xp)
    target = xp.take_along_axis(forces, foot[..., None], axis=-1)[..., 0]
    stationary = xp.take_along_axis(forces, (1-foot)[..., None], axis=-1)[..., 0]
    contacts = xp.take_along_axis(counts, foot[..., None], axis=-1)[..., 0]
    initial = xp.asarray(metrics["target_force_initial_N"])
    applied = xp.asarray(metrics["target_force_applied_N"])
    baseline = (xp.asarray(metrics["intervals"]) > 0) & xp.isfinite(initial) & (initial > 0.)
    denominator = xp.maximum(initial, 1.)
    measured = root[..., 0]-cold[..., 0]
    scalars = xp.stack((initial/800., baseline, applied/800., target/800.,
        xp.where(baseline, applied/denominator, 0.), xp.where(baseline, target/denominator, 0.),
        stationary/800., xp.asarray(metrics["target_ratio"]), commands[..., 1],
        xp.asarray(support_request), sign*commands[..., 0]/.1, sign*measured/.1,
        sign*(commands[..., 0]-measured)/.1, commands[..., 2]/.01,
        xp.asarray(metrics["target_gap_endpoint_m"])/.01,
        xp.asarray(metrics["three_support_ready_s"])/.5,
        xp.asarray(metrics["redistribution_window_s"])/.5,
        xp.asarray(metrics["unload_window_s"])/.5, contacts == 0,
        xp.asarray(metrics["three_support_ready"]), sign*raw[..., 0], raw[..., 1], raw[..., 2],
        xp.max(xp.abs(xp.asarray(reference)-xp.asarray(cold_reference)), axis=-1)/.5), axis=-1)
    order = xp.stack((foot, 1-foot), axis=-1)
    relative = xp.take_along_axis(points-root[..., None, :], order[..., :, None], axis=-2)/.5
    normals = xp.take_along_axis(normals, order[..., :, None], axis=-2)
    canonical = xp.stack((sign, xp.ones_like(sign), xp.ones_like(sign)), axis=-1)
    shape = scalars.shape[:-1]+(6,)
    result = xp.concatenate((scalars, (relative*canonical[..., None, :]).reshape(shape),
        (normals*canonical[..., None, :]).reshape(shape)), axis=-1)
    return xp.nan_to_num(result, nan=0., posinf=0., neginf=0.).astype(xp.float32)
