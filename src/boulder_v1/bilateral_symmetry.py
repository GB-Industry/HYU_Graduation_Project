"""Observation-only baseline bilateral reflection. No engines or state writes.

The target-relative 36-feature prefix is an identity block. The physical suffix
is a signed permutation: world/body polar S=(-1,1,1), axial -S=(1,-1,-1),
left/right limbs and holds exchanged. It is its own inverse, not normalization.
"""
from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .weight_shift_posture import MOTOR_NAMES


_BLOCK_SIZES = dict(bilateral_task=36, qpos=32, qvel=31, reference=25, rate=25,
    previous_action=26, target_delta=12, assigned=16, goals=16, moving=4, phase=6,
    stamina=2, hand_load=2, capacity=2, foot_force=8, foot_slip=8, separated=4,
    support_time=4, readiness=1, age=1, profile=13, torque=25, ranges=50,
    forbidden=16, contact_presence=16, release_time=2, admitted=1, skill_complete=1,
    friction_utilization=8, hold_friction=4, hold_quality=4, hand_active=2,
    hand_rows=2, shoe_toe_and_sole_axes=12, sole_contact_patch=16,
    COM_relative_to_shoes=6, upper_squared_normalized_torque=1,
    stance_original_motor_reference=25, stance_cached_feedforward=25,
    stance_horizon_remaining=1, stance_perturb_active=1, resting_goal_context=3,
    weight_shift_geometry_goal=86, weight_shift_commands=3, weight_shift_raw_action=3,
    weight_shift_mapper_reference=25, weight_shift_mapper_virtual_root=3,
    weight_shift_mapper_status=2, weight_shift_cached_low_high=50, weight_shift_cache_status=4)


def _reflection_map(layout, motor_names):
    if not isinstance(layout, Mapping) or set(layout) != set(_BLOCK_SIZES):
        raise ValueError("Require the complete named 671-feature bilateral layout")
    spans = []
    for name, size in _BLOCK_SIZES.items():
        bounds = layout[name]
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or any(not isinstance(v, Integral) or isinstance(v, bool) for v in bounds)):
            raise ValueError("Layout bounds must be integer [start, end] pairs: "+name)
        lo, hi = bounds
        if not 0 <= lo < hi <= 671 or hi-lo != size:
            raise ValueError("Incorrect bilateral observation block size: "+name)
        spans.append((lo, hi))
    spans.sort()
    if (tuple(layout["bilateral_task"]) != (0, 36) or spans[0][0] != 0 or spans[-1][1] != 671
            or any(a[1] != b[0] for a, b in zip(spans, spans[1:]))):
        raise ValueError("Layout must cover all 671 features without gaps/overlap, with prefix [0,36]")
    names = tuple(motor_names)
    if len(names) != 25 or set(names) != set(MOTOR_NAMES):
        raise ValueError("Require the original 25 named baseline motors")
    joint = np.array([names.index("right_"+name[5:]) if name.startswith("left_") else
        names.index("left_"+name[6:]) if name.startswith("right_") else names.index(name)
        for name in names], np.int32)
    joint_sign = np.array([-1 if name.endswith(("_roll", "_yaw")) else 1 for name in names])
    pair, limb, hold = [1, 0], [1, 0, 3, 2], [2, 3, 0, 1]
    polar = np.array([-1, 1, 1])
    indices, signs = np.arange(671, dtype=np.int32), np.ones(671, np.int8)

    def put(name, order, multiplier=1):
        lo, hi = layout[name]
        order = np.asarray(order)
        indices[lo:hi] = lo+order.reshape(-1)
        signs[lo:hi] = np.broadcast_to(multiplier, order.shape).reshape(-1)

    put("qpos", np.r_[np.arange(7), 7+joint], np.r_[polar, [1, 1, -1, -1], joint_sign])
    put("qvel", np.r_[np.arange(6), 6+joint], np.r_[polar, -polar, joint_sign])
    for name in ("reference", "rate", "torque", "stance_original_motor_reference",
                 "stance_cached_feedforward", "weight_shift_mapper_reference"):
        put(name, joint, joint_sign)
    put("previous_action", np.r_[joint, 25], np.r_[joint_sign, 1])
    ranges = np.arange(50).reshape(25, 2)[joint]
    put("ranges", np.where(joint_sign[:, None] < 0, ranges[:, ::-1], ranges), joint_sign[:, None])
    for name in ("assigned", "goals", "forbidden", "contact_presence"):
        put(name, np.arange(16).reshape(4, 4)[limb][:, hold])
    for name in ("foot_force", "foot_slip", "friction_utilization"):
        put(name, np.arange(8).reshape(2, 4)[pair][:, hold])
    for name in ("moving", "separated", "support_time"):
        put(name, limb)
    for name in ("stamina", "hand_load", "capacity", "release_time", "hand_active", "hand_rows"):
        put(name, pair)
    for name in ("hold_friction", "hold_quality"):
        put(name, hold)
    put("target_delta", np.arange(12).reshape(4, 3)[limb], polar)
    put("COM_relative_to_shoes", np.arange(6).reshape(2, 3)[pair], polar)
    put("shoe_toe_and_sole_axes", np.arange(12).reshape(2, 3, 2)[pair], polar[None, :, None])
    # Only local CoP X changes sign; the existing region bands stay as recorded.
    put("sole_contact_patch", np.arange(16).reshape(2, 8)[pair], [-1, 1, 1, 1, 1, 1, 1, 1])
    geometry = np.r_[np.arange(56).reshape(4, 14)[limb].ravel(),
        56+np.arange(24).reshape(4, 6)[limb].ravel(), [81, 80], np.arange(82, 86)]
    geometry_sign = np.r_[np.tile(np.r_[np.tile(polar, 3), np.ones(5)], 4),
        np.tile([1, 1, -1, 1, 1, 1], 4), [1, 1], [1, 1, 1, -1]]
    put("weight_shift_geometry_goal", geometry, geometry_sign)
    for name in ("weight_shift_commands", "weight_shift_raw_action", "weight_shift_mapper_virtual_root"):
        put(name, np.arange(3), polar)
    put("weight_shift_cached_low_high", np.arange(50).reshape(2, 25)[:, joint], joint_sign)
    return indices, signs


def reflect_observation(obs, layout, motor_names, *, xp=np):
    """Reflect a raw (...,671) policy observation; copy its first 36 unchanged.

    ``layout`` is the complete manifest observation layout (integer [lo,hi]
    pairs); missing/unknown blocks, wrong sizes and gaps/overlaps are rejected.
    ``motor_names`` contains the 25 unique baseline names in observation order.
    Root quaternion is wxyz -> (w,x,-y,-z); joint/torque roll and yaw signs flip
    after left/right exchange. Negative-sign joint ranges become [-hi,-lo].
    Geometry/contact vectors are polar, root angular velocity is axial. Shoe
    rotations follow S*R*S (only polar Y/Z columns are present in the suffix).
    All other scalar/status/profile features retain their original semantics.
    NumPy and jax.numpy are supported, including JIT with static layout/names.
    No input, geometry, physical state, motor reference or checkpoint is mutated.
    """
    values = xp.asarray(obs)
    if values.ndim < 1 or values.shape[-1] != 671:
        raise ValueError("Require raw bilateral observations with last dimension 671")
    if not xp.issubdtype(values.dtype, xp.floating):
        raise ValueError("Bilateral observations must have a floating dtype")
    indices, signs = _reflection_map(layout, motor_names)
    suffix = xp.take(values, xp.asarray(indices[36:]), axis=-1)*xp.asarray(signs[36:], dtype=values.dtype)
    return xp.concatenate((values[..., :36], suffix), axis=-1)


def canonicalize_observation(obs, layout, motor_names, target_foot, *, xp=np):
    """LF target (0) reflects to canonical RF; RF target (1) is bitwise unchanged.

    ``target_foot`` is an integer scalar or broadcasts to obs.shape[:-1]. It
    must use LF/RF indices 0/1, not limb indices 2/3. Transform RAW observations
    before applying policy normalization; transferring V5 parameters/statistics
    is an explicit initialization operation, never implicit checkpoint resume.
    """
    values = xp.asarray(obs)
    reflected = reflect_observation(values, layout, motor_names, xp=xp)
    foot = xp.asarray(target_foot)
    if not xp.issubdtype(foot.dtype, xp.integer):
        raise ValueError("target_foot must contain integer LF/RF indices 0/1")
    foot = xp.broadcast_to(foot, values.shape[:-1])
    return xp.where((foot == 0)[..., None], reflected, values)
