"""High-throughput batched GPU rollout, support-allocation, and PPO update primitives.

Preserves exact physical semantics, contact guards, FP64 support-allocator bounds,
and reference-mapper precision contracts of the reference Track A environment while
eliminating serial jax.lax.map loops, redundant forward/measure/IK evaluations,
155-array Data.where copies, and unnecessary per-substep diagnostic/observation work.
"""
from __future__ import annotations

from functools import partial
import math
from typing import NamedTuple

import jax
from jax.experimental import enable_x64
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from . import contact_task_brake, contact_task_stance
from .contact_curriculum import INTEGRATION_FIELDS
from .contact_task import OPERATIONS, task_features
from .contact_task_posture import ContactTaskReference, contact_task_requests
from .gpu_contact_task_env import ALLOCATOR_ORDER, ContactTaskMeasurements, ContactTaskState
from .gpu_env import FORCE_EPS, ROM_EPS, capture_facing, motor_reference, release_invalid_grips, stamina_step, support_clock
from .gpu_support import point_jacobians
from .weight_shift_posture import (
    GOAL_FRACTIONS,
    MOTOR_NAMES,
    ORIENTATION_TOLERANCE,
    POSITION_TOLERANCE_M,
    _arms,
    _frames,
    _legs,
    _mv,
    _root_rotation,
    _rot,
    _shoulders,
)

POLICY_PERIOD = 10


def _broadcast_mask(mask: jax.Array, target: jax.Array) -> jax.Array:
    return mask.reshape((mask.shape[0],) + (1,) * (target.ndim - 1))


# ---------------------------------------------------------------------------
# 1. Batched, Straight-Line Unrolled FP64 Dykstra Support Allocator
# ---------------------------------------------------------------------------


def _assess_one_fp64(
    f,
    root,
    bias,
    foot_rotation,
    friction,
    hand_capacity,
    motor_rows,
    motor_bias,
    motor_limits,
    active,
    mask,
):
    torque = motor_bias - motor_rows @ f
    local = jp.einsum("fji,fj->fi", foot_rotation, f.reshape(4, 3)[:2])
    feet = (local[:, 2] > 5.0) & (jp.sum(jp.abs(local[:, :2]), axis=-1) <= friction * local[:, 2] + 1e-8)
    hands = jp.linalg.norm(f.reshape(4, 3)[2:], axis=-1) <= hand_capacity
    finite = jp.all(jp.isfinite(f)) & jp.all(jp.isfinite(torque))
    residual = jp.max(jp.abs(root @ f - bias))
    valid = finite & (residual <= 1e-8) & jp.all(jp.abs(torque) <= motor_limits)
    valid &= jp.all(feet | ~active[:2]) & jp.all(hands | ~active[2:]) & jp.all(jp.where(mask, 0.0, f) == 0.0)
    return valid, torque, residual


def _prepare_one_fp64(
    root,
    bias,
    nominal,
    foot_rotation,
    friction,
    hand_capacity,
    motor_rows,
    motor_bias,
    motor_limits,
    active,
    enabled,
):
    mask = jp.repeat(active, 3)
    root_m = root * mask
    motor_rows_m = motor_rows * mask
    nominal_m = nominal * mask
    pinv = jp.linalg.pinv(root_m, rtol=1e-12)
    force0 = nominal_m + pinv @ (bias - root_m @ nominal_m)

    sx = jp.array([0.0, 1.0, 1.0, -1.0, -1.0], jp.float64)
    sy = jp.array([0.0, 1.0, -1.0, 1.0, -1.0], jp.float64)
    sz = jp.concatenate((jp.full((2, 1), -1.0, jp.float64), jp.broadcast_to(-friction[:, None], (2, 4))), axis=1)
    local_vecs = jp.stack((jp.broadcast_to(sx[None], (2, 5)), jp.broadcast_to(sy[None], (2, 5)), sz), axis=-1)
    foot_normals = jp.einsum("fij,fsj->fsi", foot_rotation, local_vecs)
    foot_inv_n2 = 1.0 / jp.maximum(jp.sum(foot_normals * foot_normals, axis=-1), 1e-30)
    foot_bounds = jp.array([-5.0 - 1e-9, -1e-9, -1e-9, -1e-9, -1e-9], jp.float64)

    hand_radii = jp.maximum(0.0, hand_capacity - jp.minimum(1e-9, hand_capacity * 0.5))

    motor_buf = jp.minimum(1e-9, motor_limits * 0.5)
    motor_lo = motor_bias - motor_limits + motor_buf
    motor_hi = motor_bias + motor_limits - motor_buf
    motor_n2 = jp.sum(motor_rows_m * motor_rows_m, axis=-1)
    motor_inv_n2 = jp.where(motor_n2 > 0.0, 1.0 / jp.maximum(motor_n2, 1e-30), 0.0)

    valid0, _, _ = _assess_one_fp64(
        force0,
        root_m,
        bias,
        foot_rotation,
        friction,
        hand_capacity,
        motor_rows_m,
        motor_bias,
        motor_limits,
        active,
        mask,
    )
    done0 = (~enabled) | valid0
    return (
        force0,
        done0,
        root_m,
        pinv,
        foot_normals,
        foot_inv_n2,
        foot_bounds,
        hand_radii,
        motor_rows_m,
        motor_lo,
        motor_hi,
        motor_inv_n2,
        mask,
    )


def _sweep_one_fp64(
    f,
    c_aff,
    c_feet,
    c_hand,
    c_dis,
    c_mot,
    root_m,
    bias,
    pinv,
    foot_rotation,
    friction,
    foot_normals,
    foot_inv_n2,
    foot_bounds,
    hand_capacity,
    hand_radii,
    motor_rows_m,
    motor_bias,
    motor_limits,
    motor_lo,
    motor_hi,
    motor_inv_n2,
    active,
    mask,
    *,
    roll_motors=False,
):
    prev_f = f
    # k = 0: affine root balance subspace
    t0 = f + c_aff
    cand0 = t0 + pinv @ (bias - root_m @ t0)
    c_aff_new = t0 - cand0
    change = jp.max(jp.abs(c_aff_new - c_aff))
    f = cand0

    # k = 1..10: disjoint foot pyramid halfspaces (LF=0..4, RF=5..9 in parallel)
    f_feet = f[:6].reshape(2, 3)
    c_feet_list = [c_feet[s] for s in range(5)]
    c_feet_new = []
    act_feet = active[:2, None]
    for side in range(5):
        fn = foot_normals[:, side, :]
        finv = foot_inv_n2[:, side]
        bnd = foot_bounds[side]
        c_old = c_feet_list[side]
        t = f_feet + c_old
        dot = jp.sum(fn * t, axis=-1)
        alpha = jp.maximum(0.0, dot - bnd) * finv
        proj = t - alpha[:, None] * fn
        cand_feet = jp.where(act_feet, proj, t)
        c_new = t - cand_feet
        change = jp.maximum(change, jp.max(jp.abs(c_new - c_old)))
        c_feet_new.append(c_new)
        f_feet = cand_feet

    # k = 11..12: disjoint hand Euclidean force balls
    f_hand = f[6:12].reshape(2, 3)
    t_hand = f_hand + c_hand
    norm_hand = jp.linalg.norm(t_hand, axis=-1)
    scale_hand = jp.minimum(1.0, hand_radii / jp.maximum(norm_hand, 1e-30))
    cand_hand = t_hand * scale_hand[:, None]
    c_hand_new = t_hand - cand_hand
    change = jp.maximum(change, jp.max(jp.abs(c_hand_new - c_hand)))

    # k = 13..16: disabled limb zero-projections
    f_4 = jp.concatenate((f_feet, cand_hand), axis=0)
    t_dis = f_4 + c_dis
    cand_4 = jp.where(active[:, None], t_dis, 0.0)
    c_dis_new = t_dis - cand_4
    change = jp.maximum(change, jp.max(jp.abs(c_dis_new - c_dis)))
    f = cand_4.reshape(12)

    # Motor torque slabs, unrolled for the compiled actuator count.
    def slab(m_idx, f, change):
        row = motor_rows_m[m_idx]
        c_old = c_mot[m_idx]
        t_m = f + c_old
        val = jp.dot(row, t_m)
        desired = jp.clip(val, motor_lo[m_idx], motor_hi[m_idx])
        cand_m = t_m + ((desired - val) * motor_inv_n2[m_idx]) * row
        c_new = t_m - cand_m
        change = jp.maximum(change, jp.max(jp.abs(c_new - c_old)))
        return cand_m, change, c_new

    if roll_motors:
        def motor(m_idx, state):
            prev, ch, corrections = state
            force, ch, c_new = slab(m_idx, prev, ch)
            return force, ch, corrections.at[m_idx].set(c_new)
        f, change, c_mot_new = jax.lax.fori_loop(0, motor_rows_m.shape[0], motor, (f, change, c_mot))
    else:
        corrections = []
        for m_idx in range(motor_rows_m.shape[0]):
            f, change, c_new = slab(m_idx, f, change)
            corrections.append(c_new)
        c_mot_new = jp.stack(corrections, axis=0)

    admitted, _, _ = _assess_one_fp64(
        f,
        root_m,
        bias,
        foot_rotation,
        friction,
        hand_capacity,
        motor_rows_m,
        motor_bias,
        motor_limits,
        active,
        mask,
    )
    done = admitted & (change <= 1e-10) & (jp.max(jp.abs(f - prev_f)) <= 1e-10)
    return (
        f,
        c_aff_new,
        jp.stack(c_feet_new, axis=0),
        c_hand_new,
        c_dis_new,
        c_mot_new,
        done,
    )


def allocate_batch_fast(
    root,
    bias,
    nominal,
    foot_rotation,
    friction,
    hand_capacity,
    motor_rows,
    motor_bias,
    motor_limits,
    active,
    enabled,
    *,
    max_iterations: int = 2000,
    unroll_block: int = 4,
    disabled_valid: bool = True,
    roll_motors: bool = False,
):
    """Batched FP64 Dykstra allocator across leading dimension B via vmap + straight-line sweeps."""
    with enable_x64():
        (
            root,
            bias,
            nominal,
            foot_rotation,
            friction,
            hand_capacity,
            motor_rows,
            motor_bias,
            motor_limits,
        ) = (
            jp.asarray(v, jp.float64)
            for v in (
                root,
                bias,
                nominal,
                foot_rotation,
                friction,
                hand_capacity,
                motor_rows,
                motor_bias,
                motor_limits,
            )
        )
        active = jp.asarray(active, bool)
        enabled = jp.asarray(enabled, bool)
        batch_size = root.shape[0]

        (
            force0,
            done0,
            root_m,
            pinv,
            foot_normals,
            foot_inv_n2,
            foot_bounds,
            hand_radii,
            motor_rows_m,
            motor_lo,
            motor_hi,
            motor_inv_n2,
            mask,
        ) = jax.vmap(_prepare_one_fp64)(
            root,
            bias,
            nominal,
            foot_rotation,
            friction,
            hand_capacity,
            motor_rows,
            motor_bias,
            motor_limits,
            active,
            enabled,
        )

        c_aff0 = jp.zeros((batch_size, 12), jp.float64)
        c_feet0 = jp.zeros((batch_size, 5, 2, 3), jp.float64)
        c_hand0 = jp.zeros((batch_size, 2, 3), jp.float64)
        c_dis0 = jp.zeros((batch_size, 4, 3), jp.float64)
        c_mot0 = jp.zeros_like(motor_rows)
        iters0 = jp.zeros((batch_size,), jp.int32)

        def cond(carry):
            iters, _, _, _, _, _, _, done = carry
            return jp.any((iters < max_iterations) & ~done)

        def body(carry):
            iters, f, c_aff, c_feet, c_hand, c_dis, c_mot, done = carry
            for _ in range(unroll_block):
                lane_active = (iters < max_iterations) & ~done
                f_n, ca_n, cf_n, ch_n, cd_n, cm_n, sweep_done = jax.vmap(
                    lambda *args: _sweep_one_fp64(*args, roll_motors=roll_motors))(
                    f,
                    c_aff,
                    c_feet,
                    c_hand,
                    c_dis,
                    c_mot,
                    root_m,
                    bias,
                    pinv,
                    foot_rotation,
                    friction,
                    foot_normals,
                    foot_inv_n2,
                    foot_bounds,
                    hand_capacity,
                    hand_radii,
                    motor_rows_m,
                    motor_bias,
                    motor_limits,
                    motor_lo,
                    motor_hi,
                    motor_inv_n2,
                    active,
                    mask,
                )
                f = jp.where(lane_active[:, None], f_n, f)
                c_aff = jp.where(lane_active[:, None], ca_n, c_aff)
                c_feet = jp.where(lane_active[:, None, None, None], cf_n, c_feet)
                c_hand = jp.where(lane_active[:, None, None], ch_n, c_hand)
                c_dis = jp.where(lane_active[:, None, None], cd_n, c_dis)
                c_mot = jp.where(lane_active[:, None, None], cm_n, c_mot)
                iters = jp.where(lane_active, iters + 1, iters)
                done = done | (lane_active & sweep_done)
            return iters, f, c_aff, c_feet, c_hand, c_dis, c_mot, done

        iters, force, _, _, _, _, _, _ = jax.lax.while_loop(
            cond, body, (iters0, force0, c_aff0, c_feet0, c_hand0, c_dis0, c_mot0, done0)
        )
        valid, torque, residual = jax.vmap(_assess_one_fp64)(
            force,
            root_m,
            bias,
            foot_rotation,
            friction,
            hand_capacity,
            motor_rows_m,
            motor_bias,
            motor_limits,
            active,
            mask,
        )
        out_torque = jp.where(enabled[:, None], torque, 0.0).astype(jp.float32)
        out_valid = jp.where(enabled, valid, disabled_valid)
        out_force = jp.where(enabled[:, None], force, 0.0).astype(jp.float32)
        return out_torque, out_valid, out_force, residual, iters


def solve_low_high_allocations(
    env,
    s,
    pre,
    mean,
    body_jac,
    bias,
    rotations,
    friction,
    caps,
    low_active,
    high_active,
    enabled_worlds,
):
    """Solve both 'low' and 'high' support allocations across nworld in one batched call."""
    n = env.nworld
    bodies = jp.concatenate((env.effector_bodies[2:], env.effector_bodies[:2]))
    gravity = jp.asarray(env.native.opt.gravity, jp.float32)
    alloc_order = jp.asarray(ALLOCATOR_ORDER)

    # Concatenate low [0:n] and high [n:2n] along the batch axis.
    active_2 = jp.concatenate((low_active, high_active), axis=0)
    mask_2 = active_2[:, alloc_order]  # (2n, 4)
    start_idx_2 = jp.concatenate((s.start_index, s.start_index), axis=0)
    mean_2 = jp.concatenate((mean, mean), axis=0)
    cold_feet_2 = env.cold_frames["foot_points"][start_idx_2]
    hand_pts_2 = jp.concatenate((pre.site_xpos[:, env.effectors[:2]], pre.site_xpos[:, env.effectors[:2]]), axis=0)
    points_2 = jp.concatenate((jp.where(active_2[:, 2:, None], mean_2, cold_feet_2), hand_pts_2), axis=1)

    cdof_2 = jp.concatenate((pre.cdof, pre.cdof), axis=0)
    subcom_2 = jp.concatenate(
        (pre.subtree_com[:, env.body_root_ids[bodies]], pre.subtree_com[:, env.body_root_ids[bodies]]), axis=0
    )
    jac_2 = point_jacobians(env.dof_ancestors[None, bodies], cdof_2, points_2, subcom_2)
    rows_2 = jp.transpose(jac_2, (0, 3, 1, 2)).reshape(2 * n, 31, 12)
    rows_2 = jp.where(jp.repeat(mask_2, 3, axis=1)[:, None], rows_2, 0.0)

    nf = jp.sum(mask_2[:, :2], axis=1, keepdims=True)
    nh = jp.sum(mask_2[:, 2:], axis=1, keepdims=True)
    foot_share = jp.where(nh > 0, 0.8, 1.0) * mask_2[:, :2] / jp.maximum(nf, 1)
    hand_share = jp.where(nf > 0, 0.2, 1.0) * mask_2[:, 2:] / jp.maximum(nh, 1)
    nominal_2 = (jp.concatenate((foot_share, hand_share), axis=1)[:, :, None] * (-env.mass * gravity)).reshape(
        2 * n, 12
    )

    bias_2 = jp.concatenate((bias, bias), axis=0)
    rot_2 = jp.concatenate((rotations, rotations), axis=0)
    fric_2 = jp.concatenate((friction, friction), axis=0)
    caps_2 = jp.concatenate((caps, caps), axis=0)
    enabled_2 = jp.concatenate((enabled_worlds, enabled_worlds), axis=0)

    ff_2, valid_2, _, residual_2, iters_2 = allocate_batch_fast(
        rows_2[:, :6],
        bias_2[:, :6],
        nominal_2,
        rot_2,
        fric_2,
        jp.where(active_2[:, :2], caps_2, 1.0),
        rows_2[:, 6:],
        bias_2[:, 6:],
        jp.broadcast_to(env.gear, (2 * n, 25)),
        mask_2,
        enabled_2,
        disabled_valid=False,
    )
    residual_2 = jp.where(enabled_2, residual_2.astype(jp.float32), 0.0)
    return (
        (ff_2[:n], valid_2[:n], residual_2[:n], iters_2[:n]),
        (ff_2[n:], valid_2[n:], residual_2[n:], iters_2[n:]),
    )


# ---------------------------------------------------------------------------
# 2. Deduplicated Reference Mapper (reach_requests_fast / brake_requests_fast)
# ---------------------------------------------------------------------------


def _measured_arm_brake_fast(
    reference,
    command,
    moving,
    hands,
    hand_normals,
    feet,
    shoes,
    target_position,
    target_normal,
    target_rotation,
    ranges,
    motor_names,
    *,
    root_position,
    root_rotation,
    action_scale=0.25,
    xp=jp,
):
    """Measured-root 5-fraction solver avoiding duplicate cold-IK and stationary-limb passes."""
    names = tuple(motor_names)
    order = xp.asarray([names.index(name) for name in MOTOR_NAMES])
    inverse = xp.asarray([MOTOR_NAMES.index(name) for name in names])
    dtype = xp.result_type(reference, command, root_position, root_rotation, xp.float32)

    command = xp.asarray(command, dtype=dtype)
    reference = xp.asarray(reference, dtype=dtype)
    moving = xp.asarray(moving)
    hands = xp.asarray(hands, dtype=dtype)
    hand_normals = xp.asarray(hand_normals, dtype=dtype)
    feet = xp.asarray(feet, dtype=dtype)
    shoes = xp.asarray(shoes, dtype=dtype)
    goal = xp.asarray(target_position, dtype=dtype)
    normal = xp.asarray(target_normal, dtype=dtype)
    facing = xp.asarray(target_rotation, dtype=dtype)
    root = xp.asarray(root_position, dtype=dtype)
    rotation = xp.asarray(root_rotation, dtype=dtype)
    limits = xp.asarray(ranges, dtype=dtype)[order]

    shape = command.shape[:-1]
    seed = reference[..., order]

    # Validate measured root pose (cold frames/seed/command/facing/normal already checked by stance)
    finite_root = xp.all(xp.isfinite(root), axis=-1) & xp.all(xp.isfinite(rotation), axis=(-2, -1))
    safe_rot = xp.where(xp.isfinite(rotation), rotation, 0.0)
    proper_rot = (
        xp.max(xp.abs(xp.swapaxes(safe_rot, -1, -2) @ safe_rot - xp.eye(3, dtype=dtype)), axis=(-2, -1))
        <= ORIENTATION_TOLERANCE
    ) & (xp.abs(xp.linalg.det(safe_rot) - 1.0) <= ORIENTATION_TOLERANCE)
    valid_measured = (
        finite_root
        & proper_rot
        & xp.all((seed >= limits[:, 0]) & (seed <= limits[:, 1]), axis=-1)
    )
    safe_root = xp.where(xp.isfinite(root), root, 0.0)

    # Interpolated hand goal across the 5 fractions (only used when moving in {0, 1})
    selected = moving[..., None] == xp.arange(4)
    points = xp.concatenate((hands, feet), axis=-2)
    normals_all = xp.concatenate((hand_normals, shoes[..., :, :, 2]), axis=-2)
    source = xp.sum(xp.where(selected[..., :, None], points, 0.0), axis=-2)
    source_normal = xp.sum(xp.where(selected[..., :, None], normals_all, 0.0), axis=-2)

    normal_u = normal / xp.maximum(xp.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    axis = xp.eye(3, dtype=dtype)[xp.argmin(xp.abs(normal_u), axis=-1)]
    tangent = axis - xp.sum(axis * normal_u, axis=-1, keepdims=True) * normal_u
    tangent = tangent / xp.maximum(xp.linalg.norm(tangent, axis=-1, keepdims=True), 1e-12)

    fractions = xp.asarray(GOAL_FRACTIONS, dtype=dtype)
    scaled = command[..., None, 4:7] * fractions[:, None]
    progress = scaled[..., 0]
    blended = (1.0 - progress[..., None]) * source_normal[..., None, :] + progress[..., None] * normal_u[..., None, :]
    length = xp.linalg.norm(blended, axis=-1, keepdims=True)
    blended = blended / xp.maximum(length, 1e-12)
    position = (
        source[..., None, :]
        + progress[..., None] * (goal - source)[..., None, :]
        + scaled[..., 1, None] * blended
        + scaled[..., 2, None] * tangent[..., None, :]
    )

    # Solve stationary torso, both legs, and both arms; solve legs ONCE across (N,) instead of (N, 5).
    shoulder, torso = _shoulders(safe_root, safe_rot, seed, xp)  # (N, 2, 3), (N, 3, 3)
    ankle = feet - _mv(shoes, xp.asarray([0.0, 0.09, -0.025], dtype=dtype), xp)
    hip = safe_root[..., None, :] + _mv(
        safe_rot[..., None, :, :], xp.asarray([[-0.1275, 0.0, -0.049], [0.1275, 0.0, -0.049]], dtype=dtype), xp
    )
    leg, leg_ok = _legs(
        ankle - hip,
        shoes,
        safe_rot,
        seed[..., 13:].reshape((*shape, 2, 6)),
        limits[13:].reshape(2, 6, 2),
        xp,
    )

    # For arms, moving arm uses (N, 5) goal; non-moving arm stays at cold frame (identical across 5 fractions).
    hand_sel = (moving[..., None] == xp.arange(2))[..., None, :, None]  # (..., 1, 2, 1)
    goal_hands = xp.where(hand_sel, position[..., :, None, :], hands[..., None, :, :])  # (..., 5, 2, 3)
    goal_normals = xp.where(hand_sel, blended[..., :, None, :], hand_normals[..., None, :, :])  # (..., 5, 2, 3)

    arm, arm_ok = _arms(
        goal_hands + 0.04 * goal_normals - shoulder[..., None, :, :],
        goal_normals,
        torso[..., None, :, :],
        xp.broadcast_to(seed[..., None, 3:13], (*shape, len(GOAL_FRACTIONS), 2 * 5)).reshape(
            (*shape, len(GOAL_FRACTIONS), 2, 5)
        ),
        limits[3:13].reshape(2, 5, 2),
        xp,
    )

    leg_flat = leg.reshape((*shape, 12))
    leg_rom_ok = xp.all(leg_ok, axis=-1) & xp.all(
        xp.isfinite(leg_flat) & (leg_flat >= limits[13:, 0]) & (leg_flat <= limits[13:, 1]), axis=-1
    )
    waist_rom_ok = xp.all(
        xp.isfinite(seed[..., :3]) & (seed[..., :3] >= limits[:3, 0]) & (seed[..., :3] <= limits[:3, 1]), axis=-1
    )
    arm_flat = arm.reshape((*shape, len(GOAL_FRACTIONS), 10))
    arm_rom_ok = xp.all(arm_ok, axis=-1) & xp.all(
        xp.isfinite(arm_flat) & (arm_flat >= limits[3:13, 0]) & (arm_flat <= limits[3:13, 1]), axis=-1
    )

    # Check FK once for legs (on (N,)) and over (N, 5) for arms via full _frames or exact split FK.
    candidate_0 = xp.concatenate((seed[..., :3], arm_flat[..., 0, :], leg_flat), axis=-1)
    checked_legs = _frames(safe_root, safe_rot, candidate_0, xp)
    leg_fk_ok = (
        xp.max(xp.abs(checked_legs[2] - feet), axis=(-2, -1)) <= POSITION_TOLERANCE_M
    ) & (
        xp.max(xp.abs(checked_legs[3] - shoes), axis=(-3, -2, -1)) <= ORIENTATION_TOLERANCE
    )

    # Arm FK across 5 fractions using already-computed shoulder and torso!
    arm_q = arm_flat.reshape((*shape, len(GOAL_FRACTIONS), 2, 5))
    upper = torso[..., None, None, :, :] @ (
        _rot(arm_q[..., 0], 0, xp) @ _rot(arm_q[..., 1], 1, xp) @ _rot(arm_q[..., 2], 2, xp)
    )
    forearm = upper @ _rot(arm_q[..., 3], 0, xp)
    actual_normals = (forearm @ _rot(arm_q[..., 4], 0, xp))[..., :, 2]
    actual_hands = shoulder[..., None, :, :] - 0.31 * upper[..., :, 2] - 0.27 * forearm[..., :, 2] - 0.04 * actual_normals
    arm_fk_ok = (
        xp.max(xp.abs(actual_hands - goal_hands), axis=(-2, -1)) <= POSITION_TOLERANCE_M
    ) & (
        xp.max(xp.abs(actual_normals - goal_normals), axis=(-2, -1)) <= ORIENTATION_TOLERANCE
    )

    possible = (
        valid_measured[..., None]
        & waist_rom_ok[..., None]
        & leg_rom_ok[..., None]
        & leg_fk_ok[..., None]
        & arm_rom_ok
        & arm_fk_ok
        & (length[..., 0] > 1e-7)
    )
    best = xp.argmax(possible, axis=-1)
    target_arm = xp.take_along_axis(arm_flat, best[..., None, None], axis=-2)[..., 0, :]
    target_candidate = xp.concatenate((seed[..., :3], target_arm, leg_flat), axis=-1)[..., inverse]
    selected_pos = xp.take_along_axis(position, best[..., None, None], axis=-2)[..., 0, :]
    valid = valid_measured & xp.any(possible, axis=-1)
    fraction = xp.where(valid, fractions[best], 0.0)
    return target_candidate, valid, fraction, selected_pos


def reach_requests_fast(
    initial_qpos,
    reference,
    command,
    moving,
    source_hand_points,
    source_hand_normals,
    source_foot_points,
    source_foot_rotations,
    target_position,
    target_normal,
    target_rotation,
    ranges,
    motor_names,
    *,
    root_position,
    root_rotation,
    brake,
    reference_tau_s=1.5,
    action_scale=0.25,
    xp=jp,
):
    """Equivalent to contact_task_stance.reach_requests without duplicate cold/stationary IK calls."""
    del brake
    stance = contact_task_requests(
        initial_qpos,
        reference,
        command,
        moving,
        source_hand_points,
        source_hand_normals,
        source_foot_points,
        source_foot_rotations,
        target_position,
        target_normal,
        target_rotation,
        ranges,
        motor_names,
        reference_tau_s=reference_tau_s,
        action_scale=action_scale,
        xp=xp,
    )
    command_a = xp.asarray(command)
    moving_a = xp.asarray(moving)
    active = (moving_a >= 0) & (moving_a < 2) & xp.any(command_a[..., 4:7] != 0.0, axis=-1)

    target_cand, meas_valid, meas_frac, meas_pos = _measured_arm_brake_fast(
        reference,
        command_a,
        moving_a,
        source_hand_points,
        source_hand_normals,
        source_foot_points,
        source_foot_rotations,
        target_position,
        target_normal,
        target_rotation,
        ranges,
        motor_names,
        root_position=root_position,
        root_rotation=root_rotation,
        action_scale=action_scale,
        xp=xp,
    )

    mask = xp.asarray(
        [
            [
                name.startswith(side + "_") and any(k in name for k in ("shoulder", "elbow", "wrist"))
                for name in motor_names
            ]
            for side in ("left", "right")
        ]
    )
    selected = xp.any((moving_a[..., None] == xp.arange(2))[..., :, None] & mask, axis=-2) & active[..., None]
    valid = stance.valid & (~active | meas_valid)
    selected_request = xp.clip(2.0 * (target_cand - xp.asarray(reference)) / (0.25 * action_scale), -1.0, 1.0)
    requests = xp.where(selected, selected_request, stance.motor_requests)
    target = xp.where(selected, target_cand, stance.target_reference)
    valid_fraction = xp.where(
        valid,
        xp.where(active, xp.minimum(stance.valid_fraction, meas_frac), stance.valid_fraction),
        0.0,
    )
    sel_pos = xp.where(active[..., None], meas_pos, stance.selected_target_position)
    return ContactTaskReference(
        xp.where(valid[..., None], requests, 0.0),
        xp.where(valid[..., None], target, reference),
        stance.virtual_root_position,
        stance.virtual_root_rotation,
        valid,
        valid_fraction,
        sel_pos,
    )


# ---------------------------------------------------------------------------
# 3. Single-Pass Fused Contact & Constraint Reduction
# ---------------------------------------------------------------------------


def measure_fast(env, d, assigned, goals, moving):
    """Single-pass reduction of the shared Warp contact and constraint pools."""
    p, n = d._impl, env.nworld
    count = p.contact__geom.shape[0]
    contact_valid = jp.arange(count) < p.nacon.reshape(-1)[0]
    world = jp.clip(p.contact__worldid, 0, n - 1)
    geom = jp.maximum(p.contact__geom, 0)
    address = p.contact__efc_address[:, 0]
    valid = contact_valid & (address >= 0) & (address < p.nefc[world])
    row = jp.clip(address[:, None] + jp.arange(4), 0, p.efc__force.shape[1] - 1)
    pyramid = p.efc__force[world[:, None], row]
    normal_force = jp.where(p.contact__dim == 1, pyramid[:, 0], jp.sum(pyramid, axis=1))
    tangents = jp.stack(
        (
            p.contact__friction[:, 0] * (pyramid[:, 0] - pyramid[:, 1]),
            p.contact__friction[:, 1] * (pyramid[:, 2] - pyramid[:, 3]),
        ),
        axis=1,
    )
    tangents = jp.where((p.contact__dim == 1)[:, None], 0.0, tangents)
    tangential_force = jp.where(p.contact__dim == 1, 0.0, jp.linalg.norm(tangents, axis=1))

    match = (geom[:, 0, None] == env.effector_geoms) | (geom[:, 1, None] == env.effector_geoms)
    other = jp.where(geom[:, 0, None] == env.effector_geoms, geom[:, 1, None], geom[:, 0, None])
    surface = other[:, :, None] == env.hold_geoms
    contact_mask = contact_valid[:, None, None] & match[:, :, None] & surface
    contacts = jp.zeros((n, 4, len(env.holds)), jp.int32).at[world].add(contact_mask.astype(jp.int32))
    assembled_contacts = jp.zeros((n, 4), jp.int32).at[world].add((contact_valid[:, None] & match).astype(jp.int32))

    allowed = (other == env.hold_geoms[assigned[world]]) | (
        (jp.arange(4)[None, :] == moving[world, None]) & (other == env.hold_geoms[goals[world]])
    )
    permitted = jp.any(match & allowed, axis=1)
    bad = valid & ((normal_force > FORCE_EPS) | (tangential_force > FORCE_EPS)) & ~permitted
    bad |= valid & ~jp.isin(p.contact__dim, jp.asarray([1, 3]))
    bad |= valid & (
        ~jp.isfinite(normal_force)
        | ~jp.isfinite(tangential_force)
        | ~jp.all(jp.isfinite(p.contact__friction), axis=1)
        | ~jp.all(jp.isfinite(p.contact__frame), axis=(1, 2))
    )

    # Precompute all body spatial velocities once instead of twice in _point_velocity.
    body_spatial = jp.einsum("bd,ndc,nd->nbc", env.dof_ancestors, d.cdof, d.qvel)
    feet_geoms = env.effector_geoms[2:]
    normal = jp.where(
        (geom[:, 1, None] == feet_geoms)[..., None],
        p.contact__frame[:, None, 0, :],
        -p.contact__frame[:, None, 0, :],
    )
    points = jp.broadcast_to(p.contact__pos[:, None, :], (count, 2, 3))
    foot_bodies = env.effector_bodies[None, 2:]
    s_foot = body_spatial[world[:, None], foot_bodies]
    v_foot = s_foot[..., 3:] + jp.cross(s_foot[..., :3], points - d.subtree_com[world[:, None], env.body_roots[foot_bodies]])
    other_bodies = env.body_ids[other[:, 2:]]
    s_other = body_spatial[world[:, None], other_bodies]
    v_other = s_other[..., 3:] + jp.cross(
        s_other[..., :3], points - d.subtree_com[world[:, None], env.body_roots[other_bodies]]
    )
    velocity = v_foot - v_other
    slip = jp.linalg.norm(velocity - normal * jp.sum(velocity * normal, axis=-1, keepdims=True), axis=-1)

    sole = d.geom_xmat[world[:, None], feet_geoms[None], :, 2]
    alignment = jp.einsum("cfi,hi->cfh", normal, env.foot_normals)
    mu = jp.min(p.contact__friction[:, :2], axis=-1)
    admissible = (jp.sum(sole * normal, axis=-1)[:, :, None] >= 0.9) & (alignment >= 0.9)
    admissible &= env.affordances[None, 2:, :] & (normal_force[:, None, None] > 0.0)
    admissible &= (tangential_force <= mu * normal_force + FORCE_EPS)[:, None, None]

    foot_contacts = contact_mask[:, 2:, :] & valid[:, None, None]
    point_mask = foot_contacts & admissible
    forces = jp.zeros((n, 2, len(env.holds))).at[world].add(jp.where(point_mask, normal_force[:, None, None], 0.0))
    point_count = jp.zeros((n, 2, len(env.holds))).at[world].add(point_mask.astype(jp.float32))
    point_sum = (
        jp.zeros((n, 2, len(env.holds), 3))
        .at[world]
        .add(jp.where(point_mask[..., None], p.contact__pos[:, None, None, :], 0.0))
    )
    point_mean = point_sum / jp.maximum(point_count[..., None], 1.0)
    speeds = (
        jp.zeros_like(forces)
        .at[world]
        .max(jp.where(foot_contacts & (normal_force > FORCE_EPS)[:, None, None], slip[:, :, None], 0.0))
    )
    utilization = (
        jp.zeros_like(forces)
        .at[world]
        .max(
            jp.where(
                foot_contacts & (normal_force > FORCE_EPS)[:, None, None],
                (tangential_force / jp.maximum(mu * normal_force, 1e-12))[:, None, None],
                0.0,
            )
        )
    )
    bad |= jp.any(foot_contacts & ~admissible & (normal_force > FORCE_EPS)[:, None, None], axis=(1, 2))
    bad |= valid & jp.any(match[:, 2:] & ~jp.isfinite(slip), axis=1)
    bad_world = jp.zeros(n, jp.int32).at[world].max(bad.astype(jp.int32)) > 0

    rotation = d.geom_xmat[world[:, None], feet_geoms[None]]
    local = jp.einsum("cfji,cfj->cfi", rotation, points - d.geom_xpos[world[:, None], feet_geoms[None]])
    local = local / env.sizes[feet_geoms[None]]
    weight = jp.where(jp.any(point_mask, axis=-1) & (local[..., 2] <= -0.8), normal_force[:, None], 0.0)
    medial = local[..., 0] * jp.asarray([1.0, -1.0])
    bands = jp.stack((local[..., 1] >= 0.6, local[..., 1] <= -0.6, medial >= 0.6, medial <= -0.6), axis=-1)
    summed = (
        jp.zeros((n, 2, 7))
        .at[world]
        .add(weight[..., None] * jp.concatenate((local, bands.astype(jp.float32)), axis=-1))
    )
    load = jp.zeros((n, 2)).at[world].add(weight)
    patch = jp.concatenate((summed / jp.maximum(load[..., None], 1e-12), (load > 0.0)[..., None]), axis=-1)

    rows = jp.arange(p.efc__force.shape[1])[None, :] < p.nefc[:, None]
    equality = rows & (p.efc__type == 0)
    eqid = jp.clip(p.efc__id, 0, env.native.neq - 1)
    hand_id = env.eq_hands[eqid]
    hand_mask = equality[:, :, None] & (hand_id[:, :, None] == jp.arange(2))
    loads = jp.sqrt(jp.sum(jp.where(hand_mask, jp.square(p.efc__force)[:, :, None], 0.0), axis=1))
    hand_rows = jp.sum(hand_mask, axis=1)
    hand_active = jp.sum(d.eq_active[:, :, None] & (env.eq_hands[:, None] == jp.arange(2)), axis=1)
    hand_hold = jp.max(
        jp.where(d.eq_active[:, :, None] & (env.eq_hands[:, None] == jp.arange(2)), env.eq_holds[None, :, None], -1),
        axis=1,
    )
    wrench = (
        normal_force[:, None] * p.contact__frame[:, 0, :]
        + tangents[:, 0, None] * p.contact__frame[:, 1, :]
        + tangents[:, 1, None] * p.contact__frame[:, 2, :]
    )
    external = env.body_roots[env.body_ids[geom[:, 0]]] != env.body_roots[env.body_ids[geom[:, 1]]]
    sign = jp.where(geom[:, 1, None] == env.effector_geoms, 1.0, -1.0)
    vectors = jp.where((match & valid[:, None] & external[:, None])[..., None], sign[..., None] * wrench[:, None, :], 0.0)
    world_force = jp.zeros((n, 4, 3)).at[world].add(vectors)
    axes = jax.nn.one_hot(jp.maximum(jp.cumsum(equality, axis=1) - 1, 0) % 3, 3)
    hand_vectors = jp.einsum("nrh,nra,nr->nha", hand_mask.astype(jp.float32), axes, p.efc__force)
    world_force = world_force.at[:, :2].add(hand_vectors)
    overflow = jp.broadcast_to(jp.any(p.overflow != 0), (n,))
    return ContactTaskMeasurements(
        forces,
        speeds,
        contacts,
        loads,
        hand_rows,
        hand_hold,
        hand_active,
        bad_world,
        overflow,
        utilization,
        patch,
        world_force,
        point_mean,
        point_count,
        assembled_contacts,
        load,
    )


# ---------------------------------------------------------------------------
# 4. Scalable Warp Pool Resizing
# ---------------------------------------------------------------------------


def recommended_pool_sizes(nworld: int) -> tuple[int, int]:
    """Conservative pool bounds verified against Reach20/Release (<=42 nefc, ~8.5 contacts/world)."""
    naconmax = max(512, 48 * nworld)
    njmax = 128
    return naconmax, njmax


def resize_warp_pools(env, *, naconmax: int | None = None, njmax: int | None = None):
    """Rebuild env's initial_data/_blank_data with tighter Warp pool capacities while keeping overflow guards."""
    rec_nacon, rec_nj = recommended_pool_sizes(env.nworld)
    target_nacon = rec_nacon if naconmax is None else int(naconmax)
    target_nj = rec_nj if njmax is None else int(njmax)
    gpu_model = mujoco.MjModel.from_xml_string(env.identity["xml"])
    single = mjx.make_data(gpu_model, impl="warp", naconmax=target_nacon, njmax=target_nj)
    single = single.replace(
        qpos=env._blank_data.qpos[0],
        qvel=env._blank_data.qvel[0],
        eq_active=env._blank_data.eq_active[0],
    )
    batched = jax.vmap(lambda _: single)(jp.arange(env.nworld))
    env.initial_data = batched
    env._blank_data = batched
    # Pass _blank_data explicitly so JAX/persistent compilation cache keys encode (naconmax, njmax).
    compiled_reset = jax.jit(lambda _blank: env._reset())
    compiled_reset_done = jax.jit(lambda s, _blank: env._reset_done(s))
    env._compiled_reset = lambda: compiled_reset(env._blank_data)
    env.reset_done = lambda s: compiled_reset_done(s, env._blank_data)
    return target_nacon, target_nj


# ---------------------------------------------------------------------------
# 5. Fast Single-Forward-Per-Substep & Flattened 100-Substep Engine
# ---------------------------------------------------------------------------


def _mask_integration_fields(data, pre, frozen):
    updates = {}
    for name in INTEGRATION_FIELDS:
        old_arr = getattr(pre, name)
        new_arr = getattr(data, name)
        updates[name] = jp.where(_broadcast_mask(frozen, old_arr), old_arr, new_arr)
    return data.replace(**updates)


def _stance_support_torque_fast(env, s, pre, sample, raw):
    """World END impedance mapped to the 25 actuated motors using cached pre & sample."""
    bodies = env.effector_bodies[2:]
    ancestors = env.dof_ancestors[None, bodies]
    points = pre.site_xpos[:, env.effectors[2:]]
    jv = point_jacobians(ancestors, pre.cdof, points, pre.subtree_com[:, env.body_root_ids[bodies]])
    jr = jp.swapaxes(pre.cdof[:, None, :, :3] * ancestors[..., None], -1, -2)
    velocity = jp.einsum("nfid,nd->nfi", jv, pre.qvel)
    omega = jp.einsum("nfid,nd->nfi", jr, pre.qvel)
    contacts = jp.concatenate((sample.hand_hold, jp.argmax(sample.foot_force, axis=2)), axis=1)
    support = env._support_parts(sample, contacts, s.stamina, env._gap(pre, contacts))[:, 2:]
    mask = (
        support
        & env._sample_valid(sample)[:, None]
        & s.admitted[:, None]
        & jp.isfinite(sample.sole_normal_load)
        & (sample.sole_normal_load > 5.0)
        & (s.moving[:, None] != jp.arange(2) + 2)
        & (raw[:, 9:10] > 0.5)
        & ~s.done[:, None]
        & ~s.operational_abort[:, None]
    )
    force, moment = contact_task_stance.support_wrench(
        points,
        env.cold_frames["foot_points"][s.start_index],
        pre.geom_xmat[:, env.effector_geoms[2:]],
        env.cold_frames["foot_rotations"][s.start_index],
        velocity,
        omega,
        mask,
        xp=jp,
    )
    motor_jv = jp.where(mask[..., None, None], jv[..., 6:], 0.0)
    motor_jr = jp.where(mask[..., None, None], jr[..., 6:], 0.0)
    torque = jp.einsum("nfid,nfi->nd", motor_jv, force) + jp.einsum("nfid,nfi->nd", motor_jr, moment)
    return torque, dict(
        sole_impedance_torque_Nm=torque,
        sole_impedance_enabled=mask,
        sole_impedance_force_world_N=force,
        sole_impedance_moment_world_Nm=moment,
    )


def _point_velocity_d(env, d, body_spatial, body, point, world):
    spatial = body_spatial[world, body]
    return spatial[..., 3:] + jp.cross(spatial[..., :3], point - d.subtree_com[world, env.body_roots[body]])


def _observe_fast(env, s, endpoint, measurement):
    base = env._observe(s, endpoint, measurement)
    return base.obs, base.metrics


def _recontact_fast(env, s, endpoint, applied, end, source_gap):
    forbidden = s.forbidden
    source_one_hot = jax.nn.one_hot(s.source, len(env.holds), dtype=bool)
    has_other = jp.any(forbidden & ~source_one_hot)

    def fast_source(_):
        src_contacts = jp.take_along_axis(applied.contacts + end.contacts, s.source[:, :, None], axis=2)[..., 0]
        src_forbid = jp.take_along_axis(forbidden, s.source[:, :, None], axis=2)[..., 0]
        return jp.any(src_forbid & ((src_contacts > 0) | (source_gap <= 0.0)), axis=1)

    def full_all(_):
        all_gaps = jax.vmap(lambda h: env._gap(endpoint, jp.full((env.nworld, 4), h)), out_axes=2)(
            jp.arange(len(env.holds))
        )
        return jp.any(forbidden & ((applied.contacts + end.contacts > 0) | (all_gaps <= 0.0)), axis=(1, 2))

    return jax.lax.cond(
        jp.any(forbidden),
        lambda _: jax.lax.cond(has_other, full_all, fast_source, None),
        lambda _: jp.zeros(env.nworld, bool),
        None,
    )


class FastCarry(NamedTuple):
    """Compact GPU-resident state carried across substeps without ContactTaskState diagnostic bloat."""

    data: object
    pre_meas: object
    done: jax.Array
    success: jax.Array
    failure: jax.Array
    reference: jax.Array
    rate: jax.Array
    stamina: jax.Array
    assigned: jax.Array
    source: jax.Array
    goals: jax.Array
    moving: jax.Array
    separated: jax.Array
    support_ticks: jax.Array
    ready_ticks: jax.Array
    ready_previous: jax.Array
    ticks: jax.Array
    move: jax.Array
    previous_action: jax.Array
    filtered_acceleration: jax.Array
    work: jax.Array
    fatigue_updates: jax.Array
    release_ticks: jax.Array
    admitted: jax.Array
    forbidden: jax.Array
    skill_complete: jax.Array
    operational_abort: jax.Array
    support_fraction: jax.Array
    support_request: jax.Array
    separation_ticks: jax.Array
    start_index: jax.Array
    episode: jax.Array
    key: jax.Array
    commands: jax.Array
    metrics: dict


# Metrics required during training rollouts (Group A). Group B 5-phase 3D/4D
# integrals and camera-bounds are maintained in evaluation mode and omitted in
# internal training substeps.
_TRAIN_METRIC_KEYS = (
    "duration_s",
    "valid_support_s",
    "stable_s",
    "ready_s",
    "source_ticks",
    "task_ticks",
    "separation_samples",
    "landing_samples",
    "phase",
    "source_window_s",
    "task_window_s",
    "separation_window_s",
    "landing_window_s",
    "episode_return",
    "target_distance_m",
    "applied_target_distance_m",
    "target_necessary_bound_m",
    "target_necessary_feasible",
    "source_separated",
    "task_qualified",
    "target_acquired",
    "pending_release",
    "target_reference_feasible",
    "applied_target_reference_feasible",
    "endpoint_target_reference_feasible",
    "root_goal_delta_m",
    "root_half_size_m",
    "root_region_required",
    "root_region_outside_distance_m",
    "reach_excess_m",
    "applied_root_region_inside",
    "endpoint_root_region_inside",
    "reward_root_region_progress",
    "reward_reach_progress",
    "force_baseline_N",
    "force_ratios",
    "force_baseline_available",
    "active_contacts",
    "current_hold_ids",
    "contact_forces",
    "raw_action",
    "mapper_valid",
    "mapper_valid_fraction",
    "mapper_target_reference",
    "mapper_virtual_root_position",
    "previous_acceleration",
    "cached_mask",
    "cached_holds",
    "cached_grip_mode",
    "allocation_last_tick",
    "feedforward_Nm",
    "low_feedforward_Nm",
    "low_valid",
    "low_calls",
    "low_residual",
    "high_feedforward_Nm",
    "high_valid",
    "high_calls",
    "high_residual",
    "applied_support_valid",
    "endpoint_support_valid",
    "applied_assembled_contacts",
    "endpoint_assembled_contacts",
    "applied_sole_normal_load_N",
    "endpoint_sole_normal_load_N",
    "applied_forces_N",
    "endpoint_forces_N",
    "applied_source_gap_m",
    "endpoint_source_gap_m",
    "intervals",
)


def _extract_fast_carry(env, state: ContactTaskState, pre_data, pre_meas, *, retain_diagnostics: bool) -> FastCarry:
    if retain_diagnostics:
        metrics = dict(state.metrics)
    else:
        old = state.metrics
        metrics = {k: old[k] for k in _TRAIN_METRIC_KEYS if k in old}
        for optional_key in (
            "raw_episode_return",
            "local_acquired_ever",
            "positive_brake_ready",
            "sole_impedance_torque_Nm",
            "sole_impedance_enabled",
            "sole_impedance_force_world_N",
            "sole_impedance_moment_world_Nm",
            "edge_samples",
            "edge_sample_valid",
            "edge_window_s",
            "edge_window_max_s",
            "edge_qualified",
            "edge_min_sole_load_N",
            "edge_fraction_min",
            "edge_centroid_min",
        ):
            if optional_key in old:
                metrics[optional_key] = old[optional_key]
    return FastCarry(
        data=pre_data,
        pre_meas=pre_meas,
        done=state.done,
        success=state.success,
        failure=state.failure,
        reference=state.reference,
        rate=state.rate,
        stamina=state.stamina,
        assigned=state.assigned,
        source=state.source,
        goals=state.goals,
        moving=state.moving,
        separated=state.separated,
        support_ticks=state.support_ticks,
        ready_ticks=state.ready_ticks,
        ready_previous=state.ready_previous,
        ticks=state.ticks,
        move=state.move,
        previous_action=state.previous_action,
        filtered_acceleration=state.filtered_acceleration,
        work=state.work,
        fatigue_updates=state.fatigue_updates,
        release_ticks=state.release_ticks,
        admitted=state.admitted,
        forbidden=state.forbidden,
        skill_complete=state.skill_complete,
        operational_abort=state.operational_abort,
        support_fraction=state.support_fraction,
        support_request=state.support_request,
        separation_ticks=state.separation_ticks,
        start_index=state.start_index,
        episode=state.episode,
        key=state.key,
        commands=state.commands,
        metrics=metrics,
    )


def _restore_contact_state(
    env, template: ContactTaskState, carry: FastCarry, reward: jax.Array, elapsed: jax.Array, *, compute_obs: bool
) -> ContactTaskState:
    merged_metrics = dict(template.metrics)
    merged_metrics.update(carry.metrics)
    restored = template._replace(
        data=carry.data,
        reward=reward,
        done=carry.done,
        success=carry.success,
        failure=carry.failure,
        elapsed=elapsed,
        reference=carry.reference,
        rate=carry.rate,
        stamina=carry.stamina,
        assigned=carry.assigned,
        source=carry.source,
        goals=carry.goals,
        moving=carry.moving,
        separated=carry.separated,
        support_ticks=carry.support_ticks,
        ready_ticks=carry.ready_ticks,
        ready_previous=carry.ready_previous,
        ticks=carry.ticks,
        move=carry.move,
        previous_action=carry.previous_action,
        filtered_acceleration=carry.filtered_acceleration,
        work=carry.work,
        fatigue_updates=carry.fatigue_updates,
        release_ticks=carry.release_ticks,
        admitted=carry.admitted,
        forbidden=carry.forbidden,
        skill_complete=carry.skill_complete,
        operational_abort=carry.operational_abort,
        support_fraction=carry.support_fraction,
        support_request=carry.support_request,
        separation_ticks=carry.separation_ticks,
        start_index=carry.start_index,
        episode=carry.episode,
        key=carry.key,
        commands=carry.commands,
        metrics=merged_metrics,
    )
    if compute_obs:
        base_obs = env._observe(restored, carry.data, carry.pre_meas)
        restored = restored._replace(obs=base_obs.obs, metrics=base_obs.metrics)
    return restored


def _fast_substep(
    env,
    carry: FastCarry,
    action: jax.Array,
    frozen: jax.Array,
    *,
    retain_diagnostics: bool,
    reach_reward_cfg: dict | None,
) -> tuple[FastCarry, jax.Array]:
    """Execute one 2 ms physics + controller + guard + reward interval using cached pre-state."""
    n = env.nworld
    dt = env.dt
    world = jp.arange(n)
    limbs = jp.arange(4)
    pre = carry.data
    pre_m = carry.pre_meas
    old = carry.metrics

    # 1. Controller / Command Integration / Reference Mapping (zero extra forward calls)
    finite = jp.all(jp.isfinite(action), axis=1)
    raw = jp.clip(jp.nan_to_num(action), -1.0, 1.0)
    op = env.task_data["operation_codes"]
    can_grip = ((op == OPERATIONS.index("release")) | (op == OPERATIONS.index("transfer"))) & (carry.moving < 2) & (
        carry.moving >= 0
    )
    command = carry.commands

    if env.controller in ("task_space", contact_task_brake.MODE, *contact_task_stance.MODES):
        command = env.integrate_commands(command, raw, carry)
        if env.controller in (contact_task_stance.TARGET_MODE, contact_task_stance.REACH_MODE):
            command = command.at[:, 7].set(
                contact_task_stance.integrate_support_target(carry.commands[:, 7], raw[:, 7], dt, xp=jp)
            )
        command = command.at[:, 8].set(jp.where(can_grip, raw[:, 8], 0.0))
        rest = carry.moving < 0
        command = command.at[:, 4:7].set(jp.where(rest[:, None], 0.0, command[:, 4:7]))
        command = command.at[:, 7].set(jp.where(rest, 1.0, command[:, 7]))
        indices = carry.start_index
        moving_pos = jp.maximum(carry.moving, 0)
        if env.controller == contact_task_stance.REACH_MODE:
            mapper = reach_requests_fast
        elif env.controller in contact_task_stance.MODES:
            mapper = contact_task_stance.stance_requests
        elif env.controller == contact_task_brake.MODE:
            mapper = contact_task_brake.brake_requests
        else:
            mapper = contact_task_requests
        options = (
            dict(root_position=pre.qpos[:, :3], root_rotation=pre.xmat[:, env.root_body], brake=raw[:, 9])
            if env.controller in (contact_task_brake.MODE, *contact_task_stance.MODES)
            else {}
        )
        result = mapper(
            env._bank_qpos[indices],
            carry.reference,
            command,
            moving_pos,
            env.cold_frames["hand_points"][indices],
            env.cold_frames["hand_normals"][indices],
            env.cold_frames["foot_points"][indices],
            env.cold_frames["foot_rotations"][indices],
            jp.where(rest[:, None], env.cold_frames["hand_points"][indices, 0], env.task_data["target_positions"]),
            jp.where(rest[:, None], env.cold_frames["hand_normals"][indices, 0], env.task_data["target_normals"]),
            env.target_rotations,
            env.ranges,
            env.motor_names,
            reference_tau_s=env.reference_tau_s,
            action_scale=env.action_scale,
            xp=jp,
            **options,
        )
        requests, mapper_valid = result.motor_requests, result.valid & finite
        m = dict(
            old,
            mapper_valid=mapper_valid,
            mapper_valid_fraction=result.valid_fraction,
            mapper_target_reference=result.target_reference,
            mapper_virtual_root_position=result.virtual_root_position,
            raw_action=raw,
        )
    else:
        requests, mapper_valid = raw[:, :25], finite
        foot = carry.moving >= 2
        command = command.at[:, 7].set(jp.where(foot, jp.clip(command[:, 7] - 0.5 * dt * raw[:, 25], 0.0, 1.0), 1.0))
        command = command.at[:, 8].set(jp.where(can_grip, raw[:, 25], 0.0))
        m = dict(old, mapper_valid=mapper_valid, mapper_valid_fraction=jp.ones(n), raw_action=raw)

    requests = requests.at[:, 0].set(jp.where(mapper_valid, requests[:, 0], jp.nan))

    # 2. Support Allocation Refresh (batched low+high via allocate_batch_fast, reusing pre + pre_m)
    contacts_alloc, high, pending = env._allocation_contacts(carry, pre, pre_m, command[:, 8])
    grip_mode = jp.where(command[:, 8] < -0.5, -1, jp.where(command[:, 8] > 0.5, 1, 0))
    changed = (
        jp.any(high != m["cached_mask"], axis=1)
        | jp.any(contacts_alloc != m["cached_holds"], axis=1)
        | (pending != m["pending_release"])
        | (grip_mode != m["cached_grip_mode"])
    )
    due = ~frozen & ~carry.operational_abort & (changed | (carry.ticks - m["allocation_last_tick"] >= 50))

    def refresh_ff(_):
        world_col = jp.arange(n)[:, None]
        holds = jp.maximum(contacts_alloc, 0)
        feet = env.effector_geoms[2:]
        count = pre_m.foot_point_count[world_col, jp.arange(2), holds[:, 2:]]
        mean = pre_m.foot_points[world_col, jp.arange(2), holds[:, 2:]]
        if env.controller in contact_task_stance.MODES:
            measured = mean
        else:
            local_p = pre_m.foot_patch[:, :, :3] * env.sizes[feet]
            cop = pre.geom_xpos[:, feet] + jp.einsum("nfij,nfj->nfi", pre.geom_xmat[:, feet], local_p)
            pressure = (
                (pre_m.foot_patch[:, :, 7] > 0.0)
                & jp.isfinite(pre_m.foot_patch[:, :, 7])
                & (pre_m.sole_normal_load > 5.0)
                & jp.isfinite(pre_m.sole_normal_load)
            )
            measured = jp.where(pressure[:, :, None], cop, mean)
        geometry_feet = (count > 0.0) & jp.isfinite(count) & jp.all(jp.isfinite(measured), axis=2)
        body_jac = point_jacobians(
            env.dof_ancestors[None], pre.cdof, pre.xipos, pre.subtree_com[:, env.body_root_ids]
        )
        gravity = jp.asarray(env.native.opt.gravity, jp.float32)
        bias = -jp.einsum("nbid,b,i->nd", body_jac, env.body_mass, gravity)
        rotations = env.foot_surface_rotations[holds[:, 2:]]
        friction = jp.minimum(1.8, env.hold_friction[holds[:, 2:]])
        caps = env.grip_capacity * env.quality[holds[:, :2]] * carry.stamina

        low_active = high & ~(jp.arange(4)[None] == carry.moving[:, None])
        # Compute geometry validity for both low and high.
        bodies = jp.concatenate((env.effector_bodies[2:], env.effector_bodies[:2]))
        base_valid = (
            env._sample_valid(pre_m)
            & jp.all(jp.isfinite(bias), axis=1)
            & jp.all(jp.isfinite(rotations), axis=(1, 2, 3))
            & jp.all(jp.isfinite(friction) & (friction > 0.0), axis=1)
        )
        geom_ok = {}
        for name, act in (("low", low_active), ("high", high)):
            geom_ok[name] = (
                base_valid
                & jp.all(geometry_feet | ~act[:, 2:], axis=1)
                & jp.all((jp.isfinite(caps) & (caps > 0.0)) | ~act[:, :2], axis=1)
            )
        # Note: rows finiteness is also checked inside allocate residual/finite and points/cdof finiteness.
        cdof_fin = jp.all(jp.isfinite(pre.cdof), axis=(1, 2)) & jp.all(jp.isfinite(pre.subtree_com), axis=(1, 2))
        site_fin = jp.all(jp.isfinite(pre.site_xpos[:, env.effectors[:2]]), axis=(1, 2))
        geom_low = geom_ok["low"] & cdof_fin & site_fin
        geom_high = geom_ok["high"] & cdof_fin & site_fin

        (ff_l, val_l, res_l, _), (ff_h, val_h, res_h, _) = solve_low_high_allocations(
            env,
            carry,
            pre,
            measured,
            body_jac,
            bias,
            rotations,
            friction,
            caps,
            low_active,
            high,
            due & (geom_low | geom_high),
        )
        upd = dict(m)
        for name, ff_v, val_v, res_v, g_ok in (
            ("low", ff_l, val_l, res_l, geom_low),
            ("high", ff_h, val_h, res_h, geom_high),
        ):
            enabled = due & g_ok
            v_ok = g_ok & val_v & jp.all(jp.isfinite(ff_v) & (jp.abs(ff_v) <= env.gear), axis=1)
            upd[name + "_feedforward_Nm"] = jp.where(
                due[:, None], jp.where(v_ok[:, None], ff_v, 0.0), m[name + "_feedforward_Nm"]
            )
            upd[name + "_valid"] = jp.where(due, v_ok, m[name + "_valid"])
            upd[name + "_residual"] = jp.where(due, jp.where(g_ok, res_v, jp.nan), m[name + "_residual"])
            upd[name + "_calls"] = m[name + "_calls"] + enabled.astype(jp.int32)
        upd.update(
            cached_mask=jp.where(due[:, None], high, m["cached_mask"]),
            cached_holds=jp.where(due[:, None], contacts_alloc, m["cached_holds"]),
            cached_grip_mode=jp.where(due, grip_mode, m["cached_grip_mode"]),
            pending_release=jp.where(due, pending, m["pending_release"]),
            allocation_last_tick=jp.where(due, carry.ticks, m["allocation_last_tick"]),
        )
        return upd

    m = jax.lax.cond(jp.any(due), refresh_ff, lambda _: m, None)

    support_fraction = command[:, 7]
    f_col = support_fraction[:, None]
    ff = (1.0 - f_col) * jp.where(f_col < 1.0, m["low_feedforward_Nm"], 0.0) + f_col * jp.where(
        f_col > 0.0, m["high_feedforward_Nm"], 0.0
    )
    m["feedforward_Nm"] = ff

    if env.controller in contact_task_stance.MODES:
        sole_torque, sole_dict = _stance_support_torque_fast(
            env, carry._replace(done=frozen), pre, pre_m, raw
        )
        m.update(sole_dict)
    else:
        sole_torque = None

    decoded = jp.concatenate((requests, command[:, 8:9]), axis=1)

    # 3. Motor PD + Feedforward + Sole Impedance + Reference Integrator
    ref, rate, infeasible = motor_reference(carry.reference, carry.rate, env._reference_action(decoded[:, :25]), env.ranges, dt)
    eq = pre.eq_active
    admitted = carry.admitted | ((carry.ticks >= 1000) & (carry.ready_ticks >= 250))
    enabled_move = admitted & (carry.moving >= 0)

    controller_valid = ((support_fraction >= 1.0) | m["low_valid"]) & ((support_fraction <= 0.0) | m["high_valid"])
    vel_scale = env.bank["controller"]["reference_velocity_scale"]
    requested_pd = env.kp * (ref - pre.qpos[:, 7:]) + env.kd * (vel_scale * rate - pre.qvel[:, 6:]) + ff
    if sole_torque is not None:
        requested_total = requested_pd + sole_torque
        controller_valid &= jp.all(jp.isfinite(sole_torque), axis=1)
    else:
        requested_total = requested_pd
    control = jp.clip(requested_total / env.gear, -1.0, 1.0)

    # 4. Hand Release & Capture Admission (using cached pre)
    releasing = enabled_move & (carry.moving < 2) & (decoded[:, 25] < -0.5)
    eq = eq & ~(releasing[:, None] & (env.eq_hands[None, :] == carry.moving[:, None]))

    candidate_eq = env.eq_lookup[jp.clip(carry.moving, 0, 1), carry.goals[world, jp.clip(carry.moving, 0, 3)]]
    target_site = env.hold_sites[limbs, carry.goals]
    source_site = pre.site_xpos[:, env.effectors]
    target_pos = pre.site_xpos[world[:, None], target_site]
    body_spatial_pre = jp.einsum("bd,ndc,nd->nbc", env.dof_ancestors, pre.cdof, pre.qvel)
    site_vel = _point_velocity_d(
        env, pre, body_spatial_pre, jp.broadcast_to(env.effector_bodies, (n, 4)), source_site, world[:, None]
    )
    gap_goals = env._gap(pre, carry.goals)
    orientation = capture_facing(pre.site_xmat[:, env.effectors], pre.site_xmat[world[:, None], target_site])
    capture_gate = (
        (jp.linalg.norm(source_site - target_pos, axis=-1) <= 0.001)
        & (jp.linalg.norm(site_vel, axis=-1) <= 0.05)
        & (orientation >= math.cos(math.pi / 6.0))
        & (gap_goals <= 0.001)
        & (gap_goals > -0.001)
        & carry.separated
    )
    moving_clip = jp.clip(carry.moving, 0, 3)
    capturing = (
        enabled_move
        & (carry.moving < 2)
        & (decoded[:, 25] > 0.5)
        & capture_gate[world, moving_clip]
        & (candidate_eq >= 0)
        & ~frozen
    )
    proposal = eq | (capturing[:, None] & (jp.arange(env.native.neq)[None, :] == candidate_eq[:, None]))

    def admit(_):
        scratch = env.forward(pre.replace(ctrl=control, eq_active=proposal))
        meas = measure_fast(env, scratch, carry.assigned, carry.goals, carry.moving)
        cap = env.grip_capacity * env.quality[jp.maximum(meas.hand_hold, 0)] * carry.stamina
        okay = jp.all(
            (meas.hand_active <= 1) & ((meas.hand_active == 0) | ((meas.hand_rows == 3) & (meas.hand_load <= cap))),
            axis=1,
        )
        return jp.where((capturing & okay)[:, None], proposal, eq)

    eq = jax.lax.cond(jp.any(capturing), admit, lambda _: eq, operand=None)

    # 5. Physics Step + Single Endpoint Forward (zero 155-array Data.where)
    physics_input = pre.replace(
        ctrl=jp.where(frozen[:, None], pre.ctrl, control),
        eq_active=jp.where(frozen[:, None], pre.eq_active, eq),
    )
    advanced = env.physics(physics_input)
    data = _mask_integration_fields(advanced, pre, frozen)
    applied = measure_fast(env, data, carry.assigned, carry.goals, carry.moving)
    capacity_app = env.grip_capacity * env.quality[jp.maximum(applied.hand_hold, 0)]
    stamina = stamina_step(
        carry.stamina, applied.hand_load, capacity_app, applied.hand_active > 0, dt, env.fatigue, env.recovery
    )
    endpoint = env.forward(data)
    end = measure_fast(env, endpoint, carry.assigned, carry.goals, carry.moving)
    effective = env.grip_capacity * env.quality[jp.maximum(end.hand_hold, 0)] * stamina

    # 6. Contact & Physical Guard Evaluations
    assigned = carry.assigned.at[:, :2].set(jp.where(end.hand_active > 0, end.hand_hold, carry.assigned[:, :2]))
    source_counts = (
        applied.contacts[world[:, None], limbs, carry.source] + end.contacts[world[:, None], limbs, carry.source]
    )
    source_gap_end = env._gap(endpoint, carry.source)
    attached_source = jp.concatenate(
        ((end.hand_active > 0) & (end.hand_hold == carry.source[:, :2]), jp.zeros((n, 2), bool)), axis=1
    )
    separated_now = (source_counts == 0) & (source_gap_end > 0.0002) & ~attached_source
    separation_ticks = support_clock(carry.separation_ticks, separated_now, jp.ones((n, 4), bool))
    sep = carry.separated | ((limbs[None, :] == carry.moving[:, None]) & enabled_move[:, None] & separated_now)
    forbidden = carry.forbidden | (sep[:, :, None] & jax.nn.one_hot(carry.source, len(env.holds), dtype=bool))

    feet_g = end.foot_force[world[:, None], jp.arange(2), carry.goals[:, 2:]] > 5.0
    feet_g &= applied.foot_force[world[:, None], jp.arange(2), carry.goals[:, 2:]] > 5.0
    feet_g &= (end.foot_slip[world[:, None], jp.arange(2), carry.goals[:, 2:]] <= 0.01) & (
        applied.foot_slip[world[:, None], jp.arange(2), carry.goals[:, 2:]] <= 0.01
    )
    support_ticks = jp.concatenate(
        (jp.zeros((n, 2), jp.int32), support_clock(carry.support_ticks[:, 2:], feet_g, sep[:, 2:])), axis=1
    )
    acquired_foot = (support_ticks[:, 2:] >= 51) & sep[:, 2:]
    assigned = assigned.at[:, 2:].set(jp.where(acquired_foot, carry.goals[:, 2:], assigned[:, 2:]))

    feet_stance = (end.foot_force[world[:, None], jp.arange(2), assigned[:, 2:]] > 5.0) & (
        applied.foot_force[world[:, None], jp.arange(2), assigned[:, 2:]] > 5.0
    )
    qvel = endpoint.qvel
    handgap = env._gap(endpoint, assigned)[:, :2]
    hands_valid = (
        (end.hand_active == 1)
        & (end.hand_rows == 3)
        & (end.hand_load <= effective)
        & (applied.hand_load <= effective)
        & (handgap <= 0.01)
        & (handgap > -0.001)
    )
    ticks = carry.ticks + 1

    # GpuContactTaskEnv support, stability, release, landing, feasibility & root region
    required = env.task_data["required_mask"]
    gaps_src = (env._gap(pre, carry.source), source_gap_end)
    av = env._support_parts(applied, carry.source, stamina, gaps_src[0])
    ev = env._support_parts(end, carry.source, stamina, gaps_src[1])
    a_valid = jp.all(av | ~required, axis=1) & env._sample_valid(applied)
    e_valid = jp.all(ev | ~required, axis=1) & env._sample_valid(end)
    valid_sup = a_valid & e_valid
    stable = env._stable(data) & env._stable(endpoint)
    ready = valid_sup & stable
    ready_ticks = jp.where(ready, jp.where(carry.ready_previous, carry.ready_ticks + 1, 0), 0)

    # Failure checks (GpuClimbingEnv codes 1..12 then GpuContactTaskEnv 13..14)
    recontact = _recontact_fast(env, carry, endpoint, applied, end, source_gap_end)
    speed = (
        (jp.linalg.norm(qvel[:, :3], axis=1) > 0.1)
        | (jp.linalg.norm(qvel[:, 3:6], axis=1) > 0.5)
        | (jp.max(jp.abs(qvel[:, 6:]), axis=1) > 1.0)
    )
    rom = jp.any(
        (endpoint.qpos[:, 7:] < env.ranges[:, 0] - ROM_EPS) | (endpoint.qpos[:, 7:] > env.ranges[:, 1] + ROM_EPS),
        axis=1,
    )
    grip_bad = jp.any((end.hand_active > 1) | ((end.hand_active > 0) & ~hands_valid), axis=1)
    grip_bad |= jp.any((end.hand_active == 0) & (jp.arange(2)[None, :] != carry.moving[:, None]), axis=1)
    release_ticks = jp.where((end.hand_active == 0) & ~sep[:, :2], carry.release_ticks + 1, 0)
    grip_bad |= jp.any(release_ticks > 250, axis=1)
    slip = jp.any(end.foot_slip > 0.01, axis=(1, 2)) | jp.any(applied.foot_slip > 0.01, axis=(1, 2))
    finite_state = finite & jp.all(jp.isfinite(endpoint.qpos), axis=1) & jp.all(jp.isfinite(qvel), axis=1)
    actuation_bad = jp.any(jp.abs(data.qfrc_actuator[:, 6:]) > env.gear + FORCE_EPS, axis=1)
    actuation_bad |= (
        jp.any(data.qfrc_actuator[:, :6] != 0.0, axis=1)
        | jp.any(data.qfrc_applied != 0.0, axis=1)
        | jp.any(data.xfrc_applied != 0.0, axis=(1, 2))
    )
    actuation_bad |= jp.abs(jp.linalg.norm(endpoint.qpos[:, 3:7], axis=1) - 1.0) > ROM_EPS

    local_normal = endpoint.geom_xmat[:, :, 1, :]
    gshape = env.geom_types[None, :]
    gsizes = env.sizes[None, :, :]
    radius = jp.where(
        gshape == 6,
        jp.sum(jp.abs(local_normal) * gsizes, axis=-1),
        jp.where(
            gshape == 4,
            jp.linalg.norm(local_normal * gsizes, axis=-1),
            jp.where(
                gshape == 3,
                gsizes[..., 0] + gsizes[..., 1] * jp.abs(local_normal[..., 2]),
                jp.where(
                    gshape == 5,
                    gsizes[..., 0] * jp.linalg.norm(local_normal[..., :2], axis=-1)
                    + gsizes[..., 1] * jp.abs(local_normal[..., 2]),
                    gsizes[..., 0],
                ),
            ),
        ),
    )
    wall = jp.any(env.visible_actor[None, :] & (-endpoint.geom_xpos[:, :, 1] - radius < -ROM_EPS), axis=1)
    lost_foot = (carry.ticks >= 1000) & jp.any(
        ~feet_stance & (jp.arange(2)[None, :] + 2 != carry.moving[:, None]), axis=1
    )

    failures = (
        ~finite_state,
        infeasible | rom,
        speed,
        grip_bad,
        end.bad_contact | applied.bad_contact,
        slip,
        recontact,
        jp.zeros(n, bool),
        ticks >= 30000,
        wall | lost_foot,
        actuation_bad,
        ~controller_valid,
    )
    failure = jp.zeros(n, jp.int32)
    for code, bad in reversed(tuple(enumerate(failures, 1))):
        failure = jp.where(bad, code, failure)
    operational = end.overflow | applied.overflow
    failure = jp.where(operational, 0, failure)

    # Clear / load / landing / feasibility / task qualification
    selected_mask = limbs[None] == carry.moving[:, None]
    index = jp.maximum(carry.moving, 0)
    clear_parts = []
    loads = []
    for sample_s, gap_s in zip((applied, end), gaps_src):
        normal_f = jp.sum(sample_s.foot_force, axis=2)
        resultant = jp.linalg.norm(sample_s.external_world, axis=2)
        hands_clear = (
            (sample_s.hand_active == 0)
            & (sample_s.hand_rows == 0)
            & jp.isfinite(sample_s.hand_load)
            & (sample_s.hand_load >= 0.0)
            & (sample_s.hand_load <= 1.0)
        )
        feet_clear = (
            jp.isfinite(normal_f)
            & (normal_f >= 0.0)
            & (normal_f <= 1.0)
            & jp.isfinite(sample_s.sole_normal_load)
            & (sample_s.sole_normal_load >= 0.0)
            & (sample_s.sole_normal_load <= 1.0)
        )
        clear_parts.append(
            (sample_s.assembled_contacts == 0)
            & (gap_s > 0.0002)
            & jp.isfinite(gap_s)
            & jp.isfinite(resultant)
            & (resultant <= 1.0)
            & jp.concatenate((hands_clear, feet_clear), axis=1)
        )
        loads.append(jp.concatenate((sample_s.hand_load, normal_f), axis=1))
    released = jp.all((clear_parts[0] & clear_parts[1]) | ~selected_mask, axis=1) & (carry.moving >= 0)
    separated = old["source_separated"] | released
    baseline_f = jp.where((old["intervals"] == 0)[:, None], loads[0], old["force_baseline_N"])
    force_valid = jp.isfinite(baseline_f) & (baseline_f > 0.0)
    force_valid &= jp.isfinite(loads[0]) & jp.isfinite(loads[1]) & (loads[0] >= 0.0) & (loads[1] >= 0.0)
    ratios = jp.where(force_valid, jp.maximum(loads[0], loads[1]) / jp.maximum(baseline_f, 1e-12), jp.nan)
    baseline_available = force_valid[world, index] & (carry.moving >= 0)

    source_ready = jp.all(av & ev, axis=1) & ready
    source_ticks = jp.where(source_ready, old["source_ticks"] + 1, 0)
    separation_samples = jp.where(released & ready, old["separation_samples"] + 1, 0)

    goal_positions = endpoint.site_xpos[world[:, None], env.hold_sites[limbs, carry.goals]]
    distance = jp.linalg.norm(endpoint.site_xpos[:, env.effectors] - goal_positions, axis=2)[world, index]
    a_goal_positions = pre.site_xpos[world[:, None], env.hold_sites[limbs, carry.goals]]
    a_distance = jp.linalg.norm(pre.site_xpos[:, env.effectors] - a_goal_positions, axis=2)[world, index]
    a_target = env._support_parts(applied, carry.goals, stamina, env._gap(pre, carry.goals))
    e_target = env._support_parts(end, carry.goals, stamina, env._gap(endpoint, carry.goals))
    landed = (
        (a_target & e_target)[world, index]
        & separated
        & (carry.moving >= 0)
        & (jp.maximum(a_distance, distance) <= env.task_data["target_tolerances"])
    )
    landing_samples = jp.where(landed & valid_sup, old["landing_samples"] + 1, 0)
    landing_time = jp.maximum(landing_samples - 1, 0) * dt

    bound_distance = jp.linalg.norm(
        env.task_data["target_positions"] - env._bank_qpos[carry.start_index, :3], axis=1
    )
    necessary = (carry.moving >= 0) & jp.isfinite(bound_distance) & (bound_distance <= 1.1)

    # Reuse previous substep's endpoint feasibility as applied feasibility!
    a_feasible = old["endpoint_target_reference_feasible"]
    e_feasible = env._target_endpoint_feasible(endpoint, ref, carry.start_index, carry.moving)
    feasible = a_feasible & e_feasible

    _, a_inside = env._root_region(pre)
    root_delta, e_inside = env._root_region(endpoint)
    outside, excess = env._geometry_distances(endpoint, carry.moving)

    relief = baseline_available & (ratios[world, index] <= 0.5)
    release_ratio_met = (
        baseline_available
        & jp.isfinite(ratios[world, index])
        & (ratios[world, index] <= env.task_data["desired_force_ratios"])
    )
    goal = jp.where(
        (op == 0) | (op == 5),
        source_ready,
        jp.where(
            op == 1,
            source_ready & feasible,
            jp.where(
                op == 2,
                source_ready & relief & feasible,
                jp.where(op == 3, released & ready & feasible & release_ratio_met, landed & ready),
            ),
        ),
    )
    goal &= a_inside & e_inside
    task_ticks = jp.where(goal, old["task_ticks"] + 1, 0)
    window = jp.maximum(task_ticks - 1, 0) * dt
    task_window = window >= env.task_data["stable_windows"]
    load_qualified = (carry.moving < 2) | (landing_time >= 2.0)
    acquired = (carry.moving < 2) | (landing_time >= 0.1)
    qualified = task_window & (ready_ticks * dt >= 0.5)
    qualified &= (op != 4) | (landed & separated & acquired & load_qualified)

    torque = data.qfrc_actuator[:, 6:]
    failure = jp.where(failure == 9, 0, failure)
    failure = jp.where((failure == 0) & (~valid_sup | ~jp.all(jp.isfinite(torque), axis=1)), 13, failure)
    horizon_reached = ticks >= env.horizon_ticks
    failure = jp.where((failure == 0) & horizon_reached & ~qualified, 14, failure)
    success = qualified & (horizon_reached | env.task_data["event_completion"] | (op == 4)) & (failure == 0) & ~operational
    qualified &= (failure == 0) & ~operational
    phase = jp.where(qualified, 4, jp.where(landed, 3, jp.where(released, 2, jp.where(relief & valid_sup, 1, 0))))

    delta_q = endpoint.qpos[:, 7:] - pre.qpos[:, 7:]
    work_inc = jp.sum(jp.abs(torque * delta_q), axis=1)
    accel = (qvel[:, 6:] - pre.qvel[:, 6:]) / dt
    filtered = carry.filtered_acceleration + jp.asarray(1.0 - math.exp(-dt / 0.05), jp.float32) * (
        accel - carry.filtered_acceleration
    )
    acceleration = (endpoint.qvel[:, 6:] - pre.qvel[:, 6:]) / dt

    # Compute ContactTask reward
    prior_distance = jp.linalg.norm(pre.site_xpos[:, env.effectors] - goal_positions, axis=2)[world, index]
    progress = jp.where((carry.moving >= 0) & valid_sup, prior_distance - distance, 0.0)
    force_reward = jp.where(baseline_available & valid_sup, jp.clip(1.0 - ratios[world, index], 0.0, 1.0), 0.0)
    reward = jp.where(
        env.task_data["event_completion"],
        20.0 * success - 0.5 * dt,
        dt * (ready.astype(jp.float32) + 4.0 * goal + 2.0 * qualified),
    )
    reward += jp.where((op == 2) | (op == 3), 2.0 * dt * force_reward, 0.0)
    reward += jp.where((op == 1) | (op == 4), 4.0 * progress, 0.0)
    root_progress = jp.where(
        env.task_data["root_region_required"], 10.0 * (old["root_region_outside_distance_m"] - outside), 0.0
    )
    reach_progress = 30.0 * (old["reach_excess_m"] - excess)
    reward += root_progress + reach_progress
    credited = (failure == 0) & ~operational
    reward = jp.where(failure > 0, -100.0, reward)
    reward = jp.where(
        operational & (failure == 0), 0.0, jp.nan_to_num(reward, nan=-100.0, posinf=-100.0, neginf=-100.0)
    )
    raw_ep_ret = old.get("raw_episode_return", jp.zeros(n)) + reward
    if env.reward_scale != 1.0:
        reward = reward * env.reward_scale

    # ReachRewardEnv shaping (when configured with non-default Reach weights/bonus)
    added_reach = jp.zeros(n)
    added_raw = jp.zeros(n)
    local_acquired_ever = old.get("local_acquired_ever")
    if reach_reward_cfg is not None:
        gain = float(reach_reward_cfg.get("gain", 4.0))
        near_gain = float(reach_reward_cfg.get("near_gain", 0.0))
        distance_cost = float(reach_reward_cfg.get("distance_cost", 0.0))
        near_scale = float(reach_reward_cfg.get("near_scale", 0.01))
        acquisition_bonus = float(reach_reward_cfg.get("acquisition_bonus", 0.0))
        if gain != 4.0 or near_gain or distance_cost or acquisition_bonus:
            eff_pos_pre = pre.site_xpos[world, env.effectors[moving_clip]]
            eff_pos_end = endpoint.site_xpos[world, env.effectors[moving_clip]]
            t_pos = env.task_data["target_positions"]
            before_d = jp.linalg.norm(eff_pos_pre - t_pos, axis=1)
            after_d = jp.linalg.norm(eff_pos_end - t_pos, axis=1)
            shaping = (gain - 4.0) * (before_d - after_d)
            shaping += near_gain * (jp.exp(-after_d / near_scale) - jp.exp(-before_d / near_scale))
            shaping -= distance_cost * after_d * dt
            valid_shaping = (op == 4) & (failure == 0) & ~operational & a_valid & e_valid
            raw_s = jp.where(valid_shaping, shaping, 0.0)
            added_raw = raw_s
            added_reach = raw_s * env.reward_scale
            if acquisition_bonus:
                acq_now = landing_samples > 0
                first_acq = acq_now & ~old["local_acquired_ever"] & valid_shaping
                bonus = acquisition_bonus * first_acq.astype(jp.float32)
                added_raw = added_raw + bonus
                added_reach = added_reach + bonus * env.reward_scale
                local_acquired_ever = old["local_acquired_ever"] | acq_now
            reward = reward + added_reach
            raw_ep_ret = raw_ep_ret + added_raw

    ids = jp.concatenate((end.hand_hold, jp.argmax(end.foot_force, axis=2)), axis=1)
    active_ids = env._support_parts(end, ids, stamina, env._gap(endpoint, ids))

    m.update(
        intervals=old["intervals"] + 1,
        duration_s=old["duration_s"] + dt,
        valid_support_s=old["valid_support_s"] + dt * valid_sup,
        stable_s=old["stable_s"] + dt * stable,
        ready_s=old["ready_s"] + dt * ready,
        source_ticks=source_ticks,
        task_ticks=task_ticks,
        separation_samples=separation_samples,
        landing_samples=landing_samples,
        landing_window_s=landing_time,
        target_acquired=landed & valid_sup & acquired,
        source_window_s=jp.maximum(source_ticks - 1, 0) * dt,
        task_window_s=window,
        separation_window_s=jp.maximum(separation_samples - 1, 0) * dt,
        source_separated=separated,
        task_qualified=qualified,
        phase=phase,
        force_baseline_N=baseline_f,
        force_ratios=ratios,
        force_baseline_available=baseline_available,
        target_distance_m=jp.where(carry.moving >= 0, distance, 0.0),
        applied_target_distance_m=jp.where(carry.moving >= 0, a_distance, 0.0),
        target_necessary_bound_m=bound_distance,
        target_necessary_feasible=necessary,
        target_reference_feasible=feasible,
        applied_target_reference_feasible=a_feasible,
        endpoint_target_reference_feasible=e_feasible,
        root_goal_delta_m=root_delta,
        root_region_outside_distance_m=outside,
        reach_excess_m=excess,
        applied_root_region_inside=a_inside,
        endpoint_root_region_inside=e_inside,
        current_hold_ids=jp.where(active_ids, ids, -1),
        active_contacts=active_ids,
        contact_forces=end.external_world,
        applied_support_valid=a_valid,
        endpoint_support_valid=e_valid,
        previous_acceleration=acceleration,
        reward_root_region_progress=jp.where(credited, root_progress, 0.0),
        reward_reach_progress=jp.where(credited, reach_progress, 0.0),
        episode_return=old["episode_return"] + reward,
    )
    if "raw_episode_return" in old:
        m["raw_episode_return"] = raw_ep_ret
    if local_acquired_ever is not None:
        m["local_acquired_ever"] = local_acquired_ever
    if env.controller in (contact_task_brake.MODE, *contact_task_stance.MODES):
        m["positive_brake_ready"] = old["positive_brake_ready"] | (
            feasible & ready & (jp.maximum(source_ticks - 1, 0) * dt >= 0.5)
        )
    for epoch, sample_s, gap_s in zip(("applied", "endpoint"), (applied, end), gaps_src):
        m[epoch + "_assembled_contacts"] = sample_s.assembled_contacts
        m[epoch + "_sole_normal_load_N"] = sample_s.sole_normal_load
        m[epoch + "_forces_N"] = sample_s.external_world
        m[epoch + "_source_gap_m"] = gap_s

    probe = env.bank.get("edge_probe")
    if probe is not None:
        foot_idx = 0 if probe["limb"] == "LEFT_FOOT" else 1
        side = probe["side"]
        band = 5 if side == "medial" else 6
        sign_e = (1.0 if foot_idx == 0 else -1.0) * (1.0 if side == "medial" else -1.0)
        load_e = jp.minimum(applied.sole_normal_load[:, foot_idx], end.sole_normal_load[:, foot_idx])
        frac_e = jp.minimum(applied.foot_patch[:, foot_idx, band], end.foot_patch[:, foot_idx, band])
        cent_e = jp.minimum(sign_e * applied.foot_patch[:, foot_idx, 0], sign_e * end.foot_patch[:, foot_idx, 0])
        avail_e = (applied.foot_patch[:, foot_idx, 7] > 0.0) & (end.foot_patch[:, foot_idx, 7] > 0.0)
        finite_e = (
            jp.all(jp.isfinite(applied.foot_patch[:, foot_idx]), axis=1)
            & jp.all(jp.isfinite(end.foot_patch[:, foot_idx]), axis=1)
            & jp.isfinite(load_e)
        )
        all_four = jp.all(av & ev, axis=1) & valid_sup & stable
        edge_ok = all_four & avail_e & finite_e & (load_e >= 0.15 * env.mass * 9.81) & (frac_e >= 0.70) & (cent_e >= 0.5)
        edge_samples = jp.where(edge_ok, old["edge_samples"] + 1, 0)
        edge_window = jp.maximum(edge_samples - 1, 0) * dt
        m.update(
            edge_samples=edge_samples,
            edge_sample_valid=edge_ok,
            edge_window_s=edge_window,
            edge_window_max_s=jp.maximum(old["edge_window_max_s"], edge_window),
            edge_qualified=(edge_window >= 0.5) & ((failure == 0) | (failure == 14)) & ~operational,
        )
        for ename, evalue in (
            ("edge_min_sole_load_N", load_e),
            ("edge_fraction_min", frac_e),
            ("edge_centroid_min", cent_e),
        ):
            m[ename] = jp.where(edge_ok, jp.where(old["edge_samples"] > 0, jp.minimum(old[ename], evalue), evalue), 0.0)

    if retain_diagnostics:
        jerk = jp.where((old["intervals"] > 0)[:, None], (acceleration - old["previous_acceleration"]) / dt, 0.0)
        p_oh = jax.nn.one_hot(phase, 5)
        groups = jp.stack((env.upper_mask, env.leg_mask, env.waist_mask, jp.ones(25, bool)))
        squared = jp.einsum("nm,gm->ng", jp.square(torque), groups)
        peaks = jp.max(jp.where(groups[None], jp.abs(torque[:, None]), 0.0), axis=2)
        saturation = jp.abs(requested_total) >= env.gear
        m.update(
            phase_duration_s=old["phase_duration_s"] + dt * p_oh,
            phase_group_torque_squared_Nm2_s=old["phase_group_torque_squared_Nm2_s"] + dt * p_oh[:, :, None] * squared[:, None],
            phase_peak_torque_Nm=jp.maximum(old["phase_peak_torque_Nm"], p_oh[:, :, None] * peaks[:, None]),
            phase_work_J=old["phase_work_J"] + p_oh * work_inc[:, None],
            phase_jerk_squared_rad2_s5=old["phase_jerk_squared_rad2_s5"] + dt * p_oh * jp.sum(jp.square(jerk), axis=1)[:, None],
            phase_saturation_s=old["phase_saturation_s"] + dt * p_oh[:, :, None] * saturation[:, None],
            phase_force_impulse_Ns=old["phase_force_impulse_Ns"] + dt * p_oh[:, :, None, None] * end.external_world[:, None],
            phase_applied_force_impulse_Ns=old["phase_applied_force_impulse_Ns"]
            + dt * p_oh[:, :, None, None] * applied.external_world[:, None],
            phase_slip_integral_m=old["phase_slip_integral_m"]
            + dt * p_oh[:, :, None] * jp.maximum(jp.max(applied.foot_slip, axis=2), jp.max(end.foot_slip, axis=2))[:, None],
            phase_edge_fraction_integral_s=old["phase_edge_fraction_integral_s"]
            + dt * p_oh[:, :, None, None] * end.foot_patch[:, None, :, 3:7] * end.foot_patch[:, None, :, 7:8],
            phase_edge_available_s=old["phase_edge_available_s"] + dt * p_oh[:, :, None] * end.foot_patch[:, None, :, 7],
            phase_applied_edge_fraction_integral_s=old["phase_applied_edge_fraction_integral_s"]
            + dt * p_oh[:, :, None, None] * applied.foot_patch[:, None, :, 3:7] * applied.foot_patch[:, None, :, 7:8],
            phase_applied_edge_available_s=old["phase_applied_edge_available_s"]
            + dt * p_oh[:, :, None] * applied.foot_patch[:, None, :, 7],
            motor_torque_squared_Nm2_s=old["motor_torque_squared_Nm2_s"] + dt * jp.square(torque),
            motor_saturation_s=old["motor_saturation_s"] + dt * saturation,
        )
        if env.controller in contact_task_stance.MODES:
            m.update(env._stance_metrics(endpoint, ref, rate))
        m.update(env._camera_metrics(endpoint))

    # 7. Invalid Held Release & Pre-State Caching for Next Substep
    invalid_held = (end.hand_active > 0) & ~hands_valid
    released_eq = release_invalid_grips(data.eq_active, env.eq_hands, invalid_held)
    assigned_changed = jp.any(assigned != carry.assigned)
    sep_out = carry.separated | (selected_mask & separated[:, None])
    forbidden_out = carry.forbidden | (sep_out[:, :, None] & jax.nn.one_hot(carry.source, len(env.holds), dtype=bool))
    done_out = (failure > 0) | success | operational

    def after_grip_release(_):
        d_rel = endpoint.replace(eq_active=released_eq)
        fresh = env.forward(d_rel)
        return fresh, measure_fast(env, fresh, assigned, carry.goals, carry.moving)

    def after_assigned_change(_):
        return endpoint, measure_fast(env, endpoint, assigned, carry.goals, carry.moving)

    data_next, meas_next = jax.lax.cond(
        jp.any(invalid_held),
        after_grip_release,
        lambda _: jax.lax.cond(assigned_changed, after_assigned_change, lambda __: (endpoint, end), None),
        None,
    )
    # Restore frozen worlds' data integration fields if a world was already frozen before this substep.
    data_next = _mask_integration_fields(data_next, pre, frozen)
    meas_next = jax.tree.map(lambda a, b: jp.where(_broadcast_mask(frozen, a), a, b), pre_m, meas_next)

    candidate = FastCarry(
        data=data_next,
        pre_meas=meas_next,
        done=done_out,
        success=success,
        failure=failure,
        reference=ref,
        rate=rate,
        stamina=stamina,
        assigned=assigned,
        source=carry.source,
        goals=carry.goals,
        moving=carry.moving,
        separated=sep_out,
        support_ticks=support_ticks,
        ready_ticks=ready_ticks,
        ready_previous=ready,
        ticks=ticks,
        move=carry.move,
        previous_action=decoded,
        filtered_acceleration=filtered,
        work=carry.work + work_inc,
        fatigue_updates=carry.fatigue_updates + 1,
        release_ticks=release_ticks,
        admitted=admitted,
        forbidden=forbidden_out,
        skill_complete=success & (op == 4),
        operational_abort=operational,
        support_fraction=support_fraction,
        support_request=command[:, 7],
        separation_ticks=separation_ticks,
        start_index=carry.start_index,
        episode=carry.episode,
        key=carry.key,
        commands=command,
        metrics=m,
    )

    # Select over non-data fields for worlds already frozen at start of this substep.
    selected_fields = {}
    for fname in FastCarry._fields:
        if fname in ("data", "pre_meas"):
            continue
        selected_fields[fname] = jax.tree.map(
            lambda old_v, new_v: jp.where(_broadcast_mask(frozen, old_v), old_v, new_v),
            getattr(carry, fname),
            getattr(candidate, fname),
        )
    out_carry = candidate._replace(**selected_fields)
    step_reward = jp.where(frozen, 0.0, reward)
    return out_carry, step_reward


# ---------------------------------------------------------------------------
# 6. Public Carrier, Evaluation Step, and Fused PPO Epoch Updater
# ---------------------------------------------------------------------------


def _check_fast_compatible(env) -> dict | None:
    from .gpu_contact_task_env import GpuContactTaskEnv

    if getattr(env, "_preparing", False):
        raise ValueError("Cannot attach fast rollout during source preparation")
    cfg = getattr(env, "_fast_reach_reward_config", None)
    if cfg is None and type(env)._native_transition is not GpuContactTaskEnv._native_transition:
        raise ValueError(
            "Custom GpuContactTaskEnv subclass lacks _fast_reach_reward_config; use reference backend"
        )
    return cfg


class OptimizedTrainingCarrier:
    """Flattened 100-substep (0.2s) training carrier preserving exact ContactTaskState ABI."""

    action_size = 26

    def __init__(self, env, *, policy_period: int = POLICY_PERIOD, reach_reward_cfg: dict | None = None):
        self.env = env
        self.decision_dt = env.dt * env.decimation * policy_period
        self.total_substeps = env.decimation * policy_period
        self._reach_reward_cfg = reach_reward_cfg if reach_reward_cfg is not None else _check_fast_compatible(env)

        @jax.jit
        def step(state: ContactTaskState, action: jax.Array) -> ContactTaskState:
            act = action[:, : env.action_size]
            pre0 = env.forward(state.data)
            meas0 = measure_fast(env, pre0, state.assigned, state.goals, state.moving)
            carry0 = _extract_fast_carry(env, state, pre0, meas0, retain_diagnostics=False)
            start_move = state.move

            def body(loop_state, _):
                cur, tot_rew, tot_dur = loop_state
                frozen = cur.done | (cur.move != start_move)

                def active_step(_):
                    nxt, r_inc = _fast_substep(
                        env,
                        cur,
                        act,
                        frozen,
                        retain_diagnostics=False,
                        reach_reward_cfg=self._reach_reward_cfg,
                    )
                    return nxt, tot_rew + r_inc, tot_dur + jp.where(frozen, 0.0, env.dt)

                return jax.lax.cond(jp.any(~frozen), active_step, lambda _: loop_state, None), None

            (final_carry, total_reward, total_duration), _ = jax.lax.scan(
                body,
                (carry0, jp.zeros(env.nworld), jp.zeros(env.nworld)),
                None,
                length=self.total_substeps,
            )
            return _restore_contact_state(env, state, final_carry, total_reward, total_duration, compute_obs=True)

        self.step = step

    def __getattr__(self, name):
        return getattr(self.env, name)


def optimize_carrier(carrier, env, *, compact_pools: bool | None = None):
    """Wrap an existing _TrainingCarrier with the flattened optimized GPU rollout engine."""
    reach_cfg = _check_fast_compatible(env)
    if compact_pools is None:
        compact_pools = env.nworld >= 32
    if compact_pools:
        resize_warp_pools(env)
    opt = OptimizedTrainingCarrier(env, policy_period=POLICY_PERIOD, reach_reward_cfg=reach_cfg)
    if hasattr(carrier, "reset_done"):
        # Preserve any reverse-curriculum reset_done hook attached to the original carrier.
        if "reset_done" in getattr(carrier, "__dict__", {}):
            opt.reset_done = carrier.reset_done
    return opt


def build_fast_advance(env, *, reach_reward_cfg: dict | None = None):
    """Build a fast 10-substep (0.02s) evaluation step retaining full diagnostic & camera metrics."""
    cfg = reach_reward_cfg if reach_reward_cfg is not None else _check_fast_compatible(env)

    @jax.jit
    def advance(state: ContactTaskState, action: jax.Array) -> ContactTaskState:
        act = action[:, : env.action_size]
        start_move = state.move

        def run_active(_):
            pre0 = env.forward(state.data)
            meas0 = measure_fast(env, pre0, state.assigned, state.goals, state.moving)
            carry0 = _extract_fast_carry(env, state, pre0, meas0, retain_diagnostics=True)

            def body(loop_state, _):
                cur, tot_rew, tot_dur = loop_state
                frozen = cur.done | (cur.move != start_move)

                def active_step(_):
                    nxt, r_inc = _fast_substep(
                        env,
                        cur,
                        act,
                        frozen,
                        retain_diagnostics=True,
                        reach_reward_cfg=cfg,
                    )
                    return nxt, tot_rew + r_inc, tot_dur + jp.where(frozen, 0.0, env.dt)

                return jax.lax.cond(jp.any(~frozen), active_step, lambda _: loop_state, None), None

            (final_carry, total_reward, total_duration), _ = jax.lax.scan(
                body,
                (carry0, jp.zeros(env.nworld), jp.zeros(env.nworld)),
                None,
                length=env.decimation,
            )
            return _restore_contact_state(env, state, final_carry, total_reward, total_duration, compute_obs=True)

        return jax.lax.cond(jp.any(~state.done), run_active, lambda _: state, None)

    return advance


def make_ppo_epoch_updater(algo, cfg, samples: int):
    """Compile all epochs x minibatches of KL-gated PPO Adam updates into one GPU dispatch."""
    from .gpu_learning import summarize_proposals

    if samples % cfg.minibatches != 0:
        raise ValueError("Rollout samples must divide evenly into minibatches")
    mb_size = samples // cfg.minibatches

    @jax.jit
    def update_epochs(learner, batch, key=None):
        del key  # Use learner.key identically to local_gpu_worker.py's epoch loop.
        accepted_count = jp.asarray(0, jp.int32)
        rejected_count = jp.asarray(0, jp.int32)
        proposals = []
        for _ in range(cfg.epochs):
            k_next, draw = jax.random.split(learner.key)
            learner = learner._replace(key=k_next)
            perm = jax.random.permutation(draw, samples)
            for index in range(cfg.minibatches):
                ids = perm[index * mb_size : (index + 1) * mb_size]
                mini = jax.tree.map(lambda v: v[ids], batch)
                learner, metrics = algo.ppo_minibatch(learner, mini, batch, cfg)
                acc = metrics["accepted"].astype(jp.int32)
                accepted_count = accepted_count + acc
                rejected_count = rejected_count + (1 - acc)
                proposals.append(metrics)
        proposal_stats = summarize_proposals(proposals)
        summary = dict(
            metrics,
            **proposal_stats,
            attempts=jp.asarray(cfg.epochs * cfg.minibatches, jp.int32),
            accepted_count=accepted_count,
            rejected_count=rejected_count,
            all_finite=proposal_stats["proposal_nonfinite_rejected_count"] == 0,
        )
        return learner, summary

    return update_epochs
