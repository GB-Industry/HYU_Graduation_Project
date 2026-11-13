"""Pure goal-conditioned baseline25motor geometry, never contact/dynamics evidence.

Only NumPy is imported; pass jax.numpy as xp for JIT/vmap. No engine, optimizer,
state writes, reference integration, root forces or joint trajectories are used.
"""
import math
from numbers import Real
from typing import NamedTuple

import numpy as np

from .weight_shift_posture import (
    GOAL_FRACTIONS, MOTOR_NAMES, ORIENTATION_TOLERANCE, POSITION_TOLERANCE_M,
    _arms, _frames, _legs, _mv, _root_rotation, _rot, _shoulders,
)


class ContactTaskReference(NamedTuple):
    motor_requests: object
    target_reference: object
    virtual_root_position: object
    virtual_root_rotation: object
    valid: object
    valid_fraction: object
    selected_target_position: object


def _rotation_quaternion(rotation, xp):
    """Largest-component matrix conversion, stable at identity and half turns."""
    r = rotation
    diagonal = xp.stack((1+r[..., 0, 0]+r[..., 1, 1]+r[..., 2, 2],
                        1+r[..., 0, 0]-r[..., 1, 1]-r[..., 2, 2],
                        1-r[..., 0, 0]+r[..., 1, 1]-r[..., 2, 2],
                        1-r[..., 0, 0]-r[..., 1, 1]+r[..., 2, 2]), axis=-1)
    wx, wy, wz = r[..., 2, 1]-r[..., 1, 2], r[..., 0, 2]-r[..., 2, 0], r[..., 1, 0]-r[..., 0, 1]
    xy, xz, yz = r[..., 0, 1]+r[..., 1, 0], r[..., 0, 2]+r[..., 2, 0], r[..., 1, 2]+r[..., 2, 1]
    rows = xp.stack((xp.stack((diagonal[..., 0], wx, wy, wz), axis=-1),
                     xp.stack((wx, diagonal[..., 1], xy, xz), axis=-1),
                     xp.stack((wy, xy, diagonal[..., 2], yz), axis=-1),
                     xp.stack((wz, xz, yz, diagonal[..., 3]), axis=-1)), axis=-2)
    best = xp.argmax(diagonal, axis=-1)
    quaternion = xp.take_along_axis(rows, best[..., None, None], axis=-2)[..., 0, :]
    return quaternion / xp.maximum(xp.linalg.norm(quaternion, axis=-1, keepdims=True), 1e-12)


def contact_task_requests(initial_qpos, reference, command, moving,
                          source_hand_points, source_hand_normals,
                          source_foot_points, source_foot_rotations,
                          target_position, target_normal, target_rotation,
                          ranges, motor_names, *, reference_tau_s=1.5,
                          action_scale=.25, xp=np):
    """Map absolute cold-source contact goals to bounded motor-rate requests.

    Broadcast shapes: initial_qpos [...,32] = xyz/wxyz/25 hinges, reference
    [...,25], command [...,9], moving [...] = LH/RH/LF/RF indices 0/1/2/3,
    source hand END points/outward site +Z normals and foot END points [...,2,3],
    source shoe rotations [...,2,3,3], target END position/unit outward normal
    [...,3], target full shoe rotation [...,3,3], compiled ranges [25,2] radians.
    Source pairs are left/right and must match exact initial_qpos FK. Hinges,
    reference and ranges share motor_names order; all actual 25 baseline names
    are required (explicit permutations are mapped). Names, xp, tau and scale
    are static under JIT. Inputs are never mutated.

    Command = (dx,dy,dz,yaw,progress,normal_offset,tangent_offset,support,grip).
    Translation bounds are +/-(.10,.05,.08) metres, yaw +/- .2 radians,
    progress/support [0,1], outward normal offset [0,.03] metres, tangent offset
    [-.04,.04] metres, grip [-1,1]. Support/grip are validated but DO NOT affect
    IK; callers retain the original values. Fractions 1,1/2,...,1/16 scale ALL
    seven geometric fields BEFORE IK, never joints. There is no root correction.
    Virtual xyz = cold xyz + fraction*(dx,dy,dz); rotation convention is explicitly
    cold_rotation @ Rz(fraction*yaw), a postmultiplied yaw, not Rz @ cold_rotation.
    Cold waist angles are retained with no counteryaw or prescribed technique.

    With p=fraction*progress, selected END = source + p*(target-source)
    + fraction*normal_offset*normalize((1-p)*source_normal+p*target_normal)
    + fraction*tangent_offset*canonical_target_tangent. The tangent projects the
    least-aligned world Cartesian axis onto the target-normal plane (X/Y/Z tie
    order). Foot source normals are shoe +Z. Hands use the interpolated outward
    normal, not its negative; their vector to the wrist is END+.04*normal.
    Shoes use shortest-hemisphere normalized quaternion linear interpolation
    at p, preserving full SO(3), including at half turns. Hand twist is free.
    Opposing normals at a singular interpolation are unsupported candidates.
    The other three END points and their source normals/full shoe rotations stay
    fixed. Analytic arm/leg branches use the CURRENT reference as their seed.

    Every admitted nonzero candidate passes exact FK (3e-6 m / 8e-6 rotation
    component tolerances) and supplied ROM, without joint clipping. Zero first
    seven fields return the EXACT cold hinge tail; a cold reference gives exactly
    zero requests, independent of valid support/grip values. No candidate or bad
    dynamic input returns valid=False, fraction=0, target=CURRENT reference and
    zero requests. In particular, nonzero progress never admits fraction zero or
    silently restores a separated limb to its source. A nonfinite failure
    reference is preserved, not made actionable. Failure root/source diagnostics
    are uncertified cold values, with nonfinite entries replaced by zero/identity.
    Bad static shapes/names/tau/scale raise ValueError. Branch/ROM failure is not
    a global infeasibility proof.

    Requests = clip(2*(target-reference)/(reference_tau_s*action_scale), -1,1).
    Caller MUST gate on valid and use action_scale*requests with its original
    .5 rad/s, 2 rad/s^2 bounded rate/acceleration integrator. These are not angles,
    torques or root authority. valid certifies endpoint geometry/ROM only: NO
    collision, support, contact, force, readiness or transient/path certification.
    """
    for name, value in (("reference_tau_s", reference_tau_s), ("action_scale", action_scale)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be positive and finite")
    names = tuple(motor_names)
    if len(names) != 25 or set(names) != set(MOTOR_NAMES):
        raise ValueError("Require the original 25 named baseline motors")
    inputs = [xp.asarray(v) for v in (
        initial_qpos, reference, command, moving, source_hand_points, source_hand_normals,
        source_foot_points, source_foot_rotations, target_position, target_normal, target_rotation)]
    tails = ((32,), (25,), (9,), (), (2, 3), (2, 3), (2, 3), (2, 3, 3), (3,), (3,), (3, 3))
    for value, tail in zip(inputs, tails):
        if tail and value.shape[-len(tail):] != tail:
            raise ValueError("Require qpos [...,32], reference [...,25], command [...,9] and 3D frames")
    shape = xp.broadcast_shapes(*(v.shape[:-len(t)] if t else v.shape for v, t in zip(inputs, tails)))
    dtype = xp.result_type(inputs[0], inputs[1], inputs[2], xp.float32)
    values = [xp.broadcast_to(v.astype(dtype), (*shape, *t)) for v, t in zip(inputs, tails)]
    q0, reference, command, moving, hands, normals, feet, shoes, goal, normal, facing = values
    limits = xp.asarray(ranges, dtype=dtype)
    if limits.shape != (25, 2):
        raise ValueError("Require compiled motor ranges [25,2]")
    order = xp.asarray([names.index(name) for name in MOTOR_NAMES])
    inverse = xp.asarray([MOTOR_NAMES.index(name) for name in names])
    cold, seed, limits = q0[..., 7:][..., order], reference[..., order], limits[order]
    finite = xp.ones(shape, dtype=bool)
    for value, tail in zip(values, tails):
        axes = tuple(range(value.ndim-len(tail), value.ndim))
        finite &= xp.all(xp.isfinite(value), axis=axes) if tail else xp.isfinite(value)
    lower = xp.asarray([-.10, -.05, -.08, -.2, 0., 0., -.04, 0., -1.], dtype=dtype)
    upper = xp.asarray([.10, .05, .08, .2, 1., .03, .04, 1., 1.], dtype=dtype)
    # Invalid data still traverses traced arithmetic; keep nonfinite diagnostics
    # out of IK while preserving the original reference for the failure result.
    q0, cold, seed, command, hands, normals, feet, shoes, goal, normal, facing = (
        xp.where(xp.isfinite(v), v, 0.) for v in
        (q0, cold, seed, command, hands, normals, feet, shoes, goal, normal, facing))
    valid_input = (finite & xp.all((command >= lower) & (command <= upper), axis=-1)
        & xp.any(moving[..., None] == xp.arange(4), axis=-1)
        & (xp.abs(xp.linalg.norm(q0[..., 3:7], axis=-1)-1.) <= 2e-6)
        & (xp.abs(xp.linalg.norm(normal, axis=-1)-1.) <= ORIENTATION_TOLERANCE)
        & xp.all(xp.isfinite(limits) & (limits[:, :1] < limits[:, 1:]))
        & xp.all((cold >= limits[:, 0]) & (cold <= limits[:, 1]), axis=-1)
        & xp.all((seed >= limits[:, 0]) & (seed <= limits[:, 1]), axis=-1)
        & (xp.max(xp.abs(xp.swapaxes(facing, -1, -2) @ facing-xp.eye(3, dtype=dtype)),
                  axis=(-2, -1)) <= ORIENTATION_TOLERANCE)
        & (xp.abs(xp.linalg.det(facing)-1.) <= ORIENTATION_TOLERANCE))
    rotation = _root_rotation(q0[..., 3:7], xp)
    original = _frames(q0[..., :3], rotation, cold, xp)
    for actual, supplied, tolerance in zip(original, (hands, normals, feet, shoes),
            (POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE, POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE)):
        valid_input &= xp.max(xp.abs(actual-supplied), axis=tuple(range(len(shape), actual.ndim))) <= tolerance
    points = xp.concatenate((hands, feet), axis=-2)
    source_normals = xp.concatenate((normals, shoes[..., :, :, 2]), axis=-2)
    selected = moving[..., None] == xp.arange(4)
    source = xp.sum(xp.where(selected[..., :, None], points, 0.), axis=-2)
    source_normal = xp.sum(xp.where(selected[..., :, None], source_normals, 0.), axis=-2)
    source_shoe = xp.sum(xp.where(selected[..., 2:, None, None], shoes, 0.), axis=-3)
    source_shoe = xp.where((moving < 2)[..., None, None], xp.eye(3, dtype=dtype), source_shoe)
    normal /= xp.maximum(xp.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    axis = xp.eye(3, dtype=dtype)[xp.argmin(xp.abs(normal), axis=-1)]
    tangent = axis-xp.sum(axis*normal, axis=-1, keepdims=True)*normal
    tangent /= xp.maximum(xp.linalg.norm(tangent, axis=-1, keepdims=True), 1e-12)

    fractions = xp.asarray(GOAL_FRACTIONS, dtype=dtype)
    scaled = command[..., None, :7]*fractions[:, None]
    progress = scaled[..., 4]
    root = q0[..., None, :3]+scaled[..., :3]
    root_rotation = rotation[..., None, :, :] @ _rot(scaled[..., 3], 2, xp)
    blended_normal = (1-progress[..., None])*source_normal[..., None, :]+progress[..., None]*normal[..., None, :]
    normal_length = xp.linalg.norm(blended_normal, axis=-1, keepdims=True)
    blended_normal /= xp.maximum(normal_length, 1e-12)
    selected_position = (source[..., None, :]+progress[..., None]*(goal-source)[..., None, :]
        + scaled[..., 5, None]*blended_normal+scaled[..., 6, None]*tangent[..., None, :])
    goal_points = xp.where(selected[..., None, :, None], selected_position[..., :, None, :], points[..., None, :, :])
    goal_normals = xp.where(selected[..., None, :2, None], blended_normal[..., :, None, :], normals[..., None, :, :])
    qa, qb = _rotation_quaternion(source_shoe, xp), _rotation_quaternion(facing, xp)
    qb = xp.where((xp.sum(qa*qb, axis=-1) < 0.)[..., None], -qb, qb)
    quaternion = (1-progress[..., None])*qa[..., None, :]+progress[..., None]*qb[..., None, :]
    blended_shoe = _root_rotation(quaternion, xp)
    goal_shoes = xp.where(selected[..., None, 2:, None, None], blended_shoe[..., :, None, :, :], shoes[..., None, :, :, :])
    cold_candidates = xp.broadcast_to(cold[..., None, :], (*shape, len(GOAL_FRACTIONS), 25))
    seeds = xp.broadcast_to(seed[..., None, :], cold_candidates.shape)
    shoulder, torso = _shoulders(root, root_rotation, cold_candidates, xp)
    arm, arm_ok = _arms(goal_points[..., :2, :]+.04*goal_normals-shoulder,
        goal_normals, torso, seeds[..., 3:13].reshape((*shape, len(GOAL_FRACTIONS), 2, 5)),
        limits[3:13].reshape(2, 5, 2), xp)
    ankle = goal_points[..., 2:, :]-_mv(goal_shoes, xp.asarray([0., .09, -.025], dtype=dtype), xp)
    hip = root[..., None, :]+_mv(root_rotation[..., None, :, :],
        xp.asarray([[-.1275, 0., -.049], [.1275, 0., -.049]], dtype=dtype), xp)
    leg, leg_ok = _legs(ankle-hip, goal_shoes, root_rotation,
        seeds[..., 13:].reshape((*shape, len(GOAL_FRACTIONS), 2, 6)), limits[13:].reshape(2, 6, 2), xp)
    candidate = xp.concatenate((cold_candidates[..., :3], arm.reshape((*shape, len(GOAL_FRACTIONS), 10)),
        leg.reshape((*shape, len(GOAL_FRACTIONS), 12))), axis=-1)
    possible = (xp.all(arm_ok & leg_ok, axis=-1) & (normal_length[..., 0] > 1e-7)
        & xp.all(xp.isfinite(candidate) & (candidate >= limits[:, 0]) & (candidate <= limits[:, 1]), axis=-1))
    checked = _frames(root, root_rotation, candidate, xp)
    for actual, desired, tolerance in zip(checked,
            (goal_points[..., :2, :], goal_normals, goal_points[..., 2:, :], goal_shoes),
            (POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE, POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE)):
        possible &= xp.max(xp.abs(actual-desired), axis=tuple(range(len(shape)+1, actual.ndim))) <= tolerance
    best = xp.argmax(possible, axis=-1)
    target = xp.take_along_axis(candidate, best[..., None, None], axis=-2)[..., 0, :][..., inverse]
    virtual = xp.take_along_axis(root, best[..., None, None], axis=-2)[..., 0, :]
    virtual_rotation = xp.take_along_axis(root_rotation, best[..., None, None, None], axis=-3)[..., 0, :, :]
    endpoint = xp.take_along_axis(selected_position, best[..., None, None], axis=-2)[..., 0, :]
    zero = xp.all(command[..., :7] == 0., axis=-1)
    valid = valid_input & (zero | xp.any(possible, axis=-1))
    fraction = xp.where(valid, xp.where(zero, 1., fractions[best]), 0.)
    target = xp.where(zero[..., None], q0[..., 7:], target)
    target = xp.where(valid[..., None], target, reference)
    virtual = xp.where((valid & ~zero)[..., None], virtual, q0[..., :3])
    virtual_rotation = xp.where((valid & ~zero)[..., None, None], virtual_rotation, rotation)
    endpoint = xp.where((valid & ~zero)[..., None], endpoint, source)
    error = xp.where(valid[..., None], target, 0.)-xp.where(valid[..., None], reference, 0.)
    request = xp.clip(2.*error/(reference_tau_s*action_scale), -1., 1.)
    return ContactTaskReference(request, target, virtual, virtual_rotation, valid, fraction, endpoint)


def contact_task_endpoint(root_position, root_rotation, reference, moving,
                          source_hand_points, source_hand_normals,
                          source_foot_points, source_foot_rotations,
                          target_position, target_normal, target_rotation,
                          ranges, motor_names, *, xp=np):
    """Validate the FULL physical destination at the EXACT measured root pose.

    Broadcast shapes: measured root position [...,3], body-to-world SO(3)
    [...,3,3], current reference [...,25], moving [...] = LH/RH/LF/RF 0/1/2/3,
    cold source hand END points/outward +Z normals and foot END points [...,2,3],
    source full shoe rotations [...,2,3,3], destination END/unit outward normal
    [...,3], destination full shoe SO(3) [...,3,3], compiled ROM [25,2] radians.
    All actual baseline motor names are required; hinges and ROM share that
    supplied order. Names and xp are static under JIT; batching/vmap supported.
    Missing/bad static shapes or motor names raise ValueError. Nonfinite data,
    nonunit normals, improper SO(3), out-of-ROM references or failed IK/FK return
    valid=False, fraction=0 and the unchanged current reference.

    The selected END is the destination, NOT a point along a source-target line.
    Selected hands match the actual target outward normal (twist free), selected
    feet match the full target shoe SO(3). The other three source END points and
    their hand normals/full shoe rotations remain fixed. Source frames are not
    manufactured from reference FK at the measured root: reference is only the
    current branch seed and the waist authority. Its three named waist angles
    are retained exactly. Frozen analytic arm/leg branches, compiled ROM and
    exact FK gates (3e-6 m / 8e-6 rotation components) apply to every endpoint.

    There is NO root projection/correction, yaw-only approximation, geometric
    backtracking, interpolation, fraction fallback or joint clipping. Root roll,
    pitch and yaw all use the supplied SO(3) directly, without normalization.
    Success has valid_fraction=1, failure 0. The legacy virtual_root_* fields
    contain the supplied MEASURED pose; selected_target_position is always the
    exact supplied physical destination, even on failure. Invalid/nonfinite
    diagnostics and failure reference are preserved and must be gated on valid.

    This is a validator, NOT a motor command: motor_requests are always zero.
    target_reference is the solved endpoint hinge reference only when valid.
    No state/input writes, engines, native optimizers or trajectories are used.
    valid is endpoint geometry/ROM evidence only, NOT collision, support,
    contact, path, readiness, transfer or landing certification. Branch failure
    is not a global infeasibility proof.
    """
    names = tuple(motor_names)
    if len(names) != 25 or set(names) != set(MOTOR_NAMES):
        raise ValueError("Require the original 25 named baseline motors")
    inputs = [xp.asarray(v) for v in (
        root_position, root_rotation, reference, moving, source_hand_points, source_hand_normals,
        source_foot_points, source_foot_rotations, target_position, target_normal, target_rotation)]
    tails = ((3,), (3, 3), (25,), (), (2, 3), (2, 3), (2, 3), (2, 3, 3), (3,), (3,), (3, 3))
    for value, tail in zip(inputs, tails):
        if tail and value.shape[-len(tail):] != tail:
            raise ValueError("Require measured root [...,3]/SO(3) [...,3,3], reference [...,25] and 3D frames")
    shape = xp.broadcast_shapes(*(v.shape[:-len(t)] if t else v.shape for v, t in zip(inputs, tails)))
    dtype = xp.result_type(inputs[0], inputs[1], inputs[2], xp.float32)
    values = [xp.broadcast_to(v.astype(dtype), (*shape, *t)) for v, t in zip(inputs, tails)]
    measured_root, measured_rotation, reference, moving, hands, normals, feet, shoes, goal, normal, facing = values
    limits = xp.asarray(ranges, dtype=dtype)
    if limits.shape != (25, 2):
        raise ValueError("Require compiled motor ranges [25,2]")
    order = xp.asarray([names.index(name) for name in MOTOR_NAMES])
    inverse = xp.asarray([MOTOR_NAMES.index(name) for name in names])
    seed, limits = reference[..., order], limits[order]
    valid = xp.ones(shape, dtype=bool)
    for value, tail in zip(values, tails):
        axes = tuple(range(value.ndim-len(tail), value.ndim))
        valid &= xp.all(xp.isfinite(value), axis=axes) if tail else xp.isfinite(value)
    valid &= (xp.any(moving[..., None] == xp.arange(4), axis=-1)
        & xp.all(xp.isfinite(limits) & (limits[:, :1] < limits[:, 1:]))
        & xp.all((seed >= limits[:, 0]) & (seed <= limits[:, 1]), axis=-1))
    root, rotation, seed, hands, normals, feet, shoes, goal, normal, facing = (
        xp.where(xp.isfinite(v), v, 0.) for v in
        (measured_root, measured_rotation, seed, hands, normals, feet, shoes, goal, normal, facing))
    for matrix in (rotation, shoes, facing):
        proper = ((xp.max(xp.abs(xp.swapaxes(matrix, -1, -2) @ matrix-xp.eye(3, dtype=dtype)),
                              axis=(-2, -1)) <= ORIENTATION_TOLERANCE)
                  & (xp.abs(xp.linalg.det(matrix)-1.) <= ORIENTATION_TOLERANCE))
        valid &= xp.all(proper, axis=tuple(range(len(shape), proper.ndim)))
    valid &= (xp.all(xp.abs(xp.linalg.norm(normals, axis=-1)-1.) <= ORIENTATION_TOLERANCE, axis=-1)
        & (xp.abs(xp.linalg.norm(normal, axis=-1)-1.) <= ORIENTATION_TOLERANCE))
    selected = moving[..., None] == xp.arange(4)
    points = xp.concatenate((hands, feet), axis=-2)
    goal_points = xp.where(selected[..., :, None], goal[..., None, :], points)
    goal_normals = xp.where(selected[..., :2, None], normal[..., None, :], normals)
    goal_shoes = xp.where(selected[..., 2:, None, None], facing[..., None, :, :], shoes)
    shoulder, torso = _shoulders(root, rotation, seed, xp)
    arm, arm_ok = _arms(goal_points[..., :2, :]+.04*goal_normals-shoulder,
        goal_normals, torso, seed[..., 3:13].reshape((*shape, 2, 5)), limits[3:13].reshape(2, 5, 2), xp)
    ankle = goal_points[..., 2:, :]-_mv(goal_shoes, xp.asarray([0., .09, -.025], dtype=dtype), xp)
    hip = root[..., None, :]+_mv(rotation[..., None, :, :],
        xp.asarray([[-.1275, 0., -.049], [.1275, 0., -.049]], dtype=dtype), xp)
    leg, leg_ok = _legs(ankle-hip, goal_shoes, rotation,
        seed[..., 13:].reshape((*shape, 2, 6)), limits[13:].reshape(2, 6, 2), xp)
    candidate = xp.concatenate((seed[..., :3], arm.reshape((*shape, 10)), leg.reshape((*shape, 12))), axis=-1)
    valid &= (xp.all(arm_ok & leg_ok, axis=-1)
        & xp.all(xp.isfinite(candidate) & (candidate >= limits[:, 0]) & (candidate <= limits[:, 1]), axis=-1))
    checked = _frames(root, rotation, candidate, xp)
    for actual, desired, tolerance in zip(checked,
            (goal_points[..., :2, :], goal_normals, goal_points[..., 2:, :], goal_shoes),
            (POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE, POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE)):
        valid &= xp.max(xp.abs(actual-desired), axis=tuple(range(len(shape), actual.ndim))) <= tolerance
    target = xp.where(valid[..., None], candidate[..., inverse], reference)
    return ContactTaskReference(xp.zeros_like(reference), target, measured_root, measured_rotation,
                                valid, valid.astype(dtype), values[8])
