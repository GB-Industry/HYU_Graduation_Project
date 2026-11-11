"""Pure baseline25motor geometric references, not contact or dynamics evidence.

Only NumPy is imported. Supply jax.numpy as xp for batched/JIT CPU use. No engine,
host optimizer, live root writes, forces, or reference integration is performed.
"""
import math
from numbers import Real
from typing import NamedTuple

import numpy as np


MOTOR_NAMES = ("waist_yaw", "waist_pitch", "waist_roll", *(
    side + "_" + joint for side in ("left", "right") for joint in
    ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")), *(
    side + "_" + joint for side in ("left", "right") for joint in
    ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")))
GOAL_FRACTIONS = (1., .5, .25, .125, .0625)
MAX_ROOT_Y_CORRECTION_M = .04
POSITION_TOLERANCE_M = 3e-6
ORIENTATION_TOLERANCE = 8e-6


class WeightShiftReference(NamedTuple):
    motor_requests: object
    target_reference: object
    virtual_root_position: object
    valid: object
    valid_fraction: object


def _rot(angle, axis, xp):
    c, s = xp.cos(angle), xp.sin(angle)
    z, o = xp.zeros_like(c), xp.ones_like(c)
    rows = ((o, z, z, z, c, -s, z, s, c),
            (c, z, s, z, o, z, -s, z, c),
            (c, -s, z, s, c, z, z, z, o))[axis]
    return xp.stack(rows, axis=-1).reshape((*angle.shape, 3, 3))


def _mv(rotation, vector, xp):
    return xp.einsum("...ij,...j->...i", rotation, vector)


def _xyz(angles, xp):
    return _rot(angles[..., 0], 0, xp) @ _rot(angles[..., 1], 1, xp) @ _rot(angles[..., 2], 2, xp)


def _xyz_angles(rotation, xp):
    # Compiled shoulder/hip rolls are strictly inside +/- pi/2.
    return xp.stack((xp.arctan2(-rotation[..., 1, 2], rotation[..., 2, 2]),
                     xp.arcsin(xp.clip(rotation[..., 0, 2], -1., 1.)),
                     xp.arctan2(-rotation[..., 0, 1], rotation[..., 0, 0])), axis=-1)


def _root_rotation(quaternion, xp):
    quaternion = quaternion / xp.maximum(xp.linalg.norm(quaternion, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = (quaternion[..., i] for i in range(4))
    return xp.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=-1).reshape((*w.shape, 3, 3))


def _shoulders(root, rotation, q, xp):
    torso = rotation @ _rot(q[..., 0], 2, xp) @ _rot(q[..., 1], 0, xp) @ _rot(q[..., 2], 1, xp)
    # Builder: abdomen origin .142, chest .1925 above abdomen, shoulder .08.
    abdomen = root + rotation[..., :, 2] * .142
    shoulder = abdomen[..., None, :] + _mv(torso[..., None, :, :],
        xp.asarray([[-.21, 0., .2725], [.21, 0., .2725]], dtype=q.dtype), xp)
    return shoulder, torso


def _frames(root, rotation, q, xp):
    """Exact builder END positions, outward hand normals and shoe rotations."""
    shoulder, torso = _shoulders(root, rotation, q, xp)
    arm = q[..., 3:13].reshape((*q.shape[:-1], 2, 5))
    upper = torso[..., None, :, :] @ _xyz(arm[..., :3], xp)
    forearm = upper @ _rot(arm[..., 3], 0, xp)
    normal = (forearm @ _rot(arm[..., 4], 0, xp))[..., :, 2]
    hands = shoulder - .31 * upper[..., :, 2] - .27 * forearm[..., :, 2] - .04 * normal
    leg = q[..., 13:].reshape((*q.shape[:-1], 2, 6))
    hip = root[..., None, :] + _mv(rotation[..., None, :, :],
        xp.asarray([[-.1275, 0., -.049], [.1275, 0., -.049]], dtype=q.dtype), xp)
    thigh = rotation[..., None, :, :] @ _xyz(leg[..., :3], xp)
    shin = thigh @ _rot(-leg[..., 3], 0, xp)
    shoe = shin @ _rot(leg[..., 4], 0, xp) @ _rot(leg[..., 5], 1, xp)
    feet = hip - .42 * thigh[..., :, 2] + _mv(shin,
        xp.asarray([0., .02, -.4], dtype=q.dtype), xp) + _mv(shoe,
        xp.asarray([0., .09, -.025], dtype=q.dtype), xp)
    return hands, normal, feet, shoe


def _choose_branch(candidate, seed, limits, possible, xp):
    legal = possible & xp.all(xp.isfinite(candidate)
        & (candidate >= limits[..., None, :, 0]) & (candidate <= limits[..., None, :, 1]), axis=-1)
    score = xp.sum(xp.square(candidate - seed[..., None, :]), axis=-1)
    branch = xp.argmin(xp.where(legal, score, xp.inf), axis=-1)
    chosen = xp.take_along_axis(candidate, branch[..., None, None], axis=-2)[..., 0, :]
    return chosen, xp.any(legal, axis=-1)


def _arms(vector, normal, torso, seed, limits, xp):
    """Reach fixes elbow; matching vector/normal Gram frames fixes shoulder."""
    length = xp.linalg.norm(vector, axis=-1)
    cosine = (length*length - .31**2 - .27**2) / (2*.31*.27)
    elbow = xp.arccos(xp.clip(cosine, -1., 1.))
    a = vector / xp.maximum(length[..., None], 1e-12)
    projection = xp.sum(a * normal, axis=-1)
    transverse = normal - projection[..., None] * a
    transverse_length = xp.linalg.norm(transverse, axis=-1)
    b = transverse / xp.maximum(transverse_length[..., None], 1e-12)
    world_basis = xp.stack((a, b, xp.cross(a, b)), axis=-1)
    dy, dz = .27*xp.sin(elbow), -.31-.27*xp.cos(elbow)
    beta = xp.arctan2(dy, -dz)
    opening = xp.arccos(xp.clip(-projection, -1., 1.))
    total = beta[..., None] + opening[..., None] * xp.asarray([1., -1.], dtype=vector.dtype)
    source_total = seed[..., 3] + seed[..., 4]
    total += 2*xp.pi*xp.round((source_total[..., None]-total)/(2*xp.pi))
    local_a = xp.stack((xp.zeros_like(dy), dy, dz), axis=-1) / xp.maximum(length[..., None], 1e-12)
    local_n = _rot(total, 0, xp)[..., :, 2]
    local_b = local_n - xp.sum(local_a[..., None, :] * local_n, axis=-1)[..., None] * local_a[..., None, :]
    local_b /= xp.maximum(xp.linalg.norm(local_b, axis=-1, keepdims=True), 1e-12)
    local_a = xp.broadcast_to(local_a[..., None, :], local_b.shape)
    local_basis = xp.stack((local_a, local_b, xp.cross(local_a, local_b)), axis=-1)
    upper = world_basis[..., None, :, :] @ xp.swapaxes(local_basis, -1, -2)
    shoulder = _xyz_angles(xp.swapaxes(torso, -1, -2)[..., None, None, :, :] @ upper, xp)
    e = xp.broadcast_to(elbow[..., None], total.shape)
    candidate = xp.concatenate((shoulder, e[..., None], (total-e)[..., None]), axis=-1)
    possible = (xp.abs(cosine) <= 1.) & (transverse_length > 1e-7)
    return _choose_branch(candidate, seed, limits, possible[..., None], xp)


def _legs(vector, shoe, rotation, seed, limits, xp):
    """Reach fixes knee; shoe-frame position fixes ankle roll and pitch."""
    shin_length, delta = math.hypot(.02, .4), math.atan2(.02, .4)
    cosine = (xp.sum(vector*vector, axis=-1) - .42**2 - shin_length**2) / (2*.42*shin_length)
    knee = delta + xp.arccos(xp.clip(cosine, -1., 1.))[..., None] * xp.asarray([1., -1.], dtype=vector.dtype)
    local = _mv(xp.swapaxes(shoe, -1, -2), vector, xp)
    horizontal = xp.sqrt(local[..., 0]**2 + local[..., 2]**2)
    # Ankle roll ROM is inside +/- pi/2, so shoe-local Z determines the
    # pre-roll vector's Z sign, including deeply folded/tilted source legs.
    sign = xp.where(local[..., 2] > 0., 1., -1.)
    roll = xp.arctan2(-sign*local[..., 0], xp.abs(local[..., 2]))
    dy = .02*xp.cos(knee) - .4*xp.sin(knee)
    dz = -.42 - .02*xp.sin(knee) - .4*xp.cos(knee)
    phi = xp.arctan2(local[..., 1], -sign*horizontal)[..., None] - xp.arctan2(dy, -dz)
    phi += 2*xp.pi*xp.round(((seed[..., 3]-seed[..., 4])[..., None]-phi)/(2*xp.pi))
    thigh = shoe[..., None, :, :] @ _rot(-roll[..., None], 1, xp) @ _rot(phi, 0, xp)
    hip = _xyz_angles(xp.swapaxes(rotation, -1, -2)[..., None, None, :, :] @ thigh, xp)
    candidate = xp.concatenate((hip, knee[..., None], (knee-phi)[..., None],
        xp.broadcast_to(roll[..., None, None], (*knee.shape, 1))), axis=-1)
    return _choose_branch(candidate, seed, limits, (xp.abs(cosine) <= 1.)[..., None], xp)


def weight_shift_requests(initial_qpos, reference, lateral_m, clearance_m, foot_index,
                          hand_points, hand_normals, foot_points, foot_rotations,
                          ranges, motor_names, *, reference_tau_s=1.5, action_scale=.25,
                          measured_root_y=None, measured_root_z=None, xp=np):
    """Map cold geometry and absolute goals to bounded hinge-rate requests.

    Shapes broadcast over batch dimensions: initial_qpos [...,32] (xyz, unit wxyz,
    25 hinges), reference [...,25], lateral_m/clearance_m/foot_index [...], hand
    END points/normals and foot END points [...,2,3], shoe rotations [...,2,3,3].
    Pairs are left/right, foot_index is 0/1, and ranges is compiled [25,2] radians.
    Both qpos hinge tails and reference/ranges use the supplied motor_names order.
    Only the baseline dimensions in mjcf_builder/ClimberProfile are supported.
    motor_names, xp, reference_tau_s and action_scale are static under JIT.
    Returns WeightShiftReference(requests [...,25], target [...,25], virtual root
    [...,3], valid [...], valid_fraction [...]); no input arrays are modified.

    Hands keep END + outward site +Z (twist free); stationary foot keeps END and
    full shoe SO(3). The selected foot moves clearance_m along its cold shoe +Z,
    not world +Z, and keeps full SO(3). Waist and root quaternion stay cold. Root X
    is cold X + fraction*lateral_m. Optional measured_root_y / measured_root_z
    [...] set candidate world Y / Z instead of their cold coordinates. Each must
    be finite and within 5 cm of its cold coordinate. They never change
    initial_qpos or its cold-FK input gate. There is no additional Z correction.
    If an arm exceeds its maximum two-bone reach, the nearest feasible world-Y
    correction within +/-4 cm of that candidate Y is used (with a 0.1 micrometre
    reach margin). This is geometric metadata, not physical pelvis authority.

    Goals must be finite, lateral in [-.15,.15] m and clearance in [0,.01] m.
    Fractions 1,1/2,...,1/16 scale BOTH goals before solving, never joint angles.
    Every accepted candidate passes exact FK and supplied ROM, without joint
    clipping. Nonzero clearance never falls back to fraction zero. No solution or
    malformed dynamic input returns valid=False, fraction=0, target=the CURRENT
    reference and zero requests, so failure cannot silently put a separated foot
    back on its original support. Failure root metadata is uncertified cold xyz.
    Nonfinite entries in failure reference/root diagnostics are replaced by zero.
    Singular arm vector/normal alignment is explicitly unsupported for nonzero
    goals. A local branch/ROM failure is not a global infeasibility proof.

    Zero goals target the exact cold hinge tail, including when current reference
    differs; cold reference gives exactly zero requests. Supplied measured Y/Z
    are still validated, but zero goals return cold root metadata and cold hinges.
    The caller must gate on valid and feed action_scale*motor_requests to its
    ordinary .5 rad/s, bounded rate/acceleration reference integrator. Requests are
    clip(2*(target-reference)/(reference_tau_s*action_scale), -1,1),
    NOT joint positions or torques.
    Endpoint geometry certifies no collisions, support, force, trajectory or
    readiness. In particular, integrator transients need independent live guards.
    """
    for name, value in (("reference_tau_s", reference_tau_s), ("action_scale", action_scale)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be positive and finite")
    if len(motor_names) != 25 or set(motor_names) != set(MOTOR_NAMES):
        raise ValueError("Require the original 25 named baseline motors")
    inputs = [xp.asarray(v) for v in (initial_qpos, reference, lateral_m, clearance_m, foot_index,
                                    hand_points, hand_normals, foot_points, foot_rotations)]
    tails = ((32,), (25,), (), (), (), (2, 3), (2, 3), (2, 3), (2, 3, 3))
    for value, tail in zip(inputs, tails):
        if tail and value.shape[-len(tail):] != tail:
            raise ValueError("Require qpos [...,32], reference [...,25] and paired cold 3D frames")
    measured_y = inputs[0][..., 1] if measured_root_y is None else xp.asarray(measured_root_y)
    measured_z = inputs[0][..., 2] if measured_root_z is None else xp.asarray(measured_root_z)
    shape = xp.broadcast_shapes(measured_y.shape, measured_z.shape,
        *(v.shape[:-len(t)] if t else v.shape for v, t in zip(inputs, tails)))
    dtype = xp.result_type(inputs[0], inputs[1], xp.float32)
    q0, reference, lateral, clearance, foot, hands, normals, feet, shoes = (
        xp.broadcast_to(v.astype(dtype), (*shape, *t)) for v, t in zip(inputs, tails))
    measured_y = xp.broadcast_to(measured_y.astype(dtype), shape)
    measured_z = xp.broadcast_to(measured_z.astype(dtype), shape)
    measured_ok = (xp.isfinite(measured_y) & (xp.abs(measured_y-q0[..., 1]) <= .05)
        & xp.isfinite(measured_z) & (xp.abs(measured_z-q0[..., 2]) <= .05))
    measured_y = xp.where(measured_ok, measured_y, q0[..., 1])
    measured_z = xp.where(measured_ok, measured_z, q0[..., 2])
    limits = xp.asarray(ranges, dtype=dtype)
    if limits.shape != (25, 2):
        raise ValueError("Require compiled motor ranges [25,2]")
    order = xp.asarray([motor_names.index(name) for name in MOTOR_NAMES])
    inverse = xp.asarray([MOTOR_NAMES.index(name) for name in motor_names])
    cold, limits = q0[..., 7:][..., order], limits[order]
    rotation = _root_rotation(q0[..., 3:7], xp)
    original = _frames(q0[..., :3], rotation, cold, xp)
    finite = xp.ones(shape, dtype=bool)
    for value, tail in zip((q0, reference, lateral, clearance, foot, hands, normals, feet, shoes), tails):
        axes = tuple(range(value.ndim-len(tail), value.ndim))
        finite &= xp.all(xp.isfinite(value), axis=axes) if tail else xp.isfinite(value)
    valid_input = (finite & (xp.abs(lateral) <= .15) & (clearance >= 0.) & (clearance <= .01)
        & measured_ok
        & ((foot == 0) | (foot == 1)) & (xp.abs(xp.linalg.norm(q0[..., 3:7], axis=-1)-1.) <= 2e-6)
        & xp.all(xp.isfinite(limits) & (limits[:, :1] < limits[:, 1:]))
        & xp.all((cold >= limits[:, 0]) & (cold <= limits[:, 1]), axis=-1)
        & xp.all((reference[..., order] >= limits[:, 0]) & (reference[..., order] <= limits[:, 1]), axis=-1))
    for actual, supplied, tolerance in zip(original, (hands, normals, feet, shoes),
            (POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE, POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE)):
        axes = tuple(range(len(shape), actual.ndim))
        valid_input &= xp.max(xp.abs(actual-supplied), axis=axes) <= tolerance
    zero = (lateral == 0.) & (clearance == 0.)
    fractions = xp.asarray(GOAL_FRACTIONS, dtype=dtype)
    shift = lateral[..., None] * fractions
    root = xp.stack((q0[..., 0, None]+shift, xp.broadcast_to(measured_y[..., None], shift.shape),
        xp.broadcast_to(measured_z[..., None], shift.shape)), axis=-1)
    seed = xp.broadcast_to(cold[..., None, :], (*shape, len(GOAL_FRACTIONS), 25))
    root_rotation = rotation[..., None, :, :]
    shoulder, torso = _shoulders(root, root_rotation, seed, xp)
    wrist = hands + .04*normals
    vector = wrist[..., None, :, :] - shoulder
    # Intersect the bilateral arm reach intervals in world Y. Only an actually
    # unreachable arm activates the correction; no sagittal posture assumption.
    reach = .31+.27-1e-7
    radial = reach**2 - vector[..., 0]**2 - vector[..., 2]**2
    radius = xp.sqrt(xp.maximum(radial, 0.))
    low = xp.maximum(xp.max(vector[..., 1]-radius, axis=-1), -MAX_ROOT_Y_CORRECTION_M)
    high = xp.minimum(xp.min(vector[..., 1]+radius, axis=-1), MAX_ROOT_Y_CORRECTION_M)
    needs_y = xp.any(xp.sum(vector*vector, axis=-1) > (.31+.27)**2, axis=-1)
    correction = xp.where(needs_y, xp.minimum(xp.maximum(xp.zeros_like(low), low), high), 0.)
    root += xp.stack((xp.zeros_like(correction), correction, xp.zeros_like(correction)), axis=-1)
    arm, arm_ok = _arms(vector-xp.stack((xp.zeros_like(correction), correction,
        xp.zeros_like(correction)), axis=-1)[..., None, :], normals[..., None, :, :], torso,
        seed[..., 3:13].reshape((*shape, len(GOAL_FRACTIONS), 2, 5)), limits[3:13].reshape(2, 5, 2), xp)
    selected = (foot[..., None] == xp.arange(2)).astype(dtype)
    goal_feet = feet[..., None, :, :] + (clearance[..., None, None, None] * fractions[:, None, None]
        * selected[..., None, :, None] * shoes[..., None, :, :, 2])
    ankle = goal_feet - _mv(shoes[..., None, :, :, :], xp.asarray([0., .09, -.025], dtype=dtype), xp)
    hip = root[..., None, :] + _mv(root_rotation[..., None, :, :],
        xp.asarray([[-.1275, 0., -.049], [.1275, 0., -.049]], dtype=dtype), xp)
    leg, leg_ok = _legs(ankle-hip, shoes[..., None, :, :, :], root_rotation,
        seed[..., 13:].reshape((*shape, len(GOAL_FRACTIONS), 2, 6)), limits[13:].reshape(2, 6, 2), xp)
    candidate = xp.concatenate((seed[..., :3], arm.reshape((*shape, len(GOAL_FRACTIONS), 10)),
        leg.reshape((*shape, len(GOAL_FRACTIONS), 12))), axis=-1)
    possible = (xp.all(arm_ok & leg_ok, axis=-1) & (~needs_y | ((low <= high) & xp.all(radial >= 0., axis=-1)))
        & xp.all(xp.isfinite(candidate) & (candidate >= limits[:, 0]) & (candidate <= limits[:, 1]), axis=-1))
    checked = _frames(root, root_rotation, candidate, xp)
    for actual, goal, tolerance in zip(checked,
            (hands[..., None, :, :], normals[..., None, :, :], goal_feet, shoes[..., None, :, :, :]),
            (POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE, POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE)):
        possible &= xp.max(xp.abs(actual-goal), axis=tuple(range(len(shape)+1, actual.ndim))) <= tolerance
    best = xp.argmax(possible, axis=-1)
    target = xp.take_along_axis(candidate, best[..., None, None], axis=-2)[..., 0, :][..., inverse]
    virtual = xp.take_along_axis(root, best[..., None, None], axis=-2)[..., 0, :]
    valid = valid_input & (zero | xp.any(possible, axis=-1))
    fraction = xp.where(valid, xp.where(zero, 1., fractions[best]), 0.)
    target = xp.where(zero[..., None], q0[..., 7:], target)
    target = xp.where(valid[..., None], target, xp.where(xp.isfinite(reference), reference, 0.))
    virtual = xp.where((valid & ~zero)[..., None], virtual, xp.where(xp.isfinite(q0[..., :3]), q0[..., :3], 0.))
    request = xp.clip(2.*(target-reference)/(reference_tau_s*action_scale), -1., 1.)
    request = xp.where(valid[..., None], request, 0.)
    return WeightShiftReference(request, target, virtual, valid, fraction)
