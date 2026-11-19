"""Opt-in reference braking, pure NumPy/JAX geometry, never physical authority.

Holding an impedance reference removes continued virtual-body tracking demand;
it does not freeze the physical body or bypass the motor rate/acceleration decay.
"""
from copy import deepcopy

import numpy as np

from .contact_task_control import positive_action as following_positive_action
from .contact_task_posture import (
    ContactTaskReference, GOAL_FRACTIONS, ORIENTATION_TOLERANCE, _root_rotation, _rotation_quaternion,
    contact_task_endpoint, contact_task_requests,
)

ABI = "contact_task_brake_motor_v1"
MODE = "task_space_brake"


def controller_contract(base_descriptor):
    """The existing descriptor plus only the explicit brake-mode ABI fields."""
    return dict(deepcopy(base_descriptor), mode=MODE, id="contact_task_controller_brake_v1",
        reference_brake_channel=9, reference_brake_threshold=.5,
        reference_brake_semantics="hold_support_references_and_track_selected_limb_at_measured_root")


def initializer_contract(old_contracts):
    """Copy the old NN contract without changing physics, observation or PPO fields."""
    result = deepcopy(old_contracts)
    result["action"] = dict(id=ABI, interface=MODE, size=26, active_actions=10,
        environment_size=10, inactive_carrier="exact_zero")
    result["environment"]["controller"] = controller_contract(result["environment"]["controller"])
    return result


def action_contract(controller):
    """Reject unknown modes instead of silently interpreting them as motor rates."""
    from .contact_task_stance import ABI as STANCE_ABI, MODE as STANCE_MODE, TARGET_MODE, TARGET_ABI, REACH_MODE, REACH_ABI
    if controller == REACH_MODE:
        return REACH_ABI, 10
    if controller == TARGET_MODE:
        return TARGET_ABI, 10
    if controller == STANCE_MODE:
        return STANCE_ABI, 10
    if controller not in ("task_space", MODE, "motor_rates"):
        raise ValueError("Unknown contact-task controller: " + str(controller))
    return (ABI, 10) if controller == MODE else ("contact_task_motor_v1", 9 if controller == "task_space" else 26)


def brake_requests(initial_qpos, reference, command, moving,
                   source_hand_points, source_hand_normals, source_foot_points, source_foot_rotations,
                   target_position, target_normal, target_rotation, ranges, motor_names, *,
                   root_position, root_rotation, brake, reference_tau_s=1.5, action_scale=.25, xp=np):
    """Same seven-field geometric fallback, but at measured XYZ and full SO(3).

    ``brake`` is raw channel 9, with strict > .5 activation, never a feasibility
    mask. Zero selected geometric commands (4:7) hold ALL 25 requests at zero.
    Otherwise cold nonselected END frames and the interpolated selected END are
    solved together using the current reference, including its named waist seed.
    Only the selected arm's five or leg's six named motor requests are applied.
    The full candidate still passes the existing exact FK/ROM gates. A failed
    nonzero candidate returns the current reference, zero requests and invalid;
    it never silently restores the selected limb to source or clips its joints.

    Inactive braking returns the legacy result bit-for-bit. Inputs are immutable;
    diagnostics are geometric references, not contact or physical feasibility.
    Callers retain the original .25 scale, 1.5s tau, .5rad/s rate and 2rad/s^2
    acceleration integrator (effective hinge authority .125rad/s).
    """
    args = (initial_qpos, reference, command, moving, source_hand_points, source_hand_normals,
        source_foot_points, source_foot_rotations, target_position, target_normal, target_rotation, ranges, motor_names)
    following = contact_task_requests(*args, reference_tau_s=reference_tau_s, action_scale=action_scale, xp=xp)
    command, reference = xp.asarray(command, dtype=following.target_reference.dtype), xp.asarray(reference)
    root, rotation, brake = xp.asarray(root_position), xp.asarray(root_rotation), xp.asarray(brake)
    if root.shape[-1:] != (3,) or rotation.shape[-2:] != (3, 3):
        raise ValueError("Require measured root [...,3] and full SO(3) [...,3,3]")
    shape = xp.broadcast_shapes(following.valid.shape, root.shape[:-1], rotation.shape[:-2], brake.shape)
    brake = xp.broadcast_to(brake, shape)
    command = xp.broadcast_to(command, shape+(9,))
    reference = xp.broadcast_to(reference, shape+(25,))
    moving = xp.broadcast_to(xp.asarray(moving), shape)
    hands, hand_normals, feet = (xp.broadcast_to(xp.asarray(v), shape+(2, 3))
        for v in (source_hand_points, source_hand_normals, source_foot_points))
    shoes = xp.broadcast_to(xp.asarray(source_foot_rotations), shape+(2, 3, 3))
    points = xp.concatenate((hands, feet), axis=-2)
    normals = xp.concatenate((hand_normals, shoes[..., :, :, 2]), axis=-2)
    selected = moving[..., None] == xp.arange(4)
    source = xp.sum(xp.where(selected[..., :, None], points, 0.), axis=-2)
    source_normal = xp.sum(xp.where(selected[..., :, None], normals, 0.), axis=-2)
    normal = xp.asarray(target_normal)
    normal = normal/xp.maximum(xp.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    axis = xp.eye(3)[xp.argmin(xp.abs(normal), axis=-1)]
    tangent = axis-xp.sum(axis*normal, axis=-1, keepdims=True)*normal
    tangent = tangent/xp.maximum(xp.linalg.norm(tangent, axis=-1, keepdims=True), 1e-12)
    fractions = xp.asarray(GOAL_FRACTIONS, dtype=command.dtype)
    scaled = command[..., None, 4:7]*fractions[:, None]
    progress = scaled[..., 0]
    blended = (1-progress[..., None])*source_normal[..., None, :]+progress[..., None]*normal[..., None, :]
    length = xp.linalg.norm(blended, axis=-1, keepdims=True)
    blended = blended/xp.maximum(length, 1e-12)
    position = (source[..., None, :]+progress[..., None]*(xp.asarray(target_position)-source)[..., None, :]
        +scaled[..., 1, None]*blended+scaled[..., 2, None]*tangent[..., None, :])
    source_shoe = xp.sum(xp.where(selected[..., 2:, None, None], shoes, 0.), axis=-3)
    source_shoe = xp.where((moving < 2)[..., None, None], xp.eye(3), source_shoe)
    qa, qb = _rotation_quaternion(source_shoe, xp), _rotation_quaternion(xp.asarray(target_rotation), xp)
    qb = xp.where((xp.sum(qa*qb, axis=-1) < 0.)[..., None], -qb, qb)
    facing = _root_rotation((1-progress[..., None])*qa[..., None, :]+progress[..., None]*qb[..., None, :], xp)
    endpoint = contact_task_endpoint(root[..., None, :], rotation[..., None, :, :], reference[..., None, :],
        moving[..., None], hands[..., None, :, :], hand_normals[..., None, :, :], feet[..., None, :, :],
        shoes[..., None, :, :, :], position, blended, facing, ranges, motor_names, xp=xp)
    possible = endpoint.valid & (length[..., 0] > 1e-7)
    best = xp.argmax(possible, axis=-1)
    target = xp.take_along_axis(endpoint.target_reference, best[..., None, None], axis=-2)[..., 0, :]
    position = xp.take_along_axis(position, best[..., None, None], axis=-2)[..., 0, :]
    # Validate the original cold frames, names, command bounds and reference ROM
    # without requiring a braked virtual-body proposal to have a feasible IK.
    hold_command = xp.concatenate((xp.zeros_like(command[..., :7]), command[..., 7:]), axis=-1)
    hold = contact_task_requests(initial_qpos, reference, hold_command, moving,
        *args[4:], reference_tau_s=reference_tau_s, action_scale=action_scale, xp=xp)
    lower = xp.asarray([-.1, -.05, -.08, -.2, 0., 0., -.04, 0., -1.])
    upper = xp.asarray([.1, .05, .08, .2, 1., .03, .04, 1., 1.])
    motion = xp.any(command[..., 4:7] != 0., axis=-1)
    valid = hold.valid & xp.all(xp.isfinite(command) & (command >= lower) & (command <= upper), axis=-1)
    valid &= ~motion | xp.any(possible, axis=-1)
    valid &= xp.isfinite(brake)
    valid &= xp.all(xp.isfinite(root), axis=-1) & xp.all(xp.isfinite(rotation), axis=(-2, -1))
    checked_rotation = xp.where(xp.isfinite(rotation), rotation, 0.)
    valid &= (xp.max(xp.abs(xp.swapaxes(checked_rotation, -1, -2) @ checked_rotation-xp.eye(3)), axis=(-2, -1)) <= ORIENTATION_TOLERANCE)
    valid &= xp.abs(xp.linalg.det(checked_rotation)-1.) <= ORIENTATION_TOLERANCE
    mask = xp.asarray([[name.startswith(side+"_") and any(kind in name for kind in kinds) for name in motor_names]
        for side, kinds in (("left", ("shoulder", "elbow", "wrist")), ("right", ("shoulder", "elbow", "wrist")),
                            ("left", ("hip", "knee", "ankle")), ("right", ("hip", "knee", "ankle")))])
    mask = xp.any(selected[..., :, None] & mask, axis=-2)
    request = xp.where((valid & motion)[..., None] & mask,
        xp.clip(2.*(target-reference)/(reference_tau_s*action_scale), -1., 1.), 0.)
    target = xp.where((valid & motion)[..., None], target, reference)
    braked = ContactTaskReference(request, target, xp.broadcast_to(root, shape+(3,)),
        xp.broadcast_to(rotation, shape+(3, 3)), valid, xp.where(valid, xp.where(motion, fractions[best], 1.), 0.),
        xp.where(motion[..., None], position, source))
    enabled = (brake > .5) | ~xp.isfinite(brake)
    return ContactTaskReference(*(xp.where(enabled.reshape(shape+(1,)*(xp.ndim(a)-len(shape))), a, b)
        for a, b in zip(braked, following)))


def positive_action(arrays, feedback, *, xp=np):
    """Fraction-v1 preparation plus comparator-only reference braking.

    Owners persist ``positive_brake_ready`` only after actual full-END feasibility,
    stable required supports and >=.5s source readiness. It is not an observation,
    actor constraint, teacher label or replacement for ongoing departure checks.
    After braking, requested force feedback governs support without changing the
    witnessed body preparation or the original live departure gates.
    """
    action = following_positive_action(dict(arrays, positive_controller_codes=xp.zeros_like(arrays["moving_codes"])), feedback, xp=xp)
    moving = xp.asarray(arrays["moving_codes"])
    ready = xp.asarray(feedback.get("positive_brake_ready", xp.zeros_like(moving, dtype=bool)))
    enabled = ready & (moving >= 0)
    measured = following_positive_action(arrays, feedback, xp=xp)
    support = xp.where(enabled & (xp.asarray(arrays.get("positive_controller_codes", 1)) == 1), measured[..., 7], action[..., 7])
    active = xp.concatenate((xp.where(enabled[..., None], 0., action[..., :4]), action[..., 4:7], support[..., None], action[..., 8:9],
        enabled[..., None].astype(action.dtype), action[..., 10:]), axis=-1)
    return active
