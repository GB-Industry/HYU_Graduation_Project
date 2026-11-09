"""Pure resting posture coordinates -> bounded motor-reference requests.

No engine, IK optimizer, state writes, or force commands. Virtual root coordinates
are geometry metadata only. Pass numpy or jax.numpy as xp; joint names determine
motor order, and the caller retains its ordinary reference integrator and gates.
"""
import math
from numbers import Real
from typing import NamedTuple

import numpy as np

POSTURE2_VERSION = "resting_posture2_mapper_v1"
POSTURE2_DEFAULTS = dict(posture_height_range_m=.06, posture_elbow_range_rad=.20, posture_reference_tau_s=.5)
POSTURE2_GEOMETRY = dict(upper_arm_m=.31, forearm_m=.27, thigh_m=.42, shin_m=.4,
    shin_y_offset_m=.02, hip_half_width_m=.1275, hip_drop_m=.049, shoulder_height_m=.4145,
    hand_tip_y_m=.04, foot_site_y_m=.09, foot_site_z_m=-.025)
POSTURE2_FRACTIONS = (1., .5, .25, .125, .0625)
POSTURE2_MOTOR_NAMES = ("waist_yaw", "waist_pitch", "waist_roll", *(
    side+"_"+joint for side in ("left", "right") for joint in
    ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")), *(
    side+"_"+joint for side in ("left", "right") for joint in
    ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")))


class PostureReference(NamedTuple):
    motor_requests: object
    target_reference: object
    virtual_root_position: object
    desired_height_m: object
    desired_elbow_rad: object
    selected_elbow_rad: object
    valid_fraction: object
    projected: object
    valid: object


def posture2_requests(initial_qpos, reference, action, hand_points, foot_points, foot_rotations,
                      ranges, motor_names, pelvis_goal_z, *, action_scale=.25,
                      posture_height_range_m=.06, posture_elbow_range_rad=.20,
                      posture_reference_tau_s=.5, xp=np):
    """Return PostureReference, with [batch...,25] pre-action-scale motor requests.

    initial_qpos is [batch...,32], reference [batch...,25], action [...,2|26].
    Cold hand/foot END points are [...,2,3], shoe rotations [...,2,3,3]; limb
    pairs are left/right. Compiled ranges are [25,2], in motor_names order.
    Fixed-yaw sagittal geometry uses the baseline rig dimensions above. The
    candidate virtual root is never a requested physical root pose. This is not
    collision, transition, force, or support certification.

    Search interpolates HEIGHT/ELBOW goals from the initial coordinates, not
    individual joint coordinates. Fraction zero is the exact bank reference.
    Exactly zero policy action instead holds the existing reference via zero
    motor requests, including after an earlier nonzero action.
    """
    for name, value, low, high in (("action_scale", action_scale, .1, 1.),
            ("height_range", posture_height_range_m, 0., .15),
            ("elbow_range", posture_elbow_range_rad, 0., .5),
            ("reference_tau", posture_reference_tau_s, .05, 5.)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not low <= value <= high or value <= 0.:
            raise ValueError("Invalid static posture2 parameter: " + name)
    if len(motor_names) != 25 or set(motor_names) != set(POSTURE2_MOTOR_NAMES):
        raise ValueError("posture2 requires the original 25 named motors")
    reference, initial_qpos, action = xp.asarray(reference), xp.asarray(initial_qpos), xp.asarray(action)
    if reference.shape[-1:] != (25,) or initial_qpos.shape[-1:] != (32,) or action.ndim < 1 or action.shape[-1] not in (2, 26):
        raise ValueError("Require reference [...,25], initial_qpos [...,32] and action [...,2|26]")
    dtype = xp.result_type(reference, initial_qpos, xp.float32)
    reference, q0 = reference.astype(dtype), initial_qpos.astype(dtype)
    shape = reference.shape[:-1]
    q0 = xp.broadcast_to(q0, (*shape, 32))
    hands = xp.broadcast_to(xp.asarray(hand_points, dtype=dtype), (*shape, 2, 3))
    feet = xp.broadcast_to(xp.asarray(foot_points, dtype=dtype), (*shape, 2, 3))
    rotation = xp.broadcast_to(xp.asarray(foot_rotations, dtype=dtype), (*shape, 2, 3, 3))
    ranges = xp.asarray(ranges, dtype=dtype)
    if ranges.shape != (25, 2):
        raise ValueError("Require compiled motor ranges [25,2]")
    indices = {name: i for i, name in enumerate(motor_names)}
    g = POSTURE2_GEOMETRY
    u, f, thigh = g["upper_arm_m"], g["forearm_m"], g["thigh_m"]
    raw = xp.broadcast_to(action[..., :2], (*shape, 2))
    finite_action = xp.all(xp.isfinite(raw), axis=-1)
    bounded = xp.clip(xp.nan_to_num(raw, nan=0., posinf=0., neginf=0.), -1., 1.)
    zero = finite_action & xp.all(raw == 0., axis=-1)
    elbow0 = (q0[..., 7+indices["left_elbow"]]+q0[..., 7+indices["right_elbow"]])/2.
    z0 = q0[..., 2]
    goal = xp.broadcast_to(xp.asarray(pelvis_goal_z, dtype=dtype), shape)
    desired_z = xp.clip(z0+posture_height_range_m*bounded[..., 0], goal-.005, z0+.02)
    desired_elbow = xp.clip(elbow0+posture_elbow_range_rad*bounded[..., 1], .15, .75)
    w, x, y, z = (q0[..., k] for k in range(3, 7))
    psi = xp.arctan2(2.*(w*z+x*y), 1.-2.*(y*y+z*z))
    cp, sp = xp.cos(psi), xp.sin(psi)
    wrist = xp.mean(hands, axis=-2)-xp.asarray([0., g["hand_tip_y_m"], 0.], dtype=dtype)
    ankle = feet-xp.einsum("...fij,j->...fi", rotation, xp.asarray([0., g["foot_site_y_m"], g["foot_site_z_m"]], dtype=dtype))
    theta = xp.arctan2(rotation[..., 2, 1], rotation[..., 1, 1])
    shin = xp.sqrt(xp.asarray(g["shin_m"]**2+g["shin_y_offset_m"]**2, dtype=dtype))
    shin_delta = xp.arctan2(xp.asarray(g["shin_y_offset_m"], dtype=dtype), xp.asarray(g["shin_m"], dtype=dtype))
    geometry_finite = (xp.all(xp.isfinite(hands), axis=(-2, -1)) & xp.all(xp.isfinite(feet), axis=(-2, -1))
        & xp.all(xp.isfinite(rotation), axis=(-3, -2, -1)) & xp.isfinite(goal) & (goal-.005 <= z0+.02))
    selected_ref, selected_root, selected_elbow = q0[..., 7:], q0[..., :3], elbow0
    fraction, found = xp.zeros_like(z0), xp.zeros_like(z0, dtype=bool)
    for alpha in POSTURE2_FRACTIONS:
        height = z0+alpha*(desired_z-z0)
        elbow = elbow0+alpha*(desired_elbow-elbow0)
        dz = wrist[..., 2]-(height+g["shoulder_height_m"])
        arm_r2 = u*u+f*f+2.*u*f*xp.cos(elbow)-dz*dz
        dy = xp.sqrt(xp.maximum(arm_r2, 0.))
        root_y = wrist[..., 1]-dy
        pitch = xp.arctan2(dy, -dz)-xp.arctan2(f*xp.sin(elbow), u+f*xp.cos(elbow))
        values = dict(waist_yaw=-psi, waist_pitch=xp.zeros_like(z0), waist_roll=xp.zeros_like(z0))
        valid = geometry_finite & (arm_r2 >= 0.)
        for side, sign, foot in (("left", -1., 0), ("right", 1., 1)):
            values.update({side+"_"+name: value for name, value in (
                ("shoulder_pitch", pitch), ("shoulder_roll", xp.zeros_like(z0)),
                ("shoulder_yaw", xp.zeros_like(z0)), ("elbow", elbow),
                ("wrist", xp.pi/2.-pitch-elbow))})
            leg_y = ankle[..., foot, 1]-(root_y+sign*g["hip_half_width_m"]*sp)
            leg_z = ankle[..., foot, 2]-(height-g["hip_drop_m"])
            cosine = (leg_y*leg_y+leg_z*leg_z-thigh*thigh-shin*shin)/(2.*thigh*shin)
            gamma = xp.arccos(xp.clip(cosine, -1., 1.))
            knee = gamma+shin_delta
            hip = xp.arctan2(leg_y, -leg_z)+xp.arctan2(shin*xp.sin(gamma), thigh+shin*xp.cos(gamma))
            roll_sine = -sp*xp.sin(hip)
            values.update({side+"_"+name: value for name, value in (
                ("hip_pitch", xp.arctan2(cp*xp.sin(hip), xp.cos(hip))),
                ("hip_roll", xp.arcsin(xp.clip(roll_sine, -1., 1.))),
                ("hip_yaw", xp.arctan2(-sp*xp.cos(hip), cp)), ("knee", knee),
                ("ankle_pitch", knee-hip+theta[..., foot]), ("ankle_roll", xp.zeros_like(z0)))})
            valid &= (xp.abs(cosine) <= 1.) & (xp.abs(roll_sine) <= 1.)
        candidate = xp.stack([values[name] for name in motor_names], axis=-1)
        root = xp.stack((q0[..., 0], root_y, height), axis=-1)
        valid &= (xp.all(xp.isfinite(candidate), axis=-1) & xp.all(xp.isfinite(root), axis=-1)
            & xp.all((candidate >= ranges[..., 0]) & (candidate <= ranges[..., 1]), axis=-1))
        take = valid & ~found
        selected_ref = xp.where(take[..., None], candidate, selected_ref)
        selected_root = xp.where(take[..., None], root, selected_root)
        selected_elbow = xp.where(take, elbow, selected_elbow)
        fraction = xp.where(take, alpha, fraction)
        found |= valid
    bank_valid = (xp.all(xp.isfinite(q0), axis=-1)
        & xp.all((q0[..., 7:] >= ranges[..., 0]) & (q0[..., 7:] <= ranges[..., 1]), axis=-1))
    valid = finite_action & bank_valid & xp.isfinite(goal) & xp.all(xp.isfinite(reference), axis=-1)
    selected_ref = xp.where(zero[..., None], reference, selected_ref)
    selected_root = xp.where(zero[..., None], q0[..., :3], selected_root)
    selected_elbow = xp.where(zero, elbow0, selected_elbow)
    fraction = xp.where(zero, 1., fraction)
    rate = (selected_ref-reference)/posture_reference_tau_s
    requests = xp.clip(2.*rate/action_scale, -1., 1.)
    requests = xp.where((valid & ~zero)[..., None], requests, 0.)
    return PostureReference(requests, selected_ref, selected_root,
        xp.where(xp.isfinite(desired_z), desired_z, z0), desired_elbow, selected_elbow,
        fraction, ~zero & (fraction < 1.), valid)
