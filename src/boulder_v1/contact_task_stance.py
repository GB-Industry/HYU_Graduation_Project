"""Opt-in bounded virtual-body tracking plus motor-only sole impedance."""
from copy import deepcopy

import numpy as np

from .contact_task_brake import positive_action as brake_positive_action
from .contact_task_brake import brake_requests
from .contact_task_posture import contact_task_requests

ABI = "contact_task_stance_motor_v2"
MODE = "task_space_stance"
TARGET_MODE = "task_space_target"
TARGET_ABI = "contact_task_target_motor_v1"
REACH_MODE = "task_space_reach"
REACH_ABI = "contact_task_reach_motor_v1"
MODES = (MODE, TARGET_MODE, REACH_MODE)
SOLE_KP_N_M, SOLE_KD_NS_M, SOLE_FORCE_LIMIT_N = 400., 40., 20.
SOLE_KR_NM_RAD, SOLE_DR_NMS_RAD, SOLE_MOMENT_LIMIT_NM = 10., 1., 5.


def controller_contract(base_descriptor, mode=MODE):
    """Preserve original limits; feedback never freezes virtual-goal tracking."""
    if mode not in MODES:
        raise ValueError("Unknown stance controller mode: " + str(mode))
    descriptor = deepcopy(base_descriptor)
    for key in ("reference_brake_channel", "reference_brake_threshold", "reference_brake_semantics"):
        descriptor.pop(key, None)
    descriptor = dict(descriptor, mode=MODE, id="contact_task_controller_stance_v2",
        stance_reference="bounded_virtual_body_goal_with_source_END_frames",
        stance_feedback_channel=9, stance_feedback_threshold=.5,
        stance_feedback_semantics="sole_impedance_on_actual_loaded_support_feet",
        allocation_points="actual_admissible_contact_geometric_center",
        allocation_points_scope="task_only_preparation_retains_original_COP",
        sole_impedance=dict(position_stiffness_N_m=SOLE_KP_N_M, linear_damping_Ns_m=SOLE_KD_NS_M,
            force_component_limit_N=SOLE_FORCE_LIMIT_N, rotation_stiffness_Nm_rad=SOLE_KR_NM_RAD,
            angular_damping_Nms_rad=SOLE_DR_NMS_RAD, moment_component_limit_Nm=SOLE_MOMENT_LIMIT_NM,
            rotation_error="vee((R_desired_R_actual_T-R_actual_R_desired_T)/2)_world",
            activation="task_only_raw_channel_9_gt_0.5_actual_valid_loaded_feet_excluding_selected_moving_foot",
            authority="Jv_T_F_plus_Jr_T_M_actuated_motors_only_original_total_motor_clamp"))
    if mode in (TARGET_MODE, REACH_MODE):
        descriptor.update(mode=mode, id="contact_task_controller_target_v1",
            support_target=dict(channel=7, semantics="absolute_support_fraction_target",
                mapping="f_star=(1-a7)/2", raw_zero_target=.5, raw_zero_is_hold=False,
                integration="previous_fraction+clip(f_star-previous_fraction,-0.5*dt,0.5*dt)",
                slew_limit_per_s=.5, bounds=[0., 1.], rest_fraction=1.,
                 actor_eligibility_mask=False, pretraining_baseline_evaluation_required=True))
    if mode == REACH_MODE:
        descriptor.update(id="contact_task_controller_reach20_v1", task_budget_s=20.,
            selected_arm_reference="measured_root_full_SO3_IK_for_nonzero_selected_geometry_commands",
            remaining_reference="unchanged_bounded_virtual_body_goal",
            selected_arm_reference_tau_s=.25,
            reach_positive="measured_separation_and_5mm_gap_then_bounded_rates_no_clock",
            reach_authority="original_motor_rate_acceleration_ROM_and_capture_guards")
    return descriptor


def integrate_support_target(fraction, action, dt, *, xp=np):
    """Absolute target with symmetric slew; raw zero means .5, never hold."""
    fraction, action = xp.asarray(fraction), xp.asarray(action)
    target = (1.-xp.clip(action, -1., 1.))/2.
    return xp.clip(fraction+xp.clip(target-fraction, -.5*dt, .5*dt), 0., 1.)


def positive_action(arrays, feedback, *, mode=MODE, xp=np):
    """Independent brake preparation/grip gates, with explicit target encoding."""
    action = brake_positive_action(arrays, feedback, xp=xp)
    if mode == MODE:
        return action
    if mode not in (TARGET_MODE, REACH_MODE):
        raise ValueError("Unknown stance controller mode: " + str(mode))
    moving, op = (xp.asarray(arrays[k]) for k in ("moving_codes", "operation_codes"))
    command = xp.asarray(feedback.get("commands", xp.zeros(moving.shape+(9,))))
    current = command[..., 7]
    required = ("required_support_valid", "stable", "target_reference_feasible")
    ready = xp.ones_like(moving, dtype=bool)
    for key in required:
        value = xp.asarray(feedback.get(key, xp.zeros_like(moving, dtype=bool)))
        ready &= value if value.dtype.kind == "b" else False
    landed = xp.asarray(feedback.get("landed", xp.zeros_like(moving, dtype=bool)))
    if landed.dtype.kind != "b":
        ready &= False
        landed = xp.zeros_like(moving, dtype=bool)
    rate = xp.asarray(feedback.get("reference_rate_max", xp.full_like(current, xp.inf)))
    window = xp.asarray(feedback.get("source_window_s", xp.zeros_like(current)))
    latch = xp.asarray(feedback.get("positive_brake_ready", xp.zeros_like(moving, dtype=bool)))
    witnessed = (latch if latch.dtype.kind == "b" else False) | (xp.isfinite(window) & (window >= .5))
    ready &= witnessed & xp.isfinite(rate) & (rate <= .03) & xp.isfinite(current)
    desired = xp.where(op == 2, arrays["desired_force_ratios"], 0.)
    offload = ready & ~landed & (moving >= 0) & ((op == 2) | (op == 3) | (op == 4))
    target = xp.where(offload, desired, current)
    target = xp.where(ready & landed, 1., target)
    target = xp.where(moving < 0, 1., target)
    target = xp.where(xp.isfinite(target), target, 1.)
    support = 1.-2.*xp.clip(target, 0., 1.)
    action = xp.concatenate((action[..., :7], support[..., None], action[..., 8:]), axis=-1)
    if mode == REACH_MODE:
        booleans = ("released", "landed", "required_support_valid", "stable", "target_reference_feasible")
        if any(k not in feedback or xp.asarray(feedback[k]).dtype.kind != "b" for k in booleans):
            return xp.zeros_like(action)
        # Comparator only. A command is never evidence of physical separation.
        released = xp.asarray(feedback.get("released", xp.zeros_like(moving, dtype=bool)))
        gap = xp.asarray(feedback.get("selected_source_gap_m", xp.full_like(current, xp.nan)))
        distance = xp.asarray(feedback.get("target_distance", xp.full_like(current, xp.nan)))
        safe = ((moving >= 0) & (moving < 2) & (op == 4) & ~landed
            & released & (released.dtype.kind == "b") & xp.isfinite(gap) & (gap >= .005)
            & xp.asarray(feedback["required_support_valid"]) & xp.asarray(feedback["stable"])
            & xp.asarray(feedback["target_reference_feasible"]))
        retract = (command[..., 4] >= .995) | (xp.isfinite(distance) & (distance <= .006))
        progress = xp.where(safe & (command[..., 4] < 1.), 1., 0.)
        normal = xp.where(retract, xp.where(command[..., 5] > 0., -1., 0.),
            xp.where(command[..., 5] < .008, 1., 0.))
        # Once transit has begun, preserve it while retracting below the 5mm
        # clearance gate. Ongoing physical support/collision guards still own it.
        transit = safe | ((command[..., 4] > 0.) & released & ~landed & (op == 4)
            & (moving >= 0) & (moving < 2) & xp.asarray(feedback["required_support_valid"])
            & xp.asarray(feedback["stable"]) & xp.asarray(feedback["target_reference_feasible"]))
        near = xp.isfinite(distance) & (distance <= xp.maximum(arrays["target_tolerances"], .012))
        grip = xp.where(transit & near & (command[..., 5] <= .003), 1., action[..., 8])
        hand_transfer = (moving >= 0) & (moving < 2) & (op == 4)
        progress = xp.where(hand_transfer, xp.where(transit, progress, 0.), action[..., 4])
        action = xp.concatenate((action[..., :4], progress[..., None],
            xp.where(transit, normal, action[..., 5])[..., None], action[..., 6:8], grip[..., None], action[..., 9:]), axis=-1)
    return action


def support_wrench(position, source_position, rotation, source_rotation, linear_velocity, angular_velocity,
                   enabled, *, xp=np):
    """Bounded sole impedance request (F, M), both world-frame [...,3].

    Position/linear velocity use the actual foot END point; rotation is the full
    actual shoe SO(3). Desired frames are the cold source END/shoe frames. The
    world skew error is sin(angle)*axis, not a yaw-only or normalized root error.
    Forces/moments are componentwise clipped at 20 N / 5 Nm. Disabled entries
    are exactly zero, even for unavailable/nonfinite geometry; enabled invalid
    data remains nonfinite for the owner's existing physical failure checks.

    This is only a virtual impedance request. Owners apply Jv.T F + Jr.T M to
    actuated motors before their ORIGINAL total torque clamp, never to root
    DOFs, qfrc_applied, xfrc_applied or contact reactions. No input is mutated.
    """
    position, source_position, rotation, source_rotation, linear_velocity, angular_velocity = (
        xp.asarray(v) for v in (position, source_position, rotation, source_rotation, linear_velocity, angular_velocity))
    for value, tail in ((position, (3,)), (source_position, (3,)), (rotation, (3, 3)),
            (source_rotation, (3, 3)), (linear_velocity, (3,)), (angular_velocity, (3,))):
        if value.shape[-len(tail):] != tail:
            raise ValueError("Require END positions/velocities [...,3] and shoe SO(3) [...,3,3]")
    relative = source_rotation @ xp.swapaxes(rotation, -1, -2)
    error = .5*xp.stack((relative[..., 2, 1]-relative[..., 1, 2],
        relative[..., 0, 2]-relative[..., 2, 0], relative[..., 1, 0]-relative[..., 0, 1]), axis=-1)
    force = xp.clip(SOLE_KP_N_M*(source_position-position)-SOLE_KD_NS_M*linear_velocity,
        -SOLE_FORCE_LIMIT_N, SOLE_FORCE_LIMIT_N)
    moment = xp.clip(SOLE_KR_NM_RAD*error-SOLE_DR_NMS_RAD*angular_velocity,
        -SOLE_MOMENT_LIMIT_NM, SOLE_MOMENT_LIMIT_NM)
    enabled = xp.asarray(enabled, dtype=bool)[..., None]
    return xp.where(enabled, force, 0.), xp.where(enabled, moment, 0.)


def initializer_contract(old_contracts, mode=MODE):
    """Explicit ten-active/26-carrier contract; observations and physics unchanged."""
    result = deepcopy(old_contracts)
    result["action"] = dict(id=REACH_ABI if mode == REACH_MODE else TARGET_ABI if mode == TARGET_MODE else ABI, interface=mode, size=26, active_actions=10,
        environment_size=10, inactive_carrier="exact_zero")
    result["environment"]["controller"] = controller_contract(result["environment"]["controller"], mode)
    return result


def stance_requests(initial_qpos, reference, command, moving,
                    source_hand_points, source_hand_normals, source_foot_points, source_foot_rotations,
                    target_position, target_normal, target_rotation, ranges, motor_names, *,
                    root_position, root_rotation, brake, reference_tau_s=1.5, action_scale=.25, xp=np):
    """All 25 requests always converge toward the original bounded virtual goal.

    Exactly contact_task_requests geometry, limits, backtracking and result ABI,
    independent of channel 9. The integrated cold-relative XYZ/yaw body goal,
    cold source END frames and selected interpolation remain authoritative for
    references after bracing. Stopping body-command integration does NOT freeze
    lagged references or replace the desired body pose with measured drift.

    root_position, root_rotation and brake retain the shared dispatch signature
    but do not participate in this geometric map. Owners validate actual state
    and raw actions independently and use raw channel 9 > .5 ONLY to enable
    bounded sole impedance through actual loaded support feet's motor Jacobians.
    Original .25 scale, 1.5s tau, .5 rad/s and 2 rad/s^2 integrator limits remain
    unchanged (effective hinge authority .125 rad/s). Geometry/ROM validity is
    not contact, path, readiness or physical root-control certification.
    """
    return contact_task_requests(initial_qpos, reference, command, moving,
        source_hand_points, source_hand_normals, source_foot_points, source_foot_rotations,
        target_position, target_normal, target_rotation, ranges, motor_names,
        reference_tau_s=reference_tau_s, action_scale=action_scale, xp=xp)


def reach_requests(initial_qpos, reference, command, moving,
                   source_hand_points, source_hand_normals, source_foot_points, source_foot_rotations,
                   target_position, target_normal, target_rotation, ranges, motor_names, *,
                   root_position, root_rotation, brake, reference_tau_s=1.5, action_scale=.25, xp=np):
    """Selected arm at measured root; every other motor retains stance-v2 math.

    Uses the existing full-END/ROM/backtracking solver, not a root correction or
    contact shortcut. Zero selected commands and moving feet remain exact stance.
    Both geometric candidates must be valid; motor owners retain their original
    rate, acceleration and torque clamps. Channel 9 still controls sole impedance.
    """
    args = (initial_qpos, reference, command, moving, source_hand_points, source_hand_normals,
        source_foot_points, source_foot_rotations, target_position, target_normal, target_rotation, ranges, motor_names)
    options = dict(root_position=root_position, root_rotation=root_rotation, brake=brake,
        reference_tau_s=reference_tau_s, action_scale=action_scale, xp=xp)
    stance = stance_requests(*args, **options)
    measured = brake_requests(*args, **dict(options, brake=xp.ones_like(xp.asarray(moving))))
    moving, command = xp.asarray(moving), xp.asarray(command)
    active = (moving >= 0) & (moving < 2) & xp.any(command[..., 4:7] != 0., axis=-1)
    mask = xp.asarray([[name.startswith(side+"_") and any(k in name for k in ("shoulder", "elbow", "wrist"))
        for name in motor_names] for side in ("left", "right")])
    selected = xp.any((moving[..., None] == xp.arange(2))[..., :, None] & mask, axis=-2) & active[..., None]
    valid = stance.valid & (~active | measured.valid)
    selected_request = xp.clip(2.*(measured.target_reference-xp.asarray(reference))/(.25*action_scale), -1., 1.)
    requests = xp.where(selected, selected_request, stance.motor_requests)
    target = xp.where(selected, measured.target_reference, stance.target_reference)
    return type(stance)(xp.where(valid[..., None], requests, 0.),
        xp.where(valid[..., None], target, reference), stance.virtual_root_position, stance.virtual_root_rotation,
        valid, xp.where(valid, xp.where(active, xp.minimum(stance.valid_fraction, measured.valid_fraction), stance.valid_fraction), 0.),
        xp.where(active[..., None], measured.selected_target_position, stance.selected_target_position))
