"""Independent geometry/measurement comparator, never a teacher or task predicate.

The 26-wide carrier has nine active task-space rates, not named motor targets.
NumPy and JAX use the same feedback contract; no elapsed-time motion script.
"""
import numpy as np


POSITIVE_CONTROL_VERSION = "contact_task_positive_control_v3"


def positive_action(arrays, feedback, *, xp=np):
    """Return (...,26), using actual END geometry and conservative release gates.

    Loads/ratios and support validity supplied by the caller must conservatively
    include both applied and endpoint epochs. ``released`` is measured strict
    separation, not an open-grip command. Rest uses only the task's declared root
    region, never a foot target. Support-center body proposals are this independent
    comparator's candidates, not actor constraints, reward rules or skill proof.
    Controller codes select fraction_v1/0 or force_feedback_v3/1 (default) only
    for this independent comparator, never BC/teacher labels or qualification.
    Prepare/unload diagnostic codes mask only this reference action: none/0
    zeros all 26, body_only/1 keeps XYZ, support_only/2 keeps support channel 7,
    combined/3 (also the context default) is unchanged. Every measurement gate
    still applies. XYZ is a virtual-body proposal; the real root is unactuated.
    A zero carrier still leaves downstream impedance/allocation active, not passive.
    """
    moving = xp.asarray(arrays["moving_codes"])
    fraction_v1 = xp.asarray(arrays.get("positive_controller_codes", 1)) == 0
    required_feedback = ("commands", "cold_root_position", "root_position", "reference_rate_max",
        "selected_load_N", "selected_load_ratio", "required_support_valid", "stable", "source_window_s",
        "released", "landed", "selected_attached", "target_distance", "task_window_s", "moving_limb_points")
    if any(key not in feedback for key in required_feedback):
        return xp.zeros(moving.shape+(26,), dtype=xp.float32)
    boolean_feedback = ("required_support_valid", "stable", "released", "landed", "selected_attached")
    if any(xp.asarray(feedback[key]).dtype.kind != "b" for key in boolean_feedback):
        return xp.zeros(moving.shape+(26,), dtype=xp.float32)
    if "target_reference_feasible" in feedback and xp.asarray(feedback["target_reference_feasible"]).dtype.kind != "b":
        return xp.zeros(moving.shape+(26,), dtype=xp.float32)
    command = xp.asarray(feedback["commands"])
    if command.shape[-1:] != (9,):
        raise ValueError("Positive control requires nine task-space commands")
    op = xp.asarray(arrays["operation_codes"])
    rest, hand, foot = moving < 0, (moving >= 0) & (moving < 2), moving >= 2
    transfer, release = op == 4, op == 3
    cold = xp.asarray(feedback["cold_root_position"])
    root = xp.asarray(feedback["root_position"])
    target, source = (xp.asarray(arrays[k]) for k in ("target_positions", "source_positions"))
    points = xp.asarray(feedback["moving_limb_points"])
    selected = moving[..., None] == xp.arange(4)
    remaining_feet = (xp.arange(4) >= 2) & ~selected
    support_x = xp.sum(xp.where(remaining_feet, points[..., 0], 0.), axis=-1) / xp.maximum(
        xp.sum(remaining_feet, axis=-1), 1)
    ratio = xp.asarray(feedback["selected_load_ratio"])
    load = xp.asarray(feedback["selected_load_N"])
    required = xp.asarray(feedback["required_support_valid"]) == 1
    feasible = xp.asarray(feedback.get("target_reference_feasible", xp.zeros_like(moving, dtype=bool))) == 1
    rate = xp.asarray(feedback["reference_rate_max"])
    ready = required & xp.isfinite(rate) & (rate <= .03)
    low = ((xp.isfinite(load) & (load >= 0.) & (load <= 20.))
        | (xp.isfinite(ratio) & (ratio >= 0.) & (ratio <= .2)))
    released, landed, attached = (xp.asarray(feedback[k]) == 1 for k in
        ("released", "landed", "selected_attached"))
    source_window = xp.asarray(feedback["source_window_s"])
    stable = xp.asarray(feedback["stable"]) == 1
    distance = xp.asarray(feedback["target_distance"])
    task_window = xp.asarray(feedback["task_window_s"])
    target_delta = target - source
    x = xp.where(hand, xp.where(fraction_v1,
        xp.clip(target_delta[..., 0]*.25, -.035, .035),
        xp.clip(target_delta[..., 0]*.15, -.02, .02)), 0.)
    needs_shift = foot & ~landed & (((op == 2) & (~xp.isfinite(ratio) | (ratio > arrays["desired_force_ratios"])))
        | ((release | transfer) & ~low))
    x = xp.where(foot, xp.where(needs_shift,
        xp.where(fraction_v1, xp.clip(support_x-cold[..., 0], -.035, .035),
            xp.clip(support_x-cold[..., 0], -.08, .08)), command[..., 0]), x)
    z = xp.where(fraction_v1,
        xp.where(hand, xp.clip(target_delta[..., 2], .04, .06), xp.where(foot, .03, 0.)),
        xp.where(hand, xp.clip(target_delta[..., 2]*.5, -.03, .03), 0.))
    desired_root = xp.stack((x, xp.where(hand & fraction_v1, .015, 0.), z), axis=-1)
    center, sizes = (xp.asarray(arrays[key]) for key in ("root_region_centers", "root_region_sizes"))
    region = xp.asarray(arrays["root_region_required"]) == 1
    region_valid = xp.all(xp.isfinite(center) & xp.isfinite(sizes) & (sizes > 0.), axis=-1)
    rest_delta = xp.where((region & region_valid)[..., None],
        xp.clip(center-cold, xp.asarray([-.08, -.04, -.06]), xp.asarray([.08, .04, .06])), 0.)
    desired_root = xp.where(rest[..., None], rest_delta, desired_root)
    root_error = cold + desired_root - root
    root_rates = xp.clip(root_error/xp.asarray([.025, .015, .02]), -1., 1.)
    # Commands integrate a virtual root; both measured and command errors must
    # agree before increasing its offset, preventing runaway on tracking failure.
    root_rates = xp.where(xp.abs(desired_root-command[..., :3]) > .001, root_rates, 0.)
    zeros = xp.zeros_like(moving, dtype=xp.float32)
    progress = zeros
    normal = zeros
    grip = zeros
    can_depart = ready & stable & feasible & xp.isfinite(source_window) & (source_window >= .5) & low
    # Preload the reference while the real grasp remains attached. Opening grip
    # later starts the unchanged physical separation deadline, not this preload.
    hand_departure = hand & (release | transfer) & attached & can_depart & ~landed
    grip = xp.where(hand_departure & (command[..., 5] >= .005), -1., grip)
    clearing = ((release | transfer) & ready & stable & xp.where(hand, ~attached, (low | released) & feasible)) | hand_departure
    clearance = xp.where(foot, .02, .015)
    normal = xp.where(clearing & ~landed, xp.clip((clearance-command[..., 5])/.015, -1., 1.), normal)
    near = xp.isfinite(distance) & (distance <= xp.maximum(arrays["target_tolerances"], .012))
    # Progress is forbidden until actual physical separation. Retraction is
    # driven by proximity/progress, not a clock or commanded contact transition.
    advance = transfer & released & required & feasible & ~landed & (
        (command[..., 5] >= clearance-.002) | (command[..., 4] >= .97) | near)
    progress = xp.where(advance, xp.clip((1.-command[..., 4])/.35, 0., 1.), progress)
    touchdown = transfer & released & ((command[..., 4] >= .97) | near)
    normal = xp.where(touchdown | landed, xp.clip(-command[..., 5]/.015, -1., 1.), normal)
    grip = xp.where(hand & transfer & released & required & feasible & near & (command[..., 5] <= .003), 1., grip)
    offload = (ready & stable & feasible & xp.isfinite(source_window) & (source_window >= .5)
        & xp.isfinite(ratio) & (ratio >= 0.) & ~rest & ~landed & ((op == 2) | release | transfer))
    target_ratio = xp.where(op == 2, xp.maximum(arrays["desired_force_ratios"]-.02, 0.), .1)
    ratio_error = ratio-target_ratio
    # Positive action lowers the integrated fraction; negative restores over-unloading.
    support = xp.where(offload & (xp.abs(ratio_error) > .01), xp.clip(2.*ratio_error, -.15, .25), zeros)
    measured_load = (xp.isfinite(load) & (load >= 0.)) | (xp.isfinite(ratio) & (ratio >= 0.))
    fraction_offload = ready & measured_load & ~rest & ~landed & ((op == 2) | release | transfer)
    fraction = xp.where(op == 2, arrays["desired_force_ratios"], 0.)
    support = xp.where(fraction_v1,
        xp.where(fraction_offload, xp.clip((command[..., 7]-fraction)/.5, 0., 1.), zeros), support)
    support = xp.where(landed, xp.clip((command[..., 7]-1.)/.5, -1., 0.), support)
    active = xp.concatenate((root_rates, zeros[..., None], progress[..., None], normal[..., None],
        zeros[..., None], support[..., None], grip[..., None]), axis=-1)
    measured_finite = (xp.all(xp.isfinite(command), axis=-1) & xp.all(xp.isfinite(root), axis=-1)
        & xp.all(xp.isfinite(cold), axis=-1) & xp.isfinite(task_window)
        & xp.isfinite(rate) & xp.isfinite(source_window) & xp.isfinite(distance)
        & xp.all(xp.isfinite(points), axis=(-2, -1))
        & xp.all(xp.isfinite(target) & xp.isfinite(source), axis=-1)
        & (~(rest & region) | region_valid))
    active = xp.where(measured_finite[..., None], xp.clip(xp.nan_to_num(active), -1., 1.), 0.)
    ablation = xp.asarray(arrays["positive_control_ablation_codes"])[..., None]
    diagnostic = (~rest & ((op == 1) | (op == 2)))[..., None]
    channels = xp.arange(9)
    keep = (~diagnostic | (ablation == 3) | ((ablation == 1) & (channels < 3))
        | ((ablation == 2) & (channels == 7)))
    active = xp.where(keep, active, 0.)
    return xp.concatenate((active, xp.zeros(command.shape[:-1]+(17,), dtype=xp.float32)), axis=-1).astype(xp.float32)
