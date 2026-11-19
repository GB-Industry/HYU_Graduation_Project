"""Pure reward units contract; scaling never changes physical task decisions."""
import math

SCALE = .01


def raw_spec():
    return dict(id="contact_task_reward_v2", failure_cost=100., effort_penalty=False,
        event_mode=dict(context="completion_mode=event", terminal_success_bonus=20.,
            time_cost_per_s=.5, living_ready_goal_qualified_reward=False,
            force_reach_geometry_progress="unchanged"),
        root_region_progress_per_m=10., reach_progress_per_m=30.,
        geometry_progress="previous_measured_distance_minus_current_initialized_at_reset",
        reach_geometry="actual_joint_xanchor_to_target_wrist_or_foot_END_necessary_lengths_only_not_success",
        hand_reach_interval_m=[.04, .58],
        foot_outer_reach_m=.42+math.hypot(.4, .02)+math.hypot(.09, .025))


def scaled_spec():
    return dict(id="contact_task_reward_v3", base_reward_spec=raw_spec(),
        reward_scale=SCALE, applies_to="training_and_evaluation")


def spec(controller, adopted):
    return scaled_spec() if adopted and controller in ("task_space_stance", "task_space_target", "task_space_reach") else raw_spec()
