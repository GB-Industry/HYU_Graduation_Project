"""Absolute supportward task goals on the unchanged frozen-v2 physical controller."""
import jax
import jax.numpy as jp

from .bilateral_features import goal_lateral_sign
from .gpu_bilateral_shift_env_v2 import GpuBilateralShiftEnv as FrozenV2
from .gpu_weight_shift_env import GpuWeightShiftEnv


ABI = "boulder_gpu_bilateral_goal_motor_v3"
CONTROLLER_VERSION = "boulder_gpu_bilateral_absolute_supportward_pose_tracking_v5"
OBSERVATION_VERSION = "boulder_gpu_bilateral_goal_task_first_observation_v3"
REWARD_VERSION = "bilateral_goal_direction_quality_reward_v3"


class GpuBilateralShiftEnv(FrozenV2):
    """26-channel carrier, 2/3 active ABSOLUTE normalized goals, 671 observations.

    Clip active actor values to [0, 1]. Goals are .08 m toward the stationary
    foot, 1-a1 support fraction, and .01*a2 m clearance (unload only). Slew at
    the original .025 m/s, .5/s and .01 m/s. Zero is motionless at initialization;
    after an earlier action it requests controlled recovery, NOT command hold.
    History/physical observations remain honest decoded world rates, not goals.
    Physical control is inherited unchanged from frozen v2: original leg gain
    scaling, orientation damping 2, and the unfiltered measured motor prior.
    Fresh model and normalization statistics are required; v2 cannot resume here.
    """

    def __init__(self, nworld=32, bank=None, split="train", fixture="symmetric_slope15",
                 horizon_s=10., seed=0, perturb=False, *, target_foot="alternating",
                 decimation=10, factory=None, reward_scale=.02, stiffness_scale=3.,
                 task_goal="redistribution", train_only=False):
        self._goal_ready = False
        super().__init__(nworld=nworld, bank=bank, split=split, fixture=fixture,
            horizon_s=horizon_s, seed=seed, perturb=perturb, target_foot=target_foot,
            decimation=decimation, factory=factory, reward_scale=reward_scale,
            stiffness_scale=stiffness_scale, task_goal=task_goal, train_only=train_only)
        self.reward_spec = dict(self.reward_spec, id=REWARD_VERSION, upper_effort_weight=8.,
            all_effort_weight=1., direction_min_m=.005, direction_window_s=.5,
            newly_missed_direction_penalty_raw=100., goal_bonus_requires_direction=True)
        descriptor = dict(self.contracts["controller"], id=CONTROLLER_VERSION, revision=5,
            action_mode="absolute_normalized_supportward_goals",
            coordinates=["supportward_lateral_goal", "target_foot_relief_goal", "target_foot_clearance_goal"][:self.active_actions],
            normalized_goal_bounds=[[0., 1.]]*self.active_actions,
            command_bounds=[[0., .08], [0., 1.], [0., .01]][:self.active_actions],
            command_frame="lateral_canonical_supportward_other_commands_physical",
            slew_rates=[.025, .5, .01][:self.active_actions],
            goal_decode="world_lateral=source_sign*0.08*a0_support_fraction=1-a1_clearance=0.01*a2",
            actor_to_world="absolute_source_signed_goal_then_slew_world_rate_once_no_v2_sign_conversion",
            raw_action_history="decoded_world_rates_parent_metadata_task_prefix_canonicalizes_only_X",
            history="base_previous_action_decoded25_plus_decoded_world_rate3_in_metrics",
            zero_goal="initial_zero_motionless_later_zero_slews_recovery_not_hold",
            ankle_damping_cap_Nm_s_rad=None, motor_prior_filter=dict(enabled=False))
        descriptor.pop("rate_scales")
        self.contracts.update(abi=ABI, observation_version=OBSERVATION_VERSION,
            normalization_abi=OBSERVATION_VERSION, controller=descriptor, reward_spec=self.reward_spec,
            accepts_old_checkpoints=False, checkpoint_policy="v3_scratch_only_v2_explicit_frozen_class_for_evaluation",
            direction_qualification=dict(min_m=.005, sustained_s=.5, both_epochs=True,
                reference="actual_root_X_minus_cold_root_X_signed_by_source_foot_X_order",
                simultaneous="actual_task_force_goal_and_valid_stable_three_support"),
            effort_reward="valid_both_epochs_and_0.5s_ready_8_upper_plus_1_all_squared_normalized_torque",
            terminal="fixed_horizon_simultaneous_0.5s_force_and_5mm_supportward_shift_or_physical_failure")
        self.identity.update(stance_abi=ABI, stance_observation_version=OBSERVATION_VERSION,
            normalization_abi=OBSERVATION_VERSION, weight_shift_controller=descriptor,
            stance_reward_version=REWARD_VERSION, reward_spec=self.reward_spec)
        self._goal_ready = True
        self._compiled_reset = jax.jit(self._reset)

    def _metrics(self, endpoint):
        m = super()._metrics(endpoint)
        if not self._preparing:
            m.update(direction_ticks=jp.zeros(self.nworld, jp.int32),
                direction_window_s=jp.zeros(self.nworld), direction_displacement_m=jp.zeros(self.nworld),
                direction_displacement_applied_m=jp.zeros(self.nworld), direction_qualified=jp.zeros(self.nworld, bool))
        return m

    def _native(self, s, action):
        if action.shape != (self.nworld, 26):
            raise ValueError("Bilateral goals retain the 26-channel actor carrier")
        if not self._goal_ready or self._preparing:
            return GpuWeightShiftEnv._native(self, s, action)
        raw = action[:, :3]
        if self.task_goal == "redistribution":
            raw = raw.at[:, 2].set(0.)
        finite = jp.all(jp.isfinite(raw[:, :self.active_actions]), axis=1)
        bounded = jp.clip(jp.nan_to_num(raw), 0., 1.)
        sign = goal_lateral_sign(self.weight_shift_foot_points[s.stance.start_index], s.moving-2, xp=jp)
        m = s.stance.metrics
        lateral = jp.clip((sign*.08*bounded[:, 0]-m["lateral_command_m"])/(.025*self.dt), -1., 1.)
        fraction = jp.clip((s.support_fraction-(1.-bounded[:, 1]))/(.5*self.dt), -1., 1.)
        clearance = (jp.zeros(self.nworld) if self.task_goal == "redistribution" else
            jp.clip((.01*bounded[:, 2]-m["clearance_command_m"])/(.01*self.dt), -1., 1.))
        rates = jp.stack((jp.where(finite, lateral, jp.nan), fraction, clearance), axis=1)
        decoded = jp.zeros_like(action).at[:, :3].set(rates)
        # FrozenV2._native would interpret these WORLD rates as actor intents.
        return GpuWeightShiftEnv._native(self, s, decoded)

    def _native_transition(self, previous, current, pre, applied, endpoint, end):
        result = super()._native_transition(previous, current, pre, applied, endpoint, end)
        if not self._goal_ready or self._preparing:
            return result
        old, m, dt = previous.stance.metrics, dict(result.stance.metrics), self.dt
        sign = goal_lateral_sign(self.weight_shift_foot_points[previous.stance.start_index], previous.moving-2, xp=jp)
        cold_x = self._bank_qpos[previous.stance.start_index, 0]
        a_displacement = sign*(pre.qpos[:, 0]-cold_x)
        displacement = sign*(endpoint.qpos[:, 0]-cold_x)
        force_ticks = m["redistribution_ticks" if self.task_goal == "redistribution" else "unload_ticks"]
        physical = ((result.failure == 0) | (result.failure == 14)) & ~result.operational_abort
        simultaneous = (physical & m["three_support_ready"] & (force_ticks > 0)
            & jp.isfinite(a_displacement) & jp.isfinite(displacement)
            & (a_displacement >= .005) & (displacement >= .005))
        ticks = jp.where(simultaneous, old["direction_ticks"]+1, 0)
        window = jp.maximum(ticks-1, 0)*dt
        qualified = (ticks >= round(.5/dt)+1) & m[self.task_goal+"_qualified"]
        missed = (result.failure == 0) & ~result.operational_abort & (current.ticks >= self.horizon_ticks) & ~qualified
        failure = jp.where(missed, 14, result.failure)
        qualified &= (failure == 0) & ~result.operational_abort
        m.update(direction_ticks=ticks, direction_window_s=window, direction_qualified=qualified,
            direction_displacement_m=displacement, direction_displacement_applied_m=a_displacement)

        # Change only quality, the sustained-goal bonus and a newly missed task
        # gate. Parent force shaping, physical penalties and all accounting stay.
        squared = jp.square(current.data.qfrc_actuator[:, 6:]/self.gear)
        upper, total = jp.sum(squared*self.upper_mask, axis=1), jp.sum(squared, axis=1)
        old_effort = jp.nan_to_num(2.*upper+.2*total, nan=25., posinf=25.)
        effort = jp.nan_to_num(8.*upper+total, nan=25., posinf=25.)
        ready = m["three_support_ready"] & (result.ready_ticks >= round(.5/dt))
        if self.task_goal == "redistribution":
            bonus_weight = self.reward_spec["redistribution_per_s"]
            old_bonus = bonus_weight*m["redistribution_qualified"]
        else:
            bonus_weight = self.reward_spec["unload_per_s"]
            old_bonus = bonus_weight*(m["unload_window_s"] >= .5)
        delta = dt*(jp.where(ready, old_effort-effort, 0.)+bonus_weight*qualified-old_bonus)-100.*missed
        live = ~previous.done & ~previous.operational_abort
        delta = jp.where(live & ~result.operational_abort, jp.nan_to_num(delta, nan=0., posinf=0., neginf=0.), 0.)
        m["raw_episode_return"] += delta
        scaled = delta*self.reward_spec["learning_reward_scale"]
        m["episode_return"] += scaled
        m = {name: jp.where(live.reshape((self.nworld,)+(1,)*(value.ndim-1)), value, old[name])
            for name, value in m.items()}
        return result._replace(stance=result.stance._replace(metrics=m),
            reward=jp.where(live, result.reward+scaled, 0.), failure=failure,
            success=result.success & qualified, done=result.done | missed)
