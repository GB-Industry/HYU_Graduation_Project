"""Canonical LF policy coordinates around unchanged physical movement preparation."""
import jax
import jax.numpy as jp
import numpy as np

from .gpu_movement_preparation_env import (GpuMovementPreparationEnv, OBSERVATION_SIZE,
    OBSERVATION_VERSION as SOURCE_OBSERVATION_VERSION, REWARD_VERSION)
from .movement_symmetry import canonicalize_observation, reflect_action, reflect_observation


ABI = "movement_preparation_canonical_lf_motor_v2"
OBSERVATION_VERSION = "movement_preparation_canonical_lf_observation_v2"


class GpuCanonicalMovementEnv(GpuMovementPreparationEnv):
    """Same 718 features and 26-channel carrier; RF actors operate in LF space.

    All state, references, histories and goals stay physical. Only observations
    and incoming actor commands are transformed, exactly once at the boundary.
    Both three-channel posture interfaces retain the parent's inactive-channel
    and nonfinite-command handling. Cold physical source preparation is untouched.
    """

    def __init__(self, nworld=32, bank=None, split="train", fixture="symmetric_slope15",
                 horizon_s=10., seed=0, perturb=False, *, goals, action_interface="motor_rates",
                 decimation=10, factory=None, reward_scale=.02, stiffness_scale=3., train_only=False,
                 reward_profile="v1"):
        self._canonical_ready = False
        super().__init__(nworld=nworld, bank=bank, split=split, fixture=fixture,
            horizon_s=horizon_s, seed=seed, perturb=perturb, goals=goals, action_interface=action_interface,
            decimation=decimation, factory=factory, reward_scale=reward_scale,
            stiffness_scale=stiffness_scale, train_only=train_only, reward_profile=reward_profile)
        self._physical_obs_layout = {name: tuple(bounds) for name, bounds in self.observation_layout.items()}
        self._canonical_motor_names = tuple(self.motor_names)
        if self.observation_size != OBSERVATION_SIZE:
            raise ValueError("Canonical movement requires the original 718-feature physical layout")
        reflect_observation(np.zeros(OBSERVATION_SIZE, np.float32), self._physical_obs_layout,
            self._canonical_motor_names)
        reflection = dict(canonical_target="LF", apply_when="physical_goal_target_foot_RF",
            target_foot_source="goal_prefix_17_19_for_observations_State.moving_eq_3_for_actions",
            source_observation_version=SOURCE_OBSERVATION_VERSION,
            reflected_goal=[0, 47], prefix_unchanged=[47, 83], reflected_suffix=[83, 718],
            polar_Mxyz=[-1, 1, 1], axial_minus_Mxyz=[1, -1, -1],
            root_quaternion="raw_qpos_wxyz_to_w_x_minus_y_minus_z",
            goal_frame="M_F_body_D_using_actual_qpos_root_rotation_and_world_least_aligned_axis",
            goal_frame_D_world_axis_X=[-1, 1, 1], goal_frame_D_other_world_axes=[1, -1, 1],
            normalization="reflect_raw_observation_before_policy_normalization",
            physical_state_unchanged=True, physical_action_history=True)
        mapping = ("LF_identity_RF_left_right_motor_permutation_roll_yaw_negated_support_scalar_unchanged"
            if action_interface == "motor_rates" else
            "LF_identity_RF_negate_channel_0_signed_world_X_channels_1_2_unchanged_3_26_ignored")
        descriptor = dict(self.contracts["controller"], id=ABI, revision=2,
            canonical_input="LF", actor_to_world=mapping,
            command_frame="canonical_LF_actor_to_physical_world_once",
            source_observation_version=SOURCE_OBSERVATION_VERSION, observation_reflection=reflection)
        self.contracts.update(abi=ABI, controller=descriptor, observation_version=OBSERVATION_VERSION,
            normalization_abi=OBSERVATION_VERSION, source_observation_version=SOURCE_OBSERVATION_VERSION,
            observation_frame="canonical_LF_policy_physical_state_unchanged", observation_reflection=reflection,
            checkpoint_policy="new_canonical_LF_ABI_no_silent_physical_718_or_frozen_671_resume")
        self.identity.update(stance_abi=ABI, stance_observation_version=OBSERVATION_VERSION,
            normalization_abi=OBSERVATION_VERSION, source_observation_version=SOURCE_OBSERVATION_VERSION,
            observation_frame="canonical_LF_policy_physical_state_unchanged", weight_shift_controller=descriptor)
        self._canonical_ready = True
        self._compiled_reset = jax.jit(self._reset)

    def _observe(self, s, endpoint, measurement):
        physical = super()._observe(s, endpoint, measurement)
        if not self._canonical_ready or self._preparing:
            return physical
        # The goal prefix is authoritative even during reset's transient moving=-1.
        obs = canonicalize_observation(physical.obs, self._physical_obs_layout,
            self._canonical_motor_names, xp=jp)
        return physical._replace(obs=obs)

    def _native(self, s, action):
        if not self._canonical_ready or self._preparing:
            return super()._native(s, action)
        if action.shape != (self.nworld, 26):
            raise ValueError("Canonical movement retains the 26-channel carrier")
        rf = (s.moving == 3)[:, None]
        if self.action_interface == "motor_rates":
            physical = jp.where(rf, reflect_action(action, self._canonical_motor_names, xp=jp), action)
        else:
            # Do not inspect/repair unused channels; the original decoder owns them.
            physical = action.at[:, :1].set(jp.where(rf, -action[:, :1], action[:, :1]))
        return super()._native(s, physical)
