"""V6 policy-only reflection; frozen V5 owns all task and physical behavior."""
import jax
import jax.numpy as jp
import numpy as np

from .bilateral_symmetry import canonicalize_observation, reflect_observation
from .gpu_bilateral_goal_env_v5 import ABI, REWARD_VERSION, GpuBilateralShiftEnv as FrozenV5


CONTROLLER_VERSION = "boulder_gpu_bilateral_canonical_right_supportward_pose_v6"
OBSERVATION_VERSION = "boulder_gpu_bilateral_canonical_right_observation_v6"


class GpuBilateralShiftEnv(FrozenV5):
    """Same absolute actions/671 features/reward/physics as V5; canonical RF view.

    Only LF-target policy observations are reflected. The target-relative first
    36 features and all physical arrays, goals, histories and metrics stay intact.
    V5 right-policy parameters/statistics may be explicitly used to initialize a
    new policy, but V5 resume/evaluation must use gpu_bilateral_goal_env_v5.
    """

    def __init__(self, nworld=32, bank=None, split="train", fixture="symmetric_slope15",
                 horizon_s=10., seed=0, perturb=False, *, target_foot="alternating",
                 decimation=10, factory=None, reward_scale=.02, stiffness_scale=3.,
                 task_goal="redistribution", train_only=False):
        self._canonical_ready = False
        super().__init__(nworld=nworld, bank=bank, split=split, fixture=fixture,
            horizon_s=horizon_s, seed=seed, perturb=perturb, target_foot=target_foot,
            decimation=decimation, factory=factory, reward_scale=reward_scale,
            stiffness_scale=stiffness_scale, task_goal=task_goal, train_only=train_only)
        self._canonical_layout = {name: tuple(bounds) for name, bounds in self.observation_layout.items()}
        self._canonical_motor_names = tuple(self.motor_names)
        if self.observation_size != 671:
            raise ValueError("Canonical bilateral observations require the unchanged 671-feature V5 layout")
        reflect_observation(np.zeros(671, np.float32), self._canonical_layout, self._canonical_motor_names)
        reflection = dict(model="baseline_25_motor_bilateral", canonical_target="RIGHT_FOOT",
            apply_when="physical_target_LEFT_FOOT", prefix_unchanged=[0, 36], reflected_suffix=[36, 671],
            polar_Sxyz=[-1, 1, 1], axial_minus_Sxyz=[1, -1, -1], root_quaternion="w_x_minus_y_minus_z",
            limb_permutation=[1, 0, 3, 2], hold_permutation=[2, 3, 0, 1],
            motor_rule="left_right_exchange_roll_yaw_negative_pitch_elbow_wrist_knee_unchanged",
            shoe_rotation="S_R_S", physical_state_unchanged=True, absolute_actions_unchanged=True,
            normalization="reflect_raw_observation_before_policy_normalization")
        descriptor = dict(self.contracts["controller"], id=CONTROLLER_VERSION, revision=6,
            observation_reflection=reflection)
        self.contracts.update(observation_version=OBSERVATION_VERSION, normalization_abi=OBSERVATION_VERSION,
            controller=descriptor, observation_reflection=reflection,
            checkpoint_policy="explicit_V5_right_params_stats_initialization_or_V6_scratch_never_silent_V5_resume")
        self.identity.update(stance_observation_version=OBSERVATION_VERSION,
            normalization_abi=OBSERVATION_VERSION, weight_shift_controller=descriptor)
        self._canonical_ready = True
        self._compiled_reset = jax.jit(self._reset)

    def _observe(self, s, endpoint, measurement):
        base = super()._observe(s, endpoint, measurement)
        if not self._canonical_ready or self._preparing:
            return base
        # Parent reset briefly observes before assigning moving; only LF (2) reflects.
        foot = jp.where(s.moving == 2, 0, 1)
        obs = canonicalize_observation(base.obs, self._canonical_layout,
            self._canonical_motor_names, foot, xp=jp)
        return base._replace(obs=obs)
