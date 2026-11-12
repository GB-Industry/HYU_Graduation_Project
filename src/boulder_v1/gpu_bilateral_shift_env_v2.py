"""Scratch-only goal-relative bilateral controller; the shipped v7 stays intact.

Construction still requires supervised source preparation. Tracking is internal
task-space MOTOR impedance, not a ground reaction or a physical qualification.
The parent retains all measured support allocation and physical failure gates.
"""
import jax
import jax.numpy as jp

from .bilateral_features import (TASK_FEATURE_NAMES, TASK_FEATURE_SIZE,
    TASK_FEATURE_VERSION, goal_lateral_sign, task_features)
from .gpu_support import point_jacobians
from .gpu_weight_shift_env import GpuWeightShiftEnv


ABI = "boulder_gpu_bilateral_shift_motor_v1"
CONTROLLER_VERSION = "boulder_gpu_bilateral_shift_goal_relative_pose_tracking_v2"
OBSERVATION_VERSION = "boulder_gpu_bilateral_shift_task_first_observation_v1"
REWARD_VERSION = "bilateral_shift_reward_v1"


class GpuBilateralShiftEnv(GpuWeightShiftEnv):
    """Same constructor/carrier as v7, but positive action0 unloads either foot.

    Action0 always moves toward the stationary foot, using cold source X order.
    The parent receives/stores world action0; only the new task prefix converts
    it back. Redistribution has 2 active actions; unload has 3. Observations are
    task-first 36 + untouched parent 635 = 671. Old checkpoints/normalizers are
    incompatible, even when only their physical suffix would match.
    """

    orientation_damping = 2.

    def __init__(self, nworld=32, bank=None, split="train", fixture="symmetric_slope15",
                 horizon_s=10., seed=0, perturb=False, *, target_foot="alternating",
                 decimation=10, factory=None, reward_scale=.02, stiffness_scale=3.,
                 task_goal="redistribution", train_only=False):
        if type(train_only) is not bool:
            raise ValueError("train_only must be boolean")
        self._bilateral_ready = False
        super().__init__(nworld=nworld, bank=bank, split=split, fixture=fixture,
            horizon_s=horizon_s, seed=seed, perturb=perturb, target_foot=target_foot,
            decimation=decimation, factory=factory, reward_scale=reward_scale,
            stiffness_scale=stiffness_scale, task_goal=task_goal)
        if self.observation_size != 635:
            raise ValueError("Bilateral task requires the unchanged 635-feature v7 parent")
        self.observation_layout = {name: [lo+TASK_FEATURE_SIZE, hi+TASK_FEATURE_SIZE]
            for name, (lo, hi) in self.observation_layout.items()}
        self.observation_layout = dict(bilateral_task=[0, TASK_FEATURE_SIZE], **self.observation_layout)
        self.observation_size += TASK_FEATURE_SIZE
        self.reward_spec = dict(self.reward_spec, id=REWARD_VERSION,
            force_reduction_saturation_fraction=.5 if task_goal == "redistribution" else 1.)
        descriptor = dict(self.contracts["controller"], id=CONTROLLER_VERSION, revision=2,
            coordinates=["toward_remaining_foot_goal_rate",
                "target_foot_support_intent_rate", "target_foot_clearance_rate"][:self.active_actions],
            positive_lateral_intent="toward_stationary_foot_by_cold_source_world_X_order",
            actor_to_world="action0_times_goal_lateral_sign_once_at_child_native_boundary",
            raw_action_history="world_action0_parent_metadata_new_task_prefix_converts_back_once",
            foot_tracking=dict(enabled=task_goal == "unload", kp_N_m=3500., kd_N_s_m=35.,
                normal_force_bounds_N=[-30., 80.], gate="positive_clearance_and_live_unload_only",
                tangent_kp_N_m=500., tangent_kd_N_s_m=40., tangent_force_max_N=20.,
                translation_scope="selected_foot_normal_and_tangent",
                orientation_kp_Nm_rad=80., orientation_kd_Nm_s_rad=2., moment_max_Nm=5.,
                orientation_scope="both_feet", desired_orientation="per_start_cold_shoe_geom_rotations_world",
                orientation_error="half_sum_cross_actual_column_desired_column_world",
                angular_jacobian="current_pre_cdof_angular_times_ancestors_motor_columns_6_31_only",
                desired_point="cold_END_plus_clearance_times_source_surface_normal",
                jacobian="current_pre_cdof_actual_END_motor_rows_6_31_only",
                application="PD_plus_planned_FF_plus_tracking_motor_torque_before_original_gear_clamp",
                force_kind="internal_task_space_motor_control_not_injected_ground_reaction"),
            decomposition_feedforward="planned_FF_plus_tracking_motor_Nm_plus_declared_pulse")
        self.contracts.update(abi=ABI, task="bilateral_shift", observation_version=OBSERVATION_VERSION,
            observation_size=self.observation_size, observation_layout=self.observation_layout,
            controller=descriptor, reward_spec=self.reward_spec,
            task_feature_version=TASK_FEATURE_VERSION, task_feature_order=list(TASK_FEATURE_NAMES),
            normalization_abi=OBSERVATION_VERSION, accepts_old_checkpoints=False,
            reset_sampling="start_index=(episode+world//2)%starts_independent_per_world_keys",
            tracking_force_order=["LEFT_FOOT", "RIGHT_FOOT"])
        self.identity.update(stance_abi=ABI, stance_observation_version=OBSERVATION_VERSION,
            task="bilateral_shift", weight_shift_controller=descriptor,
            stance_reward_version=REWARD_VERSION, reward_spec=self.reward_spec,
             normalization_abi=OBSERVATION_VERSION)
        indices = [i for i, start in enumerate(self.starts) if not train_only or start["split"] == "train"]
        if not indices:
            raise ValueError("No admitted training starts for the reset sampler")
        self._reset_indices = jp.asarray(indices, jp.int32)
        self.contracts["reset_sampling"] = "paired_cycle_training_starts_only" if train_only else "paired_cycle_all_starts"
        self._bilateral_ready = True
        # The parent created this callable while child observations were disabled.
        self._compiled_reset = jax.jit(self._reset)

    def _sample_reset(self, keys, episodes):
        if not self._bilateral_ready:
            return super()._sample_reset(keys, episodes)
        pairs = jax.vmap(jax.random.split)(keys)
        choices = getattr(self, "_reset_indices", jp.arange(len(self.starts)))
        indices = choices[(episodes+jp.arange(self.nworld)//2) % len(choices)]
        return self._make_state(indices, pairs[:, 0], episodes, prepared=True)

    def _metrics(self, endpoint):
        m = super()._metrics(endpoint)
        if self._preparing:
            return m
        m.update(foot_tracking_motor_Nm=jp.zeros((self.nworld, 25)),
            tracking_force_N=jp.zeros((self.nworld, 2)),
            foot_tracking_error_m=jp.zeros((self.nworld, 2)),
            orientation_moment_Nm=jp.zeros((self.nworld, 2, 3)),
            angular_error_rad=jp.zeros((self.nworld, 2)),
            tangent_force_N=jp.zeros((self.nworld, 2, 3)))
        return m

    def _native(self, s, action):
        if not self._bilateral_ready or self._preparing:
            return super()._native(s, action)
        if action.shape != (self.nworld, 26):
            raise ValueError("Bilateral shifting retains the 26-channel actor carrier")
        sign = goal_lateral_sign(self.weight_shift_foot_points[s.stance.start_index], s.moving-2, xp=jp)
        return super()._native(s, action.at[:, 0].set(action[:, 0]*sign))

    def _foot_tracking(self, s, pre):
        """Pure pre-solve pose servo, gated by live unload and positive clearance.

        Returns (combined motor Nm, normal N, normal error m, world moment Nm,
        angular error rad, world tangent N). Foot arrays are LF/RF: scalar
        diagnostics have shape (N, 2), vectors (N, 2, 3), motor torque (N, 25).
        Angular error is the geodesic angle; the servo uses the specified sine
        error .5*sum_i cross(actual_col_i, cold_col_i), not a fixed shoe angle.
        Full point/angular Jacobians supply velocity including root motion;
        only motor columns 6:31 are transposed into requested torque. Normal
        and tangent translation track the selected foot; moments track both.
        """
        zero_motor, zero_foot = jp.zeros((self.nworld, 25)), jp.zeros((self.nworld, 2))
        zero_vector = jp.zeros((self.nworld, 2, 3))
        zero = (zero_motor, zero_foot, zero_foot, zero_vector, zero_foot, zero_vector)
        if not self._bilateral_ready or self._preparing or self.task_goal != "unload":
            return zero
        clearance = s.stance.metrics["clearance_command_m"]
        live = ~s.done & ~s.operational_abort & (clearance > 0.)

        def tracking(_):
            bodies = self.effector_bodies[2:]
            points = pre.site_xpos[:, self.effectors[2:]]
            jac = point_jacobians(self.dof_ancestors[None, bodies], pre.cdof, points,
                pre.subtree_com[:, self.body_root_ids[bodies]])
            normals = self.weight_shift_region_support[s.source[:, 2:]]
            cold = self.weight_shift_foot_points[s.stance.start_index]
            desired = cold+clearance[:, None, None]*normals
            delta = desired-points
            error = jp.sum(delta*normals, axis=-1)
            velocity = jp.einsum("nfij,nj->nfi", jac, pre.qvel)
            normal_velocity = jp.sum(velocity*normals, axis=-1)
            selected = jp.arange(2)[None, :] == (s.moving-2)[:, None]
            translating = live[:, None] & selected
            force = jp.where(translating,
                jp.clip(3500.*error-35.*normal_velocity, -30., 80.), 0.)
            tangent = (500.*(delta-error[..., None]*normals)
                -40.*(velocity-normal_velocity[..., None]*normals))
            tangent *= jp.minimum(1., 20./jp.maximum(jp.linalg.norm(tangent, axis=-1, keepdims=True), 1e-12))
            tangent = jp.where(translating[..., None], tangent, 0.)

            actual_rotation = pre.geom_xmat[:, self.effector_geoms[2:]]
            cold_rotation = self.weight_shift_foot_rotations[s.stance.start_index]
            # cross(actual-cold, cold) equals cross(actual, cold), and is exactly
            # zero at matched poses even with fused float32 multiply/subtract.
            angular_error = .5*jp.sum(jp.cross(jp.swapaxes(actual_rotation-cold_rotation, -1, -2),
                jp.swapaxes(cold_rotation, -1, -2)), axis=-2)
            angular_jac = jp.swapaxes(self.dof_ancestors[None, bodies, :, None]
                *pre.cdof[:, None, :, :3], -1, -2)
            omega = jp.einsum("nfij,nj->nfi", angular_jac, pre.qvel)
            moment = 80.*angular_error-self.orientation_damping*omega
            moment *= jp.minimum(1., 5./jp.maximum(jp.linalg.norm(moment, axis=-1, keepdims=True), 1e-12))
            moment = jp.where(live[:, None, None], moment, 0.)
            cosine = jp.clip((jp.sum(actual_rotation*cold_rotation, axis=(-2, -1))-1.)*.5, -1., 1.)
            angle = jp.arctan2(jp.linalg.norm(angular_error, axis=-1), cosine)
            motor = (jp.einsum("nfij,nfi->nj", jac[..., 6:31], force[..., None]*normals+tangent)
                +jp.einsum("nfij,nfi->nj", angular_jac[..., 6:31], moment))
            return (motor, force, jp.where(translating, error, 0.), moment,
                jp.where(live[:, None], angle, 0.), tangent)

        return jax.lax.cond(jp.any(live), tracking, lambda _: zero, None)

    def motor_control(self, s, pre, measurement, ref, rate, action, admitted):
        control, fraction, valid = super().motor_control(s, pre, measurement, ref, rate, action, admitted)
        if not self._bilateral_ready or self._preparing or self.task_goal != "unload":
            return control, fraction, valid
        tracking = self._foot_tracking(s, pre)[0]
        velocity = self.controller_spec["reference_velocity_scale"]
        requested = (self.kp*(ref-s.data.qpos[:, 7:])
            + self.kd*(velocity*rate-s.data.qvel[:, 6:])+self._feedforward(s))+tracking
        enabled = ~s.done & ~s.operational_abort & (s.stance.metrics["clearance_command_m"] > 0.)
        return jp.where(enabled[:, None], jp.clip(requested/self.gear, -1., 1.), control), fraction, valid

    def _native_transition(self, previous, current, pre, applied, endpoint, end):
        result = super()._native_transition(previous, current, pre, applied, endpoint, end)
        if not self._bilateral_ready or self._preparing:
            return result
        old, m = previous.stance.metrics, dict(result.stance.metrics)
        motor, force, error, moment, angle, tangent = self._foot_tracking(previous, pre)
        m.update(foot_tracking_motor_Nm=motor, tracking_force_N=force, foot_tracking_error_m=error,
            orientation_moment_Nm=moment, angular_error_rad=angle, tangent_force_N=tangent)
        # Parent decomposition omits this child's servo. Replace the saturation
        # increment from the old counter, rather than adding a second interval.
        request = m["motor_requested_torque_Nm"]+motor
        m.update(motor_fixed_feedforward_Nm=m["motor_fixed_feedforward_Nm"]+motor,
            motor_requested_torque_Nm=request,
            motor_saturation_duration_s=old["motor_saturation_duration_s"]
                +self.dt*(jp.abs(request) > self.gear))
        reward = result.reward
        if self.task_goal == "redistribution":
            initial = m["target_force_initial_N"]
            a, e = m["target_force_applied_N"], m["target_force_endpoint_N"]
            measurable = (m["three_support_ready"] & jp.isfinite(initial) & (initial > 0.)
                & jp.isfinite(a) & jp.isfinite(e) & (a >= 0.) & (e >= 0.)
                & (result.failure == 0) & ~result.operational_abort)
            reduction = m["target_force_reduction_fraction"]
            delta = self.dt*self.reward_spec["force_reduction_per_s"]*jp.where(measurable,
                jp.clip(reduction/.5, 0., 1.)-jp.clip(reduction, 0., 1.), 0.)
            delta = jp.nan_to_num(delta, nan=0., posinf=0., neginf=0.)
            m["raw_episode_return"] += delta
            scaled = delta*self.reward_spec["learning_reward_scale"]
            m["episode_return"] += scaled
            reward += scaled
        live = ~previous.done & ~previous.operational_abort
        m = {name: jp.where(live.reshape((self.nworld,)+(1,)*(value.ndim-1)), value, old[name])
            for name, value in m.items()}
        return result._replace(stance=result.stance._replace(metrics=m), reward=jp.where(live, reward, 0.))

    def _observe(self, s, endpoint, measurement):
        base = super()._observe(s, endpoint, measurement)
        if not self._bilateral_ready or self._preparing:
            return base
        m, indices = s.stance.metrics, s.stance.start_index
        forces = measurement.foot_force[jp.arange(self.nworld)[:, None], jp.arange(2), s.source[:, 2:]]
        commands = jp.stack((m["lateral_command_m"], s.support_fraction, m["clearance_command_m"]), axis=1)
        # Parent reset observes once before assigning the selected foot.
        foot = jp.clip(s.moving-2, 0, 1)
        prefix = task_features(endpoint.qpos[:, :3], self._bank_qpos[indices, :3],
            self.weight_shift_foot_points[indices], self.weight_shift_region_support[s.source[:, 2:]],
            foot, forces, measurement.assembled_contacts[:, 2:], m, commands,
            s.support_request, s.reference, self._bank_qpos[indices, 7:], xp=jp)
        return base._replace(obs=jp.concatenate((prefix, base.obs), axis=1))
