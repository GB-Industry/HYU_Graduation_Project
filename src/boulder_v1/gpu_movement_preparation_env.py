"""Goal-conditioned Stage2 preparation, without a prescribed climbing technique.

Construction performs the inherited supervised source preparation. Prospective
contacts are observation metadata only: no landing, equality or collision object
is constructed. Frozen V2/V5/V6 policies keep their original contracts.
"""
import math

import jax
import jax.numpy as jp
import numpy as np

from .gpu_env import GpuClimbingEnv
from .gpu_weight_shift_env import GpuWeightShiftEnv
from .gpu_bilateral_shift_env_v2 import GpuBilateralShiftEnv as PhysicalController
from .movement_preparation import (FEATURE_NAMES, FEATURE_SIZE, OBJECTIVES, PHASE_NAMES, QUALITY_MEASUREMENTS, PERTURBATION,
    classify_phase, goal_arrays, goal_features, goal_id, movement_reward_spec, preparation_region_contains, validate_goal)

ABI = "movement_preparation_motor_v1"
OBSERVATION_VERSION = "movement_preparation_observation_v1"
REWARD_VERSION = "movement_preparation_task_reward_v1"
OBSERVATION_SIZE = 671 + FEATURE_SIZE


class GpuMovementPreparationEnv(PhysicalController):
    """Free hinge rates by default; an optional signed posture primitive is explicit.

    motor_rates: 25 bounded hinge-reference rates plus target support-intent rate.
    posture_goals: signed WORLD-X displacement, relief, and normal-clearance goals.
    posture_rates: signed WORLD-X, support-intent, and normal-clearance rates.
    No interface constrains pelvis direction relative to the remaining foot.
    The full motor interface disables the optional cold-shoe pose servo, allowing
    independently discovered hip/leg coordination under unchanged physical gates.
    """

    def __init__(self, nworld=32, bank=None, split="train", fixture="symmetric_slope15",
                 horizon_s=10., seed=0, perturb=False, *, goals, action_interface="motor_rates",
                 decimation=10, factory=None, reward_scale=.02, stiffness_scale=3., train_only=False,
                 reward_profile="v1"):
        if action_interface not in ("motor_rates", "posture_goals", "posture_rates"):
            raise ValueError("Declare motor_rates, posture_goals or posture_rates action authority")
        reward_spec = movement_reward_spec(reward_profile, reward_scale)
        normalized = [validate_goal(goal) for goal in goals]
        if not normalized or len(normalized) not in (1, nworld):
            raise ValueError("Supply one explicit goal or one goal per world")
        if type(horizon_s) not in (int, float) or not math.isfinite(horizon_s) or horizon_s < .5:
            raise ValueError("Require a finite task horizon of at least .5 seconds")
        if any(goal["stable_window_s"] > (round(horizon_s/self.dt)-1)*self.dt + 1e-8 for goal in normalized):
            raise ValueError("Requested stable window exceeds countable time; first ready sample has zero duration")
        if len(normalized) == 1:
            normalized = normalized * nworld
        self.movement_goals = normalized
        self.movement_goal_ids = [goal_id(goal) for goal in normalized]
        self.goal_arrays = goal_arrays(normalized, xp=jp)
        self.action_interface = action_interface
        self.reward_profile = reward_profile
        self._preparation_ready = False
        super().__init__(nworld=nworld, bank=bank, split=split, fixture=fixture,
            horizon_s=horizon_s, seed=seed, perturb=perturb, target_foot="alternating",
            decimation=decimation, factory=factory, reward_scale=reward_scale,
            stiffness_scale=stiffness_scale, task_goal="unload", train_only=train_only)
        self.active_actions = 26 if action_interface == "motor_rates" else 3
        self._reach_joints = jp.asarray([self.native.joint(side + "_" + joint).id
            for joint in ("shoulder_pitch", "hip_pitch") for side in ("left", "right")])
        self._reach_bounds = jp.asarray([.31 + .27 + .04] * 2 + [
            .42 + math.hypot(.4, .02) + math.hypot(.09, .025)] * 2 + [0.])
        self.observation_layout = {name: [lo + FEATURE_SIZE, hi + FEATURE_SIZE]
            for name, (lo, hi) in self.observation_layout.items()}
        self.observation_layout["movement_preparation_goal"] = [0, FEATURE_SIZE]
        self.observation_size = OBSERVATION_SIZE
        self.movement_reward_spec = reward_spec
        self.reward_spec = dict(self.reward_spec, **self.movement_reward_spec, legacy_plumbing_reward_discarded=True)
        descriptor = dict(self.contracts["controller"], id=ABI, revision=1,
            action_interface=action_interface, active_actions=self.active_actions,
            coordinates=(["bounded_hinge_reference_rate"] * 25 + ["target_support_intent_rate"]
                if action_interface == "motor_rates" else
                ["signed_world_lateral_goal_rate", "target_support_intent_rate", "normal_clearance_rate"]
                if action_interface == "posture_rates" else
                ["signed_world_lateral_goal", "target_support_relief_goal", "normal_clearance_goal"]),
            command_frame="physical_world_no_supportward_requirement",
            task_goal="per_goal_objective", target_ratio="per_goal_desired_force_ratio",
            target_foot="per_goal_explicit_target_foot",
            technique="not_prescribed", target_landing_required=False,
            foot_pose_servo_enabled=action_interface != "motor_rates")
        descriptor["foot_tracking"] = dict(descriptor["foot_tracking"], enabled=action_interface != "motor_rates",
            gate="positive_clearance_and_live_unload_only")
        descriptor.pop("positive_lateral_intent", None)
        descriptor.pop("rate_scales", None)
        descriptor.update(actor_to_world="identity_hinge_rates_or_signed_world_primitive_no_foot_side_transform",
            raw_action_history="decoded_full_carrier_in_previous_action_legacy_raw3_support_intent_only",
            likelihood_channels=list(range(self.active_actions)),
            unused_channels="none" if self.active_actions == 26 else "3:26_ignored_even_if_nonfinite",
            normalized_action_bounds=([[-1., 1.], [0., 1.], [0., 1.]] if action_interface == "posture_goals" else
                [[-1., 1.]]*self.active_actions),
            command_bounds="original_compiled_hinge_ROM" if action_interface == "motor_rates" else
                [[-.1, .1], [0., 1.], [0., .01]],
            reference_velocity_limit_rad_s=.5, reference_acceleration_limit_rad_s2=2.)
        if action_interface == "motor_rates":
            descriptor.update(geometric_reference="none_actor_integrates_all_hinge_references",
                zero_goal="zero_rates_hold_current_hinge_reference_and_support_fraction",
                contact_targets="unchanged_source_supports_next_contact_is_metadata_only",
                clearance_authority="discovered_hinge_coordination_not_a_decoded_clearance_goal")
        elif action_interface == "posture_rates":
            descriptor.update(rate_scales=[.025, .5, .01],
                zero_goal="zero_rates_hold_current_posture_commands_and_support_fraction")
        self.contracts.pop("effort_reward", None)
        self.contracts.pop("redistribution_qualification", None)
        self.contracts.update(abi=ABI, controller=descriptor, task="movement_preparation",
            task_goal="per_goal_objective", target_ratio="per_goal_desired_force_ratio",
            target_foot="per_goal_explicit_target_foot",
            observation_version=OBSERVATION_VERSION, observation_size=self.observation_size,
            normalization_abi=OBSERVATION_VERSION,
            observation_layout=self.observation_layout, active_actions=self.active_actions,
            movement_goal_schema="movement_preparation_goal_v1", goal_feature_order=list(FEATURE_NAMES),
            reward_spec=self.movement_reward_spec, quality_scope="matched_task_and_phase_measurements_only",
            quality_measurements=dict(QUALITY_MEASUREMENTS),
            perturbation=dict(PERTURBATION, enabled=perturb),
            readiness_contract="goal_conditioned_support_and_preparation_v1",
            terminal="physical_failure_or_fixed_horizon_measured_goal_and_final_stability_window",
            action_channel_25="actor_support_intent_rate" if action_interface == "motor_rates" else "internal_decoded_support_intent",
            whole_episode_stable_fraction="reported_not_universal_task_gate",
            checkpoint_policy="new_ABI_no_silent_legacy_checkpoint_reinterpretation",
            target_readiness="necessary_outer_reach_or_declared_region_not_future_landing_certification")
        self.identity.update(stance_abi=ABI, stance_observation_version=OBSERVATION_VERSION,
            normalization_abi=OBSERVATION_VERSION, stance_reward_version=self.movement_reward_spec["id"],
            task="movement_preparation", active_actions=self.active_actions, reward_spec=self.movement_reward_spec,
            task_goal="per_goal_objective", target_foot="per_goal_explicit_target_foot",
            weight_shift_controller=descriptor)
        self._preparation_ready = True
        self._compiled_reset = jax.jit(self._reset)

    def _metrics(self, endpoint):
        m = super()._metrics(endpoint)
        if self._preparing:
            return m
        n = self.nworld
        m.update(preparation_ticks=jp.zeros(n, jp.int32), preparation_window_s=jp.zeros(n),
            movement_phase=jp.zeros(n, jp.int32), preparation_reach_margin_m=jp.zeros(n),
            preparation_geometry_valid=jp.zeros(n, bool), required_support_valid=jp.zeros(n, bool),
            required_support_s=jp.zeros(n), four_support_source_ticks=jp.zeros(n, jp.int32),
            four_support_source_window_max_s=jp.zeros(n), movement_peak_motor_Nm=jp.zeros((n, 25)))
        for key in ("duration_s", "arm_effort_integral_s", "leg_effort_integral_s",
                    "total_effort_integral_s", "arm_absolute_integral_Nm_s", "leg_absolute_integral_Nm_s",
                    "arm_normalized_integral_s", "leg_normalized_integral_s",
                    "work_J", "raw_jerk_integral", "filtered_jerk_integral"):
            m["phase_" + key] = jp.zeros((n, 3))
        m["phase_peak_motor_Nm"] = jp.zeros((n, 3, 25))
        m["phase_arm_peak_Nm"] = jp.zeros((n, 3))
        m["phase_leg_peak_Nm"] = jp.zeros((n, 3))
        return m

    def _make_state(self, indices, keys, episodes, *, prepared):
        s = super()._make_state(indices, keys, episodes, prepared=prepared)
        if not self._preparation_ready or self._preparing:
            return s
        m = dict(s.stance.metrics, target_ratio=self.goal_arrays["desired_force_ratios"],
            target_foot_index=self.goal_arrays["target_foot_codes"], target_force_initial_N=jp.zeros(self.nworld))
        s = s._replace(moving=self.goal_arrays["target_foot_codes"] + 2,
            stance=s.stance._replace(metrics=m))
        endpoint = self.forward(s.data)
        return self._observe(s, endpoint, self.measure(endpoint, s.source, s.source, s.moving))

    def _foot_tracking(self, s, pre):
        if self.action_interface in ("posture_goals", "posture_rates"):
            return super()._foot_tracking(s, pre)
        scalar = jp.zeros((self.nworld, 2))
        vector = jp.zeros((self.nworld, 2, 3))
        return jp.zeros((self.nworld, 25)), scalar, scalar, vector, scalar, vector

    def _native(self, s, action):
        if not self._preparation_ready or self._preparing:
            return super()._native(s, action)
        if action.shape != (self.nworld, 26):
            raise ValueError("Movement preparation retains the 26-channel carrier")
        if self.action_interface == "posture_rates":
            return GpuWeightShiftEnv._native(self, s, action)
        if self.action_interface == "posture_goals":
            m = s.stance.metrics
            raw = action[:, :3]
            rates = jp.stack((jp.clip((.1*jp.clip(raw[:, 0], -1., 1.) - m["lateral_command_m"])/(.025*self.dt), -1., 1.),
                jp.clip((s.support_fraction - (1.-jp.clip(raw[:, 1], 0., 1.)))/(.5*self.dt), -1., 1.),
                jp.clip((.01*jp.clip(raw[:, 2], 0., 1.) - m["clearance_command_m"])/(.01*self.dt), -1., 1.)), axis=1)
            rates = jp.where(jp.all(jp.isfinite(raw), axis=1)[:, None], rates, jp.nan)
            return GpuWeightShiftEnv._native(self, s, jp.zeros_like(action).at[:, :3].set(rates))
        live = ~s.done & ~s.operational_abort
        intent = jp.clip(jp.nan_to_num(action[:, 25]), -1., 1.)
        s = s._replace(support_fraction=jp.where(live, jp.clip(s.support_fraction-.5*self.dt*intent, 0., 1.), s.support_fraction))
        s = self._refresh_feedforward(s)
        m = dict(s.stance.metrics)
        f = s.support_fraction[:, None]
        blend = (1.-f)*jp.where(f < 1., m["controller_cached_low_Nm"], 0.) + f*jp.where(f > 0., m["controller_cached_high_Nm"], 0.)
        m["controller_cached_feedforward_Nm"] = jp.where(live[:, None], blend, m["controller_cached_feedforward_Nm"])
        m["raw_action"] = jp.where(live[:, None], jp.stack((jp.zeros_like(intent), intent, jp.zeros_like(intent)), axis=1), m["raw_action"])
        s = s._replace(stance=s.stance._replace(metrics=m))
        return GpuClimbingEnv._native(self, s, action)

    def _geometry_ready(self, data):
        a = self.goal_arrays
        anchors = data.xanchor[:, self._reach_joints]
        anchors = jp.concatenate((anchors, data.xpos[:, self.root_body, None]), axis=1)
        limb = a["next_limb_codes"]
        origin = anchors[jp.arange(self.nworld), limb]
        margin = self._reach_bounds[limb] - jp.linalg.norm(a["target_positions_m"]-origin, axis=1)
        region = preparation_region_contains(a, data.xpos[:, self.root_body], xp=jp)
        ready = jp.where(a["requires_outer_reach"], margin >= a["minimum_reach_margins_m"], region)
        return ready & jp.isfinite(margin), margin, region

    def _native_transition(self, previous, current, pre, applied, endpoint, end):
        result = super()._native_transition(previous, current, pre, applied, endpoint, end)
        if not self._preparation_ready or self._preparing:
            return result
        old, m, a, dt = previous.stance.metrics, dict(result.stance.metrics), self.goal_arrays, self.dt
        rest = a["objective_codes"] >= OBJECTIVES.index("rest")
        av = self._support_parts(applied, previous.source, current.stamina)
        ev = self._support_parts(end, previous.source, current.stamina)
        selected = jp.arange(4)[None, :] == previous.moving[:, None]
        required = jp.where(rest[:, None], jp.ones_like(av), ~selected)
        valid = (jp.all(av | ~required, axis=1) & jp.all(ev | ~required, axis=1)
            & self._three_support_valid(previous, applied, current.stamina)
            & self._three_support_valid(previous, end, current.stamina))
        stable = self._stable(current.data) & self._stable(endpoint)
        source_ready = (jp.all(av & ev, axis=1) & valid & stable & (result.failure == 0)
            & ~result.operational_abort & (old["unload_total_s"] == 0.))
        source_ticks = jp.where(source_ready, old["four_support_source_ticks"]+1, 0)
        m.update(four_support_source_ticks=source_ticks,
            four_support_source_window_max_s=jp.maximum(old["four_support_source_window_max_s"],
                jp.maximum(source_ticks-1, 0)*dt))
        ga, ma, _ = self._geometry_ready(pre)
        ge, me, region = self._geometry_ready(endpoint)
        baseline = m["target_force_initial_N"]
        force = jp.maximum(m["target_force_applied_N"], m["target_force_endpoint_N"])
        reduced = (jp.isfinite(baseline) & (baseline > 5.) & jp.isfinite(force)
            & (force >= 0.) & (force <= a["desired_force_ratios"]*baseline))
        # Release during admissible motion is a transition, not yet stabilization.
        released = jp.ones(self.nworld, bool)
        for epoch in ("applied", "endpoint"):
            gap, normal, resultant = (m["target_"+name+"_"+epoch+unit] for name, unit in
                (("gap", "_m"), ("force", "_N"), ("resultant", "_N")))
            released &= (jp.isfinite(gap) & (gap > .0002) & jp.isfinite(normal) & (normal >= 0.) & (normal <= 1.)
                & jp.isfinite(resultant) & (resultant >= 0.) & (resultant <= 1.)
                & (m["target_contacts_"+epoch] == 0))
        attained = jp.where(rest, jp.ones(self.nworld, bool), jp.where(a["contact_free_required"], released, reduced))
        # Code 14 is the frozen task's horizon miss, not a mechanical violation.
        failure = jp.where(result.failure == 14, 0, result.failure)
        failure = jp.where((failure == 0) & ~valid, 13, failure)
        ready = valid & stable & attained & ga & ge & (failure == 0) & ~result.operational_abort
        ticks = jp.where(ready, old["preparation_ticks"]+1, 0)
        window = jp.maximum(ticks-1, 0)*dt
        qualified = window + 1e-8 >= a["stable_windows_s"]
        horizon = current.ticks >= self.horizon_ticks
        failure = jp.where((failure == 0) & horizon & ~qualified, 14, failure)
        success = horizon & qualified & (failure == 0) & ~result.operational_abort
        phase = classify_phase(a["objective_codes"], attained & valid & ga & ge, released, qualified, xp=jp)
        m.update(preparation_ticks=ticks, preparation_window_s=window, movement_phase=phase,
            preparation_reach_margin_m=jp.minimum(ma, me), preparation_geometry_valid=ga & ge,
            required_support_valid=valid, required_support_s=old["required_support_s"]+valid*dt)
        torque = current.data.qfrc_actuator[:, 6:]
        squared = jp.square(torque/self.gear)
        phase_mask = jax.nn.one_hot(phase, 3)
        values = dict(duration_s=jp.full(self.nworld, dt),
            arm_effort_integral_s=dt*jp.sum(squared*self.upper_mask, axis=1),
            leg_effort_integral_s=dt*jp.sum(squared*self.leg_mask, axis=1),
            total_effort_integral_s=dt*jp.sum(squared, axis=1),
            arm_absolute_integral_Nm_s=dt*jp.sum(jp.abs(torque)*self.upper_mask, axis=1),
            leg_absolute_integral_Nm_s=dt*jp.sum(jp.abs(torque)*self.leg_mask, axis=1),
            arm_normalized_integral_s=dt*jp.sum(jp.abs(torque/self.gear)*self.upper_mask, axis=1),
            leg_normalized_integral_s=dt*jp.sum(jp.abs(torque/self.gear)*self.leg_mask, axis=1),
            work_J=current.work-previous.work,
            raw_jerk_integral=m["raw_joint_jerk_squared_integral_rad2_s5"]-old["raw_joint_jerk_squared_integral_rad2_s5"],
            filtered_jerk_integral=m["filtered_joint_jerk_squared_integral_rad2_s5"]-old["filtered_joint_jerk_squared_integral_rad2_s5"])
        for name, value in values.items():
            m["phase_"+name] = old["phase_"+name]+phase_mask*value[:, None]
        m["phase_peak_motor_Nm"] = jp.maximum(old["phase_peak_motor_Nm"], phase_mask[:, :, None]*jp.abs(torque[:, None]))
        m["phase_arm_peak_Nm"] = jp.maximum(old["phase_arm_peak_Nm"],
            phase_mask*jp.sqrt(jp.sum(jp.square(torque)*self.upper_mask, axis=1))[:, None])
        m["phase_leg_peak_Nm"] = jp.maximum(old["phase_leg_peak_Nm"],
            phase_mask*jp.sqrt(jp.sum(jp.square(torque)*self.leg_mask, axis=1))[:, None])
        m["movement_peak_motor_Nm"] = jp.maximum(old["movement_peak_motor_Nm"], jp.abs(torque))
        if self.reward_profile == "progress_v2":
            spec = self.movement_reward_spec
            potentials = []
            for metrics in (old, m):
                initial = metrics["target_force_initial_N"]
                applied_force, endpoint_force = metrics["target_force_applied_N"], metrics["target_force_endpoint_N"]
                measurable = (~rest & (metrics["intervals"] > 0) & jp.isfinite(initial) & (initial > 5.)
                    & jp.isfinite(applied_force) & (applied_force >= 0.)
                    & jp.isfinite(endpoint_force) & (endpoint_force >= 0.))
                relief = (initial-jp.maximum(applied_force, endpoint_force))/jp.maximum(
                    initial*(1.-a["desired_force_ratios"]), 1.)
                potentials.append(jp.where(measurable, jp.clip(relief, 0., 1.), 0.))
            phi_previous, phi_next = potentials
            # Close the potential on every terminal outcome, including horizon misses.
            phi_next = jp.where((failure > 0) | success | result.operational_abort, 0., phi_next)
            raw_reward = dt*(spec["valid_support_per_s"]*valid
                + spec["preparation_ready_per_s"]*(ga & ge & valid) + spec["attained_per_s"]*qualified)
            raw_reward += spec["measured_force_potential_gain"]*(
                spec["potential_discount_per_0_02s"]**(dt/.02)*phi_next-phi_previous)
            raw_reward -= ((failure > 0) & (failure != 14))*spec["physical_failure_base"]
            raw_reward -= (failure == 14)*spec["task_miss"]
        else:
            progress = jp.where(rest, 0., jp.clip((baseline-force)/jp.maximum(baseline*(1.-a["desired_force_ratios"]), 1.), 0., 1.))
            raw_reward = dt*(valid + 2.*jp.where(valid, progress, 0.) + (ga & ge & valid) + 6.*qualified)
            raw_reward -= ((failure > 0) & (failure != 14))*(100.+50.*jp.maximum(self.horizon_s-current.ticks*dt, 0.))
            raw_reward -= (failure == 14)*10.
        raw_reward = jp.where(result.operational_abort, 0., jp.nan_to_num(raw_reward, nan=-100., posinf=-100., neginf=-100.))
        reward = raw_reward*self.reward_spec["learning_reward_scale"]
        m["raw_episode_return"] = old["raw_episode_return"]+raw_reward
        m["episode_return"] = old["episode_return"]+reward
        live = ~previous.done & ~previous.operational_abort
        m = {name: jp.where(live.reshape((self.nworld,)+(1,)*(value.ndim-1)), value, old[name]) for name, value in m.items()}
        return result._replace(stance=result.stance._replace(metrics=m), failure=failure,
            success=success, reward=jp.where(live, reward, 0.),
            done=(failure > 0) | success | result.operational_abort)

    def _observe(self, s, endpoint, measurement):
        base = super()._observe(s, endpoint, measurement)
        if not self._preparation_ready or self._preparing:
            return base
        m = s.stance.metrics
        _, margin, region = self._geometry_ready(endpoint)
        context = goal_features(self.goal_arrays, endpoint.xpos[:, self.root_body], endpoint.xmat[:, self.root_body],
            m["movement_phase"], dict(reach_margin_m=margin, goal_ready_window_s=m["preparation_window_s"],
                preparation_region_valid=region), xp=jp)
        obs = jp.concatenate((context, base.obs), axis=1)
        # Retained legacy goal slots describe the current objective, not old rest conventions.
        lo, _ = self.observation_layout["weight_shift_geometry_goal"]
        goal = lo + 82
        obs = obs.at[:, goal].set(self.goal_arrays["desired_force_ratios"])
        obs = obs.at[:, goal+1].set(jp.where(self.goal_arrays["contact_free_required"], .0002, 0.))
        obs = obs.at[:, goal+2].set(self.goal_arrays["stable_windows_s"])
        return base._replace(obs=obs)

    def summarize(self, state):
        if not self._preparation_ready or self._preparing:
            return super().summarize(state)
        result = super().summarize(state)
        m = state.stance.metrics
        result.update(movement_goal_sha256=self.movement_goal_ids,
            scenario=[g["scenario"] for g in self.movement_goals],
            task_goal=[g["objective"] for g in self.movement_goals],
            readiness_scope=[g["readiness_scope"] for g in self.movement_goals],
            readiness_contract=["goal_conditioned_support_and_preparation_v1"]*self.nworld,
            target_landing_required=[False]*self.nworld,
            task_success=np.asarray(state.success).tolist(),
            completed_horizon=np.asarray(state.ticks >= self.horizon_ticks).tolist(),
            unload_success=np.asarray(state.success & (self.goal_arrays["objective_codes"] == OBJECTIVES.index("unload"))
                & m["unload_qualified"]).tolist(),
            redistribution_success=np.asarray(state.success
                & (self.goal_arrays["objective_codes"] == OBJECTIVES.index("redistribution"))).tolist(),
            physical_valid=np.asarray(((state.failure == 0) | (state.failure == 14)) & ~state.operational_abort
                & (state.ticks >= self.horizon_ticks)
                & (m["required_support_s"]/jp.maximum(m["duration_s"], self.dt) >= .999)).tolist(),
            required_support_fraction=np.asarray(m["required_support_s"]/jp.maximum(m["duration_s"], self.dt)).tolist(),
            goal_ready_window_s=np.asarray(m["preparation_window_s"]).tolist(),
            quality_assessment=["report_only_matched_context_required"]*self.nworld)
        # Frozen plumbing tracks a fixed .5 ratio; it is not the declared goal.
        for key in ("redistribution_ticks", "redistribution_window_s", "redistribution_window_max_s", "redistribution_qualified"):
            result.pop(key, None)
        result["phases"] = [{name: dict(
            duration_s=result["phase_duration_s"][i][j],
            arm_absolute_integral_Nm_s=result["phase_arm_absolute_integral_Nm_s"][i][j],
            leg_absolute_integral_Nm_s=result["phase_leg_absolute_integral_Nm_s"][i][j],
            arm_normalized_integral_s=result["phase_arm_normalized_integral_s"][i][j],
            leg_normalized_integral_s=result["phase_leg_normalized_integral_s"][i][j],
            arm_normalized_squared_integral_s=result["phase_arm_effort_integral_s"][i][j],
            leg_normalized_squared_integral_s=result["phase_leg_effort_integral_s"][i][j],
            total_normalized_squared_integral_s=result["phase_total_effort_integral_s"][i][j],
            arm_peak_Nm=result["phase_arm_peak_Nm"][i][j], leg_peak_Nm=result["phase_leg_peak_Nm"][i][j],
            total_work_J=result["phase_work_J"][i][j],
            jerk_integral=result["phase_filtered_jerk_integral"][i][j],
            raw_jerk_integral=result["phase_raw_jerk_integral"][i][j],
            source="all_measured_active_intervals_including_failed_motion")
            for j, name in enumerate(PHASE_NAMES)} for i in range(self.nworld)]
        def measured_sum(values):
            return None if any(value is None for value in values) else sum(values)
        result["quality_totals"] = [dict(
            arm_absolute_integral_Nm_s=measured_sum(result["phase_arm_absolute_integral_Nm_s"][i]),
            leg_absolute_integral_Nm_s=measured_sum(result["phase_leg_absolute_integral_Nm_s"][i]),
            arm_normalized_integral_s=measured_sum(result["phase_arm_normalized_integral_s"][i]),
            leg_normalized_integral_s=measured_sum(result["phase_leg_normalized_integral_s"][i]),
            arm_peak_Nm=(None if None in result["phase_arm_peak_Nm"][i] else max(result["phase_arm_peak_Nm"][i])),
            leg_peak_Nm=(None if None in result["phase_leg_peak_Nm"][i] else max(result["phase_leg_peak_Nm"][i])),
            total_work_J=result["work_J"][i], jerk_integral=result["filtered_joint_jerk_squared_integral_rad2_s5"][i],
            duration_s=result["duration_s"][i], final_stable_quality=None) for i in range(self.nworld)]
        return result
