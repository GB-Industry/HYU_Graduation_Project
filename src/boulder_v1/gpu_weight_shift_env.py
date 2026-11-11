"""Measured load redistribution or strict unloading, never a foot-transfer task.

Construction retains Stance's real four-contact source preparation. Import and
the device math alone perform no physics; construction needs a supervised GPU
worker. Analytic posture requests and planned reactions are not physical evidence.
"""
from collections import namedtuple
import math

import jax
import jax.numpy as jp
import numpy as np

from .contact_geometry import canonical_geometry
from .gpu_env import GpuClimbingEnv, Measurements, ROM_EPS
from .gpu_model import REST_FIXTURES
from .gpu_stance_env import GpuStanceEnv, LIMBS, REWARD_SPEC, _rotation_distance, _yaw
from .gpu_support import allocate, point_jacobians
from .weight_shift_posture import weight_shift_requests

ABI = "boulder_gpu_weight_shift_motor_v1"
CONTROLLER_VERSION = "boulder_gpu_weight_shift_goal_conditioned_pressure_center_v7"
OBSERVATION_VERSION = "boulder_gpu_weight_shift_observation_v1"
READINESS_CONTRACT = "weight_shift_three_support_v1"
REDISTRIBUTION_READINESS_CONTRACT = "weight_shift_redistribution_support_v1"
ALLOCATION_PERIOD = 50
WeightShiftMeasurements = namedtuple("WeightShiftMeasurements", (*Measurements._fields, "assembled_contacts"))
EXTRA_OBSERVATIONS = (("weight_shift_geometry_goal", 86),
    ("weight_shift_commands", 3), ("weight_shift_raw_action", 3),
    ("weight_shift_mapper_reference", 25), ("weight_shift_mapper_virtual_root", 3),
    ("weight_shift_mapper_status", 2), ("weight_shift_cached_low_high", 50),
    ("weight_shift_cache_status", 4))


class GpuWeightShiftEnv(GpuStanceEnv):
    """Two or three actor rates in a 26-channel carrier; unused channels ignored.

    Channels 0/1/2 integrate lateral metres, decreasing support fraction, and
    clearance metres. Positive intent unloads. Commands are bounded to +/-0.10 m,
    [0, 1], and [0, 0.01 m], at .025 m/s, .5/s, and .01 m/s respectively.
    Default redistribution uses only channels 0/1 and fixes clearance to zero;
    it requires >=50% actual target-force relief for the final 0.5 seconds.
    Explicit task_goal='unload' enables channel 2 and retains strict real release.
    ``target_foot='alternating'`` assigns LF/RF to even/odd worlds, also on reset.
    Original bank references survive preparation; virtual roots never enter data.
    The mapper uses cold source root geometry, never measured-root tracking.
    Leg stiffness and damping are scaled once before source preparation; arm and
    waist gains stay original. Gains remain fixed through preparation and task,
    and physical limits are original.
    No scripted motion, full transfer, or early success is implemented.
    Learning rewards use a common positive scale (default .02); raw episode
    returns remain available separately. Horizons must be strictly below 60 s.
    """

    def __init__(self, nworld=32, bank=None, split="train", fixture="symmetric_slope15",
                 horizon_s=10., seed=0, perturb=False, *, target_foot="alternating",
                 decimation=10, factory=None, reward_scale=.02, stiffness_scale=3.,
                 task_goal="redistribution"):
        if (type(horizon_s) not in (int, float) or not math.isfinite(horizon_s)
                or not .5 <= horizon_s < 60.):
            raise ValueError("horizon_s must be finite and in [0.5, 60) to avoid the base timeout")
        if (type(reward_scale) not in (int, float) or not math.isfinite(reward_scale)
                or reward_scale <= 0.):
            raise ValueError("reward_scale must be positive and finite")
        if (type(stiffness_scale) not in (int, float) or not math.isfinite(stiffness_scale)
                or not 1. <= stiffness_scale <= 4.):
            raise ValueError("stiffness_scale must be finite and in [1, 4]")
        if type(fixture) is not str or fixture not in REST_FIXTURES:
            raise ValueError("Weight shifting requires an explicit four-support resting fixture")
        if target_foot not in ("LEFT_FOOT", "RIGHT_FOOT", "alternating"):
            raise ValueError("target_foot must be LEFT_FOOT, RIGHT_FOOT or alternating")
        if task_goal not in ("redistribution", "unload"):
            raise ValueError("task_goal must be redistribution or unload")
        # All overrides are callable from Stance's constructor/preparation.
        self._preparing = True
        self.weight_shift_stiffness_scale = float(stiffness_scale)
        self._weight_shift_gains_scaled = False
        self.target_foot = target_foot
        self.task_goal = task_goal
        self.target_ratio = .5 if task_goal == "redistribution" else 0.
        self.readiness_contract = REDISTRIBUTION_READINESS_CONTRACT if task_goal == "redistribution" else READINESS_CONTRACT
        self.reference_tau_s, self.weight_shift_action_scale = 1.5, .25
        self._weight_shift_frames = None
        options = {} if factory is None else {"factory": factory}
        super().__init__(nworld=nworld, bank=bank, split=split, fixture=fixture,
            horizon_s=horizon_s, seed=seed, perturb=perturb, decimation=decimation, **options)
        self.posture2, self.measured_feedforward = False, True
        self.active_actions = 2 if task_goal == "redistribution" else 3
        self._rest_observation_spec = self.reward_spec
        self.reward_spec = dict(REWARD_SPEC, id="weight_shift_reward_v2", task_goal=task_goal,
            target_ratio=self.target_ratio, unload_per_s=6., redistribution_per_s=6.,
            force_reduction_per_s=2., learning_reward_scale=float(reward_scale))
        self.motor_names = [self.native.joint(int(j)).name for j in self.native.actuator_trnid[:, 0]]
        self.body_mass = jp.asarray(self.native.body_mass, jp.float32)
        self.body_root_ids = jp.asarray(self.native.body_rootid)
        self.mass = float(self.native.body_subtreemass[self.root_body])
        for name, values in self._weight_shift_frames.items():
            setattr(self, "weight_shift_"+name, jp.asarray(values, jp.float32))
        offset = self.observation_size
        self.observation_layout["stance_cached_feedforward"] = self.observation_layout.pop(
            "stance_fixed_feedforward", self.observation_layout.get("stance_cached_feedforward"))
        for name, size in EXTRA_OBSERVATIONS:
            self.observation_layout[name] = [offset, offset+size]
            offset += size
        self.observation_size = offset
        descriptor = dict(id=CONTROLLER_VERSION, revision=7, task_goal=task_goal,
            target_ratio=self.target_ratio, active_actions=self.active_actions, carrier_actions=26,
            likelihood_channels=list(range(self.active_actions)),
            coordinates=["lateral_pelvis_goal_rate", "target_foot_support_intent_rate", "target_foot_clearance_rate"][:self.active_actions],
            rate_scales=[.025, .5, .01][:self.active_actions],
            command_bounds=[[-.1, .1], [0., 1.], [0., .01]][:self.active_actions],
            clearance_authority=task_goal == "unload",
            positive_support_intent="decreases_selected_foot_fraction", target_foot=target_foot,
            reference_tau_s=self.reference_tau_s, action_scale=self.weight_shift_action_scale,
            stiffness_scale=self.weight_shift_stiffness_scale,
            damping_scale=math.sqrt(self.weight_shift_stiffness_scale),
            gain_scope="legs", gain_motor_groups=["hip", "knee", "ankle"],
            gains_application="once_at_source_startup_before_preparation_same_gains_for_task",
            geometric_reference="cold_root_lateral_x_goal_bounded_reach_y_cold_z_and_quaternion",
            inherits_old_native_qualification=False,
            inherits_source_qualification=False,
            contact_targets="unchanged_cold_END_points_normals_and_shoe_rotations",
            zero_goal="exact_cold_hinges_and_cold_root_metadata",
            allocation_period_intervals=ALLOCATION_PERIOD,
            allocation="conditional_per_world_lax_map_high_all4_low_selected_foot_inactive",
            allocation_points="current_actual_normal_force_weighted_sole_CoP_and_current_hand_sites_selected_absent_cold_anchor",
            allocation_pressure_availability="stationary_foot_requires_actual_sole_pressure_and_admissible_contact_count",
            application="blend_cached_motor_torques_each_native_interval_no_planned_force_injection",
            writes_physical_root_pose=False, applies_root_wrench=False, attaches_feet=False,
            injects_planned_reactions=False,
            preparation="all4_stance_current_leg_impedance_unweighted_contact_means_original_references_retained",
            history="base_previous_action_is_decoded25_plus_support_intent_raw3_in_metrics",
            unused_channels=f"{self.active_actions}:26_ignored_even_if_nonfinite",
            certification="analytic_mapper_and_planned_allocation_are_not_physical_qualification")
        self.contracts.update(abi=ABI, task="weight_shift", task_goal=task_goal, target_ratio=self.target_ratio,
            active_actions=self.active_actions,
            observation_version=OBSERVATION_VERSION, observation_size=offset,
            observation_layout=self.observation_layout, controller=descriptor,
            readiness_contract=self.readiness_contract, geometry_goal_order="LH_RH_LF_RF_86_features",
            metric_support_order=list(LIMBS), target_foot=target_foot,
            source="per_start_capture_preload_checks_then_current_impedance_GPU_all4_preparation",
            source_qualification="current_impedance_requires_qualification_not_inherited_old_Native",
            unload_qualification=dict(both_epochs=True, assembled_contacts=0, gap_strictly_above_m=.0002,
                normal_force_max_N=1., resultant_force_max_N=1., sustained_ready_s=.5),
            redistribution_qualification=dict(both_epochs=True, target_force_ratio_max=.5,
                sustained_ready_s=.5, actual_force_only=True, claims_full_release=False),
            resting_goal_context="retained_informational_height_slots_not_weight_shift_goal_or_gate",
            effort_reward="both_epochs_three_support_valid_and_0.5s_ready_2_upper_plus_0.2_all_squared_normalized_torque",
            terminal="fixed_horizon_final_0.5s_goal_and_required_support_ready_or_physical_failure",
            action_channel_25="internal_support_intent_not_actor_channel25",
            stance_failure_codes={"13": "invalid_three_support_or_nonfinite_torque", "14": "goal_not_sustained_ready_at_horizon"},
            reward_spec=self.reward_spec)
        self.identity.update(stance_abi=ABI, stance_observation_version=OBSERVATION_VERSION,
            task="weight_shift", task_goal=task_goal, active_actions=self.active_actions, weight_shift_controller=descriptor,
            source_qualification=self.contracts["source_qualification"],
            stance_reward_version=self.reward_spec["id"], reward_spec=self.reward_spec)
        self._compiled_reset = jax.jit(self._reset)

    def _source_startup(self, model, data, scene, physical):
        # Base gains already exist here; apply before capture/preparation, not at
        # the preparation-to-task boundary or on any native interval.
        if not self._weight_shift_gains_scaled:
            names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
            legs = jp.asarray([any(part in name for part in ("hip", "knee", "ankle")) for name in names])
            self.kp = self.kp*jp.where(legs, self.weight_shift_stiffness_scale, 1.)
            self.kd = self.kd*jp.where(legs, math.sqrt(self.weight_shift_stiffness_scale), 1.)
            self._weight_shift_gains_scaled = True
        result = super()._source_startup(model, data, scene, physical)
        import mujoco
        frames = dict(hand_points=[], hand_normals=[], foot_points=[], foot_rotations=[])
        regions = {r.id: r for r in scene.contact_regions}
        # Cold FK only, for admitted bank starts, never the prepared/settled pose.
        for start in self.starts:
            scratch = mujoco.MjData(model)
            scratch.qpos[:] = start["qpos"]
            mujoco.mj_kinematics(model, scratch)
            frames["hand_points"].append(scratch.site_xpos[np.asarray(self.effectors[:2])].copy())
            frames["hand_normals"].append(scratch.site_xmat[
                np.asarray(self.effectors[:2])].reshape(2, 3, 3)[:, :, 2].copy())
            frames["foot_points"].append(scratch.site_xpos[np.asarray(self.effectors[2:])].copy())
            frames["foot_rotations"].append(scratch.geom_xmat[
                np.asarray(self.effector_geoms[2:])].reshape(2, 3, 3).copy())
        self._weight_shift_frames = frames
        anchors, normals, support, sizes, shapes = [], [], [], [], []
        for name in self.holds:
            region = regions[name]
            geometry = canonical_geometry(region)
            hand = region.half_size is None
            anchors.append(geometry.hand_frame.position if hand else geometry.foot_frame.position)
            normals.append(region.normal)
            support.append(region.normal if hand else geometry.foot_surface_frame.normal)
            sizes.append([region.radius]*3 if hand else region.half_size)
            shapes.append([1., 0.] if hand else [0., 1.])
        self.weight_shift_region_anchors = jp.asarray(anchors, jp.float32)
        self.weight_shift_region_normals = jp.asarray(normals, jp.float32)
        self.weight_shift_region_support = jp.asarray(support, jp.float32)
        self.weight_shift_region_sizes = jp.asarray(sizes, jp.float32)
        self.weight_shift_region_shapes = jp.asarray(shapes, jp.float32)
        return result

    def _metrics(self, endpoint):
        m = super()._metrics(endpoint)
        if self._preparing:
            return m
        # Resting's height/scored-window rewards do not describe this task.
        for name in tuple(m):
            if (name.startswith(("scored_", "reward_", "controller_allocation_"))
                    or name in ("goal_region_s", "controller_feedforward_valid")):
                del m[name]
        n = self.nworld
        for name in ("lateral_command_m", "clearance_command_m", "unload_ticks", "unload_window_s",
                     "unload_total_s", "unload_window_max_s", "three_support_ready_s",
                     "redistribution_ticks", "redistribution_window_s", "redistribution_window_max_s",
                     "target_force_initial_N", "target_force_applied_N", "target_force_endpoint_N",
                     "target_resultant_applied_N", "target_resultant_endpoint_N", "target_force_reduction_N",
                     "target_force_reduction_fraction", "target_gap_applied_m", "target_gap_endpoint_m",
                     "unload_gap_min_m", "unload_normal_max_N", "unload_resultant_max_N", "action_difference_squared"):
            m[name] = jp.zeros(n, jp.int32 if name in ("unload_ticks", "redistribution_ticks") else jp.float32)
        m.update(raw_action=jp.zeros((n, 3)), mapper_target_reference=jp.zeros((n, 25)),
            mapper_virtual_root_position=jp.zeros((n, 3)), mapper_valid=jp.ones(n, bool),
            mapper_valid_fraction=jp.ones(n), three_support_ready=jp.zeros(n, bool),
            unload_qualified=jp.zeros(n, bool), redistribution_qualified=jp.zeros(n, bool),
            target_ratio=jp.full(n, self.target_ratio),
            target_contacts_applied=jp.zeros(n, jp.int32), target_contacts_endpoint=jp.zeros(n, jp.int32),
            unload_contacts_max=jp.zeros(n, jp.int32), target_foot_index=jp.zeros(n, jp.int32),
            controller_cached_feedforward_Nm=jp.zeros((n, 25)),
            controller_allocation_last_tick=jp.full(n, -ALLOCATION_PERIOD, jp.int32))
        for endpoint_name in ("low", "high"):
            m["controller_cached_"+endpoint_name+"_Nm"] = jp.zeros((n, 25))
            m["controller_"+endpoint_name+"_valid"] = jp.full(n, endpoint_name == "high", bool)
            for name in ("calls", "failures", "geometry_failures", "iterations"):
                m["controller_"+endpoint_name+"_"+name] = jp.zeros(n, jp.int32)
            m["controller_"+endpoint_name+"_residual"] = jp.zeros(n)
        return m

    def measure(self, data, assigned, goals, moving):
        sample = GpuClimbingEnv.measure(self, data, assigned, goals, moving)
        if self._preparing:
            return sample
        # The legacy per-hold counts omit contacts with walls/actor geometry.
        # Unload evidence must also reject those, including zero-force contacts.
        pool = data._impl
        live = jp.arange(pool.contact__geom.shape[0]) < pool.nacon.reshape(-1)[0]
        match = jp.any(pool.contact__geom[:, :, None] == self.effector_geoms[None, None, :], axis=1)
        world = jp.clip(pool.contact__worldid, 0, self.nworld-1)
        count = jp.zeros((self.nworld, 4), jp.int32).at[world].add((live[:, None] & match).astype(jp.int32))
        return WeightShiftMeasurements(*sample, count)

    def _make_state(self, indices, keys, episodes, *, prepared):
        s = super()._make_state(indices, keys, episodes, prepared=prepared)
        if self._preparing:
            return s
        foot = jp.arange(self.nworld) % 2 if self.target_foot == "alternating" else jp.full(
            self.nworld, int(self.target_foot == "RIGHT_FOOT"), jp.int32)
        s = s._replace(moving=foot+2, support_fraction=jp.ones(self.nworld))
        endpoint = self.forward(s.data)
        sample = self.measure(endpoint, s.source, s.source, s.moving)
        m = dict(s.stance.metrics, target_foot_index=foot,
            mapper_target_reference=s.reference, mapper_virtual_root_position=self._bank_qpos[indices, :3],
            controller_cached_low_Nm=self._bank_feedforward[indices],
            controller_cached_high_Nm=self._bank_feedforward[indices],
            controller_cached_feedforward_Nm=self._bank_feedforward[indices])
        return self._observe(s._replace(stance=s.stance._replace(metrics=m)), endpoint, sample)

    def _support_parts(self, sample, contacts, stamina):
        world = jp.arange(self.nworld)[:, None]
        force = sample.foot_force[world, jp.arange(2), contacts[:, 2:]]
        slip = sample.foot_slip[world, jp.arange(2), contacts[:, 2:]]
        capacity = self.grip_capacity*self.quality[contacts[:, :2]]*stamina
        hands = ((sample.hand_active == 1) & (sample.hand_rows == 3)
            & (sample.hand_hold == contacts[:, :2]) & jp.isfinite(sample.hand_load)
            & (sample.hand_load >= 0.) & jp.isfinite(capacity) & (capacity > 0.)
            & (sample.hand_load <= capacity))
        feet = (force > 5.) & jp.isfinite(force) & jp.isfinite(slip) & (slip <= .01)
        return jp.concatenate((hands, feet), axis=1)

    def _three_support_valid(self, s, sample, stamina):
        parts = self._support_parts(sample, s.source, stamina)
        parts |= jp.arange(4)[None, :] == s.moving[:, None]
        return (jp.all(parts, axis=1) & ~sample.bad_contact & ~sample.overflow
            & jp.all(jp.isfinite(sample.external_world), axis=(1, 2))
            & jp.all(jp.isfinite(sample.foot_slip) & (sample.foot_slip <= .01), axis=(1, 2)))

    def _refresh_feedforward(self, s):
        if self._preparing:
            return super()._refresh_feedforward(s)
        old = s.stance.metrics
        due = ~s.done & ~s.operational_abort & (s.ticks-old["controller_allocation_last_tick"] >= ALLOCATION_PERIOD)

        def refresh(current):
            pre = self.forward(current.data)
            sample = self.measure(pre, current.source, current.source, current.moving)
            world = jp.arange(self.nworld)[:, None]
            holds = current.source[:, 2:]
            count = sample.foot_point_count[world, jp.arange(2), holds]
            feet = self.effector_geoms[2:]
            # Normal-force-weighted sole pressure, not the unweighted geometric
            # contact mean. This selects a Jacobian point, never a contact/force.
            local = sample.foot_patch[:, :, :3]*self.sizes[feet]
            measured = pre.geom_xpos[:, feet]+jp.einsum("nfij,nfj->nfi", pre.geom_xmat[:, feet], local)
            pressure = jp.isfinite(sample.foot_patch[:, :, 7]) & (sample.foot_patch[:, :, 7] > 0.)
            bodies = jp.concatenate((self.effector_bodies[2:], self.effector_bodies[:2]))
            com = pre.subtree_com[:, self.body_root_ids[bodies]]
            body_jac = point_jacobians(self.dof_ancestors[None], pre.cdof, pre.xipos,
                pre.subtree_com[:, self.body_root_ids])
            gravity = jp.asarray(self.native.opt.gravity, jp.float32)
            bias = -jp.einsum("nbid,b,i->nd", body_jac, self.body_mass, gravity)
            rotations = self.foot_surface_rotations[holds]
            friction = jp.minimum(1.8, self.hold_friction[holds])
            caps = self.grip_capacity*self.quality[current.source[:, :2]]*current.stamina
            common = (self._three_support_valid(current, sample, current.stamina)
                & jp.all(jp.isfinite(bias), axis=1) & jp.all(jp.isfinite(rotations), axis=(1, 2, 3))
                & jp.all(jp.isfinite(friction) & (friction > 0.), axis=1)
                & jp.all(jp.isfinite(caps) & (caps > 0.), axis=1))
            m = dict(old)
            for name in ("low", "high"):
                active = jp.ones((self.nworld, 4), bool)
                if name == "low":
                    active = active.at[jp.arange(self.nworld), current.moving-2].set(False)
                # The high endpoint is hypothetical bilateral support, not a
                # claim that the selected foot is still touching. Both endpoints
                # can use its finite cold anchor when it is absent; the other
                # foot always needs an actual sole CoP and admissible contact.
                selected = jp.arange(2)[None, :] == (current.moving-2)[:, None]
                foot_geometry = (pressure & (count > 0) & jp.isfinite(count)
                    & jp.all(jp.isfinite(measured), axis=2))
                use_point = active[:, :2] & (foot_geometry | ~selected)
                points = jp.where(use_point[:, :, None], measured,
                    self.weight_shift_foot_points[current.stance.start_index])
                points = jp.concatenate((points, pre.site_xpos[:, self.effectors[:2]]), axis=1)
                jac = point_jacobians(self.dof_ancestors[None, bodies], pre.cdof, points, com)
                rows = jp.transpose(jac, (0, 3, 1, 2)).reshape(self.nworld, 31, 12)
                geometry = (common & jp.all(foot_geometry | selected, axis=1)
                    & jp.all(jp.isfinite(points), axis=(1, 2)) & jp.all(jp.isfinite(rows), axis=(1, 2)))
                enabled = due & geometry
                feet_share = .8*active[:, :2]/jp.sum(active[:, :2], axis=1, keepdims=True)
                shares = jp.concatenate((feet_share, jp.full((self.nworld, 2), .1)), axis=1)
                nominal = (shares[:, :, None]*(-self.mass*gravity)).reshape(self.nworld, 12)

                def one(inputs):
                    def solve(_):
                        ff, valid, _, residual, iterations = allocate(*inputs[:-1], True)
                        return ff, valid, residual.astype(jp.float32), iterations
                    return jax.lax.cond(inputs[-1], solve, lambda _: (jp.zeros(25, jp.float32),
                        jp.asarray(True), jp.asarray(0., jp.float32), jp.asarray(0, jp.int32)), None)

                ff, valid, residual, iterations = jax.lax.map(one, (rows[:, :6], bias[:, :6], nominal,
                    rotations, friction, caps, rows[:, 6:], bias[:, 6:],
                    jp.broadcast_to(self.gear, (self.nworld, 25)), active, enabled))
                valid &= geometry & jp.all(jp.isfinite(ff) & (jp.abs(ff) <= self.gear), axis=1)
                prefix = "controller_"+name+"_"
                cache = "controller_cached_"+name+"_Nm"
                m[cache] = jp.where((due & valid)[:, None], ff, old[cache])
                m[prefix+"valid"] = jp.where(due, valid, old[prefix+"valid"])
                m[prefix+"residual"] = jp.where(due, jp.where(geometry, residual, jp.nan), old[prefix+"residual"])
                for metric, value in (("calls", enabled), ("failures", due & ~valid),
                                      ("geometry_failures", due & ~geometry), ("iterations", iterations)):
                    m[prefix+metric] = old[prefix+metric]+value.astype(jp.int32)
            m["controller_allocation_last_tick"] = jp.where(due, current.ticks, old["controller_allocation_last_tick"])
            return current._replace(stance=current.stance._replace(metrics=m))

        return jax.lax.cond(jp.any(due), refresh, lambda current: current, s)

    def _feedforward(self, s):
        if self._preparing:
            return super()._feedforward(s)
        m, fraction = s.stance.metrics, s.support_fraction[:, None]
        # An invalid unused endpoint must not contaminate the selected endpoint.
        low = jp.where(fraction < 1., m["controller_cached_low_Nm"], 0.)
        high = jp.where(fraction > 0., m["controller_cached_high_Nm"], 0.)
        ff = (1.-fraction)*low+fraction*high
        pulse = self._perturb_active(s.ticks)*s.stance.perturb_sign*.05*self.gear[0]
        return ff.at[:, 0].add(pulse)

    def motor_control(self, s, pre, measurement, ref, rate, action, admitted):
        if self._preparing:
            return super().motor_control(s, pre, measurement, ref, rate, action, admitted)
        m, fraction = s.stance.metrics, s.support_fraction
        valid = ((fraction >= 1.) | m["controller_low_valid"]) & ((fraction <= 0.) | m["controller_high_valid"])
        valid &= self._three_support_valid(s, measurement, s.stamina)
        velocity = self.controller_spec["reference_velocity_scale"]
        control = jp.clip((self.kp*(ref-s.data.qpos[:, 7:])
            + self.kd*(velocity*rate-s.data.qvel[:, 6:])+self._feedforward(s))/self.gear, -1., 1.)
        return control, fraction, valid

    def _reference_action(self, action):
        return super()._reference_action(action) if self._preparing else action*self.weight_shift_action_scale

    def _native(self, s, action):
        if action.shape != (self.nworld, 26):
            raise ValueError("Weight shifting retains the 26-channel actor carrier")
        if self._preparing:
            return GpuStanceEnv._native(self, s, jp.zeros_like(action))
        live, old = ~s.done & ~s.operational_abort, s.stance.metrics
        raw = action[:, :3]
        if self.task_goal == "redistribution":
            raw = raw.at[:, 2].set(0.)
        finite = jp.all(jp.isfinite(raw[:, :self.active_actions]), axis=1)
        bounded = jp.clip(jp.nan_to_num(raw), -1., 1.)
        lateral = jp.clip(old["lateral_command_m"]+.025*self.dt*bounded[:, 0], -.1, .1)
        fraction = jp.clip(s.support_fraction-.5*self.dt*bounded[:, 1], 0., 1.)
        clearance = (jp.zeros(self.nworld) if self.task_goal == "redistribution" else
            jp.clip(old["clearance_command_m"]+.01*self.dt*bounded[:, 2], 0., .01))
        indices = s.stance.start_index
        result = weight_shift_requests(self._bank_qpos[indices], s.reference, lateral, clearance,
            s.moving-2, self.weight_shift_hand_points[indices], self.weight_shift_hand_normals[indices],
            self.weight_shift_foot_points[indices], self.weight_shift_foot_rotations[indices],
            self.ranges, self.motor_names, reference_tau_s=self.reference_tau_s,
            action_scale=self.weight_shift_action_scale, xp=jp)
        m = dict(old)
        for name, value in dict(raw_action=bounded, lateral_command_m=lateral, clearance_command_m=clearance,
                action_difference_squared=jp.sum(jp.square(bounded-old["raw_action"]), axis=1),
                mapper_target_reference=result.target_reference, mapper_virtual_root_position=result.virtual_root_position,
                mapper_valid=result.valid & finite, mapper_valid_fraction=result.valid_fraction).items():
            m[name] = jp.where(live.reshape((self.nworld,)+(1,)*(value.ndim-1)), value, old[name])
        s = s._replace(support_fraction=jp.where(live, fraction, s.support_fraction), stance=s.stance._replace(metrics=m))
        s = self._refresh_feedforward(s)
        # The observation's existing 25 feedforward slots contain the actual
        # unperturbed blend. Endpoint caches and cadence are exposed separately.
        m = dict(s.stance.metrics)
        low, high = m["controller_cached_low_Nm"], m["controller_cached_high_Nm"]
        f = s.support_fraction[:, None]
        blend = (1.-f)*jp.where(f < 1., low, 0.)+f*jp.where(f > 0., high, 0.)
        m["controller_cached_feedforward_Nm"] = jp.where(live[:, None], blend, m["controller_cached_feedforward_Nm"])
        s = s._replace(stance=s.stance._replace(metrics=m))
        requests = jp.where(live[:, None], result.motor_requests, 0.)
        requests = requests.at[:, 0].set(jp.where(live & (~finite | ~result.valid), jp.nan, requests[:, 0]))
        decoded = jp.concatenate((requests, bounded[:, 1:2]), axis=1)
        # Bypass Stance._native: it deliberately zeros channel 25.
        return GpuClimbingEnv._native(self, s, decoded)

    def _native_transition(self, previous, current, pre, applied, endpoint, end):
        if self._preparing:
            return GpuStanceEnv._native_transition(self, previous, current, pre, applied, endpoint, end)
        local, old, dt = previous.stance, previous.stance.metrics, self.dt
        m = dict(old)
        av = self._three_support_valid(previous, applied, current.stamina)
        ev = self._three_support_valid(previous, end, current.stamina)
        valid = av & ev
        stable = self._stable(current.data) & self._stable(endpoint)
        ready = valid & stable
        ready_ticks = jp.where(ready, jp.where(previous.ready_previous, previous.ready_ticks+1, 0), 0)
        world, foot = jp.arange(self.nworld), previous.moving-2
        a_force = applied.foot_force[world, foot, previous.source[world, previous.moving]]
        e_force = end.foot_force[world, foot, previous.source[world, previous.moving]]
        a_resultant = jp.linalg.norm(applied.external_world[world, previous.moving], axis=1)
        e_resultant = jp.linalg.norm(end.external_world[world, previous.moving], axis=1)
        # Applied geometry is the preintegration solve geometry, not endpoint FK.
        a_gap = self._gap(pre, previous.source)[world, previous.moving]
        e_gap = self._gap(endpoint, previous.source)[world, previous.moving]
        a_contacts = applied.assembled_contacts[world, previous.moving]
        e_contacts = end.assembled_contacts[world, previous.moving]
        clear = ((a_contacts == 0) & (e_contacts == 0) & (a_gap > .0002) & (e_gap > .0002)
            & jp.isfinite(a_gap) & jp.isfinite(e_gap) & jp.isfinite(a_force) & jp.isfinite(e_force)
            & (a_force >= 0.) & (e_force >= 0.) & (a_force <= 1.) & (e_force <= 1.)
            & (a_resultant <= 1.) & (e_resultant <= 1.))
        unloaded = clear & ready
        # Like original readiness, the first sample has zero elapsed time.
        unload_ticks = jp.where(unloaded, old["unload_ticks"]+1, 0)
        window = jp.maximum(unload_ticks-1, 0)*dt
        m.update(three_support_ready=ready, unload_ticks=unload_ticks, unload_window_s=window,
            unload_total_s=old["unload_total_s"]+unloaded*dt,
            unload_window_max_s=jp.maximum(old["unload_window_max_s"], window),
            three_support_ready_s=ready_ticks*dt, target_force_applied_N=a_force, target_force_endpoint_N=e_force,
            target_resultant_applied_N=a_resultant, target_resultant_endpoint_N=e_resultant,
            target_gap_applied_m=a_gap, target_gap_endpoint_m=e_gap,
            target_contacts_applied=a_contacts, target_contacts_endpoint=e_contacts)
        # Reset's zero-control forward is not an applied motor-control sample.
        initial_force = jp.where(old["intervals"] == 0, a_force, old["target_force_initial_N"])
        m["target_force_initial_N"] = initial_force
        reduction = initial_force-jp.maximum(a_force, e_force)
        m["target_force_reduction_N"] = reduction
        m["target_force_reduction_fraction"] = reduction/jp.maximum(initial_force, 1.)
        force_valid = (jp.isfinite(initial_force) & (initial_force > 0.)
            & jp.isfinite(a_force) & jp.isfinite(e_force) & (a_force >= 0.) & (e_force >= 0.))
        redistributed = ready & force_valid & (jp.maximum(a_force, e_force) <= .5*initial_force)
        redistribution_ticks = jp.where(redistributed, old["redistribution_ticks"]+1, 0)
        redistribution_window = jp.maximum(redistribution_ticks-1, 0)*dt
        m.update(redistribution_ticks=redistribution_ticks, redistribution_window_s=redistribution_window,
            redistribution_window_max_s=jp.maximum(old["redistribution_window_max_s"], redistribution_window))
        for name, value, operation in (("unload_gap_min_m", jp.minimum(a_gap, e_gap), jp.minimum),
                ("unload_normal_max_N", jp.maximum(a_force, e_force), jp.maximum),
                ("unload_resultant_max_N", jp.maximum(a_resultant, e_resultant), jp.maximum),
                ("unload_contacts_max", jp.maximum(a_contacts, e_contacts), jp.maximum)):
            m[name] = jp.where(unloaded, jp.where(old["unload_ticks"] > 0, operation(old[name], value), value), 0)
        torque = current.data.qfrc_actuator[:, 6:]
        squared = jp.square(torque/self.gear)
        all_effort, upper_effort = jp.sum(squared, axis=1), jp.sum(squared*self.upper_mask, axis=1)
        m["intervals"] = old["intervals"]+1
        m.update(applied_contact_valid=av, endpoint_contact_valid=ev)
        for name, value in (("duration_s", jp.ones(self.nworld)), ("valid_contact_s", valid),
                ("stable_s", stable), ("ready_s", ready), ("invalid_contact_s", ~valid),
                ("bad_contact_s", applied.bad_contact | end.bad_contact),
                ("all_motor_normalized_torque_squared_integral_s", all_effort),
                ("upper_motor_normalized_torque_squared_integral_s", upper_effort),
                ("leg_motor_normalized_torque_squared_integral_s", jp.sum(squared*self.leg_mask, axis=1)),
                ("waist_motor_normalized_torque_squared_integral_s", jp.sum(squared*self.waist_mask, axis=1)),
                ("motor_normalized_torque_squared_integral_s", squared),
                ("motor_torque_squared_integral_Nm2_s", jp.square(torque)),
                ("motor_absolute_torque_integral_Nm_s", jp.abs(torque)),
                ("absolute_torque_integral_Nm_s", jp.sum(jp.abs(torque), axis=1))):
            m[name] = old[name]+dt*value
        for epoch, sample in (("applied", applied), ("endpoint", end)):
            m["external_support_"+epoch+"_N"] = sample.external_world
            key = "external_support_"+epoch+"_impulse_Ns"
            m[key] = old[key]+dt*sample.external_world
            key = "foot_load_"+epoch+"_min_N"
            loads = sample.foot_force[world[:, None], jp.arange(2), previous.source[:, 2:]]
            m[key] = jp.where((old["intervals"] == 0)[:, None], loads, jp.minimum(old[key], loads))
        m["foot_slip_max_m_s"] = jp.maximum(old["foot_slip_max_m_s"], jp.maximum(
            jp.max(applied.foot_slip, axis=2), jp.max(end.foot_slip, axis=2)))
        m["hand_load_max_N"] = jp.maximum(old["hand_load_max_N"], jp.maximum(applied.hand_load, end.hand_load))
        capacity = self.grip_capacity*self.quality[previous.source[:, :2]]*current.stamina
        m["hand_capacity_min_N"] = jp.where((old["intervals"] == 0)[:, None], capacity,
            jp.minimum(old["hand_capacity_min_N"], capacity))
        pelvis, rotation = endpoint.xpos[:, self.root_body], endpoint.xmat[:, self.root_body]
        root_dot = jp.abs(jp.sum(endpoint.qpos[:, 3:7]*local.origin_qpos[:, 3:7], axis=1))
        for name, value in (("root_displacement_max_m", jp.linalg.norm(endpoint.qpos[:, :3]-local.origin_qpos[:, :3], axis=1)),
                ("root_orientation_max_rad", 2.*jp.arccos(jp.clip(root_dot, 0., 1.))),
                ("pelvis_displacement_max_m", jp.linalg.norm(pelvis-local.origin_pelvis, axis=1)),
                ("pelvis_orientation_max_rad", _rotation_distance(rotation, local.origin_pelvis_rotation)),
                ("root_linear_speed_max_m_s", jp.linalg.norm(endpoint.qvel[:, :3], axis=1)),
                ("root_angular_speed_max_rad_s", jp.linalg.norm(endpoint.qvel[:, 3:6], axis=1)),
                ("joint_speed_max_rad_s", jp.max(jp.abs(endpoint.qvel[:, 6:]), axis=1))):
            m[name] = jp.maximum(old[name], value)
        m["root_translation_path_m"] += jp.linalg.norm(endpoint.qpos[:, :3]-pre.qpos[:, :3], axis=1)
        m["pelvis_translation_path_m"] += jp.linalg.norm(pelvis-pre.xpos[:, self.root_body], axis=1)
        dot = jp.abs(jp.sum(endpoint.qpos[:, 3:7]*pre.qpos[:, 3:7], axis=1))
        m["root_orientation_path_rad"] += 2.*jp.arccos(jp.clip(dot, 0., 1.))
        m["pelvis_orientation_path_rad"] += _rotation_distance(rotation, pre.xmat[:, self.root_body])
        acceleration = (endpoint.qvel[:, 6:]-previous.data.qvel[:, 6:])/dt
        raw_jerk = (acceleration-local.previous_acceleration)/dt
        filtered_jerk = (current.filtered_acceleration-previous.filtered_acceleration)/dt
        m["raw_joint_acceleration_rad_s2"] = acceleration
        for kind, jerk in (("raw", raw_jerk), ("filtered", filtered_jerk)):
            m[kind+"_joint_jerk_rad_s3"] = jp.where((old["intervals"] > 0)[:, None], jerk, 0.)
            key = kind+"_joint_jerk_squared_integral_rad2_s5"
            m[key] = old[key]+dt*jp.where(old["intervals"] > 0, jp.sum(jp.square(jerk), axis=1), 0.)
        feet_rotation = endpoint.geom_xmat[:, self.effector_geoms[2:]]
        yaw = _yaw(feet_rotation)
        delta = jp.arctan2(jp.sin(yaw-local.previous_foot_yaw), jp.cos(yaw-local.previous_foot_yaw))
        m["foot_yaw_accumulated_rad"] += delta
        absolute = local.origin_foot_yaw+m["foot_yaw_accumulated_rad"]
        m["foot_yaw_min_rad"] = jp.minimum(old["foot_yaw_min_rad"], absolute)
        m["foot_yaw_max_rad"] = jp.maximum(old["foot_yaw_max_rad"], absolute)
        m["foot_yaw_absolute_path_rad"] += jp.abs(delta)
        m["foot_rotation_path_rad"] += _rotation_distance(feet_rotation, pre.geom_xmat[:, self.effector_geoms[2:]])
        ff = self._feedforward(previous)
        position = self.kp*(current.reference-previous.data.qpos[:, 7:])
        velocity = self.kd*self.controller_spec["reference_velocity_scale"]*current.rate
        damping = -self.kd*previous.data.qvel[:, 6:]
        request = position+velocity+damping+ff
        m.update(motor_PD_position_Nm=position, motor_PD_reference_velocity_Nm=velocity,
            motor_PD_damping_Nm=damping, motor_fixed_feedforward_Nm=ff, motor_requested_torque_Nm=request,
            motor_applied_torque_Nm=torque, torque_measurement_valid=old["torque_measurement_valid"] & jp.all(jp.isfinite(torque), axis=1),
            motor_saturation_duration_s=old["motor_saturation_duration_s"]+dt*(jp.abs(request) > self.gear),
            final_joint_position_rad=endpoint.qpos[:, 7:], final_pelvis_position_m=pelvis, final_pelvis_rotation=rotation,
            final_foot_position_m=endpoint.geom_xpos[:, self.effector_geoms[2:]], final_foot_rotation=feet_rotation)
        m["perturb_duration_s"] += self._perturb_active(previous.ticks)*dt
        recovering = self.perturb & (previous.ticks >= 1050) & ~old["perturb_recovered"]
        recovery_ticks = jp.where(recovering & ready, old["recovery_ready_ticks"]+1, 0)
        recovered = recovering & (recovery_ticks >= 251)
        m["recovery_ready_ticks"] = recovery_ticks
        m["perturb_recovered"] |= recovered
        m["recovery_elapsed_s"] += recovering*dt
        m["recovery_at_s"] = jp.where(recovered, current.ticks*dt, old["recovery_at_s"])
        failure = jp.where(current.failure == 9, 0, current.failure)
        failure = jp.where((failure == 0) & (~valid | ~jp.all(jp.isfinite(torque), axis=1)), 13, failure)
        qualified = ready & (ready_ticks >= round(.5/dt))
        at_horizon = current.ticks >= self.horizon_ticks
        unload_qualified = qualified & (unload_ticks >= round(.5/dt)+1)
        redistribution_qualified = qualified & (redistribution_ticks >= round(.5/dt)+1)
        goal = redistribution_qualified if self.task_goal == "redistribution" else unload_qualified
        failure = jp.where((failure == 0) & at_horizon & ~goal, 14, failure)
        failure = jp.where(current.operational_abort, 0, failure)
        success = at_horizon & goal & (failure == 0) & ~current.operational_abort
        m.update(unload_qualified=unload_qualified & (failure == 0) & ~current.operational_abort,
            redistribution_qualified=redistribution_qualified & (failure == 0) & ~current.operational_abort)
        spec = self.reward_spec
        half = jp.maximum((self.ranges[:, 1]-self.ranges[:, 0])/2., ROM_EPS)
        relative = jp.nan_to_num((endpoint.qpos[:, 7:]-jp.mean(self.ranges, axis=1))/half,
            nan=1., posinf=1., neginf=-1.)
        envelope = jp.clip((jp.abs(relative)-.8)/.2, 0., 1.)
        speed = jp.clip(jp.nan_to_num(endpoint.qvel/jp.asarray([.02]*3+[.05]*3+[.1]*25),
            nan=10., posinf=10., neginf=-10.), -10., 10.)
        accel = jp.clip(jp.nan_to_num(current.filtered_acceleration/2., nan=10., posinf=10., neginf=-10.), -10., 10.)
        effort = jp.nan_to_num(2.*upper_effort+.2*all_effort, nan=25., posinf=25.)
        reward = jp.where(qualified, dt*(2.-effort), -2.*dt)
        if self.task_goal == "redistribution":
            bonus = spec["redistribution_per_s"]*m["redistribution_qualified"]
            measurable = ready & force_valid & (failure == 0)
        else:
            bonus = spec["unload_per_s"]*(window >= .5)
            measurable = ready
        reward += dt*(bonus+spec["force_reduction_per_s"]
            *jp.where(measurable, jp.clip(m["target_force_reduction_fraction"], 0., 1.), 0.))
        reward -= dt*(.1*jp.mean(jp.square(envelope), axis=1)+.05*(jp.sum(jp.square(speed[:, :6]), axis=1)
            + jp.mean(jp.square(speed[:, 6:]), axis=1))+.02*jp.mean(jp.square(accel), axis=1))
        reward -= spec["work_per_J"]*jp.nan_to_num(current.work-previous.work, posinf=0., neginf=0.)
        reward -= .005*dt*m["action_difference_squared"]
        reward -= (failure > 0)*(100.+50.*jp.maximum(self.horizon_s-current.ticks*dt, 0.))
        reward = jp.where(current.operational_abort, 0., jp.nan_to_num(reward, nan=-100., posinf=-100., neginf=-100.))
        m["raw_episode_return"] += reward
        reward *= spec["learning_reward_scale"]
        m["episode_return"] += reward
        # No transfer/recontact acquisition is required for success. Retain the
        # base one-way source-recontact failure gate and original support IDs.
        return current._replace(stance=local._replace(metrics=m, previous_acceleration=acceleration, previous_foot_yaw=yaw),
            reward=reward, failure=failure, success=success, done=(failure > 0) | success | current.operational_abort,
            assigned=previous.source, source=previous.source, goals=previous.source, moving=previous.moving,
            ready_ticks=ready_ticks, ready_previous=ready, skill_complete=jp.zeros(self.nworld, bool))

    def _geometry_goal(self, s, endpoint, sample):
        rotation, position = endpoint.xmat[:, self.root_body], endpoint.xpos[:, self.root_body]
        def body(values):
            return jp.einsum("nji,nlj->nli", rotation, values)
        contacts = s.source
        anchors = body(self.weight_shift_region_anchors[contacts]-position[:, None])
        normals = body(self.weight_shift_region_normals[contacts])
        support = body(self.weight_shift_region_support[contacts])
        geometry = jp.concatenate((anchors, normals, support, self.weight_shift_region_sizes[contacts],
            self.weight_shift_region_shapes[contacts]), axis=2).reshape(self.nworld, 56)
        present = jp.concatenate((sample.hand_active > 0, sample.assembled_contacts[:, 2:] > 0), axis=1)
        valid = self._support_parts(sample, contacts, s.stamina) & (~sample.bad_contact & ~sample.overflow)[:, None]
        slip = jp.concatenate((jp.zeros((self.nworld, 2)), jp.max(sample.foot_slip, axis=2)), axis=1)
        measured = jp.concatenate((present[:, :, None], valid[:, :, None], body(sample.external_world), slip[:, :, None]), axis=2)
        goal = jp.stack((jp.full(self.nworld, self.target_ratio),
            jp.full(self.nworld, 0. if self.task_goal == "redistribution" else .0002), jp.full(self.nworld, .5),
            s.stance.metrics["lateral_command_m"]), axis=1)
        return jp.concatenate((geometry, measured.reshape(self.nworld, 24), jax.nn.one_hot(s.moving-2, 2), goal), axis=1)

    def _observe(self, s, endpoint, measurement):
        if self._preparing:
            return GpuStanceEnv._observe(self, s, endpoint, measurement)
        base = GpuClimbingEnv._observe(self, s, endpoint, measurement)
        m = s.stance.metrics
        # Keep the inherited body/reference/fatigue slots and their offsets. The
        # legacy resting height context is informational, not a task goal gate.
        goal = jp.full((self.nworld, 1), self._rest_observation_spec["pelvis_goal_z"])
        inherited = (self._bank_qpos[s.stance.start_index, 7:], m["controller_cached_feedforward_Nm"]/self.gear,
            jp.maximum(0., 1.-s.ticks[:, None]/self.horizon_ticks),
            self._perturb_active(s.ticks)[:, None].astype(jp.float32),
            jp.concatenate((goal, goal-endpoint.xpos[:, self.root_body, 2:3],
                jp.maximum(0., self._rest_observation_spec["reach_s"]-s.ticks[:, None]*self.dt)), axis=1))
        commands = jp.stack((m["lateral_command_m"], s.support_fraction, m["clearance_command_m"]), axis=1)
        status = jp.stack((m["mapper_valid"], m["mapper_valid_fraction"]), axis=1)
        cache = jp.concatenate((m["controller_cached_low_Nm"]/self.gear, m["controller_cached_high_Nm"]/self.gear), axis=1)
        cache_status = jp.stack((m["controller_low_valid"], m["controller_high_valid"],
            m["controller_allocation_last_tick"]*self.dt,
            (s.ticks-m["controller_allocation_last_tick"])*self.dt), axis=1)
        extra = (self._geometry_goal(s, endpoint, measurement), commands, m["raw_action"],
            m["mapper_target_reference"], m["mapper_virtual_root_position"], status, cache, cache_status)
        return base._replace(obs=jp.concatenate((base.obs, *inherited, *extra), axis=1))

    def summarize(self, state):
        if self._preparing:
            return super().summarize(state)
        m = state.stance.metrics
        duration = jp.maximum(m["duration_s"], self.dt)
        values = dict(m, start_index=state.stance.start_index, episode=state.stance.episode,
            success=state.success, failure=state.failure, done=state.done, operational_abort=state.operational_abort,
            actual_duration_s=state.ticks*self.dt, readiness_s=state.ready_ticks*self.dt,
            support_fraction=state.support_fraction, support_request=state.support_request, work_J=state.work,
            jerk_difference_samples=jp.maximum(m["intervals"]-1, 0),
            valid_support_fraction=m["valid_contact_s"]/duration, stable_fraction=m["stable_s"]/duration,
            completed_horizon=state.success & (state.ticks >= self.horizon_ticks),
            redistribution_success=state.success & (self.task_goal == "redistribution"),
            unload_success=state.success & (self.task_goal == "unload"),
            motor_torque_RMS_Nm=jp.sqrt(m["motor_torque_squared_integral_Nm2_s"]/duration[:, None]),
            all_motor_normalized_torque_squared_time_mean=m["all_motor_normalized_torque_squared_integral_s"]/duration,
            upper_motor_normalized_torque_squared_time_mean=m["upper_motor_normalized_torque_squared_integral_s"]/duration,
            mean_external_support_applied_N=m["external_support_applied_impulse_Ns"]/duration[:, None, None],
            mean_external_support_endpoint_N=m["external_support_endpoint_impulse_Ns"]/duration[:, None, None])
        result = {k: np.asarray(v).tolist() for k, v in values.items()}
        result["target_foot"] = [LIMBS[int(i)] for i in np.asarray(state.moving)]
        result["start_id"] = [self.starts[int(i)]["id"] for i in np.asarray(state.stance.start_index)]
        result["task_goal"] = [self.task_goal]*self.nworld
        result["readiness_contract"] = [self.readiness_contract]*self.nworld
        result["unload_window"] = [dict(duration_s=float(m["unload_window_s"][i]),
            gap_min_m=float(m["unload_gap_min_m"][i]), normal_force_max_N=float(m["unload_normal_max_N"][i]),
            resultant_force_max_N=float(m["unload_resultant_max_N"][i]), assembled_contacts_max=int(m["unload_contacts_max"][i]),
            other_three_valid_fraction=float(m["unload_ticks"][i] > 0), ready_s=float(m["unload_window_s"][i]),
            both_epochs_measured=True) for i in range(self.nworld)]
        def finite(value):
            if isinstance(value, dict):
                return {k: finite(v) for k, v in value.items()}
            if isinstance(value, list):
                return [finite(v) for v in value]
            return None if isinstance(value, float) and not math.isfinite(value) else value
        return finite(result)
