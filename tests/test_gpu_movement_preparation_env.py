"""Guarded CPU-JAX/fake integration only; no engines or physical qualification."""
import copy
import os
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Movement preparation tests require CPU JAX")

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.gpu_env import GpuClimbingEnv, motor_reference
from boulder_v1.gpu_movement_preparation_env import (GpuMovementPreparationEnv, OBSERVATION_SIZE,
    ABI, OBSERVATION_VERSION, REWARD_VERSION, PhysicalController)
from boulder_v1.gpu_weight_shift_env import GpuWeightShiftEnv
from boulder_v1.movement_preparation import goal_arrays, goal_id, movement_reward_spec, validate_goal
from scripts.stage2_policy import OBSERVATION_BLOCKS
from tests import test_gpu_bilateral_shift_env as frozen
from tests import test_gpu_weight_shift_env as measured


def goal(foot="LF", objective="redistribution", target_x=0.):
    return validate_goal(dict(schema="movement_preparation_goal_v1", id=f"{objective}-{foot}",
        scenario="rest" if objective == "rest" else "cross_body", objective=objective,
        target_foot=foot, preparation_region=dict(limb="PELVIS", center_m3=[target_x, 0., .8],
            normal3=[0., -1., 0.], half_size_m3=[1., 1., 1.])))


class MovementEnvironmentTests(unittest.TestCase):
    setUpClass = classmethod(measured.WeightShiftTests.setUpClass.__func__)
    setUp = measured.WeightShiftTests.setUp
    advance = measured.WeightShiftTests.advance
    target_load = measured.WeightShiftTests.target_load
    fake_mapper = measured.WeightShiftTests.fake_mapper
    unloaded = measured.WeightShiftTests.unloaded

    def fixture(self, objective="redistribution", interface="motor_rates", reward_profile="v1"):
        original, _, sample = frozen.BilateralTests().fixture(task_goal="unload")
        env = object.__new__(GpuMovementPreparationEnv)
        env.__dict__.update(original.__dict__)
        env._preparing, env._preparation_ready = False, True
        env.action_interface = interface
        env.active_actions = 26 if interface == "motor_rates" else 3
        env.movement_goals = [goal("LF", objective), goal("RF", objective)]
        env.movement_goal_ids = [goal_id(value) for value in env.movement_goals]
        env.goal_arrays = goal_arrays(env.movement_goals, xp=jp)
        offset = 47 + 36
        env.observation_layout = {"bilateral_task": [47, offset]}
        for name, size in OBSERVATION_BLOCKS:
            env.observation_layout[name] = [offset, offset+size]
            offset += size
        env.observation_layout["movement_preparation_goal"] = [0, 47]
        env.observation_size = OBSERVATION_SIZE
        env.reward_profile = reward_profile
        env.movement_reward_spec = movement_reward_spec(reward_profile)
        env.reward_spec = dict(original.reward_spec, **env.movement_reward_spec)
        env._geometry_ready = lambda data: (jp.ones(2, bool), jp.ones(2)*.1, jp.ones(2, bool))
        state = env._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(8), 2),
            jp.zeros(2, jp.int32), prepared=True)
        m = dict(state.stance.metrics, intervals=jp.ones(2, jp.int32),
            target_force_initial_N=jp.full(2, 200.), target_force_applied_N=jp.full(2, 200.),
            target_force_endpoint_N=jp.full(2, 200.))
        return env, state._replace(stance=state.stance._replace(metrics=m)), sample

    def test_new_goal_context_and_target_foot_are_observable_without_changing_physics(self):
        env, state, sample = self.fixture()
        self.assertEqual(state.obs.shape, (2, 718))
        np.testing.assert_array_equal(state.moving, [2, 3])
        self.assertFalse(np.array_equal(state.obs[0, :47], state.obs[1, :47]))
        np.testing.assert_array_equal(state.reference, env._bank_qpos[state.stance.start_index, 7:])
        original = np.array(state.data.qpos)
        changed = [goal("LF", target_x=.6), goal("RF", target_x=-.6)]
        env.goal_arrays = goal_arrays(changed, xp=jp)
        after = env._observe(state, state.data, sample)
        self.assertFalse(np.array_equal(state.obs[:, :47], after.obs[:, :47]))
        np.testing.assert_array_equal(after.data.qpos, original)

    def test_constructor_versions_all_contracts_without_constructing_a_physical_owner(self):
        def parent(owner, **kwargs):
            self.assertEqual(kwargs["target_foot"], "alternating")
            self.assertEqual(kwargs["task_goal"], "unload")
            self.assertNotIn("reward_profile", kwargs)
            self.assertFalse(owner._preparation_ready)
            owner.native = S(joint=lambda name: S(id={
                "left_shoulder_pitch": 0, "right_shoulder_pitch": 1,
                "left_hip_pitch": 2, "right_hip_pitch": 3}[name]))
            offset = 36
            owner.observation_layout = {"bilateral_task": [0, offset]}
            for name, size in OBSERVATION_BLOCKS:
                owner.observation_layout[name] = [offset, offset+size]
                offset += size
            owner.reward_spec = dict(learning_reward_scale=.02)
            owner.contracts = dict(normalization_abi="old", task_goal="unload", target_ratio=0.,
                effort_reward="discarded", redistribution_qualification=dict(target_force_ratio_max=.5),
                controller=dict(foot_tracking=dict(enabled=True), task_goal="unload", target_ratio=0.,
                    positive_lateral_intent="old_direction", rate_scales=[1., 1., 1.]))
            owner.identity = dict(normalization_abi="old", stance_reward_version="old", task_goal="unload")
        with patch.object(PhysicalController, "__init__", parent):
            for interface, active, profile in (("motor_rates", 26, "v1"), ("posture_goals", 3, "v1"),
                    ("posture_rates", 3, "v1"), ("motor_rates", 26, "progress_v2"),
                    ("posture_goals", 3, "progress_v2"), ("posture_rates", 3, "progress_v2")):
                env = GpuMovementPreparationEnv(nworld=2, goals=[goal()], action_interface=interface,
                    **({} if profile == "v1" else dict(reward_profile=profile, reward_scale=.03)))
                spec = movement_reward_spec(profile, .02 if profile == "v1" else .03)
                self.assertEqual(env.observation_size, 718)
                self.assertEqual(env.contracts["abi"], ABI)
                self.assertEqual(env.contracts["normalization_abi"], OBSERVATION_VERSION)
                self.assertEqual(env.identity["normalization_abi"], OBSERVATION_VERSION)
                self.assertEqual(env.identity["stance_reward_version"], spec["id"])
                self.assertEqual(env.contracts["reward_spec"], spec)
                self.assertEqual(env.identity["reward_spec"], spec)
                self.assertEqual(env.movement_reward_spec, spec)
                self.assertEqual(env.reward_spec, dict(spec, legacy_plumbing_reward_discarded=True))
                self.assertEqual(env.contracts["task_goal"], "per_goal_objective")
                self.assertEqual(env.contracts["perturbation"]["enabled"], False)
                self.assertEqual(env.contracts["perturbation"]["capacity_fraction"], .05)
                self.assertEqual(env.identity["task_goal"], "per_goal_objective")
                self.assertNotIn("effort_reward", env.contracts)
                self.assertNotIn("redistribution_qualification", env.contracts)
                self.assertEqual(env.contracts["active_actions"], active)
                controller = env.contracts["controller"]
                self.assertNotIn("positive_lateral_intent", controller)
                if interface == "posture_rates":
                    self.assertEqual(controller["rate_scales"], [.025, .5, .01])
                    self.assertEqual(controller["coordinates"], ["signed_world_lateral_goal_rate",
                        "target_support_intent_rate", "normal_clearance_rate"])
                    self.assertEqual(controller["zero_goal"], "zero_rates_hold_current_posture_commands_and_support_fraction")
                else:
                    self.assertNotIn("rate_scales", controller)
                self.assertEqual(controller["task_goal"], "per_goal_objective")
                self.assertEqual(controller["target_ratio"], "per_goal_desired_force_ratio")
                if interface == "motor_rates":
                    self.assertEqual(controller["geometric_reference"], "none_actor_integrates_all_hinge_references")
                self.assertEqual(controller["likelihood_channels"], list(range(active)))
                self.assertEqual(controller["normalized_action_bounds"], [[-1., 1.], [0., 1.], [0., 1.]]
                    if interface == "posture_goals" else [[-1., 1.]]*active)
                self.assertEqual(controller["unused_channels"], "none" if active == 26 else "3:26_ignored_even_if_nonfinite")
                if active == 3:
                    self.assertEqual(controller["command_bounds"], [[-.1, .1], [0., 1.], [0., .01]])
                self.assertEqual(controller["foot_tracking"]["enabled"], interface != "motor_rates")
                self.assertEqual(controller["foot_tracking"]["gate"], "positive_clearance_and_live_unload_only")
                self.assertEqual(controller["foot_pose_servo_enabled"], interface != "motor_rates")
                self.assertEqual(env.identity["active_actions"], active)
                self.assertEqual(controller["technique"], "not_prescribed")
                self.assertEqual(env.identity["weight_shift_controller"], controller)
                self.assertEqual(env.observation_layout["movement_preparation_goal"], [0, 47])
                self.assertEqual(max(hi for lo, hi in env.observation_layout.values()), 718)
        with patch.object(PhysicalController, "__init__", side_effect=AssertionError("No backend")):
            for kwargs in (dict(goals=[]), dict(goals=[goal()]*3), dict(goals=[goal()], horizon_s=.4),
                    dict(goals=[goal()], action_interface="scripted_pose"),
                    dict(goals=[goal()], reward_profile="v2"),
                    dict(goals=[goal() | dict(stable_window_s=10.)]),
                    dict(goals=[goal() | dict(stable_window_s=9.999)])):
                with self.assertRaises(ValueError):
                    GpuMovementPreparationEnv(nworld=2, **kwargs)

    def test_explicit_goal_foot_overrides_alternating_reset_and_baseline(self):
        env, state, _ = self.fixture()
        env.movement_goals = [goal("RF"), goal("LF")]
        env.goal_arrays = goal_arrays(env.movement_goals, xp=jp)
        reset = jax.jit(lambda: env._make_state(jp.arange(2),
            jax.random.split(jax.random.PRNGKey(3), 2), jp.zeros(2, jp.int32), prepared=True))()
        np.testing.assert_array_equal(reset.moving, [3, 2])
        np.testing.assert_array_equal(reset.stance.metrics["target_foot_index"], [1, 0])
        np.testing.assert_array_equal(reset.stance.metrics["target_force_initial_N"], 0.)
        sample = self.target_load(reset, env.measure(None), jp.array([40., 60.]))
        after = self.advance(env, reset, sample)
        np.testing.assert_array_equal(after.stance.metrics["target_force_initial_N"], [40., 60.])
        np.testing.assert_array_equal(reset.data.qpos, state.data.qpos)

    def test_actual_anchor_outer_reach_and_region_are_jittable_not_landing_certificates(self):
        env, state, _ = self.fixture()
        env._reach_joints = jp.arange(4)
        env._reach_bounds = jp.array([.62, .62, .92, .92, 0.])
        contact = dict(goal(), readiness_scope="outer_reach_only", next_contact=dict(limb="LH", position_m3=[.5, 0., 0.],
            normal3=[0., -1., 0.], half_size_m3=[.04]*3))
        del contact["preparation_region"]
        region = goal("RF", target_x=0.)
        env.goal_arrays = goal_arrays([contact, region], xp=jp)
        data = S(xanchor=jp.zeros((2, 4, 3)), xpos=state.data.xpos.at[:, env.root_body].set(0.))
        ready, margin, inside = jax.jit(lambda anchors, positions:
            GpuMovementPreparationEnv._geometry_ready(env, S(xanchor=anchors, xpos=positions)))(data.xanchor, data.xpos)
        np.testing.assert_array_equal(ready, [True, True])
        self.assertAlmostEqual(float(margin[0]), .12, places=6)
        data.xanchor = data.xanchor.at[0, 0, 0].set(-.2)
        data.xpos = data.xpos.at[1, env.root_body, 0].set(2.)
        ready, margin, inside = GpuMovementPreparationEnv._geometry_ready(env, data)
        np.testing.assert_array_equal(ready, [False, False])
        self.assertLess(float(margin[0]), 0.)
        data.xanchor = data.xanchor.at[0, 0, 0].set(jp.nan)
        ready, _, _ = GpuMovementPreparationEnv._geometry_ready(env, data)
        self.assertFalse(bool(ready[0]))

    def test_free_motor_authority_keeps_hip_rotation_and_signed_rates(self):
        env, state, _ = self.fixture()
        action = jp.zeros((2, 26)).at[:, 0].set(-.6).at[:, 15].set(.7).at[:, 25].set(.5)
        captured = []
        with patch.object(env, "_refresh_feedforward", side_effect=lambda s: s), \
                patch.object(GpuClimbingEnv, "_native", side_effect=lambda owner, s, a: captured.append(a) or s):
            after = env._native(state, action)
        np.testing.assert_array_equal(captured[0], action)
        np.testing.assert_allclose(after.support_fraction, np.asarray(state.support_fraction)-.0005)
        np.testing.assert_array_equal(after.data.qpos, state.data.qpos)
        np.testing.assert_array_equal(after.reference, state.reference)
        self.assertTrue(all(np.all(np.asarray(value) == 0.) for value in env._foot_tracking(after, after.data)))

    def test_signed_primitive_can_move_either_way_without_supportward_rectification(self):
        env, state, _ = self.fixture(interface="posture_goals")
        with self.fake_mapper(), patch.object(env, "_refresh_feedforward", side_effect=lambda s: s), \
                patch.object(GpuClimbingEnv, "_native", side_effect=lambda owner, s, a: s):
            left = env._native(state, jp.zeros((2, 26)).at[:, 0].set(-.5))
            right = env._native(state, jp.zeros((2, 26)).at[:, 0].set(.5))
        self.assertTrue(np.all(np.asarray(left.stance.metrics["lateral_command_m"]) < 0))
        self.assertTrue(np.all(np.asarray(right.stance.metrics["lateral_command_m"]) > 0))

    def test_posture_rates_forward_the_original_carrier_directly_to_world_decoder(self):
        env, state, _ = self.fixture(interface="posture_rates")
        with patch.object(GpuWeightShiftEnv, "_native", return_value=state) as decoder, \
                patch.object(PhysicalController, "_native", side_effect=AssertionError("No supportward transform")):
            for inactive in (jp.nan, jp.inf, -jp.inf):
                action = jp.full((2, 26), inactive).at[:, :3].set(jp.array([-.6, .4, -.8]))
                self.assertIs(env._native(state, action), state)
                self.assertIs(decoder.call_args.args[0], env)
                self.assertIs(decoder.call_args.args[1], state)
                self.assertIs(decoder.call_args.args[2], action)
            with self.assertRaises(ValueError):
                env._native(state, jp.zeros((2, 3)))

    def test_world_signed_posture_rates_match_frozen_decoder_and_real_integrators(self):
        env, state, _ = self.fixture(interface="posture_rates")
        self.assertIs(GpuMovementPreparationEnv._reference_action, GpuWeightShiftEnv._reference_action)
        self.assertIs(GpuMovementPreparationEnv._refresh_feedforward, GpuWeightShiftEnv._refresh_feedforward)
        state = state._replace(support_fraction=jp.array([.6, .4]),
            stance=state.stance._replace(metrics=dict(state.stance.metrics,
                lateral_command_m=jp.array([.01, -.01]), clearance_command_m=jp.array([.004, .006]))))

        def owner(e, s, action):
            bounded = jp.clip(jp.nan_to_num(action), -1., 1.)
            ref, rate, _ = motor_reference(s.reference, s.rate, e._reference_action(bounded[:, :25]), e.ranges, e.dt)
            return s._replace(reference=ref, rate=rate, previous_action=bounded, support_request=bounded[:, 25])

        with patch.object(GpuClimbingEnv, "_native", owner), \
                patch.object(env, "_refresh_feedforward", side_effect=lambda s: s), \
                patch.object(PhysicalController, "_native", side_effect=AssertionError("No supportward transform")):
            child = jax.jit(env._native)
            parent = jax.jit(lambda s, a: GpuWeightShiftEnv._native(env, s, a))
            for inactive in (jp.nan, jp.inf, -jp.inf):
                for sign in (-1., 1.):
                    action = jp.full((2, 26), inactive).at[:, :3].set(sign*jp.array([.6, .4, .8]))
                    after, expected = child(state, action), parent(state, action)
                    for actual, original in zip(jax.tree.leaves(after), jax.tree.leaves(expected)):
                        np.testing.assert_array_equal(actual, original)
                    m = after.stance.metrics
                    np.testing.assert_allclose(m["raw_action"], action[:, :3])
                    np.testing.assert_allclose(m["lateral_command_m"]-state.stance.metrics["lateral_command_m"],
                        sign*.6*.025*env.dt, atol=1e-9)
                    np.testing.assert_allclose(after.support_fraction-state.support_fraction, -sign*.4*.5*env.dt, atol=3e-8)
                    np.testing.assert_allclose(m["clearance_command_m"]-state.stance.metrics["clearance_command_m"],
                        sign*.8*.01*env.dt, atol=1e-9)
                    self.assertTrue(np.all(np.isfinite(after.previous_action)))
                    self.assertTrue(np.all(np.isfinite(after.reference)))
                    np.testing.assert_array_equal(after.data.qpos, state.data.qpos)
                    held = child(after, jp.full((2, 26), inactive).at[:, :3].set(0.))
                    np.testing.assert_array_equal(held.stance.metrics["lateral_command_m"], m["lateral_command_m"])
                    np.testing.assert_array_equal(held.stance.metrics["clearance_command_m"], m["clearance_command_m"])
                    np.testing.assert_array_equal(held.support_fraction, after.support_fraction)

    def test_posture_tracking_retains_positive_clearance_v2_gate_and_bounds(self):
        helper = frozen.BilateralTests()
        for interface, clearance in (("posture_goals", 0.), ("posture_goals", .005),
                ("posture_rates", 0.), ("posture_rates", .005)):
            env, state, _ = self.fixture(interface=interface)
            state = helper.tracking_state(env, state, clearance=clearance)
            cold = env.weight_shift_foot_rotations[state.stance.start_index]
            rotation = jp.asarray(helper.rotation("x", .2), jp.float32)@cold
            state = state._replace(data=state.data.replace(
                geom_xmat=state.data.geom_xmat.at[:, env.effector_geoms[2:]].set(rotation),
                site_xpos=state.data.site_xpos.at[:, env.effectors[2:]].add(jp.array([-.1, 0., -.1]))))
            before = copy.deepcopy(state)
            result = jax.jit(env._foot_tracking)(state, state.data)
            expected = jax.jit(lambda s, pre: PhysicalController._foot_tracking(env, s, pre))(state, state.data)
            for actual, original in zip(result, expected):
                np.testing.assert_array_equal(actual, original)
            if clearance == 0.:
                for value in result:
                    np.testing.assert_array_equal(value, 0.)
                continue
            motor, force, error, moment, angle, tangent = result
            world, foot = jp.arange(2), state.moving-2
            self.assertTrue(np.all(np.asarray(motor) != 0.))
            np.testing.assert_array_equal(force[world, foot], 80.)
            np.testing.assert_array_equal(force[world, 1-foot], 0.)
            np.testing.assert_allclose(error[world, foot], .1+clearance, atol=1e-8)
            np.testing.assert_allclose(jp.linalg.norm(moment, axis=-1), 5., atol=1e-6)
            self.assertTrue(np.all(np.asarray(angle) > 0.))
            np.testing.assert_allclose(tangent[world, foot], [[20., 0., 0.]]*2, atol=1e-6)
            np.testing.assert_array_equal(tangent[world, 1-foot], 0.)
            raised = state.data.replace(site_xpos=state.data.site_xpos.at[:, env.effectors[2:], 2].add(.2))
            np.testing.assert_array_equal(env._foot_tracking(state, raised)[1][world, foot], -30.)
            no_motor = state.data.replace(cdof=state.data.cdof.at[:, 6:31].set(0.).at[:, :6].multiply(1000.))
            np.testing.assert_array_equal(env._foot_tracking(state, no_motor)[0], 0.)
            for original, after in zip(jax.tree.leaves(before), jax.tree.leaves(state)):
                np.testing.assert_array_equal(after, original)

    def test_inherited_posture_control_and_decomposition_track_only_positive_clearance(self):
        self.assertIs(GpuMovementPreparationEnv.motor_control, PhysicalController.motor_control)
        helper = frozen.BilateralTests()
        for interface, clearance in (("posture_goals", 0.), ("posture_goals", .005),
                ("posture_rates", 0.), ("posture_rates", .005)):
            env, state, sample = self.fixture(interface=interface)
            lateral, fraction = .03, .6
            state = helper.tracking_state(env, state, clearance=clearance)
            rotation = jp.asarray(helper.rotation("x", .02), jp.float32)@env.weight_shift_foot_rotations[state.stance.start_index]
            state = state._replace(support_fraction=jp.full(2, fraction),
                stance=state.stance._replace(metrics=dict(state.stance.metrics, lateral_command_m=jp.full(2, lateral))),
                data=state.data.replace(cdof=state.data.cdof.at[:, 6:, 5].set(.5).at[:, 6, 0].set(1.),
                    geom_xmat=state.data.geom_xmat.at[:, env.effector_geoms[2:]].set(rotation),
                    site_xpos=state.data.site_xpos.at[:, env.effectors[2:]].add(jp.array([-.006, 0., -.005]))))
            ref, rate, action = state.reference-.8, state.rate+.01, jp.zeros((2, 26))
            args = (state, state.data, sample, ref, rate, action, state.admitted)
            control, support, valid = jax.jit(env.motor_control)(*args)
            parent = GpuWeightShiftEnv.motor_control(env, *args)
            tracking = env._foot_tracking(state, state.data)
            motor = tracking[0]
            if clearance > 0.:
                self.assertTrue(np.all(np.linalg.norm(motor, axis=1) > 0.))
                self.assertFalse(np.allclose(control, parent[0]))
                self.assertFalse(np.allclose(control, jp.clip(parent[0]+motor/env.gear, -1., 1.)))
            else:
                np.testing.assert_array_equal(motor, 0.)
                np.testing.assert_allclose(control, parent[0], atol=1e-7)
            expected = (env.kp*(ref-state.data.qpos[:, 7:])
                +env.kd*(env.controller_spec["reference_velocity_scale"]*rate-state.data.qvel[:, 6:])
                +env._feedforward(state))+motor
            np.testing.assert_allclose(control, jp.clip(expected/env.gear, -1., 1.), atol=1e-7)
            np.testing.assert_array_equal(support, parent[1])
            np.testing.assert_array_equal(valid, parent[2])
            current = state._replace(reference=ref, rate=rate, ticks=state.ticks+1,
                data=state.data.replace(ctrl=control, qfrc_actuator=state.data.qfrc_actuator.at[:, 6:].set(control*env.gear)))
            after = jax.jit(env._native_transition)(state, current, state.data, sample, current.data, sample)
            m = after.stance.metrics
            for name, value in zip(("foot_tracking_motor_Nm", "tracking_force_N", "foot_tracking_error_m",
                    "orientation_moment_Nm", "angular_error_rad", "tangent_force_N"), tracking):
                np.testing.assert_allclose(m[name], value, atol=1e-6)
            np.testing.assert_allclose(m["motor_fixed_feedforward_Nm"], env._feedforward(state)+motor, atol=1e-6)
            np.testing.assert_allclose(m["motor_requested_torque_Nm"], expected, atol=1e-6)
            np.testing.assert_allclose(m["motor_PD_position_Nm"]+m["motor_PD_reference_velocity_Nm"]
                +m["motor_PD_damping_Nm"]+m["motor_fixed_feedforward_Nm"], expected, atol=1e-6)
            np.testing.assert_array_equal(m["motor_saturation_duration_s"], env.dt*(jp.abs(expected) > env.gear))
            np.testing.assert_array_equal(m["motor_applied_torque_Nm"], current.data.qfrc_actuator[:, 6:])
            np.testing.assert_array_equal(m["clearance_command_m"], state.stance.metrics["clearance_command_m"])
            np.testing.assert_array_equal(after.data.qfrc_actuator[:, :6], 0.)
            np.testing.assert_array_equal(after.data.qfrc_applied, 0.)
            np.testing.assert_array_equal(after.data.xfrc_applied, 0.)
            np.testing.assert_array_equal(after.data.eq_active, state.data.eq_active)
            # Exercise the real interval owner with fake physics, not just diagnostics.
            hold = (action.at[:, :3].set(jp.array([lateral/.1, 1.-fraction, clearance/.01]))
                if interface == "posture_goals" else action)
            with self.fake_mapper(), patch.object(env, "_refresh_feedforward", side_effect=lambda s: s):
                stepped = jax.jit(env._native)(state, hold)
            actual = stepped.stance.metrics
            np.testing.assert_allclose(stepped.data.ctrl,
                jp.clip(actual["motor_requested_torque_Nm"]/env.gear, -1., 1.), atol=1e-7)
            np.testing.assert_allclose(actual["foot_tracking_motor_Nm"], motor, atol=1e-6)
            np.testing.assert_allclose(stepped.data.qfrc_actuator[:, 6:], stepped.data.ctrl*env.gear)
            if clearance == 0.:
                np.testing.assert_array_equal(actual["clearance_command_m"], 0.)

    def test_terminal_posture_worlds_get_no_tracking_and_keep_parent_control(self):
        helper = frozen.BilateralTests()
        for interface, clearance in (("posture_goals", 0.), ("posture_goals", .005),
                ("posture_rates", 0.), ("posture_rates", .005)):
            env, state, sample = self.fixture(interface=interface)
            state = helper.tracking_state(env, state, clearance=clearance)
            state = state._replace(done=jp.array([True, False]), operational_abort=jp.array([False, True]),
                data=state.data.replace(site_xpos=state.data.site_xpos.at[:, env.effectors[2:], 2].add(-.1)))
            for value in jax.jit(env._foot_tracking)(state, state.data):
                np.testing.assert_array_equal(value, 0.)
            args = (state, state.data, sample, state.reference-.4, state.rate, jp.zeros((2, 26)), state.admitted)
            parent = jax.jit(lambda *values: GpuWeightShiftEnv.motor_control(env, *values))(*args)
            for actual, expected in zip(jax.jit(env.motor_control)(*args), parent):
                np.testing.assert_array_equal(actual, expected)
            after = self.advance(env, state, sample, torque=.8)
            for name, value in state.stance.metrics.items():
                np.testing.assert_array_equal(after.stance.metrics[name], value, err_msg=name)

    def test_full_motor_control_and_preparation_delegation_are_unchanged(self):
        for clearance in (0., .005):
            env, state, sample = self.fixture()
            state = frozen.BilateralTests().tracking_state(env, state, clearance=clearance)
            state = state._replace(data=state.data.replace(
                site_xpos=state.data.site_xpos.at[:, env.effectors[2:], 2].add(-.1)))
            for value in jax.jit(env._foot_tracking)(state, state.data):
                np.testing.assert_array_equal(value, 0.)
            args = (state, state.data, sample, state.reference+.02, state.rate+.01, jp.zeros((2, 26)), state.admitted)
            parent = jax.jit(lambda *values: GpuWeightShiftEnv.motor_control(env, *values))(*args)
            for actual, expected in zip(jax.jit(env.motor_control)(*args), parent):
                np.testing.assert_array_equal(actual, expected)
        self.assertIs(GpuMovementPreparationEnv.motor_control, PhysicalController.motor_control)
        for interface in ("posture_goals", "posture_rates"):
            env.action_interface = interface
            for ready, preparing in ((False, False), (False, True), (True, True)):
                env._preparation_ready, env._preparing = ready, preparing
                parent_control, parent_tracking, parent_native = object(), object(), object()
                with patch.object(PhysicalController, "motor_control", return_value=parent_control) as control, \
                        patch.object(PhysicalController, "_foot_tracking", return_value=parent_tracking) as tracking, \
                        patch.object(PhysicalController, "_native", return_value=parent_native) as native:
                    self.assertIs(env.motor_control(*args), parent_control)
                    self.assertIs(env._foot_tracking(state, state.data), parent_tracking)
                    self.assertIs(env._native(state, args[5]), parent_native)
                    control.assert_called_once_with(*args)
                    tracking.assert_called_once_with(state, state.data)
                    native.assert_called_once_with(state, args[5])

    def test_nonfinite_active_commands_reach_the_original_failure_gate(self):
        for interface, columns in (("motor_rates", range(26)), ("posture_goals", range(3)), ("posture_rates", range(3))):
            env, state, _ = self.fixture(interface=interface)
            captured = []
            with self.fake_mapper(), patch.object(env, "_refresh_feedforward", side_effect=lambda s: s), \
                    patch.object(GpuClimbingEnv, "_native", side_effect=lambda owner, s, a: captured.append(a) or s):
                for column in columns:
                    for value in (jp.nan, jp.inf, -jp.inf):
                        env._native(state, jp.zeros((2, 26)).at[:, column].set(value))
                        self.assertFalse(np.all(np.isfinite(captured[-1])))
                if interface != "motor_rates":
                    env._native(state, jp.full((2, 26), jp.inf).at[:, :3].set(0.))
                    self.assertTrue(np.all(np.isfinite(captured[-1])))

    def test_outward_pelvis_motion_does_not_invalidate_real_force_relief(self):
        env, state, sample = self.fixture()
        state = state._replace(data=state.data.replace(qpos=state.data.qpos.at[:, 0].set(-.03)),
            ticks=jp.full(2, env.horizon_ticks-251, jp.int32))
        sample = self.target_load(state, sample, 50.)
        def run(s):
            return jax.lax.fori_loop(0, 251, lambda _, current: self.advance(env, current, sample), s)
        after = jax.jit(run)(state)
        np.testing.assert_array_equal(after.success, [True, True])
        np.testing.assert_array_equal(after.failure, [0, 0])
        np.testing.assert_array_equal(after.stance.metrics["unload_ticks"], [0, 0])
        self.assertTrue(np.all(np.asarray(after.stance.metrics["preparation_window_s"]) >= .5))

    def test_arm_loading_changes_quality_measurements_not_universal_reward(self):
        for profile in ("v1", "progress_v2"):
            env, state, sample = self.fixture(reward_profile=profile)
            sample = self.target_load(state, sample, 50.)
            low = self.advance(env, state, sample, torque=.1)
            high = self.advance(env, state, sample, torque=.5)
            np.testing.assert_array_equal(low.reward, high.reward)
            self.assertTrue(np.all(np.asarray(high.stance.metrics["phase_arm_effort_integral_s"]).sum(axis=1)
                > np.asarray(low.stance.metrics["phase_arm_effort_integral_s"]).sum(axis=1)))
            self.assertTrue(np.all(np.asarray(high.stance.metrics["movement_peak_motor_Nm"])
                > np.asarray(low.stance.metrics["movement_peak_motor_Nm"])))

    def test_preparation_and_transition_can_include_necessary_nonready_motion(self):
        env, state, sample = self.fixture()
        moving = self.advance(env, state, sample, velocity=.2)
        np.testing.assert_array_equal(moving.failure, [0, 0])
        np.testing.assert_array_equal(moving.stance.metrics["preparation_ticks"], [0, 0])
        self.assertTrue(np.all(np.asarray(moving.stance.metrics["phase_duration_s"])[:, :2].sum(axis=1) > 0))
        np.testing.assert_array_equal(moving.stance.metrics["phase_duration_s"][:, 2], 0.)
        unsafe = self.advance(env, state, sample, failure=3, velocity=1.1)
        np.testing.assert_array_equal(unsafe.failure, [3, 3])

    def test_geometry_readiness_is_required_but_does_not_claim_a_future_landing(self):
        env, state, sample = self.fixture()
        env._geometry_ready = lambda data: (jp.zeros(2, bool), jp.full(2, -.2), jp.zeros(2, bool))
        state = state._replace(ticks=jp.full(2, env.horizon_ticks-1, jp.int32))
        after = self.advance(env, state, self.target_load(state, sample, 50.))
        np.testing.assert_array_equal(after.success, [False, False])
        np.testing.assert_array_equal(after.failure, [14, 14])
        self.assertTrue(all(not value["target_landing_required"] for value in env.movement_goals))

    def test_rest_requires_the_fourth_support_and_never_clears_a_mechanical_failure(self):
        env, state, sample = self.fixture(objective="rest")
        missing = self.advance(env, state, self.target_load(state, sample, 0.))
        np.testing.assert_array_equal(missing.failure, [13, 13])
        for code in (1, 2, 3, 5, 6, 7, 10, 11, 12):
            after = self.advance(env, state, sample, failure=code)
            np.testing.assert_array_equal(after.failure, [code, code])

    def test_source_window_requires_both_epochs_all_four_actual_supports_and_stability(self):
        env, state, sample = self.fixture()
        after = jax.jit(lambda s: jax.lax.fori_loop(0, 251,
            lambda _, current: self.advance(env, current, sample), s))(state)
        np.testing.assert_allclose(after.stance.metrics["four_support_source_window_max_s"], .5)
        for kwargs in (dict(end=self.target_load(state, sample, 0.)), dict(velocity=.2), dict(failure=6)):
            stopped = self.advance(env, state, sample, **kwargs)
            np.testing.assert_array_equal(stopped.stance.metrics["four_support_source_window_max_s"], 0.)

    def test_rest_and_recovery_reach_stabilization_without_claiming_unload(self):
        for objective in ("rest", "recovery"):
            env, state, sample = self.fixture(objective=objective)
            state = state._replace(ticks=jp.full(2, env.horizon_ticks-251, jp.int32))
            after = jax.jit(lambda s: jax.lax.fori_loop(0, 251,
                lambda _, current: self.advance(env, current, sample, torque=.2), s))(state)
            np.testing.assert_array_equal(after.success, [True, True])
            np.testing.assert_array_equal(after.stance.metrics["movement_phase"], 2)
            self.assertTrue(np.all(np.asarray(after.stance.metrics["phase_duration_s"])[:, 2] > 0))
            report = env.summarize(after)
            self.assertEqual(report["task_success"], [True, True])
            self.assertEqual(report["unload_success"], [False, False])
            self.assertEqual(report["redistribution_success"], [False, False])

    def test_phase_totals_measure_full_motion_and_frozen_worlds_add_nothing(self):
        env, state, sample = self.fixture()
        first = self.advance(env, state, sample, torque=.1)
        after = self.advance(env, first, self.target_load(first, sample, 50.), torque=.3)
        m = after.stance.metrics
        np.testing.assert_allclose(np.asarray(m["phase_duration_s"]).sum(axis=1), m["duration_s"])
        report = env.summarize(after)
        self.assertEqual(report["unload_success"], [False, False])
        for world in range(2):
            total = report["quality_totals"][world]
            self.assertIsNone(total["final_stable_quality"])
            self.assertAlmostEqual(total["duration_s"], 2*env.dt)
            self.assertAlmostEqual(total["total_work_J"], .06, places=6)
            self.assertAlmostEqual(total["arm_normalized_integral_s"],
                env.dt*.4*float(jp.sum(env.upper_mask)), places=6)
            self.assertAlmostEqual(total["arm_absolute_integral_Nm_s"],
                env.dt*.4*float(jp.sum(env.gear*env.upper_mask)), places=5)
        frozen = after._replace(done=jp.ones(2, bool))
        again = self.advance(env, frozen, sample, torque=.8)
        for key in m:
            np.testing.assert_array_equal(again.stance.metrics[key], m[key], err_msg=key)
        np.testing.assert_array_equal(again.reward, 0.)

    def test_partial_relief_cannot_be_a_release_and_true_release_requires_both_epochs(self):
        env, state, sample = self.fixture(objective="unload")
        partial = self.advance(env, state, self.target_load(state, sample, .5))
        np.testing.assert_array_equal(partial.stance.metrics["preparation_ticks"], 0)
        empty = self.unloaded(env, state, sample)
        env._gap = lambda data, holds: jp.full((2, 4), .001)
        bad_endpoint = self.advance(env, state, empty, end=sample)
        np.testing.assert_array_equal(bad_endpoint.stance.metrics["preparation_ticks"], 0)
        motion = self.advance(env, state, empty, velocity=.2)
        np.testing.assert_array_equal(motion.failure, 0)
        np.testing.assert_array_equal(motion.stance.metrics["movement_phase"], 1)
        np.testing.assert_array_equal(motion.stance.metrics["preparation_ticks"], 0)
        np.testing.assert_array_equal(motion.stance.metrics["unload_ticks"], 0)
        state = state._replace(ticks=jp.full(2, env.horizon_ticks-251, jp.int32))
        after = jax.jit(lambda s: jax.lax.fori_loop(0, 251,
            lambda _, current: self.advance(env, current, empty), s))(state)
        np.testing.assert_array_equal(after.success, [True, True])
        report = env.summarize(after)
        self.assertEqual(report["unload_success"], [True, True])
        env._gap = lambda data, holds: jp.full((2, 4), .0002)
        strict = self.advance(env, state, empty)
        np.testing.assert_array_equal(strict.stance.metrics["preparation_ticks"], 0)

    def test_profiles_keep_identical_actions_observations_physics_and_hard_gates(self):
        for interface in ("motor_rates", "posture_goals", "posture_rates"):
            env, state, _ = self.fixture(interface=interface)
            other, _, _ = self.fixture(interface=interface, reward_profile="progress_v2")
            action = jp.linspace(-.7, .7, 52).reshape(2, 26)
            with self.fake_mapper(), patch.object(env, "_refresh_feedforward", side_effect=lambda s: s), \
                    patch.object(other, "_refresh_feedforward", side_effect=lambda s: s), \
                    patch.object(GpuClimbingEnv, "_native", lambda e, s, a: s._replace(previous_action=a)):
                for a, b in zip(jax.tree.leaves(env._native(state, action)), jax.tree.leaves(other._native(state, action))):
                    np.testing.assert_array_equal(a, b)
        for objective in ("redistribution", "unload", "rest", "recovery"):
            env, state, sample = self.fixture(objective=objective)
            other, _, _ = self.fixture(objective=objective, reward_profile="progress_v2")
            for case in ("partial", "goal", "unstable", "failure", "support", "horizon_miss", "horizon_success", "geometry"):
                s = state
                measured = sample if objective in ("rest", "recovery") else self.target_load(s, sample, 150.)
                if case in ("goal", "horizon_success", "geometry"):
                    measured = (self.unloaded(env, s, sample) if objective == "unload" else
                        sample if objective in ("rest", "recovery") else self.target_load(s, sample, 50.))
                if case == "support":
                    measured = measured._replace(hand_active=jp.zeros_like(measured.hand_active))
                if case.startswith("horizon"):
                    s = s._replace(ticks=jp.full(2, env.horizon_ticks-1, jp.int32),
                        stance=s.stance._replace(metrics=dict(s.stance.metrics,
                            preparation_ticks=jp.full(2, 250 if case == "horizon_success" else 0, jp.int32))))
                for owner in (env, other):
                    owner._gap = lambda data, holds: jp.full((2, 4), .001)
                    owner._geometry_ready = lambda data: (jp.full(2, case != "geometry"), jp.ones(2)*.1, jp.ones(2, bool))
                kwargs = dict(failure=3 if case == "failure" else 0, velocity=.2 if case == "unstable" else 0.)
                baseline = self.advance(env, s, measured, **kwargs)
                actual = self.advance(other, s, measured, **kwargs)
                np.testing.assert_array_equal(env._observe(baseline, baseline.data, measured).obs,
                    other._observe(actual, actual.data, measured).obs)
                metrics = dict(actual.stance.metrics)
                for key in ("raw_episode_return", "episode_return"):
                    metrics[key] = baseline.stance.metrics[key]
                actual = actual._replace(reward=baseline.reward, stance=actual.stance._replace(metrics=metrics))
                self.assertEqual(jax.tree.structure(actual), jax.tree.structure(baseline))
                for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(baseline)):
                    np.testing.assert_array_equal(a, b, err_msg=f"{objective}/{case}")

    def test_progress_potential_uses_previous_measured_interval_and_discounted_native_dt(self):
        for dt in (.002, .02, .04):
            env, state, sample = self.fixture(reward_profile="progress_v2")
            env.dt = dt
            sample = self.target_load(state, sample, jp.array([150., 175.]))
            phi = jp.array([.5, .25])
            discount = .999**(dt/.02)
            first = jax.jit(lambda s: self.advance(env, s, sample))(state)
            np.testing.assert_allclose(first.reward/.02, 2.*dt+30.*discount*phi, rtol=1e-6)
            held = self.advance(env, first, sample)
            np.testing.assert_allclose(held.reward/.02, 2.*dt+30.*(discount*phi-phi), atol=2e-6)
            regressed = self.advance(env, held, self.target_load(state, sample, jp.array([175., 200.])))
            np.testing.assert_allclose(regressed.reward/.02,
                2.*dt+30.*(discount*jp.array([.25, 0.])-phi), atol=2e-6)

    def test_progress_potential_is_zero_at_reset_and_invalid_baselines_or_forces_are_finite(self):
        env, state, sample = self.fixture(reward_profile="progress_v2")
        reset = jax.jit(env._reset)()
        first = self.advance(env, reset, self.target_load(reset, sample, jp.array([40., 60.])))
        np.testing.assert_array_equal(first.stance.metrics["target_force_initial_N"], [40., 60.])
        np.testing.assert_allclose(first.reward/.02, 2.*env.dt)
        for baseline in (0., 5., jp.nan, jp.inf, -jp.inf):
            s = state._replace(stance=state.stance._replace(metrics=dict(state.stance.metrics,
                target_force_initial_N=jp.full(2, baseline))))
            after = self.advance(env, s, self.target_load(s, sample, 1.))
            np.testing.assert_allclose(after.reward/.02, 2.*env.dt)
        for invalid in (-1., jp.nan, jp.inf, -jp.inf):
            bad = self.target_load(state, sample, invalid)
            for applied, endpoint in ((bad, sample), (sample, bad)):
                after = jax.jit(lambda s: self.advance(env, s, applied, end=endpoint))(state)
                self.assertTrue(np.all(np.isfinite(after.reward)))
        for objective in ("rest", "recovery"):
            env, state, sample = self.fixture(objective=objective, reward_profile="progress_v2")
            after = self.advance(env, state, self.target_load(state, sample, 50.))
            np.testing.assert_allclose(after.reward/.02, 2.*env.dt)

    def test_partial_hover_terminal_and_reset_cannot_farm_force_potential_or_cheap_failure(self):
        env, state, sample = self.fixture(objective="unload", reward_profile="progress_v2")
        env.horizon_s, env.horizon_ticks = .6, 300
        partial = self.target_load(state, sample, 150.)
        loaded = self.target_load(state, sample, 200.)
        run = jax.jit(lambda s, measured: jax.lax.fori_loop(0, env.horizon_ticks,
            lambda _, current: self.advance(env, current, measured), s))
        hovered, no_progress = run(state, partial), run(state, loaded)
        np.testing.assert_array_equal(hovered.failure, 14)
        np.testing.assert_array_equal(hovered.success, False)
        self.assertTrue(np.all(np.asarray(hovered.stance.metrics["raw_episode_return"])
            <= np.asarray(no_progress.stance.metrics["raw_episode_return"])))
        np.testing.assert_allclose(hovered.reward/.02, 2.*env.dt-30.*.25-10., atol=2e-6)
        frozen = self.advance(env, hovered, partial)
        np.testing.assert_array_equal(frozen.reward, 0.)
        for key in hovered.stance.metrics:
            np.testing.assert_array_equal(frozen.stance.metrics[key], hovered.stance.metrics[key])
        progressed = self.advance(env, state, partial)
        failed = self.advance(env, progressed, self.target_load(state, sample, 0.), failure=3)
        np.testing.assert_allclose(failed.reward/.02, 2.*env.dt-30.*.25-100., atol=1e-5)
        self.assertTrue(np.all(np.asarray(failed.stance.metrics["raw_episode_return"]) < 0.))
        self.assertTrue(np.all(np.asarray(failed.stance.metrics["raw_episode_return"])
            < np.asarray(no_progress.stance.metrics["raw_episode_return"])))
        for tick in (0, 100, env.horizon_ticks-1):
            immediate = self.advance(env, state._replace(ticks=jp.full(2, tick, jp.int32)), partial, failure=3)
            np.testing.assert_allclose(immediate.reward/.02, 2.*env.dt-100., atol=1e-5)
        reset = jax.jit(env._reset_done)(hovered)
        np.testing.assert_array_equal(reset.stance.metrics["intervals"], 0)
        np.testing.assert_array_equal(reset.stance.metrics["raw_episode_return"], 0.)
        restarted = self.advance(env, reset, partial)
        np.testing.assert_allclose(restarted.reward/.02, 2.*env.dt)

    def test_progress_full_goal_bonus_requires_strict_continuous_measured_release_window(self):
        env, state, sample = self.fixture(objective="unload", reward_profile="progress_v2")
        empty = self.unloaded(env, state, sample)
        env._gap = lambda data, holds: jp.full((2, 4), .001)
        before = jax.jit(lambda s: jax.lax.fori_loop(0, 250,
            lambda _, current: self.advance(env, current, empty), s))(state)
        np.testing.assert_allclose(before.stance.metrics["preparation_window_s"], .498)
        discount = .999**(env.dt/.02)
        np.testing.assert_allclose(before.reward/.02, 2.*env.dt+30.*(discount-1.), atol=2e-6)
        qualified = self.advance(env, before, empty)
        np.testing.assert_allclose(qualified.stance.metrics["preparation_window_s"], .5)
        np.testing.assert_allclose(qualified.reward/.02, 22.*env.dt+30.*(discount-1.), atol=2e-6)
        for case in ("gap", "contacts", "normal", "resultant", "endpoint", "geometry", "stability"):
            applied, end = empty, empty
            env._gap = lambda data, holds: jp.full((2, 4), .0002 if case == "gap" else .001)
            env._geometry_ready = lambda data: (jp.full(2, case != "geometry"), jp.ones(2)*.1, jp.ones(2, bool))
            if case == "contacts":
                applied = applied._replace(assembled_contacts=sample.assembled_contacts)
            if case == "normal":
                applied = self.target_load(state, applied, 1.0001)
            if case == "resultant":
                applied = applied._replace(external_world=applied.external_world.at[jp.arange(2), state.moving, 0].set(1.0001))
            if case == "endpoint":
                end = sample
            broken = self.advance(env, qualified, applied, end=end, velocity=.2 if case == "stability" else 0.)
            np.testing.assert_array_equal(broken.stance.metrics["preparation_ticks"], 0, err_msg=case)
            self.assertTrue(np.all(np.asarray(broken.reward/.02) < 20.*env.dt))
        env._geometry_ready = lambda data: (jp.ones(2, bool), jp.ones(2)*.1, jp.ones(2, bool))
        terminal = qualified._replace(ticks=jp.full(2, env.horizon_ticks-1, jp.int32))
        success = self.advance(env, terminal, empty)
        np.testing.assert_array_equal(success.success, True)
        np.testing.assert_allclose(success.reward/.02, 22.*env.dt-30., atol=2e-6)

    def test_progress_profile_does_not_replace_source_preparation_reward(self):
        env, _, _ = self.fixture(reward_profile="progress_v2")
        for ready, preparing in ((False, False), (False, True), (True, True)):
            env._preparation_ready, env._preparing = ready, preparing
            sentinel = object()
            with patch.object(PhysicalController, "_native_transition", return_value=sentinel) as parent:
                self.assertIs(env._native_transition(*([None]*6)), sentinel)
                parent.assert_called_once_with(*([None]*6))

    def test_v1_reward_arithmetic_goldens_are_unchanged(self):
        env, state, sample = self.fixture()
        self.assertEqual(env.reward_spec["id"], REWARD_VERSION)
        sample = self.target_load(state, sample, jp.array([100., 150.]))
        after = self.advance(env, state, sample)
        np.testing.assert_array_equal(after.stance.metrics["raw_episode_return"], jp.array([.008, .006]))
        np.testing.assert_array_equal(after.reward, jp.array([.008, .006])*.02)
        failed = self.advance(env, state, sample, failure=3)
        expected = jp.array([.008, .006])-(100.+50.*jp.maximum(10.-jp.array([1, 1])*env.dt, 0.))
        np.testing.assert_array_equal(failed.stance.metrics["raw_episode_return"], expected)
        np.testing.assert_array_equal(failed.reward, expected*.02)
        terminal = state._replace(ticks=jp.full(2, env.horizon_ticks-1, jp.int32),
            stance=state.stance._replace(metrics=dict(state.stance.metrics, preparation_ticks=jp.full(2, 250, jp.int32))))
        after = self.advance(env, terminal, sample)
        # Original float32 dt*10 is one ULP above a literal float32 .02.
        expected = jp.array([.020000001415610313, .006])-jp.array([0., 10.])
        np.testing.assert_array_equal(after.stance.metrics["raw_episode_return"], expected)
        np.testing.assert_array_equal(after.reward, expected*.02)


if __name__ == "__main__":
    unittest.main()
