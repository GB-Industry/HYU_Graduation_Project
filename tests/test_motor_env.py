"""Nonphysical owner contracts. Install reliability guards BEFORE importing.

No test runs native integration. Source holds are explicitly stubbed, and clock
stubs below advance ONLY time, not physics. These are bookkeeping tests, never
HOLD/route qualification or evidence that a fake source is physically supported.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

if "mj_step" not in getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install nonphysical guards before importing motor-env tests")

from boulder_v1 import motor_env
from boulder_v1.motor_env import MotorEnv, MotorInitializationError, ROUTE
from boulder_v1.motor_skill import OBSERVATION_SHAPES, MotorSkillSpec, motor_knot
from boulder_v1.natural_climbing import make_natural_fixture
from boulder_v1.runtime import compute_pose_control
from boulder_v1.schema import Limb
from boulder_v1.static_state import _integration_state
from boulder_v1.support import FootContact, FootStatus, FootSupportState, fresh_data


class BudgetStop(RuntimeError):
    pass


class FakeBudget:
    def __init__(self, *, installed=False, deny=None):
        self.native_guard_installed = installed
        self.deny = deny
        self.calls = []

    def charge(self, counter, amount=1):
        self.calls.append((counter, amount))
        if self.deny == counter:
            raise BudgetStop("exhausted " + counter)


class ClockStub:
    """Local module proxy, NOT a replacement/unlock of guarded native exports."""

    def __init__(self, budget, *, advance=True):
        self.budget, self.advance = budget, advance
        self.calls = 0

    def __getattr__(self, name):
        return getattr(mujoco, name)

    def mj_step(self, model, data):
        self.budget.charge("native_intervals")  # Simulate the EXTERNAL meter.
        self.calls += 1
        if self.advance:
            data.time += float(model.opt.timestep)


class MotorEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = make_natural_fixture()

    def env(self, budget=None, **kwargs):
        model, _, scene, profile, seed, inputs = self.bundle
        bundle = (model, mujoco.MjData(model), scene, profile, seed.copy(), inputs)
        with patch.object(motor_env, "make_natural_fixture", return_value=bundle):
            return MotorEnv(budget=FakeBudget() if budget is None else budget, **kwargs)

    def admit_stub_source(self, env):
        # Admission/capture and observations are real scratch solves. ONLY the
        # hold result and its post-hold physical admission are test doubles.
        source = dict(success=True, reason="NONPHYSICAL test source", steps=0, duration_s=0.)
        with patch.object(motor_env, "execute_static_hold", return_value=source) as hold, \
                patch.object(env, "_guard_physics"), patch.object(env, "_audit_contacts"):
            result = env.reset(seed=7)
        return result, hold.call_args

    def test_budget_required_before_any_fixture_construction(self):
        with patch.object(motor_env, "make_natural_fixture") as factory:
            for budget in (None, object(), SimpleNamespace(charge=None)):
                with self.assertRaises(TypeError):
                    MotorEnv(budget=budget)
            with self.assertRaises(TypeError):
                MotorEnv()
            factory.assert_not_called()

    def test_constructor_builds_but_never_starts_an_episode(self):
        budget = FakeBudget()
        env = self.env(budget)
        self.assertEqual(budget.calls, [])
        self.assertIsNone(env.manager)
        self.assertIsNone(env.reference)
        self.assertEqual(env.data.time, 0.)
        self.assertEqual(env.action_space.shape, (26,))
        self.assertEqual({k: v.shape for k, v in env.observation_space.spaces.items()}, dict(OBSERVATION_SHAPES))
        self.assertIsNone(env.goal)
        with self.assertRaises(motor_env.ResetNeeded):
            env.step(np.zeros(26))

    def test_only_50hz_policy_and_explicit_modes_are_admitted(self):
        for kwargs in (dict(mode="climb"), dict(record_intervals=1),
                       dict(spec=MotorSkillSpec(policy_period_s=.04)), dict(spec=object())):
            with self.assertRaises((TypeError, ValueError)):
                self.env(**kwargs)

    def test_reset_requires_external_meter_before_charging_or_mutating(self):
        budget = FakeBudget()
        env = self.env(budget)
        before = _integration_state(env.model, env.data).tobytes()
        with self.assertRaisesRegex(RuntimeError, "global native step budget guard"):
            env.reset()
        self.assertEqual(budget.calls, [])
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)

    def test_episode_budget_stop_precedes_admission(self):
        budget = FakeBudget(installed=True, deny="episodes")
        env = self.env(budget)
        with patch.object(motor_env, "initialize_static_reference") as initialize:
            with self.assertRaisesRegex(BudgetStop, "episodes"):
                env.reset()
            initialize.assert_not_called()
        self.assertEqual(budget.calls, [("episodes", 1)])
        self.assertTrue(env._done)

    def test_initialization_failure_is_recorded_without_retry_or_hidden_reset(self):
        budget = FakeBudget(installed=True)
        env = self.env(budget)
        rejected = SimpleNamespace(feasible=False, reason="test source rejected", to_dict=lambda: {"feasible": False})
        before = _integration_state(env.model, env.data).tobytes()
        with patch.object(motor_env, "inspect_pose_geometry", return_value=rejected) as geometry, \
                patch.object(motor_env, "initialize_static_reference") as initialize:
            with self.assertRaisesRegex(MotorInitializationError, "test source rejected") as caught:
                env.reset()
            geometry.assert_called_once()
            initialize.assert_not_called()
        self.assertIs(caught.exception.summary, env.last_initialization)
        self.assertFalse(env.last_initialization["success"])
        self.assertTrue(env._done)
        self.assertEqual(budget.calls, [("episodes", 1)])
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)

    def test_reset_preserves_source_reference_and_starts_new_hold_readiness(self):
        env = self.env(FakeBudget(installed=True))
        (obs, info), call = self.admit_stub_source(env)
        self.assertEqual(env.q_ref, env.reference.qpos)
        np.testing.assert_array_equal(env.qd_ref, np.zeros(env.model.nv))
        self.assertIsInstance(env.q_ref, tuple)
        self.assertIsInstance(env.qd_ref, tuple)
        self.assertTrue(env.manager.fatigue_enabled)
        self.assertEqual(env.manager._fatigue_step_count, 0)
        self.assertFalse(env._tracker.evidence.ready)
        self.assertEqual(call.kwargs["duration"], 2.)
        self.assertEqual(call.kwargs["startup"], motor_env.StaticStartupSpec())
        self.assertEqual(env.budget.calls, [("episodes", 1)])
        self.assertTrue(env.observation_space.contains(obs))
        for key, shape in OBSERVATION_SHAPES.items():
            self.assertEqual(obs[key].shape, shape)
            self.assertEqual(obs[key].dtype, np.float32)
            self.assertTrue(np.isfinite(obs[key]).all())
        np.testing.assert_array_equal(obs["required_support"], np.ones(4))
        np.testing.assert_array_equal(obs["contact_timers"], np.zeros((4, 2)))
        self.assertIsNone(info["goal"])
        self.assertFalse(info["physical_success"])
        self.assertFalse(info["climb_success"])
        self.assertFalse(info["controller_qualified"])
        obs["reference_position"][:] = 100.
        self.assertFalse(np.any(env._last_observation["reference_position"] == 100.))

    def test_observation_uses_fresh_fk_and_does_not_change_live_state(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        before = _integration_state(env.model, env.data).tobytes()
        endpoint = fresh_data(env.model, env.data)
        obs = env._observe(endpoint)
        root = endpoint.body("climber_root")
        rotation = root.xmat.reshape(3, 3)
        expected = rotation.T @ (endpoint.site("site_step_foot_target").xpos - root.xpos)
        np.testing.assert_allclose(obs["target_relative"], expected, atol=1e-7)
        np.testing.assert_array_equal(obs["goal_limb"], [0., 0., 1., 0.])
        np.testing.assert_array_equal(obs["required_support"], [1., 1., 0., 1.])
        self.assertEqual(env.goal, ROUTE[0])
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)

    def test_real_impedance_on_scratch_never_writes_root_or_live_data(self):
        env = self.env()
        model, live = env.model, env.data
        before = _integration_state(model, live).tobytes()
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = env._seed
        positions = dict(zip(env._names, env._seed[env._qi]))
        rates = dict(zip(env._names, np.full(25, .01)))
        qpos, qvel = scratch.qpos.copy(), scratch.qvel.copy()
        command = compute_pose_control(model, scratch, positions, target_velocity=rates, feedforward={})
        self.assertEqual(len(command.joint_names), 25)
        np.testing.assert_allclose(command.commanded_Nm, np.array(command.damping_Nms_rad) * .01)
        np.testing.assert_array_equal(scratch.qpos, qpos)
        np.testing.assert_array_equal(scratch.qvel, qvel)
        self.assertEqual(_integration_state(model, live).tobytes(), before)

    def test_malformed_actions_raise_before_charges_events_or_control_writes(self):
        env = self.env(FakeBudget(installed=True))
        self.admit_stub_source(env)
        before = _integration_state(env.model, env.data).tobytes()
        calls = list(env.budget.calls)
        for bad in (np.zeros(25), np.zeros(27), np.ones(26) * 1.01, np.full(26, np.nan),
                    np.full(26, True), np.full(26, "0"), np.full(26, 1j)):
            with self.assertRaises(ValueError):
                env.step(bad)
        self.assertEqual(env.budget.calls, calls)
        self.assertEqual(env.events, [])
        self.assertFalse(env._done)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)

    def test_policy_stop_is_operational_not_a_failure_transition(self):
        budget = FakeBudget(installed=True)
        env = self.env(budget)
        self.admit_stub_source(env)
        budget.deny = "policy_decisions"
        before = _integration_state(env.model, env.data).tobytes()
        with self.assertRaisesRegex(BudgetStop, "policy_decisions"):
            env.step(np.zeros(26))
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)
        self.assertTrue(env._done)
        self.assertEqual(env._decisions, 0)

    def test_removed_native_guard_stops_step_before_action_charge(self):
        budget = FakeBudget(installed=True)
        env = self.env(budget)
        self.admit_stub_source(env)
        budget.native_guard_installed = False
        with self.assertRaisesRegex(RuntimeError, "global native step budget guard"):
            env.step(np.zeros(26))
        self.assertEqual(budget.calls, [("episodes", 1)])
        self.assertTrue(env._done)

    def test_actual_speed_rom_and_external_force_guards_are_not_reference_bounds(self):
        env = self.env(FakeBudget(installed=True))
        self.admit_stub_source(env)
        for index, value in ((0, .10001), (3, .50001), (int(env._vi[0]), 1.00001)):
            env.data.qvel[index] = value
            with self.assertRaisesRegex(ValueError, "Actual speed"):
                env._guard_physics()
            env.data.qvel[index] = 0.
        q = int(env._qi[0])
        original = env.data.qpos[q]
        env.data.qpos[q] = env.model.jnt_range[env._joints[0], 1] + 1.01e-8
        with self.assertRaisesRegex(ValueError, "Actual motor ROM"):
            env._guard_physics()
        env.data.qpos[q] = original
        env.data.qfrc_applied[0] = 1.
        with self.assertRaisesRegex(ValueError, "external force channel"):
            env._guard_physics()
        self.assertEqual(env.budget.calls, [("episodes", 1)])

    def test_native_stop_does_not_commit_reference_or_update_fatigue(self):
        budget = FakeBudget(installed=True)
        env = self.env(budget)
        self.admit_stub_source(env)
        budget.deny = "native_intervals"
        clock = ClockStub(budget)
        qref, qdref = env.q_ref, env.qd_ref
        with patch.object(motor_env, "mujoco", clock), patch.object(env, "_guard_physics"), \
                patch.object(env, "_audit_contacts"), patch.object(env, "_set_feedforward"), \
                patch.object(env.manager, "evaluate_and_update", return_value={}), \
                patch.object(env.manager, "completed_native_step") as fatigue:
            with self.assertRaisesRegex(BudgetStop, "native_intervals"):
                env.step(np.ones(26))
            fatigue.assert_not_called()
        self.assertIs(env.q_ref, qref)
        self.assertIs(env.qd_ref, qdref)
        self.assertEqual(env._ticks, 0)
        self.assertEqual(clock.calls, 0)
        self.assertEqual(budget.calls, [("episodes", 1), ("policy_decisions", 1), ("native_intervals", 1)])
        self.assertTrue(env._done)

    def test_completed_rejected_interval_commits_history_and_fatigue_once(self):
        budget = FakeBudget(installed=True)
        env = self.env(budget, record_intervals=True)
        self.admit_stub_source(env)
        action = np.ones(26)
        expected = motor_knot(env.model, env.q_ref, env.qd_ref, action, dt=.002)
        clock = ClockStub(budget)
        root = env.data.qpos[:7].copy()
        with patch.object(motor_env, "mujoco", clock), \
                patch.object(env, "_guard_physics", side_effect=[None, None, ValueError("test endpoint rejected")]), \
                patch.object(env, "_audit_contacts"), patch.object(env, "_set_feedforward"), \
                patch.object(env.manager, "evaluate_and_update", return_value={}), \
                patch.object(env.manager, "completed_native_step", wraps=env.manager.completed_native_step) as fatigue:
            _, reward, terminal, truncated, info = env.step(action)
            fatigue.assert_called_once_with(0., applied_data=env.data)
        self.assertTrue(terminal)
        self.assertFalse(truncated)
        self.assertLess(reward, 0.)
        self.assertIn("test endpoint rejected", info["error"])
        self.assertEqual(env.q_ref, expected.q_ref)
        self.assertEqual(env.qd_ref, expected.qd_ref)
        np.testing.assert_array_equal(env.data.qpos[:7], root)
        self.assertEqual(info["native_intervals"], 1)
        self.assertEqual(info["fatigue_intervals"], 1)
        self.assertAlmostEqual(info["elapsed_s"], .002)
        self.assertFalse(info["bootstrap"])
        with self.assertRaises(motor_env.ResetNeeded):
            env.step(action)

    def test_clock_only_policy_interval_has_ten_ticks_and_one_allocation(self):
        budget = FakeBudget(installed=True)
        env = self.env(budget)
        self.admit_stub_source(env)
        clock = ClockStub(budget)
        qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
        with patch.object(motor_env, "mujoco", clock), patch.object(env, "_guard_physics"), \
                patch.object(env, "_audit_contacts"), patch.object(env, "_set_feedforward") as allocation, \
                patch.object(env, "_sample_events", return_value=False), \
                patch.object(env.manager, "evaluate_and_update", return_value={}), \
                patch.object(env.manager, "completed_native_step", wraps=env.manager.completed_native_step) as fatigue:
            _, reward, terminal, truncated, info = env.step(np.zeros(26))
            allocation.assert_called_once()
            self.assertEqual(fatigue.call_count, 10)
        self.assertFalse(terminal)
        self.assertFalse(truncated)
        self.assertLess(reward, 0.)
        self.assertEqual(clock.calls, 10)
        self.assertEqual(budget.calls.count(("native_intervals", 1)), 10)
        self.assertEqual(budget.calls.count(("policy_decisions", 1)), 1)
        self.assertEqual(info["fatigue_intervals"], 10)
        self.assertAlmostEqual(info["elapsed_s"], .02)
        self.assertFalse(info["hold_success"])
        self.assertFalse(info["climb_success"])
        np.testing.assert_array_equal(env.data.qpos, qpos)
        np.testing.assert_array_equal(env.data.qvel, qvel)

    def test_uncompleted_interval_never_commits_issued_history(self):
        budget = FakeBudget(installed=True)
        env = self.env(budget)
        self.admit_stub_source(env)
        clock = ClockStub(budget, advance=False)
        qref, qdref = env.q_ref, env.qd_ref
        with patch.object(motor_env, "mujoco", clock), patch.object(env, "_guard_physics"), \
                patch.object(env, "_audit_contacts"), patch.object(env, "_set_feedforward"), \
                patch.object(env.manager, "evaluate_and_update", return_value={}), \
                patch.object(env.manager, "completed_native_step") as fatigue:
            _, _, terminal, _, info = env.step(np.ones(26))
            fatigue.assert_not_called()
        self.assertTrue(terminal)
        self.assertIn("Discontinuous", info["error"])
        self.assertIs(env.q_ref, qref)
        self.assertIs(env.qd_ref, qdref)
        self.assertEqual(info["elapsed_s"], 0.)

    def test_held_foot_grip_bit_is_not_reinterpreted_for_next_hand_skill(self):
        budget = FakeBudget(installed=True)
        env = self.env(budget, mode="route")
        self.admit_stub_source(env)
        clock = ClockStub(budget)
        action = np.zeros(26)
        action[-1] = -1.

        def advance_goal(before, endpoint):
            env._move_index = 1  # Supervisor event stub, not physical progress.
            return False

        with patch.object(motor_env, "mujoco", clock), patch.object(env, "_guard_physics"), \
                patch.object(env, "_audit_contacts"), patch.object(env, "_set_feedforward"), \
                patch.object(env, "_sample_events", side_effect=advance_goal), \
                patch.object(env, "_grip_intent", wraps=env._grip_intent) as grip, \
                patch.object(env.manager, "detach") as detach, \
                patch.object(env.manager, "evaluate_and_update", return_value={}):
            _, _, terminal, _, info = env.step(action)
            grip.assert_called_once_with("release")
            detach.assert_not_called()
        self.assertFalse(terminal)
        self.assertEqual(info["requested_grip_goal"], ROUTE[0])
        self.assertEqual(info["goal"], ROUTE[1])

    def test_unavailable_terminal_measurement_returns_marked_last_observation(self):
        env = self.env(FakeBudget(installed=True))
        (old, _), _ = self.admit_stub_source(env)
        with patch.object(env, "_guard_physics", side_effect=ValueError("physical guard failed")), \
                patch.object(env, "_observe", side_effect=ValueError("missing required native data")):
            obs, reward, terminal, truncated, info = env.step(np.zeros(26))
        self.assertTrue(terminal)
        self.assertFalse(truncated)
        self.assertEqual(reward, -5.)
        self.assertFalse(info["observation_valid"])
        self.assertFalse(info["reward_measurement_valid"])
        self.assertIsNone(info["observation_time_s"])
        self.assertIn("missing required native data", info["measurement_error"])
        np.testing.assert_array_equal(obs["measurement_valid"], np.zeros(4))
        np.testing.assert_array_equal(obs["joint_position"], old["joint_position"])
        self.assertEqual(env.budget.calls, [("episodes", 1), ("policy_decisions", 1)])

    def test_grip_intent_cannot_release_feet_stance_hands_or_hold_supports(self):
        env = self.env(FakeBudget(installed=True))
        self.admit_stub_source(env)
        with patch.object(env.manager, "detach", return_value=True) as detach, \
                patch.object(env.manager, "attach", return_value=False) as attach:
            env._grip_intent("release")
            env.mode = "route"
            env._grip_intent("release")  # LF skill, not a foot equality command.
            detach.assert_not_called()
            env._move_index = 1
            env._grip_intent("capture")  # No capture before actual separation.
            attach.assert_not_called()
            env._grip_intent("release")
            detach.assert_called_once_with(Limb.RIGHT_HAND)
            self.assertEqual(env.phase, "SOURCE_PEEL")
            self.assertTrue(env._released)
            env._grip_intent("release")
            detach.assert_called_once()
            env._separated = True
            with patch.object(env.manager, "is_attached", return_value=False):
                env._grip_intent("capture")
            attach.assert_called_once_with(Limb.RIGHT_HAND, env.scene.region("reach_target"))
            self.assertFalse(env._acquired)

    def foot(self, limb, hold):
        contact = FootContact(hold, limb.value.lower() + "_geom", "geom_" + hold,
            (0., 0., 0.), (0., 0., 1.), (0., 0., 100.), 100., 0., 0., 1., 0., 1., 1., True)
        return FootSupportState(status=FootStatus.SUPPORTING, contacting=True, supporting=True,
            normal_force=100., support_regions=(hold,), contacts=(contact,), support_surfaces=("geom_" + hold,))

    def test_foot_requires_applied_separation_and_persistent_acquisition_loading(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        endpoint = fresh_data(env.model, env.data)
        feet = {Limb.LEFT_FOOT: self.foot(Limb.LEFT_FOOT, "foot_target"),
                Limb.RIGHT_FOOT: self.foot(Limb.RIGHT_FOOT, env._sources[Limb.RIGHT_FOOT])}
        ready = SimpleNamespace(ready=True)
        with patch.object(env.manager.foot_sensor, "measure", return_value=feet), \
                patch.object(env, "_gap", side_effect=lambda d, l, h: .01 if l == Limb.LEFT_FOOT else 0.), \
                patch.object(env._tracker, "sample_after_step", return_value=ready):
            with patch.object(env, "_pair_count", side_effect=lambda d, l, h: int(d is env.data and l == Limb.LEFT_FOOT)):
                env.data.time = .002
                self.assertFalse(env._sample_events(0., endpoint))
                self.assertFalse(env._separated)
            with patch.object(env, "_pair_count", return_value=0):
                env.data.time = .004
                self.assertFalse(env._sample_events(.002, endpoint))
                self.assertTrue(env._separated)
                env.data.time = .1
                self.assertFalse(env._sample_events(.098, endpoint))
                self.assertFalse(env._acquired)
                env.data.time = .104
                self.assertFalse(env._sample_events(.102, endpoint))
                self.assertTrue(env._acquired)
                self.assertEqual(env._move_index, 0)
                feet[Limb.LEFT_FOOT] = FootSupportState()
                env.data.time = .106
                self.assertFalse(env._sample_events(.104, endpoint))
                self.assertIsNone(env._support_times[Limb.LEFT_FOOT])
                self.assertFalse(env._acquired)
                feet[Limb.LEFT_FOOT] = self.foot(Limb.LEFT_FOOT, "foot_target")
                env.data.time = .108
                self.assertFalse(env._sample_events(.106, endpoint))
                env.data.time = 2.106
                self.assertFalse(env._sample_events(2.104, endpoint))
                self.assertEqual(env._move_index, 0)
                env.data.time = 2.108
                self.assertFalse(env._sample_events(2.106, endpoint))
                self.assertEqual(env._move_index, 1)
                self.assertEqual(env.goal, ROUTE[1])

    def test_peel_deadline_is_measured_from_detach_and_not_restarted_by_actions(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index = 1
        env._released, env._release_time = True, 0.
        env.phase = "SOURCE_PEEL"
        endpoint = fresh_data(env.model, env.data)
        env.data.time = .5
        with patch.object(env, "_pair_count", return_value=1), patch.object(env, "_gap", return_value=0.):
            with self.assertRaisesRegex(ValueError, "SOURCE_PEEL"):
                env._sample_events(.498, endpoint)
        source_pair = frozenset(("right_hand_geom", "geom_" + env._sources[Limb.RIGHT_HAND]))
        self.assertNotIn(source_pair, env._allowed_pairs())

    def test_source_recontact_remains_forbidden_during_later_skills_in_both_solves(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index = 1
        env._contacts[Limb.LEFT_FOOT] = "foot_target"
        env._separated_limbs.add(Limb.LEFT_FOOT)
        endpoint = fresh_data(env.model, env.data)
        feet = {Limb.LEFT_FOOT: self.foot(Limb.LEFT_FOOT, "foot_target"),
                Limb.RIGHT_FOOT: self.foot(Limb.RIGHT_FOOT, env._sources[Limb.RIGHT_FOOT])}
        with patch.object(env.manager.foot_sensor, "measure", return_value=feet), \
                patch.object(motor_env, "_unexpected_loaded_contacts", return_value=()), \
                patch.object(env, "_gap", return_value=.01):
            for epoch in (env.data, endpoint):
                with patch.object(env, "_pair_count", side_effect=lambda d, l, h: int(d is epoch and l == Limb.LEFT_FOOT)):
                    with self.assertRaisesRegex(ValueError, "recontacted source"):
                        env._audit_contacts(env.data, endpoint, env._allowed_pairs())

    def test_final_rise_cannot_increment_or_recapture_a_fifth_move(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index = 4
        endpoint = fresh_data(env.model, env.data)
        with patch.object(env._tracker, "sample_after_step", return_value=SimpleNamespace(ready=True)):
            self.assertFalse(env._sample_events(0., endpoint))
        self.assertEqual(env._move_index, 4)
        self.assertFalse(any(e["event"] == "MOVE_READY" for e in env.events))

    def test_one_ms_constructor_uses_twenty_tick_policy_clock_without_execution(self):
        budget = FakeBudget()
        env = MotorEnv(budget=budget, spec=MotorSkillSpec(timestep_s=.001))
        self.assertEqual(env.spec.frame_skip, 20)
        self.assertEqual(env.model.opt.timestep, .001)
        self.assertEqual(env.data.time, 0.)
        self.assertEqual(budget.calls, [])

    def test_explicit_first_foot_does_not_claim_a_route_or_advance_to_a_hand(self):
        env = self.env(FakeBudget(installed=True), mode="first_foot")
        self.admit_stub_source(env)
        self.assertEqual(env._task_moves, 1)
        self.assertEqual(env.goal, ROUTE[0])
        env._move_index = 1
        env._contacts[Limb.LEFT_FOOT] = "foot_target"
        self.assertEqual(env.goal, ROUTE[0])
        self.assertEqual(set(env._required_contacts()), set(Limb))
        info = env._info(observation_valid=True, success=True)
        self.assertTrue(info["foot_success"])
        self.assertFalse(info["climb_success"])

    def test_cached_motor_prior_is_finite_bounded_and_nonmutating(self):
        env = self.env(FakeBudget(installed=True), feedforward_provider=lambda owner, endpoint: dict.fromkeys(owner._names, 0.))
        self.admit_stub_source(env)
        before = _integration_state(env.model, env.data).tobytes()
        history = env.q_ref, env.qd_ref
        env._set_feedforward(fresh_data(env.model, env.data))
        self.assertEqual(set(env._feedforward), set(env._names))
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)
        self.assertEqual((env.q_ref, env.qd_ref), history)
        env.feedforward_provider = lambda owner, endpoint: dict.fromkeys(owner._names, 1e9)
        with self.assertRaisesRegex(ValueError, "compiled capabilities"):
            env._set_feedforward(fresh_data(env.model, env.data))

    def test_rate_teacher_fits_new_requests_not_sparse_torques(self):
        from boulder_v1.motor_teacher import rate_request
        position, velocity = np.zeros(25), np.full(25, .1)
        action = rate_request(position, velocity, np.full(25, .002), dt=.002, steps=10)
        np.testing.assert_allclose(action[:25], .2, atol=5e-6)
        self.assertEqual(action[-1], 0.)
        saturated = rate_request(position, np.zeros(25), np.ones(25), dt=.002, steps=10)
        self.assertTrue(np.all(np.abs(saturated) <= 1.))

    def test_feedback_teacher_blends_estimated_torques_not_contact_evidence(self):
        from boulder_v1.motor_teacher import CommandGuide
        env = self.env(FakeBudget(installed=True), mode="first_foot")
        self.admit_stub_source(env)
        guide = CommandGuide.__new__(CommandGuide)
        guide._index = 0
        guide.events = [[dict(phase="UNLOAD", time_s=2.), dict(phase="LIFT", time_s=5.)]]
        guide.time = lambda owner: 3.5
        feet = {l: self.foot(l, env._contacts[l]) for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)}
        endpoint = fresh_data(env.model, env.data)
        def estimate(model, scene, profile, pose, contacts, **kwargs):
            return dict(torques_Nm=dict.fromkeys(env._names, 7. if len(contacts) == 4 else 2.))
        with patch.object(env.manager.foot_sensor, "measure", return_value=feet), \
                patch("boulder_v1.motion_support.estimate_support_torques", side_effect=estimate):
            torques = guide.feedback(env, endpoint)
        np.testing.assert_allclose(list(torques.values()), 4.5)
        self.assertFalse(env._separated)
        self.assertFalse(env._acquired)

    def test_one_jacobian_correction_reduces_world_error_without_state_adoption(self):
        from boulder_v1.motor_teacher import CommandGuide
        env = self.env(FakeBudget(installed=True), mode="first_foot")
        self.admit_stub_source(env)
        guide = CommandGuide.__new__(CommandGuide)
        guide.base_model = env.model
        guide.base_data = mujoco.MjData(env.model)
        guide.landing_load = False
        guide.source_clearance = 0.
        guide.times = np.array([0., 1.])
        guide.full_pose = np.array([env.reference.qpos, env.reference.qpos])
        target = np.asarray(env.reference.qpos)[env._qi].copy()
        np.testing.assert_array_equal(guide.correct_world_targets(env, target, .5), target)
        env._separated = True  # Synthetic swing phase, not native separation evidence.
        env.data.qpos[0] += .005  # Explicit nonphysical observation perturbation.
        before = _integration_state(env.model, env.data).tobytes()
        corrected = guide.correct_world_targets(env, target, .5)
        scratch = mujoco.MjData(env.model)
        scratch.qpos[:] = env.data.qpos
        scratch.qpos[env._qi] = corrected
        mujoco.mj_kinematics(env.model, scratch)
        error = np.linalg.norm(scratch.site("left_foot_site").xpos - guide.base_data.site("left_foot_site").xpos)
        self.assertLess(error, .0005)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)
        self.assertEqual(env.q_ref, env.reference.qpos)

    def test_low_force_touchdown_may_request_loading_without_support_credit(self):
        from dataclasses import replace
        from boulder_v1.motor_teacher import CommandGuide
        env = self.env(FakeBudget(installed=True), mode="first_foot")
        self.admit_stub_source(env)
        env._separated = True
        guide = CommandGuide.__new__(CommandGuide)
        guide._index = guide._touch_index = 0
        guide._touch_start = 0.
        guide.landing_load = True
        guide.time = lambda owner: 11.
        left = self.foot(Limb.LEFT_FOOT, "foot_target")
        contact = replace(left.contacts[0], normal_force=1., force_world=(0., 0., 1.))
        left = replace(left, normal_force=1., supporting=False, support_regions=(), contacts=(contact,))
        feet = {Limb.LEFT_FOOT: left, Limb.RIGHT_FOOT: self.foot(Limb.RIGHT_FOOT, "right_foot")}
        env.data.time = 1.  # Nonphysical controller-timer fixture only.
        def estimate(model, scene, profile, pose, contacts, **kwargs):
            return dict(torques_Nm=dict.fromkeys(env._names, 7. if len(contacts) == 4 else 2.))
        with patch.object(env.manager.foot_sensor, "measure", return_value=feet), \
                patch("boulder_v1.motion_support.estimate_support_torques", side_effect=estimate):
            torques = guide.feedback(env, fresh_data(env.model, env.data))
        np.testing.assert_allclose(list(torques.values()), 4.5)
        self.assertFalse(env._acquired)
        self.assertIsNone(env._support_times[Limb.LEFT_FOOT])
