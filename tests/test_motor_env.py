"""Nonphysical owner contracts. Install reliability guards BEFORE importing.

No test runs native integration. Source holds are explicitly stubbed, and clock
stubs below advance ONLY time, not physics. These are bookkeeping tests, never
HOLD/route qualification or evidence that a fake source is physically supported.
"""
from types import SimpleNamespace
import hashlib
import io
import json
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
                       dict(interrupt_on_move=1), dict(interrupt_on_move=None),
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

    def test_contact_intent_is_read_only_copied_and_not_the_frozen_source(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        initial = dict(env.scene.start_configuration)
        self.assertEqual(env.contact_intent, initial)
        env.contact_intent.clear()
        self.assertEqual(env.contact_intent, initial)
        with self.assertRaises(AttributeError):
            env.contact_intent = {}
        self.admit_stub_source(env)
        source = env.reference
        del env._contacts
        self.assertEqual(env.contact_intent, source.contact_intent)
        env._contacts = dict(source.contact_intent)
        for moving, target in ROUTE:
            env._contacts[moving] = target
            copied = env.contact_intent
            self.assertEqual(copied[moving], target)
            copied.clear()
            self.assertEqual(env._contacts[moving], target)
        self.assertIs(env.reference, source)
        self.assertEqual(dict(source.contact_intent), initial)
        # A new explicit reset must expose the new source, not the previous route,
        # while the source hold is being observed.
        def hold(*args, **kwargs):
            self.assertEqual(env.contact_intent, initial)
            return dict(success=True, reason="NONPHYSICAL source", steps=0, duration_s=0.)
        with patch.object(motor_env, "execute_static_hold", side_effect=hold), \
                patch.object(env, "_guard_physics"), patch.object(env, "_audit_contacts"):
            env.reset()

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
        self.assertEqual(clock.calls, 10)  # Default remains the original fixed-period owner.
        self.assertFalse(info["interrupt_on_move"])
        self.assertFalse(info["move_interrupted"])
        self.assertFalse(info["partial_decision"])

    def test_interrupts_lf_rh_rf_lh_joins_before_old_action_gets_new_prior(self):
        budget = FakeBudget(installed=True)
        prior_moves = []
        def prior(owner, endpoint):
            prior_moves.append(owner._move_index)
            return dict.fromkeys(owner._names, 0.)
        env = self.env(budget, mode="route", interrupt_on_move=True, feedforward_provider=prior, record_intervals=True)
        self.admit_stub_source(env)
        clock = ClockStub(budget)
        qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
        source, manager = env.reference, env.manager
        action = np.full(26, .2)
        action[-1] = -1.
        def advance_goal(before, endpoint):
            if env._ticks % 3 == 0:
                moving, target = env.goal
                env._contacts[moving] = target
                env._move_index += 1  # Synthetic event, NOT physical readiness.
                env._released = env._separated = env._acquired = False
            return False
        def control(model, data, *args, **kwargs):
            return SimpleNamespace(commanded_Nm=tuple(data.qfrc_actuator[env._vi]))
        with patch.object(motor_env, "mujoco", clock), patch.object(env, "_guard_physics"), \
                patch.object(env, "_audit_contacts"), patch.object(motor_env, "compute_pose_control", side_effect=control), \
                patch.object(motor_env, "_unexpected_loaded_contacts", return_value=()), \
                patch.object(env, "_sample_events", side_effect=advance_goal), \
                patch.object(env.manager, "detach", return_value=True) as detach, \
                patch.object(env.manager, "evaluate_and_update", return_value={}), \
                patch.object(env.manager, "completed_native_step", wraps=env.manager.completed_native_step) as fatigue:
            for index in range(4):
                incoming_q, incoming_v = env.q_ref, env.qd_ref
                expected_q, expected_v = incoming_q, incoming_v
                for _ in range(3):
                    knot = motor_knot(env.model, expected_q, expected_v, action, dt=.002)
                    expected_q, expected_v = knot.q_ref, knot.qd_ref
                _, _, terminal, truncated, info = env.step(action)
                self.assertFalse(terminal or truncated, info["error"])
                self.assertEqual(prior_moves, [i for i in range(index + 1) for _ in range(3)])
                self.assertEqual(env.q_ref, expected_q)
                self.assertEqual(env.qd_ref, expected_v)
                self.assertGreater(np.max(np.abs(np.asarray(env.qd_ref)[env._vi])), 0.)
                self.assertEqual(info["requested_grip_goal"], ROUTE[index])
                self.assertEqual(info["completed_moves"], index + 1)
                self.assertTrue(info["move_interrupted"] and info["partial_decision"])
                self.assertEqual(info["policy_period_max_s"], .02)
                self.assertIn("event_interrupted_partial", info["policy_timing"])
                self.assertAlmostEqual(info["elapsed_s"], .006)
                self.assertEqual(len(info["intervals"]), 3)
                self.assertEqual(fatigue.call_count, 3 * (index + 1))
                self.assertIs(env.reference, source)
                self.assertIs(env.manager, manager)
            self.assertEqual([c.args[0] for c in detach.call_args_list], [Limb.RIGHT_HAND, Limb.LEFT_HAND])
        self.assertEqual(clock.calls, 12)
        self.assertEqual(budget.calls.count(("episodes", 1)), 1)
        self.assertEqual(budget.calls.count(("policy_decisions", 1)), 4)
        self.assertEqual(env.manager._fatigue_step_count, 12)
        np.testing.assert_array_equal(env.data.qpos, qpos)
        np.testing.assert_array_equal(env.data.qvel, qvel)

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
        knot = motor_knot(env.model, env.q_ref, env.qd_ref, np.full(26, .2), dt=.002)
        env.q_ref, env.qd_ref = knot.q_ref, knot.qd_ref
        history, source = (env.q_ref, env.qd_ref), env.reference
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
                self.assertIs(env.q_ref, history[0])
                self.assertIs(env.qd_ref, history[1])
                self.assertGreater(np.max(np.abs(np.asarray(env.qd_ref)[env._vi])), 0.)
                self.assertIs(env.reference, source)
                self.assertEqual(env._support_times[Limb.LEFT_FOOT], .108)
                self.assertEqual(env._separation_times[Limb.LEFT_FOOT], .004)
                self.assertFalse(env._tracker.evidence.ready)  # New transfer needs its own native window.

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
        guide.event_guidance = False
        guide.refine_hand = False
        guide.refine_tail = False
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

    def guide(self, *, event_guidance=True, cartesian_feedback=False, refine_hand=False, refine_tail=False):
        """Construct through the real API using only in-memory synthetic priors."""
        from boulder_v1.motor_teacher import CommandGuide
        times = np.arange(17, dtype=float)
        positions = self.bundle[4][self.bundle[0].jnt_qposadr[self.bundle[0].actuator_trnid[:, 0]]]
        positions = positions[None, :] - .03 + .01 * times[:, None]
        moves = [dict(initial_integration_state=[4. * i], final_integration_state=[4. * i + 4.],
            release_time_s=4. * i + 1. if limb.is_hand else None,
            capture_time_s=4. * i + 2. if limb.is_hand else None,
            events=[dict(phase="LOAD", time_s=4. * i + 2.)]) for i, (limb, _) in enumerate(ROUTE)]
        content = b"synthetic guide bytes, not a native recording"
        digest = hashlib.sha256(content).hexdigest()
        with patch("boulder_v1.motor_teacher.Path.open", side_effect=lambda *a, **kw: io.BytesIO(content)), \
                patch("boulder_v1.motor_teacher.Path.read_text", return_value=json.dumps(dict(physical_success=True, moves=moves))), \
                patch.object(mujoco.MjModel, "from_xml_path", return_value=self.bundle[0]), \
                patch("boulder_v1.motor_teacher.np.load") as arrays:
            arrays.return_value.__enter__.side_effect = [dict(time_s=times, target_position=positions,
                feedforward_Nm=np.broadcast_to(times[:, None], positions.shape) * .1),
                dict(time_s=times, reference=np.tile(self.bundle[4], (len(times), 1)))]
            return CommandGuide("synthetic", expected_sha256=digest, event_guidance=event_guidance,
                cartesian_feedback=cartesian_feedback, refine_hand=refine_hand, refine_tail=refine_tail,
                expected_bundle={name: digest for name in ("dense_command_guide.npz", "legacy_command_guide.npz",
                    "model.xml", "result.json")} if cartesian_feedback else None)

    def test_event_guidance_is_explicit_boolean_and_default_schedule_is_unchanged(self):
        from boulder_v1.motor_teacher import CommandGuide
        import inspect
        self.assertIs(inspect.signature(CommandGuide).parameters["event_guidance"].default, False)
        for value in (1, None, "true"):
            with self.assertRaisesRegex(TypeError, "event_guidance"):
                CommandGuide("never opened", expected_sha256="", event_guidance=value)
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        guide = self.guide(event_guidance=False)
        self.assertEqual(guide.time(env), 0.)
        env.data.time = 3.
        self.assertEqual(guide.time(env), 3.)  # No opt-in landing gate.
        env._move_index = 1
        self.assertEqual(guide.time(env), 4.)
        self.assertEqual(guide.time(env, .02), 4.02)

    def test_event_seams_match_incoming_nonzero_references_without_accumulating_source_offset(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        guide = self.guide()
        source = env.reference
        native = _integration_state(env.model, env.data).tobytes()
        for index in range(4):
            # Accepted reference history can be moving at a handoff. This fixture
            # constructs that history without native integration or source edits.
            for _ in range(5):
                knot = motor_knot(env.model, env.q_ref, env.qd_ref, np.full(26, .2), dt=.002)
                env.q_ref, env.qd_ref = knot.q_ref, knot.qd_ref
            env._move_index = index
            history = env.q_ref, env.qd_ref
            target, time = guide._target(env)
            self.assertEqual(time, 4. * index)
            np.testing.assert_allclose(target, np.asarray(env.q_ref)[env._qi], atol=1e-15)
            eps = 1e-6
            future, _ = guide._target(env, eps)
            np.testing.assert_allclose((future - target) / eps, np.asarray(env.qd_ref)[env._vi], atol=2e-6)
            np.testing.assert_allclose(guide._source_offset, .03, atol=1e-15)
            self.assertGreaterEqual(guide._seam_duration, .5)
            self.assertLessEqual(guide._seam_duration, 2.)
            final, final_time = guide._target(env, guide._seam_duration)
            np.testing.assert_allclose(final, guide.sample(guide.positions, final_time) + guide._source_offset, atol=1e-15)
            guide.action(env)
            guide.feedforward(env, fresh_data(env.model, env.data))
            self.assertEqual((env.q_ref, env.qd_ref), history)
            self.assertEqual(_integration_state(env.model, env.data).tobytes(), native)
            self.assertIs(env.reference, source)
            self.assertFalse(guide.positions.flags.writeable)
        np.testing.assert_array_equal(source.qpos, self.bundle[4])

    def test_event_contact_gates_use_native_evidence_and_bounded_native_wait_not_guide_load_credit(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        guide = self.guide()
        for index, (moving, target) in enumerate(ROUTE):
            env._move_index = index
            env._released = env._separated = env._acquired = False
            env._support_times[moving] = None
            start = float(env.data.time)
            self.assertEqual(guide.time(env), 4. * index)
            gate = 4. * index + 2.
            env.data.time = start + 2.
            self.assertEqual(guide.time(env, .02), gate)
            env.data.time = start + 3.
            self.assertEqual(guide.time(env, .02), gate)
            self.assertFalse(env._acquired)
            self.assertIsNone(env._support_times[moving])
            env._separated = True
            if moving.is_hand:
                env._released = env._acquired = True
                env._contacts[moving] = target
            else:
                env._support_times[moving] = float(env.data.time)
            with patch.object(env.manager, "is_attached", return_value=moving.is_hand):
                self.assertEqual(guide.time(env), gate)
                env.data.time += .02
                self.assertAlmostEqual(guide.time(env), gate + .02)
            if moving.is_foot:
                self.assertAlmostEqual(env.data.time - env._support_times[moving], .02)
                self.assertFalse(env._acquired)
        guide = self.guide()
        env._move_index = 0
        env._support_times[Limb.LEFT_FOOT] = None
        start = env.data.time
        guide.time(env)
        env.data.time = start + 2.
        guide.time(env)
        for _ in range(20):
            self.assertEqual(guide.time(env, .02), 2.)  # Queries cannot buy native time.
        env.data.time = start + 4.002
        with self.assertRaisesRegex(ValueError, "2 s native-time deadline"):
            guide.time(env)

    def test_released_arm_peel_is_local_nonmutating_and_issued_rates_remain_bounded(self):
        from boulder_v1.contact_geometry import canonical_geometry
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index = 1
        guide = self.guide()
        target = np.asarray(env.q_ref)[env._qi].copy()
        guide.time(env)
        np.testing.assert_array_equal(guide.correct_world_targets(env, target, 4.), target)
        env._released, env._release_time = True, 0.
        native, history = _integration_state(env.model, env.data).tobytes(), (env.q_ref, env.qd_ref)
        with patch.object(env.manager, "is_attached", return_value=True):
            np.testing.assert_array_equal(guide.correct_world_targets(env, target, 4.), target)
        with patch.object(env.manager, "is_attached", return_value=False):
            corrected = guide.correct_world_targets(env, target, 4.)
            with patch.object(guide, "correct_world_targets", wraps=guide.correct_world_targets) as correction:
                action = guide.action(env)  # Peel does not require cartesian_feedback/full BASE guide.
                correction.assert_called_once()
        arm = [i for i, name in enumerate(env._names) if name.startswith("right_") and any(
            part in name for part in ("shoulder", "elbow", "wrist"))]
        unchanged = [i for i in range(25) if i not in arm]
        np.testing.assert_array_equal(corrected[unchanged], target[unchanged])
        self.assertGreater(np.max(np.abs(corrected - target)), 0.)
        self.assertLessEqual(np.max(np.abs(corrected - target)), .10 + 1e-12)
        scratch = mujoco.MjData(env.model)
        scratch.qpos[:] = env.data.qpos
        mujoco.mj_kinematics(env.model, scratch)
        source = canonical_geometry(env.scene.region(env._sources[Limb.RIGHT_HAND])).hand_frame
        goal = np.asarray(source.position) + .01 * np.asarray(source.normal)
        before = np.linalg.norm(scratch.site("right_hand_site").xpos - goal)
        scratch.qpos[env._qi] = corrected
        mujoco.mj_kinematics(env.model, scratch)
        self.assertLess(np.linalg.norm(scratch.site("right_hand_site").xpos - goal), before)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), native)
        self.assertEqual((env.q_ref, env.qd_ref), history)
        self.assertEqual(env._release_time, 0.)
        self.assertFalse(env._separated)
        self.assertEqual(action[-1], 0.)  # Release schedule has not yet reached t=5.
        q, v = history
        for _ in range(env.spec.frame_skip):
            knot = motor_knot(env.model, q, v, action, dt=.002)
            rates = np.asarray(knot.qd_ref)[env._vi]
            self.assertLessEqual(np.max(np.abs(rates)), .5 + 1e-10)
            self.assertLessEqual(np.max(np.abs(rates - np.asarray(v)[env._vi])), 2. * .002 + 1e-10)
            q, v = knot.q_ref, knot.qd_ref

    def test_event_hand_intents_release_then_capture_without_claiming_grip_learning(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        guide = self.guide()
        for index in (1, 3):
            env._move_index = index
            env._released = env._separated = env._acquired = False
            start = env.data.time
            self.assertEqual(guide.action(env)[-1], 0.)
            env.data.time = start + 1.
            self.assertEqual(guide.action(env)[-1], -1.)
            env._released = True
            with patch.object(env.manager, "is_attached", return_value=False):
                self.assertEqual(guide.action(env)[-1], 1.)
            self.assertFalse(env._acquired)
            self.assertIn("unqualified", guide.scope)

    def test_free_hand_source_clearance_changes_only_reference_arm_not_native_state(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index = 1
        env._released = env._separated = True
        guide = self.guide(event_guidance=False)
        guide.base_model, guide.base_data = env.model, mujoco.MjData(env.model)
        guide.full_pose = np.tile(np.asarray(env.q_ref), (len(guide.times), 1))
        guide.source_clearance = 0.
        guide.time(env)
        target = np.asarray(env.q_ref)[env._qi].copy()
        state, history = _integration_state(env.model, env.data).tobytes(), (env.q_ref, env.qd_ref)
        corrected = guide.correct_world_targets(env, target, 4.)
        arm = [i for i, name in enumerate(env._names) if name.startswith("right_") and any(
            part in name for part in ("shoulder", "elbow", "wrist"))]
        unchanged = [i for i in range(25) if i not in arm]
        np.testing.assert_array_equal(corrected[unchanged], target[unchanged])
        self.assertGreater(np.max(np.abs(corrected - target)), 0.)
        self.assertLessEqual(np.max(np.abs(corrected - target)), .1 + 1e-12)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), state)
        self.assertEqual((env.q_ref, env.qd_ref), history)

    def test_free_hand_reference_servo_is_not_full_rate_endpoint_chasing(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index = 1
        env._released = True
        guide = self.guide(event_guidance=False)
        target, _ = guide._target(env, .02)
        state, history = _integration_state(env.model, env.data).tobytes(), (env.q_ref, env.qd_ref)
        action = guide.action(env)
        indices = [i for i, name in enumerate(env._names) if name.startswith("right_")
            and any(part in name for part in ("shoulder", "elbow", "wrist"))]
        expected = np.clip(8. * (target - np.asarray(env.q_ref)[env._qi]), -1., 1.)
        np.testing.assert_allclose(action[indices], expected[indices], rtol=0., atol=2e-8)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), state)
        self.assertEqual((env.q_ref, env.qd_ref), history)

    def test_hand_refinement_uses_bounded_accepted_history_without_adopting_a_pose(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index = 1
        env._released = env._separated = True
        guide = self.guide(event_guidance=False)
        guide.refine_hand = True
        guide.base_model, guide.base_data = env.model, mujoco.MjData(env.model)
        guide.full_pose = np.tile(np.asarray(env.q_ref), (len(guide.times), 1))
        guide.source_clearance = 0.
        guide.time(env)
        target = np.asarray(env.q_ref)[env._qi].copy()
        accepted = np.asarray(env.q_ref).copy()
        accepted[int(env.model.joint("right_shoulder_pitch").qposadr[0])] += .15
        env.q_ref = tuple(accepted)
        state, history = _integration_state(env.model, env.data).tobytes(), (env.q_ref, env.qd_ref)
        corrected = guide.correct_world_targets(env, target, 4.)
        arm = [i for i, name in enumerate(env._names) if name.startswith("right_")
            and any(part in name for part in ("shoulder", "elbow", "wrist"))]
        self.assertLessEqual(np.max(np.abs(corrected[arm] - accepted[env._qi][arm])), .1 + 1e-12)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), state)
        self.assertEqual((env.q_ref, env.qd_ref), history)

    def test_completed_refined_foot_keeps_its_reference_seam_as_a_stance_leg(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index = 2
        guide = self.guide(event_guidance=False)
        guide.refine_tail = True
        guide._target(env)
        offset = guide._source_offset.copy()
        accepted = np.asarray(env.q_ref).copy()
        accepted[env._qi[-6:]] += .05
        env.q_ref = tuple(accepted)
        env.events.append(dict(event="MOVE_READY", move_index=2, limb="RIGHT_FOOT", target="right_foot_target"))
        env._move_index = 3
        state, history = _integration_state(env.model, env.data).tobytes(), (env.q_ref, env.qd_ref)
        target, time = guide._target(env)
        np.testing.assert_allclose(target[-6:], accepted[env._qi][-6:], rtol=0., atol=2e-16)
        future, _ = guide._target(env, .02)
        np.testing.assert_allclose(future[-6:] - target[-6:], .0002, atol=1e-15)
        np.testing.assert_array_equal(guide._source_offset, offset)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), state)
        self.assertEqual((env.q_ref, env.qd_ref), history)

    def test_tail_refinement_is_boolean_opt_in_and_requires_cartesian_feedback(self):
        import inspect
        from boulder_v1.motor_teacher import CommandGuide
        for option in ("refine_hand", "refine_tail"):
            self.assertIs(inspect.signature(CommandGuide).parameters[option].default, False)
            with patch("boulder_v1.motor_teacher.Path.open") as opened:
                for value in (0, 1, None, "true", np.bool_(True)):
                    with self.subTest(option=option, value=value), self.assertRaisesRegex(TypeError, option):
                        CommandGuide("never opened", expected_sha256="", **{option: value})
                opened.assert_not_called()
        with patch("boulder_v1.motor_teacher.Path.open") as opened:
            with self.assertRaisesRegex(ValueError, "requires cartesian_feedback"):
                CommandGuide("never opened", expected_sha256="", refine_tail=True)
            opened.assert_not_called()
        self.assertFalse(self.guide().refine_tail)
        guide = self.guide(cartesian_feedback=True, refine_tail=True)
        self.assertTrue(guide.refine_tail)
        self.assertFalse(guide.refine_hand)
        self.assertIn("unqualified later separated-foot refinement", guide.scope)
        self.assertIn("unchanged native bounds, loading/acquisition/readiness and cached world path", guide.scope)

    def test_later_foot_refines_once_from_accepted_leg_at_current_root_without_state_adoption(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index, env._separated = 2, True  # Synthetic phase, NOT separation evidence.
        guide = self.guide(event_guidance=False, cartesian_feedback=True, refine_tail=True)
        guide.time(env)
        target = np.asarray(env.q_ref)[env._qi].copy()
        accepted = np.asarray(env.q_ref).copy()
        accepted[int(env.model.joint("right_hip_pitch").qposadr[0])] += .30
        env.q_ref = tuple(accepted)
        # Deliberately different current root/waist, never a native trajectory or restart.
        env.data.qpos[:3] += (.005, -.006, .02)
        angle = np.deg2rad(3.) / 2.
        env.data.qpos[3:7] = (np.cos(angle), np.sin(angle), 0., 0.)
        env.data.qpos[int(env.model.joint("waist_pitch").qposadr[0])] += .02
        state, history, source = _integration_state(env.model, env.data).tobytes(), (env.q_ref, env.qd_ref), env.reference
        model_state = env._model_bytes()
        poses = guide.full_pose.copy()
        with patch.object(mujoco, "mj_forward", wraps=mujoco.mj_forward) as forward, \
                patch.object(mujoco, "mj_jacSite", wraps=mujoco.mj_jacSite) as jacobian, \
                patch("boulder_v1.motor_teacher.np.linalg.solve", wraps=np.linalg.solve) as solve:
            corrected = guide.correct_world_targets(env, target, 8.)
        self.assertEqual(forward.call_count, 2)  # One desired FK and one candidate FK, no iteration.
        jacobian.assert_called_once()
        solve.assert_called_once()
        candidate = jacobian.call_args.args[1]
        leg = [i for i, name in enumerate(env._names) if name.startswith("right_")
            and any(part in name for part in ("hip", "knee", "ankle"))]
        self.assertEqual(len(leg), 6)
        np.testing.assert_array_equal(candidate.qpos[env._qi[leg]], accepted[env._qi[leg]])
        np.testing.assert_array_equal(candidate.qpos[:7], env.data.qpos[:7])
        for name in ("waist_yaw", "waist_pitch", "waist_roll"):
            q = int(env.model.joint(name).qposadr[0])
            self.assertEqual(candidate.qpos[q], env.data.qpos[q])
        self.assertLessEqual(np.max(np.abs(corrected[leg] - accepted[env._qi[leg]])), .1 + 1e-12)
        self.assertGreater(np.max(np.abs(corrected[leg] - target[leg])), .1)
        unchanged = [i for i in range(25) if i not in leg]
        np.testing.assert_array_equal(corrected[unchanged], target[unchanged])
        before = np.linalg.norm(candidate.site("right_foot_site").xpos - guide.base_data.site("right_foot_site").xpos)
        candidate.qpos[env._qi] = corrected
        mujoco.mj_kinematics(env.model, candidate)
        self.assertLess(np.linalg.norm(candidate.site("right_foot_site").xpos - guide.base_data.site("right_foot_site").xpos), before)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), state)
        self.assertEqual(env._model_bytes(), model_state)
        self.assertEqual((env.q_ref, env.qd_ref), history)
        self.assertIs(env.reference, source)
        np.testing.assert_array_equal(source.qpos, self.bundle[4])
        np.testing.assert_array_equal(guide.full_pose, poses)
        np.testing.assert_array_equal(target, np.asarray(source.qpos)[env._qi])

    def test_tail_servo_only_requests_moving_leg_rates_through_loading_without_contact_credit(self):
        from boulder_v1.motor_teacher import rate_request
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        env._move_index, env._separated = 2, True  # Synthetic free foot; no physics.
        guide = self.guide(event_guidance=False, cartesian_feedback=True, refine_tail=True)
        guide.time(env)
        # Build a nonzero accepted rate history using only the pure reference adapter.
        for _ in range(40):
            knot = motor_knot(env.model, env.q_ref, env.qd_ref, np.full(26, .4), dt=.002)
            env.q_ref, env.qd_ref = knot.q_ref, knot.qd_ref
        target = np.asarray(env.q_ref)[env._qi].copy() + .02
        corrected = guide.correct_world_targets(env, target, 8.)
        leg = [i for i, name in enumerate(env._names) if name.startswith("right_")
            and any(part in name for part in ("hip", "knee", "ankle"))]
        unchanged = [i for i in range(25) if i not in leg]
        endpoint_fit = rate_request(np.asarray(env.q_ref)[env._qi], np.asarray(env.qd_ref)[env._vi], target,
            dt=.002, steps=env.spec.frame_skip).astype(np.float32)
        expected = np.clip(8. * (corrected[leg] - np.asarray(env.q_ref)[env._qi[leg]]), -1., 1.).astype(np.float32)
        state, history = _integration_state(env.model, env.data).tobytes(), (env.q_ref, env.qd_ref)
        contacts, source = env.contact_intent, env.reference
        readiness, fatigue = env._tracker.evidence, env.manager._fatigue_step_count
        with patch.object(guide, "_target", return_value=(target, 8.)), \
                patch.object(env.manager, "attach") as attach, patch.object(env.manager, "detach") as detach:
            for acquired in (False, True):
                env._acquired = acquired  # Synthetic loading state, never certified by the guide.
                env._support_times[Limb.RIGHT_FOOT] = 1. if acquired else None
                support = dict(env._support_times)
                action = guide.action(env)
                np.testing.assert_array_equal(action[leg], expected)
                np.testing.assert_array_equal(action[unchanged], endpoint_fit[unchanged])
                self.assertGreater(np.max(np.abs(action[leg] - endpoint_fit[leg])), .01)
                self.assertEqual(action[-1], 0.)
                self.assertEqual(env._acquired, acquired)
                self.assertEqual(env._support_times, support)
                self.assertEqual(env._separation_times, dict.fromkeys(Limb))
                self.assertEqual(env.events, [])
                for dt in (.001, .002):
                    # Isolated reference-only model; never change the live model's clock.
                    model = mujoco.MjModel.from_xml_string(env.fixture_inputs["mjcf_xml"])
                    model.opt.timestep = dt
                    q, v = history
                    for _ in range(round(env.spec.policy_period_s / dt)):
                        knot = motor_knot(model, q, v, action, dt=dt)
                        rates = np.asarray(knot.qd_ref)[env._vi]
                        self.assertLessEqual(np.max(np.abs(rates)), .5 + 1e-10)
                        self.assertLessEqual(np.max(np.abs(rates - np.asarray(v)[env._vi])), 2. * dt + 1e-10)
                        ranges = model.jnt_range[env._joints]
                        self.assertTrue(np.all(np.asarray(knot.q_ref)[env._qi] >= ranges[:, 0] - 1e-10))
                        self.assertTrue(np.all(np.asarray(knot.q_ref)[env._qi] <= ranges[:, 1] + 1e-10))
                        np.testing.assert_array_equal(np.asarray(knot.q_ref)[:7], np.asarray(q)[:7])
                        q, v = knot.q_ref, knot.qd_ref
            attach.assert_not_called()
            detach.assert_not_called()
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), state)
        self.assertEqual((env.q_ref, env.qd_ref), history)
        self.assertEqual(env.contact_intent, contacts)
        self.assertIs(env.reference, source)
        self.assertEqual(env.manager._fatigue_step_count, fatigue)
        self.assertIs(env._tracker.evidence, readiness)

    def test_tail_opt_in_leaves_hold_first_foot_hands_and_unseparated_stance_identical(self):
        env = self.env(FakeBudget(installed=True), mode="route")
        self.admit_stub_source(env)
        target = np.asarray(env.q_ref)[env._qi].copy() + .02
        for mode, index, separated in (("hold", 0, True), ("first_foot", 0, True), ("route", 0, True),
                ("route", 2, False), ("route", 1, False), ("route", 1, True), ("route", 3, True)):
            for refine_hand in (False, True):
                with self.subTest(mode=mode, index=index, separated=separated, refine_hand=refine_hand):
                    env.mode, env._move_index, env._separated = mode, index, separated
                    env._released = True
                    base = self.guide(event_guidance=False, cartesian_feedback=True, refine_hand=refine_hand)
                    tail = self.guide(event_guidance=False, cartesian_feedback=True, refine_hand=refine_hand, refine_tail=True)
                    time = base.time(env)
                    tail.time(env)
                    np.testing.assert_array_equal(tail.correct_world_targets(env, target, time),
                        base.correct_world_targets(env, target, time))
                    with patch.object(base, "_target", return_value=(target, time)), \
                            patch.object(tail, "_target", return_value=(target, time)):
                        np.testing.assert_array_equal(tail.action(env), base.action(env))
