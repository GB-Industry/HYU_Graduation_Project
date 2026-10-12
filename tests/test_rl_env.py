"""Stage6 structural policy contract and authoritative native environment tests."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np

from boulder_v1 import rl_env
from boulder_v1.rl_env import BoulderEnv
from boulder_v1.rl_fixture import GOAL_RISE_M, make_rl_fixture
from boulder_v1.schema import Affordance, ClimberProfile, Limb
from boulder_v1.static_state import _integration_state


class RLFixtureTests(unittest.TestCase):
    def test_fixed_world_has_distinct_upper_steps_and_no_foot_equalities(self):
        scenes = []
        for profile in (ClimberProfile("baseline"), replace(ClimberProfile("longer"),
                        upper_arm_length=.3255, forearm_length=.2835,
                        thigh_length=.441, shin_length=.42)):
            model, data, scene, actual_profile, seed, inputs = make_rl_fixture(profile)
            self.assertIs(actual_profile, profile)
            self.assertEqual(data.time, 0.)
            self.assertEqual(len(seed), model.nq)
            self.assertEqual(model.nu, 25)
            self.assertFalse(any("foot" in model.equality(i).name for i in range(model.neq)))
            left, right = scene.region("foot_target"), scene.region("right_foot_target")
            self.assertAlmostEqual(right.position[0] + left.position[0], 0.)
            self.assertEqual(left.position[1:], right.position[1:])
            self.assertAlmostEqual(right.position[2] - scene.region("right_foot").position[2], .082)
            self.assertIn(Affordance.STEP, right.affordances)
            self.assertEqual(inputs["goal_rise_m"], GOAL_RISE_M)
            scenes.append(scene)
        self.assertEqual(*scenes)

    def test_configuration_rejects_invalid_budgets_and_profile(self):
        for kwargs in ({"max_actions": 0}, {"max_actions": True}, {"max_time_s": np.inf},
                       {"max_time_s": 0}, {"timestep": .003}, {"fatigue_enabled": 1},
                       {"profile": "baseline"}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                BoulderEnv(**kwargs)


class RLEnvContractTests(unittest.TestCase):
    def setUp(self):
        self.env = BoulderEnv()
        self.observation, self.info = self.env.reset(seed=17)

    def assert_observation(self, observation):
        self.assertTrue(self.env.observation_space.contains(observation))
        self.assertTrue(all(np.isfinite(v).all() for v in observation.values()))
        self.assertEqual(int(observation["observation_valid"][0]), 1)

    def test_seeded_reset_is_deterministic_and_does_not_retain_fatigue(self):
        first_data, first_manager = self.env.data, self.env.manager
        initial_fatigue = dict(first_manager.fatigue_snapshot())
        self.env.step(self.env.wait_action)
        self.assertTrue(all(self.env.manager.stamina[l] < initial_fatigue[l].stamina
                            for l in (Limb.LEFT_HAND, Limb.RIGHT_HAND)))
        observation, info = self.env.reset(seed=17)
        self.assertIsNot(self.env.data, first_data)
        self.assertIsNot(self.env.manager, first_manager)
        for key in observation:
            np.testing.assert_array_equal(observation[key], self.observation[key])
        self.assertEqual(info, self.info)
        self.assertEqual(dict(self.env.manager.fatigue_snapshot()), initial_fatigue)
        self.assert_observation(observation)

    def test_gymnasium_environment_contract(self):
        check_env(self.env, skip_render_check=True)

    def test_mask_is_structural_only_and_queries_are_observational(self):
        e = self.env
        state, fatigue = _integration_state(e.model, e.data).copy(), e.manager.fatigue_snapshot()
        with patch.object(rl_env, "choose_hand_reference", side_effect=AssertionError("future feasibility queried")):
            mask = e.action_masks()
            self.assertTrue(mask[e.action_index(Limb.RIGHT_HAND, "unreachable_target")])
            self.assertTrue(mask[e.action_index(Limb.LEFT_HAND, "reach_target")])
            self.assertTrue(mask[e.action_index(Limb.LEFT_FOOT, "right_foot_target")])
            self.assertTrue(mask[e.action_index(Limb.RIGHT_FOOT, "foot_target")])
            self.assertFalse(mask[e.action_index(Limb.RIGHT_HAND, "right_hand")])
            self.assertFalse(mask[e.action_index(Limb.LEFT_HAND, "right_hand")])
            self.assertFalse(mask[e.action_index(Limb.LEFT_HAND, "foot_target")])
            self.assertFalse(mask[e.action_index(Limb.RIGHT_FOOT, "right_foot")])
            self.assertTrue(mask[e.wait_action])
            mask[:] = False
            self.assertTrue(e.action_masks()[e.wait_action])
            self.assert_observation(e._observation())
        np.testing.assert_array_equal(_integration_state(e.model, e.data), state)
        self.assertEqual(e.manager.fatigue_snapshot(), fatigue)

    def test_invalid_actions_are_atomic_penalized_and_action_budget_truncates(self):
        e = self.env
        e.max_actions = 3
        state, fatigue = _integration_state(e.model, e.data).copy(), e.manager.fatigue_snapshot()
        for index, action in enumerate((-1, True, e.action_index(Limb.LEFT_HAND, "right_hand"))):
            observation, reward, terminated, truncated, info = e.step(action)
            self.assertEqual(reward, -.5)
            self.assertFalse(terminated)
            self.assertEqual(truncated, index == 2)
            self.assertEqual(info["status"], "INVALID_ACTION")
            self.assertFalse(info["goal_reached"])
            self.assertEqual(info["action_duration_s"], 0.)
            np.testing.assert_array_equal(_integration_state(e.model, e.data), state)
            self.assertEqual(e.manager.fatigue_snapshot(), fatigue)
            self.assert_observation(observation)
        self.assertEqual(info["termination_reason"], "ACTION_BUDGET")
        self.assertFalse(observation["action_mask"].any())
        with self.assertRaises(ResetNeeded):
            e.step(e.wait_action)

    def test_wait_is_native_attached_work_with_exact_fatigue_step_count(self):
        e = self.env
        reference, before = e.reference, e.manager.fatigue_snapshot()
        native_step, previous = mujoco.mj_step, e.data.qpos.copy()
        calls = 0

        def step(model, data):
            nonlocal calls, previous
            self.assertIs(model, e.model)
            self.assertIs(data, e.data)
            np.testing.assert_array_equal(data.qpos, previous)
            self.assertFalse(data.qfrc_applied.any() or data.xfrc_applied.any())
            native_step(model, data)
            previous = data.qpos.copy()
            np.testing.assert_array_equal(data.qfrc_actuator[:6], 0.)
            calls += 1

        with patch("mujoco.mj_step", side_effect=step):
            observation, reward, terminated, truncated, info = e.step(e.wait_action)
        self.assertEqual(calls, 500)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["status"], "SUCCESS")
        self.assertAlmostEqual(info["action_duration_s"], 1.)
        self.assertLess(reward, 0.)
        self.assertIs(e.reference, reference)
        self.assertEqual(info["native_state"].contact_configuration, dict(reference.contact_intent))
        self.assertTrue(info["readiness"]["ready"])
        for limb, fatigue in e.manager.fatigue_snapshot().items():
            self.assertEqual(fatigue.step_count - before[limb].step_count, calls)
            self.assertLess(fatigue.stamina, before[limb].stamina)
            self.assertTrue(fatigue.attached)
        self.assert_observation(observation)

    def test_time_budget_truncates_at_native_action_boundary(self):
        self.env.max_time_s = .5
        observation, reward, terminated, truncated, info = self.env.step(self.env.wait_action)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "TIME_BUDGET")
        self.assertAlmostEqual(info["episode_time_s"], 1.)
        self.assert_observation(observation)

    def test_local_candidate_exhaustion_is_not_masked_or_a_physical_reset(self):
        e = self.env
        action = e.action_index(Limb.RIGHT_HAND, "unreachable_target")
        self.assertTrue(e.action_masks()[action])
        state, fatigue, reference = _integration_state(e.model, e.data).copy(), e.manager.fatigue_snapshot(), e.reference
        observation, reward, terminated, truncated, info = e.step(action)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["status"], "BOUNDED_CANDIDATE_SET_EXHAUSTED")
        self.assertLess(reward, 0.)
        self.assertIsNone(e.last_transfer)
        self.assertIs(e.reference, reference)
        self.assertEqual(info["action_duration_s"], 0.)
        np.testing.assert_array_equal(_integration_state(e.model, e.data), state)
        self.assertEqual(e.manager.fatigue_snapshot(), fatigue)
        self.assertTrue(observation["action_mask"][action])
        self.assert_observation(observation)

    def test_undeclared_force_is_terminal_not_cleared_or_integrated(self):
        e = self.env
        e.data.qfrc_applied[0] = 1.
        state = _integration_state(e.model, e.data).copy()
        observation, reward, terminated, truncated, info = e.step(e.wait_action)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["physical_failure"])
        self.assertFalse(info["goal_reached"])
        self.assertLess(reward, 0.)
        np.testing.assert_array_equal(_integration_state(e.model, e.data), state)
        self.assert_observation(observation)

    def test_nonfinite_failure_has_explicit_stale_observation_flag(self):
        e = self.env
        e.data.qpos[0] = np.nan
        observation, reward, terminated, truncated, info = e.step(e.wait_action)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(e.observation_space.contains(observation))
        self.assertTrue(all(np.isfinite(v).all() for v in observation.values()))
        self.assertEqual(int(observation["observation_valid"][0]), 0)
        self.assertFalse(observation["action_mask"].any())
        self.assertFalse(info["observation_valid"])
        self.assertFalse(info["goal_reached"])
        self.assertTrue(np.isnan(e.data.qpos[0]))


class RLNativeTransferTests(unittest.TestCase):
    def test_primary_ascent_chains_exact_references_and_waits_after_changed_contacts(self):
        e = BoulderEnv()
        e.reset(seed=11)
        baseline_model = {name: getattr(e.model, name).copy() for name in (
            "body_mass", "body_inertia", "jnt_range", "dof_damping", "dof_armature", "geom_size",
            "geom_friction", "geom_solref", "geom_solimp", "actuator_gear", "actuator_ctrlrange", "eq_data")}
        native_execute = rl_env.execute_transfer
        calls = []

        def execute(model, data, scene, profile, reference, manager, request, **kwargs):
            self.assertIs(reference, e.reference)
            before = _integration_state(model, data).copy()
            self.assertEqual(dict(request.source_contacts), manager.contact_configuration())
            self.assertEqual(dict(request.support_contacts),
                             {l: h for l, h in request.source_contacts.items() if l != request.limb})
            with self.assertRaises(TypeError):
                request.source_contacts[request.limb] = "not_a_hold"
            result = native_execute(model, data, scene, profile, reference, manager, request, **kwargs)
            np.testing.assert_array_equal(result["initial_integration_state"], before)
            calls.append((reference, result))
            return result

        declarations = ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_FOOT, "foot_target"),
                        (Limb.LEFT_HAND, "left_reach_target"))
        with patch.object(rl_env, "execute_transfer", side_effect=execute):
            for index, (limb, target) in enumerate(declarations):
                observation, reward, terminated, truncated, info = e.step(e.action_index(limb, target))
                self.assertTrue(info["transfer_success"], f"Move {index}: {info['reason']}")
                self.assertFalse(truncated)
                self.assertEqual(terminated, index == 2)
                self.assertEqual(info["goal_reached"], index == 2)
                self.assertTrue(e.observation_space.contains(observation))
                self.assertEqual(info["native_state"], e.last_transfer["final_state"])
                self.assertIs(e.reference, e.last_transfer["final_reference"])
                np.testing.assert_array_equal(_integration_state(e.model, e.data),
                                              e.last_transfer["final_integration_state"])
                if index == 0:
                    incoming, fatigue = e.reference, dict(e.manager.stamina)
                    wait_observation, wait_reward, wait_terminal, wait_truncated, wait_info = e.step(e.wait_action)
                    self.assertEqual(wait_info["status"], "SUCCESS", wait_info["reason"])
                    self.assertFalse(wait_terminal or wait_truncated)
                    self.assertIs(e.reference, incoming)
                    self.assertTrue(e.observation_space.contains(wait_observation))
                    self.assertTrue(all(e.manager.stamina[l] < fatigue[l] for l in fatigue))
        for index in range(1, len(calls)):
            self.assertIs(calls[index][0], calls[index - 1][1]["final_reference"])
        foot = calls[1][1]["request"].foot_request
        self.assertAlmostEqual(foot.lift_m, .102)
        self.assertEqual(foot.airborne_pitch_rad, -.25)
        self.assertGreaterEqual(e._pelvis_z() - e._initial_z, GOAL_RISE_M)
        self.assertEqual(info["termination_reason"], "GOAL")
        self.assertGreater(reward, 4.)
        self.assertTrue(e.manager.fatigue_enabled)
        self.assertFalse(e.data.qfrc_applied.any() or e.data.xfrc_applied.any())
        for name, original in baseline_model.items():
            np.testing.assert_array_equal(getattr(e.model, name), original)
        for fatigue in e.manager.fatigue_snapshot().values():
            self.assertEqual(fatigue.step_count, round(e.data.time / e.timestep))
        self.assertFalse(observation["action_mask"].any())

    def test_explicitly_disabled_fatigue_keeps_unit_stamina_during_wait(self):
        e = BoulderEnv(fatigue_enabled=False)
        observation, info = e.reset(seed=3)
        self.assertFalse(info["fatigue_enabled"])
        observation, reward, terminated, truncated, info = e.step(e.wait_action)
        self.assertEqual(info["status"], "SUCCESS", info["reason"])
        self.assertFalse(terminated or truncated)
        self.assertTrue(all(s == 1. for s in e.manager.stamina.values()))
        self.assertTrue(e.observation_space.contains(observation))


if __name__ == "__main__":
    unittest.main()
