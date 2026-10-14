"""Finite bank, ordinary decision discount and scoped-only ending semantics."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, asdict, replace
import io
import json
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
import numpy as np

from boulder_v1 import pretraining as contract
from boulder_v1.rl_fixture import TASKS
from boulder_v1.schema import ClimberProfile, Limb
from scripts import validate_pretraining_contract as validator


STRONG = "typical_g850_f0.01_r0.05"


class ScopeDeclarationTests(unittest.TestCase):
    def test_scope_a_is_exact_nine_cell_bank_not_parameter_cross_product(self):
        scope = contract.SCOPE_A
        self.assertTrue(scope.training_ready)
        self.assertFalse(contract.SCOPE_B.training_ready)
        self.assertEqual(scope.adaptation, ("grip_capacity", "grip_fatigue_rate", "grip_recovery_rate"))
        self.assertEqual({(p.grip_capacity, p.grip_fatigue_rate, p.grip_recovery_rate)
                          for p in scope.profiles.values()}, {(850., .01, .05), (425., .05, .02), (425., .05, .1)})
        self.assertEqual(len(scope.profiles), 3)
        self.assertEqual(len(scope.tasks), 3)
        self.assertEqual(len(contract.scope_cases()), 9)
        self.assertEqual(set(scope.case_index), {(p, t) for p in scope.profiles for t in scope.tasks})
        base = ClimberProfile("baseline")
        for key, p in scope.profiles.items():
            self.assertEqual(replace(p, name=base.name, grip_capacity=base.grip_capacity,
                                     grip_fatigue_rate=base.grip_fatigue_rate,
                                     grip_recovery_rate=base.grip_recovery_rate), base)
            for task_name, task in scope.tasks.items():
                case = scope.case_index[(key, task_name)]
                self.assertIs(case.profile, p)
                self.assertIs(case.task, task)
                self.assertEqual(case.name, f"{key}/{task_name}")
        self.assertEqual(dict(scope.tasks), TASKS)
        self.assertEqual(asdict(scope.tasks["left_grip_easy"]), {"left_quality": 1., "right_quality": .3})
        self.assertEqual(asdict(scope.tasks["right_grip_easy"]), {"left_quality": .3, "right_quality": 1.})

    def test_declarations_are_deeply_immutable_and_not_aliased_to_mutable_inputs(self):
        for mapping in (contract.TRAINING_SCOPES, contract.PPO_CONTRACT, contract.GRIP_PROFILES,
                        contract.MORPHOLOGY_PROFILES, contract.SCOPE_TASKS, contract.SCOPE_A.profiles,
                        contract.SCOPE_A.tasks, contract.SCOPE_A.case_index, contract.SCOPE_B.case_index):
            with self.assertRaises(TypeError):
                mapping["new"] = None
        case = contract.scope_cases()[0]
        for obj, name, value in ((case, "name", "new"), (case.profile, "grip_capacity", 900.),
                                 (case.task, "left_quality", .15), (contract.SCOPE_A, "training_ready", False)):
            with self.assertRaises(FrozenInstanceError):
                setattr(obj, name, value)
        profiles = dict(contract.SCOPE_A.profiles)
        tasks = dict(contract.SCOPE_A.tasks)
        cases = dict(contract.SCOPE_A.case_index)
        copied = replace(contract.SCOPE_A, profiles=profiles, tasks=tasks, case_index=cases)
        profiles.clear()
        tasks.clear()
        cases.clear()
        self.assertEqual(len(copied.profiles), 3)
        self.assertEqual(len(copied.tasks), 3)
        self.assertEqual(len(copied.case_index), 9)
        with patch.dict(TASKS, {"symmetric": contract.TaskConfig(.2, .2)}):
            self.assertEqual(contract.SCOPE_A.tasks["symmetric"], contract.TaskConfig())

    def test_scope_b_declares_only_baseline_long_short_and_one_rom_variant(self):
        profiles = contract.SCOPE_B.profiles
        self.assertEqual(set(profiles), {"baseline", "longer", "shorter", "typical_rom95"})
        self.assertEqual(len(contract.scope_cases("B")), 4)
        self.assertEqual(set(contract.SCOPE_B.tasks), {"symmetric"})
        base = profiles["baseline"]
        for name, scale in (("longer", 1.05), ("shorter", .95)):
            for field in ("upper_arm_length", "forearm_length", "thigh_length", "shin_length"):
                self.assertAlmostEqual(getattr(profiles[name], field), getattr(base, field) * scale)
        self.assertEqual(replace(profiles["typical_rom95"], name="baseline", rom_scale=1.), base)
        for p in profiles.values():
            self.assertEqual((p.torso_length, p.shoulder_width, p.hip_width), (.55, .42, .3))
            self.assertEqual((p.mass_scale, p.strength_scale, p.power_scale), (1., 1., 1.))
            self.assertEqual((p.grip_capacity, p.grip_fatigue_rate, p.grip_recovery_rate), (850., .01, .1))

    def test_ordinary_ppo_contract_is_not_training_authorization(self):
        self.assertEqual(contract.PPO_CONTRACT["gamma"], .99)
        self.assertEqual(contract.PPO_CONTRACT["gae_lambda"], .95)
        self.assertFalse(contract.PPO_CONTRACT["duration_aware"])
        self.assertTrue(contract.PPO_CONTRACT["intrinsic_budget_terminal"])
        self.assertEqual(contract.PPO_CONTRACT["terminal_bootstrap"], 0.)
        self.assertTrue(contract.PPO_CONTRACT["nonterminal_rollout_bootstrap"])
        self.assertTrue(contract.PPO_CONTRACT["external_truncation_bootstrap"])
        self.assertFalse(contract.PPO_CONTRACT["training_authorized"])
        self.assertFalse(contract.PPO_CONTRACT["training_started"])


class NativeEnvDouble(gym.Env):
    """Flag/reference preservation only, not mocked physical success evidence."""
    def __init__(self):
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Dict({"qpos": spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)})
        self.wait_action = 1
        self.observation = {"qpos": np.array([.5], dtype=np.float32)}
        self.reference, self.model, self.data = object(), object(), object()
        self.mask = np.array([False, True])
        self.info = {"termination_reason": None, "native_state": object(), "action_duration_s": 12.59,
                     "route_evidence": object(), "reward_terms": {"goal": 0., "elapsed_time": -.6295}}
        self.terminated = self.truncated = False
        self.reset = Mock(return_value=(self.observation, self.info))
        self.action_index = Mock(return_value=0)
        self.action_masks = Mock(return_value=self.mask)
        self.step = Mock(side_effect=lambda action: (
            self.observation, -.3795, self.terminated, self.truncated, self.info))


class ScopedWrapperTests(unittest.TestCase):
    def setUp(self):
        self.base = NativeEnvDouble()
        self.constructor = patch.object(contract, "BoulderEnv", return_value=self.base)
        self.make = self.constructor.start()
        self.addCleanup(self.constructor.stop)

    def test_factory_passes_only_named_parameters_and_native_training_mode(self):
        for case in contract.scope_cases():
            e = contract.make_scoped_env(case.profile.name, case.task_name)
            self.assertIs(e.case, case)
            self.assertIs(e.unwrapped, self.base)
            self.make.assert_called_with(case.profile, task=case.task, execution_mode="training",
                                         fatigue_enabled=True, timestep=.002, max_actions=12,
                                         max_time_s=120., record_samples=False)
            self.assertIs(e.observation_space, self.base.observation_space)
            self.assertIs(e.action_space, self.base.action_space)
        e = contract.make_scoped_env(STRONG, max_actions=3, max_time_s=.5, record_samples=True)
        self.assertEqual(self.make.call_args.kwargs["max_actions"], 3)
        self.assertEqual(self.make.call_args.kwargs["max_time_s"], .5)
        self.assertTrue(self.make.call_args.kwargs["record_samples"])
        with self.assertRaises(AttributeError):
            e.case = contract.scope_cases()[1]

    def test_invalid_curriculum_or_budget_rejected_before_constructor(self):
        invalid = ({"profile_key": "longer"}, {"profile_key": ClimberProfile("custom")},
                   {"profile_key": "typical_g425_f0.2_r0.1"}, {"profile_key": []},
                   {"task_key": "unvalidated"}, {"task_key": contract.TaskConfig(.5, 1.)},
                   {"scope_key": "B"}, {"scope_key": []}, {"scope_key": "C"},
                   {"max_actions": True}, {"max_actions": 13}, {"max_actions": 0}, {"max_actions": 1.5},
                   {"max_time_s": 121.}, {"max_time_s": 0.}, {"max_time_s": True},
                   {"max_time_s": float("nan")}, {"max_time_s": float("inf")}, {"record_samples": 1},
                   {"timestep": .001}, {"fatigue_enabled": False}, {"profile": ClimberProfile("new")})
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                contract.make_scoped_env(**({"profile_key": STRONG} | kwargs))
        self.make.assert_not_called()
        for key in (None, [], "C"):
            with self.assertRaises(ValueError):
                contract.scope_cases(key)

    def test_reset_forwards_seed_without_case_switch_and_rejects_options_before_reset(self):
        e = contract.make_scoped_env(STRONG, "left_grip_easy")
        for options in (None, {}):
            observation, info = e.reset(seed=17, options=options)
            self.base.reset.assert_called_with(seed=17, options=options)
            self.assertIs(observation, self.base.observation)
            self.assertEqual(info["scope_case"], e.case.name)
            self.assertFalse(info["scope_budget_terminal"])
        self.base.reset.reset_mock()
        for options in ({"profile_key": STRONG}, {"task_key": "symmetric"}, {"source_seed": 5}):
            with self.assertRaises(ValueError):
                e.reset(seed=5, options=options)
        self.base.reset.assert_not_called()
        self.assertEqual(e.case.task_name, "left_grip_easy")

    def test_masks_and_action_encoding_are_delegated_without_feasibility_queries(self):
        e = contract.make_scoped_env(STRONG)
        self.assertEqual(e.wait_action, 1)
        self.assertIs(e.action_masks(), self.base.mask)
        self.assertEqual(e.action_index(Limb.RIGHT_HAND, "reach_target"), 0)
        self.base.action_index.assert_called_once_with(Limb.RIGHT_HAND, "reach_target")
        self.base.step.assert_not_called()

    def test_only_intrinsic_budget_flags_change_all_physical_payloads_keep_identity(self):
        e = contract.make_scoped_env(STRONG)
        scenarios = ((False, False, None, False, False, False),
                     (False, True, "ACTION_BUDGET", True, False, True),
                     (False, True, "TIME_BUDGET", True, False, True),
                     (True, False, "GOAL", True, False, False),
                     (True, False, "PHYSICAL_FAILURE", True, False, False),
                     (False, True, "EXTERNAL_LIMIT", False, True, False))
        for native_term, native_trunc, reason, expected_term, expected_trunc, budget in scenarios:
            self.base.terminated, self.base.truncated = native_term, native_trunc
            self.base.info["termination_reason"] = reason
            native_info = dict(self.base.info)
            native_reference, native_model, native_data = self.base.reference, self.base.model, self.base.data
            observation, reward, terminated, truncated, info = e.step(1)
            self.assertIs(observation, self.base.observation)
            self.assertEqual(reward, -.3795)
            self.assertEqual((terminated, truncated), (expected_term, expected_trunc))
            self.assertEqual((info["native_terminated"], info["native_truncated"]), (native_term, native_trunc))
            self.assertEqual(info["scope_budget_terminal"], budget)
            self.assertEqual(info["discount_contract"], "ordinary_per_action")
            for key, value in native_info.items():
                self.assertIs(info[key], value)
            self.assertEqual(self.base.info, native_info)
            self.assertIs(self.base.reference, native_reference)
            self.assertIs(self.base.model, native_model)
            self.assertIs(self.base.data, native_data)
            self.assertNotIn("TimeLimit.truncated", info)
            self.assertEqual(self.base.step(1)[2:4], (native_term, native_trunc))

    def test_numerical_unavailable_observation_is_not_repaired_or_bootstrapped(self):
        self.base.observation["observation_valid"] = np.array([0], dtype=np.int8)
        self.base.observation["action_mask"] = np.zeros(2, dtype=np.int8)
        self.base.terminated = True
        self.base.info["termination_reason"] = "PHYSICAL_FAILURE"
        e = contract.make_scoped_env(STRONG)
        observation, _, terminated, truncated, info = e.step(1)
        self.assertIs(observation, self.base.observation)
        self.assertEqual(observation["observation_valid"][0], 0)
        self.assertFalse(observation["action_mask"].any())
        self.assertTrue(terminated)
        self.assertFalse(truncated or info["scope_budget_terminal"])

    def test_external_time_limit_preserves_nonterminal_bootstrap_semantics(self):
        scoped = contract.make_scoped_env(STRONG)
        outer = gym.wrappers.TimeLimit(scoped, max_episode_steps=1)
        outer.reset(seed=17)
        _, _, terminated, truncated, info = outer.step(1)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(info["native_truncated"] or info["scope_budget_terminal"])


class DecisionDiscountTests(unittest.TestCase):
    def test_foot_hand_wait_and_zero_time_all_use_one_ordinary_gamma(self):
        factors = contract.gamma_per_transition((12.59, 7.112, 1., 0.))
        self.assertEqual(factors, (.99,) * 4)
        self.assertTrue(all(type(factor) is float for factor in factors))
        self.assertNotEqual(factors[0], .99 ** 12.59)
        self.assertNotEqual(factors[-1], 1.)
        self.assertEqual(contract.gamma_per_transition(iter((0., 1.))), (.99, .99))

    def test_goal_on_third_action_uses_gamma_squared_not_next_state_weight(self):
        self.assertAlmostEqual(contract.discounted_return((0., 0., 5.)), 5. * .9801)
        self.assertNotAlmostEqual(contract.discounted_return((0., 0., 5.)), 5. * .970299)
        self.assertEqual(contract.discounted_return(()), 0.)
        self.assertEqual(contract.gamma_per_transition(()), ())
        self.assertEqual(contract.discounted_return((1., 2., -3.), gamma=1.), 0.)

    def test_inserting_wait_invalid_or_rejection_does_not_shortcut_positive_goal(self):
        baseline = contract.discounted_return((0., 0., 5.))
        for cost in (-.05, -.5, -1.):
            self.assertLess(contract.discounted_return((cost, 0., 0., 5.)), baseline)
        self.assertLess(contract.discounted_return((-.5,) * 12), 0.)
        self.assertLess(contract.discounted_return((-1.,) * 12), 0.)
        self.assertLess(contract.discounted_return((-.05,) * 12), 0.)
        self.assertGreater(contract.discounted_return((.25, -.25, 5.29)),
                           contract.discounted_return((.25, -3.56)))

    def test_discount_analysis_rejects_nonfinite_boolean_or_negative_duration_inputs(self):
        for value in (True, 0., -1., 1.1, float("nan"), float("inf"), ".99"):
            for helper, inputs in ((contract.discounted_return, (1.,)), (contract.gamma_per_transition, (1.,))):
                with self.subTest(value=value, helper=helper), self.assertRaises(ValueError):
                    helper(inputs, gamma=value)
        for value in (True, -1., float("nan"), float("inf"), "1"):
            with self.assertRaises(ValueError):
                contract.gamma_per_transition((value,))
        for value in (True, float("nan"), float("inf"), "1"):
            with self.assertRaises(ValueError):
                contract.discounted_return((value,))


class ValidationCLITests(unittest.TestCase):
    def test_default_report_is_definition_only_not_native_or_training(self):
        sink = io.StringIO()
        with patch.object(validator, "native_smoke") as native, redirect_stdout(sink):
            self.assertEqual(validator.main([]), 0)
        native.assert_not_called()
        report = json.loads(sink.getvalue())
        self.assertTrue(report["scopes"]["A"]["training_ready"])
        self.assertFalse(report["scopes"]["B"]["training_ready"])
        self.assertFalse(report["training_authorized"] or report["training_started"])
        self.assertEqual(len(report["scopes"]["A"]["cases"]), 9)
        self.assertIn("Both routes reach goals", report["native_choice_evidence"]["strong"])
        self.assertIn("B reaches goal", report["native_choice_evidence"]["weak_left_grip_easy"])
        self.assertIn("A reaches goal", report["native_choice_evidence"]["weak_right_grip_easy"])
        self.assertAlmostEqual(report["discount_analysis"]["third_action_goal_reward_weight"], .9801)
        self.assertAlmostEqual(report["discount_analysis"]["next_state_weight_after_three_actions"], .970299)
        self.assertNotIn("native_smoke", report)

    def test_cli_runs_only_explicit_native_request_and_propagates_failure(self):
        for passed in (True, False):
            with patch.object(validator, "native_smoke", return_value={"native_smoke_passed": passed}) as native, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(validator.main(["--native"]), 0 if passed else 1)
            native.assert_called_once_with(STRONG, "symmetric")
        with patch.object(validator, "native_smoke") as native, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                validator.main(["--native", "--profile-key", "longer"])
        native.assert_not_called()


class NativeScopedContractTests(unittest.TestCase):
    def test_real_attached_wait_and_invalid_decisions_end_at_intrinsic_horizon(self):
        result = validator.native_smoke()
        self.assertTrue(result["native_smoke_passed"], result)
        self.assertEqual(len(result["invalid_decisions"]), 11)
        self.assertAlmostEqual(result["source_time_s"], 2.)
        self.assertAlmostEqual(result["native_time_s"], 3.)
        self.assertLess(result["undiscounted_return"], 0.)

    def test_gymnasium_checker_accepts_scoped_wrapper(self):
        e = contract.make_scoped_env(STRONG)
        try:
            check_env(e, skip_render_check=True)
        finally:
            e.close()


if __name__ == "__main__":
    unittest.main()
