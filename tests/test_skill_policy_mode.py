"""Synthetic policy-mode contracts, not native trajectory or climb evidence."""
from dataclasses import replace
import pickle
import sys
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from gymnasium.error import ResetNeeded
import numpy as np

from boulder_v1 import rl_env
from boulder_v1.fatigue import HandFatigueState
from boulder_v1.rl_env import BoulderEnv
from boulder_v1.schema import Affordance, BoulderScene, ClimberProfile, ContactRegion, Limb, SourceType
from boulder_v1.static_state import StaticReference
from boulder_v1.transfers import TransferRequest


HOLD_IDS = ("left_foot", "left_hand", "right_foot", "right_hand", "reach_target",
            "left_reach_target", "unreachable_target", "foot_target", "right_foot_target")
SHAPES = {"profile": (14,), "qpos": (32,), "qvel": (31,), "control_reference": (32,),
          "warmstart": (31,), "motor_limits": (25,), "control": (25,), "contacts": (4, 10),
          "hands": (2, 6), "feet": (2, 5), "holds": (9, 12), "progress": (4,),
          "action_mask": (37,), "observation_valid": (1,)}
INFO_KEYS = {"observation_schema_version", "status", "reason", "native_state", "native_time_s",
             "episode_time_s", "action_duration_s", "actions_taken", "fatigue_enabled", "fatigue",
             "readiness", "pelvis_highwater_gain_m", "observation_valid"}
STEP_INFO_KEYS = INFO_KEYS | {"goal_reached", "physical_failure", "transfer_success", "reward_terms",
                              "termination_reason"}
MOVES = ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_FOOT, "foot_target"),
         (Limb.LEFT_HAND, "left_reach_target"), (Limb.RIGHT_FOOT, "right_foot_target"))


class SkillPolicyModeTests(unittest.TestCase):
    def setUp(self):
        # No model compilation, source solve, live forward or integration is used.
        for name in ("mj_step", "mj_forward", "mj_resetData"):
            self.enterContext(patch("mujoco." + name, side_effect=AssertionError("Native work forbidden")))
        self.profile = ClimberProfile("synthetic")
        self.seed = np.zeros(32)
        self.seed[2:4] = (1., 1.)
        self.starts = {limb: limb.value.lower() for limb in Limb}
        regions = []
        for index, hold in enumerate(HOLD_IDS):
            foot = "foot" in hold
            regions.append(ContactRegion(hold, SourceType.HOLD, (index * .1, 0.,
                .082 if foot and "target" in hold else 0.), (0., 0., 1.) if foot else (0., -1., 0.),
                .9, frozenset((Affordance.STEP if foot else Affordance.GRASP,)),
                half_size=(.06, .05, .03) if foot else None))
        self.scene = BoulderScene("synthetic", 1., (), tuple(regions), self.starts)
        self.model = SimpleNamespace(nq=32, nv=31, nu=25,
            actuator_trnid=np.column_stack((np.arange(1, 26), np.zeros(25, dtype=int))),
            jnt_qposadr=np.r_[0, np.arange(7, 32)], jnt_range=np.tile((-2., 2.), (26, 1)),
            actuator_gear=np.tile((100., 0., 0., 0., 0., 0.), (25, 1)),
            body_subtreemass=np.array([70.]), opt=SimpleNamespace(gravity=np.array((0., 0., -9.81))),
            body=lambda name: SimpleNamespace(id=0), joint=lambda index: SimpleNamespace(name=f"joint_{index}"))
        self.fixture = self.enterContext(patch.object(rl_env, "make_rl_fixture", return_value=(
            self.model, self.new_data(), self.scene, self.profile, self.seed, {"synthetic": True})))
        self.enterContext(patch("mujoco.MjData", side_effect=lambda model: self.new_data()))
        self.initialize = self.enterContext(patch.object(rl_env, "initialize_static_reference",
                                                       side_effect=self.initialize_source))
        self.static = self.enterContext(patch.object(rl_env, "execute_static_hold", side_effect=self.settle_source))
        self.enterContext(patch.object(rl_env, "_integration_state", side_effect=self.integration_state))
        self.enterContext(patch.object(rl_env, "_finite_state", side_effect=lambda model, data:
            all(np.isfinite(value).all() for value in vars(data).values())))
        self.enterContext(patch.object(rl_env, "fresh_data", side_effect=lambda model, data:
            SimpleNamespace(body=lambda name: SimpleNamespace(xpos=data.qpos[:3].copy()))))
        self.enterContext(patch.object(rl_env, "get_state_summary", side_effect=lambda model, data, manager:
            SimpleNamespace(contact_configuration=manager.contact_configuration())))
        self.motion = SimpleNamespace(prepare_s=4.)
        self.selection = SimpleNamespace(feasible=True, motion=self.motion, selected_name="small_down",
            classification="GEOMETRICALLY_FEASIBLE", reason="Synthetic scratch result, not native evidence",
            assessments=(("small_down", MappingProxyType({"source_reference": object()})),))
        self.chooser = Mock(name="choose_foot_reference", return_value=self.selection)
        self.enterContext(patch.dict(sys.modules, {"boulder_v1.foot_reference_candidates":
            SimpleNamespace(choose_foot_reference=self.chooser)}))
        self.stock = self.enterContext(patch.object(rl_env, "foot_motion", return_value=self.motion))
        self.hand_selection = SimpleNamespace(motion=SimpleNamespace(prepare_s=2.),
                                              classification="GEOMETRICALLY_FEASIBLE", reason="Synthetic hand")
        self.hand = self.enterContext(patch.object(rl_env, "choose_hand_reference", return_value=self.hand_selection))
        self.execute = self.enterContext(patch.object(rl_env, "execute_transfer", side_effect=self.execute_transfer))
        self.rise = .03

    def new_data(self):
        return SimpleNamespace(time=0., qpos=self.seed.copy(), qvel=np.zeros(31), ctrl=np.zeros(25),
            qacc=np.zeros(31), qacc_warmstart=np.zeros(31), qfrc_actuator=np.zeros(31),
            qfrc_constraint=np.zeros(31), efc_force=np.zeros(2), eq_active=np.array([1, 1, 0, 0], dtype=np.uint8),
            qfrc_applied=np.zeros(31), xfrc_applied=np.zeros((2, 6)))

    def integration_state(self, model, data):
        return np.concatenate(([data.time], *(getattr(data, name).ravel() for name in (
            "qpos", "qvel", "ctrl", "qacc_warmstart", "eq_active", "qfrc_applied", "xfrc_applied"))))

    def initialize_source(self, model, data, scene, profile, seed, intent):
        self.contacts = dict(intent)
        self.fatigue = {limb: HandFatigueState(attached=True, region_id=hold, base_capacity=850.,
            effective_capacity=680., stamina=.8, load=20.) for limb, hold in intent.items() if limb.is_hand}
        manager = SimpleNamespace(fatigue_enabled=False, stamina={limb: .8 for limb in self.fatigue},
            contact_configuration=lambda: dict(self.contacts), contact_snapshot=self.snapshot,
            fatigue_snapshot=lambda: MappingProxyType(dict(self.fatigue)), registered_attachment=Mock())
        manager.enable_fatigue = Mock(side_effect=lambda: setattr(manager, "fatigue_enabled", True))
        return self.reference(data), manager

    def reference(self, data):
        return StaticReference(tuple(data.qpos), {f"joint_{i}": float(data.qpos[i + 6]) for i in range(1, 26)},
                               self.contacts, ())

    def settle_source(self, model, data, scene, profile, reference, manager, **kwargs):
        data.time = 3.
        self.fatigue = {limb: replace(state, time=3., step_count=1500) for limb, state in self.fatigue.items()}
        return {"success": True, "reason": "Synthetic settled source", "readiness": {"ready": True}}

    def snapshot(self):
        return SimpleNamespace(configuration=dict(self.contacts),
            hands={limb: SimpleNamespace(active=True, valid=True, load=20., capacity=680.)
                   for limb in Limb if limb.is_hand},
            feet={limb: SimpleNamespace(supporting=True, slipping=False, normal_force=100.,
                tangential_force=0., tangential_speed=0.) for limb in Limb if limb.is_foot})

    def execute_transfer(self, model, data, scene, profile, reference, manager, request, **kwargs):
        self.assertIs(reference, self.env.reference)
        self.assertEqual(dict(request.source_contacts), self.contacts)
        self.contacts[request.limb] = request.target
        data.time += .002
        data.qpos[2] += self.rise
        self.fatigue = {limb: replace(state, step_count=state.step_count + 1, time=data.time)
                        for limb, state in self.fatigue.items()}
        return {"success": True, "status": "SUCCESS", "reason": "Synthetic execution", "released": True,
                "steps": 1, "final_reference": self.reference(data), "readiness": {"ready": True}}

    def make_env(self, **kwargs):
        self.env = BoulderEnv(**kwargs)
        self.assertIsNone(self.env.last_foot_selection)
        self.observation, self.info = self.env.reset(seed=17)
        return self.env

    def assert_observation(self, observation):
        self.assertEqual({key: value.shape for key, value in observation.items()}, SHAPES)
        self.assertTrue(self.env.observation_space.contains(observation))
        self.assertTrue(all(np.isfinite(value).all() for value in observation.values()))
        np.testing.assert_array_equal(observation["action_mask"], self.env.action_masks())

    def source_bytes(self):
        return {name: np.asarray(value).tobytes() for name, value in vars(self.env.data).items()}

    def test_constructor_default_and_modes_keep_original_fixture_spaces_and_reset_info(self):
        observations = []
        for kwargs in ({}, {"foot_reference_mode": "stock"}, {"foot_reference_mode": "bounded"}):
            with self.subTest(kwargs=kwargs):
                env = self.make_env(**kwargs)
                self.assertEqual(env.foot_reference_mode, kwargs.get("foot_reference_mode", "stock"))
                self.fixture.assert_called_with(None, .002, task=None)
                self.assertEqual(env.hold_ids, HOLD_IDS)
                self.assertEqual(env.action_space.n, 37)
                self.assertEqual((env.max_actions, env.max_time_s), (12, 120.))
                self.assertEqual(set(self.info), INFO_KEYS)
                self.assertEqual(self.info["observation_schema_version"], 2)
                self.assertTrue(self.info["observation_valid"])
                self.assertTrue(self.info["fatigue_enabled"])
                self.assertEqual(self.info["status"], "RESET")
                self.assertIsNone(env.last_selection)
                self.assert_observation(self.observation)
                observations.append(self.observation)
        for observation in observations[1:]:
            for key in observation:
                np.testing.assert_array_equal(observation[key], observations[0][key])
        self.chooser.assert_not_called()
        self.stock.assert_not_called()

    def test_invalid_modes_reject_before_fixture_construction(self):
        self.fixture.reset_mock()
        for mode in (None, True, False, 0, 1, "", "adaptive", "STOCK", [], {}):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "foot_reference_mode"):
                BoulderEnv(foot_reference_mode=mode)
        self.fixture.assert_not_called()

    def test_stock_reset_preserves_disabled_fatigue_and_source_hold_parameters(self):
        env = self.make_env(fatigue_enabled=False)
        self.assertFalse(self.info["fatigue_enabled"])
        env.manager.enable_fatigue.assert_not_called()
        self.static.assert_called_once_with(env.model, env.data, env.scene, env.profile, env.reference, env.manager,
                                            duration=2., settle=1., score_window=.5, keep_samples=False)
        self.assertEqual((env._actions, env._elapsed, env._done), (0, 0., False))
        self.assertTrue(self.observation["observation_valid"][0])
        self.assertTrue(self.observation["action_mask"][env.wait_action])
        self.assertIsNone(env.last_selection)
        self.assertIsNone(env.last_foot_selection)
        self.assert_observation(self.observation)

    def test_stock_foot_retains_exact_original_call_and_info_keys(self):
        env = self.make_env()
        incoming = env.reference
        observation, reward, terminated, truncated, info = env.step(env.action_index(*MOVES[1]))
        request = self.execute.call_args.args[6]
        self.stock.assert_called_once_with(env.model, env.data, env.scene, env.profile,
                                           replace(request, whole_body=None), 4.)
        self.assertEqual((request.foot_request.lift_s, request.foot_request.separation_m,
                          request.foot_request.separation_s), (1.5, 0., 0.))
        self.assertIs(self.stock.call_args.args[4].foot_request, request.foot_request)
        self.chooser.assert_not_called()
        self.assertIs(self.execute.call_args.args[4], incoming)
        self.assertIs(request.whole_body, self.motion)
        self.assertIsNone(env.last_selection)
        self.assertIsNone(env.last_foot_selection)
        self.assertEqual(set(info), STEP_INFO_KEYS)
        self.assertFalse(terminated or truncated)
        self.assertAlmostEqual(reward, 10. * self.rise + .25 - .05 * .002)
        self.assert_observation(observation)

    def test_bounded_foot_uses_lazy_chooser_with_exact_incoming_reference_and_request(self):
        env = self.make_env(foot_reference_mode="bounded", record_samples=True)
        incoming, before, fatigue = env.reference, self.source_bytes(), env.manager.fatigue_snapshot()

        def choose(*args, **kwargs):
            self.assertEqual(self.source_bytes(), before)
            self.assertEqual(env.manager.fatigue_snapshot(), fatigue)
            return self.selection

        self.chooser.side_effect = choose
        observation, reward, terminated, truncated, info = env.step(env.action_index(*MOVES[1]))
        call = self.chooser.call_args
        self.assertEqual(call.args[:4], (env.model, env.data, env.scene, env.profile))
        self.assertIs(call.args[4], incoming)
        self.assertIs(call.args[5], env.manager)
        self.assertEqual(call.kwargs, {"prepare_s": 4.})
        request = call.args[6]
        self.assertIsInstance(request, TransferRequest)
        self.assertIsNone(request.whole_body)
        self.assertEqual(dict(request.source_contacts), self.starts)
        self.assertEqual(dict(request.support_contacts), {l: h for l, h in self.starts.items() if l != request.limb})
        self.assertEqual(request.hand_reach_s, 3.)
        self.assertAlmostEqual(request.foot_request.lift_m, .102)
        self.assertEqual(request.foot_request.airborne_pitch_rad, -.25)
        self.assertEqual(request.foot_request.clearance_m, .02)
        self.assertEqual(request.foot_request.settle_timeout_s, 5.)
        self.assertEqual((request.foot_request.lift_s, request.foot_request.separation_m,
                          request.foot_request.separation_s), (3., .01, .3))
        executed = self.execute.call_args
        self.assertIs(executed.args[4], incoming)
        self.assertEqual(executed.args[6], replace(request, whole_body=self.motion))
        self.assertIs(executed.args[6].foot_request, request.foot_request)
        foot = executed.args[6].foot_request
        self.assertEqual((foot.lift_s, foot.separation_m, foot.separation_s), (3., .01, .3))
        self.assertEqual(executed.kwargs, {"keep_samples": True})
        self.assertIs(env.last_foot_selection, self.selection)
        self.assertIsNone(env.last_selection)
        self.assertIs(env.reference, env.last_transfer["final_reference"])
        self.stock.assert_not_called()
        self.assertFalse(terminated or truncated)
        self.assertEqual(set(info), STEP_INFO_KEYS)
        pickle.dumps(info)  # Frozen assessment mappings must not leak into info.
        self.assert_observation(observation)
        env.action_masks()
        env._observation()
        self.chooser.assert_called_once()

    def test_candidate_name_does_not_change_observation_mask_reward_flags_or_info(self):
        baseline = None
        names = ("stock", "stock_lateral_half_rise", "stock_lateral_no_rise",
                 "half_lateral_no_rise", "no_translation", "small_down")
        for mode, name in (("stock", "stock"), *(("bounded", name) for name in names)):
            with self.subTest(mode=mode, name=name):
                env = self.make_env(foot_reference_mode=mode)
                self.selection.selected_name = name
                result = env.step(env.action_index(*MOVES[1]))
                self.assert_observation(result[0])
                self.assertIsNone(env.last_selection)
                self.assertIs(env.last_foot_selection, self.selection if mode == "bounded" else None)
                if baseline is None:
                    baseline, state = result, self.source_bytes()
                else:
                    for key in result[0]:
                        np.testing.assert_array_equal(result[0][key], baseline[0][key])
                    self.assertEqual(result[1:], baseline[1:])
                    self.assertEqual(self.source_bytes(), state)

    def test_failed_chooser_is_atomic_minus_one_until_original_action_horizon(self):
        for classification in ("LOCAL_FOOT_REFERENCE_SET_EXHAUSTED", "SOURCE_INFEASIBLE", "CUSTOM_FOOT_REJECTION"):
            with self.subTest(classification=classification):
                env = self.make_env(foot_reference_mode="bounded", max_actions=3)
                selection = SimpleNamespace(feasible=False, motion=None, selected_name=None, assessments=(),
                                             classification=classification, reason="Synthetic bounded rejection")
                self.chooser.return_value = selection
                before, fatigue, incoming = self.source_bytes(), env.manager.fatigue_snapshot(), env.reference
                action = env.action_index(*MOVES[1])
                mask = env.action_masks()
                for index in range(3):
                    observation, reward, terminated, truncated, info = env.step(action)
                    self.assertEqual(reward, -1.)
                    self.assertFalse(terminated)
                    self.assertEqual(truncated, index == 2)
                    self.assertEqual((info["status"], info["reason"]), (classification, selection.reason))
                    self.assertEqual(info["reward_terms"]["rejected_transfer"], -1.)
                    self.assertEqual(info["action_duration_s"], 0.)
                    self.assertEqual(info["episode_time_s"], 0.)
                    self.assertEqual(info["actions_taken"], index + 1)
                    self.assertFalse(info["goal_reached"] or info["physical_failure"] or info["transfer_success"])
                    self.assertEqual(self.source_bytes(), before)
                    self.assertEqual(env.manager.fatigue_snapshot(), fatigue)
                    self.assertIs(env.reference, incoming)
                    self.assertIs(env.last_foot_selection, selection)
                    self.assertIsNone(env.last_selection)
                    self.assertIsNone(env.last_transfer)
                    self.assert_observation(observation)
                    for key in observation.keys() - {"progress", "action_mask"}:
                        np.testing.assert_array_equal(observation[key], self.observation[key])
                    np.testing.assert_array_equal(observation["action_mask"], np.zeros_like(mask) if truncated else mask)
                self.assertEqual(info["termination_reason"], "ACTION_BUDGET")
                with self.assertRaises(ResetNeeded):
                    env.step(action)
        self.execute.assert_not_called()
        self.stock.assert_not_called()

    def test_selection_fields_clear_on_each_action_and_reset_without_crossing_hand_field(self):
        env = self.make_env(foot_reference_mode="bounded")
        self.chooser.return_value = SimpleNamespace(motion=None, feasible=False, classification="REJECTED", reason="test")
        env.step(env.action_index(*MOVES[1]))
        self.assertIsNotNone(env.last_foot_selection)
        env.step(-1)
        self.assertIsNone(env.last_foot_selection)
        self.assertIsNone(env.last_selection)
        env.step(env.action_index(*MOVES[0]))
        self.assertIsNone(env.last_foot_selection)
        self.assertIs(env.last_selection, self.hand_selection)
        env.step(env.action_index(*MOVES[1]))
        self.assertIsNone(env.last_selection)
        with patch.object(env, "_wait", return_value=(True, "SUCCESS", "Synthetic WAIT")):
            env.step(env.wait_action)
        self.assertIsNone(env.last_foot_selection)
        self.assertIsNone(env.last_selection)
        env.step(env.action_index(*MOVES[1]))
        old_data, old_manager = env.data, env.manager
        observation, info = env.reset(seed=17)
        self.assertIsNot(env.data, old_data)
        self.assertIsNot(env.manager, old_manager)
        self.assertIsNone(env.last_foot_selection)
        self.assertIsNone(env.last_selection)
        self.assertIsNone(env.last_transfer)
        for key in observation:
            np.testing.assert_array_equal(observation[key], self.observation[key])
        self.assertEqual(info, self.info)

    def test_structural_queries_never_use_candidate_feasibility_or_change_source(self):
        env = self.make_env(foot_reference_mode="bounded")
        before, fatigue = self.source_bytes(), env.manager.fatigue_snapshot()
        self.chooser.side_effect = AssertionError("Mask/observation queried the chooser")
        self.hand.side_effect = AssertionError("Mask/observation queried the hand selector")
        mask = env.action_masks()
        self.assertTrue(mask[env.action_index(Limb.RIGHT_HAND, "unreachable_target")])
        self.assertTrue(mask[env.action_index(Limb.LEFT_FOOT, "right_foot_target")])
        self.assertTrue(mask[env.action_index(Limb.RIGHT_FOOT, "foot_target")])
        self.assertFalse(mask[env.action_index(Limb.LEFT_HAND, "right_hand")])
        self.assertFalse(mask[env.action_index(Limb.LEFT_HAND, "foot_target")])
        self.assertTrue(mask[env.wait_action])
        mask[:] = False
        self.assert_observation(env._observation())
        self.assertTrue(env.action_masks()[env.wait_action])
        self.assertEqual(self.source_bytes(), before)
        self.assertEqual(env.manager.fatigue_snapshot(), fatigue)

    def test_four_short_goal_patterns_chain_exact_references_in_both_modes(self):
        for mode in ("stock", "bounded"):
            for pattern in ((0, 1, 2), (2, 3, 0), (0, 2, 1), (2, 0, 3)):
                with self.subTest(mode=mode, pattern=pattern):
                    env = self.make_env(foot_reference_mode=mode)
                    incoming = env.reference
                    for index, move in enumerate(pattern):
                        observation, reward, terminated, truncated, info = env.step(env.action_index(*MOVES[move]))
                        self.assertIs(self.execute.call_args.args[4], incoming)
                        incoming = env.last_transfer["final_reference"]
                        self.assertIs(env.reference, incoming)
                        self.assertFalse(truncated)
                        self.assertEqual(terminated, index == 2)
                        self.assertEqual(info["goal_reached"], index == 2)
                        self.assertTrue(info["transfer_success"])
                        self.assertEqual(info["termination_reason"], "GOAL" if index == 2 else None)
                        self.assertEqual(info["reward_terms"]["goal"], 5. if index == 2 else 0.)
                        self.assertEqual(info["reward_terms"]["valid_transfer"], .25)
                        self.assert_observation(observation)
                    self.assertFalse(observation["action_mask"].any())
                    with self.assertRaises(ResetNeeded):
                        env.step(env.wait_action)

    def test_goal_still_requires_rise_both_hands_and_an_upper_foot(self):
        for moves, rise in (((0, 2), .1), ((0, 1), .1), ((0, 1, 2), 0.)):
            with self.subTest(moves=moves, rise=rise):
                env = self.make_env(foot_reference_mode="bounded")
                self.rise = rise
                for move in moves:
                    observation, reward, terminated, truncated, info = env.step(env.action_index(*MOVES[move]))
                    self.assertFalse(terminated or truncated or info["goal_reached"])
                    self.assertEqual(info["reward_terms"]["goal"], 0.)
                    self.assert_observation(observation)

    def test_native_budget_and_failure_flags_are_not_wrapped_or_extended(self):
        env = self.make_env(foot_reference_mode="bounded", max_time_s=.001)
        observation, reward, terminated, truncated, info = env.step(env.action_index(*MOVES[1]))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "TIME_BUDGET")
        self.assertAlmostEqual(info["action_duration_s"], .002)
        self.assertFalse(observation["action_mask"].any())
        self.execute.side_effect = None
        for steps, released in ((0, False), (0, True), (1, False)):
            with self.subTest(steps=steps, released=released):
                env = self.make_env(foot_reference_mode="bounded")
                self.execute.return_value = {"success": False, "status": "CONTACT_LOSS", "reason": "Synthetic failure",
                    "readiness": {"ready": False}, "steps": steps, "released": released}
                observation, reward, terminated, truncated, info = env.step(env.action_index(*MOVES[1]))
                failure = bool(steps or released)
                self.assertEqual(terminated, failure)
                self.assertFalse(truncated)
                self.assertEqual(info["physical_failure"], failure)
                self.assertEqual(reward, -3. if failure else -1.)
                self.assertEqual(bool(observation["action_mask"].any()), not failure)
                self.assert_observation(observation)

    def test_invalid_sources_stop_before_selection_and_keep_stale_nonfinite_contract(self):
        for corruption in ("nonfinite", "force", "intent", "reference"):
            with self.subTest(corruption=corruption):
                env = self.make_env(foot_reference_mode="bounded")
                if corruption == "nonfinite":
                    env.data.qpos[0] = np.nan
                elif corruption == "force":
                    env.data.qfrc_applied[0] = 1.
                elif corruption == "intent":
                    self.contacts[Limb.RIGHT_HAND] = "reach_target"
                else:
                    env.reference = replace(env.reference, target_pose={})
                before = self.source_bytes()
                observation, reward, terminated, truncated, info = env.step(env.action_index(*MOVES[1]))
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertTrue(info["physical_failure"])
                self.assertFalse(info["goal_reached"])
                self.assertEqual(info["status"], "PHYSICAL_FAILURE")
                self.assertEqual(reward, -5. if corruption in ("nonfinite", "reference") else -3.)
                self.assertEqual(self.source_bytes(), before)
                self.assertEqual(int(observation["observation_valid"][0]), int(corruption not in ("nonfinite", "reference")))
                self.assertFalse(observation["action_mask"].any())
                self.assert_observation(observation)
                if corruption == "nonfinite":
                    self.assertTrue(np.isnan(env.data.qpos[0]))
                    for key in observation.keys() - {"observation_valid", "action_mask"}:
                        np.testing.assert_array_equal(observation[key], self.observation[key])
        self.chooser.assert_not_called()
        self.hand.assert_not_called()
        self.stock.assert_not_called()
        self.execute.assert_not_called()

    def test_reference_generation_mutation_still_raises_before_execution(self):
        for mutation in ("state", "fatigue"):
            with self.subTest(mutation=mutation):
                env = self.make_env(foot_reference_mode="bounded")

                def mutate(*args, **kwargs):
                    if mutation == "state":
                        env.data.eq_active[0] = 0
                    else:
                        self.fatigue[Limb.LEFT_HAND] = replace(self.fatigue[Limb.LEFT_HAND], stamina=.7)
                    return self.selection

                self.chooser.side_effect = mutate
                with self.assertRaisesRegex(RuntimeError, "mutated authoritative native state or fatigue"):
                    env.step(env.action_index(*MOVES[1]))
        self.execute.assert_not_called()

    def test_unknown_chooser_and_source_errors_propagate_without_fabricated_results(self):
        env = self.make_env(foot_reference_mode="bounded")
        before = self.source_bytes()
        for error in (ValueError("unknown source"), TypeError("bad chooser"), RuntimeError("chooser failure")):
            with self.subTest(error=error):
                self.chooser.side_effect = error
                with self.assertRaises(type(error)) as caught:
                    env.step(env.action_index(*MOVES[1]))
                self.assertIs(caught.exception, error)
                self.assertEqual(self.source_bytes(), before)
        self.execute.assert_not_called()
        self.static.side_effect = None
        self.static.return_value = {"success": False, "reason": "Synthetic broken source"}
        with self.assertRaisesRegex(RuntimeError, "Native source initialization failed: Synthetic broken source"):
            env.reset()
        self.fixture.side_effect = ValueError("Unknown bounded RL task: missing")
        with self.assertRaisesRegex(ValueError, "Unknown bounded RL task"):
            BoulderEnv(task="missing", foot_reference_mode="bounded")


if __name__ == "__main__":
    unittest.main()
