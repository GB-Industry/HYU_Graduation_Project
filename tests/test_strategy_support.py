"""Focused fake-environment tests; all native calls below are synthetic taps.

Run with the read-only historical interpreter and explicit active PYTHONPATH.
No fixture solves, learned actors, training, or heavy native episodes are run.
"""
from collections import namedtuple
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from scripts import evaluation_support as evaluation
from scripts import ppo_pilot_support as pilot
from scripts import strategy_support as strategy
from boulder_v1.schema import Limb
from tests import test_ppo_pilot_support as synthetic


def declaration():
    return {"id": "B2-declared", "category": "held_out_grip",
            "profile": {"name": "declared", "grip_capacity": 613., "grip_fatigue_rate": .037,
                        "grip_recovery_rate": .081},
            "task": {"left_quality": .8, "right_quality": .3}}


def observation(case=None):
    case = case or evaluation.EvaluationCase.from_dict(declaration() | {"scope": "held_out"})
    obs = {key: np.zeros(shape, dtype=np.int8 if key in strategy.BINARY_KEYS else np.float32)
           for key, shape in strategy.SHAPES.items()}
    p = case.profile
    obs["profile"][:] = [p.torso_length, p.shoulder_width, p.hip_width, p.upper_arm_length,
        p.forearm_length, p.thigh_length, p.shin_length, p.mass_scale, p.rom_scale,
        p.strength_scale, p.power_scale, p.grip_capacity / 1000.,
        p.grip_fatigue_rate / .1, p.grip_recovery_rate / .1]
    obs["action_mask"][:] = 1
    obs["observation_valid"][:] = 1
    obs["progress"][3] = 1
    for index, hold in enumerate(("left_hand", "right_hand", "left_foot", "right_foot")):
        obs["contacts"][index, strategy.HOLD_IDS.index(hold)] = 1
    obs["holds"][:, 7] = 1.
    for hold, quality in (("left_hand", case.task.left_quality), ("left_reach_target", case.task.left_quality),
                          ("right_hand", case.task.right_quality), ("reach_target", case.task.right_quality)):
        obs["holds"][strategy.HOLD_IDS.index(hold), 7] = quality
        obs["holds"][strategy.HOLD_IDS.index(hold), 9] = 1
    obs["hands"][:] = [[.7, .15, .56, .15 / .56, 1., 1.], [.9, .08, .27, .08 / .27, 1., 1.]]
    return obs


def observation_space():
    return spaces.Dict({key: spaces.MultiBinary(shape) if key in strategy.BINARY_KEYS else
        spaces.Box(0. if key in ("hands", "profile", "motor_limits") else -np.inf,
                   np.inf, shape, dtype=np.float32) for key, shape in strategy.SHAPES.items()})


def quality(timestep, steps):
    metric = {"samples": steps, "sum": [2., -1.], "min": -3., "max": 4.}
    bucket = {"native_intervals": steps, "fatigue_updates": steps, "duration_s": steps * timestep,
        "metrics": {key: dict(metric) for key in ("work_positive_J", "work_negative_J", "work_absolute_J")},
        "hands": {epoch: {limb: {"margin_N": dict(metric, min=-5. if epoch == "applied" else 6.)}
                           for limb in ("LEFT_HAND", "RIGHT_HAND")} for epoch in ("applied", "endpoint")},
        "owner_readiness": {"ready_fraction": .5}, "completion_readiness": None}
    return bucket


class FakeEnv(gym.Env):
    created = []
    outcomes = []
    bad_source = False

    def __init__(self, case, *, meter, timestep):
        self.case, self.timestep = case, timestep
        self.observation_space, self.action_space = observation_space(), spaces.Discrete(37)
        self.env = SimpleNamespace(unwrapped=SimpleNamespace(last_transfer=None, last_selection=None,
            manager=SimpleNamespace(fatigue_enabled=True),
            _readiness={"ready": False, "duration": 0., "reason": "source not ready", "time": 2.}))
        self.steps, self.closed, self.quality_reads = [], False, 0
        self.wait_action = 36
        self.created.append(self)
        assert meter is True

    @property
    def quality(self):
        self.quality_reads += 1
        return {"enabled": True, "available": True, "timestep_s": self.timestep,
                "source": quality(self.timestep, round(2. / self.timestep)),
                "actions": quality(self.timestep, len(self.steps))}

    def reset(self, *, seed):
        self.seed = seed
        self.raw = observation(self.case)
        initial = {"contacts_valid": not self.bad_source, "contact_measurement_valid": True,
                   "pelvis_world_m": [0., 0., 1.]}
        return self.raw, {"pilot": {"source_native_steps": round(2. / self.timestep), "initial": initial},
                          "quality": self.quality}

    def action_masks(self):
        return self.raw["action_mask"].astype(bool)

    def action_index(self, limb, target):
        return tuple(Limb).index(limb) * 9 + strategy.HOLD_IDS.index(target)

    def step(self, action):
        self.steps.append(action)
        outcome = self.outcomes[len(self.steps) - 1] if len(self.steps) <= len(self.outcomes) else {}
        terminated, truncated = outcome.get("terminated", False), outcome.get("truncated", False)
        status = outcome.get("status", "SUCCESS")
        transfer = status == "SUCCESS" and action != self.wait_action
        label = "WAIT" if action == 36 else f"{tuple(Limb)[action // 9].value}:{strategy.HOLD_IDS[action % 9]}"
        row = {"action_index": action, "action_label": label, "terminated": terminated, "truncated": truncated,
               "status": status, "reward": .25, "native_intervals": 1, "action_duration_s": self.timestep,
               "large_fall": False, "physical_failure": outcome.get("physical_failure", False),
               "invalid_action": status == "INVALID_ACTION", "contact_invalid": False,
               "preexecution_rejection": status != "SUCCESS", "after": {"contacts_valid": True,
                   "fatigue": {"LEFT_HAND": {"stamina": .7}, "RIGHT_HAND": {"stamina": .9}}}}
        self.env.unwrapped.last_transfer = {"primitive": "native_hand", "terminal_observation": {"phase": "CAPTURE"}}
        self.env.unwrapped.last_selection = SimpleNamespace(feasible=True, selected_index=2,
            selected_name="conservative", classification="ADMITTED", reason="already produced")
        info = {"pilot": row, "status": status, "transfer_success": transfer,
                "goal_reached": outcome.get("goal_reached", False),
                "termination_reason": "GOAL" if outcome.get("goal_reached") else None}
        if terminated or truncated:
            info["pilot_episode"] = {"evidence_valid": True, "action_count": len(self.steps),
                "large_fall": False, "termination_reason": info["termination_reason"],
                "goal_reached": info["goal_reached"]}
        self.raw = observation(self.case)
        if terminated or truncated:
            self.raw["action_mask"][:] = 0
        return self.raw, .25, terminated, truncated, info

    def close(self):
        self.closed = True


class TransformTests(unittest.TestCase):
    def test_profile_partial_and_bundle_exact_changes_are_copies_and_in_space(self):
        obs = observation()
        original = strategy.observation_sha(obs)
        partial = strategy.profile_only_nominal(obs)
        bundle = strategy.capability_bundle_nominal(obs)
        for changed in (partial, bundle):
            self.assertTrue(observation_space().contains(changed))
            np.testing.assert_array_equal(changed["profile"][11:14], np.float32([.425, .5, .5]))
            np.testing.assert_array_equal(changed["profile"][:11], obs["profile"][:11])
            for key in strategy.SHAPES:
                self.assertFalse(np.shares_memory(changed[key], obs[key]))
                if key not in ("profile", "hands"):
                    self.assertEqual(changed[key].tobytes(), obs[key].tobytes())
        np.testing.assert_array_equal(partial["hands"], obs["hands"])
        np.testing.assert_allclose(bundle["hands"][:, :4],
            [[1., 42.2 / 425., .8, 42.2 / (425. * .8)], [1., 42.2 / 425., .3, 42.2 / (425. * .3)]])
        self.assertEqual(strategy.observation_sha(obs), original)

    def test_bundle_dynamic_contacts_inactive_and_invalid_flags_are_not_repaired(self):
        obs = observation()
        obs["contacts"][0] = 0
        obs["contacts"][0, strategy.HOLD_IDS.index("reach_target")] = 1
        obs["hands"][0, 5] = 0
        obs["hands"][1, 4:6] = 0
        obs["contacts"][1] = 0
        obs["contacts"][1, -1] = 1
        changed = strategy.capability_bundle_nominal(obs)
        np.testing.assert_allclose(changed["hands"][0], [1., 42.2 / 425., .3, 42.2 / (425. * .3), 1., 0.])
        np.testing.assert_array_equal(changed["hands"][1], [1., 0., 0., 0., 0., 0.])
        np.testing.assert_array_equal(changed["contacts"], obs["contacts"])

    def test_unknown_profile_shapes_fields_nonfinite_and_active_ambiguous_contacts_fail(self):
        for transform in (strategy.profile_only_nominal, strategy.capability_bundle_nominal):
            for obs in (observation() | {"hidden_success": np.ones(1)},
                        observation() | {"profile": np.ones(15, dtype=np.float32)},
                        observation() | {"profile": np.full(14, np.nan, dtype=np.float32)}):
                with self.assertRaises(ValueError):
                    transform(obs)
        obs = observation()
        obs["contacts"][0, -1] = 1
        with self.assertRaises(ValueError):
            strategy.capability_bundle_nominal(obs)

    def test_quality_route_is_source_only_profile_independent_and_checks_canonical_columns(self):
        obs = observation()
        self.assertEqual(strategy.quality_only_route(obs), "B")
        obs["profile"][:] = 9.
        self.assertEqual(strategy.quality_only_route(obs), "B")
        obs["holds"][:, 7] = 1.
        self.assertEqual(strategy.quality_only_route(obs), "A")
        obs["holds"][strategy.HOLD_IDS.index("left_hand"), 7] = .3
        with self.assertRaisesRegex(ValueError, "disagree"):
            strategy.quality_only_route(obs)

    def test_physical_readout_retains_unsampled_missingness_and_rejects_nonfinite_work(self):
        summary = {phase: quality(.002, 0) for phase in ("source", "actions")}
        summary["actions"]["metrics"]["work_absolute_J"]["sum"] = None
        self.assertIsNone(strategy.physical_quality(summary)["actions"]["work"]["work_absolute_J"])
        summary["actions"]["metrics"]["work_absolute_J"]["sum"] = [float("nan")]
        with self.assertRaises(ValueError):
            strategy.physical_quality(summary)

    def test_all_routes_exact_wait_rejected_prefix_and_successful_order(self):
        self.assertEqual(list(strategy.ROUTES), ["A", "B", "C", "D"])
        self.assertEqual(json.loads(json.dumps(strategy.ROUTES)), strategy.ROUTES)
        for name, route in strategy.ROUTES.items():
            labels = [f"{limb}:{target}" for limb, target in route]
            result = strategy.classify_route(labels)
            self.assertEqual(result["exact_route"], name)
            self.assertIsNone(result["successful_transfer_order"])
            rows = [{"action_label": label, "transfer_success": True} for label in labels]
            rows.insert(1, {"action_label": "WAIT", "transfer_success": False})
            rows.insert(0, {"action_label": labels[0], "transfer_success": False, "preexecution_rejection": True})
            result = strategy.classify_route(rows)
            self.assertIsNone(result["exact_route"])
            self.assertEqual(result["successful_transfer_route"], name)
            self.assertEqual(result["prefix_routes"], [name])
            self.assertEqual(result["rejected_actions"], labels[:1])
            self.assertEqual(result["wait_count"], 1)
            self.assertIn(name, strategy.classify_route(rows[:1])["prefix_routes"])


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        FakeEnv.created, FakeEnv.outcomes, FakeEnv.bad_source = [], [], False
        self.patch = patch.object(strategy, "DeclaredEvaluationEnv", FakeEnv)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.native = patch.object(mujoco, "mj_step", side_effect=AssertionError("No native physics"))
        self.native.start()
        self.addCleanup(self.native.stop)

    def test_fresh_source_before_actor_raw_actor_separation_metadata_and_one_final_quality(self):
        seen = []
        def choose(obs, mask, env, index):
            seen.append(index)
            self.assertEqual(set(obs), set(strategy.SHAPES))
            np.testing.assert_array_equal(mask, env.raw["action_mask"])
            np.testing.assert_array_equal(env.raw["profile"][11:14], np.float32([.613, .37, .81]))
            self.assertEqual(obs["profile"][11], np.float32(.425))
            limb, target = strategy.ROUTES["B"][index]
            return env.action_index(Limb(limb), target)
        record = strategy.execute_episode(declaration(), choose, timestep=.001,
            transform=strategy.capability_bundle_nominal, max_requests=3, label="reference-B")
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(record["source"]["source_native_steps"], 2000)
        self.assertEqual(strategy.SCHEMA_VERSION, 2)
        self.assertEqual(record["schema_version"], 2)
        self.assertEqual(record["producer"], "adaptive_strategy_v2")
        self.assertEqual(record["route"]["exact_route"], "B")
        self.assertEqual(record["stop_reason"], "max_requests")
        self.assertFalse(record["episode"]["native_terminal"])
        self.assertIsNone(record["episode"]["termination_reason"])
        self.assertEqual(FakeEnv.created[0].quality_reads, 2)  # reset and final only
        self.assertTrue(FakeEnv.created[0].closed)
        for trace in record["traces"]:
            self.assertNotEqual(trace["observation"], trace["actor_observation"])
            self.assertEqual(trace["observation_sha256"], strategy.value_sha(trace["observation"]))
            self.assertEqual(trace["post_execution"]["terminal_phase"], "CAPTURE")
            self.assertEqual(trace["post_execution"]["selected_candidate"]["selected_name"], "conservative")
            self.assertNotIn("quality", trace)
        self.assertEqual(record["physical_quality"]["actions"]["work"]["work_absolute_J"], 1.)
        margins = record["physical_quality"]["actions"]["hand_margins_N"]
        self.assertEqual(margins["applied"]["LEFT_HAND"]["min"], -5.)
        self.assertEqual(margins["endpoint"]["LEFT_HAND"]["min"], 6.)
        json.dumps(record, allow_nan=False)

    def test_native_done_rejection_and_recipe_exhaustion_never_step_again_or_fabricate_done(self):
        for outcome, stop in (({"terminated": True, "goal_reached": True}, "native_terminal"),
                              ({"truncated": True}, "native_terminal"),
                              ({"status": "BOUNDED_CANDIDATE_SET_EXHAUSTED"}, "first_non_success"),
                              ({"status": "CONTROL_FAILURE", "physical_failure": True,
                                "terminated": True}, "native_terminal")):
            FakeEnv.outcomes = [outcome]
            record = strategy.execute_episode(declaration(), lambda *args: 4, stop_on_rejection=True)
            self.assertEqual(len(record["traces"]), 1)
            self.assertEqual(record["stop_reason"], stop)
            self.assertFalse(record["episode"]["large_fall"])
        FakeEnv.outcomes = []
        for count in (0, 2):
            actions = iter([4] * count)
            record = strategy.execute_episode(declaration(), lambda *args: next(actions))
            self.assertEqual(record["stop_reason"], "recipe_exhausted")
            self.assertEqual(len(record["traces"]), count)
            self.assertFalse(record["episode"]["native_terminal"])
            self.assertIsNone(record["episode"]["termination_reason"])

    def test_chooser_integer_contract_raw_hash_mask_and_transform_integrity_fail_closed(self):
        for invalid in (True, np.bool_(False), 4., (4, {}), np.array([4])):
            with self.assertRaises(TypeError):
                strategy.execute_episode(declaration(), lambda *args: invalid)
            self.assertTrue(FakeEnv.created[-1].closed)
            self.assertEqual(FakeEnv.created[-1].steps, [])
        for field in ("qvel", "action_mask", "profile", "hands"):
            def transform(obs):
                if field == "hands":
                    obs[field][0, 4] = 0
                else:
                    obs[field].flat[0] += 1
                return obs
            with self.assertRaises((RuntimeError, ValueError)):
                strategy.execute_episode(declaration(), Mock(return_value=4), transform=transform)
        for mutate in (lambda obs, mask, env: obs["qpos"].fill(3),
                       lambda obs, mask, env: mask.fill(False),
                       lambda obs, mask, env: env.raw["qvel"].fill(3)):
            def choose(obs, mask, env, index):
                mutate(obs, mask, env)
                return 4
            with self.assertRaisesRegex(RuntimeError, "mutated"):
                strategy.execute_episode(declaration(), choose)
            self.assertEqual(FakeEnv.created[-1].steps, [])

    def test_invalid_source_and_declarations_rejected_before_actor_or_construction(self):
        actor = Mock(return_value=4)
        FakeEnv.bad_source = True
        with self.assertRaisesRegex(RuntimeError, "source"):
            strategy.execute_episode(declaration(), actor)
        actor.assert_not_called()
        count = len(FakeEnv.created)
        for case in (declaration() | {"scope": "A"}, declaration() | {"oracle": True},
                     declaration() | {"profile": {"name": "bad", "torso_length": 9.}}):
            with self.assertRaises((ValueError, TypeError)):
                strategy.execute_episode(case, actor)
        for kwargs in ({"timestep": .003}, {"max_requests": 13}, {"seed": True}):
            with self.assertRaises(ValueError):
                strategy.execute_episode(declaration(), actor, **kwargs)
        self.assertEqual(len(FakeEnv.created), count)

    def test_default_two_ms_matches_explicit_two_ms_and_both_get_fresh_environment(self):
        default = strategy.execute_episode(declaration(), lambda *args: np.int64(36), max_requests=1)
        explicit = strategy.execute_episode(declaration(), lambda *args: 36, max_requests=1, timestep=.002)
        self.assertEqual(default, explicit)
        self.assertEqual(default["source"]["source_native_steps"], 1000)
        self.assertEqual(len(FakeEnv.created), 2)
        self.assertIsNot(FakeEnv.created[0], FakeEnv.created[1])

    def test_owner_truth_overrides_info_without_new_fatigue_or_contact_queries(self):
        step = FakeEnv.step
        def misleading_info(env, action):
            result = step(env, action)
            result[4].update(fatigue_enabled=False, fatigue={"invented": True}, readiness={"ready": True})
            return result
        def choose(obs, mask, env, index):
            base = env.env.unwrapped
            base.manager.fatigue_snapshot = Mock(side_effect=AssertionError("No new fatigue snapshot"))
            base.manager.contact_snapshot = Mock(side_effect=AssertionError("No new contact snapshot"))
            return 4
        with patch.object(FakeEnv, "step", misleading_info), \
                patch.object(mujoco, "mj_forward", side_effect=AssertionError("No forward solve")):
            record = strategy.execute_episode(declaration(), choose, max_requests=1)
        row = record["traces"][0]
        self.assertIs(row["info"]["fatigue_enabled"], True)
        self.assertEqual(row["info"]["fatigue"], row["after"]["fatigue"])
        self.assertEqual(row["info"]["readiness"], FakeEnv.created[-1].env.unwrapped._readiness)
        self.assertIs(row["info"]["readiness"]["ready"], False)

    def test_disabled_owner_fatigue_and_nonfinite_owner_evidence_fail_closed(self):
        step = FakeEnv.step
        for invalid in ("disabled", "fatigue", "readiness"):
            def invalid_owner(env, action):
                result = step(env, action)
                result[4]["fatigue_enabled"] = True
                if invalid == "disabled":
                    env.env.unwrapped.manager.fatigue_enabled = False
                elif invalid == "fatigue":
                    result[4]["pilot"]["after"]["fatigue"]["LEFT_HAND"]["stamina"] = float("nan")
                else:
                    env.env.unwrapped._readiness["duration"] = float("nan")
                return result
            with self.subTest(invalid=invalid), patch.object(FakeEnv, "step", invalid_owner):
                with self.assertRaises((RuntimeError, ValueError)):
                    strategy.execute_episode(declaration(), lambda *args: 4)
                self.assertTrue(FakeEnv.created[-1].closed)
                self.assertEqual(FakeEnv.created[-1].steps, [4])

    def test_exclusive_json_output_and_no_old_worktree_or_baseline_root_patch(self):
        root = Path(strategy.__file__).resolve().parents[1]
        old_root = pilot.ROOT
        with TemporaryDirectory(dir=root / "outputs") as directory:
            path = Path(directory) / "episode.json"
            result = strategy.execute_episode(declaration(), lambda *args: 36, output=path, max_requests=1)
            self.assertEqual(json.loads(path.read_text()), result)
            original = path.read_bytes()
            count = len(FakeEnv.created)
            with self.assertRaises(FileExistsError):
                strategy.execute_episode(declaration(), lambda *args: 36, output=path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(len(FakeEnv.created), count)
        with self.assertRaises(ValueError):
            strategy.execute_episode(declaration(), lambda *args: 36,
                output="/home/yuchan/Desktop/project/boulder_prototype-stage6/outputs/forbidden.json")
        self.assertIs(pilot.ROOT, old_root)


class AuditedNative(synthetic.SyntheticEnv):
    """Actual PilotEnv/QualityMeter transport with no MuJoCo model or replay."""
    def __init__(self, case, timestep):
        super().__init__(case)
        self.timestep = timestep
        self.model.opt = namedtuple("Options", "timestep")(timestep)  # immutable after construction
        self.model.actuator_trnid = np.array([[1, -1]])
        self.model.jnt_type, self.model.jnt_dofadr = np.array([0, 3]), np.array([0, 6])
        self.model.actuator_gear, self.model.actuator_ctrlrange = np.array([[100.]]), np.array([[-1., 1.]])
        self.model.joint = lambda j: SimpleNamespace(name="hip")
        self.limbs, self.hold_ids, self.wait_action = tuple(Limb), strategy.HOLD_IDS, 36
        self.action_space, self.observation_space = spaces.Discrete(37), observation_space()
        self.last_selection = None

    def reset(self, *, seed=None, options=None):
        self.reset_seed = seed
        self.data = SimpleNamespace(time=0., qpos=np.array([0., 0., 1.]), qvel=np.zeros(7), ctrl=np.zeros(1),
            qacc_warmstart=np.zeros(7), qacc=np.zeros(7), efc_force=np.zeros(1), qfrc_actuator=np.zeros(7),
            qfrc_applied=np.zeros(7), xfrc_applied=np.zeros((1, 6)), warning=[SimpleNamespace(number=0)],
            eq_active=np.ones(1))
        self.manager = synthetic.SyntheticManager(self)
        self.reference = SimpleNamespace(contact_intent={limb: "target" for limb in Limb})
        self._done = False
        for _ in range(round(2. / self.timestep)):
            self.interval()
        self._readiness = {"ready": False, "duration": 0., "reason": "source not ready", "time": self.data.time}
        return self.observation(), self.info("RESET", 0.)

    def info(self, status, duration):
        return super().info(status, duration) | {"fatigue_enabled": self.manager.fatigue_enabled,
            "readiness": self._readiness, "native_time_s": float(self.data.time),
            "actions_taken": 0 if status == "RESET" else 1}

    def interval(self):
        evaluation.runtime.compute_pose_control(self.model, self.data)
        super().interval()
        evaluation.GraspManager.contact_snapshot(self.manager)

    def observation(self):
        obs = observation(self.case)
        obs["action_mask"] = self.action_masks().astype(np.int8)
        return obs

    def action_masks(self):
        return np.full(37, not self._done, dtype=bool)

    def action_index(self, limb, target):
        return self.limbs.index(limb) * len(self.hold_ids) + self.hold_ids.index(target)

    def step(self, action):
        if self.mode == "reject":
            reward = -1.
            info = self.info("BOUNDED_CANDIDATE_SET_EXHAUSTED", 0.) | {"physical_failure": False,
                "goal_reached": False, "transfer_success": False, "termination_reason": None,
                "reward_terms": {"rejection": reward}}
            return self.observation(), reward, False, False, info
        # Exercise every existing control alias, without integrating more steps.
        for module in (evaluation.static_control, evaluation.single_hand, evaluation.foot_transfer, evaluation.rl_env):
            module.compute_pose_control(self.model, self.data)
        self.last_transfer = None
        self.interval()
        self._done = True
        self.data.qpos[2] -= .02
        reward = -3.
        info = self.info("CONTROL_FAILURE", self.timestep) | {"physical_failure": True, "goal_reached": False,
            "transfer_success": False, "termination_reason": "PHYSICAL_FAILURE", "reward_terms": {"abort": reward}}
        return self.observation(), reward, True, False, info


class AuditedSession(ExitStack):
    def __init__(self, case):
        super().__init__()
        self.created = []
        def factory(profile, **kwargs):
            base = AuditedNative(replace(case, profile=profile, task=kwargs["task"]), kwargs["timestep"])
            self.created.append(base)
            return base
        self.enter_context(patch.object(evaluation, "BoulderEnv", factory))
        self.enter_context(patch.object(mujoco, "mj_step", synthetic.synthetic_step))
        self.enter_context(patch.object(evaluation.GraspManager, "completed_native_step", synthetic.synthetic_complete))
        self.enter_context(patch.object(evaluation.GraspManager, "contact_snapshot", lambda gm: gm.contact_snapshot()))
        command = evaluation.runtime.TorqueCommand(("hip",), (1.,), (1.,), (0.,), (0.,), (100.,), (0.,), (False,))
        for module in (evaluation.runtime, evaluation.static_control, evaluation.single_hand, evaluation.foot_transfer, evaluation.rl_env):
            self.enter_context(patch.object(module, "compute_pose_control", return_value=command))
        for name, replacement in (("_integration_state", synthetic.integration),
                                  ("_model_sha", lambda model: model.token), ("fresh_data", synthetic.fresh_endpoint)):
            self.enter_context(patch.object(pilot, name, replacement))
        self.enter_context(patch.object(mujoco, "mj_forward", side_effect=AssertionError("No extra solves")))


class AuditedEpisodeTests(unittest.TestCase):
    def test_real_compact_omits_three_fields_but_atomic_reject_retains_owner_readiness(self):
        case = evaluation.EvaluationCase.from_dict(declaration() | {"scope": "held_out"})
        compact = evaluation.DeclaredEvaluationEnv._compact
        step = evaluation.DeclaredEvaluationEnv.step
        for ready in (True, False):
            captured, returned_queries = [], []
            def capture_compact(env, info):
                for key in ("fatigue_enabled", "fatigue", "readiness"):
                    self.assertIn(key, info)
                result = compact(env, info)
                self.assertTrue({"fatigue_enabled", "fatigue", "readiness"}.isdisjoint(result))
                captured.append(dict(result))
                return result
            def choose(obs, mask, env, index):
                base = env.env.unwrapped
                base.mode = "reject"
                base._readiness.update(ready=ready, duration=.75 if ready else 0., reason="maintained source evidence")
                return 4
            with self.subTest(ready=ready), AuditedSession(case) as session, \
                    patch.object(evaluation.DeclaredEvaluationEnv, "_compact", capture_compact), \
                    patch.object(evaluation.GraspManager, "contact_snapshot",
                                 wraps=evaluation.GraspManager.contact_snapshot) as snapshot:
                def capture_step(env, action):
                    result = step(env, action)
                    returned_queries.append(snapshot.call_count)
                    return result
                with patch.object(evaluation.DeclaredEvaluationEnv, "step", capture_step):
                    record = strategy.execute_episode(declaration(), choose, stop_on_rejection=True, max_requests=3)
                self.assertEqual(snapshot.call_count, returned_queries[-1])
                base = session.created[-1]
                row = record["traces"][0]
                self.assertEqual(len(captured), 2)
                self.assertTrue(row["preexecution_rejection"])
                self.assertEqual(row["native_intervals"], 0)
                self.assertEqual(base.model.calls, 1000)
                self.assertEqual(row["before"], row["after"])
                self.assertIs(row["info"]["fatigue_enabled"], True)
                self.assertEqual(row["info"]["fatigue"], row["after"]["fatigue"])
                self.assertEqual(row["info"]["readiness"], pilot.evidence_value(base._readiness))
                self.assertIs(row["info"]["readiness"]["ready"], ready)
                self.assertEqual(row["info"]["native_time_s"], base.data.time)
                self.assertEqual(row["info"]["actions_taken"], 1)
                self.assertEqual(row["compiled_model_sha256"], record["source"]["compiled_model_sha256"])
                base._readiness["reason"] = "changed after publication"
                self.assertEqual(row["info"]["readiness"]["reason"], "maintained source evidence")

    def test_two_and_one_ms_original_audits_all_aliases_source_counts_and_abort_not_fall(self):
        case = evaluation.EvaluationCase.from_dict(declaration() | {"scope": "held_out"})
        for timestep, expected in ((.002, 1000), (.001, 2000)):
            with self.subTest(timestep=timestep), AuditedSession(case) as session:
                record = strategy.execute_episode(declaration(), lambda *args: 4, timestep=timestep)
                source, actions = record["quality"]["source"], record["quality"]["actions"]
                self.assertEqual(source["native_intervals"], expected)
                self.assertEqual(source["fatigue_updates"], expected)
                self.assertEqual(source["counts"]["control_queries"], expected)
                self.assertEqual(actions["native_intervals"], 1)
                self.assertEqual(actions["counts"]["control_queries"], 5)
                self.assertEqual(session.created[-1].model.calls, expected + 1)
                self.assertEqual(record["episode"]["source_native_intervals"], expected)
                self.assertEqual(record["episode"]["fatigue_updates"], expected + 1)
                self.assertTrue(record["episode"]["physical_failure"])
                self.assertFalse(record["episode"]["large_fall"])
                row = record["traces"][0]
                self.assertIs(row["info"]["fatigue_enabled"], True)
                self.assertEqual(row["info"]["fatigue"], row["after"]["fatigue"])
                self.assertEqual(row["info"]["readiness"], session.created[-1]._readiness)
                self.assertTrue(record["traces"][0]["state_fatigue_reference_checks_passed"])
                self.assertEqual(record["quality"]["epochs"]["applied_hand_capacity"],
                                 "post_completed_native_step_fatigue_state")
                self.assertTrue(all(base.closed for base in session.created))


if __name__ == "__main__":
    unittest.main()
