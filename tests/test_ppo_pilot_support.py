"""Fast synthetic transport/guard tests. No native fixture is constructed."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from scripts import ppo_pilot_support as support
from boulder_v1.fatigue import HandFatigueState, advance_stamina
from boulder_v1.grasp import ContactSnapshot, HandGraspState
from boulder_v1.schema import Limb
from boulder_v1.support import FootSupportState


def integration(model, data):
    return np.concatenate((data.qpos, data.qvel, data.ctrl, data.eq_active, [data.time]))


def synthetic_step(model, data):
    data.time += model.opt.timestep
    model.calls += 1


def synthetic_complete(manager, before, *, applied_data=None):
    states = {}
    for limb, previous in manager.states.items():
        stamina = advance_stamina(previous.stamina, attached=True, load=10., base_capacity=100.,
            fatigue_rate=manager.profile.grip_fatigue_rate, recovery_rate=manager.profile.grip_recovery_rate,
            dt=manager.model.opt.timestep)
        states[limb] = HandFatigueState(stamina, True, "target", 100., .1, 100. * stamina, 10.,
            previous.step_count + 1, applied_data.time, "applied_preintegration_solve", before,
            manager.model.opt.timestep)
    manager.states = states


class SyntheticManager:
    def __init__(self, env):
        self.env, self.model, self.data, self.profile, self.scene = env, env.model, env.data, env.profile, env.scene
        self.fatigue_enabled = True
        self.states = {l: HandFatigueState() for l in Limb if l.is_hand}
        self.releases, self.capture_events = [], []

    def fatigue_snapshot(self):
        return MappingProxyType(self.states.copy())

    def _reaction(self, limb, data):
        return (10., 0., 0.)

    def is_attached(self, limb):
        return True

    def completed_native_step(self, before, *, applied_data):
        support.GraspManager.completed_native_step(self, before, applied_data=applied_data)

    def contact_snapshot(self):
        valid = self.env.contacts_valid
        hands = {l: HandGraspState(True, "target", (10., 0., 0.), 10., 100., 90., valid, True,
                                  measurement_valid=self.env.measurement_valid) for l in Limb if l.is_hand}
        feet = {l: FootSupportState(supporting=valid, measurement_valid=self.env.measurement_valid)
                for l in Limb if l.is_foot}
        return ContactSnapshot(self.data.time, "physical", hands, feet, {l: "target" for l in Limb}, tuple(Limb))


class SyntheticEnv(gym.Env):
    def __init__(self, case):
        self.case, self.profile = case, case.profile
        self.scene = object()
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=1.), calls=0, token="frozen",
                                     body=lambda name: SimpleNamespace(id=0))
        self.timestep, self.execution_mode = 1., "training"
        self.limbs, self.hold_ids, self.wait_action = tuple(Limb), ("target",), 4
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Dict({
            "qpos": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32),
            "progress": spaces.Box(-np.inf, np.inf, (4,), dtype=np.float32),
            "action_mask": spaces.MultiBinary(5), "observation_valid": spaces.MultiBinary(1)})
        self.manager = self.reference = self.last_transfer = None
        self.mode, self.closed, self.contacts_valid, self.measurement_valid = "goal", False, True, True
        self._done = True

    def reset(self, *, seed=None, options=None):
        self.reset_seed = seed
        self.data = SimpleNamespace(time=0., qpos=np.array([0., 0., 1.]), qvel=np.zeros(3), ctrl=np.zeros(1),
            qacc_warmstart=np.zeros(3), qacc=np.zeros(3), efc_force=np.zeros(1), qfrc_actuator=np.zeros(6),
            qfrc_applied=np.zeros(6), xfrc_applied=np.zeros((1, 6)), warning=[SimpleNamespace(number=0)],
            eq_active=np.ones(1))
        self.manager, self.reference = SyntheticManager(self), object()
        self._done = False
        for _ in range(2):
            self.interval()
        self.data.qpos[2] += .02  # Settling is real, but excluded from episode deltas.
        return self.observation(), self.info("RESET", 0.)

    def interval(self):
        before = self.data.time
        support.mujoco.mj_step(self.model, self.data)
        if self.mode != "missing_callback":
            self.manager.completed_native_step(before, applied_data=self.data)

    def action_masks(self):
        return np.zeros(5, dtype=bool) if self._done else np.array([1, 1, 0, 0, 1], dtype=bool)

    def observation(self):
        self.last_observation = {"qpos": self.data.qpos.astype(np.float32),
            "progress": np.array([0., 0., self.data.time, 1.], dtype=np.float32),
            "action_mask": self.action_masks().astype(np.int8), "observation_valid": np.ones(1, dtype=np.int8)}
        return self.last_observation

    def info(self, status, duration):
        return {"scope_case": self.case.name, "status": status, "reason": "synthetic",
                "observation_schema_version": 2, "action_duration_s": duration, "observation_valid": True,
                "native_state": object(), "fatigue": MappingProxyType(self.manager.states),
                "pelvis_highwater_gain_m": .1}

    def step(self, action):
        initial = integration(self.model, self.data).copy()
        self.last_transfer = None
        physical, duration, status = False, 0., "BOUNDED_CANDIDATE_SET_EXHAUSTED"
        if self.mode in ("goal", "physical", "fall", "control", "guard", "missing_callback", "model_mutation", "warning", "force"):
            self.interval()
            duration = 1.
            physical = self.mode in ("physical", "fall", "control", "guard")
            self.data.qpos[2] += -.2 if self.mode == "fall" else .1
            self.contacts_valid = self.mode not in ("physical", "fall")
            status = "CONTROL_FAILURE" if self.mode == "control" else "GRASP_OVERLOAD" if self.mode == "guard" else \
                "CONTACT_LOSS" if physical else "SUCCESS"
            self._done = True
            if not physical:
                self.reference = object()
                self.last_transfer = {"steps": 1, "initial_integration_state": initial,
                    "final_integration_state": integration(self.model, self.data).copy(), "final_reference": self.reference,
                    "diagnostics": {"tracking_error_collected": False}, "max_tracking_error_m": None}
            elif self.mode in ("control", "guard"):
                snapshot = self.manager.contact_snapshot()
                self.last_transfer = {"steps": 1, "initial_integration_state": initial,
                    "final_integration_state": integration(self.model, self.data).copy(), "final_reference": None,
                    "support_admission": {"admitted": True, "native_hands": snapshot.hands, "native_feet": snapshot.feet},
                    "guard_failure": None}
                if self.mode == "guard":
                    self.last_transfer["guard_failure"] = {"force_epoch": "applied_preintegration_solve",
                        "decisions": {"RIGHT_HAND": {"maintain": False, "required_load": 10.,
                            "effective_capacity": 0., "utilization": float("inf"), "reason": "exhausted"}}}
                    self.manager.releases.append({"limb": "RIGHT_HAND", "required_load_N": 10., "capacity_N": 0.,
                        "force_epoch": "applied_preintegration_solve", "force_state_time_s": self.data.time - 1.})
        elif self.mode == "zero_abort":
            physical, self._done, status = True, True, "GRASP_OVERLOAD"
            self.data.eq_active[0] = 0
        elif self.mode == "reject_mutation":
            self.data.qpos[0] += 1.
        elif self.mode == "invalid":
            status = "INVALID_ACTION"
        elif self.mode == "budget":
            self._done = True
        if self.mode == "model_mutation":
            self.model.token = "changed"
        if self.mode == "warning":
            self.data.warning[0].number = 1
        if self.mode == "force":
            self.data.xfrc_applied[0, 0] = 1.
        goal = self._done and not physical and self.mode != "budget"
        reward = -3. if physical else .25 if goal else -.5 if status == "INVALID_ACTION" else -1.
        info = self.info(status, duration) | {"physical_failure": physical, "goal_reached": goal,
            "transfer_success": goal, "termination_reason": "PHYSICAL_FAILURE" if physical else
            "ACTION_BUDGET" if self.mode == "budget" else "GOAL" if goal else None, "reward_terms": {"test": reward}}
        if self.mode == "control":
            info["reason"] = "Support reference exceeds remaining-hand capacity"
        return self.observation(), reward, self._done, False, info

    def close(self):
        self.closed = True


def fresh_endpoint(model, data):
    return SimpleNamespace(body=lambda name: SimpleNamespace(xpos=data.qpos + [0., 0., .2]),
                           subtree_com=np.array([data.qpos + [0., 0., .05]]))


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.created = []
        def factory(profile, task, **kwargs):
            case = next(c for c in support.CASES if c.profile.name == profile and c.task_name == task)
            env = SyntheticEnv(case)
            self.created.append(env)
            return env
        for target, replacement in (("make_scoped_env", factory), ("_integration_state", integration),
                                    ("_model_sha", lambda model: model.token), ("fresh_data", fresh_endpoint)):
            self.stack.enter_context(patch.object(support, target, replacement))
        self.stack.enter_context(patch.object(support.mujoco, "mj_step", synthetic_step))
        self.stack.enter_context(patch.object(support.GraspManager, "completed_native_step", synthetic_complete))

    def test_constructor_only_declares_original_spaces_and_coprime_schedule_covers_nine(self):
        env = support.PilotEnv(rank=2, seed=41)
        self.assertEqual(env.env.model.calls, 0)
        self.assertIs(env.observation_space, env.env.observation_space)
        seen = []
        for episode in range(9):
            _, info = env.reset()
            seen.append(support.CASES.index(env.case))
            self.assertEqual(info["pilot"]["seed"], 41 + 2 + 1009 * episode)
            self.assertEqual(env.env.reset_seed, info["pilot"]["seed"])
            env.step(0)
        self.assertEqual(seen, [(2 + 4 * i) % 9 for i in range(9)])
        self.assertEqual(len(set(seen)), 9)
        self.assertTrue(all(e.closed for e in self.created[:-1]))

    def test_fixed_evaluation_case_explicit_seed_and_physical_delta_after_settling(self):
        env = support.PilotEnv(training=False, case_index=7)
        _, source = env.reset(seed=7001)
        self.assertEqual(env.env.reset_seed, 7001)
        initial = source["pilot"]["initial"]
        self.assertAlmostEqual(initial["pelvis_world_m"][2], 1.22)
        self.assertAlmostEqual(initial["climber_com_world_m"][2], 1.07)
        observation, reward, terminated, truncated, info = env.step(0)
        self.assertIs(observation, env.env.last_observation)
        self.assertEqual(reward, .25)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(info["pilot"]["pelvis_gain_m"], .1)
        self.assertAlmostEqual(info["pilot"]["com_gain_m"], .1)
        self.assertEqual(info["pilot_episode"]["native_intervals"], 1)
        self.assertEqual(info["pilot_episode"]["fatigue_updates"], 3)
        self.assertEqual(info["episode"]["r"], reward)
        self.assertEqual(info["episode"]["l"], 1)
        self.assertNotIn("native_state", info)
        self.assertNotIn("fatigue", info)
        pickle.dumps(info)  # SubprocVecEnv transport must not contain MappingProxy.
        self.assertIsNone(info["pilot"]["diagnostics"]["max_tracking_error_m"])
        self.assertFalse(env.action_masks().any())
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(0)
        env.reset(seed=7002)
        self.assertEqual(env.case, support.CASES[7])

    def test_queries_and_zero_time_rejections_are_pure_and_never_falls(self):
        env = support.PilotEnv()
        env.reset()
        base = env.env
        state, fatigue, reference = integration(base.model, base.data).copy(), base.manager.fatigue_snapshot(), base.reference
        calls = base.model.calls
        for _ in range(3):
            np.testing.assert_array_equal(env.action_masks(), base.action_masks())
        base.mode = "reject"
        _, reward, terminated, _, info = env.step(0)
        self.assertFalse(terminated)
        self.assertEqual(reward, -1.)
        self.assertTrue(info["pilot"]["preexecution_rejection"])
        self.assertFalse(info["pilot"]["large_fall"])
        self.assertEqual(info["pilot"]["outcome"], "LOCAL_REFERENCE_REJECTION_NOT_FALL")
        np.testing.assert_array_equal(integration(base.model, base.data), state)
        self.assertEqual(base.manager.fatigue_snapshot(), fatigue)
        self.assertIs(base.reference, reference)
        self.assertEqual(base.model.calls, calls)

    def test_zero_time_and_integrated_physical_aborts_are_not_corruption_or_automatically_falls(self):
        for mode in ("zero_abort", "physical", "fall"):
            with self.subTest(mode=mode):
                env = support.PilotEnv()
                env.reset()
                env.env.mode = mode
                _, _, terminated, _, info = env.step(0)
                self.assertTrue(terminated)
                self.assertTrue(info["physical_failure"])
                self.assertTrue(info["pilot_episode"]["evidence_valid"])
                self.assertEqual(info["pilot"]["large_fall"], mode == "fall")
                self.assertFalse(info["pilot"]["preexecution_rejection"])

    def test_impure_rejection_model_mutation_missing_fatigue_warning_and_force_fail_closed(self):
        for mode in ("reject_mutation", "model_mutation", "missing_callback", "warning", "force"):
            with self.subTest(mode=mode):
                env = support.PilotEnv()
                env.reset()
                env.env.mode = mode
                with self.assertRaises(RuntimeError):
                    env.step(0)

    def test_valid_contact_control_abort_is_not_native_rupture_or_fall(self):
        env = support.PilotEnv()
        env.reset()
        env.env.mode = "control"
        _, reward, terminated, _, info = env.step(0)
        row, episode = info["pilot"], info["pilot_episode"]
        self.assertEqual(reward, -3.)
        self.assertTrue(terminated and info["physical_failure"])
        self.assertTrue(row["after"]["contacts_valid"])
        self.assertEqual(row["after"]["contact_force_epoch"], "fresh_endpoint_solve")
        self.assertFalse(row["contact_invalid"] or row["large_fall"])
        self.assertIsNone(row["native_contact_failure_class"])
        self.assertEqual(row["control_failure_class"], "SUPPORT_ADMISSION_FAILURE_NOT_NATIVE_RUPTURE")
        self.assertEqual(row["outcome"], "SUPPORT_ADMISSION_ABORT_NOT_MEASURED_FALL")
        self.assertEqual(episode["native_contact_failure_classes"], {})
        self.assertEqual(episode["control_failure_classes"], {"SUPPORT_ADMISSION_FAILURE_NOT_NATIVE_RUPTURE": 1})
        self.assertEqual(episode["support_admission_failures"], 1)
        self.assertIsNone(row["support_admission_failure"]["estimated_demand_N"])
        self.assertEqual(row["support_admission"]["native_hands"]["RIGHT_HAND"]["load"], 10.)
        self.assertIsNone(row["guard_failure"])
        self.assertEqual(row["last_applied_interval_hands"]["RIGHT_HAND"]["force_epoch"], "applied_preintegration_solve")

    def test_guard_and_release_evidence_can_classify_native_failure_with_valid_endpoint(self):
        env = support.PilotEnv()
        env.reset()
        env.env.mode = "guard"
        _, _, _, _, info = env.step(0)
        row = info["pilot"]
        self.assertTrue(row["after"]["contacts_valid"])
        self.assertEqual(row["native_contact_failure_class"], "NATIVE_CONTACT_GUARD_FAILURE")
        self.assertIsNone(row["control_failure_class"])
        self.assertEqual(row["guard_failure"]["force_epoch"], "applied_preintegration_solve")
        self.assertEqual(row["grip_guard_releases"][0]["required_load_N"], 10.)
        self.assertIsNone(row["guard_failure"]["decisions"]["RIGHT_HAND"]["utilization"])
        self.assertFalse(row["guard_failure"]["decisions"]["RIGHT_HAND"]["utilization_available"])
        self.assertFalse(info["pilot_episode"]["large_fall"])

    def test_contact_invalid_measurement_differs_from_legitimate_lost_contact(self):
        env = support.PilotEnv()
        env.reset()
        env.env.measurement_valid = False
        with self.assertRaisesRegex(RuntimeError, "contact measurement"):
            env.step(0)

    def test_original_intrinsic_budget_terminal_and_zero_time_invalid_action_are_preserved(self):
        env = support.PilotEnv()
        env.reset()
        env.env.mode = "invalid"
        _, reward, terminated, truncated, info = env.step(-1)
        self.assertEqual(reward, -.5)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["pilot"]["outcome"], "STRUCTURAL_REJECTION_NOT_FALL")
        env.env.mode = "budget"
        _, reward, terminated, truncated, info = env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["termination_reason"], "ACTION_BUDGET")
        self.assertEqual(info["pilot_episode"]["native_duration_s"], 0.)
        self.assertEqual(info["pilot_episode"]["invalid_actions"], 1)
        self.assertEqual(info["episode"]["r"], -1.5)

    def test_structural_mask_corruption_and_root_forces_raise_runtime_error(self):
        for bad in (np.array([True]), np.array([1, 0, 2, 0, 1])):
            env = support.PilotEnv()
            env.reset()
            with patch.object(env.env, "action_masks", return_value=bad), self.assertRaises(RuntimeError):
                env.action_masks()
        env = support.PilotEnv()
        env.reset()
        env.env.data.qfrc_actuator[0] = 1.
        with self.assertRaisesRegex(RuntimeError, "root forces"):
            env.step(0)
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            env._compact({"reward_terms": {"bad": float("nan")}})

    def test_clock_and_fatigue_count_are_checked_on_every_real_interval(self):
        env = support.PilotEnv()
        env.reset()
        def gap(model, data):
            data.time += 2.
        with patch.object(support.mujoco, "mj_step", gap), self.assertRaisesRegex(RuntimeError, "clock"):
            env.step(0)
        env = support.PilotEnv()
        env.reset()
        def wrong_count(manager, before, *, applied_data):
            synthetic_complete(manager, before, applied_data=applied_data)
            manager.states = {l: replace(s, step_count=s.step_count + 1) for l, s in manager.states.items()}
        with patch.object(support.GraspManager, "completed_native_step", wrong_count), \
                self.assertRaisesRegex(RuntimeError, "fatigue"):
            env.step(0)

    def test_worker_logs_are_fsynced_finite_full_records(self):
        with TemporaryDirectory() as directory, patch.object(os, "fsync", wraps=os.fsync) as fsync:
            env = support.PilotEnv(output=directory)
            env.reset(seed=123)
            _, _, _, _, info = env.step(0)
            row = json.loads((Path(directory) / "actions.jsonl").read_text())
            episode = json.loads((Path(directory) / "episodes.jsonl").read_text())
            self.assertEqual(row, info["pilot"])
            self.assertEqual(episode, info["pilot_episode"])
            self.assertEqual(row["mask_count"], 3)
            self.assertEqual(row["seed"], 123)
            self.assertEqual(row["reward_terms"], {"test": .25})
            self.assertGreaterEqual(fsync.call_count, 2)


class EvidenceTests(unittest.TestCase):
    def test_atomic_replace_exclusive_and_nonfinite_leave_existing_bytes_intact(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            support.write_json(path, {"old": 1}, exclusive=True)
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                support.write_json(path, {"new": 2}, exclusive=True)
            self.assertEqual(path.read_bytes(), original)
            for value in (float("nan"), float("inf"), float("-inf"), np.array([float("nan")])):
                with self.assertRaises(ValueError):
                    support.write_json(path, {"bad": value})
                self.assertEqual(path.read_bytes(), original)
            support.write_json(path, {"new": np.float64(2.)})
            self.assertEqual(json.loads(path.read_text()), {"new": 2.})
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_only_explicit_zero_capacity_guard_ratio_can_be_unavailable(self):
        guard = support.GripDecision(False, 10., 0., float("inf"), "exhausted")
        value = support.evidence_value(guard)
        self.assertIsNone(value["utilization"])
        self.assertFalse(value["utilization_available"])
        for malformed in (replace(guard, utilization=float("nan")), replace(guard, utilization=float("-inf")),
                          replace(guard, maintain=True), replace(guard, maintain=0),
                          replace(guard, required_load=-1.), replace(guard, required_load=float("inf")),
                          replace(guard, effective_capacity=-1.), replace(guard, effective_capacity=float("nan")),
                          replace(guard, effective_capacity=1e-8)):
            with self.subTest(guard=malformed), self.assertRaises(ValueError):
                support.evidence_value(malformed)
        with self.assertRaises(ValueError):
            support.evidence_value({"utilization": float("inf")})

    def test_source_freeze_covers_nested_sources_support_and_optional_trainer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src/nested/__pycache__").mkdir(parents=True)
            (root / "scripts").mkdir()
            for name in ("src/nested/native.py", "src/nested/asset.xml", "scripts/ppo_pilot_support.py"):
                (root / name).write_text("synthetic source")
            (root / "src/nested/__pycache__/native.pyc").write_bytes(b"generated")
            with patch.object(support, "ROOT", root):
                before = support.source_hashes()
                self.assertEqual(set(before), {"src/nested/native.py", "src/nested/asset.xml", "scripts/ppo_pilot_support.py"})
                (root / "scripts/train_ppo_pilot.py").write_text("trainer")
                self.assertIn("scripts/train_ppo_pilot.py", support.source_hashes())

    def test_minimal_safety_checks_finite_exact_reward_mask_and_validity(self):
        observation = {"action_mask": np.array([1, 0]), "observation_valid": np.array([1])}
        info = {"observation_valid": True, "status": "CONTACT_LOSS", "physical_failure": True,
                "reward_terms": {"physical_failure": -3.}}
        support.check_safety(observation, -3., info)
        for bad_observation, reward, bad_info in (
            (observation, float("nan"), info), (observation, -2., info),
            (observation | {"action_mask": [1, 2]}, -3., info),
            (observation | {"qpos": [float("inf")]}, -3., info),
            (observation | {"observation_valid": [0]}, -3., info),
            (observation, -3., info | {"observation_valid": False})):
            with self.assertRaises(RuntimeError):
                support.check_safety(bad_observation, reward, bad_info)


if __name__ == "__main__":
    unittest.main()
