"""Fast SYNTHETIC checks only. No native environment/evidence/training credit.

Run: .venv/bin/python -m unittest tests.test_ppo_pilot_training -v
Real SB3 tests skip until the separately owned pinned dependencies are installed.
"""
import copy
from contextlib import ExitStack, redirect_stderr
from functools import partial
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import train_ppo_pilot as pilot


def healthy_resources(**changes):
    return {"wall_s": 1., "peak_rss_bytes": 1024, "cpu_user_s": .1,
            "cpu_system_s": .01, "failure": None, **changes}


class BudgetAndFreezeTests(unittest.TestCase):
    def test_exact_config_and_no_optimizer_or_normalization_changes(self):
        self.assertEqual(pilot.validate_config(pilot.DEFAULT_CONFIG)["target_kl"], .03)
        for key, value in (("max_decisions", 1028), ("n_envs", 1), ("gamma", .9),
                           ("n_steps", 32.), ("seed", True), ("normalize_rewards", True),
                           ("optimizer_class", "SGD"), ("target_kl", float("nan"))):
            with self.subTest(key=key):
                config = dict(pilot.DEFAULT_CONFIG, **{key: value})
                with self.assertRaises(pilot.PilotStop):
                    pilot.validate_config(config)

    def test_resume_does_not_refund_interrupted_actual_or_uncertain_child_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            ledger = pilot.DecisionLedger(path)
            # Seed a completed boundary; only the crash/recovery transition is under test.
            ledger.state.update(decisions_consumed=128, decisions_acknowledged=128, decisions_completed=128)
            ledger.flush()
            ledger.reserve()  # Some/all children may have completed before parent died.
            resumed = pilot.DecisionLedger(path, resume=True)
            self.assertEqual(resumed.consumed, 132)
            self.assertEqual(resumed.state["decisions_acknowledged"], 128)
            self.assertEqual(resumed.trainable_remaining, 768)
            self.assertEqual(len(resumed.state["interrupted_batches"]), 1)
            pilot.reconcile_completed_decisions(resumed, {"actual_completed_decisions": 130})
            self.assertEqual(resumed.state["decisions_completed"], 130)
            self.assertEqual(resumed.consumed, 132)  # Actual receipts never refund uncertain requests.
            resumed.state.update(decisions_consumed=900, decisions_acknowledged=896, decisions_completed=898)
            resumed.flush()
            self.assertEqual(resumed.consumed, 900)
            self.assertEqual(resumed.trainable_remaining, 0)
            self.assertEqual(pilot.DecisionLedger(path, resume=True).consumed, 900)

    def test_reservation_precedes_dispatch_and_cap_is_exact(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = pilot.DecisionLedger(Path(folder) / "ledger.json")
            ledger.reserve()
            self.assertEqual(pilot.read_json(ledger.path)["decisions_consumed"], 4)
            with self.assertRaises(pilot.PilotStop):
                ledger.reserve()
            ledger.acknowledge()
            ledger.state.update(decisions_consumed=1020, decisions_acknowledged=1020, decisions_completed=1020)
            ledger.flush()
            ledger.reserve()
            ledger.acknowledge()
            with self.assertRaises(pilot.PilotStop):
                ledger.reserve()
            self.assertEqual(ledger.consumed, 1024)

    def test_bad_resume_ledger_and_no_updated_checkpoint_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            ledger = pilot.DecisionLedger(path)
            with self.assertRaises(pilot.PilotStop):
                pilot.validate_checkpoint(Path(folder), ledger, "manifest")
            for n in (-1, 1025, True, 1.5):
                state = dict(ledger.state, decisions_consumed=n)
                pilot.atomic_json(path, state)
                with self.assertRaises(pilot.PilotStop):
                    pilot.DecisionLedger(path, resume=True)

    def test_atomic_finite_json_and_exclusive_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            pilot.atomic_json(path, {"n": 1}, exclusive=True)
            with self.assertRaises(FileExistsError):
                pilot.atomic_json(path, {"n": 2}, exclusive=True)
            with self.assertRaises(ValueError):
                pilot.atomic_json(path, {"n": float("nan")})
            self.assertEqual(pilot.read_json(path), {"n": 1})
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_actual_audit_field_names_and_stale_sources(self):
        hashes = {"src/test.py": "fresh"}
        gates = {name: True for name in ("exact_18_fresh_native_witnesses", "mask_accounting_consistent",
                 "no_empty_actual_decision_masks", "not_nearly_all_success_singleton",
                 "multiple_choices_overall_gte_half", "multiple_choices_each_cell_gte_half", "each_cell_has_native_goal")}
        names = [f"case-{i}" for i in range(9)]
        report = {name: True for name in ("audit_gate_passed", "mask_nontriviality_passed", "complete",
                  "source_hashes_stable", "independent_spawned_workers", "reference_14_goals_4_weak_asymmetric_aborts_preserved")}
        report.update(errors=[], episodes=18, gates=gates, cells=[{"scope_case": n} for n in names],
                      source_hashes={**hashes, "scripts/audit_pilot_masks.py": "audit"})
        report["source_hashes_end"] = dict(report["source_hashes"])
        with patch.object(pilot, "file_hash", return_value="audit"):
            pilot.validate_audit(report, hashes, names)
            for key in ("audit_gate_passed", "mask_nontriviality_passed", "source_hashes_stable"):
                bad = copy.deepcopy(report)
                bad[key] = False
                with self.assertRaises(pilot.PilotStop):
                    pilot.validate_audit(bad, hashes, names)
            with self.assertRaises(pilot.PilotStop):
                pilot.validate_audit(report, {"src/test.py": "stale"}, names)

    def test_preregistered_large_update_and_kl_stops(self):
        pilot.check_update_limits(.001, .001, .002)
        for values in ((.201, .001, .002), (.001, .101, .002), (.001, .001, .101), (float("inf"), 0., 0.)):
            with self.assertRaises(pilot.PilotStop):
                pilot.check_update_limits(*values)

    def test_resource_tree_unique_pids_rss_and_owned_worker_stop(self):
        def process(pid, rss):
            return SimpleNamespace(pid=pid, memory_info=lambda: SimpleNamespace(rss=rss),
                cpu_times=lambda: SimpleNamespace(user=3., system=1.), create_time=lambda: float(pid))
        parent = process(1, 1024 ** 3)
        child = process(2, 8 * 1024 ** 3)
        parent.children = lambda recursive: [child, child]
        psutil = SimpleNamespace(Process=lambda: parent, NoSuchProcess=ProcessLookupError, AccessDenied=PermissionError)
        with tempfile.TemporaryDirectory() as folder, patch.dict("sys.modules", {"psutil": psutil}):
            ledger = pilot.DecisionLedger(Path(folder) / "ledger.json")
            sampler = pilot.ResourceSampler(folder, ledger, pilot.DEFAULT_CONFIG)
            owned = Mock()
            owned.is_alive.return_value = True
            sampler.workers = SimpleNamespace(processes=[owned])
            sampler.run()  # Terminates after the first over-limit SYNTHETIC sample.
            self.assertEqual(sampler.peak_rss, 9 * 1024 ** 3)
            owned.terminate.assert_called_once()
            with self.assertRaises(pilot.PilotStop):
                sampler.check()
            self.assertTrue((Path(folder) / "resource_state.json").exists())

    def test_support_telemetry_fields_and_partial_episode_reporting(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            worker = output / "session-000" / "worker-0"
            worker.mkdir(parents=True)
            action = {"episode_index": 0, "action_label": "LEFT_FOOT:target", "action_index": 2,
                      "status": "SUCCESS", "scope_case": "case", "native_intervals": 3,
                      "action_duration_s": .006}
            episode = {"episode_index": 0, "goal_reached": True, "reward": 5.}
            reset = {"episode_index": 0, "rank": 0, "scope_case": "case", "source_native_steps": 1000}
            for name, rows in (("actions", [action]), ("episodes", [episode]),
                               ("resets", [reset, dict(reset, episode_index=1)])):
                with (worker / f"{name}.jsonl").open("w") as stream:
                    for row in rows:
                        stream.write(json.dumps(row) + "\n")
            pilot.atomic_json(worker / "completed_steps.json", {"completed": 1})
            result = pilot.telemetry_summary(output)
            self.assertEqual(result["mean_episode_return"], 5.)
            self.assertEqual(result["source_physical_duration_s"], 4.)
            self.assertEqual(result["physical_action_duration_s"], .006)
            self.assertEqual(result["requested_action_counts"], {"LEFT_FOOT:target": 1})
            self.assertEqual(result["goal_episodes"], 1)
            self.assertEqual(result["actual_completed_decisions"], 1)
            self.assertEqual(result["discontinued_partial_episodes"][0]["episode_index"], 1)

    def test_child_receipts_cannot_reduce_completed_count_or_exceed_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = pilot.DecisionLedger(Path(folder) / "ledger.json")
            ledger.reserve()
            ledger.acknowledge()
            for count in (3, 5):
                with self.assertRaises(pilot.PilotStop):
                    pilot.reconcile_completed_decisions(ledger, {"actual_completed_decisions": count})

    def test_latest_mirrors_repaired_from_committed_checkpoint_and_hashes_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            ledger = pilot.DecisionLedger(output / "ledger.json")
            ledger.state.update(decisions_consumed=128, decisions_acknowledged=128, decisions_completed=128)
            # Synthetic bytes exercise file integrity only, not a usable policy/archive.
            pilot.atomic_json(output / "model_128.zip", {"kind": "SYNTHETIC_NOT_A_MODEL"})
            pilot.atomic_json(output / "rng_128.pt", {"kind": "SYNTHETIC_NOT_RNG"})
            state = {"decisions": 128, "model_num_timesteps": 128, "updated": True,
                     "manifest_sha256": "synthetic", "native_state_saved": False,
                     "model": "model_128.zip", "model_sha256": pilot.file_hash(output / "model_128.zip"),
                     "rng": "rng_128.pt", "rng_sha256": pilot.file_hash(output / "rng_128.pt")}
            pilot.atomic_json(output / "checkpoint_128.json", state)
            ledger.state["latest_checkpoint"] = {"state": "checkpoint_128.json", "decisions": 128,
                                                "state_sha256": pilot.file_hash(output / "checkpoint_128.json")}
            ledger.flush()
            validated = pilot.validate_checkpoint(output, ledger, "synthetic")
            pilot.publish_latest_checkpoint(output, validated)
            self.assertEqual(pilot.file_hash(output / "model_latest.zip"), state["model_sha256"])
            self.assertEqual(pilot.read_json(output / "state.json"), state)
            pilot.atomic_json(output / "model_128.zip", {"kind": "CORRUPTED_SYNTHETIC"})
            with self.assertRaises(pilot.PilotStop):
                pilot.validate_checkpoint(output, ledger, "synthetic")

    def test_resume_never_terminates_reused_worker_pid(self):
        process = Mock()
        process.create_time.return_value = 200.
        psutil = SimpleNamespace(Process=lambda pid: process, NoSuchProcess=ProcessLookupError,
                                 TimeoutExpired=TimeoutError)
        with tempfile.TemporaryDirectory() as folder, patch.dict("sys.modules", {"psutil": psutil}):
            worker = Path(folder) / "session-000" / "worker-0"
            worker.mkdir(parents=True)
            pilot.atomic_json(worker / "worker.json", {"pid": 7, "process_create_time": 100.})
            pilot.quiesce_previous_workers(folder)
            process.terminate.assert_not_called()
            process.create_time.return_value = 100.
            pilot.quiesce_previous_workers(folder)
            process.terminate.assert_called_once()


class RunSafetyTests(unittest.TestCase):
    def test_watchdog_publishes_run_latch_before_any_error_report(self):
        parent = SimpleNamespace(pid=1, children=lambda recursive: [], create_time=lambda: 1.,
            memory_info=lambda: SimpleNamespace(rss=1024), cpu_times=lambda: SimpleNamespace(user=0., system=0.))
        psutil = SimpleNamespace(Process=lambda: parent, NoSuchProcess=ProcessLookupError, AccessDenied=PermissionError)
        with tempfile.TemporaryDirectory() as folder, patch.dict("sys.modules", {"psutil": psutil}):
            output = Path(folder)
            session = output / "session-000"
            session.mkdir()
            ledger = pilot.DecisionLedger(output / "ledger.json")
            sampler = pilot.ResourceSampler(session, ledger, pilot.DEFAULT_CONFIG, run_output=output)
            sampler.busy_since = pilot.time.monotonic() - 601.
            sampler.run()
            self.assertIn("600 seconds", sampler.failure)
            marker = pilot.read_json(output / "safety_stop.json")
            self.assertEqual(marker["error"], sampler.failure)
            self.assertEqual(pilot.read_json(session / "resource_state.json")["failure"], sampler.failure)
            self.assertFalse((output / "report.json").exists())
            with self.assertRaises(pilot.LatchedSafetyStop):
                pilot.check_resume_safety(output, pilot.DEFAULT_CONFIG, None)

    def test_previous_resource_failure_peak_or_wall_blocks_sampler_before_start(self):
        for previous in (healthy_resources(failure="Native worker command exceeded 600 seconds"),
                         healthy_resources(peak_rss_bytes=9 * 1024 ** 3),
                         healthy_resources(wall_s=12 * 3600)):
            with self.subTest(previous=previous), tempfile.TemporaryDirectory() as folder, \
                    patch.dict("sys.modules", {"psutil": SimpleNamespace(Process=Mock)}):
                ledger = pilot.DecisionLedger(Path(folder) / "ledger.json")
                sampler = pilot.ResourceSampler(folder, ledger, pilot.DEFAULT_CONFIG, previous)
                with self.assertRaises(pilot.PilotStop):
                    sampler.start()
                self.assertIsNone(sampler.thread.ident)
                self.assertIsNotNone(pilot.read_json(Path(folder) / "resource_state.json")["failure"])
                self.assertEqual(pilot.read_json(Path(folder) / "safety_stop.json")["status"], "FAILED_CLOSED")
                self.assertEqual(ledger.consumed, 0)
                sampler.close()

    def test_any_historical_resource_failure_survives_newer_healthy_state(self):
        for previous in (healthy_resources(failure="Previous resource sampler failed"),
                         healthy_resources(peak_rss_bytes=9 * 1024 ** 3),
                         healthy_resources(wall_s=12 * 3600 + 1)):
            with self.subTest(previous=previous), tempfile.TemporaryDirectory() as folder:
                output = Path(folder)
                for index, resources in enumerate((previous, healthy_resources())):
                    session = output / f"session-{index:03d}"
                    session.mkdir()
                    pilot.atomic_json(session / "resource_state.json", resources)
                with self.assertRaises(pilot.LatchedSafetyStop) as stopped:
                    pilot.check_resume_safety(output, pilot.DEFAULT_CONFIG, None)
                self.assertEqual(stopped.exception.marker["resources"], previous)
                self.assertTrue((output / "safety_stop.json").is_file())

    def test_failed_or_nonexternal_interrupt_reports_latch_original_cause(self):
        for report in ({"status": "FAILED_CLOSED", "error": "Nonfinite gradient", "abandonment_reason": "NUMERIC_ABORT"},
                       {"status": "INTERRUPTED", "error": "Native interruption failure", "abandonment_reason": "NATIVE_FAILURE"},
                       {"status": "STOPPED", "error": "Unknown stopped run"}):
            with self.subTest(report=report), tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(pilot.LatchedSafetyStop) as stopped:
                    pilot.check_resume_safety(folder, pilot.DEFAULT_CONFIG, dict(report, resources=healthy_resources()))
                self.assertEqual(stopped.exception.marker["error"], report["error"])
                self.assertEqual(stopped.exception.marker["abandonment_reason"], report.get("abandonment_reason", "FAILED_CLOSED"))

    def test_external_interruption_recovery_preserves_pending_spent_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            ledger = pilot.DecisionLedger(output / "ledger.json")
            ledger.state.update(decisions_consumed=128, decisions_completed=128, decisions_acknowledged=128)
            ledger.reserve()
            before = pilot.file_hash(ledger.path)
            report = {"status": "INTERRUPTED", "error": "ExternalInterruption: signal 15",
                      "abandonment_reason": "EXTERNAL_INTERRUPTION", "resources": healthy_resources()}
            previous, reason = pilot.check_resume_safety(output, pilot.DEFAULT_CONFIG, report)
            self.assertEqual(reason, "EXTERNAL_INTERRUPTION")
            self.assertIsNone(previous["failure"])
            self.assertEqual(pilot.file_hash(ledger.path), before)
            resumed = pilot.DecisionLedger(ledger.path, resume=True)
            self.assertEqual(resumed.consumed, 132)
            self.assertEqual(resumed.trainable_remaining, 768)
            self.assertFalse((output / "safety_stop.json").exists())

    def test_missing_report_requires_latest_healthy_resource_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            session = output / "session-000"
            session.mkdir()
            with self.assertRaises(pilot.PilotStop):
                pilot.check_resume_safety(output, pilot.DEFAULT_CONFIG, None)
            pilot.atomic_json(session / "resource_state.json", healthy_resources())
            _, reason = pilot.check_resume_safety(output, pilot.DEFAULT_CONFIG, None)
            self.assertEqual(reason, "UNREPORTED_EXTERNAL_INTERRUPTION")
            (output / "session-001").mkdir()
            with self.assertRaises(pilot.PilotStop):
                pilot.check_resume_safety(output, pilot.DEFAULT_CONFIG, None)

    def test_latch_is_immutable_and_bad_marker_or_failed_write_is_not_trusted(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            first = pilot.latch_safety_stop(output, "Original numeric stop", healthy_resources(), "NUMERIC_ABORT")
            before = pilot.file_hash(output / "safety_stop.json")
            self.assertEqual(pilot.latch_safety_stop(output, "New error"), first)
            self.assertEqual(pilot.file_hash(output / "safety_stop.json"), before)
            with self.assertRaises(pilot.LatchedSafetyStop):
                pilot.check_resume_safety(output, pilot.DEFAULT_CONFIG, None)
            pilot.atomic_json(output / "safety_stop.json", {"status": "FAILED_CLOSED", "error": None})
            before = pilot.file_hash(output / "safety_stop.json")
            with self.assertRaises(pilot.PilotStop):
                pilot.check_resume_safety(output, pilot.DEFAULT_CONFIG, None)
            self.assertEqual(pilot.file_hash(output / "safety_stop.json"), before)
        with tempfile.TemporaryDirectory() as folder, patch.object(pilot, "atomic_json", side_effect=OSError("fsync failed")):
            with self.assertRaisesRegex(OSError, "fsync failed"):
                pilot.latch_safety_stop(folder, "Cannot durably authorize recovery")


if pilot.RL_IMPORT_ERROR is None:
    import gymnasium as gym
    import numpy as np
    import torch
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer

    class SyntheticEnv(gym.Env):
        """Uniform choice among two valid actions; explicitly not BoulderEnv."""
        observation_space = gym.spaces.Dict({"state": gym.spaces.Box(-1., 1., (3,), dtype=np.float32)})
        action_space = gym.spaces.Discrete(4)

        def __init__(self, truncated=False):
            self.steps = 0
            self.resets = 0
            self.truncated = truncated
            self.episode_return = 0.

        def action_masks(self):
            return np.array([True, False, True, False])

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.steps = 0
            self.resets += 1
            self.episode_return = 0.
            return {"state": np.zeros(3, dtype=np.float32)}, {}

        def step(self, action):
            assert self.action_masks()[action], "SYNTHETIC invalid action"
            self.steps += 1
            done = self.steps == 7
            reward = float(action == 2) * .1
            self.episode_return += reward
            info = {"pilot": {"kind": "SYNTHETIC", "action": int(action), "status": "SYNTHETIC"}}
            if done:
                info.update(pilot_episode={"kind": "SYNTHETIC", "goal_reached": False},
                            episode={"r": self.episode_return, "l": 7, "t": 0.})
            return {"state": np.full(3, self.steps / 10., dtype=np.float32)}, reward, done and not self.truncated, done and self.truncated, info


    class SchemaTwoSyntheticEnv(gym.Env):
        """Schema-2 keys/minimal toy dimensions. No BoulderEnv or native model."""
        observation_space = gym.spaces.Dict({
            "profile": gym.spaces.Box(0., np.inf, (14,), dtype=np.float32),
            **{name: gym.spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)
               for name in ("qpos", "qvel", "control_reference", "warmstart")},
            "motor_limits": gym.spaces.Box(0., np.inf, (2,), dtype=np.float32),
            "control": gym.spaces.Box(-1., 1., (2,), dtype=np.float32),
            "contacts": gym.spaces.MultiBinary((4, 3)),
            "hands": gym.spaces.Box(0., np.inf, (2, 6), dtype=np.float32),
            "feet": gym.spaces.Box(-np.inf, np.inf, (2, 5), dtype=np.float32),
            "holds": gym.spaces.Box(-np.inf, np.inf, (2, 12), dtype=np.float32),
            "progress": gym.spaces.Box(-np.inf, np.inf, (4,), dtype=np.float32),
            "action_mask": gym.spaces.MultiBinary(9), "observation_valid": gym.spaces.MultiBinary(1)})
        action_space = gym.spaces.Discrete(9)

        def __init__(self, rank, output):
            self.rank, self.output = rank, Path(output)
            self.episode_index, self.steps, self.episode_return, self.done = -1, 0, 0., True

        def action_masks(self):
            mask = np.zeros(9, dtype=bool)
            if not self.done:
                mask[[0, 2, 8]] = True
            return mask

        def observation(self):
            obs = {key: np.zeros(space.shape, dtype=space.dtype) for key, space in self.observation_space.spaces.items()}
            obs["action_mask"] = self.action_masks().astype(np.int8)
            obs["observation_valid"][:] = 1
            obs["progress"][0] = self.steps
            return obs

        def append(self, name, row):
            with (self.output / name).open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.episode_index += 1
            self.steps, self.episode_return, self.done = 0, 0., False
            return self.observation(), {"pilot": {"kind": "SYNTHETIC", "rank": self.rank,
                "episode_index": self.episode_index, "scope_case": "SYNTHETIC", "source_native_steps": 0}}

        def step(self, action):
            assert self.action_masks()[action], "SYNTHETIC invalid request"
            self.steps += 1
            self.done = self.steps == 2
            reward = .1 if action == 2 else 0.
            self.episode_return += reward
            row = {"kind": "SYNTHETIC", "rank": self.rank, "episode_index": self.episode_index,
                   "scope_case": "SYNTHETIC", "action_index": int(action), "action_label": f"SYNTHETIC:{action}",
                   "status": "SYNTHETIC", "native_intervals": 0, "action_duration_s": 0.}
            self.append("actions.jsonl", row)
            info = {"observation_schema_version": 2, "pilot": row}
            if self.done:
                episode = {"kind": "SYNTHETIC", "episode_index": self.episode_index,
                           "goal_reached": False, "reward": self.episode_return}
                self.append("episodes.jsonl", episode)
                info.update(pilot_episode=episode, episode={"r": self.episode_return, "l": 2, "t": 0.})
            return self.observation(), reward, self.done, False, info


    def make_schema2_synthetic_worker(output, rank):
        from scripts import ppo_pilot_support as support
        output = Path(output)
        output.mkdir()
        os.chdir(output)
        support.write_json(output / "worker.json", {"kind": "SYNTHETIC", "rank": rank, "pid": os.getpid(),
                                                    "private_cwd": str(output)}, exclusive=True)
        return pilot.GuardedWorker(SchemaTwoSyntheticEnv(rank, output), output, support.source_hashes())


@unittest.skipIf(pilot.RL_IMPORT_ERROR is not None, f"Optional RL dependencies not installed: {pilot.RL_IMPORT_ERROR}")
class SyntheticMaskablePPOTests(unittest.TestCase):
    def model(self, env):
        model = pilot.CheckedMaskablePPO(pilot.CheckedMultiInputPolicy, env, n_steps=32, batch_size=64,
            n_epochs=3, learning_rate=.0003, gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.01,
            vf_coef=.5, max_grad_norm=.5, policy_kwargs={"net_arch": [64, 64]}, seed=314159,
            target_kl=.03, device="cpu")
        model.set_logger(configure(folder=None, format_strings=[]))
        return model

    def test_resume_main_refuses_latched_and_prior_failed_stops_without_worker_launch(self):
        from scripts import ppo_pilot_support as support
        cases = (("FAILED_CLOSED", healthy_resources(), "NUMERIC_ABORT", "Nonfinite gradient", None),
                 ("INTERRUPTED", healthy_resources(failure="Native worker timeout"), "EXTERNAL_INTERRUPTION", "signal 15", None),
                 ("INTERRUPTED", healthy_resources(peak_rss_bytes=9 * 1024 ** 3), "EXTERNAL_INTERRUPTION", "signal 15", None),
                 ("CAP_REACHED", healthy_resources(wall_s=12 * 3600), "CAP_REACHED", None, None),
                 ("INTERRUPTED", healthy_resources(), "EXTERNAL_INTERRUPTION", "signal 15",
                  pilot.PilotStop("Native interruption is a runtime failure, not an external signal")))
        hashes = {"scripts/ppo_pilot_support.py": "synthetic", "scripts/train_ppo_pilot.py": "synthetic"}
        versions = {**pilot.EXPECTED_VERSIONS, "mujoco": "synthetic", "matplotlib": "synthetic", "cloudpickle": "synthetic"}
        for status, resources, reason, error, recovery_error in cases:
            with self.subTest(status=status, resources=resources), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                output = Path(folder) / "run"
                output.mkdir()
                config_path, audit_path = Path(folder) / "config.json", Path(folder) / "audit.json"
                pilot.atomic_json(config_path, pilot.DEFAULT_CONFIG)
                pilot.atomic_json(audit_path, {"kind": "SYNTHETIC_NO_NATIVE_AUDIT"})
                ledger = pilot.DecisionLedger(output / "ledger.json")
                ledger.state.update(decisions_consumed=128, decisions_completed=128, decisions_acknowledged=128)
                ledger.reserve()
                original_ledger = pilot.file_hash(ledger.path)
                frozen = {"config": pilot.validate_config(pilot.DEFAULT_CONFIG), "config_file_sha256": "synthetic",
                    "source_hashes": hashes, "dependencies": versions, "python": sys.version,
                    "executable": sys.executable, "audit_report_sha256": "synthetic", "git_head": "synthetic",
                    "test_file_sha256": "synthetic"}
                pilot.atomic_json(output / "manifest.json", {"frozen": frozen, "authorization": {"user": pilot.getpass.getuser()}})
                pilot.atomic_json(output / "report.json", {"status": status, "error": error,
                    "abandonment_reason": reason, "resources": resources, "ledger": ledger.state})
                stack.enter_context(patch.object(support, "source_hashes", return_value=hashes))
                stack.enter_context(patch.object(pilot, "file_hash", return_value="synthetic"))
                stack.enter_context(patch.object(pilot, "validate_audit"))
                stack.enter_context(patch.object(pilot.importlib.metadata, "version", side_effect=versions.__getitem__))
                stack.enter_context(patch.object(pilot.subprocess, "check_output", return_value="synthetic\n"))
                workers = stack.enter_context(patch.object(pilot, "BudgetSubprocVecEnv"))
                recovery = stack.enter_context(patch.object(pilot, "quiesce_previous_workers", side_effect=recovery_error))
                stack.enter_context(redirect_stderr(io.StringIO()))
                for attempt in range(2):
                    result = pilot.main(["--resume", "--output", str(output), "--config", str(config_path),
                                         "--audit-report", str(audit_path)])
                    self.assertEqual(result, 1)
                    workers.assert_not_called()
                    self.assertEqual(recovery.call_count, 1 if recovery_error is not None else 0)
                    report = pilot.read_json(output / "report.json")
                    self.assertEqual(report["status"], "FAILED_CLOSED")
                    self.assertEqual(report["resources"], resources)
                    self.assertFalse(report["worker_launch_attempted"])
                    self.assertEqual(report["resume_permitted"], recovery_error is not None and attempt == 0)
                    marker = pilot.read_json(output / "safety_stop.json")
                    self.assertEqual(report["error"], marker["error"])
                    if status == "FAILED_CLOSED":
                        self.assertEqual(report["error"], error)
                        self.assertEqual(report["abandonment_reason"], reason)
                    if recovery_error is not None:
                        self.assertEqual(report["abandonment_reason"], "FAILED_CLOSED")
                        self.assertIn("Native interruption", report["error"])
                stack.close()
                self.assertEqual(pilot.file_hash(ledger.path), original_ledger)
                self.assertEqual(pilot.read_json(ledger.path)["decisions_consumed"], 132)

    def test_four_spawned_schema2_fake_workers_preserve_masks_reset_and_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            session = output / "session-000"
            session.mkdir()
            ledger = pilot.DecisionLedger(output / "ledger.json")
            sampler = pilot.ResourceSampler(session, ledger, pilot.DEFAULT_CONFIG, run_output=output)
            env = None
            sampler.start()
            try:
                env = pilot.BudgetSubprocVecEnv([partial(make_schema2_synthetic_worker,
                    str(session / f"worker-{rank}"), rank) for rank in range(4)], ledger, sampler)
                model = self.model(env)
                updates = []

                def updated(model, metrics, evidence):
                    self.assertEqual(metrics["mask_decisions_checked"], 128)
                    self.assertEqual(len(evidence["episodes"]), 64)
                    self.assertTrue(all(e["episode"]["l"] == 2 for e in evidence["episodes"]))
                    updates.append(pilot.save_checkpoint(output, model, ledger, metrics, evidence, "synthetic", sampler.snapshot()))

                model.pilot_after_update = updated
                model.learn(128, reset_num_timesteps=False, callback=pilot.PilotCallback(ledger, sampler))
                self.assertEqual(ledger.consumed, 128)
                self.assertEqual(ledger.state["decisions_completed"], 128)
                self.assertEqual(len({p.pid for p in env.processes}), 4)
                self.assertTrue(all(p._start_method == "spawn" for p in env.processes))
                self.assertEqual(len(updates), 1)
                pilot.validate_checkpoint(output, ledger, "synthetic")
                for rank in range(4):
                    worker = session / f"worker-{rank}"
                    metadata = pilot.read_json(worker / "worker.json")
                    self.assertEqual(metadata["private_cwd"], str(worker))
                    receipt = pilot.read_json(worker / "completed_steps.json")
                    self.assertEqual(receipt["completed"], 32)
                    self.assertEqual(receipt["last_episode_index"], 15)
                    self.assertTrue(receipt["last_episode_terminal"])
                    # SB3 reset info belongs to the fresh episode, receipt to the terminal step.
                    self.assertEqual(env.reset_infos[rank]["pilot"]["episode_index"], 16)
                telemetry = pilot.telemetry_summary(output)
                self.assertEqual(telemetry["actual_completed_decisions"], 128)
                self.assertEqual(telemetry["durable_episode_rows"], 64)
                self.assertEqual(telemetry["source_native_intervals"], 0)
                self.assertEqual(telemetry["native_intervals"], 0)
            finally:
                if env is not None:
                    env.close()
                sampler.close()

    def test_real_ppo_128_256_1024_updated_checkpoints_without_checkpoint_resets(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            ledger = pilot.DecisionLedger(output / "ledger.json")
            env = DummyVecEnv([SyntheticEnv for _ in range(4)])
            try:
                model = self.model(env)
                model.save(output / "untrained.zip")
                initial = [p.detach().clone() for p in model.policy.parameters()]
                updates = []

                def updated(model, metrics, evidence):
                    # Checkpoint transport only; write-ahead dispatch is tested separately.
                    ledger.state.update(decisions_consumed=model.num_timesteps,
                                        decisions_acknowledged=model.num_timesteps,
                                        decisions_completed=model.num_timesteps)
                    state = pilot.save_checkpoint(output, model, ledger, metrics, evidence, "synthetic", {})
                    self.assertTrue(state["updated"])
                    self.assertEqual(metrics["mask_decisions_checked"], 128)
                    self.assertEqual(metrics["mask_multi_choice_fraction"], 1.)
                    self.assertGreater(metrics["optimizer_steps"], 0)
                    self.assertTrue(metrics["numeric_checks_passed"])
                    self.assertEqual(metrics["train/clip_range"], .2)
                    self.assertTrue(0 <= metrics["train/clip_fraction"] <= 1)
                    pilot.validate_checkpoint(output, ledger, "synthetic")
                    updates.append(model.num_timesteps)

                model.pilot_after_update = updated
                callback = pilot.PilotCallback()
                for count, total in ((128, 128), (128, 256), (768, 1024)):
                    model.learn(count, reset_num_timesteps=False, callback=callback)
                    self.assertEqual(model.num_timesteps, total)
                    # Initial reset + true terminals only, not learn/checkpoint boundaries.
                    self.assertEqual(env.envs[0].resets, 1 + (total // 4) // 7)
                self.assertEqual(updates, list(range(128, 1025, 128)))
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial, model.policy.parameters())))
                self.assertEqual(pilot.DecisionLedger(ledger.path, resume=True).trainable_remaining, 0)
                restored = pilot.CheckedMaskablePPO.load(output / "model_256.zip", env=env, device="cpu")
                self.assertEqual(restored.num_timesteps, 256)
                self.assertEqual(restored.policy.optimizer.param_groups[0]["lr"], .0003)
                with patch.object(pilot, "file_hash", return_value="tampered"):
                    with self.assertRaises(pilot.PilotStop):
                        pilot.validate_checkpoint(output, ledger, "synthetic")
            finally:
                env.close()

    def test_all_zero_invalid_action_and_nonfinite_probability_corruption(self):
        masks = np.array([[True, False, True, False]])
        probabilities = np.array([[.5, 0., .5, 0.]])
        pilot.check_distribution(masks, np.array([0]), probabilities, np.array([0.]), np.array([np.log(.5)]))
        for bad_mask, action, probs in ((np.zeros_like(masks), 0, probabilities), (masks, 1, probabilities),
                                        (masks, 0, np.array([[np.nan, 0., .5, 0.]])),
                                        (masks, 0, np.array([[.4, .1, .5, 0.]])),
                                        (masks, 0, np.array([[.4, 0., .5, 0.]]))):
            with self.assertRaises(pilot.PilotStop):
                pilot.check_distribution(bad_mask, np.array([action]), probs, np.array([0.]), np.array([np.log(.5)]))
        env = DummyVecEnv([SyntheticEnv for _ in range(4)])
        try:
            model = self.model(env)
            obs = {"state": torch.zeros((4, 3))}
            with self.assertRaises(pilot.PilotStop):
                model.policy(obs, action_masks=np.zeros((4, 4), dtype=bool))
            with torch.no_grad():
                next(model.policy.parameters()).fill_(float("nan"))
            with self.assertRaises((pilot.PilotStop, ValueError)):
                model.policy(obs, action_masks=np.tile(masks, (4, 1)))
        finally:
            env.close()

    def test_intrinsic_terminal_zero_bootstrap_nonterminal_boundary_bootstraps(self):
        space = SyntheticEnv.observation_space
        for terminal, expected in ((True, 1.), (False, 1. + .99 * 10.)):
            buffer = MaskableDictRolloutBuffer(1, space, SyntheticEnv.action_space, device="cpu", gamma=.99, gae_lambda=.95, n_envs=1)
            buffer.add({"state": np.zeros((1, 3), dtype=np.float32)}, np.array([[0]]), np.array([1.]),
                       np.array([True]), torch.tensor([2.]), torch.tensor([np.log(.5)]),
                       action_masks=np.array([[True, False, True, False]]))
            buffer.compute_returns_and_advantage(torch.tensor([10.]), np.array([terminal]))
            self.assertAlmostEqual(float(buffer.returns[0, 0]), expected, places=5)

    def test_worker_rejects_bad_mask_requests_before_any_synthetic_step(self):
        from scripts import ppo_pilot_support as support
        with tempfile.TemporaryDirectory() as folder, patch.object(support, "source_hashes", return_value={"synthetic": "only"}):
            env = SyntheticEnv()
            worker = pilot.GuardedWorker(env, folder, {"synthetic": "only"})
            for action in (1, -1, 4, True):
                with self.assertRaises(pilot.PilotStop):
                    worker.step(action)
                self.assertEqual(env.steps, 0)
            worker.step(0)
            self.assertEqual(env.steps, 1)
            self.assertEqual(pilot.read_json(Path(folder) / "completed_steps.json")["completed"], 1)

    def test_nonfinite_gradient_stops_before_optimizer_mutation_or_checkpoint(self):
        env = DummyVecEnv([SyntheticEnv for _ in range(4)])
        handle = None
        try:
            model = self.model(env)
            original = [p.detach().clone() for p in model.policy.parameters()]
            updated = Mock()
            model.pilot_after_update = updated
            handle = model.policy.value_net.weight.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
            with self.assertRaisesRegex(pilot.PilotStop, "gradient"):
                model.learn(128, reset_num_timesteps=False, callback=pilot.PilotCallback())
            updated.assert_not_called()
            self.assertEqual(model.num_timesteps, 128)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(original, model.policy.parameters(), strict=True)))
        finally:
            if handle is not None:
                handle.remove()
            env.close()

    def test_external_time_limit_bootstraps_and_clipping_uses_ordinary_ppo(self):
        env = DummyVecEnv([lambda: SyntheticEnv(truncated=True) for _ in range(4)])
        try:
            model = self.model(env)
            model._setup_learn(128, reset_num_timesteps=False)
            callback = pilot.PilotCallback()
            callback.init_callback(model)
            with patch.object(model.policy, "predict_values", return_value=torch.full((4, 1), 2.)):
                model.collect_rollouts(env, callback, model.rollout_buffer, 32)
            rewards = model.rollout_buffer.rewards
            self.assertTrue(np.all(rewards[[6, 13, 20, 27]] >= .99 * 2.))
            ratios = torch.tensor([.5, 1., 1.5])
            advantages = torch.tensor([1., -1., 1.])
            clipped = torch.minimum(advantages * ratios, advantages * ratios.clamp(.8, 1.2))
            torch.testing.assert_close(clipped, torch.tensor([.5, -1., 1.2]))
            self.assertIsNone(model.clip_range_vf)
            self.assertEqual(model.gamma, .99)
            self.assertEqual(model.gae_lambda, .95)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
