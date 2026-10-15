"""Synthetic evaluation tests only. Never run native jobs or optimize PPO."""
import copy
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from concurrent.futures import Future

import gymnasium as gym
import numpy as np

from scripts import evaluate_ppo_pilot as evaluation


def manifest():
    return {"source_hashes": {"src/native.py": "frozen"}, "configuration_sha256": "config",
            "trained_decisions": 1024, "partial_evaluation": False,
            "checkpoints": {"untrained": {"sha256": "initial", "decisions": 0},
                            "trained": {"sha256": "learned", "decisions": 1024}}}


def training_run(root, n=1024):
    run = Path(root) / "outputs/stage6b-ppo-pilot"
    run.mkdir(parents=True)
    evaluation.write_json(run / "manifest.json", {"frozen": {
        "source_hashes": {"src/native.py": "frozen"}, "config": {"seed": 314159}}})
    configuration_hash = evaluation.file_sha(run / "manifest.json")
    (run / "untrained.zip").write_bytes(b"synthetic untrained archive")
    evaluation.write_json(run / "untrained.json", {"manifest_sha256": configuration_hash, "updated": False,
        "decisions": 0, "sha256": evaluation.file_sha(run / "untrained.zip")})
    (run / f"model_{n}.zip").write_bytes(f"synthetic updated archive {n}".encode())
    state = {"manifest_sha256": configuration_hash, "updated": True, "decisions": n,
        "model_num_timesteps": n, "model": f"model_{n}.zip", "model_sha256": evaluation.file_sha(run / f"model_{n}.zip"),
        "native_state_saved": False}
    evaluation.write_json(run / f"checkpoint_{n}.json", state)
    evaluation.write_json(run / "ledger.json", {"cap": 1024, "decisions_consumed": n,
        "latest_checkpoint": {"state": f"checkpoint_{n}.json", "decisions": n,
                              "state_sha256": evaluation.file_sha(run / f"checkpoint_{n}.json")}})
    # Deliberately stale mirrors are neither authoritative nor evaluation inputs.
    (run / "model_latest.zip").write_bytes(b"stale mirror")
    evaluation.write_json(run / "state.json", {"decisions": 128, "updated": False})
    return run, configuration_hash


def record(policy, index=0, seed=7001, goal=False, actions=None):
    actions = actions or ["RIGHT_HAND:reach_target", "WAIT"]
    result = {"identity": evaluation.episode_identity(manifest(), policy, index, seed), "complete": True,
        "initial_observation_sha256": "same-physical-source", "initial_masked_probabilities":
            [.8, .2] if policy == "trained" else [.5, .5] if policy == "untrained" else None,
        "episode": {"evidence_valid": True, "goal_reached": goal, "reward": 2. if goal else -1.,
            "reward_terms": {"goal": 2. if goal else 0., "elapsed_time": 0. if goal else -1.},
            "pelvis_gain_m": .1, "com_gain_m": .02, "native_duration_s": 2., "action_count": len(actions),
            "rejections": 1, "invalid_actions": 0, "contact_invalid_decisions": 0, "physical_failure": False,
            "large_fall": False, "first_action": actions[0], "action_labels": actions,
            "native_contact_failure_classes": {}, "control_failure_classes": {}, "support_admission_failures": 0},
        "checkpoint_loaded_timesteps": manifest()["checkpoints"].get(policy, {}).get("decisions"),
        "checkpoint_load_wall_time_s": None, "checkpoint_cache_hit": False,
        "worker_checkpoint_loads": [],
        "wall_time_s": .02, "source": {"reset_wall_time_s": .01},
        "traces": [{"action_label": a, "terminated": i == len(actions) - 1, "truncated": False}
                   for i, a in enumerate(actions)]}
    result["payload_sha256"] = evaluation.value_sha(result)
    return result


class FakeProcess:
    pid = 424242

    def __init__(self):
        self.alive = True
        self.terminated = self.killed = False
        self.join_timeouts = []

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True  # Simulate a worker which ignores TERM.

    def kill(self):
        self.killed, self.alive = True, False

    def join(self, timeout):
        self.join_timeouts.append(timeout)  # Never actually wait in these tests.


class FakePool:
    instances = []
    complete_jobs = False

    def __init__(self, **kwargs):
        self.worker = FakeProcess()
        self._processes = {self.worker.pid: self.worker}
        self.shutdown_arguments = None
        self.futures = []
        self.instances.append(self)

    def submit(self, function, frozen, policy, index, seed, output):
        future = Future()
        if self.complete_jobs:
            future.set_result(record(policy, index, seed))
        else:
            future.set_running_or_notify_cancel()
        self.futures.append(future)
        return future

    def shutdown(self, **kwargs):
        self.shutdown_arguments = kwargs


class MonitoringTests(unittest.TestCase):
    def frozen(self):
        return {**manifest(), "workers": 4, "requested_episodes": 72, "monitor_limits": dict(evaluation.MONITOR_LIMITS)}

    def test_hung_episode_and_total_wall_deadlines_kill_owned_workers_without_waiting(self):
        for elapsed, expected in ((1800., "Episode deadline"), (21600., "six-hour")):
            with self.subTest(elapsed=elapsed), TemporaryDirectory() as directory:
                clock = [0.]
                def poll(futures, **kwargs):
                    self.assertEqual(kwargs["timeout"], 1.)
                    clock[0] += elapsed
                    return set(), set(futures)
                with patch.object(evaluation, "ProcessPoolExecutor", FakePool), \
                        patch.object(evaluation, "validate_freeze") as freeze, \
                        patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": 100, "live_pids": [42]}), \
                        patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(evaluation, "wait", side_effect=poll):
                    errors, resources = evaluation.collect_episodes(self.frozen(), [("random", 0, 7001)], directory, [])
                pool = FakePool.instances[-1]
                self.assertIn(expected, errors[0]["error"])
                self.assertGreaterEqual(freeze.call_count, 2)
                self.assertTrue(pool.worker.terminated and pool.worker.killed)
                self.assertFalse(pool.worker.alive)
                self.assertEqual(pool.shutdown_arguments, {"wait": False, "cancel_futures": True})
                self.assertTrue(all(0 <= t <= 2. for t in pool.worker.join_timeouts))
                self.assertEqual(resources["peak_rss_bytes"], 100)
                self.assertTrue(evaluation.read_json(Path(directory) / "progress.json")["errors"])

    def test_rss_limit_and_frozen_source_change_while_waiting_fail_closed(self):
        for failure in ("rss", "freeze"):
            with self.subTest(failure=failure), TemporaryDirectory() as directory:
                rss = 9 * 1024**3 if failure == "rss" else 100
                with patch.object(evaluation, "ProcessPoolExecutor", FakePool), \
                        patch.object(evaluation, "validate_freeze", side_effect=[None, RuntimeError("Frozen sources changed")]), \
                        patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": rss, "live_pids": [42]}), \
                        patch.object(evaluation, "wait", side_effect=lambda futures, **kwargs: (set(), set(futures))):
                    errors, _ = evaluation.collect_episodes(self.frozen(), [("random", 0, 7001)], directory, [])
                self.assertIn("8 GiB" if failure == "rss" else "Frozen sources changed", errors[0]["error"])
                self.assertTrue(FakePool.instances[-1].worker.killed)

    def test_wall_budget_is_not_refunded_on_resume(self):
        with TemporaryDirectory() as directory:
            frozen = self.frozen()
            evaluation.write_json(Path(directory) / "progress.json", {
                "manifest_sha256": evaluation.value_sha(frozen),
                "resources": {"cumulative_wall_time_s": 21600., "peak_rss_bytes": 100}})
            with patch.object(evaluation, "ProcessPoolExecutor", FakePool), \
                    patch.object(evaluation, "validate_freeze"), \
                    patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": 100, "live_pids": [42]}):
                errors, _ = evaluation.collect_episodes(frozen, [("random", 0, 7001)], directory, [])
            self.assertIn("six-hour", errors[0]["error"])
            self.assertEqual(FakePool.instances[-1].futures, [])

    def test_progress_write_failure_terminates_workers_and_still_attempts_reports(self):
        class CompletedPool(FakePool):
            complete_jobs = True
        with TemporaryDirectory() as directory:
            root = Path(directory)
            training_run(root)
            original_write = evaluation.write_json
            def failing_progress(path, value, **kwargs):
                if Path(path).name == "progress.json":
                    raise OSError("synthetic progress disk failure")
                return original_write(path, value, **kwargs)
            versions = {"dependencies": {"sb3-contrib": "synthetic", "psutil": "synthetic"}}
            with patch.object(evaluation, "ROOT", root), \
                    patch.object(evaluation, "source_hashes", return_value={"src/native.py": "frozen"}), \
                    patch.object(evaluation, "dependency_versions", return_value=versions), \
                    patch.object(evaluation, "ProcessPoolExecutor", CompletedPool), \
                    patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": 100, "live_pids": [42]}), \
                    patch.object(evaluation, "write_json", side_effect=failing_progress), patch("builtins.print"):
                self.assertEqual(evaluation.main([]), 1)
            pool = FakePool.instances[-1]
            self.assertTrue(pool.worker.terminated and pool.worker.killed)
            report = evaluation.read_json(root / "outputs/stage6b-ppo-evaluation/report.json")
            self.assertFalse(report["complete"])
            self.assertTrue(any("progress disk failure" in error["error"] for error in report["errors"]))
            self.assertTrue((root / "outputs/stage6b-ppo-evaluation/report.md").is_file())

    def test_final_json_write_failure_leaves_an_incomplete_markdown_and_abort_record(self):
        with TemporaryDirectory() as directory:
            report = evaluation.summarize([])
            report.update(complete=True, errors=[], checkpoint_timings=[])
            original_write = evaluation.write_json
            def fail_final(path, value, **kwargs):
                if Path(path).name == "report.json":
                    raise OSError("synthetic final JSON failure")
                return original_write(path, value, **kwargs)
            with patch.object(evaluation, "write_json", side_effect=fail_final), patch("builtins.print"):
                self.assertFalse(evaluation.publish_reports(directory, report))
            self.assertFalse(report["complete"])
            self.assertIn("Complete: False", (Path(directory) / "report.md").read_text())
            self.assertFalse(evaluation.read_json(Path(directory) / "report_write_failure.json")["complete"])


class PolicyTests(unittest.TestCase):
    def observation(self, mask):
        return {"action_mask": np.asarray(mask), "observation_valid": np.ones(1, dtype=np.int8)}

    def test_uniform_valid_random_is_seed_reproducible_and_never_uses_invalid_indices(self):
        actor = evaluation.ActionPolicy("random")
        mask = np.array([1, 0, 1, 0], dtype=bool)
        observation = self.observation(mask)
        actor.start_episode(7001)
        first = [actor.act(observation, mask) for _ in range(1000)]
        actor.start_episode(7001)
        self.assertEqual(first, [actor.act(observation, mask) for _ in range(1000)])
        self.assertEqual(set(first), {0, 2})
        self.assertLess(abs(first.count(0) - first.count(2)), 100)

    def test_reference_is_route_a_for_every_cell_no_better_route_oracle(self):
        actor = evaluation.ActionPolicy("reference")
        requested = []
        def action_index(limb, hold):
            requested.append((limb.value, hold))
            return len(requested) - 1
        env = SimpleNamespace(action_index=action_index, wait_action=3)
        mask = np.ones(4, dtype=bool)
        for case in evaluation.CASES:
            requested.clear()
            for decision in range(3):
                actor.act(self.observation(mask), mask, env=env, decision=decision)
            self.assertEqual(tuple(requested), evaluation.REFERENCE_ROUTE_A, case.name)
            self.assertEqual(actor.act(self.observation(mask), mask, env=env, decision=3), 3)

    def test_terminal_corrupt_and_mismatched_masks_fail_before_predict(self):
        model = SimpleNamespace(predict=lambda *a, **k: self.fail("must not predict terminal/corrupt observations"))
        actor = evaluation.ActionPolicy("trained", model=model)
        for mask in (np.zeros(3, dtype=bool), np.array([1, 2, 0]), np.array([1., np.nan, 0.]), np.ones((1, 3))):
            with self.assertRaises(RuntimeError):
                actor.act(self.observation(mask), mask)
        with self.assertRaises(RuntimeError):
            actor.act(self.observation([1, 0, 0]), np.array([0, 1, 0]))

    def test_ppo_predict_only_gets_original_observation_masks_and_sampling_flag(self):
        received = []
        def predict(observation, **kwargs):
            received.append((observation, kwargs))
            return np.array(2), None
        actor = evaluation.ActionPolicy("trained", model=SimpleNamespace(predict=predict))
        mask = np.array([1, 0, 1], dtype=bool)
        observation = self.observation(mask)
        self.assertEqual(actor.act(observation, mask), 2)
        self.assertIs(received[0][0], observation)
        self.assertEqual(set(received[0][1]), {"deterministic", "action_masks"})
        self.assertFalse(received[0][1]["deterministic"])
        self.assertIs(received[0][1]["action_masks"], mask)
        for action in (np.array(1), np.array(99), np.array(float("nan")), np.array([0, 2])):
            actor.model.predict = lambda *a, action=action, **k: (action, None)
            with self.assertRaises(RuntimeError):
                actor.act(observation, mask)

    def test_loaded_archive_timestep_count_must_equal_authoritative_commit(self):
        for actual in (0, 128., True, None):
            with self.subTest(actual=actual), self.assertRaisesRegex(RuntimeError, "archive timesteps"):
                evaluation.ActionPolicy("trained", model=SimpleNamespace(num_timesteps=actual), expected_timesteps=128)
        actor = evaluation.ActionPolicy("trained", model=SimpleNamespace(num_timesteps=128), expected_timesteps=128)
        self.assertEqual(actor.loaded_timesteps, 128)

    def test_worker_initializer_validates_both_archives_before_native_construction(self):
        frozen = {"checkpoints": {"untrained": {"path": "initial.zip", "decisions": 0},
                                   "trained": {"path": "committed.zip", "decisions": 128}}}
        with patch.object(evaluation, "validate_freeze") as freeze, \
                patch.object(evaluation, "ActionPolicy") as actor, patch.object(evaluation, "PilotEnv") as env:
            evaluation.load_worker_checkpoints(frozen)
            self.assertEqual(freeze.call_count, 2)
            self.assertEqual(actor.call_args_list[0].args, ("untrained", "initial.zip"))
            self.assertEqual(actor.call_args_list[1].kwargs, {"expected_timesteps": 128})
            env.assert_not_called()


class CheckpointResolutionTests(unittest.TestCase):
    def test_authoritative_immutable_checkpoint_wins_over_stale_mirrors(self):
        with TemporaryDirectory() as directory:
            run, configuration_hash = training_run(directory)
            checkpoints, ledger = evaluation.resolve_checkpoints(run, configuration_hash)
            self.assertEqual(checkpoints["trained"]["path"], str(run / "model_1024.zip"))
            self.assertEqual(checkpoints["trained"]["decisions"], 1024)
            self.assertEqual(checkpoints["trained"]["provenance_path"], str(run / "checkpoint_1024.json"))
            self.assertEqual(ledger["latest_checkpoint"]["state_sha256"], evaluation.file_sha(run / "checkpoint_1024.json"))
            (run / "model_latest.zip").unlink()
            (run / "state.json").unlink()
            self.assertEqual(evaluation.resolve_checkpoints(run, configuration_hash)[0], checkpoints)

    def test_partial_is_opt_in_positive_updated_and_counted_against_committed_state(self):
        with TemporaryDirectory() as directory:
            run, configuration_hash = training_run(directory, n=128)
            with self.assertRaisesRegex(RuntimeError, "requires 1024"):
                evaluation.resolve_checkpoints(run, configuration_hash)
            self.assertEqual(evaluation.resolve_checkpoints(run, configuration_hash, allow_partial=True)[0]["trained"]["decisions"], 128)
            ledger = evaluation.read_json(run / "ledger.json")
            ledger["latest_checkpoint"] = None
            evaluation.write_json(run / "ledger.json", ledger)
            with self.assertRaisesRegex(RuntimeError, "No committed updated"):
                evaluation.resolve_checkpoints(run, configuration_hash, allow_partial=True)

    def test_stale_state_hash_manifest_count_model_hash_and_unsafe_paths_fail_closed(self):
        for mutate in (lambda s: s.update(updated=False), lambda s: s.update(manifest_sha256="wrong"),
                       lambda s: s.update(model_num_timesteps=128), lambda s: s.update(decisions=0),
                       lambda s: s.update(model="../outside.zip"), lambda s: s.update(model_sha256="wrong")):
            with TemporaryDirectory() as directory:
                run, configuration_hash = training_run(directory)
                state_path = run / "checkpoint_1024.json"
                state = evaluation.read_json(state_path)
                mutate(state)
                evaluation.write_json(state_path, state)
                with self.assertRaisesRegex(RuntimeError, "state hash"):
                    evaluation.resolve_checkpoints(run, configuration_hash)
                ledger = evaluation.read_json(run / "ledger.json")
                ledger["latest_checkpoint"]["state_sha256"] = evaluation.file_sha(state_path)
                evaluation.write_json(run / "ledger.json", ledger)
                with self.assertRaises(RuntimeError):
                    evaluation.resolve_checkpoints(run, configuration_hash)

    def test_ledger_change_during_resolution_cannot_freeze_an_inconsistent_commit(self):
        with TemporaryDirectory() as directory:
            run, configuration_hash = training_run(directory)
            original_read = evaluation.read_json
            def read_and_change(path):
                value = original_read(path)
                if Path(path).name == "ledger.json":
                    evaluation.write_json(path, dict(value, latest_checkpoint=None))
                return value
            with patch.object(evaluation, "read_json", side_effect=read_and_change), \
                    self.assertRaisesRegex(RuntimeError, "ledger changed during resolution"):
                evaluation.resolve_checkpoints(run, configuration_hash)

    def test_no_updated_checkpoint_emits_abort_report_without_constructing_workers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run, _ = training_run(root)
            evaluation.write_json(run / "ledger.json", {"cap": 1024, "decisions_consumed": 0, "latest_checkpoint": None})
            with patch.object(evaluation, "ROOT", root), \
                    patch.object(evaluation, "source_hashes", return_value={"src/native.py": "frozen"}), \
                    patch.object(evaluation, "ProcessPoolExecutor") as pool, patch("builtins.print"):
                self.assertEqual(evaluation.main(["--allow-partial"]), 1)
                pool.assert_not_called()
            report = evaluation.read_json(root / "outputs/stage6b-ppo-evaluation/report.json")
            self.assertFalse(report["complete"])
            self.assertEqual(report["sample_count"], 0)
            self.assertEqual(report["status"], "PREFLIGHT_FAILED")
            self.assertIn("No committed updated", report["errors"][0]["error"])

    def test_partial_cli_keeps_four_policies_and_visibly_labels_early_stop(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            training_run(root, n=128)
            def collect(frozen, pending, output, records):
                self.assertEqual(len(pending), 72)
                for policy, index, seed in pending:
                    value = record(policy, index, seed)
                    value["identity"] = evaluation.episode_identity(frozen, policy, index, seed)
                    value["checkpoint_loaded_timesteps"] = frozen["checkpoints"].get(policy, {}).get("decisions")
                    value["payload_sha256"] = evaluation.value_sha({k: v for k, v in value.items() if k != "payload_sha256"})
                    records.append(value)
                return [], None
            versions = {"dependencies": {"sb3-contrib": "synthetic", "psutil": "synthetic"}}
            with patch.object(evaluation, "ROOT", root), \
                    patch.object(evaluation, "source_hashes", return_value={"src/native.py": "frozen"}), \
                    patch.object(evaluation, "dependency_versions", return_value=versions), \
                    patch.object(evaluation, "collect_episodes", side_effect=collect), patch("builtins.print"):
                self.assertEqual(evaluation.main([]), 1)
                self.assertEqual(evaluation.main(["--allow-partial"]), 0)
            output = root / "outputs/stage6b-ppo-evaluation"
            report = evaluation.read_json(output / "report.json")
            self.assertTrue(report["complete"] and report["partial_evaluation"])
            self.assertEqual(report["trained_decisions"], 128)
            self.assertEqual(set(r["identity"]["policy"] for r in report["records"]), set(evaluation.POLICIES))
            self.assertIn("PARTIAL EARLY STOP", (output / "report.md").read_text())


class ResumeAndSummaryTests(unittest.TestCase):
    def test_resume_requires_exact_frozen_identity_and_complete_payload(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            value = record("trained")
            self.assertIsNone(evaluation.resume_episode(path, value["identity"]))
            evaluation.write_json(path, value, exclusive=True)
            self.assertEqual(evaluation.resume_episode(path, value["identity"]), value)
            for key, changed in (("seed", 7002), ("policy", "untrained"), ("case_index", 1),
                                 ("configuration_sha256", "new"), ("checkpoint_sha256", "new"),
                                 ("source_hashes", {"src/native.py": "changed"})):
                identity = dict(value["identity"], **{key: changed})
                with self.assertRaises(RuntimeError):
                    evaluation.resume_episode(path, identity)
            for mutate in (lambda r: r.update(complete=False), lambda r: r["episode"].update(evidence_valid=False),
                           lambda r: r["traces"].pop(), lambda r: r["episode"].update(reward=99)):
                invalid = copy.deepcopy(value)
                mutate(invalid)
                evaluation.write_json(path, invalid)
                with self.assertRaises(RuntimeError):
                    evaluation.resume_episode(path, value["identity"])

    def test_summary_counts_72_and_discloses_wide_uncertainty_and_deterministic_physics(self):
        records = [record(policy, index, seed, policy == "trained") for policy in evaluation.POLICIES
                   for index in range(9) for seed in (7001, 7002)]
        result = evaluation.summarize(records)
        self.assertTrue(result["complete"])
        self.assertEqual(result["sample_count"], 72)
        self.assertEqual(len(result["per_cell"]), 36)
        self.assertEqual(len(result["paired_baseline_comparisons"]), 54)
        self.assertEqual(len(result["initial_probability_changes"]), 18)
        self.assertFalse(result["convergence_claimed"])
        trained = next(c for c in result["per_cell"] if c["policy"] == "trained")
        self.assertEqual((trained["goals"], trained["n"]), (2, 2))
        self.assertLess(trained["wilson95"][0], .4)
        self.assertAlmostEqual(trained["means"]["com_gain_m"], .02)
        self.assertEqual(trained["mean_reward_terms"]["goal"], 2.)
        choice = next(c for c in result["capability_conditioned_choice_frequencies"] if c["policy"] == "trained")
        self.assertEqual(choice["first_action_frequencies"], {"RIGHT_HAND:reach_target": 1.})
        self.assertEqual(choice["all_decision_frequencies"]["WAIT"], .5)
        self.assertTrue(result["paired_baseline_comparisons"][0]["identical_action_trace"])
        self.assertEqual(result["paired_baseline_comparisons"][0]["goal_difference"], 1)
        self.assertAlmostEqual(result["initial_probability_changes"][0]["l1_difference"], .6)
        markdown = evaluation.report_markdown(result)
        self.assertIn("Wilson 95%", markdown)
        self.assertIn("not independent physical samples", markdown)
        self.assertIn("72/72", markdown)
        self.assertIn("No videos", markdown)

    def test_probability_comparison_requires_identical_physical_source_observation(self):
        untrained, trained = record("untrained"), record("trained")
        trained["initial_observation_sha256"] = "different-source"
        result = evaluation.summarize([untrained, trained])
        comparison = result["initial_probability_changes"][0]
        self.assertFalse(comparison["available"])
        self.assertIsNone(comparison["l1_difference"])
        self.assertFalse(result["complete"])

    def test_physical_control_abort_counts_do_not_imply_native_contact_failure_or_fall(self):
        value = record("trained")
        value["episode"].update(physical_failure=True, control_failure_classes={"SUPPORT_ADMISSION_FAILURE_NOT_NATIVE_RUPTURE": 1},
                                support_admission_failures=1)
        result = evaluation.summarize([value])
        cell = next(c for c in result["per_cell"] if c["policy"] == "trained" and c["n"])
        self.assertEqual(cell["means"]["physical_failure"], 1.)
        self.assertEqual(cell["means"]["large_fall"], 0.)
        self.assertEqual(cell["native_contact_failure_classes"], {})
        self.assertEqual(cell["control_failure_classes"], {"SUPPORT_ADMISSION_FAILURE_NOT_NATIVE_RUPTURE": 1})

    def test_duplicate_evidence_never_counts_as_replication_and_zero_samples_are_unavailable(self):
        with self.assertRaises(RuntimeError):
            evaluation.summarize([record("trained"), record("trained")])
        empty = evaluation.summarize([])
        self.assertFalse(empty["complete"])
        self.assertIsNone(empty["per_cell"][0]["wilson95"])
        self.assertIsNone(empty["per_cell"][0]["means"]["pelvis_gain_m"])
        self.assertIsNone(evaluation.wilson_interval(0, 0))
        with self.assertRaises(ValueError):
            evaluation.wilson_interval(3, 2)

    def test_strict_json_rejects_nan_infinity_and_overflow(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for value in ("NaN", "Infinity", "-Infinity", "1e999"):
                path.write_text('{"bad": ' + value + '}')
                with self.assertRaises(ValueError):
                    evaluation.read_json(path)

    def test_completed_resume_skips_environment_and_policy_construction(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "episodes").mkdir()
            value = record("trained")
            path = output / "episodes" / (evaluation.episode_key("trained", 0, 7001) + ".json")
            evaluation.write_json(path, value, exclusive=True)
            with patch.object(evaluation, "validate_freeze"), patch.object(evaluation, "PilotEnv") as env, \
                    patch.object(evaluation, "ActionPolicy") as actor:
                self.assertEqual(evaluation.evaluate_episode(manifest(), "trained", 0, 7001, output), value)
                env.assert_not_called()
                actor.assert_not_called()

    def test_default_cli_dispatches_72_spawn_jobs_writes_reports_and_resumes_without_jobs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run, _ = training_run(root)
            hashes = {"src/native.py": "frozen"}
            dispatched = []
            class SyntheticPool:
                def __init__(self, *, max_workers, mp_context, initializer, initargs):
                    if max_workers != 4 or mp_context.get_start_method() != "spawn":
                        raise AssertionError("Default evaluation must use four spawned workers")
                    if initializer is not evaluation.load_worker_checkpoints or initargs[0]["trained_decisions"] != 1024:
                        raise AssertionError("Archive counts must be checked in each child before native jobs")
                    self._processes = {}

                def shutdown(self, *, wait, cancel_futures):
                    if wait or not cancel_futures:
                        raise AssertionError("Executor shutdown must not wait indefinitely")

                def submit(self, function, frozen, policy, index, seed, output):
                    dispatched.append((policy, index, seed))
                    value = record(policy, index, seed)
                    value.update(identity=evaluation.episode_identity(frozen, policy, index, seed),
                        source={"reset_wall_time_s": .01}, checkpoint_load_wall_time_s=None,
                        checkpoint_cache_hit=False, wall_time_s=.02)
                    value["payload_sha256"] = evaluation.value_sha({k: v for k, v in value.items() if k != "payload_sha256"})
                    destination = Path(output) / "episodes" / (evaluation.episode_key(policy, index, seed) + ".json")
                    evaluation.write_json(destination, value, exclusive=True)
                    future = Future()
                    future.set_result(value)
                    return future
            versions = {"dependencies": {"sb3-contrib": "synthetic", "psutil": "synthetic"}, "device": "cpu", "torch_threads": 1}
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "source_hashes", return_value=hashes), \
                    patch.object(evaluation, "dependency_versions", return_value=versions), \
                    patch.object(evaluation, "ProcessPoolExecutor", SyntheticPool), patch("builtins.print"):
                self.assertEqual(evaluation.main([]), 0)
                self.assertEqual(len(dispatched), 72)
                output = root / "outputs/stage6b-ppo-evaluation"
                self.assertTrue(evaluation.read_json(output / "report.json")["complete"])
                self.assertTrue((output / "report.md").is_file())
                self.assertEqual(len(evaluation.read_json(output / "checkpoint_timings.json")), 72)
                inputs = evaluation.read_json(output / "run_inputs.json")
                self.assertEqual(inputs["checkpoints"]["trained"]["path"], str(run / "model_1024.zip"))
                self.assertEqual(inputs["trained_decisions"], 1024)
                self.assertFalse(inputs["partial_evaluation"])
                self.assertEqual(evaluation.main([]), 0)
                self.assertEqual(len(dispatched), 72)  # All exact records reused, no native jobs.

    def test_worker_native_exception_cannot_publish_a_completed_episode(self):
        class BrokenEnv:
            def __init__(self, **kwargs):
                self.closed = False

            def reset(self, **kwargs):
                raise RuntimeError("synthetic native failure")

            def close(self):
                self.closed = True
        env = BrokenEnv()
        with TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "episodes").mkdir()
            with patch.object(evaluation, "validate_freeze"), patch.object(evaluation, "PilotEnv", return_value=env), \
                    patch.object(evaluation.os, "chdir"), self.assertRaisesRegex(RuntimeError, "native failure"):
                evaluation.evaluate_episode(manifest(), "random", 0, 7001, output)
            self.assertTrue(env.closed)
            self.assertEqual(list((output / "episodes").iterdir()), [])


HAS_PPO = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("sb3_contrib") is not None


@unittest.skipUnless(HAS_PPO, "Optional PPO dependencies are installed separately by main")
class CheckpointPolicyTests(unittest.TestCase):
    def test_cpu_checkpoint_sampling_and_probability_pairing_without_training_or_native_work(self):
        import torch
        from sb3_contrib import MaskablePPO

        class TinyEnv(gym.Env):
            observation_space = gym.spaces.Dict({"action_mask": gym.spaces.MultiBinary(3),
                "observation_valid": gym.spaces.MultiBinary(1),
                "state": gym.spaces.Box(-1., 1., (2,), dtype=np.float32)})
            action_space = gym.spaces.Discrete(3)

            def reset(self, *, seed=None, options=None):
                return {"action_mask": np.array([1, 0, 1], dtype=np.int8),
                        "observation_valid": np.ones(1, dtype=np.int8), "state": np.zeros(2, dtype=np.float32)}, {}

        torch.set_num_threads(1)
        env = TinyEnv()
        observation, _ = env.reset()
        mask = observation["action_mask"].astype(bool)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.zip"
            model = MaskablePPO("MultiInputPolicy", env, n_steps=2, batch_size=2, seed=1, device="cpu")
            model.save(path)
            a = evaluation.ActionPolicy("untrained", path, expected_timesteps=0)
            b = evaluation.ActionPolicy("trained", path)
            with self.assertRaisesRegex(RuntimeError, "archive timesteps"):
                evaluation.ActionPolicy("trained", path, expected_timesteps=128)
            self.assertEqual(a.model.device.type, "cpu")
            self.assertEqual(b.worker_load_wall_time_s, a.load_wall_time_s)
            a.start_episode(7001)
            first = [a.act(observation, mask) for _ in range(20)]
            b.start_episode(7001)
            self.assertEqual(first, [b.act(observation, mask) for _ in range(20)])
            self.assertEqual(a.probabilities(observation, mask), b.probabilities(observation, mask))
            self.assertEqual(a.probabilities(observation, mask)[1], 0.)
            self.assertEqual(torch.get_num_threads(), 1)
        evaluation._MODELS.clear()


if __name__ == "__main__":
    unittest.main()
