"""Fast synthetic evaluation tests. No native episodes, baselines, or PPO learn.

Run: .venv/bin/python -m unittest tests.test_profile_evaluation -v
"""
import copy
from concurrent.futures import Future
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import evaluate_profile_learning as evaluation


def observation():
    obs = {k: np.zeros(shape, dtype=np.int8 if k in evaluation.BINARY_KEYS else np.float32)
           for k, shape in evaluation.SHAPES.items()}
    obs["action_mask"][[5, 13, 25, 35, 36]] = 1
    obs["observation_valid"][:] = 1
    return obs, obs["action_mask"].astype(bool)


def common_manifest():
    return {"kind": "SYNTHETIC_COMMON", "cases": [c.name for c in evaluation.CASES],
            "policies": list(evaluation.POLICIES), "seeds": list(evaluation.SEEDS), "workers": 4,
            "requested_episodes": 216, "monitor_limits": dict(evaluation.MONITOR_LIMITS),
            "known_checkpoints": {"bc": {"sha256": "synthetic-bc", "decisions": 0,
                                         "dataset_sha256": "synthetic-data", "initial_sha256": "synthetic-initial"},
                                  "scratch": {"sha256": "synthetic-scratch", "decisions": 1024}},
            "dataset": {"sha256": "synthetic-data"}, "files_sha256": {}, "source_hashes": {}}


def arm_manifest(common, policy, n=256):
    checkpoint = None if policy not in evaluation.CHECKPOINT_POLICIES else {
        "sha256": "synthetic-" + policy, "decisions": {"bc": 0, "scratch": 1024}.get(policy, n)}
    return {"kind": "SYNTHETIC_ARM", "policy": policy, "common_manifest_sha256": evaluation.value_sha(common),
            "checkpoint": checkpoint, "files_sha256": {}, "interpretation": "SYNTHETIC ONLY",
            "planned_new_ppo_decisions": 256 if policy == "bc_ppo" else None,
            "actual_new_ppo_decisions": n if policy == "bc_ppo" else None,
            "partial_early_stop": policy == "bc_ppo" and n < 256}


def record(common, arm, index=0, seed=8201, goal=False):
    obs, mask = observation()
    raw, mask = evaluation.actor_snapshot(obs, mask)
    episode = {"evidence_valid": True, "goal_reached": goal, "physical_failure": False, "large_fall": False,
               "outcome": "GOAL" if goal else "LOCAL_REFERENCE_REJECTION_NOT_FALL", "reward": 2. if goal else -1.,
               "pelvis_gain_m": .1 if goal else .01, "com_gain_m": .08 if goal else .005,
               "native_duration_s": 2., "native_intervals": 1000, "source_native_intervals": 1000,
               "action_count": 1, "action_labels": ["RIGHT_HAND:reach_target"], "first_action": "RIGHT_HAND:reach_target",
               "rejections": 0, "invalid_actions": 0, "contact_invalid_decisions": 0,
               "support_admission_failures": 0, "native_contact_failure_classes": {}, "control_failure_classes": {}}
    trace = {"observation": raw, "mask": mask, "observation_sha256": evaluation.value_sha(raw),
             "action_index": 13, "action_label": episode["first_action"], "terminated": True, "truncated": False,
             "masked_probabilities": None, "post_execution": {"terminal_phase": None, "phase_available": False},
             "status": "SUCCESS", "reason": "synthetic", "physical_failure": False, "large_fall": False,
             "contact_invalid": False, "outcome": episode["outcome"]}
    result = {"identity": evaluation.episode_identity(common, arm, index, seed), "complete": True,
              "checkpoint_loaded_timesteps": arm["checkpoint"]["decisions"] if arm["checkpoint"] else None,
              "initial_observation": raw, "initial_observation_sha256": evaluation.value_sha(raw),
              "initial_masked_probabilities": None, "episode": episode, "traces": [trace]}
    result["payload_sha256"] = evaluation.value_sha(result)
    return result


def seal(record):
    record.pop("payload_sha256", None)
    record["payload_sha256"] = evaluation.value_sha(record)
    return record


def ppo_fixture(root, n=256):
    run = root / "outputs/profile-learning-ppo"
    run.mkdir(parents=True, exist_ok=True)
    common = common_manifest()
    evaluation.write_json(run / "manifest.json", {"kind": "PROFILE_BC_INITIALIZED_MASKABLE_PPO",
        "planned_decisions": 256, "authorized_max_decisions": 1024,
        "bc_warmstart": {"sha256": common["known_checkpoints"]["bc"]["sha256"]},
        "frozen": {"dataset": common["dataset"], "core_hashes": {}, "integration_hashes": {}, "file_hashes": {},
                   "dependencies": {name: evaluation.metadata.version(name) for name in
                                    {*evaluation.old.dependency_versions()["dependencies"], "matplotlib", "cloudpickle"}},
                   "python": sys.version,
                   "config": {"max_wall_hours": 12, "max_rss_gib": 8}}})
    (run / f"model_{n}.zip").write_bytes(f"synthetic updated model {n}".encode())
    evaluation.write_json(run / f"checkpoint_{n}.json", {"updated": True, "decisions": n,
        "model_num_timesteps": n, "manifest_sha256": evaluation.file_sha(run / "manifest.json"),
        "model": f"model_{n}.zip", "model_sha256": evaluation.file_sha(run / f"model_{n}.zip"),
        "native_state_saved": False, "decisions_completed": n,
        "metrics": {"decisions": n, "numeric_checks_passed": True, "optimizer_steps": 6,
                    "mask_decisions_checked": 128, "degradation_stop": n == 128}})
    ledger = {"cap": 1024, "decisions_consumed": n, "decisions_acknowledged": n, "decisions_completed": n,
        "pending": None, "interrupted_batches": [],
        "latest_checkpoint": {"decisions": n, "state": f"checkpoint_{n}.json",
                              "state_sha256": evaluation.file_sha(run / f"checkpoint_{n}.json")}}
    evaluation.write_json(run / "ledger.json", ledger)
    reason = "anchor NLL increased by more than 0.15 nats" if n == 128 else None
    evaluation.write_json(run / "report.json", {
        "status": "STOP_DEGRADATION" if n == 128 else "PLANNED_LIMIT_REACHED", "error": None,
        "degradation_reason": reason, "planned_decisions": 256, "authorized_max_decisions": 1024,
        "ledger": ledger, "latest_checkpoint": ledger["latest_checkpoint"],
        "telemetry": {"actual_completed_decisions": n, "partial_jsonl_lines": 0},
        "resources": {"wall_s": 1., "peak_rss_bytes": 1024, "cpu_user_s": 0., "cpu_system_s": 0.,
                      "failure": None, "persistence_error": None},
        "bc_warmstart": {"bc_model_sha256": "synthetic-bc", "dataset_sha256": "synthetic-data"},
        "resume_permitted": False, "retry": False})
    if n == 128:
        evaluation.write_json(run / "degradation_stop.json", {"status": "STOP_DEGRADATION", "reason": reason,
                                                             "numerical_corruption": False, "retry": False})
    (run / "model_latest.zip").write_bytes(b"untrusted stale mirror")
    return run, common


def synthetic_updated_model(n):
    """Simulated archive counters/Adam state, NOT a PPO update or native run."""
    from tests.test_profile_bc import synthetic_model
    import torch
    model = synthetic_model()
    model.num_timesteps, model._n_updates = n, 3
    model.bc_status = evaluation.PPO_STATUS
    model.bc_metadata = {"status": evaluation.PPO_STATUS, "bc_model_sha256": "synthetic-bc",
                         "dataset_sha256": "synthetic-data", "initial_sha256": "synthetic-initial",
                         "ppo_num_timesteps": n}
    parameter = next(model.policy.parameters())
    model.policy.optimizer.state[parameter] = {"step": torch.tensor(1.), "exp_avg": torch.zeros_like(parameter),
                                               "exp_avg_sq": torch.zeros_like(parameter)}
    with torch.no_grad():
        model.policy.action_net.bias[13] += .01
    checkpoint = {"status": evaluation.PPO_STATUS, "decisions": n, "bc_model_sha256": "synthetic-bc",
                  "dataset_sha256": "synthetic-data", "initial_sha256": "synthetic-initial"}
    return model, checkpoint


class PolicyTests(unittest.TestCase):
    def test_import_sets_thread_limits_without_torch_or_native_construction(self):
        code = ("import sys; from scripts import evaluate_profile_learning as e; "
                "assert 'torch' not in sys.modules; assert 'sb3_contrib' not in sys.modules; "
                "assert all(e.os.environ[n] == '1' for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')); "
                "assert e.POLICIES == ('reference','expert','random','scratch','bc','bc_ppo')")
        result = subprocess.run([sys.executable, "-c", code], cwd=evaluation.ROOT,
                                env={**os.environ, "OPENBLAS_NUM_THREADS": "8"}, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_routes_are_external_and_strong_ties_canonical_a(self):
        obs, mask = observation()
        env = SimpleNamespace(wait_action=36, action_index=lambda limb, target: {
            ("RIGHT_HAND", "reach_target"): 13, ("LEFT_HAND", "left_reach_target"): 5,
            ("LEFT_FOOT", "foot_target"): 25, ("RIGHT_FOOT", "right_foot_target"): 35}[(limb.value, target)])
        from scripts.build_profile_demos import ROUTES
        self.assertEqual(evaluation.ROUTE_B, ROUTES["B"])
        self.assertEqual(evaluation.ROUTE_B, (("LEFT_HAND", "left_reach_target"),
                                             ("RIGHT_FOOT", "right_foot_target"), ("RIGHT_HAND", "reach_target")))
        for index in range(9):
            route = evaluation.expert_route(index)
            self.assertEqual(route, evaluation.ROUTE_B if index in (4, 7) else evaluation.ROUTE_A)
            expert = evaluation.ProfileActionPolicy("expert", route=route)
            reference = evaluation.ProfileActionPolicy("reference")
            self.assertEqual([reference.act(obs, mask, env=env, decision=d) for d in range(4)], [13, 25, 5, 36])
            self.assertEqual([expert.act(obs, mask, env=env, decision=d) for d in range(4)],
                             [5, 35, 13, 36] if index in (4, 7) else [13, 25, 5, 36])
            self.assertIsNone(expert.loaded_timesteps)
            self.assertIsNone(expert.probabilities(obs, mask))
        wrong = evaluation.ProfileActionPolicy("expert", route=(("LEFT_HAND", "left_reach_target"),
            ("LEFT_FOOT", "foot_target"), ("RIGHT_HAND", "reach_target")))
        with self.assertRaisesRegex(RuntimeError, "externally preregistered route"):
            wrong.act(obs, mask, env=env, decision=1)

    def test_random_uniform_structural_reproducible_no_probability_rng_consumption(self):
        obs, mask = observation()
        actor = evaluation.ProfileActionPolicy("random")
        actor.start_episode(8201)
        first = [actor.act(obs, mask) for _ in range(1000)]
        actor.start_episode(8201)
        for _ in range(10):
            self.assertEqual(actor.probabilities(obs, mask)[13], .2)
        self.assertEqual(first, [actor.act(obs, mask) for _ in range(1000)])
        self.assertEqual(set(first), {5, 13, 25, 35, 36})
        self.assertTrue(all(140 < first.count(a) < 260 for a in set(first)))

    def test_actor_rejects_metadata_future_labels_terminal_and_changed_schema(self):
        actor = evaluation.ProfileActionPolicy("random")
        actor.start_episode(8201)
        for kind in ("metadata", "future", "terminal", "nonfinite", "dtype", "mask"):
            obs, mask = observation()
            if kind in ("metadata", "future"):
                obs[kind] = np.ones(1)
            elif kind == "terminal":
                mask[:] = False
                obs["action_mask"][:] = 0
            elif kind == "nonfinite":
                obs["qpos"][0] = np.nan
            elif kind == "dtype":
                obs["profile"] = obs["profile"].astype(np.float64)
            else:
                mask[0] = True
            with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                actor.act(obs, mask)

    def test_checkpoint_alias_stochastic_predict_and_actual_timesteps(self):
        obs, mask = observation()
        for policy, n in (("scratch", 1024), ("bc_ppo", 256), ("bc_ppo", 128)):
            class Model:
                num_timesteps = n
                def predict(self, observation, *, deterministic, action_masks):
                    self.inputs = (observation, deterministic, action_masks)
                    return np.array(13), None
            model, checkpoint = synthetic_updated_model(n) if policy == "bc_ppo" else (Model(), {"decisions": n})
            actor = evaluation.ProfileActionPolicy(policy, checkpoint, model=model)
            self.assertEqual(actor.kind, "trained")
            with patch.object(model, "predict", return_value=(np.array(13), None)) as predict:
                self.assertEqual(actor.act(obs, mask, env=object()), 13)
            self.assertIs(predict.call_args.args[0], obs)
            self.assertFalse(predict.call_args.kwargs["deterministic"])
            self.assertIs(predict.call_args.kwargs["action_masks"], mask)
            with self.assertRaisesRegex(RuntimeError, "timesteps"):
                evaluation.ProfileActionPolicy(policy, {"decisions": n + 1}, model=model)

    def test_bc_ppo_real_archive_internal_metadata_updates_and_optimizer_verified_without_learning(self):
        from scripts import train_profile_bc as bc
        for n in (128, 256):
            with self.subTest(n=n), TemporaryDirectory() as folder:
                model, checkpoint = synthetic_updated_model(n)
                path = Path(folder) / f"model_{n}.zip"
                model.save(path)
                checkpoint.update(path=str(path), sha256=evaluation.file_sha(path))
                before = bc.policy_hashes(model)
                with patch.object(type(model), "learn", side_effect=AssertionError("No PPO learn")):
                    actor = evaluation.ProfileActionPolicy("bc_ppo", checkpoint)
                self.assertEqual(actor.loaded_timesteps, n)
                self.assertEqual(actor.model.bc_metadata, model.bc_metadata)
                self.assertEqual(bc.policy_hashes(actor.model), before)
                self.assertTrue(actor.model.policy.optimizer.state)

    def test_bc_ppo_rejects_scratch_archive_and_modified_internal_metadata_or_learner_state(self):
        from tests.test_profile_bc import synthetic_model
        import torch
        for kind in ("scratch", "status", "metadata_status", "bc_model_sha256", "dataset_sha256", "initial_sha256",
                     "ppo_num_timesteps", "metadata_missing", "metadata_extra", "zero_updates", "bool_updates",
                     "optimizer", "nonfinite", "zero_steps", "512_steps"):
            with self.subTest(kind=kind), TemporaryDirectory() as folder:
                model, checkpoint = synthetic_updated_model(128)
                if kind == "scratch":
                    model = synthetic_model()
                    model.num_timesteps = 128  # Old generic actor accepts this count, but BC-PPO must not.
                elif kind == "status":
                    model.bc_status = evaluation.BC_STATUS
                elif kind == "metadata_status":
                    model.bc_metadata["status"] = evaluation.BC_STATUS
                elif kind in ("bc_model_sha256", "dataset_sha256", "initial_sha256"):
                    model.bc_metadata[kind] = "wrong"
                elif kind == "ppo_num_timesteps":
                    model.bc_metadata["ppo_num_timesteps"] = 256
                elif kind == "metadata_missing":
                    del model.bc_metadata["initial_sha256"]
                elif kind == "metadata_extra":
                    model.bc_metadata["teacher_action"] = 13
                elif kind == "zero_updates":
                    model._n_updates = 0
                elif kind == "bool_updates":
                    model._n_updates = True
                elif kind == "optimizer":
                    model.policy.optimizer.state.clear()
                elif kind == "nonfinite":
                    with torch.no_grad():
                        model.policy.action_net.bias[0] = float("nan")
                else:
                    n = 0 if kind == "zero_steps" else 512
                    model.num_timesteps = checkpoint["decisions"] = model.bc_metadata["ppo_num_timesteps"] = n
                path = Path(folder) / "model.zip"
                model.save(path)
                checkpoint.update(path=str(path), sha256=evaluation.file_sha(path))
                if kind == "scratch":
                    generic = evaluation.old.ActionPolicy("trained", path, expected_timesteps=128)
                    self.assertEqual(generic.loaded_timesteps, 128)
                with self.assertRaises((RuntimeError, ValueError)):
                    evaluation.ProfileActionPolicy("bc_ppo", checkpoint)

    def test_real_synthetic_bc_archive_zero_steps_and_distribution_does_not_sample(self):
        from tests.test_profile_bc import synthetic_model
        from scripts import train_profile_bc as bc
        model = synthetic_model()
        model.bc_status = evaluation.BC_STATUS
        model.bc_metadata = {"dataset_sha256": "synthetic", "initial_sha256": "initial"}
        hashes = bc.policy_hashes(model)
        checkpoint = {"decisions": 0, "actor_sha256": hashes["actor_sha256"],
                      "critic_sha256": hashes["critic_sha256"], "dataset_sha256": "synthetic", "initial_sha256": "initial"}
        obs, mask = observation()
        actor = evaluation.ProfileActionPolicy("bc", checkpoint, model=model)
        with patch.object(model, "learn", side_effect=AssertionError("No learning")):
            actor.start_episode(8201)
            first = actor.act(obs, mask)
            actor.start_episode(8201)
            p = actor.probabilities(obs, mask)
            self.assertEqual(first, actor.act(obs, mask))
        self.assertAlmostEqual(sum(p), 1., places=6)
        self.assertTrue(all(p[i] == 0 for i in np.flatnonzero(~mask)))
        self.assertEqual(actor.loaded_timesteps, 0)
        self.assertEqual(hashes, bc.policy_hashes(model))
        model.bc_status = "random initialization"
        with self.assertRaisesRegex(RuntimeError, "zero-PPO"):
            evaluation.ProfileActionPolicy("bc", checkpoint, model=model)


class FreezeAndResumeTests(unittest.TestCase):
    def test_common_real_artifacts_read_only_no_future_ppo_dependency_or_torch(self):
        # Existing frozen producer evidence is read, never a native source rerun.
        with patch.object(evaluation, "PilotEnv", side_effect=AssertionError("No native")), \
                patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("No pool")):
            common = evaluation.build_common_manifest()
        self.assertEqual(common["requested_episodes"], 216)
        self.assertEqual(common["known_checkpoints"]["bc"]["decisions"], 0)
        self.assertEqual(common["known_checkpoints"]["scratch"]["decisions"], 1024)
        self.assertFalse(any("profile-learning-ppo" in p for p in common["files_sha256"]))
        self.assertTrue(common["known_checkpoints"]["bc"]["different_from_random_initialization"])
        self.assertEqual(common["policies"], list(evaluation.POLICIES))
        self.assertEqual(common["expert_route_b"][1], ["RIGHT_FOOT", "right_foot_target"])

    def test_authoritative_immutable_256_or_explicit_128_early_stop_not_latest_mirror(self):
        for n in (128, 256):
            with self.subTest(n=n), TemporaryDirectory() as folder:
                root = Path(folder)
                run, common = ppo_fixture(root, n)
                with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "validate_freeze"):
                    arm = evaluation.build_policy_manifest(common, "bc_ppo")
                self.assertEqual(arm["checkpoint"]["path"], str(run / f"model_{n}.zip"))
                self.assertEqual(arm["actual_new_ppo_decisions"], n)
                self.assertEqual(arm["planned_new_ppo_decisions"], 256)
                self.assertEqual(arm["partial_early_stop"], n < 256)
                self.assertEqual(arm["finalized_run"]["status"], "STOP_DEGRADATION" if n == 128 else "PLANNED_LIMIT_REACHED")
                self.assertEqual(arm["finalized_run"]["report_sha256"], evaluation.file_sha(run / "report.json"))
                self.assertIn(str(run / "ledger.json"), arm["files_sha256"])
                self.assertIn(str(run / "report.json"), arm["files_sha256"])
                if n == 128:
                    self.assertEqual(arm["finalized_run"]["degradation_marker_sha256"], evaluation.file_sha(run / "degradation_stop.json"))
                    self.assertIn(str(run / "degradation_stop.json"), arm["files_sha256"])
                evaluation.check_files(arm["files_sha256"])
                (run / f"model_{n}.zip").write_bytes(b"changed")
                with self.assertRaisesRegex(RuntimeError, "Frozen input changed"):
                    evaluation.check_files(arm["files_sha256"])

    def test_ledger_missing_stale_state_wrong_count_or_warmstart_fail_closed(self):
        for kind in ("missing", "hash", "count", "zero", "warmstart", "symlink"):
            with self.subTest(kind=kind), TemporaryDirectory() as folder:
                root = Path(folder)
                run, common = ppo_fixture(root)
                ledger = evaluation.read_json(run / "ledger.json")
                if kind == "missing":
                    ledger["latest_checkpoint"] = None
                elif kind == "hash":
                    ledger["latest_checkpoint"]["state_sha256"] = "stale"
                elif kind == "count":
                    ledger["latest_checkpoint"]["decisions"] = 1024
                elif kind == "zero":
                    ledger["latest_checkpoint"]["decisions"] = 0
                elif kind == "warmstart":
                    config = evaluation.read_json(run / "manifest.json")
                    config["bc_warmstart"]["sha256"] = "wrong"
                    evaluation.write_json(run / "manifest.json", config)
                    state = evaluation.read_json(run / "checkpoint_256.json")
                    state["manifest_sha256"] = evaluation.file_sha(run / "manifest.json")
                    evaluation.write_json(run / "checkpoint_256.json", state)
                    ledger["latest_checkpoint"]["state_sha256"] = evaluation.file_sha(run / "checkpoint_256.json")
                else:
                    (run / "model_256.zip").unlink()
                    (run / "model_256.zip").symlink_to(run / "model_latest.zip")
                evaluation.write_json(run / "ledger.json", ledger)
                with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "validate_freeze"):
                    with self.assertRaises(RuntimeError):
                        evaluation.build_policy_manifest(common, "bc_ppo")

    def test_finalized_selection_rejects_running_failed_latched_uncertain_or_mismatched_report(self):
        cases = ("running128", "running256", "missing_report", "pending132", "pending256", "consumed512",
                 "acknowledged", "completed", "interrupted", "failed128", "failed256", "latched128", "latched256",
                 "dangling_latch", "error", "missing_error", "report_safety_stop", "report_ledger", "report_latest",
                 "telemetry", "partial_jsonl", "resume", "retry", "final_degradation", "planned128",
                 "missing_marker", "marker_reason", "marker_status", "marker_corruption", "marker_retry",
                 "manifest_hash", "state_completed", "numeric_checks", "optimizer_steps", "degradation_checks",
                 "dependency", "missing_dependency", "python", "source", "upstream", "warmstart",
                 "wall", "rss", "resource_failure", "resource_persistence")
        early_cases = {"running128", "pending132", "failed128", "latched128", "planned128", "missing_marker",
                       "marker_reason", "marker_status", "marker_corruption", "marker_retry"}
        for kind in cases:
            with self.subTest(kind=kind), TemporaryDirectory() as folder:
                root = Path(folder)
                n = 128 if kind in early_cases else 256
                run, common = ppo_fixture(root, n)
                ledger, report, config, state = (evaluation.read_json(run / name) for name in
                    ("ledger.json", "report.json", "manifest.json", f"checkpoint_{n}.json"))
                if kind.startswith("running"):
                    report["status"] = "RUNNING"
                elif kind.startswith("failed"):
                    report["status"] = "FAILED_CLOSED"
                elif kind.startswith("latched"):
                    evaluation.write_json(run / "safety_stop.json", {"status": "FAILED_CLOSED", "error": "latched"})
                elif kind == "dangling_latch":
                    (run / "safety_stop.json").symlink_to(run / "nonexistent.json")
                elif kind.startswith("pending"):
                    ledger["pending"] = {"count": 4, "end": 132 if n == 128 else 256}
                    if n == 128:
                        ledger["decisions_consumed"] = 132
                elif kind == "consumed512":
                    for key in ("decisions_consumed", "decisions_acknowledged", "decisions_completed"):
                        ledger[key] = 512
                elif kind in ("acknowledged", "completed"):
                    ledger[f"decisions_{kind}"] -= 4
                elif kind == "interrupted":
                    ledger["interrupted_batches"] = [{"count": 4, "end": n}]
                elif kind == "error":
                    report["error"] = "cleanup failed"
                elif kind == "missing_error":
                    del report["error"]
                elif kind == "report_safety_stop":
                    report["safety_stop"] = {"error": "stopped"}
                elif kind == "telemetry":
                    report["telemetry"]["actual_completed_decisions"] -= 4
                elif kind == "partial_jsonl":
                    report["telemetry"]["partial_jsonl_lines"] = 1
                elif kind in ("resume", "retry"):
                    report["resume_permitted" if kind == "resume" else kind] = True
                elif kind == "final_degradation":
                    report["degradation_reason"] = "unplanned stop"
                elif kind == "planned128":
                    report["status"] = "PLANNED_LIMIT_REACHED"
                elif kind.startswith("marker_"):
                    marker = evaluation.read_json(run / "degradation_stop.json")
                    key = {"marker_reason": "reason", "marker_status": "status", "marker_corruption": "numerical_corruption",
                           "marker_retry": "retry"}[kind]
                    marker[key] = True if key in ("retry", "numerical_corruption") else "wrong"
                    evaluation.write_json(run / "degradation_stop.json", marker)
                elif kind == "manifest_hash":
                    state["manifest_sha256"] = "stale"
                elif kind == "state_completed":
                    state["decisions_completed"] -= 4
                elif kind in ("numeric_checks", "optimizer_steps", "degradation_checks"):
                    key = {"numeric_checks": "numeric_checks_passed", "optimizer_steps": "optimizer_steps",
                           "degradation_checks": "degradation_stop"}[kind]
                    state["metrics"][key] = 0 if key == "optimizer_steps" else key != "numeric_checks_passed"
                elif kind in ("dependency", "missing_dependency"):
                    if kind == "dependency":
                        config["frozen"]["dependencies"]["cloudpickle"] = "wrong"
                    else:
                        del config["frozen"]["dependencies"]["cloudpickle"]
                elif kind == "python":
                    config["frozen"]["python"] = "different Python"
                elif kind == "source":
                    (root / "source.py").write_text("synthetic source")
                    config["frozen"]["integration_hashes"] = {"source.py": "stale"}
                elif kind == "upstream":
                    (root / "upstream.json").write_text("synthetic upstream")
                    config["frozen"]["file_hashes"] = {str(root / "upstream.json"): "stale"}
                elif kind == "warmstart":
                    report["bc_warmstart"]["bc_model_sha256"] = "wrong"
                elif kind == "wall":
                    report["resources"]["wall_s"] = 12 * 3600.
                elif kind == "rss":
                    report["resources"]["peak_rss_bytes"] = 9 * 1024**3
                elif kind.startswith("resource_"):
                    report["resources"]["failure" if kind == "resource_failure" else "persistence_error"] = "failure"
                config_original = evaluation.read_json(run / "manifest.json")
                evaluation.write_json(run / "manifest.json", config)
                if config != config_original:
                    state["manifest_sha256"] = evaluation.file_sha(run / "manifest.json")
                evaluation.write_json(run / f"checkpoint_{n}.json", state)
                ledger["latest_checkpoint"]["state_sha256"] = evaluation.file_sha(run / f"checkpoint_{n}.json")
                evaluation.write_json(run / "ledger.json", ledger)
                report.update(ledger=copy.deepcopy(ledger), latest_checkpoint=copy.deepcopy(ledger["latest_checkpoint"]))
                if kind == "report_ledger":
                    report["ledger"]["decisions_consumed"] = 512
                elif kind == "report_latest":
                    report["latest_checkpoint"]["state_sha256"] = "stale"
                evaluation.write_json(run / "report.json", report)
                if kind == "missing_report":
                    (run / "report.json").unlink()
                elif kind == "missing_marker":
                    (run / "degradation_stop.json").unlink()
                with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "validate_freeze"):
                    with self.assertRaises(RuntimeError):
                        evaluation.build_policy_manifest(common, "bc_ppo")

    def test_finalized_report_ledger_marker_and_late_safety_latch_remain_frozen_on_resume(self):
        for name in ("report.json", "ledger.json", "degradation_stop.json", "safety_stop.json"):
            with self.subTest(name=name), TemporaryDirectory() as folder:
                root = Path(folder)
                run, common = ppo_fixture(root, 128)
                common["versions"] = evaluation.old.dependency_versions()
                with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "source_hashes", return_value={}):
                    arm = evaluation.build_policy_manifest(common, "bc_ppo")
                    evaluation.validate_freeze(common, [arm])
                    evaluation.write_json(run / name, {"modified_after_selection": True})
                    with self.assertRaisesRegex(RuntimeError, "Frozen input changed|Forbidden run stop marker"):
                        evaluation.validate_freeze(common, [arm])

    def test_identity_is_common_plus_own_arm_and_same_seed_for_every_policy(self):
        common = common_manifest()
        identities = [evaluation.episode_identity(common, arm_manifest(common, p), 4, 8201) for p in evaluation.POLICIES]
        self.assertEqual({i["action_seed"] for i in identities}, {8201 + 100003 * 4})
        self.assertEqual(len({i["policy_manifest_sha256"] for i in identities}), 6)
        self.assertEqual(len({i["common_manifest_sha256"] for i in identities}), 1)

    def test_resume_verifies_headers_payload_complete_and_preaction_evidence(self):
        common = common_manifest()
        arm = arm_manifest(common, "bc")
        original = record(common, arm)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "episode.json"
            evaluation.write_json(path, original)
            self.assertEqual(evaluation.resume_episode(path, original["identity"]), original)
            for kind in ("payload", "identity", "count", "terminal", "metadata", "mask", "observation_hash", "phase", "probabilities"):
                bad = copy.deepcopy(original)
                if kind == "payload":
                    bad["episode"]["reward"] += 1
                elif kind == "identity":
                    bad["identity"]["policy_manifest_sha256"] = "future checkpoint"
                elif kind == "count":
                    bad["checkpoint_loaded_timesteps"] = 1024
                elif kind == "terminal":
                    bad["traces"][-1]["terminated"] = False
                elif kind == "metadata":
                    bad["traces"][0]["observation"]["teacher_action"] = [13]
                elif kind == "mask":
                    bad["traces"][0]["mask"][13] = False
                elif kind == "observation_hash":
                    bad["traces"][0]["observation_sha256"] = "stale"
                elif kind == "phase":
                    del bad["traces"][0]["post_execution"]
                else:
                    bad["traces"][0]["masked_probabilities"] = [1.] * 37
                if kind != "payload":
                    seal(bad)
                evaluation.write_json(path, bad)
                with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                    evaluation.resume_episode(path, original["identity"])

    def test_completed_episode_resume_never_constructs_native_or_loads_policy(self):
        common = common_manifest()
        arm = arm_manifest(common, "bc")
        saved = record(common, arm)
        with TemporaryDirectory() as folder:
            (Path(folder) / "episodes").mkdir()
            evaluation.write_json(evaluation.episode_path(folder, "bc", 0, 8201), saved)
            with patch.object(evaluation, "validate_freeze"), patch.object(evaluation, "validate_headers"), \
                    patch.object(evaluation, "PilotEnv", side_effect=AssertionError("No native rerun")), \
                    patch.object(evaluation, "ProfileActionPolicy", side_effect=AssertionError("No model load")):
                self.assertEqual(evaluation.evaluate_episode(common, arm, 0, 8201, folder), saved)

    def test_cli_bc_then_reference_reuses_same_common_and_aggregates_all_available_arms(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "outputs").mkdir()
            common = common_manifest()
            calls = []
            def collect(common, arms, pending, output, records):
                calls.append(list(pending))
                for policy, index, seed in pending:
                    saved = record(common, arms[policy], index, seed)
                    evaluation.write_json(evaluation.episode_path(output, policy, index, seed), saved, exclusive=True)
                return [], {}
            output = root / "outputs/profile-learning-evaluation"
            with patch.object(evaluation, "ROOT", root), \
                    patch.object(evaluation, "build_common_manifest", return_value=common), \
                    patch.object(evaluation, "build_policy_manifest", side_effect=lambda c, p: arm_manifest(c, p)), \
                    patch.object(evaluation, "validate_freeze"), patch.object(evaluation, "collect_episodes", side_effect=collect):
                self.assertEqual(evaluation.main(["--policies", "bc", "--output", str(output)]), 0)
                initial = (output / "manifest.json").read_bytes()
                bc_manifest = (output / "policies/bc.json").read_bytes()
                bc_episode = evaluation.episode_path(output, "bc", 0, 8201).read_bytes()
                self.assertEqual(evaluation.main(["--policies", "bc", "--output", str(output)]), 0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(evaluation.main(["--policies", "reference", "--output", str(output)]), 0)
            report = evaluation.read_json(output / "report.json")
            self.assertEqual([len(c) for c in calls], [36, 36])
            self.assertEqual(report["sample_count"], 72)
            self.assertFalse(report["complete"])
            self.assertTrue(report["requested_complete"])
            self.assertEqual(report["complete_policies"], ["reference", "bc"])
            self.assertEqual(initial, (output / "manifest.json").read_bytes())
            self.assertEqual(bc_manifest, (output / "policies/bc.json").read_bytes())
            self.assertEqual(bc_episode, evaluation.episode_path(output, "bc", 0, 8201).read_bytes())

    def test_cli_refuses_old_outputs_and_changed_common_without_overwrite(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "outputs/custom"
            output.mkdir(parents=True)
            (output / "report.json").write_text("OLD EVIDENCE")
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "collect_episodes", side_effect=AssertionError("No jobs")):
                self.assertEqual(evaluation.main(["--policies", "bc", "--output", str(output)]), 1)
                self.assertEqual((output / "report.json").read_text(), "OLD EVIDENCE")
                for name in ("stage6b-ppo-evaluation", "profile-learning-bc", "profile-learning-ppo"):
                    with self.assertRaises(SystemExit):
                        evaluation.main(["--output", str(root / "outputs" / name)])


class TelemetryAndReportTests(unittest.TestCase):
    def test_postexecution_phase_uses_only_existing_selected_primitive_and_missing_is_none(self):
        base = SimpleNamespace(last_transfer={"primitive": "hand", "phases": ["PREFLIGHT", "REACH"],
                                             "terminal_observation": {"phase": "REACH", "status": "CONTROL_FAILURE"}})
        env = SimpleNamespace(env=SimpleNamespace(unwrapped=base))
        row = {"guard_failure": {"force_epoch": None}}
        result = evaluation.post_execution_metadata(env, row)
        self.assertEqual(result["terminal_phase"], "REACH")
        self.assertTrue(result["phase_available"])
        self.assertIsNone(result["native_guard_subset"]["force_epoch"])
        base.last_transfer = None
        missing = evaluation.post_execution_metadata(env, {})
        self.assertIsNone(missing["terminal_observation"])
        self.assertIsNone(missing["terminal_phase"])
        self.assertFalse(missing["phase_available"])
        self.assertIn("not collected", missing["phase_unavailable_reason"])

    def test_full_216_aggregation_and_four_sample_paired_uncertainty_no_adaptation_claim(self):
        common = common_manifest()
        arms = {p: arm_manifest(common, p, 128) for p in evaluation.POLICIES}
        records = [record(common, arms[p], i, s, goal=(p == "bc_ppo" and s in (8201, 8202)))
                   for p in evaluation.POLICIES for i in range(9) for s in evaluation.SEEDS]
        report = evaluation.summarize(records, common, arms)
        self.assertTrue(report["complete"])
        self.assertEqual(report["sample_count"], 216)
        self.assertEqual(len(report["paired_bc_ppo_minus_bc"]), 36)
        delta = report["paired_uncertainty"][0]
        self.assertEqual(delta["n_pairs"], 4)
        self.assertEqual(delta["bc_ppo_minus_bc"]["goal_reached"]["values"], [1., 1., 0., 0.])
        self.assertEqual(delta["bc_ppo_minus_bc"]["goal_reached"]["mean"], .5)
        self.assertGreater(delta["bc_ppo_minus_bc"]["goal_reached"]["standard_error"], 0)
        self.assertFalse(report["causal_adaptation_claimed"])
        report.update(requested_complete=True, errors=[])
        text = evaluation.report_markdown(report)
        self.assertIn("planned 256, actual 128; partial early stop: True", text)
        self.assertIn("NOT ESTABLISHED", text)
        self.assertIn("external attainability", text)
        self.assertEqual(len(report["per_cell"]), 54)
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            evaluation.summarize(records + [records[0]], common, arms)

    def test_physical_abort_not_false_fall_and_missing_phase_not_zero_measurement(self):
        common = common_manifest()
        arm = arm_manifest(common, "bc")
        saved = record(common, arm)
        saved["episode"].update(physical_failure=True, large_fall=False, support_admission_failures=1,
                                outcome="SUPPORT_ADMISSION_ABORT_NOT_MEASURED_FALL",
                                control_failure_classes={"SUPPORT_ADMISSION_FAILURE_NOT_NATIVE_RUPTURE": 1})
        saved["traces"][0].update(physical_failure=True, large_fall=False, status="CONTROL_FAILURE",
                                 reason="remaining-hand capacity", outcome=saved["episode"]["outcome"])
        cell = next(c for c in evaluation.summarize([saved], common, {"bc": arm})["per_cell"]
                    if c["policy"] == "bc" and c["case_index"] == 0)
        self.assertEqual(cell["means"]["physical_failure"], 1.)
        self.assertEqual(cell["means"]["large_fall"], 0.)
        self.assertEqual(cell["terminal_phase_counts"], {})
        self.assertEqual(cell["terminal_phase_unavailable_decisions"], 1)
        self.assertFalse(cell["physical_abort_status_reasons"][0]["measured_large_fall"])


class MonitoringTests(unittest.TestCase):
    def test_bounded_spawn_pool_rss_wall_task_freeze_failures_cleanup_owned_workers(self):
        from tests.test_ppo_pilot_evaluation import FakeProcess
        class Pool:
            instance = None
            def __init__(self, **kwargs):
                Pool.instance = self
                self.kwargs, self.jobs = kwargs, []
                self.worker = FakeProcess()
                self._processes = {self.worker.pid: self.worker}
            def submit(self, *args):
                self.jobs.append(args)
                future = Future()
                future.set_running_or_notify_cancel()
                return future
            def shutdown(self, **kwargs):
                self.shutdown_kwargs = kwargs
        for kind, elapsed, message in (("rss", 1., "8 GiB"), ("task", 1800., "Episode deadline"),
                                       ("wall", 8 * 3600., "eight-hour"), ("freeze", 1., "sources changed")):
            with self.subTest(kind=kind), TemporaryDirectory() as folder:
                clock = [0.]
                common = common_manifest()
                arms = {"bc": arm_manifest(common, "bc")}
                def poll(futures, **kwargs):
                    self.assertLessEqual(len(futures), 4)
                    clock[0] += elapsed
                    return set(), set(futures)
                def rss():
                    return {"rss_bytes": 9 * 1024**3 if kind == "rss" and clock[0] else 100, "live_pids": [42]}
                def freeze(*args):
                    if kind == "freeze" and clock[0]:
                        raise RuntimeError("Frozen sources changed")
                with patch.object(evaluation, "ProcessPoolExecutor", Pool), \
                        patch.object(evaluation, "validate_freeze", side_effect=freeze), \
                        patch.object(evaluation, "validate_headers"), \
                        patch.object(evaluation, "process_tree_rss", side_effect=rss), \
                        patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(evaluation, "wait", side_effect=poll):
                    errors, _ = evaluation.collect_episodes(common, arms, [("bc", i, 8201) for i in range(9)], folder, [])
                self.assertIn(message, errors[0]["error"])
                self.assertEqual(len(Pool.instance.jobs), 4)
                self.assertEqual(Pool.instance.kwargs["mp_context"].get_start_method(), "spawn")
                self.assertTrue(Pool.instance.worker.terminated and Pool.instance.worker.killed)
                self.assertEqual(Pool.instance.shutdown_kwargs, {"wait": False, "cancel_futures": True})

    def test_cumulative_budget_not_refunded_on_arm_resume(self):
        common = common_manifest()
        with TemporaryDirectory() as folder:
            evaluation.write_json(Path(folder) / "progress.json", {"common_manifest_sha256": evaluation.value_sha(common),
                "resources": {"cumulative_wall_time_s": 8 * 3600., "peak_rss_bytes": 100}})
            with patch.object(evaluation, "validate_freeze"), patch.object(evaluation, "validate_headers"), \
                    patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": 100}), \
                    patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("Must not dispatch")):
                errors, resources = evaluation.collect_episodes(common, {}, [("bc", 0, 8201)], folder, [])
            self.assertIn("eight-hour", errors[0]["error"])
            self.assertGreaterEqual(resources["cumulative_wall_time_s"], 8 * 3600.)


if __name__ == "__main__":
    unittest.main()
