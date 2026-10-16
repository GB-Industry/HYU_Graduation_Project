"""Fast synthetic guards only: no native reset, checkpoint loading or training.

PYTHONPATH=<active>/src:<active> PYTHONDONTWRITEBYTECODE=1 <baseline>/.venv/bin/python
    -m unittest tests.test_generalization_evaluation -v
"""
import copy
from concurrent.futures import Future
from contextlib import nullcontext
import io
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import evaluate_generalization as evaluation


def config():
    return {"cases": [{"id": f"heldout-{i}", "category": "synthetic", "profile": {"name": f"p{i}"},
                        "task": {"left_grip_quality": .8, "right_grip_quality": .9}} for i in range(8)],
            "seeds": list(evaluation.SEEDS), "workers": 4, "max_wall_s": 14400, "max_rss_gib": 8,
            "episode_timeout_s": 1800, "hypotheses": ["Synthetic preregistration only"],
            "cost_estimate": {"wall_s": 100, "not_authorization": True}}


def manifest(output="/unused"):
    return {"config": config(), "checkpoints": {name: {"sha256": f"synthetic-{name}", "decisions": n}
            for name, n in (("bc", 0), ("ppo", 256), ("scratch", 1024))}, "output_root": str(output),
            "files_sha256": {}, "absent_paths": [], "runtime": {},
            "active_source_root": str(evaluation.ACTIVE_SOURCE_ROOT), "artifact_root": str(evaluation.ARTIFACT_ROOT),
            "case_config_sha256": "synthetic-config"}


def observation():
    obs = {k: np.zeros(shape, dtype=np.int8 if k in evaluation.BINARY_KEYS else np.float32)
           for k, shape in evaluation.SHAPES.items()}
    obs["action_mask"][[5, 13, 25, 35, 36]] = 1
    obs["observation_valid"][:] = 1
    return obs, obs["action_mask"].astype(bool)


def quality(actions=0):
    return {"enabled": True, "available": True, "source": {"native_intervals": 1000, "duration_s": 2.,
            "fatigue_updates": 1000}, "actions": {"native_intervals": actions, "duration_s": actions * .002,
            "fatigue_updates": actions}, "denominator_scope": "Synthetic explicit counts, no naturalness"}


def source():
    return {"source_native_steps": 1000, "initial": {"contacts_valid": True, "contact_measurement_valid": True,
            "pelvis_world_m": [0., 0., 1.], "climber_com_world_m": [0., 0., 1.1]}}


def trace(*, terminal=True, goal=False, reject=False, abort=False, intervals=10):
    obs, mask = observation()
    before, saved_mask = evaluation.actor_snapshot(obs, mask)
    return {"observation": before, "mask": saved_mask, "observation_sha256": evaluation.value_sha(before),
        "action_index": 13, "action_label": "RIGHT_HAND:reach_target", "goal_reached": goal,
        "physical_failure": abort, "large_fall": False, "terminated": terminal, "truncated": False,
        "preexecution_rejection": reject, "invalid_action": False, "contact_invalid": False,
        "status": "CONTROL_FAILURE" if abort else "LOCAL_REFERENCE_REJECTION" if reject else "SUCCESS",
        "reason": "synthetic", "reward": 1., "pelvis_gain_m": .1, "com_gain_m": .08,
        "after": {"contacts_valid": True, "pelvis_world_m": [0., 0., 1.1], "climber_com_world_m": [0., 0., 1.18]},
        "native_intervals": intervals, "action_duration_s": intervals * .002,
        "policy_diagnostics": evaluation.probability_diagnostics(np.asarray(mask, dtype=float) / mask.sum(), mask),
        "quality": quality(intervals)}


def seal(record):
    record.pop("payload_sha256", None)
    record["payload_sha256"] = evaluation.value_sha(record)
    return record


def record(common, job, *, goal=False, abort=False, failed=False, source_valid=True):
    row = trace(goal=goal, abort=abort)
    episode = evaluation.finish_episode(source(), [row], {}, "synthetic_stop")
    saved = {"identity": evaluation.episode_identity(common, job), "complete": not failed,
        "error": "synthetic invalid" if failed else None, "source_valid": source_valid,
        "source": source() if source_valid else None, "source_quality": quality(), "quality": quality(10),
        "initial_observation": row["observation"], "traces": [row], "episode": episode,
        "checkpoint_loaded_timesteps": common["checkpoints"].get(job[0], {}).get("decisions"),
        "stop_reason": "native_terminal"}
    return seal(saved)


def ledger(common):
    return {"manifest_sha256": evaluation.value_sha(common), "wall_spent_s": 0., "wall_reserved_s": 0.,
            "peak_rss_bytes": 0, "dispatched": {}, "errors": []}


def checkpoint_fixture(n=256):
    state = {"updated": True, "native_state_saved": False, "exact_trajectory_resume": False,
        "model": f"model_{n}.zip", "model_sha256": "archive-sha", "manifest_sha256": "config-sha",
        "decisions": n, "decisions_completed": n, "model_num_timesteps": n,
        "metrics": {"decisions": n, "numeric_checks_passed": True, "mask_decisions_checked": 128,
                    "optimizer_steps": 6, "train/n_updates": 6 if n == 256 else 24, "degradation_stop": False}}
    run_ledger = {"cap": 1024, "latest_checkpoint": {"decisions": n, "state": f"checkpoint_{n}.json",
            "state_sha256": "state-sha"}, "pending": None, "interrupted_batches": [],
            "decisions_consumed": n, "decisions_acknowledged": n, "decisions_completed": n}
    return state, run_ledger


class DeclarationTests(unittest.TestCase):
    def test_job_matrix_exact_caps_and_stable_names(self):
        jobs = evaluation.job_matrix(config())
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(len(jobs), 144)
        self.assertEqual(len(evaluation.job_matrix(config(), "witnesses")), 16)
        self.assertEqual(len(evaluation.job_matrix(config(), "policies")), 128)
        self.assertEqual(sum(3 if j[0] in evaluation.REFERENCES else 12 for j in jobs), 1584)
        for i in range(8):
            self.assertEqual(sum(j[1] == i for j in jobs), 18)
            self.assertEqual([j for j in jobs if j[1] == i and j[0] == "route_A"], [("route_A", i, 9301)])
        self.assertEqual(evaluation.POLICIES, ("bc", "ppo", "scratch", "random"))

    def test_malformed_cases_limits_or_unsigned_shifted_seeds_fail_closed(self):
        for kind in ("seven", "duplicate", "extra", "empty", "profile", "seeds", "bool", "overflow", "negative",
                     "workers", "max_wall_s", "max_rss_gib", "episode_timeout_s", "nonfinite"):
            bad = config()
            if kind == "seven":
                bad["cases"].pop()
            elif kind == "duplicate":
                bad["cases"][7]["id"] = bad["cases"][0]["id"]
            elif kind == "extra":
                bad["cases"][0]["teacher_action"] = 13
            elif kind == "empty":
                bad["cases"][0]["id"] = " "
            elif kind == "profile":
                bad["cases"][0]["profile"] = "old-profile"
            elif kind in ("seeds", "bool", "overflow", "negative"):
                bad["seeds"][0] = {"seeds": 8201, "bool": True, "overflow": 2**32 - 7*100003, "negative": -1}[kind]
            elif kind == "nonfinite":
                bad["max_wall_s"] = float("nan")
            else:
                bad[kind] += 1
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                evaluation.validate_config(bad)

    def test_seed_pairing_every_arm_no_case_or_oracle_actor_metadata(self):
        common = manifest()
        for i in range(8):
            identities = [evaluation.episode_identity(common, (p, i, 9302)) for p in evaluation.POLICIES]
            self.assertEqual({d["action_seed"] for d in identities}, {9302 + 100003*i})
            self.assertEqual({d["checkpoint_decisions"] for d in identities}, {None, 0, 256, 1024})
        self.assertEqual(evaluation.ROUTES["route_A"][1], ("LEFT_FOOT", "foot_target"))
        self.assertEqual(evaluation.ROUTES["route_B"][1], ("RIGHT_FOOT", "right_foot_target"))

    def test_import_is_lazy_and_cpu_limits_precede_numerical_imports(self):
        code = ("import sys; from scripts import evaluate_generalization as e; "
                "assert not any(n in sys.modules for n in ('torch','sb3_contrib','mujoco','numpy')); "
                "assert all(e.os.environ[n]=='1' for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))")
        result = subprocess.run([str(evaluation.RUNTIME_PYTHON), "-c", code], cwd=evaluation.ACTIVE_SOURCE_ROOT,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "12"}, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_runtime_requires_historical_python_explicit_active_path_and_package_file(self):
        fake = SimpleNamespace(__file__=str(evaluation.ACTIVE_SOURCE_ROOT / "src/boulder_v1/__init__.py"))
        with patch.object(evaluation.importlib, "import_module", return_value=fake):
            runtime = evaluation.runtime_guard()
            self.assertEqual(runtime["package_file"], fake.__file__)
            with patch.dict(os.environ, {"PYTHONPATH": str(evaluation.ARTIFACT_ROOT / "src")}):
                with self.assertRaisesRegex(RuntimeError, "Explicit PYTHONPATH"):
                    evaluation.runtime_guard()
            fake.__file__ = str(evaluation.ARTIFACT_ROOT / "src/boulder_v1/__init__.py")
            with self.assertRaisesRegex(RuntimeError, "active/src"):
                evaluation.runtime_guard()
            with patch.object(evaluation.sys, "executable", "/usr/bin/python3"):
                with self.assertRaisesRegex(RuntimeError, "historical runtime"):
                    evaluation.runtime_guard()

    def test_paths_cannot_write_baseline_old_outputs_symlinks_or_escape(self):
        active, baseline = evaluation.ACTIVE_SOURCE_ROOT, evaluation.ARTIFACT_ROOT
        valid = evaluation.validate_paths(active, baseline, active / "configs/generalization_cases.json",
                                         active / "outputs/heldout-generalization")
        self.assertEqual(valid[-1].parent, active / "outputs")
        for output in (baseline / "outputs/new", active / "outputs", active / "outputs/profile-learning-bc",
                       active / "outputs/stage6-extra", active / "src/new", active / "outputs/a/../escape"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                evaluation.validate_paths(active, baseline, active / "configs/x.json", output)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "link").symlink_to(active, target_is_directory=True)
            with self.assertRaises(ValueError):
                evaluation.checked_path(root / "link/outputs/x")


class ProvenanceTests(unittest.TestCase):
    def test_manifest_freezes_entire_config_producers_tests_and_json_roundtrips_before_actors(self):
        from unittest.mock import Mock
        with TemporaryDirectory() as folder:
            active = Path(folder) / "active"
            baseline = Path(folder) / "baseline"
            active.mkdir()
            baseline.mkdir()
            (active / "scripts").mkdir()
            (active / "tests").mkdir()
            for name in ("scripts/evaluate_generalization.py", "scripts/evaluation_support.py",
                         "tests/test_generalization_evaluation.py", "tests/test_evaluation_support.py"):
                (active / name).write_text("synthetic producer or test\n")
            path = active / "config.json"
            evaluation.atomic_write(path, config())
            output = active / "outputs/heldout"
            output.mkdir(parents=True)
            parse_case = Mock(side_effect=lambda case: self.assertEqual(case["scope"], "held_out"))
            fake = SimpleNamespace(EvaluationCase=SimpleNamespace(from_dict=parse_case))
            with patch.dict(sys.modules, {"scripts.evaluation_support": fake}), \
                    patch.object(evaluation, "runtime_guard", return_value={"synthetic": "stack"}), \
                    patch.object(evaluation, "freeze_core", return_value={}), \
                    patch.object(evaluation, "freeze_artifacts", return_value=({}, [])), \
                    patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No model")):
                common = evaluation.build_manifest(path, baseline, active, output)
                self.assertEqual(common["case_config_sha256"], evaluation.file_sha(path))
                self.assertEqual(common["config"], config())
                self.assertEqual(parse_case.call_count, 8)
                self.assertEqual(len(common["producer_sha256"]), 4)
                evaluation.atomic_write(output / "manifest.json", common, exclusive=True)
                self.assertEqual(evaluation.read_json(output / "manifest.json"), common)
                evaluation.validate_freeze(common, header=True)
                (active / "scripts/evaluation_support.py").write_text("changed producer\n")
                with self.assertRaisesRegex(RuntimeError, "Frozen input changed"):
                    evaluation.validate_freeze(common)

    def test_authoritative_counts_flags_and_no_latest_alias(self):
        for n, policy in ((256, "ppo"), (1024, "scratch")):
            state, run_ledger = checkpoint_fixture(n)
            evaluation.validate_checkpoint_provenance(policy, n, "archive-sha", "config-sha", "state-sha", state, run_ledger)
            for target, key, value in (("ledger", "pending", {}), ("ledger", "decisions_consumed", n+4),
                    ("ledger", "decisions_completed", True), ("ledger", "interrupted_batches", [1]),
                    ("state", "updated", False), ("state", "native_state_saved", True),
                    ("state", "model", "model_latest.zip"), ("state", "model_num_timesteps", 0),
                    ("state", "model_sha256", "wrong"), ("state", "manifest_sha256", "stale")):
                bad_state, bad_ledger = copy.deepcopy(state), copy.deepcopy(run_ledger)
                (bad_state if target == "state" else bad_ledger)[key] = value
                with self.subTest(n=n, key=key), self.assertRaises(RuntimeError):
                    evaluation.validate_checkpoint_provenance(policy, n, "archive-sha", "config-sha", "state-sha", bad_state, bad_ledger)
            state["metrics"]["optimizer_steps"] = 0
            with self.assertRaisesRegex(RuntimeError, "optimizer"):
                evaluation.validate_checkpoint_provenance(policy, n, "archive-sha", "config-sha", "state-sha", state, run_ledger)

    def test_clean_finalized_ppo_report_required(self):
        _, run_ledger = checkpoint_fixture()
        configuration = {"kind": "PROFILE_BC_INITIALIZED_MASKABLE_PPO", "observation_schema": 2,
            "planned_decisions": 256, "authorized_max_decisions": 1024, "bc_warmstart": {"sha256": "bc"},
            "frozen": {"dataset": {"sha256": "data"}, "config": {"max_wall_hours": 12}}}
        report = {"status": "PLANNED_LIMIT_REACHED", "error": None, "ledger": run_ledger,
            "latest_checkpoint": run_ledger["latest_checkpoint"], "planned_decisions": 256, "authorized_max_decisions": 1024,
            "resume_permitted": False, "retry": False, "telemetry": {"actual_completed_decisions": 256, "partial_jsonl_lines": 0},
            "bc_warmstart": {"bc_model_sha256": "bc", "dataset_sha256": "data"},
            "resources": {"failure": None, "persistence_error": None, "wall_s": 100., "peak_rss_bytes": 1000,
                          "cpu_user_s": 0., "cpu_system_s": 0.}}
        evaluation.validate_finalized_ppo(configuration, run_ledger, report, "data", "bc")
        for kind in ("running", "error", "missing_error", "retry", "resume", "telemetry", "partial", "warmstart",
                     "degradation", "rss", "wall", "resource_failure"):
            bad = copy.deepcopy(report)
            if kind == "running":
                bad["status"] = "RUNNING"
            elif kind == "missing_error":
                del bad["error"]
            elif kind in ("error", "retry", "degradation", "resume"):
                bad[{"resume": "resume_permitted", "degradation": "degradation_reason"}.get(kind, kind)] = True
            elif kind in ("telemetry", "partial"):
                bad["telemetry"]["actual_completed_decisions" if kind == "telemetry" else "partial_jsonl_lines"] = 1
            elif kind == "warmstart":
                bad["bc_warmstart"]["bc_model_sha256"] = "wrong"
            else:
                bad["resources"][{"rss": "peak_rss_bytes", "wall": "wall_s", "resource_failure": "failure"}[kind]] = {
                    "rss": 9*1024**3, "wall": 12*3600., "resource_failure": "failed"}[kind]
            with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                evaluation.validate_finalized_ppo(configuration, run_ledger, bad, "data", "bc")

    def test_old_core_and_artifact_checksums_readonly_without_any_model_loading(self):
        files = {}
        core = evaluation.freeze_core(evaluation.ACTIVE_SOURCE_ROOT, evaluation.ARTIFACT_ROOT, files)
        self.assertEqual(len(core), 35)
        checkpoints, absent = evaluation.freeze_artifacts(evaluation.ARTIFACT_ROOT, evaluation.ACTIVE_SOURCE_ROOT, files, core)
        self.assertEqual({k: c["decisions"] for k, c in checkpoints.items()}, {"bc": 0, "ppo": 256, "scratch": 1024})
        self.assertEqual(len(absent), 2)
        self.assertTrue(all(str(evaluation.ARTIFACT_ROOT / "outputs") in c["path"] for c in checkpoints.values()))
        self.assertEqual(checkpoints["bc"]["actor_sha256"], "c2b97e77f7e91d384580001b6d1298e665621e53a615324459b3385e91f469fb")
        for path, sha in files.items():
            self.assertEqual(evaluation.file_sha(path), sha)

    def test_loaded_bc_and_ppo_metadata_optimizer_counts_and_hashes(self):
        hashes = {"actor_sha256": "actor", "critic_sha256": "critic"}
        for name, n in (("bc", 0), ("ppo", 256), ("scratch", 1024)):
            checkpoint = dict(decisions=n, updates=6 if name == "ppo" else 24, **hashes,
                dataset_sha256="data", initial_sha256="initial", bc_model_sha256="bc",
                status=evaluation.BC_STATUS if name == "bc" else evaluation.PPO_STATUS)
            model = SimpleNamespace(num_timesteps=n, _n_updates=0 if name == "bc" else checkpoint["updates"],
                policy=SimpleNamespace(optimizer=SimpleNamespace(state={} if name == "bc" else {"Adam": "populated"})))
            if name == "bc":
                model.bc_status = evaluation.BC_STATUS
                model.bc_metadata = {"status": model.bc_status, "dataset_sha256": "data", "initial_sha256": "initial",
                                     "new_ppo_initial_num_timesteps_expected": 0}
            elif name == "ppo":
                model.bc_status = evaluation.PPO_STATUS
                model.bc_metadata = {"status": model.bc_status, "dataset_sha256": "data", "initial_sha256": "initial",
                                     "bc_model_sha256": "bc", "ppo_num_timesteps": 256}
            evaluation.validate_loaded_model(name, model, checkpoint, hashes)
            model.num_timesteps += 1
            with self.assertRaisesRegex(RuntimeError, "timesteps"):
                evaluation.validate_loaded_model(name, model, checkpoint, hashes)
            model.num_timesteps = n
            model.policy.optimizer.state = {"wrong": 1} if name == "bc" else {}
            with self.assertRaisesRegex(RuntimeError, "optimizer"):
                evaluation.validate_loaded_model(name, model, checkpoint, hashes)
            if name == "bc":
                model.policy.optimizer.state = {}
                with self.assertRaisesRegex(RuntimeError, "actor hash"):
                    evaluation.validate_loaded_model(name, model, checkpoint, hashes | {"actor_sha256": "wrong"})


class ActorTests(unittest.TestCase):
    def test_original_inputs_only_stochastic_predict_and_deterministic_diagnostic(self):
        obs, mask = observation()
        probabilities = mask.astype(float)/mask.sum()
        tensor = SimpleNamespace(detach=lambda: tensor, cpu=lambda: tensor, numpy=lambda: probabilities)
        model = SimpleNamespace(policy=SimpleNamespace(obs_to_tensor=lambda actual: (actual, None),
            get_distribution=lambda actual, action_masks: SimpleNamespace(distribution=SimpleNamespace(probs=tensor))))
        from unittest.mock import Mock
        model.predict = Mock(return_value=(np.array(13), None))
        actor = evaluation.EvaluationPolicy("random")
        actor.model = model
        with patch.dict(sys.modules, {"torch": SimpleNamespace(no_grad=nullcontext)}):
            action, diagnostic = actor.act(obs, mask)
        self.assertEqual(action, 13)
        self.assertEqual(diagnostic["deterministic_action_index"], 5)
        self.assertIs(model.predict.call_args.args[0], obs)
        self.assertEqual(set(model.predict.call_args.kwargs), {"deterministic", "action_masks"})
        self.assertFalse(model.predict.call_args.kwargs["deterministic"])
        self.assertIs(model.predict.call_args.kwargs["action_masks"], mask)

    def test_archive_cache_uses_path_and_sha_and_revalidates_finite_parameters(self):
        from unittest.mock import Mock
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.bin"
            path.write_bytes(b"synthetic, never deserialized")
            hashes = {"actor_sha256": "actor", "critic_sha256": "critic"}
            checkpoint = dict(path=str(path), sha256=evaluation.file_sha(path), decisions=0,
                status=evaluation.BC_STATUS, dataset_sha256="data", initial_sha256="initial", **hashes)
            model = SimpleNamespace(num_timesteps=0, _n_updates=0, bc_status=evaluation.BC_STATUS,
                bc_metadata={"status": evaluation.BC_STATUS, "dataset_sha256": "data", "initial_sha256": "initial",
                             "new_ppo_initial_num_timesteps_expected": 0}, parameters=np.zeros(3),
                policy=SimpleNamespace(optimizer=SimpleNamespace(state={}), set_training_mode=lambda mode: None))
            load = Mock(return_value=model)
            def validate(candidate):
                if not np.isfinite(candidate.parameters).all():
                    raise ValueError("Nonfinite checkpoint parameters")
            modules = {"torch": SimpleNamespace(set_num_threads=lambda count: None),
                "sb3_contrib": SimpleNamespace(MaskablePPO=SimpleNamespace(load=load)),
                "scripts.train_profile_bc": SimpleNamespace(policy_hashes=lambda candidate: hashes, validate_policy=validate)}
            with patch.dict(sys.modules, modules), patch.dict(evaluation._MODELS, {}, clear=True):
                self.assertFalse(evaluation.EvaluationPolicy("bc", checkpoint).cache_hit)
                self.assertTrue(evaluation.EvaluationPolicy("bc", checkpoint).cache_hit)
                self.assertEqual(load.call_count, 1)
                path2 = Path(folder) / "same-bytes.bin"
                path2.write_bytes(path.read_bytes())
                evaluation.EvaluationPolicy("bc", checkpoint | {"path": str(path2)})
                self.assertEqual(load.call_count, 2)
                model.parameters[0] = np.nan
                with self.assertRaisesRegex(ValueError, "Nonfinite"):
                    evaluation.EvaluationPolicy("bc", checkpoint)
                path.write_bytes(b"different bytes")
                with self.assertRaisesRegex(RuntimeError, "Archive changed"):
                    evaluation.EvaluationPolicy("bc", checkpoint)
                model.parameters[0] = 0
                evaluation.EvaluationPolicy("bc", checkpoint | {"sha256": evaluation.file_sha(path)})
                self.assertEqual(load.call_count, 3)

    def test_random_uniform_seeded_and_diagnostics_do_not_consume_rng(self):
        obs, mask = observation()
        actor = evaluation.EvaluationPolicy("random")
        actor.start_episode(9301)
        first = [actor.act(obs, mask)[0] for _ in range(1000)]
        actor.start_episode(9301)
        for _ in range(10):
            diagnostic = evaluation.probability_diagnostics(actor.probabilities(obs, mask), mask)
        self.assertEqual(first, [actor.act(obs, mask)[0] for _ in range(1000)])
        self.assertAlmostEqual(diagnostic["entropy_nats"], np.log(5))
        self.assertEqual(diagnostic["deterministic_action_index"], 5)
        self.assertEqual(set(first), {5, 13, 25, 35, 36})
        self.assertTrue(all(140 < first.count(a) < 260 for a in set(first)))

    def test_terminal_empty_mask_oracle_dtype_and_nonfinite_inputs_never_act(self):
        actor = evaluation.EvaluationPolicy("random")
        actor.start_episode(9301)
        for kind in ("empty", "invalid", "mask", "teacher", "dtype", "nonfinite", "shape"):
            obs, mask = observation()
            if kind == "empty":
                obs["action_mask"][:] = 0
                mask[:] = False
            elif kind == "invalid":
                obs["observation_valid"][0] = 0
            elif kind == "mask":
                mask[13] = False
            elif kind == "teacher":
                obs["teacher_action"] = np.array([13])
            elif kind == "dtype":
                obs["profile"] = obs["profile"].astype(np.float64)
            elif kind == "shape":
                obs["qpos"] = np.zeros(31, dtype=np.float32)
            else:
                obs["qpos"][0] = np.nan
            with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                actor.act(obs, mask)

    def test_probabilities_zero_outside_mask_normalized_finite_entropy(self):
        _, mask = observation()
        for kind in ("masked", "negative", "nonfinite", "shape", "normalization"):
            p = mask.astype(float)/mask.sum()
            if kind == "masked":
                p[0], p[13] = .1, .1
            elif kind == "negative":
                p[13] = -.1
            elif kind == "nonfinite":
                p[13] = np.nan
            elif kind == "shape":
                p = p[:-1]
            else:
                p[13] = .4
            with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                evaluation.probability_diagnostics(p, mask)


class ResumeAndReportingTests(unittest.TestCase):
    def test_atomic_exclusive_manifest_and_checksum_verified_complete_and_failed_records(self):
        common, job = manifest(), ("bc", 0, 9301)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "episode.json"
            original = record(common, job)
            evaluation.atomic_write(path, original, exclusive=True)
            sha = evaluation.file_sha(path)
            self.assertEqual(evaluation.resume_episode(path, original["identity"], sha), original)
            with self.assertRaises(FileExistsError):
                evaluation.atomic_write(path, {}, exclusive=True)
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                evaluation.resume_episode(path, original["identity"], "stale")
            failed = record(common, job, failed=True)
            evaluation.atomic_write(path, failed)
            self.assertFalse(evaluation.resume_episode(path, original["identity"])["complete"])
            for kind in ("hash", "identity", "timesteps", "terminal", "mask", "oracle", "quality", "entropy"):
                bad = copy.deepcopy(original)
                if kind == "hash":
                    bad["episode"]["return"] += 1
                elif kind == "identity":
                    bad["identity"]["action_seed"] += 1
                elif kind == "timesteps":
                    bad["checkpoint_loaded_timesteps"] = 1024
                elif kind == "terminal":
                    bad["traces"][0]["terminated"] = False
                elif kind == "mask":
                    bad["traces"][0]["mask"][13] = False
                elif kind == "oracle":
                    bad["traces"][0]["observation"]["route"] = "A"
                elif kind == "quality":
                    bad["quality"]["actions"]["native_intervals"] = 1000
                else:
                    bad["traces"][0]["policy_diagnostics"]["entropy_nats"] = 0.
                if kind != "hash":
                    seal(bad)
                evaluation.atomic_write(path, bad)
                with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                    evaluation.resume_episode(path, original["identity"])

    def test_all_eight_candidates_no_failure_dropping_witness_subset_and_paired_uncertainty(self):
        common = manifest()
        records = [record(common, job, goal=job[0] == "ppo" and job[2] in (9301, 9302))
                   for job in evaluation.job_matrix(common["config"])]
        for r in records:
            policy, index = r["identity"]["policy"], r["identity"]["case_index"]
            if policy in evaluation.REFERENCES and index in (0, 1):
                r["episode"]["goal_reached"] = policy == "route_A" or index == 1
            if index == 2:
                r.update(complete=False, source_valid=False, source=None, error="unsupported source",
                         source_admission={"kind": "native_initial_static", "admitted": False, "reason": "source rejected"},
                         failure_kind="source_admission_failure")
            if index == 3 and policy in evaluation.REFERENCES:
                r["episode"]["physical_failure"] = True
        report = evaluation.summarize(common, records)
        self.assertEqual(len(report["candidates"]), 8)
        self.assertEqual(len(report["per_case_policies"]), 32)
        self.assertEqual([c["classification"] for c in report["candidates"][:5]], ["native_goal_witness",
            "native_goal_witness", "source_unsupported", "nativeguardabort", "localreferenceunresolved"])
        self.assertEqual(report["witness_supported_subset"], ["heldout-0", "heldout-1"])
        self.assertTrue(report["candidates"][1]["multiple_valid_routes_tied"])
        self.assertFalse(report["complete"])
        self.assertEqual(report["record_count"], 144)
        self.assertEqual(report["paired_comparisons"]["witness_supported"]["n_pairs"], 8)
        delta = report["paired_comparisons"]["witness_supported"]["metrics"]["goal_reached"]
        self.assertEqual(delta["mean"], .5)
        self.assertGreater(delta["sample_sd"], 0)
        self.assertFalse(report["global_infeasibility_claimed"])
        self.assertEqual(len(evaluation.summarize(common, [])["candidates"]), 8)
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            evaluation.summarize(common, records + [records[0]])
        with TemporaryDirectory() as folder:
            evaluation.publish_report(Path(folder), report)
            text = (Path(folder) / "finalreport.md").read_text()
            self.assertIn("heldout-7", text)
            self.assertIn("not naturalness", text)

    def test_complete_matrix_retains_falls_separate_from_abort_and_quality_denominators(self):
        common = manifest()
        records = [record(common, job, abort=job[0] == "scratch") for job in evaluation.job_matrix(config())]
        report = evaluation.summarize(common, records)
        self.assertTrue(report["complete"])
        scratch = next(c for c in report["per_case_policies"] if c["policy"] == "scratch")
        self.assertEqual(scratch["metrics"]["physical_failure"]["mean"], 1.)
        self.assertEqual(scratch["metrics"]["large_fall"]["mean"], 0.)
        self.assertEqual(scratch["quality_by_seed"][0]["source"]["source"]["native_intervals"], 1000)
        self.assertEqual(scratch["quality_by_seed"][0]["actions"]["actions"]["native_intervals"], 10)
        self.assertEqual(evaluation.wilson_interval(0, 0), None)
        self.assertLess(evaluation.wilson_interval(4, 4)[0], 1.)

    def test_missing_unmeasured_and_error_cases_are_not_source_rejections(self):
        common = manifest()
        empty = evaluation.summarize(common, [])
        self.assertEqual(len(empty["candidates"]), 8)
        self.assertEqual({c["classification"] for c in empty["candidates"]}, {"unattempted"})
        self.assertTrue(all(c["source_valid"] is None and not c["evidence_available"] for c in empty["candidates"]))
        unmeasured = record(common, ("bc", 0, 9301))
        self.assertEqual(evaluation.summarize(common, [unmeasured])["candidates"][0]["classification"], "unmeasured")
        for kind in ("infrastructure_error", "instrumentation_error"):
            failed = record(common, ("route_A", 0, 9301), failed=True, source_valid=False)
            failed.update(failure_kind=kind, source_admission=None, error="source unsupported in an arbitrary error message")
            candidate = evaluation.summarize(common, [failed])["candidates"][0]
            self.assertEqual(candidate["classification"], kind)
            self.assertEqual(candidate["source_status"], "unmeasured")
            self.assertIsNone(candidate["source_valid"])
            self.assertEqual(candidate["source_admission_failures"], [])
            self.assertIn("unknown", candidate["global_feasibility"])
        self.assertFalse(empty["global_infeasibility_claimed"])

    def test_partial_stream_survives_parent_abort_without_native_replay(self):
        with TemporaryDirectory() as folder:
            common, job = manifest(folder), ("bc", 0, 9301)
            output = Path(folder)
            workspace = output / "workers" / evaluation.episode_key(job)
            workspace.mkdir(parents=True)
            (output / "episodes").mkdir()
            stream = workspace / "decisions.jsonl"
            evaluation.stream_event(stream, {"event": "source", "pilot": source(), "quality": quality(), "observation": {}})
            evaluation.stream_event(stream, {"event": "dispatch", "action_index": 13})
            saved = evaluation.interrupted_record(common, job, "episode deadline")
            self.assertFalse(saved["complete"])
            self.assertFalse(saved["native_replayed"])
            self.assertTrue(saved["last_known"]["uncertain_dispatched_action"])
            self.assertEqual(saved["last_known"]["completed_decisions"], 0)
            self.assertEqual(evaluation.interrupted_record(common, job, "different"), saved)


class ExecutionTests(unittest.TestCase):
    def test_each_receipt_persist_checks_reserve_while_another_worker_is_pending(self):
        class Pool:
            def __init__(self, receipts):
                self.receipts, self.futures = receipts, []
            def submit(self, *args):
                future = Future()
                index = len(self.futures)
                if index < 3:
                    future.set_result(self.receipts[index])
                else:
                    future.set_running_or_notify_cancel()
                self.futures.append(future)
                return future
        with TemporaryDirectory() as folder:
            output, clock, persisted = Path(folder), [0.], [0]
            common = manifest(output)
            (output / "episodes").mkdir()
            (output / "workers").mkdir()
            execution = ledger(common)
            execution["wall_spent_s"] = 14320.
            jobs = evaluation.job_matrix(config(), "policies")[:4]
            receipts = []
            for job in jobs[:3]:
                path = output / "episodes" / f"{evaluation.episode_key(job)}.json"
                evaluation.atomic_write(path, record(common, job))
                receipts.append({"key": evaluation.episode_key(job), "file_sha256": evaluation.file_sha(path), "complete": True})
            pool = Pool(receipts)
            original_write = evaluation.write_execution
            def persist(path, state):
                original_write(path, state)
                recorded = sum(entry["state"] == "recorded" for entry in state["dispatched"].values())
                if not state["errors"] and recorded > persisted[0]:
                    persisted[0] = recorded
                    clock[0] += 35.
            def poll(futures, **kwargs):
                self.assertEqual(len(futures), 4)
                self.assertFalse(pool.futures[3].done())
                return tuple(pool.futures[:3]), {pool.futures[3]}
            with patch.object(evaluation, "ProcessPoolExecutor", return_value=pool), \
                    patch.object(evaluation, "write_execution", side_effect=persist), \
                    patch.object(evaluation, "validate_freeze"), \
                    patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": 1}), \
                    patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(evaluation, "wait", side_effect=poll), \
                    patch.object(evaluation, "shutdown_pool", return_value=[]) as shutdown:
                errors = evaluation.collect_episodes(common, jobs, execution)
            self.assertEqual(persisted[0], 1)
            self.assertEqual(clock[0], 35.)
            self.assertEqual(execution["wall_spent_s"], 14355.)
            self.assertIn("finalization reserve", errors[0])
            self.assertTrue(shutdown.call_args.kwargs["abort"])
            self.assertIn(pool.futures[3], shutdown.call_args.args[1])

    def test_persistence_crossing_deadline_is_rechecked_before_each_submit(self):
        from unittest.mock import Mock
        class Pool:
            def __init__(self, **kwargs):
                pass
            def submit(self, *args):
                future = Future()
                future.set_running_or_notify_cancel()
                return future
        original_write = evaluation.write_execution
        for crossing_job in range(1, 5):
            with self.subTest(crossing_job=crossing_job), TemporaryDirectory() as folder:
                common, clock = manifest(folder), [0.]
                (Path(folder) / "episodes").mkdir()
                (Path(folder) / "workers").mkdir()
                execution = ledger(common)
                pool = Pool()
                pool.submit = Mock(wraps=pool.submit)
                def persist(path, state):
                    original_write(path, state)
                    if len(state["dispatched"]) == crossing_job:
                        clock[0] = 14400.
                with patch.object(evaluation, "write_execution", side_effect=persist), \
                        patch.object(evaluation, "ProcessPoolExecutor", return_value=pool), \
                        patch.object(evaluation, "shutdown_pool", return_value=[]), \
                        patch.object(evaluation, "validate_freeze"), \
                        patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": 1}), \
                        patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]):
                    errors = evaluation.collect_episodes(common, evaluation.job_matrix(config()), execution)
                self.assertEqual(pool.submit.call_count, crossing_job - 1)
                self.assertIn("four-hour", errors[0])
                self.assertEqual(execution["wall_spent_s"], 14400.)
                if crossing_job == 1:
                    saved = evaluation.read_json(Path(folder) / "episodes/route_A-case00-seed9301.json")
                    self.assertIsNone(saved["source_valid"])
                    self.assertIsNone(saved["source_admission"])

    def test_finalization_reserve_stops_native_work_before_cleanup_and_publication(self):
        with TemporaryDirectory() as folder:
            common = manifest(folder)
            execution = ledger(common)
            execution["wall_spent_s"] = 14400. - evaluation.FINALIZATION_RESERVE_S
            with patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": 1}), \
                    patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("No dispatch")):
                errors = evaluation.collect_episodes(common, [("bc", 0, 9301)], execution)
            self.assertIn("finalization reserve", errors[0])

    def test_final_wall_includes_resumed_time_publication_and_timing_seal(self):
        original_publish, original_atomic = evaluation.publish_report, evaluation.atomic_write
        for crossing in ("publication", "timing_seal", "within_budget"):
            with self.subTest(crossing=crossing), TemporaryDirectory() as folder:
                output, clock = Path(folder), [0.]
                common = manifest(output)
                (output / "episodes").mkdir()
                (output / "workers").mkdir()
                execution = ledger(common)
                execution["wall_spent_s"] = 14300.
                evaluation.atomic_write(output / "manifest.json", common)
                for job in evaluation.job_matrix(config()):
                    saved = record(common, job)
                    if job[0] == "route_B":
                        saved["traces"][0].update(action_index=5, action_label="LEFT_HAND:left_reach_target")
                        saved["episode"]["action_labels"] = ["LEFT_HAND:left_reach_target"]
                        seal(saved)
                    path = output / "episodes" / f"{evaluation.episode_key(job)}.json"
                    evaluation.atomic_write(path, saved)
                    execution["dispatched"][evaluation.episode_key(job)] = {
                        "job": list(job), "state": "recorded", "file_sha256": evaluation.file_sha(path)}
                evaluation.write_execution(output / "execution.json", execution)
                def publish(path, report):
                    self.assertFalse(report["complete"])
                    self.assertFalse(report["manifest_gates"]["publication_verified"])
                    original_publish(path, report)
                    clock[0] = {"publication": 101., "timing_seal": 99., "within_budget": 17.}[crossing]
                def persist(path, value, **kwargs):
                    original_atomic(path, value, **kwargs)
                    if (crossing == "timing_seal" and Path(path).name == "report.json"
                            and value["manifest_gates"]["publication_verified"] and clock[0] == 99.):
                        clock[0] = 101.
                with patch.object(evaluation, "validate_paths", return_value=(evaluation.ACTIVE_SOURCE_ROOT,
                        evaluation.ARTIFACT_ROOT, output / "config.json", output)), \
                        patch.object(evaluation, "build_manifest", return_value=common), \
                        patch.object(evaluation, "validate_freeze"), \
                        patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": 1}), \
                        patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(evaluation, "publish_report", side_effect=publish), \
                        patch.object(evaluation, "atomic_write", side_effect=persist), \
                        patch.object(evaluation, "collect_episodes", side_effect=AssertionError("No new episodes")), \
                        patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No model")):
                    status = evaluation.main(["--artifact-root", str(evaluation.ARTIFACT_ROOT),
                                              "--authorize-native", "--resume"])
                report = evaluation.read_json(output / "report.json")
                final_ledger = evaluation.read_json(output / "execution.json")
                within = crossing == "within_budget"
                self.assertEqual(status, 0 if within else 1)
                self.assertEqual(report["complete"], within)
                self.assertEqual(report["requested_complete"], within)
                self.assertEqual(report["manifest_gates"]["wall_within_limit"], within)
                self.assertTrue(report["manifest_gates"]["publication_verified"])
                self.assertEqual(report["resources"]["wall_spent_s"], 14300. + clock[0])
                self.assertEqual(final_ledger["wall_spent_s"], 14300. + clock[0])
                self.assertEqual(len(report["candidates"]), 8)
                if not within:
                    self.assertIn("finalization/publication", report["errors"][-1])

    def test_resource_deadlines_cumulative_budget_and_quality_independent_counts(self):
        c = config()
        for wall, rss, dispatched, now, message in ((14400, 1, [], 0, "four-hour"),
                (1, 9*1024**3, [], 0, "8 GiB"), (1, 1, [(("bc", 0, 9301), 0)], 1800, "Episode deadline")):
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                evaluation.check_limits(c, wall, {"rss_bytes": rss}, dispatched, now)
        evaluation.validate_quality(quality(12), 12)
        with self.assertRaisesRegex(RuntimeError, "independent"):
            evaluation.validate_quality(quality(12), 13)

    def test_bounded_spawn_pool_write_ahead_reservation_monitor_and_five_second_cleanup(self):
        class Pool:
            instance = None
            def __init__(self, **kwargs):
                Pool.instance = self
                self.kwargs, self.jobs = kwargs, []
            def submit(self, producer, common, job):
                self.jobs.append(job)
                future = Future()
                future.set_running_or_notify_cancel()
                return future
        for kind in ("rss", "wall", "deadline", "source"):
            with self.subTest(kind=kind), TemporaryDirectory() as folder:
                common, clock = manifest(folder), [0.]
                output = Path(folder)
                (output / "episodes").mkdir()
                (output / "workers").mkdir()
                execution = ledger(common)
                def poll(futures, **kwargs):
                    self.assertLessEqual(len(futures), 4)
                    self.assertGreater(evaluation.read_json(output / "execution.json")["wall_reserved_s"], 0)
                    clock[0] += 14400 if kind == "wall" else 1800 if kind == "deadline" else 1
                    return set(), set(futures)
                def freeze(*args, **kwargs):
                    if kind == "source" and clock[0]:
                        raise RuntimeError("Frozen sources changed")
                with patch.object(evaluation, "ProcessPoolExecutor", Pool), \
                        patch.object(evaluation, "validate_freeze", side_effect=freeze), \
                        patch.object(evaluation, "process_tree_rss", side_effect=lambda: {"rss_bytes":
                            9*1024**3 if kind == "rss" and clock[0] else 100}), \
                        patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(evaluation, "wait", side_effect=poll), \
                        patch.object(evaluation, "shutdown_pool", return_value=[]) as shutdown:
                    errors = evaluation.collect_episodes(common, evaluation.job_matrix(config(), "policies"), execution)
                self.assertTrue(errors)
                self.assertEqual(len(Pool.instance.jobs), 4)
                self.assertEqual(Pool.instance.kwargs["mp_context"].get_start_method(), "spawn")
                self.assertEqual(shutdown.call_args.kwargs["grace_s"], 5.)
                self.assertTrue(shutdown.call_args.kwargs["abort"])
                self.assertEqual(execution["wall_reserved_s"], 0)
                self.assertEqual(len(list((output / "episodes").glob("*.json"))), 4)

    def test_exhausted_resume_cannot_dispatch(self):
        with TemporaryDirectory() as folder:
            common = manifest(folder)
            execution = ledger(common)
            execution["wall_spent_s"] = 14400.
            with patch.object(evaluation, "process_tree_rss", return_value={"rss_bytes": 1}), \
                    patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("No dispatch")):
                errors = evaluation.collect_episodes(common, [("bc", 0, 9301)], execution)
            self.assertIn("four-hour", errors[0])
            self.assertGreaterEqual(execution["wall_spent_s"], 14400)

    def test_native_cli_stops_without_explicit_authorization_and_plan_never_dispatches(self):
        with patch.object(evaluation, "build_manifest", side_effect=AssertionError("No preflight/native")), \
                patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("No pool")), \
                patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(evaluation.main(["--artifact-root", str(evaluation.ARTIFACT_ROOT)]), 1)
        with TemporaryDirectory() as folder:
            output = Path(folder)
            common = manifest(output)
            with patch.object(evaluation, "validate_paths", return_value=(evaluation.ACTIVE_SOURCE_ROOT,
                    evaluation.ARTIFACT_ROOT, output / "config.json", output)), \
                    patch.object(evaluation, "build_manifest", return_value=common), \
                    patch.object(evaluation, "validate_freeze"), \
                    patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No actor")), \
                    patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("No pool")), \
                    patch("sys.stdout", new_callable=io.StringIO) as stdout:
                args = ["--plan", "--artifact-root", str(evaluation.ARTIFACT_ROOT)]
                self.assertEqual(evaluation.main(args), 0)
                original = (output / "manifest.json").read_bytes()
                self.assertEqual(evaluation.main(args + ["--suite", "witnesses"]), 0)
                self.assertEqual((output / "manifest.json").read_bytes(), original)
                self.assertIn('"checkpoint_models_loaded": 0', stdout.getvalue())

    def test_source_rejection_requires_native_or_factory_proof_and_meter_errors_keep_unknown_quality(self):
        class Env:
            mode = "construction"
            def __init__(self, case, output=None, meter=True):
                if self.mode in ("construction", "factory_rejection"):
                    failure = RuntimeError("factory failed")
                    if self.mode == "factory_rejection":
                        failure.source_admission = {"admitted": False, "reason": "explicit source admission rejected"}
                    raise failure
                self.env = SimpleNamespace(unwrapped=SimpleNamespace())
                self._native_steps = self._updates = 0
                self.meter = SimpleNamespace(_error=None)
            def reset(self, seed):
                if self.mode == "native_rejection":
                    self.env.unwrapped.initial_static = {"success": False, "reason": "native source guard"}
                    self._native_steps = self._updates = 321
                elif self.mode == "meter_error":
                    self.env.unwrapped.initial_static = {"success": True}
                    self._native_steps, self._updates = 1001, 1000
                    self.meter._error = "meter failed"
                raise RuntimeError("reset failed; not automatically a physical source rejection")
            @property
            def quality(self):
                if self.mode == "meter_error":
                    raise RuntimeError("quality snapshot unavailable")
                return None
            def close(self):
                pass
        fake = SimpleNamespace(DeclaredEvaluationEnv=Env, EvaluationCase=SimpleNamespace(from_dict=lambda case: case))
        previous = Path.cwd()
        try:
            for mode in ("preflight", "construction", "reset_error", "native_rejection", "factory_rejection", "meter_error"):
                with self.subTest(mode=mode), TemporaryDirectory() as folder:
                    Env.mode = mode
                    common = manifest(folder)
                    (Path(folder) / "episodes").mkdir()
                    (Path(folder) / "workers").mkdir()
                    with patch.dict(sys.modules, {"scripts.evaluation_support": fake}), \
                            patch.object(evaluation, "validate_freeze", side_effect=RuntimeError("preflight failed") if mode == "preflight" else None):
                        receipt = evaluation.evaluate_episode(common, ("route_A", 0, 9301))
                    saved = evaluation.read_json(Path(folder) / "episodes" / f"{receipt['key']}.json")
                    self.assertFalse(saved["complete"])
                    rejected = mode in ("native_rejection", "factory_rejection")
                    self.assertEqual(saved["source_valid"], False if rejected else None)
                    self.assertEqual(saved["stop_reason"], "source_unsupported" if rejected else "failed_closed")
                    self.assertIsNone(saved["source_quality"])
                    self.assertIsNone(saved["quality"])
                    self.assertIsNone(saved["partial_quality"])
                    candidate = evaluation.summarize(common, [saved])["candidates"][0]
                    self.assertEqual(candidate["classification"], "source_unsupported" if rejected else
                                     "instrumentation_error" if mode == "meter_error" else "infrastructure_error")
                    self.assertIn("unknown", candidate["global_feasibility"])
                    if rejected:
                        self.assertFalse(saved["source_admission"]["admitted"])
                        self.assertTrue(saved["source_attempted"])
                    if mode == "meter_error":
                        self.assertIn("snapshot unavailable", saved["partial_quality_error"])
                        self.assertEqual(saved["last_known"]["observed_native_intervals_including_partial"], 1001)
                        self.assertEqual(saved["last_known"]["observed_fatigue_updates_including_partial"], 1000)
                    os.chdir(previous)
        finally:
            os.chdir(previous)

    def test_fresh_synthetic_witness_stops_rejection_goal_abort_three_moves_or_native_exception(self):
        class Env:
            calls = []
            mode = "reject"
            def __init__(self, case, output=None, meter=True):
                self.closed = False
                self.done = False
                self.count = 0
                self._native_steps = self._updates = 1000
            def reset(self, seed):
                obs, _ = observation()
                return obs, {"pilot": source(), "quality": quality()}
            def action_masks(self):
                if self.done:
                    raise AssertionError("Never query/sample a terminal mask")
                return observation()[1]
            def action_index(self, limb, target):
                return {("RIGHT_HAND", "reach_target"): 13, ("LEFT_HAND", "left_reach_target"): 5,
                        ("LEFT_FOOT", "foot_target"): 25, ("RIGHT_FOOT", "right_foot_target"): 35}[(limb.value, target)]
            def step(self, action):
                Env.calls.append(action)
                self.count += 1
                if self.mode == "exception":
                    self._native_steps += 1
                    raise RuntimeError("native invalid after partial integration")
                obs, _ = observation()
                self.done = self.mode in ("goal", "abort")
                intervals = 0 if self.mode == "reject" else 10
                row = trace(terminal=self.done, reject=self.mode == "reject", intervals=intervals,
                            goal=self.mode == "goal", abort=self.mode == "abort")
                row["action_index"] = action
                row["action_label"] = {13: "RIGHT_HAND:reach_target", 5: "LEFT_HAND:left_reach_target",
                    25: "LEFT_FOOT:foot_target", 35: "RIGHT_FOOT:right_foot_target"}[action]
                return obs, 0., self.done, False, {"pilot": row, "quality": quality(intervals*self.count)}
            @property
            def quality(self):
                return quality(1)
            def close(self):
                self.closed = True
        fake = SimpleNamespace(DeclaredEvaluationEnv=Env, EvaluationCase=SimpleNamespace(from_dict=lambda c: c))
        previous = Path.cwd()
        try:
            with TemporaryDirectory() as folder, patch.dict(sys.modules, {"scripts.evaluation_support": fake}), \
                    patch.object(evaluation, "validate_freeze"), \
                    patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("Witness never loads actor")):
                common = manifest(folder)
                (Path(folder) / "episodes").mkdir()
                (Path(folder) / "workers").mkdir()
                for index, mode in enumerate(("reject", "goal", "abort", "three", "exception")):
                    Env.mode = mode
                    for name in evaluation.REFERENCES:
                        Env.calls = []
                        job = (name, index, 9301)
                        receipt = evaluation.evaluate_episode(common, job)
                        saved = evaluation.read_json(Path(folder) / "episodes" / f"{receipt['key']}.json")
                        self.assertEqual(receipt["complete"], mode != "exception")
                        self.assertEqual(len(Env.calls), 3 if mode == "three" else 1)
                        if mode == "exception":
                            self.assertIsNone(saved["episode"])
                            self.assertEqual(saved["last_known"]["observed_native_intervals_including_partial"], 1001)
                            self.assertEqual(saved["last_known"]["observed_fatigue_updates_including_partial"], 1000)
                            self.assertTrue(saved["last_known"]["uncertain_dispatched_action"])
                        else:
                            self.assertEqual(saved["episode"]["action_count"], len(Env.calls))
                            self.assertEqual(saved["episode"]["native_terminal"], mode in ("goal", "abort"))
                        if mode == "reject":
                            self.assertEqual(saved["stop_reason"], "first_local_reference_rejection")
                        self.assertEqual(evaluation.resume_episode(Path(folder) / "episodes" / f"{receipt['key']}.json",
                                         evaluation.episode_identity(common, job)), saved)
                os.chdir(previous)
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
