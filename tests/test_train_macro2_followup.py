"""Guarded NONPHYSICAL BC dispatcher contracts; no real worker/actor is run.

Receipts below are synthetic and never qualify native contact feasibility. The
mock learner merely supplies values/counters; actor math and Adam remain untested.
"""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

if ("mj_step" not in getattr(sys.modules.get("mujoco"), "_nonphysical_entries", {})
        or not any(type(f).__name__ == "ImportFence" for f in sys.meta_path)):
    raise RuntimeError("Install native and actor import guards BEFORE test/application imports")

from scripts import train_macro2_followup as driver
from tests import test_motor_followup_learning as fixtures


class TrainingDriverTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = fixtures.FollowupLearningTests()
        self.fixtures.setUp()
        self.addCleanup(self.fixtures.doCleanups)
        self.runs = patch.object(driver.account, "RUNS", self.fixtures.root)
        self.runs.start()
        self.addCleanup(self.runs.stop)

    def episode(self, **kwargs):
        alter = kwargs.pop("alter", None)
        def bind_authority(q, r, a):
            q["authorization_sha256"] = driver.account.base.sha(driver.account.AUTH)
            if alter is not None:
                alter(q, r, a)
        return self.fixtures.fixture(alter=bind_authority, **kwargs)

    def config(self, *, entries=None, gate=None, updates=3, seed=101, cap=1800):
        entries = entries or [self.episode()]
        gate = gate or entries[0]
        args = driver.parser().parse_args(["--dataset", *[e[0] for e in entries], "--gate", gate[0],
            "--updates", str(updates), "--seed", str(seed), "--runtime-cap-s", str(cap)])
        return driver.configuration(args)

    def job(self, config=None, change=None):
        config = config or self.config()
        self.fixtures.serial += 1
        directory = self.fixtures.root / f"training-job-{self.fixtures.serial}"
        directory.mkdir()
        quota, cap, envs = driver.resources(config)
        job = dict(id=directory.name, kind="training", pool="training", state="reserved", config=config,
            output=str(directory), quota=quota, runtime_cap_s=cap, envs=envs,
            producer_git="f" * 40, sources={"owned.py": "a" * 64})
        job.update(change or {})
        driver.account.base.write(directory / "request.json", job)
        driver.account.base.write(directory / "source_snapshot.json", driver.snapshot(job))
        driver.account.base.write(directory / "input_manifest.json", driver.input_manifest(config))
        return job

    def test_cli_has_only_bc_offline_controls_and_explicit_seed_updates(self):
        for arguments in ([], ["--kind", "ppo"], ["--algorithm", "ppo"], ["--render"], ["--native"],
                          ["--status", "--dataset", "unused"], ["--seed", "404", "--status"]):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                driver.parser().parse_args(arguments)
        for flags in ([], ["--updates", "3"], ["--seed", "101"]):
            args = driver.parser().parse_args(["--dataset", "unused", "--gate", "unused", *flags])
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                driver.configuration(args)

    def test_runtime_is_canonical_stage6_only(self):
        driver.runtime_identity()
        with patch.object(sys, "executable", "/usr/bin/python3"), self.assertRaisesRegex(ValueError, "Stage6"):
            driver.runtime_identity()

    def test_full_protocol_bank_and_physical_alias_grouping(self):
        manifest = driver.split_manifest()
        protocol = json.loads(driver.PROTOCOL.read_text())
        self.assertEqual(set(manifest["profiles"]), set(protocol["profile_scales_relative_to_ClimberProfile_defaults"]))
        self.assertEqual(set(manifest["worlds"]), set(protocol["worlds_fixed_independently_of_profile"]))
        self.assertEqual(manifest["profiles"]["known_longer_regression"]["split"], "known")
        self.assertEqual(manifest["profiles"]["test_arm_ratio"]["split"], "test")
        self.assertEqual(manifest["worlds"]["validation_offset"]["split"], "validation")
        physical = manifest["profiles"]["train_baseline"]["physical"]
        renamed = dict(physical, name="test_alias")
        self.assertEqual(fixtures.learning._physical_group(physical, "profiles"),
                         fixtures.learning._physical_group(renamed, "profiles"))
        with patch.object(driver, "PROTOCOL_SHA256", "0" * 64), self.assertRaisesRegex(ValueError, "protocol identity"):
            driver.split_manifest()

    def test_preflight_builds_pinned_causal_inputs_without_actor(self):
        entries = [self.episode(), self.episode(name="train_long_leg", scales=dict(thigh_length=1.02, shin_length=1.02), seed=202)]
        config = self.config(entries=entries)
        self.assertEqual(config["algorithm"], "bc")
        self.assertEqual(config["preflight"]["episodes"], 2)
        self.assertEqual(config["preflight"]["transitions"], 8)
        self.assertEqual(config["preflight"]["partial_windows"], 4)
        self.assertEqual(config["preflight"]["imitation_rows"], 4)
        self.assertEqual(config["preflight"]["ignored_source_or_ramp_rows"], 0)
        self.assertFalse(config["preflight"]["source_prep_learning_claim"])
        self.assertAlmostEqual(config["preflight"]["max_abs_effect_rad"], .8 * fixtures.learning.DECODER["offset_rad"])
        self.assertEqual(config["input_manifest_sha256"], driver.manifest_sha(driver.input_manifest(config)))
        self.assertNotIn("torch", sys.modules)

    def test_source_effect_outlier_is_ignored_not_clipped_or_deleted_from_returns(self):
        def source(q, result, arrays):
            arrays["obs__contact_state"][0, 0] = [1., 0., 1., 0.]
            arrays["obs__contact_timers"][0, 0] = [0., 0.]
            arrays["guide_anchor"][0] = arrays["issued_q_ref"][0, 7:] - arrays["profile_offset"][0] - .5
            result["decisions"][0]["guide_context"]["guide_anchor"] = arrays["guide_anchor"][0].tolist()
        entry = self.episode(alter=source)
        config = self.config(entries=[entry])
        self.assertEqual(config["preflight"]["ignored_source_or_ramp_rows"], 1)
        self.assertEqual(config["preflight"]["imitation_rows"], 1)
        self.assertAlmostEqual(config["preflight"]["max_abs_effect_rad"], .8 * fixtures.learning.DECODER["offset_rad"])
        data = fixtures.learning.load_dataset(config)
        self.assertEqual(len(data["arrays"]["rewards"]), 4)
        self.assertTrue((data["labels"][0] > 1.).all())

    def test_native_gate_is_qualification_not_teacher_fitting_data(self):
        def native(q, r, a):
            q["kind"] = "native"
            r["actual_resources"].update(teacher=0, evaluation=1)
        gate = self.episode(alter=native)
        config = self.config(entries=[self.episode()], gate=gate)
        self.assertEqual(config["whole_route_gate"]["directory"], gate[0])
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.config(entries=[gate])

    def test_obsolete_receipt_missing_world_or_hand_counter_never_admitted(self):
        for alter in (lambda q, r, a: q["config"].pop("world_config"),
                      lambda q, r, a: r["quality"]["actions"]["counts"].pop("applied_hand_load_checked_intervals")):
            entry = self.episode(alter=alter)
            with patch.object(driver.account, "Supervisor") as supervisor, patch.object(driver, "source_identity") as identity, \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                driver.main(["--dataset", entry[0], "--gate", entry[0], "--updates", "3", "--seed", "101"])
            supervisor.assert_not_called()
            identity.assert_not_called()

    def test_fit_rejects_holdout_profiles_worlds_and_negative_results(self):
        entries = [self.episode(name="test_arm_ratio", scales=dict(upper_arm_length=1.04, forearm_length=.97)),
                   self.episode(world_name="test_contact", friction=.65),
                   self.episode(alter=lambda q, r, a: r.update(climb_success=False))]
        for entry in entries:
            with self.subTest(entry=entry[0]), self.assertRaises(ValueError):
                self.config(entries=[entry])

    def test_known_regression_is_allowed_not_blind(self):
        entry = self.episode(name="known_longer_regression", scales={k: 1.05 for k in
            ("upper_arm_length", "forearm_length", "thigh_length", "shin_length")})
        self.assertEqual(self.config(entries=[entry])["split_manifest"]["profiles"][entry[2]["profile"]]["split"], "known")

    def test_binding_refuses_old_foreign_symlink_or_evaluation_authority(self):
        manifest = driver.split_manifest()
        for entry in (self.episode(alter=lambda q, r, a: q.update(authorization_sha256="0" * 64)),
                      self.episode(alter=lambda q, r, a: q.update(pool="evaluation"))):
            with self.assertRaisesRegex(ValueError, "authority"):
                driver.binding(entry[0], manifest)
        with self.assertRaisesRegex(ValueError, "fresh"):
            driver.binding(self.fixtures.root, manifest)
        entry = self.episode()
        with patch.object(Path, "resolve", return_value=Path(entry[0]) / "alias"), self.assertRaisesRegex(ValueError, "canonical"):
            driver.binding(entry[0], manifest)

    def test_optional_native_artifacts_are_pinned_when_present(self):
        entry = self.episode()
        (Path(entry[0]) / "model.xml").write_text("<mujoco/>")
        (Path(entry[0]) / "record.json").write_text("{}")
        config = self.config(entries=[entry])
        hashes = config["dataset_files"][entry[0]]
        self.assertEqual(hashes["model.xml"], driver.account.base.sha(Path(entry[0]) / "model.xml"))
        self.assertIn("record.json", hashes)

    def test_resources_only_reserve_offline_optimizer_calls(self):
        config = self.config()
        for updates in (1, 12000):
            for cap in (1800, 10800):
                quota, actual_cap, envs = driver.resources(dict(config, updates=updates, runtime_cap_s=cap))
                self.assertEqual((actual_cap, envs), (cap, 0))
                self.assertEqual(quota, dict.fromkeys(driver.account.COUNTERS, 0) | dict(optimizer_updates=updates))
        for change in (dict(updates=0), dict(updates=-1), dict(updates=12001), dict(updates=True),
                       dict(algorithm="ppo"), dict(pool="evaluation"), dict(seed=404), dict(seed=True),
                       dict(runtime_cap_s=10801), dict(runtime_cap_s=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                driver.resources(dict(config, **change))

    def test_status_never_freezes_admits_or_launches(self):
        supervisor = Mock()
        supervisor.status.return_value = dict(jobs=[])
        with patch.object(driver.account, "Supervisor", return_value=supervisor), \
                patch.object(driver, "configuration") as config, patch.object(driver, "source_identity") as identity, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--status"]), 0)
        config.assert_not_called()
        identity.assert_not_called()
        supervisor.reserve.assert_not_called()
        supervisor.execute.assert_not_called()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            driver.main(["--status", "--updates", "3"])

    def test_dirty_worktree_fails_closed_and_committed_identity_is_frozen(self):
        with patch.object(driver.subprocess, "check_output", return_value=" M owned.py\n"), \
                self.assertRaisesRegex(ValueError, "clean committed"):
            driver.source_identity()
        with patch.object(driver.subprocess, "check_output", side_effect=["", "f" * 40 + "\n"]), \
                patch.object(driver.account.base, "sources", return_value={"owned.py": "a" * 64}):
            self.assertEqual(driver.source_identity(), ("f" * 40, {"owned.py": "a" * 64}))

    def test_multithreaded_preflight_fails_before_admission(self):
        config = self.config()
        with patch.object(driver, "configuration", return_value=config), patch.object(driver.os, "listdir", return_value=["one", "two"]), \
                patch.object(driver.account, "Supervisor") as supervisor, patch.object(driver, "source_identity") as identity, \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            driver.main(["--dataset", "unused", "--gate", "unused", "--updates", "3", "--seed", "101"])
        supervisor.assert_not_called()
        identity.assert_not_called()

    def test_snapshot_and_input_manifest_are_exact_and_rechecked(self):
        job = self.job()
        with patch.object(driver.account.base, "sources", return_value=job["sources"]):
            driver.verify_inputs(job)
            changed = deepcopy(job)
            changed["config"]["updates"] += 1
            with self.assertRaisesRegex(ValueError, "manifest"):
                driver.verify_inputs(changed)
            with patch.object(driver, "snapshot", return_value={}), self.assertRaisesRegex(ValueError, "snapshot"):
                driver.verify_inputs(job)
            with patch.object(driver.account.base, "sources", return_value={}), self.assertRaisesRegex(ValueError, "source inventory"):
                driver.verify_inputs(job)
        entry = job["config"]["dataset"][0]
        bad = deepcopy(job["config"])
        bad["dataset_files"][entry]["causal_transitions.npz"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Pinned dataset"):
            driver.verify_bindings(bad)

    def test_main_preflights_then_reserves_training_kind_with_no_alias(self):
        config, events, supervisor = self.config(), [], Mock()
        sources = {"owned.py": "a" * 64}
        def reserve(kind, pinned, quota, cap, **kwargs):
            events.append("reserve")
            return dict(id="mock", kind=kind, pool="training", config=pinned, quota=quota, runtime_cap_s=cap,
                        envs=0, output="/unused/mock", producer_git=kwargs["producer"], sources=kwargs["frozen_sources"])
        supervisor.reserve.side_effect = reserve
        supervisor.execute.side_effect = lambda *a: events.append("execute") or dict(id="mock", state="succeeded",
            charged_runtime_s=0., output="/unused/mock", details={})
        with patch.object(driver, "configuration", side_effect=lambda a: events.append("preflight") or config), \
                patch.object(driver, "source_identity", side_effect=lambda: events.append("identity") or ("f" * 40, sources)), \
                patch.object(driver.account, "Supervisor", return_value=supervisor), \
                patch.object(driver.account.base, "write", side_effect=lambda p, v: events.append(Path(p).name)), \
                patch.object(driver, "verify_inputs", side_effect=lambda j: events.append("verify")), redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--dataset", "unused", "--gate", "unused", "--updates", "3", "--seed", "101"]), 0)
        self.assertEqual(events, ["preflight", "identity", "reserve", "source_snapshot.json", "input_manifest.json", "identity", "verify", "execute"])
        self.assertEqual(supervisor.reserve.call_args.args[0], "training")
        self.assertEqual(supervisor.reserve.call_args.kwargs, dict(pool="training", envs=0, frozen_sources=sources, producer="f" * 40))
        self.assertEqual(supervisor.execute.call_args.args[0]["config"]["algorithm"], "bc")
        self.assertEqual(supervisor.execute.call_args.args[1][0], str(driver.RUNTIME))

    def test_failed_prelaunch_binding_cancels_once_without_retry(self):
        config, supervisor = self.config(), Mock()
        supervisor.reserve.return_value = dict(id="mock", config=config, output="/unused/mock", sources={}, producer_git="f" * 40)
        with patch.object(driver, "configuration", return_value=config), patch.object(driver, "source_identity", return_value=("f" * 40, {})), \
                patch.object(driver.account, "Supervisor", return_value=supervisor), patch.object(driver.account.base, "write"), \
                patch.object(driver, "verify_inputs", side_effect=ValueError("input drift")), self.assertRaisesRegex(ValueError, "drift"):
            driver.main(["--dataset", "unused", "--gate", "unused", "--updates", "3", "--seed", "101"])
        supervisor.cancel.assert_called_once_with("mock")
        supervisor.reserve.assert_called_once()
        supervisor.execute.assert_not_called()

    def mock_worker(self, *, error=None, result_change=None, job_change=None, drift=False, finish_error=False):
        job = self.job(change=job_change)
        events, receipts = [], []
        class Budget:
            def __init__(self, actual_job, supervisor):
                events.append("limits-installed")
                self.job = actual_job
                self.actual = dict.fromkeys(driver.account.COUNTERS, 0)
            @contextmanager
            def native_guard(self):
                events.append("zero-native-guard")
                yield
                events.append("guard-exit")
            def finish(self):
                events.append("finish")
                driver.account.valid_counts(self.actual, job["quota"])
                if finish_error:
                    raise RuntimeError("mock finish error")
        def mock_training(actual_job, budget):
            events.append("mock-learner")
            self.assertEqual(actual_job["kind"], "training")
            self.assertEqual(actual_job, budget.job)
            budget.actual["optimizer_updates"] = 1 if error else job["config"]["updates"]
            if error:
                raise error
            result = dict(complete=True, training=True, physical_success=False, phys_success=False, native_qualified=False,
                native_steps=0, optimizer_updates=budget.actual["optimizer_updates"], checkpoint=str(Path(job["output"]) / "policy.pt"),
                policy_sha256="c" * 64)
            result.update(result_change or {})
            return result
        def write(path, value):
            events.append("receipt")
            receipts.append((Path(path).name, value))
        with patch.object(driver.account, "Supervisor", side_effect=lambda: events.append("supervisor")), \
                patch.object(driver.account, "WorkerBudget", Budget), patch.object(driver, "run_training", side_effect=mock_training), \
                patch.object(driver, "verify_inputs", side_effect=[None, ValueError("source drift")] if drift else None), \
                patch.object(driver.account.base, "sha", return_value="c" * 64), patch.object(driver.account.base, "write", side_effect=write):
            code = driver.worker(Path(job["output"]) / "request.json")
        return code, events, receipts

    def test_worker_limits_precede_mock_learner_and_finish_precedes_final_receipt(self):
        code, events, receipts = self.mock_worker()
        self.assertEqual(code, 0)
        self.assertEqual(events, ["supervisor", "limits-installed", "zero-native-guard", "mock-learner", "guard-exit", "finish", "receipt"])
        self.assertEqual(receipts[0][0], "result.json")
        result = receipts[0][1]
        self.assertFalse(result["physical_success"])
        self.assertEqual(result["optimizer_updates"], 3)
        self.assertEqual(result["actual_resources"]["native_intervals"], 0)
        self.assertNotIn("torch", sys.modules)

    def test_worker_handled_exception_preserves_actual_calls_without_fake_success(self):
        code, events, receipts = self.mock_worker(error=RuntimeError("mock partial update failure"))
        self.assertEqual(code, 1)
        self.assertEqual(events[-2:], ["finish", "receipt"])
        self.assertEqual(receipts[0][0], "failure.json")
        self.assertEqual(receipts[0][1]["optimizer_updates"], 1)
        self.assertFalse(receipts[0][1]["complete"])
        self.assertFalse(receipts[0][1]["physical_success"])

    def test_worker_rejects_kind_aliases_or_native_quota_before_mock_learner(self):
        native_quota = dict.fromkeys(driver.account.COUNTERS, 0) | dict(optimizer_updates=3, native_intervals=1)
        for change in (dict(kind="bc"), dict(kind="ppo"), dict(envs=1), dict(runtime_cap_s=10801), dict(quota=native_quota)):
            with self.subTest(change=change):
                code, events, receipts = self.mock_worker(job_change=change)
                self.assertEqual(code, 1)
                self.assertNotIn("mock-learner", events)
                self.assertEqual(events[-2:], ["finish", "receipt"])
                self.assertEqual(receipts[0][0], "failure.json")

    def test_worker_rejects_fake_physical_success_bad_counts_and_nonfinite_receipt(self):
        for change in (dict(physical_success=True), dict(phys_success=True), dict(optimizer_updates=2),
                       dict(native_steps=1), dict(bad=float("nan"))):
            with self.subTest(change=change):
                code, events, receipts = self.mock_worker(result_change=change)
                self.assertEqual(code, 1)
                self.assertEqual(receipts[0][0], "failure.json")
                self.assertEqual(receipts[0][1]["optimizer_updates"], 3)
                self.assertFalse(receipts[0][1]["physical_success"])
                self.assertEqual(events[-2:], ["finish", "receipt"])

    def test_worker_drift_and_finish_failure_never_write_success(self):
        code, events, receipts = self.mock_worker(drift=True)
        self.assertEqual(code, 1)
        self.assertEqual(receipts[0][0], "failure.json")
        self.assertEqual(receipts[0][1]["optimizer_updates"], 3)
        self.assertEqual(events.count("mock-learner"), 1)

    def test_worker_finalization_failure_is_explicit(self):
        code, events, receipts = self.mock_worker(finish_error=True)
        self.assertEqual(code, 1)
        self.assertFalse(receipts[0][1]["actual_complete"])
        self.assertEqual(receipts[0][1]["optimizer_updates"], 3)
        self.assertEqual(events[-2:], ["finish", "receipt"])

    def test_driver_imports_no_actor_and_creates_no_optimizer_at_import(self):
        import ast
        tree = ast.parse(Path(driver.__file__).read_text())
        imports = [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        self.assertFalse(any("torch" in n or "boulder_v1" in n for n in imports))
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
