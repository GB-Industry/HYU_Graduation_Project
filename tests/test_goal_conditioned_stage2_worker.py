"""Fake-only dispatch/continuation tests. No real SQL, accounts or engines.

Run: .venv/bin/python -B tests/test_goal_conditioned_stage2_worker.py
"""
import builtins
from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMPORT = builtins.__import__


def no_engines(name, *args, **kwargs):
    if name.split(".")[0] in ("boulder_v1", "mujoco", "jax", "warp", "torch", "optax", "OpenGL"):
        raise AssertionError("Fake-only test crossed backend boundary: " + name)
    return IMPORT(name, *args, **kwargs)


with patch.object(builtins, "__import__", side_effect=no_engines):
    import scripts
    from scripts import goal_conditioned_stage2_campaign as campaign
    from scripts import goal_conditioned_stage2_worker as worker
    from scripts import run_goal_conditioned_stage2 as runner

stage = campaign.stage
GOAL = dict(schema="movement_preparation_goal_v1", id="fake-goal", scenario="cross_body",
    objective="unload", target_foot="LF", next_contact=dict(limb="LF", position_m3=[.3, -.1, .4],
        normal3=[0., -1., 0.], half_size_m3=[.06, .075, .03]))


def config(operation="train", **changes):
    return dict(operation=operation, mode=campaign.OPERATIONS[operation],
        quota_contract=campaign.QUOTA_CONTRACT, quota_version=2, variant=0, phase="anchor",
        task_goal="movement_preparation", movement_goals=[deepcopy(GOAL)], movement_action="motor_rates") | changes


class FakeOnlyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.enterContext(patch.object(builtins, "__import__", side_effect=no_engines))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No SQL/accounts")))
        self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("No process launches")))
        self.enterContext(patch.object(subprocess, "run", side_effect=AssertionError("No external commands")))
        self.enterContext(patch.object(campaign.Supervisor, "__init__", side_effect=AssertionError("No real supervisor")))


class WorkerTests(FakeOnlyTests):
    def setUp(self):
        super().setUp()
        self.budget = SimpleNamespace(check=Mock())
        self.supervisor = object()
        self.adapters = {}
        for name in ("long_stage2_worker", "movement_preparation_worker", "movement_preparation_native",
                "movement_preparation_policy", "movement_preparation_video"):
            module = ModuleType("scripts." + name)
            for function in ("run", "validate", "export", "video"):
                setattr(module, function, Mock(return_value=dict(complete=True, status="FAKE")))
            self.adapters[name] = module
            self.enterContext(patch.dict(sys.modules, {module.__name__: module}))
            self.enterContext(patch.object(scripts, name, module, create=True))

    def execute(self, c):
        return worker.run(c, self.budget, self.root, self.supervisor)

    def test_imports_are_lazy_and_backend_account_free(self):
        def guarded(name, *args, **kwargs):
            if name == "scripts" or name.startswith("scripts."):
                raise AssertionError("Worker/runner import must not load adapters or supervisor")
            return no_engines(name, *args, **kwargs)
        for name in ("goal_conditioned_stage2_worker", "run_goal_conditioned_stage2"):
            with patch.object(builtins, "__import__", side_effect=guarded):
                spec = importlib.util.spec_from_file_location("fresh_" + name, ROOT / "scripts" / (name + ".py"))
                spec.loader.exec_module(importlib.util.module_from_spec(spec))

    def test_all_routes_check_budget_before_dispatch_even_unsupported(self):
        error = stage.HardViolation("STOP before imports/dispatch")
        self.budget.check.side_effect = error
        for operation in (*campaign.OPERATIONS, "unknown"):
            c = config() | dict(operation=operation)
            with self.subTest(operation=operation), self.assertRaises(stage.HardViolation) as caught:
                self.execute(c)
            self.assertIs(caught.exception, error)
        for module in self.adapters.values():
            module.run.assert_not_called()
            module.validate.assert_not_called()
            module.export.assert_not_called()

    def test_all_supported_routes_use_only_the_named_adapter(self):
        for operation, name, function in (
                ("import", "long_stage2_worker", "run"), ("author", "long_stage2_worker", "run"),
                ("monitor_probe", "long_stage2_worker", "run"),
                ("validate", "movement_preparation_worker", "run"),
                ("train", "movement_preparation_worker", "run"),
                ("evaluate", "movement_preparation_worker", "run"),
                ("native", "movement_preparation_native", "run"),
                ("export", "movement_preparation_policy", "export"),
                ("video", "movement_preparation_video", "video")):
            c = config(operation)
            before = deepcopy(c)
            hook = getattr(self.adapters[name], function)
            hook.reset_mock()
            with self.subTest(operation=operation):
                self.assertEqual(self.execute(c), dict(complete=True, status="FAKE"))
                sent, budget, output, supervisor = hook.call_args.args
                self.assertEqual((budget, output, supervisor), (self.budget, self.root, self.supervisor))
                self.assertEqual(sent["operation"], operation)
                if name == "long_stage2_worker":
                    self.assertNotIn("movement_goals", sent)
                    self.assertNotIn("movement_action", sent)
                    self.assertEqual(sent["task_goal"], "redistribution")
                else:
                    self.assertIs(sent, c)
                self.assertEqual(c, before)
                hook.assert_called_once()
        self.adapters["long_stage2_worker"].validate.assert_not_called()
        self.adapters["long_stage2_worker"].export.assert_not_called()

    def test_legacy_probe_preserves_frozen_interface_and_no_optimizer(self):
        c = {k: v for k, v in config("legacy_probe", task_goal="redistribution", updates=0,
            model_variant="legacy").items() if k not in ("movement_goals", "movement_action")}
        before = deepcopy(c)
        report = self.execute(c)
        self.adapters["long_stage2_worker"].validate.assert_called_once_with(
            c | dict(operation="validate"), self.budget, self.root, self.supervisor)
        self.adapters["long_stage2_worker"].run.assert_not_called()
        self.assertEqual(c, before)
        self.assertEqual(report["optimizer_updates"], 0)
        self.assertFalse(report["training_gate"])
        self.assertFalse(report["stats_adaptation"])
        self.assertEqual(report["legacy_probe"]["observation_size"], 671)
        comparisons = report["legacy_probe"]["learned_policy_comparisons"]
        self.assertFalse(comparisons["available"])
        self.assertFalse(comparisons["fabricated_zero"])
        self.assertTrue(comparisons["requires_authorization_pinned_old_checkpoints"])
        for change in (dict(movement_goals=None), dict(movement_action=None), dict(updates=1), dict(variant=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.execute(c | change)
        with self.assertRaises(NotImplementedError):
            self.execute(c | dict(checkpoint_job="old", checkpoint="checkpoint-old"))

    def test_no_goalless_training_or_legacy_native_export_fallback(self):
        for operation in ("validate", "train", "evaluate", "native", "export"):
            for goals in (None, [], "not-goals"):
                c = config(operation, movement_goals=goals)
                with self.subTest(operation=operation, goals=goals), self.assertRaises(ValueError):
                    self.execute(c)
            with self.assertRaises(ValueError):
                self.execute({k: v for k, v in config(operation).items() if k != "movement_goals"})
        for module in self.adapters.values():
            module.run.assert_not_called()
            module.export.assert_not_called()

    def test_unsupported_selection_test_and_contract_drift_fail_closed(self):
        for operation in ("select",):
            with self.assertRaises(NotImplementedError):
                self.execute(config(operation))
        for operation in campaign.OPERATIONS:
            with self.subTest(operation=operation), self.assertRaises(NotImplementedError):
                self.execute(config(operation, phase="test"))
        for changes in (dict(operation=[]), dict(operation="unknown"), dict(mode="gpu_eval"),
                dict(quota_version=1), dict(quota_version=True), dict(quota_version=2.), dict(quota_contract="old")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.execute(config() | changes)

    def test_exceptions_are_never_misclassified_as_scientific_success(self):
        class OwnershipFailure(ValueError):
            pass
        for error in (stage.HardViolation("hard STOP"), RuntimeError("ownership"), OwnershipFailure("owner changed"),
                MemoryError("OOM"), ValueError("RESOURCE_EXHAUSTED"), FloatingPointError("nonfinite"),
                ValueError("backend canary"), OSError("resource"), KeyboardInterrupt(), SystemExit(1)):
            self.adapters["movement_preparation_worker"].run.side_effect = error
            with self.subTest(error=type(error).__name__), self.assertRaises(type(error)) as caught:
                self.execute(config())
            self.assertIs(caught.exception, error)

    def test_native_adapter_runs_under_the_existing_host_integration_fence(self):
        actual = dict(episodes=0, native_intervals=0)
        supervisor = SimpleNamespace(record_hard_stop=Mock())
        budget = SimpleNamespace(check=Mock(), job=dict(id="fake", config=config("native")),
            supervisor=supervisor, actual=actual, native_guard_installed=False)
        budget.charge = lambda counter, amount=1: actual.update({counter: actual[counter] + amount})
        @contextmanager
        def native_guard():
            self.assertTrue(budget.native_guard_installed)
            yield
        budget.native_guard = native_guard
        mujoco = ModuleType("mujoco")
        step = Mock()
        mujoco.mj_step = step
        def native(c, b, output, s):
            b.charge("episodes")
            with b.native_guard():
                mujoco.mj_step("fake-model", "fake-data")
            return dict(complete=True)
        self.adapters["movement_preparation_native"].run.side_effect = native
        with stage.integration_fence(budget, modules=[mujoco]):
            worker.run(config("native"), budget, self.root, supervisor)
        self.assertEqual(actual, dict(episodes=1, native_intervals=1))
        step.assert_called_once_with("fake-model", "fake-data")
        supervisor.record_hard_stop.assert_not_called()
        self.assertFalse(budget.native_guard_installed)


class FakeSupervisor:
    def __init__(self, root):
        self.directory = root / "runs"
        self.rules = dict(aggregate_runtime_s=21600, unit_test_only=False)
        self.remaining = 21600
        self.requests, self.caps, self.validations = [], [], []
        self.status_calls = 0
        self.halt_reason, self.prior_jobs = None, []
        self._directory_identity = None
        self.state, self.hard_limit = "succeeded", False
        self.result = dict(complete=True, status="COOPERATIVE_STOP", final_checkpoint="checkpoint-0000000001")
        self.after_execute = lambda job: None

    def validate_config(self, c):
        self.validations.append(deepcopy(c))
        return deepcopy(c)

    def status(self):
        self.status_calls += 1
        if not self.directory.exists():
            raise AssertionError("No status on a virgin account")
        if not (self.directory / "ledger.sqlite3").is_file():
            raise stage.HardViolation("Missing ledger, never reset")
        return dict(halt_reason=self.halt_reason, jobs=self.prior_jobs,
            remaining_unreserved_runtime_s=self.remaining)

    def reserve(self, c, cap):
        if not self.directory.exists():
            self.directory.mkdir()
            (self.directory / "ledger.sqlite3").write_bytes(b"fake ledger, never SQL")
            info = self.directory.stat()
            self._directory_identity = (info.st_dev, info.st_ino)
        self.requests.append(deepcopy(c))
        self.caps.append(cap)
        self.remaining -= cap
        identity = f"{len(self.requests):032x}"
        return dict(id=identity, config=deepcopy(c), output=str(self.directory / identity))

    def execute(self, job):
        output = Path(job["output"])
        output.mkdir()
        files = {}
        if self.result is not None:
            (output / "result.json").write_text(json.dumps(self.result))
            files["result.json"] = runner._sha(output / "result.json")
            if self.result.get("final_checkpoint") == "checkpoint-0000000001":
                checkpoint = output / self.result["final_checkpoint"]
                checkpoint.mkdir()
                (checkpoint / "state.npz").write_bytes(b"fake checkpoint, never restored")
                (checkpoint / "manifest.json").write_text(json.dumps(dict(state_sha256=runner._sha(checkpoint / "state.npz"))))
                for leaf in ("state.npz", "manifest.json"):
                    files[checkpoint.name + "/" + leaf] = runner._sha(checkpoint / leaf)
        job = job | dict(state=self.state, details=dict(hard_limit=self.hard_limit, files=files))
        self.after_execute(job)
        return job


class RunnerTests(FakeOnlyTests):
    def setUp(self):
        super().setUp()
        self.s = FakeSupervisor(self.root)
        self.stdout = io.StringIO()
        self.enterContext(patch("sys.stdout", self.stdout))

    def run_jobs(self, **kwargs):
        return runner.run(config(), supervisor=self.s, **kwargs)

    def initialize(self):
        self.s.directory.mkdir()
        (self.s.directory / "ledger.sqlite3").write_bytes(b"fake ledger, never SQL")

    def test_virgin_account_skips_status_once_then_resumes_only_sealed_success(self):
        result = self.run_jobs()
        self.assertEqual(len(result), 2)
        self.assertEqual(self.s.status_calls, 1)
        self.assertEqual(self.s.caps, [7200, 7200])
        self.assertEqual(self.s.requests[1]["checkpoint_job"], result[0]["job"])
        self.assertEqual(self.s.requests[1]["checkpoint"], "checkpoint-0000000001")
        self.assertEqual(self.s.requests[1]["movement_goals"], [GOAL])
        self.assertEqual(self.s.requests[1]["variant"], 0)
        lines = [json.loads(line) for line in self.stdout.getvalue().splitlines()]
        self.assertEqual(lines, result)

    def test_default_supervisor_is_fresh_goal_conditioned_not_historical(self):
        with patch.object(campaign, "Supervisor", return_value=self.s) as create:
            self.assertEqual(len(runner.run(config(), jobs=1)), 1)
        create.assert_called_once_with()

    def test_existing_empty_or_missing_ledger_never_skips_status_or_resets(self):
        self.s.directory.mkdir()
        for nonempty in (False, True):
            if nonempty:
                (self.s.directory / "sentinel").write_bytes(b"preserve exposure")
            with self.subTest(nonempty=nonempty), self.assertRaises(stage.HardViolation):
                self.run_jobs()
            self.assertEqual(self.s.requests, [])
            self.assertFalse((self.s.directory / "ledger.sqlite3").exists())
        self.assertEqual((self.s.directory / "sentinel").read_bytes(), b"preserve exposure")
        self.assertEqual(self.s.status_calls, 2)

    def test_missing_known_account_or_alias_cannot_be_bootstrapped(self):
        self.s._directory_identity = (1, 2)
        with self.assertRaisesRegex(RuntimeError, "disappeared"):
            self.run_jobs()
        self.s._directory_identity = None
        self.s.directory.symlink_to(self.root / "absent", target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "canonical"):
            self.run_jobs()
        self.assertEqual(self.s.requests, [])

    def test_stop_halt_uncertainty_prevent_any_reservation(self):
        self.initialize()
        for halt, jobs, stop in (("hard halt", [], False), (None, [dict(state="uncertain")], False),
                (None, [], True)):
            self.s.halt_reason, self.s.prior_jobs = halt, jobs
            if stop:
                (self.s.directory / "STOP.json").write_bytes(b"immutable STOP sentinel")
            with self.subTest(halt=halt, jobs=jobs, stop=stop), self.assertRaises(RuntimeError):
                self.run_jobs()
            self.assertEqual(self.s.requests, [])
        self.assertEqual((self.s.directory / "STOP.json").read_bytes(), b"immutable STOP sentinel")

    def test_hard_limit_and_uncertain_results_never_continue(self):
        for state, hard in (("uncertain", False), ("failed", True), ("succeeded", True)):
            self.s.state, self.s.hard_limit = state, hard
            before = len(self.s.requests)
            with self.subTest(state=state, hard=hard), self.assertRaises(RuntimeError):
                self.run_jobs()
            self.assertEqual(len(self.s.requests), before + 1)

    def test_stop_created_during_job_prevents_next_reservation(self):
        self.s.after_execute = lambda job: (self.s.directory / "STOP.json").write_bytes(b"hard STOP")
        with self.assertRaises(RuntimeError):
            self.run_jobs()
        self.assertEqual(len(self.s.requests), 1)

    def test_remaining_budget_stops_cleanly_before_oversized_reservation(self):
        self.initialize()
        self.s.remaining = 7199
        self.assertEqual(self.run_jobs(), [])
        self.assertEqual(self.s.requests, [])
        self.assertEqual(json.loads(self.stdout.getvalue())["status"], "BUDGET_STOP")

    def test_budget_is_rechecked_between_jobs(self):
        self.initialize()
        self.s.remaining = 14400
        self.assertEqual(len(self.run_jobs(jobs=3)), 2)
        self.assertEqual(self.s.caps, [7200, 7200])
        self.assertEqual(self.s.status_calls, 3)
        self.assertEqual(json.loads(self.stdout.getvalue().splitlines()[-1])["status"], "BUDGET_STOP")

    def test_real_training_minimum_and_synthetic_exception(self):
        self.assertEqual(self.run_jobs(runtime_cap_s=3599), [])
        self.assertFalse(self.s.directory.exists())
        self.s.rules["unit_test_only"] = True
        self.assertEqual(len(self.run_jobs(runtime_cap_s=8, jobs=1)), 1)
        self.assertEqual(self.s.caps, [8])

    def test_exact_real_training_minimum_can_run(self):
        self.assertEqual(len(self.run_jobs(runtime_cap_s=3600, jobs=1)), 1)
        self.assertEqual(self.s.caps, [3600])

    def test_failure_incomplete_and_unqualified_never_become_ppo_continuation(self):
        for state, change in (("failed", {}), ("succeeded", dict(status="SCIENTIFIC_FAILURE")),
                ("succeeded", dict(status="ScientificFailure")), ("succeeded", dict(complete=False)),
                ("succeeded", dict(scientific_training_completed=False)),
                ("succeeded", dict(status="UNQUALIFIED", training_gate=False)),
                ("succeeded", dict(status="CURRICULUM_READY")), ("succeeded", dict(final_checkpoint=None))):
            self.s.remaining = 21600
            self.s.state = state
            self.s.result = dict(complete=True, status="COOPERATIVE_STOP", final_checkpoint="checkpoint-0000000001") | change
            before = len(self.s.requests)
            with self.subTest(state=state, change=change):
                self.assertEqual(len(self.run_jobs()), 1)
                self.assertEqual(len(self.s.requests), before + 1)
        self.assertFalse((self.s.directory / "STOP.json").exists())

    def test_qualification_is_reported_without_changing_operation_to_train(self):
        self.s.result = dict(complete=True, status="UNQUALIFIED", training_gate=False)
        result = runner.run(config("validate"), supervisor=self.s, jobs=4)
        self.assertEqual(len(result), 1)
        self.assertEqual(self.s.requests[0]["operation"], "validate")
        self.assertEqual(result[0]["status"], "UNQUALIFIED")

    def test_result_and_both_checkpoint_receipts_are_authenticated(self):
        for name in ("result.json", "checkpoint-0000000001/manifest.json", "checkpoint-0000000001/state.npz"):
            def tamper(job):
                path = Path(job["output"]) / name
                path.write_bytes(path.read_bytes() + b" ")
            self.s.remaining = 21600
            self.s.after_execute = tamper
            before = len(self.s.requests)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "not sealed"):
                self.run_jobs()
            self.assertEqual(len(self.s.requests), before + 1)

    def test_checkpoint_internal_state_binding_is_verified_even_on_last_job(self):
        def mismatch(job):
            name = "checkpoint-0000000001/manifest.json"
            path = Path(job["output"]) / name
            path.write_text(json.dumps(dict(state_sha256="0" * 64)))
            job["details"]["files"][name] = runner._sha(path)
        self.s.after_execute = mismatch
        with self.assertRaisesRegex(RuntimeError, "manifest/state"):
            self.run_jobs(jobs=1)

    def test_missing_success_result_and_unsealed_symlink_fail_closed(self):
        self.s.result = None
        with self.assertRaisesRegex(RuntimeError, "result missing"):
            self.run_jobs()
        self.s.result = dict(complete=True, status="DONE")
        def alias(job):
            path = Path(job["output"]) / "result.json"
            other = path.with_name("aliased.json")
            path.rename(other)
            path.symlink_to(other)
        self.s.after_execute = alias
        with self.assertRaisesRegex(RuntimeError, "Noncanonical"):
            self.run_jobs()

    def test_checkpoint_names_cannot_escape_the_sealed_job(self):
        for name in ("../checkpoint", "/tmp/opencode/checkpoint", ".", "..", ["checkpoint"]):
            self.s.remaining = 21600
            self.s.result = dict(complete=True, status="DONE", final_checkpoint=name)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "checkpoint name"):
                self.run_jobs()

    def test_cli_json_jobs_cap_and_clean_budget_exit(self):
        with patch.object(campaign, "Supervisor", return_value=self.s):
            self.assertEqual(runner.main(["--config", json.dumps(config()), "--jobs", "1", "--runtime-cap-s", "3600"]), 0)
            self.s.remaining = 0
            self.assertEqual(runner.main(["--config", json.dumps(config())]), 0)
        self.assertEqual(self.s.caps, [3600.])

    def test_bad_inputs_and_authority_exceptions_propagate_without_reservation(self):
        for options in (dict(jobs=True), dict(jobs=0), dict(jobs=101), dict(runtime_cap_s=True),
                dict(runtime_cap_s=float("nan")), dict(runtime_cap_s=float("inf")), dict(runtime_cap_s=5)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_jobs(**options)
        self.initialize()
        error = stage.HardViolation("ownership/resource halt")
        with patch.object(self.s, "status", side_effect=error), self.assertRaises(stage.HardViolation) as caught:
            self.run_jobs()
        self.assertIs(caught.exception, error)
        self.assertEqual(self.s.requests, [])


class LegacyQualificationTests(FakeOnlyTests):
    def test_real_frozen_validator_retains_all_counted_source_foot_cases(self):
        from tests import test_long_stage2_worker as fake
        long = fake.w
        bank = fake.bank_document()
        budget = fake.Budget()
        output = self.root / "fake-probe"
        output.mkdir()
        c = fake.config(model_variant="legacy") | dict(operation="legacy_probe",
            quota_contract=campaign.QUOTA_CONTRACT, quota_version=2)
        backend = SimpleNamespace(jax=fake.Jax, jp=fake.np, Env=fake.Env, RateEnv=fake.Env,
            fixture=lambda *a: None, goal_lateral_sign=fake.lateral_sign,
            g=SimpleNamespace(train=Mock(side_effect=AssertionError("No optimizer"))))
        calls = []
        def evaluate(env, initial, policy, b, out, label, **kwargs):
            self.assertEqual(env.observation_size, 671)
            self.assertEqual(env.bank["physical_parameters"], bank["physical_parameters"])
            b.charge("policy_decisions", env.nworld * c["decisions"])
            calls.append(label)
            rows = [fake.row(env.starts[int(i)]["id"], long.FEET[int(foot) - 2],
                **(dict(failure=14, success=False) if label == "zero" else
                    dict(failure=1, success=False) if world == 0 else {}))
                for world, (i, foot) in enumerate(zip(initial.stance.start_index, initial.moving))]
            return rows, dict(qpos=fake.np.zeros((2, 6, 32))), dict(cooperative_headroom_stop=False,
                policy_decisions=env.nworld * c["decisions"])
        with patch.object(long, "load_bank", return_value=bank), patch.object(long, "_device", return_value=backend), \
                patch.object(long, "evaluate", side_effect=evaluate), patch.object(long, "_write", side_effect=fake.write):
            report = worker.run(c, budget, output, object())
        self.assertEqual(calls, ["zero", "positive-01"])
        self.assertEqual(budget.actual, dict(policy_decisions=6000, optimizer_updates=0))
        self.assertLessEqual(budget.actual["policy_decisions"], 32 * c["decisions"] * c["nworld"])
        self.assertEqual(report["failed_positive_trials"], 1)
        arms = json.loads((output / "evaluation.json").read_text())["arms"]
        expected = {(start["id"], foot) for start in bank["starts"] for foot in long.FEET}
        for trial in arms.values():
            self.assertEqual(len(trial["metrics"]), 6)
            self.assertEqual({(row["start_id"], row["target_foot"]) for row in trial["metrics"]}, expected)
        self.assertFalse(report["training_gate"])
        backend.g.train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
