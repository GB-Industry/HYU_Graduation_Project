"""Stdlib-only synthetic contracts; no native imports, fixtures or checkpoints."""
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_skill_tests as runner


def case(test_id, body=lambda test: None, **attributes):
    module, owner, method = test_id.split(".")
    cls = type(owner, (unittest.TestCase,), {"__module__": module, method: body, **attributes})
    return cls(method)


class SkillTestRunnerTests(unittest.TestCase):
    def test_filter_removes_only_three_exact_methods_without_replacing_objects(self):
        self.assertEqual(set(runner.EXCLUSIONS), {
            "test_profile_evaluation.FreezeAndResumeTests."
            "test_common_real_artifacts_read_only_no_future_ppo_dependency_or_torch",
            "test_generalization_evaluation.ProvenanceTests."
            "test_old_core_and_artifact_checksums_readonly_without_any_model_loading",
            "test_adaptive_discovery.ImportAndWorkerTests."
            "test_actual_v2_preregistration_preserves_v1_files_cases_and_verified_cost_read_only"})
        kept = [case(test_id + "_neighbor") for test_id in runner.EXCLUSIONS]
        kept += [case("other.Case.test_kept")]
        kept += [case(test_id) for test_id in runner.h.RESUME_TESTS]
        nested = unittest.TestSuite([*(case(t) for t in runner.EXCLUSIONS), *kept])
        suite = unittest.TestSuite([nested])
        self.assertIs(runner.filter_suite(suite), suite)
        self.assertIs(next(iter(suite)), nested)
        self.assertEqual(list(nested), kept)
        self.assertEqual(list(runner.h.suite_ids(suite)), [test.id() for test in kept])
        self.assertTrue(all(runner.EXCLUSIONS.values()))

    def target(self, body, test_id=None, **attributes):
        test = case(test_id or runner.h.RESUME_TESTS[0], body, **attributes)
        module = ModuleType(type(test).__module__)
        setattr(module, type(test).__name__, type(test))
        module.study = SimpleNamespace(ROOT=runner.ACTIVE_ROOT)
        transfers = ModuleType("scripts.validate_transfers")
        transfers.ROOT, transfers.CANONICAL_PYTHON = runner.ACTIVE_ROOT, "unavailable-old-python"
        self.enterContext(patch.dict(sys.modules, {module.__name__: module, transfers.__name__: transfers}))
        return test, transfers

    def run_suite(self, suite, adapter):
        return unittest.TextTestRunner(stream=io.StringIO(),
            resultclass=lambda *args: runner.h.FixtureResult(*args, adapter=adapter)).run(suite)

    def test_binding_is_exact_and_restored_for_both_resume_methods_and_exceptions(self):
        adapter = runner.RuntimeAdapter()
        for test_id in runner.h.RESUME_TESTS:
            test, transfers = self.target(lambda test: None, test_id)
            for failure in (AssertionError, RuntimeError, KeyboardInterrupt):
                with self.assertRaises(failure):
                    with adapter.context(test):
                        self.assertEqual(transfers.CANONICAL_PYTHON, sys.executable)
                        self.assertEqual(transfers.ROOT, runner.ACTIVE_ROOT)
                        raise failure("original failure")
                self.assertEqual(transfers.CANONICAL_PYTHON, "unavailable-old-python")
        self.assertEqual(adapter.used, dict.fromkeys(runner.h.RESUME_TESTS, 3))

    def test_unrelated_similar_and_excluded_ids_do_not_import_or_patch(self):
        adapter = runner.RuntimeAdapter()
        ids = [*runner.EXCLUSIONS, "other.Case.test_x", runner.h.RESUME_TESTS[0] + "_other",
               "tests." + runner.h.RESUME_TESTS[0]]
        with patch.object(runner.importlib, "import_module", side_effect=AssertionError("No import")):
            for test_id in ids:
                with adapter.context(SimpleNamespace(id=lambda: test_id)):
                    pass
        self.assertEqual(adapter.used, {})

    def test_original_class_fixtures_and_neighbor_are_outside_runtime_binding(self):
        events = []

        def record(phase):
            events.append((phase, transfers.CANONICAL_PYTHON))

        def body(test):
            record("body")
            test.addCleanup(record, "cleanup")

        test, transfers = self.target(body,
            setUpClass=classmethod(lambda cls: record("class_setup")),
            tearDownClass=classmethod(lambda cls: record("class_teardown")),
            setUp=lambda test: record("setup"), tearDown=lambda test: record("teardown"),
            test_neighbor=lambda test: record("neighbor"))
        suite = unittest.TestSuite([test, type(test)("test_neighbor")])
        original_ids = list(runner.h.suite_ids(suite))
        adapter = runner.RuntimeAdapter()
        result = self.run_suite(suite, adapter)
        self.assertTrue(result.wasSuccessful())
        self.assertEqual(result.executed_tests, original_ids)
        old, bound = "unavailable-old-python", sys.executable
        self.assertEqual(events, [("class_setup", old), ("setup", bound), ("body", bound),
            ("teardown", bound), ("cleanup", bound), ("setup", old), ("neighbor", old),
            ("teardown", old), ("class_teardown", old)])
        self.assertEqual(adapter.used, {test.id(): 1})

    def test_actual_failures_errors_skips_and_subtests_are_preserved(self):
        def body(test):
            with test.subTest(original=True):
                test.fail("original subtest assertion")
            raise ValueError("original error")

        test, transfers = self.target(body)
        setattr(type(test), "test_skip", lambda test: test.skipTest("original skip"))
        skipped = type(test)("test_skip")
        result = self.run_suite(unittest.TestSuite([test, skipped]), runner.RuntimeAdapter())
        self.assertEqual((result.testsRun, len(result.failures), len(result.errors), len(result.skipped)), (2, 1, 1, 1))
        self.assertIn("original subtest assertion", result.failures[0][1])
        self.assertIn("original error", result.errors[0][1])
        self.assertEqual(result.skipped[0][1], "original skip")
        self.assertEqual(transfers.CANONICAL_PYTHON, "unavailable-old-python")

    def test_identity_and_root_mismatches_rejected_without_patch(self):
        test, transfers = self.target(lambda test: None)
        adapter = runner.RuntimeAdapter()
        for mutation in (patch.object(sys.modules[type(test).__module__], type(test).__name__, object()),
                         patch.object(transfers, "ROOT", Path("/not-active"))):
            with mutation, self.assertRaises(RuntimeError):
                with adapter.context(test):
                    self.fail("must not execute")
            self.assertEqual(transfers.CANONICAL_PYTHON, "unavailable-old-python")
        self.assertEqual(adapter.used, {})

    def test_source_snapshot_covers_inventory_ignores_pycache_and_rejects_symlinks(self):
        with TemporaryDirectory() as folder, patch.object(runner, "ACTIVE_ROOT", Path(folder)):
            for name in ("src", "scripts", "tests"):
                (Path(folder) / name).mkdir()
            source = Path(folder) / "src/current.py"
            source.write_bytes(b"current bytes\n")
            before = runner.snapshot_sources()
            self.assertEqual(set(before), {"src/current.py"})
            cache = Path(folder) / "src/__pycache__"
            cache.mkdir()
            (cache / "ignored.pyc").write_bytes(b"ignored")
            self.assertEqual(runner.snapshot_sources(), before)
            source.write_bytes(b"changed\n")
            self.assertNotEqual(runner.snapshot_sources(), before)
            (Path(folder) / "tests/new.txt").write_bytes(b"new")
            self.assertIn("tests/new.txt", runner.snapshot_sources())
            (Path(folder) / "scripts/alias.py").symlink_to(source)
            with self.assertRaisesRegex(RuntimeError, "Symlink"):
                runner.snapshot_sources()

    def test_reports_actual_results_and_fails_on_source_or_baseline_changes(self):
        for mode in ("pass", "failure", "source", "baseline", "interrupt"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                active = Path(folder)
                (active / "outputs").mkdir()
                output = active / "outputs/report.json"

                def body(test):
                    if mode == "failure":
                        test.fail("real failure")
                    if mode == "interrupt":
                        raise KeyboardInterrupt("real interruption")

                test, transfers = self.target(body)
                method = runner.h.RESUME_TESTS[1].rsplit(".", 1)[1]
                setattr(type(test), method, body)
                suite = unittest.TestSuite([*(case(t) for t in runner.EXCLUSIONS), test, type(test)(method)])
                loader = SimpleNamespace(errors=[], discover=lambda path: suite)
                cli = ["--artifact-root", "/explicit/stage6", "--report", str(output)]
                sources = [{"current.py": "before"}, {"current.py": "changed" if mode == "source" else "before"}]
                artifacts = [{"artifact": "before"}, {"artifact": "changed" if mode == "baseline" else "before"}]
                with patch.object(runner, "ACTIVE_ROOT", active), \
                        patch.object(transfers, "ROOT", active), \
                        patch.object(sys.modules[type(test).__module__].study, "ROOT", active), \
                        patch.object(runner.h, "verify_environment", return_value={}) as environment, \
                        patch.object(runner.h, "verify_frozen_sources", side_effect=AssertionError("No historical certification")), \
                        patch.object(runner, "snapshot_sources", side_effect=sources), \
                        patch.object(runner.h, "snapshot_artifacts", side_effect=artifacts), \
                        patch.object(runner, "snapshot_imports", return_value={"scripts.current": "active/current.py"}), \
                        patch.object(runner.unittest, "TestLoader", return_value=loader), \
                        patch.object(sys, "stderr", io.StringIO()):
                    if mode == "interrupt":
                        with self.assertRaises(KeyboardInterrupt):
                            runner.main(cli)
                    else:
                        self.assertEqual(runner.main(cli), 0 if mode == "pass" else 1)
                    environment.assert_called_once_with(Path("/explicit/stage6"), active)
                    raw = output.read_bytes()
                    with self.assertRaises(FileExistsError):
                        runner.main(cli)
                    self.assertEqual(output.read_bytes(), raw)
                report = json.loads(raw)
                self.assertEqual(report["counts"], {"discovered": 5, "selected": 2, "excluded": 3})
                self.assertEqual(report["selected_tests"], list(runner.h.RESUME_TESTS))
                self.assertEqual(report["excluded_tests"], runner.EXCLUSIONS)
                self.assertFalse(report["historical_byte_identity_certified"])
                self.assertEqual(report["successful"], mode == "pass")
                self.assertEqual(report["current_sources"]["unchanged"], mode != "source")
                self.assertEqual(report["baseline_artifacts"]["unchanged"], mode != "baseline")
                if mode != "interrupt":
                    self.assertEqual(report["unittest"]["tests_run"], 2)
                    self.assertEqual(report["runtime_bindings"]["counts"], dict.fromkeys(runner.h.RESUME_TESTS, 1))
                    self.assertEqual(len(report["unittest"]["failures"]), 2 if mode == "failure" else 0)

    def test_cli_requires_both_explicit_paths(self):
        for args in ([], ["--artifact-root", "/stage6"], ["--report", "outputs/report.json"]):
            with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                runner.main(args)
