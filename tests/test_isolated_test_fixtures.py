"""Portable Python >=3.11 stdlib-only tests. No native imports or compilation.

Run: python -B -m unittest discover -s tests -p test_isolated_test_fixtures.py -v
"""
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_isolated_tests as harness


def module(name, path, **attributes):
    value = ModuleType(name)
    value.__file__ = str(path)
    value.__dict__.update(attributes)
    return value


def case(test_id, body, **attributes):
    name, class_name, method = test_id.split(".")
    cls = type(class_name, (unittest.TestCase,), {"__module__": name, method: body, **attributes})
    return cls(method)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.active, self.baseline = Path(folder) / "active", Path(folder) / "baseline"
        self.active.mkdir()
        self.baseline.mkdir()
        self.evaluation = module("scripts.evaluate_profile_learning", self.active / "scripts/evaluate_profile_learning.py",
                                 ROOT=self.active, PilotEnv=object(), ProcessPoolExecutor=object())
        self.transfers = module("scripts.validate_transfers", self.active / "scripts/validate_transfers.py",
                                ROOT=self.active, CANONICAL_PYTHON="old-missing-venv")
        self.study = module("scripts.validate_morphology_envelope", self.active / "scripts/validate_morphology_envelope.py",
                            ROOT=self.active)
        self.profile_tests = module("test_profile_evaluation", self.active / "tests/test_profile_evaluation.py",
                                    evaluation=self.evaluation)
        self.resume_tests = module("test_validate_morphology_envelope", self.active / "tests/test_validate_morphology_envelope.py",
                                   study=self.study)
        self.enterContext(patch.dict(sys.modules, {m.__name__: m for m in
            (self.evaluation, self.transfers, self.study, self.profile_tests, self.resume_tests)}))
        self.verify = self.enterContext(patch.object(harness, "verify_environment", return_value={}))
        self.sources = self.enterContext(patch.object(harness, "verify_frozen_sources", return_value={"old.py": "hash"}))
        self.snapshot = self.enterContext(patch.object(harness, "snapshot_artifacts", return_value={"fixture": "hash"}))
        self.log = io.StringIO()
        self.adapter = harness.FixtureAdapter(self.active, self.baseline, self.log)

    def target(self, test_id, body, **attributes):
        test = case(test_id, body, **attributes)
        owner = self.profile_tests if test_id == harness.ARTIFACT_TEST else self.resume_tests
        setattr(owner, type(test).__name__, type(test))
        return test

    def run_suite(self, suite, adapter=None):
        return unittest.TextTestRunner(stream=io.StringIO(), verbosity=2,
            resultclass=lambda *args: harness.FixtureResult(*args, adapter=adapter or self.adapter)).run(suite)

    def test_readonly_root_only_and_original_factory_mocks_preserved(self):
        env, pool = self.evaluation.PilotEnv, self.evaluation.ProcessPoolExecutor
        test = self.target(harness.ARTIFACT_TEST, lambda _: None)
        with self.adapter.context(test):
            self.assertEqual(self.evaluation.ROOT, self.baseline)
            self.assertEqual(self.study.ROOT, self.active)
            self.assertEqual(self.transfers.CANONICAL_PYTHON, "old-missing-venv")
            self.assertIs(self.evaluation.PilotEnv, env)
            self.assertIs(self.evaluation.ProcessPoolExecutor, pool)
        self.assertEqual(self.evaluation.ROOT, self.active)
        self.assertEqual(self.adapter.used, {harness.ARTIFACT_TEST: 1})
        self.assertTrue(self.adapter.events[0]["baseline_artifacts"]["unchanged"])
        self.assertIn(f"explicit --artifact-root={self.baseline}", self.log.getvalue())
        self.assertEqual(self.snapshot.call_count, 2)
        self.sources.assert_called_once_with(self.active, self.baseline)

    def test_resume_only_canonical_executable_not_root_or_boolean_guard(self):
        for test_id in harness.RESUME_TESTS:
            test = self.target(test_id, lambda _: None)
            with self.adapter.context(test):
                self.assertEqual(self.transfers.CANONICAL_PYTHON, sys.executable)
                self.assertEqual(self.study.ROOT, self.active)
                self.assertEqual(self.transfers.ROOT, self.active)
                self.assertEqual(self.evaluation.ROOT, self.active)
                self.assertNotIn("using_canonical_executable", vars(self.transfers))
            self.assertEqual(self.transfers.CANONICAL_PYTHON, "old-missing-venv")
        self.assertEqual(self.adapter.used, dict.fromkeys(harness.RESUME_TESTS, 1))
        self.snapshot.assert_not_called()

    def test_unknown_similar_or_prefixed_ids_are_never_adapted(self):
        for test_id in (harness.ARTIFACT_TEST + "_other", "tests." + harness.ARTIFACT_TEST,
                        harness.RESUME_TESTS[0] + "_other", "unrelated.Case.test_x"):
            with self.adapter.context(SimpleNamespace(id=lambda: test_id)):
                self.assertEqual(self.evaluation.ROOT, self.active)
                self.assertEqual(self.transfers.CANONICAL_PYTHON, "old-missing-venv")
        self.assertEqual(self.adapter.used, {})
        self.verify.assert_not_called()
        self.sources.assert_not_called()

    def test_context_restores_on_assertion_error_exception_and_base_exception(self):
        for test_id in harness.AFFECTED_TESTS:
            for failure in (AssertionError, RuntimeError, KeyboardInterrupt):
                test = self.target(test_id, lambda _: None)
                with self.subTest(test=test_id, failure=failure), self.assertRaises(failure):
                    with self.adapter.context(test):
                        raise failure("original failure")
                self.assertEqual(self.evaluation.ROOT, self.active)
                self.assertEqual(self.transfers.CANONICAL_PYTHON, "old-missing-venv")

    def test_failed_checksum_exit_restores_and_does_not_hide_test_failure(self):
        self.snapshot.side_effect = [{"fixture": "before"}, {"fixture": "changed"}]
        test = self.target(harness.ARTIFACT_TEST, lambda t: t.fail("original assertion"))
        result = self.run_suite(unittest.TestSuite([test]))
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(len(result.errors), 1)
        self.assertIn("original assertion", result.failures[0][1])
        self.assertIn("mutated baseline", result.errors[0][1])
        self.assertEqual(self.evaluation.ROOT, self.active)
        self.assertFalse(result.wasSuccessful())

    def test_snapshot_error_restores_globals(self):
        self.snapshot.side_effect = [{"fixture": "hash"}, OSError("unreadable")]
        test = self.target(harness.ARTIFACT_TEST, lambda _: None)
        result = self.run_suite(unittest.TestSuite([test]))
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(len(result.errors), 1)
        self.assertIn("unreadable", result.errors[0][1])
        self.assertEqual(self.evaluation.ROOT, self.active)

    def test_entry_guards_fail_before_any_patch(self):
        test = self.target(harness.ARTIFACT_TEST, lambda _: self.fail("must not execute"))
        self.sources.side_effect = RuntimeError("changed original bytes")
        with self.assertRaisesRegex(RuntimeError, "changed original"):
            self.run_suite(unittest.TestSuite([test]))
        self.assertEqual(self.evaluation.ROOT, self.active)
        self.assertEqual(self.adapter.used, {})
        self.snapshot.assert_not_called()

    def test_target_identity_alias_and_root_mismatches_rejected(self):
        test = self.target(harness.ARTIFACT_TEST, lambda _: None)
        for mutation in (patch.object(self.profile_tests, "FreezeAndResumeTests", object()),
                         patch.object(self.profile_tests, "evaluation", object()),
                         patch.object(self.evaluation, "ROOT", self.baseline)):
            with mutation, self.assertRaisesRegex(RuntimeError, "identity mismatch|active evaluator"):
                with self.adapter.context(test):
                    self.fail("must not enter")
        resume = self.target(harness.RESUME_TESTS[0], lambda _: None)
        with patch.object(self.study, "ROOT", self.baseline), self.assertRaisesRegex(RuntimeError, "active ROOT"):
            with self.adapter.context(resume):
                self.fail("must not enter")
        self.assertEqual(self.adapter.used, {})

    def test_original_class_fixtures_ids_setup_teardown_and_cleanups(self):
        events = []
        active, baseline, evaluation = self.active, self.baseline, self.evaluation

        def body(test):
            events.append("body")
            test.assertEqual(evaluation.ROOT, baseline)
            test.addCleanup(lambda: events.append(("cleanup", evaluation.ROOT)))

        target = self.target(harness.ARTIFACT_TEST, body,
            setUpClass=classmethod(lambda cls: events.append(("setUpClass", evaluation.ROOT))),
            tearDownClass=classmethod(lambda cls: events.append(("tearDownClass", evaluation.ROOT))),
            setUp=lambda t: events.append(("setUp", evaluation.ROOT)),
            tearDown=lambda t: events.append(("tearDown", evaluation.ROOT)),
            test_unadapted=lambda t: events.append(("unadapted", evaluation.ROOT)))
        neighbor = type(target)("test_unadapted")
        suite = unittest.TestSuite([unittest.TestSuite([target, neighbor])])
        original_ids = list(harness.suite_ids(suite))
        result = self.run_suite(suite)
        self.assertTrue(result.wasSuccessful())
        self.assertEqual(result.testsRun, 2)
        self.assertEqual(result.executed_tests, original_ids)
        self.assertEqual(events, [("setUpClass", active), ("setUp", baseline), "body",
            ("tearDown", baseline), ("cleanup", baseline), ("setUp", active), ("unadapted", active),
            ("tearDown", active), ("tearDownClass", active)])

    def test_result_retains_failures_errors_skips_subtests_and_expected_outcomes(self):
        def fail(test):
            test.fail("assertion")

        def error(test):
            raise ValueError("error")

        def subtest(test):
            with test.subTest(value=1):
                test.fail("subtest")

        bodies = (lambda t: None, fail, error, lambda t: t.skipTest("original skip"), subtest,
                  unittest.expectedFailure(fail), unittest.expectedFailure(lambda t: None))
        for body in bodies:
            test = self.target(harness.RESUME_TESTS[0], body)
            raw = unittest.TestResult()
            # Compare against unwrapped unittest on the same class and method.
            type(test)(test._testMethodName).run(raw)
            result = self.run_suite(unittest.TestSuite([test]))
            self.assertEqual(result.testsRun, raw.testsRun)
            self.assertEqual(result.wasSuccessful(), raw.wasSuccessful())
            for attribute in ("failures", "errors", "skipped", "expectedFailures", "unexpectedSuccesses"):
                self.assertEqual(len(getattr(result, attribute)), len(getattr(raw, attribute)))
            self.assertEqual(self.transfers.CANONICAL_PYTHON, "old-missing-venv")

    def test_setup_failure_and_cleanup_error_both_restore(self):
        for phase in ("setUp", "tearDown", "cleanup"):
            def broken(test):
                raise RuntimeError("original lifecycle error")

            attributes = {phase: broken} if phase != "cleanup" else {}
            body = (lambda t: t.addCleanup(broken, t)) if phase == "cleanup" else lambda t: None
            test = self.target(harness.RESUME_TESTS[0], body, **attributes)
            result = self.run_suite(unittest.TestSuite([test]))
            self.assertEqual(result.testsRun, 1)
            self.assertEqual(len(result.errors), 1)
            self.assertEqual(self.transfers.CANONICAL_PYTHON, "old-missing-venv")


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.active, self.baseline = self.root / "active", self.root / "baseline"
        self.active.mkdir()
        self.baseline.mkdir()

    def test_import_is_stdlib_only_and_has_no_path_or_environment_side_effects(self):
        code = ("import os, sys; before = (list(sys.path), dict(os.environ)); "
                "from scripts import run_isolated_tests; "
                "assert before == (sys.path, dict(os.environ)); "
                "assert not {'numpy', 'mujoco', 'torch', 'boulder_v1'} & sys.modules.keys()")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=harness.ACTIVE_ROOT,
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_root_and_runtime_guards_accept_only_declared_venv_not_resolved_binary(self):
        runtime = self.baseline / ".venv/bin/python"
        runtime.parent.mkdir(parents=True)
        runtime.symlink_to(sys.executable)
        environment = {"PYTHONPATH": os.pathsep.join((str(self.active / "src"), str(self.active)))}
        with patch.object(harness, "ARTIFACT_ROOT", self.baseline), \
                patch.object(sys, "executable", str(runtime)), patch.object(sys, "prefix", str(runtime.parents[1])), \
                patch.object(Path, "cwd", return_value=self.active), patch.dict(os.environ, environment), \
                patch.object(harness, "verify_imports", return_value="active/package.py"):
            self.assertEqual(harness.verify_environment(self.baseline, self.active)["python"], str(runtime))
            for root in (self.active, self.root):
                with self.assertRaisesRegex(RuntimeError, "artifact-root"):
                    harness.verify_environment(root, self.active)
            alias = self.root / "alias"
            alias.symlink_to(self.baseline, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "Symlink"):
                harness.verify_environment(alias, self.active)
            for name, value in (("executable", str(runtime.resolve())), ("prefix", str(self.root))):
                with patch.object(sys, name, value), self.assertRaisesRegex(RuntimeError, "actual historical runtime"):
                    harness.verify_environment(self.baseline, self.active)
            with patch.dict(os.environ, {"PYTHONPATH": str(self.baseline)}), self.assertRaisesRegex(RuntimeError, "PYTHONPATH"):
                harness.verify_environment(self.baseline, self.active)
            with patch.object(Path, "cwd", return_value=self.baseline), self.assertRaisesRegex(RuntimeError, "active worktree"):
                harness.verify_environment(self.baseline, self.active)

    def test_import_guard_rejects_outside_package_and_inside_name_mismatch(self):
        package = module("boulder_v1", self.active / "src/boulder_v1/__init__.py", __path__=[str(self.active / "src/boulder_v1")])
        production = module("scripts.validate_transfers", self.active / "scripts/validate_transfers.py")
        tests = module("test_profile_evaluation", self.active / "tests/test_profile_evaluation.py")
        namespace = ModuleType("scripts")
        namespace.__path__ = [str(self.active / "scripts")]
        modules = {m.__name__: m for m in (package, production, tests, namespace)}
        harness.verify_imports(self.active, modules)
        for target, path in ((package, self.baseline / "src/boulder_v1/__init__.py"),
                             (production, self.baseline / "scripts/validate_transfers.py"),
                             (production, self.active / "scripts/another_module.py"),
                             (tests, self.baseline / "tests/test_profile_evaluation.py")):
            with patch.object(target, "__file__", str(path)), self.assertRaises(RuntimeError):
                harness.verify_imports(self.active, modules)
        with patch.object(namespace, "__path__", [str(self.baseline / "scripts")]), self.assertRaisesRegex(RuntimeError, "Package outside"):
            harness.verify_imports(self.active, modules)

    def test_frozen_blob_verification_checks_both_roots_against_commit_not_each_other(self):
        names = ("scripts/evaluate_profile_learning.py", "scripts/validate_transfers.py",
                 "tests/test_profile_evaluation.py", "tests/test_validate_morphology_envelope.py")
        data = b"original bytes\n"
        oid = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        tree = "\n".join(f"100644 blob {oid}\t{name}" for name in names)
        for root in (self.active, self.baseline):
            for name in names:
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(data)
        with patch.object(harness.subprocess, "run", return_value=SimpleNamespace(stdout=tree)) as git:
            hashes = harness.verify_frozen_sources(self.active, self.baseline)
            self.assertEqual(set(hashes), set(names))
            self.assertIn(harness.BASELINE_COMMIT, git.call_args.args[0])
            for root in (self.active, self.baseline):
                (root / names[0]).write_bytes(b"same changed bytes")
                with self.assertRaisesRegex(RuntimeError, "Frozen .* bytes changed"):
                    harness.verify_frozen_sources(self.active, self.baseline)
                (root / names[0]).write_bytes(data)
            for root in (self.active, self.baseline):
                (root / names[0]).write_bytes(b"same changed bytes")
            with self.assertRaisesRegex(RuntimeError, "Frozen .* bytes changed"):
                harness.verify_frozen_sources(self.active, self.baseline)
        with patch.object(harness.subprocess, "run", return_value=SimpleNamespace(stdout="")), \
                self.assertRaisesRegex(RuntimeError, "Missing original"):
            harness.verify_frozen_sources(self.active, self.baseline)

    def test_snapshot_detects_content_inventory_and_symlink_changes(self):
        directory = self.baseline / "outputs/profile-learning-fake/nested"
        directory.mkdir(parents=True)
        first = directory / "artifact.json"
        first.write_bytes(b"fixture")
        before = harness.snapshot_artifacts(self.baseline, expected_count=1)
        first.write_bytes(b"changed")
        self.assertNotEqual(before, harness.snapshot_artifacts(self.baseline, expected_count=1))
        extra = directory / "extra.json"
        extra.write_bytes(b"extra")
        with self.assertRaisesRegex(RuntimeError, "found 2"):
            harness.snapshot_artifacts(self.baseline, expected_count=1)
        extra.unlink()
        extra.symlink_to(first)
        with self.assertRaisesRegex(RuntimeError, "Symlink"):
            harness.snapshot_artifacts(self.baseline, expected_count=1)
        extra.unlink()
        (directory / "alias").symlink_to(directory, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "Symlink"):
            harness.snapshot_artifacts(self.baseline, expected_count=1)


class RunnerTests(unittest.TestCase):
    def synthetic_suite(self):
        return unittest.TestSuite(case(test_id, lambda t: None) for test_id in harness.AFFECTED_TESTS)

    def test_default_loads_only_exact_three_and_all_discovers_active_tests(self):
        original = list(sys.path)
        self.addCleanup(setattr, sys, "path", original)
        for selection in ("affected", "all"):
            loader = SimpleNamespace(errors=[], loadTestsFromNames=lambda ids: self.synthetic_suite(),
                                     discover=lambda start: self.synthetic_suite())
            with patch.object(harness.unittest, "TestLoader", return_value=loader):
                suite, ids = harness.load_suite(selection)
            self.assertEqual(ids, list(harness.AFFECTED_TESTS))
            self.assertEqual(suite.countTestCases(), 3)
        with patch.object(harness.unittest, "TestLoader") as factory:
            factory.return_value.errors = []
            factory.return_value.discover.return_value = self.synthetic_suite()
            harness.load_suite("all")
            factory.return_value.discover.assert_called_once_with(str(harness.ACTIVE_ROOT / "tests"))
            factory.return_value.loadTestsFromNames.assert_not_called()

    def test_missing_duplicate_targets_or_loader_errors_fail_in_all_suite(self):
        for suite in (unittest.TestSuite(), unittest.TestSuite([self.synthetic_suite(), self.synthetic_suite()])):
            loader = SimpleNamespace(errors=[], discover=lambda start: suite)
            with patch.object(harness.unittest, "TestLoader", return_value=loader), \
                    patch.object(sys, "path", list(sys.path)), self.assertRaisesRegex(RuntimeError, "Every exact"):
                harness.load_suite("all")
        loader = SimpleNamespace(errors=["broken import"], discover=lambda start: self.synthetic_suite())
        with patch.object(harness.unittest, "TestLoader", return_value=loader), \
                patch.object(sys, "path", list(sys.path)), self.assertRaisesRegex(RuntimeError, "broken import"):
            harness.load_suite("all")

    def test_cli_report_is_exclusive_actual_counts_and_separate_previous_full_result(self):
        with TemporaryDirectory() as folder:
            active = Path(folder)
            (active / "outputs").mkdir()
            output = active / "outputs/isolated-test-fixtures.json"
            adapter = SimpleNamespace(used={}, events=[])

            @contextmanager
            def context(test):
                adapter.used[test.id()] = adapter.used.get(test.id(), 0) + 1
                yield

            adapter.context = context
            with patch.object(harness, "ACTIVE_ROOT", active), \
                    patch.object(harness, "verify_environment", return_value={}), \
                    patch.object(harness, "verify_imports"), \
                    patch.object(harness, "verify_frozen_sources", return_value={"old.py": "sha"}), \
                    patch.object(harness, "snapshot_artifacts", return_value={"artifact": "sha"}), \
                    patch.object(harness, "FixtureAdapter", return_value=adapter), \
                    patch.object(harness, "load_suite", side_effect=lambda selection: (self.synthetic_suite(), list(harness.AFFECTED_TESTS))) as load, \
                    patch.object(sys, "stderr", io.StringIO()):
                self.assertEqual(harness.main(["--artifact-root", "/explicit/baseline"]), 0)
                report = json.loads(output.read_bytes())
                self.assertEqual(report["executed_tests"], list(harness.AFFECTED_TESTS))
                self.assertEqual(report["unittest"]["tests_run"], 3)
                self.assertEqual(report["adaptations"], dict.fromkeys(harness.AFFECTED_TESTS, 1))
                self.assertTrue(report["successful"])
                self.assertTrue(report["baseline_artifacts"]["unchanged"])
                self.assertTrue(report["frozen_sources_unchanged"])
                self.assertEqual(report["previous_raw_full_result"]["tests_run"], 921)
                self.assertEqual(report["previous_raw_full_result"]["failures"], 2)
                self.assertEqual(report["previous_raw_full_result"]["errors"], 1)
                load.assert_called_once_with("affected")
                raw = output.read_bytes()
                with self.assertRaises(FileExistsError):
                    harness.main(["--artifact-root", "/explicit/baseline"])
                self.assertEqual(output.read_bytes(), raw)

    def test_cli_requires_explicit_artifact_root(self):
        with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
            harness.main([])

    def test_cli_records_real_failure_integrity_error_and_interrupt_without_green_claim(self):
        for mode in ("assertion", "integrity", "interrupt"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                active = Path(folder)
                (active / "outputs").mkdir()
                output = active / "outputs/isolated-test-fixtures.json"
                adapter = SimpleNamespace(used={}, events=[])

                @contextmanager
                def context(test):
                    adapter.used[test.id()] = adapter.used.get(test.id(), 0) + 1
                    yield

                def body(test):
                    if mode == "assertion":
                        test.fail("real assertion remains a failure")
                    if mode == "interrupt":
                        raise KeyboardInterrupt("real interruption")

                adapter.context = context
                suite = unittest.TestSuite(case(test_id, body) for test_id in harness.AFFECTED_TESTS)
                snapshots = [{"artifact": "before"}, {"artifact": "changed" if mode == "integrity" else "before"}]
                with patch.object(harness, "ACTIVE_ROOT", active), \
                        patch.object(harness, "verify_environment", return_value={}), \
                        patch.object(harness, "verify_imports"), \
                        patch.object(harness, "verify_frozen_sources", return_value={"old.py": "sha"}), \
                        patch.object(harness, "snapshot_artifacts", side_effect=snapshots), \
                        patch.object(harness, "FixtureAdapter", return_value=adapter), \
                        patch.object(harness, "load_suite", return_value=(suite, list(harness.AFFECTED_TESTS))), \
                        patch.object(sys, "stderr", io.StringIO()):
                    if mode == "interrupt":
                        with self.assertRaises(KeyboardInterrupt):
                            harness.main(["--artifact-root", "/explicit/baseline"])
                    else:
                        self.assertEqual(harness.main(["--artifact-root", "/explicit/baseline"]), 1)
                report = json.loads(output.read_bytes())
                self.assertFalse(report["successful"])
                if mode == "assertion":
                    self.assertEqual(len(report["unittest"]["failures"]), 3)
                    self.assertEqual(report["unittest"]["tests_run"], 3)
                else:
                    self.assertTrue(report["harness_errors"])


if __name__ == "__main__":
    unittest.main()
