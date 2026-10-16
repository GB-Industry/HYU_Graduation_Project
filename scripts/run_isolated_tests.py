#!/usr/bin/env python3
"""Test-only adapters for three environment-bound, byte-frozen legacy tests.

Use the historical runtime with PYTHONPATH=<active>/src:<active> and -B, e.g.:
  <artifact-root>/.venv/bin/python -B scripts/run_isolated_tests.py \
      --artifact-root /home/yuchan/Desktop/project/boulder_prototype-stage6

The default suite runs ONLY the three affected tests, without native episodes.
--suite all explicitly opts into discovery of the active worktree's full suite.
Original production/test bytes are bound by held-out evaluation manifests, so
fixture relocation belongs here, not in legacy tests or production ROOT logic.
This is not an evaluation adapter and does not certify new scientific evidence.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import unittest
from unittest.mock import patch


ACTIVE_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = Path("/home/yuchan/Desktop/project/boulder_prototype-stage6")
BASELINE_COMMIT = "10d438d97df51e22298f8a756e5e72749de3faf0"
FROZEN_PATHS = ("src", "scripts", "tests", "configs/ppo_pilot.json", "pyproject.toml",
                "requirements.txt", "requirements-ppo.in", "requirements-ppo.lock")
ARTIFACT_TEST = ("test_profile_evaluation.FreezeAndResumeTests."
                 "test_common_real_artifacts_read_only_no_future_ppo_dependency_or_torch")
RESUME_TESTS = tuple("test_validate_morphology_envelope.ValidateMorphologyEnvelopeTests." + name for name in (
    "test_resume_executes_only_missing_cases_once",
    "test_resume_reaudits_read_only_and_preserves_generation_provenance_without_nesting"))
AFFECTED_TESTS = (ARTIFACT_TEST, *RESUME_TESTS)
PREVIOUS_RAW_FULL_RESULT = {
    "source": "User-reported previous raw unittest run, NOT rerun or relabeled by this harness",
    "tests_run": 921, "elapsed_s": 12130.155, "passed": 917,
    "failures": 2, "errors": 1, "skipped": 1,
}


def checked_path(path):
    path = Path(path).absolute()
    if path.resolve() != path or any(p.is_symlink() for p in (path, *path.parents)):
        raise RuntimeError(f"Symlink/noncanonical path forbidden: {path}")
    return path


def verify_imports(active, modules=None):
    """Reject both outside-active imports and same-root module/name mismatches."""
    if modules is None:
        importlib.import_module("boulder_v1")
        modules = sys.modules
    expected_package = active / "src/boulder_v1/__init__.py"
    package = modules.get("boulder_v1")
    if package is None or checked_path(package.__file__) != expected_package:
        raise RuntimeError("boulder_v1 package must come from active/src")
    for name, module in tuple(modules.items()):
        if module is None:
            continue
        if name in ("scripts", "tests"):
            paths = getattr(module, "__path__", ())
            if not paths or any(checked_path(p) != active / name for p in paths):
                raise RuntimeError(f"Package outside active root: {name}")
            continue
        if name == "boulder_v1" or name.startswith("boulder_v1."):
            expected = active / "src" / Path(*name.split("."))
        elif name.startswith(("scripts.", "tests.")):
            expected = active / Path(*name.split("."))
        elif name.startswith("test_") or name == "foundation_fixture_control":
            expected = active / "tests" / name
        else:
            continue
        expected = expected / "__init__.py" if hasattr(module, "__path__") else expected.with_suffix(".py")
        if not getattr(module, "__file__", None) or checked_path(module.__file__) != expected:
            raise RuntimeError(f"Import path/name mismatch: {name}")
    return str(expected_package)


def verify_environment(artifact_root, active=ACTIVE_ROOT):
    active, baseline = checked_path(active), checked_path(artifact_root)
    if active == baseline or baseline != ARTIFACT_ROOT or not active.is_dir() or not baseline.is_dir():
        raise RuntimeError("Use the explicitly declared, independent historical --artifact-root")
    runtime = baseline / ".venv/bin/python"
    checked_path(runtime.parent)
    # The executable itself is normally a venv symlink. Do NOT resolve it to the
    # shared CPython binary, which would accept unrelated virtual environments.
    if (Path(sys.executable).absolute() != runtime or Path(sys.prefix).absolute() != runtime.parents[1]
            or not runtime.is_file() or not os.access(runtime, os.X_OK)):
        raise RuntimeError(f"Use the actual historical runtime: {runtime}")
    if Path.cwd() != active:
        raise RuntimeError("Run from the active worktree, never the artifact worktree")
    declared = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if str(active / "src") not in declared or str(active) not in declared:
        raise RuntimeError("Explicit PYTHONPATH must include active/src and active")
    return {"python": sys.executable, "prefix": sys.prefix,
            "package_file": verify_imports(active), "python_version": sys.version}


def verify_frozen_sources(active, baseline):
    tree = subprocess.run(["git", "ls-tree", "-r", BASELINE_COMMIT, "--", *FROZEN_PATHS],
                          cwd=active, check=True, capture_output=True, text=True).stdout
    hashes = {}
    for line in tree.splitlines():
        header, name = line.split("\t", 1)
        mode, kind, oid = header.split()
        if kind != "blob" or mode not in ("100644", "100755") or Path(name).is_absolute() or ".." in Path(name).parts:
            raise RuntimeError("Unexpected frozen Git tree entry")
        digests = []
        for root in (active, baseline):
            path = checked_path(root / name)
            if not path.is_file():
                raise RuntimeError(f"Missing/nonregular frozen source: {path}")
            data = path.read_bytes()
            blob = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
            if hashlib.sha1(blob).hexdigest() != oid:
                raise RuntimeError(f"Frozen {BASELINE_COMMIT} bytes changed: {path}")
            digests.append(hashlib.sha256(data).hexdigest())
        hashes[name] = digests[0]
    required = {"scripts/evaluate_profile_learning.py", "scripts/validate_transfers.py",
                "tests/test_profile_evaluation.py", "tests/test_validate_morphology_envelope.py"}
    if not required.issubset(hashes):
        raise RuntimeError("Missing original production/test blobs in baseline tree")
    return hashes


def snapshot_artifacts(baseline, expected_count=312):
    """Hash every file in all historical profile-learning-* output trees."""
    outputs = checked_path(baseline / "outputs")
    hashes = {}
    for directory in sorted(outputs.glob("profile-learning-*")):
        checked_path(directory)
        if not directory.is_dir():
            raise RuntimeError(f"Expected artifact directory: {directory}")
        for parent, directories, files in os.walk(directory, followlinks=False):
            for name in directories:
                checked_path(Path(parent) / name)
            for name in sorted(files):
                path = checked_path(Path(parent) / name)
                if not path.is_file():
                    raise RuntimeError(f"Nonregular artifact: {path}")
                hashes[str(path.relative_to(baseline))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(hashes) != expected_count:
        raise RuntimeError(f"Expected {expected_count} baseline profile artifact files, found {len(hashes)}")
    return dict(sorted(hashes.items()))


class FixtureAdapter:
    def __init__(self, active, baseline, log=None):
        self.active, self.baseline = active, baseline
        self.log = sys.stderr if log is None else log
        self.used = {}
        self.events = []

    @contextmanager
    def context(self, test):
        test_id = test.id()
        if test_id not in AFFECTED_TESTS:
            yield
            return
        verify_environment(self.baseline, self.active)
        frozen = verify_frozen_sources(self.active, self.baseline)
        module_name, class_name, method = test_id.split(".")
        test_module = importlib.import_module(module_name)
        if (test.__class__ is not getattr(test_module, class_name, None)
                or test.__class__.__module__ != module_name or test._testMethodName != method):
            raise RuntimeError(f"Adapter target identity mismatch: {test_id}")
        if test_id == ARTIFACT_TEST:
            module = importlib.import_module("scripts.evaluate_profile_learning")
            if test_module.evaluation is not module or module.ROOT != self.active:
                raise RuntimeError("Artifact test must import the active evaluator with its own ROOT")
            attribute, value = "ROOT", self.baseline
        else:
            study = importlib.import_module("scripts.validate_morphology_envelope")
            module = importlib.import_module("scripts.validate_transfers")
            if test_module.study is not study or study.ROOT != self.active or module.ROOT != self.active:
                raise RuntimeError("Synthetic resume outputs must remain under the active ROOT")
            attribute, value = "CANONICAL_PYTHON", sys.executable
        event = {"test_id": test_id, "module": module.__name__, "attribute": attribute,
                 "original": str(getattr(module, attribute)), "adapted": str(value),
                 "artifact_root_explicit": str(self.baseline), "frozen_source_count": len(frozen)}
        before = snapshot_artifacts(self.baseline) if test_id == ARTIFACT_TEST else None
        if before is not None:
            event["baseline_artifacts"] = {"before": before}
        self.events.append(event)
        print(f"[test-only fixture] {test_id}: {module.__name__}.{attribute}={value}; "
              f"explicit --artifact-root={self.baseline}", file=self.log)
        with ExitStack() as stack:
            stack.enter_context(patch.object(module, attribute, value))
            self.used[test_id] = self.used.get(test_id, 0) + 1
            try:
                yield
            finally:
                # ExitStack restores globals even if checksum verification fails.
                if before is not None:
                    after = snapshot_artifacts(self.baseline)
                    event["baseline_artifacts"].update(after=after, unchanged=before == after)
                    if before != after:
                        raise RuntimeError("Read-only fixture test mutated baseline artifacts")


class FixtureResult(unittest.TextTestResult):
    """Start after class fixtures, before setUp; exit after all case cleanups.

    Leave the original TestSuite and TestCase objects/classes/IDs untouched so
    unittest still owns class/module fixtures, skips, subtests and failure counts.
    """
    def __init__(self, *args, adapter):
        super().__init__(*args)
        self.adapter = adapter
        self.executed_tests = []
        self._contexts = {}

    def startTest(self, test):
        super().startTest(test)
        self.executed_tests.append(test.id())
        stack = ExitStack()
        try:
            stack.enter_context(self.adapter.context(test))
        except BaseException:
            self.addError(test, sys.exc_info())
            super().stopTest(test)
            raise
        self._contexts[id(test)] = stack

    def stopTest(self, test):
        try:
            self._contexts.pop(id(test)).close()
        except Exception:
            # A fixture integrity error is additional evidence, not a replacement
            # for an existing assertion failure, error, skip or subtest outcome.
            self.addError(test, sys.exc_info())
        finally:
            super().stopTest(test)


def suite_ids(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from suite_ids(test)
        else:
            yield test.id()


def load_suite(selection, active=ACTIVE_ROOT):
    if selection not in ("affected", "all"):
        raise ValueError("Unknown suite")
    sys.path.insert(0, str(active / "tests"))
    loader = unittest.TestLoader()
    suite = (loader.loadTestsFromNames(AFFECTED_TESTS) if selection == "affected"
             else loader.discover(str(active / "tests")))
    if loader.errors:
        raise RuntimeError("Test loading failed:\n" + "\n".join(loader.errors))
    ids = list(suite_ids(suite))
    if any(ids.count(target) != 1 for target in AFFECTED_TESTS):
        raise RuntimeError("Every exact fixture adapter target must appear once, including in --suite all")
    if selection == "affected" and ids != list(AFFECTED_TESTS):
        raise RuntimeError("Affected suite must contain only the three exact targets")
    return suite, ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--suite", choices=("affected", "all"), default="affected")
    parser.add_argument("--report", type=Path, default=ACTIVE_ROOT / "outputs/isolated-test-fixtures.json",
                        help="exclusive new JSON file directly under active outputs")
    args = parser.parse_args(argv)
    output = checked_path(args.report)
    if output.parent != checked_path(ACTIVE_ROOT / "outputs") or output.suffix != ".json":
        parser.error("report must be a new JSON file directly under active outputs")
    report = {"suite": args.suite, "active_root": str(ACTIVE_ROOT),
              "artifact_root": str(args.artifact_root), "artifact_root_explicit": True,
              "baseline_commit": BASELINE_COMMIT, "previous_raw_full_result": PREVIOUS_RAW_FULL_RESULT,
              "scope": "Test fixture relocation only; no new full-suite or scientific validity claim",
              "selected_tests": [], "executed_tests": [], "adaptations": {}, "adapter_events": [],
              "harness_errors": []}
    result = None
    adapter = FixtureAdapter(ACTIVE_ROOT, args.artifact_root)
    started = time.monotonic()
    # Reserve exclusively BEFORE running tests. Never overwrite an earlier report.
    with output.open("x", encoding="utf-8") as stream:
        try:
            report["runtime"] = verify_environment(args.artifact_root)
            report["frozen_sources_before"] = verify_frozen_sources(ACTIVE_ROOT, args.artifact_root)
            report["baseline_artifacts"] = {"before": snapshot_artifacts(args.artifact_root)}
            suite, report["selected_tests"] = load_suite(args.suite)
            verify_imports(ACTIVE_ROOT)

            def make_result(*arguments):
                nonlocal result
                result = FixtureResult(*arguments, adapter=adapter)
                return result

            unittest.TextTestRunner(verbosity=2, resultclass=make_result).run(suite)
        except BaseException as failure:
            report["harness_errors"].append(traceback.format_exc())
            print(report["harness_errors"][-1], file=sys.stderr)
            if not isinstance(failure, Exception):
                raise
        finally:
            if "frozen_sources_before" in report:
                try:
                    report["frozen_sources_after"] = verify_frozen_sources(ACTIVE_ROOT, args.artifact_root)
                    report["frozen_sources_unchanged"] = report["frozen_sources_before"] == report["frozen_sources_after"]
                    if not report["frozen_sources_unchanged"]:
                        raise RuntimeError("Frozen source inventory changed")
                except Exception:
                    report["harness_errors"].append(traceback.format_exc())
            if "baseline_artifacts" in report:
                try:
                    evidence = report["baseline_artifacts"]
                    evidence["after"] = snapshot_artifacts(args.artifact_root)
                    evidence["unchanged"] = evidence["before"] == evidence["after"]
                    if not evidence["unchanged"]:
                        raise RuntimeError("Baseline profile artifact inventory changed")
                except Exception:
                    report["harness_errors"].append(traceback.format_exc())
            report.update(adaptations=adapter.used, adapter_events=adapter.events,
                          elapsed_s=time.monotonic() - started)
            if result is not None:
                report["executed_tests"] = result.executed_tests
                report["unittest"] = {
                    "tests_run": result.testsRun, "successful": result.wasSuccessful(),
                    "failures": [{"test_id": t.id(), "traceback": text} for t, text in result.failures],
                    "errors": [{"test_id": t.id(), "traceback": text} for t, text in result.errors],
                    "skipped": [{"test_id": t.id(), "reason": reason} for t, reason in result.skipped],
                    "expected_failures": [{"test_id": t.id(), "traceback": text} for t, text in result.expectedFailures],
                    "unexpected_successes": [t.id() for t in result.unexpectedSuccesses],
                }
                if any(adapter.used.get(target) != 1 for target in AFFECTED_TESTS):
                    report["harness_errors"].append("Not all three exact fixture adapters were used once")
            report["successful"] = bool(result is not None and result.wasSuccessful() and not report["harness_errors"])
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        print(f"Isolated fixture report: {output} (successful={report['successful']})", file=sys.stderr)
    return 0 if report["successful"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
