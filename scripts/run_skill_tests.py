#!/usr/bin/env python3
"""Full current-source native unittest discovery, NOT historical-byte certification.

Run from the active root with stage6/.venv/bin/python -B and explicit
PYTHONPATH=<active>/src:<active>. Apply the four-hour deadline externally.
Sources must be finalized before this run and any physical manifest freeze.
"""
from contextlib import contextmanager
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import unittest
from unittest.mock import patch

from scripts import run_isolated_tests as h


ACTIVE_ROOT = Path(__file__).resolve().parents[1]
EXCLUSIONS = {
    h.ARTIFACT_TEST:
        "Requires historical profile-learning manifests/checkpoints and their old source bytes, not current-source evidence.",
    "test_generalization_evaluation.ProvenanceTests."
    "test_old_core_and_artifact_checksums_readonly_without_any_model_loading":
        "Certifies 35 historical core blobs plus archived checkpoint checksums; current opt-in physics is not byte-identical.",
    "test_adaptive_discovery.ImportAndWorkerTests."
    "test_actual_v2_preregistration_preserves_v1_files_cases_and_verified_cost_read_only":
        "Requires archived v1 adaptive-study outputs and frozen preregistration/source provenance absent from this scope.",
}
RUNTIME_REASON = "Bind the actual stage6 venv interpreter for synthetic resume provenance; no ROOT or production guard changes."


def filter_suite(suite):
    """Remove exact methods in place; preserve original cases, suites and fixtures."""
    suite._tests[:] = [filter_suite(test) if isinstance(test, unittest.TestSuite) else test
                       for test in suite if isinstance(test, unittest.TestSuite) or test.id() not in EXCLUSIONS]
    return suite


def snapshot_sources():
    def unreadable(error):
        raise error

    hashes = {}
    for name in ("src", "scripts", "tests"):
        root = h.checked_path(ACTIVE_ROOT / name)
        if not root.is_dir():
            raise RuntimeError(f"Missing current-source directory: {root}")
        for parent, directories, files in os.walk(root, followlinks=False, onerror=unreadable):
            directories[:] = sorted(d for d in directories if d != "__pycache__")
            for directory in directories:
                h.checked_path(Path(parent) / directory)
            for filename in sorted(files):
                path = h.checked_path(Path(parent) / filename)
                if not path.is_file():
                    raise RuntimeError(f"Nonregular current source: {path}")
                hashes[str(path.relative_to(ACTIVE_ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(hashes.items()))


def snapshot_imports():
    h.verify_imports(ACTIVE_ROOT)
    return {name: getattr(module, "__file__", None) or list(getattr(module, "__path__", ()))
            for name, module in sorted(sys.modules.copy().items())
            if name in ("boulder_v1", "scripts", "tests", "foundation_fixture_control")
            or name.startswith(("boulder_v1.", "scripts.", "tests.", "test_"))}


class RuntimeAdapter:
    def __init__(self):
        self.used = {}

    @contextmanager
    def context(self, test):
        test_id = test.id()
        if test_id not in h.RESUME_TESTS:
            yield
            return
        name, owner, method = test_id.split(".")
        module = importlib.import_module(name)
        if type(test) is not getattr(module, owner, None) or test._testMethodName != method:
            raise RuntimeError(f"Runtime adapter identity mismatch: {test_id}")
        transfers = importlib.import_module("scripts.validate_transfers")
        if transfers.ROOT != ACTIVE_ROOT or module.study.ROOT != ACTIVE_ROOT:
            raise RuntimeError("Resume outputs must remain under the active ROOT")
        with patch.object(transfers, "CANONICAL_PYTHON", sys.executable):
            self.used[test_id] = self.used.get(test_id, 0) + 1
            yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    output = h.checked_path(args.report)
    if output.parent != h.checked_path(ACTIVE_ROOT / "outputs") or output.suffix != ".json":
        parser.error("report must be a new JSON file directly under active outputs")
    report = {"scope": "Full current-source native discovery minus exactly three historical integration methods",
              "historical_byte_identity_certified": False,
              "historical_scope": "NOT byte-identical historical certification; historical assertions are unchanged",
              "active_root": str(ACTIVE_ROOT), "artifact_root": str(args.artifact_root),
              "selected_tests": [], "excluded_tests": EXCLUSIONS, "counts": {}, "harness_errors": [],
              "runtime_bindings": {"attribute": "scripts.validate_transfers.CANONICAL_PYTHON",
                                   "value": sys.executable, "method_reasons": dict.fromkeys(h.RESUME_TESTS, RUNTIME_REASON)}}
    result, adapter, started = None, RuntimeAdapter(), time.monotonic()
    # Reserve before discovery, never overwrite an earlier run's evidence.
    with output.open("x", encoding="utf-8") as stream:
        try:
            report["runtime"] = h.verify_environment(args.artifact_root, ACTIVE_ROOT)
            report["current_sources"] = {"before": snapshot_sources()}
            report["baseline_artifacts"] = {"before": h.snapshot_artifacts(args.artifact_root)}
            loader = unittest.TestLoader()
            suite = loader.discover(str(ACTIVE_ROOT / "tests"))
            if loader.errors:
                raise RuntimeError("Test discovery failed:\n" + "\n".join(loader.errors))
            ids = list(h.suite_ids(suite))
            if len(ids) != len(set(ids)) or any(ids.count(t) != 1 for t in (*EXCLUSIONS, *h.RESUME_TESTS)):
                raise RuntimeError("Discovery must contain unique IDs and every exact exclusion/runtime target once")
            filter_suite(suite)
            report["selected_tests"] = list(h.suite_ids(suite))
            report["counts"] = {"discovered": len(ids), "selected": len(report["selected_tests"]), "excluded": len(EXCLUSIONS)}
            report["imports"] = {"before": snapshot_imports()}
            print(f"Current-source discovery: {report['counts']}", file=sys.stderr)

            def make_result(*arguments):
                nonlocal result
                result = h.FixtureResult(*arguments, adapter=adapter)
                return result

            unittest.TextTestRunner(verbosity=2, resultclass=make_result).run(suite)
        except BaseException as failure:
            report["harness_errors"].append(traceback.format_exc())
            print(report["harness_errors"][-1], file=sys.stderr)
            if not isinstance(failure, Exception):
                raise
        finally:
            for key, snapshot in (("current_sources", snapshot_sources),
                                  ("baseline_artifacts", lambda: h.snapshot_artifacts(args.artifact_root))):
                if key not in report:
                    continue
                try:
                    evidence = report[key]
                    evidence["after"] = snapshot()
                    evidence["unchanged"] = evidence["before"] == evidence["after"]
                    if not evidence["unchanged"]:
                        raise RuntimeError(f"{key} content/inventory changed during the run")
                except Exception:
                    report["harness_errors"].append(traceback.format_exc())
            if "runtime" in report:
                try:
                    report.setdefault("imports", {})["after"] = snapshot_imports()
                except Exception:
                    report["harness_errors"].append(traceback.format_exc())
            report["runtime_bindings"]["counts"] = adapter.used
            report["elapsed_s"] = time.monotonic() - started
            if result is not None:
                report["executed_tests"] = result.executed_tests
                report["unittest"] = {"tests_run": result.testsRun, "successful": result.wasSuccessful(),
                    "unexpected_successes": [t.id() for t in result.unexpectedSuccesses]}
                for key in ("failures", "errors", "skipped", "expectedFailures"):
                    report["unittest"][key] = [{"test_id": t.id(), "reason" if key == "skipped" else "traceback": text}
                                              for t, text in getattr(result, key)]
                if adapter.used != dict.fromkeys(h.RESUME_TESTS, 1):
                    report["harness_errors"].append("Both exact resume runtime bindings must be used once")
            report["successful"] = bool(result is not None and result.wasSuccessful() and not report["harness_errors"])
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(f"Current-source report: {output} (successful={report['successful']})", file=sys.stderr)
    return 0 if report["successful"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
