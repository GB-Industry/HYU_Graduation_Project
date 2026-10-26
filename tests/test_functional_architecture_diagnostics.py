"""Stdlib fixtures only: CLI/provenance/math, never native or simulated success.

Run through the guarded reliability runner once this module is allowlisted.
These tests do not import application modules or other tests.
"""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import preflight_functional_architecture as diagnostics


class ArchitectureDiagnosticsTests(unittest.TestCase):
    def test_plan_is_reproducible_stdlib_only_and_selects_exact_four_benches(self):
        import builtins
        original = builtins.__import__
        def importing(name, *args, **kwargs):
            if name.split(".")[0] in ("mujoco", "numpy", "psutil", "boulder_v1", "torch", "tests"):
                raise AssertionError(f"Plan imported application/native code: {name}")
            return original(name, *args, **kwargs)
        with patch.object(builtins, "__import__", side_effect=importing), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(diagnostics.main(["--plan"]), 0)
            first = json.loads(out.getvalue())
            second = diagnostics.plan(diagnostics.ROOT / "configs/functional_climbing_engineering_v2.json")
        self.assertEqual(first, second)
        self.assertEqual([j["id"] for j in first["jobs"]], list(diagnostics.BENCHES))
        self.assertEqual(first["limits"]["wall_s"], 1800)
        self.assertEqual(first["limits"]["rss_bytes"], 2 * 1024**3)
        self.assertEqual(first["limits"]["blas_threads"], 1)
        self.assertEqual(first["native_steps"], 0)
        self.assertFalse(first["training"])

    def test_explicit_subset_cannot_expand_to_connected_jobs_or_repeat_benches(self):
        config = diagnostics.ROOT / "configs/functional_climbing_engineering_v2.json"
        result = diagnostics.plan(config, ["RF-bench-1ms"])
        self.assertEqual([j["id"] for j in result["jobs"]], ["RF-bench-1ms"])
        for invalid in ([], ["D-connected-2ms"], ["LF-bench-2ms"] * 2):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                diagnostics.plan(config, invalid)

    def test_output_must_be_new_and_cannot_target_old_campaign_or_another_workspace(self):
        for path in (diagnostics.OLD, diagnostics.OLD / "new-diagnostics", diagnostics.ROOT / "outputs",
                     diagnostics.ROOT / "scripts/new", Path("/tmp/opencode/new"),
                     diagnostics.ROOT / "outputs/new-approval", diagnostics.ROOT / "outputs/new-ledger"):
            with self.subTest(path=path), self.assertRaises((ValueError, FileExistsError)):
                diagnostics.checked_output(path)
        proposed = diagnostics.ROOT / "outputs/TEST_ONLY-architecture-no-write"
        with patch.object(Path, "exists", return_value=False):
            self.assertEqual(diagnostics.checked_output(proposed), proposed)
        with patch.object(Path, "exists", return_value=True), self.assertRaises(FileExistsError):
            diagnostics.checked_output(proposed)

    def test_inventory_uses_sorted_sha_two_spaces_relative_path_and_newline(self):
        root = Path("/TEST_ONLY-preservation")
        files = {root / "b/z.json": b"second", root / "a.json": b"first"}
        with patch.object(Path, "rglob", return_value=reversed(list(files))), \
                patch.object(Path, "resolve", lambda p: p), \
                patch.object(Path, "is_symlink", return_value=False), \
                patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "open", lambda p, *a, **k: io.BytesIO(files[p])), \
                patch.object(Path, "stat", lambda p: SimpleNamespace(st_size=len(files[p]))):
            result = diagnostics.inventory(root)
        text = "".join(f"{hashlib.sha256(files[p]).hexdigest()}  {p.relative_to(root).as_posix()}\n" for p in sorted(files))
        self.assertEqual(result["aggregate_sha256"], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual((result["file_count"], result["bytes"]), (2, 11))
        self.assertEqual(diagnostics.OLD_ANCHOR[:2], (122, 42_175_219))

    def test_exact_reject_vs_coordinated_accept_does_not_claim_native_proof(self):
        exact = SimpleNamespace(feasible=False, failure=dict(stage="reference", acceleration_rad_s2=-1144.41))
        coordinated = SimpleNamespace(feasible=True, failure=None)
        comparison = diagnostics.failure_comparison(exact, coordinated)
        self.assertTrue(comparison["exact_raw_root_rejected_at_reference"])
        self.assertTrue(comparison["coordinated_accepted"])
        self.assertFalse(comparison["native_proof"])
        exact.failure["stage"] = "geometry"
        coordinated.feasible = False
        comparison = diagnostics.failure_comparison(exact, coordinated)
        self.assertFalse(comparison["exact_raw_root_rejected_at_reference"])
        self.assertEqual(comparison["classification"], "COORDINATED_REJECTED")

    def test_accepted_maxima_use_incoming_reference_rates_not_physical_velocity(self):
        sample = SimpleNamespace(qd_ref=(99., .003, -.002),
            governor_state=SimpleNamespace(root_velocity_world=(.003, .004, 0., 0., 0., 0.)), metadata=dict(
                raw_root_reference_residuals=dict(LF=dict(position_m=.0001, rotation_rad=.0002),
                    RF=dict(position_m=.0003, rotation_rad=.0001)),
                governor_lag_m=.0004, governor_lag_rad=.0005, proposed_root_acceleration_world=(.03, .04, 0., 0., 0., 0.)))
        result = diagnostics.accepted_metrics(sample, (88., .001, -.001), (1, 2), .002)
        self.assertEqual(result["rate_max_rad_s"], .003)
        self.assertEqual(result["acceleration_max_rad_s2"], 1.)
        self.assertEqual(result["residual_position_max_m"], .0003)
        self.assertEqual(result["residual_rotation_max_rad"], .0002)
        self.assertEqual(result["governor_speed_m_s"], .005)
        self.assertEqual(result["governor_acceleration_m_s2"], .05)

    def test_nominal_green_preserves_engineering_gaps_and_never_becomes_dispatch_green(self):
        receipt = dict(complete=True, nominal_reference_feasible=True, native_dispatch_ready=False,
            gaps=["Missing continuous initial handoff", "Missing achieved tracking bound"])
        result = diagnostics.summarize({"LF": receipt}, ["LF"], errors=[], sources_unchanged=True,
            old_unchanged=True, witnesses_complete=True)
        self.assertTrue(result["complete"])
        self.assertTrue(result["jobs"]["LF"]["nominal_reference_feasible"])
        self.assertFalse(result["jobs"]["LF"]["native_dispatch_ready"])
        self.assertFalse(result["native_budget_request_ready"])
        self.assertEqual(len(result["gaps"]), 2)
        self.assertFalse(result["native_verified"])
        self.assertEqual(result["status"], "DIAGNOSTICS_COMPLETE_BLOCKED")

    def test_missing_receipts_changed_sources_preservation_and_resource_abort_fail_closed(self):
        receipt = dict(complete=True, nominal_reference_feasible=True, native_dispatch_ready=True, gaps=[])
        good = dict(errors=[], sources_unchanged=True, old_unchanged=True, witnesses_complete=True)
        for changes in (dict(errors=["WALL_CAP_EXCEEDED"]), dict(sources_unchanged=False),
                        dict(old_unchanged=False), dict(witnesses_complete=False)):
            with self.subTest(changes=changes):
                result = diagnostics.summarize({"LF": receipt}, ["LF"], **(good | changes))
                self.assertFalse(result["complete"])
                self.assertFalse(result["native_budget_request_ready"])
                self.assertTrue(result["jobs"]["LF"]["nominal_reference_feasible"])
                self.assertEqual(result["status"], "FAILED_CLOSED")
        self.assertFalse(diagnostics.summarize({}, ["LF"], **good)["complete"])
        self.assertFalse(diagnostics.summarize({}, [], **good)["native_budget_request_ready"])

    def test_resource_abort_retains_partial_receipts_and_summary_without_importing_application(self):
        from contextlib import ExitStack
        import builtins
        from unittest.mock import Mock
        from scripts import functional_climbing_support as support, run_reliability_tests as runner

        output = diagnostics.ROOT / "outputs/TEST_ONLY-no-diagnostic-write"
        old = dict(file_count=diagnostics.OLD_ANCHOR[0], bytes=diagnostics.OLD_ANCHOR[1],
            aggregate_sha256=diagnostics.OLD_ANCHOR[2], files_sha256=dict.fromkeys(
                ("manifest.json", "approval.json", "reports/0003.json"), "a" * 64) | {"execution.json": diagnostics.OLD_LEDGER})
        seal = {name + "_sha256": old["files_sha256"][path] for name, path in (
            ("manifest", "manifest.json"), ("approval", "approval.json"), ("report", "reports/0003.json"), ("ledger", "execution.json"))}
        state = SimpleNamespace(violations=[], coverage=[])
        calls, documents, original_import = [], {}, builtins.__import__
        def importing(name, *args, **kwargs):
            if name.split(".")[0] in ("boulder_v1", "numpy", "mujoco", "psutil", "torch"):
                raise AssertionError("Resource abort must precede application imports")
            return original_import(name, *args, **kwargs)
        budget = Mock()
        budget.__enter__ = Mock(side_effect=RuntimeError("RSS_CAP_EXCEEDED"))
        budget.__exit__ = Mock(return_value=False)
        with ExitStack() as stack:
            for owner, name, options in (
                (runner, "install_guards", dict(side_effect=lambda: calls.append("guards") or state)),
                (runner, "install_io_fence", dict(side_effect=lambda *a: calls.append("io"))),
                (runner, "guard_child_processes", dict(side_effect=lambda *a: calls.append("children"))),
                (runner, "source_hashes", dict(return_value={"src/TEST_ONLY.py": "b" * 64})),
                (diagnostics, "inventory", dict(return_value=old)),
                (diagnostics, "checked_output", dict(return_value=output)),
                (support, "ResourceBudget", dict(return_value=budget)),
                (support, "file_sha", dict(return_value="c" * 64)),
                (support, "read_json", dict(side_effect=lambda p: seal if p.name == "0003.json" and p.parent.name == "seals" else {})),
                (support, "write_json", dict(side_effect=lambda p, v: documents.setdefault(p.name, v))),
                (Path, "mkdir", dict(return_value=None)),
                (Path, "iterdir", dict(return_value=iter(()))),
                (diagnostics.sys, "addaudithook", dict(return_value=None)),
                (builtins, "__import__", dict(side_effect=importing)),
            ):
                stack.enter_context(patch.object(owner, name, **options))
            stack.enter_context(patch.dict(diagnostics.os.environ))
            stack.enter_context(patch.object(diagnostics.sys, "dont_write_bytecode", True))
            result = diagnostics.run(dict(config="TEST_ONLY", config_sha256="c" * 64,
                jobs=[dict(id="LF-bench-2ms")]), output)
        self.assertEqual(calls, ["guards", "io", "children"])
        self.assertEqual(result, 1)
        self.assertIn("sources-before.json", documents)
        self.assertIn("preservation-after.json", documents)
        self.assertFalse(documents["summary.json"]["complete"])
        self.assertIn("RSS_CAP_EXCEEDED", " ".join(documents["summary.json"]["errors"]))
        self.assertFalse(documents["summary.json"]["native_budget_request_ready"])


if __name__ == "__main__":
    unittest.main()
