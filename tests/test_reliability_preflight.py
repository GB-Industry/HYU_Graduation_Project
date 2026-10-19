"""Small report/guard contracts; never run the expensive historical preflight."""
import ast
from contextlib import ExitStack
from dataclasses import dataclass
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import preflight_physical_reliability as preflight
from scripts.run_reliability_tests import GuardState, NonphysicalViolation


class ReliabilityPreflightTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))

    def test_checkpoint_bytes_are_hashed_not_deserialized(self):
        path = self.folder / "preserved.zip"
        payload = b"Not an archive or a model"
        with patch.object(Path, "open", new=lambda *a, **k: io.BytesIO(payload)), \
                patch.object(np, "load", new=lambda *a, **k: self.fail("No archive loading for hashes")):
            self.assertEqual(preflight.file_digest(path), hashlib.sha256(payload).hexdigest())

    def test_receipt_payload_checksum_rejects_mutations(self):
        payload = {"value": 1, "native_verified": False}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        path = self.folder / "receipt.json"
        path.write_text(json.dumps(payload | {"payload_sha256": digest}))
        self.assertEqual(preflight.read_json(path)["value"], 1)
        path.write_text(json.dumps(payload | {"value": 2, "payload_sha256": digest}))
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            preflight.read_json(path)

    def test_output_paths_are_active_canonical_json_only(self):
        root = self.folder / "work"
        root.mkdir()
        with patch.object(preflight, "ROOT", root):
            valid = root / "outputs/preflight/report.json"
            self.assertEqual(preflight.checked_output(valid), valid)
            for path in (self.folder / "archive/report.json", root / "src/report.json", valid.with_suffix(".zip")):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    preflight.checked_output(path)
            (root / "outputs").mkdir()
            (root / "outputs/link").symlink_to(self.folder, target_is_directory=True)
            with self.assertRaises(ValueError):
                preflight.checked_output(root / "outputs/link/report.json")

    def test_grid_is_bounded_divisible_and_not_silently_retimed(self):
        for grid in (.002, .004, .008, .01, .02):
            self.assertEqual(preflight.validate_grid(grid), grid)
        for grid in (True, 0., .001, .003, .006, .021, float("nan"), float("inf")):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                preflight.validate_grid(grid)

    def test_frozen_source_audit_allows_only_named_intentional_changes(self):
        changed = "src/boulder_v1/motion_support.py"
        unchanged = "src/boulder_v1/contact.py"
        frozen = {changed: "old", unchanged: "same", "tests/old.py": "irrelevant"}
        rows = preflight.audit_sources(frozen, {changed: "new", unchanged: "same", "src/new.py": "added"})
        self.assertFalse(rows[changed]["unchanged"])
        self.assertTrue(rows[changed]["intentional_change"])
        self.assertTrue(rows[unchanged]["unchanged"])
        self.assertEqual(len(rows), 2)
        for current in ({changed: "new", unchanged: "unexpected"}, {changed: "new"}, {unchanged: "same"}):
            with self.assertRaisesRegex(ValueError, "Unexpected change/missing"):
                preflight.audit_sources(frozen, current)
        self.assertTrue(preflight.audit_sources({"src/boulder_v1/contact_ik.py": "old"},
            {"src/boulder_v1/contact_ik.py": "workspace-opt-in"})["src/boulder_v1/contact_ik.py"]["intentional_change"])

    def test_inventory_requires_all_362_paths_and_only_registered_output_roots(self):
        history = self.folder / "history"
        history.mkdir()
        old_root = Path("/historical/worktree")
        preserved = {str(old_root / "outputs" / f"frozen-{i}.zip"): "fixed" for i in range(362)}
        def receipt(path):
            return {"active_root": str(old_root)} if Path(path).name == "manifest.json" else {"files_sha256": preserved}
        with patch.object(preflight, "read_json", new=receipt), patch.object(preflight, "file_digest", new=lambda path: "fixed"):
            _, expected = preflight.input_inventory(history)
            self.assertTrue(all(p.is_relative_to(history) for p in expected))
            self.assertTrue(all(history / f"frozen-{i}.zip" in expected for i in range(362)))
            external = preflight.ROOT.with_name("boulder_prototype-stage6") / "outputs/historical.zip"
            preserved[str(external)] = preserved.pop(str(old_root / "outputs/frozen-361.zip"))
            _, expected = preflight.input_inventory(history)
            self.assertIn(external, expected)
            preserved[str(old_root / "outputs/../escape.zip")] = preserved.pop(str(old_root / "outputs/frozen-0.zip"))
            with self.assertRaisesRegex(ValueError, "Noncanonical"):
                preflight.input_inventory(history)
            preserved.pop(str(old_root / "outputs/../escape.zip"))
            with self.assertRaisesRegex(ValueError, "362"):
                preflight.input_inventory(history)

    def test_independent_force_checks_reject_capacity_friction_motor_and_root_excess(self):
        force = np.array((0., 0., 10., 0., 0., 1., 0., 0., 1.))
        rows = np.zeros((1, 9)); rows[0, 2] = 1.
        problem = dict(root=np.vstack((np.tile(np.eye(3), (1, 3)), np.zeros((3, 9)))),
            root_bias=np.array((0., 0., 12., 0., 0., 0.)), foot_constraints={0: (np.eye(3), .9)},
            hand_capacities={1: 10., 2: 10.}, motor_rows=rows, motor_bias=np.array((12.,)), motor_limits=np.array((2.,)))
        metrics = preflight.force_metrics(problem, force)
        self.assertTrue(metrics["statically_admissible"])
        self.assertFalse(metrics["native_verified"])
        self.assertEqual(metrics["motor_utilization_max"], 1.)
        for update in ({"hand_capacities": {1: .5, 2: 10.}}, {"motor_limits": np.array((1.,))},
                       {"root_bias": problem["root_bias"] + np.array((1e-7, 0., 0., 0., 0., 0.))}):
            self.assertFalse(preflight.force_metrics(problem | update, force)["statically_admissible"])
        diagonal = np.array((6., 6., 10., -3., -3., 1., -3., -3., 1.))
        self.assertLess(np.linalg.norm(diagonal[:2]), .9 * diagonal[2])
        self.assertFalse(preflight.force_metrics(problem, diagonal)["statically_admissible"])

    def test_readiness_requires_native_grid_complete_support_and_geometry(self):
        geometry = [{"layout": "legacy", "geometry": {"feasible": False}},
                    {"layout": "outboard", "geometry": {"feasible": True}}]
        path = dict(native_grid=True, feasible=True, support=dict(feasible=True, samples_checked=10, total_poses=10))
        self.assertTrue(preflight.native_ready({"case": path}, geometry))
        for value in (path | {"native_grid": False}, path | {"feasible": False}, path | {"support": None},
                      path | {"support": dict(feasible=True, samples_checked=64, total_poses=9001)}):
            self.assertFalse(preflight.native_ready({"case": value}, geometry))
        self.assertFalse(preflight.native_ready({}, geometry))
        self.assertFalse(preflight.native_ready({"case": path}, []))
        self.assertFalse(preflight.native_ready({"case": path}, [{"layout": "outboard", "geometry": {"feasible": False}}]))

    def test_serialization_handles_only_value_objects_and_rejects_nonfinite(self):
        @dataclass(frozen=True)
        class Frame:
            position: tuple
        value = MappingProxyType({"frame": Frame((1., 2., 3.)), "array": np.array((1., 2.))})
        encoded = json.dumps(value, default=preflight.json_default, allow_nan=False)
        self.assertEqual(json.loads(encoded)["array"], [1., 2.])
        with self.assertRaises(TypeError):
            json.dumps(object(), default=preflight.json_default)
        with self.assertRaises(ValueError):
            json.dumps({"bad": float("nan")}, default=preflight.json_default, allow_nan=False)

    def test_sampled_peak_is_not_inherited_high_water_and_has_initial_final_samples(self):
        values = SimpleNamespace(rss=100, now=0.)
        process = SimpleNamespace(pid=123, memory_info=lambda: SimpleNamespace(rss=values.rss))
        with patch.object(preflight.resource, "getrusage", new=lambda *args: SimpleNamespace(ru_maxrss=9_999_999)):
            budget = preflight.ResourceBudget(process=process, clock=lambda: values.now)
        budget.sample(); values.rss = 150; budget.sample(); values.rss = 90; budget.sample()
        metrics = budget.metrics()
        self.assertEqual((metrics["initial_rss_bytes"], metrics["peak_rss_bytes"], metrics["final_rss_bytes"]), (100, 150, 90))
        self.assertEqual(metrics["inherited_ru_maxrss_bytes"], 9_999_999 * 1024)
        self.assertEqual(metrics["rss_samples"], 3)
        self.assertEqual(metrics["rss_sample_interval_s"], .02)
        self.assertEqual(metrics["rss_pid"], 123)
        self.assertIsNone(budget.exceeded)
        budget.check()

    def test_sampler_thread_takes_real_process_samples_without_models(self):
        with preflight.ResourceBudget() as budget:
            time.sleep(.045)
        self.assertGreaterEqual(budget.samples, 3)
        self.assertGreaterEqual(budget.peak, budget.initial)
        self.assertGreaterEqual(budget.peak, budget.final)
        self.assertGreater(budget.initial, 0)
        self.assertFalse(budget.thread.is_alive())
        self.assertIsNone(budget.exceeded)

    def test_resource_caps_are_sticky_and_stop_next_stage_without_retry(self):
        values = SimpleNamespace(rss=2 * 1024**3 + 1, now=0.)
        process = SimpleNamespace(pid=123, memory_info=lambda: SimpleNamespace(rss=values.rss))
        budget = preflight.ResourceBudget(process=process, clock=lambda: values.now)
        budget.sample(); values.rss = 1; budget.sample(); calls = []
        with self.assertRaisesRegex(preflight.BudgetExceeded, "RSS_CAP_EXCEEDED"):
            budget.run(lambda: calls.append("must not run"))
        self.assertEqual(calls, [])
        budget = preflight.ResourceBudget(wall_s=1., process=process, clock=lambda: values.now)
        values.now = 2.
        with self.assertRaisesRegex(preflight.BudgetExceeded, "WALL_CAP_EXCEEDED"):
            budget.check()
        for kwargs in ({"wall_s": 0.}, {"rss_gib": -1.}, {"wall_s": float("inf")}, {"rss_gib": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                preflight.ResourceBudget(**kwargs)

    def test_sampler_failure_fails_closed(self):
        def unavailable():
            raise OSError("synthetic sampler failure")
        budget = preflight.ResourceBudget(process=SimpleNamespace(pid=123, memory_info=unavailable))
        budget.sample()
        with self.assertRaisesRegex(preflight.BudgetExceeded, "RSS_SAMPLER_FAILED"):
            budget.check()

    def test_metrics_csv_separates_sampled_rss_from_kernel_diagnostic(self):
        stream = io.StringIO()
        preflight.write_metrics_csv(stream, {"peak_rss_bytes": 150, "inherited_ru_maxrss_bytes": 999999,
                                            "complete": False, "native_verified": False})
        rows = {r["metric"]: r["value"] for r in csv.DictReader(io.StringIO(stream.getvalue()))}
        self.assertEqual(rows["peak_rss_bytes"], "150")
        self.assertEqual(rows["inherited_ru_maxrss_bytes"], "999999")
        self.assertEqual(rows["native_verified"], "False")

    def test_workspace_and_canonical_bench_contracts_are_explicit_without_running_paths(self):
        tree = ast.parse(Path(preflight.__file__).read_text())
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        derivative = functions["derivative_case"]
        allocations = [n for n in ast.walk(derivative) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Name) and n.func.id == "FootReferenceWorkspace"]
        solves = [n for n in ast.walk(derivative) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Name) and n.func.id == "solve_foot_reference"]
        self.assertEqual(len(allocations), 1)
        self.assertEqual(len(solves), 1)
        self.assertEqual(next(k.value.id for k in solves[0].keywords if k.arg == "workspace"), "workspace")
        self.assertLess(allocations[0].lineno, min(n.lineno for n in ast.walk(derivative) if isinstance(n, ast.For)))
        bench = ast.unparse(functions["bench_case"])
        self.assertIn("make_foot_transfer_fixture()", bench)
        self.assertIn("position=(-left.position[0]", bench)
        self.assertIn("FootPathSpec().retimed(2.0)", bench)
        self.assertIn("np.zeros(model.nv)", bench)
        self.assertIn("c != 850.0", bench)
        self.assertNotIn("initialize_static_reference", bench)
        self.assertNotIn("NativeClimbingSession", bench)
        generic = ast.unparse(functions["assess_path"])
        self.assertIn("source_pair=", generic)
        self.assertIn("target_pair=", generic)
        self.assertIn("max_samples=64", generic)

    def test_project_imports_are_lazy_and_guard_installation_precedes_analysis(self):
        tree = ast.parse(Path(preflight.__file__).read_text())
        self.assertFalse(any(isinstance(n, ast.ImportFrom) and (n.module or "").startswith("boulder_v1") for n in tree.body))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        calls = {n.func.id: n.lineno for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        self.assertLess(calls["install_guards"], calls["build_report"])
        self.assertNotIn("install_io_fence", calls)
        loads = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "np" and n.func.attr == "load"]
        self.assertEqual(len(loads), 1)
        self.assertIn("trajectory.npz", ast.unparse(loads[0]))
        self.assertIn("allow_pickle=False", ast.unparse(loads[0]))

    def test_main_guards_before_callbacks_and_publishes_exclusively(self):
        root, history = self.folder / "work", self.folder / "history"
        root.mkdir(); history.mkdir(); events = []
        def runtime():
            events.append("runtime"); return {"synthetic": True}
        def guards():
            events.append("guards"); return SimpleNamespace(phase=None)
        def report(*args):
            self.assertEqual(events[-2:], ["runtime", "guards"])
            events.append("report")
            return {"complete": True, "native_verified": False}
        with ExitStack() as stack:
            for name, value in (("ROOT", root), ("runtime_identity", runtime), ("install_guards", guards), ("build_report", report)):
                stack.enter_context(patch.object(preflight, name, new=value))
            output = root / "outputs/check/report.json"
            csv_path = output.with_suffix(".metrics.csv")
            args = ["--evidence-root", str(history), "--output", str(output), "--skip-paths", "--metrics-csv", str(csv_path)]
            self.assertEqual(preflight.main(args), 0)
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                preflight.main(args)
            self.assertEqual(output.read_bytes(), before)
            self.assertEqual(events.count("report"), 1)
            value = json.loads(before)
            self.assertFalse(value["native_verified"])
            self.assertEqual(value["max_wall_s"], 600.)
            self.assertEqual(value["max_rss_bytes"], 2 * 1024**3)
            rows = {r["metric"]: r["value"] for r in csv.DictReader(io.StringIO(csv_path.read_text()))}
            self.assertEqual(int(rows["peak_rss_bytes"]), value["peak_rss_bytes"])

    def test_main_preserves_incomplete_json_and_csv_when_rss_cap_trips(self):
        root, history = self.folder / "work", self.folder / "history"
        root.mkdir(); history.mkdir()
        process = SimpleNamespace(pid=123, memory_info=lambda: SimpleNamespace(rss=2 * 1024**3 + 1))
        budget = preflight.ResourceBudget(process=process)
        def no_analysis(*args):
            self.fail("Budget breach must prevent historical input analysis")
        replacements = {"ROOT": root, "runtime_identity": lambda: {"synthetic": True},
            "install_guards": GuardState, "ResourceBudget": lambda *args: budget,
            "source_hashes": lambda: {"source": "unchanged"}, "input_inventory": no_analysis}
        with ExitStack() as stack:
            for name, value in replacements.items():
                stack.enter_context(patch.object(preflight, name, new=value))
            output, metrics = root / "outputs/cap/report.json", root / "outputs/cap/metrics.csv"
            self.assertEqual(preflight.main(["--evidence-root", str(history), "--output", str(output),
                "--metrics-csv", str(metrics), "--skip-paths"]), 1)
        report = json.loads(output.read_text())
        self.assertFalse(report["complete"])
        self.assertFalse(report["native_verified"])
        self.assertTrue(report["native_validation_budget_proposal_blocked"])
        self.assertIn("RSS_CAP_EXCEEDED", report["budget_exceeded"])
        self.assertTrue(metrics.is_file())
        self.assertFalse(budget.thread.is_alive())

    def synthetic_report(self, *, change_source=False, change_input=False, violate=False):
        path = self.folder / "frozen.bin"; path.write_bytes(b"unchanged")
        before = {"src/boulder_v1/contact.py": "stable"}; snapshots = iter((before, before | ({"new": "changed"} if change_source else {})))
        state = GuardState()
        def derivative(case, budget=None):
            if change_input:
                path.write_bytes(b"changed")
            if violate:
                state.deny("synthetic.native")
            return {}
        callbacks = {"source_hashes": lambda: next(snapshots),
            "input_inventory": lambda evidence: ({"files_sha256": before}, {path: preflight.file_digest(path)}),
            "load_case": lambda *args: (None, None, None, {"fixture_inputs": {"model_binary_sha256": "synthetic"}}, None),
            "allocation_case": lambda case: {}, "derivative_case": derivative,
            "geometry_audit": lambda budget=None: [{"layout": "outboard", "geometry": {"feasible": True}}]}
        with ExitStack() as stack:
            for name, function in callbacks.items():
                stack.enter_context(patch.object(preflight, name, new=function))
            return preflight.build_report(self.folder, .02, True, state)

    def test_before_after_source_and_archive_audits_fail_closed(self):
        for source, archive in ((False, False), (True, False), (False, True)):
            report = self.synthetic_report(change_source=source, change_input=archive)
            self.assertEqual(report["complete"], not source and not archive)
            self.assertEqual(report["sources_unchanged"], not source)
            self.assertEqual(report["historical_inputs_unchanged"], not archive)
            self.assertFalse(report["native_verified"])
            self.assertFalse(report["native_validation_readiness"])

    def test_guard_baseexception_is_reported_and_cannot_certify(self):
        self.assertTrue(issubclass(NonphysicalViolation, BaseException))
        report = self.synthetic_report(violate=True)
        self.assertFalse(report["complete"])
        self.assertIn("NonphysicalViolation", report["errors"][0])
        self.assertEqual(report["guard_violations"][0]["entry"], "synthetic.native")
        self.assertTrue(report["historical_inputs_unchanged"])


if __name__ == "__main__":
    unittest.main()
