"""Synthetic infrastructure checks only; no episodes, native steps or actors."""
import ast
import gc
import importlib
import io
import json
import mmap
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

from scripts import run_reliability_tests as runner


def toy_guard_suite(kind, state):
    """Only the guarded subprocess entry point calls this deliberately unsafe toy."""
    class Toy(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            import mujoco
            state.phase = "toy.setUpClass"
            if kind == "setup":
                mujoco.mj_step()  # No model/data exists, even if a guard regresses.
            elif kind == "caught":
                try:
                    mujoco.mj_step()
                except BaseException:
                    pass

        def test_body(self):
            if kind == "setup":
                raise AssertionError("Test body must not run after setup guard violation")
            if kind == "aliases":
                import mujoco
                import mujoco._functions as native
                import mujoco.rollout as rollout
                import mujoco._rollout as native_rollout
                from mujoco._functions import mj_step as alias
                entries = [mujoco.mj_step, mujoco.mj_step1, mujoco.mj_step2,
                           native.mj_step, native.mj_step1, native.mj_step2,
                           alias, vars(native)["mj_step"], rollout.rollout,
                           rollout.Rollout.rollout, native_rollout.Rollout]
                for entry in entries:
                    self.assertFalse(runner.native_callable(entry))
                    with self.assertRaises(BaseException):
                        entry()
                guarded = native.mj_step
                public_guard = mujoco.mj_step
                with self.assertRaises(BaseException):
                    importlib.reload(native)
                self.assertIs(native.mj_step, guarded)
                with patch.object(mujoco, "mj_step", new=lambda *args: "synthetic"):
                    self.assertEqual(mujoco.mj_step(), "synthetic")
                    with self.assertRaises(BaseException):
                        native.mj_step()
                self.assertIs(mujoco.mj_step, public_guard)

    return unittest.defaultTestLoader.loadTestsFromTestCase(Toy)


class ReliabilityRunnerTests(unittest.TestCase):
    def test_allowlist_is_explicit_and_excludes_native_classes(self):
        self.assertEqual(len(runner.ALLOWLIST), 51)
        self.assertEqual(runner.ALLOWLIST["tests.test_contact_pipeline"],
                         ("PipelineContractTests", "ContactPipelineCliTests"))
        self.assertTrue({"tests.test_whole_body_control", "tests.test_contact_formulation", "tests.test_reference_control", "tests.test_contact_motion", "tests.test_contact_handoffs",
                          "tests.test_alignment_native_rejection", "tests.test_alignment_feedback_budget", "tests.test_backend_profile",
                          "tests.test_contact_reference", "tests.test_transfer_continuation",
                          "tests.test_source_departure_window",
                          "tests.test_interval_clearance", "tests.test_startup_interval_clearance",
                          "tests.test_continuation_integration", "tests.test_contact_pipeline_preflight",
                          "tests.test_static_startup", "tests.test_coordinated_foot_reference",
                          "tests.test_clearance_envelopes", "tests.test_functional_architecture_integration",
                          "tests.test_functional_architecture_preflight", "tests.test_functional_architecture_diagnostics",
                          "tests.test_functional_foot_control", "tests.test_timed_preparation",
                         "tests.test_functional_sequence", "tests.test_functional_climbing_runner",
                         "tests.test_functional_climbing_preflight", "tests.test_functional_climbing_evidence"}
                        <= set(runner.ALLOWLIST))
        self.assertEqual(runner.ALLOWLIST["tests.test_reliability_preflight"], ("ReliabilityPreflightTests",))
        self.assertEqual(runner.ALLOWLIST["tests.test_whole_body_hand"], ("WholeBodyHandContractTests",))
        for name in ("tests.test_reference_candidates", "tests.test_transfer_feasibility",
                     "tests.test_foot_transfer", "tests.test_single_hand", "tests.test_static_control"):
            self.assertNotIn(name, runner.ALLOWLIST)
        self.assertEqual(runner.ALLOWLIST["tests.test_training_execution"], ("ScratchTests",))
        self.assertEqual(runner.EXCLUDED, {})

    def test_limits_are_bounded_sequential_and_no_retry(self):
        self.assertEqual(runner.LIMITS, dict(workers=1, cpu_count=1, rss_gib=2,
            shard_timeout_s=300, total_timeout_s=1800, retries=0))

    def test_static_selection_never_imports_tests_or_runs_setup(self):
        with patch.object(importlib, "import_module", side_effect=AssertionError("No imports")):
            shards = runner.selected_shards(allowlist={"tests.test_reliability_test_runner": ("ReliabilityRunnerTests",)})
        self.assertFalse(shards[0]["errors"])
        self.assertEqual(shards[0]["classes"], ["ReliabilityRunnerTests"])
        self.assertIn(self.id(), shards[0]["selected_ids"])

    def test_missing_module_or_class_is_reported_not_silently_dropped(self):
        rows = runner.selected_shards(allowlist={"tests.no_such_reliability_module": None,
            "tests.test_reliability_test_runner": ("MissingClass",)})
        self.assertTrue(all(row["errors"] and not row["selected_ids"] for row in rows))

    def static_fixture(self, source, requested=None):
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "read_text", return_value=source), \
                patch.object(importlib, "import_module", side_effect=AssertionError("Static selection must not execute source")):
            return runner.selected_shards(allowlist={"tests.synthetic_selection": requested})[0]

    def test_static_local_two_level_inheritance_unions_overrides_and_decorated_methods(self):
        source = '''
import unittest as unit
raise AssertionError("AST source must never execute")
class Empty(unit.TestCase):
    def setUp(self):
        raise AssertionError("No class setup")
class Base(Empty):
    def test_shared(self): pass
    def test_removed(self): pass
    @staticmethod
    def test_static(): pass
class Middle(Base):
    test_removed = None
    def test_middle(self): pass
class Leaf(Middle):
    @unit.skip("safe static declaration")
    @staticmethod
    def test_shared(): pass
    test_static: object
    def test_leaf(self): pass
'''
        row = self.static_fixture(source)
        self.assertEqual(row["errors"], [])
        self.assertEqual(row["classes"], ["Empty", "Base", "Middle", "Leaf"])
        self.assertFalse(any(".Empty." in test_id for test_id in row["selected_ids"]))
        for name, methods in (("Base", ("test_removed", "test_shared", "test_static")),
                              ("Middle", ("test_middle", "test_shared", "test_static")),
                              ("Leaf", ("test_leaf", "test_middle", "test_shared", "test_static"))):
            self.assertEqual([test_id for test_id in row["selected_ids"] if f".{name}." in test_id],
                             [f"tests.synthetic_selection.{name}.{method}" for method in methods])
        self.assertEqual(len(row["selected_ids"]), len(set(row["selected_ids"])))

    def test_static_diamond_uses_python_override_precedence(self):
        row = self.static_fixture('''
from unittest import TestCase as UnitCase
class Base(UnitCase):
    def test_shared(self): pass
    def test_kept(self): pass
class Left(Base):
    test_shared = None
class Right(Base):
    def test_shared(self): pass
class Leaf(Left, Right):
    def test_own(self): pass
''', ("Leaf",))
        self.assertEqual(row["errors"], [])
        self.assertEqual(row["selected_ids"], ["tests.synthetic_selection.Leaf.test_kept",
                                               "tests.synthetic_selection.Leaf.test_own"])

    def test_static_unknown_external_bases_and_local_cycles_fail_closed(self):
        for source in ('''
import unittest
from external import Unknown
class Unsafe(Unknown, unittest.TestCase):
    def test_one(self): pass
''', '''
import unittest
class Local(Unknown): pass
class Unsafe(Local, unittest.TestCase):
    def test_one(self): pass
''', '''
import unittest
class Local(Unsafe): pass
class Unsafe(Local, unittest.TestCase):
    def test_one(self): pass
'''):
            with self.subTest(source=source):
                row = self.static_fixture(source, ("Unsafe",))
                self.assertTrue(any("Unknown external base or inheritance cycle" in error for error in row["errors"]))
                self.assertEqual(row["selected_ids"], [])

    def test_allocation_and_preflight_counts_are_selected_without_imports(self):
        with patch.object(importlib, "import_module", side_effect=AssertionError("No feature test imports")):
            rows = runner.selected_shards(allowlist={name: runner.ALLOWLIST[name] for name in
                ("tests.test_support_allocation", "tests.test_reliability_preflight")})
        self.assertEqual([row["errors"] for row in rows], [[], []])
        source = ast.parse((runner.ROOT / rows[0]["source"]).read_text())
        expected = [f"{rows[0]['module']}.{case.name}.{method}" for case in source.body
                    if isinstance(case, ast.ClassDef) and case.name in rows[0]["classes"]
                    for method in sorted(node.name for node in case.body
                                         if isinstance(node, ast.FunctionDef) and node.name.startswith("test"))]
        self.assertEqual(rows[0]["selected_ids"], expected)
        self.assertEqual(len(rows[1]["selected_ids"]), 20)
        self.assertIn("StaticOnlyTests", rows[0]["classes"])
        self.assertEqual({test_id.rsplit(".", 2)[1] for test_id in rows[0]["selected_ids"]},
                         {"AllocationTests", "AllocationScopeTests", "EstimatorTests"})

    def test_worker_checks_inherited_ids_against_unittest_before_class_setup(self):
        row = self.static_fixture('''
import unittest
class Base(unittest.TestCase):
    def test_inherited(self): pass
    def test_removed(self): pass
class Middle(Base):
    @staticmethod
    def test_static(): pass
class Leaf(Middle):
    test_removed = None
    @unittest.skip("synthetic decorated override")
    def test_inherited(self): pass
''', ("Leaf",))
        setups = []
        class Base(unittest.TestCase):
            def test_inherited(self):
                pass
            def test_removed(self):
                self.fail("Noncallable override must hide this test")
        class Middle(Base):
            @staticmethod
            def test_static():
                pass
        class Leaf(Middle):
            test_removed = None
            @classmethod
            def setUpClass(cls):
                setups.append(cls.__name__)
            @unittest.skip("synthetic decorated override")
            def test_inherited(self):
                pass
        Leaf.__module__, Leaf.__qualname__ = row["module"], "Leaf"
        module = ModuleType(row["module"])
        module.__file__, module.Leaf = str(runner.ROOT / row["source"]), Leaf
        actual = [f"{row['module']}.Leaf.{name}" for name in unittest.TestLoader().getTestCaseNames(Leaf)]
        self.assertEqual(row["selected_ids"], actual)
        with patch.object(importlib, "import_module", return_value=module), patch.object(sys, "stderr", io.StringIO()):
            for selected in (actual[:1], actual + [f"{row['module']}.Leaf.test_removed"]):
                with self.subTest(selected=selected), self.assertRaisesRegex(RuntimeError, "selected IDs disagree"):
                    runner.execute_shard({**row, "selected_ids": selected}, runner.GuardState())
            self.assertEqual(setups, [])
            result = runner.execute_shard(row, runner.GuardState())
        self.assertTrue(result["ok"])
        self.assertEqual(result["executed_ids"], actual)
        self.assertEqual(result["tests_run"], 2)
        self.assertEqual(len(result["skips"]), 1)
        self.assertEqual(setups, ["Leaf"])

    def test_complete_source_freeze_method_is_selected(self):
        rows = runner.selected_shards(allowlist={"tests.test_skill_policy_comparison": ("ComparisonTests", "PlanningTests")})
        self.assertFalse(rows[0]["errors"])
        self.assertGreater(len(rows[0]["selected_ids"]), 10)
        self.assertFalse(set(rows[0]["selected_ids"]) & runner.EXCLUDED.keys())
        self.assertIn("tests.test_skill_policy_comparison.PlanningTests."
            "test_plan_rejects_incomplete_or_stale_runner_source_and_runtime_freezes", rows[0]["selected_ids"])

    def test_large_campaign_module_class_shards_keep_every_original_test_id(self):
        module = "tests.test_functional_climbing_runner"
        original, = runner.selected_shards(allowlist={module: None})
        split = [row for row in runner.selected_shards() if row["module"] == module]
        self.assertGreater(len(split), 1)
        self.assertTrue(all(len(row["classes"]) == 1 and not row["errors"] for row in split))
        ids = [test for row in split for test in row["selected_ids"]]
        self.assertEqual(sorted(ids), sorted(original["selected_ids"]))
        self.assertEqual(len(ids), len(set(ids)))

    def test_source_hashes_cover_new_and_unselected_current_code(self):
        hashes = runner.source_hashes()
        for path in ("src/boulder_v1/foot_transfer.py", "tests/test_single_hand.py",
                     "tests/test_reliability_test_runner.py", "scripts/run_reliability_tests.py"):
            self.assertEqual(hashes[path], runner.file_sha(runner.ROOT / path))
        self.assertTrue(all(len(sha) == 64 for sha in hashes.values()))

    def test_output_is_active_canonical_and_json_is_exclusive(self):
        self.assertEqual(runner.checked_output(runner.ROOT / "outputs/reliability-new"),
                         runner.ROOT / "outputs/reliability-new")
        for path in (runner.ROOT, runner.ROOT / "outputs", Path("/tmp/opencode/reliability"),
                     runner.ROOT / "outputs/../not-output"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                runner.checked_output(path)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            path = Path(folder) / "report.json"
            runner.write_json(path, dict(scope="nonphysical"))
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                runner.write_json(path, dict(scope="overwritten"))
            self.assertEqual(path.read_bytes(), before)

    def test_module_guards_allow_fake_patch_but_reject_native_restoration(self):
        module, state = ModuleType("synthetic_guard_module"), runner.GuardState()
        module.mj_step = len  # Synthetic C-function stand-in, never MuJoCo.
        runner.guard_entry(module, "mj_step", state)
        guard = module.mj_step
        with patch.object(module, "mj_step", new=lambda value: value + 1):
            self.assertEqual(module.mj_step(2), 3)
        self.assertIs(module.mj_step, guard)
        with patch.object(module, "mj_step", side_effect=lambda: "mock fake"):
            self.assertEqual(module.mj_step(), "mock fake")
        self.assertIs(module.mj_step, guard)
        with self.assertRaises(runner.NonphysicalViolation):
            module.mj_step = len
        self.assertIs(module.mj_step, guard)
        self.assertEqual(len(state.violations), 1)

    def test_guard_dictionary_and_deletion_do_not_expose_original(self):
        module, state = ModuleType("synthetic_guard_module"), runner.GuardState()
        module.mj_step = len
        runner.guard_entry(module, "mj_step", state)
        self.assertIs(vars(module)["mj_step"], module.mj_step)
        del module.mj_step
        with self.assertRaises(runner.NonphysicalViolation):
            module.mj_step(object())
        vars(module)["mj_step"] = len
        with self.assertRaises(runner.NonphysicalViolation):
            _ = module.mj_step
        self.assertEqual(len(state.violations), 2)

    def test_guard_violation_keeps_only_strings_not_owner_or_traceback(self):
        module, state = ModuleType("synthetic_guard_module"), runner.GuardState()
        runner.guard_entry(module, "mj_step", state)
        owner = SimpleOwner()
        reference = weakref.ref(owner)
        try:
            module.mj_step(owner)
        except runner.NonphysicalViolation:
            pass
        del owner
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(state.violations, [dict(entry="synthetic_guard_module.mj_step", phase="before_test_import")])

    def test_checked_function_patch_does_not_retain_high_volume_owners(self):
        module, calls = ModuleType("synthetic_ownership_module"), [0]
        module.measure = lambda owner: id(owner)
        def checked(owner):
            self.assertIs(owner.cycle, owner)
            calls[0] += 1
            return id(owner)
        references = []
        with patch.object(module, "measure", new=checked):
            for _ in range(500):
                owner = SimpleOwner()
                owner.cycle = owner
                references.append(weakref.ref(owner))
                self.assertEqual(module.measure(owner), id(owner))
                del owner
        gc.collect()
        self.assertEqual(calls[0], 500)
        self.assertTrue(all(reference() is None for reference in references))

    def test_module_guard_cycles_are_reclaimed(self):
        module, state = ModuleType("synthetic_guard_cycle"), runner.GuardState()
        runner.guard_entry(module, "mj_step", state)
        reference = weakref.ref(module)
        del module
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(state.violations, [])

    def probe(self, kind):
        command = [sys.executable, "-B", str(Path(runner.__file__).resolve()), "--guard-probe", kind]
        result = subprocess.run(command, cwd=runner.ROOT,
            env={**os.environ, "PYTHONPATH": f"{runner.ROOT / 'src'}:{runner.ROOT}",
                 "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 1, result.stderr)
        return json.loads(result.stdout)

    def test_subprocess_guard_is_active_before_setUpClass(self):
        result = self.probe("setup")
        self.assertEqual(result["tests_run"], 0)
        self.assertFalse(result["successful"])
        self.assertEqual(result["violations"], [dict(entry="mujoco.mj_step", phase="toy.setUpClass")])

    def test_caught_subprocess_guard_violation_is_retained(self):
        result = self.probe("caught")
        self.assertTrue(result["successful"])
        self.assertEqual(result["tests_run"], 1)
        self.assertEqual(len(result["violations"]), 1)

    def test_real_public_private_alias_and_rollout_exports_are_guarded(self):
        result = self.probe("aliases")
        self.assertTrue(result["successful"])
        self.assertEqual(len(result["violations"]), 13)
        self.assertEqual(set(result["coverage"]), {
            "mujoco.mj_step", "mujoco.mj_step1", "mujoco.mj_step2",
            "mujoco._functions.mj_step", "mujoco._functions.mj_step1", "mujoco._functions.mj_step2",
            "mujoco.rollout.rollout", "mujoco.rollout.Rollout.rollout", "mujoco._rollout.Rollout"})

    def test_episode_import_probe_cli_is_rejected_before_runtime_or_bootstrap(self):
        with patch.object(runner, "runtime_identity", side_effect=AssertionError("No runtime setup")), \
                patch.object(runner, "guard_probe", side_effect=AssertionError("No bootstrap probe")), \
                patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as error:
            runner.main(["--guard-probe", "episode-import"])
        self.assertEqual(error.exception.code, 2)

    def test_import_fence_blocks_real_actors_but_not_synthetic_modules(self):
        state = runner.GuardState()
        fence = runner.ImportFence(state)
        for name in ("torch", "sb3_contrib.ppo_mask", "stable_baselines3"):
            with self.subTest(name=name), self.assertRaises(runner.NonphysicalViolation):
                fence.find_spec(name)
        self.assertIsNone(fence.find_spec("unittest"))
        self.assertIsNone(fence.find_spec("mujoco"))
        with self.assertRaises(runner.NonphysicalViolation):
            runner.ImportFence(state, no_mujoco=True).find_spec("mujoco._functions")
        with self.assertRaises(runner.NonphysicalViolation):
            fence.find_spec("mujoco._functions", target=ModuleType("mujoco._functions"))

    def test_reporting_result_refuses_to_resume_after_caught_setup_violation(self):
        state = runner.GuardState()
        state.violations.append(dict(entry="synthetic guard", phase="setUpClass"))
        result = runner.ReportingResult(io.StringIO(), True, 2, state=state)
        with self.assertRaises(runner.NonphysicalViolation):
            result.startTest(unittest.FunctionTestCase(lambda: None))
        self.assertEqual(result.testsRun, 0)
        self.assertTrue(result.shouldStop)
        self.assertEqual(result.executed_ids, [])

    def test_setup_guard_keeps_earlier_counts_and_never_runs_unsafe_body(self):
        state = runner.GuardState()
        module = ModuleType("tests.synthetic_guard_fixture")
        module.__file__ = str(runner.ROOT / "tests/synthetic_guard_fixture.py")
        class First(unittest.TestCase):
            def test_ok(self):
                pass
        class Unsafe(unittest.TestCase):
            @classmethod
            def setUpClass(cls):
                state.deny("toy class setup")
            def test_body(self):
                self.fail("Must never resume after setup guard")
        First.__module__ = Unsafe.__module__ = module.__name__
        First.__qualname__, Unsafe.__qualname__ = "First", "Unsafe"
        module.First, module.Unsafe = First, Unsafe
        selected = [f"{module.__name__}.First.test_ok", f"{module.__name__}.Unsafe.test_body"]
        shard = dict(module=module.__name__, source="tests/synthetic_guard_fixture.py",
                     classes=["First", "Unsafe"], selected_ids=selected)
        with patch.object(importlib, "import_module", return_value=module), patch.object(sys, "stderr", io.StringIO()):
            result = runner.execute_shard(shard, state)
        self.assertFalse(result["ok"])
        self.assertEqual(result["tests_run"], 1)
        self.assertEqual(result["executed_ids"], selected[:1])
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("toy class setup", result["errors"][0]["traceback"])

    def test_io_fence_denies_checkpoints_and_historical_writes(self):
        state = runner.GuardState()
        with patch.object(sys, "addaudithook") as install:
            runner.install_io_fence(state, Path("/synthetic-old-artifacts"))
        audit = install.call_args.args[0]
        for path in ("actor.zip", "actor.pt", "actor.pth", "actor.pkl", "actor.ckpt"):
            with self.subTest(path=path), self.assertRaises(runner.NonphysicalViolation):
                audit("open", (path, "r", os.O_RDONLY))
        closed = [runner.ROOT / "outputs" / name / "execution.json" for name in (
            "macro1-contact-control-qualification-plan-v1", "functional-macro1-alignment-native-v1",
            "functional-macro1-continuation-native-v1", "functional-qualification-plan-v1")]
        for path in ("/synthetic-old-artifacts/result.json", runner.ROOT / "src/immutable.py", *closed):
            with self.subTest(path=path), self.assertRaises(runner.NonphysicalViolation):
                audit("open", (path, "w", os.O_WRONLY))
        for path in closed:
            audit("open", (path, "r", os.O_RDONLY))
        audit("open", (str(runner.ROOT / "outputs/new-report.json"), "w", os.O_WRONLY))
        audit("open", ("/tmp/opencode/synthetic.npz", "r", os.O_RDONLY))
        audit("open", ("/synthetic-old-artifacts/report.json", "r", os.O_RDONLY))
        with self.assertRaises(runner.NonphysicalViolation):
            audit("ctypes.dlopen", ("libmujoco.so",))

    def test_proc_fastpath_is_exact_ascii_absolute_readonly_and_other_reads_resolve(self):
        state = runner.GuardState()
        with patch.object(sys, "addaudithook") as install:
            runner.install_io_fence(state)
        audit = install.call_args.args[0]
        for path in ("/proc/123/stat", "/proc/123/status", "/proc/123/statm", "/proc/stat", "/proc/meminfo", "/proc/self/stat"):
            with patch.object(Path, "resolve", side_effect=AssertionError("proc metadata must not resolve")):
                audit("open", (path, "r", os.O_RDONLY))
        for path in ("proc/123/stat", "/proc/123/stat/", "/proc/123/../123/stat", "/proc/self/statm",
                     "/proc/123/task/123/children", "/proc/\u0661/stat", "/proc/123/stat\n"):
            with patch.object(Path, "resolve", return_value=Path("/canonical/read")) as resolve:
                audit("open", (path, "r", os.O_RDONLY))
                resolve.assert_called()
        for mode, flags in (("r+", os.O_RDWR), (None, os.O_WRONLY), ("w", os.O_CREAT | os.O_TRUNC)):
            with self.assertRaises(runner.NonphysicalViolation):
                audit("open", ("/proc/123/stat", mode, flags))
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            target = Path(folder) / "actor.zip"
            target.write_bytes(b"synthetic forbidden checkpoint")
            alias = Path(folder) / "foo"
            alias.symlink_to(target)
            with self.assertRaises(runner.NonphysicalViolation):
                audit("open", (alias, "r", os.O_RDONLY))

    def test_ctypes_fence_allows_only_none_and_denies_engine_symbols(self):
        state = runner.GuardState()
        with patch.object(sys, "addaudithook") as install:
            runner.install_io_fence(state)
        audit = install.call_args.args[0]
        audit("ctypes.dlopen", (None,))
        audit("ctypes.dlsym", (None, "PyCapsule_GetPointer"))
        self.assertFalse(state.violations)
        for library in ("", b"", "libmujoco.so", "/actual/library.so"):
            with self.subTest(library=library), self.assertRaises(runner.NonphysicalViolation):
                audit("ctypes.dlopen", (library,))
        for event in ("ctypes.dlsym", "ctypes.dlsym/handle"):
            for symbol in ("mj_step", "mj_step1", "mj_step2", b"mj_step", b"mj_step1", b"mj_step2"):
                with self.subTest(event=event, symbol=symbol), self.assertRaises(runner.NonphysicalViolation):
                    audit(event, (None, symbol))
        self.assertEqual(len(state.violations), 16)

    def readonly_child(self, code, returncode):
        bootstrap = f"from scripts.run_reliability_tests import readonly_probe; readonly_probe({code!r})"
        result = subprocess.run([sys.executable, "-B", "-c", bootstrap], cwd=runner.ROOT,
            env={**os.environ, "PYTHONPATH": f"{runner.ROOT / 'src'}:{runner.ROOT}",
                 "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, returncode, result.stdout + result.stderr)
        return result

    def test_readonly_child_cold_numpy_and_process_handle_are_allowed(self):
        result = self.readonly_child('''
import sys
assert "numpy" not in sys.modules and "ctypes" not in sys.modules
import numpy
import ctypes
assert numpy.__version__ and ctypes.PyDLL(None)._name is None
assert not any(name in sys.modules for name in ("mujoco", "torch", "sb3_contrib", "gymnasium"))
print("cold numpy imported under fence")
''', 0)
        self.assertIn("cold numpy imported under fence", result.stdout)

    def test_readonly_child_real_library_load_is_blocked_and_sticky(self):
        result = self.readonly_child('''
import ctypes
import numpy._core._multiarray_umath as extension
from pathlib import Path
from scripts.run_reliability_tests import NonphysicalViolation
library = Path(extension.__file__)
assert library.is_file()
try:
    ctypes.CDLL(str(library))
except NonphysicalViolation:
    print("caught actual library-path load guard")
else:
    raise AssertionError("Real shared-library load escaped the fence")
''', 1)
        self.assertIn("caught actual library-path load guard", result.stdout, result.stderr)

    def test_readonly_child_engine_symbol_lookups_are_blocked_and_sticky(self):
        result = self.readonly_child('''
import ctypes
import _ctypes
from scripts.run_reliability_tests import NonphysicalViolation
process = ctypes.CDLL(None)
blocked = 0
for name in ("mj_step", "mj_step1", "mj_step2"):
    for lookup in (lambda: getattr(process, name), lambda: _ctypes.dlsym(process._handle, name)):
        try:
            lookup()
        except NonphysicalViolation:
            blocked += 1
        else:
            raise AssertionError("Engine symbol lookup escaped the fence")
assert blocked == 6
print("caught all six engine symbol lookup guards")
''', 1)
        self.assertIn("caught all six engine symbol lookup guards", result.stdout)

    def test_io_fence_allows_only_readonly_stdlib_archive_and_normal_missing_probe(self):
        state = runner.GuardState()
        archive = (Path(sys.base_prefix).resolve() / "lib"
                   / f"python{sys.version_info.major}{sys.version_info.minor}.zip")
        with patch.object(sys, "addaudithook") as install:
            runner.install_io_fence(state)
        audit = install.call_args.args[0]
        for path, mode in ((str(archive), "r"), (archive, "rb"), (os.fsencode(archive), None)):
            audit("open", (path, mode, os.O_RDONLY))
        if not archive.exists():
            with self.assertRaises(FileNotFoundError):
                archive.open("rb")
        self.assertFalse(state.violations)
        for mode, flags in (("r+", os.O_RDWR), ("w", os.O_WRONLY | os.O_CREAT | os.O_TRUNC),
                            ("a", os.O_WRONLY | os.O_APPEND)):
            with self.subTest(mode=mode), self.assertRaises(runner.NonphysicalViolation):
                audit("open", (archive, mode, flags))

    def test_io_fence_blocks_fake_stdlib_names_and_real_checkpoint_paths(self):
        state = runner.GuardState()
        name = f"python{sys.version_info.major}{sys.version_info.minor}.zip"
        with patch.object(sys, "addaudithook") as install:
            runner.install_io_fence(state)
        audit = install.call_args.args[0]
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            for filename in (name, "actor.zip", "actor.pt"):
                path = Path(folder) / filename
                path.write_bytes(b"synthetic checkpoint bytes, never loaded")
                self.assertTrue(path.is_file())
                with self.subTest(path=path), self.assertRaises(runner.NonphysicalViolation):
                    audit("open", (path, "rb", os.O_RDONLY))
        for path in (Path(sys.base_prefix) / "lib/actor.zip", Path(sys.base_prefix) / "lib/python999.zip",
                     Path(sys.base_prefix) / name, Path(sys.base_prefix) / "lib/nested" / name):
            with self.subTest(path=path), self.assertRaises(runner.NonphysicalViolation):
                audit("open", (path, "rb", os.O_RDONLY))

    def test_subprocess_fence_rewrites_lazy_probes_and_denies_native_commands(self):
        state = runner.GuardState()
        with patch.object(sys, "addaudithook") as install, patch.object(subprocess, "Popen") as launch:
            original = launch
            runner.guard_child_processes(state)
            wrapped = subprocess.Popen
            subprocess.Popen([sys.executable, "-B", "-c", "assert True"])
            command = original.call_args.args[0]
            self.assertIn("readonly_probe('assert True')", command[3])
            audit = install.call_args.args[0]
            audit("subprocess.Popen", (sys.executable, command))
            with self.assertRaises(runner.NonphysicalViolation):
                audit("subprocess.Popen", ("sh", ["sh", "-c", "native job"]))
            with self.assertRaises(runner.NonphysicalViolation):
                wrapped([sys.executable, "other-script.py"])
            with self.assertRaises(runner.NonphysicalViolation):
                wrapped("native job", shell=True)
            removed = [sys.executable, "-B", str(Path(runner.__file__).resolve()), "--guard-probe", "episode-import"]
            with self.assertRaises(runner.NonphysicalViolation):
                wrapped(removed)
            with self.assertRaises(runner.NonphysicalViolation):
                audit("subprocess.Popen", (sys.executable, removed))

    def test_io_fence_resolves_directory_relative_tempfile_cleanup(self):
        state = runner.GuardState()
        with patch.object(sys, "addaudithook") as install:
            runner.install_io_fence(state)
        audit = install.call_args.args[0]
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            fd = os.open(folder, os.O_RDONLY)
            try:
                audit("os.remove", ("receipt.json", fd))
                audit("os.rmdir", ("subdirectory", fd))
                audit("os.rename", ("before.json", "after.json", fd, fd))
            finally:
                os.close(fd)
        self.assertFalse(state.violations)

    def test_watchdog_kills_over_rss_cap_and_never_retries(self):
        process = SimpleNamespace(pid=123456, returncode=-9, poll=Mock(return_value=None), wait=Mock())
        memory = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=10), is_running=lambda: True,
                                 children=lambda recursive: [])
        with patch("psutil.Process", return_value=memory), patch.object(runner.os, "killpg") as kill:
            result = runner.watch_process(process, 300, 5)
        self.assertEqual(result["abort_reason"], "process_tree_rss_cap")
        self.assertEqual(result["sampled_tree_peak_rss_bytes"], 10)
        self.assertEqual(process.wait.call_count, 1)
        self.assertEqual(kill.call_args.args, (123456, signal.SIGKILL))

    def test_watchdog_timeout_is_fail_closed(self):
        process = SimpleNamespace(pid=123456, returncode=-9, poll=Mock(return_value=None), wait=Mock())
        memory = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1), is_running=lambda: True,
                                 children=lambda recursive: [])
        with patch("psutil.Process", return_value=memory), patch.object(runner.os, "killpg"), \
                patch.object(runner.time, "monotonic", side_effect=[0., 301., 302.]):
            result = runner.watch_process(process, 300, 20)
        self.assertEqual(result["abort_reason"], "wall_timeout")

    def test_normal_exit_does_not_skip_descendant_cleanup(self):
        process = SimpleNamespace(pid=123456, returncode=0, poll=Mock(return_value=0), wait=Mock())
        with patch.object(runner.os, "killpg", side_effect=ProcessLookupError):
            result = runner.watch_process(process, 300, 20)
        self.assertIsNone(result["abort_reason"])
        self.assertEqual(result["returncode"], 0)
        self.assertIsNone(result["sampled_tree_peak_rss_bytes"])

    def test_real_rss_caps_use_parent_samples_not_inherited_highwater(self):
        for gib in (2, 4, 8):
            cap = gib * 1024**3
            for rss in (14 * 1024**2, cap + 1):
                with self.subTest(gib=gib, rss=rss):
                    process = SimpleNamespace(pid=123456, returncode=0, poll=Mock(side_effect=[None, 0]), wait=Mock())
                    memory = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=rss), is_running=lambda: True,
                                             children=lambda recursive: [])
                    with patch("psutil.Process", return_value=memory), patch.object(runner.os, "killpg"), \
                            patch.object(runner.time, "sleep"), patch.object(runner.resource, "getrusage",
                                side_effect=AssertionError("Inherited high water is not RSS")):
                        result = runner.watch_process(process, 300, cap)
                    self.assertEqual(result["sampled_tree_peak_rss_bytes"], rss)
                    self.assertEqual(result["rss_measurement"], "parent_psutil_sampled_process_tree")
                    self.assertEqual(result["abort_reason"], "process_tree_rss_cap" if rss > cap else None)

    def test_high_virtual_low_rss_reservation_is_allowed(self):
        import psutil
        process = psutil.Process()
        before = process.memory_info()
        reservation_bytes = 3 * 1024**3
        with mmap.mmap(-1, reservation_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=0):
            after = process.memory_info()
            self.assertGreaterEqual(after.vms - before.vms, reservation_bytes)
            self.assertGreater(after.vms, runner.LIMITS["rss_gib"] * 1024**3)
            self.assertLess(after.rss, runner.LIMITS["rss_gib"] * 1024**3)
            self.assertLess(after.rss - before.rss, 16 * 1024**2)
            runner.time.sleep(.05)

    def test_worker_highwater_is_diagnostic_and_never_imposes_address_space_limit(self):
        for gib in (2, 4):
            with self.subTest(gib=gib), tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
                directory = Path(folder)
                shard = dict(module="tests.test_reliability_test_runner", classes=[], selected_ids=[], errors=[])
                before = {"src/synthetic.py": "fixed"}
                manifest_path = directory / "manifest.json"
                runner.write_json(manifest_path, dict(limits={**runner.LIMITS, "rss_gib": gib},
                    all_source_sha256_before=before, shards=[shard], artifact_root=None))
                with patch.object(runner, "runtime_identity", return_value={}), patch.object(runner, "checked_output"), \
                        patch.object(runner, "source_hashes", return_value=before), \
                        patch.object(runner, "selected_shards", return_value=[shard]), \
                        patch.object(runner, "install_guards", return_value=runner.GuardState()), \
                        patch.object(runner, "install_io_fence"), patch.object(runner, "guard_child_processes"), \
                        patch.object(runner, "execute_shard", return_value=dict(ok=True, tests_run=0)), \
                        patch.object(runner.resource, "setrlimit") as limit, \
                        patch.object(runner.resource, "getrusage", return_value=SimpleNamespace(ru_maxrss=5 * 1024**2)), \
                        patch.object(runner, "write_json") as publish:
                    self.assertEqual(runner.worker(manifest_path, shard["module"], directory / "result.json"), 0)
                limit.assert_not_called()
                receipt = publish.call_args.args[1]
                self.assertEqual(receipt["inherited_ru_maxrss_bytes"], 5 * 1024**3)
                self.assertIn("diagnostic only", receipt["ru_maxrss_note"])
                self.assertNotIn("peak_rss_bytes", receipt)

    def test_plan_cli_never_dispatches_or_imports_native(self):
        with patch.object(runner, "runtime_identity", return_value={}), \
                patch.object(runner.subprocess, "Popen", side_effect=AssertionError("No dispatch")), \
                patch.object(runner, "install_guards", side_effect=AssertionError("No native imports")), \
                patch.object(sys, "stdout", new=io.StringIO()) as stream:
            self.assertEqual(runner.main(["--plan"]), 0)
        manifest = json.loads(stream.getvalue())
        self.assertEqual(manifest["native_episodes"], 0)
        self.assertFalse(manifest["native_validation_authorized"])
        self.assertFalse(manifest["full_suite_claimed"])
        self.assertEqual(manifest["shards"], runner.selected_shards())

    def test_coordinator_reports_counts_and_stops_without_retry_on_any_failure(self):
        for mode in ("success", "failure", "rss", "missing", "launch_error", "corrupt_receipt", "source_change"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
                root, before = Path(folder), {"src/synthetic.py": "a" * 64}
                output = root / "outputs/fresh"
                shards = [dict(module=name, source=name.replace(".", "/") + ".py", classes=["Toy"],
                    selected_ids=[f"{name}.Toy.test_one"], errors=["missing"] if mode == "missing" else [])
                    for name in ("tests.test_schema", "tests.test_mjcf_builder")]
                process = SimpleNamespace(pid=123456, returncode=0, wait=Mock())
                def watch(*args):
                    path = Path(launch.call_args.args[0][-1])
                    if mode == "corrupt_receipt":
                        path.write_text("{broken JSON")
                    else:
                        runner.write_json(path, dict(ok=mode != "failure", tests_run=1, skips=[], failures=[], errors=[],
                                                     inherited_ru_maxrss_bytes=5 * 1024**3))
                    return dict(returncode=-9 if mode == "rss" else 0,
                        abort_reason="process_tree_rss_cap" if mode == "rss" else None, elapsed_s=.01,
                        sampled_tree_peak_rss_bytes=runner.LIMITS["rss_gib"] * 1024**3 + 1
                        if mode == "rss" else 14 * 1024**2)
                after = {**before, "src/new.py": "b" * 64} if mode == "source_change" else before
                with patch.object(runner, "ROOT", root), patch.object(runner, "runtime_identity", return_value={}), \
                        patch.object(runner, "source_hashes", side_effect=[before, after]), \
                        patch.object(runner, "selected_shards", return_value=shards), \
                        patch.object(subprocess, "Popen", return_value=process,
                            side_effect=OSError("synthetic launch failure") if mode == "launch_error" else None) as launch, \
                        patch.object(runner, "watch_process", side_effect=watch), patch.object(runner.os, "killpg"), \
                        patch.object(sys, "stdout", io.StringIO()):
                    status = runner.main(["--run", "--output", str(output)])
                report = json.loads((output / "report.json").read_text())
                self.assertEqual(status, 0 if mode == "success" else 1)
                self.assertEqual(launch.call_count, 2 if mode in ("success", "source_change") else 0 if mode == "missing" else 1)
                self.assertEqual(report["selected_count"], 2)
                self.assertEqual(report["complete"], mode == "success")
                self.assertFalse(report["full_suite_passed"] or report["native_validation_authorized"])
                self.assertEqual(report["sources_unchanged"], mode != "source_change")
                if mode == "success":
                    self.assertEqual(report["tests_run"], 2)
                    self.assertEqual(report["error_count"], 0)
                    self.assertEqual(report["peak_rss_bytes"], 14 * 1024**2)
                    self.assertEqual(report["rss_measurement"], "parent_psutil_sampled_process_tree")
                    self.assertTrue(all(shard["result"]["inherited_ru_maxrss_bytes"] == 5 * 1024**3
                                        for shard in report["shards"]))
                else:
                    self.assertTrue(report["errors"])

    def test_memory_edits_preserve_test_ids_and_canonical_dictionary_counts(self):
        # Source-only check: none of these native classes are imported or run.
        names = ("reference_candidates", "transfer_feasibility", "whole_body_hand", "whole_body_reference",
                 "foot_reference", "foot_transfer", "single_hand", "static_control")
        for name in names:
            path = runner.ROOT / f"tests/test_{name}.py"
            tree = ast.parse(path.read_text())
            self.assertTrue(any(isinstance(n, ast.FunctionDef) and n.name == "tearDownClass" for n in ast.walk(tree)))
        text = (runner.ROOT / "tests/test_transfer_feasibility.py").read_text()
        self.assertIn('self.assertEqual(len(result.diagnostics["candidate_support"]), 255)', text)
        self.assertIn('self.assertEqual(len(result.diagnostics["reach_results"]), 92)', text)
        self.assertIn('self.assertEqual(len(result.preparation_qpos), 81)', text)


class SimpleOwner:
    pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
