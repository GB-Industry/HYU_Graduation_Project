#!/usr/bin/env python3
"""Bounded NONPHYSICAL regression checks, never native validation or training.

--plan inspects source with AST only. --run creates fresh sequential guarded
module workers; it never resumes or retries. A successful report covers only its
selected IDs, not the full suite or physical reliability. A separate, explicitly
authorized native validation proposal must freeze current sources, declare jobs,
episodes, checkpoints (if any), budgets and acceptance gates before execution.
This runner is not authorization for that proposal.
Memory budgets apply to parent-sampled process-tree RSS, not virtual reservations.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
from importlib import machinery, metadata
import inspect
import json
import os
from pathlib import Path
import resource
import re
import signal
import subprocess
import sys
import time
from types import ModuleType
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT.with_name("boulder_prototype-stage6") / ".venv/bin/python"
# None means all locally declared TestCase classes in this explicitly named module.
ALLOWLIST = {
    "tests.test_natural_climbing": None,
    "tests.test_whole_body_control": None,
    "tests.test_contact_formulation": None,
    "tests.test_reference_control": None,
    "tests.test_contact_motion": None,
    "tests.test_contact_handoffs": None,
    "tests.test_alignment_native_rejection": None,
    "tests.test_alignment_feedback_budget": None,
    "tests.test_backend_profile": None,
    "tests.test_contact_reference": None,
    "tests.test_transfer_continuation": None,
    "tests.test_source_departure_window": None,
    "tests.test_interval_clearance": None,
    "tests.test_startup_interval_clearance": None,
    "tests.test_contact_pipeline": ("PipelineContractTests", "ContactPipelineCliTests"),
    "tests.test_continuation_integration": None,
    "tests.test_contact_pipeline_preflight": None,
    "tests.test_static_startup": None,
    "tests.test_coordinated_foot_reference": None,
    "tests.test_clearance_envelopes": None,
    "tests.test_functional_architecture_integration": None,
    "tests.test_functional_architecture_preflight": None,
    "tests.test_functional_architecture_diagnostics": None,
    "tests.test_functional_foot_control": None,
    "tests.test_timed_preparation": None,
    "tests.test_functional_sequence": None,
    "tests.test_functional_climbing_runner": None,
    "tests.test_functional_climbing_preflight": None,
    "tests.test_functional_climbing_evidence": None,
    "tests.test_geometry_preflight": None,
    "tests.test_support_allocation": None,
    "tests.test_foot_planning": None,
    "tests.test_reliability_preflight": ("ReliabilityPreflightTests",),
    "tests.test_reliability_test_runner": ("ReliabilityRunnerTests",),
    "tests.test_schema": None,
    "tests.test_mjcf_builder": None,
    "tests.test_contact_geometry": None,
    "tests.test_foot_reference": ("FootReferenceTests",),
    "tests.test_whole_body_reference": ("WholeBodyReferenceTests",),
    "tests.test_static_state": ("StaticReferenceTests",),
    "tests.test_whole_body_hand": ("WholeBodyHandContractTests",),
    "tests.test_training_execution": ("ScratchTests",),
    "tests.test_foot_reference_candidates": ("FootReferenceCandidateTests",),
    "tests.test_transfer_foot_parameters": ("TransferFootParameterTests",),
    "tests.test_foot_lift_path": ("FootLiftPathTests",),
    "tests.test_climbing_skills": ("ConstructionTests", "ContinuationTests"),
    "tests.test_skill_policy_mode": None,
    "tests.test_render_skill_sequence": None,
    "tests.test_skill_recovery_audit": ("RecoveryAuditTests",),
    "tests.test_fatigue": None,
    "tests.test_skill_policy_comparison": ("ComparisonTests", "PlanningTests"),
}
EXCLUDED = {}
CLASS_SHARDS = {"tests.test_functional_climbing_runner"}
LIMITS = {"workers": 1, "cpu_count": 1, "rss_gib": 2,
          "shard_timeout_s": 300, "total_timeout_s": 1800, "retries": 0}
BLOCKED_IMPORTS = ("torch", "stable_baselines3", "sb3_contrib", "tensorflow", "jax")
CHECKPOINT_SUFFIXES = (".zip", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".mjb", ".safetensors", ".onnx")


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes(root=ROOT):
    paths = [p for name in ("src", "scripts", "tests", "configs")
             for p in (root / name).rglob("*") if p.is_file()
             and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")]
    paths += [root / name for name in ("pyproject.toml", "requirements.txt",
                                      "requirements-ppo.in", "requirements-ppo.lock")]
    hashes = {}
    for path in sorted(paths):
        if path != path.resolve():
            raise ValueError(f"Noncanonical source: {path}")
        hashes[str(path.relative_to(root))] = file_sha(path)
    return hashes


def selected_shards(root=ROOT, allowlist=None):
    """No imports, unittest discovery, load_tests hooks, or class setup here."""
    shards = []
    for module, requested in (ALLOWLIST if allowlist is None else allowlist).items():
        path = root / (module.replace(".", "/") + ".py")
        row = dict(module=module, source=str(path.relative_to(root)), classes=[], selected_ids=[], errors=[])
        if not path.is_file():
            row["errors"].append("Required allowlisted module is missing")
            shards.append(row)
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        roots = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                roots.update(f"{alias.asname or alias.name}.TestCase" for alias in node.names
                             if alias.name == "unittest")
            elif isinstance(node, ast.ImportFrom) and node.module == "unittest":
                roots.update(alias.asname or alias.name for alias in node.names if alias.name == "TestCase")
        bases = {name: ["unittest.TestCase" if ast.unparse(base) in roots
                       and ast.unparse(base) not in classes else ast.unparse(base)
                       for base in node.bases] or ["object"] for name, node in classes.items()}

        def is_testcase(name, seen=()):
            return name == "unittest.TestCase" or (name in bases and name not in seen
                and any(is_testcase(base, (*seen, name)) for base in bases[name]))

        mros = {"object": ("object",), "unittest.TestCase": ("unittest.TestCase", "object")}
        def resolve(name, seen=()):
            if name in mros:
                return mros[name]
            if name not in classes or name in seen:
                raise ValueError(f"Unknown external base or inheritance cycle: {name}")
            # C3 ordering matches Python's inherited override precedence, including diamonds.
            pending = [list(resolve(base, (*seen, name))) for base in bases[name]] + [bases[name].copy()]
            order = [name]
            while any(pending):
                candidate = next((seq[0] for seq in pending if seq
                                  and all(seq[0] not in other[1:] for other in pending)), None)
                if candidate is None:
                    raise ValueError(f"Inconsistent local inheritance: {name}")
                order.append(candidate)
                for seq in pending:
                    if seq and seq[0] == candidate:
                        seq.pop(0)
            mros[name] = tuple(order)
            return mros[name]

        for name in (name for name in classes if is_testcase(name)) if requested is None else requested:
            try:
                order = resolve(name)
                if "unittest.TestCase" not in order:
                    raise ValueError(f"Required class is not a local TestCase: {name}")
            except ValueError as error:
                row["errors"].append(f"{name}: {error}")
                continue
            row["classes"].append(name)
            methods = {}
            for owner in reversed(order):
                local = {}
                for node in classes[owner].body if owner in classes else ():
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        local[node.name] = True
                    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                        if isinstance(node, ast.AnnAssign) and node.value is None:
                            continue
                        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                        for target in targets:
                            for member in ast.walk(target):
                                if isinstance(member, ast.Name):
                                    local[member.id] = False
                    elif isinstance(node, ast.Delete):
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                local.pop(target.id, None)
                methods.update(local)
            for method in sorted(name for name, callable_ in methods.items() if callable_ and name.startswith("test")):
                test_id = f"{module}.{name}.{method}"
                if test_id not in EXCLUDED:
                    row["selected_ids"].append(test_id)
        if not row["selected_ids"]:
            row["errors"].append("No explicitly selected tests")
        shards.append(row)
    if allowlist is None:
        split = []
        for row in shards:
            if row["module"] not in CLASS_SHARDS or row["errors"]:
                split.append(row)
                continue
            for name in row["classes"]:
                ids = [test for test in row["selected_ids"] if test.startswith(row["module"] + "." + name + ".")]
                if ids:
                    split.append({**row, "classes": [name], "selected_ids": ids})
        return split
    return shards


def runtime_identity():
    if Path(sys.executable).absolute() != RUNTIME or Path(sys.prefix).absolute() != RUNTIME.parents[1]:
        raise RuntimeError(f"Use the read-only Stage6 runtime: {RUNTIME}")
    expected = [str(ROOT / "src"), str(ROOT)]
    if os.environ.get("PYTHONPATH", "").split(os.pathsep) != expected:
        raise RuntimeError(f"Require explicit PYTHONPATH={os.pathsep.join(expected)}")
    for name, origin in (("boulder_v1", ROOT / "src/boulder_v1/__init__.py"),
                         ("scripts", ROOT / "scripts"), ("tests", ROOT / "tests")):
        spec = machinery.PathFinder.find_spec(name, sys.path)
        if spec is None or (Path(spec.origin).resolve() != origin if spec.origin else
                            list(spec.submodule_search_locations or []) != [str(origin)]):
            raise RuntimeError(f"Foreign package resolution: {name}")
    return dict(python=str(RUNTIME), version=sys.version, pythonpath=os.environ["PYTHONPATH"],
                packages={name: metadata.version(name) for name in ("mujoco", "numpy", "gymnasium", "psutil")})


class NonphysicalViolation(BaseException):
    """Not caught by production code's normal Exception recovery paths."""


class GuardState:
    def __init__(self):
        self.violations = []
        self.coverage = []
        self.phase = "before_test_import"

    def deny(self, entry):
        # Never retain arguments, native owners, exception objects or tracebacks.
        self.violations.append(dict(entry=entry, phase=self.phase))
        raise NonphysicalViolation(f"NONPHYSICAL guard: {entry}")


def guard_entry(module, name, state):
    """Replace the dictionary entry too: from-import and vars() expose no native."""
    def denied(*args, **kwargs):
        state.deny(f"{module.__name__}.{name}")

    if not isinstance(module, GuardedModule):
        module.__class__ = GuardedModule
        module._nonphysical_entries = {}
    module._nonphysical_entries[name] = (denied, state)
    ModuleType.__setattr__(module, name, denied)
    state.coverage.append(f"{module.__name__}.{name}")


def native_callable(value):
    return (inspect.isbuiltin(value) or inspect.ismethoddescriptor(value)
            or type(value).__module__.startswith(("mujoco", "pybind11")))


class GuardedModule(ModuleType):
    def __getattribute__(self, name):
        entries = ModuleType.__getattribute__(self, "__dict__").get("_nonphysical_entries", {})
        if name in entries:
            guard, state = entries[name]
            value = ModuleType.__getattribute__(self, "__dict__").get(name, guard)
            if native_callable(value):
                state.deny(f"restore native {self.__name__}.{name}")
            return value
        return ModuleType.__getattribute__(self, name)

    def __setattr__(self, name, value):
        entry = vars(self).get("_nonphysical_entries", {}).get(name)
        if entry and native_callable(value):
            entry[1].deny(f"restore native {self.__name__}.{name}")
        ModuleType.__setattr__(self, name, value)

    def __delattr__(self, name):
        entry = vars(self).get("_nonphysical_entries", {}).get(name)
        if entry:
            ModuleType.__setattr__(self, name, entry[0])
        else:
            ModuleType.__delattr__(self, name)


class ImportFence:
    def __init__(self, state, *, no_mujoco=False):
        self.state, self.no_mujoco = state, no_mujoco

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED_IMPORTS + (("mujoco",) if self.no_mujoco else ()):
            self.state.deny(f"real actor/training/native import {fullname}")
        if fullname in ("mujoco._functions", "mujoco._rollout"):
            self.state.deny(f"native module reinitialization {fullname}")


def install_guards():
    if any(name == "boulder_v1" or name.startswith(("boulder_v1.", "tests.")) for name in sys.modules):
        raise RuntimeError("Guards must precede every application/test import")
    state = GuardState()
    import mujoco
    import mujoco._functions
    import mujoco.rollout
    import mujoco._rollout

    names = ("mj_step", "mj_step1", "mj_step2")
    # Replace all already-imported aliases by identity, including private exports.
    originals = [getattr(mujoco, name) for name in names]
    originals += [mujoco.rollout.rollout, mujoco._rollout.Rollout]
    for module in tuple(sys.modules.values()):
        if isinstance(module, ModuleType) and module.__name__.startswith("mujoco"):
            for name, value in tuple(vars(module).items()):
                if any(value is original for original in originals):
                    guard_entry(module, name, state)
    del originals
    def rollout_denied(*args, **kwargs):
        state.deny("mujoco.rollout.Rollout.rollout")
    mujoco.rollout.Rollout.rollout = rollout_denied
    state.coverage.append("mujoco.rollout.Rollout.rollout")
    sys.meta_path.insert(0, ImportFence(state))
    return state


def install_io_fence(state, artifact_root=None):
    writable = (ROOT / "outputs", Path("/tmp/opencode"))
    protected = tuple(ROOT / "outputs" / name for name in (
        "macro1-contact-control-qualification-plan-v1", "functional-macro1-alignment-native-v1",
        "functional-macro1-continuation-native-v1", "functional-qualification-plan-v1"))
    if artifact_root:
        protected += (Path(artifact_root),)
    stdlib_archive = (Path(sys.base_prefix).resolve() / "lib"
                      / f"python{sys.version_info.major}{sys.version_info.minor}.zip")
    def resolved(value, dir_fd=None):
        path = Path(os.fsdecode(value))
        if not path.is_absolute() and dir_fd not in (None, -1):
            path = Path(f"/proc/self/fd/{dir_fd}").resolve() / path
        return path.resolve()
    def audit(event, args):
        paths = []
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            mode, flags = args[1:3]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            # Trusted operator-owned procfs namespace; no aliases or other reads.
            raw = os.fsdecode(args[0])
            if (not writing and mode in (None, "r", "rb", "rt")
                    and flags & os.O_ACCMODE == os.O_RDONLY
                    and re.fullmatch(r"/proc/(?:[0-9]+/(?:stat|status|statm)|stat|meminfo|self/stat)", raw, re.ASCII)):
                return
            path = Path(raw).resolve()
            # Metadata discovery probes this exact stdlib path even when absent.
            if not writing and path.suffix.lower() in CHECKPOINT_SUFFIXES and path != stdlib_archive:
                state.deny(f"checkpoint read {path}")
            if writing:
                paths = [(path, None)]
        elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.truncate", "os.utime"):
            dir_fd = (args[1] if event in ("os.remove", "os.rmdir") else args[-1]
                      if event in ("os.mkdir", "os.chmod", "os.utime") else None)
            paths = [(args[0], dir_fd)]
        elif event in ("os.rename", "os.link"):
            paths = [(args[0], args[2]), (args[1], args[3])]
        elif event == "os.symlink":
            paths = [(args[1], args[2])]
        elif event == "ctypes.dlopen":
            # ctypes initializes pythonapi with PyDLL(None), not a library load.
            if args[0] is not None:
                state.deny(event)
        elif event in ("ctypes.dlsym", "ctypes.dlsym/handle"):
            symbol = os.fsdecode(args[1]) if isinstance(args[1], (str, bytes)) else args[1]
            if symbol in ("mj_step", "mj_step1", "mj_step2"):
                state.deny(f"{event} {symbol}")
        elif event in ("os.system", "os.fork", "os.forkpty", "os.exec", "os.posix_spawn"):
            state.deny(event)
        for value, dir_fd in paths:
            if isinstance(value, (str, bytes, os.PathLike)):
                path = resolved(value, dir_fd)
                if (any(path.is_relative_to(root) for root in protected)
                        or not any(path.is_relative_to(root) for root in writable)):
                    state.deny(f"write outside active outputs/scratch {path}")
    sys.addaudithook(audit)


def guard_child_processes(state):
    original = subprocess.Popen
    def child_audit(event, args):
        if event == "subprocess.Popen":
            command = args[1]
            if not (isinstance(command, (list, tuple)) and len(command) >= 4
                    and command[0] == sys.executable and command[1] == "-B"
                    and ((command[2] == "-c" and command[3].startswith(
                        "from scripts.run_reliability_tests import readonly_probe; readonly_probe("))
                         or (command[2] == str(Path(__file__).resolve()) and len(command) == 5
                             and command[3] == "--guard-probe"
                              and command[4] in ("setup", "caught", "aliases")))):
                state.deny("unguarded subprocess audit")
    sys.addaudithook(child_audit)
    def popen(command, *args, **kwargs):
        if kwargs.get("shell") or not isinstance(command, (list, tuple)):
            state.deny("unguarded subprocess")
        command = list(map(os.fspath, command))
        if command[:3] == [sys.executable, "-B", "-c"] and len(command) == 4:
            # Import-only audit probes must stay lazy. Deny native/actor imports
            # in their interpreter instead of eagerly importing MuJoCo there.
            command[3] = ("from scripts.run_reliability_tests import readonly_probe; "
                          f"readonly_probe({command[3]!r})")
        elif not (command[:3] == [sys.executable, "-B", str(Path(__file__).resolve())]
                  and len(command) == 5 and command[3] == "--guard-probe"
                   and command[4] in ("setup", "caught", "aliases")):
            state.deny("unguarded subprocess")
        return original(command, *args, **kwargs)
    subprocess.Popen = popen


def readonly_probe(code):
    state = GuardState()
    sys.meta_path.insert(0, ImportFence(state, no_mujoco=True))
    install_io_fence(state)
    def no_child(event, args):
        if event == "subprocess.Popen":
            state.deny("nested probe subprocess")
    sys.addaudithook(no_child)
    exec(compile(code, "<guarded-import-probe>", "exec"), {"__name__": "__main__"})
    if state.violations:
        raise SystemExit(1)


class ReportingResult(unittest.TextTestResult):
    def __init__(self, *args, state, **kwargs):
        super().__init__(*args, **kwargs)
        self.state, self.executed_ids = state, []

    def startTest(self, test):
        if self.state.violations:
            self.stop()
            raise NonphysicalViolation("Earlier guard violation; refusing to resume tests")
        self.state.phase = test.id()
        self.executed_ids.append(test.id())
        super().startTest(test)

    def stopTest(self, test):
        super().stopTest(test)
        if self.state.violations:
            self.stop()


def execute_shard(shard, state):
    state.phase = "test_import_and_class_setup"
    module = importlib.import_module(shard["module"])
    if Path(module.__file__).resolve() != ROOT / shard["source"]:
        raise RuntimeError("Foreign test module")
    actual_ids = []
    cases = {}
    for class_name in shard["classes"]:
        case = getattr(module, class_name)
        if not issubclass(case, unittest.TestCase) or case.__module__ != shard["module"]:
            raise RuntimeError(f"Unregistered test class: {class_name}")
        cases[class_name] = case
        actual_ids.extend(test_id for method in unittest.TestLoader().getTestCaseNames(case)
                          if (test_id := f"{shard['module']}.{class_name}.{method}") not in EXCLUDED)
    if actual_ids != shard["selected_ids"]:
        raise RuntimeError(f"Static/unittest selected IDs disagree for {shard['module']}")
    suite = unittest.TestSuite()
    for test_id in shard["selected_ids"]:
        _, class_name, method = test_id.rsplit(".", 2)
        test = cases[class_name](method)
        if test.id() != test_id:
            raise RuntimeError(f"Runtime test identity differs from selection: {test_id}")
        suite.addTest(test)
    text_runner = unittest.TextTestRunner(verbosity=2, failfast=True)
    result = ReportingResult(text_runner.stream, text_runner.descriptions, text_runner.verbosity, state=state)
    text_runner.resultclass = lambda *a, **kw: result
    fatal_errors = []
    try:
        text_runner.run(suite)
    except BaseException as error:
        import traceback
        trace = "".join(traceback.format_exception(error))
        print(trace, file=sys.stderr)
        fatal_errors.append(dict(id=state.phase, traceback=trace))
    return dict(tests_run=result.testsRun, executed_ids=result.executed_ids,
                skips=[dict(id=t.id(), reason=why) for t, why in result.skipped],
                failures=[dict(id=t.id(), traceback=trace) for t, trace in result.failures],
                errors=[dict(id=t.id(), traceback=trace) for t, trace in result.errors] + fatal_errors,
                expected_failures=[t.id() for t, _ in result.expectedFailures],
                unexpected_successes=[t.id() for t in result.unexpectedSuccesses],
                ok=result.wasSuccessful() and not state.violations and not fatal_errors)


def write_json(path, value):
    with Path(path).open("x", encoding="ascii") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def checked_output(path):
    path = Path(path).absolute()
    if path != path.resolve() or not path.is_relative_to(ROOT / "outputs") or path == ROOT / "outputs":
        raise ValueError("Output must be a new canonical directory beneath active outputs")
    return path


def worker(manifest_path, module, result_path, class_name=None):
    runtime_identity()
    manifest_path, result_path = Path(manifest_path), Path(result_path)
    checked_output(result_path.parent)
    if manifest_path != result_path.parent / "manifest.json":
        raise ValueError("Worker manifest/result directory mismatch")
    manifest = json.loads(manifest_path.read_text())
    limits = manifest["limits"]
    if limits != {**LIMITS, "rss_gib": limits.get("rss_gib")} or limits["rss_gib"] not in (2, 4):
        raise ValueError("Invalid worker limits")
    if module not in ALLOWLIST or source_hashes() != manifest["all_source_sha256_before"]:
        raise RuntimeError("Unregistered module or changed frozen source")
    shard = next(row for row in selected_shards() if row["module"] == module
                 and (row["classes"] == [class_name] if class_name is not None else module not in CLASS_SHARDS))
    if shard["errors"] or shard not in manifest["shards"]:
        raise RuntimeError("Missing or changed allowlisted tests")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    # The parent caps process-tree RSS; native arenas may reserve much larger VMS.
    state = install_guards()
    install_io_fence(state, Path(manifest["artifact_root"]) if manifest["artifact_root"] else None)
    guard_child_processes(state)
    started = time.monotonic()
    try:
        result = execute_shard(shard, state)
    except BaseException as error:
        import traceback
        result = dict(ok=False, tests_run=0, executed_ids=[], skips=[], failures=[],
                      errors=[dict(id=module, traceback="".join(traceback.format_exception(error)))])
    result.update(guard_violations=state.violations, guard_coverage=state.coverage,
                  elapsed_s=time.monotonic() - started,
                  inherited_ru_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  ru_maxrss_note="May include launcher-inherited high water; diagnostic only, never used for RSS caps.",
                  cpu_affinity=sorted(os.sched_getaffinity(0)))
    write_json(result_path, result)
    return 0 if result["ok"] else 1


def watch_process(process, timeout, rss_cap):
    import psutil
    started, peak, reason = time.monotonic(), None, None
    while process.poll() is None:
        try:
            owner = psutil.Process(process.pid)
            rss = sum(p.memory_info().rss for p in [owner, *owner.children(recursive=True)] if p.is_running())
            peak = max(peak or 0, rss)
        except psutil.NoSuchProcess:
            pass
        if peak is not None and peak > rss_cap:
            reason = "process_tree_rss_cap"
        elif time.monotonic() - started >= timeout:
            reason = "wall_timeout"
        if reason:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            break
        time.sleep(.02)
    process.wait()
    # Kill lingering descendants, including after a normal worker exit.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return dict(returncode=process.returncode, sampled_tree_peak_rss_bytes=peak,
                rss_measurement="parent_psutil_sampled_process_tree",
                elapsed_s=time.monotonic() - started, abort_reason=reason)


def guard_probe(kind):
    """Synthetic subprocess fixture: a guard attempt, never a native episode."""
    state = install_guards()
    install_io_fence(state)
    guard_child_processes(state)
    from tests.test_reliability_test_runner import toy_guard_suite
    try:
        result = unittest.TextTestRunner(verbosity=0, failfast=True).run(toy_guard_suite(kind, state))
        tests_run, successful = result.testsRun, result.wasSuccessful()
    except NonphysicalViolation:
        # unittest intentionally lets BaseException escape setUpClass.
        tests_run, successful = 0, False
    print(json.dumps(dict(tests_run=tests_run, violations=state.violations,
                         coverage=state.coverage, successful=successful)))
    return 1 if state.violations or not successful else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--worker", choices=ALLOWLIST, help=argparse.SUPPRESS)
    modes.add_argument("--guard-probe", choices=("setup", "caught", "aliases"), help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--class-name", help=argparse.SUPPRESS)
    parser.add_argument("--rss-gib", type=int, choices=(2, 4), default=2)
    parser.add_argument("--artifact-root", type=Path, help="Optional historical root, read-only; no model loads")
    args = parser.parse_args(argv)
    runtime = runtime_identity()
    if args.class_name is not None and not args.worker:
        parser.error("--class-name is an internal worker argument")
    if args.guard_probe:
        return guard_probe(args.guard_probe)
    if args.worker:
        return worker(args.manifest, args.worker, args.result, args.class_name)
    started = time.monotonic()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    limits = {**LIMITS, "rss_gib": args.rss_gib}
    before, shards = source_hashes(), selected_shards()
    artifact = args.artifact_root.absolute() if args.artifact_root else None
    if artifact and (artifact != artifact.resolve() or not artifact.is_dir() or artifact.is_relative_to(ROOT)):
        raise ValueError("Historical artifact root must be an existing canonical directory outside active root")
    manifest = dict(format_version="nonphysical_reliability_v1", scope="bounded NONPHYSICAL selected tests only",
        active_root=str(ROOT), runtime=runtime, limits=limits, shards=shards,
        excluded_ids=EXCLUDED, all_source_sha256_before=before,
        selected_source_sha256={p: sha for p, sha in before.items() if p.startswith("src/")
            or p == "scripts/run_reliability_tests.py" or p in {s["source"] for s in shards}},
        artifact_root=str(artifact) if artifact else None, artifact_models_loaded=False,
        native_episodes=0, full_suite_claimed=False, native_validation_authorized=False)
    if args.plan and not args.output:
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0
    if args.output is None:
        parser.error("--run requires a new --output directory under active outputs")
    output = checked_output(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", manifest)
    if args.plan:
        return 0
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PYTHONDONTWRITEBYTECODE": "1",
           "TMPDIR": "/tmp/opencode", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "MUJOCO_GL": "egl"}
    reports, errors = [], [f"{s['module']}: {e}" for s in shards for e in s["errors"]]
    for index, shard in enumerate(shards):
        if errors:
            break
        remaining = limits["total_timeout_s"] - (time.monotonic() - started) - 2.
        if remaining <= 0:
            errors.append("Total wall budget exhausted; no further dispatch")
            break
        result_path = output / f"{index:02d}-{shard['module']}.json"
        log = output / f"{index:02d}-{shard['module']}.log"
        command = [str(RUNTIME), "-B", str(Path(__file__).resolve()), "--worker", shard["module"],
                   "--manifest", str(output / "manifest.json"), "--result", str(result_path)]
        if shard["module"] in CLASS_SHARDS:
            command += ["--class-name", shard["classes"][0]]
        process = None
        try:
            with log.open("x", encoding="utf-8") as stream:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                status = watch_process(process, min(limits["shard_timeout_s"], remaining), args.rss_gib * 1024**3)
            result = (json.loads(result_path.read_text()) if result_path.exists()
                      else dict(ok=False, errors=["No worker receipt"]))
        except BaseException as error:
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            status = dict(returncode=process.returncode if process else None,
                          abort_reason=f"dispatch/watch/receipt error: {type(error).__name__}: {error}")
            result = dict(ok=False, errors=[status["abort_reason"]])
        reports.append(dict(module=shard["module"], selected_ids=shard["selected_ids"],
                            stdout_log=str(log.relative_to(ROOT)), process=status, result=result))
        if status["returncode"] or status["abort_reason"] or not result["ok"]:
            errors.append(f"{shard['module']}: failed closed; no retry or further dispatch")
    after = source_hashes()
    if before != after:
        errors.append("Source changed during run; results cannot certify the current tree")
    report = dict(manifest=manifest, shards=reports, errors=errors,
        peak_rss_bytes=max((s["process"]["sampled_tree_peak_rss_bytes"] for s in reports
                           if s["process"].get("sampled_tree_peak_rss_bytes") is not None), default=None),
        rss_measurement="parent_psutil_sampled_process_tree",
        all_source_sha256_after=after, sources_unchanged=before == after,
        selected_source_sha256_after={p: after.get(p) for p in manifest["selected_source_sha256"]},
        selected_count=sum(len(s["selected_ids"]) for s in shards),
        tests_run=sum(s["result"].get("tests_run", 0) for s in reports),
        skipped_count=sum(len(s["result"].get("skips", [])) for s in reports),
        failure_count=sum(len(s["result"].get("failures", [])) for s in reports),
        error_count=sum(len(s["result"].get("errors", [])) for s in reports),
        elapsed_s=time.monotonic() - started, complete=len(reports) == len(shards) and not errors,
        selected_checks_passed=not errors and len(reports) == len(shards), full_suite_passed=False,
        native_validation_passed=False, native_validation_authorized=False)
    write_json(output / "report.json", report)
    print(f"NONPHYSICAL tests_run={report['tests_run']} selected={report['selected_count']} "
          f"complete={report['complete']} report={output / 'report.json'}")
    return 0 if report["selected_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
