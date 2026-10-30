#!/usr/bin/env python3
"""Focused Macro 2 pre-approval checks with native/actor/I/O/child guards."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.parent != ROOT / "outputs" or output.exists() or output.is_symlink():
        parser.error("Require a new file directly under this worktree's outputs/")
    os.environ.setdefault("TMPDIR", "/tmp/opencode")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    from scripts.run_reliability_tests import install_guards, install_io_fence, guard_child_processes
    guards = install_guards()
    install_io_fence(guards)
    guard_child_processes(guards)
    paths = sorted(path for folder in ("src", "scripts", "tests", "configs")
        for path in (ROOT / folder).rglob("*") if path.suffix in (".py", ".json", ".in", ".lock"))
    def hashes():
        return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    before, started = hashes(), time.monotonic()
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name)
        for name in ("tests.test_macro2_baseline", "tests.test_motor_skill"))
    def origins():
        imported = {}
        for name, module in tuple(sys.modules.items()):
            if name.startswith(("boulder_v1.", "scripts.", "tests.")) and getattr(module, "__file__", None):
                path = Path(module.__file__).resolve()
                if not path.is_relative_to(ROOT):
                    raise RuntimeError(f"Foreign project module: {name}: {path}")
                imported[name] = str(path.relative_to(ROOT))
        return imported
    origins()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    imported = origins()
    unchanged = before == hashes()
    report = dict(scope="Focused nonphysical pre-approval checks, not native validation or training",
        complete=result.wasSuccessful() and not result.skipped and not guards.violations and unchanged,
        tests_run=result.testsRun, failures=[(str(test), text) for test, text in result.failures],
        errors=[(str(test), text) for test, text in result.errors], skips=result.skipped,
        native_steps_executed=0, training_updates=0, guard_violations=guards.violations,
        guard_coverage=guards.coverage, sources_unchanged=unchanged, sources=before,
        imported_source_modules=imported, python_executable=sys.executable, python_version=sys.version,
        elapsed_s=time.monotonic() - started)
    output.parent.mkdir(exist_ok=True)
    with output.open("x", encoding="ascii") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
