#!/usr/bin/env python3
"""Fixed CPU-only protocol bodies, not a physics-dispatch or qualification test.

Only source-bound unit_test_only authorities in canonical /tmp/opencode paths
can enter this lane. Every CLI role installs the same backend and SQL fences.
No source/module/command selector is accepted from a request.
"""
import argparse
import builtins
import importlib
import importlib.abc
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import autonomous_contact_task_campaign as campaign

stage, long = campaign.stage, campaign.long
SCRIPT = Path(__file__).resolve()
PROTOCOL = "autonomous_contact_task_cpu_protocol_v1"
CAPACITY = "fixed_cpu_test_capacity_v1"
CASES = frozenset(("parent", "child_reads_parent", "scientific_failure", "exit7", "exit9",
    "quota_overrun", "bad_child_receipt", "checkpoint", "sleep", "launcher_death",
    "invalid_complete", "precreate_result"))
_GUARDS_INSTALLED = False


def install_guards():
    """Process-local and idempotent; also installed in worker and guardian CLIs."""
    global _GUARDS_INSTALLED
    if _GUARDS_INSTALLED:
        return
    forbidden = {"mujoco", "jax", "jaxlib", "warp", "torch", "optax", "OpenGL", "boulder_v1",
        "brax", "cupy", "cuda", "nvidia"}
    physical = {"autonomous_contact_task_worker", "contact_task_native", "contact_task_video",
        "contact_task_legacy", "stage1_worker", "rest_worker", "stage2_worker", "long_stage2_worker"}

    def deny(name):
        if name.split(".")[0] in forbidden or name.removeprefix("scripts.") in physical:
            raise RuntimeError("CPU protocol forbids backend/physical worker import: " + name)

    original_import, original_module = builtins.__import__, importlib.import_module

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        deny(name)
        if name == "scripts":
            for part in fromlist or ():
                deny("scripts." + part)
        return original_import(name, globals, locals, fromlist, level)

    def guarded_module(name, package=None):
        deny(importlib.util.resolve_name(name, package) if name.startswith(".") else name)
        return original_module(name, package)

    class BackendFence(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            deny(fullname)
            return None

    def audit(event, args):
        # Covers sqlite3.connect aliases too, including read-only URI opens.
        if event == "sqlite3.connect":
            raw = os.fsdecode(args[0])
            parsed = urlsplit(raw)
            if raw.startswith("file:"):
                if parsed.netloc not in ("", "localhost"):
                    raise RuntimeError("CPU protocol forbids nonlocal SQL")
                raw = unquote(parsed.path)
            path = Path(raw)
            if not path.is_absolute() or path != path.resolve() or not path.is_relative_to("/tmp/opencode"):
                raise RuntimeError("CPU protocol forbids non-temporary SQL: " + raw)
        if event == "subprocess.Popen":
            executable, argv = args[:2]
            # Only the fixed campaign CLI can be launched by this lane.
            if (not isinstance(argv, (tuple, list)) or len(argv) < 5
                    or Path(os.fsdecode(executable)).resolve() != Path(sys.executable).resolve()
                    or argv[1:3] != ["-B", str(campaign.SCRIPT)]
                    or argv[3] not in ("--run", "--worker", "--watch", "--status", "--finish")
                    or "--synthetic-protocol" not in argv):
                raise RuntimeError("CPU protocol forbids arbitrary subprocess commands")
        if event in ("os.system", "os.posix_spawn", "os.exec", "os.fork", "os.forkpty"):
            raise RuntimeError("CPU protocol forbids arbitrary process entry points")

    for name in sys.modules:
        deny(name)
    builtins.__import__ = guarded_import
    importlib.import_module = guarded_module
    sys.meta_path.insert(0, BackendFence())
    sys.addaudithook(audit)
    _GUARDS_INSTALLED = True


def source_binding():
    return {str(path.relative_to(ROOT)): stage.base.sha(path) for path in (campaign.SCRIPT, SCRIPT)}


class SyntheticAuthority(campaign.Supervisor):
    def __init__(self, directory=None, authorization=None):
        install_guards()
        if directory is None or authorization is None:
            raise ValueError("CPU protocol requires explicit temporary paths")
        paths = [Path(value) for value in (directory, authorization)]
        if any(not p.is_absolute() or p != p.resolve() or not p.is_relative_to("/tmp/opencode") for p in paths):
            raise ValueError("CPU protocol requires canonical /tmp/opencode paths")
        rules = stage.read_json(paths[1])
        if (not isinstance(rules, dict) or rules.get("unit_test_only") is not True or rules.get("protocol_probe") != PROTOCOL
                or rules.get("protocol_sources") != source_binding()
                or rules.get("protocol_capacity") not in (None, CAPACITY)):
            raise ValueError("Require source-bound temporary CPU protocol authority")
        if any(Path(name) != Path(name).resolve() or not Path(name).is_relative_to("/tmp/opencode")
                for name in rules.get("old_account_sha256", {})):
            raise ValueError("CPU protocol permits only inert temporary history")
        super().__init__(*paths)

    def validate_config(self, config):
        if (not isinstance(config, dict) or not isinstance(config.get("protocol_case"), str)
                or config["protocol_case"] not in CASES):
            raise ValueError("Require a fixed CPU protocol_case")
        case = config["protocol_case"]
        c = super().validate_config({k: v for k, v in config.items() if k != "protocol_case"})
        if c["mode"] != "pose_opt" or c["operation"] != "author" or c["task_list"] is not None:
            raise ValueError("CPU protocol uses only toy POSE_OPT authoring, never physical operations")
        if case == "child_reads_parent" and c["bank_job"] is None:
            raise ValueError("Child requires a sealed parent")
        return c | dict(protocol_case=case)

    def command(self, job):
        return [sys.executable, "-B", str(campaign.SCRIPT), "--worker", str(Path(job["output"])/"request.json"),
            "--synthetic-protocol", "--directory", str(self.directory), "--authorization", str(self.authorization)]

    def watcher_command(self, identity):
        return super().watcher_command(identity) + ["--synthetic-protocol"]

    def memory(self, *, admission=False):
        if self.rules.get("protocol_capacity") == CAPACITY:
            return dict(total_bytes=64*long.GIB, effective_limit_bytes=64*long.GIB,
                available_bytes=38*long.GIB, cgroups=[], synthetic=True)
        return super().memory(admission=admission)


def run(config, budget, output, supervisor):
    """Bounded numeric toys. The real dispatcher owns all receipts/counters."""
    import numpy as np
    from scripts.contact_task_worker import _producer

    case = config["protocol_case"]
    stage.write_json(output/"body.json", dict(pid=os.getpid(), parent=os.getppid(), case=case,
        guards_installed=_GUARDS_INSTALLED))
    if case in ("exit7", "exit9"):
        raise SystemExit(int(case[4:]))
    if case == "invalid_complete":
        return dict(complete=1)
    if case == "precreate_result":
        stage.write_json(output/"result.json", dict(illegal_worker_result=True))
    if case == "bad_child_receipt":
        stage.write_json(output/"supervisor.json", dict(illegal_worker_receipt=True))
        # The inherited LIVE inventory rejects a receipt owned by the launcher.
        supervisor.integrity(budget.job)
    if case in ("sleep", "launcher_death"):
        deadline = time.monotonic() + (2. if case == "sleep" else 30.)
        while time.monotonic() < deadline:
            budget.check()
            time.sleep(.03)
    if case == "child_reads_parent":
        parent = _producer(supervisor, config["bank_job"], ("pose_opt",), ("opaque.json",))
        value = stage.read_json(Path(parent["output"])/"opaque.json")
        stage.write_json(output/"parent-read.json", dict(parent=parent["id"], value=value))
    if case == "parent":
        stage.write_json(output/"opaque.json", dict(kind="CPU protocol opaque payload", value=17))
    value, start = np.float64(0), 0
    if case == "checkpoint" and config["checkpoint_job"] is not None:
        parent = _producer(supervisor, config["checkpoint_job"], ("pose_opt",),
            (config["checkpoint"]+"/state.npz", config["checkpoint"]+"/manifest.json"))
        path = Path(parent["output"])/config["checkpoint"]
        manifest = stage.read_json(path/"manifest.json")
        if manifest.get("schema") != PROTOCOL or manifest.get("sha256") != stage.base.sha(path/"state.npz"):
            raise stage.HardViolation("Toy checkpoint binding changed")
        with np.load(path/"state.npz", allow_pickle=False) as state:
            if (set(state.files) != {"value", "step"} or state["value"].shape != ()
                    or state["value"].dtype != np.dtype("float64") or not np.isfinite(state["value"])
                    or state["step"].shape != () or state["step"].dtype != np.dtype("int64")
                    or int(state["step"]) != manifest.get("step")):
                raise stage.HardViolation("Invalid numeric toy checkpoint")
            value, start = np.float64(state["value"]), int(state["step"])
    for _ in range(config["updates"]):
        budget.charge("optimizer_updates")
        value += 1
    if case == "quota_overrun":
        stage.write_json(output/"quota-filled.json", dict(actual_resources=budget.actual))
        budget.charge("optimizer_updates", 1)
        stage.write_json(output/"after-excess.json", dict(unreachable=True))
    if case == "checkpoint":
        path = output/"checkpoint"
        path.mkdir()
        with (path/"state.npz").open("xb") as stream:
            np.savez(stream, value=value, step=np.int64(start+config["updates"]))
        stage.write_json(path/"manifest.json", dict(schema=PROTOCOL, step=start+config["updates"],
            sha256=stage.base.sha(path/"state.npz")))
    return dict(complete=case != "scientific_failure", status="SCIENTIFIC_FAILURE" if case == "scientific_failure"
        else "CPU_PROTOCOL_COMPLETE", protocol_case=case, value=float(value), start_step=start,
        physics_executed=False)


def dispatch(request, supervisor):
    """Mirror Stage1's envelope/persistence, but never enter its physical fence."""
    if type(supervisor) is not SyntheticAuthority:
        raise ValueError("CPU protocol dispatch requires temporary SyntheticAuthority")
    install_guards()
    request = Path(request)
    try:
        job = stage.read_json(request)
        if (not isinstance(job.get("id"), str) or re.fullmatch("[0-9a-f]{32}", job["id"]) is None
                or request != request.resolve() or request != supervisor.directory/job["id"]/"request.json"
                or job["output"] != str(request.parent)):
            raise stage.HardViolation("Noncanonical CPU protocol request")
    except Exception as exc:
        supervisor.record_hard_stop(None, "Worker request integrity failure: " + str(exc))
        raise
    budget = None
    try:
        budget = stage.prove_worker(job, supervisor)
        result = run(job["config"], budget, request.parent, supervisor)
        if not isinstance(result, dict) or type(result.get("complete")) is not bool:
            raise stage.HardViolation("CPU protocol must return a boolean complete flag")
        supervisor.live_integrity()
        budget.check()
        try:
            stage.write_json(request.parent/"result.json", result | dict(schema="stage1_result_v1", actual_resources=budget.actual))
        except (OSError, TypeError, ValueError) as exc:
            raise stage.HardViolation("Result sealing unavailable: " + str(exc)) from exc
        return int(not result["complete"])
    except BaseException as exc:
        if isinstance(exc, (stage.HardViolation, OSError)) or stage.gpu.resource_failure(exc):
            supervisor.record_hard_stop(job["id"], "Stage1 worker: " + str(exc))
        stage.write_json(request.parent/"failure.json", dict(error=f"{type(exc).__name__}: {exc}",
            actual_resources=stage.ZERO.copy() if budget is None else budget.actual))
        if isinstance(exc, SystemExit) and type(exc.code) is int and exc.code in (7, 9):
            return exc.code
        return 1
    finally:
        try:
            with supervisor.db() as db:
                live = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (job["id"],)).fetchone()[0])
                supervisor._put(db, live | dict(actual_resources=stage.ZERO.copy() if budget is None else budget.actual))
        except Exception as exc:
            supervisor.record_hard_stop(job["id"], "Worker accounting unavailable: " + str(exc))


def main(argv=None):
    install_guards()
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run")
    modes.add_argument("--worker", type=Path)
    modes.add_argument("--watch")
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--finish", action="store_true")
    parser.add_argument("--synthetic-protocol", action="store_true", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--runtime-cap-s", type=float, default=20.)
    parser.add_argument("--owned", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    # Reject unsafe paths before even the guardian's emergency persistence path.
    if any(not p.is_absolute() or p != p.resolve() or not p.is_relative_to("/tmp/opencode")
            for p in (args.directory, args.authorization)):
        parser.error("CPU protocol requires canonical /tmp/opencode paths")
    cached = json.loads(args.owned) if args.watch and args.owned else None
    try:
        supervisor = SyntheticAuthority(args.directory, args.authorization)
    except BaseException as exc:
        if cached is not None:
            # Match the inherited guardian's owned-process emergency cleanup.
            try:
                SyntheticAuthority.cleanup(object.__new__(SyntheticAuthority), cached)
            finally:
                stage.persist_stop(args.directory, "Guardian startup failure: " + str(exc), args.watch)
        raise
    if args.watch:
        supervisor.watch(args.watch, cached)
        return 0
    if args.worker:
        return dispatch(args.worker, supervisor)
    if args.status:
        print(json.dumps(supervisor.status(), indent=2))
        return 0
    if args.finish:
        print(supervisor.finish())
        return 0
    result = supervisor.execute(supervisor.reserve(json.loads(args.run), args.runtime_cap_s))
    print(json.dumps(result, indent=2))
    return int(result["state"] != "succeeded")


if __name__ == "__main__":
    raise SystemExit(main())
