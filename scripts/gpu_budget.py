#!/usr/bin/env python3
"""Independent local GPU smoke supervisor. Imports no physics/learning backend.

Workers call prove_worker before importing GPU libraries. Reuses active_budget's
atomic ledger, launch/guardian lifecycle and Linux parent-death WorkerBudget.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))
from scripts import active_budget as base

WORKTREE = Path("/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural")
AUTH = ROOT / "configs/macro2_gpu_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-gpu-v1"
RUNTIME = ROOT / ".venv/bin/python"
AUTH_ID = "macro2-gpu-v1"
CLEANUP_S = 5.
MODES = ("compat", "parity", "benchmark", "train_smoke")
BACKENDS = ("mjx-warp", "direct-warp", "mjx-jax")
PROFILES = ("baseline", "longer", "shorter")
ZERO = dict.fromkeys(base.COUNTERS, 0)


def resource_failure(error):
    """Wrapped CUDA FFI allocation errors do not retain an OOM exception type."""
    pending=[error]; seen=set()
    while pending:
        value=pending.pop()
        if id(value) in seen: continue
        seen.add(id(value))
        if isinstance(value,MemoryError): return True
        text=str(value).lower()
        if any(marker in text for marker in ("out of memory","out_of_memory","resource_exhausted",
                "failed to allocate","cannot allocate memory","operational buffer overflow","operational simulation overflow")):
            return True
        if isinstance(value,BaseException):
            pending.extend(x for x in (value.__cause__,value.__context__) if x is not None)
    return False


class Supervisor(base.Supervisor):
    authorization_id=AUTH_ID
    canonical_directory=RUNS
    canonical_authorization=AUTH
    worker_script=ROOT/"scripts/gpu_experiments.py"
    maximum_runtime_s=2700
    maximum_native_intervals=2000
    maximum_updates=2
    maximum_horizon=32

    def __init__(self, directory=RUNS, authorization=AUTH):
        self.directory, self.authorization = Path(directory).absolute(), Path(authorization).absolute()
        self.rules = r = json.loads(self.authorization.read_text())
        if (r.get("authorization_id") != self.authorization_id or r.get("gpu_physics_authorized") is not True
                or r.get("train_smoke_authorized") is not True or r.get("cost_usd") != 0
                or r.get("cloud_authorized") is not False or r.get("substantial_rl_authorized") is not False
                or type(r.get("cleanup_reserve_s")) is not int or r["cleanup_reserve_s"] != CLEANUP_S):
            raise ValueError("Wrong independent local GPU smoke authorization")
        for key, maximum in dict(aggregate_runtime_s=self.maximum_runtime_s, per_job_runtime_s=600, max_workers=1,
                max_application_processes=2, aggregate_cpu_tree_rss_bytes=4 * 1024**3,
                gpu_vram_bytes=5 * 1024**3, max_nworld=1024, max_steps=256, max_updates=self.maximum_updates,
                max_horizon=self.maximum_horizon, max_native_parity_intervals=self.maximum_native_intervals).items():
            if type(r.get(key)) is not int or not 0 < r[key] <= maximum:
                raise ValueError("Authorization exceeds hard limit: " + key)
        if type(r.get("gpu_capacity_reserve_bytes")) is not int or r["gpu_capacity_reserve_bytes"] < 1024**3:
            raise ValueError("Require at least 1 GiB GPU free")
        if r.get("unit_test_only") not in (None, True, False) or (
                "unit_test_only" in r and type(r["unit_test_only"]) is not bool):
            raise ValueError("unit_test_only must be a boolean")
        if self.directory != self.directory.resolve() or self.authorization != self.authorization.resolve():
            raise ValueError("Require canonical account/authorization paths, not aliases")
        if r.get("unit_test_only"):
            if not all(p.is_relative_to("/tmp/opencode") for p in (self.directory, self.authorization)):
                raise ValueError("Synthetic accounts must stay in /tmp/opencode")
        elif (ROOT != WORKTREE or self.directory != self.canonical_directory or self.authorization != self.canonical_authorization
                or r.get("worktree") != str(WORKTREE) or r.get("runs") != str(self.canonical_directory.relative_to(ROOT))):
            raise ValueError("Real grant has one canonical worktree/account")
        inventory = r.get("old_account_sha256")
        if not isinstance(inventory, dict) or not inventory:
            raise ValueError("Require preserved old-account byte inventory")
        for path, digest in inventory.items():
            if (not Path(path).is_absolute() or not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("Invalid old-account byte inventory")

    def validate_config(self, config):
        if (not isinstance(config, dict) or set(config) - {
                "mode", "backend", "nworld", "steps", "updates", "horizon", "profile", "collision"}
                or config.get("mode") not in MODES or config.get("backend") not in BACKENDS):
            raise ValueError("Require known GPU mode/backend/config keys")
        config = dict(nworld=1, steps=16, updates=1 if config["mode"] == "train_smoke" else 0,
            horizon=8, profile="baseline",collision="native" if config["mode"]=="compat" else "analytic_box") | config
        for key, minimum, maximum in (("nworld", 1, self.rules["max_nworld"]),
                ("steps", 1, self.rules["max_steps"]), ("updates", 0, self.rules["max_updates"]),
                ("horizon", 1, self.rules["max_horizon"])):
            if type(config[key]) is not int or not minimum <= config[key] <= maximum:
                raise ValueError("Invalid GPU smoke knob: " + key)
        if config["profile"] not in PROFILES or (config["mode"] != "train_smoke" and config["updates"] != 0):
            raise ValueError("Only fixed profiles and train_smoke optimizer updates are allowed")
        if config["collision"] not in ("native","tight_ccd","analytic_box"):
            raise ValueError("Unknown collision diagnostic setting")
        if config["mode"] != "compat" and config["backend"] != "mjx-warp":
            raise ValueError("Environment and parity use selected MJX-Warp; other backends use compat")
        if config["mode"] == "compat" and config["collision"] != "native":
            raise ValueError("Compatibility uses the unmodified model settings")
        return config

    def verify_old_accounts(self):
        for name, digest in self.rules["old_account_sha256"].items():
            path = Path(name)
            if path != path.resolve() or base.sha(path) != digest:
                raise RuntimeError("Preserved old account bytes changed: " + name)
            if path.suffix == ".sqlite3" and any(Path(name + suffix).exists() for suffix in ("-wal", "-journal")):
                raise RuntimeError("Old account has unsealed SQLite sidecar: " + name)

    def record_resource_failure(self,identity,error):
        if not resource_failure(error): raise ValueError("Not a recognized resource failure")
        reason="Resource failure; stop dispatch: "+str(error)
        with self.db() as db:
            job=json.loads(db.execute("SELECT payload FROM jobs WHERE id=?",(identity,)).fetchone()[0])
            db.execute("INSERT OR IGNORE INTO metadata VALUES('halt',?)",(reason,))
            if job["state"] not in base.FINAL:
                job.update(hard_limit=True,watchdog_stop=reason); self._put(db,job)
        return reason

    def quota(self,config):
        return ZERO | {"native_intervals": self.rules["max_native_parity_intervals"] if config["mode"] == "parity" else 0,
            "optimizer_updates": config["updates"],"policy_decisions":config["nworld"]*(
                2*config["steps"]+2+config["updates"]*config["horizon"])
                if config["mode"] in ("benchmark","train_smoke") else 0}

    def reserve(self, config, runtime_cap_s=600):
        config = self.validate_config(config)
        if (type(runtime_cap_s) not in (int, float) or not math.isfinite(runtime_cap_s)
                or not CLEANUP_S + 1 <= runtime_cap_s <= self.rules["per_job_runtime_s"]):
            raise ValueError("Invalid runtime cap including cleanup reserve")
        snapshot = base.sources()
        quota = self.quota(config)
        with self.db() as db:
            status = self._status(db)
            if status["halt_reason"] or any(j["state"] == "uncertain" for j in status["jobs"]):
                raise RuntimeError("GPU account halted or unknown exposure")
            if any(j["state"] not in base.FINAL for j in status["jobs"]):
                raise RuntimeError("One application worker/reservation maximum")
            if runtime_cap_s > status["remaining_unreserved_runtime_s"]:
                raise RuntimeError("Aggregate active-runtime budget exhausted")
            if status["episode_slots_spent"]+quota["episodes"] > self.rules.get("native_episode_starts", math.inf):
                raise RuntimeError("Native episode slots exhausted")
            self.verify_old_accounts()
            identity = uuid.uuid4().hex
            job = dict(id=identity, state="reserved", kind="check" if self.rules.get("unit_test_only") else "gpu",
                config=config, quota=quota, runtime_cap_s=float(runtime_cap_s), sources=snapshot, producer_git=None,
                fingerprint=hashlib.sha256(json.dumps(dict(config=config, sources=snapshot), sort_keys=True).encode()).hexdigest(),
                output=str(self.directory / identity), authorization_sha256=base.sha(self.authorization),
                charged_runtime_s=0., boot_id=base.boot(), reserved_at_utc=time.time())
            db.execute("INSERT INTO jobs VALUES(?,?)", (identity, json.dumps(job)))
        try:
            Path(job["output"]).mkdir(exist_ok=False)
            base.write(Path(job["output"]) / "request.json", job)
        except BaseException:
            self.cancel(identity)
            raise
        return job

    def watcher_command(self, identity):
        return [sys.executable, "-B", str(Path(__file__).resolve()), "--watch", identity,
            "--directory", str(self.directory), "--authorization", str(self.authorization)]

    def execute(self, job, command):
        live = self.get(job["id"])
        base.WorkerBudget.verify_request(job, live)
        if not self.rules.get("unit_test_only"):
            if (Path(sys.executable).absolute() != RUNTIME or command != [str(RUNTIME), "-B",
                    str(self.worker_script), "--worker", str(Path(live["output"]) / "request.json")]):
                raise ValueError("Use canonical worktree Python and GPU worker command")
            if any(name.split(".")[0] in ("mujoco", "jax", "warp", "torch") for name in sys.modules):
                raise RuntimeError("GPU launcher must be a fresh backend-free process")
        self.verify_old_accounts()
        if live["sources"] != base.sources():
            raise RuntimeError("Reservation source inventory changed before launch")
        return super().execute(live, command)

    def receipt_files(self, directory):
        files = {}
        if not directory.exists():
            return files
        for path in sorted(directory.rglob("*")):
            name = str(path.relative_to(directory))
            if name == "supervisor.json":
                continue
            try:
                mode = path.lstat().st_mode
                if stat.S_ISDIR(mode):
                    continue
                if not stat.S_ISREG(mode) or path != path.resolve() or path.stat().st_nlink != 1:
                    raise ValueError("Nonregular/aliased GPU artifact")
                files[name] = base.sha(path)
            except (OSError, ValueError) as exc:
                files[name] = dict(error=f"{type(exc).__name__}: {exc}")
        return files

    def close(self, identity, state, *, verified_end=False, details=None):
        # Integrity/sealing failures may change the final state, not this precondition.
        reserved_only = state == "cancelled"
        job = self.get(identity)
        if job["state"] in base.FINAL and not reserved_only:
            return job
        details = dict(details or {})
        try:
            self.verify_old_accounts()
            if job["sources"] != base.sources():
                raise RuntimeError("Reserved source inventory changed during job")
            details["old_accounts_unchanged"] = True
            details["sources_unchanged"] = True
        except Exception as exc:
            state = "failed"
            details.update(reason=f"Integrity proof unavailable: {type(exc).__name__}: {exc}", hard_limit=True)
        try:
            details["files"] = self.receipt_files(Path(job["output"]))
            if any(not isinstance(value, str) for value in details["files"].values()):
                raise RuntimeError("Artifact inventory contains unsealable entries")
        except Exception as exc:
            state = "failed"
            details.update(reason=f"Artifact sealing unavailable: {type(exc).__name__}: {exc}", hard_limit=True)
        if (not verified_end or state == "uncertain" or job["boot_id"] != base.boot()
                or job["state"] != "reserved" and job.get("started_clock") is None):
            details.update(hard_limit=True, reason=details.get("reason") or "Unknown start/cleanup exposure")
        return super().close(identity, state, verified_end=verified_end, details=details, reserved_only=reserved_only)

    def members(self, job, *, exhaustive=False):
        import psutil
        found = {p.pid: p for p in super().members(job, exhaustive=exhaustive)}
        candidates = []
        if job.get("pid"):
            try:
                leader = psutil.Process(job["pid"])
                if abs(base.process_start(leader.pid) - job["process_start"]) < .00001:
                    candidates = [leader, *leader.children(recursive=True)]
            except (psutil.NoSuchProcess, OSError):
                pass
        # Include owned group members even when an exec/helper drops its token.
        for process in psutil.process_iter():
            try:
                if job.get("pid") and os.getpgid(process.pid) == job["pid"]:
                    candidates.append(process)
            except (ProcessLookupError, psutil.NoSuchProcess):
                pass
        for process in candidates:
            try:
                if process.status() != psutil.STATUS_ZOMBIE:
                    found[process.pid] = process
            except psutil.NoSuchProcess:
                pass
        return list(found.values())

    def cleanup(self, job):
        import psutil
        clean = super().cleanup(job)
        # The guardian/query are token-free. Verify and stop their whole group,
        # including a helper left after its leader exits; zombies are not live.
        guardian = job.get("watchdog_pid")
        if guardian:
            try:
                try:
                    if abs(base.process_start(guardian) - job["watchdog_start"]) >= .00001:
                        return False
                except FileNotFoundError:
                    pass
                def group_members():
                    found = []
                    for process in psutil.process_iter():
                        try:
                            if (process.pid != os.getpid() and os.getpgid(process.pid) == guardian
                                    and process.status() != psutil.STATUS_ZOMBIE):
                                found.append(process)
                        except (ProcessLookupError, psutil.NoSuchProcess):
                            pass
                    return found
                for sig, timeout in ((signal.SIGTERM, .4), (signal.SIGKILL, 1.)):
                    processes = group_members()
                    if guardian == os.getpid():
                        for process in processes:
                            try:
                                process.send_signal(sig)
                            except psutil.NoSuchProcess:
                                pass
                    else:
                        try:
                            os.killpg(guardian, sig)
                        except ProcessLookupError:
                            pass
                    psutil.wait_procs(processes, timeout=timeout)
                clean = clean and not group_members()
            except (OSError, psutil.Error):
                clean = False
        return clean and not self.members(job, exhaustive=True)

    def usage(self, job):
        import psutil
        def children(process, recursive=False):
            try:
                candidates = process.children(recursive=recursive)
            except psutil.NoSuchProcess:
                return []
            live = []
            for child in candidates:
                try:
                    if child.status() != psutil.STATUS_ZOMBIE:
                        live.append(child)
                except psutil.NoSuchProcess:
                    pass
            return live
        owner = psutil.Process(job["owner_pid"])
        application = self.members(job, exhaustive=True)
        self.monitor_context=dict(watchdog_pid=os.getpid(),owner_pid=job.get("owner_pid"),
            worker_pid=job.get("pid"),application_pids=[p.pid for p in application],watchdog_helpers=[])
        if len(application) > self.rules["max_application_processes"]:
            raise RuntimeError("Application worker/descendant process cap: "+json.dumps(self.monitor_context,sort_keys=True))
        allowed = (job.get("pid"), job.get("watchdog_pid"), os.getpid())
        if any(p.pid not in allowed for p in children(owner)):
            raise RuntimeError("Launcher helper process cap")
        helpers = []
        helper_details=[]
        watchdog_children = children(psutil.Process(), recursive=True)
        for process in watchdog_children:
            try:
                executable=process.exe()
                parent=process.ppid(); command=process.cmdline()
                helper_details.append(dict(pid=process.pid,exe=executable,
                    ppid=parent if type(parent) is int else None,
                    cmdline=command if isinstance(command,list) else None))
                helpers.append((process, executable, command))
            except psutil.NoSuchProcess:
                pass
        self.monitor_context=dict(watchdog_pid=os.getpid(),owner_pid=job.get("owner_pid"),
            worker_pid=job.get("pid"),application_pids=[p.pid for p in application],
            watchdog_helpers=helper_details)
        candidates = [owner, *children(owner, recursive=True), *application, psutil.Process(),
            *watchdog_children]
        seen, rss = set(), 0
        for process in candidates:
            try:
                if process.pid not in seen and process.status() != psutil.STATUS_ZOMBIE:
                    rss += process.memory_info().rss
                    seen.add(process.pid)
            except psutil.NoSuchProcess:
                pass
        if rss > self.rules["aggregate_cpu_tree_rss_bytes"]:
            raise RuntimeError("Aggregate process-tree RSS hard limit")
        owned = getattr(self, "_monitor_query", None)
        for process, executable, command in helpers:
            if (len(helpers) != 1 or owned is None or process.pid != owned[0].pid
                    or abs(base.process_start(process.pid) - owned[1]) >= .00001
                    or executable and (Path(executable) != owned[3] or Path(executable).name != "nvidia-smi"
                        or command != owned[0].args)):
                raise RuntimeError("Watchdog helper process cap: "+json.dumps(self.monitor_context,sort_keys=True))
            if not executable:
                # Linux can clear exe/cmdline before marking an exiting query Z.
                # Only this exact owned query may resolve that race by completing.
                try:
                    owned[0].wait(timeout=max(0., owned[2] - time.monotonic()))
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("GPU monitor timeout during query exit") from exc
        return rss

    def graphics(self, job):
        executable = shutil.which("nvidia-smi")
        if executable is None:
            raise RuntimeError("GPU monitor unavailable")
        env = dict(os.environ)
        env.pop("MACRO2_ACTIVE_JOB_TOKEN", None)
        peak = 0
        with subprocess.Popen([executable, "--query-gpu=memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as query:
            try:
                deadline = time.monotonic() + 2.
                self._monitor_query = (query, base.process_start(query.pid), deadline, Path(executable).resolve())
                while True:
                    peak = max(peak, self.usage(job))
                    try:
                        output, _ = query.communicate(timeout=.03)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("GPU monitor timeout")
                rows = [[int(v.strip()) * 1024**2 for v in line.split(",")]
                    for line in output.splitlines() if line.strip()]
                if (query.returncode or not rows or any(len(r) != 3 or not 0 <= r[0] <= r[1]
                        or not 0 <= r[2] <= r[1] or r[1] == 0 or r[0] + r[2] > r[1] for r in rows)):
                    raise RuntimeError("GPU monitor invalid")
                used, total = sum(r[0] for r in rows), sum(r[1] for r in rows)
                free = min(min(r[2], r[1] - r[0]) for r in rows)
                if used > self.rules["gpu_vram_bytes"] or free < self.rules["gpu_capacity_reserve_bytes"]:
                    raise RuntimeError("Total-device GPU VRAM/free-capacity hard limit")
                return used, total, free, peak
            finally:
                self._monitor_query = None
                if query.poll() is None:
                    query.kill()
                    query.wait(timeout=1.)

    def watch(self, identity):
        while True:
            job = self.get(identity)
            if job["state"] in base.FINAL:
                return
            reason, rss, used, total, free = None, 0, 0, 0, 0
            try:
                if self.status()["halt_reason"]:
                    raise RuntimeError("Account halted; stop live execution")
                if job["boot_id"] != base.boot() or not base.alive(job["owner_pid"], job["owner_start"]):
                    raise RuntimeError("Supervisor died; fail closed")
                if base.clock() - job["started_clock"] >= job["runtime_cap_s"] - CLEANUP_S:
                    raise RuntimeError("Runtime deadline including cleanup reserve")
                self.verify_old_accounts()
                rss = self.usage(job)
                if not self.rules.get("unit_test_only"):
                    used, total, free, peak = self.graphics(job)
                    rss = max(rss, peak)
            except BaseException as exc:
                reason = f"GPU watchdog: {type(exc).__name__}: {exc}"
            with self.db() as db:
                current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
                current.update(watchdog_pid=os.getpid(), watchdog_start=base.process_start(os.getpid()),
                    watchdog_ready=reason is None, gpu_rss_verified=reason is None,
                    watch_verified_clock=base.clock(), peak_total_rss_bytes=max(rss, current.get("peak_total_rss_bytes", 0)),
                    peak_device_vram_bytes=max(used, current.get("peak_device_vram_bytes", 0)),
                    gpu_total_bytes=total, gpu_free_bytes=free)
                if reason:
                    current.update(watchdog_stop=reason, hard_limit=True)
                    current["watchdog_stop_context"]=getattr(self,"monitor_context",{})
                    db.execute("INSERT OR REPLACE INTO metadata VALUES('halt',?)", (reason,))
                self._put(db, current)
            if reason:
                clean = self.cleanup(current)
                if not base.alive(job["owner_pid"], job["owner_start"]):
                    self.close(identity, "failed", verified_end=clean, details=dict(reason=reason, hard_limit=True))
                return
            time.sleep(.1)


def prove_worker(job, supervisor):
    budget = base.WorkerBudget(job, supervisor)
    live = supervisor.get(job["id"])
    if supervisor.status()["halt_reason"]:
        raise RuntimeError("Account halted before backend imports")
    if (not base.alive(live.get("watchdog_pid", -1), live.get("watchdog_start", -1))
            or not live.get("watchdog_ready") or not live.get("gpu_rss_verified") or live.get("watchdog_stop")
            or base.clock() - live.get("watch_verified_clock", -math.inf) > 3.
            or base.clock() - live["started_clock"] >= job["runtime_cap_s"] - CLEANUP_S):
        raise RuntimeError("Live verified GPU/RSS watchdog proof missing before backend imports")
    if supervisor.validate_config(job["config"]) != job["config"]:
        raise RuntimeError("GPU worker config is not the validated reservation")
    supervisor.verify_old_accounts()
    # The inherited CPU launcher masks CUDA. Unmask only after verified startup,
    # never in the supervisor/watchdog and never for a synthetic account.
    if not supervisor.rules.get("unit_test_only"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    return budget  # No native_guard installation or backend imports.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", help="JSON config with mode/backend and bounded optional knobs")
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--watch", help=argparse.SUPPRESS)
    parser.add_argument("--runtime-cap-s", type=float, default=600)
    parser.add_argument("--directory", type=Path, default=RUNS, help=argparse.SUPPRESS)
    parser.add_argument("--authorization", type=Path, default=AUTH, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    supervisor = Supervisor(args.directory, args.authorization)
    if args.watch:
        supervisor.watch(args.watch)
        return 0
    if args.directory != RUNS or args.authorization != AUTH:
        parser.error("Alternate accounts are for synthetic watchdog tests only")
    if args.status:
        print(json.dumps(supervisor.status(), indent=2))
        return 0
    if Path(sys.executable).absolute() != RUNTIME:
        raise ValueError("Use canonical worktree Python: " + str(RUNTIME))
    job = supervisor.reserve(json.loads(args.run), args.runtime_cap_s)
    result = supervisor.execute(job, [str(RUNTIME), "-B", str(ROOT / "scripts/gpu_experiments.py"),
        "--worker", str(Path(job["output"]) / "request.json")])
    print(json.dumps({key: result[key] for key in ("id", "state", "output", "charged_runtime_s", "details")}, indent=2))
    return 0 if result["state"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
