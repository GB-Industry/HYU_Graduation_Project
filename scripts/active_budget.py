"""Version 2 active-process runtime accounting. The expired account is untouched.

SQLite reservations are atomic. Episode quotas never refund. Known completed
jobs charge their actual start-to-cleanup runtime; idle calendar time is absent.
An independent watchdog and Linux parent-death signal close supervisor crashes.
Uncertain jobs consume their full reservation and prevent silent retries.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
AUTH = ROOT / "configs/macro2_resume_authorization_v2.json"
RUNS = ROOT / "outputs/macro2-active-v2"
COUNTERS = ("episodes", "evaluation", "teacher", "policy_decisions", "native_intervals", "optimizer_updates")
FINAL = {"succeeded", "failed", "cancelled", "uncertain"}


def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def process_start(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[19]) / os.sysconf("SC_CLK_TCK")


def alive(pid, start):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z" and abs(process_start(pid) - start) < .00001
    except (OSError, ValueError):
        return False


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources():
    return {str(p.relative_to(ROOT)): sha(p) for name in ("src", "scripts", "configs", "tests")
        for p in sorted((ROOT / name).rglob("*")) if p.is_file() and p.suffix in (".py", ".json", ".lock", ".in")}


def graphics_vram():
    """Conservative total-device usage, including unrelated graphics processes."""
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=2.)
    values = [int(line.strip()) * 1048576 for line in output.splitlines() if line.strip()]
    if not values:
        raise RuntimeError("Cannot verify graphics VRAM")
    return sum(values)


def write(path, value):
    with Path(path).open("x", encoding="ascii") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


class Supervisor:
    def __init__(self, directory=RUNS, authorization=AUTH):
        self.directory, self.authorization = Path(directory), Path(authorization)
        self.rules = json.loads(self.authorization.read_text())
        if self.rules["authorization_id"] != "macro2-active-runtime-v2" or not self.rules["native_authorized"]:
            raise ValueError("Wrong or missing new authorization")
        if not self.rules.get("unit_test_only") and (self.authorization.resolve() != AUTH.resolve()
                or self.directory.resolve() != RUNS.resolve() or self.rules["worktree"] != str(ROOT)):
            raise ValueError("The real grant has one canonical worktree/account; no campaign/branch reset")
        for key, maximum in (("aggregate_runtime_s", 86400), ("native_episode_starts", 12),
                ("max_workers", 2), ("aggregate_cpu_tree_rss_bytes", 4294967296), ("gpu_vram_bytes", 5368709120), ("per_job_runtime_s", 10800)):
            if type(self.rules[key]) is not int or not 0 < self.rules[key] <= maximum:
                raise ValueError("Authorization exceeds granted hard limit: " + key)
        if self.rules.get("cost_usd") != 0 or self.rules.get("gpu_physics_backend_migration_authorized") is not False:
            raise ValueError("Paid compute/GPU physics migration not authorized")

    @contextmanager
    def db(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.directory / "ledger.sqlite3", timeout=30)
        db.execute("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        digest = sha(self.authorization)
        old = db.execute("SELECT value FROM metadata WHERE key='authorization_sha256'").fetchone()
        if old and old[0] != digest:
            db.close()
            raise ValueError("An active account cannot change its authorization")
        db.execute("INSERT OR IGNORE INTO metadata VALUES('authorization_sha256',?)", (digest,))
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _jobs(self, db):
        return [json.loads(row[0]) for row in db.execute("SELECT payload FROM jobs ORDER BY rowid")]

    def _put(self, db, job):
        db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps(job, allow_nan=False), job["id"]))

    def get(self, identity):
        with self.db() as db:
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()
            if row is None:
                raise ValueError("Unknown job")
            return json.loads(row[0])

    def status(self):
        with self.db() as db:
            return self._status(db)

    def _status(self, db):
        jobs = self._jobs(db)
        used, reserved = 0., 0.
        for job in jobs:
            if job["state"] in FINAL:
                used += job["charged_runtime_s"]
            else:
                reserved += job["runtime_cap_s"]
        halt = db.execute("SELECT value FROM metadata WHERE key='halt'").fetchone()
        live = sum(max(0., clock() - job["started_clock"]) for job in jobs
            if job["state"] not in FINAL and job.get("started_clock") is not None and job["boot_id"] == boot())
        return dict(authorization_id=self.rules["authorization_id"], jobs=jobs, running_runtime_s=live,
            completed_runtime_s=used, open_reserved_runtime_s=reserved,
            remaining_unreserved_runtime_s=max(0., self.rules["aggregate_runtime_s"] - used - reserved),
            episode_slots_spent=sum(j["quota"]["episodes"] for j in jobs),
            halt_reason=None if halt is None else halt[0],
            accounting="Sum verified process-start to cleanup durations; no idle calendar charge")

    def reserve(self, kind, config, quota, runtime_cap_s, *, frozen_sources=None, producer=None):
        if type(runtime_cap_s) not in (int, float) or not math.isfinite(runtime_cap_s) or not 3 <= runtime_cap_s <= self.rules["per_job_runtime_s"]:
            raise ValueError("Invalid per-job runtime cap")
        if set(quota) != set(COUNTERS) or any(type(v) is not int or v < 0 for v in quota.values()):
            raise ValueError("Require explicit integer count quotas")
        if quota["teacher"] > quota["episodes"] or quota["evaluation"] > quota["episodes"]:
            raise ValueError("Episode tags cannot exceed episode reservation")
        if kind not in ("check", "baseline", "native", "teacher", "training", "evaluation", "render"):
            raise ValueError("GPU physics backend dispatch is not authorized")
        if self.rules.get("unit_test_only") and kind != "check":
            raise ValueError("Synthetic accounts cannot dispatch expensive experiments")
        snapshot = sources() if frozen_sources is None else frozen_sources
        fingerprint = hashlib.sha256(json.dumps(dict(kind=kind, config=config, sources=snapshot), sort_keys=True).encode()).hexdigest()
        with self.db() as db:
            status = self._status(db)
            if status["halt_reason"] or any(j["state"] == "uncertain" for j in status["jobs"]):
                raise RuntimeError("Account halted or uncertain exposure unreconciled")
            active = [j for j in status["jobs"] if j["state"] not in FINAL]
            if len(active) >= self.rules["max_workers"]:
                raise RuntimeError("Worker reservation limit")
            if any(j["fingerprint"] == fingerprint for j in status["jobs"]):
                raise RuntimeError("Equivalent attempt already reserved/spent")
            if (kind != "check" and status["episode_slots_spent"] >= self.rules["native_episode_starts"]
                    or status["episode_slots_spent"] + quota["episodes"] > self.rules["native_episode_starts"]):
                raise RuntimeError("Native episode slots exhausted")
            if runtime_cap_s > status["remaining_unreserved_runtime_s"]:
                raise RuntimeError("Active-runtime budget exhausted")
            if kind == "render" and graphics_vram() >= self.rules["gpu_vram_bytes"]:
                raise RuntimeError("Graphics device VRAM not available within the grant")
            identity = uuid.uuid4().hex
            job = dict(id=identity, state="reserved", kind=kind, config=config, quota=quota,
                runtime_cap_s=float(runtime_cap_s), fingerprint=fingerprint, sources=snapshot, producer_git=producer,
                output=str(self.directory / identity), authorization_sha256=sha(self.authorization),
                charged_runtime_s=0., boot_id=boot(), reserved_at_utc=time.time())
            db.execute("INSERT INTO jobs VALUES(?,?)", (identity, json.dumps(job)))
        directory = Path(job["output"])
        try:
            directory.mkdir(exist_ok=False)
            write(directory / "request.json", job)
        except BaseException:
            self.close(identity, "cancelled", verified_end=True)
            raise
        return job

    def cancel(self, identity):
        return self.close(identity, "cancelled", verified_end=True)

    def close(self, identity, state, *, verified_end=False, details=None, reserved_only=False):
        with self.db() as db:
            job = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
            if (reserved_only or state == "cancelled") and job["state"] != "reserved":
                raise RuntimeError("Only a verified unstarted reservation can cancel")
            if job["state"] in FINAL:
                return job
            if state not in FINAL:
                raise ValueError("Invalid final state")
            if verified_end and job["state"] == "reserved":
                charged = 0.
            elif not verified_end or job["boot_id"] != boot():
                start = job.get("started_clock", job.get("launch_intent_clock"))
                upper = max(0., clock() - start) if start is not None and job["boot_id"] == boot() else self.rules["aggregate_runtime_s"]
                state, charged = "uncertain", max(job["runtime_cap_s"], upper)
            elif job.get("started_clock") is not None:
                charged = max(0., clock() - job["started_clock"])
            else:
                state, charged = "uncertain", job["runtime_cap_s"]
            job.update(state=state, charged_runtime_s=charged, ended_at_utc=time.time(), details=details or {})
            self._put(db, job)
            if charged > job["runtime_cap_s"] or (details or {}).get("hard_limit"):
                db.execute("INSERT OR REPLACE INTO metadata VALUES('halt',?)", ((details or {}).get("reason", "runtime reservation overrun"),))
            return job

    def members(self, job, *, exhaustive=False):
        import psutil
        found = []
        children = set()
        if job.get("pid"):
            try:
                children = {p.pid for p in psutil.Process(job["pid"]).children(recursive=True)}
            except psutil.Error:
                pass
        for process in psutil.process_iter(["pid", "status"]):
            try:
                if not exhaustive and process.pid not in children and os.getpgid(process.pid) != job.get("pid"):
                    continue
                if process.info["status"] != psutil.STATUS_ZOMBIE and process.environ().get("MACRO2_ACTIVE_JOB_TOKEN") == job["id"]:
                    found.append(process)
            except (psutil.Error, OSError):
                pass
        return found

    def cleanup(self, job):
        import psutil
        members = self.members(job, exhaustive=True)
        for process in members:
            try:
                process.terminate()
            except psutil.Error:
                pass
        _, remaining = psutil.wait_procs(members, timeout=.4)
        for process in remaining:
            try:
                process.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(remaining, timeout=1.)
        return not self.members(job, exhaustive=True)

    def recover(self):
        for job in self.status()["jobs"]:
            if job["state"] in FINAL:
                continue
            owner = job.get("owner_pid")
            if owner and job["boot_id"] == boot() and alive(owner, job["owner_start"]):
                raise RuntimeError("Live supervisor owns this job")
            gone = self.cleanup(job)
            known_start = job.get("started_clock") is not None and job["boot_id"] == boot()
            self.close(job["id"], "failed", verified_end=gone and known_start,
                details=dict(reason="Crash recovery; conservative start-to-observed-cleanup charge",
                    process_group_stopped=gone, recovered=True))
        return self.status()

    def watcher_command(self, identity):
        return [sys.executable, "-B", str(Path(__file__).resolve()), "--watch", identity,
            "--directory", str(self.directory), "--authorization", str(self.authorization)]

    def receipt_files(self, directory):
        return {name: sha(directory / name) for name in ("result.json", "failure.json", "policy.pt")
            if (directory / name).exists()}

    def execute(self, job, command):
        import psutil
        identity, directory = job["id"], Path(job["output"])
        with self.db() as db:
            current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
            if db.execute("SELECT value FROM metadata WHERE key='halt'").fetchone():
                raise RuntimeError("Account halted; reserved jobs cannot launch")
            if current["state"] != "reserved":
                raise RuntimeError("Job cannot be launched twice")
            current.update(state="launching", owner_pid=os.getpid(), owner_start=process_start(os.getpid()),
                launch_intent_clock=clock())
            self._put(db, current)
        worker = guardian = None
        error = None
        log = (directory / "worker.log").open("x")
        try:
            env = dict(os.environ, MACRO2_ACTIVE_JOB_TOKEN=identity, CUDA_VISIBLE_DEVICES="",
                OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
            worker = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            with self.db() as db:
                current.update(state="running", pid=worker.pid, started_clock=process_start(worker.pid),
                    process_start=process_start(worker.pid), started_at_utc=psutil.Process(worker.pid).create_time())
                self._put(db, current)
            guard_env = dict(os.environ)
            guard_env.pop("MACRO2_ACTIVE_JOB_TOKEN", None)
            guardian = subprocess.Popen(self.watcher_command(identity), env=guard_env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            with self.db() as db:
                current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
                current.update(watchdog_pid=guardian.pid, watchdog_start=process_start(guardian.pid))
                self._put(db, current)
            while worker.poll() is None:
                if guardian.poll() is not None:
                    error = "Watchdog exited before worker"
                    break
                time.sleep(.05)
        except BaseException as exc:
            error = f"Supervisor failure: {type(exc).__name__}: {exc}"
        finally:
            record = self.get(identity)
            if worker is not None and worker.poll() is not None and self.members(record, exhaustive=True):
                error = error or "Worker leader exited with owned descendants still alive"
            clean = self.cleanup(record)
            if worker is not None:
                try:
                    worker.wait(timeout=2.)
                except subprocess.TimeoutExpired:
                    clean = False
            # Guardian is supervisor-owned, not a native/learner worker.
            if guardian is not None:
                try:
                    os.killpg(guardian.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    guardian.wait(timeout=2.)
                except subprocess.TimeoutExpired:
                    os.killpg(guardian.pid, signal.SIGKILL)
                    guardian.wait()
            log.close()
            record = self.get(identity)
            reason = record.get("watchdog_stop") or error
            code = None if worker is None else worker.returncode
            try:
                files = self.receipt_files(directory)
                sealing_failed = False
            except Exception as exc:
                files, sealing_failed = {}, True
                reason = reason or f"Artifact sealing unavailable; fail closed: {type(exc).__name__}: {exc}"
            result = self.close(identity, "succeeded" if code == 0 and not reason else "failed", verified_end=clean,
                details=dict(returncode=code, reason=reason, peak_total_rss_bytes=record.get("peak_total_rss_bytes", 0),
                    peak_device_vram_bytes=record.get("peak_device_vram_bytes", 0),
                    hard_limit=bool(record.get("hard_limit", False) or sealing_failed), files=files))
            write(directory / "supervisor.json", result)
        return result

    def watch(self, identity):
        import psutil
        with self.db() as db:
            job = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
            job.update(watchdog_ready=True, watchdog_pid=os.getpid(), watchdog_start=process_start(os.getpid()))
            self._put(db, job)
        while True:
            job = self.get(identity)
            if job["state"] in FINAL:
                return
            reason, hard = None, False
            if job["boot_id"] != boot() or not alive(job["owner_pid"], job["owner_start"]):
                reason = "Supervisor died; watchdog closed owned group"
            elif clock() - job["started_clock"] >= job["runtime_cap_s"] - 2.:
                reason = "Job runtime deadline including cleanup reserve"
                hard = job["runtime_cap_s"] >= self.rules["per_job_runtime_s"]
            seen, rss = set(), 0
            for other in self.status()["jobs"]:
                if other["state"] in FINAL:
                    continue
                candidates = self.members(other)
                for key in ("owner_pid", "watchdog_pid"):
                    if other.get(key):
                        try:
                            supervisor_process = psutil.Process(other[key])
                            candidates.extend([supervisor_process, *supervisor_process.children(recursive=True)])
                        except psutil.Error:
                            pass
                for process in candidates:
                    try:
                        if process.pid not in seen:
                            rss += process.memory_info().rss
                            seen.add(process.pid)
                    except psutil.Error:
                        pass
            if rss > self.rules["aggregate_cpu_tree_rss_bytes"]:
                reason, hard = "Aggregate process-tree RSS hard limit", True
            vram = 0
            if job["kind"] == "render":
                try:
                    vram = graphics_vram()
                    if vram > self.rules["gpu_vram_bytes"]:
                        reason, hard = "Total-device graphics VRAM hard limit", True
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                    reason = "Graphics VRAM monitor unavailable; fail closed"
            with self.db() as db:
                current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
                current["peak_total_rss_bytes"] = max(rss, current.get("peak_total_rss_bytes", 0))
                current["peak_device_vram_bytes"] = max(vram, current.get("peak_device_vram_bytes", 0))
                if reason:
                    current.update(watchdog_stop=reason, hard_limit=hard)
                self._put(db, current)
            if reason:
                clean = self.cleanup(job)
                if not alive(job["owner_pid"], job["owner_start"]):
                    self.close(identity, "failed", verified_end=clean, details=dict(reason=reason, hard_limit=hard))
                return
            time.sleep(.1)


class WorkerBudget:
    @staticmethod
    def verify_request(job, live):
        for field in ("id", "kind", "config", "quota", "runtime_cap_s", "fingerprint", "sources", "producer_git",
                "output", "authorization_sha256", "boot_id"):
            if job.get(field) != live.get(field):
                raise RuntimeError("Worker request differs from atomic reservation: " + field)

    def __init__(self, job, supervisor):
        import ctypes
        # A dying launcher cannot leave a native worker alive while its watchdog
        # is recovering. Verify the parent after installing the Linux death signal.
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        self.supervisor, self.job = supervisor, job
        owner = supervisor.get(job["id"])
        self.verify_request(job, owner)
        if os.getppid() != owner.get("owner_pid"):
            raise RuntimeError("Launcher died during worker startup")
        deadline = time.monotonic() + 10.
        while True:
            live = supervisor.get(job["id"])
            if supervisor.status()["halt_reason"]:
                raise RuntimeError("Account halted before worker proof")
            if live["state"] == "running" and live.get("watchdog_ready"):
                break
            if time.monotonic() > deadline:
                raise RuntimeError("Supervisor/watchdog launch proof missing")
            time.sleep(.02)
        if live["pid"] != os.getpid() or os.getppid() != live["owner_pid"] or not alive(live["owner_pid"], live["owner_start"]):
            raise RuntimeError("Worker process identity/parent mismatch")
        if job["authorization_sha256"] != sha(supervisor.authorization) or job["sources"] != sources():
            raise RuntimeError("Worker authorization/source identity changed")
        self.actual = {name: 0 for name in COUNTERS}
        self.native_guard_installed = False
        self._started_clock = live["started_clock"]

    def charge(self, counter, amount=1):
        if counter not in self.actual or type(amount) is not int or amount < 0:
            raise ValueError("Invalid resource charge")
        if self.actual[counter] + amount > self.job["quota"][counter]:
            raise RuntimeError("Job counter quota exhausted: " + counter)
        if clock() - self._started_clock >= self.job["runtime_cap_s"] - 2.:
            raise RuntimeError("Active job deadline")
        self.actual[counter] += amount

    @contextmanager
    def native_guard(self):
        if self.supervisor.rules.get("unit_test_only"):
            raise RuntimeError("Synthetic test accounts cannot integrate native physics")
        import mujoco
        from unittest.mock import patch
        original = mujoco.mj_step
        def step(model, data, *args, **kwargs):
            if args or kwargs:
                raise ValueError("Only one native interval per owned call")
            if self.actual["episodes"] <= 0:
                raise RuntimeError("Native stepping requires a charged episode start")
            self.charge("native_intervals")
            return original(model, data)
        with patch.object(mujoco, "mj_step", step):
            self.native_guard_installed = True
            try:
                yield self
            finally:
                self.native_guard_installed = False


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args()
    Supervisor(args.directory, args.authorization).watch(args.watch)
