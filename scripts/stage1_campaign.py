#!/usr/bin/env python3
"""Independent Stage1 supervision; backend imports occur only in proven dispatch.

stage1_worker.run(config, budget, output, supervisor) returns a dict containing a
boolean complete. Dispatch adds schema/actual_resources and owns result.json.
No BC is authorized. PPO reserves four optimizer attempts per rollout update;
pose_opt reserves one per update. GPU evaluation reserves three frozen comparators.
Full source/input/old-account hashes are checked before execution and at closeout;
trusted-local sources and sealed inputs must stay frozen during a job. The live
watcher checks authorization metadata, while the launcher independently times out.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import stat
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import gpu_budget as gpu

base = gpu.base
AUTH = ROOT / "configs/stage1_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-stance-stage1-v1"
SCRIPT = Path(__file__).resolve()
RUNTIME = gpu.RUNTIME
NATIVE = ROOT.with_name("boulder_prototype-stage6") / ".venv/bin/python"
AUTH_ID = "macro2-stance-stage1-v1"
MODES = ("pose_opt", "gpu_validate", "gpu_train", "gpu_eval", "native_qual", "video_export")
ZERO = dict.fromkeys(base.COUNTERS, 0)
SQLITE_TIMEOUT_S = .75
WATCH_WRITE_S = .5


class HardViolation(RuntimeError):
    pass


class BoundedConnection(sqlite3.Connection):
    """One busy-retry deadline shared by every statement and commit in db()."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.deadline = time.monotonic() + SQLITE_TIMEOUT_S

    def execute(self, statement, parameters=()):
        while True:
            try:
                return super().execute(statement, parameters)
            except sqlite3.OperationalError as exc:
                code = getattr(exc, "sqlite_errorcode", 0) & 255
                remaining = self.deadline - time.monotonic()
                if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or remaining <= 0:
                    raise
                time.sleep(min(.02, remaining))

    def commit(self):
        if self.in_transaction:
            self.execute("COMMIT")


def checked(path, *, directory=False, missing=False):
    path = Path(path)
    if path != path.resolve():
        raise HardViolation("Aliased state path: " + str(path))
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing:
            return None
        raise
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
        raise HardViolation("Aliased/nonregular state: " + str(path))
    return info


def read_json(path):
    checked(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "r", encoding="ascii") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise HardViolation("Aliased/nonregular JSON state")
        return json.load(stream)


def write_json(path, value, *, readonly=False):
    checked(Path(path).parent, directory=True)
    checked(path, missing=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        if readonly:
            os.fchmod(stream.fileno(), 0o400)
        os.fsync(stream.fileno())
    fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def source_inventory():
    return base.sources() | {name: base.sha(ROOT / name) for name in (
        "pyproject.toml", "requirements.txt", "requirements-gpu.in", "requirements-gpu.lock",
        "requirements-ppo.in", "requirements-ppo.lock")}


def stop_reason(directory):
    for name, schema in (("STOP.json", "stage1_stop_v1"), ("CLOSED.json", "stage1_closed_v1")):
        path = Path(directory) / name
        if not os.path.lexists(path):
            continue
        try:
            value = read_json(path)
            if value["schema"] != schema or not isinstance(value["reason"], str) or not value["reason"]:
                raise ValueError("Invalid stop/closure schema")
            return value["reason"]
        except Exception as exc:
            return "Invalid persistent STOP/closure state: " + str(exc)
    return None


def persist_stop(directory, reason, identity=None):
    checked(directory, directory=True)
    first = stop_reason(directory)
    if first is None:
        try:
            write_json(Path(directory) / "STOP.json", dict(schema="stage1_stop_v1", reason=str(reason),
                job=identity, at_utc=time.time()), readonly=True)
        except FileExistsError:
            pass
    return stop_reason(directory)


class Supervisor(gpu.Supervisor):
    authorization_id = AUTH_ID
    canonical_authorization = AUTH
    canonical_directory = RUNS
    worker_script = SCRIPT
    worker_module = "scripts.stage1_worker"
    default_runtime_cap_s = 180
    connection_factory = BoundedConnection
    worker_startup_deadline_s = 3.
    limit_ceilings = dict(aggregate_runtime_s=5400, per_job_runtime_s=1800, native_per_job_runtime_s=180,
        native_episode_starts=3, max_native_intervals=6000, max_workers=1, max_application_processes=2,
        aggregate_cpu_tree_rss_bytes=4 * 1024**3, gpu_vram_bytes=5 * 1024**3,
        max_nworld=32, max_updates=256, max_horizon=128, max_decisions=500)

    def __init__(self, directory=None, authorization=None):
        directory = self.canonical_directory if directory is None else directory
        authorization = self.canonical_authorization if authorization is None else authorization
        self.directory, self.authorization = Path(directory).absolute(), Path(authorization).absolute()
        self.rules = r = read_json(self.authorization)
        self._authorization_sha256 = base.sha(self.authorization)
        info = checked(self.authorization)
        self._authorization_identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        self._directory_identity = None
        self._known = {}
        if (r.get("authorization_id") != self.authorization_id or r.get("approval", {}).get("approved") is not True
                or r["approval"].get("by") != "user" or type(r.get("unit_test_only", False)) is not bool
                or any(r.get(k) is not True for k in ("native_authorized", "gpu_physics_authorized", "training_authorized"))
                or any(r.get(k) is not False for k in ("bc_authorized", "cloud_authorized", "push_authorized", "merge_authorized"))
                or type(r.get("cost_usd")) is not int or r["cost_usd"] != 0):
            raise ValueError("Require reviewed, approved independent Stage1 authorization")
        for key, ceiling in self.limit_ceilings.items():
            if type(r.get(key)) is not int or not 0 < r[key] <= ceiling:
                raise ValueError("Invalid Stage1 cap: " + key)
        if (type(r.get("cleanup_reserve_s")) is not int or r["cleanup_reserve_s"] != 5
                or type(r.get("gpu_capacity_reserve_bytes")) is not int or r["gpu_capacity_reserve_bytes"] < 1024**3):
            raise ValueError("Require cleanup/free-capacity reserves")
        if self.directory != self.directory.resolve():
            raise ValueError("Require canonical Stage1 directory")
        if r.get("unit_test_only"):
            if not all(p.is_relative_to("/tmp/opencode") for p in (self.directory, self.authorization)):
                raise ValueError("Synthetic account must stay under /tmp/opencode")
        elif (self.directory != self.canonical_directory or self.authorization != self.canonical_authorization
                or r.get("worktree") != str(ROOT) or r.get("runs") != str(self.canonical_directory.relative_to(ROOT))):
            raise ValueError("One canonical Stage1 worktree/account")
        inventory = r.get("old_account_sha256")
        if not isinstance(inventory, dict) or not inventory or any(
                not Path(p).is_absolute() or not isinstance(h, str) or re.fullmatch("[0-9a-f]{64}", h) is None
                for p, h in inventory.items()):
            raise ValueError("Require flattened historical SHA256 inventory")
        if self.directory.exists():
            self._account()

    def _account(self, *, create=False):
        info = checked(self.directory, directory=True, missing=True)
        if info is None:
            if not create or self._directory_identity is not None:
                raise HardViolation("Stage1 account disappeared or is not initialized")
            checked(self.directory.parent, directory=True)
            try:
                self.directory.mkdir(mode=0o700)
            except FileExistsError:
                pass
            info = checked(self.directory, directory=True)
        identity = (info.st_dev, info.st_ino)
        if self._directory_identity not in (None, identity):
            raise HardViolation("Stage1 directory identity changed")
        self._directory_identity = identity
        for name in ("ledger.sqlite3", "ledger.sqlite3-journal", "ledger.sqlite3-wal", "ledger.sqlite3-shm"):
            checked(self.directory / name, missing=True)
        ledger = self.directory / "ledger.sqlite3"
        if not ledger.exists() and any(self.directory.iterdir()):
            raise HardViolation("Nonempty account has missing ledger; never reset exposure")

    @contextmanager
    def db(self, *, create=False, write=True):
        db = None
        try:
            self._account(create=create)
            path = self.directory / "ledger.sqlite3"
            fresh = not path.exists()
            if fresh and not create:
                raise HardViolation("Missing Stage1 ledger")
            db = sqlite3.connect(str(path) if fresh else path.as_uri() + "?mode=rw",
                uri=not fresh, timeout=0., factory=self.connection_factory)
            if not write:
                db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if fresh:
                db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
                db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                db.execute("INSERT INTO metadata VALUES('authorization_sha256',?)", (self._authorization_sha256,))
                db.execute("INSERT INTO metadata VALUES('authorization_id',?)", (self.authorization_id,))
                # Refused first admissions must not roll back the account identity.
                db.commit()
                db.execute("BEGIN IMMEDIATE")
            metadata = dict(db.execute("SELECT key,value FROM metadata"))
            if (metadata.get("authorization_sha256") != self._authorization_sha256
                    or metadata.get("authorization_id") != self.authorization_id):
                raise HardViolation("Existing ledger authority differs; never adopt/reset")
            yield db
            db.commit()
        except BaseException as exc:
            if db is not None:
                db.rollback()
            if self.directory.exists() and isinstance(exc, (HardViolation, sqlite3.Error, OSError, json.JSONDecodeError)):
                try:
                    persist_stop(self.directory, "Stage1 accounting/integrity failure: " + str(exc))
                except Exception:
                    pass
            raise
        finally:
            if db is not None:
                db.close()

    def _status(self, db):
        result = base.Supervisor._status(self, db)
        result["halt_reason"] = stop_reason(self.directory) or result["halt_reason"]
        return result

    def status(self):
        # Keep decoding/config validation outside DELETE-journal read locks.
        try:
            with self.db(write=False) as db:
                rows = db.execute("SELECT payload FROM jobs ORDER BY rowid").fetchall()
                halt = db.execute("SELECT value FROM metadata WHERE key='halt'").fetchone()
            def execute(statement):
                return SimpleNamespace(fetchone=lambda: halt) if "metadata" in statement else rows
            return self._status(SimpleNamespace(execute=execute))
        except (HardViolation, sqlite3.Error, OSError, ValueError, TypeError, KeyError) as exc:
            if self.directory.exists():
                try:
                    persist_stop(self.directory, "Stage1 accounting/integrity failure: " + str(exc))
                except Exception:
                    pass
            raise

    def _validate_job(self, job):
        try:
            c = self.validate_config(job["config"])
        except (KeyError, ValueError, TypeError) as exc:
            raise HardViolation("Invalid persisted Stage1 config") from exc
        if (not isinstance(job["id"], str) or re.fullmatch("[0-9a-f]{32}", job["id"]) is None
                or job["output"] != str(self.directory / job["id"]) or job["kind"] != "stage1"
                or job["state"] not in base.FINAL | {"reserved", "launching", "running"}
                or job["authorization_sha256"] != self._authorization_sha256 or c != job["config"]
                or job["quota"] != self.quota(c) or any(type(v) is not int for v in job["quota"].values())
                or not isinstance(job["sources"], dict) or not job["sources"]):
            raise HardViolation("Invalid persisted Stage1 job identity/config/quota")
        for key in ("runtime_cap_s", "charged_runtime_s", "started_clock", "launch_intent_clock"):
            if key in job and (type(job[key]) not in (int, float) or not math.isfinite(job[key]) or job[key] < 0):
                raise HardViolation("Invalid persisted Stage1 runtime")
        maximum = min(self.rules["per_job_runtime_s"], self.rules["native_per_job_runtime_s"]
            if c["mode"] == "native_qual" else self.rules["per_job_runtime_s"])
        if not 6 <= job["runtime_cap_s"] <= maximum:
            raise HardViolation("Invalid persisted Stage1 reservation")
        return job

    def _jobs(self, db):
        try:
            return [self._validate_job(j) for j in base.Supervisor._jobs(self, db)]
        except (KeyError, TypeError, ValueError) as exc:
            raise HardViolation("Malformed persisted Stage1 jobs") from exc

    def get(self, identity):
        with self.db(write=False) as db:
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()
        if row is None:
            raise ValueError("Unknown Stage1 job")
        try:
            try:
                return self._validate_job(json.loads(row[0]))
            except (KeyError, TypeError, ValueError) as exc:
                raise HardViolation("Malformed persisted Stage1 job") from exc
        except (HardViolation, sqlite3.Error, OSError) as exc:
            try:
                persist_stop(self.directory, "Stage1 accounting/integrity failure: " + str(exc))
            except Exception:
                pass
            raise

    def verify_old_accounts(self):
        for name, digest in self.rules["old_account_sha256"].items():
            checked(name)
            if base.sha(name) != digest:
                raise HardViolation("Preserved old account bytes changed: " + name)
            if name.endswith(".sqlite3") and any(os.path.lexists(name + suffix) for suffix in ("-wal", "-journal", "-shm")):
                raise HardViolation("Unsealed old SQLite sidecar: " + name)

    def record_hard_stop(self, identity, error):
        first = persist_stop(self.directory, str(error), identity)
        try:
            with self.db() as db:
                db.execute("INSERT OR IGNORE INTO metadata VALUES('halt',?)", (first,))
                row = db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()
                if row:
                    job = json.loads(row[0])
                    job.update(hard_limit=True, watchdog_stop=first)
                    self._put(db, job)
        except Exception:
            pass  # STOP survives even a locked/corrupt ledger.
        return first

    def record_resource_failure(self, identity, error):
        return self.record_hard_stop(identity, "Resource failure: " + str(error))

    def integrity(self, job=None):
        """Bulk proof at admission/prelaunch, worker proof, and strict closeout."""
        checked(self.authorization)
        if base.sha(self.authorization) != self._authorization_sha256:
            raise HardViolation("Stage1 authorization changed")
        self.verify_old_accounts()
        if job is not None:
            if job["sources"] != source_inventory():
                raise HardViolation("Reserved source inventory changed")
            self.receipt_files(Path(job["output"]), hashes=False)
            for key in ("bank_job", "checkpoint_job", "trace_job"):
                if job["config"][key] is None:
                    continue
                parent = self.get(job["config"][key])
                if parent["state"] != "succeeded":
                    raise HardViolation("Input producer is not a sealed success: " + key)
                files = parent["details"]["files"]
                directory = Path(parent["output"])
                if directory != self.directory / parent["id"]:
                    raise HardViolation("Aliased producer output")
                for name, digest in files.items():
                    path = directory / name
                    if not path.is_relative_to(directory) or any(part == ".." for part in Path(name).parts):
                        raise HardViolation("Aliased producer artifact")
                    checked(path)
                    if base.sha(path) != digest:
                        raise HardViolation("Sealed producer artifact changed: " + str(path))
                if key == "checkpoint_job" and any(job["config"]["checkpoint"] + "/" + name not in files
                        for name in ("manifest.json", "state.npz")):
                    raise HardViolation("Checkpoint is not in the sealed producer inventory")

    def live_integrity(self):
        # Never put bulk source, producer, cache, or historical hashing in watch().
        info = checked(self.authorization)
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if identity != self._authorization_identity:
            raise HardViolation("Stage1 live authorization identity changed")

    def validate_config(self, config):
        keys = {"mode", "seed", "nworld", "updates", "horizon", "decisions", "bank_job", "checkpoint_job",
            "checkpoint", "candidate", "trace_job", "perturb"}
        if not isinstance(config, dict) or set(config) - keys:
            raise ValueError("Unknown Stage1 config keys")
        mode = config.get("mode", "pose_opt")
        if mode not in MODES:
            raise ValueError("Unknown Stage1 mode")
        c = dict(mode=mode, seed=0, nworld=1, updates=32 if mode in ("pose_opt", "gpu_train") else 0,
            horizon=32, decisions=0 if mode in ("pose_opt", "video_export") else 256,
            bank_job=None, checkpoint_job=None, checkpoint=None, candidate=0, trace_job=None, perturb=False) | config
        for key, lo, hi in (("seed", 0, 100000), ("nworld", 1, self.rules["max_nworld"]),
                ("updates", 0, self.rules["max_updates"]), ("horizon", 1, self.rules["max_horizon"]),
                ("decisions", 0, self.rules["max_decisions"]), ("candidate", 0, 255)):
            if type(c[key]) is not int or not lo <= c[key] <= hi:
                raise ValueError("Invalid Stage1 knob: " + key)
        if type(c["perturb"]) is not bool:
            raise ValueError("perturb must be boolean")
        for key in ("bank_job", "checkpoint_job", "trace_job"):
            if c[key] is not None and (not isinstance(c[key], str) or re.fullmatch("[0-9a-f]{32}", c[key]) is None):
                raise ValueError("Require same-account producer id: " + key)
        name = c["checkpoint"]
        if name is not None and (not isinstance(name, str) or name in ("", ".", "..") or Path(name).name != name):
            raise ValueError("Require a single checkpoint directory name")
        if (name is None) != (c["checkpoint_job"] is None):
            raise ValueError("Checkpoint producer/name must be paired")
        if mode == "gpu_eval" and name is None:
            raise ValueError("Frozen GPU evaluation requires checkpoint producer/name")
        if mode not in ("pose_opt", "gpu_train") and c["updates"] != 0:
            raise ValueError("This mode permits zero optimizer updates only")
        if mode in ("pose_opt", "video_export") and c["decisions"] != 0:
            raise ValueError("Pose/export permit zero policy decisions only")
        if mode in ("native_qual", "video_export") and c["nworld"] != 1:
            raise ValueError("One Native episode/export worker")
        return c

    def quota(self, c):
        mode = c["mode"]
        passes = 3 if mode == "gpu_eval" else 2
        return ZERO | dict(episodes=int(mode == "native_qual"),
            native_intervals=self.rules["max_native_intervals"] if mode == "native_qual" else 0,
            optimizer_updates=c["updates"] * (4 if mode == "gpu_train" else 1),
            policy_decisions=0 if mode in ("pose_opt", "video_export") else c["decisions"] if mode == "native_qual"
                else c["nworld"] * (c["updates"] * c["horizon"] + passes * c["decisions"]))

    def native_episode_limit(self):
        return self.rules["native_episode_starts"]

    def worker_environment(self, job, env):
        return env

    def prepare_worker(self, job):
        pass

    def supervision_check(self, job):
        pass

    def supervision_sample(self, job):
        return True

    def phase(self, job, name):
        pass

    def reserve(self, config, runtime_cap_s=180):
        c = self.validate_config(config)
        maximum = min(self.rules["per_job_runtime_s"], self.rules["native_per_job_runtime_s"]
            if c["mode"] == "native_qual" else self.rules["per_job_runtime_s"])
        if type(runtime_cap_s) not in (int, float) or not math.isfinite(runtime_cap_s) or not 6 <= runtime_cap_s <= maximum:
            raise ValueError("Invalid cleanup-inclusive Stage1 runtime cap")
        if stop_reason(self.directory):
            raise RuntimeError("Stage1 halted")
        self._account(create=True)
        try:
            self.integrity()
            snapshot = source_inventory()
        except Exception as exc:
            self.record_hard_stop(None, "Stage1 admission integrity failure: " + str(exc))
            raise
        with self.db(create=True) as db:
            status = self._status(db)
            if status["halt_reason"] or any(j["state"] == "uncertain" for j in status["jobs"]):
                raise RuntimeError("Stage1 halted/unknown exposure")
            if any(j["state"] not in base.FINAL for j in status["jobs"]):
                raise RuntimeError("One open Stage1 worker/reservation")
            if runtime_cap_s > status["remaining_unreserved_runtime_s"]:
                raise RuntimeError("Aggregate Stage1 runtime exhausted")
            quota = self.quota(c)
            episode_limit = self.native_episode_limit()
            if episode_limit is not None and status["episode_slots_spent"] + quota["episodes"] > episode_limit:
                raise RuntimeError(f"{episode_limit} nonrefundable Native slots exhausted")
            identity = uuid.uuid4().hex
            job = dict(id=identity, state="reserved", kind="stage1", config=c, quota=quota,
                runtime_cap_s=float(runtime_cap_s), sources=snapshot, producer_git=None,
                fingerprint=hashlib.sha256(json.dumps(dict(config=c, sources=snapshot), sort_keys=True).encode()).hexdigest(),
                output=str(self.directory / identity), authorization_sha256=self._authorization_sha256,
                charged_runtime_s=0., boot_id=base.boot(), reserved_at_utc=time.time())
            db.execute("INSERT INTO jobs VALUES(?,?)", (identity, json.dumps(job)))
        try:
            Path(job["output"]).mkdir(mode=0o700)
            write_json(Path(job["output"]) / "request.json", job)
        except BaseException as exc:
            self.record_hard_stop(identity, "Reservation artifact integrity failure: " + str(exc))
            self.cancel(identity)
            raise
        return job

    def command(self, job):
        python = NATIVE if job["config"]["mode"] in ("native_qual", "video_export") else RUNTIME
        return [str(python), "-B", str(self.worker_script), "--worker", str(Path(job["output"]) / "request.json")]

    def watcher_command(self, identity):
        job = self._known[identity]
        owned = {k: job[k] for k in ("id", "pid", "process_start", "started_clock", "owner_pid", "owner_start",
            "boot_id", "runtime_cap_s", "output")}
        return [sys.executable, "-B", str(self.worker_script), "--watch", identity, "--directory", str(self.directory),
            "--authorization", str(self.authorization), "--owned", json.dumps(owned)]

    def receipt_files(self, directory, *, hashes=True):
        checked(directory, directory=True)
        files = {}
        def unavailable(error):
            if not hashes and isinstance(error, FileNotFoundError) and error.filename != str(directory):
                return  # Live compiler caches can remove/rename subdirectories.
            raise HardViolation("Artifact inventory unavailable: " + str(error))
        for parent, directories, names in os.walk(directory, followlinks=False, onerror=unavailable):
            for name in directories + names:
                path = Path(parent) / name
                try:
                    checked(path, directory=name in directories)
                except FileNotFoundError:
                    if not hashes:
                        continue
                    raise
                if name in directories:
                    continue
                if path == directory / "supervisor.json":
                    raise HardViolation("Worker must not precreate supervisor.json")
                if hashes:
                    files[str(path.relative_to(directory))] = base.sha(path)
        return files

    def members(self, job, *, exhaustive=False):
        if job.get("pid") and job.get("process_start") is not None:
            try:
                if abs(base.process_start(job["pid"]) - job["process_start"]) >= .00001:
                    raise HardViolation("Worker PID identity changed; refuse unowned cleanup")
            except FileNotFoundError:
                pass
        return super().members(job, exhaustive=exhaustive)

    def cleanup(self, job):
        if job.get("boot_id") != base.boot():
            return False
        return super().cleanup(job)

    def usage(self, job):
        """Stage1-local query-exit handling; historical gpu_budget stays frozen."""
        import psutil
        def children(process, recursive=False):
            try:
                candidates = process.children(recursive=recursive)
            except psutil.NoSuchProcess:
                return []
            live = []
            for process in candidates:
                try:
                    if process.status() != psutil.STATUS_ZOMBIE:
                        live.append(process)
                except psutil.NoSuchProcess:
                    pass
            return live
        owner = psutil.Process(job["owner_pid"])
        application = self.members(job, exhaustive=True)
        self.monitor_context = dict(watchdog_pid=os.getpid(), owner_pid=job["owner_pid"],
            worker_pid=job.get("pid"), application_pids=[p.pid for p in application], watchdog_helpers=[])
        if len(application) > self.rules["max_application_processes"]:
            raise RuntimeError("Application worker/descendant process cap: " + json.dumps(self.monitor_context, sort_keys=True))
        allowed = (job.get("pid"), job.get("watchdog_pid"), os.getpid())
        if any(p.pid not in allowed for p in children(owner)):
            raise RuntimeError("Launcher helper process cap")
        helpers = []
        watcher = psutil.Process()
        watchdog_children = children(watcher, recursive=True)
        for process in watchdog_children:
            try:
                executable, command = process.exe(), process.cmdline()
                helpers.append((process, executable, command))
                self.monitor_context["watchdog_helpers"].append(dict(pid=process.pid, exe=executable,
                    ppid=process.ppid(), cmdline=command))
            except psutil.NoSuchProcess:
                pass
        seen, rss = set(), 0
        for process in [owner, *children(owner, recursive=True), *application, watcher, *watchdog_children]:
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
                    or executable and (Path(executable) != owned[3] or Path(executable).name != "nvidia-smi")
                    or command and command != owned[0].args):
                raise RuntimeError("Watchdog helper process cap: " + json.dumps(self.monitor_context, sort_keys=True))
            if not executable or not command:
                # Either proc field can disappear first. Only this exact owned
                # query may resolve the race by completing before its deadline.
                try:
                    owned[0].wait(timeout=max(0., owned[2] - time.monotonic()))
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("GPU monitor timeout during query exit") from exc
        return rss

    def close(self, identity, state, *, verified_end=False, details=None):
        job = self.get(identity)
        reserved_only = state == "cancelled"
        if state == "cancelled" and job["state"] != "reserved":
            raise RuntimeError("Only an unstarted reservation can cancel")
        if job["state"] in base.FINAL:
            return job
        details = dict(details or {})
        try:
            self.integrity(job)
            details["files"] = self.receipt_files(Path(job["output"]))
            if state == "succeeded":
                result = read_json(Path(job["output"]) / "result.json")
                actual = result["actual_resources"]
                if (result.get("schema") != "stage1_result_v1" or type(result.get("complete")) is not bool
                        or set(actual) != set(ZERO) or any(type(v) is not int or not 0 <= v <= job["quota"][k] for k, v in actual.items())):
                    raise HardViolation("Invalid Stage1 result schema/actual_resources")
                if not result["complete"]:
                    state = "failed"
                details["actual_resources"] = actual
        except Exception as exc:
            state = "failed"
            details.update(hard_limit=True, reason="Stage1 integrity/sealing failure: " + str(exc))
            persist_stop(self.directory, details["reason"], identity)
        with self.db() as db:
            job = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
            if reserved_only and job["state"] != "reserved":
                raise RuntimeError("Only an unstarted reservation can cancel")
            if job["state"] in base.FINAL:
                return job
            if state not in base.FINAL:
                raise ValueError("Invalid final state")
            start = job.get("started_clock", job.get("launch_intent_clock"))
            if verified_end and job["state"] == "reserved":
                charged = 0.
            elif not verified_end or job["boot_id"] != base.boot() or job.get("started_clock") is None:
                charged = max(job["runtime_cap_s"], max(0., base.clock() - start)
                    if start is not None and job["boot_id"] == base.boot() else self.rules["aggregate_runtime_s"])
                state = "uncertain"
                details.update(hard_limit=True, reason=details.get("reason") or "Unknown start/cleanup exposure")
            else:
                charged = max(0., base.clock() - start)
            if charged > job["runtime_cap_s"]:
                details.update(hard_limit=True, reason=details.get("reason") or "Runtime reservation overrun")
            first = stop_reason(self.directory)
            if details.get("hard_limit") or job.get("hard_limit"):
                first = persist_stop(self.directory, details.get("reason") or job.get("watchdog_stop") or "Hard violation", identity)
            if first:
                if state == "succeeded":
                    state = "failed"
                details.update(hard_limit=True, reason=first)
                db.execute("INSERT OR IGNORE INTO metadata VALUES('halt',?)", (first,))
            job.update(state=state, charged_runtime_s=charged, ended_at_utc=time.time(), details=details)
            self._put(db, job)
            return job

    def execute(self, job, command=None):
        identity = job["id"]
        live = self.get(identity)
        try:
            base.WorkerBudget.verify_request(job, live)
        except RuntimeError as exc:
            self.record_hard_stop(identity, "Reservation request integrity failure: " + str(exc))
            raise HardViolation(str(exc)) from exc
        if live["state"] != "reserved":
            raise RuntimeError("Job cannot be launched twice")
        command = self.command(live) if command is None else command
        if not self.rules.get("unit_test_only"):
            if Path(sys.executable).absolute() != RUNTIME or command != self.command(live):
                raise ValueError("Use the canonical backend-free launcher and exact Stage1 command")
            try:
                backend_free()
            except HardViolation as exc:
                self.record_hard_stop(identity, exc)
                raise
        try:
            self.integrity(live)
            base.WorkerBudget.verify_request(read_json(Path(live["output"]) / "request.json"), live)
        except Exception as exc:
            self.record_hard_stop(identity, "Stage1 prelaunch integrity failure: " + str(exc))
            raise
        with self.db() as db:
            current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
            if self._status(db)["halt_reason"]:
                raise RuntimeError("Stage1 halted before launch")
            if current["state"] != "reserved":
                raise RuntimeError("Job cannot be launched twice")
            cached = current | dict(state="launching", owner_pid=os.getpid(), owner_start=base.process_start(os.getpid()),
                launch_intent_clock=base.clock())
            self._put(db, cached)
        worker = guardian = log = None
        returncode = None
        reason = None
        try:
            path = Path(live["output"]) / "worker.log"
            checked(path, missing=True)
            log = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "w")
            env = dict(os.environ, MACRO2_ACTIVE_JOB_TOKEN=identity, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
            env = self.worker_environment(cached, env)
            worker = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            cached["pid"] = worker.pid
            cached.update(state="running", process_start=base.process_start(worker.pid))
            cached["started_clock"] = cached["process_start"]
            self._known[identity] = cached
            with self.db() as db:
                self._put(db, cached)
            guard_env = dict(env)
            guard_env.pop("MACRO2_ACTIVE_JOB_TOKEN", None)
            guardian = subprocess.Popen(self.watcher_command(identity), cwd=ROOT, env=guard_env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            cached["watchdog_pid"] = guardian.pid
            cached["watchdog_start"] = base.process_start(guardian.pid)
            with self.db() as db:
                current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
                current.update(watchdog_pid=cached["watchdog_pid"], watchdog_start=cached["watchdog_start"])
                self._put(db, current)
            while worker.poll() is None:
                self.supervision_check(cached)
                if base.clock() - cached["started_clock"] >= cached["runtime_cap_s"] - 5:
                    raise HardViolation("Launcher runtime deadline including cleanup reserve")
                if guardian.poll() is not None or stop_reason(self.directory):
                    raise HardViolation("Watchdog exited or Stage1 stopped during execution")
                time.sleep(.03)
            if worker.returncode < 0:
                raise HardViolation("Worker died from a signal; unknown resource exposure")
        except BaseException as exc:
            reason = "Stage1 launch/supervision failure: " + str(exc)
        finally:
            # No ledger read may precede stopping the already observed processes.
            try:
                # psutil cleanup can reap a child before Popen and lose its code.
                returncode = None if worker is None else worker.poll()
                if returncode is not None and self.members(cached, exhaustive=True):
                    reason = reason or "Worker leader exited with live descendants"
                clean = self.cleanup(cached)
            except BaseException as exc:
                clean = False
                reason = reason or "Cleanup unavailable: " + str(exc)
            for process in (worker, guardian):
                if process is not None:
                    try:
                        process.wait(timeout=.3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        try:
                            process.wait(timeout=.3)
                        except subprocess.TimeoutExpired:
                            clean = False
            if log is not None:
                log.close()
            if not clean:
                reason = reason or "Unknown cleanup exposure"
            if reason:
                self.record_hard_stop(identity, reason)
        try:
            result = self.close(identity, "succeeded" if returncode == 0 and not reason else "failed",
                verified_end=clean, details=dict(reason=reason, hard_limit=bool(reason),
                    returncode=returncode))
            write_json(Path(live["output"]) / "supervisor.json", result)
            return result
        except BaseException as exc:
            self.record_hard_stop(identity, "Final accounting/receipt unavailable: " + str(exc))
            raise

    def watch(self, identity, cached=None):
        job = cached or self._known.get(identity)
        last_write, peak_rss, peak_vram = -math.inf, 0, 0
        if job is not None:
            job = job | dict(watchdog_pid=os.getpid(), watchdog_start=base.process_start(os.getpid()))
        try:
            while True:
                current = self.get(identity)
                job = current | dict(watchdog_pid=os.getpid(), watchdog_start=base.process_start(os.getpid()))
                if job["state"] in base.FINAL:
                    return
                with self.db(write=False) as db:
                    halted = db.execute("SELECT value FROM metadata WHERE key='halt'").fetchone()
                if (stop_reason(self.directory) or halted or job["boot_id"] != base.boot()
                        or not base.alive(job["owner_pid"], job["owner_start"])):
                    raise HardViolation("Stage1 stopped or launcher died")
                if base.clock() - job["started_clock"] >= job["runtime_cap_s"] - 5:
                    raise HardViolation("Runtime deadline including cleanup reserve")
                self.live_integrity()
                rss = self.usage(job)
                used = total = free = 0
                if not self.rules.get("unit_test_only"):
                    used, total, free, peak = self.graphics(job)
                    rss = max(rss, peak)
                peak_rss, peak_vram = max(peak_rss, rss), max(peak_vram, used)
                if self.supervision_sample(job) is False:
                    return
                if not job.get("watchdog_ready") or time.monotonic() - last_write >= WATCH_WRITE_S:
                    with self.db() as db:
                        current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
                        if current["state"] in base.FINAL:
                            return
                        current.update(watchdog_pid=os.getpid(), watchdog_start=base.process_start(os.getpid()),
                            watchdog_ready=True, gpu_rss_verified=True, watch_verified_clock=base.clock(),
                            peak_total_rss_bytes=max(peak_rss, current.get("peak_total_rss_bytes", 0)),
                            peak_device_vram_bytes=max(peak_vram, current.get("peak_device_vram_bytes", 0)),
                            gpu_total_bytes=total, gpu_free_bytes=free)
                        self._put(db, current)
                    last_write = time.monotonic()
                time.sleep(.1)
        except BaseException as exc:
            # Cleanup precedes even best-effort persistence when accounting breaks.
            clean = False
            try:
                if job is not None:
                    clean = self.cleanup(job)
            finally:
                self.record_hard_stop(identity, "Stage1 watchdog: " + str(exc))
            if job is not None and not base.alive(job.get("owner_pid", -1), job.get("owner_start", -1)):
                self.close(identity, "failed", verified_end=clean, details=dict(hard_limit=True, reason=str(exc)))

    def recover(self):
        raise RuntimeError("Stage1 has no recovery or halt-clear operation")

    def finish(self):
        """Voluntary terminal closure, distinct from a resource violation."""
        self.integrity()
        with self.db() as db:
            if any(j["state"] not in base.FINAL or j["state"] == "uncertain" for j in self._jobs(db)):
                raise RuntimeError("Cannot close with live or uncertain exposure")
            if stop_reason(self.directory):
                return stop_reason(self.directory)
            reason = "Stage1 voluntarily closed after evaluation; no Step2 or further expensive execution"
            write_json(self.directory / "CLOSED.json", dict(schema="stage1_closed_v1", reason=reason,
                resource_violation=False, at_utc=time.time()), readonly=True)
            db.execute("INSERT INTO metadata VALUES('closed',?)", (reason,))
            return reason


def backend_free():
    if any(n.split(".")[0] in ("mujoco", "jax", "warp", "torch") for n in sys.modules):
        raise HardViolation("Require a fresh backend-free launcher/worker")


class WorkerBudget(base.WorkerBudget):
    def __init__(self, job, supervisor):
        import ctypes
        self.job, self.supervisor = job, supervisor
        self.actual = ZERO.copy()
        self.native_guard_installed = False
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0:
            raise HardViolation("Parent-death signal unavailable")
        deadline = time.monotonic() + supervisor.worker_startup_deadline_s
        while True:
            live = supervisor.get(job["id"])
            self.verify_request(job, live)
            if os.getppid() != live.get("owner_pid") or stop_reason(supervisor.directory):
                raise HardViolation("Launcher died/account stopped before worker proof")
            if live["state"] == "running" and live.get("watchdog_ready"):
                break
            if time.monotonic() >= deadline:
                raise HardViolation("Worker watchdog startup proof missing")
            time.sleep(.02)
        if (live["pid"] != os.getpid() or not base.alive(live["owner_pid"], live["owner_start"])
                or not base.alive(live.get("watchdog_pid", -1), live.get("watchdog_start", -1))
                or not live.get("gpu_rss_verified") or live.get("watchdog_stop")
                or base.clock() - live.get("watch_verified_clock", -math.inf) > 3.):
            raise HardViolation("Live verified worker/watchdog identity missing")
        self._started_clock = live["started_clock"]
        self.check()

    def check(self):
        check = getattr(self.supervisor, "supervision_check", None)
        if check is not None:
            try:
                check(self.job)
            except HardViolation as exc:
                self.supervisor.record_hard_stop(self.job["id"], str(exc))
                raise
        reason = stop_reason(self.supervisor.directory)
        if reason or base.clock() - self._started_clock >= self.job["runtime_cap_s"] - 5:
            reason = reason or "Worker deadline including cleanup reserve"
            self.supervisor.record_hard_stop(self.job["id"], reason)
            raise HardViolation(reason)

    def charge(self, counter, amount=1):
        self.check()
        if (counter not in self.actual or type(amount) is not int or amount < 0
                or self.actual[counter] + amount > self.job["quota"][counter]):
            reason = "Worker counter quota/type violation: " + str(counter)
            self.supervisor.record_hard_stop(self.job["id"], reason)
            raise HardViolation(reason)
        self.actual[counter] += amount

    @contextmanager
    def native_guard(self):
        if not self.native_guard_installed or self.job["config"]["mode"] != "native_qual":
            self.supervisor.record_hard_stop(self.job["id"], "Native guard unavailable in this mode")
            raise HardViolation("Native guard unavailable in this mode")
        yield self


def prove_worker(job, supervisor):
    try:
        backend_free()
        if not supervisor.rules.get("unit_test_only"):
            expected = Path(supervisor.command(job)[0])
            if Path(sys.executable).absolute() != expected:
                raise HardViolation("Noncanonical Stage1 worker runtime")
        supervisor.prepare_worker(job)
        budget = WorkerBudget(job, supervisor)
        if supervisor.validate_config(job["config"]) != job["config"] or supervisor.quota(job["config"]) != job["quota"]:
            raise HardViolation("Worker config/quota differs from validated reservation")
        supervisor.integrity(job)
        if supervisor.status()["halt_reason"]:
            raise HardViolation("Stage1 halted before backend imports")
        return budget
    except Exception as exc:
        supervisor.record_hard_stop(job["id"], "Worker admission proof failure: " + str(exc))
        raise HardViolation(str(exc)) from exc


@contextmanager
def integration_fence(budget, modules=None):
    """Patch aliases before application imports; only one mj_step route is metered.

    modules is solely for fake-module offline tests. Real synthetic dispatch never
    imports this fence's backend or the separately owned stage1_worker module.
    """
    if modules is None:
        if budget.supervisor.rules.get("unit_test_only"):
            raise HardViolation("Synthetic dispatch cannot import physical backends")
        import mujoco
        import mujoco.rollout
        import mujoco._rollout
        modules = [m for m in tuple(sys.modules.values()) if isinstance(m, ModuleType) and m.__name__.startswith("mujoco")]
    public = next(m for m in modules if m.__name__ == "mujoco")
    original = public.mj_step
    mode = budget.job["config"]["mode"]
    def denied(*args, **kwargs):
        budget.supervisor.record_hard_stop(budget.job["id"], "Forbidden Native integration entry point")
        raise HardViolation("Forbidden Native integration entry point")
    def metered(model, data, *args, **kwargs):
        if mode != "native_qual" or args or kwargs or budget.actual["episodes"] != 1:
            return denied()
        budget.charge("native_intervals")
        return original(model, data)
    replacements = []
    originals = [getattr(public, n, None) for n in ("mj_step1", "mj_step2", "mj_Euler", "mj_RungeKutta", "mj_implicit",
        "mjd_transitionFD", "mjd_stepFD")]
    for module in modules:
        if module.__name__ in ("mujoco.rollout", "mujoco._rollout"):
            originals.extend(getattr(module, n, None) for n in ("rollout", "Rollout"))
    for module in modules:
        for name, value in tuple(vars(module).items()):
            replacement = metered if value is original else denied if value is not None and any(value is x for x in originals) else None
            if replacement is not None:
                replacements.append((module, name, value))
                setattr(module, name, replacement)
    budget.native_guard_installed = mode == "native_qual"
    try:
        yield
    finally:
        budget.native_guard_installed = False
        for module, name, value in reversed(replacements):
            setattr(module, name, value)


def dispatch(request, supervisor=None):
    supervisor = Supervisor() if supervisor is None else supervisor
    request = Path(request).absolute()
    try:
        job = read_json(request)
        if (re.fullmatch("[0-9a-f]{32}", job["id"]) is None or request != supervisor.directory / job["id"] / "request.json"
                or job["output"] != str(request.parent)):
            raise HardViolation("Noncanonical Stage1 worker request")
    except Exception as exc:
        supervisor.record_hard_stop(None, "Worker request integrity failure: " + str(exc))
        raise
    budget = None
    try:
        budget = prove_worker(job, supervisor)
        if supervisor.rules.get("unit_test_only"):
            raise HardViolation("Synthetic accounts cannot dispatch " + supervisor.worker_module)
        c, output = job["config"], request.parent
        os.environ.update(PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
            XLA_PYTHON_CLIENT_PREALLOCATE="false", WARP_CACHE_PATH=str(output / "warp-cache"),
            JAX_COMPILATION_CACHE_DIR=str(output / "jax-cache"))
        gpu_mode = c["mode"] in ("gpu_validate", "gpu_train", "gpu_eval")
        os.environ.update(CUDA_VISIBLE_DEVICES="0" if gpu_mode else "", JAX_PLATFORMS="cuda" if gpu_mode else "cpu")
        os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
        with integration_fence(budget):
            result = importlib.import_module(supervisor.worker_module).run(c, budget, output, supervisor)
        if not isinstance(result, dict) or type(result.get("complete")) is not bool:
            raise HardViolation(supervisor.worker_module + " must return a boolean complete flag")
        supervisor.live_integrity()
        budget.check()
        try:
            write_json(output / "result.json", result | dict(schema="stage1_result_v1", actual_resources=budget.actual))
        except (OSError, TypeError, ValueError) as exc:
            raise HardViolation("Result sealing unavailable: " + str(exc)) from exc
        return int(not result["complete"])
    except BaseException as exc:
        if isinstance(exc, (HardViolation, OSError)) or gpu.resource_failure(exc):
            supervisor.record_hard_stop(job["id"], "Stage1 worker: " + str(exc))
        write_json(request.parent / "failure.json", dict(error=f"{type(exc).__name__}: {exc}",
            actual_resources=ZERO.copy() if budget is None else budget.actual))
        return 1
    finally:
        try:
            with supervisor.db() as db:
                live = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (job["id"],)).fetchone()[0])
                supervisor._put(db, live | dict(actual_resources=ZERO.copy() if budget is None else budget.actual))
        except Exception as exc:
            supervisor.record_hard_stop(job["id"], "Worker accounting unavailable: " + str(exc))


def main(argv=None, *, supervisor_type=Supervisor):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run")
    modes.add_argument("--worker", type=Path)
    modes.add_argument("--watch")
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--finish", action="store_true")
    parser.add_argument("--directory", type=Path, default=supervisor_type.canonical_directory)
    parser.add_argument("--authorization", type=Path, default=supervisor_type.canonical_authorization)
    parser.add_argument("--runtime-cap-s", type=float, default=supervisor_type.default_runtime_cap_s)
    parser.add_argument("--owned", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    cached = json.loads(args.owned) if args.watch and args.owned else None
    try:
        supervisor = supervisor_type(args.directory, args.authorization)
    except BaseException as exc:
        if cached is not None:
            try:
                supervisor_type.cleanup(object.__new__(supervisor_type), cached)
            finally:
                persist_stop(args.directory, "Guardian startup failure: " + str(exc), args.watch)
        raise
    if args.watch:
        supervisor.watch(args.watch, cached)
        return 0
    if args.directory != supervisor_type.canonical_directory or args.authorization != supervisor_type.canonical_authorization:
        parser.error("Alternate accounts are synthetic watcher tests only")
    if args.worker:
        return dispatch(args.worker, supervisor)
    if args.finish:
        print(supervisor.finish())
        return 0
    if args.status:
        print(json.dumps(supervisor.status(), indent=2))
        return 0
    result = supervisor.execute(supervisor.reserve(json.loads(args.run), args.runtime_cap_s))
    print(json.dumps({k: result[k] for k in ("id", "state", "config", "charged_runtime_s", "output")} |
        dict(reason=result["details"].get("reason"), hard_limit=result["details"].get("hard_limit"),
            sealed_files=len(result["details"].get("files", {}))), indent=2))
    return int(result["state"] != "succeeded")


if __name__ == "__main__":
    raise SystemExit(main())
