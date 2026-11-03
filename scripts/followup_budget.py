"""Separately authorized Macro 2 account; no native work is launched by this module.

Trusted-local contract, not a sandbox: the runner commits source inventories and
uses one single-thread launcher per job. Workers install limits before importing
application code, never expand affinity, and never write through native/untracked
I/O or launch unsupervised helpers. File envelopes reserve worst-case storage;
the watchdog is a fail-closed backstop, not an instantaneous filesystem quota.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import stat
import subprocess
import sys
import time
import uuid

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import active_budget as base

ROOT = Path(__file__).resolve().parents[1]
WORKTREE = Path("/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural")
AUTH = ROOT / "configs/macro2_followup_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-followup-v1"
PROPOSAL = ROOT / "docs/superpowers/plans/2026-11-02-macro2-followup-resource-proposal.md"
PROPOSAL_SHA256 = "0ea10120b76175b76b2dbb757a0b403f7efc21eb88e0ed9df82b756d50b736af"
AUTH_ID = "macro2-whole-route-followup-v1"
STARTING_COMMIT = "75eda8ec9701b92a092544b6c97085121d07ecdc"
COUNTERS, FINAL = base.COUNTERS, base.FINAL
POOLS = {"diagnostic": 32, "training": 80, "evaluation": 48}
EVALUATION_STAGES = {"validation": 12, "heldout": 30, "known": 6}
MAXIMA = dict(jobs=128, training_jobs=12, native_episode_starts=160,
    policy_decisions=300000, native_intervals=3000000, optimizer_updates=100000,
    aggregate_runtime_s=86400, aggregate_cpu_s=172800, artifact_bytes=10 * 1024**3,
    max_workers=2, compute_threads=4, max_learners=1, max_envs=2,
    aggregate_cpu_tree_rss_bytes=4 * 1024**3, per_job_training_runtime_s=10800,
    per_job_runtime_s=1800, render_jobs=6, render_runtime_s=1800,
    gpu_vram_bytes=5 * 1024**3)
ESCROW = dict(episodes=48, native_intervals=1600000, runtime_s=39600)
METADATA_HEADROOM = 16 * 1024**2
RECEIPT_HEADROOM = 1024**2
MAX_FILE_BYTES = 32 * 1024**2
PROTECTED = {"request.json", "supervisor.json", "worker.log"}
THREAD_ENV = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"), "1")
_WORKER_LIMITS = None
SQLITE_ACCOUNTING_HALT = "Resource accounting unavailable; fail closed: database is locked"
UNKNOWN_EXPOSURE_REASON = "Runtime/artifact reservation overrun or unknown exposure"
COHORT_CLEANUP_S = 2.
DB_RETRY_S = 2.
_DB_DEADLINE = ContextVar("followup_db_deadline", default=None)
WATCH_POLL_S = .25
WATCH_WRITE_S = 2.
PROGRESS_BATCH = {"optimizer_updates": 64, "native_intervals": 256}
TOTAL_FIELDS = ("spent_counts", "completed_runtime_s", "open_reserved_runtime_s",
    "remaining_unreserved_runtime_s", "episode_slots_spent", "accounted_runtime_s",
    "accounted_cpu_s", "accounted_artifact_bytes", "pool_native_starts",
    "evaluation_protected_remainder", "attempts", "training_attempts", "render_attempts", "render_runtime_s")


class ApplicationWorkerLimitError(RuntimeError):
    def __init__(self, context):
        super().__init__("Aggregate application-worker hard limit including descendants")
        self.context = context


def sql(db, statement, parameters=()):
    """Short, bounded busy retries, not a longer unobservable SQLite wait."""
    deadline = _DB_DEADLINE.get()
    if deadline is None:
        deadline = time.monotonic() + DB_RETRY_S
    attempt = 0
    while True:
        try:
            return db.execute(statement, parameters)
        except sqlite3.OperationalError as exc:
            if ((getattr(exc, "sqlite_errorcode", 0) & 255) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                    or time.monotonic() >= deadline):
                raise
            attempt += 1
            time.sleep(min(.01 * attempt + os.getpid() % 7 * .001, .05, max(0, deadline - time.monotonic())))


def valid_counts(counts, quota):
    if (not isinstance(counts, dict) or set(counts) != set(COUNTERS)
            or any(type(v) is not int or v < 0 or v > quota[k] for k, v in counts.items())
            or counts["teacher"] > counts["episodes"] or counts["evaluation"] > counts["episodes"]):
        raise ValueError("Actual/quota mismatch: require six bounded integer counters")


def artifact_bytes(directory):
    """No symlinks/devices: an unavailable or unaccountable inventory fails closed."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise RuntimeError("Artifact directory unavailable: " + str(directory))

    def unavailable(error):
        raise error

    total = 0
    for parent, directories, files in os.walk(directory, onerror=unavailable, followlinks=False):
        for name in directories + files:
            path = Path(parent) / name
            try:
                info = path.lstat()
            except FileNotFoundError:
                if path.parent != directory or name != "ledger.sqlite3-journal":
                    raise
                continue
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
            elif not stat.S_ISDIR(info.st_mode):
                raise RuntimeError("Unaccountable artifact entry: " + str(path))
    return total


def graphics_usage():
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits"], text=True, timeout=2.)
    rows = [[int(v.strip()) * 1024**2 for v in line.split(",")]
        for line in output.splitlines() if line.strip()]
    if not rows or any(len(row) != 2 or row[0] < 0 or row[1] <= 0 for row in rows):
        raise RuntimeError("Graphics accounting unavailable")
    return sum(row[0] for row in rows), sum(row[1] for row in rows)


def configure_torch(torch_module):
    """Runner calls after importing Torch; this module never imports ML runtimes."""
    torch_module.set_num_threads(1)
    if torch_module.get_num_interop_threads() != 1:
        torch_module.set_num_interop_threads(1)
    if torch_module.get_num_threads() != 1 or torch_module.get_num_interop_threads() != 1:
        raise RuntimeError("Torch thread accounting unavailable")


def reconciliation_process_proof(jobs):
    """Read-only proof; never kill/recover anything during reconciliation."""
    import psutil
    current_boot = base.boot()
    identities = []
    for job in jobs:
        if job.get("started_clock") is not None and (type(job.get("started_at_utc")) not in (int, float)
                or not math.isfinite(job["started_at_utc"]) or job["started_at_utc"] <= 0):
            raise RuntimeError("Original launch time missing/unverifiable for token census")
        for pid_key, start_key in (("pid", "process_start"), ("owner_pid", "owner_start"), ("watchdog_pid", "watchdog_start")):
            pid = job.get(pid_key)
            if pid is None:
                if job["state"] == "uncertain":
                    raise RuntimeError("Original process identity missing: " + pid_key)
                continue
            start = job.get(start_key)
            if type(pid) is not int or pid <= 0 or type(start) not in (int, float) or not math.isfinite(start) or start < 0:
                raise RuntimeError("Original process identity unverifiable")
            try:
                if job["boot_id"] == current_boot and abs(base.process_start(pid) - start) < .00001:
                    if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                        raise RuntimeError("Original process identity still alive: " + pid_key)
            except (FileNotFoundError, ProcessLookupError, psutil.NoSuchProcess):
                pass
            except (OSError, psutil.AccessDenied) as exc:
                raise RuntimeError("Cannot verify original process death") from exc
            identities.append(dict(job_id=job["id"], role=pid_key, pid=pid, start=start, boot_id=job["boot_id"], dead=True))
    # Trusted workers cannot pass tokens to older unrelated processes. Ignore
    # pre-launch processes and other UIDs, but never hide unreadable candidates.
    earliest = min((j["started_at_utc"] for j in jobs if j.get("started_at_utc") is not None), default=time.time()) - 1.
    tokens = {j["id"] for j in jobs}
    for process in psutil.process_iter():
        try:
            if (process.uids().real != os.getuid() or process.status() == psutil.STATUS_ZOMBIE
                    or process.create_time() < earliest):
                continue
            if process.environ().get("MACRO2_ACTIVE_JOB_TOKEN") in tokens:
                raise RuntimeError("Token-owned process still alive")
        except (psutil.NoSuchProcess, ProcessLookupError):
            pass
        except (OSError, psutil.AccessDenied) as exc:
            raise RuntimeError("Token census unavailable; reconciliation refused") from exc
    return dict(identities=identities, token_census="No live same-UID post-launch token-owned processes", boot_id=current_boot)


class Supervisor(base.Supervisor):
    def __init__(self, directory=RUNS, authorization=AUTH):
        self.directory, self.authorization = Path(directory).resolve(), Path(authorization).resolve()
        self.rules = json.loads(self.authorization.read_text())
        rules = self.rules
        approval = rules.get("approval", {})
        if (rules.get("authorization_id") != AUTH_ID or rules.get("proposal_id") != AUTH_ID
                or rules.get("proposal_sha256") != PROPOSAL_SHA256 or base.sha(PROPOSAL) != PROPOSAL_SHA256
                or approval.get("proposal_id") != AUTH_ID or approval.get("proposal_sha256") != PROPOSAL_SHA256
                or approval.get("response") != "\u3131\u3131" or rules.get("native_authorized") is not True
                or rules.get("starting_commit") != STARTING_COMMIT
                or rules.get("proposal_path") != str(PROPOSAL.relative_to(ROOT))):
            raise ValueError("Wrong proposal SHA/identity or missing explicit approval authority")
        if not rules.get("unit_test_only") and (self.authorization != AUTH.resolve()
                or self.directory != RUNS.resolve() or ROOT.resolve() != WORKTREE.resolve()
                or rules.get("worktree") != str(WORKTREE) or rules.get("runs") != "outputs/macro2-followup-v1"):
            raise ValueError("Real grant requires canonical authority, directory and worktree")
        for key, maximum in MAXIMA.items():
            if type(rules.get(key)) is not int or not 0 < rules[key] <= maximum:
                raise ValueError("Authorization exceeds granted hard limit: " + key)
        for name, bounds in (("pool_native_starts", POOLS), ("evaluation_escrow", ESCROW)):
            if (set(rules.get(name, {})) != set(bounds)
                    or any(type(rules[name][k]) is not int or not 0 <= rules[name][k] <= v for k, v in bounds.items())):
                raise ValueError("Invalid authority: " + name)
        if (rules.get("cost_usd") != 0 or rules.get("gpu_physics_authorized") is not False
                or rules.get("learner_gpu_authorized") is not False
                or type(rules.get("gpu_capacity_reserve_bytes")) is not int
                or rules["gpu_capacity_reserve_bytes"] < 1024**3):
            raise ValueError("Paid/GPU physics/learner GPU or missing graphics reserve")
        if not rules.get("unit_test_only") and rules["evaluation_escrow"] != ESCROW:
            raise ValueError("Real evaluation escrow cannot be reduced")
        self._authorization_sha256 = base.sha(self.authorization)

    @contextmanager
    def db(self, *, write=True):
        """No WAL migration. Only writers initialize schema/authority metadata.

        Query-only snapshots fetch raw strings and release their shared lock BEFORE
        JSON decoding. Admission and lifecycle mutations still serialize with
        BEGIN IMMEDIATE; rollback-journal durability/synchronous settings remain.
        Read connections permit SQLite's internal hot-journal recovery after a
        killed writer, but query_only forbids application SQL mutations.
        """
        access = _WORKER_LIMITS[2] if _WORKER_LIMITS and self.directory == _WORKER_LIMITS[1] else None
        if access is not None:
            access[0] += 1
        db = None
        token = _DB_DEADLINE.set(time.monotonic() + DB_RETRY_S)
        try:
            if base.sha(self.authorization) != self._authorization_sha256:
                raise ValueError("An active account cannot change its authorization")
            path = self.directory / "ledger.sqlite3"
            if write:
                self.directory.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(str(path) if write else path.as_uri() + "?mode=rw",
                uri=not write, timeout=.025, isolation_level=None)
            if not write:
                db.execute("PRAGMA query_only=ON")
            sql(db, "BEGIN IMMEDIATE" if write else "BEGIN")
            if write and not getattr(self, "_schema_ready", False):
                db.execute("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            old = sql(db, "SELECT value FROM metadata WHERE key='authorization_sha256'").fetchone()
            if old and old[0] != self._authorization_sha256:
                raise ValueError("An active account cannot change its authorization")
            if not old:
                if not write:
                    raise ValueError("Account authority metadata missing")
                db.execute("INSERT INTO metadata VALUES('authorization_sha256',?)", (self._authorization_sha256,))
                # Keep initialization even if the first admission is refused.
                sql(db, "COMMIT")
                sql(db, "BEGIN IMMEDIATE")
            if write:
                self._schema_ready = True
            yield db
            sql(db, "COMMIT")
        except BaseException:
            if db is not None and db.in_transaction:
                db.rollback()
            raise
        finally:
            _DB_DEADLINE.reset(token)
            if db is not None:
                db.close()
            if access is not None:
                access[0] -= 1

    def _jobs(self, db):
        return [json.loads(row[0]) for row in sql(db, "SELECT payload FROM jobs ORDER BY rowid").fetchall()]

    def get(self, identity):
        with self.db(write=False) as db:
            row = sql(db, "SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()
        if row is None:
            raise ValueError("Unknown job")
        return json.loads(row[0])

    def status(self):
        if not (self.directory / "ledger.sqlite3").exists():
            return self._summary([], None)
        with self.db(write=False) as db:
            rows = sql(db, "SELECT payload FROM jobs ORDER BY rowid").fetchall()
            halt = sql(db, "SELECT value FROM metadata WHERE key='halt'").fetchone()
        return self._summary([json.loads(row[0]) for row in rows], None if halt is None else halt[0])

    def _status(self, db):
        jobs = self._jobs(db)
        halt = sql(db, "SELECT value FROM metadata WHERE key='halt'").fetchone()
        return self._summary(jobs, None if halt is None else halt[0])

    def _summary(self, jobs, halt):
        used = sum(j["charged_runtime_s"] for j in jobs if j["state"] in FINAL)
        reserved = sum(j["runtime_cap_s"] for j in jobs if j["state"] not in FINAL)
        live = sum(max(0., base.clock() - j["started_clock"]) for j in jobs
            if j["state"] not in FINAL and j.get("started_clock") is not None and j["boot_id"] == base.boot())
        status = dict(authorization_id=self.rules["authorization_id"], jobs=jobs, running_runtime_s=live,
            completed_runtime_s=used, open_reserved_runtime_s=reserved,
            remaining_unreserved_runtime_s=max(0., self.rules["aggregate_runtime_s"] - used - reserved),
            episode_slots_spent=sum(j["quota"]["episodes"] for j in jobs), halt_reason=halt,
            accounting="Sum verified process-start to cleanup durations; no idle calendar charge")
        counts = {k: sum(j.get("charged_counts", j["quota"])[k] for j in jobs) for k in COUNTERS}
        runtime = status["completed_runtime_s"] + status["open_reserved_runtime_s"]
        cpu = sum(j.get("charged_cpu_s", 2 * j["runtime_cap_s"]) for j in jobs)
        storage = METADATA_HEADROOM + sum(j.get("charged_artifact_bytes", j["artifact_cap_bytes"]) for j in jobs)
        pool_starts = {pool: sum(j["quota"]["episodes"] for j in jobs if j["pool"] == pool) for pool in POOLS}
        evaluation = [j for j in jobs if j["pool"] == "evaluation"]
        evaluation_used = dict(episodes=pool_starts["evaluation"],
            native_intervals=sum(j.get("charged_counts", j["quota"])["native_intervals"] for j in evaluation),
            runtime_s=sum(j["charged_runtime_s"] if j["state"] in FINAL else j["runtime_cap_s"] for j in evaluation))
        status.update(spent_counts=counts, accounted_runtime_s=runtime, accounted_cpu_s=cpu,
            accounted_artifact_bytes=storage, pool_native_starts=pool_starts,
            evaluation_protected_remainder={k: max(0, v - evaluation_used[k])
                for k, v in self.rules["evaluation_escrow"].items()},
            attempts=len(jobs), training_attempts=sum(j["kind"] == "training" for j in jobs),
            render_attempts=sum(j["kind"] == "render" for j in jobs),
            render_runtime_s=sum(j["charged_runtime_s"] if j["state"] in FINAL else j["runtime_cap_s"]
                for j in jobs if j["kind"] == "render"),
            cpu_accounting="Conservative affinity bound: 2 x runtime; NOT measured CPU time")
        return status

    def reserve(self, kind, config, quota, runtime_cap_s, *, pool, artifact_cap_bytes=1024**3,
            envs=0, frozen_sources=None, producer=None):
        if kind not in ("check", "baseline", "native", "teacher", "training", "evaluation", "render"):
            raise ValueError("GPU/unknown dispatch not authorized")
        if self.rules.get("unit_test_only") and kind != "check":
            raise ValueError("Synthetic accounts cannot dispatch expensive experiments")
        if pool not in POOLS or config.get("pool", pool) != pool or (kind == "training" and pool != "training"):
            raise ValueError("Explicit admission pool required; tags do not select the pool")
        valid_counts(quota, quota)
        if not self.rules.get("unit_test_only") and quota["optimizer_updates"] and kind != "training":
            raise ValueError("Optimizer calls require a training job reservation")
        maximum = self.rules["per_job_training_runtime_s" if kind == "training" else "per_job_runtime_s"]
        if type(runtime_cap_s) not in (int, float) or not math.isfinite(runtime_cap_s) or not 3 <= runtime_cap_s <= maximum:
            raise ValueError("Invalid per-job runtime cap")
        if type(envs) is not int or not 0 <= envs <= self.rules["max_envs"] or (quota["episodes"] and not envs):
            raise ValueError("Explicit environment reservation required")
        if type(artifact_cap_bytes) is not int or artifact_cap_bytes < RECEIPT_HEADROOM + 30:
            raise ValueError("Invalid artifact reservation")
        config = dict(config, pool=pool)
        snapshot = base.sources() if frozen_sources is None else frozen_sources
        if not self.rules.get("unit_test_only") and snapshot != base.sources():
            raise ValueError("Real source inventory must match the worktree; runner must commit it")
        fingerprint = hashlib.sha256(json.dumps(dict(kind=kind, config=config, sources=snapshot), sort_keys=True).encode()).hexdigest()
        with self.db() as db:
            status = self._status(db)
            jobs = status["jobs"]
            active = [j for j in jobs if j["state"] not in FINAL]
            if status["halt_reason"] or any(j["state"] == "uncertain" for j in jobs):
                raise RuntimeError("Account halted or uncertain exposure unreconciled")
            if pool == "evaluation" and not self.rules.get("unit_test_only"):
                stage = config.get("evaluation_stage")
                if not isinstance(stage, str) or stage not in EVALUATION_STAGES:
                    raise ValueError("Real evaluation pool requires explicit validation/heldout/known evaluation_stage")
                evaluation = [j for j in jobs if j["pool"] == "evaluation"]
                if any(j["config"].get("evaluation_stage") not in EVALUATION_STAGES for j in evaluation):
                    raise RuntimeError("Historical evaluation stage missing/invalid; no silent reassignment")
                spent = sum(j["quota"]["episodes"] for j in evaluation if j["config"]["evaluation_stage"] == stage)
                if spent + quota["episodes"] > EVALUATION_STAGES[stage]:
                    raise RuntimeError("Evaluation stage native-start limit: " + stage)
            if len(active) >= self.rules["max_workers"]:
                raise RuntimeError("Worker reservation limit")
            if sum(j["envs"] for j in active) + envs > self.rules["max_envs"]:
                raise RuntimeError("Aggregate environment limit")
            if kind == "training" and sum(j["kind"] == "training" for j in active) >= self.rules["max_learners"]:
                raise RuntimeError("Learner reservation limit")
            if any(j["fingerprint"] == fingerprint for j in jobs):
                raise RuntimeError("Equivalent attempt already reserved/spent")
            if len(jobs) >= self.rules["jobs"]:
                raise RuntimeError("Job attempt limit")
            # All hard ceilings are conjunctive, even for a zero-quota next job.
            caps = {"episodes": self.rules["native_episode_starts"],
                **{k: self.rules[k] for k in ("policy_decisions", "native_intervals", "optimizer_updates")}}
            for k, cap in caps.items():
                if status["spent_counts"][k] >= cap or status["spent_counts"][k] + quota[k] > cap:
                    raise RuntimeError("Aggregate count exhausted: " + k)
            for label, used, increment, cap in (
                    ("training jobs", status["training_attempts"], int(kind == "training"), self.rules["training_jobs"]),
                    ("render jobs", status["render_attempts"], int(kind == "render"), self.rules["render_jobs"]),
                    ("runtime", status["accounted_runtime_s"], runtime_cap_s, self.rules["aggregate_runtime_s"]),
                    ("CPU bound", status["accounted_cpu_s"], 2 * runtime_cap_s, self.rules["aggregate_cpu_s"]),
                    ("artifact", status["accounted_artifact_bytes"], artifact_cap_bytes, self.rules["artifact_bytes"]),
                    ("render runtime", status["render_runtime_s"], runtime_cap_s if kind == "render" else 0, self.rules["render_runtime_s"])):
                if used >= cap or used + increment > cap:
                    raise RuntimeError("Hard cap exhausted: " + label)
            if (status["pool_native_starts"][pool] + quota["episodes"] > self.rules["pool_native_starts"][pool]
                    or quota["episodes"] and status["pool_native_starts"][pool] >= self.rules["pool_native_starts"][pool]):
                raise RuntimeError("Native pool category limit")
            if pool != "evaluation":
                remaining = status["evaluation_protected_remainder"]
                for name, used, request, cap in (
                        ("episodes", status["spent_counts"]["episodes"], quota["episodes"], self.rules["native_episode_starts"]),
                        ("native_intervals", status["spent_counts"]["native_intervals"], quota["native_intervals"], self.rules["native_intervals"]),
                        ("runtime_s", status["accounted_runtime_s"], runtime_cap_s, self.rules["aggregate_runtime_s"])):
                    if used + request + remaining[name] > cap:
                        raise RuntimeError("Protected evaluation escrow: " + name)
            occupied = {cpu for j in active for cpu in j["cpus"]}
            available = sorted(set(os.sched_getaffinity(0)) - occupied)
            if len(available) < 2 or 2 * (len(active) + 1) > self.rules["compute_threads"]:
                raise RuntimeError("Two disjoint affinity CPUs unavailable")
            if artifact_bytes(self.directory) + artifact_cap_bytes + METADATA_HEADROOM > self.rules["artifact_bytes"]:
                raise RuntimeError("External artifact inventory exhausted")
            if kind == "render":
                self._graphics()
            identity = uuid.uuid4().hex
            job = dict(id=identity, state="reserved", kind=kind, config=config, pool=pool, quota=quota,
                envs=envs, cpus=available[:2], artifact_cap_bytes=artifact_cap_bytes,
                file_limit_bytes=min(MAX_FILE_BYTES, (artifact_cap_bytes - RECEIPT_HEADROOM) // 30),
                worker_file_limit=29, runtime_cap_s=float(runtime_cap_s), fingerprint=fingerprint,
                sources=snapshot, producer_git=producer, output=str(self.directory / identity),
                authorization_sha256=base.sha(self.authorization), proposal_sha256=PROPOSAL_SHA256,
                charged_runtime_s=0., boot_id=base.boot(), reserved_at_utc=time.time())
            db.execute("INSERT INTO jobs VALUES(?,?)", (identity, json.dumps(job, allow_nan=False)))
        try:
            Path(job["output"]).mkdir(exist_ok=False)
            base.write(Path(job["output"]) / "request.json", job)
            if (Path(job["output"]) / "request.json").stat().st_size > RECEIPT_HEADROOM // 4:
                raise RuntimeError("Source/request inventory exceeds receipt headroom")
        except BaseException:
            self.close(identity, "cancelled", verified_end=True)
            raise
        return job

    def _put(self, db, job):
        if job.get("watchdog_stop_details") is not None:
            job.setdefault("details", {})["watchdog_stop_details"] = job["watchdog_stop_details"]
        if job["state"] in FINAL and "charged_counts" not in job:
            if job["state"] != "uncertain" and job.get("started_clock") is not None:
                # Preserve the verified observation before missing actuals cause
                # conservative upper charging. Neither field is a refund.
                job["verified_runtime_s"] = job["charged_runtime_s"]
                job["verified_cleanup_clock"] = job["started_clock"] + job["charged_runtime_s"]
            unstarted = "launch_intent_clock" not in job and "started_clock" not in job
            zero_check = job["kind"] == "check" and not any(job["quota"].values())
            try:
                actual = dict.fromkeys(COUNTERS, 0) if unstarted else job.get("actual", dict.fromkeys(COUNTERS, 0) if zero_check else None)
                valid_counts(actual, job["quota"])
                if not (unstarted or zero_check or job.get("actual_complete")):
                    raise ValueError("Missing final worker counters")
                size = artifact_bytes(job["output"])
            except (OSError, RuntimeError, ValueError) as exc:
                actual, size = job["quota"], job["artifact_cap_bytes"]
                job["state"] = "uncertain"
                job.setdefault("details", {})["accounting_error"] = str(exc)
            if job["state"] == "uncertain":
                actual = job["quota"]
                job["charged_runtime_s"] = max(job["charged_runtime_s"], job["runtime_cap_s"])
                size = max(size, job["artifact_cap_bytes"])
            job["charged_counts"] = dict(actual, episodes=job["quota"]["episodes"])
            job["charged_cpu_s"] = 2 * job["charged_runtime_s"]
            job["charged_artifact_bytes"] = size + (0 if job["state"] == "uncertain" else RECEIPT_HEADROOM)
            if size > job["artifact_cap_bytes"] - RECEIPT_HEADROOM or job["charged_runtime_s"] > job["runtime_cap_s"]:
                details = job.setdefault("details", {})
                details["hard_limit"] = True
                details["reason"] = details.get("reason") or UNKNOWN_EXPOSURE_REASON
            if job.get("details", {}).get("hard_limit"):
                db.execute("INSERT OR REPLACE INTO metadata VALUES('halt',?)", (job["details"]["reason"],))
        super()._put(db, job)

    def close(self, identity, state, *, verified_end=False, details=None):
        result = super().close(identity, state, verified_end=verified_end, details=details)
        if result.get("details", {}).get("hard_limit"):
            self.stop_owned_groups()
        return result

    def stop_owned_groups(self):
        for job in self.status()["jobs"]:
            if job["state"] not in FINAL:
                self.cleanup(job)

    def reconcile_accounting_failure(self, job_ids, *, expected_authorization_sha256,
            fix_commit, verification, legacy_cleanup=None):
        """EXPLICIT maintenance only, after the fix is committed and tested.

        No refund, relaunch, cleanup or generic halt reset. At least one uncertain
        job must have EXACTLY the SQLite-lock stop. A generic missing-final-counter
        companion additionally needs the same producer/inventory/boot, overlapping
        lifetimes and cleanup within 2 s of an uncertain exact-lock primary. This
        is recorded as bounded cohort inference, not direct signal provenance.
        Every job still needs fully charged reservations and all cleanup proofs.
        The caller supplies HEAD's 40-character fix_commit and a nonempty test
        verification attestation. Both implementation/test files must be clean.

        Legacy rows lacking verified_runtime_s additionally require, per ID:
        {supervisor_sha256, process_group_stopped: True, verified_runtime_s,
        evidence: <Main's original cleanup evidence>}. The attested duration must
        agree with receipt timestamps within 1 s, with 1 s cap headroom. This is
        explicit trusted-local evidence, NOT a recovered monotonic measurement.
        Missing evidence, unreadable process census or graphics jobs refuse.

        One FULL-synchronous rollback-journal transaction appends an immutable
        accounting_reconciliations row (raw before/after payloads, receipt hashes,
        proofs and unchanged totals), marks uncertain -> failed, and removes ONLY
        the matching lock halt. Existing supervisor.json files are never written.
        """
        if (not isinstance(job_ids, (list, tuple)) or not job_ids or any(not isinstance(i, str) for i in job_ids)
                or len(set(job_ids)) != len(job_ids) or not isinstance(verification, str) or not verification.strip()
                or not isinstance(fix_commit, str) or len(fix_commit) != 40
                or any(c not in "0123456789abcdef" for c in fix_commit)):
            raise ValueError("Explicit job IDs, committed fix and test verification required")
        if expected_authorization_sha256 != self._authorization_sha256 or base.sha(self.authorization) != expected_authorization_sha256:
            raise ValueError("Reconciliation authority changed")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "scripts/followup_budget.py",
            "tests/test_followup_budget.py"], cwd=ROOT, text=True)
        if head != fix_commit or dirty.strip():
            raise RuntimeError("Commit the accounting fix and tests before explicit reconciliation")
        with self.db(write=False) as db:
            rows = db.execute("SELECT id,payload FROM jobs ORDER BY rowid").fetchall()
            halt = db.execute("SELECT value FROM metadata WHERE key='halt'").fetchone()
        if halt != (SQLITE_ACCOUNTING_HALT,):
            raise RuntimeError("Only the exact SQLite accounting-lock halt is eligible")
        jobs = [json.loads(payload) for _, payload in rows]
        if any(j["state"] not in FINAL for j in jobs):
            raise RuntimeError("Every job must be closed before reconciliation")
        if set(job_ids) != {j["id"] for j in jobs if j["state"] == "uncertain"}:
            raise RuntimeError("Explicit IDs must identify ALL and ONLY uncertain jobs")
        primaries = [j for j in jobs if j["id"] in job_ids and j.get("watchdog_stop") == SQLITE_ACCOUNTING_HALT
            and j.get("details", {}).get("reason") == SQLITE_ACCOUNTING_HALT]
        if not primaries:
            raise RuntimeError("At least one uncertain exact SQLite-lock primary is required")
        for job in jobs:
            valid_counts(job["quota"], job["quota"])
            valid_counts(job.get("charged_counts"), job["quota"])
            if job["charged_counts"]["episodes"] != job["quota"]["episodes"]:
                raise RuntimeError("Historical native reservations must never refund")
            for field in ("charged_runtime_s", "charged_cpu_s", "charged_artifact_bytes"):
                value = job.get(field)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise RuntimeError("Historical conservative charges are invalid")
        before = self._summary(jobs, SQLITE_ACCOUNTING_HALT)
        totals = {key: before[key] for key in TOTAL_FIELDS}
        for label, used, cap in (
                ("jobs", before["attempts"], self.rules["jobs"]),
                ("training jobs", before["training_attempts"], self.rules["training_jobs"]),
                ("render jobs", before["render_attempts"], self.rules["render_jobs"]),
                ("runtime", before["accounted_runtime_s"], self.rules["aggregate_runtime_s"]),
                ("CPU", before["accounted_cpu_s"], self.rules["aggregate_cpu_s"]),
                ("storage", before["accounted_artifact_bytes"], self.rules["artifact_bytes"]),
                ("render runtime", before["render_runtime_s"], self.rules["render_runtime_s"]),
                *((k, before["spent_counts"][k], self.rules["native_episode_starts"] if k == "episodes" else self.rules[k])
                    for k in ("episodes", "native_intervals", "policy_decisions", "optimizer_updates")),
                *(("native pool " + k, before["pool_native_starts"][k], v) for k, v in self.rules["pool_native_starts"].items())):
            if not math.isfinite(used) or used < 0 or used >= cap:
                raise RuntimeError("Exhausted/invalid conservative hard cap: " + label)
        for name, used, cap in (("episodes", before["spent_counts"]["episodes"], self.rules["native_episode_starts"]),
                ("native_intervals", before["spent_counts"]["native_intervals"], self.rules["native_intervals"]),
                ("runtime_s", before["accounted_runtime_s"], self.rules["aggregate_runtime_s"])):
            if used + before["evaluation_protected_remainder"][name] > cap:
                raise RuntimeError("Protected evaluation escrow unavailable")
        identity = uuid.uuid4().hex
        evidence, updates = [], {}
        legacy_cleanup = {} if legacy_cleanup is None else legacy_cleanup
        for job, (_, raw) in zip(jobs, rows):
            details = job.get("details", {})
            stop_basis = dict(kind="exact_sqlite_accounting_halt")
            companion = job["id"] in job_ids and job not in primaries
            if companion:
                if (details.get("reason") != UNKNOWN_EXPOSURE_REASON
                        or job.get("watchdog_stop") not in (None, SQLITE_ACCOUNTING_HALT)
                        or details.get("accounting_error") != "Missing final worker counters"):
                    raise RuntimeError("Generic companion has a different resource/watchdog/unknown cause")
                producer, inventory = job.get("producer_git"), job.get("sources")
                if (not isinstance(producer, str) or len(producer) != 40 or any(c not in "0123456789abcdef" for c in producer)
                        or not isinstance(inventory, dict) or not inventory):
                    raise RuntimeError("Companion cohort source identity missing")
                matches = []
                for primary in primaries:
                    if (primary.get("producer_git") != producer or primary.get("sources") != inventory
                            or not isinstance(job.get("boot_id"), str) or not job["boot_id"]
                            or primary.get("boot_id") != job["boot_id"]):
                        continue
                    if not all(type(j.get(k)) in (int, float) and math.isfinite(j[k]) and j[k] > 0
                            for j in (job, primary) for k in ("started_at_utc", "ended_at_utc")):
                        continue
                    overlap = min(job["ended_at_utc"], primary["ended_at_utc"]) - max(job["started_at_utc"], primary["started_at_utc"])
                    delta = job["ended_at_utc"] - primary["ended_at_utc"]
                    if overlap > 0 and abs(delta) <= COHORT_CLEANUP_S:
                        matches.append(dict(primary_job_id=primary["id"], overlap_s=overlap, completion_delta_s=delta))
                if not matches:
                    raise RuntimeError("No same-source/boot overlapping primary within companion cleanup bound")
                stop_basis = dict(kind="propagated_sqlite_cohort_cleanup", initiating_cause=SQLITE_ACCOUNTING_HALT,
                    producer_git=producer, boot_id=job["boot_id"], frozen_inventory_matches=True,
                    completion_bound_s=COHORT_CLEANUP_S, primaries=matches,
                    evidence="Bounded receipt cohort inference from stop_owned_groups; legacy signal sender is not recorded")
            if (job.get("authorization_sha256") != expected_authorization_sha256
                    or job.get("proposal_sha256") != PROPOSAL_SHA256):
                raise ValueError("Historical job authority changed")
            for cause in (job.get("watchdog_stop"), details.get("reason")):
                allowed = (None, SQLITE_ACCOUNTING_HALT, UNKNOWN_EXPOSURE_REASON) if companion else (None, SQLITE_ACCOUNTING_HALT)
                if (job.get("hard_limit") or details.get("hard_limit")) and cause not in allowed:
                    raise RuntimeError("A different hardware/resource/unknown hard halt must not be cleared")
            for field, cap in (("peak_total_rss_bytes", self.rules["aggregate_cpu_tree_rss_bytes"]),
                    ("peak_device_vram_bytes", self.rules["gpu_vram_bytes"])):
                for value in (job.get(field, 0), details.get(field, 0)):
                    if type(value) is not int or value < 0 or value > cap:
                        raise RuntimeError("Actual RSS/VRAM cap evidence forbids reconciliation")
            if (job["charged_runtime_s"] > job["runtime_cap_s"]
                    or job.get("charged_cpu_s", 0) > 2 * job["runtime_cap_s"]
                    or job.get("charged_artifact_bytes", 0) > job["artifact_cap_bytes"]
                    or Path(job["output"]) != self.directory / job["id"]
                    or artifact_bytes(job["output"]) > job["artifact_cap_bytes"]):
                raise RuntimeError("Historical per-job runtime/CPU/storage cap cannot be overridden")
            if job["id"] not in job_ids:
                continue
            if (details.get("accounting_error") not in (None, "Missing final worker counters")
                    or details.get("returncode") != -15 or job.get("actual_complete", False) is not False
                    or job["kind"] == "render"):
                raise RuntimeError("Unknown/non-lock failure or graphics cleanup is not eligible")
            valid_counts(job["quota"], job["quota"])
            if (job.get("charged_counts") != job["quota"] or job.get("charged_runtime_s") != job["runtime_cap_s"]
                    or job.get("charged_cpu_s") != 2 * job["runtime_cap_s"]
                    or job.get("charged_artifact_bytes") != job["artifact_cap_bytes"]):
                raise RuntimeError("Full conservative upper charges must already be present, without overruns")
            if job.get("actual") is not None:
                valid_counts(job["actual"], job["quota"])
            output = Path(job["output"])
            if output != self.directory / job["id"] or artifact_bytes(output) > job["artifact_cap_bytes"] - RECEIPT_HEADROOM:
                raise RuntimeError("Artifact reservation/identity is unsafe")
            receipt_path = output / "supervisor.json"
            receipt_bytes = receipt_path.read_bytes()
            receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
            if json.loads(receipt_bytes) != job:
                raise RuntimeError("Original supervisor receipt differs from historical payload")
            duration = job.get("verified_runtime_s")
            runtime_evidence = dict(basis="Recorded verified start-through-cleanup monotonic duration")
            if duration is None:
                attestation = legacy_cleanup.get(job["id"], {})
                duration = attestation.get("verified_runtime_s")
                if (attestation.get("supervisor_sha256") != receipt_sha or attestation.get("process_group_stopped") is not True
                        or not isinstance(attestation.get("evidence"), str) or not attestation["evidence"].strip()
                        or type(duration) not in (int, float) or not math.isfinite(duration)
                        or not all(type(job.get(k)) in (int, float) and math.isfinite(job[k]) for k in ("ended_at_utc", "started_at_utc"))
                        or abs(duration - (job["ended_at_utc"] - job["started_at_utc"])) > 1.
                        or duration + 1. > job["runtime_cap_s"]):
                    raise RuntimeError("Legacy verified cleanup attestation missing/insufficient")
                runtime_evidence = dict(basis="Explicit legacy cleanup attestation, timestamp cross-check, 1 s margin", attestation=attestation)
            elif (type(duration) not in (int, float) or not math.isfinite(duration)
                    or job.get("verified_cleanup_clock") != job.get("started_clock", 0) + duration):
                raise RuntimeError("Recorded verified cleanup proof is inconsistent")
            if not 0 <= duration < job["runtime_cap_s"]:
                raise RuntimeError("Actual per-job runtime cap cannot be overridden")
            runtime_evidence["verified_runtime_s"] = duration
            after = json.loads(raw)
            after.update(state="failed", actual_complete=False, reconciled_from_uncertain=dict(
                reconciliation_id=identity, cause=details["reason"], stop_basis=stop_basis, full_upper_charges_retained=True))
            after_raw = json.dumps(after, allow_nan=False)
            updates[job["id"]] = after_raw
            evidence.append(dict(job_id=job["id"], before_payload=raw, after_payload=after_raw,
                before_payload_sha256=hashlib.sha256(raw.encode()).hexdigest(), supervisor_receipt_sha256=receipt_sha,
                runtime_evidence=runtime_evidence, stop_basis=stop_basis))
        processes = reconciliation_process_proof(jobs)
        after_status = self._summary([json.loads(updates.get(i, payload)) for i, payload in rows], None)
        if {key: after_status[key] for key in TOTAL_FIELDS} != totals:
            raise RuntimeError("Reconciliation must not change ANY resource/attempt/escrow total")
        receipt = dict(id=identity, type="sqlite-accounting-lock-reconciliation-v1", created_at_utc=time.time(),
            authorization_sha256=expected_authorization_sha256, proposal_sha256=PROPOSAL_SHA256,
            fix_commit=fix_commit, verification=verification, process_proof=processes, jobs=evidence,
            before=dict(halt=SQLITE_ACCOUNTING_HALT, totals=totals), after=dict(halt=None, totals=totals))
        encoded = json.dumps(receipt, allow_nan=False)
        # New evidence consumes existing metadata headroom, never a usage refund.
        evidence_allowance = 2 * len(encoded.encode()) + RECEIPT_HEADROOM
        if ((self.directory / "ledger.sqlite3").stat().st_size + evidence_allowance > METADATA_HEADROOM
                or artifact_bytes(self.directory) + evidence_allowance > self.rules["artifact_bytes"] - METADATA_HEADROOM):
            raise RuntimeError("Insufficient storage headroom for durable reconciliation evidence")
        with self.db() as db:
            if (db.execute("SELECT id,payload FROM jobs ORDER BY rowid").fetchall() != rows
                    or db.execute("SELECT value FROM metadata WHERE key='halt'").fetchone() != (SQLITE_ACCOUNTING_HALT,)):
                raise RuntimeError("Account changed during reconciliation; retry explicit review")
            if db.execute("PRAGMA synchronous").fetchone()[0] < 2:
                raise RuntimeError("Durable reconciliation requires FULL synchronous accounting")
            for entry in evidence:
                if base.sha(self.directory / entry["job_id"] / "supervisor.json") != entry["supervisor_receipt_sha256"]:
                    raise RuntimeError("Original receipt changed during reconciliation")
            db.execute("CREATE TABLE IF NOT EXISTS accounting_reconciliations(id TEXT PRIMARY KEY, receipt TEXT NOT NULL)")
            for operation in ("UPDATE", "DELETE"):
                db.execute(f"CREATE TRIGGER IF NOT EXISTS reconciliation_no_{operation.lower()} BEFORE {operation} ON accounting_reconciliations BEGIN SELECT RAISE(ABORT, 'Reconciliation evidence is append-only'); END")
            db.execute("CREATE TRIGGER IF NOT EXISTS reconciliation_no_replace BEFORE INSERT ON accounting_reconciliations WHEN EXISTS(SELECT 1 FROM accounting_reconciliations WHERE id=NEW.id) BEGIN SELECT RAISE(ABORT, 'Reconciliation evidence is append-only'); END")
            db.execute("INSERT INTO accounting_reconciliations VALUES(?,?)", (identity, encoded))
            for key, payload in updates.items():
                db.execute("UPDATE jobs SET payload=? WHERE id=?", (payload, key))
            if db.execute("DELETE FROM metadata WHERE key='halt' AND value=?", (SQLITE_ACCOUNTING_HALT,)).rowcount != 1:
                raise RuntimeError("Matching accounting halt disappeared")
        return receipt

    def _graphics(self):
        used, capacity = graphics_usage()
        if used > self.rules["gpu_vram_bytes"] or capacity - used < self.rules["gpu_capacity_reserve_bytes"]:
            raise RuntimeError("Total-device graphics VRAM/capacity reserve hard limit")
        return used

    def watcher_command(self, identity):
        return [sys.executable, "-B", str(Path(__file__).resolve()), "--watch", identity,
            "--directory", str(self.directory), "--authorization", str(self.authorization)]

    def receipt_files(self, directory):
        files = {}
        for path in sorted(directory.iterdir()):
            if path.is_symlink() or not path.is_file():
                raise RuntimeError("Cannot seal non-flat or aliased worker artifacts")
            if path.name != "supervisor.json":
                files[path.name] = base.sha(path)
        return files

    def execute(self, job, command):
        import psutil
        live = self.get(job["id"])
        WorkerBudget.verify_request(job, live)
        WorkerBudget.verify_request(json.loads((Path(job["output"]) / "request.json").read_text()), live)
        if live["state"] != "reserved":
            raise RuntimeError("Job cannot be launched twice")
        if not self.rules.get("unit_test_only") and len(psutil.Process().threads()) != 1:
            raise RuntimeError("Each real job needs a dedicated single-thread launcher")
        affinity = os.sched_getaffinity(0)
        environment = {key: os.environ.get(key) for key in THREAD_ENV}
        try:
            os.sched_setaffinity(0, job["cpus"])
            if os.sched_getaffinity(0) != set(job["cpus"]):
                raise RuntimeError("CPU affinity accounting unavailable")
            os.environ.update(THREAD_ENV)
            return super().execute(job, command)
        finally:
            os.sched_setaffinity(0, affinity)
            for key, value in environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def _resources(self, jobs):
        import psutil
        seen, applications, rss = set(), {}, 0
        for job in jobs:
            if job["state"] in FINAL:
                continue
            processes = self.members(job, exhaustive=True)
            if job.get("pid"):
                try:
                    leader = psutil.Process(job["pid"])
                    if not job.get("process_start") or base.alive(job["pid"], job["process_start"]):
                        processes.extend([leader, *leader.children(recursive=True)])
                except psutil.NoSuchProcess:
                    pass
            for process in processes:
                try:
                    if process.status() != psutil.STATUS_ZOMBIE:
                        applications[process.pid] = process
                except psutil.NoSuchProcess:
                    pass
            if len(applications) > self.rules["max_workers"]:
                census = []
                for pid, process in sorted(applications.items()):
                    entry = dict(pid=pid, ppid=None, create_time=None, cmdline=None, process_group=None,
                        affinity=None, job_token_membership=None, unavailable_fields={})
                    for field, observe in (("ppid", process.ppid), ("create_time", process.create_time),
                            ("cmdline", process.cmdline), ("process_group", lambda: os.getpgid(pid)),
                            ("affinity", process.cpu_affinity), ("job_token_membership", process.environ)):
                        try:
                            value = observe()
                            if field == "cmdline":
                                # Allow only known command structure, never arbitrary flags, values or inline code.
                                executables = ("git", "python", "python3", f"python{sys.version_info.major}.{sys.version_info.minor}")
                                safe = ("--no-replace-objects", "archive", "--format=tar", "-B", "-c", "-m", "--worker")
                                value = ([Path(value[0]).name if Path(value[0]).name in executables else "<redacted executable>"]
                                    + [arg if arg in safe else "<redacted>" for arg in value[1:]]) if value else []
                            elif field == "job_token_membership":
                                token = value.get("MACRO2_ACTIVE_JOB_TOKEN")
                                value = token if token in {j["id"] for j in jobs} else None
                            elif field == "affinity":
                                value = sorted(value)
                            entry[field] = value
                        except (psutil.Error, OSError) as exc:
                            entry["unavailable_fields"][field] = type(exc).__name__
                    census.append(entry)
                raise ApplicationWorkerLimitError(dict(resource="application_workers", application_count=len(applications),
                    max_workers=self.rules["max_workers"], applications=census))
            for key in ("owner_pid", "watchdog_pid"):
                if job.get(key) and base.alive(job[key], job[key.replace("pid", "start")]):
                    processes.append(psutil.Process(job[key]))
            for process in processes:
                try:
                    for thread in process.threads():
                        if not os.sched_getaffinity(thread.id) <= set(job["cpus"]):
                            raise RuntimeError("Process/thread affinity expanded beyond reservation")
                    if process.pid not in seen:
                        rss += process.memory_info().rss
                        seen.add(process.pid)
                except (psutil.NoSuchProcess, ProcessLookupError):
                    pass
        return rss

    def watch(self, identity):
        # Do not publish readiness until every external monitor has succeeded.
        known_jobs = []
        reason, hard = None, False
        last_write, peak_rss, peak_vram = 0., 0, 0
        try:
            while True:
                status = self.status()
                known_jobs = status["jobs"]
                job = next(j for j in status["jobs"] if j["id"] == identity)
                if job["state"] in FINAL:
                    return
                reason, hard = None, False
                if job["boot_id"] != base.boot() or not base.alive(job["owner_pid"], job["owner_start"]):
                    reason = "Supervisor died; watchdog closed owned group"
                elif status["halt_reason"]:
                    reason, hard = status["halt_reason"], True
                elif base.clock() - job["started_clock"] >= job["runtime_cap_s"] - min(
                        job["runtime_cap_s"] - 1., 2. + DB_RETRY_S + (2. if job["kind"] == "render" else 0.)):
                    reason = "Job runtime deadline including cleanup reserve"
                    hard = True
                rss = self._resources(status["jobs"])
                if rss > self.rules["aggregate_cpu_tree_rss_bytes"]:
                    reason, hard = "Aggregate process-tree RSS hard limit", True
                size = artifact_bytes(self.directory)
                if (size > self.rules["artifact_bytes"] - METADATA_HEADROOM
                        or artifact_bytes(job["output"]) > job["artifact_cap_bytes"] - RECEIPT_HEADROOM):
                    reason, hard = "Artifact storage/headroom hard limit", True
                for name, used, cap in (("runtime", status["accounted_runtime_s"], self.rules["aggregate_runtime_s"]),
                        ("CPU bound", status["accounted_cpu_s"], self.rules["aggregate_cpu_s"])):
                    # Reservations may equal the cap. Live overrun may not hide behind them.
                    live_used = sum(max(j["runtime_cap_s"], base.clock() - j["started_clock"])
                        if j["state"] not in FINAL and j.get("started_clock") is not None
                        else j["charged_runtime_s"] if j["state"] in FINAL else j["runtime_cap_s"] for j in status["jobs"])
                    if max(used, live_used * (2 if name == "CPU bound" else 1)) > cap:
                        reason, hard = "Aggregate " + name + " hard limit", True
                vram = self._graphics() if job["kind"] == "render" else 0
                peak_rss, peak_vram = max(peak_rss, rss), max(peak_vram, vram)
                if reason or not job.get("watchdog_ready") or time.monotonic() - last_write >= WATCH_WRITE_S:
                    with self.db() as db:
                        current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
                        if current["state"] in FINAL:
                            return
                        current.update(watchdog_ready=True, watchdog_pid=os.getpid(), watchdog_start=base.process_start(os.getpid()),
                            peak_total_rss_bytes=max(peak_rss, current.get("peak_total_rss_bytes", 0)),
                            peak_device_vram_bytes=max(peak_vram, current.get("peak_device_vram_bytes", 0)))
                        if reason:
                            current.update(watchdog_stop=reason, hard_limit=hard)
                            if hard:
                                db.execute("INSERT OR REPLACE INTO metadata VALUES('halt',?)", (reason,))
                        self._put(db, current)
                    last_write = time.monotonic()
                if reason:
                    clean = self.cleanup(job)
                    if hard:
                        self.stop_owned_groups()
                    if not base.alive(job["owner_pid"], job["owner_start"]):
                        self.close(identity, "failed", verified_end=clean, details=dict(reason=reason, hard_limit=hard))
                    return
                time.sleep(WATCH_POLL_S)
        except Exception as exc:
            # Never conceal an already observed hardware/deadline stop behind a
            # later SQLite error while trying to record that stop.
            reason = reason or "Resource accounting unavailable; fail closed: " + str(exc)
            try:
                with self.db() as db:
                    current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
                    current.update(watchdog_stop=reason, hard_limit=True)
                    if isinstance(exc, ApplicationWorkerLimitError):
                        current["watchdog_stop_details"] = exc.context
                    self._put(db, current)
                    db.execute("INSERT OR REPLACE INTO metadata VALUES('halt',?)", (reason,))
            finally:
                # Do not require a working ledger to stop already observed groups.
                for owned in known_jobs:
                    if owned["state"] not in FINAL:
                        self.cleanup(owned)
            if not base.alive(current["owner_pid"], current["owner_start"]):
                self.close(identity, "failed", verified_end=False, details=dict(reason=reason, hard_limit=True))


def install_worker_limits(job):
    """Call before application imports; irreversible audit/rlimit in this worker.

    At most 29 worker files + worker.log, each bounded by file_limit_bytes, plus
    request/supervisor receipt headroom. No directories, replacements or deletion.
    Ledger I/O is permitted only through this module's cooperative methods.
    """
    global _WORKER_LIMITS
    if _WORKER_LIMITS:
        if job["id"] != _WORKER_LIMITS[0]:
            raise RuntimeError("Worker limits cannot be rebound to another job")
        if "torch" in sys.modules:
            configure_torch(sys.modules["torch"])
        return _WORKER_LIMITS[2]
    if os.sched_getaffinity(0) != set(job["cpus"]):
        raise RuntimeError("Worker did not inherit its CPU reservation")
    if any(os.environ.get(key) != "1" for key in THREAD_ENV):
        raise RuntimeError("Worker thread limits missing")
    if "torch" in sys.modules:
        configure_torch(sys.modules["torch"])
    resource.setrlimit(resource.RLIMIT_FSIZE, (job["file_limit_bytes"], job["file_limit_bytes"]))
    resource.setrlimit(resource.RLIMIT_CPU, (math.ceil(2 * job["runtime_cap_s"]), math.ceil(2 * job["runtime_cap_s"]) + 1))
    output = Path(job["output"]).resolve()
    opened = set()
    ledger_access = [0]

    def audit(event, args):
        if event == "open":
            path, mode, flags = args
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            if not writing:
                return
            if isinstance(path, int):
                raise PermissionError("Untracked writable descriptor")
            target = Path(os.fsdecode(path)).absolute()
            if ledger_access[0] and target.parent == output.parent and target.name in ("ledger.sqlite3", "ledger.sqlite3-journal"):
                return
            if target.parent != output or target.name in PROTECTED or target.is_symlink() or target.resolve().parent != output:
                raise PermissionError("Writes must stay in exclusive worker output, not receipts")
            opened.add(target.name)
            if len(opened) > job["worker_file_limit"]:
                raise PermissionError("Worker output file-count envelope exhausted")
        elif event in ("os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.link", "os.symlink", "os.truncate", "os.chmod"):
            if ledger_access[0] and event == "os.remove" and Path(os.fsdecode(args[0])) == output.parent / "ledger.sqlite3-journal":
                return
            if ledger_access[0] and event == "os.mkdir" and Path(os.fsdecode(args[0])) == output.parent:
                return
            raise PermissionError("Output replacement/deletion/directory mutation forbidden")
    sys.addaudithook(audit)
    _WORKER_LIMITS = (job["id"], output.parent, ledger_access)
    return ledger_access


class WorkerBudget(base.WorkerBudget):
    @staticmethod
    def verify_request(job, live):
        base.WorkerBudget.verify_request(job, live)
        for field in ("pool", "envs", "cpus", "artifact_cap_bytes", "file_limit_bytes", "worker_file_limit", "proposal_sha256"):
            if job.get(field) != live.get(field):
                raise RuntimeError("Worker request differs from atomic reservation: " + field)

    def __init__(self, job, supervisor):
        super().__init__(job, supervisor)
        live = supervisor.get(job["id"])
        if not base.alive(live["watchdog_pid"], live["watchdog_start"]):
            raise RuntimeError("Live watchdog proof missing")
        with supervisor.db() as db:
            live = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (job["id"],)).fetchone()[0])
            if live.get("worker_budget_claimed") or live["state"] != "running":
                raise RuntimeError("Only one WorkerBudget may own a worker reservation")
            live["worker_budget_claimed"] = True
            supervisor._put(db, live)
        self._worker_pid = os.getpid()
        self._finished = False
        install_worker_limits(job)

    def report_actual(self, *, final=False):
        if os.getpid() != self._worker_pid:
            raise RuntimeError("Only the proved worker leader may charge/report; no forked budget copies")
        valid_counts(self.actual, self.job["quota"])
        with self.supervisor.db() as db:
            live = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (self.job["id"],)).fetchone()[0])
            if live["state"] != "running" or live.get("actual_complete"):
                raise RuntimeError("Worker counters already closed or job stopped")
            if live.get("watchdog_stop") or db.execute("SELECT value FROM metadata WHERE key='halt'").fetchone():
                raise RuntimeError("Account/watchdog stopped before worker progress report")
            if any(self.actual[k] < live.get("actual", {}).get(k, 0) for k in COUNTERS):
                raise RuntimeError("Consumed counters never refund")
            live.update(actual=dict(self.actual), actual_complete=final)
            self.supervisor._put(db, live)
        self._finished = final
        # A rapid symbolic/offline loop must yield a small gap to queued readers
        # and watchdogs instead of immediately reacquiring the writer lock.
        time.sleep(.005)

    def charge(self, counter, amount=1):
        if os.getpid() != self._worker_pid:
            raise RuntimeError("Only the proved worker leader may charge/report; no forked budget copies")
        if self._finished:
            raise RuntimeError("Worker counters already finalized")
        if self.supervisor.rules.get("unit_test_only") and counter in ("episodes", "native_intervals", "optimizer_updates"):
            raise RuntimeError("Synthetic accounts cannot perform expensive/native work")
        previous = self.actual.get(counter, 0)
        super().charge(counter, amount)
        # Each RAM precharge still precedes work and cannot exceed the globally
        # reserved per-job quota. Progress is telemetry, NOT refundable usage:
        # report the first charged call, each batch boundary, every episode and
        # exact finish. A killed/unsealed worker still consumes its FULL quotas.
        batch = PROGRESS_BATCH.get(counter)
        if amount and (counter == "episodes" or batch and (previous == 0 or self.actual[counter] // batch > previous // batch)):
            self.report_actual()
            # The bounded durable report itself consumed runtime; do not start
            # work on a precharge whose deadline expired while waiting for it.
            super().charge(counter, 0)

    def finish(self):
        """Seal ALL actual counters after final work, including handled failures."""
        self.report_actual(final=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args()
    Supervisor(args.directory, args.authorization).watch(args.watch)
