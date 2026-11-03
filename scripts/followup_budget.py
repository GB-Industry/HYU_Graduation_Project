"""Separately authorized Macro 2 account; no native work is launched by this module.

Trusted-local contract, not a sandbox: the runner commits source inventories and
uses one single-thread launcher per job. Workers install limits before importing
application code, never expand affinity, and never write through native/untracked
I/O or launch unsupervised helpers. File envelopes reserve worst-case storage;
the watchdog is a fail-closed backstop, not an instantaneous filesystem quota.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import resource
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

    @contextmanager
    def db(self):
        access = _WORKER_LIMITS[2] if _WORKER_LIMITS and self.directory == _WORKER_LIMITS[1] else None
        if access is not None:
            access[0] += 1
        try:
            with super().db() as db:
                yield db
        finally:
            if access is not None:
                access[0] -= 1

    def _status(self, db):
        status = super()._status(db)
        jobs = status["jobs"]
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
        if job["state"] in FINAL and "charged_counts" not in job:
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
                details["reason"] = details.get("reason") or "Runtime/artifact reservation overrun or unknown exposure"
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

    def _graphics(self):
        used, capacity = graphics_usage()
        if used > self.rules["gpu_vram_bytes"] or capacity - used < self.rules["gpu_capacity_reserve_bytes"]:
            raise RuntimeError("Total-device graphics VRAM/capacity reserve hard limit")
        return used

    def watcher_command(self, identity):
        return [sys.executable, "-B", str(Path(__file__).resolve()), "--watch", identity,
            "--directory", str(self.directory), "--authorization", str(self.authorization)]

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
        seen, applications, rss = set(), set(), 0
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
                        applications.add(process.pid)
                except psutil.NoSuchProcess:
                    pass
            if len(applications) > self.rules["max_workers"]:
                raise RuntimeError("Aggregate application-worker hard limit including descendants")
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
                elif base.clock() - job["started_clock"] >= job["runtime_cap_s"] - 2.:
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
                with self.db() as db:
                    current = next(j for j in self._jobs(db) if j["id"] == identity)
                    if current["state"] in FINAL:
                        return
                    current.update(watchdog_ready=True, watchdog_pid=os.getpid(), watchdog_start=base.process_start(os.getpid()),
                        peak_total_rss_bytes=max(rss, current.get("peak_total_rss_bytes", 0)),
                        peak_device_vram_bytes=max(vram, current.get("peak_device_vram_bytes", 0)))
                    if reason:
                        current.update(watchdog_stop=reason, hard_limit=hard)
                        if hard:
                            db.execute("INSERT OR REPLACE INTO metadata VALUES('halt',?)", (reason,))
                    self._put(db, current)
                if reason:
                    clean = self.cleanup(job)
                    if hard:
                        self.stop_owned_groups()
                    if not base.alive(job["owner_pid"], job["owner_start"]):
                        self.close(identity, "failed", verified_end=clean, details=dict(reason=reason, hard_limit=hard))
                    return
                time.sleep(.05)
        except Exception as exc:
            reason = "Resource accounting unavailable; fail closed: " + str(exc)
            try:
                with self.db() as db:
                    current = next(j for j in self._jobs(db) if j["id"] == identity)
                    current.update(watchdog_stop=reason, hard_limit=True)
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
            live = next(j for j in supervisor._jobs(db) if j["id"] == job["id"])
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
            live = next(j for j in self.supervisor._jobs(db) if j["id"] == self.job["id"])
            if live["state"] != "running" or live.get("actual_complete"):
                raise RuntimeError("Worker counters already closed or job stopped")
            if any(self.actual[k] < live.get("actual", {}).get(k, 0) for k in COUNTERS):
                raise RuntimeError("Consumed counters never refund")
            live.update(actual=dict(self.actual), actual_complete=final)
            self.supervisor._put(db, live)
        self._finished = final

    def charge(self, counter, amount=1):
        if os.getpid() != self._worker_pid:
            raise RuntimeError("Only the proved worker leader may charge/report; no forked budget copies")
        if self._finished:
            raise RuntimeError("Worker counters already finalized")
        if self.supervisor.rules.get("unit_test_only") and counter in ("episodes", "native_intervals", "optimizer_updates"):
            raise RuntimeError("Synthetic accounts cannot perform expensive/native work")
        super().charge(counter, amount)
        if counter in ("episodes", "optimizer_updates"):
            self.report_actual()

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
