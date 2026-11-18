#!/usr/bin/env python3
"""Independent local Research Mode: bounded jobs, recoverable failures, real limits.

No historical Supervisor is constructed. Compiler descendants are resource-
accounted, not admitted by process counts or exact command allowlists.
"""
import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import research_monitor as monitor
from scripts import contact_task_campaign as contract
from scripts import stage1_campaign as archive

AUTH_ID = "macro2-research-mode-v1"
AUTH = ROOT / "configs/macro2_research_mode_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-research-mode-v1"
SCRIPT = Path(__file__).resolve()
RUNTIME, NATIVE = archive.RUNTIME, archive.NATIVE
ZERO = dict.fromkeys(("episodes", "evaluation", "teacher", "policy_decisions", "native_intervals", "optimizer_updates"), 0)
FINAL = {"succeeded", "failed", "cancelled"}
POLICY = dict(schema="research_local_v1", aggregate_runtime_s=172800, max_workers=1,
    max_gpu_training_workers=1, child_process_cap=None, exact_tool_argv_allowlist=False,
    aggregate_cpu_tree_rss_bytes=8 * 1024**3, system_available_reserve_bytes=8 * 1024**3,
    gpu_vram_bytes=5 * 1024**3, gpu_capacity_reserve_bytes=1024**3, max_gpu_temperature_c=83,
    supervision_grace_s=12, startup_s=30, cleanup_reserve_s=15, cleanup_timeout_s=10,
    max_attempts_per_unchanged_request=3, per_job_runtime_s=10800,
    native_per_job_runtime_s=1800, max_nworld=32, max_updates=8192, max_horizon=128, max_decisions=4000)


class JobFailure(RuntimeError):
    """Recoverable: clean the affected job, retain evidence, allow a causal fix."""


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


class Supervisor:
    authorization_id = AUTH_ID
    worker_module = "scripts.contact_task_worker"
    canonical_authorization = AUTH
    canonical_directory = RUNS
    worker_script = SCRIPT
    policy = POLICY

    def __init__(self, directory=None, authorization=None):
        self.directory = Path(self.canonical_directory if directory is None else directory).absolute()
        self.authorization = Path(self.canonical_authorization if authorization is None else authorization).absolute()
        self.rules = monitor.read_json(self.authorization)
        self._authorization_sha256 = sha(self.authorization)
        if (self.directory != self.directory.resolve() or self.authorization != self.authorization.resolve()
                or self.rules.get("authorization_id") != self.authorization_id or self.rules.get("worker_module") != self.worker_module
                or self.rules.get("approval", {}).get("approved") is not True):
            raise ValueError("Require independent canonical Research Mode authority")
        for key, value in self.policy.items():
            if key not in self.rules or type(self.rules[key]) is not type(value) or self.rules[key] != value:
                raise ValueError("Frozen Research Mode policy mismatch: " + key)
        if (self.rules.get("quota_contract") != contract.QUOTA_CONTRACT
                or type(self.rules.get("quota_version")) is not int or self.rules["quota_version"] != 1
                or self.rules.get("quota_formula") != contract.QUOTA_FORMULA):
            raise ValueError("Require unchanged explicit task quota V1")
        if not self.rules.get("unit_test_only") and (self.directory != self.canonical_directory or self.authorization != self.canonical_authorization):
            raise ValueError("One canonical fresh research account")
        self._normalizer = object.__new__(contract.Supervisor)
        self._normalizer.rules = self.rules
        self._history_cache = {}
        self._review_cache = None

    @contextmanager
    def db(self):
        self.directory.mkdir(mode=0o700, exist_ok=True)
        db = sqlite3.connect(self.directory / "ledger.sqlite3", timeout=3)
        try:
            db.execute("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            recorded = db.execute("SELECT value FROM metadata WHERE key='authorization_sha256'").fetchone()
            if recorded is not None and recorded[0] != self._authorization_sha256:
                raise archive.HardViolation("Research ledger authorization changed")
            db.execute("INSERT OR IGNORE INTO metadata VALUES('authorization_sha256',?)", (self._authorization_sha256,))
            db.commit()
            yield db
            db.commit()
        finally:
            db.close()

    def _put(self, job):
        with self.db() as db:
            db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?)", (job["id"], json.dumps(job)))

    def get(self, identity):
        with self.db() as db:
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()
        if row is None:
            raise ValueError("Unknown same-account research producer")
        job = json.loads(row[0])
        if job["id"] != identity or job["output"] != str(self.directory / identity):
            raise archive.HardViolation("Research job identity corruption")
        return job

    def status(self):
        with self.db() as db:
            rows = db.execute("SELECT payload FROM jobs ORDER BY rowid").fetchall()
        jobs = [json.loads(row[0]) for row in rows]
        reason = self.halt_reason()
        charged = sum(j.get("charged_runtime_s", 0.) for j in jobs)
        reserved = sum(j["runtime_cap_s"] for j in jobs if j["state"] not in FINAL)
        return dict(jobs=jobs, halt_reason=reason, charged_runtime_s=charged,
            remaining_unreserved_runtime_s=max(0., self.rules["aggregate_runtime_s"] - charged - reserved))

    def record_hard_stop(self, identity, error):
        path = self.directory / "STOP.json"
        if path.exists() and self.halt_reason() is None:
            events = self.directory / "hard-events"
            events.mkdir(exist_ok=True)
            path = events / (uuid.uuid4().hex + ".json")
        if not path.exists():
            archive.write_json(path, dict(schema="research_hard_stop_v1", job=identity,
                reason=str(error), at_utc=time.time()), readonly=True)

    def halt_reason(self):
        """Genuine hard events stay sticky; one reviewed lifecycle defect is additive.

        This is not a historical-account recovery API. The original incident,
        failed receipt and conservative charge are never rewritten or reused.
        """
        events = sorted((self.directory / "hard-events").glob("*.json"))
        if events:
            return monitor.read_json(events[0])["reason"]
        stop = self.directory / "STOP.json"
        if not stop.exists():
            return None
        original = monitor.read_json(stop)
        review_path = self.directory / "cleanup-incident-review.json"
        if not review_path.exists():
            return original["reason"]
        stamp = (sha(stop), sha(review_path))
        if self._review_cache == stamp:
            return None
        review = monitor.read_json(review_path)
        job = self.get(original["job"])
        directory = Path(job["output"])
        # A resource/worker-integrity event, nonzero exit, changed receipt, or
        # unresolved owned lifetime can never use this ordinary-defect path.
        valid = (original["reason"] == "Job failed; owned-process cleanup could not be verified"
            and review.get("classification") == "recoverable_supervisor_verification_defect"
            and review.get("incident_sha256") == stamp[0] and review.get("authorization_sha256") == self._authorization_sha256
            and review.get("job") == job["id"] and job["details"].get("returncode") == 0
            and job["state"] == "failed" and job["charged_runtime_s"] == review.get("unchanged_charged_runtime_s")
            and not (directory / "hard_event.json").exists()
            and sha(directory / "supervisor.json") == review.get("terminal_receipt_sha256")
            and sha(directory / "result.json") == review.get("result_sha256") == job["details"]["files"].get("result.json"))
        result = monitor.read_json(directory / "result.json")
        valid &= result.get("complete") is True and result.get("actual_resources") == job.get("actual_resources")
        peaks = monitor.read_json(directory / "resource-peaks.json")
        valid &= (peaks["rss_bytes"] <= self.rules["aggregate_cpu_tree_rss_bytes"]
            and peaks["device_used_bytes"] <= self.rules["gpu_vram_bytes"]
            and peaks["temperature_c"] < self.rules["max_gpu_temperature_c"]
            and peaks["minimum_available_bytes"] >= self.rules["system_available_reserve_bytes"])
        for name, digest in job["details"]["files"].items():
            valid &= sha(directory / name) == digest
        lease = monitor.read_json(directory / "resource.json")
        job["_known"] = {str(r["pid"]): r["process_start"] for r in lease["processes"] if r["role"] == "member"}
        job["_aux"] = {str(r["pid"]): r["process_start"] for r in lease["processes"] if r["role"] == "aux"}
        census = monitor.snapshot(job)
        valid &= census["ownership_complete"] and not any(r["role"] in ("member", "aux") for r in census["processes"])
        if not valid:
            return original["reason"]
        self._review_cache = stamp
        return None

    def review_cleanup_failure(self, identity):
        """Append current Research incident adjudication; never edit a STOP/receipt."""
        stop = self.directory / "STOP.json"
        original = monitor.read_json(stop)
        if (original["job"] != identity or original["reason"] != "Job failed; owned-process cleanup could not be verified"
                or list((self.directory / "hard-events").glob("*.json"))):
            raise ValueError("Not an eligible current Research lifecycle-verification incident")
        job = self.get(identity)
        directory = Path(job["output"])
        if job["details"].get("returncode") != 0 or (directory / "hard_event.json").exists():
            raise ValueError("A genuine recorded resource/integrity event cannot be reviewed away")
        resource = monitor.read_json(directory / "resource.json")
        job["_known"] = {str(r["pid"]): r["process_start"] for r in resource["processes"] if r["role"] == "member"}
        job["_aux"] = {str(r["pid"]): r["process_start"] for r in resource["processes"] if r["role"] == "aux"}
        census = monitor.snapshot(job)
        if not census["ownership_complete"] or any(r["role"] in ("member", "aux") for r in census["processes"]):
            raise ValueError("Owned execution remains unresolved")
        review = dict(schema="research_cleanup_review_v1", classification="recoverable_supervisor_verification_defect",
            authorization_sha256=self._authorization_sha256, incident_sha256=sha(stop), job=identity,
            terminal_receipt_sha256=sha(directory / "supervisor.json"), result_sha256=sha(directory / "result.json"),
            unchanged_charged_runtime_s=job["charged_runtime_s"], census=census, at_utc=time.time(),
            repair_sources={name: sha(ROOT / "scripts" / name) for name in ("research_monitor.py", "research_campaign.py")},
            evidence="CPU reproduction: exiting protected guardian diagnostic metadata was incorrectly used for worker containment. "
                "Cleanup now retries ownership gaps and verifies after guardian shutdown. Original internal failing census was not "
                "recorded, so its exact cause remains unresolved. Complete immutable result, normal exit, fresh empty owned census, "
                "no recorded hard resource/integrity event, and bounded sampled resources support recoverable current-incident adjudication. "
                "Original STOP, failed job, conservative charge and every historical account remain unchanged.")
        path = self.directory / "cleanup-incident-review.json"
        archive.write_json(path, review, readonly=True)
        if self.halt_reason() is not None:
            raise ValueError("Reviewed evidence did not establish safe Research continuation")
        return review

    def validate_config(self, config):
        probe = config.get("operation") == "runtime_probe"
        nominal = config.get("phase") == "research_nominal"
        inherited = config | ({"phase": "anchor"} if nominal else {})
        c = self._normalizer.validate_config(inherited | ({"operation": "train", "mode": "gpu_train"} if probe else {}))
        if nominal:
            c["phase"] = "research_nominal"
            if c["operation"] == "author" and (not c.get("bank_job") or c["updates"] != 0 or c["decisions"] != 0):
                raise ValueError("Nominal derivation requires an explicit parent and zero updates/decisions")
        if probe:
            if c["updates"] != 1 or c["horizon"] != 64 or c["nworld"] > 8:
                raise ValueError("Production readiness uses exactly one H64 cycle and <=8 worlds")
            c["operation"] = "runtime_probe"
        return c

    def quota(self, c):
        return contract.Supervisor.quota(self, c)

    def verify_history(self, *, full=False):
        for name, digest in self.rules["old_account_sha256"].items():
            path = Path(name)
            info = archive.checked(path)
            stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            if full or self._history_cache.get(name) != stamp:
                if sha(path) != digest:
                    raise archive.HardViolation("Historical evidence changed: " + name)
                self._history_cache[name] = stamp

    def integrity(self, job):
        if sha(self.authorization) != self._authorization_sha256:
            raise archive.HardViolation("Research authorization changed")
        live = self.get(job["id"])
        keys = ("id", "config", "quota", "sources", "output", "fingerprint", "authorization_sha256")
        if any(live.get(k) != job.get(k) for k in keys):
            raise archive.HardViolation("Research reservation/input identity changed")
        request = monitor.read_json(Path(job["output"]) / "request.json")
        if any(request.get(k) != job.get(k) for k in keys):
            raise archive.HardViolation("Research immutable request changed")
        bundle = monitor.read_json(Path(job["output"]) / "sourcezip.json")
        if bundle.get("sources") != job["sources"] or bundle.get("sha256") != sha(Path(job["output"]) / "source.zip"):
            raise archive.HardViolation("Research captured source archive changed")
        if job["sources"] != archive.source_inventory():
            raise JobFailure("Source drift during job; preserve captured epoch and rerun after consolidation")
        if (Path(job["output"]) / "supervisor.json").exists():
            raise archive.HardViolation("Worker precreated terminal receipt")

    def phase(self, job, name):
        monitor.atomic_json(Path(job["output"]) / "phase.json", dict(name=name, at_clock=monitor.clock(), pid=os.getpid()))

    def reserve(self, config, runtime_cap_s):
        c = self.validate_config(config)
        maximum = self.rules["native_per_job_runtime_s"] if c["mode"] == "native_qual" else self.rules["per_job_runtime_s"]
        if type(runtime_cap_s) not in (int, float) or not 30 <= runtime_cap_s <= maximum:
            raise ValueError("Invalid research runtime cap")
        self.verify_history()
        halted = self.halt_reason()
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            jobs = [json.loads(p) for p, in db.execute("SELECT payload FROM jobs")]
            if halted or (self.directory / "CLOSED.json").exists():
                raise RuntimeError("Research account stopped/closed")
            if any(j["state"] not in FINAL for j in jobs):
                raise RuntimeError("One active research worker; helpers are not workers")
            if sum(j.get("charged_runtime_s", 0.) for j in jobs) + runtime_cap_s > self.rules["aggregate_runtime_s"]:
                raise JobFailure("Aggregate active runtime exhausted")
            sources = archive.source_inventory()
            fingerprint = hashlib.sha256(json.dumps(dict(config=c, sources=sources), sort_keys=True).encode()).hexdigest()
            if sum(j["fingerprint"] == fingerprint and j["state"] == "failed" for j in jobs) >= 3:
                raise JobFailure("Three unchanged failed attempts; make a causal fix before retrying")
            identity = uuid.uuid4().hex
            job = dict(id=identity, state="reserved", config=c, quota=self.quota(c), sources=sources,
                fingerprint=fingerprint, output=str(self.directory / identity), authorization_sha256=self._authorization_sha256,
                runtime_cap_s=float(runtime_cap_s), charged_runtime_s=0., boot_id=boot(), reserved_at_utc=time.time())
            db.execute("INSERT INTO jobs VALUES(?,?)", (identity, json.dumps(job)))
        output = Path(job["output"])
        try:
            output.mkdir(mode=0o700)
            archive.write_json(output / "request.json", job, readonly=True)
            with zipfile.ZipFile(output / "source.zip", "x", compression=zipfile.ZIP_DEFLATED) as bundle:
                for name, digest in sources.items():
                    path = ROOT / name
                    if sha(path) != digest:
                        raise JobFailure("Source changed during capture")
                    bundle.write(path, name)
            archive.write_json(output / "sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=sources,
                sha256=sha(output / "source.zip")), readonly=True)
        except Exception as exc:
            job.update(state="failed", details=dict(failure_category="recoverable_capture_failure", reason=str(exc)),
                ended_at_utc=time.time(), actual_resources=ZERO.copy())
            self._put(job)
            raise JobFailure("Research source capture failed safely: " + str(exc)) from exc
        return job

    def execute(self, identity):
        job = self.get(identity)
        if job["state"] != "reserved":
            raise ValueError("Research job cannot launch twice")
        output = Path(job["output"])
        python = NATIVE if job["config"]["mode"] in ("native_qual", "video_export") else RUNTIME
        env = dict(os.environ, **{monitor.TOKEN: identity}, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
        worker = guardian = None
        hard, reason, returncode, clean = False, None, None, False
        try:
            self.integrity(job)
            job["temp_dir"] = tempfile.mkdtemp(prefix="m2-", dir="/tmp/opencode")
            self._put(job)
            with (output / "worker.log").open("x") as log:
                worker = subprocess.Popen([str(python), "-B", str(self.worker_script), "--worker", str(output / "request.json")],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                job.update(state="running", pid=worker.pid, process_start=monitor.process_start(worker.pid),
                    owner_pid=os.getpid(), owner_start=monitor.process_start(os.getpid()))
                job["started_clock"] = job["process_start"]
                self._put(job)
                monitor.atomic_json(output / "owned.json", job)
                guard_env = dict(env)
                guard_env.pop(monitor.TOKEN, None)
                guardian = subprocess.Popen([str(RUNTIME), "-B", str(self.worker_script), "--watch", str(output / "owned.json")],
                    cwd=ROOT, env=guard_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                job.update(guardian_pid=guardian.pid, guardian_start=monitor.process_start(guardian.pid))
                self._put(job)
                monitor.atomic_json(output / "owned.json", job)
                while worker.poll() is None:
                    if (output / "hard_event.json").exists():
                        raise archive.HardViolation(monitor.read_json(output / "hard_event.json")["reason"])
                    if guardian.poll() is not None:
                        raise JobFailure("Guardian exited; clean and retry the affected job")
                    try:
                        lease = monitor.read_json(output / "resource.json")
                    except FileNotFoundError:
                        if monitor.clock() - job["started_clock"] > self.rules["startup_s"]:
                            raise JobFailure("Resource monitor startup timeout")
                    else:
                        if monitor.clock() - lease["at_clock"] > self.rules["supervision_grace_s"]:
                            raise archive.HardViolation("Reliable resource supervision lost beyond recovery window")
                    if monitor.clock() - job["started_clock"] > job["runtime_cap_s"] - 15:
                        raise JobFailure("Job deadline; retain checkpoints and roll over")
                    time.sleep(.1)
                returncode = worker.returncode
                if (output / "hard_event.json").exists():
                    raise archive.HardViolation(monitor.read_json(output / "hard_event.json")["reason"])
                if returncode:
                    reason = "Recoverable worker exit " + str(returncode)
        except archive.HardViolation as exc:
            hard, reason = True, str(exc)
        except Exception as exc:
            reason = type(exc).__name__ + ": " + str(exc)
        finally:
            cleanup_end = monitor.clock() + self.rules["cleanup_timeout_s"]
            if worker is not None:
                if worker.poll() is None:
                    monitor.cleanup(job, timeout_s=max(.1, cleanup_end-monitor.clock()))
                try:
                    worker.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    clean = False
            if guardian is not None:
                (output / "stop-monitor").touch()
                try:
                    guardian.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    guardian.kill()
                    guardian.wait(timeout=2)
            if worker is not None:
                clean = monitor.cleanup(job, timeout_s=max(.1, cleanup_end-monitor.clock()))
            if worker is None:
                clean = True
        if (output / "hard_event.json").exists():
            hard, reason = True, monitor.read_json(output / "hard_event.json")["reason"]
        if not clean:
            hard, reason = True, (reason or "Job failed") + "; owned-process cleanup could not be verified"
        if hard:
            self.record_hard_stop(identity, reason)
        elapsed = max(0., monitor.clock() - job.get("started_clock", monitor.clock()))
        result_path = output / "result.json"
        result = monitor.read_json(result_path) if result_path.exists() else None
        succeeded = not hard and returncode == 0 and result is not None and result.get("complete") is True
        actual = result.get("actual_resources") if result else None
        if actual is None and (output / "failure.json").exists():
            actual = monitor.read_json(output / "failure.json").get("actual_resources")
        if worker is None:
            actual = ZERO.copy()
        if actual is not None and (set(actual) != set(ZERO) or any(type(v) is not int or not 0 <= v <= job["quota"][k] for k, v in actual.items())):
            self.record_hard_stop(identity, "Confirmed research counter corruption")
            hard, succeeded, reason = True, False, "Confirmed research counter corruption"
        files = {}
        for path in output.rglob("*"):
            if any(part in ("warp-cache", "jax-cache", "compiler-tmp") for part in path.relative_to(output).parts):
                continue  # Runtime caches are diagnostic data, not scientific input seals.
            if path.is_file():
                archive.checked(path)
                files[str(path.relative_to(output))] = sha(path)
        details = dict(files=files, actual_resources=actual, failure_category="hard_stop" if hard else
            "recoverable_job_failure" if not succeeded else None, reason=reason, returncode=returncode,
            cleanup_verified=clean, hard_limit=hard)
        job.update(state="succeeded" if succeeded else "failed", charged_runtime_s=elapsed if clean else max(elapsed, job["runtime_cap_s"]),
            ended_at_utc=time.time(), details=details, actual_resources=actual)
        self._put(job)
        archive.write_json(output / "supervisor.json", job, readonly=True)
        print(json.dumps(dict(job=identity, state=job["state"], hard_limit=hard,
            status=result.get("status") if result else None, checkpoint=result.get("final_checkpoint") if result else None)), flush=True)
        return job

    def recover(self):
        """Only this fresh account: verified cleanup permits a corrected new job."""
        status = self.status()
        if status["halt_reason"]:
            raise RuntimeError("Research hard STOP is permanent")
        for job in status["jobs"]:
            if job["state"] in FINAL:
                continue
            if job.get("owner_pid") and monitor.alive(job["owner_pid"], job["owner_start"]):
                raise JobFailure("A live launcher still owns the research job")
            if not job.get("pid"):
                candidates = [r for p in Path("/proc").iterdir() if p.name.isdigit()
                    and (r := monitor._record(int(p.name))) is not None and r["token"] == job["id"]]
                if candidates:
                    leader = next((r for r in candidates if r["pid"] == r["pgid"] == r["sid"]), None)
                    if leader is None:
                        self.record_hard_stop(job["id"], "Unrecoverable worker ownership after launcher loss")
                        raise archive.HardViolation("Worker ownership could not be recovered")
                    job.update(pid=leader["pid"], process_start=leader["process_start"], started_clock=leader["process_start"])
            clean = not job.get("pid") or monitor.cleanup(job, timeout_s=self.rules["cleanup_timeout_s"])
            if not clean:
                self.record_hard_stop(job["id"], "Research orphan cleanup could not be verified")
            charged = max(0., monitor.clock() - job["started_clock"]) if clean and job.get("started_clock") else \
                0. if clean and job["state"] == "reserved" and not job.get("pid") else job["runtime_cap_s"]
            job.update(state="failed", charged_runtime_s=charged, ended_at_utc=time.time(),
                details=dict(failure_category="recoverable_launcher_lost" if clean else "hard_stop", cleanup_verified=clean,
                    actual_resources=None, counter_bounds=dict(lower=None, upper=job["quota"])))
            self._put(job)
            if not clean:
                raise archive.HardViolation("Research cleanup unresolved")
        return self.status()


class WorkerBudget:
    def __init__(self, job, supervisor):
        self.job, self.supervisor, self.actual = job, supervisor, ZERO.copy()
        self.native_guard_installed = False
        self._started_clock = 0.
        self._last_progress = 0.
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)
        deadline = monitor.clock() + supervisor.rules["startup_s"]
        while True:
            live = supervisor.get(job["id"])
            if live.get("pid") == os.getpid() and live.get("guardian_pid"):
                if os.getppid() != live["owner_pid"] or not monitor.alive(live["owner_pid"], live["owner_start"]):
                    raise JobFailure("Research launcher ownership lost")
                self.live = live
                self._started_clock = live["started_clock"]
                ctypes.CDLL(None).prctl(0x59616D61, live["guardian_pid"], 0, 0, 0)
                monitor.atomic_json(Path(job["output"]) / "trace-permission.json",
                    {k: live[k] for k in ("pid", "process_start", "guardian_pid")})
                try:
                    lease = monitor.read_json(Path(job["output"]) / "resource.json")
                    if lease["guardian_ready"] and monitor.clock() - lease["at_clock"] < 12:
                        break
                except FileNotFoundError:
                    pass
            if monitor.clock() > deadline:
                raise JobFailure("Research worker monitor startup timeout")
            time.sleep(.05)
        supervisor.integrity(job)
        self.check()

    def check(self):
        output = Path(self.job["output"])
        if (output / "hard_event.json").exists() or self.supervisor.halt_reason():
            raise archive.HardViolation("Research safety/integrity STOP")
        if not monitor.alive(self.live["owner_pid"], self.live["owner_start"]):
            raise JobFailure("Launcher lost")
        lease = monitor.read_json(output / "resource.json")
        if monitor.clock() - lease["at_clock"] > 12:
            raise archive.HardViolation("Resource supervision unavailable beyond 12-second recovery window")
        if monitor.clock() - self._started_clock > self.job["runtime_cap_s"] - 15:
            raise JobFailure("Cooperative job rollover deadline")

    def charge(self, counter, amount=1):
        self.check()
        if counter not in self.actual or type(amount) is not int or amount < 0:
            raise JobFailure("Invalid requested resource charge")
        if self.actual[counter] + amount > self.job["quota"][counter]:
            raise JobFailure("Prevented job quota overrun; revise experiment before retry")
        self.actual[counter] += amount
        if monitor.clock() - self._last_progress > 1:
            monitor.atomic_json(Path(self.job["output"]) / "progress.json", dict(actual_resources=self.actual, at_clock=monitor.clock()))
            self._last_progress = monitor.clock()

    @contextmanager
    def native_guard(self):
        if not self.native_guard_installed or self.job["config"]["mode"] != "native_qual":
            raise archive.HardViolation("Unmetered Native integration requested")
        yield self


def nominal_source(c, supervisor):
    """Exact restricted derivative, never a new pose or a parent qualification."""
    from copy import deepcopy
    from scripts import contact_task_worker as w
    if not w._research_authority(supervisor) or c.get("phase") != "research_nominal":
        raise ValueError("Nominal source scope requires actual Research authority and phase")
    parent = w._producer(supervisor, c.get("bank_job"), ("pose_opt",), ("bank.json", "model.xml"))
    bank = w._read(Path(parent["output"]) / "bank.json")
    w._bank_identity(bank, c)
    if (parent["config"].get("operation") != "author" or parent["config"].get("phase") == "research_nominal"
            or "research_scope" in bank or "edge_probe" in bank
            or bank["layout"]["partition"] != "train" or len(bank["starts"]) != 3
            or {(s["family"], s["split"]) for s in bank["starts"]} !=
                {("nominal", "train"), ("offset", "train"), ("heldout", "heldout")}
            or bank.get("authoring", {}).get("complete") is not True
            or parent["details"]["files"]["model.xml"] != bank["model_xml_sha256"]):
        raise ValueError("Require a complete sealed original train author, not a filtered/relabeled bank")
    entries = [dict(index=i, start=deepcopy(s), sha256=w._digest(s)) for i, s in enumerate(bank["starts"])]
    selected = next(row for row in entries if row["start"]["family"] == "nominal")
    scope = dict(schema="research_nominal_source_scope_v1", phase="research_nominal",
        parent_job=parent["id"], parent_bank_sha256=parent["details"]["files"]["bank.json"],
        selected=selected, excluded=[row for row in entries if row is not selected],
        whole_family_qualified=False, scope="nominal_train_only_not_parent_family")
    derived = deepcopy(bank)
    derived.update(starts=[deepcopy(selected["start"])], research_scope=scope,
        authoring=dict(complete=False, restricted_derivation_complete=True, optimizer_calls=0,
            admitted_starts=1, scope=scope["scope"]))
    w._bank_identity(derived, c)
    return derived


def authenticate_nominal(c, bank, producer, supervisor):
    from scripts import contact_task_worker as w
    if not w._research_authority(supervisor) or c.get("phase") != "research_nominal":
        raise ValueError("Restricted banks require actual Research authority and phase")
    author = producer if producer["config"]["mode"] == "pose_opt" else w._producer(
        supervisor, producer["config"].get("bank_job"), ("pose_opt",))
    ac = author["config"]
    if (ac.get("operation") != "author" or ac.get("phase") != "research_nominal"
            or ac.get("updates") != 0 or ac.get("decisions") != 0
            or producer["config"].get("phase") != "research_nominal"):
        raise ValueError("Require a sealed restricted author derivation")
    w._producer(supervisor, author["id"], ("pose_opt",), ("bank.json", "source-scope.json", "model.xml"))
    expected = nominal_source(ac, supervisor)
    allowed = {"task_qualification", "training_gate", "physical_signature_sha256"} if producer["config"]["mode"] == "gpu_validate" else set()
    if (w._digest(w._read(Path(author["output"]) / "bank.json")) != w._digest(expected)
            or w._digest(w._read(Path(author["output"]) / "source-scope.json")) != w._digest(expected["research_scope"])
            or author["details"]["files"]["model.xml"] != expected["model_xml_sha256"]
            or w._digest({key: value for key, value in bank.items() if key not in allowed}) != w._digest(expected)):
        raise ValueError("Restricted source manifest or exact parent physical fields changed")


def derive_nominal(c, budget, output, supervisor):
    from scripts import contact_task_worker as w
    w._run_guard(c, budget, output, supervisor)
    if c["operation"] != "author" or c["mode"] != "pose_opt" or c["updates"] != 0 or c["decisions"] != 0:
        raise ValueError("Restricted derivation is a zero-optimizer author operation")
    bank = nominal_source(c, supervisor)
    w._write(output / "bank.json", bank)
    w._write(output / "source-scope.json", bank["research_scope"])
    with (output / "model.xml").open("x") as stream:
        stream.write(bank["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True, status="RESTRICTED_SOURCE_DERIVED", research_scope=bank["research_scope"],
        authoring=bank["authoring"], training_gate=False, physical_validated=False, RL_transitions=0, optimizer_updates=0)


def runtime_probe(c, budget, output, supervisor):
    """Production kernels, not task competence or an admissible trained policy."""
    from scripts import contact_task_worker as w
    supervisor.phase(budget.job, "cold_GPU_initialization_and_compile")
    bank = w.load_bank(c, supervisor)
    tasks, _ = w._spec(c, bank)
    b = w._device()
    env = b.Env(nworld=c["nworld"], bank=bank, tasks=tasks, split="all", horizon_s=12.,
        seed=c["seed"], controller="task_space", decimation=10, train_only=False)
    contracts = w.binding(env)
    cfg = b.g.PPOConfig(**w._ppo_profile(9))
    if c["checkpoint_job"] is not None:
        parent = supervisor.get(c["checkpoint_job"])
        if (supervisor.authorization_id == "macro2-research-mode-v2"
                and parent["config"].get("operation") == "import_checkpoint"):
            from scripts.research_import import imported_checkpoint
            path, _ = imported_checkpoint(c, supervisor, contracts, purpose="runtime_probe")
        else:
            parent = w._producer(supervisor, c["checkpoint_job"], ("gpu_train",),
                (c["checkpoint"] + "/manifest.json", c["checkpoint"] + "/state.npz"))
            if parent["config"]["operation"] != "runtime_probe":
                raise ValueError("Readiness restores only an authenticated readiness checkpoint")
            path = Path(parent["output"]) / c["checkpoint"]
        learner, restored, _ = b.g.load_checkpoint(path, expected_contracts=contracts)
        if restored != cfg:
            raise ValueError("Readiness checkpoint config mismatch")
    else:
        learner = b.g.init_learner(636, seed=c["seed"], config=cfg)
    initial = env.reset()
    action = b.g.infer(learner, initial.obs, config=cfg)
    b.jax.block_until_ready(action)
    carrier = w._TrainingCarrier(b, env)
    budget.charge("policy_decisions", c["nworld"] * 64)
    state, learner, metrics = b.g.train(carrier, initial, updates=1, horizon=64,
        budget=budget, learner=learner, config=cfg)
    b.jax.block_until_ready(learner)
    inferred = b.g.infer(learner, state.obs, config=cfg)
    b.jax.block_until_ready(inferred)
    name = f"checkpoint-{int(learner.rollouts):010d}"
    b.g.save_checkpoint(output / name, learner, config=cfg, contracts=contracts,
        curriculum=dict(teacher_free=True, stage="research_runtime_readiness", jobs=[budget.job["id"]]),
        external_cost_totals=budget.actual)
    values = {k: w.np.asarray(v).tolist() if v is not None else None for k, v in metrics.items()}
    w._write(output / "readiness.json", dict(metrics=values, contracts=contracts, task_rows=env.metric_summary(state),
        checkpoint_restored=c["checkpoint_job"] is not None, actor_calls=2, task_policy_qualified=False))
    return dict(complete=True, status="RUNTIME_PROBE_FINISHED", final_checkpoint=name,
        RL_transitions=int(metrics["environment_transitions"]), optimizer_attempts=int(metrics["optimizer_attempted"]),
        optimizer_accepted=int(metrics["optimizer_accepted"]), BC_attempts=0, task_policy_qualified=False)


def dispatch(request):
    supervisor = Supervisor()
    job = monitor.read_json(request)
    budget = None
    output = Path(job["output"])
    try:
        if output != supervisor.directory / job["id"] or Path(request) != output / "request.json":
            raise archive.HardViolation("Research worker request path corruption")
        budget = WorkerBudget(job, supervisor)
        gpu = job["config"]["mode"] in ("gpu_validate", "gpu_eval", "gpu_train")
        temporary = Path(budget.live["temp_dir"])
        os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES="0" if gpu else "",
            JAX_PLATFORMS="cuda" if gpu else "cpu", WARP_CACHE_PATH=str(output / "warp-cache"),
            JAX_COMPILATION_CACHE_DIR=str(output / "jax-cache"), TMPDIR=str(temporary),
            JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="xla_gpu_per_fusion_autotune_cache_dir")
        os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
        from scripts import contact_task_worker
        with archive.integration_fence(budget):
            c = job["config"]
            if c["operation"] == "author" and c.get("phase") == "research_nominal":
                report = derive_nominal(c, budget, output, supervisor)
            else:
                report = runtime_probe(c, budget, output, supervisor) if c["operation"] == "runtime_probe" else \
                    contact_task_worker.run(c, budget, output, supervisor)
        supervisor.integrity(job)
        budget.check()
        archive.write_json(output / "result.json", report | dict(schema="stage1_result_v1", actual_resources=budget.actual), readonly=True)
        return int(not report["complete"])
    except BaseException as exc:
        hard = isinstance(exc, archive.HardViolation)
        if hard:
            monitor.atomic_json(output / "hard_event.json", dict(reason=str(exc), classification="confirmed_integrity_violation"))
        archive.write_json(output / "failure.json", dict(error=type(exc).__name__ + ": " + str(exc),
            category="hard_stop" if hard else "recoverable_job_failure", actual_resources=budget.actual if budget else None), readonly=True)
        traceback.print_exc()
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--watch", type=Path)
    parser.add_argument("--run", type=json.loads)
    parser.add_argument("--runtime-cap-s", type=float, default=3600)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.watch:
        monitor.watch(args.watch, AUTH)
        return 0
    if args.worker:
        return dispatch(args.worker)
    supervisor = Supervisor()
    if args.status:
        status = supervisor.status()
        print(json.dumps({k: v for k, v in status.items() if k != "jobs"}))
        return 0
    job = supervisor.execute(supervisor.reserve(args.run, args.runtime_cap_s)["id"])
    return int(job["state"] != "succeeded")


if __name__ == "__main__":
    raise SystemExit(main())
