"""One write-ahead resource account for the approved local Macro 2 cycle.

Each job's complete count quota is spent before dispatch, with no refunds even
on failure. Actual counters are separate diagnostics. This is deliberately
conservative, and removes worker-death uncertainty from cumulative admission.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/macro2"
COUNTERS = dict(episodes="native_episode_starts_including_failed_reset", teacher="teacher_episode_starts",
    evaluation="evaluation_episode_starts", policy_decisions="policy_decisions",
    native_intervals="native_intervals_including_source_teacher_evaluation_and_gpu", optimizer_updates="optimizer_updates")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="ascii") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def proposal():
    authorization = json.loads((ROOT / "configs/macro2_authorization.json").read_text())
    path = ROOT / "configs/macro2_resource_proposal.json"
    if not authorization["native_authorized"] or sha(path) != authorization["proposal_sha256"]:
        raise ValueError("Approved proposal identity is missing/changed")
    return json.loads(path.read_text()), authorization


def wall_used():
    _, authorization = proposal()
    return (datetime.now(timezone.utc) - datetime.fromisoformat(authorization["accounting_started_utc"])).total_seconds()


def sources():
    return {str(p.relative_to(ROOT)): sha(p) for folder in ("src", "scripts", "configs", "tests")
        for p in sorted((ROOT / folder).rglob("*")) if p.is_file() and p.suffix in (".py", ".json", ".in", ".lock")}


def artifact_bytes():
    return sum(p.stat().st_size for folder in ("outputs", "checkpoints", "runs") if (ROOT / folder).exists()
        for p in (ROOT / folder).rglob("*") if p.is_file())


@contextmanager
def database():
    RUNS.mkdir(exist_ok=True)
    connection = sqlite3.connect(RUNS / "ledger.sqlite3", timeout=30)
    connection.execute("CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY, identity TEXT UNIQUE, payload TEXT NOT NULL)")
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def summary(connection):
    rules, _ = proposal()
    jobs = [json.loads(row[0]) for row in connection.execute("SELECT payload FROM jobs ORDER BY id")]
    spent = {name: sum(job["quota"].get(name, 0) for job in jobs) for name in COUNTERS}
    wall = wall_used()
    # All non-job preparation is charged at the permitted six-thread maximum.
    job_wall = sum(job.get("resources", {}).get("wall_s", 0.) for job in jobs if job["state"] != "running")
    cpu = sum(job.get("resources", {}).get("cpu_s_charged", 0.) for job in jobs)
    cpu += max(0., wall - job_wall) * rules["hardware_limits"]["max_compute_threads_total"]
    return dict(jobs=jobs, spent_quota=spent, attempts=len(jobs), training_attempts=sum(j["kind"] == "training" for j in jobs),
        wall_s_charged=wall, cpu_s_charged=cpu, artifact_bytes=artifact_bytes(),
        gpu_wall_s_charged=sum(j.get("resources", {}).get("wall_s", 0.) for j in jobs if j["kind"] == "gpu"))


def reserve(kind, config, quota, wall_cap):
    if (ROOT / "configs/macro2_cycle_stop.json").exists():
        raise ValueError("Macro 2 has a recorded resource stop; this authorization cannot resume")
    rules, authorization = proposal()
    limits = rules["aggregate_ceilings"]
    if kind not in ("check", "baseline", "native", "teacher", "training", "evaluation", "render"):
        raise ValueError("GPU backend is not dispatched until a dedicated availability/parity guard exists")
    if kind == "training" and not authorization["training_authorized"]:
        raise ValueError("Training is not authorized")
    cap_name = ("training" if kind == "training" else "nonphysical_check_or_render" if kind in ("check", "render")
        else "native_validation_or_teacher_batch")
    if type(wall_cap) not in (int, float) or not math.isfinite(wall_cap) or not 0 < wall_cap <= rules["per_job_wall_s"][cap_name]:
        raise ValueError("Invalid or excessive per-job wall cap")
    if set(quota) != set(COUNTERS) or any(type(n) is not int or n < 0 for n in quota.values()):
        raise ValueError("Require explicit nonnegative integer count reservations")
    if quota["teacher"] + quota["evaluation"] > quota["episodes"]:
        raise ValueError("Teacher/evaluation starts belong to the same episode total")
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if status and kind != "check":
        raise ValueError("Commit execution sources before native/training/render dispatch")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    snapshot = sources()
    identity = hashlib.sha256(json.dumps(dict(kind=kind, config=config, sources=snapshot), sort_keys=True).encode()).hexdigest()
    with database() as connection:
        state = summary(connection)
        if any(j["state"] == "running" for j in state["jobs"]):
            raise ValueError("Unreconciled active job; do not bypass/resubmit")
        if any(j["identity"] == identity for j in state["jobs"]):
            raise ValueError("Equivalent job identity already spent; no directory-name retries")
        if state["attempts"] >= limits["supervised_job_attempts"]:
            raise ValueError("Attempt limit reached")
        if kind == "training" and state["training_attempts"] >= limits["training_attempts_including_bc_and_ablations"]:
            raise ValueError("Training attempt limit reached")
        for counter, key in COUNTERS.items():
            if state["spent_quota"][counter] + quota[counter] > limits[key]:
                raise ValueError("Cumulative count reservation exceeds " + counter)
        if state["wall_s_charged"] + wall_cap > limits["supervised_process_group_wall_s"]:
            raise ValueError("Insufficient remaining wall budget for requested job cap")
        if state["cpu_s_charged"] + wall_cap * 6 > limits["summed_cpu_process_time_s"]:
            raise ValueError("Insufficient remaining CPU budget for conservative job reservation")
        if state["artifact_bytes"] >= limits["new_artifact_bytes"]:
            raise ValueError("Artifact limit reached")
        index = state["attempts"] + 1
        directory = RUNS / f"{index:04d}-{kind}"
        directory.mkdir(exist_ok=False)
        job = dict(id=index, kind=kind, state="running", identity=identity, config=config, quota=quota,
            wall_cap_s=wall_cap, output=str(directory), sources=snapshot, producer_git=commit,
            authorization_sha256=sha(ROOT / "configs/macro2_authorization.json"),
            proposal_sha256=authorization["proposal_sha256"], started_utc=datetime.now(timezone.utc).isoformat())
        connection.execute("INSERT INTO jobs(id, identity, payload) VALUES(?,?,?)", (index, identity, json.dumps(job)))
        write(directory / "request.json", job)
    return job


def finish(job, resources, result=None):
    with database() as connection:
        current = json.loads(connection.execute("SELECT payload FROM jobs WHERE id=?", (job["id"],)).fetchone()[0])
        if current["state"] != "running":
            raise ValueError("Job is already reconciled")
        current.update(state="finished" if result is not None and resources["returncode"] == 0 and not resources.get("abort_reason") else "failed_or_incomplete",
            resources=resources, ended_utc=datetime.now(timezone.utc).isoformat(), result=result)
        connection.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps(current), job["id"]))
        write(Path(job["output"]) / "supervisor.json", current)
    return current


class WorkerBudget:
    def __init__(self, job):
        self.job = job
        self.actual = {name: 0 for name in COUNTERS}
        self.native_guard_installed = False
        self._started = time.monotonic()

    def charge(self, counter, amount=1):
        if type(amount) is not int or amount < 0 or counter not in self.actual:
            raise ValueError("Invalid worker resource charge")
        if self.actual[counter] + amount > self.job["quota"][counter]:
            raise RuntimeError("Reserved worker quota exhausted: " + counter)
        if time.monotonic() - self._started >= self.job["wall_cap_s"]:
            raise RuntimeError("Worker time cap exhausted")
        self.actual[counter] += amount

    @contextmanager
    def native_guard(self):
        import mujoco
        from unittest.mock import patch
        original = mujoco.mj_step
        def step(model, data, *args, **kwargs):
            if args or kwargs:
                raise ValueError("One native interval per call; no nstep/rollout batching")
            self.charge("native_intervals")
            return original(model, data)
        with patch.object(mujoco, "mj_step", step):
            self.native_guard_installed = True
            try:
                yield self
            finally:
                self.native_guard_installed = False


def supervise(job, command):
    import psutil
    rules, _ = proposal()
    directory = Path(job["output"])
    started, peak, abort = time.monotonic(), 0, None
    before_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    seen_cpu = {}
    with (directory / "worker.log").open("x") as log:
        child = subprocess.Popen(command, cwd=ROOT, env=os.environ, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                process = psutil.Process(child.pid)
                tree = [process, *process.children(recursive=True)]
                memory = 0
                for item in tree:
                    try:
                        memory += item.memory_info().rss
                        cpu = item.cpu_times()
                        seen_cpu[(item.pid, item.create_time())] = cpu.user + cpu.system
                    except psutil.Error:
                        pass
                peak = max(peak, memory)
                elapsed = time.monotonic() - started
                if elapsed >= job["wall_cap_s"]:
                    abort = "job_wall_limit"
                elif memory > rules["hardware_limits"]["process_tree_rss_bytes"]:
                    abort = "tree_rss_limit"
                elif artifact_bytes() > rules["aggregate_ceilings"]["new_artifact_bytes"]:
                    abort = "artifact_limit"
                if abort:
                    break
                time.sleep(.2)
        except BaseException:
            abort = "supervisor_exception"
            raise
        finally:
            # Signal the whole group even if its leader exited; no orphaned
            # environment/encoder may escape the serial job boundary.
            import signal
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            if child.poll() is None:
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            survivors = [p for p in psutil.process_iter(["pid", "status"]) if p.info["status"] != psutil.STATUS_ZOMBIE
                and p.pid != os.getpid() and _same_group(p.pid, child.pid)]
            if survivors:
                abort = abort or "orphaned_process_group"
                for item in survivors:
                    try:
                        item.kill()
                        item.wait(timeout=10)
                    except psutil.Error:
                        pass
    after_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    elapsed = time.monotonic() - started
    observed = max(sum(seen_cpu.values()), after_cpu.ru_utime + after_cpu.ru_stime - before_cpu.ru_utime - before_cpu.ru_stime)
    resources = dict(returncode=child.returncode, abort_reason=abort, wall_s=elapsed, peak_tree_rss_bytes=peak,
        cpu_s_observed=observed, cpu_s_charged=max(observed, elapsed * 6),
        cpu_scope="Conservative at-six-thread wall charge; observation retained, not claimed exact process lifetime sum")
    result_path = directory / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    return finish(job, resources, result)


def _same_group(pid, group):
    try:
        return os.getpgid(pid) == group
    except ProcessLookupError:
        return False
