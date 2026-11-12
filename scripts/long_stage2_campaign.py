#!/usr/bin/env python3
"""Independent 24-active-hour Stage2 supervisor, with backend-free canonical CLI.

The separately owned long_stage2_worker implements task/ABI/qualification gates
and cooperative checkpointing 360 seconds before the hard cleanup deadline.
Never edit inventoried sources while a reservation is open.

Quota versioning is prospective only. Preserving old reservation validation does
not authorize clearing STOP or reopening the permanently halted real account.
"""
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import stage2_campaign as stage2

stage = stage2.stage
AUTH_ID = "macro2-stage2-long-v1"
AUTH = ROOT / "configs/macro2_stage2_long_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-stage2-long-v1"
SCRIPT = Path(__file__).resolve()
OPERATIONS = stage2.OPERATIONS | {"import": "pose_opt", "monitor_probe": "pose_opt"}
GIB = 1024**3
SQLITE_BUSY_DEADLINE_S = 3.
WORKER_STARTUP_DEADLINE_S = 15.


class LongBoundedConnection(stage.BoundedConnection):
    """New-account budget for measured durable-write/startup contention only."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.deadline = time.monotonic() + SQLITE_BUSY_DEADLINE_S


def memory_snapshot():
    """Host availability bounded by every visible v1/v2 cgroup ancestor."""
    import psutil
    memory = psutil.virtual_memory()
    limit, available, groups = memory.total, memory.available, []
    memberships = [line.split(":", 2) for line in Path("/proc/self/cgroup").read_text().splitlines()]
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        before, after = line.split(" - ", 1)
        mount, kind = before.split(), after.split()
        if kind[0] not in ("cgroup2", "cgroup"):
            continue
        v2 = kind[0] == "cgroup2"
        matches = [p for _, controllers, p in memberships if
            (v2 and not controllers) or (not v2 and "memory" in controllers.split(",") and "memory" in kind[2].split(","))]
        for member in matches:
            root, point = Path(mount[3]), Path(mount[4])
            member = Path(member)
            if ".." in member.parts or not member.is_relative_to(root):
                raise stage.HardViolation("Unverifiable memory cgroup membership")
            current = point / member.relative_to(root)
            while True:
                cap = current / ("memory.max" if v2 else "memory.limit_in_bytes")
                usage = current / ("memory.current" if v2 else "memory.usage_in_bytes")
                if cap.exists() or usage.exists():
                    raw, used = cap.read_text().strip(), int(usage.read_text())
                    if used < 0:
                        raise stage.HardViolation("Invalid memory cgroup usage")
                    if raw != "max":
                        maximum = int(raw)
                        if maximum <= 0:
                            raise stage.HardViolation("Invalid memory cgroup limit")
                        limit, available = min(limit, maximum), min(available, max(0, maximum - used))
                        groups.append(dict(path=str(current), limit_bytes=maximum, used_bytes=used))
                if current == point:
                    break
                current = current.parent
    return dict(total_bytes=memory.total, effective_limit_bytes=limit,
        available_bytes=available, cgroups=groups)


class Supervisor(stage2.Supervisor):
    authorization_id = AUTH_ID
    canonical_authorization = AUTH
    canonical_directory = RUNS
    worker_script = SCRIPT
    worker_module = "scripts.long_stage2_worker"
    default_runtime_cap_s = 7200
    connection_factory = LongBoundedConnection
    worker_startup_deadline_s = WORKER_STARTUP_DEADLINE_S
    limit_ceilings = {k: v for k, v in stage2.Supervisor.limit_ceilings.items() if k != "native_episode_starts"} | dict(
        aggregate_runtime_s=86400, per_job_runtime_s=10800, native_per_job_runtime_s=1800,
        max_native_intervals=30000, max_updates=8192, max_decisions=4000,
        aggregate_cpu_tree_rss_bytes=8 * GIB)

    def __init__(self, directory=None, authorization=None):
        # Validate the extra authority before the inherited constructor can touch an account.
        rules = stage.read_json(self.canonical_authorization if authorization is None else authorization)
        for key, expected in (("sqlite_busy_deadline_s", SQLITE_BUSY_DEADLINE_S),
                ("worker_startup_deadline_s", WORKER_STARTUP_DEADLINE_S)):
            if type(rules.get(key)) not in (int, float) or rules[key] != expected:
                raise ValueError("Require source-bound long Stage2 latency budget: " + key)
        if (rules.get("native_episode_starts") is not None
                or type(rules.get("system_available_reserve_bytes")) is not int
                or rules["system_available_reserve_bytes"] < 8 * GIB
                or type(rules.get("max_gpu_temperature_c")) is not int
                or not 1 <= rules["max_gpu_temperature_c"] <= 83
                or type(rules.get("checkpoint_reserve_s")) is not int or rules["checkpoint_reserve_s"] != 360):
            raise ValueError("Invalid long Stage2 reserve/temperature/Native authority")
        super().__init__(directory, authorization)

    def native_episode_limit(self):
        return None

    def _validate_job(self, job):
        job = super()._validate_job(job)
        if (not self.rules.get("unit_test_only") and job["config"]["mode"] == "gpu_train"
                and job["runtime_cap_s"] < 3600):
            raise stage.HardViolation("Invalid long Stage2 training runtime reservation")
        return job

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("Require a long Stage2 config object")
        extras = dict(task_goal="redistribution", model_variant="goal_relative", layout_seed=None)
        operation = config.get("operation")
        if operation is not None and (not isinstance(operation, str) or operation not in OPERATIONS):
            raise ValueError("Unknown long Stage2 operation")
        optional = ("movement_goals", "movement_action")
        inherited = {k: v for k, v in config.items() if k not in extras and k != "quota_version" and k not in optional}
        if operation in ("import", "monitor_probe"):
            inherited["operation"] = "author"
        c = super().validate_config(inherited)
        if operation is not None:
            c["operation"] = operation
        c.update(extras | {k: v for k, v in config.items() if k in extras})
        tasks = ("redistribution", "unload", "movement_preparation", "rest", "recovery") if "movement_goals" in config else ("redistribution", "unload")
        if not isinstance(c["task_goal"], str) or c["task_goal"] not in tasks:
            raise ValueError("Invalid Stage2 task_goal")
        if not isinstance(c["model_variant"], str) or c["model_variant"] not in ("goal_relative", "goal_relative_rates", "legacy"):
            raise ValueError("Invalid Stage2 model_variant")
        if c["layout_seed"] is not None and type(c["layout_seed"]) is not int:
            raise ValueError("Invalid Stage2 layout_seed")
        if "quota_version" in config:
            if type(config["quota_version"]) is not int or config["quota_version"] not in (1, 2):
                raise ValueError("Invalid Stage2 quota_version")
            c["quota_version"] = config["quota_version"]
        if "movement_action" in config and "movement_goals" not in config:
            raise ValueError("movement_action requires explicit movement_goals")
        if "movement_goals" in config:
            import importlib.util
            path = SCRIPT.parents[1] / "src/boulder_v1/movement_preparation.py"
            spec = importlib.util.spec_from_file_location("_movement_goal_contract", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            goals = config["movement_goals"]
            if not isinstance(goals, list) or len(goals) not in (1, c["nworld"]):
                raise ValueError("Supply one movement goal or one per world")
            c["movement_goals"] = [module.validate_goal(goal) for goal in goals]
            c["task_goal"] = "movement_preparation"
            c["movement_action"] = config.get("movement_action", "motor_rates")
            if c["movement_action"] not in ("motor_rates", "posture_goals"):
                raise ValueError("Unknown movement action interface")
        return c

    def status(self):
        # Only raw SQL under the lock; normalization/contract reads happen after close.
        try:
            with self.db(write=False) as db:
                rows = db.execute("SELECT payload FROM jobs ORDER BY rowid").fetchall()
                halt = db.execute("SELECT value FROM metadata WHERE key='halt'").fetchone()
            def execute(statement):
                return SimpleNamespace(fetchone=lambda: halt) if "metadata" in statement else rows
            return self._status(SimpleNamespace(execute=execute))
        except (stage.HardViolation, stage.sqlite3.Error, OSError, ValueError, TypeError, KeyError) as exc:
            if self.directory.exists():
                stage.persist_stop(self.directory, "Stage1 accounting/integrity failure: " + str(exc))
            raise

    def quota(self, c):
        quota = super().quota(c)
        if c["mode"] == "gpu_eval":
            quota["policy_decisions"] = 5 * 2 * c["repeats"] * c["decisions"] * c["nworld"]
        elif c["mode"] == "gpu_train":
            # Missing version is the immutable V1 contract, not today's default.
            validations = c["updates"] // 64 + c.get("quota_version", 1)
            quota["policy_decisions"] = c["nworld"] * (c["updates"] * c["horizon"] + validations * 500)
        return quota

    def memory(self, *, admission=False):
        snapshot = memory_snapshot()
        reserve = self.rules["system_available_reserve_bytes"]
        rss = self.rules["aggregate_cpu_tree_rss_bytes"]
        if (snapshot["effective_limit_bytes"] < reserve + rss
                or snapshot["available_bytes"] < reserve + (rss if admission else 0)):
            raise stage.HardViolation("System/cgroup available-memory reserve hard limit")
        return snapshot

    def integrity(self, job=None):
        super().integrity(job)
        if job is None:
            self.memory(admission=True)
        elif job["state"] not in stage.base.FINAL:
            if job["state"] == "reserved":
                self.memory(admission=True)
            output = Path(job["output"])
            manifest = stage.read_json(output / "sourcezip.json")
            if (manifest.get("schema") != "long_stage2_sourcezip_v1" or manifest.get("sources") != job["sources"]
                    or manifest.get("sha256") != stage.base.sha(output / "source.zip")):
                raise stage.HardViolation("Reserved source bundle changed")

    def reserve(self, config, runtime_cap_s=7200):
        if (not self.rules.get("unit_test_only") and isinstance(config, dict) and config.get("mode") == "gpu_train"
                and (type(runtime_cap_s) not in (int, float) or not math.isfinite(runtime_cap_s) or runtime_cap_s < 3600)):
            raise ValueError("Training runtime must be between 3600 and 10800 seconds")
        if isinstance(config, dict):
            config = {"quota_version": 2} | config
        job = super().reserve(config, runtime_cap_s)
        try:
            output = Path(job["output"])
            with zipfile.ZipFile(output / "source.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, digest in sorted(job["sources"].items()):
                    path = ROOT / name
                    if Path(name).is_absolute() or ".." in Path(name).parts:
                        raise stage.HardViolation("Noncanonical source inventory path")
                    stage.checked(path)
                    data = path.read_bytes()
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise stage.HardViolation("Source changed while bundling: " + name)
                    archive.writestr(name, data)
            stage.write_json(output / "sourcezip.json", dict(schema="long_stage2_sourcezip_v1",
                sources=job["sources"], sha256=stage.base.sha(output / "source.zip")), readonly=True)
        except BaseException as exc:
            self.record_hard_stop(job["id"], "Source bundle unavailable: " + str(exc))
            self.cancel(job["id"])
            raise
        return job

    def usage(self, job):
        rss = super().usage(job)
        self.monitor_context["system_memory"] = self.memory()
        return rss

    def _put(self, db, job):
        # Piggyback on the inherited throttled watch write, never a second SQL write.
        sample = getattr(self, "_graphics_sample", None)
        if sample is not None and sample["job"] == job["id"]:
            job.update(gpu_temperature_c=sample["temperature_c"],
                peak_gpu_temperature_c=max(sample["peak_temperature_c"], job.get("peak_gpu_temperature_c", 0)),
                graphics_monitor=sample, monitor_context=getattr(self, "monitor_context", {}))
        super()._put(db, job)

    def graphics(self, job):
        executable = shutil.which("nvidia-smi")
        if executable is None:
            raise stage.HardViolation("GPU monitor unavailable")
        env = dict(os.environ)
        env.pop("MACRO2_ACTIVE_JOB_TOKEN", None)
        peak = 0
        fields = "memory.used,memory.total,memory.free,temperature.gpu,ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total"
        with subprocess.Popen([executable, "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as query:
            try:
                deadline = time.monotonic() + 2.
                self._monitor_query = (query, stage.base.process_start(query.pid), deadline, Path(executable).resolve())
                while True:
                    peak = max(peak, self.usage(job))
                    try:
                        output, _ = query.communicate(timeout=.03)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= deadline:
                            raise stage.HardViolation("GPU monitor timeout")
                rows = [[v.strip() for v in line.split(",")] for line in output.splitlines() if line.strip()]
                if query.returncode or len(rows) != 1 or len(rows[0]) != 6:
                    raise stage.HardViolation("GPU monitor invalid/single GPU required")
                row = rows[0]
                try:
                    used, total, free = (int(v) * 1024**2 for v in row[:3])
                    temperature = int(row[3])
                    ecc = [None if v in ("N/A", "[N/A]", "[Not Supported]") else int(v) for v in row[4:]]
                except ValueError as exc:
                    raise stage.HardViolation("GPU memory/temperature/ECC unavailable or invalid") from exc
                if (not 0 <= used <= total or not 0 <= free <= total or total <= 0 or used + free > total
                        or not 0 <= temperature <= 150 or any(v is not None and v < 0 for v in ecc)):
                    raise stage.HardViolation("GPU monitor invalid fields")
                free = min(free, total - used)
                previous = getattr(self, "_graphics_sample", None)
                sample = dict(job=job["id"], temperature_c=temperature, at_clock=stage.base.clock(),
                    peak_temperature_c=max(temperature, previous["peak_temperature_c"]
                        if previous is not None and previous["job"] == job["id"] else 0),
                    ecc_corrected=ecc[0], ecc_uncorrected=ecc[1],
                    ecc_corrected_status="unsupported" if ecc[0] is None else "available",
                    ecc_uncorrected_status="unsupported" if ecc[1] is None else "available",
                    hardware_xid_status="unavailable", hardware_xid=None,
                    used_bytes=used, total_bytes=total, free_bytes=free)
                self._graphics_sample = sample
                self.monitor_context["graphics"] = sample
                if used > self.rules["gpu_vram_bytes"] or free < self.rules["gpu_capacity_reserve_bytes"]:
                    raise stage.HardViolation("Total-device GPU VRAM/free-capacity hard limit")
                if temperature >= self.rules["max_gpu_temperature_c"]:
                    raise stage.HardViolation("GPU temperature hard limit")
                if ecc[1] or (previous is not None and any(a is not None and b is not None and a > b
                        for a, b in zip(ecc, (previous["ecc_corrected"], previous["ecc_uncorrected"])))):
                    raise stage.HardViolation("GPU ECC hardware error")
                return used, total, free, peak
            finally:
                self._monitor_query = None
                if query.poll() is None:
                    query.kill()
                    query.wait(timeout=1.)


def main(argv=None):
    return stage.main(argv, supervisor_type=Supervisor)


if __name__ == "__main__":
    raise SystemExit(main())
