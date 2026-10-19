#!/usr/bin/env python3
"""Bounded, preregistered physical skills, without Gym horizons or learned actors.

Plan after all producer edits are finished. Planning imports no native package
and compiles no model. Resume runs only frozen jobs; --jobs narrows dispatch,
never the manifest or final report. A dispatched, unconfirmed episode is spent,
not a resumable physics checkpoint. run_one(job, output_dir) uses the same frozen
study and write-ahead dispatch receipt as the CLI, including for exploration.
requires_success releases jobs only after verified physical successes. Source or
config changes invalidate frozen plans; old plans/ledgers are not resumable.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
from importlib import machinery, metadata
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "fb445e9d38bd896fdb76ea3e7ca25994b70cc532"
CONTROLLER_VERSION = "bounded-foot-staged-lift-v2"
MODIFIED_NATIVE_SOURCES = ("src/boulder_v1/rl_env.py", "src/boulder_v1/foot_transfer.py",
                           "src/boulder_v1/transfers.py")
RUNTIME_PYTHON = ROOT.with_name("boulder_prototype-stage6") / ".venv/bin/python"
LIMITS = {"max_wall_s": 14400, "max_episodes": 20, "workers": 2,
          "episode_timeout_s": 1800, "max_rss_bytes": 8 * 1024**3, "publication_reserve_s": 60}
FIELDS = ("qpos", "qvel", "ctrl", "eq_active")


def value_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("payload_sha256") != value_sha({k: v for k, v in value.items() if k != "payload_sha256"}):
        raise ValueError(f"JSON payload checksum mismatch: {path}")
    return value


def write_json(path, value, *, exclusive=False):
    """Atomic, fsynced receipts, never per-step JSON."""
    value = {k: v for k, v in value.items() if k != "payload_sha256"}
    value["payload_sha256"] = value_sha(value)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".skill-")
    try:
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def checked_output(path):
    path = Path(path).absolute()
    if path != path.resolve() or not path.is_relative_to(ROOT / "outputs") or path == ROOT / "outputs":
        raise ValueError("Writes require a canonical directory beneath the active worktree's outputs")
    return path


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Config must be an object")
    jobs = config.get("jobs", [])
    if (type(config.get("max_wall_s", 14400)) not in (int, float)
            or not 60 < config.get("max_wall_s", 14400) <= 14400
            or type(config.get("max_episodes", 20)) is not int or not 1 <= config.get("max_episodes", 20) <= 20
            or type(config.get("workers", 2)) is not int or config.get("workers", 2) not in (1, 2)
            or not isinstance(jobs, list) or not 1 <= len(jobs) <= config.get("max_episodes", 20)):
        raise ValueError("Require at most 20 episodes, 1/2 workers and at most four hours")
    ids = []
    for job in jobs:
        if (not isinstance(job, dict) or not isinstance(job.get("id"), str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", job["id"])
                or job.get("fixture") not in ("short", "two_level")
                or job.get("foot_reference_mode") not in ("stock", "bounded")
                or type(job.get("timestep")) not in (int, float) or job["timestep"] not in (.001, .002)
                or not isinstance(job.get("profile"), dict) or not isinstance(job["profile"].get("name"), str)
                or not job["profile"]["name"].strip() or type(job.get("record")) is not bool
                or not isinstance(job.get("group"), str) or not job["group"].strip()
                or not isinstance(job.get("moves"), list) or not 1 <= len(job["moves"]) <= 8
                or not isinstance(job.get("goal_contacts"), dict) or not job["goal_contacts"]
                or type(job.get("min_pelvis_rise_m")) not in (int, float)
                or not math.isfinite(job["min_pelvis_rise_m"]) or job["min_pelvis_rise_m"] < 0):
            raise ValueError("Malformed physical skill job")
        for move in [*job["moves"], *job["goal_contacts"].items()]:
            if (not isinstance(move, (list, tuple)) or len(move) != 2
                    or move[0] not in ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
                    or not isinstance(move[1], str) or not move[1].strip()):
                raise ValueError("Declare explicit LIMB/hold pairs")
        if "task" in job:
            task = job["task"]
            if (not isinstance(task, dict) or set(task) != {"left_quality", "right_quality"}
                    or any(type(q) not in (int, float) or not math.isfinite(q) or not 0 < q <= 1
                           for q in task.values())):
                raise ValueError("task requires both finite, nonboolean hand qualities in (0, 1]")
        ids.append(job["id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate job ids")
    dependencies = {}
    for job in jobs:
        required = job.get("requires_success", [])
        if (not isinstance(required, list) or any(not isinstance(k, str) or k not in ids or k == job["id"] for k in required)
                or len(required) != len(set(required))):
            raise ValueError("requires_success must list distinct registered job ids, excluding self")
        if job["group"].startswith("conditional") and not required:
            raise ValueError("Conditional groups require explicit nonempty requires_success dependencies")
        dependencies[job["id"]] = set(required)
    resolved = set()
    while len(resolved) < len(jobs):
        ready = {k for k, required in dependencies.items() if k not in resolved and required <= resolved}
        if not ready:
            raise ValueError("requires_success dependencies contain a cycle")
        resolved.update(ready)
    value_sha(config)
    return config


def runtime_identity():
    if Path(sys.executable).absolute() != RUNTIME_PYTHON or Path(sys.prefix).absolute() != RUNTIME_PYTHON.parents[1]:
        raise RuntimeError(f"Use the read-only base runtime: {RUNTIME_PYTHON}")
    if not {str(ROOT / "src"), str(ROOT)}.issubset(os.environ.get("PYTHONPATH", "").split(os.pathsep)):
        raise RuntimeError("Explicit PYTHONPATH must include active/src and active root")
    spec = machinery.PathFinder.find_spec("boulder_v1", sys.path)
    if spec is None or Path(spec.origin).resolve() != ROOT / "src/boulder_v1/__init__.py":
        raise RuntimeError("Package resolution is not active/src")
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("boulder_v1", "scripts.")) and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(ROOT):
                raise RuntimeError(f"Foreign source module: {name}")
    return {"python": str(RUNTIME_PYTHON), "version": sys.version,
            "pythonpath": os.environ["PYTHONPATH"], "packages": {p: metadata.version(p) for p in
                ("numpy", "mujoco", "gymnasium", "psutil", "torch", "stable-baselines3", "sb3-contrib")}}


def build_manifest(config_path, output):
    config_path = Path(config_path).absolute()
    if config_path != config_path.resolve() or not config_path.is_relative_to(ROOT / "configs"):
        raise ValueError("Config must be a canonical active configs file")
    config = validate_config(json.loads(config_path.read_text(encoding="utf-8")))
    tree = subprocess.run(["git", "ls-tree", "-r", BASELINE, "--", "src", "scripts", "tests"],
                          cwd=ROOT, check=True, capture_output=True, text=True).stdout
    baseline = {line.split("\t")[1]: line.split("\t")[0].split()[2] for line in tree.splitlines()}
    paths = [p for folder in ("src", "scripts", "tests") for p in (ROOT / folder).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")]
    paths += [ROOT / p for p in ("pyproject.toml", "requirements.txt", "requirements-ppo.in", "requirements-ppo.lock")]
    paths.append(config_path)
    files = {}
    for path in sorted(paths):
        if path != path.resolve():
            raise ValueError(f"Noncanonical frozen input: {path}")
        relative, data = str(path.relative_to(ROOT)), path.read_bytes()
        if relative.startswith("src/") and relative in baseline and relative not in MODIFIED_NATIVE_SOURCES:
            if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != baseline[relative]:
                raise ValueError(f"Original native source changed: {relative}")
        files[relative] = hashlib.sha256(data).hexdigest()
    expected = {p for p in baseline if p.startswith("src/")} | {
        "src/boulder_v1/climbing_skills.py", "src/boulder_v1/foot_reference_candidates.py"}
    if {p for p in files if p.startswith("src/")} != expected or len(expected) != 37:
        raise ValueError("Freeze the full original 35 plus two skill modules")
    return {"format_version": "climbing_skill_plan_v2", "controller_version": CONTROLLER_VERSION,
            "experimental_native_sources": {name: {"baseline_git_blob": baseline[name], "sha256": files[name]}
                                            for name in MODIFIED_NATIVE_SOURCES if name in baseline},
            "baseline_commit": BASELINE,
            "baseline_git_blobs": baseline, "active_root": str(ROOT), "output_root": str(checked_output(output)),
            "config_path": str(config_path), "config": config, "files_sha256": files,
            "runtime": runtime_identity(), "limits": LIMITS, "source_duration_s": 2.,
            "physics_resume": False, "training_authorized": False}


def verify_manifest(output):
    manifest = read_json(checked_output(output) / "manifest.json")
    current = build_manifest(manifest["config_path"], output)
    if {k: v for k, v in manifest.items() if k != "payload_sha256"} != current:
        raise ValueError("Frozen config, producers, baseline or runtime changed; do not resume")
    return manifest


class _AuditSession:
    """Adapt only the PilotEnv auditor interface; never modify the live session."""
    def __init__(self, session):
        self.session, self.env, self._native_steps, self._updates = session, self, 0, 0

    @property
    def unwrapped(self):
        return self

    @property
    def timestep(self):
        return float(self.session.model.opt.timestep)

    def __getattr__(self, name):
        return getattr(self.session, name)


class SparseRecorder:
    """Literal integration endpoints plus boundaries; not a dynamics checkpoint."""
    def __init__(self, session):
        self.session, self.rows, self.boundaries = session, [], []
        self.index, self.previous, self.latest = -1, None, None
        self.step_calls = self.activation_changes = 0
        self.observed_eq = None

    def snapshot(self):
        data = self.session.data
        return {"time_s": float(data.time), "move_index": self.index,
                **{name: getattr(data, name).copy() for name in FIELDS}}

    def capture(self):
        row = self.snapshot()
        if self.observed_eq is not None and not (self.observed_eq == row["eq_active"]).all():
            self.activation_changes += 1
        self.observed_eq = row["eq_active"]
        if self.rows and self.rows[-1]["time_s"] == row["time_s"]:
            self.rows.pop()  # Last observed post-activation state wins at this clock.
        if (self.rows and self.previous is not None
                and self.rows[-1]["time_s"] < self.previous["time_s"] < row["time_s"]
                and self.rows[-1]["move_index"] != row["move_index"]):
            self.rows.append(self.previous)
        self.rows.append(row)

    def boundary(self, index, **metadata):
        self.index = index
        self.capture()
        self.boundaries.append({"time_s": float(self.session.data.time), "move_index": index, **metadata})

    def tap(self, original):
        def step(model, data, *args, **kwargs):
            owned = model is self.session.model and data is self.session.data
            if owned and self.rows and self.latest is not None:
                if not (data.eq_active == self.latest["eq_active"]).all():
                    self.capture()
            try:
                return original(model, data, *args, **kwargs)
            finally:
                if owned:
                    self.step_calls += 1
                    if self.rows:
                        self.previous, self.latest = self.latest, self.snapshot()
                        if self.latest["time_s"] - self.rows[-1]["time_s"] >= .05 - 1e-10:
                            self.capture()
        return step

    def save(self, directory, status, job):
        import numpy as np
        self.capture()
        xml = self.session.fixture_inputs["mjcf_xml"].encode()
        if hashlib.sha256(xml).hexdigest() != self.session.fixture_inputs["model_xml_sha256"]:
            raise ValueError("Fixture XML differs from its construction hash")
        with (directory / "model.xml").open("xb") as stream:
            stream.write(xml)
            stream.flush()
            os.fsync(stream.fileno())
        with (directory / "trajectory.npz").open("xb") as stream:
            np.savez_compressed(stream, **{key: np.asarray([r[key] for r in self.rows]) for key in
                                         ("time_s", *FIELDS, "move_index")})
            stream.flush()
            os.fsync(stream.fileno())
        write_json(directory / "record.json", {"format_version": "native_sparse_skill_v1",
            "model_xml_sha256": hashlib.sha256(xml).hexdigest(), "dt_s": float(self.session.model.opt.timestep),
            "trajectory_sha256": file_sha(directory / "trajectory.npz"), "source_time_s": self.rows[0]["time_s"],
            "move_boundaries": self.boundaries, "phase": "native interval", "status": status,
            "controller_mode": job["foot_reference_mode"], "profile_name": job["profile"]["name"],
            "sampling_s": .05, "full_dynamics_checkpoint": False, "interpolation": False,
            "activation_epoch": "first observed literal state; same-clock row replaced after activation",
            "wrapper_stats": {"step_calls": self.step_calls, "activation_changes": self.activation_changes}}, exclusive=True)


def run_one(job, output_dir):
    """Run one frozen, already dispatched job; no retries, resets or actor calls."""
    output = checked_output(output_dir)
    manifest = verify_manifest(output)
    if job not in manifest["config"]["jobs"]:
        raise ValueError("Job is not a frozen input")
    validate_config(manifest["config"])
    directory = checked_output(output / "jobs" / job["id"])
    receipt = read_json(directory / "dispatch.json")
    if receipt["job"] != job or receipt["manifest_sha256"] != file_sha(output / "manifest.json"):
        raise ValueError("Dispatch receipt differs from frozen job")
    ledger = read_json(output / "execution.json")
    entry = ledger["dispatched"][job["id"]]
    if entry["state"] != "dispatched" or entry["job_sha256"] != value_sha(job):
        raise ValueError("Job has no current write-ahead dispatch")
    for key in job.get("requires_success", []):
        prior = ledger["dispatched"].get(key, {})
        if prior.get("state") != "complete":
            raise ValueError(f"Prerequisite is not complete: {key}")
        prerequisite = next(j for j in manifest["config"]["jobs"] if j["id"] == key)
        if load_result(prerequisite, output, receipt["manifest_sha256"], prior["sha256"]).get("success") is not True:
            raise ValueError(f"Prerequisite has no physical success: {key}")
    if any((directory / p).exists() for p in ("result.json", "record.json", "model.xml", "trajectory.npz")):
        raise FileExistsError("Never overwrite or rerun an existing episode")
    write_json(directory / "attempt.json", {"job_sha256": value_sha(job)}, exclusive=True)
    import mujoco
    import numpy as np
    from unittest.mock import patch
    from boulder_v1.climbing_skills import NativeClimbingSession, SequenceSpec
    from boulder_v1.schema import ClimberProfile, Limb
    from scripts.evaluation_support import QualityMeter
    from scripts.ppo_pilot_support import PilotEnv, evidence_value

    started = time.monotonic()
    task_options = {}
    if "task" in job:
        from boulder_v1.rl_fixture import TaskConfig
        task_options["task"] = TaskConfig(**job["task"])
    session = NativeClimbingSession(ClimberProfile(**job["profile"]), job["timestep"],
                                   fixture=job["fixture"], foot_reference_mode=job["foot_reference_mode"], **task_options)
    spec = SequenceSpec(job["id"], tuple((Limb(l), h) for l, h in job["moves"]),
                        {Limb(l): h for l, h in job["goal_contacts"].items()}, job["min_pelvis_rise_m"])
    spec.validate(session.scene)
    meter, audit = QualityMeter(session), _AuditSession(session)
    recorder = SparseRecorder(session) if job["record"] else None
    moves, selections, boundaries, macros = [], [], [], []
    initial = final = source = None
    error = None
    try:
        with PilotEnv._audit_native(audit):
            with patch.object(mujoco, "mj_step", recorder.tap(mujoco.mj_step)) if recorder else nullcontext():
                with meter.observe("source"):
                    source = session.initialize()
                    meter.record_completion({"readiness": source.get("readiness"), "transfer_success": False})
                initial = final = session.measure()
                owners = (session.model, session.data, session.manager, session.scene, session.profile)
                if recorder:
                    recorder.capture()
                    recorder.latest = recorder.snapshot()
                if source["success"] and (not initial["contacts_valid"]
                        or audit._native_steps != round(2. / job["timestep"])
                        or not math.isclose(initial["time_s"], 2., abs_tol=1e-10)):
                    raise RuntimeError("Source must integrate exactly once for two seconds")
                if source["success"]:
                    for index, (limb, target) in enumerate(spec.moves):
                        before, reference, count = final, session.reference, audit._native_steps
                        if recorder:
                            recorder.boundary(index, limb=limb.value, target=target)
                        with meter.observe("actions", moving_limb=limb):
                            move = session.move(limb, target)
                            meter.record_completion({"readiness": move["readiness"], "transfer_success": move["success"]})
                        moves.append(move)
                        selections.append(session.last_selection)
                        final = session.measure()
                        boundary = {"move_index": index, "time_s": before["time_s"],
                            "full_state_equal": before["state"] == move["initial_state"],
                            "integration_state_equal": np.asarray(before["integration_state"], dtype=float).tobytes()
                                == np.asarray(move["initial_integration_state"], dtype=float).tobytes(),
                            "reference_identity_equal": reference is move["incoming_reference"]
                                and (index == 0 or moves[-2]["final_reference"] is reference),
                            "terminal_integration_equal": np.asarray(final["integration_state"], dtype=float).tobytes()
                                == np.asarray(move["final_integration_state"], dtype=float).tobytes(),
                            "terminal_state_equal": final["state"] == move["final_state"],
                            "owner_identity_equal": all(a is b for a, b in zip(owners,
                                (session.model, session.data, session.manager, session.scene, session.profile))),
                            "reference_query_unchanged": move["reference_query_audit"]["unchanged"]}
                        boundaries.append(boundary)
                        macros.append({"move_index": index, "limb": limb, "target": target, "steps": move["steps"],
                            "duration_s": move["duration_s"], "status": move["status"], "success": move["success"],
                            "readiness": move["readiness"], "measurement": final,
                            "fatigue": session.manager.fatigue_snapshot()})
                        if recorder:
                            recorder.capture()
                        if (not all(v for k, v in boundary.items() if k not in ("move_index", "time_s"))
                                or audit._native_steps - count != move["steps"]
                                or not math.isclose(final["time_s"] - before["time_s"], move["duration_s"], abs_tol=1e-9)):
                            raise RuntimeError("Native boundary, primitive count or duration mismatch")
                        if not move["success"]:
                            break
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
        if session.initialized:
            try:
                final = session.measure()
            except Exception:
                final = None  # Preserve literal data below, never substitute a standing pose.
    quality = meter.summary()
    if not quality["available"]:
        error = error or quality["unavailable_reason"] or "Native quality unavailable"
    source_steps = source["steps"] if source else 0
    action_steps = sum(m["steps"] for m in moves)
    for phase, count in (("source", source_steps), ("actions", action_steps)):
        if quality[phase]["native_intervals"] != count or quality[phase]["fatigue_updates"] != count:
            error = error or "Native quality/fatigue/primitive counts differ"
    if audit._native_steps != audit._updates or audit._native_steps != source_steps + action_steps:
        error = error or "Native audit totals differ"
    pelvis_rise = (final["pelvis_world_m"][2] - initial["pelvis_world_m"][2]
                   if initial and final and initial["pelvis_world_m"] and final["pelvis_world_m"] else None)
    com_rise = (final["climber_com_world_m"][2] - initial["climber_com_world_m"][2]
                if initial and final and initial["climber_com_world_m"] and final["climber_com_world_m"] else None)
    goals = bool(final and all(final["contacts"].get(l) == h for l, h in spec.goal_contacts.items()))
    rise_met = pelvis_rise is not None and pelvis_rise >= spec.min_pelvis_rise_m
    ready = moves[-1]["readiness"] if moves else {}
    success = bool(not error and source and source["success"] and len(moves) == len(spec.moves)
                   and all(m["success"] for m in moves) and final["contacts_valid"] and goals
                   and rise_met
                   and ready.get("ready") and ready.get("duration", 0.) >= .5 - 1e-12
                   and ready.get("time") == final["time_s"])
    failed = next((i for i, m in enumerate(moves) if not m["success"]), None)
    status = ("ERROR" if error else "SUCCESS" if success else moves[-1]["status"] if failed is not None
              else source["status"] if source and not source["success"] else "GOAL_NOT_REACHED")
    if recorder:
        recorder.save(directory, status, job)
    verify_manifest(output)
    result = evidence_value({"format_version": "climbing_skill_result_v1", "job": job,
        "manifest_sha256": receipt["manifest_sha256"], "complete": error is None, "error": error,
        "success": success, "status": status, "failed_index": failed, "completed_moves": sum(m["success"] for m in moves),
        "successful_prefix": sum(m["success"] for m in moves[:failed]) if failed is not None else len(moves),
        "partial_progress": {"attempted_moves": len(moves), "planned_moves": len(spec.moves), "goal_contacts_match": goals},
        "source_steps": source_steps, "action_steps": action_steps, "native_steps": audit._native_steps,
        "steps": action_steps, "fatigue_updates": audit._updates, "duration_s": action_steps * job["timestep"],
        "source_duration_s": source_steps * job["timestep"], "total_native_duration_s": audit._native_steps * job["timestep"],
        "wall_s": time.monotonic() - started, "initial_static": source, "initial_measurement": initial,
        "after_three_measurement": macros[2]["measurement"] if len(macros) >= 3 else None,
        "final_measurement": final, "pelvis_rise_m": pelvis_rise, "climber_com_rise_m": com_rise,
        "goal_contacts_match": goals, "min_pelvis_rise_met": rise_met, "readiness": ready,
        "scene": session.scene.to_dict(), "fixture_inputs": session.fixture_inputs, "quality": quality,
        "moves": moves, "candidates": selections, "sequence_boundaries": boundaries, "macro_rows": macros})
    result["artifacts_sha256"] = {p.name: file_sha(p) for p in directory.iterdir() if p.name in
                                 ("model.xml", "trajectory.npz", "record.json")}
    write_json(directory / "result.json", result, exclusive=True)
    return result


def _worker(job, output):
    sys.dont_write_bytecode = True
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        run_one(job, output)
    except Exception as failure:
        path = output / "jobs" / job["id"] / "result.json"
        if not path.exists():
            write_json(path, {"job": job, "complete": False, "error": f"{type(failure).__name__}: {failure}"}, exclusive=True)
        raise


def load_result(job, output, manifest_sha, expected_sha=None):
    path = output / "jobs" / job["id"] / "result.json"
    record = read_json(path)
    expected_artifacts = {"model.xml", "trajectory.npz", "record.json"} if job["record"] else set()
    if (expected_sha is not None and file_sha(path) != expected_sha
            or record.get("job") != job or record.get("complete") is not True
            or record.get("manifest_sha256") != manifest_sha
            or set(record.get("artifacts_sha256", {})) != expected_artifacts
            or any((path.parent / name).resolve() != path.parent / name
                   or file_sha(path.parent / name) != sha for name, sha in record["artifacts_sha256"].items())):
        raise ValueError("Completed episode SHA/identity mismatch")
    return record


def run_jobs(output, selected=None):
    """Spawn at most two processes, with one cumulative write-ahead wall budget."""
    import psutil
    started = time.monotonic()
    output = checked_output(output)
    manifest = verify_manifest(output)
    jobs, config = manifest["config"]["jobs"], manifest["config"]
    selected = [j["id"] for j in jobs] if selected is None else selected
    if not selected or len(selected) != len(set(selected)) or set(selected) - {j["id"] for j in jobs}:
        raise ValueError("--jobs requires unique registered ids")
    lock = output / "execution.lock"
    with lock.open("x"):
        pass
    active, errors, records = {}, [], {}
    ledger_path = output / "execution.json"
    ledger = {"manifest_sha256": file_sha(output / "manifest.json"), "wall_spent_s": 0.,
              "wall_reserved_s": 0., "peak_rss_bytes": 0, "dispatched": {}}
    previous, reserved, ledger_valid = 0., False, False
    cap = config.get("max_wall_s", 14400)

    def guard():
        processes = [psutil.Process(), *psutil.Process().children(recursive=True)]
        rss = 0
        for process in processes:
            try:
                rss += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        ledger["peak_rss_bytes"] = max(ledger["peak_rss_bytes"], rss)
        now = time.monotonic()
        if (previous + now - started >= cap - LIMITS["publication_reserve_s"] or rss > LIMITS["max_rss_bytes"]
                or any(now - launch >= LIMITS["episode_timeout_s"] for _, _, launch in active.values())):
            raise RuntimeError("Cumulative wall, episode deadline or process-tree RSS limit reached")

    try:
        if ledger_path.exists():
            ledger = read_json(ledger_path)
        if ledger["manifest_sha256"] != file_sha(output / "manifest.json"):
            raise ValueError("Ledger belongs to another plan")
        if (any(type(ledger.get(k)) not in (int, float) or not math.isfinite(ledger[k]) or ledger[k] < 0
                for k in ("wall_spent_s", "wall_reserved_s"))
                or set(ledger["dispatched"]) - {j["id"] for j in jobs}):
            raise ValueError("Invalid cumulative wall accounting or foreign dispatch")
        previous = ledger["wall_spent_s"] + ledger["wall_reserved_s"]
        if previous > cap:
            raise ValueError("Cumulative budget already overspent")
        ledger_valid = True
        for job in jobs:
            entry = ledger["dispatched"].get(job["id"])
            path = output / "jobs" / job["id"] / "result.json"
            if entry is None:
                if path.parent.exists():
                    raise ValueError("Unledgered job directory; never overwrite")
                continue
            if entry["state"] != "complete":
                raise RuntimeError("Unconfirmed dispatch is spent and cannot be rerun")
            if entry["job_sha256"] != value_sha(job):
                raise ValueError("Dispatched job SHA changed")
            records[job["id"]] = load_result(job, output, ledger["manifest_sha256"], entry["sha256"])
        todo = [j for j in jobs if j["id"] in selected and j["id"] not in records]
        if todo and previous + LIMITS["publication_reserve_s"] >= cap:
            raise RuntimeError("Cumulative wall budget exhausted")
        ledger.update(wall_spent_s=previous, wall_reserved_s=cap - previous)
        write_json(ledger_path, ledger)
        reserved = True
        while todo or active:
            guard()
            while todo and len(active) < config.get("workers", 2):
                ready = next((i for i, j in enumerate(todo) if all(
                    ledger["dispatched"].get(k, {}).get("state") == "complete"
                    and records.get(k, {}).get("success") is True for k in j.get("requires_success", []))), None)
                if ready is None:
                    break
                verify_manifest(output)
                guard()
                job = todo.pop(ready)
                ledger["dispatched"][job["id"]] = {"state": "dispatched", "job_sha256": value_sha(job)}
                write_json(ledger_path, ledger)
                guard()
                directory = checked_output(output / "jobs" / job["id"])
                directory.mkdir(parents=True, exist_ok=False)
                write_json(directory / "dispatch.json", {"job": job, "manifest_sha256": ledger["manifest_sha256"]}, exclusive=True)
                process = mp.get_context("spawn").Process(target=_worker, args=(job, output))
                guard()
                process.start()
                active[job["id"]] = (process, job, time.monotonic())
            if not active:
                break  # No selected work can release the remaining prerequisites.
            for key, (process, job, _) in list(active.items()):
                if process.is_alive():
                    continue
                process.join()
                path = output / "jobs" / key / "result.json"
                record = read_json(path)
                records[key] = record
                if process.exitcode != 0 or record.get("complete") is not True or record.get("job") != job:
                    raise RuntimeError(f"Worker failed closed, never retry: {key}")
                load_result(job, output, ledger["manifest_sha256"])
                ledger["dispatched"][key].update(state="complete", sha256=file_sha(path))
                write_json(ledger_path, ledger)
                del active[key]
                guard()
            if active:
                time.sleep(.1)
        verify_manifest(output)
    except Exception as failure:
        errors.append(f"{type(failure).__name__}: {failure}")
    finally:
        seal = time.monotonic()
        for process, _, _ in active.values():
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        try:
            if reserved or ledger_valid:
                for entry in ledger["dispatched"].values():
                    if entry["state"] == "dispatched":
                        entry["state"] = "unconfirmed"
                ledger.update(wall_spent_s=min(cap, previous + seal - started + 60), wall_reserved_s=0., errors=errors)
                report = {"format_version": "climbing_skill_study_v1", "manifest_sha256": ledger["manifest_sha256"],
                    "complete": len(records) == len(jobs) and not errors, "selected_complete": all(k in records for k in selected) and not errors,
                    "records": [{"job": j, "state": ledger["dispatched"].get(j["id"], {}).get("state", "unattempted"),
                                 "result": records.get(j["id"])} for j in jobs], "errors": errors, "ledger": ledger}
                write_json(output / "results.json", report)
                write_json(ledger_path, ledger)
                if time.monotonic() - seal >= 60:
                    errors.append("Publication exceeded its prepaid 60-second allowance; remaining budget spent")
                    ledger["wall_spent_s"] = cap
                    report.update(complete=False, selected_complete=False)
                    write_json(ledger_path, ledger)
                    write_json(output / "results.json", report)
        finally:
            lock.unlink()
    return not errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/climbing_skill_experiments.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/climbing-skills")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-native", action="store_true")
    parser.add_argument("--jobs", nargs="+")
    args = parser.parse_args(argv)
    try:
        output = checked_output(args.output)
        if args.plan:
            if args.jobs or args.authorize_native:
                raise ValueError("Plan freezes every job without native authorization")
            manifest = build_manifest(args.config, output)
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / "manifest.json", manifest, exclusive=True)
        else:
            if not args.authorize_native:
                raise ValueError("--resume requires --authorize-native")
            manifest = verify_manifest(output)
            if Path(manifest["config_path"]) != args.config.absolute():
                raise ValueError("Resume config differs from frozen config")
            return 0 if run_jobs(output, args.jobs) else 1
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as failure:
        parser.exit(1, f"validate_climbing_skills: {failure}\n")
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    raise SystemExit(main())
