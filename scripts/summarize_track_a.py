#!/usr/bin/env python3
"""Read-only stopped Track A audit, using only stdlib and NumPy file analysis.

No application imports, status API, subprocesses, physics, actor or driver calls.
Publication is opt-in, exclusive, and outside all experiment accounts. Every input
is SHA-256 authenticated once per invocation, then checked by inode/stat stamps.
Missing/nonfinite measurements become JSON null, never a fabricated zero.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ACCOUNT = ROOT / "outputs/macro2-research-mode-v3"
AUTH = ROOT / "configs/macro2_research_mode_authorization_v3.json"
OUTPUT = ROOT / "outputs/track-a-transfer-audit-v1"
AUTH_SHA256 = "a5dec761b1f8a55a861a13411261cf8db74ad1d9bc346563f7589d35d58fdda1"
TERMINAL = "a8bd6dbccb34426088d9c9ae90d9f451"
MEAN = "806487ad356e4ca9b48f01fa808694bd"
GPU_QUAL = "93e1f3faffce4d4184efdb7da2304588"
COUNTERS = ("episodes", "evaluation", "teacher", "policy_decisions", "native_intervals", "optimizer_updates")
QUOTA_FORMULA = dict(defaults=dict.fromkeys(COUNTERS, 0), pose_opt=dict(optimizer_updates="updates"),
    gpu_validate=dict(policy_decisions="32*decisions*nworld"), gpu_eval=dict(policy_decisions="8*decisions*nworld"),
    gpu_train=dict(policy_decisions="nworld*(updates*horizon+2*500)", optimizer_updates="4*updates"),
    native_qual=dict(episodes=1, native_intervals=30000, policy_decisions="decisions"), video_export={})
STAMP = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
FAILURES = {0: "success", 1: "nonfinite", 2: "infeasible_or_ROM", 3: "speed", 4: "grasp_lifecycle",
    5: "unexpected_contact", 6: "stance_foot_slip", 7: "forbidden_recontact", 8: "unused",
    9: "base_horizon", 10: "wall_or_lost_foot", 11: "actuation", 12: "controller",
    13: "illegitimate_support_or_nonfinite_torque", 14: "task_not_qualified_at_horizon"}
CRITERION = dict(epochs=["applied", "endpoint"], selected_hand_active_equalities=0, selected_hand_rows=0,
    relevant_collision_and_assembled_contacts=0, source_gap_m_strictly_greater_than=0.0002,
    selected_load_and_resultant_N_at_most=1.0, continuous_legitimate_three_supports_s_at_least=0.5,
    unintended_stance_foot_slip_m_s_at_most=0.01, target_reference_feasible_both_epochs=True,
    original_stability_ROM_actuator_speed_friction_lifecycle_guards=True,
    stability_limits=dict(root_linear_m_s=0.02, root_angular_rad_s=0.05, joint_rad_s=0.1),
    failure_speed_limits=dict(root_linear_m_s=0.1, root_angular_rad_s=0.5, joint_rad_s=1.0),
    reference_rate_limit_rad_s=0.125, GPU_ROM_quantization_tolerance_rad=2e-6,
    GPU_force_tolerance_N=1e-4, Native_force_tolerance_N=1e-6, GPU_required_foot_normal_N_strictly_greater_than=5.)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked(path, directory=False):
    path = Path(path).absolute()
    require(path == path.resolve(strict=True), "Noncanonical/symlink evidence: " + str(path))
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
            "Nonregular/linked evidence: " + str(path))
    return path


def safe_name(name):
    require(isinstance(name, str) and name and not PurePosixPath(name).is_absolute()
            and str(PurePosixPath(name)) == name and ".." not in PurePosixPath(name).parts
            and "\\" not in name, "Unsafe relative evidence name")
    return name


def stamp(info):
    return tuple(getattr(info, key) for key in STAMP)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON key: " + key)
            result[key] = value
        return result
    with checked(path).open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=pairs)


def inventory(directory):
    directory = checked(directory, directory=True)
    files, directories, pending = [], [], [directory]
    while pending:
        parent = pending.pop()
        with os.scandir(parent) as children:
            for entry in children:
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    checked(path, directory=True)
                    directories.append(str(path.relative_to(directory)))
                    pending.append(path)
                else:
                    files.append(str(checked(path).relative_to(directory)))
    return dict(files=sorted(files), directories=sorted(directories))


class Evidence:
    def __init__(self):
        self.entries = {}
        self.started = self.last_progress = time.monotonic()
        self.bytes_hashed = 0

    def pin(self, path, expected=None):
        path = checked(path)
        before = stamp(path.lstat())
        if expected is not None:
            require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected), "Invalid SHA-256")
        cached = self.entries.get(str(path))
        if cached is not None:
            require(before == cached[0], "Evidence changed after authentication: " + str(path))
            digest = cached[1]
        else:
            digest = hashlib.sha256()
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
            try:
                require(stamp(os.fstat(fd)) == before, "Evidence changed before hash open")
                size = 0
                while block := os.read(fd, 4 * 1024**2):
                    digest.update(block)
                    size += len(block)
                    require(size <= before[4], "Evidence grew during authentication")
                require(size == before[4] and stamp(os.fstat(fd)) == before and stamp(path.lstat()) == before,
                        "Evidence changed during authentication: " + str(path))
            finally:
                os.close(fd)
            digest = digest.hexdigest()
            self.entries[str(path)] = before, digest
            self.bytes_hashed += size
        require(expected is None or digest == expected, "SHA-256 mismatch: " + str(path))
        if time.monotonic() - self.last_progress > 15:
            self.last_progress = time.monotonic()
            print(json.dumps(dict(stage="authenticate", files=len(self.entries), bytes=self.bytes_hashed,
                elapsed_s=round(self.last_progress-self.started, 3))), file=sys.stderr, flush=True)
        return digest

    def json(self, path):
        self.pin(path)
        value = read_json(path)
        self.pin(path)
        return value

    def verify_stamps(self):
        for path, (expected, _) in self.entries.items():
            require(stamp(checked(path).lstat()) == expected, "Authenticated evidence changed: " + path)


def ledger_rows(path):
    """Exactly two SELECTs; no PRAGMA, transactions, recovery or application API."""
    path = checked(path)
    for suffix in ("-wal", "-shm", "-journal"):
        require(not os.path.lexists(str(path) + suffix), "SQLite sidecar present: " + str(path) + suffix)
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in
            (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ) else sqlite3.SQLITE_DENY)
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        jobs = [(identity, json.loads(payload)) for identity, payload in
                db.execute("SELECT id,payload FROM jobs ORDER BY rowid")]
    finally:
        db.close()
    return metadata, jobs


def quota(config):
    require(config.get("quota_contract") == "task_driven_support_quota_v1"
            and type(config.get("quota_version")) is int and config["quota_version"] == 1, "Wrong quota identity")
    for key in ("updates", "decisions", "nworld", "horizon"):
        require(type(config.get(key)) is int and config[key] >= 0, "Invalid quota operand: " + key)
    q, mode = dict.fromkeys(COUNTERS, 0), config["mode"]
    require(mode in QUOTA_FORMULA and mode != "defaults", "Unknown quota mode")
    if mode == "pose_opt":
        q["optimizer_updates"] = config["updates"]
    elif mode in ("gpu_validate", "gpu_eval"):
        q["policy_decisions"] = (32 if mode == "gpu_validate" else 8)*config["decisions"]*config["nworld"]
    elif mode == "gpu_train":
        q.update(policy_decisions=config["nworld"]*(config["updates"]*config["horizon"]+1000),
                 optimizer_updates=4*config["updates"])
    elif mode == "native_qual":
        q.update(episodes=1, native_intervals=30000, policy_decisions=config["decisions"])
    return q


def resource_totals(jobs):
    unknown = [j["id"] for j in jobs if j.get("actual_resources") is None]
    totals = {}
    for key in COUNTERS:
        known = sum(j["actual_resources"][key] for j in jobs if j.get("actual_resources") is not None)
        totals[key] = dict(reserved=sum(j["quota"][key] for j in jobs), actual_known=known,
                          actual_total=None if unknown else known, unknown_jobs=unknown)
    return dict(charged_runtime_s=sum(j["charged_runtime_s"] for j in jobs), counters=totals)


def verify_job(evidence, account, job, authority_sha, archive_cache):
    identity, config, details = job["id"], job["config"], job["details"]
    require(re.fullmatch("[0-9a-f]{32}", identity) and job["output"] == str(account / identity)
            and job["authorization_sha256"] == authority_sha and job["state"] in ("succeeded", "failed", "cancelled", "uncertain"),
            "Job identity/authority/final state mismatch")
    require(job["quota"] == quota(config), "Quota formula mismatch: " + identity)
    fingerprint = hashlib.sha256(json.dumps(dict(config=config, sources=job["sources"]), sort_keys=True).encode()).hexdigest()
    require(fingerprint == job["fingerprint"], "Source/config fingerprint mismatch")
    directory = account / identity
    require(evidence.json(directory / "supervisor.json") == job, "Supervisor receipt/ledger mismatch")
    request = evidence.json(directory / "request.json")
    require(all(request.get(k) == job.get(k) for k in ("id", "output", "config", "quota", "sources",
        "fingerprint", "authorization_sha256", "runtime_cap_s")), "Request/ledger mismatch")
    files = details["files"]
    require("supervisor.json" not in files and {"request.json", "source.zip", "sourcezip.json"} <= files.keys(),
            "Missing source/request seals or self-sealed supervisor")
    for name, digest in files.items():
        evidence.pin(directory / safe_name(name), digest)
    bundle = evidence.json(directory / "sourcezip.json")
    require(bundle == dict(schema="long_stage2_sourcezip_v1", sources=job["sources"], sha256=files["source.zip"]),
            "Source archive manifest mismatch")
    archive_digest = files["source.zip"]
    if archive_digest not in archive_cache:
        with zipfile.ZipFile(directory / "source.zip") as archive:
            members = archive.infolist()
            require(len(members) == len(job["sources"]) and {m.filename for m in members} == set(job["sources"]),
                    "Source archive inventory mismatch")
            for member in members:
                safe_name(member.filename)
                require(not member.flag_bits & 1 and member.file_size <= 32*1024**2, "Unsafe source member")
                require(hashlib.sha256(archive.read(member)).hexdigest() == job["sources"][member.filename],
                        "Archived source member mismatch")
        archive_cache[archive_digest] = job["sources"]
    require(archive_cache[archive_digest] == job["sources"], "Conflicting archive source inventory")
    actual = job.get("actual_resources")
    require(actual == details.get("actual_resources"), "Actual resource receipts disagree")
    if actual is not None:
        require(set(actual) == set(COUNTERS) and all(type(v) is int and 0 <= v <= job["quota"][k]
                for k, v in actual.items()), "Invalid actual resource counters")
    result = evidence.json(directory / "result.json") if "result.json" in files else None
    if result is not None:
        require(result.get("actual_resources") == actual, "Worker actual resource receipt mismatch")
    require(job["state"] != "succeeded" or result is not None and result.get("complete") is True,
            "Successful job without complete sealed result")
    for key in ("runtime_cap_s", "charged_runtime_s"):
        require(type(job[key]) in (int, float) and math.isfinite(job[key]) and job[key] >= 0, "Invalid runtime")
    return result


def finite_stats(values):
    array = np.asarray(values, dtype=np.float64).ravel()
    finite = array[np.isfinite(array)]
    return dict(minimum=float(finite.min()) if finite.size else None,
                maximum=float(finite.max()) if finite.size else None,
                mean=float(finite.mean()) if finite.size else None,
                finite_values=int(finite.size), missing_nonfinite_values=int(array.size-finite.size))


def wilson(successes, count):
    require(type(successes) is int and type(count) is int and 0 <= successes <= count, "Invalid Wilson counts")
    if not count:
        return [None, None]
    z = 1.959963984540054
    denominator = 1 + z*z/count
    center = (successes/count + z*z/(2*count))/denominator
    radius = z*math.sqrt(successes/count*(1-successes/count)/count + z*z/(4*count*count))/denominator
    return [0. if successes == 0 else max(0., center-radius), 1. if successes == count else min(1., center+radius)]


def duration_max(mask, times, max_gap=math.inf):
    """Observed run span, not number of samples times dt; first sample earns 0."""
    start, longest, previous = None, 0., None
    for good, at in zip(mask, times):
        if previous is not None and at-previous > max_gap:
            start = None
        if good:
            start = at if start is None else start
            longest = max(longest, at-start)
        else:
            start = None
        previous = at
    return float(longest)


def active_action_metrics(actions, weights):
    actions, weights = np.asarray(actions, float), np.asarray(weights, float)
    require(actions.ndim == 2 and actions.shape[1] == 10 and weights.shape == actions.shape[:1]
            and np.all(np.isfinite(weights)) and np.all(weights >= 0), "Invalid active action trace/weights")
    live = weights > 0
    a, w = actions[live], weights[live]
    complete = bool(a.size and np.isfinite(a).all())
    total = float(w.sum())
    return dict(active_channels=10, measured_intervals=int(live.sum()), duration_s=total,
        mean_absolute=float(np.sum(np.abs(a)*w[:, None])/(10*total)) if complete else None,
        RMS=float(np.sqrt(np.sum(a*a*w[:, None])/(10*total))) if complete else None,
        maximum_absolute=float(np.max(np.abs(a))) if complete else None,
        saturated_channel_time_fraction=float(np.sum((np.abs(a) >= .999)*w[:, None])/(10*total)) if complete else None,
        any_channel_saturated_time_fraction=float(np.sum(np.any(np.abs(a) >= .999, axis=1)*w)/total) if complete else None,
        missing_nonfinite_values=int(np.count_nonzero(~np.isfinite(a))), saturation_threshold_absolute=0.999)


def release_frame(gaps, resultants, contacts, active, rows, supports, stable, slip):
    """All arguments describe BOTH epochs; NaNs or missing values cannot pass."""
    numeric = np.concatenate([np.asarray(x, float).ravel() for x in (gaps, resultants, contacts, active, rows, supports, slip)])
    return bool(np.isfinite(numeric).all() and np.all(np.asarray(gaps) > .0002)
        and np.all((np.asarray(resultants) >= 0) & (np.asarray(resultants) <= 1.))
        and np.all(np.asarray(contacts) == 0) and np.all(np.asarray(active) == 0)
        and np.all(np.asarray(rows) == 0) and np.asarray(supports).shape == (2, 3)
        and np.all(supports) and stable and np.all(np.asarray(slip) <= .01))


def task_quality(row):
    fields = ("phase_work_J", "motor_torque_squared_Nm2_s", "phase_jerk_squared_rad2_s5", "phase_saturation_s")
    values = {}
    for key in fields:
        data = np.asarray(row.get(key, [None]), float)
        values[key] = float(data.sum()) if np.isfinite(data).all() else None
    return dict(absolute_work_J=values["phase_work_J"], torque_squared_Nm2_s=values["motor_torque_squared_Nm2_s"],
        jerk_squared_rad2_s5=values["phase_jerk_squared_rad2_s5"],
        actuator_saturation_motor_seconds=values["phase_saturation_s"], phase_duration_s=row.get("phase_duration_s"),
        scope="task_only_all_phases_including_prepare_phase_not_source_preparation; integration_level_counters")


def gpu_row(row, arrays, prefix, layout, equalities):
    world = row["world"]
    def trace(name):
        return np.asarray(arrays[prefix+"_"+name][:, world], float)
    intervals = trace("metric_intervals")
    keep = np.r_[True, np.diff(intervals) > 0]
    ticks = intervals[keep]
    observations = trace("policy_observation")[keep]
    def metric(name):
        return trace("metric_"+name)[keep]
    def obs(name):
        lo, hi = layout[name]
        return observations[:, lo:hi]
    require(np.all(np.diff(ticks) > 0) and ticks[-1] == row["intervals"], "Trace interval/final row mismatch")
    for name in ("task_window_s", "separation_window_s", "duration_s"):
        require(np.isclose(metric(name)[-1], row[name], atol=1e-7), "Trace/row counter mismatch: " + name)
    times = ticks*.002
    selected = row["moving"]
    require(selected == 0, "This preregistered summary requires LEFT_HAND release")
    applied_force, endpoint_force = metric("applied_forces_N"), metric("endpoint_forces_N")
    resultants = np.stack((np.linalg.norm(applied_force, axis=2), np.linalg.norm(endpoint_force, axis=2)), axis=1)
    gaps = np.stack((metric("applied_source_gap_m"), metric("endpoint_source_gap_m")), axis=1)
    contacts = np.stack((metric("applied_assembled_contacts"), metric("endpoint_assembled_contacts")), axis=1)
    hand_active, hand_rows = obs("hand_active")[:, selected], obs("hand_rows")[:, selected]*3
    slips, friction = obs("foot_slip"), obs("friction_utilization")
    support = (metric("applied_support_valid") == 1) & (metric("endpoint_support_valid") == 1)
    noeq = np.all(trace("eq_active")[keep][:, equalities] == 0, axis=1) & (hand_active == 0) & (hand_rows == 0)
    clear = (np.all(gaps[:, :, selected] > .0002, axis=1) & np.all(resultants[:, :, selected] <= 1., axis=1)
        & np.all(contacts[:, :, selected] == 0, axis=1) & noeq)
    active = metric("active_contacts") == 1
    legitimate = support & np.all(active[:, 1:], axis=1)
    first_clear = np.flatnonzero(clear & (ticks > 0))
    before = int(first_clear[0]-1) if len(first_clear) and first_clear[0] > 1 else None
    first_detached = np.flatnonzero(noeq & (ticks > 0))
    before_detached = int(first_detached[0]-1) if len(first_detached) and first_detached[0] > 1 else None
    # Snapshot zero's metric forces are placeholders. Baseline is the first APPLIED load.
    baseline = row["force_baseline_N"][selected] if row.get("force_baseline_available") else None
    initial_endpoint = float(obs("hand_load")[0, selected]*850.)
    action = trace("metric_raw_action")[1:]
    weights = np.diff(intervals)*.002
    action_metrics = active_action_metrics(action, weights)
    outgoing = trace("actual_carrier_action")[:-1, :10]
    live = weights > 0
    action_metrics["outgoing_carrier_agrees_with_recorded_raw"] = bool(np.allclose(
        np.clip(outgoing[live], -1., 1.), action[live], atol=1e-7))
    qpos, qvel, ranges = obs("qpos")[:, 7:], obs("qvel"), obs("ranges").reshape(-1, 25, 2)
    margin = np.minimum(qpos-ranges[:, :, 0], ranges[:, :, 1]-qpos)
    slip_max = finite_stats(slips[1:])["maximum"]
    window = metric("task_window_s")
    separation = metric("separation_window_s")
    strict = bool(row.get("success") is True and row.get("physical_valid") is True and row.get("task_success") is True
        and row.get("failure") == 0 and row.get("source_preparation_valid") is True
        and row.get("both_epochs_support_valid") is True and not row.get("operational_abort", True)
        and row.get("task_qualified") is True and row.get("task_window_s", -1) >= .5
        and row.get("separation_window_s", -1) >= .5 and clear[-1] and legitimate[-1]
        and row.get("applied_target_reference_feasible") is True and row.get("endpoint_target_reference_feasible") is True
        and slip_max is not None and slip_max <= .01)
    return dict(world=world, start_id=row["start_id"], recorded_success=row["success"], physical_valid=row["physical_valid"],
        failure_code=row["failure"], failure=FAILURES.get(row["failure"], "unknown"), strict_stage2_success=strict,
        actual_task_duration_s=row["actual_duration_s"], match_signature=row["match_signature"],
        initial_selected_load_N=baseline, initial_endpoint_hand_load_N=initial_endpoint,
        prerelease_sample_time_s=float(times[before]) if before is not None else None,
        prerelease_selected_resultant_N=resultants[before, :, selected].tolist() if before is not None else None,
        prerelease_scope="last_recorded_sample_before_contact_free_gap_criterion_not_before_equality_removal",
        predetachment_sample_time_s=float(times[before_detached]) if before_detached is not None else None,
        predetachment_selected_resultant_N=resultants[before_detached, :, selected].tolist() if before_detached is not None else None,
        predetachment_scope="last_recorded_sample_before_first_zero_selected_equalities_and_rows; 20ms_resolution",
        prerelease_missing_reason=None if before is not None else
            "no_prerelease_sample" if len(first_clear) else "no_recorded_contact_free_release",
        selected_resultant_N=finite_stats(resultants[1:, :, selected]), all_limb_resultant_N=finite_stats(resultants[1:]),
        stance_foot_slip_m_s=finite_stats(slips[1:]), stance_foot_friction_utilization=finite_stats(friction[1:]),
        source_clearance_m=finite_stats(gaps[1:, :, selected]),
        contact_free_legitimate_support_observed_run_s=duration_max((clear & legitimate)[1:], times[1:], .0200001),
        contact_free_stable_legitimate_support_integration_max_s=float(separation.max()),
        strict_task_integration_max_s=float(window.max()), strict_task_integration_final_s=float(window[-1]),
        final_selected_gap_m=gaps[-1, :, selected].tolist(), final_selected_resultant_N=resultants[-1, :, selected].tolist(),
        final_selected_assembled_contacts=contacts[-1, :, selected].tolist(), final_selected_no_equalities_or_rows=bool(noeq[-1]),
        final_legitimate_three_supports=bool(legitimate[-1]),
        ROM_margin_rad=finite_stats(margin), normalized_actuator_torque=finite_stats(np.abs(obs("torque"))),
        joint_speed_rad_s=finite_stats(np.abs(qvel[:, 6:])), root_linear_speed_m_s=finite_stats(np.linalg.norm(qvel[:, :3], axis=1)),
        root_angular_speed_rad_s=finite_stats(np.linalg.norm(qvel[:, 3:6], axis=1)),
        reference_rate_rad_s=finite_stats(np.abs(metric("reference_rate"))),
        action=action_metrics, quality=task_quality(row), target_acquired=row.get("target_acquired"),
        metric_scope="GPU extrema are 20ms recorded endpoints/last-applied samples; timers/integrals are 2ms counters; frozen tail removed")


def summarize_gpu(document, traces, model, evaluation=False):
    groups = document["arms" if evaluation else "trials"]
    if evaluation:
        layout = document["contracts"]["observation"]["layout"]
        require(set(groups) == {"zero", "positive", "ppo", "frozen_prior", "random"}, "Missing evaluation arm")
        require(set(document["catalog_trials"]) == set(groups) and all(
            [{field: value for field, value in row.items() if field != "batch"}
                for row in document["catalog_trials"][k]["metrics"]] == groups[k]["metrics"]
            for k in groups), "Catalog/display rows disagree")
    else:
        # This saved qualification uses the same pinned 636-wide encoder.
        layout = {"hand_active": [525, 527], "hand_rows": [527, 529], "foot_slip": [311, 327],
            "friction_utilization": [493, 509], "hand_load": [291, 293], "qpos": [64, 96],
            "qvel": [96, 127], "ranges": [375, 425], "torque": [350, 375]}
    xml = ET.parse(checked(model)).getroot()
    equalities = [i for i, node in enumerate(xml.find("equality")) if node.get("site1") == "left_hand_site"]
    require(len(equalities) == 4, "Unexpected saved grasp equality ABI")
    result, signatures = {}, []
    initial = None
    with np.load(checked(traces), allow_pickle=False) as arrays:
        for arm, group in groups.items():
            rows = group["metrics"]
            require(len(rows) == 6 and [r["world"] for r in rows] == list(range(6)), "Require every indexed world")
            prefix = arm if arm+"_qpos" in arrays.files else "batch_0_"+arm
            own = [gpu_row(row, arrays, prefix, layout, equalities) for row in rows]
            signature = [r["match_signature"] for r in rows]
            signatures.append(signature)
            state = {k: arrays[prefix+"_"+k][0] for k in ("qpos", "qvel", "eq_active", "policy_observation")}
            if initial is None:
                initial = state
            require(all(np.array_equal(state[k], initial[k]) for k in state), "Arms differ in recorded initial states")
            successes = sum(r["strict_stage2_success"] for r in own)
            result[arm] = dict(label={"ppo": "NN32 mean", "frozen_prior": "NN16 mean",
                "random": "state-independent zero-mean latent Gaussian", "positive": "independent positive", "zero": "zero motor intent"}[arm],
                rows=own, successes=successes, recorded_successes=sum(r["success"] for r in rows),
                physical_valid=sum(r["physical_valid"] for r in rows), total=len(own), Wilson95=wilson(successes, len(own)),
                failure_histogram=dict(Counter(str(r["failure_code"]) for r in own)),
                policy_sampling=group.get("policy_sampling"), policy_sampling_seed=group.get("policy_sampling_seed"),
                state_independent=group.get("state_independent"))
    require(all(s == signatures[0] for s in signatures), "Matched-state signatures differ between arms")
    return dict(arms=result, matched_signatures_equal=True, recorded_initial_state_arrays_equal=True,
        distinct_start_state_signatures=len({r["start_state_sha256"] for r in signatures[0]}),
        authored_start_ids=sorted({r["start_id"] for r in next(iter(groups.values()))["metrics"]}),
        Wilson_scope="descriptive_only; six indexed worlds on three authored starts; deterministic matched states are not independent trials",
        criterion=CRITERION)


def summarize_native(job, result, samples_path):
    """Stream saved two-epoch measurements; never construct a native model."""
    vectors, masks, times, indices, actions, prior = [], [], [], [], [], None
    initial, prerelease, predetachment, first_release, detached = None, None, None, False, False
    epoch_final = None
    xml = ET.parse(checked(Path(samples_path).parent / "model.xml")).getroot()
    ranges = np.asarray([[float(x) for x in node.get("range").split()] for node in
        xml.findall(".//worldbody//joint") if node.get("type") == "hinge"])
    if xml.find("compiler").get("angle", "degree") == "degree":
        ranges = np.deg2rad(ranges)
    require(ranges.shape == (25, 2), "Unexpected saved Native joint ABI")
    work, effort, jerk, saturation = 0., 0., 0., 0.
    with checked(samples_path).open() as stream:
        for line in stream:
            sample = json.loads(line)
            if sample["stage"] != "task" or not sample.get("integrated"):
                continue
            at = (sample["task_interval_index"]+1)*.002
            indices.append(sample["task_interval_index"])
            epochs = [sample[k] for k in ("applied", "endpoint")]
            gaps = [ep["source_gap_m"][0] for ep in epochs]
            loads = [max(ep["resultant_N"][0], ep["loads_N"][0]) for ep in epochs]
            contacts = [max(ep["collision_counts"][0], ep["assembled_counts"][0]) for ep in epochs]
            active = [ep["hand_active_counts"][0] for ep in epochs]
            rows = [ep["hand_rows"][0] for ep in epochs]
            supports = [ep["support_valid"][1:] for ep in epochs]
            slip = [ep["feet"][foot]["tangential_speed_max_m_s"] for ep in epochs for foot in ("LEFT_FOOT", "RIGHT_FOOT")]
            friction = [ep["feet"][foot]["sensor"]["friction_utilization"] for ep in epochs for foot in ("LEFT_FOOT", "RIGHT_FOOT")]
            clear = release_frame(gaps, loads, contacts, active, rows, supports, sample["stable"], slip)
            if initial is None:
                initial = loads
            if clear and not first_release:
                prerelease = prior
                first_release = True
            noeq = all(v == 0 for v in (*active, *rows))
            if noeq and not detached:
                predetachment = prior
                detached = True
            prior = dict(time_s=at, selected_load_N=loads)
            limits = np.asarray(sample["motor_limits_Nm"], float)
            normalized = np.max(np.abs(np.asarray(sample["motor_applied_torque_Nm"])/limits))
            qpos = np.asarray(sample["actual_qpos"])[7:]
            margin = np.min(np.minimum(qpos-ranges[:, 0], ranges[:, 1]-qpos))
            vectors.append([*loads, *gaps, max(slip), max(friction), normalized,
                np.max(np.abs(sample["reference_rate"])), np.max(np.abs(np.asarray(sample["actual_qvel"])[6:])), margin,
                max(v for ep in epochs for v in ep["resultant_N"])])
            actions.append(sample["action"])
            work += float(np.abs(sample["work_J"]).sum())
            effort += float(np.square(sample["motor_applied_torque_Nm"]).sum())*.002
            jerk += float(np.square(sample["jerk_rad_s3"]).sum())*.002
            saturation += float(np.asarray(sample["saturation"]).sum())*.002
            masks.append(clear)
            times.append(at)
            epoch_final = dict(gaps_m=gaps, selected_load_N=loads, collision_assembled_max=contacts, hand_active=active,
                hand_rows=rows, legitimate_supports=supports)
    require(bool(indices) and all(b > a for a, b in zip(indices, indices[1:])), "Native trace order invalid")
    values = np.asarray(vectors)
    evidence = result["evidence"]
    contiguous = indices == list(range(result["task_intervals"]))
    strict = bool(result["physical_valid"] and result["task_success"] and result["success"] and evidence["task_window_s"] >= .5
        and evidence["released_now"] and evidence["valid"] and evidence["stable"] and masks[-1]
        and evidence["applied_target_reference_feasible"] and evidence["endpoint_target_reference_feasible"]
        and values[:, 4].max() <= .01 and contiguous)
    return dict(job=job["id"], start_id=result["start_id"], control=result["control"], learned_inference=result["learned_inference"],
        recorded_success=result["success"], physical_valid=result["physical_valid"], strict_stage2_success=strict,
        actual_task_duration_s=result["actual_task_duration_s"], source_preparation_intervals=result["source_preparation_intervals"],
        task_intervals=result["task_intervals"], saved_task_samples=len(indices), every_task_interval_saved=contiguous,
        initial_selected_load_N=initial, prerelease=prerelease, predetachment=predetachment,
        prerelease_scope="before_first_contact_free_stable_legitimate_sample; predetachment_is_before_both_epochs_have_zero_equalities_and_rows",
        selected_load_N=finite_stats(values[:, :2]), all_limb_resultant_N=finite_stats(values[:, 10]),
        source_clearance_m=finite_stats(values[:, 2:4]), stance_foot_slip_m_s=finite_stats(values[:, 4]),
        friction_utilization=finite_stats(values[:, 5]), normalized_actuator_torque=finite_stats(values[:, 6]),
        reference_rate_rad_s=finite_stats(values[:, 7]), joint_speed_rad_s=finite_stats(values[:, 8]),
        ROM_margin_rad=finite_stats(values[:, 9]), action=active_action_metrics(actions, np.full(len(actions), .002)),
        continuous_contact_free_stable_legitimate_support_observed_s=duration_max(masks, times, .0020001),
        strict_task_integration_final_s=evidence["task_window_s"], final=epoch_final,
        quality=dict(intervals=len(indices), duration_s=len(indices)*.002, absolute_work_J=work if contiguous else None,
            torque_squared_Nm2_s=effort if contiguous else None, jerk_squared_rad2_s5=jerk if contiguous else None,
            actuator_saturation_motor_seconds=saturation if contiguous else None,
            scope="recomputed_sum_of_saved_task_intervals_only; quality.all_in_original_also_includes_source_preparation_and_is_not_used"),
        scope="saved_native_task_intervals_only; source_preparation_excluded; original_native_guards_not_reexecuted")


def monitor_snapshot(document):
    last, terminal = document.get("last_sample", {}), document.get("terminal_sample", {})
    def sample(value):
        keys = ("sample_begin_ns", "sample_end_ns", "publish_ns", "phase", "phase_evidence", "pid", "process_start",
            "owner_pid", "owner_start", "guardian_pid", "guardian_start", "diag_pid", "diag_start", "mandatory_valid",
            "census_complete", "good_sequence", "last_good_sample_begin_ns", "failure_count", "failure", "unsafe_resources",
            "owned", "event", "cleanup_complete", "rss_bytes", "gpu", "memory", "peaks")
        result = {k: value.get(k) for k in keys}
        result["duration_s"] = (value["sample_end_ns"]-value["sample_begin_ns"])/1e9 if value else None
        result["phase_durations_ms"] = [{"phase": p["phase"], "duration_ms": (p["end_ns"]-p["begin_ns"])/1e6}
                                          for p in value.get("phase_evidence", [])]
        return result
    return dict(last_good=sample(last), terminal=sample(terminal), cleanup=document.get("cleanup"),
        maximum_sample_age_s=document.get("maximum_sample_age_ns", math.nan)/1e9,
        maximum_watchdog_gap_ms=document.get("maximum_watchdog_gap_ns", math.nan)/1e6,
        optional_diagnostics_stale=document.get("optional_diagnostics_stale"),
        classification="repeated_incomplete_mandatory_census" if terminal.get("census_complete") is False else "late_mandatory_observation",
        terminal_is_valid_measurement=terminal.get("mandatory_valid") is True,
        causal_limit="phases/token gaps are observations, not syscall tracing or proof of a particular blocker")


def analyze(*, verify_history=True):
    evidence = Evidence()
    evidence.pin(AUTH, AUTH_SHA256)
    rules = evidence.json(AUTH)
    history = rules["old_account_sha256"]
    require(rules["schema"] == "research_local_v3" and rules["authorization_id"] == ACCOUNT.name
            and rules["quota_formula"] == QUOTA_FORMULA, "Wrong stopped authority/quota formula")
    own_inventory = inventory(ACCOUNT)
    for name in own_inventory["files"]:
        evidence.pin(ACCOUNT / name)
    metadata, raw = ledger_rows(ACCOUNT / "ledger.sqlite3")
    require(metadata["authorization_sha256"] == AUTH_SHA256 and len({i for i, _ in raw}) == len(raw), "Ledger binding/identity mismatch")
    jobs, results, archives = [], {}, {}
    for identity, job in raw:
        require(job["id"] == identity, "Ledger payload identity mismatch")
        results[identity] = verify_job(evidence, ACCOUNT, job, AUTH_SHA256, archives)
        jobs.append(job)
    stop = evidence.json(ACCOUNT / "STOP.json")
    terminal = jobs[-1]
    require(stop["schema"] == "research_v3_hard_stop" and stop["job"] == terminal["id"] == TERMINAL
        and terminal["state"] == "failed" and terminal["actual_resources"] is None
        and terminal["details"]["failure_category"] == "hard_stop" and terminal["details"]["reason"] == stop["reason"]
        and terminal["runtime_cap_s"] == terminal["charged_runtime_s"] == 3600., "Terminal hard stop/charge mismatch")
    require(results[TERMINAL] is None and not (ACCOUNT / TERMINAL / "traces.npz").exists(), "Unexpected terminal scientific result")
    rows = []
    for job in jobs:
        config, details = job["config"], job["details"]
        require(job["runtime_cap_s"] <= rules["native_per_job_runtime_s" if config["mode"] == "native_qual" else "per_job_runtime_s"],
                "Runtime cap exceeds authority")
        rows.append({k: job[k] for k in ("id", "state", "quota", "runtime_cap_s", "charged_runtime_s", "actual_resources")} |
            dict(config={k: config.get(k) for k in ("operation", "mode", "import_key", "candidate", "native_control", "policy_sampling",
                "policy_sampling_seed", "nworld", "decisions", "updates", "horizon_s")},
                failure_category=details.get("failure_category"), reason=details.get("reason"),
                cleanup_verified=details.get("cleanup_verified"), sealed_files=len(details["files"]),
                resource_peaks=evidence.json(ACCOUNT / job["id"] / "resource-peaks.json")
                    if (ACCOUNT / job["id"] / "resource-peaks.json").exists() else None,
                result_present=results[job["id"]] is not None,
                traces_present=(ACCOUNT / job["id"] / "traces.npz").exists()))
    imports = []
    for job in jobs:
        if job["config"]["operation"] != "import":
            continue
        provenance = evidence.json(ACCOUNT / job["id"] / "provenance.json")
        source = provenance["source"]
        require(provenance["import_job"] == job["id"] and provenance["import_key"] == job["config"]["import_key"]
            and provenance["old_producer_promoted"] is False and provenance["inherited_qualification"] is False
            and provenance["fresh_RL_training"] is False, "Invalid frozen import provenance")
        require(all(history.get(str(Path(source["output"]) / name)) == digest for name, digest in source["files"].items()),
                "Import historical files disagree with authority")
        checkpoint = source.get("checkpoint")
        state_sha = None
        if checkpoint:
            for name in ("manifest.json", "state.npz"):
                relative = checkpoint+"/"+name
                require(job["details"]["files"][relative] == source["files"][relative], "Frozen data copy differs from historical bytes")
            state_sha = source["files"][checkpoint+"/state.npz"]
            expected = {"nn32": "86b9d99a35c39a56b2690fc20d380487b311e7b1ae144407e248a2deceaa97df",
                "nn16": "5b4b7584f9d025efb224de3b93bad71af956ed8f55c6969be4c2630fd2824f5e",
                "reach20_init": "c8460a1de900a771688d3240330b2d22369aec1299d251e2861c46fe3e7a59a6"}
            require(state_sha == expected[job["config"]["import_key"]], "Wrong frozen numeric state")
        imports.append(dict(job=job["id"], key=job["config"]["import_key"], historical_source=source["output"],
            historical_job=source["job"], historical_checkpoint=source.get("checkpoint"),
            state_sha256=state_sha, inherited_qualification=False, fresh_RL_training=False))
    evaluation = evidence.json(ACCOUNT / MEAN / "evaluation.json")
    require(evaluation["complete"] and evaluation["catalog_complete"] and evaluation["policy_sampling"] == "mean",
            "Incomplete or non-mean evaluation")
    require(results[MEAN]["arms"] == evaluation["arms"], "Evaluation/worker result rows disagree")
    mean = summarize_gpu(evaluation, ACCOUNT / MEAN / "traces.npz", ACCOUNT / MEAN / "model.xml", evaluation=True)
    positive = summarize_gpu(evidence.json(ACCOUNT / GPU_QUAL / "qualification.json"),
        ACCOUNT / GPU_QUAL / "traces.npz", ACCOUNT / GPU_QUAL / "model.xml")
    native = [summarize_native(job, results[job["id"]], ACCOUNT / job["id"] / "native-samples.jsonl") for job in jobs
        if job["config"]["mode"] == "native_qual" and job["state"] == "succeeded"]
    safety = monitor_snapshot(evidence.json(ACCOUNT / TERMINAL / "safety-summary.json"))
    safety["worker_phase"] = evidence.json(ACCOUNT / TERMINAL / "phase.json")
    safety["resource_peaks"] = evidence.json(ACCOUNT / TERMINAL / "resource-peaks.json")
    safety["failure_frame_scope"] = "terminal failed frame and cumulative count only; intermediate failures not independently reconstructed; token gaps are cleanup census evidence"
    old_safety_path = ROOT / "outputs/macro2-research-mode-v2/f43371e0c562429d872ee4662b1d3545/safety-summary.json"
    evidence.pin(old_safety_path, history[str(old_safety_path)])
    old_safety = monitor_snapshot(evidence.json(old_safety_path))
    for group in ("research_v2_account_preservation_sha256", "research_v2_terminal_sha256"):
        require(all(history.get(name) == digest for name, digest in rules[group].items()), "Conflicting inherited pins")
    if verify_history:
        print(json.dumps(dict(stage="authenticate_all_inherited_history", files=len(history))), file=sys.stderr, flush=True)
        for name, digest in sorted(history.items()):
            require(Path(name).is_absolute(), "Nonabsolute historical pin")
            evidence.pin(name, digest)
    accounting = resource_totals(jobs)
    require(accounting["charged_runtime_s"] <= rules["aggregate_runtime_s"], "Account runtime exceeds authority")
    accounting.update(authorized_runtime_s=rules["aggregate_runtime_s"],
        unused_nominal_s=rules["aggregate_runtime_s"]-accounting["charged_runtime_s"], unused_is_execution_authority=False)
    scientific = dict(mean_evaluation_job=MEAN, mean_evaluation=mean,
        fresh_gpu_positive_qualification_job=GPU_QUAL, fresh_gpu_positive_qualification=positive,
        fresh_native_positive=native, fresh_native_successes=sum(r["strict_stage2_success"] for r in native),
        fresh_native_total=len(native), fresh_native_Wilson95=wilson(sum(r["strict_stage2_success"] for r in native), len(native)),
        fresh_gpu_positive_successes=positive["arms"]["positive"]["successes"],
        failed_gaussian=dict(job=TERMINAL, seed=1103, result_present=False, traces_present=False,
            successes=None, denominator=None, actual_resources=None, causal_comparison_available=False),
        fresh_training_admissions=sum(j["config"]["mode"] == "gpu_train" for j in jobs),
        corrected_encoder_learned_native_results=sum(bool(results[j["id"]] and results[j["id"]].get("learned_inference"))
            for j in jobs if j["config"]["mode"] == "native_qual"), Reach20_execution_admissions=sum(any(
            t.get("operation") == "transfer" for t in (j["config"].get("task_list") or [])) for j in jobs),
        frozen_data_imports=imports, historic_results_scope="separate_pointers_only_not_pooled_with_fresh_results",
        randomized_control=evaluation["randomized_control"],
        quality_scope="within-arm descriptive task-only totals, not a naturalness score or causal comparison; terminal durations differ",
        initial_force_scope="first applied task baseline plus reset endpoint observation; never zero-filled initial metric force placeholders")
    auditor = {str(path): evidence.pin(path) for path in (Path(__file__), ROOT / "tests/test_track_a_summary.py")}
    peak_keys = ("rss_bytes", "device_used_bytes", "temperature_c")
    report = dict(schema="track_a_transfer_audit_v1", account=str(ACCOUNT), terminal_job=TERMINAL,
        status="permanently_hard_stopped_no_resumption", authorization_sha256=AUTH_SHA256,
        ledger_sha256=evidence.pin(ACCOUNT / "ledger.sqlite3"), STOP_sha256=evidence.pin(ACCOUNT / "STOP.json"),
        total_jobs=len(jobs), job_states=dict(Counter(j["state"] for j in jobs)), jobs=rows, accounting=accounting,
        auditor_sources_sha256=auditor, index_sha256=evidence.pin(ACCOUNT / "track-a-index.json"),
        index_scope="snapshot pointer only; jobs and accounting come from immutable ledger SELECTs",
        resource_limits={k: rules[k] for k in ("aggregate_cpu_tree_rss_bytes", "system_available_reserve_bytes", "gpu_vram_bytes",
            "gpu_capacity_reserve_bytes", "max_gpu_temperature_c", "max_workers", "supervision_grace_s", "mandatory_sample_period_s")},
        sampled_resource_peaks={key: dict(observed_max=max((r["resource_peaks"][key] for r in rows if r["resource_peaks"]), default=None),
            unknown_jobs=[r["id"] for r in rows if not r["resource_peaks"]]) for key in peak_keys},
        science=scientific, mandatory_failure=safety, historical_mandatory_failure=dict(path=str(old_safety_path), snapshot=old_safety),
        preservation=dict(V3_files=len(own_inventory["files"]), V3_directories=len(own_inventory["directories"]),
            historical_pins=len(history), historical_bytes_verified=sum(evidence.entries[n][0][4] for n in history) if verify_history else None,
            all_history_byte_verified=verify_history, source_archives_verified=len(jobs), unique_source_archives=len(archives),
            scope="single SHA-256 pass per file in this invocation; later inode/stat checks; no historical content edits"),
        limitations=["Missing/NaN/Infinity metrics are null, not zero; finite subsets include explicit missing counts.",
            "No Gaussian learned-versus-random causal comparison: first fresh stochastic learned job has no result or traces.",
            "Wilson intervals are descriptive; deterministic duplicate starts and clustered worlds are not independent observations.",
            "GPU snapshots are 20ms, policies 200ms, integration 2ms. Sample extrema cannot bound unsaved integration extrema.",
            "Strict duration evidence uses recorded integration counters plus two-epoch samples and original failure guards, not resimulation.",
            "Release is not destination acquisition or Reach20 transfer; no new held-out-layout or bilateral capability is established.",
            "Native/GPU contact cutoffs differ; independent positive witnesses do not establish learned Native portability.",
            "Resource snapshots and false stale flags do not certify unsampled peaks, continuous GPU exclusivity or present containment.",
            "SHA-256 authenticates read bytes; final inode/stat and inventory checks are non-adversarial change detection, not continuous filesystem isolation.",
            "No live ps/nvidia observations were made; later observations supplied by Main are outside sealed campaign evidence.",
            "Fresh RL/optimizer admissions are absent; unknown terminal actual counters remain unknown even for zero-quota categories."])
    evidence.verify_stamps()
    require(inventory(ACCOUNT) == own_inventory, "Stopped account inventory changed during audit")
    pins = dict(schema="track_a_evidence_pins_v1", account_inventory=own_inventory,
        STAMP_fields=STAMP, historical_expected_sha256=history,
        authenticated_files={name: dict(sha256=digest, stamp=list(info)) for name, (info, digest) in sorted(evidence.entries.items())})
    return report, pins, evidence


def json_bytes(document):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)) and not math.isfinite(value):
            return None
        return value
    return (json.dumps(clean(document), sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def publish(report, pins, evidence, output):
    output = Path(output).absolute()
    require(output == OUTPUT and output.parent == checked(ROOT / "outputs", directory=True), "Only the new authorized audit path may be published")
    require(not os.path.lexists(output), "Audit output already exists; refusing overwrite")
    require(report["preservation"]["all_history_byte_verified"], "Publication requires full historical byte verification")
    evidence.verify_stamps()
    require(inventory(ACCOUNT) == pins["account_inventory"], "Stopped account inventory changed before publication")
    documents = {"report.json": json_bytes(report), "evidence-pins.json": json_bytes(pins)}
    manifest = dict(schema="track_a_audit_publication_v1", files={name: hashlib.sha256(data).hexdigest() for name, data in documents.items()})
    documents["manifest.json"] = json_bytes(manifest)
    output.mkdir(mode=0o700)
    for name, data in documents.items():
        with (output / name).open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        (output / name).chmod(0o400)
    evidence.verify_stamps()
    require(inventory(ACCOUNT) == pins["account_inventory"], "Stopped account inventory changed during publication")
    return {name: hashlib.sha256(data).hexdigest() for name, data in documents.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Publish only to fresh outputs/track-a-transfer-audit-v1")
    parser.add_argument("--inspect-only", action="store_true", help="Skip large historical byte pass; never publish")
    args = parser.parse_args(argv)
    require(not (args.inspect_only and args.output), "Partial inspection cannot publish")
    if args.output:
        checked(args.output.absolute().parent, directory=True)
        require(args.output.absolute() == OUTPUT and not os.path.lexists(OUTPUT), "Require absent authorized output")
    report, pins, evidence = analyze(verify_history=not args.inspect_only)
    digests = publish(report, pins, evidence, args.output) if args.output else None
    summary = dict(total_jobs=report["total_jobs"], accounting=report["accounting"],
        arms={k: {f: v[f] for f in ("successes", "physical_valid", "total", "Wilson95", "failure_histogram")}
            for k, v in report["science"]["mean_evaluation"]["arms"].items()},
        native_positive=report["science"]["fresh_native_positive"], preservation=report["preservation"],
        output=str(args.output) if args.output else None, digests=digests)
    nn32 = report["science"]["mean_evaluation"]["arms"]["ppo"]["rows"]
    summary["NN32_numeric"] = {key: [row[key] for row in nn32] for key in ("initial_selected_load_N",
        "contact_free_stable_legitimate_support_integration_max_s", "strict_task_integration_max_s")}
    for key in ("selected_resultant_N", "stance_foot_slip_m_s", "stance_foot_friction_utilization", "source_clearance_m"):
        summary["NN32_numeric"]["sampled_max_"+key] = [row[key]["maximum"] for row in nn32]
    for key in ("absolute_work_J", "torque_squared_Nm2_s", "jerk_squared_rad2_s5"):
        summary["NN32_numeric"][key] = [row["quality"][key] for row in nn32]
    summary["mandatory_failure"] = {k: report["mandatory_failure"][k] for k in
        ("maximum_sample_age_s", "maximum_watchdog_gap_ms", "optional_diagnostics_stale")}
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
