#!/usr/bin/env python3
"""Read-only, stdlib-only evidence analysis of a hard-stopped Stage2 account.

No supervisor, application, engine, policy, optimizer or rendering imports. Job
source inventories are historical snapshots, NOT pins on today's working tree.
Only write_analysis()/main() publish files, into a new direct analysis directory.
"""
import argparse
from collections import Counter
import csv
import hashlib
from html import escape
import json
import math
from pathlib import Path
import sqlite3
import stat


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/macro2-weight-shift-stage2-v1"
AUTH = ROOT / "configs/macro2_weight_shift_stage2_authorization_v1.json"
FINAL = {"succeeded", "failed", "cancelled", "uncertain"}
FEET = ("LEFT_FOOT", "RIGHT_FOOT")
STAGE2_FORCE_ORDER = ("LEFT_HAND", "RIGHT_HAND", *FEET)
STAGE1_FORCE_ORDER = (*FEET, "LEFT_HAND", "RIGHT_HAND")
MOTOR_NAMES = ("waist_yaw", "waist_pitch", "waist_roll", *(
    side + "_" + joint for side in ("left", "right") for joint in
    ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")), *(
    side + "_" + joint for side in ("left", "right") for joint in
    ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")))
EFFORT_KEYS = ("arm_normalized_squared_rate", "total_normalized_squared_rate",
    "leg_normalized_squared_rate", "waist_normalized_squared_rate",
    "arm_aggregate_RMS_Nm", "leg_aggregate_RMS_Nm", "work_J")
SUMMARY_KEYS = (*EFFORT_KEYS, "valid_contact_fraction", "stable_fraction", "readiness_s",
    "redistribution_window_s", "target_force_initial_N", "target_force_applied_N",
    "target_force_endpoint_N", "target_force_reduction_fraction")


class AuditError(ValueError):
    """Evidence is missing, changed, aliased, or internally inconsistent."""


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def number(value, label, *, integer=False):
    if not finite(value) or value < 0 or (integer and type(value) is not int):
        raise AuditError("Invalid nonnegative " + label)
    return value


def checked(path, *, directory=False):
    path = Path(path).absolute()
    if path != path.resolve():
        raise AuditError("Aliased evidence path: " + str(path))
    try:
        info = path.lstat()
    except OSError as exc:
        raise AuditError("Missing evidence: " + str(path)) from exc
    if not (stat.S_ISDIR(info.st_mode) if directory else
            stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
        raise AuditError("Nonregular/linked evidence: " + str(path))
    return path


def sha256(path):
    with checked(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_value(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise AuditError("Invalid SHA256: " + str(value))
    return value


def read_json(path):
    with checked(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def artifact_path(directory, name):
    if (not isinstance(name, str) or not name or Path(name).is_absolute()
            or ".." in Path(name).parts or str(Path(name)) != name):
        raise AuditError("Unsafe artifact name: " + str(name))
    return checked(directory / name)


def no_sidecars(path):
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise AuditError("Unsealed SQLite sidecar: " + str(sidecar))


def verify_hashes(pins):
    for name, expected in sorted(pins.items()):
        if sha256(name) != digest_value(expected):
            raise AuditError("Historical/preservation hash mismatch: " + name)
        if name.endswith(".sqlite3"):
            no_sidecars(Path(name))


def stable_hold(row):
    """Historical 10s gate, including the independent tick clock and measurement."""
    required = ("duration_s", "actual_duration_s", "valid_contact_s", "stable_s", "readiness_s")
    return bool(all(finite(row.get(k)) for k in required)
        and row.get("operational_abort") is False and row.get("failure") in (0, 14)
        and row["duration_s"] >= 9.99 and abs(row["actual_duration_s"] - 10.) <= 1e-5
        and .999 <= row["valid_contact_s"] / row["duration_s"] <= 1.001
        and .9 <= row["stable_s"] / row["duration_s"] <= 1.001
        and row["readiness_s"] >= .5 - 1e-6 and row.get("torque_measurement_valid") is True)


def task_success(row, task=None):
    task = task or row.get("task_goal")
    if (row.get("task_goal") != task or not stable_hold(row) or row.get("failure") != 0
            or row.get("success") is not True or row.get("target_foot") not in FEET
            or not finite(row.get("target_force_initial_N")) or row["target_force_initial_N"] <= 5.):
        return False
    if task == "redistribution":
        return bool(row.get("readiness_contract") == "weight_shift_redistribution_support_v1"
            and all(finite(row.get("target_force_" + epoch + "_N"))
                and 0. <= row["target_force_" + epoch + "_N"] <= .5 * row["target_force_initial_N"]
                for epoch in ("applied", "endpoint"))
            and finite(row.get("redistribution_window_s"))
            and .5 - 1e-6 <= row["redistribution_window_s"] <= 10.
            and row.get("applied_contact_valid") is True and row.get("endpoint_contact_valid") is True)
    if task != "unload":
        return False
    w = row.get("unload_window", {})
    keys = ("duration_s", "gap_min_m", "normal_force_max_N", "resultant_force_max_N",
        "other_three_valid_fraction", "ready_s")
    return bool(row.get("readiness_contract") == "weight_shift_three_support_v1"
        and all(finite(w.get(k)) for k in keys) and .5 - 1e-6 <= w["duration_s"] <= 10.
        and w["gap_min_m"] > .0002 and 0. <= w["normal_force_max_N"] <= 1.
        and 0. <= w["resultant_force_max_N"] <= 1. and .999 <= w["other_three_valid_fraction"] <= 1.
        and .5 - 1e-6 <= w["ready_s"] <= w["duration_s"] + 1e-6
        and w.get("assembled_contacts_max") == 0 and w.get("both_epochs_measured") is True)


def episode_metrics(row, names=MOTOR_NAMES, *, stage1=False):
    """Use full recorded windows, never a foot-load proxy or a selected good slice."""
    names = tuple(names)
    if len(names) != 25 or set(names) != set(MOTOR_NAMES):
        raise AuditError("Require the original 25 motor names in recorded actuator order")
    duration = row.get("duration_s")
    duration = duration if finite(duration) and duration > 0 else None
    result = dict(stable_hold=stable_hold(row), strict_task_success=task_success(row),
        valid_contact_fraction=row["valid_contact_s"] / duration
            if duration and finite(row.get("valid_contact_s")) else None,
        stable_fraction=row["stable_s"] / duration if duration and finite(row.get("stable_s")) else None,
        motor_order=list(names), metric_scope="entire_recorded_episode_including_failed_intervals")
    for group, prefix in (("arm", "upper"), ("total", "all"), ("leg", "leg"), ("waist", "waist")):
        integral = row.get(prefix + "_motor_normalized_torque_squared_integral_s")
        mean = row.get(prefix + "_motor_normalized_torque_squared_time_mean")
        result[group + "_normalized_squared_rate"] = (integral / duration if duration and finite(integral)
            else mean if finite(mean) else None)
    rms = row.get("motor_torque_RMS_Nm")
    if rms is not None and (not isinstance(rms, list) or len(rms) != 25
            or any(not finite(v) or v < 0 for v in rms)):
        raise AuditError("Invalid per-joint motor RMS")
    for group, parts in (("arm", ("shoulder", "elbow", "wrist")), ("leg", ("hip", "knee", "ankle"))):
        indices = [i for i, n in enumerate(names) if any(part in n for part in parts)]
        result[group + "_aggregate_RMS_Nm"] = math.sqrt(math.fsum(rms[i] ** 2 for i in indices)) if rms else None
    result["motor_RMS_Nm_by_joint"] = dict(zip(names, rms)) if rms else None
    joint_integrals = row.get("motor_normalized_torque_squared_integral_s")
    if joint_integrals is not None and (not isinstance(joint_integrals, list) or len(joint_integrals) != 25
            or any(not finite(v) or v < 0 for v in joint_integrals)):
        raise AuditError("Invalid per-joint normalized torque integral")
    result["motor_normalized_squared_rate_by_joint"] = (
        {name: value / duration for name, value in zip(names, joint_integrals)}
        if duration and joint_integrals is not None else None)
    order = STAGE1_FORCE_ORDER if stage1 else STAGE2_FORCE_ORDER
    result["support_force_order"] = list(order)
    for epoch in ("applied", "endpoint"):
        forces = row.get("mean_external_support_" + epoch + "_N")
        if forces is not None and (not isinstance(forces, list) or len(forces) != 4 or any(
                not isinstance(v, list) or len(v) != 3 or not all(finite(x) for x in v) for v in forces)):
            raise AuditError("Invalid raw support force vectors")
        result["mean_support_" + epoch + "_world_N_by_limb"] = dict(zip(order, forces)) if forces else None
    return result


def summarize_rows(rows):
    """Retain failed trials in rates; distinguish episode and duration-weighted means."""
    n = len(rows)
    out = dict(episodes=n, strict_successes=sum(r["strict_task_success"] for r in rows),
        stable_holds=sum(r["stable_hold"] for r in rows),
        raw_success_flags=sum(r.get("success") is True for r in rows),
        failures=dict(sorted(Counter(str(r.get("failure")) for r in rows).items())),
        unknown_failure_rows=sum(r.get("failure") is None for r in rows))
    out["strict_success_rate"] = out["strict_successes"] / n if n else None
    out["stable_hold_rate"] = out["stable_holds"] / n if n else None
    out["metrics"] = {}
    for key in SUMMARY_KEYS:
        own = [r for r in rows if finite(r.get(key))]
        timed = [r for r in own if finite(r.get("duration_s")) and r["duration_s"] > 0]
        seconds = math.fsum(r["duration_s"] for r in timed)
        out["metrics"][key] = dict(known_episodes=len(own), unknown_episodes=n-len(own),
            episode_mean=math.fsum(r[key] for r in own) / len(own) if own else None,
            duration_weighted_mean=math.fsum(r[key]*r["duration_s"] for r in timed) / seconds if seconds else None,
            measured_duration_s=seconds)
        if key.endswith("_aggregate_RMS_Nm"):
            out["metrics"][key]["time_pooled_RMS_Nm"] = (
                math.sqrt(math.fsum(r[key]**2*r["duration_s"] for r in timed) / seconds) if seconds else None)
    return out


def evaluation_summary(episodes):
    groups = {}
    for row in episodes:
        key = (row["job"], row.get("layout_id"), row.get("geometry_id"), row["arm"], row["target_foot"])
        groups.setdefault(key, []).append(row)
    by_foot = [dict(job=k[0], layout_id=k[1], geometry_id=k[2], arm=k[3], target_foot=k[4],
        **summarize_rows(v)) for k, v in sorted(groups.items(), key=lambda item: str(item[0]))]
    arms = {arm: summarize_rows([r for r in episodes if r["arm"] == arm]) for arm in sorted({r["arm"] for r in episodes})}
    pairs, comparisons = [], []
    for job in sorted({r["job"] for r in episodes}):
        own = [r for r in episodes if r["job"] == job]
        def key(r):
            return (r.get("repeat"), r.get("world"), r.get("start_id"), r["target_foot"], r.get("geometry_id"))
        for comparator in ("zero", "stage1", "positive"):
            controls = {key(r): r for r in own if r["arm"] == comparator}
            valid_ppo, valid_control = [], []
            for row in (r for r in own if r["arm"] == "ppo"):
                other = controls.get(key(row))
                matched = bool(other and row.get("common_initial_state_sha256")
                    and row.get("common_initial_state_sha256") == other.get("common_initial_state_sha256"))
                # Zero and Stage1 are hold comparators, not successful Stage2 maneuvers.
                valid = bool(matched and row["strict_task_success"] and other["stable_hold"]
                    and (comparator != "positive" or other["strict_task_success"]))
                metrics = {}
                if valid:
                    valid_ppo.append(row)
                    valid_control.append(other)
                    for metric in EFFORT_KEYS:
                        a, b = row.get(metric), other.get(metric)
                        metrics[metric] = dict(ppo=a, comparator=b,
                            delta=a-b if finite(a) and finite(b) else None,
                            ratio=a/b if finite(a) and finite(b) and b != 0 else None)
                pairs.append(dict(job=job, comparator=comparator, episode_id=row.get("episode_id"),
                    repeat=row.get("repeat"), world=row.get("world"), start_id=row.get("start_id"),
                    target_foot=row["target_foot"], matched_initial_state=matched,
                    valid_success_pair=valid, metrics=metrics))
            comparisons.append(dict(job=job, comparator=comparator, valid_pairs=len(valid_ppo),
                ppo=summarize_rows(valid_ppo), control=summarize_rows(valid_control)))
    return dict(episodes=len(episodes), arms=arms, per_layout_foot=by_foot, matched_pairs=pairs,
        matched_comparisons=comparisons,
        comparison_scope="Only matched full-window valid PPO success pairs; positive must also succeed. "
            "Zero/Stage1 must sustain valid stable holds. Force relief alone is not an efficiency win.")


def _sealed_json(directory, files, name):
    return read_json(directory / name) if name in files else None


def analyze(account=RUNS, authorization=AUTH):
    """Return a reproducible report, without creating or changing any account file."""
    account, authorization = checked(account, directory=True), checked(authorization)
    ledger, stop_path = checked(account / "ledger.sqlite3"), checked(account / "STOP.json")
    no_sidecars(ledger)
    before = {str(p): sha256(p) for p in (ledger, stop_path, authorization)}
    rules, stop = read_json(authorization), read_json(stop_path)
    if (not isinstance(stop, dict) or stop.get("schema") != "stage1_stop_v1"
            or not isinstance(stop.get("reason"), str) or not stop["reason"]):
        raise AuditError("Require an intact hard STOP reason; analysis never clears it")
    pins = rules.get("old_account_sha256")
    if not isinstance(pins, dict):
        raise AuditError("Missing historical pins")
    verify_hashes(pins)
    # Immutable URI plus SELECT-only SQL: no PRAGMA, transaction, checkpoint or supervisor.
    db = sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        raw_jobs = list(db.execute("SELECT id,payload FROM jobs ORDER BY rowid"))
    finally:
        db.close()
    if (metadata.get("authorization_sha256") != before[str(authorization)]
            or metadata.get("authorization_id") != rules.get("authorization_id")):
        raise AuditError("Ledger authorization binding mismatch")
    if metadata.get("halt") is not None and metadata["halt"] != stop["reason"]:
        raise AuditError("Ledger/STOP halt mismatch")
    jobs, results, artifacts, preservation = [], {}, {}, dict(before)
    sealed_jobs = sealed_files = sealed_bytes = 0
    hard_jobs, holes = [], []
    for identity, payload in raw_jobs:
        job = json.loads(payload)
        if (not isinstance(identity, str) or Path(identity).name != identity or identity in ("", ".", "..")
                or job.get("id") != identity or job.get("output") != str(account / identity)
                or job.get("authorization_sha256") != before[str(authorization)]):
            raise AuditError("Job identity/authority mismatch: " + str(identity))
        number(job.get("charged_runtime_s"), "charged runtime")
        number(job.get("runtime_cap_s"), "runtime cap")
        for k, v in job.get("quota", {}).items():
            number(v, "quota " + k, integer=True)
        directory = checked(account / identity, directory=True)
        details = job.get("details", {})
        hard = bool(details.get("hard_limit") or job.get("hard_limit"))
        files = details.get("files", {})
        if not isinstance(files, dict):
            raise AuditError("Invalid file seal: " + identity)
        artifacts[identity] = {} if hard else files
        if hard:
            partial = []
            for p in sorted(directory.rglob("*")):
                if p.is_dir():
                    checked(p, directory=True)
                    continue
                digest = sha256(p)
                preservation[str(p)] = digest
                partial.append(dict(path=str(p.relative_to(directory)), sha256=digest, bytes=p.stat().st_size))
            hard_jobs.append(dict(job=identity, declared_seals_not_used=len(files),
                present_untrusted_files=partial, file_count=len(partial),
                bytes=sum(p["bytes"] for p in partial), reason=details.get("reason", job.get("watchdog_stop"))))
        else:
            for name, expected in sorted(files.items()):
                path = artifact_path(directory, name)
                if sha256(path) != digest_value(expected):
                    raise AuditError("Sealed artifact hash mismatch: " + str(path))
                preservation[str(path)] = expected
                sealed_files += 1
                sealed_bytes += path.stat().st_size
            if files:
                sealed_jobs += 1
        if job["state"] == "succeeded" and hard:
            raise AuditError("Succeeded job conflicts with hard-limit state: " + identity)
        if job["state"] == "succeeded" and "result.json" not in files:
            raise AuditError("Succeeded job missing sealed result: " + identity)
        if not hard and (not files or "result.json" not in files):
            holes.append(dict(job=identity, state=job["state"], missing="sealed result.json"))
        results[identity] = _sealed_json(directory, artifacts[identity], "result.json") or {}
        jobs.append(job)

    curves, training, episodes, evaluations, qualifications, native, banks, exports, videos = [], [], [], [], [], [], [], [], []
    for job in jobs:
        identity, c = job["id"], job["config"]
        directory, files, r = account / identity, artifacts[identity], results[identity]
        mode = c["mode"]
        for name in ("bank.json", "validated-bank.json"):
            bank = _sealed_json(directory, files, name)
            if bank:
                banks.append(dict(job=identity, artifact=name, sha256=files[name],
                    layout=bank.get("layout"), model_sha256=bank.get("model_xml_sha256"),
                    controller=bank.get("controller"), physical_parameters=bank.get("physical_parameters"),
                    source_bank=bank.get("source_bank"), source_bank_sha256=bank.get("source_bank_sha256"),
                    starts=[{k: s.get(k) for k in ("id", "split", "family", "physical_validated")} for s in bank.get("starts", [])],
                    rejected=bank.get("rejected", [])))
        if mode == "gpu_train" and "metrics.jsonl" in files:
            with (directory / "metrics.jsonl").open(encoding="utf-8") as stream:
                own = [json.loads(line) for line in stream if line.strip()]
            for index, row in enumerate(own):
                curves.append(dict(row, job=identity, row_index=index, policy_period_s=r.get("policy_period_s")))
            sums = {}
            for key, receipt in (("environment_transitions", "RL_transitions"), ("optimizer_attempted", "PPO_optimizer_attempts"),
                    ("optimizer_accepted", "PPO_accepted"), ("optimizer_rejected", "PPO_rejected")):
                values = [number(m.get(key), key, integer=True) for m in own]
                sums[receipt] = sum(values)
                if receipt in r and r[receipt] != sums[receipt]:
                    raise AuditError("Training rows/receipt mismatch: " + receipt)
            if "completed_updates" in r and r["completed_updates"] != len(own):
                raise AuditError("Training cycle count mismatch")
            training.append(dict(job=identity, cycles=len(own), **sums, BC_attempts=r.get("BC_attempts"),
                final_checkpoint=r.get("final_checkpoint"), curriculum=r.get("curriculum", {}),
                contracts=r.get("contracts"), cooperative_headroom_stop=r.get("cooperative_headroom_stop"),
                config=c, physical_policy_qualification=r.get("physical_policy_qualification")))
        evaluation = _sealed_json(directory, files, "evaluation.json")
        if mode == "gpu_eval" and evaluation:
            frozen = evaluation.get("frozen_checkpoint", {})
            policy_job = next((j for j in jobs if j["id"] == frozen.get("policy_job")), None)
            checkpoint = frozen.get("checkpoint")
            if not policy_job or policy_job["config"]["mode"] != "gpu_train" or policy_job["state"] != "succeeded":
                raise AuditError("Evaluation lacks a sealed training producer")
            if not isinstance(checkpoint, str) or Path(checkpoint).name != checkpoint or checkpoint in ("", ".", ".."):
                raise AuditError("Invalid evaluated checkpoint")
            producer_files = artifacts[policy_job["id"]]
            for name, key in (("manifest.json", "checkpoint_manifest_sha256"), ("state.npz", "state_sha256")):
                if producer_files.get(checkpoint + "/" + name) != digest_value(frozen.get(key)):
                    raise AuditError("Evaluated checkpoint hash binding mismatch: " + name)
            manifest = read_json(account / policy_job["id"] / checkpoint / "manifest.json")
            if manifest.get("state_sha256") != frozen["state_sha256"]:
                raise AuditError("Checkpoint manifest/state hash mismatch")
            names = evaluation.get("contracts", {}).get("motor_order", MOTOR_NAMES)
            seen = set()
            for arm, rows in evaluation.get("arms", {}).items():
                if not isinstance(rows, list):
                    raise AuditError("Evaluation arms must contain actual episode rows")
                for row in rows:
                    if row.get("target_foot") not in FEET:
                        raise AuditError("Missing actual evaluation target foot")
                    key = (arm, row.get("repeat"), row.get("world"), row.get("start_id"), row["target_foot"])
                    if key in seen:
                        raise AuditError("Duplicate actual evaluation episode")
                    seen.add(key)
                    if (row.get("frozen_policy_sha256") != frozen["state_sha256"]
                            or row.get("geometry_id") != evaluation.get("geometry_id")):
                        raise AuditError("Evaluation episode policy/layout binding mismatch")
                    episodes.append(dict(row, **episode_metrics(row, names, stage1=arm == "stage1"),
                        job=identity, arm=arm, layout_id=evaluation.get("layout_id", c.get("layout_id")),
                        geometry_exposure="seen" if row.get("geometry_id") in evaluation.get("trained_geometry_ids", []) else "unseen",
                        scope=evaluation.get("evaluation_scope"), frozen_checkpoint=frozen,
                        evaluation_sha256=files["evaluation.json"]))
            evaluations.append(dict(job=identity, frozen_checkpoint=frozen, sha256=files["evaluation.json"],
                geometry_id=evaluation.get("geometry_id"), partition=evaluation.get("partition"),
                layout_id=evaluation.get("layout_id"), trained_geometry_ids=evaluation.get("trained_geometry_ids", []),
                evaluation_scope=evaluation.get("evaluation_scope"), statuses=evaluation.get("statuses"),
                controller=evaluation.get("controller"), contracts=evaluation.get("contracts"),
                exact_model_sha256=evaluation.get("exact_model_sha256"),
                stage1_baseline=evaluation.get("stage1_baseline"), checkpoint_manifest=manifest))
        if mode == "gpu_validate":
            q = _sealed_json(directory, files, "qualification.json")
            if q:
                source = [row for own in q.get("qualifications", {}).values() for row in own.get("source_evidence", [])]
                positive = [row for own in q.get("qualifications", {}).values() for row in own.get("positive_trials", [])]
                if evaluation:
                    positive = [row for arm, trial in evaluation.get("arms", {}).items() if arm != "zero"
                        for row in trial.get("metrics", [])]
                    source = evaluation.get("arms", {}).get("zero", {}).get("metrics", source)
                def measured(rows):
                    return [dict(row, **episode_metrics(row)) for row in rows]
                actual = measured(positive)
                qualifications.append(dict(job=identity, sha256=files["qualification.json"],
                    task_goal=q.get("task_goal"), geometry_id=q.get("geometry_id"), model_sha256=q.get("model_sha256"),
                    status=q.get("status"), training_gate=q.get("training_gate"), unload_gate=q.get("unload_gate"),
                    redistribution_gate=q.get("redistribution_gate"),
                    source_admitted_start_ids=q.get("source_admitted_start_ids"),
                    source_rejected_start_ids=q.get("source_rejected_start_ids"),
                    all_proposed_start_ids=q.get("all_proposed_start_ids"),
                    source_admitted_start_count=len(q["source_admitted_start_ids"]) if isinstance(q.get("source_admitted_start_ids"), list) else None,
                    source_rejected_start_count=len(q["source_rejected_start_ids"]) if isinstance(q.get("source_rejected_start_ids"), list) else None,
                    all_proposed_start_count=len(q["all_proposed_start_ids"]) if isinstance(q.get("all_proposed_start_ids"), list) else None,
                    source_heldout_kind=q.get("source_heldout_kind"),
                    actual_source=summarize_rows(measured(source)), actual_positive=summarize_rows(actual),
                    failed_positive_trials=sum(not row["strict_task_success"] for row in actual),
                    declared_failed_positive_trials=q.get("failed_positive_trials"),
                    per_foot={foot: summarize_rows([row for row in actual if row.get("target_foot") == foot]) for foot in FEET},
                    raw_qualifications=q.get("qualifications"), controller=q.get("controller")))
        if mode == "native_qual" and r:
            q = _sealed_json(directory, files, "qualification.json") or r
            native.append(dict(job=identity, status=q.get("status"), physical_valid=q.get("physical_valid"),
                reason=q.get("reason"), qualification_failures=q.get("qualification_failures"),
                integrated_intervals=q.get("integrated_intervals"), measured_intervals=q.get("measured_intervals"),
                task_intervals=q.get("task_intervals"), target_foot=q.get("target_foot"),
                layout_id=q.get("layout_id", c.get("layout_id")), controller=q.get("controller"),
                closed_loop_policy_inference=q.get("closed_loop_policy_inference") is True,
                native_policy=q.get("native_policy"), scoring_metrics=q.get("scoring_metrics"),
                full_trajectory_metrics=q.get("full_trajectory_metrics"),
                support_force_order=q.get("support_force_order"), final_force_window=q.get("final_force_window")))
        if c.get("operation") == "export":
            exports.append(dict(job=identity, state=job["state"], sealed_portable_actor=
                all(n in files for n in ("portable-policy.npz", "portable-policy.json")), result=r))
        if mode == "video_export":
            videos.append(dict(job=identity, state=job["state"], result=r,
                saved_artifacts=[name for name in files if Path(name).suffix.lower() in (".mp4", ".webm", ".gif")]))

    counters = sorted({k for j in jobs for k in j.get("quota", {})})
    usage, job_rows = {}, []
    for job in jobs:
        identity, details = job["id"], job.get("details", {})
        sources = [v for v in (details.get("actual_resources"), job.get("actual_resources"),
            results[identity].get("actual_resources")) if v is not None]
        if sources and any(v != sources[0] for v in sources):
            raise AuditError("Conflicting actual resource receipts: " + identity)
        actual = sources[0] if sources and not (details.get("hard_limit") or job.get("hard_limit")) else None
        if actual is not None:
            if not isinstance(actual, dict) or set(actual) - set(job.get("quota", {})):
                raise AuditError("Invalid actual resource counters")
            for k, v in actual.items():
                number(v, "actual " + k, integer=True)
                if v > job["quota"][k]:
                    raise AuditError("Actual counter exceeds reservation: " + identity)
        usage[identity] = actual
        job_rows.append(dict(id=identity, state=job["state"], config=job["config"],
            charged_runtime_s=job["charged_runtime_s"], runtime_cap_s=job["runtime_cap_s"],
            hard_limit=bool(details.get("hard_limit") or job.get("hard_limit")),
            reason=details.get("reason"),
            failure=_sealed_json(account / identity, artifacts[identity], "failure.json"),
            actual_resources=actual, quota=job.get("quota", {}),
            historical_sources=job.get("sources"), fingerprint=job.get("fingerprint"),
            artifact_holes=[h for h in holes if h["job"] == identity],
            peak_total_rss_bytes=job.get("peak_total_rss_bytes"),
            peak_device_vram_bytes=job.get("peak_device_vram_bytes")))
    counter_totals = {}
    for counter in counters:
        known = [j for j in jobs if usage[j["id"]] is not None and counter in usage[j["id"]]]
        unknown = [j for j in jobs if j not in known]
        measured = sum(usage[j["id"]][counter] for j in known)
        retained = sum(j.get("quota", {}).get(counter, 0) for j in unknown)
        counter_totals[counter] = dict(actual_known=measured, known_jobs=len(known),
            unknown_jobs=[j["id"] for j in unknown], unknown_reserved_cap=retained,
            known_plus_unknown_cap=measured+retained)
    pose = [j for j in jobs if j["config"]["mode"] == "pose_opt"]
    pose_known = [j for j in pose if usage[j["id"]] is not None and "optimizer_updates" in usage[j["id"]]]
    charged = math.fsum(j["charged_runtime_s"] for j in jobs)
    unknown_usage = [j for j in jobs if usage[j["id"]] is None]
    unknown_runtime_caps = math.fsum(j["runtime_cap_s"] for j in unknown_usage)
    full_cap_sensitivity = charged - math.fsum(j["charged_runtime_s"] for j in unknown_usage) + unknown_runtime_caps
    open_jobs = [j for j in jobs if j["state"] not in FINAL]
    uncertain = [j for j in jobs if j["state"] == "uncertain"]
    trained_ids = sorted({g for t in training for g in t["curriculum"].get("trained_geometry_ids", [])})
    evaluation = evaluation_summary(episodes)
    retained = []
    for e in evaluations:
        rows = [r for r in episodes if r["job"] == e["job"] and r["arm"] == "ppo"]
        if rows:
            retained.append(dict(**e["frozen_checkpoint"], evaluation_job=e["job"],
                evaluation_sha256=e["sha256"], observed=summarize_rows(rows),
                contracts=e["checkpoint_manifest"].get("contracts"),
                reference_scope="evaluated_checkpoint_only_not_qualified_selection"))
    retained.sort(key=lambda p: (-(p["observed"]["strict_success_rate"] or 0), p["evaluation_job"]))
    policy = dict(schema="stage2_retained_policy_reference_v1", references=retained,
        best_partial_observed=retained[0] if retained else None, qualified_selection=False,
        training_continue_authorized=False, stage3_authorized=False,
        scope="Reference only to evaluated sealed checkpoint bytes, not policy selection, promotion, or permission to resume.")
    selected = account / "POLICY_SELECTED.json"
    selected_present = selected.exists() or selected.is_symlink()
    if selected_present:
        preservation[str(selected)] = sha256(selected)
    traces = [dict(job=identity, path=str(account / identity / name), sha256=digest)
        for identity, files in artifacts.items() for name, digest in sorted(files.items())
        if "trace" in name and Path(name).suffix in (".npz", ".jsonl")]
    report = dict(schema="stage2_stopped_evidence_analysis_v1", account=str(account),
        authorization_sha256=before[str(authorization)], ledger_sha256=before[str(ledger)],
        stop_sha256=before[str(stop_path)], stop=stop, metadata=metadata,
        analysis_source_sha256=sha256(Path(__file__).resolve()),
        historical_pins_verified=len(pins), historical_pins=pins,
        preservation_sha256=preservation, total_jobs=len(jobs),
        job_states=dict(sorted(Counter(j["state"] for j in jobs).items())),
        job_modes=dict(sorted(Counter(j["config"]["mode"] for j in jobs).items())),
        sealed_jobs_verified=sealed_jobs, sealed_files_verified=sealed_files, sealed_bytes_verified=sealed_bytes,
        hard_limit_jobs=hard_jobs, artifact_holes=holes, charged_runtime_s=charged,
        charged_runtime_hms=f"{int(charged//3600)}h {int(charged%3600//60):02d}m {charged%60:05.2f}s",
        accounting=dict(aggregate_runtime_cap_s=rules.get("aggregate_runtime_s"),
            unspent_nominal_seconds=rules["aggregate_runtime_s"]-charged if finite(rules.get("aggregate_runtime_s")) else None,
            open_jobs=[j["id"] for j in open_jobs], uncertain_jobs=[j["id"] for j in uncertain],
            open_reserved_runtime_s=math.fsum(j["runtime_cap_s"] for j in open_jobs),
            uncertain_charged_runtime_s=math.fsum(j["charged_runtime_s"] for j in uncertain),
            actual_known_jobs=sum(v is not None and set(v) == set(counters) for v in usage.values()),
            unknown_usage_runtime_caps_s=unknown_runtime_caps,
            known_charges_plus_unknown_full_caps_sensitivity_s=full_cap_sensitivity,
            counters=counter_totals,
            native_episode_slots_spent=sum(j.get("quota", {}).get("episodes", 0) for j in jobs),
            pose_optimizer_calls_known=sum(usage[j["id"]]["optimizer_updates"] for j in pose_known),
            pose_optimizer_calls_unknown_jobs=[j["id"] for j in pose if j not in pose_known],
            pose_optimizer_calls_unknown_reserved_cap=sum(j.get("quota", {}).get("optimizer_updates", 0) for j in pose if j not in pose_known),
            sensitivity="Known actuals plus retained unknown-job reservation caps are sensitivity calculations, not guaranteed exposure bounds, "
                "not refunds, remetering, unused execution credit, or authority to resume. Native slots are nonrefundable."),
        peak_total_rss_bytes=max((j.get("peak_total_rss_bytes", 0) or 0 for j in jobs), default=0),
        peak_device_vram_bytes=max((j.get("peak_device_vram_bytes", 0) or 0 for j in jobs), default=0),
        training=training, training_curves=curves,
        training_jobs_without_metrics=[j["id"] for j in jobs if j["config"]["mode"] == "gpu_train"
            and "metrics.jsonl" not in artifacts[j["id"]]],
        training_totals_scope="Known sealed training JSON rows only; missing/halted jobs are not inferred zero.",
        training_totals={k: sum(t[k] for t in training) for k in ("cycles", "RL_transitions", "PPO_optimizer_attempts", "PPO_accepted", "PPO_rejected")},
        BC_attempts=sum(t["BC_attempts"] for t in training) if all(t["BC_attempts"] is not None for t in training)
            and len(training) == sum(j["config"]["mode"] == "gpu_train" for j in jobs) else None,
        evaluation=evaluation, evaluation_episodes=episodes, evaluations=evaluations,
        qualifications=qualifications, native_qualifications=native,
        native_integrated_intervals_known=sum(n["integrated_intervals"] for n in native if finite(n["integrated_intervals"])),
        native_physical_failures=sum(n["physical_valid"] is False for n in native),
        banks=banks, portable_exports=exports, videos=videos, saved_trace_references=traces,
        retained_policy=policy, policy_selected_present=selected_present,
        test_evaluation_jobs=[e["job"] for e in evaluations if e["evaluation_scope"] == "test"],
        trained_geometry_ids=trained_ids,
        physical_multi_layout_training_jobs=sum(len(set(t["curriculum"].get("trained_geometry_ids", []))) >= 2 for t in training),
        layout_generalization_demonstrated=False, stage3_ready=False,
        native_closed_loop_observed=any(n["closed_loop_policy_inference"] for n in native),
        native_closed_loop_status="OBSERVED_NOT_CONFORMANCE_QUALIFIED" if any(n["closed_loop_policy_inference"] for n in native) else "UNEXECUTED",
        portable_actor_status="SEALED_EXPORT_PRESENT" if any(e["sealed_portable_actor"] for e in exports) else "UNEXECUTED",
        native_conformance_demonstrated=False,
        code_execution_scope="New controller/portable/Native closed-loop source availability is not execution evidence. "
            "Absent sealed export or closed-loop jobs are UNEXECUTED, not inferred from current code.",
        historical_source_scope="Job/header source bindings are historical code-hash snapshots only; "
            "never compared against new developing code. Historical account pins are byte-verified, never opened as SQL.",
        limitations=["Inherited anchor foundation and family-wide hardware identity do not establish held-out layout/source qualification.",
            "A start split named heldout on the same layout is not source-heldout-kind or layout generalization.",
            "Redistribution/one partial positive maneuver is not genuine contact-free unloading, foot transfer, or climbing.",
            "Raw per-foot failure denominators include all saved attempts; missing measurements remain unknown.",
            "Full 10s support/stability/readiness gates precede paired effort comparisons; lower foot load is not an efficiency win.",
            "Native conformance, policy selection, closed-loop policy qualification, held-out tests and videos require separate sealed evidence; code is insufficient.",
            "RSS and VRAM peaks are sampled accounting evidence, not continuous hardware isolation.",
            "STOP is preserved. No training continuation, Stage3/HL, physics, optimizer, rendering or supervisor call is authorized by this report."],
        jobs=job_rows)
    verify_preservation(report)
    return report


def verify_preservation(report):
    verify_hashes(report["historical_pins"])
    verify_hashes(report["preservation_sha256"])


def learning_svg(rows):
    """Pure arithmetic and SVG text from every recorded JSON training row."""
    fields = (("mean_reward", "Policy reward (not qualification)"),
        ("diagnostic_policy_loss", "Diagnostic policy loss"), ("diagnostic_value_loss", "Diagnostic value loss"),
        ("failure_transitions", "Failure transitions"), ("success_transitions", "Success transitions"))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="1050" viewBox="0 0 1100 1050">',
        '<rect width="1100" height="1050" fill="white"/>',
        '<text x="65" y="25" font-family="monospace">Saved training rows only; separate scales; no physical success inference</text>']
    jobs = sorted({r["job"] for r in rows})
    colors = ("#245e87", "#b54a35", "#457346", "#704a85")
    for panel, (field, title) in enumerate(fields):
        top = 55 + panel*195
        known = [r[field] for r in rows if finite(r.get(field))]
        low, high = (min(known), max(known)) if known else (0., 1.)
        svg.append(f'<text x="65" y="{top}" font-family="monospace">{title}; {low:.6g} .. {high:.6g}</text>')
        svg.append(f'<path d="M65 {top+12} V{top+150} H1040" fill="none" stroke="#aaaaaa"/>')
        if not known:
            svg.append(f'<text x="80" y="{top+80}" font-family="monospace">No recorded values</text>')
        for index, job in enumerate(jobs):
            own = [r for r in rows if r["job"] == job]
            # Gaps split paths rather than fabricating/interpolating missing measurements.
            segment = []
            for i, row in enumerate([*own, {}]):
                value = row.get(field)
                if finite(value):
                    segment.append(f"{65+975*i/max(1,len(own)-1):.3f},{top+150-130*(value-low)/max(1e-12,high-low):.3f}")
                elif segment:
                    points = " ".join(segment)
                    svg.append(f'<polyline data-job="{escape(job, quote=True)}" data-metric="{field}" points="{points}" fill="none" stroke="{colors[index%len(colors)]}" stroke-width="2"/>')
                    segment = []
        svg.append(f'<text x="65" y="{top+173}" font-family="monospace">Recorded cycle order; {len(rows)} total rows; missing values not zero-filled</text>')
    svg.append('</svg>')
    return "\n".join(svg) + "\n"


def write_csv(path, rows, defaults=()):
    fields = list(dict.fromkeys([*defaults, *(k for row in rows for k in row)]))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False)
                if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def write_analysis(report, output):
    """Publish a new analysis only; refuse to overwrite/reuse any directory."""
    account = Path(report["account"])
    output = Path(output).absolute()
    if (output != output.resolve() or output.parent != account or output.exists()
            or output.is_symlink() or not output.name.startswith("analysis-")
            or output.name in {j["id"] for j in report["jobs"]}):
        raise AuditError("Require a new direct analysis-* output directory")
    verify_preservation(report)
    # Serialize before mkdir: invalid/nonfinite source data must not publish a report.
    report_json = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    policy_json = json.dumps(report["retained_policy"], indent=2, sort_keys=True, allow_nan=False) + "\n"
    svg = learning_svg(report["training_curves"])
    output.mkdir()
    with (output / "report.json").open("x", encoding="ascii") as stream:
        stream.write(report_json)
    with (output / "retained-policy.json").open("x", encoding="ascii") as stream:
        stream.write(policy_json)
    write_csv(output / "training-curves.csv", report["training_curves"], ("job", "cycle"))
    write_csv(output / "evaluation-episodes.csv", report["evaluation_episodes"], ("job", "arm", "target_foot"))
    write_csv(output / "evaluation-summary.csv", report["evaluation"]["per_layout_foot"], ("job", "arm", "target_foot"))
    with (output / "learning-curves.svg").open("x", encoding="utf-8") as stream:
        stream.write(svg)
    verify_preservation(report)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", "--directory", type=Path, default=RUNS)
    parser.add_argument("--authorization", type=Path, default=AUTH)
    parser.add_argument("--output", type=Path, help="New direct analysis-* directory (default: ACCOUNT/analysis-v1)")
    args = parser.parse_args(argv)
    try:
        report = analyze(args.account, args.authorization)
        output = write_analysis(report, args.output or args.account / "analysis-v1")
    except (AuditError, OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, "Stage2 analysis failed: " + str(exc) + "\n")
    print(json.dumps(dict(output=str(output), total_jobs=report["total_jobs"],
        charged_runtime_s=report["charged_runtime_s"], ledger_sha256=report["ledger_sha256"],
        stop_sha256=report["stop_sha256"], stage3_ready=False), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
