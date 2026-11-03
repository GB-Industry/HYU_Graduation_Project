#!/usr/bin/env python3
"""Read-only follow-up closeout: archived bytes/counters, never execution authority.

Only the explicitly requested, exclusive JSON report is written. No Supervisor is
constructed, no application/ML/native modules are imported, and checkpoints and
NPZs are only hashed. Explicit checks remain enabled under python -O.
"""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from scripts import followup_budget as account
from scripts.audit_macro2_active_v2 import git_sources as oldgit_sources
from scripts.verify_macro2_baseline import _git, _json, _payload, verify_baseline

AUTH_SHA = "8358cfc565f3fbd934e4715bdfd942e71cc5d3eeaaaa4c1a1f1c96ced1ab2c63"
HALT = "Resource accounting unavailable; fail closed: Aggregate application-worker hard limit including descendants"
RECONCILIATION = "803d4dee2c5f4f008a17a74027959a0f"
FROZEN = ("4fc9918adf2542ebb42668fceb9ae6a6", "058fa34589024ac79b23a429dba239ad")
HYBRID = ("1956778df2aa47d1aebde24d32e75263", "9925b57bfd634279979a92bdafcd7af5")
CAPABILITY = "d8e6fc0d5f4f417ba22c8ff0c09d9166"
MORPH = ("286c7c6989634a148c3fdb01bfe4313c", "0633216f40c5418d931dcaa100ee51bd")
UNIFORM = "72730142fede41b2a82a6c465cd2059f"
BC = ("2a974b798ed3424785e1866eb0cd4ef4", "a237bf04249e47e996687b6899a9c58a",
      "53ddd62d90634034b5b60a559771fa8f", "f94ca627a6534343937e80b005d8b53c")
PPO = "f3549ad8662340ef8318cfc232d50ff4"
UNSEALED_PPO = "b9cb6fc529ab4fe2affdc171cafa15eb"
UNCERTAIN_BASE = "085ac4ee5889498e870681d81fdddc87"
NEGATIVES = ("aa8785eb77b84dbab883149b4972feef", "dbbf0f718a444797b2a8443a8785a734",
             "63b03cd72e0043ca9ae654dbccff4a42", "9746f4056ead423daf1b54fe994c0be4",
             "e11547d9f22f4eb1a314a95a1f0be1e6")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    path = Path(path)
    require(path.resolve(strict=True) == path.absolute() and path.is_file(), "Aliased/non-file artifact: " + str(path))
    return account.base.sha(path)


def document(path):
    sha(path)
    return _json(Path(path).read_bytes())


def snapshot(path, *, reconciliations=False):
    """mode=ro forbids even recovery writes; never use a supervisor DB helper."""
    before = sha(path)
    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True, timeout=1.)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        rows = db.execute("SELECT payload FROM jobs ORDER BY rowid").fetchall()
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        metadata = dict(db.execute("SELECT key,value FROM metadata")) if "metadata" in tables else {}
        receipts = db.execute("SELECT id,receipt FROM accounting_reconciliations ORDER BY rowid").fetchall() if reconciliations else []
        triggers = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger'"))
    require(sha(path) == before, "Ledger changed while reading")
    return dict(sha256=before, raw=[r[0] for r in rows], jobs=[_json(r[0]) for r in rows],
                metadata=metadata, receipts=receipts, triggers=triggers)


def totals(jobs, rules):
    require(all(j["state"] in account.FINAL for j in jobs), "Nonfinal job; stop audit")
    runtime = sum(j["charged_runtime_s"] for j in jobs)
    pools = {p: sum(j["quota"]["episodes"] for j in jobs if j["pool"] == p) for p in account.POOLS}
    evaluation = [j for j in jobs if j["pool"] == "evaluation"]
    used = dict(episodes=pools["evaluation"],
                native_intervals=sum(j["charged_counts"]["native_intervals"] for j in evaluation),
                runtime_s=sum(j["charged_runtime_s"] for j in evaluation))
    return dict(spent_counts={k: sum(j["charged_counts"][k] for j in jobs) for k in account.COUNTERS},
        completed_runtime_s=runtime, open_reserved_runtime_s=0,
        remaining_unreserved_runtime_s=max(0., rules["aggregate_runtime_s"] - runtime),
        episode_slots_spent=sum(j["quota"]["episodes"] for j in jobs), accounted_runtime_s=runtime,
        accounted_cpu_s=sum(j["charged_cpu_s"] for j in jobs),
        accounted_artifact_bytes=account.METADATA_HEADROOM + sum(j["charged_artifact_bytes"] for j in jobs),
        pool_native_starts=pools, evaluation_protected_remainder={k: max(0, v - used[k]) for k, v in rules["evaluation_escrow"].items()},
        attempts=len(jobs), training_attempts=sum(j["kind"] == "training" for j in jobs),
        render_attempts=sum(j["kind"] == "render" for j in jobs),
        render_runtime_s=sum(j["charged_runtime_s"] for j in jobs if j["kind"] == "render"))


def sealed_files(job, *, complete=True):
    directory = Path(job["output"])
    files = job["details"]["files"]
    if complete:
        require(files and set(files) == {p.name for p in directory.iterdir() if p.name != "supervisor.json"},
                "Incomplete sealed inventory: " + job["id"])
    for name, digest in files.items():
        require(Path(name).name == name and name not in (".", ".."), "Unsafe sealed filename")
        require(sha(directory / name) == digest, "Sealed file hash mismatch: " + job["id"] + "/" + name)
    return dict(files)


def counts(job, result):
    """Return confirmed actuals or None, never substitute provisional telemetry."""
    account.valid_counts(job["quota"], job["quota"])
    account.valid_counts(job["charged_counts"], job["quota"])
    require(type(job.get("actual_complete")) is bool, "Missing final-counter seal status")
    if job.get("actual") is not None:
        account.valid_counts(job["actual"], job["quota"])
    require(job["charged_counts"]["episodes"] == job["quota"]["episodes"], "Native starts refunded")
    for field, cap in (("charged_runtime_s", job["runtime_cap_s"]),
                       ("charged_cpu_s", 2 * job["runtime_cap_s"]),
                       ("charged_artifact_bytes", job["artifact_cap_bytes"])):
        value = job[field]
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= cap, "Invalid charge: " + field)
    require(job["charged_cpu_s"] == 2 * job["charged_runtime_s"], "CPU bound mismatch")
    if not job.get("actual_complete", False):
        require(result is None, "Unsealed result cannot be promoted")
        require(job["state"] == "uncertain" or job.get("reconciled_from_uncertain"), "Unknown exposure not marked")
        require(job["charged_counts"] == job["quota"] and job["charged_runtime_s"] == job["runtime_cap_s"]
                and job["charged_artifact_bytes"] == job["artifact_cap_bytes"], "Full unknown upper charges not retained")
        return None
    require(result is not None, "Final counters without result/failure receipt")
    actual = result["actual_resources"]
    account.valid_counts(actual, job["quota"])
    require(job["actual"] == actual and job["charged_counts"] == dict(actual, episodes=job["quota"]["episodes"]),
            "DB/result actual or charged counts mismatch")
    if job["kind"] == "check":
        require(not any(actual.values()) and result["native_execution"] is False, "Nonphysical check spent native resources")
    else:
        require(type(result.get("native_steps")) is int and result["native_steps"] == actual["native_intervals"], "Native scalar mismatch")
    if "policy_decisions" in result:
        require(type(result["policy_decisions"]) is int and result["policy_decisions"] == actual["policy_decisions"], "Policy scalar mismatch")
    if isinstance(result.get("decisions"), list):
        returned = len(result["decisions"])
        if returned != actual["policy_decisions"]:
            # Early producers omitted the last row when causal validation raised,
            # while the owner scalar and final budget retained that decision.
            require(returned + 1 == actual["policy_decisions"] and result["physical_success"] is False
                    and result["complete"] is False and result.get("error")
                    and "actual counters differ from observed execution" in result.get("problems", [])
                    and result.get("final_info", {}).get("policy_decisions") == actual["policy_decisions"],
                    "Policy decision scope mismatch: " + job["id"])
    if "policy_decisions" in result.get("final_info", {}):
        require(result["final_info"]["policy_decisions"] == actual["policy_decisions"], "Final policy count mismatch")
    if actual["native_intervals"] and job["kind"] != "training":
        native_metrics(result, job["config"]["dt"])
    if job["kind"] == "training":
        require(type(result["optimizer_updates"]) is int and result["optimizer_updates"] == actual["optimizer_updates"], "Optimizer scalar mismatch")
    return actual


def native_metrics(result, dt):
    native = result["actual_resources"]["native_intervals"]
    require(type(result["fatigue_updates"]) is int and result["fatigue_updates"] == result["native_steps"] == native,
            "Native/fatigue mismatch")
    if "recorder_steps" in result:
        require(result["recorder_steps"] == native, "Recorder clock mismatch")
    physical, quality = result["physical_metrics"], result["quality"]
    require(quality["timestep_s"] == dt, "Quality timestep mismatch")
    require(sum(physical[p]["native_intervals"] for p in ("source", "actions")) == native, "Physical clock scope mismatch")
    for phase in ("source", "actions"):
        raw, bucket = physical[phase], quality[phase]
        n = raw["native_intervals"]
        require(type(n) is int and n >= 0 and bucket["native_intervals"] == bucket["fatigue_updates"] == n,
                "Phase native/fatigue mismatch")
        require(bucket["counts"]["native_intervals"] == bucket["counts"]["fatigue_updates"] == n, "Nested phase counts mismatch")
        require(math.isclose(raw["end_time_s"] - raw["start_time_s"], n * dt, abs_tol=1e-7)
                and math.isclose(bucket["duration_s"], n * dt, abs_tol=1e-8), "Phase duration mismatch")
    require(physical["source"]["start_time_s"] == 0
            and physical["source"]["end_time_s"] == physical["actions"]["start_time_s"], "Discontinuous source/actions clock")


def verify_ppo(job, result):
    directory, actual = Path(job["output"]), result["actual_resources"]
    episodes = result["episodes"]
    require(result["scheduled_episodes"] == result["actual_episode_starts"] == len(episodes) == actual["episodes"] == 4,
            "PPO four-episode aggregate scope mismatch")
    for i, episode in enumerate(episodes):
        require(document(directory / f"episode-{i:03d}-summary.json") == episode, "PPO episode sidecar mismatch")
        account.valid_counts(episode["actual_resources"], job["quota"])
        require(episode["complete"] is True and episode["actual_resources"]["episodes"] == 1, "Incomplete PPO episode")
        native_metrics(episode, .002)
        require(sha(directory / f"episode-{i:03d}-replay.npz") == episode["replay_sha256"], "PPO replay hash mismatch")
        require(episode["final_info"]["policy_decisions"] == episode["actual_resources"]["policy_decisions"], "PPO policy scope mismatch")
    require({k: sum(e["actual_resources"][k] for e in episodes) for k in account.COUNTERS} == actual,
            "PPO episode counters do not sum to global actuals")
    history = document(directory / "numerical_history.json")
    require(history["actual_resources"] == actual and history["optimizer_calls_completed"] == result["optimizer_calls_completed"]
            == actual["optimizer_updates"], "PPO numerical history mismatch")
    require(all(e["native_outcome_success"] is False for e in episodes) and result["training_episode_successes"] == 0,
            "PPO negative outcomes changed")


def reconciliation(snapshot_data, rules, directory):
    require(len(snapshot_data["receipts"]) == 1, "Unexpected reconciliation inventory")
    identity, encoded = snapshot_data["receipts"][0]
    receipt = _json(encoded)
    require(identity == receipt["id"] == RECONCILIATION, "Wrong historical reconciliation")
    require(receipt == document(directory / f"reconciliation-{identity}.json"), "DB/export reconciliation mismatch")
    require(receipt["authorization_sha256"] == AUTH_SHA and receipt["proposal_sha256"] == account.PROPOSAL_SHA256,
            "Reconciliation authority mismatch")
    for operation in ("update", "delete", "replace"):
        trigger = snapshot_data["triggers"].get("reconciliation_no_" + operation, "")
        event = operation.upper() if operation != "replace" else "INSERT"
        condition = " WHEN EXISTS(SELECT 1 FROM accounting_reconciliations WHERE id=NEW.id)" if operation == "replace" else ""
        expected_trigger = (f"CREATE TRIGGER reconciliation_no_{operation} BEFORE {event} ON accounting_reconciliations{condition} "
                            "BEGIN SELECT RAISE(ABORT, 'Reconciliation evidence is append-only'); END")
        require(" ".join(trigger.split()).replace("IF NOT EXISTS ", "") == expected_trigger,
                "Missing append-only reconciliation trigger")
    require(receipt["before"]["halt"] == account.SQLITE_ACCOUNTING_HALT and receipt["after"]["halt"] is None,
            "Historical halt transition mismatch")
    n = receipt["before"]["totals"]["attempts"]
    before = snapshot_data["jobs"][:n].copy()
    after = snapshot_data["jobs"][:n]
    entries = receipt["jobs"]
    require({e["job_id"] for e in entries} == {"221763862f93400ab269eaf81aeadfa2", "311195eab8b344b89c6466aa6a12b914"},
            "Wrong SQLite cohort")
    for entry in entries:
        old, new = _json(entry["before_payload"]), _json(entry["after_payload"])
        index = next(i for i, j in enumerate(before) if j["id"] == entry["job_id"])
        require(hashlib.sha256(entry["before_payload"].encode()).hexdigest() == entry["before_payload_sha256"], "Raw before payload hash mismatch")
        require(snapshot_data["raw"][index] == entry["after_payload"] and after[index] == new, "Raw after payload differs from DB")
        original = directory / entry["job_id"] / "supervisor.json"
        require(sha(original) == entry["supervisor_receipt_sha256"] and document(original) == old, "Original uncertain supervisor receipt changed")
        require(old["state"] == "uncertain" and new["state"] == "failed" and new["actual_complete"] is False, "Wrong cohort state transition")
        changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
        require(changed == {"state", "actual_complete", "reconciled_from_uncertain"} - ({"actual_complete"} if old.get("actual_complete") is False else set()),
                "Reconciliation modified historical payload fields")
        link = new["reconciled_from_uncertain"]
        require(link["reconciliation_id"] == identity and link["full_upper_charges_retained"] is True
                and link["stop_basis"] == entry["stop_basis"] and link["cause"] == old["details"]["reason"], "Reconciliation link mismatch")
        counts(old, None)
        counts(new, None)
        runtime = entry["runtime_evidence"]
        attestation = runtime["attestation"]
        require(attestation["supervisor_sha256"] == entry["supervisor_receipt_sha256"] and attestation["process_group_stopped"] is True
                and abs(runtime["verified_runtime_s"] - (old["ended_at_utc"] - old["started_at_utc"])) <= 1.
                and runtime["verified_runtime_s"] + 1 <= old["runtime_cap_s"], "Legacy cleanup attestation mismatch")
        before[index] = old
    primary = next(j for j in before if j["id"] == entries[0]["job_id"])
    require(primary["watchdog_stop"] == primary["details"]["reason"] == account.SQLITE_ACCOUNTING_HALT
            and entries[0]["stop_basis"] == {"kind": "exact_sqlite_accounting_halt"}, "Historical SQLite primary mismatch")
    companion = next(j for j in before if j["id"] == entries[1]["job_id"])
    basis = entries[1]["stop_basis"]
    overlap = min(primary["ended_at_utc"], companion["ended_at_utc"]) - max(primary["started_at_utc"], companion["started_at_utc"])
    delta = companion["ended_at_utc"] - primary["ended_at_utc"]
    require(companion["details"]["reason"] == account.UNKNOWN_EXPOSURE_REASON
            and companion["details"]["accounting_error"] == "Missing final worker counters"
            and primary["producer_git"] == companion["producer_git"] == basis["producer_git"]
            and primary["sources"] == companion["sources"] and primary["boot_id"] == companion["boot_id"] == basis["boot_id"]
            and basis["kind"] == "propagated_sqlite_cohort_cleanup" and basis["initiating_cause"] == account.SQLITE_ACCOUNTING_HALT
            and basis["completion_bound_s"] == account.COHORT_CLEANUP_S and basis["frozen_inventory_matches"] is True
            and overlap > 0 and abs(delta) <= account.COHORT_CLEANUP_S
            and basis["primaries"] == [dict(primary_job_id=primary["id"], overlap_s=overlap, completion_delta_s=delta)],
            "Historical bounded SQLite companion inference mismatch")
    require(totals(before, rules) == receipt["before"]["totals"] == receipt["after"]["totals"] == totals(after, rules),
            "Historical before/after totals changed")
    proof = receipt["process_proof"]
    expected = {(j["id"], role, j[role], j[start], j["boot_id"]) for j in before
                for role, start in (("pid", "process_start"), ("owner_pid", "owner_start"), ("watchdog_pid", "watchdog_start")) if j.get(role)}
    observed = {(p["job_id"], p["role"], p["pid"], p["start"], p["boot_id"]) for p in proof["identities"] if p["dead"] is True}
    require(expected == observed and len(observed) == len(proof["identities"]) and proof["boot_id"] == primary["boot_id"]
            and proof["token_census"] == "No live same-UID post-launch token-owned processes", "Historical process proof mismatch")
    return dict(id=identity, export_sha256=sha(directory / f"reconciliation-{identity}.json"),
                db_receipt_sha256=hashlib.sha256(encoded.encode()).hexdigest(), original_uncertain_receipts_preserved=True,
                raw_payloads_and_totals_verified=True, full_upper_charges_retained=True,
                cohort_cause_scope="Exact SQLite primary plus bounded same-source/boot cleanup inference; not direct signal provenance")


def quality_row(job, result, *, model_sha256=None):
    quality, physical = result["quality"], result["physical_metrics"]
    phases = {}
    for phase in ("source", "actions"):
        bucket, raw = quality[phase], physical[phase]
        metrics = bucket["metrics"]
        jerk = metrics["fd_jerk_rad_s3"]
        work = metrics["work_absolute_J"]["sum"]
        require(len(work) == len(jerk["rms"]) == len(jerk["max_abs"]) == 25, "Joint metric dimensions changed")
        row = dict(native_intervals=raw["native_intervals"], duration_s=raw["end_time_s"] - raw["start_time_s"],
            work_absolute_J=sum(work), work_per_joint_J=work,
            raw_max_joint_rms_jerk_rad_s3=max(jerk["rms"]), raw_peak_jerk_rad_s3=max(jerk["max_abs"]),
            rom_violation_max_rad=raw["rom_violation_max_rad"], motor_violation_max_Nm=raw["motor_violation_max_Nm"],
            root_actuation_max_abs=raw["root_actuation_max_abs"], external_force_max_abs=raw["external_force_max_abs"],
            root_linear_speed_max_m_s=raw["root_linear_speed_max_m_s"], root_angular_speed_max_rad_s=raw["root_angular_speed_max_rad_s"],
            hinge_speed_max_rad_s=raw["hinge_speed_max_rad_s"])
        filtered = metrics.get("filtered_jerk_rad_s3")
        row["filtered_jerk"] = None if filtered is None else dict(
            max_joint_rms_rad_s3=max(filtered["rms"]), peak_rad_s3=max(filtered["max_abs"]),
            samples=filtered["samples"], definition=quality["filtered_jerk_definition"])
        phases[phase] = row
    return dict(physical_success=result["physical_success"], full_route=job["config"].get("mode") == "route" and result["physical_success"] is True,
        dt_s=job["config"]["dt"], profile=job["config"]["profile"], profile_scales=job["config"].get("profile_scales", {}),
        world=job["config"]["world"], declared_world_config=job["config"].get("world_config"),
        physical_profile=result.get("profile", result.get("fixture_inputs", {}).get("profile")),
        compiled_model_xml_sha256=model_sha256 or job["details"]["files"]["model.xml"], joint_names=quality["actuator_joints"],
        work_definition=quality["work_definition"], raw_jerk_definition="Native finite-difference generalized hinge acceleration derivative; recorded source/action buckets, no smoothing",
        seam="legacy stopped-reference readiness" if job["kind"] == "baseline" else "motor event handoff, actual 0.5s readiness, reference history retained",
        phases=phases)


def compare_quality(left, right):
    require(left["full_route"] and right["full_route"], "Failed prefixes are not improvement comparisons")
    for key in ("dt_s", "profile", "profile_scales", "world", "compiled_model_xml_sha256", "joint_names", "work_definition", "raw_jerk_definition"):
        require(left[key] == right[key], "Unmatched quality comparison: " + key)
    require(left["compiled_model_xml_sha256"] is not None, "Missing compiled profile/world identity")
    if left["physical_profile"] is not None and right["physical_profile"] is not None:
        require(left["physical_profile"] == right["physical_profile"], "Unmatched quality comparison: physical_profile")
    if left["declared_world_config"] is not None and right["declared_world_config"] is not None:
        require(left["declared_world_config"] == right["declared_world_config"], "Unmatched quality comparison: declared_world_config")
    ratios = {phase: {key: right["phases"][phase][key] / left["phases"][phase][key]
              for key in ("duration_s", "work_absolute_J", "raw_max_joint_rms_jerk_rad_s3", "raw_peak_jerk_rad_s3")}
              for phase in ("source", "actions")}
    comparable = all(left["phases"][p]["filtered_jerk"] is not None and right["phases"][p]["filtered_jerk"] is not None
                     and left["phases"][p]["filtered_jerk"]["definition"] == right["phases"][p]["filtered_jerk"]["definition"] for p in ("source", "actions"))
    return dict(candidate_over_frozen_ratios=ratios, seam_protocols_identical=left["seam"] == right["seam"],
                filtered_comparison_available=comparable, filtered_comparison=None,
                scope="Matched BASE fixed-world native clock, successful full routes; different seam protocols and producer versions, not RL superiority")


def route_witness(job, result):
    goals = [("LEFT_FOOT", "foot_target"), ("RIGHT_HAND", "reach_target"),
             ("RIGHT_FOOT", "right_foot_target"), ("LEFT_HAND", "left_reach_target")]
    require(result["physical_success"] is True and result["complete"] is True and result["problems"] == []
            and result["error"] is None and job["config"]["mode"] == "route", "Incomplete fallback route witness")
    require(result["actual_pelvis_rise_m"] >= .08 and result["final_measurement"]["contacts"] == dict(goals)
            and result["final_measurement"]["contacts_valid"] is True, "Fallback final route measurement mismatch")
    if job["kind"] == "baseline":
        require([(m["moving_limb"], m["target"]) for m in result["moves"]] == goals
                and all(m["success"] is True for m in result["moves"]), "Frozen route move mismatch")
    else:
        info = result["final_info"]
        require(info["climb_success"] is True and info["completed_moves"] == 4 and info["readiness"]["ready"] is True
                and info["readiness"]["duration"] >= .5 - 1e-8, "Motor route readiness mismatch")
        require([(e["limb"], e["target"]) for e in result["events"] if e.get("event") == "MOVE_READY"] == goals,
                "Motor route event order mismatch")
    require(result["physical_metrics"]["model"]["root_actuator_count"] == 0, "Root actuator in route witness")
    for phase in ("source", "actions"):
        raw = result["physical_metrics"][phase]
        require(all(raw[k] == 0 for k in ("rom_violation_max_rad", "motor_violation_max_Nm", "root_actuation_max_abs",
                    "external_force_max_abs", "clock_errors", "unavailable_intervals", "warning_count_max")), "Fallback physical guard violation")


def prior_accounts(cache):
    old = snapshot(ROOT / "outputs/macro2/ledger.sqlite3")
    require(not old["jobs"], "Expired first account admitted jobs")
    confirmation_path = ROOT / "outputs/macro2-active-v2-closeout-confirmation-v1.json"
    confirmation = document(confirmation_path)
    active = snapshot(ROOT / "outputs/macro2-active-v2/ledger.sqlite3")
    require(active["sha256"] == confirmation["ledger_sha256"] == "c2f62cf282c527b220223ccc1069d6b0ab257c9ba72c580181f41d7a389f8bd3", "Old active ledger changed")
    require(active["metadata"]["authorization_sha256"] == sha(account.base.AUTH) == confirmation["authorization_sha256"], "Old active authority changed")
    require(len(active["jobs"]) == confirmation["job_count"] == 28 and all(j["state"] in account.FINAL for j in active["jobs"])
            and sum(j["quota"]["episodes"] for j in active["jobs"]) == 12, "Old twelve-start closeout changed")
    for relative, digest in confirmation["original_expired_files"].items():
        require(sha(ROOT / relative) == digest == hashlib.sha256(_git(ROOT, "show", "998ba88:" + relative)).hexdigest(), "Expired source/authority changed")
    for job in active["jobs"]:
        directory = Path(job["output"])
        account.base.WorkerBudget.verify_request(document(directory / "request.json"), job)
        require(document(directory / "supervisor.json") == job, "Old supervisor changed")
        if job["kind"] != "check":
            cache.setdefault(job["producer_git"], None)
            if cache[job["producer_git"]] is None:
                cache[job["producer_git"]] = oldgit_sources(job["producer_git"])
            require(job["sources"] == cache[job["producer_git"]], "Old producer mismatch")
        for name, digest in job["details"].get("files", {}).items():
            require(sha(directory / name) == digest, "Old sealed artifact changed")
        pin = confirmation["artifacts"][job["id"]]
        require(sha(directory / "request.json") == pin["request_sha256"]
                and sha(directory / pin["result_filename"]) == pin["result_sha256"], "Old closeout artifact changed")
    return dict(expired_jobs=0, active_jobs=28, active_native_starts=12,
                ledger_sha256={"macro2": old["sha256"], "macro2-active-v2": active["sha256"]},
                confirmation_sha256=sha(confirmation_path), original_expired_files=confirmation["original_expired_files"],
                existing_scene_only_videos=3, new_exports=0)


def audit(output):
    output = Path(output).absolute()
    require(output.parent in (ROOT / "outputs", account.RUNS) and output.parent.resolve(strict=True) == output.parent
            and not output.exists() and not output.is_symlink(), "Require an exclusive report under local outputs/ or account root")
    require(sha(account.AUTH) == AUTH_SHA and sha(account.PROPOSAL) == account.PROPOSAL_SHA256, "Immutable follow-up authority changed")
    rules = document(account.AUTH)
    require(rules["cost_usd"] == 0 and rules["gpu_physics_authorized"] is False and rules["learner_gpu_authorized"] is False, "GPU/paid authority changed")
    current = snapshot(account.RUNS / "ledger.sqlite3", reconciliations=True)
    require(current["metadata"] == {"authorization_sha256": AUTH_SHA, "halt": HALT}, "Current worker-cap halt/authority must remain")
    jobs = current["jobs"]
    require(len(jobs) == 34 and all(j["state"] in account.FINAL for j in jobs), "Require all 34 jobs FINAL")
    require({j["id"] for j in jobs if j["state"] == "uncertain"} == {UNSEALED_PPO, UNCERTAIN_BASE}, "Uncertain cohort changed")
    process_proof = account.reconciliation_process_proof(jobs)
    historical = verify_baseline()
    require(historical["audit_passed"] and historical["files_verified"] == 32 and historical["controller_src_files"] == 45
            and historical["fresh_native_verification"] is False, "Independent historical baseline audit failed")
    cache = {}
    prior = prior_accounts(cache)
    reconciled = reconciliation(current, rules, account.RUNS)
    artifacts, receipts, cases, metrics, observed, complete_seals, counter_caveats = {}, {}, {}, {}, {}, {}, {}
    confirmed = dict.fromkeys(account.COUNTERS, 0)
    upper = dict.fromkeys(account.COUNTERS, 0)
    unknown = []
    witnesses = FROZEN + HYBRID + (CAPABILITY,) + MORPH
    for job in jobs:
        identity = job["id"]
        directory = account.RUNS / identity
        require(Path(job["output"]) == directory and directory.resolve() == directory, "Wrong job output identity")
        require(job["authorization_sha256"] == AUTH_SHA and job["proposal_sha256"] == account.PROPOSAL_SHA256, "Job authority mismatch")
        account.WorkerBudget.verify_request(document(directory / "request.json"), job)
        producer = job["producer_git"]
        if producer not in cache:
            cache[producer] = oldgit_sources(producer)
        if producer not in complete_seals:
            complete_seals[producer] = b"def receipt_files(" in _git(ROOT, "show", producer + ":scripts/followup_budget.py")
        require(job["sources"] == cache[producer], "Archived Git source inventory mismatch: " + identity)
        receipts[identity] = sha(directory / "supervisor.json")
        original = document(directory / "supervisor.json")
        require(original == job or job.get("reconciled_from_uncertain", {}).get("reconciliation_id") == RECONCILIATION,
                "Supervisor/DB mismatch")
        artifacts[identity] = sealed_files(job, complete=complete_seals[producer])
        observed[identity] = {p.name: sha(p) for p in directory.iterdir() if p.name != "supervisor.json"}
        result = document(directory / "result.json") if "result.json" in observed[identity] else None
        if result is None and "failure.json" in observed[identity]:
            result = document(directory / "failure.json")
        actual = counts(job, result)
        if actual is None:
            unknown.append(identity)
            for k in upper:
                upper[k] += job["quota"][k]
        else:
            for k in confirmed:
                confirmed[k] += actual[k]
            require(result["sources_unchanged"] is True and result["producer_git"] == producer, "Result producer/source mismatch")
            if isinstance(result.get("decisions"), list) and len(result["decisions"]) != actual["policy_decisions"]:
                counter_caveats[identity] = dict(sealed_actual_policy_decisions=actual["policy_decisions"],
                    returned_decision_rows=len(result["decisions"]), owner_scalar=result["final_info"]["policy_decisions"],
                    error=result["error"], scope="One charged/owner-counted terminal decision has no returned causal row; physical negative, no refund or success promotion")
            if job["kind"] == "training":
                require(sha(directory / "policy.pt") == result["policy_sha256"], "Checkpoint byte hash mismatch")
            if identity == PPO:
                verify_ppo(job, result)
            if identity in witnesses:
                route_witness(job, result)
            if "record.json" in observed[identity]:
                record = document(directory / "record.json")
                require(record["payload_sha256"] == _payload(record) and record["wrapper_stats"]["step_calls"] == result["native_steps"]
                        and record["dt_s"] == job["config"]["dt"] and record["model_xml_sha256"] == sha(directory / "model.xml")
                        and record["trajectory_sha256"] == sha(directory / "trajectory.npz"), "Native recording links mismatch")
            if "quality" in result and "physical_metrics" in result:
                metrics[identity] = quality_row(job, result, model_sha256=observed[identity]["model.xml"])
        cases[identity] = dict(id=identity, state=job["state"], kind=job["kind"], producer_git=producer, config=job["config"],
            result_sha256=artifacts[identity].get("result.json"), physical_success=result.get("physical_success", False) if result else False,
            actual_resources=actual, charged_counts=job["charged_counts"], full_upper_bound=actual is None,
            charged_runtime_s=job["charged_runtime_s"], charged_cpu_s=job["charged_cpu_s"], charged_artifact_bytes=job["charged_artifact_bytes"],
            checkpoint_approved_as_completed_training=actual is not None and job["kind"] == "training" and result.get("complete") is True,
            learned_policy_qualified=False)
    status = totals(jobs, rules)
    require(status["pool_native_starts"] == dict(diagnostic=21, training=8, evaluation=5)
            and status["episode_slots_spent"] == 34 and status["training_attempts"] == 7 and status["render_attempts"] == 0, "Closeout attempts/native pools mismatch")
    require(confirmed["optimizer_updates"] == 48024 and upper["optimizer_updates"] == 12800
            and status["spent_counts"]["optimizer_updates"] == 60824, "Global optimizer total mismatch")
    for k in account.COUNTERS:
        require(confirmed[k] + upper[k] == status["spent_counts"][k], "Confirmed/upper charged scope mismatch: " + k)
    for identity in BC:
        require(cases[identity]["actual_resources"]["optimizer_updates"] == 12000, "BC completed count mismatch")
    require(cases[PPO]["actual_resources"]["optimizer_updates"] == 24, "PPO completed count mismatch")
    require(all(cases[i]["physical_success"] is True and metrics[i]["full_route"] for i in witnesses), "Fallback success missing")
    require(all(cases[i]["physical_success"] is False for i in NEGATIVES + (UNIFORM, PPO)), "Negative qualification promoted")
    require(metrics[CAPABILITY]["physical_profile"]["strength_scale"] == .9
            and math.isclose(metrics[CAPABILITY]["physical_profile"]["grip_capacity"], 850 * .85), "Capability variation missing")
    for identity in MORPH:
        require(all(math.isclose(metrics[identity]["physical_profile"][k], metrics[HYBRID[0]]["physical_profile"][k] * 1.05)
                    for k in ("upper_arm_length", "forearm_length", "thigh_length", "shin_length")), "Known +5% morphology missing")
        require(metrics[identity]["world"] == metrics[HYBRID[0]]["world"], "World changed with morphology")
    require(cases[UNCERTAIN_BASE]["charged_counts"]["native_intervals"] == 31000
            and cases[UNSEALED_PPO]["charged_counts"]["native_intervals"] == 124000
            and cases[UNSEALED_PPO]["charged_counts"]["episodes"] == 4, "Current unknown native upper bounds changed")
    telemetry = document(account.RUNS / UNSEALED_PPO / "numerical_history.json")
    account.valid_counts(telemetry["actual_resources"], next(j["quota"] for j in jobs if j["id"] == UNSEALED_PPO))
    require(telemetry["actual_resources"]["optimizer_updates"] == 26 and not cases[UNSEALED_PPO]["checkpoint_approved_as_completed_training"], "Unsealed PPO promoted")
    limits = {}
    used_fields = dict(jobs="attempts", training_jobs="training_attempts", native_episode_starts="episode_slots_spent",
        aggregate_runtime_s="accounted_runtime_s", aggregate_cpu_s="accounted_cpu_s", artifact_bytes="accounted_artifact_bytes",
        render_jobs="render_attempts", render_runtime_s="render_runtime_s")
    for key, field in used_fields.items():
        used = status[field]
        require(0 <= used <= rules[key], "Aggregate limit exceeded: " + key)
        limits[key] = dict(limit=rules[key], used=used, remaining=rules[key] - used)
    for key in ("policy_decisions", "native_intervals", "optimizer_updates"):
        used = status["spent_counts"][key]
        require(0 <= used <= rules[key], "Count limit exceeded: " + key)
        limits[key] = dict(limit=rules[key], used=used, remaining=rules[key] - used)
    limits["native_pools"] = {p: dict(limit=cap, used=status["pool_native_starts"][p], remaining=cap - status["pool_native_starts"][p])
                              for p, cap in rules["pool_native_starts"].items()}
    comparisons = {f"{a}:{b}": compare_quality(metrics[a], metrics[b]) for a, b in zip(FROZEN, HYBRID)}
    require(all(metrics[i]["phases"]["actions"]["filtered_jerk"] is None for i in FROZEN), "Older baseline unexpectedly has filtered metrics")
    # Recheck evidence at the write boundary, not just at the initial snapshot.
    process_proof_after = account.reconciliation_process_proof(jobs)
    require(sha(account.AUTH) == AUTH_SHA and sha(account.PROPOSAL) == account.PROPOSAL_SHA256, "Authority changed during audit")
    for job in jobs:
        require(sha(Path(job["output"]) / "supervisor.json") == receipts[job["id"]], "Supervisor changed during audit")
        require(sealed_files(job, complete=complete_seals[job["producer_git"]]) == artifacts[job["id"]], "Sealed artifacts changed during audit")
        require({p.name: sha(p) for p in Path(job["output"]).iterdir() if p.name != "supervisor.json"} == observed[job["id"]],
                "Observed artifacts changed during audit")
    db_hashes = {"macro2-followup-v1": current["sha256"], **prior["ledger_sha256"]}
    require(all(sha(ROOT / "outputs" / name / "ledger.sqlite3") == digest for name, digest in db_hashes.items()), "Account DB bytes changed during audit")
    report = dict(format_version="macro2_followup_closeout_audit_v1", audit_passed=True, macro2_complete=False,
        authorization_sha256=AUTH_SHA, proposal_sha256=account.PROPOSAL_SHA256, stopped_reason=HALT,
        all_heavy_execution_blocked=True, admission_probes_performed=False, reconciliation_performed=False,
        ledger_sha256_before=db_hashes, ledger_sha256_after=db_hashes, ledger_bytes_unchanged=True,
        supervisor_receipt_sha256=receipts, original_supervisor_receipts_preserved=True,
        historical_baseline=historical, prior_accounts=prior, historical_reconciliation=reconciled,
        all_jobs_final=True, job_states=dict(Counter(j["state"] for j in jobs)), live_owned_workers=0,
        process_proof_before=process_proof, process_proof_after=process_proof_after,
        confirmed_sealed_actual_counts=confirmed, unknown_full_quota_upper_counts=upper,
        policy_counter_scope_caveats=counter_caveats,
        charged_counts=status["spent_counts"], unknown_job_ids=unknown, accounting=status, limits=limits,
        cpu_accounting="Conservative two-affinity-CPU runtime upper bound, not measured CPU utilization",
        fallback_witnesses={i: cases[i] for i in witnesses}, single_uniform_configuration_qualified=False,
        failed_uniform_case=cases[UNIFORM], capability_success=cases[CAPABILITY], known_morphology_successes={i: cases[i] for i in MORPH},
        strongest_whole_baseline="Frozen Macro1 reference impedance, not QP; fresh recorded 2ms/1ms successes, no fresh execution by this audit",
        learned_policy_status="UNQUALIFIED: all frozen v3 BC seeds and seed101 PPO validation negative; old v2 BC negative; no stable learned full climb or RL superiority",
        learned_validation_negatives={i: cases[i] for i in NEGATIVES}, confirmed_bc_updates=48000,
        confirmed_ppo_updates=24, unsealed_ppo=dict(case=cases[UNSEALED_PPO], reported_telemetry=telemetry["actual_resources"],
            telemetry_scope="26 artifact-reported updates, NOT confirmed sealed actuals; policy/replays/history exist but no result/final counters; not an approved completed checkpoint"),
        quality_cases=metrics, matched_full_route_quality=comparisons,
        qualification_scope="Witnesses have distinct source versions/configuration flags. Known +5% and capability cases are not blind; their successes do not qualify one uniform controller across all cases.",
        gaps=["Missing blind profile x world matrix and ablations", "No completed PPO-from-scratch or remaining PPO seeds",
              "No learned whole-route/capability/generalization qualification", "Older fresh frozen producers lack filtered jerk; no fabricated baseline filtered comparison",
              "Failed uniform prefix is not an efficiency improvement", "Three existing scene-only videos remain in old v2 account; zero follow-up renders/exports",
              "Early producers sealed selected files only; additional byte hashes are current observations, not retroactive historical seals"],
        artifacts=artifacts, observed_unsealed_files={i: {n: h for n, h in files.items() if n not in artifacts[i]} for i, files in observed.items()
                                                    if set(files) != set(artifacts[i])},
        complete_seal_contract_by_producer=complete_seals,
        paid_cost_usd=0, gpu_physics_jobs=0, learner_gpu_jobs=0, render_jobs=0, new_exports=0,
        audit_native_steps=0, audit_optimizer_updates=0, expensive_job_hours_charged_by_audit=0,
        scope="Read-only SQLite mode=ro, JSON, byte hashes and archived Git; no admission, cancellation, reconcile, native/FK, actor, inference, training, render, GPU, checkpoint deserialization or installs")
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    require(len(text.encode()) < 1024**2, "Audit report exceeds small-summary envelope")
    with output.open("x", encoding="ascii") as stream:
        stream.write(text)
    require(all(sha(ROOT / "outputs" / name / "ledger.sqlite3") == digest for name, digest in db_hashes.items()), "DB changed at output boundary")
    return dict(output=str(output), sha256=sha(output), charged_counts=status["spent_counts"],
                confirmed_counts=confirmed, upper_counts=upper, macro2_complete=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(audit(args.output), sort_keys=True, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
        print("Follow-up closeout audit FAIL: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
