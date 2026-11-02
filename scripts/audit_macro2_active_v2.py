#!/usr/bin/env python3
"""Lightweight closeout audit and denied-admission probes. No native integration."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import subprocess
import tarfile

from scripts import active_budget as account


def git_sources(commit):
    archive = subprocess.check_output(["git", "--no-replace-objects", "archive", "--format=tar", commit], cwd=account.ROOT)
    import hashlib
    result = {}
    with tarfile.open(fileobj=BytesIO(archive), mode="r:") as tree:
        for member in tree.getmembers():
            path = Path(member.name)
            if member.isfile() and path.parts[0] in ("src", "scripts", "configs", "tests") and path.suffix in (".py", ".json", ".in", ".lock"):
                result[member.name] = hashlib.sha256(tree.extractfile(member).read()).hexdigest()
    return result


def audit(output):
    if not __debug__:
        raise RuntimeError("Closeout audit requires assertions; disable Python optimization")
    from scripts.run_reliability_tests import install_guards
    guards = install_guards()
    import mujoco
    import numpy as np
    from scripts.verify_macro2_baseline import verify_baseline, _git, _sha
    historical = verify_baseline()
    assert historical["audit_passed"] and not historical["fresh_native_verification"]
    db_path = account.RUNS / "ledger.sqlite3"
    ledger_hash = account.sha(db_path)
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        jobs = [json.loads(row[0]) for row in db.execute("SELECT payload FROM jobs ORDER BY rowid")]
        auth_hash = db.execute("SELECT value FROM metadata WHERE key='authorization_sha256'").fetchone()[0]
    assert auth_hash == account.sha(account.AUTH)
    assert all(job["state"] in account.FINAL for job in jobs)
    assert not any(job["state"] == "uncertain" for job in jobs)
    assert sum(job["quota"]["episodes"] for job in jobs) == 12
    originals = {}
    for path in ("configs/macro2_authorization.json", "configs/macro2_cycle_stop.json", "configs/macro2_resource_proposal.json",
                 "docs/verification/macro2-integrated-development-stop.md", "scripts/macro2_budget.py"):
        expected = _sha(_git(account.ROOT, "show", "998ba88:" + path))
        assert account.sha(account.ROOT / path) == expected, path
        originals[path] = expected
    cache, results, hashes, totals = {}, {}, {}, dict.fromkeys(account.COUNTERS, 0)
    for job in jobs:
        directory = Path(job["output"])
        request = json.loads((directory / "request.json").read_text())
        account.WorkerBudget.verify_request(request, job)
        if job["kind"] != "check":
            commit = job["producer_git"]
            if commit not in cache:
                cache[commit] = git_sources(commit)
            assert job["sources"] == cache[commit], "Source/producer mismatch: " + job["id"]
        for name, digest in job["details"].get("files", {}).items():
            assert account.sha(directory / name) == digest
        name = "result.json" if (directory / "result.json").exists() else "failure.json"
        payload = json.loads((directory / name).read_text())
        hashes[job["id"]] = dict(request_sha256=account.sha(directory / "request.json"),
            result_sha256=account.sha(directory / name), result_filename=name)
        for key in totals:
            assert type(payload["actual_resources"][key]) is int
            assert 0 <= payload["actual_resources"][key] <= job["quota"][key]
            totals[key] += payload["actual_resources"][key]
        assert payload["actual_resources"]["episodes"] == job["quota"]["episodes"]
        if name == "result.json":
            assert payload["sources_unchanged"]
            if payload.get("native_steps", 0):
                assert payload["native_steps"] == payload["fatigue_updates"] == payload["actual_resources"]["native_intervals"]
                record = json.loads((directory / "record.json").read_text())
                assert record["payload_sha256"] == _sha(json.dumps({k: v for k, v in record.items()
                    if k != "payload_sha256"}, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
                assert account.sha(directory / "model.xml") == record["model_xml_sha256"]
                assert account.sha(directory / "trajectory.npz") == record["trajectory_sha256"]
                assert record["wrapper_stats"]["step_calls"] == payload["native_steps"]
                hashes[job["id"]].update(record_sha256=account.sha(directory / "record.json"),
                    model_xml_sha256=record["model_xml_sha256"], trajectory_sha256=record["trajectory_sha256"])
        results[job["id"]] = payload
    assert totals["episodes"] == 12 and totals["optimizer_updates"] == 24014
    baseline_id = "8059b992173343c8aa76ef7b95ee9004"
    teacher_id = "483b5f75b8a94b02933c26505744ce3f"
    longer_id = "199e2d542cbe46348bca6416d4dfa2bc"
    for identity in (baseline_id, teacher_id, longer_id):
        assert results[identity]["physical_success"] and not results[identity]["problems"]
    assert results[baseline_id]["actual_pelvis_rise_m"] >= .08
    assert not results["0eefd27a4de4488caacdd933284b1213"]["physical_success"]
    assert not results["d308a0b67e8d45c7800181ded3589ab8"]["physical_success"]
    assert results["d308a0b67e8d45c7800181ded3589ab8"]["learning"]["optimizer_calls"] == 14
    static, profiles = {}, {}
    for identity in (teacher_id, longer_id):
        directory = account.RUNS / identity
        model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        static[identity] = {model.geom(g).name: (model.geom_type[g].item(), model.geom_size[g].tolist(),
            data.geom_xpos[g].tolist(), data.geom_xmat[g].tolist()) for g in range(model.ngeom)
            if model.body_rootid[model.geom_bodyid[g]] == 0}
        profiles[identity] = json.loads((directory / "record.json").read_text())["profile_name"]
    assert static[teacher_id] == static[longer_id], "Holds moved with morphology"
    longer_job = next(job for job in jobs if job["id"] == longer_id)
    assert longer_job["config"]["longer"] and profiles[longer_id] != profiles[teacher_id]

    case_metrics = {}
    for identity in (baseline_id, teacher_id, "0eefd27a4de4488caacdd933284b1213", "d308a0b67e8d45c7800181ded3589ab8", longer_id):
        result = results[identity]
        bucket = result["quality"]["actions"]
        metrics = bucket["metrics"]
        raw = result["physical_metrics"]["actions"]
        row = dict(physical_success=result["physical_success"], native_action_intervals=raw["native_intervals"],
            native_movement_s=raw["end_time_s"] - raw["start_time_s"],
            work_absolute_J=sum(metrics["work_absolute_J"]["sum"]),
            raw_jerk_max_per_joint_rms_rad_s3=max(metrics["fd_jerk_rad_s3"]["rms"]),
            raw_jerk_peak_rad_s3=max(metrics["fd_jerk_rad_s3"]["max_abs"]),
            actual_rom_violation_rad=raw["rom_violation_max_rad"],
            actual_motor_violation_Nm=raw["motor_violation_max_Nm"],
            root_speed_max_m_s=raw["root_linear_speed_max_m_s"],
            hinge_speed_max_rad_s=raw["hinge_speed_max_rad_s"],
            scope="Full four-transfer route" if identity == baseline_id else "LF skill or failed prefix; failures are not efficiency comparisons")
        intervals = [tick for decision in result.get("decisions", []) for tick in decision["info"].get("intervals", [])]
        if intervals:
            previous = np.zeros(25)
            filtered = []
            for tick in intervals:
                acceleration = np.asarray(tick["raw_acceleration"])
                current = previous + (1. - np.exp(-.002 / .05)) * (acceleration - previous)
                filtered.append((current - previous) / .002)
                previous = current
            row.update(filtered_jerk_max_per_joint_rms_rad_s3=float(np.max(np.sqrt(np.mean(np.square(filtered), axis=0)))),
                filtered_jerk_covered_intervals=len(intervals),
                filtered_jerk_definition="50ms exponential acceleration filter, then native2ms derivative; zero filter at action start; failed final frames may be missing and raw metrics retain them")
        case_metrics[identity] = row

    seconds = sum(job["charged_runtime_s"] for job in jobs)
    assert all(not job["details"].get("hard_limit", False)
        and 0 <= job["charged_runtime_s"] <= job["runtime_cap_s"] for job in jobs)
    assert seconds < 86400 and max(job["charged_runtime_s"] for job in jobs) < 10800
    assert max(job["details"]["peak_total_rss_bytes"] for job in jobs) <= 4294967296
    assert max(job["details"].get("peak_device_vram_bytes", 0) for job in jobs) <= 5368709120
    # An admission probe is not a worker/episode. No extra directory or slot may
    # be created while proving the actual shared account refuses number thirteen.
    supervisor = account.Supervisor()
    before = set(account.RUNS.iterdir())
    quota = dict.fromkeys(account.COUNTERS, 0)
    quota["episodes"] = 1
    try:
        supervisor.reserve("native", dict(audit_only="denied_thirteenth_start"), quota, 3, frozen_sources={})
    except RuntimeError as error:
        assert "episode slots" in str(error)
    else:
        raise AssertionError("The thirteenth start was admitted")
    for kind in ("training", "render"):
        try:
            supervisor.reserve(kind, dict(audit_only="denied_post_cap_" + kind),
                dict.fromkeys(account.COUNTERS, 0), 3, frozen_sources={})
        except RuntimeError as error:
            assert "episode slots" in str(error)
        else:
            raise AssertionError("Heavy execution was admitted after the native cap")
    status = supervisor.status()
    assert status["episode_slots_spent"] == 12 and len(status["jobs"]) == len(jobs)
    assert not status["halt_reason"] and set(account.RUNS.iterdir()) == before
    assert account.sha(db_path) == ledger_hash, "Admission probes changed the ledger"
    assert not guards.violations
    summary = dict(format_version="macro2_active_v2_closeout", macro2_goal_complete=False,
        native_start_limit_exhausted=True, denied_thirteenth_start_verified=True,
        denied_post_cap_training_and_render_verified=True, ledger_unchanged_by_audit=True,
        authorization_sha256=auth_hash, ledger_sha256=ledger_hash,
        aggregate_active_runtime_s=seconds, remaining_runtime_s=86400 - seconds,
        actual_resource_counts=totals, job_count=len(jobs), active_jobs=0,
        peak_total_rss_bytes=max(job["details"]["peak_total_rss_bytes"] for job in jobs),
        peak_total_device_graphics_vram_bytes=max(job["details"].get("peak_device_vram_bytes", 0) for job in jobs),
        paid_cost_usd=0, gpu_physics_jobs=0, learner_gpu_jobs=0,
        historical_integrity_audit_passed=True, original_expired_files=originals,
        native_producer_snapshots_verified=True, native_recording_hashes_verified=True, actual_request_reservations_match=True,
        fixed_static_world_across_baseline_and_longer=True, known_regression_not_blind=True,
        case_metrics=case_metrics, artifacts=hashes,
        strongest_whole_route_controller="Frozen Macro1 reference impedance, freshly reproduced BASE2ms",
        strongest_new_skill="Nonlearning hybrid LF source-aligned world-feedback/loading teacher, BASE and known+5%limbs2ms",
        learned_policy_status="BC and BC+PPO native negatives; no stable learned transfer, full learned climb, RL superiority or learned capability-conditioning claim",
        omissions=["No frozen PPO BASE evaluation", "No masked BC-only native ablation", "No broad blind profile/environment matrix",
            "No learned hands/right-foot skills", "No new1ms moving-skill qualification", "Failed prefixes are not successful energy/smoothness comparisons"],
        audit_scope="Byte/provenance/recorded-metric checks, nonintegrating static FK and denied-admission probes; ledger unchanged, no actor evaluation, native stepping or training", guards=guards.violations)
    account.write(output, summary)
    print(json.dumps(dict(output=str(output), sha256=account.sha(output), runtime_s=seconds,
        native_episode_starts=totals["episodes"], optimizer_calls=totals["optimizer_updates"], goal_complete=False), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.parent != account.ROOT / "outputs" or output.exists() or output.is_symlink():
        parser.error("Require a new local outputs/ summary")
    audit(output)
