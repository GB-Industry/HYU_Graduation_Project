#!/usr/bin/env python3
"""Read-only, offline audit of frozen recovery receipts; never run native code."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from scripts.validate_climbing_skills import file_sha, read_json, value_sha, write_json


def audit(directory):
    directory = Path(directory).resolve()
    report = {"format_version": "skill_recovery_audit_v1", "input": str(directory), "errors": [], "jobs": [],
              "training_authorized": False, "identity_evidence": "in-process claims only; serialized equality checked offline",
              "scope": "Recorded evidence only; no force recomputation, simulation, state adoption or checkpoint loading"}

    def check(condition, message, errors=report["errors"]):
        if not condition:
            errors.append(message)

    def near(a, b):
        return type(a) in (int, float) and math.isfinite(a) and math.isclose(a, b, rel_tol=0., abs_tol=1e-9)

    try:
        manifest = read_json(directory / "manifest.json")
        manifest_sha = file_sha(directory / "manifest.json")
        config, root = manifest["config"], Path(manifest["active_root"])
        ledger, results = read_json(directory / "execution.json"), read_json(directory / "results.json")
        jobs, files = config["jobs"], manifest["files_sha256"]
        ids = [j["id"] for j in jobs]
        allowed = {"six-foot-first", "unreachable-negative"} | {f"cap-{p}-{o}" for p in ("strong", "weak", "low") for o in "BD"}
        check(len(ids) == len(set(ids)) and set(ids) <= allowed and 0 < len(ids) <= 8, "new jobs must be recovery-only, no C1/C2 reruns")
        check(config.get("max_episodes", 8) <= 8 and 10 + len(ids) <= 19, "episode budget exceeds 8 new plus 10 spent")
        check(config.get("max_wall_s", 3600) <= 3600, "recovery wall budget exceeds 3600s")
        check(manifest.get("training_authorized") is False and manifest.get("physics_resume") is False, "training/resume not forbidden")
        check(Path(manifest["output_root"]).resolve() == directory, "manifest output identity")
        check(json.loads(Path(manifest["config_path"]).read_text()) == config, "current config differs from freeze")
        check(sum(p.startswith("src/") for p in files) == 37, "freeze must include all 37 source files")
        current_sources = {str(p.relative_to(root)) for p in (root / "src").rglob("*")
                           if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")}
        check(current_sources == {p for p in files if p.startswith("src/")}, "source inventory differs from freeze")
        for name, sha in files.items():
            path = root / name
            check(not Path(name).is_absolute() and ".." not in Path(name).parts and path.is_file()
                  and file_sha(path) == sha, f"frozen input changed/missing: {name}")
        preserved = config.get("preserved_inputs_sha256", {})
        expanded = dict(preserved)
        for name, sha in preserved.items():
            path = Path(name)
            if path.is_file() and file_sha(path) == sha and path.suffix == ".json":
                old = json.loads(path.read_text())
                snapshot = old.get("files_sha256", old) if isinstance(old, dict) else {}
                if snapshot and all(Path(k).is_absolute() and isinstance(v, str) for k, v in snapshot.items()):
                    expanded.update(snapshot)
                if path.name in ("manifest.json", "execution.json", "results.json"):
                    read_json(path)
                if path.name == "execution.json":
                    check(old["manifest_sha256"] == file_sha(path.parent / "manifest.json"), f"old ledger binding: {name}")
        unchanged = [name for name, sha in expanded.items() if Path(name).is_absolute()
                     and Path(name).is_file() and file_sha(name) == sha]
        check(len(unchanged) == len(expanded), "preserved old data changed/missing")
        report["preserved_inputs"] = {"provided": bool(preserved), "expected_paths": len(expanded),
                                      "unchanged_paths": unchanged, "snapshot_unchanged": bool(preserved) and len(unchanged) == len(expanded)}
        check(ledger["manifest_sha256"] == results["manifest_sha256"] == manifest_sha, "ledger/results manifest SHA")
        check(results["ledger"] == ledger, "results ledger differs from execution receipt")
        check(set(ledger["dispatched"]) <= set(ids), "foreign/old job dispatched")
        check({p.name for p in (directory / "jobs").iterdir()} <= set(ids), "foreign/old job directory")
        check([r["job"] for r in results["records"]] == jobs, "results frozen job identity/order")
        check(near(ledger["wall_reserved_s"], 0.) and 0 <= ledger["wall_spent_s"] <= config.get("max_wall_s", 3600), "execution wall accounting")
        for job, row in zip(jobs, results["records"]):
            item = {"id": job["id"], "state": "missing_incomplete", "physical_success": False, "errors": [], "failure_evidence": []}
            report["jobs"].append(item)
            errors, folder = item["errors"], directory / "jobs" / job["id"]
            try:
                entry = ledger["dispatched"][job["id"]]
                dispatch, attempt, result = [read_json(folder / f"{name}.json") for name in ("dispatch", "attempt", "result")]
                check(entry["state"] == row["state"] == "complete" and result["complete"] is True and result["error"] is None, "completion receipts", errors)
                check(dispatch["job"] == result["job"] == job and dispatch["manifest_sha256"] == result["manifest_sha256"] == manifest_sha, "job/manifest identity", errors)
                check(entry["job_sha256"] == attempt["job_sha256"] == value_sha(job), "dispatch/attempt job SHA", errors)
                check(entry["sha256"] == file_sha(folder / "result.json") and row["result"] == result, "result file SHA/results copy", errors)
                expected = {"model.xml", "trajectory.npz", "record.json"} if job["record"] else set()
                check(set(result["artifacts_sha256"]) == expected, "artifact inventory", errors)
                for name in expected:
                    check(file_sha(folder / name) == result["artifacts_sha256"][name], f"artifact SHA: {name}", errors)
                moves, initial, final = result["moves"], result["initial_measurement"], result["final_measurement"]
                dt, source = job["timestep"], result["initial_static"]
                counts = [source["steps"], *[m["steps"] for m in moves]]
                check(all(type(n) is int and n >= 0 for n in counts), "noninteger/negative native counts", errors)
                total, actions = sum(counts), sum(counts[1:])
                for key, count in (("source_steps", counts[0]), ("action_steps", actions), ("steps", actions), ("native_steps", total), ("fatigue_updates", total)):
                    check(type(result[key]) is int and result[key] == count, f"count mismatch: {key}", errors)
                for key, count in (("duration_s", actions), ("source_duration_s", counts[0]), ("total_native_duration_s", total)):
                    check(near(result[key], count * dt), f"duration mismatch: {key}", errors)
                check(near(initial["time_s"], counts[0] * dt) and near(final["time_s"], total * dt), "measurement clocks", errors)
                check(near(source["duration_s"], counts[0] * dt), "source duration", errors)
                if source["success"] is True:
                    check(source["status"] == "SUCCESS" and counts[0] == round(2 / dt), "source admission/duration", errors)
                check(result["quality"]["available"] is True, "quality unavailable", errors)
                for phase, count in (("source", counts[0]), ("actions", actions)):
                    q = result["quality"][phase]
                    check(q["native_intervals"] == q["fatigue_updates"] == count and near(q["duration_s"], count * dt)
                          and near(q["fatigue_duration_s"], count * dt), f"quality intervals: {phase}", errors)
                    if "counts" in q:
                        check(q["counts"]["native_intervals"] == q["counts"]["fatigue_updates"] == count, f"quality nested counts: {phase}", errors)
                check(len(moves) == len(result["sequence_boundaries"]) == len(result["macro_rows"]) <= len(job["moves"]), "move evidence lengths", errors)
                previous_state, previous_integration, previous_reference = initial["state"], initial["integration_state"], None
                successes = []
                for index, move in enumerate(moves):
                    state, end = move["initial_state"], move["final_state"]
                    limb, target = job["moves"][index]
                    check(move["request"]["limb"] == limb and move["request"]["target"] == target, f"move {index} request", errors)
                    check(value_sha(previous_state) == value_sha(state) and value_sha(previous_integration) == value_sha(move["initial_integration_state"]), f"move {index} continuity", errors)
                    check(move["incoming_reference"]["contact_intent"] == state["contact_configuration"] and bool(move["incoming_reference"]["qpos"]), f"move {index} incoming reference", errors)
                    if previous_reference is not None:
                        check(value_sha(previous_reference) == value_sha(move["incoming_reference"]), f"move {index} serialized reference", errors)
                    boundary = result["sequence_boundaries"][index]
                    flags = {"full_state_equal", "integration_state_equal", "reference_identity_equal", "terminal_integration_equal", "terminal_state_equal", "owner_identity_equal", "reference_query_unchanged"}
                    check(set(boundary) == flags | {"move_index", "time_s"} and all(boundary[k] is True for k in flags)
                          and boundary["move_index"] == index and boundary["time_s"] == state["time"], f"move {index} exact boundary", errors)
                    query = move["reference_query_audit"]
                    check(query["unchanged"] is True and query["model_sha256_before"] == query["model_sha256_after"], f"move {index} query mutation", errors)
                    check(near(move["duration_s"], move["steps"] * dt) and near(end["time"] - state["time"], move["duration_s"]), f"move {index} clock/count", errors)
                    measurement = result["macro_rows"][index]["measurement"]
                    check(measurement["state"] == end and measurement["integration_state"] == move["final_integration_state"] and measurement["time_s"] == end["time"], f"move {index} terminal state", errors)
                    ready = move["readiness"]
                    success = move["success"] is True and move["status"] == "SUCCESS"
                    if success:
                        check(ready["ready"] is True and ready["duration"] >= .5 - 1e-12 and ready["time"] == end["time"]
                              and measurement["contacts_valid"] is True and move["final_contacts"] == measurement["contacts"]
                              and measurement["contacts"] == end["contact_configuration"] and bool(move["final_reference"]["qpos"])
                              and move["final_contacts"].get(limb) == target and move["final_reference"]["contact_intent"] == move["final_contacts"], f"move {index} physical readiness/contact", errors)
                    native = move.get("underlying_result") or move
                    evidence = {"move_index": index, "limb": limb, "source": move["request"].get("source"), "target": target, "status": move["status"], "steps": move["steps"],
                                "foot_request": move["request"].get("foot_request"),
                                "classification": "success" if success else "atomic_controller_limitation" if move["steps"] == 0 else "native_physical_failure",
                                **{k: native.get(k) for k in ("reason", "released", "release", "release_time_s", "touchdown", "first_support", "acquisition", "acquisition_time_s", "load_start_time_s", "load_complete_time_s", "load_duration_s", "guard_failure", "source_contact_changes", "readiness")}}
                    item["failure_evidence"].append(evidence)
                    if limb.endswith("FOOT"):
                        request = move["request"]["foot_request"]
                        check(all(near(request[k], v) for k, v in (("lift_s", 3.), ("separation_s", .3),
                              ("separation_m", .01), ("airborne_pitch_rad", -.25))), f"move {index} staged request", errors)
                    if limb.endswith("FOOT") and success:
                        release, touch, acquired = native["release"], native["touchdown"], native["acquisition"]
                        check(release["contact_count"] == 0 and release["normal_force_N"] == 0 and release["signed_source_geom_distance_m"] > 0
                              and state["time"] <= release["time_s"] <= touch["time_s"] <= acquired["time_s"] <= end["time"]
                              and touch["normal_force_N"] > 0 and acquired["sustained_s"] >= .1 - 1e-12
                              and touch["time_s"] <= native["load_start_time_s"] <= acquired["time_s"] <= native["load_complete_time_s"] <= end["time"]
                              and release["source"] == move["request"]["source"] and acquired["foot"]["supporting"] is True
                              and target in acquired["foot"]["support_regions"] and acquired["foot"]["slipping"] is False
                              and any(c["region_id"] == target and c["admissible"] is True and c["normal_force"] > 0 for c in touch["foot"]["contacts"])
                              and near(native["load_duration_s"], move["request"]["foot_request"]["load_s"])
                              and near(native["load_complete_time_s"] - native["load_start_time_s"], native["load_duration_s"]), f"move {index} staged foot evidence", errors)
                    successes.append(success)
                    check(success or index == len(moves) - 1, "continued after failed move", errors)
                    previous_state, previous_integration, previous_reference = end, move["final_integration_state"], move["final_reference"]
                check(final["state"] == previous_state and final["integration_state"] == previous_integration, "final continuity", errors)
                rise = final["pelvis_world_m"][2] - initial["pelvis_world_m"][2] if final["pelvis_world_m"] and initial["pelvis_world_m"] else None
                goals = all(final["contacts"].get(l) == h for l, h in job["goal_contacts"].items())
                ready = moves[-1]["readiness"] if moves else {}
                physical = bool(source["success"] is True and len(moves) == len(job["moves"]) and all(successes)
                                and final["contacts_valid"] is True and goals and rise is not None and rise >= job["min_pelvis_rise_m"]
                                and ready.get("ready") is True and ready.get("duration", 0) >= .5 - 1e-12 and ready.get("time") == final["time_s"])
                check(result["success"] is physical and result["goal_contacts_match"] is goals
                      and (result["pelvis_rise_m"] is None if rise is None else near(result["pelvis_rise_m"], rise)), "illegal goal/success promotion", errors)
                check(result["completed_moves"] == sum(successes), "completed move count", errors)
                if job["record"]:
                    import numpy as np
                    record = read_json(folder / "record.json")
                    check(record["format_version"] == "native_sparse_skill_v1" and record["interpolation"] is False
                          and record["full_dynamics_checkpoint"] is False and record["dt_s"] == dt, "literal recording contract", errors)
                    check(record["model_xml_sha256"] == file_sha(folder / "model.xml") == result["fixture_inputs"]["model_xml_sha256"]
                          and record["trajectory_sha256"] == file_sha(folder / "trajectory.npz"), "record XML/NPZ hashes", errors)
                    check(hashlib.sha256(result["fixture_inputs"]["mjcf_xml"].encode()).hexdigest() == record["model_xml_sha256"], "fixture XML hash", errors)
                    with np.load(folder / "trajectory.npz", allow_pickle=False) as arrays:
                        times = arrays["time_s"]
                        check(np.isfinite(times).all() and len(times) > 0 and np.all(np.diff(times) > 0)
                              and np.allclose(times / dt, np.rint(times / dt), rtol=0, atol=1e-6), "trajectory native grid", errors)
                        for n, measurement in ((0, initial), (-1, final)):
                            check(times[n] == measurement["time_s"], "trajectory endpoint clock", errors)
                            qpos = measurement["state"]["qpos"]
                            check(measurement["integration_state"][1:1 + len(qpos)] == qpos, "full-state qpos prefix", errors)
                            for field in ("qpos", "qvel", "ctrl", "eq_active"):
                                check(np.array_equal(arrays[field][n], measurement["state"][field]), f"literal endpoint: {field}", errors)
                    check(record["wrapper_stats"]["step_calls"] == total, "record native count", errors)
                item.update(state="complete" if not errors else "invalid_evidence", physical_success=physical and not errors,
                            outcome="physical_success" if physical else "atomic_controller_limitation" if moves and moves[-1]["steps"] == 0 else "native_physical_failure",
                            pelvis_rise_m=rise, goal_contacts_match=goals, native_steps=total)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as failure:
                errors.append(f"missing/invalid evidence: {failure}")
        report["manifest_sha256"] = manifest_sha
    except (OSError, ValueError, KeyError, TypeError, IndexError) as failure:
        report["errors"].append(f"missing/invalid study: {failure}")
    report["complete"] = bool(report["jobs"]) and all(j["state"] == "complete" for j in report["jobs"])
    report["ok"] = report["complete"] and not report["errors"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "outputs/climbing-skills-recovery-v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = audit(args.input)
    write_json(args.output, report, exclusive=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
