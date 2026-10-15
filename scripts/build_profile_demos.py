#!/usr/bin/env python3
"""Collect the 14 already-validated Scope A goal routes, not train a policy.

The old mask audit has no full actor observations. Freeze its successful route
plan before spawning four workers, then reexecute each route once with PilotEnv.
Failure invalidates the dataset; it never selects a different teacher or filters
rows after rollout. Only original schema-2 fields are actor inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from numbers import Integral
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = "scripts/ppo_pilot_support.py"
PRODUCER = "scripts/build_profile_demos.py"
TESTS = "tests/test_profile_demos.py"
AUDITOR = "scripts/audit_pilot_masks.py"
PILOT_MANIFEST = "outputs/stage6b-ppo-pilot/manifest.json"
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
ROUTES = {
    "A": (("RIGHT_HAND", "reach_target"), ("LEFT_FOOT", "foot_target"),
          ("LEFT_HAND", "left_reach_target")),
    "B": (("LEFT_HAND", "left_reach_target"), ("RIGHT_FOOT", "right_foot_target"),
          ("RIGHT_HAND", "reach_target")),
}
ACTOR_DTYPES = {key: "int8" if key in ("contacts", "action_mask", "observation_valid") else "float32"
                for key in ("profile", "qpos", "qvel", "control_reference", "warmstart", "motor_limits",
                            "control", "contacts", "hands", "feet", "holds", "progress", "action_mask",
                            "observation_valid")}
LIMITATIONS = {
    "distribution": "train_distribution_already_validated_not_generalization",
    "mask_semantics": "Structural choices, not distance/ROM/capacity feasibility or future success; no broken states.",
    "teacher_semantics": "Preserve all 42 choices and both known routes where successful; not unique optimal actions.",
    "actor_inputs": "Only obs__<original schema-2 key>; metadata, labels, outcomes and telemetry are excluded.",
    "transformations": "None: no normalization, flattening, relabeling, state adoption or extra native advancement.",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_hashes():
    paths = [p for p in (ROOT / "src").rglob("*") if p.is_file()
             and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")]
    paths += [ROOT / PRODUCER, ROOT / SUPPORT]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)}


def freeze_matches(frozen):
    try:
        return (source_hashes() == frozen["source_hashes"]
                and file_hash(ROOT / TESTS) == frozen["test_sha256"]
                and all(file_hash(path) == digest for path, digest in frozen["evidence_hashes"].items()))
    except OSError:
        return False


def validate_provenance(report, audit_freeze, pilot_manifest, current, producer_hash, report_hash, versions):
    """Pure provenance checks, including the complete native tree, not a subset."""
    require(all(report.get(k) is True for k in (
        "complete", "audit_gate_passed", "mask_nontriviality_passed", "source_hashes_stable",
        "independent_spawned_workers", "reference_14_goals_4_weak_asymmetric_aborts_preserved"))
        and not report.get("errors"), "Validated audit gates are required")
    audited = report["source_hashes"]
    require(audited == report["source_hashes_end"] == audit_freeze["source_hashes"],
            "Old audit source freeze differs")
    core = {p: h for p, h in current.items() if p.startswith("src/")}
    require(len(core) == 35 and core == {p: h for p, h in audited.items() if p.startswith("src/")},
            "All 35 current src files must match the validated audit")
    require(producer_hash == audited[AUDITOR] == audit_freeze["owned_file_hashes"][AUDITOR],
            "Old audit producer differs")
    old_pilot = pilot_manifest["frozen"]
    require(old_pilot["audit_report_sha256"] == report_hash, "Old pilot references different audit evidence")
    require(core == {p: h for p, h in old_pilot["source_hashes"].items() if p.startswith("src/")}
            and current[SUPPORT] == old_pilot["source_hashes"][SUPPORT],
            "Pilot support/core do not match the old frozen pilot")
    require(all(versions[k] == audit_freeze["native_versions"][k] == old_pilot["dependencies"][k]
                for k in ("numpy", "mujoco", "gymnasium")), "Native dependency versions differ")
    require(audit_freeze["routes"] == {k: [list(a) for a in v] for k, v in ROUTES.items()},
            "Validated route declarations differ")


def route_plan(report, cases):
    """Declare all and only old goal witnesses before any new native rollout."""
    require(len(cases) == 9 and len({c["name"] for c in cases}) == 9, "Exactly nine named cells required")
    records = report["records"]
    indexed = {(r["scope_case"], r["route"]): r for r in records}
    require(len(records) == len(indexed) == 18
            and set(indexed) == {(c["name"], route) for c in cases for route in ROUTES},
            "Exactly 18 distinct old A/B witnesses required")
    plan = []
    for index, case in enumerate(cases):
        for route in ROUTES:
            record = indexed[case["name"], route]
            require(all(record.get(k) is True for k in ("source_valid", "evidence_valid", "source_hashes_stable"))
                    and record.get("error") is None, "Invalid old native witness")
            require(record["profile_key"] == case["profile_key"] and record["task_key"] == case["task_key"]
                    and record["profile"] == case["profile"] and record["task"] == case["task"],
                    "Old witness cell metadata differs")
            weak_wrong = case["profile"]["grip_capacity"] == 425. and (case["task_key"], route) in (
                ("left_grip_easy", "A"), ("right_grip_easy", "B"))
            require(record["goal_reached"] is (not weak_wrong)
                    and record["outcome"] == ("SUPPORT_ADMISSION_ABORT_NOT_FALL" if weak_wrong else "GOAL"),
                    "Old 14-goal/four-abort coverage changed")
            if weak_wrong:
                continue
            decisions = record["decisions"]
            require(len(decisions) == 3, "Old goal route must have three actions")
            actions, labels = [], []
            for step, (decision, (limb, target)) in enumerate(zip(decisions, ROUTES[route])):
                action = decision["requested_action"]
                require(action["limb"] == limb and action["target"] == target
                        and type(action["index"]) is int and 0 <= action["index"] < 37
                        and decision["requested_reference_admissible"] is True
                        and decision["structural_mask_count"] == 11
                        and decision["checks"] and all(decision["checks"].values())
                        and decision["info"]["goal_reached"] is (step == 2)
                        and decision["terminated"] is (step == 2) and decision["truncated"] is False,
                        "Old goal action/chronology/checks differ")
                actions.append(action["index"])
                labels.append(f"{limb}:{target}")
            plan.append({"trajectory_index": len(plan), "case_index": index, "scope_case": case["name"],
                         "profile_key": case["profile_key"], "task_key": case["task_key"],
                         "route": route, "actions": actions, "action_labels": labels,
                         "old_evidence_json": record["evidence_json"],
                         "old_evidence_sha256": record["evidence_sha256"]})
    require(len(plan) == report["native_goal_count"] == 14, "Exactly 14 old goal routes required")
    return plan


def capture_actor(observation, action, mask):
    """Copy the actual returned before-action arrays without dtype conversion."""
    require(set(observation) == set(ACTOR_DTYPES), "Actor fields differ from original schema 2")
    for key, dtype in ACTOR_DTYPES.items():
        value = observation[key]
        require(isinstance(value, np.ndarray) and value.dtype == np.dtype(dtype)
                and np.isfinite(value).all(), f"Invalid original actor dtype/finite values: {key}")
        if dtype == "int8":
            require(np.isin(value, (0, 1)).all(), f"Invalid binary actor field: {key}")
    require(observation["observation_valid"].shape == (1,) and observation["observation_valid"][0] == 1,
            "Broken native observation")
    mask = np.asarray(mask)
    require(mask.shape == (37,) and np.isin(mask, (0, 1)).all()
            and np.count_nonzero(mask) == 11 and np.array_equal(mask, observation["action_mask"]),
            "Before-action structural mask must have 11 of 37 choices")
    require(isinstance(action, Integral) and not isinstance(action, (bool, np.bool_))
            and 0 <= action < 37 and mask[int(action)], "Teacher integer action is not structurally valid")
    return {"obs": {k: v.copy() for k, v in observation.items()},
            "mask": mask.astype(np.bool_, copy=True), "action": int(action)}


def validate_episode(episode, job):
    require(episode.get("error") is None and episode.get("no_samples") is True,
            "Episode error or diagnostic samples")
    rows = episode["rows"]
    require(len(rows) == 3 and episode["goal_reached"] is True, "Goal required after exactly three actions")
    initial = episode["reset_info"]["pilot"]
    require(initial["seed"] == 101 and initial["source_native_steps"] == 1000, "Fresh seeded source required")
    count = 1000
    for step, row in enumerate(rows):
        capture_actor(row["obs"], row["action"], row["mask"])
        require(row["mask"].dtype == np.bool_ and row["action"] == job["actions"][step]
                and row["action_label"] == job["action_labels"][step]
                and row["metadata"] == {k: job[k] for k in (
                    "case_index", "trajectory_index", "scope_case", "profile_key", "task_key", "route")} | {"step_index": step},
                "Row labels or separate metadata differ from frozen plan")
        outcome, pilot = row["native_outcome"], row["pilot"]
        info = outcome["info"]
        require(info["observation_schema_version"] == 2 and info["observation_valid"] is True
                and info["status"] == "SUCCESS" and info["transfer_success"] is True
                and info["physical_failure"] is False and info["goal_reached"] is (step == 2)
                and outcome["terminated"] is (step == 2) and outcome["truncated"] is False
                and not info.get("scope_budget_terminal")
                and np.isfinite(outcome["reward"]) and outcome["reward"] == sum(info["reward_terms"].values()),
                "Goal/termination/transfer/reward chronology differs; no early abort is valid data")
        require(pilot["state_fatigue_reference_checks_passed"] is True
                and pilot["action_structurally_admitted"] is True and pilot["mask_count"] == 11
                and pilot["action_index"] == row["action"] and pilot["action_label"] == row["action_label"]
                and pilot["actor_steps"] == pilot["native_intervals"] > 0
                and not any(pilot[k] for k in ("physical_failure", "preexecution_rejection", "invalid_action",
                                              "contact_invalid", "large_fall")), "Native pilot checks failed")
        steps = pilot["native_intervals"]
        require(abs(info["action_duration_s"] - steps * .002) < 1e-8
                and all(s["step_count"] == count for s in pilot["before"]["fatigue"].values())
                and all(s["step_count"] == count + steps for s in pilot["after"]["fatigue"].values()),
                "Native fatigue interval counts differ")
        count += steps
    summary = episode["pilot_episode"]
    require(summary["evidence_valid"] is True and summary["goal_reached"] is True
            and summary["action_count"] == 3 and summary["source_native_intervals"] == 1000
            and summary["native_intervals"] + 1000 == summary["fatigue_updates"] == count,
            "Native episode summary/counts differ")


def dataset_arrays(episodes, plan):
    """No filtering or deduplication: deterministic case/route/step order."""
    ordered = sorted(episodes, key=lambda e: (e["metadata"]["case_index"], e["metadata"]["route"]))
    require(len(ordered) == len(plan) == 14, "All 14 planned episodes required")
    for episode, job in zip(ordered, plan):
        require(episode["metadata"] == job and episode.get("data_valid") is True, "Missing/duplicate/invalid trajectory")
        validate_episode(episode, job)
    rows = [row for episode in ordered for row in episode["rows"]]
    require(len(rows) == 42, "All 42 teacher choices required")
    arrays = {}
    for key, dtype in ACTOR_DTYPES.items():
        values = [row["obs"][key] for row in rows]
        require(all(v.shape == values[0].shape and v.dtype == np.dtype(dtype) for v in values),
                f"Original actor shape/dtype drift: {key}")
        arrays["obs__" + key] = np.stack(values)
    arrays["actions"] = np.array([r["action"] for r in rows], dtype=np.int64)
    arrays["masks"] = np.stack([r["mask"] for r in rows])
    for key in ("case_index", "trajectory_index", "step_index"):
        arrays[key] = np.array([r["metadata"][key] for r in rows], dtype=np.int64)
    return arrays


def save_dataset(path, arrays):
    with Path(path).open("xb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())


def check_freeze(frozen):
    if STOP.is_set() or not freeze_matches(frozen):
        STOP.set()
        raise RuntimeError("Frozen core/producer/support/tests/evidence changed; collection stopped")


def collect_episode(job, frozen):
    from scripts.ppo_pilot_support import PilotEnv, action_label
    from boulder_v1.schema import Limb

    episode = {"metadata": job, "observation_schema_version": 2, "rows": [], "goal_reached": False,
               "data_valid": False, "no_samples": True, "error": None, "pid": os.getpid()}
    env = None
    try:
        check_freeze(frozen)
        env = PilotEnv(training=False, case_index=job["case_index"], seed=101)
        observation, episode["reset_info"] = env.reset()
        base = env.env.unwrapped
        require(base.timestep == float(base.model.opt.timestep) == .002 and base.fatigue_enabled is True
                and base.record_samples is False and base.max_actions == 12 and base.max_time_s == 120.
                and base.execution_mode == "training" and env.case.name == job["scope_case"],
                "Native environment configuration differs")
        for step, ((limb, target), action) in enumerate(zip(ROUTES[job["route"]], job["actions"])):
            check_freeze(frozen)
            require(env.action_index(Limb(limb), target) == action
                    and action_label(env, action) == job["action_labels"][step], "Stock action encoding differs")
            row = capture_actor(observation, action, env.action_masks())
            row.update(action_label=job["action_labels"][step], metadata={k: job[k] for k in (
                "case_index", "trajectory_index", "scope_case", "profile_key", "task_key", "route")} | {"step_index": step})
            episode["rows"].append(row)
            observation, reward, terminated, truncated, info = env.step(action)
            row["pilot"] = info["pilot"]
            row["native_outcome"] = {"reward": reward, "terminated": bool(terminated), "truncated": bool(truncated),
                                     "info": {k: v for k, v in info.items() if k not in ("pilot", "pilot_episode", "episode")}}
            move = base.last_transfer
            episode["no_samples"] &= bool(move is not None and "samples" not in move
                                            and not move["diagnostics"].get("per_tick_rows"))
            episode["goal_reached"] = bool(info.get("goal_reached"))
            if "pilot_episode" in info:
                episode["pilot_episode"] = info["pilot_episode"]
            check_freeze(frozen)
            if terminated or truncated or not info.get("transfer_success"):
                break
        validate_episode(episode, job)
        episode["data_valid"] = True
    except Exception as failure:
        episode["error"] = f"{type(failure).__name__}: {failure}"
    finally:
        if env is not None:
            env.close()
    return episode


def initialize_worker(stop, barrier):
    global STOP, BARRIER
    STOP, BARRIER = stop, barrier


def worker(rank, output, frozen):
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    check_freeze(frozen)
    from scripts.ppo_pilot_support import write_json

    destination = Path(output) / f"worker-{rank}"
    destination.mkdir()
    os.chdir(destination)  # Isolate any native diagnostic log, never share a session.
    write_json(destination / "started.json", {"pid": os.getpid(), "rank": rank,
        "start_method": mp.get_start_method(), "thread_limits": {k: os.environ[k] for k in THREAD_LIMITS}}, exclusive=True)
    BARRIER.wait(timeout=120)
    episodes = []
    for job in frozen["route_plan"][rank::4]:
        check_freeze(frozen)
        episode = collect_episode(job, frozen)
        path = Path(output) / "episodes" / f"episode-{job['trajectory_index']:02d}-case{job['case_index']:02d}-{job['route']}.json"
        write_json(path, episode, exclusive=True)
        episodes.append(episode)
        print(f"[DEMOS {rank}] case={job['case_index']} route={job['route']} "
              f"rows={len(episode['rows'])} goal={episode['goal_reached']} valid={episode['data_valid']} "
              f"error={episode['error']}", flush=True)
        if not episode["data_valid"]:
            STOP.set()
            break
    return {"rank": rank, "pid": os.getpid(), "episodes": episodes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/profile-learning-demos"))
    parser.add_argument("--workers", type=int, choices=(4,), default=4)
    parser.add_argument("--validated-report", type=Path, default=Path("outputs/stage6b-ppo-mask-audit/report.json"))
    args = parser.parse_args(argv)
    output = args.output.absolute()
    require(output.parent.is_dir() and not output.is_symlink() and not output.exists(),
            "New exclusive output directory required; never overwrite evidence")
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    require(branch == "feat/rl-profile-learning", "Collection requires feat/rl-profile-learning")
    for name in THREAD_LIMITS:
        os.environ[name] = "1"
    hashes = source_hashes()
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    from scripts.ppo_pilot_support import CASES, evidence_value, write_json
    import gymnasium
    import mujoco

    versions = {"numpy": np.__version__, "gymnasium": gymnasium.__version__, "mujoco": mujoco.__version__}
    report_path = args.validated_report.absolute()
    audit_path, pilot_path = report_path.parent / "freeze.json", ROOT / PILOT_MANIFEST
    evidence_paths = [report_path, audit_path, pilot_path, ROOT / AUDITOR]
    evidence_hashes = {str(p): file_hash(p) for p in evidence_paths}
    report, audit_freeze, pilot_manifest = (read_json(p) for p in evidence_paths[:3])
    validate_provenance(report, audit_freeze, pilot_manifest, hashes, evidence_hashes[str(ROOT / AUDITOR)],
                        evidence_hashes[str(report_path)], versions)
    cases = [{"name": c.name, "profile_key": c.profile.name, "task_key": c.task_name,
              "profile": c.profile.to_dict(), "task": evidence_value(c.task)} for c in CASES]
    require(cases == audit_freeze["cases"], "Current named cases differ from validated audit")
    plan = route_plan(report, cases)
    for record in report["records"]:
        path = ROOT / record["evidence_json"]
        require(file_hash(path) == record["evidence_sha256"], "Old per-trajectory native evidence hash differs")
        evidence_hashes[str(path)] = record["evidence_sha256"]
    frozen = {"source_hashes": hashes, "test_sha256": file_hash(ROOT / TESTS),
        "evidence_hashes": evidence_hashes, "validated_report_sha256": evidence_hashes[str(report_path)],
        "hash_scope": "All 35 src files plus this producer and old-frozen support; this test and old evidence separately. No unrelated scripts.",
        "native_versions": versions, "python": sys.version, "executable": sys.executable, "branch": branch,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "route_plan": plan, "route_plan_basis": "All old validated GOAL records, declared before collection; never rollout hindsight",
        "cases": cases, "routes": ROUTES, "workers": 4, "start_method": "spawn", "seed": 101,
        "observation_schema_version": 2, "actor_dtypes": ACTOR_DTYPES, "requested_episodes": 14, "requested_rows": 42,
        "timestep_s": .002, "fatigue_enabled": True, "record_samples": False, "max_actions": 12, "max_time_s": 120.,
        "pilot_training": False, "native_execution_mode": "training", "thread_limits": {k: "1" for k in THREAD_LIMITS}}
    require(freeze_matches(frozen), "Sources/evidence changed during freeze")
    output.mkdir()
    write_json(output / "manifest.json", {"kind": "SCHEMA2_VALIDATED_PROFILE_DEMONSTRATIONS", "frozen": frozen,
        "limitations": LIMITATIONS, "training_started": False, "training_authorized": False}, exclusive=True)
    (output / "episodes").mkdir()
    started = time.perf_counter()
    context = mp.get_context("spawn")
    stop, barrier = context.Event(), context.Barrier(4)
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=4, mp_context=context, initializer=initialize_worker,
                             initargs=(stop, barrier)) as pool:
        futures = [pool.submit(worker, rank, str(output), frozen) for rank in range(4)]
        while not all(f.done() for f in futures):
            if not freeze_matches(frozen):
                stop.set()
            time.sleep(1.)
        for future in futures:
            try:
                results.append(future.result())
            except Exception as failure:
                errors.append(f"{type(failure).__name__}: {failure}")
    episodes = sorted([e for result in results for e in result["episodes"]],
                      key=lambda e: (e["metadata"]["case_index"], e["metadata"]["route"]))
    errors += [e["error"] for e in episodes if e["error"]]
    stable = freeze_matches(frozen) and not stop.is_set()
    independent = len(results) == 4 and len({w["pid"] for w in results}) == 4
    arrays = None
    try:
        require(stable and independent and not errors, "Collection/freeze/worker checks failed")
        arrays = dataset_arrays(episodes, plan)
        require(freeze_matches(frozen), "Frozen inputs changed before dataset publication")
        save_dataset(output / "dataset.npz", arrays)
    except (ValueError, OSError) as failure:
        errors.append(str(failure))
    files = sorted((output / "episodes").glob("*.json"))
    native = sum(e.get("pilot_episode", {}).get("native_intervals", 0) for e in episodes)
    source = sum(e.get("reset_info", {}).get("pilot", {}).get("source_native_steps", 0) for e in episodes)
    stable = stable and freeze_matches(frozen)
    if not stable:
        errors.append("Frozen inputs changed; collected data are invalid")
    result = {"complete": arrays is not None and not errors, "data_valid": arrays is not None and not errors,
        "rows": sum(len(e["rows"]) for e in episodes), "episodes": len(episodes),
        "native_goal_count": sum(e["goal_reached"] for e in episodes),
        "cell_count": len({e["metadata"]["case_index"] for e in episodes}),
        "cells": [{"case_index": i, "scope_case": case["name"],
                   "routes": [e["metadata"]["route"] for e in episodes if e["metadata"]["case_index"] == i],
                   "goals": sum(e["goal_reached"] for e in episodes if e["metadata"]["case_index"] == i)}
                  for i, case in enumerate(cases)],
        "route_goal_counts": dict(Counter(e["metadata"]["route"] for e in episodes if e["goal_reached"])),
        "mask_count_histogram": dict(Counter(int(r["mask"].sum()) for e in episodes for r in e["rows"])),
        "source_hashes_stable": stable, "source_hashes_end": source_hashes(),
        "test_sha256_end": file_hash(ROOT / TESTS), "evidence_hashes_stable": freeze_matches(frozen),
        "independent_spawned_workers": independent, "worker_pids": {w["rank"]: w["pid"] for w in results},
        "manifest_sha256": file_hash(output / "manifest.json"),
        "episode_hashes": {str(p.relative_to(output)): file_hash(p) for p in files},
        "dataset_sha256": file_hash(output / "dataset.npz") if arrays is not None and not errors else None,
        "dataset_fields": {k: {"shape": list(v.shape), "dtype": str(v.dtype),
                               "sha256": hashlib.sha256(v.tobytes()).hexdigest(), "finite": bool(np.isfinite(v).all())}
                           for k, v in arrays.items()} if arrays is not None else {},
        "native_action_intervals": native, "source_native_intervals": source,
        "native_intervals_including_source": native + source, "fatigue_updates": native + source,
        "native_simulated_time_s_including_source": (native + source) * .002,
        "aggregate_episode_wall_time_s": sum(e.get("pilot_episode", {}).get("wall_time_s", 0.) for e in episodes),
        "wall_time_s": time.perf_counter() - started, "errors": errors, "limitations": LIMITATIONS,
        "training_started": False, "training_authorized": False, "generalization_claim": False,
        "global_feasibility_claim": False, "unique_optimal_action_claim": False, "metadata_excluded_from_actor": True}
    write_json(output / "report.json", result, exclusive=True)
    print(json.dumps({k: result[k] for k in ("complete", "rows", "episodes", "native_goal_count", "cell_count",
        "route_goal_counts", "mask_count_histogram", "source_hashes_stable", "dataset_sha256",
        "native_intervals_including_source", "wall_time_s", "errors")}), flush=True)
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
