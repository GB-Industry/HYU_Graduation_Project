#!/usr/bin/env python3
"""Sustained Scope A mixed native rollouts, NOT PPO or a policy-performance study.

The six equally repeated external scripts are subjective benchmark policies, not
random exploration, learned policies or future-success oracles. All costs include
fresh construction/source preparation; fast invalid decisions are not extrapolated
from successful episodes. Only NEW stage6b1-mixed* output directories are allowed.
NumPy/native imports occur inside spawned workers, after single-thread limits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASELINE_HEAD = "a4c4a077b20fa201a7ef18eab2af39416f2503db"
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
STRONG = "typical_g850_f0.01_r0.05"
WEAK_SLOW = "typical_g425_f0.05_r0.02"
WEAK_FAST = "typical_g425_f0.05_r0.1"
INVALID = ("RIGHT_HAND", "right_hand")
WAIT = ("WAIT", None)
FAR = ("RIGHT_HAND", "unreachable_target")
ROUTE_A = (("RIGHT_HAND", "reach_target"), ("LEFT_FOOT", "foot_target"),
           ("LEFT_HAND", "left_reach_target"))
ROUTE_B = (("LEFT_HAND", "left_reach_target"), ("RIGHT_FOOT", "right_foot_target"),
           ("RIGHT_HAND", "reach_target"))
PACK = (
    {"scenario_id": "mixed_success_A", "policy": "occupied_wait_local_reject_then_external_A",
     "profile_key": STRONG, "task_key": "symmetric", "actions": (INVALID, WAIT, FAR) + ROUTE_A,
     "expected": "GOAL"},
    {"scenario_id": "mixed_success_B", "policy": "occupied_then_external_B",
     "profile_key": WEAK_FAST, "task_key": "left_grip_easy", "actions": (INVALID,) + ROUTE_B,
     "expected": "GOAL"},
    {"scenario_id": "fatigue_plan_failure", "policy": "external_A_on_weak_poor_right",
     "profile_key": WEAK_SLOW, "task_key": "left_grip_easy", "actions": ROUTE_A,
     "expected": "FATIGUE_RELATED_SUPPORT_ADMISSION_FAILURE_NOT_RUPTURE"},
    {"scenario_id": "invalid_only", "policy": "repeat_occupied_RH_integer",
     "profile_key": STRONG, "task_key": "symmetric", "actions": (INVALID,) * 12,
     "expected": "INVALID_ACTION_BUDGET"},
    {"scenario_id": "wait_only", "policy": "repeat_attached_WAIT_1s",
     "profile_key": STRONG, "task_key": "symmetric", "actions": (WAIT,) * 12,
     "expected": "WAIT_ACTION_BUDGET"},
    {"scenario_id": "failed_only", "policy": "repeat_structural_RH_far_local_candidates",
     "profile_key": STRONG, "task_key": "symmetric", "actions": (FAR,) * 12,
     "expected": "LOCAL_GEOMETRY_REJECTION_ACTION_BUDGET"},
)


def packet(rank, repeats=2):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise ValueError("At least TWO full mixed-pack repeats per worker are required")
    order = PACK[rank % len(PACK):] + PACK[:rank % len(PACK)]
    return [(repeat, case) for repeat in range(repeats) for case in order]


def source_hashes():
    # Include helper-script transitive imports as well as ALL native/pretraining code.
    paths = [*ROOT.joinpath("src").rglob("*.py"), *ROOT.joinpath("scripts").glob("*.py"),
             ROOT / "tests/test_mixed_rollouts.py", ROOT / "pyproject.toml", ROOT / "requirements.txt"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def classification(actions, support_failures, releases):
    """Classify actual diagnostics, never infer an outcome from a scenario name."""
    if not actions:
        return "NO_DECISIONS"
    last = actions[-1]
    if last["info"].get("goal_reached"):
        return "GOAL"
    if (last["info"]["status"] == "CONTROL_FAILURE"
            and "remaining-hand capacity" in last["info"]["reason"]
            and last["native_steps"] > 0 and not releases
            and any(f["estimated_demand_N"] > f["remaining_capacity_N"] for f in support_failures)):
        return "FATIGUE_RELATED_SUPPORT_ADMISSION_FAILURE_NOT_RUPTURE"
    if last["info"].get("physical_failure"):
        return "ACTUAL_GRIP_GUARD_RELEASE" if releases else "OTHER_PHYSICAL_FAILURE"
    if last["info"].get("termination_reason") == "ACTION_BUDGET":
        if all(a["info"]["status"] == "INVALID_ACTION" for a in actions):
            return "INVALID_ACTION_BUDGET"
        if all(a["action"] == "WAIT" and a["info"]["status"] == "SUCCESS" for a in actions):
            return "WAIT_ACTION_BUDGET"
        if all(a["local_geometry_rejection"] for a in actions):
            return "LOCAL_GEOMETRY_REJECTION_ACTION_BUDGET"
    return last["info"].get("termination_reason") or "POLICY_PACKET_EXHAUSTED_NONTERMINAL"


def episode(case, seed=17):
    """One fresh env; read-only instrumentation delegates every native call once."""
    from contextlib import ExitStack
    from unittest.mock import patch
    import mujoco
    import numpy as np
    from boulder_v1 import foot_transfer, rl_env
    from boulder_v1.execution import execution_scope
    from boulder_v1.grasp import GraspManager
    from boulder_v1.pretraining import discounted_return, make_scoped_env
    from boulder_v1.schema import Limb
    from boulder_v1.static_state import _integration_state
    from scripts.validate_transfers import _move_summary
    from scripts.validate_whole_body import _evidence_value, _finite_evidence, _model_hash

    started, cpu_before = time.perf_counter(), resource.getrusage(resource.RUSAGE_SELF)
    env = make_scoped_env(case["profile_key"], case["task_key"])
    base = env.unwrapped
    compiled_before = _model_hash(base.model)
    native_steps = fatigue_updates = 0
    interval_valid = True
    support_failures, actions = [], []
    peaks = {l.value: {"load_N": 0., "effective_utilization": 0.} for l in (Limb.LEFT_HAND, Limb.RIGHT_HAND)}
    native_step, complete = mujoco.mj_step, GraspManager.completed_native_step
    execute, estimate = rl_env.execute_transfer, foot_transfer.estimate_support_torques
    transfer_checked = False
    source, source_fatigue, source_valid, error = None, {}, False, None
    terminated = truncated = False

    def step(model, data, *args, **kwargs):
        nonlocal native_steps, interval_valid
        native_step(model, data, *args, **kwargs)
        interval_valid = interval_valid and model is base.model and data is base.data
        native_steps += 1

    def completed(manager, before, *, applied_data):
        nonlocal fatigue_updates, interval_valid
        complete(manager, before, applied_data=applied_data)
        fatigue_updates += 1
        interval_valid = interval_valid and (manager is base.manager and applied_data is base.data
            and manager.model is base.model and manager.profile is base.profile
            and native_steps == fatigue_updates and not applied_data.qfrc_applied.any()
            and not applied_data.xfrc_applied.any() and not applied_data.qfrc_actuator[:6].any())
        for limb, state in manager.fatigue_snapshot().items():
            interval_valid = interval_valid and (state.step_count == fatigue_updates
                and state.interval_start_time == before and state.time == float(applied_data.time)
                and state.dt == .002 and abs(state.time - before - .002) < 1e-12
                and state.force_epoch == ("applied_preintegration_solve" if state.attached else "detached_recovery"))
            if state.attached:
                peak = peaks[limb.value]
                peak["load_N"] = max(peak["load_N"], state.load)
                if state.effective_capacity and peak["effective_utilization"] is not None:
                    peak["effective_utilization"] = max(peak["effective_utilization"], state.load / state.effective_capacity)
                else:
                    peak["effective_utilization"] = None

    def transfer(model, data, scene, profile, reference, manager, request, **kwargs):
        nonlocal transfer_checked
        if (model is not base.model or data is not base.data or manager is not base.manager
                or reference is not base.reference or profile is not base.profile
                or dict(request.source_contacts) != manager.contact_configuration()):
            raise AssertionError("Executor did not receive the exact current owned source/reference")
        transfer_checked = True
        return execute(model, data, scene, profile, reference, manager, request, **kwargs)

    def support(*args, **kwargs):
        try:
            return estimate(*args, **kwargs)
        except ValueError as failure:
            # Read the ORIGINAL failing solve's locals. Never rerun an estimator
            # with enlarged capacity, or turn estimated support into native load.
            tb = failure.__traceback__
            while tb is not None:
                values = tb.tb_frame.f_locals
                if tb.tb_frame.f_code is estimate.__code__ and "remaining-hand capacity" in str(failure):
                    limb = values["limb"]
                    capacity = kwargs["grip_capacities"][limb]
                    support_failures.append({"reason": str(failure), "limb": limb.value,
                        "native_time_s": float(base.data.time), "estimated_demand_N": float(np.linalg.norm(values["vector"])),
                        "remaining_capacity_N": float(capacity), "contacts": _evidence_value(values["contacts"]),
                        "live_fatigue": _evidence_value(base.manager.fatigue_snapshot()),
                        "demand_source": "original_failed_motion_support.estimate_support_torques locals; NOT measured reaction"})
                tb = tb.tb_next
            raise

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(mujoco, "mj_step", step))
            stack.enter_context(patch.object(GraspManager, "completed_native_step", completed))
            stack.enter_context(patch.object(rl_env, "execute_transfer", transfer))
            stack.enter_context(patch.object(foot_transfer, "estimate_support_torques", support))
            observation, source = env.reset(seed=seed)
            reset_wall = time.perf_counter() - started
            session = (base.model, base.data, base.manager)
            source_fatigue = dict(base.manager.fatigue_snapshot())
            source_valid = bool(base.initial_static["success"] and source["readiness"]["ready"]
                and native_steps == fatigue_updates == 1000
                and all(s.step_count == 1000 and s.stamina < 1 for s in source_fatigue.values())
                and (base.model.nq, base.model.nv, base.model.nu) == (32, 31, 25)
                and source["observation_schema_version"] == 2 and source["observation_valid"]
                and env.observation_space.contains(observation) and observation["observation_valid"][0] == 1)
            previous_state = _integration_state(base.model, base.data).copy()
            previous_fatigue = source_fatigue
            for decision, (limb_name, target) in enumerate(case["actions"], 1):
                action = env.wait_action if limb_name == "WAIT" else int(env.action_index(Limb(limb_name), target))
                before = _integration_state(base.model, base.data).copy()
                fatigue_before, reference = dict(base.manager.fatigue_snapshot()), base.reference
                count_before = native_steps
                with execution_scope("training", base.model):
                    mask, query_observation = env.action_masks(), base._observation()
                    base._info("QUERY", "Read-only current source", 0.)
                query_valid = (np.array_equal(before, _integration_state(base.model, base.data))
                    and fatigue_before == base.manager.fatigue_snapshot() and base.reference is reference
                    and count_before == native_steps and np.array_equal(mask, query_observation["action_mask"]))
                structurally_allowed = bool(mask[action])
                transfer_checked = False
                action_start = time.perf_counter()
                observation, reward, terminated, truncated, info = env.step(action)
                action_wall = time.perf_counter() - action_start
                after, move = _integration_state(base.model, base.data), base.last_transfer
                fatigue_after = dict(base.manager.fatigue_snapshot())
                steps = native_steps - count_before
                atomic = (steps == 0 and np.array_equal(before, after) and fatigue_before == fatigue_after
                          and base.reference is reference)
                selection = base.last_selection
                candidate_summary = None if selection is None else {
                    "classification": selection.classification, "reason": selection.reason,
                    "selected_name": selection.selected_name,
                    "candidates": [{"name": name, "feasible": a.feasible,
                                    "classification": a.classification, "reason": a.reason}
                                   for name, a in selection.assessments]}
                local_geometry = bool(atomic and selection is not None and not selection.feasible
                    and selection.classification == "BOUNDED_CANDIDATE_SET_EXHAUSTED"
                    and all(a.classification == "GEOMETRY_INFEASIBLE" for _, a in selection.assessments))
                checks = {
                    "queries_observational": query_valid,
                    "previous_endpoint_exact": np.array_equal(before, previous_state) and fatigue_before == previous_fatigue,
                    "same_owned_session": all(a is b for a, b in zip(session, (base.model, base.data, base.manager)))
                        and base.manager.model is base.model and base.manager.data is base.data and base.manager.profile is base.profile,
                    "native_continuity": bool(np.array_equal(before, move["initial_integration_state"])
                        and np.array_equal(after, move["final_integration_state"]) and move["steps"] == steps
                        and transfer_checked) if move is not None else atomic or limb_name == "WAIT",
                    "reference_identity": base.reference is move["final_reference"] if info["transfer_success"] else base.reference is reference,
                    "fatigue_clock_count": abs(info["action_duration_s"] - steps * .002) < 1e-8
                        and all(s.step_count - fatigue_before[l].step_count == steps for l, s in fatigue_after.items()),
                    "observation_valid": bool(env.observation_space.contains(observation)
                        and all(np.isfinite(v).all() for v in observation.values())
                        and observation["observation_valid"][0] == 1 and info["observation_valid"]
                        and observation["control_reference"].shape == (32,) and observation["warmstart"].shape == (31,)),
                    "reward_exact": math.isfinite(reward) and reward == sum(info["reward_terms"].values()),
                    "scope_flags_only": bool(terminated == (info["native_terminated"] or info["scope_budget_terminal"])
                        and truncated == (info["native_truncated"] and not info["scope_budget_terminal"])),
                    "no_external_root_force_or_warning": bool(not base.data.qfrc_applied.any()
                        and not base.data.xfrc_applied.any() and not base.data.qfrc_actuator[:6].any()
                        and not any(w.number for w in base.data.warning)),
                }
                if limb_name == "WAIT":
                    checks["attached_wait_work"] = bool(steps == 500 and info["status"] == "SUCCESS"
                        and reward < 0 and info["reward_terms"]["valid_transfer"] == 0
                        and all(s.attached and s.stamina < fatigue_before[l].stamina for l, s in fatigue_after.items()))
                if (limb_name, target) == INVALID:
                    checks["occupied_mask_false_zero_native"] = not structurally_allowed and atomic and info["status"] == "INVALID_ACTION" and reward == -.5
                if (limb_name, target) == FAR:
                    checks["structural_far_not_global_grip_failure"] = structurally_allowed and local_geometry and reward == -1.
                rows = {"decision": decision, "action": "WAIT" if limb_name == "WAIT" else f"{limb_name}:{target}",
                    "integer_action": action, "structurally_allowed": structurally_allowed,
                    "wall_s": action_wall, "native_steps": steps, "reward": reward,
                    "terminated": terminated, "truncated": truncated, "info": info, "checks": checks,
                    "initial_fatigue": fatigue_before, "final_fatigue": fatigue_after,
                    "local_geometry_rejection": local_geometry, "candidate_selection": candidate_summary,
                    "move": _move_summary(move) if move is not None else None}
                actions.append(_evidence_value(rows))
                previous_state, previous_fatigue = after.copy(), fatigue_after
                if terminated or truncated:
                    break
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
    finally:
        env.close()
    final_fatigue = dict(base.manager.fatigue_snapshot()) if base.manager is not None else {}
    releases = _evidence_value(base.manager.releases) if base.manager is not None else []
    compiled_after = _model_hash(base.model)
    outcome = classification(actions, support_failures, releases)
    budget = bool(actions and actions[-1]["info"].get("scope_budget_terminal"))
    budget_valid = not budget or (len(actions) == 12 and terminated and not truncated
        and actions[-1]["info"]["native_truncated"] and not actions[-1]["info"]["native_terminated"]
        and actions[-1]["info"]["termination_reason"] == "ACTION_BUDGET" and not observation["action_mask"].any()
        and sum(a["reward"] for a in actions) < 0 and all(a["info"]["reward_terms"]["goal"] == 0 for a in actions))
    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    result = {"scenario_id": case["scenario_id"], "policy": case["policy"], "profile_key": case["profile_key"],
        "task_key": case["task_key"], "pid": os.getpid(), "seed": seed, "expected": case["expected"],
        "classification": outcome, "error": error, "source_valid": source_valid, "source_info": source,
        "source_fatigue": source_fatigue, "source_wall_s": reset_wall if source is not None else None,
        "wall_s": time.perf_counter() - started,
        "cpu_user_s": cpu_after.ru_utime - cpu_before.ru_utime, "cpu_system_s": cpu_after.ru_stime - cpu_before.ru_stime,
        "lifetime_ru_maxrss_mib": cpu_after.ru_maxrss / 1024., "native_steps_including_source": native_steps,
        "fatigue_updates": fatigue_updates, "native_time_s": float(base.data.time), "final_fatigue": final_fatigue,
        "peak_applied_interval_hand_including_source": peaks, "actual_grip_guard_releases": releases,
        "support_admission_failures": support_failures, "final_contacts": base.manager.contact_configuration() if base.manager else {},
        "termination_reason": actions[-1]["info"].get("termination_reason") if actions else None,
        "final_status": actions[-1]["info"]["status"] if actions else None,
        "compiled_model_sha256_before": compiled_before, "compiled_model_sha256_after": compiled_after,
        "fixture_inputs": base.fixture_inputs, "actions": actions,
        "undiscounted_return": sum(a["reward"] for a in actions),
        "discounted_return": discounted_return(a["reward"] for a in actions),
        "evidence_valid": bool(error is None and source_valid and interval_valid and budget_valid
            and native_steps == fatigue_updates and compiled_before == compiled_after
            and all(s.step_count == native_steps for s in final_fatigue.values())
            and all(all(a["checks"].values()) for a in actions) and terminated and not truncated),
    }
    result["evidence_valid"] = result["evidence_valid"] and _finite_evidence(result)
    result["expected_outcome_verified"] = result["evidence_valid"] and outcome == case["expected"]
    return _evidence_value(result)


def initialize_worker(barrier):
    global START_BARRIER
    START_BARRIER = barrier


def worker(rank, workers, repeats, output, hashes):
    started = time.perf_counter()
    # Each process also owns its native warning-log directory, not the old root log.
    destination = Path(output) / f"group-{workers}-worker-{rank}"
    destination.mkdir()
    os.chdir(destination)
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    import numpy as np
    import mujoco
    import gymnasium
    from boulder_v1 import pretraining
    metadata = {"rank": rank, "pid": os.getpid(), "executable": sys.executable, "python": sys.version,
        "numpy": np.__version__, "mujoco": mujoco.__version__, "gymnasium": gymnasium.__version__,
        "thread_limits": {name: os.environ[name] for name in THREAD_LIMITS},
        "scope": pretraining.SCOPE_A.name, "scope_cells": len(pretraining.SCOPE_A.case_index),
        "scope_profile_bank": {k: p.to_dict() for k, p in pretraining.SCOPE_A.profiles.items()},
        "scope_task_bank": {k: {"left_quality": t.left_quality, "right_quality": t.right_quality}
                            for k, t in pretraining.SCOPE_A.tasks.items()},
        "affinity": sorted(os.sched_getaffinity(0)), "ppo_or_training_run": False}
    write_json(destination / "started.json", metadata)
    START_BARRIER.wait(timeout=120.)
    results = []
    with (destination / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        for index, (repeat, case) in enumerate(packet(rank, repeats)):
            if source_hashes() != hashes:
                raise RuntimeError("Frozen source changed; no further native episode authorized")
            result = episode(case, seed=17)
            result.update(rank=rank, repeat=repeat, episode_index=index,
                          source_hashes_stable=source_hashes() == hashes)
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            results.append(result)
            print(f"[MIXED {workers} rank={rank} {index + 1}/{6 * repeats}] {case['scenario_id']}: "
                  f"{result['classification']}; verified={result['expected_outcome_verified']}; "
                  f"wall={result['wall_s']:.1f}s", flush=True)
            if not result["source_hashes_stable"]:
                break
    usage = resource.getrusage(resource.RUSAGE_SELF)
    summary = {**metadata, "wall_s": time.perf_counter() - started, "results": results,
        "lifetime_cpu_user_s": usage.ru_utime, "lifetime_cpu_system_s": usage.ru_stime,
        "lifetime_ru_maxrss_mib": usage.ru_maxrss / 1024.}
    write_json(destination / "completed.json", {k: v for k, v in summary.items() if k != "results"})
    return summary


def summarize_group(workers, repeats, worker_results, wall, parent_cpu, memory):
    results = [r for w in worker_results for r in w["results"]]
    decisions = sum(len(r["actions"]) for r in results)
    user = sum(w["lifetime_cpu_user_s"] for w in worker_results) + parent_cpu[0]
    system = sum(w["lifetime_cpu_system_s"] for w in worker_results) + parent_cpu[1]
    available = len(os.sched_getaffinity(0))
    goals = [r for r in results if r["classification"] == "GOAL" and r["evidence_valid"]]
    statuses, terminations, outcomes, scenarios = {}, {}, {}, {}
    for r in results:
        key = r["termination_reason"] or "NONTERMINAL_OR_ERROR"
        terminations[key] = terminations.get(key, 0) + 1
        outcomes[r["classification"]] = outcomes.get(r["classification"], 0) + 1
        cell = scenarios.setdefault(r["scenario_id"], {"episodes": 0, "verified": 0, "classifications": {}, "termination_reasons": {}})
        cell["episodes"] += 1
        cell["verified"] += int(r["expected_outcome_verified"])
        cell["classifications"][r["classification"]] = cell["classifications"].get(r["classification"], 0) + 1
        cell["termination_reasons"][key] = cell["termination_reasons"].get(key, 0) + 1
        for a in r["actions"]:
            status = a["info"]["status"]
            statuses[status] = statuses.get(status, 0) + 1
    independent = len(worker_results) == workers and len({w["pid"] for w in worker_results}) == workers
    complete = (independent and {w["rank"] for w in worker_results} == set(range(workers))
        and all(len(w["results"]) == 6 * repeats and sum(len(r["actions"]) for r in w["results"]) >= 50
                and [(r["repeat"], r["scenario_id"]) for r in w["results"]]
                    == [(i, c["scenario_id"]) for i, c in packet(w["rank"], repeats)]
                and all(r["pid"] == w["pid"] for r in w["results"]) for w in worker_results))
    launch_envelope = max(0., wall - max((w["wall_s"] for w in worker_results), default=0.))
    worst_goal_cost = max((r["wall_s"] / sum(a["info"].get("transfer_success", False) for a in r["actions"])
                          for r in goals if any(a["info"].get("transfer_success") for a in r["actions"])), default=None)
    return {"workers": workers, "repeats_per_worker": repeats, "episodes": len(results), "decisions": decisions,
        "wall_s_including_launch_reset_source_shutdown": wall,
        "decisions_per_hour": decisions * 3600. / wall, "episodes_per_hour": len(results) * 3600. / wall,
        "aggregate_cpu_user_s": user, "aggregate_cpu_system_s": system,
        "aggregate_cpu_percent_one_core": 100. * (user + system) / wall,
        "affinity_cpu_count": available, "fraction_affinity_cpu": (user + system) / wall / available,
        "cpu_scope": "Worker lifetime through checkpoint completion (includes import/startup), plus parent group user/system; shutdown CPU may be slightly undercounted",
        "memory": memory, "independent_pids": independent, "complete": complete,
        "accepted": bool(complete and all(r["expected_outcome_verified"] and r["source_hashes_stable"] for r in results)),
        "episode_classifications": outcomes, "action_statuses": statuses, "termination_reasons": terminations,
        "scenario_distribution": scenarios, "failure_distribution": {k: v for k, v in outcomes.items() if k != "GOAL"},
        "successful_episode_only_subset_NOT_mixed_throughput": {"episodes": len(goals),
            "decisions": sum(len(r["actions"]) for r in goals), "summed_worker_episode_wall_s": sum(r["wall_s"] for r in goals),
            "scope": "Descriptive subset only; excludes other scenarios, not an aggregate throughput estimate"},
        "future_decision_budget_hours_25pct_reserve": {
            str(n): (launch_envelope + 1.25 * n * wall / decisions) / 3600. if decisions else None for n in (128, 256, 1024)},
        "valid_goal_only_conservative_evaluation_budget_hours_25pct_reserve": {
            str(n): (launch_envelope + 1.25 * math.ceil(n / workers) * worst_goal_cost) / 3600.
            if worst_goal_cost is not None else None for n in (128, 256, 1024)},
        "budget_scope": "Fixed scripted mixture, not a PPO guarantee. Evaluation envelope uses worst observed full goal-episode cost per successful transfer (including prefixes/source), balanced over this worker count; no learner cost included.",
        "worker_results": worker_results}


def parallel_group(workers, repeats, output, hashes):
    started, parent_before = time.perf_counter(), resource.getrusage(resource.RUSAGE_SELF)
    peak_workers = peak_parent_workers = 0.
    per_pid, samples = {}, 0
    page = os.sysconf("SC_PAGE_SIZE")
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=initialize_worker, initargs=(context.Barrier(workers),)) as pool:
        futures = [pool.submit(worker, rank, workers, repeats, str(output), hashes) for rank in range(workers)]
        while True:
            rss = 0.
            for process in pool._processes.values():
                try:
                    value = int(Path(f"/proc/{process.pid}/statm").read_text().split()[1]) * page / 2**20
                except (OSError, IndexError, ValueError):
                    continue
                per_pid[str(process.pid)] = max(per_pid.get(str(process.pid), 0.), value)
                rss += value
            parent_rss = int(Path("/proc/self/statm").read_text().split()[1]) * page / 2**20
            peak_workers, peak_parent_workers = max(peak_workers, rss), max(peak_parent_workers, rss + parent_rss)
            samples += 1
            if all(f.done() for f in futures):
                break
            time.sleep(.2)
        worker_results = [f.result() for f in futures]
    wall, parent_after = time.perf_counter() - started, resource.getrusage(resource.RUSAGE_SELF)
    memory = {"sample_interval_s": .2, "samples": samples, "sampled_peak_concurrent_workers_rss_mib": peak_workers,
        "sampled_peak_concurrent_parent_plus_workers_rss_mib": peak_parent_workers,
        "sampled_individual_worker_peak_rss_mib": per_pid,
        "worker_lifetime_ru_maxrss_mib_SEPARATE": {str(w["pid"]): w["lifetime_ru_maxrss_mib"] for w in worker_results},
        "scope": "Concurrent /proc RSS includes shared pages per process; NOT sum of lifetime peaks; 200ms sampling can miss short spikes"}
    return summarize_group(workers, repeats, worker_results, wall,
        (parent_after.ru_utime - parent_before.ru_utime, parent_after.ru_stime - parent_before.ru_stime), memory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print fixed packet/provenance without importing NumPy/native code")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, nargs="+", choices=(1, 4), default=[1, 4])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/stage6b1-mixed")
    args = parser.parse_args(argv)
    if args.repeats < 2 or len(set(args.workers)) != len(args.workers):
        parser.error("Require at least two repeats and distinct worker counts")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.run(["git", "merge-base", "--is-ancestor", BASELINE_HEAD, head], cwd=ROOT).returncode:
        parser.error("Stage6B0 baseline is not an ancestor of HEAD")
    hashes = source_hashes()
    inputs = {"stage": "6B1", "baseline_head": BASELINE_HEAD, "checkout_head": head,
        "source_hashes": hashes, "packet": PACK,
        "repeats_per_worker": args.repeats, "worker_counts": args.workers,
        "requested_episodes": 6 * args.repeats * sum(args.workers),
        "git_status_initial": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
        "factory": "boulder_v1.pretraining.make_scoped_env; Scope A only; max_actions=12/max_time_s=120",
        "threads": {name: "1" for name in THREAD_LIMITS}, "timestep_s": .002,
        "execution_mode": "training", "fatigue_enabled": True, "observation_schema_version": 2,
        "policy_scope": "Six equally repeated subjective external scripts, rotated by rank; deterministic seed 17; NOT random exploration or learned/future-success policies",
        "training_authorized": False, "training_started": False, "training_ready": False,
        "pressure_case_outside_scope_A": "Not run; native support admission failure is NOT actual grip rupture or a physiological claim"}
    if args.plan:
        print(json.dumps(inputs, indent=2, allow_nan=False))
        return 0
    output = args.output.resolve()
    if output.parent != ROOT / "outputs" or not output.name.startswith("stage6b1-mixed") or output.exists():
        parser.error("Use a NEW stage6b1-mixed* directory directly under this worktree's outputs")
    if not output.parent.is_dir():
        parser.error("Output parent must exist")
    output.mkdir()
    write_json(output / "run_inputs.json", inputs)
    for name in THREAD_LIMITS:
        os.environ[name] = "1"
    groups, errors = [], []
    try:
        for workers in args.workers:
            if source_hashes() != hashes:
                raise RuntimeError("Frozen source changed before group launch")
            print(f"[GROUP] {workers} independent spawned CPU workers; {6 * args.repeats} episodes each", flush=True)
            group = parallel_group(workers, args.repeats, output, hashes)
            groups.append(group)
            write_json(output / f"group-{workers}.json", group)
    except (Exception, KeyboardInterrupt) as failure:
        errors.append(f"{type(failure).__name__}: {failure}")
    stable = source_hashes() == hashes
    complete = len(groups) == len(args.workers) and all(g["complete"] for g in groups) and not errors
    accepted = bool(complete and stable and set(args.workers) == {1, 4} and all(g["accepted"] for g in groups))
    one = next((g for g in groups if g["workers"] == 1), None)
    for group in groups:
        group["speedup_vs_one_worker"] = group["decisions_per_hour"] / one["decisions_per_hour"] if one else None
        group["scaling_efficiency"] = group["speedup_vs_one_worker"] / group["workers"] if one else None
    report = {**inputs, "source_hashes_stable": stable, "source_hashes_end": source_hashes(),
        "complete": complete, "accepted": accepted, "report_incomplete": not complete, "errors": errors,
        "partial_checkpoints": sorted(str(p.relative_to(output)) for p in output.glob("group-*-worker-*/episodes.jsonl")),
        "measurement_scope": "ALL mixed decisions/episodes, including launch, imports, reset/source, primitives, checks, checkpoints and shutdown. Two repeats are sustained measurements, not a confidence interval or PPO readiness authorization.",
        "groups": groups}
    write_json(output / "report.json", report)
    print(json.dumps({"output": str(output), "accepted": accepted, "complete": complete, "source_hashes_stable": stable,
        "groups": [{k: g[k] for k in ("workers", "episodes", "decisions", "decisions_per_hour", "episodes_per_hour",
            "aggregate_cpu_percent_one_core", "fraction_affinity_cpu", "failure_distribution", "termination_reasons",
            "scaling_efficiency")} for g in groups]}, allow_nan=False), flush=True)
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
