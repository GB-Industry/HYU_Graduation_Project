#!/usr/bin/env python3
"""Fresh Scope A structural-mask audit, not PPO, training, or feasibility search.

Freeze after focused tests, then run the exact 18 external A/B witnesses with four
spawned workers. Only src and this producer are source dependencies; no concurrently
edited helper script is imported. Every native call is delegated exactly once.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/stage6b-ppo-mask-audit"
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
ROUTES = {
    "A": (("RIGHT_HAND", "reach_target"), ("LEFT_FOOT", "foot_target"),
          ("LEFT_HAND", "left_reach_target")),
    "B": (("LEFT_HAND", "left_reach_target"), ("RIGHT_FOOT", "right_foot_target"),
          ("RIGHT_HAND", "reach_target")),
}
GATE = {"stop_success_singleton_fraction_gte": .9,
        "minimum_multi_choice_fraction_overall_and_each_cell": .5,
        "require_goal_each_cell": True}
MASK_SCOPE = ("Counts are structurally valid actions, NOT globally feasible actions. "
              "Masks do not test distance, ROM, support capacity, candidate admission, "
              "or future success. WAIT is attached work. Known successful route "
              "alternatives are separate native witnesses, not mask entries.")


class SourceChanged(RuntimeError):
    pass


def source_hashes():
    paths = [p for p in (ROOT / "src").rglob("*") if p.is_file()
             and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    paths.append(Path(__file__).resolve())
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def owned_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("scripts/audit_pilot_masks.py", "tests/test_pilot_masks.py")}


def freeze_matches(freeze):
    return (source_hashes() == freeze["source_hashes"]
            and owned_hashes() == freeze["owned_file_hashes"])


def evidence_value(value):
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: evidence_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(evidence_value(k)): evidence_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [evidence_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return evidence_value(value.tolist())
    # Preserve numerical abort diagnostics without emitting invalid JSON numbers.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(evidence_value(value), stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def mask_statistics(decisions):
    counts = [d["structural_mask_count"] for d in decisions]
    successful = [d for d in decisions if d.get("info", {}).get("status") == "SUCCESS"]
    single_success = sum(d["structural_mask_count"] == 1 for d in successful)
    return {"decisions": len(counts), "count_range": [min(counts), max(counts)] if counts else None,
            "count_histogram": dict(sorted(Counter(counts).items())),
            "multi_choice_decisions": sum(n > 1 for n in counts),
            "fraction_multi": sum(n > 1 for n in counts) / len(counts) if counts else None,
            "singleton_decisions": counts.count(1), "empty_decisions": counts.count(0),
            "reference_forced": sum(d["requested_reference_admissible"] and d["forced_singleton"]
                                    for d in decisions),
            "reference_rejected": sum(not d["requested_reference_admissible"] for d in decisions),
            "success_decisions": len(successful), "success_singletons": single_success,
            "success_singleton_fraction": single_success / len(successful) if successful else None}


def outcome(info, native_steps, support_failures=(), releases=()):
    """A rejected request or support-admission abort is not evidence of a fall."""
    if info.get("goal_reached"):
        return "GOAL"
    if info.get("observation_valid") is False or info.get("status") == "NONFINITE_STATE":
        return "NUMERICAL_ABORT"
    if info.get("status") == "CONTROL_FAILURE" and support_failures and not releases:
        return "SUPPORT_ADMISSION_ABORT_NOT_FALL"
    if info.get("physical_failure"):
        return "PHYSICAL_ABORT"  # Includes guards; does not assert a measured fall.
    if info.get("status") == "INVALID_ACTION":
        return "STRUCTURAL_REJECTION_NOT_FALL"
    if native_steps == 0 and not info.get("transfer_success"):
        return "LOCAL_REFERENCE_REJECTION_NOT_FALL"
    return "SUCCESS" if info.get("status") == "SUCCESS" else "NON_GOAL_STOP"


def analyze(records, cases):
    expected = {(c["name"], route) for c in cases for route in ROUTES}
    keys = [(r["scope_case"], r["route"]) for r in records]
    decisions = [d for r in records for d in r["decisions"]]
    stats = mask_statistics(decisions)
    cells = []
    for case in cases:
        runs = [r for r in records if r["scope_case"] == case["name"]]
        rows = [d for r in runs for d in r["decisions"]]
        cell = {"scope_case": case["name"], "profile_key": case["profile_key"],
                "task_key": case["task_key"], "episodes": len(runs),
                "initial_counts_by_route": {r["route"]: r["decisions"][0]["structural_mask_count"]
                                            if r["decisions"] else None for r in runs},
                **mask_statistics(rows),
                "route_goal_counts": {route: sum(r["goal_reached"] and r["evidence_valid"]
                                                 for r in runs if r["route"] == route) for route in ROUTES},
                "outcomes_by_route": {r["route"]: r["outcome"] for r in runs},
                "decision_counts_by_route": {r["route"]: [d["structural_mask_count"] for d in r["decisions"]]
                                             for r in runs},
                "native_intervals_by_route": {r["route"]: r["native_steps_including_source"] for r in runs}}
        cell["known_successful_route_alternatives"] = sum(cell["route_goal_counts"].values())
        cell["choice_interpretation"] = (
            "MIRROR_SYMMETRIC_TIE" if case["task_key"] == "symmetric"
                and cell["known_successful_route_alternatives"] == 2 else
            "CAPABILITY_SENSITIVE_WRONG_ROUTE_ABORT" if cell["known_successful_route_alternatives"] == 1
                and "SUPPORT_ADMISSION_ABORT_NOT_FALL" in cell["outcomes_by_route"].values() else
            "BOTH_ROUTES_SUCCEED_ASYMMETRIC_TASK" if cell["known_successful_route_alternatives"] == 2 else
            "NO_PAIRED_CAPABILITY_CONCLUSION")
        cells.append(cell)
    consistent = bool(decisions) and all(
        isinstance(d["structural_mask_count"], int)
        and d["structural_mask_count"] == len(d["allowed_actions"])
        and len({a["index"] for a in d["allowed_actions"]}) == len(d["allowed_actions"])
        and d["forced_singleton"] == (d["structural_mask_count"] == 1)
        and d["requested_reference_admissible"] == any(
            a["index"] == d["requested_action"]["index"] for a in d["allowed_actions"])
        for d in decisions)
    nearly_all_singleton = bool(stats["success_decisions"] and
                               10 * stats["success_singletons"] >= 9 * stats["success_decisions"])
    gates = {
        "exact_18_fresh_native_witnesses": len(keys) == 18 and len(set(keys)) == 18 and set(keys) == expected
            and all(r["kind"] == "FRESH_NATIVE_MASK_AUDIT" and r["source_valid"] and r["evidence_valid"]
                    and r["source_hashes_stable"] and r["native_steps_including_source"] > 1000 for r in records),
        "mask_accounting_consistent": consistent,
        "no_empty_actual_decision_masks": bool(decisions) and stats["empty_decisions"] == 0,
        "not_nearly_all_success_singleton": bool(stats["success_decisions"]) and not nearly_all_singleton,
        "multiple_choices_overall_gte_half": stats["fraction_multi"] is not None and stats["fraction_multi"] >= .5,
        "multiple_choices_each_cell_gte_half": bool(cells) and all(
            c["fraction_multi"] is not None and c["fraction_multi"] >= .5 for c in cells),
        "each_cell_has_native_goal": bool(cells) and all(c["known_successful_route_alternatives"] > 0 for c in cells),
    }
    failures = [r for r in records if not r["goal_reached"]]
    expected_failures = {(c["name"], route) for c in cases
                         if c["profile"]["grip_capacity"] == 425.
                         for task, route in (("left_grip_easy", "A"), ("right_grip_easy", "B"))
                         if c["task_key"] == task}
    return {"mask_semantics": MASK_SCOPE, "preregistered_gate": GATE, "gates": gates,
            "mask_nontriviality_passed": all(gates.values()),
            "stop_for_nearly_all_success_singleton": nearly_all_singleton,
            "statistics": stats, "cells": cells, "episodes": len(records),
            "native_goal_count": sum(r["goal_reached"] and r["evidence_valid"] for r in records),
            "route_goal_counts": {route: sum(r["goal_reached"] and r["evidence_valid"]
                                              for r in records if r["route"] == route) for route in ROUTES},
            "failure_outcomes": dict(Counter(r["outcome"] for r in failures)),
            "reference_14_goals_4_weak_asymmetric_aborts_preserved":
                sum(r["goal_reached"] for r in records) == 14 and len(failures) == 4
                and {(r["scope_case"], r["route"]) for r in failures} == expected_failures
                and all(r["evidence_valid"] and r["outcome"] == "SUPPORT_ADMISSION_ABORT_NOT_FALL" for r in failures),
            "training_authorized": False, "training_started": False, "global_feasibility_claim": False}


def native_episode(case, route, freeze):
    import mujoco
    import numpy as np
    from boulder_v1 import foot_transfer, rl_env
    from boulder_v1.execution import execution_scope
    from boulder_v1.grasp import GraspManager
    from boulder_v1.pretraining import make_scoped_env
    from boulder_v1.schema import Limb
    from boulder_v1.static_state import _integration_state

    def check_freeze():
        if STOP.is_set() or not freeze_matches(freeze):
            STOP.set()
            raise SourceChanged("Frozen source/owned files changed; native execution stopped")

    check_freeze()
    started = time.perf_counter()
    env = make_scoped_env(case["profile_key"], case["task_key"], record_samples=False)
    base = env.unwrapped
    steps = updates = 0
    interval_valid = True
    decisions, calls, support_failures = [], [], []
    original_step, original_complete = mujoco.mj_step, GraspManager.completed_native_step
    execute, choose, foot = rl_env.execute_transfer, rl_env.choose_hand_reference, rl_env.foot_motion
    estimate = foot_transfer.estimate_support_torques
    source_valid, source, source_state, error = False, None, None, None
    session = None

    def compiled_hash():
        buffer = np.empty(mujoco.mj_sizeModel(base.model), dtype=np.uint8)
        mujoco.mj_saveModel(base.model, buffer=buffer)
        return hashlib.sha256(buffer.tobytes()).hexdigest()

    model_before = compiled_hash()

    def safe_channels():
        return bool(not base.data.qfrc_applied.any() and not base.data.xfrc_applied.any()
                    and not base.data.qfrc_actuator[:6].any() and not any(w.number for w in base.data.warning))

    def snapshot():
        return {"integration_state": _integration_state(base.model, base.data).copy(),
                "fatigue": dict(base.manager.fatigue_snapshot()), "native_intervals": steps,
                "fatigue_updates": updates, "native_time_s": float(base.data.time),
                "contacts": dict(base.manager.contact_configuration()), "reference": base.reference,
                "owned_ids": {"model": id(base.model), "data": id(base.data), "manager": id(base.manager),
                              "reference": id(base.reference)}, "safe_channels": safe_channels()}

    def native_step(model, data, *args, **kwargs):
        nonlocal steps, interval_valid
        if STOP.is_set():
            raise SourceChanged("Source corruption stop signal; no further native interval")
        if model is not base.model or data is not base.data:
            raise AssertionError("Hidden/unowned native dynamics")
        before = float(data.time)
        interval_valid = interval_valid and safe_channels()
        original_step(model, data, *args, **kwargs)
        steps += 1
        interval_valid = interval_valid and safe_channels() and abs(float(data.time) - before - .002) < 1e-12

    def completed(manager, before, *, applied_data):
        nonlocal updates, interval_valid
        original_complete(manager, before, applied_data=applied_data)
        updates += 1
        interval_valid = interval_valid and (manager is base.manager and applied_data is base.data
            and manager.model is base.model and manager.data is base.data and manager.profile is base.profile
            and steps == updates and safe_channels())
        for state in manager.fatigue_snapshot().values():
            interval_valid = interval_valid and (state.step_count == updates and state.interval_start_time == before
                and state.time == float(applied_data.time) and state.dt == .002
                and abs(state.time - before - .002) < 1e-12
                and state.force_epoch == ("applied_preintegration_solve" if state.attached else "detached_recovery"))

    def selection(function, kind, *args, **kwargs):
        before, fatigue, reference, count = (_integration_state(base.model, base.data).copy(),
            dict(base.manager.fatigue_snapshot()), base.reference, steps)
        if args[0] is not base.model or args[1] is not base.data:
            raise AssertionError("Selection did not receive owned source")
        if kind == "hand" and (args[4] is not reference or args[5] is not base.manager):
            raise AssertionError("Selection did not receive current reference/manager")
        result = function(*args, **kwargs)
        pure = bool(steps == count and np.array_equal(before, _integration_state(base.model, base.data))
                    and fatigue == base.manager.fatigue_snapshot() and base.reference is reference)
        calls.append({"kind": kind, "queries_observational": pure})
        if not pure:
            raise AssertionError("Reference selection advanced/adopted native state")
        return result

    def transfer(model, data, scene, profile, reference, manager, request, **kwargs):
        if not (model is base.model and data is base.data and manager is base.manager
                and scene is base.scene and profile is base.profile and reference is base.reference
                and dict(request.source_contacts) == manager.contact_configuration()):
            raise AssertionError("Transfer handoff is not the exact current owned session")
        before = snapshot()
        result = execute(model, data, scene, profile, reference, manager, request, **kwargs)
        calls.append({"kind": "execute", "before": before, "after": snapshot(),
                      "initial_integration_exact": bool(np.array_equal(before["integration_state"],
                                                                         result["initial_integration_state"])),
                      "final_integration_exact": bool(np.array_equal(_integration_state(model, data),
                                                                       result["final_integration_state"]))})
        return result

    def support(*args, **kwargs):
        try:
            return estimate(*args, **kwargs)
        except ValueError as failure:
            # Observe the original failing solve; never retry with altered capacity.
            tb = failure.__traceback__
            while tb is not None:
                values = tb.tb_frame.f_locals
                if tb.tb_frame.f_code is estimate.__code__ and "remaining-hand capacity" in str(failure):
                    support_failures.append({"reason": str(failure), "limb": values["limb"].value,
                        "estimated_demand_N": float(np.linalg.norm(values["vector"])),
                        "remaining_capacity_N": float(kwargs["grip_capacities"][values["limb"]]),
                        "native_time_s": float(base.data.time),
                        "demand_is_estimator_not_native_reaction": True})
                tb = tb.tb_next
            raise

    def valid_observation(observation, info):
        return bool(env.observation_space.contains(observation) and info["observation_valid"]
                    and observation["observation_valid"][0] == 1
                    and all(np.isfinite(v).all() for v in observation.values()))

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(mujoco, "mj_step", native_step))
            stack.enter_context(patch.object(GraspManager, "completed_native_step", completed))
            stack.enter_context(patch.object(rl_env, "choose_hand_reference",
                                            lambda *a, **k: selection(choose, "hand", *a, **k)))
            stack.enter_context(patch.object(rl_env, "foot_motion",
                                            lambda *a, **k: selection(foot, "foot", *a, **k)))
            stack.enter_context(patch.object(rl_env, "execute_transfer", transfer))
            stack.enter_context(patch.object(foot_transfer, "estimate_support_torques", support))
            observation, source = env.reset(seed=17)
            session = (base.model, base.data, base.manager)
            source_state = evidence_value(snapshot())
            source_valid = bool(base.initial_static["success"] and source["readiness"]["ready"]
                and steps == updates == 1000 and valid_observation(observation, source)
                and all(s.step_count == 1000 and 0 <= s.stamina < 1 for s in base.manager.fatigue_snapshot().values()))
            previous = snapshot()
            for number, (limb_name, target) in enumerate(ROUTES[route], 1):
                check_freeze()
                before, reference, count, call_count = snapshot(), base.reference, steps, len(calls)
                with execution_scope("training", base.model):
                    mask, queried = env.action_masks(), base._observation()
                action = int(env.action_index(Limb(limb_name), target))
                allowed = []
                for index in np.flatnonzero(mask):
                    index = int(index)
                    allowed.append({"index": index, "limb": None if index == base.wait_action else
                                    base.limbs[index // len(base.hold_ids)].value,
                                    "target": None if index == base.wait_action else base.hold_ids[index % len(base.hold_ids)],
                                    "kind": "WAIT" if index == base.wait_action else "TRANSFER"})
                pure = bool(steps == count and np.array_equal(before["integration_state"],
                    _integration_state(base.model, base.data)) and before["fatigue"] == base.manager.fatigue_snapshot()
                    and base.reference is reference and np.array_equal(mask, queried["action_mask"]))
                row = {"decision": number, "scope_case": case["name"], "profile_key": case["profile_key"],
                    "task_key": case["task_key"], "route": route, "structural_mask_count": len(allowed),
                    "allowed_actions": allowed, "requested_reference_admissible": bool(mask[action]),
                    "forced_singleton": len(allowed) == 1,
                    "requested_action": {"index": action, "limb": limb_name, "target": target},
                    "before": evidence_value(before), "info": {}, "checks": {}, "outcome": "EXCEPTION"}
                decisions.append(row)
                action_started = time.perf_counter()
                observation, reward, terminated, truncated, info = env.step(action)
                after, move = snapshot(), base.last_transfer
                action_steps = steps - count
                atomic = bool(action_steps == 0 and np.array_equal(before["integration_state"], after["integration_state"])
                              and before["fatigue"] == after["fatigue"] and base.reference is reference)
                checks = {
                    "queries_observational": pure,
                    "previous_endpoint_exact": bool(np.array_equal(before["integration_state"], previous["integration_state"])
                        and before["fatigue"] == previous["fatigue"] and before["reference"] is previous["reference"]),
                    "same_owned_session": all(a is b for a, b in zip(session, (base.model, base.data, base.manager))),
                    "native_continuity": bool(np.array_equal(before["integration_state"], move["initial_integration_state"])
                        and np.array_equal(after["integration_state"], move["final_integration_state"])
                        and move["steps"] == action_steps) if move is not None else atomic,
                    "reference_identity": base.reference is (move["final_reference"] if info["transfer_success"] else reference),
                    "stock_execute_once_or_atomic_rejection": sum(c["kind"] == "execute" for c in calls[call_count:])
                        == int(move is not None),
                    "fatigue_clock_count": abs(info["action_duration_s"] - action_steps * .002) < 1e-8
                        and all(s.step_count - before["fatigue"][l].step_count == action_steps
                                for l, s in base.manager.fatigue_snapshot().items()),
                    "finite_valid_observation": valid_observation(observation, info),
                    "no_samples": move is None or ("samples" not in move and not move["diagnostics"]["per_tick_rows"]),
                    "no_root_external_force_or_warning": safe_channels(),
                    "reward_exact": math.isfinite(reward) and reward == sum(info["reward_terms"].values()),
                }
                selection_result = base.last_selection
                candidate_summary = None if selection_result is None else {
                    "classification": selection_result.classification, "reason": selection_result.reason,
                    "selected_name": selection_result.selected_name,
                    "candidates": [{"name": name, "feasible": assessment.feasible,
                                    "classification": assessment.classification, "reason": assessment.reason}
                                   for name, assessment in selection_result.assessments]}
                row.update(after=evidence_value(after), native_intervals=action_steps, wall_time_s=time.perf_counter() - action_started,
                    reward=reward, terminated=terminated, truncated=truncated, info=evidence_value(info), checks=checks,
                    candidate_selection=candidate_summary,
                    outcome=outcome(info, action_steps, support_failures, base.manager.releases),
                    transfer_status=move["status"] if move is not None else None)
                previous = after
                check_freeze()
                if terminated or truncated or not info["transfer_success"]:
                    break
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
        if decisions and "after" not in decisions[-1]:
            decisions[-1].update(after=evidence_value(snapshot()), native_intervals=steps - count,
                                 error=error, outcome="SOURCE_CORRUPTION_STOP" if isinstance(failure, SourceChanged) else "EXCEPTION_ABORT")
    finally:
        env.close()
    model_after = compiled_hash()
    last = decisions[-1]["info"] if decisions else {}
    stable = freeze_matches(freeze) and not STOP.is_set()
    result = {"kind": "FRESH_NATIVE_MASK_AUDIT", "scope_case": case["name"],
        "profile_key": case["profile_key"], "task_key": case["task_key"], "profile": case["profile"],
        "task": case["task"], "route": route, "pid": os.getpid(), "seed": 17,
        "source_valid": source_valid, "source_info": source, "source_state": source_state,
        "source_static": getattr(base, "initial_static", None), "fixture_inputs": base.fixture_inputs,
        "final_state": snapshot() if base.manager is not None else None,
        "native_steps_including_source": steps, "source_native_intervals": source_state["native_intervals"] if source_state else steps,
        "fatigue_updates": updates, "native_time_s": float(base.data.time), "all_intervals_valid": interval_valid,
        "execution_mode": base.execution_mode, "timestep_s": base.timestep, "fatigue_enabled": base.fatigue_enabled,
        "record_samples": base.record_samples, "source_hashes_stable": stable,
        "physical_force_mutation_performed": False,
        "compiled_model_sha256_before": model_before, "compiled_model_sha256_after": model_after,
        "stock_calls": calls, "support_admission_failures": support_failures,
        "actual_grip_guard_releases": base.manager.releases if base.manager is not None else [],
        "decisions": decisions, "goal_reached": bool(last.get("goal_reached")),
        "outcome": decisions[-1]["outcome"] if decisions else "SOURCE_INITIALIZATION_ABORT",
        "status": last.get("status", "ERROR"), "reason": last.get("reason", error), "error": error,
        "wall_time_s": time.perf_counter() - started,
        "evidence_valid": bool(error is None and source_valid and stable and interval_valid and decisions
            and steps == updates and model_before == model_after and safe_channels()
            and all(s.step_count == steps for s in base.manager.fatigue_snapshot().values())
            and all(d["checks"] and all(d["checks"].values()) for d in decisions)
            and all(c.get("queries_observational", True) and c.get("initial_integration_exact", True)
                    and c.get("final_integration_exact", True) for c in calls))}
    return evidence_value(result)


def initialize_worker(stop, barrier):
    global STOP, BARRIER
    STOP, BARRIER = stop, barrier


def worker(rank, cases, output, freeze):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    destination = Path(output) / f"worker-{rank}"
    destination.mkdir()
    os.chdir(destination)
    write_json(destination / "started.json", {"rank": rank, "pid": os.getpid(),
        "executable": sys.executable, "python": sys.version,
        "thread_limits": {name: os.environ[name] for name in THREAD_LIMITS}, "start_method": mp.get_start_method()})
    BARRIER.wait(timeout=120)
    records = []
    jobs = [(case, route) for case in cases for route in ROUTES]
    for index in range(rank, len(jobs), 4):
        if STOP.is_set() or not freeze_matches(freeze):
            STOP.set()
            break
        case, route = jobs[index]
        record = native_episode(case, route, freeze)
        path = destination / f"episode-{index:02d}.json"
        write_json(path, record)
        record.update(evidence_json=str(path.relative_to(ROOT)), evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        records.append(record)
        print(f"[MASK {rank}] {case['name']} {route}: {record['outcome']}; "
              f"masks={[d['structural_mask_count'] for d in record['decisions']]}; "
              f"intervals={record['native_steps_including_source']}; valid={record['evidence_valid']}", flush=True)
    return {"rank": rank, "pid": os.getpid(), "records": records}


def report_table(report):
    lines = ["# Scope A Structural Mask Audit", "", MASK_SCOPE, "",
             "Preregistered stop: >=90% of SUCCESS decisions singleton. Require >=50% multi-choice overall and in each cell, and a native goal in each cell.", "",
             "| Profile / Task | Initial A/B | Decision Range | Multi / Decisions | Fraction Multi | Reference Forced | Goals A/B | Native Intervals A/B | Interpretation |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in report["cells"]:
        initial = "/".join(str(c["initial_counts_by_route"].get(r)) for r in ROUTES)
        goals = "/".join(str(c["route_goal_counts"][r]) for r in ROUTES)
        intervals = "/".join(str(c["native_intervals_by_route"].get(r)) for r in ROUTES)
        fraction = f"{c['fraction_multi']:.3f}" if c["fraction_multi"] is not None else "unavailable"
        lines.append(f"| {c['scope_case']} | {initial} | {c['count_range']} | {c['multi_choice_decisions']}/{c['decisions']} "
                     f"| {fraction} | {c['reference_forced']} | {goals} | {intervals} | {c['choice_interpretation']} |")
    lines += ["", f"Native goals: {report['native_goal_count']}/{report['episodes']}. "
              f"Failure outcomes: {report['failure_outcomes']}.", "",
              f"Mask nontriviality passed: {report['mask_nontriviality_passed']}. Source hashes stable: {report['source_hashes_stable']}.",
              "", "Paired wrong-route support-admission aborts demonstrate capability-sensitive route choice, not a measured fall or global infeasibility. Symmetric A/B mirror ties do not demonstrate a capability preference. No PPO installation, training, state adoption/replay, force mutation, or hidden native dynamics is performed."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if sys.version_info < (3, 11):
        parser.error("Python >=3.11 required; use this worktree's .venv/bin/python")
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    if branch != "feat/stage6b-ppo-pilot":
        parser.error("Audit requires branch feat/stage6b-ppo-pilot")
    if not OUTPUT.parent.is_dir() or OUTPUT.is_symlink():
        parser.error("Verified outputs parent required; symlink output forbidden")
    for name in THREAD_LIMITS:
        os.environ[name] = "1"
    if args.freeze:
        if OUTPUT.exists():
            parser.error("Exclusive audit output already exists; never overwrite evidence")
        hashes, own = source_hashes(), owned_hashes()
        sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
        from boulder_v1.pretraining import scope_cases
        cases = [{"name": c.name, "profile_key": c.profile.name, "task_key": c.task_name,
                  "profile": c.profile.to_dict(), "task": evidence_value(c.task)} for c in scope_cases()]
        freeze = {"source_hashes": hashes, "owned_file_hashes": own, "branch": branch,
            "executable": sys.executable, "python": sys.version,
            "native_versions": {name: sys.modules[name].__version__ for name in ("numpy", "mujoco", "gymnasium")},
            "source_tree_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
            "hash_scope": "All src source files (not bytecode) plus this collector only; owned tests frozen separately; no other scripts",
            "cases": cases, "routes": ROUTES, "workers": 4, "requested_episodes": 18,
            "preregistered_gate": GATE, "mask_semantics": MASK_SCOPE, "seed": 17,
            "execution_mode": "training", "record_samples": False, "timestep_s": .002, "fatigue_enabled": True,
            "training_authorized": False, "training_started": False}
        if not freeze_matches(freeze):
            parser.error("Sources changed during freeze; no native execution authorized")
        OUTPUT.mkdir()
        write_json(OUTPUT / "freeze.json", freeze)
        print(json.dumps({"freeze": str(OUTPUT / "freeze.json"), "source_tree_sha256": freeze["source_tree_sha256"]}))
        return 0
    freeze = json.loads((OUTPUT / "freeze.json").read_text())
    if not freeze_matches(freeze):
        parser.error("Frozen sources/owned files changed; no native execution authorized")
    write_json(OUTPUT / "run_started.json", {"started_unix_s": time.time(), "freeze_sha256":
        hashlib.sha256((OUTPUT / "freeze.json").read_bytes()).hexdigest(), "workers": 4})
    started = time.perf_counter()
    context = mp.get_context("spawn")
    stop, barrier = context.Event(), context.Barrier(4)
    workers, errors = [], []
    with ProcessPoolExecutor(max_workers=4, mp_context=context, initializer=initialize_worker,
                             initargs=(stop, barrier)) as pool:
        futures = [pool.submit(worker, rank, freeze["cases"], str(OUTPUT), freeze) for rank in range(4)]
        while not all(f.done() for f in futures):
            if not freeze_matches(freeze):
                stop.set()
            time.sleep(.5)
        for future in futures:
            try:
                workers.append(future.result())
            except Exception as failure:
                errors.append(f"{type(failure).__name__}: {failure}")
    records = sorted([r for w in workers for r in w["records"]], key=lambda r: (r["scope_case"], r["route"]))
    report = analyze(records, freeze["cases"])
    stable = freeze_matches(freeze) and not stop.is_set()
    independent = len(workers) == 4 and len({w["pid"] for w in workers}) == 4
    report.update(source_hashes=freeze["source_hashes"], source_hashes_end=source_hashes(),
        owned_file_hashes=freeze["owned_file_hashes"], owned_file_hashes_end=owned_hashes(),
        source_tree_sha256=freeze["source_tree_sha256"], source_hashes_stable=stable,
        independent_spawned_workers=independent, worker_pids={w["rank"]: w["pid"] for w in workers},
        complete=len(records) == 18 and not errors and stable and independent,
        errors=errors, wall_time_s=time.perf_counter() - started, records=records,
        native_intervals_including_source=sum(r["native_steps_including_source"] for r in records))
    report["audit_gate_passed"] = bool(report["complete"] and report["mask_nontriviality_passed"]
        and report["reference_14_goals_4_weak_asymmetric_aborts_preserved"])
    write_json(OUTPUT / "report.json", report)
    with (OUTPUT / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(report_table(report))
    print(json.dumps({k: report[k] for k in ("episodes", "native_goal_count", "statistics", "failure_outcomes",
        "audit_gate_passed", "source_hashes_stable", "source_tree_sha256", "native_intervals_including_source")}), flush=True)
    return 0 if report["audit_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
