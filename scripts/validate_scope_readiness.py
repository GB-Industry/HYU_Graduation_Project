#!/usr/bin/env python3
"""Fresh finite Scope A coverage, then a separate fail-closed readiness assessment.

External A/B witnesses are not an environment policy or future-success mask.
Readiness is limited to nine named cells, never training authorization, Scope B
coverage, strict Markov completeness, or a random-policy throughput guarantee.
Only new stage6b1-readiness-* directories directly under outputs may be written.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from boulder_v1.pretraining import PPO_CONTRACT, TRAINING_SCOPES, make_scoped_env, scope_cases
from scripts.compare_strategies import ROUTES
from scripts.validate_pretraining_contract import contract_report
from scripts.validate_transfers import _move_summary
from scripts.validate_whole_body import _evidence_value, _finite_evidence, _model_hash

THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
STRONG = "typical_g850_f0.01_r0.05"
EVIDENCE_HELPERS = ("validate_transfers.py", "validate_whole_body.py", "validate_transition.py",
                    "transfer_motion_audit.py")
PRODUCERS = {
    "coverage": ("validate_scope_readiness.py", "compare_strategies.py",
                 "validate_pretraining_contract.py", *EVIDENCE_HELPERS),
    "mixed": ("benchmark_mixed_rollouts.py", *EVIDENCE_HELPERS),
    "observation": ("audit_observation_reference.py",),
    "modes": ("benchmark_rollouts.py",),
    "preservation": ("validate_ascent.py", "validate_morphology_envelope.py", *EVIDENCE_HELPERS),
}


def source_hashes():
    paths = [*ROOT.joinpath("src").rglob("*.py"), *ROOT.joinpath("scripts").glob("*.py"),
             ROOT / "tests/test_scope_readiness.py"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_evidence_value(value), stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def scope_metadata():
    # Walk immutable mappings without dataclasses.asdict's MappingProxy deepcopy.
    return {"scope_epoch": "stage6b1-schema2-finite-A", "ppo_contract": dict(PPO_CONTRACT),
            "scopes": {key: {"definition_ready": scope.training_ready,
                                "profiles": {k: p.to_dict() for k, p in scope.profiles.items()},
                                "tasks": {k: asdict(t) for k, t in scope.tasks.items()},
                                "cases": [c.name for c in scope_cases(key)],
                                "evidence": scope.evidence}
                       for key, scope in TRAINING_SCOPES.items()}}


def native_episode(profile_key, task_key, route, seed=17):
    """Delegate stock calls exactly once; never adopt scratch state or clear forces."""
    import mujoco
    import numpy as np
    from boulder_v1 import foot_transfer, rl_env, transfer_feasibility
    from boulder_v1.execution import execution_scope
    from boulder_v1.grasp import GraspManager
    from boulder_v1.contact_geometry import ContactMode
    from boulder_v1.static_state import _integration_state

    started = time.perf_counter()
    env = make_scoped_env(profile_key, task_key, max_actions=12, max_time_s=120., record_samples=False)
    base = env.unwrapped
    model_hash = _model_hash(base.model)
    hashes = source_hashes()
    steps = updates = 0
    interval_valid = True
    digest = hashlib.sha256()
    actions, calls, support_failures = [], [], []
    peaks = {l.value: {"load_N": 0., "effective_utilization": 0.} for l in base.limbs if l.is_hand}
    original_step, original_complete = mujoco.mj_step, GraspManager.completed_native_step
    execute, choose, foot_motion = rl_env.execute_transfer, rl_env.choose_hand_reference, rl_env.foot_motion
    estimate = foot_transfer.estimate_support_torques
    solve_source = transfer_feasibility.solve_contact_pose
    source, source_fatigue, source_valid, error = None, {}, False, None
    session = None

    def safe_channels():
        return bool(not base.data.qfrc_applied.any() and not base.data.xfrc_applied.any()
                    and not base.data.qfrc_actuator[:6].any() and not any(w.number for w in base.data.warning))

    def native_step(model, data, *args, **kwargs):
        nonlocal steps, interval_valid
        interval_valid = interval_valid and model is base.model and data is base.data and safe_channels()
        original_step(model, data, *args, **kwargs)
        steps += 1
        # Same digest protocol as the historical mode-equivalence benchmark.
        digest.update(_integration_state(model, data).tobytes())
        digest.update(data.efc_force.tobytes())

    def completed(manager, before, *, applied_data):
        nonlocal updates, interval_valid
        prior = manager.fatigue_snapshot()
        original_complete(manager, before, applied_data=applied_data)
        updates += 1
        current = manager.fatigue_snapshot()
        digest.update(np.asarray([s.stamina for s in current.values()]).tobytes())
        interval_valid = interval_valid and (manager is base.manager and applied_data is base.data
            and manager.model is base.model and manager.data is base.data and manager.profile is base.profile
            and manager.mode == ContactMode.PHYSICAL and updates == steps and safe_channels())
        attachments = manager.active_attachments()
        interval_valid = interval_valid and all(
            bool(applied_data.eq_active[a.eq_id]) and base.model.eq_type[a.eq_id] == mujoco.mjtEq.mjEQ_CONNECT
            for a in attachments.values())
        for limb, state in current.items():
            interval_valid = interval_valid and (state.step_count == updates
                and state.step_count - prior[limb].step_count == 1
                and state.interval_start_time == before and state.time == float(applied_data.time)
                and state.dt == .002 and abs(state.time - before - .002) < 1e-12
                and state.force_epoch == ("applied_preintegration_solve" if state.attached else "detached_recovery"))
            if state.attached:
                peak = peaks[limb.value]
                peak["load_N"] = max(peak["load_N"], state.load)
                utilization = state.load / state.effective_capacity if state.effective_capacity else None
                peak["effective_utilization"] = (max(peak["effective_utilization"], utilization)
                    if peak["effective_utilization"] is not None and utilization is not None else None)

    def selection(function, kind, *args, **kwargs):
        before = _integration_state(base.model, base.data).copy()
        fatigue, reference, count = dict(base.manager.fatigue_snapshot()), base.reference, steps
        if args[0] is not base.model or args[1] is not base.data:
            raise AssertionError("Reference selection received an unowned native session")
        if kind == "hand" and (args[4] is not reference or args[5] is not base.manager):
            raise AssertionError("Hand selection received a replacement source reference/manager")
        result = function(*args, **kwargs)
        pure = bool(steps == count and np.array_equal(before, _integration_state(base.model, base.data))
                    and fatigue == base.manager.fatigue_snapshot() and base.reference is reference)
        calls.append({"kind": kind, "pure_source_query": pure, "native_steps": steps - count})
        if not pure:
            raise AssertionError("Scratch reference selection adopted state or advanced native dynamics")
        return result

    def transfer(model, data, scene, profile, reference, manager, request, **kwargs):
        if (model is not base.model or data is not base.data or manager is not base.manager
                or profile is not base.profile or scene is not base.scene or reference is not base.reference
                or dict(request.source_contacts) != manager.contact_configuration()):
            raise AssertionError("Executor did not receive the exact current native reference/session")
        incoming = _integration_state(model, data).copy()
        result = execute(model, data, scene, profile, reference, manager, request, **kwargs)
        calls.append({"kind": "execute", "current_reference_identity": True,
                      "initial_integration_exact": bool(np.array_equal(incoming, result["initial_integration_state"])),
                      "final_integration_exact": bool(np.array_equal(
                          _integration_state(model, data), result["final_integration_state"]))})
        return result

    def source_solve(model, scene, profile, qpos, contacts, **kwargs):
        if dict(contacts) == base.manager.contact_configuration():
            source_copy = bool(model is base.model and scene is base.scene and profile is base.profile
                and not np.shares_memory(qpos, base.data.qpos) and np.array_equal(qpos, base.data.qpos)
                and kwargs == base.manager._capacity_kwargs(contacts))
            calls.append({"kind": "source_assessment", "private_source_qpos_and_current_capacity": source_copy,
                          "grip_capacities": kwargs.get("grip_capacities", {})})
            if not source_copy:
                raise AssertionError("Source assessment did not use private current qpos/current capacity")
        return solve_source(model, scene, profile, qpos, contacts, **kwargs)

    def support(*args, **kwargs):
        try:
            return estimate(*args, **kwargs)
        except ValueError as failure:
            # Read the ORIGINAL failed estimator, never rerun with enlarged capacity.
            tb = failure.__traceback__
            while tb is not None:
                values = tb.tb_frame.f_locals
                if tb.tb_frame.f_code is estimate.__code__ and "remaining-hand capacity" in str(failure):
                    limb = values["limb"]
                    snapshot = base.manager.contact_snapshot()
                    support_failures.append({"reason": str(failure), "limb": limb.value,
                        "native_time_s": float(base.data.time),
                        "estimated_demand_N": float(np.linalg.norm(values["vector"])),
                        "remaining_capacity_N": float(kwargs["grip_capacities"][limb]),
                        "current_native_hands": snapshot.hands,
                        "current_fatigue": dict(base.manager.fatigue_snapshot()),
                        "all_native_hands_valid_under_capacity": all(
                            h.active and h.valid and h.capacity is not None and h.load <= h.capacity
                            for h in snapshot.hands.values()),
                        "demand_is_estimator_not_native_reaction": True})
                tb = tb.tb_next
            raise

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(mujoco, "mj_step", native_step))
            stack.enter_context(patch.object(GraspManager, "completed_native_step", completed))
            stack.enter_context(patch.object(rl_env, "choose_hand_reference",
                                           lambda *a, **k: selection(choose, "hand", *a, **k)))
            stack.enter_context(patch.object(rl_env, "foot_motion",
                                           lambda *a, **k: selection(foot_motion, "foot", *a, **k)))
            stack.enter_context(patch.object(rl_env, "execute_transfer", transfer))
            stack.enter_context(patch.object(foot_transfer, "estimate_support_torques", support))
            stack.enter_context(patch.object(transfer_feasibility, "solve_contact_pose", source_solve))
            observation, source = env.reset(seed=seed)
            session = (base.model, base.data, base.manager)
            source_fatigue = dict(base.manager.fatigue_snapshot())
            source_valid = bool(base.initial_static["success"] and source["readiness"]["ready"]
                and source["observation_schema_version"] == 2 and steps == updates == 1000
                and all(s.step_count == 1000 and 0 <= s.stamina < 1 for s in source_fatigue.values())
                and env.observation_space.contains(observation) and observation["observation_valid"][0] == 1)
            previous_state = _integration_state(base.model, base.data).copy()
            previous_reference = base.reference
            previous_fatigue = source_fatigue
            for decision, (limb, target) in enumerate(ROUTES[route], 1):
                before = _integration_state(base.model, base.data).copy()
                fatigue_before, reference, count, call_count = dict(base.manager.fatigue_snapshot()), base.reference, steps, len(calls)
                with execution_scope("training", base.model):
                    mask, queried = env.action_masks(), base._observation()
                    base._info("QUERY", "Read-only source query", 0.)
                query_pure = bool(np.array_equal(before, _integration_state(base.model, base.data))
                    and fatigue_before == base.manager.fatigue_snapshot() and reference is base.reference and count == steps
                    and np.array_equal(mask, queried["action_mask"]))
                action = int(env.action_index(limb, target))
                action_started = time.perf_counter()
                observation, reward, terminated, truncated, info = env.step(action)
                after, move = _integration_state(base.model, base.data), base.last_transfer
                fatigue_after, action_steps = dict(base.manager.fatigue_snapshot()), steps - count
                actual = info["native_state"]
                pelvis_z = base._pelvis_z()
                goal_checks = {"own_upper_hands": all(actual.contact_configuration.get(l) in holds
                                  for l, holds in rl_env.UPPER_HAND_TARGETS.items()),
                               "changed_upper_foot": any(actual.contact_configuration.get(l) in rl_env.UPPER_STEP_TARGETS
                                  for l in base.limbs if l.is_foot),
                               "actual_pelvis_rise_70mm": pelvis_z >= base._initial_z + .07,
                               "sustained_readiness": bool(info["readiness"]["ready"]),
                               "contacts_match_current_reference": actual.contact_configuration == dict(base.reference.contact_intent),
                               "native_contacts_valid": all(h.active and h.valid for h in actual.hand_states.values())
                                  and all(f.supporting and not f.slipping for f in actual.foot_states.values())}
                checks = {
                    "structurally_admitted_including_failed_witness": bool(mask[action]),
                    "queries_observational": query_pure,
                    "previous_endpoint_exact": bool(np.array_equal(before, previous_state)
                        and fatigue_before == previous_fatigue and reference is previous_reference),
                    "same_owned_session": all(a is b for a, b in zip(session, (base.model, base.data, base.manager))),
                    "native_continuity": bool(move is not None and action_steps > 0
                        and np.array_equal(before, move["initial_integration_state"])
                        and np.array_equal(after, move["final_integration_state"]) and move["steps"] == action_steps
                        and actual == move["final_state"]),
                    "reference_identity": base.reference is (move["final_reference"] if info["transfer_success"] else reference),
                    "stock_execute_called_once": sum(c["kind"] == "execute" for c in calls[call_count:]) == 1,
                    "source_selection_pure": all(c.get("pure_source_query", True) for c in calls[call_count:]),
                    "fatigue_clock_count": abs(info["action_duration_s"] - action_steps * .002) < 1e-8
                        and all(s.step_count - fatigue_before[l].step_count == action_steps for l, s in fatigue_after.items()),
                    "schema2_finite_no_future_labels": bool(info["observation_schema_version"] == 2
                        and env.observation_space.contains(observation) and observation["observation_valid"][0] == 1
                        and info["observation_valid"] and all(np.isfinite(v).all() for v in observation.values())
                        and observation["control_reference"].shape == (32,) and observation["warmstart"].shape == (31,)
                        and not any("future" in k.lower() or "success" in k.lower() for k in observation)),
                    "reward_exact": math.isfinite(reward) and reward == sum(info["reward_terms"].values()),
                    "scope_flags_only": terminated == (info["native_terminated"] or info["scope_budget_terminal"])
                        and truncated == (info["native_truncated"] and not info["scope_budget_terminal"]),
                    "goal_matches_actual_measurements": bool(info["goal_reached"]) == bool(
                        info["transfer_success"] and not info["physical_failure"] and all(goal_checks.values())),
                    "safe_native_channels": safe_channels(),
                }
                summary = _move_summary(move) if move is not None else None
                if summary is not None:
                    summary.update({k: move[k] for k in ("diagnostics", "max_reach_error_m", "terminal_observation",
                        "initial_state", "final_state", "initial_integration_state", "final_integration_state",
                        "capture_events", "release_events", "grip_releases", "whole_body") if k in move})
                actions.append(_evidence_value({"decision": decision, "action": f"{limb.value}:{target}",
                    "integer_action": action, "limb": limb.value, "target": target, "checks": checks,
                    "native_steps": action_steps, "wall_time_s": time.perf_counter() - action_started,
                    "reward": reward, "terminated": terminated, "truncated": truncated, "info": info,
                    "goal_measurements": goal_checks, "initial_fatigue": fatigue_before, "final_fatigue": fatigue_after,
                    "actual_pelvis_z_m": pelvis_z, "actual_pelvis_rise_m": pelvis_z - base._initial_z,
                    "candidate_selection": base.last_selection, "move": summary,
                    "capture_events": base.manager.capture_events, "release_events": base.manager.releases}))
                print(f"[ACTION] {profile_key}/{task_key} external-{route} {decision} {limb.value}:{target}: "
                      f"{info['status']}; native_steps={action_steps}; checks={all(checks.values())}", flush=True)
                previous_state, previous_fatigue, previous_reference = after.copy(), fatigue_after, base.reference
                if terminated or truncated or not info["transfer_success"]:
                    break
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
    finally:
        env.close()
    final_fatigue = dict(base.manager.fatigue_snapshot()) if base.manager is not None else {}
    no_foot_eq = not any("foot" in base.model.equality(i).name.lower() for i in range(base.model.neq))
    last = actions[-1]["info"] if actions else {}
    goal = bool(last.get("goal_reached"))
    support_abort = bool(last.get("status") == "CONTROL_FAILURE" and support_failures
                         and not base.manager.releases
                         and all(f["all_native_hands_valid_under_capacity"]
                                 and f["estimated_demand_N"] > f["remaining_capacity_N"] for f in support_failures))
    result = {"kind": "FRESH_NATIVE_SCOPE_A_WITNESS", "profile_key": profile_key, "task_key": task_key,
        "scope_case": f"{profile_key}/{task_key}", "external_route": route, "seed": seed,
        "profile": base.profile.to_dict(), "task": asdict(env.case.task), "metadata": scope_metadata(),
        "source_hashes": hashes, "source_hashes_stable_during_run": source_hashes() == hashes,
        "source_valid": source_valid, "source_info": source, "source_static": getattr(base, "initial_static", None),
        "source_fatigue": source_fatigue, "final_fatigue": final_fatigue,
        "fixture_inputs": base.fixture_inputs, "execution_mode": base.execution_mode, "timestep_s": base.timestep,
        "fatigue_enabled": base.fatigue_enabled, "max_actions": base.max_actions, "max_time_s": base.max_time_s,
        "native_steps_including_source": steps, "fatigue_updates": updates, "native_time_s": float(base.data.time),
        "native_trajectory_sha256": digest.hexdigest(), "peak_applied_interval_hands": peaks,
        "force_epoch_contract": "Applied preintegration solve load, post-interval stamina/capacity; never endpoint-estimator load",
        "compiled_model_sha256_before": model_hash, "compiled_model_sha256_after": _model_hash(base.model),
        "no_foot_equalities": no_foot_eq, "stock_calls": calls, "support_admission_failures": support_failures,
        "actual_grip_guard_releases": base.manager.releases if base.manager is not None else [],
        "goal_reached": goal, "status": last.get("status", "ERROR"), "reason": last.get("reason", error),
        "failure_class": "CONTROL_FAILURE_SUPPORT_ADMISSION_NOT_NATIVE_RUPTURE" if support_abort else
                         None if goal else last.get("status", "ERROR"),
        "global_infeasibility_claim": False, "training_authorized": False, "training_started": False,
        "wall_time_s": time.perf_counter() - started, "error": error, "actions": actions,
        "diagnostic_limits": "Training NativeStats does not collect detailed tracking error; null is unavailable, not zero",
        "evidence_valid": bool(error is None and source_valid and actions and interval_valid and no_foot_eq
            and safe_channels() and steps == updates and all(s.step_count == steps for s in final_fatigue.values())
            and model_hash == _model_hash(base.model) and source_hashes() == hashes
            and all(all(a["checks"].values()) for a in actions))}
    result["evidence_valid"] = result["evidence_valid"] and _finite_evidence(result)
    return _evidence_value(result)


def analyze_coverage(records):
    expected = {(c.profile.name, c.task_name, r) for c in scope_cases() for r in ROUTES}
    keys = [(r.get("profile_key"), r.get("task_key"), r.get("external_route")) for r in records]
    valid = bool(len(records) == 18 and len(set(keys)) == 18 and set(keys) == expected
                 and all(r.get("kind") == "FRESH_NATIVE_SCOPE_A_WITNESS" and r.get("source_valid")
                         and r.get("evidence_valid") and r.get("native_steps_including_source", 0) > 1000
                         and r.get("source_hashes_stable_during_run") for r in records))
    cells = {c.name: {"goal_routes": [r["external_route"] for r in records if r.get("scope_case") == c.name
                                        and r.get("evidence_valid") and r.get("goal_reached")],
                       "witnesses": sum(r.get("scope_case") == c.name for r in records)} for c in scope_cases()}
    goals = sum(bool(r.get("evidence_valid") and r.get("goal_reached")) for r in records)
    return {"native_bank_complete": valid, "native_episode_count": len(records), "native_goal_count": goals,
            "observed_fresh_14_goals": valid and goals == 14, "cells": cells,
            "all_nine_cells_have_goal": valid and all(c["goal_routes"] for c in cells.values()),
            "expected_B0_goal_count_comparison_only": 14,
            "training_ready": False, "training_authorized": False, "training_started": False}


def matching_sources(saved, current, producers, *, historical_modes=False):
    required = {p for p in current if p.startswith("src/")}
    if not producers or not all(isinstance(current.get(p), str) and bool(current[p]) for p in (
            "src/boulder_v1/rl_env.py", "src/boulder_v1/pretraining.py")):
        return False
    if historical_modes:
        if not isinstance(saved.get("src/boulder_v1/rl_env.py"), str) or not saved["src/boulder_v1/rl_env.py"]:
            return False
        required.discard("src/boulder_v1/rl_env.py")
        if "src/boulder_v1/pretraining.py" not in saved:
            required.discard("src/boulder_v1/pretraining.py")
    required.update("scripts/" + name for name in producers)
    return all(isinstance(current.get(p), str) and bool(current[p]) and saved.get(p) == current[p]
               for p in required)


def assess(coverage, mixed, observation, modes, preservation, morphology, *, current_hashes,
           regressions_passed=False):
    """Readouts and explicit owner attestation, not a hidden test runner."""
    records = coverage.get("records", [])
    bank = analyze_coverage(records)
    coverage_current = matching_sources(coverage.get("source_hashes", {}), current_hashes, PRODUCERS["coverage"])
    coverage_current = coverage_current and all(matching_sources(
        r.get("source_hashes", {}), current_hashes, PRODUCERS["coverage"]) for r in records)
    groups = mixed.get("groups", [])
    mixed_valid = bool(mixed.get("accepted") and mixed.get("complete") and mixed.get("source_hashes_stable")
        and matching_sources(mixed.get("source_hashes", {}), current_hashes, PRODUCERS["mixed"])
        and len(groups) == 2 and {g.get("workers") for g in groups} == {1, 4})
    episode_count = decision_count = 0
    group_readouts = []
    for group in groups:
        episodes = [r for w in group.get("worker_results", []) for r in w.get("results", [])]
        decisions = sum(len(r.get("actions", [])) for r in episodes)
        episode_count += len(episodes)
        decision_count += decisions
        mixed_valid = mixed_valid and bool(group.get("accepted") and group.get("complete")
            and group.get("independent_pids") and len(episodes) == 12 * group.get("workers", 0)
            and group.get("episodes") == len(episodes) and group.get("decisions") == decisions
            and all(r.get("evidence_valid") and r.get("expected_outcome_verified")
                    and r.get("source_hashes_stable") for r in episodes))
        group_readouts.append({k: v for k, v in group.items() if k != "worker_results"})
    mixed_valid = mixed_valid and episode_count == 60 and decision_count == 480
    alias = observation.get("reference_alias", {})
    alias_valid = bool(observation.get("source_hashes_stable_during_run") is True
        and matching_sources(observation.get("source_hashes", {}), current_hashes, PRODUCERS["observation"])
        and observation.get("observation_schema_version") == 2
        and observation.get("strict_markov_completeness_claimed") is False
        and observation.get("schema", {}).get("control_reference", {}).get("shape") == [32]
        and observation.get("schema", {}).get("warmstart", {}).get("shape") == [31]
        and all(alias.get(k) is True for k in ("old_observation_exact_alias", "physical_info_exactly_equal",
            "alternate_static_admitted", "live_native_model_and_fatigue_unchanged", "fixed_contact_targets_unchanged"))
        and alias.get("native_integration_steps") == 0 and alias.get("largest_torque_delta_Nm", 0.) > .01
        and alias.get("control_reference_max_delta", 0.) > 0.)
    profiles = modes.get("profiles", [])
    trajectories = {p.get("native_trajectory_sha256") for p in profiles}
    current_trajectory = next((r.get("native_trajectory_sha256") for r in records if
        r.get("profile_key") == STRONG and r.get("task_key") == "symmetric" and r.get("external_route") == "A"), None)
    mode_valid = bool(modes.get("accepted") and modes.get("trajectory_equivalence") and modes.get("source_hashes_stable")
        and matching_sources(modes.get("source_hashes", {}), current_hashes, PRODUCERS["modes"], historical_modes=True)
        and len(profiles) == 3 and {(p.get("mode"), p.get("ledger")) for p in profiles}
            == {("audited", True), ("audited", False), ("training", False)}
        and all(p.get("accepted") for p in profiles) and None not in trajectories and len(trajectories) == 1
        and bool(current_trajectory) and current_trajectory in trajectories
        and bank["native_bank_complete"] and coverage_current and coverage.get("source_hashes_stable_during_run")
        and alias_valid)
    contract = contract_report()
    specified = {"discount_contract": "ordinary_per_action", "gamma": .99, "gae_lambda": .95,
        "duration_aware": False, "intrinsic_budget_terminal": True, "terminal_bootstrap": 0.,
        "nonterminal_rollout_bootstrap": True, "external_truncation_bootstrap": True,
        "reward_unchanged": True, "max_actions": 12, "max_time_s": 120., "timestep_s": .002,
        "training_authorized": False, "training_started": False}
    registry_valid = bool(dict(PPO_CONTRACT) == specified and contract["ppo_contract"] == specified
        and scope_metadata() == coverage.get("metadata")
        and len(scope_cases()) == 9 and TRAINING_SCOPES["B"].training_ready is False)
    provenance = preservation.get("provenance", {})
    modules = provenance.get("modules", {})
    preservation_hashes = {"src/boulder_v1/" + name.removeprefix("boulder_v1.") + ".py": item.get("sha256")
                            for name, item in modules.items()}
    preservation_hashes["scripts/validate_ascent.py"] = provenance.get("validator_sha256")
    preservation_hashes.update({"scripts/" + name: provenance.get("audit_dependencies", {}).get(name)
                                for name in PRODUCERS["preservation"][1:]})
    preservation_current = matching_sources(preservation_hashes, current_hashes, PRODUCERS["preservation"])
    preservation_is_historical = bool(modules and provenance.get("validator_sha256")
                                     and provenance.get("audit_dependencies") and not preservation_current)
    preservation_passed = bool(preservation.get("passed") and preservation.get("authority_acceptance")
        and preservation.get("negative_acceptance") and preservation.get("source_hashes_stable_during_run")
        and preservation.get("suite") == "all" and preservation.get("native_episode_count") == 14
        and len(preservation.get("runs", [])) == 14 and not preservation.get("errors")
        and all(r.get("accepted") for r in preservation.get("runs", []))
        and preservation_current)
    gates = {"NativeBankEvery9CellsHasGoal": bool(bank["all_nine_cells_have_goal"] and coverage_current
                                               and coverage.get("source_hashes_stable_during_run")),
             "MixedAll60Accepted480Decisions": bool(mixed_valid), "OrdinaryPPOContractAndRegistry": registry_valid,
             "ObservationAliasMitigatedSchema2": alias_valid, "ModeEquivalenceNativeSHA": mode_valid,
              "Stage53Preservation": preservation_passed,
             "ContractTestsOwnerAttested": bool(regressions_passed), "FinalGate_FullCase": bool(regressions_passed)}
    return {"stage": "6B1", "suite": "readiness", "metadata": scope_metadata(), "gates": gates,
        "training_ready": all(gates.values()), "training_authorized": False, "training_started": False,
        "scopes": {"A": {"training_ready": all(gates.values()), "cases": list(bank["cells"]),
                          "scope": "Only the exact finite grip/endurance/quality bank at baseline geometry"},
                   "B": {"training_ready": False, "exploratory": True, "evidence": TRAINING_SCOPES["B"].evidence}},
        "blockers": [name for name, passed in gates.items() if not passed], "coverage": bank,
        "mixed_readout": {"episodes": episode_count, "decisions": decision_count, "groups": group_readouts,
            "cost_scope": "Exact six-script mixture including source, WAIT and zero-time rejected decisions; not arbitrary random-policy or PPO cost",
            "suggestion": "Pipeline smoke 128-256 macro decisions; 1024 follow-up within measured-mix to goal-heavy envelopes; no learner cost included"},
        "mode_equivalence_readout": {"native_trajectory_sha256": sorted(t for t in trajectories if t),
            "fresh_schema2_native_trajectory_sha256": current_trajectory,
            "historical_observation_context": "B0 modes accepted only with current physical source hashes, fresh native SHA equality and schema2 alias mitigation"},
        "preservation_readout": {"passed": preservation_passed, "historical_not_new_run": preservation_is_historical,
            "provenance_current": preservation_current,
            "source_hashes_stable_during_run": preservation.get("source_hashes_stable_during_run"),
            "native_episode_count": preservation.get("native_episode_count"),
            "fresh_full_cli_required": not preservation_passed},
        "owner_attestation": {"regressions_passed": bool(regressions_passed),
            "meaning": "Explicit owner attestation of full regressions including contract tests; this command runs no tests"},
        "scope_B_diagnostics": {"training_ready": False, "global_infeasibility_claim": False,
            "native_physics_and_controller_sources_current": morphology.get("native_physics_and_controller_sources_current"),
            "parity_scope": morphology.get("parity_scope"), "stage53_native": morphology.get("stage53_native"),
            "runs": [{k: r[k] for k in ("name", "status", "goal_reached", "source_valid", "same_humanoid_mechanics", "actions")
                      if k in r} for r in morphology.get("runs", [])]},
        "strict_markov_completeness_claimed": False, "global_feasibility_claim": False}


def collect_episode(profile_key, task_key, route, seed, output, hashes):
    if source_hashes() != hashes:
        raise RuntimeError("Frozen sources changed before episode construction")
    destination = Path(output) / f"{profile_key}_{task_key}_{route}"
    destination.mkdir()
    # Keep any native warning log out of the original worktree/archive directories.
    os.chdir(destination)
    record = native_episode(profile_key, task_key, route, seed)
    write_json(destination / "episode.json", record)
    return record | {"evidence_json": str((destination / "episode.json").relative_to(ROOT)),
                     "evidence_sha256": hashlib.sha256((destination / "episode.json").read_bytes()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("coverage", "readiness", "all"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coverage-report", type=Path, help="Existing fresh coverage report for --suite readiness")
    parser.add_argument("--mixed-report", type=Path, default=ROOT / "outputs/stage6b1-mixed/report.json")
    parser.add_argument("--observation-report", type=Path, default=ROOT / "outputs/stage6b1-observation.json")
    parser.add_argument("--mode-equivalence-report", type=Path, default=ROOT / "outputs/stage6b0-throughput/report.json")
    parser.add_argument("--preservation-report", type=Path)
    parser.add_argument("--morphology-report", type=Path, default=ROOT / "outputs/stage6b1-morphology/diagnostic_summary.json")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--regressions-passed", action="store_true", help="Owner full-regression/contract-test attestation, NOT a test runner")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (output.exists() or args.output.is_symlink() or output.parent != ROOT / "outputs"
            or not output.parent.is_dir() or not output.name.startswith("stage6b1-readiness-")):
        parser.error("Use a NEW stage6b1-readiness-* directory directly under this worktree's outputs")
    if args.suite == "readiness" and args.coverage_report is None:
        parser.error("--suite readiness requires --coverage-report; historical B0 is not fresh coverage")
    if args.suite != "readiness" and args.coverage_report is not None:
        parser.error("--coverage-report is only valid with --suite readiness")
    output.mkdir()
    hashes = source_hashes()
    write_json(output / "run_inputs.json", {"suite": args.suite, "metadata": scope_metadata(), "source_hashes": hashes,
        "seed": args.seed, "workers": args.workers, "requested_native_episodes": 0 if args.suite == "readiness" else 18,
        "external_routes": ROUTES, "factory": "boulder_v1.pretraining.make_scoped_env",
        "execution_mode": "training", "timestep_s": .002, "fatigue_enabled": True,
        "max_actions": 12, "max_time_s": 120., "training_authorized": False, "training_started": False})
    if args.suite in ("coverage", "all"):
        for name in THREAD_LIMITS:
            os.environ[name] = "1"
        records, errors = [], []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            jobs = [pool.submit(collect_episode, case.profile.name, case.task_name, route, args.seed, str(output), hashes)
                    for case in scope_cases() for route in ROUTES]
            for future in as_completed(jobs):
                try:
                    records.append(future.result())
                except Exception as failure:
                    errors.append(f"{type(failure).__name__}: {failure}")
                write_json(output / f"progress-{len(records) + len(errors):02d}.json", {
                    **analyze_coverage(records), "errors": errors,
                    "completed_cases": [{k: r[k] for k in ("scope_case", "external_route", "status", "goal_reached", "evidence_valid")}
                                        for r in records]})
                print(f"[COVERAGE] {len(records) + len(errors)}/18; goals="
                      f"{sum(r['goal_reached'] for r in records)}; errors={len(errors)}", flush=True)
        records.sort(key=lambda r: (r["profile_key"], r["task_key"], r["external_route"]))
        coverage = {"stage": "6B1", "suite": "coverage", "metadata": scope_metadata(), "source_hashes": hashes,
            "source_hashes_stable_during_run": source_hashes() == hashes, "records": records, "errors": errors,
            **analyze_coverage(records)}
        write_json(output / "coverage.json", coverage)
    else:
        coverage = json.loads(args.coverage_report.read_text())
        # Re-read the per-episode bank and verify its bytes, not just a summary boolean.
        verified = []
        for item in coverage.get("records", []):
            path = ROOT / item["evidence_json"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["evidence_sha256"]:
                parser.error(f"Coverage episode digest changed: {path}")
            verified.append(json.loads(path.read_text()) | {k: item[k] for k in ("evidence_json", "evidence_sha256")})
        coverage["records"] = verified
    if args.suite == "coverage":
        write_json(output / "report.json", coverage)
        return 0 if coverage["all_nine_cells_have_goal"] and coverage["source_hashes_stable_during_run"] else 1
    fresh_preservation = ROOT / "outputs/stage6b1-ascent-preservation/report.json"
    preservation_path = args.preservation_report or (fresh_preservation if fresh_preservation.is_file()
        else ROOT / "outputs/stage6b0-ascent-preservation/report.json")
    paths = {"mixed": args.mixed_report, "observation": args.observation_report, "modes": args.mode_equivalence_report,
             "preservation": preservation_path, "morphology": args.morphology_report}
    inputs, evidence = {}, {}
    for key, path in paths.items():
        if path.is_file():
            raw = path.read_bytes()
            evidence[key] = json.loads(raw)
            inputs[key] = {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}
        else:
            evidence[key], inputs[key] = {}, {"path": str(path.resolve()), "missing": True}
    result = assess(coverage, **evidence, current_hashes=hashes, regressions_passed=args.regressions_passed)
    result.update(inputs=inputs, source_hashes=hashes, source_hashes_stable_during_run=source_hashes() == hashes)
    if not result["source_hashes_stable_during_run"]:
        result["training_ready"] = result["scopes"]["A"]["training_ready"] = False
        result["blockers"].append("SourcesChangedDuringAssessment")
    write_json(output / "report.json", result)
    print(json.dumps({"output": str(output), "scope_A_training_ready": result["scopes"]["A"]["training_ready"],
                      "scope_B_training_ready": False, "training_authorized": False, "blockers": result["blockers"]}), flush=True)
    return 0 if result["training_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
