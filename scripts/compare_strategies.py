#!/usr/bin/env python3
"""Bounded Stage6B0 native strategy study, not training or a feasibility oracle.

Scalar profiles + a perfectly mirrored task remain equivalent under A/B mirror
exchange. Quality-only asymmetric tasks can expose actual capacity/fatigue effects.
Native reward, goal outcomes and stamina diagnostics are reported separately;
there is no new reward, replay, force injection or route-dependent task parameter.
Run --plan first. Native execution requires a matching freeze manifest from the
main owner, and BoulderEnv's task keyword integration. No interval ledger is saved.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from boulder_v1.rl_fixture import TASKS, TaskConfig
from boulder_v1.schema import ClimberProfile, Limb
from scripts.validate_transfers import _move_summary
from scripts.validate_whole_body import _evidence_value, _finite_evidence, _model_hash

HANDS = (Limb.LEFT_HAND, Limb.RIGHT_HAND)
ROUTES = {
    "A": ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_FOOT, "foot_target"),
          (Limb.LEFT_HAND, "left_reach_target")),
    "B": ((Limb.LEFT_HAND, "left_reach_target"), (Limb.RIGHT_FOOT, "right_foot_target"),
          (Limb.RIGHT_HAND, "reach_target")),
}
SYMMETRY_SCOPE = ("Scalar grip/fatigue/recovery profiles and bilateral morphology changes "
                  "on a perfectly mirrored task remain A/B-equivalent, with hand roles swapped. "
                  "Numerical differences are not a meaningful strategy preference.")


def study_profiles(*, matrix=False, grip=None, fatigue_rate=None, recovery_rate=None, morphology=None):
    """Small declared bank by default; full 36-profile grid only when requested."""
    if matrix:
        parameters = product((grip,) if grip is not None else (425., 850.),
                             (fatigue_rate,) if fatigue_rate is not None else (.01, .05, .2),
                             (recovery_rate,) if recovery_rate is not None else (.02, .1),
                             (morphology,) if morphology is not None else ("typical", "longer", "shorter"))
    elif any(v is not None for v in (grip, fatigue_rate, recovery_rate, morphology)):
        parameters = ((850. if grip is None else grip,
                       .01 if fatigue_rate is None else fatigue_rate,
                       .05 if recovery_rate is None else recovery_rate,
                       "typical" if morphology is None else morphology),)
    else:
        parameters = ((850., .01, .05, "typical"), (425., .05, .02, "typical"),
                      (425., .05, .1, "typical"))
    result = {}
    base = ClimberProfile("baseline")
    for capacity, fatigue, recovery, shape in parameters:
        scale = {"typical": 1., "longer": 1.05, "shorter": .95}[shape]
        name = f"{shape}_g{capacity:g}_f{fatigue:g}_r{recovery:g}"
        result[name] = replace(base, name=name, grip_capacity=capacity, grip_fatigue_rate=fatigue,
                               grip_recovery_rate=recovery,
                               upper_arm_length=base.upper_arm_length * scale,
                               forearm_length=base.forearm_length * scale,
                               thigh_length=base.thigh_length * scale, shin_length=base.shin_length * scale)
    return result


def study_tasks(poor_quality=.3):
    TaskConfig(poor_quality, 1.)  # Validate before any native construction.
    return {"symmetric": TASKS["symmetric"],
            "left_grip_easy": TaskConfig(1., poor_quality),
            "right_grip_easy": TaskConfig(poor_quality, 1.)}


def source_hashes():
    paths = [*sorted((ROOT / "src" / "boulder_v1").glob("*.py")),
             Path(__file__).resolve(),
             *(ROOT / "scripts" / name for name in
               ("validate_transition.py", "validate_transfers.py", "validate_whole_body.py",
                "transfer_motion_audit.py"))]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def run_strategy(profile, task, route, dt):
    """Fresh native episode per witness; aggregate real applied-interval evidence."""
    from boulder_v1.grasp import GraspManager
    from boulder_v1.rl_env import BoulderEnv
    from boulder_v1.static_state import _integration_state

    started = time.perf_counter()
    env = BoulderEnv(profile, task=task, timestep=dt, fatigue_enabled=True,
                      record_samples=False, max_actions=3, execution_mode="training")
    compiled_hash = _model_hash(env.model)
    peaks = {l.value: {"load_N": 0., "effective_utilization": 0.} for l in HANDS}
    counts = {l.value: 0 for l in HANDS}
    interval_valid = True
    complete = GraspManager.completed_native_step

    def aggregate(manager, before, *, applied_data):
        nonlocal interval_valid
        complete(manager, before, applied_data=applied_data)
        snapshot = manager.fatigue_snapshot()
        interval_valid = interval_valid and (manager is env.manager and applied_data is env.data
            and not applied_data.qfrc_applied.any() and not applied_data.xfrc_applied.any()
            and not applied_data.qfrc_actuator[:6].any())
        for limb in HANDS:
            state = snapshot[limb]
            counts[limb.value] += 1
            interval_valid = interval_valid and (state.step_count == counts[limb.value]
                and state.interval_start_time == before and state.time == float(applied_data.time)
                and state.dt == dt and abs(state.time - before - dt) < 1e-12
                and state.force_epoch == ("applied_preintegration_solve" if state.attached else "detached_recovery"))
            if state.attached:
                peaks[limb.value]["load_N"] = max(peaks[limb.value]["load_N"], state.load)
                # Exhaustion is recorded as unavailable, not a fabricated finite peak.
                utilization = state.load / state.effective_capacity if state.effective_capacity else None
                previous = peaks[limb.value]["effective_utilization"]
                peaks[limb.value]["effective_utilization"] = (
                    max(previous, utilization) if previous is not None and utilization is not None else None)

    actions, source_info, source_fatigue = [], None, None
    status, reason, evidence_valid, source_valid = "ERROR", "", False, False
    try:
        with patch.object(GraspManager, "completed_native_step", aggregate):
            try:
                observation, source_info = env.reset(seed=17)
            except Exception as error:
                # A source failure is not a failed climb or a route preference.
                status, reason = "SOURCE_INITIALIZATION_FAILURE", f"{type(error).__name__}: {error}"
            else:
                source_fatigue = env.manager.fatigue_snapshot()
                source_valid = bool(env.initial_static["success"] and interval_valid
                    and all(s.step_count == round(2. / dt) and 0 <= s.stamina < 1.
                            for s in source_fatigue.values())
                    and env.observation_space.contains(observation))
                identity = (env.model, env.data, env.manager)
                evidence_valid = source_valid
                for limb, target in ROUTES[route]:
                    before = _integration_state(env.model, env.data).copy()
                    fatigue_before = env.manager.fatigue_snapshot()
                    reference_before = env.reference
                    action = env.action_index(limb, target)
                    admitted = bool(env.action_masks()[action])
                    observational = (np.array_equal(before, _integration_state(env.model, env.data))
                                     and fatigue_before == env.manager.fatigue_snapshot())
                    action_start = time.perf_counter()
                    observation, reward, terminated, truncated, info = env.step(action)
                    wall = time.perf_counter() - action_start
                    move = env.last_transfer
                    after = _integration_state(env.model, env.data)
                    fatigue_after = env.manager.fatigue_snapshot()
                    steps = next(iter(fatigue_after.values())).step_count - next(iter(fatigue_before.values())).step_count
                    atomic = (steps == 0 and not info["transfer_success"] and not info["physical_failure"]
                              and not terminated and np.array_equal(before, after)
                              and fatigue_before == fatigue_after and env.reference is reference_before)
                    checks = {
                        "structurally_admitted": admitted,
                        "queries_observational": observational,
                        "same_owned_session": all(a is b for a, b in zip(identity, (env.model, env.data, env.manager))),
                        "clock_and_count": abs(info["action_duration_s"] - steps * dt) < 1e-8
                            and all(fatigue_after[l].step_count - fatigue_before[l].step_count == steps for l in HANDS),
                        "native_continuity": (bool(move is not None
                            and np.array_equal(before, move["initial_integration_state"])
                            and np.array_equal(after, move["final_integration_state"])
                            and move["steps"] == steps
                            and (not info["transfer_success"] or env.reference is move["final_reference"])) or atomic),
                        "reward_sum_exact": math.isfinite(reward) and reward == sum(info["reward_terms"].values()),
                        "observation_valid": env.observation_space.contains(observation) and bool(observation["observation_valid"][0]),
                    }
                    evidence_valid = evidence_valid and all(checks.values())
                    status, reason = info["status"], info["reason"]
                    actions.append({"limb": limb.value, "target": target, "reward": reward,
                                    "wall_time_s": wall, "info": info, "terminated": terminated,
                                    "truncated": truncated, "checks": checks,
                                    "initial_fatigue": fatigue_before, "final_fatigue": fatigue_after,
                                    "move": _move_summary(move) if move is not None else None,
                                    "candidate_selection": env.last_selection})
                    if terminated or truncated or not info["transfer_success"]:
                        break
    except Exception as error:
        status, reason, evidence_valid = "ERROR", f"{type(error).__name__}: {error}", False
    finally:
        env.close()

    final_fatigue = env.manager.fatigue_snapshot() if env.manager is not None else {}
    no_foot_eq = not any("foot" in env.model.equality(i).name.lower() for i in range(env.model.neq))
    evidence_valid = bool(evidence_valid and interval_valid and no_foot_eq
        and compiled_hash == _model_hash(env.model) and not any(w.number for w in env.data.warning)
        and all(s.step_count == round(float(env.data.time) / dt) for s in final_fatigue.values()))
    goal = bool(actions and actions[-1]["info"]["goal_reached"])
    result = {"route": route, "profile": profile.to_dict(), "task": asdict(task), "dt_s": dt,
              "source_valid": source_valid, "evidence_valid": evidence_valid, "goal_reached": goal,
              "status": status, "reason": reason, "source_info": source_info, "source_fatigue": source_fatigue,
              "source_static": getattr(env, "initial_static", None),
              "fixture_inputs": env.fixture_inputs, "final_fatigue": final_fatigue,
              "final_contacts": env.manager.contact_configuration() if env.manager is not None else {},
              "native_reward_total": sum(a["reward"] for a in actions),
              "native_reward_terms": {name: sum(a["info"]["reward_terms"].get(name, 0.) for a in actions)
                                      for name in {key for a in actions for key in a["info"]["reward_terms"]}},
              "native_time_s": float(env.data.time), "native_intervals_including_source": counts,
              "peak_applied_interval_hand": peaks, "peak_scope": "Includes native source settling; applied interval load / post-interval capacity",
              "wall_time_s": time.perf_counter() - started, "compiled_model_sha256": compiled_hash,
              "no_foot_equalities": no_foot_eq, "actions": actions, "interval_ledger_recorded": False}
    if not _finite_evidence(result):
        result["evidence_valid"] = False
    return _evidence_value(result)


def compare_pair(a, b, *, reward_tolerance=1e-5, stamina_tolerance=1e-6):
    """No synthetic utility: distinguish native return from diagnostic dominance."""
    if (a["route"] != "A" or b["route"] != "B"
            or any(a[key] != b[key] for key in ("profile", "task", "dt_s"))):
        raise ValueError("Expected independent A/B witnesses with identical profile/task/timestep")
    result = {"profile": a["profile"]["name"], "task": a["task"], "dt_s": a["dt_s"],
              "native_reward_preference": None, "goal_preference": None, "stamina_dominance": None,
              "meaningful_stamina_gap": False, "comparable": False,
              "reward_tolerance": reward_tolerance, "stamina_tolerance": stamina_tolerance,
              "scope": "Stamina is a physical diagnostic, not an added reward; local rejection is not global infeasibility."}
    if not all(r["source_valid"] for r in (a, b)):
        return result | {"outcome": "SOURCE_INITIALIZATION_FAILURE"}
    if not all(r["evidence_valid"] for r in (a, b)):
        return result | {"outcome": "INVALID_EVIDENCE"}
    result["comparable"] = True
    delta = a["native_reward_total"] - b["native_reward_total"]
    result["native_reward_delta_A_minus_B"] = delta
    result["native_reward_preference"] = "A" if delta > reward_tolerance else "B" if delta < -reward_tolerance else None
    result["native_reward_term_deltas_A_minus_B"] = {
        key: a.get("native_reward_terms", {}).get(key, 0.) - b.get("native_reward_terms", {}).get(key, 0.)
        for key in a.get("native_reward_terms", {}).keys() | b.get("native_reward_terms", {}).keys()}
    result["peak_applied_interval_hand"] = {r["route"]: r.get("peak_applied_interval_hand") for r in (a, b)}
    if a["goal_reached"] != b["goal_reached"]:
        return result | {"outcome": "ONE_GOAL_WITNESS", "goal_preference": "A" if a["goal_reached"] else "B"}
    if not a["goal_reached"]:
        return result | {"outcome": "NO_GOAL_WITNESS", "native_reward_preference": None}
    # Sort the pair to avoid assigning a preference merely because LH/RH swap.
    sa = sorted(a["final_fatigue"][l.value]["stamina"] for l in HANDS)
    sb = sorted(b["final_fatigue"][l.value]["stamina"] for l in HANDS)
    differences = [x - y for x, y in zip(sa, sb)]
    dominance = ("A" if min(differences) >= -stamina_tolerance and max(differences) > stamina_tolerance else
                 "B" if max(differences) <= stamina_tolerance and min(differences) < -stamina_tolerance else None)
    return result | {"outcome": "BOTH_GOAL_WITNESSES", "stamina_dominance": dominance,
                     "minimum_stamina_delta_A_minus_B": differences[0],
                     "mean_stamina_delta_A_minus_B": sum(differences) / 2.,
                     "meaningful_stamina_gap": dominance is not None and abs(differences[0]) >= .01,
                     "stamina_gap_scope": "One percentage point in minimum terminal stamina; descriptive, not a reward weight",
                     "mirror_swapped_stamina_equal": all(abs(a["final_fatigue"][l.value]["stamina"]
                         - b["final_fatigue"][r.value]["stamina"]) <= stamina_tolerance
                         for l, r in zip(HANDS, reversed(HANDS)))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print declarations/source hashes; no native episode")
    parser.add_argument("--freeze-manifest", type=Path, help="Main-owner frozen --plan JSON containing source_hashes")
    parser.add_argument("--matrix", action="store_true", help="Explicit full grid, 36 profiles before filtering")
    parser.add_argument("--grip", type=float, choices=(425., 850.))
    parser.add_argument("--fatigue-rate", type=float, choices=(.01, .05, .2))
    parser.add_argument("--recovery-rate", type=float, choices=(.02, .1))
    parser.add_argument("--morphology", choices=("typical", "longer", "shorter"))
    parser.add_argument("--task", choices=tuple(TASKS), action="append")
    parser.add_argument("--poor-quality", type=float, choices=(.15, .3, 1.), default=.3)
    parser.add_argument("--dt", type=float, choices=(.002, .001), default=.002)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    profiles = study_profiles(matrix=args.matrix, grip=args.grip, fatigue_rate=args.fatigue_rate,
                              recovery_rate=args.recovery_rate, morphology=args.morphology)
    tasks = study_tasks(args.poor_quality)
    tasks = {name: tasks[name] for name in dict.fromkeys(args.task or tasks)}
    hashes = source_hashes()
    inputs = {"stage": "6B0", "symmetry_scope": SYMMETRY_SCOPE, "source_hashes": hashes,
              "profiles": {name: p.to_dict() for name, p in profiles.items()},
              "tasks": {name: asdict(t) for name, t in tasks.items()}, "dt_s": args.dt,
              "routes": {name: [(l.value, h) for l, h in route] for name, route in ROUTES.items()},
              "requested_episodes": 2 * len(profiles) * len(tasks), "training_ready": False}
    if args.plan:
        if args.output is not None:
            destination = args.output.resolve()
            if destination.exists() or destination.parent != ROOT / "outputs":
                parser.error("Freeze plan output must be a new file directly under this worktree's outputs")
            destination.write_text(json.dumps(inputs, indent=2, allow_nan=False) + "\n")
        print(json.dumps(inputs, indent=2, allow_nan=False))
        return 0
    if args.freeze_manifest is None or args.output is None:
        parser.error("Native study requires main-owner --freeze-manifest and a new --output directory; --plan runs no episodes")
    if json.loads(args.freeze_manifest.read_text())["source_hashes"] != hashes:
        parser.error("Source does not match the main-owner freeze manifest; no native episode started")
    output = args.output.resolve()
    if output.exists() or output.parent != ROOT / "outputs" or not output.name.startswith("stage6b0-strategies-"):
        parser.error("output must be a NEW stage6b0-strategies-* directory directly under this worktree's outputs")
    output.mkdir()
    (output / "run_inputs.json").write_text(json.dumps(inputs, indent=2, allow_nan=False) + "\n")
    pairs, runs, errors = [], [], []
    stable = True
    for profile_name, task_name in product(profiles, tasks):
        pair = []
        for route in ROUTES:
            if source_hashes() != hashes:
                stable = False
                break
            try:
                run = run_strategy(profiles[profile_name], tasks[task_name], route, args.dt)
            except Exception as error:
                errors.append({"profile": profile_name, "task": task_name, "route": route,
                               "error": f"{type(error).__name__}: {error}"})
                continue
            if source_hashes() != hashes:
                stable = False
                run["evidence_valid"] = False
            run["task_name"] = task_name
            path = output / f"{profile_name}_{task_name}_{route}.json"
            path.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
            pair.append(run)
            runs.append({key: run[key] for key in ("route", "profile", "task_name", "status", "source_valid",
                                                  "evidence_valid", "goal_reached", "wall_time_s")} | {"evidence_json": str(path)})
            print(f"[STRATEGY] {profile_name} {task_name} {route}: {run['status']}; goal={run['goal_reached']}", flush=True)
        if len(pair) == 2:
            pairs.append(compare_pair(*pair) | {"task_name": task_name})
        stable = stable and source_hashes() == hashes
        report = {**inputs, "source_hashes_stable": stable, "report_incomplete": True,
                  "native_study_complete": False, "training_ready": False,
                  "runs": runs, "comparisons": pairs, "errors": errors}
        (output / "progress.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if not stable:
            break
    complete = bool(stable and not errors and len(runs) == inputs["requested_episodes"]
                    and len(pairs) == len(profiles) * len(tasks)
                    and all(p["comparable"] for p in pairs))
    by_task = {(p["profile"], p["task_name"]): p["native_reward_preference"] for p in pairs if p["comparable"]}
    report.update(report_incomplete=False, native_study_complete=complete,
                  native_reward_preferences_observed=[p for p in pairs if stable and p["native_reward_preference"]],
                  quality_side_preference_reversal_observed=stable and any(
                      {by_task.get((name, "left_grip_easy")), by_task.get((name, "right_grip_easy"))} == {"A", "B"}
                      for name in profiles),
                  two_native_choices_observed=stable and all(
                      any(r["route"] == route and r["evidence_valid"] and r["goal_reached"] for r in runs)
                      for route in ROUTES))
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Native study complete={complete}; source hashes stable={stable}; training_ready=False", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
