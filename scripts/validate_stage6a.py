#!/usr/bin/env python3
"""Stage6A evidence: historical endpoint projections FIRST, then native gates.

No PPO, replay, visual tuning, force injection or prescribed environment order.
The two sequences below are external witnesses, not an environment policy.
Filtered runs and archived-force counterfactuals cannot certify training readiness.
"""
from __future__ import annotations

import argparse
from dataclasses import fields, replace
import hashlib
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

from boulder_v1.fatigue import advance_stamina
from boulder_v1.schema import ClimberProfile, Limb
from scripts.validate_transition import _write_json
from scripts.validate_transfers import _move_summary
from scripts.validate_whole_body import _evidence_value, _finite_evidence, _model_hash

ARCHIVE = ROOT.parent / "boulder_prototype-gpt61" / "outputs" / "ascent-stage5.3-final"
HANDS = (Limb.LEFT_HAND, Limb.RIGHT_HAND)
ROUTES = {
    "left_step": ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_FOOT, "foot_target"),
                  (Limb.LEFT_HAND, "left_reach_target")),
    "right_step": ((Limb.LEFT_HAND, "left_reach_target"), (Limb.RIGHT_FOOT, "right_foot_target"),
                   (Limb.RIGHT_HAND, "reach_target")),
}
PROJECTION_SCOPE = ("Endpoint-trace projection is diagnostic, NOT exact production fatigue. "
                    "Archived fresh endpoint reactions/attachment activations can lag the applied interval. "
                    "Counterfactuals reuse ORIGINAL native forces; changed physics is NOT recomputed. "
                    "Missing source-settling intervals are NOT fabricated; projected S starts at 1 after settling.")


def project_trace(saved, *, scenario="default", fatigue_rate=None, grip_capacity=None, quality=None):
    """Project each complete historical row, retaining its real load and phase."""
    raw_profile = saved["fixture_inputs"]["profile"]
    names = {field.name for field in fields(ClimberProfile)}
    profile = ClimberProfile(**{key: value for key, value in raw_profile.items() if key in names})
    rate = profile.grip_fatigue_rate if fatigue_rate is None else fatigue_rate
    capacity = profile.grip_capacity if grip_capacity is None else grip_capacity
    chosen = replace(profile, grip_fatigue_rate=rate, grip_capacity=capacity)
    if quality is not None and (not math.isfinite(quality) or not 0 < quality <= 1):
        raise ValueError("Synthetic hold quality must be in (0, 1]")
    regions = {r["id"]: r for r in saved["fixture_inputs"]["scene"]["contact_regions"]}
    stamina = {l.value: 1. for l in HANDS}
    traces = {l.value: [] for l in HANDS}
    first_exceedance = {l.value: None for l in HANDS}
    groups, loads, foot_loads = {}, [], []
    moves = saved["moves"]
    if (not saved.get("success") or len(moves) != 3
            or sum(m["steps"] for m in moves) != saved["steps"]):
        raise ValueError("Expected all three successful archived native moves")
    previous_time = moves[0]["initial_state"]["time"]
    row_count = 0
    for index, move in enumerate(moves):
        dt = move["dt_s"]
        if (dt != saved["dt_s"] or len(move["samples"]) != move["steps"]
                or abs(move["initial_state"]["time"] - previous_time) > 1e-8):
            raise ValueError("Incomplete or discontinuous archived move")
        for step, row in enumerate(move["samples"], 1):
            now = row["time_s"]
            if row["steps"] != step or abs(now - previous_time - dt) > 1e-8:
                raise ValueError("Duplicate, missing or discontinuous archived interval")
            if not _finite_evidence(row) or not row.get("qpos") or not row.get("ctrl"):
                raise ValueError("Missing/nonfinite native pose or motor evidence")
            if any(np.asarray(row[key]).any() for key in ("qfrc_applied", "external_force_world_N")):
                raise ValueError("Archived interval contains applied external forces")
            total_load = 0.
            feet = sum(f["normal_force"] for f in row["feet"].values())
            for limb in HANDS:
                key, hand = limb.value, row["hands"][limb.value]
                attached = hand["active"]
                if not isinstance(attached, bool):
                    raise ValueError("Archived attachment flag is not boolean")
                load = float(hand["load"]) if attached else 0.
                base = None
                if attached:
                    region = regions[hand["region_id"]]
                    if not math.isclose(load, math.hypot(*hand["force_world"]), abs_tol=1e-8):
                        raise ValueError("Archived load differs from recorded native reaction")
                    original_base = profile.grip_capacity * region["grip_quality"]
                    if not math.isclose(hand["capacity"], original_base, abs_tol=1e-8):
                        raise ValueError("Archived baseline capacity is not canonical")
                    base = chosen.grip_capacity * (region["grip_quality"] if quality is None else quality)
                stamina[key] = advance_stamina(stamina[key], attached=attached, load=load,
                                               base_capacity=base, fatigue_rate=rate,
                                               recovery_rate=chosen.grip_recovery_rate, dt=dt)
                effective = base * stamina[key] if attached else None
                utilization = load / base if attached else 0.
                # None, never Infinity, when an exhausted counterfactual has zero capacity.
                effective_u = load / effective if attached and effective > 0 else None
                traces[key].append({"time_s": now, "dt_s": dt, "S": stamina[key], "Cbase_N": base,
                                    "Ceffective_N": effective, "load_N": load, "Ubase": utilization,
                                    "Ueffective": effective_u, "attached": attached,
                                    "region_id": hand["region_id"], "move_index": index, "phase": row["phase"]})
                if attached and load > effective and first_exceedance[key] is None:
                    first_exceedance[key] = {"row_index": row_count, "time_s": now,
                                             "scope": "predicted threshold only, NOT actual fatigue release"}
                group_key = f"{index}:{row['phase']}:{key}"
                group = groups.setdefault(group_key, {"move_index": index, "moving_limb": move["moving_limb"],
                    "phase": row["phase"], "hand": key, "duration_s": 0., "attached_s": 0.,
                    "load_integral_Ns": 0., "base_dose_s": 0., "foot_normal_integral_Ns": 0.})
                group["duration_s"] += dt
                group["attached_s"] += dt if attached else 0.
                group["load_integral_Ns"] += load * dt
                group["base_dose_s"] += utilization * utilization * dt
                group["foot_normal_integral_Ns"] += feet * dt
                total_load += load
            loads.append(total_load)
            foot_loads.append(feet)
            previous_time = now
            row_count += 1
        if abs(previous_time - move["final_state"]["time"]) > 1e-8:
            raise ValueError("Archived final state is not the last complete sample")
    for group in groups.values():
        duration = group["duration_s"]
        group["mean_hand_load_N"] = group["load_integral_Ns"] / duration
        group["mean_foot_normal_N"] = group["foot_normal_integral_Ns"] / duration
    correlation = (float(np.corrcoef(loads, foot_loads)[0, 1])
                   if np.std(loads) > 0 and np.std(foot_loads) > 0 else None)
    return {"scenario": scenario, "scope": PROJECTION_SCOPE, "physical_acceptance": False,
            "historical_profile": raw_profile, "projection_profile": chosen.to_dict(),
            "fatigue_parameters_recorded": all(k in raw_profile for k in ("grip_fatigue_rate", "grip_recovery_rate")),
            "synthetic_hold_quality": quality, "native_forces_recomputed": False,
            "force_epoch": "historical_fresh_endpoint_solve_not_applied_interval",
            "stamina_law": "attached: max(0, S - rate*(load/Cbase)^2*dt); detached: 1-(1-S)*exp(-recovery*dt)",
            "source_settling_projected": False, "row_count": row_count,
            "duration_s": row_count * saved["dt_s"], "final_stamina": stamina,
            "first_predicted_capacity_exceedance": first_exceedance,
            "hand_load_vs_foot_normal_correlation": correlation,
            "load_interpretation": "Measured phase means/correlation, not a causal or patient-specific model; "
                                   "native foot pressure comes from collisions, not hold radius alone.",
            "phase_hand_loads": list(groups.values()), "hand_traces": traces}


def run_traces(dt, archive, output):
    path = archive / f"baseline_fast_{dt * 1000:g}ms.json"
    before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    saved = json.loads(path.read_text())
    if saved["dt_s"] != dt or saved.get("fixture") != "ascending_stage5.3":
        raise ValueError("Wrong historical native fixture/timestep")
    cases = (("default", {}), ("low_rate", {"fatigue_rate": .005}),
             ("high_rate", {"fatigue_rate": 2.}), ("half_grip", {"grip_capacity": 425.}),
             ("easy_hold", {"quality": 1.}), ("hard_hold", {"quality": .5}))
    summaries = []
    for name, options in cases:
        result = project_trace(saved, scenario=name, **options)
        evidence = output / f"trace_{name}_{dt * 1000:g}ms.json"
        _write_json(evidence, {**result, "source_path": path, "source_sha256": before_hash}, compact=True)
        summaries.append({k: v for k, v in result.items() if k != "hand_traces"} | {"evidence_json": str(evidence)})
        print(f"[TRACE] {dt * 1000:g}ms {name}: S={result['final_stamina']}", flush=True)
    unchanged = hashlib.sha256(path.read_bytes()).hexdigest() == before_hash
    if not unchanged:
        raise ValueError("Historical archive changed during analysis")
    return {"dt_s": dt, "source_path": str(path), "source_sha256": before_hash,
            "source_unchanged": unchanged, "diagnostic_only": True, "scenarios": summaries}


def observe_native(manager, sink, *, complete=None):
    """Chain the production callback; inspect real applied reactions before guards."""
    complete = manager.completed_native_step if complete is None else complete

    def observe(before, *, applied_data):
        previous = manager.fatigue_snapshot()
        loads = {l: math.hypot(*manager._reaction(l, applied_data)) if manager.is_attached(l) else 0. for l in HANDS}
        vector = np.concatenate((applied_data.qpos, applied_data.qvel, applied_data.ctrl)).copy()
        complete(before, applied_data=applied_data)
        snapshot = manager.fatigue_snapshot()
        valid = (applied_data is manager.data and not applied_data.qfrc_applied.any()
                 and not applied_data.xfrc_applied.any() and not applied_data.qfrc_actuator[:6].any()
                 and np.array_equal(vector, np.concatenate((applied_data.qpos, applied_data.qvel, applied_data.ctrl))))
        for limb, state in snapshot.items():
            expected = advance_stamina(previous[limb].stamina, attached=state.attached, load=loads[limb],
                base_capacity=state.base_capacity, fatigue_rate=manager.profile.grip_fatigue_rate,
                recovery_rate=manager.profile.grip_recovery_rate, dt=state.dt)
            valid = valid and (state.step_count == previous[limb].step_count + 1 and state.load == loads[limb]
                and state.stamina == expected and state.interval_start_time == before
                and state.time == float(applied_data.time) and state.dt == float(manager.model.opt.timestep)
                and abs(state.time - before - state.dt) < 1e-12
                and state.force_epoch == ("applied_preintegration_solve" if state.attached else "detached_recovery"))
        sink.write(json.dumps({"valid": bool(valid), "hands": _evidence_value(snapshot)}, allow_nan=False) + "\n")
        observe.count += 1
        observe.valid = observe.valid and bool(valid)
        for limb in HANDS:
            state = snapshot[limb]
            observe.peak_load[limb.value] = max(observe.peak_load[limb.value], state.load)
            if not state.attached and state.stamina > previous[limb].stamina:
                observe.recovery_intervals[limb.value] += 1

    observe.count, observe.valid = 0, True
    observe.peak_load = {l.value: 0. for l in HANDS}
    observe.recovery_intervals = {l.value: 0 for l in HANDS}
    return observe


def reset_observed(env, output, name):
    """The manager is created inside reset, so bind its observer on first interval."""
    from boulder_v1.grasp import GraspManager

    native_complete = GraspManager.completed_native_step
    observer = None
    path = output / f"{name}_source_intervals.jsonl"
    with path.open("w", encoding="utf-8") as sink:
        def record(manager, before, *, applied_data):
            nonlocal observer
            if observer is None:
                observer = observe_native(manager, sink, complete=native_complete.__get__(manager))
            observer(before, applied_data=applied_data)

        with patch.object(GraspManager, "completed_native_step", record):
            observation, info = env.reset(seed=17)
    proof = {"interval_count": observer.count if observer else 0,
             "valid": bool(observer and observer.valid and observer.count == round(2. / env.timestep)),
             "evidence_jsonl": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return observation, info, proof


def run_route(route, dt, output):
    from boulder_v1 import rl_env
    from boulder_v1.static_state import _integration_state

    start = time.perf_counter()
    env = rl_env.BoulderEnv(timestep=dt, fatigue_enabled=True, record_samples=False)
    model_hash = _model_hash(env.model)
    observation, source_info, source_ledger = reset_observed(env, output, f"native_{route}_{dt * 1000:g}ms")
    reset_wall = time.perf_counter() - start
    source_fatigue = env.manager.fatigue_snapshot()
    source_ok = (source_ledger["valid"] and env.initial_static["success"] and env.manager.fatigue_enabled
                 and all(s.step_count == round(2. / dt) and s.stamina < 1. for s in source_fatigue.values()))
    actions, proofs = [], []
    execute = rl_env.execute_transfer
    identity = (env.model, env.data, env.manager)

    def audited_execute(model, data, scene, profile, reference, manager, request, **kwargs):
        before = _integration_state(model, data).copy()
        fatigue = manager.fatigue_snapshot()
        result = execute(model, data, scene, profile, reference, manager, request, **kwargs)
        proofs.append({"incoming_reference_is_live": reference is env.reference,
                       "initial_integration_exact": np.array_equal(before, result["initial_integration_state"]),
                       "initial_fatigue": fatigue, "request": request,
                       "initial_state": result["initial_state"], "final_state": result["final_state"],
                       "initial_integration_state": result["initial_integration_state"],
                       "final_integration_state": result["final_integration_state"]})
        return result

    ledger = output / f"native_{route}_{dt * 1000:g}ms_intervals.jsonl"
    last_reference, last_state, last_fatigue = env.reference, _integration_state(env.model, env.data).copy(), source_fatigue
    with ledger.open("w", encoding="utf-8") as sink:
        observer = observe_native(env.manager, sink)
        with patch.object(env.manager, "completed_native_step", side_effect=observer), \
                patch.object(rl_env, "execute_transfer", side_effect=audited_execute):
            for index, (limb, target) in enumerate(ROUTES[route]):
                before_state = _integration_state(env.model, env.data).copy()
                before_fatigue = env.manager.fatigue_snapshot()
                boundary = (env.reference is last_reference and np.array_equal(before_state, last_state)
                            and before_fatigue == last_fatigue)
                # No mask/reference query is allowed to charge exposure or mutate state.
                for _ in range(3):
                    env.action_masks()
                    env.manager.contact_snapshot()
                queries_pure = (before_fatigue == env.manager.fatigue_snapshot()
                                and np.array_equal(before_state, _integration_state(env.model, env.data)))
                action = env.action_index(limb, target)
                mask_admitted = bool(env.action_masks()[action])
                count = observer.count
                action_start = time.perf_counter()
                observation, reward, terminated, truncated, info = env.step(action)
                wall = time.perf_counter() - action_start
                move = env.last_transfer
                final_fatigue = env.manager.fatigue_snapshot()
                final_state = _integration_state(env.model, env.data).copy()
                continuity = bool(move is not None and np.array_equal(before_state, move["initial_integration_state"])
                    and np.array_equal(final_state, move["final_integration_state"])
                    and env.reference is move["final_reference"] and info["native_state"] == move["final_state"]
                    and proofs[-1]["initial_fatigue"] == before_fatigue)
                checks = {"boundary_exact": bool(boundary), "queries_observational": bool(queries_pure),
                    "structurally_admitted": mask_admitted, "native_continuity": continuity,
                    "same_owned_session": all(a is b for a, b in zip(identity, (env.model, env.data, env.manager))),
                    "reward_sum_exact": reward == sum(info["reward_terms"].values()) and math.isfinite(reward),
                    "observation_valid": env.observation_space.contains(observation) and bool(observation["observation_valid"][0]),
                    "native_count_exact": bool(move is not None and observer.count - count == move["steps"]
                        and all(final_fatigue[l].step_count - before_fatigue[l].step_count == move["steps"] for l in HANDS)),
                    "clock_exact": bool(move is not None and abs(info["action_duration_s"] - move["steps"] * dt) < 1e-8),
                    "successful_transfer": info["status"] == "SUCCESS" and info["transfer_success"] and not truncated,
                    "actuator_limits": bool(move is not None and move.get("actuator_utilization_max", math.inf) <= 1.),
                    "loaded_foot_slip_limit": bool(move is not None and move.get("foot_slip_max_m_s")
                        and all(value < .01 for value in move["foot_slip_max_m_s"].values())),
                    "goal_only_at_end": bool(info["goal_reached"] == (index == 2) and terminated == (index == 2))}
                actions.append({"limb": limb.value, "target": target, "action_index": action,
                    "wall_time_s": wall, "reward": reward, "terminated": terminated, "truncated": truncated,
                    "info": info, "initial_fatigue": before_fatigue, "final_fatigue": final_fatigue,
                    "checks": checks, "move": _move_summary(move) if move else None,
                    "native_proof": proofs[-1] if move else None, "candidate_selection": env.last_selection})
                print(f"[NATIVE] {route} {dt * 1000:g}ms {limb.value}: {info['status']} "
                      f"wall={wall:.2f}s physical={info['action_duration_s']:.3f}s", flush=True)
                last_reference, last_state, last_fatigue = env.reference, final_state, final_fatigue
                if terminated or truncated:
                    break
    wall = time.perf_counter() - start
    model_unchanged = model_hash == _model_hash(env.model)
    no_foot_eq = all("foot" not in env.model.equality(i).name.lower() for i in range(env.model.neq))
    final_fatigue = env.manager.fatigue_snapshot()
    accepted = bool(source_ok and len(actions) == 3 and all(all(a["checks"].values()) for a in actions)
                    and all(p["incoming_reference_is_live"] and p["initial_integration_exact"] for p in proofs)
                    and observer.valid and model_unchanged and no_foot_eq
                    and all(s.step_count == round(env.data.time / dt) for s in final_fatigue.values())
                    and not any(w.number for w in env.data.warning))
    result = {"route": route, "dt_s": dt, "profile": env.profile.to_dict(), "fixture_inputs": env.fixture_inputs,
              "scope": "Independent native fatigue-ON base-profile goal witness; external sequence, no environment order",
              "accepted": accepted, "goal_reached": bool(actions[-1]["info"]["goal_reached"]) if actions else False,
              "source_info": source_info, "source_fatigue": source_fatigue, "source_native_steps": round(2. / dt),
              "source_interval_ledger": source_ledger,
              "reset_wall_time_s": reset_wall, "wall_time_s": wall, "episode_physical_time_s": env._elapsed,
              "native_time_s": float(env.data.time), "native_interval_count": observer.count,
              "ledger_valid": observer.valid, "interval_evidence_jsonl": str(ledger),
              "interval_evidence_sha256": hashlib.sha256(ledger.read_bytes()).hexdigest(),
              "detached_recovery_intervals": observer.recovery_intervals, "peak_applied_hand_load_N": observer.peak_load,
              "model_unchanged": model_unchanged, "compiled_model_sha256": model_hash,
              "no_foot_equalities": no_foot_eq, "warnings": tuple(int(w.number) for w in env.data.warning),
              "final_fatigue": final_fatigue, "final_contacts": env.manager.contact_configuration(),
              "pelvis_highwater_gain_m": env._highwater_z - env._initial_z, "actions": actions}
    if not _finite_evidence(result):
        result["accepted"] = False
    path = output / f"native_{route}_{dt * 1000:g}ms.json"
    _write_json(path, result, compact=True)
    env.close()
    saved = _evidence_value(result)
    return {k: v for k, v in saved.items() if k not in ("actions", "fixture_inputs", "source_info")} | {
        "evidence_json": str(path), "action_wall_times_s": [a["wall_time_s"] for a in saved["actions"]],
        "actuator_utilization_peak": max((a["move"].get("actuator_utilization_max", 0.)
                                          for a in saved["actions"] if a["move"]), default=0.),
        "foot_slip_peak_m_s": max((value for a in saved["actions"] if a["move"]
                                   for value in (a["move"].get("foot_slip_max_m_s") or {}).values()), default=0.)}


def run_bounded(dt, output):
    from boulder_v1.rl_env import BoulderEnv
    from boulder_v1.static_state import _integration_state

    runs = []
    for kind in ("wait", "invalid", "wait_after_rh"):
        env = BoulderEnv(timestep=dt, max_actions=3 if kind == "wait_after_rh" else 2)
        env.reset(seed=17)
        transfer = None
        if kind == "wait_after_rh":
            observation, reward, terminated, truncated, info = env.step(env.action_index(Limb.RIGHT_HAND, "reach_target"))
            transfer = {"info": info, "move": _move_summary(env.last_transfer) if env.last_transfer else None}
            if not info["transfer_success"] or terminated or truncated:
                runs.append({"kind": kind, "accepted": False, "transfer": transfer})
                env.close()
                continue
        state, fatigue, reference = _integration_state(env.model, env.data).copy(), env.manager.fatigue_snapshot(), env.reference
        source = fatigue
        rows, checks = [], []
        for index in range(2):
            observation, reward, terminated, truncated, info = env.step(-1 if kind == "invalid" else env.wait_action)
            current = env.manager.fatigue_snapshot()
            valid = (not terminated and truncated == (index == 1) and not info["goal_reached"]
                     and reward < 0 and reward == sum(info["reward_terms"].values())
                     and env.observation_space.contains(observation) and env.reference is reference)
            if kind != "invalid":
                valid = valid and (info["status"] == "SUCCESS" and abs(info["action_duration_s"] - 1.) < 1e-8
                    and all(s.attached and s.stamina < fatigue[l].stamina
                            and s.step_count - fatigue[l].step_count == round(1. / dt) for l, s in current.items()))
            else:
                valid = valid and (info["status"] == "INVALID_ACTION" and reward == -.5
                    and info["action_duration_s"] == 0. and current == fatigue
                    and np.array_equal(state, _integration_state(env.model, env.data)))
            rows.append({"reward": reward, "terminated": terminated, "truncated": truncated, "info": info})
            checks.append(bool(valid))
            fatigue = current
        runs.append({"kind": kind, "accepted": all(checks) and rows[-1]["info"]["termination_reason"] == "ACTION_BUDGET",
                     "source_fatigue": source, "final_fatigue": fatigue, "rows": rows, "transfer": transfer})
        env.close()
    path = output / f"bounded_{dt * 1000:g}ms.json"
    _write_json(path, {"dt_s": dt, "cases": runs}, compact=True)
    return {"dt_s": dt, "accepted": all(r["accepted"] for r in runs), "evidence_json": str(path),
            "wait_is_attached_work_not_rest": True, "safe_rest_implemented": False}


def run_contracts(output):
    from gymnasium.utils.env_checker import check_env
    from boulder_v1.morphology_envelope import study_profiles
    from boulder_v1.rl_env import BoulderEnv
    from boulder_v1.static_state import _integration_state

    rows, observations, scenes = [], [], []
    for name in ("baseline", "longer", "shorter"):
        env = BoulderEnv(study_profiles()[name], max_actions=2)
        observation, source = env.reset(seed=17)
        observations.append(observation["profile"].tolist())
        scenes.append(env.scene.to_dict())
        state, fatigue = _integration_state(env.model, env.data).copy(), env.manager.fatigue_snapshot()
        action = env.action_index(Limb.RIGHT_HAND, "reach_target" if name == "shorter" else "unreachable_target")
        admitted = bool(env.action_masks()[action])
        observation, reward, terminated, truncated, info = env.step(action)
        atomic = (info["status"] == "BOUNDED_CANDIDATE_SET_EXHAUSTED" and not terminated and not truncated
                  and reward < 0 and info["action_duration_s"] == 0. and env.last_transfer is None
                  and np.array_equal(state, _integration_state(env.model, env.data))
                  and fatigue == env.manager.fatigue_snapshot())
        checker = None
        if name == "baseline":
            # The checker owns its resets/actions. Its unbounded Box warnings are expected,
            # not grounds to clip physical observations or change the declared spaces.
            check_env(env, skip_render_check=True)
            checker = True
        rows.append({"profile": name, "source": source, "structurally_admitted": admitted,
                     "atomic_local_rejection": bool(atomic), "info": info, "gym_checker_passed": checker,
                     "accepted": bool(admitted and atomic and env.observation_space.contains(observation))})
        env.close()
    same_scene = all(s == scenes[0] for s in scenes)
    different_profiles = len({tuple(p) for p in observations}) == 3
    accepted = bool(same_scene and different_profiles and all(r["accepted"] for r in rows))
    path = output / "contracts.json"
    _write_json(path, {"accepted": accepted, "same_world_geometry": same_scene,
                      "three_distinct_profile_observations": different_profiles, "cases": rows,
                      "scope": "Source/conditioning/local-rejection coverage, NOT three-profile native goal success"}, compact=True)
    return {"accepted": accepted, "evidence_json": str(path), "gym_checker_passed": True,
            "profile_count": 3, "three_profile_dynamic_goal_coverage": False}


def run_challenge(dt, output):
    from boulder_v1.single_hand import make_single_hand_fixture
    from boulder_v1.static_control import execute_static_hold
    from boulder_v1.static_state import initialize_static_reference

    start = time.perf_counter()
    model, data, scene, profile, seed = make_single_hand_fixture(dt)
    profile = replace(profile, grip_fatigue_rate=.2)
    scene = replace(scene, contact_regions=tuple(replace(r, grip_quality=.15)
        if r.id in ("left_hand", "right_hand", "reach_target") else r for r in scene.contact_regions))
    # grip_quality/rate are manager law parameters, not compiled collision or motor parameters.
    model_hash = _model_hash(model)
    reference, manager = initialize_static_reference(model, data, scene, profile, seed, scene.start_configuration)
    manager.enable_fatigue()
    ledger = output / f"challenge_{dt * 1000:g}ms_intervals.jsonl"
    with ledger.open("w", encoding="utf-8") as sink:
        observer = observe_native(manager, sink)
        with patch.object(manager, "completed_native_step", side_effect=observer):
            initial = execute_static_hold(model, data, scene, profile, reference, manager,
                                          duration=2., settle=1., score_window=.5, keep_samples=False)
            source = manager.fatigue_snapshot()
            result = execute_static_hold(model, data, scene, profile, reference, manager,
                                         duration=30., settle=1., score_window=.5, keep_samples=False)
    final = manager.fatigue_snapshot()
    releases = manager.releases
    release_valid = bool(releases) and all(0 < e["capacity_N"] < e["required_load_N"] < 127.5
        and e["capacity_N"] == 127.5 * final[Limb(e["limb"])].stamina
        and math.isclose(e["required_load_N"], math.hypot(*e["force_world_N"]), abs_tol=1e-8)
        and e["force_epoch"] in ("fresh_endpoint_solve", "applied_preintegration_solve") for e in releases)
    accepted = bool(initial["success"] and result["status"] == "GRASP_OVERLOAD" and not result["success"]
        and release_valid and observer.valid and observer.count == initial["steps"] + result["steps"]
        and all(s.step_count == observer.count for s in final.values()) and model_hash == _model_hash(model)
        and not any(w.number for w in data.warning))
    path = output / f"challenge_{dt * 1000:g}ms.json"
    evidence = {"dt_s": dt, "accepted": accepted, "profile": profile, "scene": scene,
                "scope": "Native weak-hold phenomenological pressure challenge, NOT realistic patient parameters",
                "compiled_physics_unchanged": model_hash == _model_hash(model), "initial": initial,
                "source_fatigue": source, "result": result, "final_fatigue": final, "releases": releases,
                "interval_count": observer.count, "interval_evidence_jsonl": ledger,
                "wall_time_s": time.perf_counter() - start}
    _write_json(path, evidence, compact=True)
    return {"dt_s": dt, "accepted": accepted, "evidence_json": str(path), "native_release_time_s": float(data.time),
            "interval_count": observer.count, "wall_time_s": evidence["wall_time_s"]}


def compare_routes(runs):
    comparisons = []
    for route in ROUTES:
        pair = [r for r in runs if r["route"] == route]
        if {r["dt_s"] for r in pair} != {.002, .001} or len(pair) != 2:
            continue
        a, b = sorted(pair, key=lambda r: r["dt_s"])
        differences = {l.value: abs(a["final_fatigue"][l.value]["stamina"] - b["final_fatigue"][l.value]["stamina"])
                       for l in HANDS}
        slip_difference = abs(a["foot_slip_peak_m_s"] - b["foot_slip_peak_m_s"])
        comparisons.append({"route": route, "stamina_differences": differences,
            "slip_peak_difference_m_s": slip_difference, "same_final_contacts": a["final_contacts"] == b["final_contacts"],
            "accepted": bool(a["accepted"] and b["accepted"] and a["goal_reached"] and b["goal_reached"]
                and a["final_contacts"] == b["final_contacts"] and max(differences.values()) < 1e-4
                and max(a["foot_slip_peak_m_s"], b["foot_slip_peak_m_s"]) < .01 and slip_difference < .01)})
    return comparisons


def acceptance_report(runs, bounded, challenges, errors, *, contracts=(), stable=True):
    comparisons = compare_routes(runs)
    required = {(route, dt) for route in ROUTES for dt in (.002, .001)}
    complete = (len(runs) == 4 and {(r["route"], r["dt_s"]) for r in runs} == required
                and len(bounded) == 2 and {r["dt_s"] for r in bounded} == {.002, .001}
                and len(challenges) == 2 and {r["dt_s"] for r in challenges} == {.002, .001}
                and len(contracts) == 1)
    native_pass = bool(complete and stable and not errors and all(r["accepted"] for r in [*runs, *bounded, *challenges, *contracts])
                       and len(comparisons) == 2 and all(c["accepted"] for c in comparisons))
    walls = [r["wall_time_s"] for r in runs if r["accepted"]]
    mean_wall = sum(walls) / len(walls) if walls else None
    by_timestep = {}
    for dt in (.002, .001):
        values = [r["wall_time_s"] for r in runs if r["accepted"] and r["dt_s"] == dt]
        if values:
            mean = sum(values) / len(values)
            by_timestep[f"{dt * 1000:g}ms"] = {"measured_episodes": len(values), "mean_episode_wall_s": mean,
                "episodes_per_hour_single_worker": 3600. / mean,
                "ten_thousand_episodes_single_worker_days": 10000. * mean / 86400.,
                "one_million_three_action_transitions_single_worker_days": 1e6 / 3. * mean / 86400.}
    return {"native_complete": complete, "native_acceptance": native_pass, "two_meaningful_native_strategies": native_pass,
            "timestep_comparisons": comparisons, "training_ready": False,
            "training_readiness_scope": "Native gates alone do not certify profile coverage, safe rest, practical throughput "
                                         "or Stage5.3 fatigue-disabled preservation; no PPO training is performed.",
            "profile_conditioning_coverage": "Baseline goal witnesses only; three-profile dynamic coverage NOT certified",
            "safe_rest": "Unsupported. Recovery occurs only while detached in maintained transfers; WAIT costs attached work.",
            "throughput": {"mean_episode_wall_s": mean_wall,
                "by_timestep": by_timestep, "measurement_scope": "Includes environment construction/reset and native API/ledger overhead",
                "episodes_per_hour_single_worker": 3600. / mean_wall if mean_wall else None,
                "ten_thousand_episodes_single_worker_days": 10000. * mean_wall / 86400. if mean_wall else None,
                "one_million_three_action_transitions_single_worker_days": 1e6 / 3. * mean_wall / 86400. if mean_wall else None,
                "four_worker_scaling": "Hypothetical only; CPU/memory contention and parallel scaling are unmeasured"},
            "stage6b_hypothesis": {"training_started": False, "n_envs": 4, "n_steps": 32, "batch_size": 64,
                "n_epochs": 3, "gamma": .99, "policy": "Custom masked categorical or separately installed SB3-Contrib",
                "caveat": "Resolve gates and cost first; variable physical action durations require a semi-MDP discount decision"}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("traces", "native", "all"), default="all")
    parser.add_argument("--route", choices=tuple(ROUTES))
    parser.add_argument("--dt", type=float, choices=(.002, .001))
    parser.add_argument("--trace-dir", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "stage6a")
    args = parser.parse_args(argv)
    output, outputs = args.output.resolve(), ROOT / "outputs"
    if (not output.parent.is_dir() or not output.is_relative_to(outputs) or output == outputs
            or output.exists() and not output.is_dir()
            or any("baseline" in p or "preserved" in p or p.startswith(("ascent-stage5", "whole-body-stage5", "stage4-", "stage5-"))
                   for p in output.relative_to(outputs).parts)):
        parser.error("output must be a dedicated non-preservation directory under this worktree's existing outputs")
    if args.suite == "traces" and args.route:
        parser.error("--route applies only to native suites")
    output.mkdir(exist_ok=True)
    source_paths = [Path(__file__), *sorted((ROOT / "src" / "boulder_v1").glob("*.py")),
                    *(ROOT / "scripts" / name for name in ("validate_transition.py", "validate_transfers.py", "validate_whole_body.py"))]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    _write_json(output / "run_inputs.json", {"stage": "6A", "suite": args.suite, "route_filter": args.route,
        "dt_filter": args.dt, "source_hashes": hashes, "trace_directory": args.trace_dir.resolve(),
        "command": [sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)]})
    traces, routes, bounded, challenges, contracts, errors = [], [], [], [], [], []
    dts = (args.dt,) if args.dt is not None else (.002, .001)

    def attempt(label, target, function, *values):
        try:
            target.append(function(*values))
        except Exception as exc:
            errors.append({"case": label, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[EVIDENCE ERROR] {label}: {errors[-1]['error']}", file=sys.stderr, flush=True)
        # Native suites can exceed an hour. Preserve completed summaries on interruption,
        # without allowing the checkpoint to impersonate the completed acceptance report.
        _write_json(output / "progress.json", {"stage": "6A", "last_case": label, "report_incomplete": True,
            "native_complete": False, "native_acceptance": False, "training_ready": False,
            "source_hashes": hashes, "traces": traces, "native_routes": routes,
            "bounded_checks": bounded, "native_challenges": challenges, "contract_checks": contracts, "errors": errors})

    # Complete ALL requested offline analyses before allocating a native episode.
    if args.suite in ("traces", "all"):
        for dt in dts:
            attempt(f"traces_{dt}", traces, run_traces, dt, args.trace_dir.resolve(), output)
    if args.suite in ("native", "all") and not errors:
        attempt("contracts", contracts, run_contracts, output)
        for dt in dts:
            for route in ((args.route,) if args.route else ROUTES):
                attempt(f"{route}_{dt}", routes, run_route, route, dt, output)
            attempt(f"bounded_{dt}", bounded, run_bounded, dt, output)
            attempt(f"challenge_{dt}", challenges, run_challenge, dt, output)
    stable = hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    gates = acceptance_report(routes, bounded, challenges, errors, contracts=contracts, stable=stable)
    requested_ok = bool(stable and not errors and (args.suite == "traces" and len(traces) == len(dts)
        or args.suite != "traces" and len(routes) == len(dts) * (1 if args.route else 2)
        and len(bounded) == len(dts) and len(challenges) == len(dts) and len(contracts) == 1
        and all(r["accepted"] for r in routes + bounded + challenges + contracts)
        and all(c["accepted"] for c in gates["timestep_comparisons"])))
    report = {"stage": "6A", "experimental": True, "suite": args.suite, "route_filter": args.route,
              "dt_filter": args.dt, "requested_checks_passed": requested_ok, "source_hashes": hashes,
              "source_hashes_stable": stable, "trace_scope": PROJECTION_SCOPE, "traces": traces,
              "native_routes": routes, "bounded_checks": bounded, "native_challenges": challenges,
              "contract_checks": contracts,
              "errors": errors, **gates}
    _write_json(output / "report.json", report)
    print(f"Requested checks: {'PASS' if requested_ok else 'FAIL'}; "
          f"complete native gates: {gates['native_acceptance']}; training_ready=False", flush=True)
    return 0 if requested_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
