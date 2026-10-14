#!/usr/bin/env python3
"""Report the Stage6B1 contract; --native runs ONE bounded WAIT/invalid smoke.

Default output is declaration/discount analysis only. No PPO imports, installation,
training, source hash certificate, saved-state replay or morphology readiness
assessment. JSON goes to stdout; no evidence bank or existing artifact is written.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boulder_v1.pretraining import (PPO_CONTRACT, TRAINING_SCOPES, discounted_return,
                                    gamma_per_transition, make_scoped_env, scope_cases)


def contract_report():
    durations = (7.112, 12.590, 7.106)
    gamma = PPO_CONTRACT["gamma"]
    return {
        "stage": "6B1", "training_authorized": False, "training_started": False,
        "scopes": {key: {"adaptation": scope.adaptation, "training_ready": scope.training_ready,
                         "evidence": scope.evidence,
                         "profiles": {name: p.to_dict() for name, p in scope.profiles.items()},
                         "tasks": {name: asdict(task) for name, task in scope.tasks.items()},
                         "cases": [case.name for case in scope_cases(key)]}
                   for key, scope in TRAINING_SCOPES.items()},
        "ppo_contract": dict(PPO_CONTRACT),
        "native_choice_evidence": {
            "scope": "Previously measured B0 witnesses, not training scopes or policy instructions",
            "external_route_A": "RH -> LF -> LH to their corresponding upper targets",
            "external_route_B": "LH -> RF -> RH to their corresponding upper targets",
            "strong": "Both routes reach goals on all three tasks; no meaningful reward preference",
            "weak_symmetric": "Both routes reach goals; no quality-side preference",
            "weak_left_grip_easy": "RIGHT is poorer: B reaches goal, A has native CONTROL_FAILURE during foot execution",
            "weak_right_grip_easy": "LEFT is poorer: A reaches goal, B has native CONTROL_FAILURE during foot execution",
            "mechanism": "Actual remaining-hand capacity/reference admission, not forced rewards or predictive masks",
            "high_fatigue": "425 N / fatigue .2 excluded from Scope A; optional negative-only benchmark outside training",
        },
        "ending_contract": {
            "intrinsic_budgets": "Scoped terminated=True, truncated=False; zero critic bootstrap. "
                                 "Native flags/rewards/state unchanged, retained in info.",
            "physical_goal_or_failure": "Terminal, zero critic bootstrap, including numerical corruption.",
            "external_rollout_or_time_limit": "Nonterminal cutoff bootstraps normally; not an intrinsic budget.",
        },
        "discount_analysis": {
            "scope": "Analysis only, not duration-aware PPO/GAE or a measured new episode",
            "durations_s": durations, "per_action": gamma_per_transition(durations),
            "third_action_goal_reward_weight": gamma ** 2,
            "next_state_weight_after_three_actions": gamma ** 3,
            "goal_bonus_discounted_return": discounted_return((0., 0., 5.)),
            "duration_factors_comparison_only_tau_1s": [gamma ** d for d in durations],
            "wait": {"duration_s": 1., "per_action": gamma_per_transition((1.,))[0],
                     "time_term": -.05, "attached_recovery": False},
            "zero_time_invalid": {"duration_s": 0., "per_action": gamma_per_transition((0.,))[0],
                                  "per_second_comparison_only": 1., "cost": -.5,
                                  "consumes_action_budget": True},
            "goal_with_inserted_wait": discounted_return((-.05, 0., 0., 5.)),
            "goal_with_inserted_invalid": discounted_return((-.5, 0., 0., 5.)),
        },
        "reward_audit": {
            "unchanged_stage6a": True, "safe_new_highwater_per_m": 10., "native_second": -.05,
            "valid_transfer": .25, "goal": 5., "invalid": -.5, "atomic_rejection": -1.,
            "failure": -3., "fall_or_corruption": -5.,
            "fatigue_risk": "-0.1 * duration * max(0, last-interval effective utilization - 0.5)**2",
            "highwater": "Safe new high-water only; not repeatable credit or gamma-corrected potential shaping",
            "bounded_evidence": "B0 successful native return about 5.29 vs failed about -3.31; "
                                "negative WAIT/invalid/rejection plus at most 12 decisions. "
                                "Not universal exploit proof; discount may bias action ordering.",
        },
        "observation_contract": "Native physical/profile observations and structural masks are forwarded. "
                                "No future-success labels; reference/warmstart observability is owned separately, "
                                "not an exact Markov claim by this wrapper.",
    }


def native_smoke(profile_key="typical_g850_f0.01_r0.05", task_key="symmetric"):
    """One real source, one attached WAIT, then 11 zero-time invalid decisions."""
    import numpy as np
    from gymnasium.error import ResetNeeded
    from boulder_v1.static_state import _integration_state

    env = make_scoped_env(profile_key, task_key)
    base = env.unwrapped
    try:
        observation, source = env.reset(seed=17)
        session = (base.model, base.data, base.manager)
        reference = base.reference
        model_arrays = {name: getattr(base.model, name).copy() for name in (
            "body_mass", "body_inertia", "jnt_range", "geom_size", "geom_friction", "geom_solref",
            "geom_solimp", "actuator_gear", "actuator_ctrlrange", "dof_damping", "dof_armature", "eq_data")}
        source_fatigue = base.manager.fatigue_snapshot()
        source_valid = bool(base.initial_static["success"] and source["readiness"]["ready"]
                            and env.observation_space.contains(observation)
                            and observation["observation_valid"][0] == 1
                            and all(s.step_count == 1000 for s in source_fatigue.values()))
        state = _integration_state(base.model, base.data).copy()
        mask = env.action_masks()
        mask_matches = np.array_equal(mask, observation["action_mask"])
        queries_observational = (np.array_equal(state, _integration_state(base.model, base.data))
                                 and source_fatigue == base.manager.fatigue_snapshot())
        observation, reward, terminated, truncated, info = env.step(env.wait_action)
        wait_fatigue = base.manager.fatigue_snapshot()
        wait = {"status": info["status"], "duration_s": info["action_duration_s"], "reward": reward,
                "reward_terms": info["reward_terms"],
                "attached_no_recovery": all(s.attached and s.stamina < source_fatigue[l].stamina
                                            for l, s in wait_fatigue.items()),
                "exact_500_intervals": all(s.step_count - source_fatigue[l].step_count == 500
                                           for l, s in wait_fatigue.items()),
                "reference_unchanged": base.reference is reference,
                "contacts_match_reference": info["native_state"].contact_configuration == dict(reference.contact_intent),
                "observation_valid": bool(env.observation_space.contains(observation)
                                          and observation["observation_valid"][0] == 1),
                "nonterminal": not terminated and not truncated, "ready": info["readiness"]["ready"]}
        wait_passed = bool(wait["status"] == "SUCCESS" and abs(wait["duration_s"] - 1.) < 1e-8
                           and reward < 0 and info["reward_terms"]["valid_transfer"] == 0.
                           and all(wait[k] for k in ("attached_no_recovery", "exact_500_intervals",
                               "reference_unchanged", "contacts_match_reference", "observation_valid", "nonterminal", "ready")))
        state = _integration_state(base.model, base.data).copy()
        invalids, rewards = [], [reward]
        if wait_passed:
            for decision in range(2, 13):
                observation, reward, terminated, truncated, info = env.step(-1)
                unchanged = (np.array_equal(state, _integration_state(base.model, base.data))
                             and wait_fatigue == base.manager.fatigue_snapshot() and base.reference is reference)
                passed = bool(info["status"] == "INVALID_ACTION" and reward == -.5
                              and info["action_duration_s"] == 0. and unchanged
                              and info["actions_taken"] == decision and not truncated
                              and terminated == (decision == 12)
                              and info["native_truncated"] == (decision == 12)
                              and not info["native_terminated"]
                              and info["scope_budget_terminal"] == (decision == 12)
                              and env.observation_space.contains(observation)
                              and observation["observation_valid"][0] == 1)
                invalids.append({"decision": decision, "reward": reward, "duration_s": info["action_duration_s"],
                                 "native_state_and_fatigue_unchanged": unchanged, "passed": passed})
                rewards.append(reward)
                if terminated or truncated:
                    break
        post_terminal_blocked = False
        if terminated or truncated:
            try:
                env.step(env.wait_action)
            except ResetNeeded:
                post_terminal_blocked = True
        model_unchanged = all(np.array_equal(original, getattr(base.model, name))
                              for name, original in model_arrays.items())
        no_forces = not bool(base.data.qfrc_applied.any() or base.data.xfrc_applied.any()
                             or base.data.qfrc_actuator[:6].any())
        no_warnings = not any(w.number for w in base.data.warning)
        same_session = all(a is b for a, b in zip(session, (base.model, base.data, base.manager)))
        bounded = bool(len(invalids) == 11 and all(row["passed"] for row in invalids)
                       and info.get("termination_reason") == "ACTION_BUDGET"
                       and info["scope_budget_terminal"] and terminated and not truncated
                       and not observation["action_mask"].any() and observation["progress"][3] == 0.)
        return {"kind": "ONE_NATIVE_WAIT_INVALID_CONTRACT_SMOKE", "case": env.case.name,
                "seed": 17, "source_valid": source_valid, "source_time_s": source["native_time_s"],
                "mask_matches_observation": bool(mask_matches), "queries_observational": bool(queries_observational),
                "wait": wait, "invalid_decisions": invalids, "intrinsic_budget_terminal": bounded,
                "post_terminal_step_blocked": post_terminal_blocked, "model_unchanged": model_unchanged,
                "same_native_session": same_session, "no_external_or_root_forces": no_forces,
                "no_native_warnings": no_warnings, "native_time_s": info["native_time_s"],
                "discounted_return": discounted_return(rewards), "undiscounted_return": sum(rewards),
                "native_smoke_passed": bool(source_valid and mask_matches and queries_observational and wait_passed
                    and bounded and post_terminal_blocked and model_unchanged and no_forces and no_warnings and same_session),
                "coverage": "One bounded contract smoke, NOT a new nine-cell strategy bank or learned policy"}
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="One real WAIT/invalid smoke, no training")
    parser.add_argument("--profile-key", default="typical_g850_f0.01_r0.05")
    parser.add_argument("--task-key", default="symmetric")
    args = parser.parse_args(argv)
    if (args.profile_key, args.task_key) not in TRAINING_SCOPES["A"].case_index:
        parser.error("Select a named Scope A profile-key/task-key cell")
    report = contract_report()
    if args.native:
        report["native_smoke"] = native_smoke(args.profile_key, args.task_key)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if not args.native or report["native_smoke"]["native_smoke_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
