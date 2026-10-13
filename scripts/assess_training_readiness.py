#!/usr/bin/env python3
"""Read measured evidence and keep PPO disabled until the declared gates close."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def discount_comparison(durations, gamma=.99, seconds_per_discount=1.):
    if not 0 < gamma <= 1 or seconds_per_discount <= 0 or any(d < 0 for d in durations):
        raise ValueError("Discount inputs must have nonnegative durations and valid gamma/time scale")
    return {"durations_s": durations, "per_action": [gamma] * len(durations),
            "per_action_terminal_weight": gamma ** len(durations),
            "duration_aware": [gamma ** (d / seconds_per_discount) for d in durations],
            "duration_aware_terminal_weight": gamma ** (sum(durations) / seconds_per_discount),
            "seconds_per_discount": seconds_per_discount,
            "scope": "Analysis only; environment rewards and discounts are NOT modified"}


def assess(throughput, strategies, morphology, preservation, *, regressions_passed=False):
    parallel = throughput.get("parallel", [])
    four = next((g for g in parallel if g["workers"] == 4), None)
    morphology_pass = bool(morphology and all(r.get("two_native_choices_observed") for r in morphology))
    gates = {
        "A_stage53": bool(preservation.get("passed") and preservation.get("authority_acceptance") and preservation.get("negative_acceptance")),
        "B_fatigue": bool(regressions_passed),
        "C_mode_equivalence": bool(throughput.get("accepted") and throughput.get("trajectory_equivalence")),
        "D_bounded_throughput": bool(four and four.get("accepted") and four["budget_hours"]["1024"] <= 8.),
        "E_decisions": bool(strategies.get("native_study_complete") and strategies.get("two_native_choices_observed")
                            and strategies.get("quality_side_preference_reversal_observed")),
        "F_adaptation_information": bool(regressions_passed),
        "G_contract_exploits": bool(regressions_passed),
        "H_justified_budget": bool(four and four.get("accepted")),
        "intended_multi_morphology_goal_coverage": morphology_pass,
        "duration_discount_specified_for_training": False,
    }
    blockers = []
    if not morphology_pass:
        blockers.append("Longer profile loses native contact and shorter profile exhausts local reference candidates in the RL task; intended multi-morphology goal coverage is incomplete")
    blockers.append("Per-action versus physical-duration discounting has not been selected/implemented in a trainer; no PPO package is installed")
    blockers.append("One successful episode per worker count measures pilot cost, not random-policy throughput or sustained scaling; repeat before authorizing training")
    return {"stage": "6B-0", "training_ready": False, "training_started": False, "gates": gates,
            "blockers": blockers, "limited_scope": "Typical morphology and declared strength/quality/endurance variations have meaningful native choices; no generalized morphology policy claim",
            "measured_four_worker_transitions_per_hour": four["transitions_per_hour"] if four else None,
            "suggested_initial_budget": {"high_level_decisions": 1024,
                "measured_collection_hours": four["budget_hours"]["1024"] if four else None,
                "reserve_multiplier": 1.25, "n_envs": 4, "n_steps": 32, "batch_size": 64, "n_epochs": 3,
                "meaning": "Conditional smoke experiment after blockers close, not a trained-policy or convergence budget"},
            "discounts": {"per_second": discount_comparison([7.112, 12.59, 7.106]),
                          "per_ten_seconds": discount_comparison([7.112, 12.59, 7.106], seconds_per_discount=10.),
                          "wait": discount_comparison([1.]), "atomic_rejection": discount_comparison([0.])},
            "observation_audit": {"present": ["profile geometry/strength", "fatigue/recovery rates", "current stamina and effective capacity", "current hold quality/relative positions", "native contact loads", "progress/budgets", "structural mask"],
                "limitations": ["Warmstart and immutable controller-reference setpoints are not observation fields; do not claim exact Markov completeness", "Some Boxes are unbounded to expose physical failures, but actual observations are finite", "No future feasibility labels in masks"]},
            "contract_audit": {"unchanged_reward": True, "wait_attached_no_recovery": True,
                "invalid_actions_negative_and_budgeted": True, "highwater_reward_not_repeatable": True,
                "physical_failure_terminal": True, "action_time_budget_truncated": True,
                "numerical_failure_observation_valid_flag": True,
                "failed_episode_sampling_bias": "Early failures cost less wall time, but have negative native return; analyze episode/physical-time metrics alongside decision counts"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--throughput", type=Path, default=ROOT / "outputs/stage6b0-throughput/report.json")
    parser.add_argument("--strategies", type=Path, default=ROOT / "outputs/stage6b0-strategies-primary/report.json")
    parser.add_argument("--preservation", type=Path, default=ROOT / "outputs/stage6b0-ascent-preservation/report.json")
    parser.add_argument("--morphology", type=Path, action="append")
    parser.add_argument("--regressions-passed", action="store_true", help="Explicit owner attestation; not a new test run")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/stage6b0-readiness.json")
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_text())
    morphology = args.morphology or [ROOT / "outputs/stage6b0-strategies-longer/report.json",
                                    ROOT / "outputs/stage6b0-strategies-shorter/report.json"]
    result = assess(read(args.throughput), read(args.strategies), [read(p) for p in morphology],
                    read(args.preservation), regressions_passed=args.regressions_passed)
    destination = args.output.resolve()
    if destination.exists() or destination.parent != ROOT / "outputs":
        parser.error("Use a new assessment file directly under this worktree's outputs")
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
