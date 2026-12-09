"""One unified attachment or stance condition per local GPU job.

Frozen jobs run the policy mean and may add seeded Gaussian and matched-std
random passes. Checkpoints resume on fresh admitted physics state.
"""

from contextlib import ExitStack
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import signal
import time
from typing import NamedTuple

from scripts.local_training_runner import atomic_json
from scripts.train_track_a import (
    ACTIVE_REFERENCE_TASK, CASE_TASK_PRESETS, CONNECTED_CASE_TASKS, CORE_CONNECTED_TASK, DIVERSE_CASE_TASKS,
    DIVERSE_FOOT_TASK, GOAL_CHOICES,
    FIXED_CASE_TASKS, GOAL_CONTROL_TASK, GOAL_DEFAULT_RETENTION, GOAL_STAGE_FAMILIES, SUPPORT_TASK,
    RELEASE_TASK, SOURCE_CASE_TASKS, TRANSFER_TASK, WHOLE_BODY_TASK, case_policy_task, validate_stance_job,
)


class _RolloutCarry(NamedTuple):
    state: object
    terminal_metrics: object
    finite: object
    aborts: object
    age: object
    completed_totals: object
    early_counts: object
    saturated: object
    case_records: object
    reset_levels: object
    index: object

    def __getattr__(self, name):
        return getattr(self.state, name)


def _integer(value, name, low=1, high=None):
    if type(value) is not int or value < low or (high is not None and value > high):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


_EARLY_DECISIONS = (1, 2, 4)
_SATURATION_THRESHOLD = .95
_FAILURE_OVERFLOW = 32
_EVAL_MODES = ("mean", "gaussian", "random")
_WITNESS_MODES = ("positive", "neutral")
_DIVERSE_SAMPLING_SETTINGS = ("distribution", "eval_bank", "difficulty")
_GOAL_SAMPLING_SETTINGS = (*GOAL_CHOICES, "difficulty", "retention")
_FIXED_SAMPLING_SETTINGS = ("goal_family", "eval_bank")
_CASE_ACTION_WIDTHS = {ACTIVE_REFERENCE_TASK: 31, GOAL_CONTROL_TASK: 40, TRANSFER_TASK: 31, SUPPORT_TASK: 40,
                       RELEASE_TASK: 31, **dict.fromkeys(CONNECTED_CASE_TASKS, 40)}
_GOAL_EXPLORATION_MIX = .1
_DIVERSE_PROMOTION_STREAK = 2
_DIVERSE_PROMOTION_MIN_EPISODES = 4
_DIVERSE_PROMOTION_MIN_SUCCESS_RATE = .8


def _contract_case_task(contract):
    return case_policy_task(contract.get("unified_worker", {}).get("whole_body", {}))


def _profiles(c):
    profiles = c.get("profiles", [])
    if not isinstance(profiles, list):
        raise ValueError("profiles must be a list of frozen evaluation profiles")
    means, others = [], []
    for profile in profiles:
        if not isinstance(profile, dict):
            raise ValueError("Each evaluation profile must be an object")
        label, mode = profile.get("label"), profile.get("mode", "mean")
        if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", label):
            raise ValueError("Evaluation profile requires a simple label")
        if mode == "mean":
            means.append(dict(label=label, mode=mode))
        elif mode in ("gaussian", "random"):
            seed = _integer(profile.get("seed"), "sampled evaluation seed", 0, 2**32 - 1)
            others.append(dict(label=label, mode=mode, seed=seed))
        elif "whole_body" in c and mode in _WITNESS_MODES:
            others.append(dict(label=label, mode=mode))
        else:
            raise ValueError("Unified evaluation supports only mean, seeded gaussian and seeded random policies")
    if not means and not any(p["mode"] in _WITNESS_MODES for p in others):
        means = [dict(label="mean", mode="mean")]
    result = means + others
    if len(means) > 1 or len({p["label"] for p in result}) != len(result):
        raise ValueError("Require at most one mean evaluation and unique profile labels")
    return result


def frozen_contract(saved, live):
    """Ignore condition geometry (including the reach start-bank digest), not policy semantics."""
    case_task = _contract_case_task(saved)
    if case_task != _contract_case_task(live):
        raise ValueError("Checkpoints cannot cross the stance task's policy ABI")
    connected_bank_change = (case_task in CONNECTED_CASE_TASKS and
                             saved["unified_worker"]["whole_body"].get("eval_bank") !=
                             live["unified_worker"]["whole_body"].get("eval_bank"))

    def policy_abi(contract):
        out = {**contract, "model_abi": dict(contract["model_abi"]),
               "environment": dict(contract["environment"]), "unified_worker": dict(contract["unified_worker"])}
        worker_geometry = ("layout", "model_sha256")
        if "whole_body" in out["unified_worker"]:
            worker_geometry += ("nworld", "seed")
            condition = dict(out["unified_worker"]["whole_body"])
            if case_task not in CONNECTED_CASE_TASKS:
                condition.pop("reset_bank", None)
            if condition.get("task") == "foot_motion":
                for key, field in (("motion_duration", "motion_duration_s"), ("motion_distance", "motion_distance_m")):
                    condition.pop(key, None)
                    out["environment"].pop(field, None)
            if case_task == GOAL_CONTROL_TASK:
                # The command and fixture may change, but only within the same
                # observation, action, articulated-model and runtime contracts.
                if not {"nq", "nv", "nu", "names"} <= out["model_abi"].keys():
                    raise ValueError("Goal-control frozen evaluation requires an explicit model joint ABI")
                for key in _GOAL_SAMPLING_SETTINGS:
                    condition.pop(key, None)
                for key in (*_GOAL_SAMPLING_SETTINGS, "family", "layout", "fixture", "profile", "seed_sha256",
                            "model_sha256", "compiled_model_sha256", "contact", "contact_sha256", "profile_sha256",
                            "curriculum"):
                    out["environment"].pop(key, None)
                if out.get("profile") in GOAL_CHOICES["capability"]:
                    out.pop("profile")
                worker_geometry += ("rollout_horizon",)
            if case_task in DIVERSE_CASE_TASKS:
                for key in _DIVERSE_SAMPLING_SETTINGS:
                    condition.pop(key, None)
                # Only the diverse-foot sampling metadata may differ. Require the
                # same calibrated model and simulator/controller contracts.
                out["environment"].pop("curriculum", None)
                out["unified_worker"]["whole_body"] = condition
                for key in ("nworld", "seed", "rollout_horizon"):
                    out["unified_worker"].pop(key, None)
                return out
            if case_task in FIXED_CASE_TASKS:
                # Only commands and their case bank may change. In particular,
                # equal widths do not make these policies interchangeable.
                _validate_fixed_action_contract(out, case_task)
                env = out["environment"]
                if case_task in CONNECTED_CASE_TASKS:
                    # Switching banks changes prep loads, not the family or its controller.
                    if connected_bank_change:
                        condition.pop("eval_bank")
                        env["curriculum"] = {k: v for k, v in env["curriculum"].items() if k not in ("bank", "press_n")}
                else:
                    family = condition.get("goal_family")
                    for key in _FIXED_SAMPLING_SETTINGS:
                        condition.pop(key, None)
                    if family is not None and env.get("goal") == family:
                        env.pop("goal")
                    for key in (*_FIXED_SAMPLING_SETTINGS, "family", "bank", "curriculum"):
                        env.pop(key, None)
                out["unified_worker"]["whole_body"] = condition
                for key in ("nworld", "seed", "rollout_horizon"):
                    out["unified_worker"].pop(key, None)
                return out
            out["unified_worker"]["whole_body"] = condition
        for section, fields in (("model_abi", ("xml_sha256",)),
                                ("environment", ("layout", "seed_sha256", "contact", "reach", "reset_bank")),
                                ("unified_worker", worker_geometry)):
            for field in fields:
                out[section].pop(field, None)
        return out
    if policy_abi(saved) != policy_abi(live):
        raise ValueError("Frozen unified evaluation requires matching body, limb or stance condition, and policy ABI")
    return saved


def _validate_fixed_action_contract(contracts, task):
    action = contracts.get("action", {})
    width = _CASE_ACTION_WIDTHS[task]
    if not isinstance(action.get("id"), str) or not action["id"] or action.get("size") != width or action.get("active") != width:
        raise ValueError(f"Invalid {task} action policy ABI: requires an explicit {width}-action contract")


def _fixed_case_cohort(report, lane_cases, stance, layout, *, evaluate):
    # initial() assigns the admitted physics, not just labels, in seeded cyclic
    # catalog order. Each evaluation profile then reuses that exact state.
    rows = report.get("cases", [])
    bank, family = stance["eval_bank"], stance["goal_family"]
    ids = [_integer(row.get("case_id"), "case ID", 0) for row in rows]
    if (not ids or len(set(ids)) != len(ids) or report.get("bank") != bank or report.get("layout") != layout
            or any(row.get("family") != family or row.get("split") != bank
                   or (stance["task"] == RELEASE_TASK and row.get("layout", layout) != layout)
                   or (stance["task"] in CONNECTED_CASE_TASKS
                       and (row.get("layout") != layout or row.get("admitted") is not True))
                   for row in rows)):
        raise ValueError("Invalid fixed-case curriculum report for the requested fixture, family and bank")
    if not set(lane_cases) <= set(ids) or report.get("initial_lane_cases", lane_cases) != lane_cases:
        raise ValueError("Fixed-case initial state disagrees with the reported case lanes")
    if evaluate:
        if len(lane_cases) < len(ids):
            raise ValueError(f"Fixed-case evaluation needs --worlds >= {len(ids)} to cover the {bank} bank")
        offset = ids.index(lane_cases[0])
        if lane_cases != [ids[(offset + lane) % len(ids)] for lane in range(len(lane_cases))]:
            raise ValueError("Fixed-case evaluation requires deterministic lane rotation through the case bank")
    if stance["task"] == RELEASE_TASK:
        report = dict(report, cases=[dict(row, layout=layout) for row in rows])
    return ids, dict(report, initial_lane_cases=[int(case) for case in lane_cases])


def initialization_contract(saved, live):
    """Allow a new condition only when learned coordinates still mean the same thing."""
    saved_task, live_task = _contract_case_task(saved), _contract_case_task(live)
    if saved_task == live_task and live_task in SOURCE_CASE_TASKS:
        raise ValueError(f"C {live_task} starts from scratch or an exact resume; checkpoint initialization is not supported")
    if saved_task or live_task:
        return frozen_contract(saved, live)

    def policy_abi(contract):
        model = {k: v for k, v in contract["model_abi"].items() if k != "xml_sha256"}
        if not {"nq", "nv", "nu", "names"} <= model.keys():
            raise ValueError("Policy initialization requires an explicit model joint ABI")
        env = contract["environment"]
        worker = contract.get("unified_worker", {})
        condition = ((worker["variant"], worker["whole_body"]) if "whole_body" in worker
                     else (env["variant"], env["moving"]))
        return (contract["action"], contract["observation"], model, contract["profile"], condition)

    if policy_abi(saved) != policy_abi(live):
        raise ValueError("Policy initialization requires identical action, observation and model joint ABI "
                         "for the same body and limb or stance condition (stage 0 cannot initialize progressive reach)")
    return saved


def _policy_source(c, operation):
    checkpoint = Path(c["checkpoint"]) if c.get("checkpoint") else None
    pin = c.get("checkpoint_state_sha256")
    manifest_pin = c.get("checkpoint_manifest_sha256")
    core = case_policy_task(c.get("whole_body", {})) == CORE_CONNECTED_TASK
    initial_policy = c.get("initial_policy", False)
    if type(initial_policy) is not bool or (initial_policy and (operation != "evaluate" or checkpoint is not None)):
        raise ValueError("initial_policy requires evaluation without a checkpoint")
    mode = c.get("checkpoint_mode", "resume")
    if mode not in ("resume", "initialize") or (mode == "initialize" and (operation != "train" or checkpoint is None)):
        raise ValueError("checkpoint_mode=initialize requires a training checkpoint")
    if checkpoint is not None:
        if not _sha256_pin(pin):
            raise ValueError("A checkpoint requires its explicit checkpoint_state_sha256 pin")
        if (core or manifest_pin is not None) and not _sha256_pin(manifest_pin):
            raise ValueError("A core or manifest-pinned checkpoint requires its explicit checkpoint_manifest_sha256 pin")
    elif pin is not None or manifest_pin is not None or (operation == "evaluate" and not initial_policy):
        raise ValueError("Frozen evaluation requires a checkpoint or initial_policy; pins require a checkpoint")
    return checkpoint, pin, mode


def _sha256_pin(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


_LEARNER_COUNTERS = ("step", "accepted", "rejected", "rollouts", "environment_transitions",
                     "bc_attempts", "bc_accepted", "bc_samples")


def _learner_counters(policy):
    return {k: int(getattr(policy, k)) for k in _LEARNER_COUNTERS}


def _validate_core_checkpoint(learner, cfg, contracts, provenance, costs, policy_sha256):
    """Check committed learner counts separately from work discarded by this job."""
    worker = contracts["unified_worker"]
    samples = _integer(worker.get("nworld"), "saved world count", 1, 4096) * _integer(
        worker.get("rollout_horizon"), "saved rollout horizon")
    proposals = cfg.epochs * cfg.minibatches
    if not isinstance(provenance, dict) or (provenance.get("teacher_free") is not True
            or "stance_bc_lineage" in provenance or provenance.get("whole_body") != worker["whole_body"]
            or worker["whole_body"].get("eval_bank") != "train"):
        raise ValueError("Invalid core teacher-free training lineage")
    current = _learner_counters(learner)
    start = provenance.get("start_learner_counters")
    if not isinstance(start, dict) or start.keys() != current.keys():
        raise ValueError("Missing core checkpoint start counts")
    for row in (start, current):
        for key, val in row.items():
            _integer(val, f"core checkpoint {key}", 0, 2**31 - 1)
        if (row["step"] != row["accepted"] + row["rejected"] or row["step"] != row["rollouts"] * proposals
                or row["environment_transitions"] != row["rollouts"] * samples
                or any(row[key] for key in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Inconsistent core learner counts")
    elapsed = float(learner.simulated_seconds)
    if (any(start[k] > current[k] for k in current) or int(learner.opt_state[1][0].count) != current["accepted"]
            or not math.isfinite(elapsed) or elapsed < 0. or (not current["rollouts"] and elapsed != 0.)):
        raise ValueError("Inconsistent core committed learner counts")
    parent = provenance.get("initialization")
    if not isinstance(parent, dict) or parent.get("teacher_free") is not True:
        raise ValueError("Missing core checkpoint initialization lineage")
    path, manifest_pin, state_pin, policy_pin = (parent.get(k) for k in
        ("path", "manifest_sha256", "state_sha256", "policy_sha256"))
    if (not _sha256_pin(policy_pin)
            or (path is None and (manifest_pin is not None or state_pin is not None or any(start.values())))
            or (path is not None and (not isinstance(path, str) or not Path(path).is_absolute()
                 or not _sha256_pin(manifest_pin) or not _sha256_pin(state_pin)))
            or (start["accepted"] == current["accepted"] and policy_pin != policy_sha256)):
        raise ValueError("Invalid core checkpoint initialization lineage")
    if not isinstance(costs, dict):
        raise ValueError("Missing core checkpoint job counts")
    for key in ("evaluation_interactions", "BC_samples", "BC_heldout_samples", "BC_interactions",
                "BC_native_intervals", "BC_optimizer_attempts", "BC_optimizer_accepted"):
        _integer(costs.get(key), f"core checkpoint {key}", 0, 0)
    for cost, count, slack in (("training_interactions", "environment_transitions", samples),
                               ("optimizer_attempts", "step", proposals), ("optimizer_accepted", "accepted", proposals),
                               ("optimizer_rejected", "rejected", proposals)):
        delta = current[count] - start[count]
        _integer(costs.get(cost), f"core checkpoint {cost}", delta, delta + slack)
    _integer(costs.get("actor_calls"), "core checkpoint actor calls", costs["training_interactions"],
             costs["training_interactions"])
    for key in ("native_intervals", "source_preparation_intervals"):
        _integer(costs.get(key), f"core checkpoint {key}", 0)
    if ((costs["training_interactions"] - (current["environment_transitions"] - start["environment_transitions"]))
            not in (0, samples) or costs["optimizer_attempts"] != costs["optimizer_accepted"] + costs["optimizer_rejected"]):
        raise ValueError("Inconsistent core checkpoint job counts")


def _fresh_policy_parameters(g, learner, source, cfg):
    params = dict(learner.params, **{k: source.params[k] for k in ("actor", "hidden", "log_std")})
    return learner._replace(params=params, opt_state=g.optimizer(cfg).init(params))


def _stance_bc_options(c, operation, checkpoint, checkpoint_mode):
    steps = _integer(c.get("stance_bc_steps", 0), "stance_bc_steps", 0)
    only = c.get("stance_bc_only", False)
    if type(only) is not bool or (only and not steps):
        raise ValueError("stance_bc_only must be a boolean and requires positive stance_bc_steps when true")
    if steps and (operation != "train" or "whole_body" not in c
                  or (checkpoint is not None and checkpoint_mode == "resume")):
        raise ValueError("stance_bc_steps requires whole-body training without an exact resume")
    return steps, only


def _evaluation_action(jax, jp, g, policy, obs, cfg, mode, key):
    if mode != "random":
        return g.infer(policy, obs, config=cfg, key=key if mode == "gaussian" else None)
    # Match policy_action's latent Gaussian scale, draw shape and inactive mask.
    std = jp.exp(jp.clip(policy.params["log_std"], -7., .5))
    action = jp.tanh(std * jax.random.normal(key, (obs.shape[0], *std.shape)))
    return action.at[:, cfg.active_actions:].set(0.)


def _scalars(group, prefix=""):
    for key, value in group.items():
        tag = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _scalars(value, f"{tag}/")
        elif type(value) in (int, float, bool):
            yield tag, value


def _job_rates(counts, elapsed):
    elapsed = max(elapsed, 1e-9)
    return dict(job_transitions_per_s=(counts["training_interactions"] + counts["evaluation_interactions"]) / elapsed,
                job_native_intervals_per_s=counts["native_intervals"] / elapsed)


def _episode_diagnostics(early, failure_bins):
    # Cumulative in decisions, and in simulated time expressed as nominal decision periods.
    return dict(completed_by_decision=dict(zip(map(str, _EARLY_DECISIONS), early[0])),
                completed_by_nominal_decision_periods=dict(zip(map(str, _EARLY_DECISIONS), early[1])),
                failure_codes=dict(zip([*map(str, range(1, _FAILURE_OVERFLOW)), "other"], failure_bins)))


def _diverse_progress(stance, provenance=None):
    progressive = stance["distribution"] == "progressive"
    initial_level = stance["difficulty"] if stance["distribution"] == "fixed" else 0
    if provenance is None:
        return dict(curriculum_level=initial_level, curriculum_streak=0)
    level = _integer(provenance.get("curriculum_level"), "curriculum_level", 0, stance["difficulty"])
    streak = _integer(provenance.get("curriculum_streak"), "curriculum_streak", 0, _DIVERSE_PROMOTION_STREAK - 1)
    if (not progressive and (level != initial_level or streak)
            or (level == stance["difficulty"] and streak)):
        raise ValueError("Inconsistent diverse-foot checkpoint curriculum")
    return dict(curriculum_level=level, curriculum_streak=streak)


def _advance_diverse_progress(progress, difficulty, qualification):
    level, streak = progress["curriculum_level"], progress["curriculum_streak"]
    completed = qualification["completed"]
    if (level < difficulty and completed >= _DIVERSE_PROMOTION_MIN_EPISODES
            and qualification["distinct_cases"] >= (2 if level else 1)):
        if qualification["successes"] / completed >= _DIVERSE_PROMOTION_MIN_SUCCESS_RATE:
            streak += 1
            if streak == _DIVERSE_PROMOTION_STREAK:
                level, streak = level + 1, 0
        else:
            streak = 0
    return dict(curriculum_level=level, curriculum_streak=streak)


def _goal_adaptive_counts(cases, provenance=None):
    keys = [str(case["case_id"]) for case in cases]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Adaptive goal control requires a nonempty table of unique case IDs")
    if provenance is None:
        return {key: dict(completed=0, successes=0) for key in keys}
    saved = provenance.get("goal_adaptive_counts")
    if not isinstance(saved, dict) or saved.keys() != set(keys):
        raise ValueError("Checkpoint adaptive goal counters must match the training case IDs")
    result = {}
    for key in keys:
        row = saved[key]
        if not isinstance(row, dict) or row.keys() != {"completed", "successes"}:
            raise ValueError("Invalid checkpoint adaptive goal counter")
        completed = _integer(row["completed"], "goal completed episodes", 0)
        result[key] = dict(completed=completed, successes=_integer(row["successes"], "goal successes", 0, completed))
    return result


def _advance_goal_adaptive_counts(counts, outcomes):
    if outcomes.keys() - counts.keys():
        raise ValueError("Adaptive goal rollout contains a case outside the training table")
    return {key: {field: count + outcomes.get(key, {}).get(field, 0) for field, count in row.items()}
            for key, row in counts.items()}


def _goal_adaptive_weights(cases, base_weights, counts, stage):
    if len(cases) != len(base_weights) or not all(math.isfinite(p) and p > 0 for p in base_weights):
        raise ValueError("Adaptive goal control requires positive default probabilities in case table order")
    total = math.fsum(base_weights)
    weights = [p / total for p in base_weights]
    # Preserve the carrier's aggregate earlier/current family mix. Within each
    # group, prioritize Laplace-smoothed non-success, with a floor of 10% of base.
    current_family = GOAL_STAGE_FAMILIES[stage]
    for current in (False, True):
        indices = [i for i, case in enumerate(cases) if (case["family"] == current_family) == current]
        if not indices:
            continue
        scores = []
        for i in indices:
            row = counts[str(cases[i]["case_id"])]
            n, s = row["completed"], row["successes"]
            scores.append(weights[i] * ((n - s + 1) / (n + 2)))
        mass, score_sum = math.fsum(weights[i] for i in indices), math.fsum(scores)
        for i, score in zip(indices, scores, strict=True):
            weights[i] = _GOAL_EXPLORATION_MIX * weights[i] + (1. - _GOAL_EXPLORATION_MIX) * mass * (score / score_sum)
    return weights


class _PositiveOnlyCarrier:
    # Do not let BC pick up a witness inherited from a different stance task.
    demonstration_action = None

    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)


def run(c, output):
    output = Path(output).resolve()
    operation = c["operation"]
    if operation not in ("train", "evaluate"):
        raise ValueError("Unified learning requires operation=train or evaluate")
    if c.get("rollout_backend", "optimized") != "optimized":
        raise ValueError("Unified learning requires the optimized rollout backend")
    from scripts.train_track_a import normalize_whole_body, validate_unified_layout
    stance = "whole_body" in c
    if stance:
        if "progressive_reach" in c:
            raise ValueError("whole_body and progressive_reach are mutually exclusive")
        c = dict(c, whole_body=normalize_whole_body(c["whole_body"]))
        validate_stance_job(c["whole_body"], c.get("unified_variant"), operation)
    if c.get("task") in CASE_TASK_PRESETS and c.get("whole_body", {}).get("task") != c["task"]:
        raise ValueError(f"{c['task']} requires its explicit whole_body condition")
    validate_unified_layout(c.get("unified_layout", "compact_anchor"), operation, condition=c.get("whole_body"))
    checkpoint, pin, checkpoint_mode = _policy_source(c, operation)
    case_task = case_policy_task(c.get("whole_body", {}))
    if case_task in SOURCE_CASE_TASKS:
        if checkpoint_mode == "initialize":
            raise ValueError(f"C {case_task} starts from scratch or an exact resume; checkpoint initialization is not supported")
        if c.get("stance_bc_steps") or c.get("stance_bc_only") or c.get("stance_bc_features") is not None:
            raise ValueError(f"C {case_task} does not support stance BC")
    if c.get("initial_std_groups") is not None and (not stance or checkpoint is not None):
        raise ValueError("initial_std_groups requires a fresh whole-body policy without a checkpoint")
    bc_steps, bc_only = _stance_bc_options(c, operation, checkpoint, checkpoint_mode)
    profiles = _profiles(c) if operation == "evaluate" else []
    nworld = _integer(c.get("nworld", 6), "nworld", 1, 4096)
    seed = _integer(c.get("seed", 0), "seed", 0, 2**32 - 1)
    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    with ExitStack() as stack:
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            stack.callback(signal.signal, sig, signal.signal(sig, request_stop))
        return _run_job(c, output, operation, checkpoint, pin, checkpoint_mode, profiles, nworld, seed,
                        lambda: stop, stack, bc_steps=bc_steps, bc_only=bc_only)


def _stance_carrier(layout, variant, stance, nworld, seed):
    task = stance["task"]
    if task in CONNECTED_CASE_TASKS:
        if task == CORE_CONNECTED_TASK:
            from boulder_v1.c_core_connected_env import CCoreConnectedEnv as ConnectedEnv
        else:
            from boulder_v1.c_connected_env import CConnectedEnv as ConnectedEnv
        from boulder_v1.c_connected_fixture import build_connected_fixture

        fixture = build_connected_fixture()
        return fixture.cm, ConnectedEnv(fixture, nworld, family=stance["goal_family"],
                                        eval_bank=stance["eval_bank"], seed=seed)
    if task == RELEASE_TASK:
        from boulder_v1.c_release_env import CReleaseEnv
        from boulder_v1.c_release_fixture import build_c_release_fixture

        fixture = build_c_release_fixture()
        return fixture.cm, CReleaseEnv(fixture, nworld, family=stance["goal_family"],
                                       eval_bank=stance["eval_bank"], seed=seed)
    if task == SUPPORT_TASK:
        from boulder_v1.c_goal_tasks import build_fixture
        from boulder_v1.c_support_env import CSupportEnv

        cm, fixture = build_fixture(layout, "baseline")
        if stance["goal_family"] == "hand_support":
            from boulder_v1.c_hand_support_env import CHandSupportEnv

            return cm, CHandSupportEnv(cm, nworld, fixture=fixture, eval_bank=stance["eval_bank"], seed=seed)
        return cm, CSupportEnv(cm, nworld, fixture=fixture, family=stance["goal_family"],
                               eval_bank=stance["eval_bank"], seed=seed)
    if task == GOAL_CONTROL_TASK:
        from boulder_v1.c_goal_env import CGoalEnv
        from boulder_v1.c_goal_tasks import build_fixture

        cm, fixture = build_fixture(layout, stance["capability"])
        # Adaptive weights change at worker rollout boundaries, not the carrier's static case table.
        distribution = "mixed" if stance["distribution"] == "adaptive" else stance["distribution"]
        return cm, CGoalEnv(cm, nworld, fixture=fixture, seed=seed, family=stance["goal_family"],
                            distribution=distribution, eval_bank=stance["eval_bank"],
                            difficulty=stance["difficulty"], retention=stance.get("retention", GOAL_DEFAULT_RETENTION))

    from boulder_v1.unified_contact import build_contact_model
    from boulder_v1.unified_layouts import make_unified_layout

    if task == TRANSFER_TASK:
        from boulder_v1.c_transfer_env import CTransferEnv

        cm = build_contact_model(make_unified_layout(layout), variant, shoe="toe-v1")
        return cm, CTransferEnv(cm, nworld, family=stance["goal_family"], eval_bank=stance["eval_bank"], seed=seed)

    settings = dict(stance)
    shoe = settings.pop("shoe", "stock")
    cm = build_contact_model(make_unified_layout(layout), variant, **({"shoe": shoe} if shoe != "stock" else {}))
    if task == "landing":
        from boulder_v1.c_landing_env import CLandingEnv
        env = CLandingEnv(cm, nworld, **settings)
    elif task == "foot_motion":
        from boulder_v1.c_foot_motion_env import CFootMotionEnv
        env = CFootMotionEnv(cm, nworld, **settings)
    elif task == DIVERSE_FOOT_TASK:
        from boulder_v1.c_diverse_env import CDiverseFootEnv
        env = CDiverseFootEnv(cm, nworld, **settings, seed=seed)
    elif task == ACTIVE_REFERENCE_TASK:
        from boulder_v1.c_active_reference_env import CActiveReferenceEnv
        settings.pop("task")  # The carrier's parent expects its historical task name.
        env = CActiveReferenceEnv(cm, nworld, **settings, seed=seed)
    else:
        from boulder_v1.whole_body_env import WholeBodyEnv
        env = WholeBodyEnv(cm, nworld, **settings)
    return cm, env


def _run_job(c, output, operation, checkpoint, pin, checkpoint_mode, profiles, nworld, seed, stopping, stack,
             *, bc_steps=0, bc_only=False):
    stance = c.get("whole_body")
    case_task = case_policy_task(stance or {})
    release = case_task == RELEASE_TASK
    core = case_task == CORE_CONNECTED_TASK
    manifest_pin = c.get("checkpoint_manifest_sha256")
    saved_manifest = snapshot = None
    if checkpoint is not None and manifest_pin is None:
        # Preserve the historical state-only source path; core never reaches it.
        saved_manifest = json.loads((checkpoint / "manifest.json").read_text())
        if _contract_case_task(saved_manifest["contracts"]) != case_task:
            raise ValueError("Checkpoints cannot cross the stance task's policy ABI")
    precision = os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
    if precision != "highest":
        raise ValueError("Unified PPO requires JAX_DEFAULT_MATMUL_PRECISION=highest")
    import jax
    import jax.numpy as jp
    import numpy as np

    from boulder_v1 import gpu_fast_rollout as fast, gpu_learning as g
    from boulder_v1.schema import Limb
    from boulder_v1.tensorboard_logger import TensorBoardLogger
    from boulder_v1.unified_body import Variant
    from boulder_v1.unified_contact import build_contact_model
    from boulder_v1.unified_layouts import make_unified_layout

    if checkpoint is not None and manifest_pin is not None:
        snapshot = g.read_checkpoint(checkpoint, expected_manifest_sha256=manifest_pin, expected_state_sha256=pin)
        saved_manifest = snapshot.manifest
        if _contract_case_task(saved_manifest["contracts"]) != case_task:
            raise ValueError("Checkpoints cannot cross the stance task's policy ABI")

    jax.config.update("jax_default_matmul_precision", precision)
    started = time.monotonic()
    counts = dict(training_interactions=0, evaluation_interactions=0, optimizer_attempts=0,
                  optimizer_accepted=0, optimizer_rejected=0, native_intervals=0, actor_calls=0,
                  source_preparation_intervals=0, BC_samples=0, BC_heldout_samples=0,
                  BC_interactions=0, BC_native_intervals=0, BC_optimizer_attempts=0, BC_optimizer_accepted=0)
    events = stack.enter_context((output / "events.jsonl").open("x"))
    tb = stack.enter_context(TensorBoardLogger(output / "tb"))

    def log(event, **values):
        row = dict(event=event, elapsed_s=time.monotonic() - started, **values)
        line = json.dumps(row, allow_nan=False)
        events.write(line + "\n")
        events.flush()
        print(line, flush=True)
        atomic_json(output / "progress.json", dict(counts=counts, latest=row))

    if jax.default_backend() != "gpu":
        raise RuntimeError("Actual GPU default backend required, no CPU fallback")
    log("gpu_initialized", devices=[str(d) for d in jax.devices()])
    variant = Variant(c["unified_variant"])
    layout_name = c.get("unified_layout", "compact_anchor")
    case_tracked = case_task is not None
    fixed_cases = case_task in FIXED_CASE_TASKS
    diverse = case_task in DIVERSE_CASE_TASKS
    goal = case_task == GOAL_CONTROL_TASK
    progressive = diverse and stance["distribution"] == "progressive"
    adaptive = goal and operation == "train" and stance["distribution"] == "adaptive"
    if goal and operation == "evaluate" and saved_manifest is not None:
        validate_stance_job(stance, variant.value, operation,
                            saved_condition=saved_manifest["contracts"]["unified_worker"]["whole_body"])
    reach = None
    if stance is not None:
        cm, env = _stance_carrier(layout_name, variant, stance, nworld, seed)
        curriculum = {"whole_body": stance}
        condition = dict(whole_body=stance, seed=seed, nworld=nworld)
        width = _CASE_ACTION_WIDTHS.get(case_task, g.WHOLE_BODY_ACTION_SIZE)
        expected_actions = width, width
        if not release and env.contracts["environment"].get("task") not in (
                (WHOLE_BODY_TASK, CORE_CONNECTED_TASK) if core else (WHOLE_BODY_TASK,)):
            raise ValueError("Invalid whole-body stance task contract")
        if fixed_cases:
            _validate_fixed_action_contract(env.contracts, case_task)
    else:
        from boulder_v1.unified_learning_env import UnifiedLearningEnv

        layout = make_unified_layout(layout_name)
        limb = Limb(c.get("limb", "LEFT_HAND"))
        if "progressive_reach" in c:
            from boulder_v1.progressive_curriculum import ReachConfig
            reach = ReachConfig.parse(c["progressive_reach"], variant=variant.value, layout=layout.name, moving=limb.value)
        curriculum = {"progressive_reach": reach.as_dict()} if reach is not None else {}
        cm = build_contact_model(layout, variant)
        env = UnifiedLearningEnv(cm, nworld, moving=tuple(Limb).index(limb),
                                 **({"reach": reach} if reach is not None else {}))
        condition = dict(limb=limb.value)
        expected_actions = g.ACTION_SIZE, 10
    physics_dt = float(cm.native.opt.timestep)
    decision_dt = float(env.decision_dt)
    horizon_steps = _integer(env.horizon_steps, "environment horizon_steps")
    observation_size = _integer(env.observation_size, "observation size")
    names = tuple(env.metric_names)
    case_index = names.index("case") if case_tracked else None
    # Case is a categorical identifier, never an averaged physical metric.
    metric_indices = tuple(i for i in range(len(names)) if i != case_index)
    if ((env.action_size, env.active_actions) != expected_actions
            or env.contracts["observation"]["size"] != observation_size
            or not math.isfinite(physics_dt) or physics_dt <= 0
            or not math.isfinite(decision_dt) or decision_dt <= 0
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Invalid unified learning ABI")
    decision_intervals = round(decision_dt / physics_dt)
    identity = dict(variant=variant.value, layout=layout_name, **condition,
                    model_sha256=cm.model_sha256, decision_dt=decision_dt, horizon_steps=horizon_steps,
                    active_actions=env.active_actions, metric_names=list(names), matmul_precision=precision)
    if case_tracked and operation == "train":
        identity["rollout_horizon"] = _integer(c.get("rollout_horizon", horizon_steps), "rollout_horizon")
    # Preserve the historical pre-admission contract, including the declared 0
    # for source-preparation cost. Actual cost is accounted for separately.
    contracts = json.loads(json.dumps(dict(env.contracts, unified_worker=identity), allow_nan=False))
    saved = saved_manifest["contracts"] if saved_manifest is not None else None
    progress = None
    if case_tracked and saved is not None and checkpoint_mode == "resume" and operation == "train":
        saved_worker = saved["unified_worker"]
        if any(saved_worker.get(k) != identity[k] for k in ("nworld", "seed", "rollout_horizon")):
            raise ValueError("Exact resume requires the saved seed, world count and rollout horizon")
        if (goal or fixed_cases) and any(saved_worker.get(k) != identity[k] for k in ("layout", "whole_body")):
            label = "C goal control" if goal else f"C {case_task}"
            raise ValueError(f"Exact resume requires the saved {label} condition and layout")
    if diverse:
        progress = _diverse_progress(stance)
        if saved_manifest is not None and checkpoint_mode == "resume":
            saved_stance = saved["unified_worker"]["whole_body"]
            provenance = saved_manifest.get("curriculum") or {}
            if provenance.get("whole_body") != saved_stance:
                raise ValueError("Checkpoint is missing its diverse-foot curriculum condition")
            saved_progress = _diverse_progress(saved_stance, provenance)
            if operation == "train":
                if saved_stance != stance:
                    raise ValueError("Exact resume requires the saved diverse-foot condition")
                progress = saved_progress
            elif progressive:
                progress["curriculum_level"] = min(saved_progress["curriculum_level"], stance["difficulty"])
    if saved is not None and checkpoint_mode == "initialize" and not diverse:
        initialization_contract(saved, contracts)  # Reject cross-ABI transfer before running physics.
    preparation_at = time.monotonic()
    log("physical_preparation_started", **identity)
    initial = env.initial(curriculum_level=progress["curriculum_level"]) if progressive else env.initial()
    if adaptive:
        goal_cases = env.curriculum_report["cases"]
        goal_base_weights = np.asarray(env.case_weights).tolist()
        provenance = (saved_manifest.get("curriculum") or {}) if saved is not None and checkpoint_mode == "resume" else None
        goal_counts = _goal_adaptive_counts(goal_cases, provenance)
        goal_weights = _goal_adaptive_weights(goal_cases, goal_base_weights, goal_counts, stance["difficulty"])
        progress = dict(goal_adaptive_counts=goal_counts)
    # The release controller advances at rate coordinate 30 == 0; no learned action is needed for feedback.
    positive = np.zeros(env.action_size, dtype=np.float32) if release else np.asarray(env.positive_action)
    positive_shapes = ((env.action_size,), (nworld, env.action_size)) if case_tracked else ((env.action_size,),)
    if positive.shape not in positive_shapes or not np.isfinite(positive).all() or np.any(abs(positive) > 1.):
        raise ValueError("Invalid normalized positive action from the unified carrier")
    source_cost = env.contracts.get("GPU_source_preparation_intervals")
    if source_cost is not None:
        counts["source_preparation_intervals"] = _integer(source_cost, "source preparation intervals", 0)
    if reach is not None or stance is not None:
        # Admission may finalize start-bank metadata. The work performed to
        # admit it is an external cost, not part of the checkpoint condition.
        admitted = dict(env.contracts, unified_worker=identity)
        if "GPU_source_preparation_intervals" in contracts:
            admitted["GPU_source_preparation_intervals"] = contracts["GPU_source_preparation_intervals"]
        else:
            admitted.pop("GPU_source_preparation_intervals", None)
        contracts = json.loads(json.dumps(admitted, allow_nan=False))

    def finite(*values):
        result = jp.asarray(True)
        for value in jax.tree.leaves(values):
            result = result & jp.isfinite(value).all()
        return result

    def finite_state(state):
        d = state.dynamics.data
        elapsed = state.elapsed
        valid = (finite(state.obs, state.reward, elapsed, state.episode_metrics, d.qpos, d.qvel,
                        d.time, state.dynamics.anchors) & jp.all(elapsed >= 0.)
                 & jp.all((d.eq_active == 0) | (d.eq_active == 1)))
        if case_tracked:
            case = state.episode_metrics[:, case_index]
            valid &= jp.all((case >= 0) & (case == jp.floor(case)))
            if fixed_cases:
                valid &= jp.all(jp.any(case[:, None] == fixed_case_ids, axis=1))
        return valid

    if (initial.obs.shape != (nworld, observation_size)
            or initial.episode_metrics.shape != (nworld, len(names))
            or initial.done.shape != (nworld,)):
        raise ValueError("Initial state does not match the batched carrier ABI")
    source_cases = {}
    if fixed_cases:
        ids, fixed_report = _fixed_case_cohort(env.curriculum_report, np.asarray(initial.episode_metrics[:, case_index]).tolist(),
                                              stance, layout_name, evaluate=operation == "evaluate")
        fixed_case_ids = jp.asarray(ids)
        if case_task in SOURCE_CASE_TASKS:
            source_cases = {str(row["case_id"]): {k: row[k] for k in ("case_id", "family", "layout", "split")}
                            for row in fixed_report["cases"]}
    if not bool(finite_state(initial)) or bool(jp.any(initial.done | initial.operational_abort)):
        raise RuntimeError("Unified initial state is nonfinite, terminal, or operationally aborted")
    if core:
        contracts["normalization"] = g.frozen_identity_contract(observation_size)
    (output / "model.xml").write_bytes(cm.xml.encode("utf-8"))
    preparation = dict(positive_action=positive.tolist(), seconds=time.monotonic() - preparation_at)
    if stance is None:
        preparation["positive_gate"] = "passed"
        touch_semantics = ("actual assembled palm/hold contact and non-separating relative normal velocity"
                           if variant == Variant.DIRECTIONAL else
                           "near-gap palm-site and collider proximity (up to 1 mm); physical touch not required")
    else:
        preparation["initial_state_admitted"] = True
        if getattr(env, "reset_bank_report", None) is not None:
            preparation["reset_bank"] = env.reset_bank_report
        if case_tracked:
            preparation.update(curriculum_report=fixed_report if fixed_cases else env.curriculum_report, **(progress or {}))
        if goal:
            preparation["curriculum_dynamics"] = dict(stage=stance["difficulty"] if stance["distribution"] != "fixed" else None,
                stage_source="configured", resampling="carrier_on_reset", automatic_promotion=False, adaptive_weights=adaptive)
            if adaptive:
                preparation["curriculum_dynamics"].update(weight_update="training_rollout_boundary",
                    case_ids=[case["case_id"] for case in goal_cases], exploration_mix=_GOAL_EXPLORATION_MIX,
                    first_rollout_reset_case_weights=goal_weights)
        touch_semantics = "not applicable to whole-body stance"
    atomic_json(output / "environment.json", dict(contracts=contracts, preparation=preparation, nworld=nworld,
                                                  capture_touch_semantics=touch_semantics))
    log("physical_preparation", **preparation)

    overrides = {key: c[key] for key in ("learning_rate", "initial_std", "initial_std_groups", "entropy_coefficient", "gamma",
                 "gae_lambda", "epochs", "minibatches") if c.get(key) is not None}
    initial_identity = dict(path=None, state_sha256=None, teacher_free=True)
    bc_lineage = []
    fresh_cfg = dict(learning_rate=.0002, initial_std=.5, entropy_coefficient=.005,
                     gamma=.995, gae_lambda=.975, epochs=2, minibatches=2,
                     discount_dt=decision_dt, active_actions=env.active_actions) | overrides
    if stance is not None:
        fresh_cfg["action_size"] = env.action_size
    if core:
        fresh_cfg["normalization"] = g.FROZEN_IDENTITY
    if checkpoint is not None:
        expected = contracts
        if operation == "evaluate":
            expected = frozen_contract(saved, contracts)
        elif checkpoint_mode == "initialize":
            expected = initialization_contract(saved, contracts)
        if snapshot is not None:
            restored, saved_cfg, manifest = g.restore_checkpoint(snapshot, expected_contracts=expected)
        else:
            restored, saved_cfg, manifest = g.load_checkpoint(checkpoint, expected_contracts=expected,
                                                              expected_state_sha256=pin)
        if (saved_cfg.mode != "scratch" or saved_cfg.active_actions != env.active_actions
                or restored.params["log_std"].shape != (env.action_size,)):
            raise ValueError("Checkpoint is not unified PPO")
        provenance = manifest.get("curriculum") or {}
        if core:
            _validate_core_checkpoint(restored, saved_cfg, expected, provenance, manifest.get("external_cost_totals"),
                                      manifest["policy_sha256"])
        else:
            bc_lineage = provenance.get("stance_bc_lineage", [])
            bc_used = any(int(getattr(restored, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples"))
            if (not isinstance(bc_lineage, list) or provenance.get("teacher_free", True) is not (not bc_lineage)
                    or (bc_lineage and stance is None) or bool(bc_lineage) != bc_used):
                raise ValueError("Checkpoint stance BC lineage is inconsistent")
        initial_identity.update(path=str(checkpoint.absolute()), state_sha256=pin, teacher_free=not bc_lineage)
        if manifest_pin is not None:
            initial_identity["manifest_sha256"] = manifest_pin
        if core:
            initial_identity["policy_sha256"] = manifest["policy_sha256"]
        if checkpoint_mode == "initialize":
            cfg = g.PPOConfig(**fresh_cfg)
            if saved_cfg.actor_mean_bound != cfg.actor_mean_bound:
                raise ValueError("Policy initialization requires matching latent mean semantics")
            learner = _fresh_policy_parameters(g, g.init_learner(observation_size, seed=seed, config=cfg), restored, cfg)
            if bc_lineage:
                learner = learner._replace(bc_attempts=restored.bc_attempts, bc_accepted=restored.bc_accepted,
                                           bc_samples=restored.bc_samples)
            initial_identity.update(mode="parameters_only", seed=seed, transferred=["actor", "hidden", "log_std"],
                                    reset=["critic", "observation_stats", "optimizer", "rng", "counters"])
            log("checkpoint_parameters_initialized", **initial_identity)
        else:
            learner, cfg = restored, saved_cfg
            if cfg.discount_dt != decision_dt or replace(cfg, **overrides) != cfg:
                raise ValueError("A checkpoint job cannot change the saved PPO configuration")
            if operation == "train" and reach is not None and (
                    (manifest.get("curriculum") or {}).get("progressive_reach") != curriculum["progressive_reach"]):
                raise ValueError("Exact resume requires the saved progressive reach configuration")
            log("checkpoint_restored", **initial_identity)
            if operation == "evaluate" and reach is not None:
                log("frozen_reach_condition", saved=expected["environment"].get("reach"),
                    evaluated=contracts["environment"].get("reach"), start_bank_digest_may_vary=True)
    else:
        cfg = g.PPOConfig(**fresh_cfg)
        learner = g.init_learner(observation_size, seed=seed, config=cfg)
        if core:
            initial_identity.update(manifest_sha256=None,
                                    policy_sha256=g.normalized_policy_sha256(learner, config=cfg, contracts=contracts))
        if operation == "evaluate":
            initial_identity.update(mode="seeded_initial_policy", seed=seed)

    config_report = cfg.to_manifest_config()
    if checkpoint is None:
        log("learner_initialized", seed=seed, config=config_report)

    baseline = _learner_counters(learner)
    final_checkpoint = None
    final_identity = None
    planned_updates = 0
    last_training = None
    reports = []
    warm_samples = warm_intervals = 0
    warm_rollout_s = warm_update_s = 0.
    bc_report = None

    if bc_steps:
        from boulder_v1 import stance_imitation as bc

        features = c.get("stance_bc_features", "full")
        if features not in ("full", "clock"):
            raise ValueError("Unknown stance cloning feature scope")
        clock_index = env.elapsed_clock_index if features == "clock" else None
        log("stance_bc_started", optimizer_steps=bc_steps, only=bc_only, features=features)
        try:
            data, collection = bc.collect(_PositiveOnlyCarrier(env) if case_tracked else env, initial,
                                          physics_dt=physics_dt, finite_state=finite_state,
                                          counts=counts, stopping=stopping)
            if collection is not None:
                counts.update(BC_samples=collection["train_samples"], BC_heldout_samples=collection["heldout_samples"])
                log("stance_bc_collected", **collection)
                if not counts["BC_samples"]:
                    raise RuntimeError("No guard-validated stance demonstration reached .50 s of true skill")
                artifact = bc.archive(output / "stance-demonstrations.npz", data)
                candidate, fit = bc.fit(learner, cfg, data, steps=bc_steps, counts=counts, stopping=stopping,
                                        clock_index=clock_index)
                if candidate is not None:
                    learner = candidate
                    bc_report = dict(collection, **fit, archive=artifact)
                    bc_lineage = [*bc_lineage, bc_report]
                    tb.log_scalars(0, dict(_scalars(bc_report, "stance_bc/")))
                    log("stance_bc_fitted", **bc_report)
        except (RuntimeError, ValueError) as exc:
            log("stance_bc_rejected", reason=str(exc))
            raise

    def save():
        nonlocal final_checkpoint, final_identity
        path = output / f"checkpoint-{int(learner.rollouts):010d}"
        if final_checkpoint == str(path):
            return
        provenance = dict(teacher_free=not bc_lineage, initialization=initial_identity, **curriculum)
        if progress is not None:
            provenance.update(progress)
        if goal:
            provenance["curriculum_dynamics"] = preparation["curriculum_dynamics"]
        if bc_lineage:
            provenance["stance_bc_lineage"] = bc_lineage
        if core:
            provenance["start_learner_counters"] = baseline
            _validate_core_checkpoint(learner, cfg, contracts, provenance, counts,
                                      g.normalized_policy_sha256(learner, config=cfg, contracts=contracts))
        manifest = g.save_checkpoint(path, learner, config=cfg, contracts=contracts, curriculum=provenance,
                                     external_cost_totals=counts)
        final_checkpoint = str(path)
        pins = dict(state_sha256=manifest["state_sha256"])
        if core:
            pins.update(manifest_sha256=g.checkpoint_manifest_sha256(manifest),
                        policy_sha256=manifest["policy_sha256"])
            final_identity = dict(path=final_checkpoint, **pins)
        atomic_json(output / "latest.json", dict(checkpoint=final_checkpoint, counts=counts, **pins))
        log("checkpoint", path=final_checkpoint, teacher_free=not bc_lineage, **pins)

    def warm_rates():
        if not warm_samples:
            return {}
        return dict(warm_ppo_transitions_per_s=warm_samples / warm_update_s,
                    warm_rollout_transitions_per_s=warm_samples / warm_rollout_s,
                    warm_rollout_native_intervals_per_s=warm_intervals / warm_rollout_s)

    if operation == "train" and bc_only and bc_report is not None:
        save()
    elif operation == "train" and not bc_only and (not bc_steps or bc_report is not None):
        horizon = _integer(c.get("rollout_horizon", horizon_steps), "rollout_horizon")
        every = _integer(c.get("checkpoint_every", 4), "checkpoint_every")
        samples = nworld * horizon
        budget = c.get("max_transitions")
        if budget is not None:
            cap = _integer(budget, "max_transitions") // samples
            if not cap:
                raise ValueError("max_transitions must allow one full rollout (nworld * rollout_horizon)")
        else:
            cap = None
        planned_updates = _integer(c.get("updates", cap if cap is not None else 1), "updates")
        if cap is not None:
            planned_updates = min(cap, planned_updates)
        if (baseline["environment_transitions"] + planned_updates * samples > np.iinfo(np.int32).max
                or baseline["step"] + planned_updates * cfg.epochs * cfg.minibatches > np.iinfo(np.int32).max):
            raise ValueError("Training plan would overflow learner counters")
        update = fast.make_ppo_epoch_updater(g, cfg, samples)

        class Carrier:
            # Preserve terminal metrics and guard results across autoresets, without
            # carrying the full Warp data history back to the host.
            def __init__(self, curriculum_level, case_weights):
                self.curriculum_level = curriculum_level
                self.case_weights = case_weights

            def step(self, current, action):
                after = env.step(current.state, action)
                done = after.done
                total = current.terminal_metrics + jp.sum(jp.where(done[:, None], after.episode_metrics, 0.), axis=0)
                decisions, intervals, returns = current.age
                age = (decisions + 1, intervals + jp.rint(after.elapsed / physics_dt).astype(jp.int32),
                       returns + after.reward)
                totals = current.completed_totals + jp.stack([jp.where(done, x, 0).sum() for x in age])
                limits = jp.asarray(_EARLY_DECISIONS)[None, :]
                early = jp.stack([(done[:, None] & (age[0][:, None] <= limits)).sum(axis=0),
                                  (done[:, None] & (age[1][:, None] <= limits * decision_intervals)).sum(axis=0)])
                saturated = (jp.abs(action[:, :env.active_actions]) >= _SATURATION_THRESHOLD).sum()
                case_records, index = current.case_records, current.index
                valid = current.finite & finite_state(after) & finite(action)
                if case_tracked:
                    case = after.episode_metrics[:, case_index]
                    valid &= jp.all(case == current.state.episode_metrics[:, case_index])
                    success = after.terminated & after.success & (after.failure == 0)
                    outcome = jp.where(after.failure != 0, -1, success.astype(jp.int32))
                    case_records = case_records.at[index].set(jp.stack(
                        (jp.where(done, case.astype(jp.int32), -1), current.reset_levels, outcome), axis=1))
                    index += 1
                return _RolloutCarry(after, total, valid,
                                     current.aborts + jp.sum(after.operational_abort, dtype=jp.int32),
                                     tuple(jp.where(done, 0, x) for x in age), totals,
                                     current.early_counts + early, current.saturated + saturated,
                                     case_records, current.reset_levels, index)

            def reset_done(self, after):
                if progressive:
                    state = env.reset_done(after.state, curriculum_level=self.curriculum_level)
                    return after._replace(state=state, reset_levels=jp.where(
                        after.done, self.curriculum_level, after.reset_levels))
                if adaptive:
                    return after._replace(state=env.reset_done(after.state, case_weights=self.case_weights))
                return after._replace(state=env.reset_done(after.state))

        @jax.jit
        def collect(state, policy, age, reset_levels, curriculum_level, case_weights):
            if not core:
                policy = policy._replace(stats=g.update_stats(policy.stats, state.obs))
            start = _RolloutCarry(state, jp.zeros_like(state.episode_metrics[0]), jp.asarray(True),
                                  jp.asarray(0, jp.int32), age, jp.zeros(3, state.reward.dtype),
                                  jp.zeros((2, len(_EARLY_DECISIONS)), jp.int32), jp.asarray(0, jp.int32),
                                  jp.empty((horizon, nworld, 3), jp.int32) if case_tracked else (),
                                  reset_levels, jp.asarray(0, jp.int32))
            end, policy, rollout = g.collect_rollout(Carrier(curriculum_level, case_weights), start, policy, horizon, cfg)
            rounded_intervals = jp.rint(rollout.duration / physics_dt)
            failure_idx = jp.where((rollout.failure > 0) & (rollout.failure < _FAILURE_OVERFLOW),
                                   rollout.failure - 1, _FAILURE_OVERFLOW - 1).astype(jp.int32)
            failure_idx = jp.where(rollout.reset_mask & (rollout.failure != 0), failure_idx, _FAILURE_OVERFLOW)
            failure_bins = jp.zeros(_FAILURE_OVERFLOW, jp.int32).at[failure_idx.ravel()].add(1, mode="drop")
            summary = dict(finite=end.finite & finite_state(end.state) & finite(
                               policy.stats, rollout, end.terminal_metrics, end.completed_totals, end.age),
                           aborts=end.aborts + jp.sum(end.state.operational_abort, dtype=jp.int32),
                           episode_resets=rollout.reset_mask.sum(),
                           success_episodes=(rollout.reset_mask & rollout.success).sum(),
                           failure_episodes=(rollout.reset_mask & (rollout.failure != 0)).sum(),
                           truncated_episodes=(rollout.reset_mask & ~rollout.terminated).sum(),
                           mean_reward=rollout.reward.mean(), simulated_seconds=rollout.duration.sum(),
                           native_intervals=rounded_intervals.sum(), terminal_totals=end.terminal_metrics,
                            completed_totals=end.completed_totals, early_counts=end.early_counts,
                            failure_bins=failure_bins, action_saturation_rate=end.saturated / (samples * env.active_actions))
            return end.state, policy, rollout, end.age, end.reset_levels, end.case_records, summary

        @jax.jit
        def make_batch(rollout, stats):
            batch = g.rollout_batch(rollout, stats, cfg)
            return batch, finite(batch)

        def reject(cycle, reason, aborts=0):
            log("ppo_guard_rejected", cycle=cycle, reason=reason, operational_aborts=aborts)
            save()  # Only the previous, fully validated learner is committed.
            raise RuntimeError(reason)

        state = initial
        age = (jp.zeros(nworld, jp.int32), jp.zeros(nworld, jp.int32), jp.zeros_like(state.reward))
        reset_levels = jp.full(nworld, progress["curriculum_level"] if diverse else stance.get("difficulty", 0),
                               jp.int32) if case_tracked else ()
        for cycle in range(1, planned_updates + 1):
            if stopping():
                break
            before = time.monotonic()
            level = jp.asarray(progress["curriculum_level"], jp.int32) if progressive else ()
            weights = jp.asarray(goal_weights, dtype=env.case_weights.dtype) if adaptive else ()
            state, candidate, rollout, age, reset_levels, case_records, raw = collect(state, learner, age, reset_levels, level, weights)
            physical = {k: np.asarray(v).tolist() for k, v in jax.device_get(raw).items()}
            rollout_s = time.monotonic() - before
            counts["training_interactions"] += samples
            counts["actor_calls"] += samples
            intervals = physical.pop("native_intervals")
            if math.isfinite(intervals) and intervals >= 0:
                counts["native_intervals"] += int(intervals)
            aborts = physical.pop("aborts")
            if aborts or not physical.pop("finite") or not math.isfinite(physical["simulated_seconds"]):
                reject(cycle, "Operational abort or nonfinite rollout; discarded before PPO", aborts)
            if core:
                try:
                    g.validate_frozen_identity_stats(candidate.stats, observation_size)
                except ValueError as exc:
                    reject(cycle, str(exc))
            if stopping():
                log("rollout_discarded", cycle=cycle, reason="signal before optimizer")
                break
            batch, batch_finite = make_batch(rollout, candidate.stats)
            if not bool(batch_finite):
                reject(cycle, "Nonfinite PPO batch; discarded before optimizer")
            if stopping():
                log("rollout_discarded", cycle=cycle, reason="signal before optimizer")
                break
            candidate, raw = update(candidate, batch)
            metrics = {k: np.asarray(v).item() for k, v in jax.device_get(raw).items()}
            counts["optimizer_attempts"] += metrics["attempts"]
            counts["optimizer_accepted"] += metrics["accepted_count"]
            counts["optimizer_rejected"] += metrics["rejected_count"]
            if not metrics["all_finite"] or not all(map(math.isfinite, metrics.values())):
                reject(cycle, "Nonfinite fused PPO proposal; discarded learner update")
            if core:
                try:
                    g.validate_frozen_identity_stats(candidate.stats, observation_size)
                except ValueError as exc:
                    reject(cycle, str(exc))

            completed = physical["episode_resets"]
            terminal = physical.pop("terminal_totals")
            decisions, duration, returns = physical.pop("completed_totals")
            physical.update(_episode_diagnostics(physical.pop("early_counts"), physical.pop("failure_bins")),
                            action_saturation_threshold=_SATURATION_THRESHOLD)
            if completed:
                physical.update(success_rate=physical["success_episodes"] / completed,
                                completed_mean_decisions=decisions / completed,
                                completed_mean_simulated_seconds=duration * physics_dt / completed,
                                completed_mean_return=returns / completed)
            if case_tracked:
                records = np.asarray(case_records).reshape(-1, 3)
                records = records[records[:, 0] >= 0]
                by_case = {}
                for case in np.unique(records[:, 0]):
                    outcomes = records[records[:, 0] == case, 2]
                    by_case[str(case)] = dict(completed=int(outcomes.size), successes=int((outcomes == 1).sum()),
                                              guard_failures=int((outcomes == -1).sum()))
                    if source_cases:
                        by_case[str(case)].update(source_cases[str(case)])
                physical["cases"] = by_case
                if progressive:
                    active_level = progress["curriculum_level"]
                    # Do not credit episodes created under a previous level on promotion.
                    current = records[records[:, 1] == active_level]
                    qualification = dict(completed=int(current.shape[0]), distinct_cases=int(np.unique(current[:, 0]).size),
                                         successes=int((current[:, 2] == 1).sum()))
                    progress = _advance_diverse_progress(progress, stance["difficulty"], qualification)
                    physical["curriculum"] = dict(rollout_level=active_level, qualification=qualification, **progress)
                elif adaptive:
                    try:
                        next_counts = _advance_goal_adaptive_counts(goal_counts, by_case)
                    except ValueError as exc:
                        reject(cycle, str(exc))
                    next_weights = _goal_adaptive_weights(goal_cases, goal_base_weights, next_counts, stance["difficulty"])
                    physical["curriculum"] = dict(preparation["curriculum_dynamics"], rollout_reset_case_weights=goal_weights,
                                                  next_reset_case_weights=next_weights)
                    goal_counts, goal_weights = next_counts, next_weights
                    progress = dict(goal_adaptive_counts=goal_counts)
                elif goal:
                    physical["curriculum"] = preparation["curriculum_dynamics"]
            learner = candidate._replace(rollouts=candidate.rollouts + 1,
                environment_transitions=candidate.environment_transitions + samples,
                simulated_seconds=candidate.simulated_seconds + physical["simulated_seconds"])
            episode_metrics = {names[i]: terminal[i] / completed for i in metric_indices} if completed else {}
            seconds = max(time.monotonic() - before, 1e-9)
            rollout_s = max(rollout_s, 1e-9)
            if cycle > 1:  # First fixed-shape update includes JIT/capture.
                warm_samples += samples
                warm_intervals += int(intervals)
                warm_rollout_s += rollout_s
                warm_update_s += seconds
            throughput = dict(ppo_transitions_per_s=samples / seconds,
                              rollout_transitions_per_s=samples / rollout_s,
                              rollout_native_intervals_per_s=intervals / rollout_s,
                              **warm_rates(), **_job_rates(counts, time.monotonic() - started))
            last_training = dict(cycle=cycle, seconds=seconds, mean_reward=physical["mean_reward"],
                                 task_summary=dict(physical, episode_metrics=episode_metrics),
                                 episode_metrics=episode_metrics, optimizer_metrics=metrics, throughput_summary=throughput)
            tb.log_scalars(int(learner.environment_transitions), dict(_scalars(
                dict(physical=physical, episode=episode_metrics, learner=metrics, throughput=throughput))))
            log("ppo_update", **last_training)
            if cycle % every == 0 or stopping():
                save()
        save()

    elif operation == "evaluate":
        modes = _EVAL_MODES + (_WITNESS_MODES if stance is not None else ())

        @jax.jit
        def advance(state, policy, key, mode, decision):
            key, draw = jax.random.split(key)
            # Switch the policy action, not the physics graph, across profiles.
            actions = tuple(lambda m=m: _evaluation_action(jax, jp, g, policy, state.obs, cfg, m, draw)
                            for m in _EVAL_MODES)
            if stance is not None:
                demonstration = getattr(env, "demonstration_action", None)
                witness = demonstration(decision) if not case_tracked and callable(demonstration) else positive
                actions += (lambda: jp.broadcast_to(jp.asarray(witness, dtype=policy.params["log_std"].dtype),
                                                    (nworld, env.action_size)),
                            lambda: jp.zeros((nworld, env.action_size), dtype=policy.params["log_std"].dtype))
            action = jax.lax.switch(mode, actions)
            after = env.step(state, jp.where(state.done[:, None], 0., action))
            saturated = ((~state.done[:, None]) & (jp.abs(action[:, :env.active_actions]) >= _SATURATION_THRESHOLD)).sum()
            valid = finite(action) & finite_state(after)
            if case_tracked:
                valid &= jp.all(after.episode_metrics[:, case_index] == state.episode_metrics[:, case_index])
            return after, key, valid, saturated, action

        def frame(state):
            d = state.dynamics.data
            fields = dict(qpos=d.qpos, time=d.time, anchors=state.dynamics.anchors, eq_active=d.eq_active)
            if stance is not None:
                if (trace_fields := getattr(env, "trace_fields", None)) is not None:
                    fields.update(trace_fields(state))
                if case_tracked:
                    fields["case"] = state.episode_metrics[:, case_index]
            elif hasattr(env, "target_id"):
                # Unified observations contain the measured limb force vectors
                # in world coordinates, scaled by 850 N. No render-time solves.
                fields["force_world_N"] = 850. * state.obs[:, -24:-12].reshape(nworld, 4, 3)
                fields["peak_support_slip_mps"] = state.episode_metrics[:, names.index("peak_foot_slip_mps")]
            return {k: np.asarray(v).copy() for k, v in fields.items()}

        picked = None
        examples = {}
        latent_std = np.exp(np.clip(np.asarray(learner.params["log_std"])[:env.active_actions], -7., .5)).tolist()
        for profile in profiles:
            if stopping():
                break
            mode = profile["mode"]
            mode_index = modes.index(mode)
            key = jax.random.PRNGKey(profile.get("seed", 0))
            state = initial
            trace = [frame(state)] if c.get("save_all_traces") or mode in ("mean", *_WITNESS_MODES) else []
            active = np.ones(nworld, dtype=bool)
            successes = np.zeros(nworld, dtype=bool)
            failures = np.zeros(nworld, dtype=np.asarray(state.failure).dtype)
            terminated = np.zeros(nworld, dtype=bool)
            returns, duration = np.zeros(nworld), np.zeros(nworld)
            decisions = np.zeros(nworld, dtype=int)
            intervals = np.zeros(nworld, dtype=int)
            episode_metrics = np.asarray(state.episode_metrics).copy()
            profile_started = time.monotonic()
            first_step_s, first_calls, first_intervals = 0., 0, 0
            saturated_total = 0
            action_delta_sum = action_delta_count = tracking_sum = 0.
            previous_action = None
            for step in range(horizon_steps):
                if stopping() or not active.any():
                    break
                state, key, valid, saturated, action = advance(state, learner, key, mode_index, step)
                calls = int(active.sum())
                counts["evaluation_interactions"] += calls
                if mode not in _WITNESS_MODES:
                    counts["actor_calls"] += calls
                reward, elapsed, done, success, failure, terminal, aborts, physical, valid, saturated = jax.device_get((
                    state.reward, state.elapsed, state.done, state.success, state.failure, state.terminated,
                    state.operational_abort, state.episode_metrics, valid, saturated))
                if aborts.any() or not bool(valid):
                    log("evaluation_guard_rejected", label=profile["label"], operational_aborts=int(aborts.sum()))
                    raise RuntimeError("Operational abort or nonfinite frozen transition")
                step_intervals = np.rint(elapsed[active] / physics_dt).astype(int)
                step_interval_count = int(step_intervals.sum())
                counts["native_intervals"] += step_interval_count
                saturated_total += int(saturated)
                returns[active] += reward[active]
                duration[active] += elapsed[active]
                decisions[active] += 1
                intervals[active] += step_intervals
                successes[active], failures[active], terminated[active] = success[active], failure[active], terminal[active]
                episode_metrics[active] = physical[active]
                if stance is not None and not (goal or fixed_cases) and hasattr(env, "action_map"):
                    commands, tracking = jax.device_get((action @ env.action_map.T,
                        state.reference - state.dynamics.data.qpos[:, env.qadr]))
                    tracking_sum += float(np.abs(tracking[active]).mean(axis=1).sum())
                    if previous_action is not None:
                        action_delta_sum += float(np.abs(commands[active, :27] - previous_action[active, :27]).mean(axis=1).sum())
                        action_delta_count += calls
                    previous_action = commands
                if trace:
                    trace.append(frame(state))
                active &= ~done
                if step == 0:
                    first_step_s = time.monotonic() - profile_started
                    first_calls, first_intervals = calls, step_interval_count

            seconds = max(time.monotonic() - profile_started, 1e-9)
            calls, native_intervals = int(decisions.sum()), int(intervals.sum())
            throughput = dict(evaluation_transitions_per_s=calls / seconds,
                              evaluation_native_intervals_per_s=native_intervals / seconds,
                              **_job_rates(counts, time.monotonic() - started))
            if calls > first_calls:
                warm_s = max(seconds - first_step_s, 1e-9)
                throughput.update(warm_evaluation_transitions_per_s=(calls - first_calls) / warm_s,
                                  warm_evaluation_native_intervals_per_s=(native_intervals - first_intervals) / warm_s)
            completed = ~active
            failure_values = failures[completed & (failures != 0)]
            failure_idx = np.where((failure_values > 0) & (failure_values < _FAILURE_OVERFLOW),
                                   failure_values - 1, _FAILURE_OVERFLOW - 1).astype(int)
            failure_bins = np.bincount(failure_idx, minlength=_FAILURE_OVERFLOW).tolist()
            early = [[int((completed & (decisions <= limit)).sum()) for limit in _EARLY_DECISIONS],
                     [int((completed & (intervals <= limit * decision_intervals)).sum()) for limit in _EARLY_DECISIONS]]
            summary = dict(episodes=nworld, completed=int(completed.sum()), successes=int(successes.sum()),
                           success_rate=float(successes.mean()), failures=int(np.count_nonzero(failures)),
                           mean_return=float(returns.mean()), mean_simulated_seconds=float(duration.mean()),
                           action_saturation_threshold=_SATURATION_THRESHOLD, **_episode_diagnostics(early, failure_bins))
            if calls:
                summary["action_saturation_rate"] = saturated_total / (calls * env.active_actions)
                if previous_action is not None:
                    summary["mean_abs_hinge_tracking_error_rad"] = tracking_sum / calls
                    if action_delta_count:
                        summary["mean_abs_normalized_motor_command_change_per_decision"] = action_delta_sum / action_delta_count
            completed_means = {}
            def averaged_metrics(mask):
                mean = episode_metrics[mask].mean(axis=0, dtype=np.float64).tolist()
                return {names[i]: mean[i] for i in metric_indices}

            if completed.any():
                summary.update(completed_mean_decisions=float(decisions[completed].mean()),
                               completed_mean_simulated_seconds=float(duration[completed].mean()),
                               completed_mean_return=float(returns[completed].mean()))
                completed_means = averaged_metrics(completed)
            means = averaged_metrics(slice(None))
            rows = [dict(world=i, done=not bool(active[i]), success=bool(successes[i]), failure=int(failures[i]),
                         terminated=bool(terminated[i]), decisions=int(decisions[i]), return_sum=float(returns[i]),
                         simulated_seconds=float(duration[i]), episode_metrics=dict(zip(names, physical.tolist())))
                    for i, physical in enumerate(episode_metrics)]
            report = dict(profile=profile, checkpoint=initial_identity, stats_adaptation=False, optimizer_updates=0,
                           complete=not bool(active.any()), summary=summary, episode_metrics=means, rows=rows,
                           completed_episode_metrics=completed_means, throughput_summary=throughput)
            bank_report = getattr(env, "reset_bank_report", None)
            if case_tracked or bank_report is not None:
                cases = (episode_metrics[:, case_index].astype(int) if case_tracked else np.asarray(bank_report["lane_cases"]))
                report["reset_cases"] = {}
                for case in np.unique(cases):
                    mask = cases == case
                    report["reset_cases"][str(case)] = dict(lanes=int(mask.sum()), completed=int((mask & completed).sum()),
                        success=int((mask & successes).sum()), guard_failures=int((mask & (failures != 0)).sum()))
                    if case_tracked and (mask & completed).any():
                        report["reset_cases"][str(case)]["completed_episode_metrics"] = averaged_metrics(mask & completed)
                    if source_cases:
                        report["reset_cases"][str(case)].update(source_cases[str(case)])
                for row, case in zip(rows, cases, strict=True):
                    row["reset_case"] = int(case)
                    if source_cases:
                        row.update(source_cases[str(case)])
            if mode in ("gaussian", "random"):
                report["latent_std"] = latent_std
            if trace:
                world = int(np.flatnonzero(successes)[0]) if successes.any() else 0
                length = int(decisions[world]) + 1
                if picked is None or (successes[world] and not picked[0]):
                    picked = (bool(successes[world]), report, world, trace[:length])
                if c.get("save_all_traces"):
                    for label, mask in (("success", completed & successes), ("failure", completed & ~successes)):
                        name = f"{mode}-{label}"
                        if name not in examples and mask.any():
                            example = int(np.flatnonzero(mask)[0])
                            examples[name] = (report, example, trace[:int(decisions[example]) + 1])
                        if case_tracked and mask.any():
                            for case in np.unique(cases[mask]):
                                case_name = f"{profile['label']}-{label}-case-{case}"
                                example = int(np.flatnonzero(mask & (cases == case))[0])
                                examples[case_name] = (report, example, trace[:int(decisions[example]) + 1])
            reports.append(report)
            atomic_json(output / "evaluation.json", reports)
            tb.log_scalars(int(learner.environment_transitions), dict(_scalars(
                dict(summary, episode=means, completed_episode=completed_means, throughput=throughput,
                     **({"cases": report["reset_cases"]} if case_tracked else {})),
                f"eval/{profile['label']}/")))
            log("evaluation", label=profile["label"], complete=report["complete"], **summary,
                 **({"cases": report["reset_cases"]} if case_tracked else {}))
        def save_trace(folder, world, trace):
            arrays = {k: np.stack([snapshot[k][world] for snapshot in trace]) for k in trace[0]}
            if hasattr(env, "target_geom"):
                arrays["target_geom"] = np.asarray(env.target_geom)
            elif stance is None and hasattr(env, "target_id"):
                arrays["target_geom"] = np.asarray(cm.native.geom(int(cm.hold_geoms[env.target_id])).name)
            with (folder / "unified-trace.npz").open("xb") as stream:
                np.savez_compressed(stream, **arrays)

        if picked is not None:
            _, report, world, trace = picked
            save_trace(output, world, trace)
            report.update(trace="unified-trace.npz", trace_world=world, trace_frames=len(trace))
            for label, (record, example, frames) in examples.items():
                folder = output / f"example-{label}"
                folder.mkdir()
                (folder / "model.xml").write_bytes(cm.xml.encode("utf-8"))
                save_trace(folder, example, frames)
                record.setdefault("trace_examples", {})[label] = dict(
                    directory=folder.name, world=example, frames=len(frames))
            atomic_json(output / "evaluation.json", reports)

    current = _learner_counters(learner)
    interrupted = stopping()
    elapsed_s = time.monotonic() - started
    result = dict(complete=not interrupted, status=("interrupted_checkpointed" if final_checkpoint else "interrupted")
                  if interrupted else "completed", counts=counts, final_checkpoint=final_checkpoint,
                  initial_checkpoint=initial_identity, rollout_backend="unified_mjx_warp", config=config_report,
                  contracts=contracts, capture_touch_semantics=touch_semantics,
                  elapsed_s=elapsed_s, planned_updates=planned_updates,
                  throughput_summary=dict(**_job_rates(counts, elapsed_s), **warm_rates()),
                  last_training=last_training, evaluations=reports, cumulative_learner_counters=current,
                  fresh_learner_counter_deltas={k: v - baseline[k] for k, v in current.items()})
    result.update(teacher_free=not bc_lineage, stance_bc=bc_report, stance_bc_lineage=bc_lineage)
    if core:
        result["final_checkpoint_identity"] = final_identity
        result["policy_sha256"] = (final_identity or initial_identity)["policy_sha256"]
    if case_tracked:
        result.update(curriculum_report=preparation["curriculum_report"], **(progress or {}))
    if goal:
        result["curriculum_dynamics"] = preparation["curriculum_dynamics"]
    atomic_json(output / "result.json", result)
    log("finished", status=result["status"])
    return result
