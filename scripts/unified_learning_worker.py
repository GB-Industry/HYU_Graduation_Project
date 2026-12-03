"""One unified attachment or stance condition per local GPU job.

Frozen jobs run the policy mean and may add seeded Gaussian and matched-std
random passes. Checkpoints resume on fresh admitted physics state.
"""

from contextlib import ExitStack
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import re
import signal
import time
from typing import NamedTuple

from scripts.local_training_runner import atomic_json
from scripts.train_track_a import DIVERSE_FOOT_TASK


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
_DIVERSE_PROMOTION_STREAK = 2
_DIVERSE_PROMOTION_MIN_EPISODES = 4
_DIVERSE_PROMOTION_MIN_SUCCESS_RATE = .8


def _diverse_contract(contract):
    return contract.get("unified_worker", {}).get("whole_body", {}).get("task") == DIVERSE_FOOT_TASK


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
    def policy_abi(contract):
        out = {**contract, "model_abi": dict(contract["model_abi"]),
               "environment": dict(contract["environment"]), "unified_worker": dict(contract["unified_worker"])}
        worker_geometry = ("layout", "model_sha256")
        if "whole_body" in out["unified_worker"]:
            worker_geometry += ("nworld", "seed")
            condition = dict(out["unified_worker"]["whole_body"])
            condition.pop("reset_bank", None)
            if condition.get("task") == "foot_motion":
                for key, field in (("motion_duration", "motion_duration_s"), ("motion_distance", "motion_distance_m")):
                    condition.pop(key, None)
                    out["environment"].pop(field, None)
            if _diverse_contract(contract):
                for key in _DIVERSE_SAMPLING_SETTINGS:
                    condition.pop(key, None)
                # Only the diverse-foot sampling metadata may differ. Require the
                # same calibrated model and simulator/controller contracts.
                out["environment"].pop("curriculum", None)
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


def initialization_contract(saved, live):
    """Allow a new condition only when learned coordinates still mean the same thing."""
    if _diverse_contract(saved) or _diverse_contract(live):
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
    initial_policy = c.get("initial_policy", False)
    if type(initial_policy) is not bool or (initial_policy and (operation != "evaluate" or checkpoint is not None)):
        raise ValueError("initial_policy requires evaluation without a checkpoint")
    mode = c.get("checkpoint_mode", "resume")
    if mode not in ("resume", "initialize") or (mode == "initialize" and (operation != "train" or checkpoint is None)):
        raise ValueError("checkpoint_mode=initialize requires a training checkpoint")
    if checkpoint is not None:
        if not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin):
            raise ValueError("A checkpoint requires its explicit checkpoint_state_sha256 pin")
    elif pin is not None or (operation == "evaluate" and not initial_policy):
        raise ValueError("Frozen evaluation requires a checkpoint or initial_policy; pins require a checkpoint")
    return checkpoint, pin, mode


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
    from scripts.train_track_a import normalize_whole_body, validate_diverse_foot_job, validate_unified_layout
    stance = "whole_body" in c
    if stance:
        if "progressive_reach" in c:
            raise ValueError("whole_body and progressive_reach are mutually exclusive")
        c = dict(c, whole_body=normalize_whole_body(c["whole_body"]))
        validate_diverse_foot_job(c["whole_body"], c.get("unified_variant"), operation)
    if c.get("task") == DIVERSE_FOOT_TASK and c.get("whole_body", {}).get("task") != DIVERSE_FOOT_TASK:
        raise ValueError("diverse_foot requires its explicit whole_body condition")
    validate_unified_layout(c.get("unified_layout", "compact_anchor"), operation, whole_body=stance,
                            stance_task=c["whole_body"]["task"] if stance else None)
    checkpoint, pin, checkpoint_mode = _policy_source(c, operation)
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


def _run_job(c, output, operation, checkpoint, pin, checkpoint_mode, profiles, nworld, seed, stopping, stack,
             *, bc_steps=0, bc_only=False):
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
    from scripts.train_track_a import WHOLE_BODY_TASK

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
    layout = make_unified_layout(c.get("unified_layout", "compact_anchor"))
    stance = c.get("whole_body")
    diverse = stance is not None and stance["task"] == DIVERSE_FOOT_TASK
    progressive = diverse and stance["distribution"] == "progressive"
    saved_manifest = (json.loads((checkpoint / "manifest.json").read_text())
                      if checkpoint is not None and (diverse or operation == "evaluate" or checkpoint_mode == "initialize")
                      else None)
    if saved_manifest is not None and _diverse_contract(saved_manifest["contracts"]) != diverse:
        raise ValueError("Checkpoints cannot cross the diverse_foot policy ABI")
    reach = None
    if stance is not None:
        from boulder_v1.whole_body_env import WholeBodyEnv

        settings = dict(stance)
        shoe = settings.pop("shoe", "stock")
        cm = build_contact_model(layout, variant, **({"shoe": shoe} if shoe != "stock" else {}))
        if stance["task"] == "landing":
            from boulder_v1.c_landing_env import CLandingEnv
            env = CLandingEnv(cm, nworld, **settings)
        elif stance["task"] == "foot_motion":
            from boulder_v1.c_foot_motion_env import CFootMotionEnv
            env = CFootMotionEnv(cm, nworld, **settings)
        elif diverse:
            from boulder_v1.c_diverse_env import CDiverseFootEnv
            env = CDiverseFootEnv(cm, nworld, **settings, seed=seed)
        else:
            env = WholeBodyEnv(cm, nworld, **settings)
        curriculum = {"whole_body": stance}
        condition = dict(whole_body=stance, seed=seed, nworld=nworld)
        expected_actions = g.WHOLE_BODY_ACTION_SIZE, g.WHOLE_BODY_ACTION_SIZE
        if env.contracts["environment"].get("task") != WHOLE_BODY_TASK:
            raise ValueError("Invalid whole-body stance task contract")
    else:
        from boulder_v1.unified_learning_env import UnifiedLearningEnv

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
    case_index = names.index("case") if diverse else None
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
    identity = dict(variant=variant.value, layout=layout.name, **condition,
                    model_sha256=cm.model_sha256, decision_dt=decision_dt, horizon_steps=horizon_steps,
                    active_actions=env.active_actions, metric_names=list(names), matmul_precision=precision)
    if diverse and operation == "train":
        identity["rollout_horizon"] = _integer(c.get("rollout_horizon", horizon_steps), "rollout_horizon")
    # Preserve the historical pre-admission contract, including the declared 0
    # for source-preparation cost. Actual cost is accounted for separately.
    contracts = json.loads(json.dumps(dict(env.contracts, unified_worker=identity), allow_nan=False))
    saved = saved_manifest["contracts"] if saved_manifest is not None else None
    progress = None
    if diverse:
        if saved is not None and checkpoint_mode == "resume" and operation == "train":
            if any(saved["unified_worker"].get(k) != identity[k] for k in ("nworld", "seed", "rollout_horizon")):
                raise ValueError("Diverse-foot resume requires the saved seed, world count and rollout horizon")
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
    positive = np.asarray(env.positive_action)
    positive_shapes = ((env.action_size,), (nworld, env.action_size)) if diverse else ((env.action_size,),)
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
        if diverse:
            case = state.episode_metrics[:, case_index]
            valid &= jp.all((case >= 0) & (case == jp.floor(case)))
        return valid

    if (initial.obs.shape != (nworld, observation_size)
            or initial.episode_metrics.shape != (nworld, len(names))
            or initial.done.shape != (nworld,)):
        raise ValueError("Initial state does not match the batched carrier ABI")
    if not bool(finite_state(initial)) or bool(jp.any(initial.done | initial.operational_abort)):
        raise RuntimeError("Unified initial state is nonfinite, terminal, or operationally aborted")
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
        if diverse:
            preparation.update(curriculum_report=env.curriculum_report, **progress)
        touch_semantics = "not applicable to whole-body stance"
    atomic_json(output / "environment.json", dict(contracts=contracts, preparation=preparation, nworld=nworld,
                                                  capture_touch_semantics=touch_semantics))
    log("physical_preparation", **preparation)

    overrides = {key: c[key] for key in ("learning_rate", "initial_std", "entropy_coefficient", "gamma",
                 "gae_lambda", "epochs", "minibatches") if c.get(key) is not None}
    initial_identity = dict(path=None, state_sha256=None, teacher_free=True)
    bc_lineage = []
    fresh_cfg = dict(learning_rate=.0002, initial_std=.5, entropy_coefficient=.005,
                     gamma=.995, gae_lambda=.975, epochs=2, minibatches=2,
                     discount_dt=decision_dt, active_actions=env.active_actions) | overrides
    if stance is not None:
        fresh_cfg["action_size"] = env.action_size
    if checkpoint is not None:
        expected = contracts
        if operation == "evaluate":
            expected = frozen_contract(saved, contracts)
        elif checkpoint_mode == "initialize":
            expected = initialization_contract(saved, contracts)
        restored, saved_cfg, manifest = g.load_checkpoint(checkpoint, expected_contracts=expected)
        if manifest["state_sha256"] != pin:
            raise ValueError("Explicit checkpoint pin mismatch")
        if (saved_cfg.mode != "scratch" or saved_cfg.active_actions != env.active_actions
                or restored.params["log_std"].shape != (env.action_size,)):
            raise ValueError("Checkpoint is not unified PPO")
        provenance = manifest.get("curriculum") or {}
        bc_lineage = provenance.get("stance_bc_lineage", [])
        bc_used = any(int(getattr(restored, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples"))
        if (not isinstance(bc_lineage, list) or provenance.get("teacher_free", True) is not (not bc_lineage)
                or (bc_lineage and stance is None)
                or bool(bc_lineage) != bc_used):
            raise ValueError("Checkpoint stance BC lineage is inconsistent")
        initial_identity.update(path=str(checkpoint.absolute()), state_sha256=pin, teacher_free=not bc_lineage)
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
        if operation == "evaluate":
            initial_identity.update(mode="seeded_initial_policy", seed=seed)

    config_report = asdict(cfg)
    if stance is not None:
        config_report["action_size"] = env.action_size
    if checkpoint is None:
        log("learner_initialized", seed=seed, config=config_report)

    def counters(policy):
        return {k: int(getattr(policy, k)) for k in ("step", "accepted", "rejected", "rollouts", "environment_transitions",
                                                    "bc_attempts", "bc_accepted", "bc_samples")}

    baseline = counters(learner)
    final_checkpoint = None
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
            data, collection = bc.collect(_PositiveOnlyCarrier(env) if diverse else env, initial,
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
        nonlocal final_checkpoint
        path = output / f"checkpoint-{int(learner.rollouts):010d}"
        if final_checkpoint == str(path):
            return
        provenance = dict(teacher_free=not bc_lineage, initialization=initial_identity, **curriculum)
        if progress is not None:
            provenance.update(progress)
        if bc_lineage:
            provenance["stance_bc_lineage"] = bc_lineage
        manifest = g.save_checkpoint(path, learner, config=cfg, contracts=contracts, curriculum=provenance,
                                     external_cost_totals=counts)
        final_checkpoint = str(path)
        atomic_json(output / "latest.json", dict(checkpoint=final_checkpoint,
                    state_sha256=manifest["state_sha256"], counts=counts))
        log("checkpoint", path=final_checkpoint, state_sha256=manifest["state_sha256"], teacher_free=not bc_lineage)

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
            def __init__(self, curriculum_level):
                self.curriculum_level = curriculum_level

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
                if diverse:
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
                return after._replace(state=env.reset_done(after.state))

        @jax.jit
        def collect(state, policy, age, reset_levels, curriculum_level):
            policy = policy._replace(stats=g.update_stats(policy.stats, state.obs))
            start = _RolloutCarry(state, jp.zeros_like(state.episode_metrics[0]), jp.asarray(True),
                                  jp.asarray(0, jp.int32), age, jp.zeros(3, state.reward.dtype),
                                  jp.zeros((2, len(_EARLY_DECISIONS)), jp.int32), jp.asarray(0, jp.int32),
                                  jp.empty((horizon, nworld, 3), jp.int32) if diverse else (),
                                  reset_levels, jp.asarray(0, jp.int32))
            end, policy, rollout = g.collect_rollout(Carrier(curriculum_level), start, policy, horizon, cfg)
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
        reset_levels = jp.full(nworld, progress["curriculum_level"], jp.int32) if diverse else ()
        for cycle in range(1, planned_updates + 1):
            if stopping():
                break
            before = time.monotonic()
            level = jp.asarray(progress["curriculum_level"], jp.int32) if progressive else ()
            state, candidate, rollout, age, reset_levels, case_records, raw = collect(state, learner, age, reset_levels, level)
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

            learner = candidate._replace(rollouts=candidate.rollouts + 1,
                environment_transitions=candidate.environment_transitions + samples,
                simulated_seconds=candidate.simulated_seconds + physical["simulated_seconds"])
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
            if diverse:
                records = np.asarray(case_records).reshape(-1, 3)
                records = records[records[:, 0] >= 0]
                by_case = {}
                for case in np.unique(records[:, 0]):
                    outcomes = records[records[:, 0] == case, 2]
                    by_case[str(case)] = dict(completed=int(outcomes.size), successes=int((outcomes == 1).sum()),
                                              guard_failures=int((outcomes == -1).sum()))
                physical["cases"] = by_case
                if progressive:
                    active_level = progress["curriculum_level"]
                    # Do not credit episodes created under a previous level on promotion.
                    current = records[records[:, 1] == active_level]
                    qualification = dict(completed=int(current.shape[0]), distinct_cases=int(np.unique(current[:, 0]).size),
                                         successes=int((current[:, 2] == 1).sum()))
                    progress = _advance_diverse_progress(progress, stance["difficulty"], qualification)
                    physical["curriculum"] = dict(rollout_level=active_level, qualification=qualification, **progress)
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
                witness = env.demonstration_action(decision) if not diverse and hasattr(env, "demonstration_action") else positive
                actions += (lambda: jp.broadcast_to(jp.asarray(witness, dtype=policy.params["log_std"].dtype),
                                                    (nworld, env.action_size)),
                            lambda: jp.zeros((nworld, env.action_size), dtype=policy.params["log_std"].dtype))
            action = jax.lax.switch(mode, actions)
            after = env.step(state, jp.where(state.done[:, None], 0., action))
            saturated = ((~state.done[:, None]) & (jp.abs(action[:, :env.active_actions]) >= _SATURATION_THRESHOLD)).sum()
            valid = finite(action) & finite_state(after)
            if diverse:
                valid &= jp.all(after.episode_metrics[:, case_index] == state.episode_metrics[:, case_index])
            return after, key, valid, saturated, action

        def frame(state):
            d = state.dynamics.data
            fields = dict(qpos=d.qpos, time=d.time, anchors=state.dynamics.anchors, eq_active=d.eq_active)
            if stance is not None:
                fields.update(env.trace_fields(state))
                if diverse:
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
                if stance is not None and hasattr(env, "action_map"):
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
            if diverse or bank_report is not None:
                cases = (episode_metrics[:, case_index].astype(int) if diverse else np.asarray(bank_report["lane_cases"]))
                report["reset_cases"] = {}
                for case in np.unique(cases):
                    mask = cases == case
                    report["reset_cases"][str(case)] = dict(lanes=int(mask.sum()), completed=int((mask & completed).sum()),
                        success=int((mask & successes).sum()), guard_failures=int((mask & (failures != 0)).sum()))
                    if diverse and (mask & completed).any():
                        report["reset_cases"][str(case)]["completed_episode_metrics"] = averaged_metrics(mask & completed)
                for row, case in zip(rows, cases, strict=True):
                    row["reset_case"] = int(case)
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
                        if diverse and mask.any():
                            for case in np.unique(cases[mask]):
                                case_name = f"{profile['label']}-{label}-case-{case}"
                                example = int(np.flatnonzero(mask & (cases == case))[0])
                                examples[case_name] = (report, example, trace[:int(decisions[example]) + 1])
            reports.append(report)
            atomic_json(output / "evaluation.json", reports)
            tb.log_scalars(int(learner.environment_transitions), dict(_scalars(
                dict(summary, episode=means, completed_episode=completed_means, throughput=throughput,
                     **({"cases": report["reset_cases"]} if diverse else {})),
                f"eval/{profile['label']}/")))
            log("evaluation", label=profile["label"], complete=report["complete"], **summary,
                **({"cases": report["reset_cases"]} if diverse else {}))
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

    current = counters(learner)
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
    if diverse:
        result.update(curriculum_report=preparation["curriculum_report"], **progress)
    atomic_json(output / "result.json", result)
    log("finished", status=result["status"])
    return result
