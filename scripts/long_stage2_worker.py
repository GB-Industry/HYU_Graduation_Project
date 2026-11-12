"""New-account bilateral Stage2 worker. Importing this module loads no backend.

The fixed, inventoried stage2_worker.py is trusted application source, loaded by
importlib into a PRIVATE namespace. Hooks below affect only that copy, never the
public legacy worker, engines, historical contracts, or checkpoint bytes. The
Fixed-source specializations retain the audited evaluator/reset procedures,
with the new finalization reserve and v7's own cold controller caches.
"""
from copy import deepcopy
from functools import cache, partial
import importlib.util
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_long_stage2_core", ROOT / "scripts/stage2_worker.py")
_long_stage2_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_long_stage2_core)
core = _long_stage2_core
FEET, TASK_GOALS = core.FEET, core.TASK_GOALS
HORIZON, INNER_DT, POLICY_PERIOD, STEPS = core.HORIZON, core.INNER_DT, core.POLICY_PERIOD, core.STEPS
OPERATIONS = core.OPERATIONS | {"import": "pose_opt", "monitor_probe": "pose_opt"}
BOOTSTRAP = ROOT / "outputs/macro2-weight-shift-stage2-v1/e52fe627a97e48ec947343a995932672"
PREVIOUS = ROOT / ("outputs/macro2-weight-shift-stage2-v1/da35785452844c4c81d642b8bf223426/"
    "checkpoint-0000000051")
REGISTRY = ROOT / "configs/macro2_bilateral_layouts_v1.json"
_read, _write, _sha, _digest = core._read, core._write, core._sha, core._digest
_producer, _historical, _checkpoint = core._producer, core._historical, core._checkpoint
column_metrics, task_success, competence = core.column_metrics, core.task_success, core.competence
unload_success, redistribution_success = core.unload_success, core.redistribution_success
video = core.video
# The same checkpoint/sealing reserve applies to frozen rollouts, not just PPO.
evaluate = partial(core.evaluate, minimum_headroom_s=420.)
core.evaluate = evaluate
POSITIVE_CONTROL_POLICY = core.POSITIVE_CONTROL_POLICY
POSITIVE_CONTROL_POLICY.update(id="bilateral_shift_settle_tracking_positive_v1", revision=1)
POSITIVE_CONTROL_POLICY["clearance_gate"].update(target_force_max_N=150., loaded_release_rate_fraction=1.,
    until_both_epochs_contact_absence=False)
POSITIVE_CONTROL_POLICY["clearance_gate"]["release_scope"] = "tracking_motor_release_not_physical_qualification"
_world_goal_policy = core._goal_policy


@cache
def _curriculum():
    from boulder_v1 import bilateral_layout
    return bilateral_layout


def _device():
    import jax
    import jax.numpy as jp
    from boulder_v1 import gpu_learning as g
    from boulder_v1.gpu_bilateral_shift_env import GpuBilateralShiftEnv
    from boulder_v1.gpu_bilateral_shift_env_v2 import GpuBilateralShiftEnv as RateEnv
    from boulder_v1.bilateral_layout import make_fixture
    from boulder_v1.bilateral_features import goal_lateral_sign
    return SimpleNamespace(jax=jax, jp=jp, g=g, Env=GpuBilateralShiftEnv, RateEnv=RateEnv,
        fixture=make_fixture, goal_lateral_sign=goal_lateral_sign)


def _task_goal(c, bank=None):
    goal = c["task_goal"]
    if goal not in TASK_GOALS:
        raise ValueError("Explicit bilateral task_goal required")
    return goal


def _bank_identity(bank, c):
    api = _curriculum()
    layout, metadata = bank["layout"], bank["fixture_metadata"]
    api.assert_layout_split([layout])
    xml_hash = core.hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
    if (bank["fixture"] != c["fixture"] or layout["region_id"] != c["layout_id"]
            or layout["randomization_seed"] != c.get("layout_seed")
            or metadata["scene"] != layout["scene"] or xml_hash != bank["model_xml_sha256"]
            or xml_hash != metadata["model_xml_sha256"] or xml_hash != layout["model_sha256"]
            or bank["physical_parameters"] != metadata["profile"]
            or _digest(metadata["profile"]) != layout["profile_sha256"]):
        raise ValueError("Exact V2 layout/seed/XML/profile bank binding mismatch")
    return layout


def load_bank(c, supervisor, *, validated=False):
    job = _producer(supervisor, c["bank_job"], ("pose_opt", "gpu_validate"))
    name = "validated-bank.json" if job["config"]["mode"] == "gpu_validate" else "bank.json"
    _producer(supervisor, job["id"], (job["config"]["mode"],), (name,))
    if (validated and name != "validated-bank.json"
            or job["config"].get("operation") not in ("import", "author", "validate")):
        raise ValueError("Require a sealed new-account bank/validation producer")
    bank = _read(Path(job["output"]) / name)
    _bank_identity(bank, c)
    return bank


def import_bank(c, budget, output, supervisor):
    """Byte-pinned pose import only, without historical execution or qualification."""
    budget.check()
    if c["layout_id"] != "anchor15" or c.get("layout_seed") is not None:
        raise ValueError("Historical poses may only bootstrap the exact unrandomized anchor")
    source = _historical(BOOTSTRAP / "validated-bank.json", supervisor)
    pins = {name: _sha(_historical(BOOTSTRAP / name, supervisor)) for name in
        ("validated-bank.json", "model.xml", "qualification.json", "supervisor.json")}
    bank = deepcopy(_read(source))
    old = deepcopy(bank.get("stage2_qualification", {}))
    metadata = bank["fixture_metadata"]
    api = _curriculum()
    layout = api.layout_candidate(metadata["scene"], c["layout_id"], c.get("layout_seed"))
    if layout["scene"] != metadata["scene"] or _sha(BOOTSTRAP / "model.xml") != bank["model_xml_sha256"]:
        raise ValueError("Bootstrap must preserve the exact original scene/XML")
    layout.update(model_sha256=bank["model_xml_sha256"], profile_sha256=_digest(metadata["profile"]))
    bank["layout"] = layout
    # Metadata is part of the new strict factory ABI, not a historical slope claim.
    metadata.pop("tread_slope_deg", None)
    metadata.update(api._geometry_metadata(layout))
    bank["historical_provenance"] = dict(source=str(source.relative_to(ROOT)), pins=pins,
        stage2_qualification=old, scope="historical_evidence_not_current_qualification")
    bank.pop("stage2_qualification", None)
    bank.pop("qualification", None)
    for item in (bank, metadata, *bank["starts"]):
        for key in tuple(item):
            if key.endswith(("_validated", "_qualified", "_gate")) and isinstance(item[key], bool):
                item[key] = False
        item.pop("validation_job", None)
    bank.update(physical_qualified=False, training_gate=False,
        stage2_task_qualifications=deepcopy(layout["stage2_task_qualifications"]),
        authoring=dict(optimizer_calls=0, scope="pinned_pose_import_no_dynamics_no_optimizer"))
    metadata.update(physical_validated=False, mjx_validated=False, native_steps=0)
    _bank_identity(bank, c)
    _write(output / "bank.json", bank)
    (output / "model.xml").write_text(metadata["mjcf_xml"])
    return dict(complete=True, status="IMPORTED_UNQUALIFIED", training_gate=False,
        physical_validated=False, unload_gate=False, RL_transitions=0, optimizer_updates=0,
        task_goal=_task_goal(c), historical_provenance=bank["historical_provenance"])


def author(c, budget, output, supervisor):
    bank = _curriculum().author_bank(c, budget)
    _bank_identity(bank, c)
    _write(output / "bank.json", bank)
    (output / "model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True, status="ADMISSION_ONLY", admitted_starts=len(bank["starts"]),
        authoring=bank["authoring"], training_gate=False, physical_validated=False,
        task_goal=_task_goal(c), unload_gate=False, RL_transitions=0)


def _split_guard(c, bank, supervisor):
    # Independent zero/positive feasibility probes do not expose a learned policy.
    if c["operation"] == "validate":
        return
    if c["operation"] == "native" and c.get("checkpoint_job") is None:
        return
    core_split_guard(c, bank, supervisor)
    if c["operation"] == "native" and bank["layout"]["partition"] == "test":
        selected = _read(Path(supervisor.directory)/"POLICY_SELECTED.json")
        if any(selected.get(k) != v for k, v in _checkpoint(c, supervisor).items()):
            raise ValueError("Native test rollouts require the exact frozen selected checkpoint")
    if (c["operation"] == "train" and c["phase"] == "anchor"
            and bank["layout"]["randomization_seed"] is not None):
        raise ValueError("Anchor phase requires the exact unrandomized anchor")


core_split_guard = core._split_guard


def _env(b, c, bank, split="all"):
    if c["operation"] in ("validate", "evaluate") and c["nworld"] not in (6, 8):
        raise ValueError("Bilateral validation/evaluation requires 6 or 8 alternating worlds")
    training = c["operation"] == "train"
    owner = b.RateEnv if c.get("model_variant") == "goal_relative_rates" else b.Env
    return owner(c["nworld"], bank, split="all" if training else split,
        fixture=c["fixture"], horizon_s=HORIZON, seed=c["seed"], perturb=c.get("perturb", False),
        target_foot="alternating", decimation=10, factory=partial(b.fixture, bank),
        reward_scale=.02, task_goal=_task_goal(c), **({"train_only": True} if training else {}))


def _initial(b, env, seed, offset=0, *, split=None):
    pool = [i for i, start in enumerate(env.starts) if split is None or start["split"] == split]
    if not pool:
        raise ValueError("No explicit validation start indices")
    indices = b.jp.asarray(pool)[(b.jp.arange(env.nworld) // 2 + offset) % len(pool)]
    keys = b.jax.vmap(lambda i: b.jax.random.fold_in(b.jax.random.PRNGKey(seed), i))(b.jp.arange(env.nworld))
    state = env._make_state(indices, keys, b.jp.zeros(env.nworld, b.jp.int32), prepared=True)
    bad = ~b.jp.asarray(env.prep_valid)[indices]
    return state._replace(done=bad, failure=b.jp.where(bad, 13, 0))


def _goal_policy(b, env, goals):
    if env.contracts.get("controller", {}).get("action_mode") == "absolute_normalized_supportward_goals":
        goals = b.jp.asarray(goals)
        def absolute_policy(state):
            m = state.stance.metrics
            sign = b.goal_lateral_sign(env.weight_shift_foot_points[state.stance.start_index], state.moving-2, xp=b.jp)
            target_x = env._bank_qpos[state.stance.start_index, 0] + goals[:, 0]
            settled = b.jp.max(b.jp.abs(state.rate), axis=1) <= .03
            ready = m["three_support_ready"] & settled
            shifted = b.jp.abs(state.data.qpos[:, 0]-target_x) <= .01
            fraction = b.jp.where(ready & shifted, goals[:, 1], state.support_fraction)
            load = b.jp.maximum(m["target_force_applied_N"], m["target_force_endpoint_N"])
            clearance = b.jp.where(ready & b.jp.isfinite(load) & (load <= 150.), goals[:, 2], m["clearance_command_m"])
            active = b.jp.stack((b.jp.clip(sign*goals[:, 0]/.08, 0., 1.),
                b.jp.clip(1.-fraction, 0., 1.), b.jp.clip(clearance/.01, 0., 1.)), axis=1)
            return b.jp.concatenate((active, b.jp.zeros((env.nworld, 23))), axis=1)
        return absolute_policy
    world_policy = _world_goal_policy(b, env, goals)
    def policy(state):
        rates = world_policy(state)
        sign = b.goal_lateral_sign(env.weight_shift_foot_points[state.stance.start_index], state.moving-2, xp=b.jp)
        return b.jp.concatenate((rates[:, :1]*sign[:, None], rates[:, 1:]), axis=1)
    return policy


def control_grid(c):
    if not (c.get("candidate", 0) or c.get("lateral_m", 0.) or c.get("clearance_m", 0.)
            or c.get("support_fraction", 1.) != 1.):
        return [(.03, .4, 0.) if _task_goal(c) == "redistribution" else (.03, 0., .01)]
    grid = core_control_grid(c)
    if _task_goal(c) == "redistribution" and any(g[2] for g in grid):
        raise ValueError("Redistribution cannot command clearance")
    return grid


core_control_grid = core.control_grid


def binding(env, supervisor):
    api = _curriculum()
    rules = api.contract()
    source = _historical(ROOT / rules["foundation"]["source_bank"], supervisor)
    foundation = _read(source)
    layouts = [api.layout_candidate(foundation["fixture_metadata"]["scene"], r["id"])
        for r in rules["candidate_regions"]]
    api.assert_layout_split([*layouts, env.bank["layout"]])
    if (env.observation_size != 671 or env.task_goal not in TASK_GOALS
            or env.active_actions != (2 if env.task_goal == "redistribution" else 3)
            or env.identity["model_xml_sha256"] != env.bank["model_xml_sha256"]
            or env.bank["physical_parameters"] != foundation["physical_parameters"]):
        raise ValueError("Require the new 671-feature bilateral model/task/action ABI and baseline physics")
    descriptor = deepcopy(env.contracts["controller"])
    descriptor["target_foot"] = "per_world_LEFT_FOOT_or_RIGHT_FOOT"
    return dict(model_abi=dict(nq=32, nv=31, nu=25, family="bilateral_tracking_original_physics_v1",
            physical_parameters=env.bank["physical_parameters"], foundation_model_sha256=foundation["model_xml_sha256"]),
        observation=dict(id=env.contracts["observation_version"], size=671,
            layout=env.contracts["observation_layout"]),
        action=dict(id=env.contracts["abi"]+":reference_rates", size=26, active_actions=env.active_actions),
        profile="baseline", environment=dict(family_contract_sha256=_digest(rules),
            registry_json_sha256=_sha(REGISTRY), source_bank_sha256=_sha(source), original_physical_limits=True,
            all_source_geometry_ids=sorted(x["geometry_id"] for x in layouts),
            registered_train_geometry_ids=sorted(x["geometry_id"] for x in layouts if x["partition"] == "train"),
            exact_episode_XML_binding="strict_V2_bank_factory_per_job_not_single_checkpoint_XML",
            controller=descriptor, bank_controller=env.bank["controller"], reward_spec=env.reward_spec,
            task_goal=env.task_goal, active_actions=env.active_actions,
            goal_context=env._rest_observation_spec["pelvis_goal_z"],
            gpu_option_overrides=env.identity["gpu_option_overrides"], horizon_s=HORIZON,
            inner_period_s=INNER_DT, policy_period_s=.2, learning_reward_scale=.02))


def _expansion(c, bank, supervisor):
    if c["phase"] == "anchor":
        return
    frozen = _checkpoint(c, supervisor)
    policy = supervisor.get(c["checkpoint_job"])
    manifest = _read(Path(policy["output"]) / c["checkpoint"] / "manifest.json")
    producer = _producer(supervisor, c["trace_job"], ("gpu_eval",), ("evaluation.json",))
    report = _read(Path(producer["output"]) / "evaluation.json")
    goal = _task_goal(c)
    if (producer["config"].get("phase") != "validation" or report.get("evaluation_scope") != "validation"
            or report.get("partition") not in ("train", "validation") or report.get("frozen_checkpoint") != frozen
            or report.get("task_goal") != goal or report.get("optimizer_updates") != 0
            or report.get("stats_adaptation") is not False or report.get("cooperative_headroom_stop")):
        raise ValueError("Expansion requires sealed frozen current-task validation")
    rows = report.get("arms", {}).get("ppo", [])
    if any(r.get("frozen_policy_sha256") != frozen["state_sha256"]
            or r.get("geometry_id") != report["geometry_id"] for r in rows):
        raise ValueError("Expansion episodes must bind the exact checkpoint state SHA")
    measured = competence(rows, goal)
    if any(v["episodes"] < 10 or v["valid_"+goal+"_rate"] < .8 for v in measured.values()):
        raise ValueError("Expansion requires >=10 actual episodes and >=.8 success for BOTH feet")
    layouts = {x["geometry_id"]: x for x in manifest["curriculum"]["qualified_layouts"]}
    layouts[bank["layout"]["geometry_id"]] = bank["layout"]
    _curriculum().assert_layout_split(list(layouts.values()))
    if any(x["partition"] != "train" for x in layouts.values()):
        raise ValueError("Held-out geometry cannot enter the training curriculum")
    seeds = {x["geometry_id"] for x in layouts.values() if x["randomization_seed"] is None}
    if len(seeds) < 2 or bank["layout"]["parent_geometry_id"] not in seeds:
        raise ValueError("Two exact qualified training seeds and an admitted parent are required")
    if c["phase"] == "layout_family" and bank["layout"]["randomization_seed"] is not None:
        raise ValueError("Randomized children require qualified_randomization")


def _learner(c, b, cfg, contract, supervisor):
    fresh = lambda: b.g.init_learner(contract["observation"]["size"], seed=c["seed"], config=cfg)
    curriculum = dict(stage="bilateral_shift", task_goal=c["task_goal"], trained_geometry_ids=[],
        qualified_layouts=[], jobs=[], completed_rollouts=0)
    if c.get("checkpoint_job") is None:
        if c.get("variant", 0):
            raise ValueError("Warm start requires an explicit same-account source checkpoint")
        return fresh(), curriculum
    frozen = _checkpoint(c, supervisor)
    job = supervisor.get(c["checkpoint_job"])
    path = Path(job["output"]) / c["checkpoint"]
    if not c.get("variant", 0):
        learner, restored, manifest = b.g.load_checkpoint(path, expected_contracts=contract)
        if restored != cfg or int(learner.bc_attempts) or manifest["curriculum"]["task_goal"] != c["task_goal"]:
            raise ValueError("Resume requires EXACT same teacher-free task/contract/config")
        return learner, deepcopy(manifest["curriculum"])
    manifest = _read(path / "manifest.json")  # Already authenticated by _checkpoint, not self-attested history.
    source = manifest["contracts"]
    if c.get("variant") == 2:
        comparable = deepcopy(contract)
        comparable["observation"]["id"] = source["observation"]["id"]
        controller = comparable["environment"]["controller"]
        controller.pop("observation_reflection", None)
        controller.update(id="boulder_gpu_bilateral_absolute_supportward_pose_tracking_v5", revision=5)
        if (c["task_goal"] != "redistribution" or source != comparable
                or source["observation"]["id"] != "boulder_gpu_bilateral_goal_task_first_observation_v3"
                or contract["observation"]["id"] != "boulder_gpu_bilateral_canonical_right_observation_v6"
                or source["action"]["active_actions"] != 2):
            raise ValueError("Only explicit verified V5-right-to-V6 canonical parameter initialization is allowed")
        old, restored, _ = b.g.load_checkpoint(path, expected_contracts=source)
        if restored != cfg or int(old.bc_attempts):
            raise ValueError("Canonical initialization requires the exact teacher-free source configuration")
        learner = fresh()._replace(params=old.params, stats=old.stats,
            opt_state=b.g.optimizer(cfg).init(old.params))
        curriculum["parameter_transfer"] = dict(source=frozen, qualified_resume=False,
            scope="learned_V5_right_params_and_statistics_applied_after_verified_observation_reflection",
            optimizer_reset=True, dynamics_state_transferred=False, demonstration_labels=False)
        return learner, curriculum
    comparable = deepcopy(contract)
    comparable["action"]["active_actions"] = 2
    comparable["environment"].update(task_goal="redistribution", active_actions=2)
    # Only task-specific descriptor/reward fields may differ; physical control stays identical.
    for field in ("controller", "reward_spec"):
        target, old = comparable["environment"][field], source["environment"][field]
        for key in ("task_goal", "target_ratio", "active_actions", "likelihood_channels", "coordinates",
                "rate_scales", "command_bounds", "normalized_goal_bounds", "slew_rates", "clearance_authority", "unused_channels",
                "force_reduction_saturation_fraction"):
            if key in target and key in old:
                target[key] = deepcopy(old[key])
        if field == "controller":
            target["foot_tracking"]["enabled"] = old["foot_tracking"]["enabled"]
    if (c["variant"] != 1 or c["task_goal"] != "unload" or source != comparable
            or source["observation"]["size"] != 671 or source["environment"]["task_goal"] != "redistribution"
            or manifest["curriculum"].get("task_goal") != "redistribution"):
        raise ValueError("Only explicit same-671/controller-family partial-to-unload parameter transfer is allowed")
    old, restored, _ = b.g.load_checkpoint(path, expected_contracts=source)
    if restored.mode != "scratch" or restored.active_actions != 2 or int(old.bc_attempts):
        raise ValueError("Warm start source must be teacher-free, never legacy635")
    learner = fresh()
    params = deepcopy(learner.params)
    params.update(hidden=old.params["hidden"], critic=old.params["critic"])
    for key in ("w", "b"):
        value = np.array(params["actor"][key], copy=True)
        value[..., :2] = np.asarray(old.params["actor"][key])[..., :2]
        value[..., 2] = 0.
        params["actor"][key] = b.jp.asarray(value)
    std = np.array(params["log_std"], copy=True)
    std[:2] = np.asarray(old.params["log_std"])[:2]
    params["log_std"] = b.jp.asarray(std)
    learner = learner._replace(params=params, stats=old.stats, opt_state=b.g.optimizer(cfg).init(params))
    curriculum["parameter_transfer"] = dict(source=frozen, qualified_resume=False,
        scope="hidden_actor_first2_critic_stats_only_new_optimizer_counters_and_task")
    return learner, curriculum


def train(c, budget, output, supervisor):
    bank = load_bank(c, supervisor, validated=True)
    _split_guard(c, bank, supervisor)
    producer = _producer(supervisor, c["bank_job"], ("gpu_validate",), ("qualification.json",))
    validation = _read(Path(producer["output"]) / "qualification.json")
    core.training_admission(bank, validation)
    if validation["task_goal"] != _task_goal(c) or validation.get("positive_control_policy") != POSITIVE_CONTROL_POLICY:
        raise ValueError("Fresh bilateral current-task positive-control qualification must precede PPO")
    _expansion(c, bank, supervisor)
    if c["nworld"] not in (16, 32) or c["horizon"] != 64 or c["updates"] < 1 or c["policy_lr"] != .0002:
        raise ValueError("Long PPO requires 16/32 worlds, H64, LR=2e-4 and positive cycles")
    from scripts.rest_worker import headroom, PolicyPeriod
    b = _device()
    env = _env(b, c, bank)
    env.validate_preparation()
    contract = binding(env, supervisor)
    cfg = b.g.PPOConfig(mode="scratch", learning_rate=c["policy_lr"], initial_std=.4,
        epochs=2, minibatches=2, gamma=.999, gae_lambda=.995, active_actions=env.active_actions, entropy_coefficient=.001)
    learner, curriculum = _learner(c, b, cfg, contract, supervisor)
    qualified = {x["geometry_id"]: x for x in curriculum["qualified_layouts"]}
    qualified[bank["layout"]["geometry_id"]] = deepcopy(bank["layout"])
    curriculum["qualified_layouts"] = list(qualified.values())
    state = env.reset()
    b.jax.block_until_ready(state)
    _write(output / "preparation.json", dict(report=env.prep_report, contracts=env.contracts,
        task_goal=env.task_goal, reset_sampling="train_only", model_sha256=bank["model_xml_sha256"]))
    start = {k: int(getattr(learner, k)) for k in ("environment_transitions", "step", "accepted", "rejected")}
    initial_seconds = float(learner.simulated_seconds)
    initial_attempts = budget.actual["optimizer_updates"]
    rollout_env = PolicyPeriod(env, POLICY_PERIOD)
    kernels = b.g.training_kernels(rollout_env, c["horizon"], cfg)
    last, completed, attempted, reason = None, 0, 0, None
    accepted_attempts = rejected_attempts = 0
    simulated_seconds = 0.
    frozen_validations = []
    curriculum_ready = False

    def save():
        name = f"checkpoint-{int(learner.rollouts):010d}"
        if not (output / name).exists():
            b.g.save_checkpoint(output / name, learner, config=cfg, contracts=contract, curriculum=curriculum)
        return name

    def frozen_validation(label):
        name = save()
        initial = _initial(b, env, c["seed"]+completed, split="heldout")
        rows, _, status = evaluate(env, initial, lambda s: b.g.infer(learner, s.obs, config=cfg),
            budget, output, label, backend=b, record=False)
        frozen_validations.append(dict(checkpoint=name, state_sha256=_sha(output/name/"state.npz"),
            metrics_file=label+".json", status=status, stats_adaptation=False, optimizer_updates=0, split="heldout",
            per_foot={foot: dict(episodes=sum(r["target_foot"] == foot for r in rows),
                successes=sum(r["target_foot"] == foot and task_success(r, env.task_goal) for r in rows)) for foot in FEET}))
        return status

    if c.get("variant") == 2:
        frozen_validation("initialized-frozen")

    with (output / "metrics.jsonl").open("x") as log:
        for index in range(c["updates"]):
            if not headroom(budget, 360. + 2.5*(last or 0.) + 60.):
                break
            amount = c["nworld"]*c["horizon"]
            core._quota_room(budget, amount)
            budget.charge("policy_decisions", amount)
            before = time.monotonic()
            # Never catch resource/STOP/integrity exceptions as scientific failures.
            try:
                next_state, proposal, metric = b.g.train(rollout_env, state, updates=1, horizon=c["horizon"],
                    budget=budget, learner=learner, config=cfg, kernels=kernels)
            except FloatingPointError as exc:
                from scripts.gpu_budget import resource_failure
                if resource_failure(exc):
                    raise
                reason = "Numerical learning failure: "+str(exc)
                log.write(json.dumps(dict(cycle=index, scientific_failure=reason))+"\n")
                break
            b.jax.block_until_ready(proposal)
            last = time.monotonic()-before
            attempted += 1
            row = {k: np.asarray(v).tolist() if v is not None else None for k, v in b.jax.device_get(metric).items()}
            accepted_attempts += int(proposal.accepted)-int(learner.accepted)
            rejected_attempts += int(proposal.rejected)-int(learner.rejected)
            seconds = float(proposal.simulated_seconds)-float(learner.simulated_seconds)
            if math.isfinite(seconds):
                simulated_seconds += seconds
            finite = bool(row.get("proposals_finite")) and all(np.isfinite(np.asarray(v)).all()
                for k, v in row.items() if v is not None and np.asarray(v).dtype.kind in "fiu")
            finite = finite and all(np.isfinite(np.asarray(v)).all() for v in b.jax.tree.leaves(proposal))
            if not finite:
                reason = "Nonfinite PPO proposal/learning state; retained last valid checkpoint"
                row = dict(cycle=index, scientific_failure=reason)
            else:
                state, learner = next_state, proposal
                completed += 1
                curriculum["trained_geometry_ids"] = sorted(set(curriculum["trained_geometry_ids"]) | {bank["layout"]["geometry_id"]})
                curriculum["jobs"] = list(dict.fromkeys([*curriculum["jobs"], budget.job["id"]]))
                curriculum["completed_rollouts"] = int(learner.rollouts)
                tail = column_metrics(env, state)
                fields = ("start_id", "target_foot", "task_goal", "failure", "target_force_initial_N",
                    "target_force_applied_N", "target_force_endpoint_N", "target_force_reduction_fraction",
                    "target_gap_applied_m", "target_gap_endpoint_m", "target_contacts_applied", "target_contacts_endpoint",
                    "foot_load_applied_min_N", "foot_load_endpoint_min_N", "support_fraction", "support_request",
                    "lateral_command_m", "clearance_command_m", "three_support_ready", "redistribution_window_s", "unload_window")
                row.update(cycle=index, cycle_wall_s=last, task_goal=env.task_goal, active_actions=env.active_actions,
                    tail_state_scope="per_foot_diagnostics_NOT_episode_qualification",
                    tail_by_foot={foot: [dict({k: r[k] for k in fields if k in r},
                        task_first_prefix=np.asarray(state.obs)[i, :36].tolist())
                        for i, r in enumerate(tail) if r["target_foot"] == foot] for foot in FEET},
                    physical_policy_qualification=False)
            log.write(json.dumps(row, allow_nan=False)+"\n")
            log.flush()
            if reason:
                break
            if completed % 16 == 0:
                save()
            if completed % 64 == 0 and headroom(budget, 360.+2.5*(last or 0.)+240.):
                status = frozen_validation(f"frozen-{completed:06d}")
                if status["cooperative_headroom_stop"]:
                    break
                if completed >= 128 and len(frozen_validations) >= 2 and all(
                        sample["status"]["horizon_executed"] and all(
                            sample["per_foot"][foot]["episodes"] >= 10
                            and sample["per_foot"][foot]["successes"] / sample["per_foot"][foot]["episodes"] >= .9
                            for foot in FEET) for sample in frozen_validations[-2:]):
                    curriculum_ready = True
                    break
    name = save()
    if (completed and not reason and completed % 64 and headroom(budget, 360.+2.5*(last or 0.)+240.)):
        frozen_validation("frozen-final")
    _write(output / "frozen-validations.json", dict(validations=frozen_validations,
        scope="heldout_posture_diagnostics_not_policy_selection"))
    # A handled scientific failure still publishes a valid, resumable protocol result.
    return dict(complete=True, status="SCIENTIFIC_FAILURE" if reason else "CURRICULUM_READY" if curriculum_ready else
        "COOPERATIVE_STOP" if completed < c["updates"] else "PLANNED_CYCLES_COMPLETED",
        scientific_training_completed=reason is None, curriculum_ready=curriculum_ready,
        reason=reason, final_checkpoint=name, task_goal=env.task_goal, active_actions=env.active_actions,
        completed_updates=completed, attempted_updates=attempted, planned_updates=c["updates"],
        cooperative_headroom_stop=reason is None and completed < c["updates"],
        RL_transitions=attempted*c["nworld"]*c["horizon"],
        retained_checkpoint_RL_transitions=int(learner.environment_transitions)-start["environment_transitions"],
        policy_decisions=budget.actual["policy_decisions"],
        inner_environment_calls=attempted*c["horizon"]*POLICY_PERIOD,
        PPO_optimizer_attempts=budget.actual["optimizer_updates"]-initial_attempts,
        PPO_accepted=accepted_attempts, PPO_rejected=rejected_attempts,
        PPO_optimizer_outcomes_complete=accepted_attempts+rejected_attempts == budget.actual["optimizer_updates"]-initial_attempts,
        retained_checkpoint_PPO_accepted=int(learner.accepted)-start["accepted"],
        retained_checkpoint_PPO_rejected=int(learner.rejected)-start["rejected"], BC_attempts=int(learner.bc_attempts),
        simulated_world_seconds=simulated_seconds,
        retained_checkpoint_simulated_world_seconds=float(learner.simulated_seconds)-initial_seconds,
        actual_resources=deepcopy(budget.actual), teacher_targets=False, imitation=False,
        stats_calibration_split="train_only", physical_policy_qualification=False, unload_gate=False,
        curriculum=curriculum, contracts=contract)


core._matched_previous_initial = partial(core._matched_stage1_initial, expected_size=635)


def _previous_baseline(b, c, bank, supervisor):
    from boulder_v1.gpu_weight_shift_env import GpuWeightShiftEnv
    manifest = _read(_historical(PREVIOUS / "manifest.json", supervisor))
    _historical(PREVIOUS / "state.npz", supervisor)
    original = manifest["contracts"]
    if (original["observation"]["size"] != 635
            or original["environment"]["controller"]["id"] != "boulder_gpu_weight_shift_goal_conditioned_pressure_center_v7"):
        raise ValueError("Previous comparator must be the pinned original v7/635 policy")
    learner, cfg, _ = b.g.load_checkpoint(PREVIOUS, expected_contracts=original)
    if cfg.mode != "scratch" or int(learner.bc_attempts):
        raise ValueError("Previous comparator must be teacher-free")
    env = GpuWeightShiftEnv(c["nworld"], bank, split="all", fixture=c["fixture"], horizon_s=HORIZON,
        seed=c["seed"], perturb=c.get("perturb", False), target_foot="alternating", decimation=10,
        factory=partial(b.fixture, bank), reward_scale=.02, task_goal=original["environment"]["task_goal"])
    descriptor = deepcopy(env.contracts["controller"])
    descriptor["target_foot"] = "per_world_LEFT_FOOT_or_RIGHT_FOOT"
    if (env.observation_size != 635 or descriptor != original["environment"]["controller"]
            or env.active_actions != cfg.active_actions
            or env.identity["model_xml_sha256"] != bank["model_xml_sha256"]
            or env.contracts["observation_version"] != original["observation"]["id"]
            or env.contracts["observation_layout"] != original["observation"]["layout"]
            or env.reward_spec != original["environment"]["reward_spec"]
            or bank["physical_parameters"] != original["model_abi"]["physical_parameters"]
            or env.bank["controller"] != original["environment"]["bank_controller"]):
        raise ValueError("Previous policy geometry transfer changed its original feature/controller ABI")
    return env, lambda s: b.g.infer(learner, s.obs, config=cfg), dict(available=True,
        scope="pinned_v7_original_contract_explicit_geometry_transfer_baseline_only",
        historical_contracts=original, state_sha256=_sha(PREVIOUS/"state.npz"),
        manifest_sha256=_sha(PREVIOUS/"manifest.json"))


def gpu_evaluation(c, budget, output, supervisor):
    bank = load_bank(c, supervisor, validated=True)
    _split_guard(c, bank, supervisor)
    if c["nworld"] not in (6, 8) or c["decisions"] < STEPS or c["nworld"] < 2*len(bank["starts"]):
        raise ValueError("Matched five-arm evaluation requires 6/8 worlds covering all starts and >=500 steps")
    frozen = _checkpoint(c, supervisor)
    b = _device()
    env = _env(b, c, bank)
    contract = binding(env, supervisor)
    job = supervisor.get(c["checkpoint_job"])
    learner, cfg, manifest = b.g.load_checkpoint(Path(job["output"])/c["checkpoint"], expected_contracts=contract)
    goal = _task_goal(c)
    if cfg.mode != "scratch" or int(learner.bc_attempts) or cfg.active_actions != env.active_actions or manifest["curriculum"]["task_goal"] != goal:
        raise ValueError("Require frozen teacher-free current-task policy")
    trained = manifest["curriculum"]["trained_geometry_ids"]
    seen = bank["layout"]["geometry_id"] in trained
    if seen and bank["layout"]["partition"] != "train":
        raise ValueError("Held-out geometry appeared in training")
    _write(output/"preparation.json", dict(task_goal=goal, report=env.prep_report, contracts=env.contracts))
    (output/"model.xml").write_text(env.identity["xml"])
    arm_abis = {arm: dict(observation_size=env.observation_size,
        support_force_order=env.contracts.get("metric_support_order"),
        tracking_force_order=env.contracts.get("tracking_force_order")) for arm in ("zero", "positive", "ppo")}
    arms = {k: [] for k in ("zero", "stage1", "previous", "positive", "ppo")}
    statuses, baselines, initials = {}, {}, []
    trace_written = stop = False

    def record(arm, repeat, rows, trace, status):
        nonlocal trace_written, stop
        common = initials[repeat]
        label = f"r{repeat:02d}_{arm}"
        for world, row in enumerate(rows):
            if row["start_id"] != common["start_ids"][world]:
                raise ValueError("Comparator start order differs from common prepared state")
            if (arm in ("zero", "positive", "ppo") and row.get("task_goal") != goal
                    or arm != "stage1" and row.get("target_foot") != common["target_feet"][world]):
                raise ValueError("Comparator's actual task/target foot differs from its paired episode")
            row.update(repeat=repeat, world=world, arm=arm, target_foot=common["target_feet"][world],
                comparison_task_goal=goal, geometry_id=bank["layout"]["geometry_id"], layout_id=c["layout_id"],
                frozen_policy_sha256=frozen["state_sha256"], common_initial_state_sha256=common["initial_state_sha256"],
                policy_sha256=frozen["state_sha256"] if arm == "ppo" else baselines.get(arm, {}).get("state_sha256"),
                episode_id=f"{label}_w{world:02d}",
                goal_command=common["goals"][world] if arm == "positive" else [0., 1., 0.] if arm == "zero" else None)
            if arm == "stage1":
                row["task_goal"] = "stage1_posture"
            row["own_task_success"] = row.get("task_success")
            row["task_success"] = arm != "stage1" and task_success(row, goal)
            row["comparison_task_success"] = row["task_success"]
            if arm in ("zero", "positive", "ppo"):
                row["physical_valid"] = row["task_success"]
        arms[arm].extend(rows)
        statuses[label] = status
        arrays = {label+"_"+k: v for k, v in trace.items()}
        arrays.update({label+"_start_ids": np.array(common["start_ids"]),
            label+"_target_feet": np.array(common["target_feet"]),
            label+"_time_s": np.arange(len(trace["qpos"]))*INNER_DT})
        core._save_traces(output, arrays, append=trace_written)
        trace_written = True
        stop = stop or status["cooperative_headroom_stop"]

    for repeat in range(2*c["repeats"]):
        initial = _initial(b, env, c["seed"]+repeat, offset=repeat)
        common = dict(**{f: np.array(getattr(initial.data, f), copy=True) for f in ("qpos", "qvel", "ctrl", "eq_active")},
            stamina=np.array(initial.stamina, copy=True), start_index=np.array(initial.stance.start_index, copy=True),
            ticks=np.array(initial.ticks, copy=True),
            source_preparation_valid=np.asarray(env.prep_valid)[np.asarray(initial.stance.start_index)]
                & ~np.asarray(initial.done) & ~np.asarray(initial.operational_abort),
            start_ids=[env.starts[int(i)]["id"] for i in np.asarray(initial.stance.start_index)],
            target_feet=[FEET[int(i)-2] for i in np.asarray(initial.moving)])
        common["initial_state_sha256"] = core._initial_state_sha256(common)
        goals = []
        sign = np.asarray(b.goal_lateral_sign(env.weight_shift_foot_points[initial.stance.start_index], initial.moving-2))
        for world, (start, foot) in enumerate(zip(common["start_ids"], common["target_feet"])):
            q = bank["stage2_qualification"]["qualifications"][start]
            control = q.get("partial_controls" if goal == "redistribution" else "positive_controls", {}).get(foot)
            fallback = list(control_grid(c)[0])
            fallback[0] *= sign[world]
            goals.append(control["goal"] if control else fallback)
        common["goals"] = goals
        initials.append(common)
        core._save_traces(output, {f"r{repeat:02d}_common_initial_"+f: common[f]
            for f in (*core.COMMON_INITIAL_FIELDS, "ticks", "source_preparation_valid", "start_ids")}, append=trace_written)
        trace_written = True
        policies = dict(zero=lambda s: b.jp.zeros((env.nworld, 26)), positive=_goal_policy(b, env, goals),
            ppo=lambda s: b.g.infer(learner, s.obs, config=cfg))
        for arm in ("zero", "positive", "ppo"):
            record(arm, repeat, *evaluate(env, initial, policies[arm], budget, output, f"r{repeat:02d}_{arm}", backend=b))
            if stop:
                break
        if stop:
            break
    del env, initial, policies, learner
    core._release_device_cache(b)
    from scripts.rest_worker import headroom
    for arm, factory, matched in (("stage1", core._stage1_baseline, core._matched_stage1_initial),
            ("previous", _previous_baseline, core._matched_previous_initial)):
        comparator = policy = initial = None
        metadata = dict(available=False, fabricated_zero=False, status="NOT_ATTEMPTED")
        if not stop and headroom(budget, 420.):
            try:
                comparator, policy, metadata = factory(b, c, bank, supervisor)
            except (ValueError, KeyError, ImportError) as exc:
                from scripts.gpu_budget import resource_failure
                if resource_failure(exc):
                    raise
                metadata.update(status="MISSING_OR_FAILED", reason=str(exc))
        else:
            stop = True
        baselines[arm] = metadata
        metadata["matched_initializations"] = []
        try:
            if comparator is not None:
                arm_abis[arm] = dict(observation_size=comparator.observation_size,
                    support_force_order=comparator.contracts.get("metric_support_order"),
                    tracking_force_order=comparator.contracts.get("tracking_force_order"))
                for repeat, common in enumerate(initials):
                    initial, proof = matched(b, comparator, common, c["seed"]+repeat)
                    metadata["matched_initializations"].append(proof)
                    record(arm, repeat, *evaluate(comparator, initial, policy, budget, output,
                        f"r{repeat:02d}_{arm}", backend=b))
                    if stop:
                        break
        finally:
            del comparator, policy, initial
            core._release_device_cache(b)
        for repeat in range(len(initials)):
            statuses.setdefault(f"r{repeat:02d}_{arm}", dict(status="COOPERATIVE_STOP" if stop else "MISSING_OR_FAILED",
                complete=True, policy_decisions=0))
    _write(output/"matched-initialization.json", dict(initial_state_scope=core.MATCHED_INITIAL_SCOPE,
        common_states=[dict(repeat=i, initial_state_sha256=x["initial_state_sha256"], start_ids=x["start_ids"])
            for i, x in enumerate(initials)], baselines=baselines))
    measured = competence(arms["ppo"], goal)
    qualified = not stop and all(v["episodes"] >= 10 and v["valid_"+goal+"_rate"] >= .8 for v in measured.values())
    report = dict(complete=True, status="COOPERATIVE_STOP" if stop else "EVALUATION_FINISHED", task_goal=goal,
        active_actions=cfg.active_actions, arms=arms, statuses=statuses, competence=measured,
        arm_abis=arm_abis,
        stage1_baseline=baselines["stage1"], previous_stage2_baseline=baselines["previous"],
        frozen_checkpoint=frozen, policy_source=c["checkpoint_job"], checkpoint=c["checkpoint"],
        trained_geometry_ids=trained, geometry_exposure="seen" if seen else "unseen",
        partition=bank["layout"]["partition"], layout_id=c["layout_id"], geometry_id=bank["layout"]["geometry_id"],
        evaluation_scope=c["phase"], optimizer_updates=0, stats_adaptation=False,
        cooperative_headroom_stop=stop, contracts=contract, controller=contract["environment"]["controller"],
        exact_model_sha256=bank["model_xml_sha256"], positive_control_policy=deepcopy(POSITIVE_CONTROL_POLICY),
        unload_gate=qualified and goal == "unload", full_unload_demonstrated=qualified and goal == "unload",
        physical_policy_qualification=qualified, generalization_unmet=True,
        claim_scope=goal+"_only_not_Stage3_or_climbing", initial_state_scope=core.MATCHED_INITIAL_SCOPE,
        policy_decisions=sum(x["policy_decisions"] for x in statuses.values()), planned_passes=5*2*c["repeats"])
    _write(output/"evaluation.json", report)
    return report


def select(c, budget, output, supervisor):
    if (Path(supervisor.directory)/"POLICY_SELECTED.json").exists():
        raise ValueError("Policy selection is write-once")
    frozen = _checkpoint(c, supervisor)
    policy = supervisor.get(c["checkpoint_job"])
    manifest = _read(Path(policy["output"])/c["checkpoint"]/"manifest.json")
    if (manifest["contracts"]["observation"]["size"] != 671
            or manifest["contracts"]["environment"]["task_goal"] != _task_goal(c)
            or manifest["config"]["active_actions"] != (2 if c["task_goal"] == "redistribution" else 3)):
        raise ValueError("Selection requires a current-task 671-feature checkpoint")
    trained = manifest["curriculum"]["trained_geometry_ids"]
    reports, groups = [], {}
    # Evaluate seen AND reserved validation geometry, with every source/foot
    # scored separately. Failed episodes stay in each denominator.
    for job in supervisor.status()["jobs"]:
        if (job["state"] != "succeeded" or job["config"].get("operation") != "evaluate"
                or job["config"].get("phase") != "validation"
                or job["config"].get("checkpoint_job") != frozen["policy_job"]
                or job["config"].get("checkpoint") != frozen["checkpoint"]):
            continue
        producer = _producer(supervisor, job["id"], ("gpu_eval",), ("evaluation.json", "traces.npz", "model.xml"))
        report = _read(Path(producer["output"])/"evaluation.json")
        if (report.get("frozen_checkpoint") != frozen or report.get("task_goal") != _task_goal(c)
                or report.get("evaluation_scope") != "validation" or report.get("partition") not in ("train", "validation")
                or report.get("stats_adaptation") is not False or report.get("optimizer_updates") != 0
                or report.get("cooperative_headroom_stop") or report.get("trained_geometry_ids") != trained
                or (report["partition"] == "validation" and report["geometry_id"] in trained)
                or (report["partition"] == "train" and report["geometry_id"] not in trained)):
            raise ValueError("Selection requires complete sealed frozen validation")
        key = lambda r: (r["repeat"], r["world"], r["start_id"], r["target_foot"])
        arms = report["arms"]
        maps = {arm: {key(r): r for r in arms[arm]} for arm in ("zero", "positive", "ppo", "stage1", "previous")}
        if any(len(maps[a]) != len(arms[a]) or set(maps[a]) != set(maps["ppo"]) for a in maps):
            raise ValueError("Selection requires five unique, paired actual comparator arms")
        for identity, row in maps["ppo"].items():
            common = row.get("common_initial_state_sha256")
            if not common or any(m[identity].get("common_initial_state_sha256") != common for m in maps.values()):
                raise ValueError("Selection comparator initial physical states are not paired")
            z, p = maps["zero"][identity], maps["positive"][identity]
            command = p.get("goal_command")
            if (not isinstance(command, list) or len(command) != 3 or command == [0., 1., 0.]
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in command)
                    or (_task_goal(c) == "redistribution" and command[2] != 0.)
                    or any(r.get("task_goal") != _task_goal(c) or r.get("geometry_id") != report["geometry_id"]
                        or r.get("frozen_policy_sha256") != frozen["state_sha256"] for r in (z, p, row))):
                raise ValueError("Selection requires task/checkpoint-bound nontrivial comparators")
            valid = core.four_point_hold(z) and not task_success(z, c["task_goal"]) and task_success(row, c["task_goal"])
            group = (report["geometry_id"], row["start_id"], row["target_foot"])
            groups.setdefault(group, []).append(bool(valid))
        reports.append((job["id"], report, producer["details"]["files"]["evaluation.json"]))
    if (c["trace_job"] not in {j for j, _, _ in reports}
            or not {"train", "validation"} <= {r["partition"] for _, r, _ in reports}
            or not groups or any(len(v) < 10 or sum(v)/len(v) < .8 for v in groups.values())
            or any({f for g, s, f in groups if g == geometry and s == start} != set(FEET) for geometry, start, _ in groups)):
        raise ValueError("Selection needs >=10 episodes/foot/source and >=.8 minimum success across seen and validation geometry")
    selected = dict(frozen, schema="long_stage2_policy_selection_v1", task_goal=c["task_goal"],
        active_actions=2 if c["task_goal"] == "redistribution" else 3, training_ended=True,
        redistribution_gate=c["task_goal"] == "redistribution", unload_gate=c["task_goal"] == "unload",
        full_unload_demonstrated=c["task_goal"] == "unload", stage3_qualified=False,
        validation_job=c["trace_job"],
        validations=[dict(job=j, sha256=d) for j, _, d in reports],
        minimum_source_foot_success_rate=min(sum(v)/len(v) for v in groups.values()), generalization_unmet=True)
    budget.check()
    _write(output/"selection.json", selected)
    _write(Path(supervisor.directory)/"POLICY_SELECTED.json", selected, readonly=True)
    return dict(complete=True, status="POLICY_SELECTED", policy_selected=selected, unload_gate=selected["unload_gate"])


def run(c, budget, output, supervisor):
    operation = c.get("operation")
    if operation not in OPERATIONS or OPERATIONS[operation] != c.get("mode"):
        raise ValueError("Long Stage2 operation/mode mismatch")
    if (c.get("action_scale", 1.) != 1. or c.get("reward_variant", "rest") != "rest"
            or c.get("variant", 0) not in (0, 1, 2) or c.get("variant", 0) and operation != "train"):
        raise ValueError("Only nominal scale/rest reward and explicit training parameter-transfer variants are implemented")
    output = Path(output)
    budget.check()
    if operation == "monitor_probe":
        for _ in range(15):
            budget.check()
            time.sleep(1.)
        budget.check()
        return dict(complete=True, status="MONITOR_PROBE_COMPLETED", monitor_enabled=True,
            models_constructed=False, physics_intervals=0, optimizer_updates=0, RL_transitions=0,
            backend_import_scope="Native integration fence only; no physics owner constructed")
    if c.get("movement_goals"):
        from scripts.movement_preparation_worker import run as preparation_run
        return preparation_run(c, budget, output, supervisor)
    if operation in ("validate", "train"):
        raise ValueError("New Stage2 tasks require movement_goals; supportward-only protocols are frozen historical evidence")
    _task_goal(c)
    if c.get("model_variant") == "goal_relative_rates" and operation not in ("validate", "evaluate", "video"):
        raise ValueError("Persisted rate-interface policies are explicit frozen comparators only")
    if c.get("model_variant", "goal_relative") not in ("goal_relative", "goal_relative_rates"):
        raise ValueError("Legacy v7 is a pinned evaluation baseline ONLY, never a new training ABI")
    if operation in ("author", "validate", "train", "evaluate"):
        control_grid(c)
    if operation == "native":
        bank = load_bank(c, supervisor)
        _split_guard(c, bank, supervisor)
        from scripts.long_stage2_native import run as native
        return native(c, budget, output, supervisor, bank)
    if operation == "export":
        from scripts.long_stage2_policy import export as portable_export
        return portable_export(c, budget, output, supervisor)
    return {"import": import_bank, "author": author, "validate": core.validate, "train": train,
        "evaluate": gpu_evaluation, "select": select, "video": video}[operation](c, budget, output, supervisor)


# Forwarders deliberately resolve OUR hooks at call time, including in fake tests.
# Nothing is installed in sys.modules or patched on a public engine/module.
for _name in ("_device", "_env", "binding", "_bank_identity", "_curriculum", "_expansion", "train",
        "gpu_evaluation", "_goal_policy", "_task_goal", "control_grid", "load_bank", "_split_guard", "_initial",
        "evaluate", "_write"):
    setattr(core, _name, (lambda name: lambda *a, **kw: globals()[name](*a, **kw))(_name))
validate = core.validate
training_admission = core.training_admission
