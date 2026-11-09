"""Supervised stance-only experiments; no backend imports at module import."""
import json
import math
from pathlib import Path
import time


HORIZON_S = 6.
PREPARATION_S = 2.5


def headroom(budget, reserve=90.):
    budget.check()
    from scripts.stage1_campaign import base
    return budget.job["runtime_cap_s"] - (base.clock() - budget._started_clock) > reserve


def load_bank(config, supervisor):
    from scripts.stage1_campaign import read_json
    parent = supervisor.get(config["bank_job"])
    if parent["state"] != "succeeded":
        raise ValueError("A sealed independent pose/validation producer is required")
    name = "validated-bank.json" if parent["config"]["mode"] == "gpu_validate" else "bank.json"
    if name not in parent["details"]["files"]:
        raise ValueError("Producer does not contain a sealed pose bank")
    return read_json(Path(parent["output"]) / name)


def contracts(env):
    common = {k: env.contracts[k] for k in ("abi", "model_xml_sha256", "observation_version",
        "observation_size", "pose_bank_sha256", "horizon_s", "controller", "reward_spec")}
    common["gpu_option_overrides"] = env.identity["gpu_option_overrides"]
    return dict(model_abi={k: env.identity[k] for k in ("model_xml_sha256", "nq", "nv", "nu")},
        observation=dict(id=env.contracts["observation_version"], size=env.observation_size),
        action=dict(id=env.contracts["abi"] + ":reference_rates", size=26),
        profile="baseline", environment=common)


def training_admission(bank, validation):
    starts = bank.get("starts", [])
    train = [s for s in starts if s.get("split") == "train"]
    if (validation.get("training_gate") is not True or len(train) < 2
            or len({tuple(sorted(s["contacts"].items())) for s in train}) < 2
            or not any(s.get("split") == "heldout" for s in starts)
            or any(s.get("physical_validated") is not True or s.get("role") != "unoptimized_ppo_start" for s in starts)):
        raise ValueError("Physically validated diverse training AND held-out starts are required before PPO")


def physical_valid(row):
    duration = row.get("duration_s", 0.)
    return bool(row.get("completed_horizon") and not row.get("operational_abort")
        and row.get("failure") == 0 and duration >= HORIZON_S - .01
        and row.get("valid_contact_s", 0.) / max(duration, .001) >= .999
        and row.get("stable_s", 0.) / max(duration, .001) >= .90)


def comparison(zero, learned):
    """Preregistered paired result; truncated/failed holds cannot win on effort."""
    valid = physical_valid(zero) and physical_valid(learned)
    z = zero.get("upper_motor_normalized_torque_squared_time_mean")
    p = learned.get("upper_motor_normalized_torque_squared_time_mean")
    ratio = float(p / z) if valid and z is not None and z > 1e-8 and p is not None else None
    return dict(valid_pair=valid, upper_effort_ratio=ratio,
        passes_effort_threshold=bool(ratio is not None and ratio <= .90),
        all_motor_effort_ratio=(learned["all_motor_normalized_torque_squared_time_mean"] /
            max(zero["all_motor_normalized_torque_squared_time_mean"], 1e-8)) if valid else None)


def _initial(env, seed=0, prep_mask=False):
    import jax
    import jax.numpy as jp
    indices = jp.arange(env.nworld) % len(env.starts)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(jp.arange(env.nworld))
    state = env._make_state(indices, keys, jp.zeros(env.nworld, jp.int32), prepared=True)
    if prep_mask:
        invalid = ~jp.asarray(env.prep_valid)[indices]
        state = state._replace(done=invalid, failure=jp.where(invalid, 13, 0))
    return state


def _evaluate(env, initial, action, budget, output, label, decisions, *, recording=False):
    import jax
    import jax.numpy as jp
    import numpy as np
    from scripts.stage1_campaign import write_json
    if decisions < round(HORIZON_S / env.decision_dt):
        raise ValueError("Evaluation must reserve the full six-second window")
    steps_total = round(HORIZON_S / env.decision_dt)
    def snapshot(s):
        return (s.data.qpos, s.data.qvel, s.data.ctrl, s.data.eq_active, s.done, s.failure)
    def chunk(s, steps):
        def interval(current, index):
            candidate = jax.lax.cond((index < steps) & jp.any(~current.done),
                lambda _: env.step(current, action(current)), lambda _: current, None)
            return candidate, snapshot(candidate)
        return jax.lax.scan(interval, s, jp.arange(32))
    chunk = jax.jit(chunk)
    state = initial
    rows = [[np.asarray(v)[None]] for v in snapshot(initial)] if recording else None
    completed = 0
    last_wall = None
    with (output / (label + "-progress.jsonl")).open("x") as log:
        while completed < steps_total:
            if not headroom(budget, max(100., 2. * (last_wall or 60.) + 15.)):
                break
            steps = min(32, steps_total - completed)
            budget.charge("policy_decisions", steps * env.nworld)
            start = time.monotonic()
            state, trace = chunk(state, jp.asarray(steps, jp.int32))
            jax.block_until_ready(state)
            last_wall = time.monotonic() - start
            if bool(jp.any(state.operational_abort)):
                raise RuntimeError("Operational physics overflow, not a physical policy failure")
            if recording:
                for saved, value in zip(rows, trace):
                    saved.append(np.asarray(value[:steps]))
            completed += steps
            log.write(json.dumps(dict(decisions=completed, chunk_wall_s=last_wall,
                successes=int(jp.sum(state.success)), failures=int(jp.sum(state.failure > 0)))) + "\n")
            log.flush()
        metrics = env.metric_summary(state)
    status = dict(complete=completed == steps_total, decisions=completed, planned=steps_total)
    write_json(output / (label + ".json"), dict(status=status, metrics=metrics))
    trace = None if not recording else {name: np.concatenate(values) for name, values in zip(
        ("qpos", "qvel", "ctrl", "eq_active", "done", "failure"), rows)}
    return metrics, trace, status


def pose_search(c, budget, output):
    from boulder_v1.stance_pose import build_pose_bank
    from scripts.stage1_campaign import write_json
    bank = build_pose_bank(lambda: headroom(budget, 100.),
        before_optimizer=lambda: budget.charge("optimizer_updates"))
    count = bank["authoring"]["calls"].get("optimizer", 0)
    write_json(output / "bank.json", bank)
    return dict(complete=True, search_completed=bank["authoring"]["search_completed"],
        counts=bank["authoring"]["counts"], pose_optimizer_invocations=count,
        PPO_optimizer_updates=0, RL_transitions=0, physical_qualification=False)


def gpu_validation(c, budget, output, supervisor):
    import copy
    import jax
    import jax.numpy as jp
    import numpy as np
    from boulder_v1.gpu_stance_env import GpuStanceEnv
    from scripts.stage1_campaign import write_json
    bank = load_bank(c, supervisor)
    validation = copy.deepcopy(bank)
    for candidate in bank["candidates"]:
        validation["starts"].append(dict(candidate, split="heldout", id="candidate_" + candidate["id"]))
    if len(validation["starts"]) > c["nworld"]:
        raise ValueError("Validation must cover every proposed pose in this batch")
    env = GpuStanceEnv(c["nworld"], validation, split="all", horizon_s=HORIZON_S, seed=c["seed"])
    write_json(output / "preparation.json", dict(report=env.prep_report, contracts=env.contracts))
    (output / "model.xml").write_text(env.identity["xml"])
    initial = _initial(env, c["seed"], prep_mask=True)
    metrics, _, status = _evaluate(env, initial, lambda s: jp.zeros((env.nworld, 26)),
        budget, output, "zero-validation", c["decisions"])
    qualified = {}
    for index, start in enumerate(env.starts):
        own = [row for row in metrics if row["start_id"] == start["id"]]
        qualified[start["id"]] = bool(env.prep_valid[index] and own and all(physical_valid(r) for r in own))
    accepted = copy.deepcopy(bank)
    accepted["starts"] = [dict(s, physical_validated=True,
        physical_validation=dict(job=budget.job["id"], backend="MJX-Warp", protocol="2.5s_preparation_plus_6s_zero_hold"))
        for s in bank["starts"] if qualified.get(s["id"], False)]
    accepted["candidates"] = [dict(s, physical_validated=True,
        physical_validation=dict(job=budget.job["id"], backend="MJX-Warp", protocol="2.5s_preparation_plus_6s_zero_hold"))
        for s in bank["candidates"] if qualified.get("candidate_" + s["id"], False)]
    accepted["validation"] = dict(job=budget.job["id"], all_proposed_ids=qualified,
        rejected_ids=[k for k, v in qualified.items() if not v], no_silent_filtering=True,
        start_source="independent_geometry_not_optimized_candidates")
    write_json(output / "validated-bank.json", accepted)
    distinct = {tuple(s["contacts"].values()) for s in accepted["starts"] if s["split"] == "train"}
    ready = len(distinct) >= 2 and sum(s["split"] == "train" for s in accepted["starts"]) >= 2
    ready &= any(s["split"] == "heldout" for s in accepted["starts"])
    return dict(complete=status["complete"], training_gate=bool(ready), qualified=qualified,
        accepted_starts=len(accepted["starts"]), accepted_candidates=len(accepted["candidates"]),
        metrics=metrics, source_preparation=env.prep_report,
        scope="Actual stance integration, not policy learning; all rejects retained")


def train(c, budget, output, supervisor):
    import jax
    import jax.numpy as jp
    from boulder_v1.gpu_stance_env import GpuStanceEnv
    from boulder_v1 import gpu_learning as g
    from scripts.local_learning import json_value
    from scripts.stage1_campaign import write_json
    bank = load_bank(c, supervisor)
    parent = supervisor.get(c["bank_job"])
    if parent["config"]["mode"] != "gpu_validate":
        raise ValueError("Teacher-free training requires physically validated diverse starts")
    from scripts.stage1_campaign import read_json
    training_admission(bank, read_json(Path(parent["output"]) / "result.json"))
    env = GpuStanceEnv(c["nworld"], bank, split="train", horizon_s=HORIZON_S, seed=c["seed"])
    write_json(output / "preparation.json", dict(report=env.prep_report, contracts=env.contracts))
    state = env.reset(); jax.block_until_ready(state)
    cfg = g.PPOConfig(mode="scratch", learning_rate=1e-4, initial_std=.05,
        epochs=2, minibatches=2, gamma=.995)
    binding = contracts(env)
    if c["checkpoint_job"] is None:
        learner = g.init_learner(env.observation_size, seed=c["seed"], config=cfg)
    else:
        parent = supervisor.get(c["checkpoint_job"])
        learner, restored, _ = g.load_checkpoint(Path(parent["output"]) / c["checkpoint"], expected_contracts=binding)
        if restored != cfg or int(learner.bc_attempts):
            raise ValueError("Resume must remain the same teacher-free stance learner")
    start_transitions, start_attempts = int(learner.environment_transitions), int(learner.step)
    kernels = g.training_kernels(env, c["horizon"], cfg)
    completed, last_wall = 0, None
    with (output / "metrics.jsonl").open("x") as log:
        for index in range(c["updates"]):
            if not headroom(budget, max(180., 2. * (last_wall or 120.) + 30.)):
                break
            budget.charge("policy_decisions", c["nworld"] * c["horizon"])
            before = time.monotonic()
            state, learner, metric = g.train(env, state, updates=1, horizon=c["horizon"], budget=budget,
                learner=learner, config=cfg, kernels=kernels)
            jax.block_until_ready(learner)
            last_wall = time.monotonic() - before
            completed += 1
            row = json_value(jax.device_get(metric)) | dict(cycle=index, cycle_wall_s=last_wall,
                total_RL_transitions=int(learner.environment_transitions), total_optimizer_attempts=int(learner.step))
            log.write(json.dumps(row, allow_nan=False) + "\n"); log.flush()
            if not row["proposals_finite"]:
                raise RuntimeError("Nonfinite PPO proposals")
            if completed % 16 == 0:
                g.save_checkpoint(output / f"checkpoint-{int(learner.rollouts):010d}", learner,
                    config=cfg, contracts=binding, curriculum=dict(stage="stance_only", completed_rollouts=int(learner.rollouts)))
    name = f"checkpoint-{int(learner.rollouts):010d}"
    if not (output / name).exists():
        g.save_checkpoint(output / name, learner, config=cfg, contracts=binding,
            curriculum=dict(stage="stance_only", completed_rollouts=int(learner.rollouts)))
    return dict(complete=True, planned_updates=c["updates"], completed_updates=completed,
        cooperative_headroom_stop=completed < c["updates"], final_checkpoint=name,
        RL_transitions=int(learner.environment_transitions)-start_transitions,
        PPO_optimizer_attempts=int(learner.step)-start_attempts, PPO_accepted=int(learner.accepted),
        PPO_rejected=int(learner.rejected), BC_attempts=int(learner.bc_attempts),
        scripted="bounded reference integration, joint PD and per-start motor feedforward only",
        teacher_targets=False, imitation=False, physical_policy_qualification=False)


def gpu_evaluation(c, budget, output, supervisor):
    import jax
    import jax.numpy as jp
    import numpy as np
    from boulder_v1.gpu_stance_env import GpuStanceEnv, LIMBS
    from boulder_v1 import gpu_learning as g
    from scripts.stage1_campaign import write_json
    bank = load_bank(c, supervisor)
    env = GpuStanceEnv(c["nworld"], bank, split="all", horizon_s=HORIZON_S, perturb=c["perturb"], seed=c["seed"])
    write_json(output / "preparation.json", dict(report=env.prep_report, contracts=env.contracts))
    env.validate_preparation()
    if len(env.starts) > env.nworld:
        raise ValueError("Evaluation batch must cover every heldout/authored start")
    parent = supervisor.get(c["checkpoint_job"])
    learner, cfg, _ = g.load_checkpoint(Path(parent["output"]) / c["checkpoint"], expected_contracts=contracts(env))
    if cfg.mode != "scratch" or int(learner.bc_attempts):
        raise ValueError("Frozen evaluation forbids BC/residual initialization")
    initial = _initial(env, c["seed"])
    arms, traces, statuses = {}, {}, {}
    policies = dict(zero=lambda s: jp.zeros((env.nworld, 26)),
        ppo=lambda s: g.infer(learner, s.obs, config=cfg).at[:, 25].set(0.))
    targets = []
    available = []
    for start in env.starts:
        choices = [p for p in bank["candidates"] if p["contacts"] == start["contacts"]]
        best = min(choices, key=lambda p: p["estimated_effort"]["objective"]) if choices else start
        targets.append(best["qpos"][7:]); available.append(bool(choices))
    target = jp.asarray(targets)[initial.stance.start_index]
    policies["optimized_reference"] = lambda s: jp.concatenate((jp.clip((target-s.reference)/.25, -1., 1.), jp.zeros((env.nworld, 1))), axis=1)
    for name, policy in policies.items():
        arms[name], trace, statuses[name] = _evaluate(env, initial, policy, budget, output, name,
            c["decisions"], recording=name != "optimized_reference")
        if trace is not None:
            traces.update({name + "_" + k: v for k, v in trace.items()})
        if not statuses[name]["complete"]:
            return dict(complete=False, arms=arms, statuses=statuses)
    pairs = [dict(start_id=z["start_id"], split=env.starts[int(initial.stance.start_index[i])]["split"],
        **comparison(z, p)) for i, (z, p) in enumerate(zip(arms["zero"], arms["ppo"]))]
    report = dict(complete=True, arms=arms, statuses=statuses, paired_results=pairs,
        primary_endpoint=dict(start_id="C0_start_3", available=any(p["start_id"] == "C0_start_3" for p in pairs),
            passed=any(p["start_id"] == "C0_start_3" and p["passes_effort_threshold"] for p in pairs),
            scope="Added-start comparisons are exploratory, not replacements for the failed primary start"),
        perturb=c["perturb"], frozen_optimizer_updates=0, stats_adaptation=False,
        optimized_target_available=[available[int(i)] for i in np.asarray(initial.stance.start_index)],
        optimized_reference_scope="Evaluation-only bounded joint-rate approach to independently designed pose; no PPO labels",
        hybrid_comparison="Native fixed-reference impedance/support baseline separately qualified; zero GPU rates use same authored stance prior",
        contracts=env.contracts)
    write_json(output / "evaluation.json", report)
    traces.update(time_s=np.arange(301)*env.decision_dt,
        start_ids=np.asarray([env.starts[int(i)]["id"] for i in np.asarray(initial.stance.start_index)]))
    with (output / "traces.npz").open("xb") as stream:
        np.savez_compressed(stream, **traces)
    (output / "model.xml").write_text(env.identity["xml"])
    return report


def native_qualification(c, budget, output, supervisor):
    from dataclasses import replace
    from types import SimpleNamespace
    import mujoco
    import numpy as np
    from boulder_v1.motor_cases import case_fixture
    from boulder_v1.schema import Limb
    from boulder_v1.static_control import execute_static_hold, StaticStartupSpec
    from boulder_v1.static_state import initialize_static_reference
    from boulder_v1.support_allocation import support_allocation_scope
    from scripts.evaluation_support import QualityMeter
    from scripts.local_learning import json_value
    from scripts.stage1_campaign import write_json
    bank = load_bank(c, supervisor)
    poses = bank["starts"] + bank["candidates"]
    pose = poses[c["candidate"]]
    budget.charge("episodes")
    model, data, scene, profile, _, metadata = case_fixture()
    contacts = {Limb(k): v for k, v in pose["contacts"].items()}
    scene = replace(scene, start_configuration=contacts)
    reference, manager = initialize_static_reference(model, data, scene, profile, pose["qpos"], contacts)
    owner = SimpleNamespace(model=model, data=data, scene=scene, profile=profile, reference=reference, manager=manager, goal=None)
    owner.unwrapped = owner
    meter = QualityMeter(owner)
    trace = [dict(time_s=0., qpos=data.qpos.copy(), qvel=data.qvel.copy(), ctrl=data.ctrl.copy(), eq_active=data.eq_active.copy())]
    def observe(row, m, d):
        trace.append(dict(time_s=float(d.time), qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=d.ctrl.copy(), eq_active=d.eq_active.copy()))
    with budget.native_guard(), support_allocation_scope("constrained"), meter.observe("actions"):
        result = execute_static_hold(model, data, scene, profile, reference, manager,
            duration=PREPARATION_S+HORIZON_S, settle=PREPARATION_S, score_window=HORIZON_S,
            startup=StaticStartupSpec(), observer=observe, keep_samples=True)
    samples = result.pop("samples", [])
    scored = [r for r in samples if r["command_interval_start_s"] >= PREPARATION_S - 1e-9]
    with (output / "native-samples.jsonl").open("x") as stream:
        for row in samples:
            stream.write(json.dumps(json_value(row), allow_nan=False) + "\n")
    limits = np.abs(model.actuator_gear[:, 0]);names=[model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    upper = np.array([any(k in name for k in ("shoulder", "elbow", "wrist")) for name in names])
    normalized = np.array([np.asarray(r["command"]["commanded_Nm"])/limits for r in scored])
    effort = None if not len(scored) else dict(upper_mean=float(np.mean(np.sum(normalized[:, upper]**2, axis=1))),
        all_mean=float(np.mean(np.sum(normalized**2, axis=1))), scoring_duration_s=len(scored)*.002)
    unique = {r["time_s"]: r for r in trace};trace=[unique[t] for t in sorted(unique)]
    with (output / "native-trace.npz").open("xb") as stream:
        np.savez_compressed(stream, **{key: np.array([r[key] for r in trace]) for key in trace[0]})
    (output / "model.xml").write_text(metadata["mjcf_xml"])
    report = dict(complete=True, pose_id=pose["id"], physical_valid=bool(result["success"] and result["contact_acceptance"]),
        controller="maintained_Native_static_impedance_plus_constrained_support_feedforward_no_trajectory",
        result=json_value(result), quality=json_value(meter.summary()), scoring_effort=effort,
        scoring_window_s=[PREPARATION_S, PREPARATION_S+HORIZON_S], optimized_pose=pose.get("role") != "unoptimized_ppo_start")
    write_json(output / "qualification.json", report)
    return report


def run(c, budget, output, supervisor):
    output = Path(output)
    if c["mode"] == "pose_opt":
        return pose_search(c, budget, output)
    if c["mode"] == "gpu_validate":
        return gpu_validation(c, budget, output, supervisor)
    if c["mode"] == "gpu_train":
        return train(c, budget, output, supervisor)
    if c["mode"] == "gpu_eval":
        return gpu_evaluation(c, budget, output, supervisor)
    if c["mode"] == "native_qual":
        return native_qualification(c, budget, output, supervisor)
    if c["mode"] == "video_export":
        from scripts.stage1_video import run as video
        return video(c, budget, output, supervisor)
    raise ValueError("Stance-only stage; no transfer or High-Level dispatch")
