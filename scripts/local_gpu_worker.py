#!/usr/bin/env python3
"""Direct contact physics, frozen inference and PPO under the lightweight runner.

No Supervisor, campaign admission, quota reservation or freshness check is used.
Historical checkpoints are numeric data; all physical guards remain in the env.
"""
import argparse
from dataclasses import asdict, replace
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.local_training_runner import atomic_json
from scripts.local_endpoint_intents import STAGED, precision_targets, staged_descriptor


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plain(value):
    import numpy as np
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if hasattr(value, "dtype"):
        return plain(np.asarray(value).tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def task(operation="release", limb="LEFT_HAND"):
    contacts = dict(LEFT_HAND="left_hand", RIGHT_HAND="right_hand", LEFT_FOOT="left_foot", RIGHT_FOOT="right_foot")
    target = ("left" if limb == "LEFT_HAND" else "right")+"_reach_target"
    after = dict(contacts)
    if operation == "release":
        after.pop(limb)
    else:
        after[limb] = target
    return dict(schema="contact_task_v1", id="local_"+operation+"_"+limb, operation=operation,
        moving_limb=limb, target_hold=target, source_contacts=contacts,
        required_during=[k for k in contacts if k != limb], desired_after=after,
        desired_force_ratio=0. if operation == "release" else 1., stable_window_s=.5,
        target_tolerance_m=.01, target_landing_required=operation == "transfer", root_region=None,
        context=dict(completion_mode="event", positive_controller="force_feedback_v3"))


def run(c, output):
    if "unified_variant" in c:
        from scripts.unified_learning_worker import run as run_unified
        return run_unified(c, output)

    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
    import jax
    jax.config.update("jax_default_matmul_precision", os.environ["JAX_DEFAULT_MATMUL_PRECISION"])
    import jax.numpy as jp
    import numpy as np
    from boulder_v1 import gpu_fast_rollout as fast
    from boulder_v1 import gpu_learning as g
    from boulder_v1.gpu_contact_task_env import GpuContactTaskEnv
    from boulder_v1.tensorboard_logger import TensorBoardLogger
    from scripts import contact_task_worker as numeric

    stopping = [False]
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: stopping.__setitem__(0, True))
    counts = dict(training_interactions=0, evaluation_interactions=0, optimizer_attempts=0,
        optimizer_accepted=0, optimizer_rejected=0, native_intervals=0, actor_calls=0,
        source_preparation_intervals=0, BC_samples=0)
    started = time.monotonic()
    events = (output/"events.jsonl").open("x")
    tb = TensorBoardLogger(output/"tb")

    def log(event, **values):
        row = plain(dict(event=event, elapsed_s=time.monotonic()-started, **values))
        events.write(json.dumps(row, allow_nan=False)+"\n")
        events.flush()
        print(json.dumps(row, allow_nan=False), flush=True)
        atomic_json(output/"progress.json", dict(counts=counts, latest=row))

    devices = jax.devices()
    if not any(d.platform == "gpu" for d in devices):
        raise RuntimeError("Actual GPU device required, no CPU fallback")
    log("gpu_initialized", devices=[str(d) for d in devices])
    bank_path = Path(c["bank"])
    bank = json.loads(bank_path.read_text())
    if bank["layout"]["partition"] == "test" and c["operation"] != "evaluate":
        raise ValueError("Frozen test geometry cannot enter the training reset pool")
    checkpoint = Path(c["checkpoint"]) if c.get("checkpoint") else None
    manifest = json.loads((checkpoint/"manifest.json").read_text()) if checkpoint else None
    saved_reward = manifest["contracts"]["environment"]["reward_spec"] if manifest else {}
    request_task = c.get("task", task("transfer" if c.get("reach") else "release", c.get("limb", "LEFT_HAND")))
    controller = "task_space_reach" if c.get("reach") else "task_space_target"
    horizon_s = 20. if c.get("reach") else 12.
    gain = float(c.get("end_progress_gain", saved_reward.get("end_progress_gain", 4.)))
    near_gain = float(c.get("near_target_gain", saved_reward.get("near_target_gain", 0.)))
    distance_cost = float(c.get("distance_cost_per_m_s", saved_reward.get("distance_cost_per_m_s", 0.)))
    near_scale = float(c.get("near_target_scale_m", saved_reward.get("distance_scale_m", .01)))
    acquisition_bonus = float(c.get("acquisition_bonus", saved_reward.get("acquisition_bonus", 0.)))
    saved_action = manifest["contracts"]["action"]["id"] if manifest else ""
    staged_precision = bool(c.get("staged_precision", saved_action == "local_reach_staged_precision_v1"))
    precision = bool(c.get("precision_targets", saved_action == "local_reach_precision_targets_v2")) or staged_precision
    endpoint_targets = bool(c.get("endpoint_targets", saved_action == "local_reach_endpoint_targets_v1")) or precision
    profile_run = bool(c.get("profile", False))
    rollout_backend = c.get("rollout_backend", "optimized")
    if rollout_backend not in ("optimized", "reference"):
        raise ValueError("Unsupported rollout_backend: "+str(rollout_backend))
    timings = dict(rollout_backend=rollout_backend,
        matmul_precision=os.environ.get("JAX_DEFAULT_MATMUL_PRECISION", "highest"))
    hybrid = None
    if c.get("hybrid_grip") or (manifest and manifest["contracts"].get("policy_distribution")):
        from boulder_v1 import hybrid_contact_policy as hybrid
    if endpoint_targets and not c.get("reach"):
        raise ValueError("Endpoint action profiles are Reach20-only")

    class ReachRewardEnv(GpuContactTaskEnv):
        def _prepare_starts(self):
            start = time.monotonic()
            super()._prepare_starts()
            timings["source_preparation_including_compile_s"] = time.monotonic()-start

        def _metrics(self, endpoint, indices):
            metrics = super()._metrics(endpoint, indices)
            if acquisition_bonus:
                metrics["local_acquired_ever"] = jp.zeros(self.nworld, dtype=bool)
            return metrics

        def integrate_commands(self, command, raw, state):
            updated = super().integrate_commands(command, raw, state)
            if not endpoint_targets:
                return updated
            # Position intents use the original command slew limits, not a path.
            targets = precision_targets(raw, jp) if precision else jp.stack((jp.clip(.6*(1.+raw[:, 4]), 0., 1.),
                jp.clip(.03*raw[:, 5], 0., .03), .04*raw[:, 6]), axis=-1)
            limit = self.dt*jp.asarray([.35, .015, .015])
            position = command[:, 4:7]+jp.clip(targets-command[:, 4:7], -limit, limit)
            if staged_precision:
                world = jp.arange(self.nworld)
                separated = state.separated[world, jp.clip(state.moving, 0, 3)]
                position = jp.where(separated[:, None], position, updated[:, 4:7])
            return updated.at[:, 4:7].set(position)

        def _native_transition(self, previous, current, pre, applied, endpoint, end):
            after = super()._native_transition(previous, current, pre, applied, endpoint, end)
            if self._preparing or (gain == 4. and near_gain == 0. and distance_cost == 0. and not acquisition_bonus):
                return after
            world = jp.arange(self.nworld)
            moving = jp.clip(self.task_data["moving_codes"], 0, 3)
            goal = self.task_data["target_positions"]
            before_d = jp.linalg.norm(pre.site_xpos[world, self.effectors[moving]]-goal, axis=1)
            after_d = jp.linalg.norm(endpoint.site_xpos[world, self.effectors[moving]]-goal, axis=1)
            progress = (gain-4.)*(before_d-after_d)
            progress += near_gain*(jp.exp(-after_d/near_scale)-jp.exp(-before_d/near_scale))
            progress -= distance_cost*after_d*self.dt
            valid = ((self.task_data["operation_codes"] == 4) & (after.failure == 0)
                & ~after.operational_abort & after.metrics["applied_support_valid"] & after.metrics["endpoint_support_valid"])
            raw = jp.where(valid, progress, 0.)
            added = raw*self.reward_scale
            metrics = dict(after.metrics, episode_return=after.metrics["episode_return"]+added,
                raw_episode_return=after.metrics["raw_episode_return"]+raw)
            if acquisition_bonus:
                acquired = after.metrics["landing_samples"] > 0
                first = acquired & ~previous.metrics["local_acquired_ever"] & valid
                bonus = acquisition_bonus*first.astype(jp.float32)
                added = added+bonus*self.reward_scale
                metrics.update(local_acquired_ever=previous.metrics["local_acquired_ever"] | acquired,
                    episode_return=metrics["episode_return"]+bonus*self.reward_scale,
                    raw_episode_return=metrics["raw_episode_return"]+bonus)
            return after._replace(reward=after.reward+added, metrics=metrics)

    geometry_kwargs = dict(nworld=int(c.get("nworld", 6)), bank=bank, tasks=[request_task], split="all",
        train_only=c["operation"] in ("train", "readiness"))
    if "diverse_intent" in bank:
        from boulder_v1.diverse_layouts import gpu_group_kwargs
        if bank["diverse_intent"]["knobs"]["wall_angle_deg"] != 0.:
            raise ValueError("Inclined GPU layouts need a wall-normal-aware safety guard")
        if geometry_kwargs["train_only"]:
            raise ValueError("Diverse training requires independent task qualification; this path is evaluation-only")
        goals = [t["id"] for t in bank["tasks"] if t["moving_limb"] in ("LEFT_HAND", "RIGHT_HAND")]
        geometry_kwargs = gpu_group_kwargs(bank, nworld=geometry_kwargs["nworld"], task_ids=c.get("task_ids",goals))
    setup_at = time.monotonic()
    env = ReachRewardEnv(**geometry_kwargs, seed=int(c.get("seed", 0)), controller=controller, horizon_s=horizon_s)
    env.validate_preparation()
    env._fast_reach_reward_config = dict(gain=gain, near_gain=near_gain, distance_cost=distance_cost,
        near_scale=near_scale, acquisition_bonus=acquisition_bonus)
    timings["environment_total_s"] = time.monotonic()-setup_at
    counts["source_preparation_intervals"] = env.contracts["GPU_source_preparation_intervals"]
    # The diverse factory validates its own procedural geometry, not the legacy registry.
    contract = numeric.binding(env, bank_model_abi=dict(nq=32, nv=31, nu=25, neq=8)
        if "diverse_intent" in bank else None)
    if hybrid:
        contract["policy_distribution"] = hybrid.POLICY_ID
    original_action = contract["action"].copy()
    original_controller = contract["environment"]["controller"].copy()
    if endpoint_targets:
        action_id = ("local_reach_staged_precision_v1" if staged_precision else
            "local_reach_precision_targets_v2" if precision else "local_reach_endpoint_targets_v1")
        contract["action"].update(id=action_id, endpoint_targets=True)
        contract["environment"]["controller"]["endpoint_targets"] = dict(
            id=action_id, channels=[4, 5, 6],
            target_mapping=(["clip((1+a4)/.85,0,1)", ".03*clip((a5-.25)/.75,0,1)",
                ".04*sign(a6)*clip((abs(a6)-.25)/.75,0,1)"] if precision else
                ["clip(.6*(1+a4),0,1)", "clip(.03*a5,0,.03)", ".04*a6"]),
            slew_per_s=[.35, .015, .015], physical_motor_limits_unchanged=True)
        if staged_precision:
            contract["environment"]["controller"]["endpoint_targets"] = staged_descriptor()
    if gain != 4. or near_gain or distance_cost or acquisition_bonus:
        contract["environment"]["reward_spec"] = dict(id="local_reach_distance_v1", base=contract["environment"]["reward_spec"],
            end_progress_gain=gain, near_target_gain=near_gain, distance_cost_per_m_s=distance_cost,
            distance_scale_m=near_scale, acquisition_bonus=acquisition_bonus,
            shaped_quantity="signed_actual_PRE_to_ENDPOINT_END_distance_progress", success_guards_unchanged=True)
    atomic_json(output/"environment.json", plain(dict(contracts=contract, preparation=env.prep_report,
        bank_path=str(bank_path), bank_sha256=sha(bank_path), task=request_task)))
    (output/"model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
    log("physical_preparation", report=env.prep_report)
    if checkpoint:
        if c.get("checkpoint_state_sha256") and sha(checkpoint/"state.npz") != c["checkpoint_state_sha256"]:
            raise ValueError("Explicit checkpoint pin mismatch")
        use_hybrid_template = manifest["contracts"].get("policy_distribution") is not None
        if use_hybrid_template and manifest["contracts"]["policy_distribution"] != hybrid.POLICY_ID:
            raise ValueError("Unknown policy distribution ABI")
        learner, cfg, restored = g.load_checkpoint(checkpoint, expected_contracts=manifest["contracts"],
            template_factory=hybrid.initialize if use_hybrid_template else None)
        if restored != manifest or any(int(getattr(learner, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples")):
            raise ValueError("Checkpoint restore or zero-BC provenance mismatch")
        for key in ("model_abi", "observation", "action", "profile"):
            if key == "action" and endpoint_targets and (c.get("initialize_endpoint_actor") or staged_precision):
                if manifest["contracts"][key] == original_action:
                    continue
            if manifest["contracts"][key] != contract[key]:
                raise ValueError("Checkpoint/environment ABI mismatch: "+key)
        for key in ("controller", "physical_profile", "network_contract", "contact_numerics", "horizon_s",
                "physics_timestep_s", "inner_period_s", "policy_period_s"):
            if key == "controller" and endpoint_targets and (c.get("initialize_endpoint_actor") or staged_precision):
                if manifest["contracts"]["environment"][key] == original_controller:
                    continue
            if manifest["contracts"]["environment"][key] != contract["environment"][key]:
                raise ValueError("Checkpoint physical controller mismatch: "+key)
        log("checkpoint_restored", path=str(checkpoint), state_sha256=manifest["state_sha256"],
            counters={k: int(getattr(learner, k)) for k in ("step", "accepted", "rejected", "rollouts", "environment_transitions")})
    else:
        cfg = g.PPOConfig(**numeric._ppo_profile(10))
        learner = g.init_learner(636, seed=int(c.get("seed", 0)), config=cfg)
        log("learner_initialized")
    if c.get("gae_lambda") is not None:
        cfg = replace(cfg, gae_lambda=float(c["gae_lambda"]))
    if c.get("entropy_coefficient") is not None:
        cfg = replace(cfg, entropy_coefficient=float(c["entropy_coefficient"]))
    if c.get("learning_rate") is not None:
        cfg = replace(cfg, learning_rate=float(c["learning_rate"]))
    if c.get("gamma") is not None:
        cfg = replace(cfg, gamma=float(c["gamma"]))
    if hybrid and "grip" not in learner.params:
        learner = hybrid.initialize(learner, cfg)
        log("hybrid_grip_initialization", distribution=hybrid.POLICY_ID, optimizer_reset=True)
    if c.get("initialize_endpoint_actor"):
        if not endpoint_targets or not c.get("reach"):
            raise ValueError("Explicit endpoint initialization is Reach20 only")
        # Discard incompatible velocity-head outputs, not physical trajectories.
        params = dict(learner.params)
        params["actor"] = dict(w=params["actor"]["w"].at[:, 4:7].set(0.),
            b=params["actor"]["b"].at[4:7].set(0.))
        if precision:
            params["log_std"] = params["log_std"].at[4:7].set(jp.log(.22))
        learner = learner._replace(params=params, opt_state=g.optimizer(cfg).init(params))
        log("endpoint_head_initialization", channels=[4, 5, 6], optimizer_reset=True,
            position_head_std=.22 if precision else None, teacher_targets=False)
    initial_identity = dict(path=str(checkpoint) if checkpoint else None,
        state_sha256=manifest["state_sha256"] if manifest else None, teacher_free=True)
    if c.get("initialize_endpoint_actor") or (staged_precision and saved_action != "local_reach_staged_precision_v1"):
        initial_identity.update(exact_checkpoint_actor=False, action_profile=contract["action"]["id"],
            endpoint_head_reset=bool(c.get("initialize_endpoint_actor")))
    baseline_counters = {k: int(getattr(learner, k)) for k in ("step", "accepted", "rejected", "environment_transitions")}
    traces_to_keep = set(c.get("save_trace_labels", []))
    compact_pools = c.get("compact_pools")
    if rollout_backend == "optimized" and (compact_pools or (compact_pools is None and env.nworld >= 32)):
        fast.resize_warp_pools(env)
    initial = numeric._initial(type("Arrays", (), dict(jp=jp, jax=jax)), env, int(c.get("seed", 0)))
    initial_hash = hashlib.sha256()
    for leaf in (initial.data.qpos, initial.data.qvel, initial.data.eq_active, initial.obs):
        initial_hash.update(np.asarray(leaf).tobytes())

    @jax.jit
    def advance(state, action):
        return env._select(state.done, env.step(state, action[:, :10]), state)

    if rollout_backend == "optimized":
        advance = fast.build_fast_advance(env)

    @jax.jit
    def actor(state, params, stats, key, mode, scale, ablation):
        mean, log_std, _ = g.actor_critic(params, g.normalize(stats, state.obs), cfg.actor_mean_bound)
        key, draw = jax.random.split(key)
        keys = jax.vmap(lambda i: jax.random.fold_in(draw, i))(jp.arange(env.nworld, dtype=jp.uint32))
        noise = jax.vmap(lambda k: jax.random.normal(k, (26,)))(keys)
        sigma = jp.exp(log_std)*scale
        selected_mean = jp.where(mode == 2, 0., mean)
        sigma = jp.where(mode == 3, .5*scale, sigma)
        selected_mean = jp.where(mode == 3, 0., selected_mean)
        noise = jp.where(mode == 0, 0., noise)
        noise = noise.at[:, 8].set(jp.where(ablation == 1, 0., noise[:, 8]))
        noise = noise.at[:, 7].set(jp.where(ablation == 2, 0., noise[:, 7]))
        noise = jp.where((ablation == 3) & (jp.arange(26)[None] != 8), 0., noise)
        action = jp.tanh(selected_mean+sigma*noise).at[:, 10:].set(0.)
        return action, key, mean, log_std

    positive = jax.jit(numeric._positive(type("Arrays", (), dict(jp=jp)), env, initial))
    if hybrid:
        @jax.jit
        def hybrid_sample(policy, observations, key):
            return hybrid.infer(policy, observations, config=cfg, key=key)

        @jax.jit
        def hybrid_mean(policy, observations):
            return hybrid.infer(policy, observations, config=cfg)

    def evaluate(profile, policy=learner):
        state, key, held, saved = initial, jax.random.PRNGKey(int(profile.get("seed", 0))), jp.zeros((env.nworld, 26)), {}
        name, mode = profile["label"], profile.get("mode", "gaussian")
        calls, completed = 0, 0
        save_trace = name in traces_to_keep or c.get("save_all_traces", False)
        def snapshot(action):
            if not save_trace:
                return
            fields = dict(qpos=state.data.qpos, qvel=state.data.qvel, ctrl=state.data.ctrl, eq_active=state.data.eq_active,
                obs=state.obs, action=action, done=state.done, failure=state.failure, ticks=state.ticks)
            fields.update({"metric_"+k: v for k, v in state.metrics.items()})
            for key, value in fields.items():
                saved.setdefault(key, []).append(np.asarray(value).copy())
        while completed < round(horizon_s/.02) and not bool(np.all(np.asarray(state.done))) and not stopping[0]:
            if completed % 10 == 0:
                if mode == "zero":
                    held = jp.zeros((env.nworld, 26))
                elif mode == "positive":
                    if endpoint_targets:
                        raise ValueError("Run independent positive on the original rate controller, not the endpoint action map")
                    held = positive(state)
                elif mode in ("hybrid", "hybrid_mean") and "grip" in policy.params:
                    key, draw = jax.random.split(key)
                    held = hybrid_sample(policy, state.obs, draw) if mode == "hybrid" else hybrid_mean(policy, state.obs)
                    calls += int(np.sum(~np.asarray(state.done)))
                else:
                    if "grip" in policy.params:
                        raise ValueError("A hybrid checkpoint requires an explicit hybrid evaluation profile")
                    held, key, _, _ = actor(state, policy.params, policy.stats, key,
                        dict(mean=0, gaussian=1, random=2, random_fixed=3)[mode], float(profile.get("scale", 1.)),
                        int(profile.get("ablation", 0)))
                    calls += int(np.sum(~np.asarray(state.done)))
                held = jp.where(state.done[:, None], 0., held)
            snapshot(held)
            counts["evaluation_interactions"] += int(np.sum(~np.asarray(state.done)))
            state = advance(state, held)
            jax.block_until_ready(state)
            completed += 1
        snapshot(jp.zeros((env.nworld, 26)))
        counts["actor_calls"] += calls
        if bool(np.any(np.asarray(state.operational_abort))):
            raise RuntimeError("Operational simulation overflow, not a physical task outcome")
        rows = env.metric_summary(state)
        identity = (dict(path=final_checkpoint, state_sha256=sha(Path(final_checkpoint)/"state.npz"), teacher_free=True)
            if final_checkpoint else initial_identity)
        report = plain(dict(profile=profile, checkpoint=identity, initial_checkpoint=initial_identity,
            rows=rows, complete=bool(np.all(np.asarray(state.done))),
            initial_state_sha256=initial_hash.hexdigest(), inner_steps=completed, actor_calls=calls,
            stats_adaptation=False, optimizer_updates=0, horizon_s=horizon_s))
        atomic_json(output/(name+".json"), report)
        if save_trace:
            with (output/(name+"-traces.npz")).open("xb") as stream:
                np.savez_compressed(stream, **{k: np.stack(v) for k, v in saved.items()}, time_s=np.arange(completed+1)*.02)
        log("evaluation", label=name, profile=profile, complete=report["complete"],
            task_successes=sum(r["task_success"] for r in rows), physical_valid=sum(r["physical_valid"] for r in rows),
            failures=[r["failure"] for r in rows], distances_m=[r["target_distance_m"] for r in rows])
        return report

    def record_eval_tb(report):
        rows = report["rows"]
        label = report["profile"]["label"]
        denom = max(len(rows), 1)
        dists = [float(r["target_distance_m"]) for r in rows]
        tb.log_scalars(counts["training_interactions"], {
            f"eval/{label}/task_success_rate": sum(float(r["task_success"]) for r in rows)/denom,
            f"eval/{label}/physical_valid_fraction": sum(float(r["physical_valid"]) for r in rows)/denom,
            f"eval/{label}/mean_target_distance_m": sum(dists)/denom,
            f"eval/{label}/min_target_distance_m": min(dists) if dists else 0.,
            f"eval/{label}/mean_valid_support_fraction": sum(float(r["valid_support_fraction"]) for r in rows)/denom,
            f"eval/{label}/mean_stabilization_window_s": sum(float(r["task_window_s"]) for r in rows)/denom,
        })
        tb.flush()

    def summarize_physical(state_now, rollout_now):
        m = state_now.metrics
        dur = jp.maximum(m["duration_s"], env.dt)
        phys = (((state_now.failure == 0) | (state_now.failure == 14)) & ~state_now.operational_abort
            & (m["valid_support_s"] >= m["duration_s"]-1e-5))
        resets = int(jp.sum(rollout_now.reset_mask))
        succ_ep = int(jp.sum(rollout_now.success & rollout_now.reset_mask))
        fail_ep = int(jp.sum((rollout_now.failure != 0) & rollout_now.reset_mask))
        return plain(dict(
            transfer_success_rate=float(succ_ep/max(resets, 1)) if resets else float(jp.mean(state_now.success)),
            episode_resets=resets, episode_successes=succ_ep, episode_failures=fail_ep,
            release_fraction=float(jp.mean(m["source_separated"])),
            reach_min_distance_m=float(jp.min(m["target_distance_m"])),
            reach_mean_distance_m=float(jp.mean(m["target_distance_m"])),
            reach_within_10mm_fraction=float(jp.mean(m["target_distance_m"] <= .01)),
            attachment_fraction=float(jp.mean(m["target_acquired"])),
            mean_stabilization_window_s=float(jp.mean(m["task_window_s"])),
            physical_valid_fraction=float(jp.mean(phys)),
            mean_valid_support_fraction=float(jp.mean(m["valid_support_s"]/dur)),
        ))

    final_checkpoint = None
    if c["operation"] in ("train", "readiness"):
        for profile in c.get("pretraining_profiles", []):
            record_eval_tb(evaluate(profile))
        carrier = numeric._TrainingCarrier(type("Arrays", (), dict(jp=jp, jax=jax)), env)
        reverse_stage = c.get("reverse_stage")
        if reverse_stage is not None:
            if endpoint_targets:
                raise ValueError("Reverse pilot starts with the original rate-controller contract")
            from scripts.local_curriculum_states import collect as collect_states
            reset_bank, reset_report = collect_states(env, seed=int(c.get("seed", 0)), stopping=lambda: stopping[0])
            if not bool(np.any(np.asarray(reset_bank.available[reverse_stage]))):
                raise RuntimeError("No valid snapshot for requested reverse stage")
            atomic_json(output/"curriculum.json", reset_report)
            probability = float(c.get("reverse_probability", .75))
            carrier.reset_done = lambda state: reset_bank.reset_done(env, state, stage=reverse_stage, probability=probability)
            cold = env.reset()
            state, accepted = reset_bank.restore(env, cold, jp.ones(env.nworld, bool), stage=reverse_stage, probability=1.)
            log("reverse_reset_probe", collected=reset_report, accepted=accepted)
            if not bool(np.any(np.asarray(accepted))):
                raise RuntimeError("No reconstructed reverse starts passed the guard")
        else:
            state = env.reset()
        if rollout_backend == "optimized":
            carrier = fast.optimize_carrier(carrier, env, compact_pools=False)
        horizon = int(c.get("rollout_horizon", 64))
        batch_transitions = horizon*env.nworld
        max_transitions = c.get("max_transitions")
        num_updates = (-(-int(max_transitions)//batch_transitions)
            if max_transitions is not None and "updates" not in c else int(c.get("updates", 1)))
        algo = hybrid or g
        collect, update = algo.training_kernels(carrier, horizon, cfg)
        epoch_updater = (fast.make_ppo_epoch_updater(algo, cfg, batch_transitions)
            if rollout_backend == "optimized" else None)
        if profile_run:
            infer = jax.jit(lambda policy, obs: algo.infer(policy, obs, config=cfg))
            start = time.monotonic()
            infer = infer.lower(learner, state.obs).compile()
            timings["actor_compile_s"] = time.monotonic()-start
            jax.block_until_ready(infer(learner, state.obs))
            start = time.monotonic()
            for _ in range(32):
                jax.block_until_ready(infer(learner, state.obs))
            timings["actor_warm_s_per_batch"] = (time.monotonic()-start)/32
            start = time.monotonic()
            inner = advance.lower(state, jp.zeros((env.nworld, 26))).compile()
            timings["evaluation_step_compile_s"] = time.monotonic()-start
            probe = state
            idle = jp.zeros((env.nworld, 26))
            jax.block_until_ready(inner(probe, idle))
            start = time.monotonic()
            for _ in range(64):
                probe = inner(probe, idle)
                jax.block_until_ready(probe)
            timings["warm_zero_step_s"] = time.monotonic()-start
            timings["warm_zero_physics_intervals"] = int(np.asarray(probe.ticks-state.ticks).sum())
            # Bounded host-synchronization comparison, independent of physics and PPO.
            start = time.monotonic()
            for _ in range(32):
                np.asarray(infer(learner, state.obs))
            timings["actor_warm_s_per_host_transfer"] = (time.monotonic()-start)/32
            start = time.monotonic()
            collect = collect.lower(state, learner).compile()
            timings["rollout_compile_s"] = time.monotonic()-start
            timings["cycles"] = []
        initial_action = algo.infer(learner, state.obs, config=cfg)
        jax.block_until_ready(initial_action)
        counts["actor_calls"] += env.nworld
        log("inference", finite=bool(np.isfinite(np.asarray(initial_action)).all()))
        history = dict(teacher_free=True, stage=numeric.FAMILY, jobs=[], qualification_history=[],
            trained_geometry_ids=[bank["layout"]["geometry_id"]], local_initialization=initial_identity)
        if reverse_stage is not None:
            history.update(positive_state_initialization=True, reverse_stage=reverse_stage,
                teacher_action_labels=0, full_task_holdout_starts="cold_only")

        def save():
            nonlocal final_checkpoint
            name = f"checkpoint-{int(learner.rollouts):010d}"
            if not (output/name).exists():
                save_at = time.monotonic()
                g.save_checkpoint(output/name, learner, config=cfg, contracts=contract, curriculum=history, external_cost_totals=counts)
                timings.setdefault("checkpoint_save_s", []).append(time.monotonic()-save_at)
            final_checkpoint = str(output/name)
            atomic_json(output/"latest.json", dict(checkpoint=final_checkpoint, state_sha256=sha(output/name/"state.npz"), counts=counts))
            log("checkpoint", path=final_checkpoint)

        for cycle in range(num_updates):
            if stopping[0]:
                break
            before = time.monotonic()
            learner = learner._replace(stats=g.update_stats(learner.stats, state.obs))
            rollout_at = time.monotonic()
            state, learner, rollout = collect(state, learner)
            jax.block_until_ready(rollout)
            rollout_s = time.monotonic()-rollout_at
            if bool(np.any(np.asarray(rollout.operational_abort))):
                raise RuntimeError("Operational rollout overflow; not trainable physical failure")
            samples = horizon*env.nworld
            counts["training_interactions"] += samples
            counts["actor_calls"] += samples
            batch_at = time.monotonic()
            batch = algo.rollout_batch(rollout, learner.stats, cfg)
            if profile_run:
                jax.block_until_ready(batch)
            batch_s = time.monotonic()-batch_at
            learner = learner._replace(rollouts=learner.rollouts+1,
                environment_transitions=learner.environment_transitions+samples,
                simulated_seconds=learner.simulated_seconds+jp.sum(rollout.duration))
            adam_s, adam_compile_s = 0., 0.
            cycle_attempts, cycle_accepted = 0, 0
            if epoch_updater is not None:
                if profile_run and cycle == 0:
                    adam_at = time.monotonic()
                    epoch_updater = epoch_updater.lower(learner, batch).compile()
                    adam_compile_s = time.monotonic()-adam_at
                adam_at = time.monotonic()
                learner, summary = epoch_updater(learner, batch)
                jax.block_until_ready(summary)
                adam_s = time.monotonic()-adam_at
                attempts = int(summary["attempts"])
                accepted_n = int(summary["accepted_count"])
                rejected_n = int(summary["rejected_count"])
                cycle_attempts += attempts
                cycle_accepted += accepted_n
                counts["optimizer_attempts"] += attempts
                counts["optimizer_accepted"] += accepted_n
                counts["optimizer_rejected"] += rejected_n
                metrics = {k: v for k, v in summary.items()
                    if k not in ("attempts", "accepted_count", "rejected_count", "all_finite")}
                if not bool(summary["all_finite"]):
                    save()
                    raise RuntimeError("Nonfinite optimizer proposal; retained transactional checkpoint")
            else:
                for epoch in range(cfg.epochs):
                    key, draw = jax.random.split(learner.key)
                    learner = learner._replace(key=key)
                    permutation = jax.random.permutation(draw, samples)
                    for index in range(cfg.minibatches):
                        ids = permutation[index*(samples//cfg.minibatches):(index+1)*(samples//cfg.minibatches)]
                        mini = jax.tree.map(lambda v: v[ids], batch)
                        if profile_run and cycle == epoch == index == 0:
                            adam_at = time.monotonic()
                            update = update.lower(learner, mini, batch).compile()
                            adam_compile_s = time.monotonic()-adam_at
                        adam_at = time.monotonic()
                        learner, metrics = update(learner, mini, batch)
                        jax.block_until_ready(metrics)
                        adam_s += time.monotonic()-adam_at
                        cycle_attempts += 1
                        acc_flag = int(metrics["accepted"])
                        cycle_accepted += acc_flag
                        counts["optimizer_attempts"] += 1
                        counts["optimizer_accepted"] += acc_flag
                        counts["optimizer_rejected"] += int(not acc_flag)
                        if not bool(metrics["proposal_finite"]):
                            save()
                            raise RuntimeError("Nonfinite optimizer proposal; retained transactional checkpoint")
            cycle_s = max(time.monotonic()-before, 1e-9)
            sim_s = float(jp.sum(rollout.duration))
            intervals = sim_s/float(env.dt)
            task_summary = summarize_physical(state, rollout)
            throughput_summary = dict(
                ppo_transitions_per_s=float(samples)/cycle_s,
                rollout_transitions_per_s=float(samples)/max(rollout_s, 1e-9),
                world_physics_intervals_per_s=intervals/cycle_s,
                simulated_s_per_wall_s=sim_s/cycle_s,
                physics_intervals_per_transition=intervals/float(samples),
            )
            learner_scalars = dict(
                mean_reward=float(jp.mean(rollout.reward)),
                policy_loss=float(metrics["policy_loss"]),
                value_loss=float(metrics["value_loss"]),
                kl=float(metrics["proposal_kl"]),
                grad_norm=float(metrics["gradient_norm"]),
                accepted_fraction=float(cycle_accepted)/max(cycle_attempts, 1),
            )
            tb_scalars = {}
            tb_scalars.update({f"physical/{k}": float(v) for k, v in task_summary.items() if isinstance(v, (int, float))})
            tb_scalars.update({f"throughput/{k}": float(v) for k, v in throughput_summary.items()})
            tb_scalars.update({f"learner/{k}": float(v) for k, v in learner_scalars.items()})
            tb.log_scalars(counts["training_interactions"], tb_scalars)
            tb.flush()
            task_rows = (env.metric_summary(state)
                if (env.nworld <= 12 or rollout_backend == "reference" or c.get("log_full_task_rows")) else None)
            log("ppo_update", cycle=cycle, seconds=cycle_s,
                success_episodes=task_summary["episode_successes"],
                failure_episodes=task_summary["episode_failures"],
                mean_reward=learner_scalars["mean_reward"], optimizer_metrics=metrics,
                task_summary=task_summary, throughput_summary=throughput_summary, task_rows=task_rows)
            if profile_run:
                timings["cycles"].append(dict(transitions=samples, physics_intervals=int(round(intervals)),
                    rollout_s=rollout_s, advantages_s=batch_s, optimizer_s=adam_s,
                    optimizer_compile_s=adam_compile_s, total_s=cycle_s))
            if (cycle+1) % int(c.get("checkpoint_every", 4)) == 0 or stopping[0]:
                save()
            if c.get("crash_after_updates") == cycle+1:
                save()
                child = __import__("subprocess").Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
                log("planned_crash", child_pid=child.pid)
                tb.flush()
                events.flush()
                os._exit(23)
        save()
        if c.get("wait_for_interrupt") and not stopping[0]:
            log("waiting_for_planned_interrupt")
            while not stopping[0]:
                time.sleep(.1)
        for profile in c.get("evaluation_profiles", []):
            if stopping[0]:
                break
            evaluate_at = time.monotonic()
            record_eval_tb(evaluate(profile, learner))
            timings.setdefault("evaluations_s", []).append(time.monotonic()-evaluate_at)
    else:
        for profile in c["profiles"]:
            if stopping[0]:
                break
            record_eval_tb(evaluate(profile))
    result = dict(complete=not stopping[0], status="interrupted_checkpointed" if stopping[0] else "completed",
        counts=counts, final_checkpoint=final_checkpoint, initial_checkpoint=initial_identity,
        rollout_backend=rollout_backend,
        config=asdict(cfg), contracts=contract, elapsed_s=time.monotonic()-started,
        cumulative_learner_counters={k: int(getattr(learner, k)) for k in baseline_counters},
        fresh_learner_counter_deltas={k: int(getattr(learner, k))-value for k, value in baseline_counters.items()})
    atomic_json(output/"result.json", plain(result | {"timings": timings}))
    tb.close()
    events.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    c = json.loads(args.config.read_text()) if args.config else json.loads((args.output/"run.json").read_text())["config"]
    try:
        run(c, args.output)
    except Exception as exc:
        atomic_json(args.output/"error.json", dict(type=type(exc).__name__, error=str(exc)))
        raise


if __name__ == "__main__":
    main()
