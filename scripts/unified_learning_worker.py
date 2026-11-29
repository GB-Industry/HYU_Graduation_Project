"""One unified contact variant per local GPU job, with no demonstrations.

Frozen jobs always run the policy mean and may add seeded Gaussian passes via
the runner's profiles list. Checkpoints resume on fresh admitted physics state.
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


class _RolloutCarry(NamedTuple):
    state: object
    terminal_metrics: object
    finite: object
    aborts: object

    def __getattr__(self, name):
        return getattr(self.state, name)


def _integer(value, name, low=1, high=None):
    if type(value) is not int or value < low or (high is not None and value > high):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def _profiles(c):
    profiles = c.get("profiles", [])
    if not isinstance(profiles, list):
        raise ValueError("profiles must be a list of frozen evaluation profiles")
    means, samples = [], []
    for profile in profiles:
        if not isinstance(profile, dict):
            raise ValueError("Each evaluation profile must be an object")
        label, mode = profile.get("label"), profile.get("mode", "mean")
        if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", label):
            raise ValueError("Evaluation profile requires a simple label")
        if mode == "mean":
            means.append(dict(label=label, mode=mode))
        elif mode == "gaussian":
            seed = _integer(profile.get("seed"), "sampled evaluation seed", 0, 2**32 - 1)
            samples.append(dict(label=label, mode=mode, seed=seed))
        else:
            raise ValueError("Unified evaluation supports only mean and seeded gaussian policies")
    result = (means or [dict(label="mean", mode="mean")]) + samples
    if len(means) > 1 or len({p["label"] for p in result}) != len(result):
        raise ValueError("Require one mean evaluation and unique profile labels")
    return result


def frozen_contract(saved, live):
    """Allow known geometry changes in frozen evaluation, never on resume."""
    def policy_abi(contract):
        out = {**contract, "model_abi": dict(contract["model_abi"]),
               "environment": dict(contract["environment"]), "unified_worker": dict(contract["unified_worker"])}
        for section, fields in (("model_abi", ("xml_sha256",)),
                                ("environment", ("layout", "seed_sha256", "contact")),
                                ("unified_worker", ("layout", "model_sha256"))):
            for field in fields:
                del out[section][field]
        return out
    if policy_abi(saved) != policy_abi(live):
        raise ValueError("Frozen unified evaluation requires matching body, limb, task and policy ABI")
    return saved


def run(c, output):
    output = Path(output).resolve()
    operation = c["operation"]
    if operation not in ("train", "evaluate"):
        raise ValueError("Unified learning requires operation=train or evaluate")
    if c.get("rollout_backend", "optimized") != "optimized":
        raise ValueError("Unified learning requires the optimized rollout backend")
    from scripts.train_track_a import UNIFIED_EVAL_LAYOUTS, UNIFIED_TRAIN_LAYOUTS
    layouts = UNIFIED_TRAIN_LAYOUTS if operation == "train" else UNIFIED_EVAL_LAYOUTS
    if c.get("unified_layout", "compact_anchor") not in layouts:
        raise ValueError("Layout is outside this job's attachment partition")
    checkpoint = Path(c["checkpoint"]) if c.get("checkpoint") else None
    pin = c.get("checkpoint_state_sha256")
    if checkpoint is not None:
        if not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin):
            raise ValueError("A checkpoint requires its explicit checkpoint_state_sha256 pin")
    elif pin is not None or operation == "evaluate":
        raise ValueError("Frozen evaluation and checkpoint pins require a checkpoint directory")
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
        return _run_job(c, output, operation, checkpoint, pin, profiles, nworld, seed,
                        lambda: stop, stack)


def _run_job(c, output, operation, checkpoint, pin, profiles, nworld, seed, stopping, stack):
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
    from boulder_v1.unified_learning_env import UnifiedLearningEnv

    jax.config.update("jax_default_matmul_precision", precision)
    started = time.monotonic()
    counts = dict(training_interactions=0, evaluation_interactions=0, optimizer_attempts=0,
                  optimizer_accepted=0, optimizer_rejected=0, native_intervals=0, actor_calls=0,
                  source_preparation_intervals=0, BC_samples=0)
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
    limb = Limb(c.get("limb", "LEFT_HAND"))
    cm = build_contact_model(layout, variant)
    env = UnifiedLearningEnv(cm, nworld, moving=tuple(Limb).index(limb))
    physics_dt = float(cm.native.opt.timestep)
    decision_dt = float(env.decision_dt)
    horizon_steps = _integer(env.horizon_steps, "environment horizon_steps")
    observation_size = _integer(env.observation_size, "observation size")
    names = tuple(env.metric_names)
    if (env.action_size != g.ACTION_SIZE or env.active_actions != 10
            or env.contracts["observation"]["size"] != observation_size
            or not math.isfinite(decision_dt) or decision_dt <= 0
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Invalid unified learning ABI")
    identity = dict(variant=variant.value, layout=layout.name, limb=limb.value,
                    model_sha256=cm.model_sha256, decision_dt=decision_dt, horizon_steps=horizon_steps,
                    active_actions=env.active_actions, metric_names=list(names), matmul_precision=precision)
    contracts = json.loads(json.dumps(dict(env.contracts, unified_worker=identity), allow_nan=False))
    preparation_at = time.monotonic()
    log("physical_preparation_started", **identity)
    initial = env.initial()  # Runs the carrier's positive gate on the actual model.
    positive = np.asarray(env.positive_action)
    if positive.shape != (g.ACTION_SIZE,) or not np.isfinite(positive).all() or np.any(abs(positive) > 1.):
        raise ValueError("Invalid normalized positive action from the unified carrier")
    source_cost = env.contracts.get("GPU_source_preparation_intervals")
    if source_cost is not None:
        counts["source_preparation_intervals"] = _integer(source_cost, "source preparation intervals", 0)

    def finite(*values):
        result = jp.asarray(True)
        for value in jax.tree.leaves(values):
            result = result & jp.isfinite(value).all()
        return result

    def finite_state(state):
        d = state.dynamics.data
        elapsed = state.elapsed
        return (finite(state.obs, state.reward, elapsed, state.episode_metrics, d.qpos, d.qvel,
                       d.time, state.dynamics.anchors) & jp.all(elapsed >= 0.)
                & jp.all((d.eq_active == 0) | (d.eq_active == 1)))

    if (initial.obs.shape != (nworld, observation_size)
            or initial.episode_metrics.shape != (nworld, len(names))
            or initial.done.shape != (nworld,)):
        raise ValueError("Initial state does not match the batched carrier ABI")
    if not bool(finite_state(initial)) or bool(jp.any(initial.done | initial.operational_abort)):
        raise RuntimeError("Unified initial state is nonfinite, terminal, or operationally aborted")
    (output / "model.xml").write_bytes(cm.xml.encode("utf-8"))
    preparation = dict(positive_gate="passed", positive_action=positive.tolist(),
                       seconds=time.monotonic() - preparation_at)
    atomic_json(output / "environment.json", dict(contracts=contracts, preparation=preparation, nworld=nworld))
    log("physical_preparation", **preparation)

    overrides = {key: c[key] for key in ("learning_rate", "initial_std", "entropy_coefficient", "gamma",
                 "gae_lambda", "epochs", "minibatches") if c.get(key) is not None}
    initial_identity = dict(path=None, state_sha256=None, teacher_free=True)
    if checkpoint is not None:
        expected = contracts
        if operation == "evaluate":
            saved = json.loads((checkpoint / "manifest.json").read_text())["contracts"]
            expected = frozen_contract(saved, contracts)
        learner, cfg, manifest = g.load_checkpoint(checkpoint, expected_contracts=expected)
        if manifest["state_sha256"] != pin:
            raise ValueError("Explicit checkpoint pin mismatch")
        if (cfg.mode != "scratch" or cfg.active_actions != env.active_actions or cfg.discount_dt != decision_dt
                or any(int(getattr(learner, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Checkpoint is not unified scratch PPO")
        if replace(cfg, **overrides) != cfg:
            raise ValueError("A checkpoint job cannot change the saved PPO configuration")
        initial_identity.update(path=str(checkpoint.absolute()), state_sha256=pin)
        log("checkpoint_restored", **initial_identity)
    else:
        cfg = g.PPOConfig(**(dict(learning_rate=.0002, initial_std=.5, entropy_coefficient=.005,
                                  gamma=.995, gae_lambda=.975, epochs=2, minibatches=2,
                                  discount_dt=decision_dt, active_actions=env.active_actions) | overrides))
        learner = g.init_learner(observation_size, seed=seed, config=cfg)
        log("learner_initialized", seed=seed, config=asdict(cfg))

    def counters(policy):
        return {k: int(getattr(policy, k)) for k in ("step", "accepted", "rejected", "rollouts", "environment_transitions")}

    baseline = counters(learner)
    final_checkpoint = None
    planned_updates = 0
    last_training = None
    reports = []

    if operation == "train":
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
            def step(self, current, action):
                after = env.step(current.state, action)
                total = current.terminal_metrics + jp.sum(
                    jp.where(after.done[:, None], after.episode_metrics, 0.), axis=0)
                return _RolloutCarry(after, total, current.finite & finite_state(after) & finite(action),
                                     current.aborts + jp.sum(after.operational_abort, dtype=jp.int32))

            def reset_done(self, after):
                return after._replace(state=env.reset_done(after.state))

        carrier = Carrier()

        @jax.jit
        def collect(state, policy):
            policy = policy._replace(stats=g.update_stats(policy.stats, state.obs))
            start = _RolloutCarry(state, jp.zeros_like(state.episode_metrics[0]), jp.asarray(True),
                                  jp.asarray(0, jp.int32))
            end, policy, rollout = g.collect_rollout(carrier, start, policy, horizon, cfg)
            rounded_intervals = jp.rint(rollout.duration / physics_dt)
            summary = dict(finite=end.finite & finite_state(end.state) & finite(policy.stats, rollout, end.terminal_metrics),
                           aborts=end.aborts + jp.sum(end.state.operational_abort, dtype=jp.int32),
                           episode_resets=rollout.reset_mask.sum(),
                           success_episodes=(rollout.reset_mask & rollout.success).sum(),
                           failure_episodes=(rollout.reset_mask & (rollout.failure != 0)).sum(),
                           truncated_episodes=(rollout.reset_mask & ~rollout.terminated).sum(),
                           mean_reward=rollout.reward.mean(), simulated_seconds=rollout.duration.sum(),
                           native_intervals=rounded_intervals.sum(), terminal_totals=end.terminal_metrics)
            return end.state, policy, rollout, summary

        @jax.jit
        def make_batch(rollout, stats):
            batch = g.rollout_batch(rollout, stats, cfg)
            return batch, finite(batch)

        def save():
            nonlocal final_checkpoint
            path = output / f"checkpoint-{int(learner.rollouts):010d}"
            if final_checkpoint == str(path):
                return
            manifest = g.save_checkpoint(path, learner, config=cfg, contracts=contracts,
                                         curriculum=dict(teacher_free=True, initialization=initial_identity),
                                         external_cost_totals=counts)
            final_checkpoint = str(path)
            atomic_json(output / "latest.json", dict(checkpoint=final_checkpoint,
                        state_sha256=manifest["state_sha256"], counts=counts))
            log("checkpoint", path=final_checkpoint, state_sha256=manifest["state_sha256"])

        def reject(cycle, reason, aborts=0):
            log("ppo_guard_rejected", cycle=cycle, reason=reason, operational_aborts=aborts)
            save()  # Only the previous, fully validated learner is committed.
            raise RuntimeError(reason)

        state = initial
        for cycle in range(1, planned_updates + 1):
            if stopping():
                break
            before = time.monotonic()
            state, candidate, rollout, raw = collect(state, learner)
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
            if completed:
                physical["success_rate"] = physical["success_episodes"] / completed
            episode_metrics = {k: v / completed for k, v in zip(names, terminal)} if completed else {}
            seconds = max(time.monotonic() - before, 1e-9)
            throughput = dict(ppo_transitions_per_s=samples / seconds,
                              rollout_transitions_per_s=samples / max(rollout_s, 1e-9))
            last_training = dict(cycle=cycle, seconds=seconds, mean_reward=physical["mean_reward"],
                                 task_summary=dict(physical, episode_metrics=episode_metrics),
                                 episode_metrics=episode_metrics, optimizer_metrics=metrics, throughput_summary=throughput)
            tb.log_scalars(int(learner.environment_transitions), {
                f"{prefix}/{key}": value for prefix, group in (("physical", physical), ("episode", episode_metrics),
                    ("learner", metrics), ("throughput", throughput)) for key, value in group.items()})
            log("ppo_update", **last_training)
            if cycle % every == 0 or stopping():
                save()
        save()

    else:
        @jax.jit
        def advance(state, policy, key, sampled):
            key, draw = jax.random.split(key)
            action = jax.lax.cond(sampled, lambda: g.infer(policy, state.obs, config=cfg, key=draw),
                                 lambda: g.infer(policy, state.obs, config=cfg))
            after = env.step(state, jp.where(state.done[:, None], 0., action))
            return after, key, finite(action) & finite_state(after)

        def frame(state):
            d = state.dynamics.data
            return {k: np.asarray(v).copy() for k, v in dict(qpos=d.qpos, time=d.time,
                     anchors=state.dynamics.anchors, eq_active=d.eq_active).items()}

        picked = None
        for profile in profiles:
            if stopping():
                break
            sampled = profile["mode"] == "gaussian"
            key = jax.random.PRNGKey(profile.get("seed", 0))
            state = initial
            trace = [frame(state)] if c.get("save_all_traces") or not sampled else []
            active = np.ones(nworld, dtype=bool)
            successes = np.zeros(nworld, dtype=bool)
            failures = np.zeros(nworld, dtype=np.asarray(state.failure).dtype)
            terminated = np.zeros(nworld, dtype=bool)
            returns, duration = np.zeros(nworld), np.zeros(nworld)
            decisions = np.zeros(nworld, dtype=int)
            episode_metrics = np.asarray(state.episode_metrics).copy()
            for _ in range(horizon_steps):
                if stopping() or not active.any():
                    break
                state, key, valid = advance(state, learner, key, sampled)
                calls = int(active.sum())
                counts["evaluation_interactions"] += calls
                counts["actor_calls"] += calls
                reward, elapsed, done, success, failure, terminal, aborts, physical = map(np.asarray, jax.device_get((
                    state.reward, state.elapsed, state.done, state.success, state.failure, state.terminated,
                    state.operational_abort, state.episode_metrics)))
                if aborts.any() or not bool(valid):
                    log("evaluation_guard_rejected", label=profile["label"], operational_aborts=int(aborts.sum()))
                    raise RuntimeError("Operational abort or nonfinite frozen transition")
                counts["native_intervals"] += int(np.rint(elapsed[active] / physics_dt).sum())
                returns[active] += reward[active]
                duration[active] += elapsed[active]
                decisions[active] += 1
                successes[active], failures[active], terminated[active] = success[active], failure[active], terminal[active]
                episode_metrics[active] = physical[active]
                if trace:
                    trace.append(frame(state))
                active &= ~done

            summary = dict(episodes=nworld, completed=int((~active).sum()), successes=int(successes.sum()),
                           success_rate=float(successes.mean()), failures=int(np.count_nonzero(failures)),
                           mean_return=float(returns.mean()), mean_simulated_seconds=float(duration.mean()))
            means = dict(zip(names, episode_metrics.mean(axis=0, dtype=np.float64).tolist()))
            rows = [dict(world=i, done=not bool(active[i]), success=bool(successes[i]), failure=int(failures[i]),
                         terminated=bool(terminated[i]), decisions=int(decisions[i]), return_sum=float(returns[i]),
                         simulated_seconds=float(duration[i]), episode_metrics=dict(zip(names, physical.tolist())))
                    for i, physical in enumerate(episode_metrics)]
            report = dict(profile=profile, checkpoint=initial_identity, stats_adaptation=False, optimizer_updates=0,
                           complete=not bool(active.any()), summary=summary, episode_metrics=means, rows=rows)
            if trace:
                world = int(np.flatnonzero(successes)[0]) if successes.any() else 0
                length = int(decisions[world]) + 1
                if picked is None or (successes[world] and not picked[0]):
                    picked = (bool(successes[world]), report, world, trace[:length])
            reports.append(report)
            atomic_json(output / "evaluation.json", reports)
            tb.log_scalars(int(learner.environment_transitions), {
                f"eval/{profile['label']}/{prefix}{k}": v for prefix, group in (("", summary), ("episode/", means))
                for k, v in group.items()})
            log("evaluation", label=profile["label"], complete=report["complete"], **summary)
        if picked is not None:
            _, report, world, trace = picked
            with (output / "unified-trace.npz").open("xb") as stream:
                np.savez_compressed(stream, **{k: np.stack([snapshot[k][world] for snapshot in trace]) for k in trace[0]})
            report.update(trace="unified-trace.npz", trace_world=world, trace_frames=len(trace))
            atomic_json(output / "evaluation.json", reports)

    current = counters(learner)
    interrupted = stopping()
    result = dict(complete=not interrupted, status=("interrupted_checkpointed" if final_checkpoint else "interrupted")
                  if interrupted else "completed", counts=counts, final_checkpoint=final_checkpoint,
                  initial_checkpoint=initial_identity, rollout_backend="unified_mjx_warp", config=asdict(cfg),
                  contracts=contracts, elapsed_s=time.monotonic() - started, planned_updates=planned_updates,
                  last_training=last_training, evaluations=reports, cumulative_learner_counters=current,
                  fresh_learner_counter_deltas={k: v - baseline[k] for k, v in current.items()})
    atomic_json(output / "result.json", result)
    log("finished", status=result["status"])
    return result
