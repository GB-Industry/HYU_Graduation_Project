"""On-carrier stance demonstrations and mean-only behavioral cloning."""

import hashlib

import jax
import jax.numpy as jp
import numpy as np
import optax

from . import gpu_learning as g


MIN_SKILL_SECONDS = .50


def collect(env, initial, *, physics_dt, finite_state, counts, stopping):
    """Record one actual episode per lane, without resets or post-terminal samples."""
    skill_index = env.metric_names.index("longest_task_window_s")
    demonstration = getattr(env, "demonstration_action", None)
    source = "demonstration_action" if callable(demonstration) else "positive_action"
    nworld = len(initial.done)

    @jax.jit
    def advance(state, action):
        executed = jp.where(state.done[:, None], 0., action)
        after = env.step(state, executed)
        return after, executed, finite_state(after)

    state = initial
    frames = []
    active = np.ones(nworld, bool)
    intervals = np.zeros(nworld, np.int64)
    failed = np.zeros(nworld, bool)
    succeeded = np.zeros(nworld, bool)
    skill = np.zeros(nworld)
    for step in range(env.horizon_steps):
        if stopping() or not active.any():
            break
        command = np.asarray(demonstration(step) if callable(demonstration) else env.positive_action)
        if (command.shape not in ((env.action_size,), (nworld, env.action_size))
                or not np.isfinite(command).all() or np.any(np.abs(command) > 1.)):
            raise ValueError("Invalid normalized stance demonstration action")
        obs = state.obs
        state, executed, valid = advance(state, jp.asarray(command, dtype=obs.dtype))
        counts["BC_interactions"] += int(active.sum())
        row, aborts, valid = jax.device_get((dict(observations=obs, actions=executed, elapsed=state.elapsed,
            done=state.done, terminated=state.terminated, success=state.success, failure=state.failure,
            true_skill_seconds=state.episode_metrics[:, skill_index]), state.operational_abort, valid))
        elapsed = row["elapsed"][active]
        if np.isfinite(elapsed).all() and np.all(elapsed >= 0.):
            native = np.rint(elapsed / physics_dt).astype(np.int64)
            intervals[active] += native
            counts["BC_native_intervals"] += int(native.sum())
        if not valid or aborts.any() or not np.isfinite(elapsed).all() or np.any(elapsed <= 0.):
            raise RuntimeError("Operational abort or invalid elapsed/nonfinite stance demonstration transition")
        if np.any(active & ~row["done"] & row["terminated"]) or np.any(~active & ~row["done"]):
            raise RuntimeError("Invalid stance demonstration terminal status")
        failed |= active & (row["failure"] != 0)
        succeeded |= active & row["done"] & row["terminated"] & row["success"]
        skill[active] = row["true_skill_seconds"][active]
        frames.append(dict(row, active=active))
        active = active & ~row["done"]

    if stopping():
        return None, None
    passing = (succeeded & ~failed
               & (intervals * physics_dt >= MIN_SKILL_SECONDS - 1e-6)
               & (skill >= MIN_SKILL_SECONDS - 1e-6))
    lanes = np.flatnonzero(passing)
    # Disjoint lane IDs, not a claim of independent physics if resets are identical.
    heldout = lanes[-1:] if lanes.size > 1 else lanes[:0]
    mask = np.stack([frame["active"] for frame in frames]) & passing
    step, world = np.nonzero(mask)
    data = {key: np.stack([frame[key] for frame in frames])[mask] for key in row}
    data.update(step=step, world=world, heldout=np.isin(world, heldout))
    report = dict(source=source, minimum_skill_seconds=MIN_SKILL_SECONDS, passing_lanes=lanes.tolist(),
                  heldout_lanes=heldout.tolist(), attempted_lanes=nworld, completed_lanes=int((~active).sum()),
                  train_samples=int((~data["heldout"]).sum()), heldout_samples=int(data["heldout"].sum()),
                  max_true_skill_seconds=float(skill.max()), max_duration_seconds=float(intervals.max() * physics_dt),
                  interactions=counts["BC_interactions"], native_intervals=counts["BC_native_intervals"])
    return data, report


def archive(path, data):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def fit(learner, config, data, *, steps, counts, stopping, clock_index=None):
    """Fit deterministic normalized actions; never carry BC Adam into PPO."""
    train = ~data["heldout"]
    obs, target = jp.asarray(data["observations"][train]), jp.asarray(data["actions"][train])
    if not len(obs) or int(learner.bc_samples) + steps * len(obs) > np.iinfo(np.int32).max:
        raise ValueError("Stance BC requires passing samples and a non-overflowing fit budget")
    if config.actor_mean_bound and bool((jp.abs(target) >= np.tanh(config.actor_mean_bound)).any()):
        raise ValueError("Stance BC witness exceeds the attainable deterministic actor range")
    # Fit the normalizer on training lanes only, including after parameter-only transfer.
    stats = g.update_stats(g.ObsStats(jp.zeros_like(learner.stats.count), jp.zeros_like(learner.stats.mean),
                                     jp.zeros_like(learner.stats.m2)), obs)
    normalized = g.normalize(stats, obs)
    fitted = {k: learner.params[k] for k in ("hidden", "actor")}
    def restrict(params):
        if clock_index is None:
            return params
        first, *rest = params["hidden"]
        mask = jp.arange(obs.shape[1]) == clock_index % obs.shape[1]
        return dict(params, hidden=[dict(first, w=first["w"] * mask[:, None]), *rest])

    fitted = restrict(fitted)
    adam = optax.adam(.003)

    def loss(params, x, y):
        mean, _, _ = g.actor_critic(dict(learner.params, **params), x, config.actor_mean_bound)
        return jp.mean(jp.square(jp.tanh(mean) - y))

    @jax.jit
    def update(params, opt):
        value, grad = jax.value_and_grad(loss)(params, normalized, target)
        updates, opt = adam.update(grad, opt)
        params = restrict(optax.apply_updates(params, updates))
        valid = jp.isfinite(value) & jp.stack([jp.isfinite(x).all() for x in jax.tree.leaves((params, opt))]).all()
        return params, opt, valid

    before = float(loss(fitted, normalized, target))
    opt = adam.init(fitted)
    for _ in range(steps):
        if stopping():
            return None, None
        fitted, opt, valid = update(fitted, opt)
        counts["BC_optimizer_attempts"] += 1
        if not bool(valid):
            raise RuntimeError("Nonfinite stance BC optimizer proposal")
        counts["BC_optimizer_accepted"] += 1

    report = dict(train_action_mse_before=before, train_action_mse=float(loss(fitted, normalized, target)),
                  heldout_action_mse=None, optimizer_steps=steps,
                  feature_scope="elapsed_clock_only" if clock_index is not None else "all_observations")
    if (~train).any():
        heldout = g.normalize(stats, jp.asarray(data["observations"][~train]))
        report["heldout_action_mse"] = float(loss(fitted, heldout, jp.asarray(data["actions"][~train])))
    if not all(np.isfinite(v) for v in report.values() if isinstance(v, (int, float))):
        raise RuntimeError("Nonfinite stance BC loss")
    params = dict(learner.params, **fitted)
    return learner._replace(params=params, stats=stats, opt_state=g.optimizer(config).init(params),
                            bc_attempts=learner.bc_attempts + steps, bc_accepted=learner.bc_accepted + steps,
                            bc_samples=learner.bc_samples + steps * len(obs)), report
