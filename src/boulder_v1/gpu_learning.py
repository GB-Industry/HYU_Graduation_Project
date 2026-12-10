"""Plain JAX/Optax learning primitives; importing this module starts no simulation.

Dispatch and financial authorization belong to the grant-bound supervisor.
smoke_update is for an already proven local smoke worker.
"""
from copy import deepcopy
from dataclasses import InitVar, asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np
import optax

ACTION_SIZE = 26
WHOLE_BODY_ACTION_SIZE = 30  # 27 joint coordinates, two grips, and support bias.
INDEPENDENT_ACTION_SIZE = 56  # C: 27 joint targets, 27 feedforward efforts, two grips.
CHECKPOINT_SCHEMA = "boulder_gpu_learner_v1"
DEMONSTRATION_SCHEMA = "boulder_gpu_demonstrations_v1"
MODES = ("scratch", "bc_initialized", "residual")
RUNNING_NORMALIZATION = "running_v1"
FROZEN_IDENTITY = "frozen_identity_v1"


@dataclass(frozen=True)
class PPOConfig:
    mode: str = "scratch"
    learning_rate: float = 1e-5
    initial_std: float = .05
    clip_ratio: float = .2
    value_coefficient: float = .5
    entropy_coefficient: float = 0.
    max_grad_norm: float = .5
    max_kl: float = .02
    gamma: float = .99
    gae_lambda: float = .95
    discount_dt: float = .02
    residual_scale: float = .1
    epochs: int = 4
    minibatches: int = 4
    actor_mean_bound: float = 2.  # Zero selects standard unbounded latent mean; tanh still bounds physical actions.
    active_actions: int = ACTION_SIZE
    # Keep legacy asdict() consumers working. Use to_manifest_config() for the full contract.
    action_size: InitVar[int] = ACTION_SIZE
    initial_std_groups: InitVar[tuple | list | None] = None
    normalization: InitVar[str] = RUNNING_NORMALIZATION

    def __post_init__(self, action_size, initial_std_groups, normalization):
        if self.mode not in MODES:
            raise ValueError("Unknown learner mode")
        if type(action_size) is not int or action_size not in (ACTION_SIZE, WHOLE_BODY_ACTION_SIZE, 31, 40, INDEPENDENT_ACTION_SIZE):
            raise ValueError("Unsupported learner action_size")
        if action_size == INDEPENDENT_ACTION_SIZE and normalization != FROZEN_IDENTITY:
            raise ValueError("Independent C PPO requires frozen identity normalization")
        if type(self.active_actions) is not int or not 1 <= self.active_actions <= action_size:
            raise ValueError("Require a bounded number of active policy coordinates")
        if action_size != ACTION_SIZE and (self.mode != "scratch" or self.active_actions != action_size):
            raise ValueError("Whole-body PPO requires scratch mode with all actions active")
        if self.active_actions != action_size and self.mode != "scratch":
            raise ValueError("Reduced action likelihoods are currently explicit scratch-policy contracts only")
        if (normalization not in (RUNNING_NORMALIZATION, FROZEN_IDENTITY)
                or (normalization == FROZEN_IDENTITY and self.mode != "scratch")):
            raise ValueError("Unsupported learner normalization mode")
        if normalization != RUNNING_NORMALIZATION:
            object.__setattr__(self, "normalization", normalization)
        for name, value in asdict(self).items():
            if name in ("mode", "epochs", "minibatches"):
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Require finite learner settings: " + name)
        if (not 0 < self.learning_rate or not 0 < self.initial_std <= 1
                or not 0 < self.clip_ratio < 1 or not 0 < self.max_grad_norm or not 0 < self.max_kl
                or not 0 < self.discount_dt or not 0 < self.residual_scale <= 1
                or not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1
                or self.value_coefficient < 0 or self.entropy_coefficient < 0 or self.actor_mean_bound<0):
            raise ValueError("Invalid learner settings")
        if any(type(v) is not int or v < 1 for v in (self.epochs, self.minibatches)):
            raise ValueError("Require positive integer epochs/minibatches")
        object.__setattr__(self, "action_size", action_size)
        # Each entry is (zero-based action indices, latent std). Unlisted coordinates
        # retain initial_std. Reject overrides outside the existing active prefix.
        if initial_std_groups is not None:
            if not isinstance(initial_std_groups, (tuple, list)):
                raise ValueError("initial_std_groups must be a sequence of (indices, std) pairs")
            groups, seen = [], set()
            for group in initial_std_groups:
                if not isinstance(group, (tuple, list)) or len(group) != 2:
                    raise ValueError("Require (indices, std) for each initial std group")
                indices, std = group
                if (not isinstance(indices, (tuple, list)) or not indices
                        or any(type(i) is not int or not 0 <= i < self.active_actions for i in indices)
                        or len(set(indices)) != len(indices) or seen.intersection(indices)):
                    raise ValueError("Initial std groups require distinct active action indices")
                if type(std) not in (int, float) or not math.exp(-7.) <= std <= 1.:
                    raise ValueError("Group initial std must be in [exp(-7), 1], within the policy's log std bounds")
                seen.update(indices)
                groups.append((tuple(sorted(indices)), float(std)))
            if groups:
                object.__setattr__(self, "initial_std_groups", tuple(sorted(groups)))

    # InitVars are not compared by the generated dataclass methods.
    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return vars(self) == vars(other)

    def __hash__(self):
        return hash(frozenset(vars(self).items()))

    def to_manifest_config(self):
        config = asdict(self)
        if self.action_size != ACTION_SIZE:
            config["action_size"] = self.action_size
        if self.initial_std_groups is not None:
            config["initial_std_groups"] = [[list(indices), std] for indices, std in self.initial_std_groups]
        if self.normalization != RUNNING_NORMALIZATION:
            config["normalization"] = self.normalization
        return config


class ObsStats(NamedTuple):
    count: jax.Array
    mean: jax.Array
    m2: jax.Array


class LearnerState(NamedTuple):
    params: dict
    opt_state: tuple
    key: jax.Array
    stats: ObsStats
    step: jax.Array  # Actual optimizer attempts, including rejected proposals.
    accepted: jax.Array
    rejected: jax.Array
    rollouts: jax.Array
    environment_transitions: jax.Array
    simulated_seconds: jax.Array
    bc_attempts: jax.Array
    bc_accepted: jax.Array
    bc_samples: jax.Array


class Rollout(NamedTuple):
    obs: jax.Array
    latent: jax.Array
    log_prob: jax.Array
    mean: jax.Array
    log_std: jax.Array
    reward: jax.Array
    value: jax.Array
    next_value: jax.Array
    duration: jax.Array
    terminated: jax.Array
    reset_mask: jax.Array
    success: jax.Array
    failure: jax.Array
    operational_abort: jax.Array


class Batch(NamedTuple):
    obs: jax.Array  # Already normalized using the rollout's frozen snapshot.
    latent: jax.Array
    log_prob: jax.Array
    mean: jax.Array
    log_std: jax.Array
    value: jax.Array
    advantage: jax.Array
    returns: jax.Array


def optimizer(config):
    return optax.chain(optax.clip_by_global_norm(config.max_grad_norm), optax.adam(config.learning_rate))


def init_learner(observation_size, *, seed=0, config=PPOConfig()):
    if type(observation_size) is not int or observation_size < 1 or type(seed) is not int:
        raise ValueError("Require positive observation size and integer seed")
    keys = jax.random.split(jax.random.PRNGKey(seed), 5)
    def layer(key, ni, no, scale=1.):
        return dict(w=jax.random.normal(key, (ni, no)) * (scale / math.sqrt(ni)), b=jp.zeros(no))
    default_log_std = math.log(config.initial_std)
    if config.initial_std_groups is None:
        log_std = jp.full((config.action_size,), default_log_std)
    else:
        overrides = {i: math.log(std) for indices, std in config.initial_std_groups for i in indices}
        log_std = jp.asarray([overrides.get(i, default_log_std) for i in range(config.action_size)])
    params = dict(hidden=[layer(keys[0], observation_size, 128), layer(keys[1], 128, 128)],
        actor=layer(keys[2], 128, config.action_size, .01), critic=layer(keys[3], 128, 1),
        log_std=log_std)
    zero = jp.asarray(0, jp.int32)
    stat_dtype = jp.float32 if config.normalization == FROZEN_IDENTITY else None
    return LearnerState(params, optimizer(config).init(params), keys[4],
        ObsStats(jp.asarray(0., jp.float32), jp.zeros(observation_size, stat_dtype), jp.zeros(observation_size, stat_dtype)),
        zero, zero, zero, zero, zero, jp.asarray(0., jp.float32), zero, zero, zero)


def update_stats(stats, observations):
    values = observations.reshape((-1, observations.shape[-1]))
    count = jp.asarray(values.shape[0], jp.float32)
    mean = jp.mean(values, axis=0)
    m2 = jp.sum(jp.square(values - mean), axis=0)
    delta, total = mean - stats.mean, stats.count + count
    return ObsStats(total, stats.mean + delta * count / total,
        stats.m2 + m2 + jp.square(delta) * stats.count * count / total)


def normalize(stats, observations, *, mode=RUNNING_NORMALIZATION):
    if mode == FROZEN_IDENTITY:
        return observations  # No centering, scaling, clipping, or cohort dependency.
    if mode != RUNNING_NORMALIZATION:
        raise ValueError("Unsupported learner normalization mode")
    variance = jp.where(stats.count > 1, stats.m2 / jp.maximum(stats.count, 1), jp.ones_like(stats.mean))
    return jp.clip((observations - stats.mean) / jp.sqrt(jp.maximum(variance, 1e-4)), -10., 10.)


def actor_critic(params, normalized_obs,mean_bound=2.):
    hidden = normalized_obs
    for layer in params["hidden"]:
        hidden = jp.tanh(hidden @ layer["w"] + layer["b"])
    mean=hidden@params["actor"]["w"]+params["actor"]["b"]
    if mean_bound>0:mean=mean_bound*jp.tanh(mean/mean_bound)
    log_std = jp.broadcast_to(jp.clip(params["log_std"], -7., .5), mean.shape)
    value = (hidden @ params["critic"]["w"] + params["critic"]["b"])[..., 0]
    return mean, log_std, value


def _check_action_width(params, action_size):
    actor = params["actor"]
    if (actor["w"].shape[-1] != action_size or actor["b"].shape != (action_size,)
            or params["log_std"].shape != (action_size,)):
        raise ValueError("Learner action width does not match config")


def tanh_log_prob(latent, mean, log_std, active_actions=None):
    latent,mean,log_std=(v[...,:active_actions] for v in (latent,mean,log_std))
    normal = -.5 * jp.square((latent - mean) * jp.exp(-log_std)) - log_std - .5 * math.log(2 * math.pi)
    log_jacobian = 2. * (math.log(2.) - latent - jax.nn.softplus(-2. * latent))
    return jp.sum(normal - log_jacobian, axis=-1)


def gaussian_kl(old_mean, old_log_std, new_mean, new_log_std, active_actions=None):
    old_mean,old_log_std,new_mean,new_log_std=(v[...,:active_actions] for v in (old_mean,old_log_std,new_mean,new_log_std))
    return jp.sum(new_log_std - old_log_std + .5 * (
        jp.exp(2. * (old_log_std - new_log_std))
        + jp.square(old_mean - new_mean) * jp.exp(-2. * new_log_std) - 1.), axis=-1)


def policy_action(learner, observations, *, key=None, baseline=None, residual_scale=.1,mean_bound=2.,active_actions=None,
                  normalization=RUNNING_NORMALIZATION):
    """Deterministic without key. A residual baseline is an action, not attachments."""
    if baseline is not None and active_actions not in (None, learner.params["log_std"].shape[-1]):
        raise ValueError("Residual baselines require all policy coordinates to be active")
    mean, log_std, value = actor_critic(learner.params, normalize(learner.stats, observations, mode=normalization),mean_bound)
    latent = mean if key is None else mean + jp.exp(log_std) * jax.random.normal(key, mean.shape)
    action = jp.tanh(latent)
    if active_actions is not None:
        action = action.at[...,active_actions:].set(0.)
    if baseline is not None:
        action = jp.clip(jp.asarray(baseline) + residual_scale * action, -1., 1.)
    return action, latent, tanh_log_prob(latent, mean, log_std,active_actions), value, mean, log_std


def infer(learner, observations, *, config, baseline=None, key=None):
    _check_action_width(learner.params, config.action_size)
    if (config.mode == "residual") != (baseline is not None):
        raise ValueError("Inference must match the restored residual/baseline contract")
    base_action = baseline(observations) if callable(baseline) else baseline
    return policy_action(learner, observations, key=key, baseline=base_action,
        residual_scale=config.residual_scale,mean_bound=config.actor_mean_bound,active_actions=config.active_actions,
        normalization=config.normalization)[0]


def evaluate(env,state,learner,steps,*,config=PPOConfig(),baseline=None):
    """Deterministic device evaluation; completed episodes never resurrect/reset."""
    if type(steps) is not int or steps<1: raise ValueError("Positive evaluation steps required")
    if getattr(env, "action_size", config.action_size) != config.action_size:
        raise ValueError("Environment action ABI mismatch")
    def interval(current,_):
        active=~current.done
        action=infer(learner,current.obs,config=config,baseline=baseline)
        after=env.step(current,action)
        return after,(jp.where(active,after.reward,0.),after.elapsed,active,
            after.operational_abort if hasattr(after,"operational_abort") else jp.zeros_like(after.done))
    final,(reward,duration,active,aborts)=jax.lax.scan(interval,state,None,length=steps)
    return final,dict(return_sum=jp.sum(reward,axis=0),simulated_seconds=jp.sum(duration,axis=0),
        active_decisions=jp.sum(active,axis=0),success=final.success,failure=final.failure,
        operational_abort=jp.any(aborts,axis=0),finite=jp.all(jp.isfinite(final.obs)))


def gae(reward, value, next_value, duration, terminated, reset_mask, *,
        gamma=.99, gae_lambda=.95, discount_dt=.02):
    """Bootstrap pre-reset observations; stop recurrence at every episode reset.

    A truncation has reset_mask=True and terminated=False. Intrinsic terminal
    transitions have both True. Duration is actual simulated transition seconds.
    """
    discount = jp.power(gamma, duration / discount_dt)
    trace_discount = jp.power(gae_lambda, duration / discount_dt)
    delta = reward + discount * jp.where(terminated, 0., next_value) - value
    def backward(carry, inputs):
        error, disc, trace, reset = inputs
        advantage = error + disc * trace * jp.where(reset, 0., carry)
        return advantage, advantage
    _, advantage = jax.lax.scan(backward, jp.zeros_like(reward[0]),
        (delta, discount, trace_discount, reset_mask), reverse=True)
    return advantage, advantage + value


def collect_rollout(env, state, learner, horizon, config, baseline=None):
    """A device-only scan. elapsed must be this transition's duration, not age."""
    _check_action_width(learner.params, config.action_size)
    if getattr(env, "action_size", config.action_size) != config.action_size:
        raise ValueError("Environment action ABI mismatch")
    def transition(carry, _):
        current, key = carry
        key, action_key = jax.random.split(key)
        base_action = baseline(current if getattr(baseline,"uses_state",False) else current.obs) if callable(baseline) else baseline
        action, latent, log_prob, value, mean, log_std = policy_action(
            learner, current.obs, key=action_key, baseline=base_action, residual_scale=config.residual_scale,
            mean_bound=config.actor_mean_bound,active_actions=config.active_actions, normalization=config.normalization)
        after = env.step(current, action)
        _, _, next_value = actor_critic(learner.params, normalize(learner.stats, after.obs, mode=config.normalization),
                                       config.actor_mean_bound)
        terminated = getattr(after, "terminated", after.done)
        record = Rollout(current.obs, latent, log_prob, mean, log_std, after.reward, value, next_value,
            after.elapsed, terminated, after.done, after.success, after.failure,
            getattr(after,"operational_abort",jp.zeros_like(after.done)))
        return (env.reset_done(after), key), record
    (state, key), rollout = jax.lax.scan(transition, (state, learner.key), None, length=horizon)
    return state, learner._replace(key=key), rollout


def rollout_batch(rollout, stats, config):
    advantage, returns = gae(rollout.reward, rollout.value, rollout.next_value, rollout.duration,
        rollout.terminated, rollout.reset_mask, gamma=config.gamma, gae_lambda=config.gae_lambda,
        discount_dt=config.discount_dt)
    advantage = (advantage - jp.mean(advantage)) / jp.sqrt(jp.var(advantage) + 1e-8)
    batch = Batch(normalize(stats, rollout.obs, mode=config.normalization), rollout.latent, rollout.log_prob, rollout.mean,
        rollout.log_std, rollout.value, advantage, returns)
    return jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), batch)


def ppo_loss(params, batch, config):
    _check_action_width(params, config.action_size)
    mean, log_std, value = actor_critic(params, batch.obs,config.actor_mean_bound)
    log_prob = tanh_log_prob(batch.latent, mean, log_std,config.active_actions)
    ratio = jp.exp(log_prob - batch.log_prob)
    policy_loss = -jp.mean(jp.minimum(ratio * batch.advantage,
        jp.clip(ratio, 1. - config.clip_ratio, 1. + config.clip_ratio) * batch.advantage))
    clipped_value = batch.value + jp.clip(value - batch.value, -config.clip_ratio, config.clip_ratio)
    value_loss = .5 * jp.mean(jp.maximum(jp.square(value - batch.returns), jp.square(clipped_value - batch.returns)))
    # This is latent Gaussian entropy, not a claim about clipped residual actions.
    entropy = jp.mean(jp.sum(log_std[...,:config.active_actions] + .5 * math.log(2. * math.pi * math.e), axis=-1))
    loss = policy_loss + config.value_coefficient * value_loss - config.entropy_coefficient * entropy
    return loss, dict(policy_loss=policy_loss, value_loss=value_loss, latent_entropy=entropy)


def transactional_update(learner, gradients, full_batch, config, *, loss_finite=True):
    """One real Adam proposal. Check all rollout states before committing anything."""
    _check_action_width(learner.params, config.action_size)
    changes, proposed_opt = optimizer(config).update(gradients, learner.opt_state, learner.params)
    proposed_params = optax.apply_updates(learner.params, changes)
    mean, log_std, value = actor_critic(proposed_params, full_batch.obs,config.actor_mean_bound)
    kl = jp.mean(gaussian_kl(full_batch.mean, full_batch.log_std, mean, log_std,config.active_actions))
    leaves = jax.tree.leaves((gradients, proposed_params, proposed_opt))
    gradient_norm = optax.global_norm(gradients)
    finite = (jp.asarray(loss_finite) & jp.isfinite(kl) & jp.isfinite(gradient_norm)
        & jp.all(jp.isfinite(mean)) & jp.all(jp.isfinite(log_std)) & jp.all(jp.isfinite(value)))
    for leaf in leaves:
        finite = finite & jp.all(jp.isfinite(leaf))
    accepted = finite & (kl <= config.max_kl) & (kl >= -1e-5)
    params, opt_state = jax.lax.cond(accepted, lambda: (proposed_params, proposed_opt),
        lambda: (learner.params, learner.opt_state))
    updated = learner._replace(params=params, opt_state=opt_state, step=learner.step + 1,
        accepted=learner.accepted + accepted.astype(jp.int32),
        rejected=learner.rejected + (~accepted).astype(jp.int32))
    return updated, dict(accepted=accepted, proposal_finite=finite, proposal_kl=kl,
        gradient_norm=gradient_norm)


def ppo_minibatch(learner, minibatch, full_batch, config):
    (loss, metrics), gradients = jax.value_and_grad(ppo_loss, has_aux=True)(learner.params, minibatch, config)
    learner, proposal = transactional_update(learner, gradients, full_batch, config, loss_finite=jp.isfinite(loss))
    return learner, metrics | proposal | dict(loss=loss)


def summarize_proposals(attempts):
    """Scalar diagnostics over a nonempty sequence of PPO attempts, including rejections."""
    kl, finite, accepted = (jp.stack([m[key] for m in attempts]) for key in
        ("proposal_kl", "proposal_finite", "accepted"))
    valid_kl = jp.isfinite(kl)
    count = jp.sum(valid_kl, dtype=jp.int32)
    # Zero is a placeholder when there are no finite KL readings; check count.
    return dict(proposal_kl_max=jp.where(count > 0, jp.max(jp.where(valid_kl, kl, -jp.inf)), 0.),
        proposal_kl_mean=jp.sum(jp.where(valid_kl, kl, 0.) / jp.maximum(count, 1)),
        proposal_kl_finite_count=count,
        proposal_kl_rejected_count=jp.sum(finite & ~accepted, dtype=jp.int32),
        proposal_nonfinite_rejected_count=jp.sum(~finite & ~accepted, dtype=jp.int32))


def training_kernels(env,horizon,config=PPOConfig(),baseline=None):
    """Keep compiled kernels across logging/checkpoint segments and resume cycles."""
    return (jax.jit(lambda current,policy:collect_rollout(env,current,policy,horizon,config,baseline)),
        jax.jit(lambda policy,mini,full:ppo_minibatch(policy,mini,full,config)))


def train(env, state, *, updates, horizon, budget, learner=None, config=PPOConfig(),
        baseline=None, demonstrations=None, bc_updates=0,kernels=None):
    """Executable library pipeline; caller must supply an independently granted budget.

    updates counts rollout/update cycles, NOT Adam calls. Adam attempts are
    updates * epochs * minibatches, plus any explicit BC initialization attempts.
    Proposal KL and rejection diagnostics cover PPO attempts only, not BC.
    Rollout and minibatch kernels are device-resident. One necessary scalar
    operational-abort check at the rollout boundary prevents corrupt training.
    """
    if any(type(v) is not int or v < 1 for v in (updates, horizon)):
        raise ValueError("Require positive rollout/update counts")
    if not callable(getattr(budget, "charge", None)):
        raise ValueError("An independently granted optimizer budget is required before any rollout")
    if env.action_size != config.action_size or state.obs.shape[-1] != env.observation_size:
        raise ValueError("Environment observation/action ABI mismatch")
    samples = horizon * state.obs.shape[0]
    if samples % config.minibatches:
        raise ValueError("Rollout samples must divide evenly into minibatches")
    if (config.mode == "residual") != (baseline is not None):
        raise ValueError("Residual mode requires an explicit baseline; other modes forbid it")
    if type(bc_updates) is not int or bc_updates < 0:
        raise ValueError("Invalid explicit BC update count")
    learner = init_learner(env.observation_size, config=config) if learner is None else learner
    _check_action_width(learner.params, config.action_size)
    if config.normalization == FROZEN_IDENTITY:
        validate_frozen_identity_stats(learner.stats, env.observation_size)
    initial = learner
    bc_metrics = None
    if config.mode == "bc_initialized":
        if demonstrations is None:
            raise ValueError("BC-initialized PPO requires validated exported demonstrations")
        if bc_updates:
            learner, bc_metrics = bc_initialize(learner, demonstrations, updates=bc_updates, budget=budget, config=config)
        if not int(learner.bc_accepted):
            raise ValueError("No BC proposal was accepted; never silently fall back to scratch")
    elif demonstrations is not None or bc_updates:
        raise ValueError("BC data/updates require explicit bc_initialized mode")
    collect,update=training_kernels(env,horizon,config,baseline) if kernels is None else kernels
    reward_sum = jp.asarray(0.)
    success_count, failure_count = jp.asarray(0, jp.int32), jp.asarray(0, jp.int32)
    proposals = []
    for _ in range(updates):
        # Admission boundary only: freeze this snapshot for the entire rollout
        # and all of its epochs. No post-update normalization shift escapes KL.
        if config.normalization == RUNNING_NORMALIZATION:
            learner = learner._replace(stats=update_stats(learner.stats, state.obs))
        state, learner, rollout = collect(state, learner)
        if config.normalization == FROZEN_IDENTITY:
            validate_frozen_identity_stats(learner.stats, env.observation_size)
        if bool(jp.any(rollout.operational_abort)):
            raise RuntimeError("Operational simulation overflow; discard rollout, never train it as physical failure")
        batch = rollout_batch(rollout, learner.stats, config)
        learner = learner._replace(rollouts=learner.rollouts + 1,
            environment_transitions=learner.environment_transitions + samples,
            simulated_seconds=learner.simulated_seconds + jp.sum(rollout.duration))
        for _ in range(config.epochs):
            key, permutation_key = jax.random.split(learner.key)
            learner = learner._replace(key=key)
            permutation = jax.random.permutation(permutation_key, samples)
            for index in range(config.minibatches):
                indices = permutation[index * (samples // config.minibatches):(index + 1) * (samples // config.minibatches)]
                mini = jax.tree.map(lambda x: x[indices], batch)
                budget.charge("optimizer_updates")
                learner, metrics = update(learner, mini, batch)
                proposals.append(metrics)
        if config.normalization == FROZEN_IDENTITY:
            validate_frozen_identity_stats(learner.stats, env.observation_size)
        reward_sum = reward_sum + jp.mean(rollout.reward)
        success_count = success_count + jp.sum(rollout.success & rollout.reset_mask)
        failure_count = failure_count + jp.sum((rollout.failure != 0) & rollout.reset_mask)
    proposal_stats = summarize_proposals(proposals)
    metrics = dict(mode=config.mode, optimizer_attempted=learner.step - initial.step,
        optimizer_accepted=learner.accepted - initial.accepted, optimizer_rejected=learner.rejected - initial.rejected,
        environment_transitions=learner.environment_transitions - initial.environment_transitions,
        simulated_seconds=learner.simulated_seconds - initial.simulated_seconds,
        mean_reward=reward_sum / updates, success_transitions=success_count,
        failure_transitions=failure_count, proposals_finite=proposal_stats["proposal_nonfinite_rejected_count"] == 0,
        bc=bc_metrics, physical_qualification=False, diagnostic_value_loss=metrics["value_loss"],
        diagnostic_policy_loss=metrics["policy_loss"],diagnostic_gradient_norm=metrics["gradient_norm"],
        diagnostic_latent_entropy=metrics["latent_entropy"]) | proposal_stats
    return state, learner, metrics


def smoke_update(env, state, updates=1, horizon=8, budget=None):
    if (budget is None or type(updates) is not int or not 1 <= updates <= 2
            or type(horizon) is not int or not 1 <= horizon <= 32 or not 1 <= state.obs.shape[0] <= 1024):
        raise ValueError("Smoke requires a granted budget, <=2 Adam calls, horizon <=32 and <=1024 worlds")
    state, _, metrics = train(env, state, updates=updates, horizon=horizon, budget=budget,
        config=PPOConfig(epochs=1, minibatches=1))
    return state, metrics


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def checkpoint_manifest_sha256(manifest):
    """Pin the exact bytes written by save_checkpoint, not a reread of the file."""
    return hashlib.sha256(_json_bytes(manifest)).hexdigest()


def _digest_arrays(domain, metadata, arrays):
    digest = hashlib.sha256(_json_bytes(dict(domain=domain, metadata=metadata)))
    for name, array in arrays:
        array = np.asarray(array)
        little = array.astype(array.dtype.newbyteorder("<"), copy=False)
        digest.update(_json_bytes(dict(name=name, shape=list(array.shape), dtype=little.dtype.str)))
        digest.update(little.tobytes(order="C"))
    return digest.hexdigest()


def validate_frozen_identity_stats(stats, observation_size):
    """The identity transform's serialized stats must be canonical +0 float32."""
    arrays = tuple(np.asarray(x) for x in stats)
    if any(x.shape != shape or x.dtype != np.float32 or np.any(x.view(np.uint32))
           for x, shape in zip(arrays, ((), (observation_size,), (observation_size,)), strict=True)):
        raise ValueError("Frozen identity normalization stats drift")


def frozen_identity_contract(observation_size):
    zeros = np.zeros(observation_size, np.float32)
    arrays = dict(count=np.zeros((), np.float32), mean=zeros, m2=zeros)
    return dict(id=FROZEN_IDENTITY, source="fixed_no_data",
                stats_sha256=_digest_arrays(FROZEN_IDENTITY, {}, arrays.items()))


def normalized_policy_sha256(learner, *, config, contracts):
    """Fingerprint pure inference, not critic, optimizer, counters or evaluation geometry."""
    size = contracts["observation"]["size"]
    normalization = contracts.get("normalization")
    if (config.normalization != FROZEN_IDENTITY or normalization != frozen_identity_contract(size)):
        raise ValueError("Missing or mismatched frozen identity normalization contract")
    validate_frozen_identity_stats(learner.stats, size)
    _check_action_width(learner.params, config.action_size)
    params = {k: learner.params[k] for k in ("hidden", "actor", "log_std")}
    arrays = ((jax.tree_util.keystr(path), array) for path, array in jax.tree.leaves_with_path(params))
    semantics = dict(normalization=normalization, observation=contracts["observation"], action=contracts["action"],
                     active_actions=config.active_actions, actor_mean_bound=float(config.actor_mean_bound),
                     matmul_precision=contracts.get("unified_worker", {}).get("matmul_precision"))
    return _digest_arrays("boulder_tanh_gaussian_policy_v1", semantics, arrays)


def _uses_frozen_identity(config, contracts):
    if config.normalization == FROZEN_IDENTITY:
        return True
    if "normalization" in contracts:
        raise ValueError("Normalization contract requires the matching explicit PPO mode")
    return False


def _contracts(contracts, *, action_size=ACTION_SIZE):
    required = {"model_abi", "observation", "action", "profile", "environment"}
    if (not isinstance(contracts, dict) or not required <= contracts.keys()
            or not isinstance(contracts["model_abi"], dict) or not contracts["model_abi"]
            or contracts["profile"] not in ("baseline", "longer", "shorter")
            or not isinstance(contracts["environment"], dict) or not contracts["environment"]
            or not isinstance(contracts["observation"], dict)
            or not isinstance(contracts["observation"].get("id"), str) or not contracts["observation"]["id"]
            or type(contracts["observation"].get("size")) is not int or contracts["observation"]["size"] < 1
            or not isinstance(contracts["action"], dict)
            or not isinstance(contracts["action"].get("id"), str) or not contracts["action"]["id"]
            or type(contracts["action"].get("size")) is not int or contracts["action"]["size"] != action_size):
        raise ValueError("Require explicit model/observation/action/profile/environment contracts")
    _json_bytes(contracts)
    return contracts


def save_checkpoint(directory, learner, *, config, contracts, curriculum=None, external_cost_totals=None):
    """Exclusive directory; manifest is the atomic commit marker. Never pickle."""
    contracts = _contracts(contracts, action_size=config.action_size)
    _check_action_width(learner.params, config.action_size)
    if learner.stats.mean.shape != (contracts["observation"]["size"],):
        raise ValueError("Checkpoint observation contract mismatch")
    if config.mode == "residual" and not contracts.get("baseline"):
        raise ValueError("Residual checkpoint must bind the supplied baseline contract")
    if config.mode == "bc_initialized" and not contracts.get("demonstrations"):
        raise ValueError("BC checkpoint must bind the validated demonstration exporter identity")
    if external_cost_totals is not None and (not isinstance(external_cost_totals, dict) or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in external_cost_totals.values())):
        raise ValueError("External cumulative cost totals must be finite and nonnegative")
    leaves, _ = jax.tree.flatten(learner)
    arrays = {f"leaf_{i:04d}": np.asarray(value) for i, value in enumerate(leaves)}
    if any(value.dtype.hasobject or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Cannot checkpoint nonfinite/object training state")
    policy_sha256 = (normalized_policy_sha256(learner, config=config, contracts=contracts)
                     if _uses_frozen_identity(config, contracts) else None)
    directory = Path(directory).absolute()
    if directory != directory.resolve():
        raise ValueError("Require canonical checkpoint directory")
    manifest = dict(schema=CHECKPOINT_SCHEMA, config=config.to_manifest_config(), contracts=contracts,
        curriculum=curriculum, external_cost_totals=external_cost_totals,
        versions=dict(jax=jax.__version__, optax=optax.__version__),
        arrays={name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name, value in arrays.items()},
        dynamics_state_saved=False, resume_semantics="fresh_admitted_episode_resets_not_bit_exact_rollout",
        optimizer_step_semantics="Adam attempts, including rejected proposals; optimizer moments advance only on acceptance")
    if policy_sha256 is not None:
        manifest["policy_sha256"] = policy_sha256
    _json_bytes(manifest)
    directory.mkdir(exist_ok=False)
    # No rename may replace an existing checkpoint. A crash before manifest.json
    # leaves an incomplete directory which restore refuses, not a valid snapshot.
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".state-", suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.rename(temporary, directory / "state.npz")
    manifest["state_sha256"] = _sha(directory / "state.npz")
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".manifest-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(_json_bytes(manifest))
        stream.flush()
        os.fsync(stream.fileno())
    os.rename(temporary, directory / "manifest.json")
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return manifest


@dataclass(frozen=True)
class _CheckpointSnapshot:
    _manifest: dict
    state_bytes: bytes
    manifest_sha256: str | None  # Explicit caller pins, not merely digests computed from disk.
    state_sha256: str | None

    @property
    def manifest(self):
        return deepcopy(self._manifest)


def _checkpoint_bytes(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Require regular checkpoint files")
        return stream.read()


def _unique_json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate checkpoint manifest key")
    return result


def _reject_json_constant(token):
    raise ValueError(f"Invalid checkpoint manifest number: {token}")


def read_checkpoint(directory, *, expected_manifest_sha256=None, expected_state_sha256=None):
    """Snapshot checkpoint bytes; never hash then reopen a file for parsing."""
    directory = Path(directory).absolute()
    if directory != directory.resolve() or any((directory / name).is_symlink() for name in ("manifest.json", "state.npz")):
        raise ValueError("Require canonical checkpoint files")
    for pin in (expected_manifest_sha256, expected_state_sha256):
        if pin is not None and (not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin)):
            raise ValueError("Invalid checkpoint SHA-256 pin")
    raw_manifest = _checkpoint_bytes(directory / "manifest.json")
    if (expected_manifest_sha256 is not None
            and hashlib.sha256(raw_manifest).hexdigest() != expected_manifest_sha256):
        raise ValueError("Explicit checkpoint manifest pin mismatch")
    manifest = (json.loads(raw_manifest, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant)
                if expected_manifest_sha256 is not None else json.loads(raw_manifest))
    if (not isinstance(manifest, dict) or manifest.get("schema") != CHECKPOINT_SCHEMA
            or not isinstance(manifest.get("contracts"), dict) or not isinstance(manifest.get("config"), dict)):
        raise ValueError("Checkpoint schema mismatch")
    state_bytes = _checkpoint_bytes(directory / "state.npz")
    state_sha256 = hashlib.sha256(state_bytes).hexdigest()
    if expected_state_sha256 is not None and state_sha256 != expected_state_sha256:
        raise ValueError("Explicit checkpoint state pin mismatch")
    if manifest.get("state_sha256") != state_sha256:
        raise ValueError("Checkpoint state hash mismatch")
    if ("policy_sha256" in manifest or "normalization" in manifest.get("contracts", {})
            or manifest.get("config", {}).get("normalization") == FROZEN_IDENTITY):
        if expected_manifest_sha256 is None or expected_state_sha256 is None:
            raise ValueError("Frozen identity checkpoint requires both manifest and state pins")
    return _CheckpointSnapshot(manifest, state_bytes, expected_manifest_sha256, expected_state_sha256)


def restore_checkpoint(snapshot, *, expected_contracts, template_factory=None):
    """Restore from the same verified manifest and state used to select the policy ABI."""
    manifest = snapshot.manifest
    if (manifest.get("schema") != CHECKPOINT_SCHEMA or manifest.get("contracts") != expected_contracts
            or manifest.get("versions") != dict(jax=jax.__version__, optax=optax.__version__)
            or manifest.get("dynamics_state_saved") is not False
            or manifest.get("resume_semantics") != "fresh_admitted_episode_resets_not_bit_exact_rollout"):
        raise ValueError("Checkpoint hash/version/model/profile/ABI contract mismatch")
    config = PPOConfig(**manifest["config"])
    _contracts(expected_contracts, action_size=config.action_size)
    frozen = _uses_frozen_identity(config, expected_contracts)
    if ((config.mode == "residual" and not expected_contracts.get("baseline"))
            or (config.mode == "bc_initialized" and not expected_contracts.get("demonstrations"))):
        raise ValueError("Missing checkpoint baseline/demonstration contract")
    template = init_learner(expected_contracts["observation"]["size"], config=config)
    if template_factory is not None:
        template = template_factory(template, config)
    _check_action_width(template.params, config.action_size)
    leaves, tree = jax.tree.flatten(template)
    expected = {f"leaf_{i:04d}": dict(shape=list(x.shape), dtype=str(x.dtype)) for i, x in enumerate(leaves)}
    if manifest.get("arrays") != expected:
        raise ValueError("Checkpoint training-state layout mismatch")
    with np.load(io.BytesIO(snapshot.state_bytes), allow_pickle=False) as archive:
        if len(archive.files) != len(expected) or set(archive.files) != set(expected):
            raise ValueError("Checkpoint array inventory mismatch")
        restored = []
        for name, spec in expected.items():
            value = archive[name]
            if list(value.shape) != spec["shape"] or str(value.dtype) != spec["dtype"] or not np.isfinite(value).all():
                raise ValueError("Invalid checkpoint array: " + name)
            restored.append(jp.asarray(value))
    learner = jax.tree.unflatten(tree, restored)
    if frozen:
        if not snapshot.manifest_sha256 or not snapshot.state_sha256:
            raise ValueError("Frozen identity checkpoint requires both manifest and state pins")
        if manifest.get("policy_sha256") != normalized_policy_sha256(learner, config=config, contracts=expected_contracts):
            raise ValueError("Checkpoint normalized policy identity mismatch")
    return learner, config, manifest


def load_checkpoint(directory, *, expected_contracts, template_factory=None,
                    expected_manifest_sha256=None, expected_state_sha256=None):
    snapshot = read_checkpoint(directory, expected_manifest_sha256=expected_manifest_sha256,
                               expected_state_sha256=expected_state_sha256)
    return restore_checkpoint(snapshot, expected_contracts=expected_contracts, template_factory=template_factory)


@dataclass(frozen=True)
class Demonstrations:
    train_obs: np.ndarray
    train_actions: np.ndarray
    validation_obs: np.ndarray
    validation_actions: np.ndarray
    manifest: dict
    manifest_sha256: str


def load_demonstrations(path, *, expected_contracts):
    """Accept a validated 26-wide BC exporter manifest, never a bare trajectory NPZ."""
    path = Path(path).absolute()
    if path != path.resolve():
        raise ValueError("Require canonical demonstration manifest")
    manifest = json.loads(path.read_text())
    if (manifest.get("schema") != DEMONSTRATION_SCHEMA or manifest.get("accepted") is not True
            or manifest.get("export_kind") != "validated_control_demonstrations"
            or manifest.get("contracts") != _contracts(expected_contracts, action_size=ACTION_SIZE)):
        raise ValueError("Demonstration exporter acceptance/model/ABI contract mismatch")
    files = {}
    for kind in ("data", "validation"):
        spec = manifest.get(kind, {})
        name = spec.get("file", "")
        file = path.parent / name
        if (not name or Path(name).name != name or file != file.resolve() or not file.is_file()
                or spec.get("sha256") != _sha(file)):
            raise ValueError("Demonstration file/hash mismatch: " + kind)
        files[kind] = file
    report = json.loads(files["validation"].read_text())
    if (report.get("schema") != "boulder_gpu_demonstration_validation_v1" or report.get("accepted") is not True
            or report.get("data_sha256") != manifest["data"]["sha256"]
            or report.get("contracts") != expected_contracts):
        raise ValueError("Demonstration validation evidence mismatch")
    split = manifest.get("split", {})
    train_ids, validation_ids = split.get("train_episode_ids"), split.get("validation_episode_ids")
    if (not isinstance(train_ids, list) or not isinstance(validation_ids, list) or not train_ids or not validation_ids
            or any(type(i) is not int or i < 0 for i in train_ids + validation_ids)
            or len(set(train_ids + validation_ids)) != len(train_ids + validation_ids)):
        raise ValueError("Require disjoint, nonempty episode-level train/validation splits")
    with np.load(files["data"], allow_pickle=False) as archive:
        if set(archive.files) != {"observations", "actions", "episode_id"}:
            raise ValueError("Require explicitly aligned observation/action/episode data")
        obs, actions, episode = (archive[name] for name in ("observations", "actions", "episode_id"))
    if (obs.ndim != 2 or obs.shape[1] != expected_contracts["observation"]["size"]
            or actions.shape != (len(obs), ACTION_SIZE) or episode.shape != (len(obs),)
            or obs.dtype != np.float32 or actions.dtype != np.float32 or episode.dtype.kind not in "iu"
            or not np.isfinite(obs).all() or not np.isfinite(actions).all() or np.any(np.abs(actions) > 1)
            or set(episode.tolist()) != set(train_ids + validation_ids)):
        raise ValueError("Invalid/nonfinite/misaligned demonstration arrays")
    episodes = report.get("episodes", {})
    if set(episodes) != {str(i) for i in train_ids + validation_ids} or any(
            any(episodes[str(i)].get(k) is not True for k in
                ("physical_success", "action_alignment_verified", "no_scripted_attachments"))
            for i in train_ids + validation_ids):
        raise ValueError("Demonstration episodes lack accepted physical/action evidence")
    cost = manifest.get("collection_cost", {})
    if (set(cost) != {"native_intervals", "active_seconds", "usd"}
            or type(cost["native_intervals"]) is not int or cost["native_intervals"] < 0
            or any(type(cost[k]) not in (int, float) or not math.isfinite(cost[k]) or cost[k] < 0
                for k in ("active_seconds", "usd"))):
        raise ValueError("Require separate nonnegative demonstration collection costs")
    train = np.isin(episode, train_ids)
    return Demonstrations(obs[train], actions[train], obs[~train], actions[~train], manifest, _sha(path))


def bc_initialize(learner, demonstrations, *, updates, budget, config):
    if (config.mode != "bc_initialized" or not isinstance(demonstrations, Demonstrations)
            or type(updates) is not int or updates < 1 or not callable(getattr(budget, "charge", None))):
        raise ValueError("BC requires explicit mode, validated exporter data and positive attempts")
    _check_action_width(learner.params, config.action_size)
    if (demonstrations.train_actions.shape != (len(demonstrations.train_obs), ACTION_SIZE)
            or demonstrations.validation_actions.shape != (len(demonstrations.validation_obs), ACTION_SIZE)):
        raise ValueError("BC requires aligned 26-wide demonstration actions")
    obs, actions = jp.asarray(demonstrations.train_obs), jp.asarray(demonstrations.train_actions)
    learner = learner._replace(stats=update_stats(learner.stats, obs))
    normalized = normalize(learner.stats, obs)
    latent = jp.arctanh(jp.clip(actions, -1. + 1e-6, 1. - 1e-6))
    def step(current, indices):
        mean, log_std, value = actor_critic(current.params, normalized,config.actor_mean_bound)
        full = Batch(normalized, latent, tanh_log_prob(latent, mean, log_std), mean, log_std,
            value, jp.zeros_like(value), value)
        def loss(params):
            mu, sigma, _ = actor_critic(params, normalized[indices],config.actor_mean_bound)
            return -jp.mean(tanh_log_prob(latent[indices], mu, sigma))
        value, gradients = jax.value_and_grad(loss)(current.params)
        current, metrics = transactional_update(current, gradients, full, config, loss_finite=jp.isfinite(value))
        return current._replace(bc_attempts=current.bc_attempts + 1,
            bc_accepted=current.bc_accepted + metrics["accepted"].astype(jp.int32),
            bc_samples=current.bc_samples + len(indices)), metrics
    update = jax.jit(step)
    initial = learner
    for _ in range(updates):
        key, permutation_key = jax.random.split(learner.key)
        learner = learner._replace(key=key)
        indices = jax.random.permutation(permutation_key, len(obs))
        budget.charge("optimizer_updates")
        learner, _ = update(learner, indices)
    validation_mean, _, _ = actor_critic(learner.params,
        normalize(learner.stats, jp.asarray(demonstrations.validation_obs)),config.actor_mean_bound)
    return learner, dict(optimizer_attempted=learner.step - initial.step,
        optimizer_accepted=learner.accepted - initial.accepted, optimizer_rejected=learner.rejected - initial.rejected,
        training_samples=learner.bc_samples - initial.bc_samples,
        heldout_action_mse=jp.mean(jp.square(jp.tanh(validation_mean) - demonstrations.validation_actions)),
        demonstration_manifest_sha256=demonstrations.manifest_sha256,
        collection_cost=demonstrations.manifest["collection_cost"], physical_qualification=False)
