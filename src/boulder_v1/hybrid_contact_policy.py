"""Teacher-free PPO for the ten-channel contact controller's 26-wide carrier."""
import math
from typing import NamedTuple

import jax
import jax.numpy as jp
import optax

from . import gpu_learning as g

POLICY_ID = "contact_hybrid_grip_ppo_v1"
CONTINUOUS_CHANNELS = (0, 1, 2, 3, 4, 5, 6, 7, 9)
GRIP_CHANNEL = 8
GRIP_LABELS = ("maintain", "release", "acquire")
GRIP_INTENTS = (0., -1., 1.)


def _check_config(config):
    if config.mode != "scratch" or config.active_actions != 10:
        raise ValueError("Hybrid grip requires the teacher-free, ten-active-channel contact ABI")


def initialize(learner, config):
    """Numeric import only: retain the four historical layers and observation stats.

    A separate zero-initialized head starts with uniform exploration (deterministic
    argmax starts at maintain). Adam moments reset; cumulative accounting does not.
    This is not a hybrid checkpoint restore or a BC/residual initializer.
    """
    _check_config(config)
    p = learner.params
    if (set(p) != {"hidden", "actor", "critic", "log_std"} or len(p["hidden"]) != 2
            or p["log_std"].shape != (g.ACTION_SIZE,)):
        raise ValueError("Expected a historical four-layer continuous policy")
    shapes = ((learner.stats.mean.shape[0], 128), (128, 128), (128, g.ACTION_SIZE), (128, 1))
    if any(set(layer) != {"w", "b"} or layer["w"].shape != shape or layer["b"].shape != shape[1:]
           for layer, shape in zip((*p["hidden"], p["actor"], p["critic"]), shapes)):
        raise ValueError("Historical continuous layer shape mismatch")
    if any(int(getattr(learner, name)) for name in ("bc_attempts", "bc_accepted", "bc_samples")):
        raise ValueError("Hybrid curriculum initialization forbids BC provenance")
    dtype = p["actor"]["w"].dtype
    params = dict(p, grip=dict(w=jp.zeros((128, 3), dtype), b=jp.zeros(3, dtype)))
    return learner._replace(params=params, opt_state=g.optimizer(config).init(params))


def actor_critic(params, normalized_obs, mean_bound=2.):
    hidden = normalized_obs
    for layer in params["hidden"]:
        hidden = jp.tanh(hidden @ layer["w"] + layer["b"])
    # Compute the historical dense layer as-is before gathering active channels.
    mean = hidden @ params["actor"]["w"] + params["actor"]["b"]
    if mean_bound > 0:
        mean = mean_bound * jp.tanh(mean / mean_bound)
    channels = jp.asarray(CONTINUOUS_CHANNELS)
    mean = mean[..., channels]
    log_std = jp.broadcast_to(jp.clip(params["log_std"][channels], -7., .5), mean.shape)
    logits = hidden @ params["grip"]["w"] + params["grip"]["b"]
    value = (hidden @ params["critic"]["w"] + params["critic"]["b"])[..., 0]
    return mean, log_std, logits, value


def encode_action(latent, grip):
    action = jp.zeros((*latent.shape[:-1], g.ACTION_SIZE), latent.dtype)
    action = action.at[..., jp.asarray(CONTINUOUS_CHANNELS)].set(jp.tanh(latent))
    return action.at[..., GRIP_CHANNEL].set(jp.asarray(GRIP_INTENTS, latent.dtype)[grip])


def log_prob(latent, grip, mean, log_std, logits):
    grip_lp = jp.take_along_axis(jax.nn.log_softmax(logits), grip[..., None], axis=-1)[..., 0]
    return g.tanh_log_prob(latent, mean, log_std, len(CONTINUOUS_CHANNELS)) + grip_lp


def kl_divergence(old_mean, old_log_std, old_logits, mean, log_std, logits):
    old_lp, new_lp = jax.nn.log_softmax(old_logits), jax.nn.log_softmax(logits)
    grip_kl = jp.sum(jp.exp(old_lp) * (old_lp - new_lp), axis=-1)
    return g.gaussian_kl(old_mean, old_log_std, mean, log_std, len(CONTINUOUS_CHANNELS)) + grip_kl


def entropy(log_std, logits):
    """Latent Gaussian entropy plus exact categorical entropy (PPO regularizer)."""
    lp = jax.nn.log_softmax(logits)
    return jp.sum(log_std + .5 * math.log(2. * math.pi * math.e), axis=-1) - jp.sum(jp.exp(lp) * lp, axis=-1)


class Draw(NamedTuple):
    action: jax.Array
    latent: jax.Array
    grip: jax.Array
    log_prob: jax.Array
    value: jax.Array
    mean: jax.Array
    log_std: jax.Array
    logits: jax.Array


def policy_action(learner, observations, *, key=None, mean_bound=2.):
    mean, log_std, logits, value = actor_critic(learner.params, g.normalize(learner.stats, observations), mean_bound)
    if key is None:
        latent, grip = mean, jp.argmax(logits, axis=-1)
    else:
        gaussian_key, grip_key = jax.random.split(key)
        latent = mean + jp.exp(log_std) * jax.random.normal(gaussian_key, mean.shape, dtype=mean.dtype)
        grip = jax.random.categorical(grip_key, logits, axis=-1)
    return Draw(encode_action(latent, grip), latent, grip, log_prob(latent, grip, mean, log_std, logits),
                value, mean, log_std, logits)


def infer(learner, observations, *, config, key=None):
    _check_config(config)
    return policy_action(learner, observations, key=key, mean_bound=config.actor_mean_bound).action


class Rollout(NamedTuple):
    base: g.Rollout
    grip: jax.Array
    logits: jax.Array

    def __getattr__(self, name):
        return getattr(self.base, name)


class Batch(NamedTuple):
    base: g.Batch
    grip: jax.Array
    logits: jax.Array


def collect_rollout(env, state, learner, horizon, config):
    """Use only learner actions. The carrier owns stepping and reset sampling."""
    _check_config(config)
    if env.action_size != g.ACTION_SIZE:
        raise ValueError("Use the existing 26-wide contact training carrier")

    def transition(carry, _):
        current, key = carry
        key, action_key = jax.random.split(key)
        d = policy_action(learner, current.obs, key=action_key, mean_bound=config.actor_mean_bound)
        after = env.step(current, d.action)
        *_, next_value = actor_critic(learner.params, g.normalize(learner.stats, after.obs), config.actor_mean_bound)
        base = g.Rollout(current.obs, d.latent, d.log_prob, d.mean, d.log_std, after.reward, d.value,
            next_value, after.elapsed, getattr(after, "terminated", after.done), after.done, after.success,
            after.failure, getattr(after, "operational_abort", jp.zeros_like(after.done)))
        return (env.reset_done(after), key), Rollout(base, d.grip, d.logits)

    (state, key), rollout = jax.lax.scan(transition, (state, learner.key), None, length=horizon)
    return state, learner._replace(key=key), rollout


def rollout_batch(rollout, stats, config):
    return Batch(g.rollout_batch(rollout.base, stats, config), rollout.grip.reshape(-1),
                 rollout.logits.reshape(-1, len(GRIP_LABELS)))


def ppo_loss(params, batch, config):
    b = batch.base
    mean, log_std, logits, value = actor_critic(params, b.obs, config.actor_mean_bound)
    ratio = jp.exp(log_prob(b.latent, batch.grip, mean, log_std, logits) - b.log_prob)
    policy_loss = -jp.mean(jp.minimum(ratio * b.advantage,
        jp.clip(ratio, 1. - config.clip_ratio, 1. + config.clip_ratio) * b.advantage))
    clipped_value = b.value + jp.clip(value - b.value, -config.clip_ratio, config.clip_ratio)
    value_loss = .5 * jp.mean(jp.maximum(jp.square(value - b.returns), jp.square(clipped_value - b.returns)))
    hybrid_entropy = jp.mean(entropy(log_std, logits))
    loss = policy_loss + config.value_coefficient * value_loss - config.entropy_coefficient * hybrid_entropy
    return loss, dict(policy_loss=policy_loss, value_loss=value_loss, hybrid_entropy=hybrid_entropy)


def ppo_minibatch(learner, minibatch, full_batch, config):
    """Adam proposal gated by joint KL on the entire frozen rollout."""
    (loss, metrics), grads = jax.value_and_grad(ppo_loss, has_aux=True)(learner.params, minibatch, config)
    changes, opt_state = g.optimizer(config).update(grads, learner.opt_state, learner.params)
    params = optax.apply_updates(learner.params, changes)
    mean, log_std, logits, value = actor_critic(params, full_batch.base.obs, config.actor_mean_bound)
    kl = jp.mean(kl_divergence(full_batch.base.mean, full_batch.base.log_std, full_batch.logits,
                              mean, log_std, logits))
    norm = optax.global_norm(grads)
    finite = jp.isfinite(loss) & jp.isfinite(norm) & jp.isfinite(kl)
    for leaf in jax.tree.leaves((grads, params, opt_state, mean, log_std, logits, value)):
        finite &= jp.all(jp.isfinite(leaf))
    accepted = finite & (kl <= config.max_kl) & (kl >= -1e-5)
    params, opt_state = jax.lax.cond(accepted, lambda: (params, opt_state),
                                    lambda: (learner.params, learner.opt_state))
    learner = learner._replace(params=params, opt_state=opt_state, step=learner.step + 1,
        accepted=learner.accepted + accepted.astype(jp.int32),
        rejected=learner.rejected + (~accepted).astype(jp.int32))
    return learner, metrics | dict(loss=loss, accepted=accepted, proposal_finite=finite,
                                  proposal_kl=kl, gradient_norm=norm)


def training_kernels(env, horizon, config):
    _check_config(config)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Require positive rollout horizon")
    return (jax.jit(lambda state, learner: collect_rollout(env, state, learner, horizon, config)),
            jax.jit(lambda policy, mini, full: ppo_minibatch(policy, mini, full, config)))
