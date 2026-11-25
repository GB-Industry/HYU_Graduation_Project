"""Training-only reverse starts from live hand-transfer states of one GPU owner.

These are continuation starts, not fresh full-task episodes: source separation,
motor/controller history, elapsed physical clocks and remaining horizon carry
over. No task or landing window has started. Only the learner's new transitions
receive credit. No action targets or display traces are ingested or emitted.
"""
import math

import jax
import jax.numpy as jp
import numpy as np

from .contact_task import OPERATIONS

DISTANCE_BANDS_M = (.012, .030, .080)  # disjoint, nearest first
MAX_WORLDS = 4
MAX_OWNER_STEPS = 1000
STATE_SCOPE = "training_only_preacquisition_continuation"

# MJX Data integration inputs, including warm start. Derived kinematics and
# shared Warp contact/constraint pools never enter the snapshot tree.
INTEGRATION_FIELDS = ("time", "qpos", "qvel", "act", "history", "qacc_warmstart", "plugin_state",
                      "ctrl", "qfrc_applied", "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat", "userdata")


def _inputs(data):
    return {name: getattr(data, name) for name in INTEGRATION_FIELDS}


def _select_lanes(mask, original, replacement):
    return jax.tree.map(lambda a, b: jp.where(mask.reshape((mask.shape[0],) + (1,) * (a.ndim - 1)), b, a),
                        original, replacement)


def _selected(x, moving):
    return x[jp.arange(moving.shape[0]), jp.clip(moving, 0, 3)]


def _committed(owner, state):
    m = state.metrics
    # assigned remembers a previously attached target even if an equality was
    # broken between two observations. Do not recycle post-acquisition states.
    return (jp.any(state.data.eq_active & (owner.eq_hands[None, :] == state.moving[:, None]), axis=1)
            & m["source_separated"]) | (m["landing_samples"] > 0) | m["target_acquired"] | (
                _selected(state.assigned, state.moving) == _selected(state.goals, state.moving))


def _eligible(owner, s, committed):
    m = s.metrics
    same_hand = owner.eq_hands[None, :] == s.moving[:, None]
    d = m["target_distance_m"]
    remaining = (owner.horizon_ticks - s.ticks) * owner.dt
    ok = ((s.moving >= 0) & (s.moving < 2) & (s.ticks > 0) & s.admitted & ~s.done & ~s.success
          & (s.failure == 0) & ~s.operational_abort & ~committed
          & m["source_separated"] & _selected(s.separated, s.moving)
          & m["applied_support_valid"] & m["endpoint_support_valid"]
          & ~jp.any(s.data.eq_active & same_hand, axis=1) & ~_selected(m["active_contacts"], s.moving)
          & (m["task_ticks"] == 0) & (m["landing_samples"] == 0) & ~m["task_qualified"]
          & (remaining >= jp.maximum(.75, owner.task_data["stable_windows"] + .25))
          & (d >= 0.) & jp.isfinite(d) & jp.all(jp.isfinite(s.obs), axis=-1))
    return ok, d


class ResetBank:
    """Same-process/same-owner bank, one snapshot per band and original lane."""

    def __init__(self, owner, snapshots, available):
        self._owner = owner
        self._snapshots = snapshots
        self.available = available

    def restore(self, owner, fresh, mask, *, stage=0, probability=1.):
        """Mix into a regular training reset; return state and accepted lane mask.

        Only the selected band is sampled; missing or rejected lanes stay cold.
        Build one complete forward batch, not a union of historical Warp pools.
        """
        if owner is not self._owner or not owner.train_only:
            raise ValueError("Curriculum snapshots belong to the exact training owner that generated them")
        if type(stage) is not int or not 0 <= stage < len(DISTANCE_BANDS_M):
            raise ValueError("Invalid curriculum stage")
        if not math.isfinite(probability) or not 0. <= probability <= 1.:
            raise ValueError("Invalid curriculum probability")
        draws = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 27)))(fresh.key)
        use = mask & self.available[stage] & (draws < probability)

        def reconstruct(_):
            cold = fresh._replace(data=_inputs(fresh.data))
            mixed = _select_lanes(use, cold, self._snapshots[stage])
            integration = mixed.data
            endpoint = owner.forward(owner._blank_data.replace(**integration))
            measurement = owner.measure(endpoint, mixed.assigned, mixed.goals, mixed.moving)
            support = owner._support_parts(measurement, mixed.source, mixed.stamina, owner._gap(endpoint, mixed.source))
            required = owner.task_data["required_mask"]
            observed = owner._observe(mixed._replace(data=endpoint.replace(**integration)), endpoint, measurement)
            accept = (use & owner._sample_valid(measurement) & jp.all(support | ~required, axis=1)
                      & ~_selected(observed.metrics["active_contacts"], observed.moving)
                      & jp.all(jp.isfinite(observed.obs), axis=-1))
            m = dict(observed.metrics, episode_return=jp.zeros_like(fresh.reward),
                     terminal_failure_counts=fresh.metrics["terminal_failure_counts"])
            if "raw_episode_return" in m:
                m["raw_episode_return"] = jp.zeros_like(fresh.reward)
            observed = observed._replace(key=fresh.key, episode=fresh.episode, metrics=m,
                                         reward=jp.zeros_like(fresh.reward), elapsed=jp.zeros_like(fresh.elapsed))
            # The owner selector preserves unselected worlds. Its shared pool
            # remains scratch; the next owner interval always forwards before reading it.
            return owner._select(accept, fresh, observed), accept

        return jax.lax.cond(jp.any(use), reconstruct, lambda _: (fresh, use), None)

    def initial(self, owner, *, stage=0, probability=1.):
        """Explicit opt-in; never use this entry point for full-task holdout."""
        if owner is not self._owner:
            raise ValueError("Wrong curriculum owner")
        state = owner.reset()
        return self.restore(owner, state, jp.ones(owner.nworld, bool), stage=stage, probability=probability)[0]

    def reset_done(self, owner, state, *, stage=0, probability=1.):
        if owner is not self._owner:
            raise ValueError("Wrong curriculum owner")
        mask = state.done & ~state.operational_abort
        return self.restore(owner, owner.reset_done(state), mask, stage=stage, probability=probability)[0]


def collect_positive(owner, initial, positive, *, max_steps=MAX_OWNER_STEPS, policy_period=10, stopping=None):
    """Run the closed-loop positive on this owner; retain nearest eligible states.

    Caller supplies the owner's positive feedback function, not a trace or any
    stored actions. A positive reaching near-target need not complete the task;
    the separate terminal-success evidence is reported, never inferred from a seed.
    """
    if (not owner.train_only or owner.split not in ("all", "train")
            or owner.bank["layout"]["partition"] != "train" or owner.action_size != 10
            or not 1 <= owner.nworld <= MAX_WORLDS):
        raise ValueError("Need a bounded, ten-channel training owner on training geometry")
    if (type(max_steps) is not int or not 1 <= max_steps <= MAX_OWNER_STEPS
            or type(policy_period) is not int or not 1 <= policy_period <= 10):
        raise ValueError("Local state collection exceeds its owner-step or cadence cap")
    source = np.asarray(initial.start_index)
    if (source.shape != (owner.nworld,) or np.any((source < 0) | (source >= len(owner.starts)))
            or np.any(np.asarray(initial.ticks) != 0) or np.any(np.asarray(initial.done))
            or any(owner.starts[i]["split"] != "train" or not owner.prep_valid[i] for i in source)
            or not np.all(np.asarray(owner.task_data["operation_codes"]) == OPERATIONS.index("transfer"))
            or not np.all(np.isin(np.asarray(owner.task_data["moving_codes"]), (0, 1)))):
        raise ValueError("Need fresh, prepared hand-transfer starts from the training split")

    @jax.jit
    def capture(s, banks, best, committed):
        committed = committed | _committed(owner, s)
        eligible, d = _eligible(owner, s, committed)
        live = s._replace(data=_inputs(s.data))
        better = tuple(eligible & (d <= hi) & (d > lo) & (d < dist)
                       for lo, hi, dist in zip((-1., *DISTANCE_BANDS_M), DISTANCE_BANDS_M, best))
        banks = tuple(_select_lanes(choice, old, live) for choice, old in zip(better, banks))
        return banks, tuple(jp.where(choice, d, old) for choice, old in zip(better, best)), committed

    @jax.jit
    def advance(s, action):
        return owner.step(s, action[:, :owner.action_size])

    positive = jax.jit(positive)
    blank = initial._replace(data=_inputs(initial.data))
    snapshots = (blank,) * len(DISTANCE_BANDS_M)
    best = (jp.full(owner.nworld, jp.inf),) * len(DISTANCE_BANDS_M)
    committed = jp.zeros(owner.nworld, bool)
    state, steps = initial, 0
    while steps < max_steps and not bool(jp.all(state.done)):
        if stopping is not None and stopping():
            break
        if steps % policy_period == 0:
            held = positive(state)
        state = advance(state, held)
        if bool(jp.any(state.operational_abort)):
            raise RuntimeError("GPU pool overflow during positive collection; discard the bank")
        snapshots, best, committed = capture(state, snapshots, best, committed)
        steps += 1

    available = tuple(jp.isfinite(d) for d in best)
    positive_success = np.asarray(state.success, bool)
    report = dict(scope=STATE_SCOPE, teacher_action_labels=0, full_holdout_qualified=False,
        source_start_ids=[owner.starts[i]["id"] for i in source], owner_steps=steps,
        native_intervals=int(np.asarray(state.ticks).sum()), positive_task_success=positive_success.tolist(),
        positive_complete=bool(np.all(np.asarray(state.done))),
        positive_failure=np.asarray(state.failure).tolist(), bands_upper_m=list(DISTANCE_BANDS_M),
        candidate_distances_m=[[float(x) if np.isfinite(x) else None for x in np.asarray(d)] for d in best],
        candidate_ticks=[[int(t) if ok else None for t, ok in zip(np.asarray(s.ticks), np.asarray(valid))]
                         for s, valid in zip(snapshots, available)])
    return ResetBank(owner, snapshots, available), report
