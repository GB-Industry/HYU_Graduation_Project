"""Four-contact C support tasks. Partial unload never authorizes release."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import jax
import jax.numpy as jp
import numpy as np

from .c_goal_env import CGoalEnv, GoalEpisode, GRIP, LOAD, PELVIS, RATE, ROTATION, WAYPOINT, _blend, _row_solve
from .c_goal_tasks import LAYOUTS, PROFILES, SPLITS
from .gpu_env import motor_reference
from .gpu_fast_rollout import _mask_integration_fields
from .gpu_support import point_jacobians
from .support import MIN_FOOT_LOAD
from .unified_gpu import Step
from .unified_learning_env import _lanes


FAMILIES = ("support_shift", "unload")
RAMP_S = 2.6
PELVIS_SPAN = (.065, .035, .060)
ROTATION_SPAN = (.22, .18, .22)
DONOR_TRIM_SPAN = (.012, .012, .008)
LOAD_TRIM_BW = .055


@dataclass(frozen=True)
class SupportCase:
    case_id: int
    split: str
    layout: str
    profile: str
    family: str
    level: str
    donor: str
    receiver: str
    load_fraction: float
    com_goal_m: float


def support_cases(layout, profile, family, bank):
    """Fixture-local cases, with globally unique IDs and held-out thresholds."""
    split, layout_id, profile_id, family_id = (SPLITS.index(bank), LAYOUTS.index(layout),
                                               PROFILES.index(profile), FAMILIES.index(family))
    # Shift: simultaneous donor loss and receiver gain, in bodyweights.
    # Unload: donor loss as a fraction of its own measured entry normal force.
    targets = (((.038, .018), (.050, .025)), ((.043, .021), (.055, .028)), ((.047, .024), (.060, .032)))
    unloads = (((.18, .010), (.26, .015)), ((.20, .012), (.28, .017)), ((.22, .014), (.30, .019)))
    base = 1000 + 2 * (((split * len(LAYOUTS) + layout_id) * len(PROFILES) + profile_id) * len(FAMILIES) + family_id)
    return tuple(SupportCase(base+i, bank, layout, profile, family, ("near", "far")[i],
                             "RIGHT_FOOT" if not i or family_id else "LEFT_FOOT",
                             "LEFT_FOOT" if not i or family_id else "RIGHT_FOOT", force, com)
                 for i, (force, com) in enumerate((unloads if family_id else targets)[split]))


def _force_changes(entry, current, donor):
    delta = current - entry
    return -(delta * donor).sum(-1), (delta * (1. - donor)).sum(-1)


def _force_request(entry, donor, progress, goal_n, current, action_bias, bw, gain):
    # Both open-loop and measured-error terms are bounded. Do not chase an
    # unload so far that the command itself requests loss of source support.
    amount = jp.clip(gain * progress * goal_n + LOAD_TRIM_BW * bw * action_bias,
                     -.14 * bw, jp.maximum((entry * donor).sum(-1) - 25., 0.) * .78)
    drop, gain = _force_changes(entry, current, donor)
    return (1. - 2. * donor) * jp.clip(jp.stack((amount, amount), -1) +
        .65 * (amount[:, None] - jp.where(donor > 0., drop[:, None], gain[:, None])), -.18 * bw, .20 * bw)


def _balanced_motor_delta(jac, normals, normal_delta):
    """Root-null reaction increment -> opposing hinge torques, not a wrench input."""
    n = jac.shape[0]
    wrench = jac.reshape(n, 12, -1).transpose(0, 2, 1)
    root = wrench[:, :6]
    # For the four non-collinear fixture contacts the six root rows are full
    # rank. Regularization controls numerical error; reject an unbalanced mode.
    rt = root.transpose(0, 2, 1)
    normal = jp.zeros((2, 4, 3), jac.dtype).at[jp.arange(2), jp.arange(2, 4)].set(normals).reshape(2, 12)
    mode = normal.T - rt @ jp.linalg.solve(root @ rt + 1e-6 * jp.eye(6), root @ normal.T)
    force = (mode @ jp.linalg.solve(normal @ mode + .035 * jp.eye(2), normal_delta[..., None]))[..., 0]
    residual = jp.abs((root @ force[..., None])[..., 0]).max(1)
    return jp.where((residual < .01)[:, None], -(wrench[:, 6:] @ force[..., None])[..., 0], 0.)


class CSupportEnv(CGoalEnv):
    """Four measured sources throughout; no target or clock can change that set."""

    metric_names = (*CGoalEnv.metric_names, "donor_drop_n", "receiver_gain_n", "directed_com_m",
                    "donor_goal_n", "receiver_goal_n", "com_goal_m", "peak_retained_leg_rad", "peak_motor_utilization")

    def __init__(self, cm, nworld, *, fixture, family="support_shift", eval_bank="train", seed=0):
        if (family not in FAMILIES or eval_bank not in SPLITS or fixture["layout"] not in LAYOUTS
                or type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("Invalid C support family, fixture, bank or seed")
        super().__init__(cm, nworld, fixture=fixture, seed=seed, family="shift" if family == "support_shift" else "unload",
                         eval_bank=eval_bank)
        if not np.array_equal(np.sort(self.vadr), np.arange(6, cm.native.nv)):
            raise ValueError("C support requires only independent hinge motors and an unactuated free root")
        self.family, self.eval_bank = family, eval_bank
        self.force_gain = 1.35 if fixture["layout"] == "compact_anchor" else 1.18
        self.cases = cases = support_cases(fixture["layout"], fixture["profile"], family, eval_bank)
        axis = np.array([(-1., 0., 0.) if c.donor == "RIGHT_FOOT" else (1., 0., 0.) for c in cases])
        self.donor_table = jp.asarray([[0., 1.] if c.donor == "RIGHT_FOOT" else [1., 0.] for c in cases])
        fid = 0 if family == "support_shift" else 3
        self.table = tuple(jp.asarray(x) for x in ([c.case_id for c in cases], [fid]*len(cases), np.arange(len(cases)),
            [c.load_fraction for c in cases], axis, axis * np.array([c.com_goal_m for c in cases])[:, None],
            np.tile(np.eye(3), (len(cases), 1, 1))))
        self.initial_case_indices = (jp.arange(self.n, dtype=jp.int32) + seed % len(cases)) % len(cases)
        self.normals = jp.asarray(cm.foot_normals[cm.source[2:]])
        self.leg = jp.asarray([[name.startswith(side+"_") and any(x in name for x in ("hip", "knee", "ankle"))
                                for name in self.names] for side in ("left", "right")])
        self.positive_action = jp.zeros(40).at[RATE].set(1.)
        self.observation_size += 8
        self.curriculum_report.update(cases=[dict(asdict(c), probability=1./len(cases)) for c in cases],
                                      scope="four retained source contacts; no release or transfer",
                                      lane_assignment="seeded_cyclic", initial_lane_cases=[cases[int(i)].case_id
                                      for i in np.asarray(self.initial_case_indices)])
        self.contracts["observation"].update(id="c_support_obs_v1", size=self.observation_size)
        action = self.contracts["action"]
        action["coordinates"][RATE] = "task_ramp_rate"
        action["coordinates"][WAYPOINT] = [f"donor_contact_trim_{a}" for a in "xyz"]
        action["coordinates"][LOAD] = "donor_to_receiver_load_trim"
        action.pop("waypoint_span_m")
        action.update(id="c_support_action_v1", pelvis_span_m=PELVIS_SPAN, pelvis_rotation_span_rad=ROTATION_SPAN,
                      donor_trim_span_m=DONOR_TRIM_SPAN, load_trim_bw=LOAD_TRIM_BW)
        env = self.contracts["environment"]
        env.update(goal="support", reward="c_support_measured_balance_v1", controller="retained_ik_balanced_hinge_load_v1",
                   ramp_s=RAMP_S, force_request_gain=self.force_gain, contact_policy="four_source_contacts_all_epochs")
        # Hash the complete case recipe, not the runtime seed or chosen bank.
        recipe = [asdict(c) for b in SPLITS for f in FAMILIES for c in support_cases(fixture["layout"], fixture["profile"], f, b)]
        env["curriculum"].update(recipe_sha256=hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
                                 family=family, stage=fid)

    def _points(self, d):
        return d.site_xpos[:, self.cm.limb_sites]

    def _start(self, s, epoch, keys, sample=None, ref=None, rate=None, weights=None):
        if sample is None:
            sample = self.initial_case_indices
        out = super()._start(s, epoch, keys, sample, ref, rate)
        goal_n, receiver_n, com_m = self._goal_thresholds(out.goal)
        metrics = out.episode_metrics.at[:, 31:34].set(jp.column_stack((goal_n, receiver_n, com_m)))
        return out._replace(joints_at_reset=s.data.qpos[:, self.qadr], episode_metrics=metrics)

    def _goal_thresholds(self, g):
        donor = self.donor_table[g.level]
        donor_n = g.value * (self.bw if self.family == "support_shift" else (g.load * donor).sum(1))
        receiver_n = donor_n if self.family == "support_shift" else jp.zeros_like(donor_n)
        return donor_n, receiver_n, jp.sum(g.target * g.axis, 1)

    def _observe(self, s, ref, rate, e, ticks, stable, g, sample):
        obs = super()._observe(s, ref, rate, e, ticks, stable, g, sample)
        goal_n, receiver_n, com_m = self._goal_thresholds(g)
        donor = self.donor_table[g.level]
        drop, gain = _force_changes(g.load, sample[5], donor)
        com = jp.sum(sample[1] * g.axis, 1)
        return jp.concatenate((obs, donor, jp.column_stack((goal_n/self.bw, receiver_n/self.bw, 20.*com_m,
                              drop/self.bw, gain/self.bw, 20.*com))), 1)

    def _guard(self, s, r, transition, phase):
        reason, slip, rf, _, _ = super()._guard(s, r, transition, phase)
        d = s.data
        forced = (d.qfrc_applied != 0.).any(1) | (d.xfrc_applied != 0.).any((1, 2)) | (d.qfrc_actuator[:, :6] != 0.).any(1)
        # Both source feet must be loaded on admissible, non-slipping treads.
        # Guard each original solve: a later endpoint cannot hide a violation.
        for e in (r.applied, r.endpoint, r.current):
            loads, _ = self._loads(e)
            reason = jp.where((reason == 0) & ((loads <= MIN_FOOT_LOAD).any(1) | e.bad), 1, reason)
        return jp.where(forced, 5, reason), slip, rf, None, None

    def _command(self, d, g, joint_at_reset, action, loads, force_points, entry_bias):
        donor = self.donor_table[g.level]
        progress = _blend(g.progress)
        pos = self._points(d)
        com = d.subtree_com[:, self.root_body]
        root = d.xpos[:, self.root_body]
        donor_trim = action[:, WAYPOINT] * jp.asarray(DONOR_TRIM_SPAN)
        tgt = g.source_points.at[:, 2:].add(donor[:, :, None] * donor_trim[:, None])
        root_target = g.root + 1.9 * progress[:, None] * g.target + action[:, PELVIS] * jp.asarray(PELVIS_SPAN)
        err = jp.concatenate((tgt - pos, (root_target - root)[:, None]), 1)
        weights = jp.broadcast_to(jp.array([1.6, 1.6, 1.85, 1.85, 1.5]), (self.n, 5))
        weights = weights.at[:, 2:4].add(-.35 * donor)
        jac = point_jacobians(self.ancestors, d.cdof, jp.concatenate((pos, root[:, None]), 1), com[:, None])[..., self.cols]
        rootj = jp.broadcast_to(jp.eye(3, 33, k=3), (self.n, 3, 33))
        angle_err = .5 * jp.cross(d.xmat[:, self.root_body], g.root_frame, axis=1).sum(2)
        angle_err += action[:, ROTATION] * jp.asarray(ROTATION_SPAN)
        rows = jp.concatenate(((jac * weights[..., None, None]).reshape(self.n, 15, 33), .16 * rootj), 1)
        rhs = jp.concatenate(((jp.clip(err, -.065, .065) * weights[..., None]).reshape(self.n, 15),
                              .16 * jp.clip(angle_err, -.24, .24)), 1)
        q = d.qpos[:, self.qadr]
        prior = jp.pad(.15 * (joint_at_reset - q), ((0, 0), (6, 0)))
        dq = _row_solve(rows, rhs, prior, .003)[:, 6:]
        wanted = q + jp.clip(1.65 * dq, -.13, .13) + action[:, :27] * self.span
        f_jac = point_jacobians(self.ancestors[:4], d.cdof, force_points, com[:, None])[..., self.cols]
        goal_n, _, _ = self._goal_thresholds(g)
        f_delta = _force_request(g.load, donor, progress, goal_n, loads, action[:, LOAD], self.bw, self.force_gain)
        # Keep the calibrated cold motor prior; follow only the bounded change
        # in hinge gravity/bias and in the balanced load redistribution mode.
        dtau = _balanced_motor_delta(f_jac, self.normals, f_delta)
        ff = self.ff + jp.clip(dtau, -65., 65.) + jp.clip(d.qfrc_bias[:, self.vadr] - entry_bias, -25., 25.)
        return jp.clip(wanted, self.ranges[:, 0], self.ranges[:, 1]), ff

    def _reaction_points(self, e, d):
        foot_points = e.contacts.point_world[:, jp.arange(2, 4), self.source[2:]]
        return self._points(d).at[:, 2:].set(foot_points)

    def _step(self, state, action):
        if action.shape != (self.n, 40):
            raise ValueError("Invalid C support action shape")
        with jax.default_matmul_precision("highest"):
            valid = jp.isfinite(action).all(1) & (jp.abs(action) <= 1.).all(1)
            reject = ~valid & ~state.done
            action = jp.where(valid[:, None], action, 0.)
            state = state._replace(reward=jp.zeros(self.n), elapsed=jp.zeros(self.n), done=state.done | reject,
                                   operational_abort=state.operational_abort | reject)
            false, zero = jp.zeros(self.n, bool), jp.zeros(self.n, jp.int32)
            entry_bias = self._initial.dynamics.data.qfrc_bias[:, self.vadr]
            target = jp.broadcast_to(self.hand_targets, (self.n, 2))
            old = state.dynamics
            e = self.owner.measure(old.data, old.active_eq, old.data.qvel)

            def tick(i, carry):
                cur, wanted, ff, epoch = carry

                def live():
                    g, old, frozen = cur.goal, cur.dynamics, cur.done
                    d = old.data
                    g = g._replace(progress=jp.clip(g.progress + action[:, RATE] * self.dt / RAMP_S, 0., 1.))
                    new_wanted, new_ff = jax.lax.cond(i % 10 == 0, lambda: self._command(d, g, cur.joints_at_reset,
                        action, self._loads(epoch)[0], self._reaction_points(epoch, d), entry_bias), lambda: (wanted, ff))
                    ref, rate, invalid = motor_reference(cur.reference, cur.rate, jp.clip(8.*(new_wanted-cur.reference), -1., 1.),
                                                         self.ranges, self.dt)
                    ctrl = jp.clip((new_ff + self.kp*(ref-d.qpos[:, self.qadr])-self.kd*d.qvel[:, self.vadr])/self.gear,
                                   self.lo, self.hi)
                    new, r = self.owner._step_impl(old, ctrl, jp.where(frozen[:, None], 0., action[:, GRIP]), target, "continuous")
                    reason, slip, *_ = self._guard(new, r, false, zero)
                    reason = jp.where(invalid, 3, reason)
                    sample = self._measure(new.data, r.current, g)
                    root, com, heel, gap, _, loads, _, fore, load, rot = sample
                    donor = self.donor_table[g.level]
                    goal_n, receive_n, com_goal = self._goal_thresholds(g)
                    epoch_loads = jp.stack([self._loads(x)[0] for x in (r.applied, r.endpoint, r.current)])
                    drop, gain = _force_changes(g.load, epoch_loads, donor)
                    drop, gain = drop.min(0), gain.min(0)
                    direction = jp.minimum(jp.sum(com*g.axis, 1), jp.sum((d.subtree_com[:, self.root_body]-g.com)*g.axis, 1))
                    load_quality = drop / jp.maximum(goal_n, 1.)
                    if self.family == "support_shift":
                        load_quality = jp.minimum(load_quality, gain / jp.maximum(receive_n, 1.))
                    quality = jp.clip(jp.minimum(load_quality, direction / com_goal), 0., 1.)
                    clean = (reason == 0) & ~new.bad
                    calm = self._calm(d) & self._calm(new.data) & (new.violation_s == 0.).all(1)
                    stable = jp.where((quality >= 1.) & clean & calm, cur.stable_ticks+1, 0)
                    success = stable >= self.stable_count
                    terminal = success | (reason != 0)
                    ticks = cur.ticks + 1
                    work = jp.abs(ctrl*self.gear*d.qvel[:, self.vadr]).sum(1)*self.dt
                    dwell = jp.maximum(stable-1, 0)*self.dt
                    terms = jp.stack((.45*jp.maximum(quality-g.best, 0.), .2*jp.maximum(dwell-g.best_dwell, 0.),
                        success.astype(work.dtype), -.0007*work, -jp.full_like(work, .02*self.dt), jp.zeros_like(work)), 1)
                    terms = jp.where(clean[:, None], terms, jp.zeros_like(terms).at[:, -1].set(-.8))
                    g = g._replace(best=jp.where(clean, jp.maximum(g.best, quality), g.best), best_dwell=jp.maximum(g.best_dwell, dwell))
                    limb = jp.linalg.norm(self._points(new.data)-g.source_points, axis=2).max(1)
                    ang = jp.abs(new.data.qpos[:, self.qadr]-cur.joints_at_reset)
                    retained_leg = ((1.-donor) @ self.leg.astype(ang.dtype)) * ang
                    util = jp.abs(ctrl / jp.where(ctrl < 0., self.lo, self.hi)).max(1)
                    p = cur.episode_metrics.at[:, 1].max(dwell).at[:, 2:6].set(jp.column_stack((root[:, 0], root[:, 2], com[:, 0], com[:, 2])))
                    p = p.at[:, 6:11].max(jp.column_stack((jp.linalg.norm(root, axis=1), jp.linalg.norm(rot, axis=1),
                        ang[:, self.waist].max(1), limb, heel)))
                    p = p.at[:, 11:15].set(jp.column_stack((loads[:, ::-1], fore[:, 1, 0], fore[:, 0, 0])))
                    p = p.at[:, 15].max(load[:, 0]).at[:, 16].max(slip).at[:, 17:19].set(gap)
                    p = p.at[:, 20].add(work).at[:, 21].set((g.stamina-new.stamina).sum(1)).at[:, 22:28].add(terms)
                    p = p.at[:, 28:31].set(jp.column_stack((drop, gain, direction))).at[:, 34].max(retained_leg.max(1)).at[:, 35].max(util)
                    obs = self._observe(new, ref, rate, r.current, ticks, stable, g, sample)
                    dyn = new._replace(data=_mask_integration_fields(new.data, old.data, frozen),
                        **{k: _lanes(~frozen, getattr(new, k), getattr(old, k)) for k in new._fields[1:]})
                    nxt = GoalEpisode(dyn, ref, rate, cur.joints_at_reset, obs, ticks, stable, p, cur.reward+terms.sum(1),
                                      cur.elapsed+self.dt, terminal | new.bad | (ticks >= self.max_ticks), success, reason, new.bad, terminal, g)
                    return GoalEpisode(dyn, *jax.tree.map(lambda x, y: _lanes(~frozen, x, y), nxt[1:], cur[1:])), new_wanted, new_ff, r.current

                return jax.lax.cond(cur.done.all(), lambda: carry, live)

            return jax.lax.fori_loop(0, self.substeps, tick, (state, state.reference, jp.broadcast_to(self.ff, state.reference.shape), e))[0]

    def reset_done(self, state):
        if self._initial is None:
            raise ValueError("C support autoreset requires guarded Warp admission")
        mask = state.done & ~state.operational_abort

        def reset():
            old, start = state.dynamics, self._initial.dynamics
            fields = tuple(_lanes(mask, b, a) for a, b in zip(old[1:], start[1:], strict=True))
            d = _mask_integration_fields(old.data, start.data, mask)
            d = self.owner.forward(d.replace(eq_active=self.owner._flags(fields[1])), fields[0])
            dyn = type(old)(d, *fields)
            e = self.owner.measure(d, dyn.active_eq, d.qvel)
            false, zero = jp.zeros(self.n, bool), jp.zeros(self.n, jp.int32)
            reason, *_ = self._guard(dyn, Step(e, e, e, None, None, None, None), false, zero)
            bad = dyn.bad | e.bad | (mask & (reason != 0))
            dyn = dyn._replace(bad=bad)
            keys = state.goal.key
            if self.eval_bank == "train":
                keys, draw = jax.vmap(lambda k: jax.random.split(k), out_axes=1)(keys)
                sample = jax.vmap(lambda k: jax.random.randint(k, (), 0, len(self.cases)))(draw)
            else:
                sample = (state.goal.level + 1) % len(self.cases)
            fresh = self._start(dyn, e, keys, sample, self._initial.reference, self._initial.rate)
            result = GoalEpisode(dyn, *jax.tree.map(lambda a, b: _lanes(mask, a, b), fresh[1:], state[1:]))
            return result._replace(done=result.done | bad, operational_abort=result.operational_abort | bad)

        with jax.default_matmul_precision("highest"):
            return jax.lax.cond(mask.any(), reset, lambda: state)

    def continue_episode(self, episode, case_ids):
        raise ValueError("C support cases require a cold-admitted baseline, not a live handoff")

    def trace_fields(self, state):
        fields = super().trace_fields(state)
        g, p = state.goal, state.episode_metrics
        d = state.dynamics.data
        fields.update(case=g.case, entry_foot_normal_N=g.load, foot_normal_N=p[:, 11:13][:, ::-1], donor_foot_mask=self.donor_table[g.level],
                      donor_drop_N=p[:, 28], receiver_gain_N=p[:, 29], directed_com_m=p[:, 30],
                      donor_goal_N=p[:, 31], receiver_goal_N=p[:, 32], com_goal_m=p[:, 33],
                      stable_s=p[:, 1], retained_leg_peak_rad=p[:, 34], root_actuator_max_abs=jp.abs(d.qfrc_actuator[:, :6]).max(1),
                      external_applied_max_abs=jp.maximum(jp.abs(d.qfrc_applied).max(1), jp.abs(d.xfrc_applied).max((1, 2))))
        return fields
