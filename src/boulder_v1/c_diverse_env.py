"""Motor-admitted C Toe-v1 starts and guarded detached-foot goals on one topology."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np

from .c_foot_motion_env import CFootMotionEnv
from .c_landing_env import GUARD_SPEED
from .c_landing_seed import HOVER_M
from .contact_curriculum import INTEGRATION_FIELDS
from .gpu_fast_rollout import _mask_integration_fields
from .unified_gpu import Step
from .unified_learning_env import Episode, _lanes


_AXIS = np.array([-.113, -.055, .065])
_AXIS /= np.linalg.norm(_AXIS)
_SIDE = np.cross(_AXIS, [0., 0., 1.])
_SIDE /= np.linalg.norm(_SIDE)
_LIFT = np.cross(_SIDE, _AXIS)
_PREP_S, _DELAY_S, _RAMP_S, _DWELL_S = 1.8, .4, .6, .2
_CLEAR_M = .0002
_REASONS = {1: "retained_support_or_slip", 2: "other_loaded_contact", 3: "joint_or_motor_reference",
            4: "operational_abort", 5: "source_clearance", 6: "destination_or_free_leg_contact",
            10: "start_not_settled", 11: "goal_timeout"}
_REWARD = dict(progress=.4, dwell_per_s=.2, completion=1., work_per_j=-.0007, time_per_s=-.015, guard=-.75)


@dataclass(frozen=True)
class Case:
    id: int
    bank: str
    level: int
    start_tread_m: tuple[float, float, float]
    chord_tread_m: tuple[float, float, float]
    duration_s: float


def cases():
    """Finite, globally numbered tuples; held-out banks have unseen start commands and goals."""
    rows = [Case(0, "nominal", 4, (0., 0., 0.), tuple(.14 * _AXIS), 1.8)]
    for bank, variants in (
        ("train", ((0., 0., 0., 0., 0.), (3., -.6, 1., -2., 1.5), (6., .8, -1., 2., -1.5))),
        ("development", ((2., .6, -2., -3., -.5), (8., -.8, .5, 3., 2.))),
        ("final", ((4., .9, -3., 1., 2.5), (10., -.5, -1.5, -1., -2.5))),
    ):
        for level, (distance, duration) in enumerate(zip((62., 78., 95., 111., 127.), (2.6, 2.4, 2.2, 2., 1.8))):
            for i, (start, start_side, delta, side, lift) in enumerate(variants):
                start_v = (start * _AXIS + start_side * _SIDE) * .001
                chord = ((distance + delta) * _AXIS + (1. + .3 * level) * (side * _SIDE + lift * _LIFT)) * .001
                rows.append(Case(len(rows), bank, level, tuple(start_v), tuple(chord), duration + (.08 * i)))
    return tuple(rows)


class TaskState(NamedTuple):
    key: object
    case: object
    sole: object
    root: object
    com: object
    stamina: object
    chord: object
    distance: object
    duration: object
    best_error: object
    best_dwell: object


class DiverseEpisode(NamedTuple):
    # Expose the common Episode fields directly to the rollout and BC owners.
    dynamics: object
    reference: object
    rate: object
    joints_at_reset: object
    obs: object
    ticks: object
    stable_ticks: object
    episode_metrics: object
    reward: object
    elapsed: object
    done: object
    success: object
    failure: object
    operational_abort: object
    terminated: object
    task: TaskState


assert DiverseEpisode._fields == (*Episode._fields, "task")


def _draw_cases(key, mask, table, count):
    next_key, draw = jax.vmap(lambda k: jax.random.split(k, 2), out_axes=1)(key)
    index = jax.vmap(lambda k: jax.random.randint(k, (), 0, count))(draw)
    return _lanes(mask, next_key, key), table[index]


def _reward_terms(error, best, distance, dwell, best_dwell, success, work, reason, dt):
    clean = reason == 0
    z = jp.zeros_like(error)
    return jp.stack((jp.where(clean, _REWARD["progress"] * jp.maximum(best-error, 0.) / distance, z),
        jp.where(clean, _REWARD["dwell_per_s"] * jp.maximum(dwell-best_dwell, 0.), z),
        _REWARD["completion"] * (success & clean), jp.where(clean, _REWARD["work_per_j"] * work, z),
        jp.where(clean, _REWARD["time_per_s"] * dt, z), jp.where(clean, z, _REWARD["guard"])), axis=1)


class CDiverseFootEnv(CFootMotionEnv):
    """Per-episode starts and goal chords; not mixed geometry or a landing task."""

    metric_names = (*CFootMotionEnv.metric_names, "case", "reward_progress", "reward_dwell", "reward_completion",
                    "reward_work", "reward_time", "reward_guard")

    def __init__(self, cm, nworld, *, task="diverse_foot", distribution="fixed", eval_bank="train", difficulty=4,
                 seed=0, side="right", controller="residual", schedule="standard", exploration="independent",
                 reset_bank="nominal"):
        if (task != "diverse_foot" or cm.shoe != "toe-v1" or distribution not in ("nominal", "fixed", "progressive")
                or eval_bank not in ("train", "development", "final") or type(difficulty) is not int
                or not 0 <= difficulty <= 4 or type(seed) is not int or not 0 <= seed < 2**32
                or (distribution == "nominal" and eval_bank != "train")):
            raise ValueError("Invalid C Toe-v1 diverse-foot condition")
        super().__init__(cm, nworld, side=side, controller=controller, schedule=schedule,
                         exploration=exploration, reset_bank=reset_bank)
        self.distribution, self.eval_bank, self.difficulty = distribution, eval_bank, difficulty
        self.keys = jax.vmap(lambda lane: jax.random.fold_in(jax.random.PRNGKey(seed), lane))(jp.arange(nworld))
        self.observation_size += 1
        self.contracts["observation"].update(id="c_diverse_foot_obs_v1", size=self.observation_size,
            conditioning=["goal_error_tread_m_x10", "goal_chord_tread_m_x10", "motion_duration_s_div3"])
        self.contracts["action"]["id"] = "c_diverse_foot_rate_residual_v1"
        env = self.contracts["environment"]
        for key in ("motion_distance_m", "motion_duration_s"):
            env.pop(key)
        # Pool sizes/batch shape are runtime capacity, not frozen policy semantics.
        physics = {k: v for k, v in self.owner.contract.items() if k not in ("worlds", "pools", "contract_sha256")}
        env.update(goal="diverse_foot", contact=hashlib.sha256(json.dumps(physics, sort_keys=True).encode()).hexdigest(),
                   support_slip_limit_mps=GUARD_SPEED, reward=_REWARD.copy(), topology="single_calibrated_high_step",
                   case_recipe_sha256=hashlib.sha256(json.dumps(dict(
                       cases=[asdict(c) for c in cases()], motor_preparation_s=[_PREP_S, _DELAY_S, _RAMP_S, _DWELL_S])).encode()).hexdigest(),
                   curriculum=dict(distribution=distribution, bank=eval_bank, difficulty=difficulty))
        self._bank = None
        self._reset_jit = jax.jit(self._reset_selected)

    def _observe_goal(self, s, epoch, ref, rate, ticks, stable, progress, task):
        error = task.sole + task.chord - self._sole(s.data)[0]
        obs = self._observe(s, epoch, ref, rate, ticks, stable, progress / 100., jp.zeros(self.n))
        return jp.concatenate((obs, error @ self.rot * 10., task.chord @ self.rot * 10., task.duration[:, None] / 3.), 1)

    def _new_episode(self, s, epoch, ref, rate, key, case, chord, duration):
        i, b, z = jp.zeros(self.n, jp.int32), jp.zeros(self.n, bool), jp.zeros(self.n)
        distance = jp.linalg.norm(chord, axis=1)
        task = TaskState(key, case, self._sole(s.data)[0], s.data.qpos[:, :3], s.data.subtree_com[:, self.root_body],
                         s.stamina, chord, distance, duration, distance, z)
        obs = self._observe_goal(s, epoch, ref, rate, i, i, z, task)
        metrics = jp.zeros((self.n, len(self.metric_names))).at[:, 2].set(distance).at[:, 12].set(case)
        return DiverseEpisode(s, ref, rate, ref, obs, i, i, metrics, z, z, b, b, i, s.bad, b, task)

    def _clear_reason(self, s, r, invalid):
        reason, _, _, _, _, _, slip = self._guard(s, r, hover=True)
        forbidden = self._gap(s.data, self.target_id) <= _CLEAR_M
        speed = angle = jp.zeros(self.n)
        for epoch in (r.applied, r.endpoint, r.current):
            forbidden |= epoch.landing[:, 7] > 0.
            speed = jp.maximum(speed, epoch.landing[:, 6])
            angle = jp.maximum(angle, epoch.landing[:, 4])
        reason = jp.where(invalid, 3, jp.where((reason == 0) & forbidden, 6, reason))
        return reason, speed, angle, slip

    def _advance_progress(self, progress, action, duration):
        return jp.clip(progress + action[:, self.drive]*self.dt/(.8*duration), 0., 1.)

    def _step(self, e, action):
        with jax.default_matmul_precision("highest"):
            valid = jp.isfinite(action).all(1) & (jp.abs(action) <= 1.).all(1)
            reject = ~valid & ~e.done
            action = jp.where(valid[:, None], action, 0.)
            trim = action[:, :27] * self.span
            bias = action[:, 29]
            enabled = (jp.abs(bias) > .25) & ~e.done
            d = e.dynamics.data
            correction, used = jax.lax.cond(enabled.any(), lambda: self._allocate(e.dynamics,
                self.owner.measure(d, e.dynamics.active_eq, d.qvel), jp.zeros((self.n, 10)).at[:, 7].set(bias), enabled),
                lambda: (jp.zeros_like(trim), jp.zeros(self.n, bool)))
            targets = jp.broadcast_to(jp.asarray(self.targets[:2]), (self.n, 2))
            e = e._replace(reward=jp.zeros(self.n), elapsed=jp.zeros(self.n), done=e.done | reject,
                           operational_abort=e.operational_abort | reject)

            def tick(_, cur):
                def live():
                    freeze, old, task = cur.done, cur.dynamics, cur.task
                    progress = self._advance_progress(cur.obs[:, self.goal_start], action, task.duration)
                    blend = progress**2 * (3.-2.*progress)
                    pos = task.sole + blend[:, None] * task.chord
                    ref, rate, invalid, ctrl = self._pose_controller(old.data, cur.reference, cur.rate, pos, jp.zeros(self.n),
                                                                     trim, self.ff + .025*correction)
                    new, r = self.owner._step_impl(old, ctrl, jp.where(freeze[:, None], 0., action[:, 27:29]), targets, "continuous")
                    reason, speed, angle, slip = self._clear_reason(new, r, invalid)
                    displacement = self._sole(new.data)[0] - task.sole
                    projection = (displacement * task.chord).sum(1) / task.distance
                    error = jp.linalg.norm(displacement - task.chord, axis=1)
                    at_goal = (progress >= 1.) & (error <= .01) & (projection >= task.distance-.01) & (angle <= np.deg2rad(3.))
                    stable = jp.where(at_goal & (reason == 0) & ~new.bad & (speed <= .005)
                                      & self._calm(old.data) & self._calm(new.data), cur.stable_ticks+1, 0)
                    success = stable >= self.stable_count
                    terminal = success | (reason != 0)
                    ticks = cur.ticks + 1
                    done = terminal | new.bad | (ticks >= self.max_ticks)
                    work = jp.abs(ctrl*self.gear*old.data.qvel[:, self.vadr]).sum(1)*self.dt
                    dwell = jp.maximum(stable-1, 0)*self.dt
                    terms = _reward_terms(error, task.best_error, task.distance, dwell, task.best_dwell,
                                          success, work, reason, self.dt)
                    task = task._replace(best_error=jp.minimum(task.best_error, error), best_dwell=jp.maximum(task.best_dwell, dwell))
                    p = cur.episode_metrics.at[:, 0].max(dwell)
                    p = p.at[:, 1].max(jp.linalg.norm(displacement, axis=1)).at[:, 2].set(error).at[:, 3].max(speed)
                    p = p.at[:, 4].max(jp.linalg.norm(new.data.qpos[:, :3]-task.root, axis=1))
                    p = p.at[:, 5].max(jp.linalg.norm(new.data.subtree_com[:, self.root_body]-task.com, axis=1))
                    p = p.at[:, 6].max(slip).at[:, 7].add(work).at[:, 8].set(projection).at[:, 9].max(angle)
                    p = p.at[:, 10].set((task.stamina-new.stamina).sum(1)).at[:, 11].max(used).at[:, 13:].add(terms)
                    obs = self._observe_goal(new, r.current, ref, rate, ticks, stable, progress, task)
                    dyn = new._replace(data=_mask_integration_fields(new.data, old.data, freeze),
                        **{k: _lanes(~freeze, getattr(new, k), getattr(old, k)) for k in new._fields[1:]})
                    nxt = DiverseEpisode(dyn, ref, rate, cur.joints_at_reset, obs, ticks, stable, p,
                                         cur.reward+terms.sum(1), cur.elapsed+self.dt, done, success, reason, new.bad, terminal, task)
                    return DiverseEpisode(dyn, *jax.tree.map(lambda a, b: _lanes(~freeze, a, b), nxt[1:], cur[1:]))
                return jax.lax.cond(cur.done.all(), lambda: cur, live)
            return jax.lax.fori_loop(0, self.substeps, tick, e)

    def _prepare_starts(self, s, offsets):
        """Retarget during the calibrated hover acquisition, not after a long extra dwell."""
        center = self.origin + (self.tread_offset + jp.array([0., 0., HOVER_M])) @ self.rot.T
        target = center + offsets
        zero = jp.zeros(self.n)
        targets = jp.broadcast_to(jp.asarray(self.targets[:2]), (self.n, 2))
        ref = jp.broadcast_to(self.base, (self.n, 27))

        def advance(i, carry):
            old, ref, rate, _, failed, calm = carry
            u = jp.clip((i*self.dt-_DELAY_S)/_RAMP_S, 0., 1.)
            blend = jp.minimum(i*self.dt/.5, 1.)
            ff = self.prior + blend*blend*(3.-2.*blend)*(self.ff-self.prior)
            pos = center + (u*u*(3.-2.*u))*offsets
            ref, rate, invalid, ctrl = self._pose_controller(old.data, ref, rate, jp.broadcast_to(pos, (self.n, 3)),
                                                             zero, jp.zeros_like(ref), ff)
            ctrl = jp.where(i == 0, jp.clip(self.prior/self.gear, self.lo, self.hi), ctrl)
            new, r = self.owner._step_impl(old, ctrl, jp.full((self.n, 2), i == 0, jp.int32), targets, "hybrid")
            reason, speed, angle, _ = self._clear_reason(new, r, invalid)
            reason = jp.where(new.bad, 4, reason)
            failed = jp.where((failed == 0) & (reason != 0), (i+1)*16+reason, failed)
            qualified = ((reason == 0) & (speed <= .005) & (angle <= np.deg2rad(2.)) & self._calm(old.data)
                         & self._calm(new.data) & (jp.linalg.norm(self._sole(new.data)[0]-target, axis=1) <= .004))
            qualified &= jp.where((offsets == 0.).all(1), self._hover_pose(new.data), u >= 1.)
            return new, ref, rate, r.current, failed, jp.where(qualified, calm+1, 0)

        with jax.default_matmul_precision("highest"):
            return jax.lax.fori_loop(0, round(_PREP_S/self.dt), advance,
                (s, ref, jp.zeros_like(ref), self.owner.measure(s.data, s.active_eq, s.data.qvel),
                 jp.zeros(self.n, jp.int32), jp.zeros(self.n, jp.int32)))

    def _admission_probe(self, nworld):
        return CDiverseFootEnv(self.cm, nworld)

    def _admit(self):
        catalog = cases()
        # Fixed admission shape and recipe, independent of learner batch size, bank or seed.
        probe = self._admission_probe(len(catalog))
        offsets = jp.asarray([c.start_tread_m for c in catalog]) @ probe.rot.T
        seed = probe.owner.reset(probe.seed.qpos)
        settled, ref, rate, epoch, failed, calm = jax.jit(probe._prepare_starts)(seed, offsets)
        start_code = jp.where(failed != 0, failed % 16, jp.where(calm < round(_DWELL_S/self.dt), 10, 0))
        chord = jp.asarray([c.chord_tread_m for c in catalog]) @ probe.rot.T
        duration = jp.asarray([c.duration_s for c in catalog])

        @jax.jit
        def construct(s, epoch, ref, rate):
            return probe._new_episode(s, epoch, ref, rate, probe.keys, jp.arange(probe.n), chord, duration)

        with jax.default_matmul_precision("highest"):
            initial = construct(settled, epoch, ref, rate)
            end = initial._replace(done=start_code != 0)
            action = jp.broadcast_to(probe.positive_action, (probe.n, probe.action_size))
            for _ in range(probe.horizon_steps):
                end = probe.step(end, action)
                if bool(end.done.all()):
                    break
        start_code, failed, success, abort, failure, ticks, metrics, qpos, sole, support = jax.device_get((
            start_code, failed, end.success, end.operational_abort, end.failure, end.ticks, end.episode_metrics,
            initial.dynamics.data.qpos, initial.task.sole, initial.obs[:, probe.force_start+20:probe.force_start+22]*850.))
        rows = []
        for c, start, first, good, bad, fail, tick, p, q, center, load in zip(
                catalog, start_code, failed, success, abort, failure, ticks, metrics, qpos, sole, support, strict=True):
            reason = int(start or (4 if bad else fail) or (0 if good else 11))
            rows.append(dict(asdict(c), admitted=reason == 0, rejection=_REASONS.get(reason),
                start_failure_tick=int(first//16) if start and first else None,
                start_qpos=q.tolist() if np.isfinite(q).all() else None,
                sole_start_world_m=center.tolist() if np.isfinite(center).all() else None,
                retained_lf_normal_n=float(load[0]) if np.isfinite(load[0]) else None,
                witness_ticks=int(tick), witness_goal_error_m=float(p[2]) if np.isfinite(p[2]) else None,
                witness_peak_foot_slip_mps=float(p[6]) if np.isfinite(p[6]) else None))
        # Selection is failure-closed. Never fill a thin bank with another split or level.
        accepted = [r for r in rows if r["admitted"]]
        table = []
        for level in range(5):
            eligible = [r["id"] for r in accepted if (r["bank"] == "nominal" if self.distribution == "nominal"
                        else r["bank"] == self.eval_bank and r["level"] == level)]
            minimum = 1 if self.distribution == "nominal" else 2
            if len(eligible) < minimum and (level == self.difficulty or
                                            (self.distribution == "progressive" and level < self.difficulty)):
                rejected = [(r["id"], r["rejection"]) for r in rows if r["bank"] == self.eval_bank and r["level"] == level]
                raise ValueError(f"C diverse admission: {self.eval_bank} level {level} needs {minimum} eligible cases, "
                                 f"got {eligible}, rejected={rejected}; nominal={rows[0]['rejection']}")
            table.append(eligible)
        data = initial.dynamics.data
        self._bank = (dict((k, getattr(data, k)) for k in INTEGRATION_FIELDS), initial.dynamics[1:], ref, rate, chord, duration)
        self._counts = jp.asarray([len(x) for x in table], jp.int32)
        self._table = jp.asarray([x + [0]*(len(catalog)-len(x)) for x in table], jp.int32)
        active = len(catalog)*round(_PREP_S/self.dt) + int(ticks.sum())
        self.contracts["GPU_source_preparation_intervals"] = active
        self.contracts["environment"]["curriculum"].update(eligible_cases_by_level=table)
        self.curriculum_report = dict(bank=self.eval_bank, distribution=self.distribution, difficulty=self.difficulty,
            cases=rows, candidates=len(rows), admitted=len(accepted), rejected=len(rows)-len(accepted),
            eligible_cases_by_level=table, source_preparation_intervals=active, topology="single_calibrated_high_step")

    def _level(self, level):
        if self.distribution != "progressive":
            if level is not None:
                raise ValueError("A level override requires progressive sampling")
            return jp.asarray(self.difficulty, jp.int32)
        if level is None:
            level = 0
        if isinstance(level, (int, np.integer)) and not 0 <= level <= self.difficulty:
            raise ValueError("Progressive level is outside the configured range")
        level = jp.asarray(level)
        if level.shape != () or not jp.issubdtype(level.dtype, jp.integer):
            raise ValueError("Progressive level must be an integer scalar")
        return level.astype(jp.int32)

    def initial(self, *, curriculum_level=None):
        level = self._level(curriculum_level)
        with jax.default_matmul_precision("highest"):
            if self._bank is None:
                self._admit()
            s = self.owner.reset(self.seed.qpos)
            mask = jp.ones(self.n, bool)
            initial = self._reset_jit(None, s, self.keys, mask, level)
        self.curriculum_report["initial_lane_cases"] = np.asarray(initial.task.case).tolist()
        if bool(initial.operational_abort.any()):
            raise ValueError("C diverse initial solve did not restore an admitted state")
        return initial

    def _reset_selected(self, old, s, key, mask, level):
        with jax.default_matmul_precision("highest"):
            valid_level = (level >= 0) & (level <= self.difficulty)
            level = jp.clip(level, 0, self.difficulty)
            key, case = _draw_cases(key, mask, self._table[level], jp.maximum(self._counts[level], 1))
            data, contact, ref, rate, chord, duration = jax.tree.map(lambda x: x[case], self._bank)
            d = s.data.replace(**{k: _lanes(mask, v, getattr(s.data, k)) for k, v in data.items()})
            fields = tuple(_lanes(mask, a, b) for a, b in zip(contact, s[1:]))
            d = self.owner.forward(d.replace(eq_active=self.owner._flags(fields[1])), fields[0])
            dyn = type(s)(d, *fields)
            epoch = self.owner.measure(d, dyn.active_eq, d.qvel)
            measure = Step(epoch, epoch, epoch, None, None, None, None)
            reason, _, _, slip = self._clear_reason(dyn, measure, jp.zeros(self.n, bool))
            valid = (valid_level & (self._counts[level] > 0) & (reason == 0) & (slip <= GUARD_SPEED)
                     & ~dyn.bad & ~epoch.bad)
            dyn = dyn._replace(bad=dyn.bad | self.owner._bad_solve(d) | (mask & ~valid))
            fresh = self._new_episode(dyn, epoch, ref, rate, key, case, chord, duration)
            if old is None:
                return fresh
            merged = jax.tree.map(lambda a, b: _lanes(mask, a, b), fresh[1:], old[1:])
            state = DiverseEpisode(dyn, *merged)
            return state._replace(done=state.done | dyn.bad, operational_abort=state.operational_abort | dyn.bad)

    def reset_done(self, state, *, curriculum_level=None):
        if self._bank is None:
            raise ValueError("Diverse autoreset requires an admitted bank")
        level = self._level(curriculum_level)
        mask = state.done & ~state.operational_abort
        return jax.lax.cond(mask.any(), lambda: self._reset_jit(state, state.dynamics, state.task.key, mask, level), lambda: state)

    def bind_live_hover(self, *args, **kwargs):
        raise ValueError("Diverse starts require their motor-admitted bank; live hover is not a bank entry")

    def live_outcome(self, episode):
        raise ValueError("Diverse episodes are not live landing handoffs; use episode metrics and trace_fields")

    def trace_fields(self, state):
        d, task, i = state.dynamics.data, state.task, self.force_start
        return dict(force_world_N=state.obs[:, i:i+12].reshape(self.n, 4, 3)*850.,
                    foot_bands_N=state.obs[:, i+12:i+20].reshape(self.n, 2, 4)*850.,
                    peak_support_slip_mps=state.episode_metrics[:, 6], root_displacement_m=d.qpos[:, :3]-task.root,
                    com_displacement_m=d.subtree_com[:, self.root_body]-task.com, goal_world_m=task.sole+task.chord,
                    goal_chord_world_m=task.chord, start_sole_world_m=task.sole, motion_duration_s=task.duration)
