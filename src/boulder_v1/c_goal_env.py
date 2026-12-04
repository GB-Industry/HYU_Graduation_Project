"""Measured whole-body goal control with real contact and an unactuated root."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np

from .c_goal_tasks import CASE_BANKS, ENTRY_S, FAMILIES, HAND_FAMILY, goal_condition
from .gpu_env import motor_reference
from .gpu_fast_rollout import _mask_integration_fields
from .gpu_support import point_jacobians
from .unified_gpu import WarpContactEnv
from .unified_learning_env import Episode, _lanes
from .whole_body_env import WholeBodyEnv, residual_ranges
from .support import MIN_NORMAL_ALIGNMENT, MIN_FOOT_LOAD, MAX_SLIP_SPEED

RATE, PELVIS, ROTATION, WAYPOINT, GRIP, LOAD = 27, slice(28, 31), slice(31, 34), slice(34, 37), slice(37, 39), 39
POSE_SPAN = (.060, .030, .055)
WAYPOINT_SPAN = (.075, .055, .060)
ROT_SPAN = (.20, .14, .20)
GOAL_CLOCK_S, DWELL_S = 2.5, .5


class Goals(NamedTuple):
    key: object
    case: object
    family: object
    level: object
    value: object
    axis: object
    target: object
    frame: object
    source_points: object
    root: object
    root_frame: object
    com: object
    heel: object
    load: object
    stamina: object
    phase: object
    unload_ticks: object
    progress: object
    best: object
    best_dwell: object


class GoalEpisode(NamedTuple):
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
    goal: Goals


assert GoalEpisode._fields == (*Episode._fields, "goal")


def _speed(rate):
    return 1. + jp.where(rate <= 0., rate, .2 * rate)


def _blend(u):
    u = jp.clip(u, 0., 1.)
    return u*u*(3.-2.*u)


def _row_solve(jac, error, prior, damping):
    jt = jp.swapaxes(jac, -2, -1)
    residual = error - (jac @ prior[..., None])[..., 0]
    return prior + (jt @ jp.linalg.solve(jac @ jt + damping*jp.eye(jac.shape[-2]), residual[..., None]))[..., 0]


class CGoalEnv:
    """One compiled physical fixture; independently sampled support and RF transition goals.

    GoalMotor-style IK solves virtual root and hinge columns against retained
    contact points, pelvis pose and the swing point. Only the hinge result is
    sent to the rate-limited motor controller. Contact permission depends on
    measured phase; neither a target nor the clock installs a contact.
    """

    action_size = active_actions = 40
    metric_names = ("case", "longest_task_window_s", "pelvis_x_m", "pelvis_z_m", "com_x_m", "com_z_m",
                    "peak_pelvis_m", "peak_root_rotation_rad", "peak_waist_rad", "peak_limb_m", "heel_rise_m",
                    "rf_normal_n", "lf_normal_n", "rf_forefoot_n", "lf_forefoot_n", "peak_rf_unload_fraction",
                    "peak_foot_slip_mps", "source_gap_m", "destination_gap_m", "phase", "absolute_work_j",
                    "fatigue_loss", "reward_progress", "reward_dwell", "reward_success", "reward_work", "reward_time",
                    "reward_guard")
    step = WholeBodyEnv.step
    _calm = WholeBodyEnv._calm

    def __init__(self, cm, nworld, *, fixture, seed=0, family="shift", distribution="fixed",
                 eval_bank="train", difficulty=4, retention=.4):
        self.hand = fixture["layout"] == "slab_hand"
        if (cm.shoe != "toe-v1" or cm.variant.value != "directional-v1" or cm.native.nu != 27
                or fixture["model_sha256"] != cm.model_sha256 or (family != HAND_FAMILY if self.hand else family not in FAMILIES)
                or (self.hand and distribution != "fixed")
                or distribution not in ("fixed", "sequential", "mixed") or eval_bank not in CASE_BANKS
                or type(difficulty) is not int or not 0 <= difficulty < len(FAMILIES) or not 0. <= retention < 1.):
            raise ValueError("Invalid C goal-control fixture or curriculum")
        self.cm, self.n, self.fixture = cm, nworld, fixture
        self.owner = WarpContactEnv(cm, nworld)
        m = cm.native
        self.dt = self.owner.dt
        self.entry_ticks = round((.70 if self.hand else ENTRY_S)/self.dt)
        self.substeps = round(.1/self.dt)
        self.decision_dt, self.horizon_steps = self.dt*self.substeps, 70
        self.max_ticks = self.horizon_steps*self.substeps
        self.stable_count = round(DWELL_S/self.dt)+1
        self.root_body = m.body("climber_root").id
        ji = m.actuator_trnid[:, 0]
        self.names = tuple(m.joint(int(i)).name for i in ji)
        self.qadr, self.vadr = m.jnt_qposadr[ji], m.jnt_dofadr[ji]
        self.ranges, self.gear = jp.asarray(m.jnt_range[ji]), jp.asarray(m.actuator_gear[:, 0])
        self.lo, self.hi = jp.asarray(m.actuator_ctrlrange).T
        spans, gains = residual_ranges(self.names)
        self.span = jp.asarray(spans*.18)
        self.kp, self.kd = jp.asarray(gains).T
        self.base, self.ff = jp.asarray(fixture["ref"]), jp.asarray(fixture["feedforward_tau"])
        self.source = jp.asarray(cm.source)
        self.hand_targets = self.source[:2].at[0].set(-1) if self.hand else self.source[:2]
        self.dst = int(cm.destinations[3])
        self.bw = float(m.body_subtreemass[self.root_body]*np.linalg.norm(m.opt.gravity))
        self.bodies = np.r_[cm.limb_bodies, self.root_body]
        self.ancestors = self.owner.ancestors[self.bodies]
        self.cols = np.r_[np.arange(6), self.vadr]
        self.shoe = int(cm.limb_geoms[3])
        self.waist = np.array([i for i, name in enumerate(self.names) if name.startswith("waist")])
        self.normal = jp.asarray(cm.foot_normals[cm.source[3]])
        self.footnormal = jp.asarray(cm.foot_normals[self.dst])
        self.heel_local = jp.asarray([0., -m.geom_size[self.shoe, 1], -m.geom_size[self.shoe, 2]])
        self.fore_local = jp.asarray([0., .060, -.018])
        self.keys = jax.vmap(lambda k: jax.random.fold_in(jax.random.PRNGKey(seed), k))(jp.arange(nworld))
        self.positive_action = jp.zeros(self.action_size)
        self.arm = np.array([i for i, name in enumerate(self.names) if name.startswith("left_") and
                             any(x in name for x in ("shoulder", "elbow", "forearm"))])
        self.arm_geom = jp.asarray([i for i, body in enumerate(m.geom_bodyid)
                                   if m.body(int(body)).name in ("left_upper_arm", "left_forearm", "left_hand")])
        if self.hand:
            self.owner.measure = self._hand_measure
            self.bias0 = jp.asarray(fixture["gravity_bias"])
            arm = np.array([name.startswith("left_") and any(x in name for x in ("shoulder", "elbow", "wrist", "forearm"))
                            for name in self.names])
            self.stiffness = jp.asarray(np.where(arm, 1., 6.))

        def posture(values):
            out = np.zeros(27, np.float32)
            for name, deg in values.items():
                out[self.names.index(name)] = np.deg2rad(deg)
            return out

        self.heel_prior = jp.asarray(posture({"right_ankle_pitch": -9.}))
        self.rise_prior = jp.asarray(posture({"right_hip_pitch": -4., "right_knee": -6., "right_ankle_pitch": -9.,
                                             "left_hip_pitch": -3., "left_knee": -6.}))
        self.unload_prior = jp.asarray(posture({"right_hip_pitch": 12., "right_knee": 10.}))
        self.shift_prior = jp.asarray(posture({"waist_roll": -12., "right_elbow": 12., "right_hip_pitch": 3., "right_knee": 4.}))

        catalog = [c for c in CASE_BANKS[eval_bank] if (c.layout, c.profile) == (fixture["layout"], fixture["profile"])]
        current = (len(FAMILIES) if self.hand else FAMILIES.index(family)) if distribution == "fixed" else difficulty
        indices = [current] if distribution != "mixed" or retention == 0. else list(range(current+1))
        catalog = [c for c in catalog if FAMILIES.index(c.family) in indices]
        if not catalog and not self.hand:
            raise ValueError("No goal cases for this physical fixture and bank")
        conditions = [goal_condition(c, cm, fixture) for c in catalog]
        probs = np.array([(1.-retention if f == current else retention/current)/2. if len(indices) > 1 else .5
                          for f in (c.family_id for c in conditions)])
        self.table = tuple(jp.asarray(x) for x in (
            [c.case_id for c in catalog], [c.family_id for c in conditions], [c.level_id for c in conditions],
            [c.value for c in conditions], [c.axis_world for c in conditions],
            [c.target_site_world or (0., 0., 0.) for c in conditions],
            [c.target_rotation_world or tuple(map(tuple, np.eye(3))) for c in conditions]))
        report_cases = [dict(asdict(c), probability=float(p)) for c, p in zip(catalog, probs, strict=True)]
        if self.hand:
            from .c_goal_hand_seed import AXIS
            b = tuple(CASE_BANKS).index(eval_bank)
            ids = np.arange(200+b*2, 202+b*2)
            sizes = [.069+.004*b, .101+.004*b]
            dirs = np.stack((AXIS, AXIS+np.array([-.045, 0., .055])))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            self.table = tuple(jp.asarray(x) for x in (ids, [current]*2, [0, 1], sizes, dirs,
                              dirs*np.asarray(sizes)[:, None], np.tile(np.eye(3), (2, 1, 1))))
            probs = np.array([.5, .5])
            report_cases = [dict(case_id=int(i), family=family, level=l, value=v, split=eval_bank,
                                 moving_limb="LEFT_HAND", layout=fixture["layout"], profile=fixture["profile"], probability=.5)
                            for i, l, v in zip(ids, ("near", "far"), sizes, strict=True)]
        self.case_weights = jp.asarray(probs)
        self.logits = jp.asarray(np.log(probs))
        self.curriculum_report = dict(bank=eval_bank, layout=fixture["layout"], capability=fixture["profile"],
            distribution=distribution, stage=current, retention=retention,
            cases=report_cases,
            scope="one compiled fixture; goals are not assumed dynamically solved")
        width = m.nq+m.nv+2*m.nu + 24+14+6+2+6+len(FAMILIES)+1+2+3+1+3+6+6+2+4
        self.observation_size = width
        self.contracts = dict(model_abi=dict(nq=m.nq, nv=m.nv, nu=m.nu, names=list(self.names), xml_sha256=cm.model_sha256),
            observation=dict(id="c_goal_whole_body_obs_v1", size=width),
            action=dict(id="c_goal_whole_body_action_v1", size=40, active=40, span_rad=np.asarray(self.span).tolist(),
                coordinates=[*self.names, "reference_rate", *[f"pelvis_{a}" for a in "xyz"],
                    *[f"pelvis_rotation_{a}" for a in "xyz"], *[f"moving_limb_waypoint_{a}" for a in "xyz"],
                    "left_grip", "right_grip", "support_load_bias"],
                pelvis_span_m=POSE_SPAN, pelvis_rotation_span_rad=ROT_SPAN, waypoint_span_m=WAYPOINT_SPAN),
            profile="baseline", GPU_source_preparation_intervals=0,
            environment=dict(task="whole_body_stance_v1", goal="goal_control", variant=cm.variant.value, layout=cm.layout.name,
                dt=self.dt, cadence=self.decision_dt, seed_sha256=fixture["seed_sha256"], contact=fixture["contact_sha256"],
                reward="c_goal_new_best_physical_v1", controller="measured_virtual_root_hinge_ik_v1", curriculum=dict(
                    recipe_sha256=hashlib.sha256(json.dumps(self.curriculum_report, sort_keys=True).encode()).hexdigest(),
                    distribution=distribution, bank=eval_bank, stage=current)))
        self._initial = None
        self._step_jit = jax.jit(self._step)

    def _points(self, d):
        # Use an RF body-fixed forefoot point when bearing weight, not a fixed heel.
        limbs = d.site_xpos[:, self.cm.limb_sites]
        fore = d.geom_xpos[:, self.shoe]+d.geom_xmat[:, self.shoe]@self.fore_local
        return limbs.at[:, 3].set(fore)

    def _loads(self, epoch):
        ix = (slice(None), jp.arange(2, 4), self.source[2:])
        return epoch.contacts.normal_N[ix], epoch.foot_support[:, jp.arange(2), self.source[2:]]

    def _heel(self, d):
        p = d.geom_xpos[:, self.shoe]+d.geom_xmat[:, self.shoe]@self.heel_local
        return p @ self.normal

    def _hand_measure(self, d, active, qvel):
        e = WarpContactEnv.measure(self.owner, d, active, qvel)
        p, w, row, valid, _, _, _ = self.owner._rows(d)
        geom = p.contact__geom
        a, b = self.owner.colliders[2:], self.owner.holds[self.source[2:]]
        pair = ((geom[:, :1] == a) & (geom[:, 1:] == b)) | ((geom[:, 1:] == a) & (geom[:, :1] == b))
        f = p.efc__force[w[:, None], jp.clip(row[:, None]+jp.arange(4), 0, p.efc__force.shape[1]-1)]
        normal_f = jp.where(p.contact__dim == 1, f[:, 0], f.sum(1))
        slip = e.contacts.slip_mps[:, jp.arange(2, 4), self.source[2:]]
        normal = p.contact__frame[:, None, 0]*jp.where(geom[:, 1:] == a, 1., -1.)[..., None]
        sole = d.geom_xmat[w[:, None], self.cm.limb_geoms[2:], :, 2]
        up = self.cm.foot_normals[self.cm.source[2:]]
        tread = (jp.minimum((normal*sole).sum(2), (normal*up).sum(2)) >= MIN_NORMAL_ALIGNMENT)
        tread &= ((p.contact__dist <= 0.) & (p.contact__dist > -self.cm.rules.max_penetration_m) &
                  (p.contact__dim == 3) & (jp.abs(f[:, ::2]-f[:, 1::2]).sum(1) <= normal_f+1e-6))[:, None]
        bad_row = (valid[:, None] & (normal_f[:, None] > 1e-6) & pair & ~tread).any(1)
        arm = (geom[..., None] == self.arm_geom).any((1, 2)) & (jp.arange(len(w)) < p.nacon.reshape(-1)[0])
        reduce = lambda mask: jp.zeros(self.n, jp.int32).at[w].max(mask.astype(jp.int32)) > 0
        srcs = jp.broadcast_to(jp.array([int(self.cm.source[0]), int(self.cm.destinations[0])]), (self.n, 2))
        gap = self.owner.gap(d, srcs, jp.array([0, 0]))
        palm = d.site_xpos[:, self.cm.limb_sites[0]]
        v = self.owner._velocity(d, qvel, jp.arange(self.n), self.cm.limb_bodies[0], 0, palm, palm)
        load = jp.zeros((self.n, 2)).at[w].add(jp.where(valid[:, None] & pair & tread, normal_f[:, None], 0.))
        audit = jp.column_stack((reduce(bad_row) | (load <= MIN_FOOT_LOAD).any(1) | (slip > MAX_SLIP_SPEED).any(1),
                                reduce(arm) | (gap <= .0002).any(1), jp.linalg.norm(v, axis=1)))
        return e._replace(landing=audit)

    def _guard(self, s, r, transition, phase):
        allow = jp.eye(self.owner.holds.size, dtype=bool)[self.source]
        allow = jp.broadcast_to(allow, (self.n, *allow.shape))
        allow = allow.at[:, 3, self.dst].set(transition & (phase >= 2))
        allow = allow.at[:, 3, self.source[3]].set(~transition | (phase <= 1))
        supports, outside = jp.ones(self.n, bool), jp.zeros(self.n, bool)
        slip, rf_max = jp.zeros(self.n), jp.zeros(self.n)
        cleared, stable_load = jp.ones(self.n, bool), jp.ones(self.n, bool)
        for e in (r.applied, r.endpoint, r.current):
            loads, feet = self._loads(e)
            source_load = loads[:, 1]
            dst_load = e.contacts.normal_N[:, 3, self.dst]
            hand_support = (e.grip_valid & (e.hand_hold == self.source[:2])).all(1)
            if self.hand:
                hand_support = e.grip_valid[:, 1] & (e.hand_hold[:, 1] == self.source[1]) & (e.hand_hold[:, 0] == -1)
                hand_support &= e.landing[:, 0] == 0
                outside |= e.landing[:, 1] != 0
            supports &= hand_support & feet[:, 0] & (feet[:, 1] | (transition & (phase >= 1)))
            supports &= (~transition | (((source_load <= MIN_FOOT_LOAD) | feet[:, 1]) &
                         ((dst_load <= MIN_FOOT_LOAD) | e.foot_support[:, 1, self.dst])))
            outside |= e.loaded_other | ((jp.linalg.norm(e.collision_world, axis=-1) > 1e-6) & ~allow).any((1, 2))
            foot_slip = e.contacts.slip_mps[:, jp.arange(2, 4), self.source[2:]]
            dst_slip = jp.where(transition, e.contacts.slip_mps[:, 3, self.dst], 0.)
            slip = jp.maximum(slip, jp.maximum(foot_slip.max(1), dst_slip))
            rf_max = jp.maximum(rf_max, source_load)
            cleared &= e.manifold_count[:, 3, self.source[3]] == 0
            stable_load &= (dst_load >= .12*self.bw) & e.foot_support[:, 1, self.dst]
        q = s.data.qpos[:, self.qadr]
        rom = ((q < self.ranges[:, 0]-1e-6) | (q > self.ranges[:, 1]+1e-6)).any(1)
        reason = jp.where(outside, 2, jp.where(rom, 3, jp.where(~supports, 1, 0)))
        return reason, slip, rf_max, cleared, stable_load

    def _settle(self, state):
        ref0 = jp.broadcast_to(self.base, (self.n, 27))
        aim = state.data.site_xpos[:, self.cm.limb_sites[0]]
        def tick(i, carry):
            s, _, failed, calm, peak, ref, rate = carry
            d = s.data
            if self.hand:
                wanted = jax.lax.cond(i > 0, lambda: self._hand_target(d, aim), lambda: ref0)
                ref, rate, _ = motor_reference(ref, rate, jp.clip(8.*(wanted-ref), -1., 1.), self.ranges, self.dt)
            ctrl = self._motor(d, ref)
            intent = (i == 0) & (self.hand_targets >= 0)
            s, r = self.owner._step_impl(s, ctrl, jp.broadcast_to(intent, (self.n, 2)).astype(jp.int32),
                                         jp.broadcast_to(self.hand_targets, (self.n, 2)), "hybrid")
            reason, slip, *_ = self._guard(s, r, jp.zeros(self.n, bool), jp.zeros(self.n, jp.int32))
            code = jp.where(s.bad, 4, reason)
            good = (code == 0) & self._calm(d) & self._calm(s.data)
            if self.hand:
                for e in (r.applied, r.endpoint, r.current):
                    good &= e.landing[:, 2] <= .005
            return (s, r.current, jp.where(failed == 0, jp.where(code != 0, 16*(i+1)+code, 0), failed),
                    jp.where(good, calm+1, 0), jp.maximum(peak, slip), ref, rate)
        z = jp.zeros(self.n, jp.int32)
        return jax.lax.fori_loop(0, self.entry_ticks, tick, (state,
            self.owner.measure(state.data, state.active_eq, state.data.qvel), z, z, jp.zeros(self.n), ref0, jp.zeros_like(ref0)))

    def _start(self, s, epoch, keys, sample=None, ref=None, rate=None, weights=None):
        if sample is None:
            keys, draw = jax.vmap(lambda k: jax.random.split(k), out_axes=1)(keys)
            logits = self.logits if weights is None else jp.log(weights)
            sample = jax.vmap(lambda k: jax.random.categorical(k, logits))(draw)
        case, family, level, value, axis, target, frame = (x[sample] for x in self.table)
        d = s.data
        if self.hand:
            target = d.site_xpos[:, self.cm.limb_sites[0]] + target
        i, z, b = jp.zeros(self.n, jp.int32), jp.zeros(self.n), jp.zeros(self.n, bool)
        loads, _ = self._loads(epoch)
        goal = Goals(keys, case, family, level, value, axis, target, frame, self._points(d), d.xpos[:, self.root_body],
                     d.xmat[:, self.root_body], d.subtree_com[:, self.root_body], self._heel(d), loads, s.stamina, i, i, z, z, z)
        ref = jp.broadcast_to(self.base, (self.n, 27)) if ref is None else ref
        rate = jp.zeros_like(ref) if rate is None else rate
        sample = self._measure(d, epoch, goal)
        obs = self._observe(s, ref, rate, epoch, i, i, goal, sample)
        metrics = jp.zeros((self.n, len(self.metric_names))).at[:, 0].set(case)
        metrics = metrics.at[:, 11:13].set(loads[:, ::-1]).at[:, 17:19].set(sample[3])
        return GoalEpisode(s, ref, rate, ref, obs, i, i, metrics, z, z, b, b, i, s.bad, b, goal)

    def initial(self):
        if self._initial is None:
            with jax.default_matmul_precision("highest"):
                settled, epoch, failed, calm, slip, ref, rate = jax.jit(self._settle)(self.owner.reset(self.fixture["seed_qpos"]))
                if bool((failed != 0).any()) or bool((calm < round((.20 if self.hand else DWELL_S)/self.dt)).any()):
                    raise ValueError(f"C goal cold admission: ticks={np.asarray(failed)//16}, codes={np.asarray(failed)%16}, calm={np.asarray(calm)}")
                self._initial = jax.jit(self._start)(settled, epoch, self.keys, ref=ref, rate=rate)
            self.curriculum_report.update(initial_lane_cases=np.asarray(self._initial.goal.case).tolist(),
                four_contact_warp_admitted=not self.hand, three_contact_warp_admitted=self.hand,
                peak_entry_slip_mps=float(slip.max()), min_entry_calm_s=float(calm.min())*self.dt)
            self.contracts["GPU_source_preparation_intervals"] = self.n*self.entry_ticks
        return self._initial

    def _measure(self, d, epoch, goal):
        root = d.xpos[:, self.root_body]-goal.root
        com = d.subtree_com[:, self.root_body]-goal.com
        loads, feet = self._loads(epoch)
        gap = self.owner.gap(d, jp.broadcast_to(jp.array([int(self.cm.source[3]), self.dst]), (self.n, 2)), jp.array([3, 3]))
        heel = self._heel(d)-goal.heel
        moving = jp.linalg.norm(d.site_xpos[:, self.cm.limb_sites[0 if self.hand else 3]]-goal.target, axis=1)
        foot_ix = (slice(None), jp.arange(2, 4), self.source[2:])
        fore = epoch.contacts.forefoot_N[foot_ix]
        load = jp.stack((1.-loads[:, 1]/jp.maximum(goal.load[:, 1], 1.), epoch.contacts.normal_N[:, 3, self.dst]/self.bw), 1)
        rotation = .5*jp.cross(goal.root_frame, d.xmat[:, self.root_body], axis=1).sum(2)
        return root, com, heel, gap, moving, loads, feet, fore, load, rotation

    def _observe(self, s, ref, rate, e, ticks, stable, g, sample):
        d = s.data
        root, com, heel, gap, _, loads, feet, fore, load, rot = sample
        force = e.collision_world[:, jp.arange(4), self.source].at[:, :2].set(-e.load_world)
        hand = e.grip_valid & (e.hand_hold == self.source[:2])
        fg = jp.concatenate((self._points(d)-g.source_points, force/self.bw), axis=2).reshape(self.n, 24)
        target = jp.where(((g.family == 4) | self.hand)[:, None],
                          g.target-d.site_xpos[:, self.cm.limb_sites[0 if self.hand else 3]], 0.)
        clock = jp.stack((ticks/self.max_ticks, stable/self.stable_count, g.progress, g.phase/3.), 1)
        caps = jp.broadcast_to(jp.asarray(self.cm.capacity[self.cm.source[:2]])[None]/self.bw, (self.n, 2))
        foot_slip = e.contacts.slip_mps[:, jp.arange(2, 4), self.source[2:]]
        return jp.concatenate((d.qpos, d.qvel, ref-d.qpos[:, self.qadr], rate, fg, loads/self.bw,
            foot_slip*100., hand, feet, s.stamina, s.cooldown_s, s.violation_s, fore.reshape(self.n, -1)/self.bw,
            caps, root*10., com*10., jax.nn.one_hot(g.family, len(FAMILIES)+1), jax.nn.one_hot(g.level, 2),
            g.axis, g.value[:, None]*20., target*10., g.frame[:, :, :2].reshape(self.n, 6),
            jp.concatenate((heel[:, None]*20., gap*10., rot), 1), load, clock), 1)

    def _hand_target(self, d, target):
        site = d.site_xpos[:, self.cm.limb_sites[0]]
        jac = jp.take(point_jacobians(self.ancestors[:1], d.cdof, site[:, None],
            d.subtree_com[:, self.root_body, None])[:, 0], self.vadr[self.arm], axis=-1)
        current = d.qpos[:, self.qadr[self.arm]]
        delta = _row_solve(jac, jp.clip(2.*(target-site), -.09, .09), .15*(self.base[self.arm]-current), 1e-5)
        return jp.broadcast_to(self.base, (self.n, 27)).at[:, self.arm].set(current+jp.clip(delta, -.09, .09))

    def _target(self, d, g, action, normal_load):
        if self.hand:
            start = g.source_points[:, 0]
            waypoint = start + _blend(g.progress)[:, None]*(g.target-start) + action[:, WAYPOINT]*jp.asarray(WAYPOINT_SPAN)
            wanted = self._hand_target(d, waypoint)
            return jp.clip(wanted + action[:, :27]*self.span, self.ranges[:, 0], self.ranges[:, 1])
        phase, prog = g.phase, g.progress
        transition = g.family == 4
        swing = transition & (phase >= 1)
        progress = _blend(prog)
        heel = g.family == 2
        rise = g.family == 1
        shift = g.family == 0
        unload = g.family == 3
        points = self._points(d)
        points = points.at[:, 3].set(jp.where(swing[:, None], d.site_xpos[:, self.cm.limb_sites[3]], points[:, 3]))
        contact = g.source_points
        start_swing = g.source_points[:, 3]+(d.site_xpos[:, self.cm.limb_sites[3]]-self._points(d)[:, 3])
        lift = .045*self.footnormal
        way = _blend((prog-.26)/.51)[:, None]
        alt = _blend(prog/.26)[:, None] - _blend((prog-.77)/.23)[:, None]
        route = start_swing+(g.target-start_swing)*way + alt*lift
        route += action[:, WAYPOINT]*jp.asarray(WAYPOINT_SPAN)
        contact = contact.at[:, 3].set(jp.where(swing[:, None], route, contact[:, 3]))
        root_tgt = g.root + (shift | rise)[:, None]*(g.value*progress)[:, None]*g.axis
        root_tgt += action[:, PELVIS]*jp.asarray(POSE_SPAN)
        goal_points = jp.concatenate((contact, root_tgt[:, None]), 1)
        points = jp.concatenate((points, d.xpos[:, self.root_body, None, :]), 1)
        jac = point_jacobians(self.ancestors, d.cdof, points, d.subtree_com[:, self.root_body, None, :])[..., self.cols]
        row_weights = jp.broadcast_to(jp.array([1.2, 1.2, 1.75, 1.25, .80]), (self.n, 5))
        row_weights = row_weights.at[:, 3].set(jp.where(swing, 1.3, jp.where(unload | transition, .45, .9)))
        e = jp.clip(goal_points-points, -.06, .06)*row_weights[..., None]
        joint = d.qpos[:, self.qadr]
        # Familiar coordinated motor priors create a useful neutral default.
        # The task-space targets and all hinge trims remain policy-dependent.
        bias = (heel[:, None]*self.heel_prior + rise[:, None]*self.rise_prior +
                shift[:, None]*jp.sign(g.value[:, None])*self.shift_prior + (unload | (transition & ~swing))[:, None]*self.unload_prior)
        # A load bias targets a change in measured RF share. This bounded
        # correction goes through hip/knee references, not contact forces.
        share = normal_load[:, 1]/jp.maximum(normal_load.sum(1), 1.)
        start_share = g.load[:, 1]/jp.maximum(g.load.sum(1), 1.)
        load_action = action[:, LOAD]
        change = jp.clip((share - (start_share-.16*load_action))*4., -1., 1.)
        adjust = (jp.abs(load_action)*change*~swing)[:, None]*self.unload_prior
        prior = self.base + progress[:, None]*bias + adjust
        posture = jp.clip(.25*(prior-joint), -.045, .045)
        rootj = jp.broadcast_to(jp.eye(3, 33, k=3)[None], (self.n, 3, 33))
        root_err = .5*jp.cross(d.xmat[:, self.root_body], g.root_frame, axis=1).sum(2) + action[:, ROTATION]*jp.asarray(ROT_SPAN)
        rf_j = (d.cdof[:, self.cols, :3]*self.owner.ancestors[self.cm.limb_bodies[3], self.cols][None, :, None]).transpose(0, 2, 1)
        rf_err = .5*jp.cross(d.geom_xmat[:, self.shoe], g.frame, axis=1).sum(2)
        w = .095*swing.astype(d.qpos.dtype)
        rows = jp.concatenate(((jac*row_weights[..., None, None]).reshape(self.n, -1, 33), .08*rootj, w[:, None, None]*rf_j), 1)
        rhs = jp.concatenate((e.reshape(self.n, -1), .08*jp.clip(root_err, -.25, .25), w[:, None]*jp.clip(rf_err, -.30, .30)), 1)
        delta = _row_solve(rows, rhs, jp.pad(posture, ((0, 0), (6, 0))), .0025)[:, 6:]
        # The pose bias supplies loaded heel/unload authority that a kinematic
        # error alone cannot express; it does not inject a contact wrench.
        align = jp.where((heel | rise)[:, None], .14, jp.where((unload | (transition & ~swing))[:, None], .32, .72))
        wanted = (1.-align)*prior + align*(joint+jp.clip(2.*delta, -.10, .10))
        return jp.clip(wanted + action[:, :27]*self.span, self.ranges[:, 0], self.ranges[:, 1])

    def _motor(self, d, ref):
        if self.hand:
            tau = self.ff + d.qfrc_bias[:, self.vadr]-self.bias0
            tau += self.stiffness*self.kp*(ref-d.qpos[:, self.qadr])-jp.sqrt(self.stiffness)*self.kd*d.qvel[:, self.vadr]
        else:
            tau = self.ff+self.kp*(ref-d.qpos[:, self.qadr])-self.kd*d.qvel[:, self.vadr]
        return jp.clip(tau/self.gear, self.lo, self.hi)

    def _step(self, state, action):
        if action.shape != (self.n, self.action_size):
            raise ValueError("Invalid goal-space action width")
        with jax.default_matmul_precision("highest"):
            valid = jp.isfinite(action).all(1) & (jp.abs(action) <= 1.).all(1)
            action = jp.where(valid[:, None], action, 0.)
            reject = ~valid & ~state.done
            z = jp.zeros(self.n)
            state = state._replace(reward=z, elapsed=z, done=state.done | reject, operational_abort=state.operational_abort | reject)

            def tick(i, carry):
                cur, wanted = carry
                def live():
                    g, old, frozen = cur.goal, cur.dynamics, cur.done
                    transition = g.family == 4
                    speed = _speed(action[:, RATE])
                    limit = jp.where(transition & (g.phase == 1), .26, 1.)
                    g = g._replace(progress=jp.minimum(g.progress + speed*self.dt/(2.0 if self.hand else GOAL_CLOCK_S), limit))
                    # IK at 50 Hz; brakes, equilibrium and three-epoch guards at 500 Hz.
                    wanted_new = jax.lax.cond(i % (1 if self.hand else 10) == 0, lambda: self._target(old.data, g, action,
                        cur.episode_metrics[:, 11:13][:, ::-1]), lambda: wanted)
                    ref, rate, invalid = motor_reference(cur.reference, cur.rate, jp.clip(8.*(wanted_new-cur.reference), -1., 1.), self.ranges, self.dt)
                    d = old.data
                    ctrl = self._motor(d, ref)
                    new, r = self.owner._step_impl(old, ctrl, jp.where(frozen[:, None], 0., action[:, GRIP]),
                        jp.broadcast_to(self.hand_targets, (self.n, 2)), "continuous")
                    reason, slip, rf_max, cleared, loaded = self._guard(new, r, transition, g.phase)
                    reason = jp.where(invalid, 3, reason)
                    measured = self._measure(new.data, r.current, g)
                    root, com, heel, gap, moving, loads, _, fore, load, rot = measured
                    unload = transition & (g.phase == 0) & (rf_max < .20*g.load[:, 1]) & (reason == 0) & ~new.bad
                    unload_ticks = jp.where(unload, g.unload_ticks+1, 0)
                    release = (unload_ticks >= round(.10/self.dt)) & (speed > 0.) & (g.progress > .25)
                    separated = transition & (g.phase == 1) & cleared & (gap[:, 0] > .0002)
                    phase = jp.where(release, 1, jp.where(separated, 2, jp.where((g.phase == 2) & loaded, 3, g.phase)))
                    phase = jp.where((g.phase == 3) & ~loaded, 2, phase)
                    g = g._replace(phase=phase, unload_ticks=unload_ticks, progress=jp.where(release, 0., g.progress))
                    body_progress = jp.sum(com*g.axis, 1)*jp.sign(g.value)/jp.maximum(jp.abs(g.value), .001)
                    unload_progress = load[:, 0]/jp.maximum(g.value, .001)
                    quality = jp.where(g.family < 2, body_progress, jp.where(g.family == 2,
                       heel/jp.maximum(g.value, .001), jp.where(g.family == 3, unload_progress,
                       jp.where(phase < 2, .25*jp.clip(load[:, 0]/.8, 0., 1.), .25 + .25*jp.clip(1.-moving/.16, 0., 1.) + .50*jp.clip(load[:, 1]/.12, 0., 1.)))))
                    goal_ok = jp.where(transition, (phase == 3) & loaded & (moving <= .032), quality >= 1.)
                    if self.hand:
                        quality = 1.-moving/jp.maximum(g.value, .001)
                        goal_ok = (g.progress >= 1.) & (moving <= .010)
                        for e in (r.applied, r.endpoint, r.current):
                            goal_ok &= e.landing[:, 2] <= .005
                    clean = (reason == 0) & ~new.bad
                    stable = jp.where(goal_ok & clean & self._calm(d) & self._calm(new.data), cur.stable_ticks+1, 0)
                    success = stable >= self.stable_count
                    terminal = success | (reason != 0)
                    ticks = cur.ticks+1
                    work = jp.abs(ctrl*self.gear*d.qvel[:, self.vadr]).sum(1)*self.dt
                    dwell = jp.maximum(stable-1, 0)*self.dt
                    quality = jp.minimum(quality, 1.)
                    terms = jp.stack((.45*jp.maximum(quality-g.best, 0.), .2*jp.maximum(dwell-g.best_dwell, 0.),
                        success.astype(work.dtype), -.0007*work, -jp.full_like(work, .02*self.dt), jp.zeros_like(work)), 1)
                    terms = jp.where(clean[:, None], terms, jp.zeros_like(terms).at[:, -1].set(-.8))
                    g = g._replace(best=jp.maximum(g.best, quality), best_dwell=jp.maximum(g.best_dwell, dwell))
                    p = cur.episode_metrics.at[:, 1].max(dwell)
                    p = p.at[:, 2:6].set(jp.stack((root[:, 0], root[:, 2], com[:, 0], com[:, 2]), 1))
                    limb = jp.linalg.norm(self._points(new.data)-g.source_points, axis=2)
                    limb = limb[:, 0] if self.hand else limb.max(1)
                    p = p.at[:, 6:11].max(jp.stack((jp.linalg.norm(root, axis=1), jp.linalg.norm(rot, axis=1),
                        jp.abs(new.data.qpos[:, self.qadr[self.waist]]-self.base[self.waist]).max(1), limb, heel), 1))
                    p = p.at[:, 11:15].set(jp.column_stack((loads[:, ::-1], fore[:, 1, 0], fore[:, 0, 0])))
                    p = p.at[:, 15].max(load[:, 0]).at[:, 16].max(slip).at[:, 17:19].set(gap).at[:, 19].set(phase)
                    p = p.at[:, 20].add(work).at[:, 21].set((g.stamina-new.stamina).sum(1)).at[:, 22:].add(terms)
                    obs = self._observe(new, ref, rate, r.current, ticks, stable, g, measured)
                    dyn = new._replace(data=_mask_integration_fields(new.data, old.data, frozen),
                        **{k: _lanes(~frozen, getattr(new, k), getattr(old, k)) for k in new._fields[1:]})
                    nxt = GoalEpisode(dyn, ref, rate, cur.joints_at_reset, obs, ticks, stable, p, cur.reward+terms.sum(1),
                                     cur.elapsed+self.dt, terminal | new.bad | (ticks >= self.max_ticks), success, reason, new.bad, terminal, g)
                    return GoalEpisode(dyn, *jax.tree.map(lambda x, y: _lanes(~frozen, x, y), nxt[1:], cur[1:])), wanted_new
                return jax.lax.cond(cur.done.all(), lambda: carry, live)
            return jax.lax.fori_loop(0, self.substeps, tick, (state, state.reference))[0]

    def reset_done(self, state, *, case_weights=None):
        if self._initial is None:
            raise ValueError("Goal autoreset requires guarded Warp admission")
        mask = state.done & ~state.operational_abort
        if case_weights is not None and case_weights.shape != self.case_weights.shape:
            raise ValueError("Adaptive probabilities must match the case table")
        def reset():
            old, new = state.dynamics, self._initial.dynamics
            fields = tuple(_lanes(mask, b, a) for a, b in zip(old[1:], new[1:], strict=True))
            d = _mask_integration_fields(old.data, new.data, mask)
            d = self.owner.forward(d.replace(eq_active=self.owner._flags(fields[1])), fields[0])
            dyn = type(old)(d, *fields)
            dyn = dyn._replace(bad=dyn.bad | self.owner._bad_solve(d))
            epoch = self.owner.measure(d, dyn.active_eq, d.qvel)
            fresh = self._start(dyn, epoch, state.goal.key, ref=self._initial.reference, rate=self._initial.rate, weights=case_weights)
            result = GoalEpisode(dyn, *jax.tree.map(lambda a, b: _lanes(mask, a, b), fresh[1:], state[1:]))
            return result._replace(done=result.done | dyn.bad, operational_abort=result.operational_abort | dyn.bad)
        with jax.default_matmul_precision("highest"):
            return jax.lax.cond(mask.any(), reset, lambda: state)

    def trace_fields(self, state):
        s, g = state.dynamics, state.goal
        d = s.data
        force = state.obs[:, self.cm.native.nq+self.cm.native.nv+54:self.cm.native.nq+self.cm.native.nv+78]
        fields = dict(force_world_N=force.reshape(self.n, 4, 6)[:, :, 3:]*self.bw,
                    peak_support_slip_mps=state.episode_metrics[:, 16], root_displacement_m=d.xpos[:, self.root_body]-g.root,
                    com_displacement_m=d.subtree_com[:, self.root_body]-g.com, heel_rise_m=state.episode_metrics[:, 10],
                    normal_load_N=state.episode_metrics[:, 11:13], phase=g.phase, reference_progress=g.progress)
        if self.hand:
            fields["goal_world_m"] = g.target
        return fields

    def continue_episode(self, episode, case_ids):
        """Recondition goals at a clean same-owner, four-source-contact endpoint."""
        if not bool((episode.done & episode.success & ~episode.operational_abort).all()):
            raise ValueError("Continuous handoff requires a successful batch from this owner")
        cases = np.asarray(self.table[0]).tolist()
        if len(case_ids) != self.n or any(i not in cases for i in case_ids):
            raise ValueError("Continuous handoff requires admitted fixture-local goal IDs")
        sample = jp.asarray([cases.index(i) for i in case_ids], jp.int32)
        @jax.jit
        def bind(ep, sample):
            s = ep.dynamics
            d = self.owner.forward(s.data.replace(eq_active=self.owner._flags(s.active_eq)), s.anchors)
            s = s._replace(data=d)
            epoch = self.owner.measure(d, s.active_eq, d.qvel)
            support = self._loads(epoch)[1].all(1) & (epoch.grip_valid & (epoch.hand_hold == self.source[:2])).all(1)
            pure = ~epoch.loaded_other & ~epoch.bad & self._calm(d)
            pure &= (d.qfrc_applied == 0.).all(1) & (d.xfrc_applied == 0.).all((1, 2))
            fresh = self._start(s, epoch, ep.goal.key, sample, ep.reference, ep.rate)
            return fresh, support & pure
        with jax.default_matmul_precision("highest"):
            fresh, valid = bind(episode, sample)
        if not bool(valid.all()):
            raise ValueError("Endpoint no longer matches the original four-contact support configuration")
        return fresh

    def live_outcome(self, episode):
        """Expose the actual endpoint; no reset or implicit claim of transfer success."""
        if not bool(episode.done.all()):
            raise ValueError("Goal episode is still active")
        s = episode.dynamics
        d = self.owner.forward(s.data.replace(eq_active=self.owner._flags(s.active_eq)), s.anchors)
        e = self.owner.measure(d, s.active_eq, d.qvel)
        return dict(dynamics=s._replace(data=d), reference=episode.reference, rate=episode.rate, hand_holds=e.hand_hold,
            foot_support=e.foot_support, success=episode.success, failure=episode.failure, phase=episode.goal.phase,
            operational_abort=episode.operational_abort | e.bad, duration_s=episode.ticks*self.dt,
            work_j=episode.episode_metrics[:, 20], stable_s=episode.episode_metrics[:, 1], fatigue_loss=episode.episode_metrics[:, 21])
