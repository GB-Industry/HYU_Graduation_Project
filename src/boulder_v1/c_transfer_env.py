"""Toe-v1 reverse contact acquisition with measured functional loading."""
from __future__ import annotations

import hashlib
import json
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np

from .c_landing_env import CLandingEnv, GUARD_SPEED, LF, RF
from .contact_curriculum import INTEGRATION_FIELDS
from .gpu_fast_rollout import _mask_integration_fields
from .gpu_support import point_jacobians
from .unified_learning_env import Episode, _lanes


FAMILIES = ("land_near", "land_approach", "land_move")
BANKS = ("train", "development", "final")
# Heights and retreat are physical motor-prepared starts, not contact state labels.
_STARTS = {
    "land_near": ((.004, .005), (.0045, .0055), (.0038, .0058)),
    "land_approach": ((.009, .010), (.0095, .0105), (.0085, .011)),
    "land_move": ((.010, .010), (.011, .011), (.012, .012)),
}
_RETREAT = ((.040, .048), (.043, .050), (.046, .053))
_DIRECTION = np.array([-.113, -.055, .065])
_DIRECTION /= np.linalg.norm(_DIRECTION)
_DESCENT_MPS = .006


class Task(NamedTuple):
    key: object
    case: object
    start: object
    root: object
    com: object
    stamina: object
    height: object
    path: object
    press: object
    best_gap: object
    best_load: object
    best_dwell: object
    lf_point_local: object


class TransferEpisode(NamedTuple):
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
    task: Task


assert TransferEpisode._fields == (*Episode._fields, "task")


class CTransferEnv(CLandingEnv):
    """Same calibrated plant and landing guards, new 31-channel task ABI.

    Action 30 sets independent approach rate (neutral advances, -1 pauses).
    Action 29 biases a bounded motor press after measured tread contact.
    """

    action_size = active_actions = 31
    metric_names = (*CLandingEnv.metric_names, "case", "minimum_clear_gap_m", "terminal_alignment_rad",
                    "terminal_retained_lf_n", "reward_approach", "reward_load", "reward_dwell", "reward_success",
                    "reward_work", "reward_time", "reward_failure", "terminal_dwell_s")

    core_acceptance = False

    def __init__(self, cm, nworld, *, family="land_near", eval_bank="train", seed=0):
        if cm.shoe != "toe-v1" or family not in FAMILIES or eval_bank not in BANKS:
            raise ValueError("C transfer requires the calibrated Toe-v1 model and a named reverse bank")
        super().__init__(cm, nworld, _detached_motion=True)
        self.family, self.bank_name, self.episode_seed = family, eval_bank, seed
        self.observation_size += 8
        self.horizon_steps = 70
        self.max_ticks = self.horizon_steps*self.substeps
        self.prep_s = 2.44 if family == "land_move" else 1.8
        self.bw = float(cm.native.body_subtreemass[self.root_body]*np.linalg.norm(cm.native.opt.gravity))
        self.functional_n = .12*self.bw
        self.press_cap = 105.
        self.press_rate = 140.
        self.depth = .0015
        self.positive_action = jp.zeros(31)
        self.action_map = jp.eye(31)
        b = BANKS.index(eval_bank)
        self.case_ids = np.arange(300 + 6*FAMILIES.index(family)+2*b, 302 + 6*FAMILIES.index(family)+2*b, dtype=np.int32)
        self.heights = np.asarray(_STARTS[family][b], np.float32)
        self.retreat = np.asarray(_RETREAT[b] if family == "land_move" else [0., 0.], np.float32)
        self.keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(jp.arange(nworld))
        self.owner.free_limb_geoms = jp.asarray(np.flatnonzero(np.isin(cm.native.geom_bodyid,
            [cm.native.body(n).id for n in ("right_thigh", "right_shin", "right_foot")])))
        self.support_ancestors = self.owner.ancestors[cm.limb_bodies]
        self.support_cols = np.r_[np.arange(6), self.vadr]
        self.contact_normals = jp.asarray(cm.foot_normals[self.targets[2:]])
        self.lf_geom = int(cm.limb_geoms[LF])
        self.contracts["observation"].update(id="c_reverse_toe_loading_obs_v1", size=self.observation_size)
        self.contracts["action"].update(id="c_reverse_toe_loading_action_v1", size=31, active=31,
            coordinates=[*self.names, "left_grip", "right_grip", "press_bias", "approach_rate"], descent_coordinate=30)
        physics = {k: v for k, v in self.owner.contract.items() if k not in ("worlds", "pools", "contract_sha256")}
        self.contracts["environment"].update(goal="reverse_toe_loading", duration_s=7.,
            contact=hashlib.sha256(json.dumps(physics, sort_keys=True).encode()).hexdigest(),
            press_depth_m=self.depth, press_command_n=self.press_cap, press_rate_nps=self.press_rate,
            press_map="four_contact_virtual_equilibrium_to_hinges", functional_load_n=self.functional_n,
            curriculum=dict(bank=eval_bank, family=family, heights_m=self.heights.tolist(), retreat_m=self.retreat.tolist(),
                            preparation_s=self.prep_s))
        self._bank = None
        self._restore_jit = jax.jit(self._restore)
        self._hold_jit = jax.jit(lambda state, action: self._step(state, action, finish_on_success=False))

    def _nominal_point(self, height):
        return self.origin + (self.tread_offset + height[:, None]*jp.array([0., 0., 1.])) @ self.rot.T

    def _balanced_press(self, d, task, press):
        # A reaction *estimate* in the nullspace of the free-root wrench.
        # Only the corresponding hinge torques are sent to the physical owner.
        center = self._sole(d)[0]
        lf = d.geom_xpos[:, self.lf_geom]+(d.geom_xmat[:, self.lf_geom]@task.lf_point_local[...,None])[...,0]
        points = jp.concatenate((d.site_xpos[:, self.cm.limb_sites[:2]], lf[:,None], center[:,None]), 1)
        jac = point_jacobians(self.support_ancestors, d.cdof, points,
                              d.subtree_com[:, self.root_body, None])[...,self.support_cols]
        wrench = jac.reshape(self.n, 12, -1).transpose(0, 2, 1)
        root = wrench[:, :6]
        rf = press[:,None]*self.contact_normals[1]
        prior = jp.zeros((self.n,9)).at[:,6:9].set(-.45*press[:,None]*self.contact_normals[0])
        retained = root[:, :, :9]
        rhs = -(root[:, :, 9:]@rf[...,None]) - retained@prior[...,None]
        other = prior+(retained.transpose(0,2,1)@jp.linalg.solve(
            retained@retained.transpose(0,2,1)+1e-6*jp.eye(6),rhs))[...,0]
        force = jp.concatenate((other,rf),1)
        residual = jp.abs((root@force[...,None])[...,0]).max(1)
        delta = jp.where((residual<.01)[:,None], -(wrench[:,6:]@force[...,None])[...,0],0.)
        return jp.clip(delta,-24.,24.)

    def _prepare(self, s, height, retreat):
        ref = jp.broadcast_to(self.base, (self.n, 27))
        z = jp.zeros(self.n)
        ints = jp.zeros(self.n, jp.int32)
        target = self._nominal_point(height) + retreat[:, None]*(jp.asarray(_DIRECTION) @ self.rot.T)
        begin = self._nominal_point(jp.full(self.n, .010))
        hands = jp.broadcast_to(jp.asarray(self.targets[:2]), (self.n, 2))

        def tick(i, c):
            old, ref, rate, _, fail, calm = c
            u = jp.clip((i*self.dt-.25)/(1.45 if self.family == "land_move" else 1.05), 0., 1.)
            v = jp.minimum(i*self.dt/.5, 1.)
            ff = self.prior+v*v*(3.-2.*v)*(self.ff-self.prior)
            ref, rate, invalid, ctrl = self._pose_controller(old.data, ref, rate, begin+u*u*(3.-2.*u)*(target-begin),
                                                               z, jp.zeros_like(ref), ff)
            ctrl = jp.where(i == 0, jp.clip(self.prior/self.gear, self.lo, self.hi), ctrl)
            new, r = self.owner._step_impl(old, ctrl, jp.full((self.n, 2), i == 0, jp.int32), hands, "hybrid")
            reason, *_ = self._guard(new, r, hover=True)
            clear = self._gap(new.data, self.target_id) > .0002
            for e in (r.applied, r.endpoint, r.current):
                clear &= e.landing[:, 7] == 0
            reason = jp.where(new.bad | invalid, 4, jp.where((reason==0)&~clear, 6, reason))
            fail = jp.where((fail==0)&(reason!=0), (i+1)*16+reason, fail)
            good = (reason==0)&(u>=1.)&self._calm(new.data)&(jp.linalg.norm(self._sole(new.data)[0]-target, axis=1)<=.003)
            for e in (r.applied, r.endpoint, r.current):
                good &= (e.landing[:, 4]<=np.deg2rad(2.))&(e.landing[:, 6]<=.005)
            return new, ref, rate, r.current, fail, jp.where(good, calm+1, 0)
        return jax.lax.fori_loop(0, round(self.prep_s/self.dt), tick, (s, ref, jp.zeros_like(ref),
            self.owner.measure(s.data, s.active_eq, s.data.qvel), ints, ints))

    def _obs(self, s, e, ref, rate, ticks, stable, task, load):
        base = self._observe(s, e, ref, rate, ticks, stable, task.height, task.press/self.press_cap)
        target = self._nominal_point(task.height)
        gap = (target-self._sole(s.data)[0]) @ self.rot
        fore = e.contacts.forefoot_N[:, RF, self.target_id]
        return jp.concatenate((base, gap*100., task.path[:, None], load[:, None]/self.bw,
                               fore/self.bw), 1)

    def _episode_for(self, s, e, ref, rate, key, idx):
        i = jp.zeros(self.n, jp.int32)
        z, b = jp.zeros(self.n), jp.zeros(self.n, bool)
        center = self._sole(s.data)[0]
        gap = jp.maximum(self._gap(s.data, self.target_id), 0.)
        height = (jp.full(self.n, .0045) if self.family == "land_move" else jp.asarray(self.heights)[idx])
        path = jp.where(jp.asarray(self.retreat)[idx]>0., 0., 1.)
        case = jp.asarray(self.case_ids)[idx]
        d = s.data
        local = ((e.contacts.point_world[:, LF, self.targets[LF]]-d.geom_xpos[:,self.lf_geom])[:,None,:]
                 @ d.geom_xmat[:,self.lf_geom])[:,0]
        t = Task(key, case, center, s.data.qpos[:, :3], s.data.subtree_com[:, self.root_body], s.stamina,
                 height, path, z, gap, z, z, local)
        obs = self._obs(s, e, ref, rate, i, i, t, z)
        p = jp.zeros((self.n, len(self.metric_names))).at[:, 16].set(case).at[:, 17].set(gap)
        return TransferEpisode(s, ref, rate, ref, obs, i, i, p, z, z, b, b, i, s.bad, b, t)

    def _restore(self, s, ep, idx, key, mask):
        d, fields, ref, rate = jax.tree.map(lambda x: x[idx], self._bank)
        data = s.data.replace(**{k: _lanes(mask, v, getattr(s.data, k)) for k, v in d.items()})
        fields = tuple(_lanes(mask, a, b) for a, b in zip(fields, s[1:], strict=True))
        data = self.owner.forward(data.replace(eq_active=self.owner._flags(fields[1])), fields[0])
        dynamics = type(s)(data, *fields)
        e = self.owner.measure(data, dynamics.active_eq, data.qvel)
        valid = ((e.hand_hold==self.targets[:2])&e.grip_valid).all(1) & e.foot_support[:, 0, self.targets[LF]]
        valid &= (~e.loaded_other & ~e.bad & (e.landing[:, 7]==0) & (self._gap(data, self.src_id)>.0002)
                  & (self._gap(data, self.target_id)>.0002))
        dynamics = dynamics._replace(bad=dynamics.bad | e.bad | (mask & ~valid))
        new = self._episode_for(dynamics, e, ref, rate, key, idx)
        if ep is None:
            return new
        fields = jax.tree.map(lambda a,b: _lanes(mask, a,b), new[1:], ep[1:])
        new = TransferEpisode(dynamics, *fields)
        return new._replace(done=new.done | dynamics.bad, operational_abort=new.operational_abort | dynamics.bad)

    def initial(self):
        if self._initial is None:
            probe = type(self)(self.cm, 2, family=self.family, eval_bank=self.bank_name)
            with jax.default_matmul_precision("highest"):
                s, ref, rate, _, fail, calm = jax.jit(probe._prepare)(probe.owner.reset(probe.seed.qpos),
                    jp.asarray(self.heights), jp.asarray(self.retreat))
                gaps = np.asarray(probe._gap(s.data, probe.target_id))
                if bool((fail!=0).any()) or bool((calm<round(.16/self.dt)).any()):
                    raise ValueError(f"Reverse start rejected: family={self.family} bank={self.bank_name} "
                        f"first_tick={np.asarray(fail)//16} reasons={np.asarray(fail)%16} calm={np.asarray(calm)} gaps={gaps}")
                self._bank = ({k: getattr(s.data, k) for k in INTEGRATION_FIELDS}, s[1:], ref, rate)
                idx = (jp.arange(self.n)+self.episode_seed)%len(self.case_ids)
                self._initial = self._restore_jit(self.owner.reset(self.seed.qpos), None, idx, self.keys, jp.ones(self.n,bool))
            self.curriculum_report = dict(bank=self.bank_name, distribution="fixed", layout=self.cm.layout.name,
                family=self.family, functional_n=self.functional_n,
                dwell_s=(self.stable_count-1)*self.dt if self.core_acceptance else .5, reverse_entry=True,
                initial_lane_cases=np.asarray(self._initial.task.case).tolist(),
                cases=[dict(case_id=int(k), family=self.family, split=self.bank_name, layout=self.cm.layout.name,
                            height_m=float(h), actual_gap_m=float(g), retreat_m=float(r), admitted=True, probability=.5)
                       for k,h,g,r in zip(self.case_ids, self.heights, gaps, self.retreat, strict=True)])
            self.contracts["GPU_source_preparation_intervals"] = 2*round(self.prep_s/self.dt)
        return self._initial

    def reset_done(self, state):
        if self._bank is None:
            raise ValueError("Reverse autoreset requires admitted starts")
        mask = state.done & ~state.operational_abort
        def reset():
            key, draw = jax.vmap(lambda k: jax.random.split(k), out_axes=1)(state.task.key)
            idx = jax.vmap(lambda k: jax.random.randint(k, (), 0, 2))(draw)
            return self._restore_jit(state.dynamics, state, idx, key, mask)
        return jax.lax.cond(mask.any(), reset, lambda: state)

    def _step(self, state, action, *, finish_on_success=True):
        if action.shape != (self.n, 31):
            raise ValueError("The transfer action ABI has 31 coordinates")
        with jax.default_matmul_precision("highest"):
            valid = jp.isfinite(action).all(1)&(jp.abs(action)<=1.).all(1)
            reject = ~valid & ~state.done
            action = jp.where(valid[:, None], action, 0.)
            trim = action[:, :27]*self.span
            speed = 1.+jp.where(action[:, 30]<=0., action[:, 30], .25*action[:, 30])
            hands = jp.broadcast_to(jp.asarray(self.targets[:2]), (self.n, 2))
            z = jp.zeros(self.n)
            state = state._replace(reward=z, elapsed=z, done=state.done|reject, operational_abort=state.operational_abort|reject)

            def tick(_, cur):
                def live():
                    old, t, p, freeze = cur.dynamics, cur.task, cur.episode_metrics, cur.done
                    if self.family == "land_move":
                        center, sole = self._sole(old.data)
                        lateral = jp.linalg.norm(((center-self.origin)@self.rot)[:,:2]-self.tread_offset[:2], axis=1)
                        angle = 2.*jp.arcsin(jp.clip(jp.linalg.norm(sole-self.rot, axis=(1,2))/jp.sqrt(8.),0.,1.))
                        registered = (lateral <= .0025)&(angle <= np.deg2rad(1.8))
                    else:
                        registered = jp.ones(self.n, bool)
                    height = jp.maximum(t.height-_DESCENT_MPS*speed*self.dt*((t.path>=1.)&registered), -self.depth)
                    path = jp.minimum(t.path+speed*self.dt/1.20, 1.)
                    pt = self._nominal_point(height)
                    u = path*path*(3.-2.*path)
                    pos = jp.where((path<1.)[:,None], t.start + u[:,None]*(pt-t.start), pt)
                    press_target = self.press_cap*(1.+.22*action[:, 29])
                    press = jp.maximum(t.press+jp.clip(press_target-t.press, -self.press_rate*self.dt,
                        self.press_rate*self.dt)*(p[:,1]>0.), 0.)
                    corr = jax.lax.cond((press>0.).any(), lambda: self._balanced_press(old.data,t,press),
                                       lambda: jp.zeros_like(trim))
                    ref, rate, invalid, ctrl = self._pose_controller(old.data, cur.reference, cur.rate, pos, z, trim, self.ff+corr)
                    new, r = self.owner._step_impl(old, ctrl, jp.where(freeze[:,None],0.,action[:,27:29]), hands, "continuous")
                    reason, supported, touch, normal, tangent, dst_slip, lf_slip = self._guard(new, r, hover=False)
                    # A detached waypoint need not be registered over the target.
                    # No moving-leg manifold is allowed before the approach.
                    swinging = (path < 1.) | (~registered & (p[:,1] == 0.))
                    occupied = jp.any(jp.stack([e.landing[:,7] > 0. for e in (r.applied,r.endpoint,r.current)]), axis=0)
                    reason = jp.where(swinging & ((reason == 0) | (reason == 9)), jp.where(occupied, 6, 0), reason)
                    first = touch & (p[:,1]==0.)
                    impact = first & ((normal>GUARD_SPEED)|(tangent>GUARD_SPEED))
                    if self.core_acceptance:
                        impact, loaded_latch, normal, pose_valid = self._landing_checks(r,p[:,-1]>0.,~swinging)
                    reason = jp.where(invalid,3,jp.where((reason==0)&impact,7,reason))
                    load = r.current.contacts.normal_N[:,RF,self.target_id]
                    force_min = jp.min(jp.stack([e.contacts.normal_N[:,RF,self.target_id] for e in (r.applied,r.endpoint,r.current)]),0)
                    function = supported & (force_min>=self.functional_n) & (path>=1.)
                    if self.core_acceptance:
                        function &= pose_valid & (new.violation_s==0.).all(1) & (press>=press_target)
                    angle = jp.max(jp.stack([e.landing[:,4] for e in (r.applied,r.endpoint,r.current)]),0)
                    clean = (reason==0)&~new.bad
                    stable = jp.where(clean&function&self._calm(old.data)&self._calm(new.data),cur.stable_ticks+1,0)
                    dwell = jp.maximum(stable-1,0)*self.dt
                    success = stable>=self.stable_count
                    terminal = (success & finish_on_success) | (reason!=0)
                    ticks = cur.ticks+1
                    work = jp.abs(ctrl*self.gear*old.data.qvel[:,self.vadr]).sum(1)*self.dt
                    gap = jp.maximum(self._gap(new.data,self.target_id),0.)
                    load_q = jp.minimum(jp.maximum(force_min,0.)/self.functional_n,1.)
                    terms = jp.stack((.20*jp.maximum(t.best_gap-gap,0.)/.012, .30*jp.maximum(load_q-t.best_load,0.),
                        .20*jp.maximum(jp.minimum(dwell,.5)-jp.minimum(t.best_dwell,.5),0.),
                        (success & ~cur.success).astype(work.dtype), -.0007*work,
                        jp.full_like(work,-.02*self.dt), z),1)
                    terms = jp.where(clean[:,None],terms,jp.zeros_like(terms).at[:,-1].set(-.8))
                    t = t._replace(height=height, path=path, press=press, best_gap=jp.minimum(t.best_gap,gap),
                                    best_load=jp.maximum(t.best_load,load_q),best_dwell=jp.maximum(t.best_dwell,dwell))
                    p = p.at[:,0].max(dwell).at[:,1].max(touch).at[:,2].set(jp.where(first,normal,p[:,2]))
                    p = p.at[:,3].set(jp.where(first,tangent,p[:,3])).at[:,4].max(function).at[:,5].set(load).at[:,6].max(load)
                    p = p.at[:,7].max(jp.maximum(dst_slip,lf_slip)).at[:,8].max(dst_slip).at[:,9].add(work)
                    p = p.at[:,10].max(jp.linalg.norm(self._sole(new.data)[0]-t.start,axis=1))
                    p = p.at[:,11].max(jp.linalg.norm(new.data.qpos[:,:3]-t.root,axis=1))
                    p = p.at[:,12].max(jp.linalg.norm(new.data.subtree_com[:,self.root_body]-t.com,axis=1))
                    p = p.at[:,13].max(angle).at[:,14].set((t.stamina-new.stamina).sum(1))
                    p = p.at[:,17].min(gap).at[:,18].set(angle).at[:,19].set(r.current.contacts.normal_N[:,LF,self.targets[LF]])
                    p = p.at[:,20:27].add(terms).at[:,27].set(dwell)
                    if self.core_acceptance:
                        p = p.at[:,-1].set(loaded_latch)
                    obs = self._obs(new,r.current,ref,rate,ticks,stable,t,load)
                    dyn = new._replace(data=_mask_integration_fields(new.data,old.data,freeze),
                        **{k:_lanes(~freeze,getattr(new,k),getattr(old,k)) for k in new._fields[1:]})
                    nxt = TransferEpisode(dyn,ref,rate,cur.joints_at_reset,obs,ticks,stable,p,cur.reward+terms.sum(1),
                        cur.elapsed+self.dt,terminal|new.bad|(ticks>=self.max_ticks),success,reason,new.bad,terminal,t)
                    return TransferEpisode(dyn,*jax.tree.map(lambda a,b:_lanes(~freeze,a,b),nxt[1:],cur[1:]))
                return jax.lax.cond(cur.done.all(),lambda:cur,live)
            return jax.lax.fori_loop(0,self.substeps,tick,state)

    def trace_fields(self, state):
        d, t, i = state.dynamics.data, state.task, self.force_start
        return dict(force_world_N=state.obs[:,i:i+12].reshape(self.n,4,3)*850.,
                    foot_bands_N=state.obs[:,i+12:i+20].reshape(self.n,2,4)*850.,
                    peak_support_slip_mps=state.episode_metrics[:,7], root_displacement_m=d.qpos[:,:3]-t.root,
                    com_displacement_m=d.subtree_com[:,self.root_body]-t.com,
                    foot_normal_N=state.episode_metrics[:,[19,5]],
                    destination_normal_N=state.episode_metrics[:,5], reference_progress=t.path,
                    press_command_n=t.press, stable_s=state.episode_metrics[:,27])

    def bind_live_hover(self, *args, **kwargs):
        raise ValueError("Use the reverse bank; a general live handoff is not yet qualified")

    def continue_loaded(self, episode, *, decisions=5):
        """Hold a successful endpoint on this owner, without resetting any physical state."""
        if type(decisions) is not int or not 1 <= decisions <= 10:
            raise ValueError("Use one to ten bounded continuation decisions")
        if not bool((episode.done & episode.success & ~episode.operational_abort).all()):
            raise ValueError("Loaded continuation requires successful endpoints on this carrier")
        if not bool((episode.ticks+decisions*self.substeps < self.max_ticks).all()):
            raise ValueError("Loaded continuation exceeds the episode physics limit")
        action = jp.zeros((self.n,self.action_size)).at[:,30].set(-1.)
        action = action.at[:,29].set(jp.clip((episode.task.press/self.press_cap-1.)/.22, -1., 1.))
        first = episode.ticks
        required_dwell = episode.stable_ticks
        current = episode._replace(done=jp.zeros_like(episode.done), terminated=jp.zeros_like(episode.terminated))
        frames = []
        for _ in range(decisions):
            current = self._hold_jit(current, action)
            frames.append(current)
            maintained = (~current.done & ~current.operational_abort &
                          (current.stable_ticks == required_dwell+current.ticks-first))
            if not bool(maintained.all()):
                break
        return current, maintained, frames

    def live_outcome(self, episode):
        if not bool(episode.done.all()):
            raise ValueError("Reverse landing is still active")
        s = episode.dynamics
        d = self.owner.forward(s.data.replace(eq_active=self.owner._flags(s.active_eq)),s.anchors)
        epoch = self.owner.measure(d,s.active_eq,d.qvel)
        return dict(dynamics=s._replace(data=d),reference=episode.reference, rate=episode.rate,
                    hand_holds=epoch.hand_hold,foot_support=epoch.foot_support,success=episode.success,
                    operational_abort=episode.operational_abort|epoch.bad,failure=episode.failure,
                    duration_s=episode.ticks*self.dt,work_j=episode.episode_metrics[:,9],
                    stamina_change=s.stamina-episode.task.stamina, stable_s=episode.episode_metrics[:,27])
