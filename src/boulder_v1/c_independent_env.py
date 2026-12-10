"""Independent whole-body motor policy on the corrected C Warp contact plant."""
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np

from .c_contact_acceptance import FUNCTIONAL_BW, STABILIZED_S, VERSION, landing_checks, registered
from .c_live_skill import _input_checks, _solve
from .c_release_env import CLEAR, GATE, CReleaseEnv
from .contact_curriculum import INTEGRATION_FIELDS
from .unified_gpu import State, Step, WarpContactEnv
from .whole_body_env import residual_ranges


LF, RF = 2, 3
ACTION_SIZE = 56
TARGET_SPAN_RAD = .5
EFFORT_SPAN_NM = 128.
HORIZON_TICKS = 4150
ACTION_ABI = "c_independent_joint_target_effort_grip_v1"
OBS_ABI = "c_independent_measured_contact_obs_v1"
SNAP_TASK = ("full_reference_n", "initial_source_n", "unload_ticks", "separated_ticks", "separated",
             "destination_loaded", "stable_ticks")
CONTACT_FIELDS = State._fields[1:]


class Task(NamedTuple):
    full_reference_n: object
    initial_source_n: object
    unload_ticks: object
    separated_ticks: object
    separated: object
    destination_loaded: object
    stable_ticks: object
    start_center: object
    best_unload: object
    best_approach: object
    best_function: object


class Episode(NamedTuple):
    dynamics: State
    obs: object
    previous_action: object
    ticks: object
    reward: object
    elapsed: object
    done: object
    terminated: object
    success: object
    failure: object
    operational_abort: object
    episode_metrics: object
    key: object
    task: Task


def encode_teacher_action(q, ref, feedforward_nm, grip):
    """Encode applied reference error and feedforward, not a future desired pose."""
    action = jp.concatenate(((ref-q)/TARGET_SPAN_RAD, feedforward_nm/EFFORT_SPAN_NM, grip), axis=-1)
    exact = jp.isfinite(action).all(-1) & (jp.abs(action)<=1.).all(-1)
    return action, exact


def motor_command(q, velocity, action, ranges, kp, kd, gear, lower, upper):
    # In error space there is no extra floating-point round trip via q + delta.
    error = jp.clip(TARGET_SPAN_RAD*action[..., :27], ranges[:, 0]-q, ranges[:, 1]-q)
    tau = EFFORT_SPAN_NM*action[..., 27:54] + kp*error - kd*velocity
    return jp.clip(tau/gear, lower, upper)


def lanes(mask, a, b):
    return jp.where(mask.reshape((len(mask),)+(1,)*(a.ndim-1)), a, b)


class CIndependentEnv:
    """No online motion generator, including when an action is zero or held."""
    action_size = active_actions = ACTION_SIZE
    metric_names = ("source_normal_n", "source_gap_m", "source_manifolds", "destination_normal_n",
                    "peak_foot_slip_mps", "retained_lf_n", "peak_hand_demand_n", "absolute_work_j",
                    "effort_nms", "action_variation", "fatigue_loss", "peak_limb_m", "source_separated",
                    "separated_dwell_s", "destination_dwell_s", "peak_touch_closing_mps", "registration_m")
    # Measurement/guard reducer only. No CReleaseEnv instance or controller is used by step.
    _frames = CReleaseEnv._frames

    def __init__(self, fixture, nworld, *, family="connected", eval_bank="train", seed=0, substeps=1,
                 snapshots=None, source_snapshots=None):
        if family not in ("connected", "improved_release") or eval_bank not in ("train", "development", "final"):
            raise ValueError("Unknown independent C family or bank")
        if type(substeps) is not int or substeps not in (1, 2, 5, 10, 25, 50):
            raise ValueError("Independent decision hold must be 1, 2, 5, 10, 25 or 50 physics ticks")
        if snapshots is not None and eval_bank != "train":
            raise ValueError("RSI is training-only; evaluation begins at the loaded source")
        cm, self.n = fixture.cm, nworld
        if cm.shoe != "toe-v1" or cm.layout.name != "c_connected_high_step" or cm.native.nu != 27:
            raise ValueError("Independent C requires the backed Toe-v1 plant")
        self.fixture, self.cm, self.family, self.bank_name, self.seed = fixture, cm, family, eval_bank, seed
        owner = self.owner = WarpContactEnv(cm, nworld)
        self.dt = owner.dt
        self.substeps, self.decision_dt = substeps, self.dt*substeps
        self.max_ticks, self.horizon_steps = HORIZON_TICKS, HORIZON_TICKS//substeps
        self.unload_required, self.clear_required = round(.10/self.dt)+1, round(.20/self.dt)+1
        self.stable_required = round(STABILIZED_S/self.dt)+1
        m = cm.native
        joint = m.actuator_trnid[:, 0]
        names = [m.joint(int(k)).name for k in joint]
        self.qadr, self.vadr = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
        self.ranges, self.gear = jp.asarray(m.jnt_range[joint]), jp.asarray(m.actuator_gear[:, 0])
        self.kp, self.kd = jp.asarray(residual_ranges(names)[1]).T
        self.source, self.destination = int(cm.source[RF]), int(cm.destinations[RF])
        self.targets = cm.source.copy()
        self.permitted = jp.asarray(np.eye(len(cm.hold_ids), dtype=bool)[self.targets])
        self.pairs = jp.asarray([self.source, self.destination])
        self.hands = jp.broadcast_to(jp.asarray(self.targets[:2]), (self.n, 2))
        owner.release_pairs = RF, self.pairs
        owner.measure_tread_kinematics = True
        owner.free_limb_geoms = jp.asarray(np.flatnonzero(np.isin(m.geom_bodyid,
            [m.body(k).id for k in ("right_thigh", "right_shin", "right_foot")])))
        self.shoe = int(cm.limb_geoms[RF])
        self.sole_depth = float(m.geom_size[self.shoe, 2])
        self.bw = float(m.body_subtreemass[m.body("climber_root").id]*np.linalg.norm(m.opt.gravity))
        self.dest, self.rot = (jp.asarray(v) for v in (fixture.destination_frame.position, fixture.destination_frame.rotation))
        self.hold_frames = jp.asarray(m.geom_pos[cm.hold_geoms])  # world-fixed hold locations
        self.locations = jp.concatenate((self.hold_frames[self.targets[:3]],
                                         jp.asarray(fixture.source_frame.position)[None], self.dest[None]), axis=0)
        self.positive_action = jp.zeros(ACTION_SIZE)
        self._source, self._rsi = source_snapshots, snapshots
        self._initial = self._bank = None
        self._blank = jax.vmap(lambda _: owner.blank)(jp.arange(self.n))
        self._restore_jit = jax.jit(self._restore)
        self.step = jax.jit(self._step)
        self.observation_size = m.nq + m.nv + ACTION_SIZE + m.nu + 63
        self.contracts = dict(model_abi=dict(nq=m.nq, nv=m.nv, nu=m.nu, names=names, xml_sha256=cm.model_sha256),
            profile=cm.profile.name, observation=dict(id=OBS_ABI, size=self.observation_size),
            action=dict(id=ACTION_ABI, size=ACTION_SIZE, active=ACTION_SIZE, hold_ticks=substeps,
                        target_span_rad=TARGET_SPAN_RAD, effort_span_nm=EFFORT_SPAN_NM, joint_order=names,
                        kp=np.asarray(self.kp).tolist(), kd=np.asarray(self.kd).tolist()),
            environment=dict(id="c_independent_v1", family=family, physical_acceptance=VERSION,
                             dt=self.dt, cadence=self.decision_dt, reward="c_independent_guarded_v1"))

    def encode_teacher(self, qpos, reference, feedforward_nm, grip):
        action, exact = encode_teacher_action(qpos[:, self.qadr], reference, feedforward_nm, grip)
        return action, exact & ((reference>=self.ranges[:, 0]) & (reference<=self.ranges[:, 1])).all(1)

    def observe(self, s, e, previous_action, t):
        d, k = s.data, e.tread_kinematics
        relative = (self.locations[None]-d.qpos[:, None, :3])*5.
        pose = jp.concatenate(((self.dest-k.sole_center)*10., (self.rot.T@k.sole_rotation)[:, :, :2].reshape(self.n, 6)), axis=1)
        x = e.landing
        m = e.manifold_count[:, RF, self.pairs]
        support = e.foot_support[:, 1, self.pairs]
        context = jp.column_stack((e.contacts.normal_N[:, LF, self.targets[LF]]/self.bw,
                     e.contacts.slip_mps[:, LF, self.targets[LF]]*100., x[:, :2]/self.bw, x[:, 2:4]*10.,
                     x[:, 6:8]*100., m>0, support, t.full_reference_n/self.bw, t.separated,
                     jp.minimum(t.unload_ticks*self.dt, .10), jp.minimum(t.separated_ticks*self.dt, .20),
                     jp.minimum(t.stable_ticks*self.dt, 1.)))
        grip = jp.column_stack((s.active_eq>=0, e.grip_valid, e.load_world.reshape(self.n, 6)/self.bw,
                                s.stamina, s.cooldown_s, s.violation_s,
                                jp.broadcast_to(self.owner.capacity[self.targets[:2]]/self.bw, (self.n, 2))))
        role = jp.broadcast_to(jp.array([0., 0., 0., 1.]), (self.n, 4))
        return jp.concatenate((d.qpos, d.qvel, previous_action, d.ctrl, relative.reshape(self.n, 15),
                               pose, context, grip, role), axis=1)

    def _restore(self, base, arrays, mask, key):
        d = base.replace(**{k: lanes(mask, arrays[k], getattr(base, k)) for k in INTEGRATION_FIELDS})
        # Unselected lanes' inputs already passed admission in their current episode.
        s = State(d, *(arrays[k] for k in CONTACT_FIELDS))
        a = arrays["previous_action"]
        checks = _input_checks(self.owner, s, d.qpos[:, self.qadr], jp.zeros_like(d.ctrl))
        fresh, e, unchanged, solve = _solve(self.owner, s)
        ok = jp.stack(tuple(checks.values())+tuple(solve.values())+tuple(v for k, v in unchanged.items()
                      if k not in ("qacc_warmstart", "history"))).all(0)
        values = [arrays[k] for k in SNAP_TASK]
        full, loaded, unload, separated_ticks, separated, destination_loaded, stable = values
        zero = jp.zeros(self.n, dtype=d.qpos.dtype)
        t = Task(*values, e.tread_kinematics.sole_center, zero, zero, zero)
        dest_ok = (separated_ticks>=self.clear_required) & (self.family=="connected")
        reason, loads, gaps, m, *_ = self._frames(fresh, Step(e,e,e,None,None,None,None), ~separated, dest_ok)
        source_ok = (loads[0,:,0]>0.) & e.foot_support[:,1,self.source]
        clear = (loads[0,:,0]==0.) & (m[0,:,0]==0) & (gaps[0,:,0]>CLEAR)
        source_state_ok = source_ok | ((unload>=self.unload_required) & (m[0,:,0]>0))
        reg = registered(jp,e.tread_kinematics.sole_center,e.tread_kinematics.sole_rotation,self.dest,self.rot)
        functional = reg & e.foot_support[:,1,self.destination] & (loads[0,:,1]>=FUNCTIONAL_BW*self.bw)
        ok &= ((reason==0) & (full>0.) & (loaded>=.8*full) & jp.isfinite(a).all(1) & (jp.abs(a)<=1.).all(1)
               & (unload>=0) & (unload<=HORIZON_TICKS) & (separated_ticks>=0) & (separated_ticks<=HORIZON_TICKS)
               & jp.where(separated, clear, source_state_ok & (separated_ticks==0))
               & (~destination_loaded | (dest_ok & (loads[0,:,1]>0.)))
               & (stable>=0) & (stable<self.stable_required) & ((stable==0) | (functional & destination_loaded)))
        # An RSI start never earns a reward for progress it inherited.
        target_error = jp.linalg.norm(e.tread_kinematics.sole_center-self.dest, axis=1)
        t = t._replace(best_unload=jp.clip(1.-loads[0,:,0]/loaded,0.,1.),
                       best_approach=jp.where(separated,jp.clip(1.-target_error/.15,0.,1.),0.),
                       best_function=jp.clip(loads[0,:,1]/(FUNCTIONAL_BW*self.bw),0.,1.)*reg)
        obs = self.observe(fresh,e,a,t)
        failed = mask & (~ok | ~jp.isfinite(obs).all(1))
        i = jp.zeros(self.n,jp.int32)
        b = jp.zeros(self.n,bool)
        return Episode(fresh._replace(bad=fresh.bad|failed),obs,a,i,zero,zero,failed,b,b,i,failed,
                       jp.zeros((self.n,len(self.metric_names)),dtype=zero.dtype),key,t)

    def _checked_arrays(self, snapshots):
        n = len(snapshots["qpos"])
        schema = {k:(getattr(self._blank,k).shape[1:],getattr(self._blank,k).dtype) for k in INTEGRATION_FIELDS}
        schema.update(anchors=(self.owner.m.eq_data.shape,self.owner.m.eq_data.dtype), active_eq=((2,),np.int32),
                      stamina=((2,),np.float32), violation_s=((2,),np.float32), cooldown_s=((2,),np.float32),
                      support_s=((4,len(self.cm.hold_ids)),np.float32), bad=((),np.bool_),
                      full_reference_n=((),np.float32), initial_source_n=((),np.float32), unload_ticks=((),np.int32),
                      separated_ticks=((),np.int32), separated=((),np.bool_), destination_loaded=((),np.bool_),
                      stable_ticks=((),np.int32), previous_action=((ACTION_SIZE,),np.float32))
        if n<1 or set(snapshots)!=set(schema):
            raise ValueError("Incomplete independent reset snapshot ABI")
        out = {}
        for name,(shape,dtype) in schema.items():
            a = np.asarray(snapshots[name])
            if a.shape!=(n,*shape) or a.dtype!=dtype or not np.isfinite(a).all():
                raise ValueError(f"Invalid independent reset field: {name}")
            out[name] = jp.asarray(a)
        return out

    def _entry(self, rows):
        keys = jax.random.split(jax.random.PRNGKey(self.seed), self.n)
        ep = self._restore_jit(self._blank, rows, jp.ones(self.n,bool), keys)
        if bool(ep.operational_abort.any()) or ep.obs.shape!=(self.n,self.observation_size):
            raise ValueError(f"Independent reset failed fresh guard or observation ABI: {ep.obs.shape}")
        return ep

    def from_snapshots(self, snapshots):
        rows = self._checked_arrays(snapshots)
        if len(rows["qpos"])!=self.n:
            raise ValueError("Explicit restoration needs one reset row per lane")
        return self._entry(rows)

    def initial(self):
        if self._initial is not None:
            return self._initial
        if self._source is None:
            # Offline preparation only; the prepared carrier is never retained.
            from .c_core_connected_env import CCoreConnectedEnv
            teacher = CCoreConnectedEnv(self.fixture,2,family=self.family,eval_bank=self.bank_name)
            ep = teacher.initial()
            z = jp.zeros(2,jp.int32)
            self._source = dict(self.snapshot_fields(ep.dynamics),full_reference_n=ep.task.f0,
                initial_source_n=ep.task.initial_load,unload_ticks=z,separated_ticks=z,separated=z>0,
                destination_loaded=z>0,stable_ticks=z,previous_action=jp.zeros((2,ACTION_SIZE)))
        bank = self._checked_arrays(self._source)
        nsource = len(bank["qpos"])
        self._initial = self._entry(jax.tree.map(lambda x: x[jp.arange(self.n)%nsource],bank))
        if self._rsi is not None:
            rsi = self._checked_arrays(self._rsi)
            for begin in range(0,len(rsi["qpos"]),self.n):
                where = jp.minimum(jp.arange(self.n)+begin,len(rsi["qpos"])-1)
                self._entry(jax.tree.map(lambda x:x[where],rsi))
            # Preserve contact history needed for validity, but earn a new hold.
            rsi["stable_ticks"] = jp.zeros_like(rsi["stable_ticks"])
            bank = jax.tree.map(lambda x,y:jp.concatenate((x,y)),bank,rsi)
        self._bank = bank
        self.curriculum_report = dict(bank=self.bank_name,source_rows=nsource,rsi_rows=len(bank["qpos"])-nsource,
                                      model_sha256=self.cm.model_sha256,family=self.family)
        return self._initial

    @staticmethod
    def snapshot_fields(s):
        return {**{k:getattr(s.data,k) for k in INTEGRATION_FIELDS},**{k:getattr(s,k) for k in CONTACT_FIELDS}}

    def reset_done(self, ep):
        if self._bank is None:
            raise ValueError("Prepare reset bank before collection")
        mask = ep.done & ~ep.operational_abort
        def reset():
            key, draw = jax.vmap(jax.random.split,out_axes=1)(ep.key)
            idx = jax.vmap(lambda k:jax.random.randint(k,(),0,len(self._bank["qpos"])))(draw)
            rows = jax.tree.map(lambda x:x[idx],self._bank)
            # Fresh solve uses each lane's actual integration and grip inputs.
            for k in CONTACT_FIELDS:
                rows[k] = lanes(mask,rows[k],getattr(ep.dynamics,k))
            fresh = self._restore_jit(ep.dynamics.data,rows,mask,key)
            return Episode(fresh.dynamics,*jax.tree.map(lambda a,b:lanes(mask,a,b),fresh[1:],ep[1:]))
        return jax.lax.cond(mask.any(),reset,lambda:ep)

    def _calm(self,d):
        return ((jp.linalg.norm(d.qvel[:,:3],axis=1)<=.02) & (jp.linalg.norm(d.qvel[:,3:6],axis=1)<=.05)
                & (jp.abs(d.qvel[:,self.vadr]).max(1)<=.10))

    def _step(self, ep, action):
        if action.shape!=(self.n,ACTION_SIZE):
            raise ValueError("Independent action must have shape (worlds,56)")
        ok = jp.isfinite(action).all(1) & (jp.abs(action)<=1.).all(1)
        reject = ~ep.done & ~ok
        ep = ep._replace(done=ep.done|reject,operational_abort=ep.operational_abort|reject,
                         reward=jp.zeros_like(ep.reward),elapsed=jp.zeros_like(ep.elapsed))
        action = jp.where(ok[:,None],action,0.)

        def tick(i, cur):
            active = ~cur.done
            old, t, p = cur.dynamics, cur.task, cur.episode_metrics
            d = old.data
            ctrl = motor_command(d.qpos[:,self.qadr],d.qvel[:,self.vadr],action,self.ranges,self.kp,self.kd,
                                 self.gear,self.owner.lower,self.owner.upper)
            new,r = self.owner._step_impl(old,ctrl,jp.where(active[:,None],action[:,54:],0.),self.hands,"continuous")
            dest_ok = (t.separated_ticks>=self.clear_required) & (self.family=="connected")
            reason,load,gap,m,slip,lf,_,hand = self._frames(new,r,~t.separated,dest_ok)
            impact, has_load, closing, reg = landing_checks(jp,tuple(e.tread_kinematics for e in (r.applied,r.endpoint,r.current)),
                                                            1,self.dest,self.rot,t.destination_loaded,dest_ok)
            clear = ((load[:,:,0]==0.) & (m[:,:,0]==0) & (gap[:,:,0]>CLEAR)).all(0)
            below = (load[:,:,0]<GATE*t.full_reference_n).all(0)
            seated_low = below & (m[:,:,0]>0).all(0)
            armed = t.unload_ticks>=self.unload_required
            # Once unloaded, permit the foot to traverse the no-manifold gap before CLEAR.
            unload = jp.where(seated_low | (armed & below),jp.minimum(t.unload_ticks+1,self.unload_required),0)
            reason = jp.where((reason==0) & ((clear & ~armed & ~t.separated) | (t.separated & ~clear)),5,reason)
            reason = jp.where((reason==0)&impact,7,reason)
            abort = new.bad | ~jp.isfinite(new.data.time) | (jp.abs(new.data.time-d.time-self.dt)>2e-6)
            clean = (reason==0)&~abort
            separated = t.separated | (armed & clear & clean)
            sep_ticks = jp.where(separated & clear & clean,t.separated_ticks+1,0)
            departed = sep_ticks>=self.clear_required
            just_departed = departed & (t.separated_ticks<self.clear_required)
            dest_load = load[:,:,1].min(0)
            functional = reg & jp.stack([e.foot_support[:,1,self.destination] for e in (r.applied,r.endpoint,r.current)]).all(0)
            stable = jp.where(clean & dest_ok & functional & (dest_load>=FUNCTIONAL_BW*self.bw) & self._calm(d)
                              & self._calm(new.data) & (new.violation_s==0.).all(1),t.stable_ticks+1,0)
            success = clean & (stable>=self.stable_required if self.family=="connected" else departed)
            terminated = success | (reason!=0)
            ticks = cur.ticks+1
            center = r.current.tread_kinematics.sole_center
            err = jp.linalg.norm(center-self.dest,axis=1)
            reg_error = jp.linalg.norm(((center-self.dest)@self.rot)[:,:2],axis=1)
            u = jp.clip(1.-load[:,:,0].max(0)/t.initial_source_n,0.,1.)
            a = jp.where(departed & dest_ok,jp.clip(1.-err/.15,0.,1.),0.)
            f = jp.where(dest_ok & functional,jp.clip(dest_load/(FUNCTIONAL_BW*self.bw),0.,1.),0.)
            torque = new.data.ctrl*self.gear
            work = jp.abs(torque*d.qvel[:,self.vadr]).sum(1)*self.dt
            effort = jp.abs(torque).sum(1)*self.dt
            variation = jp.where(i==0,jp.square(action-cur.previous_action).mean(1),0.)
            fatigue = jp.maximum(old.stamina-new.stamina,0.).sum(1)
            reward = (.15*jp.maximum(u-t.best_unload,0.)+.25*just_departed+.20*jp.maximum(a-t.best_approach,0.)
                      +.20*jp.maximum(f-t.best_function,0.)+3.*success)
            reward = jp.where(clean,reward,0.) - (2.*(reason!=0)+.04*self.dt+.001*work+.00002*effort+.002*variation+.1*fatigue)
            t = t._replace(unload_ticks=unload,separated_ticks=sep_ticks,separated=separated,destination_loaded=has_load,
                           stable_ticks=stable,best_unload=jp.maximum(t.best_unload,u),best_approach=jp.maximum(t.best_approach,a),
                           best_function=jp.maximum(t.best_function,f))
            p = jp.column_stack((load[:,:,0].max(0),gap[:,:,0].min(0),m[:,:,0].max(0),dest_load,
                jp.maximum(p[:,4],slip.max(0)),lf.min(0),jp.maximum(p[:,6],hand.max(0)),p[:,7]+work,p[:,8]+effort,
                p[:,9]+variation,p[:,10]+fatigue,jp.maximum(p[:,11],jp.linalg.norm(center-t.start_center,axis=1)),separated,
                jp.maximum(sep_ticks-1,0)*self.dt,jp.maximum(stable-1,0)*self.dt,jp.maximum(p[:,15],closing),reg_error))
            obs = self.observe(new,r.current,action,t)
            abort |= ~jp.isfinite(obs).all(1)
            keep = {k:lanes(active,getattr(new.data,k),getattr(d,k)) for k in INTEGRATION_FIELDS}
            dyn = State(new.data.replace(**keep),*(lanes(active,getattr(new,k),getattr(old,k)) for k in CONTACT_FIELDS))
            nxt = Episode(dyn,obs,action,ticks,cur.reward+reward,cur.elapsed+self.dt,
                          terminated|abort|(ticks>=self.max_ticks),terminated,success,reason,abort,p,cur.key,t)
            return Episode(dyn,*jax.tree.map(lambda a,b:lanes(active,a,b),nxt[1:],cur[1:]))

        with jax.default_matmul_precision("highest"):
            return jax.lax.fori_loop(0,self.substeps,
                lambda i,s:jax.lax.cond(s.done.all(),lambda:s,lambda:tick(i,s)),ep)

    def trace_fields(self, ep):
        return dict(qpos=ep.dynamics.data.qpos,qvel=ep.dynamics.data.qvel,ctrl=ep.dynamics.data.ctrl,
                    time=ep.dynamics.data.time,action=ep.previous_action,episode_metrics=ep.episode_metrics)
