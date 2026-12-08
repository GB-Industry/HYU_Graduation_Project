"""Measured Toe-v1 source unloading and separation on a single Warp owner."""
from __future__ import annotations

import hashlib
import json
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np

from .c_landing_env import CLandingEnv, LF, RF
from .c_transfer_env import CTransferEnv
from .contact_curriculum import INTEGRATION_FIELDS
from .gpu_fast_rollout import _mask_integration_fields
from .unified_learning_env import Episode, _lanes

FAMILIES = ("release_ready", "release_light", "release_moderate", "release_loaded")
BANKS = ("train", "development", "final")
GATE = .20
CLEAR = .0002


def blend(x):
    u = jp.clip(x, 0., 1.)
    return u*u*(3.-2.*u)


def gates(load, reference, gap, manifolds, clean):
    """All three solves must agree; zero load alone cannot be departure."""
    below = (load < GATE*reference).all(0)
    seated = ((gap <= CLEAR) | (manifolds > 0)).all(0)
    clear = ((gap > CLEAR) & (manifolds == 0) & (load == 0.)).all(0)
    return clean & below & seated, clean & clear


class ReleaseTask(NamedTuple):
    key: object
    case: object
    f0: object
    initial_load: object
    initial_press: object
    initial_relief: object
    lf_point_local: object
    start: object
    progress: object
    lift: object
    phase: object
    unload_ticks: object
    separated: object
    best_unload: object


class ReleaseEpisode(NamedTuple):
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
    task: ReleaseTask


assert ReleaseEpisode._fields == (*Episode._fields, "task")


class CReleaseEnv(CLandingEnv):
    action_size = active_actions = 31
    metric_names = ("case", "longest_task_window_s", "full_reference_n", "initial_source_n", "source_normal_n",
                    "minimum_clean_source_n", "source_gap_m", "source_manifolds", "peak_foot_slip_mps", "retained_lf_n",
                    "phase", "source_separated", "absolute_work_j", "peak_limb_m", "reward_unload", "reward_separation",
                    "reward_success", "reward_cost", "reward_failure", "terminal_dwell_s", "fatigue_loss",
                    "destination_normal_n", "destination_gap_m", "terminal_hand_demand_n")
    _balanced_press = CTransferEnv._balanced_press

    def __init__(self, fixture, nworld, *, family="release_ready", eval_bank="train", seed=0):
        if family not in FAMILIES or eval_bank not in BANKS:
            raise ValueError("Unknown release family or bank")
        cm = fixture.cm
        super().__init__(cm,nworld,_release_fixture=fixture)
        self.fixture, self.family, self.bank_name, self.episode_seed = fixture,family,eval_bank,seed
        self.source, self.destination = int(cm.source[RF]), int(cm.destinations[RF])
        self.target_id = self.source
        self.src_id = int(cm.hold_ids.index("right_foot"))
        self.targets = cm.source.copy()
        self.origin = jp.asarray(fixture.source_frame.position)
        self.seat = jp.asarray(fixture.source_goal_world_m)-.0015*self.rot[:,2]
        self.owner.landing_pair = None
        self.owner.release_pairs = RF,jp.array([self.source,self.destination])
        self.owner.free_limb_geoms = jp.asarray(np.flatnonzero(np.isin(cm.native.geom_bodyid,
            [cm.native.body(k).id for k in ("right_thigh","right_shin","right_foot")])))
        self.support_ancestors = self.owner.ancestors[cm.limb_bodies]
        self.support_cols = np.r_[np.arange(6),self.vadr]
        self.contact_normals = jp.asarray(cm.foot_normals[self.targets[2:]])
        self.lf_geom = int(cm.limb_geoms[LF])
        self.target_geom = cm.native.geom(int(cm.hold_geoms[self.source])).name
        self.permitted = jp.asarray(np.eye(len(cm.hold_ids),dtype=bool)[self.targets])
        self.observation_size += 9
        self.horizon_steps = 62
        self.max_ticks = self.horizon_steps*self.substeps
        self.bw = float(cm.native.body_subtreemass[self.root_body]*np.linalg.norm(cm.native.opt.gravity))
        self.action_map = jp.eye(31)
        self.positive_action = jp.zeros(31)
        b, f = BANKS.index(eval_bank), FAMILIES.index(family)
        self.case_ids = np.arange(400+6*f+2*b,402+6*f+2*b,dtype=np.int32)
        self.keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed),i))(jp.arange(nworld))
        self.prepare_press = np.asarray(((12.,15.),(26.,32.),(48.,57.),(88.,95.))[f],np.float32)+b
        self.full_press = 94.
        self._bank = None
        self._restore_jit = jax.jit(self._restore)
        self._connected_jit = jax.jit(lambda s,a: self._step(s,a,connect=True))
        physics = {k:v for k,v in self.owner.contract.items() if k not in ("worlds","pools","contract_sha256")}
        self.contracts["environment"].update(goal="rf_source_release",contact=hashlib.sha256(json.dumps(physics,sort_keys=True).encode()).hexdigest(),
            duration_s=6.2,controller="measured_unload_clearance_v1", unload_fraction=GATE, unload_dwell_s=.10, separated_dwell_s=.20,
            source=self.source,destination=self.destination,curriculum=dict(family=family,bank=eval_bank,press_n=self.prepare_press.tolist()))
        self.contracts["action"].update(id="c_toe_source_release_action_v1",size=31,active=31,
            coordinates=[*self.names,"left_grip","right_grip","unload_depth_bias","release_rate"],descent_coordinate=30)
        self.contracts["observation"].update(id="c_toe_source_release_obs_v1",size=self.observation_size)

    def _lf_local(self,d,e):
        return ((e.contacts.point_world[:,LF,self.targets[LF]]-d.geom_xpos[:,self.lf_geom])[:,None,:]@d.geom_xmat[:,self.lf_geom])[:,0]

    def _frames(self, s, r, source_ok, dest_ok):
        raw, gaps, manifolds, slip, lf, dist, hand, danger = [],[],[],[],[],[],[],[]
        valid = jp.ones(self.n,bool)
        allowed = jp.broadcast_to(self.permitted,(self.n,*self.permitted.shape))
        allowed = allowed.at[:,RF,self.source].set(source_ok).at[:,RF,self.destination].set(dest_ok)
        for e in (r.applied,r.endpoint,r.current):
            x = e.landing
            m = e.manifold_count[:,RF,jp.array([self.source,self.destination])]
            valid &= ((e.hand_hold==self.targets[:2])&e.grip_valid).all(1)&e.foot_support[:,0,self.targets[LF]]
            outside = e.loaded_other|((jp.linalg.norm(e.collision_world,axis=-1)>1e-6)&~allowed).any((1,2))
            outside |= (x[:,8]>0.)|((m[:,0]>0)&~source_ok)|((m[:,1]>0)&~dest_ok)
            danger.append(outside|(x[:,4:6]>0.).any(1)|e.bad)
            raw.append(x[:,:2]); gaps.append(x[:,2:4]); manifolds.append(m)
            slip.append(jp.maximum(x[:,6:8].max(1),e.contacts.slip_mps[:,LF,self.targets[LF]]))
            lf.append(e.contacts.normal_N[:,LF,self.targets[LF]])
            dist.append(x[:,9:11]); hand.append(jp.linalg.norm(e.load_world,axis=-1).max(1))
        q = s.data.qpos[:,self.qadr]
        rom = ((q<self.ranges[:,0]-1e-6)|(q>self.ranges[:,1]+1e-6)).any(1)
        valid &= (s.data.qfrc_applied==0.).all(1)&(s.data.xfrc_applied==0.).all((1,2))
        valid &= (s.data.qfrc_actuator[:,:6]==0.).all(1)
        reason = jp.where(jp.stack(danger).any(0),2,jp.where(rom,3,jp.where(~valid,1,0)))
        return (reason, *(jp.stack(x) for x in (raw,gaps,manifolds,slip,lf,dist,hand)))

    def _prep(self, cold, press_goal):
        z = jp.zeros(self.n)
        ref = jp.broadcast_to(self.base,(self.n,27))
        i0 = jp.zeros(self.n,jp.int32)
        hands = jp.broadcast_to(jp.asarray(self.targets[:2]),(self.n,2))
        def tick(i, carry):
            s,ref,rate,e,fail,quiet,total,count = carry
            time = i*self.dt
            start = jp.asarray(self.fixture.hover_world_m)
            pos = jp.broadcast_to(start+blend((time-1.8)/1.2)*(self.seat-start),(self.n,3))
            press = press_goal*blend((time-3.)/.8)
            t = ReleaseTask(None,None,None,None,None,None,self._lf_local(s.data,e),None,None,None,None,None,None,None)
            corr = jax.lax.cond((press>0.).any(),lambda:self._balanced_press(s.data,t,press),lambda:jp.zeros_like(ref))
            ff = self.prior+blend(time/.5)*(self.ff-self.prior)
            nref,nrate,invalid,ctrl = self._pose_controller(s.data,ref,rate,pos,z,jp.zeros_like(ref),ff+corr)
            ctrl = jp.where(i==0,jp.clip(self.prior/self.gear,self.lo,self.hi),ctrl)
            new,r = self.owner._step_impl(s,ctrl,jp.full((self.n,2),i==0,jp.int32),hands,"hybrid")
            reason,loads,gaps,m,slip,lf,vel,hand = self._frames(new,r,jp.full(self.n,time>=1.8),jp.zeros(self.n,bool))
            reason = jp.where(new.bad|invalid,4,reason)
            calm = (reason==0)&self._calm(s.data)&self._calm(new.data)&(vel[:,:,2].max(0)<=.005)
            seated = (m[:,:,0]>0).all(0)&(loads[:,:,0]>1.).all(0)
            credit = calm & seated & (time>=4.)
            fail = jp.where((fail==0)&(reason!=0),16*(i+1)+reason,fail)
            return new,nref,nrate,r.current,fail,jp.where(credit,quiet+1,0),total+jp.where(credit,loads[:,:,0].mean(0),0.),count+credit
        epoch = self.owner.measure(cold.data,cold.active_eq,cold.data.qvel)
        return jax.lax.fori_loop(0,round(4.24/self.dt),tick,(cold,ref,jp.zeros_like(ref),epoch,i0,i0,z,i0))

    def _observations(self,s,e,ref,rate,i,stable,t):
        x=e.landing
        return jp.concatenate((self._observe(s,e,ref,rate,i,stable,x[:,2],t.progress),
            jp.column_stack((x[:,0]/self.bw,t.f0/self.bw,t.initial_load/self.bw,x[:,2]*10.,
            t.unload_ticks*self.dt,t.phase/4.,t.lift,x[:,6]*100.,x[:,10]))),1)

    def _restore(self,s,old,idx,key,mask):
        fields,contact,ref,rate,f0,press = jax.tree.map(lambda x:x[idx],self._bank)
        data = s.data.replace(**{k:_lanes(mask,v,getattr(s.data,k)) for k,v in fields.items()})
        contact = tuple(_lanes(mask,a,b) for a,b in zip(contact,s[1:],strict=True))
        data = self.owner.forward(data.replace(eq_active=self.owner._flags(contact[1])),contact[0])
        s = type(s)(data,*contact)
        e = self.owner.measure(data,s.active_eq,data.qvel)
        load = e.landing[:,0]
        b,z,i = jp.zeros(self.n,bool),jp.zeros(self.n),jp.zeros(self.n,jp.int32)
        ok = ((e.hand_hold==self.targets[:2])&e.grip_valid).all(1)&e.foot_support[:,0,self.targets[LF]]
        ok &= (load>1.)&(e.manifold_count[:,RF,self.source]>0)&~e.loaded_other&~e.bad
        bad = s.bad|e.bad|(mask&~ok)
        s=s._replace(bad=bad)
        t = ReleaseTask(key,jp.asarray(self.case_ids)[idx],f0,load,press,z,self._lf_local(data,e),self._sole(data)[0],z,z,i,i,b,z)
        p = jp.zeros((self.n,len(self.metric_names))).at[:,0].set(t.case).at[:,2].set(f0).at[:,3:6].set(jp.broadcast_to(load[:,None],(self.n,3)))
        p = p.at[:,6].set(e.landing[:,2]).at[:,7].set(e.manifold_count[:,RF,self.source]).at[:,9].set(e.contacts.normal_N[:,LF,self.targets[LF]])
        fresh = ReleaseEpisode(s,ref,rate,ref,self._observations(s,e,ref,rate,i,i,t),i,i,p,z,z,b,b,i,bad,b,t)
        if old is None:
            return fresh
        values = jax.tree.map(lambda a,b:_lanes(mask,a,b),fresh[1:],old[1:])
        result = ReleaseEpisode(s,*values)
        return result._replace(done=result.done|bad,operational_abort=result.operational_abort|bad)

    def initial(self):
        if self._initial is None:
            probe=CReleaseEnv(self.fixture,3,family=self.family,eval_bank=self.bank_name)
            with jax.default_matmul_precision("highest"):
                pressure = jp.asarray(np.r_[self.prepare_press,self.full_press],jp.float32)
                s,ref,rate,e,failed,quiet,total,count = jax.jit(probe._prep)(probe.owner.reset(probe.seed.qpos),pressure)
                load = np.asarray(total/jp.maximum(count,1))
                if bool((failed!=0).any()) or bool((quiet<round(.20/self.dt)).any()) or load[-1] < 60.:
                    raise ValueError(f"Release admission rejected: tick={np.asarray(failed)//16} reason={np.asarray(failed)%16} quiet={np.asarray(quiet)} mean_load={load}")
                self._bank = ({k:getattr(s.data,k)[:2] for k in INTEGRATION_FIELDS},tuple(x[:2] for x in s[1:]),
                    ref[:2],rate[:2],jp.full((2,),load[-1]),pressure[:2])
                idx = (jp.arange(self.n)+self.episode_seed%2)%2
                self._initial = self._restore_jit(self.owner.reset(self.seed.qpos),None,idx,self.keys,jp.ones(self.n,bool))
            self.curriculum_report=dict(bank=self.bank_name,layout=self.cm.layout.name,family=self.family,distribution="fixed",
                model_sha256=self.cm.model_sha256,
                initial_lane_cases=np.asarray(self._initial.task.case).tolist(),fully_loaded_reference_n=float(load[-1]),
                cases=[dict(case_id=int(id_),family=self.family,split=self.bank_name,layout=self.cm.layout.name,
                            prep_press_n=float(pr),measured_start_load_n=float(val),admitted=True)
                       for id_,pr,val in zip(self.case_ids,self.prepare_press,load[:2],strict=True)])
            self.contracts["GPU_source_preparation_intervals"]=3*round(4.24/self.dt)
        return self._initial

    def reset_done(self,ep):
        mask=ep.done&~ep.operational_abort
        def reset():
            key, draw = jax.vmap(lambda k:jax.random.split(k),out_axes=1)(ep.task.key)
            idx=jax.vmap(lambda k:jax.random.randint(k,(),0,2))(draw)
            return self._restore_jit(ep.dynamics,ep,idx,key,mask)
        return jax.lax.cond(mask.any(),reset,lambda:ep)

    def _step(self,ep,action,*,connect=False):
        if action.shape!=(self.n,31):
            raise ValueError("Release actions must have shape (worlds, 31)")
        with jax.default_matmul_precision("highest"):
            good=jp.isfinite(action).all(1)&(jp.abs(action)<=1.).all(1)
            reject=~good&~ep.done
            action=jp.where(good[:,None],action,0.)
            z=jp.zeros(self.n)
            ep=ep._replace(reward=z,elapsed=z,done=ep.done|reject,operational_abort=ep.operational_abort|reject)
            trim=action[:,:27]*self.span
            speed=1.+jp.where(action[:,30]<=0.,action[:,30],.3*action[:,30])
            hands=jp.broadcast_to(jp.asarray(self.targets[:2]),(self.n,2))
            normal=self.rot[:,2]
            raised=self.seat+.010*normal
            above=jp.asarray(self.fixture.destination_goal_world_m)+.016*normal
            crossing=raised+.045*normal
            dest=jp.asarray(self.fixture.destination_goal_world_m)-.0015*normal

            def tick(_,cur):
                def live():
                    old,t,p,freeze=cur.dynamics,cur.task,cur.episode_metrics,cur.done
                    phase=t.phase
                    prog=jp.minimum(t.progress+speed*self.dt/.85,1.)
                    lift=jp.minimum(t.lift+speed*self.dt/jp.where(phase==1,.48,jp.where(phase==2,1.65,3.05)),1.)
                    relief=.0012*blend(prog)*(1.+.25*action[:,29])
                    low=self.seat+relief[:,None]*normal
                    pos=jp.where((phase==0)[:,None],low,low+blend(lift)[:,None]*(raised-low))
                    if connect:
                        high_goal=above+.018*normal
                        cross=raised+blend(lift/.30)[:,None]*(crossing-raised)
                        cross+=blend((lift-.30)/.50)[:,None]*(high_goal-crossing)
                        cross+=blend((lift-.80)/.20)[:,None]*(above-high_goal)
                        pos=jp.where((phase==2)[:,None],cross,pos)
                        pos=jp.where((phase>=3)[:,None],above+blend(lift)[:,None]*(dest-above),pos)
                    press=t.initial_press*(1.-blend(prog))*(phase==0)
                    if connect:
                        press=jp.where(phase>=3,108.*blend((lift-.75)/.25),press)
                    corr=jax.lax.cond((press>0.).any(),lambda:self._balanced_press(old.data,t,press),lambda:jp.zeros_like(trim))
                    ref,rate,invalid,ctrl=self._pose_controller(old.data,cur.reference,cur.rate,pos,z,trim,self.ff+corr)
                    new,r=self.owner._step_impl(old,ctrl,jp.where(freeze[:,None],0.,action[:,27:29]),hands,"continuous")
                    reason,load,gap,man,slip,lf,vel,hand=self._frames(new,r,(phase==0)|((phase==1)&~t.separated),phase>=3)
                    clean=(reason==0)&~new.bad&~invalid
                    low_tick,clear=gates(load[:,:,0],t.f0,gap[:,:,0],man[:,:,0],clean)
                    early=(phase==0)&~((gap[:,:,0]<=CLEAR)|(man[:,:,0]>0)).all(0)
                    reload=(phase==1)&(load[:,:,0].max(0)>=GATE*t.f0)
                    reason=jp.where(invalid,3,jp.where((reason==0)&(early|reload),5,reason))
                    first_touch=(phase==3)&(man[:,:,1]>0).any(0)&(p[:,21]==0.)
                    reason=jp.where((reason==0)&first_touch&((vel[:,:,1].max(0)>.010)|(slip.max(0)>.010)),7,reason)
                    clean=(reason==0)&~new.bad
                    u=jp.where(low_tick&(phase==0),t.unload_ticks+1,0)
                    released=(phase==0)&(u>=round(.10/self.dt)+1)&(speed>0.)
                    reason=jp.where((reason==0)&t.separated&~clear,5,reason)
                    clean=(reason==0)&~new.bad
                    separated=t.separated|((phase==1)&clear)
                    stable=jp.where(clear&(phase==1),cur.stable_ticks+1,0)
                    qualify=stable>=round(.20/self.dt)+1
                    if connect:
                        destination_ok=clean&(phase==3)&(load[:,:,1].min(0)>=.12*self.bw)&self._calm(old.data)&self._calm(new.data)
                        center,sole=self._sole(new.data)
                        lateral=jp.linalg.norm(((center-dest)@self.rot)[:,:2],axis=1)
                        angle=2.*jp.arcsin(jp.clip(jp.linalg.norm(sole-self.rot,axis=(1,2))/jp.sqrt(8.),0.,1.))
                        destination_ok &= (lateral<=.003)&(angle<=np.deg2rad(2.))
                        stable=jp.where(phase==3,jp.where(destination_ok,cur.stable_ticks+1,0),stable)
                        success=(phase==3)&(stable>=self.stable_count)
                    else:
                        success=qualify
                    lift_done=lift>=1.
                    change = released | (connect & ((qualify&(phase==1)&lift_done)|((phase==2)&lift_done)))
                    new_phase=jp.where(change,phase+1,phase)
                    ticks=cur.ticks+1
                    work=jp.abs(ctrl*self.gear*old.data.qvel[:,self.vadr]).sum(1)*self.dt
                    raw=load[:,:,0].max(0)
                    quality=jp.clip((t.initial_load-raw)/jp.maximum(t.initial_load,1.),0.,1.)
                    terms=jp.stack((.43*jp.maximum(quality-t.best_unload,0.),.25*(separated&~t.separated),
                        success.astype(work.dtype),-.0007*work-.022*self.dt,z),1)
                    terms=jp.where(clean[:,None],terms,jp.zeros_like(terms).at[:,-1].set(-.8))
                    dwell=jp.maximum(stable-1,0)*self.dt
                    p=p.at[:,1].max(dwell).at[:,4].set(raw).at[:,5].min(jp.where(clean,raw,p[:,5]))
                    p=p.at[:,6].set(gap[:,:,0].min(0)).at[:,7].set(man[:,:,0].max(0)).at[:,8].max(slip.max(0)).at[:,9].set(lf.min(0))
                    p=p.at[:,10].set(new_phase).at[:,11].set(separated).at[:,12].add(work).at[:,13].max(jp.linalg.norm(self._sole(new.data)[0]-t.start,axis=1))
                    p=p.at[:,14:19].add(terms).at[:,19].set(dwell).at[:,20].add((old.stamina-new.stamina).sum(1))
                    p=p.at[:,21].set(load[:,:,1].min(0)).at[:,22].set(gap[:,:,1].min(0)).at[:,23].set(hand.max(0))
                    t=t._replace(progress=prog,lift=jp.where(change,0.,jp.where(phase==0,0.,lift)),phase=new_phase,
                                 unload_ticks=u,separated=separated,best_unload=jp.maximum(t.best_unload,quality))
                    obs=self._observations(new,r.current,ref,rate,ticks,stable,t)
                    dyn=new._replace(data=_mask_integration_fields(new.data,old.data,freeze),
                          **{k:_lanes(~freeze,getattr(new,k),getattr(old,k)) for k in new._fields[1:]})
                    terminal=success|(reason!=0)
                    nxt=ReleaseEpisode(dyn,ref,rate,cur.joints_at_reset,obs,ticks,stable,p,cur.reward+terms.sum(1),cur.elapsed+self.dt,
                          terminal|new.bad|(ticks>=self.max_ticks),success,reason,new.bad,terminal,t)
                    return ReleaseEpisode(dyn,*jax.tree.map(lambda a,b:_lanes(~freeze,a,b),nxt[1:],cur[1:]))
                return jax.lax.cond(cur.done.all(),lambda:cur,live)
            return jax.lax.fori_loop(0,self.substeps,tick,ep)

    def trace_fields(self,s):
        p,i=s.episode_metrics,self.force_start
        return dict(force_world_N=s.obs[:,i:i+12].reshape(self.n,4,3)*850.,foot_normal_N=p[:,[9,4]],
                    peak_support_slip_mps=p[:,8],phase=s.task.phase,source_load_n=p[:,4],source_gap_m=p[:,6],
                    destination_normal_N=p[:,21],stable_s=p[:,19],case=s.task.case)

    def step_connected(self, ep, action):
        """Attempt release through destination loading on this exact owner."""
        return self._connected_jit(ep,action)

    def bind_live_hover(self, *args, **kwargs):
        raise ValueError("Release requires an admitted loaded source, not a detached hover")

    def live_outcome(self, ep):
        """Return the actual endpoint without a reset or a simulated handoff."""
        if not bool(ep.done.all()):
            raise ValueError("Release still active")
        p = ep.episode_metrics
        return dict(dynamics=ep.dynamics, reference=ep.reference, rate=ep.rate,
                    source_hold=self.source, destination_hold=self.destination, moving_limb="RIGHT_FOOT",
                    success=ep.success, failure=ep.failure, operational_abort=ep.operational_abort,
                    source_separated=ep.task.separated, duration_s=ep.ticks*self.dt,
                    source_normal_n=p[:,4], source_gap_m=p[:,6], retained_lf_normal_n=p[:,9],
                    work_j=p[:,12], stable_s=p[:,19], fatigue_loss=p[:,20], destination_normal_n=p[:,21])
