"""Connected RF transfer on one owner, with independent body and swing commands."""
from __future__ import annotations

from copy import copy

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from .c_landing_env import LF, RF, sole_orientation_error
from .c_release_env import BANKS, CLEAR, GATE, CReleaseEnv, ReleaseEpisode, ReleaseTask, blend, gates
from .contact_curriculum import INTEGRATION_FIELDS
from .gpu_env import motor_reference
from .gpu_fast_rollout import _mask_integration_fields
from .gpu_support import point_jacobians
from .unified_learning_env import _lanes


FAMILIES = ("connected", "connected_mixed", "improved_release")
REGISTRATION = (-.002, -.007, 0.)
TIMES = (1.0, .90, 1.40, 1.60, .75)


def damped_delta(jac, error, damping):
    jt = jac.swapaxes(-1, -2)
    return (jt @ jp.linalg.solve(jac @ jt + damping*jp.eye(jac.shape[-2]), error[...,None]))[...,0]


class CConnectedEnv(CReleaseEnv):
    core_acceptance = False
    action_size = active_actions = 40
    metric_names = (*CReleaseEnv.metric_names, "lf_wall_gap_m", "min_lf_wall_gap_m", "min_cross_destination_gap_m",
        "destination_dwell_s", "retained_ankle_excursion_rad", "peak_com_m", "peak_pelvis_rotation_rad",
        "first_touch_speed_mps", "peak_destination_n", "separated_dwell_s", "reward_destination", "phase_resets")

    def __init__(self, fixture, nworld, *, family="connected", eval_bank="train", seed=0,
                 clearance_control=True, ankle_prior=1.6, unload_relief=.0020):
        if family not in FAMILIES or fixture.cm.layout.name != "c_connected_high_step":
            raise ValueError("Connected carrier requires a compiled backed-wall fixture")
        super().__init__(fixture,nworld,family="release_loaded",eval_bank=eval_bank,seed=seed)
        self.family=family
        self.reverse_roles=False
        self.clearance_control=bool(clearance_control)
        self.ankle_prior=float(ankle_prior)
        self.unload_relief=float(unload_relief)
        self.horizon_steps=83
        self.max_ticks=self.horizon_steps*self.substeps
        self.stable_count=round(1./self.dt)+1
        self.action_map=jp.eye(40)
        self.positive_action=jp.zeros(40)
        self.observation_size+=13
        self.normal=self.rot[:,2]
        self.reg=jp.asarray(REGISTRATION)@self.rot.T
        self.dest=jp.asarray(fixture.destination_goal_world_m)+self.reg-.0015*self.normal
        # Loaded hinge impedance has a measured steady tangential offset on
        # this plant. Compensate the command, not the actual registration gate.
        self.landing_aim=self.dest+jp.asarray([-.0027,-.0068,0.])@self.rot.T
        self.above=self.landing_aim+.0135*self.normal
        self.high=self.seat+.0415*self.normal
        self.lf_ankle=self.names.index("left_ankle_pitch")
        m=self.cm.native
        cold=mujoco.MjData(m)
        cold.qpos[:]=self.seed.qpos
        mujoco.mj_kinematics(m,cold)
        mujoco.mj_comPos(m,cold)
        self.cold_com=jp.asarray(cold.subtree_com[self.root_body])
        wall=m.geom("resting_wall_geom")
        self.wall_y=float(cold.geom_xpos[wall.id,1]-wall.size[1])
        self.lf_vertices=jp.asarray(self.cm.foot_vertices_normalized[0]*m.geom_size[self.lf_geom])
        self.lf_body=int(self.cm.limb_bodies[LF])
        b=BANKS.index(eval_bank)
        self.prepare_press=np.asarray((88.5,91.) if family!="connected_mixed" else (52.,89.5),np.float32)+b*.5
        self.case_ids=np.arange(500+20*FAMILIES.index(family)+2*b,502+20*FAMILIES.index(family)+2*b,dtype=np.int32)
        self.contracts["action"].update(id="c_contact_aware_transfer_action_v1",size=40,active=40,
            coordinates=[*self.contracts["action"]["coordinates"],"swing_lateral","swing_tangent","swing_lift",
                         "pelvis_lateral","pelvis_wall_normal","pelvis_elevation","pelvis_roll","pelvis_pitch","lf_clearance_bias"])
        self.contracts["observation"].update(id="c_contact_aware_transfer_obs_v1",size=self.observation_size)
        self.contracts["environment"].update(goal="connected_rf_transfer_v1",duration_s=8.3,
            controller="bounded_contact_aware_v1",connected=family!="improved_release",destination_functional_bw=.12,
            destination_dwell_s=1.,wall_face_m=self.wall_y,ankle_prior_nm=self.ankle_prior,unload_relief_m=self.unload_relief,
            clearance_control=self.clearance_control,curriculum=dict(bank=eval_bank,family=family,press_n=self.prepare_press.tolist()))

    def _lf_wall_gap(self,d):
        y=d.geom_xpos[:,self.lf_geom,1,None]+d.geom_xmat[:,self.lf_geom,1,:]@self.lf_vertices.T
        return self.wall_y-y.max(1)

    def _ordered_epoch(self, e):
        if not self.reverse_roles:
            return e
        return e._replace(landing=e.landing[:,[1,0,3,2,5,4,7,6,8,10,9,11]])

    def _frames(self, s, r, source_ok, dest_ok):
        if self.reverse_roles:
            r=r._replace(applied=self._ordered_epoch(r.applied),endpoint=self._ordered_epoch(r.endpoint),
                         current=self._ordered_epoch(r.current))
        return super()._frames(s,r,source_ok,dest_ok)

    def _support(self,d,action,t):
        q=d.qpos[:,self.qadr]
        root=d.qpos[:,:3]
        # Use a fixed-foot material point, not a change to the wall or a force input.
        lf_rot=d.geom_xmat[:,self.lf_geom]
        lf=d.geom_xpos[:,self.lf_geom]+(lf_rot@t.lf_point_local[...,None])[...,0]
        foot_j=point_jacobians(self.owner.ancestors[self.lf_body][None,:],d.cdof,lf[:,None],
                              d.subtree_com[:,self.root_body,None])[:,0]
        foot_v=(foot_j@d.qvel[...,None])[...,0]
        gap=self._lf_wall_gap(d)
        setpoint=.010+.004*action[:,39]
        margin=jp.clip((setpoint-gap)*36.+4.*jp.maximum(foot_v[:,1],0.),0.,.95)
        ff=jp.zeros_like(q).at[:,self.lf_ankle].set(self.ankle_prior+margin)
        def adjust():
            points=jp.concatenate((d.site_xpos[:,self.cm.limb_sites[:2]],lf[:,None],root[:,None]),1)
            ancestors=jp.concatenate((self.support_ancestors[:3],self.owner.ancestors[self.root_body,None]),0)
            jac=point_jacobians(ancestors,d.cdof,points,d.subtree_com[:,self.root_body,None])[...,self.support_cols]
            # Retained point motion has higher weight than the virtual pelvis request.
            weights=jp.asarray([2.2,2.2,3.,1.])
            rows=(weights[None,:,None,None]*jac).reshape(self.n,12,33)
            root_j=jp.broadcast_to(.12*jp.eye(2,33,k=3),(self.n,2,33))
            translation=action[:,34:37]*jp.asarray([.023,.015,.018])
            rotation=action[:,37:39]*jp.asarray([.10,.10])
            err=jp.concatenate((jp.zeros((self.n,9)),translation,.12*rotation),1)
            delta=damped_delta(jp.concatenate((rows,root_j),1),err,.003)[:,6:]
            delta=delta.at[:,self.leg].set(0.)
            return jp.clip(delta,-.055,.055)
        trim=jax.lax.cond((jp.abs(action[:,34:39])>1e-5).any(),adjust,lambda:jp.zeros_like(q))
        if not self.clearance_control:
            ff=jp.zeros_like(ff)
        return trim,ff

    def _prep(self,cold,press_goal):
        z=jp.zeros(self.n); iz=jp.zeros(self.n,jp.int32)
        ref=jp.broadcast_to(self.base,(self.n,27))
        hands=jp.broadcast_to(jp.asarray(self.targets[:2]),(self.n,2))
        def tick(i,carry):
            old,ref,rate,e,fail,quiet,total,count=carry
            time=i*self.dt
            pos=jp.broadcast_to(self.fixture.hover_world_m+blend((time-1.6)/1.35)*(self.seat-self.fixture.hover_world_m),(self.n,3))
            press=press_goal*blend((time-2.95)/.75)
            t=ReleaseTask(None,None,None,None,None,None,self._lf_local(old.data,e),None,None,None,None,None,None,None)
            corr=jax.lax.cond((press>0.).any(),lambda:self._balanced_press(old.data,t,press),lambda:jp.zeros_like(ref))
            ankle=self.ankle_prior if self.clearance_control else 0.
            ff=(self.prior+blend(time/.5)*(self.ff-self.prior)+corr).at[:,self.lf_ankle].add(ankle*blend(time-1.6))
            nr,nv,invalid,ctrl=self._pose_controller(old.data,ref,rate,pos,z,jp.zeros_like(ref),ff)
            ctrl=jp.where(i==0,jp.clip(self.prior/self.gear,self.lo,self.hi),ctrl)
            new,r=self.owner._step_impl(old,ctrl,jp.full((self.n,2),i==0,jp.int32),hands,"hybrid")
            reason,loads,_,man,_,_,vel,_=self._frames(new,r,jp.full(self.n,time>=1.6),jp.zeros(self.n,bool))
            reason=jp.where(invalid|new.bad,4,reason)
            credit=(reason==0)&(time>=3.77)&self._calm(old.data)&self._calm(new.data)&(vel[:,:,2].max(0)<=.005)
            credit&=(man[:,:,0]>0).all(0)&(loads[:,:,0]>1.).all(0)
            fail=jp.where((fail==0)&(reason!=0),16*(i+1)+reason,fail)
            return new,nr,nv,r.current,fail,jp.where(credit,quiet+1,0),total+jp.where(credit,loads[:,:,0].mean(0),0.),count+credit
        e=self.owner.measure(cold.data,cold.active_eq,cold.data.qvel)
        return jax.lax.fori_loop(0,round(4.0/self.dt),tick,(cold,ref,jp.zeros_like(ref),e,iz,iz,z,iz))

    def initial(self):
        if self._initial is not None:
            return self._initial
        probe=type(self)(self.fixture,3,family=self.family,eval_bank=self.bank_name,clearance_control=self.clearance_control,
                            ankle_prior=self.ankle_prior,unload_relief=self.unload_relief)
        press=jp.asarray(np.r_[self.prepare_press,94.],jp.float32)
        with jax.default_matmul_precision("highest"):
            s,ref,rate,_,fail,quiet,total,count=jax.jit(probe._prep)(probe.owner.reset(probe.seed.qpos),press)
            load=np.asarray(total/jp.maximum(count,1))
            if bool((fail!=0).any()) or bool((quiet<round(.20/self.dt)).any()) or load[-1]<60.:
                raise ValueError(f"Connected admission failure: ticks={np.asarray(fail)//16} reasons={np.asarray(fail)%16} calm={np.asarray(quiet)} source={load}")
            self._bank=({k:getattr(s.data,k)[:2] for k in INTEGRATION_FIELDS},tuple(x[:2] for x in s[1:]),
                ref[:2],rate[:2],jp.full((2,),load[-1]),press[:2])
            idx=(jp.arange(self.n)+self.episode_seed%2)%2
            self._initial=self._restore_jit(self.owner.reset(self.seed.qpos),None,idx,self.keys,jp.ones(self.n,bool))
        self.curriculum_report=dict(bank=self.bank_name,layout=self.cm.layout.name,family=self.family,distribution="fixed",
            model_sha256=self.cm.model_sha256,initial_lane_cases=np.asarray(self._initial.task.case).tolist(),fully_loaded_reference_n=float(load[-1]),
            cases=[dict(case_id=int(i),family=self.family,split=self.bank_name,layout=self.cm.layout.name,
                goal_id=self.cm.hold_ids[self.destination],moving_limb="RIGHT_FOOT",prep_press_n=float(p),
                measured_start_load_n=float(v),admitted=True) for i,p,v in zip(self.case_ids,self.prepare_press,load[:2],strict=True)])
        self.contracts["GPU_source_preparation_intervals"]=3*round(4./self.dt)
        return self._initial

    def _restore(self,s,old,idx,key,mask):
        ep=super()._restore(s,old,idx,key,mask)
        gap=self._lf_wall_gap(ep.dynamics.data)
        p=ep.episode_metrics
        p=p.at[:,24].set(jp.where(mask,gap,p[:,24])).at[:,25].set(jp.where(mask,gap,p[:,25]))
        p=p.at[:,26].set(jp.where(mask,p[:,22]+1.,p[:,26]))
        return ep._replace(episode_metrics=p)

    def _observations(self,s,e,ref,rate,i,stable,t):
        e=self._ordered_epoch(e)
        d=s.data
        p,sole=self._sole(d)
        dest=(self.dest-p)@self.rot
        lf=d.geom_xmat[:,self.lf_geom,:,2]
        wall_gap=self._lf_wall_gap(d)
        loads=e.contacts.normal_N[:,LF,self.targets[LF]]
        return jp.concatenate((super()._observations(s,e,ref,rate,i,stable,t), dest*10.,
            sole_orientation_error(sole,self.rot),lf,jp.column_stack((wall_gap*10.,loads/self.bw,
            e.landing[:,1]/self.bw,e.landing[:,3]*10.))),1)

    def _step(self,ep,action,*,connect=True,capture=None,capture_state=None):
        """Advance one decision; an opt-in tap may carry state across live physics ticks."""
        if action.shape!=(self.n,40):
            raise ValueError("Connected actions must have shape (worlds, 40)")
        connect=connect and self.family!="improved_release"
        with jax.default_matmul_precision("highest"):
            valid=jp.isfinite(action).all(1)&(jp.abs(action)<=1.).all(1)
            reject=~valid&~ep.done
            action=jp.where(valid[:,None],action,0.)
            z=jp.zeros(self.n)
            ep=ep._replace(reward=z,elapsed=z,done=ep.done|reject,operational_abort=ep.operational_abort|reject)
            speeds=1.+jp.where(action[:,30]<=0.,action[:,30],.30*action[:,30])
            hands=jp.broadcast_to(jp.asarray(self.targets[:2]),(self.n,2))
            trims=action[:,:27]*self.span
            waypoint=(action[:,31:34]*jp.asarray([.017,.016,.014]))@self.rot.T
            zero_trim=jp.zeros_like(trims)
            def tick(i,carry):
                cur,support_trim,support_ff=carry[:3]
                def live():
                    old,t,p,freeze=cur.dynamics,cur.task,cur.episode_metrics,cur.done
                    d=old.data
                    phase=t.phase
                    # Phase 0 ramps down force; 1 lifts; 2 crosses; 3 approaches; 4 loads/holds.
                    clock=t.lift
                    keytime=jp.asarray(TIMES)[jp.clip(phase,0,4)]
                    u=jp.minimum(clock+speeds*self.dt/keytime,1.)
                    ramp=blend(u)
                    depth=self.unload_relief*(1.+.5*action[:,29])
                    low=self.seat+depth[:,None]*ramp[:,None]*self.normal
                    retreat=self.seat+depth[:,None]*self.normal
                    up=retreat+ramp[:,None]*(self.high-retreat)
                    cross=self.high+ramp[:,None]*(self.above-self.high)+4.*(u*(1.-u))[:,None]*waypoint
                    approach=self.above+ramp[:,None]*(self.landing_aim-self.above)
                    pos=jp.where((phase==0)[:,None],low,jp.where((phase==1)[:,None],up,
                        jp.where((phase==2)[:,None],cross,jp.where((phase==3)[:,None],approach,self.landing_aim))))
                    press=jp.where(phase==0,t.initial_press*(1.-ramp),jp.where(phase>=4,108.*ramp,0.))
                    dtrim,add_ff=jax.lax.cond(i%5==0,lambda:self._support(d,action,t),lambda:(support_trim,support_ff))
                    corr=jax.lax.cond((press>0.).any(),lambda:self._balanced_press(d,t,press),lambda:zero_trim)
                    ff=self.ff+corr+add_ff
                    ref,rate,invalid,ctrl=self._pose_controller(d,cur.reference,cur.rate,pos,z,trims+dtrim,ff)
                    grip=jp.where(freeze[:,None],0.,action[:,27:29])
                    new,r=self.owner._step_impl(old,ctrl,grip,hands,"continuous")
                    reason,load,gap,man,slip,lf,vel,hand=self._frames(new,r,(phase<=1)&~t.separated,phase>=3)
                    clean=(reason==0)&~new.bad&~invalid
                    low_tick,clear=gates(load[:,:,0],t.f0,gap[:,:,0],man[:,:,0],clean)
                    early=(phase==0)&~((gap[:,:,0]<=CLEAR)|(man[:,:,0]>0)).all(0)
                    reload=(phase==1)&(load[:,:,0].max(0)>=GATE*t.f0)
                    touched=(man[:,:,1]>0).any(0)
                    first=(phase>=3)&touched&(p[:,31]==0.)
                    normal_speed=vel[:,:,1].max(0)
                    dest_tangent=jp.stack([e.landing[:,6 if self.reverse_roles else 7] for e in (r.applied,r.endpoint,r.current)]).max(0)
                    if self.core_acceptance:
                        impact, loaded_now, new_impact_speed, reg_all = self._landing_checks(r,p[:,36]>0.,phase>=3)
                        first=(phase>=3)&(new_impact_speed>0.)&(p[:,31]==0.)
                        normal_speed=new_impact_speed
                    else:
                        impact=first&((normal_speed>.010)|(dest_tangent>.010))
                    reason=jp.where(invalid,3,jp.where((reason==0)&(early|reload|(t.separated&~clear)),5,reason))
                    reason=jp.where((reason==0)&impact,7,reason)
                    clean=(reason==0)&~new.bad
                    low_n=jp.where(low_tick&(phase==0),t.unload_ticks+1,0)
                    go_up=(phase==0)&(low_n>=round(.10/self.dt)+1)&(u>=.8)&(speeds>0.)
                    separated=t.separated|((phase==1)&clear&clean)
                    cleared=jp.where((phase==1)&clear&clean,cur.stable_ticks+1,0)
                    departure=cleared>=round(.20/self.dt)+1
                    current_center,rot=self._sole(new.data)
                    measured=jp.linalg.norm(((current_center-self.dest)@self.rot)[:,:2],axis=1)
                    angle=2.*jp.arcsin(jp.clip(jp.linalg.norm(rot-self.rot,axis=(1,2))/jp.sqrt(8.),0.,1.))
                    dst_load=load[:,:,1].min(0)
                    dst_support=jp.stack([e.foot_support[:,1,self.destination] for e in (r.applied,r.endpoint,r.current)]).all(0)
                    steady=clean&(phase>=3)&dst_support&(dst_load>=.12*self.bw)&(measured<=.003)&(angle<=np.deg2rad(2.))
                    if self.core_acceptance:
                        # Start stabilization only after ramp-in. Recontact is
                        # checked with preimpact velocities, not a prior latch.
                        steady=clean&(phase==4)&(u>=1.)&dst_support&(dst_load>=.12*self.bw)&reg_all
                    steady&=self._calm(d)&self._calm(new.data)&(new.violation_s==0.).all(1)
                    stable=jp.where(phase>=3,jp.where(steady,cur.stable_ticks+1,0),cleared)
                    dwell=jp.maximum(stable-1,0)*self.dt
                    go_cross=(phase==1)&departure&(u>=1.)
                    go_approach=(phase==2)&(u>=1.)
                    go_load=(phase==3)&(u>=1.)&touched
                    change=go_up|(connect&(go_cross|go_approach|go_load))
                    if self.core_acceptance:
                        seated_low=low_tick & (man[:,:,0]>0).all(0)
                        low_n=jp.where(seated_low&(phase==0),t.unload_ticks+1,0)
                        go_up=(phase==0)&(low_n>=round(.10/self.dt)+1)&(u>=.8)&(speeds>0.)
                        go_approach &= (gap[:,:,1]>CLEAR).all(0) & (jp.linalg.norm(current_center-self.above,axis=1)<=.012)
                        go_load &= (man[:,:,1]>0).all(0)&(dst_load>0.)
                        change=clean&(go_up|(connect&(go_cross|go_approach|go_load)))
                    success=((phase==4)&(stable>=self.stable_count)) if connect else departure
                    terminal=success|(reason!=0)
                    ticks=cur.ticks+1
                    work=jp.abs(ctrl*self.gear*d.qvel[:,self.vadr]).sum(1)*self.dt
                    source=load[:,:,0].max(0)
                    quality=jp.clip((t.initial_load-source)/jp.maximum(t.initial_load,1.),0.,1.)
                    dest_gain=jp.maximum(jp.minimum(dst_load/(.12*self.bw),1.)-jp.minimum(p[:,32]/(.12*self.bw),1.),0.)
                    terms=jp.stack((.43*jp.maximum(quality-t.best_unload,0.),.25*(separated&~t.separated),
                        success.astype(work.dtype),-.0007*work-.022*self.dt,z,.30*dest_gain),1)
                    terms=jp.where(clean[:,None],terms,jp.zeros_like(terms).at[:,4].set(-.8))
                    lf_gap=self._lf_wall_gap(new.data)
                    travel=jp.linalg.norm(current_center-t.start,axis=1)
                    # Initial COM/pelvis are available in the measured kneeling reference; report excursion from cold fixture.
                    com_move=jp.linalg.norm(new.data.subtree_com[:,self.root_body]-self.cold_com,axis=1)
                    pelvis_rotation=2.*jp.arccos(jp.clip(jp.abs(new.data.qpos[:,3]),0.,1.))
                    p=p.at[:,1].max(dwell).at[:,4].set(source).at[:,5].min(jp.where(clean,source,p[:,5]))
                    p=p.at[:,6].set(gap[:,:,0].min(0)).at[:,7].set(man[:,:,0].max(0)).at[:,8].max(slip.max(0)).at[:,9].set(lf.min(0))
                    p=p.at[:,10].set(phase+change).at[:,11].set(separated).at[:,12].add(work).at[:,13].max(travel)
                    p=p.at[:,14:19].add(terms[:,:5]).at[:,19].set(dwell).at[:,20].add((old.stamina-new.stamina).sum(1))
                    p=p.at[:,21].set(dst_load).at[:,22].set(gap[:,:,1].min(0)).at[:,23].set(hand.max(0))
                    p=p.at[:,24].set(lf_gap).at[:,25].min(lf_gap).at[:,26].min(jp.where(phase==2,gap[:,:,1].min(0),p[:,26]))
                    p=p.at[:,27].set(jp.where(phase>=3,dwell,0.)).at[:,28].max(jp.abs(new.data.qpos[:,self.qadr[self.lf_ankle]]-cur.joints_at_reset[:,self.lf_ankle]))
                    p=p.at[:,29].max(com_move).at[:,30].max(pelvis_rotation).at[:,31].set(jp.where(first,jp.maximum(normal_speed,1e-8),p[:,31]))
                    p=p.at[:,32].max(jp.where(clean,dst_load,0.)).at[:,33].max(jp.where(phase==1,dwell,0.)).at[:,34].add(terms[:,5])
                    if self.core_acceptance:
                        # Check continuity of the consumed phase and actual solver clock.
                        discontinuity = (phase != cur.episode_metrics[:,10]) | (
                            jp.abs(new.data.time-d.time-self.dt)>2e-6)
                        p=p.at[:,35].add(discontinuity)
                        p=p.at[:,36].set(loaded_now).at[:,37].set(phase).at[:,38].max(normal_speed)
                    t=t._replace(progress=u,lift=jp.where(change,0.,u),phase=phase+change,unload_ticks=low_n,
                                 separated=separated,best_unload=jp.maximum(t.best_unload,quality))
                    obs=self._observations(new,r.current,ref,rate,ticks,stable,t)
                    dyn=new._replace(data=_mask_integration_fields(new.data,old.data,freeze),
                        **{k:_lanes(~freeze,getattr(new,k),getattr(old,k)) for k in new._fields[1:]})
                    nxt=ReleaseEpisode(dyn,ref,rate,cur.joints_at_reset,obs,ticks,stable,p,cur.reward+terms.sum(1),cur.elapsed+self.dt,
                        terminal|new.bad|(ticks>=self.max_ticks),success,reason,new.bad,terminal,t)
                    nxt=ReleaseEpisode(dyn,*jax.tree.map(lambda a,b:_lanes(~freeze,a,b),nxt[1:],cur[1:]))
                    result=nxt,dtrim,add_ff
                    if capture is not None:
                        result=(*result,capture(carry[3],cur,nxt,r,dict(
                            reference=ref,rate=rate,feedforward_nm=ff,grip=grip,grip_target=hands,
                            control=new.data.ctrl,press_estimate_n=press,
                            support_updated=jp.broadcast_to(i%5==0,(self.n,)),swing_target_m=pos,
                            controller_invalid=invalid),dict(
                            rf_normal_n=load,rf_gap_m=gap,rf_manifolds=man,hand_demand_n=hand,
                            retained_lf_n=lf,slip_mps=slip,closing_mps=vel)))
                    return result
                return jax.lax.cond(cur.done.all(),lambda:carry,live)
            if capture is not None:
                result=jax.lax.fori_loop(0,self.substeps,tick,(ep,zero_trim,zero_trim,capture_state))
                return result[0],result[3]
            return jax.lax.fori_loop(0,self.substeps,tick,(ep,zero_trim,zero_trim))[0]

    def trace_fields(self,s):
        return {**super().trace_fields(s),"lf_wall_gap_m":s.episode_metrics[:,24],"destination_dwell_s":s.episode_metrics[:,27]}

    def _return_carrier(self, ep, *, moving_limb, target_hold, supports, capability):
        cm=self.cm
        if self.family=="improved_release" or self.reverse_roles or moving_limb!="RIGHT_FOOT" or (
                target_hold!=cm.hold_ids[self.source] or tuple(supports)!=tuple(cm.hold_ids[h] for h in self.targets[:3])
                or capability!=cm.profile.name):
            raise ValueError("Unsupported moving limb, target, support map or capability")
        if not bool((ep.done&ep.success&~ep.operational_abort&(ep.task.phase==4)&(ep.episode_metrics[:,27]>=1.)).all()):
            raise ValueError("Handoff requires a functionally loaded and stabilized endpoint")
        bound=copy(self)
        bound.reverse_roles=True
        bound.source,bound.target_id,bound.destination=self.destination,self.destination,self.source
        bound.targets=self.targets.copy()
        bound.targets[RF]=bound.source
        bound.permitted=jp.asarray(np.eye(len(cm.hold_ids),dtype=bool)[bound.targets])
        bound.origin=jp.asarray(self.fixture.destination_frame.position)
        bound.seat=self.landing_aim
        bound.high=bound.seat+.0415*self.normal
        bound.dest=self.seat
        bound.landing_aim=bound.dest
        bound.above=bound.dest+.0125*self.normal
        bound._step_jit=jax.jit(bound._step)
        bound._connected_jit=bound._step_jit
        return bound

    def bind_transfer(self, ep, *, moving_limb, target_hold, supports, capability):
        """Historical same-owner return binding for v1 replay."""
        bound = self._return_carrier(ep,moving_limb=moving_limb,target_hold=target_hold,
                                     supports=supports,capability=capability)
        d=ep.dynamics.data
        old=ep.episode_metrics
        z=jp.zeros(self.n); b=jp.zeros(self.n,bool); i=jp.zeros(self.n,jp.int32)
        load=old[:,21]
        task=ep.task._replace(f0=load,initial_load=load,initial_press=jp.full(self.n,108.),start=self._sole(d)[0],
            progress=z,lift=z,phase=i,unload_ticks=i,separated=b,best_unload=z)
        p=jp.zeros_like(old).at[:,0].set(task.case).at[:,2:6].set(jp.broadcast_to(load[:,None],(self.n,4)))
        p=p.at[:,6].set(old[:,22]).at[:,9].set(old[:,9]).at[:,24:26].set(old[:,24,None]).at[:,26].set(1.)
        obs=ep.obs  # First explicit controller action consumes the actual endpoint.
        return bound,ReleaseEpisode(ep.dynamics,ep.reference,ep.rate,ep.joints_at_reset,obs,i,i,p,z,z,b,b,i,b,b,task)
