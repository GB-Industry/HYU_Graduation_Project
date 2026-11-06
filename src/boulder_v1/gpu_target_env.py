"""Measured-state target-control MJX-Warp path, not source-posture torque banks.

Only the current pose/contact Jacobians and constrained estimates determine
motor feedforward. Planned reactions are never inserted into physics. This first
implementation targets the Native-verified LF transfer, with all 25 motors free.
"""
import jax
import jax.numpy as jp
import numpy as np
from .gpu_env import GpuClimbingEnv
from .gpu_support import allocate,point_jacobians
from .contact_geometry import canonical_geometry
from .native_skill_evidence import CAPABILITIES
from .motor_skill import OBSERVATION_SHAPES

ABI="boulder_target_motor_v1"


class GpuTargetEnv(GpuClimbingEnv):
    def __init__(self,nworld=1,profile="baseline",*,target="foot_target"):
        super().__init__(nworld,profile,task="transfer",warm_start=False,progress_reward=True,support_bank=False)
        if target not in self.holds or not bool(self.affordances[2,self.holds.index(target)]):raise ValueError("Real LF STEP target required")
        self.target_holds=self.target_holds.at[2].set(self.holds.index(target))
        self.foot_rotations=jp.asarray([canonical_geometry(r).foot_surface_frame.rotation for r in self.scene.contact_regions],jp.float32)
        self.body_mass=jp.asarray(self.native.body_mass,jp.float32)
        self.body_root_ids=jp.asarray(self.native.body_rootid)
        self.capabilities=jp.asarray([self.identity["profile"][k] for k in CAPABILITIES],jp.float32)
        self.mass=float(self.native.body_subtreemass[self.root_body])
        self.observation_size=362;self.observation_layout={};offset=0
        for key,shape in [(k,s) for k,s in OBSERVATION_SHAPES.items() if k!="clocks"]+[("support_intent_state",(3,))]:
            size=int(np.prod(shape));self.observation_layout[key]=[offset,offset+size];offset+=size
        if offset!=362:raise ValueError("Target observation ABI layout changed")
        self.contracts.update(abi=ABI,observation_layout=self.observation_layout,controller="current_posture_actual_contact_constrained_motor_prior",
            action_foot_channel_25="support_fraction_rate_no_timed_unload",allocation_solver="Native-equivalent Dykstra, float64 estimate, float32 physics",
            source="actual GPU source preparation, original Native control reference retained",target=target)
        initial=self._reset()._replace(goals=jp.broadcast_to(self.source_holds,(nworld,4)),moving=jp.full(nworld,-1,jp.int32))
        def prepare(s):return jax.lax.scan(lambda s,_:(self._native(s,jp.zeros((nworld,26),jp.float32)),None),s,None,length=1000)[0]
        seed=jax.jit(prepare)(initial);jax.block_until_ready(seed)
        if bool(jp.any(seed.failure!=0)|jp.any(seed.ready_ticks<250)|jp.any(seed.operational_abort)):
            raise ValueError("GPU source preparation failed actual readiness")
        self.warm_seed=seed._replace(admitted=jp.ones(nworld,bool))
        self.contracts["GPU_source_preparation_intervals"]=nworld*1000

    def _native(self,state,action):
        after=super()._native(state,action)
        lo,hi=self.observation_layout["target_relative"];el,eh=self.observation_layout["end_effector_relative"]
        error=jp.linalg.norm(after.obs[:,lo:hi]-after.obs[:,el:eh].reshape(self.nworld,4,3)[:,2],axis=-1)
        wrong=after.success&(error>.01)
        return after._replace(success=after.success&~wrong,failure=jp.where(wrong,13,after.failure),reward=after.reward-10.*wrong)

    def motor_control(self,s,pre,measurement,ref,rate,action,admitted):
        fallback,_,_=super().motor_control(s,pre,measurement,ref,rate,action,admitted)
        use=admitted&(s.moving>=2)&~s.done
        return jax.lax.cond(jp.any(use),lambda _:self._measured_control(s,pre,measurement,ref,rate,action,admitted,fallback),
            lambda _:(fallback.astype(jp.float32),s.support_fraction,jp.ones(self.nworld,bool)),operand=None)

    def _measured_control(self,s,pre,measurement,ref,rate,action,admitted,fallback):
        n=self.nworld;world=jp.arange(n);moving=s.moving>=2
        use=admitted&moving&~s.done
        selected=jp.where(s.separated[:,2],s.goals[:,2],s.source[:,2])
        foot_holds=jp.stack((selected,s.assigned[:,3]),axis=1)
        points=measurement.foot_points[world[:,None],jp.arange(2),foot_holds]
        count=measurement.foot_point_count[world[:,None],jp.arange(2),foot_holds]
        points=jp.concatenate((points,pre.site_xpos[:,self.effectors[:2]]),axis=1)
        bodies=jp.concatenate((self.effector_bodies[2:],self.effector_bodies[:2]))
        ancestors=self.dof_ancestors[bodies]
        com=pre.subtree_com[:,self.body_root_ids[bodies]]
        jac=point_jacobians(ancestors[None,:,:],pre.cdof,points,com)
        rows=jp.transpose(jac,(0,3,1,2)).reshape(n,31,12)
        body_com=pre.subtree_com[:,self.body_root_ids]
        body_jac=point_jacobians(self.dof_ancestors[None,:,:],pre.cdof,pre.xipos,body_com)
        gravity=jp.asarray(self.native.opt.gravity,jp.float32)
        bias=-jp.einsum("nbid,b,i->nd",body_jac,self.body_mass,gravity)
        rotations=self.foot_rotations[foot_holds];mu=jp.minimum(1.8,self.hold_friction[foot_holds])
        caps=self.grip_capacity*self.quality[jp.maximum(measurement.hand_hold,0)]*s.stamina
        weight=-self.mass*gravity
        def estimate(include_left):
            active=jp.stack((include_left,jp.ones(n,bool),jp.ones(n,bool),jp.ones(n,bool)),axis=1)
            shares=jp.concatenate((jp.where(active[:,:2],.9/jp.sum(active[:,:2],axis=1,keepdims=True),0.),jp.full((n,2),.05)),axis=1)
            nominal=(shares[:,:,None]*weight).reshape(n,12)
            return jax.vmap(allocate)(rows[:,:6],bias[:,:6],nominal,rotations,mu,caps,rows[:,6:],bias[:,6:],jp.broadcast_to(self.gear,(n,25)),active,use)
        touching=count[:,0]>0
        low,valid_low,_,_,_=estimate(jp.zeros(n,bool))
        high,valid_high,_,_,_=estimate(touching)
        fraction=s.support_fraction
        ff=jp.where((touching&(fraction>=1.))[:,None],high,
            jp.where((~touching|(fraction<=0.))[:,None],low,(1.-fraction[:,None])*low+fraction[:,None]*high))
        valid=jp.where(touching&(fraction>=1.),valid_high,jp.where(~touching|(fraction<=0.),valid_low,valid_low&valid_high))
        right_support=measurement.foot_force[world,1,s.assigned[:,3]]>5.
        valid &= right_support&jp.all(measurement.hand_active==1,axis=1)&jp.all(measurement.hand_rows==3,axis=1)
        ff=jp.where(jp.isfinite(ff),ff,0.)
        control=jp.clip((self.kp*(ref-s.data.qpos[:,7:])+self.kd*(rate-s.data.qvel[:,6:])+ff)/self.gear,-1.,1.)
        next_fraction=jp.where(use,jp.clip(fraction+self.dt*action[:,-1],0.,1.),fraction)
        return jp.where(use[:,None],control,fallback).astype(jp.float32),next_fraction,jp.where(use,valid,True)

    def _observe(self,s,endpoint,m):
        n=self.nworld;world=jp.arange(n);root=endpoint.xpos[:,self.root_body];r=endpoint.xmat[:,self.root_body]
        transpose=jp.swapaxes(r,-1,-2)
        target_site=self.hold_sites[2,s.goals[:,2]];target=endpoint.site_xpos[world,target_site]
        reported=jp.where(s.skill_complete[:,None],s.assigned,jp.broadcast_to(self.source_holds,(n,4)))
        sites=self.hold_sites[jp.arange(4),reported]
        anchors=endpoint.site_xpos[world[:,None],sites];anchor_rot=endpoint.site_xmat[world[:,None],sites]
        relative=jp.einsum("nij,nfj->nfi",transpose,anchors-root[:,None,:])
        frames=jp.concatenate((relative,jp.einsum("nij,nfjk->nfik",transpose,anchor_rot).reshape(n,4,9)),axis=-1)
        effectors=endpoint.site_xpos[:,self.effectors]
        source_contacts=m.contacts[world[:,None],jp.arange(4),s.source]>0
        target_contacts=m.contacts[world[:,None],jp.arange(4),jp.broadcast_to(self.target_holds,(n,4))]>0
        source_contacts=source_contacts.at[:,:2].set(source_contacts[:,:2]|((m.hand_active>0)&(m.hand_hold==s.source[:,:2])))
        target_contacts=target_contacts.at[:,:2].set(target_contacts[:,:2]|((m.hand_active>0)&(m.hand_hold==self.target_holds[:2])))
        support=jp.any((m.foot_force>5.)&(m.foot_slip<=.01),axis=-1)
        attached=jp.concatenate((m.hand_active>0,support),axis=1)
        contact=jp.stack((source_contacts,target_contacts,attached,s.separation_ticks>0),axis=-1)
        sole=endpoint.geom_xmat[world[:,None],self.effector_geoms[None,2:]][...,:,2]
        alignment=jp.sum(sole*self.foot_normals[reported[:,2:]],axis=-1)
        foot=jp.stack((jp.sum(m.foot_force,axis=-1),jp.max(m.foot_slip,axis=-1),jp.max(m.foot_utilization,axis=-1),alignment),axis=-1)
        capacity=self.grip_capacity*self.quality[jp.maximum(m.hand_hold,0)]*s.stamina
        hands=jp.stack((m.hand_load,capacity,s.stamina,(m.hand_active>0).astype(jp.float32)),axis=-1)
        phase=jp.where(s.skill_complete,5,jp.where(~s.separated[:,2],1,jp.where(s.support_ticks[:,2]>0,4,3)))
        phase=jp.where(s.moving<0,0,phase)
        timers=jp.stack((jp.maximum(s.separation_ticks-1,0)*self.dt,jp.maximum(s.support_ticks-1,0)*self.dt),axis=-1)
        values=(endpoint.qpos[:,7:],endpoint.qvel[:,6:],jp.swapaxes(r[:,:,:2],1,2).reshape(n,6),endpoint.qvel[:,:6],
            jp.einsum("nij,j->ni",transpose,jp.asarray(self.native.opt.gravity,jp.float32)),s.reference,s.rate,
            jp.broadcast_to(self.gear,(n,25)),jp.broadcast_to(self.ranges,(n,25,2)).reshape(n,50),jp.broadcast_to(self.capabilities,(n,13)),
            jp.einsum("nij,nj->ni",transpose,target-root),jp.einsum("nij,njk->nik",transpose,endpoint.site_xmat[world,target_site]).reshape(n,9),
            jax.nn.one_hot(jp.full(n,2),4),jax.nn.one_hot(phase,6),hands.reshape(n,8),foot.reshape(n,8),contact.reshape(n,16),frames.reshape(n,48),
            jp.einsum("nij,nfj->nfi",transpose,effectors-root[:,None,:]).reshape(n,12),
            jp.where(s.skill_complete[:,None],jp.ones((n,4)),jp.broadcast_to(jp.array([1.,1.,0.,1.]),(n,4))),
            timers.reshape(n,8),jp.ones((n,4)),s.previous_action,jp.stack((s.support_fraction,s.support_request,jp.ones(n)),axis=-1))
        return s._replace(obs=jp.concatenate(values,axis=1).astype(jp.float32))
