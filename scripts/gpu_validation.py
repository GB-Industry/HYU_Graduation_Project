"""Final-configuration validation workers. Importing this module starts no GPU."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]


def native_measure(env,data):
    import mujoco
    import numpy as np
    from boulder_v1.support import FootSupportSensor
    forces=np.zeros((2,len(env.holds))); slip=np.zeros_like(forces); contacts=np.zeros((4,len(env.holds)),np.int32)
    feet=FootSupportSensor().measure(env.native,data,env.scene,fresh=False)
    for foot,limb in enumerate(env.limbs[2:]):
        for c in feet[limb].contacts:
            if c.region_id not in env.holds: continue
            h=env.holds.index(c.region_id)
            if c.admissible: forces[foot,h]+=c.normal_force
            if c.normal_force>1e-6: slip[foot,h]=max(slip[foot,h],c.tangential_speed)
    for c in data.contact:
        pair=(int(c.geom1),int(c.geom2))
        for limb,g in enumerate(np.asarray(env.effector_geoms)):
            if g not in pair: continue
            other=pair[0] if pair[1]==g else pair[1]
            ids=np.flatnonzero(np.asarray(env.hold_geoms)==other)
            if len(ids): contacts[limb,int(ids[0])]+=1
    loads=np.zeros(2)
    for hand in range(2):
        ids=np.flatnonzero(np.asarray(env.eq_hands)==hand)
        mask=(data.efc_type==int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))&np.isin(data.efc_id,ids)
        loads[hand]=np.linalg.norm(data.efc_force[mask])
    return forces,slip,contacts,loads


def contact_validation(config,budget):
    if config["mode"]=="contact_fixture": return shoe_fixture(config,budget)
    import jax
    import jax.numpy as jp
    import mujoco
    import numpy as np
    from boulder_v1.gpu_env import GpuClimbingEnv,stamina_step
    from scripts import active_budget as base
    names={"baseline":"1956778df2aa47d1aebde24d32e75263","longer":"286c7c6989634a148c3fdb01bfe4313c"}
    if config["profile"] not in names: raise ValueError("Recorded transition windows require a matching profile trace")
    directory=ROOT/"outputs/macro2-followup-v1"/names[config["profile"]]
    env=GpuClimbingEnv(1,config["profile"],graph_mode=config["graph_mode"])
    metadata=json.loads((directory/"record.json").read_text())
    if base.sha(directory/"model.xml")!=env.identity["model_xml_sha256"] or base.sha(directory/"trajectory.npz")!=metadata["trajectory_sha256"]:
        raise ValueError("Recorded input identity mismatch")
    with np.load(directory/"trajectory.npz",allow_pickle=False) as archive:
        arrays={k:archive[k].copy() for k in ("time_s","qpos","qvel","ctrl","eq_active")}
    times=arrays["time_s"]
    if config["profile"]=="baseline":
        events=[("unloading",5.3),("shoe_separation",5.56),("shoe_separation",5.60),
            ("touchdown",10.50),("touchdown",10.54),("load_acquisition",10.82),
            ("loading",11.0),("loaded_ready",12.8),("grip_release",16.84),
            ("hand_free",16.9),("capture_candidate",24.60),("captured",24.64),
            ("right_touchdown",33.66),("right_loading",34.1)]
    else:
        # Actual activation changes identify release/capture on this producer.
        changes=np.flatnonzero(np.any(np.diff(arrays["eq_active"].astype(int),axis=0),axis=1))+1
        events=[("grip_transition",float(times[i])) for i in changes]
        events += [("recorded_foot_phase",float(t)) for t in np.linspace(5.,12.,8)]
        rh=int(env.eq_lookup[1,int(env.target_holds[1])])
        captures=np.flatnonzero(np.diff(arrays["eq_active"][:,rh].astype(int))>0)+1
        if len(captures):
            events.append(("capture_candidate",float(times[captures[0]])-.002))
            events.append(("captured",float(times[captures[0]])+.02))
    nsteps=min(config["steps"],32)
    rows=[]
    source=jp.broadcast_to(env.source_holds,(1,4))
    def measure(d): return env.measure(d,source,source,jp.full(1,-1))
    def replay(data,controls):
        def interval(carry,control):
            data,stamina=carry
            data=env.physics(data.replace(ctrl=control[None,:]))
            applied=measure(data)
            stamina=stamina_step(stamina,applied.hand_load,jp.full((1,2),env.grip_capacity),applied.hand_active>0,env.dt)
            endpoint=env.forward(data); end=measure(endpoint)
            return (data,stamina),(data.qpos[0],data.qvel[0],data.qfrc_actuator[0],
                applied.foot_force[0],end.foot_force[0],applied.foot_slip[0],end.foot_slip[0],
                applied.hand_load[0],end.hand_load[0],applied.contacts[0],end.contacts[0],stamina[0])
        return jax.lax.scan(interval,(data,jp.ones((1,2))),controls)[1]
    replay_kernel=jax.jit(replay)
    capture_probes=[]
    for label,time_s in events:
        index=int(np.searchsorted(times,time_s,side="right")-1); start=float(times[index])
        cpu=mujoco.MjData(env.native)
        cpu.qpos[:]=arrays["qpos"][index].astype(np.float32); cpu.qvel[:]=arrays["qvel"][index].astype(np.float32)
        cpu.eq_active[:]=arrays["eq_active"][index]
        mujoco.mj_forward(env.native,cpu)
        gpu=env.initial_data.replace(qpos=jp.asarray(cpu.qpos[None,:],jp.float32),qvel=jp.asarray(cpu.qvel[None,:],jp.float32),
            eq_active=jp.asarray(cpu.eq_active[None,:]),qacc_warmstart=jp.zeros((1,31)))
        indices=np.searchsorted(times,start+np.arange(nsteps)*env.dt,side="right")-1
        controls=jp.asarray(arrays["ctrl"][indices],jp.float32)
        if label in ("capture_candidate","captured"):
            probe_cpu=mujoco.MjData(env.native); mujoco.mj_copyData(probe_cpu,env.native,cpu)
            if label=="captured":
                probe_cpu.eq_active[np.asarray(env.eq_hands)==1]=False
                mujoco.mj_forward(env.native,probe_cpu)
            probe_gpu=gpu.replace(eq_active=jp.asarray(probe_cpu.eq_active[None,:]))
            capture_probes.append(capture_probe(env,probe_cpu,probe_gpu)|dict(input_phase=label,
                cold_detached_at_recorded_pose=label=="captured"))
        output=replay_kernel(gpu,controls); output=jax.tree.map(np.asarray,output)
        cp=[]; stamina=np.ones(2)
        for control in np.asarray(controls):
            cpu.ctrl[:]=control; mujoco.mj_step(env.native,cpu)
            af,sl,ac,al=native_measure(env,cpu)
            active=np.array([np.any(cpu.eq_active[np.asarray(env.eq_hands)==h]) for h in range(2)])
            stamina=np.where(active,np.maximum(0.,stamina-.01*(al/env.grip_capacity)**2*env.dt),1.-(1.-stamina)*np.exp(-.05*env.dt))
            endpoint=mujoco.MjData(env.native); mujoco.mj_copyData(endpoint,env.native,cpu); mujoco.mj_forward(env.native,endpoint)
            ef,es,ec,el=native_measure(env,endpoint)
            cp.append((cpu.qpos.copy(),cpu.qvel.copy(),cpu.qfrc_actuator.copy(),af,ef,sl,es,al,el,ac,ec,stamina.copy()))
        native=[np.stack([r[k] for r in cp]) for k in range(12)]
        errors=dict(joint_position_rad=float(np.max(np.abs(output[0][:,7:]-native[0][:,7:]))),
            root_position_m=float(np.max(np.abs(output[0][:,:3]-native[0][:,:3]))),
            hinge_velocity_rad_s=float(np.max(np.abs(output[1][:,6:]-native[1][:,6:]))),
            root_linear_velocity_m_s=float(np.max(np.abs(output[1][:,:3]-native[1][:,:3]))),
            torque_Nm=float(np.max(np.abs(output[2]-native[2]))),
            foot_normal_N=float(max(np.max(np.abs(output[k]-native[k])) for k in (3,4))),
            slip_m_s=float(max(np.max(np.abs(output[k]-native[k])) for k in (5,6))),
            hand_reaction_N=float(max(np.max(np.abs(output[k]-native[k])) for k in (7,8))),
            stamina=float(np.max(np.abs(output[11]-native[11]))))
        common=max(float(np.max(np.where((output[k-2]>5.)&(native[k-2]>5.),np.abs(output[k]-native[k]),0.)))
            for k in (5,6))
        first=lambda a: int(np.flatnonzero(a)[0])+1 if np.any(a) else None
        rows.append(dict(phase=label,source_time_s=start,intervals=nsteps,errors=errors,
            common_loaded_support_slip_error_m_s=common,
            native_left_target_first_contact_tick=first(native[9][:,2,6]>0),
            gpu_left_target_first_contact_tick=first(output[9][:,2,6]>0),
            supporting_decisions_match=all(np.array_equal(output[k]>5.,native[k]>5.) for k in (3,4)),
            contact_presence_match=all(np.array_equal(output[k]>0,native[k]>0) for k in (9,10)),
            native_max_foot_normal_N=float(native[3].max()),gpu_max_foot_normal_N=float(output[3].max()),
            native_any_foot_absence=bool(np.any(native[9][:,2:,:].sum(axis=2)==0)),
            gpu_any_foot_absence=bool(np.any(output[9][:,2:,:].sum(axis=2)==0))))
    limits=dict(joint_position_rad=.002,root_position_m=.002,hinge_velocity_rad_s=.05,root_linear_velocity_m_s=.05,
        torque_Nm=.001,foot_normal_N=30.,slip_m_s=.002,hand_reaction_N=20.,stamina=1e-4)
    maximum={k:max(r["errors"][k] for r in rows) for k in limits}
    return dict(complete=True,profile=config["profile"],windows=rows,maximum_errors=maximum,tolerances=limits,
        capture_probes=capture_probes,
        tolerances_passed=all(maximum[k]<=v for k,v in limits.items()),native_intervals=budget.actual["native_intervals"],
        input_hashes={name:base.sha(directory/name) for name in ("model.xml","record.json","trajectory.npz")},
        scope="Cold matched recorded-state transition windows; zero warmstart, fixed saved hand activation per window, sample-held recorded controls",
        full_dynamics_restart=False,original_success_reproduced=False,physical_qualification=False)


def capture_probe(env,cpu,gpu):
    import jax
    import jax.numpy as jp
    import mujoco
    import numpy as np
    from boulder_v1.contact import orientation_compatibility
    hand=1; target=int(env.target_holds[hand]); eq=int(env.eq_lookup[hand,target])
    assigned=np.tile(np.asarray(env.source_holds),(1,1))
    for limb in range(4):
        allowed=np.flatnonzero(np.asarray(env.affordances)[limb])
        sites=np.asarray(env.hold_sites)[limb,allowed]
        assigned[0,limb]=allowed[np.argmin(np.linalg.norm(cpu.site_xpos[sites]-cpu.site_xpos[int(env.effectors[limb])],axis=1))]
    for h in range(2):
        active=np.flatnonzero(cpu.eq_active & (np.asarray(env.eq_hands)==h))
        if len(active): assigned[0,h]=int(env.eq_holds[active[0]])
    goals=assigned.copy(); goals[0,hand]=target
    candidate=mujoco.MjData(env.native); mujoco.mj_copyData(candidate,env.native,cpu)
    control=np.clip((-np.asarray(env.kd)*cpu.qvel[6:]+np.asarray(env.stance_feedforward))/np.asarray(env.gear),-1.,1.)
    candidate.ctrl[:]=control; candidate.eq_active[np.asarray(env.eq_hands)==hand]=False; candidate.eq_active[eq]=True
    mujoco.mj_forward(env.native,candidate)
    sid=int(env.effectors[hand]); tid=int(env.hold_sites[hand,target]); jac=np.zeros((3,31))
    mujoco.mj_jacSite(env.native,cpu,jac,None,sid)
    gap=float(np.linalg.norm(cpu.site_xpos[sid]-cpu.site_xpos[tid])); speed=float(np.linalg.norm(jac@cpu.qvel))
    facing=orientation_compatibility(-cpu.site_xmat[sid].reshape(3,3)[:,2],cpu.site_xmat[tid].reshape(3,3)[:,2])
    distance=mujoco.mj_geomDistance(env.native,cpu,int(env.effector_geoms[hand]),int(env.hold_geoms[target]),1.,np.zeros(6))
    load=float(native_measure(env,candidate)[3][hand])
    admitted=gap<=.001 and speed<=.05 and facing>=np.cos(np.pi/6) and -.001<distance<=.001 and load<=env.grip_capacity
    state=env._empty()._replace(data=gpu,reference=gpu.qpos[:,7:],assigned=jp.asarray(assigned),goals=jp.asarray(goals),
        moving=jp.array([hand]),ticks=jp.array([1000]),admitted=jp.array([True]),separated=jp.array([[False,True,True,False]]))
    action=jp.zeros((1,26)).at[:,25].set(1.)
    after=jax.jit(env._native)(state,action); after.obs.block_until_ready()
    captured=bool(after.data.eq_active[0,eq])
    return dict(native_candidate_admitted=bool(admitted),GPU_owner_captured=captured,gates_match=bool(admitted)==captured,
        gap_m=gap,speed_m_s=speed,facing=facing,signed_surface_distance_m=float(distance),candidate_load_N=load,
        GPU_post_interval_failure_code=int(after.failure[0]),
        scope="Cold pre-capture mechanical-owner probe with declared phase flags, not episode qualification")


def shoe_fixture(config,budget):
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx.warp.types import GraphMode
    import numpy as np
    from boulder_v1.gpu_model import climbing_model
    from boulder_v1.gpu_env import support_clock
    model,_,_,_,identity=climbing_model(config["profile"])
    size=model.geom("left_foot_geom").size
    records=[]
    for name,mu,z,vx,steps in (("touchdown_loading",.9,.05,0.,1250),("low_friction_slip",.2,float(size[2])-1e-6,.25,250)):
        xml=(f'<mujoco><option timestep=".002" integrator="implicitfast" iterations="100" tolerance="1e-10"/>'
            f'<worldbody><geom name="hold" type="box" pos="0 0 -.03" size=".4 .4 .03"/>'
            f'<body name="shoe" pos="0 0 {z}"><freejoint/><geom name="sole" type="box" mass="1.2" '
            f'size="{size[0]} {size[1]} {size[2]}"/></body></worldbody><contact>'
            f'<pair geom1="hold" geom2="sole" condim="3" friction="{mu} {mu} 0 0 0" solref=".01 1"/>'
            '</contact></mujoco>')
        native=mujoco.MjModel.from_xml_string(xml); cpu=mujoco.MjData(native); cpu.qvel[0]=vx
        gpu_model=mujoco.MjModel.from_xml_string(xml); gpu_model.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        gm=mjx.put_model(gpu_model,impl="warp",graph_mode=GraphMode.WARP)
        gd=mjx.make_data(gpu_model,impl="warp",naconmax=32,njmax=64).replace(qvel=jp.asarray(cpu.qvel,jp.float32))
        def force(d):
            p=d._impl; valid=jp.arange(p.contact__geom.shape[0])<p.nacon[0]
            adr=p.contact__efc_address[:,0]; valid &= adr>=0
            f=p.efc__force.reshape(-1)[jp.clip(adr[:,None]+jp.arange(4),0,63)]
            fn=jp.sum(jp.where(valid,jp.sum(f,axis=1),0.))
            return fn
        def replay(data):
            def interval(carry,_):
                d,clock=carry; d=mjx.step(gm,d); fn=force(d); end=mjx.forward(gm,d); ef=force(end)
                slip=jp.linalg.norm(d.qvel[:2])
                clock=support_clock(clock,(fn>5.)&(ef>5.)&(slip<=.01),jp.asarray(True))
                return (d,clock),(d.qpos,d.qvel,fn,ef,clock)
            return jax.lax.scan(interval,(data,jp.asarray(0,jp.int32)),None,length=steps)[1]
        output=jax.tree.map(np.asarray,jax.jit(replay)(gd))
        rows=[]; clock=0
        for _ in range(steps):
            mujoco.mj_step(native,cpu)
            fn=0.
            for i,c in enumerate(cpu.contact):
                wrench=np.zeros(6); mujoco.mj_contactForce(native,cpu,i,wrench); fn+=wrench[0]
            end=mujoco.MjData(native); mujoco.mj_copyData(end,native,cpu); mujoco.mj_forward(native,end)
            ef=0.
            for i,c in enumerate(end.contact):
                wrench=np.zeros(6); mujoco.mj_contactForce(native,end,i,wrench); ef+=wrench[0]
            clock=clock+1 if fn>5 and ef>5 and np.linalg.norm(cpu.qvel[:2])<=.01 else 0
            rows.append((cpu.qpos.copy(),cpu.qvel.copy(),fn,ef,clock))
        nr=[np.stack([r[k] for r in rows]) for k in range(5)]
        records.append(dict(scenario=name,friction=mu,intervals=steps,
            position_max_error_m=float(np.max(np.abs(output[0][:,:3]-nr[0][:,:3]))),
            velocity_max_error=float(np.max(np.abs(output[1]-nr[1]))),
            normal_force_max_error_N=float(max(np.max(np.abs(output[k]-nr[k])) for k in (2,3))),
            native_first_support_tick=int(np.flatnonzero(nr[2]>5)[0]) if np.any(nr[2]>5) else None,
            gpu_first_support_tick=int(np.flatnonzero(output[2]>5)[0]) if np.any(output[2]>5) else None,
            native_loaded_duration_s=max(0,int(nr[4].max())-1)*.002,
            gpu_loaded_duration_s=max(0,int(output[4].max())-1)*.002,
            native_slip_observed=bool(np.any((nr[2]>5)&(np.linalg.norm(nr[1][:,:2],axis=1)>.01))),
            gpu_slip_observed=bool(np.any((output[2]>5)&(np.linalg.norm(output[1][:,:2],axis=1)>.01))),
            native_final_horizontal_speed=float(np.linalg.norm(nr[1][-1,:2])),
            gpu_final_horizontal_speed=float(np.linalg.norm(output[1][-1,:2]))))
    grip=grip_lifecycle(config,budget)
    return dict(complete=True,fixture="Actual shoe box dimensions and contact parameters in isolated 1.2kg rigid-shoe test",
        grip_lifecycle=grip,
        source_model_sha256=identity["model_xml_sha256"],records=records,native_intervals=budget.actual["native_intervals"],
        physical_qualification=False,scope="Collision/friction/loading isolation, not a full humanoid or climbing transfer")


def grip_lifecycle(config,budget):
    from dataclasses import replace
    import jax
    import jax.numpy as jp
    import mujoco
    import numpy as np
    from boulder_v1.gpu_env import GpuClimbingEnv
    from boulder_v1.static_state import initialize_static_reference
    from boulder_v1.motor_cases import case_profile
    env=GpuClimbingEnv(1,config["profile"])
    cpu=mujoco.MjData(env.native)
    profile=case_profile({"baseline":"train_baseline","longer":"known_longer_regression","shorter":"train_compact"}[config["profile"]])
    _,manager=initialize_static_reference(env.native,cpu,env.scene,profile,np.asarray(env.initial_data.qpos)[0],env.scene.start_configuration)
    manager.enable_fatigue()
    # Explicit pre-depleted diagnostic initial condition, not claimed history.
    manager._fatigue={limb:replace(state,stamina=.001) for limb,state in manager.fatigue_snapshot().items()}
    cpu.ctrl[:]=np.asarray(env.preload/env.gear)
    before=float(cpu.time); mujoco.mj_step(env.native,cpu)
    manager.completed_native_step(before,applied_data=cpu)
    manager.evaluate_and_update(applied_data=cpu)
    state=env.reset()._replace(stamina=jp.full((1,2),.001))
    after=jax.jit(env._native)(state,jp.zeros((1,26))); after.obs.block_until_ready()
    return dict(initial_stamina=.001,native_active_equalities=int(np.sum(cpu.eq_active)),
        gpu_active_equalities=int(jp.sum(after.data.eq_active)),gpu_failure_code=int(after.failure[0]),
        fatigue_count=int(after.fatigue_updates[0]),native_fatigue_count=manager._fatigue_step_count,
        release_matches=bool(np.array_equal(np.asarray(after.data.eq_active)[0],cpu.eq_active)),
        scope="One-interval depleted-capacity lifecycle stress; no physical episode qualification")


def learner(config,budget,output):
    import jax
    import jax.numpy as jp
    import numpy as np
    import psutil
    from boulder_v1.gpu_env import GpuClimbingEnv
    from boulder_v1 import gpu_learning as learning
    cfg=learning.PPOConfig(epochs=1,minibatches=1)
    profiles=("baseline","shorter","longer") if config["scenario"]=="profile_buckets" else (config["profile"],)
    if len(profiles)*config["nworld"]>1024: raise ValueError("Aggregate batch exceeds authorized worlds")
    t=time.perf_counter()
    envs=[GpuClimbingEnv(config["nworld"],profile,task="command" if config["scenario"]=="contact_phases" else "stance",
        graph_mode=config["graph_mode"]) for profile in profiles]
    states=[env.reset() for env in envs]
    jax.block_until_ready(states)
    setup=time.perf_counter()-t
    warm_intervals=0
    stimulus_events=[]
    if config["scenario"]=="contact_phases":
        env=envs[0]
        def settle(s):
            def interval(s,_): return env.step(s,jp.zeros((env.nworld,26))),None
            return jax.lax.scan(interval,s,None,length=110)[0]
        states[0]=jax.jit(settle)(states[0]); states[0].obs.block_until_ready()
        if np.any(np.asarray(states[0].done)): raise RuntimeError("Contact-phase source settling failed")
        group=jp.arange(env.nworld)%3; limbs=jp.where(group==1,1,2)
        commanded,accepted=env.command(states[0],limbs,env.target_holds[limbs])
        states[0]=env._select(group!=0,states[0],commanded)
        if not np.all(np.asarray(accepted)): raise RuntimeError("Source readiness did not admit commands")
        stimulus=jp.zeros((env.nworld,26)).at[:,25].set(jp.where(group==1,-1.,0.))
        stimulus=stimulus.at[:,8].set(jp.where(group==1,-.1,0.)).at[:,11].set(jp.where(group==1,.1,0.))
        # A bounded diagnostic release request, not a teacher trajectory or capture.
        states[0]=jax.jit(env._native)(states[0],stimulus)
        states[0].obs.block_until_ready()
        stimulus_events.append(dict(detached_worlds=int(jp.sum(jp.sum(states[0].data.eq_active,axis=1)<2)),
            failures=int(jp.sum(states[0].failure!=0)),separated_flags=int(jp.sum(states[0].separated))))
        states[0]=env.reset_done(states[0]); warm_intervals=env.nworld*(110*env.decimation+1)
    policy=learning.init_learner(envs[0].observation_size)
    policy=policy._replace(stats=learning.update_stats(policy.stats,jp.concatenate([s.obs for s in states])))
    collectors=[]; compile_times=[]; first_times=[]; warm_rollouts=[]
    for env,state in zip(envs,states):
        collect,_=learning.training_kernels(env,config["horizon"],cfg)
        t=time.perf_counter(); executable=collect.lower(state,policy).compile(); compile_times.append(time.perf_counter()-t)
        budget.charge("policy_decisions",config["horizon"]*env.nworld)
        t=time.perf_counter(); _,_,rollout=executable(state,policy); jax.block_until_ready(rollout)
        first_times.append(time.perf_counter()-t); warm_rollouts.append(rollout); collectors.append(executable)
    batch=jax.tree.map(lambda *values:jp.concatenate(values,axis=0),
        *[learning.rollout_batch(r,policy.stats,cfg) for r in warm_rollouts])
    update=jax.jit(lambda p,b:learning.ppo_minibatch(p,b,b,cfg))
    t=time.perf_counter(); update=update.lower(policy,batch).compile(); update_compile=time.perf_counter()-t
    counts=dict(terminations=0,successes=0,failures={},separated_observations=0,detached_hand_observations=0)
    totals=dict(rollout_s=0.,update_s=0.,boundary_sync_s=0.,cycle_wall_s=0.)
    cycles=[]; cpu_before=psutil.Process().cpu_times(); wall_start=time.perf_counter()
    initial_params=jax.tree.map(lambda x:np.asarray(x).copy(),policy.params)
    for cycle in range(config["updates"]):
        begin=time.perf_counter()
        policy=policy._replace(stats=learning.update_stats(policy.stats,jp.concatenate([s.obs for s in states])))
        rows=[]; rollouts=[]; t=time.perf_counter()
        for index,(env,collect) in enumerate(zip(envs,collectors)):
            budget.charge("policy_decisions",config["horizon"]*env.nworld)
            states[index],policy,r=collect(states[index],policy)
            rows.append(learning.rollout_batch(r,policy.stats,cfg)); rollouts.append(r)
        jax.block_until_ready(rollouts); rollout_s=time.perf_counter()-t
        t=time.perf_counter()
        if any(bool(jp.any(r.operational_abort)) for r in rollouts): raise RuntimeError("Operational buffer overflow")
        boundary=time.perf_counter()-t
        batch=jax.tree.map(lambda *values:jp.concatenate(values,axis=0),*rows)
        budget.charge("optimizer_updates")
        t=time.perf_counter(); policy,metrics=update(policy,batch); jax.block_until_ready(metrics)
        update_s=time.perf_counter()-t
        if not bool(metrics["proposal_finite"]): raise RuntimeError("Nonfinite actual PPO proposal")
        transitions=sum(r.reward.size for r in rollouts)
        duration=sum(jp.sum(r.duration) for r in rollouts)
        policy=policy._replace(rollouts=policy.rollouts+1,
            environment_transitions=policy.environment_transitions+transitions,
            simulated_seconds=policy.simulated_seconds+duration)
        for env,r in zip(envs,rollouts):
            counts["terminations"]+=int(jp.sum(r.reset_mask)); counts["successes"]+=int(jp.sum(r.success&r.reset_mask))
            codes=np.asarray(r.failure)
            for code in np.unique(codes): counts["failures"][str(code)]=counts["failures"].get(str(code),0)+int((codes==code).sum())
            lo,hi=env.observation_layout["separated"]; counts["separated_observations"]+=int(jp.sum(r.obs[:,:,lo:hi]>.5))
            lo,hi=env.observation_layout["hand_active"]; counts["detached_hand_observations"]+=int(jp.sum(jp.sum(r.obs[:,:,lo:hi],axis=-1)<2))
        row=dict(cycle=cycle,rollout_s=rollout_s,update_s=update_s,boundary_sync_s=boundary,
            wall_s=time.perf_counter()-begin,transitions=transitions,simulated_seconds=float(duration),
            accepted=bool(metrics["accepted"]),proposal_kl=float(metrics["proposal_kl"]))
        cycles.append(row)
        for key in ("rollout_s","update_s","boundary_sync_s"): totals[key]+=row[key]
        totals["cycle_wall_s"]+=row["wall_s"]
    total_wall=time.perf_counter()-wall_start; cpu_after=psutil.Process().cpu_times()
    # Two genuine device Adam proposals exercise transactional guards without
    # committing either their parameters or optimizer moments to the learner.
    obs=learning.normalize(policy.stats,jp.concatenate([s.obs for s in states]))
    mean,std,value=learning.actor_critic(policy.params,obs)
    probe=learning.Batch(obs,mean,learning.tanh_log_prob(mean,mean,std),mean,std,value,jp.ones_like(value),value)
    gradient=jax.tree.map(jp.zeros_like,policy.params); gradient["actor"]["b"]=jp.ones(26)
    guard=jax.jit(lambda p,g:learning.transactional_update(p,g,probe,learning.PPOConfig(learning_rate=1.,max_kl=1e-8)))
    budget.charge("optimizer_updates"); rejected,kl_metrics=guard(policy,gradient); jax.block_until_ready(rejected)
    gradient["critic"]["b"]=jp.full((1,),jp.nan)
    budget.charge("optimizer_updates"); nan_rejected,nan_metrics=guard(policy,gradient); jax.block_until_ready(nan_rejected)
    def same(a,b): return all(np.array_equal(np.asarray(x),np.asarray(y)) for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)))
    guarded=not bool(kl_metrics["accepted"]) and not bool(nan_metrics["accepted"]) and same(
        (policy.params,policy.opt_state),(rejected.params,rejected.opt_state)) and same(
        (policy.params,policy.opt_state),(nan_rejected.params,nan_rejected.opt_state))
    if not guarded: raise RuntimeError("Transactional finite/KL guard failed")
    contracts=dict(model_abi={"bank":[e.contracts for e in envs]},
        observation=dict(id="boulder_gpu_observation_v1",size=envs[0].observation_size),
        action=dict(id="bounded_motor_rate_grip_v1",size=26),profile=profiles[0],
        environment=dict(profiles=list(profiles),scenario=config["scenario"],collision="analytic_box",graph_mode=config["graph_mode"]))
    learning.save_checkpoint(output/"checkpoint",policy,config=cfg,contracts=contracts)
    restored,restored_cfg,_=learning.load_checkpoint(output/"checkpoint",expected_contracts=contracts)
    restored_exact=same(policy,restored) and same(learning.infer(policy,states[0].obs,config=cfg),
        learning.infer(restored,states[0].obs,config=restored_cfg))
    if not restored_exact: raise RuntimeError("Checkpoint/inference restore mismatch")
    final_finite=all(bool(jp.all(jp.isfinite(s.obs))) for s in states)
    changed=not same(initial_params,policy.params)
    # Do not retain rollout/batch/guard state while allocating evaluation graphs.
    # This reduces pressure but is not a GPU-validated remedy for the sealed OOM.
    del warm_rollouts,batch,rows,rollouts,gradient,rejected,nan_rejected,initial_params,collectors,update,guard,states
    evaluations=[]
    for env in envs:
        execute=jax.jit(lambda s:learning.evaluate(env,s,restored,config["horizon"],config=restored_cfg))
        initial_eval=env.reset()
        budget.charge("policy_decisions",config["horizon"]*env.nworld)
        first,metrics=execute(initial_eval); jax.block_until_ready(metrics)
        validate_evaluation(metrics)
        first_qpos=np.asarray(first.data.qpos).copy(); first_return=np.asarray(metrics["return_sum"]).copy()
        summary=dict(profile=env.contracts["profile"],successes=int(jp.sum(metrics["success"])),
            failures=int(jp.sum(metrics["failure"]!=0)),finite=bool(metrics["finite"]))
        del first,metrics
        budget.charge("policy_decisions",config["horizon"]*env.nworld)
        second,repeated=execute(initial_eval); jax.block_until_ready(repeated)
        validate_evaluation(repeated)
        pose_error=float(np.max(np.abs(first_qpos-np.asarray(second.data.qpos))))
        return_error=float(np.max(np.abs(first_return-np.asarray(repeated["return_sum"]))))
        if pose_error>2e-5 or return_error>.005: raise RuntimeError("Repeated evaluation exceeds declared tolerance")
        evaluations.append(summary|dict(repeated_qpos_max_abs=pose_error,repeated_return_max_abs=return_error))
        del initial_eval,second,repeated
    steady=cycles[1:] or cycles
    return dict(complete=True,scenario=config["scenario"],profiles=list(profiles),nworld=sum(e.nworld for e in envs),
        graph_mode=config["graph_mode"],horizon=config["horizon"],cycles=cycles,setup_s=setup,
        collect_trace_compile_s=compile_times,first_rollout_capture_s=first_times,update_compile_s=update_compile,
        totals=totals,steady_decisions_per_s=sum(r["transitions"] for r in steady)/sum(r["wall_s"] for r in steady),
        steady_simulated_seconds_per_real_s=sum(r["simulated_seconds"] for r in steady)/sum(r["wall_s"] for r in steady),
        optimizer_attempts=int(policy.step),optimizer_accepted=int(policy.accepted),optimizer_rejected=int(policy.rejected),
        guard_proposals=2,guard_finite_and_KL_rejected_without_commit=guarded,checkpoint_roundtrip_exact=restored_exact,
        parameters_changed=changed,all_state_arrays_finite=final_finite,
        deterministic_evaluation=evaluations,
        event_counts=counts,environment_transitions=int(policy.environment_transitions),
        stimulus_events=stimulus_events,
        CPU_one_core_utilization_percent=100*((cpu_after.user+cpu_after.system)-(cpu_before.user+cpu_before.system))/total_wall,
        worker_rss_bytes=psutil.Process().memory_info().rss,warmup_submitted_native_intervals=warm_intervals,
        physical_qualification=False,scope="Batched rollout plus actual on-policy PPO, not learned climbing qualification")


def validate_evaluation(metrics):
    import numpy as np
    if np.any(np.asarray(metrics["operational_abort"])): raise RuntimeError("Operational buffer overflow in evaluation")
    if not bool(metrics["finite"]) or not np.isfinite(np.asarray(metrics["return_sum"])).all():
        raise RuntimeError("Nonfinite deterministic evaluation")


def write_worker_failure(supervisor,job,budget,error):
    from scripts import gpu_budget as gate
    if gate.resource_failure(error): supervisor.record_resource_failure(job["id"],error)
    gate.base.write(Path(job["output"])/"failure.json",dict(complete=False,error=f"{type(error).__name__}: {error}",
        traceback=traceback.format_exc(),actual_resources=budget.actual))


def worker(request,supervisor):
    from scripts import gpu_budget as gate
    request=Path(request).absolute(); job=json.loads(request.read_text())
    if request!=supervisor.directory/job["id"]/"request.json": raise ValueError("Noncanonical validation request")
    budget=gate.prove_worker(job,supervisor)
    os.environ.update(MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",JAX_PLATFORMS="cuda",PYTHONDONTWRITEBYTECODE="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",XLA_PYTHON_CLIENT_MEM_FRACTION="0.30",
        WARP_CACHE_PATH=str(supervisor.directory/"cache"),JAX_COMPILATION_CACHE_DIR=str(supervisor.directory/"jax-cache"))
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
    try:
        import mujoco
        original=mujoco.mj_step
        def native(model,data,*args,**kwargs):
            if job["config"]["mode"]=="learner" or args or kwargs: raise RuntimeError("Native qualification not authorized")
            budget.charge("native_intervals"); return original(model,data)
        mujoco.mj_step=mujoco._functions.mj_step=native
        if job["config"]["mode"]=="learner": result=learner(job["config"],budget,request.parent)
        else: result=contact_validation(job["config"],budget)
        supervisor.verify_old_accounts()
        gate.base.write(request.parent/"result.json",result|dict(actual_resources=budget.actual,
            requirements_sha256=gate.base.sha(ROOT/"requirements-gpu.lock")))
        return 0
    except BaseException as exc:
        write_worker_failure(supervisor,job,budget,exc)
        return 1
