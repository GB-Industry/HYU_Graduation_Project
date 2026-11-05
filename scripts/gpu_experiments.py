#!/usr/bin/env python3
"""Bounded backend compatibility, parity, environment and learner smoke worker."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def compatibility(config):
    import importlib.metadata as md
    import numpy as np
    from boulder_v1.gpu_model import climbing_model, collision_inventory
    model, data, _, _, identity = climbing_model(config["profile"])
    report = dict(model=identity, collision_inventory=collision_inventory(model),
        versions={p: md.version(p) for p in ("mujoco", "mujoco-mjx", "mujoco-warp", "jax", "warp-lang")},
        backend=config["backend"], compatible=False, physical_qualification=False)
    started = time.perf_counter()
    try:
        if config["backend"] == "direct-warp":
            import warp as wp
            import mujoco_warp as mw
            wp.init()
            wp.set_device("cuda:0")
            m = mw.put_model(model)
            d = mw.put_data(model, data, nworld=config["nworld"], nconmax=128, njmax=512)
            mw.step(m, d)
            wp.synchronize()
            positions = d.qpos.numpy()
            cold=time.perf_counter()-started
            template=mw.put_data(model,data,nworld=config["nworld"],nconmax=128,njmax=512)
            def source_step():
                for name in ("qpos","qvel","ctrl","eq_active","time","qacc_warmstart"):
                    wp.copy(getattr(d,name),getattr(template,name))
                mw.step(m,d)
            source_step(); wp.synchronize()
            t=time.perf_counter()
            with wp.ScopedCapture() as capture:
                source_step()
            capture_s=time.perf_counter()-t
            wp.capture_launch(capture.graph); wp.synchronize()
            t=time.perf_counter()
            for _ in range(config["steps"]): wp.capture_launch(capture.graph)
            wp.synchronize()
            raw_wall=time.perf_counter()-t
            report.update(first_step_wall_s=cold,cuda_graph_capture_s=capture_s,
                raw_source_physics_steps_per_s=config["nworld"]*config["steps"]/raw_wall,
                raw_source_physics_wall_s=raw_wall,
                raw_scope="Identical admitted-source one-interval trials, device-state copies included, no environment or learner")
        else:
            import jax
            import jax.numpy as jp
            from mujoco import mjx
            if jax.default_backend() != "gpu":
                raise RuntimeError("JAX GPU unavailable; CPU fallback is not a GPU test")
            impl = "warp" if config["backend"] == "mjx-warp" else "jax"
            m = mjx.put_model(model, impl=impl)
            d = mjx.make_data(model, impl=impl, naconmax=128*config["nworld"], njmax=512)
            d = d.replace(qpos=jp.asarray(data.qpos, dtype=jp.float32),
                qvel=jp.asarray(data.qvel, dtype=jp.float32), eq_active=jp.asarray(data.eq_active))
            # DataWarp has shared contact pools and registered non-vmapped fields.
            # A generic tree broadcast incorrectly duplicates those buffers.
            batched = jax.vmap(lambda _: d)(jp.arange(config["nworld"]))
            step = jax.jit(jax.vmap(lambda x: mjx.step(m, x)))
            d = step(batched)
            positions = np.asarray(d.qpos.block_until_ready())
        report.update(compatible=bool(np.isfinite(positions).all()), qpos_shape=list(positions.shape))
        report.setdefault("first_step_wall_s",time.perf_counter()-started)
    except Exception as exc:
        report.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(),
            first_step_wall_s=time.perf_counter()-started)
    return report


def benchmark(config,budget,output):
    import jax
    import jax.numpy as jp
    import numpy as np
    import psutil
    from boulder_v1.gpu_env import GpuClimbingEnv
    from boulder_v1 import gpu_learning as learning
    started=time.perf_counter()
    env=GpuClimbingEnv(config["nworld"],config["profile"],collision_mode=config["collision"])
    state=env.reset()
    state.obs.block_until_ready()
    setup=time.perf_counter()-started
    policy=learning.init_learner(env.observation_size)
    infer=jax.jit(lambda obs:learning.infer(policy,obs,config=learning.PPOConfig()))
    def rollout(s):
        def step(current,_):
            action=infer(current.obs)
            next_state=env.step(current,action)
            return env.reset_done(next_state),(next_state.elapsed,next_state.done,next_state.failure,
                next_state.success,next_state.ticks,next_state.fatigue_updates,next_state.ready_ticks,next_state.operational_abort)
        return jax.lax.scan(step,s,None,length=config["steps"])
    execute=jax.jit(rollout)
    t=time.perf_counter()
    lowered=execute.lower(state)
    lowering_s=time.perf_counter()-t
    t=time.perf_counter(); executable=lowered.compile(); compilation_s=time.perf_counter()-t
    t=time.perf_counter()
    warmed,values=executable(state)
    warmed.obs.block_until_ready()
    first_execution_s=time.perf_counter()-t
    compile_and_warm=lowering_s+compilation_s+first_execution_s
    cpu=psutil.Process().cpu_times(); t=time.perf_counter()
    final,values=executable(state)
    final.obs.block_until_ready()
    wall=time.perf_counter()-t
    cpu_after=psutil.Process().cpu_times()
    elapsed,done,failures,success,ticks,fatigue,readiness,operational=map(np.asarray,values)
    if operational.any(): raise RuntimeError("Operational overflow in benchmark, not a physical failure")
    transitions=config["steps"]*config["nworld"]
    def measure(function,argument):
        compiled=jax.jit(function)
        value=compiled(argument); jax.block_until_ready(value)
        t=time.perf_counter()
        value=compiled(argument); jax.block_until_ready(value)
        return time.perf_counter()-t
    physics_s=measure(env.physics,state.data)
    observation_s=measure(lambda d:env._observe(state,d,
        env.measure(d,state.assigned,state.goals,state.moving)).obs,env.forward(state.data))
    policy_s=measure(infer,state.obs)
    t=time.perf_counter(); np.asarray(final.obs); synchronization=time.perf_counter()-t
    selective=env.reset_done(final._replace(done=jp.arange(env.nworld)==0))
    selective.obs.block_until_ready()
    isolated=all(np.array_equal(np.asarray(getattr(selective,k))[1:],np.asarray(getattr(final,k))[1:])
        for k in ("reference","rate","stamina","ticks","fatigue_updates"))
    isolated &= np.array_equal(np.asarray(selective.data.qpos)[1:],np.asarray(final.data.qpos)[1:])
    isolated &= int(np.asarray(selective.ticks)[0])==0 and int(np.asarray(selective.fatigue_updates)[0])==0
    report=dict(backend="mjx-warp",model=env.identity,contracts=env.contracts,nworld=config["nworld"],
        steps=config["steps"],native_dt_s=env.dt,decision_dt_s=env.decision_dt,environment_transitions=transitions,
        simulated_seconds=float(elapsed.sum()),environment_steps_per_s=transitions/wall,
        simulated_seconds_per_real_s=float(elapsed.sum())/wall,end_to_end_wall_s=wall,
        setup_and_initial_forward_s=setup,compilation_capture_and_first_rollout_s=compile_and_warm,
        jax_trace_lower_s=lowering_s,xla_compile_s=compilation_s,
        first_execution_including_cuda_graph_capture_s=first_execution_s,
        component_single_batch_s=dict(physics=physics_s,contact_observation=observation_s,policy=policy_s),
        synchronization_and_observation_transfer_s=synchronization,
        component_timing_note="Separate warmed microbenchmarks, not additive attribution of end-to-end time",
        cpu_utilization_one_core_percent=100.*((cpu_after.user+cpu_after.system)-(cpu.user+cpu.system))/wall,
        sampled_worker_rss_bytes=psutil.Process().memory_info().rss,
        terminated_transitions=int(done.sum()),failure_codes={str(k):int((failures==k).sum()) for k in np.unique(failures)},
        success_transitions=int(success.sum()),max_uninterrupted_native_ticks=int(ticks.max()),
        maximum_readiness_duration_s=float(readiness.max()*env.dt),fatigue_once_per_completed_interval=bool(np.array_equal(ticks,fatigue)),
        selective_reset_isolated=bool(isolated),
        finite=bool(np.isfinite(np.asarray(final.obs)).all()),physical_qualification=False,
        throughput_scope="Full controller, candidate/endpoint solves, contact/fatigue/reward/observation, policy, termination and selective reset")
    if config["mode"]=="train_smoke":
        t=time.perf_counter()
        final,learner,metrics=learning.train(env,state,updates=config["updates"],horizon=config["horizon"],budget=budget,
            config=learning.PPOConfig(epochs=1,minibatches=1))
        jax.block_until_ready(learner)
        report["learner_wall_s_including_compilation"]=time.perf_counter()-t
        report["learning"]={k:(v.item() if hasattr(v,"item") else v) for k,v in metrics.items()}
        contracts=dict(model_abi=env.contracts,observation=dict(id="boulder_gpu_observation_v1",size=env.observation_size),
            action=dict(id="bounded_motor_rate_grip_v1",size=26),profile=config["profile"],environment=dict(task=env.task,dt=env.dt))
        learning.save_checkpoint(output/"checkpoint",learner,config=learning.PPOConfig(epochs=1,minibatches=1),contracts=contracts)
        restored,_,_=learning.load_checkpoint(output/"checkpoint",expected_contracts=contracts)
        report["checkpoint_roundtrip_exact"]=all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in
            zip(jax.tree.leaves(learner),jax.tree.leaves(restored)))
    decisions=config["nworld"]*(2*config["steps"]+2+config["updates"]*config["horizon"])
    budget.charge("policy_decisions",decisions)
    report["policy_decisions_including_warmup_and_microbenchmark"]=decisions
    report["gpu_native_intervals_submitted_including_warmup"]=config["nworld"]*(
        (2*config["steps"]+config["updates"]*config["horizon"])*env.decimation+2)
    report["gpu_interval_note"]="Submitted intervals include masked terminal padding inside a decision; simulated_seconds counts committed intervals only"
    return report


def parity(config,budget):
    """Short matched-control mechanics diagnostic, never a native route campaign."""
    import jax
    import jax.numpy as jp
    import mujoco
    import numpy as np
    from boulder_v1.gpu_env import GpuClimbingEnv,stamina_step,capture_facing
    from boulder_v1.contact import orientation_compatibility
    from boulder_v1.support import FootSupportSensor
    env=GpuClimbingEnv(1,config["profile"],collision_mode=config["collision"])
    model=env.native
    cpu=mujoco.MjData(model)
    cpu.qpos[:]=np.asarray(env.initial_data.qpos)[0]
    cpu.qvel[:]=0.
    cpu.eq_active[:]=np.asarray(env.initial_data.eq_active)[0]
    mujoco.mj_forward(model,cpu)
    gpu=env.initial_data
    step=jax.jit(env.physics)
    forward=jax.jit(env.forward)
    measure=jax.jit(lambda d:env.measure(d,jp.broadcast_to(env.source_holds,(1,4)),
        jp.broadcast_to(env.source_holds,(1,4)),jp.full(1,-1)))
    stamina_cpu=np.ones((1,2)); stamina_gpu=jp.ones((1,2)); rows=[]
    def cpu_measure(data):
        loads=np.zeros(2)
        for hand in range(2):
            ids=np.flatnonzero(np.asarray(env.eq_hands)==hand)
            mask=(data.efc_type[:data.nefc]==int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))&np.isin(data.efc_id[:data.nefc],ids)
            loads[hand]=np.linalg.norm(data.efc_force[:data.nefc][mask])
        force=np.zeros((2,len(env.holds))); count=np.zeros((4,len(env.holds)),int)
        for i,contact in enumerate(data.contact):
            geoms=(int(contact.geom1),int(contact.geom2)); wrench=np.zeros(6)
            mujoco.mj_contactForce(model,data,i,wrench)
            for l,g in enumerate(np.asarray(env.effector_geoms)):
                if g not in geoms: continue
                other=geoms[0] if geoms[1]==g else geoms[1]
                hits=np.flatnonzero(np.asarray(env.hold_geoms)==other)
                if not len(hits): continue
                h=int(hits[0]); count[l,h]+=1
                if l>=2: force[l-2,h]+=wrench[0]
        feet=FootSupportSensor().measure(model,data,env.scene,fresh=False)
        return loads,force,count,np.asarray([feet[l].tangential_speed for l in env.limbs[2:]]),np.asarray([
            feet[l].friction_utilization for l in env.limbs[2:]])
    def device_gate(d,stamina):
        desired=jp.broadcast_to(env.source_holds,(1,4))
        gap=env._gap(d,desired)
        sites=d.site_xpos[:,env.effectors]
        targets=d.site_xpos[jp.arange(1)[:,None],env.hold_sites[jp.arange(4),desired]]
        vel=env._point_velocity(d,jp.broadcast_to(env.effector_bodies,(1,4)),sites,jp.arange(1)[:,None])
        orientation=capture_facing(d.site_xmat[:,env.effectors],
            d.site_xmat[jp.arange(1)[:,None],env.hold_sites[jp.arange(4),desired]])
        candidate=env.forward(d.replace(eq_active=env.initial_data.eq_active))
        cm=measure(candidate)
        gate=(jp.linalg.norm(sites-targets,axis=-1)<=.001)&(jp.linalg.norm(vel,axis=-1)<=.05)
        gate &= (orientation>=np.cos(np.pi/6))&(gap>-.001)&(gap<=.001)
        gate=gate[:,:2]&(cm.hand_rows==3)&(cm.hand_load<=env.grip_capacity*stamina)
        return gate,gap
    compiled_capture=jax.jit(device_gate)
    def capture_probe(endpoint,device,stamina):
        source=np.asarray(env.source_holds)
        native_gates=[]; native_gaps=[]
        candidate=mujoco.MjData(model); mujoco.mj_copyData(candidate,model,endpoint)
        candidate.eq_active[:]=np.asarray(env.initial_data.eq_active)[0]
        mujoco.mj_forward(model,candidate)
        candidate_load=cpu_measure(candidate)[0]
        for hand in range(2):
            sid=int(env.effectors[hand]); target=int(env.hold_sites[hand,source[hand]])
            jac=np.zeros((3,model.nv)); mujoco.mj_jacSite(model,endpoint,jac,None,sid)
            distance=mujoco.mj_geomDistance(model,endpoint,int(env.effector_geoms[hand]),
                int(env.hold_geoms[source[hand]]),1.,np.zeros(6))
            normal=-endpoint.site_xmat[sid].reshape(3,3)[:,2]
            outward=endpoint.site_xmat[target].reshape(3,3)[:,2]
            native_gaps.append(distance)
            native_gates.append(np.linalg.norm(endpoint.site_xpos[sid]-endpoint.site_xpos[target])<=.001
                and np.linalg.norm(jac@endpoint.qvel)<=.05 and orientation_compatibility(normal,outward)>=np.cos(np.pi/6)
                and -.001<distance<=.001 and candidate_load[hand]<=env.grip_capacity*stamina_cpu[0,hand])
        gates,gaps=compiled_capture(device,stamina)
        return np.asarray(native_gates),np.asarray(gates)[0],np.asarray(native_gaps),np.asarray(gaps)[0,:2]
    def contact_difference(native_data,device_data):
        native={}
        for index,c in enumerate(native_data.contact):
            key=tuple(sorted((int(c.geom1),int(c.geom2)))); wrench=np.zeros(6)
            mujoco.mj_contactForce(model,native_data,index,wrench)
            old=native.get(key,dict(count=0,normal_force_N=0.,minimum_distance_m=float(c.dist)))
            native[key]=dict(count=old["count"]+1,normal_force_N=old["normal_force_N"]+float(wrench[0]),
                minimum_distance_m=min(old["minimum_distance_m"],float(c.dist)))
        p=device_data._impl
        count=int(np.asarray(p.nacon).reshape(-1)[0]); geoms=np.asarray(p.contact__geom)[:count]
        adr=np.asarray(p.contact__efc_address)[:count,0]; forces=np.asarray(p.efc__force)[0]
        distances=np.asarray(p.contact__dist)[:count]; gpu={}
        for index,pair in enumerate(geoms):
            key=tuple(sorted(map(int,pair))); force=float(forces[adr[index]:adr[index]+4].sum()) if adr[index]>=0 else 0.
            old=gpu.get(key,dict(count=0,normal_force_N=0.,minimum_distance_m=float(distances[index])))
            gpu[key]=dict(count=old["count"]+1,normal_force_N=old["normal_force_N"]+force,
                minimum_distance_m=min(old["minimum_distance_m"],float(distances[index])))
        differences=[]
        for pair in sorted(set(native)|set(gpu)):
            if native.get(pair,{}).get("count",0)!=gpu.get(pair,{}).get("count",0):
                differences.append(dict(geoms=[model.geom(i).name for i in pair],native=native.get(pair),gpu=gpu.get(pair)))
        return differences
    recaptured=False
    for tick in range(min(config["steps"],256)):
        # Identical externally supplied controls isolate solver drift from controller drift.
        control=np.clip((np.asarray(env.kp)*(np.asarray(env._initial_q)[7:]-cpu.qpos[7:])
            -np.asarray(env.kd)*cpu.qvel[6:]+cpu.qfrc_bias[6:])/np.asarray(env.gear),-1,1)
        control+=.001*np.sin(tick*.2+np.arange(25)); control=np.clip(control,-1,1)
        eq=cpu.eq_active.copy()
        if tick==8:
            eq[np.asarray(env.eq_hands)==1]=False
        if tick==16:
            ng,gg,_,_=capture_probe(scratch,endpoint,stamina_gpu)
            if ng[1] and gg[1]:
                eq=np.asarray(env.initial_data.eq_active)[0].copy(); recaptured=True
        cpu.eq_active[:]=eq; cpu.ctrl[:]=control
        gpu=step(gpu.replace(ctrl=jp.asarray(control[None,:],jp.float32),eq_active=jp.asarray(eq[None,:])))
        mujoco.mj_step(model,cpu)
        gm=measure(gpu)
        load,force,contacts,slip,util=cpu_measure(cpu)
        stamina_cpu=np.where(np.array([eq[np.asarray(env.eq_hands)==h].any() for h in range(2)])[None,:],
            np.maximum(0.,stamina_cpu-env.fatigue*(load[None,:]/env.grip_capacity)**2*env.dt),
            1.-(1.-stamina_cpu)*np.exp(-env.recovery*env.dt))
        stamina_gpu=stamina_step(stamina_gpu,gm.hand_load,jp.full((1,2),env.grip_capacity),gm.hand_active>0,
            env.dt,env.fatigue,env.recovery)
        endpoint=forward(gpu); em=measure(endpoint)
        scratch=mujoco.MjData(model); mujoco.mj_copyData(scratch,model,cpu); mujoco.mj_forward(model,scratch)
        end_load,end_force,end_contacts,end_slip,end_util=cpu_measure(scratch)
        ng,gg,native_gap,device_gap=capture_probe(scratch,endpoint,stamina_gpu)
        row=dict(tick=tick+1,qpos_max_abs=float(np.max(np.abs(np.asarray(gpu.qpos)[0]-cpu.qpos))),
            qvel_max_abs=float(np.max(np.abs(np.asarray(gpu.qvel)[0]-cpu.qvel))),
            torque_max_abs=float(np.max(np.abs(np.asarray(gpu.qfrc_actuator)[0]-cpu.qfrc_actuator))),
            applied_hand_load_max_abs=float(np.max(np.abs(np.asarray(gm.hand_load)[0]-load))),
            endpoint_hand_load_max_abs=float(np.max(np.abs(np.asarray(em.hand_load)[0]-end_load))),
            applied_foot_normal_max_abs=float(np.max(np.abs(np.asarray(gm.foot_force)[0]-force))),
            endpoint_foot_normal_max_abs=float(np.max(np.abs(np.asarray(em.foot_force)[0]-end_force))),
            applied_contact_count_match=bool(np.array_equal(np.asarray(gm.contacts)[0],contacts)),
            endpoint_contact_count_match=bool(np.array_equal(np.asarray(em.contacts)[0],end_contacts)),
            applied_contact_pair_match=bool(np.array_equal(np.asarray(gm.contacts)[0]>0,contacts>0)),
            endpoint_contact_pair_match=bool(np.array_equal(np.asarray(em.contacts)[0]>0,end_contacts>0)),
            slip_max_abs=float(max(np.max(np.abs(np.asarray(gm.foot_slip)[0].max(axis=1)-slip)),
                np.max(np.abs(np.asarray(em.foot_slip)[0].max(axis=1)-end_slip)))),
            friction_utilization_max_abs=float(max(np.max(np.abs(np.asarray(gm.foot_utilization)[0].max(axis=1)-util)),
                np.max(np.abs(np.asarray(em.foot_utilization)[0].max(axis=1)-end_util)))),
            capture_admission_match=bool(np.array_equal(ng,gg)),native_capture_admissible=ng.tolist(),
            gpu_capture_admissible=gg.tolist(),hand_signed_gap_max_abs=float(np.max(np.abs(native_gap-device_gap))),
            stamina_max_abs=float(np.max(np.abs(np.asarray(stamina_gpu)-stamina_cpu))),
            supporting_hold_decisions_match=bool(np.array_equal((np.asarray(gm.foot_force)[0]>5.),force>5.) and
                np.array_equal((np.asarray(em.foot_force)[0]>5.),end_force>5.)),
            equality_activation_match=bool(np.array_equal(np.asarray(gpu.eq_active)[0],cpu.eq_active)))
        if not row["applied_contact_count_match"]: row["applied_contact_differences"]=contact_difference(cpu,gpu)
        if not row["endpoint_contact_count_match"]: row["endpoint_contact_differences"]=contact_difference(scratch,endpoint)
        rows.append(row)
    limits=dict(qpos_max_abs=.002,qvel_max_abs=.05,torque_max_abs=.001,
        applied_hand_load_max_abs=20.,endpoint_hand_load_max_abs=20.,applied_foot_normal_max_abs=30.,
        endpoint_foot_normal_max_abs=30.,stamina_max_abs=1e-4,slip_max_abs=.001,
        friction_utilization_max_abs=.02,hand_signed_gap_max_abs=.0002)
    maximum={k:max(r[k] for r in rows) for k in limits}
    return dict(backend="mjx-warp",model=env.identity,native_intervals=budget.actual["native_intervals"],
        gpu_physics_intervals=len(rows),matched_control=True,release_at_native_tick=9,
        tolerance=limits,maximum_errors=maximum,tolerances_passed=all(maximum[k]<=v for k,v in limits.items()),
        all_contact_counts_match=all(r["applied_contact_count_match"] and r["endpoint_contact_count_match"] for r in rows),
        all_equality_activations_match=all(r["equality_activation_match"] for r in rows),
        all_contact_pairs_match=all(r["applied_contact_pair_match"] and r["endpoint_contact_pair_match"] for r in rows),
        all_capture_admission_decisions_match=all(r["capture_admission_match"] for r in rows),
        all_supporting_hold_decisions_match=all(r["supporting_hold_decisions_match"] for r in rows),
        recapture_at_tick_17_admitted=recaptured,
        rows=rows,physical_qualification=False,
        limitation="Short matched-control source release/recapture-gate diagnostic; no transfer/route qualification")


def worker(request,supervisor=None):
    from scripts import gpu_budget as gate
    supervisor = gate.Supervisor() if supervisor is None else supervisor
    request = Path(request).absolute()
    job = json.loads(request.read_text())
    if request != supervisor.directory / job["id"] / "request.json":
        raise ValueError("Noncanonical GPU request")
    budget = gate.prove_worker(job, supervisor)
    output = request.parent
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_PYTHON_CLIENT_MEM_FRACTION="0.30", JAX_PLATFORMS="cuda", PYTHONDONTWRITEBYTECODE="1",
        WARP_CACHE_PATH=str(supervisor.directory / "cache"), JAX_COMPILATION_CACHE_DIR=str(supervisor.directory / "jax-cache"))
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
    try:
        import mujoco
        original = mujoco.mj_step
        def native(model, data, *args, **kwargs):
            if job["config"]["mode"] != "parity" or args or kwargs:
                raise RuntimeError("Only bounded matched parity native intervals authorized")
            budget.charge("native_intervals")
            return original(model, data)
        mujoco.mj_step = mujoco._functions.mj_step = native
        if job["config"]["mode"] == "compat":
            result = compatibility(job["config"])
        elif job["config"]["mode"] == "parity":
            result = parity(job["config"],budget)
        elif job["config"]["mode"] in ("benchmark","train_smoke"):
            if job["config"]["backend"] != "mjx-warp":
                raise ValueError("Full environment/learner currently uses selected MJX-Warp stack")
            result = benchmark(job["config"],budget,output)
        else:
            raise ValueError("Experiment mode not implemented yet")
        supervisor.verify_old_accounts()
        gate.base.write(output / "result.json", result | dict(complete=True,
            actual_resources=budget.actual,requirements_sha256=gate.base.sha(ROOT/"requirements-gpu.lock"),
            resource_counter_scope="native_intervals is CPU oracle intervals; GPU intervals are separately reported",
            scope="Bounded local diagnostic, not native climbing qualification"))
        return 0
    except BaseException as exc:
        gate.base.write(output / "failure.json", dict(complete=False, error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(), actual_resources=budget.actual))
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    raise SystemExit(worker(parser.parse_args().worker))
