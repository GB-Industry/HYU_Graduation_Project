#!/usr/bin/env python3
"""One shared, user-granted Native/contact and sustained local PPO account."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
from scripts import gpu_budget as gpu

AUTH=ROOT/"configs/macro2_local_learning_authorization_v3.json"
RUNS=ROOT/"outputs/macro2-local-learning-v3"


def json_value(v):
    from dataclasses import fields,is_dataclass
    from collections.abc import Mapping
    if is_dataclass(v):return {f.name:json_value(getattr(v,f.name)) for f in fields(v)}
    if isinstance(v,Mapping):return {k:json_value(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [json_value(x) for x in v]
    return v.tolist() if hasattr(v,"tolist") else v


class Supervisor(gpu.Supervisor):
    authorization_id="macro2-local-learning-v3"
    canonical_directory=RUNS
    canonical_authorization=AUTH
    worker_script=Path(__file__).resolve()

    def __init__(self,directory=RUNS,authorization=AUTH):
        self.directory,self.authorization=Path(directory).absolute(),Path(authorization).absolute()
        self.rules=r=json.loads(self.authorization.read_text())
        if (r.get("authorization_id")!=self.authorization_id or r.get("approval",{}).get("approved") is not True
                or r.get("approval",{}).get("by")!="user" or r.get("substantial_rl_authorized") is not True
                or r.get("native_authorized") is not True or r.get("gpu_physics_authorized") is not True
                or r.get("cloud_authorized") is not False or r.get("cost_usd")!=0):
            raise ValueError("Require the new explicitly approved local learning grant")
        for key,ceiling in dict(aggregate_runtime_s=21600,per_job_runtime_s=1800,native_per_job_runtime_s=900,
                native_episode_starts=8,max_workers=1,max_application_processes=2,
                aggregate_cpu_tree_rss_bytes=4*1024**3,gpu_vram_bytes=5*1024**3,max_nworld=256).items():
            if type(r.get(key)) is not int or not 0<r[key]<=ceiling:raise ValueError("Invalid grant cap: "+key)
        if r.get("cleanup_reserve_s")!=5 or r.get("gpu_capacity_reserve_bytes",0)<1024**3:
            raise ValueError("Require cleanup and GPU capacity reserves")
        if self.directory!=self.directory.resolve() or self.authorization!=self.authorization.resolve():
            raise ValueError("Require canonical grant/account")
        if r.get("unit_test_only"):
            if not all(p.is_relative_to("/tmp/opencode") for p in (self.directory,self.authorization)):
                raise ValueError("Synthetic account must be temporary")
        elif (self.directory!=RUNS or self.authorization!=AUTH or r.get("worktree")!=str(ROOT)
                or r.get("runs")!=str(RUNS.relative_to(ROOT))):raise ValueError("Wrong new account paths")
        if not r.get("old_account_sha256"):raise ValueError("Require historical byte pins")

    def validate_config(self,config):
        allowed={"mode","style","profile","nworld","horizon","updates","seed","task","method","resume",
            "learning_rate","initial_std","epochs","minibatches","eval_steps","edge_variant","warm_start","progress_reward","gamma","baseline","residual_scale","support_bank","demonstrations","bc_updates","lift_clearance","lift_target_tolerance"}
        if not isinstance(config,dict) or set(config)-allowed or config.get("mode") not in ("native","parity","runtime","train","evaluate","demonstrations"):
            raise ValueError("Unknown bounded campaign configuration")
        c=dict(style="toe",profile="baseline",nworld=64,horizon=128,updates=32,seed=0,task="stance",method="scratch",
            resume=None,learning_rate=.0001,initial_std=.025,epochs=2,minibatches=2,eval_steps=512,edge_variant="tilt",
            warm_start=False,progress_reward=False,gamma=.99,baseline="zero",residual_scale=.1,support_bank=False,demonstrations=None,bc_updates=0,lift_clearance=.002,lift_target_tolerance=0.)|config
        for key,lo,hi in (("nworld",1,256),("horizon",1,128),("updates",1,256),("seed",0,100000),
                ("epochs",1,4),("minibatches",1,4),("eval_steps",1,3000)):
            if type(c[key]) is not int or not lo<=c[key]<=hi:raise ValueError("Invalid knob: "+key)
        if (c["style"] not in ("toe","inside","outside","yaw") or c["profile"] not in gpu.PROFILES
                or c["task"] not in ("stance","liftoff","transfer","route") or c["method"] not in ("scratch","bc_initialized","residual","zero","reference")
                or not 0<c["learning_rate"]<=.001 or not 0<c["initial_std"]<=.1
                or c["nworld"]*c["horizon"]%c["minibatches"]):raise ValueError("Invalid task/learner settings")
        if c["resume"] is not None and (not isinstance(c["resume"],dict) or set(c["resume"])!={"job","checkpoint"}):
            raise ValueError("Resume must identify a sealed producer/checkpoint")
        if c["mode"]=="native" and c["profile"]!="baseline":raise ValueError("Matched Native protocol is BASE only")
        if c["method"] in ("zero","reference") and c["mode"] not in ("evaluate","demonstrations"):raise ValueError("Nonlearning comparator never trains")
        if c["baseline"] not in ("zero","reference","ik"):raise ValueError("Unknown baseline")
        if c["edge_variant"] not in ("tilt","overlap"):raise ValueError("Unknown actual edge geometry variant")
        if any(type(c[k]) is not bool for k in ("warm_start","progress_reward","support_bank")) or not 0<c["gamma"]<=1:
            raise ValueError("Invalid source/reward/discount curriculum")
        if not 0<c["residual_scale"]<=1:raise ValueError("Invalid residual action authority")
        if c["lift_clearance"] not in (.002,.02):raise ValueError("Use declared prefix or whole-shoe liftoff criterion")
        if c["lift_target_tolerance"] not in (0.,.01):raise ValueError("Use unlocalized prefix or explicit 10mm hover target")
        if c["support_bank"] and c["task"] not in ("liftoff","transfer"):raise ValueError("Support bank only qualified for foot experiments")
        if type(c["bc_updates"]) is not int or not 0<=c["bc_updates"]<=500:raise ValueError("Invalid BC update cap")
        if (c["method"]=="bc_initialized")!=(c["demonstrations"] is not None):raise ValueError("BC requires an explicit sealed exporter")
        return c

    def quota(self,c):
        return gpu.ZERO|dict(episodes=int(c["mode"] in ("native","parity")),native_intervals=10000 if c["mode"] in ("native","parity") else 0,
            optimizer_updates=c["updates"]*c["epochs"]*c["minibatches"]+2+c["bc_updates"],
            policy_decisions=c["nworld"]*(c["horizon"]*(c["updates"]+3)+4*c["eval_steps"]))

    def reserve(self,config,runtime_cap_s=900):
        if config.get("mode") in ("native","parity") and runtime_cap_s>self.rules["native_per_job_runtime_s"]:
            raise ValueError("Native stance run exceeds 15 minutes")
        return super().reserve(config,runtime_cap_s)

    def watcher_command(self,identity):
        return [sys.executable,"-B",str(self.worker_script),"--watch",identity]


def native_stance(c,budget,output):
    """Single standalone episode; real bounded hand captures, never foot welds."""
    import mujoco
    import numpy as np
    from dataclasses import replace
    from boulder_v1.motor_cases import case_fixture
    from boulder_v1.schema import Limb
    from boulder_v1.contact_geometry import Frame,canonical_geometry
    from boulder_v1.contact_ik import solve_foot_reference
    from boulder_v1.static_state import initialize_static_reference
    from boulder_v1.static_control import execute_static_hold,StaticStartupSpec
    from scripts.audit_foot_realism import snapshot,value
    model,data,scene,profile,_,meta=case_fixture()
    directory=ROOT/"outputs/macro2-followup-v1/1956778df2aa47d1aebde24d32e75263"
    source=json.loads((directory/"result.json").read_text())["final_measurement"]
    with np.load(directory/"trajectory.npz",allow_pickle=False) as trace:pose=trace["qpos"][-1].copy()
    scene=replace(scene,start_configuration={Limb(l):h for l,h in source["contacts"].items()})
    base=mujoco.MjData(model);base.qpos[:]=pose;mujoco.mj_forward(model,base)
    solves=[]
    for side,limb,sign in (("left",Limb.LEFT_FOOT,1.),("right",Limb.RIGHT_FOOT,-1.)):
        yaw={"toe":0.,"inside":20.,"outside":-20.,"yaw":20.}[c["style"]]*sign
        roll={"toe":0.,"inside":5.,"outside":-5.,"yaw":0.}[c["style"]]*sign
        if c["edge_variant"]=="overlap":yaw=roll=0.
        a,b=np.radians([yaw,roll]);rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
        ry=np.array([[np.cos(b),0,np.sin(b)],[0,1.,0],[-np.sin(b),0,np.cos(b)]])
        gid=model.geom(side+"_foot_geom").id;sid=model.site(side+"_foot_site").id
        rotation=rz@base.geom_xmat[gid].reshape(3,3)@ry
        position=base.site_xpos[sid].copy()
        if c["edge_variant"]=="overlap" and c["style"] in ("inside","outside"):
            position+=(-1. if c["style"]=="inside" else 1.)*sign*.08*rotation[:,0]
        face=canonical_geometry(scene.region(scene.start_configuration[limb])).foot_surface_frame
        offset=model.geom_pos[gid]-model.site_pos[sid]
        if c["style"]!="toe":
            position[2]=face.position[2]-(rotation@offset)[2]+np.abs(rotation[2])@model.geom_size[gid]-2e-7
        solved=solve_foot_reference(model,pose,limb,Frame(tuple(position),tuple(map(tuple,rotation))))
        if c["style"]!="toe" and solved.converged:
            # Locate real finite-hold touch, not the lowest overhanging corner.
            scratch=mujoco.MjData(model);scratch.qpos[:]=solved.qpos;mujoco.mj_forward(model,scratch)
            gap=mujoco.mj_geomDistance(model,scratch,gid,model.geom("geom_"+scene.start_configuration[limb]).id,1.,None)
            position[2]-=float(gap)+2e-7
            solved=solve_foot_reference(model,solved.qpos,limb,Frame(tuple(position),tuple(map(tuple,rotation))))
        solves.append(dict(limb=limb.value,converged=solved.converged,position_error=solved.position_error,
            orientation_error=solved.orientation_error,requested_yaw_deg=yaw,requested_roll_deg=roll))
        if not solved.converged:return dict(complete=True,style=c["style"],integrated=False,IK=solves,reason="IK did not converge")
        pose=np.asarray(solved.qpos)
    try:reference,manager=initialize_static_reference(model,data,scene,profile,pose,scene.start_configuration)
    except ValueError as exc:return dict(complete=True,style=c["style"],integrated=False,IK=solves,reason=str(exc))
    rows=[]
    def observe(row,observed_model,observed_data):
        if row.get("interval_index",0)%10==0 and len(rows)<501:
            mujoco.mj_forward(observed_model,observed_data)
            measurement=snapshot(observed_model,observed_data)
            measurement.update(time_s=float(observed_data.time),force_epoch="fresh_endpoint_copy_not_applied_interval")
            rows.append(value(measurement))
    budget.charge("episodes")
    with budget.native_guard():
        result=execute_static_hold(model,data,scene,profile,reference,manager,duration=4.,settle=1.,score_window=1.,
            keep_samples=True,startup=StaticStartupSpec(),observer=observe)
    # Preserve every native-interval control/readiness row for effort and violations.
    gpu.base.write(output/"hold.json",json_value(result))
    return dict(complete=True,style=c["style"],edge_variant=c["edge_variant"],IK=solves,integrated=bool(result["steps"]),
        success=result["success"],status=result["status"],reason=result["reason"],steps=result["steps"],
        duration_s=result["duration_s"],measurements=rows,final=value(snapshot(model,data)) if result["steps"] else None,
        model_xml_sha256=meta["model_xml_sha256"],comparison="Same final BASE contacts/root/arms/holds; cold qvel zero; only leg targets differ")


def parity(c,budget):
    """One cold matched source episode, not a route or edging qualification."""
    import jax
    import jax.numpy as jp
    import mujoco
    import numpy as np
    from boulder_v1.gpu_env import GpuClimbingEnv
    from scripts.audit_foot_realism import snapshot,value
    env=GpuClimbingEnv(1,c["profile"]);cpu=mujoco.MjData(env.native)
    cpu.qpos[:]=np.asarray(env.initial_data.qpos)[0];cpu.qvel[:]=0.
    cpu.eq_active[:]=np.asarray(env.initial_data.eq_active)[0];cpu.ctrl[:]=np.asarray(env.preload/env.gear)
    mujoco.mj_forward(env.native,cpu)
    data=env.initial_data.replace(ctrl=jp.asarray(cpu.ctrl[None,:]))
    def replay(d):
        def interval(d,_):
            d=env.physics(d);fresh=env.forward(d)
            m=env.measure(fresh,jp.broadcast_to(env.source_holds,(1,4)),jp.broadcast_to(env.source_holds,(1,4)),jp.full(1,-1))
            return d,(d.qpos[0],m.external_world[0],m.foot_patch[0])
        return jax.lax.scan(interval,d,None,length=100)[1]
    actual=jax.tree.map(np.asarray,jax.jit(replay)(data))
    expected=[];budget.charge("episodes")
    with budget.native_guard():
        for _ in range(100):
            mujoco.mj_step(env.native,cpu)
            fresh=mujoco.MjData(env.native);mujoco.mj_copyData(fresh,env.native,cpu);mujoco.mj_forward(env.native,fresh)
            s=snapshot(env.native,fresh)
            vectors=np.concatenate((np.asarray(s["hand_equality_world_N"])+s["hand_collision_world_N"],s["feet_world_N"]),axis=0)
            expected.append((cpu.qpos.copy(),vectors,s))
    position=float(np.max(np.abs(actual[0]-np.stack([r[0] for r in expected]))))
    force=float(np.max(np.abs(actual[1]-np.stack([r[1] for r in expected]))))
    return dict(complete=True,native_intervals=100,simulated_duration_s=.2,position_max_abs=position,
        signed_external_force_max_abs_N=force,tolerances=dict(position=.002,force_N=30.),
        tolerances_passed=position<=.002 and force<=30.,final_native=value(expected[-1][2]),
        final_GPU_external_world_N=actual[1][-1].tolist(),final_GPU_patch=actual[2][-1].tolist(),
        scope="Single fresh source/preload transient, same model/control; Native default CCD vs GPU analytic box; NOT loaded edging parity")


def train(c,budget,output,supervisor):
    import jax
    import jax.numpy as jp
    import numpy as np
    from boulder_v1.gpu_env import GpuClimbingEnv
    from boulder_v1 import gpu_learning as learning
    env=GpuClimbingEnv(c["nworld"],c["profile"],task=c["task"],warm_start=c["warm_start"],progress_reward=c["progress_reward"],support_bank=c["support_bank"],lift_clearance=c["lift_clearance"],lift_target_tolerance=c["lift_target_tolerance"])
    cfg=learning.PPOConfig(mode="scratch" if c["method"] in ("zero","reference") else c["method"],learning_rate=c["learning_rate"],initial_std=c["initial_std"],
        epochs=c["epochs"],minibatches=c["minibatches"],gamma=c["gamma"],residual_scale=c["residual_scale"])
    contracts=dict(model_abi={k:env.identity[k] for k in ("model_xml_sha256","nq","nv","nu")},
        observation=dict(id=env.contracts["abi"]+":observation",size=env.observation_size),
        action=dict(id=env.contracts["abi"]+":action",size=26),profile=c["profile"],environment=env.contracts|dict(task=c["task"]))
    baseline=(lambda obs:jp.zeros((obs.shape[0],26))) if c["method"]=="residual" else None
    if baseline is not None:contracts["baseline"]={"id":"zero_reference_rate_PD_v1","scope":"stationary stance baseline, NOT historical transfer teacher"}
    if (c["method"]=="reference" or c["method"]=="residual" and c["baseline"]=="reference") and c["baseline"]!="ik":
        # Author bounded motor-reference targets from the old trace, NOT physics
        # replay or accepted demonstrations. Only fresh GPU execution can qualify.
        path=ROOT/"outputs/macro2-followup-v1/1956778df2aa47d1aebde24d32e75263/trajectory.npz"
        with np.load(path,allow_pickle=False) as trace:
            times=np.arange(0.,14.0001,.02)
            interpolate=lambda name,start:np.stack([np.interp(times,trace["time_s"],trace[name][:,j]) for j in range(start,trace[name].shape[1])],axis=1)
            q=interpolate("qpos",7);v=interpolate("qvel",6);torque=interpolate("ctrl",0)*np.asarray(env.gear)
        kp,kd=np.asarray(env.kp),np.asarray(env.kd);reference=np.asarray(env._initial_reference)[0].copy();bank=[]
        for i,t in enumerate(times):
            blend=np.clip(t/.2,0.,1.);blend=blend*blend*(3.-2.*blend)
            ff=(1.-blend)*np.asarray(env.preload)+blend*np.asarray(env.stance_feedforward)
            if env.unload_banks is not None:
                u=np.clip((t-2.02)/2.,0.,1.);u=u*u*(3.-2.*u)
                ff=ff+u*(np.asarray(env.unload_banks[2])-np.asarray(env.stance_feedforward))
            reference=(kp*q[i]+kd*v[i]+torque[i]-ff+kd/.02*reference)/(kp+kd/.02)
            reference=np.clip(reference,np.asarray(env.ranges)[:,0]+.02,np.asarray(env.ranges)[:,1]-.02);bank.append(reference.copy())
        bank=jp.asarray(np.stack(bank),jp.float32);lo,hi=env.observation_layout["reference"];age=env.observation_layout["age"][0]
        def baseline(obs):
            index=jp.clip(jp.floor(obs[:,age]/.02).astype(jp.int32),0,bank.shape[0]-1)
            rate=jp.clip(2.*(bank[index]-obs[:,lo:hi])/.02,-1.,1.)
            return jp.concatenate((rate,jp.zeros((obs.shape[0],1))),axis=1)
        contracts["baseline"]={"id":"record_authored_inverse_PD_reference_bank_v2","reference_ROM_margin_rad":.02,"source_sha256":gpu.base.sha(path),
            "scope":"Bounded motor-reference rates only, free root and ordinary feet; NOT torque/state/attachment playback or prequalified demonstrations"}
        if c["support_bank"]:contracts["baseline"]["id"]="record_authored_inverse_PD_reference_bank_v3_support_aware"
    if c["baseline"]=="ik" and c["method"] in ("reference","residual"):
        import mujoco
        from boulder_v1.contact_ik import solve_foot_reference
        from boulder_v1.contact_geometry import Frame
        from boulder_v1.schema import Limb
        seed=env.warm_seed if env.warm_seed is not None else env.reset()
        data=mujoco.MjData(env.native);data.qpos[:]=np.asarray(seed.data.qpos)[0]
        # Normalize only this disposable float32-to-float64 IK authoring copy.
        # No live/device pose, limit, warmup or integration state is projected.
        data.qpos[3:7]/=np.linalg.norm(data.qpos[3:7]);mujoco.mj_forward(env.native,data)
        authoring_pose=data.qpos.copy()
        position=data.site("left_foot_site").xpos.copy();position[2]+=.05
        rotation=data.geom("left_foot_geom").xmat.reshape(3,3).copy()
        solved=solve_foot_reference(env.native,data.qpos,Limb.LEFT_FOOT,Frame(tuple(position),tuple(map(tuple,rotation))))
        if not solved.converged:raise ValueError("Offline liftoff-reference IK failed")
        data.qpos[:]=solved.qpos;mujoco.mj_forward(env.native,data)
        initial=np.asarray(seed.reference)[0].copy();target=initial.copy()
        leg=np.array([env.native.joint(int(j)).name.startswith(("left_hip","left_knee","left_ankle")) for j in env.native.actuator_trnid[:,0]])
        # Author motor references for a free leg. All forces still come from the
        # unchanged bounded impedance motors, ordinary collision and hand owner.
        ff=env.unload_banks[2] if env.unload_banks is not None else env.stance_feedforward
        wanted=np.asarray(solved.qpos)[7:]+(data.qfrc_bias[6:]-np.asarray(ff))/np.asarray(env.kp)
        target[leg]=np.clip(wanted,np.asarray(env.ranges)[:,0]+.02,np.asarray(env.ranges)[:,1]-.02)[leg]
        initial_ref,target_ref,leg=jp.asarray(initial),jp.asarray(target),jp.asarray(leg)
        age=env.observation_layout["age"][0];lo,hi=env.observation_layout["reference"];reference_start_s=float(np.asarray(seed.ticks)[0])*env.dt
        def baseline(obs):
            t=jp.clip((obs[:,age]-reference_start_s-(2. if c["support_bank"] else 0.))/3.,0.,1.);blend=t*t*t*(10.-15.*t+6.*t*t)
            desired=initial_ref+blend[:,None]*(target_ref-initial_ref)
            action=jp.clip(2.*(desired-obs[:,lo:hi])/.2,-1.,1.)*leg
            return jp.concatenate((action,jp.zeros((obs.shape[0],1))),axis=1)
        contracts["baseline"]={"id":"offline_IK_free_leg_reference_v1","rise_reference_m":.05,"duration_s":3.,
            "scope":"Once-per-model FK/IK-authored reference targets; actual GPU execution, no root/support-force injection or foot attachments"}
        if c["support_bank"]:contracts["baseline"].update(id="offline_IK_free_leg_reference_v2",unload_wait_s=2.)
        if c["task"]=="transfer":
            goal=data.site_xpos[int(env.hold_sites[2,int(env.target_holds[2])])].copy();goal[2]-=.0003
            from boulder_v1.target_control import foot_waypoints
            # A source-only lift height can lie BELOW a higher destination.
            _,cross,_=foot_waypoints(position-np.array([0.,0.,.05]),goal+np.array([0.,0.,.0003]))
            position[2]=cross[2]
            result=solve_foot_reference(env.native,authoring_pose,Limb.LEFT_FOOT,
                Frame(tuple(position),tuple(map(tuple,rotation))))
            if not result.converged:raise ValueError("Offline high transit waypoint IK failed; not a task infeasibility proof")
            data.qpos[:]=result.qpos;mujoco.mj_forward(env.native,data)
            wanted=np.asarray(result.qpos)[7:]+(data.qfrc_bias[6:]-np.asarray(ff))/np.asarray(env.kp)
            high=np.asarray(initial_ref).copy()
            high[np.asarray(leg)]=np.clip(wanted,np.asarray(env.ranges)[:,0]+.02,np.asarray(env.ranges)[:,1]-.02)[np.asarray(leg)]
            target_ref=jp.asarray(high)
            references=[np.asarray(initial_ref),np.asarray(target_ref)]
            for point in (cross,goal):
                result=solve_foot_reference(env.native,data.qpos,Limb.LEFT_FOOT,Frame(tuple(point),tuple(map(tuple,rotation))))
                if not result.converged:raise ValueError("Offline transfer waypoint IK failed")
                data.qpos[:]=result.qpos;mujoco.mj_forward(env.native,data)
                wanted=np.asarray(result.qpos)[7:]+(data.qfrc_bias[6:]-np.asarray(ff))/np.asarray(env.kp)
                reference=np.asarray(initial_ref).copy()
                reference[np.asarray(leg)]=np.clip(wanted,np.asarray(env.ranges)[:,0]+.02,np.asarray(env.ranges)[:,1]-.02)[np.asarray(leg)]
                references.append(reference)
            knots=jp.asarray(np.stack(references));wait=2. if c["support_bank"] else 0.
            def baseline(obs):
                age_s=obs[:,age]-reference_start_s-wait;desired=jp.broadcast_to(knots[0],(obs.shape[0],25))
                for index,(begin,duration) in enumerate(((0.,3.),(3.,3.),(6.,2.))):
                    t=jp.clip((age_s-begin)/duration,0.,1.);b=t*t*t*(10.-15.*t+6.*t*t)
                    desired=desired+b[:,None]*(knots[index+1]-knots[index])
                return jp.concatenate((jp.clip(2.*(desired-obs[:,lo:hi])/.2,-1.,1.)*leg,jp.zeros((obs.shape[0],1))),axis=1)
            contracts["baseline"].update(id="offline_IK_transfer_reference_v1",waypoints="lift/cross/lower, 3/3/2 seconds after unload",
                landing_reference_compression_m=.0003)
    learner=learning.init_learner(env.observation_size,seed=c["seed"],config=cfg)
    demonstrations=None;bc_metrics=None
    if c["demonstrations"]:
        spec=c["demonstrations"]
        if not isinstance(spec,dict) or set(spec)!={"job","manifest"} or Path(spec["manifest"]).name!=spec["manifest"]:
            raise ValueError("Require canonical sealed demonstration producer")
        producer=supervisor.get(spec["job"]);manifest=Path(producer["output"])/spec["manifest"]
        if producer["state"]!="succeeded" or gpu.base.sha(manifest)!=producer["details"]["files"].get(spec["manifest"]):
            raise ValueError("Demonstration producer/hash mismatch")
        demo_contracts=json.loads(manifest.read_text())["contracts"]
        check=("observation","action") if c["mode"]=="evaluate" and not c["bc_updates"] else ("model_abi","observation","action","profile")
        if any(demo_contracts[k]!=contracts[k] for k in check):
            raise ValueError("Demonstrations do not match current motor ABI/model/profile")
        demonstrations=learning.load_demonstrations(manifest,expected_contracts=demo_contracts)
        contracts["demonstrations"]={"manifest_sha256":demonstrations.manifest_sha256,"producer":spec["job"],
            "task":demo_contracts["environment"]["task"],"qualification":"GPU sampled physical success only; not Native qualification"}
    if c["resume"]:
        parent=supervisor.get(c["resume"]["job"]);name=c["resume"]["checkpoint"]
        if parent["state"]!="succeeded" or Path(name).name!=name:raise ValueError("Require sealed successful producer")
        path=Path(parent["output"])/name
        for file in ("manifest.json","state.npz"):
            if gpu.base.sha(path/file)!=parent["details"]["files"].get(name+"/"+file):raise ValueError("Resume artifact changed")
        previous=json.loads((path/"manifest.json").read_text())["contracts"]
        cross_profile=c["mode"]=="evaluate" and previous["profile"]!=c["profile"]
        if (any(previous[k]!=contracts[k] for k in ("observation","action"))
                or not cross_profile and any(previous[k]!=contracts[k] for k in ("model_abi","profile"))
                or cross_profile and any(previous["model_abi"][k]!=contracts["model_abi"][k] for k in ("nq","nv","nu"))
                or previous.get("baseline")!=contracts.get("baseline")):
            raise ValueError("Transfer resume model/observation/action/profile mismatch")
        learner,restored,_=learning.load_checkpoint(path,expected_contracts=previous)
        if restored.mode!=cfg.mode:raise ValueError("Do not silently switch learner method")
        if cross_profile:contracts["evaluation_transfer"]=dict(training_profile=previous["profile"],training_model_abi=previous["model_abi"],
            scope="Frozen learned policy on another declared morphology; no retraining or Native qualification")
        # Explicit stage/hyperparameter continuation; optimizer and normalization persist.
    if c["bc_updates"]:
        learner,bc_metrics=learning.bc_initialize(learner,demonstrations,updates=c["bc_updates"],budget=budget,config=cfg)
    initial_steps=int(learner.environment_transitions);initial_updates=int(learner.step)
    initial_accepted=int(learner.accepted);initial_rejected=int(learner.rejected)
    state=env.reset();jax.block_until_ready(state)
    kernels=learning.training_kernels(env,c["horizon"],cfg,baseline)
    metrics=[];start=time.monotonic()
    if c["mode"]=="train":
        with (output/"metrics.jsonl").open("x") as log:
            for index in range(c["updates"]):
                live=supervisor.get(output.name)
                if gpu.base.clock()-live["started_clock"]>=live["runtime_cap_s"]-180.:
                    break  # Leave measured headroom for checkpoint/evaluation/cleanup.
                budget.charge("policy_decisions",c["nworld"]*c["horizon"])
                state,learner,m=learning.train(env,state,updates=1,horizon=c["horizon"],budget=budget,
                    learner=learner,config=cfg,baseline=baseline,kernels=kernels,demonstrations=demonstrations)
                m=jax.tree.map(lambda x:x.tolist() if hasattr(x,"tolist") else x,jax.device_get(m))
                row=m|dict(cycle=index,wall_s=time.monotonic()-start,total_RL_transitions=int(learner.environment_transitions),
                    total_optimizer_attempts=int(learner.step))
                metrics.append(row);log.write(json.dumps(row,allow_nan=False)+"\n");log.flush();os.fsync(log.fileno())
                if not m["proposals_finite"]:raise RuntimeError("Nonfinite PPO proposal")
                if (index+1)%16==0 or index+1==c["updates"]:
                    learning.save_checkpoint(output/f"checkpoint-{int(learner.rollouts):010d}",learner,config=cfg,contracts=contracts,
                        curriculum=dict(stage=c["task"],completed_rollouts=int(learner.rollouts)))
        checkpoint=output/f"checkpoint-{int(learner.rollouts):010d}"
        if metrics and not checkpoint.exists():
            learning.save_checkpoint(checkpoint,learner,config=cfg,contracts=contracts,
                curriculum=dict(stage=c["task"],completed_rollouts=int(learner.rollouts)))
    # Free rollout state before evaluation and reuse exactly one evaluation input.
    del state,kernels
    def evaluate(s):
        def interval(current,_):
            active=~current.done
            action=(jp.zeros((env.nworld,26)) if c["method"]=="zero" else baseline(current.obs) if c["method"]=="reference"
                else learning.infer(learner,current.obs,config=cfg,baseline=baseline))
            after=env.step(current,action);endpoint=env.forward(after.data)
            m=env.measure(endpoint,after.assigned,after.goals,after.moving)
            effort=jp.sum(jp.square(endpoint.qfrc_actuator[:,6:]/env.gear)*env.upper_mask,axis=-1)
            jerks=(after.filtered_acceleration-current.filtered_acceleration)/jp.maximum(after.elapsed[:,None],env.dt)
            elbow=endpoint.qpos[:,jp.array([int(env.native.joint(side+"_elbow").qposadr[0]) for side in ("left","right")])]
            bw=float(-env.native.body_subtreemass[env.root_body]*env.native.opt.gravity[2])
            from boulder_v1.foot_realism import shoe_orientation
            yaw,_,valid=shoe_orientation(endpoint.geom_xmat[:,env.effector_geoms[2:]],xp=jp)
            normal=jp.sum(m.foot_force,axis=-1);side=m.foot_patch[:,:,0]*jp.array([1.,-1.])
            edge=(((m.foot_patch[:,:,5]>=.7)&(side>=.5))|((m.foot_patch[:,:,6]>=.7)&(side<=-.5)))&(normal>5.)
            local=m.foot_patch[:,:,:3]*env.sizes[env.effector_geoms[2:]]
            points=endpoint.geom_xpos[:,env.effector_geoms[2:]]+jp.einsum("nfij,nfj->nfi",endpoint.geom_xmat[:,env.effector_geoms[2:]],local)
            centroid=jp.sum(points*normal[:,:,None],axis=1)/jp.maximum(jp.sum(normal,axis=1)[:,None],1e-12)
            sampled=jp.stack((effort,jp.sum(m.hand_load,axis=1),jp.sum(m.external_world[:,:2,2],axis=1)/bw,
                jp.sum(m.external_world[:,2:,2],axis=1)/bw,jp.sum(jp.square(jerks),axis=1),jp.mean(elbow,axis=1),
                jp.sum(edge,axis=1),jp.sum(edge&(jp.abs(yaw)>=15.)&valid,axis=1),
                endpoint.subtree_com[:,env.root_body,1]-centroid[:,1],endpoint.xpos[:,env.native.body("pelvis").id,1]-centroid[:,1]),axis=-1)
            events=jp.stack((jp.any(after.separated&~current.separated,axis=1),
                jp.any((after.support_ticks[:,2:]>0)&(current.support_ticks[:,2:]==0)&after.separated[:,2:],axis=1)&(env.task!="liftoff"),
                jp.any(after.assigned[:,2:]!=current.assigned[:,2:],axis=1),after.skill_complete&~current.skill_complete),axis=-1)
            records=(current.obs,action) if c["mode"]=="demonstrations" else None
            return after,(jp.where(active,after.reward,0.),after.elapsed,active,after.operational_abort,
                sampled*jp.where(active,after.elapsed,0.)[:,None],events&active[:,None],records)
        final,(reward,duration,active,aborts,sampled,events,records)=jax.lax.scan(interval,s,None,length=c["eval_steps"])
        metrics=dict(return_sum=jp.sum(reward,axis=0),simulated_seconds=jp.sum(duration,axis=0),
            active_decisions=jp.sum(active,axis=0),success=final.success,failure=final.failure,
            operational_abort=jp.any(aborts,axis=0),finite=jp.all(jp.isfinite(final.obs)),
            sampled_quality_integrals=jp.sum(sampled,axis=0),events=jp.sum(events,axis=0))
        if c["mode"]=="demonstrations":metrics.update(demo_obs=records[0],demo_actions=records[1],demo_active=active)
        return final,metrics
    evaluate=jax.jit(evaluate)
    initial=env.reset();evaluation=[];reference_pose=None;demo_obs=[];demo_actions=[];demo_ids=[];splits=[[],[]]
    for repeat in range(2):
        budget.charge("policy_decisions",c["nworld"]*c["eval_steps"])
        final,m=evaluate(initial);jax.block_until_ready(m)
        from scripts.gpu_validation import validate_evaluation
        validate_evaluation(m)
        if c["mode"]=="demonstrations":
            success=np.asarray(m["success"]);active=np.asarray(m["demo_active"])
            observations=np.asarray(m["demo_obs"]);actions=np.asarray(m["demo_actions"])
            for world in np.flatnonzero(success):
                episode=repeat*c["nworld"]+int(world);mask=active[:,world]
                demo_obs.append(observations[mask,world]);demo_actions.append(actions[mask,world])
                demo_ids.append(np.full(int(mask.sum()),episode,np.int32));splits[repeat].append(episode)
        pose=np.asarray(final.data.qpos).copy()
        evaluation.append(dict(return_mean=float(jp.mean(m["return_sum"])),successes=int(jp.sum(m["success"])),
            failures=int(jp.sum(m["failure"]!=0)),failure_codes=np.asarray(m["failure"]).tolist(),
            mean_duration_s=float(jp.mean(m["simulated_seconds"])),finite=bool(m["finite"]),
            native_absolute_work_J_mean=float(jp.mean(final.work)),
            quality_integrals_mean=np.asarray(jp.mean(m["sampled_quality_integrals"],axis=0)).tolist(),
            events_sum=np.asarray(jp.sum(m["events"],axis=0)).tolist(),
            separated_worlds=int(jp.sum(jp.any(final.separated,axis=1))),
            acquired_worlds=int(jp.sum(jp.any(final.assigned[:,2:]!=env.source_holds[2:],axis=1))),
            minimum_actual_ROM_margin_rad=float(jp.min(jp.minimum(final.data.qpos[:,7:]-env.ranges[:,0],env.ranges[:,1]-final.data.qpos[:,7:]))),
            final_moving_foot_target_distance_m=float(jp.mean(jp.linalg.norm(
                final.obs[:,env.observation_layout["target_delta"][0]+6:env.observation_layout["target_delta"][0]+9],axis=-1))),
            repeated_qpos_max_abs=float(np.max(np.abs(pose-reference_pose))) if reference_pose is not None else None))
        reference_pose=pose;del final,m
    if c["mode"]=="demonstrations":
        if not all(splits):raise ValueError("No successful disjoint train/validation demonstration episodes")
        with (output/"demonstrations.npz").open("xb") as stream:
            np.savez_compressed(stream,observations=np.concatenate(demo_obs).astype(np.float32),
                actions=np.concatenate(demo_actions).astype(np.float32),episode_id=np.concatenate(demo_ids))
        demo_contracts={k:contracts[k] for k in ("model_abi","observation","action","profile","environment")}
        digest=gpu.base.sha(output/"demonstrations.npz")
        validation=dict(schema="boulder_gpu_demonstration_validation_v1",accepted=True,data_sha256=digest,contracts=demo_contracts,
            episodes={str(i):dict(physical_success=True,action_alignment_verified=True,no_scripted_attachments=True) for split in splits for i in split},
            scope="Fresh MJX-Warp liftoff/task success; obs-before and requested bounded actions from same actual scan; identical BASE seeds, not independent geometry generalization; no Native qualification")
        gpu.base.write(output/"demonstration-validation.json",validation)
        gpu.base.write(output/"demonstrations.json",dict(schema=learning.DEMONSTRATION_SCHEMA,accepted=True,
            export_kind="validated_control_demonstrations",contracts=demo_contracts,
            data=dict(file="demonstrations.npz",sha256=digest),validation=dict(file="demonstration-validation.json",sha256=gpu.base.sha(output/"demonstration-validation.json")),
            split=dict(train_episode_ids=splits[0],validation_episode_ids=splits[1]),
            collection_cost=dict(native_intervals=0,active_seconds=gpu.base.clock()-budget._started_clock,usd=0.),
            cost_scope="Active elapsed through export; exact start-to-cleanup charge is the sealed supervisor receipt",teacher=contracts.get("baseline")))
    return dict(complete=True,method=c["method"],task=c["task"],profile=c["profile"],seed=c["seed"],
        RL_transitions=int(learner.environment_transitions)-initial_steps,BC_optimizer_updates=c["bc_updates"],BC_metrics=json_value(bc_metrics),
        demonstration_episode_counts=[len(s) for s in splits],
        optimizer_attempts=int(learner.step)-initial_updates,optimizer_accepted=int(learner.accepted)-initial_accepted,
        optimizer_rejected=int(learner.rejected)-initial_rejected,metrics=metrics,evaluation=evaluation,
        lifetime_optimizer_accepted=int(learner.accepted),lifetime_optimizer_rejected=int(learner.rejected),
        GPU_source_preparation_intervals=env.contracts.get("GPU_source_preparation_intervals",0),
        quality_integral_columns=["upper_normalized_squared_torque_s","hand_equality_norm_sum_Ns","hands_signed_vertical_BW_s",
            "feet_signed_vertical_BW_s","decision_sampled_filtered_jerk_squared_integral","elbow_flexion_mean_rad_s",
            "loaded_dominant_sole_side_foot_s","yawed_dominant_sole_side_foot_s","COM_minus_foot_normal_centroid_y_m_s","pelvis_minus_foot_normal_centroid_y_m_s"],
        event_columns=["source_separation","target_loaded_contact_onset","foot_load_acquisition","skill_completion"],
        quality_scope="Decision-sampled fresh-endpoint integrals, not all-native-interval effort/jerk; work accumulates native intervals",
        contracts=contracts,physical_qualification=False)


def worker(request,supervisor):
    job=json.loads(Path(request).read_text());budget=None
    if Path(request)!=supervisor.directory/job["id"]/"request.json":raise ValueError("Noncanonical worker request")
    try:
        budget=gpu.prove_worker(job,supervisor)
        c=job["config"]
        os.environ.update(MUJOCO_GL="egl",PYTHONDONTWRITEBYTECODE="1",XLA_PYTHON_CLIENT_PREALLOCATE="false",
            WARP_CACHE_PATH=str(supervisor.directory/"warp-cache"),JAX_COMPILATION_CACHE_DIR=str(supervisor.directory/"jax-cache"))
        os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
        if c["mode"] not in ("native","parity"):
            import mujoco
            def forbidden_native(*args,**kwargs):raise RuntimeError("Native integration is forbidden in GPU-only jobs")
            for module in (mujoco,mujoco._functions):
                for name in ("mj_step","mj_step1","mj_step2"):setattr(module,name,forbidden_native)
        if c["mode"]=="native":
            os.environ.update(CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu")
            result=native_stance(c,budget,Path(job["output"]))
        elif c["mode"]=="parity":
            os.environ["JAX_PLATFORMS"]="cuda"
            result=parity(c,budget)
        elif c["mode"]=="runtime":
            os.environ["JAX_PLATFORMS"]="cuda"
            from scripts.gpu_validation import learner
            result=learner(dict(scenario="stance",profile=c["profile"],nworld=c["nworld"],graph_mode="warp",
                horizon=c["horizon"],updates=c["updates"]),budget,Path(job["output"]))
        else:
            os.environ["JAX_PLATFORMS"]="cuda"
            result=train(c,budget,Path(job["output"]),supervisor)
        supervisor.verify_old_accounts()
        gpu.base.write(Path(job["output"])/"result.json",result|dict(actual_resources=budget.actual))
        return 0
    except BaseException as exc:
        import traceback
        if gpu.resource_failure(exc):supervisor.record_resource_failure(job["id"],exc)
        gpu.base.write(Path(job["output"])/"failure.json",dict(error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc(),
            actual_resources=gpu.ZERO.copy() if budget is None else budget.actual))
        return 1
    finally:
        with supervisor.db() as db:
            live=json.loads(db.execute("SELECT payload FROM jobs WHERE id=?",(job["id"],)).fetchone()[0])
            supervisor._put(db,live|dict(actual_resources=gpu.ZERO.copy() if budget is None else budget.actual))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--run");m.add_argument("--status",action="store_true");m.add_argument("--watch");m.add_argument("--worker",type=Path)
    p.add_argument("--runtime-cap-s",type=float,default=900);a=p.parse_args(argv);s=Supervisor()
    if a.watch:s.watch(a.watch);return 0
    if a.worker:return worker(a.worker,s)
    if a.status:
        status=s.status();print(json.dumps({k:v for k,v in status.items() if k!="jobs"}|dict(jobs=len(status["jobs"])),indent=2));return 0
    job=s.reserve(json.loads(a.run),a.runtime_cap_s)
    try:result=s.execute(job,[str(gpu.RUNTIME),"-B",str(s.worker_script),"--worker",str(Path(job["output"])/"request.json")])
    except BaseException:
        if s.get(job["id"])["state"]=="reserved":s.cancel(job["id"])
        raise
    print(json.dumps({k:result[k] for k in ("id","state","charged_runtime_s","output","details")},indent=2))
    return int(result["state"]!="succeeded")


if __name__=="__main__":raise SystemExit(main())
