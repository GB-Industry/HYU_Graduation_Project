#!/usr/bin/env python3
"""Bounded CPU trace/FK/scratch-force audit. No physics steps, GPU or training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
CASES=dict(frozen_base="4fc9918adf2542ebb42668fceb9ae6a6",motor_base="1956778df2aa47d1aebde24d32e75263",
    longer="286c7c6989634a148c3fdb01bfe4313c")
DEADLINE=None


def check_limits():
    import psutil
    if DEADLINE is not None and time.monotonic()>DEADLINE:raise RuntimeError("Audit wall-time limit")
    if psutil.Process().memory_info().rss>2*1024**3:raise MemoryError("Audit RSS limit")


def sha(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def value(v):
    import numpy as np
    if isinstance(v,dict):return {k:value(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [value(x) for x in v]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    return v


def summary(values):
    import numpy as np
    a=np.asarray(values,dtype=float)
    return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()),mean=float(a.mean()))


def snapshot(model,d):
    import mujoco
    import numpy as np
    from boulder_v1.foot_realism import contact_style,shoe_orientation,signed_load_sharing,normalized_effort,foot_only_support_margin
    root=model.body("climber_root").id
    actor=model.body_rootid[model.geom_bodyid]==root
    com=d.subtree_com[root].copy(); mass=float(model.body_subtreemass[root]); bw=float(-mass*model.opt.gravity[2])
    feet=np.zeros((2,3)); hands=np.zeros((2,3)); hand_collision=np.zeros((2,3)); other=np.zeros(3)
    moment=np.zeros(3); points=[[],[]]; normals=[[],[]]; eligibility=[[],[]];force_points=[];force_weights=[]
    footids=[model.geom(side+"_foot_geom").id for side in ("left","right")]
    handids=[model.geom(side+"_hand_geom").id for side in ("left","right")]
    for index,c in enumerate(d.contact):
        a,b=int(c.geom1),int(c.geom2)
        if actor[a]==actor[b]:continue
        gid=b if actor[b] else a; sign=1. if actor[b] else -1.
        wrench=np.zeros(6); mujoco.mj_contactForce(model,d,index,wrench)
        frame=c.frame.reshape(3,3); force=sign*frame.T@wrench[:3]
        moment+=np.cross(c.pos-com,force)+sign*frame.T@wrench[3:]
        if gid in footids:
            foot=footids.index(gid);feet[foot]+=force
            if wrench[0]>1e-6:
                points[foot].append(c.pos.copy());normals[foot].append(wrench[0]);force_points.append(c.pos.copy());force_weights.append(wrench[0])
                eligibility[foot].append(float(d.geom_xmat[gid].reshape(3,3)[:,2]@(sign*frame[0]))>=.9)
        elif gid in handids:hand_collision[handids.index(gid)]+=force
        else:other+=force
    for eq in np.flatnonzero(d.eq_active):
        rows=np.flatnonzero((d.efc_type==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&(d.efc_id==eq))
        if len(rows)!=3:raise ValueError("Hand constraint row mismatch")
        site=int(model.eq_obj1id[eq]);name=model.site(site).name;hand=0 if name.startswith("left") else 1
        jac=np.zeros((3,model.nv));mujoco.mj_jacSite(model,d,jac,None,site)
        actual=d.efc_J.reshape(-1,model.nv)[rows]
        if not np.allclose(jac,actual,atol=1e-9,rtol=0):raise ValueError("Unverified equality force direction")
        force=d.efc_force[rows];hands[hand]+=force;moment+=np.cross(d.site_xpos[site]-com,force)
    ma=np.zeros(model.nv);mujoco.mj_mulM(model,d,ma,d.qacc)
    com_acc=(ma[:3]+d.qfrc_bias[:3]+mass*model.opt.gravity)/mass
    total=feet.sum(axis=0)+hands.sum(axis=0)+hand_collision.sum(axis=0)+other
    styles=[]
    for foot,gid in enumerate(footids):
        pts=np.asarray(points[foot]).reshape(-1,3);fn=np.asarray(normals[foot])
        style=contact_style(pts,fn,d.geom_xpos[gid],d.geom_xmat[gid].reshape(3,3),model.geom_size[gid],
            left=foot==0,eligible=np.asarray(eligibility[foot]))
        yaw,tilt,available=shoe_orientation(d.geom_xmat[gid].reshape(3,3))
        styles.append(style|dict(yaw_deg=float(yaw),sole_tilt_deg=float(tilt),yaw_available=bool(available),
            style_scope="Sole-like geometric patch; not a support, stability or anatomical realism certificate"))
    joints=model.actuator_trnid[:,0];dofs=model.jnt_dofadr[joints];limits=np.abs(model.actuator_gear[:,0])
    arms=np.array(["shoulder" in model.joint(int(j)).name or "elbow" in model.joint(int(j)).name or
        "wrist" in model.joint(int(j)).name for j in joints])
    torque=d.qfrc_actuator[dofs]
    cop=np.average(force_points,axis=0,weights=force_weights) if force_points else None
    pelvis=d.xpos[model.body("pelvis").id].copy()
    loaded=np.asarray([p for ps,fs in zip(points,normals) if sum(fs)>5. for p in ps]).reshape(-1,3)
    return dict(load=signed_load_sharing(feet,hands+hand_collision,bw),feet_world_N=feet,
        hand_equality_world_N=hands,hand_collision_world_N=hand_collision,other_external_world_N=other,
        bodyweight_N=bw,force_closure_error_N=float(np.linalg.norm(total+mass*model.opt.gravity-mass*com_acc)),
        COM_acceleration_m_s2=com_acc,net_external_moment_about_COM_Nm=moment,
        upper_normalized_effort=float(normalized_effort(torque[arms],limits[arms])),
        upper_absolute_power_W=float(np.sum(np.abs(torque[arms]*d.qvel[dofs[arms]]))),
        COM_world_m=com,pelvis_world_m=pelvis,normal_weighted_contact_centroid_m=cop,
        COM_minus_contact_centroid_m=com-cop if cop is not None else None,
        pelvis_minus_contact_centroid_m=pelvis-cop if cop is not None else None,
        foot_only_COM_support_margin_m=foot_only_support_margin(loaded,com),
        foot_only_pelvis_support_margin_m=foot_only_support_margin(loaded,pelvis),
        feet=styles,torque_Nm=torque)


def analyze(case,force_samples):
    import mujoco
    import numpy as np
    from boulder_v1.foot_realism import shoe_orientation,normalized_effort
    directory=ROOT/"outputs/macro2-followup-v1"/CASES[case]
    inputs={name:sha(directory/name) for name in ("model.xml","record.json","trajectory.npz","result.json","request.json","supervisor.json")}
    model=mujoco.MjModel.from_xml_path(str(directory/"model.xml"));d=mujoco.MjData(model)
    result=json.loads((directory/"result.json").read_text())
    with np.load(directory/"trajectory.npz",allow_pickle=False) as archive:
        arrays={k:archive[k].copy() for k in ("time_s","qpos","qvel","ctrl","eq_active","move_index")}
    footids=[model.geom(side+"_foot_geom").id for side in ("left","right")]
    elbows=[int(model.joint(side+"_elbow").qposadr[0]) for side in ("left","right")]
    posture=[]
    for index in range(len(arrays["time_s"])):
        if index%100==0:check_limits()
        d.qpos[:]=arrays["qpos"][index];mujoco.mj_kinematics(model,d);mujoco.mj_comPos(model,d)
        yaw,tilt,available=shoe_orientation(d.geom_xmat[footids].reshape(2,3,3))
        posture.append(dict(time_s=float(arrays["time_s"][index]),yaw_deg=yaw.copy(),tilt_deg=tilt.copy(),
            yaw_available=available.copy(),elbow_flexion_deg=np.degrees(d.qpos[elbows]),COM=d.subtree_com[model.body("climber_root").id].copy()))
    selected=np.unique(np.r_[np.linspace(0,len(posture)-1,force_samples,dtype=int),len(posture)-1])
    force=[]
    for index in selected:
        check_limits()
        for key in ("qpos","qvel","ctrl","eq_active"):getattr(d,key)[:]=arrays[key][index]
        d.qacc_warmstart[:]=0.;mujoco.mj_forward(model,d)
        force.append(snapshot(model,d)|dict(time_s=float(arrays["time_s"][index]),
            force_epoch="reconstructed_fresh_scratch_zero_warmstart_not_saved_applied",move_index=int(arrays["move_index"][index])))
    final=result.get("final_measurement",{})
    final_check=None
    if final.get("feet") and final.get("hands"):
        saved_feet=np.asarray([np.sum([c["force_world"] for c in final["feet"][l]["contacts"]],axis=0)
            for l in ("LEFT_FOOT","RIGHT_FOOT")])
        saved_hands=np.asarray([final["hands"][l]["force_world"] for l in ("LEFT_HAND","RIGHT_HAND")])
        final_check=dict(source="Original saved fresh-endpoint measurements",feet_world_N=saved_feet,
            hand_equality_world_N=saved_hands,feet_vertical_weight_fraction=float(saved_feet[:,2].sum()/force[-1]["bodyweight_N"]),
            hand_equality_vertical_weight_fraction=float(saved_hands[:,2].sum()/force[-1]["bodyweight_N"]),
            scratch_reconstruction_foot_force_max_abs_N=float(np.max(np.abs(saved_feet-force[-1]["feet_world_N"]))),
            scratch_reconstruction_hand_equality_max_abs_N=float(np.max(np.abs(saved_hands-force[-1]["hand_equality_world_N"]))),
            omitted_from_saved_summary="Hand collision contribution and COM acceleration cannot be assumed zero")
    quality=result.get("quality",{}); exact={}
    if quality.get("available"):
        names=quality["actuator_joints"]; arms=np.array([any(s in name for s in ("shoulder","elbow","wrist")) for name in names])
        m=quality["actions"]["metrics"];limits=np.abs(model.actuator_gear[:,0]);rms=np.asarray(m["applied_torque_Nm"]["rms"])
        work=np.asarray(m["work_absolute_J"]["sum"])
        exact=dict(source="Saved all-native-interval QualityMeter, not sparse reconstruction",duration_s=quality["actions"]["duration_s"],
            upper_absolute_work_J=float(work[arms].sum()),lower_absolute_work_J=float(work[~arms][3:].sum()),
            waist_absolute_work_J=float(work[:3].sum()),
            all_joint_absolute_work_J=float(work.sum()),upper_torque_rms_Nm=rms[arms],
            upper_normalized_squared_torque_time_integral=float(normalized_effort(rms[arms],limits[arms])*quality["actions"]["duration_s"]))
    loaded_styles=[s for f in force for s in f["feet"] if s["normal_force_N"]>5.]
    action_samples=[f for f in force if f["time_s"]>=2.]
    return dict(case=case,input=str(directory),input_sha256=inputs,posture=posture,scratch_force_samples=force,
        saved_final_measurement=final,saved_final_force_crosscheck=final_check,exact_recorded_effort=exact,
        saved_completion_readiness=quality.get("actions",{}).get("completion_readiness"),
        loaded_style_summary=dict(sampled_loaded_feet=len(loaded_styles),
            yawed_dominant_edge_count=sum(bool(abs(s["yaw_deg"])>=15. and (s["dominant_medial"] or s["dominant_lateral"])) for s in loaded_styles),
            scope="Declared heuristic on reconstructed sampled patches, not deliberate human-style certification"),
        posture_summary=dict(yaw_deg=[summary([p["yaw_deg"][f] for p in posture]) for f in range(2)],
            tilt_deg=[summary([p["tilt_deg"][f] for p in posture]) for f in range(2)],
            elbow_flexion_deg=[summary([p["elbow_flexion_deg"][f] for p in posture]) for f in range(2)]),
        scratch_summary=dict(foot_weight_fraction=summary([f["load"]["feet_weight_fraction"] for f in force]),
            actions_foot_weight_fraction=summary([f["load"]["feet_weight_fraction"] for f in action_samples]),
            hand_vertical_fraction=summary([f["load"]["hands_weight_fraction"] for f in force]),
            upper_effort=summary([f["upper_normalized_effort"] for f in force]),
            force_closure_max_N=max(f["force_closure_error_N"] for f in force)),
        original_artifacts_unchanged=all(sha(directory/name)==h for name,h in inputs.items()))


def static_trials():
    """Matched hold/body task, not integrated success or metabolic optimization."""
    import mujoco
    import numpy as np
    from dataclasses import replace
    from boulder_v1.motor_cases import case_fixture
    from boulder_v1.schema import Limb
    from boulder_v1.contact_geometry import Frame,canonical_geometry
    from boulder_v1.contact_ik import solve_foot_reference
    from boulder_v1.static_state import initialize_static_reference
    from boulder_v1.static_control import assess_static_startup
    from boulder_v1.support import FootSupportSensor
    model,_,scene,profile,seed,metadata=case_fixture()
    record_dir=ROOT/"outputs/macro2-followup-v1"/CASES["motor_base"]
    final=json.loads((record_dir/"result.json").read_text())["final_measurement"]
    with np.load(record_dir/"trajectory.npz",allow_pickle=False) as trace:
        seed=trace["qpos"][-1].copy();active=trace["eq_active"][-1].copy()
    scene=replace(scene,start_configuration={Limb(limb):hold for limb,hold in final["contacts"].items()})
    base=mujoco.MjData(model);base.qpos[:]=seed;base.eq_active[:]=active;mujoco.mj_forward(model,base)
    baseline_control=None
    results=[]
    for name,yaw,bias in (("frontal",0.,0.),("yaw_out_20",20.,0.),("yaw_in_20",-20.,0.),
            ("medial_bias_20",20.,-.04),("lateral_bias_20",-20.,.04),
            ("medial_edge_20",20.,-.085),("lateral_edge_20",-20.,.085)):
        check_limits();pose=np.array(seed).copy();solves=[]
        for side,limb,sign in (("left",Limb.LEFT_FOOT,1.),("right",Limb.RIGHT_FOOT,-1.)):
            a=np.radians(yaw*sign);rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
            rotation=rz@base.geom_xmat[model.geom(side+"_foot_geom").id].reshape(3,3)
            position=base.site_xpos[model.site(side+"_foot_site").id].copy()+sign*bias*rotation[:,0]
            solved=solve_foot_reference(model,pose,limb,Frame(tuple(position),tuple(map(tuple,rotation))))
            solves.append(dict(converged=solved.converged,position_error=solved.position_error,orientation_error=solved.orientation_error))
            if not solved.converged:break
            pose=np.asarray(solved.qpos)
        row=dict(style=name,requested_outward_yaw_deg=yaw,requested_site_bias_m=bias,IK=solves,
            both_IK_converged=len(solves)==2 and all(x["converged"] for x in solves),
            scope="Scratch IK and instantaneous force-admitted preload only; no sustained balance or efficiency proof")
        if row["both_IK_converged"]:
            d=mujoco.MjData(model)
            try:
                reference,manager=initialize_static_reference(model,d,scene,profile,pose,scene.start_configuration)
                startup=assess_static_startup(model,d,scene,profile,reference,manager)
                row.update(preload_admitted=startup["admissible"],preload_reason=startup["reason"])
                if startup["admissible"]:
                    names=[model.joint(int(j)).name for j in model.actuator_trnid[:,0]]
                    d.ctrl[:]=[startup["feedforward_Nm"][n]/model.actuator_gear[i,0] for i,n in enumerate(names)]
                    if name=="frontal":baseline_control=d.ctrl.copy()
                    mujoco.mj_forward(model,d)
                    row["measurement"]=snapshot(model,d)
                    row["joint_angles_deg"]={model.joint(j).name:float(np.degrees(pose[int(model.jnt_qposadr[j])]))
                        for j in range(model.njnt) if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE}
                    row["root_linear_acceleration_m_s2"]=float(np.linalg.norm(d.qacc[:3]))
                    row["max_hinge_acceleration_rad_s2"]=float(np.max(np.abs(d.qacc[6:])))
            except ValueError as error:row.update(preload_admitted=False,preload_reason=str(error))
            if not row.get("preload_admitted"):
                # Inspect real collision support even when canonical site/source
                # admission rejects it; no rejected posture is executed/adopted.
                d=mujoco.MjData(model);d.qpos[:]=pose;d.eq_active[:]=active
                if baseline_control is not None:d.ctrl[:]=baseline_control
                mujoco.mj_forward(model,d)
                row["raw_collision_only"]=snapshot(model,d)
                sensed=FootSupportSensor().measure(model,d,scene,fresh=False)
                row["raw_feet_supporting"]={l.value:bool(f.supporting and not f.slipping) for l,f in sensed.items()}
                row["canonical_site_diagnostics"]={}
                for side,limb in (("left",Limb.LEFT_FOOT),("right",Limb.RIGHT_FOOT)):
                    region=scene.region(scene.start_configuration[limb]);face=canonical_geometry(region).foot_surface_frame
                    local=np.asarray(face.rotation).T@(d.site_xpos[model.site(side+"_foot_site").id]-face.position)
                    row["canonical_site_diagnostics"][limb.value]=dict(tangential_position_m=local[:2],
                        half_extents_m=region.half_size[:2],inside=bool(np.all(np.abs(local[:2])<=np.asarray(region.half_size[:2])+1e-6)))
        results.append(row)
    return dict(model_xml_sha256=metadata["model_xml_sha256"],cases=results,
        comparison="Same recorded-final BASE contacts/model/holds/root/waist/arms; cold qvel zero, only leg references differ, each bounded preload independently assessed",
        recorded_final_pose_sha256=sha(record_dir/"trajectory.npz"),full_dynamics_restart=False)


def main(argv=None):
    global DEADLINE
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--force-samples",type=int,default=120);p.add_argument("--pose-sweep",action="store_true");a=p.parse_args(argv)
    out=a.output.absolute()
    if out!=out.resolve() or out.parent!=ROOT/"outputs" or out.exists() or not 1<=a.force_samples<=300:
        p.error("Require a new direct outputs directory and 1..300 scratch samples")
    os.environ.update(MUJOCO_GL="egl",PYTHONDONTWRITEBYTECODE="1")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    from scripts.run_reliability_tests import install_guards
    guards=install_guards()
    from scripts.validate_gpu_rl import Supervisor
    Supervisor().verify_old_accounts()
    ledger=ROOT/"outputs/macro2-gpu-validation-v2/ledger.sqlite3";ledger_before=sha(ledger)
    start=time.monotonic();DEADLINE=start+120.;out.mkdir(exist_ok=False)
    cases=[analyze(case,a.force_samples) for case in CASES]
    report=dict(schema="foot_realism_audit_v2",cases=cases,native_physics_steps=0,GPU_execution=False,training=False,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__).resolve(),ROOT/"src/boulder_v1/foot_realism.py")},
        elapsed_s=time.monotonic()-start,native_guard_violations=guards.violations,
        scope="Saved posture and recorded summaries plus explicitly reconstructed scratch contact solves; no trajectory replay")
    if a.pose_sweep:report["matched_posture_diagnostics"]=static_trials()
    report["elapsed_s"]=time.monotonic()-start
    Supervisor().verify_old_accounts()
    if sha(ledger)!=ledger_before or guards.violations:raise RuntimeError("Historical preservation or nonintegration guard failed")
    with (out/"report.json").open("x") as stream:json.dump(value(report),stream,indent=2,allow_nan=False)
    print(json.dumps(dict(report=str(out/"report.json"),elapsed_s=report["elapsed_s"],native_physics_steps=0)))
    return 0


if __name__=="__main__":raise SystemExit(main())
