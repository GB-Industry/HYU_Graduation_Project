#!/usr/bin/env python3
"""Closed-account natural-rest analysis; no environment, dynamics or policy runs."""
import argparse
import csv
import json
import math
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]


def endpoint_patch(report,last):
    """Rigid-chain FK of saved endpoint qpos plus its already measured contacts."""
    import numpy as np
    q=np.asarray(report["final_qpos"]);names=report["motor_names"];j=dict(zip(names,q[7:]))
    w,x,y,z=q[3:7]
    root=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    def rx(a):
        c,s=math.cos(a),math.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    def ry(a):
        c,s=math.cos(a),math.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
    def rz(a):
        c,s=math.cos(a),math.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])
    slope=0. if "slope" not in report["fixture"] else math.radians(float(report["fixture"].split("slope")[1]))
    result={}
    for side,sign in (("left",-1.),("right",1.)):
        hip=q[:3]+root@np.array([sign*.1275,0.,-.049])
        hr=root@rx(j[side+"_hip_pitch"])@ry(j[side+"_hip_roll"])@rz(j[side+"_hip_yaw"])
        shin=hr@rx(-j[side+"_knee"])
        ankle=hip+hr@np.array([0,0,-.42])+shin@np.array([0,.02,-.4])
        rotation=shin@rx(j[side+"_ankle_pitch"])@ry(j[side+"_ankle_roll"])
        center=ankle+rotation@np.array([0,.035,-.018])
        contacts=last["feet"][side.upper()+"_FOOT"]["contacts"]
        points=np.array([c["point"] for c in contacts]);force=np.maximum(0.,np.array([c["normal_force"] for c in contacts]))
        local=(points-center)@rotation/np.array([.04,.095,.018])
        force=force*np.array([c["admissible"] for c in contacts])*(local[:,2]<=-.8)
        total=force.sum();den=max(total,1e-12);medial_sign=1. if side=="left" else -1.
        medial=float(np.sum(force*(local[:,0]*medial_sign>=.6))/den)
        centroid=float(np.sum(force*local[:,0]*medial_sign)/den)
        relative=rx(slope).T@rotation
        result[side]=dict(eligible_normal_N=float(total),medial_fraction=medial,normalized_medial_centroid=centroid,
            dominant_medial=bool(total>5 and medial>=.7 and centroid>=.5),
            surface_relative_yaw_deg=math.degrees(math.atan2(-relative[0,1],relative[1,1])),
            sole_tilt_deg=math.degrees(math.acos(float(np.clip(relative[2,2],-1,1)))))
    return result


def main(argv=None):
    import numpy as np
    from scripts.rest_campaign import Supervisor,RUNS,AUTH
    from scripts.stage1_campaign import base,read_json,write_json
    from scripts.rest_worker import stable_hold,policy_success
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args(argv)
    output=args.output.absolute()
    if output.parent!=RUNS or output!=output.resolve() or output.exists():p.error("New direct analysis directory required")
    s=Supervisor();s.verify_old_accounts();closed=read_json(RUNS/"CLOSED.json")
    if closed.get("resource_violation") is not False:raise ValueError("Require intact voluntary closure")
    before=base.sha(RUNS/"ledger.sqlite3")
    with sqlite3.connect((RUNS/"ledger.sqlite3").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        metadata=dict(db.execute("SELECT key,value FROM metadata"));jobs=[json.loads(r[0]) for r in db.execute("SELECT payload FROM jobs ORDER BY rowid")]
    if metadata.get("authorization_sha256")!=base.sha(AUTH) or not metadata.get("closed"):raise ValueError("Closed authority mismatch")
    if any(j["state"] not in base.FINAL or j["state"]=="uncertain" for j in jobs):raise ValueError("Unresolved exposure")
    curves=[];measurements=[];native=[];evaluations=[];videos=[];conformance=[];audits=[];rows=[];sealed=0
    RL=PPO=accepted=rejected=native_intervals=0;simulated=0.;control_calls_upper=0;training=[]
    for job in jobs:
        directory=Path(job["output"]);files=job["details"]["files"]
        for name,digest in files.items():
            if base.sha(directory/name)!=digest:raise ValueError("Sealed bytes changed: "+str(directory/name))
            sealed+=1
        r=read_json(directory/"result.json") if "result.json" in files else {}
        mode=job["config"]["mode"];native_intervals+=job.get("actual_resources",{}).get("native_intervals",0)
        if "metrics.jsonl" in files:
            own=[json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines()]
            period=r.get("policy_period_s",.02);factor=r.get("internal_motor_steps_per_policy_transition",1)
            for m in own:
                RL+=m["environment_transitions"];PPO+=m["optimizer_attempted"];accepted+=m["optimizer_accepted"];rejected+=m["optimizer_rejected"]
                simulated+=m["simulated_seconds"];control_calls_upper+=factor*m["environment_transitions"]
                curves.append(dict(job=job["id"],policy_period_s=period)|m)
            training.append(dict(job=job["id"],config=job["config"],RL_transitions=r["RL_transitions"],
                policy_period_s=period,completed_cycles=len(own),PPO_attempts=r["PPO_optimizer_attempts"],
                checkpoint=r["final_checkpoint"],cooperative_headroom_stop=r["cooperative_headroom_stop"]))
        if mode=="gpu_eval" and r.get("complete"):
            e=read_json(directory/"evaluation.json")
            evaluations.append(dict(job=job["id"],source=e["policy_source"],checkpoint=e["checkpoint"],scope=e["evaluation_scope"],
                excluded_test_start_ids=e["excluded_test_start_ids"],perturb=e["perturb"],paired_results=e["paired_results"]))
            for arm,values in e["arms"].items():
                seen=set()
                for m in values:
                    if m["start_id"] in seen or m["start_id"] in e["excluded_test_start_ids"]:continue
                    seen.add(m["start_id"])
                    duration=max(m["duration_s"],.002);support=np.asarray(m["mean_external_support_applied_N"])
                    motor=np.asarray(m["motor_torque_RMS_Nm"]);names=e["contracts"]["motor_order"]
                    upper=np.array([any(k in n for k in ("shoulder","elbow","wrist")) for n in names]);legs=np.array([any(k in n for k in ("hip","knee","ankle")) for n in names])
                    row=dict(job=job["id"],policy_job=e["policy_source"],checkpoint=e["checkpoint"],scope=e["evaluation_scope"],
                        perturb=e["perturb"],arm=arm,start_id=m["start_id"],stable_hold=stable_hold(m),rest_success=policy_success(m),
                        duration_s=m["duration_s"],valid_contact_fraction=m["valid_contact_s"]/duration,stable_fraction=m["stable_s"]/duration,
                        failure=m["failure"],goal_region=m["goal_region"],upper_effort=m["upper_motor_normalized_torque_squared_time_mean"],
                        scored_upper_effort=m["scored_upper_effort_time_mean"],all_effort=m["all_motor_normalized_torque_squared_time_mean"],
                        leg_effort=m["leg_motor_normalized_torque_squared_time_mean"],waist_effort=m["waist_motor_normalized_torque_squared_time_mean"],
                        upper_aggregate_RMS_Nm=float(np.linalg.norm(motor[upper])),leg_aggregate_RMS_Nm=float(np.linalg.norm(motor[legs])),
                        work_J=m["work_J"],feet_vertical_N=float(support[:2,2].sum()),hands_vertical_N=float(support[2:,2].sum()),
                        feet_wall_normal_N=float(support[:2,1].sum()),hands_wall_normal_N=float(support[2:,1].sum()),
                        initial_pelvis_z=m["initial_pelvis_position_m"][2],final_pelvis_z=m["final_pelvis_position_m"][2],
                        final_body_wall_distance_m=-m["final_pelvis_position_m"][1],
                        final_pelvis_yaw_deg=math.degrees(m["final_pelvis_yaw_pitch_roll_ZYX_rad"][0]),
                        final_elbow_mean_deg=math.degrees(float(np.mean(m["final_elbow_angles_rad"]))),
                        final_knee_mean_deg=math.degrees(float(np.mean(m["final_knee_angles_rad"]))),
                        slip_max_m_s=max(m["foot_slip_max_m_s"]),raw_jerk_RMS_rad_s3=math.sqrt(m["raw_joint_jerk_squared_integral_rad2_s5"]/(25*max(.002,duration-.002))),
                        filtered_jerk_RMS_rad_s3=math.sqrt(m["filtered_joint_jerk_squared_integral_rad2_s5"]/(25*max(.002,duration-.002))),
                        motor_saturation_fraction_max=max(m["motor_saturation_fraction"]),perturb_recovered=m["perturb_recovered"],recovery_at_s=m["recovery_at_s"])
                    measurements.append(row)
        if mode=="native_qual" and r:
            last=None
            with (directory/"native-samples.jsonl").open() as stream:
                for line in stream:last=json.loads(line)
            native.append(dict(job=job["id"],fixture=r["fixture"],pose=r["pose_id"],physical_valid_as_sealed=r["physical_valid"],
                status=r["result"]["status"],reason=r["result"]["reason"],steps=r["result"]["steps"],
                scoring_effort=r["scoring_effort"],learned_action_replay=r.get("learned_action_replay",False),
                endpoint_patch=None if last is None or not math.isclose(last["time_s"],r["result"]["terminal_observation"]["time_s"],abs_tol=1e-10)
                    else endpoint_patch(r,last)))
        if "conformance.json" in files:conformance.append(dict(job=job["id"],**read_json(directory/"conformance.json")))
        if "native-replay-audit.json" in files:audits.append(dict(job=job["id"],**read_json(directory/"native-replay-audit.json")))
        if mode=="video_export" and r.get("complete"):videos.append(dict(job=job["id"],start_id=r["start_id"],artifacts=r["artifacts"],views=list(r["views"])))
        failure=read_json(directory/"failure.json") if "failure.json" in files else {}
        rows.append(dict(id=job["id"],config=job["config"],state=job["state"],charged_runtime_s=job["charged_runtime_s"],
            hard_limit=job["details"].get("hard_limit",False),error=failure.get("error"),actual_resources=job.get("actual_resources"),
            peak_tree_RSS_GiB=job.get("peak_total_rss_bytes",0)/1024**3,peak_device_VRAM_GiB=job.get("peak_device_vram_bytes",0)/1024**3))
    selection=read_json(RUNS/"POLICY_SELECTED.json")
    elapsed=sum(j["charged_runtime_s"] for j in jobs)
    report=dict(schema="natural_rest_closeout_v1",authorization_sha256=base.sha(AUTH),ledger_sha256=before,closed=closed,
        analysis_source_sha256=base.sha(Path(__file__).resolve()),historical_pins_verified=len(s.rules["old_account_sha256"]),
        sealed_files_verified=sealed,aggregate_runtime_s=elapsed,unused_runtime_s=21600-elapsed,
        resource_hard_stops=sum(j["details"].get("hard_limit",False) for j in jobs),Native_episodes=len(native),Native_intervals=native_intervals,
        PPO_policy_transitions=RL,PPO_optimizer_attempts=PPO,PPO_accepted=accepted,PPO_rejected=rejected,BC_attempts=0,
        inner_motor_control_invocations_upper_bound=control_calls_upper,measured_training_simulated_seconds=simulated,
        count_scope="Mixed0.02s and0.2s policy transitions; use separate arm curves, duration and declared internal periods. Inner calls include possible frozen padding, not all are active physics.",
        peak_tree_RSS_GiB=max(j["peak_tree_RSS_GiB"] for j in rows),peak_device_VRAM_GiB=max(j["peak_device_VRAM_GiB"] for j in rows),
        training=training,evaluations=evaluations,Native_qualifications=native,conformance=conformance,replay_audits=audits,
        selection=selection,videos=videos,jobs=rows,
        scientific_outcome="Frozen posture-coordinate PPO actively reaches resting support on untouched test posture and reduces upper effort; higher total/leg/waist effort and transition work remain tradeoffs. Not free25motor or morphology generalization.",
        readiness="Ready for separately scoped Weight Shifting design/qualification, not proven one-limb unloading or Foot Transfer; no next-stage execution",
        limitations=["Selected baseline morphology and one symmetric layout; one truly held-out test posture, not held-out worlds.",
            "Scripted analytic coordination and measured support motor FF; policy learns two body commands, not all25motor references independently.",
            "Native replay uses frozen GPU commands, not closed-loop Native policy inference.",
            "Asymmetric25 source holds physically, but diverse starts and force parity fail; no PPO promotion.",
            "Medial patch analysis is endpoint-only, not sustained inside/outside-edge qualification.",
            "Sampled RSS/VRAM, not continuous allocator safety; no resource halt was cleared."])
    output.mkdir()
    write_json(output/"report.json",report)
    with (output/"measurements.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(measurements[0]));writer.writeheader();writer.writerows(measurements)
    with (output/"learning-curves.csv").open("x",newline="") as stream:
        fields=("job","policy_period_s","cycle","total_RL_transitions","mean_reward","success_transitions","failure_transitions","optimizer_attempted","optimizer_accepted","optimizer_rejected","cycle_wall_s","diagnostic_value_loss","diagnostic_gradient_norm")
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(curves)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="1250"><rect width="100%" height="100%" fill="white"/>']
    for index,t in enumerate(training):
        own=[r for r in curves if r["job"]==t["job"]]
        values=[sum(r["mean_reward"] for r in own[max(0,i-7):i+1])/len(own[max(0,i-7):i+1]) for i in range(len(own))]
        low,high=min(values),max(values);y=30+index*245
        points=" ".join(f"{70+920*i/max(1,len(values)-1):.3f},{y+180-150*(v-low)/max(1e-8,high-low):.3f}" for i,v in enumerate(values))
        svg.extend((f'<text x="70" y="{y}" font-family="monospace">{t["job"][:8]}: {t["RL_transitions"]:,} policy transitions, {t["policy_period_s"]}s period</text>',
            f'<polyline points="{points}" fill="none" stroke="#245e87" stroke-width="2"/>',
            f'<text x="70" y="{y+210}" font-family="monospace">Rolling8 reward {low:.6g}..{high:.6g}; separate scales, NOT physical success.</text>'))
    svg.append('</svg>');(output/"learning-curves.svg").write_text("\n".join(svg),encoding="ascii")
    references=[]
    for fixture,bank_id,native_id,gpu_id in (("symmetric_slope15","fdbe6b3ed7284014ad9371d9250c0781","b548036f01924ae9a450a3606cd18d82","27b92b7cc3da4f5182b662e114c1dfdc"),
            ("asymmetric_slope25","f81dae19a19d4c828bf2a4ed09e9ab26","f45b67d14f694c0ebc12f1628faf1540","84af69b2a34040f889c9162da20e183f")):
        bank=read_json(RUNS/bank_id/"bank.json");pose=bank["starts"][0];meta=bank["fixture_metadata"]
        (output/(fixture+".xml")).write_text(meta["mjcf_xml"],encoding="ascii")
        references.append(dict(fixture=fixture,scene=meta["scene"],model_xml_sha256=meta["model_xml_sha256"],
            controller=bank["controller"],reference=pose,Native_witness=native_id,GPU_witness=gpu_id,
            force_conformance_passed=fixture=="symmetric_slope15",used_for_imitation=False))
    write_json(output/"physical-references.json",dict(schema="natural_rest_references_v1",references=references,
        scope="Physically sustained sources, not global pose optima or safe transition labels"))
    s.verify_old_accounts()
    if base.sha(RUNS/"ledger.sqlite3")!=before:raise RuntimeError("Closed account changed during analysis")
    print(json.dumps({k:report[k] for k in ("aggregate_runtime_s","unused_runtime_s","PPO_policy_transitions","PPO_optimizer_attempts","PPO_accepted","PPO_rejected", "inner_motor_control_invocations_upper_bound","Native_episodes","Native_intervals","resource_hard_stops","peak_tree_RSS_GiB","peak_device_VRAM_GiB","historical_pins_verified","sealed_files_verified","ledger_sha256")},indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
