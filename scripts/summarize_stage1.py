#!/usr/bin/env python3
"""Immutable-ledger Stage1 analysis. No environment, actor or optimizer execution."""
import argparse
import csv
import json
import math
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def main(argv=None):
    from scripts.stage1_campaign import Supervisor, RUNS, AUTH, base, read_json, write_json
    from scripts.stage1_worker import physical_valid
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.absolute()
    if output.parent != RUNS or output != output.resolve() or output.exists():
        parser.error("Require a new direct analysis directory, never overwrite evidence")
    supervisor = Supervisor(); supervisor.verify_old_accounts()
    closed = read_json(RUNS / "CLOSED.json")
    if closed.get("schema") != "stage1_closed_v1" or closed.get("resource_violation") is not False:
        raise ValueError("Require the sealed voluntary Stage1 closure")
    before = base.sha(RUNS / "ledger.sqlite3")
    with sqlite3.connect((RUNS / "ledger.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        jobs = [json.loads(row[0]) for row in db.execute("SELECT payload FROM jobs ORDER BY rowid")]
    if metadata.get("authorization_sha256") != base.sha(AUTH) or not metadata.get("closed"):
        raise ValueError("Closed ledger/authorization mismatch")
    if any(j["state"] not in base.FINAL or j["state"] == "uncertain" for j in jobs):
        raise ValueError("Unresolved execution exposure")
    sealed = 0
    curves, measurements, evaluations, native, videos, rows = [], [], [], [], [], []
    RL = PPO = accepted = rejected = native_intervals = pose_optimizers = 0
    for job in jobs:
        directory = Path(job["output"])
        for name, digest in job["details"]["files"].items():
            if base.sha(directory / name) != digest:
                raise ValueError("Sealed evidence changed: " + str(directory / name))
            sealed += 1
        result = read_json(directory / "result.json") if "result.json" in job["details"]["files"] else {}
        mode = job["config"]["mode"]
        native_intervals += job.get("actual_resources", {}).get("native_intervals", 0)
        if mode == "pose_opt":
            pose_optimizers += result.get("pose_optimizer_invocations", 0)
        if "metrics.jsonl" in job["details"]["files"]:
            metrics = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
            for m in metrics:
                curves.append(dict(job=job["id"], **m))
                RL += m["environment_transitions"]; PPO += m["optimizer_attempted"]
                accepted += m["optimizer_accepted"]; rejected += m["optimizer_rejected"]
        if mode == "gpu_eval" and result.get("complete"):
            evaluation = read_json(directory / "evaluation.json")
            evaluation.update(job=job["id"], checkpoint=job["config"]["checkpoint"])
            evaluations.append(evaluation)
            with np.load(directory / "traces.npz", allow_pickle=False) as trace:
                deltas = {arm: (trace[arm + "_qpos"][-1, :, :3] - trace[arm + "_qpos"][0, :, :3]).tolist()
                    for arm in ("zero", "ppo")}
            for arm, values in evaluation["arms"].items():
                for world, m in enumerate(values):
                    support = np.asarray(m["mean_external_support_applied_N"])
                    feet, hands = float(support[:2, 2].sum()), float(support[2:, 2].sum())
                    duration = max(m["duration_s"], .002)
                    row = dict(job=job["id"], checkpoint=evaluation["checkpoint"], perturb=evaluation["perturb"],
                        arm=arm, start_id=m["start_id"], valid_stable_hold=physical_valid(m), failure=m["failure"],
                        duration_s=m["duration_s"], contact_valid_fraction=m["valid_contact_s"] / duration,
                        stable_fraction=m["stable_s"] / duration,
                        upper_effort=m["upper_motor_normalized_torque_squared_time_mean"],
                        all_effort=m["all_motor_normalized_torque_squared_time_mean"],
                        feet_vertical_N=feet, hands_vertical_N=hands,
                        feet_fraction_of_measured_net_vertical_support=feet/(feet+hands) if abs(feet+hands)>1e-8 else None,
                        work_J=m["work_J"], slip_max_m_s=max(m["foot_slip_max_m_s"]),
                        pelvis_displacement_m=m["pelvis_displacement_max_m"],
                        pelvis_orientation_max_rad=m["pelvis_orientation_max_rad"],
                        root_linear_speed_max_m_s=m["root_linear_speed_max_m_s"],
                        raw_joint_jerk_RMS_rad_s3=math.sqrt(m["raw_joint_jerk_squared_integral_rad2_s5"]/(25*max(duration-.002,.002))),
                        filtered_joint_jerk_RMS_rad_s3=math.sqrt(m["filtered_joint_jerk_squared_integral_rad2_s5"]/(25*max(duration-.002,.002))),
                        foot_yaw_range_max_deg=max(b-a for a,b in zip(m["foot_yaw_min_rad"],m["foot_yaw_max_rad"]))*180/math.pi,
                        perturb_recovered=m["perturb_recovered"], recovery_at_s=m["recovery_at_s"])
                    if arm in deltas:
                        row.update(dict(zip(("pelvis_delta_x_m","pelvis_delta_y_m","pelvis_delta_z_m"), deltas[arm][world])))
                    measurements.append(row)
        if mode == "native_qual" and result:
            native.append(dict(job=job["id"], pose_id=result["pose_id"], physical_valid=result["physical_valid"],
                scoring_effort=result["scoring_effort"], native_intervals=job["actual_resources"]["native_intervals"],
                steps=result["result"]["steps"], status=result["result"]["status"]))
        if mode == "video_export" and result.get("complete"):
            videos.append(dict(job=job["id"], start_id=result["start_id"], artifacts=result["artifacts"],
                panels=[dict(name=p["name"],qualified=p["qualified"]) for p in result["panels"]],
                physics_steps_executed=result["physics_steps_executed"]))
        failure = read_json(directory / "failure.json") if "failure.json" in job["details"]["files"] else {}
        rows.append(dict(id=job["id"], mode=mode, config=job["config"], state=job["state"],
            active_runtime_s=job["charged_runtime_s"], hard_limit=job["details"].get("hard_limit", False),
            error=failure.get("error"), actual_resources=job.get("actual_resources"),
            peak_tree_RSS_bytes=job.get("peak_total_rss_bytes",0),peak_device_VRAM_bytes=job.get("peak_device_vram_bytes",0)))
    runtime = sum(j["charged_runtime_s"] for j in jobs)
    report = dict(schema="stage1_closeout_v1", closed=closed, authorization_sha256=base.sha(AUTH),
        ledger_sha256=before, analysis_source_sha256=base.sha(Path(__file__).resolve()),
        old_pins_verified=len(supervisor.rules["old_account_sha256"]), sealed_files_verified=sealed,
        active_runtime_s=runtime, unused_runtime_s=5400-runtime, jobs=rows,
        resource_hard_stops=sum(bool(j["details"].get("hard_limit")) for j in jobs),
        peak_tree_RSS_GiB=max(r["peak_tree_RSS_bytes"] for r in rows)/1024**3,
        peak_total_device_VRAM_GiB=max(r["peak_device_VRAM_bytes"] for r in rows)/1024**3,
        RL_transitions=RL, PPO_attempts=PPO, PPO_accepted=accepted,PPO_rejected=rejected,
        BC_attempts=0, pose_SLSQP_invocations=pose_optimizers,Native_episodes=len(native),Native_intervals=native_intervals,
        primary_endpoint=dict(start_id="C0_start_3",available=False,passed=False,
            reason="Original prescribed crouch failed geometric admission; not replaced by exploratory starts"),
        evaluations=[dict(job=e["job"],checkpoint=e["checkpoint"],perturb=e["perturb"],
            valid_stable_holds={a:sum(physical_valid(m) for m in values) for a,values in e["arms"].items()},
            paired_results=e["paired_results"]) for e in evaluations],
        Native_qualifications=native, videos=videos,
        outcome="Checkpoint192 sustains 8/8 stances and small-pulse recovery, but increases arm effort; final256 regresses. No comfort win, no Step2 readiness.",
        scripted="Bounded reference-rate interface, original PD, fixed per-start motor feedforward, authored starts and reset/preparation protocol; no teacher trajectory targets.",
        limitations=["Single training seed; checkpoint192 selected retrospectively from training reward only.",
            "Exploratory start amendments, not a completed primary endpoint.",
            "Native hybrid is cross-backend feasibility evidence; learned policy not Native-replayed.",
            "Native C0 baseline scoring window includes one extra interval (6.002s); later Native windows corrected to6.0s.",
            "Pose feasibility is not safe transition feasibility; bounded optimized-reference approach fails most starts.",
            "Only small motor perturbations tested; no large external-push or morphology robustness claim.",
            "Torque proxies are not metabolism; jerk/path diagnostics include float32/contact-solver numerical noise.",
            "No sustained inside/outside edging qualification; historical B limitation remains.",
            "Sampled memory monitoring, not instantaneous kernel isolation."])
    bank_job="7dddca9e00a24b00b8a7ed4f28146ae7"
    bank=read_json(RUNS/bank_job/"validated-bank.json")
    poses=[]
    for pose in bank["candidates"]:
        proofs=[n for n in native if n["pose_id"]==pose["id"] and n["physical_valid"]]
        poses.append(pose | dict(Native_validated=bool(proofs),Native_witnesses=proofs))
    output.mkdir(exist_ok=False)
    write_json(output/"report.json",report)
    write_json(output/"pose-candidates.json",dict(schema="stage1_validated_pose_references_v1",
        model_xml_sha256=bank["model_xml_sha256"],physical_parameters=bank["physical_parameters"],
        source_bank_job=bank_job,imitation_used=False,poses=poses,
        scope="Independent static comparison references, not motor trajectories or a safe transition dataset"))
    with (output/"learning-curves.csv").open("x",newline="") as stream:
        keys=("cycle","total_RL_transitions","mean_reward","success_transitions","failure_transitions",
            "optimizer_attempted","optimizer_accepted","optimizer_rejected","proposal_kl_max","cycle_wall_s")
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction="ignore");writer.writeheader();writer.writerows(curves)
    with (output/"measurements.csv").open("x",newline="") as stream:
        keys=sorted({k for row in measurements for k in row});writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader();writer.writerows(measurements)
    values=[sum(r["mean_reward"] for r in curves[max(0,i-15):i+1])/len(curves[max(0,i-15):i+1]) for i in range(len(curves))]
    lo,hi=min(values),max(values);scale=max(hi-lo,1e-8)
    points=" ".join(f"{60+840*i/max(1,len(values)-1):.3f},{260-200*(v-lo)/scale:.3f}" for i,v in enumerate(values))
    svg=f'''<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="360"><rect width="100%" height="100%" fill="white"/><text x="60" y="30" font-family="monospace">Teacher-free PPO: {RL:,} RL transitions, {PPO} proposals, zero BC</text><polyline points="{points}" fill="none" stroke="#245e87" stroke-width="2"/><text x="60" y="300" font-family="monospace">Rolling16 per-decision reward: {lo:.5g} .. {hi:.5g}; all {len(curves)} cycles retained</text><text x="60" y="330" font-family="monospace">Reward is NOT an arm-efficiency or naturalness success metric.</text></svg>'''
    with (output/"learning-curves.svg").open("x") as stream:stream.write(svg)
    supervisor.verify_old_accounts()
    if base.sha(RUNS/"ledger.sqlite3")!=before:raise RuntimeError("Closed ledger changed during read-only analysis")
    print(json.dumps({k:report[k] for k in ("ledger_sha256","active_runtime_s","unused_runtime_s","RL_transitions",
        "PPO_attempts","PPO_accepted","PPO_rejected","Native_episodes","Native_intervals","resource_hard_stops",
        "peak_tree_RSS_GiB","peak_total_device_VRAM_GiB","sealed_files_verified")},indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
