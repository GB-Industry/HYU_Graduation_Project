#!/usr/bin/env python3
"""Read-only closeout after the v4 runtime hard stop. Never resumes execution."""
import argparse
import csv
import html
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args(argv)
    from scripts.grounded_campaign import Supervisor,AUTH,RUNS
    from scripts import gpu_budget as gate
    output=args.output.absolute()
    if output.parent!=RUNS or output.exists() or output!=output.resolve():p.error("Require a new direct analysis directory")
    Supervisor().verify_old_accounts();ledger=RUNS/"ledger.sqlite3";before=gate.base.sha(ledger)
    db=sqlite3.connect(f"file:{ledger}?mode=ro&immutable=1",uri=True)
    metadata=dict(db.execute("SELECT key,value FROM metadata"));jobs=[json.loads(r[0]) for r in db.execute("SELECT payload FROM jobs ORDER BY rowid")];db.close()
    if metadata.get("authorization_sha256")!=gate.base.sha(AUTH) or not metadata.get("halt"):raise RuntimeError("Require the intact halted account")
    if any(j["state"] not in gate.base.FINAL or j["state"]=="uncertain" for j in jobs):raise RuntimeError("Live or uncertain exposure")
    rows=[];curves=[];BC_attempts=BC_accepted=0
    for job in jobs:
        path=Path(job["output"]);files=job["details"]["files"]
        for name,digest in files.items():
            if gate.base.sha(path/name)!=digest:raise RuntimeError("Sealed evidence changed: "+str(path/name))
        result=json.loads((path/"result.json").read_text()) if "result.json" in files else {}
        failure=json.loads((path/"failure.json").read_text()) if "failure.json" in files else {}
        metrics=[json.loads(line) for line in (path/"metrics.jsonl").read_text().splitlines()] if "metrics.jsonl" in files else []
        if "bc-initialization.json" in files:
            bc=json.loads((path/"bc-initialization.json").read_text());BC_attempts+=bc["optimizer_attempted"];BC_accepted+=bc["optimizer_accepted"]
        elif "No BC proposal was accepted" in failure.get("error",""):
            bc=dict(method="rejected_trust_region_NLL_initialization",optimizer_attempted=failure["actual_resources"]["optimizer_updates"],optimizer_accepted=0)
            BC_attempts+=bc["optimizer_attempted"]
        else:bc=None
        row=dict(id=job["id"],state=job["state"],config=job["config"],charged_runtime_s=job["charged_runtime_s"],
            hard_limit=job["details"]["hard_limit"],reason=job["details"].get("reason") or failure.get("error"),
            result_sha256=files.get("result.json"),recorded_actual_resources=job.get("actual_resources"),reserved_counter_upper_bounds=job["quota"],
            qualified_native_transfer=result.get("qualified_target_transfer"),target_error_m=result.get("target_error_m"),
            physical_failure=result.get("physical_failure"),physical_error=result.get("error"),events=result.get("events"),
            GPU_successes=result.get("successes"),GPU_target_errors_m=result.get("target_errors_m"),GPU_failure_codes=result.get("failure_codes"),
            native_intervals=result.get("native_intervals"),quality=result.get("quality"),evaluation=result.get("evaluation"),BC=bc,
            RL_transitions=sum(m["environment_transitions"] for m in metrics),PPO_optimizer_attempts=sum(m["optimizer_attempted"] for m in metrics),
            PPO_accepted=sum(m["optimizer_accepted"] for m in metrics),PPO_rejected=sum(m["optimizer_rejected"] for m in metrics),
            completed_training_cycles=len(metrics),training_successes=sum(m["success_transitions"] for m in metrics),training_failures=sum(m["failure_transitions"] for m in metrics))
        if job["details"]["hard_limit"]:
            checkpoints=sorted(name for name in files if name.startswith("checkpoint-") and name.endswith("/manifest.json"))
            row["last_sealed_checkpoint"]=checkpoints[-1] if checkpoints else None
            row["final_policy_evaluation_available"]=bool(result.get("evaluation"))
            row["counter_scope"]="Sealed metrics/checkpoint prove completed PPO; killed worker did not publish final actual_resources. Preserve raw reservation bounds and original failed payload."
        for m in metrics:curves.append((job["id"],job["config"]["method"],m))
        rows.append(row)
    native_positive=next(r for r in rows if r["id"]=="05769a9b6dcc468185612b9912853b7a")
    native_zero=next(r for r in rows if r["id"]=="a270789c705a49b9b419abab06aaa705")
    originals=[json.loads((RUNS/r["id"]/"result.json").read_text())["initial"] for r in (native_positive,native_zero)]
    import numpy as np
    positive_gpu=RUNS/"409b975f86a9402a9eb7bc0cb9638120"
    gpu_result=json.loads((positive_gpu/"result.json").read_text())
    with np.load(RUNS/native_positive["id"]/"causal.npz",allow_pickle=False) as a:native_obs=a["next_observations"].copy()
    with np.load(positive_gpu/"trace.npz",allow_pickle=False) as a:device_obs=a["observations"].copy()
    observation_errors={k:float(np.max(np.abs(native_obs[:,lo:hi]-device_obs[:,lo:hi])))
        for k,(lo,hi) in gpu_result["controller_contract"]["observation_layout"].items()}
    report=dict(schema="macro2_grounded_campaign_closeout_v4",authorization_sha256=gate.base.sha(AUTH),ledger_sha256=before,
        analysis_source_sha256=gate.base.sha(Path(__file__).resolve()),
        hard_stop=metadata["halt"],expensive_execution_ended=True,aggregate_runtime_s=sum(j["charged_runtime_s"] for j in jobs),
        aggregate_runtime_cap_s=36000,unused_runtime_s=36000-sum(j["charged_runtime_s"] for j in jobs),
        Native_qualification_slots_spent=sum(j["config"]["mode"]=="native_qual" for j in jobs),Native_qualification_cap=12,
        peak_sampled_tree_RSS_bytes=max(j["details"].get("peak_total_rss_bytes",0) for j in jobs),
        peak_sampled_device_VRAM_bytes=max(j["details"].get("peak_device_vram_bytes",0) for j in jobs),
        RL_transitions_completed=sum(r["RL_transitions"] for r in rows),PPO_optimizer_attempts=sum(r["PPO_optimizer_attempts"] for r in rows),
        PPO_accepted=sum(r["PPO_accepted"] for r in rows),PPO_rejected=sum(r["PPO_rejected"] for r in rows),
        BC_optimizer_attempts=BC_attempts,BC_optimizer_accepted=BC_accepted,BC_optimizer_rejected=BC_attempts-BC_accepted,
        Native_matched_initial_state_exact=originals[0]==originals[1],all_sealed_artifacts_verified=True,all_old_pins_verified=True,jobs=rows,
        aligned_observation_max_abs_errors=observation_errors,
        observation_scope="Completed same-action trajectories, not bit equality. Raw target-contact candidates differ near touchdown. Terminal required-support flag corrected offline after stop.",
        residual_learning_executed=False,HL_Masked_PPO_executed=False,qualified_HL_branching=False,
        scientific_outcome="Action-driven Native teacher and measured-state GPU action replay complete the grounded transfer; zero does not. No learned policy qualified, no validated alternate outgoing contact choice; resource halt prevents further execution.",
        post_stop_changes="CPU-tested terminal-work/evaluation-headroom fixes only; NOT GPU-revalidated and never used to bypass this halt")
    output.mkdir(exist_ok=False)
    gate.base.write(output/"report.json",report)
    with (output/"learning-curves.csv").open("x",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(("job","method","cycle","RL_transitions","mean_reward","successes","failures","optimizer_attempts","accepted","rejected","wall_s"))
        for identity,method,m in curves:writer.writerow((identity,method,m["cycle"],m["total_RL_transitions"],m["mean_reward"],m["success_transitions"],m["failure_transitions"],m["optimizer_attempted"],m["optimizer_accepted"],m["optimizer_rejected"],m["wall_s"]))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="600"><rect width="100%" height="100%" fill="white"/>']
    phases=[r for r in rows if r["completed_training_cycles"]]
    for index,phase in enumerate(phases):
        data=[m for identity,_,m in curves if identity==phase["id"]];values=[sum(x["mean_reward"] for x in data[max(0,i-15):i+1])/len(data[max(0,i-15):i+1]) for i in range(len(data))]
        y=35+index*280;lo=min(values);hi=max(max(values),lo+1e-9)
        points=" ".join(f"{70+850*i/max(1,len(values)-1):.3f},{y+200-170*(v-lo)/(hi-lo):.3f}" for i,v in enumerate(values))
        svg.extend((f'<text x="70" y="{y}" font-family="monospace">{html.escape(phase["config"]["method"])} {phase["id"][:8]}: {phase["RL_transitions"]:,} completed RL transitions</text>',
            f'<polyline fill="none" stroke="#245e87" stroke-width="2" points="{points}"/>',
            f'<text x="70" y="{y+230}" font-family="monospace">Per-decision reward {lo:.5g}..{hi:.5g}, rolling 16 cycles; zero qualified training successes</text>'))
    svg.append('</svg>')
    with (output/"reward-curves.svg").open("x") as stream:stream.write("\n".join(svg))
    Supervisor().verify_old_accounts()
    if gate.base.sha(ledger)!=before:raise RuntimeError("Closed halted ledger changed")
    print(json.dumps({k:v for k,v in report.items() if k!="jobs"},indent=2));return 0


if __name__=="__main__":raise SystemExit(main())
