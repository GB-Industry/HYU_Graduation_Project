#!/usr/bin/env python3
"""Read-only artifact verification/curves and explicit voluntary account closeout."""
import argparse
import csv
import html
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
from scripts.local_learning import Supervisor,RUNS,AUTH
from scripts import gpu_budget as gpu


def curves(phases,path,key):
    width,height=1200,280*((len(phases)+2)//3)
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font:12px monospace;fill:#222} .axis{stroke:#888;fill:none}</style>']
    for index,phase in enumerate(phases):
        x,y=30+(index%3)*400,35+(index//3)*280;rows=phase["metrics"]
        values=[]
        for i in range(len(rows)):
            window=rows[max(0,i-15):i+1]
            if key=="reward":v=sum(r["mean_reward"] for r in window)/len(window)
            else:
                success=sum(r["success_transitions"] for r in window);failed=sum(r["failure_transitions"] for r in window)
                v=success/max(1,success+failed)
            values.append(v)
        low,high=(min(values),max(values)) if key=="reward" else (0.,1.)
        high=max(high,low+1e-6)
        points=" ".join(f"{x+320*i/max(1,len(values)-1):.2f},{y+190-160*(v-low)/(high-low):.2f}" for i,v in enumerate(values))
        title=html.escape(f'{phase["method"]} {phase["task"]} {phase["id"][:8]} bank={phase["config"].get("support_bank",False)}')
        lines.extend((f'<text x="{x}" y="{y}">{title}</text>',f'<path class="axis" d="M{x},{y+25} V{y+190} H{x+320}"/>',
            f'<polyline fill="none" stroke="#225c83" stroke-width="2" points="{points}"/>',
            f'<text x="{x}" y="{y+215}">0 to {phase["RL_transitions"]:,} RL transitions</text>',
            f'<text x="{x}" y="{y+235}">y: {low:.4g} to {high:.4g}; rolling 16 cycles</text>'))
    lines.append('</svg>')
    with path.open("x") as stream:stream.write("\n".join(lines))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--close-account",action="store_true");args=p.parse_args(argv)
    output=args.output.absolute()
    if output.parent!=RUNS or output.exists() or output!=output.resolve():p.error("Require a new direct campaign analysis directory")
    supervisor=Supervisor();supervisor.verify_old_accounts()
    db=sqlite3.connect(f"file:{RUNS/'ledger.sqlite3'}?mode=ro&immutable=1",uri=True)
    jobs=[json.loads(row[0]) for row in db.execute("SELECT payload FROM jobs ORDER BY rowid")]
    metadata=dict(db.execute("SELECT key,value FROM metadata"));db.close()
    if metadata.get("authorization_sha256")!=gpu.base.sha(AUTH):raise RuntimeError("Account authorization changed")
    if any(j["state"] not in gpu.base.FINAL or j["state"]=="uncertain" for j in jobs):raise RuntimeError("Do not close with live/unknown exposure")
    phases=[];summary=[]
    for job in jobs:
        directory=Path(job["output"])
        for name,digest in job["details"]["files"].items():
            if gpu.base.sha(directory/name)!=digest:raise RuntimeError("Sealed artifact changed: "+str(directory/name))
        r=json.loads((directory/"result.json").read_text()) if (directory/"result.json").exists() else {}
        row=dict(id=job["id"],state=job["state"],config=job["config"],charged_runtime_s=job["charged_runtime_s"],
            actual_resources=job.get("actual_resources",{}),hard_limit=job["details"].get("hard_limit",False),
            result_sha256=job["details"]["files"].get("result.json"),evaluation=r.get("evaluation"),
            scope=r.get("scope"),native_success=r.get("success"),native_status=r.get("status"),native_reason=r.get("reason"),
            BC_optimizer_updates=r.get("BC_optimizer_updates",0),BC_metrics=r.get("BC_metrics"),
            qualification=r.get("contracts",{}).get("environment",{}).get("liftoff_qualification"))
        if job["config"]["mode"]=="train" and job["state"]=="succeeded":
            phase=row|dict(method=r["method"],task=r["task"],profile=r["profile"],seed=r["seed"],
                RL_transitions=r["RL_transitions"],metrics=r["metrics"],
                optimizer_attempts=sum(m["optimizer_attempted"] for m in r["metrics"]),
                optimizer_accepted=sum(m["optimizer_accepted"] for m in r["metrics"]),
                optimizer_rejected=sum(m["optimizer_rejected"] for m in r["metrics"]))
            phases.append(phase)
            row.update({k:v for k,v in phase.items() if k!="metrics"})
        summary.append(row)
    spent=sum(j["charged_runtime_s"] for j in jobs);rules=json.loads(AUTH.read_text())
    counts={k:sum(j.get("actual_resources",{}).get(k,0) for j in jobs) for k in gpu.ZERO}
    report=dict(schema="macro2_local_learning_closeout_v3",authorization_sha256=gpu.base.sha(AUTH),
        analysis_source_sha256=gpu.base.sha(Path(__file__).resolve()),
        spent_runtime_s=spent,maximum_runtime_s=rules["aggregate_runtime_s"],unused_runtime_s=rules["aggregate_runtime_s"]-spent,
        Native_slots_spent=sum(j["quota"]["episodes"] for j in jobs),counters=counts,
        peak_sampled_tree_RSS_bytes=max(j["details"].get("peak_total_rss_bytes",0) for j in jobs),
        peak_sampled_total_device_VRAM_bytes=max(j["details"].get("peak_device_vram_bytes",0) for j in jobs),
        resource_hard_stop=any(j["details"].get("hard_limit",False) for j in jobs),
        sustained_RL_transitions=sum(r["RL_transitions"] for r in phases),
        sustained_RL_optimizer_attempts=sum(r["optimizer_attempts"] for r in phases),
        sustained_RL_optimizer_accepted=sum(r["optimizer_accepted"] for r in phases),
        sustained_RL_optimizer_rejected=sum(r["optimizer_rejected"] for r in phases),
        BC_optimizer_updates=sum(r["BC_optimizer_updates"] for r in summary),
        jobs=summary,all_sealed_files_verified=True,all_historical_pins_verified=True,
        account_closed="scientific_closeout" in metadata,
        scientific_conclusion="B edging unqualified; clearance-only prefixes also solved by nonlearning controller; localized hover and full transfer not qualified; no learned naturalness/generalization advantage; HL training remains gated")
    if args.close_account:
        reason="Voluntary scientific closeout: Native slots exhausted; localized placement and transfer unqualified; no further dispatch, no resource halt exoneration or charge refund"
        with supervisor.db() as writable:
            if supervisor._jobs(writable)!=jobs:raise RuntimeError("Account changed during closeout verification")
            writable.execute("INSERT OR IGNORE INTO metadata VALUES('halt',?)",(reason,))
            writable.execute("INSERT INTO metadata VALUES('scientific_closeout',?)",(json.dumps(dict(reason=reason,spent_runtime_s=spent)),))
        report["account_closed"]=True
    report["ledger_sha256"]=gpu.base.sha(RUNS/"ledger.sqlite3")
    output.mkdir(exist_ok=False)
    gpu.base.write(output/"report.json",report)
    columns=("job","method","task","seed","cycle","phase_RL_transitions","mean_reward","successes","failures","optimizer_accepted","optimizer_rejected","proposal_kl_max")
    with (output/"training-curves.csv").open("x",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(columns)
        for phase in phases:
            steps=0
            for row in phase["metrics"]:
                steps+=row["environment_transitions"]
                writer.writerow((phase["id"],phase["method"],phase["task"],phase["seed"],row["cycle"],steps,row["mean_reward"],
                    row["success_transitions"],row["failure_transitions"],row["optimizer_accepted"],row["optimizer_rejected"],row["proposal_kl_max"]))
    curves(phases,output/"reward-curves.svg","reward");curves(phases,output/"episode-success-curves.svg","success")
    print(json.dumps({k:v for k,v in report.items() if k!="jobs"},indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
