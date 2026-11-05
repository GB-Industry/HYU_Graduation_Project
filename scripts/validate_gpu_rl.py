#!/usr/bin/env python3
"""Separate, user-approved 30-minute final GPU RL validation account."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
from scripts import gpu_budget as gpu

AUTH=ROOT/"configs/macro2_gpu_validation_authorization_v2.json"
RUNS=ROOT/"outputs/macro2-gpu-validation-v2"


class Supervisor(gpu.Supervisor):
    authorization_id="macro2-gpu-validation-v2"
    canonical_directory=RUNS
    canonical_authorization=AUTH
    worker_script=Path(__file__).resolve()
    maximum_runtime_s=1800
    maximum_native_intervals=3000
    maximum_updates=12
    maximum_horizon=128

    def __init__(self,directory=RUNS,authorization=AUTH):
        super().__init__(directory,authorization)

    def validate_config(self,config):
        allowed={"mode","nworld","steps","updates","horizon","profile","graph_mode","scenario"}
        if (not isinstance(config,dict) or set(config)-allowed or config.get("mode") not in
                ("learner","transition_parity","contact_fixture")):
            raise ValueError("Only bounded final learner and contact validation modes are authorized")
        c=dict(nworld=16,steps=32,updates=4,horizon=32,profile="baseline",graph_mode="warp",scenario="stance")|config
        for key,maximum in (("nworld",1024),("steps",256),("updates",10),("horizon",128)):
            if type(c[key]) is not int or not 1<=c[key]<=maximum: raise ValueError("Invalid validation knob: "+key)
        if c["profile"] not in gpu.PROFILES or c["graph_mode"] not in ("warp","staged"):
            raise ValueError("Unknown physical profile or graph mode")
        if c["scenario"] not in ("stance","contact_phases","profile_buckets"):
            raise ValueError("Unknown validation scenario")
        if c["scenario"]=="profile_buckets" and c["nworld"]*3>1024:
            raise ValueError("Aggregate profile batch exceeds authorized worlds")
        return c

    def quota(self,c):
        return gpu.ZERO|dict(native_intervals=3000 if c["mode"]!="learner" else 0,
            optimizer_updates=c["updates"]+2 if c["mode"]=="learner" else 0,
            policy_decisions=c["nworld"]*(3 if c["scenario"]=="profile_buckets" else 1)*c["horizon"]*(c["updates"]+3)
                if c["mode"]=="learner" else 0)

    def watcher_command(self,identity):
        return [sys.executable,"-B",str(self.worker_script),"--watch",identity,
            "--directory",str(self.directory),"--authorization",str(self.authorization)]

    def stop_from_sealed_failure(self,identity):
        job=self.get(identity)
        if job["state"]!="failed": raise ValueError("Require a finalized failed job")
        directory=Path(job["output"]); files=job["details"]["files"]
        for name in ("failure.json","worker.log"):
            if gpu.base.sha(directory/name)!=files.get(name): raise ValueError("Sealed failure evidence changed")
        failure=json.loads((directory/"failure.json").read_text()); error=failure["error"]
        if not gpu.resource_failure(error): raise ValueError("Failure is not an allocator/resource stop")
        evidence=dict(job_id=identity,error=error,authorization_sha256=job["authorization_sha256"],
            failure_sha256=files["failure.json"],worker_log_sha256=files["worker.log"],
            supervisor_sha256=gpu.base.sha(directory/"supervisor.json"),charged_runtime_s=job["charged_runtime_s"],
            policy_decisions_reported=failure.get("actual_resources",{}).get("policy_decisions",0),
            policy_decisions_reserved_upper_bound=job["quota"]["policy_decisions"],
            original_job_and_artifacts_unchanged=True)
        with self.db() as db:
            db.execute("INSERT OR IGNORE INTO metadata VALUES('halt',?)",("Sealed resource failure; no further dispatch: "+error,))
            key="resource_stop:"+identity
            existing=db.execute("SELECT value FROM metadata WHERE key=?",(key,)).fetchone()
            if existing and json.loads(existing[0])!=evidence: raise ValueError("Resource stop evidence changed")
            db.execute("INSERT OR IGNORE INTO metadata VALUES(?,?)",(key,json.dumps(evidence,sort_keys=True)))
        path=self.directory/("resource-stop-"+identity+".json")
        if path.exists():
            if json.loads(path.read_text())!=evidence: raise ValueError("Stop receipt changed")
        else: gpu.base.write(path,evidence)
        return evidence


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--run",help="JSON config")
    m.add_argument("--status",action="store_true")
    m.add_argument("--watch",help=argparse.SUPPRESS)
    m.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    m.add_argument("--record-resource-stop",help="Append a stop from a sealed resource failure; never clears a halt")
    p.add_argument("--runtime-cap-s",type=float,default=300)
    p.add_argument("--directory",type=Path,default=RUNS,help=argparse.SUPPRESS)
    p.add_argument("--authorization",type=Path,default=AUTH,help=argparse.SUPPRESS)
    a=p.parse_args(argv); supervisor=Supervisor(a.directory,a.authorization)
    if a.watch: supervisor.watch(a.watch); return 0
    if a.directory!=RUNS or a.authorization!=AUTH: p.error("Synthetic paths are watchdog-test-only")
    if a.worker:
        from scripts.gpu_validation import worker
        return worker(a.worker,supervisor)
    if a.record_resource_stop:
        print(json.dumps(supervisor.stop_from_sealed_failure(a.record_resource_stop),indent=2)); return 0
    if a.status:
        status=supervisor.status()
        print(json.dumps({k:v for k,v in status.items() if k!="jobs"}|dict(jobs=len(status["jobs"])),indent=2)); return 0
    if Path(sys.executable).absolute()!=gpu.RUNTIME: raise ValueError("Use the isolated GPU runtime")
    job=supervisor.reserve(json.loads(a.run),a.runtime_cap_s)
    result=supervisor.execute(job,[str(gpu.RUNTIME),"-B",str(supervisor.worker_script),"--worker",
        str(Path(job["output"])/"request.json")])
    print(json.dumps({k:result[k] for k in ("id","state","charged_runtime_s","output","details")},indent=2))
    return int(result["state"]!="succeeded")


if __name__=="__main__": raise SystemExit(main())
