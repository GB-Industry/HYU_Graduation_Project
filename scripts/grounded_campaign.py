#!/usr/bin/env python3
"""Fresh ten-hour, source-bound grounded LL/HL campaign. No backend at import."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import stat
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
from scripts import gpu_budget as gpu
from scripts.local_learning import json_value

AUTH=ROOT/"configs/macro2_grounded_campaign_authorization_v4.json"
RUNS=ROOT/"outputs/macro2-grounded-campaign-v4"
NATIVE=Path("/home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/bin/python")


class Supervisor(gpu.Supervisor):
    def __init__(self,directory=RUNS,authorization=AUTH):
        self.directory,self.authorization=Path(directory).absolute(),Path(authorization).absolute()
        self.rules=r=json.loads(self.authorization.read_text())
        if (r.get("authorization_id")!="macro2-grounded-campaign-v4" or r.get("approval",{}).get("approved") is not True
                or r["approval"].get("by")!="user" or any(r.get(k) is not True for k in ("native_authorized","gpu_physics_authorized","substantial_rl_authorized"))
                or r.get("cloud_authorized") is not False or r.get("cost_usd")!=0):raise ValueError("Require the new user grant")
        for key,maximum in dict(aggregate_runtime_s=36000,per_job_runtime_s=1800,native_per_job_runtime_s=900,
                standalone_native_qualifications=12,native_episode_starts=26,max_workers=1,max_application_processes=2,
                aggregate_cpu_tree_rss_bytes=4*1024**3,gpu_vram_bytes=5*1024**3,max_nworld=64).items():
            if type(r.get(key)) is not int or not 0<r[key]<=maximum:raise ValueError("Invalid grant limit: "+key)
        if r.get("cleanup_reserve_s")!=5 or r.get("gpu_capacity_reserve_bytes",0)<1024**3:raise ValueError("Require cleanup/capacity reserve")
        if self.directory!=self.directory.resolve() or self.authorization!=self.authorization.resolve():raise ValueError("Require canonical paths")
        if type(r.get("unit_test_only",False)) is not bool:raise ValueError("Synthetic flag must be boolean")
        if r.get("unit_test_only"):
            if not all(p.is_relative_to("/tmp/opencode") for p in (self.directory,self.authorization)):raise ValueError("Synthetic account path")
        elif self.directory!=RUNS or self.authorization!=AUTH or r.get("worktree")!=str(ROOT) or r.get("runs")!=str(RUNS.relative_to(ROOT)):
            raise ValueError("One canonical account/worktree")
        parent=Path(r["inherit_inventory"])
        if gpu.base.sha(parent)!=r["inherit_inventory_sha256"]:raise ValueError("Historical inventory changed")
        r["old_account_sha256"]=json.loads(parent.read_text())["old_account_sha256"]|r["old_account_sha256"]
        caps=r.get("stage_runtime_s",{})
        if set(caps)!={"native_qual","gpu_conformance","gpu_train","native_hl","gpu_eval"} or any(type(v) is not int or v<=0 for v in caps.values()) or sum(caps.values())>r["aggregate_runtime_s"]:
            raise ValueError("Invalid independently bounded stage budgets")
        if self.directory.exists() and not (self.directory/"ledger.sqlite3").exists() and any(self.directory.iterdir()):
            raise ValueError("Do not adopt a nonempty account without its ledger")

    @contextmanager
    def db(self):
        # Validate BEFORE SQLite can create tables or write a rollback journal.
        if self.directory!=self.directory.resolve():raise ValueError("Aliased campaign directory")
        for name in ("ledger.sqlite3","ledger.sqlite3-journal","ledger.sqlite3-wal","ledger.sqlite3-shm"):
            path=self.directory/name
            if path.exists() or path.is_symlink():
                info=path.lstat()
                if not stat.S_ISREG(info.st_mode) or path!=path.resolve() or info.st_nlink!=1:
                    raise ValueError("Aliased/nonregular campaign ledger or journal")
        self.verify_old_accounts()
        with gpu.base.Supervisor.db(self) as db:yield db

    def validate_config(self,config):
        allowed={"mode","control","domain","decisions","seed","nworld","updates","horizon","method","resume","episodes","variant","choice","tempo","refine_hand","direct_motor_rates"}
        if not isinstance(config,dict) or set(config)-allowed or config.get("mode") not in self.rules["stage_runtime_s"]:raise ValueError("Unknown campaign config")
        c=dict(control="teacher",domain="BASE_2ms",decisions=1000,seed=0,nworld=1,updates=32,horizon=128,method="scratch",resume=None,episodes=1,variant="nominal",choice="original",tempo=1.,refine_hand=False,direct_motor_rates=False)|config
        for k,lo,hi in (("decisions",1,2000),("seed",0,100000),("nworld",1,64),("updates",1,256),("horizon",1,128),("episodes",1,2)):
            if type(c[k]) is not int or not lo<=c[k]<=hi:raise ValueError("Invalid knob: "+k)
        if c["control"] not in ("teacher","zero","hybrid","branch","hand_first") or c["domain"] not in ("BASE_2ms","strength_0.9_grip_0.85_2ms","known_longer_2ms"):
            raise ValueError("Unknown physical control/domain")
        if c["method"] not in ("scratch","bc_initialized","residual","rule","no_profile","profile") or c["variant"] not in ("nominal","near","far","forward"):
            raise ValueError("Unknown learning method/world variant")
        if c["choice"] not in ("original","alternative"):raise ValueError("Unknown same-world target choice")
        if type(c["tempo"]) not in (int,float) or not .75<=c["tempo"]<=1.:raise ValueError("Invalid bounded branch tempo")
        if type(c["refine_hand"]) is not bool:raise ValueError("Explicit hand refinement flag")
        if type(c["direct_motor_rates"]) is not bool:raise ValueError("Explicit motor owner flag")
        if c["mode"] in ("native_qual","native_hl") and c["episodes"]!=1:raise ValueError("One Native episode per recorded job")
        if c["resume"] is not None and not isinstance(c["resume"],dict):raise ValueError("Explicit sealed resume binding required")
        return c

    def quota(self,c):
        native=c["mode"] in ("native_qual","native_hl")
        return gpu.ZERO|dict(episodes=c["episodes"] if native else 0,native_intervals=32000*c["episodes"] if native else 0,
            policy_decisions=c["decisions"]*c["episodes"] if native else c["nworld"]*(c["horizon"]*(c["updates"]+2)+(3 if c["method"]=="bc_initialized" else 2)*c["decisions"]),
            optimizer_updates=4096 if c["mode"] in ("native_hl","gpu_train") else 16)

    def reserve(self,config,runtime_cap_s=900):
        c=self.validate_config(config)
        if (type(runtime_cap_s) not in (int,float) or not math.isfinite(runtime_cap_s) or not 6<=runtime_cap_s<=self.rules["per_job_runtime_s"]
                or c["mode"] in ("native_qual","native_hl") and runtime_cap_s>self.rules["native_per_job_runtime_s"]):raise ValueError("Invalid cleanup-inclusive runtime cap")
        snapshot=gpu.base.sources();quota=self.quota(c)
        with self.db() as db:
            status=self._status(db);jobs=status["jobs"]
            if status["halt_reason"] or any(j["state"] not in gpu.base.FINAL or j["state"]=="uncertain" for j in jobs):raise RuntimeError("Halted/unknown/busy campaign")
            if c["mode"]=="native_qual" and sum(j["config"]["mode"]=="native_qual" for j in jobs)>=self.rules["standalone_native_qualifications"]:
                raise RuntimeError("Standalone Native qualification slots exhausted")
            if status["episode_slots_spent"]+quota["episodes"]>self.rules["native_episode_starts"]:raise RuntimeError("Total Native episode cap")
            stage_used=sum(j["charged_runtime_s"] if j["state"] in gpu.base.FINAL else j["runtime_cap_s"] for j in jobs if j["config"]["mode"]==c["mode"])
            if runtime_cap_s>min(status["remaining_unreserved_runtime_s"],self.rules["stage_runtime_s"][c["mode"]]-stage_used):raise RuntimeError("Aggregate/stage runtime exhausted")
            self.verify_old_accounts();identity=uuid.uuid4().hex
            job=dict(id=identity,state="reserved",kind="check" if self.rules.get("unit_test_only") else "grounded",
                config=c,quota=quota,runtime_cap_s=float(runtime_cap_s),sources=snapshot,producer_git=None,
                fingerprint=hashlib.sha256(json.dumps(dict(config=c,sources=snapshot),sort_keys=True).encode()).hexdigest(),
                output=str(self.directory/identity),authorization_sha256=gpu.base.sha(self.authorization),charged_runtime_s=0.,
                boot_id=gpu.base.boot(),reserved_at_utc=time.time())
            db.execute("INSERT INTO jobs VALUES(?,?)",(identity,json.dumps(job)))
        try:
            Path(job["output"]).mkdir(exist_ok=False);gpu.base.write(Path(job["output"])/"request.json",job)
        except BaseException:self.cancel(identity);raise
        return job

    def watcher_command(self,identity):
        return [sys.executable,"-B",str(Path(__file__).resolve()),"--watch",identity,"--directory",str(self.directory),"--authorization",str(self.authorization)]

    def command(self,job):
        runtime=NATIVE if job["config"]["mode"]=="native_qual" else gpu.RUNTIME
        return [str(runtime),"-B",str(Path(__file__).resolve()),"--worker",str(Path(job["output"])/"request.json")]

    def execute(self,job,command):
        gpu.base.WorkerBudget.verify_request(job,self.get(job["id"]));self.verify_old_accounts()
        if not self.rules.get("unit_test_only"):
            if Path(sys.executable).absolute()!=gpu.RUNTIME or command!=self.command(job):raise ValueError("Canonical fresh launcher/worker only")
            if any(n.split(".")[0] in ("mujoco","jax","warp","torch") for n in sys.modules):raise RuntimeError("Backend-free launcher required")
        if job["sources"]!=gpu.base.sources():raise RuntimeError("Reserved source inventory changed")
        return gpu.base.Supervisor.execute(self,job,command)


def native_qualification(c,budget,output):
    import numpy as np
    from boulder_v1.hybrid_options import HybridOptionLibrary,build_current_owner
    from boulder_v1.target_control import prepare_target_control,pack_target_observation,FootTarget
    from scripts.evaluation_support import QualityMeter
    from boulder_v1.schema import Limb
    library=HybridOptionLibrary.load(ROOT);teacher=c["control"]
    rows=[];obs_rows=[];next_rows=[];actions=[];durations=[];initial=None;info={};terminated=False
    with budget.native_guard(), (output/"decisions.jsonl").open("x") as log:
        branch=None
        if teacher=="hand_first":
            from boulder_v1.single_option import build_single_hybrid_owner
            env,guide,branch=build_single_hybrid_owner(library,c["domain"],budget,refine_hand=c["refine_hand"],direct_motor_rates=c["direct_motor_rates"]);owner=None
        elif teacher=="branch":
            from boulder_v1.branch_skills import build_branch_owner
            env,guide,branch=build_branch_owner(library,c["domain"],budget,target_choice=c["choice"],layout=c["variant"],
                foot_transit_clearance_m=.005,foot_transit_lift_limit_m=.04,tempo=c["tempo"]);owner=None
        elif teacher=="hybrid":
            env,guide,_=build_current_owner(library,c["domain"],budget,mode="first_foot");owner=None
        else:
            owner=prepare_target_control(library,c["domain"],budget);env,guide=owner.env,owner.guide
        meter=QualityMeter(env)
        target_id=env.goal[1]
        moving=env.goal[0];moving_index=list(Limb).index(moving)
        if branch is not None:gpu.base.write(output/"branch-manifest.json",json_value(branch))
        with meter.observe("source"):
            obs,info=env.reset(seed=c["seed"]) if owner is None else owner.reset()
        if teacher=="hand_first":branch["admitted_rebase"]=guide.rebase_at_admitted_source(env)
        initial=dict(qpos=env.data.qpos.tolist(),qvel=env.data.qvel.tolist(),reference=list(env.q_ref),time_s=float(env.data.time))
        log.write(json.dumps(dict(initial=initial))+"\n");log.flush()
        for index in range(c["decisions"]):
            if gpu.base.clock()-budget._started_clock>budget.job["runtime_cap_s"]-30.:break
            before={k:np.asarray(v).copy() for k,v in obs.items()}
            action=np.zeros(26,np.float32) if teacher=="zero" else guide.action(env) if owner is None else owner.teacher_action()
            with meter.observe("actions",moving_limb=moving):
                obs,reward,terminated,truncated,info=env.step(action) if owner is None else owner.step(action)
            rows.append(dict(index=index,native_time_s=float(env.data.time),reward=reward,info=json_value(info),qpos=env.data.qpos.tolist(),
                qvel=env.data.qvel.tolist(),ctrl=env.data.ctrl.tolist(),eq_active=env.data.eq_active.tolist()))
            log.write(json.dumps(rows[-1],allow_nan=False)+"\n");log.flush()
            if owner is not None:
                a,_=pack_target_observation(before);b,_=pack_target_observation(obs)
                obs_rows.append(a);next_rows.append(b);actions.append(np.asarray(action));durations.append(info["elapsed_s"])
            if truncated:raise RuntimeError("Operational truncation is not a qualified physical episode")
            if terminated:break
    if actions:
        with (output/"causal.npz").open("xb") as stream:np.savez_compressed(stream,observations=np.array(obs_rows),next_observations=np.array(next_rows),
            actions=np.array(actions),elapsed_s=np.array(durations))
    target_error=float(np.linalg.norm(obs["target_relative"]-obs["end_effector_relative"][moving_index]))
    success=bool(info.get("task_contract_qualified",info.get("single_success",info.get("foot_success",False)))) and target_error<=.01
    return dict(complete=True,control=teacher,domain=c["domain"],qualified_target_transfer=success,terminated=terminated,
        evaluation_horizon_exhausted=not terminated,physical_failure=info.get("physical_failure",False),error=info.get("error"),
        initial=initial,final_info=json_value(info),events=json_value(env.events),quality=json_value(meter.summary()),decisions=rows,
        target_error_m=target_error,
        native_intervals=budget.actual["native_intervals"],target=FootTarget("left_foot",target_id).__dict__ if moving.is_foot else dict(source="right_hand",target=target_id,kind="hand",readiness_s=.5),branch_manifest=json_value(branch),
        model_xml_sha256=env.fixture_inputs["model_xml_sha256"],
        versions=dict(mujoco=__import__("mujoco").__version__,numpy=np.__version__),scope="Fresh full-body Native control, actual target/load/readiness; no sparse restart")


def gpu_conformance(c,budget,output,supervisor):
    import jax
    import jax.numpy as jp
    import numpy as np
    from boulder_v1.gpu_target_env import GpuTargetEnv
    profile={"BASE_2ms":"baseline","known_longer_2ms":"longer","strength_0.9_grip_0.85_2ms":"baseline"}[c["domain"]]
    if c["domain"]=="strength_0.9_grip_0.85_2ms":raise ValueError("Weak-profile device model must be explicitly compiled, no baseline substitution")
    parent=None;actions=None
    if c["control"]=="teacher":
        if c["resume"] is None or set(c["resume"])!={"native_job"}:raise ValueError("Actual qualified Native control trace required")
        parent=supervisor.get(c["resume"]["native_job"]);path=Path(parent["output"])
        if parent["state"]!="succeeded" or parent["config"]["domain"]!=c["domain"]:raise ValueError("Native producer/domain mismatch")
        for name in ("result.json","causal.npz"):
            if gpu.base.sha(path/name)!=parent["details"]["files"].get(name):raise ValueError("Native control evidence changed")
        record=json.loads((path/"result.json").read_text())
        if not record["qualified_target_transfer"]:raise ValueError("No qualified Native positive control")
        with np.load(path/"causal.npz",allow_pickle=False) as data:actions=data["actions"].copy()
    env=GpuTargetEnv(c["nworld"],profile);state=env.reset();jax.block_until_ready(state)
    initial=np.asarray(state.data.qpos).copy();rows=[]
    for index in range(c["decisions"]):
        if bool(jp.all(state.done)):break
        action=np.zeros(26,np.float32) if actions is None or index>=len(actions) else actions[index]
        budget.charge("policy_decisions",c["nworld"])
        state=env.step(state,jp.broadcast_to(jp.asarray(action,jp.float32),(c["nworld"],26)));jax.block_until_ready(state.obs)
        rows.append(dict(index=index,qpos=np.asarray(state.data.qpos[0]).tolist(),qvel=np.asarray(state.data.qvel[0]).tolist(),
            reference=np.asarray(state.reference[0]).tolist(),support_fraction=float(state.support_fraction[0]),
            failure=np.asarray(state.failure).tolist(),success=np.asarray(state.success).tolist(),
            foot_state=np.asarray(state.obs[:,env.observation_layout["foot_state"][0]:env.observation_layout["foot_state"][1]]).tolist(),
            hand_state=np.asarray(state.obs[:,env.observation_layout["hand_state"][0]:env.observation_layout["hand_state"][1]]).tolist(),
            obs=np.asarray(state.obs[0]).tolist()))
        if bool(jp.any(state.operational_abort)):raise RuntimeError("Operational simulation overflow in conformance")
    with (output/"trace.npz").open("xb") as stream:
        np.savez_compressed(stream,qpos=np.array([r["qpos"] for r in rows]),qvel=np.array([r["qvel"] for r in rows]),
            reference=np.array([r["reference"] for r in rows]),observations=np.array([r["obs"] for r in rows]))
    lo,hi=env.observation_layout["target_relative"];el,eh=env.observation_layout["end_effector_relative"]
    errors=jp.linalg.norm(state.obs[:,lo:hi]-state.obs[:,el:eh].reshape(c["nworld"],4,3)[:,2],axis=-1)
    return dict(complete=True,control=c["control"],successes=int(jp.sum(state.success)),failure_codes=np.asarray(state.failure).tolist(),
        target_errors_m=np.asarray(errors).tolist(),final_native_ticks=np.asarray(state.ticks).tolist(),
        support_fraction=np.asarray(state.support_fraction).tolist(),separated=np.asarray(state.separated[:,2]).tolist(),
        assigned=np.asarray(state.assigned).tolist(),support_ticks=np.asarray(state.support_ticks).tolist(),
        initial_qpos=initial.tolist(),initial_Native_qpos_error_max=float(np.max(np.abs(initial-np.array(record["initial"]["qpos"])))) if parent else None,
        controller_contract=env.contracts,model_identity={k:env.identity[k] for k in ("model_xml_sha256","nq","nv","nu")},
        decisions=rows,native_physics_intervals=0,physics_source_preparation_intervals=c["nworld"]*1000,
        scope="Fresh MJX-Warp source and measured-state controller; Native ACTION replay only, no state/force adoption; not a closed-loop GPU expert")


def worker(request,supervisor):
    job=json.loads(Path(request).read_text());budget=None;output=Path(job["output"])
    if Path(request)!=output/"request.json" or output!=supervisor.directory/job["id"]:raise ValueError("Canonical request required")
    try:
        budget=gpu.prove_worker(job,supervisor)
        os.environ.update(PYTHONDONTWRITEBYTECODE="1",MUJOCO_GL="egl",XLA_PYTHON_CLIENT_PREALLOCATE="false",
            WARP_CACHE_PATH=str(supervisor.directory/"warp-cache"),JAX_COMPILATION_CACHE_DIR=str(supervisor.directory/"jax-cache"))
        os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]));c=job["config"]
        if c["mode"]=="native_qual":
            os.environ.update(CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu")
            result=native_qualification(c,budget,output)
        elif c["mode"]=="gpu_conformance":
            os.environ["JAX_PLATFORMS"]="cuda"
            import mujoco
            def forbidden(*a,**k):raise RuntimeError("No Native integration in GPU-only conformance")
            for module in (mujoco,mujoco._functions):
                for name in ("mj_step","mj_step1","mj_step2"):setattr(module,name,forbidden)
            result=gpu_conformance(c,budget,output,supervisor)
        elif c["mode"] in ("gpu_train","gpu_eval"):
            os.environ["JAX_PLATFORMS"]="cuda"
            import mujoco
            def forbidden(*a,**k):raise RuntimeError("No Native integration in GPU learning")
            for module in (mujoco,mujoco._functions):
                for name in ("mj_step","mj_step1","mj_step2"):setattr(module,name,forbidden)
            from scripts.grounded_learning import run
            result=run(c,budget,output,supervisor)
        else:raise ValueError("Campaign stage worker not implemented; do not substitute a smoke test")
        supervisor.verify_old_accounts();gpu.base.write(output/"result.json",json_value(result)|dict(actual_resources=budget.actual));return 0
    except BaseException as exc:
        import traceback
        if gpu.resource_failure(exc):supervisor.record_resource_failure(job["id"],exc)
        gpu.base.write(output/"failure.json",dict(error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc(),
            actual_resources=gpu.ZERO.copy() if budget is None else budget.actual));return 1
    finally:
        with supervisor.db() as db:
            live=json.loads(db.execute("SELECT payload FROM jobs WHERE id=?",(job["id"],)).fetchone()[0])
            supervisor._put(db,live|dict(actual_resources=gpu.ZERO.copy() if budget is None else budget.actual))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--run");m.add_argument("--status",action="store_true");m.add_argument("--watch");m.add_argument("--worker",type=Path)
    p.add_argument("--runtime-cap-s",type=float,default=900);p.add_argument("--directory",type=Path,default=RUNS);p.add_argument("--authorization",type=Path,default=AUTH)
    a=p.parse_args(argv);s=Supervisor(a.directory,a.authorization)
    if a.watch:s.watch(a.watch);return 0
    if a.directory!=RUNS or a.authorization!=AUTH:p.error("Alternate paths are synthetic-test only")
    if a.worker:return worker(a.worker,s)
    if a.status:
        status=s.status();print(json.dumps({k:v for k,v in status.items() if k!="jobs"}|dict(jobs=len(status["jobs"])),indent=2));return 0
    job=s.reserve(json.loads(a.run),a.runtime_cap_s)
    try:result=s.execute(job,s.command(job))
    except BaseException:
        if s.get(job["id"])["state"]=="reserved":s.cancel(job["id"])
        raise
    print(json.dumps({k:result[k] for k in ("id","state","charged_runtime_s","output","details")},indent=2));return int(result["state"]!="succeeded")


if __name__=="__main__":raise SystemExit(main())
