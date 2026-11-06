"""Proven-worker grounded PPO. Imports/physics occur only through run()."""
import json
import math
import os
import time
from pathlib import Path


def evaluation_headroom(remaining_s,last_chunk_s=None):
    """A cooperative evaluation boundary, never a resource-halt override."""
    if not math.isfinite(remaining_s):return False
    if last_chunk_s is not None and (not math.isfinite(last_chunk_s) or last_chunk_s<0):return False
    needed=130. if last_chunk_s is None else max(20.,2.*last_chunk_s+10.)
    return remaining_s>needed


def source_controls(c,supervisor):
    from scripts import gpu_budget as gate
    import numpy as np
    spec=c["resume"] or {}
    if not {"native_job","gpu_validation_job"}<=set(spec):raise ValueError("Grounded positive and GPU conformance evidence required")
    native=supervisor.get(spec["native_job"]);gpu=supervisor.get(spec["gpu_validation_job"])
    if any(j["state"]!="succeeded" for j in (native,gpu)):raise ValueError("Unsuccessful control producer")
    paths=[Path(j["output"]) for j in (native,gpu)]
    for job,path,names in ((native,paths[0],("result.json","causal.npz")),(gpu,paths[1],("result.json","trace.npz"))):
        for name in names:
            if gate.base.sha(path/name)!=job["details"]["files"].get(name):raise ValueError("Grounded source evidence changed")
    nr=json.loads((paths[0]/"result.json").read_text());gr=json.loads((paths[1]/"result.json").read_text())
    if (not nr["qualified_target_transfer"] or gr["successes"]!=gpu["config"]["nworld"]
            or gpu["config"].get("resume",{}).get("native_job")!=native["id"]
            or native["config"]["domain"]!=c["domain"]):raise ValueError("Physical control gates not satisfied")
    with np.load(paths[0]/"causal.npz",allow_pickle=False) as a:native_data={k:a[k].copy() for k in a.files}
    with np.load(paths[1]/"trace.npz",allow_pickle=False) as a:validation=a["observations"].copy()
    return native,gpu,nr,gr,native_data,validation


def run(c,budget,output,supervisor):
    import jax
    import jax.numpy as jp
    import numpy as np
    import optax
    from dataclasses import replace
    from boulder_v1.gpu_target_env import GpuTargetEnv,ABI
    from boulder_v1 import gpu_learning as g
    from scripts import gpu_budget as gate
    from scripts.local_learning import json_value
    native,gpu,nr,gr,data,validation=source_controls(c,supervisor)
    if c["domain"]!="BASE_2ms":raise ValueError("No profile substitution in learning candidate")
    env=GpuTargetEnv(c["nworld"])
    if env.identity["model_xml_sha256"]!=gr["model_identity"]["model_xml_sha256"]:raise ValueError("Conformance/model changed")
    cfg=g.PPOConfig(mode=c["method"],learning_rate=1e-5,initial_std=.05,epochs=2,minibatches=2,gamma=.999,actor_mean_bound=0.)
    contracts=dict(model_abi={k:env.identity[k] for k in ("model_xml_sha256","nq","nv","nu")},
        observation=dict(id=ABI+":observation",size=362),action=dict(id=ABI+":action",size=26),profile="baseline",environment=env.contracts)
    baseline=None
    if c["method"]=="residual":
        tape=jp.asarray(data["actions"],jp.float32)
        class ReplayPrior:
            uses_state=True
            def __call__(self,state):
                index=jp.maximum(0,(state.ticks-1000)//env.decimation)
                return jp.where((index<len(tape))[:,None],tape[jp.minimum(index,len(tape)-1)],0.)
        baseline=ReplayPrior()
        contracts["baseline"]=dict(id="qualified_Native_action_prior_v1",native_job=native["id"],
            causal_sha256=native["details"]["files"]["causal.npz"],scope="Recorded control prior for this fixed target; no state/force adoption; zero-residual comparator required")
    learner=g.init_learner(362,seed=c["seed"],config=cfg);demos=None;bc_metrics=None
    if c["method"]=="bc_initialized":
        folder=output/"demonstrations";folder.mkdir(exist_ok=False)
        # Validation is another actual GPU episode. Its prior endpoint is the
        # next command's causal observation; never pair a command with its result.
        obs=np.concatenate((data["observations"],validation[:-1])).astype(np.float32)
        actions=np.concatenate((data["actions"],data["actions"][1:len(validation)])).astype(np.float32)
        ids=np.r_[np.zeros(len(data["actions"]),np.int32),np.ones(len(validation)-1,np.int32)]
        with (folder/"data.npz").open("xb") as stream:np.savez_compressed(stream,observations=obs,actions=actions,episode_id=ids)
        digest=gate.base.sha(folder/"data.npz")
        gate.base.write(folder/"validation.json",dict(schema="boulder_gpu_demonstration_validation_v1",accepted=True,data_sha256=digest,contracts=contracts,
            episodes={str(i):dict(physical_success=True,action_alignment_verified=True,no_scripted_attachments=True) for i in (0,1)},
            scope="Actual Native positive / separate GPU conformance episode. Same fixed target, no heldout-world claim."))
        gate.base.write(folder/"manifest.json",dict(schema=g.DEMONSTRATION_SCHEMA,accepted=True,export_kind="validated_control_demonstrations",contracts=contracts,
            data=dict(file="data.npz",sha256=digest),validation=dict(file="validation.json",sha256=gate.base.sha(folder/"validation.json")),
            split=dict(train_episode_ids=[0],validation_episode_ids=[1]),collection_cost=dict(native_intervals=nr["native_intervals"],
                active_seconds=native["charged_runtime_s"]+gpu["charged_runtime_s"],usd=0.),collection_cost_already_charged_to_producer_jobs=True))
        demos=g.load_demonstrations(folder/"manifest.json",expected_contracts=contracts)
        contracts["demonstrations"]=dict(manifest_sha256=demos.manifest_sha256,native_job=native["id"],GPU_job=gpu["id"])
    spec=c["resume"]
    if "checkpoint_job" in spec:
        parent=supervisor.get(spec["checkpoint_job"]);name=spec["checkpoint"]
        if parent["state"]!="succeeded" or Path(name).name!=name:raise ValueError("Require sealed checkpoint")
        path=Path(parent["output"])/name
        for file in ("manifest.json","state.npz"):
            if gate.base.sha(path/file)!=parent["details"]["files"].get(name+"/"+file):raise ValueError("Resume checkpoint changed")
        previous=json.loads((path/"manifest.json").read_text())["contracts"]
        for key in ("model_abi","observation","action","profile","baseline"):
            if previous.get(key)!=contracts.get(key):raise ValueError("Checkpoint ABI/physical prior mismatch")
        learner,restored,_=g.load_checkpoint(path,expected_contracts=previous)
        if restored!=cfg:raise ValueError("Explicit unchanged PPO hyperparameters required")
        if "demonstrations" in previous:contracts["demonstrations"]=previous["demonstrations"]
    elif demos is not None:
        # BC has no behavior-policy trust region. It is supervised imitation,
        # finite-checked separately, and physically evaluated BEFORE PPO.
        observations=jp.asarray(demos.train_obs);labels=jp.asarray(demos.train_actions)
        learner=learner._replace(stats=g.update_stats(learner.stats,observations))
        normalized=g.normalize(learner.stats,observations);bc_optimizer=g.optimizer(replace(cfg,learning_rate=1e-3))
        bc_state=bc_optimizer.init(learner.params)
        def supervised(params,state):
            def loss(p):
                mean,_,_=g.actor_critic(p,normalized,cfg.actor_mean_bound)
                return jp.mean(jp.square(jp.tanh(mean)-labels))
            value,gradient=jax.value_and_grad(loss)(params);updates,state=bc_optimizer.update(gradient,state,params)
            candidate=optax.apply_updates(params,updates)
            finite=jp.isfinite(value)&jp.all(jp.array([jp.all(jp.isfinite(v)) for v in jax.tree.leaves((candidate,state))]))
            return candidate,state,value,finite
        supervised=jax.jit(supervised);losses=[]
        for _ in range(100):
            budget.charge("optimizer_updates");params,bc_state,loss,finite=supervised(learner.params,bc_state)
            if not bool(finite):raise RuntimeError("Nonfinite supervised BC initialization")
            learner=learner._replace(params=params,step=learner.step+1,accepted=learner.accepted+1,
                bc_attempts=learner.bc_attempts+1,bc_accepted=learner.bc_accepted+1,bc_samples=learner.bc_samples+len(labels))
            losses.append(float(loss))
        learner=learner._replace(opt_state=g.optimizer(cfg).init(learner.params))
        validation_mean,_,_=g.actor_critic(learner.params,g.normalize(learner.stats,jp.asarray(demos.validation_obs)),cfg.actor_mean_bound)
        bc_metrics=dict(optimizer_attempted=100,optimizer_accepted=100,optimizer_rejected=0,training_samples=100*len(labels),
            heldout_action_mse=float(jp.mean(jp.square(jp.tanh(validation_mean)-jp.asarray(demos.validation_actions)))),
            loss_first=losses[0],loss_last=losses[-1],PPO_moments_reset_after_imitation=True,RL_transitions=0,
            method="finite_checked_supervised_action_MSE_not_PPO")
        gate.base.write(output/"bc-initialization.json",bc_metrics)
        g.save_checkpoint(output/"bc-initialized",learner,config=cfg,contracts=contracts,curriculum=dict(stage="BC_only",completed_rollouts=0))
        del supervised,observations,labels,normalized,bc_state
    def evaluate_chunk(initial,policy,valid_steps):
        def interval(s,index):
            active=(~s.done)&(index<valid_steps)
            base=None if baseline is None else baseline(s)
            action=g.policy_action(policy,s.obs,baseline=base,residual_scale=cfg.residual_scale,mean_bound=cfg.actor_mean_bound)[0]
            after=jax.lax.cond(jp.any(active),lambda _:env.step(s,action),lambda _:s,operand=None)
            return after,(jp.where(active,after.reward,0.),jp.where(active,after.elapsed,0.))
        final,(reward,duration)=jax.lax.scan(interval,initial,jp.arange(32))
        return final,jp.sum(reward,axis=0),jp.sum(duration,axis=0)
    evaluate_chunk=jax.jit(evaluate_chunk)
    def evaluate_bounded(initial,policy,label):
        state=initial;returns=jp.zeros(c["nworld"]);duration=jp.zeros(c["nworld"]);completed=0;last_wall=None
        with (output/(label+"-progress.jsonl")).open("x") as progress:
            while completed<c["decisions"] and not bool(jp.all(state.done)):
                remaining=budget.job["runtime_cap_s"]-(gate.base.clock()-budget._started_clock)
                if not evaluation_headroom(remaining,last_wall):break
                steps=min(32,c["decisions"]-completed);budget.charge("policy_decisions",steps*c["nworld"])
                start_chunk=time.monotonic();state,reward,dt=evaluate_chunk(state,policy,jp.asarray(steps,jp.int32));jax.block_until_ready(state.obs)
                last_wall=time.monotonic()-start_chunk;returns+=reward;duration+=dt;completed+=steps
                if bool(jp.any(state.operational_abort)):raise RuntimeError("Operational simulation overflow in bounded evaluation")
                progress.write(json.dumps(dict(decisions_checked=completed,chunk_wall_s=last_wall,successes=int(jp.sum(state.success)),
                    failure_codes=np.asarray(state.failure).tolist(),remaining_runtime_s=budget.job["runtime_cap_s"]-(gate.base.clock()-budget._started_clock)))+"\n")
                progress.flush();os.fsync(progress.fileno())
        complete=completed>=c["decisions"] or bool(jp.all(state.done))
        return state,returns,duration,dict(complete=complete,decisions_checked=completed,planned_decisions=c["decisions"],
            cooperative_headroom_stop=not complete)
    bc_only_evaluation=None
    if bc_metrics is not None:
        initial_bc=env.reset();bc_final,bc_returns,bc_duration,bc_status=evaluate_bounded(initial_bc,learner,"bc-only-evaluation")
        bc_only_evaluation=dict(successes=int(jp.sum(bc_final.success)),failure_codes=np.asarray(bc_final.failure).tolist(),
            separated_worlds=int(jp.sum(bc_final.separated[:,2])),status=bc_status,scope="Imitation-only frozen policy BEFORE any PPO interaction")
        gate.base.write(output/"bc-only-evaluation.json",bc_only_evaluation)
        del initial_bc,bc_final,bc_returns,bc_duration
        if not bc_status["complete"]:raise RuntimeError("Insufficient measured evaluation headroom before PPO; no silent admission")
    initial_steps=int(learner.environment_transitions);initial_attempts=int(learner.step);initial_accepted=int(learner.accepted);initial_rejected=int(learner.rejected)
    state=env.reset();jax.block_until_ready(state);kernels=g.training_kernels(env,c["horizon"],cfg,baseline)
    metrics=[];start=time.monotonic()
    if c["mode"]=="gpu_train":
        with (output/"metrics.jsonl").open("x") as log:
            for index in range(c["updates"]):
                if gate.base.clock()-budget._started_clock>budget.job["runtime_cap_s"]-240.:break
                budget.charge("policy_decisions",c["nworld"]*c["horizon"])
                state,learner,m=g.train(env,state,updates=1,horizon=c["horizon"],budget=budget,learner=learner,config=cfg,
                    baseline=baseline,demonstrations=demos,kernels=kernels)
                m=json_value(jax.device_get(m))|dict(cycle=index,wall_s=time.monotonic()-start,total_RL_transitions=int(learner.environment_transitions))
                metrics.append(m);log.write(json.dumps(m,allow_nan=False)+"\n");log.flush();os.fsync(log.fileno())
                if not m["proposals_finite"]:raise RuntimeError("Nonfinite PPO proposal")
                if (index+1)%16==0:
                    g.save_checkpoint(output/f"checkpoint-{int(learner.rollouts):010d}",learner,config=cfg,contracts=contracts,
                        curriculum=dict(stage="grounded_first_foot",completed_rollouts=int(learner.rollouts)))
        final_checkpoint=output/f"checkpoint-{int(learner.rollouts):010d}"
        if metrics and not final_checkpoint.exists():g.save_checkpoint(final_checkpoint,learner,config=cfg,contracts=contracts,
            curriculum=dict(stage="grounded_first_foot",completed_rollouts=int(learner.rollouts)))
    del state,kernels
    initial=env.reset();evaluation=[];previous=None
    for repeat in range(2):
        final,returns,duration,status=evaluate_bounded(initial,learner,"evaluation-"+str(repeat))
        if bool(jp.any(final.operational_abort)):raise RuntimeError("Operational simulation overflow in evaluation")
        lo,hi=env.observation_layout["target_relative"];el,eh=env.observation_layout["end_effector_relative"]
        errors=jp.linalg.norm(final.obs[:,lo:hi]-final.obs[:,el:eh].reshape(c["nworld"],4,3)[:,2],axis=-1)
        qpos=np.asarray(final.data.qpos).copy()
        evaluation.append(dict(successes=int(jp.sum(final.success)),failures=int(jp.sum(final.failure>0)),failure_codes=np.asarray(final.failure).tolist(),
            target_error_mean_m=float(jp.mean(errors)),duration_mean_s=float(jp.mean(duration)),return_mean=float(jp.mean(returns)),
            separated_worlds=int(jp.sum(final.separated[:,2])),acquired_worlds=int(jp.sum(final.assigned[:,2]==env.target_holds[2])),
            work_J_mean=float(jp.mean(final.work)),reference_ROM_margin_rad=float(jp.min(jp.minimum(final.reference-env.ranges[:,0],env.ranges[:,1]-final.reference))),
            evaluation_status=status,
            repeated_qpos_max_abs=None if previous is None else float(np.max(np.abs(qpos-previous)))))
        previous=qpos;del final,returns,duration
        gate.base.write(output/("evaluation-"+str(repeat)+".json"),evaluation[-1])
        if not status["complete"]:break
    return dict(complete=True,method=c["method"],seed=c["seed"],RL_transitions=int(learner.environment_transitions)-initial_steps,
        PPO_optimizer_attempts=int(learner.step)-initial_attempts,PPO_accepted=int(learner.accepted)-initial_accepted,PPO_rejected=int(learner.rejected)-initial_rejected,
        BC_optimizer_updates=0 if bc_metrics is None else int(bc_metrics["optimizer_attempted"]),BC_metrics=json_value(bc_metrics),
        BC_only_evaluation=bc_only_evaluation,
        metrics=metrics,evaluation=evaluation,contracts=contracts,physical_qualification="actual grounded task, not qualified policy unless evaluated success",
        GUP_source_preparation_intervals=c["nworld"]*1000)
