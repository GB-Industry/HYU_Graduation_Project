"""Supervised natural-rest engineering and teacher-free learning worker."""
import json
from pathlib import Path
import time


def headroom(budget, seconds=120.):
    from scripts.stage1_campaign import base
    budget.check()
    return budget.job["runtime_cap_s"]-(base.clock()-budget._started_clock)>seconds


def load_bank(c, supervisor):
    from scripts.stage1_campaign import read_json
    parent=supervisor.get(c["bank_job"])
    if parent["state"]!="succeeded":raise ValueError("Require sealed bank producer")
    name="validated-bank.json" if parent["config"]["mode"]=="gpu_validate" else "bank.json"
    if name not in parent["details"]["files"]:raise ValueError("Sealed bank missing")
    bank=read_json(Path(parent["output"])/name)
    if bank["fixture"]!=c["fixture"]:raise ValueError("Fixture/bank mismatch")
    return bank


def pose_search(c,budget,output):
    from boulder_v1.natural_stance import author_bank
    from scripts.stage1_campaign import write_json
    bank=author_bank(c,budget)
    write_json(output/"bank.json",bank)
    (output/"model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True,admitted_starts=len(bank["starts"]),rejected=len(bank["rejected"]),
        RL_transitions=0,physical_validated=False,scope="Instantaneous admission only; real holds still required")


def qualify_bank(c,budget,output,supervisor):
    """Join already sealed, independently integrated Native/device witnesses."""
    import copy
    import numpy as np
    from scripts.stage1_campaign import read_json,write_json
    gpu=supervisor.get(c["bank_job"]);native=supervisor.get(c["trace_job"])
    if gpu["config"]["mode"]!="gpu_validate" or native["config"]["mode"]!="native_qual" or native["state"]!="succeeded":
        raise ValueError("Require actual successful GPU/Native qualification producers")
    bank=load_bank(c,supervisor);gp=Path(gpu["output"]);npth=Path(native["output"])
    nr=read_json(npth/"qualification.json");gr=read_json(gp/"result.json")
    if (not nr["physical_valid"] or nr["fixture"]!=c["fixture"] or nr["controller"]!=bank["controller"]
            or nr["scoring_effort"]["upper"]>.15 or nr["scoring_effort"]["scoring_duration_s"]<9.99
            ):raise ValueError("Physical/effort gates incomplete")
    index=next(i for i,m in enumerate(gr["metrics"]) if m["start_id"]==nr["pose_id"])
    with np.load(gp/"zero-trace.npz",allow_pickle=False) as trace:
        q=trace["qpos"][-1,index];v=trace["qvel"][-1,index]
    gm=gr["metrics"][index]
    if not policy_success(gm):raise ValueError("Matched GPU source did not meet physical resting gate")
    errors=dict(root_position_m=float(np.max(np.abs(q[:3]-np.asarray(nr["final_qpos"][:3])))),
        joint_position_rad=float(np.max(np.abs(q[7:]-np.asarray(nr["final_qpos"][7:])))),
        root_linear_velocity_m_s=float(np.max(np.abs(v[:3]-np.asarray(nr["final_qvel"][:3])))),
        hinge_velocity_rad_s=float(np.max(np.abs(v[6:]-np.asarray(nr["final_qvel"][6:])))),
        per_joint_RMS_torque_Nm=float(np.max(np.abs(np.asarray(gm["motor_torque_RMS_Nm"])-nr["scoring_effort"]["per_joint_RMS_Nm"]))),
        normalized_arm_effort_abs=abs(gm["upper_motor_normalized_torque_squared_time_mean"]-nr["scoring_effort"]["upper"]))
    limits=dict(root_position_m=.002,joint_position_rad=.002,root_linear_velocity_m_s=.02,
        hinge_velocity_rad_s=.05,per_joint_RMS_torque_Nm=.05,normalized_arm_effort_abs=.0001)
    passed=all(errors[k]<=limits[k] for k in limits)
    proof=dict(passed=passed,errors=errors,limits=limits,Native_job=native["id"],GPU_job=gpu["id"],
        scope="Matched independent 2.5s source plus10s fixed-rate controller; endpoint state and integrated torque, not bitwise contact/patch trajectory parity")
    write_json(output/"conformance.json",proof)
    if not passed:return dict(complete=True,qualification_gate=False,conformance=proof)
    accepted=copy.deepcopy(bank);accepted["qualification"]=proof
    write_json(output/"bank.json",accepted)
    (output/"model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True,qualification_gate=True,conformance=proof,training_gate=gr["training_gate"])


def posture_bank(c,budget,output,supervisor):
    import copy
    from scripts.stage1_campaign import write_json
    bank=copy.deepcopy(load_bank(c,supervisor))
    if bank.get("qualification",{}).get("passed") is not True:raise ValueError("Qualified physical source required")
    bank["controller"].update(action_mode="posture2",posture_height_range_m=.06,
        posture_elbow_range_rad=.20,posture_reference_tau_s=1.5)
    bank["qualification"]["zero_interface_equivalence"]="Exact zero motor requests; same admitted initial states and measured support controller"
    bank["qualification"]["active_interface_scope"]="Requires new device transition probe; no active policy conformance claimed"
    write_json(output/"bank.json",bank)
    (output/"model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True,interface="posture2",physical_source_unchanged=True,active_transition_validated=False)


def conditioned_bank(c,budget,output,supervisor):
    import copy
    from scripts.stage1_campaign import write_json
    bank=copy.deepcopy(load_bank(c,supervisor))
    if bank.get("validation",{}).get("training_gate") is not True or bank.get("qualification",{}).get("passed") is not True:
        raise ValueError("Unchanged physically qualified source required")
    bank["reward"]["learning_reward_scale"]=.02
    bank["qualification"]["reward_conditioning"]="Positive common 0.02 scale; no physical/controller/objective-ratio change"
    write_json(output/"bank.json",bank)
    (output/"model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True,training_gate=True,learning_reward_scale=.02,physical_source_unchanged=True)


def expanded_bank(c,budget,output,supervisor):
    import copy
    from scripts.stage1_campaign import write_json
    bank=copy.deepcopy(load_bank(c,supervisor))
    if bank.get("qualification",{}).get("passed") is not True:raise ValueError("Qualified physical source required")
    bank["controller"].update(posture_elbow_range_rad=.45,posture_reference_tau_s=3.)
    bank["policy_decimation"]=10
    bank["validation"]["training_gate"]=False
    bank["qualification"]["action_authority_revision"]="Expanded bounded elbow goal; requires active transition probe before training"
    write_json(output/"bank.json",bank)
    (output/"model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True,training_gate=False,active_transition_validated=False)


def select_policy(c,budget,output,supervisor):
    from scripts.stage1_campaign import read_json,write_json
    validation=supervisor.get(c["trace_job"]);policy=supervisor.get(c["checkpoint_job"])
    if validation["state"]!="succeeded" or policy["state"]!="succeeded":raise ValueError("Sealed policy and validation required")
    r=read_json(Path(validation["output"])/"evaluation.json")
    if (r["evaluation_scope"]!="validation_without_test_heldout05" or r["policy_source"]!=policy["id"]
            or r["checkpoint"]!=c["checkpoint"]):raise ValueError("Validation/model/split mismatch")
    pairs={p["start_id"]:p for p in r["paired_results"]}
    if len(pairs)<5 or not all(p["ppo_goal_success"] and p["arm_effort_improvement"] for p in pairs.values()):
        raise ValueError("Selected policy must pass physical/acquisition/arm-effort validation")
    frozen=dict(schema="natural_rest_policy_selection_v1",policy_job=policy["id"],checkpoint=c["checkpoint"],
        checkpoint_manifest_sha256=policy["details"]["files"][c["checkpoint"]+"/manifest.json"],
        state_sha256=policy["details"]["files"][c["checkpoint"]+"/state.npz"],validation_job=validation["id"],
        untouched_test_suffix="heldout05",selection_source="Frozen physical validation only, never final test or training reward",
        training_ended=True,validation_pairs=list(pairs.values()))
    write_json(output/"selection.json",frozen)
    write_json(supervisor.directory/"POLICY_SELECTED.json",frozen,readonly=True)
    return dict(complete=True,policy_selected=frozen)


def audit_replay(c,budget,output,supervisor):
    """Reclassify a transition with its interval evidence, never rerun/rewrite it."""
    import numpy as np
    from scripts.stage1_campaign import read_json,write_json
    native=supervisor.get(c["trace_job"]);path=Path(native["output"])
    if native["state"]!="succeeded" or native["config"]["mode"]!="native_qual":raise ValueError("Sealed Native replay required")
    r=read_json(path/"qualification.json")
    if not r.get("learned_action_replay"):raise ValueError("This audit is for the transition protocol, not static readiness")
    last=None
    with (path/"native-samples.jsonl").open() as stream:
        for line in stream:last=json.loads(line)
    physical=bool(r["result"]["steps"]==6250 and r["result"]["contact_acceptance"] and r["scored_stable_fraction"]>=.90
        and last["readiness"]["ready"] and last["readiness"]["duration"]>=.5)
    gpu=supervisor.get(r["source_evaluation"]);gp=Path(gpu["output"])
    gr=read_json(gp/"evaluation.json")
    index=next(i for i,m in enumerate(gr["arms"]["ppo"]) if m["start_id"]==r["pose_id"])
    gm=gr["arms"]["ppo"][index]
    with np.load(gp/"traces.npz",allow_pickle=False) as trace:q=trace["ppo_qpos"][-1,index]
    result=dict(complete=True,source_native_job=native["id"],source_gpu_evaluation=gpu["id"],
        source_result_sha256=native["details"]["files"]["qualification.json"],
        raw_report_physical_valid=r["physical_valid"],derived_transition_physical_valid=physical,
        raw_static_status=r["result"]["status"],final_interval_readiness=last["readiness"],
        scored_stable_fraction=r["scored_stable_fraction"],scoring_effort=r["scoring_effort"],
        root_position_max_abs_error_m=float(np.max(np.abs(q[:3]-np.asarray(r["final_qpos"][:3])))),
        hinge_position_max_abs_error_rad=float(np.max(np.abs(q[7:]-np.asarray(r["final_qpos"][7:])))),
        torque_RMS_max_abs_error_Nm=float(np.max(np.abs(np.asarray(gm["motor_torque_RMS_Nm"])-r["scoring_effort"]["per_joint_RMS_Nm"]))),
        explanation="Legacy static convergence demands every scored sample ready and clears terminal readiness on timeout. Transition protocol uses90% stable plus true final interval readiness. Raw receipts remain unchanged.",
        scope=r["scope"])
    write_json(output/"native-replay-audit.json",result)
    return result


def stable_hold(row,horizon=10.):
    duration=row.get("duration_s",0.)
    # Failure 14 can mean a stable but still-too-high zero-action posture. It
    # cannot win the resting goal, but may be a legitimate learning initial state.
    return bool(row.get("failure") in (0,14) and not row.get("operational_abort") and
        duration>=horizon-.01 and row.get("valid_contact_s",0.)/max(duration,.001)>=.999 and
        row.get("stable_s",0.)/max(duration,.001)>=.90 and row.get("readiness_s",0.)>=.5-.002)


def policy_success(row):
    return bool(stable_hold(row) and row.get("goal_region") and row.get("failure")==0 and
        row.get("upper_motor_normalized_torque_squared_time_mean",float("inf"))<=.15)


def native_transition_valid(result,scored):
    if result.get("steps")!=6250 or not result.get("contact_acceptance") or len(scored)!=5000:return False
    stable=sum(r["root_linear_m_s"]<=.02 and r["root_angular_rad_s"]<=.05 and r["joint_max_rad_s"]<=.1 for r in scored)/len(scored)
    final=scored[-1]["readiness"]
    return bool(stable>=.90 and final["ready"] and final["duration"]>=.5)


def initial_state(env,seed,mask=False):
    import jax
    import jax.numpy as jp
    indices=jp.arange(env.nworld)%len(env.starts)
    keys=jax.vmap(lambda i:jax.random.fold_in(jax.random.PRNGKey(seed),i))(jp.arange(env.nworld))
    state=env._make_state(indices,keys,jp.zeros(env.nworld,jp.int32),prepared=True)
    if mask:
        bad=~jp.asarray(env.prep_valid)[indices]
        state=state._replace(done=bad,failure=jp.where(bad,13,0))
    return state


def evaluate(env,initial,policy,budget,output,label,record=False):
    import jax
    import jax.numpy as jp
    import numpy as np
    from scripts.stage1_campaign import write_json
    def snapshot(s,a):return s.data.qpos,s.data.qvel,s.data.ctrl,s.data.eq_active,s.done,s.failure,a
    period=env.bank.get("policy_decimation",1)
    def chunk(carry,steps):
        def one(carry,index):
            current,held=carry
            due=(current.ticks%(env.decimation*period)==0)&~current.done&(index<steps)
            proposed=jax.lax.cond(jp.any(due),lambda _:policy(current),lambda _:held,None)
            held=jp.where(due[:,None],proposed,held)
            after=jax.lax.cond((index<steps)&jp.any(~current.done),lambda _:env.step(current,held),lambda _:current,None)
            return (after,held),snapshot(after,held)
        return jax.lax.scan(one,carry,jp.arange(32))
    chunk=jax.jit(chunk);state=initial;held=jp.zeros((env.nworld,26));completed=0;last=None
    rows=[[np.asarray(v)[None]] for v in snapshot(initial,held)] if record else None
    planned=round(env.horizon_s/env.decision_dt)
    with (output/(label+"-progress.jsonl")).open("x") as log:
        while completed<planned:
            if not headroom(budget,max(120.,2.5*(last or 90.)+30.)):break
            count=min(32,planned-completed);budget.charge("policy_decisions",count*env.nworld)
            before=time.monotonic();(state,held),trace=chunk((state,held),jp.asarray(count,jp.int32));jax.block_until_ready(state)
            last=time.monotonic()-before;completed+=count
            if bool(jp.any(state.operational_abort)):raise RuntimeError("Operational simulation overflow")
            if rows is not None:
                for saved,value in zip(rows,trace):saved.append(np.asarray(value[:count]))
            log.write(json.dumps(dict(decisions=completed,chunk_wall_s=last,successes=int(jp.sum(state.success)),failures=int(jp.sum(state.failure>0))))+"\n");log.flush()
    metrics=env.metric_summary(state);status=dict(complete=completed==planned,decisions=completed,planned=planned)
    write_json(output/(label+".json"),dict(metrics=metrics,status=status))
    trace=None if rows is None else {k:np.concatenate(v) for k,v in zip(("qpos","qvel","ctrl","eq_active","done","failure","policy_actions"),rows)}
    return metrics,trace,status


def gpu_validation(c,budget,output,supervisor):
    import copy
    import jax.numpy as jp
    from boulder_v1.gpu_stance_env import GpuStanceEnv
    from scripts.stage1_campaign import write_json
    bank=load_bank(c,supervisor)
    if not bank["starts"]:raise ValueError("No independently admitted source poses")
    if len(bank["starts"])>c["nworld"]:raise ValueError("Every source must be covered in validation batch")
    env=GpuStanceEnv(c["nworld"],bank,split="all",fixture=c["fixture"],horizon_s=10.,seed=c["seed"])
    write_json(output/"preparation.json",dict(report=env.prep_report,contracts=env.contracts))
    (output/"model.xml").write_text(env.identity["xml"])
    initial=initial_state(env,c["seed"],mask=True)
    metrics,trace,status=evaluate(env,initial,lambda s:jp.zeros((env.nworld,26)),budget,output,"zero",record=True)
    probe_metrics=None;probe_status=None
    if env.active_actions==2 and c["candidate"]==1:
        probe_metrics,_,probe_status=evaluate(env,initial,
            lambda s:jp.zeros((env.nworld,26)).at[:,0].set(-.9).at[:,1].set(-.9),
            budget,output,"posture-transition-probe",record=False)
    accepted=copy.deepcopy(bank);accepted["starts"]=[];qualifications={}
    for index,start in enumerate(env.starts):
        own=[m for m in metrics if m["start_id"]==start["id"]]
        healthy=bool(env.prep_valid[index] and own and all(stable_hold(m) for m in own))
        qualifications[start["id"]]=dict(stable_physical_start=healthy,zero_goal_success=bool(healthy and all(policy_success(m) for m in own)))
        if healthy:accepted["starts"].append(dict(start,physical_validated=True,validation_job=budget.job["id"]))
    train=[s for s in accepted["starts"] if s["split"]=="train"]
    test=[s for s in accepted["starts"] if s["split"]=="heldout"]
    rest_source=any(policy_success(m) for m in metrics)
    nontrivial=any(not qualifications[s["id"]]["zero_goal_success"] for s in train)
    gate=bool(len(train)>=2 and len(test)>=1 and rest_source and nontrivial)
    if env.active_actions==2:
        nontrivial_ids={m["start_id"] for m in metrics if stable_hold(m) and not policy_success(m)}
        active_pass=bool(probe_metrics is not None and probe_status["complete"] and
            any(m["start_id"] in nontrivial_ids and policy_success(m) for m in probe_metrics))
        gate &= active_pass
    else:active_pass=None
    accepted["validation"]=dict(job=budget.job["id"],qualifications=qualifications,training_gate=gate,
        stable_initial_and_resting_goal_are_distinct=True)
    write_json(output/"validated-bank.json",accepted)
    if trace is not None:
        import numpy as np
        with (output/"zero-trace.npz").open("xb") as stream:np.savez_compressed(stream,time_s=np.arange(len(trace["qpos"]))*env.decision_dt,**trace)
    return dict(complete=status["complete"],training_gate=gate,qualifications=qualifications,metrics=metrics,
        accepted_starts=len(accepted["starts"]),source_preparation=env.prep_report,contracts=env.contracts,
        active_transition_probe=probe_metrics,active_transition_pass=active_pass,
        probe_is_scripted_comparator_not_demonstrations=True)


def binding(env):
    from scripts.stage1_worker import contracts
    value=contracts(env)
    value["environment"].update(fixture=env.fixture,controller_spec=env.controller_spec,
        measured_controller=env.contracts.get("measured_controller"))
    if "policy_decimation" in env.bank:value["environment"]["policy_decimation"]=env.bank["policy_decimation"]
    return value


class PolicyPeriod:
    """Hold a learned body command; inner motor/physics clocks remain unchanged."""
    def __init__(self,env,count):
        import jax
        import jax.numpy as jp
        if type(count) is not int or not 1<=count<=25:raise ValueError("Bounded policy period required")
        self.env=env
        def run(state,action):
            def one(carry,_):
                current,reward,duration=carry
                after=env.step(current,action)
                return (after,reward+after.reward,duration+after.elapsed),None
            (after,reward,duration),_=jax.lax.scan(one,(state,jp.zeros(env.nworld),jp.zeros(env.nworld)),None,length=count)
            return after._replace(reward=reward,elapsed=duration)
        self.step=jax.jit(run)
        self.decision_dt=env.decision_dt*count

    def __getattr__(self,name):return getattr(self.env,name)


def train(c,budget,output,supervisor):
    import jax
    from boulder_v1.gpu_stance_env import GpuStanceEnv
    from boulder_v1 import gpu_learning as g
    from scripts.local_learning import json_value
    from scripts.stage1_campaign import read_json,write_json
    parent=supervisor.get(c["bank_job"]);bank=load_bank(c,supervisor)
    if (read_json(Path(parent["output"])/"result.json").get("training_gate") is not True or
            bank.get("qualification",{}).get("passed") is not True):
        raise ValueError("Measured physical/comfort/diverse-start gate must precede PPO")
    env=GpuStanceEnv(c["nworld"],bank,split="train",fixture=c["fixture"],horizon_s=10.,seed=c["seed"])
    state=env.reset();jax.block_until_ready(state)
    write_json(output/"preparation.json",dict(report=env.prep_report,contracts=env.contracts))
    policy_period=bank.get("policy_decimation",1)
    cfg=g.PPOConfig(mode="scratch",learning_rate=c["policy_lr"],initial_std=.4 if policy_period>1 else .15 if env.active_actions==2 else .08,
        epochs=2,minibatches=2,gamma=.999,gae_lambda=.995 if policy_period>1 else .95,
        active_actions=env.active_actions,entropy_coefficient=.001 if policy_period>1 else 0.)
    contract=binding(env)
    if c["checkpoint_job"] is None:learner=g.init_learner(env.observation_size,seed=c["seed"],config=cfg)
    else:
        previous=supervisor.get(c["checkpoint_job"])
        learner,restored,_=g.load_checkpoint(Path(previous["output"])/c["checkpoint"],expected_contracts=contract)
        if restored!=cfg or int(learner.bc_attempts):raise ValueError("Explicit teacher-free checkpoint/config binding required")
    initial=dict(transitions=int(learner.environment_transitions),attempts=int(learner.step),accepted=int(learner.accepted),rejected=int(learner.rejected))
    rollout_env=PolicyPeriod(env,policy_period) if policy_period>1 else env
    kernels=g.training_kernels(rollout_env,c["horizon"],cfg);last=None;completed=0
    with (output/"metrics.jsonl").open("x") as log:
        for index in range(c["updates"]):
            if not headroom(budget,max(240.,2.5*(last or 150.)+45.)):break
            budget.charge("policy_decisions",c["nworld"]*c["horizon"]);before=time.monotonic()
            state,learner,metric=g.train(rollout_env,state,updates=1,horizon=c["horizon"],budget=budget,learner=learner,config=cfg,kernels=kernels)
            jax.block_until_ready(learner);last=time.monotonic()-before;completed+=1
            row=json_value(jax.device_get(metric))|dict(cycle=index,cycle_wall_s=last,total_RL_transitions=int(learner.environment_transitions),total_optimizer_attempts=int(learner.step),
                policy_period_s=rollout_env.decision_dt,inner_motor_decision_period_s=env.decision_dt)
            log.write(json.dumps(row,allow_nan=False)+"\n");log.flush()
            if not row["proposals_finite"]:raise RuntimeError("Nonfinite PPO proposal")
            if completed%16==0:g.save_checkpoint(output/f"checkpoint-{int(learner.rollouts):010d}",learner,config=cfg,contracts=contract,
                curriculum=dict(stage="natural_rest",completed_rollouts=int(learner.rollouts)))
    name=f"checkpoint-{int(learner.rollouts):010d}"
    if not (output/name).exists():g.save_checkpoint(output/name,learner,config=cfg,contracts=contract,
        curriculum=dict(stage="natural_rest",completed_rollouts=int(learner.rollouts)))
    return dict(complete=True,planned_updates=c["updates"],completed_updates=completed,cooperative_headroom_stop=completed<c["updates"],
        final_checkpoint=name,RL_transitions=int(learner.environment_transitions)-initial["transitions"],
        policy_period_s=rollout_env.decision_dt,internal_motor_steps_per_policy_transition=policy_period,
        PPO_optimizer_attempts=int(learner.step)-initial["attempts"],PPO_accepted=int(learner.accepted)-initial["accepted"],
        PPO_rejected=int(learner.rejected)-initial["rejected"],BC_attempts=int(learner.bc_attempts),
        teacher_targets=False,imitation=False,physical_policy_qualification=False,contracts=contract)


def gpu_evaluation(c,budget,output,supervisor):
    import jax.numpy as jp
    import numpy as np
    from boulder_v1.gpu_stance_env import GpuStanceEnv
    from boulder_v1 import gpu_learning as g
    from scripts.stage1_campaign import write_json
    if c["variant"]>=1:
        from scripts.stage1_campaign import read_json
        selected=read_json(supervisor.directory/"POLICY_SELECTED.json")
        if selected["policy_job"]!=c["checkpoint_job"] or selected["checkpoint"]!=c["checkpoint"]:
            raise ValueError("Final testing requires the preselected frozen policy")
    bank=load_bank(c,supervisor);env=GpuStanceEnv(c["nworld"],bank,split="all",fixture=c["fixture"],horizon_s=10.,seed=c["seed"],perturb=c["perturb"])
    env.validate_preparation()
    write_json(output/"preparation.json",dict(report=env.prep_report,contracts=env.contracts))
    parent=supervisor.get(c["checkpoint_job"])
    learner,cfg,_=g.load_checkpoint(Path(parent["output"])/c["checkpoint"],expected_contracts=binding(env))
    if cfg.mode!="scratch" or int(learner.bc_attempts):raise ValueError("Frozen teacher-free policy required")
    initial=initial_state(env,c["seed"]);arms={};traces={};statuses={}
    validation_only=c["variant"]==0
    excluded=[i for i,s in enumerate(env.starts) if validation_only and s["id"].endswith("heldout05")]
    if excluded:
        mask=jp.isin(initial.stance.start_index,jp.asarray(excluded))
        initial=initial._replace(done=mask)
    for label,policy in dict(zero=lambda s:jp.zeros((env.nworld,26)),ppo=lambda s:g.infer(learner,s.obs,config=cfg).at[:,25].set(0.)).items():
        arms[label],trace,statuses[label]=evaluate(env,initial,policy,budget,output,label,record=True)
        if not statuses[label]["complete"]:return dict(complete=False,arms=arms,statuses=statuses)
        traces.update({label+"_"+k:v for k,v in trace.items()})
    pairs=[]
    for z,p in zip(arms["zero"],arms["ppo"]):
        if validation_only and z["start_id"].endswith("heldout05"):continue
        valid=stable_hold(z) and policy_success(p)
        ratio=p["upper_motor_normalized_torque_squared_time_mean"]/max(z["upper_motor_normalized_torque_squared_time_mean"],1e-8) if valid else None
        pairs.append(dict(start_id=z["start_id"],valid_pair=valid,zero_goal_success=policy_success(z),ppo_goal_success=policy_success(p),
            arm_effort_ratio=ratio,arm_effort_improvement=bool(ratio is not None and ratio<=.9)))
    result=dict(complete=True,arms=arms,statuses=statuses,paired_results=pairs,contracts=env.contracts,perturb=c["perturb"],
        optimizer_updates=0,stats_adaptation=False,policy_source=c["checkpoint_job"],checkpoint=c["checkpoint"],
        evaluation_scope="validation_without_test_heldout05" if validation_only else "independent_final_test",
        excluded_test_start_ids=[env.starts[i]["id"] for i in excluded])
    write_json(output/"evaluation.json",result)
    with (output/"traces.npz").open("xb") as stream:np.savez_compressed(stream,time_s=np.arange(501)*env.decision_dt,
        start_ids=np.array([env.starts[int(i)]["id"] for i in np.asarray(initial.stance.start_index)]),**traces)
    (output/"model.xml").write_text(env.identity["xml"])
    return result


def native_qualification(c,budget,output,supervisor):
    import mujoco
    import numpy as np
    from boulder_v1.natural_stance import make_fixture
    from boulder_v1.static_state import initialize_static_reference
    from boulder_v1.static_control import execute_static_hold,StaticStartupSpec
    from boulder_v1.support_allocation import support_allocation_scope
    from scripts.evaluation_support import QualityMeter
    from scripts.local_learning import json_value
    from scripts.stage1_campaign import write_json
    from types import SimpleNamespace
    bank=load_bank(c,supervisor);pose=bank["starts"][c["candidate"]]
    budget.charge("episodes")
    model,data,scene,profile,_,metadata=make_fixture(c["fixture"])
    reference,manager=initialize_static_reference(model,data,scene,profile,pose["qpos"],dict(scene.start_configuration))
    manager.enable_fatigue()
    replay=c["trace_job"] is not None
    replay_data=None
    if replay:
        from scripts.stage1_campaign import read_json
        producer=supervisor.get(c["trace_job"])
        if producer["state"]!="succeeded" or producer["config"]["mode"]!="gpu_eval" or producer["config"]["fixture"]!=c["fixture"]:
            raise ValueError("Matched sealed learned-control evaluation required")
        with np.load(Path(producer["output"])/"traces.npz",allow_pickle=False) as archive:
            world=next(i for i,name in enumerate(archive["start_ids"]) if name==pose["id"])
            replay_data=archive["ppo_policy_actions"][:,world].copy()
        selected=read_json(supervisor.directory/"POLICY_SELECTED.json")
        if producer["config"]["checkpoint_job"]!=selected["policy_job"] or producer["config"]["checkpoint"]!=selected["checkpoint"]:
            raise ValueError("Only the frozen selected policy may be replayed")
        from boulder_v1.rest_posture import posture2_requests,POSTURE2_DEFAULTS
        from boulder_v1.motor_skill import direct_motor_knot
        cold=mujoco.MjData(model);cold.qpos[:]=pose["qpos"];mujoco.mj_kinematics(model,cold)
        hand_points=np.array([cold.site(side+"_hand_site").xpos.copy() for side in ("left","right")])
        foot_points=np.array([cold.site(side+"_foot_site").xpos.copy() for side in ("left","right")])
        foot_rotations=np.array([cold.geom(side+"_foot_geom").xmat.reshape(3,3).copy() for side in ("left","right")])
        motor_names=[model.joint(int(j)).name for j in model.actuator_trnid[:,0]]
        qi=model.jnt_qposadr[model.actuator_trnid[:,0]];ranges=model.jnt_range[model.actuator_trnid[:,0]]
        history=dict(q=np.array(pose["qpos"]),v=np.zeros(model.nv),issued=0)
        def target(m,d,grasp,elapsed,previous):
            if elapsed<2.5-1e-9:return previous
            index=min(len(replay_data)-2,max(0,int(np.floor((elapsed-2.5+1e-9)/.02))))
            action=replay_data[index+1]
            decoded=posture2_requests(np.array(pose["qpos"]),history["q"][qi],action,
                hand_points,foot_points,foot_rotations,ranges,motor_names,bank["reward"]["pelvis_goal_z"],
                action_scale=bank["controller"]["action_scale"],
                **{k:bank["controller"].get(k,v) for k,v in POSTURE2_DEFAULTS.items()})
            knot=direct_motor_knot(m,history["q"],history["v"],np.r_[decoded.motor_requests*bank["controller"]["action_scale"],0.],dt=.002)
            history.update(q=np.array(knot.q_ref),v=np.array(knot.qd_ref),issued=history["issued"]+1)
            return {name:float(history["q"][q]) for name,q in zip(motor_names,qi)}
    else:target=None
    owner=SimpleNamespace(model=model,data=data,scene=scene,profile=profile,reference=reference,manager=manager,goal=None)
    owner.unwrapped=owner;meter=QualityMeter(owner)
    trace=[dict(time_s=0.,qpos=data.qpos.copy(),qvel=data.qvel.copy(),ctrl=data.ctrl.copy(),eq_active=data.eq_active.copy())]
    def observer(row,m,d):
        trace.append(dict(time_s=float(d.time),qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),eq_active=d.eq_active.copy()))
    adaptive=bank["controller"].get("feedforward_mode")=="measured"
    cached=dict(torque=None,refreshes=0)
    def feedforward(m,d,grasp,elapsed,fallback):
        from boulder_v1.motion_support import estimate_support_torques
        from boulder_v1.schema import Limb
        if elapsed<.2-1e-9:return fallback
        tick=round(elapsed/.002)
        if cached["torque"] is None or tick%50==0:
            feet=grasp.foot_sensor.measure(m,d,scene,fresh=True)
            points={}
            for limb in (Limb.LEFT_FOOT,Limb.RIGHT_FOOT):
                eligible=[p.point for p in feet[limb].contacts if p.admissible and p.region_id==scene.start_configuration[limb]]
                if not eligible:raise ValueError("Measured sole support point unavailable")
                points[limb]=np.mean(eligible,axis=0)
            plan=estimate_support_torques(m,scene,profile,d.qpos,dict(scene.start_configuration),foot_points=points,
                grip_capacities={l:grasp.grip_capacity(l,scene.region(scene.start_configuration[l])) for l in (Limb.LEFT_HAND,Limb.RIGHT_HAND)},
                allocation_mode="constrained",nominal_feet_fraction=bank["controller"].get("nominal_feet_fraction",.8))
            cached["torque"]=plan["torques_Nm"];cached["refreshes"]+=1
        return cached["torque"]
    with budget.native_guard(),support_allocation_scope("constrained"),meter.observe("actions"):
        result=execute_static_hold(model,data,scene,profile,reference,manager,duration=12.5,settle=2.5,
            score_window=10.,startup=StaticStartupSpec(),observer=observer,keep_samples=True,
            nominal_feet_fraction=pose["nominal_feet_fraction"],feedforward_provider=feedforward if adaptive else None,
            target_provider=target)
    rows=result.pop("samples",[]);scored=[r for r in rows if r["command_interval_start_s"]>=2.5-1e-9]
    names=[model.joint(int(j)).name for j in model.actuator_trnid[:,0]]
    gear=np.abs(model.actuator_gear[:,0]);upper=np.array([any(k in n for k in ("shoulder","elbow","wrist")) for n in names])
    torque=np.array([r["command"]["commanded_Nm"] for r in scored])
    effort=None if not scored else dict(upper=float(np.mean(np.sum((torque/gear)**2*upper,axis=1))),
        all=float(np.mean(np.sum((torque/gear)**2,axis=1))),per_joint_RMS_Nm=np.sqrt(np.mean(torque**2,axis=0)).tolist(),
        scoring_duration_s=len(scored)*.002)
    unique={r["time_s"]:r for r in trace};trace=[unique[k] for k in sorted(unique)]
    with (output/"native-trace.npz").open("xb") as stream:np.savez_compressed(stream,**{k:np.array([r[k] for r in trace]) for k in trace[0]})
    with (output/"native-samples.jsonl").open("x") as stream:
        for row in rows:stream.write(json.dumps(json_value(row),allow_nan=False)+"\n")
    (output/"model.xml").write_text(metadata["mjcf_xml"])
    report=dict(complete=True,fixture=c["fixture"],pose_id=pose["id"],physical_valid=bool(result["success"] and result["contact_acceptance"]),
        scoring_effort=effort,result=json_value(result),quality=json_value(meter.summary()),fatigue_steps=manager._fatigue_step_count,
        final_qpos=data.qpos.tolist(),final_qvel=data.qvel.tolist(),motor_names=names,
        goal_pelvis_z=bank["reward"]["pelvis_goal_z"],initial_qpos=pose["qpos"])
    report["controller"]=bank["controller"];report["measured_allocation_refreshes"]=cached["refreshes"]
    if replay:
        stable=sum(r["root_linear_m_s"]<=.02 and r["root_angular_rad_s"]<=.05 and r["joint_max_rad_s"]<=.1 for r in scored)/max(1,len(scored))
        report.update(scope="Native integration of frozen GPU policy-command history, not Native closed-loop policy inference",
            source_evaluation=c["trace_job"],learned_action_replay=True,issued_motor_intervals=history["issued"],scored_stable_fraction=stable,
            physical_valid=native_transition_valid(result,scored))
    write_json(output/"qualification.json",report)
    return report


def run(c,budget,output,supervisor):
    output=Path(output)
    if c["mode"]=="pose_opt" and c["variant"]==8 and c["bank_job"] is not None:
        return qualify_bank(c,budget,output,supervisor)
    if c["mode"]=="pose_opt" and c["variant"]==7 and c["bank_job"] is not None:
        return posture_bank(c,budget,output,supervisor)
    if c["mode"]=="pose_opt" and c["variant"]==6 and c["bank_job"] is not None:
        return conditioned_bank(c,budget,output,supervisor)
    if c["mode"]=="pose_opt" and c["variant"]==5 and c["bank_job"] is not None:
        return expanded_bank(c,budget,output,supervisor)
    if c["mode"]=="pose_opt" and c["variant"]==4 and c["checkpoint_job"] is not None:
        return select_policy(c,budget,output,supervisor)
    if c["mode"]=="pose_opt" and c["variant"]==3 and c["trace_job"] is not None:
        return audit_replay(c,budget,output,supervisor)
    if c["mode"]=="video_export":
        from scripts.rest_video import run as export
        return export(c,budget,output,supervisor)
    if c["mode"]=="pose_opt":return pose_search(c,budget,output)
    if c["mode"]=="native_qual":return native_qualification(c,budget,output,supervisor)
    if c["mode"]=="gpu_validate":return gpu_validation(c,budget,output,supervisor)
    if c["mode"]=="gpu_train":return train(c,budget,output,supervisor)
    if c["mode"]=="gpu_eval":return gpu_evaluation(c,budget,output,supervisor)
    raise ValueError("Physical admission must precede the dependent learning/evaluation dispatch")
