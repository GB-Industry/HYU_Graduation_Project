"""Versioned Contact Graph / masked categorical PPO and LL option interface.

No training dispatch or physics starts on import. High-Level development can use
validated hybrid options independently of learned Low-Level replacement. Actual
planning claims require qualified branching, not a single fixed-route chain.
"""
import math
import jax
import jax.numpy as jp
import optax

ABI="boulder_gpu_contact_skill_v2"


def observe(env,state,*,profile_conditioned=True):
    """Graph node is the actual contact configuration; masks propose edges only."""
    obs=state.obs
    if not profile_conditioned:
        start,end=env.observation_layout["profile"]
        obs=obs.at[:,start:end].set(0.)
    holds=jp.asarray([r.position for r in env.scene.contact_regions])
    relative=holds[None,:,:]-state.data.qpos[:,None,:3]
    mask=env.high_level_mask(state)
    return jp.concatenate((obs,relative.reshape(env.nworld,-1),mask.astype(jp.float32)),axis=1),mask


def rule_action(env,state):
    """Fixed LF/RH/RF/LH comparator, never forces an infeasible attachment."""
    mask=env.high_level_mask(state); count=len(env.holds)
    chosen=jp.full(env.nworld,4*count,jp.int32)
    for limb in (0,3,1,2):
        action=limb*count+env.target_holds[limb]
        chosen=jp.where(mask[:,action],action,chosen)
    return chosen


def init_policy(observation_size,action_size,seed=0):
    keys=jax.random.split(jax.random.PRNGKey(seed),4)
    def layer(k,ni,no,scale=1.):
        return dict(w=jax.random.normal(k,(ni,no))*scale/math.sqrt(ni),b=jp.zeros(no))
    return dict(hidden=[layer(keys[0],observation_size,128),layer(keys[1],128,128)],
        actor=layer(keys[2],128,action_size,.01),critic=layer(keys[3],128,1))


def distribution(params,obs,mask):
    hidden=obs
    for layer in params["hidden"]: hidden=jp.tanh(hidden@layer["w"]+layer["b"])
    logits=hidden@params["actor"]["w"]+params["actor"]["b"]
    valid=jp.any(mask,axis=-1)
    # Numerical fallback only: valid=False must be rejected, never acted/trained.
    safe=mask|(~valid[:,None]&jax.nn.one_hot(jp.full(obs.shape[0],mask.shape[1]-1),mask.shape[1],dtype=bool))
    logp=jax.nn.log_softmax(jp.where(safe,logits,-1e9),axis=-1)
    probabilities=jp.where(safe,jp.exp(logp),0.)
    entropy=-jp.sum(probabilities*jp.where(safe,logp,0.),axis=-1)
    value=(hidden@params["critic"]["w"]+params["critic"]["b"])[...,0]
    return logp,probabilities,value,entropy,valid


def act(params,obs,mask,key=None):
    logp,probabilities,value,entropy,valid=distribution(params,obs,mask)
    action=jp.argmax(logp,axis=-1) if key is None else jax.random.categorical(key,logp)
    selected=jp.take_along_axis(logp,action[:,None],axis=1)[:,0]
    return action,dict(log_prob=selected,probabilities=probabilities,value=value,entropy=entropy,valid=valid)


def ppo_loss(params,obs,mask,actions,old_log_prob,old_probabilities,advantage,returns,clip=.2):
    logp,p,value,entropy,valid=distribution(params,obs,mask)
    selected=jp.take_along_axis(logp,actions[:,None],axis=1)[:,0]
    valid &= jp.take_along_axis(mask,actions[:,None],axis=1)[:,0]
    ratio=jp.exp(selected-old_log_prob)
    actor=-jp.mean(jp.minimum(ratio*advantage,jp.clip(ratio,1-clip,1+clip)*advantage))
    critic=.5*jp.mean(jp.square(value-returns))
    kl=jp.mean(jp.sum(jp.where(old_probabilities>0,old_probabilities*(
        jp.log(jp.maximum(old_probabilities,1e-30))-logp),0.),axis=-1))
    loss=actor+.5*critic-.001*jp.mean(entropy)
    return loss,dict(mean_kl=kl,valid=jp.all(valid),entropy=jp.mean(entropy))


def ppo_update(params,opt_state,batch,optimizer,*,max_kl=.02):
    """One categorical PPO proposal, with transactional full-batch KL admission."""
    (loss,old_metrics),gradient=jax.value_and_grad(ppo_loss,has_aux=True)(params,**batch)
    changes,candidate_state=optimizer.update(gradient,opt_state,params)
    candidate=optax.apply_updates(params,changes)
    _,metrics=ppo_loss(candidate,**batch)
    finite=jp.isfinite(loss)&old_metrics["valid"]&metrics["valid"]&jp.isfinite(metrics["mean_kl"])
    for value in jax.tree.leaves((gradient,candidate,candidate_state)): finite &= jp.all(jp.isfinite(value))
    accepted=finite&(metrics["mean_kl"]<=max_kl)&(metrics["mean_kl"]>=-1e-5)
    parameters,state=jax.lax.cond(accepted,lambda:(candidate,candidate_state),lambda:(params,opt_state))
    return parameters,state,metrics|dict(accepted=accepted,finite=finite)


def option_step(env,state,command,low_policy,*,max_low_decisions=300):
    """Device-side asynchronous SMDP edge execution using actual LL durations.

    An option timeout is not a physics failure. Busy worlds may continue via WAIT;
    terminal physical failures require explicit fresh episode reset by the owner.
    """
    if env.task!="command": raise ValueError("Hierarchical owner requires command task, not scripted route scheduling")
    if type(max_low_decisions) is not int or not 1<=max_low_decisions<=3000:
        raise ValueError("Bounded option duration required")
    state,accepted=env.command_discrete(state,command)
    active=accepted&~state.done
    waiting=(jp.asarray(command)==4*len(env.holds))&(state.moving<0)
    zeros=jp.zeros(env.nworld)
    def condition(c): return (c[0]<max_low_decisions)&jp.any(c[2])
    def interval(c):
        tick,current,active,reward,duration=c
        candidate=env.step(current,low_policy(current.obs))
        merged=env._select(active,current,candidate)
        reward=reward+jp.where(active,candidate.reward,0.)
        duration=duration+jp.where(active,candidate.elapsed,0.)
        active &= ~candidate.done&~candidate.skill_complete&~waiting
        return tick+1,merged,active,reward,duration
    tick,final,active,reward,duration=jax.lax.while_loop(condition,interval,
        (jp.asarray(0),state,active,zeros,zeros))
    return final,dict(accepted=accepted,reward=reward,duration_s=duration,complete=final.skill_complete,
        failure=final.failure,operational_abort=final.operational_abort,option_timeout=active,
        low_decisions=tick,contract_version=jp.asarray(2,jp.int32))


def collect_hybrid_options(library,session,params,key,*,max_options=32,profile_conditioned=True,allow_chain_diagnostic=False):
    """Host-level option collector; Native integration remains owned/metered.

    No physical execution is authorized by this function. Operational exceptions
    propagate; partial/time-limited options and revalidation-only owners are not
    fabricated PPO transitions. Learned LL is not a prerequisite for this path.
    """
    if type(max_options) is not int or not 1<=max_options<=1024:raise ValueError("Bound option collection")
    from .native_skill_evidence import ROUTE
    planning=library.readiness(domain=session.snapshot().domain)["meaningful_planning_qualified"]
    if not planning and not allow_chain_diagnostic:raise ValueError("A fixed qualified chain is not a planning-learning experiment")
    records=[]
    for _ in range(max_options):
        before=session.snapshot()
        if before.terminal:break
        obs,mask,_=library.observation(before,profile_conditioned=profile_conditioned)
        if before.busy:raise ValueError("Resume pending owner before requesting a new HL policy decision")
        key,sample=jax.random.split(key)
        action,info=act(params,jp.asarray(obs[None,:]),jp.asarray(mask[None,:]),sample)
        if not bool(info["valid"][0]):raise ValueError("No qualified graph edge; numerical fallback cannot execute")
        after,outcome=session.execute(int(action[0]))
        if not outcome["ppo_admissible"]:
            return records,dict(pending_or_unqualified=True,outcome=outcome,key=key)
        next_obs,next_mask,_=library.observation(after,profile_conditioned=profile_conditioned)
        if not after.terminal and not next_mask.any():
            return records,dict(pending_or_unqualified=True,outcome=outcome,key=key,reason="Nonterminal graph endpoint has no qualified continuation")
        next_value=0. if after.terminal else float(distribution(params,jp.asarray(next_obs[None,:]),jp.asarray(next_mask[None,:]))[2][0])
        duration=outcome["duration_s"]
        if not math.isfinite(duration) or duration<=0:raise ValueError("Actual positive option duration required")
        goal=tuple(target for _,target in sorted(ROUTE))
        potential=lambda node:-sum(a!=b for a,b in zip(node,goal))/4.
        discount=.99**duration
        reward=discount*potential(after.contacts)-potential(before.contacts)-.005*duration-.001*outcome["work_J"]
        reward+=-5. if outcome["failure"] else 5. if after.terminal else 0.
        records.append(dict(obs=obs,mask=mask,actions=int(action[0]),old_log_prob=float(info["log_prob"][0]),
            old_probabilities=jax.device_get(info["probabilities"][0]),value=float(info["value"][0]),next_value=next_value,
            reward=reward,duration_s=duration,terminated=after.terminal,receipt=outcome,chain_diagnostic=not planning))
    return records,dict(pending_or_unqualified=False,key=key)


def hybrid_ppo_batch(records,*,gamma_per_second=.99,lambda_per_second=.95,allow_chain_diagnostic=False):
    """SMDP GAE at physical seconds, not one discount step per long option."""
    if not records:raise ValueError("No complete physical option transitions")
    if not allow_chain_diagnostic and any(r.get("chain_diagnostic",False) for r in records):
        raise ValueError("Do not report a one-action chain diagnostic as planning PPO")
    if gamma_per_second!=.99:raise ValueError("Collector potential shaping binds gamma_per_second=.99")
    if not 0<lambda_per_second<=1:raise ValueError("Invalid SMDP trace decay")
    advantages=[];carry=0.
    following=None
    for r in reversed(records):
        if not r["receipt"]["ppo_admissible"]:raise ValueError("Unqualified option cannot enter PPO")
        receipt=r["receipt"];duration=float(r["duration_s"])
        start,end=receipt.get("start_time_s"),receipt.get("end_time_s")
        if (not math.isfinite(duration) or duration<=0 or not isinstance(receipt.get("owner_token"),str) or not receipt["owner_token"]
                or type(start) not in (int,float) or type(end) not in (int,float) or not math.isfinite(start) or not math.isfinite(end)
                or not math.isclose(end-start,duration,abs_tol=1e-8,rel_tol=0)
                or not all(math.isfinite(float(r[k])) for k in ("reward","value","next_value"))):
            raise ValueError("Require positive measured duration and a continuous live-owner identity")
        if any(not isinstance(receipt.get(k),(tuple,list)) or len(receipt[k])!=4
                or any(not isinstance(h,str) or not h for h in receipt[k]) for k in ("source","destination")):
            raise ValueError("Missing physical contact nodes at option boundaries")
        contiguous=(following is not None and following["receipt"]["owner_token"]==receipt["owner_token"]
            and math.isclose(end,following["receipt"]["start_time_s"],abs_tol=1e-8,rel_tol=0)
            and tuple(receipt["destination"])==tuple(following["receipt"]["source"]))
        discount=gamma_per_second**duration
        delta=r["reward"]+discount*(0. if r["terminated"] else r["next_value"])-r["value"]
        carry=delta+discount*lambda_per_second**duration*(carry if contiguous and not r["terminated"] else 0.)
        advantages.append(carry)
        following=r
    advantage=jp.asarray(advantages[::-1]);values=jp.asarray([r["value"] for r in records])
    normalized=(advantage-jp.mean(advantage))/jp.sqrt(jp.var(advantage)+1e-8)
    return dict(obs=jp.asarray([r["obs"] for r in records]),mask=jp.asarray([r["mask"] for r in records]),
        actions=jp.asarray([r["actions"] for r in records]),old_log_prob=jp.asarray([r["old_log_prob"] for r in records]),
        old_probabilities=jp.asarray([r["old_probabilities"] for r in records]),advantage=normalized,returns=advantage+values)


def evaluate_hybrid_rule(library,session,*,max_options=32):
    """Same physical option backend/mask as PPO; no off-policy training labels."""
    if type(max_options) is not int or not 1<=max_options<=1024:raise ValueError("Bound rule evaluation")
    receipts=[]
    for _ in range(max_options):
        state=session.snapshot()
        if state.terminal:break
        _,receipt=session.execute(library.rule_action(state));receipts.append(receipt)
        if receipt["option_timeout"]:break
    return receipts
