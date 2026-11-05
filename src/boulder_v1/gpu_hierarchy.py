"""Versioned Contact Graph / masked categorical PPO and LL option interface.

No training dispatch or physics starts on import. High-Level training is gated on
validated frozen Low-Level skills, not on the existence of these primitives.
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
