#!/usr/bin/env python3
"""Bounded, zero-update acceptance comparison on the unchanged connected controller."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from boulder_v1.c_connected_fixture import build_connected_fixture
from boulder_v1.c_contact_acceptance import touchdown
from boulder_v1.c_core_connected_env import CCoreConnectedEnv
from boulder_v1.c_live_skill import ArtifactProvenance, capture_live_endpoint, refresh_live_endpoint
from boulder_v1.contact_curriculum import INTEGRATION_FIELDS


def scratch_touchdown():
    """Use actual force-free Warp rows; the velocity counterfactual is scratch only."""
    env = CCoreConnectedEnv(build_connected_fixture(),2,family="improved_release",eval_bank="development")
    ep = env.initial()
    s = ep.dynamics
    owner = env.owner
    # Same integration pose with a separating base velocity: actual geometry
    # remains in contact, but the scratch solver no longer loads the tread.
    away = s.data.replace(qvel=jp.zeros_like(s.data.qvel).at[:,:3].set(2.*env.normal))
    fast = s.data.replace(qvel=jp.zeros_like(s.data.qvel).at[:,:3].set(-.050*env.normal))
    still = s.data.replace(qvel=jp.zeros_like(s.data.qvel))

    @jax.jit
    def compare():
        zero = owner.forward(away,s.anchors)
        solve = owner.forward(s.data,s.anchors)
        def measure(d, basis):
            e = owner.measure(d,s.active_eq,d.qvel,preimpact=basis).tread_kinematics
            return e._replace(**{k:getattr(e,k)[:,0] for k in ("manifold","touching","invalid","approach_mps",
                                                              "tangent_mps","normal_load_n")})
        first = measure(zero,still)
        later = measure(solve,fast)
        samples=jax.tree.map(lambda a,b:jp.stack((a,b,b)),first,later)
        bad, _, speed=touchdown(jp,samples,jp.zeros(env.n,bool),jp.ones(env.n,bool))
        return first.touching,first.normal_load_n,later.normal_load_n,bad,speed

    touching, zero, loaded, bad, speed = (np.asarray(x) for x in compare())
    assert touching.all() and (zero==0.).all() and (loaded>0.).all() and bad.all() and (speed>.010).all()
    return dict(zero_force_touch=touching.tolist(),first_load_n=zero.tolist(),loaded_n=loaded.tolist(),
                measured_preimpact_mps=speed.tolist(),rejected=bad.tolist(),
                scope="actual Warp scratch rows; preimpact velocity intervention, no integration")


def retain_fault_rows(env):
    """Opt-in original-solve diagnostics. No callbacks in production rollouts."""
    owner = env.owner
    faults = {}
    step = owner._step_impl
    pre = None

    def wrapped(s, *args):
        nonlocal pre
        pre = s.data.qvel
        try:
            return step(s, *args)
        finally:
            pre = None

    def inspect(epoch, d, e):
        lf = 2
        bad = (~e.foot_support[:,0,env.targets[lf]] | e.loaded_other | (e.landing[:,4:6]>0.).any(1))
        p,w,row,valid,sign,match,other = owner._rows(d)
        force=p.efc__force[w[:,None],jp.clip(row[:,None]+jp.arange(4),0,p.efc__force.shape[1]-1)]
        normal_n=jp.where(p.contact__dim==1,force[:,0],force.sum(1))
        n=p.contact__frame[:,None,0,:]*sign[:,2:,None]
        v=owner._velocity(d,pre if epoch=="applied" else d.qvel,w[:,None],owner.body[owner.eff[2:]],
                          owner.body[other[:,2:]],p.contact__pos[:,None,:],p.contact__pos[:,None,:])
        slip=jp.linalg.norm(v-(v*n).sum(2,keepdims=True)*n,axis=-1)
        keep=valid&bad[w]&(normal_n>0.)

        def emit(*args):
            bad,time,w,keep,pairs,positions,dist,load,slip,match,support,grip=map(np.asarray,args)
            for lane in np.flatnonzero(bad):
                if (lane,epoch) not in faults:
                    faults[lane,epoch]=dict(solve_time_s=float(time[lane])-(env.dt if epoch=="applied" else 0.),
                        retained_lf_valid=bool(support[lane]),grips=grip[lane].tolist(),rows=[dict(row=int(i),
                        pair=[env.cm.native.geom(int(g)).name for g in pairs[i]],position_m=positions[i].tolist(),
                        distance_m=float(dist[i]),normal_n=float(load[i]),
                        slip_mps=float(slip[i][match[i]][0]) if match[i].any() else None)
                        for i in np.flatnonzero(keep&(w==lane))])

        def record():
            jax.debug.callback(emit,bad,d.time,w,keep,p.contact__geom,p.contact__pos,p.contact__dist,normal_n,slip,
                               match[:,2:],e.foot_support[:,0,env.targets[lf]],e.grip_valid,ordered=True)
            return jp.int32(0)
        jax.lax.cond(bad.any(),record,lambda:jp.int32(0))
    owner._step_impl = wrapped
    owner._inspect_step = inspect
    return faults


def probe(env, *, hold=False, return_attempt=False, diagnostic_aim=False, inspect=False):
    if diagnostic_aim:
        # Only for handoff testing: keep the canonical goal and change the aim.
        env.landing_aim = env.landing_aim-env.reg
        env.above = env.above-env.reg
    live = env.start_live() if return_attempt else None
    episode = live.episode if live else env.initial()
    faults = retain_fault_rows(env) if inspect else {}
    if bool(episode.operational_abort.any()):
        raise RuntimeError("Corrected admission rejected restored episode")
    action = jp.zeros((env.n, env.action_size))
    if hold:
        action = action.at[2:,30].set(-1.)
    checks = {}
    for _ in range(env.horizon_steps):
        nxt = live.step(action) if live else env.step(episode,action)
        if bool(nxt.operational_abort.any()):
            raise RuntimeError("Operational abort in core witness")
        episode = nxt
        done = np.asarray(episode.done)
        if done.any() and not done.all() and not checks:
            reset = jax.jit(env.reset_done)(episode)
            if bool(reset.operational_abort.any()):
                raise RuntimeError("Selective reset failed revalidation")
            for field in INTEGRATION_FIELDS:
                np.testing.assert_array_equal(getattr(episode.dynamics.data,field)[~done],
                                              getattr(reset.dynamics.data,field)[~done])
            for field in ("reference","rate","obs"):
                np.testing.assert_array_equal(getattr(episode,field)[~done],getattr(reset,field)[~done])
            token = capture_live_endpoint(env.owner,episode.dynamics,episode.reference,episode.rate,
                provenance=ArtifactProvenance("live","mixed active and terminal lanes"))
            first = refresh_live_endpoint(env.owner,token)
            second = refresh_live_endpoint(env.owner,first.endpoint)
            for field in INTEGRATION_FIELDS:
                a=getattr(episode.dynamics.data,field)
                np.testing.assert_array_equal(a,getattr(first.endpoint.dynamics.data,field))
                np.testing.assert_array_equal(a,getattr(second.endpoint.dynamics.data,field))
            for field in ("anchors","active_eq","stamina","support_s","violation_s","cooldown_s"):
                np.testing.assert_array_equal(getattr(first.endpoint.dynamics,field),getattr(episode.dynamics,field))
            assert first.endpoint.reference is episode.reference and first.endpoint.rate is episode.rate
            np.testing.assert_allclose(first.epoch.tread_kinematics.sole_center,
                                       second.epoch.tread_kinematics.sole_center,atol=1e-7)
            checks = dict(live_lanes_preserved=True,repeated_refresh_preserved_inputs=True,
                          terminal_lanes=done.tolist(),restored_fields=list(first.restored_fields))
        if done.all():
            break
    rows=[]
    # Kinematics-only reconstruction from terminal integration, not stale
    # frozen derived data. No new solver result is used as success evidence.
    m=env.cm.native
    d=mujoco.MjData(m)
    for i in range(env.n):
        d.qpos[:]=np.asarray(episode.dynamics.data.qpos[i])
        mujoco.mj_kinematics(m,d)
        geom=env.shoe
        rotation=d.geom_xmat[geom].reshape(3,3)
        center=d.geom_xpos[geom]-m.geom_size[geom,2]*rotation[:,2]
        lateral=np.linalg.norm(((center-np.asarray(env.dest))@np.asarray(env.rot))[:2])
        rows.append(dict(case=int(episode.task.case[i]),mode="hold" if hold and i>=2 else "feedback",
            action=np.asarray(action[i]).tolist(),success=bool(episode.success[i]),failure=int(episode.failure[i]),
            terminal_registration_m=float(lateral),
            elapsed_s=int(episode.ticks[i])*env.dt,done=bool(episode.done[i]),
            terminated=bool(episode.terminated[i]),operational_abort=False,
            metrics=dict(zip(env.metric_names,np.asarray(episode.episode_metrics[i]).tolist(),strict=True))))
    returned = None
    if live and bool(episode.success.all()):
        from boulder_v1.c_live_skill import SkillRequest
        outcome = live.outcome()
        request = SkillRequest("connected_return","RIGHT_FOOT",env.cm.hold_ids[env.destination],
                               env.cm.hold_ids[env.source],tuple(env.cm.hold_ids[i] for i in env.targets[:3]),env.cm.profile.name)
        incoming = env.bind_return(episode,request,endpoint=outcome.endpoint)
        again = env.bind_return(episode,request,endpoint=outcome.endpoint)
        np.testing.assert_allclose(incoming.episode.obs,again.episode.obs,atol=2e-7,rtol=1e-5)
        assert not np.array_equal(incoming.episode.obs,episode.obs)
        for field in INTEGRATION_FIELDS:
            np.testing.assert_array_equal(getattr(incoming.episode.dynamics.data,field),getattr(episode.dynamics.data,field))
        assert incoming.episode.reference is episode.reference and incoming.episode.rate is episode.rate
        before = np.asarray(incoming.episode.dynamics.data.time).tolist()
        jax.effects_barrier()
        faults.clear()
        for _ in range(env.horizon_steps):
            end = incoming.step(action)
            if bool(end.done.all()):
                break
        result = incoming.outcome()
        returned = dict(entry_time_s=before,ending_time_s=np.asarray(result.endpoint.dynamics.data.time).tolist(),
                        success=np.asarray(result.success).tolist(),failure=np.asarray(result.failure).tolist(),
                        metrics=[dict(zip(result.metric_names,m.tolist(),strict=True)) for m in np.asarray(result.metrics)])
    jax.effects_barrier()
    return dict(admission=env.curriculum_report,physical_acceptance=env.contracts["environment"]["physical_acceptance"],
                diagnostic_aim=diagnostic_aim,return_attempt=returned,
                first_fault_rows={f"{lane}:{phase}":r for (lane,phase),r in faults.items()},
                checks=checks,episodes=rows,optimizer_updates=0,training_interactions=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",choices=("train","development"),default="development")
    p.add_argument("--family",choices=("connected","improved_release"),default="connected")
    p.add_argument("--recess-mm",type=float,default=45.)
    p.add_argument("--no-clearance",action="store_true")
    p.add_argument("--hold",action="store_true")
    p.add_argument("--return-attempt",action="store_true")
    p.add_argument("--diagnostic-aim",action="store_true")
    p.add_argument("--inspect",action="store_true",help="Record original fault rows; needs JAX_PLATFORMS=cuda,cpu")
    p.add_argument("--scratch-touchdown",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=scratch_touchdown() if a.scratch_touchdown else probe(CCoreConnectedEnv(build_connected_fixture(recess_mm=a.recess_mm),4 if a.hold else 2,
        family=a.family,eval_bank=a.bank,clearance_control=not a.no_clearance),hold=a.hold,
        return_attempt=a.return_attempt,diagnostic_aim=a.diagnostic_aim,inspect=a.inspect)
    with a.output.open("x") as stream:
        json.dump(r,stream,allow_nan=False,indent=2)
