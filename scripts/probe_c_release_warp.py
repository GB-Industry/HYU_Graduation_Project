#!/usr/bin/env python3
"""Bounded no-update Warp release and connected transfer witnesses."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.c_release_env import BANKS, FAMILIES, CReleaseEnv
from boulder_v1.c_release_fixture import build_c_release_fixture
from boulder_v1.contact_curriculum import INTEGRATION_FIELDS


def run(family, bank, output, *, connected=False, holds=False, offset=0., inspect=False):
    cm = build_c_release_fixture(source_offset_tread_m=(0.,0.,offset))
    env = CReleaseEnv(cm, 6 if holds else 2, family=family, eval_bank=bank)
    ep = env.initial()
    failure_rows = {}
    if inspect:
        def audit(phase,d,e):
            p,w,row,valid,_,_,_=env.owner._rows(d)
            f=p.efc__force[w[:,None],jp.clip(row[:,None]+jp.arange(4),0,p.efc__force.shape[1]-1)]
            fn=jp.where(p.contact__dim==1,f[:,0],f.sum(1))
            bad=e.loaded_other | (e.landing[:,4:6]>0.).any(1) | (e.landing[:,8]>0.) | ~e.foot_support[:,0,env.targets[2]]
            present=jp.arange(len(w))<p.nacon.reshape(-1)[0]
            def emit(*args):
                bad,time,lanes,keep,geom,pos,dist,fn=map(np.asarray,args)
                for lane in np.flatnonzero(bad):
                    if (int(lane),phase) in failure_rows:
                        continue
                    rows=[]
                    for i in np.flatnonzero(keep & (lanes==lane)):
                        rows.append(dict(pair=[env.cm.native.geom(int(g)).name for g in geom[i]],
                            point_m=pos[i].tolist(),distance_m=float(dist[i]),normal_n=float(fn[i])))
                    failure_rows[int(lane),phase]=dict(physics_time_s=float(time[lane]),rows=rows)
            def capture():
                jax.debug.callback(emit,bad,d.time,w,present,p.contact__geom,p.contact__pos,p.contact__dist,
                                   jp.where(valid,fn,0.),ordered=True)
                return jp.int32(0)
            jax.lax.cond(bad.any(),capture,lambda:jp.int32(0))
        env.owner._inspect_step=audit
    def frame(ep):
        d = ep.dynamics.data
        return jax.device_get(dict(qpos=d.qpos,qvel=d.qvel,time=d.time,anchors=ep.dynamics.anchors,
            eq_active=d.eq_active,reference=ep.reference,reference_rate=ep.rate,stamina=ep.dynamics.stamina,
            failure=ep.failure,**env.trace_fields(ep)))
    frames = [frame(ep)]
    stops = np.zeros(env.n,int)
    action = jp.zeros((env.n,31))
    if holds:
        action = action.at[2:4,30].set(-1.).at[4:,30].set(.65).at[4:,29].set(.3)
    step = env.step_connected if connected else env.step
    reset_test = False
    for i in range(env.horizon_steps):
        ep = step(ep,action)
        frames.append(frame(ep))
        done = np.asarray(ep.done)
        stops[(stops==0)&done] = i+1
        if holds and not reset_test and done.any() and not done.all():
            reset = jax.jit(env.reset_done)(ep)
            assert not bool(reset.operational_abort.any())
            for name in INTEGRATION_FIELDS:
                np.testing.assert_array_equal(getattr(ep.dynamics.data,name)[~done],getattr(reset.dynamics.data,name)[~done])
            for a,b in zip(jax.tree.leaves(ep[1:]),jax.tree.leaves(reset[1:]),strict=True):
                np.testing.assert_array_equal(a[~done],b[~done])
            assert np.all(np.any(np.asarray(ep.task.key)[done]!=np.asarray(reset.task.key)[done],axis=1))
            reset_test = True
        if done.all():
            break
    if bool(ep.operational_abort.any()):
        raise RuntimeError("Release witness aborted operationally")
    jax.effects_barrier()
    output.mkdir(parents=True,exist_ok=False)
    episodes = []
    for lane in range(env.n):
        name = output / f"world-{lane}"
        name.mkdir()
        (name / "model.xml").write_text(env.cm.xml)
        data={k:np.stack([x[k][lane] for x in frames[:stops[lane]+1]]) for k in frames[0]}
        np.savez_compressed(name / "unified-trace.npz",**data)
        episodes.append(dict(world=lane,case=int(ep.task.case[lane]),success=bool(ep.success[lane]),
            failure=int(ep.failure[lane]),elapsed_s=int(ep.ticks[lane])*env.dt,actions=np.asarray(action[lane]).tolist(),
            metrics=dict(zip(env.metric_names,np.asarray(ep.episode_metrics[lane]).tolist(),strict=True)),
            first_guard_rows={p:r for (j,p),r in failure_rows.items() if j==lane}))
    report=dict(connected=connected,source_offset_m=offset,admission=env.curriculum_report,
                reset_isolation_checked=reset_test,episodes=episodes,optimizer_updates=0)
    (output / "report.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family",choices=FAMILIES,default=FAMILIES[0])
    p.add_argument("--bank",choices=BANKS,default=BANKS[0])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--connected",action="store_true")
    p.add_argument("--hold-controls",action="store_true")
    p.add_argument("--source-normal-offset",type=float,default=0.)
    p.add_argument("--inspect",action="store_true")
    a=p.parse_args()
    run(a.family,a.bank,a.output,connected=a.connected,holds=a.hold_controls,offset=a.source_normal_offset,inspect=a.inspect)
