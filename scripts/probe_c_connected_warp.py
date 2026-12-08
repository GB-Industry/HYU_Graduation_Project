#!/usr/bin/env python3
"""No-update connected-transfer probe and actual-state traces."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.c_connected_env import CConnectedEnv, FAMILIES
from boulder_v1.c_connected_fixture import build_connected_fixture
from boulder_v1.contact_curriculum import INTEGRATION_FIELDS


def run(args):
    fixture=build_connected_fixture(recess_mm=args.recess_mm)
    env=CConnectedEnv(fixture,6 if args.interventions else 2,family=args.family,eval_bank=args.bank,
                     clearance_control=not args.no_clearance,ankle_prior=args.ankle_prior,unload_relief=args.relief_m)
    s=env.initial()
    d=s.dynamics.data
    root0,com0=d.qpos[:,:3],d.subtree_com[:,env.root_body]
    actions=jp.zeros((env.n,40))
    if args.interventions:
        actions=actions.at[2:4,30].set(-1.)
        actions=actions.at[4:,31].set(.35).at[4:,34].set(-.22).at[4:,39].set(.4)
    def frame(s):
        d=s.dynamics.data
        center,rot=env._sole(d)
        return jax.device_get(dict(qpos=d.qpos,qvel=d.qvel,time=d.time,anchors=s.dynamics.anchors,
            eq_active=d.eq_active,reference=s.reference,reference_rate=s.rate,ctrl=d.ctrl,stamina=s.dynamics.stamina,
            root_displacement_m=d.qpos[:,:3]-root0,com_displacement_m=d.subtree_com[:,env.root_body]-com0,
            destination_lateral_error_m=jp.linalg.norm(((center-env.dest)@env.rot)[:,:2],axis=1),
            destination_angle_rad=2.*jp.arcsin(jp.clip(jp.linalg.norm(rot-env.rot,axis=(1,2))/jp.sqrt(8.),0.,1.)),
            **env.trace_fields(s)))
    frames=[frame(s)]
    stops=np.zeros(env.n,int)
    isolation=False
    for i in range(env.horizon_steps):
        s=env.step(s,actions)
        frames.append(frame(s))
        done=np.asarray(s.done)
        stops[(stops==0)&done]=i+1
        if args.interventions and not isolation and done.any() and not done.all():
            fresh=jax.jit(env.reset_done)(s)
            assert not bool(fresh.operational_abort.any())
            for name in INTEGRATION_FIELDS:
                np.testing.assert_array_equal(getattr(s.dynamics.data,name)[~done],getattr(fresh.dynamics.data,name)[~done])
            for a,b in zip(jax.tree.leaves(s[1:]),jax.tree.leaves(fresh[1:]),strict=True):
                np.testing.assert_array_equal(a[~done],b[~done])
            assert np.all(np.any(np.asarray(s.task.key)[done]!=np.asarray(fresh.task.key)[done],axis=1))
            isolation=True
        if done.all():
            break
    if bool(s.operational_abort.any()):
        raise RuntimeError("Connected Warp witness had an operational abort")
    sequential=None
    if args.return_transfer and bool(s.success.all()):
        first=s
        bound,s2=env.bind_transfer(s,moving_limb="RIGHT_FOOT",target_hold=env.cm.hold_ids[env.source],
            supports=[env.cm.hold_ids[h] for h in env.targets[:3]],capability=env.cm.profile.name)
        assert s2.dynamics is first.dynamics and s2.reference is first.reference and s2.rate is first.rate
        continuation=[]
        ticks=np.zeros(env.n,int)
        for k in range(bound.horizon_steps):
            s2=bound.step(s2,actions)
            continuation.append({**frame(s2),**jax.device_get(bound.trace_fields(s2))})
            done=np.asarray(s2.done)
            ticks[(ticks==0)&done]=k+1
            if done.all():
                break
        sequential=[dict(case=int(s2.task.case[j]),success=bool(s2.success[j]),failure=int(s2.failure[j]),
            abort=bool(s2.operational_abort[j]),handoff_time_s=float(first.dynamics.data.time[j]),
            end_time_s=float(s2.dynamics.data.time[j]),metrics=dict(zip(env.metric_names,np.asarray(s2.episode_metrics[j]).tolist(),strict=True)))
            for j in range(env.n)]
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for lane in range(env.n):
        name=args.output/f"world-{lane}"
        name.mkdir()
        (name/"model.xml").write_text(env.cm.xml)
        selected=frames[:stops[lane]+1]
        if sequential is not None:
            selected=selected+continuation[:ticks[lane]]
        data={k:np.stack([f[k][lane] for f in selected]) for k in frames[0]}
        data["target_geom"]=np.array(env.cm.native.geom(int(env.cm.hold_geoms[env.destination])).name)
        np.savez_compressed(name/"unified-trace.npz",**data)
        rows.append(dict(case=int(s.task.case[lane]),success=bool(s.success[lane]),failure=int(s.failure[lane]),
            elapsed_s=float(s.ticks[lane])*env.dt,mode=("feedback","hold","strategy")[lane//2],
            terminal_lateral_mm=float(1000.*data["destination_lateral_error_m"][-1]),
            terminal_angle_deg=float(np.rad2deg(data["destination_angle_rad"][-1])),
            metrics=dict(zip(env.metric_names,np.asarray(s.episode_metrics[lane]).tolist(),strict=True))))
    report=dict(admission=env.curriculum_report,wall_y_m=env.wall_y,clearance_control=env.clearance_control,
                reset_isolation_checked=isolation,episodes=rows,return_attempt=sequential,optimizer_updates=0)
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bank",choices=("train","development","final"),default="train")
    p.add_argument("--family",choices=FAMILIES,default="connected")
    p.add_argument("--recess-mm",type=float,default=45.)
    p.add_argument("--ankle-prior",type=float,default=1.6)
    p.add_argument("--relief-m",type=float,default=.0020)
    p.add_argument("--no-clearance",action="store_true")
    p.add_argument("--interventions",action="store_true")
    p.add_argument("--return-transfer",action="store_true")
    run(p.parse_args())
