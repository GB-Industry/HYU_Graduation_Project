#!/usr/bin/env python3
"""Physical hand/support authority from matched detached Toe-v1 starts."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.c_goal_tasks import build_fixture
from boulder_v1.c_hand_support_env import CHandSupportEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cm, fixture = build_fixture("slab_hand")
    commands = [("neutral",None,0.),("pelvis-left",28,-.28),("pelvis-right",28,.28),
                ("pelvis-up",30,.34),("yaw",33,.28),("unload-right",39,.38),
                ("waypoint-up",36,.16),("waypoint-down",36,-.16)]
    env = CHandSupportEnv(cm, 2*len(commands), fixture=fixture, eval_bank="development")
    ep = env.initial()
    action = jp.zeros((env.n,40))
    for i, (_, coord, value) in enumerate(commands):
        if coord is not None:
            action = action.at[2*i:2*i+2,coord].set(value)
    def frame(s):
        d = s.dynamics.data
        return jax.device_get(dict(qpos=d.qpos,time=d.time,anchors=s.dynamics.anchors,eq_active=d.eq_active,
                                   case=s.goal.case, **env.trace_fields(s)))
    frames, stop = [frame(ep)], np.zeros(env.n,int)
    for i in range(env.horizon_steps):
        ep = env.step(ep,action)
        frames.append(frame(ep))
        done = np.asarray(ep.done)
        stop[(stop==0)&done] = i+1
        if done.all():
            break
    if bool(ep.operational_abort.any()):
        raise RuntimeError("Hand authority probe aborted operationally")
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for j in range(env.n):
        label = commands[j//2][0]
        folder = args.output / f"{label}-{int(ep.goal.case[j])}"
        folder.mkdir()
        (folder / "model.xml").write_text(cm.xml)
        np.savez_compressed(folder / "unified-trace.npz", **{k: np.stack([f[k][j] for f in frames[:stop[j]+1]]) for k in frames[0]})
        rows.append(dict(name=label, case=int(ep.goal.case[j]), success=bool(ep.success[j]),failure=int(ep.failure[j]),
                         elapsed_s=float(ep.ticks[j])*env.dt, metrics=dict(zip(env.metric_names,
                         np.asarray(ep.episode_metrics[j]).tolist(),strict=True))))
    (args.output / "report.json").write_text(json.dumps(dict(episodes=rows, optimizer_updates=0),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
