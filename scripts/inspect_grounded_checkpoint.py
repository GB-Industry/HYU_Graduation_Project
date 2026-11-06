#!/usr/bin/env python3
"""CPU-only checkpoint/label inspection. No environment, physics or optimizer."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args(argv)
    if a.output.exists():p.error("Do not overwrite analysis")
    if os.environ.get("JAX_PLATFORMS")!="cpu" or os.environ.get("CUDA_VISIBLE_DEVICES")!="":p.error("Explicit CPU-only namespace required")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    from unittest.mock import patch
    import jax
    from jax._src import xla_bridge
    patch.object(xla_bridge,"discover_pjrt_plugins",return_value=None).start()
    import numpy as np
    import mujoco
    for module in (mujoco,mujoco._functions):
        for name in ("mj_step","mj_step1","mj_step2"):setattr(module,name,lambda *a,**k:(_ for _ in ()).throw(RuntimeError("Offline inspection only")))
    from boulder_v1 import gpu_learning as g
    from scripts import gpu_budget as gate
    root=ROOT/"outputs/macro2-grounded-campaign-v4";job=root/"3ec0869c4d8a4f7297d482846d8f86e4"
    with np.load(job/"demonstrations/data.npz",allow_pickle=False) as data:
        mask=data["episode_id"]==1;observations=data["observations"][mask];actions=data["actions"][mask]
    rows=[]
    for name in ("bc-initialized","checkpoint-0000000111"):
        path=job/name;manifest=json.loads((path/"manifest.json").read_text())
        learner,cfg,_=g.load_checkpoint(path,expected_contracts=manifest["contracts"])
        predicted=np.asarray(g.infer(learner,observations,config=cfg))
        rows.append(dict(checkpoint=name,manifest_sha256=gate.base.sha(path/"manifest.json"),
            RL_transitions=int(learner.environment_transitions),optimizer_attempts=int(learner.step),BC_attempts=int(learner.bc_attempts),
            accepted=int(learner.accepted),rejected=int(learner.rejected),heldout_action_mse=float(np.mean((predicted-actions)**2)),
            joint_head_RMSE=float(np.sqrt(np.mean((predicted[:,:25]-actions[:,:25])**2))),
            support_intent_RMSE=float(np.sqrt(np.mean((predicted[:,-1]-actions[:,-1])**2))),
            qualified_physical_evaluation_available=False))
    report=dict(schema="grounded_checkpoint_offline_v1",backend=jax.default_backend(),optimizer_updates=0,Native_steps=0,GPU_execution=False,
        scope="Action fit on a separate same-target GPU episode, NOT frozen-policy physical success or adaptation",checkpoints=rows)
    with a.output.open("x") as stream:json.dump(report,stream,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2));return 0


if __name__=="__main__":raise SystemExit(main())
