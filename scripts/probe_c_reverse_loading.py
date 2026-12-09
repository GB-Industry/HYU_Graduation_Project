#!/usr/bin/env python3
"""Run bounded reverse-loading witnesses without learner updates."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.c_transfer_env import CTransferEnv, BANKS, FAMILIES
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout


def run(env, output, inspect=False, continue_loaded=False):
    ep = env.initial()
    failures = {}
    if inspect:
        def audit(epoch, d, e):
            bad = (e.landing[:, 0] > 0.) | e.loaded_other | ~e.foot_support[:, 0, env.targets[2]]
            p, w, row, valid, sign, match, other = env.owner._rows(d)
            f = p.efc__force[w[:, None], jp.clip(row[:, None] + jp.arange(4), 0, p.efc__force.shape[1]-1)]
            fn = jp.where(p.contact__dim == 1, f[:, 0], f.sum(1))
            selected = valid & bad[w] & (fn > 1e-6)
            def emit(bad, time, ids, lanes, pairs, loc, normal, dist, loads, slip, extent):
                bad, time, ids, lanes, pairs, loc, normal, dist, loads, slip, extent = map(
                    np.asarray, (bad, time, ids, lanes, pairs, loc, normal, dist, loads, slip, extent))
                for lane in np.flatnonzero(bad):
                    if (int(lane), epoch) in failures:
                        continue
                    rows = [dict(pair=[env.cm.native.geom(int(g)).name for g in pair], position_m=point.tolist(),
                                 normal_world=n.tolist(), dist_m=float(sep), normal_n=float(load[0]), cone_utilization=float(load[1]))
                            for pair, point, n, sep, load in zip(pairs[ids & (lanes==lane)],
                            loc[ids & (lanes==lane)], normal[ids & (lanes==lane)],
                            dist[ids & (lanes==lane)], loads[ids & (lanes==lane)], strict=True)]
                    failures[int(lane), epoch] = dict(time_s=float(time[lane]), rows=rows,
                        destination_slip_mps=float(slip[lane]), landing=extent[lane].tolist())
            def capture():
                jax.debug.callback(emit, bad, d.time, selected, w, p.contact__geom, p.contact__pos,
                    p.contact__frame[:, 0], p.contact__dist,
                    jp.column_stack((fn, jp.abs(f[:,::2]-f[:,1::2]).sum(1)/jp.maximum(fn,1e-6))),
                    e.landing[:, 3], e.landing, ordered=True)
                return jp.int32(0)
            jax.lax.cond(bad.any(), capture, lambda: jp.int32(0))
        env.owner._inspect_step = audit
    def frame(s):
        d = s.dynamics.data
        return jax.device_get(dict(qpos=d.qpos, qvel=d.qvel, time=d.time, eq_active=d.eq_active,
            anchors=s.dynamics.anchors, reference=s.reference, control=d.ctrl, case=s.task.case,
            **env.trace_fields(s)))
    frames, ticks = [frame(ep)], np.zeros(env.n, np.int32)
    action = jp.broadcast_to(env.positive_action, (env.n, env.action_size))
    if env.n == 4:
        action = action.at[2:, 30].set(-1.)  # matched hold control, not zero (which advances)
    for i in range(env.horizon_steps):
        ep = env.step(ep, action)
        frames.append(frame(ep))
        done = np.asarray(ep.done)
        ticks[(ticks==0)&done] = i+1
        if done.all():
            break
    if bool(ep.operational_abort.any()):
        raise RuntimeError("Reverse witness recorded an operational abort")
    continuation = None
    if continue_loaded and bool(ep.success.all()):
        end, maintained, held = env.continue_loaded(ep)
        continuation = dict(maintained=np.asarray(maintained).tolist(),
            additional_s=np.asarray((end.ticks-ep.ticks)*env.dt).tolist(),
            ending_load_n=np.asarray(end.episode_metrics[:,5]).tolist())
        held_frames = [frame(s) for s in held]
    jax.effects_barrier()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for lane in range(env.n):
        dest = output / f"world-{lane}"
        dest.mkdir()
        (dest / "model.xml").write_text(env.cm.xml)
        selected = frames[:ticks[lane]+1] + (held_frames if continuation is not None else [])
        np.savez_compressed(dest / "unified-trace.npz", **{k: np.stack([f[k][lane] for f in selected]) for k in frames[0]})
        rows.append(dict(case=int(ep.task.case[lane]), success=bool(ep.success[lane]), failure=int(ep.failure[lane]),
            elapsed_s=float(ep.ticks[lane])*env.dt, mode="hold" if env.n == 4 and lane>=2 else "feedback",
            metrics=dict(zip(env.metric_names,np.asarray(ep.episode_metrics[lane]).tolist(),strict=True)),
            guard_rows={epoch: row for (w, epoch), row in failures.items() if w == lane}))
    (output / "report.json").write_text(json.dumps(dict(admission=env.curriculum_report, episodes=rows, optimizer_updates=0,
                                                       loaded_continuation=continuation, **({"physical_acceptance":
                                                       env.contracts["environment"]["physical_acceptance"]}
                                                       if env.core_acceptance else {})),
                                                     indent=2, allow_nan=False))
    print(json.dumps(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--family", choices=FAMILIES, default="land_near")
    p.add_argument("--bank", choices=BANKS, default="train")
    p.add_argument("--hold-control", action="store_true")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--continue-loaded", action="store_true")
    p.add_argument("--corrected-tread", action="store_true", help="Use the opt-in v2 landing probe")
    args = p.parse_args()
    cm = build_contact_model(make_unified_layout("asymmetric_high_step"), Variant.DIRECTIONAL, shoe="toe-v1")
    carrier = CTransferEnv
    if args.corrected_tread:
        from boulder_v1.c_core_landing_env import CCoreLandingEnv

        carrier = CCoreLandingEnv
    run(carrier(cm, 4 if args.hold_control else 2, family=args.family, eval_bank=args.bank),
        args.output, args.inspect, args.continue_loaded)


if __name__ == "__main__":
    main()
