#!/usr/bin/env python3
"""Frozen matched replay of historical C policies and action interventions; no optimizer."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1 import gpu_learning as g
from boulder_v1.c_diverse_env import CDiverseFootEnv, cases
from boulder_v1.c_active_reference_env import CActiveReferenceEnv
from boulder_v1.support import FORCE_TOLERANCE
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout


def exact_cases(env, ids):
    data, contact, ref, rate, chord, duration = jax.tree.map(lambda x: x[ids], env._bank)
    @jax.jit
    def restore(s):
        d = env.owner.forward(s.data.replace(**data), contact[0])
        s = type(s)(d, *contact)
        epoch = env.owner.measure(d, s.active_eq, d.qvel)
        return env._new_episode(s, epoch, ref, rate, env.keys, ids, chord, duration)
    return restore(env.owner.reset(env.seed.qpos))


def record_guard(env, found):
    owner = env.owner
    m = env.cm.native
    permitted = {frozenset((int(g), int(env.cm.hold_geoms[h]))) for g, h in zip(env.cm.collision_geoms, env.targets)}
    def instrument(phase, d, epoch):
        bad = epoch.loaded_other | ((jp.linalg.norm(epoch.collision_world, axis=-1) > FORCE_TOLERANCE) & ~env.permitted).any((1, 2))
        def emit(*args):
            lanes, time, nacon, world, geom, address, dim, force, nefc, point, gap, frame = map(np.asarray, args)
            for i in np.flatnonzero(lanes):
                if phase in found[int(i)]:
                    continue
                records = []
                for k in np.flatnonzero(world[:int(nacon.reshape(-1)[0])] == i):
                    row, width = int(address[k, 0]), {1: 1, 3: 4}.get(int(dim[k]), 0)
                    pair = frozenset(map(int, geom[k]))
                    if not width or not (0 <= row <= nefc[i]-width) or pair in permitted:
                        continue
                    fn = float(force[i, row:row+width].sum())
                    if fn > FORCE_TOLERANCE:
                        records.append(dict(pair=[m.geom(int(x)).name for x in geom[k]], point_world_m=point[k].tolist(),
                                            separation_m=float(gap[k]), normal_world=frame[k, 0].tolist(), normal_N=fn))
                found[int(i)][phase] = dict(physics_time_s=float(time[i]), rows=records)
        def capture():
            p = d._impl
            jax.debug.callback(emit, bad, d.time, p.nacon, p.contact__worldid, p.contact__geom, p.contact__efc_address,
                p.contact__dim, p.efc__force, p.nefc, p.contact__pos, p.contact__dist, p.contact__frame, ordered=True)
            return jp.int32(0)
        jax.lax.cond(bad.any(), capture, lambda: jp.int32(0))
    owner._inspect_step = instrument
    env._step_jit = jax.jit(env._step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--bcppo", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--levels", nargs="+", type=int, choices=range(5), default=[0])
    p.add_argument("--active-reference", action="store_true")
    args = p.parse_args()
    cm = build_contact_model(make_unified_layout("asymmetric_high_step"), Variant.DIRECTIONAL, shoe="toe-v1")
    saved = {name: g.load_checkpoint(path, expected_contracts=json.loads((path / "manifest.json").read_text())["contracts"])
             for name, path in (("scratch", args.scratch), ("bcppo", args.bcppo))}
    if saved["scratch"][2]["contracts"] != saved["bcppo"][2]["contracts"] or saved["scratch"][1] != saved["bcppo"][1]:
        raise ValueError("Historical archives must share the same policy and physical contract")
    if saved["scratch"][2]["contracts"]["model_abi"]["xml_sha256"] != cm.model_sha256:
        raise ValueError("Historical model does not match live Warp model")
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = saved["scratch"][1]
    policies = {k: v[0] for k, v in saved.items()}
    policies["initial"] = g.init_learner(181, seed=42, config=cfg)
    seeds = (3101, 3102, 3103)
    modes = [("zero", 0), ("positive", 0), ("rate_only", 0), ("joint_only", 0), ("fixed_rate_sampled", 3101)]
    modes += [(name, seed) for name in policies for seed in (0, *seeds)]
    if args.active_reference:
        modes = [("neutral", 0), ("pause", 0), ("fast", 0), ("knee_plus", 0), ("knee_minus", 0)]
    cls = CActiveReferenceEnv if args.active_reference else CDiverseFootEnv
    env = cls(cm, 2*len(modes), eval_bank="development", difficulty=0, seed=42)
    env.initial()
    found = defaultdict(dict)
    record_guard(env, found)
    meta = dict(checkpoints={k: v[2]["state_sha256"] for k, v in saved.items()}, optimizer_updates=0,
                action_size=env.action_size, motor_names=env.names, span_rad=np.asarray(env.span).tolist(),
                drive=env.drive, physics_dt=env.dt, decision_dt=env.decision_dt)
    for level in args.levels:
        ids = [c.id for c in cases() if c.level == level and c.bank == "development"]
        admitted = {c["id"] for c in env.curriculum_report["cases"] if c["admitted"]}
        if not set(ids) <= admitted:
            raise ValueError(f"Cannot replay a rejected candidate: {set(ids)-admitted}")
        found.clear()
        initial = state = exact_cases(env, jp.asarray(ids * len(modes)))
        traces = []
        @jax.jit
        def act(state, step):
            controls, latents, means, norm = [], [], [], []
            for i, (mode, seed) in enumerate(modes):
                sl = slice(2*i, 2*i+2)
                obs = state.obs[sl]
                if mode in policies:
                    policy = policies[mode]
                    if mode == "initial":
                        # The first rollout fits statistics only to its initial batch.
                        policy = policy._replace(stats=g.update_stats(policy.stats, initial.obs[sl]))
                    action, latent, _, _, mu, _ = g.policy_action(policy, obs,
                        key=jax.random.fold_in(jax.random.PRNGKey(seed), step) if seed else None,
                        mean_bound=cfg.actor_mean_bound, active_actions=cfg.active_actions)
                    normalized = g.normalize(policy.stats, obs)
                else:
                    action = jp.zeros((2, env.action_size))
                    if mode == "positive":
                        action = jp.broadcast_to(env.positive_action, action.shape)
                    if mode == "rate_only":
                        action = action.at[:, env.drive].set(.8)
                    if mode == "joint_only":
                        # Hold the path exactly still, but reproduce the positive knee trim in the physics call below.
                        action = action.at[:, env.drive].set(.8)
                    if mode == "fixed_rate_sampled":
                        action = jp.tanh(.12 * jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(seed), step), action.shape))
                        action = action.at[:, env.drive].set(.8)
                    if mode in ("knee_plus", "knee_minus"):
                        action = action.at[:, env.drive].set(1. if mode == "knee_plus" else -1.)
                    if mode in ("pause", "fast"):
                        action = action.at[:, 30].set(-1. if mode == "pause" else 1.)
                    latent = mu = jp.zeros_like(action)
                    normalized = jp.zeros_like(obs)
                controls.append(action); latents.append(latent); means.append(mu); norm.append(normalized)
            return tuple(map(jp.concatenate, (controls, latents, means, norm)))
        if not args.active_reference:
            # Two ablations decouple the historical overloaded coordinate only in this diagnostic.
            advance_progress = env._advance_progress
            pose_controller = env._pose_controller
            joint_only = jp.repeat(jp.array([x[0] == "joint_only" for x in modes]), 2)
            rate_only = jp.repeat(jp.array([x[0] == "rate_only" for x in modes]), 2)
            env._advance_progress = lambda progress, action, duration: jp.where(
                joint_only, progress, advance_progress(progress, action, duration))
            env._pose_controller = lambda d, ref, rate, pos, press, trim, ff: pose_controller(
                d, ref, rate, pos, press, trim.at[:, env.drive].set(jp.where(rate_only, 0., trim[:, env.drive])), ff)
        for step in range(env.horizon_steps):
            action, latent, means, normalized = act(state, jp.int32(step))
            before = state
            state = env.step(state, action)
            traces.append(jax.device_get(dict(action=action, latent=latent, mean=means, normalized=normalized, raw_obs=before.obs,
                qpos=state.dynamics.data.qpos, qvel=state.dynamics.data.qvel, time=state.dynamics.data.time,
                anchors=state.dynamics.anchors, eq_active=state.dynamics.data.eq_active, ref=state.reference,
                rate=state.rate, ctrl=state.dynamics.data.ctrl, progress=state.obs[:, env.goal_start],
                reward=state.reward, elapsed=state.elapsed, done=state.done, failure=state.failure,
                metrics=state.episode_metrics, **env.trace_fields(state))))
            if bool(state.done.all()):
                break
        if not args.active_reference:
            env._advance_progress = advance_progress
            env._pose_controller = pose_controller
        jax.effects_barrier()
        if bool(state.operational_abort.any()):
            raise RuntimeError("Nonphysical abort during frozen replay")
        arrays = {k: np.stack([t[k] for t in traces]) for k in traces[0]}
        np.savez_compressed(args.output / f"level-{level}.npz", **arrays)
        report = []
        for i, ((mode, seed), case) in enumerate(zip([m for m in modes for _ in ids], ids * len(modes), strict=True)):
            done = np.flatnonzero(arrays["done"][:, i])
            stop = int(done[0]+1) if done.size else len(traces)
            sl = slice(0, stop)
            report.append(dict(mode=mode, seed=seed, case=case, success=bool(state.success[i]), failure=int(state.failure[i]),
                elapsed_s=float(arrays["elapsed"][sl, i].sum()), max_progress=float(arrays["progress"][sl, i].max()),
                knee_action_mean=float(arrays["action"][sl, i, env.drive].mean()),
                knee_action_std=float(arrays["action"][sl, i, env.drive].std()),
                metrics=dict(zip(env.metric_names, arrays["metrics"][stop-1, i].tolist(), strict=True)),
                guard_rows=found.get(i, {}) if int(state.failure[i]) == 2 else {}))
        (args.output / f"level-{level}.json").write_text(json.dumps(dict(meta, episodes=report), indent=2, allow_nan=False))
    print(args.output)


if __name__ == "__main__":
    main()
