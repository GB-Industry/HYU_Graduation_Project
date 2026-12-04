#!/usr/bin/env python3
"""Matched loaded controller interventions and actual-state traces; no learner updates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.c_goal_env import CGoalEnv, LOAD, RATE
from boulder_v1.c_goal_tasks import build_fixture
from boulder_v1.contact_curriculum import INTEGRATION_FIELDS


def run(layout, profile, output):
    cm, fixture = build_fixture(layout, profile)
    groups = [("shift-feedback", 0, 0, {}), ("shift-opposite", 0, 1, {}),
              ("same-start-hold", 0, 0, {RATE: -1.}),
              ("pelvis-left", 0, 0, {RATE: -1., 28: -.65}), ("pelvis-right", 0, 0, {RATE: -1., 28: .65}),
              ("pelvis-up", 0, 0, {RATE: -1., 30: .7}), ("yaw", 0, 0, {RATE: -1., 33: .7}),
              ("load-bias", 0, 0, {RATE: -1., LOAD: 1.}), ("rise", 1, 0, {}), ("rise-far", 1, 1, {}),
              ("heel", 2, 0, {}), ("heel-far", 2, 1, {}), ("unload", 3, 0, {}), ("unload-far", 3, 1, {}),
              ("transfer", 4, 0, {}), ("transfer-load-bias", 4, 0, {LOAD: 1.})]
    env = CGoalEnv(cm, len(groups), fixture=fixture, distribution="mixed", difficulty=4)
    initial = env.initial()
    d = initial.dynamics
    at_start = jax.jit(env.owner.measure)(d.data, d.active_eq, d.data.qvel)
    initial = jax.jit(env._start)(d, at_start, env.keys, jp.asarray([2*f+l for _, f, l, _ in groups]))
    raw = np.zeros((env.n, env.action_size), np.float32)
    for i, (_, _, _, command) in enumerate(groups):
        for j, x in command.items():
            raw[i, j] = x
    action = jp.asarray(raw)
    def frame(state):
        data = state.dynamics.data
        return jax.device_get(dict(qpos=data.qpos, qvel=data.qvel, time=data.time, anchors=state.dynamics.anchors,
            eq_active=data.eq_active, case=state.goal.case, reference=state.reference, current_action=action,
            fatigue=state.dynamics.stamina, reward=state.reward, work_j=state.episode_metrics[:, 20],
            episode_metrics=state.episode_metrics, **env.trace_fields(state)))
    state = initial
    traces = [frame(state)]
    stops = np.zeros(env.n, int)
    isolation = False
    for i in range(env.horizon_steps):
        state = env.step(state, action)
        traces.append(frame(state))
        done, abort = jax.device_get((state.done, state.operational_abort))
        if abort.any():
            raise RuntimeError("Nonphysical abort during goal intervention")
        stops[(stops == 0) & done] = i+1
        if done.any() and not done.all() and not isolation:
            reset = jax.jit(env.reset_done)(state)
            live = ~done
            assert not bool(reset.operational_abort.any())
            for k in INTEGRATION_FIELDS:
                np.testing.assert_array_equal(getattr(state.dynamics.data, k)[live], getattr(reset.dynamics.data, k)[live])
            for a, b in zip(jax.tree.leaves(state[1:]), jax.tree.leaves(reset[1:]), strict=True):
                np.testing.assert_array_equal(a[live], b[live])
            assert not np.array_equal(state.goal.key[done], reset.goal.key[done])
            isolation = True
        if done.all():
            break
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for i, (name, _, _, _) in enumerate(groups):
        end = stops[i] if stops[i] else len(traces)-1
        path = output / name
        path.mkdir()
        (path / "model.xml").write_text(cm.xml)
        data = {k: np.stack([t[k][i] for t in traces[:end+1]]) for k in traces[0]}
        np.savez_compressed(path / "unified-trace.npz", **data)
        summaries.append(dict(name=name, case=int(state.goal.case[i]), success=bool(state.success[i]),
            failure=int(state.failure[i]), elapsed_s=float(data["time"][-1]-data["time"][0]),
            start_normal_n=data["normal_load_N"][0].tolist(), metrics=dict(zip(env.metric_names,
                data["episode_metrics"][-1].tolist(), strict=True))))
    report = dict(admission=env.curriculum_report, mixed_reset_isolation=isolation, episodes=summaries, optimizer_updates=0)
    (output / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))


def sequence(output, order):
    cm, fixture = build_fixture("compact_anchor", "baseline")
    env = CGoalEnv(cm, 1, fixture=fixture, distribution="mixed", difficulty=2)
    cold = env.initial().dynamics
    epoch = jax.jit(env.owner.measure)(cold.data, cold.active_eq, cold.data.qvel)
    plans = {"shift-rise": (("shift", 0), ("rise", 2)), "rise-heel": (("rise", 2), ("heel", 4))}
    (first, first_case), (second, second_case) = plans[order]
    state = jax.jit(env._start)(cold, epoch, env.keys, jp.array([first_case]))
    action = env.positive_action[None, :]
    rows, frames = [], []
    def frame(s):
        d = s.dynamics.data
        return jax.device_get(dict(qpos=d.qpos[0], time=d.time[0], anchors=s.dynamics.anchors[0],
            eq_active=d.eq_active[0], case=s.goal.case[0], **{k: x[0] for k, x in env.trace_fields(s).items()}))
    frames.append(frame(state))
    for task, next_case in ((first, second_case), (second, None)):
        t = float(state.dynamics.data.time[0])
        for _ in range(env.horizon_steps):
            state = env.step(state, action)
            frames.append(frame(state))
            if bool(state.done[0]):
                break
        result = env.live_outcome(state)
        rows.append(dict(task=task, success=bool(result["success"][0]), failure=int(result["failure"][0]), start_s=t,
            end_s=float(state.dynamics.data.time[0]), metrics=dict(zip(env.metric_names, np.asarray(state.episode_metrics[0]).tolist()))))
        if not rows[-1]["success"] or next_case is None:
            break
        previous = state
        state = env.continue_episode(previous, [next_case])
        for k in INTEGRATION_FIELDS:
            np.testing.assert_array_equal(getattr(state.dynamics.data, k), getattr(previous.dynamics.data, k))
        for a, b in zip(state.dynamics[1:], previous.dynamics[1:], strict=True):
            np.testing.assert_array_equal(a, b)
        for k in ("reference", "rate"):
            np.testing.assert_array_equal(getattr(state, k), getattr(previous, k))
    output.mkdir(parents=True, exist_ok=False)
    (output / "model.xml").write_text(cm.xml)
    (output / "report.json").write_text(json.dumps(dict(segments=rows, physics_resets_between_segments=0), indent=2))
    np.savez_compressed(output / "unified-trace.npz", **{k: np.stack([x[k] for x in frames]) for k in frames[0]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout", default="compact_anchor")
    p.add_argument("--capability", default="baseline")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sequence", action="store_true")
    p.add_argument("--order", choices=("shift-rise", "rise-heel"), default="shift-rise")
    args = p.parse_args()
    if args.sequence:
        sequence(args.output, args.order)
    else:
        run(args.layout, args.capability, args.output)
