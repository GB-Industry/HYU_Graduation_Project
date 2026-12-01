#!/usr/bin/env python3
"""Replay the authored Native motor tape on Native or Warp."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from boulder_v1.c_landing_seed import HOVER_M, TREAD_OFFSET_M, prepare_c_landing
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, help="read-only landing-native directory (default: sibling checkout)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--warp", action="store_true", help="Replay the same motor tape on Warp and report first guard divergence")
    mode.add_argument("--live-hover", action="store_true", help="Check no-reset handoff from a motor-prepared Warp hover")
    args = parser.parse_args(argv)

    cm = build_contact_model(make_unified_layout("asymmetric_high_step"), Variant.DIRECTIONAL)
    if args.live_hover:
        import jax
        from boulder_v1.c_landing_env import CLandingEnv

        with jax.default_matmul_precision("highest"):
            env = CLandingEnv(cm, 1)
            s, ref, rate, _ = env._settled_hover()
            episode = env.bind_live_hover(env.owner, s, ref, rate, moving="RIGHT_FOOT",
                source=cm.hold_ids[env.src_id], destination=cm.hold_ids[env.target_id])
            if episode.dynamics is not s:
                raise RuntimeError("Live binding unexpectedly replaced the input physics state")
            try:
                env.reset_done(episode)
            except ValueError:
                pass
            else:
                raise RuntimeError("Live binding enabled autoreset")
            for _ in range(env.horizon_steps):
                episode = env.step(episode, env.positive_action[None])
                if bool(episode.done[0]):
                    break
            outcome = env.live_outcome(episode)
            start, end = float(s.data.time[0]), float(outcome["dynamics"].data.time[0])
            duration = float(outcome["duration_s"][0])
            if bool(outcome["operational_abort"][0]) or not bool(outcome["success"][0]) or not np.isclose(end-start,duration,atol=.0002):
                raise RuntimeError("Live hover continuation failed its outcome or continuity guard")
            print(json.dumps(dict(start_s=start, end_s=end, duration_s=duration, work_j=float(outcome["work_j"][0]),
                stamina_delta=outcome["stamina_change"][0].tolist(), stable_s=float(outcome["stable_s"][0]),
                outcome="landing_only_success", autoreset_rejected=True), indent=2))
            return 0
    seed = prepare_c_landing(cm, include_native_trace=True, artifact_dir=args.artifact_dir)
    trace = seed.native_trace
    if args.warp:
        import jax
        import jax.numpy as jp
        from boulder_v1.c_landing_env import CLandingEnv

        env = CLandingEnv(cm, 1)
        state = env.owner.reset(seed.qpos)

        @jax.jit
        def advance(s, ctrl, intent, target, phase):
            s, r = env.owner._step_impl(s, ctrl[None], intent[None], target[None], "hybrid")
            # The Native tape settles into the hover envelope during phase 0;
            # enforce three supports/no touch then, and tread alignment after.
            reason, loaded, touch, normal, tangent, slip, retained_slip = jax.lax.cond(
                phase == 0, lambda: env._guard(s, r, hover=True), lambda: env._guard(s, r))
            center, _ = env._sole(s.data)
            return s, (reason[0], loaded[0], touch[0], env._gap(s.data, env.target_id)[0],
                       (center[0]-env.origin)@env.rot, normal[0], tangent[0], slip[0], retained_slip[0], s.bad[0])

        max_qpos_error = 0.
        first_touch = first_load = None
        for i, args in enumerate(zip(trace["ctrl"], trace["intent"], trace["grip_target"], trace["phase"], strict=True)):
            state, values = advance(state, *(jp.asarray(x) for x in args))
            reason, loaded, touch, gap, center, norm, tang, slip, retained_slip, bad = jax.device_get(values)
            max_qpos_error = max(max_qpos_error, float(np.abs(np.asarray(state.data.qpos[0])-trace["qpos"][i]).max()))
            if touch and first_touch is None:
                first_touch = i+1
            if loaded and first_load is None:
                first_load = i+1
            if reason or bad or i+1 == len(trace["ctrl"]):
                print(json.dumps(dict(tick=i+1, native_phase=int(args[-1]), reason=int(reason), bad=bool(bad), gap_m=float(gap), tread_xyz_m=center.tolist(),
                    normal_mps=float(norm), tangent_mps=float(tang), loaded_slip_mps=float(slip), retained_slip_mps=float(retained_slip),
                    first_touch_tick=first_touch, first_load_tick=first_load, max_qpos_max_abs=max_qpos_error), indent=2))
                return 0
    env = NativeContactEnv(cm, seed.qpos)
    m, d = env.model, env.data
    rf = 3
    g = int(cm.limb_geoms[rf])
    feet = np.array([cm.source[2], cm.destinations[rf]])
    h = int(cm.hold_geoms[feet[1]])
    sole = d.geom_xmat[g].reshape(3, 3)
    center = d.geom_xpos[g] - m.geom_size[g, 2] * sole[:, 2]
    center_local = seed.tread_rotation.T @ (center - seed.tread_origin)
    gap = mujoco.mj_geomDistance(m, d, g, h, 1., None)
    np.testing.assert_allclose(center_local, np.array(TREAD_OFFSET_M) + (0., 0., HOVER_M), rtol=0., atol=2e-7)
    np.testing.assert_allclose(sole, seed.tread_rotation, rtol=0., atol=2e-7)
    np.testing.assert_allclose(gap, HOVER_M, rtol=0., atol=2e-7)

    qpos_error = qvel_error = 0.
    for i, (ctrl, intent, target) in enumerate(zip(trace["ctrl"], trace["intent"], trace["grip_target"], strict=True)):
        step = env.step(ctrl, intent, target)
        epochs = step.applied, step.endpoint, step.current
        support = np.stack([e.foot_support[np.arange(2), feet] for e in epochs])
        hands = np.stack([e.hand_hold for e in epochs])
        if (step.release_reason.any() or not all(e.grip_valid.all() for e in epochs)
                or not np.array_equal(support, trace["foot_support"][i])
                or not np.array_equal(hands, trace["hand_hold"][i])):
            raise RuntimeError(f"Native motor tape contact mismatch at tick {i + 1}")
        qpos_error = max(qpos_error, np.max(np.abs(d.qpos - trace["qpos"][i])))
        qvel_error = max(qvel_error, np.max(np.abs(d.qvel - trace["qvel"][i])))

    dwell_ticks = round(.5 / env.dt)
    if not (np.isclose(d.time, trace["time"][-1], rtol=0., atol=1e-12)
            and qpos_error <= 1e-10 and qvel_error <= 1e-10
            and trace["foot_support"][-dwell_ticks:].all()):
        raise RuntimeError(f"Native motor tape state mismatch: max qpos {qpos_error:g}, qvel {qvel_error:g}")
    print(json.dumps(dict(backend="MuJoCo Native CPU", mujoco=mujoco.__version__, steps=len(trace["time"]),
                          dt_s=env.dt, final_time_s=d.time, initial_gap_m=gap,
                          initial_sole_center_tread_m=center_local.tolist(),
                          max_qpos_error=qpos_error, max_qvel_error=qvel_error,
                          four_contact_dwell_s=dwell_ticks * env.dt), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
