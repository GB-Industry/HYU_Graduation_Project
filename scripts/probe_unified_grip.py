#!/usr/bin/env python3
"""Physical Native/Warp grip regression on an isolated hand, not a climbing task."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_gpu import WarpContactEnv
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv, ReleaseReason


def rig(dt):
    source = build_contact_model(make_unified_layout("compact_anchor"), "directional-v1", timestep=dt)
    xml = f'''<mujoco>
      <option timestep="{dt}" gravity="0 0 0" integrator="implicitfast"/>
      <default><geom type="box" size=".05 .05 .05" condim="1"/></default>
      <worldbody>
        <body name="hold"><geom name="ball" type="sphere" size=".1" margin=".0005"/></body>
        <body name="hand" pos="0 0 .1499"><freejoint/>
          <inertial pos="0 0 0" mass="1" diaginertia=".05 .05 .05"/>
          <geom name="lh"/>
          <site name="end"/><site name="capture" zaxis="0 0 -1"/>
        </body>
        <geom name="rh" pos="2 0 0"/><geom name="lf" pos="3 0 0"/><geom name="rf" pos="4 0 0"/>
      </worldbody>
      <equality><connect body1="hand" body2="hold" anchor="0 0 0" active="false"
                 solref=".004 1" solimp=".99 .99 .001"/></equality>
    </mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml)
    limbs = np.array([m.geom(g).id for g in ("lh", "rh", "lf", "rf")])
    end, capture = m.site("end").id, m.site("capture").id
    # Accelerated clocks make the short diagnostic resolvable in float32; none
    # of the environment presets use these faster rates.
    rules = replace(source.rules, fatigue_rate=.5, recovery_rate=.5)
    return replace(source, native=m, xml=xml, rules=rules, hold_ids=("ball",), limb_geoms=limbs,
                   limb_bodies=m.geom_bodyid[limbs], limb_sites=np.array([end, end, end, end]),
                   capture_sites=np.array([capture, capture]), hold_geoms=np.array([m.geom("ball").id]),
                   eq_lookup=np.array([[0], [-1]]), eq_hands=np.array([0]), eq_holds=np.array([0]),
                   eq_bodies=np.array([[m.body("hand").id, m.body("hold").id]]),
                   stepable=np.array([False]), foot_normals=np.array([[0., 0., 1.]]),
                   pull_local=np.array([[1., 0., 0.]]), cone_cos=np.array([.8]), capacity=np.array([200.]),
                   source=np.array([0, -1, -1, -1]), destinations=np.array([0, -1, -1, -1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dt", type=float, choices=(.001, .002), default=.002)
    p.add_argument("--mode", choices=("continuous", "hybrid"), default="hybrid")
    args = p.parse_args()
    cm = rig(args.dt)
    n = 5
    target = np.tile([0, -1], (n, 1)).astype(np.int32)
    request = np.array([[1, 0], [1, 0], [1, 0], [1, 0], [0, 0]], dtype=np.int32)
    q = np.stack([cm.native.qpos0] * n)
    q[:2, 0] = [-.02, .03]
    q[2, 2] += .0005  # speculative positive gap
    v = np.zeros((n, cm.native.nv))
    v[3, 2] = .01  # separating, not approaching
    env = WarpContactEnv(cm, n)
    s = env.reset(q, v)
    native = [NativeContactEnv(cm, qi, vi) for qi, vi in zip(q, v)]
    hand = cm.native.body("hand").id
    expected = [True, True, False, False, False]

    def gpu_tick(s, request, fx):
        f = jp.zeros_like(s.data.xfrc_applied).at[:, hand, 0].set(fx)
        s = s._replace(data=s.data.replace(xfrc_applied=f))
        cmd = jp.asarray(request, dtype=jp.float32 if args.mode == "continuous" else jp.int32)
        return env.step(s, jp.zeros((n, 0)), cmd, jp.asarray(target), mode=args.mode)

    def native_tick(request, fx):
        for world, force, intent, hold in zip(native, fx, request, target):
            world.data.xfrc_applied[hand, 0] = force
        return [world.step([], intent, hold) for world, intent, hold in zip(native, request, target)]

    positive = [80., 80., 0., 0., 0.]
    s, result = gpu_tick(s, request, positive)
    ref = native_tick(request, positive)
    np.testing.assert_array_equal(np.asarray(result.acquired)[:, 0], expected)
    np.testing.assert_array_equal([r.acquired[0] for r in ref], expected)
    anchors = np.asarray(s.anchors).copy()
    np.testing.assert_allclose(anchors[:2, 0, 0], [.02, -.03], atol=3e-6)
    np.testing.assert_allclose(anchors[:, 0], [w.model.eq_data[0] for w in native], atol=3e-6)
    nf = np.array([r.applied.equality_world[0] for r in ref])
    np.testing.assert_allclose(result.applied.equality_world[:, 0], nf, atol=.01)
    np.testing.assert_allclose(result.applied.load_world[:, 0], [r.applied.load_world[0] for r in ref], atol=.01)
    assert (nf[:2, 0] < -30.).all()

    with TemporaryDirectory() as temp:
        path = Path(temp) / "anchors.npz"
        env.save_snapshot(path, s)
        restored = env.load_snapshot(path)
    for field in env._SNAP_CONTACT:
        np.testing.assert_array_equal(getattr(restored, field), getattr(s, field))
    np.testing.assert_array_equal(restored.data.eq_active, s.data.eq_active)
    np.testing.assert_array_equal(restored.data.qpos, s.data.qpos)
    np.testing.assert_array_equal(restored.data.time, s.data.time)

    maintain = np.zeros_like(request)
    wrong = [-80., 80., 0., 0., 0.]
    replay, _ = gpu_tick(restored, maintain, wrong)
    for tick in range(round(cm.rules.directional_patience_s / args.dt)):
        s, result = gpu_tick(s, maintain, wrong)
        if tick == 0:
            np.testing.assert_allclose(replay.data.qpos, s.data.qpos, atol=2e-6)
        ref = native_tick(maintain, wrong)
        np.testing.assert_array_equal(result.release_reason, [r.release_reason for r in ref])
        np.testing.assert_allclose(s.stamina, [r.stamina for r in ref], atol=2e-6)
        assert bool(result.release_reason[0, 0]) == (tick + 1 == round(cm.rules.directional_patience_s / args.dt)), (
            tick, np.asarray(result.release_reason), np.asarray(s.violation_s), np.asarray(result.applied.load_world))
    assert int(result.release_reason[0, 0]) == ReleaseReason.DIRECTION
    assert list(np.asarray(s.active_eq)[:2, 0]) == [-1, 0]
    np.testing.assert_array_equal(s.anchors, anchors)
    before = np.asarray(s.stamina).copy()
    s, result = gpu_tick(s, request, [0., 80., 0., 0., 0.])
    assert not bool(result.eligible[0, 0])  # cooldown
    assert float(s.stamina[0, 0]) > before[0, 0] and float(s.stamina[1, 0]) < before[1, 0]
    assert not bool(jp.any(s.bad))
    print(json.dumps(dict(timestep=args.dt, intent_mode=args.mode, qualified_capture=expected,
                          first_equality_on_hand_N=nf.tolist(), anchor_x_hand_local=anchors[:2, 0, 0].tolist(),
                          directional_release_s=(tick + 1) * args.dt, fatigue_before=before[:2, 0].tolist(),
                          fatigue_after=np.asarray(s.stamina)[:2, 0].tolist(), snapshot_round_trip=True)))


if __name__ == "__main__":
    main()
