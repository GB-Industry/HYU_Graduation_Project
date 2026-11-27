#!/usr/bin/env python3
"""Render actual Native endpoint frames, not IK-only or projected poses."""
import argparse
import importlib
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from boulder_v1.unified_body import BODY_PROFILES, Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_preparation import prepare_unified_source
from qualify_unified_contact import MotorMap, _commanded_plan, _native


def _overlay(scene, pos, vec, color, size=.007, dot=False):
    norm = np.linalg.norm(vec)
    if norm < 1e-6 or scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    if dot:
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, [.009] * 3, pos, np.eye(3).ravel(), color)
    else:
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, [0.] * 3, [0.] * 3, np.eye(3).ravel(), color)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, size, pos, pos + vec)
    scene.ngeom += 1


def _frame_triplet(model, data, decorate=None):
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0., -.17, .97]
    camera.distance = 2.7
    frames = []
    with mujoco.Renderer(model, height=270, width=340) as r:
        for camera.azimuth, camera.elevation in ((90., -5.), (145., -15.), (5., -10.)):
            r.update_scene(data, camera, scene_option=opt)
            if decorate:
                decorate(r.scene)
            frames.append(Image.fromarray(r.render()))
    return frames


def _body_frames(variant, layout, profile, task, moving, stamp):
    cm = build_contact_model(make_unified_layout(layout), variant, profile)
    p = prepare_unified_source(cm)
    if p.failure_reason:
        raise RuntimeError(p.failure_reason)
    pose = np.asarray(p.qpos)
    motors = MotorMap.from_model(cm.native)
    plan, _ = _commanded_plan(cm, pose, np.asarray(p.torque_ff), motors, task, 2.5, 3., moving)
    frame = []

    def sample(i, env, step):
        if i != round(stamp / env.dt) - 1:
            return

        def overlay(scene):
            d = env.data
            for limb in range(4):
                for hold in range(len(cm.hold_ids)):
                    pick = step.current.contacts
                    touching = pick.count[limb, hold] > 0
                    attached = limb < 2 and step.current.hand_hold[limb] == hold
                    if not touching and not attached:
                        continue
                    at = pick.point_world[limb, hold] if touching else d.site_xpos[cm.limb_sites[limb]]
                    if attached and cm.variant is Variant.DIRECTIONAL:
                        eq = int(cm.eq_lookup[limb, hold])
                        body = int(cm.limb_bodies[limb])
                        at = d.xpos[body] + d.xmat[body].reshape(3, 3) @ env.model.eq_data[eq, :3]
                    force = step.current.collision_world[limb, hold]
                    if attached:
                        force = -step.current.load_world[limb]
                    _overlay(scene, at, np.array([1., 0., 0.]), [1., .9, .20, 1.], dot=True)
                    _overlay(scene, at, force / 1400, [.20, 1., .35, 1.])
                    if touching:
                        _overlay(scene, at, .055 * pick.normal_world[limb, hold], [.25, .8, 1., 1.])
                    if attached and cm.variant is Variant.DIRECTIONAL:
                        _overlay(scene, at, .105 * step.current.pull_world[limb], [1., .30, .8, 1.])
                if limb < 2 and cm.variant is not Variant.TRACK_A:
                    side = ("left", "right")[limb]
                    palm = d.site(f"{side}_palm")
                    _overlay(scene, palm.xpos, .06 * palm.xmat.reshape(3, 3)[:, 2], [1., .48, .15, 1.])

        frame.extend(_frame_triplet(env.model, env.data, overlay))
        score = f"links={step.current.hand_hold.tolist()}, foot support={step.current.foot_support.any(axis=1).tolist()}"
        parts = f"{variant}/{cm.profile.name} | {layout} | {task} | {stamp:.2f} s | {score}"
        frame.append(parts)

    n = round(stamp / cm.native.opt.timestep)
    _native(cm, motors, pose, np.zeros(cm.native.nv), tuple(a[:n] for a in plan), moving, task, sample)
    return frame


def _teammate_frames(path):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    if revision != "a9c6587400ad2782d8b9c5aeefa78d331283ba83":
        raise ValueError("teammate path is not at the audited source revision")
    sys.path.insert(0, str(path.resolve()))
    teammate = importlib.import_module("climber")
    model = teammate.build_model(teammate.PRESETS["baseline"], teammate.test_wall())
    d = mujoco.MjData(model)
    qpos, _ = teammate.climb_pose(model, feet=("LF", "RF"), hand_options=(("LH", "RH"),))
    d.qpos[:] = qpos
    mujoco.mj_forward(model, d)
    c = teammate.ContactModel(model, profile=teammate.PRESETS["baseline"])
    controller = teammate.PoseHold(model, qpos)
    c.update(d)
    for _ in range(1250):
        d.ctrl[:] = controller(d)
        mujoco.mj_step(model, d)
        c.update(d)
    mujoco.mj_forward(model, d)
    return [*_frame_triplet(model, d), "Teammate a9c6587 | its own wall and automatic PoseHold | 2.50 s (not matched)"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teammate", type=Path)
    args = parser.parse_args()
    a, b, c = [v.value for v in Variant]
    rows = [
        _body_frames(a, "compact_anchor", None, "rest", 0, 2.5),
        _body_frames(b, "compact_anchor", None, "rest", 0, 2.5),
        _body_frames(c, "asymmetric_high_step", BODY_PROFILES["long_limbs"], "rest", 0, 2.5),
        _body_frames(c, "compact_anchor", BODY_PROFILES["short_limbs"], "rest", 0, 2.5),
        _body_frames(c, "compact_anchor", None, "unload", 2, 5.5),
        _body_frames(c, "compact_anchor", None, "transfer", 0, 4.0),
    ]
    if args.teammate:
        rows.insert(1, _teammate_frames(args.teammate))
    sheet = Image.new("RGB", (1020, 297 * len(rows)), (23, 27, 34))
    draw = ImageDraw.Draw(sheet)
    for i, (*images, caption) in enumerate(rows):
        y = i * 297
        draw.text((10, y + 6), caption, fill=(238, 242, 245))
        for j, im in enumerate(images):
            sheet.paste(im, (340 * j, y + 27))
    sheet.save(args.out, optimize=True)
    with Image.open(args.out) as decoded:
        decoded.load()
        print(f"Decoded {decoded.size[0]} x {decoded.size[1]} {decoded.mode}: {args.out}")


if __name__ == "__main__":
    main()
