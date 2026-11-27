#!/usr/bin/env python3
"""Matched Native/Warp short physics qualifications (no learner, no injected forces)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.runtime import IMPEDANCE_GAINS
from boulder_v1.schema import ClimberProfile, Limb
from boulder_v1.unified_body import BODY_PROFILES, Variant, measure_body
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import UNIFIED_LAYOUT_NAMES, make_unified_layout
from boulder_v1.unified_native import NativeContactEnv
from boulder_v1.unified_preparation import prepare_unified_source
from boulder_v1.whole_body_reference import solve_whole_body_reference


@dataclass(frozen=True)
class MotorMap:
    names: tuple
    qadr: np.ndarray
    vadr: np.ndarray
    limits: np.ndarray
    gear: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    arms: np.ndarray
    legs: np.ndarray

    @classmethod
    def from_model(cls, m):
        j = m.actuator_trnid[:, 0]
        names = tuple(m.joint(i).name for i in j)
        cat = tuple(n.removeprefix("left_").removeprefix("right_").split("_")[0] for n in names)
        kp, kd = np.array([IMPEDANCE_GAINS.get(c, (18., 1.5)) for c in cat]).T
        return cls(names, m.jnt_qposadr[j], m.jnt_dofadr[j], m.jnt_range[j], m.actuator_gear[:, 0], kp, kd,
                   np.isin(cat, ("shoulder", "elbow", "forearm", "wrist")), np.isin(cat, ("hip", "knee", "ankle")))


def _commanded_plan(cm, pose, ff, motors, task, settle, action, moving):
    """Prepare bounded open-loop pose commands and motor-only support feedforward."""
    dt, m = cm.native.opt.timestep, cm.native
    n0, n1 = round(settle / dt), round(action / dt)
    n = n0 + (0 if task == "rest" else n1)
    angles = np.broadcast_to(pose[motors.qadr], (n, m.nu)).copy()
    torque = np.broadcast_to(ff, angles.shape).copy()
    intent = np.zeros((n, 2), dtype=np.int32)
    target = np.broadcast_to(cm.source[:2], intent.shape).astype(np.int32).copy()
    intent[0] = 1
    if task == "rest":
        return (angles, torque, intent, target), None
    limb = tuple(Limb)[moving]
    contact = dict(cm.layout.scene.start_configuration)
    contact.pop(limb)
    profile = cm.profile if isinstance(cm.profile, ClimberProfile) else ClimberProfile("qualification")
    error = None
    try:
        alloc = estimate_support_torques(m, cm.layout.scene, profile, pose, contact,
                                       allocation_mode="constrained", motor_reserve_fraction=.1,
                                       nominal_feet_fraction=.65 if limb.is_foot else .8)
        next_ff = np.array([alloc["torques_Nm"][name] for name in motors.names])
    except ValueError as e:
        next_ff = None
        error = f"three-contact allocation unresolved: {e}"

    t = np.arange(n1) * dt
    # Reserve the first 0.35 s for motor-only redistribution. Actual liftoff
    # and separation are independently scored; a command never counts as either.
    blend = np.clip(t / .35, 0., 1.)
    if next_ff is not None:
        torque[n0:] += blend[:, None] * (next_ff - ff)
    if limb.is_hand:
        intent[n0 + round(.35 / dt):, moving] = -1
    if task == "shift":
        intent[n0:, :] = 0
        return (angles, torque, intent, target), error

    d = mujoco.MjData(m)
    d.qpos[:] = pose
    mujoco.mj_kinematics(m, d)
    frames = {}
    for i, l in enumerate(Limb):
        rot = d.site_xmat[cm.limb_sites[i]].reshape(3, 3) if l.is_hand else d.geom_xmat[cm.limb_geoms[i]].reshape(3, 3)
        frames[l] = Frame(tuple(d.site_xpos[cm.limb_sites[i]]), tuple(map(tuple, rot)))
    root = Frame(tuple(pose[:3]), tuple(map(tuple, d.xmat[m.body("climber_root").id].reshape(3, 3))))
    waist = {key: float(pose[m.joint(key).qposadr[0]]) for key in motors.names[:3]}
    source = cm.layout.scene.start_configuration[limb]
    goal = cm.layout.destinations[limb]
    old = frames[limb]
    destination = canonical_geometry(cm.layout.scene.region(goal))
    if task == "transfer":
        final = destination.hand_frame if limb.is_hand else destination.foot_frame
        offset = np.asarray(final.normal) * (-.00002 if limb.is_hand and cm.variant is Variant.DIRECTIONAL else 0.)
        if limb.is_foot:
            offset += np.asarray(final.rotation) @ (0., .01, -.000005)
        final = Frame(tuple(np.asarray(final.position) + offset), final.rotation)
    else:
        delta = (0., -.018, 0.) if limb.is_hand else tuple(.025 * np.asarray(destination.foot_frame.normal))
        final = Frame(tuple(np.asarray(old.position) + delta), old.rotation)
    pos = np.asarray(old.position)
    apex = Frame(tuple(pos + ((0., -.032, 0.) if limb.is_hand else (0., -.025, .045))), old.rotation)
    knot_times = [.35, .90, 1.65] if task == "transfer" else [.35, 1.10]
    targets = (apex, final) if task == "transfer" else (final,)
    q = pose
    keys = [angles[0]]
    for frame in targets:
        try:
            solved = solve_whole_body_reference(m, cm.layout.scene, profile, q,
                        cm.layout.scene.start_configuration, root_target=root, waist_target=waist,
                        support_frames=frames if limb.is_hand else {**frames, limb: frame},
                        hand_targets={limb: frame} if limb.is_hand else None,
                        allowed_hand_holds={limb: (source, goal)} if limb.is_hand else None,
                        max_iterations=80, tolerance=2e-6)
        except ValueError as e:
            return (angles, torque, intent, target), f"motion IK setup rejected: {e}"
        if not solved.converged:
            return (angles, torque, intent, target), f"motion IK unresolved: {solved.reason}"
        q = np.asarray(solved.qpos)
        keys.append(q[motors.qadr])
    # Time each cubic reference against the 0.5 rad/s and 2 rad/s^2 bounds.
    intervals = np.maximum(np.diff(knot_times), 3.0 * np.max(np.abs(np.diff(keys, axis=0)), axis=1))
    intervals = np.maximum(intervals, np.sqrt(3.0 * np.max(np.abs(np.diff(keys, axis=0)), axis=1)))
    knot_times = np.r_[knot_times[0], knot_times[0] + np.cumsum(intervals)]
    for a, b, ka, kb in zip(knot_times[:-1], knot_times[1:], keys[:-1], keys[1:]):
        u = np.clip((t - a) / (b - a), 0., 1.)
        angles[n0:] += (u * u * (3. - 2. * u))[:, None] * (kb - ka)
    if limb.is_hand and task == "transfer":
        intent[n0 + round((knot_times[-1] + .05) / dt):, moving] = 1
        target[n0:, moving] = cm.destinations[moving]
    if t[-1] < knot_times[-1]:
        error = f"bounded reference exceeds test horizon: {knot_times[-1]:.3f} s"
    return (angles, torque, intent, target), error


def _metrics(xp, cm, motors, qp, qv, a, b, ctrl, result, bad, outside, moving, target, gap):
    ls, src = xp.arange(4), xp.asarray(cm.source)
    hold = xp.where(target >= 0, target, src)
    hf = xp.minimum(a.contacts.normal_N, b.contacts.normal_N)
    ht = xp.maximum(a.contacts.slip_mps, b.contacts.slip_mps)
    normal, slip = hf[ls, hold], ht[ls, hold]
    both = (a.foot_support & b.foot_support)[xp.arange(2), hold[2:]]
    hands = ((a.hand_hold == hold[:2]) & (b.hand_hold == hold[:2]) & a.grip_valid & b.grip_valid)
    support = xp.concatenate((hands, both))
    support &= xp.logical_not(bad) & xp.logical_not(outside)
    # Force signs: equality and collision here act on the limb, not on the hold.
    act = -b.load_world
    reaction = xp.concatenate((act, b.collision_world[ls[2:], hold[2:]]))
    rom = xp.maximum(motors.limits[:, 0] - qp[motors.qadr], qp[motors.qadr] - motors.limits[:, 1]).max()
    torque = ctrl * motors.gear
    return dict(support=support, normal=normal, slip=slip, reaction=reaction, grip=act, qpos=qp, qvel=qv,
                power=xp.abs(torque * qv[motors.vadr]), effort2=ctrl**2, utilization=xp.abs(ctrl).max(),
                region=b.contacts.regions_N[ls, hold], bad=bad, outside=outside, rom=rom,
                acquired=result.acquired, eligible=result.eligible if hasattr(result, "eligible") else
                xp.asarray([c is not None and c.eligible for c in result.candidate]),
                trial=result.trial_reason, release=result.release_reason,
                separated=((gap > .0002) & (a.manifold_count[moving, src[moving]] == 0)
                           & (b.manifold_count[moving, src[moving]] == 0)
                           & (xp.linalg.norm(a.collision_world[moving, src[moving]]) <= 1.)
                           & (xp.linalg.norm(b.collision_world[moving, src[moving]]) <= 1.)
                           & ((moving >= 2) | (a.hand_hold[min(moving, 1)] < 0))))


def _native(cm, motors, pose, vel, plan, moving, task, frame_fn=None):
    env = NativeContactEnv(cm, pose, vel)
    results = []
    r = cm.source.copy()
    if task == "transfer":
        r[moving] = cm.destinations[moving]
    allowed = {frozenset((cm.limb_geoms[j], cm.hold_geoms[h])) for holds in (cm.source, r) for j, h in enumerate(holds)}
    for i, (angle, torque, intent, target) in enumerate(zip(*plan)):
        ctrl = np.clip((motors.kp * (angle - env.data.qpos[motors.qadr]) - motors.kd * env.data.qvel[motors.vadr] + torque) / motors.gear, -1., 1.)
        step = env.step(ctrl, intent, target)
        bad = bool((step.applied.loaded_pairs | step.endpoint.loaded_pairs | step.current.loaded_pairs) - allowed)
        gap = mujoco.mj_geomDistance(env.model, env.data, int(cm.limb_geoms[moving]), int(cm.hold_geoms[cm.source[moving]]), 1., None)
        row = _metrics(np, cm, motors, env.data.qpos, env.data.qvel, step.applied, step.current,
                       ctrl, step, False, bool(bad), moving, r, gap)
        results.append({k: np.array(v, copy=True) for k, v in row.items()})
        if frame_fn is not None:
            frame_fn(i, env, step)
    return {k: np.stack([r[k] for r in results]) for k in results[0]}


def _gpu(cm, motors, pose, vel, plan, moving, task, worlds, mode, graph_mode):
    import jax
    import jax.numpy as jp
    from boulder_v1.unified_gpu import WarpContactEnv

    env = WarpContactEnv(cm, worlds, graph_mode=graph_mode)
    s = env.reset(pose, vel)
    scoring = cm.source.copy()
    if task == "transfer":
        scoring[moving] = cm.destinations[moving]
    permitted = np.eye(len(cm.hold_ids), dtype=bool)[scoring] | np.eye(len(cm.hold_ids), dtype=bool)[cm.source]
    target_score = jp.asarray(scoring)
    trace = tuple(jp.asarray(a) for a in plan)

    def tick(s, command):
        angle, torque, intent, target = command
        ctrl = jp.clip((motors.kp * (angle - s.data.qpos[:, motors.qadr]) - motors.kd * s.data.qvel[:, motors.vadr]
                        + torque) / motors.gear, -1., 1.)
        if mode == "continuous":
            intent = intent.astype(jp.float32)
        s, result = env._step(s, ctrl, jp.broadcast_to(intent, (worlds, 2)), jp.broadcast_to(target, (worlds, 2)), mode=mode)
        gap = env.gap(s.data, jp.broadcast_to(cm.source, (worlds, 4)), jp.arange(4))[:, moving]
        a, b = result.applied, result.current
        outside = a.loaded_other | b.loaded_other | result.endpoint.loaded_other
        for epoch in (a, result.endpoint, b):
            outside |= jp.any((jp.linalg.norm(epoch.collision_world, axis=-1) > 1e-6) & ~permitted, axis=(1, 2))
        row = jax.vmap(lambda q, v, a, b, u, r, z, o, g:
                       _metrics(jp, cm, motors, q, v, a, b, u, r, z, o, moving, target_score, g))(
                           s.data.qpos, s.data.qvel, a, b, ctrl, result, s.bad, outside, gap)
        return s, row

    scan = jax.jit(lambda state, xs: jax.lax.scan(tick, state, xs))
    begin = perf_counter()
    _, rows = jax.block_until_ready(scan(s, trace))
    cold_s = perf_counter() - begin
    begin = perf_counter()
    _, rows = jax.block_until_ready(scan(s, trace))
    warm_s = perf_counter() - begin
    out = {k: np.asarray(value) for k, value in rows.items()}
    return out, {"cold_s": cold_s, "warm_s": warm_s, "world_intervals_s": worlds * len(plan[0]) / warm_s}


def _summary(data, cm, motors, settle, task, moving, pose):
    dt = cm.native.opt.timestep
    start = round(settle / dt)
    settled = np.arange(len(data["qpos"])) >= max(0, start - round(.5 / dt))
    ready = ((np.linalg.norm(data["qvel"][:, :3], axis=-1) <= .02)
             & (np.linalg.norm(data["qvel"][:, 3:6], axis=-1) <= .05)
             & (np.max(np.abs(data["qvel"][:, motors.vadr]), axis=-1) <= .1) & (data["rom"] <= 1e-6))
    need = data["support"][:, np.arange(4) != moving].all(axis=1)
    separated = data["separated"] & need
    if task == "rest":
        actual = settled & ready & data["support"].all(axis=1)
    elif task == "shift":
        change = np.linalg.norm(data["reaction"] - data["reaction"][start - 1], axis=-1).max(axis=1)
        actual = ((np.arange(len(ready)) >= start + round(.35 / dt)) & ready
                  & data["support"].all(axis=1) & (change >= 10.))
    elif task == "unload":
        actual = (np.arange(len(ready)) >= start) & ready & separated
    else:
        actual = (np.arange(len(ready)) >= start) & ready & data["support"].all(axis=1) & np.maximum.accumulate(separated)
    run = 0
    best = 0
    for v in actual:
        run = (run + 1) * int(v)
        best = max(best, run)
    last = -1
    end = data["qpos"][last]
    root_drift = np.linalg.norm(data["qpos"][:, :3] - pose[:3], axis=-1)
    def arr(a):
        a = np.asarray(a)
        return (a.round(8) if a.dtype.kind == "f" else a).tolist()
    q0, q1 = pose[3:7], end[3:7]
    return dict(qualified=bool(best >= round(.50 / dt)), best_continuous_s=best * dt,
                duration_s=len(data["qpos"]) * dt, source_captures=arr(data["acquired"][0]),
                capture_eligible_counts=arr(data["eligible"].sum(axis=0)),
                acquisitions=arr(data["acquired"].sum(axis=0)),
                release_codes=arr(np.unique(data["release"])), trial_codes=arr(np.unique(data["trial"])),
                separated_with_support_intervals=int(separated.sum()), support_counts=arr(data["support"].sum(axis=0)),
                endpoint_reaction_N=arr(data["reaction"][last]), initial_reaction_N=arr(data["reaction"][0]),
                peak_normal_N=arr(data["normal"].max(axis=0)), peak_slip_mps=arr(data["slip"].max(axis=0)),
                endpoint_regions_N=arr(data["region"][last]), root_drift_m=float(root_drift.max()),
                root_final_position_m=arr(end[:3]), root_final_rotation_wxyz=arr(q1),
                root_angle_change_deg=float(np.rad2deg(2. * np.arccos(np.clip(abs(q0 @ q1), 0., 1.)))),
                peak_rom_excess_rad=float(max(0., data["rom"].max())), peak_motor_utilization=float(data["utilization"].max()),
                absolute_work_J=float(data["power"].sum() * dt), arm_effort_s=float(data["effort2"][:, motors.arms].sum() * dt),
                leg_effort_s=float(data["effort2"][:, motors.legs].sum() * dt),
                outside_contact_intervals=int(data["outside"].sum()), invalid_intervals=int(data["bad"].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native", "warp"), default="native")
    parser.add_argument("--variant", choices=[v.value for v in Variant], action="append")
    parser.add_argument("--layout", choices=UNIFIED_LAYOUT_NAMES, action="append")
    parser.add_argument("--profile", choices=tuple(BODY_PROFILES), default="baseline")
    parser.add_argument("--dt", type=float, choices=(.001, .002), default=.002)
    parser.add_argument("--task", choices=("rest", "shift", "unload", "transfer"), default="rest")
    parser.add_argument("--moving", choices=[l.value for l in Limb], default=Limb.LEFT_HAND.value)
    parser.add_argument("--settle", type=float, default=2.5)
    parser.add_argument("--action", type=float, default=3.)
    parser.add_argument("--perturb", action="store_true", help="+0.5 mm root X, +0.01 m/s root Z at reset")
    parser.add_argument("--worlds", type=int, default=12)
    parser.add_argument("--mode", choices=("hybrid", "continuous"), default="hybrid")
    parser.add_argument("--graph-mode", choices=("warp", "staged"), default="staged")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 1. <= args.settle <= 12. or not 1. <= args.action <= 12.:
        parser.error("settle/action must be bounded to [1, 12] seconds")
    i = list(Limb).index(Limb(args.moving))
    rows = []
    for name in args.layout or ["compact_anchor"]:
        for version in args.variant or [v.value for v in Variant]:
            v = Variant(version)
            if v is Variant.TRACK_A and args.profile != "baseline":
                parser.error("the Track A comparator only uses its baseline profile")
            cm = build_contact_model(make_unified_layout(name), v, None if v is Variant.TRACK_A else BODY_PROFILES[args.profile], timestep=args.dt)
            p = prepare_unified_source(cm)
            row = dict(variant=version, layout=name, timestep=args.dt, task=args.task, moving=args.moving,
                       profile=args.profile, body=measure_body(cm.native), model_sha256=cm.model_sha256,
                       preparation_failure=p.failure_reason)
            rows.append(row)
            if p.failure_reason:
                continue
            motors = MotorMap.from_model(cm.native)
            pose = np.asarray(p.qpos)
            vel = np.zeros(cm.native.nv)
            plan, note = _commanded_plan(cm, pose, np.asarray(p.torque_ff), motors, args.task, args.settle, args.action, i)
            row["planner_warning"] = note
            if args.perturb:
                pose = pose.copy()
                pose[0] += .0005
                vel[2] = .01
            if args.backend == "native":
                data = _native(cm, motors, pose, vel, plan, i, args.task)
                summaries = [_summary(data, cm, motors, args.settle, args.task, i, pose)]
            else:
                data, row["timing_not_ppo"] = _gpu(cm, motors, pose, vel, plan, i, args.task, args.worlds, args.mode, args.graph_mode)
                summaries = [_summary({k: a[:, w] for k, a in data.items()}, cm, motors, args.settle, args.task, i, pose)
                             for w in range(args.worlds)]
            row.update(result=summaries[0], worlds=len(summaries), n_qualified=sum(d["qualified"] for d in summaries))
    text = json.dumps(dict(backend=args.backend, perturbed=args.perturb, grip_interface=args.mode, graph_mode=args.graph_mode,
                           mujoco=mujoco.__version__, rows=rows), indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
