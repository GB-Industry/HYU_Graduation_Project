#!/usr/bin/env python3
"""Bounded toe-mesh cold-start diagnostic; no training or physics edits.

Run with CUDA, PYTHONPATH=src:., and isolated WARP_CACHE_PATH /
JAX_COMPILATION_CACHE_DIR (the C worktree's c-toe-warp/evals caches work).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco as mj
import numpy as np

from boulder_v1.c_foot_motion_env import CFootMotionEnv
from boulder_v1.c_landing_env import LF, RF
from boulder_v1.c_landing_seed import HOVER_M, TREAD_OFFSET_M, prepare_c_landing
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv


PREFIX = 12


def hover_runner(env):
    """The production hover loop, with batched seed coefficients and retained diagnostics."""
    owner, n = env.owner, env.n
    lf = env.targets[LF]
    target = jp.broadcast_to(jp.asarray(env.targets[:2]), (n, 2))
    z, height = jp.zeros(n), jp.full(n, HOVER_M)
    a, b = int(env.cm.collision_geoms[LF]), int(env.cm.hold_geoms[lf])
    width = 3 * 12

    def summary(epoch):
        c = epoch.contacts
        return jp.column_stack((epoch.foot_support[:, 0, lf], c.normal_N[:, LF, lf],
            c.slip_mps[:, LF, lf], epoch.manifold_count[:, LF, lf], c.count[:, LF, lf],
            epoch.grip_valid, epoch.hand_hold, epoch.landing[:, 4:7]))

    def rows(d):
        p, w, adr, valid, _, _, _ = owner._rows(d)
        g = p.contact__geom
        mask = valid & (((g[:, 0] == a) & (g[:, 1] == b)) | ((g[:, 0] == b) & (g[:, 1] == a)))
        order = jp.where(mask, jp.arange(len(w)), len(w))
        ix = jax.vmap(lambda lane: jp.sort(jp.where(w == lane, order, len(w)))[:8])(jp.arange(n))
        k = jp.minimum(ix, len(w) - 1)
        force = p.efc__force[w[k, None], jp.clip(adr[k, None] + jp.arange(4), 0, p.efc__force.shape[1]-1)]
        fn = jp.where(p.contact__dim[k] == 1, force[..., 0], force.sum(-1))
        norm = p.contact__frame[k, 0] * jp.where(g[k, 1] == a, 1., -1.)[..., None]
        point = p.contact__pos[k]
        lr = d.geom_xmat[:, env.cm.limb_geoms[LF]]
        local = (point - d.geom_xpos[:, env.cm.limb_geoms[LF], None]) @ lr
        vel = owner._velocity(d, d.qvel, w[k], owner.body[a], owner.body[b], point, point)
        slip = jp.linalg.norm(vel - jp.sum(vel*norm, axis=-1, keepdims=True)*norm, axis=-1)
        values = jp.concatenate((p.contact__dist[k, None], fn[..., None], slip[..., None],
            jp.sum(norm*lr[:, None, :, 2], -1)[..., None],
            (norm @ jp.asarray(env.cm.foot_normals[lf]))[..., None], local), axis=-1)
        return jp.where((ix < len(w))[..., None], values, 0.)

    def outside_rows(d):
        p, w, adr, valid, _, _, _ = owner._rows(d)
        g = p.contact__geom
        limbs = np.repeat(np.asarray(env.cm.collision_geoms), len(env.cm.hold_ids))
        holds = np.tile(env.cm.hold_geoms, 4)
        perm = np.asarray(env.permitted).ravel()
        pair = ((g[:, 0, None] == limbs[perm]) & (g[:, 1, None] == holds[perm])) | (
                (g[:, 1, None] == limbs[perm]) & (g[:, 0, None] == holds[perm]))
        f = p.efc__force[w[:, None], jp.clip(adr[:, None]+jp.arange(4), 0, p.efc__force.shape[1]-1)]
        fn = jp.where(p.contact__dim == 1, f[:, 0], f.sum(1))
        loaded = valid & ~pair.any(1) & (fn > 1e-6)
        value, ix = jax.vmap(lambda lane: jax.lax.top_k(jp.where((w == lane) & loaded, fn, 4.*0.), 4))(jp.arange(n))
        return jp.where((value > 0.)[..., None], jp.concatenate((g[ix], p.contact__dist[ix, None], value[..., None]), -1), 0.)

    @jax.jit
    def run(s, base, prior, ff, ticks):
        def advance(i, carry):
            dyn, ref, rate, first, calm, peak, prefix, raw, tape, first_epoch, first_raw, first_outside, speed = carry
            u = jp.minimum(i*env.dt/.5, 1.)
            # _controller uses env.base for non-RF hinges. The zero-policy trim
            # below is exactly the per-lane change to that base, never an action.
            ramp = prior + u*u*(3.-2.*u)*(ff-prior)
            trim = (base-env.base).at[:, env.leg].set(0.)
            ref, rate, invalid, ctrl = env._controller(dyn.data, ref, rate, height, z, trim, ramp)
            ctrl = jp.where(i == 0, jp.clip(prior/env.gear, env.lo, env.hi), ctrl)
            new, r = owner._step_impl(dyn, ctrl, jp.full((n, 2), i == 0, jp.int32), target, "hybrid")
            reason, *_, slip = env._guard(new, r, hover=True)
            fail = jp.where(new.bad | invalid, 4, reason)
            new_fail = (first == 0) & (fail != 0)
            first = jp.where(new_fail, (i+1)*10+fail, first)
            qualified = env._hover_pose(new.data) & env._calm(dyn.data)
            epochs = (r.applied, r.endpoint, r.current)
            for epoch in epochs:
                qualified &= ((epoch.landing[:, 4] <= np.deg2rad(2.)) & (epoch.landing[:, 5] <= .003)
                              & (epoch.landing[:, 6] <= .005))
            values = jp.concatenate([summary(e) for e in epochs], axis=1)
            raw_now = jax.lax.cond((i < PREFIX) | new_fail.any(), lambda: rows(new.data),
                                   lambda: jp.zeros((n, 8, 8)))
            outside = jax.lax.cond((new_fail & (fail == 2)).any(), lambda: outside_rows(new.data),
                                   lambda: jp.zeros((n, 4, 4)))
            prefix, raw, tape, speed = jax.lax.cond(i < PREFIX,
                lambda: (prefix.at[i].set(values), raw.at[i].set(raw_now), tape.at[i].set(ctrl),
                         speed.at[i].set(new.data.qvel)), lambda: (prefix, raw, tape, speed))
            return (new, ref, rate, first, jp.where((fail == 0) & qualified, calm+1, 0),
                    jp.maximum(peak, slip), prefix, raw, tape,
                    jp.where(new_fail[:, None], values, first_epoch), jp.where(new_fail[:, None, None], raw_now, first_raw),
                    jp.where(new_fail[:, None, None], outside, first_outside), speed)

        return jax.lax.fori_loop(0, ticks, advance, (s, base, jp.zeros_like(base), jp.zeros(n, jp.int32),
            jp.zeros(n, jp.int32), z, jp.zeros((PREFIX, n, width)), jp.zeros((PREFIX, n, 8, 8)),
            jp.zeros((PREFIX, n, len(env.names))), jp.zeros((n, width)), jp.zeros((n, 8, 8)),
            jp.zeros((n, 4, 4)), jp.zeros((PREFIX, n, env.cm.native.nv))))

    return run


def shift_sole(env, qpos, *, dz=0., pitch=0., roll=0., dy=0., right=False):
    """Single-leg scratch IK in the anatomical frame about a forefoot pivot."""
    m, cm = env.cm.native, env.cm
    d = mj.MjData(m)
    q = qpos.copy()
    side = 'right_' if right else 'left_'
    leg = [i for i, name in enumerate(env.names) if name.startswith(side)
           and any(k in name for k in ('hip', 'knee', 'ankle'))]
    g = int(cm.limb_geoms[RF if right else LF])
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    rot = d.geom_xmat[g].reshape(3, 3).copy()
    from scipy.spatial.transform import Rotation
    goal_rot = rot @ Rotation.from_rotvec([pitch, roll, 0.]).as_matrix()
    pivot = np.array([0., .055, -m.geom_size[g, 2]])
    goal = d.geom_xpos[g] + (rot-goal_rot) @ pivot + rot @ [0., dy, dz]
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(5):
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        mj.mj_jacGeom(m, d, jacp, jacr, g)
        err = Rotation.from_matrix(goal_rot @ d.geom_xmat[g].reshape(3, 3).T).as_rotvec()
        dq = np.linalg.lstsq(np.vstack((jacp, jacr))[:, env.vadr[leg]],
                            np.r_[goal-d.geom_xpos[g], err], rcond=1e-5)[0]
        q[env.qadr[leg]] += dq
    if np.max(np.abs(q-qpos)) > .15:
        raise ValueError('Single-leg pose exceeds 0.15 rad bound')
    return q


def native_prefix(cm, qpos, controls):
    env = NativeContactEnv(cm, qpos)
    lf = cm.source[LF]
    result = []
    for i, ctrl in enumerate(controls):
        r = env.step(ctrl, np.full(2, i == 0, dtype=int), cm.source[:2])
        result.append([[bool(e.foot_support[0, lf]), float(e.contacts.normal_N[LF, lf]),
                        float(e.contacts.slip_mps[LF, lf]), e.hand_hold.tolist(), e.grip_valid.tolist()]
                       for e in (r.applied, r.endpoint, r.current)])
    return result


def fit_feedforward(env, run, q, prior, ff):
    """Fit a constant hinge correction to early LF point velocities, not the guard."""
    m, cm = env.cm.native, env.cm
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_fwdPosition(m, d)
    g = int(cm.limb_geoms[LF])
    rot = d.geom_xmat[g].reshape(3, 3)
    jac = []
    for x, y in [(-.038, -.030), (.038, -.030), (-.04, .015), (.032, .060)]:
        jpnt = np.zeros((3, m.nv))
        mj.mj_jac(m, d, jpnt, None, d.geom_xpos[g] + rot @ [x, y, -.018], int(cm.limb_bodies[LF]))
        jac.extend((rot.T @ jpnt)[:2])
    basis = np.eye(m.nu)[[env.names.index(name) for name in ('left_hip_pitch', 'left_hip_roll', 'left_hip_yaw',
                                    'left_knee', 'left_ankle_pitch', 'left_ankle_roll', 'waist_pitch')]]
    base = jp.broadcast_to(jp.asarray(q)[env.qadr], (env.n, m.nu))
    reset = env.owner.reset(q)
    perturb = 1.5 * np.vstack((np.zeros(m.nu), basis))
    speed = np.asarray(run(reset, base, jp.asarray(prior+perturb), jp.asarray(ff+perturb), PREFIX)[-1])
    objective = 1000. * (speed @ np.asarray(jac).T).transpose(1, 0, 2).reshape(env.n, -1)
    jac_ff = (objective[1:] - objective[0]).T / 1.5
    ridge = .5 * np.sqrt(PREFIX)
    beta = np.linalg.lstsq(np.vstack((jac_ff, ridge*np.eye(len(basis)))),
                         np.r_[-objective[0], np.zeros(len(basis))], rcond=None)[0]
    return np.clip(beta, -12., 12.) @ basis


def wall_bias(env, q):
    """RF hinge torque direction for a virtual force away from the wall at the toe."""
    m = env.cm.native
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_fwdPosition(m, d)
    g = env.shoe
    jac = np.zeros((3, m.nv))
    point = d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ [0., .095, -.006]
    mj.mj_jac(m, d, jac, None, point, env.body)
    bias = np.zeros(m.nu)
    bias[env.leg] = -jac[1, env.vadr[env.leg]]
    return bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new ignored report path')
    parser.add_argument('--motion', action='store_true')
    parser.add_argument('--stock-seed', action='store_true', help='Run the original stock calibration on the physical toe mesh')
    parser.add_argument('--calibrate', action='store_true', help='also fit bounded hinge feedforward corrections')
    parser.add_argument('--refine', action='store_true', help='scan startup/steady corrections near the slip boundary')
    parser.add_argument('--wall', action='store_true', help='try a bounded RF hinge bias away from the wall')
    parser.add_argument('--wall-final', action='store_true', help='extend the wall-bias sweep and test RF reset offsets')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new path')
    device = jax.devices()[0]
    if device.platform not in ('gpu', 'cuda'):
        raise RuntimeError(f'Expected CUDA, found {device}')
    print(device, flush=True)
    cm = build_contact_model(make_unified_layout('asymmetric_high_step'), Variant.DIRECTIONAL, shoe='toe-v1')
    env = CFootMotionEnv(cm, 8)
    if args.stock_seed:
        # Reproduce the original admission failure without replacing the toe XML.
        env.seed = prepare_c_landing(build_contact_model(cm.layout, cm.variant))
        env.base = jp.asarray(env.seed.qpos)[env.qadr]
        env.prior, env.ff = jp.asarray(env.seed.prior), jp.asarray(env.seed.torque)
        env.tread_offset = jp.asarray(TREAD_OFFSET_M)
        env.owner.landing_frame = env.origin, env.rot, env.tread_offset[:2]
    run = hover_runner(env)
    q, p, f = env.seed.qpos, env.seed.prior, env.seed.torque
    n, dt = env.n, env.dt
    report = dict(device=str(device), dt_s=dt, model_sha256=cm.model_sha256, actuator_order=env.names,
        epoch_columns=['LF support', 'LF normal_N', 'LF slip_mps', 'LF manifold count', 'LF physical count',
                       'LH valid', 'RH valid', 'LH hold', 'RH hold', 'RF angle_rad', 'RF xy_m', 'RF speed_mps'],
        current_row_columns=['gap_m', 'normal_N', 'slip_mps', 'shoe_normal_dot', 'tread_normal_dot', 'box_x_m', 'box_y_m', 'box_z_m'],
        batches={})

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2)+'\n')

    def batch(key, cases, ticks):
        labels, pos, priors, torques = zip(*cases, strict=True)
        s = env.owner.reset(np.asarray(pos))
        result = run(s, jp.asarray(pos)[:, env.qadr], jp.asarray(priors), jp.asarray(torques), ticks)
        s, ref, rate = result[:3]
        first, calm, peak, prefix, raw, tape, fail_epoch, fail_raw, outside = map(np.asarray, result[3:-1])
        gap = np.asarray(env._gap(s.data, env.target_id))
        settled = (ticks == round(1.8/dt)) & (first == 0) & (calm >= round(.2/dt))
        report['batches'][key] = dict(ticks=ticks, lanes=[dict(label=label,
            qpos=np.asarray(pos[j]).tolist(), prior_Nm=np.asarray(priors[j]).tolist(), ff_Nm=np.asarray(torques[j]).tolist(),
            first_tick=int(first[j]//10), reason=int(first[j]%10), calm_ticks=int(calm[j]), admitted=bool(settled[j]),
            gap_mm=float(1000*gap[j]), peak_slip_mmps=float(1000*peak[j]),
            prefix=prefix[:ticks, j].reshape(-1, 3, 12).tolist(), current_rows=raw[:ticks, j].tolist(),
            first_failure_epochs=fail_epoch[j].reshape(3, 12).tolist(), first_failure_current_rows=fail_raw[j].tolist(),
            first_failure_outside_current=[dict(geoms=[cm.native.geom(int(g)).name for g in row[:2]],
                gap_m=float(row[2]), normal_N=float(row[3])) for row in outside[j] if row[3] > 0])
            for j, label in enumerate(labels)])
        save()
        print(key, list(zip(labels, (first//10).tolist(), (first%10).tolist(), calm.tolist(),
                             np.round(1000*peak, 2).tolist(), strict=True)), flush=True)
        return s, ref, rate, settled, tape, first, calm

    base = ('stock pose/prior' if args.stock_seed else 'production toe pose/prior', q, p, f)
    with jax.default_matmul_precision('highest'):
        passed = np.zeros(n, dtype=bool)
        if not (args.refine or args.wall or args.wall_final):
            s, ref, rate, passed, tape, _, _ = batch('reference', [base]*n, round(1.8/dt))
            report['native_reference_pose_toe'] = native_prefix(cm, q, tape[:, 0])
            stock_cm = build_contact_model(cm.layout, cm.variant)
            report['native_reference_pose_box'] = native_prefix(stock_cm, q, tape[:, 0])
            save()
            variants = [dict(dz=-.0003), dict(dz=.0003), dict(dz=-.0006), dict(dz=.0006),
                        dict(pitch=-.02), dict(pitch=.02), dict(roll=-.02), dict(roll=.02)]
            cases = [(str(kw), shift_sole(env, q, **kw), p, f) for kw in variants]
            if not passed.any() and (args.calibrate or args.stock_seed):
                s, ref, rate, passed, *_ = batch('pose', cases, round(1.8/dt))
            else:
                cases = [base]*n
        if args.calibrate and not passed.any():
            for name, kw in [('pitch', dict(pitch=.02)), ('depth', dict(dz=-.0006)), ('roll', dict(roll=.02)), ('stock', {})]:
                q1 = shift_sole(env, q, **kw) if kw else q
                delta = fit_feedforward(env, run, q1, p, f)
                blends = [(.5,.5), (.8,.8), (1.,1.), (1.25,1.), (1.5,1.), (1.,.5), (1.,.15), (1.,0.)]
                cases = [(f'{kw}: prior {a:g}, end {b:g}', q1, p+a*delta, f+b*delta) for a,b in blends]
                s, ref, rate, passed, *_ = batch(f'fit_{name}', cases, round(1.8/dt))
                if passed.any():
                    break
        if args.refine and not passed.any():
            for k, kw in enumerate([dict(dz=-.0006), dict(pitch=.02), dict(dz=-.001), dict(dz=-.0006, pitch=.02)]):
                q1 = shift_sole(env, q, **kw)
                delta = fit_feedforward(env, run, q1, p, f)
                blends = [(.25,.5), (.33,.5), (.4,.5), (.5,.0), (.5,.25), (.5,.5), (.7,.35), (.35,.35)]
                cases = [(f'{kw}: prior {a:g}, end {b:g}', q1, p+a*delta, f+b*delta) for a,b in blends]
                s, ref, rate, passed, *_ = batch(f'refine_{k}', cases, round(1.8/dt))
                if passed.any():
                    break
        if args.wall and not passed.any():
            wall = wall_bias(env, q)
            for k, (kw, a, b) in enumerate([(dict(dz=-.0006), .5, .25), (dict(dz=-.0006, pitch=.02), .5, .25),
                                          (dict(pitch=.02), .5, .1)]):
                q1 = shift_sole(env, q, **kw)
                delta = fit_feedforward(env, run, q1, p, f)
                biases = [(1.,0.), (2.,0.), (3.,0.), (4.5,0.), (6.,0.), (2.,1.), (3.,1.), (4.5,1.)]
                cases = [(f'{kw}: LF fit {a:g}/{b:g}, RF virtual N {c:g}/{d:g}', q1,
                          p+a*delta+c*wall, f+b*delta+d*wall) for c,d in biases]
                s, ref, rate, passed, *_ = batch(f'wall_{k}', cases, round(1.8/dt))
                if passed.any():
                    break
        if args.wall_final and not passed.any():
            q1 = shift_sole(env, q, dz=-.0006, pitch=.02)
            delta = fit_feedforward(env, run, q1, p, f)
            wall = wall_bias(env, q)
            for k, setups in enumerate([
                    [(8.,0.,0.), (10.,0.,0.), (12.,0.,0.), (15.,0.,0.),
                     (8.,2.,0.), (10.,2.,0.), (12.,2.,0.), (15.,2.,0.)],
                    [(0.,0.,.004), (0.,0.,.008), (0.,0.,.012), (0.,0.,.016),
                     (3.,0.,.004), (3.,0.,.008), (3.,0.,.012), (3.,0.,.016)]]):
                cases = [(f'LF dz -0.6 mm, pitch .02 rad; RF virtual N {a:g}/{b:g}, reset dy {-y:g} m',
                          shift_sole(env, q1, right=True, dy=-y) if y else q1,
                          p+.5*delta+a*wall, f+.25*delta+b*wall) for a,b,y in setups]
                s, ref, rate, passed, *_ = batch(f'wall_final_{k}', cases, round(1.8/dt))
                if passed.any():
                    break
        if args.motion and passed.any():
            j = int(np.flatnonzero(passed)[0])
            _, q1, p1, f1 = cases[j]
            # Use the real production admission for the uniform calibration.
            from dataclasses import replace
            env.seed = replace(env.seed, qpos=q1, prior=p1, torque=f1)
            env.base, env.prior, env.ff = jp.asarray(q1)[env.qadr], jp.asarray(p1), jp.asarray(f1)
            s, ref, rate, passed, *_ = batch('motion_seed', [cases[j]]*n, round(1.8/dt))
            if passed.any():
                try:
                    ep = env.initial()
                    report['production_admission'] = True
                except ValueError as error:
                    report['production_admission'] = str(error)
                    epoch = env.owner.measure(s.data, s.active_eq, s.data.qvel)
                    ep = env._episode(s, epoch, ref, rate)._replace(done=jp.asarray(~passed))
                save()
                for _ in range(env.horizon_steps):
                    ep = env.step(ep, jp.broadcast_to(env.positive_action, (n, 30)))
                    if bool(ep.done.all()):
                        break
                report['motion'] = dict(success=np.asarray(ep.success).tolist(), ticks=np.asarray(ep.ticks).tolist(),
                    failure=np.asarray(ep.failure).tolist(), bad=np.asarray(ep.operational_abort).tolist(),
                    metric_names=env.metric_names, metrics=np.asarray(ep.episode_metrics).tolist())
                save()
                print('motion', report['motion'], flush=True)


if __name__ == '__main__':
    main()
