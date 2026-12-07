#!/usr/bin/env python3
"""Native-only support witnesses and an easy-slab RF three-support feasibility attempt."""
from __future__ import annotations

import argparse
from collections import namedtuple
import json
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1 import c_goal_env
from boulder_v1.c_goal_tasks import ENTRY_S, SPLITS, build_fixture
from boulder_v1.c_support_env import CSupportEnv, FAMILIES, RAMP_S, _force_changes
from boulder_v1.gpu_env import motor_reference
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.schema import Limb
from .probe_c_easy_transfer import NativeAudit, ScratchPath
from .probe_large_body_motion import MotorMap, guard, smooth


_Goal = namedtuple("_Goal", "level progress load value axis target source_points root root_frame")


def _pair(cm, i, h):
    return frozenset((int(cm.collision_geoms[i]), int(cm.hold_geoms[h])))


def _metadata(cm, _):
    """Only topology for the shared controller, never a substitute physics owner."""
    m = cm.native
    ancestors = np.zeros((m.nbody, m.nv))
    for body in range(1, m.nbody):
        p = body
        while p:
            ancestors[body, m.dof_bodyid == p] = 1.
            p = m.body_parentid[p]
    return SimpleNamespace(dt=m.opt.timestep, ancestors=ancestors)


def _data(d):
    values = {k: jp.asarray(getattr(d, k)[None]) for k in ("qpos", "qvel", "cdof", "subtree_com", "xpos", "site_xpos", "qfrc_bias")}
    return SimpleNamespace(**values, xmat=jp.asarray(d.xmat.reshape(1, -1, 3, 3)))


def _calm(d, motors):
    return (np.linalg.norm(d.qvel[:3]) <= .02 and np.linalg.norm(d.qvel[3:6]) <= .05
            and np.abs(d.qvel[motors.vadr]).max() <= .10)


def run(layout, family, bank, *, try_three=False):
    cm, fixture = build_fixture(layout)
    with patch.object(c_goal_env, "WarpContactEnv", _metadata):
        env = CSupportEnv(cm, 1, fixture=fixture, family=family, eval_bank=bank)
    sim = NativeAudit(cm, fixture["seed_qpos"])
    m, d, dt = sim.model, sim.data, sim.dt
    motors = MotorMap.from_model(m)
    source = dict(enumerate(map(int, cm.source)))
    allowed = {_pair(cm, i, h) for i, h in source.items()}
    feet = (np.arange(2, 4), cm.source[2:])
    read_load = lambda e: e.contacts.normal_N[feet]
    read_force = lambda e: np.vstack((d.site_xpos[cm.limb_sites[:2]], e.contacts.point_world[feet]))[None]

    @jax.jit
    def command(qpos, qvel, cdof, subtree_com, xpos, site_xpos, qfrc_bias, xmat, g, entry, action, loads, points, bias):
        data = SimpleNamespace(qpos=qpos, qvel=qvel, cdof=cdof, subtree_com=subtree_com, xpos=xpos, site_xpos=site_xpos,
                               qfrc_bias=qfrc_bias, xmat=xmat)
        return env._command(data, g, entry, action, loads, points, bias)

    @jax.jit
    def motor(q, qd, ref, rate, wanted, ff):
        ref, rate, invalid = motor_reference(ref, rate, jp.clip(8.*(wanted-ref), -1., 1.), env.ranges, dt)
        ctrl = jp.clip((ff + env.kp*(ref-q)-env.kd*qd)/env.gear, env.lo, env.hi)
        return ref, rate, ctrl, invalid

    def interval(ref, rate, wanted, ff, capture=False):
        ref, rate, ctrl, invalid = motor(d.qpos[env.qadr][None], d.qvel[env.vadr][None], ref, rate, wanted, ff)
        if bool(invalid[0]):
            raise RuntimeError("invalid rate-limited reference")
        sim.raw.clear()
        return ref, rate, sim.step(np.asarray(ctrl[0]), np.full(2, int(capture)), cm.source[:2])

    def settle():
        sim.reset(fixture["seed_qpos"])
        ref, rate = env.base[None], jp.zeros((1, 27))
        streak = 0
        for i in range(round(ENTRY_S/dt)):
            calm = _calm(d, motors)
            ref, rate, step = interval(ref, rate, env.base[None], env.ff[None], capture=i == 0)
            issues = guard(sim, step, motors, source, allowed)
            if issues:
                raise RuntimeError(f"Native cold admission stopped at interval {i}: {issues}")
            streak = streak+1 if calm and _calm(d, motors) else 0
        if streak*dt < .5:
            raise RuntimeError(f"Native cold admission was only calm for {streak*dt:.3f} s")
        return ref, rate, step.current

    def task(case, positive):
        ref, rate, e = settle()
        q0, bias0 = d.qpos[env.qadr].copy(), jp.asarray(d.qfrc_bias[None, env.vadr])
        data = _data(d)
        start_load = read_load(e).copy()
        _, _, level, value, axis, target, _ = (x[case:case+1] for x in env.table)
        g = _Goal(level, jp.zeros(1), jp.asarray(start_load[None]), value, axis, target, env._points(data),
                  data.xpos[:, env.root_body], data.xmat[:, env.root_body])
        com0 = d.subtree_com[env.root_body].copy()
        donor = np.asarray(env.donor_table[case])
        body = np.asarray(axis[0])
        wants = np.array([float(x[0]) for x in env._goal_thresholds(g)])
        action = env.positive_action[None] if positive else jp.zeros((1, 40))
        best, latest = np.zeros(3), np.zeros(3)
        streak = longest = 0
        peak_slip = leg_peak = root_peak = motor_peak = 0.
        issues = {}
        for i in range(env.max_ticks):
            g = g._replace(progress=jp.asarray([min(1., (i+1)*dt/RAMP_S) if positive else 0.]))
            if i % 10 == 0:
                wanted, ff = command(*vars(_data(d)).values(), g, jp.asarray(q0[None]), action,
                                     jp.asarray(read_load(e)[None]), jp.asarray(read_force(e)), bias0)
            pre_calm = _calm(d, motors)
            pre_com = (d.subtree_com[env.root_body]-com0) @ body
            ref, rate, step = interval(ref, rate, wanted, ff)
            e = step.current
            issues = guard(sim, step, motors, source, allowed)
            if issues:
                break
            epochs = step.applied, step.endpoint, e
            load = np.stack([read_load(e) for e in epochs])
            drop, gain = (x.min() for x in _force_changes(start_load, load, donor))
            com = min(pre_com, (d.subtree_com[env.root_body]-com0) @ body)
            latest = np.array([drop, gain, com])
            best = np.maximum(best, latest)
            peak_slip = max(peak_slip, max(x.contacts.slip_mps[feet].max() for x in epochs))
            leg_peak = max(leg_peak, float(np.max(np.abs(d.qpos[env.qadr]-q0)*np.asarray((1.-donor) @ env.leg))))
            root_peak = max(root_peak, float(np.linalg.norm(d.xpos[env.root_body]-np.asarray(g.root[0]))))
            motor_peak = max(motor_peak, float(np.abs(d.ctrl / np.where(d.ctrl < 0., env.lo, env.hi)).max()))
            ok = drop >= wants[0] and (gain >= wants[1] or family == "unload") and com >= wants[2]
            streak = streak+1 if ok and pre_calm and _calm(d, motors) and not step.violation_s.any() else 0
            longest = max(longest, streak)
            if streak >= env.stable_count:
                break
        return dict(case=env.cases[case].case_id, command="positive" if positive else "zero",
                    success=streak >= env.stable_count, elapsed_s=(i+1)*dt, longest_window_s=max(0, longest-1)*dt,
                    issues=issues, entry_foot_normal_N=start_load.tolist(), goals=wants.tolist(),
                    current_drop_gain_com=latest.tolist(), independent_peaks_drop_gain_com=best.tolist(),
                    peak_retained_leg_rad=leg_peak, peak_root_displacement_m=root_peak, peak_motor_utilization=motor_peak,
                    peak_slip_mps=peak_slip), ref, rate, e

    rows = [task(k, p)[0] for k in range(len(env.cases)) for p in (False, True)]
    report = dict(backend="MuJoCo Native CPU (Warp not run)", layout=layout, family=family, bank=bank, rows=rows)
    if try_three:
        ref, rate, e = settle()
        report["three_support"] = _three_support(cm, sim, motors, ref, rate, e, interval, source, allowed, env)
    return report


def _three_support(cm, sim, motors, ref, rate, entry, interval, source, allowed, env):
    """Try LF+hands from the measured four-contact rest; do not fake the lift."""
    m, d, dt = sim.model, sim.data, sim.dt
    rf, lf = 3, 2
    retained = {i: h for i, h in source.items() if i != rf}
    contacts = {limb: cm.hold_ids[retained[i]] for i, limb in enumerate(Limb) if i in retained}
    point = entry.contacts.point_world[lf, source[lf]].copy()
    result = dict(status="allocation_attempt", intended_supports=list(contacts), separated_dwell_s=0.)
    try:
        fit = estimate_support_torques(m, cm.layout.scene, cm.profile, d.qpos.copy(), contacts,
            foot_points={Limb.LEFT_FOOT: point}, allocation_mode="constrained", motor_reserve_fraction=.10,
            nominal_feet_fraction=.55)
    except ValueError as exc:
        return dict(result, status="allocation_rejected", reason=str(exc))
    result.update(estimate=fit, retained_lf_point_world_m=point.tolist(),
                  retained_lf_entry_load_N=float(entry.contacts.normal_N[lf, source[lf]]))
    screen = ScratchPath(cm, d.qpos)
    plan, knots, _, _ = screen.route(d.qpos.copy())
    result["scratch_path_status"] = plan["status"]
    if not plan.get("waypoints") or "endpoint" not in plan["waypoints"][0] or plan["waypoints"][0]["endpoint"]["source_gap_m"] <= .002:
        return dict(result, status="scratch_lift_rejected", reason=plan.get("blocker"))
    rf_leg = np.asarray(env.leg[1])
    lift = np.asarray(env.base)[None].copy()
    lift[0, rf_leg] = knots[1][env.qadr[rf_leg]]
    alt = np.array([fit["torques_Nm"][name] for name in env.names])[None]
    baseline = float(entry.contacts.normal_N[rf, source[rf]])
    gate_n, gate, dwell, best = .20*baseline, 0, 0, baseline
    result.update(status="unload_timeout", donor_entry_normal_N=baseline, donor_lift_gate_N=gate_n)
    lifting, separated = False, False
    for i in range(round(7./dt)):
        alpha = smooth(i*dt/5.)
        calm = _calm(d, motors)
        ref, rate, step = interval(ref, rate, lift if lifting else env.base[None], env.ff[None] + alpha * (alt-env.ff[None]))
        samples = np.stack([sim.raw[id(e)] for e in (step.applied, step.endpoint, step.current)])
        source_clear, destination_clear = ((samples[:, :, 0] > .0002) & (samples[:, :, 1] == 0)).all(0)
        issues = guard(sim, step, motors, retained, allowed-{_pair(cm, rf, source[rf])} if separated else allowed)
        # Scratch geometry is only a proposal. The live probe rejects any
        # destination contact, invalid source row, or early/reversed clearance.
        if not destination_clear or samples[:, 0, 4].any() or (source_clear and not lifting) or (separated and not source_clear):
            issues["rf_geometry"] = samples.tolist()
        if issues:
            result.update(status="native_guard_stop", issues=issues, elapsed_s=(i+1)*dt, lifting_commanded=lifting)
            break
        peak_load = float(samples[:, 0, 2].max())
        best = min(best, peak_load)
        gate = gate+1 if peak_load <= gate_n and calm and _calm(d, motors) else 0
        if not lifting and gate >= round(.10/dt) and alpha >= 1.:
            lifting = True
            result.update(status="lift_timeout", lift_command_s=(i+1)*dt)
        separated |= source_clear
        dwell = dwell+1 if separated and calm and _calm(d, motors) and not step.violation_s.any() else 0
        result["separated_dwell_s"] = max(result["separated_dwell_s"], max(0, dwell-1)*dt)
        if dwell >= round(.5/dt)+1:
            result.update(status="native_three_support_dwell", elapsed_s=(i+1)*dt)
            break
    return dict(result, lowest_clean_three_epoch_donor_peak_N=best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("easy_slab", "compact_anchor"), default="easy_slab")
    parser.add_argument("--family", choices=FAMILIES, default="support_shift")
    parser.add_argument("--bank", choices=SPLITS, default="train")
    parser.add_argument("--three-support", action="store_true", help="Attempt a guarded RF lift on easy slab only")
    args = parser.parse_args()
    if args.three_support and args.layout != "easy_slab":
        parser.error("--three-support requires --layout easy_slab")
    jax.config.update("jax_platforms", "cpu")
    with jax.default_matmul_precision("highest"):
        print(json.dumps(run(args.layout, args.family, args.bank, try_three=args.three_support), indent=2, allow_nan=False))
