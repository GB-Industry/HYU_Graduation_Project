#!/usr/bin/env python3
"""Bounded Native CPU witness for motor-only high-step RF source departure."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from boulder_v1.c_release_fixture import RF, build_c_release_fixture
from boulder_v1.goal_motor import GoalMotor
from boulder_v1.support import MAX_SLIP_SPEED, MIN_FOOT_LOAD
from boulder_v1.unified_native import NativeContactEnv


CLEAR_M = .0002
DWELL_S = .20
LF = 2


def smooth(x):
    u = np.clip(x, 0., 1.)
    return u * u * (3. - 2. * u)


class Audit(NativeContactEnv):
    def __init__(self, fixture):
        cm = fixture.cm
        self.samples = {}
        self.foot = int(cm.limb_geoms[RF])
        self.mesh = int(cm.collision_geoms[RF])
        self.holds = cm.hold_geoms[[cm.source[RF], cm.destinations[RF]]]
        self.leg_bodies = {cm.native.body(name).id for name in ("right_thigh", "right_shin", "right_foot")}
        super().__init__(cm, fixture.seed.qpos)

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        m, cm = self.model, self.contact_model
        sole = d.geom_xmat[self.foot].reshape(3, 3)
        center = d.geom_xpos[self.foot] - m.geom_size[self.foot, 2] * sole[:, 2]
        jac = np.empty((3, m.nv))
        mj.mj_jac(m, d, jac, None, center, int(cm.limb_bodies[RF]))
        gaps = [[mj.mj_geomDistance(m, d, g, int(h), 1., None) for h in self.holds] for g in (self.mesh, self.foot)]
        leg_pairs = {frozenset((c.geom1, c.geom2)) for c in d.contact
                     if m.geom_bodyid[c.geom1] in self.leg_bodies or m.geom_bodyid[c.geom2] in self.leg_bodies}
        self.samples[id(e)] = (np.array(gaps), center, jac @ qvel, leg_pairs)
        return e


def balanced_press(env, motor, point, normal, press):
    """Estimate a root-neutral support redistribution; return hinge torque only."""
    cm, m, d = env.contact_model, env.model, env.data
    lf = env.telemetry.contacts.point_world[LF, cm.source[LF]]
    points = (*d.site_xpos[cm.limb_sites[:2]], lf, point)
    jac = np.empty((4, 3, m.nv))
    for j, (p, body) in enumerate(zip(points, cm.limb_bodies, strict=True)):
        mj.mj_jac(m, d, jac[j], None, p, int(body))
    wrench = jac.reshape(12, m.nv).T
    root = wrench[:6, :9]
    prior = np.r_[np.zeros(6), -.45 * press * cm.foot_normals[cm.source[LF]]]
    rf = press * normal
    retained = prior + root.T @ np.linalg.solve(root @ root.T + 1e-6 * np.eye(6), -wrench[:6, 9:] @ rf - root @ prior)
    return np.clip(-wrench[motor.va] @ np.r_[retained, rf], -24., 24.)


def run(fixture, press_n=90., *, attempt_destination=False, downhill=False, comparator=False):
    cm, seed = fixture.cm, fixture.seed
    env = Audit(fixture)
    m, d, dt = env.model, env.data, env.dt
    motor = GoalMotor(m)
    base = seed.qpos[motor.qa]
    ref, rate = base.copy(), np.zeros(m.nu)
    geom = int(cm.limb_geoms[RF])
    body = int(cm.limb_bodies[RF])
    leg = [i for i, j in enumerate(m.actuator_trnid[:, 0]) if m.joint(int(j)).name.startswith(
        ("right_hip", "right_knee", "right_ankle"))]
    lf_ankle = int(np.flatnonzero(m.actuator_trnid[:, 0] == m.joint("left_ankle_pitch").id)[0])
    rot = seed.tread_rotation
    normal = rot[:, 2]
    src, dst = int(cm.source[RF]), int(cm.destinations[RF])
    source_seat = fixture.source_goal_world_m - .0015 * normal
    unseat = source_seat + .007 * normal
    lift_local_m = (-.060, -.080, .023) if downhill else (0., 0., .030)
    heel_trim_nm = 1.6 if downhill else 0.
    lift = fixture.source_goal_world_m + rot @ lift_local_m
    reach = fixture.destination_goal_world_m + .018 * normal
    dest_seat = fixture.destination_goal_world_m - .0015 * normal
    retained = {frozenset((int(cm.collision_geoms[i]), int(cm.hold_geoms[h]))) for i, h in enumerate(cm.source[:RF])}
    src_pair = frozenset((int(cm.collision_geoms[RF]), int(cm.hold_geoms[src])))
    dst_pair = frozenset((int(cm.collision_geoms[RF]), int(cm.hold_geoms[dst])))
    phases = (("hover", 1.8), ("seat", 2.0), ("loaded", 1.2), ("unload", 1.), ("lift", 1.4),
              ("clear", .5), ("reach", 2.), ("approach", 3.), ("destination", 1.))
    if comparator:
        phases = (*phases[:3], ("comparator", 1.))
    elif not attempt_destination:
        phases = phases[:6]
    arrays = []
    records = {}
    initial = env.samples[id(env.telemetry)][0]
    release_min = round(DWELL_S / dt) + 1
    first_clear, unloaded, clear_ticks, loaded_ticks, hover_ticks = None, None, 0, 0, 0
    qualified_departure_s = None
    source_reaction_n = []
    equilibrium = {}
    outcome = dict(status="complete", model_sha256=cm.model_sha256, press_n=press_n,
                   source=cm.hold_ids[src], destination=cm.hold_ids[dst], initial_gaps_m=initial.tolist(),
                   attempt_destination=attempt_destination, comparator=comparator, heel_trim_nm=heel_trim_nm,
                   lift_local_m=lift_local_m, phases=records)
    for phase, seconds in phases:
        n = round(seconds / dt)
        for k in range(n):
            t = len(arrays) * dt
            u = smooth((k+1) / n)
            target = {"hover": fixture.hover_world_m, "seat": fixture.hover_world_m + u * (source_seat-fixture.hover_world_m),
                      "loaded": source_seat, "comparator": source_seat,
                      "unload": source_seat + u * (unseat-source_seat), "lift": unseat + u * (lift-unseat),
                      "clear": lift, "reach": lift + u * (reach-lift), "approach": reach + u * (dest_seat-reach),
                      "destination": dest_seat}[phase]
            press = {"loaded": press_n * smooth((k+1) * dt / .75), "unload": press_n * (1.-u),
                     "comparator": press_n, "destination": press_n * smooth((k+1) * dt / .75)}.get(phase, 0.)
            r = d.geom_xmat[geom].reshape(3, 3)
            p = d.geom_xpos[geom] - m.geom_size[geom, 2] * r[:, 2]
            mj.mj_jac(m, d, motor.jp, motor.jr, p, body)
            jac = np.vstack((motor.jp[:, motor.va[leg]], .12 * motor.jr[:, motor.va[leg]]))
            err = np.r_[target-p, .06 * np.cross(r, rot, axisa=0, axisb=0, axisc=0).sum(axis=1)]
            delta = np.linalg.solve(jac.T @ jac + 1e-5 * np.eye(len(leg)), jac.T @ err)
            want = base.copy()
            want[leg] = d.qpos[motor.qa[leg]] + np.clip(2. * delta, -.08, .08)
            ff = seed.prior + smooth(t / .5) * (seed.torque - seed.prior)
            ff[lf_ankle] += heel_trim_nm * smooth((t-1.8) / 1.0)
            if press:
                ff += balanced_press(env, motor, p, normal, press)
            ref, rate, ctrl = motor.command(d, ref, rate, np.clip(want, *motor.limits.T), ff)
            if not t:
                ctrl = np.clip(seed.prior / motor.gear, *m.actuator_ctrlrange.T)
            pre_vel = d.qvel.copy()
            env.samples.clear()
            step = env.step(ctrl, np.full(2, int(t == 0)), cm.source[:2])
            epochs = (step.applied, step.endpoint, step.current)
            source_allowed = phase in ("seat", "loaded", "comparator", "unload", "lift") and first_clear is None
            dest_allowed = phase in ("approach", "destination")
            moving_allowed = ({src_pair} if source_allowed else set()) | ({dst_pair} if dest_allowed else set())
            issues = []
            values = []
            for e in epochs:
                gaps, center, velocity, contacts = env.samples[id(e)]
                if not (np.all((e.hand_hold == cm.source[:2]) & e.grip_valid) and e.foot_support[0, cm.source[LF]]):
                    issues.append("retained_support")
                if e.loaded_pairs - retained - moving_allowed:
                    issues.extend("outside_load:" + "/".join(m.geom(g).name for g in sorted(pair))
                                  for pair in e.loaded_pairs - retained - moving_allowed)
                for pair in contacts - moving_allowed:
                    issues.append("RF_manifold:" + "/".join(m.geom(g).name for g in sorted(pair)))
                load = e.contacts.normal_N[RF, [src, dst]]
                slip = e.contacts.slip_mps[[LF, RF, RF], [cm.source[LF], src, dst]]
                support = e.foot_support[1, [src, dst]]
                if (slip > MAX_SLIP_SPEED).any() or ((load > MIN_FOOT_LOAD) & ~support).any():
                    issues.append("tread_or_slip")
                values.append((gaps, center, velocity, load, slip, support, e.manifold_count[RF, [src, dst]],
                               e.contacts.regions_N[RF, [src, dst]]))
            gap, center, velocity, load, slip, support, manif, regions = map(np.stack, zip(*values, strict=True))
            q = d.qpos[motor.qa]
            if np.any((q < motor.limits[:, 0]-1e-6) | (q > motor.limits[:, 1]+1e-6)):
                issues.append("ROM")
            if d.qfrc_actuator[:6].any() or d.qfrc_applied.any() or d.xfrc_applied.any() or step.release_reason.any():
                issues.append("actuation_or_grip_release")
            if t == 0 and not step.acquired.all():
                issues.append("capture")
            if not source_allowed and (gap[:, :, 0] <= CLEAR_M).any():
                issues.append("source_clearance")
            if not dest_allowed and (gap[:, :, 1] <= CLEAR_M).any():
                issues.append("destination_clearance")
            calm = all(np.linalg.norm(v[:3]) <= .02 and np.linalg.norm(v[3:6]) <= .05 and
                       np.max(np.abs(v[motor.va])) <= .10 for v in (pre_vel, d.qvel))
            quiet = calm and not step.violation_s.any() and np.linalg.norm(velocity, axis=1).max() <= .005
            if phase == "hover":
                hover_good = quiet and not issues and np.linalg.norm(center-fixture.hover_world_m, axis=1).max() <= .003
                hover_ticks = hover_ticks+1 if hover_good else 0
            if phase == "loaded":
                qualified = not issues and quiet and support[:, 0].all()
                loaded_ticks = loaded_ticks+1 if qualified else 0
                if not qualified:
                    source_reaction_n.clear()
                else:
                    source_reaction_n.append(float(np.min(load[:, 0])))
            if phase == "comparator" and not support[:, 0].all():
                issues.append("comparator_source_support")
            if phase in ("unload", "lift", "clear") and not issues:
                if unloaded is None and (load[:, 0] <= MIN_FOOT_LOAD).all():
                    unloaded = float(d.time)
                clear = (gap[:, :, 0] > CLEAR_M).all() and not manif[:, 0].any() and not load[:, 0].any()
                clear_ticks = clear_ticks+1 if clear else 0
                if clear and first_clear is None:
                    first_clear = float(d.time)
                if clear_ticks >= release_min and qualified_departure_s is None:
                    qualified_departure_s = float(d.time)
                    from boulder_v1.c_release_equilibrium import solve_native_release_equilibrium
                    equilibrium["after_departure"] = asdict(solve_native_release_equilibrium(
                        env,{i:int(cm.source[i]) for i in range(3)},fatigue_horizon_s=.5))
            arrays.append(dict(phase=phase, time_s=d.time, target_world_m=target, sole_world_m=center, sole_mps=velocity,
                               gaps_m=gap, normal_n=load, slip_mps=slip, support=support, manifold_count=manif,
                               regions_n=regions, ctrl=ctrl, qpos=d.qpos.copy(), qvel=d.qvel.copy(), quiet=quiet,
                               clean=not issues))
            if issues:
                outcome.update(status="guard_stop", failure=dict(phase=phase, time_s=d.time, issues=sorted(set(issues))))
                break
            if qualified_departure_s is not None and not attempt_destination:
                outcome.update(status="source_departure_qualified")
                break
        records[phase] = dict(time_s=d.time, normal_n=load[-1].tolist(), gap_m=gap[-1].tolist(),
                              sole_world_m=center[-1].tolist(), slip_mps=slip[-1].tolist())
        if issues or (qualified_departure_s is not None and not attempt_destination):
            break
        if phase == "hover" and hover_ticks < release_min:
            outcome.update(status="hover_dwell_blocked")
            break
        if phase == "loaded" and loaded_ticks < release_min:
            outcome.update(status="source_dwell_blocked")
            break
        if phase == "loaded":
            from boulder_v1.c_release_equilibrium import solve_native_release_equilibrium
            for moving in (0, 1, 3, None):
                support_map = {i:int(cm.source[i]) for i in range(4) if i!=moving}
                equilibrium[f"loaded_without_{moving}"] = asdict(solve_native_release_equilibrium(
                    env,support_map,fatigue_horizon_s=.5))
    measured = source_reaction_n[-release_min:]
    outcome.update(hover_dwell_s=max(0, hover_ticks-1)*dt, source_dwell_s=max(0, loaded_ticks-1)*dt,
                   source_dwell_normal_min_n=min(measured) if len(measured) == release_min else None,
                   source_dwell_normal_median_n=float(np.median(measured)) if len(measured) == release_min else None,
                   unloaded_s=unloaded, first_clear_s=first_clear, clear_dwell_s=max(0, clear_ticks-1)*dt,
                   departure_qualified_s=qualified_departure_s, departure_observed=qualified_departure_s is not None,
                   equilibrium=equilibrium)
    trace = {key: np.stack([row[key] for row in arrays]) for key in arrays[0]}
    if comparator and outcome["status"] == "complete":
        final = {key: val[-round(.5/dt):] for key, val in trace.items()}
        if final["quiet"].all():
            # Fixed nominal reference: sampled RF reaction in the final 500 ms of a four-support hold.
            outcome["comparator_normal_median_n"] = float(np.median(final["normal_n"][:, -1, 0]))
            outcome["comparator_normal_min_three_epoch_n"] = float(final["normal_n"][:, :, 0].min())
            outcome["comparator_rf_toe_heel_median_n"] = np.median(final["regions_n"][:, -1, 0, :2], axis=0).tolist()
            outcome["comparator_rf_manifold_count_range"] = [int(fn(final["manifold_count"][:, :, 0])) for fn in (np.min, np.max)]
        else:
            outcome.update(status="comparator_dwell_blocked")
    if qualified_departure_s is not None:
        source_center = trace["sole_world_m"][trace["phase"] == "loaded"][-1, -1]
        qualified = int(np.searchsorted(trace["time_s"], qualified_departure_s))
        clean = np.flatnonzero(trace["clean"])[-1]
        outcome["qualified_source_gap_m"] = trace["gaps_m"][qualified, -1, :, 0].tolist()
        outcome["last_clean_sole_delta_tread_m"] = ((trace["sole_world_m"][clean, -1] - source_center) @ rot).tolist()
        outcome["last_clean_time_s"] = float(trace["time_s"][clean])
    outcome["peak_slip_mps_LF_RF_source_RF_destination"] = trace["slip_mps"][trace["clean"]].max(axis=(0, 1)).tolist() if trace["clean"].any() else None
    return outcome, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--press-n", type=float, default=90.)
    parser.add_argument("--source-offset-m", type=float, nargs=3, default=(0., 0., 0.))
    parser.add_argument("--destination-offset-m", type=float, nargs=3, default=(0., 0., 0.))
    parser.add_argument("--attempt-destination", action="store_true")
    parser.add_argument("--comparator", action="store_true", help="hold the supported source instead of releasing")
    parser.add_argument("--downhill", action="store_true", help="use the bounded downhill flight contrast")
    parser.add_argument("--out", type=Path, help="new artifact directory (parent must exist)")
    args = parser.parse_args()
    if not 0. <= args.press_n <= 160.:
        parser.error("--press-n must be in [0,160]")
    fixture = build_c_release_fixture(source_offset_tread_m=args.source_offset_m,
                                      destination_offset_tread_m=args.destination_offset_m)
    if args.comparator and args.attempt_destination:
        parser.error("Choose either the hold comparator or the destination attempt")
    report, trace = run(fixture, args.press_n, attempt_destination=args.attempt_destination, downhill=args.downhill,
                        comparator=args.comparator)
    report.update(backend="MuJoCo Native CPU", mujoco=mj.__version__, source_offset_tread_m=args.source_offset_m,
                  destination_offset_tread_m=args.destination_offset_m)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.mkdir()
        (args.out / "model.xml").write_text(fixture.cm.xml)
        (args.out / "report.json").write_text(text + "\n")
        np.savez_compressed(args.out / "trace.npz", **trace)
    print(text)


if __name__ == "__main__":
    main()
