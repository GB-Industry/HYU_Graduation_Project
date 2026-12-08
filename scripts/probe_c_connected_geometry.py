#!/usr/bin/env python3
"""Bounded MuJoCo Native-only C high-step geometry and connected RF experiment."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from boulder_v1.c_release_fixture import DESTINATION_HOLD, RF, build_c_release_fixture
from boulder_v1.contact_geometry import canonical_geometry
from boulder_v1.goal_motor import GoalMotor
from boulder_v1.schema import WallSurface
from boulder_v1.support import MAX_SLIP_SPEED, MIN_FOOT_LOAD
from boulder_v1.unified_contact import build_contact_model
from scripts.probe_c_release_fixture import Audit, CLEAR_M, LF, balanced_press, smooth


@dataclass(frozen=True)
class Geometry:
    recess_mm: float = 0.
    lf_world_mm: tuple = (0., 0., 0.)
    dst_tread_mm: tuple = (0., 0., 0.)
    dst_half_mm: tuple = (27., 40., 13.)
    backed: bool = False


def compile_geometry(baseline, spec):
    if spec == Geometry():
        return baseline
    if not spec.backed:
        raise ValueError("Modified geometry requires collidable backing")
    cm = baseline.cm
    layout, scene = cm.layout, cm.layout.scene
    wall, = scene.walls
    face = spec.recess_mm / 1000
    wall = replace(wall, center=(wall.center[0], face + wall.size[1], wall.center[2]))
    regions, backs = [], []
    for r in scene.contact_regions:
        pos = np.array(r.position)
        rot = np.array(canonical_geometry(r).body_frame.rotation)
        size = None if r.half_size is None else np.array(r.half_size)
        if r.id == cm.hold_ids[cm.source[LF]]:
            pos += np.array(spec.lf_world_mm) / 1000
        if r.id == DESTINATION_HOLD:
            new_size = np.array(spec.dst_half_mm) / 1000
            pos += rot @ (np.array(spec.dst_tread_mm) / 1000 + (0., 0., size[2] - new_size[2]))
            size = new_size
        regions.append(replace(r, position=tuple(pos), half_size=None if size is None else tuple(size)))
        # Start inside each hold and end inside the wall; tread blocks emerge below the top.
        start = pos if size is None else pos + rot @ (0., .60 * size[1], -.60 * size[2])
        hx, hz = (.45 * r.radius,) * 2 if size is None else (.65 * size[0], .30 * size[2])
        end = face + .008
        if start[1] < end:
            backs.append(WallSurface(f"back_{r.id}", (start[0], (start[1] + end) / 2, start[2]),
                                     (hx, (end - start[1]) / 2, hz), friction=wall.friction))
    name = "c_connected_geometry_native"
    layout = replace(layout, name=name, scene=replace(scene, walls=(wall, *backs), contact_regions=tuple(regions),
                                                     metadata={**scene.metadata, "layout_id": name}))
    model = build_contact_model(layout, cm.variant, cm.profile, shoe=cm.shoe)
    for field in ("jnt_qposadr", "jnt_dofadr", "jnt_range", "actuator_trnid", "actuator_gear", "actuator_ctrlrange"):
        np.testing.assert_array_equal(getattr(model.native, field), getattr(cm.native, field))
    for field in ("type", "size", "contype", "conaffinity", "friction", "margin", "gap", "solref", "solimp"):
        np.testing.assert_array_equal(getattr(model.native.geom("resting_wall_geom"), field),
                                      getattr(cm.native.geom("resting_wall_geom"), field))
    dst = canonical_geometry(layout.scene.region(DESTINATION_HOLD)).foot_surface_frame
    return replace(baseline, cm=model, destination_frame=dst, destination_goal_world_m=np.array(dst.position),
                   destination_offset_tread_m=tuple(np.array(spec.dst_tread_mm) / 1000))


class GeometryAudit(Audit):
    def __init__(self, fixture, qpos):
        self._lf = int(fixture.cm.collision_geoms[LF])
        self._wall = fixture.cm.native.geom("resting_wall_geom").id
        self._back = mj.mj_name2id(fixture.cm.native, mj.mjtObj.mjOBJ_GEOM, "back_left_foot_geom")
        self._rot = fixture.seed.tread_rotation
        self.geometry = {}
        super().__init__(replace(fixture, seed=replace(fixture.seed, qpos=qpos)))

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        gaps = [mj.mj_geomDistance(self.model, d, self._lf, g, 1., None) for g in (self._wall, self._back) if g >= 0]
        r = d.geom_xmat[self.foot].reshape(3, 3)
        angle = 2*np.arcsin(np.clip(np.linalg.norm(r-self._rot)/np.sqrt(8.), 0., 1.))
        self.geometry[id(e)] = (gaps, self._rows(d), angle)
        return e

    def _rows(self, d):
        m = self.model
        wrench = np.empty(6)
        rows = []
        for j, c in enumerate(d.contact):
            pair = frozenset((int(c.geom1), int(c.geom2)))
            if not (self._wall in pair or int(self.holds[1]) in pair or self._back in pair):
                continue
            wrench.fill(0.)
            if self._assembled(d, j, c):
                mj.mj_contactForce(m, d, j, wrench)
            rows.append((pair, dict(geoms=[m.geom(g).name for g in sorted(pair)], position_m=c.pos.tolist(),
                                    separation_m=float(c.dist), normal_n=float(wrench[0]))))
        return rows


def sole(m, d, geom):
    r = d.geom_xmat[geom].reshape(3, 3)
    return d.geom_xpos[geom] - m.geom_size[geom, 2] * r[:, 2], r


def rf_reference(motor, d, leg, geom, body, target, rot):
    p, r = sole(motor.model, d, geom)
    mj.mj_jac(motor.model, d, motor.jp, motor.jr, p, body)
    j = np.vstack((motor.jp[:, motor.va[leg]], .12 * motor.jr[:, motor.va[leg]]))
    err = np.r_[target-p, .06 * np.cross(r, rot, axisa=0, axisb=0, axisc=0).sum(axis=1)]
    delta = np.linalg.solve(j.T @ j + 1e-5 * np.eye(len(leg)), j.T @ err)
    return p, d.qpos[motor.qa[leg]] + np.clip(2. * delta, -.08, .08)


@dataclass(frozen=True)
class Timing:
    press_n: float = 90.
    lf_ankle_nm: float = 0.
    prep_s: tuple = (1.8, 2., 1.2)
    unload_s: float = 1.
    lift_s: float = 1.4
    clear_s: float = .5
    cross_s: float = 2.
    approach_s: float = 3.
    dwell_s: float = 1.5
    lift_mm: float = 30.
    above_mm: float = 18.
    dest_press_n: float = 108.
    destination_depth_mm: float = 1.5
    low_unseat_mm: float = 7.
    required_dwell_s: float = .5
    registration_tread_mm: tuple = (0., 0., 0.)


ROUTE = Timing(prep_s=(1.6, 1.35, 1.05), cross_s=1.4, above_mm=12., lift_mm=40., lift_s=.9,
               clear_s=0., approach_s=1.6, lf_ankle_nm=1.6, registration_tread_mm=(-2., -7., 0.))
RECESS = Geometry(recess_mm=45., backed=True, dst_tread_mm=(20., -8., -15.))
MOVED = replace(RECESS, recess_mm=25., lf_world_mm=(0., -8., 0.))
PRESETS = {
    "baseline": (Geometry(), Timing(), (0., 0., 0.)),
    "recess-only": (RECESS, ROUTE, (0., 0., 0.)),
    "moved-lf": (MOVED, ROUTE, MOVED.lf_world_mm),
    "original-dst-low-lift": (replace(RECESS, dst_tread_mm=(0., 0., 0.)), replace(ROUTE, lift_mm=24.), (0., 0., 0.)),
    "recess-low-lift": (RECESS, replace(ROUTE, lift_mm=24.), (0., 0., 0.)),
}


def run(fixture, timing, *, hold=False, lf_retarget_mm=(0., 0., 0.), reference_n=None):
    cm, seed = fixture.cm, fixture.seed
    m = cm.native
    motor = GoalMotor(m)
    legs = [np.array([i for i, j in enumerate(m.actuator_trnid[:, 0]) if m.joint(int(j)).name.startswith(
        (f"{side}_hip", f"{side}_knee", f"{side}_ankle"))]) for side in ("left", "right")]
    lf_ankle = next(i for i in legs[0] if m.joint(int(m.actuator_trnid[i, 0])).name == "left_ankle_pitch")
    qpos = seed.qpos.copy()
    if any(lf_retarget_mm):
        # Initial-pose IK only: unchanged free root and hand FK, no contact flags or velocities copied.
        d = mj.MjData(m)
        d.qpos[:] = qpos
        mj.mj_kinematics(m, d)
        p, r = sole(m, d, cm.limb_geoms[LF])
        target, rot = p + np.array(lf_retarget_mm) / 1000, r.copy()
        for _ in range(20):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            _, want = rf_reference(motor, d, legs[0], cm.limb_geoms[LF], cm.limb_bodies[LF], target, rot)
            ids = motor.qa[legs[0]]
            d.qpos[ids] += .35 * (want - d.qpos[ids])
        qpos = d.qpos.copy()
    env = GeometryAudit(fixture, qpos)
    m, d, dt = env.model, env.data, env.dt
    base = qpos[motor.qa]
    ref, rate = base.copy(), np.zeros(m.nu)
    geom, body = int(cm.limb_geoms[RF]), int(cm.limb_bodies[RF])
    rot = seed.tread_rotation
    normal = rot[:, 2]
    src, dst, lf = int(cm.source[RF]), int(cm.destinations[RF]), int(cm.source[LF])
    retained = {frozenset((int(cm.collision_geoms[i]), int(cm.hold_geoms[h]))) for i, h in enumerate(cm.source[:RF])}
    src_pair, dst_pair = (frozenset((int(cm.collision_geoms[RF]), int(cm.hold_geoms[h]))) for h in (src, dst))
    source_seat = fixture.source_goal_world_m - .0015 * normal
    unseat = source_seat + timing.low_unseat_mm / 1000 * normal
    lift = fixture.source_goal_world_m + timing.lift_mm / 1000 * normal
    registration = rot @ (np.array(timing.registration_tread_mm) / 1000)
    above = fixture.destination_goal_world_m + timing.above_mm / 1000 * normal + registration
    dest = fixture.destination_goal_world_m - timing.destination_depth_mm / 1000 * normal
    phases = [("hover", timing.prep_s[0], fixture.hover_world_m, fixture.hover_world_m),
              ("seat", timing.prep_s[1], fixture.hover_world_m, source_seat),
              ("loaded", timing.prep_s[2], source_seat, source_seat)]
    if hold:
        phases += [("hold", 1., source_seat, source_seat)]
    else:
        phases += [("unload", timing.unload_s, source_seat, unseat), ("lift", timing.lift_s, unseat, lift),
                   ("clear", timing.clear_s, lift, lift), ("cross", timing.cross_s, lift, above),
                   ("approach", timing.approach_s, above, dest+registration),
                   ("destination", timing.dwell_s, dest+registration, dest+registration)]

    low_ticks = clear_ticks = hover_ticks = loaded_ticks = land_ticks = 0
    f0 = first_low = low_qualified = first_clear = departure = first_touch = None
    loaded_window, hold_window, land_window, report = [], [], [], dict(phases={})
    clean_steps = 0
    loaded_center = None
    travel = land_best = 0.
    functional = float(.12 * m.body_subtreemass[m.body("climber_root").id] * -m.opt.gravity[2])
    land_target = round(timing.required_dwell_s / dt) + 1
    issues = []
    for phase, duration, start, end in phases:
        if duration == 0.:
            continue
        n = round(duration / dt)
        metrics = dict(min_lf_wall_gap_mm=None, min_lf_back_gap_mm=None, min_rf_dst_mesh_gap_mm=None,
                       min_rf_dst_box_gap_mm=None, min_lf_n=None, max_lf_slip_mmps=0., max_rf_src_slip_mmps=0.,
                       max_rf_dst_slip_mmps=0., max_dst_n=0., min_rf_src_mesh_gap_mm=None,
                       max_lateral_error_mm=0., max_angle_deg=0.)
        report["phases"][phase] = metrics
        for k in range(n):
            t, u = d.time, float(smooth((k+1) / n))
            target = start + u * (end-start)
            press = {"loaded": timing.press_n * smooth((k+1) * dt / .75), "hold": timing.press_n,
                     "unload": timing.press_n * (1.-u),
                     "destination": timing.dest_press_n * smooth((k+1) * dt / .75)}.get(phase, 0.)
            p, want_rf = rf_reference(motor, d, legs[1], geom, body, target, rot)
            want = base.copy()
            want[legs[1]] = want_rf
            ff = seed.prior + smooth(t / .5) * (seed.torque - seed.prior)
            ff[lf_ankle] += timing.lf_ankle_nm * smooth((t-timing.prep_s[0]) / 1.)
            if press:
                ff += balanced_press(env, motor, p, normal, press)
            ref, rate, ctrl = motor.command(d, ref, rate, np.clip(want, *motor.limits.T), ff)
            if k == 0 and phase == "hover":
                ctrl = np.clip(seed.prior / motor.gear, *m.actuator_ctrlrange.T)
            pre = d.qvel.copy()
            env.samples.clear()
            env.geometry.clear()
            step = env.step(ctrl, np.full(2, int(t == 0)), cm.source[:2])
            source_allowed = phase in ("seat", "loaded", "hold", "unload", "lift") and first_clear is None
            dest_allowed = phase in ("approach", "destination")
            allowed = ({src_pair} if source_allowed else set()) | ({dst_pair} if dest_allowed else set())
            issues, contact_rows, values = [], [], []
            for epoch, e in zip(("applied", "endpoint", "current"), (step.applied, step.endpoint, step.current)):
                gaps, center, velocity, contacts = env.samples[id(e)]
                lf_gaps, rows, angle = env.geometry[id(e)]
                for pair, row in rows:
                    if pair not in allowed | retained:
                        contact_rows.append(dict(epoch=epoch, **row))
                if not (np.all((e.hand_hold == cm.source[:2]) & e.grip_valid) and e.foot_support[0, lf]):
                    issues.append("retained_support")
                issues.extend("outside_load:" + "/".join(m.geom(g).name for g in sorted(pair))
                              for pair in e.loaded_pairs - retained - allowed)
                issues.extend("RF_manifold:" + "/".join(m.geom(g).name for g in sorted(pair))
                              for pair in contacts - allowed)
                load = e.contacts.normal_N[RF, [src, dst]]
                slip = e.contacts.slip_mps[[LF, RF, RF], [lf, src, dst]]
                support = e.foot_support[1, [src, dst]]
                manifold = e.manifold_count[RF, [src, dst]]
                if (slip > MAX_SLIP_SPEED).any() or ((load > MIN_FOOT_LOAD) & ~support).any():
                    issues.append("tread_or_slip")
                values.append((gaps, center, velocity, load, slip, support, manifold, lf_gaps, e.contacts.normal_N[LF, lf], angle))
            gaps, centers, vel, loads, slips, supports, manifolds, lf_gaps, lf_n, angles = map(np.stack, zip(*values, strict=True))
            if not source_allowed and (gaps[:, :, 0] <= CLEAR_M).any():
                issues.append("source_clearance")
            if not dest_allowed and (gaps[:, :, 1] <= CLEAR_M).any():
                issues.append("destination_clearance")
            if t == 0 and not step.acquired.all():
                issues.append("capture")
            q = d.qpos[motor.qa]
            if np.any((q < motor.limits[:, 0]-1e-6) | (q > motor.limits[:, 1]+1e-6)):
                issues.append("ROM")
            if d.qfrc_actuator[:6].any() or d.qfrc_applied.any() or d.xfrc_applied.any() or step.release_reason.any():
                issues.append("actuation_or_grip_release")
            calm = all(np.linalg.norm(v[:3]) <= .02 and np.linalg.norm(v[3:6]) <= .05 and
                       np.max(np.abs(v[motor.va])) <= .10 for v in (pre, d.qvel))
            quiet = calm and not step.violation_s.any() and np.linalg.norm(vel, axis=1).max() <= .005
            if phase == "hover":
                ok = quiet and not issues and np.linalg.norm(centers-fixture.hover_world_m, axis=1).max() <= .003
                hover_ticks = hover_ticks + 1 if ok else 0
            if phase == "loaded":
                ok = quiet and not issues and supports[:, 0].all()
                loaded_ticks = loaded_ticks + 1 if ok else 0
                if ok:
                    loaded_window.append(float(loads[:, 0].min()))
                else:
                    loaded_window.clear()
            if phase == "hold" and not supports[:, 0].all():
                issues.append("hold_source_support")
            if phase == "hold":
                if quiet and not issues and supports[:, 0].all():
                    hold_window.append(float(loads[:, 0].min()))
                else:
                    hold_window.clear()
            if phase in ("unload", "lift", "clear") and not issues:
                low = (loads[:, 0] < .2*(reference_n if reference_n is not None else f0)).all()
                low = low and (manifolds[:, 0] > 0).all()
                low_ticks = low_ticks + 1 if low else 0
                if low and first_low is None:
                    first_low = float(d.time)
                if low_ticks >= round(.10/dt)+1 and low_qualified is None:
                    low_qualified = float(d.time)
                clear = (gaps[:, :, 0] > CLEAR_M).all() and not manifolds[:, 0].any() and not loads[:, 0].any()
                clear_ticks = clear_ticks + 1 if clear else 0
                if clear and first_clear is None:
                    first_clear = float(d.time)
                    if low_qualified is None:
                        issues.append("seated_low_load_unqualified")
                if clear_ticks >= round(.2/dt)+1 and departure is None and not issues:
                    departure = float(d.time)
                    report["departure_min_source_gap_mm"] = dict(zip(("mesh", "box"), (1000*gaps[:, :, 0].min(0)).tolist()))
            if first_clear is not None and (manifolds[:, 0].any() or loads[:, 0].any()) and d.time > first_clear:
                issues.append("source_recontact")
            if dest_allowed and manifolds[:, 1].any() and first_touch is None:
                speed = float(np.abs(vel @ normal).max())
                first_touch = dict(time_s=d.time, normal_speed_mmps=1000*speed, max_load_n=float(loads[:, 1].max()))
                if speed > .010:
                    issues.append("destination_touch_speed")
            lateral = np.linalg.norm(((centers-dest) @ rot)[:, :2], axis=1).max()
            angle = angles.max()
            stable = dest_allowed and calm and not issues and supports[:, 1].all() and not step.violation_s.any()
            stable = stable and loads[:, 1].min() >= functional and lateral <= .003 and angle <= np.deg2rad(2.)
            land_ticks = land_ticks + 1 if stable else 0
            if stable:
                land_window.append((d.time, float(loads[:, 1].min()), 1000*lateral, np.rad2deg(angle)))
            else:
                land_window.clear()
            land_best = max(land_best, max(0, land_ticks-1)*dt)
            for key, value in (("min_lf_wall_gap_mm", 1000*lf_gaps[:, 0].min()),
                               ("min_lf_back_gap_mm", 1000*lf_gaps[:, 1].min() if lf_gaps.shape[1] > 1 else None),
                               ("min_rf_dst_mesh_gap_mm", 1000*gaps[:, 0, 1].min()),
                               ("min_rf_dst_box_gap_mm", 1000*gaps[:, 1, 1].min()),
                               ("min_rf_src_mesh_gap_mm", 1000*gaps[:, 0, 0].min()), ("min_lf_n", lf_n.min()),
                               ("max_lf_slip_mmps", 1000*slips[:, 0].max()), ("max_rf_src_slip_mmps", 1000*slips[:, 1].max()),
                               ("max_rf_dst_slip_mmps", 1000*slips[:, 2].max()), ("max_dst_n", loads[:, 1].max()),
                               ("max_lateral_error_mm", 1000*lateral), ("max_angle_deg", np.rad2deg(angle))):
                if value is not None:
                    metrics[key] = float(value if metrics[key] is None else
                                         (min if key.startswith("min_") else max)(metrics[key], value))
            if issues:
                report["failure"] = dict(phase=phase, time_s=d.time, issues=sorted(set(issues)), rows=contact_rows)
                break
            clean_steps += 1
            if loaded_center is not None:
                travel = max(travel, float(np.linalg.norm(centers[-1] - loaded_center)))
            if land_ticks >= land_target:
                break
        metrics.update(end_s=d.time, sole_world_m=centers[-1].tolist(), end_load_n=loads[-1].tolist(),
                       end_lateral_mm=1000*float(lateral), end_angle_deg=float(np.rad2deg(angle)),
                       end_calm=bool(calm), end_shoe_speed_mmps=1000*float(np.linalg.norm(vel, axis=1).max()))
        if "failure" not in report:
            rule = {"hover": (hover_ticks >= round(.2/dt)+1, "hover_dwell"),
                    "loaded": (loaded_ticks >= round(.2/dt)+1, "loaded_dwell"),
                    "hold": (len(hold_window) >= round(.5/dt)+1, "hold_dwell"),
                    "cross": (departure is not None, "departure_dwell")}.get(phase)
            if rule and not rule[0]:
                report["failure"] = dict(phase=phase, time_s=d.time, issues=[rule[1]])
        if "failure" in report or land_ticks >= land_target:
            break
        if phase == "loaded":
            f0 = float(np.median(loaded_window[-(round(.2/dt)+1):]))
            loaded_center = centers[-1].copy()
        if phase == "hold":
            report["hold_control_reference_n"] = float(np.median(hold_window[-(round(.5/dt)+1):]))
    connected = land_ticks >= land_target
    if connected:
        window = np.asarray(land_window)
        report["qualified_dwell"] = dict(from_s=float(window[0, 0]), to_s=float(window[-1, 0]),
                                         min_destination_n=float(window[:, 1].min()),
                                         max_lateral_mm=float(window[:, 2].max()), max_angle_deg=float(window[:, 3].max()))
    report.update(model_sha256=cm.model_sha256, steps=round(d.time/dt), last_clean_s=clean_steps*dt,
                  loaded_n=f0, unload_reference_n=reference_n if reference_n is not None else f0,
                  first_low_seated_s=first_low, seated_low_qualified_s=low_qualified,
                  first_clear_s=first_clear, departure_s=departure, first_touch=first_touch, travel_mm=1000*travel,
                  functional_n=functional, destination_best_dwell_s=land_best, connected=connected,
                  geometry=dict(walls=[asdict(w) for w in cm.layout.scene.walls],
                                holds=[dict(id=r.id, position_m=r.position, half_size_m=r.half_size,
                                            normal=r.normal, radius_m=r.radius) for r in cm.layout.scene.contact_regions],
                                source_goal_m=fixture.source_goal_world_m.tolist(),
                                destination_goal_m=fixture.destination_goal_world_m.tolist()), timing=asdict(timing),
                  lf_retarget_world_mm=lf_retarget_mm)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="baseline")
    parser.add_argument("--geometry", default="{}", type=json.loads, help="JSON object of Geometry fields")
    parser.add_argument("--timing", default="{}", type=json.loads, help="JSON object of Timing fields")
    parser.add_argument("--lf-retarget-mm", type=float, nargs=3)
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--reference-n", type=float, help="fixed measured comparator for the 20%% unload threshold")
    parser.add_argument("--xml", type=Path, help="write the compiled MJCF to a new file")
    parser.add_argument("--out", type=Path, help="write report to a new file instead of stdout")
    args = parser.parse_args()
    g, t, retarget = PRESETS[args.preset]
    # JSON lists from CLI overrides should compare like the preset tuples.
    g, t = (replace(obj, **{k: tuple(v) if isinstance(v, list) else v for k, v in overrides.items()})
            for obj, overrides in ((g, args.geometry), (t, args.timing)))
    retarget = tuple(args.lf_retarget_mm) if args.lf_retarget_mm is not None else retarget
    if not (0. <= g.recess_mm <= 80. and 60. <= t.press_n <= 140. and 0. <= t.dest_press_n <= 160.
            and max(abs(i) for i in retarget) <= 40. and .5 <= t.required_dwell_s <= 3.
            and (args.reference_n is None or 0. < args.reference_n <= 160.)):
        parser.error("outside bounded experiment domain")
    durations = (*t.prep_s, t.unload_s, t.lift_s, t.clear_s, t.cross_s, t.approach_s, t.dwell_s)
    if sum(durations) > 18. or min(durations) < 0. or min(*t.prep_s, t.unload_s, t.lift_s, t.cross_s, t.approach_s) < .002:
        parser.error("invalid phase duration or exceeds 18 s per run")
    fixture = compile_geometry(build_c_release_fixture(), g)
    result = dict(backend="MuJoCo Native CPU", mujoco=mj.__version__, preset=args.preset, geometry_input=asdict(g),
                  **run(fixture, t, hold=args.hold, lf_retarget_mm=retarget, reference_n=args.reference_n))
    if args.xml:
        with args.xml.open("x") as f:
            f.write(fixture.cm.xml)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
