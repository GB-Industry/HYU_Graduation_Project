#!/usr/bin/env python3
"""Probe guarded toe-mesh rest and yaw on the compact C body (Native CPU)."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if __package__:
    from .probe_large_body_motion import CALM, EPOCHS, FEET, WINDOW, MotorMap, guard, smooth, speed
else:
    from probe_large_body_motion import CALM, EPOCHS, FEET, WINDOW, MotorMap, guard, smooth, speed

from boulder_v1.contact_geometry import Frame
from boulder_v1.contact_ik import solve_foot_reference
from boulder_v1.geometry_preflight import inspect_pose_geometry
from boulder_v1.schema import Limb
from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED
from boulder_v1.toe_shoe import toe_shoe_xml
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv, ReleaseReason
from boulder_v1.unified_preparation import prepare_unified_source


SIDES = ("left", "right")
TOE_Y_M = .057
REST_S = 1.25
IK_PITCH_DEG, IK_ITERS = -15., 24
TOE_POINT = np.array([0., .060, -.018])  # midpoint-line landmark on the flat-to-bevel break
YAW_DEG, YAW_KNOTS = 30., 6
PIVOT_RAMP_S, PIVOT_HOLD_S = 4., .5


def mesh_model(stock):
    """Rebind shifted geom IDs; leave the legacy owner bound to the retained boxes."""
    xml = toe_shoe_xml(stock.xml)
    m, old = mj.MjModel.from_xml_string(xml), stock.native
    for kind, count in (("body", "nbody"), ("site", "nsite"), ("joint", "njnt"),
                        ("equality", "neq"), ("actuator", "nu")):
        ids = range(getattr(old, count))
        if getattr(m, count) != len(ids) or any(getattr(old, kind)(i).name != getattr(m, kind)(i).name for i in ids):
            raise ValueError(f"Toe XML changed the {kind} ABI")
    for field in ("qpos0", "jnt_qposadr", "jnt_dofadr", "jnt_range", "actuator_trnid", "actuator_gear",
                  "actuator_ctrlrange", "body_mass", "body_inertia", "body_ipos", "body_iquat", "eq_data", "eq_active0"):
        np.testing.assert_array_equal(getattr(m, field), getattr(old, field), err_msg=field)

    boxes = [f"{side}_foot_geom" for side in SIDES]
    shoes = [f"{side}_toe_shoe_geom" for side in SIDES]
    substitutions = dict(zip(boxes, shoes))

    def pair_ids(model, rename):
        return {tuple(sorted(rename.get(n, n) for n in (model.geom(int(a)).name, model.geom(int(b)).name))): i
                for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2))}

    base_pairs, new_pairs = pair_ids(old, substitutions), pair_ids(m, {})
    if base_pairs.keys() != new_pairs.keys() or m.npair != old.npair or len(new_pairs) != m.npair:
        raise ValueError("Toe XML changed the explicit pairs beyond the collider substitution")
    order = [new_pairs[key] for key in base_pairs]
    for field in ("pair_dim", "pair_friction", "pair_solref", "pair_solreffriction", "pair_solimp", "pair_margin", "pair_gap"):
        np.testing.assert_array_equal(getattr(m, field)[order], getattr(old, field), err_msg=field)
    for b, s in zip(map(m.geom, boxes), map(m.geom, shoes)):
        if (b.contype[0] or b.conaffinity[0] or s.type[0] != mj.mjtGeom.mjGEOM_MESH
                or b.bodyid[0] != s.bodyid[0] or (b.id in m.pair_geom1 or b.id in m.pair_geom2)):
            raise ValueError("Expected one mesh collider and one noncolliding reference box per foot")
    limb, holds = (np.array([m.geom(old.geom(int(i)).name).id for i in ids])
                   for ids in (stock.limb_geoms, stock.hold_geoms))
    np.testing.assert_array_equal(m.geom_bodyid[limb], stock.limb_bodies)
    for field in ("geom_type", "geom_pos", "geom_quat", "geom_size"):
        np.testing.assert_array_equal(getattr(m, field)[limb], getattr(old, field)[stock.limb_geoms], err_msg=field)
    return replace(stock, xml=xml, native=m, limb_geoms=limb, hold_geoms=holds), np.array([m.geom(s).id for s in shoes])


def source_pairs(cm, feet):
    return tuple(zip(np.r_[cm.limb_geoms[:2], feet], cm.hold_geoms[cm.source]))


def foot_geometry(cm, m, d, i, collider):
    h, box = cm.source[i], cm.limb_geoms[i]
    hold = cm.hold_geoms[h]
    center, rot = d.geom_xpos[box], d.geom_xmat[box].reshape(3, 3)
    normal = cm.foot_normals[h]
    tread_forward = d.geom_xmat[hold].reshape(3, 3)[:, 1]
    top = d.geom_xpos[hold] + normal * m.geom_size[hold, 2]
    x, y, z = m.geom_size[box]
    heel = center + np.array([[-x, -y, -z], [x, -y, -z]]) @ rot.T
    witness = np.zeros(6)
    distance = mj.mj_geomDistance(m, d, int(collider), int(hold), 1., witness)
    return dict(collider=m.geom(int(collider)).name, frame_box=m.geom(int(box)).name,
                intended_hold=cm.hold_ids[h], gap_m=float(distance), witness_world_m=witness.reshape(2, 3).tolist(),
                box_origin_world_m=center.tolist(), box_rotation_world=rot.tolist(),
                collider_origin_in_box_m=((d.geom_xpos[collider] - center) @ rot).tolist(),
                collider_rotation_in_box=(rot.T @ d.geom_xmat[collider].reshape(3, 3)).tolist(),
                collider_compiled_size_m=m.geom_size[collider].tolist(),
                nose_down_deg=float(np.rad2deg(np.arcsin(np.clip(-rot[:, 1] @ normal, -1., 1.)))),
                tread_yaw_deg=float(np.rad2deg(np.arctan2(normal @ np.cross(tread_forward, rot[:, 1]),
                                                         tread_forward @ rot[:, 1]))),
                toe_point_world_m=(center + rot @ TOE_POINT).tolist(),
                heel_box_corner_height_over_tread_plane_m=float(min((heel - top) @ normal)))


class AuditEnv(NativeContactEnv):
    """Read-only raw contact rows; return the parent's measurements unchanged."""

    def __init__(self, cm, pose, feet):
        self.feet, self.audit = feet, {}
        super().__init__(cm, pose)

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        cm = self.contact_model
        out = []
        for i, collider in zip(FEET, self.feet):
            h, box = cm.source[i], cm.limb_geoms[i]
            hold = cm.hold_geoms[h]
            geom = foot_geometry(cm, self.model, d, i, collider)
            center, rot = d.geom_xpos[box], d.geom_xmat[box].reshape(3, 3)
            pair = {int(collider), int(hold)}
            wrench = np.zeros(6)
            rows = []
            for j, c in enumerate(d.contact):
                if {c.geom1, c.geom2} != pair:
                    continue
                assembled = self._assembled(d, j, c)
                wrench[:] = 0.
                if assembled:
                    mj.mj_contactForce(self.model, d, j, wrench)
                n = c.frame[:3] * (1. if c.geom2 == collider else -1.)
                v = self._pair_velocity(d, i, h, c.pos, qvel)
                rows.append(dict(separation_m=float(c.dist), assembled=bool(assembled), dim=int(c.dim),
                                 point_world_m=c.pos.tolist(), point_box_m=((c.pos - center) @ rot).tolist(),
                                 normal_on_foot_world=n.tolist(), normal_N=float(wrench[0]),
                                 tangent_N=wrench[1:3].tolist(), friction=c.friction[:2].tolist(),
                                 box_up_alignment=float(rot[:, 2] @ n), tread_alignment=float(cm.foot_normals[h] @ n),
                                 slip_mps=float(np.linalg.norm(v - (v @ n) * n))))
            loaded = [r for r in rows if r["assembled"] and r["normal_N"] > FORCE_TOLERANCE]
            load = sum(r["normal_N"] for r in loaded)
            out.append(dict(**geom, rows=rows, raw_loaded_normal_N=load,
                             raw_toe_load_fraction=(sum(r["normal_N"] for r in loaded if r["point_box_m"][1] >= TOE_Y_M)
                                                    / load if load else None),
                             raw_peak_positive_slip_mps=max((r["slip_mps"] for r in rows if r["normal_N"] > 0.), default=0.),
                             owner_manifolds=int(e.manifold_count[i, h]), owner_normal_N=float(e.contacts.normal_N[i, h]),
                             owner_count=int(e.contacts.count[i, h]), owner_slip_mps=float(e.contacts.slip_mps[i, h]),
                             owner_regions_N=e.contacts.regions_N[i, h].tolist(), owner_support=bool(e.foot_support[i-2, h])))
        self.audit[id(e)] = dict(time_s=float(time_s), feet=out, hand_hold=e.hand_hold.tolist(),
                                 grip_valid=e.grip_valid.tolist(), equality_N=e.equality_N.tolist(),
                                 hand_on_hold_N=e.load_world.tolist(), loaded_pairs=self.pair_names(e.loaded_pairs))
        return e

    def pair_names(self, pairs):
        return sorted(sorted(self.model.geom(int(g)).name for g in pair) for pair in pairs)


class AnatomicalFrameEnv(AuditEnv):
    """Diagnostic split binding; neither the Native solve nor its laws are replaced."""

    def reset(self, qpos=None, qvel=None):
        cm = self.contact_model
        colliders = np.r_[cm.limb_geoms[:2], self.feet]
        if len(set(colliders)) != 4 or not np.array_equal(self.model.geom_bodyid[colliders], cm.limb_bodies):
            raise ValueError("Expected distinct contact colliders on the original limb bodies")
        # Native _measure uses _limbs to attribute real rows, but looks up
        # rotation, origin and half extents separately via cm.limb_geoms.
        # Keep those boxes, the physical geom IDs in loaded_pairs, and all laws.
        self._limbs = {int(g): i for i, g in enumerate(colliders)}
        return super().reset(qpos, qvel)


def run_rest(cm, feet, pose, ff, *, env_type=AuditEnv, trace_dir=None, pivot=False):
    if pivot and trace_dir is None:
        raise ValueError("The live pivot requires a trace directory")
    m, source = cm.native, cm.source
    allowed = {frozenset(p) for p in source_pairs(cm, feet)}
    names = [tuple(m.geom(int(g)).name for g in pair) for pair in source_pairs(cm, feet)]
    preflight = inspect_pose_geometry(m, pose, names)
    env = env_type(cm, pose, feet)
    d, dt = env.data, env.dt
    result = dict(qpos_reset=pose.tolist(), qvel_reset=d.qvel.tolist(), eq_active_reset=d.eq_active.tolist(),
                  reset=env.audit[id(env.telemetry)], preflight=dict(feasible=preflight.feasible,
                  classification=preflight.classification, reason=preflight.reason, counts=dict(preflight.pair_counts)))
    frames = []
    peak_slip = np.zeros(2)

    def record(clean, epoch, ref, intent):
        if trace_dir is None:
            return
        rf = epoch["feet"][1]
        frames.append(dict(time=float(d.time), qpos=d.qpos.copy(), qvel=d.qvel.copy(),
                           anchors=env.model.eq_data.copy(), eq_active=d.eq_active.copy(), clean=clean,
                           ctrl=d.ctrl.copy(), reference_rad=ref, hand_intent=np.full(2, intent),
                           peak_support_slip_mps=float(peak_slip.max()),
                           rf_yaw_deg=rf["tread_yaw_deg"], rf_toe_point_world_m=rf["toe_point_world_m"],
                           rf_toe_load_fraction=rf["raw_toe_load_fraction"],
                           rf_heel_clearance_m=rf["heel_box_corner_height_over_tread_plane_m"]))

    def finish(**fields):
        if frames:
            trace_dir.mkdir()
            (trace_dir / "model.xml").write_text(cm.xml)
            arrays = {k: np.asarray([f[k] for f in frames], dtype=float if k == "rf_toe_load_fraction" else None)
                      for k in frames[0]}
            np.savez_compressed(trace_dir / "unified-trace.npz", **arrays)
            fields["trace"] = f"{trace_dir.name}/unified-trace.npz"
        return dict(**result, **fields)

    motors = MotorMap.from_model(m)
    base = pose[motors.qadr]
    record(False, result["reset"], base, 0)  # reset is not a guarded tick

    # Unsupported mesh distances do not certify the reset. Honor every
    # measured rejection, and also screen the actual reset manifold below.
    rejected = [v.geoms for v in preflight.violations if v.classification != "UNCERTIFIED"]
    if rejected or not preflight.feasible and preflight.reason != "Unsupported signed-distance geometry combination":
        return finish(status="preflight_stop", rejected_pairs=rejected, steps=0, rest_qualified=False)
    bad = []
    for c in d.contact:
        if (c.dist <= -cm.rules.max_penetration_m or
                c.dist < -1e-6 and frozenset((c.geom1, c.geom2)) not in allowed):
            bad.append(dict(pair=env.pair_names([(c.geom1, c.geom2)])[0], separation_m=float(c.dist)))
    if bad:
        return finish(status="reset_penetration_stop", unexpected_or_deep_rows=bad, steps=0, rest_qualified=False)

    required = dict(enumerate(source))
    streak = best = steps = 0
    status, issues, last_tick = "complete", {}, None
    rest_ticks = round(REST_S / dt)
    ramp_ticks = round(PIVOT_RAMP_S / dt)
    motion_ticks = ramp_ticks + round(PIVOT_HOLD_S / dt) if pivot else 0
    pivot_start, deltas = None, None
    pivot_peak_slip = np.zeros(2)
    for tick in range(rest_ticks + motion_ticks):
        ref = base
        if tick == rest_ticks:
            if best < round(WINDOW / dt) or streak < round(WINDOW / dt):
                status = "pivot_entry_blocked"
                break
            pivot_start = frames[-1]
            try:
                goals, result["pivot_ik"] = yaw_reference(cm, d.qpos, YAW_KNOTS)
            except ValueError as exc:
                status, issues = "pivot_ik_rejected", {"exception": str(exc)}
                break
            if not result["pivot_ik"]["converged"]:
                status = "pivot_ik_unresolved"
                break
            # Carry the settled PD offset, so entering the turn does not step the torques.
            deltas = goals[:, motors.qadr] - goals[0, motors.qadr]
        if deltas is not None:
            knot = YAW_KNOTS * smooth((tick - rest_ticks + 1) / ramp_ticks)
            lo = min(int(knot), YAW_KNOTS - 1)
            ref = base + deltas[lo] + (knot - lo) * (deltas[lo + 1] - deltas[lo])
            if np.any((ref < motors.limits[:, 0]) | (ref > motors.limits[:, 1])):
                status, issues = "pivot_reference_ROM", {"reference_rad": ref.tolist()}
                break
        pre_speed = speed(d, motors)
        ctrl = np.clip((ff + motors.kp * (ref - d.qpos[motors.qadr]) - motors.kd * d.qvel[motors.vadr])
                       / motors.gear, *m.actuator_ctrlrange.T)
        env.audit.clear()
        try:
            step = env.step(ctrl, np.full(2, int(tick == 0)), source[:2])
        except (RuntimeError, ValueError) as exc:
            status, issues = "operational_abort", {"exception": str(exc)}
            break
        steps += 1
        issues = guard(env, step, motors, required, allowed)
        last_tick = dict(index=steps, ctrl=ctrl.tolist(), acquired=step.acquired.tolist(),
                         trial_reason=[ReleaseReason(int(r)).name for r in step.trial_reason],
                         candidate_eligible=[c.eligible if c is not None else False for c in step.candidate],
                         release_reason=[ReleaseReason(int(r)).name for r in step.release_reason],
                         stamina=step.stamina.tolist(), violation_s=step.violation_s.tolist(), cooldown_s=step.cooldown_s.tolist(),
                         qpos=d.qpos.tolist(), qvel=d.qvel.tolist(), eq_active=d.eq_active.tolist(),
                         **{name: env.audit[id(e)] for name, e in zip(EPOCHS, (step.applied, step.endpoint, step.current))})
        for name in EPOCHS:
            slip = [f["raw_peak_positive_slip_mps"] for f in last_tick[name]["feet"]]
            np.maximum(peak_slip, slip, out=peak_slip)
            if tick >= rest_ticks:
                np.maximum(pivot_peak_slip, slip, out=pivot_peak_slip)
        if tick == 0:
            result["first_tick"] = last_tick
            if not step.acquired.all():
                issues["capture"] = result["first_tick"]["trial_reason"]
        record(not issues, last_tick["current"], ref, int(tick == 0))
        if issues:
            status = "guard_stop"
            break
        if tick < rest_ticks:
            calm = (np.maximum(pre_speed, speed(d, motors)) <= CALM).all() and not step.violation_s.any()
            streak = streak + 1 if calm else 0
            best = max(streak, best)
    rest_qualified = bool((steps > rest_ticks or steps == rest_ticks and status != "guard_stop")
                          and best >= round(WINDOW / dt))
    if pivot_start is not None:
        interval = frames[rest_ticks:]
        clean = [f for f in interval if f["clean"]]
        start_yaw = pivot_start["rf_yaw_deg"]
        terminal_yaw = interval[-1]["rf_yaw_deg"]
        travel = (clean[-1]["rf_yaw_deg"] - start_yaw + 180.) % 360. - 180.
        drift = max(float(np.linalg.norm(np.subtract(f["rf_toe_point_world_m"], pivot_start["rf_toe_point_world_m"])))
                    for f in interval)
        toe_share = min(f["rf_toe_load_fraction"] or 0. for f in interval)
        heel = min(f["rf_heel_clearance_m"] for f in interval)
        result["pivot"] = dict(start_s=pivot_start["time"], start_yaw_deg=start_yaw, terminal_yaw_deg=terminal_yaw,
                               last_clean_yaw_delta_deg=travel, max_toe_point_drift_m=drift, min_toe_load_fraction=toe_share,
                               min_heel_clearance_m=heel, motion_steps=steps - rest_ticks,
                               peak_positive_source_slip_mps=pivot_peak_slip.tolist() if steps > rest_ticks else None,
                               verified=bool(status == "complete" and travel >= 25. and drift <= .005 and
                                             toe_share >= .95 and heel > 0.))
    return finish(status=status, issues=issues, steps=steps, terminal_s=float(d.time), last_completed_tick=last_tick,
                  terminal_qpos=d.qpos.tolist(), terminal_qvel=d.qvel.tolist(), longest_clean_calm_s=best * dt,
                  peak_positive_source_slip_mps=peak_slip.tolist() if steps else None, rest_qualified=rest_qualified)


def compare_bindings(legacy, adapted):
    """Check that the paired reset and first tick differ only in foot attribution."""
    def physical(epoch):
        return dict(epoch, feet=[{k: v for k, v in f.items() if not k.startswith("owner_")} for f in epoch["feet"]])

    def physical_tick(tick):
        return dict(tick, **{name: physical(tick[name]) for name in EPOCHS})

    for key in ("qpos_reset", "qvel_reset", "eq_active_reset", "preflight"):
        if legacy[key] != adapted[key]:
            raise AssertionError(f"Frame adapter changed {key}")
    if physical(legacy["reset"]) != physical(adapted["reset"]):
        raise AssertionError("Frame adapter changed the physical reset measurement")
    a, b = legacy.get("first_tick"), adapted.get("first_tick")
    if (a is None) != (b is None) or (a is not None and physical_tick(a) != physical_tick(b)):
        raise AssertionError("Frame adapter changed the physical first tick or hand decisions")
    return dict(reset_identical=True, first_tick_identical=True if a is not None else None)


def deliberate_pose(cm, pose):
    """Place RF's flat-to-bevel knee on the real source tread, using only RF's six hinges."""
    m = cm.native
    d = mj.MjData(m)
    d.qpos[:] = pose
    mj.mj_kinematics(m, d)
    i = 3
    box, site, hold = cm.limb_geoms[i], cm.limb_sites[i], cm.hold_geoms[cm.source[i]]
    tread = d.geom_xmat[hold].reshape(3, 3)
    if m.geom_type[hold] != mj.mjtGeom.mjGEOM_BOX or not np.allclose(tread[:, 2], cm.foot_normals[cm.source[i]]):
        raise ValueError("Probe target requires the compact C box tread")
    a = np.deg2rad(IK_PITCH_DEG)
    rot = tread @ [[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]]
    toe_target = d.geom_xpos[hold] + tread @ [0., .015, m.geom_size[hold, 2] - .000020]
    site_local = (d.site_xpos[site] - d.geom_xpos[box]) @ d.geom_xmat[box].reshape(3, 3)
    target = Frame(tuple(toe_target + rot @ (site_local - TOE_POINT)), tuple(map(tuple, rot)))
    sol = solve_foot_reference(m, pose, Limb.RIGHT_FOOT, target, max_iterations=IK_ITERS)
    q = np.asarray(sol.qpos)
    changed = np.flatnonzero(q != pose)
    names = [m.joint(j).name for j in range(m.njnt) if m.jnt_qposadr[j] in changed]
    if any(not n.startswith(("right_hip_", "right_ankle_", "right_knee")) for n in names):
        raise ValueError("RF IK moved a frozen coordinate")
    return q, dict(converged=sol.converged, iterations=sol.iterations, reason=sol.reason,
                   changed_joints=names, peak_change_deg=float(np.rad2deg(np.max(np.abs(q - pose)))),
                   error_m=sol.position_error, error_rad=sol.orientation_error, target_pitch_deg=IK_PITCH_DEG,
                    toe_target_world_m=toe_target.tolist())


def yaw_reference(cm, seed, knots):
    """Rotate about the source tread normal through the measured anatomical toe point."""
    m, i = cm.native, 3
    box, site, hold = cm.limb_geoms[i], cm.limb_sites[i], cm.hold_geoms[cm.source[i]]
    d = mj.MjData(m)
    d.qpos[:] = seed
    mj.mj_kinematics(m, d)
    tread, rot = (d.geom_xmat[g].reshape(3, 3).copy() for g in (hold, box))
    toe = d.geom_xpos[box] + rot @ TOE_POINT
    toe_to_site = rot.T @ (d.site_xpos[site] - toe)
    q, probes = [seed.copy()], []
    for yaw in np.linspace(0., YAW_DEG, knots + 1)[1:]:
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        turned = tread @ [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]] @ tread.T @ rot
        target = Frame(tuple(toe + turned @ toe_to_site), tuple(map(tuple, turned)))
        sol = solve_foot_reference(m, q[-1], Limb.RIGHT_FOOT, target, max_iterations=IK_ITERS)
        q.append(np.asarray(sol.qpos))
        d.qpos[:] = q[-1]
        mj.mj_kinematics(m, d)
        actual_toe = d.geom_xpos[box] + d.geom_xmat[box].reshape(3, 3) @ TOE_POINT
        probes.append(dict(yaw_delta_deg=float(yaw), converged=sol.converged, iterations=sol.iterations,
                           site_error_m=sol.position_error, frame_error_rad=sol.orientation_error,
                           toe_point_error_m=float(np.linalg.norm(actual_toe - toe)), reason=sol.reason))
        if not sol.converged:
            break
    motors = MotorMap.from_model(m)
    at_limit = [f"{name}:{bound}" for name, angle, start, (low, high) in
                zip(motors.names, q[-1][motors.qadr], seed[motors.qadr], motors.limits)
                for bound, limit in (("lower", low), ("upper", high)) if angle != start and abs(angle - limit) <= 1e-8]
    return np.asarray(q), dict(converged=len(probes) == knots and probes[-1]["converged"], at_ROM=at_limit,
                               goal_yaw_delta_deg=YAW_DEG, toe_target_world_m=toe.tolist(),
                               knots=probes, scratch_qpos=q[-1].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory; no existing runs overwritten")
    args = parser.parse_args()
    args.out.mkdir()
    stock = build_contact_model(make_unified_layout("compact_anchor"), Variant.DIRECTIONAL)
    mesh, colliders = mesh_model(stock)
    prep = prepare_unified_source(stock)
    if prep.failure_reason or prep.qpos is None or prep.torque_ff is None:
        raise RuntimeError(f"Stock preparation not available: {prep.failure_reason}")
    pose, ff = np.asarray(prep.qpos), np.asarray(prep.torque_ff)
    # Verify the stock preparation's other binding option rejects meshes;
    # never drive a Native owner using meshes as if they were box frames.
    mesh_as_owner = replace(mesh, limb_geoms=np.r_[mesh.limb_geoms[:2], colliders])
    rejected = prepare_unified_source(mesh_as_owner)
    if not (rejected.failure_reason or "").startswith("model_or_layout_mismatch:"):
        raise RuntimeError("Unexpected preparation result for mesh limb bindings; reassess owner contract")

    report = dict(scope="whole-body C toe rest and yaw diagnostic; anatomical binding is probe-only", backend="MuJoCo Native CPU",
                  mujoco=mj.__version__, layout="compact_anchor", variant=stock.variant.value, dt_s=float(stock.native.opt.timestep),
                  rest_horizon_s=REST_S, calm_dwell_gate_s=WINDOW, toe_y_m=TOE_Y_M, slip_limit_mps=MAX_SLIP_SPEED,
                  pivot_ramp_s=PIVOT_RAMP_S, pivot_hold_s=PIVOT_HOLD_S,
                  stock_xml_sha256=stock.model_sha256, toe_xml_sha256=mesh.model_sha256,
                  mesh_id_preparation_rejection=rejected.failure_reason, nominal_ff_Nm=ff.tolist(), cases={}, binding_checks={})
    cases = report["cases"]

    def mesh_pair(name, q, *, trace=False, **metadata):
        legacy = run_rest(mesh, colliders, q, ff)
        adapted = run_rest(mesh, colliders, q, ff, env_type=AnatomicalFrameEnv,
                           trace_dir=args.out / f"{name}_anatomical" if trace else None)
        report["binding_checks"][name] = compare_bindings(legacy, adapted)
        cases[name] = dict(**metadata, **legacy)
        cases[f"{name}_anatomical"] = dict(**metadata, **adapted)

    cases["stock_nominal"] = run_rest(stock, stock.limb_geoms[2:], pose, ff)
    mesh_pair("mesh_nominal", pose)
    q, ik = deliberate_pose(mesh, pose)
    if ik["converged"]:
        # Same joint coordinates on both XMLs, but never integrate the stock
        # shoe in the mesh target; it may penetrate the intended tread.
        d = mj.MjData(stock.native)
        d.qpos[:] = q
        mj.mj_kinematics(stock.native, d)
        ik["stock_right_same_pose_geometry"] = foot_geometry(stock, stock.native, d, 3, stock.limb_geoms[3])
        mesh_pair("mesh_right_toe", q, trace=True, ik=ik)
        if cases["mesh_right_toe_anatomical"]["rest_qualified"]:
            # A reset at +30 degrees is not a pivot, regardless of rest result.
            goals, yaw_ik = yaw_reference(mesh, q, 1)
            fixed = "mesh_right_toe_yaw_reset"
            if yaw_ik["converged"]:
                cases[fixed] = run_rest(mesh, colliders, goals[-1], ff, env_type=AnatomicalFrameEnv,
                                        trace_dir=args.out / fixed)
            else:
                # One viewable geometry sample, explicitly not a Native reset or endpoint.
                scratch = args.out / f"{fixed}_scratch"
                scratch.mkdir()
                (scratch / "model.xml").write_text(mesh.xml)
                np.savez_compressed(scratch / "unified-trace.npz", qpos=goals[-1:], time=[0.],
                                    anchors=mesh.native.eq_data[None], eq_active=np.zeros((1, mesh.native.neq), bool),
                                    clean=[False], state_kind="scratch_ik_iterate_not_simulated")
                cases[fixed] = dict(status="ik_unresolved", steps=0, rest_qualified=False,
                                    scratch_trace=f"{scratch.name}/unified-trace.npz")
            cases[fixed].update(ik=yaw_ik, kind="fixed_pre_rotated_reset")
            pivot = "mesh_right_toe_yaw_pivot"
            cases[pivot] = run_rest(mesh, colliders, q, ff, env_type=AnatomicalFrameEnv,
                                    trace_dir=args.out / pivot, pivot=True)
            cases[pivot]["kind"] = "motor_tracking_from_settled_pointed_stance"
    else:
        for name in ("mesh_right_toe", "mesh_right_toe_anatomical"):
            cases[name] = dict(ik=ik, status="ik_unresolved", steps=0, rest_qualified=False)

    (args.out / "stock.xml").write_text(stock.xml)
    (args.out / "toe-shoe.xml").write_text(mesh.xml)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, case in cases.items():
        print(f"{name}: {case['status']}, {case['steps']} tick(s), rest_qualified={case['rest_qualified']}")


if __name__ == "__main__":
    main()
