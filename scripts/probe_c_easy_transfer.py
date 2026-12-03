#!/usr/bin/env python3
"""Native CPU C/toe-v1 easy slab: four-contact entry, sampled RF path, guarded prefix."""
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
    from . import probe_large_body_motion as stance
else:
    import probe_large_body_motion as stance

from boulder_v1.contact_geometry import Frame
from boulder_v1.contact_ik import FootReferenceWorkspace, solve_foot_reference
from boulder_v1.goal_motor import GoalMotor
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.schema import Limb
from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_NORMAL_ALIGNMENT
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv, ReleaseReason
from boulder_v1.unified_preparation import prepare_unified_source


RF, LF = 3, 2
REST_S, UNLOAD_S, FLIGHT_DWELL_S = 1.25, .10, .20
PLAN_CLEAR_M, LIFT_M, HOVER_M = .002, .045, .012


def easy_slab():
    layout = make_unified_layout("slab")
    source = layout.scene.region(layout.scene.start_configuration[Limb.RIGHT_FOOT])
    destination = layout.destinations[Limb.RIGHT_FOOT]
    # Same wall depth in the wall frame. A separate 80 mm-wide destination
    # leaves a 15 mm lateral edge gap without making the traverse long.
    tilt = np.deg2rad(9.)
    offset = (.115, .022 * np.sin(tilt), .022 * np.cos(tilt))
    regions = tuple(replace(r, position=tuple(np.add(source.position, offset)),
                            half_size=(.040, *source.half_size[1:])) if r.id == destination else r
                    for r in layout.scene.contact_regions)
    name = "easy_slab_rf_v1"
    scene = replace(layout.scene, contact_regions=regions,
                    metadata={**layout.scene.metadata, "layout_id": name})
    return replace(layout, name=name, scene=scene)


class NativeAudit(NativeContactEnv):
    """Read-only raw RF row validation at all three Native solve epochs."""

    def __init__(self, cm, pose):
        self.raw = {}
        super().__init__(cm, pose)

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        cm, m = self.contact_model, self.model
        shoe = int(cm.collision_geoms[RF])
        holds = [int(cm.source[RF]), int(cm.destinations[RF])]
        geoms = [int(cm.hold_geoms[h]) for h in holds]
        rf = np.zeros((2, 5))  # gap, manifolds, raw normal, raw slip, inadmissible loaded rows
        for row, h, g in zip(rf, holds, geoms, strict=True):
            row[:2] = mj.mj_geomDistance(m, d, shoe, g, 1., None), e.manifold_count[RF, h]
        wrench = np.empty(6)
        sole_n = d.geom_xmat[cm.limb_geoms[RF]].reshape(3, 3)[:, 2]
        for j, c in enumerate(d.contact):
            if shoe not in (c.geom1, c.geom2) or not self._assembled(d, j, c):
                continue
            g = c.geom1 if c.geom2 == shoe else c.geom2
            if g not in geoms:
                continue
            k = geoms.index(g)
            mj.mj_contactForce(m, d, j, wrench)
            rf[k, 2] += max(0., wrench[0])
            if np.linalg.norm(wrench[:3]) <= FORCE_TOLERANCE:
                continue
            n = (1. if c.geom2 == shoe else -1.) * c.frame[:3]
            v = self._pair_velocity(d, RF, holds[k], c.pos, qvel)
            slip = np.linalg.norm(v - (v @ n) * n)
            rf[k, 3] = max(slip, rf[k, 3])
            valid = (-cm.rules.max_penetration_m < c.dist <= 0.
                     and min(sole_n @ n, cm.foot_normals[holds[k]] @ n) >= MIN_NORMAL_ALIGNMENT
                     and np.sum(np.abs(wrench[1:3]) / np.maximum(c.friction[:2], 1e-12)) <= wrench[0] + FORCE_TOLERANCE
                     and slip <= MAX_SLIP_SPEED)
            rf[k, 4] += not valid
        self.raw[id(e)] = rf
        return e


class ScratchPath:
    def __init__(self, cm, seed):
        self.cm, self.m = cm, cm.native
        self.d = d = mj.MjData(self.m)
        self.ik = FootReferenceWorkspace(self.m)
        self.shoe, self.box = int(cm.collision_geoms[RF]), int(cm.limb_geoms[RF])
        self.src, self.dst = (int(cm.hold_geoms[h]) for h in (cm.source[RF], cm.destinations[RF]))
        self.leg = {self.m.body(f"right_{part}").id for part in ("thigh", "shin", "foot")}
        self.pairs = sorted({int(b if a == self.shoe else a) for a, b in
                             zip(self.m.pair_geom1, self.m.pair_geom2) if self.shoe in (a, b)})
        if not {self.src, self.dst, self.m.geom("resting_wall_geom").id}.issubset(self.pairs):
            raise ValueError("Missing explicit RF mesh/tread or RF mesh/wall pair")
        d.qpos[:] = seed
        mj.mj_kinematics(self.m, d)
        self.rot = d.geom_xmat[self.src].reshape(3, 3).copy()
        if not np.allclose(self.rot, d.geom_xmat[self.dst].reshape(3, 3)):
            raise ValueError("Expected parallel treads")
        self.origins = [d.geom_xpos[g] + self.m.geom_size[g, 2] * self.rot[:, 2]
                        for g in (self.src, self.dst)]
        self.delta = self.rot.T @ (self.origins[1] - self.origins[0])

    def sample(self, q, allow=None):
        m, d = self.m, self.d
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        gaps = {g: float(mj.mj_geomDistance(m, d, self.shoe, g, 1., None)) for g in self.pairs}
        closest = min((g for g in gaps if g != allow), key=gaps.get)
        unexpected = [c for c in d.contact if (m.geom_bodyid[c.geom1] in self.leg or m.geom_bodyid[c.geom2] in self.leg)
                      and not (allow is not None and {c.geom1, c.geom2} == {self.shoe, allow})]
        return dict(min_other_gap_m=gaps[closest], closest_other=m.geom(closest).name,
                    source_gap_m=gaps[self.src], destination_gap_m=gaps[self.dst],
                    unexpected_leg_rows=[dict(pair=[m.geom(g).name for g in (c.geom1, c.geom2)],
                                              distance_m=float(c.dist)) for c in unexpected])

    def route(self, seed):
        d, m = self.d, self.m
        d.qpos[:] = seed
        mj.mj_kinematics(m, d)
        site = int(self.cm.limb_sites[RF])
        start, start_rot = d.site_xpos[site].copy(), d.geom_xmat[self.box].reshape(3, 3).copy()
        # Put the anatomical flat sole on the tread at the same X/Y registration
        # as at entry. Only its normal coordinate is corrected for mesh compression.
        sole = d.geom_xpos[self.box] - m.geom_size[self.box, 2] * start_rot[:, 2]
        site_above_sole = float((start - sole) @ self.rot[:, 2])
        landing = start + self.rot @ self.delta
        landing += self.rot[:, 2] * (site_above_sole - (landing - self.origins[1]) @ self.rot[:, 2])
        lift = start + LIFT_M * self.rot[:, 2]
        cross = landing + self.rot[:, 2] * ((lift - landing) @ self.rot[:, 2])
        hover = landing + HOVER_M * self.rot[:, 2]
        touch = landing - .00005 * self.rot[:, 2]
        goals = (("lift", lift, start_rot), ("cross", cross, self.rot),
                 ("hover", hover, self.rot), ("touch", touch, self.rot))
        report = dict(status="sampled_path", waypoints=[], source_site_world_m=start.tolist(),
                      source_to_destination_tread_m=self.delta.tolist(),
                      source_to_destination_world_m=(self.rot @ self.delta).tolist(),
                      tread_size_m=[(2 * m.geom_size[g]).tolist() for g in (self.src, self.dst)],
                      lateral_edge_gap_m=float(self.delta[0] - sum(m.geom_size[g, 0] for g in (self.src, self.dst))),
                      site_chord_m=float(np.linalg.norm(touch - start)),
                      waypoint_polyline_m=float(sum(np.linalg.norm(b - a) for a, b in
                                                   zip((start, lift, cross, hover), (lift, cross, hover, touch)))),
                      commanded_in_live="lift, cross, hover only; never touch")
        q, states, samples = seed.copy(), [seed.copy()], []
        for name, point, rot in goals:
            try:
                sol = solve_foot_reference(m, q, Limb.RIGHT_FOOT, Frame(tuple(point), tuple(map(tuple, rot))),
                                           max_iterations=55, tolerance=1e-6, workspace=self.ik)
            except ValueError as exc:
                report.update(status="scratch_ik_stop", blocker=dict(segment=name, reason=str(exc)))
                break
            row = dict(name=name, site_world_m=point.tolist(), site_error_m=sol.position_error,
                       orientation_error_rad=sol.orientation_error, iterations=sol.iterations)
            report["waypoints"].append(row)
            if not sol.converged:
                report.update(status="scratch_ik_stop", blocker=sol.reason)
                break
            nxt = np.asarray(sol.qpos)
            states.append(nxt)
            count = max(12, int(np.ceil(np.max(np.abs(nxt - q)) / .004)))
            row["checked_interpolation_samples"] = count + 1
            for k in range(count + 1):
                state = q + (nxt - q) * (k / count)
                allow = self.src if name == "lift" else self.dst if name == "touch" else None
                s = self.sample(state, allow)
                samples.append(state)
                if (s["unexpected_leg_rows"] or s["min_other_gap_m"] <= PLAN_CLEAR_M
                        or name == "lift" and s["source_gap_m"] <= -self.cm.rules.max_penetration_m
                        or name == "lift" and k == count and s["source_gap_m"] <= PLAN_CLEAR_M
                        or name == "touch" and s["destination_gap_m"] <= -self.cm.rules.max_penetration_m):
                    report.update(status="scratch_collision_stop", blocker=dict(segment=name, fraction=k / count, **s))
                    row["checked_interpolation_samples"] = k + 1
                    return report, states, samples, goals
                if k == 0 or s["min_other_gap_m"] < row["worst_sample"]["min_other_gap_m"]:
                    row["worst_sample"] = dict(fraction=k / count, **s)
            row["endpoint"] = s
            if name == "touch":
                contacts = [c for c in self.d.contact if {c.geom1, c.geom2} == {self.shoe, self.dst}]
                alignment = [float(self.rot[:, 2] @ ((1. if c.geom2 == self.shoe else -1.) * c.frame[:3]))
                             for c in contacts]
                row["tread_manifold_alignments"] = alignment
                row["manifold_points_tread_m"] = [((c.pos - self.origins[1]) @ self.rot).tolist() for c in contacts]
                if not alignment or min(alignment) < MIN_NORMAL_ALIGNMENT:
                    report.update(status="scratch_touch_not_on_tread")
            q = nxt
        return report, states, samples, goals


def run(cm, seed, ff, out, *, motion, unload_share, ramp_s):
    env = NativeAudit(cm, seed)
    m, d, dt = env.model, env.data, env.dt
    motors, motor = stance.MotorMap.from_model(m), GoalMotor(m)
    leg = motors.legs & np.char.startswith(np.asarray(motors.names), "right_")
    source = dict(enumerate(map(int, cm.source)))
    pairs = {i: frozenset((int(cm.collision_geoms[i]), int(cm.hold_geoms[h]))) for i, h in source.items()}
    allowed = set(pairs.values())
    retained = {i: h for i, h in source.items() if i != RF}
    ref, rate = d.qpos[motors.qadr].copy(), np.zeros(m.nu)
    prior = ref.copy()
    trace, status = [], dict(status="entry_timeout", entry_qualified=False, transfer_qualified=False)
    phase, age, calm_ticks, gate, detached = "rest", 0, 0, 0, False
    trial_ff, wanted = ff, prior.copy()
    clear_ticks, hovering = 0, 0
    phase_code = {name: i for i, name in enumerate(("rest", "unload", "lift", "cross", "hover"))}
    limits_s = dict(rest=REST_S, unload=ramp_s + 2., lift=2.5, cross=4., hover=3.)
    status["phase_codes"] = phase_code
    status["limits_s"] = limits_s
    status["unload_profile"] = dict(nominal_feet_fraction=unload_share, ramp_s=ramp_s)
    screen = ScratchPath(cm, seed)
    initial = screen.sample(seed, screen.src)
    status["reset_scratch"] = initial
    bad_reset = [dict(pair=[m.geom(g).name for g in (c.geom1, c.geom2)], distance_m=float(c.dist))
                 for c in d.contact if c.dist <= -cm.rules.max_penetration_m
                 or (c.dist < -1e-6 and frozenset((c.geom1, c.geom2)) not in allowed)]
    if bad_reset or initial["unexpected_leg_rows"] or initial["destination_gap_m"] <= stance.CLEAR_M:
        return dict(status, status="reset_collision_stop", unexpected_reset_rows=bad_reset)

    for tick in range(round(sum(limits_s.values()) / dt)):
        try:
            if phase == "unload":
                trial_ff = ff + stance.smooth(age * dt / ramp_s) * (alt_ff - ff)
            pre = stance.speed(d, motors)
            next_ref, next_rate, ctrl = motor.command(d, ref, rate, wanted, trial_ff)
            if detached:
                # Refuse to advance on a short coast or a next-reference ray
                # that would erase clearance. These are not force predictions.
                coast = d.qpos.copy()
                mj.mj_integratePos(m, coast, d.qvel, .020)
                ray = d.qpos.copy()
                ray[motors.qadr[leg]] = next_ref[leg]
                predictions = [screen.sample(p) for p in (coast, (d.qpos + ray) * .5, ray)]
                if any(p["min_other_gap_m"] <= stance.CLEAR_M or p["unexpected_leg_rows"] for p in predictions):
                    status.update(status="clearance_lookahead_stop", phase=phase, predictions=predictions)
                    break
            ref, rate = next_ref, next_rate
            env.raw.clear()
            step = env.step(ctrl, np.full(2, int(tick == 0)), cm.source[:2])
        except (ValueError, RuntimeError) as exc:
            status.update(status="operational_stop", phase=phase, reason=str(exc))
            break
        epochs = step.applied, step.endpoint, step.current
        rf = np.stack([env.raw[id(e)] for e in epochs])
        gaps_clear = (rf[:, :, 0] > stance.CLEAR_M) & (rf[:, :, 1] == 0)
        src_clear, dst_clear = gaps_clear.all(axis=0)
        issues = stance.guard(env, step, motors, source if phase == "rest" else retained,
                              allowed if not detached else allowed - {pairs[RF]})
        if not tick and not step.acquired.all():
            issues["capture"] = [ReleaseReason(int(r)).name for r in step.trial_reason]
        if not dst_clear:
            issues["destination"] = "not clear"
        if rf[:, 0, 4].any():
            issues["source_rows"] = "inadmissible raw RF load"
        if phase == "unload" and rf[:, 0, 0].max() > stance.CLEAR_M:
            issues["source"] = "separation before unload qualification"
        if phase == "lift" and np.any(~gaps_clear[:, 0] & (rf[:, 0, 2] > unload_limit)):
            issues["source_reload"] = rf[:, 0, 2].tolist()
        if detached and not src_clear:
            issues["source_clearance"] = "lost after separation"
        calm = bool((np.maximum(pre, stance.speed(d, motors)) <= stance.CALM).all() and not step.violation_s.any())
        feet = np.stack([e.contacts.normal_N[stance.FEET, cm.source[2:]] for e in epochs])
        slip = np.stack([e.contacts.slip_mps[stance.FEET, cm.source[2:]] for e in epochs])
        point = d.site_xpos[cm.limb_sites[RF]].copy()
        trace.append(dict(time=float(d.time), qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=ctrl.copy(),
                          ref_rad=ref.copy(), rate_rad_s=rate.copy(), anchors=m.eq_data.copy(),
                          eq_active=d.eq_active.copy(), stamina=step.stamina.copy(), clean=not issues,
                          calm=calm, phase=phase_code[phase], rf_site_world_m=point, rf_audit=rf,
                          foot_N=feet, foot_slip_mps=slip, hand_load_N=np.stack([np.linalg.norm(e.load_world, axis=1)
                                                                              for e in epochs])))
        age += 1
        if issues:
            status.update(status="guard_stop", phase=phase, failure=issues)
            break
        if phase == "rest":
            calm_ticks = calm_ticks + 1 if calm else 0
            if age >= round(REST_S / dt):
                status["final_entry_calm_s"] = calm_ticks * dt
                if calm_ticks < round(stance.WINDOW / dt):
                    status.update(status="entry_not_calm")
                    break
                status.update(status="entry_qualified", entry_qualified=True, entry_s=float(d.time))
                screen = ScratchPath(cm, d.qpos)
                plan, knots, samples, goals = screen.route(d.qpos.copy())
                status["scratch_path"] = plan
                np.savez_compressed(out / "scratch-path.npz", qpos=knots, sampled_qpos=samples,
                                    state_kind="scratch_only_not_simulated")
                if plan["status"] != "sampled_path" or not motion:
                    break
                entry_load = float(np.stack([r["rf_audit"][:, 0, 2] for r in trace[-round(.20 / dt):]]).mean())
                unload_limit = .20 * entry_load
                status["unload_baseline_N"] = entry_load
                status["unload_limit_N"] = unload_limit
                intent = {limb: cm.hold_ids[h] for limb, h in zip(Limb, cm.source) if limb is not Limb.RIGHT_FOOT}
                # Use the real LF mesh load centroid, not box overlap, to fit the prior.
                lf_point = step.current.contacts.point_world[LF, cm.source[LF]].copy()
                try:
                    fit = estimate_support_torques(m, cm.layout.scene, cm.profile, d.qpos.copy(), intent,
                                                   foot_points={Limb.LEFT_FOOT: lf_point},
                                                   allocation_mode="constrained", motor_reserve_fraction=.1,
                                                   nominal_feet_fraction=unload_share)
                except ValueError as exc:
                    status.update(status="unload_allocation_stop", reason=str(exc))
                    break
                alt_ff = np.array([fit["torques_Nm"][n] for n in motors.names])
                status["unload_motor_prior_Nm"] = alt_ff.tolist()
                phase, age = "unload", 0
        elif phase == "unload":
            status["best_unload_load_N"] = min(status.get("best_unload_load_N", np.inf), float(rf[:, 0, 2].max()))
            gate = gate + 1 if (rf[:, 0, 2] <= unload_limit).all() else 0
            status["longest_unload_gate_s"] = max(status.get("longest_unload_gate_s", 0.), gate * dt)
            if gate >= round(UNLOAD_S / dt) and age > round(ramp_s / dt):
                phase, age = "lift", 0
                trial_ff = alt_ff
                wanted[leg] = knots[1][motors.qadr[leg]]
                status["lift_command_s"] = float(d.time)
        elif phase == "lift":
            if src_clear:
                if not detached:
                    status["first_clean_separation_s"] = float(d.time)
                detached = True
                clear_ticks += 1
            if clear_ticks >= round(UNLOAD_S / dt) and np.linalg.norm(point - goals[0][1]) <= .010:
                phase, age = "cross", 0
                wanted[leg] = knots[2][motors.qadr[leg]]
                status["cross_command_s"] = float(d.time)
        elif phase == "cross" and np.linalg.norm(point - goals[1][1]) <= .010:
            phase, age = "hover", 0
            wanted[leg] = knots[3][motors.qadr[leg]]
            status["hover_command_s"] = float(d.time)
        elif phase == "hover":
            # Endpoint hover is not landing permission for a different owner.
            velocity = np.empty(6)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_SITE, int(cm.limb_sites[RF]), velocity, 0)
            rot = d.geom_xmat[cm.limb_geoms[RF]].reshape(3, 3)
            angle = np.arccos(np.clip((np.trace(screen.rot.T @ rot) - 1.) / 2., -1., 1.))
            good = (calm and np.linalg.norm(point - goals[2][1]) <= .005 and angle <= np.deg2rad(2.)
                    and np.linalg.norm(velocity[3:]) <= .010 and np.linalg.norm(velocity[:3]) <= .05)
            hovering = hovering + 1 if good else 0
            if hovering >= round(FLIGHT_DWELL_S / dt):
                status.update(status="hover_prefix_qualified", hover_s=float(d.time))
                break
        if age >= round(limits_s[phase] / dt):
            status.update(status=f"{phase}_timeout", phase=phase)
            break
    if trace:
        arrays = {k: np.asarray([row[k] for row in trace]) for k in trace[0]}
        np.savez_compressed(out / "unified-trace.npz", **arrays)
        clean = arrays["clean"]
        last = np.flatnonzero(clean)
        status.update(terminal_s=float(d.time), last_clean_s=float(arrays["time"][last[-1]]) if last.size else None,
                      peak_foot_slip_mps=arrays["foot_slip_mps"].max((0, 1)).tolist())
        if status["entry_qualified"]:
            idx = round(REST_S / dt) - 1
            disp = arrays["rf_site_world_m"][idx:] - arrays["rf_site_world_m"][idx]
            good = clean[idx:]
            status.update(entry_foot_N=arrays["foot_N"][idx].tolist(), entry_hand_N=arrays["hand_load_N"][idx].tolist(),
                          peak_clean_rf_site_travel_m=float(np.linalg.norm(disp[good], axis=1).max()),
                          peak_clean_rf_site_axis_travel_m=(np.abs(disp[good] @ screen.rot)).max(axis=0).tolist())
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="fresh directory under an existing parent")
    parser.add_argument("--static-only", action="store_true", help="stop after entry and scratch path")
    parser.add_argument("--unload-share", type=float, default=.65, help="nominal load share in three-support prior")
    parser.add_argument("--ramp-s", type=float, default=3., help="duration of preload blend in seconds")
    args = parser.parse_args()
    if not (.45 <= args.unload_share <= .75 and 2. <= args.ramp_s <= 6.):
        parser.error("Require .45 <= unload-share <= .75 and 2 <= ramp-s <= 6")
    args.out.mkdir(exist_ok=False)
    layout = easy_slab()
    stock = build_contact_model(layout, Variant.DIRECTIONAL)
    cm = build_contact_model(layout, Variant.DIRECTIONAL, shoe="toe-v1")
    (args.out / "model.xml").write_text(cm.xml)
    prep = prepare_unified_source(stock)
    report = dict(backend="MuJoCo Native CPU", mujoco=mj.__version__, layout=layout.name, variant=cm.variant.value,
                  shoe=cm.shoe, model_sha256=cm.model_sha256, stock_seed_model_sha256=stock.model_sha256,
                  dt_s=float(cm.native.opt.timestep), stock_preparation_failure=prep.failure_reason,
                  epochs=list(stance.EPOCHS), foot_order=["LF", "RF"], rf_audit_holds=["source", "destination"],
                  rf_audit_fields=["gap_m", "manifold_count", "raw_normal_N", "raw_slip_mps", "bad_loaded_rows"])
    if prep.failure_reason:
        report.update(status="stock_seed_preparation_stop", entry_qualified=False, transfer_qualified=False)
    else:
        for field in ("jnt_qposadr", "jnt_dofadr", "jnt_range", "actuator_trnid", "actuator_gear",
                      "actuator_ctrlrange", "body_mass", "body_inertia", "body_ipos", "body_iquat"):
            np.testing.assert_array_equal(getattr(cm.native, field), getattr(stock.native, field), err_msg=field)
        q, ff = np.asarray(prep.qpos), np.asarray(prep.torque_ff)
        report.update(seed_qpos=q.tolist(), seed_ff_Nm=ff.tolist())
        report.update(run(cm, q, ff, args.out, motion=not args.static_only,
                          unload_share=args.unload_share, ramp_s=args.ramp_s))
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['status']}: entry={report['entry_qualified']}, transfer={report['transfer_qualified']}; {args.out}")


if __name__ == "__main__":
    main()
