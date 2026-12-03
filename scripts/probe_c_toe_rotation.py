#!/usr/bin/env python3
"""Native CPU pointed-toe probe: unload first, then try a small guarded yaw."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

if __package__:
    from . import probe_c_body_toe as toe
else:
    import probe_c_body_toe as toe

from boulder_v1.support import MIN_FOOT_LOAD


RF = 3
CASES = ("toe-lift-reference", "reaction-redistribution")
PHASES = ("settle", "unload", "yaw", "hold")
LIFT_M, UNLOAD_RAMP_S, UNLOAD_HOLD_S = .020, 2., .5
LOW_LOAD_FRACTION, UNLOAD_DWELL_S = .60, .10
YAW_DEG, YAW_RAMP_S, YAW_HOLD_S = 12., 3., .5
MIN_YAW_DEG, MIN_TOE_SHARE = 8., .95


def leg_waypoints(cm, live, *, lift_m=0., yaw_deg=0.):
    """Scratch RF-only IK from a measured frame; never used to reset live state."""
    i, m = RF, cm.native
    box, site = cm.limb_geoms[i], cm.limb_sites[i]
    tread = live.geom_xmat[cm.hold_geoms[cm.source[i]]].reshape(3, 3)
    rot = live.geom_xmat[box].reshape(3, 3)
    landmark = live.geom_xpos[box] + rot @ toe.TOE_POINT
    site_from_toe = rot.T @ (live.site_xpos[site] - landmark)
    q, details = [live.qpos.copy()], []
    for fraction in (1/3, 2/3, 1.):
        a = np.deg2rad(yaw_deg * fraction)
        c, s = np.cos(a), np.sin(a)
        turn = tread @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ tread.T @ rot
        target = toe.Frame(tuple(landmark + fraction * lift_m * tread[:, 2] + turn @ site_from_toe),
                           tuple(map(tuple, turn)))
        sol = toe.solve_foot_reference(m, q[-1], toe.Limb.RIGHT_FOOT, target, max_iterations=toe.IK_ITERS)
        details.append(dict(fraction=fraction, converged=sol.converged, iterations=sol.iterations,
                            position_error_m=sol.position_error, orientation_error_rad=sol.orientation_error,
                            reason=sol.reason))
        if not sol.converged:
            return None, details
        q.append(np.asarray(sol.qpos))
    return np.stack(q), details


def redistributed_ff(env, motors, load):
    """Map a zero-root-wrench reaction delta to hinge torques at the settled pose."""
    cm, m, d = env.contact_model, env.model, env.data
    e = env.telemetry
    blocks = []
    for i, (h, body) in enumerate(zip(cm.source, cm.limb_bodies)):
        if i < 2:
            eq = cm.eq_lookup[i, h]
            start = 0 if m.eq_obj1id[eq] == body else 3
            point = d.xpos[body] + d.xmat[body].reshape(3, 3) @ m.eq_data[eq, start:start+3]
        else:
            point = e.contacts.point_world[i, h]
        jac = np.empty((3, m.nv))
        mj.mj_jac(m, d, jac, None, point, int(body))
        blocks.append(jac.T)
    mapping = np.concatenate(blocks, axis=1)
    normal = cm.foot_normals[cm.source[RF]]
    rows = np.vstack((mapping[:6], np.r_[np.zeros(9), normal]))
    target = np.r_[np.zeros(6), -.60 * load]  # Aim below the measured yaw-entry gate.
    delta, _, rank, _ = np.linalg.lstsq(rows, target, rcond=None)
    residual = rows @ delta - target
    if rank != len(rows) or np.max(np.abs(residual)) > 1e-8:
        raise ValueError("Reaction delta cannot preserve the six free-root balance rows")
    tau = -(mapping @ delta)[motors.vadr]
    return tau, dict(predicted_reaction_delta_world_N=delta.reshape(4, 3).tolist(),
                     predicted_rf_tread_normal_delta_N=float(delta[-3:] @ normal),
                     max_balance_residual=float(np.max(np.abs(residual))), hinge_delta_Nm=tau.tolist())


def trace_row(env, motors, epochs, audits, phase, clean, ref, ff, intent, yaw_command, saturated):
    cm, m, d = env.contact_model, env.model, env.data
    feet = [[a["feet"][i] for i in range(2)] for a in audits]
    normals = cm.foot_normals[cm.source[2:]]
    forces = np.stack([e.collision_world[toe.FEET, cm.source[2:]] for e in epochs])
    shear = forces - (forces * normals).sum(axis=-1, keepdims=True) * normals
    raw_slip = [[f["raw_peak_positive_slip_mps"] for f in pair] for pair in feet]
    return dict(time=d.time, epoch_time_s=[e.time_s for e in epochs], phase=PHASES.index(phase),
                qpos=d.qpos.copy(), qvel=d.qvel.copy(), anchors=m.eq_data.copy(), eq_active=d.eq_active.copy(),
                ctrl=d.ctrl.copy(), reference_rad=ref.copy(), feedforward_Nm=ff.copy(), ctrl_saturated=saturated,
                hand_intent=intent, grip_target=cm.source[:2], clean=clean, yaw_command_deg=yaw_command,
                root_motor_generalized_force=d.qfrc_actuator[:6].copy(),
                max_abs_applied_force=float(max(np.max(np.abs(d.qfrc_applied)), np.max(np.abs(d.xfrc_applied)))),
                hand_hold=[e.hand_hold for e in epochs], grip_valid=[e.grip_valid for e in epochs],
                hand_on_hold_N=[e.load_world for e in epochs], violation_s=env.violation_s.copy(),
                stamina=env.stamina.copy(), release_reason=env.release_reason.copy(),
                foot_support=[e.foot_support[toe.FEET - 2, cm.source[2:]] for e in epochs],
                foot_normal_N=[[f["raw_loaded_normal_N"] for f in pair] for pair in feet],
                foot_owner_normal_N=[[f["owner_normal_N"] for f in pair] for pair in feet],
                foot_shear_world_N=shear, foot_shear_N=np.linalg.norm(shear, axis=-1),
                foot_sum_row_tangent_N=[[sum(np.linalg.norm(r["tangent_N"]) for r in f["rows"]
                                          if r["assembled"] and r["normal_N"] > toe.FORCE_TOLERANCE)
                                         for f in pair] for pair in feet],
                foot_peak_directional_friction_fraction=[[max((sum(np.abs(r["tangent_N"]) / r["friction"])
                                                              / r["normal_N"] for r in f["rows"] if r["assembled"]
                                                              and r["normal_N"] > toe.FORCE_TOLERANCE), default=0.)
                                                         for f in pair] for pair in feet],
                foot_slip_mps=raw_slip, peak_support_slip_mps=float(np.max(raw_slip)),
                foot_manifolds=[[f["owner_manifolds"] for f in pair] for pair in feet],
                foot_yaw_deg=[[f["tread_yaw_deg"] for f in pair] for pair in feet],
                foot_pitch_deg=[[f["nose_down_deg"] for f in pair] for pair in feet],
                rf_toe_point_world_m=[pair[1]["toe_point_world_m"] for pair in feet],
                rf_toe_load_fraction=[pair[1]["raw_toe_load_fraction"] or 0. for pair in feet],
                rf_gap_m=[pair[1]["gap_m"] for pair in feet],
                rf_heel_clearance_m=[pair[1]["heel_box_corner_height_over_tread_plane_m"] for pair in feet],
                force_world_N=np.vstack((-epochs[-1].load_world, forces[-1])),
                foot_bands_N=epochs[-1].contacts.regions_N[toe.FEET, cm.source[2:]])


def wrap(deg):
    return (deg + 180.) % 360. - 180.


def snapshot(row):
    keys = ("time", "epoch_time_s", "foot_normal_N", "foot_owner_normal_N", "foot_shear_N", "foot_sum_row_tangent_N",
            "foot_peak_directional_friction_fraction", "foot_slip_mps", "foot_support", "foot_manifolds", "foot_yaw_deg",
            "foot_pitch_deg", "rf_toe_load_fraction", "rf_gap_m", "rf_heel_clearance_m", "yaw_command_deg", "hand_on_hold_N")
    return dict(phase=PHASES[row["phase"]], clean=row["clean"], **{k: np.asarray(row[k]).tolist() for k in keys})


def run(cm, shoes, pose, ff, case, path):
    env = toe.AnatomicalFrameEnv(cm, pose, shoes)
    m, d, dt = env.model, env.data, env.dt
    motors = toe.MotorMap.from_model(m)
    pairs = toe.source_pairs(cm, shoes)
    allowed = set(map(frozenset, pairs))
    names = [tuple(m.geom(int(g)).name for g in p) for p in pairs]
    preflight = toe.inspect_pose_geometry(m, pose, names)
    bad = [v.geoms for v in preflight.violations if v.classification != "UNCERTIFIED"]
    bad_rows = [dict(pair=env.pair_names([(c.geom1, c.geom2)])[0], distance_m=float(c.dist)) for c in d.contact
                if c.dist <= -cm.rules.max_penetration_m
                or c.dist < -1e-6 and frozenset((c.geom1, c.geom2)) not in allowed]
    result = dict(status="complete", preflight=dict(classification=preflight.classification, reason=preflight.reason,
                  pair_counts=dict(preflight.pair_counts), rejected_pairs=bad, bad_manifold_rows=bad_rows))
    required = dict(enumerate(cm.source))  # RF remains a required support in every phase.
    base = pose[motors.qadr].copy()
    ref, ff_now = base, ff
    e = env.telemetry
    rows = [trace_row(env, motors, (e,) * 3, (env.audit[id(e)],) * 3, "settle", False,
                      ref, ff_now, np.zeros(2, int), 0., np.zeros(m.nu, bool))]
    calm_streak = unload_streak = best_unload = 0
    unload_knots = np.zeros((4, m.nu))
    delta_ff = np.zeros(m.nu)
    yaw_knots = yaw_base = None
    n_rest = round(toe.REST_S / dt)
    n_unload = round((UNLOAD_RAMP_S + UNLOAD_HOLD_S) / dt)
    n_yaw = round(YAW_RAMP_S / dt)
    n_hold = round(YAW_HOLD_S / dt)
    phase_start = n_rest

    def offset(knots, progress):
        k = toe.smooth(progress) * (len(knots) - 1)
        i = min(int(k), len(knots) - 2)
        return knots[i] + (k - i) * (knots[i+1] - knots[i])

    def stop(status, **fields):
        result.update(status=status, failure=dict(next_tick=len(rows), time_s=float(d.time), **fields))

    if bad or bad_rows or (not preflight.feasible and preflight.reason != "Unsupported signed-distance geometry combination"):
        stop("reset_preflight_stop")
    else:
        for tick in range(n_rest + n_unload + n_yaw + n_hold):
            phase, command = "settle", 0.
            if tick == n_rest:
                result["settled"] = snapshot(rows[-1])
                if calm_streak < round(toe.WINDOW / dt):
                    stop("settle_dwell_blocked", calm_dwell_s=calm_streak * dt)
                    break
                load0 = float(rows[-1]["foot_normal_N"][-1][1])
                if load0 <= MIN_FOOT_LOAD:
                    stop("settle_load_blocked", rf_normal_N=load0)
                    break
                gate = LOW_LOAD_FRACTION * load0
                result["unload_limit_N"] = gate
                try:
                    if case == "toe-lift-reference":
                        goals, result["unload_ik"] = leg_waypoints(cm, d, lift_m=LIFT_M)
                        if goals is None:
                            stop("unload_ik_blocked")
                            break
                        unload_knots = goals[:, motors.qadr] - goals[0, motors.qadr]
                    else:
                        delta_ff, result["redistribution"] = redistributed_ff(env, motors, load0)
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                    stop("unload_planning_blocked", reason=str(exc))
                    break
            if tick >= n_rest and yaw_knots is None:
                phase = "unload"
                elapsed = (tick - n_rest) * dt
                if unload_streak >= round(UNLOAD_DWELL_S / dt):
                    # Latch the achieved unload command; do not keep pushing toward the plan's endpoint.
                    result["yaw_entry"] = snapshot(rows[-1])
                    result["unload_blend_at_yaw_entry"] = float(toe.smooth(elapsed / UNLOAD_RAMP_S))
                    try:
                        goals, result["yaw_ik"] = leg_waypoints(cm, d, yaw_deg=YAW_DEG)
                    except (RuntimeError, ValueError) as exc:
                        stop("yaw_ik_blocked", reason=str(exc))
                        break
                    if goals is None:
                        stop("yaw_ik_blocked")
                        break
                    yaw_knots = goals[:, motors.qadr] - goals[0, motors.qadr]
                    yaw_base, phase_start = ref.copy(), tick
                elif tick - n_rest >= n_unload:
                    stop("unload_dwell_blocked", required_load_N=gate, final_dwell_s=unload_streak * dt)
                    break
                else:
                    progress = (elapsed + dt) / UNLOAD_RAMP_S
                    ref = base + offset(unload_knots, progress)
                    ff_now = ff + toe.smooth(progress) * delta_ff
            if yaw_knots is not None:
                age = tick - phase_start
                if age >= n_yaw + n_hold:
                    break
                phase = "yaw" if age < n_yaw else "hold"
                progress = (age + 1) / n_yaw
                command = YAW_DEG * toe.smooth(progress)
                ref = yaw_base + offset(yaw_knots, progress)
            off = (ref < motors.limits[:, 0]) | (ref > motors.limits[:, 1])
            if off.any():
                stop("reference_ROM", phase=phase, joints=[dict(name=motors.names[i], reference_deg=float(np.rad2deg(ref[i])),
                     range_deg=np.rad2deg(motors.limits[i]).tolist()) for i in np.flatnonzero(off)])
                break
            pre_speed = toe.speed(d, motors)
            raw = (ff_now + motors.kp * (ref - d.qpos[motors.qadr]) - motors.kd * d.qvel[motors.vadr]) / motors.gear
            ctrl = np.clip(raw, *m.actuator_ctrlrange.T)
            intent = np.full(2, int(tick == 0))
            env.audit.clear()
            try:
                step = env.step(ctrl, intent, cm.source[:2])
            except (RuntimeError, ValueError) as exc:
                stop("operational_abort", phase=phase, reason=str(exc))
                break
            issues = toe.guard(env, step, motors, required, allowed)
            if tick == 0 and not step.acquired.all():
                issues["capture"] = [toe.ReleaseReason(int(r)).name for r in step.trial_reason]
            epochs = (step.applied, step.endpoint, step.current)
            audits = [env.audit[id(e)] for e in epochs]
            row = trace_row(env, motors, epochs, audits, phase, not issues, ref, ff_now, intent, command, raw != ctrl)
            rows.append(row)
            if issues:
                result.update(status="guard_stop", failure=dict(tick=tick+1, phase=phase, issues=issues,
                              epochs=dict(zip(toe.EPOCHS, audits))))
                break
            if phase == "settle":
                calm = (np.maximum(pre_speed, toe.speed(d, motors)) <= toe.CALM).all() and not step.violation_s.any()
                calm_streak = calm_streak + 1 if calm else 0
            else:
                low = np.max(np.asarray(row["foot_normal_N"])[:, 1]) <= gate
                if phase == "unload":
                    unload_streak = unload_streak + 1 if low and not step.violation_s.any() else 0
                    best_unload = max(best_unload, unload_streak)
                elif not low:
                    result.update(status="yaw_reload_stop", failure=dict(tick=tick+1, phase=phase, limit_N=gate,
                                  epochs=dict(zip(toe.EPOCHS, audits))))
                    break

    moved = [r for r in rows if r["phase"] > 0]
    unloaded = [r for r in moved if r["phase"] == 1 and r["clean"]]
    if unloaded:
        minimum = min(unloaded, key=lambda r: np.max(np.asarray(r["foot_normal_N"])[:, 1]))
        result["best_unload_by_worst_epoch"] = snapshot(minimum)
    turning = [r for r in moved if r["phase"] >= 2]
    hold = [r for r in turning if r["phase"] == 3]
    result["qualified"] = False
    if turning:
        origin = result["yaw_entry"]["foot_yaw_deg"][-1][1]
        last_low_clean = next((r for r in reversed(turning) if r["clean"] and
                              np.max(np.asarray(r["foot_normal_N"])[:, 1]) <= gate), None)
        deltas = [wrap(np.asarray(r["foot_yaw_deg"])[:, 1] - origin) for r in hold]
        yaw_start_toe = np.asarray(rows[phase_start]["rf_toe_point_world_m"][-1])
        result["yaw"] = dict(last_low_load_clean_delta_deg=None if last_low_clean is None else
                             float(wrap(last_low_clean["foot_yaw_deg"][-1][1] - origin)),
                             terminal_delta_deg=float(wrap(turning[-1]["foot_yaw_deg"][-1][1] - origin)),
                             peak_toe_landmark_drift_m=float(max(np.linalg.norm(r["rf_toe_point_world_m"][-1] - yaw_start_toe)
                                                               for r in turning)),
                             min_toe_load_fraction=float(min(np.min(r["rf_toe_load_fraction"]) for r in turning)),
                             min_heel_clearance_m=float(min(np.min(r["rf_heel_clearance_m"]) for r in turning)),
                             hold_min_yaw_delta_deg=float(np.min(deltas)) if deltas else None)
        result["qualified"] = bool(result["status"] == "complete" and len(hold) == n_hold and
                                   np.min(deltas) >= MIN_YAW_DEG and
                                   result["yaw"]["min_toe_load_fraction"] >= MIN_TOE_SHARE and
                                   result["yaw"]["min_heel_clearance_m"] > 0.)
        if result["status"] == "complete" and not result["qualified"]:
            result["status"] = "yaw_goal_missed"
    arrays = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    path.mkdir()
    (path / "model.xml").write_text(cm.xml)
    np.savez_compressed(path / "unified-trace.npz", **arrays)
    return dict(result, steps=len(rows)-1, longest_unload_dwell_s=best_unload * dt, terminal=snapshot(rows[-1]),
                last_clean=next((snapshot(r) for r in reversed(rows) if r["clean"]), None),
                peak_root_motor_force=float(np.max(np.abs(arrays["root_motor_generalized_force"]))),
                peak_applied_force=float(np.max(arrays["max_abs_applied_force"])),
                saturated_ticks=int(arrays["ctrl_saturated"].any(axis=1).sum()),
                trace=f"{path.name}/unified-trace.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new artifact directory")
    args = parser.parse_args()
    args.out.mkdir()
    stock = toe.build_contact_model(toe.make_unified_layout("compact_anchor"), toe.Variant.DIRECTIONAL)
    cm, shoes = toe.mesh_model(stock)
    prep = toe.prepare_unified_source(stock)
    if prep.failure_reason or prep.qpos is None or prep.torque_ff is None:
        raise RuntimeError(f"Stock preparation failed: {prep.failure_reason}")
    pose, ik = toe.deliberate_pose(cm, np.asarray(prep.qpos))
    if not ik["converged"]:
        raise RuntimeError(f"Pointed reset IK failed: {ik}")
    report = dict(backend="MuJoCo Native CPU", mujoco=mj.__version__, layout="compact_anchor", variant=cm.variant.value,
                  dt_s=float(cm.native.opt.timestep), model_sha256=cm.model_sha256, pointed_ik=ik,
                  epochs=toe.EPOCHS, phases=PHASES, foot_order=["LF", "RF"], hand_order=["LH", "RH"],
                  limits=dict(slip_mps=toe.MAX_SLIP_SPEED, support_min_N=MIN_FOOT_LOAD, rest_s=toe.REST_S,
                              rest_calm_dwell_s=toe.WINDOW, lift_ref_m=LIFT_M, unload_ramp_s=UNLOAD_RAMP_S,
                              unload_hold_budget_s=UNLOAD_HOLD_S, unload_fraction=LOW_LOAD_FRACTION,
                              unload_dwell_s=UNLOAD_DWELL_S, yaw_command_deg=YAW_DEG, yaw_ramp_s=YAW_RAMP_S,
                              yaw_hold_s=YAW_HOLD_S, min_hold_yaw_deg=MIN_YAW_DEG, min_toe_fraction=MIN_TOE_SHARE),
                  cases={})
    ff = np.asarray(prep.torque_ff)
    for case in CASES:
        result = report["cases"][case] = run(cm, shoes, pose, ff, case, args.out / case)
        print(f"{case}: {result['status']} ({result['steps']} ticks), qualified={result['qualified']}")
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
