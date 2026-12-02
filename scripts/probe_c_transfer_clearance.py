#!/usr/bin/env python3
"""Bounded Native C high-step RF clearance probe; never lowers onto the destination."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import mujoco
import numpy as np

if __package__:
    from . import probe_large_body_motion as native
    from . import probe_c_landing as landing
else:
    import probe_large_body_motion as native
    import probe_c_landing as landing

from boulder_v1.support import MAX_SLIP_SPEED
from boulder_v1.goal_motor import FrameGoal, GoalMotor
from boulder_v1.unified_body import Variant


RF = landing.RF
LOOK_S = (.004, .010, .020)
BRANCH_S = 10.  # Allows ~7.2 s nominal waypoint ramps plus tracking and hover dwell.
WALL_BUDGET_S = 22.
SPEED_MPS = .090
PLAN_MARGIN_M = .002  # Scratch route buffer, not a new Native contact-law threshold.
ARCHIVE = (Path(__file__).resolve().parents[2] / "boulder_prototype-progressive-curriculum"
           / "outputs/large-motion-c-step-final")
AUTHORED_DIGEST = "9eb6701b994a89428a7ef7ee7ff2997d2554d64390ba216afc2b43ddefd09c6b"


class Clearance:
    """Scratch-only FK and sampled collision checks relative to the destination tread."""

    def __init__(self, probe):
        cm, motors = probe.cm, probe.motors
        self.m = m = cm.native
        self.d = mujoco.MjData(m)
        self.shoe = int(cm.limb_geoms[RF])
        self.src, self.dst = [int(cm.hold_geoms[h]) for h in (cm.source[RF], cm.destinations[RF])]
        self.obstacles = sorted({int(b if a == self.shoe else a) for a, b in zip(m.pair_geom1, m.pair_geom2)
                                 if self.shoe in (a, b)})
        if not {self.src, self.dst, m.geom("resting_wall_geom").id}.issubset(self.obstacles):
            raise ValueError("expected compiled shoe collision pairs")
        self.hip = m.body("right_thigh").id
        self.leg_bodies = {self.hip, m.body("right_shin").id, m.body("right_foot").id}
        self.leg = motors.legs & np.char.startswith(np.asarray(motors.names), "right_")
        self.qa, self.va = motors.qadr[self.leg], motors.vadr[self.leg]
        self.limits = motors.limits[self.leg]
        self.origin, self.rot = landing.foot_geometry(cm)
        self.jp, self.jr = np.empty((2, 3, m.nv))
        self.allowed = {native.pair(cm, i, h) for i, h in probe.required.items() if i != RF}

    def pose(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return landing.sole_center(self.m, self.d, self.shoe)

    def sample(self, q):
        d, m = self.d, self.m
        d.qpos[:] = q
        mujoco.mj_fwdPosition(m, d)
        gaps = {g: float(mujoco.mj_geomDistance(m, d, self.shoe, g, 1., None)) for g in self.obstacles}
        closest = min(gaps, key=gaps.get)
        contacts = sorted({"/".join(sorted((m.geom(c.geom1).name, m.geom(c.geom2).name))) for c in d.contact
                           if (m.geom_bodyid[c.geom1] in self.leg_bodies or m.geom_bodyid[c.geom2] in self.leg_bodies)
                           and frozenset((c.geom1, c.geom2)) not in self.allowed})
        return dict(gap_m=gaps[closest], closest=m.geom(closest).name, source_gap_m=gaps[self.src],
                    destination_gap_m=gaps[self.dst], moving_leg_manifold=contacts,
                    rf_rom_ok=bool(((q[self.qa] >= self.limits[:, 0]) & (q[self.qa] <= self.limits[:, 1])).all()))

    def delta(self, d, center, sole, target, rotation):
        mujoco.mj_jac(self.m, d, self.jp, self.jr, center, int(self.m.geom_bodyid[self.shoe]))
        jac = np.vstack((self.jp[:, self.va], .12 * self.jr[:, self.va]))
        error = np.r_[target - center, .12 * landing.rotation_error(sole, rotation)]
        return np.linalg.solve(jac.T @ jac + 1e-5 * np.eye(self.qa.size), jac.T @ error)

    def ik(self, q, target, rotation):
        q = q.copy()
        for _ in range(65):
            center, sole = self.pose(q)
            if np.linalg.norm(center - target) < .0001 and np.linalg.norm(
                    landing.rotation_error(sole, rotation)) < .001:
                return q
            q[self.qa] = np.clip(q[self.qa] + np.clip(self.delta(self.d, center, sole, target, rotation), -.06, .06),
                                 *self.limits.T)
        return None

    def coast(self, q, v):
        predictions = []
        for t in LOOK_S:
            p = q.copy()
            mujoco.mj_integratePos(self.m, p, v, t)
            predictions.append(dict(horizon_s=t, **self.sample(p)))
        return predictions


def clear(sample, margin=native.CLEAR_M):
    return sample["gap_m"] > margin and not sample["moving_leg_manifold"] and sample["rf_rom_ok"]


def waypoint_path(screen, q, deadline):
    start, start_rot = screen.pose(q)
    hip = screen.d.xpos[screen.hip].copy()
    hip_rot = screen.d.xmat[screen.hip].reshape(3, 3).copy()
    x, y, z = screen.rot.T @ (start - screen.origin)
    hx, hy, hz = landing.TREAD_OFFSET_M + (0., 0., landing.HOVER_M)
    first = screen.sample(q)
    report = dict(status="no_sampled_route", start=first, trials=[], frame="frozen departure right thigh",
                  hip_world_m=hip.tolist(), hip_rotation_world=hip_rot.tolist())
    if not clear(first, PLAN_MARGIN_M):
        report["status"] = "unsafe_start"
        return report, None
    for backoff in (.025, .045, .065):
        for lift in (.025, .045, .065):
            if monotonic() >= deadline:
                report["status"] = "wall_time_budget"
                return report, None
            retreat, high = min(y, hy) - backoff, hz + lift
            path = [(np.array(t), r) for t, r in (
                ((x, retreat, z), start_rot), ((x, retreat, high), screen.rot),
                ((hx, retreat, high), screen.rot), ((hx, hy, high), screen.rot), ((hx, hy, hz), screen.rot))]
            samples, points, p = [], [], q
            trial = dict(backoff_m=backoff, extra_lift_m=lift, checked_samples=0)
            report["trials"].append(trial)
            last = start
            for index, (t, r) in enumerate(path):
                goal = screen.origin + screen.rot @ t
                p1 = screen.ik(p, goal, r)
                if p1 is None:
                    trial.update(failed_segment=index + 1, blocker="local_RF_IK")
                    break
                # Check the actual hinge interpolation, not just Cartesian waypoint endpoints.
                n = max(4, int(np.ceil(np.max(np.abs(p1 - p)) / .008)))
                for k in range(1, n + 1):
                    candidate = screen.sample(p + (k / n) * (p1 - p))
                    samples.append(candidate)
                    if not clear(candidate, PLAN_MARGIN_M):
                        trial.update(failed_segment=index + 1, blocker=candidate)
                        break
                if "blocker" in trial:
                    break
                point, sole = screen.pose(p1)
                points.append(dict(tread_m=t.tolist(), hip_relative_m=(hip_rot.T @ (point - hip)).tolist(),
                                   sole_rotation_hip=(hip_rot.T @ sole).tolist(), rf_hinges_rad=p1[screen.qa].tolist(),
                                   chord_m=float(np.linalg.norm(point - last)), **samples[-1]))
                last, p = point, p1
            trial["checked_samples"] = len(samples)
            if "blocker" not in trial:
                report.update(status="sampled_RF_route", waypoints=points, start_hip_relative_m=(hip_rot.T @ (start - hip)).tolist(),
                              chord_length_m=sum(a["chord_m"] for a in points),
                              worst_shoe_sample=min([first, *samples], key=lambda s: s["gap_m"]))
                return report, path
    return report, None


def run_native(probe, *, handoff=False):
    call = dict(moving=RF, feet_fraction=.65, unload_ramp_s=3., attempt_step=True)
    command = native.Command(duration_s=8.)
    if not handoff:
        return (*probe.trial(command, WALL_BUDGET_S, **call), None)
    original = native.foot_reference
    owner = None

    def stop_at_handoff(env, motors, moving, *, landing, **kwargs):
        nonlocal owner
        if landing:
            owner = env
            raise ValueError("intentional handoff after unchanged Native departure gate")
        return original(env, motors, moving, landing=False, **kwargs)

    # The upstream probe has no continuation callback. Intercept only its first
    # landing-reference request; the same live owner and solver history continue.
    with patch.object(native, "foot_reference", stop_at_handoff), patch.object(
            native, "EntryAuditEnv", lambda cm, pose, moving: landing.LandingEnv(cm, pose)):
        result, arrays = probe.trial(command, WALL_BUDGET_S, **call)
    return result, arrays, owner


def continue_hover(probe, env, prefix, prefix_result, screen, path, deadline, *, support_ik=False):
    cm, motors, dt = probe.cm, probe.motors, probe.dt
    m, d = env.model, env.data
    src, dst = int(cm.source[RF]), int(cm.destinations[RF])
    feet = native.FEET, [cm.source[2], dst]
    required = {i: h for i, h in probe.required.items() if i != RF}
    allowed = {native.pair(cm, i, h) for i, h in required.items()}
    ref, rate = prefix["ref_rad"][-1].copy(), prefix["rate_rad_s"][-1].copy()
    # Trial's three-support ramp is complete at the handoff; nonmoving motors
    # keep the original source reference and the same feedforward prior.
    prior = np.asarray(probe.prep.torque_ff)
    ff = prior + (np.asarray(prefix_result["entry"]["three_support_motor_ff_Nm"]) - prior)
    base = np.asarray(probe.prep.qpos)[motors.qadr]
    zero = np.zeros(2, dtype=int)
    start, _ = landing.sole_center(m, d, screen.shoe)
    motor = GoalMotor(m) if support_ik else None
    stance_geoms = tuple(int(cm.limb_geoms[i]) for i in required)
    stance_frames = [(int(m.geom_bodyid[g]), d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3,3).copy()) for g in stance_geoms]
    pelvis = d.xpos[probe.root].copy()
    local_prior = d.qpos[motors.qadr].copy()
    segment_start = screen.rot.T @ (start - screen.origin)
    segment, segment_age, dwell = 0, 0., 0
    details, rows = [], []
    report = dict(status="hover_timeout", hover_qualified=False, landing_commanded=False,
                  controller="measured_goal_motor_retained_frames_v1" if support_ik else "local_leg_baseline",
                  start_s=float(d.time), reached_waypoints=0, longest_hover_dwell_s=0., waypoint_reached_s=[])
    for _ in range(round(BRANCH_S / dt)):
        if monotonic() >= deadline:
            report["status"] = "wall_time_budget"
            break
        goal, rotation = path[segment]
        distance = np.linalg.norm(goal - segment_start)
        alpha = native.smooth(segment_age / max(.25, 1.5 * distance / SPEED_MPS))
        target = screen.origin + screen.rot @ (segment_start + alpha * (goal - segment_start))
        # Preserve the actual takeoff attitude during retreat; then blend SO(3)
        # toward the tread as the shoe lifts outside the ledges.
        if segment == 1 and alpha < 1.:
            turn = landing.rotation_error(path[0][1], rotation)
            angle = np.linalg.norm(turn)
            if angle > 0.:
                quat, matrix = np.empty(4), np.empty(9)
                mujoco.mju_axisAngle2Quat(quat, turn / angle, alpha * angle)
                mujoco.mju_quat2Mat(matrix, quat)
                rotation = matrix.reshape(3, 3) @ path[0][1]
        # Use the FK/Jacobian on scratch data only; the owner is read-only outside step().
        center0, sole0 = screen.pose(d.qpos)
        if motor is None:
            wanted = base.copy()
            wanted[screen.leg] = d.qpos[screen.qa] + np.clip(
                2. * screen.delta(screen.d, center0, sole0, target, rotation), -.08, .08)
            next_ref, next_rate = native.reference_tick(ref, rate, wanted, motors.limits, dt)
        else:
            goals = [FrameGoal(int(m.geom_bodyid[screen.shoe]),center0,center0+2.*(target-center0),sole0,rotation)]
            for g,(body,p,r) in zip(stance_geoms,stance_frames,strict=True):
                # Grip equalities retain points but do not impose a fictitious hand moment.
                shoe = g == int(cm.limb_geoms[2])
                point = d.geom_xpos[g].copy()
                goals.append(FrameGoal(body,point,p,d.geom_xmat[g].reshape(3,3) if shoe else None,r if shoe else None,3.))
            goals.append(FrameGoal(probe.root,d.xpos[probe.root].copy(),pelvis,weight=.4))
            wanted = motor.target(d,local_prior,goals,virtual_root=True)
            next_ref,next_rate,goal_ctrl = motor.command(d,ref,rate,wanted,ff)
        coast = screen.coast(d.qpos, d.qvel)
        # Separate frozen-body command-ray check, not a claim about future solver forces.
        command = []
        command_qadr = motors.qadr if support_ik else screen.qa
        command_ref = next_ref if support_ik else next_ref[screen.leg]
        for fraction in (.25, .5, 1.):
            q = d.qpos.copy()
            q[command_qadr] += fraction * (command_ref - q[command_qadr])
            command.append(dict(fraction=fraction, **screen.sample(q)))
        blockers = [kind for kind, samples in (("coast", coast), ("command_ray", command))
                    if not all(clear(s) for s in samples)]
        if blockers:
            report.update(status="lookahead_stop", stop=dict(time_s=float(d.time), waypoint=segment + 1,
                           blockers=blockers, coast=coast, command_ray=command))
            break
        ref, rate = next_ref, next_rate
        vel = d.qvel[motors.vadr].copy()
        before = native.speed(d, motors)
        ctrl = (np.clip((ff + motors.kp * (ref - d.qpos[motors.qadr]) - motors.kd * vel) / motors.gear,
                       *m.actuator_ctrlrange.T) if motor is None else goal_ctrl)
        env.audit.clear()
        env.foot_audit.clear()
        try:
            step = env.step(ctrl, zero, cm.source[:2])
        except (ValueError, RuntimeError) as exc:
            report.update(status="operational_abort", stop=dict(time_s=float(d.time), error=str(exc)))
            break
        epochs = (step.applied, step.endpoint, step.current)
        audit = np.array([env.audit[id(e)] for e in epochs])
        issues = native.guard(env, step, motors, required, allowed)
        for name, g, c in (("source_clearance", 2, 4), ("destination_clearance", 3, 5)):
            blocked = (audit[:, g] <= native.CLEAR_M) | (audit[:, c] != 0)
            if blocked.any():
                issues[name] = [epoch for epoch, bad in zip(native.EPOCHS, blocked) if bad]
        if not audit[:, 9].all():
            issues["destination_tread"] = [epoch for epoch, ok in zip(native.EPOCHS, audit[:, 9]) if not ok]
        s = np.maximum(before, native.speed(d, motors))
        calm = bool((s <= native.CALM).all())
        foot = [env.foot_audit[id(e)] for e in epochs]
        centers = np.array([f["sole_center_tread_m"] for f in foot])
        speeds = np.linalg.norm([f["velocity_tread_mps"] for f in foot], axis=1)
        angles = np.array([f["rotation_error_rad"] for f in foot])
        center_error = np.linalg.norm(centers[:, :2] - landing.TREAD_OFFSET_M[:2], axis=1)
        hover_ok = (segment == len(path) - 1 and alpha == 1. and not issues and calm
                    and (np.abs(audit[:, 3] - landing.HOVER_M) <= landing.HOVER_TOL_M).all()
                    and (center_error <= landing.CENTER_TOL_M).all() and (angles <= landing.ALIGN_RAD).all()
                    and (speeds <= landing.HOVER_SPEED_MPS).all())
        dwell = dwell + 1 if hover_ok else 0
        report["longest_hover_dwell_s"] = max(report["longest_hover_dwell_s"], dwell * dt)
        cur = step.current
        rows.append(dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), time=float(d.time), anchors=m.eq_data.copy(),
                         eq_active=d.eq_active.copy(), ctrl=ctrl, ref_rad=ref.copy(), rate_rad_s=rate.copy(),
                         intent=zero.copy(), grip_target=cm.source[:2].copy(), stamina=step.stamina.copy(),
                         force_world_N=np.vstack((-cur.load_world, cur.collision_world[feet])),
                         foot_bands_N=cur.contacts.regions_N[feet], foot_N=[e.contacts.normal_N[feet] for e in epochs],
                         foot_slip_mps=[e.contacts.slip_mps[feet] for e in epochs], speed=s, clean=not issues, calm=calm,
                         unload_gate=False, moving_pair_audit=audit, unload_limit_N=prefix["unload_limit_N"][-1],
                         phase=4, com_xyz_m=d.subtree_com[probe.root].copy(), limb_xyz_m=d.site_xpos[cm.limb_sites].copy()))
        details.append(dict(waypoint=segment + 1, center_tread_m=centers, speed_mps=speeds, angle_rad=angles,
                            hover_ok=hover_ok, coast_min_gap_m=min(f["gap_m"] for f in coast),
                            command_min_gap_m=min(f["gap_m"] for f in command),
                            grip_valid=[e.grip_valid for e in epochs], lf_support=[e.foot_support[0, cm.source[2]] for e in epochs],
                            hand_hold=[e.hand_hold for e in epochs], hand_net_N=[e.load_world for e in epochs],
                            violation_s=step.violation_s.copy(), cooldown_s=step.cooldown_s.copy()))
        if issues:
            report.update(status="guard_failure", stop=dict(time_s=float(d.time), waypoint=segment + 1, reasons=issues,
                           foot_N=rows[-1]["foot_N"], foot_slip_mps=rows[-1]["foot_slip_mps"], foot=foot))
            break
        if dwell >= round(native.ENTRY_S / dt):
            report.update(status="continuous_hover_qualified", hover_qualified=True, reached_waypoints=len(path))
            report["waypoint_reached_s"].append(float(d.time))
            break
        if segment < len(path) - 1 and alpha == 1. and np.linalg.norm(goal - centers[-1]) <= .006:
            segment_start = centers[-1]
            segment += 1
            report["reached_waypoints"] = segment
            report["waypoint_reached_s"].append(float(d.time))
            segment_age = 0.
        else:
            segment_age += dt
    if rows:
        a = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        xf = {k: np.stack([r[k] for r in details]) for k in details[0]}
        keep = a["clean"]
        last_clean = np.flatnonzero(keep)
        last_clean_s = float(a["time"][last_clean[-1]]) if last_clean.size else report["start_s"]
        lift_i = round(prefix_result["entry"]["lift_start_s"] / dt) - 1
        flight = np.concatenate((prefix["limb_xyz_m"][lift_i:, RF], a["limb_xyz_m"][keep, RF]))
        travel = np.linalg.norm(flight - flight[0], axis=1)
        report.update(end_s=float(d.time), post_handoff_ticks=len(rows),
                      last_clean_s=last_clean_s,
                      clean_flight_after_first_separation_s=last_clean_s - prefix_result["entry"]["first_separation_s"],
                      max_clean_lift_relative_site_travel_m=float(travel.max()),
                      peak_LF_slip_mps=float(a["foot_slip_mps"][:, :, 0].max()),
                      peak_clean_post_handoff_LF_slip_mps=float(a["foot_slip_mps"][keep, :, 0].max(initial=0.)),
                      terminal_grip_valid=xf["grip_valid"][-1].tolist(),
                      min_coast_gap_m=float(xf["coast_min_gap_m"].min()),
                      min_command_ray_gap_m=float(xf["command_min_gap_m"].min()),
                      terminal_center_tread_m=xf["center_tread_m"][-1, -1].tolist(),
                      min_epoch_source_gap_m=float(a["moving_pair_audit"][:, :, 2].min()),
                      min_epoch_destination_gap_m=float(a["moving_pair_audit"][:, :, 3].min()))
        return report, a, xf
    return report, {}, {}


def baseline_lookahead(screen, arrays, result, dt):
    entry = result.get("entry") or {}
    if "approach_start_s" not in entry or "first_destination_touch_s" not in entry:
        return dict(status="baseline_missing_first_touch")
    start = round(entry["approach_start_s"] / dt) - 1
    hit = round(entry["first_destination_touch_s"] / dt) - 1
    late = hit - 1
    initial = screen.sample(arrays["qpos"][late])
    out = dict(last_clean_s=float(arrays["time"][late]), last_clean_is_guard_clean=bool(arrays["clean"][late]),
               last_clean_sample=initial, can_start_route_at_last_clean=clear(initial),
               first_touch_s=float(arrays["time"][hit]), first_coast_warning=None)
    for i in range(start, hit):
        prediction = screen.coast(arrays["qpos"][i], arrays["qvel"][i])
        if min(p["destination_gap_m"] for p in prediction) <= native.CLEAR_M:
            out["first_coast_warning"] = dict(time_s=float(arrays["time"][i]),
                                               lead_s=float(arrays["time"][hit] - arrays["time"][i]),
                                               measured_current_gap_m=float(arrays["moving_pair_audit"][i, -1, 3]),
                                               prediction=prediction)
            break
    return out


def save_trace(out, probe, arrays):
    out.mkdir()
    (out / "model.xml").write_text(probe.cm.xml)
    np.savez_compressed(out / "unified-trace.npz", **arrays,
                        target_geom=np.asarray(probe.cm.native.geom(probe.cm.hold_geoms[probe.cm.destinations[RF]]).name))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory, never overwritten")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="read-only authored crossing")
    parser.add_argument("--support-ik", action="store_true", help="Try the virtual-root/retained-frame motor controller")
    args = parser.parse_args(argv)
    args.out.mkdir(exist_ok=False)
    probe = native.Probe(Variant.DIRECTIONAL, "asymmetric_high_step")
    screen = Clearance(probe)
    control, a, _ = run_native(probe)
    report = dict(schema="native_c_transfer_clearance_v1", backend="MuJoCo Native CPU", mujoco=mujoco.__version__,
                  model_sha256=probe.cm.model_sha256, dt_s=probe.dt, variant=probe.cm.variant.value,
                  layout=probe.cm.layout.name, epochs=native.EPOCHS, audit_columns=landing.AUDIT_COLUMNS,
                  shoe_lookahead_obstacles=[screen.m.geom(g).name for g in screen.obstacles],
                  control=control, control_matches_authored_digest=control.get("trace_sha256") == AUTHORED_DIGEST,
                  bounds=dict(wall_s_per_trial=WALL_BUDGET_S, branch_sim_s=BRANCH_S, coast_s=LOOK_S,
                              clearance_m=native.CLEAR_M, sampled_route_margin_m=PLAN_MARGIN_M, slip_mps=MAX_SLIP_SPEED,
                              hover_gap_m=landing.HOVER_M, hover_gap_tol_m=landing.HOVER_TOL_M,
                              hover_center_tol_m=landing.CENTER_TOL_M, hover_angle_rad=landing.ALIGN_RAD,
                              hover_speed_mps=landing.HOVER_SPEED_MPS, hover_dwell_s=native.ENTRY_S),
                  transfer_qualified=False)
    try:
        report["archive"] = landing.diagnose_archive(probe.cm, args.archive)
    except (OSError, KeyError, ValueError) as exc:
        report["archive"] = dict(status="archive_unavailable", reason=str(exc))
    if a:
        save_trace(args.out / "control-RF", probe, a)
    report["control_lookahead"] = baseline_lookahead(screen, a, control, probe.dt)
    if report["control_matches_authored_digest"]:
        prefix_result, prefix, env = run_native(probe, handoff=True)
        report["prefix"] = prefix_result
        if env is not None:
            n = len(prefix["time"])
            identical = a.keys() == prefix.keys() and all(np.array_equal(a[k][:n], v) for k, v in prefix.items())
            report["prefix_array_identical"] = identical
            if identical:
                deadline = monotonic() + WALL_BUDGET_S
                path_report, path = waypoint_path(screen, env.data.qpos.copy(), deadline)
                report["path"] = path_report
                if path is not None:
                    result, branch, extension = continue_hover(probe, env, prefix, prefix_result, screen, path, deadline,
                                                               support_ik=args.support_ik)
                    report["branch"] = result
                    full = {k: np.concatenate((prefix[k], v)) for k, v in branch.items()} if branch else prefix
                    if branch:
                        for k, src in (("root_displacement_m", "qpos"), ("com_displacement_m", "com_xyz_m"),
                                       ("limb_displacement_m", "limb_xyz_m")):
                            values = full[src][:, :3] if src == "qpos" else full[src]
                            full[k] = values - values[round(native.SETTLE / probe.dt) - 1]
                        full["peak_support_slip_mps"] = np.maximum.accumulate(full["foot_slip_mps"].max((1, 2)))
                    save_trace(args.out / "clearance-RF", probe, full)
                    report["branch"].update(trace_sha256=native.trace_digest(full), prefix_ticks=n)
                    if extension:
                        np.savez_compressed(args.out / "clearance-RF/approach-audit.npz", time=branch["time"], **extension)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False,
                                                    default=lambda x: x.tolist()) + "\n")
    print(f'{report.get("branch", report.get("path", control))["status"]}: {args.out / "report.json"}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
