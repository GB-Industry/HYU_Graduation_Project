#!/usr/bin/env python3
"""Bounded C-only Native CPU detached swing; no continuous-transfer claim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
from scipy.optimize import least_squares

from probe_c_hand_release import AuditEnv, destination_screen
from probe_large_body_motion import (CALM, CLEAR_M, ENTRY_S, EPOCHS, FEET, LABELS, LIMBS,
                                     ROM_TOL, Probe, pair, reference_tick, smooth, trace_digest)
from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.goal_motor import FrameGoal, GoalMotor
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.schema import ClimberProfile
from boulder_v1.support import MAX_SLIP_SPEED, MIN_FOOT_LOAD
from boulder_v1.unified_body import Variant
from boulder_v1.unified_native import NativeContactEnv, ReleaseReason
from boulder_v1.whole_body_reference import solve_whole_body_reference


PROFILE = ClimberProfile("baseline")
PHASES = ("admit", "swing", "dwell")
SETTLE_LIMIT_S, HOLD_S, MOVE_LIMIT_S = 1.25, .5, 5.
HOVER_SPEED, POSE_TOL = .005, .010
MOTION_MIN, LARGE_MIN = .060, .100


def frame(p, r):
    return Frame(tuple(p), tuple(map(tuple, r.reshape(3, 3))))


def arm_mask(probe, hand):
    return probe.motors.arms & np.char.startswith(probe.motors.names, ("left_", "right_")[hand])


def position_motors(probe, hand):
    return arm_mask(probe, hand) & ~np.char.endswith(probe.motors.names, "_wrist")


def draft(probe, hand, start_clear, end_clear, direction, root_shift, foot_depth, wrist, deadline):
    """Screen a sampled frozen-body swing. Only its first pose is a live reset."""
    cm, m, motors = probe.cm, probe.cm.native, probe.motors
    if probe.prep.failure_reason is not None:
        raise ValueError(probe.prep.failure_reason)
    q = np.asarray(probe.prep.qpos)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    supports = {l: frame(d.site_xpos[cm.limb_sites[i]], d.site_xmat[cm.limb_sites[i]] if i < 2
                         else d.geom_xmat[cm.limb_geoms[i]]) for i, l in enumerate(LIMBS)}
    root = frame(d.xpos[probe.root] + root_shift, d.xmat[probe.root])
    waist = {n: float(d.joint(n).qpos[0]) for n in ("waist_yaw", "waist_pitch", "waist_roll")}
    limb = LIMBS[hand]
    src, dst = cm.source[hand], cm.destinations[hand]
    dst_frame = canonical_geometry(cm.layout.scene.region(cm.hold_ids[dst])).hand_frame
    normal = np.asarray(dst_frame.normal)
    source_p = np.asarray(supports[limb].position)
    target_p = np.asarray(dst_frame.position)
    p0 = source_p + .50 * (target_p - source_p) + start_clear * normal
    p1 = target_p + end_clear * normal
    rot = np.asarray(dst_frame.rotation)
    holds = dict(cm.layout.scene.start_configuration)
    for i in (2, 3):
        old = supports[LIMBS[i]]
        supports[LIMBS[i]] = frame(np.asarray(old.position) - foot_depth * cm.foot_normals[cm.source[i]],
                                  np.asarray(old.rotation))
    arm = position_motors(probe, hand)
    qa, da = motors.qadr[arm], motors.vadr[arm]
    site = int(cm.limb_sites[hand])
    wrist_adr = int(m.joint(("left", "right")[hand] + "_wrist").qposadr[0])
    jp = np.empty((3, m.nv))
    palm = int(cm.limb_geoms[hand])
    held = {pair(cm, i, h) for i, h in probe.required.items() if i != hand}
    min_gap = np.full(2, np.inf)
    knots = []
    samples = 0
    # Sample intermediate hinge poses as well as task-space waypoints.
    for p in np.linspace(p0, p1, 11):
        if monotonic() >= deadline:
            raise TimeoutError("wall budget during scratch swing screen")
        if not knots:
            sol = solve_whole_body_reference(m, cm.layout.scene, PROFILE, q, holds, root_target=root,
                                             waist_target=waist, support_frames=supports,
                                             hand_targets={limb: frame(p, rot)}, max_iterations=80, tolerance=2e-6)
            if not sol.converged:
                error = [(r.limb.value, round(1000 * r.position_error, 2), round(np.rad2deg(r.orientation_error), 2))
                         for r in sol.residuals]
                contacts = [(c.geoms, round(1000 * c.signed_distance, 2)) for c in sol.collisions]
                raise ValueError(f"fixed-root seed IK: {sol.reason}; (limb, mm, deg)={error}, collisions(mm)={contacts}")
            q = np.asarray(sol.qpos).copy()
            q[wrist_adr] = wrist
        # Preserve the fitted stance; allow palm orientation to vary freely in flight.
        d.qpos[:] = q
        for _ in range(32):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            error = p - d.site_xpos[site]
            if np.linalg.norm(error) <= 2e-6:
                break
            mujoco.mj_jacSite(m, d, jp, None, site)
            j = jp[:, da]
            delta = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(3), error)
            d.qpos[qa] = np.clip(d.qpos[qa] + np.clip(delta, -.07, .07), *motors.limits[arm].T)
        else:
            raise ValueError(f"fixed-wrist position IK at waypoint {len(knots)}: residual {np.linalg.norm(error):.6g} m")
        candidate = d.qpos.copy()
        ray = (candidate[qa],) if not knots else np.linspace(q[qa], candidate[qa],
                   max(2, 1 + int(np.ceil(np.max(np.abs(candidate[qa] - q[qa])) / .008))))[1:]
        for angles in ray:
            d.qpos[qa] = angles
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            gaps = np.array([mujoco.mj_geomDistance(m, d, palm, int(cm.hold_geoms[h]), 1., None)
                             for h in (src, dst)])
            forbidden = [f"{m.geom(c.geom1).name}/{m.geom(c.geom2).name}" for c in d.contact
                         if frozenset((c.geom1, c.geom2)) not in held]
            if np.any(gaps <= CLEAR_M) or forbidden:
                raise ValueError(f"scratch waypoint {len(knots)}: gaps {gaps.tolist()}, manifolds {forbidden}")
            min_gap = np.minimum(min_gap, gaps)
            samples += 1
        q = candidate
        knots.append(q.copy())
    angles = np.stack(knots)[:, motors.qadr]
    margins = np.minimum(angles - motors.limits[:, 0], motors.limits[:, 1] - angles)
    seed = knots[0]
    if direction == "retract":
        seed, p0, p1 = knots[-1], p1, p0
    return seed, p0, p1, dict(status="sampled_feasible_not_dynamic", samples=samples,
           min_source_target_gap_m=min_gap.tolist(), start_xyz_m=p0.tolist(), end_xyz_m=p1.tolist(),
           chord_m=float(np.linalg.norm(p1 - p0)),
           minimum_motor_ROM_margin_rad=dict(zip(motors.names, margins.min(axis=0).tolist())))


class SwingAudit(AuditEnv):
    def __init__(self, cm, seed, hand):
        self.motion, self.arm_manifolds = {}, {}
        side = ("left_", "right_")[hand]
        names = {side + part for part in ("upper_arm", "forearm", "hand")}
        self.moving_geoms = {g for g, b in enumerate(cm.native.geom_bodyid) if cm.native.body(int(b)).name in names}
        if int(cm.limb_geoms[hand]) not in self.moving_geoms:
            raise ValueError("moving palm geom is not part of the selected arm")
        super().__init__(cm, seed, hand)

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        site = int(self.contact_model.limb_sites[self.hand])
        jp = np.empty((3, self.model.nv))
        mujoco.mj_jacSite(self.model, d, jp, None, site)
        self.motion[id(e)] = (d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3)[:, 2].copy(), jp @ qvel)
        self.arm_manifolds[id(e)] = sorted({(int(c.geom1), int(c.geom2)) for c in d.contact
                                           if c.geom1 in self.moving_geoms or c.geom2 in self.moving_geoms})
        return e


def fit_preload(probe, seed, hand, prior, deadline):
    """Fit 20 ms of scratch startup using only bounded constant motor trims."""
    cm, motors = probe.cm, probe.motors
    env = NativeContactEnv(cm, seed)
    m, d = env.model, env.data
    qa, da = motors.qadr, motors.vadr
    cap = .95 * np.minimum(-m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]) * motors.gear
    intent, target = np.ones(2, dtype=int), cm.source[:2].copy()
    intent[hand], target[hand] = 0, -1
    feet = FEET, cm.source[2:]
    n_ticks, max_calls = 10, 420
    calls = 0

    def residual(trim):
        nonlocal calls
        if monotonic() >= deadline or calls >= max_calls:
            raise TimeoutError("scratch preload fit budget")
        calls += 1
        env.reset(seed)
        out = []
        for tick in range(n_ticks):
            tau = prior + trim + motors.kp * (seed[qa] - d.qpos[qa]) - motors.kd * d.qvel[da]
            s = env.step(tau / motors.gear, intent if tick == 0 else (0, 0), target)
            for e in (s.applied, s.endpoint):
                slip = e.contacts.slip_mps[feet]
                out.extend(np.maximum(0., slip - .004) / .004)
                out.extend(np.maximum(0., 40. - e.contacts.normal_N[feet]) / 40.)
            out.extend(d.qvel[:3] / .06)
            out.extend(d.qvel[3:6] / .16)
            out.extend(d.qvel[da] / .50)
            out.append(8. * (s.current.hand_hold[1-hand] != target[1-hand]))
        return np.r_[out, trim / 30.]

    lo, hi = np.maximum(-cap - prior, -24.), np.minimum(cap - prior, 24.)
    base = float(np.linalg.norm(residual(np.zeros(m.nu))))
    # Save the best scratch candidate even if the evaluation count is exhausted.
    best = [base, np.zeros(m.nu)]

    def score(trim):
        r = residual(trim)
        norm = float(np.linalg.norm(r))
        if norm < best[0]:
            best[:] = norm, trim.copy()
        return r

    try:
        least_squares(score, np.zeros(m.nu), bounds=(lo, hi), max_nfev=14, diff_step=.001, ftol=.001)
    except TimeoutError:
        if monotonic() >= deadline:
            raise
    return prior + best[1], dict(samples=calls, scratch_horizon_s=n_ticks * env.dt,
                                 residual_before=base, residual_after=best[0], trim_Nm=best[1].tolist())


def run(probe, hand, seed, p0, p1, feet_fraction, ramp, fit, stance_gain, deadline, *, goal_motor=False):
    cm, motors, dt = probe.cm, probe.motors, probe.dt
    retained = {i: h for i, h in probe.required.items() if i != hand}
    holds = {LIMBS[i]: cm.hold_ids[h] for i, h in retained.items()}
    allocation = estimate_support_torques(cm.native, cm.layout.scene, PROFILE, seed, holds,
                                          allocation_mode="constrained", motor_reserve_fraction=.1,
                                          nominal_feet_fraction=feet_fraction)
    ff = np.asarray([allocation["torques_Nm"][n] for n in motors.names])
    fit_report = None
    if fit:
        ff, fit_report = fit_preload(probe, seed, hand, ff, deadline)
    allowed = {pair(cm, i, h) for i, h in retained.items()}
    env = SwingAudit(cm, seed, hand)
    m, d = env.model, env.data
    qa, da = motors.qadr, motors.vadr
    base = seed[qa].copy()
    ref, rate = base.copy(), np.zeros(m.nu)
    arm = position_motors(probe, hand)
    stiffness = np.where(arm_mask(probe, hand), 1., stance_gain)
    site = int(cm.limb_sites[hand])
    keep = 1 - hand
    src, dst = map(int, (cm.source[hand], cm.destinations[hand]))
    target = cm.source[:2].copy()
    target[hand] = -1
    feet = FEET, cm.source[2:]
    jp = np.empty((3, m.nv))
    motor = GoalMotor(m) if goal_motor else None
    bias0 = d.qfrc_bias[da].copy()
    phase, streak, stable, best_dwell = "admit", 0, 0, 0
    pos0 = swing_start = None
    chord = p1 - p0
    axis = chord / np.linalg.norm(chord)
    clean_peak = clean_projection = path = work = 0.
    previous = None
    rows = []
    result = dict(status="time_budget", reset_admitted=False, swing_qualified=False, decimetre_dwell=False,
                  controller="measured_goal_motor_v1" if goal_motor else "local_arm_baseline",
                  goal_profile="cubic_smoothstep_v1", transfer_qualified=False,
                  continuous_release_attempted=False, destination_capture_commanded=False, motor_prior_Nm=ff.tolist(),
                  scratch_preload_fit=fit_report,
                  baseline_prepared_root_balance_residual=probe.prep.planned_root_balance_residual,
                  destination_endpoint_screen=destination_screen(env, hand))

    def summary(epoch, data, movement, cap):
        return dict(time_s=epoch.time_s, **{k: np.asarray(v).tolist() for k, v in data.items()},
                    hand_hold=epoch.hand_hold.tolist(), grip_valid=epoch.grip_valid.tolist(),
                    effective_capacity_N=cap.tolist(), foot_support=epoch.foot_support[feet[0]-2, feet[1]].tolist(),
                    source_destination_manifolds=epoch.manifold_count[hand, [src, dst]].tolist(),
                    palm_xyz_m=movement[0].tolist(), palm_velocity_mps=movement[2].tolist())

    for tick in range(round((SETTLE_LIMIT_S + MOVE_LIMIT_S) / dt)):
        if monotonic() >= deadline:
            result["failure"] = dict(kind="wall_time_budget", phase=phase, next_tick=tick + 1)
            break
        elapsed = 0. if swing_start is None else d.time - swing_start
        if phase == "swing" and elapsed >= ramp - 1e-12:
            phase = "dwell"
        aim = p0 + smooth(elapsed / ramp) * chord
        pre_q, pre_v = d.qpos.copy(), d.qvel.copy()
        intent = np.zeros(2, dtype=int)
        intent[keep] = int(tick == 0)
        stamina_pre = env.stamina.copy()
        env.audit.clear()
        env.motion.clear()
        env.arm_manifolds.clear()
        try:
            wanted = base.copy()
            if tick and motor is not None:
                # Extrapolate pose error like the baseline's gain, not a world-pose write.
                point = d.site_xpos[site].copy()
                wanted = motor.target(d,base,[FrameGoal(int(m.site_bodyid[site]),point,point+2.*(aim-point))],
                                      motors=arm,posture_weight=.15)
            elif tick:
                # Re-evaluate the arm Jacobian and palm error on the actual articulation.
                mujoco.mj_jacSite(m, d, jp, None, site)
                j = jp[:, da[arm]]
                error = aim - d.site_xpos[site]
                pinv = j.T @ np.linalg.inv(j @ j.T + 1e-5 * np.eye(3))
                # Prefer the seed posture in the position nullspace to limit joint drift.
                delta = 2. * (pinv @ error) + .15 * (np.eye(arm.sum()) - pinv @ j) @ (base[arm] - pre_q[qa[arm]])
                wanted[arm] = pre_q[qa[arm]] + np.clip(delta, -.09, .09)
            # Compensate changes in gravity/bias as the arm moves; no root force.
            preload = ff + (d.qfrc_bias[da] - bias0)
            if motor is not None:
                ref,rate,ctrl = motor.command(d,ref,rate,wanted,preload,stiffness=stiffness)
            else:
                ref, rate = reference_tick(ref, rate, wanted, motors.limits, dt)
                tau = preload + stiffness * motors.kp * (ref - pre_q[qa]) - np.sqrt(stiffness) * motors.kd * pre_v[da]
                ctrl = np.clip(tau / motors.gear, *m.actuator_ctrlrange.T)
            step = env.step(ctrl, intent, target)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            result.update(status="operational_abort", failure=dict(phase=phase, tick=tick+1, reason=str(exc)))
            break
        epochs = (step.applied, step.endpoint, step.current)
        issues, diag = {}, {}
        if step.release_reason.any() or (tick == 0 and not np.array_equal(step.acquired, intent.astype(bool))):
            issues["grip_decision"] = dict(release=[ReleaseReason(int(x)).name for x in step.release_reason],
                                           trial=[ReleaseReason(int(x)).name for x in step.trial_reason],
                                           acquired=step.acquired.tolist())
        if d.qfrc_applied.any() or d.xfrc_applied.any() or d.qfrc_actuator[:6].any():
            issues["actuation"] = ["nonmotor actuation"]
        gaps, motions, speeds, loads, slips, caps, manifold_counts = [], [], [], [], [], [], []
        for name, e, q, v in zip(EPOCHS, epochs, (pre_q, d.qpos, d.qpos), (pre_v, d.qvel, d.qvel)):
            vals, bad_tread = env.audit[id(e)]
            move = env.motion[id(e)]
            cap0 = cm.capacity[cm.source[:2]]
            demand = np.maximum(vals["equality_N"], vals["net_N"])
            cap = cap0 * np.minimum(step.stamina, np.maximum(0., stamina_pre - dt * cm.rules.fatigue_rate * (demand / cap0)**2))
            epoch_issues = []
            if e.hand_hold[keep] != target[keep] or not e.grip_valid[keep] or demand[keep] > cap[keep]:
                epoch_issues.append(f"{LABELS[keep]}:link/structure/capacity")
            if e.hand_hold[hand] >= 0:
                epoch_issues.append(f"{LABELS[hand]}:unexpected grip")
            for k, h in enumerate(cm.source[2:]):
                if vals["foot_slip_mps"][k] > MAX_SLIP_SPEED or e.contacts.slip_mps[k+2, h] > MAX_SLIP_SPEED:
                    epoch_issues.append(f"{LABELS[k+2]}:loaded slip")
                if bad_tread[k] or vals["foot_N"][k] <= MIN_FOOT_LOAD:
                    epoch_issues.append(f"{LABELS[k+2]}:raw tread/load")
                if not e.foot_support[k, h]:
                    epoch_issues.append(f"{LABELS[k+2]}:owner support false")
            gap = np.array([vals["source_gap_m"], vals["target_gap_m"]])
            for label, h, g in zip(("source", "destination"), (src, dst), gap):
                if g <= CLEAR_M or e.manifold_count[hand, h]:
                    epoch_issues.append(f"selected hand {label} clearance/manifold")
            manifolds = env.arm_manifolds[id(e)]
            epoch_issues.extend("moving arm manifold:" + "/".join(m.geom(g).name for g in p) for p in manifolds)
            epoch_issues.extend("unexpected load:" + "/".join(m.geom(g).name for g in sorted(p))
                                for p in sorted(e.loaded_pairs - allowed, key=sorted))
            if not np.isfinite(q).all() or not np.isfinite(v).all():
                epoch_issues.append("nonfinite articulation")
            excess = np.maximum(motors.limits[:, 0] - q[qa], q[qa] - motors.limits[:, 1])
            epoch_issues.extend(f"{n}:hinge ROM exceeded by {x:.6g} rad" for n, x in zip(motors.names, excess) if x > ROM_TOL)
            if epoch_issues:
                issues[name] = epoch_issues
            if epoch_issues:
                diag[name] = summary(e, vals, move, cap)
            gaps.append(gap)
            motions.append(move)
            speeds.append([np.linalg.norm(v[:3]), np.linalg.norm(v[3:6]), np.abs(v[da]).max()])
            loads.append(vals["foot_N"])
            slips.append(np.maximum(vals["foot_slip_mps"], e.contacts.slip_mps[feet]))
            caps.append(cap)
            manifold_counts.append(len(manifolds))
        calm = np.all(np.asarray(speeds) <= CALM)
        palm_calm = all(np.linalg.norm(x[2]) <= HOVER_SPEED for x in motions)
        errors = np.array([np.linalg.norm(x[0] - aim) for x in motions])
        projection = np.array([0. if pos0 is None else (x[0] - pos0) @ axis for x in motions])
        grip_calm = not step.violation_s.any()
        ready = calm and palm_calm and grip_calm and errors.max() <= POSE_TOL
        cur = step.current
        work_tick = np.abs(d.qfrc_actuator[da] * pre_v[da]) * dt
        work += work_tick.sum()
        rows.append(dict(time=float(d.time), epoch_time_s=[e.time_s for e in epochs], phase=PHASES.index(phase),
                         clean=not issues, calm=calm, ready=ready, speed=speeds, qpos=d.qpos.copy(), qvel=d.qvel.copy(),
                         ctrl=ctrl, ref_rad=ref.copy(), rate_rad_s=rate.copy(), intent=intent, grip_target=target,
                         anchors=m.eq_data.copy(), eq_active=d.eq_active.copy(), stamina=step.stamina.copy(),
                         cooldown_s=step.cooldown_s.copy(), violation_s=step.violation_s.copy(),
                         acquired=step.acquired.copy(), trial_reason=step.trial_reason.copy(), release_reason=step.release_reason.copy(),
                         hand_hold=[e.hand_hold for e in epochs], grip_valid=[e.grip_valid for e in epochs],
                         hand_equality_N=[e.equality_N for e in epochs], hand_net_world_N=[e.load_world for e in epochs],
                         hand_cone_margin_N=[env.audit[id(e)][0]["cone_margin_N"] for e in epochs], hand_capacity_N=caps,
                         foot_support=[e.foot_support[feet[0]-2, feet[1]] for e in epochs], foot_N=loads, foot_slip_mps=slips,
                         foot_bands_N=cur.contacts.regions_N[feet], force_world_N=np.vstack((-cur.load_world, cur.collision_world[feet])),
                         hand_xyz_m=[x[0] for x in motions], hand_normal_world=[x[1] for x in motions],
                         hand_velocity_mps=[x[2] for x in motions], motion_projection_m=projection,
                         moving_gap_m=gaps, moving_manifold=[e.manifold_count[hand, [src, dst]] for e in epochs],
                         moving_arm_manifold_pairs=manifold_counts,
                         goal_xyz_m=aim, goal_error_m=errors, motor_work_abs_J=work_tick,
                         com_xyz_m=d.subtree_com[probe.root].copy()))
        if issues:
            result.update(status="physical_guard_failure", failure=dict(phase=phase, tick=tick+1, time_s=float(d.time),
                          issues=issues, epochs=diag, stamina=step.stamina.tolist(), violation_s=step.violation_s.tolist(),
                          cooldown_s=step.cooldown_s.tolist()))
            break
        result["last_guard_clean_s"] = float(d.time)
        if phase == "admit":
            streak = streak + 1 if ready else 0
            if streak >= round(ENTRY_S / dt):
                pos0 = previous = motions[2][0]
                swing_start, phase = float(d.time), "swing"
                result.update(reset_admitted=True, reset_admitted_s=swing_start, admitted_hand_xyz_m=pos0.tolist(),
                              admit_gaps_m=np.asarray(gaps).tolist())
            elif d.time >= SETTLE_LIMIT_S - 1e-12:
                result.update(status="admission_timeout", failure=dict(phase=phase, time_s=float(d.time),
                              final_ready=dict(calm=bool(calm), palm_calm=palm_calm,
                                               direction_clock_clear=grip_calm, max_goal_error_m=float(errors.max()),
                                               epoch_articulation_speed=speeds),
                              ready_streak_s=streak * dt))
                break
        else:
            pos = motions[2][0]
            path += np.linalg.norm(pos - previous)
            previous = pos
            clean_peak = max(clean_peak, float(np.linalg.norm(pos - pos0)))
            clean_projection = max(clean_projection, float(projection[2]))
            if phase == "dwell":
                stable = stable + 1 if ready and np.min(projection) >= MOTION_MIN else 0
                best_dwell = max(stable, best_dwell)
                if stable >= round(HOLD_S / dt):
                    minimum = min(np.min(row["motion_projection_m"]) for row in rows[-stable:])
                    result.update(status="detached_swing_qualified", swing_qualified=True, swing_qualified_s=float(d.time),
                                  qualification_elapsed_s=float(d.time) - swing_start,
                                  dwell_min_projection_m=float(minimum), decimetre_dwell=bool(minimum >= LARGE_MIN))
                    break
            if elapsed >= MOVE_LIMIT_S - dt - 1e-12:
                result.update(status="swing_timeout", failure=dict(phase=phase, time_s=float(d.time),
                              ready=bool(ready), dwell_s=stable * dt, projected_m=projection.tolist()))
                break
    result.update(peak_guard_clean_displacement_m=clean_peak, peak_guard_clean_projection_m=clean_projection,
                  guard_clean_endpoint_path_m=float(path), longest_eligible_dwell_s=best_dwell * dt,
                  work_abs_J=float(work), steps=len(rows))
    if swing_start is not None:
        result["motion_elapsed_s"] = rows[-1]["time"] - swing_start
        flown = [row for row in rows if row["clean"] and row["phase"] != PHASES.index("admit")]
        if flown:
            result["peak_clean_palm_speed_mps"] = float(max(
                np.linalg.norm(row["hand_velocity_mps"], axis=1).max() for row in flown))
            within = next((row for row in flown
                           if np.linalg.norm(np.asarray(row["hand_xyz_m"]) - p1, axis=1).max() <= POSE_TOL), None)
            if within is not None:
                result["first_within_final_goal_s"] = within["time"] - swing_start
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="fresh ignored output directory")
    parser.add_argument("--layout", choices=("compact_anchor", "wide", "asymmetric_high_step", "slab"), default="compact_anchor")
    parser.add_argument("--hand", choices=LABELS[:2], default="RH")
    parser.add_argument("--direction", choices=("extend", "retract"), default="extend")
    parser.add_argument("--start-offset-m", type=float, default=.145)
    parser.add_argument("--end-offset-m", type=float, default=.035)
    parser.add_argument("--feet-fraction", type=float, default=.8)
    parser.add_argument("--ramp-s", type=float, default=2.8, help="detached goal ramp in simulated seconds (default: 2.8)")
    parser.add_argument("--fit-preload", action="store_true")
    parser.add_argument("--root-shift-m", nargs=3, type=float, default=(0., 0., 0.), metavar=("X", "Y", "Z"))
    parser.add_argument("--foot-seat-m", type=float, default=0.)
    parser.add_argument("--wrist-rad", type=float, default=-.5, help="detached wrist impedance reference")
    parser.add_argument("--stance-gain", type=float, default=1.)
    parser.add_argument("--goal-motor", action="store_true", help="Use the reusable measured-state goal motor controller")
    parser.add_argument("--budget-s", type=float, default=22.)
    args = parser.parse_args()
    if not (CLEAR_M < args.end_offset_m < args.start_offset_m <= .25 and .5 <= args.feet_fraction <= .95
            and .8 <= args.ramp_s <= MOVE_LIMIT_S - HOLD_S and 0. < args.budget_s <= 45.
            and np.linalg.norm(args.root_shift_m) <= .24 and 0. <= args.foot_seat_m <= .0008
            and abs(args.wrist_rad) <= .9 and 1. <= args.stance_gain <= 8.):
        parser.error("invalid bounded swing geometry/control/budget")
    root = Path(__file__).resolve().parents[1] / "outputs"
    out = args.out.resolve()
    if not out.is_relative_to(root.resolve()) or out == root.resolve():
        parser.error("--out must be a fresh child of ignored outputs/")
    out.mkdir(exist_ok=False)
    hand = LABELS.index(args.hand)
    deadline = monotonic() + args.budget_s
    probe = Probe(Variant.DIRECTIONAL, args.layout)
    cm = probe.cm
    report = dict(schema="native_c_hand_motion_v1", base="1727924", backend="MuJoCo Native CPU", mujoco=mujoco.__version__,
                  model_sha256=cm.model_sha256, dt_s=probe.dt, epochs=EPOCHS, phases=PHASES, motors=probe.motors.names,
                  source=[cm.hold_ids[h] for h in cm.source], destination=cm.hold_ids[cm.destinations[hand]],
                  config={k: v for k, v in vars(args).items() if k != "out"},
                  entry_s=ENTRY_S, qualification_dwell_s=HOLD_S, motion_min_m=MOTION_MIN, decimetre_min_m=LARGE_MIN,
                  clearance_min_m=CLEAR_M, palm_calm_mps=HOVER_SPEED, goal_tolerance_m=POSE_TOL,
                  calm=CALM.tolist(), foot_slip_max_mps=MAX_SLIP_SPEED,
                  contact_law=dict(direction_patience_s=cm.rules.directional_patience_s,
                                   direction_min_net_N=cm.rules.cone_min_load, fatigue_rate=cm.rules.fatigue_rate,
                                   recovery_rate=cm.rules.recovery_rate, cooldown_s=cm.rules.cooldown_s),
                   reset_admitted=False, swing_qualified=False, transfer_qualified=False,
                   continuous_release_attempted=False, destination_capture_commanded=False)
    (out / "model.xml").write_text(cm.xml)
    try:
        seed, p0, p1, geometry = draft(probe, hand, args.start_offset_m, args.end_offset_m,
                                              args.direction, np.asarray(args.root_shift_m), args.foot_seat_m,
                                              args.wrist_rad, deadline)
        report["swing_geometry"] = geometry
    except (ValueError, RuntimeError, TimeoutError, np.linalg.LinAlgError) as exc:
        report.update(status="setup_budget" if isinstance(exc, TimeoutError) else "kinematic_blocked", reason=str(exc))
    else:
        try:
            result, rows = run(probe, hand, seed, p0, p1, args.feet_fraction, args.ramp_s, args.fit_preload,
                               args.stance_gain, deadline, goal_motor=args.goal_motor)
        except (ValueError, RuntimeError, TimeoutError, np.linalg.LinAlgError) as exc:
            report.update(status="setup_budget" if isinstance(exc, TimeoutError) else "setup_blocked", reason=str(exc))
        else:
            report.update(result)
            if rows:
                a = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
                a.update(target_geom=np.asarray(cm.hold_geoms[cm.destinations[hand]]),
                         root_displacement_m=a["qpos"][:, :3] - a["qpos"][0, :3],
                         com_displacement_m=a["com_xyz_m"] - a["com_xyz_m"][0],
                         peak_support_slip_mps=np.maximum.accumulate(a["foot_slip_mps"].max(axis=(1, 2))))
                np.savez_compressed(out / "unified-trace.npz", **a)
                report.update(trace_sha256=trace_digest(a), trace="unified-trace.npz")
                clean = a["clean"]
                if clean.any():
                    report.update(clean_peak_foot_slip_mps=a["foot_slip_mps"][clean].max(axis=(0, 1)).tolist(),
                                  clean_min_source_destination_gap_m=a["moving_gap_m"][clean].min(axis=(0, 1)).tolist())
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['status']}: {out / 'report.json'}")


if __name__ == "__main__":
    main()
