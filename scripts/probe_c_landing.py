#!/usr/bin/env python3
"""Native C high-step RF landing-only probe. No crossing, policy or GPU backend."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

if __package__:
    from .probe_large_body_motion import (CALM, CLEAR_M, ENTRY_S, EPOCHS, FEET, LABELS, LIMBS, WINDOW,
                                         Command, EntryAuditEnv, Probe, guard, pair, reference_tick,
                                         smooth, speed, trace_digest)
else:
    from probe_large_body_motion import (CALM, CLEAR_M, ENTRY_S, EPOCHS, FEET, LABELS, LIMBS, WINDOW,
                                        Command, EntryAuditEnv, Probe, guard, pair, reference_tick,
                                        smooth, speed, trace_digest)
from boulder_v1 import c_contact_acceptance as acceptance
from boulder_v1.c_native_tread import measure_tread_kinematics
from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.schema import ClimberProfile
from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED
from boulder_v1.unified_body import Variant
from boulder_v1.unified_native import ReleaseReason
from boulder_v1.whole_body_reference import solve_whole_body_reference


RF = 3
HOVER_M, HOVER_TOL_M = .010, .001
CENTER_TOL_M, ALIGN_RAD = .003, np.deg2rad(2.)
HOVER_SPEED_MPS = .005
DESCENT_MPS = .004
PRESS_DEPTH_M = .003  # Reference offset only; actual contact penetration remains guarded.
PRESS_MAX_N, PRESS_RATE_N_S, ADMISSION_LOAD_N = 20., 30., 15.
PRELOAD_TRIM_NM = 1.
PRELOAD_RAMP_S = .5
ONSET_NORMAL_MPS = .010
TREAD_OFFSET_M = np.array([0., -.006, 0.])  # Heelward margin for the front of the shoe at the wall.
PHASES = ("reset", "descent", "stabilize")
ARCHIVE = Path(__file__).resolve().parents[1] / "outputs/large-motion-c-step-final"
PROFILE = ClimberProfile("c-landing")
AUDIT_COLUMNS = ("source_normal_N", "source_collision_magnitude_sum_N", "source_gap_m", "destination_gap_m",
                 "source_manifold_count", "destination_manifold_count", "source_loaded_slip_mps",
                 "source_tread_valid", "assembled_destination_touch", "destination_tread_valid")


def rotation_error(current, goal):
    quat, error = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(goal @ current.T).ravel())
    mujoco.mju_quat2Vel(error, quat if quat[0] >= 0. else -quat, 1.)
    return error


def frame(pos, rotation):
    return Frame(tuple(pos), tuple(map(tuple, rotation.reshape(3, 3))))


def foot_geometry(cm):
    h = cm.destinations[RF]
    surface = canonical_geometry(cm.layout.scene.region(cm.hold_ids[h])).foot_surface_frame
    return np.asarray(surface.position), np.asarray(surface.rotation)


def sole_center(m, d, g):
    rot = d.geom_xmat[g].reshape(3, 3)
    return d.geom_xpos[g] - m.geom_size[g, 2] * rot[:, 2], rot


def point_velocity(m, d, b1, b2, p1, p2, qvel):
    a, b = np.empty((2, 3, m.nv))
    mujoco.mj_jac(m, d, a, None, p1, b1)
    mujoco.mj_jac(m, d, b, None, p2, b2)
    return (a - b) @ qvel


def measure_foot(cm, m, d, qvel, *, forces):
    """Closest-point velocity in the tread frame, plus every destination manifold row."""
    g = int(cm.limb_geoms[RF])
    h = int(cm.hold_geoms[cm.destinations[RF]])
    origin, rot = foot_geometry(cm)
    center, sole = sole_center(m, d, g)
    witness = np.zeros((2, 3))
    gap = mujoco.mj_geomDistance(m, d, g, h, 1., witness.ravel())
    if not np.isfinite(gap) or gap >= 1.:
        raise ValueError("RF destination closest-point witness unavailable")
    velocity = point_velocity(m, d, int(m.geom_bodyid[g]), int(m.geom_bodyid[h]), *witness, qvel)
    rows = []
    raw_normal = raw_slip = raw_power = 0.
    for j, c in enumerate(d.contact):
        if {c.geom1, c.geom2} != {g, h}:
            continue
        sign = 1. if c.geom2 == g else -1.
        basis = c.frame.reshape(3, 3) * np.array([sign, 1., sign])[:, None]
        vel = point_velocity(m, d, int(m.geom_bodyid[g]), int(m.geom_bodyid[h]), c.pos, c.pos, qvel)
        row = dict(dist_m=c.dist, point_world_m=c.pos.tolist(), normal_world=basis[0].tolist(),
                   normal_dot_tread=float(basis[0] @ rot[:, 2]), normal_dot_sole=float(basis[0] @ sole[:, 2]),
                   velocity_row_mps=(basis @ vel).tolist(), velocity_tread_mps=(rot.T @ vel).tolist(),
                   assembled=EntryAuditEnv._assembled(d, j, c))
        if forces and row["assembled"]:
            wrench = np.empty(6)
            mujoco.mj_contactForce(m, d, j, wrench)
            f = sign * (c.frame.reshape(3, 3).T @ wrench[:3])
            row.update(force_world_N=f.tolist(), normal_N=float(wrench[0]), power_W=float(f @ vel))
            raw_normal += max(0., wrench[0])
            raw_power += f @ vel
            if np.linalg.norm(f) > FORCE_TOLERANCE:
                raw_slip = max(raw_slip, np.linalg.norm((basis @ vel)[1:]))
        rows.append(row)
    wall = m.geom("resting_wall_geom").id
    return dict(gap_m=gap, wall_gap_m=mujoco.mj_geomDistance(m, d, g, wall, 1., None),
                witness_world_m=witness.tolist(), velocity_tread_mps=(rot.T @ velocity).tolist(),
                sole_center_tread_m=(rot.T @ (center - origin)).tolist(),
                rotation_error_rad=float(np.linalg.norm(rotation_error(sole, rot))),
                sole_normal_world=sole[:, 2].tolist(), raw_normal_N=raw_normal,
                loaded_row_slip_mps=raw_slip, collision_power_W=raw_power, rows=rows)


def diagnose_archive(cm, directory):
    """Use archived epochs for forces/guards; reconstruct only kinematics and manifold velocities."""
    with np.load(directory / "step-RF/unified-trace.npz", allow_pickle=False) as trace:
        a = dict(trace)
    report = json.loads((directory / "report.json").read_text())
    model_path = directory / "step-RF/model.xml"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != report["model_sha256"]:
        raise ValueError("archive model digest mismatch")
    m = mujoco.MjModel.from_xml_path(str(model_path))
    # The published digest excluded constant renderer metadata added on save.
    digest = trace_digest({k: v for k, v in a.items() if k != "target_geom"})
    trial = report["trials"]["step-RF"]
    if digest != trial["trace_sha256"] or m.nq != cm.native.nq:
        raise ValueError("archive trace/model mismatch")
    h = cm.destinations[RF]
    hit = np.flatnonzero(a["moving_pair_audit"][:, :, 8].any(axis=1))
    if not hit.size or hit[0] == 0:
        raise ValueError("no archived first-touch interval with preceding saved state")
    i = int(hit[0])
    epochs = {}
    for j, (epoch, state_index) in enumerate(zip(EPOCHS, (i - 1, i, i))):
        d = mujoco.MjData(m)
        m.eq_data[:] = a["anchors"][state_index]
        d.eq_active[:] = a["eq_active"][state_index]
        d.qpos[:] = a["qpos"][state_index]
        d.qvel[:] = a["qvel"][state_index]
        mujoco.mj_forward(m, d)
        measured = measure_foot(cm, m, d, d.qvel, forces=False)
        for key in ("raw_normal_N", "loaded_row_slip_mps", "collision_power_W"):
            measured.pop(key)  # No warmstart or applied forces from the archive are reconstructed.
        audit = a["moving_pair_audit"][i, j]
        if not np.isclose(measured["gap_m"], audit[3], atol=1e-9, rtol=0.):
            raise ValueError(f"archived {epoch} RF geometry mismatch")
        epochs[epoch] = dict(time_s=float(a["time"][state_index]), **measured,
                             archived_manifold_count=int(audit[5]), archived_tread_valid=bool(audit[9]),
                             archived_normal_N=float(a["foot_N"][i, j, 1]),
                             archived_slip_mps=float(a["foot_slip_mps"][i, j, 1]))
    return dict(path=str(directory), trace_sha256=digest, tick=i + 1,
                velocity_provenance="Kinematic reconstruction from saved endpoint states; forces/slip from archive",
                destination=cm.hold_ids[h], elapsed_approach_s=float(a["time"][i] - trial["entry"]["approach_start_s"]),
                failure=trial["failure"], epochs=epochs)


class LandingEnv(EntryAuditEnv):
    def __init__(self, cm, pose, *, corrected_tread=False):
        self.foot_audit = {}
        self.tread_audit = {}
        self._tread_step = False
        super().__init__(cm, pose, RF)
        self._preimpact = mujoco.MjData(self.model) if corrected_tread else None

    def step(self, control, intent, target):
        if self._preimpact is None:
            return super().step(control, intent, target)
        self.tread_audit.clear()
        mujoco.mj_copyData(self._preimpact, self.model, self.data)
        self._tread_step = True
        try:
            return super().step(control, intent, target)
        finally:
            self._tread_step = False

    def _measure(self, d, time_s, active_eq, qvel):
        epoch = super()._measure(d, time_s, active_eq, qvel)
        cm, m = self.contact_model, self.model
        foot = measure_foot(cm, m, d, qvel, forces=True)
        lf, wall = int(cm.limb_geoms[2]), m.geom("resting_wall_geom").id
        wrench, wall_force = np.empty(6), np.zeros(3)
        for j, c in enumerate(d.contact):
            if {c.geom1, c.geom2} == {lf, wall} and self._assembled(d, j, c):
                mujoco.mj_contactForce(m, d, j, wrench)
                wall_force += (1. if c.geom2 == lf else -1.) * (c.frame.reshape(3, 3).T @ wrench[:3])
        foot.update(lf_wall_gap_m=mujoco.mj_geomDistance(m, d, lf, wall, 1., None),
                    lf_wall_force_world_N=wall_force.tolist())
        self.foot_audit[id(epoch)] = foot
        if self._tread_step and d is self.data:
            post = time_s > self._preimpact.time  # Endpoint and any release re-solve.
            self.tread_audit[id(epoch)] = measure_tread_kinematics(
                m, d, int(cm.collision_geoms[RF]), (int(cm.hold_geoms[cm.destinations[RF]]),),
                sole_geom=int(cm.limb_geoms[RF]), preimpact=self._preimpact if post else None,
                qvel=None if post else qvel)
        return epoch


def hover_seed(probe):
    cm, m, motors = probe.cm, probe.cm.native, probe.motors
    if probe.prep.failure_reason:
        raise ValueError(probe.prep.failure_reason)
    q = np.asarray(probe.prep.qpos)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    frames = {limb: frame(d.site_xpos[cm.limb_sites[i]], d.site_xmat[cm.limb_sites[i]] if i < 2 else
                          d.geom_xmat[cm.limb_geoms[i]]) for i, limb in enumerate(LIMBS)}
    g, s = cm.limb_geoms[RF], cm.limb_sites[RF]
    center, sole = sole_center(m, d, g)
    site_offset = sole.T @ (d.site_xpos[s] - center)
    origin, rot = foot_geometry(cm)
    frames[LIMBS[RF]] = frame(origin + rot @ (site_offset + TREAD_OFFSET_M + (0., 0., HOVER_M)), rot)
    holds = dict(cm.layout.scene.start_configuration)
    holds[LIMBS[RF]] = cm.hold_ids[cm.destinations[RF]]
    root = frame(q[:3], d.xmat[m.body("climber_root").id])
    waist = {name: float(q[adr]) for name, adr in zip(motors.names[:3], motors.qadr[:3])}
    sol = solve_whole_body_reference(m, cm.layout.scene, PROFILE, q, holds, root_target=root,
                                     waist_target=waist, support_frames=frames, max_iterations=80, tolerance=2e-7)
    if not sol.converged:
        raise ValueError(f"hover IK: {sol.reason}")
    seed = np.asarray(sol.qpos)
    holds.pop(LIMBS[RF])
    allocation = estimate_support_torques(m, cm.layout.scene, PROFILE, seed, holds, allocation_mode="constrained",
                                         motor_reserve_fraction=.1, nominal_feet_fraction=.65)
    return seed, np.array([allocation["torques_Nm"][name] for name in motors.names]), allocation


def run_landing(probe, seed, prior, torque, *, hover_only=False, corrected_tread=False):
    cm, motors, dt = probe.cm, probe.motors, probe.dt
    report = dict(status="setup_blocked", reset_qualified=False, landing_qualified=False,
                  first_manifold=None, first_loaded_touch=None, first_native_support_s=None,
                  admitted_s=None, failure=None)
    frames, events = [], []
    env = LandingEnv(cm, seed, corrected_tread=corrected_tread)
    m, d = env.model, env.data
    admission_n, dwell_s = ADMISSION_LOAD_N, WINDOW
    was_loaded = np.zeros(1, dtype=bool)
    if corrected_tread:
        admission_n = float(acceptance.FUNCTIONAL_BW * m.body_subtreemass[probe.root] * np.linalg.norm(m.opt.gravity))
        dwell_s = acceptance.STABILIZED_S
        report.update(physical_acceptance=acceptance.VERSION, functional_load_N=admission_n, dwell_s=dwell_s)
    required = {i: int(h) for i, h in enumerate(cm.source) if i != RF}
    allowed = {pair(cm, i, h) for i, h in required.items()}
    dst, src = int(cm.destinations[RF]), int(cm.source[RF])
    dst_pair = pair(cm, RF, dst)
    feet = FEET, [cm.source[2], dst]
    ref, rate = seed[motors.qadr].copy(), np.zeros(m.nu)
    wanted = ref.copy()
    leg = motors.legs & np.char.startswith(np.asarray(motors.names), "right_")
    jp, jr = np.empty((2, 3, m.nv))
    origin, rot = foot_geometry(cm)
    phase, clean_entry, stable = "reset", 0, 0
    descent_start = None
    work_abs = work_signed = 0.
    phase_work = {key: 0. for key in PHASES}
    last_hover_issues = []

    for tick in range(round(10. / dt)):
        env.audit.clear()
        env.foot_audit.clear()
        s0 = speed(d, motors)
        qvel0 = d.qvel.copy()
        # Preserve the capture command, then make a bounded measured preload trim.
        ff = prior + smooth(tick * dt / PRELOAD_RAMP_S) * (torque - prior)
        height = HOVER_M
        press_N = 0.
        if phase != "reset":
            height = max(-PRESS_DEPTH_M, HOVER_M - DESCENT_MPS * (d.time - descent_start))
        if tick:
            # Feedback from the actual free-body pose. Move the sole center only
            # along the tread normal; never substitute a solved pose into live data.
            center, sole = sole_center(m, d, cm.limb_geoms[RF])
            mujoco.mj_jac(m, d, jp, jr, center, int(cm.limb_bodies[RF]))
            jac = np.vstack((jp[:, motors.vadr[leg]], .12 * jr[:, motors.vadr[leg]]))
            error = np.r_[origin + rot @ (TREAD_OFFSET_M + (0., 0., height)) - center, .12 * rotation_error(sole, rot)]
            delta = np.linalg.solve(jac.T @ jac + 1e-5 * np.eye(leg.sum()), jac.T @ error)
            wanted[leg] = d.qpos[motors.qadr[leg]] + np.clip(2. * delta, -.08, .08)
            if report["first_loaded_touch"] is not None:
                press_N = min(PRESS_MAX_N, PRESS_RATE_N_S * (d.time - report["first_loaded_touch"]["time_s"]))
                # Joint torques only. The solver still determines all contact forces.
                ff[leg] -= (rot[:, 2] @ jp[:, motors.vadr[leg]]) * press_N
        intent = np.full(2, int(tick == 0), dtype=int)
        try:
            ref, rate = reference_tick(ref, rate, wanted, motors.limits, dt)
            ctrl = np.clip((ff + motors.kp * (ref - d.qpos[motors.qadr]) - motors.kd * qvel0[motors.vadr]) /
                           motors.gear, *m.actuator_ctrlrange.T)
            step = env.step(ctrl, intent, cm.source[:2])
        except (ValueError, RuntimeError) as exc:
            report.update(status="operational_abort", failure=dict(tick=tick + 1, phase=phase, reasons=[str(exc)]))
            break
        epochs = (step.applied, step.endpoint, step.current)
        audit = np.array([env.audit[id(e)] for e in epochs])
        foot = [env.foot_audit[id(e)] for e in epochs]
        issues = guard(env, step, motors, required | ({RF: dst} if phase == "stabilize" else {}),
                       allowed if phase == "reset" else allowed | {dst_pair})
        if tick == 0 and not step.acquired.all():
            issues["capture"] = [f"{LABELS[i]}:{ReleaseReason(int(step.trial_reason[i])).name}"
                                 for i in range(2) if not step.acquired[i]]
        if np.any((audit[:, 2] <= CLEAR_M) | (audit[:, 4] != 0)):
            issues["source_clearance"] = [name for name, ok in zip(EPOCHS, (audit[:, 2] > CLEAR_M) & (audit[:, 4] == 0)) if not ok]
        if phase == "reset" and np.any((audit[:, 3] <= CLEAR_M) | (audit[:, 5] != 0)):
            issues["reset_destination_clearance"] = [name for name, ok in zip(EPOCHS, (audit[:, 3] > CLEAR_M) & (audit[:, 5] == 0)) if not ok]
        if not audit[:, 9].all():
            issues["destination_tread"] = [name for name, ok in zip(EPOCHS, audit[:, 9]) if not ok]
        s1 = np.maximum(s0, speed(d, motors))
        calm = bool((s1 <= CALM).all())
        velocity = np.array([a["velocity_tread_mps"] for a in foot])
        centers = np.array([a["sole_center_tread_m"] for a in foot])
        angles = np.array([a["rotation_error_rad"] for a in foot])
        tangent_error = np.linalg.norm(centers[:, :2] - TREAD_OFFSET_M[:2], axis=1)
        last_hover_issues = [name for name, ok in (
            ("calm", calm), ("10 mm measured gap", (np.abs(audit[:, 3] - HOVER_M) <= HOVER_TOL_M).all()),
            ("center", (tangent_error <= CENTER_TOL_M).all()), ("orientation", (angles <= ALIGN_RAD).all()),
            ("relative speed", (np.linalg.norm(velocity, axis=1) <= HOVER_SPEED_MPS).all())) if not ok]
        if phase != "reset" and (np.any(tangent_error > CENTER_TOL_M) or np.any(angles > ALIGN_RAD)):
            issues["descent_alignment"] = [name for name, r, angle in zip(EPOCHS, tangent_error, angles)
                                            if r > CENTER_TOL_M or angle > ALIGN_RAD]
        tread_trace = {}
        first_manifold = (audit[:, 5] > 0).any()
        any_loaded = any(dst_pair in e.loaded_pairs for e in epochs)
        load = np.array([e.contacts.normal_N[RF, dst] for e in epochs])
        if corrected_tread:
            measured = (env.tread_audit[id(e)] for e in epochs)
            samples = acceptance.TreadKinematics(*(np.stack(x) for x in zip(*measured)))
            bad, was_loaded, onset = acceptance.touchdown(np, samples, was_loaded, np.array([phase != "reset"]))
            if bad[0]:
                issues["tread_touchdown"] = ["invalid, disallowed or too-fast destination row"]
            registered = acceptance.registered(np, samples.sole_center, samples.sole_rotation, origin, rot)
            load = samples.normal_load_n[:, 0]
            first_manifold, any_loaded = samples.manifold.any(), (load > 0.).any()
            tread_trace = dict(rf_tread_manifold=samples.manifold[:, 0], rf_tread_touching=samples.touching[:, 0],
                               rf_tread_invalid=samples.invalid[:, 0], rf_tread_closing_mps=samples.approach_mps[:, 0],
                               rf_tread_tangent_mps=samples.tangent_mps[:, 0], rf_tread_normal_N=load,
                               rf_tread_registered=registered, rf_touchdown_closing_mps=onset[0])
        first = report["first_manifold"] is None and first_manifold
        first_loaded = report["first_loaded_touch"] is None and any_loaded
        if first or first_loaded:
            event = dict(tick=tick + 1, phase=phase, time_s=float(d.time), epochs=dict(zip(EPOCHS, foot)))
            if first:
                report["first_manifold"] = event
                # Check actual approach speed at the first manifold, including the preceding clear epoch.
                if not corrected_tread and (np.any(velocity[:, 2] < -ONSET_NORMAL_MPS) or np.any(
                        np.linalg.norm(velocity[:, :2], axis=1) > MAX_SLIP_SPEED) or any(
                        row["velocity_row_mps"][0] < -ONSET_NORMAL_MPS for a in foot for row in a["rows"])):
                    issues["contact_onset_speed"] = ["closest-point tread-frame velocity exceeds landing gate"]
            if first_loaded:
                report["first_loaded_touch"] = event
        support = np.stack([e.foot_support[(FEET - 2, feet[1])] for e in epochs])
        if phase != "reset" and support[:, 1].all() and not issues:
            if report["first_native_support_s"] is None:
                report["first_native_support_s"] = float(d.time)
            if report["admitted_s"] is None and (load >= admission_n).all():
                report["admitted_s"] = float(d.time)
            held = press_N == PRESS_MAX_N and height == -PRESS_DEPTH_M
            if corrected_tread:
                held &= registered.all() and (load >= admission_n).all() and not step.violation_s.any()
            stable = stable + 1 if calm and held and report["admitted_s"] is not None else 0
        else:
            stable = 0

        torque_applied = d.qfrc_actuator[motors.vadr].copy()
        # Direct scalar motors: the same control acts over the integrated step.
        joules = torque_applied * qvel0[motors.vadr] * dt
        work_abs += np.abs(joules).sum()
        work_signed += joules.sum()
        phase_work[phase] += np.abs(joules).sum()
        current = step.current
        frames.append(dict(time=float(d.time), epoch_time_s=[e.time_s for e in epochs], phase=PHASES.index(phase),
                           qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=ctrl, ref_rad=ref.copy(), rate_rad_s=rate.copy(),
                           anchors=m.eq_data.copy(), eq_active=d.eq_active.copy(), intent=intent, grip_target=cm.source[:2],
                           stamina=step.stamina.copy(), violation_s=step.violation_s.copy(), release_reason=step.release_reason.copy(),
                           hand_hold=[e.hand_hold for e in epochs], grip_valid=[e.grip_valid for e in epochs],
                           hand_equality_world_N=[e.equality_world for e in epochs], hand_net_on_hold_N=[e.load_world for e in epochs],
                           foot_support=support, foot_N=[e.contacts.normal_N[feet] for e in epochs],
                           foot_slip_mps=[e.contacts.slip_mps[feet] for e in epochs], foot_bands_N=current.contacts.regions_N[feet],
                           force_world_N=np.vstack((-current.load_world, current.collision_world[feet])),
                           foot_collision_world_N=[e.collision_world[feet] for e in epochs],
                           speed=s1, clean=not issues, calm=calm, hover_ok=not issues and not last_hover_issues,
                           moving_pair_audit=audit, goal_height_m=height, press_command_N=press_N, rf_velocity_tread_mps=velocity,
                           rf_witness_world_m=[a["witness_world_m"] for a in foot], rf_center_tread_m=centers,
                           rf_wall_gap_m=[a["wall_gap_m"] for a in foot],
                           lf_wall_gap_m=[a["lf_wall_gap_m"] for a in foot],
                           lf_wall_force_world_N=[a["lf_wall_force_world_N"] for a in foot],
                           rf_rotation_error_rad=angles, rf_normal_world=[a["sole_normal_world"] for a in foot],
                           rf_raw_normal_N=[a["raw_normal_N"] for a in foot], rf_loaded_row_slip_mps=[a["loaded_row_slip_mps"] for a in foot],
                           rf_collision_power_W=[a["collision_power_W"] for a in foot], motor_torque_Nm=torque_applied,
                           motor_work_pre_J=joules, com_xyz_m=d.subtree_com[probe.root].copy(),
                           limb_xyz_m=d.site_xpos[cm.limb_sites].copy(), **tread_trace))
        if first or first_loaded or issues:
            events.append(dict(tick=tick + 1, time_s=float(d.time), phase=phase, reasons=issues, foot=foot))
        if issues:
            report.update(status="reset_guard_failure" if phase == "reset" else "landing_guard_failure",
                          failure=dict(tick=tick + 1, time_s=float(d.time), phase=phase, reasons=issues))
            break
        if phase == "reset":
            clean_entry = clean_entry + 1 if not last_hover_issues else 0
            if clean_entry >= round(ENTRY_S / dt) and d.time >= PRELOAD_RAMP_S + ENTRY_S - 1e-12:
                report.update(reset_qualified=True, reset_earned_s=clean_entry * dt, reset_qualified_s=float(d.time))
                if hover_only:
                    report["status"] = "calibration_hover_qualified"
                    break
                report["descent_start_s"] = float(d.time)
                descent_start, phase = d.time, "descent"
            elif d.time >= 2.:
                report.update(status="reset_timeout", failure=dict(tick=tick + 1, time_s=float(d.time), phase=phase,
                                                                    reasons=last_hover_issues))
                break
        elif report["admitted_s"] is not None:
            phase = "stabilize"
            if stable >= round(dwell_s / dt) + int(corrected_tread):
                report.update(status="landing_only_qualified", landing_qualified=True)
                break
    else:
        report.update(status="landing_timeout", failure=dict(phase=phase, reasons=["no completed four-contact dwell"]))
    stable_s = (max(0, stable - 1) if corrected_tread else stable) * dt
    report.update(steps=len(frames), reset_final_contiguous_s=clean_entry * dt, stable_final_contiguous_s=stable_s,
                  abs_motor_work_J=float(work_abs), signed_motor_work_J=float(work_signed), abs_phase_motor_work_J=phase_work)
    arrays = {key: np.stack([row[key] for row in frames]) for key in frames[0]} if frames else {}
    if frames:
        entry = arrays["phase"] == PHASES.index("reset")
        report["hover_gap_range_m"] = [float(f(arrays["moving_pair_audit"][entry, :, 3])) for f in (np.min, np.max)]
        report["minimum_wall_gaps_m"] = {key: float(arrays[f"{key}_wall_gap_m"].min()) for key in ("lf", "rf")}
        if report["reset_qualified"]:
            qualified = arrays["moving_pair_audit"][entry][-round(ENTRY_S / dt):]
            report["qualified_hover_gap_range_m"] = [float(f(qualified[:, :, 3])) for f in (np.min, np.max)]
    return report, arrays, events


def save_trial(out, cm, result, arrays, events=(), *, moving=RF):
    out.mkdir()
    (out / "model.xml").write_text(cm.xml)
    if arrays:
        arrays["target_geom"] = np.asarray(cm.hold_geoms[cm.destinations[moving]])
        if "com_xyz_m" in arrays and "foot_bands_N" in arrays:
            arrays["root_displacement_m"] = arrays["qpos"][:, :3] - arrays["qpos"][0, :3]
            arrays["com_displacement_m"] = arrays["com_xyz_m"] - arrays["com_xyz_m"][0]
            arrays["peak_support_slip_mps"] = np.maximum.accumulate(arrays["foot_slip_mps"].max(axis=(1, 2)))
        np.savez_compressed(out / "unified-trace.npz", **arrays)
        result.update(trace_sha256=trace_digest(arrays), trace=f"{out.name}/unified-trace.npz",
                      peak_foot_slip_mps=arrays["foot_slip_mps"].max(axis=(0, 1)).tolist())
        if "foot_support" in arrays:
            result["terminal_epoch_support"] = arrays["foot_support"][-1].tolist()
    (out / "events.json").write_text(json.dumps(events, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new output directory (refuses overwrite)")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="read-only archived high-step run")
    parser.add_argument("--hand-entry", action="store_true", help="separate LH and RH unload-only trials from the source")
    parser.add_argument("--corrected-tread", action="store_true", help="opt into shared C v2 tread acceptance")
    args = parser.parse_args(argv)
    args.out.mkdir(exist_ok=False)
    probe = Probe(Variant.DIRECTIONAL, "asymmetric_high_step")
    report = dict(schema="native_c_landing_v1", backend="MuJoCo Native CPU", mujoco=mujoco.__version__,
                  variant=probe.cm.variant.value, layout="asymmetric_high_step", dt_s=probe.dt,
                  model_sha256=hashlib.sha256(probe.cm.xml.encode()).hexdigest(), epochs=EPOCHS, phases=PHASES,
                  moving_pair_audit_columns=AUDIT_COLUMNS, tread_vector_order=("lateral", "along_tread", "outward_normal"),
                  motor_order=probe.motors.names, thresholds=dict(hover_m=HOVER_M, hover_tolerance_m=HOVER_TOL_M,
                  tangent_offset_tread_m=TREAD_OFFSET_M.tolist(), center_tolerance_m=CENTER_TOL_M,
                  alignment_rad=ALIGN_RAD, hover_speed_mps=HOVER_SPEED_MPS, admission_load_N=ADMISSION_LOAD_N,
                  descent_speed_mps=DESCENT_MPS, onset_normal_mps=ONSET_NORMAL_MPS, clear_m=CLEAR_M,
                  press_depth_m=PRESS_DEPTH_M, press_cap_N=PRESS_MAX_N, press_rate_N_per_s=PRESS_RATE_N_S,
                  preload_ramp_s=PRELOAD_RAMP_S, slip_mps=MAX_SLIP_SPEED, entry_s=ENTRY_S, dwell_s=WINDOW,
                  calm=CALM.tolist()))
    if args.corrected_tread:
        report.update(schema="native_c_landing_tread_v2", physical_acceptance=acceptance.VERSION)
        report["thresholds"].pop("admission_load_N")
        report["thresholds"].pop("onset_normal_mps")
        report["thresholds"].update(functional_load_bw=acceptance.FUNCTIONAL_BW, dwell_s=acceptance.STABILIZED_S,
                                    touch_row_speed_mps=acceptance.TOUCH_SPEED_MPS,
                                    registration_m=acceptance.REGISTRATION_M, registration_rad=acceptance.ANGLE_RAD)
    try:
        report["archive"] = diagnose_archive(probe.cm, args.archive)
    except (OSError, KeyError, ValueError) as exc:
        report["archive"] = dict(status="diagnosis_unavailable", reason=str(exc))
    result = dict(status="setup_blocked", reset_qualified=False, landing_qualified=False)
    try:
        seed, prior, allocation = hover_seed(probe)
        report.update(ik_seed_qpos=seed.tolist(), allocation_prior_Nm=allocation["torques_Nm"])
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        result["failure"] = {"setup": [str(exc)]}
    else:
        cal, arrays, events = run_landing(probe, seed, prior, prior, hover_only=True, corrected_tread=args.corrected_tread)
        save_trial(args.out / "calibration-RF", probe.cm, cal, arrays, events)
        report["calibration"] = cal
        if cal["reset_qualified"]:
            # Fit to actual actuator effort, not estimated reaction allocation.
            samples = arrays["motor_torque_Nm"][-round(ENTRY_S / probe.dt):]
            measured = samples.mean(axis=0)
            ceiling = .9 * probe.motors.gear * probe.cm.native.actuator_ctrlrange[:, 1]
            torque = np.clip(prior + np.clip(measured - prior, -PRELOAD_TRIM_NM, PRELOAD_TRIM_NM), -ceiling, ceiling)
            report["preload_fit"] = dict(measured_mean_Nm=measured.tolist(), fitted_Nm=torque.tolist(),
                                         sample_count=len(samples), trim_limit_Nm=PRELOAD_TRIM_NM)
            result, arrays, events = run_landing(probe, seed, prior, torque, corrected_tread=args.corrected_tread)
            save_trial(args.out / "landing-RF", probe.cm, result, arrays, events)
        else:
            result.update(status="calibration_blocked", failure=cal["failure"])
    report["landing"] = result
    if args.hand_entry:
        report["hand_entry"] = {}
        for moving, label in enumerate(LABELS[:2]):
            hand, arrays = probe.trial(Command(duration_s=6.), 22., moving=moving,
                                       feet_fraction=.8, unload_ramp_s=3.)
            hand["release_commanded"] = False
            hand["moving_pair_audit_columns"] = ("source_max_equality_or_net_N", *AUDIT_COLUMNS[1:])
            hand["phases"] = ("settle", "stance", "unload", "depart", "approach", "stabilize")
            report["hand_entry"][label] = hand
            save_trial(args.out / f"hand-entry-{label}", probe.cm, hand, arrays, moving=moving)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f'{result["status"]}: {args.out / "report.json"}; failure={result["failure"]}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
