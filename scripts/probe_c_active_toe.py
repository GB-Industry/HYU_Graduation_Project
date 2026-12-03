#!/usr/bin/env python3
"""Matched Native CPU toe press and supported elevation from the pointed C start."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco as mj
import numpy as np

if __package__:
    from . import probe_c_body_toe as toe
else:
    import probe_c_body_toe as toe

from boulder_v1.support import MIN_FOOT_LOAD


LAYOUT, SHOE = "compact_anchor", "toe-v1"
RF = 3
JOINTS = ("right_hip_pitch", "right_knee", "right_ankle_pitch", "left_hip_pitch", "left_knee")
EPOCHS = toe.EPOCHS
POST_S, HOLD_S = 3., .5
PHASES = ("reset", "settle", "passive", "ramp", "hold")
ROW_COLUMNS = ("sep_m", "assembled", "normal_N", "slip_mps", "tread_friction_fraction",
               "world_x_m", "world_y_m", "world_z_m", "box_x_m", "box_y_m", "box_z_m",
               "force_x_N", "force_y_N", "force_z_N", "couple_x_Nm", "couple_y_Nm", "couple_z_Nm")
TAPE_FIELDS = ("reference_rad", "feedforward_Nm", "blend", "phase", "intent", "target")


@dataclass(frozen=True)
class Command:
    mode: str
    deg: tuple[float, ...]
    ramp_s: float = 2.5


# Modest deterministic contrasts, not a search loop. Offsets are relative to
# the historical PD reference, not writes to the measured configuration.
CASES = {
    "passive": Command("passive", (0, 0, 0, 0, 0)),
    "ankle-6": Command("press", (0, 0, -6, 0, 0)),
    "ankle-9": Command("press", (0, 0, -9, 0, 0)),
    "sync-no-ankle": Command("rise", (-3, -6, 0, -3, -6)),
    "sync-8": Command("rise", (-3, -6, -8, -3, -6)),
    "sync-9": Command("rise", (-4, -6, -9, -3, -6)),
    "sync-8-fast": Command("rise", (-3, -6, -8, -3, -6), 1.6),
    "sync-slip-contrast": Command("rise", (-5, -7, -6, -3, -6)),
}


def pointed_setup():
    """Production collider/frame bindings; the verified stock-seeded pointed IK."""
    layout = toe.make_unified_layout(LAYOUT)
    stock = toe.build_contact_model(layout, toe.Variant.DIRECTIONAL)
    cm = toe.build_contact_model(layout, toe.Variant.DIRECTIONAL, shoe=SHOE)
    prep = toe.prepare_unified_source(stock)
    if prep.failure_reason or prep.qpos is None or prep.torque_ff is None:
        raise RuntimeError(f"Stock preparation failed: {prep.failure_reason}")
    pose, ik = toe.deliberate_pose(cm, np.asarray(prep.qpos))
    if not ik["converged"]:
        raise RuntimeError(f"Verified pointed IK did not converge: {ik}")
    return cm, pose, np.asarray(prep.torque_ff), ik


def command_tape(cm, pose, ff, case):
    """Full 0-based plan (no backend or MjData needed beyond model metadata)."""
    m = cm.native
    motors = toe.MotorMap.from_model(m)
    dt = float(m.opt.timestep)
    rest, post, ramp = (round(s / dt) for s in (toe.REST_S, POST_S, case.ramp_s))
    delta = np.zeros(m.nu)
    delta[[motors.names.index(n) for n in JOINTS]] = np.deg2rad(case.deg)
    k = np.arange(1, rest + post + 1) - rest
    blend = toe.smooth(k / ramp) if case.mode != "passive" else np.zeros(len(k))
    phase = np.where(k <= 0, 1, 2 if case.mode == "passive" else np.where(k <= ramp, 3, 4))
    intent = np.zeros((len(k), 2), dtype=np.int32)
    intent[0] = 1
    return dict(reference_rad=pose[motors.qadr] + blend[:, None] * delta,
                feedforward_Nm=np.broadcast_to(ff, (len(k), m.nu)), blend=blend, phase=phase,
                intent=intent, target=np.broadcast_to(cm.source[:2], intent.shape).astype(np.int32))


class ToeTelemetry(toe.NativeContactEnv):
    """Read from the actual epoch solve; never change a Native measurement or decision."""

    def __init__(self, cm, pose):
        self.samples = {}
        self.root = cm.native.body("climber_root").id
        self.ankles = tuple(cm.native.joint(f"{side}_ankle_pitch").id for side in ("left", "right"))
        self.pairs = tuple(tuple(map(int, p)) for p in zip(cm.collision_geoms, cm.hold_geoms[cm.source]))
        self.foot_lookup = {frozenset(pair): i for i, pair in enumerate(self.pairs[2:])}
        vertices = cm.foot_vertices_normalized * cm.native.geom_size[cm.limb_geoms[2:], None, :]
        self.heels = [v[v[:, 1] <= -.057] for v in vertices]
        self.motors = toe.MotorMap.from_model(cm.native)
        super().__init__(cm, pose)

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        cm, m = self.contact_model, self.model
        frames = cm.limb_geoms[2:]
        holds = cm.hold_geoms[cm.source[2:]]
        normal = cm.foot_normals[cm.source[2:]]
        center, rot = d.geom_xpos[frames], d.geom_xmat[frames].reshape(2, 3, 3)
        top = d.geom_xpos[holds] + normal * m.geom_size[holds, 2, None]
        point = center + rot @ toe.TOE_POINT
        anchor, axis = d.xanchor[list(self.ankles)], d.xaxis[list(self.ankles)]
        raw, force, moment, normal_moment, tread_moment, centroid = np.zeros((6, 2, 3))
        counts = np.zeros((2, 3), int)  # all loaded, toe, heel (over normals > tolerance)
        slip, jac_moment, friction = np.zeros((3, 2))
        rows = [[], []]
        wrench = np.zeros(6)
        jacp, jacr = np.empty((2, 3, m.nv))
        for k, c in enumerate(d.contact):
            i = self.foot_lookup.get(frozenset((c.geom1, c.geom2)))
            if i is None:
                continue
            h = cm.source[i+2]
            assembled = self._assembled(d, k, c)
            wrench.fill(0.)
            if assembled:
                mj.mj_contactForce(m, d, k, wrench)
            basis = c.frame.reshape(3, 3)
            sign = 1. if c.geom2 == self.pairs[i+2][0] else -1.
            n = sign * basis[0]
            f, couple = sign * (wrench.reshape(2, 3) @ basis)
            p = c.pos.copy()
            local = (p - center[i]) @ rot[i]
            v = self._pair_velocity(d, i+2, h, p, qvel)
            s = float(np.linalg.norm(v - (v @ n) * n))
            fn = wrench[0]
            utilization = float(np.sum(np.abs(wrench[1:3]) / c.friction[:2]) / fn) if fn > 0. else 0.
            if fn > 0.:
                slip[i] = max(slip[i], s)  # includes positive rows rejected for support
            if assembled and fn > toe.FORCE_TOLERANCE:
                bands = np.array([True, local[1] >= toe.TOE_Y_M, local[1] <= -toe.TOE_Y_M])
                raw[i] += fn * bands
                counts[i] += bands
                force[i] += f
                moment[i] += np.cross(p - anchor[i], f) + couple
                normal_moment[i] += np.cross(p - anchor[i], fn * n)
                tread_moment[i] += np.cross(p - top[i], f) + couple
                centroid[i] += fn * p
                friction[i] = max(friction[i], utilization)
                # Independent virtual-work check of the signed hinge projection.
                mj.mj_jac(m, d, jacp, jacr, p, int(cm.limb_bodies[i+2]))
                j = m.jnt_dofadr[self.ankles[i]]
                jac_moment[i] += jacp[:, j] @ f + jacr[:, j] @ couple
            rows[i].append([c.dist, assembled, fn, s, utilization, *p, *local, *f, *couple])
        foot = (toe.FEET, cm.source[2:])
        pitch_moment = (moment * axis).sum(axis=1)
        tread_normal = (force * normal).sum(axis=1)
        self.samples[id(e)] = (dict(
            epoch_time_s=time_s, com_world_m=d.subtree_com[self.root].copy(),
            motor_torque_Nm=d.qfrc_actuator[self.motors.vadr].copy(), motor_velocity_radps=qvel[self.motors.vadr].copy(),
            root_motor_generalized_force=d.qfrc_actuator[:6].copy(),
            max_abs_applied_force=float(max(np.abs(d.qfrc_applied).max(), np.abs(d.xfrc_applied).max())),
            foot_normal_N=raw[:, 0], foot_toe_N=raw[:, 1], foot_heel_N=raw[:, 2], foot_loaded_count=counts,
            foot_toe_fraction=raw[:, 1] / np.where(raw[:, 0] > 0., raw[:, 0], 1.),
            foot_owner_normal_N=e.contacts.normal_N[foot], foot_owner_slip_mps=e.contacts.slip_mps[foot],
            foot_manifolds=e.manifold_count[foot], foot_support=e.foot_support[toe.FEET-2, cm.source[2:]],
            foot_slip_mps=slip, foot_peak_friction_fraction=friction,
            foot_heel_m=np.array([((v @ r.T + x - t) @ n).min()
                                  for v, r, x, t, n in zip(self.heels, rot, center, top, normal)]),
            foot_gap_m=np.array([mj.mj_geomDistance(m, d, g, h, 1., None) for g, h in self.pairs[2:]]),
            foot_nose_down_deg=np.rad2deg(np.arcsin(np.clip(-(rot[:, :, 1] * normal).sum(axis=1), -1., 1.))),
            foot_toe_point_world_m=point, foot_centroid_world_m=centroid / np.where(raw[:, :1] > 0., raw[:, :1], 1.),
            foot_force_world_N=force, foot_tread_normal_N=tread_normal,
            foot_shear_N=np.linalg.norm(force - normal * tread_normal[:, None], axis=1),
            foot_cop_world_m=top + np.cross(normal, tread_moment)
            / np.where(tread_normal[:, None] > 0., tread_normal[:, None], 1.), foot_cop_valid=tread_normal > 0.,
            ankle_anchor_world_m=anchor, ankle_axis_world=axis, contact_moment_about_ankle_world_Nm=moment,
            contact_ankle_pitch_Nm=pitch_moment, contact_normal_ankle_pitch_Nm=(normal_moment * axis).sum(axis=1),
            contact_ankle_moment_jacobian_residual_Nm=pitch_moment - jac_moment,
            hand_hold=e.hand_hold, grip_valid=e.grip_valid, hand_on_hold_N=e.load_world,
            hand_equality_load_N=e.equality_N, owner_foot_bands_N=e.contacts.regions_N[foot]), rows)
        return e


def trial(cm, pose, tape, *, replay_ctrl=None):
    env = ToeTelemetry(cm, pose)  # the only reset; hand capture is a command, not a state write
    m, d, dt, motors = env.model, env.data, env.dt, env.motors
    allowed = set(map(frozenset, env.pairs))
    pair_names = [tuple(m.geom(g).name for g in pair) for pair in env.pairs]
    required = dict(enumerate(cm.source))
    preflight = toe.inspect_pose_geometry(m, pose, pair_names)
    bad = [v.geoms for v in preflight.violations if v.classification != "UNCERTIFIED"]
    bad_rows = [(m.geom(c.geom1).name, m.geom(c.geom2).name, float(c.dist)) for c in d.contact
                if c.dist <= -cm.rules.max_penetration_m or
                (c.dist < -1e-6 and frozenset((c.geom1, c.geom2)) not in allowed)]
    report = dict(status="complete", preflight=dict(classification=preflight.classification, reason=preflight.reason,
                  pair_counts=dict(preflight.pair_counts), rejected_pairs=bad, bad_manifold_rows=bad_rows))
    rest = round(toe.REST_S / dt)
    frames, packed_rows = [], []
    calm = best = 0

    def record(k, epochs, angles_before, saturated, step=None, issues=None):
        samples, offsets = [], []
        for e in epochs:
            sample, raw = env.samples[id(e)]
            samples.append(sample)
            spans = []
            for r in raw:
                spans.append((len(packed_rows), len(packed_rows)+len(r)))
                packed_rows.extend(r)
            offsets.append(spans)
        a = {name: np.stack([s[name] for s in samples]) for name in samples[0]}
        q = d.qpos[motors.qadr].copy()
        a["motor_angle_rad"] = np.stack((angles_before, q, q))
        a["motor_power_W"] = a["motor_torque_Nm"] * a["motor_velocity_radps"]
        # Motor transmission is a direct hinge gear; this is work over the
        # integrated interval, not work from the diagnostic endpoint solves.
        work = a["motor_torque_Nm"][0] * (q - angles_before)
        frames.append(dict(time=float(d.time), qpos=d.qpos.copy(), qvel=d.qvel.copy(), anchors=m.eq_data.copy(),
                           eq_active=d.eq_active.copy(), ctrl=d.ctrl.copy(), ctrl_saturated=saturated,
                           phase=0 if k < 0 else tape["phase"][k], clean=k >= 0 and not issues, is_reset=k < 0,
                           row_spans=offsets, motor_work_J=work,
                           acquired=np.zeros(2, bool) if step is None else step.acquired,
                           trial_reason=np.zeros(2, int) if step is None else step.trial_reason,
                           release_reason=env.release_reason.copy(), violation_s=env.violation_s.copy(),
                           stamina=env.stamina.copy(), cooldown_s=env.cooldown_s.copy(),
                           force_world_N=np.vstack((-a["hand_on_hold_N"][-1], a["foot_force_world_N"][-1])),
                           peak_support_slip_mps=float(a["foot_slip_mps"].max()),
                           rf_toe_load_fraction=a["foot_toe_fraction"][-1, 1], foot_bands_N=a["owner_foot_bands_N"][-1], **a))

    e = env.telemetry
    record(-1, (e,) * 3, pose[motors.qadr], np.zeros(m.nu, bool))
    if bad or bad_rows or (not preflight.feasible and preflight.reason != "Unsupported signed-distance geometry combination"):
        report["status"] = "reset_preflight_stop"
    else:
        # On exact replay run the recorded prefix, including the failing tick if present.
        n = len(tape["phase"]) if replay_ctrl is None else len(replay_ctrl)
        for k in range(n):
            if k == rest and calm < round(toe.WINDOW / dt):
                report["status"] = "settle_dwell_blocked"
                break
            ref = tape["reference_rad"][k]
            if ((ref < motors.limits[:, 0]) | (ref > motors.limits[:, 1])).any():
                report.update(status="reference_ROM", next_tick=k+1)
                break
            q = d.qpos[motors.qadr].copy()
            pre_speed = toe.speed(d, motors)
            raw = (tape["feedforward_Nm"][k] + motors.kp * (ref - q) - motors.kd * d.qvel[motors.vadr]) / motors.gear
            ctrl = np.clip(raw, *m.actuator_ctrlrange.T)
            if replay_ctrl is not None:
                np.testing.assert_array_equal(ctrl, replay_ctrl[k])
                ctrl = replay_ctrl[k]
            env.samples.clear()
            try:
                step = env.step(ctrl, tape["intent"][k], tape["target"][k])
            except (ValueError, RuntimeError) as exc:
                report.update(status="operational_abort", next_tick=k+1, exception=str(exc))
                break
            issues = toe.guard(env, step, motors, required, allowed)
            if k == 0 and not step.acquired.all():
                issues["capture"] = [toe.ReleaseReason(int(r)).name for r in step.trial_reason]
            record(k, (step.applied, step.endpoint, step.current), q, ctrl != raw, step, issues)
            if issues:
                report.update(status="guard_stop", failure=dict(tick=k+1, time_s=float(d.time),
                              phase=PHASES[tape["phase"][k]], issues=issues))
                break
            if k < rest:
                quiet = (np.maximum(pre_speed, toe.speed(d, motors)) <= toe.CALM).all() and not step.violation_s.any()
                calm = calm+1 if quiet else 0
                best = max(calm, best)

    a = {k: np.asarray([f[k] for f in frames]) for k in frames[0]}
    a["source_rows"] = np.asarray(packed_rows, float).reshape(-1, len(ROW_COLUMNS))
    a["source_row_columns"] = np.array(ROW_COLUMNS)
    a["epoch"] = np.array(EPOCHS)
    a["motor_joint_names"] = np.array(motors.names)
    a["root_displacement_m"] = a["qpos"][:, :3] - pose[:3]
    a["com_displacement_m"] = a["com_world_m"][:, -1] - a["com_world_m"][0, -1]
    return a, dict(report, steps=len(frames)-1, terminal_s=a["time"][-1], longest_clean_calm_s=best*dt,
                   final_settle_calm_s=calm*dt, settle_qualified=bool(len(frames) > rest and calm >= round(toe.WINDOW/dt)),
                   peak_root_motor_generalized_force=float(np.abs(a["root_motor_generalized_force"]).max()),
                   peak_applied_force=float(a["max_abs_applied_force"].max()),
                   clipped_ticks=int(a["ctrl_saturated"].any(axis=1).sum()),
                   peak_contact_moment_jacobian_error_Nm=float(np.abs(a["contact_ankle_moment_jacobian_residual_Nm"]).max()))


def snapshot(a, k):
    j = list(a["motor_joint_names"]).index("right_ankle_pitch")
    foot = (k, slice(None), 1)
    values = dict(time_s=a["time"][k], clean=a["clean"][k], epoch_time_s=a["epoch_time_s"][k],
                  rf_ankle_angle_deg=np.rad2deg(a["motor_angle_rad"][k, :, j]),
                  rf_motor_Nm=a["motor_torque_Nm"][k, :, j], rf_motor_power_W=a["motor_power_W"][k, :, j],
                  com_world_m=a["com_world_m"][k], both_feet_slip_mps=a["foot_slip_mps"][k],
                  hand_on_hold_N=a["hand_on_hold_N"][k], foot_support=a["foot_support"][k])
    for name in ("foot_toe_N", "foot_heel_N", "foot_normal_N", "foot_toe_fraction", "foot_loaded_count", "foot_heel_m",
                 "foot_nose_down_deg", "foot_gap_m", "foot_force_world_N", "foot_shear_N", "foot_peak_friction_fraction",
                 "contact_ankle_pitch_Nm", "contact_normal_ankle_pitch_Nm", "contact_moment_about_ankle_world_Nm"):
        values[name] = a[name][foot]
    return {name: np.asarray(v).tolist() for name, v in values.items()}


def compare(a, passive, case, dt):
    """Same absolute ticks as passive; score completed final dwell, not cherry-picked peaks."""
    rest = round(toe.REST_S / dt)
    n = min(len(a["time"]), len(passive["time"]))
    k = np.flatnonzero(a["clean"][rest+1:n] & passive["clean"][rest+1:n]) + rest+1
    if not len(k):
        return None
    np.testing.assert_array_equal(a["time"][:n], passive["time"][:n])
    for name in ("qpos", "qvel", "ctrl", "anchors", "eq_active", "clean"):
        np.testing.assert_array_equal(a[name][:rest+1], passive[name][:rest+1])
    j = list(a["motor_joint_names"]).index("right_ankle_pitch")
    post = slice(rest+1, k[-1]+1)
    c = (k, -1, 1)
    difference = {
        "heel_m": a["foot_heel_m"][c] - passive["foot_heel_m"][c],
        "toe_N": a["foot_toe_N"][c] - passive["foot_toe_N"][c],
        "ankle_plantarflexion_deg": np.rad2deg(passive["motor_angle_rad"][k, -1, j] - a["motor_angle_rad"][k, -1, j]),
        "contact_pitch_Nm": a["contact_ankle_pitch_Nm"][c] - passive["contact_ankle_pitch_Nm"][c],
        "plantarflexor_motor_Nm": passive["motor_torque_Nm"][k, -1, j] - a["motor_torque_Nm"][k, -1, j],
        "com_z_m": a["com_world_m"][k, -1, 2] - passive["com_world_m"][k, -1, 2],
    }
    events = {}
    for name, threshold in (("heel_m", .001), ("toe_N", 3.), ("ankle_plantarflexion_deg", 1.),
                            ("contact_pitch_Nm", -.2), ("com_z_m", .001)):
        hits = k[np.sign(threshold) * difference[name] >= abs(threshold)]
        events[name] = dict(threshold_above_passive=threshold,
                            first_clean_endpoint_s=float(a["time"][hits[0]]) if len(hits) else None)
    work = a["motor_work_J"][post, j]
    drift = np.linalg.norm(a["foot_toe_point_world_m"][post, :, 1] - a["foot_toe_point_world_m"][rest, -1, 1], axis=2)
    full = k[-1] == rest + round(POST_S/dt)
    tail = round(HOLD_S/dt)
    hold = {key: float(np.median(v[-tail:])) for key, v in difference.items()} if full else None
    med_com_rise = float(np.median(a["com_world_m"][k[-tail:], -1, 2]) - a["com_world_m"][rest, -1, 2]) if full else None
    med_heel_rise = float(np.median(a["foot_heel_m"][k[-tail:], -1, 1]) - a["foot_heel_m"][rest, -1, 1]) if full else None
    toe_fraction = float(a["foot_toe_fraction"][post, :, 1].min())
    heel_clearance = float(a["foot_heel_m"][post, :, 1].min())
    heel_N = float(a["foot_heel_N"][post, :, 1].max())
    passive_work = float(passive["motor_work_J"][post, j].sum())
    proof = (full and toe_fraction >= .95 and heel_clearance > 0 and heel_N == 0 and
             hold["heel_m"] >= .005 and med_heel_rise >= .003 and hold["toe_N"] >= 3. and
             hold["ankle_plantarflexion_deg"] >= 1. and work.sum() > max(0., passive_work))
    joints = np.array([list(a["motor_joint_names"]).index(n) for n in JOINTS])
    last = k[-1]
    return dict(settle_exactly_matched=True, clean_comparison_through_s=float(a["time"][k[-1]]),
                full_matched_horizon=bool(full), final_hold_median_deltas_vs_passive=hold,
                clean_delta_range_vs_passive={key: [float(v.min()), float(v.max())] for key, v in difference.items()},
                final_hold_median_com_rise_from_settle_m=med_com_rise,
                final_hold_median_heel_rise_from_settle_m=med_heel_rise, onset=events,
                peak_clean_slip_mps=float(a["foot_slip_mps"][post].max()), min_clean_rf_toe_fraction=toe_fraction,
                min_clean_rf_heel_clearance_m=heel_clearance, max_clean_rf_heel_N=heel_N,
                max_clean_rf_toe_landmark_drift_m=float(drift.max()),
                min_clean_rf_normal_N=float(a["foot_normal_N"][post, :, 1].min()),
                last_clean_joint_delta_from_settle_deg=dict(zip(JOINTS, np.rad2deg(
                    a["motor_angle_rad"][last, -1, joints] - a["motor_angle_rad"][rest, -1, joints]).tolist())),
                clean_motor_work_J_by_command_joint=dict(zip(JOINTS, a["motor_work_J"][post][:, joints].sum(axis=0).tolist())),
                rf_vertical_reaction_impulse_above_passive_Ns=float(dt * np.sum(
                    a["foot_force_world_N"][post, 0, 1, 2] - passive["foot_force_world_N"][post, 0, 1, 2])),
                rf_motor_work_J=dict(net=float(work.sum()), positive=float(np.maximum(work, 0.).sum()),
                                     negative=float(np.minimum(work, 0.).sum()),
                                     passive_same_ticks_net=passive_work),
                active_press_demonstrated=bool(case.mode != "passive" and proof),
                supported_elevation_demonstrated=bool(case.mode == "rise" and proof and
                                                     hold["com_z_m"] >= .010 and med_com_rise >= .010))


def write_case(path, cm, tape, a):
    path.mkdir()
    (path / "model.xml").write_text(cm.xml)
    np.savez_compressed(path / "unified-trace.npz", **a)
    n = len(a["time"])-1
    m = cm.native
    motors = toe.MotorMap.from_model(m)
    np.savez_compressed(path / "command-tape.npz", schema="c-active-toe-v1", model_sha256=cm.model_sha256,
                        dt_s=m.opt.timestep, initial_qpos=a["qpos"][0], initial_qvel=a["qvel"][0],
                        joint_names=a["motor_joint_names"], actuator_names=[m.actuator(i).name for i in range(m.nu)],
                        qpos_adr=motors.qadr, dof_adr=motors.vadr, kp=motors.kp, kd=motors.kd,
                        gear=motors.gear, ctrlrange=m.actuator_ctrlrange, hold_ids=cm.hold_ids, source=cm.source,
                        planned_control_time_s=np.arange(len(tape["phase"])) * m.opt.timestep,
                        executed_ctrl=a["ctrl"][1:], executed_clean=a["clean"][1:],
                        control_time_s=a["time"][:-1], endpoint_time_s=a["time"][1:], **tape)
    return dict(trace=f"{path.name}/unified-trace.npz", tape=f"{path.name}/command-tape.npz", model=f"{path.name}/model.xml",
                settle=snapshot(a, round(toe.REST_S/cm.native.opt.timestep)) if len(a["time"]) > round(toe.REST_S/cm.native.opt.timestep) else None,
                first_tick=snapshot(a, 1) if n else None, terminal=snapshot(a, -1),
                last_clean=snapshot(a, np.flatnonzero(a["clean"])[-1]) if a["clean"].any() else None)


def verify_replay(cm, path, expected):
    with np.load(path / "command-tape.npz", allow_pickle=False) as f:
        if f["model_sha256"].item() != cm.model_sha256 or f["initial_qvel"].any():
            raise ValueError("Tape does not match this model and its zero-velocity start")
        tape = {k: f[k] for k in TAPE_FIELDS}
        ctrl = f["executed_ctrl"]
        a, result = trial(cm, f["initial_qpos"], tape, replay_ctrl=ctrl)
        np.testing.assert_array_equal(a["clean"][1:], f["executed_clean"])
    for key, values in expected.items():
        np.testing.assert_array_equal(a[key], values, err_msg=key)
    return result["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new artifact directory (parent must exist)")
    parser.add_argument("--verify-replay", action="store_true", help="check every archived array with a fresh Native owner")
    parser.add_argument("--case", action="append", choices=CASES, help="repeatable subset; passive always runs")
    args = parser.parse_args()
    args.out.mkdir()
    cm, pose, ff, ik = pointed_setup()
    dt = float(cm.native.opt.timestep)
    report = dict(backend="MuJoCo Native CPU", mujoco=mj.__version__, layout=LAYOUT, variant=cm.variant.value,
                  shoe=cm.shoe, model_sha256=cm.model_sha256, dt_s=dt, pointed_ik=ik, phases=PHASES, epochs=EPOCHS,
                  source=dict(zip(("LH", "RH", "LF", "RF"), (cm.hold_ids[h] for h in cm.source))),
                  limits=dict(settle_s=toe.REST_S, calm_dwell_s=toe.WINDOW, post_s=POST_S, final_hold_s=HOLD_S,
                              slip_mps=toe.MAX_SLIP_SPEED, min_foot_support_N=MIN_FOOT_LOAD, toe_band_y_m=toe.TOE_Y_M),
                  cases={})
    passive = None
    for name, case in CASES.items():
        if name != "passive" and args.case and name not in args.case:
            continue
        tape = command_tape(cm, pose, ff, case)
        a, result = trial(cm, pose, tape)
        path = args.out / name
        result.update(write_case(path, cm, tape, a), mode=case.mode, ramp_s=case.ramp_s,
                      reference_offset_deg=dict(zip(JOINTS, case.deg)))
        if name == "passive":
            passive = a
        result["matched"] = compare(a, passive, case, dt)
        if args.verify_replay:
            replay_status = verify_replay(cm, path, a)
            if result["status"] in ("complete", "guard_stop") and replay_status != result["status"]:
                raise AssertionError(f"Replay status mismatch: {result['status']} vs {replay_status}")
            result["replay_status"] = replay_status
        report["cases"][name] = result
        # Keep each completed case report if a later run is interrupted.
        (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        match = result["matched"] or {}
        print(f"{name}: {result['status']} ({result['steps']} ticks), "
              f"press={match.get('active_press_demonstrated')}, rise={match.get('supported_elevation_demonstrated')}", flush=True)


if __name__ == "__main__":
    main()
