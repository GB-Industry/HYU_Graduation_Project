#!/usr/bin/env python3
"""Fixed-base C free-motion diagnostic on Native MuJoCo CPU. Not climbing."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from boulder_v1.runtime import IMPEDANCE_GAINS
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout


LAYOUT = "compact_anchor"
ROOT = "climber_root"
LANDMARKS = ("root", "pelvis", "chest", "COM", "LH", "RH", "LF", "RF")
REF_SPEED, REF_ACCEL, ACTUAL_SPEED = 1.35, 3.5, 1.65  # rad/s, rad/s^2, rad/s
ROM_TOL = 1e-6  # rad; no joint clamping


def diagnostic_xml(xml):
    tree = ET.fromstring(xml)
    tree.set("model", "c_free_motion_non_climbing")
    world = tree.find("worldbody")
    root = world.find(f"body[@name='{ROOT}']")
    root.remove(root.find("freejoint"))  # zero base DOFs, not a soft weld or a pose reset
    for node in list(world):
        if node is not root:
            world.remove(node)
    for name in ("contact", "equality"):
        tree.remove(tree.find(name))
    option = tree.find("option")
    option.set("gravity", "0 0 0")
    ET.SubElement(option, "flag", contact="disable")
    return ET.tostring(tree, encoding="unicode")


def schedule(names, start, rom, dt):
    def bilateral(**angles):
        # For the outward roll and twist targets, the right hinge has opposite sign.
        return {f"{side}_{name}": value * (-1 if side == "right" and name in
                ("shoulder_roll", "forearm_twist", "hip_roll", "hip_yaw") else 1)
                for side in ("left", "right") for name, value in angles.items()}

    def leg(side, other, sign):
        return {f"{side}_hip_pitch": 79, f"{side}_hip_roll": sign * 28,
                f"{side}_hip_yaw": sign * 35, f"{side}_knee": 103,
                f"{side}_ankle_pitch": 19, f"{other}_hip_pitch": -18, f"{other}_knee": 14}

    def twist(sign):
        return dict(waist_yaw=sign * 30, waist_pitch=24 if sign > 0 else -16,
                    waist_roll=sign * 19, left_hip_yaw=sign * 37, right_hip_yaw=sign * 37)

    neutral = bilateral(elbow=8, knee=8)
    open_arms = bilateral(shoulder_roll=22, elbow=22, hip_roll=7, knee=15)
    poses = (
        ("neutral_bend", neutral),
        ("bilateral_arm_raise", neutral | bilateral(shoulder_pitch=105, shoulder_roll=29,
                                                    elbow=34, forearm_twist=35)),
        ("bilateral_arm_spread_and_flex", neutral | bilateral(shoulder_pitch=-27, shoulder_roll=68,
                                                             elbow=113, wrist=18, forearm_twist=-37)),
        ("left_leg_lift", open_arms | leg("left", "right", 1)),
        ("right_leg_lift", open_arms | leg("right", "left", -1)),
        ("waist_and_hip_turn_positive", open_arms | twist(1)),
        ("waist_and_hip_turn_negative", open_arms | twist(-1)),
        ("return_to_neutral_bend", neutral),
    )
    phases, ids = [], [-1]
    targets, rates, accels = [start], [np.zeros_like(start)], [np.zeros_like(start)]
    for phase, angles in poses:
        if not angles.keys() <= set(names):
            raise ValueError(f"Unknown hinge in {phase}: {angles.keys() - set(names)}")
        goal = np.deg2rad([angles.get(name, 0.) for name in names])
        if np.any((goal < rom[:, 0]) | (goal > rom[:, 1])):
            raise ValueError(f"Reference outside compiled ROM: {phase}")
        origin = targets[-1][-1] if phases else start
        delta = goal - origin
        # Quintic blend: peak derivative 15/8, peak second derivative 10/sqrt(3).
        span = np.abs(delta).max()
        duration = max(.6, 1.875 * span / REF_SPEED, np.sqrt(10 / np.sqrt(3) * span / REF_ACCEL))
        steps, dwell = int(np.ceil(duration / dt)), round(.26 / dt)
        u = np.arange(1, steps + 1, dtype=float) / steps
        blend = u**3 * (10 + u * (-15 + 6 * u))
        rate = 30 * u**2 * (1 - u)**2 / (steps * dt)
        accel = 60 * u * (1 - u) * (1 - 2 * u) / (steps * dt)**2
        start_row = len(ids) - 1
        ids.extend([len(phases)] * (steps + dwell))
        phases.append(dict(name=phase, start_row=start_row, ramp_end_row=start_row + steps,
                           end_row=len(ids) - 1, goal_deg=angles))
        targets.append(np.vstack((origin + blend[:, None] * delta, np.tile(goal, (dwell, 1)))))
        rates.append(np.vstack((rate[:, None] * delta, np.zeros((dwell, len(names))))))
        accels.append(np.vstack((accel[:, None] * delta, np.zeros((dwell, len(names))))))
    return phases, np.vstack(targets), np.vstack(rates), np.vstack(accels), np.asarray(ids)


def run():
    baseline = build_contact_model(make_unified_layout(LAYOUT), Variant.DIRECTIONAL)
    b = baseline.native
    xml = diagnostic_xml(baseline.xml)
    m = mj.MjModel.from_xml_string(xml)
    d, scratch = mj.MjData(m), mj.MjData(b)
    j = m.actuator_trnid[:, 0]
    names = tuple(m.joint(i).name for i in j)
    bj = np.array([b.joint(name).id for name in names])
    qadr, vadr = m.jnt_qposadr[j], m.jnt_dofadr[j]
    bqadr = b.jnt_qposadr[bj]
    dt, rom, gear = m.opt.timestep, m.jnt_range[j], m.actuator_gear[:, 0]
    root = m.body(ROOT).id
    if (m.nu != 27 or m.nq != m.nu or m.nv != m.nu or len(set(names)) != m.nu
            or m.body_weldid[root] != 0 or m.neq or m.opt.gravity.any()
            or not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT
            or not np.all(m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE)
            or not m.jnt_limited[j].all() or not m.actuator_ctrllimited.all()
            or not np.array_equal(b.actuator_trnid[:, 0], bj)):
        raise ValueError("Expected a fixed base with 27 independent limited C hinge motors")

    # Compare compiled quantities, not just the edited XML.
    bb = [b.body(m.body(i).name).id for i in range(1, m.nbody)]
    bg = [b.geom(m.geom(i).name).id for i in range(m.ngeom)]
    bs = [b.site(m.site(i).name).id for i in range(m.nsite)]
    for our_ids, baseline_ids, fields in (
        (slice(1, None), bb, "body_pos body_quat body_mass body_ipos body_iquat body_inertia"),
        (slice(None), bg, "geom_pos geom_quat geom_type geom_size"),
        (slice(None), bs, "site_pos site_quat"),
        (j, bj, "jnt_pos jnt_axis jnt_range jnt_stiffness"),
        (vadr, b.jnt_dofadr[bj], "dof_damping dof_armature dof_frictionloss"),
        (slice(None), slice(None), "actuator_trntype actuator_gear actuator_ctrlrange actuator_gaintype "
         "actuator_gainprm actuator_biastype actuator_biasprm actuator_dyntype actuator_forcelimited "
         "actuator_forcerange"),
    ):
        for field in fields.split():
            if not np.array_equal(getattr(m, field)[our_ids], getattr(b, field)[baseline_ids]):
                raise ValueError(f"Unexpected compiled C model change: {field}")
    if dt != b.opt.timestep or m.opt.integrator != b.opt.integrator:
        raise ValueError("Unexpected change to baseline integration settings")

    eff = [m.site(b.site(i).name).id for i in baseline.limb_sites]
    body_ids = [root, m.body("pelvis").id, m.body("chest").id]
    b_climber = b.body_rootid[b.geom_bodyid] == b.body(ROOT).id
    kp, kd = np.array([IMPEDANCE_GAINS.get(n.removeprefix("left_").removeprefix("right_")
                                          .split("_")[0], (18., 1.5)) for n in names]).T
    phases, ref, rate, accel, phase_id = schedule(names, d.qpos[qadr].copy(), rom, dt)
    n = len(ref)
    torque_bounds = gear[:, None] * m.actuator_ctrlrange
    time = np.empty(n)
    qpos, qvel = np.empty((n, m.nq)), np.empty((n, m.nv))
    points = np.empty((n, len(LANDMARKS), 3))
    root_quat = np.empty((n, 4))
    ctrl, torque = np.zeros_like(ref), np.zeros_like(ref)
    saturated = np.zeros_like(ref, dtype=bool)
    overlap = np.zeros(n, dtype=int)
    depth = np.zeros(n)
    overlap_pairs = set()

    for i in range(n):
        if i:
            raw = (kp * (ref[i] - d.qpos[qadr]) + kd * (rate[i] - d.qvel[vadr])) / gear
            d.ctrl[:] = ctrl[i] = np.clip(raw, *m.actuator_ctrlrange.T)
            saturated[i] = raw != ctrl[i]
            mj.mj_step(m, d)
            torque[i] = d.qfrc_actuator[vadr]  # solve for the interval ending here
        if (not np.isclose(d.time, i * dt, rtol=0, atol=1e-9) or d.ncon
                or d.qfrc_applied.any() or d.xfrc_applied.any()):
            raise RuntimeError(f"Clock, contact, or external-force invariant failed at tick {i}")
        time[i], qpos[i], qvel[i] = d.time, d.qpos, d.qvel
        # Refresh spatial quantities at the integrated endpoint. This does not step.
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        points[i, :3] = d.xpos[body_ids]
        points[i, 3] = d.subtree_com[root]
        points[i, 4:] = d.site_xpos[eff]
        root_quat[i] = d.xquat[root]

        # Shadow collision check only. The baseline's free base stays at its default pose;
        # wall/floor/hold pairs are ignored. No forces or state feed back to the probe.
        scratch.qpos[bqadr] = d.qpos[qadr]
        mj.mj_fwdPosition(b, scratch)
        for c in scratch.contact:
            if b_climber[c.geom1] and b_climber[c.geom2] and c.dist < 0:
                overlap[i] += 1
                depth[i] = max(depth[i], -c.dist)
                overlap_pairs.add(tuple(sorted((b.geom(c.geom1).name, b.geom(c.geom2).name))))

    joint_q, joint_v = qpos[:, qadr], qvel[:, vadr]
    error = joint_q - ref
    outside = np.maximum(0, np.maximum(rom[:, 0] - joint_q, joint_q - rom[:, 1]))
    excursion = points - points[0]
    for array in (qpos, qvel, points, root_quat, torque):
        if not np.isfinite(array).all():
            raise RuntimeError("Nonfinite endpoint or actuator measurement")
    checks = dict(fixed_root_and_pelvis=bool(not excursion[:, :2].any() and np.all(root_quat == root_quat[0])),
                  reference_rate=bool(np.abs(rate).max() <= REF_SPEED + 1e-10),
                  reference_acceleration=bool(np.abs(accel).max() <= REF_ACCEL + 1e-10),
                  actual_speed=bool(np.abs(joint_v).max() <= ACTUAL_SPEED),
                  actual_rom=bool(outside.max() <= ROM_TOL),
                  applied_torque=bool(np.all((torque >= torque_bounds[:, 0] - 1e-10) &
                                             (torque <= torque_bounds[:, 1] + 1e-10))
                                      and np.allclose(torque, ctrl * gear, rtol=0, atol=1e-10)))

    for segment in phases:
        start, end = segment["start_row"], segment["end_row"]
        segment.update(start_s=time[start], ramp_end_s=time[segment["ramp_end_row"]], end_s=time[end],
                       peak_site_excursion_m=dict(zip(LANDMARKS[4:], np.linalg.norm(
                           points[start:end + 1, 4:] - points[start, 4:], axis=2).max(axis=0))),
                       worst_final_tracking_error_deg=float(np.rad2deg(np.abs(error[end]).max())))

    arrays = dict(time=time, qpos=qpos, qvel=qvel, anchors=np.empty((n, m.neq, 11)),
                  eq_active=np.empty((n, m.neq), dtype=bool), phase_id=phase_id, joint_names=np.asarray(names),
                  joint_qpos_adr=qadr, joint_qvel_adr=vadr, joint_angle_rad=joint_q, joint_velocity_rad_s=joint_v,
                  joint_ref_rad=ref, joint_ref_rate_rad_s=rate, joint_ref_accel_rad_s2=accel,
                  joint_error_rad=error, joint_rom_rad=rom,
                  joint_rom_excess_rad=outside, reference_speed_limit_rad_s=REF_SPEED,
                  reference_acceleration_limit_rad_s2=REF_ACCEL, actual_speed_limit_rad_s=ACTUAL_SPEED,
                  ctrl=ctrl, torque_Nm=torque, torque_bounds_Nm=torque_bounds, ctrl_saturated=saturated,
                  landmark_names=np.asarray(LANDMARKS), landmark_world_m=points, root_quat_wxyz=root_quat,
                  root_displacement_m=excursion[:, 0], pelvis_displacement_m=excursion[:, 1],
                  com_displacement_m=excursion[:, 3], self_overlap_count=overlap, self_overlap_depth_m=depth)
    joints = {}
    for k, name in enumerate(names):
        q, e, v = joint_q[:, k], error[:, k], joint_v[:, k]
        joints[name] = dict(actual_min_max_deg=np.rad2deg([q.min(), q.max()]).tolist(),
                            actual_span_deg=float(np.rad2deg(np.ptp(q))),
                            cumulative_abs_travel_deg=float(np.rad2deg(np.abs(np.diff(q)).sum())),
                            compiled_rom_deg=np.rad2deg(rom[k]).tolist(), max_rom_excess_rad=outside[:, k].max(),
                            peak_speed_rad_s=np.abs(v).max(), peak_ref_speed_rad_s=np.abs(rate[:, k]).max(),
                            rms_tracking_error_deg=float(np.rad2deg(np.sqrt(np.mean(e**2)))),
                            peak_tracking_error_deg=float(np.rad2deg(np.abs(e).max())),
                            peak_abs_applied_torque_Nm=np.abs(torque[:, k]).max(),
                            torque_bounds_Nm=torque_bounds[k].tolist(), saturation_intervals=int(saturated[:, k].sum()))
    landmarks = {name: dict(initial_world_m=points[0, k].tolist(),
                            peak_excursion_m=np.linalg.norm(excursion[:, k], axis=1).max(),
                            axis_span_m=np.ptp(points[:, k], axis=0).tolist()) for k, name in enumerate(LANDMARKS)}
    report = dict(schema="c_free_motion_v1", classification="fixed-base motor diagnostic; not climbing",
                  climbing_qualified=False, backend="Native MuJoCo CPU", mujoco=mj.__version__,
                  baseline_variant=baseline.variant.value, baseline_layout=LAYOUT,
                  baseline_xml_sha256=baseline.model_sha256, diagnostic_xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
                  compiled_rig_and_motor_checks_passed=True, physics_dt_s=dt, sample_count=n,
                  initial_time_s=time[0], final_time_s=time[-1], checks=checks,
                  isolation=dict(base="free joint removed; rigidly fixed at the baseline world pose",
                                 gravity_m_s2=m.opt.gravity.tolist(), contact="disabled, including self-contact",
                                 removed="wall, floor, holds and grip equalities", applied_external_forces=False),
                  limits=dict(reference_speed_rad_s=REF_SPEED, reference_acceleration_rad_s2=REF_ACCEL,
                              actual_speed_guard_rad_s=ACTUAL_SPEED, actual_rom_tolerance_rad=ROM_TOL,
                              velocity_note="Actual qvel is measured against a diagnostic guard, not clipped or actuator-limited."),
                  observed=dict(peak_reference_speed_rad_s=np.abs(rate).max(),
                                peak_reference_acceleration_rad_s2=np.abs(accel).max(),
                                peak_joint_speed_rad_s=np.abs(joint_v).max(), peak_rom_excess_rad=outside.max(),
                                peak_tracking_error_deg=float(np.rad2deg(np.abs(error).max())),
                                peak_abs_applied_torque_Nm=np.abs(torque).max(),
                                saturated_motor_intervals=int(saturated.sum())),
                  controller="Quintic hinge reference plus rate-feedback PD into original capped torque motors.",
                  trace_convention="Row 0 is qpos0; every later row is an mj_step endpoint. Ctrl/torque/ref in row i "
                                   "were used for the interval ending at i. Spatial fields are refreshed at that endpoint.",
                  collision_caveat=dict(scope="Sampled negative-distance self contacts in a scratch C baseline, with "
                                              "its usual collider proxies and filters. Wall/floor/hold contacts ignored. "
                                              "Overlaps do not constrain the live probe. Not a clearance guarantee.",
                                        endpoint_rows_with_overlap=int(np.count_nonzero(overlap)),
                                        peak_sampled_penetration_m=depth.max(), collider_pairs=sorted(overlap_pairs)),
                  landmarks=landmarks, joints=joints, phases=phases)
    return xml, arrays, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/c-motion-free"),
                        help="new output directory, never overwritten (default: %(default)s)")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"output already exists: {args.out}")
    xml, arrays, report = run()
    args.out.mkdir()
    (args.out / "model.xml").write_text(xml, encoding="utf-8")
    np.savez_compressed(args.out / "unified-trace.npz", **arrays)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    failed = [name for name, passed in report["checks"].items() if not passed]
    print(f"{args.out}: {report['sample_count']} endpoints, {report['final_time_s']:.3f} s; not climbing")
    if failed:
        raise SystemExit(f"Failed diagnostic checks: {', '.join(failed)} (see report.json)")


if __name__ == "__main__":
    main()
