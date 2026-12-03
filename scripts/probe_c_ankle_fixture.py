#!/usr/bin/env python3
"""Native CPU: C right-ankle heel raise on an externally guided deadweight."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

os.environ["MUJOCO_GL"] = "osmesa" if "--render" in sys.argv else "disable"
os.environ.setdefault("LP_NUM_THREADS", "2")

import mujoco as mj
import numpy as np

from boulder_v1.support import MAX_SLIP_SPEED, MIN_NORMAL_ALIGNMENT
from boulder_v1.toe_shoe import toe_shoe_xml
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout


DT = .002
SCORE, MOVE, END, DWELL = 1., 1.5, 6.6, .5
START_ANGLE, END_ANGLE = np.radians([-5., -15.])
JOINT, MOTOR = "right_ankle_pitch", "act_right_ankle_pitch"
FOOT, BOX, SHOE = "right_foot", "right_foot_geom", "right_toe_shoe_geom"
HEEL_Y, TOE_Y = -.057, .057  # In retained anatomical box frame.
TREAD_Y = .100
GATES = dict(load_relative_error=.10, toe_fraction=.95, heel_clearance_m=.010,
             slip_mps=MAX_SLIP_SPEED, alignment=MIN_NORMAL_ALIGNMENT, penetration_m=.001,
             calm_slider_mps=.002, calm_hinge_radps=.025, tracking_deg=2.,
             raise_ankle_deg=7., raise_heel_m=.018, raise_slider_m=.010,
             max_hold_slider_m=.001, max_hold_heel_m=.002, max_hold_angle_deg=.5)


@dataclass(frozen=True)
class Case:
    label: str
    load_N: float = 0.  # Combined payload + shoe weight, not imposed contact force.
    ramp_s: float = 0.  # Zero is a matched hold, not an instantaneous raise.


CASES = (Case("250-hold", 250.), Case("250-raise", 250., 4.),
         Case("400-hold", 400.), Case("400-raise", 400., 4.),
         Case("unloaded-tracking", 0., 4.), Case("400-fast-contrast", 400., .5))


def text(values):
    return " ".join(format(float(v), ".17g") for v in values)


def make_fixture(cm, source, tree, case):
    """Copy the compiled foot inertia and C hinge/motor; only the carrier and tread are new."""
    root = ET.Element("mujoco", model=f"C ankle fixture {case.label}")
    root.extend(deepcopy(tree.find(k)) for k in ("compiler", "option", "default"))
    ET.SubElement(ET.SubElement(root, "visual"), "global", offwidth="640", offheight="480")
    cfoot = tree.find(f"./worldbody//body[@name='{FOOT}']")
    mesh_geom = deepcopy(cfoot.find(f"geom[@name='{SHOE}']"))
    mesh_geom.set("rgba", ".12 .48 .7 1")
    ET.SubElement(root, "asset").append(deepcopy(tree.find(f"./asset/mesh[@name='{mesh_geom.get('mesh')}']")))
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -.25 .5", dir="0 .4 -1", directional="true")

    def marker(parent, **attrs):
        ET.SubElement(parent, "geom", contype="0", conaffinity="0", mass="0", **attrs)

    carrier = ET.SubElement(world, "body", name="carrier", pos="0 0 .12")
    inertia = source.body(FOOT)
    gravity = -source.opt.gravity[2]
    if case.load_N:
        ET.SubElement(carrier, "joint", name="vertical_guide", type="slide", axis="0 0 1",
                      limited="false", damping="0", armature="0", frictionloss="0")
        ET.SubElement(carrier, "inertial", pos="0 0 .115", mass=text([case.load_N / gravity - inertia.mass[0]]),
                      diaginertia=".044 .044 .026")
        ET.SubElement(world, "geom", name="tread", type="box", size=".018 .027 .014",
                      pos=f"0 {TREAD_Y} -.014", rgba=".88 .44 .12 1", contype="0", conaffinity="0")
        marker(world, type="capsule", fromto="-.036 0 .005 -.036 0 .31", size=".003", rgba=".42 .45 .48 1")
    marker(carrier, type="capsule", fromto="0 0 0 0 0 .114", size=".009", rgba=".65 .69 .73 1")
    marker(carrier, type="box", pos="0 0 .115", size=".027 .025 .03", rgba=".34 .37 .41 1")
    body = ET.SubElement(carrier, "body", name=FOOT)
    ET.SubElement(body, "inertial", pos=text(inertia.ipos), quat=text(inertia.iquat),
                  mass=text(inertia.mass), diaginertia=text(inertia.inertia))
    body.extend((deepcopy(cfoot.find(f"joint[@name='{JOINT}']")),
                 deepcopy(cfoot.find(f"geom[@name='{BOX}']")), mesh_geom))
    ET.SubElement(root, "actuator").append(deepcopy(tree.find(f"./actuator/motor[@name='{MOTOR}']")))
    source_hold = f"geom_{cm.hold_ids[cm.source[3]]}"
    if case.load_N:
        pair = next(p for p in tree.findall("./contact/pair")
                    if {p.get("geom1"), p.get("geom2")} == {SHOE, source_hold})
        ET.SubElement(root, "contact").append(ET.Element("pair", {
            k: "tread" if v == source_hold else v for k, v in pair.attrib.items()}))
    xml = ET.tostring(root, encoding="unicode")
    m = mj.MjModel.from_xml_string(xml)
    assert m.opt.timestep == DT and m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
    assert m.nq == m.nv == (2 if case.load_N else 1) and m.nu == 1 and m.neq == m.nmocap == 0
    assert m.npair == bool(case.load_N) and not (m.geom(BOX).contype[0] or m.geom(BOX).conaffinity[0])
    assert m.geom(SHOE).type[0] == mj.mjtGeom.mjGEOM_MESH
    if case.load_N:
        p = np.flatnonzero(((source.pair_geom1 == source.geom(SHOE).id) &
                            (source.pair_geom2 == source.geom(source_hold).id)) |
                           ((source.pair_geom2 == source.geom(SHOE).id) &
                            (source.pair_geom1 == source.geom(source_hold).id))).item()
        for attr in ("dim", "friction", "solref", "solreffriction", "solimp", "margin", "gap"):
            np.testing.assert_array_equal(getattr(m, f"pair_{attr}")[0], getattr(source, f"pair_{attr}")[p])
    for attr in ("mass", "inertia", "ipos", "iquat"):
        np.testing.assert_array_equal(getattr(m.body(FOOT), attr), getattr(inertia, attr))
    for view, name, attrs in (("joint", JOINT, ("type", "axis", "pos", "range", "limited")),
                              ("actuator", MOTOR, ("gear", "ctrlrange", "ctrllimited", "gaintype", "biastype"))):
        for attr in attrs:
            np.testing.assert_array_equal(getattr(getattr(m, view)(name), attr),
                                          getattr(getattr(source, view)(name), attr))
    for attr in ("dof_armature", "dof_damping", "dof_frictionloss"):
        np.testing.assert_array_equal(getattr(m, attr)[-1], getattr(source, attr)[source.joint(JOINT).dofadr[0]])
    return m, xml


# Flat contact table. row_offsets[epoch, tick:tick+2] indexes rows for one solve.
ROW = dict(point_world_m=3, point_box_m=3, normal_on_shoe=3, force_on_shoe_N=3,
           couple_on_shoe_Nm=3, relative_velocity_mps=3, signed_gap_m=1, normal_N=1, slip_mps=1)
EPOCHS = ("applied", "endpoint")  # No equality lifecycle; current == endpoint.


def measure(m, d, t, qvel, ids, rear):
    foot, carrier, box, shoe, tread, jid = ids
    ankle = d.xanchor[jid].copy()
    axis = d.xaxis[jid]
    origin = d.geom_xpos[box]
    rot = d.geom_xmat[box].reshape(3, 3)
    force, moment, moment_tread = np.zeros((3, 3))
    power = tangent_power = normal_N = toe_N = heel_N = slip = 0.
    alignment = 1.
    min_gap = max_gap = 0.
    rows = []
    jp, jr, other = np.empty((3, 3, m.nv))
    wrench = np.empty(6)
    for i, c in enumerate(d.contact):
        if c.efc_address < 0:
            continue
        if c.efc_address >= d.nefc or d.efc_id[c.efc_address] != i:
            raise RuntimeError(f"Invalid contact constraint index at t={t}: {i}")
        mj.mj_contactForce(m, d, i, wrench)
        if wrench[0] <= 0.:
            continue
        if {c.geom1, c.geom2} != {shoe, tread}:
            raise RuntimeError(f"Unexpected positive-load pair at t={t}: {c.geom1}, {c.geom2}")
        frame = c.frame.reshape(3, 3)
        sign = 1 if c.geom2 == shoe else -1
        f, couple = sign * (wrench.reshape(2, 3) @ frame)
        n = sign * frame[0]
        mj.mj_jac(m, d, jp, jr, c.pos, foot)
        mj.mj_jac(m, d, other, None, c.pos, m.geom_bodyid[tread])
        v = (jp - other) @ qvel
        tangent_v = v - n * (v @ n)
        speed = np.linalg.norm(tangent_v)
        local = (c.pos - origin) @ rot
        force += f
        moment += np.cross(c.pos - ankle, f) + couple
        moment_tread += np.cross(c.pos - [0., TREAD_Y, 0.], f) + couple
        power += f @ v + couple @ (jr @ qvel)  # The other body is the fixed world.
        tangent_power += f @ tangent_v
        normal_N += wrench[0]
        toe_N += wrench[0] * (local[1] >= TOE_Y)
        heel_N += wrench[0] * (local[1] <= HEEL_Y)
        slip = max(slip, speed)
        alignment = min(alignment, n[2], n @ rot[:, 2])
        min_gap, max_gap = min(min_gap, c.dist), max(max_gap, c.dist)
        rows.append(np.r_[c.pos, local, n, f, couple, v, c.dist, wrench[0], speed])

    torque = d.qfrc_actuator[-1]
    mass = m.body_mass[carrier]
    weight = -(mass + m.body_mass[foot]) * m.opt.gravity[2]
    payload_vz = qvel[0] if m.nv == 2 else 0.
    payload_net = mass * d.qacc[0] if m.nv == 2 else 0.
    payload_force = payload_net - mass * m.opt.gravity[2] if m.nv == 2 else 0.
    # Reconstruct the ideal guide's external reaction on the two-body stack.
    # In the guide's allowed directions (Z translation only) it does no work.
    mj.mj_jac(m, d, jp, jr, d.xipos[foot], foot)
    jrdot = np.empty_like(jr)
    mj.mj_jacDot(m, d, other, jrdot, d.xipos[foot], foot)
    foot_net = m.body_mass[foot] * (jp @ d.qacc + other @ qvel)
    force_balance = foot_net + [0., 0., payload_net + weight] - force
    inertia_frame = d.ximat[foot].reshape(3, 3)
    inertia_world = (inertia_frame * m.body_inertia[foot]) @ inertia_frame.T
    omega = jr @ qvel
    spin_rate = inertia_world @ (jr @ d.qacc + jrdot @ qvel) + np.cross(omega, inertia_world @ omega)
    guide_moment = (np.cross(d.xipos[foot] - ankle, foot_net - m.body_mass[foot] * m.opt.gravity)
                    + spin_rate - moment)
    contact_generalized = np.array([force[2], moment @ axis])[-m.nv:]
    sample = dict(ankle_world_m=ankle, heel_z_m=(rear @ rot.T + origin)[:, 2].min(),
                  normal_N=normal_N, toe_N=toe_N, heel_N=heel_N, slip_mps=slip, alignment=alignment,
                  min_gap_m=min_gap, max_gap_m=max_gap, force_world_N=force, moment_about_ankle_Nm=moment,
                  moment_about_tread_top_Nm=moment_tread, contact_pitch_Nm=moment @ axis,
                  contact_generalized_residual=d.qfrc_constraint.copy() - contact_generalized,
                  contact_power_W=power, tangent_contact_power_W=tangent_power, torque_Nm=torque,
                  motor_power_W=torque * qvel[-1], passive_power_W=d.qfrc_passive @ qvel,
                  payload_force_from_ankle_N=payload_force, payload_power_W=payload_force * payload_vz,
                  payload_net_force_N=payload_net, payload_momentum_kg_mps=mass * payload_vz if m.nv == 2 else 0.,
                  carrier_reaction_force_N=force_balance,
                  carrier_reaction_moment_about_ankle_Nm=guide_moment,
                  stack_net_vertical_N=force[2] - weight if m.nv == 2 else force[2] - weight + force_balance[2])
    if not all(np.isfinite(value).all() for value in sample.values()) or not np.isfinite(rows).all():
        raise RuntimeError(f"Nonfinite solved measurement at t={t}")
    return sample, rows


def simulate(m, case):
    d, scratch = mj.MjData(m), mj.MjData(m)
    foot, carrier = m.body(FOOT).id, m.body("carrier").id
    box, shoe, jid = m.geom(BOX).id, m.geom(SHOE).id, m.joint(JOINT).id
    tread = m.geom("tread").id if case.load_N else -1
    ids = foot, carrier, box, shoe, tread, jid
    # Decode the compiled mesh into the anatomical frame, not the compiler's mesh axes.
    mj.mj_kinematics(m, d)
    mesh = m.mesh(m.geom_dataid[shoe])
    verts = m.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
    verts = ((verts @ d.geom_xmat[shoe].reshape(3, 3).T + d.geom_xpos[shoe] - d.geom_xpos[box])
             @ d.geom_xmat[box].reshape(3, 3))
    rear = verts[verts[:, 1] <= HEEL_Y]
    d.qpos[-1] = START_ANGLE
    if case.load_N:
        mj.mj_kinematics(m, d)
        # Exactly one geometric initialization, from rest, with the bottom of the toe at tread height.
        d.qpos[0] = -(verts @ d.geom_xmat[box].reshape(3, 3).T + d.geom_xpos[box])[:, 2].min()
    motor = m.actuator(MOTOR)
    gear, ctrlrange = motor.gear[0], motor.ctrlrange
    mass = m.body_mass[carrier] if case.load_N else 0.
    g = -m.opt.gravity[2]
    toe_yz = m.geom_pos[box, 1:] + [.060, -.018]
    low, high = m.joint(JOINT).range
    states, data, rows_by_epoch = [], [[], []], [[], []]
    stop = None
    for tick in range(round(END / DT)):
        t = tick * DT
        u = np.clip((t - MOVE) / case.ramp_s, 0., 1.) if case.ramp_s else 0.
        ref = START_ANGLE + (END_ANGLE - START_ANGLE) * u**3 * (10. - 15. * u + 6. * u**2)
        rate = (END_ANGLE - START_ANGLE) * 30. * u**2 * (1. - u)**2 / case.ramp_s if case.ramp_s else 0.
        qpos, qvel = d.qpos.copy(), d.qvel.copy()
        # Feedforward from an approximate toe bevel-break lever and foot weight, not a force servo.
        sin, cos = np.sin(qpos[-1]), np.cos(qpos[-1])
        lever = np.array([cos, -sin])
        ff = g * m.body_mass[foot] * (lever @ m.body_ipos[foot, 1:]) - case.load_N * (lever @ toe_yz)
        requested = ff + 400. * (ref - qpos[-1]) + 10. * (rate - qvel[-1])
        d.ctrl[0] = np.clip(requested / gear, *ctrlrange)
        try:
            assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
            mj.mj_step(m, d)
            if any(d.warning.number) or not np.isfinite(np.r_[d.qpos, d.qvel]).all():
                raise RuntimeError(f"Physics warning or invalid state: warnings={d.warning.number.tolist()}")
            if abs(d.time - (t + DT)) > 1e-10:
                raise RuntimeError(f"Unexpected integration time: {d.time}")
            applied, ar = measure(m, d, t, qvel, ids, rear)
            # Leave integration/warmstart unmodified by the diagnostic endpoint solve.
            mj.mj_copyData(scratch, m, d)
            mj.mj_forward(m, scratch)
            if any(scratch.warning.number):
                raise RuntimeError(f"Endpoint solve warning: {scratch.warning.number.tolist()}")
            endpoint, er = measure(m, scratch, t + DT, scratch.qvel, ids, rear)
        except RuntimeError as exc:
            stop = dict(tick=tick + 1, interval_start_s=t, reason=str(exc))
            break
        states.append(dict(time_s=t, endpoint_time_s=t + DT, qpos=qpos, qvel=qvel, endpoint_qpos=d.qpos.copy(),
                           endpoint_qvel=d.qvel.copy(), ctrl=float(d.ctrl[0]), ref_rad=ref,
                           requested_torque_Nm=requested))
        for k, (sample, rows) in enumerate(((applied, ar), (endpoint, er))):
            data[k].append(sample)
            rows_by_epoch[k].append(rows)
        travel = abs(d.qpos[0] - states[0]["qpos"][0]) if case.load_N else 0.
        if travel > .075 or not low <= d.qpos[-1] <= high:
            stop = dict(tick=tick + 1, interval_start_s=t, reason="Slider envelope or C ankle ROM exceeded")
            break
    if not states:
        return {}, stop
    arrays = {k: np.asarray([s[k] for s in states]) for k in states[0]}
    arrays.update({k: np.asarray([[s[k] for s in epoch] for epoch in data]) for k in data[0][0]})
    offsets = [0]
    flat_rows = []
    for k, epoch in enumerate(rows_by_epoch):
        for rs in epoch:
            flat_rows.extend(rs)
            offsets.append(len(flat_rows))
        if k == 0:
            offsets.append(len(flat_rows))
    arrays.update(row_offsets=np.asarray(offsets).reshape(2, -1),
                  row_values=np.asarray(flat_rows).reshape(-1, sum(ROW.values())),
                  payload_mass_kg=np.asarray(mass), gravity_mps2=np.asarray(g))
    return arrays, stop


def summarize(a, case, stop):
    if not a:
        return dict(passed=False, operational_stop=stop)
    t = a["time_s"]
    start = round(MOVE / DT)
    scored = t >= SCORE
    active = t >= MOVE
    calm_time = (t < MOVE) | (t >= END - DWELL - 1e-12)
    finish = t >= END - DWELL - 1e-12
    angle = np.degrees(np.stack((a["qpos"][:, -1], a["endpoint_qpos"][:, -1])))
    rates = np.abs(np.stack((a["qvel"], a["endpoint_qvel"])))
    g = GATES
    tracking = np.abs(angle - np.degrees(a["ref_rad"]))
    checks = dict(ankle_calm=~calm_time | (rates[..., -1] <= g["calm_hinge_radps"]),
                  dwell_tracking=~calm_time | (tracking <= g["tracking_deg"]),
                  contact_wrench_balance=np.max(np.abs(a["contact_generalized_residual"]), axis=-1) < 1e-6)
    if case.load_N:
        checks.update(slip=a["slip_mps"] <= g["slip_mps"],
                      normal_load=np.abs(a["normal_N"] - case.load_N) <= g["load_relative_error"] * case.load_N,
                      vertical_load=np.abs(a["force_world_N"][..., 2] - case.load_N) <= g["load_relative_error"] * case.load_N,
                      toe_only=(a["toe_N"] >= g["toe_fraction"] * a["normal_N"]) & (a["heel_N"] == 0.),
                      heel_clearance=a["heel_z_m"] >= g["heel_clearance_m"],
                      contact_alignment=a["alignment"] >= g["alignment"],
                      contact_depth=(a["min_gap_m"] > -g["penetration_m"]) & (a["max_gap_m"] <= 0.),
                      slider_calm=~calm_time | (rates[..., 0] <= g["calm_slider_mps"]),
                      vertical_force_balance=np.abs(a["carrier_reaction_force_N"][..., 2]) < 1e-6)
    else:
        checks.update(no_load=a["normal_N"] == 0., tracking=tracking <= g["tracking_deg"])

    failures = {}
    for name, valid in checks.items():
        bad = scored & ~valid
        if bad.any():
            tick = np.flatnonzero(bad.any(axis=0))[0]
            failures[name] = dict(intervals=int(bad.any(axis=0).sum()), first_tick=int(tick + 1),
                                  first_interval_s=t[tick], endpoint_s=a["endpoint_time_s"][tick],
                                  epochs=[e for e, b in zip(EPOCHS, bad[:, tick]) if b],
                                  slip_mmps_at_first=(1e3 * a["slip_mps"][:, tick]).tolist(),
                                  normal_N_at_first=a["normal_N"][:, tick].tolist(),
                                  torque_Nm_at_first=a["torque_Nm"][:, tick].tolist())
    complete = len(t) == round(END / DT) and stop is None
    if not complete or not finish.any() or not active.any():
        return dict(passed=False, operational_stop=stop, failed_checks=failures, intervals=len(t))

    def span(x):
        x = x[:, scored]
        return [float(x.min()), float(x.max())]

    slider = a["ankle_world_m"][..., 2]
    raised = angle[0, start] - angle[:, finish]
    lifted_heel = a["heel_z_m"][:, finish] - a["heel_z_m"][0, start]
    lifted_slider = slider[:, finish] - slider[0, start]
    delta_z = slider[1, -1] - slider[0, start]
    mass, gravity = float(a["payload_mass_kg"]), float(a["gravity_mps2"])

    def integral(key, subset=active, positive=False):
        value = a[key][0, subset]
        return float(DT * (np.maximum(value, 0.).sum() if positive else value.sum()))

    payload_work = integral("payload_power_W")
    pe = mass * gravity * delta_z
    ke = .5 * mass * (a["endpoint_qvel"][-1, 0]**2 - a["qvel"][start, 0]**2)
    net_impulse = integral("payload_net_force_N")
    delta_momentum = mass * (a["endpoint_qvel"][-1, 0] - a["qvel"][start, 0])
    if case.ramp_s:
        if raised.min() < g["raise_ankle_deg"]:
            failures["ankle_travel"] = dict(min_finish_deg=float(raised.min()))
        if case.load_N:
            if lifted_heel.min() < g["raise_heel_m"] or lifted_slider.min() < g["raise_slider_m"]:
                failures["lift"] = dict(min_heel_m=float(lifted_heel.min()), min_slider_m=float(lifted_slider.min()))
            if pe < mass * gravity * g["raise_slider_m"] or payload_work < mass * gravity * g["raise_slider_m"]:
                failures["payload_work"] = dict(ankle_to_payload_J=payload_work, delta_pe_J=pe)
            peak_p = float(a["payload_momentum_kg_mps"][:, active].max())
            if peak_p <= mass * g["calm_slider_mps"]:
                failures["upward_momentum"] = dict(peak_kg_mps=peak_p)
    elif (np.abs(slider[:, active] - slider[0, start]).max() > g["max_hold_slider_m"] or
          np.abs(a["heel_z_m"][:, active] - a["heel_z_m"][0, start]).max() > g["max_hold_heel_m"] or
          np.abs(angle[:, active] - angle[0, start]).max() > g["max_hold_angle_deg"]):
        failures["hold_drift"] = dict(max_slider_m=float(np.abs(slider[:, active] - slider[0, start]).max()))

    peak_k, peak_i = np.unravel_index(np.argmax(a["slip_mps"][:, scored]), a["slip_mps"][:, scored].shape)
    peak_t = t[np.flatnonzero(scored)[peak_i]] + DT * peak_k
    return dict(passed=not failures, operational_stop=stop, failed_checks=failures, intervals=len(t),
                scored_intervals=int(scored.sum()), start_dwell_s=float(DT * (scored & (t < MOVE)).sum()),
                final_dwell_s=float(DT * finish.sum()), normal_N=span(a["normal_N"]),
                vertical_N=span(a["force_world_N"][..., 2]), peak_slip_mmps=span(1e3 * a["slip_mps"])[1],
                peak_slip_time_s=peak_t if case.load_N else None,
                peak_startup_slip_mmps=float(1e3 * a["slip_mps"][:, ~scored].max()),
                ankle_torque_Nm=span(a["torque_Nm"]), ankle_contact_moment_Nm=span(a["contact_pitch_Nm"]),
                peak_lateral_carrier_reaction_N=span(np.linalg.norm(a["carrier_reaction_force_N"][..., :2], axis=-1))[1],
                carrier_pitch_reaction_Nm=span(a["carrier_reaction_moment_about_ankle_Nm"][..., 0]),
                heel_clearance_mm=span(1e3 * a["heel_z_m"]),
                saturated_intervals=int((scored & (np.abs(a["ctrl"]) >= 1.)).sum()),
                pitch_start_deg=angle[0, start], pitch_finish_deg=angle[1, -1],
                heel_rise_mm=1e3 * (a["heel_z_m"][1, -1] - a["heel_z_m"][0, start]),
                slider_rise_mm=1e3 * delta_z, tracking_peak_deg=span(tracking)[1],
                active_window_s=[MOVE, END], motor_work_J=integral("motor_power_W"),
                motor_positive_work_J=integral("motor_power_W", positive=True),
                passive_work_J=integral("passive_power_W"), contact_work_J=integral("contact_power_W"),
                tangential_contact_work_J=integral("tangent_contact_power_W"), payload_via_ankle_work_J=payload_work,
                payload_delta_PE_J=pe, payload_delta_KE_J=ke, payload_work_minus_delta_energy_J=payload_work - pe - ke,
                tread_vertical_impulse_Ns=float(DT * a["force_world_N"][0, active, 2].sum()),
                stack_net_vertical_impulse_Ns=integral("stack_net_vertical_N"),
                payload_net_impulse_Ns=net_impulse, payload_momentum_change_Ns=delta_momentum,
                payload_positive_net_impulse_Ns=integral("payload_net_force_N", positive=True),
                payload_peak_upward_momentum_Ns=float(a["payload_momentum_kg_mps"][:, active].max()))


def render_trace(folder, model, a, case, passed):
    fps, width, height = 25, 540, 440
    indices = np.arange(0, len(a["time_s"]), round(1 / (fps * DT)))
    carrier = "vertical guide" if case.load_N else "fixed base"
    title = f"Native CPU | {case.label} | {carrier} | {'PASS' if passed else 'FAIL'} | 1x"
    filt = f"drawtext=text='{title}':x=12:y=12:fontsize=19:fontcolor=white:box=1:boxcolor=black@0.75"
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "-", "-an", "-vf", filt, "-c:v", "libx264", "-threads", "2",
               "-pix_fmt", "yuv420p", str(folder / "actual-1x.mp4")]
    d, cam = mj.MjData(model), mj.MjvCamera()
    cam.lookat[:] = [0., .03, .09 if case.load_N else .15]
    cam.azimuth, cam.elevation, cam.distance = 23., -6., .46
    with mj.Renderer(model, width=width, height=height) as r, subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        for i in indices:
            d.qpos[:] = a["qpos"][i]
            mj.mj_kinematics(model, d)
            r.update_scene(d, camera=cam)
            lo, hi = a["row_offsets"][0, i:i + 2]
            for p in a["row_values"][lo:hi, :3]:
                mj.mjv_initGeom(r.scene.geoms[r.scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                                [.0016, 0., 0.], p, np.eye(3).ravel(), [.5, 1., .1, 1.])
                r.scene.ngeom += 1
            enc.stdin.write(r.render().tobytes())
        enc.stdin.close()
        if enc.wait(timeout=15):
            raise RuntimeError("ffmpeg failed")
    write_json(folder / "render_frames.json", dict(fps=fps, applied_indices=indices.tolist(),
                                                    simulation_time_s=a["time_s"][indices].tolist()))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory (never overwrite)")
    parser.add_argument("--render", action="store_true", help="CPU OSMesa + ffmpeg at normal speed")
    args = parser.parse_args()
    args.out.mkdir()
    cm = build_contact_model(make_unified_layout("compact_anchor"), Variant.DIRECTIONAL)
    full = toe_shoe_xml(cm.xml)
    source = mj.MjModel.from_xml_string(full)
    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        np.testing.assert_array_equal(getattr(source, field), getattr(cm.native, field))
    tree = ET.fromstring(full)
    motor = source.actuator(MOTOR)
    report = dict(scope="isolated C shoe and ankle; an external ideal guide fixes X/Y and carrier attitude; not whole-body",
                  backend="Native CPU", mujoco=mj.__version__, numpy=np.__version__, dt_s=DT,
                  source_model_sha256=cm.model_sha256, toe_model_sha256=hashlib.sha256(full.encode()).hexdigest(),
                  c_pitch_axis=source.joint(JOINT).axis.tolist(), c_plantarflexion_sign=-1,
                  c_rom_deg=np.degrees(source.joint(JOINT).range).tolist(),
                  c_torque_range_Nm=(motor.ctrlrange * motor.gear[0]).tolist(),
                  source_hold=cm.hold_ids[cm.source[3]], foot_mass_kg=source.body(FOOT).mass[0],
                  score_start_s=SCORE, command_start_s=MOVE, end_s=END, dwell_s=DWELL, gates=GATES,
                  epochs=EPOCHS, row_fields=ROW, cases={})
    jobs, starts = [], {}
    for case in CASES:
        folder = args.out / case.label
        folder.mkdir()
        model, xml = make_fixture(cm, source, tree, case)
        (folder / "model.xml").write_text(xml)
        a, stop = simulate(model, case)
        entry = dict(config=vars(case), payload_mass_kg=model.body_mass[model.body("carrier").id],
                     model_sha256=hashlib.sha256(xml.encode()).hexdigest(),
                     **summarize(a, case, stop))
        if a:
            trace = folder / "trace.npz"
            np.savez_compressed(trace, **a)
            entry["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
            if case.load_N and len(a["time_s"]) >= round(MOVE / DT):
                before_move = a["time_s"] < MOVE
                prefix = np.column_stack((a["qpos"], a["qvel"], a["endpoint_qpos"], a["endpoint_qvel"], a["ctrl"]))
                if case.ramp_s:
                    entry["exact_hold_prefix"] = np.array_equal(prefix[before_move], starts.get(case.load_N))
                    if not entry["exact_hold_prefix"]:
                        entry["passed"] = False
                elif not case.ramp_s:
                    starts[case.load_N] = prefix[before_move]
        report["cases"][case.label] = entry
        write_json(args.out / "report.json", report)
        print(f"{case.label}: {'PASS' if entry['passed'] else 'FAIL'} "
              f"{entry.get('failed_checks', {})} {stop or ''}", flush=True)
        if args.render and a:
            jobs.append((folder, model, a, case, entry))
    for folder, model, a, case, entry in jobs:
        try:
            render_trace(folder, model, a, case, entry["passed"])
            entry["render"] = "actual-1x.mp4"
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            entry["render_error"] = str(exc)
            print(f"{case.label}: render failed: {exc}", flush=True)
        write_json(args.out / "report.json", report)
    entries = report["cases"]
    contrast = entries["400-fast-contrast"]
    report["expected_suite_outcome"] = (all(entries[c.label]["passed"] for c in CASES[:-1]) and
                                        not contrast["passed"] and contrast["operational_stop"] is None and
                                        contrast.get("exact_hold_prefix", False) and
                                        "slip" in contrast.get("failed_checks", {}))
    report["render_complete"] = all("render" in result for result in entries.values()) if args.render else None
    write_json(args.out / "report.json", report)
    return 0 if report["expected_suite_outcome"] and report["render_complete"] is not False else 1


if __name__ == "__main__":
    sys.exit(main())
