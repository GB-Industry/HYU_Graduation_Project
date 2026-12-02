#!/usr/bin/env python3
"""Bounded Native C toe-shoe contact probe (isolated, unpinned free foot)."""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

# Offscreen rendering, when requested, must stay on CPU.
os.environ["MUJOCO_GL"] = "osmesa" if "--render" in sys.argv else "disable"
os.environ.setdefault("LP_NUM_THREADS", "2")

import mujoco as mj
import numpy as np

from boulder_v1.toe_shoe import toe_shoe_xml
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout


DT = .002
HALF_HOLD = .008
TOE_Y = .057
EDGE_X = .022  # Inside the hull's +/-24 mm narrowest forefoot shoulder.
HEEL_Y = -.057
TARGET_N = 110.
BEVEL_DEG = math.degrees(math.atan2(12, 35))
ROW_FILTER = ("efc_address", "dist_m", "fn_N", "ft1_N", "ft2_N", "slip_mps",
              "tread_normal_dot", "shoe_normal_dot", "toe", "heel", "toe_medial", "toe_lateral")
WINDOW_GATES = dict(load_N=[80., 140.], min_toe_fraction=.8, min_target_fraction=.7,
                    min_heel_m=.020, max_slip_mps=.010, max_anchor_drift_m=.005,
                    min_normal_dot=.9, max_penetration_m=.001)


@dataclass(frozen=True)
class Case:
    side: str
    kind: str
    pitch_deg: float
    roll_deg: float
    anchor_m: tuple[float, float, float]
    start_yaw_deg: float
    end_yaw_deg: float
    sweep_s: float = 0.

    @property
    def name(self):
        return f"{'LF' if self.side == 'left' else 'RF'}-{self.kind}"


def cases():
    for side, sign in (("left", 1), ("right", -1)):
        pivot = Case(side, "pivot", -BEVEL_DEG, 0., (0., .087, -.018 + .027 * 12 / 35),
                     sign * 30., sign * 60., 3.)
        yield pivot
        yield Case(side, "toe-medial", -12., sign * 8., (sign * .032, .060, -.018),
                   sign * 45., sign * 45.)
        yield Case(side, "toe-lateral", -12., -sign * 8., (-sign * .024, .060, -.018),
                   sign * 45., sign * 45.)
        if side == "left":
            yield replace(pivot, kind="fast-pivot", sweep_s=.5)


def vector_text(values):
    return " ".join(format(x, ".17g") for x in values)


def make_fixture(cm, tree, case):
    name = f"{case.side}_foot"
    shoe_name = f"{case.side}_toe_shoe_geom"
    foot = tree.find(f"./worldbody//body[@name='{name}']")
    shoe = foot.find(f"geom[@name='{shoe_name}']")
    source_geom = f"geom_{cm.hold_ids[cm.source[2 if case.side == 'left' else 3]]}"
    pair = next(p for p in tree.findall("./contact/pair")
                if {p.get("geom1"), p.get("geom2")} == {shoe_name, source_geom})
    root = ET.Element("mujoco", model=case.name)
    root.extend(tree.find(tag) for tag in ("compiler", "option", "default"))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="960", offheight="720")
    asset = ET.SubElement(root, "asset")
    asset.append(tree.find(f"./asset/mesh[@name='{shoe.get('mesh')}']"))
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -.22 .4", dir="0 .35 -1", directional="true")
    ET.SubElement(world, "geom", name="foothold", type="box", size=f"{HALF_HOLD} {HALF_HOLD} .012",
                  pos="0 0 -.012", rgba=".88 .43 .12 1")
    body = ET.SubElement(world, "body", name=name)
    # Freeze the compiled C inertial properties, including any visuals contributing to inertia.
    inertia = cm.native.body(name)
    ET.SubElement(body, "inertial", pos=vector_text(inertia.ipos), quat=vector_text(inertia.iquat),
                  mass=vector_text(inertia.mass), diaginertia=vector_text(inertia.inertia))
    ET.SubElement(body, "freejoint")
    body.append(foot.find(f"geom[@name='{name}_geom']"))
    body.append(ET.Element("geom", dict(shoe.attrib, rgba=".18 .56 .72 1")))
    ET.SubElement(ET.SubElement(root, "contact"), "pair",
                  {key: "foothold" if value == source_geom else value for key, value in pair.attrib.items()})
    xml = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml)
    assert model.nq == 7 and model.nv == 6 and model.neq == model.nu == 0 and model.npair == 1
    assert model.opt.timestep == DT and model.geom(f"{name}_geom").contype[0] == 0
    np.testing.assert_array_equal(model.body(name).mass, inertia.mass)
    np.testing.assert_array_equal(model.body(name).inertia, inertia.inertia)
    return xml, model


def orientation(case, yaw):
    # Fixed tilt in the yawed frame: Rz(yaw) Ry(roll) Rx(pitch).
    quats = np.zeros((3, 4))
    for i, angle in enumerate((case.pitch_deg, case.roll_deg, yaw)):
        mj.mju_axisAngle2Quat(quats[i], np.eye(3)[i], math.radians(angle))
    tilt, result = np.zeros(4), np.zeros(4)
    mj.mju_mulQuat(tilt, quats[1], quats[0])
    mj.mju_mulQuat(result, quats[2], tilt)
    return result


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u * u * (3. - 2. * u)


def drive(m, d, body, ref, anchor_world, t):
    gravity_N = -m.body_mass[body] * m.opt.gravity[2]
    total_N = 30. + (TARGET_N - 30.) * smooth(t / .25)
    downward = np.array([0., 0., -total_N])
    error = np.empty(3)
    mj.mju_subQuat(error, ref, d.qpos[3:])
    rot = d.xmat[body].reshape(3, 3)
    limit = np.array([5., 5., 2.5])
    torque = np.clip((rot @ error) * [20., 20., 16.] - .55 * (rot @ d.qvel[3:]), -limit, limit)
    # Net vertical load acts through the same material point as the shoe rotates or drifts.
    # This is a wrench, not a position servo: there is no reference to hold position here.
    d.xfrc_applied[body] = np.r_[downward + [0., 0., gravity_N],
                                 torque + np.cross(anchor_world - d.xipos[body], downward)]


def measure(m, d, box, shoe, hold, qvel, side, rear):
    rot = d.geom_xmat[box].reshape(3, 3)
    center = d.geom_xpos[box]
    shoe_body, hold_body = m.geom_bodyid[[shoe, hold]]
    yaw = math.degrees(math.atan2(-rot[0, 1], rot[1, 1]))
    pitch, roll = np.degrees(np.arcsin(np.clip([rot[2, 1], -rot[2, 0]], -1., 1.)))
    tilt = math.degrees(math.acos(np.clip(rot[2, 2], -1., 1.)))
    heel_clearance = min((rear @ rot.T + center)[:, 2])
    sign = 1. if side == "left" else -1.
    rows, points, frames, local = [], [], [], []
    sum_force, sum_moment = np.zeros(3), np.zeros(3)
    jac = np.empty((2, 3, m.nv))
    wrench = np.empty(6)
    for i, c in enumerate(d.contact):
        if {c.geom1, c.geom2} != {shoe, hold}:
            raise RuntimeError(f"unexpected contact pair: {c.geom1}, {c.geom2}")
        adr = c.efc_address
        if adr < 0:
            continue
        if (adr >= d.nefc or d.efc_id[adr] != i or
                d.efc_type[adr] != mj.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL):
            raise RuntimeError(f"invalid contact row: {i}, {adr}")
        mj.mj_contactForce(m, d, i, wrench)
        if wrench[0] <= 0.:
            continue
        frame = c.frame.reshape(3, 3)
        direction = 1. if c.geom2 == shoe else -1.
        normal = direction * frame[0]
        for j, body in enumerate((shoe_body, hold_body)):
            mj.mj_jac(m, d, jac[j], None, c.pos, body)
        slip = np.linalg.norm(frame[1:] @ ((jac[0] - jac[1]) @ qvel))
        pos = (c.pos - center) @ rot
        toe = pos[1] >= TOE_Y
        force = direction * (frame.T @ wrench[:3])
        sum_force += force
        sum_moment += np.cross(c.pos, force) + direction * (frame.T @ wrench[3:])
        rows.append((adr, c.dist, *wrench[:3], slip, normal[2], normal @ rot[:, 2], toe,
                     pos[1] <= HEEL_Y, toe and sign * pos[0] >= EDGE_X, toe and sign * pos[0] <= -EDGE_X))
        points.append(c.pos.copy())
        frames.append(frame.copy())
        local.append(pos)
    arr = np.asarray(rows).reshape(-1, len(ROW_FILTER))
    fn = arr[:, 2]
    load = fn.sum()
    centroid = (fn @ np.asarray(local)) / load if load > 0. else np.full(3, np.nan)
    z = sum_force[2]
    cop = np.array([-sum_moment[1] / z, sum_moment[0] / z, 0.]) if z > 0. else np.full(3, np.nan)
    return dict(yaw_pitch_roll_tilt_deg=[yaw, pitch, roll, tilt], heel_clearance_m=heel_clearance,
                load_N=load, slip_mps=arr[:, 5].max(initial=0.), band_N=fn @ arr[:, 8:],
                min_align=arr[:, 6:8].min(initial=1.), min_dist_m=arr[:, 1].min(initial=0.),
                max_dist_m=arr[:, 1].max(initial=-np.inf), force_world_N=sum_force,
                moment_at_hold_top_Nm=sum_moment, cop_world_m=cop, fn_centroid_box_m=centroid,
                box_center_world_m=center.copy(), box_rotation_world=rot.copy()), arr, points, frames, local


def simulate(model, case):
    d = mj.MjData(model)
    body = model.body(f"{case.side}_foot").id
    box = model.geom(f"{case.side}_foot_geom").id
    shoe = model.geom(f"{case.side}_toe_shoe_geom").id
    hold = model.geom("foothold").id
    mesh = model.mesh(model.geom_dataid[shoe])
    adr, n = mesh.vertadr[0], mesh.vertnum[0]
    mj.mj_kinematics(model, d)
    foot_rot = d.geom_xmat[box].reshape(3, 3)
    verts = ((model.mesh_vert[adr:adr + n] @ d.geom_xmat[shoe].reshape(3, 3).T
              + d.geom_xpos[shoe] - d.geom_xpos[box]) @ foot_rot)
    rear = verts[verts[:, 1] < -.0949]  # Rear edge of the convex heel, not the hidden box.
    anchor_body = model.geom_pos[box] + foot_rot @ case.anchor_m  # Fixture qpos0 has identity rotation.
    d.qpos[3:] = orientation(case, case.start_yaw_deg)
    mj.mj_kinematics(model, d)
    d.qpos[:3] = np.array([0., 0., .0001]) - d.xmat[body].reshape(3, 3) @ anchor_body
    initial_qpos = d.qpos.copy()
    samples, flat_rows, points, frames, locals_, offsets = [], [], [], [], [], [0]
    stop = None
    end = 1.8 + case.sweep_s
    for tick in range(round(end / DT)):
        t = d.time
        qpos, qvel = d.qpos.copy(), d.qvel.copy()
        mj.mj_kinematics(model, d)
        ref_yaw = case.start_yaw_deg
        if case.sweep_s:
            ref_yaw += (case.end_yaw_deg - ref_yaw) * smooth((t - .9) / case.sweep_s)
        anchor = d.xpos[body] + d.xmat[body].reshape(3, 3) @ anchor_body
        drive(model, d, body, orientation(case, ref_yaw), anchor, t)
        command = d.xfrc_applied[body].copy()
        mj.mj_step(model, d)
        # Implicitfast retains the solve geometry/forces for t; live qpos/qvel already belong to t+dt.
        record, rows, ps, fs, ls = measure(model, d, box, shoe, hold, qvel, case.side, rear)
        samples.append(dict(time_s=t, integrated_time_s=d.time, qpos=qpos, qvel=qvel, ref_yaw_deg=ref_yaw,
                            applied_wrench_at_com=command, anchor_world_m=anchor, **record))
        flat_rows.extend(rows)
        points.extend(ps)
        frames.extend(fs)
        locals_.extend(ls)
        offsets.append(len(flat_rows))
        if not np.isfinite(np.r_[d.qpos, d.qvel, d.qacc]).all() or any(w.number for w in d.warning):
            stop = f"physics warning or nonfinite state on tick {tick}"
            break
        if d.qpos[2] < -.060 or np.linalg.norm(d.qpos[:2] - initial_qpos[:2]) > .180:
            stop = f"foot fell or left fixture bounds on tick {tick}"
            break
    arrays = {k: np.asarray([row[k] for row in samples]) for k in samples[0]}
    arrays.update(terminal_time_s=np.asarray(d.time), terminal_qpos=d.qpos.copy(), terminal_qvel=d.qvel.copy(),
                  row_offsets=np.array(offsets), row_values=np.asarray(flat_rows).reshape(-1, len(ROW_FILTER)),
                  row_point_world_m=np.asarray(points).reshape(-1, 3), row_frame_world=np.asarray(frames).reshape(-1, 3, 3),
                  row_point_box_m=np.asarray(locals_).reshape(-1, 3))
    return arrays, stop


def summarize(a, case, stop):
    t = a["time_s"]
    win = t >= .700 - 1e-9  # All scored ticks, including the sweep; not cherry-picked dwell.
    load = a["load_N"]
    frac = a["band_N"] / np.where(load > 0., load, 1.)[:, None]
    yaw = a["yaw_pitch_roll_tilt_deg"][:, 0]
    start = win & (t < .9 - 1e-9) if case.sweep_s else win
    finish = t >= 1.3 + case.sweep_s - 1e-9  # Final 0.50 s.
    g = WINDOW_GATES
    anchor = a["anchor_world_m"][:, :2]
    ref_anchor = anchor[np.argmax(win)]
    drift = np.linalg.norm(anchor - ref_anchor, axis=1)
    center = a["box_center_world_m"][:, :2]
    center_travel = np.linalg.norm(center - center[np.argmax(win)], axis=1)
    tol = 5. if case.sweep_s else 3.
    checks = dict(load=(load >= g["load_N"][0]) & (load <= g["load_N"][1]),
                  toe=frac[:, 0] >= g["min_toe_fraction"], no_heel_load=a["band_N"][:, 1] == 0.,
                  clearance=a["heel_clearance_m"] >= g["min_heel_m"], slip=a["slip_mps"] <= g["max_slip_mps"],
                  aligned=a["min_align"] >= g["min_normal_dot"],
                  penetration=(a["min_dist_m"] > -g["max_penetration_m"]) & (a["max_dist_m"] <= 0.),
                  cop_on_tread=np.all(np.abs(a["cop_world_m"][:, :2]) <= HALF_HOLD, axis=1),
                  anchor=drift <= g["max_anchor_drift_m"],
                  start_yaw=~start | (np.abs(yaw - case.start_yaw_deg) <= tol),
                  finish_yaw=~finish | (np.abs(yaw - case.end_yaw_deg) <= tol))
    if case.kind in ("toe-medial", "toe-lateral"):
        checks[case.kind] = frac[:, 2 if case.kind == "toe-medial" else 3] >= g["min_target_fraction"]
    failures = {k: dict(ticks=int(bad.sum()), first_s=t[bad][0])
                for k, ok in checks.items() if (bad := win & ~ok).any()}
    yaw_delta = float(np.median(yaw[finish]) - np.median(yaw[start])) if finish.any() and start.any() else None
    if case.sweep_s and (yaw_delta is None or yaw_delta * np.sign(case.end_yaw_deg) < 25.):
        failures["yaw_travel"] = {"actual_delta_deg": yaw_delta, "min_directed_deg": 25.}

    def bounds(arr, mask=win):
        selected = arr[mask]
        if not len(selected):
            return None
        extrema = np.stack([selected.min(axis=0), selected.max(axis=0)])
        return np.where(np.isfinite(extrema), extrema, None).tolist()

    return dict(passed=not failures and stop is None and bool(win.any()), stop=stop, failed_checks=failures,
                scored_ticks=int(win.sum()), scored_time_s=bounds(t), terminal_time_s=float(a["terminal_time_s"]),
                start_yaw_deg=bounds(yaw, start), final_yaw_deg=bounds(yaw, finish), yaw_delta_deg=yaw_delta,
                orientation_deg=bounds(a["yaw_pitch_roll_tilt_deg"]), normal_N=bounds(load),
                vertical_N=bounds(a["force_world_N"][:, 2]), slip_mmps=bounds(1000 * a["slip_mps"]),
                heel_clearance_mm=bounds(1000 * a["heel_clearance_m"]), anchor_drift_mm=bounds(1000 * drift),
                box_center_travel_mm=bounds(1000 * center_travel), loaded_row_count=bounds(np.diff(a["row_offsets"])),
                load_fractions=bounds(frac), normal_alignment=bounds(a["min_align"]),
                worst_signed_dist_mm=bounds(1000 * a["min_dist_m"]),
                cop_xy_mm=bounds(1000 * a["cop_world_m"][:, :2], win & (a["force_world_N"][:, 2] > 0.)),
                fn_centroid_box_mm=bounds(1000 * a["fn_centroid_box_m"], win & (load > 0.)))


def render_trace(folder, model, a, result):
    """Render saved qpos, not a repeat simulation; dots are the archived COP and rows."""
    d = mj.MjData(model)
    fmt = (832, 384)
    fps = 50
    first_failed = [info["first_s"] for info in result["failed_checks"].values() if "first_s" in info]
    n = len(a["time_s"])
    indices = sorted(set(range(0, n, 10)) | {n - 1, n} |
                     {int(np.searchsorted(a["time_s"], t)) for t in first_failed})
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
               f"{fmt[0]}x{fmt[1]}", "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "2", "-pix_fmt", "yuv420p", str(folder / "actual.mp4")]
    views = []
    for az, el in ((115., 37.), (178., 5.)):
        camera = mj.MjvCamera()
        camera.lookat[:] = (0., -.053, .027)
        camera.azimuth, camera.elevation, camera.distance = az, el, .35
        views.append(camera)
    with mj.Renderer(model, width=fmt[0] // 2, height=fmt[1]) as r:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
            for i in indices:
                d.qpos[:] = a["qpos"][i] if i < n else a["terminal_qpos"]
                mj.mj_kinematics(model, d)
                images = []
                for camera in views:
                    r.update_scene(d, camera=camera)
                    if i < n:
                        lo, hi = a["row_offsets"][i:i + 2]
                        dots = [(p, [.3, 1., .4, 1.], .00115) for p in a["row_point_world_m"][lo:hi]]
                        cop = a["cop_world_m"][i]
                        if np.isfinite(cop).all():
                            dots.append((cop + [0., 0., .001], [1., .2, .6, 1.], .00165))
                        for p, rgba, size in dots:
                            mj.mjv_initGeom(r.scene.geoms[r.scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                                            [size, 0., 0.], p, np.eye(3).ravel(), rgba)
                            r.scene.ngeom += 1
                    images.append(r.render())
                enc.stdin.write(np.concatenate(images, axis=1).tobytes())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("ffmpeg exited unsuccessfully")
    times = np.r_[a["time_s"], a["terminal_time_s"]]
    write_json(folder / "render_frames.json", dict(fps=fps, state_indices=indices, time_s=times[indices].tolist()))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory; existing runs are never overwritten")
    parser.add_argument("--render", action="store_true", help="CPU OSMesa/ffmpeg actual-state MP4s")
    args = parser.parse_args()
    args.out.mkdir()
    cm = build_contact_model(make_unified_layout("compact_anchor"), Variant.DIRECTIONAL)
    full = toe_shoe_xml(cm.xml)
    model = mj.MjModel.from_xml_string(full)
    fields = ("body_mass", "body_inertia", "body_ipos", "body_iquat")
    for key in fields:
        np.testing.assert_array_equal(getattr(model, key), getattr(cm.native, key))
    for side in ("left", "right"):
        box, shoe = model.geom(f"{side}_foot_geom"), model.geom(f"{side}_toe_shoe_geom")
        assert box.contype[0] == box.conaffinity[0] == 0 and shoe.type[0] == mj.mjtGeom.mjGEOM_MESH
        assert not np.any(model.pair_geom1 == box.id) and not np.any(model.pair_geom2 == box.id)
    (args.out / "c-toe-shoe.xml").write_text(full)
    tree = ET.fromstring(full)
    report = dict(scope="isolated free-foot fixture; not full-body C support admission", backend="Native CPU",
                  mujoco=mj.__version__, numpy=np.__version__, dt_s=DT, source_model_sha256=cm.model_sha256,
                  toe_model_sha256=hashlib.sha256(full.encode()).hexdigest(), exact_mass_fields=fields,
                  hold_top_mm=[1000 * 2 * HALF_HOLD] * 2, toe_y_m=TOE_Y, medial_lateral_abs_x_m=EDGE_X,
                  heel_y_m=HEEL_Y, row_values_columns=ROW_FILTER,
                  band_N_columns=["toe", "heel", "toe_medial", "toe_lateral"], gates=WINDOW_GATES, cases={})
    render_jobs = []
    for case in cases():
        folder = args.out / case.name
        folder.mkdir()
        xml, fixture = make_fixture(cm, tree, case)
        (folder / "model.xml").write_text(xml)
        a, stop = simulate(fixture, case)
        np.savez_compressed(folder / "trace.npz", **a)
        entry = dict(config=vars(case), fixture_sha256=hashlib.sha256(xml.encode()).hexdigest(),
                     trace_sha256=hashlib.sha256((folder / "trace.npz").read_bytes()).hexdigest(),
                     **summarize(a, case, stop))
        report["cases"][case.name] = entry
        write_json(args.out / "report.json", report)
        print(f"{case.name}: {'PASS' if entry['passed'] else 'FAIL'} {entry['failed_checks']} {stop or ''}", flush=True)
        if args.render:
            render_jobs.append((folder, fixture, a, entry))
    for folder, fixture, a, entry in render_jobs:
        try:
            render_trace(folder, fixture, a, entry)
            entry["render"] = "actual.mp4"
        except Exception as exc:
            entry["render_error"] = str(exc)
            print(f"{folder.name}: render failed: {exc}", flush=True)
        write_json(args.out / "report.json", report)


if __name__ == "__main__":
    main()
