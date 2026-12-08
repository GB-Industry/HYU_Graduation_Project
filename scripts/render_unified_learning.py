#!/usr/bin/env python3
"""Render measured unified-learning endpoint states without replaying physics.

    uv run --no-project --with 'mujoco>=3.2,<4' --with pillow python -B \
        scripts/render_unified_learning.py --source RUN --output DISPLAY_DIR

Requires the system OSMesa library. Action and metrics are not used to drive
the display; the pose, clock, equality data and flags come from the same row.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


VIEWS = (("Behind climber", 90., -5.), ("Rear oblique", 145., -15.), ("Side", 5., -10.))
WIDTH, HEIGHT = 400, 300
ANCHOR_COLORS = ((.18, .92, 1., 1.), (1., .50, .20, 1.))


def _load_trace(np, model, path):
    with np.load(path, allow_pickle=False) as archive:
        names = ("qpos", "time", "anchors", "eq_active")
        missing = [name for name in names if name not in archive.files]
        if missing:
            raise ValueError(f"{path}: missing {', '.join(missing)}")
        qpos, times, anchors, active = (archive[name] for name in names)

    count = times.size
    if count == 0:
        raise ValueError(f"{path}: no recorded endpoints")
    for name, array, shape in (
        ("qpos", qpos, (count, model.nq)), ("time", times, (count,)),
        ("anchors", anchors, (count, model.neq, 11)),
        ("eq_active", active, (count, model.neq)),
    ):
        kinds = "bfiu" if name == "eq_active" else "fiu"
        if array.shape != shape or array.dtype.kind not in kinds or not np.isfinite(array).all():
            raise ValueError(f"{path}: {name} must contain finite values with shape {shape}")
    if not ((active == 0) | (active == 1)).all():
        raise ValueError(f"{path}: eq_active must contain only 0/1 flags")
    return qpos, times, anchors, active


def _connect_points(mj, model, data):
    for eq in data.eq_active.nonzero()[0]:
        if model.eq_type[eq] != mj.mjtEq.mjEQ_CONNECT:
            continue
        one, two = model.eq_obj1id[eq], model.eq_obj2id[eq]
        if model.eq_objtype[eq] == mj.mjtObj.mjOBJ_SITE:
            yield data.site_xpos[one], data.site_xpos[two]
        else:
            local = model.eq_data[eq]
            yield (data.xpos[one] + data.xmat[one].reshape(3, 3) @ local[:3],
                   data.xpos[two] + data.xmat[two].reshape(3, 3) @ local[3:6])


def _draw_connects(mj, np, scene, pairs):
    # The connector shows the residual. Neither point is averaged or snapped.
    identity = np.eye(3).ravel()
    for one, two in pairs:
        if np.linalg.norm(two - one) > 1e-9:
            geom = scene.geoms[scene.ngeom]
            shape = mj.mjtGeom.mjGEOM_CAPSULE
            mj.mjv_initGeom(geom, shape, [0.] * 3, one, identity, [.94, .92, .78, 1.])
            mj.mjv_connector(geom, shape, .0025, one, two)
            scene.ngeom += 1
        for point, color in zip((one, two), ANCHOR_COLORS):
            mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                            [.009] * 3, point, identity, color)
            scene.ngeom += 1


def playback_indices(times, speed, fps):
    """Hold measured states on a frame grid, including both endpoints of short clips."""
    import numpy as np

    if not math.isfinite(speed) or not .05 <= speed <= 4. or type(fps) is not int or not 10 <= fps <= 240:
        raise ValueError("Video requires speed 0.05-4 and integer fps 10-240")
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Playback requires finite, strictly increasing recorded times")
    t = t - t[0]
    count = max(2 if t.size > 1 else 1, round(t[-1] * fps / speed))
    indices = np.searchsorted(t, np.arange(count) * speed / fps + 1e-7, side="right") - 1
    # Include the terminal sample on the last display frame, within one frame
    # of its real timestamp. No intermediate pose is generated.
    indices[-1] = t.size - 1
    return indices


def render_run(source: str | Path, output: str | Path, *, video=False, speed=1., fps=50,
               target_geom=None, label=None, focus_geom=None) -> Path:
    """Render a contact sheet or encode three-view playback of saved endpoints."""
    source, output = Path(source).resolve(), Path(output).absolute()
    suffix, default = (".mp4", "playback.mp4") if video else (".png", "contact-sheet.png")
    sheet_path = output if output.suffix.lower() == suffix and not output.is_dir() else output / default
    if sheet_path.exists() or sheet_path.is_symlink():
        raise FileExistsError(sheet_path)

    # A CLI may already have imported MuJoCo with a different GL backend.
    backend = {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}
    loaded_mj = sys.modules.get("mujoco")
    loaded_gl = sys.modules.get("OpenGL.platform")
    mj_backend = getattr(getattr(loaded_mj, "GLContext", None), "__module__", None)
    gl_backend = type(getattr(loaded_gl, "PLATFORM", None)).__module__
    if ((loaded_mj is not None and mj_backend != "mujoco.osmesa")
            or (loaded_gl is not None and gl_backend != "OpenGL.platform.osmesa")):
        flags = ["--mp4", "--speed", str(speed), "--fps", str(fps)] if video else []
        for flag, value in (("--target-geom", target_geom), ("--label", label), ("--focus-geom", focus_geom)):
            if value is not None:
                flags.extend((flag, value))
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--source", str(source),
                        "--output", str(sheet_path), *flags], env={**os.environ, **backend},
                       stdout=subprocess.DEVNULL, check=True)
        return sheet_path

    os.environ.update(backend)
    import mujoco as mj
    import numpy as np
    from PIL import Image, ImageDraw

    model = mj.MjModel.from_xml_path(str(source / "model.xml"))
    qpos, times, anchors, active = _load_trace(np, model, source / "unified-trace.npz")
    data = mj.MjData(model)
    forces = slip = root = com = bands = foot_normal = toe_fraction = None
    ankle_torque = ankle_angle = toe_load = heel = None
    goal = case = phase = heel_rise = reference_progress = destination_load = stable = None
    source_load = source_gap = None
    if video:
        # Telemetry is optional in older traces. Never infer force by stepping
        # or re-solving saved poses with missing velocities or controls.
        with np.load(source / "unified-trace.npz", allow_pickle=False) as trace:
            forces = trace.get("force_world_N")
            slip = trace.get("peak_support_slip_mps")
            root = trace.get("root_displacement_m")
            com = trace.get("com_displacement_m")
            bands = trace.get("foot_bands_N")
            foot_normal = trace.get("foot_normal_N")
            toe_fraction = trace.get("rf_toe_load_fraction")
            goal, case = trace.get("goal_world_m"), trace.get("case")
            phase, heel_rise = trace.get("phase"), trace.get("heel_rise_m")
            reference_progress = trace.get("reference_progress")
            destination_load, stable = trace.get("destination_normal_N"), trace.get("stable_s")
            source_load, source_gap = trace.get("source_load_n"), trace.get("source_gap_m")
            if not all(x is not None and x.shape == (len(times),) and np.isfinite(x).all() for x in (source_load, source_gap)):
                source_load = source_gap = None
            if not all(x is not None and x.shape == (len(times),) and np.isfinite(x).all()
                       for x in (destination_load, stable)):
                destination_load = stable = None
            measured_load = trace.get("normal_load_N")
            if measured_load is not None and measured_load.shape == (len(times), 2):
                foot_normal = measured_load[:, ::-1]  # Goal trace stores RF then LF.
            if {"motor_joint_names", "motor_torque_Nm", "motor_angle_rad", "foot_toe_N", "foot_heel_m"} <= set(trace.files):
                names = trace["motor_joint_names"].tolist()
                if "right_ankle_pitch" in names:
                    j = names.index("right_ankle_pitch")
                    motor_shape = (len(times), 3, len(names))
                    foot_shape = (len(times), 3, 2)
                    torque, angle, load, clearance = (trace[k] for k in
                        ("motor_torque_Nm", "motor_angle_rad", "foot_toe_N", "foot_heel_m"))
                    if torque.shape == angle.shape == motor_shape and load.shape == clearance.shape == foot_shape:
                        ankle_torque, ankle_angle = torque[:, -1, j], np.rad2deg(angle[:, -1, j])
                        toe_load, heel = load[:, -1, 1], 1000.*clearance[:, -1, 1]
            if target_geom is None and "target_geom" in trace:
                value = trace["target_geom"].item()
                if isinstance(value, int):  # Native transfer witness uses compiled geom IDs.
                    if not 0 <= value < model.ngeom:
                        raise ValueError("Recorded target geom ID is out of range")
                    value = model.geom(value).name
                target_geom = str(value)
        for name, values, shape in (("forces", forces, (len(times), 4, 3)), ("slip", slip, (len(times),)),
                                    ("pelvis motion", root, (len(times), 3)), ("COM motion", com, (len(times), 3)),
                                     ("foot bands", bands, (len(times), 2, 4)),
                                     ("free-space goal", goal, (len(times), 3)), ("case", case, (len(times),))):
            if values is not None and (values.shape != shape or not np.isfinite(values).all()):
                raise ValueError(f"Invalid recorded {name}")
        schedule = playback_indices(times, speed, fps)
        # Some Native traces retain all three epochs; use the current solve.
        if foot_normal is not None and foot_normal.shape == (len(times), 3, 2):
            foot_normal = foot_normal[:, -1]
        if foot_normal is not None and (foot_normal.shape != (len(times), 2) or not np.isfinite(foot_normal).all()):
            foot_normal = None
        if toe_fraction is not None and toe_fraction.shape != (len(times),):
            toe_fraction = None
        if not all(x is not None and x.shape == (len(times),) and np.isfinite(x).all()
                   for x in (phase, heel_rise, reference_progress)):
            phase = heel_rise = reference_progress = None
    marked = None if target_geom is None else model.geom(target_geom).id
    focus = None if focus_geom is None else model.geom(focus_geom).id
    indices = np.linspace(0, len(times) - 1, min(6, len(times)), dtype=int)

    def set_endpoint(i):
        data.qpos[:] = qpos[i]
        data.time = float(times[i])
        model.eq_data[:] = anchors[i]
        data.eq_active[:] = active[i]
        mj.mj_kinematics(model, data)
        mj.mj_camlight(model, data)

    # Keep one camera framing across rows, including a displaced final pose.
    # The canonical hold geoms are named geom_<hold_id>; exclude the wall/floor.
    moving_roots = model.body_rootid[model.jnt_bodyid]
    framed = np.isin(model.body_rootid[model.geom_bodyid], moving_roots)
    framed |= np.array([model.geom(g).name.startswith("geom_") for g in range(model.ngeom)], dtype=bool)
    framed &= model.geom_rgba[:, 3] > 0
    radii = model.geom_rbound[framed, None]
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    focus_lo, focus_hi = lo.copy(), hi.copy()
    focus_positions, focus_angles = [], []
    focus_rotation = None
    for i in range(len(times)) if video else indices:
        set_endpoint(i)
        if focus is not None:
            p = data.geom_xpos[focus].copy()
            r = data.geom_xmat[focus].reshape(3, 3)
            if focus_rotation is None:
                focus_rotation = r.copy()
            focus_positions.append(p)
            focus_angles.append(np.rad2deg(np.arccos(np.clip((np.trace(focus_rotation.T @ r)-1.)/2., -1., 1.))))
            focus_lo, focus_hi = np.minimum(focus_lo,p), np.maximum(focus_hi,p)
        if radii.size:
            points = data.geom_xpos[framed]
            lo, hi = np.minimum(lo, (points - radii).min(axis=0)), np.maximum(hi, (points + radii).max(axis=0))
        for one, two in _connect_points(mj, model, data):
            lo, hi = np.minimum(lo, np.minimum(one, two) - .009), np.maximum(hi, np.maximum(one, two) + .009)

    camera = mj.MjvCamera()
    if np.isfinite(lo).all():
        camera.lookat[:] = (lo + hi) / 2
        radius = np.linalg.norm(hi - lo) / 2
        camera.distance = max(2.7, 1.1 * radius / np.sin(np.deg2rad(model.vis.global_.fovy / 2)))
    else:
        mj.mjv_defaultFreeCamera(model, camera)
    # Only the third view changes: the focus camera stays fixed for the whole
    # clip and its bounds include every saved position, not a moving camera target.
    focus_camera = None
    if focus is not None:
        focus_camera = mj.MjvCamera()
        focus_camera.lookat[:] = (focus_lo+focus_hi)/2
        extent = model.geom_rbound[focus] + np.linalg.norm(focus_hi-focus_lo)/2
        focus_camera.distance = max(.48, 1.25*extent/np.sin(np.deg2rad(model.vis.global_.fovy/2)))
        focus_camera.azimuth, focus_camera.elevation = 145., -10.
    views = VIEWS if focus is None else (*VIEWS[:2], (f"Fixed close-up: {focus_geom}", 145., -10.))
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT

    def panels(renderer, image, y, i):
        pairs = tuple(_connect_points(mj, model, data))
        for col, (_, camera.azimuth, camera.elevation) in enumerate(views):
            renderer.update_scene(data, camera=focus_camera if col==2 and focus_camera is not None else camera, scene_option=options)
            scene = renderer.scene
            _draw_connects(mj, np, scene, pairs)
            if marked is not None and goal is None:
                mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                                [.037] * 3, data.geom_xpos[marked], np.eye(3).ravel(), [1., .82, .12, .40])
                scene.ngeom += 1
            if goal is not None:
                mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                                [.010] * 3, goal[i], np.eye(3).ravel(), [1., .82, .12, .65])
                scene.ngeom += 1
            image.paste(Image.fromarray(renderer.render()), (col * WIDTH, y))

    ink = (238, 242, 245)
    bg = (23, 27, 34)
    if video:
        header = 90 if focus is not None else 72
        if ankle_torque is not None:
            header += 18
        width, height = WIDTH * len(VIEWS), HEIGHT + header
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=sheet_path.parent) as tmp:
            encoded = Path(tmp) / "playback.mp4"
            cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0", "-an",
                   "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc, mj.Renderer(
                    model, height=HEIGHT, width=WIDTH, max_geom=max(1000, model.ngeom + 3 * model.neq + 64)) as renderer:
                previous = None
                for i in schedule:
                    if i != previous:
                        set_endpoint(i)
                        image = Image.new("RGB", (width, height), bg)
                        draw = ImageDraw.Draw(image)
                        condition = "" if case is None else f"case {int(case[i])} | "
                        draw.text((10, 4), f"{label or 'Saved physical trajectory'} | {condition}{speed:g}x | "
                                  f"endpoint {i}/{len(times)-1} | sim elapsed {times[i]-times[0]:.3f} s | active grips {int(active[i].sum())}", fill=ink)
                        load = "forces not recorded" if forces is None else "LH/RH/LF/RF force |N|: " + "/".join(
                            f"{x:.1f}" for x in np.linalg.norm(forces[i], axis=1))
                        if foot_normal is not None and (forces is None or phase is not None):
                            normal_caption = f"LF/RF normal (N): {foot_normal[i,0]:.1f}/{foot_normal[i,1]:.1f}"
                            load = normal_caption if forces is None else f"{load} | {normal_caption}"
                        if toe_fraction is not None and np.isfinite(toe_fraction[i]):
                            load += f" | RF forefoot load {toe_fraction[i]:.0%}"
                        peak = "slip not recorded" if slip is None else f"support peak so far: {1000*slip[i]:.2f} mm/s"
                        draw.text((10, 23), f"{load} | {peak}", fill=ink)
                        details = f"Target: {target_geom or 'not recorded'} | cyan/orange: active anchors | recorded states, held between samples"
                        if root is not None and com is not None and bands is not None:
                            edge = "/".join(f"{x:.0f}" for x in bands[i, :, [0, 2, 3]].T.ravel())
                            details = (f"Pelvis dx {1000*root[i,0]:+.1f} mm | COM shift {1000*np.linalg.norm(com[i]):.1f} mm"
                                       f" | Toe/inside/outside LF then RF (N): {edge} | saved endpoints")
                        elif phase is not None and root is not None and com is not None:
                            details = (f"Pelvis dx/dz {1000*root[i,0]:+.1f}/{1000*root[i,2]:+.1f} mm | "
                                       f"COM dz {1000*com[i,2]:+.1f} mm | peak RF heel rise {1000*heel_rise[i]:.1f} mm | "
                                       f"phase {int(phase[i])} / reference {reference_progress[i]:.0%}")
                        if goal is not None:
                            details += " | yellow: detached goal"
                        if destination_load is not None and source_load is not None:
                            details = (f"Source {source_load[i]:.1f} N | conservative gap {1000*source_gap[i]:+.2f} mm | "
                                       f"Destination {destination_load[i]:.1f} N | guarded dwell {stable[i]:.3f} s")
                        elif destination_load is not None:
                            details = (f"Destination normal: {destination_load[i]:.1f} N | "
                                       f"Current guarded dwell: {stable[i]:.3f} s | recorded physical state")
                        draw.text((10, 39), details, fill=ink)
                        if focus is not None:
                            travel = np.linalg.norm(focus_positions[i]-focus_positions[0])
                            sampled = (np.linalg.norm(focus_positions[i]-focus_positions[i-1])/(times[i]-times[i-1])) if i else 0.
                            draw.text((10, 56), f"{focus_geom}: {1000*travel:.1f} mm | rotation {focus_angles[i]:.1f} deg"
                                      f" | between saved states {1000*sampled:.1f} mm/s", fill=ink)
                        if ankle_torque is not None:
                            com_z = "" if com is None else f" | COM dz {1000*com[i,2]:+.1f} mm"
                            draw.text((10, 74 if focus is not None else 56),
                                      f"RF ankle {ankle_angle[i]:+.1f} deg / {ankle_torque[i]:+.1f} Nm"
                                      f" | toe {toe_load[i]:.1f} N | heel clearance {heel[i]:.1f} mm{com_z}", fill=ink)
                        for col, (view, _, _) in enumerate(views):
                            draw.text((col * WIDTH + 10, header - 16), view, fill=ink)
                        panels(renderer, image, header, i)
                        rgb = image.tobytes()
                        previous = i
                    proc.stdin.write(rgb)
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("ffmpeg did not encode the unified MP4")
            os.link(encoded, sheet_path)  # publish atomically without overwriting
        return sheet_path

    header, caption = 47, 25
    sheet = Image.new("RGB", (WIDTH * len(VIEWS), header + len(indices) * (HEIGHT + caption)), bg)
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 4), "Saved endpoints | active connect anchors: cyan = object 1, orange = object 2",
              fill=ink)
    for col, (view, _, _) in enumerate(views):
        draw.text((col * WIDTH + 10, 26), view, fill=ink)

    with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=max(1000, model.ngeom + 3 * model.neq + 64)) as renderer:
        for row, i in enumerate(indices):
            set_endpoint(i)
            pairs = tuple(_connect_points(mj, model, data))
            y = header + row * (HEIGHT + caption)
            label = f"Endpoint {i} / {len(times) - 1} | t={times[i]:.9g} s | active equality flags={data.eq_active.sum()}"
            if pairs:
                gap = max(np.linalg.norm(two - one) for one, two in pairs)
                label += f" | max connect gap={1000 * gap:.4g} mm"
            draw.text((10, y + 4), label, fill=ink)
            panels(renderer, sheet, y + caption, i)

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    with sheet_path.open("xb") as stream:
        sheet.save(stream, format="PNG", optimize=True)
    return sheet_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mp4", action="store_true")
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--target-geom")
    parser.add_argument("--label")
    parser.add_argument("--focus-geom", help="Replace side panel with a fixed close-up of this compiled geom")
    args = parser.parse_args(argv)
    print(render_run(args.source, args.output, video=args.mp4, speed=args.speed, fps=args.fps,
                     target_geom=args.target_geom, label=args.label, focus_geom=args.focus_geom))


if __name__ == "__main__":
    main()
