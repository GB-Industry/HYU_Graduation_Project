#!/usr/bin/env python3
"""Offline display of native_sparse_skill_v1 recordings, never a physics replay.

Input directory: model.xml (the exact fixture XML), trajectory.npz, record.json.
The flat record header requires format_version, model_xml_sha256 and dt_s;
trajectory_sha256 is checked when supplied. Optional source_time_s must equal
the first sample. Optional move_boundaries is a list of {time_s, move_index},
each identifying the first saved row of that move. Other metadata is preserved,
not interpreted as physical certification or compared to today's source files.

NPZ keys: time_s, qpos, qvel, ctrl, eq_active, move_index; phase is optional.
There is no interpolation, pose repair, controller, force refresh or substep.
An exact final-state PNG is saved even if the endpoint is between video ticks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "native_sparse_skill_v1"
SAMPLING = "Sparse native sample-and-hold, no interpolation"
STATE_FIELDS = ("qpos", "qvel", "ctrl", "eq_active")


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_recording(directory):
    """Validate literal saved states. Hash agreement is not native certification."""
    import mujoco

    directory = Path(directory).resolve()
    record_path, xml_path, trajectory_path = (directory / name for name in
                                             ("record.json", "model.xml", "trajectory.npz"))
    metadata = json.loads(record_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("format_version") != FORMAT:
        raise ValueError("Unsupported recording format_version; require " + FORMAT)
    xml = xml_path.read_bytes()
    xml_sha = hashlib.sha256(xml).hexdigest()
    if metadata.get("model_xml_sha256") != xml_sha:
        raise ValueError("model.xml SHA256 does not match record.json")
    trajectory_sha = _sha256(trajectory_path)
    if "trajectory_sha256" in metadata and metadata["trajectory_sha256"] != trajectory_sha:
        raise ValueError("trajectory.npz SHA256 does not match record.json")
    dt = metadata.get("dt_s")
    if (isinstance(dt, bool) or not isinstance(dt, (float, int))
            or not math.isfinite(dt) or dt <= 0):
        raise ValueError("dt_s must be a finite positive native timestep")
    model = mujoco.MjModel.from_xml_string(xml.decode("utf-8"))
    if (model.nq, model.nv, model.nu) != (32, 31, 25):
        raise ValueError("native_sparse_skill_v1 requires nq=32, nv=31, nu=25")
    if not math.isclose(model.opt.timestep, dt, rel_tol=1e-12, abs_tol=0.):
        raise ValueError("Native timestep differs from model.xml")
    required = ("time_s", *STATE_FIELDS, "move_index")
    with np.load(trajectory_path, allow_pickle=False) as archive:
        if not set(required).issubset(archive.files):
            raise ValueError("Missing required native trajectory arrays")
        arrays = {key: archive[key].copy() for key in (*required, "phase") if key in archive.files}
    times = arrays["time_s"]
    if times.ndim != 1 or not len(times):
        raise ValueError("time_s must be a nonempty vector")
    count = len(times)
    shapes = {"time_s": (count,), "qpos": (count, model.nq), "qvel": (count, model.nv),
              "ctrl": (count, model.nu), "eq_active": (count, model.neq), "move_index": (count,)}
    for key, shape in shapes.items():
        value = arrays[key]
        if value.shape != shape or value.dtype.kind not in "fiub" or not np.isfinite(value).all():
            raise ValueError(f"Invalid shape, numeric type or nonfinite native array: {key}")
    if (arrays["move_index"].dtype.kind not in "iu" or np.any(arrays["move_index"] < -1)
            or arrays["move_index"][0] not in (-1, 0)
            or np.any(np.diff(arrays["move_index"].astype(np.int64)) < 0)
            or np.any(np.diff(arrays["move_index"].astype(np.int64)) > 1)):
        raise ValueError("move_index must be sequential integers, with optional -1 source rows")
    if not np.isin(arrays["eq_active"], (0, 1)).all():
        raise ValueError("eq_active must contain only literal boolean activation values")
    if "phase" in arrays and (arrays["phase"].shape != (count,) or arrays["phase"].dtype.kind not in "USiu"):
        raise ValueError("phase must be a saved string or integer vector, not object data")
    gaps = np.diff(times)
    if (np.any(times < 0) or np.any(gaps < 0)
            or not np.allclose(times / dt, np.rint(times / dt), rtol=0., atol=1e-6)):
        raise ValueError("time_s must be monotonic on the native timestep grid")
    if np.any(gaps > .05 + 1e-10):
        raise ValueError("Native sample spacing exceeds 0.05 seconds")
    for index in np.flatnonzero(gaps == 0):
        if any(not np.array_equal(arrays[key][index], arrays[key][index + 1]) for key in STATE_FIELDS):
            raise ValueError("Changed native state at a duplicate timestamp")
    changes = np.flatnonzero(np.diff(arrays["move_index"]) != 0) + 1
    if any(times[index] - times[index - 1] > dt + 1e-10 for index in changes):
        raise ValueError("Missing adjacent native samples at a move boundary")
    if "source_time_s" in metadata and metadata["source_time_s"] != float(times[0]):
        raise ValueError("Source boundary does not match the first saved time_s")
    boundaries = metadata.get("move_boundaries", [])
    if not isinstance(boundaries, list):
        raise ValueError("move_boundaries must be a list")
    starts = [0, *changes.tolist()]
    for boundary in boundaries:
        if (not isinstance(boundary, dict) or not any(
                boundary.get("time_s") == float(times[index])
                and boundary.get("move_index") == int(arrays["move_index"][index]) for index in starts)):
            raise ValueError("Recorded move boundary is missing from the native trajectory")
    for joint in range(model.njnt):
        kind, address = model.jnt_type[joint], model.jnt_qposadr[joint]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            address += 3
        elif kind != mujoco.mjtJoint.mjJNT_BALL:
            continue
        norms = np.linalg.norm(arrays["qpos"][:, address:address + 4], axis=1)
        if not np.allclose(norms, 1., rtol=0., atol=1e-6):
            raise ValueError("Recorded qpos contains a non-unit quaternion; no pose repair")
    for value in arrays.values():
        value.flags.writeable = False
    identity = {"input": str(directory), "record_sha256": _sha256(record_path),
                "model_xml_sha256": xml_sha, "trajectory_sha256": trajectory_sha,
                "trajectory_hash_checked_against_metadata": "trajectory_sha256" in metadata}
    return model, arrays, metadata, identity


def frame_cursor(times, fps):
    """Uniform 1x cursors and exact floor indices, including rightmost ties."""
    if not math.isfinite(fps) or not 1 <= fps <= 60:
        raise ValueError("fps must be finite and between 1 and 60")
    duration = float(times[-1] - times[0])
    # Snap only the frame COUNT near an integer, never a sampling cursor.
    ticks = duration * fps
    if math.isclose(ticks, round(ticks), rel_tol=0., abs_tol=1e-9):
        ticks = float(round(ticks))
    cursors = float(times[0]) + np.arange(math.floor(ticks) + 1) / fps
    indices = np.searchsorted(times, cursors, side="right") - 1
    return cursors, indices


def _copy_state(mujoco, model, display, arrays, index):
    for key in STATE_FIELDS:
        getattr(display, key)[:] = arrays[key][index]
    display.time = float(arrays["time_s"][index])
    mujoco.mj_kinematics(model, display)
    mujoco.mj_comPos(model, display)
    mujoco.mj_camlight(model, display)
    if (display.time != arrays["time_s"][index] or any(
            not np.array_equal(getattr(display, key), arrays[key][index]) for key in STATE_FIELDS)):
        raise ValueError("Display state differs from the selected literal native sample")


def _camera(mujoco, model, arrays, scene_width, height):
    """Sweep every saved pose, including endpoints, with compiled geom radii."""
    moving = np.zeros(model.nbody, dtype=bool)
    for body in range(1, model.nbody):
        moving[body] = moving[model.body_parentid[body]] or model.body_dofnum[body] > 0
    geoms = np.flatnonzero(moving[model.geom_bodyid] & (model.geom_rgba[:, 3] > 0))
    if not len(geoms):
        raise ValueError("No visible moving geometry for whole-trajectory framing")
    scratch = mujoco.MjData(model)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    radii = model.geom_rbound[geoms, None]
    for index in range(len(arrays["time_s"])):
        _copy_state(mujoco, model, scratch, arrays, index)
        centers = scratch.geom_xpos[geoms]
        lo = np.minimum(lo, (centers - radii).min(axis=0))
        hi = np.maximum(hi, (centers + radii).max(axis=0))
    radius = float(np.linalg.norm((hi - lo) / 2.))
    half_fov = math.radians(float(model.vis.global_.fovy) / 2.)
    limiting_fov = min(half_fov, math.atan(math.tan(half_fov) * scene_width / height))
    distance = radius * 1.12 / math.sin(limiting_fov)
    if not np.isfinite([*lo, *hi, distance]).all() or distance <= 0:
        raise ValueError("Invalid whole-trajectory camera bounds")
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (lo + hi) / 2.
    camera.distance, camera.azimuth, camera.elevation = distance, 135., -8.
    return camera, {"minimum_world_m": lo.tolist(), "maximum_world_m": hi.tolist(),
                    "lookat_world_m": camera.lookat.tolist(), "distance_m": distance,
                    "azimuth_deg": 135., "elevation_deg": -8., "framing_margin_factor": 1.12,
                    "fixed_over_entire_recording": True, "saved_poses_swept": len(arrays["time_s"])}


def _compose(scene, arrays, metadata, index, cursor, width, height):
    """Independent sidebar, with no contact/force conclusions from display data."""
    image = Image.new("RGB", (width, height), (15, 22, 32))
    image.paste(scene, (0, 0))
    draw = ImageDraw.Draw(image)
    font, title = ImageFont.load_default(size=18), ImageFont.load_default(size=24)
    x, room, y = scene.width + 22, width - scene.width - 44, 24
    draw.line((scene.width, 0, scene.width, height), fill=(69, 89, 111), width=2)

    def text(value, color=(219, 228, 238), selected=font):
        nonlocal y
        # Metadata is displayed literally in ASCII, never executed or synthesized.
        value = " ".join(str(value).encode("ascii", "backslashreplace").decode("ascii").split())
        line = ""
        for character in value:
            if line and draw.textlength(line + character, font=selected) > room:
                head, tail = line.rsplit(" ", 1) if " " in line else (line, "")
                draw.text((x, y), head, font=selected, fill=color)
                y += selected.size + 6
                line = tail
            line += character
        draw.text((x, y), line, font=selected, fill=color)
        y += selected.size + 12
        if y > height - 12:
            raise ValueError("Recorded labels exceed the reserved sidebar")

    text("Native Skill Sequence", selected=title)
    text(SAMPLING, (147, 190, 230))
    text(f"Native elapsed {cursor - arrays['time_s'][0]:.3f} s | Speed 1x")
    text(f"Saved time {arrays['time_s'][index]:.3f} s")
    move = int(arrays["move_index"][index])
    total = int(arrays["move_index"].max()) + 1
    text("Settled source" if move == -1 else f"Move {move + 1} / {total}")
    if "phase" in arrays:
        text(f"Saved phase: {arrays['phase'][index]}")
    text("Controller: experimental", (255, 190, 122))
    text(f"Mode: {metadata.get('controller_mode', 'not recorded')}")
    text(f"Profile: {metadata.get('profile_name', 'not recorded')}")
    text(f"Recorded outcome: {metadata.get('status', 'not recorded')}")
    text(f"Eq active: {int(np.count_nonzero(arrays['eq_active'][index]))} / "
         f"{arrays['eq_active'].shape[1]}", (100, 174, 255))
    text("Eq activation is not capture or force evidence.")
    text("Display only; forces not recomputed. No physics or humanlike-motion certification.")
    return image


def _video_timing(path, fps, frame_count, native_duration, width, height):
    probe = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name,pix_fmt,width,height,avg_frame_rate,"
                            "r_frame_rate,nb_read_frames,duration", "-of", "json", str(path)],
                           check=True, capture_output=True, text=True)
    try:
        stream, = json.loads(probe.stdout)["streams"]
        rates = [int(a) / int(b) for a, b in (stream[key].split("/") for key in
                                             ("avg_frame_rate", "r_frame_rate"))]
        duration, decoded = float(stream["duration"]), int(stream["nb_read_frames"])
        valid = (stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
                 and (stream["width"], stream["height"]) == (width, height)
                 and decoded == frame_count and all(math.isclose(rate, fps, rel_tol=0., abs_tol=1e-8) for rate in rates)
                 and math.isclose(duration, frame_count / fps, rel_tol=0., abs_tol=1e-5)
                 and abs(duration - native_duration) <= 1. / fps + 1e-5)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError("Invalid ffprobe decoded video stream") from error
    if not valid:
        raise ValueError("Encoded video fails native 1x duration, codec, size or decoded frame-count alignment")
    return {"verified": True, "ffprobe": stream, "decoded_frame_count": decoded,
            "native_duration_s": native_duration, "encoded_duration_s": duration,
            "duration_error_s": duration - native_duration, "maximum_duration_error_s": 1. / fps,
            "playback_speed": 1.}


def render_sequence(input_dir, output, *, width=1280, height=720, fps=30., check=False,
                    scene_only=False, view="rear", shared_camera=None):
    """Check the complete display stream without GL, or export one MP4 and endpoints."""
    import mujoco

    azimuths = {"rear": 135., "side": 0., "front": 315.}
    if view not in azimuths:
        raise ValueError("view must be rear, side or front")
    if width < 1280 or height < 720 or width % 2 or height % 2:
        raise ValueError("Use an even resolution of at least 1280x720")
    output = Path(output)
    artifacts = {"video": output, "report": output.with_suffix(".json"),
                 "first": output.with_name(output.stem + "_first.png"),
                 "final": output.with_name(output.stem + "_final.png")}
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output must be an .mp4 path")
    for path in artifacts.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refuse to overwrite existing output: {path}")
    model, arrays, metadata, identity = load_recording(input_dir)
    hidden_geoms = []
    if view == "front":
        # The high-reach fixture calls its wall bench_wall, not wall_main.
        # Alpha changes belong only to this freshly loaded display model.
        for geom in range(model.ngeom):
            name = model.geom(geom).name
            if name and (name.startswith("wall_") or name == "bench_wall_geom"):
                model.geom_rgba[geom, 3] = 0.
                hidden_geoms.append(name)
    cursors, indices = frame_cursor(arrays["time_s"], fps)
    scene_width = width if scene_only else width * 3 // 4
    camera, framing = _camera(mujoco, model, arrays, scene_width, height)
    camera.azimuth = framing["azimuth_deg"] = azimuths[view]
    recording_bounds = None
    if shared_camera is not None:
        vectors = ("minimum_world_m", "maximum_world_m", "lookat_world_m")
        scalars = ("distance_m", "azimuth_deg", "elevation_deg", "framing_margin_factor")
        if not isinstance(shared_camera, dict) or set(shared_camera) != set((*vectors, *scalars)):
            raise ValueError("Invalid shared_camera schema")
        for key in (*vectors, *scalars):
            value = shared_camera[key]
            values = value if key in vectors else [value]
            if (not isinstance(values, (list, tuple)) or (key in vectors and len(values) != 3)
                    or any(type(v) not in (float, int) or not math.isfinite(v) for v in values)):
                raise ValueError("shared_camera values must be finite numeric vectors/scalars")
        lo, hi, lookat = (np.asarray(shared_camera[key]) for key in vectors)
        distance, azimuth, elevation, margin = (shared_camera[key] for key in scalars)
        half_fov = math.radians(float(model.vis.global_.fovy) / 2.)
        limiting_fov = min(half_fov, math.atan(math.tan(half_fov) * scene_width / height))
        radius = float(np.linalg.norm((hi - lo) / 2.))
        if (np.any(lo >= hi) or not np.allclose(lookat, (lo + hi) / 2., rtol=0., atol=1e-10)
                or np.any(lo > np.asarray(framing["minimum_world_m"]) + 1e-10)
                or np.any(hi < np.asarray(framing["maximum_world_m"]) - 1e-10)):
            raise ValueError("shared_camera bounds must cover every saved pose and use their union center")
        if (azimuth != azimuths[view] or not -90. <= elevation <= 90. or margin < 1.
                or distance <= 0. or not 0. < limiting_fov < math.pi / 2.
                or distance + 1e-10 < radius * margin / math.sin(limiting_fov)
                or distance - radius <= model.vis.map.znear * model.stat.extent):
            raise ValueError("shared_camera view/frustum does not frame the complete union bounds")
        recording_bounds = {key: framing[key] for key in vectors[:2]}
        camera.lookat[:] = lookat
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        framing.update({key: shared_camera[key].copy() if isinstance(shared_camera[key], list)
                        else shared_camera[key] for key in (*vectors, *scalars)})
    display = mujoco.MjData(model)
    duration = float(arrays["time_s"][-1] - arrays["time_s"][0])
    report = {"format_version": FORMAT, "input_identity": identity, "record_metadata": metadata,
              "sampling": SAMPLING, "physics_steps_executed": 0, "dynamics_replayed": False,
              "forces_recomputed": False, "physics_certified": False, "controller_experimental": True,
              "check_only": check, "resolution": [width, height], "fps": fps,
              "scene_viewport": [0, 0, scene_width, height],
              "sidebar": None if scene_only else [scene_width, 0, width - scene_width, height],
              "camera": framing, "native_duration_s": duration, "video_time_offset_s": float(arrays["time_s"][0]),
              "frame_count": len(indices), "frame_cursor_time_s": cursors.tolist(),
              "native_sample_indices": indices.tolist(), "saved_state_time_s": arrays["time_s"][indices].tolist(),
              "maximum_sample_age_s": float(np.max(cursors - arrays["time_s"][indices])),
              "terminal_sample_in_video": int(indices[-1]) == len(arrays["time_s"]) - 1,
              "endpoint_note": "Exact endpoints are separate PNGs; video ticks never substitute a future state.",
              "planned_duration_s": len(indices) / fps, "video_alignment": None, "artifacts": {}}
    if shared_camera is not None:
        report.update(shared_camera=True, recording_pose_bounds=recording_bounds)
    if scene_only or view != "rear":
        report.update(scene_only=scene_only, view=view, hidden_geoms=hidden_geoms,
                      wall_visibility_reason=(
                          "Front-view occlusion removal: wall geom alpha set to zero in the freshly loaded "
                          "display model only; holds, input XML and recorded states are unchanged."
                          if view == "front" else "Wall visibility unchanged."))
    if check:
        for index in indices:
            _copy_state(mujoco, model, display, arrays, int(index))
        report["frame_cursor_fidelity_checked"] = True
        return report

    import imageio.v2 as iio
    import imageio_ffmpeg

    encoder = imageio_ffmpeg.get_ffmpeg_exe()
    codecs = subprocess.run([encoder, "-hide_banner", "-encoders"], check=True, capture_output=True, text=True)
    if not any(len(parts := line.split()) > 1 and parts[1] == "libx264" for line in codecs.stdout.splitlines()):
        raise ValueError("imageio FFmpeg does not provide the required libx264 encoder")
    if not Path("/usr/bin/ffprobe").is_file():
        raise ValueError("/usr/bin/ffprobe is required for decoded frame-count verification")
    # Framebuffer/clipping changes also belong only to the display model, never XML.
    model.vis.global_.offwidth = max(scene_width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height, model.vis.global_.offheight)
    model.vis.map.zfar = max(model.vis.map.zfar, camera.distance * 4. / model.stat.extent)
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
    options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
    options.flags[mujoco.mjtVisFlag.mjVIS_CONSTRAINT] = False
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve every artifact exclusively before imageio/Pillow open them for writing.
    for key, path in artifacts.items():
        if key == "report":
            continue
        with path.open("xb"):
            pass
    renderer = mujoco.Renderer(model, width=scene_width, height=height)
    try:
        def frame(index, cursor):
            _copy_state(mujoco, model, display, arrays, int(index))
            renderer.update_scene(display, camera=camera, scene_option=options)
            scene = Image.fromarray(renderer.render().copy())
            return scene if scene_only else _compose(scene, arrays, metadata, int(index), float(cursor), width, height)

        with iio.get_writer(str(output), fps=fps, codec="libx264", pixelformat="yuv420p", quality=8,
                            macro_block_size=1, ffmpeg_params=["-threads", "2"]) as writer:
            for cursor, index in zip(cursors, indices):
                writer.append_data(np.asarray(frame(index, cursor)))
        for label, index in (("first", 0), ("final", len(arrays["time_s"]) - 1)):
            frame(index, arrays["time_s"][index]).save(artifacts[label])
    finally:
        renderer.close()
    report["video_alignment"] = _video_timing(output, fps, len(indices), duration, width, height)
    report["frame_cursor_fidelity_checked"] = True
    report["artifacts"] = {key: str(path) for key, path in artifacts.items()}
    with artifacts["report"].open("x", encoding="ascii") as file:
        file.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--check", action="store_true", help="validate every frame cursor without GL or writing artifacts")
    parser.add_argument("--scene-only", action="store_true", help="use the full viewport without a sidebar")
    parser.add_argument("--view", choices=("rear", "side", "front"), default="rear")
    args = parser.parse_args(argv)
    output = args.output.absolute()
    if not output.resolve().is_relative_to((ROOT / "outputs").resolve()):
        parser.error("Output must be beneath this worktree's outputs directory")
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        report = render_sequence(args.input, output, width=args.width, height=args.height, fps=args.fps,
                                 check=args.check, scene_only=args.scene_only, view=args.view)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"render_skill_sequence: {error}\n")
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
