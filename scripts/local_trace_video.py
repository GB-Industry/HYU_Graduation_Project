#!/usr/bin/env python3
"""Saved-state display only; Runner owns exclusivity, deadlines and child cleanup.

run(config, output_directory) returns/writes video.json, three <view>.mp4 files
and contact-sheet.png (pre-encode RGB, not decoded/pixel-verified evidence).
CLI: python -B scripts/local_trace_video.py --config CONFIG.json --output DIR
Config: trace, model_xml (paths relative to cwd), world_index=0, label="trace",
fps=15 (or 20), width=640, height=480. Optional task supplies missing annotation;
otherwise read the adjacent environment.json (GPU) or qualification.json (Native).
Supports unprefixed local GPU NPZ and rich Native JSONL snapshots, not rollouts.
Dependencies: NumPy, MuJoCo, Pillow, imageio, imageio-ffmpeg. No policy imports.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

VIEWS = ("behind_climber", "rear_oblique", "side")
FIELDS = dict(qpos=32, qvel=31, ctrl=25, eq_active=None)
METRICS = ("active_contacts", "contact_forces", "phase", "current_hold_ids", "hand_active_counts",
           "actor_bounds_min_world_m", "actor_bounds_max_world_m", "landmarks_world_m")
HEADER = 108


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load(path, world):
    rows, total = [], 0
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            qpos = archive["qpos"]
            if qpos.ndim != 3 or not 0 <= world < qpos.shape[1]:
                raise ValueError("world_index must select a recorded NPZ world (T,N,width)")
            arrays = {"time_s": archive["time_s"]}
            for key in (*FIELDS, "done", "failure", *("metric_" + k for k in METRICS)):
                if key not in archive.files and key not in FIELDS:
                    continue
                value = qpos if key == "qpos" else archive[key]
                if value.ndim < 2 or value.shape[:2] != qpos.shape[:2]:
                    raise ValueError("Invalid recorded time/world axes: " + key)
                arrays[key] = value[:, world]
            if arrays["time_s"].shape != (len(qpos),):
                raise ValueError("time_s must be a shared vector")
            rows = [dict(source_index=i, **{k: a[i] for k, a in arrays.items()}) for i in range(len(qpos))]
            total = len(rows)
            if "done" in arrays and np.any(arrays["done"]):
                rows = rows[:int(np.flatnonzero(arrays["done"])[0])+1]
    elif path.suffix == ".jsonl":
        if world != 0:
            raise ValueError("Native JSONL has only world_index=0")
        with path.open() as stream:
            for total, line in enumerate(stream, 1):
                saved = json.loads(line)
                pose = next((p for p in ("endpoint", "actual", "pre") if p + "_qpos" in saved), None)
                if pose is None:
                    continue  # Compact intervals have no literal pose; never reconstruct one.
                row = dict(source_index=total - 1, time_s=saved["native_start_s" if pose == "pre" else "native_end_s"],
                    qpos=saved[pose + "_qpos"], qvel=saved[pose + "_qvel"],
                    ctrl=saved["ctrl"], eq_active=saved["eq_active"], stop_reason=saved.get("stop_reason", ""))
                sample = saved.get("endpoint", {}) if pose == "endpoint" else {}
                for key, source in (("active_contacts", "support_valid"), ("contact_forces", "external_world_on_actor_N"),
                                    ("current_hold_ids", "active_hold_ids"), ("hand_active_counts", "hand_active_counts")):
                    if source in sample:
                        row["metric_" + key] = sample[source]
                if "phase" in saved:
                    row["metric_phase"] = saved["phase"]
                rows.append(row)
    else:
        raise ValueError("trace must be .npz or .jsonl")
    if not rows:
        raise ValueError("No literal saved states")
    for key, width in FIELDS.items():
        values = np.asarray([r[key] for r in rows])
        if (values.ndim != 2 or width is not None and values.shape[1] != width
                or values.dtype.kind not in "fibu" or not np.isfinite(values).all()):
            raise ValueError("Invalid literal state: " + key)
        if key == "eq_active" and not np.isin(values, (0, 1)).all():
            raise ValueError("eq_active must contain literal boolean flags")
        if key == "qpos" and not np.allclose(np.linalg.norm(values[:, 3:7], axis=1), 1., atol=.003, rtol=0):
            raise ValueError("Invalid quaternion; display must not normalize qpos")
    times = np.asarray([r["time_s"] for r in rows])
    if times.shape != (len(rows),) or times.dtype.kind not in "fiu" or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid/nonincreasing recorded time_s")
    for row in rows:
        for key in (k for k in row if k.startswith("metric_")):
            value = np.asarray(row[key])
            if value.dtype.kind in "fiu" and not np.isfinite(value).all():
                raise ValueError("Nonfinite recorded " + key)
        for key, shapes, kinds in (("active_contacts", ((), (4,)), "biu"), ("contact_forces", ((), (4, 3)), "fiu"),
                ("actor_bounds_min_world_m", ((3,),), "fiu"), ("actor_bounds_max_world_m", ((3,),), "fiu"),
                ("landmarks_world_m", ((6, 3),), "fiu"), ("hand_active_counts", ((2,),), "biu")):
            if "metric_" + key in row:
                value = np.asarray(row["metric_" + key])
                if value.shape not in shapes or value.dtype.kind not in kinds:
                    raise ValueError("Invalid recorded metric shape/type: " + key)
                if key == "active_contacts" and (np.any(value < 0) or np.any(value > (4 if value.ndim == 0 else 1))):
                    raise ValueError("active_contacts must be a count 0..4 or four flags")
    return rows, times, total


def _copy(mj, model, data, row):
    for field in FIELDS:
        getattr(data, field)[:] = row[field]
    data.time = float(row["time_s"])
    mj.mj_kinematics(model, data)
    mj.mj_camlight(model, data)


def _cameras(mj, model, data, rows, xml, width, height):
    # Load the pure geometry module without boulder_v1's eager engine imports.
    spec = importlib.util.spec_from_file_location("_local_trace_camera",
        Path(__file__).resolve().parents[1] / "src/boulder_v1/evaluation_camera.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    static, bodies = api._xml_geometry(xml)
    walls, holds = [], []
    for geom, transform in static:
        name = geom.get("name", "")
        if name.startswith("geom_"):
            holds.append(dict(id=name[5:]))
        elif geom.get("type") == "box":
            # Canonical saved scenes: static non-hold boxes are wall panels.
            half = np.fromstring(geom.get("size", ""), sep=" ")
            axis = int(np.argmin(half))
            normal = transform[:3, axis]
            normal = normal * np.sign((bodies["climber_root"][:3, 3] - transform[:3, 3]) @ normal)
            walls.append(dict(id=name, geom_name=name, center=transform[:3, 3].tolist(),
                              size=half.tolist(), normal=normal.tolist()))
    bank = dict(scene=dict(walls=walls, contact_regions=holds))
    surfaces = api.wall_surfaces_from_scene(bank, xml)
    for surface in surfaces:
        surface["normal_provenance"] = "canonical static non-hold XML box thin-axis face towards XML climber_root"
    root, actor = model.body("climber_root").id, set()
    for body in range(model.nbody):
        if body == root or int(model.body_parentid[body]) in actor:
            actor.add(body)
    geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in actor and model.geom_rgba[g, 3] > 0]
    if root <= 0 or not geoms:
        raise ValueError("Require visible climber_root geometry")
    radii, lo, hi, landmarks = model.geom_rbound[geoms, None], np.full(3, np.inf), np.full(3, -np.inf), []
    for row in rows:
        _copy(mj, model, data, row)
        lo = np.minimum(lo, np.min(data.geom_xpos[geoms] - radii, axis=0))
        hi = np.maximum(hi, np.max(data.geom_xpos[geoms] + radii, axis=0))
        lo = np.minimum(lo, row.get("metric_actor_bounds_min_world_m", lo))
        hi = np.maximum(hi, row.get("metric_actor_bounds_max_world_m", hi))
        if "metric_landmarks_world_m" in row:
            points = row["metric_landmarks_world_m"]
        else:
            chest = data.geom("chest_geom")
            back = chest.xpos - chest.xmat.reshape(3, 3)[:, 1] * model.geom("chest_geom").size[1]
            points = [back, data.xpos[root], *(data.site(n + "_site").xpos for n in api.LANDMARKS[2:])]
        landmarks.append(np.array(points, copy=True))
    if holds:
        support = api.support_bounds_from_scene(bank, xml, [h["id"] for h in holds])
        lo, hi = np.minimum(lo, support["minimum_world_m"]), np.maximum(hi, support["maximum_world_m"])
    fovy = float(model.vis.global_.fovy)
    narrow = np.degrees(2 * np.arctan(np.tan(np.radians(fovy / 2)) * min(1., width / height)))
    bounds = dict(minimum_world_m=lo.tolist(), maximum_world_m=hi.tolist(), vertical_fov_deg=float(narrow))
    points = {name: np.asarray(landmarks)[:, i] for i, name in enumerate(api.LANDMARKS)}
    cameras = {view: api.camera_for_view(bounds, surfaces, points, view) for view in VIEWS}
    for camera in cameras.values():
        forward = np.asarray(camera["reconstructed_forward_world"])
        up = np.array([0., 0., 1.]) - forward * forward[2]
        camera.update(vertical_fov_deg=fovy, framing_fov_deg=float(narrow), world_up=[0., 0., 1.],
                      screen_up_world=(up / np.linalg.norm(up)).tolist())
    return cameras


def _headers(row, label, view, world, frame, cursor, task):
    def raw(key):
        return json.dumps(np.asarray(row[key]).tolist(), separators=(",", ":")) if key in row else "unavailable"
    forces = np.asarray(row["metric_contact_forces"]) if "metric_contact_forces" in row else None
    force = ("unavailable" if forces is None else f"{float(forces):.3g} (recorded scalar)" if forces.ndim == 0 else
             " ".join(f"{limb}={np.linalg.norm(f):.3g}" for limb, f in zip(("LH", "RH", "LF", "RF"), forces)))
    contacts = "Recorded active_contacts count=" if "metric_active_contacts" in row and np.ndim(row["metric_active_contacts"]) == 0 else "Recorded support LH/RH/LF/RF="
    return [f"{label} | {view} | world={world} frame={frame} sample={row['source_index']}",
        f"cursor={cursor:.3f}s recorded={row['time_s']:.3f}s phase={raw('metric_phase')} failure={raw('failure')}",
        f"task={task.get('id', task.get('operation', 'unavailable'))} selected={task.get('moving_limb', 'unavailable')} -> {task.get('target_hold', 'unavailable')}",
        contacts + raw("metric_active_contacts") + " holds=" + raw("metric_current_hold_ids"),
        "Recorded |F| N: " + force,
        "Grasp LH/RH=" + raw("metric_hand_active_counts") + " eq_active=" + raw("eq_active") + " (flags, NOT loaded contacts)",
        "Saved-state display only; no physics qualification. " + str(row.get("stop_reason", ""))]


def run(config, output):
    """No budget/supervisor API: invoke only inside the caller's owned process."""
    trace, model_path, output = Path(config["trace"]).resolve(), Path(config["model_xml"]).resolve(), Path(output).resolve()
    world, fps = config.get("world_index", 0), config.get("fps", 15)
    width, height, label = config.get("width", 640), config.get("height", 480), config.get("label", "trace")
    if (type(world) is not int or world < 0 or type(fps) is not int or fps not in (15, 20)
            or any(type(n) is not int or n % 2 or n < 128 for n in (width, height)) or height <= HEADER
            or not isinstance(label, str)):
        raise ValueError("Require world_index>=0, fps=15/20, even dimensions>=128 and a string label")
    names = [*(v + ".mp4" for v in VIEWS), "contact-sheet.png", "video.json"]
    if any((output / name).exists() or (output / name).is_symlink() for name in names):
        raise ValueError("Refuse to overwrite display artifacts")
    inputs = {str(p): _sha(p) for p in (trace, model_path)}
    sidecar = trace.parent / ("environment.json" if trace.suffix == ".npz" else "qualification.json")
    recorded_task = json.loads(sidecar.read_text()).get("task") if sidecar.exists() else None
    if sidecar.exists():
        inputs[str(sidecar)] = _sha(sidecar)
    task = config.get("task", recorded_task or {})
    if not isinstance(task, dict) or recorded_task is not None and task != recorded_task:
        raise ValueError("Task annotation must match the recorded task")
    rows, times, total = _load(trace, world)
    import mujoco as mj
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    model = mj.MjModel.from_xml_path(str(model_path))
    if (model.nq, model.nv, model.nu, model.neq) != (32, 31, 25, len(rows[0]["eq_active"])):
        raise ValueError("Saved XML dimensions differ from literal trace")
    data = mj.MjData(model)
    cameras = _cameras(mj, model, data, rows, model_path.read_text(), width, height - HEADER)
    cursors = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * fps)) + 1) / fps
    if cursors[-1] < times[-1]:
        cursors = np.append(cursors, times[-1])
    indices = np.maximum(0, np.searchsorted(times, cursors, side="right") - 1)
    keys = np.unique(np.linspace(0, len(indices) - 1, min(5, len(indices)), dtype=int)).tolist()
    sheet = Image.new("RGB", (width * len(keys), height * len(VIEWS)))
    output.mkdir(parents=True, exist_ok=True)
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height - HEADER, model.vis.global_.offheight)
    renderer = mj.Renderer(model, width=width, height=height - HEADER)
    try:
        for column, (view, facts) in enumerate(cameras.items()):
            camera, options = mj.MjvCamera(), mj.MjvOption()
            camera.lookat[:] = facts["lookat_world_m"]
            camera.distance, camera.azimuth, camera.elevation = facts["distance_m"], facts["azimuth_deg"], facts["elevation_deg"]
            options.sitegroup[:] = 0
            with imageio.get_writer(str(output / (view + ".mp4")), format="FFMPEG", fps=fps, codec="libx264",
                    macro_block_size=1, ffmpeg_log_level="error", output_params=["-threads", "1"]) as writer:
                for frame, (index, cursor) in enumerate(zip(indices, cursors)):
                    row = rows[int(index)]
                    _copy(mj, model, data, row)
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    image = Image.new("RGB", (width, height), (16, 22, 30))
                    image.paste(Image.fromarray(renderer.render()), (0, HEADER))
                    draw = ImageDraw.Draw(image)
                    for line, text in enumerate(_headers(row, label, view, world, frame, cursor, task)):
                        draw.text((4, 3 + line * 14), text, fill=(230, 230, 230))
                    writer.append_data(np.asarray(image))
                    if frame in keys:
                        sheet.paste(image, (keys.index(frame) * width, column * height))
    finally:
        renderer.close()
    with (output / "contact-sheet.png").open("xb") as stream:
        sheet.save(stream, format="PNG")
    report = dict(complete=True, inputs_sha256=inputs, trace_path=str(trace), model_xml_path=str(model_path),
        world_index=world, label=label, task=task, fps=fps, resolution=[width, height], scene_resolution=[width, height - HEADER],
        cameras=cameras, artifacts={name: str(output / name) for name in names}, source_records=total, saved_samples=len(rows),
        frame_cursor_s=cursors.tolist(), sample_indices=[rows[int(i)]["source_index"] for i in indices],
        sample_time_s=times[indices].tolist(), contact_sheet_frame_indices=keys,
        contact_sheet_source="pre-encode RGB; columns are timestamps, rows are behind/rear-oblique/side; not decoded verification",
        bounds_scope="all saved poses, including failures; visible actor spheres (head/feet), recorded bounds, all static holds/targets",
        timing="literal past sample hold, no interpolation; final endpoint included, CFR adds at most two frame periods",
        native_state_semantics="endpoint/actual pose and end clock, or literal PRE fallback; ctrl/eq_active are interval literals",
        contacts="recorded active_contacts/support_valid and forces only; eq_active never supplies contact or grasp labels",
        physics_steps_executed=0, forces_recomputed=False, actor_calls=0, physical_success_claimed=False,
        all_failed_episodes_retained=True, pixel_visibility_verified=False)
    with (output / "video.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    run(json.loads(args.config.read_text()), args.output)


if __name__ == "__main__":
    main()
