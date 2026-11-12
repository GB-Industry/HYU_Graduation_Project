"""Display-only Stage1 export, called by a fresh supervised video_export worker.

run(c, budget, output, supervisor) returns the report (including boolean complete)
for stage1_worker to return and dispatch to seal as result.json. It never writes
result.json itself. Successful exports contain comparison.mp4 and, only for a
recorded full-horizon valid PPO world, learned-only.mp4. No CLI or rollout.

The default remains six seconds/rear/unprefixed. GPU arrays use a shared .02s
clock and a world axis; Native arrays have no world axis and retain their original
clock, including 2.5 s preparation. Native's default scored window is [2.5, 8.5].
Sealed hashes are supervisor-owned, not physics evidence.
Only recorded qpos/qvel/ctrl/eq_active are copied to display scratch data; force,
contact, reward and dynamics quantities are neither copied nor reconstructed.
"""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
import shutil
import stat
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np

FPS = 30
SIZE = 480
HEADER = 60
HORIZON = 6.
PREPARATION = 2.5
HEADROOM_S = 10.  # In addition to the supervisor's five-second cleanup reserve.
FIELDS = {"qpos": 32, "qvel": 31, "ctrl": 25, "eq_active": None}


class _Stopped(RuntimeError):
    pass


def _check(budget):
    budget.check()  # Hard stops propagate; never turn them into soft completion.
    remaining = (budget._started_clock + budget.job["runtime_cap_s"] - 5.
                 - time.clock_gettime(time.CLOCK_BOOTTIME))
    if remaining <= HEADROOM_S:
        raise _Stopped("Cooperative video headroom stop before hard cleanup deadline")


def _regular(path, *, single_link=True):
    path = Path(path)
    info = path.lstat()
    if (path != path.resolve() or not stat.S_ISREG(info.st_mode)
            or (single_link and info.st_nlink != 1) or info.st_size == 0):
        raise ValueError("Require nonempty canonical regular input: " + str(path))
    return path


def _producer(supervisor, identity, mode, names):
    job = supervisor.get(identity)
    directory = Path(job["output"])
    if (job["id"] != identity or job["state"] != "succeeded"
            or job["config"]["mode"] != mode
            or directory != Path(supervisor.directory) / identity
            or directory != directory.resolve()):
        raise ValueError("Require sealed same-account " + mode + " producer")
    hashes = job.get("details", {}).get("files", {})
    for name in names:
        digest = hashes.get(name)
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Required input absent from sealed inventory: " + name)
        _regular(directory / name)
    return directory, {str(directory / name): hashes[name] for name in names}


def _model_xml(path):
    xml = path.read_text(encoding="utf-8")
    root = ET.fromstring(xml)
    if (root.tag != "mujoco" or any(e.tag in ("include", "plugin") or "file" in e.attrib
                                    for e in root.iter())):
        raise ValueError("Saved model.xml must be standalone MJCF without external assets/plugins")
    equality = root.find("equality")
    return xml, 0 if equality is None else len(equality)


def _trace(path, neq, budget, *, native=False, horizon_s=HORIZON):
    _check(budget)
    with np.load(path, allow_pickle=False) as archive:
        keys = ["time_s", *FIELDS] if native else ["time_s", "start_ids", *(
            arm + "_" + field for arm in ("zero", "ppo") for field in (*FIELDS, "done", "failure"))]
        if not set(keys).issubset(archive.files):
            raise ValueError("Missing required recorded trace arrays")
        arrays = {}
        for key in keys:
            _check(budget)
            arrays[key] = archive[key]
    times = arrays["time_s"]
    if (times.ndim != 1 or len(times) == 0 or times.dtype.kind not in "fi"
            or not np.isfinite(times).all() or times[0] != 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("Invalid recorded time_s clock")
    if native:
        if times[-1] > PREPARATION + horizon_s + 1e-6:
            raise ValueError("Native clock exceeds preparation plus scored horizon")
        worlds = None
    else:
        if (len(times) > math.floor((horizon_s + 1e-6) / .02) + 1
                or not np.allclose(times, np.arange(len(times)) * .02, rtol=0, atol=1e-6)):
            raise ValueError(f"GPU clock must be 0:.02:{horizon_s:g} without gaps")
        ids = arrays["start_ids"]
        if ids.ndim != 1 or not 1 <= len(ids) <= 32 or ids.dtype.kind not in "US":
            raise ValueError("start_ids must be a nonempty string world vector")
        ids = ids.astype(str)
        if any(not value.strip() for value in ids):
            raise ValueError("Empty recorded start_id")
        arrays["start_ids"] = ids
        worlds = len(ids)
    for arm in ("",) if native else ("zero_", "ppo_"):
        for field, width in FIELDS.items():
            _check(budget)
            value = arrays[arm + field]
            shape = (len(times),) + (() if native else (worlds,)) + (neq if width is None else width,)
            if (value.shape != shape or value.dtype.kind not in "fibu"
                    or not np.isfinite(value).all()):
                raise ValueError("Invalid shape/nonfinite recorded " + arm + field)
            if field == "eq_active" and not np.isin(value, (0, 1)).all():
                raise ValueError("eq_active must contain only recorded boolean flags")
            if field == "qpos" and not np.allclose(np.linalg.norm(value[..., 3:7], axis=-1), 1., atol=.003, rtol=0):
                raise ValueError("Recorded root quaternions must be unit length; never normalize for display")
        if native:
            continue
        done, failure = arrays[arm + "done"], arrays[arm + "failure"]
        if (done.shape != (len(times), worlds) or done.dtype.kind not in "biu"
                or not np.isin(done, (0, 1)).all() or np.any(np.diff(done.astype(int), axis=0) < 0)
                or failure.shape != done.shape or failure.dtype.kind not in "iu"
                or np.any(failure < 0) or np.any((failure != 0) & ~done.astype(bool))):
            raise ValueError("Invalid done/failure flags or reset inside recorded evaluation")
        for world in range(worlds):
            _check(budget)
            terminal = np.flatnonzero(done[:, world])
            if len(terminal):
                first = int(terminal[0])
                if (np.any(failure[first:, world] != failure[first, world]) or any(
                        not np.all(arrays[arm + field][first:, world] == arrays[arm + field][first, world])
                        for field in FIELDS)):
                    raise ValueError("Recorded post-terminal states must already be frozen, not fabricated")
    return arrays


def _past_indices(times, cursors):
    """Literal past sample hold, deliberately without a future-selecting epsilon."""
    return np.maximum(0, np.searchsorted(times, cursors, side="right") - 1)


def _copy_state(mujoco, panel, index):
    data, arrays = panel["data"], panel["arrays"]
    for field in FIELDS:
        getattr(data, field)[:] = arrays[field][index]
    data.time = float(arrays["time_s"][index])
    mujoco.mj_kinematics(panel["model"], data)
    mujoco.mj_camlight(panel["model"], data)


def _camera(mujoco, panels, budget, *, view="rear"):
    """Conservative actor-geom spheres, unioned across every recorded panel pose."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for panel in panels:
        model, data = panel["model"], panel["data"]
        root = model.body("climber_root").id
        if root <= 0:
            raise ValueError("Saved model lacks climber_root")
        bodies = {root}
        for body in range(root + 1, model.nbody):
            if int(model.body_parentid[body]) in bodies:
                bodies.add(body)
        geoms = [g for g in range(model.ngeom)
                 if int(model.geom_bodyid[g]) in bodies and model.geom_rgba[g, 3] > 0]
        if not geoms:
            raise ValueError("No visible actor geometry")
        radii = model.geom_rbound[geoms, None]
        if not np.isfinite(radii).all() or np.any(radii < 0):
            raise ValueError("Invalid actor bounding radii")
        for index in range(len(panel["arrays"]["time_s"])):
            _check(budget)
            _copy_state(mujoco, panel, index)
            positions = data.geom_xpos[geoms]
            lo = np.minimum(lo, np.min(positions - radii, axis=0))
            hi = np.maximum(hi, np.max(positions + radii, axis=0))
    fovy = min(float(p["model"].vis.global_.fovy) for p in panels)
    if not np.isfinite([*lo, *hi, fovy]).all() or not 0 < fovy < 180:
        raise ValueError("Invalid shared camera bounds/FOV")
    radius = max(.05, float(np.linalg.norm((hi - lo) / 2)))
    return dict(minimum_world_m=lo.tolist(), maximum_world_m=hi.tolist(),
                lookat_world_m=((lo + hi) / 2).tolist(),
                distance_m=radius * 1.12 / math.sin(math.radians(fovy / 2)),
                vertical_fov_deg=fovy, azimuth_deg={"front": 315., "side": 0., "rear": 135.}[view], elevation_deg=-8.,
                framing_margin_factor=1.12, fixed_over_entire_recording=True,
                wall_display="visible", bounds_method="union of recorded actor geom bounding spheres")


def _qualified(metrics, arrays, horizon_s=HORIZON):
    duration = float(metrics.get("duration_s", 0.))
    return (metrics["completed_horizon"] is True
            and metrics.get("physical_valid", horizon_s == HORIZON) is True
            and metrics.get("operational_abort", False) is False
            and metrics.get("success", True) is True
            and metrics.get("failure", 0) == 0
            and math.isclose(float(metrics.get("actual_duration_s", arrays["time_s"][-1])), horizon_s, rel_tol=0, abs_tol=1e-6)
            and math.isclose(float(arrays["time_s"][-1]), horizon_s, rel_tol=0, abs_tol=1e-6)
            and ((horizon_s == HORIZON and "goal_region" not in metrics) or (metrics.get("goal_region") is True
                 and duration >= horizon_s - .01
                 and metrics.get("valid_contact_s", 0.) / duration >= .999
                 and metrics.get("stable_s", 0.) / duration >= .90
                 and metrics.get("readiness_s", 0.) >= .5 - .002))
            and not np.any(arrays["failure"])
            and not np.any(arrays["done"][:-1]))


def _stable_goal_miss(metrics, arrays, horizon_s):
    duration = float(metrics.get("duration_s", 0.))
    return (metrics.get("failure") == 14 and metrics.get("goal_region") is False
            and metrics.get("operational_abort", False) is False
            and math.isclose(float(metrics.get("actual_duration_s", 0.)), horizon_s, rel_tol=0, abs_tol=1e-6)
            and duration >= horizon_s - .01
            and math.isclose(float(arrays["time_s"][-1]), horizon_s, rel_tol=0, abs_tol=1e-6)
            and metrics.get("valid_contact_s", 0.) / duration >= .999
            and metrics.get("stable_s", 0.) / duration >= .90
            and metrics.get("readiness_s", 0.) >= .5 - .002
            and not np.any(arrays["done"][:-1]) and arrays["done"][-1]
            and not np.any(arrays["failure"][:-1]) and arrays["failure"][-1] == 14)


def _headers(panel, cursor, index, matched, horizon_s=HORIZON):
    source = float(panel["arrays"]["time_s"][index])
    frozen = cursor + panel["offset"] > source and index == panel["last"]
    status = panel.get("status", f"VALID FULL {horizon_s:g}s" if panel["qualified"] else "INVALID / NOT QUALIFIED")
    title = panel["title"] + " | " + status
    failure = int(panel["arrays"]["failure"][index]) if "failure" in panel["arrays"] else 0
    clock = f"score {cursor:.3f}s | recorded {source:.3f}s"
    if frozen:
        clock += " | FROZEN" + (f" FAILURE {failure}" if failure else " END/TERMINAL")
    elif failure:
        clock += f" | FAILURE {failure}"
    note = ("Cross-backend Native hybrid; NOT bit-matched" if panel["name"] == "native" else
            "Zero rates = scripted stance prior; NOT Native" if panel["name"] == "zero" else
            "Matched Native panel; cross-backend, NOT bit-matched" if matched else
            "No matched Native hybrid comparison available")
    if panel.get("wall_hidden"):
        note = "WALL HIDDEN (DISPLAY ONLY) | " + note
    return [title, clock, note]


def _frames(mujoco, panels, camera, cursors, budget, *, matched_native=False, horizon_s=HORIZON):
    _check(budget)
    from PIL import Image, ImageDraw, ImageFont

    view, options = mujoco.MjvCamera(), mujoco.MjvOption()
    view.lookat[:] = camera["lookat_world_m"]
    view.distance, view.azimuth, view.elevation = camera["distance_m"], camera["azimuth_deg"], camera["elevation_deg"]
    options.sitegroup[:] = 0
    font = ImageFont.load_default()
    for frame, cursor in enumerate(cursors):
        _check(budget)
        image = Image.new("RGB", (SIZE * len(panels), SIZE + HEADER), (16, 22, 30))
        draw = ImageDraw.Draw(image)
        for column, panel in enumerate(panels):
            _check(budget)
            index = int(panel["indices"][frame])
            _copy_state(mujoco, panel, index)
            renderer = panel["renderer"]
            renderer.update_scene(panel["data"], camera=view, scene_option=options)
            image.paste(Image.fromarray(renderer.render()), (column * SIZE, HEADER))
            for line, text in enumerate(_headers(panel, float(cursor), index, matched_native, horizon_s)):
                draw.text((column * SIZE + 8, 3 + line * 19), text, font=font,
                          fill=(218, 231, 240) if panel["qualified"] else (255, 181, 139))
        yield np.asarray(image)


def _tools(budget, report, *, query_timeout_s=2.):
    if (type(query_timeout_s) not in (int, float) or not math.isfinite(query_timeout_s)
            or not 0 < query_timeout_s <= 10.):
        raise ValueError("query_timeout_s must be a finite positive number <= 10")
    _check(budget)
    # Resolve the bundled binary directly: discovery can spawn a hidden -version
    # child. Never use imageio's automatic codec queries while an encoder is live.
    import imageio_ffmpeg
    from imageio_ffmpeg._definitions import FNAME_PER_PLATFORM, get_platform

    # Package-manager hard links are harmless for read-only tools. Writable
    # evidence still requires a single link, and tool bytes are recorded here.
    encoder = _regular(Path(imageio_ffmpeg.__file__).parent / "binaries" / FNAME_PER_PLATFORM[get_platform()], single_link=False)
    probe = shutil.which("ffprobe")
    if probe is None:
        raise ValueError("ffprobe is required for sequential decoded timing verification")
    probe = _regular(Path(probe).resolve(), single_link=False)
    versions = {"imageio_ffmpeg": imageio_ffmpeg.__version__}
    for name, executable in (("ffmpeg", encoder), ("ffprobe", probe)):
        _check(budget)
        with executable.open("rb") as stream:
            report.setdefault("tool_sha256", {})[str(executable)] = hashlib.file_digest(stream, "sha256").hexdigest()
        command = [str(executable), "-version"]
        report["commands"].append(command)
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=query_timeout_s)
        versions[name] = result.stdout.splitlines()[0]
    report["versions"] = versions
    return str(encoder), str(probe)


def _encode(path, frames, width, encoder, budget, report):
    """One imageio-ffmpeg bundled encoder child; no discovery/query children."""
    _check(budget)
    command = [encoder, "-n", "-threads", "1", "-f", "rawvideo", "-vcodec", "rawvideo",
               "-s", f"{width}x{SIZE + HEADER}", "-pix_fmt", "rgb24", "-r", str(FPS),
               "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
               "-v", "error", "-threads", "1", "-filter_threads", "1", "-filter_complex_threads", "1", str(path)]
    report["commands"].append(command)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    try:
        for frame in frames:
            _check(budget)
            if frame.shape != (SIZE + HEADER, width, 3) or frame.dtype != np.uint8:
                raise ValueError("Invalid RGB encoder frame")
            process.stdin.write(frame.tobytes())
        _check(budget)
        process.stdin.close()
        if process.wait(timeout=2.) != 0:
            raise ValueError("FFmpeg encoder failed")
    finally:
        # Only bounded cleanup follows a hard stop. In particular, no probe,
        # source hashing, camera pass or additional video runs here.
        if process.poll() is None:
            process.kill()
        try:
            process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        process.wait(timeout=1.)


def _probe(path, width, count, probe, budget, report, *, query_timeout_s=2.):
    if (type(query_timeout_s) not in (int, float) or not math.isfinite(query_timeout_s)
            or not 0 < query_timeout_s <= 10.):
        raise ValueError("query_timeout_s must be a finite positive number <= 10")
    _check(budget)
    command = [probe, "-v", "error", "-threads", "1", "-count_frames", "-select_streams", "v:0",
               "-show_entries", "stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,duration",
               "-of", "json", str(path)]
    report["commands"].append(command)
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=query_timeout_s)
    stream, = json.loads(result.stdout)["streams"]
    rates = [float(a) / float(b) for a, b in (stream[k].split("/") for k in ("avg_frame_rate", "r_frame_rate"))]
    if (int(stream["nb_read_frames"]) != count or stream["width"] != width or stream["height"] != SIZE + HEADER
            or stream["codec_name"] != "h264" or stream["pix_fmt"] != "yuv420p"
            or not all(math.isclose(rate, FPS, abs_tol=1e-8) for rate in rates)
            or not math.isclose(float(stream["duration"]), count / FPS, abs_tol=1e-5)):
        raise ValueError("Encoded frame count/duration/rate/resolution verification failed")
    return dict(path=str(path), resolution=[width, SIZE + HEADER], frame_count=count,
                encoded_duration_s=float(stream["duration"]), ffprobe=stream, verified=True)


def run(c, budget, output, supervisor, *, horizon_s=HORIZON, view="rear", artifact_prefix="") -> dict:
    """Export report API. Malformed inputs/hard stops raise; headroom returns incomplete.

    Requires Stage1 WorkerBudget (check, job, _started_clock) and Supervisor
    (directory, integrity, get). Counters are never charged. Partial files on a
    stopped/failed attempt are diagnostic only, never qualified video artifacts.
    Rendering cannot certify physics or compare cross-backend force/effort rates.
    Opt-in horizon/view/prefix do not mutate defaults or redirect the job output.
    """
    if type(horizon_s) not in (int, float) or not math.isfinite(horizon_s) or not .5 <= horizon_s <= 30.:
        raise ValueError("horizon_s must be a finite number in [0.5, 30]")
    if view not in ("front", "side", "rear"):
        raise ValueError("view must be front, side or rear")
    if not isinstance(artifact_prefix, str) or any(
            not (char.isascii() and (char.isalnum() or char in "_-")) for char in artifact_prefix):
        raise ValueError("artifact_prefix must be a filename prefix without paths")
    output = Path(output)
    if (c != budget.job["config"] or c.get("mode") != "video_export" or not c.get("trace_job")
            or c.get("updates", 0) != 0 or c.get("decisions", 0) != 0 or c.get("nworld", 1) != 1
            or output != Path(budget.job["output"]) or output != output.resolve() or not output.is_dir()):
        raise ValueError("Require the current supervised video_export config/output and trace_job")
    report = dict(complete=False, mode="video_export", horizon_s=horizon_s, view=view, artifact_prefix=artifact_prefix,
                  artifacts={}, commands=[], input_sha256={}, physics_steps_executed=0,
                  dynamics_replayed=False, forces_recomputed=False, actor_calls=0, optimizer_calls=0,
                  stats_adaptation=False,
                  fps=FPS, scene_resolution=[SIZE, SIZE], header_height=HEADER,
                  limitations=["Recorded-state kinematic display only; not new physical qualification.",
                               "30 fps literal past sample hold, no interpolation or future-state selection.",
                               f"Terminal/end states freeze visibly through the shared {horizon_s:g}-second score clock.",
                               "GPU zero rates retain the scripted stance prior; they are not measured Native hybrid rates.",
                               "Native hybrid, if matched, is cross-backend evidence, not bit-matched physics.",
                               "Native has no per-sample failure flags: invalid qualification is labeled, and only the recorded end freezes."],
                  display_changes=["Common vertical FOV and at least 480x480 display framebuffer.",
                                   "Sites hidden; no state or physical model parameter edits."])
    renderers = []
    try:
        _check(budget)
        supervisor.integrity(budget.job)
        _check(budget)
        directory, hashes = _producer(supervisor, c["trace_job"], "gpu_eval", ("model.xml", "traces.npz", "evaluation.json"))
        report["input_sha256"].update(hashes)
        xml, neq = _model_xml(directory / "model.xml")
        arrays = _trace(directory / "traces.npz", neq, budget, horizon_s=horizon_s)
        world = c.get("candidate", 0)
        if type(world) is not int or not 0 <= world < len(arrays["start_ids"]):
            raise ValueError("candidate must select a recorded GPU world")
        start_id = str(arrays["start_ids"][world])
        evaluation = json.loads((directory / "evaluation.json").read_text())
        report["evaluation_metadata"] = {key: value for key, value in evaluation.items() if key != "arms"}
        for key in ("evaluation_scope", "excluded_test_start_ids", "policy_source", "checkpoint", "perturb"):
            if key in evaluation:
                report[key] = evaluation[key]
        rest = horizon_s != HORIZON or "controller_spec" in evaluation.get("contracts", {})
        panels = []
        for arm in ("zero", "ppo"):
            metrics = evaluation.get("arms", {}).get(arm)
            if (not isinstance(metrics, list) or len(metrics) != len(arrays["start_ids"])
                    or any(not isinstance(m, dict) or type(m.get("completed_horizon")) is not bool
                           or m.get("start_id", str(arrays["start_ids"][i])) != str(arrays["start_ids"][i])
                           for i, m in enumerate(metrics))):
                raise ValueError("evaluation.json must have matching per-world metrics for both arms")
            selected = {field: arrays[arm + "_" + field][:, world] for field in (*FIELDS, "done", "failure")}
            selected["time_s"] = arrays["time_s"]
            terminal = np.flatnonzero(selected["done"])
            panels.append(dict(name=arm, title="GPU ZERO RATES" if arm == "zero" else "GPU PPO POLICY",
                               arrays=selected, xml=xml, neq=neq, offset=0., row_offset=0, metrics=metrics[world],
                               qualified=_qualified(metrics[world], selected, horizon_s),
                               last=int(terminal[0]) if len(terminal) else len(arrays["time_s"]) - 1))
            if arm == "zero" and _stable_goal_miss(metrics[world], selected, horizon_s):
                panels[-1]["status"] = "STABLE / REST GOAL MISSED"
        report.update(candidate=world, start_id=start_id, native_comparison="No Native qualification producer supplied")
        if c.get("bank_job") is not None:
            native_dir, hashes = _producer(supervisor, c["bank_job"], "native_qual",
                                          ("model.xml", "native-trace.npz", "qualification.json"))
            report["input_sha256"].update(hashes)
            native_xml, native_neq = _model_xml(native_dir / "model.xml")
            native = _trace(native_dir / "native-trace.npz", native_neq, budget, native=True, horizon_s=horizon_s)
            qualification = json.loads((native_dir / "qualification.json").read_text())
            if (not isinstance(qualification, dict) or not isinstance(qualification.get("pose_id"), str)
                    or type(qualification.get("physical_valid")) is not bool):
                raise ValueError("Invalid Native qualification pose_id/physical_valid")
            if qualification["pose_id"] != start_id:
                report["native_comparison"] = "Omitted: Native pose_id differs from selected GPU start_id; no hybrid comparison fabricated"
            elif rest and (hashes[str(native_dir / "model.xml")] != report["input_sha256"][str(directory / "model.xml")]
                    or not isinstance(evaluation.get("contracts", {}).get("fixture"), str)
                    or qualification.get("fixture") != evaluation["contracts"]["fixture"]
                    or not isinstance(qualification.get("controller"), dict)
                    or not qualification["controller"]
                    or qualification["controller"] != evaluation.get("contracts", {}).get("controller_spec")):
                report["native_comparison"] = "Omitted: Native model.xml hash, fixture or actual controller descriptor differs/missing; pose_id alone is insufficient"
            elif native["time_s"][-1] <= PREPARATION:
                report["native_comparison"] = "Omitted: Native trace ended during 2.5s preparation; no scored hybrid comparison"
            else:
                first = int(_past_indices(native["time_s"], [PREPARATION])[0])
                native = {key: value[first:] for key, value in native.items()}
                valid = qualification["physical_valid"] and math.isclose(
                    float(native["time_s"][-1]), PREPARATION + horizon_s, rel_tol=0, abs_tol=1e-6)
                panels.append(dict(name="native", title="NATIVE HYBRID", arrays=native, xml=native_xml,
                                   neq=native_neq, offset=PREPARATION, row_offset=first, qualified=valid,
                                   metrics=qualification, last=len(native["time_s"]) - 1))
                report["native_comparison"] = ("Matched pose_id, model.xml hash, fixture and actual controller descriptor; " if rest else "Matched pose_id; ") + "Native hybrid scored after 2.5s preparation; cross-backend, NOT bit-matched"
        _check(budget)
        # These are the only backend imports: no actor, fixture, optimizer or GPU env.
        import mujoco

        models = {}
        hidden_geoms = []
        for panel in panels:
            _check(budget)
            if panel["xml"] not in models:
                models[panel["xml"]] = mujoco.MjModel.from_xml_string(panel["xml"])
                if view == "front":
                    model = models[panel["xml"]]
                    for geom in range(model.ngeom):
                        name = model.geom(geom).name
                        if name and (name.startswith("wall_") or name == "bench_wall_geom"):
                            model.geom_rgba[geom, 3] = 0.
                            hidden_geoms.append(name)
            model = models[panel["xml"]]
            if (model.nq, model.nv, model.nu, model.neq) != (32, 31, 25, panel["neq"]):
                raise ValueError("Saved XML dimensions do not match recorded trace")
            _check(budget)
            panel.update(model=model, data=mujoco.MjData(model), wall_hidden=bool(hidden_geoms))
        camera = _camera(mujoco, panels, budget, view=view)
        report["hidden_geoms"] = sorted(set(hidden_geoms))
        if hidden_geoms:
            camera["wall_display"] = "hidden in display model only"
        report["display_changes"].append(
            "Front-view occlusion removal: wall alpha zero in freshly loaded DISPLAY MODEL ONLY; input model.xml and holds unchanged."
            if hidden_geoms else "Wall alpha unchanged.")
        duration = max(horizon_s, *(float(p["arrays"]["time_s"][-1]) - p["offset"] for p in panels))
        cursors = np.arange(math.floor(duration * FPS) + 1) / FPS
        if cursors[-1] < duration:
            cursors = np.append(cursors, duration)  # Preserve even a float32 final timestamp, never round it into the future.
        for panel in panels:
            panel["indices"] = np.minimum(panel["last"], _past_indices(panel["arrays"]["time_s"], cursors + panel["offset"]))
        report.update(camera=camera, frame_cursor_s=cursors.tolist(), panels=[dict(
            name=p["name"], qualified=p["qualified"], metrics=p["metrics"], time_offset_s=p["offset"],
            status=p.get("status", f"VALID FULL {horizon_s:g}s" if p["qualified"] else "INVALID / NOT QUALIFIED"),
            recorded_indices=(p["indices"] + p["row_offset"]).tolist(), recorded_time_s=p["arrays"]["time_s"][p["indices"]].tolist(),
            terminal_index=p["last"] + p["row_offset"]) for p in panels],
            learned_only_eligible=panels[1]["qualified"],
            timing_note="1x clock; final endpoint frame adds at most two 30fps frame periods; freezes are annotated")
        encoder, probe = _tools(budget, report)
        report["versions"]["mujoco"] = mujoco.__version__
        for model in models.values():
            _check(budget)
            model.vis.global_.fovy = camera["vertical_fov_deg"]
            model.vis.global_.offwidth = max(SIZE, model.vis.global_.offwidth)
            model.vis.global_.offheight = max(SIZE, model.vis.global_.offheight)
            renderer = mujoco.Renderer(model, height=SIZE, width=SIZE)
            renderers.append((model, renderer))
        for panel in panels:
            panel["renderer"] = next(r for model, r in renderers if model is panel["model"])
        exports = [("comparison.mp4", panels)]
        if panels[1]["qualified"]:
            exports.append(("learned-only.mp4", [panels[1]]))
        for name, selected in exports:
            _check(budget)
            name = artifact_prefix + name
            path, width = output / name, SIZE * len(selected)
            if path.exists() or path.is_symlink():
                raise ValueError("Refuse to overwrite video output")
            _encode(path, _frames(mujoco, selected, camera, cursors, budget,
                                  matched_native=any(p["name"] == "native" for p in panels), horizon_s=horizon_s),
                    width, encoder, budget, report)
            report["artifacts"][name] = _probe(path, width, len(cursors), probe, budget, report)
        _check(budget)
        report["complete"] = True
    except _Stopped as exc:
        report.update(stop_reason=str(exc), artifacts={})
    finally:
        for _, renderer in reversed(renderers):
            renderer.close()
    return report
