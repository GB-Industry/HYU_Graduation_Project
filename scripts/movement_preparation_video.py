"""Supervised movement718 GPU-recording display, without rollout or inference.

video(c, budget, output, supervisor) returns a report; the host seals result.json.
The host must install its Native integration fence before calling this hook.
Movement _trials saves ``ppo_*`` or ``batch-00-ppo_*`` arrays, not clocks/IDs.
Sample times below are ordinal * the sealed .02s ABI, NOT measured Native time.
Only qpos/qvel/ctrl/eq_active enter display scratch data. No display forces or
contacts are measured, and no source bank, model, account or policy is modified.
Canonical LF policy recordings also retain physical display states, unreflected.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from scripts import stage1_video as v

ARMS = ("zero", "positive", "ppo")
HORIZON, INNER_DT, FRAME_COUNT = 10., .02, 300
NATIVE_DT = .002
QUERY_TIMEOUT_S = 10.
CONTACTS = ("target_contacts_applied", "target_contacts_endpoint")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sealed(supervisor, identity, mode, names, budget, report):
    v._check(budget)
    directory, hashes = v._producer(supervisor, identity, mode, names)
    for path, expected in hashes.items():
        v._check(budget)
        with Path(path).open("rb") as stream:
            digest = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                v._check(budget)
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError("Changed sealed producer artifact: " + path)
    report["input_sha256"].update(hashes)
    return supervisor.get(identity), directory


def _panels(c, ec, evaluation, bank, path, neq, budget):
    # Only the worker's pure goal parser is reused, never its device/fixture hooks.
    from scripts import movement_preparation_worker as worker

    api = worker._goals()
    contract, spec = evaluation.get("contracts", {}), evaluation.get("goal_binding", {})
    environment = contract.get("environment", {})
    interface = ec.get("movement_action", "motor_rates")
    # Bind the declared policy frame/ABI without loading an actor or transforming
    # its commands: both recorded state formats are already physical world states.
    if any("movement_frame" in metadata for metadata in (c, ec, spec)):
        if any(metadata.get("movement_frame") != worker.CANONICAL_FRAME for metadata in (c, ec, spec)):
            raise ValueError("Require matching explicit canonical movement frame declarations")
        abi, observation = worker.CANONICAL_ABI, worker.CANONICAL_OBSERVATION
    else:
        abi, observation = worker.ABI, worker.OBSERVATION
    constraints = spec.get("physical_constraints_sha256")
    source = {key: bank[key] for key in ("layout", "fixture_metadata", "model_xml_sha256",
        "physical_parameters", "controller", "starts")}
    if (ec.get("operation") != "evaluate" or evaluation.get("complete") is not True
            or evaluation.get("stats_adaptation") is not False or evaluation.get("optimizer_updates") != 0
            or contract.get("observation", {}).get("size") != 718
            or contract.get("observation", {}).get("id") != observation
            or contract.get("observation", {}).get("goal_schema") != api.SCHEMA
            or contract.get("model_abi", {}).get("family") != worker.FAMILY
            or any(contract["model_abi"].get(key) != width for key, width in (("nq", 32), ("nv", 31), ("nu", 25)))
            or contract.get("action", {}).get("id") != abi
            or contract["action"].get("interface") != interface
            or environment.get("horizon_s") != HORIZON or environment.get("inner_period_s") != INNER_DT
            or spec.get("schema") != worker.QUALIFICATION_SCHEMA or spec.get("observation_size") != 718
            or spec.get("goal_schema") != api.SCHEMA or spec.get("controller_abi") != abi
            or spec.get("action_interface") != interface or spec.get("seed") != ec.get("seed")
            or spec.get("geometry_id") != bank["layout"]["geometry_id"]
            or spec.get("source_geometry_sha256") != _digest(source)
            or spec.get("source_controller") != bank["controller"]
            or not isinstance(constraints, str) or len(constraints) != 64
            or any(char not in "0123456789abcdef" for char in constraints)):
        raise ValueError("Require exact sealed movement718 evaluation/goal/source/clock ABI")
    world, nworld = c.get("candidate"), ec.get("nworld")
    if type(world) is not int or world < 0 or type(nworld) is not int or not 1 <= nworld <= 32:
        raise ValueError("candidate must select one recorded global world")
    maps = {}
    for arm in ARMS:
        trial = evaluation.get("arms", {}).get(arm)
        if (not isinstance(trial, dict) or not isinstance(trial.get("metrics"), list)
                or not isinstance(trial.get("status"), dict)):
            raise ValueError("Require zero/positive/PPO trials with metrics/status dictionaries")
        rows = trial["metrics"]
        if any(not isinstance(row, dict) or type(row.get("world")) is not int or row["world"] < 0 for row in rows):
            raise ValueError("Invalid recorded world rows")
        maps[arm] = {row["world"]: row for row in rows}
        if len(maps[arm]) != len(rows) or world not in maps[arm]:
            raise ValueError("Require one unique recorded candidate in every arm")
    selected = maps["ppo"][world]
    batch = selected.get("batch")
    local = selected.get("batch_world") if batch is not None else world
    catalog = worker._catalog(ec)
    goals = [api.validate_goal(goal) for goal in ec.get("movement_goals", [])]
    if (not goals or len(goals) not in (1, nworld)
            or (catalog is None) != (batch is None)
            or type(local) is not int or not 0 <= local < nworld
            or batch is not None and (type(batch) is not int or not 0 <= batch < math.ceil(len(catalog) / 2)
                or world != batch * nworld + local)):
        raise ValueError("Invalid actual catalog batch/batch_world/global world mapping")
    assigned = goals if catalog is None else catalog[2 * batch:2 * batch + 2]
    coverage = catalog or goals
    if spec.get("movement_goal_sha256") != sorted({api.goal_id(goal) for goal in coverage}):
        raise ValueError("Recorded goal catalog differs from sealed goal binding")
    selected_goal = assigned[local % len(assigned)]
    requested_catalog = worker._catalog(c)
    if requested_catalog is not None and requested_catalog != catalog:
        raise ValueError("Video catalog differs from the recorded catalog assignment")
    requested = [api.goal_id(goal) for goal in (requested_catalog or c.get("movement_goals", []))]
    if api.goal_id(selected_goal) not in requested:
        raise ValueError("Video goal differs from the selected recorded goal")
    matched = ("start_id", "target_foot", "task_goal", "scenario", "seed", "geometry_id",
        "start_state_sha256", "match_signature", "source_preparation_valid")
    panels = []
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Duplicate recorded trace arrays")
        for arm in ARMS:
            v._check(budget)
            trial = evaluation["arms"][arm]
            statuses = [trial["status"]] if batch is None else [s for s in trial.get("batch_statuses", []) if s.get("batch") == batch]
            if len(statuses) != 1:
                raise ValueError("Require exact recorded batch status")
            status = statuses[0]
            steps = status.get("actual_inner_steps")
            if (status.get("complete") is not True or type(steps) is not int or not 0 <= steps <= 500
                    or type(status.get("cooperative_headroom_stop")) is not bool
                    or status.get("horizon_executed") is not (steps == 500)):
                raise ValueError("Invalid recorded execution status/clock")
            prefix = (arm if batch is None else f"batch-{batch:02d}-{arm}") + "_"
            keys = (*v.FIELDS, "done", "failure")
            if any(prefix + key not in archive.files for key in keys):
                raise ValueError("Missing required recorded trace arrays: " + prefix)
            arrays = {}
            for key in (*keys, *("metric_" + name for name in (*CONTACTS, "duration_s")
                    if prefix + "metric_" + name in archive.files)):
                v._check(budget)
                arrays[key] = archive[prefix + key]
            count = steps + 1
            for field, width in v.FIELDS.items():
                value = arrays[field]
                if (value.shape != (count, nworld, neq if width is None else width)
                        or value.dtype.kind not in "fibu" or not np.isfinite(value).all()):
                    raise ValueError("Invalid shape/nonfinite recorded " + prefix + field)
                if field == "eq_active" and not np.isin(value, (0, 1)).all():
                    raise ValueError("Invalid recorded equality flags")
                if field == "qpos" and not np.allclose(np.linalg.norm(value[..., 3:7], axis=-1), 1., atol=.003, rtol=0):
                    raise ValueError("Recorded quaternion must be unit length; never normalize")
            done, failure = arrays["done"], arrays["failure"]
            if (done.shape != (count, nworld) or done.dtype.kind not in "biu" or not np.isin(done, (0, 1)).all()
                    or np.any(np.diff(done.astype(int), axis=0) < 0)
                    or failure.shape != done.shape or failure.dtype.kind not in "iu" or np.any(failure < 0)
                    or np.any((failure != 0) & ~done.astype(bool))):
                raise ValueError("Invalid recorded done/failure flags or reset")
            for name in CONTACTS:
                value = arrays.get("metric_" + name)
                if value is not None and (value.shape != done.shape or value.dtype.kind not in "fiu"
                        or not np.isfinite(value).all() or np.any(value < 0) or np.any(value != np.floor(value))):
                    raise ValueError("Invalid recorded contact counts")
            batch_rows = [row for row in maps[arm].values() if row.get("batch") == batch]
            if len(batch_rows) != nworld:
                raise ValueError("Require all actual batch world rows")
            for index in range(nworld):
                v._check(budget)
                global_world = index if batch is None else batch * nworld + index
                row = maps[arm].get(global_world, {})
                goal = assigned[index % len(assigned)]
                goal_sha = api.goal_id(goal)
                signature = row.get("match_signature", {})
                initial_sha = row.get("start_state_sha256")
                start = bank["starts"][index // 2 % len(bank["starts"])]
                context = goal["context"]
                if (row.get("arm") != arm or row.get("batch") != batch
                        or batch is not None and row.get("batch_world") != index
                        or row.get("movement_goal_sha256") != goal_sha or row.get("start_id") != start["id"]
                        or row.get("target_foot") != ("LEFT_FOOT" if goal["target_foot"] == "LF" else "RIGHT_FOOT")
                        or row.get("task_goal") != goal["objective"] or row.get("scenario") != goal["scenario"]
                        or row.get("geometry_id") != spec["geometry_id"] or row.get("seed") != spec["seed"]
                        or not isinstance(initial_sha, str) or len(initial_sha) != 64
                        or any(char not in "0123456789abcdef" for char in initial_sha)
                        or signature != dict(start_state_sha256=initial_sha, movement_goal_sha256=goal_sha,
                            layout_geometry_id=spec["geometry_id"], physical_constraints_sha256=constraints)
                        or context.get("layout_geometry_id", spec["geometry_id"]) != spec["geometry_id"]
                        or context.get("physical_constraints_sha256", constraints) != constraints
                        or "source_contacts_sha256" in context and context["source_contacts_sha256"] != _digest(start.get("contacts"))
                        or any(row.get(key) != maps["ppo"].get(global_world, {}).get(key) for key in matched)):
                    raise ValueError("Unmatched recorded goal/start/signature/batch")
                terminal = np.flatnonzero(done[:, index])
                last = int(terminal[0]) if len(terminal) else steps
                if (np.any(failure[last:, index] != failure[last, index]) or any(
                        not np.all(arrays[field][last:, index] == arrays[field][last, index]) for field in v.FIELDS)):
                    raise ValueError("Recorded post-terminal states must already be frozen")
                duration = row.get("actual_duration_s")
                finite_duration = (type(duration) in (int, float) and math.isfinite(duration)
                    and 0 <= duration <= HORIZON + 1e-6)
                ticks = round(duration / NATIVE_DT) if finite_duration else -1
                sample_ticks = round(INNER_DT / NATIVE_DT)
                # A terminal Native tick can precede the .02s snapshot that first
                # records it. Quantize only validation, never the display clock/state.
                clock_matches = ((last - 1) * sample_ticks < ticks <= last * sample_ticks
                    if len(terminal) and last else ticks == last * sample_ticks)
                if (not finite_duration or not clock_matches
                        or not math.isclose(duration, ticks * NATIVE_DT, abs_tol=1e-6, rel_tol=0)
                        or type(row.get("failure")) is not int or row["failure"] != int(failure[last, index])
                        or any(type(row.get(key)) is not bool for key in ("done", "completed_horizon", "physical_valid", "task_success", "operational_abort"))
                        or row["done"] != bool(done[last, index])
                        or row["completed_horizon"] is not (ticks == round(HORIZON / NATIVE_DT))
                        or last == 500 and not done[last, index]):
                    raise ValueError("Recorded row status/duration differs from terminal trace")
                # duration_s is a float32 interval sum, not the exact tick clock.
                # This 1ms display-binding allowance changes no physical/quality gate.
                accumulated = row.get("duration_s")
                if "duration_s" in row and (type(accumulated) not in (int, float)
                        or not math.isfinite(accumulated) or accumulated < 0
                        or not math.isclose(accumulated, duration, abs_tol=.001, rel_tol=0)):
                    raise ValueError("Recorded accumulated duration differs from exact tick duration")
                metric_duration = arrays.get("metric_duration_s")
                if metric_duration is not None:
                    if (metric_duration.shape != done.shape or metric_duration.dtype.kind not in "fiu"
                            or not np.isfinite(metric_duration).all() or np.any(metric_duration < 0)
                            or not np.allclose(metric_duration[:, index],
                                np.minimum(np.arange(count) * INNER_DT, ticks * NATIVE_DT), atol=.001, rtol=0)
                            or "duration_s" in row and not math.isclose(
                                accumulated, float(metric_duration[last, index]), abs_tol=1e-6, rel_tol=0)):
                        raise ValueError("Recorded metric duration differs from row/sample clock")
                if index != local:
                    continue
                recorded = {key: value[:, local] for key, value in arrays.items()}
                recorded["time_s"] = np.arange(count) * INNER_DT
                success = (row["physical_valid"] is True and row["task_success"] is True
                    and row["completed_horizon"] is True and row["operational_abort"] is False
                    and row["failure"] == 0 and last == 500)
                panels.append(dict(name=arm, title="GPU " + arm.upper(), arrays=recorded, metrics=row,
                    last=last, qualified=success, trace_prefix=prefix, execution_status=status,
                    status="RECORDED TASK SUCCESS" if success else "RECORDED TASK NOT SUCCESSFUL"))
    for field in v.FIELDS:
        if any(not np.array_equal(panels[0]["arrays"][field][0], panel["arrays"][field][0]) for panel in panels[1:]):
            raise ValueError("Recorded comparator initial display states differ")
    return panels, batch, local, selected_goal


def _headers(panel, cursor, index):
    arrays = panel["arrays"]
    source = float(arrays["time_s"][index])
    clock = f"t={cursor:.3f}s sample={source:.3f}s"
    failure = int(arrays["failure"][index])
    if index == panel["last"] and cursor > source:
        clock += " FROZEN " + (f"FAILURE {failure}" if failure else "END/TERMINAL")
        clock += f" end={panel['metrics']['actual_duration_s']:.3f}s"
    elif failure:
        clock += f" FAILURE {failure}"
    counts = ["unmeasured" if "metric_" + name not in arrays else str(int(arrays["metric_" + name][index])) for name in CONTACTS]
    return [panel["title"] + " | " + panel["status"], clock,
        "Recorded target contacts A/E=" + "/".join(counts) + "; not display force"]


def _frames(mujoco, panels, camera, cursors, budget):
    from PIL import Image, ImageDraw

    cam, options = mujoco.MjvCamera(), mujoco.MjvOption()
    cam.lookat[:] = camera["lookat_world_m"]
    cam.distance, cam.azimuth, cam.elevation = camera["distance_m"], camera["azimuth_deg"], camera["elevation_deg"]
    options.sitegroup[:] = 0
    for frame, cursor in enumerate(cursors):
        v._check(budget)
        image = Image.new("RGB", (v.SIZE * len(panels), v.SIZE + v.HEADER), (16, 22, 30))
        draw = ImageDraw.Draw(image)
        for col, panel in enumerate(panels):
            v._check(budget)
            index = int(panel["indices"][frame])
            v._copy_state(mujoco, panel, index)
            panel["renderer"].update_scene(panel["data"], camera=cam, scene_option=options)
            image.paste(Image.fromarray(panel["renderer"].render()), (col * v.SIZE, v.HEADER))
            for line, text in enumerate(_headers(panel, float(cursor), index)):
                draw.text((col * v.SIZE + 5, 3 + line * 19), text, fill=(230, 230, 230))
        yield np.asarray(image)


def video(c, budget, output, supervisor):
    """Display-only worker API. Invalid evidence/hard stops raise, headroom is incomplete.

    Uses stage1_video's exact tool/version/encoder/probe ownership, sequentially:
    one worker + at most one helper, with no codec discovery or parallel encoders.
    No counters are charged; only video.json/videos in the current output are new.
    candidate is a global recorded world; goals must contain that world's goal,
    or movement_goal_catalog must exactly match the producer's ordered catalog.
    """
    output = Path(output)
    job = budget.job
    if (c != job["config"] or c.get("operation") != "video" or c.get("mode") != "video_export"
            or c.get("updates", 0) != 0 or c.get("decisions", 0) != 0 or c.get("nworld") != 1
            or output != Path(job["output"]) or output != Path(supervisor.directory) / job["id"]
            or output != output.resolve() or not output.is_dir()):
        raise ValueError("Require current supervised video config/output with zero execution quotas")
    names = ("front-comparison.mp4", "side-comparison.mp4", "video.json")
    if any((output / name).exists() or (output / name).is_symlink() for name in names):
        raise ValueError("Refuse to overwrite video output")
    report = dict(complete=False, status="COOPERATIVE_STOP", mode="video_export", artifacts={}, commands=[],
        input_sha256={}, fps=v.FPS, frame_count=FRAME_COUNT, duration_s=HORIZON, observation_size=718,
        query_timeout_s=QUERY_TIMEOUT_S,
        physics_steps_executed=0, actor_calls=0, optimizer_calls=0, optimizer_updates=0,
        dynamics_replayed=False, forces_recomputed=False, stats_adaptation=False,
        native_closed_loop_claimed=False, native_conformance_claimed=False,
        physical_policy_qualification=False, stage3_qualified=False,
        scope="GPU recorded states and row predicates only; not Native conformance or new physical qualification",
        clock_source="sample ordinal * sealed inner_period_s (.02s), not a recorded Native clock",
        contact_labels="Recorded metric_target_contacts_applied/endpoint only; missing means unmeasured",
        timing_note="300 frames at 30fps; cursors [0,10), literal past sample hold, terminal/end freeze labeled",
        duration_binding="Exact .002s ticks; terminal in preceding .02s sample interval. Float32 duration_s drift <=1ms is display validation only; sample times/states unchanged.")
    renderers = []
    try:
        v._check(budget)
        supervisor.integrity(job)
        producer, directory = _sealed(supervisor, c["trace_job"], "gpu_eval",
            ("model.xml", "traces.npz", "evaluation.json"), budget, report)
        ec = producer["config"]
        if any(c.get(key) != ec.get(key) for key in
                ("bank_job", "fixture", "layout_id", "layout_seed", "seed", "movement_action", "checkpoint_job", "checkpoint")):
            raise ValueError("Video differs from exact evaluation source/config")
        bank_job, bank_dir = _sealed(supervisor, ec["bank_job"], "gpu_validate", ("validated-bank.json",), budget, report)
        if bank_job["config"].get("operation") != "validate":
            raise ValueError("Require matched sealed movement validation bank")
        bank = json.loads((bank_dir / "validated-bank.json").read_text())
        xml, neq = v._model_xml(directory / "model.xml")
        root = ET.fromstring(xml)
        model_hash = report["input_sha256"][str(directory / "model.xml")]
        if ("<!DOCTYPE" in xml or any(e.tag in ("attach", "model", "extension") or "}" in e.tag for e in root.iter())
                or xml != bank["fixture_metadata"]["mjcf_xml"]
                or any(value != model_hash for value in (bank["model_xml_sha256"],
                    bank["fixture_metadata"]["model_xml_sha256"], bank["layout"]["model_sha256"]))):
            raise ValueError("Saved standalone XML differs from sealed bank model hash")
        evaluation = json.loads((directory / "evaluation.json").read_text())
        panels, batch, local, goal = _panels(c, ec, evaluation, bank, directory / "traces.npz", neq, budget)
        cursors = np.arange(FRAME_COUNT) / v.FPS
        for panel in panels:
            panel["indices"] = np.minimum(panel["last"], v._past_indices(panel["arrays"]["time_s"], cursors))
        report.update(source_job=producer["id"], model_sha256=model_hash, candidate=c["candidate"], batch=batch,
            local_world=local, start_id=panels[0]["metrics"]["start_id"], movement_goal=goal,
            match_signature=panels[0]["metrics"]["match_signature"], goal_binding=evaluation["goal_binding"],
            recorded_policy_frame=evaluation["goal_binding"].get("movement_frame", "physical_world"),
            display_state_frame="physical_world", controller_abi=evaluation["goal_binding"]["controller_abi"],
            observation_id=evaluation["contracts"]["observation"]["id"],
            frozen_checkpoint=evaluation.get("frozen_checkpoint"), frame_cursor_s=cursors.tolist(),
            panels=[dict(name=p["name"], trace_prefix=p["trace_prefix"], metrics=p["metrics"],
                status=p["status"], recorded_task_success=p["qualified"], execution_status=p["execution_status"],
                recorded_indices=p["indices"].tolist(), sample_time_s=p["arrays"]["time_s"][p["indices"]].tolist(),
                terminal_index=p["last"]) for p in panels])
        v._check(budget)
        import mujoco

        model = mujoco.MjModel.from_xml_string(xml)
        if (model.nq, model.nv, model.nu, model.neq) != (32, 31, 25, neq):
            raise ValueError("Saved XML dimensions do not match recorded states")
        model.vis.global_.offwidth = max(v.SIZE, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(v.SIZE, model.vis.global_.offheight)
        for panel in panels:
            v._check(budget)
            panel.update(model=model, data=mujoco.MjData(model))
        cameras = {view: v._camera(mujoco, panels, budget, view=view) for view in ("front", "side")}
        encoder, probe = v._tools(budget, report, query_timeout_s=QUERY_TIMEOUT_S)
        report["versions"]["mujoco"] = mujoco.__version__
        v._check(budget)
        renderer = mujoco.Renderer(model, height=v.SIZE, width=v.SIZE)
        renderers.append(renderer)
        for panel in panels:
            panel["renderer"] = renderer
        for view, camera in cameras.items():
            v._check(budget)
            name, width = view + "-comparison.mp4", v.SIZE * len(panels)
            v._encode(output / name, _frames(mujoco, panels, camera, cursors, budget), width, encoder, budget, report)
            report["artifacts"][name] = v._probe(output / name, width, FRAME_COUNT, probe, budget, report,
                query_timeout_s=QUERY_TIMEOUT_S)
        v._check(budget)
        report.update(complete=True, status="EXPORTED", cameras=cameras)
    except v._Stopped as exc:
        report.update(reason=str(exc), artifacts={})
    finally:
        for renderer in reversed(renderers):
            renderer.close()
    # No finalization writes after a hard stop (which propagates out of the try).
    with (output / "video.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
