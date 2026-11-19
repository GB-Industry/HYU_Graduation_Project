"""Display-only ``video(c, budget, output, supervisor)`` for a future worker route.

Fresh producer contract (schema contact_task_evaluation_v1), no movement718 ABI:

* c: current supervised operation=video, mode=video_export, nworld=1, zero
  updates/decisions; trace_job is a sealed same-account gpu_eval, candidate is its
  recorded world. bank_job and seed must explicitly match the evaluation config.
* Producer config: operation=evaluate, nworld, seed, bank_job, task_list
  (one normalized contact_task_v1 task or nworld tasks). Tasks retain moving_limb,
  target_hold and all four source_contacts. IDs refer to bank.scene contact_regions / static XML geoms
  geom_<ID> (or explicit region.geom_name).
* evaluation.json: schema, complete=true, stats_adaptation=false,
  optimizer_updates=0; contracts.observation={id:contact_task_observation_v1,
  size:<recorded positive width>, hold_slots:8}; contracts.model_abi={nq,nv,nu,
  neq}; contracts.environment={horizon_s,inner_period_s,physics_timestep_s}.
  Horizon defaults to 10 when omitted, otherwise must be an exact 30fps duration
  in [.5,30] seconds and an integral number of recorded inner/physics periods.
* binding={layout_geometry_id,physical_signature_sha256,model_xml_sha256}, all
  present and matched to sealed bank.layout.geometry_id,
  bank.physical_signature_sha256 and bank.model_xml_sha256. The bank is a sealed
  gpu_validate producer with operation=validate and validated-bank.json.
* arms.zero/positive/ppo, optionally frozen_prior, are dicts with metrics (one
  unique row per world) and status={complete:true,actual_inner_steps:<int>,
  horizon_executed:<bool>,cooperative_headroom_stop:<bool>}.
  Rows require world, arm, seed, start_id, task, match_signature, done, failure,
  actual_duration_s, completed_horizon, physical_valid, task_success and
  operational_abort. match_signature has exactly start_state_sha256,
  contact_task_sha256 (canonical JSON task digest), layout_geometry_id,
  physical_signature_sha256 and model_xml_sha256. No missing-equals-missing
  matching. Initial qpos/qvel/ctrl/eq_active must also match literally.
* traces.npz: <arm>_time_s (T,), <arm>_{qpos,qvel,ctrl,eq_active} (T,W,width),
  <arm>_{done,failure} (T,W), <arm>_actor_bounds_{min,max}_world_m (T,W,3),
  <arm>_landmarks_world_m (T,W,6,3), in evaluation_camera.LANDMARKS order.
  All states/geometry are PHYSICAL WORLD values, not reflected policy frames.
  Times are recorded inner-period samples starting at zero. No interpolation,
  normalization, re-simulation or fabricated post-terminal states. Geometry
  bounds include every visible actor geom, and must contain all six landmarks.
  All post-terminal physical/geometry arrays must already be frozen.
  <arm>_metric_* arrays (T,W,...) are retained, finite numeric/bool or strings;
  active_contacts, contact_forces, phase are annotated when available. They are
  recorded labels, never measured from the display model.
  active_contacts is an integer count 0..4 or a four-flag vector. contact_forces
  is (4,3) world-space vectors in N, ordered LH/RH/LF/RF; numeric scalar labels
  are also accepted without attributing them to a limb or aggregate. Text uses
  NumPy Unicode arrays, not object/pickle or byte-string arrays.
* Optional frozen_prior requires prior_packet={job,artifact,sha256} on that arm.
  This binds a sealed same-account pose_opt frozen-prior.json packet with schema
  contact_task_frozen_prior_v1, state_artifact=frozen-prior.npz, state_sha256,
  observation (exact contract) and physical_signature_sha256. The actual state
  artifact must be present in the same sealed inventory and match that hash;
  a receipt with an unresolved state hash is insufficient. Every prior metric
  row binds policy_state_sha256. The display never loads those weights.
  Without that arm, prior is UNAVAILABLE, never a renamed zero panel.

Pure preflight completes before importing MuJoCo. Only the old literal-state
copy helper's kinematics/camlight are used during display; no dynamics/forces,
actor calls or account jobs. Source files, physical parameters and wall alpha
are untouched. The host must install its integration fence before calling.
Three fixed wall-relative views (behind_climber, rear_oblique, side) share the
same all-panel physical bounds. Side is a complementary 75-degree view, not an
actor self-occlusion guarantee; primary-view pixel inspection is still required.
Preview PNG keyframes are exact pre-encode RGB frames. After each encoder closes
and its MP4 passes the probe, the same pinned bundled FFmpeg decodes initial,
mid, last, and any in-movie transition frames to <view>-decoded-<label>.png.
Each decode is a single supervised helper, serial, budget-checked and bounded
by query_timeout_s <= 10. decoded_frame_paths and decoded_keyframes record the
actual codec/source hashes, frame indices and timestamps for later image reads.
The user must inspect these decoded images, not just the pre-encode previews.
<view>-terminal-physical.png separately shows the literal terminal/end state
for every panel, including the horizon endpoint excluded from [0,horizon) MP4.
It is explicitly labeled NOT IN MP4. Neither geometry nor codec/file validation
claims that any exported pixels have been inspected.
"""
from __future__ import annotations

from functools import cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from scripts import movement_preparation_video as movement
from scripts import stage1_video as v

ARMS = ("zero", "positive", "ppo")
VIEWS = ("behind_climber", "rear_oblique", "side")
SCHEMA = "contact_task_evaluation_v1"
OBSERVATION = "contact_task_observation_v1"
GEOMETRY = ("actor_bounds_min_world_m", "actor_bounds_max_world_m", "landmarks_world_m")
QUERY_TIMEOUT_S = 10.


@cache
def _geometry():
    # Loading this standalone pure module avoids boulder_v1's eager __init__.
    spec = importlib.util.spec_from_file_location("_contact_video_camera",
        Path(__file__).resolve().parents[1] / "src/boulder_v1/evaluation_camera.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _panels(c, ec, evaluation, bank, path, budget):
    """Pure recording/identity validation, without device or Native imports."""
    contracts = evaluation.get("contracts", {})
    observation, model, env = (contracts.get(k, {}) for k in ("observation", "model_abi", "environment"))
    horizon, dt, tick = env.get("horizon_s", 10.), env.get("inner_period_s"), env.get("physics_timestep_s")
    binding = evaluation.get("binding", {})
    expected = dict(layout_geometry_id=bank.get("layout", {}).get("geometry_id"),
        physical_signature_sha256=bank.get("physical_signature_sha256"), model_xml_sha256=bank.get("model_xml_sha256"))
    if ec.get("controller") == "task_space_reach":
        if (horizon != 20. or ec.get("horizon_s") != 20. or c.get("horizon_s") != 20.
                or env.get("controller", {}).get("task_budget_s") != 20.
                or contracts.get("action", {}).get("id") != "contact_task_reach_motor_v1"):
            raise ValueError("Reach20 video requires the explicit ABI/controller/task horizon")
        expected.update(task_horizon_s=20., task_budget_contract="contact_task_reach20_v1")
    if (evaluation.get("schema") != SCHEMA or evaluation.get("complete") is not True
            or evaluation.get("stats_adaptation") is not False or evaluation.get("optimizer_updates") != 0
            or ec.get("operation") != "evaluate" or observation.get("id") != OBSERVATION
            or type(observation.get("size")) is not int or observation["size"] <= 0
            or type(observation.get("hold_slots")) is not int or observation["hold_slots"] != 8
            or any(type(model.get(k)) is not int or model[k] < minimum for k, minimum in (("nq", 7), ("nv", 6), ("nu", 1), ("neq", 0)))
            or not isinstance(expected["layout_geometry_id"], str) or not expected["layout_geometry_id"]
            or not all(_sha(expected[k]) for k in ("physical_signature_sha256", "model_xml_sha256"))
            or binding != expected):
        raise ValueError("Require exact contact-task schema/observation/model/source binding")
    if (any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (horizon, dt, tick))
            or not .5 <= horizon <= 30 or tick > dt or dt > horizon
            or any(not math.isclose(x, round(x), abs_tol=1e-7, rel_tol=0) for x in (horizon*v.FPS, horizon/dt, dt/tick))
            or "horizon_s" in c and c["horizon_s"] != horizon):
        raise ValueError("Invalid declared horizon/sample/physics clock")
    nworld, world = ec.get("nworld"), c.get("candidate")
    if (type(nworld) is not int or not 1 <= nworld <= 32
            or type(world) is not int or not 0 <= world < nworld
            or any(k not in c or k not in ec or c[k] != ec[k] for k in ("bank_job", "seed"))):
        raise ValueError("Require explicit matched source and recorded candidate world")
    if any((key not in c or key not in ec or c[key] != ec[key]) for key in
            ("fixture", "layout_id", "layout_seed", "controller", "checkpoint_job", "checkpoint") if key in c or key in ec):
        raise ValueError("Video differs from recorded layout/controller/checkpoint source")
    sampling = ec.get("policy_sampling", "mean")
    sampling_seed = ec.get("policy_sampling_seed")
    if (sampling not in ("mean", "frozen_gaussian")
            or sampling == "frozen_gaussian" and (type(sampling_seed) is not int or not 0 <= sampling_seed <= 0xffffffff)
            or c.get("policy_sampling", "mean") != sampling or c.get("policy_sampling_seed") != sampling_seed
            or evaluation.get("policy_sampling", "mean") != sampling
            or evaluation.get("policy_sampling_seed") != sampling_seed):
        raise ValueError("Video must preserve the explicit frozen policy sampling profile")
    tasks = ec.get("task_list")
    if not isinstance(tasks, list) or len(tasks) not in (1, nworld):
        raise ValueError("Require recorded task_list world assignment")
    limbs = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
    for task in tasks:
        if (not isinstance(task, dict) or task.get("schema") != "contact_task_v1"
                or not isinstance(task.get("id"), str) or not task["id"]
                or task.get("operation") not in ("rest", "prepare", "unload", "release", "transfer", "recovery")
                or not isinstance(task.get("source_contacts"), dict) or set(task["source_contacts"]) != set(limbs)
                or any(not isinstance(s, str) or not s for s in task["source_contacts"].values())
                or "moving_limb" not in task or "target_hold" not in task):
            raise ValueError("Invalid recorded contact task/target/supports")
        if task["operation"] == "rest":
            if task["moving_limb"] is not None or task["target_hold"] is not None:
                raise ValueError("Rest must retain source supports without a selected limb/target")
        elif task["moving_limb"] not in limbs or not isinstance(task["target_hold"], str) or not task["target_hold"]:
            raise ValueError("Invalid recorded contact task/target/supports")
    assigned = [tasks[i % len(tasks)] for i in range(nworld)]
    if "task_list" in c and (not isinstance(c["task_list"], list) or assigned[world] not in c["task_list"]):
        raise ValueError("Requested task differs from recorded candidate task")
    trials = evaluation.get("arms", {})
    if not isinstance(trials, dict) or not set(ARMS).issubset(trials) or set(trials) - {*ARMS, "frozen_prior"}:
        raise ValueError("Require zero/positive/ppo trial dictionaries, optional genuine frozen_prior only")
    arms = (*ARMS, "frozen_prior") if "frozen_prior" in trials else ARMS
    maps, initials, panels = {}, {}, []
    with np.load(path, allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("Duplicate trace arrays")
        if "frozen_prior" not in trials and any(k.startswith("frozen_prior_") for k in archive.files):
            raise ValueError("Orphan prior arrays cannot become an unproven comparator")
        for arm in arms:
            v._check(budget)
            trial = trials[arm]
            if not isinstance(trial, dict) or not isinstance(trial.get("metrics"), list) or not isinstance(trial.get("status"), dict):
                raise ValueError("Every arm requires metrics list and status dictionary")
            rows, status = trial["metrics"], trial["status"]
            if len(rows) != nworld or any(not isinstance(r, dict) or type(r.get("world")) is not int for r in rows):
                raise ValueError("Require all unique recorded world metrics")
            maps[arm] = {r["world"]: r for r in rows}
            if set(maps[arm]) != set(range(nworld)):
                raise ValueError("Require all unique recorded world metrics")
            steps = status.get("actual_inner_steps")
            if (status.get("complete") is not True or type(steps) is not int or not 0 <= steps <= round(horizon/dt)
                    or type(status.get("cooperative_headroom_stop")) is not bool
                    or status.get("horizon_executed") is not (steps == round(horizon/dt))):
                raise ValueError("Invalid recorded execution status/count")
            prefix = arm + "_"
            required = ("time_s", *v.FIELDS, "done", "failure", *GEOMETRY)
            if any(prefix + k not in archive.files for k in required):
                raise ValueError("Missing required physical/geometry trace arrays: " + prefix)
            keys = (*required, *(k[len(prefix):] for k in archive.files if k.startswith(prefix + "metric_")))
            arrays = {}
            for key in keys:
                v._check(budget)
                arrays[key] = archive[prefix + key]
            times, count = arrays["time_s"], steps + 1
            if (times.shape != (count,) or times.dtype.kind not in "fi" or not np.isfinite(times).all()
                    or times[0] != 0 or np.any(np.diff(times) <= 0)
                    or not np.allclose(times, np.arange(count)*dt, atol=1e-6, rtol=0)):
                raise ValueError("Invalid recorded sample clock/count")
            widths = dict(qpos=model["nq"], qvel=model["nv"], ctrl=model["nu"], eq_active=model["neq"])
            shapes = {**{k: (w,) for k, w in widths.items()},
                "actor_bounds_min_world_m": (3,), "actor_bounds_max_world_m": (3,), "landmarks_world_m": (6, 3)}
            for key, shape in shapes.items():
                a = arrays[key]
                if a.shape != (count, nworld, *shape) or a.dtype.kind not in "fibu" or not np.isfinite(a).all():
                    raise ValueError("Invalid physical/geometry shape or values: " + key)
            if (not np.isin(arrays["eq_active"], (0, 1)).all()
                    or not np.allclose(np.linalg.norm(arrays["qpos"][..., 3:7], axis=-1), 1., atol=.003, rtol=0)):
                raise ValueError("Invalid literal equality/quaternion state; never normalize")
            lo, hi, points = (arrays[k] for k in GEOMETRY)
            if np.any(lo > hi) or np.any(points < lo[..., None, :]-1e-7) or np.any(points > hi[..., None, :]+1e-7):
                raise ValueError("Actor bounds must contain all landmarks")
            done, failure = arrays["done"], arrays["failure"]
            if (done.shape != (count, nworld) or done.dtype.kind not in "biu" or not np.isin(done, (0, 1)).all()
                    or np.any(np.diff(done.astype(int), axis=0) < 0) or failure.shape != done.shape
                    or failure.dtype.kind not in "iu" or np.any(failure < 0) or np.any((failure != 0) & ~done.astype(bool))):
                raise ValueError("Invalid recorded done/failure/reset")
            for key in keys:
                if key.startswith("metric_"):
                    a = arrays[key]
                    if (a.ndim < 2 or a.shape[:2] != (count, nworld) or a.dtype.kind not in "fibuU"
                            or a.dtype.kind in "fibu" and not np.isfinite(a).all()):
                        raise ValueError("Invalid recorded metric shape/values")
            contacts = arrays.get("metric_active_contacts")
            if contacts is not None and (contacts.dtype.kind not in "biu" or contacts.shape not in ((count, nworld), (count, nworld, 4))
                    or np.any(contacts < 0) or np.any(contacts > (1 if contacts.ndim == 3 else 4))):
                raise ValueError("Recorded active contacts must be counts 0..4 or four boolean flags")
            forces = arrays.get("metric_contact_forces")
            if forces is not None and (forces.dtype.kind not in "fiu"
                    or forces.shape not in ((count, nworld), (count, nworld, 4, 3))):
                raise ValueError("Recorded contact forces must be numeric scalars or four 3-vectors")
            initials[arm] = {k: arrays[k][0].copy() for k in (*v.FIELDS, *GEOMETRY)}
            for index in range(nworld):
                v._check(budget)
                row, task = maps[arm][index], assigned[index]
                signature = row.get("match_signature")
                if (not isinstance(row.get("start_id"), str) or not row["start_id"]
                        or row["start_id"] not in {s["id"] for s in bank.get("starts", [])}
                        or row.get("arm") != arm or row.get("seed") != ec["seed"] or row.get("task") != task
                        or not isinstance(signature, dict) or not _sha(signature.get("start_state_sha256"))
                        or signature != dict(start_state_sha256=signature["start_state_sha256"],
                            contact_task_sha256=movement._digest(task), **binding)):
                    raise ValueError("Missing/unmatched start/task/layout/physical signature")
                terminal = np.flatnonzero(done[:, index])
                last = int(terminal[0]) if len(terminal) else steps
                if (np.any(failure[last:, index] != failure[last, index]) or any(
                        not np.all(arrays[k][last:, index] == arrays[k][last, index]) for k in (*v.FIELDS, *GEOMETRY))):
                    raise ValueError("Post-terminal physical states and geometry must already be frozen")
                duration = row.get("actual_duration_s")
                valid_duration = type(duration) in (int, float) and math.isfinite(duration) and 0 <= duration <= horizon+1e-7
                ticks = round(duration/tick) if valid_duration else -1
                sample_ticks = round(dt/tick)
                clock_matches = ((last-1)*sample_ticks < ticks <= last*sample_ticks if len(terminal) and last else ticks == last*sample_ticks)
                if (not valid_duration or not math.isclose(duration, ticks*tick, abs_tol=1e-6, rel_tol=0)
                        or not clock_matches
                        or any(type(row.get(k)) is not bool for k in ("done", "completed_horizon", "physical_valid", "task_success", "operational_abort"))
                        or row["done"] != bool(done[last, index]) or type(row.get("failure")) is not int
                        or row["failure"] != int(failure[last, index])
                        or row["completed_horizon"] is not (ticks == round(horizon/tick))
                        or last == round(horizon/dt) and not done[last, index]):
                    raise ValueError("Recorded row status/duration differs from terminal trace")
                if index != world:
                    continue
                selected = {k: a if k == "time_s" else a[:, index] for k, a in arrays.items()}
                title = arm.upper()+((" GAUSSIAN seed="+str(sampling_seed)) if arm in ("ppo", "frozen_prior")
                    and sampling == "frozen_gaussian" else " MEAN" if arm in ("ppo", "frozen_prior") else "")
                if arm == "frozen_prior" and evaluation.get("prior_comparison", {}).get("untrained_semantics") is True:
                    title += " UNTRAINED Reach20"
                panels.append(dict(name=arm, title=title, arrays=selected, metrics=row, last=last,
                    trace_prefix=prefix, execution_status=status, qualified=(row["physical_valid"] and row["task_success"]
                        and not row["operational_abort"] and row["failure"] == 0)))
    matched = ("start_id", "seed", "task", "match_signature")
    for arm in arms[1:]:
        for world_index in range(nworld):
            if any(maps[arm][world_index][k] != maps[ARMS[0]][world_index][k] for k in matched):
                raise ValueError("Unmatched comparator start/task/layout/physical signature")
    for k in (*v.FIELDS, *GEOMETRY):
        if any(not np.array_equal(initials[ARMS[0]][k], initials[arm][k]) for arm in arms[1:]):
            raise ValueError("Comparator initial physical states/geometry differ")
    return panels, horizon, observation, model


def _prior(evaluation, supervisor, budget, report, source_job=None):
    trial = evaluation["arms"].get("frozen_prior")
    if trial is None:
        return dict(status="UNAVAILABLE", reason="No actual sealed frozen-prior recording supplied; no zero substitute")
    packet = trial.get("prior_packet", {})
    if (not isinstance(packet, dict) or not isinstance(packet.get("job"), str)
            or packet.get("artifact") != "frozen-prior.json" or not _sha(packet.get("sha256"))):
        raise ValueError("frozen_prior requires an actual sealed prior packet")
    mode = "pose_opt"
    embedded = source_job is not None and packet["job"] == source_job.get("id")
    if embedded:
        if source_job.get("config", {}).get("operation") != "evaluate" or source_job["config"].get("mode") != "gpu_eval":
            raise ValueError("Embedded prior packet requires its own sealed evaluation producer")
        from scripts.contact_task_worker import _producer
        _producer(supervisor, packet["job"], ("gpu_eval",), ("frozen-prior.json", "frozen-prior.npz"))
        mode = "gpu_eval"
    _, directory = movement._sealed(supervisor, packet["job"], mode,
        ("frozen-prior.json", "frozen-prior.npz"), budget, report)
    if report["input_sha256"][str(directory / "frozen-prior.json")] != packet["sha256"]:
        raise ValueError("Prior packet digest differs from recorded policy source")
    prior = json.loads((directory / "frozen-prior.json").read_text())
    if (prior.get("schema") != "contact_task_frozen_prior_v1" or not _sha(prior.get("state_sha256"))
            or prior.get("state_artifact") != "frozen-prior.npz"
            or prior["state_sha256"] != report["input_sha256"][str(directory / "frozen-prior.npz")]
            or prior.get("observation") != evaluation["contracts"]["observation"]
            or prior.get("physical_signature_sha256") != evaluation["binding"]["physical_signature_sha256"]
            or any(r.get("policy_state_sha256") != prior["state_sha256"] for r in trial["metrics"])):
        raise ValueError("Unmatched sealed prior packet/recorded policy state")
    if embedded:
        from scripts.contact_task_worker import _producer, _read
        source = prior.get("source_checkpoint", {})
        identity, name = source.get("job"), source.get("checkpoint")
        if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("Embedded prior source checkpoint must be explicit and bounded")
        producer = _producer(supervisor, identity, ("gpu_train", "pose_opt"), (name+"/manifest.json", name+"/state.npz"))
        if producer["config"].get("operation") != "train":
            from scripts.research_reach import initialized_checkpoint
            if (producer["config"].get("operation") != "initialize_reach"
                    or evaluation.get("contracts", {}).get("action", {}).get("interface") != "task_space_reach"
                    or evaluation.get("prior_comparison", {}).get("untrained_semantics") is not True):
                raise ValueError("Only the explicit untrained Reach20 initializer may supply a numeric-only prior")
            initialized_checkpoint(producer["config"] | dict(checkpoint_job=identity, checkpoint=name), supervisor)
        manifest = _read(Path(producer["output"])/name/"manifest.json")
        if (source.get("manifest_sha256") != producer["details"]["files"][name+"/manifest.json"]
                or prior.get("source_manifest") != manifest or prior.get("contracts") != evaluation["contracts"]
                or manifest.get("state_sha256") != prior["state_sha256"]
                or producer["details"]["files"][name+"/state.npz"] != prior["state_sha256"]
                or prior.get("stats_adaptation") is not False or prior.get("optimizer_updates") != 0
                or prior.get("BC_attempts") != 0):
            raise ValueError("Embedded prior differs from its sealed actual frozen numeric source")
    return dict(status="AVAILABLE", packet=packet, state_sha256=prior["state_sha256"])


def _headers(panel, cursor, index):
    a, row = panel["arrays"], panel["metrics"]
    task, source = row["task"], float(a["time_s"][index])
    failure = int(a["failure"][index])
    clock = f"t={cursor:.3f}s sample={source:.3f}s"
    if index == panel["last"] and cursor > source:
        clock += f" FROZEN {'FAILURE ' + str(failure) if failure else 'END/TERMINAL'} end={row['actual_duration_s']:.3f}s"
    elif failure:
        clock += f" FAILURE {failure}"
    contacts = a.get("metric_active_contacts")
    contact_label = ("UNAVAILABLE" if contacts is None else
        json.dumps(contacts[index].astype(int).tolist(), separators=(",", ":")))
    forces = a.get("metric_contact_forces")
    if forces is None:
        force_label = "contact_forces=UNAVAILABLE"
    elif forces[index].ndim == 0:
        force_label = f"contact_forces={forces[index]:.3g} N (scalar)"
    else:
        force_label = "|F| N LH/RH/LF/RF=" + "/".join(f"{math.hypot(*force):.3g}" for force in forces[index])
    phase = a.get("metric_phase")
    title = (panel["snapshot_note"]+" | "+panel["title"] if panel.get("snapshot_note") else
        panel["title"] + (" | RECORDED TASK SUCCESS" if panel["qualified"] else " | RECORDED TASK NOT SUCCESSFUL"))
    return [title + f" | completed_horizon={row['completed_horizon']}",
        clock, str(task["moving_limb"] or "ALL LIMBS") + " -> " + str(task["target_hold"] or "SOURCE SUPPORTS")
            + " | phase=" + ("UNAVAILABLE" if phase is None else str(phase[index].tolist())),
        "Recorded: active_contacts=" + contact_label + " " + force_label]


def _keyframe_indices(panels, cursors):
    transitions = []
    for p in panels:
        a = p["arrays"]
        for key in ("done", "metric_phase", "metric_active_contacts"):
            if key in a:
                value = a[key][:p["last"]+1]
                if len(value) < 2:
                    continue
                changed = value[1:] != value[:-1]
                changes = np.flatnonzero(np.any(changed.reshape(len(changed), -1), axis=1)) + 1
                transitions.extend(float(a["time_s"][i]) for i in changes)
    transition = min(transitions) if transitions else None
    return dict(initial=0, mid=len(cursors)//2,
        transition=min(len(cursors)-1, int(np.searchsorted(cursors, transition))) if transition is not None else len(cursors)//2,
        final=len(cursors)-1), transition


def _frames(mujoco, panels, camera, cursors, budget):
    from PIL import Image, ImageDraw

    cam, options = mujoco.MjvCamera(), mujoco.MjvOption()
    cam.lookat[:] = camera["lookat_world_m"]
    cam.distance, cam.azimuth, cam.elevation = camera["distance_m"], camera["azimuth_deg"], camera["elevation_deg"]
    options.sitegroup[:] = 0
    for frame, cursor in enumerate(cursors):
        v._check(budget)
        image = Image.new("RGB", (v.SIZE*len(panels), v.SIZE+v.HEADER), (16, 22, 30))
        for column, panel in enumerate(panels):
            v._check(budget)
            index = int(panel["indices"][frame])
            v._copy_state(mujoco, panel, index)
            panel["renderer"].update_scene(panel["data"], camera=cam, scene_option=options)
            image.paste(Image.fromarray(panel["renderer"].render()), (column*v.SIZE, v.HEADER))
            header = Image.new("RGB", (v.SIZE, v.HEADER), (16, 22, 30))
            header_draw = ImageDraw.Draw(header)
            for line, text in enumerate(_headers(panel, float(cursor), index)):
                header_draw.text((4, 2+line*14), text, fill=(230, 230, 230))
            image.paste(header, (column*v.SIZE, 0))
        yield np.asarray(image)


def _keyframes(frames, output, view, indices, cursors, budget, report):
    from PIL import Image

    for frame_index, rgb in enumerate(frames):
        v._check(budget)
        for label, selected in indices.items():
            if frame_index != selected:
                continue
            name = f"{view}-{label}.png"
            with (output / name).open("xb") as stream:
                Image.fromarray(rgb).save(stream, format="PNG")
            report["keyframes"][name] = dict(frame_index=frame_index, cursor_s=float(cursors[frame_index]),
                source="exact pre-encode RGB frame", pixel_inspected=False,
                panel_sample_indices={p["name"]: p["recorded_indices"][frame_index] for p in report["panels"]})
        yield rgb


def _file_hash(path, budget):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            v._check(budget)
            block = stream.read(1024*1024)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def _decode_keyframes(path, view, indices, encoder, budget, report, *, query_timeout_s=QUERY_TIMEOUT_S):
    """Decode a probed export with one owned helper at a time, never discovery.

    A hard/cooperative stop or deadline kills and reaps only this helper. No
    further source reads, hashes or publication follow a stop inside the child.
    """
    if (type(query_timeout_s) not in (int, float) or not math.isfinite(query_timeout_s)
            or not 0 < query_timeout_s <= 10.):
        raise ValueError("query_timeout_s must be a finite positive number <= 10")
    v._check(budget)
    probed = report["artifacts"][path.name]
    if (view not in VIEWS or path.name != view+"-comparison.mp4" or probed.get("verified") is not True
            or probed.get("frame_count") != report["frame_count"]
            or any(type(i) is not int or not 0 <= i < report["frame_count"] for i in indices.values())
            or set(indices) - {"initial", "mid", "last", "transition"}):
        raise ValueError("Require verified exported MP4 and existing decoded frame indices")
    source = v._regular(path)
    executable = v._regular(Path(encoder), single_link=False)
    pinned = report.get("tool_sha256", {}).get(str(executable))
    if not _sha(pinned) or _file_hash(executable, budget) != pinned:
        raise ValueError("Decoder executable differs from _tools pinned bundled FFmpeg body")
    source_hash = _file_hash(source, budget)
    for label, index in indices.items():
        v._check(budget)
        target = path.parent/f"{view}-decoded-{label}.png"
        if target.exists() or target.is_symlink():
            raise ValueError("Refuse to overwrite decoded keyframe output")
        command = [str(executable), "-nostdin", "-n", "-v", "error", "-threads", "1", "-i", str(source),
            "-map", "0:v:0", "-an", "-vf", f"select=eq(n\\,{index})", "-vsync", "0", "-frames:v", "1",
            "-c:v", "png", "-threads", "1", "-filter_threads", "1", "-filter_complex_threads", "1", str(target)]
        report["commands"].append(command)
        deadline = v.time.monotonic()+query_timeout_s
        process = v.subprocess.Popen(command, stdin=v.subprocess.DEVNULL,
            stdout=v.subprocess.DEVNULL, stderr=v.subprocess.DEVNULL)
        try:
            while True:
                v._check(budget)
                remaining = deadline-v.time.monotonic()
                if remaining <= 0:
                    raise v.subprocess.TimeoutExpired(command, query_timeout_s)
                try:
                    code = process.wait(timeout=min(.1, remaining))
                except v.subprocess.TimeoutExpired:
                    continue
                if code != 0:
                    raise ValueError("FFmpeg decoded keyframe extraction failed")
                break
            v._check(budget)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=1.)
        v._regular(target)
        from PIL import Image

        with Image.open(target) as image:
            if image.format != "PNG" or list(image.size) != probed["resolution"]:
                raise ValueError("Decoded PNG format/resolution differs from exported MP4")
            image.verify()
        record = dict(path=str(target), sha256=_file_hash(target, budget), view=view, frame_index=index,
            timestamp_s=index/v.FPS, timestamp_source="frame index / probed 30fps CFR export, not a physical sample clock",
            source="decoded exported MP4 frame, not pre-encode preview",
            source_video_path=str(source), source_video_sha256=source_hash,
            source_codec=probed["ffprobe"]["codec_name"], source_pixel_format=probed["ffprobe"]["pix_fmt"],
            decoder_executable=str(executable), decoder_sha256=pinned, image_format="PNG",
            resolution=probed["resolution"], pixel_inspected=False, pixel_visibility_verified=False,
            inspection_required=True, in_mp4=True,
            panel_sample_indices={p["name"]: p["recorded_indices"][index] for p in report["panels"]})
        report["decoded_keyframes"][target.name] = record
        report["decoded_frame_paths"].setdefault(view, {})[label] = str(target)


def video(c, budget, output, supervisor):
    """Supervised display hook; no CLI, job submission or result.json sealing."""
    output, job = Path(output), budget.job
    if (c != job["config"] or c.get("operation") != "video" or c.get("mode") != "video_export"
            or c.get("updates", 0) != 0 or c.get("decisions", 0) != 0 or c.get("nworld") != 1
            or output != Path(job["output"]) or output != Path(supervisor.directory) / job["id"]
            or output != output.resolve() or not output.is_dir()):
        raise ValueError("Require current supervised video config/output and zero execution quotas")
    names = ["video.json", *(f"{view}-comparison.mp4" for view in VIEWS),
        *(f"{view}-{label}.png" for view in VIEWS for label in ("initial", "mid", "transition", "final", "terminal-physical")),
        *(f"{view}-decoded-{label}.png" for view in VIEWS for label in ("initial", "mid", "last", "transition"))]
    if any((output/name).exists() or (output/name).is_symlink() for name in names):
        raise ValueError("Refuse to overwrite video/keyframe output")
    report = dict(complete=False, status="COOPERATIVE_STOP", mode="video_export", artifacts={}, keyframes={},
        decoded_frame_paths={}, decoded_keyframes={}, terminal_physical_frames={},
        inspection_required=True, inspection_note="Read actual MP4-decoded PNGs; pre-encode previews alone do not inspect the export",
        commands=[], input_sha256={}, fps=v.FPS, query_timeout_s=QUERY_TIMEOUT_S,
        physics_steps_executed=0, actor_calls=0, optimizer_calls=0, optimizer_updates=0,
        dynamics_replayed=False, forces_recomputed=False, stats_adaptation=False,
        native_conformance_claimed=False, physical_policy_qualification=False,
        pixel_visibility_verified=False, display_state_frame="physical_world", wall_alpha_changed=False,
        visibility_scope="analytic wall-only oriented-box segments, not pixel/actor/hold occlusion",
        timing_note="30fps [0,horizon); literal past samples, terminal/end freeze explicitly labeled")
    renderers = []
    try:
        v._check(budget)
        supervisor.integrity(job)
        from scripts.contact_task_worker import _producer
        # Archived source epochs may be displayed, never requalified by render.
        # Authenticate the current-account receipts/source bundles as well as
        # the literal states consumed by the existing recording verifier.
        _producer(supervisor, c["trace_job"], ("gpu_eval",), ("model.xml", "evaluation.json", "traces.npz"))
        producer, directory = movement._sealed(supervisor, c["trace_job"], "gpu_eval",
            ("model.xml", "evaluation.json", "traces.npz"), budget, report)
        ec = producer["config"]
        _producer(supervisor, ec["bank_job"], ("gpu_validate",), ("validated-bank.json",))
        bank_job, bank_dir = movement._sealed(supervisor, ec["bank_job"], "gpu_validate", ("validated-bank.json",), budget, report)
        if bank_job["config"].get("operation") != "validate":
            raise ValueError("Require sealed validation bank")
        bank = json.loads((bank_dir/"validated-bank.json").read_text())
        xml, neq = v._model_xml(directory/"model.xml")
        model_hash = report["input_sha256"][str(directory/"model.xml")]
        if bank.get("model_xml_sha256") != model_hash:
            raise ValueError("XML differs from sealed bank model hash")
        metadata = bank.get("fixture_metadata", {})
        if any(k in metadata and metadata[k] != value for k, value in (("mjcf_xml", xml), ("model_xml_sha256", model_hash))):
            raise ValueError("XML differs from bank fixture metadata")
        evaluation = json.loads((directory/"evaluation.json").read_text())
        panels, horizon, observation, dimensions = _panels(c, ec, evaluation, bank, directory/"traces.npz", budget)
        if dimensions["neq"] != neq:
            raise ValueError("XML equality count differs from trace contract")
        prior = _prior(evaluation, supervisor, budget, report, source_job=producer)
        api = _geometry()
        surfaces = api.wall_surfaces_from_scene(bank, xml)
        for surface in surfaces:
            source_pelvis = panels[0]["arrays"]["landmarks_world_m"][0, api.LANDMARKS.index("pelvis")]
            if np.dot(source_pelvis-np.array(surface["plane_point_world_m"]), surface["normal_world"]) <= api.TOL:
                raise ValueError("Declared wall normal disagrees with recorded source character side")
        task = panels[0]["metrics"]["task"]
        support_ids = set(task["source_contacts"].values())
        if task["target_hold"] is not None:
            support_ids.add(task["target_hold"])
        support = api.support_bounds_from_scene(bank, xml, sorted(support_ids))
        lo = np.minimum(support["minimum_world_m"], np.min([np.min(p["arrays"][GEOMETRY[0]], axis=0) for p in panels], axis=0))
        hi = np.maximum(support["maximum_world_m"], np.max([np.max(p["arrays"][GEOMETRY[1]], axis=0) for p in panels], axis=0))
        bounds = dict(minimum_world_m=lo.tolist(), maximum_world_m=hi.tolist())
        landmarks = {name: np.concatenate([p["arrays"]["landmarks_world_m"][:, i] for p in panels]) for i, name in enumerate(api.LANDMARKS)}
        cameras = {}
        for view in VIEWS:
            v._check(budget)
            cameras[view] = api.camera_for_view(bounds, surfaces, landmarks, view=view)
        cursors = np.arange(round(horizon*v.FPS)) / v.FPS
        for p in panels:
            p["indices"] = np.minimum(p["last"], v._past_indices(p["arrays"]["time_s"], cursors))
        key_indices, transition = _keyframe_indices(panels, cursors)
        decoded_indices = dict(initial=0, mid=len(cursors)//2, last=len(cursors)-1)
        if transition is not None and transition <= cursors[-1]:
            decoded_indices["transition"] = key_indices["transition"]
        report.update(source_job=producer["id"], candidate=c["candidate"], duration_s=horizon, frame_count=len(cursors),
            policy_sampling=ec.get("policy_sampling", "mean"), policy_sampling_seed=ec.get("policy_sampling_seed"),
            observation_id=observation["id"], observation_size=observation["size"], hold_slots=observation["hold_slots"],
            model_sha256=model_hash, match_signature=panels[0]["metrics"]["match_signature"], prior_comparison=prior,
            cameras=cameras, wall_surfaces=surfaces, bounds=bounds, target_support_bounds=support,
            bounds_method="sealed producer actor bounds/landmarks, exact static XML target/support extents",
            bounds_scope="all recorded panels and times, including terminal/frozen failed states, plus target/support geometry",
            frame_cursor_s=cursors.tolist(), transition_time_s=transition,
            transition_reached_in_video=bool(transition is not None and transition <= cursors[-1]),
            transition_keyframe_note="first recorded done/phase/active-contact change; mid fallback if absent",
            visibility_sample_order=[dict(arm=p["name"], sample_count=len(p["arrays"]["time_s"])) for p in panels],
            panels=[dict(name=p["name"], metrics=p["metrics"], execution_status=p["execution_status"],
                trace_prefix=p["trace_prefix"], recorded_task_success=p["qualified"],
                completed_horizon=p["metrics"]["completed_horizon"], terminal_index=p["last"],
                recorded_indices=p["indices"].tolist(), sample_time_s=p["arrays"]["time_s"][p["indices"]].tolist(),
                recorded_metric_names=[k for k in p["arrays"] if k.startswith("metric_")]) for p in panels])
        # All source/trace/geometry checks above are pure and precede Native/GL.
        v._check(budget)
        import mujoco

        model = mujoco.MjModel.from_xml_string(xml)
        if any(getattr(model, k) != dimensions[k] for k in ("nq", "nv", "nu", "neq")):
            raise ValueError("Compiled model dimensions differ from physical trace contract")
        model.vis.global_.fovy = cameras[VIEWS[0]]["vertical_fov_deg"]
        model.vis.global_.offwidth = max(v.SIZE, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(v.SIZE, model.vis.global_.offheight)
        for p in panels:
            v._check(budget)
            p.update(model=model, data=mujoco.MjData(model))
        encoder, probe = v._tools(budget, report, query_timeout_s=QUERY_TIMEOUT_S)
        report["versions"]["mujoco"] = mujoco.__version__
        v._check(budget)
        renderer = mujoco.Renderer(model, height=v.SIZE, width=v.SIZE)
        renderers.append(renderer)
        for p in panels:
            p["renderer"] = renderer
        for view, camera in cameras.items():
            v._check(budget)
            name, width = view+"-comparison.mp4", v.SIZE*len(panels)
            frames = _keyframes(_frames(mujoco, panels, camera, cursors, budget), output, view, key_indices, cursors, budget, report)
            v._encode(output/name, frames, width, encoder, budget, report)
            report["artifacts"][name] = v._probe(output/name, width, len(cursors), probe, budget, report, query_timeout_s=QUERY_TIMEOUT_S)
            _decode_keyframes(output/name, view, decoded_indices, encoder, budget, report, query_timeout_s=QUERY_TIMEOUT_S)
            v._check(budget)
            terminal_panels = [dict(p, indices=[p["last"]], snapshot_note=(
                "TERMINAL PHYSICAL" if p["arrays"]["done"][p["last"]] else "RECORDED END")+" / NOT IN MP4") for p in panels]
            terminal_cursor = max(float(p["arrays"]["time_s"][p["last"]]) for p in panels)
            terminal_rgb = next(_frames(mujoco, terminal_panels, camera, [terminal_cursor], budget))
            v._check(budget)
            from PIL import Image

            terminal_path = output/f"{view}-terminal-physical.png"
            with terminal_path.open("xb") as stream:
                Image.fromarray(terminal_rgb).save(stream, format="PNG")
            report["terminal_physical_frames"][terminal_path.name] = dict(path=str(terminal_path),
                sha256=_file_hash(terminal_path, budget), view=view, cursor_s=terminal_cursor, in_mp4=False,
                source="separate pre-encode literal terminal/end physical state; NOT IN MP4", pixel_inspected=False,
                panel_samples={p["name"]: dict(sample_index=p["last"], sample_time_s=float(p["arrays"]["time_s"][p["last"]]),
                    actual_duration_s=p["metrics"]["actual_duration_s"], done=bool(p["arrays"]["done"][p["last"]]),
                    failure=int(p["arrays"]["failure"][p["last"]])) for p in panels})
        v._check(budget)
        if len(report["keyframes"]) != len(VIEWS)*len(key_indices):
            raise ValueError("Missing exact pre-encode keyframes")
        if len(report["decoded_keyframes"]) != len(VIEWS)*len(decoded_indices) or len(report["terminal_physical_frames"]) != len(VIEWS):
            raise ValueError("Missing actual MP4-decoded keyframes or separate terminal snapshots")
        report.update(complete=True, status="EXPORTED")
    except v._Stopped as exc:
        report.update(reason=str(exc), artifacts={}, keyframes={}, decoded_frame_paths={}, decoded_keyframes={}, terminal_physical_frames={})
    finally:
        for renderer in reversed(renderers):
            renderer.close()
    with (output/"video.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report
