"""Supervised posthoc Stage2 FK diagnostics, never a new physics experiment.

Importing this module loads only stdlib/NumPy. run() authenticates a same-account
GPU validation recording before importing the exact-XML factory and MuJoCo.
Only compilation and mj_kinematics are used; recorded forces are never solved.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROM_EPS = 2e-6
FEET = ("LEFT_FOOT", "RIGHT_FOOT")
SHAPES = {2: "SPHERE", 3: "CAPSULE", 4: "ELLIPSOID", 5: "CYLINDER", 6: "BOX"}


def wall_radius(shape, size, rotation):
    """Literal gpu_env.py support radius along world Y, including its fallback."""
    shape, size, rotation = np.asarray(shape), np.asarray(size), np.asarray(rotation)
    normal = rotation[..., 1, :]
    return np.where(shape == 6, np.sum(np.abs(normal)*size, axis=-1),
        np.where(shape == 4, np.linalg.norm(normal*size, axis=-1),
            np.where(shape == 3, size[..., 0]+size[..., 1]*np.abs(normal[..., 2]),
                np.where(shape == 5, size[..., 0]*np.linalg.norm(normal[..., :2], axis=-1)
                    + size[..., 1]*np.abs(normal[..., 2]), size[..., 0]))))


def wall_gap(center, rotation, size, shape):
    """Signed front-wall clearance: actor is on negative Y, wall front is Y=0."""
    return -np.asarray(center)[..., 1]-wall_radius(shape, size, rotation)


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_json(v) for v in value]
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _verify(stream, expected, budget):
    digest = hashlib.sha256()
    while True:
        budget.check()
        block = stream.read(1024*1024)
        if not block:
            break
        digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("Changed or unsealed producer artifact: "+str(stream.name))
    stream.seek(0)


def _source(c, supervisor, bank, budget):
    identity = c["trace_job"]
    if not isinstance(identity, str) or Path(identity).name != identity or identity in ("", ".", ".."):
        raise ValueError("Require a same-account trace job ID")
    job = supervisor.get(identity)
    directory = Path(job["output"])
    config = job["config"]
    if (job["id"] != identity or job["state"] != "succeeded"
            or config.get("mode") != "gpu_validate" or config.get("operation") != "validate"
            or directory != Path(supervisor.directory).resolve()/identity or directory != directory.resolve()
            or any(config.get(k) != c[k] for k in ("bank_job", "fixture", "layout_id"))):
        raise ValueError("Require sealed same-account GPUvalidate of the exact bank/layout")
    files = job.get("details", {}).get("files", {})
    for name in ("evaluation.json", "traces.npz"):
        path = directory/name
        if path != path.resolve() or not path.is_file() or name not in files:
            raise ValueError("Missing or unsealed producer artifact: "+name)
    with (directory/"evaluation.json").open("rb") as stream:
        _verify(stream, files["evaluation.json"], budget)
        evaluation = json.load(stream)
    metadata, layout = bank["fixture_metadata"], bank["layout"]
    digest = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
    if (bank["fixture"] != c["fixture"] or layout["region_id"] != c["layout_id"]
            or digest != bank["model_xml_sha256"] or digest != metadata["model_xml_sha256"]
            or digest != layout["model_sha256"] or layout["scene"] != metadata["scene"]
            or evaluation.get("model_sha256") != digest
            or evaluation.get("geometry_id") != layout["geometry_id"]
            or evaluation.get("validation_job") != identity):
        raise ValueError("Exact bank/XML/recording binding mismatch")
    return job, evaluation


def stationary_support(metrics, row, target):
    """Separate current three-support validity from historical foot-load minima.

    The recorder saves admissible foot-force minima, not instantaneous per-hold
    foot_force. External world vectors are not that normal-force measurement.
    Low historical minima or an invalid row alone cannot prove current foot loss.
    """
    stationary = 1-FEET.index(target)
    epochs = {}
    for epoch in ("applied", "endpoint"):
        key = epoch+"_contact_valid"
        trace_valid, row_valid = metrics.get(key), row.get(key)
        if trace_valid is not None and row_valid is not None and bool(trace_valid) != bool(row_valid):
            raise ValueError("Recorded row/trace contact validity mismatch")
        minimum = metrics.get("foot_load_"+epoch+"_min_N")
        external = metrics.get("external_support_"+epoch+"_N")
        epochs[epoch] = dict(trace_contact_valid=trace_valid, row_contact_valid=row_valid,
            source_normal_min_so_far_N=None if minimum is None else minimum[stationary],
            external_force_world_N=None if external is None else external[stationary+2])
    valid = all(e["trace_contact_valid"] is not None and bool(e["trace_contact_valid"])
        and e["row_contact_valid"] is not None and bool(e["row_contact_valid"]) for e in epochs.values())
    minima = [e["source_normal_min_so_far_N"] for e in epochs.values()]
    loads_certified = all(v is not None and np.isfinite(v) and v > 5. for v in minima)
    ruled_out = valid or loads_certified
    return dict(stationary_foot=FEET[stationary], epochs=epochs, both_epochs_contact_valid=valid,
        lost_stationary_foot=False if ruled_out else None,
        status="RULED_OUT" if ruled_out else "INDETERMINATE",
        reason="Both recorded three-support epochs valid or both admissible load minima >5 N"
            if ruled_out else "No instantaneous per-hold foot_force recorded; minima are historical, not current")


def _feet(model, data):
    result = {}
    for foot in FEET:
        geom, site = model.geom(foot.lower()+"_geom"), model.site(foot.lower()+"_site")
        center = np.array(data.geom_xpos[geom.id])
        rotation = np.array(data.geom_xmat[geom.id]).reshape(3, 3)
        if int(model.geom_type[geom.id]) != 6:
            raise ValueError("Require the bank's BOX shoes for sole-center diagnostics")
        result[foot] = dict(shoe_center_m=center, R=rotation,
            sole_center_m=center-rotation[:, 2]*model.geom_size[geom.id, 2],
            END_site_m=np.array(data.site_xpos[site.id]),
            END_site_R=np.array(data.site_xmat[site.id]).reshape(3, 3),
            wall_gap_m=wall_gap(center, rotation, model.geom_size[geom.id], 6))
    return result


def run(c, budget, output, supervisor, bank) -> dict:
    """Diagnose literal final failure-10 poses; caller owns worker authorization."""
    budget.check()
    actual_before = dict(budget.actual)
    job, evaluation = _source(c, supervisor, bank, budget)
    directory = Path(job["output"])
    report = dict(complete=True, status="DIAGNOSED", source_job=job["id"],
        source_sha256={k: job["details"]["files"][k] for k in ("evaluation.json", "traces.npz")},
        model_sha256=bank["model_xml_sha256"], geometry_id=bank["layout"]["geometry_id"],
        scope="posthoc_kinematics_only_no_new_physics", physics_steps_executed=0,
        native_steps=0, native_intervals=0, episodes=0, policy_decisions=0,
        optimizer_calls=0, optimizer_updates=0, forces_recomputed=False,
        native_closed_loop_claimed=False, wall_front_y_m=0., wall_tolerance_m=ROM_EPS,
        numeric_FK="MuJoCo mj_kinematics on literal recorded qpos; float64 FK, GPU formula unchanged",
        sampling="First terminal snapshot of each frozen world; nominal .02s snapshots can round up the native failure time",
        diagnoses=[])
    with (directory/"traces.npz").open("rb") as stream:
        _verify(stream, report["source_sha256"]["traces.npz"], budget)
        with np.load(stream, allow_pickle=False) as trace:
            # Backend imports must stay behind authentication and the proven caller.
            import mujoco
            from boulder_v1.weight_shift_layout import make_fixture

            budget.check()
            model, _, _, _, _, metadata = make_fixture(bank, profile=None)
            if metadata["mjcf_xml"] != bank["fixture_metadata"]["mjcf_xml"]:
                raise ValueError("Factory did not compile the exact bank XML")
            if (model.nq, model.nv, model.nu) != (32, 31, 25):
                raise ValueError("Require the original Stage2 model dimensions")
            joints = model.actuator_trnid[:, 0]
            qi = model.jnt_qposadr[joints]
            names = [model.joint(int(j)).name for j in joints]
            root = int(model.jnt_bodyid[0])
            visible = (model.body_rootid[model.geom_bodyid] == root) & (model.geom_rgba[:, 3] > 0)
            starts = {s["id"]: s for s in bank["starts"]}
            if len(starts) != len(bank["starts"]):
                raise ValueError("Duplicate bank start IDs")
            for arm, trial in evaluation["arms"].items():
                budget.check()
                prefix = arm+"_"
                qpos, failure, done = (trace[prefix+k] for k in ("qpos", "failure", "done"))
                times, ids, targets = (trace[k] for k in (prefix+"time_s", "start_ids", "target_feet"))
                rows = trial["metrics"]
                count, worlds = qpos.shape[:2]
                if (qpos.shape != (count, len(rows), model.nq) or worlds != job["config"]["nworld"]
                        or failure.shape != (count, worlds) or done.shape != (count, worlds)
                        or ids.shape != (worlds,) or targets.shape != (worlds,)
                        or times.shape != (count,) or not count
                        or not np.allclose(times, np.arange(count)*.02, rtol=0, atol=1e-7)
                        or not np.isfinite(qpos).all()
                        or not np.array_equal(failure[-1], [r["failure"] for r in rows])):
                    raise ValueError("Malformed or mismatched recorded arm/world states: "+arm)
                metrics = {k[len(prefix+"metric_"):]: trace[k] for k in trace.files if k.startswith(prefix+"metric_")}
                if any(v.shape[:2] != (count, worlds) for v in metrics.values()):
                    raise ValueError("Metric trace does not match recorded arm/world axes")
                for world, row in enumerate(rows):
                    budget.check()
                    if row["start_id"] != str(ids[world]) or row["target_foot"] != str(targets[world]):
                        raise ValueError("Recorded start/target identity mismatch")
                    if row["failure"] != 10:
                        continue
                    terminal = np.flatnonzero(done[:, world])
                    if not len(terminal):
                        raise ValueError("Failure-10 world has no recorded terminal pose")
                    index = int(terminal[0])
                    if (not np.all(done[index:, world]) or not np.all(failure[index:, world] == 10)
                            or not np.all(qpos[index:, world] == qpos[index, world])):
                        raise ValueError("Recorded terminal world is not frozen")
                    cold_q = np.asarray(starts[row["start_id"]]["qpos"], float)
                    if cold_q.shape != (model.nq,) or not np.isfinite(cold_q).all():
                        raise ValueError("Invalid cold bank pose")
                    cold, actual = mujoco.MjData(model), mujoco.MjData(model)
                    cold.qpos[:] = cold_q
                    actual.qpos[:] = qpos[index, world]
                    mujoco.mj_kinematics(model, cold)
                    mujoco.mj_kinematics(model, actual)
                    budget.check()
                    rotations = np.asarray(actual.geom_xmat).reshape(-1, 3, 3)
                    gaps = wall_gap(actual.geom_xpos, rotations, model.geom_size, model.geom_type)
                    geoms = []
                    for gid in np.flatnonzero(visible):
                        budget.check()
                        geoms.append(dict(name=model.geom(int(gid)).name or f"geom#{gid}", geom_id=int(gid),
                            body_name=model.body(int(model.geom_bodyid[gid])).name,
                            gap_m=float(gaps[gid]), shape=SHAPES.get(int(model.geom_type[gid]), "FALLBACK"),
                            shape_id=int(model.geom_type[gid]), size=model.geom_size[gid].copy(),
                            center_m=np.array(actual.geom_xpos[gid]), R=rotations[gid].copy(),
                            radius_m=float(wall_radius(model.geom_type[gid], model.geom_size[gid], rotations[gid])),
                            contype=int(model.geom_contype[gid]), conaffinity=int(model.geom_conaffinity[gid])))
                    if not geoms or not np.isfinite([g["gap_m"] for g in geoms]).all():
                        raise ValueError("No finite visible actor FK geometry")
                    geoms.sort(key=lambda g: (g["gap_m"], g["geom_id"]))
                    offenders = [g["name"] for g in geoms if g["gap_m"] < -ROM_EPS]
                    recorded = {k: v[index, world] for k, v in metrics.items()}
                    support = stationary_support(recorded, row, row["target_foot"])
                    cold_feet, actual_feet = _feet(model, cold), _feet(model, actual)
                    feet = {}
                    for foot in FEET:
                        a, z = cold_feet[foot], actual_feet[foot]
                        feet[foot] = dict(cold=a, actual=z, sole_displacement_m=z["sole_center_m"]-a["sole_center_m"],
                            orientation_error_rad=float(np.arccos(np.clip((np.trace(a["R"].T@z["R"])-1.)/2., -1., 1.))))
                    joint = dict(names=names, cold_rad=cold_q[qi], actual_rad=actual.qpos[qi].copy(),
                        actual_minus_cold_rad=actual.qpos[qi]-cold_q[qi],
                        mapper_target_reference_rad=None, actual_minus_mapper_target_rad=None,
                        reference_scope="Mapper target is NOT the integrated controller reference")
                    target = recorded.get("mapper_target_reference")
                    if target is not None:
                        if target.shape != (model.nu,) or not np.isfinite(target).all():
                            raise ValueError("Malformed recorded mapper target reference")
                        joint.update(mapper_target_reference_rad=target, actual_minus_mapper_target_rad=actual.qpos[qi]-target)
                    diagnosis = dict(arm=arm, world=world, start_id=row["start_id"], target_foot=row["target_foot"],
                        failure=10, snapshot_index=index, last_recorded_index=count-1, snapshot_time_s=float(times[index]),
                        actual_duration_s=row.get("actual_duration_s"), cold_qpos=cold_q,
                        recorded_qpos=actual.qpos.copy(), visible_actor_geoms=geoms, worst5=geoms[:5],
                        wall_offenders=offenders, stationary_support=support,
                        attribution="WALL" if offenders and support["lost_stationary_foot"] is False else
                            "WALL_WITH_FOOT_LOSS_UNRESOLVED" if offenders else
                            "NO_RECONSTRUCTED_FAILURE10_CAUSE" if support["lost_stationary_foot"] is False else
                            "NO_WALL_OFFENDER_FOOT_LOSS_UNRESOLVED",
                        feet=feet, joints=joint, recorded_metrics=recorded,
                        controller_metrics={k: v for k, v in recorded.items() if k.startswith(("motor_", "controller_"))
                            or "error" in k or k == "torque_measurement_valid"})
                    diagnosis = _json(diagnosis)
                    report["diagnoses"].append(diagnosis)
                    label = f"{arm}/world-{world} start={row['start_id']} target={row['target_foot']} failure=10"
                    print(label+f" snapshot_t={times[index]:.9g} actual_t={row.get('actual_duration_s')}")
                    for geom in diagnosis["worst5"]:
                        print(label+" "+json.dumps({k: geom[k] for k in ("name", "gap_m", "shape", "center_m", "R")}, allow_nan=False))
                    for key in ("stationary_support", "feet", "joints", "controller_metrics"):
                        print(label+" "+key+"="+json.dumps(diagnosis[key], allow_nan=False))
    budget.check()
    if dict(budget.actual) != actual_before:
        raise RuntimeError("Posthoc FK diagnostic must not spend physics/optimizer counters")
    report.update(failure10_worlds=len(report["diagnoses"]), actual_resources=dict(budget.actual))
    report = _json(report)
    with (Path(output)/"diagnosis.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report
