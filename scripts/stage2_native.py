"""One supervised Native episode: constant goals or a sealed frozen NumPy actor.

Importing this module loads only stdlib/NumPy. The caller owns authorization,
bank provenance, output-directory creation and the Native integration fence.
Only run() imports the physical backend; tests replace that boundary with fakes.
"""
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np


DT = .002
PREPARATION_INTERVALS = 1250
TASK_INTERVALS = 5000
ALLOCATION_PERIOD = 50
DECISION_INTERVALS = 100
REFERENCE_TAU_S = 1.5
ACTION_SCALE = .25
LEG_STIFFNESS_SCALE = 3.
LEG_DAMPING_SCALE = math.sqrt(LEG_STIFFNESS_SCALE)
LIMBS = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
RATE_SCALES = np.array([.025, .5, .01])
COMMAND_BOUNDS = np.array([[-.1, .1], [0., 1.], [0., .01]])


def goal_rates(command, goal, period_s=.2):
    """Pure three-rate positive control; command tracking, NOT policy inference."""
    command, goal = np.asarray(command, float), np.asarray(goal, float)
    if (command.shape != (3,) or goal.shape != (3,) or not np.isfinite([command, goal]).all()
            or not math.isfinite(period_s) or period_s <= 0
            or np.any(goal < COMMAND_BOUNDS[:, 0]) or np.any(goal > COMMAND_BOUNDS[:, 1])
            or np.any(command < COMMAND_BOUNDS[:, 0]) or np.any(command > COMMAND_BOUNDS[:, 1])):
        raise ValueError("Require finite bounded [lateral, support_fraction, clearance] commands")
    return np.clip((goal-command)*[1., -1., 1.]/(RATE_SCALES*period_s), -1., 1.)


def positive_control_rates(command, goal, source_normal_N, velocity, *, root_x, cold_root_x, reference_velocity, target_contacts):
    """Constant-goal rates gated by measured shift, stability and reference settling."""
    action = goal_rates(command, goal)
    stable = _stable(velocity)
    settled = np.max(np.abs(reference_velocity), initial=0.) <= .03
    shifted = abs(root_x-(cold_root_x+goal[0])) <= .01
    if not (shifted and stable and settled):
        action[1] = min(action[1], 0.)
    if source_normal_N > 10. or not stable or not settled:
        action[2] = min(action[2], 0.)
    if target_contacts > 0:
        action[2] = min(action[2], .2)
    return action


def integrate_rates(command, action):
    action = np.asarray(action, float)
    if action.shape != (3,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1.):
        raise ValueError("Require three finite rates in [-1, 1]")
    return np.clip(np.asarray(command)+DT*RATE_SCALES*action*[1., -1., 1.],
                   COMMAND_BOUNDS[:, 0], COMMAND_BOUNDS[:, 1])


def box_gap(center, rotation, size, other_center, other_rotation, other_size):
    """GPU-equivalent whole-box 15-axis SAT lower bound, not sole-plane height."""
    a, b = np.asarray(rotation).T, np.asarray(other_rotation).T
    axes = np.concatenate((a, b, np.cross(a[:, None], b[None, :]).reshape(9, 3)))
    norms = np.linalg.norm(axes, axis=1)
    axes = axes/np.maximum(norms[:, None], 1e-10)
    radii = np.abs(axes@rotation)@size + np.abs(axes@other_rotation)@other_size
    return float(np.max(np.where(norms > 1e-6,
        np.abs(axes@(np.asarray(other_center)-center))-radii, -np.inf)))


def _json(value):
    if is_dataclass(value):
        return _json(asdict(value))
    if isinstance(value, Mapping):
        return {str(getattr(k, "value", k)): _json(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_json(v) for v in value]
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return getattr(value, "value", value)


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_frozen_policy(c, supervisor, bank):
    """Authenticate the selected same-account export before any episode charge."""
    from scripts import stage2_policy as portable, stage2_worker as worker
    if not c.get("trace_job") or not c.get("checkpoint_job") or not c.get("checkpoint"):
        raise ValueError("Native inference requires a sealed export trace_job and exact selected checkpoint")
    frozen = worker._checkpoint(c, supervisor)
    training = worker._producer(supervisor, frozen["policy_job"], ("gpu_train",),
        (frozen["checkpoint"]+"/manifest.json", frozen["checkpoint"]+"/state.npz", "result.json"))
    producer = worker._producer(supervisor, c["trace_job"], ("pose_opt",),
        ("portable-policy.npz", "portable-policy.json", "result.json"))
    ec = producer["config"]
    if (ec.get("operation") != "export" or any(ec.get(k) != c.get(k) for k in
            ("checkpoint_job", "checkpoint", "bank_job", "fixture", "layout_id"))):
        raise ValueError("Native export/checkpoint/exact-bank producer mismatch")
    selected_path = Path(supervisor.directory)/"POLICY_SELECTED.json"
    if selected_path != selected_path.resolve() or not selected_path.is_file():
        raise ValueError("Native policy inference requires the final same-account POLICY_SELECTED.json")
    selected = worker._read(selected_path)
    if (any(selected.get(k) != v for k, v in frozen.items())
            or selected.get("schema") != "stage2_policy_selection_v1"
            or selected.get("task_goal") != "redistribution" or selected.get("active_actions") != 2
            or selected.get("training_ended") is not True):
        raise ValueError("Native inference refuses stale, unselected or non-redistribution policies")
    validation = worker._producer(supervisor, selected["validation_job"], ("gpu_eval",),
        ("evaluation.json", "traces.npz", "model.xml"))
    evaluation = worker._read(Path(validation["output"])/"evaluation.json")
    if (validation["config"].get("operation") != "evaluate"
            or validation["config"].get("phase") != "validation"
            or validation["config"].get("checkpoint_job") != frozen["policy_job"]
            or validation["config"].get("checkpoint") != frozen["checkpoint"]
            or selected.get("validation_sha256") != validation["details"]["files"]["evaluation.json"]
            or evaluation.get("frozen_checkpoint") != frozen or evaluation.get("task_goal") != "redistribution"):
        raise ValueError("Frozen selection lacks its sealed matching validation producer")
    if worker.load_bank(c, supervisor, validated=True) != bank:
        raise ValueError("Native bank differs from its exact sealed validation artifact")
    if bank.get("stage2_qualification", {}).get("task_goal") != "redistribution":
        raise ValueError("Native actor requires a redistribution bank, not a reinterpreted task")
    manifest = worker._read(Path(training["output"])/frozen["checkpoint"]/"manifest.json")
    evidence = worker._read(Path(training["output"])/"result.json")
    contracts = portable._contracts(manifest, bank, worker)
    if (manifest.get("state_sha256") != frozen["state_sha256"]
            or evidence.get("complete") is not True or evidence.get("contracts") != contracts
            or evidence.get("task_goal") != "redistribution" or evidence.get("BC_attempts") != 0
            or evidence.get("teacher_targets") is not False or evidence.get("imitation") is not False):
        raise ValueError("Sealed policy manifest/state or scratch/no-teacher evidence mismatch")
    result = worker._read(Path(producer["output"])/"result.json")
    pins = {name: producer["details"]["files"][name] for name in ("portable-policy.npz", "portable-policy.json")}
    if (result.get("complete") is not True or result.get("status") != "FROZEN_ACTOR_EXPORTED"
            or result.get("frozen_checkpoint") != frozen or result.get("files") != pins
            or any(result.get(k) != 0 for k in ("optimizer_updates", "policy_decisions", "physics_intervals"))):
        raise ValueError("Portable export receipt does not bind the frozen checkpoint and files")
    infer = portable.load_portable(Path(producer["output"])/"portable-policy.npz", pins)
    metadata = infer.metadata
    if (metadata.get("frozen_checkpoint") != frozen or metadata.get("contracts") != contracts
            or metadata.get("config") != manifest["config"] or metadata.get("curriculum") != manifest["curriculum"]
            or metadata.get("geometry_id") != bank["layout"]["geometry_id"]
            or metadata.get("producer_result_sha256") != training["details"]["files"]["result.json"]
            or metadata.get("BC_attempts") != 0 or metadata.get("teacher_targets") is not False
            or metadata.get("imitation") is not False):
        raise ValueError("Portable actor metadata differs from the selected policy/family/bank")
    return SimpleNamespace(infer=infer, observation=portable.native_observation, metadata=metadata,
        proof=dict(export_job=producer["id"], frozen_checkpoint=frozen, portable_files=pins,
            selection_sha256=_sha(selected_path), validation_job=validation["id"],
            validation_sha256=selected["validation_sha256"], bank_job=c["bank_job"],
            bank_sha256=worker._sha(Path(supervisor.directory)/c["bank_job"]/"validated-bank.json"),
            geometry_id=bank["layout"]["geometry_id"], model_sha256=bank["model_xml_sha256"],
            profile_sha256=bank["layout"]["profile_sha256"]))


def _backend():
    import mujoco
    from boulder_v1.contact_geometry import canonical_geometry
    from boulder_v1.motor_skill import direct_motor_knot
    from boulder_v1.runtime import IMPEDANCE_GAINS, compute_pose_control, validate_reference_pose
    from boulder_v1.schema import Limb
    from boulder_v1.static_control import _static_source_error
    from boulder_v1.static_state import initialize_static_reference, _unexpected_loaded_contacts
    from boulder_v1.support import fresh_data
    from boulder_v1.support_allocation import allocate_support_forces
    from boulder_v1.weight_shift_layout import make_fixture
    from boulder_v1.weight_shift_posture import weight_shift_requests
    return SimpleNamespace(**locals())


def _limb_geoms(model, limb):
    """Include every geom on the effector subtree, not just the sensor's shoe."""
    body = int(model.geom(limb.value.lower()+"_geom").bodyid[0])
    bodies = {body}
    for child in range(body+1, model.nbody):
        if int(model.body_parentid[child]) in bodies:
            bodies.add(child)
    return set(np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))).tolist())


def _measure(b, model, data, scene, manager, intent, geom_groups, *, velocity=None):
    """Read the supplied solve without forwarding it or advancing owner clocks."""
    velocity = data.qvel if velocity is None else velocity
    feet = manager.foot_sensor.measure(model, data, scene, fresh=False)
    external = np.zeros((4, 3))
    raw, hands = [], {}
    foot_records = {l: dict(source_normal_N=0., source_force_world_N=np.zeros(3),
        all_normal_N=0., all_force_world_N=np.zeros(3), contacts=0, assembled_contacts=0, source_contacts=0,
        gap_m=0., tangential_speed_max_m_s=0., support_valid=False) for l in intent if l.is_foot}
    for index, contact in enumerate(data.contact):
        pair = (int(contact.geom1), int(contact.geom2))
        external_contact = model.body_rootid[model.geom_bodyid[pair[0]]] != model.body_rootid[model.geom_bodyid[pair[1]]]
        wrench = np.zeros(6)
        if contact.efc_address >= 0:
            b.mujoco.mj_contactForce(model, data, index, wrench)
        frame = np.asarray(contact.frame).reshape(3, 3)
        force_on_geom2 = frame.T@wrench[:3]
        jac1, jac2 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        b.mujoco.mj_jac(model, data, jac1, None, contact.pos, int(model.geom_bodyid[pair[0]]))
        b.mujoco.mj_jac(model, data, jac2, None, contact.pos, int(model.geom_bodyid[pair[1]]))
        relative = (jac2-jac1)@velocity
        tangential_speed = float(np.linalg.norm(relative-frame[0]*(frame[0]@relative)))
        row = dict(index=index, geoms=[model.geom(g).name for g in pair], geom_ids=pair,
            point_world_m=np.array(contact.pos), frame_world_from_contact=frame.T.copy(),
            distance_m=float(contact.dist), efc_address=int(contact.efc_address),
            external_between_roots=bool(external_contact),
            assembled=bool(contact.efc_address >= 0), wrench_contact_frame_on_geom2=wrench,
            relative_geom2_minus_geom1_velocity_world_m_s=relative, tangential_speed_m_s=tangential_speed,
            force_world_on_geom2_N=force_on_geom2.copy(), force_world_on_geom1_N=-force_on_geom2)
        raw.append(row)
        for limb in intent:
            for side in (0, 1):
                if pair[side] not in geom_groups[limb]:
                    continue
                force = force_on_geom2 if side == 1 else -force_on_geom2
                if external_contact:
                    external[LIMBS.index(limb.value)] += force
                if limb.is_foot:
                    record = foot_records[limb]
                    record["contacts"] += 1
                    record["assembled_contacts"] += int(contact.efc_address >= 0)
                    record["all_normal_N"] += float(wrench[0])
                    record["all_force_world_N"] += force
                    if wrench[0] > 1e-6:
                        record["tangential_speed_max_m_s"] = max(record["tangential_speed_max_m_s"], tangential_speed)
                    if pair[1-side] == model.geom("geom_"+intent[limb]).id:
                        record["source_contacts"] += 1
                        record["source_normal_N"] += float(wrench[0])
                        record["source_force_world_N"] += force
    valid_parts = []
    for limb in (b.Limb(name) for name in LIMBS):
        if limb.is_hand:
            att = manager.active_attachments().get(limb)
            force = np.array(manager._reaction(limb, data))
            cap = manager.grip_capacity(limb, scene.region(intent[limb]))
            geometry = manager._capture_measurement(limb, scene.region(intent[limb]), data, kinetic=False)
            load = float(np.linalg.norm(force))
            valid = bool(att is not None and att.region.id == intent[limb]
                and np.isfinite([*force, cap, geometry["penetration_m"], geometry["signed_geom_distance_m"]]).all()
                and cap > 0 and load <= cap and geometry["penetration_m"] < .001
                and geometry["signed_geom_distance_m"] <= .01)
            external[LIMBS.index(limb.value)] += force
            hands[limb] = dict(active=att is not None, valid=valid, load_N=load, capacity_N=cap,
                equality_force_world_on_actor_N=force, geometry=geometry)
        else:
            foot = feet[limb]
            valid = bool(foot.measurement_valid and foot.supporting and not foot.slipping
                and foot.support_regions == (intent[limb],)
                and np.isfinite([foot.normal_force, foot.tangential_speed, foot.friction_utilization]).all()
                and foot.normal_force > 5. and foot.tangential_speed <= .01
                and not any(c.normal_force > 1e-6 and not c.admissible for c in foot.contacts))
            shoe, hold = model.geom(limb.value.lower()+"_geom"), model.geom("geom_"+intent[limb])
            gap = box_gap(data.geom_xpos[shoe.id], data.geom_xmat[shoe.id].reshape(3, 3), shoe.size,
                data.geom_xpos[hold.id], data.geom_xmat[hold.id].reshape(3, 3), hold.size)
            foot_records[limb].update(gap_m=gap, support_valid=valid,
                sensor=foot, resultant_N=float(np.linalg.norm(foot_records[limb]["all_force_world_N"])))
        valid_parts.append(valid)
    allowed = {frozenset((l.value.lower()+"_geom", "geom_"+h)) for l, h in intent.items()}
    bad = b._unexpected_loaded_contacts(model, data, allowed)
    finite = bool(np.isfinite(external).all() and all(np.isfinite(
        [*r["wrench_contact_frame_on_geom2"], r["tangential_speed_m_s"]]).all() for r in raw))
    return dict(hands=hands, feet=foot_records, external_world_on_actor_N=external,
        support_valid=valid_parts, unintended_contacts=bad, finite=finite, native_contacts=raw)


def _allocation(b, model, data, scene, manager, intent, measurement, cold_feet, target, low, *, use_pressure_center=False):
    """Current gravity/Jacobians/capacities; planned forces are diagnostics ONLY."""
    if not _support_valid(measurement, target.value):
        raise ValueError("Current three-support geometry/capacity is not admissible")
    limbs = [b.Limb(n) for n in ("LEFT_FOOT", "RIGHT_FOOT", "LEFT_HAND", "RIGHT_HAND")
             if not (low and n == target.value)]
    rows, points, nominal = [], [], []
    gravity = np.zeros(model.nv)
    for body in range(1, model.nbody):
        jac = np.zeros((3, model.nv))
        b.mujoco.mj_jacBodyCom(model, data, jac, None, body)
        gravity -= jac.T@(model.body_mass[body]*model.opt.gravity)
    weight = -model.body_subtreemass[model.body("climber_root").id]*model.opt.gravity
    foot_constraints, hand_capacities = {}, {}
    for i, limb in enumerate(limbs):
        region = scene.region(intent[limb])
        if limb.is_foot:
            shoe = model.geom(limb.value.lower()+"_geom")
            eligible = [c for c in measurement["feet"][limb]["sensor"].contacts
                        if c.admissible and c.region_id == intent[limb]]
            if use_pressure_center:
                rotation = data.geom_xmat[shoe.id].reshape(3, 3)
                eligible = [c for c in eligible if c.normal_force > 0.
                    and ((np.asarray(c.point)-data.geom_xpos[shoe.id])@rotation)[2]/shoe.size[2] <= -.8]
            if eligible:
                measured = np.array([c.point for c in eligible], float)
                if use_pressure_center:
                    weights = np.array([c.normal_force for c in eligible], float)
                    if not np.isfinite(weights).all() or not np.isfinite(measured).all():
                        raise ValueError("Measured sole pressure points/weights must be finite")
                    total = float(weights.sum())
                    if not math.isfinite(total) or total <= 0.:
                        raise ValueError("Measured sole pressure requires finite positive total normal force")
                    point = np.sum(weights[:, None]*measured, axis=0)/total
                else:
                    point = np.mean(measured, axis=0)
            elif limb == target and not low:
                point = cold_feet[int(limb.value == "RIGHT_FOOT")].copy()
            else:
                raise ValueError("Stationary measured sole support point unavailable")
            if np.shape(point) != (3,) or not np.isfinite(point).all():
                raise ValueError("Measured or hypothetical foot allocation point must be finite")
            body = int(shoe.bodyid[0])
            foot_constraints[i] = (b.canonical_geometry(region).foot_surface_frame.rotation, min(1.8, region.friction))
            share = .8/sum(l.is_foot for l in limbs)
        else:
            site = data.site(limb.value.lower()+"_site")
            point, body, share = site.xpos.copy(), int(model.site_bodyid[site.id]), .1
            hand_capacities[i] = manager.grip_capacity(limb, region)
        jac = np.zeros((3, model.nv))
        b.mujoco.mj_jac(model, data, jac, None, point, body)
        rows.append(jac.T)
        points.append(point)
        nominal.extend(share*weight)
    rows = np.concatenate(rows, axis=1)
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    limits = model.actuator_gear[:, 0]*np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
    forces, diagnostics = b.allocate_support_forces(rows[:6], gravity[:6], nominal,
        foot_constraints=foot_constraints, hand_capacities=hand_capacities,
        motor_rows=rows[dofs], motor_bias=gravity[dofs], motor_limits=limits)
    torque = gravity[dofs]-rows[dofs]@forces
    if not np.isfinite(torque).all() or np.any(np.abs(torque) > limits):
        raise ValueError("Derived motor feedforward violates original capability")
    return torque, dict(support_order=[l.value for l in limbs], points_world_m=points,
        foot_point_mode="normal_force_weighted_sole_pressure_center" if use_pressure_center else "unweighted_admissible_contact_mean",
        planned_forces_world_N=np.asarray(forces).reshape(-1, 3), gravity_generalized=gravity,
        diagnostics=diagnostics, scope="estimated_only_no_force_injection")


def _support_valid(sample, target, four_point=False):
    parts = list(sample["support_valid"])
    if not four_point:
        parts[LIMBS.index(target)] = True
    return bool(all(parts) and sample["finite"] and not sample["unintended_contacts"]
        and all(not f["sensor"].slipping and f["tangential_speed_max_m_s"] <= .01 for f in sample["feet"].values()))


def _stable(velocity):
    return bool(np.isfinite(velocity).all() and np.linalg.norm(velocity[:3]) <= .02
        and np.linalg.norm(velocity[3:6]) <= .05 and np.max(np.abs(velocity[6:]), initial=0.) <= .1)


def _unloaded(foot):
    return bool(foot["contacts"] == 0 and foot["assembled_contacts"] == 0
        and np.isfinite([foot["gap_m"], foot["source_normal_N"], foot["all_normal_N"], foot["resultant_N"]]).all()
        and foot["gap_m"] > .0002 and 0. <= foot["source_normal_N"] <= 1.
        and 0. <= foot["all_normal_N"] <= 1. and foot["resultant_N"] <= 1.)


def _qualification(scored, metrics, status, four_point):
    """Fixed-horizon gates, separate from protocol completion and command intent."""
    window = scored[-251:]
    ready = bool(len(window) == 251 and all(r["ready"] for r in window))
    unload = bool(ready and all(r["unloaded"] for r in window))
    failures = [message for passed, message in (
        (status == "HORIZON" and len(scored) == TASK_INTERVALS, "Full 10s scored horizon not completed"),
        (metrics["valid_support_fraction"] >= .999, "Required support validity below .999"),
        (metrics["stable_fraction"] >= .9, "Stability below .9"),
        (ready, "Final continuous .5s readiness absent"),
        (four_point or unload, "Final continuous .5s genuine contact-free unload absent")) if not passed]
    return not failures, failures, unload


def _redistribution_qualification(scored, metrics, status):
    """Half of the first actual applied task load, never a substitute for separation."""
    _, failures, _ = _qualification(scored, metrics, status, True)
    target = scored[0]["target_foot"] if scored else None
    baseline = scored[0]["applied"]["feet"][target]["source_normal_N"] if scored else None
    baseline_valid = baseline is not None and math.isfinite(baseline) and baseline > 0.
    ticks = 0
    if baseline_valid:
        for row in reversed(scored):
            forces = [row[epoch]["feet"][target]["source_normal_N"] for epoch in ("applied", "endpoint")]
            if not row["ready"] or not all(f is not None and math.isfinite(f) and 0. <= f <= .5*baseline for f in forces):
                break
            ticks += 1
    else:
        failures.append("First applied task normal-force baseline must be finite and positive")
    if ticks < 251:
        failures.append("Final continuous .5s both-epoch target force <= half first applied baseline absent")
    return not failures, failures, max(0, ticks-1)*DT


def _foot_support_summary(rows, epoch):
    if not rows:
        return {}
    result = {}
    for limb in LIMBS[2:]:
        feet = [r[epoch]["feet"][limb] for r in rows]
        normal = np.asarray([f["source_normal_N"] for f in feet], float)
        friction = [f["sensor"].get("friction_utilization") for f in feet]
        measured = all(v is not None and math.isfinite(v) for v in friction)
        result[limb] = dict(source_normal_mean_N=float(normal.mean()), source_normal_min_N=float(normal.min()),
            source_normal_max_N=float(normal.max()), support_valid_fraction=sum(f["support_valid"] for f in feet)/len(feet),
            contact_fraction=sum(f["contacts"] > 0 for f in feet)/len(feet),
            loaded_slip_speed_max_m_s=max(f["tangential_speed_max_m_s"] for f in feet),
            friction_measurement_complete=measured, friction_utilization_max=max(friction) if measured else None)
    return result


def summarize(rows, names, limits):
    """Pure summaries of ALL measured intervals; never select only good motion."""
    if not rows:
        return dict(intervals=0, duration_s=0., valid_support_fraction=0., stable_fraction=0.)
    tau = np.array([r["motor_applied_torque_Nm"] for r in rows], float)
    delta = np.array([np.asarray(r["endpoint_qpos"])[7:]-np.asarray(r["pre_qpos"])[7:] for r in rows])
    normalized = tau/limits
    duration = len(rows)*DT
    result = dict(intervals=len(rows), duration_s=duration,
        valid_support_fraction=sum(r["valid_support"] for r in rows)/len(rows),
        stable_fraction=sum(r["stable"] for r in rows)/len(rows),
        ready_fraction=sum(r["ready"] for r in rows)/len(rows),
        motor_torque_RMS_Nm=np.sqrt(np.mean(tau*tau, axis=0)),
        motor_absolute_torque_integral_Nm_s=DT*np.abs(tau).sum(axis=0),
        motor_normalized_torque_squared_integral_s=DT*(normalized**2).sum(axis=0),
        absolute_work_J=float(np.abs(tau*delta).sum()), signed_work_J=float((tau*delta).sum()),
        raw_joint_jerk_squared_integral_rad2_s5=DT*sum(np.sum(np.square(np.asarray(r["raw_joint_jerk_rad_s3"], float))) for r in rows),
        filtered_joint_jerk_squared_integral_rad2_s5=DT*sum(np.sum(np.square(np.asarray(r["filtered_joint_jerk_rad_s3"], float))) for r in rows),
        jerk_difference_samples=sum(r["jerk_difference_sample"] for r in rows),
        contact_stability=dict(valid_intervals=sum(r["valid_support"] for r in rows),
            validity_changes=sum(a["valid_support"] != z["valid_support"] for a, z in zip(rows, rows[1:])),
            unload_changes=sum(a["unloaded"] != z["unloaded"] for a, z in zip(rows, rows[1:]))))
    groups = dict(arm=[any(s in n for s in ("shoulder", "elbow", "wrist")) for n in names],
        leg=[any(s in n for s in ("hip", "knee", "ankle")) for n in names],
        waist=[n.startswith("waist") for n in names], all=[True]*len(names))
    for group, mask in groups.items():
        result[group+"_effort"] = dict(absolute_torque_integral_Nm_s=float(DT*np.abs(tau[:, mask]).sum()),
            normalized_absolute_torque_integral_s=float(DT*np.abs(normalized[:, mask]).sum()),
            normalized_torque_squared_integral_s=float(DT*np.sum(normalized[:, mask]**2)),
            normalized_torque_squared_time_mean=float(np.mean(np.sum(normalized[:, mask]**2, axis=1))),
            absolute_work_J=float(np.abs((tau*delta)[:, mask]).sum()),
            signed_work_J=float((tau*delta)[:, mask].sum()))
    for epoch in ("applied", "endpoint"):
        result[epoch+"_foot_support"] = _foot_support_summary(rows, epoch)
        forces = np.array([r[epoch]["external_world_on_actor_N"] for r in rows], float)
        normal = np.array([r[epoch]["feet"][r["target_foot"]]["source_normal_N"] for r in rows], float)
        resultant = np.array([r[epoch]["feet"][r["target_foot"]]["resultant_N"] for r in rows], float)
        result[epoch+"_force"] = dict(mean_external_world_on_actor_N=forces.mean(axis=0),
            external_impulse_Ns=DT*forces.sum(axis=0), target_source_normal_mean_N=float(normal.mean()),
            target_source_normal_min_N=float(normal.min()), target_source_normal_max_N=float(normal.max()),
            target_resultant_max_N=float(resultant.max()))
    for label, key in (("root", "endpoint_qpos"), ("pelvis", "pelvis_position_m"),
                       ("hip", "hip_position_m"), ("foot", "foot_position_m")):
        values = np.array([r[key] for r in rows], float)
        start = np.asarray(rows[0]["pre_qpos"][:3]) if label == "root" else np.asarray(rows[0]["pre_"+key])
        if label == "root":
            values = values[:, :3]
        differences = np.diff(np.concatenate((start[None], values)), axis=0)
        result[label+"_motion"] = dict(translation_path_m=np.linalg.norm(differences, axis=-1).sum(axis=0),
            displacement_max_m=np.linalg.norm(values-start, axis=-1).max(axis=0), final_position_m=values[-1])
    for label in ("pelvis", "foot"):
        rotation = np.asarray([rows[0]["pre_"+label+"_rotation"]]+[r[label+"_rotation"] for r in rows], float)
        relative = np.swapaxes(rotation[:-1], -1, -2)@rotation[1:]
        original = np.swapaxes(rotation[0], -1, -2)@rotation[1:]
        angle = np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1)-1.)/2., -1., 1.))
        displacement = np.arccos(np.clip((np.trace(original, axis1=-2, axis2=-1)-1.)/2., -1., 1.))
        result[label+"_motion"].update(orientation_path_rad=angle.sum(axis=0), orientation_max_rad=displacement.max(axis=0))
        if label == "foot":
            yaw = np.unwrap(np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0]), axis=0)
            result[label+"_motion"].update(yaw_min_rad=yaw.min(axis=0), yaw_max_rad=yaw.max(axis=0),
                yaw_absolute_path_rad=np.abs(np.diff(yaw, axis=0)).sum(axis=0))
    quaternion = np.array([rows[0]["pre_qpos"][3:7]]+[r["endpoint_qpos"][3:7] for r in rows], float)
    result["root_motion"].update(orientation_path_rad=float(np.sum(2.*np.arccos(np.clip(
        np.abs(np.sum(quaternion[:-1]*quaternion[1:], axis=1)), 0., 1.)))),
        orientation_max_rad=float(np.max(2.*np.arccos(np.clip(np.abs(quaternion[1:]@quaternion[0]), 0., 1.)))))
    result["root_linear_speed_max_m_s"] = max(np.linalg.norm(r["endpoint_qvel"][:3]) for r in rows)
    result["root_angular_speed_max_rad_s"] = max(np.linalg.norm(r["endpoint_qvel"][3:6]) for r in rows)
    result["joint_speed_max_rad_s"] = max(np.max(np.abs(r["endpoint_qvel"][6:])) for r in rows)
    return _json(result)


def run(c, budget, output, supervisor, bank) -> dict:
    """Spend one nonrefundable episode on 1250 prep + 5000 task Native intervals.

    complete means the protocol reached its horizon OR an observed physical
    failure. It never implies qualification. Operational exceptions propagate to
    the supervisor; no retry/reset or reservation refund is performed here.
    """
    if c.get("perturb", False):
        raise ValueError("Native perturbation is not implemented; do not silently omit it")
    output = Path(output)
    learned = c.get("checkpoint") is not None or c.get("checkpoint_job") is not None
    goal = None if learned else np.array([c["lateral_m"], c["support_fraction"], c["clearance_m"]], float)
    if not learned:
        goal_rates(np.array([0., 1., 0.]), goal)
    if type(c.get("decisions")) is not int or c["decisions"] < 50:
        raise ValueError("Native Stage2 requires decisions >= 50 (one decision per .2s)")
    if c.get("target_foot") not in LIMBS[2:]:
        raise ValueError("Designate LEFT_FOOT or RIGHT_FOOT")
    if not learned and c.get("trace_job") is not None:
        raise ValueError("Native command replay is not supported; trace_job must name a selected policy export")
    starts = bank["starts"]
    candidate = c.get("candidate", 0)
    if type(candidate) is not int or not 0 <= candidate < len(starts):
        raise ValueError("Invalid Native bank start index")
    controller = bank["controller"]
    if (controller.get("action_scale") != ACTION_SCALE
            or controller.get("reference_tau_s", REFERENCE_TAU_S) != REFERENCE_TAU_S
            or controller.get("allocation_period_intervals", 50) != 50
            or controller.get("reference_velocity_scale") not in (0, 1)
            or controller.get("nominal_feet_fraction", .8) != .8):
        raise ValueError("Require Stage2/GPU parity: tau=1.5, action=.25, allocation=50, feet prior=.8")
    pose = starts[candidate]
    policy = _load_frozen_policy(c, supervisor, bank) if learned else None
    observation_size = getattr(policy, "observation_size", 635)
    policy_task_goal = getattr(policy, "task_goal", "redistribution")
    active_actions = 2 if policy_task_goal == "redistribution" else 3
    if (observation_size not in (635, 671) or policy_task_goal not in ("redistribution", "unload")
            or (observation_size == 671 and policy.proof.get("observation_size") != 671)):
        raise ValueError("Unsupported or unproven Native policy ABI")
    budget.charge("episodes")
    b = _backend()
    model, data, scene, profile, _, metadata = b.make_fixture(bank, profile=None)
    if learned and (metadata != bank["fixture_metadata"] or profile.to_dict() != bank["physical_parameters"]
            or scene.to_dict() != bank["fixture_metadata"]["scene"]):
        raise ValueError("Native fixture/model/scene/profile differs from the sealed policy-family bank")
    (output/"model.xml").write_text(metadata["mjcf_xml"])
    joints = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    names = [model.joint(int(j)).name for j in joints]
    kp, kd = {}, {}
    for name in names:
        kind = name.removeprefix("left_").removeprefix("right_").split("_")[0]
        stiffness, damping = b.IMPEDANCE_GAINS[kind]
        if kind in ("hip", "knee", "ankle"):
            stiffness, damping = LEG_STIFFNESS_SCALE*stiffness, LEG_DAMPING_SCALE*damping
        kp[name], kd[name] = stiffness, damping
    limits = model.actuator_gear[:, 0]*np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
    if (model.nu != 25 or model.nq != 32 or model.nv != 31 or float(model.opt.timestep) != DT
            or not np.array_equal(qi, np.arange(7, 32)) or not np.array_equal(vi, np.arange(6, 31))):
        raise ValueError("Require the original baseline 25 direct motors on the 2 ms Native clock")
    intent = {b.Limb(n): scene.start_configuration[b.Limb(n)] for n in LIMBS}
    target = b.Limb(c["target_foot"])
    four_point = bool(not learned and goal[0] == 0. and goal[1] == 1. and goal[2] == 0.)
    redistribution = bool(policy_task_goal == "redistribution" if learned else (goal[2] == 0. and goal[1] < 1.))
    task_goal = "redistribution" if redistribution else "four_point_hold" if four_point else "unload"
    q0 = np.array(pose["qpos"], float)
    preload, fixed = (np.asarray(pose[k], float) for k in ("preload", "stance_feedforward"))
    if any(v.shape != (25,) or not np.isfinite(v).all() or np.any(np.abs(v) > limits) for v in (preload, fixed)):
        raise ValueError("Original bank preload/feedforward exceeds compiled motor limits")
    rows, trace = [], []
    status, reason, decisions_count = "RUNNING", "", 0
    ready_ticks = unload_ticks = prep_ticks = 0
    redistribution_ticks = 0
    task_force_baseline, last_epoch_forces, last_task_ready = None, [0., 0.], False
    max_unload_ticks = 0
    action, command = np.zeros(3), np.array([0., 1., 0.])
    caches = {"low": fixed.copy(), "high": fixed.copy()}
    cache_valid = dict(low=False, high=True)
    plans, allocations = {}, []
    previous_acceleration = np.zeros(25)
    filtered_acceleration = np.zeros(25)
    saturation_ticks = 0
    source_separated = False
    integrated_intervals = 0
    failed_interval = None
    policy_records, policy_error = [], None
    inference_calls = 0
    allocation_last_tick = -ALLOCATION_PERIOD
    cached_feedforward = fixed.copy()
    previous_action = np.zeros(26)
    mapper_reference, mapper_root = q0[qi].copy(), q0[:3].copy()
    mapper_valid, mapper_fraction = True, 1.
    separated, forbidden = np.zeros(4, bool), np.zeros((4, 4), bool)
    support_ticks, release_ticks = np.zeros(4, int), np.zeros(2, int)
    source = (np.array([("left_hand", "left_foot", "right_hand", "right_foot").index(intent[b.Limb(n)])
        for n in LIMBS], int) if learned else None)
    with budget.native_guard():
        reference, manager = b.initialize_static_reference(model, data, scene, profile, q0, intent)
        scene = manager.scene
        if not np.allclose(reference.qpos, q0, rtol=0, atol=1e-12):
            raise ValueError("Source admission changed the cold bank reference")
        manager.enable_fatigue()
        cold = b.mujoco.MjData(model)
        cold.qpos[:] = q0
        b.mujoco.mj_kinematics(model, cold)
        hands = np.array([cold.site(n.lower()+"_site").xpos.copy() for n in LIMBS[:2]])
        normals = np.array([cold.site(n.lower()+"_site").xmat.reshape(3, 3)[:, 2].copy() for n in LIMBS[:2]])
        feet = np.array([cold.site(n.lower()+"_site").xpos.copy() for n in LIMBS[2:]])
        shoes = np.array([cold.geom(n.lower()+"_geom").xmat.reshape(3, 3).copy() for n in LIMBS[2:]])
        geom_groups = {l: _limb_geoms(model, l) for l in intent}
        qref, vref = q0.copy(), np.zeros(model.nv)
        warnings = tuple(int(w.number) for w in data.warning)
        origin_time = float(data.time)
        root_body = model.body("climber_root").id

        def trajectory(d):
            hip = np.array([d.xpos[root_body]+d.xmat[root_body].reshape(3, 3)@offset
                for offset in ([-.1275, 0., -.049], [.1275, 0., -.049])])
            return dict(time_s=float(d.time-origin_time), qpos=d.qpos.copy(), qvel=d.qvel.copy(),
                ctrl=d.ctrl.copy(), eq_active=d.eq_active.copy(), pelvis_position_m=d.xpos[root_body].copy(),
                endpoint_geometry_valid=True,
                pelvis_rotation=d.xmat[root_body].reshape(3, 3).copy(), hip_position_m=hip,
                foot_position_m=np.array([d.geom(n.lower()+"_geom").xpos.copy() for n in LIMBS[2:]]),
                foot_rotation=np.array([d.geom(n.lower()+"_geom").xmat.reshape(3, 3).copy() for n in LIMBS[2:]]))

        trace.append(trajectory(b.fresh_data(model, data)))
        for tick in range(PREPARATION_INTERVALS+TASK_INTERVALS):
            task = tick >= PREPARATION_INTERVALS
            task_tick = tick-PREPARATION_INTERVALS
            if task and task_tick == 0 and prep_ticks < 251:
                status, reason = "PHYSICAL_FAILURE", "Four-point preparation never attained continuous .5s readiness"
                break
            if learned and task and task_tick == 0:
                # GPU task reset retains actual prepared physics/fatigue, but seeds controller caches from the bank.
                caches = {"low": fixed.copy(), "high": fixed.copy()}
                cache_valid = dict(low=False, high=True)
                cached_feedforward = fixed.copy()
            before = float(data.time)
            try:
                pre = b.fresh_data(model, data)
                pre_state = trajectory(pre)
                pre_measurement = _measure(b, model, pre, scene, manager, intent, geom_groups)
            except (ValueError, FloatingPointError) as exc:
                status, reason = "PHYSICAL_FAILURE", "Pre-command measurement failed: "+str(exc)
                break
            error = b._static_source_error(model, data)
            if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
                error = "Undeclared external force before Native integration"
            if tick >= 100 and not _support_valid(pre_measurement, target.value, not task or four_point):
                error = "Required pre-command support/slip/hand geometry is not admissible"
            if error or not pre_measurement["finite"]:
                status, reason = "PHYSICAL_FAILURE", error or "Nonfinite pre-command contact measurement"
                break
            mapper = None
            next_qref, next_vref = qref, vref
            if task:
                if task_tick % DECISION_INTERVALS == 0:
                    budget.charge("policy_decisions")
                    decisions_count += 1
                    if learned:
                        state = dict(reference=qref[qi].copy(), rate=vref[vi].copy(), previous_action=previous_action.copy(),
                            stamina=np.array([manager.stamina[b.Limb(n)] for n in LIMBS[:2]]),
                            ticks=task_tick, ready_ticks=max(ready_ticks-1, 0), source=source.copy(), target_foot=target.value,
                            commands=command.copy(), raw_action=action.copy(), mapper_target_reference=mapper_reference.copy(),
                            mapper_virtual_root_position=mapper_root.copy(), mapper_valid=mapper_valid,
                            mapper_valid_fraction=mapper_fraction, cached_low_Nm=caches["low"].copy(),
                            cached_high_Nm=caches["high"].copy(), low_valid=cache_valid["low"], high_valid=cache_valid["high"],
                            allocation_last_tick=allocation_last_tick, cached_feedforward_Nm=cached_feedforward.copy(),
                            separated=separated.copy(), support_ticks=support_ticks.copy(), forbidden=forbidden.copy(),
                            release_ticks=release_ticks.copy(), admitted=True, skill_complete=False,
                            perturb=False, bank_index=candidate, nworld=1, task_goal=policy_task_goal,
                            cold_foot_positions=feet.copy(), intervals=task_tick,
                            target_force_initial_N=task_force_baseline if task_tick else 0.,
                            target_force_applied_N=last_epoch_forces[0], target_force_endpoint_N=last_epoch_forces[1],
                            three_support_ready=last_task_ready, redistribution_ticks=redistribution_ticks,
                            unload_ticks=unload_ticks)
                        observation = actor = None
                        try:
                            observation = np.asarray(policy.observation(model, pre, scene, profile, bank, pose, pre_measurement, state), np.float32)
                            if observation.shape != (observation_size,) or not np.isfinite(observation).all():
                                raise ValueError(f"Native policy requires a finite current ({observation_size},) observation")
                            inference_calls += 1
                            actor = np.asarray(policy.infer(observation), np.float32)
                            if actor.shape != (26,) or not np.isfinite(actor).all():
                                raise ValueError("Frozen actor must return a finite (26,) carrier")
                            policy_records.append(dict(task_ticks=task_tick, native_time_s=before,
                                observations=observation.copy(), actor_actions=actor.copy()))
                            action = (policy.action_rates(actor, target.value) if hasattr(policy, "action_rates")
                                else np.r_[np.clip(actor[:2], -1., 1.), 0.])
                        except (ValueError, KeyError, TypeError, AttributeError, FloatingPointError, OverflowError) as exc:
                            status, reason = "PHYSICAL_FAILURE", "Native observation/frozen inference failed: "+str(exc)
                            policy_error = _json(dict(task_tick=task_tick, reason=reason, positive_control_fallback=False,
                                observation_shape=list(observation.shape) if observation is not None else None,
                                actor_shape=list(actor.shape) if actor is not None else None,
                                observation=observation if observation is not None and observation.shape == (observation_size,) else None))
                            break
                    else:
                        action = positive_control_rates(command, goal,
                            pre_measurement["feet"][target]["source_normal_N"], pre.qvel,
                            root_x=float(pre.qpos[0]), cold_root_x=float(q0[0]), reference_velocity=vref[vi],
                            target_contacts=pre_measurement["feet"][target]["contacts"])
                if learned and hasattr(policy, "decode_rates"):
                    action = policy.decode_rates(actor, target.value, command.copy())
                command = integrate_rates(command, action)
                mapper = b.weight_shift_requests(q0, qref[qi], command[0], command[2],
                    int(target.value == "RIGHT_FOOT"), hands, normals, feet, shoes,
                    model.jnt_range[joints], names, reference_tau_s=REFERENCE_TAU_S, action_scale=ACTION_SCALE, xp=np)
                if not bool(mapper.valid):
                    status, reason = "PHYSICAL_FAILURE", "Cold-frame geometric mapper rejected the bounded goal"
                    break
                try:
                    knot = b.direct_motor_knot(model, qref, vref, np.r_[ACTION_SCALE*mapper.motor_requests, 0.], dt=DT)
                except (ValueError, FloatingPointError) as exc:
                    status, reason = "PHYSICAL_FAILURE", "Original bounded reference integrator: "+str(exc)
                    break
                next_qref, next_vref = np.array(knot.q_ref), np.array(knot.qd_ref)
            if tick >= 100 and (tick % ALLOCATION_PERIOD == 0):
                for endpoint in (("low", "high") if task else ("high",)):
                    try:
                        torque, plan = _allocation(b, model, pre, scene, manager, intent, pre_measurement,
                            feet, target, endpoint == "low", use_pressure_center=task)
                        caches[endpoint], cache_valid[endpoint] = torque, True
                        plans[endpoint] = plan
                    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                        cache_valid[endpoint] = False
                        plans[endpoint] = dict(error=str(exc))
                    allocations.append(dict(interval_index=tick, endpoint=endpoint,
                        valid=cache_valid[endpoint], plan=plans[endpoint]))
                if task:
                    allocation_last_tick = task_tick
            if tick < 100:
                blend = tick/100.
                blend = blend*blend*(3.-2.*blend)
                ff = (1.-blend)*preload+blend*fixed
            elif not task:
                ff = caches["high"]
            else:
                fraction = command[1]
                ff = ((1.-fraction)*caches["low"] if fraction < 1. else np.zeros(25))
                ff = ff+(fraction*caches["high"] if fraction > 0. else np.zeros(25))
            chosen_valid = (cache_valid["high"] if not task else
                ((command[1] >= 1. or cache_valid["low"]) and (command[1] <= 0. or cache_valid["high"])))
            if tick >= 100 and not chosen_valid:
                status, reason = "PHYSICAL_FAILURE", "Measured support allocation unavailable for the commanded blend"
                break
            try:
                control = b.compute_pose_control(model, data, dict(zip(names, next_qref[qi])),
                    kp=kp, kd=kd,
                    target_velocity=dict(zip(names, controller["reference_velocity_scale"]*next_vref[vi])),
                    feedforward=dict(zip(names, ff)))
                release = manager.evaluate_and_update()
            except (ValueError, FloatingPointError) as exc:
                status, reason = "PHYSICAL_FAILURE", "Native control/grasp guard: "+str(exc)
                break
            if any(not d.maintain for d in release.values()) or any(not manager.is_attached(b.Limb(n)) for n in LIMBS[:2]):
                status, reason = "PHYSICAL_FAILURE", "Native pre-command grasp capacity/geometry release"
                break
            b.mujoco.mj_step(model, data)
            integrated_intervals += 1
            clock_valid = abs(float(data.time)-before-DT) <= 1e-12 and tuple(int(w.number) for w in data.warning) == warnings
            applied = end = None
            try:
                if clock_valid:
                    manager.completed_native_step(before, applied_data=data)
                # mj_step retains preintegration geometry with endpoint qvel,
                # matching the existing Native sensor and GPU applied epoch.
                applied = _measure(b, model, data, scene, manager, intent, geom_groups)
                endpoint = b.fresh_data(model, data)
                end = _measure(b, model, endpoint, scene, manager, intent, geom_groups)
            except (ValueError, FloatingPointError) as exc:
                status, reason = "PHYSICAL_FAILURE", "Native interval measurement/fatigue failed: "+str(exc)
                failed_interval = _json(dict(interval_index=tick, phase="task" if task else "prepare",
                    command_interval_start_s=tick*DT, native_time_s=float(data.time),
                    applied=applied, endpoint=end, measurement_complete=False, physical_valid=False, reason=reason,
                    pre_qpos=pre.qpos.copy(), pre_qvel=pre.qvel.copy(), actual_qpos=data.qpos.copy(),
                    actual_qvel=data.qvel.copy(), ctrl=data.ctrl.copy(), qfrc_actuator=data.qfrc_actuator.copy()))
                # Invoke the original release owner even when another measurement failed.
                try:
                    manager.evaluate_and_update(applied_data=data)
                except (ValueError, FloatingPointError):
                    pass
                break
            end_state = trajectory(endpoint)
            # Preserve both epochs BEFORE the real manager can detach an invalid grasp.
            release_error = None
            try:
                release = manager.evaluate_and_update(applied_data=data) if clock_valid else {}
            except (ValueError, FloatingPointError) as exc:
                release, release_error = {}, str(exc)
            if not clock_valid:
                manager.synchronize_from_live()
            qref, vref = next_qref, next_vref
            if task:
                previous_action = np.r_[mapper.motor_requests, action[1]]
                mapper_reference = np.asarray(mapper.target_reference).copy()
                mapper_root = np.asarray(mapper.virtual_root_position).copy()
                mapper_valid, mapper_fraction = bool(mapper.valid), float(mapper.valid_fraction)
                cached_feedforward = ff.copy()
            four_valid = _support_valid(applied, target.value, True) and _support_valid(end, target.value, True)
            valid = four_valid if not task or four_point else (
                _support_valid(applied, target.value) and _support_valid(end, target.value))
            stable = _stable(data.qvel) and _stable(endpoint.qvel)
            ready = valid and stable and clock_valid
            if task:
                last_epoch_forces = [sample["feet"][target]["source_normal_N"] for sample in (applied, end)]
                if task_tick == 0:
                    task_force_baseline = last_epoch_forces[0]
                reduced = (ready and task_force_baseline is not None and math.isfinite(task_force_baseline)
                    and task_force_baseline > 0. and all(f is not None and math.isfinite(f)
                        and 0. <= f <= .5*task_force_baseline for f in last_epoch_forces))
                redistribution_ticks = redistribution_ticks+1 if reduced else 0
                last_task_ready = ready
            if task:
                ready_ticks = ready_ticks+1 if ready else 0
            else:
                prep_ticks = prep_ticks+1 if ready else 0
            unloaded = bool(task and not four_point and ready
                and _unloaded(applied["feet"][target]) and _unloaded(end["feet"][target]))
            unload_ticks = unload_ticks+1 if unloaded else 0
            max_unload_ticks = max(max_unload_ticks, unload_ticks)
            acceleration = (endpoint.qvel[vi]-pre.qvel[vi])/DT
            previous_filtered = filtered_acceleration.copy()
            filtered_acceleration += (1.-math.exp(-DT/.05))*(acceleration-filtered_acceleration)
            raw_jerk = (acceleration-previous_acceleration)/DT if rows else np.zeros(25)
            filtered_jerk = (filtered_acceleration-previous_filtered)/DT if rows else np.zeros(25)
            previous_acceleration = acceleration
            torque = data.qfrc_actuator[vi].copy()
            saturation_ticks = saturation_ticks+1 if any(control.saturated) else 0
            row = dict(interval_index=tick, task_interval_index=task_tick if task else None,
                phase="task_redistribution" if task and redistribution else "task_hold" if task and four_point else "task_unload" if task else "prepare",
                command_interval_start_s=tick*DT, time_s=(tick+1)*DT,
                pre_qpos=pre.qpos.copy(), pre_qvel=pre.qvel.copy(), endpoint_qpos=endpoint.qpos.copy(),
                endpoint_qvel=endpoint.qvel.copy(), applied=applied, endpoint=end, target_foot=target.value,
                valid_support=valid, applied_contact_valid=_support_valid(applied, target.value, not task or four_point),
                endpoint_contact_valid=_support_valid(end, target.value, not task or four_point), stable=stable, ready=ready,
                readiness_s=max(0, (ready_ticks if task else prep_ticks)-1)*DT, unloaded=unloaded,
                unload_window_s=max(0, unload_ticks-1)*DT, command=command.copy(), raw_action=action.copy(),
                reference_qpos=qref.copy(), reference_qvel=vref.copy(), mapper=mapper._asdict() if mapper is not None else None,
                motor_control=control, motor_feedforward_Nm=ff.copy(), motor_applied_torque_Nm=torque,
                allocation_valid=dict(cache_valid), cached_low_Nm=caches["low"].copy(), cached_high_Nm=caches["high"].copy(),
                stamina={l: manager.stamina[l] for l in manager.stamina}, fatigue=manager.fatigue_snapshot(),
                raw_joint_acceleration_rad_s2=acceleration, filtered_joint_acceleration_rad_s2=filtered_acceleration.copy(),
                raw_joint_jerk_rad_s3=raw_jerk, filtered_joint_jerk_rad_s3=filtered_jerk,
                jerk_difference_sample=bool(rows), clock_valid=clock_valid)
            for key in ("pelvis_position_m", "pelvis_rotation", "hip_position_m", "foot_position_m", "foot_rotation"):
                row[key], row["pre_"+key] = end_state[key], pre_state[key]
            rows.append(_json(row))
            trace.append(end_state | dict(eq_active=data.eq_active.copy()))
            errors = []
            if release_error:
                errors.append("Native grasp evaluator: "+release_error)
            if not clock_valid:
                errors.append("Numerical recovery, warning or discontinuous Native clock")
            if any(not d.maintain for d in release.values()) or any(not manager.is_attached(b.Limb(n)) for n in LIMBS[:2]):
                errors.append("Native applied/endpoint grasp capacity/geometry release")
            if task and not valid:
                errors.append("Required real support/slip/unintended-contact gate failed")
            if any(f["sensor"].slipping or f["tangential_speed_max_m_s"] > .01
                   for sample in (applied, end) for f in sample["feet"].values()):
                errors.append("Original loaded-foot slip limit exceeded")
            if task and not four_point:
                afoot, efoot = applied["feet"][target], end["feet"][target]
                if source_separated and (afoot["source_contacts"] or efoot["source_contacts"] or efoot["gap_m"] <= 0.):
                    errors.append("One-way selected source-foot recontact")
                source_separated |= bool(not afoot["source_contacts"] and not efoot["source_contacts"] and efoot["gap_m"] > .0002)
                if learned:
                    moving = LIMBS.index(target.value)
                    separated[moving] = source_separated
                    forbidden[moving, source[moving]] = source_separated
                    for limb in (b.Limb(n) for n in LIMBS[2:]):
                        i = LIMBS.index(limb.value)
                        supported = applied["feet"][limb]["support_valid"] and end["feet"][limb]["support_valid"]
                        support_ticks[i] = support_ticks[i]+1 if separated[i] and supported else 0
                    for i, name in enumerate(LIMBS[:2]):
                        release_ticks[i] = release_ticks[i]+1 if not end["hands"][b.Limb(name)]["active"] else 0
            if applied["unintended_contacts"] or end["unintended_contacts"] or not applied["finite"] or not end["finite"]:
                errors.append("Invalid or unintended actual contact")
            if error := b._static_source_error(model, data):
                errors.append(error)
            try:
                b.validate_reference_pose(model, endpoint.qpos)
            except ValueError as exc:
                errors.append(str(exc))
            if (np.any(data.qfrc_applied) or np.any(data.xfrc_applied) or np.any(data.qfrc_actuator[:6])
                    or not np.isfinite(torque).all() or np.any(np.abs(torque) > limits)):
                errors.append("Original actuation/no-external-force invariant failed")
            if saturation_ticks >= 250:
                errors.append("Original .5s persistent motor saturation gate failed")
            if errors:
                status, reason = "PHYSICAL_FAILURE", "; ".join(errors)
                break
        else:
            status, reason = "HORIZON", "Full fixed-horizon protocol measured; qualification evaluated independently"
        try:
            terminal = trajectory(b.fresh_data(model, data))
        except (ValueError, FloatingPointError):
            terminal = trajectory(data)
            terminal["endpoint_geometry_valid"] = False
        if terminal["time_s"] == trace[-1]["time_s"]:
            trace[-1] = terminal
        else:
            trace.append(terminal)
    scored = [r for r in rows if r["task_interval_index"] is not None]
    initial_force = scored[0]["applied"]["feet"][target.value]["source_normal_N"] if scored else None
    metrics = summarize(scored, names, limits)
    trajectory_metrics = summarize(rows, names, limits)
    actual_task_intervals = max(0, integrated_intervals-PREPARATION_INTERVALS)
    for summary, measured, actual in ((metrics, scored, actual_task_intervals), (trajectory_metrics, rows, integrated_intervals)):
        summary.update(measurement_complete=len(measured) == actual, integrated_intervals=actual,
            unmeasured_intervals=actual-len(measured), actual_duration_s=actual*DT)
        if actual:
            # An unmeasurable failed interval is not dropped from validity denominators.
            summary["valid_support_fraction"] = sum(r["valid_support"] for r in measured)/actual
            summary["stable_fraction"] = sum(r["stable"] for r in measured)/actual
    full = len(scored) == TASK_INTERVALS
    final_window = scored[-251:]
    unload_qualified, unload_failures, final_unload = _qualification(scored, metrics, status, False)
    redistribution_qualified, redistribution_failures, redistribution_s = _redistribution_qualification(scored, metrics, status)
    redistribution_qualified &= redistribution
    if redistribution:
        physical_valid, qualification_failures = redistribution_qualified, redistribution_failures
    elif four_point:
        physical_valid, qualification_failures, _ = _qualification(scored, metrics, status, True)
    else:
        physical_valid, qualification_failures = unload_qualified, unload_failures
    force_window = {}
    window_at_terminal = bool(scored and scored[-1]["interval_index"] == integrated_intervals-1)
    for epoch in ("applied", "endpoint"):
        f = [r[epoch]["feet"][target.value] for r in final_window]
        force_window[epoch] = dict(sample_count=len(f), duration_s=max(0, len(f)-1)*DT,
            integrated_sample_intervals_s=len(f)*DT, both_epochs_measured=True,
            required_three_support_valid_fraction=sum(r[epoch+"_contact_valid"] for r in final_window)/len(f) if f else 0.,
            support_records=_foot_support_summary(final_window, epoch),
            ends_at_last_integrated_interval=window_at_terminal,
            source_normal_mean_N=float(np.mean([v["source_normal_N"] for v in f])) if f else None,
            source_normal_max_N=max((v["source_normal_N"] for v in f), default=None),
            resultant_max_N=max((v["resultant_N"] for v in f), default=None),
            gap_min_m=min((v["gap_m"] for v in f), default=None),
            contacts_max=max((v["contacts"] for v in f), default=None),
            assembled_contacts_max=max((v["assembled_contacts"] for v in f), default=None))
    final_load = max((force_window[e]["source_normal_mean_N"] for e in force_window
                      if force_window[e]["source_normal_mean_N"] is not None), default=None)
    if not window_at_terminal:
        final_load = None
    report = _json(dict(complete=True, physical_valid=physical_valid, success=physical_valid,
        task_goal=task_goal, success_kind=task_goal if physical_valid else None,
        status=status, reason=reason, scope="constant_positive_control", closed_loop_policy_inference=False,
        learned_action_replay=False, teacher_trajectory=False, target_foot=target.value, pose_id=pose["id"],
        layout_id=c.get("layout_id"), fixture=c.get("fixture"), four_point_hold=four_point,
        four_point_hold_qualified=bool(four_point and physical_valid), unload_qualified=unload_qualified,
        redistribution_qualified=redistribution_qualified, full_three_point_unmet=not unload_qualified,
        unload_qualification_failures=unload_failures,
        completed_horizon=full and integrated_intervals == 6250,
        integrated_intervals=integrated_intervals, measured_intervals=len(rows), duration_s=integrated_intervals*DT,
        preparation_intervals=min(integrated_intervals, PREPARATION_INTERVALS), task_intervals=actual_task_intervals,
        measured_task_intervals=len(scored), qualification_failures=qualification_failures,
        scoring_window_s=[2.5, 12.5], policy_decisions=decisions_count, episode_charges=1,
        fatigue_steps=manager._fatigue_step_count, initial_qpos=q0, original_reference_qpos=reference.qpos,
        final_qpos=data.qpos.copy(), final_qvel=data.qvel.copy(), motor_names=names, motor_limits_Nm=limits,
        source_contacts=intent, support_force_order=LIMBS, force_labels="signed world XYZ force ON actor; hand equality plus collisions",
        goal_command=goal, final_command=command, controller=dict(bank_controller=controller,
            revision="leg_impedance_pressure_center_v6",
            comparator_scope="constrained_constant_goal_independent_comparator_not_teacher",
            mapper_root_y="cold_q0[1]", mapper_root_z="cold_q0[2]",
            mapper_initial_qpos="unchanged_cold_q0_strict_cold_FK_validation",
            mapper_measured_root_offsets=False,
            mapper_cold_references=["root_x_plus_integrated_lateral_command", "root_y", "root_z", "root_quaternion",
                "joint_seed", "hand_and_foot_FK_targets"],
            impedance_gain_source="original_runtime_IMPEDANCE_GAINS_by_joint_kind",
            impedance_gain_order="motor_names_actuator_order",
            impedance_scaled_joint_kinds=["hip", "knee", "ankle"],
            leg_stiffness_scale=LEG_STIFFNESS_SCALE, leg_damping_scale=LEG_DAMPING_SCALE,
            arm_waist_stiffness_scale=1., arm_waist_damping_scale=1.,
            stiffness_Nm_rad=[kp[n] for n in names], damping_Nms_rad=[kd[n] for n in names],
            impedance_application="all_preparation_and_task_intervals_no_switch",
            motor_capabilities="unchanged_compiled_gear_and_control_range_no_global_gain_mutation",
            task_allocation_foot_point="positive_normal_force_weighted_admissible_source_sole_pressure_center",
            preparation_allocation_foot_point="unweighted_admissible_source_contact_mean",
            pressure_center_sole_local_z_over_half_size_max=-.8,
            allocation_selected_absent_high_point="finite_cold_FK_hypothetical_only",
            support_intent_rate_gate=dict(evaluation="task_decision_boundaries",
                root_x_goal="cold_q0[0]+constant_goal[0]", lateral_error_max_m=.01,
                stability="original_stable(pre.qvel)", reference_motor_rate_max_rad_s=.03,
                reference_motor_rate_epoch="previous_committed_vref[vi]",
                when_blocked="min(support_intent_rate, 0)", reloading_allowed=True,
                timing="actual_measured_shift_and_settling_no_elapsed_time_schedule"),
            clearance_rate_gate=dict(evaluation="task_decision_boundaries", source_normal_max_N=10.,
                source_normal_epoch="pre_command_fresh_endpoint", stability="original_stable(pre.qvel)",
                reference_motor_rate_max_rad_s=.03, reference_motor_rate_epoch="previous_committed_vref[vi]",
                loaded_release_contact_condition="pre_command_all_selected_foot_geom_contacts>0_including_invalid_unassembled",
                loaded_release_positive_action_cap=.2, loaded_release_clearance_rate_max_m_s=.002,
                contact_free_positive_action_cap=1., negative_clearance_unaffected=True,
                when_blocked="min(clearance_rate, 0)", unaffected_rates=["lateral", "support_intent"],
                timing="measured_feedback_only_no_successful_motion_schedule"),
            reference_tau_s=REFERENCE_TAU_S, action_scale=ACTION_SCALE, rate_scales=RATE_SCALES,
            command_bounds=COMMAND_BOUNDS, allocation_period_intervals=50, decision_period_s=.2,
            physical_root_writes=False, root_wrench=False, foot_equalities=False, planned_force_injection=False),
        criteria=dict(full_task_s=10., final_continuous_s=.5, gap_strictly_above_m=.0002,
            contacts=0, normal_max_N=1., resultant_max_N=1., valid_support_fraction_min=.999, stable_fraction_min=.9,
            stable_speed_limits=[.02, .05, .1], motion_speed_limits=[.1, .5, 1.],
            reference_rate_max_rad_s=.5, reference_acceleration_max_rad_s2=2.),
        redistribution_criteria=dict(enabled=redistribution, full_task_s=10., final_continuous_s=.5,
            baseline_epoch="first_actual_applied_task_interval", target_force_fraction_max=.5,
            target_force_limit_N=.5*initial_force if initial_force is not None and math.isfinite(initial_force) and initial_force > 0. else None,
            both_epochs=True, target_loaded_contact_required=False,
            full_unload="independent_unchanged_strict_gap_contact_force_and_support_qualification"),
        final_ready_s=max(0, ready_ticks-1)*DT, final_unload_s=max(0, unload_ticks-1)*DT,
        max_unload_s=max(0, max_unload_ticks-1)*DT, final_force_window=force_window,
        final_redistribution_s=redistribution_s,
        initial_force_baseline_epoch="first_actual_applied_task_interval",
        initial_target_source_normal_N=initial_force, final_target_source_normal_N=final_load,
        target_force_reduction_N=initial_force-final_load if initial_force is not None and final_load is not None else None,
        target_force_reduction_fraction=(initial_force-final_load)/initial_force
            if initial_force is not None and math.isfinite(initial_force) and initial_force > 0. and final_load is not None else None,
        partial_unload_only=bool(not four_point and not final_unload and initial_force is not None
                                 and final_load is not None and final_load < initial_force),
        scoring_metrics=metrics, full_trajectory_metrics=trajectory_metrics,
        allocation_history=allocations, grasp_releases=manager.releases, failed_interval=failed_interval,
        sampling="applied_preintegration_solve_and_fresh_endpoint_each_interval_before_release; first_sample_zero_elapsed"))
    if learned:
        name = "native-policy-decisions.npz"
        with (output/name).open("xb") as stream:
            np.savez_compressed(stream,
                task_ticks=np.array([r["task_ticks"] for r in policy_records], np.int64),
                native_time_s=np.array([r["native_time_s"] for r in policy_records], float),
                observations=np.array([r["observations"] for r in policy_records], np.float32).reshape(-1, observation_size),
                actor_actions=np.array([r["actor_actions"] for r in policy_records], np.float32).reshape(-1, 26))
        report.update(scope="frozen_policy_native_closed_loop", closed_loop_policy_inference=bool(policy_records),
            positive_control_goal_ignored=True, policy_inference_error=policy_error,
            native_policy=dict(policy.proof, file=name, sha256=_sha(output/name), count=len(policy_records),
                charged_policy_decisions=decisions_count, observation_size=observation_size, actor_size=26, active_actions=active_actions,
                inference_calls=inference_calls,
                deterministic=True, stats_adaptation=False, optimizer_updates=0, BC_attempts=0,
                policy_period_s=.2, source="current_native_physics_observations_not_command_replay"))
        descriptor = dict(policy.metadata["contracts"]["environment"]["controller"])
        descriptor.update(native_implementation="direct_native_motor_knot_and_measured_pressure_center_allocation",
            positive_control_feedback_gates_applied=False,
            stiffness_Nm_rad=[kp[n] for n in names], damping_Nms_rad=[kd[n] for n in names],
            impedance_application="all_preparation_and_task_intervals_no_switch",
            preparation_allocation_foot_point="unweighted_admissible_source_contact_mean",
            inference="stateless_numpy_frozen_actor_and_normalization_no_training_or_warm_adaptation")
        report["controller"] = descriptor
    with (output/"native-samples.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False)+"\n")
        if failed_interval is not None:
            stream.write(json.dumps(failed_interval, allow_nan=False)+"\n")
    with (output/"native-trace.npz").open("xb") as stream:
        interval_arrays = {"interval_"+key: np.array([r[key] for r in rows],
            dtype=bool if key in ("valid_support", "stable", "ready", "unloaded") else float) for key in
            ("raw_action", "command", "reference_qpos", "reference_qvel", "motor_applied_torque_Nm",
             "motor_feedforward_Nm", "raw_joint_jerk_rad_s3", "filtered_joint_jerk_rad_s3",
             "valid_support", "stable", "ready", "unloaded", "readiness_s", "unload_window_s")}
        for epoch in ("applied", "endpoint"):
            interval_arrays[epoch+"_external_world_on_actor_N"] = np.array([r[epoch]["external_world_on_actor_N"] for r in rows], float)
            for field in ("source_normal_N", "all_normal_N", "source_force_world_N", "all_force_world_N",
                          "resultant_N", "gap_m", "contacts", "assembled_contacts", "source_contacts",
                          "tangential_speed_max_m_s", "support_valid"):
                interval_arrays[epoch+"_foot_"+field] = np.array([
                    [r[epoch]["feet"][l][field] for l in LIMBS[2:]] for r in rows], float)
            interval_arrays[epoch+"_foot_friction_utilization"] = np.array([
                [r[epoch]["feet"][l]["sensor"].get("friction_utilization") for l in LIMBS[2:]] for r in rows], float)
        np.savez_compressed(stream, **{k: np.array([r[k] for r in trace]) for k in trace[0]},
            original_qpos=q0, motor_names=np.array(names), support_force_order=np.array(LIMBS), **interval_arrays)
    (output/"qualification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report
