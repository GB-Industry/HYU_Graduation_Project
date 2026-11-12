"""Supervised Native movement718 loop. Import is backend/account free.

run(c, budget, output, supervisor) is a worker hook, not a launcher. The host
must install its integration fence before calling it. No STOP/authority mutation,
retry, reset, training, physical-root command or planned contact force injection.
"""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import movement_preparation_policy as portable
from scripts import stage2_native as physical

DT = .002
PREPARATION_INTERVALS = 1250
TASK_INTERVALS = 5000
DECISION_INTERVALS = 100
LIMBS = physical.LIMBS
_measure, _allocation = physical._measure, physical._allocation


def _backend():
    from boulder_v1.bilateral_layout import make_fixture
    backend = physical._backend()
    backend.make_fixture = make_fixture
    return backend


def _foot_evidence(sample):
    for foot in sample["feet"].values():
        values = [foot[k] for k in ("source_normal_N", "all_normal_N", "resultant_N", "gap_m", "tangential_speed_max_m_s")]
        if any(v is None or not math.isfinite(v) for v in values) or min(values[:3]) < 0. or values[4] < 0.:
            raise ValueError("Missing/nonfinite/negative actual foot measurement")
        counts = [foot[k] for k in ("contacts", "assembled_contacts", "source_contacts")]
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0 for v in counts):
            raise ValueError("Invalid actual foot contact counts")


@contextmanager
def _native_scope(budget):
    # native_guard is the shipped integration-fence API. Hosts with an explicit
    # begin/end latch additionally own the complete setup/integration lifetime.
    begin, end = getattr(budget, "begin_native", None), getattr(budget, "end_native", None)
    if (begin is None) != (end is None):
        raise ValueError("Native budget requires paired begin_native/end_native")
    with budget.native_guard():
        if begin is not None:
            begin()
        try:
            yield
        finally:
            if end is not None:
                end()


def _load_frozen_policy(c, supervisor, bank):
    worker, frozen, training, manifest, contracts, _, spec, goals = portable._prove(c, supervisor, bank)
    if c.get("phase") != "validation":
        raise ValueError("Native closed-loop inference requires explicit validation phase")
    legacy = worker._legacy()
    producer = legacy._producer(supervisor, c["trace_job"], ("pose_opt",),
        ("portable-policy.npz", "portable-policy.json", "result.json"))
    ec = producer["config"]
    export_goals, export_spec = worker._spec(ec, bank)
    if (ec.get("operation") != "export" or export_spec != spec or any(ec.get(k) != c.get(k) for k in
            ("checkpoint_job", "checkpoint", "bank_job", "fixture", "layout_id", "layout_seed", "seed", "movement_action"))):
        raise ValueError("Native export/checkpoint/exact-goal/source mismatch")
    pins = {name: producer["details"]["files"][name] for name in ("portable-policy.npz", "portable-policy.json")}
    receipt = legacy._read(Path(producer["output"])/"result.json")
    if (receipt.get("complete") is not True or receipt.get("status") != "FROZEN_ACTOR_EXPORTED"
            or receipt.get("frozen_checkpoint") != frozen or receipt.get("goal_binding") != spec
            or receipt.get("observation_size") != 718 or receipt.get("files") != pins
            or any(receipt.get(k) != 0 for k in ("optimizer_updates", "policy_decisions", "physics_intervals"))):
        raise ValueError("Movement718 export receipt differs from sealed frozen actor")
    infer = portable.load_np(Path(producer["output"])/"portable-policy.npz", pins)
    expected = dict(frozen_checkpoint=frozen, contracts=contracts, config=manifest["config"], curriculum=manifest["curriculum"],
        goal_binding=spec, movement_goals=export_goals, movement_goal_catalog=worker._catalog(ec) or export_goals,
        geometry_id=bank["layout"]["geometry_id"], model_sha256=bank["model_xml_sha256"],
        profile_sha256=bank["layout"]["profile_sha256"], producer_result_sha256=training["details"]["files"]["result.json"])
    if any(infer.metadata.get(k) != v for k, v in expected.items()):
        raise ValueError("Movement718 actor metadata differs from exact checkpoint/goal/source")
    return SimpleNamespace(infer=infer, proof=dict(export_job=producer["id"], frozen_checkpoint=frozen,
        portable_files=pins, observation_size=718, normalization_abi=portable.OBSERVATION,
        observation_frame="physical_noncanonical_V2_suffix", goal_binding=spec))


def _load_replay(c, supervisor, bank, candidate, goal):
    """Only same-account, sealed GPU evaluation carrier commands, not torques."""
    worker, frozen, _, _, contracts, _, spec, _ = portable._prove(c, supervisor, bank)
    legacy = worker._legacy()
    producer = legacy._producer(supervisor, c["trace_job"], ("gpu_eval",), ("evaluation.json", "traces.npz", "model.xml"))
    ec = producer["config"]
    _, replay_spec = worker._spec(ec, bank)
    if (c.get("phase") != "validation" or ec.get("operation") != "evaluate" or ec.get("phase") != "validation"
            or replay_spec != spec
            or any(ec.get(k) != c.get(k) for k in
                ("checkpoint_job", "checkpoint", "bank_job", "fixture", "layout_id", "layout_seed", "seed", "movement_action"))):
        raise ValueError("GPU command replay requires exact sealed same-account validation source")
    report = legacy._read(Path(producer["output"])/"evaluation.json")
    world = c.get("trace_world", 2*candidate)
    trial = report["arms"]["ppo"]
    matches = [row for row in trial["metrics"] if row.get("world") == world]
    if type(world) is not int or world < 0 or len(matches) != 1:
        raise ValueError("Replay requires one exact recorded world")
    row = matches[0]
    batch, local_world = row.get("batch"), row.get("batch_world", world)
    if (type(local_world) is not int or not 0 <= local_world < ec["nworld"]
            or local_world//2 % len(bank["starts"]) != candidate
            or (batch is None and local_world != world)
            or (batch is not None and (type(batch) is not int or batch < 0 or world != batch*ec["nworld"]+local_world))):
        raise ValueError("Replay world differs from requested actual cold source/batch")
    if (report.get("complete") is not True or report.get("cooperative_headroom_stop") is not False
            or report.get("frozen_checkpoint") != frozen or report.get("goal_binding") != spec
            or report.get("contracts") != contracts or report.get("stats_adaptation") is not False or report.get("optimizer_updates") != 0
            or trial["status"].get("horizon_executed") is not True or trial["status"].get("cooperative_headroom_stop") is not False
            or row.get("world") != world or row.get("start_id") != bank["starts"][candidate]["id"]
            or row.get("movement_goal_sha256") != worker._goals().goal_id(goal)
            or row.get("target_foot") != ("LEFT_FOOT" if goal["target_foot"] == "LF" else "RIGHT_FOOT")
            or legacy._sha(Path(producer["output"])/"model.xml") != bank["model_xml_sha256"]):
        raise ValueError("GPU replay report/checkpoint/goal/source identity mismatch")
    with np.load(Path(producer["output"])/"traces.npz", allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Duplicate replay arrays")
        label = "ppo" if batch is None else f"batch-{batch:02d}-ppo"
        actions = archive[label+"_policy_actions"]
        if actions.shape != (501, ec["nworld"], 26) or not np.isfinite(actions).all():
            raise ValueError("Replay needs all 500 finite .02s GPU command intervals")
        actions = actions[1:, local_world].copy()
    return SimpleNamespace(actions=actions, proof=dict(source_evaluation=producer["id"], world=world,
        frozen_checkpoint=frozen, trace_sha256=producer["details"]["files"]["traces.npz"],
        command_period_s=.02, source_start_state_sha256=row["start_state_sha256"],
        native_initial_state_matched_to_GPU=False, diagnostic_only=True))


def update_readiness(goal, state, applied, endpoint, *, stable, geometry_applied, geometry_endpoint, hard_valid=True):
    """Pure, committed both-epoch task history; the first ready sample spans zero."""
    api = portable._pure("movement_preparation")
    goal = api.validate_goal(goal)
    target = "LEFT_FOOT" if goal["target_foot"] == "LF" else "RIGHT_FOOT"
    rest = goal["objective"] in ("rest", "recovery")
    valid = all(physical._support_valid(m, target, rest) for m in (applied, endpoint))
    feet = [{getattr(k, "value", k): v for k, v in m["feet"].items()}[target] for m in (applied, endpoint)]
    forces = np.asarray([f["source_normal_N"] for f in feet], float)
    if not np.isfinite(forces).all() or np.any(forces < 0):
        raise ValueError("Missing/nonfinite actual target force")
    baseline = float(forces[0]) if state["ticks"] == 0 else state["target_force_initial_N"]
    released = all(physical._unloaded(f) and f["resultant_N"] >= 0. for f in feet)
    reduced = bool(np.isfinite(baseline) and baseline > 5. and np.max(forces) <= goal["desired_force_ratio"]*baseline)
    attained = rest or (released if goal["contact_free_required"] else reduced)
    ready = bool(valid and stable)
    ga, ge = bool(geometry_applied), bool(geometry_endpoint)
    goal_ready = bool(ready and attained and ga and ge and hard_valid)
    ticks = state["preparation_ticks"]+1 if goal_ready else 0
    window = max(0, ticks-1)*DT
    qualified = bool(window+1e-8 >= goal["stable_window_s"])
    legacy_reduced = bool(ready and baseline > 0 and np.max(forces) <= .5*baseline)
    phase = int(api.classify_phase(goal["objective"], bool(attained and valid and ga and ge), bool(released), qualified))
    return dict(ticks=state["ticks"]+1, target_force_initial_N=baseline, target_force_applied_N=float(forces[0]),
        target_force_endpoint_N=float(forces[1]), target_gap_endpoint_m=feet[1]["gap_m"],
        target_contacts_applied=feet[0]["contacts"], target_contacts_endpoint=feet[1]["contacts"],
        ready_ticks=state["ready_ticks"]+1 if ready and state["three_support_ready"] else 0,
        three_support_ready=ready, redistribution_ticks=state["redistribution_ticks"]+1 if legacy_reduced else 0,
        unload_ticks=state["unload_ticks"]+1 if released and ready else 0,
        preparation_ticks=ticks, preparation_window_s=window, movement_phase=phase,
        required_support_valid=valid, stable=bool(stable), released=released, attained=attained,
        preparation_geometry_valid=ga and ge, goal_ready=goal_ready, goal_qualified=qualified)


def positive_action(b, model, pre, q0, state, cold, goal, names):
    """Signed geometry proposal gated by actual committed GPU-equivalent feedback."""
    from scripts import movement_preparation_worker as worker
    descriptor = worker.POSITIVE_CONTROLLER
    api = portable._pure("movement_preparation")
    a = api.goal_arrays([goal])
    side = int(a["next_limb_codes"][0]) % 2
    # The cold kinematic pelvis rotation, not the settled/actual task pose.
    hip = q0[:3]+cold.rotation@np.array([-.1275 if side == 0 else .1275, 0., -.049])
    origin_x = q0[0] if a["kind_codes"][0] == 1 else hip[0]
    lateral = np.clip(float(a["target_positions_m"][0, 0])-origin_x, -descriptor["lateral_clip_m"], descriptor["lateral_clip_m"])
    fraction = 1. if goal["objective"] in ("rest", "recovery") else float(a["desired_force_ratios"][0])
    clearance = descriptor["unload_clearance_m"] if goal["objective"] == "unload" else 0.
    if state["action_interface"] == "posture_rates":
        legacy = worker._legacy()
        command = state["commands"]
        metrics = dict(lateral_command_m=np.array([command[0]]), clearance_command_m=np.array([command[2]]),
            three_support_ready=np.array([state["three_support_ready"]]),
            target_force_applied_N=np.array([state["target_force_applied_N"]], float),
            target_force_endpoint_N=np.array([state["target_force_endpoint_N"]], float))
        for name in legacy.POSITIVE_CONTROL_POLICY["clearance_gate"]["assembled_contact_counts"]:
            metrics[name] = [state[name]]
        env = SimpleNamespace(nworld=1, task_goal="unload", _bank_qpos=np.asarray(q0)[None])
        current = SimpleNamespace(data=SimpleNamespace(qpos=np.asarray(pre.qpos)[None]), rate=np.asarray(state["rate"])[None],
            support_fraction=np.array([command[1]]), stance=SimpleNamespace(start_index=np.array([0]), metrics=metrics))
        policy = legacy._world_goal_policy(SimpleNamespace(jp=np), env, np.array([[lateral, fraction, clearance]]))
        return np.asarray(policy(current))[0]
    feedback = descriptor["feedback"]
    rate = np.asarray(state["rate"])
    settled = bool(np.isfinite(rate).all() and np.max(np.abs(rate), initial=0.) <= feedback["reference_rate_max_abs_rad_s"])
    ready = bool(state["three_support_ready"])
    shifted = bool(np.isfinite(pre.qpos[0]) and abs(pre.qpos[0]-(q0[0]+lateral)) <= feedback["root_x_error_max_m"])
    if not (shifted and ready and settled):
        fraction = state["commands"][1]
    forces = np.asarray([state[name] for name in feedback["target_force_epochs"]], float)
    if not (ready and settled and np.isfinite(forces).all() and np.all(forces <= feedback["target_force_max_N"])):
        clearance = state["commands"][2]
    if state["action_interface"] == "posture_goals":
        return np.r_[lateral/.1, 1.-fraction, clearance/.01, np.zeros(23)]
    mapped = b.weight_shift_requests(q0, state["reference"], lateral, clearance,
        int(goal["target_foot"] == "RF"), cold.hands, cold.normals, cold.feet, cold.shoes,
        model.jnt_range[model.actuator_trnid[:, 0]], names, reference_tau_s=1.5, action_scale=.25, xp=np)
    if not bool(mapped.valid):
        raise ValueError("Positive comparator cold-source mapper invalid")
    intent = np.clip((state["commands"][1]-fraction)/(.5*.2), -.5, .5)
    return np.r_[mapped.motor_requests, intent]


def _tracking(b, model, pre, scene, cold, target, clearance):
    """Original positive-clearance foot impedance within the live primitive gate."""
    motor = np.zeros(25)
    if clearance <= 0.:
        return motor
    for foot, name in enumerate(LIMBS[2:]):
        site = pre.site(name.lower()+"_site")
        body = int(model.site_bodyid[site.id])
        angular = np.zeros((3, model.nv))
        b.mujoco.mj_jac(model, pre, None, angular, site.xpos, body)
        rotation = pre.geom(name.lower()+"_geom").xmat.reshape(3, 3)
        error = .5*np.cross((rotation-cold.shoes[foot]).T, cold.shoes[foot].T).sum(axis=0)
        moment = 80.*error-2.*(angular@pre.qvel)
        moment *= min(1., 5./max(np.linalg.norm(moment), 1e-12))
        motor += angular[:, 6:31].T@moment
        if name != target.value:
            continue
        normal = np.asarray(b.canonical_geometry(scene.region(scene.start_configuration[target])).foot_surface_frame.normal)
        jac = np.zeros((3, model.nv))
        b.mujoco.mj_jac(model, pre, jac, None, site.xpos, body)
        delta = cold.feet[foot]+clearance*normal-site.xpos
        velocity = jac@pre.qvel
        distance, speed = delta@normal, velocity@normal
        force = np.clip(3500.*distance-35.*speed, -30., 80.)
        tangent = 500.*(delta-distance*normal)-40.*(velocity-speed*normal)
        tangent *= min(1., 20./max(np.linalg.norm(tangent), 1e-12))
        motor += jac[:, 6:31].T@(force*normal+tangent)
    if not np.isfinite(motor).all():
        raise ValueError("Nonfinite current PRE pose-servo motor torque")
    return motor


def _quality(rows, names, limits):
    api = portable._pure("movement_preparation")
    result = {}
    for phase in (*api.PHASE_NAMES, "totals"):
        selected = rows if phase == "totals" else [r for r in rows if r["movement_phase"] == api.PHASE_INDICES[phase]]
        tau = np.asarray([r["motor_applied_torque_Nm"] for r in selected], float).reshape(-1, 25)
        values = dict(duration_s=len(selected)*DT, total_work_J=sum(r["work_J"] for r in selected),
            jerk_integral=sum(r["filtered_jerk_integral"] for r in selected),
            raw_jerk_integral=sum(r["raw_jerk_integral"] for r in selected), final_stable_quality=None,
            total_normalized_squared_integral_s=float(DT*np.sum((tau/limits)**2)))
        for group, parts in (("arm", ("shoulder", "elbow", "wrist")), ("leg", ("hip", "knee", "ankle"))):
            mask = np.array([any(part in name for part in parts) for name in names])
            values.update({group+"_absolute_integral_Nm_s": float(DT*np.abs(tau[:, mask]).sum()),
                group+"_normalized_integral_s": float(DT*np.abs(tau[:, mask]/limits[mask]).sum()),
                group+"_normalized_squared_integral_s": float(DT*np.sum((tau[:, mask]/limits[mask])**2)),
                group+"_peak_Nm": float(np.linalg.norm(tau[:, mask], axis=1).max(initial=0.))})
        result[phase] = values
    return {k: v for k, v in result.items() if k != "totals"}, result["totals"]


def run(c, budget, output, supervisor):
    """One charged 2.5s source preparation + 10s task. Failures are evidence."""
    from scripts import movement_preparation_worker as worker
    if c.get("operation") != "native" or c.get("mode") != "native_qual":
        raise ValueError("Require supervised movement Native operation/mode")
    if c.get("perturb", False):
        raise NotImplementedError("Native movement perturbation is not implemented")
    if c.get("variant", 0) or c.get("action_scale", 1.) != 1. or c.get("repeats", 1) != 1:
        raise ValueError("Native movement does not support variants/repeats/scale transfer")
    if c.get("model_variant", "goal_relative") != "goal_relative":
        raise ValueError("Native movement refuses legacy model variants")
    budget.check()
    output = Path(output)
    job = budget.job
    live = supervisor.get(job["id"])
    if (job.get("config") != c or live.get("config") != c or live.get("state") != "running"
            or output != output.resolve() or output != Path(job["output"]) or output != Path(supervisor.directory)/job["id"]
            or any((output/name).exists() for name in ("qualification.json", "model.xml", "native-samples.jsonl", "native-trace.npz", "native-policy-decisions.npz"))):
        raise ValueError("Require current unsealed supervised Native output")
    legacy = worker._legacy()
    bank = legacy.load_bank(c, supervisor)
    goals, spec = worker._spec(c, bank)
    api = worker._goals()
    if bank["layout"]["partition"] == "test" or c.get("phase") == "test":
        raise NotImplementedError("718 Native test selection is not implemented")
    if len(goals) != 1:
        raise NotImplementedError("One Native episode requires one explicit movement goal")
    goal, interface = goals[0], spec["action_interface"]
    if goal["stable_window_s"] > (TASK_INTERVALS-1)*DT+1e-8:
        raise ValueError("Stable window exceeds countable task horizon")
    candidate = c.get("candidate", 0)
    if type(candidate) is not int or not 0 <= candidate < len(bank["starts"]):
        raise ValueError("Invalid Native source candidate")
    pose = bank["starts"][candidate]
    if goal["context"].get("source_contacts_sha256") is not None and goal["context"]["source_contacts_sha256"] != legacy._digest(pose["contacts"]):
        raise ValueError("Native candidate differs from goal source contacts")
    target_name = "LEFT_FOOT" if goal["target_foot"] == "LF" else "RIGHT_FOOT"
    if c.get("target_foot", target_name) != target_name:
        raise ValueError("Native physical target must equal explicit movement goal")
    if type(c.get("decisions")) is not int or c["decisions"] < 50:
        raise ValueError("Native requires at least 50 decision slots")
    learned = c.get("checkpoint_job") is not None or c.get("checkpoint") is not None
    control_source = c.get("native_control", "closed_loop" if learned else "positive")
    if control_source not in ("zero", "positive", "closed_loop", "gpu_command_replay"):
        raise NotImplementedError("Unsupported movement Native control source")
    scope = dict(zero="native_zero_rate_diagnostic", positive="native_independent_constant_geometry_diagnostic",
        closed_loop="frozen_movement718_native_closed_loop", gpu_command_replay="GPU_command_replay_diagnostic_NOT_Native_closed_loop")[control_source]
    if learned != (control_source in ("closed_loop", "gpu_command_replay")):
        raise ValueError("Checkpoint use must be explicitly closed_loop or gpu_command_replay")
    if (learned and (not c.get("checkpoint_job") or not c.get("checkpoint") or not c.get("trace_job"))) or (not learned and c.get("trace_job")):
        raise ValueError("Require exact checkpoint/export or explicit sealed GPU replay source")
    policy = _load_frozen_policy(c, supervisor, bank) if control_source == "closed_loop" else None
    replay = _load_replay(c, supervisor, bank, candidate, goal) if control_source == "gpu_command_replay" else None
    controller = bank["controller"]
    if (bank["physical_parameters"] != portable.physical.BASELINE or controller.get("action_scale") != .25
            or controller.get("reference_velocity_scale") not in (0, 1) or controller.get("reference_tau_s", 1.5) != 1.5
            or controller.get("allocation_period_intervals", 50) != 50 or controller.get("nominal_feet_fraction", .8) != .8):
        raise ValueError("Require unchanged baseline V2 gains/allocation/reference controller")
    budget.charge("episodes")
    b = _backend()
    rows, decisions, allocations, trace = [], [], [], []
    status, reason, integrated, inference_calls, failed_interval = "RUNNING", "", 0, 0, None
    decisions_count, policy_error = 0, None
    with _native_scope(budget):
        model, data, scene, profile, _, metadata = b.make_fixture(bank, profile=None)
        sealed, layout = bank["fixture_metadata"], bank["layout"]
        xml = metadata.get("mjcf_xml")
        model_hash = hashlib.sha256(xml.encode()).hexdigest() if isinstance(xml, str) else None
        actual_profile = profile.to_dict()
        # The strict factory owns compilation/geometry validation. Bind its result
        # to physical identity, not transient provenance or tuple/list encoding.
        sealed_scene = physical._json(sealed["scene"])
        if (model_hash is None or any(value != model_hash for value in
                (bank["model_xml_sha256"], sealed["model_xml_sha256"], layout["model_sha256"], metadata.get("model_xml_sha256")))
                or xml != sealed["mjcf_xml"]
                or any(metadata.get(key) != sealed.get(key) or metadata.get(key) != bank["fixture"]
                    for key in ("fixture", "base_fixture"))
                or actual_profile != bank["physical_parameters"] or metadata.get("profile") != actual_profile
                or legacy._digest(actual_profile) != layout["profile_sha256"]
                or physical._json(metadata.get("scene")) != sealed_scene
                or physical._json(layout["scene"]) != sealed_scene or physical._json(scene.to_dict()) != sealed_scene):
            raise ValueError("Native fixture differs from exact sealed source/model/profile")
        joints = model.actuator_trnid[:, 0]
        qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        if ((model.nq, model.nv, model.nu) != (32, 31, 25) or float(model.opt.timestep) != DT
                or not np.array_equal(qi, np.arange(7, 32)) or not np.array_equal(vi, np.arange(6, 31))):
            raise ValueError("Require original 25 motors on 2 ms Native clock")
        names = [model.joint(int(j)).name for j in joints]
        limits = model.actuator_gear[:, 0]*np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        kp, kd = {}, {}
        for name in names:
            kind = name.removeprefix("left_").removeprefix("right_").split("_")[0]
            p, d = b.IMPEDANCE_GAINS[kind]
            kp[name], kd[name] = (3.*p, math.sqrt(3.)*d) if kind in ("hip", "knee", "ankle") else (p, d)
        q0 = np.asarray(pose["qpos"], float)
        preload, fixed = (np.asarray(pose[k], float) for k in ("preload", "stance_feedforward"))
        if q0.shape != (32,) or not np.isfinite(q0).all() or any(v.shape != (25,) or not np.isfinite(v).all() or np.any(np.abs(v) > limits) for v in (preload, fixed)):
            raise ValueError("Invalid original cold source/preload/feedforward")
        intent = {b.Limb(n): scene.start_configuration[b.Limb(n)] for n in LIMBS}
        target = b.Limb(target_name)
        try:
            reference, manager = b.initialize_static_reference(model, data, scene, profile, q0, intent)
        except (ValueError, FloatingPointError) as exc:
            report = dict(complete=True, status="PHYSICAL_FAILURE", reason="Native cold-source admission: "+str(exc),
                physical_valid=False, task_success=False, success=False, episode_charges=1, integrated_intervals=0,
                task_intervals=0, policy_decisions=0, closed_loop_policy_inference=False, learned_action_replay=replay is not None,
                native_control=control_source, scope=scope, observation_size=718, goal_binding=spec,
                teacher_targets=False, optimizer_updates=0, physical_policy_qualification=False, stage3_qualified=False)
            with (output/"model.xml").open("x") as stream:
                stream.write(metadata["mjcf_xml"])
            with (output/"qualification.json").open("x") as stream:
                stream.write(json.dumps(report, indent=2, allow_nan=False)+"\n")
            return report
        scene = manager.scene
        if not np.allclose(reference.qpos, q0, rtol=0., atol=1e-12):
            raise ValueError("Native admission changed original cold reference")
        manager.enable_fatigue()
        scratch = b.mujoco.MjData(model)
        scratch.qpos[:] = q0
        b.mujoco.mj_kinematics(model, scratch)
        root = model.body("climber_root").id
        cold = SimpleNamespace(hands=np.array([scratch.site(n.lower()+"_site").xpos.copy() for n in LIMBS[:2]]),
            normals=np.array([scratch.site(n.lower()+"_site").xmat.reshape(3, 3)[:, 2].copy() for n in LIMBS[:2]]),
            feet=np.array([scratch.site(n.lower()+"_site").xpos.copy() for n in LIMBS[2:]]),
            shoes=np.array([scratch.geom(n.lower()+"_geom").xmat.reshape(3, 3).copy() for n in LIMBS[2:]]),
            rotation=np.asarray(scratch.xmat[root]).reshape(3, 3).copy())
        source = np.array([portable.physical.HOLDS.index(intent[b.Limb(n)]) for n in LIMBS], int)
        source_normals = np.array([b.canonical_geometry(scene.region(intent[b.Limb(n)])).foot_surface_frame.normal for n in LIMBS[2:]])
        geom_groups = {limb: physical._limb_geoms(model, limb) for limb in intent}
        state = dict(reference=q0[qi].copy(), rate=np.zeros(25), previous_action=np.zeros(26), ticks=0, ready_ticks=0,
            source=source, target_foot=target_name, commands=np.array([0., 1., 0.]), raw_action=np.zeros(3), support_request=0.,
            mapper_target_reference=q0[qi].copy(), mapper_virtual_root_position=q0[:3].copy(), mapper_valid=True, mapper_valid_fraction=1.,
            cached_low_Nm=fixed.copy(), cached_high_Nm=fixed.copy(), low_valid=False, high_valid=True,
            allocation_last_tick=-50, cached_feedforward_Nm=fixed.copy(), separated=np.zeros(4, bool), support_ticks=np.zeros(4, int),
            forbidden=np.zeros((4, 4), bool), release_ticks=np.zeros(2, int), admitted=True, skill_complete=False,
            perturb=False, bank_index=candidate, nworld=1, cold_foot_positions=cold.feet.copy(), source_foot_normals=source_normals,
            movement_goal=goal, movement_goal_sha256=api.goal_id(goal), source_contacts_sha256=legacy._digest(pose.get("contacts", physical._json(intent))),
            action_interface=interface, target_force_initial_N=0., target_force_applied_N=0., target_force_endpoint_N=0.,
            target_contacts_applied=0, target_contacts_endpoint=0,
            target_gap_endpoint_m=0., three_support_ready=False, redistribution_ticks=0, unload_ticks=0,
            preparation_ticks=0, preparation_window_s=0., movement_phase=0)
        qref, vref, actor = q0.copy(), np.zeros(31), np.zeros(26)
        high, low, high_valid, low_valid = fixed.copy(), fixed.copy(), True, False
        prep_ticks = saturation_ticks = 0
        acceleration, filtered = np.zeros(25), np.zeros(25)
        warnings = tuple(int(w.number) for w in data.warning)
        task_start = None
        for tick in range(PREPARATION_INTERVALS+TASK_INTERVALS):
            task, task_tick = tick >= PREPARATION_INTERVALS, tick-PREPARATION_INTERVALS
            if task and task_tick == 0:
                if prep_ticks < 251:
                    status, reason = "PHYSICAL_FAILURE", "Four-support source preparation lacks final .5s readiness"
                    break
                high, low, high_valid, low_valid = fixed.copy(), fixed.copy(), True, False
                acceleration, filtered = np.zeros(25), np.zeros(25)
                task_start = dict(qpos=data.qpos.copy(), qvel=data.qvel.copy(), ctrl=data.ctrl.copy(), eq_active=data.eq_active.copy(),
                    stamina=[manager.stamina[b.Limb(n)] for n in LIMBS[:2]])
            budget.check()
            before = float(data.time)
            observation = None
            try:
                pre = b.fresh_data(model, data)
                measurement = _measure(b, model, pre, scene, manager, intent, geom_groups)
                _foot_evidence(measurement)
                if (b._static_source_error(model, data) or np.any(data.qfrc_applied) or np.any(data.xfrc_applied)
                        or not measurement["finite"] or (tick >= 100 and not physical._support_valid(measurement, target_name,
                            not task or goal["objective"] in ("rest", "recovery")))):
                    raise ValueError("Required current PRE source/support/force/speed gate failed")
                next_qref, next_vref, mapper = qref.copy(), vref.copy(), None
                raw, decoded = np.zeros(3), np.zeros(26)
                command = state["commands"].copy()
                if task:
                    if task_tick % DECISION_INTERVALS == 0:
                        budget.charge("policy_decisions")
                        decisions_count += 1
                        state["stamina"] = np.array([manager.stamina[b.Limb(n)] for n in LIMBS[:2]])
                        if policy is not None:
                            observation = np.asarray(portable.native_observation(model, pre, scene, profile, bank, pose, measurement, state), np.float32)
                            if observation.shape != (718,) or not np.isfinite(observation).all():
                                raise ValueError("Native actor requires finite current (718,) observation")
                            inference_calls += 1
                            actor = np.asarray(policy.infer(observation), np.float32)
                        elif control_source == "positive":
                            actor = positive_action(b, model, pre, q0, state, cold, goal, names)
                        elif control_source == "zero":
                            actor = np.zeros(26)
                    if replay is not None:
                        actor = replay.actions[task_tick//10].copy()
                    active = 26 if interface == "motor_rates" else 3
                    if actor.shape != (26,) or not np.isfinite(actor[:active]).all():
                        raise ValueError("Nonfinite/wrong-shaped active Native actor carrier; no fallback")
                    if task_tick % DECISION_INTERVALS == 0:
                        decisions.append(dict(task_ticks=task_tick, observations=observation, actor_actions=actor.copy()))
                    if interface == "motor_rates":
                        decoded = np.clip(actor, -1., 1.)
                        command[1] = np.clip(command[1]-.5*DT*decoded[25], 0., 1.)
                        raw[1] = decoded[25]
                    else:
                        raw = np.clip(actor[:3], -1., 1.) if interface == "posture_rates" else portable.decode_rates(actor, command)
                        command = physical.integrate_rates(command, raw)
                        mapper = b.weight_shift_requests(q0, qref[qi], command[0], command[2], int(target_name == "RIGHT_FOOT"),
                            cold.hands, cold.normals, cold.feet, cold.shoes, model.jnt_range[joints], names,
                            reference_tau_s=1.5, action_scale=.25, xp=np)
                        if not bool(mapper.valid):
                            raise ValueError("Signed WORLD primitive cold-source mapper invalid")
                        decoded = np.r_[mapper.motor_requests, raw[1]]
                    knot = b.direct_motor_knot(model, qref, vref, np.r_[.25*decoded[:25], 0.], dt=DT)
                    next_qref, next_vref = np.array(knot.q_ref), np.array(knot.qd_ref)
                if tick >= 100 and ((task and task_tick % 50 == 0) or (not task and tick % 50 == 0)):
                    for low_endpoint in ((True, False) if task else (False,)):
                        try:
                            torque, plan = _allocation(b, model, pre, scene, manager, intent, measurement, cold.feet, target,
                                low_endpoint, use_pressure_center=task)
                            if low_endpoint:
                                low, low_valid = torque, True
                            else:
                                high, high_valid = torque, True
                        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                            plan = dict(error=str(exc))
                            if low_endpoint:
                                low_valid = False
                            else:
                                high_valid = False
                        allocations.append(dict(interval_index=tick, low=low_endpoint, plan=physical._json(plan)))
                    if task:
                        state["allocation_last_tick"] = task_tick
                fraction = command[1] if task else 1.
                if tick >= 100 and not ((fraction >= 1. or low_valid) and (fraction <= 0. or high_valid)):
                    raise ValueError("Measured allocation unavailable for actual commanded blend")
                ff = (1.-fraction)*low if fraction < 1. else np.zeros(25)
                ff = ff+(fraction*high if fraction > 0. else np.zeros(25))
                if tick < 100:
                    blend = tick/100.
                    blend = blend*blend*(3.-2.*blend)
                    ff = (1.-blend)*preload+blend*fixed
                tracking = (_tracking(b, model, pre, scene, cold, target, command[2])
                    if task and interface in ("posture_goals", "posture_rates") else np.zeros(25))
                control = b.compute_pose_control(model, data, dict(zip(names, next_qref[qi])), kp=kp, kd=kd,
                    target_velocity=dict(zip(names, controller["reference_velocity_scale"]*next_vref[vi])),
                    feedforward=dict(zip(names, ff+tracking)))
                release = manager.evaluate_and_update()
                if any(not r.maintain for r in release.values()) or any(not manager.is_attached(b.Limb(n)) for n in LIMBS[:2]):
                    raise ValueError("Actual PRE grasp capacity/geometry release")
            except (ValueError, FloatingPointError, KeyError, AttributeError, TypeError, OverflowError) as exc:
                status, reason = "PHYSICAL_FAILURE", "Native PRE/control/inference: "+str(exc)
                if policy is not None and task:
                    policy_error = physical._json(dict(task_tick=task_tick, reason=reason, positive_control_fallback=False,
                        observation_shape=list(observation.shape) if observation is not None else None,
                        actor_shape=list(np.shape(actor))))
                break
            # The host-installed integration fence owns every mj_step charge.
            # Never catch its authority/quota/STOP exceptions as scientific failure.
            b.mujoco.mj_step(model, data)
            integrated += 1
            clock_valid = abs(float(data.time)-before-DT) <= 1e-12 and tuple(int(w.number) for w in data.warning) == warnings
            applied = end = None
            try:
                if not clock_valid:
                    raise ValueError("Warning/recovery/discontinuous Native clock")
                manager.completed_native_step(before, applied_data=data)
                applied = _measure(b, model, data, scene, manager, intent, geom_groups)
                endpoint = b.fresh_data(model, data)
                end = _measure(b, model, endpoint, scene, manager, intent, geom_groups)
                release = manager.evaluate_and_update(applied_data=data)
                errors = []
                if any(not r.maintain for r in release.values()) or any(not manager.is_attached(b.Limb(n)) for n in LIMBS[:2]):
                    errors.append("Actual applied/endpoint grasp capacity/geometry release")
                for sample in (applied, end):
                    _foot_evidence(sample)
                    if not sample["finite"] or sample["unintended_contacts"]:
                        errors.append("Invalid/unintended contact")
                    for foot in sample["feet"].values():
                        if foot["sensor"].slipping or foot["tangential_speed_max_m_s"] > .01:
                            errors.append("Original loaded-foot slip gate")
                if error := b._static_source_error(model, data):
                    errors.append(error)
                b.validate_reference_pose(model, endpoint.qpos)
                velocity = np.asarray(endpoint.qvel)
                if (np.linalg.norm(velocity[:3]) > .1 or np.linalg.norm(velocity[3:6]) > .5 or np.max(np.abs(velocity[6:])) > 1.
                        or not np.isfinite(endpoint.qpos).all() or not np.isfinite(velocity).all()):
                    errors.append("Original actual ROM/speed/finiteness gate")
                torque = data.qfrc_actuator[vi].copy()
                if (np.any(data.qfrc_applied) or np.any(data.xfrc_applied) or np.any(data.qfrc_actuator[:6])
                        or not np.isfinite(torque).all() or np.any(np.abs(torque) > limits)):
                    errors.append("Original motor-only capability/no-external-force invariant")
                saturation_ticks = saturation_ticks+1 if any(control.saturated) else 0
                if saturation_ticks >= 250:
                    errors.append("Original .5s persistent saturation gate")
                stable = physical._stable(data.qvel) and physical._stable(endpoint.qvel)
                if task:
                    afoot, efoot = applied["feet"][target], end["feet"][target]
                    moving = LIMBS.index(target_name)
                    if state["separated"][moving] and (afoot["source_contacts"] or efoot["source_contacts"] or efoot["gap_m"] <= 0.):
                        errors.append("One-way selected source-foot recontact")
                    state["separated"][moving] |= bool(not afoot["source_contacts"] and not efoot["source_contacts"] and efoot["gap_m"] > .0002)
                    state["forbidden"][moving, source[moving]] = state["separated"][moving]
                    ga, ma, _ = portable.geometry_ready(model, pre, goal)
                    ge, me, _ = portable.geometry_ready(model, endpoint, goal)
                    updates = update_readiness(goal, state, applied, end, stable=stable,
                        geometry_applied=ga, geometry_endpoint=ge, hard_valid=not errors)
                    if not updates["required_support_valid"]:
                        errors.append("Required both-epoch three/four-source support gate")
                    state.update(updates, commands=command.copy(), raw_action=raw.copy(), previous_action=decoded.copy(),
                        support_request=float(decoded[25]), reference=next_qref[qi].copy(), rate=next_vref[vi].copy(),
                        cached_low_Nm=low.copy(), cached_high_Nm=high.copy(), low_valid=low_valid, high_valid=high_valid,
                        cached_feedforward_Nm=ff.copy())
                    if mapper is not None:
                        state.update(mapper_target_reference=np.asarray(mapper.target_reference).copy(),
                            mapper_virtual_root_position=np.asarray(mapper.virtual_root_position).copy(),
                            mapper_valid=bool(mapper.valid), mapper_valid_fraction=float(mapper.valid_fraction))
                    for i, name in enumerate(LIMBS[2:], 2):
                        supported = all(m["feet"][b.Limb(name)]["support_valid"] for m in (applied, end))
                        state["support_ticks"][i] = state["support_ticks"][i]+1 if state["separated"][i] and supported else 0
                    valid, ready = updates["required_support_valid"], updates["goal_ready"]
                else:
                    valid = all(physical._support_valid(m, target_name, True) for m in (applied, end))
                    ready = valid and stable
                    prep_ticks = prep_ticks+1 if ready else 0
                actual_acceleration = (endpoint.qvel[vi]-pre.qvel[vi])/DT
                previous_filtered = filtered.copy()
                filtered += (1.-math.exp(-DT/.05))*(actual_acceleration-filtered)
                difference = task_tick > 0 if task else tick > 0
                raw_jerk = (actual_acceleration-acceleration)/DT if difference else np.zeros(25)
                filtered_jerk = (filtered-previous_filtered)/DT if difference else np.zeros(25)
                acceleration = actual_acceleration
                row = dict(interval_index=tick, task_interval_index=task_tick if task else None, target_foot=target_name,
                    movement_phase=state["movement_phase"] if task else None, valid_support=valid, stable=stable, ready=ready,
                    goal_ready_window_s=state["preparation_window_s"] if task else 0.,
                    applied=applied, endpoint=end, pre_qpos=pre.qpos.copy(), endpoint_qpos=endpoint.qpos.copy(),
                    endpoint_qvel=endpoint.qvel.copy(), actor_action=actor.copy() if task else np.zeros(26),
                    previous_action=decoded, raw_action=raw, command=command, reference_qpos=next_qref, reference_qvel=next_vref,
                    motor_feedforward_Nm=ff, foot_tracking_motor_Nm=tracking, motor_control=control, motor_applied_torque_Nm=torque,
                    work_J=float(np.abs(torque*(endpoint.qpos[qi]-pre.qpos[qi])).sum()),
                    raw_jerk_integral=float(DT*np.sum(raw_jerk**2)), filtered_jerk_integral=float(DT*np.sum(filtered_jerk**2)),
                    preparation_reach_margin_m=min(ma, me) if task else None,
                    hard_valid=not errors, failures=errors)
                rows.append(physical._json(row))
                trace.append(dict(time_s=float(data.time), qpos=endpoint.qpos.copy(), qvel=endpoint.qvel.copy(),
                    ctrl=data.ctrl.copy(), eq_active=data.eq_active.copy()))
                qref, vref = next_qref, next_vref
                if errors:
                    status, reason = "PHYSICAL_FAILURE", "; ".join(errors)
                    break
            except (ValueError, FloatingPointError, KeyError, AttributeError, TypeError) as exc:
                status, reason = "PHYSICAL_FAILURE", "Native interval measurement: "+str(exc)
                failed_interval = physical._json(dict(interval_index=tick, task_interval_index=task_tick if task else None,
                    applied=applied, endpoint=end, measurement_complete=False, physical_valid=False, reason=reason))
                try:
                    manager.evaluate_and_update(applied_data=data)
                except (ValueError, FloatingPointError):
                    pass
                break
        else:
            status, reason = "HORIZON", "Full Native horizon measured; goal qualification is independent"
        final_qpos, final_qvel = data.qpos.copy(), data.qvel.copy()
        fatigue_steps = manager._fatigue_step_count
    scored = [row for row in rows if row["task_interval_index"] is not None]
    task_intervals = max(0, integrated-PREPARATION_INTERVALS)
    completed = status == "HORIZON" and task_intervals == TASK_INTERVALS and len(scored) == TASK_INTERVALS
    support_fraction = sum(row["valid_support"] for row in scored)/max(1, task_intervals)
    mechanical = bool(completed and support_fraction >= .999 and all(row["hard_valid"] for row in rows))
    success = bool(mechanical and state["preparation_window_s"]+1e-8 >= goal["stable_window_s"])
    phases, totals = _quality(scored, names, limits)
    if len(scored) != task_intervals:
        # Unknown torque/jerk in a failed interval must not become zero cost.
        totals = {key: None for key in totals}
        phases = {name: {key: None for key in values} for name, values in phases.items()}
    report = physical._json(dict(complete=True, status=status, reason=reason, scope=scope, native_control=control_source,
        physical_valid=mechanical, task_success=success, success=success, completed_horizon=completed,
        closed_loop_policy_inference=bool(policy is not None and inference_calls and any(d["observations"] is not None for d in decisions)),
        learned_action_replay=replay is not None, teacher_trajectory=False, teacher_targets=False, imitation=False, BC_attempts=0,
        optimizer_updates=0, stats_adaptation=False, episode_charges=1, policy_decisions=decisions_count, inference_calls=inference_calls,
        policy_inference_error=policy_error,
        integrated_intervals=integrated, measured_intervals=len(rows), task_intervals=task_intervals, measured_task_intervals=len(scored),
        measurement_complete=len(rows) == integrated, failed_interval=failed_interval, fatigue_steps=fatigue_steps,
        task_goal=goal["objective"], target_foot=target_name, movement_goal=goal, movement_goal_sha256=api.goal_id(goal),
        unload_success=bool(success and goal["objective"] == "unload"),
        redistribution_success=bool(success and goal["objective"] == "redistribution"),
        goal_binding=spec, observation_size=718, normalization_abi=portable.OBSERVATION,
        observation_frame="physical_noncanonical_V2_suffix", direction_gate=False, target_landing_required=False,
        readiness_scope=goal["readiness_scope"], goal_ready_window_s=state["preparation_window_s"],
        required_support_fraction=support_fraction, stable_fraction=sum(r["stable"] for r in scored)/max(1, task_intervals),
        whole_episode_stability_gate=False, initial_target_source_normal_N=state["target_force_initial_N"] if scored else None,
        final_movement_phase=state["movement_phase"], phases=phases, quality_totals=totals,
        quality_scope="all_measured_task_intervals_including_failed_motion_report_only",
        controller=portable.controller_descriptor(interface), actual_impedance=dict(stiffness_Nm_rad=[kp[n] for n in names],
            damping_Nms_rad=[kd[n] for n in names], leg_stiffness_scale=3., leg_damping_scale=math.sqrt(3.),
            arm_waist_scale=1., application="unchanged_before_preparation_through_task"),
        source_start_id=pose["id"], initial_qpos=q0, original_reference_qpos=reference.qpos,
        start_state_sha256=legacy._digest(physical._json(task_start)) if task_start is not None else None,
        initial_state_scope="independent_Native_preparation_not_matched_GPU_initial_dynamics",
        task_initial_state=task_start, final_qpos=final_qpos, final_qvel=final_qvel,
        motor_names=names, motor_limits_Nm=limits, allocation_history=allocations,
        motor_only=True, root_wrench=False, planned_force_injection=False, foot_equalities=False,
        criteria=dict(full_task_s=10., final_continuous_s=goal["stable_window_s"], both_epochs=True,
            gap_strictly_above_m=.0002, contacts=0, normal_max_N=1., resultant_max_N=1.,
            desired_force_ratio=goal["desired_force_ratio"], baseline_min_N_strict=5.,
            stable_speed_limits=[.02, .05, .1], motion_speed_limits=[.1, .5, 1.]),
        policy_proof=policy.proof if policy is not None else None, replay_proof=replay.proof if replay is not None else None,
        implementation_sources_sha256=portable.implementation_sources(), stage3_qualified=False,
        native_episode_goal_qualified=success, physical_policy_qualification=False))
    with (output/"model.xml").open("x") as stream:
        stream.write(metadata["mjcf_xml"])
    with (output/"native-samples.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False)+"\n")
        if failed_interval is not None:
            stream.write(json.dumps(failed_interval, allow_nan=False)+"\n")
    with (output/"native-trace.npz").open("xb") as stream:
        np.savez_compressed(stream, time_s=np.array([r["time_s"] for r in trace]),
            qpos=np.array([r["qpos"] for r in trace]).reshape(-1, 32), qvel=np.array([r["qvel"] for r in trace]).reshape(-1, 31),
            ctrl=np.array([r["ctrl"] for r in trace]).reshape(-1, 25), eq_active=np.array([r["eq_active"] for r in trace]))
    if policy is not None:
        valid_decisions = [d for d in decisions if d["observations"] is not None]
        with (output/"native-policy-decisions.npz").open("xb") as stream:
            np.savez_compressed(stream, task_ticks=np.array([d["task_ticks"] for d in valid_decisions], int),
                observations=np.array([d["observations"] for d in valid_decisions], np.float32).reshape(-1, 718),
                actor_actions=np.array([d["actor_actions"] for d in valid_decisions], np.float32).reshape(-1, 26))
    report["files"] = {name: physical._sha(output/name) for name in
        ("model.xml", "native-samples.jsonl", "native-trace.npz", *(["native-policy-decisions.npz"] if policy is not None else []))}
    with (output/"qualification.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report
