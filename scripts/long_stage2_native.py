"""Private v7 Native loop with strict V2 fixtures and bilateral motor tracking.

No physical or learning backend is imported at module load. Qualification stays
owned by the original loop; the tracking sidecar is control evidence, not a gate.
"""
from copy import copy
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import long_stage2_policy as portable

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_long_stage2_native_core", ROOT/"scripts/stage2_native.py")
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)
_legacy_backend = core._backend
_measure = core._measure
_allocation = core._allocation


def _backend():
    from boulder_v1.bilateral_layout import make_fixture
    backend = _legacy_backend()
    backend.make_fixture = make_fixture
    return backend


def positive_control_rates(command, goal, source_normal_N, velocity, *, root_x, cold_root_x,
                           reference_velocity, target_contacts):
    """Independent constant world goals, gated by measurements, never a script."""
    action = core.goal_rates(command, goal)
    stable = core._stable(velocity)
    settled = np.isfinite(reference_velocity).all() and np.max(np.abs(reference_velocity), initial=0.) <= .03
    shifted = abs(root_x-(cold_root_x+goal[0])) <= .01
    if not (shifted and stable and settled):
        action[1] = min(action[1], 0.)
    if source_normal_N is None or not math.isfinite(source_normal_N) or not 0. <= source_normal_N <= 150. or not stable or not settled:
        action[2] = min(action[2], 0.)
    return action


def _load_frozen_policy(c, supervisor, bank):
    if not c.get("trace_job") or not c.get("checkpoint_job") or not c.get("checkpoint"):
        raise ValueError("Native inference requires a sealed export and exact frozen checkpoint")
    worker, frozen, training, manifest, contracts, _ = portable._prove(c, supervisor, bank)
    phase, partition = c.get("phase"), bank["layout"]["partition"]
    if not ((phase == "validation" and partition in ("train", "validation")) or (phase == "test" and partition == "test")):
        raise ValueError("Frozen Native inference requires explicit validation or selected test geometry")
    producer = worker._producer(supervisor, c["trace_job"], ("pose_opt",),
        ("portable-policy.npz", "portable-policy.json", "result.json"))
    ec = producer["config"]
    if (ec.get("operation") != "export" or any(ec.get(k) != c.get(k) for k in
            ("checkpoint_job", "checkpoint", "bank_job", "fixture", "layout_id", "layout_seed", "task_goal"))):
        raise ValueError("Native export/checkpoint/exact-bank/task producer mismatch")
    selection = {}
    if phase == "test":
        path = Path(supervisor.directory)/"POLICY_SELECTED.json"
        if path != path.resolve() or not path.is_file() or path.stat().st_mode & 0o222:
            raise ValueError("Native test inference requires write-once final policy selection")
        selected = worker._read(path)
        if (selected.get("schema") != "long_stage2_policy_selection_v1" or selected.get("training_ended") is not True
                or selected.get("task_goal") != c["task_goal"]
                or selected.get("active_actions") != contracts["action"]["active_actions"]
                or any(selected.get(k) != v for k, v in frozen.items())):
            raise ValueError("Native test selection does not match the exact frozen actor")
        validations = selected.get("validations", [])
        if not validations or selected.get("validation_job") not in {v["job"] for v in validations}:
            raise ValueError("Final selection lacks sealed matching validations")
        for item in validations:
            job = worker._producer(supervisor, item["job"], ("gpu_eval",), ("evaluation.json", "traces.npz", "model.xml"))
            report = worker._read(Path(job["output"])/"evaluation.json")
            if (job["config"].get("operation") != "evaluate" or job["config"].get("phase") != "validation"
                    or job["config"].get("checkpoint_job") != frozen["policy_job"]
                    or job["config"].get("checkpoint") != frozen["checkpoint"]
                    or item["sha256"] != job["details"]["files"]["evaluation.json"]
                    or report.get("frozen_checkpoint") != frozen or report.get("task_goal") != c["task_goal"]
                    or report.get("stats_adaptation") is not False or report.get("optimizer_updates") != 0):
                raise ValueError("Final selection validation is stale or changed")
        selection = dict(selection_sha256=core._sha(path), validations=validations)
    pins = {name: producer["details"]["files"][name] for name in ("portable-policy.npz", "portable-policy.json")}
    result = worker._read(Path(producer["output"])/"result.json")
    if (result.get("complete") is not True or result.get("status") != "FROZEN_ACTOR_EXPORTED"
            or result.get("frozen_checkpoint") != frozen or result.get("files") != pins
            or any(result.get(k) != 0 for k in ("optimizer_updates", "policy_decisions", "physics_intervals"))):
        raise ValueError("Portable export receipt differs from frozen checkpoint/files")
    infer = portable.load_np(Path(producer["output"])/"portable-policy.npz", pins)
    metadata = infer.metadata
    expected = dict(frozen_checkpoint=frozen, contracts=contracts, config=manifest["config"], curriculum=manifest["curriculum"],
        normalization_abi=portable.OBSERVATION,
        observation_reflection=contracts["environment"]["controller"]["observation_reflection"],
        layout=bank["layout"],
        geometry_id=bank["layout"]["geometry_id"], model_sha256=bank["model_xml_sha256"],
        profile_sha256=bank["layout"]["profile_sha256"], producer_result_sha256=training["details"]["files"]["result.json"])
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError("Portable metadata differs from sealed current actor/bank/model/profile")
    sign = None

    def observation(*args):
        nonlocal sign
        state = args[-1]
        if state["target_foot"] != c["target_foot"]:
            raise ValueError("Policy observation target differs from the actual Native target")
        # The returned policy view is canonical; action decoding stays physical.
        cold = np.asarray(state["cold_foot_positions"])
        sign = (1. if cold[1, 0] >= cold[0, 0] else -1.)*(1. if c["target_foot"] == "LEFT_FOOT" else -1.)
        return portable.native_observation(*args)

    def decode_rates(actor, target_foot, command):
        if sign is None or target_foot != c["target_foot"]:
            raise ValueError("Action decoding requires the current cold source observation")
        return portable.decode_rates(actor, command, sign, c["task_goal"])

    return SimpleNamespace(infer=infer, observation=observation, observation_size=671, task_goal=c["task_goal"],
        decode_rates=decode_rates, metadata=metadata, proof=dict(observation_size=671, export_job=producer["id"],
            observation_version=portable.OBSERVATION, observation_frame="canonical_RIGHT_FOOT_policy_only_physical_traces_unchanged",
            frozen_checkpoint=frozen, portable_files=pins, bank_job=c["bank_job"],
            bank_sha256=worker._sha(Path(supervisor.directory)/c["bank_job"]/"validated-bank.json"),
            geometry_id=bank["layout"]["geometry_id"], model_sha256=bank["model_xml_sha256"],
            profile_sha256=bank["layout"]["profile_sha256"], phase=phase, **selection))


def _inertia_diagnostic(b, model, pre, names, nominal_kd, actual_kd):
    """Read unconstrained effective inertia once; not a contact stability proof."""
    diagnostic = dict(epoch="first_task_fresh_PRE", pre_time_s=float(pre.time),
        scope="unconstrained_inverse_mass_diagonal_estimate_not_contact_stability_proof",
        comparison="nominal_V2_and_actual_gains_no_causal_instability_claim")
    real_backend = getattr(b.mujoco, "__name__", None) == "mujoco"
    full = getattr(b.mujoco, "mj_fullM", None)
    if full is None:
        if real_backend:
            raise ValueError("Native inertia diagnostic requires mj_fullM")
        return dict(diagnostic, status="UNSUPPORTED_FAKE_BACKEND", reason="Fake backend has no mj_fullM", ankles=None)
    mass = np.empty((model.nv, model.nv))
    try:
        full(model, pre, mass)
        api = "model_data_destination"
    except TypeError:
        if not hasattr(pre, "qM"):
            if real_backend:
                raise ValueError("Native legacy mj_fullM requires current PRE qM")
            return dict(diagnostic, status="UNSUPPORTED_FAKE_BACKEND", reason="Legacy fake mj_fullM has no PRE qM", ankles=None)
        full(model, mass, pre.qM)
        api = "model_destination_qM"
    if not np.isfinite(mass).all():
        raise ValueError("Nonfinite current PRE mass matrix")
    inverse_diagonal = np.diag(np.linalg.inv(mass))
    if not np.isfinite(inverse_diagonal).all() or np.any(inverse_diagonal <= 0.):
        raise ValueError("Invalid unconstrained effective inertia")
    inertia = 1./inverse_diagonal
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    ankles = [dict(motor_name=name, motor_dof=int(dofs[i]), Ieff_kg_m2=float(inertia[dofs[i]]),
        old_kd_Nm_s_rad=nominal_kd[name], new_kd_Nm_s_rad=actual_kd[name],
        old_kd_dt_over_2Ieff=float(nominal_kd[name]*core.DT/(2.*inertia[dofs[i]])),
        new_kd_dt_over_2Ieff=float(actual_kd[name]*core.DT/(2.*inertia[dofs[i]])))
        for i, name in enumerate(names) if "ankle" in name]
    return dict(diagnostic, status="MEASURED_ESTIMATE", mj_fullM_api=api, ankles=ankles)


def _restrict_direction(report, rows, cold_feet):
    """Only restrict the original physical result using simultaneous real samples."""
    task = report["task_goal"]
    enabled = task in ("redistribution", "unload")
    sign = (1. if cold_feet[1, 0] >= cold_feet[0, 0] else -1.)*(1. if report["target_foot"] == "LEFT_FOOT" else -1.)
    baseline, ticks, maximum = report["initial_target_source_normal_N"], 0, 0
    samples, last_interval, displacements = 0, None, []
    for row in rows:
        if row.get("task_interval_index") is None:
            continue
        displacement = sign*(np.asarray([row["pre_qpos"][0], row["endpoint_qpos"][0]], float)-report["initial_qpos"][0])
        if task == "unload":
            force_valid = row["unloaded"]
        else:
            forces = [row[e]["feet"][report["target_foot"]]["source_normal_N"] for e in ("applied", "endpoint")]
            force_valid = (baseline is not None and math.isfinite(baseline) and baseline > 0.
                and all(f is not None and math.isfinite(f) and 0. <= f <= .5*baseline for f in forces))
        simultaneous = (enabled and row["ready"] and force_valid and np.isfinite(displacement).all()
            and np.all(displacement >= .005))
        ticks = ticks+1 if simultaneous else 0
        maximum = max(maximum, ticks)
        samples += 1
        last_interval = row["interval_index"]
        displacements.append(displacement)
    terminal = bool(samples and last_interval == report["integrated_intervals"]-1)
    met = bool(enabled and ticks >= 251 and terminal)
    prior = {key: report[key] for key in ("physical_valid", "success", "unload_qualified", "redistribution_qualified")}
    qualification = dict(enabled=enabled, minimum_supportward_m=.005, final_continuous_s=.5,
        both_epochs=True, reference="actual_root_X_minus_cold_root_X_signed_by_source_foot_X_order",
        simultaneous="actual_task_force_goal_and_valid_stable_three_support", source_sign=sign,
        window_s=max(0, ticks-1)*core.DT if terminal else 0., max_window_s=max(0, maximum-1)*core.DT,
        ends_at_last_integrated_interval=terminal, measured_task_samples=samples, window_met=met,
        qualified=bool(enabled and prior["physical_valid"] and met),
        qualification_scope="additional_restriction_of_original_full_horizon_hard_physical_qualification_not_promotion",
        prior_hard_physical_qualification=prior,
        final_applied_displacement_m=displacements[-1][0] if displacements else None,
        final_endpoint_displacement_m=displacements[-1][1] if displacements else None,
        final_window_min_displacement_m=np.min(displacements[-251:], axis=0) if displacements else None)
    report.update(direction_qualification=core._json(qualification), direction_window_s=qualification["window_s"],
        direction_qualified=qualification["qualified"])
    if enabled:
        report.update(physical_valid=bool(prior["physical_valid"] and met), success=bool(prior["success"] and met),
            unload_qualified=bool(prior["unload_qualified"] and met),
            redistribution_qualified=bool(prior["redistribution_qualified"] and met))
        report["success_kind"] = task if report["physical_valid"] else None
        report["full_three_point_unmet"] = not report["unload_qualified"]
        if not met:
            message = "Final simultaneous .5s actual force/stability and >=.005m both-epoch supportward root shift absent"
            report["qualification_failures"].append(message)
            report["unload_qualification_failures"].append(message)


def _tracking_backend(original, task_goal, records, cache):
    """Wrap only private call boundaries; never patch a public backend/module."""
    b = copy(original)
    b.mujoco = SimpleNamespace(**vars(original.mujoco))

    def kinematics(model, data):
        result = original.mujoco.mj_kinematics(model, data)
        cache.cold = np.array([data.site(n.lower()+"_site").xpos.copy() for n in core.LIMBS[2:]])
        cache.cold_rotations = np.array([data.geom(n.lower()+"_geom").xmat.reshape(3, 3).copy() for n in core.LIMBS[2:]])
        return result

    def fresh_data(model, data):
        cache.pre = original.fresh_data(model, data)
        return cache.pre

    def requests(*args, **kwargs):
        cache.cold = np.array(args[7], float, copy=True)
        cache.cold_rotations = np.array(args[8], float, copy=True)
        cache.clearance, cache.foot = float(args[3]), int(args[4])
        cache.task_started = True
        return original.weight_shift_requests(*args, **kwargs)

    def compute(model, data, targets, **kwargs):
        pre = cache.pre
        if pre is None or float(pre.time) != float(data.time) or not np.array_equal(pre.qpos, data.qpos):
            raise ValueError("Tracking requires a fresh current PRE solve, not Native live geometry")
        names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
        raw_prior = np.array([kwargs["feedforward"][name] for name in names], float)
        if raw_prior.shape != (25,) or not np.isfinite(raw_prior).all():
            raise ValueError("Require a finite original 25-motor planned prior")
        task = getattr(cache, "task_started", False)
        actual_kd = kwargs["kd"]
        cache.gains = dict(motor_names=names, stiffness_Nm_rad=[kwargs["kp"][name] for name in names],
            damping_Nms_rad=[actual_kd[name] for name in names], ankle_damping_cap_Nm_s_rad=None,
            impedance_application="original_V2_leg_3_KP_sqrt3_KD_arms_waist_unchanged_preparation_and_task")
        if getattr(cache, "task_started", False) and getattr(cache, "inertia", None) is None:
            cache.inertia = _inertia_diagnostic(b, model, pre, names, actual_kd, actual_kd)
        motor, force, error, angle = np.zeros(25), np.zeros(2), np.zeros(2), np.zeros(2)
        actual = np.array([pre.site(n.lower()+"_site").xpos.copy() for n in core.LIMBS[2:]])
        rotations = np.array([pre.geom(n.lower()+"_geom").xmat.reshape(3, 3).copy() for n in core.LIMBS[2:]])
        orientation_error, angular_velocity, moment, tangent_error, tangent_force = (np.zeros((2, 3)) for _ in range(5))
        desired = cache.cold.copy()
        enabled = task_goal == "unload" and cache.clearance > 0.
        if enabled:
            dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
            if (not np.array_equal(dofs, np.arange(6, 31)) or cache.cold_rotations.shape != (2, 3, 3)
                    or not np.isfinite(cache.cold_rotations).all() or not np.isfinite(rotations).all()):
                raise ValueError("Invalid current foot rotation/motor tracking")
            for foot, name in enumerate(core.LIMBS[2:]):
                site = pre.site(name.lower()+"_site")
                body = int(model.site_bodyid[site.id])
                angular_jac = np.zeros((3, model.nv))
                b.mujoco.mj_jac(model, pre, None, angular_jac, site.xpos, body)
                # This world-frame SO(3) error tracks any cold source rotation,
                # not an angle target specific to one layout or contact corner.
                orientation_error[foot] = .5*np.cross(rotations[foot].T, cache.cold_rotations[foot].T).sum(axis=0)
                cosine = np.clip((np.sum(rotations[foot]*cache.cold_rotations[foot])-1.)*.5, -1., 1.)
                angle[foot] = np.arctan2(np.linalg.norm(orientation_error[foot]), cosine)
                angular_velocity[foot] = angular_jac@pre.qvel
                moment[foot] = 80.*orientation_error[foot]-2.*angular_velocity[foot]
                moment[foot] *= min(1., 5./max(np.linalg.norm(moment[foot]), 1e-12))
                motor += angular_jac[:, dofs].T@moment[foot]
                if foot != cache.foot:
                    continue
                limb = b.Limb(name)
                normal = np.asarray(b.canonical_geometry(cache.scene.region(cache.scene.start_configuration[limb])).foot_surface_frame.normal, float)
                desired[foot] += cache.clearance*normal
                jac = np.zeros((3, model.nv))
                b.mujoco.mj_jac(model, pre, jac, None, site.xpos, body)
                delta, velocity = desired[foot]-actual[foot], jac@pre.qvel
                error[foot], normal_velocity = delta@normal, velocity@normal
                force[foot] = np.clip(3500.*error[foot]-35.*normal_velocity, -30., 80.)
                tangent_error[foot] = delta-error[foot]*normal
                tangent_force[foot] = 500.*tangent_error[foot]-40.*(velocity-normal_velocity*normal)
                tangent_force[foot] *= min(1., 20./max(np.linalg.norm(tangent_force[foot]), 1e-12))
                motor += jac[:, dofs].T@(force[foot]*normal+tangent_force[foot])
                if not np.isfinite([*normal, *jac.ravel()]).all():
                    raise ValueError("Invalid current END Jacobian/normal/motor tracking")
            if not all(np.isfinite(value).all() for value in (motor, force, error, angle, orientation_error, angular_velocity, moment, tangent_error, tangent_force)):
                raise ValueError("Nonfinite foot pose tracking")
            kwargs = dict(kwargs, feedforward={model.joint(int(j)).name:
                kwargs["feedforward"][model.joint(int(j)).name]+motor[i] for i, j in enumerate(model.actuator_trnid[:, 0])})
        control = original.compute_pose_control(model, data, targets, **kwargs)
        records.append(core._json(dict(pre_time_s=float(pre.time), enabled=enabled, clearance_m=cache.clearance,
            phase="task" if task else "prepare", planned_prior_raw_Nm=raw_prior, applied_prior_Nm=raw_prior,
            prior_filter_enabled=False, motor_control=control,
            target_foot=core.LIMBS[2+cache.foot], cold_END_world_m=cache.cold, actual_END_world_m=actual,
            desired_END_world_m=desired, foot_tracking_error_m=error, tracking_force_N=force,
            cold_foot_rotation=cache.cold_rotations, actual_foot_rotation=rotations, desired_foot_rotation=cache.cold_rotations,
            foot_tracking_orientation_error=orientation_error, foot_angular_velocity_world_rad_s=angular_velocity,
            orientation_moment_Nm=moment, angular_error_rad=angle, foot_tracking_tangent_error_m=tangent_error, tangent_force_N=tangent_force,
            foot_tracking_motor_Nm=motor, tracking_generalized_Nm=np.r_[np.zeros(6), motor],
            geometry_epoch="fresh_current_PRE", application="motor_feedforward_before_original_gear_clamp")))
        return control

    def fixture(*args, **kwargs):
        result = original.make_fixture(*args, **kwargs)
        cache.scene = result[2]
        return result

    b.mujoco.mj_kinematics = kinematics
    b.make_fixture, b.fresh_data = fixture, fresh_data
    b.weight_shift_requests, b.compute_pose_control = requests, compute
    return b


def run(c, budget, output, supervisor, bank):
    if c.get("perturb", False):
        raise ValueError("Native perturbation is not implemented; do not silently omit it")
    goal = c.get("task_goal")
    if goal not in ("redistribution", "unload"):
        raise ValueError("Explicit bilateral Native task_goal required")
    learned = c.get("checkpoint") is not None or c.get("checkpoint_job") is not None
    if not learned and goal == "redistribution" and c["clearance_m"] != 0.:
        raise ValueError("Redistribution cannot command clearance")
    output = Path(output)
    if output != output.resolve() or (output/"qualification.json").exists():
        raise ValueError("Native output must be current and unsealed, with no previous qualification")
    records = []
    cache = SimpleNamespace(pre=None, cold=np.zeros((2, 3)), cold_rotations=np.zeros((2, 3, 3)),
        clearance=0., foot=int(c["target_foot"] == "RIGHT_FOOT"), scene=None, gains=None, inertia=None, task_started=False)
    backend_factory = _backend
    core._backend = lambda: _tracking_backend(backend_factory(), goal, records, cache)
    core._load_frozen_policy = _load_frozen_policy
    core._allocation = lambda *a, **kw: _allocation(*a, **kw)

    def measure(*args, **kwargs):
        sample = _measure(*args, **kwargs)
        for foot in sample["feet"].values():
            values = [foot[k] for k in ("source_normal_N", "all_normal_N", "resultant_N", "gap_m")]
            if any(v is None or not math.isfinite(v) for v in values):
                raise ValueError("Missing/nonfinite actual Native foot force or gap measurement")
        return sample

    core._measure = measure

    def rates(command, world_goal, *args, **kwargs):
        order = 1. if cache.cold[1, 0] >= cache.cold[0, 0] else -1.
        world_goal[0] = abs(c["lateral_m"])*order*(1. if c["target_foot"] == "LEFT_FOOT" else -1.)
        return positive_control_rates(command, world_goal, *args, **kwargs)

    core.positive_control_rates = rates
    report = core.run(c, budget, output, supervisor, bank)
    # The caller's CURRENT unsealed artifact only; no bank/history is rewritten.
    qualification = output/"qualification.json"
    if qualification != qualification.resolve() or not qualification.is_file() or not qualification.stat().st_mode & 0o222:
        raise ValueError("Cannot augment a sealed or aliased Native qualification")
    with (output/"native-samples.jsonl").open() as stream:
        _restrict_direction(report, (json.loads(line) for line in stream), cache.cold)
    name = "native-controller-tracking-v6.jsonl"
    with (output/name).open("x") as stream:
        for index, row in enumerate(records):
            row["integrated"] = index < report["integrated_intervals"]
            stream.write(json.dumps(row, allow_nan=False)+"\n")
    tracking = dict(revision=6, controller_id=portable.CONTROLLER, file=name, sha256=core._sha(output/name),
        samples=len(records), control_requests=len(records),
        enabled_intervals=sum(r["enabled"] and r["integrated"] for r in records),
        motor_only=True, geometry_epoch="fresh_current_PRE", original_physical_thresholds_changed=False,
        perturbation="explicitly_rejected_not_implemented", force_order=list(core.LIMBS[2:]), actual_impedance=cache.gains,
        inertia_diagnostic=cache.inertia if cache.inertia is not None else dict(status="NOT_REACHED_FIRST_TASK_PRE", ankles=None),
        planned_prior_filter=dict(enabled=False, scope="original_V2_raw_blended_motor_prior_no_filter_memory",
            observation="original_committed_unperturbed_raw_motor_prior"),
        implementation_sources_sha256={name: core._sha(ROOT/name) for name in
            ("scripts/long_stage2_native.py", "scripts/long_stage2_policy.py", "scripts/stage2_native.py", "scripts/stage2_policy.py",
             "src/boulder_v1/bilateral_symmetry.py")})
    archive = output/"source.zip"
    if archive.is_file():
        if archive != archive.resolve():
            raise ValueError("Native source archive must belong to the current unsealed output")
        tracking["source_archive"] = dict(file=archive.name, sha256=core._sha(archive))
    else:
        tracking["source_archive"] = dict(status="NOT_PRESENT_IN_OUTPUT")
    report["controller_tracking"] = tracking
    if not learned:
        report["controller"].update(revision=6, id=portable.CONTROLLER,
            foot_tracking=portable.controller_descriptor(goal)["foot_tracking"], motor_prior_filter=dict(enabled=False))
        report["controller"]["clearance_rate_gate"].update(source_normal_max_N=150., loaded_release_positive_action_cap=1.,
            loaded_release_clearance_rate_max_m_s=.01, timing="measured_feedback_only_no_successful_motion_schedule")
        report["controller"]["positive_lateral_intent"] = "toward_stationary_foot_by_cold_source_world_X_order"
    if cache.gains is not None:
        report["controller"].update(cache.gains)
    else:
        report["controller"].update(stiffness_Nm_rad=None, damping_Nms_rad=None, impedance_application="NO_CONTROL_APPLIED")
    report["motor_feedforward_decomposition"] = dict(
        native_samples_motor_feedforward_Nm="raw_planned_blended_motor_prior_unfiltered",
        native_trace_interval_motor_feedforward_Nm="raw_planned_blended_motor_prior_unfiltered",
        applied_prior="controller_tracking_sidecar_applied_prior_Nm_equals_raw_planned_motor_prior",
        tracking="controller_tracking_sidecar_foot_tracking_motor_Nm_unfiltered",
        motor_control="original_complete_TorqueCommand_PD_plus_raw_planned_prior_plus_tracking_then_original_clamp")
    report = core._json(report)
    qualification.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report
