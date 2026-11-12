"""718-feature, noncanonical movement actor export and engine-free inference.

No backend is imported until an authenticated export restores a learner on CPU.
The 671/635 loaders and their array inventories are deliberately not extended.
"""
from copy import deepcopy
from functools import cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

from scripts import stage2_policy as physical

ROOT = Path(__file__).resolve().parents[1]
ABI = CONTROLLER = "movement_preparation_motor_v1"
FAMILY = "movement_preparation_policy_v1"
OBSERVATION = "movement_preparation_observation_v1"
OBSERVATION_SIZE = 718
SCHEMA = "movement_preparation_portable_actor_v1"
ARRAY_SHAPES = dict(physical.ARRAY_SHAPES, hidden0_w=(718, 128), stats_mean=(718,), stats_m2=(718,))
_sha = physical._sha


@cache
def _pure(name):
    spec = importlib.util.spec_from_file_location("_movement_portable_"+name, ROOT/"src/boulder_v1"/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def observation_layout():
    layout, offset = dict(movement_preparation_goal=[0, 47], bilateral_task=[47, 83]), 83
    for name, size in physical.OBSERVATION_BLOCKS:
        layout[name] = [offset, offset+size]
        offset += size
    return layout


def controller_descriptor(interface):
    """Rebuild the actual movement/V2 descriptor, never the canonical V5 one."""
    if interface not in ("motor_rates", "posture_goals", "posture_rates"):
        raise ValueError("Declare motor_rates, posture_goals or posture_rates")
    motor, active = interface == "motor_rates", 26 if interface == "motor_rates" else 3
    tracking = dict(enabled=not motor, kp_N_m=3500., kd_N_s_m=35., normal_force_bounds_N=[-30., 80.],
        gate="positive_clearance_and_live_unload_only", tangent_kp_N_m=500., tangent_kd_N_s_m=40.,
        tangent_force_max_N=20., translation_scope="selected_foot_normal_and_tangent",
        orientation_kp_Nm_rad=80., orientation_kd_Nm_s_rad=2., moment_max_Nm=5., orientation_scope="both_feet",
        desired_orientation="per_start_cold_shoe_geom_rotations_world",
        orientation_error="half_sum_cross_actual_column_desired_column_world",
        angular_jacobian="current_pre_cdof_angular_times_ancestors_motor_columns_6_31_only",
        desired_point="cold_END_plus_clearance_times_source_surface_normal",
        jacobian="current_pre_cdof_actual_END_motor_rows_6_31_only",
        application="PD_plus_planned_FF_plus_tracking_motor_torque_before_original_gear_clamp",
        force_kind="internal_task_space_motor_control_not_injected_ground_reaction")
    descriptor = dict(id=ABI, revision=1, task_goal="per_goal_objective", target_ratio="per_goal_desired_force_ratio",
        active_actions=active, carrier_actions=26, likelihood_channels=list(range(active)),
        coordinates=["bounded_hinge_reference_rate"]*25+["target_support_intent_rate"] if motor else
            ["signed_world_lateral_goal_rate", "target_support_intent_rate", "normal_clearance_rate"] if interface == "posture_rates" else
            ["signed_world_lateral_goal", "target_support_relief_goal", "normal_clearance_goal"],
        command_bounds="original_compiled_hinge_ROM" if motor else [[-.1, .1], [0., 1.], [0., .01]],
        clearance_authority="discovered_hinge_coordination_not_a_decoded_clearance_goal" if motor else True,
        positive_support_intent="decreases_selected_foot_fraction", target_foot="per_goal_explicit_target_foot",
        reference_tau_s=1.5, action_scale=.25, stiffness_scale=3., damping_scale=3.**.5,
        gain_scope="legs", gain_motor_groups=["hip", "knee", "ankle"],
        gains_application="once_at_source_startup_before_preparation_same_gains_for_task",
        geometric_reference="none_actor_integrates_all_hinge_references" if motor else
            "cold_root_lateral_x_goal_bounded_reach_y_cold_z_and_quaternion",
        inherits_old_native_qualification=False, inherits_source_qualification=False,
        contact_targets="unchanged_source_supports_next_contact_is_metadata_only" if motor else
            "unchanged_cold_END_points_normals_and_shoe_rotations",
        zero_goal="zero_rates_hold_current_hinge_reference_and_support_fraction" if motor else
            "exact_cold_hinges_and_cold_root_metadata",
        allocation_period_intervals=50, allocation="conditional_per_world_lax_map_high_all4_low_selected_foot_inactive",
        allocation_points="current_actual_normal_force_weighted_sole_CoP_and_current_hand_sites_selected_absent_cold_anchor",
        allocation_pressure_availability="stationary_foot_requires_actual_sole_pressure_and_admissible_contact_count",
        application="blend_cached_motor_torques_each_native_interval_no_planned_force_injection",
        writes_physical_root_pose=False, applies_root_wrench=False, attaches_feet=False, injects_planned_reactions=False,
        preparation="all4_stance_current_leg_impedance_unweighted_contact_means_original_references_retained",
        history="base_previous_action_is_decoded25_plus_support_intent_raw3_in_metrics",
        unused_channels="none" if motor else "3:26_ignored_even_if_nonfinite",
        certification="analytic_mapper_and_planned_allocation_are_not_physical_qualification",
        actor_to_world="identity_hinge_rates_or_signed_world_primitive_no_foot_side_transform",
        raw_action_history="decoded_full_carrier_in_previous_action_legacy_raw3_support_intent_only",
        foot_tracking=tracking, decomposition_feedforward="planned_FF_plus_tracking_motor_Nm_plus_declared_pulse",
        action_interface=interface, command_frame="physical_world_no_supportward_requirement", technique="not_prescribed",
        target_landing_required=False, foot_pose_servo_enabled=not motor,
        normalized_action_bounds=[[-1., 1.]]*(26 if motor else 3) if interface != "posture_goals" else
            [[-1., 1.], [0., 1.], [0., 1.]],
        reference_velocity_limit_rad_s=.5, reference_acceleration_limit_rad_s2=2.)
    if interface == "posture_rates":
        descriptor.update(rate_scales=[.025, .5, .01], zero_goal="zero_rates_hold_current_posture_commands_and_support_fraction")
    return descriptor


def reward_descriptor():
    return dict(id="movement_preparation_task_reward_v1", valid_support_per_s=1., measured_force_progress_per_s=2.,
        preparation_ready_per_s=1., attained_per_s=6., physical_failure_base=100.,
        physical_failure_remaining_per_s=50., task_miss=10., learning_reward_scale=.02,
        quality_costs="report_only_no_universal_penalties")


def implementation_sources():
    from scripts import movement_preparation_worker as worker
    names = set(worker.CONTROL_SOURCES) | {"scripts/movement_preparation_native.py",
        "scripts/movement_preparation_policy.py", "scripts/stage2_native.py", "scripts/stage2_policy.py",
        "src/boulder_v1/bilateral_features.py", "src/boulder_v1/motor_skill.py",
        "src/boulder_v1/reference_control.py", "src/boulder_v1/gpu_learning.py"}
    return {name: _sha(ROOT/name) for name in sorted(names)}


def expected_contracts(bank, spec):
    from scripts import movement_preparation_worker as worker
    option = ET.fromstring(bank["fixture_metadata"]["mjcf_xml"]).find("option")
    tolerance = float(option.get("ccd_tolerance", "1e-6")) if option is not None else 1e-6
    overrides = dict(collision_mode="native", ccd_tolerance=tolerance, disableflags=0,
        native_ccd_tolerance=tolerance, native_disableflags=0)
    env = SimpleNamespace(bank=bank, observation_size=718,
        active_actions=26 if spec["action_interface"] == "motor_rates" else 3,
        reward_spec=reward_descriptor(),
        contracts=dict(abi=ABI, observation_version=OBSERVATION, observation_layout=observation_layout(),
            controller=controller_descriptor(spec["action_interface"]), reward_spec=reward_descriptor()),
        identity=dict(model_xml_sha256=bank["model_xml_sha256"], gpu_option_overrides=overrides))
    return worker.binding(env, spec)


def _prove(c, supervisor, bank=None):
    """Host-only same-account proof, including every declared training producer."""
    from scripts import movement_preparation_worker as worker
    legacy = worker._legacy()
    sealed = legacy.load_bank(c, supervisor, validated=True)
    if bank is not None and sealed != bank:
        raise ValueError("Native/export bank differs from sealed movement bank")
    bank = sealed
    goals, spec = worker._spec(c, bank)
    if c.get("perturb", False):
        raise NotImplementedError("Portable Native perturbation is not implemented")
    if c.get("phase") == "test" or bank["layout"]["partition"] == "test":
        raise NotImplementedError("718 test selection is not implemented; no legacy selection reuse")
    qualification = worker._admission(c, bank, supervisor, spec)
    path, frozen, manifest = worker._checkpoint(c, supervisor, spec)
    producer = legacy._producer(supervisor, frozen["policy_job"], ("gpu_train",),
        (frozen["checkpoint"]+"/manifest.json", frozen["checkpoint"]+"/state.npz", "result.json"))
    contracts = expected_contracts(bank, spec)
    history, cfg = manifest["curriculum"], manifest["config"]
    evidence = legacy._read(Path(producer["output"])/"result.json")
    if (manifest.get("schema") != "boulder_gpu_learner_v1" or manifest.get("dynamics_state_saved") is not False
            or manifest.get("state_sha256") != frozen["state_sha256"] or manifest["contracts"] != contracts
            or bank["physical_parameters"] != physical.BASELINE or cfg.get("actor_mean_bound") != 2.
            or qualification["controller"] != contracts["environment"]["controller"]
            or history.get("stage") != FAMILY or history.get("teacher_free") is not True
            or not history.get("jobs") or producer["id"] not in history["jobs"]
            or any(manifest.get(k, False) is not False for k in ("teacher_targets", "imitation"))
            or evidence.get("contracts") != contracts):
        raise ValueError("Exact movement718 scratch/source/controller/checkpoint contract mismatch")
    exposed, bindings = set(), []
    for identity in history["jobs"]:
        job = legacy._producer(supervisor, identity, ("gpu_train",), ("result.json",))
        result = legacy._read(Path(job["output"])/"result.json")
        trained_bank = legacy.load_bank(job["config"], supervisor, validated=True)
        _, trained_spec = worker._spec(job["config"], trained_bank)
        admitted = worker._admission(job["config"], trained_bank, supervisor, trained_spec)
        if (job["config"].get("operation") != "train" or trained_bank["layout"]["partition"] != "train"
                or result.get("complete") is not True or result.get("BC_attempts") != 0
                or result.get("teacher_targets") is not False or result.get("imitation") is not False
                or result.get("contracts") != contracts):
            raise ValueError("Movement history contains unsealed/heldout/teacher-derived training")
        exposed.add(trained_bank["layout"]["geometry_id"])
        bindings.append(dict(bank_job=job["config"]["bank_job"], binding=trained_spec,
            qualification_sha256=legacy._digest(admitted)))
    if (not history.get("trained_geometry_ids") or not set(history["trained_geometry_ids"]) <= exposed
            or not history.get("qualification_history")
            or any(item not in bindings for item in history["qualification_history"])):
        raise ValueError("Movement checkpoint lacks matching teacher-free qualification history")
    if bank["layout"]["partition"] != "train" and bank["layout"]["geometry_id"] in history["trained_geometry_ids"]:
        raise ValueError("Heldout movement geometry was exposed during training")
    return worker, frozen, producer, manifest, contracts, bank, spec, goals


def _arrays(values):
    if set(values) != set(ARRAY_SHAPES):
        raise ValueError("Movement718 portable array inventory mismatch")
    result = {}
    for name, shape in ARRAY_SHAPES.items():
        value = np.asarray(values[name])
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("Invalid movement718 float32 array: "+name)
        result[name] = value.copy()
    if result["stats_count"] < 0 or np.any(result["stats_m2"] < 0) or result["actor_mean_bound"] != 2.:
        raise ValueError("Invalid frozen movement718 normalization/bound")
    return result


def export(c, budget, output, supervisor):
    budget.check()
    output, job = Path(output), budget.job
    live = supervisor.get(job["id"])
    if (c.get("operation") != "export" or c.get("mode") != "pose_opt" or job.get("config") != c
            or live.get("config") != c or live.get("state") != "running" or output != output.resolve()
            or output != Path(job["output"]) or output != Path(supervisor.directory)/job["id"]):
        raise ValueError("Require a current supervised movement718 export job")
    worker, frozen, producer, manifest, contracts, bank, spec, goals = _prove(c, supervisor)
    sources = implementation_sources()
    budget.check()
    import jax
    from boulder_v1 import gpu_learning as g
    with jax.default_device(jax.devices("cpu")[0]):
        learner, cfg, restored = g.load_checkpoint(Path(producer["output"])/frozen["checkpoint"], expected_contracts=contracts)
        if (restored != manifest or cfg.mode != "scratch" or cfg.active_actions != contracts["action"]["active_actions"]
                or cfg.actor_mean_bound != 2. or len(learner.params["hidden"]) != 2
                or any(int(getattr(learner, key)) for key in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Restored actor differs from exact scratch/no-teacher checkpoint")
        arrays = _arrays(dict(hidden0_w=learner.params["hidden"][0]["w"], hidden0_b=learner.params["hidden"][0]["b"],
            hidden1_w=learner.params["hidden"][1]["w"], hidden1_b=learner.params["hidden"][1]["b"],
            actor_w=learner.params["actor"]["w"], actor_b=learner.params["actor"]["b"], stats_count=learner.stats.count,
            stats_mean=learner.stats.mean, stats_m2=learner.stats.m2, actor_mean_bound=np.asarray(cfg.actor_mean_bound, np.float32)))
    budget.check()
    if _prove(c, supervisor)[1:7] != (frozen, producer, manifest, contracts, bank, spec) or implementation_sources() != sources:
        raise ValueError("Movement checkpoint/source changed during export")
    with (output/"portable-policy.npz").open("xb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    metadata = dict(schema=SCHEMA, controller_id=CONTROLLER, normalization_abi=OBSERVATION,
        observation_frame="physical_noncanonical_V2_suffix", frozen_checkpoint=frozen, contracts=contracts,
        config=manifest["config"], curriculum=manifest["curriculum"], goal_binding=spec, movement_goals=goals,
        movement_goal_catalog=worker._catalog(c) or goals,
        implementation_sources_sha256=sources, geometry_id=bank["layout"]["geometry_id"],
        model_sha256=bank["model_xml_sha256"], profile_sha256=bank["layout"]["profile_sha256"],
        active_actions=cfg.active_actions, actor_mean_bound=2., deterministic=True, stats_adaptation=False,
        teacher_targets=False, imitation=False, BC_attempts=0, arrays={k: list(v) for k, v in ARRAY_SHAPES.items()},
        producer_result_sha256=producer["details"]["files"]["result.json"], portable_policy_sha256=_sha(output/"portable-policy.npz"))
    worker._legacy()._write(output/"portable-policy.json", metadata, readonly=True)
    budget.check()
    return dict(complete=True, status="FROZEN_ACTOR_EXPORTED", frozen_checkpoint=frozen, observation_size=718,
        goal_binding=spec, files={name: _sha(output/name) for name in ("portable-policy.npz", "portable-policy.json")},
        optimizer_updates=0, policy_decisions=0, physics_intervals=0, teacher_targets=False, physical_valid=False)


def load_np(path, pins):
    """Externally pinned, stateless NumPy inference; never loads a learner/backend."""
    path = Path(path)
    for file in (path, path.with_suffix(".json")):
        if file != file.resolve() or not file.is_file() or pins.get(file.name) != _sha(file):
            raise ValueError("Movement718 portable file/hash mismatch")
    metadata = json.loads(path.with_suffix(".json").read_text())
    contracts = metadata["contracts"]
    interface = contracts["action"]["interface"]
    descriptor = controller_descriptor(interface)
    active = descriptor["active_actions"]
    spec, cfg, history = metadata["goal_binding"], metadata["config"], metadata["curriculum"]
    api = _pure("movement_preparation")
    catalog = metadata.get("movement_goal_catalog")
    goals = metadata.get("movement_goals")
    if not isinstance(catalog, list) or not catalog or not isinstance(goals, list) or not goals:
        raise ValueError("Movement718 metadata requires explicit catalog coverage and execution goals")
    catalog_ids = {api.goal_id(goal) for goal in catalog}
    execution_ids = {api.goal_id(goal) for goal in goals}
    if (metadata.get("schema") != SCHEMA or metadata.get("controller_id") != CONTROLLER
            or metadata.get("normalization_abi") != OBSERVATION or metadata.get("observation_frame") != "physical_noncanonical_V2_suffix"
            or metadata.get("active_actions") != active or metadata.get("actor_mean_bound") != 2.
            or metadata.get("deterministic") is not True or metadata.get("stats_adaptation") is not False
            or metadata.get("teacher_targets") is not False or metadata.get("imitation") is not False or metadata.get("BC_attempts") != 0
            or metadata.get("portable_policy_sha256") != _sha(path) or metadata.get("implementation_sources_sha256") != implementation_sources()
            or metadata.get("arrays") != {k: list(v) for k, v in ARRAY_SHAPES.items()}
            or contracts["observation"] != dict(id=OBSERVATION, size=718, layout=observation_layout(),
                goal_schema=_pure("movement_preparation").SCHEMA, scenario_config_sha256=spec["scenario_config_sha256"])
            or contracts["action"] != dict(id=ABI, interface=interface, size=26, active_actions=active)
            or contracts["model_abi"] != dict(family=FAMILY, nq=32, nv=31, nu=25, physical_parameters=physical.BASELINE)
            or contracts.get("profile") != "baseline" or any(k in contracts for k in ("baseline", "demonstrations"))
            or contracts["environment"]["controller"] != descriptor or contracts["environment"]["original_physical_limits"] is not True
            or cfg.get("mode") != "scratch" or cfg.get("active_actions") != active or cfg.get("actor_mean_bound") != 2.
            or history.get("teacher_free") is not True or history.get("stage") != FAMILY
            or spec.get("controller_abi") != ABI or spec.get("observation_size") != 718 or spec.get("action_interface") != interface
            or spec.get("goal_schema") != _pure("movement_preparation").SCHEMA
            or spec.get("scenario_config_sha256") != _sha(ROOT/"configs/macro2_movement_scenarios_v1.json")
            or spec.get("movement_goal_sha256") != sorted(catalog_ids) or not execution_ids <= catalog_ids):
        raise ValueError("Movement718 portable ABI/source/teacher-free metadata mismatch")
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Duplicate portable arrays")
        a = _arrays(archive)
    variance = a["stats_m2"]/np.maximum(a["stats_count"], np.float32(1.)) if a["stats_count"] > 1 else np.ones(718, np.float32)
    scale = np.sqrt(np.maximum(variance, np.float32(1e-4)))

    def infer(observations):
        hidden = np.asarray(observations, np.float32)
        if hidden.ndim < 1 or hidden.shape[-1] != 718 or not np.isfinite(hidden).all():
            raise ValueError("Require finite [...,718] movement observations")
        hidden = np.clip((hidden-a["stats_mean"])/scale, -10., 10.)
        for i in range(2):
            hidden = np.tanh(hidden@a[f"hidden{i}_w"]+a[f"hidden{i}_b"])
        mean = hidden@a["actor_w"]+a["actor_b"]
        action = np.tanh(2.*np.tanh(mean/2.)).astype(np.float32)
        action[..., active:] = 0.
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite movement actor result")
        return action

    infer.metadata = deepcopy(metadata)
    return infer


load_portable = load_np


def decode_rates(actor, command):
    """Signed WORLD posture goals, redecoded every 2 ms, never foot-reflected."""
    actor, command = np.asarray(actor), np.asarray(command, float)
    if actor.shape != (26,) or command.shape != (3,) or not np.isfinite(actor[:3]).all() or not np.isfinite(command).all():
        raise ValueError("Require finite active posture channels and current command")
    if np.any(command < [-.1, 0., 0.]) or np.any(command > [.1, 1., .01]):
        raise ValueError("Posture command outside original bounds")
    desired = np.array([.1*np.clip(actor[0], -1., 1.), 1.-np.clip(actor[1], 0., 1.), .01*np.clip(actor[2], 0., 1.)])
    return np.clip((desired-command)*[1., -1., 1.]/(.002*np.array([.025, .5, .01])), -1., 1.)


def geometry_ready(model, data, goal):
    api = _pure("movement_preparation")
    arrays = api.goal_arrays([goal])
    root = model.body("climber_root").id
    api.validate_root_frame(data.xpos[root], np.asarray(data.xmat[root]).reshape(3, 3))
    limb = int(arrays["next_limb_codes"][0])
    if limb == 4:
        origin, bound = data.xpos[root], 0.
    else:
        name = ("left_", "right_")[limb % 2]+("shoulder_pitch" if limb < 2 else "hip_pitch")
        origin = np.asarray(data.xanchor)[model.joint(name).id]
        bound = .31+.27+.04 if limb < 2 else .42+np.hypot(.4, .02)+np.hypot(.09, .025)
    if np.shape(origin) != (3,) or not np.isfinite(origin).all():
        raise ValueError("Missing finite actual reach joint anchor")
    margin = float(np.float32(bound)-np.linalg.norm(arrays["target_positions_m"][0]-np.asarray(origin, np.float32)))
    region = bool(api.preparation_region_contains(arrays, data.xpos[root])[0])
    valid = margin >= arrays["minimum_reach_margins_m"][0] if limb != 4 else region
    return bool(valid and np.isfinite(margin)), margin, region


def native_observation(model, data, scene, profile, bank, pose, measurement, state):
    """47 goal + 36 unchanged V2 task + 635 physical slots, with no reflection."""
    api, bilateral = _pure("movement_preparation"), _pure("bilateral_features")
    goal = api.validate_goal(state["movement_goal"])
    target = "LEFT_FOOT" if goal["target_foot"] == "LF" else "RIGHT_FOOT"
    if state["target_foot"] != target or state.get("movement_goal_sha256") != api.goal_id(goal):
        raise ValueError("Observation goal/physical target/source binding mismatch")
    context = goal["context"]
    intent = {getattr(k, "value", k): getattr(v, "value", v) for k, v in scene.start_configuration.items()}
    source_hash = hashlib.sha256(json.dumps(pose.get("contacts", intent), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if (context.get("layout_geometry_id", bank["layout"]["geometry_id"]) != bank["layout"]["geometry_id"]
            or state["source_contacts_sha256"] != source_hash
            or context.get("source_contacts_sha256", source_hash) != source_hash):
        raise ValueError("Observation goal differs from actual source geometry/contacts")
    suffix = physical.native_observation(model, data, scene, profile, bank, pose, measurement, dict(state, task_goal="unload"))
    feet = {getattr(k, "value", k): v for k, v in measurement["feet"].items()}
    cold = np.asarray(state["cold_foot_positions"], float)
    force = np.array([feet[n]["source_normal_N"] for n in physical.LIMBS[2:]], float)
    counts = np.array([feet[n]["contacts"] for n in physical.LIMBS[2:]])
    normals = np.asarray(state["source_foot_normals"], float)
    history = np.array([state[k] for k in ("target_force_initial_N", "target_force_applied_N", "target_force_endpoint_N")], float)
    if (cold.shape != (2, 3) or normals.shape != (2, 3) or not np.isfinite([cold, normals]).all()
            or not np.isfinite(force).all() or not np.isfinite(history).all() or np.any(force < 0)
            or np.any(history < 0) or counts.dtype.kind not in "iu" or np.any(counts < 0)
            or not np.isfinite([state["target_gap_endpoint_m"], state["support_request"], state["preparation_window_s"]]).all()
            or state["preparation_window_s"] < 0
            or any(type(state[k]) not in (int, np.int32, np.int64) or state[k] < 0 for k in
                ("redistribution_ticks", "unload_ticks"))):
        raise ValueError("Missing finite actual V2 cold/force/contact history")
    metrics = dict(intervals=state["ticks"], target_force_initial_N=history[0], target_force_applied_N=history[1],
        target_ratio=goal["desired_force_ratio"], target_gap_endpoint_m=state["target_gap_endpoint_m"],
        three_support_ready_s=state["ready_ticks"]*.002,
        redistribution_window_s=max(0, state["redistribution_ticks"]-1)*.002,
        unload_window_s=max(0, state["unload_ticks"]-1)*.002,
        three_support_ready=state["three_support_ready"], raw_action=state["raw_action"])
    prefix = bilateral.task_features(data.qpos[:3], np.asarray(pose["qpos"])[:3], cold, normals,
        int(target == "RIGHT_FOOT"), force, counts, metrics, state["commands"], state["support_request"],
        state["reference"], np.asarray(pose["qpos"])[7:])
    _, margin, region = geometry_ready(model, data, goal)
    root = model.body("climber_root").id
    features = api.goal_features(api.goal_arrays([goal]), data.xpos[root], np.asarray(data.xmat[root]).reshape(3, 3),
        state["movement_phase"], dict(reach_margin_m=margin, goal_ready_window_s=state["preparation_window_s"],
            preparation_region_valid=region))[0]
    result = np.concatenate((features, prefix, suffix)).astype(np.float32)
    slot = observation_layout()["weight_shift_geometry_goal"][0]+82
    result[slot:slot+3] = [goal["desired_force_ratio"], .0002 if goal["contact_free_required"] else 0., goal["stable_window_s"]]
    if result.shape != (718,) or not np.isfinite(result).all():
        raise ValueError("Invalid movement718 Native observation")
    return result
