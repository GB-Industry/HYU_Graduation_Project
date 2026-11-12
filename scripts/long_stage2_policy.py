"""Sealed bilateral671 exports and engine-free, stateless NumPy inference.

Only export's authenticated restore boundary imports learning/JAX. Native uses
the same portable arithmetic as v7, with a different, strictly pinned ABI.
"""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

from scripts import stage2_policy as legacy

CONTROLLER = "boulder_gpu_bilateral_canonical_right_supportward_pose_v6"
OBSERVATION = "boulder_gpu_bilateral_canonical_right_observation_v6"
ACTION = "boulder_gpu_bilateral_goal_motor_v3:reference_rates"
SCHEMA = "long_stage2_portable_actor_v1"
ARRAY_SHAPES = legacy.array_shapes(671)
_sha = legacy._sha


def observation_layout():
    layout, offset = {"bilateral_task": [0, 36]}, 36
    for name, size in legacy.OBSERVATION_BLOCKS:
        layout[name] = [offset, offset+size]
        offset += size
    return layout


def controller_descriptor(task_goal):
    """Pure current controller contract, independent of a checkpoint's claims."""
    if task_goal not in ("redistribution", "unload"):
        raise ValueError("Explicit bilateral task required")
    active = 2 if task_goal == "redistribution" else 3
    return dict(id=CONTROLLER, revision=6, task_goal=task_goal,
        target_ratio=.5 if active == 2 else 0., active_actions=active, carrier_actions=26,
        likelihood_channels=list(range(active)),
        coordinates=["supportward_lateral_goal", "target_foot_relief_goal", "target_foot_clearance_goal"][:active],
        action_mode="absolute_normalized_supportward_goals", normalized_goal_bounds=[[0., 1.]]*active,
        command_bounds=[[0., .08], [0., 1.], [0., .01]][:active],
        command_frame="lateral_canonical_supportward_other_commands_physical", slew_rates=[.025, .5, .01][:active],
        goal_decode="world_lateral=source_sign*0.08*a0_support_fraction=1-a1_clearance=0.01*a2",
        clearance_authority=active == 3, positive_support_intent="decreases_selected_foot_fraction",
        target_foot="per_world_LEFT_FOOT_or_RIGHT_FOOT", reference_tau_s=1.5, action_scale=.25,
        stiffness_scale=3., damping_scale=3.**.5, gain_scope="legs", gain_motor_groups=["hip", "knee", "ankle"],
        gains_application="once_at_source_startup_before_preparation_same_gains_for_task",
        geometric_reference="cold_root_lateral_x_goal_bounded_reach_y_cold_z_and_quaternion",
        inherits_old_native_qualification=False, inherits_source_qualification=False,
        contact_targets="unchanged_cold_END_points_normals_and_shoe_rotations",
        zero_goal="initial_zero_motionless_later_zero_slews_recovery_not_hold", allocation_period_intervals=50,
        allocation="conditional_per_world_lax_map_high_all4_low_selected_foot_inactive",
        allocation_points="current_actual_normal_force_weighted_sole_CoP_and_current_hand_sites_selected_absent_cold_anchor",
        allocation_pressure_availability="stationary_foot_requires_actual_sole_pressure_and_admissible_contact_count",
        application="blend_cached_motor_torques_each_native_interval_no_planned_force_injection",
        writes_physical_root_pose=False, applies_root_wrench=False, attaches_feet=False, injects_planned_reactions=False,
        preparation="all4_stance_current_leg_impedance_unweighted_contact_means_original_references_retained",
        history="base_previous_action_decoded25_plus_decoded_world_rate3_in_metrics",
        unused_channels=f"{active}:26_ignored_even_if_nonfinite",
        certification="analytic_mapper_and_planned_allocation_are_not_physical_qualification",
        positive_lateral_intent="toward_stationary_foot_by_cold_source_world_X_order",
        actor_to_world="absolute_source_signed_goal_then_slew_world_rate_once_no_v2_sign_conversion",
        raw_action_history="decoded_world_rates_parent_metadata_task_prefix_canonicalizes_only_X",
        ankle_damping_cap_Nm_s_rad=None, motor_prior_filter=dict(enabled=False),
        foot_tracking=dict(enabled=active == 3, kp_N_m=3500., kd_N_s_m=35., normal_force_bounds_N=[-30., 80.],
            gate="positive_clearance_and_live_unload_only",
            tangent_kp_N_m=500., tangent_kd_N_s_m=40., tangent_force_max_N=20.,
            translation_scope="selected_foot_normal_and_tangent",
            orientation_kp_Nm_rad=80., orientation_kd_Nm_s_rad=2., moment_max_Nm=5.,
            orientation_scope="both_feet", desired_orientation="per_start_cold_shoe_geom_rotations_world",
            orientation_error="half_sum_cross_actual_column_desired_column_world",
            angular_jacobian="current_pre_cdof_angular_times_ancestors_motor_columns_6_31_only",
            desired_point="cold_END_plus_clearance_times_source_surface_normal",
            jacobian="current_pre_cdof_actual_END_motor_rows_6_31_only",
            application="PD_plus_planned_FF_plus_tracking_motor_torque_before_original_gear_clamp",
            force_kind="internal_task_space_motor_control_not_injected_ground_reaction"),
        decomposition_feedforward="planned_FF_plus_tracking_motor_Nm_plus_declared_pulse",
        observation_reflection=dict(model="baseline_25_motor_bilateral", canonical_target="RIGHT_FOOT",
            apply_when="physical_target_LEFT_FOOT", prefix_unchanged=[0, 36], reflected_suffix=[36, 671],
            polar_Sxyz=[-1, 1, 1], axial_minus_Sxyz=[1, -1, -1], root_quaternion="w_x_minus_y_minus_z",
            limb_permutation=[1, 0, 3, 2], hold_permutation=[2, 3, 0, 1],
            motor_rule="left_right_exchange_roll_yaw_negative_pitch_elbow_wrist_knee_unchanged",
            shoe_rotation="S_R_S", physical_state_unchanged=True, absolute_actions_unchanged=True,
            normalization="reflect_raw_observation_before_policy_normalization"))


def decode_rates(actor, command, sign, task_goal):
    """Decode a held absolute actor goal against the CURRENT 2 ms command."""
    actor, command = np.asarray(actor), np.asarray(command, float)
    if (actor.shape != (26,) or command.shape != (3,) or not np.isfinite(actor).all()
            or not np.isfinite(command).all() or sign not in (-1., 1.)
            or task_goal not in ("redistribution", "unload")):
        raise ValueError("Require finite current commands and the complete V3 actor carrier")
    bounded = np.clip(actor[:3], 0., 1.)
    desired = np.array([sign*.08*bounded[0], 1.-bounded[1], .01*bounded[2] if task_goal == "unload" else 0.])
    rates = np.clip((desired-command)*[1., -1., 1.]/(.002*np.array([.025, .5, .01])), -1., 1.)
    if task_goal == "redistribution":
        rates[2] = 0.
    return rates


def _contracts(manifest, bank, worker, supervisor):
    """Rebuild the current family binding without constructing any environment."""
    declared, cfg, curriculum = manifest["contracts"], manifest["config"], manifest["curriculum"]
    goal = declared["environment"]["task_goal"]
    descriptor = controller_descriptor(goal)
    active = descriptor["active_actions"]
    reward = dict(id="bilateral_goal_direction_quality_reward_v3", sustained_ready_s=.5, stability_per_s=2.,
        upper_effort_per_s=2., all_effort_per_s=.2, rom_free_half_range_fraction=.8, rom_envelope_per_s=.1,
        controlled_motion_per_s=.05, root_linear_velocity_scale_m_s=.02, root_angular_velocity_scale_rad_s=.05,
        joint_velocity_scale_rad_s=.1, filtered_acceleration_per_s=.02, filtered_acceleration_scale_rad_s2=2.,
        standardized_motion_cap=10., action_difference_squared_per_s=.005, work_per_J=.001, invalid_per_s=2.,
        failure_base=100., failure_remaining_per_s=50., task_goal=goal, target_ratio=descriptor["target_ratio"],
        unload_per_s=6., redistribution_per_s=6., force_reduction_per_s=2., learning_reward_scale=.02,
        force_reduction_saturation_fraction=.5 if active == 2 else 1., upper_effort_weight=8., all_effort_weight=1.,
        direction_min_m=.005, direction_window_s=.5, newly_missed_direction_penalty_raw=100., goal_bonus_requires_direction=True)
    option = ET.fromstring(bank["fixture_metadata"]["mjcf_xml"]).find("option")
    tolerance = float(option.get("ccd_tolerance", "1e-6")) if option is not None else 1e-6
    flags = option.find("flag") if option is not None else None
    overrides = dict(collision_mode="native", ccd_tolerance=tolerance, native_ccd_tolerance=tolerance,
        disableflags=0, native_disableflags=0)
    if (declared["environment"]["gpu_option_overrides"] != overrides or not np.isfinite(tolerance) or tolerance <= 0.
            or flags is not None and any(v == "disable" for v in flags.attrib.values())):
        raise ValueError("Bilateral inference requires unchanged native collision options")
    env = SimpleNamespace(bank=bank, observation_size=671, task_goal=goal, active_actions=active,
        contracts=dict(controller=descriptor, observation_version=OBSERVATION, observation_layout=observation_layout(),
            abi=ACTION.split(":")[0]), identity=dict(model_xml_sha256=bank["model_xml_sha256"], gpu_option_overrides=overrides),
        reward_spec=reward, _rest_observation_spec=bank["reward"])
    expected = worker.binding(env, supervisor)
    api = worker._curriculum()
    qualified, trained = curriculum["qualified_layouts"], curriculum["trained_geometry_ids"]
    api.assert_layout_split([bank["layout"], *qualified])
    by_id = {item["geometry_id"]: item for item in qualified}
    if (manifest.get("schema") != "boulder_gpu_learner_v1" or manifest.get("dynamics_state_saved") is not False
            or cfg.get("mode") != "scratch" or cfg.get("active_actions") != active or cfg.get("actor_mean_bound") != 2.
            or declared != expected or bank["physical_parameters"] != legacy.BASELINE
            or bank["layout"].get("schema") != "weight_shift_layout_candidate_v2"
            or bank["controller"].get("reference_velocity_scale") not in (0, 1)
            or bank["controller"].get("action_scale") != .25
            or bank["controller"].get("reference_tau_s", 1.5) != 1.5
            or bank["controller"].get("allocation_period_intervals", 50) != 50
            or bank["controller"].get("nominal_feet_fraction", .8) != .8
            or curriculum.get("stage") != "bilateral_shift" or curriculum.get("task_goal") != goal
            or not trained or len(set(trained)) != len(trained) or len(by_id) != len(qualified)
            or any(item["partition"] != "train" for item in qualified)
            or any(g not in by_id for g in trained) or not curriculum.get("jobs")
            or any(manifest.get(k, False) is not False for k in ("teacher_targets", "imitation"))):
        raise ValueError("Require current bilateral671 scratch/no-teacher V2 baseline family and authentic training split")
    return expected


def _prove(c, supervisor, bank=None):
    from scripts import long_stage2_worker as worker
    frozen = worker._checkpoint(c, supervisor)
    producer = worker._producer(supervisor, frozen["policy_job"], ("gpu_train",),
        (frozen["checkpoint"]+"/manifest.json", frozen["checkpoint"]+"/state.npz", "result.json"))
    if bank is None:
        bank = worker.load_bank(c, supervisor, validated=True)
    elif worker.load_bank(c, supervisor, validated=True) != bank:
        raise ValueError("Native bank differs from its sealed current-account validation producer")
    manifest = worker._read(Path(producer["output"])/frozen["checkpoint"]/"manifest.json")
    contracts = _contracts(manifest, bank, worker, supervisor)
    evidence = worker._read(Path(producer["output"])/"result.json")
    goal = contracts["environment"]["task_goal"]
    if (c.get("task_goal") != goal or manifest.get("state_sha256") != frozen["state_sha256"]
            or evidence.get("complete") is not True or evidence.get("contracts") != contracts
            or evidence.get("task_goal") != goal
            or evidence.get("BC_attempts") != 0 or evidence.get("teacher_targets") is not False
            or evidence.get("imitation") is not False):
        raise ValueError("Sealed checkpoint/producer scratch history differs from the current contract")
    history = evidence.get("curriculum", {})
    if (history.get("stage") != "bilateral_shift" or history.get("task_goal") != goal
            or not set(manifest["curriculum"]["trained_geometry_ids"]) <= set(history.get("trained_geometry_ids", []))
            or not set(manifest["curriculum"]["jobs"]) <= set(history.get("jobs", []))):
        raise ValueError("Checkpoint curriculum is absent from its sealed producer history")
    exposed = {}
    for identity in manifest["curriculum"]["jobs"]:
        job = worker._producer(supervisor, identity, ("gpu_train",), ("result.json",))
        result = worker._read(Path(job["output"])/"result.json")
        trained_bank = worker.load_bank(job["config"], supervisor, validated=True)
        if (job["config"].get("operation") != "train" or job["config"].get("task_goal") != goal
                or trained_bank["layout"]["partition"] != "train" or result.get("BC_attempts") != 0
                or result.get("teacher_targets") is not False or result.get("imitation") is not False):
            raise ValueError("Curriculum contains unsealed, held-out or teacher-derived training")
        exposed[trained_bank["layout"]["geometry_id"]] = trained_bank["layout"]
    qualified = {item["geometry_id"]: item for item in manifest["curriculum"]["qualified_layouts"]}
    if any(identity not in exposed or qualified[identity] != exposed[identity]
            for identity in manifest["curriculum"]["trained_geometry_ids"]):
        raise ValueError("Trained geometry lacks sealed same-account training history")
    return worker, frozen, producer, manifest, contracts, bank


def export(c, budget, output, supervisor):
    budget.check()
    output, job = Path(output), budget.job
    live = supervisor.get(job["id"])
    if (c.get("operation") != "export" or c.get("mode") != "pose_opt" or job.get("config") != c
            or live.get("config") != c or live.get("state") != "running" or output != output.resolve()
            or output != Path(job["output"]) or output != Path(supervisor.directory)/job["id"]):
        raise ValueError("Require a proven supervised long Stage2 export job")
    worker, frozen, producer, manifest, contracts, bank = _prove(c, supervisor)
    budget.check()
    import jax
    from boulder_v1 import gpu_learning as g
    with jax.default_device(jax.devices("cpu")[0]):
        learner, cfg, restored = g.load_checkpoint(Path(producer["output"])/frozen["checkpoint"], expected_contracts=contracts)
        if (restored != manifest or cfg.mode != "scratch" or cfg.active_actions != contracts["action"]["active_actions"]
                or cfg.actor_mean_bound != 2. or len(learner.params["hidden"]) != 2
                or any(int(getattr(learner, k)) != 0 for k in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Restored actor differs from sealed scratch/no-BC checkpoint")
        arrays = legacy._arrays(dict(hidden0_w=learner.params["hidden"][0]["w"], hidden0_b=learner.params["hidden"][0]["b"],
            hidden1_w=learner.params["hidden"][1]["w"], hidden1_b=learner.params["hidden"][1]["b"],
            actor_w=learner.params["actor"]["w"], actor_b=learner.params["actor"]["b"], stats_count=learner.stats.count,
            stats_mean=learner.stats.mean, stats_m2=learner.stats.m2, actor_mean_bound=np.asarray(cfg.actor_mean_bound, np.float32)), 671)
    budget.check()
    if _prove(c, supervisor)[1:5] != (frozen, producer, manifest, contracts):
        raise ValueError("Sealed policy changed during export")
    with (output/"portable-policy.npz").open("xb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    metadata = dict(schema=SCHEMA, frozen_checkpoint=frozen, config=manifest["config"], contracts=contracts,
        curriculum=manifest["curriculum"], controller_id=CONTROLLER, geometry_id=bank["layout"]["geometry_id"],
        normalization_abi=OBSERVATION, observation_reflection=contracts["environment"]["controller"]["observation_reflection"],
        layout=bank["layout"],
        model_sha256=bank["model_xml_sha256"], profile_sha256=bank["layout"]["profile_sha256"],
        actor_mean_bound=2., active_actions=cfg.active_actions, deterministic=True, stats_adaptation=False,
        teacher_targets=False, imitation=False, BC_attempts=0, arrays={k: list(v) for k, v in ARRAY_SHAPES.items()},
        producer_result_sha256=producer["details"]["files"]["result.json"], portable_policy_sha256=_sha(output/"portable-policy.npz"))
    from scripts.stage1_campaign import write_json
    write_json(output/"portable-policy.json", metadata, readonly=True)
    budget.check()
    return dict(complete=True, status="FROZEN_ACTOR_EXPORTED", frozen_checkpoint=frozen,
        task_goal=contracts["environment"]["task_goal"], active_actions=cfg.active_actions, observation_size=671,
        files={name: _sha(output/name) for name in ("portable-policy.npz", "portable-policy.json")},
        optimizer_updates=0, policy_decisions=0, physics_intervals=0, teacher_targets=False, physical_valid=False)


def load_np(path, pins):
    """Load pinned arrays, never JAX; inputs are already-canonical raw V6 observations."""
    path = Path(path)
    metadata_path = path.with_suffix(".json")
    if metadata_path != metadata_path.resolve() or pins.get(metadata_path.name) != _sha(metadata_path):
        raise ValueError("Portable metadata pin mismatch")
    metadata = json.loads(metadata_path.read_text())
    contracts = metadata["contracts"]
    goal = contracts["environment"]["task_goal"]
    descriptor = controller_descriptor(goal)
    model, layout = contracts["model_abi"], metadata["layout"]
    profile_hash = hashlib.sha256(json.dumps(legacy.BASELINE, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if (contracts["environment"]["controller"] != descriptor or contracts["observation"]["id"] != OBSERVATION
            or contracts["observation"]["size"] != 671
            or contracts["observation"]["layout"] != observation_layout()
            or contracts["action"] != dict(id=ACTION, size=26, active_actions=descriptor["active_actions"])
            or contracts.get("profile") != "baseline" or any(k in contracts for k in ("baseline", "demonstrations"))
            or any(model.get(k) != v for k, v in dict(nq=32, nv=31, nu=25,
                family="bilateral_tracking_original_physics_v1", physical_parameters=legacy.BASELINE).items())
            or layout.get("schema") != "weight_shift_layout_candidate_v2" or layout.get("family") != "bilateral_layouts_v1"
            or layout.get("geometry_id") != metadata.get("geometry_id")
            or layout.get("model_sha256") != metadata.get("model_sha256")
            or layout.get("profile_sha256") != profile_hash or metadata.get("profile_sha256") != profile_hash
            or metadata.get("BC_attempts") != 0 or metadata.get("teacher_targets") is not False
            or metadata.get("imitation") is not False or metadata["config"].get("mode") != "scratch"
            or metadata["config"].get("active_actions") != descriptor["active_actions"]
            or metadata["config"].get("actor_mean_bound") != 2.
            or metadata.get("normalization_abi") != OBSERVATION
            or metadata.get("observation_reflection") != descriptor["observation_reflection"]
            or metadata["curriculum"].get("stage") != "bilateral_shift" or metadata["curriculum"].get("task_goal") != goal
            or any(item.get("schema") != "weight_shift_layout_candidate_v2" or item.get("partition") != "train"
                for item in metadata["curriculum"]["qualified_layouts"])):
        raise ValueError("Portable bilateral policy ABI mismatch")
    return legacy.load_portable(path, pins, observation_size=671, controller=CONTROLLER,
        schema=SCHEMA, active_actions=descriptor["active_actions"])


load_portable = load_np


def native_observation(model, data, scene, profile, bank, pose, measurement, state):
    """Pack physical V5 state, then reflect only the raw LF-target policy view."""
    from boulder_v1.bilateral_features import task_features
    from boulder_v1.bilateral_symmetry import canonicalize_observation
    from boulder_v1.contact_geometry import canonical_geometry
    suffix = legacy.native_observation(model, data, scene, profile, bank, pose, measurement, state)
    feet = {getattr(k, "value", k): v for k, v in measurement["feet"].items()}
    foot = legacy.LIMBS[2:].index(state["target_foot"])
    force = np.asarray([feet[n]["source_normal_N"] for n in legacy.LIMBS[2:]], float)
    counts = np.asarray([feet[n]["contacts"] for n in legacy.LIMBS[2:]], int)
    cold = np.asarray(state["cold_foot_positions"], float)
    history = [state[k] for k in ("target_force_initial_N", "target_force_applied_N", "target_force_endpoint_N")]
    if (cold.shape != (2, 3) or not np.isfinite(cold).all() or not np.isfinite(force).all()
            or any(v is None or not np.isfinite(v) for v in history)):
        raise ValueError("Missing finite actual cold END/force history")
    source = np.asarray(state["source"], int)[2:]
    normals = np.array([canonical_geometry(scene.contact_regions[h]).foot_surface_frame.normal for h in source])
    metrics = dict(intervals=state["intervals"], target_force_initial_N=history[0], target_force_applied_N=history[1],
        target_ratio=.5 if state["task_goal"] == "redistribution" else 0.,
        target_gap_endpoint_m=feet[state["target_foot"]]["gap_m"] if state["intervals"] else 0.,
        three_support_ready_s=state["ready_ticks"]*.002,
        redistribution_window_s=max(0, state["redistribution_ticks"]-1)*.002,
        unload_window_s=max(0, state["unload_ticks"]-1)*.002,
        three_support_ready=state["three_support_ready"], raw_action=state["raw_action"])
    prefix = task_features(data.qpos[:3], np.asarray(pose["qpos"])[:3], cold, normals, foot,
        force, counts, metrics, state["commands"], state["raw_action"][1], state["reference"], np.asarray(pose["qpos"])[7:])
    physical = np.concatenate((prefix, suffix)).astype(np.float32)
    names = tuple(model.joint(int(j)).name for j in model.actuator_trnid[:, 0])
    return canonicalize_observation(physical, observation_layout(), names, foot, xp=np)
