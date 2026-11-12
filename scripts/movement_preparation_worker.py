"""Lazy 718-feature worker adapter. Importing this module owns no backend/account.

Only validate/train/evaluate are implemented. Qualification is goal/seed/source
specific; the policy ABI is a goal-conditioned family, not target coordinates.
The existing supervisor, immutable halt, quotas and physical integrator own all
execution authority. There is no standalone launcher or legacy-policy transfer.
"""
from copy import deepcopy
from functools import cache, partial
import gc
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "configs/macro2_movement_scenarios_v1.json"
ABI, FAMILY = "movement_preparation_motor_v1", "movement_preparation_policy_v1"
OBSERVATION = "movement_preparation_observation_v1"
CANONICAL_FRAME = "canonical_LF_v2"
CANONICAL_ABI = "movement_preparation_canonical_lf_motor_v2"
CANONICAL_OBSERVATION = "movement_preparation_canonical_lf_observation_v2"
PHYSICAL_CONTROLLER_FIELDS = dict(id=ABI, revision=1,
    actor_to_world="identity_hinge_rates_or_signed_world_primitive_no_foot_side_transform",
    command_frame="physical_world_no_supportward_requirement")
QUALIFICATION_SCHEMA = "movement_preparation_qualification_v1"
OPERATIONS = dict(validate="gpu_validate", train="gpu_train", evaluate="gpu_eval")
POSITIVE_CONTROLLER = dict(id="movement_preparation_measured_geometry_v2", revision=2,
    scope="independent_measured_feedback_geometry_comparator_unqualified_until_integrated",
    source="cold_source_FK", lateral_clip_m=.08, unload_clearance_m=.01,
    lateral_target="signed_goal_geometry_minus_cold_pelvis_or_next_limb_hip_world_X",
    support_target="per_goal_desired_force_ratio_or_one_for_rest_recovery",
    clearance_target="unload_clearance_m_for_unload_else_zero",
    feedback=dict(scope="independent_comparator_only_not_policy_gate",
        root_x_target="cold_source_pelvis_x_plus_signed_lateral", root_x_error_max_m=.01,
        reference_rate_max_abs_rad_s=.03,
        support_fraction_gate="three_support_ready_and_reference_settled_and_measured_root_x_aligned",
        clearance_gate="three_support_ready_and_reference_settled_and_both_force_epochs_finite_bounded",
        target_force_epochs=["target_force_applied_N", "target_force_endpoint_N"], target_force_max_N=150.,
        when_unready="hold_current_support_fraction_and_clearance_command_m"),
    motor_interface=dict(mapper="cold_source_geometry_with_gated_clearance",
        support_intent="clip((current_fraction-gated_fraction)/(.5*.2),-.5,.5)"),
    primitive_interface="absolute_signed_lateral_over_.1_relief_one_minus_gated_fraction_clearance_over_.01",
    direction_gate=False, trajectory_labels=False, teacher_targets=False)
PERTURBATION = dict(kind="motor_only_waist_pulse", start_s=2., end_s=2.1,
    capacity_fraction=.05, recovery_ready_s=.5)
CONTROL_SOURCES = ("scripts/movement_preparation_worker.py", "scripts/long_stage2_worker.py", "scripts/stage2_worker.py",
    "src/boulder_v1/gpu_movement_preparation_env.py", "src/boulder_v1/movement_preparation.py",
    "src/boulder_v1/gpu_canonical_movement_env.py", "src/boulder_v1/movement_symmetry.py",
    "src/boulder_v1/gpu_bilateral_shift_env_v2.py", "src/boulder_v1/gpu_weight_shift_env.py",
    "src/boulder_v1/gpu_stance_env.py", "src/boulder_v1/gpu_env.py", "src/boulder_v1/gpu_support.py",
    "src/boulder_v1/weight_shift_posture.py", "src/boulder_v1/runtime.py",
    "src/boulder_v1/gpu_model.py", "src/boulder_v1/bilateral_layout.py",
    "src/boulder_v1/weight_shift_layout.py", "src/boulder_v1/natural_stance.py",
    "src/boulder_v1/static_state.py", "src/boulder_v1/static_control.py",
    "src/boulder_v1/contact_geometry.py")


def _legacy():
    from scripts import long_stage2_worker as legacy
    return legacy


@cache
def _goals():
    spec = importlib.util.spec_from_file_location("movement_worker_goal_contract",
        ROOT / "src/boulder_v1/movement_preparation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _device():
    import jax
    import jax.numpy as jp
    from boulder_v1 import gpu_learning as g
    from boulder_v1.gpu_movement_preparation_env import GpuMovementPreparationEnv
    from boulder_v1.gpu_canonical_movement_env import GpuCanonicalMovementEnv, reflect_action
    from boulder_v1.bilateral_layout import make_fixture
    from boulder_v1.weight_shift_posture import weight_shift_requests, _root_rotation
    return SimpleNamespace(jax=jax, jp=jp, g=g, Env=GpuMovementPreparationEnv,
        CanonicalEnv=GpuCanonicalMovementEnv, reflect_action=reflect_action,
        fixture=make_fixture, mapper=weight_shift_requests, rotation=_root_rotation)


def _canonical(c):
    if "movement_frame" not in c:
        return False
    if c["movement_frame"] != CANONICAL_FRAME:
        raise ValueError("Only explicit movement_frame='canonical_LF_v2' is supported")
    if c.get("operation") not in OPERATIONS:
        raise NotImplementedError("Canonical movement frame supports GPU validate/train/evaluate only; Native/export are unsupported")
    return True


def _progress_reward(c):
    if "movement_reward" not in c:
        return False
    if c["movement_reward"] != "progress_v2":
        raise ValueError("Only explicit movement_reward='progress_v2' is supported")
    if c.get("operation") not in OPERATIONS:
        raise NotImplementedError("Movement progress_v2 reward supports GPU validate/train/evaluate only")
    if not _canonical(c) or c.get("movement_action", "motor_rates") != "posture_rates":
        raise ValueError("progress_v2 requires explicit canonical_LF_v2 posture_rates")
    return True


def _canonical_controller_fields(interface):
    return dict(id=CANONICAL_ABI, revision=2, canonical_input="LF",
        actor_to_world=("LF_identity_RF_left_right_motor_permutation_roll_yaw_negated_support_scalar_unchanged"
            if interface == "motor_rates" else
            "LF_identity_RF_negate_channel_0_signed_world_X_channels_1_2_unchanged_3_26_ignored"),
        command_frame="canonical_LF_actor_to_physical_world_once", source_observation_version=OBSERVATION,
        observation_reflection=dict(canonical_target="LF", apply_when="physical_goal_target_foot_RF",
            target_foot_source="goal_prefix_17_19_for_observations_State.moving_eq_3_for_actions",
            source_observation_version=OBSERVATION, reflected_goal=[0, 47], prefix_unchanged=[47, 83], reflected_suffix=[83, 718],
            polar_Mxyz=[-1, 1, 1], axial_minus_Mxyz=[1, -1, -1], root_quaternion="raw_qpos_wxyz_to_w_x_minus_y_minus_z",
            goal_frame="M_F_body_D_using_actual_qpos_root_rotation_and_world_least_aligned_axis",
            goal_frame_D_world_axis_X=[-1, 1, 1], goal_frame_D_other_world_axes=[1, -1, 1],
            normalization="reflect_raw_observation_before_policy_normalization",
            physical_state_unchanged=True, physical_action_history=True))


def _canonical_source_contract(target, source):
    """Allow only the audited physical-718/posture_rates -> canonical-LF ABI delta."""
    expected = _canonical_controller_fields("posture_rates")
    try:
        _legacy()._digest(target)
        _legacy()._digest(source)
        for contract, obs_id, action_id, fields in ((target, CANONICAL_OBSERVATION, CANONICAL_ABI, expected),
                (source, OBSERVATION, ABI, PHYSICAL_CONTROLLER_FIELDS)):
            controller = contract["environment"]["controller"]
            identity = dict(family=contract["model_abi"]["family"], observation_id=contract["observation"]["id"],
                observation_size=contract["observation"]["size"], action_id=contract["action"]["id"],
                interface=contract["action"]["interface"], action_size=contract["action"]["size"], active=contract["action"]["active_actions"])
            required = dict(family=FAMILY, observation_id=obs_id, observation_size=718,
                action_id=action_id, interface="posture_rates", action_size=26, active=3)
            controller_fields = dict(fields, action_interface="posture_rates", active_actions=3)
            if (_legacy()._digest(identity) != _legacy()._digest(required)
                    or _legacy()._digest({key: controller.get(key) for key in controller_fields}) != _legacy()._digest(controller_fields)):
                raise ValueError("Variant=2 requires known physical 718 posture_rates -> canonical LF contracts")
        added = ("canonical_input", "source_observation_version", "observation_reflection")
        if (any(key in source["environment"]["controller"] for key in added)
                or any(key.startswith("canonical") for key in source["environment"]["controller"])):
            raise ValueError("Variant=2 source must be noncanonical")
        comparable = deepcopy(target)
        comparable["observation"]["id"], comparable["action"]["id"] = OBSERVATION, ABI
        controller = comparable["environment"]["controller"]
        controller.update(PHYSICAL_CONTROLLER_FIELDS)
        for key in added:
            del controller[key]
        if _legacy()._digest(comparable) != _legacy()._digest(source):
            raise ValueError("Variant=2 permits only the exact canonical ABI field allowlist; physical contracts differ")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Malformed canonical initialization contracts") from error
    return deepcopy(source)


def _reward_source_contract(target, source):
    """Same canonical frame and physics: only the exact V1 -> progress_v2 reward delta."""
    legacy, api = _legacy(), _goals()
    expected_fields = dict(_canonical_controller_fields("posture_rates"), action_interface="posture_rates", active_actions=3)
    try:
        for contract, profile in ((source, "v1"), (target, "progress_v2")):
            legacy._digest(contract)
            identity = dict(family=contract["model_abi"]["family"], observation_id=contract["observation"]["id"],
                observation_size=contract["observation"]["size"], action_id=contract["action"]["id"],
                interface=contract["action"]["interface"], action_size=contract["action"]["size"], active=contract["action"]["active_actions"])
            required = dict(family=FAMILY, observation_id=CANONICAL_OBSERVATION, observation_size=718,
                action_id=CANONICAL_ABI, interface="posture_rates", action_size=26, active=3)
            controller = contract["environment"]["controller"]
            if (legacy._digest(identity) != legacy._digest(required)
                    or legacy._digest({key: controller.get(key) for key in expected_fields}) != legacy._digest(expected_fields)
                    or legacy._digest(contract["environment"]["reward_spec"]) != legacy._digest(api.movement_reward_spec(profile))):
                raise ValueError("Variant=3 requires exact canonical 718 posture_rates V1 -> progress_v2 reward contracts")
        comparable = deepcopy(target)
        comparable["environment"]["reward_spec"] = api.movement_reward_spec("v1")
        if legacy._digest(comparable) != legacy._digest(source):
            raise ValueError("Variant=3 permits only the exact reward_spec change; physical/controller/timing contracts differ")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Malformed reward initialization contracts") from error
    return deepcopy(source)


def _catalog(c):
    if "movement_goal_catalog" not in c:
        return None
    raw = c["movement_goal_catalog"]
    if not isinstance(raw, list) or not 1 <= len(raw) <= 16:
        raise ValueError("movement_goal_catalog requires 1..16 explicit goals")
    api = _goals()
    goals = [api.validate_goal(goal) for goal in raw]
    return list({api.goal_id(goal): goal for goal in goals}.values())


def _spec(c, bank):
    canonical = _canonical(c)
    progress = _progress_reward(c)
    legacy, api = _legacy(), _goals()
    if PERTURBATION != api.PERTURBATION:
        raise ValueError("Movement perturbation source protocol drift")
    raw = c.get("movement_goals")
    if not isinstance(raw, list) or len(raw) not in (1, c["nworld"]):
        raise ValueError("movement_goals requires one goal or one explicit goal per world")
    goals = [api.validate_goal(goal) for goal in raw]
    catalog = _catalog(c)
    coverage = goals if catalog is None else catalog
    if not {api.goal_id(goal) for goal in goals} <= {api.goal_id(goal) for goal in coverage}:
        raise ValueError("Actual movement_goals must be a subset of movement_goal_catalog")
    interface = c.get("movement_action", "motor_rates")
    if interface not in ("motor_rates", "posture_goals", "posture_rates"):
        raise ValueError("Unknown movement_action")
    positive = deepcopy(POSITIVE_CONTROLLER)
    if interface == "posture_rates":
        positive = dict(id="movement_preparation_posture_rates_feedback_v1", revision=1,
            branch="posture_rates_feedback", scope="independent_feasibility_comparator_only_unqualified_until_integrated",
            source="cold_source_FK", goal_policy="scripts.long_stage2_worker._world_goal_policy",
            lateral_clip_m=POSITIVE_CONTROLLER["lateral_clip_m"], unload_clearance_m=POSITIVE_CONTROLLER["unload_clearance_m"],
            lateral_target=POSITIVE_CONTROLLER["lateral_target"], support_target=POSITIVE_CONTROLLER["support_target"],
            clearance_target=POSITIVE_CONTROLLER["clearance_target"],
            goal_rate_scales_per_s=[.025, -.5, .01], rate_horizon_s=.2,
            feedback=deepcopy(legacy.POSITIVE_CONTROL_POLICY),
            direction_gate=False, trajectory_labels=False, teacher_targets=False)
    if canonical:
        positive["action_reflection"] = dict(frame=CANONICAL_FRAME, apply_when="physical_State.moving_eq_3",
            physical_to_actor=_canonical_controller_fields(interface)["actor_to_world"], applications=1)
    if type(c.get("perturb", False)) is not bool:
        raise ValueError("Movement perturb must be boolean")
    perturbation = dict(PERTURBATION, enabled=c.get("perturb", False))
    control_sources = _control_sources()
    constraints_sha = _expected_constraints_sha256(bank, perturbation, control_sources)
    sources = [start for start in bank["starts"] if c["operation"] != "train" or start["split"] == "train"]
    if not sources:
        raise ValueError("Movement requires source starts for the requested split")
    contexts = catalog if catalog is not None else goals*c["nworld"] if len(goals) == 1 else goals
    for world, goal in enumerate(contexts):
        layout = goal["context"].get("layout_geometry_id")
        if layout is not None and layout != bank["layout"]["geometry_id"]:
            raise ValueError("Goal context does not match actual bank geometry")
        declared = goal["context"].get("physical_constraints_sha256")
        if declared is not None and declared != constraints_sha:
            raise ValueError("Declared movement constraints differ from actual physical limits/protocol (preflight)")
        source_hash = goal["context"].get("source_contacts_sha256")
        if source_hash is not None:
            # Catalog witnesses cover heldout starts too; training resets cycle all training sources.
            starts = (bank["starts"] if catalog is not None else sources if c["operation"] == "train"
                else [sources[world//2 % len(sources)]])
            if any("contacts" not in start or source_hash != legacy._digest(start["contacts"]) for start in starts):
                raise ValueError("Declared movement source contacts differ from the actual start")
    source = {key: bank[key] for key in ("layout", "fixture_metadata", "model_xml_sha256",
                                        "physical_parameters", "controller", "starts")}
    # Qualification binds coverage; returned goals retain exact execution order.
    spec = dict(schema=QUALIFICATION_SCHEMA, goal_schema=api.SCHEMA,
        movement_goal_sha256=sorted({api.goal_id(goal) for goal in coverage}), seed=c["seed"],
        perturb=c.get("perturb", False),
        perturbation=perturbation, physical_constraints_sha256=constraints_sha,
        controller_sources_sha256=control_sources,
        action_interface=interface, observation_size=718, controller_abi=CANONICAL_ABI if canonical else ABI,
        source_geometry_sha256=legacy._digest(source), geometry_id=bank["layout"]["geometry_id"],
        goal_requirements={api.goal_id(goal): dict(objective=goal["objective"], target_foot=goal["target_foot"],
            stable_window_s=goal["stable_window_s"]) for goal in coverage},
        source_controller=deepcopy(bank["controller"]), positive_controller=positive,
        scenario_config_sha256=legacy._sha(SCENARIOS))
    if canonical:
        spec["movement_frame"] = CANONICAL_FRAME
    if progress:
        spec["movement_reward"] = "progress_v2"
    return goals, spec


def _admission(c, bank, supervisor, spec):
    legacy = _legacy()
    producer = legacy._producer(supervisor, c["bank_job"], ("gpu_validate",),
        ("validated-bank.json", "qualification.json"))
    qualification = legacy._read(Path(producer["output"]) / "qualification.json")
    if (producer["config"].get("operation") != "validate" or not producer["config"].get("movement_goals")
            or bank.get("goal_qualification") != qualification or qualification.get("binding") != spec
            or _spec(producer["config"], bank)[1] != spec
            or qualification.get("training_gate") is not True):
        raise ValueError("Require sealed CURRENT movement goal/seed/source/controller qualification, not pose IK or legacy scope")
    _qualification(spec, bank, qualification["trials"], qualification["controller"], require_gate=True)
    return qualification


def _checkpoint(c, supervisor, spec):
    canonical = _canonical(c)
    progress = _progress_reward(c)
    if spec["controller_abi"] != (CANONICAL_ABI if canonical else ABI):
        raise ValueError("Checkpoint frame must match the explicit movement frame")
    legacy = _legacy()
    frozen = legacy._checkpoint(c, supervisor)
    job = supervisor.get(c["checkpoint_job"])
    path = Path(job["output"]) / c["checkpoint"]
    manifest = legacy._read(path / "manifest.json")
    contract, cfg = manifest.get("contracts", {}), manifest.get("config", {})
    obs, action = contract.get("observation", {}), contract.get("action", {})
    initialization = c.get("variant", 0) == 2
    reward_initialization = c.get("variant", 0) == 3
    if initialization and (c.get("operation") != "train" or not canonical or progress or spec["action_interface"] != "posture_rates"):
        raise ValueError("Variant=2 requires explicit canonical LF posture_rates training initialization")
    if reward_initialization and (c.get("operation") != "train" or not progress or spec.get("movement_reward") != "progress_v2"):
        raise ValueError("Variant=3 requires explicit canonical progress_v2 posture_rates training initialization")
    expected_abi = ABI if initialization else spec["controller_abi"]
    expected_obs = CANONICAL_OBSERVATION if expected_abi == CANONICAL_ABI else OBSERVATION
    if (contract.get("model_abi", {}).get("family") != FAMILY or obs.get("size") != 718
            or obs.get("id") != expected_obs or action.get("id") != expected_abi
            or obs.get("goal_schema") != spec["goal_schema"]
            or obs.get("scenario_config_sha256") != spec["scenario_config_sha256"]
            or action.get("interface") != spec["action_interface"] or action.get("size") != 26
            or action.get("active_actions") != (26 if spec["action_interface"] == "motor_rates" else 3)
            or cfg.get("mode") != "scratch" or cfg.get("active_actions") != action["active_actions"]
            or manifest.get("curriculum", {}).get("teacher_free") is not True):
        raise ValueError("Require an exact new 718-feature teacher-free checkpoint; no 671/715 reinterpretation")
    if initialization:
        projected = deepcopy(contract)
        projected["observation"]["id"], projected["action"]["id"] = CANONICAL_OBSERVATION, CANONICAL_ABI
        projected["environment"]["controller"].update(_canonical_controller_fields("posture_rates"))
        _canonical_source_contract(projected, contract)
    elif expected_abi == CANONICAL_ABI:
        controller = contract.get("environment", {}).get("controller", {})
        fields = _canonical_controller_fields(spec["action_interface"])
        if legacy._digest({key: controller.get(key) for key in fields}) != legacy._digest(fields):
            raise ValueError("Canonical checkpoint controller/reflection contract mismatch")
    elif contract.get("environment", {}).get("controller", {}).get("canonical_input") is not None:
        raise ValueError("Physical checkpoint cannot declare canonical input")
    expected_reward = "v1" if reward_initialization else spec.get("movement_reward", "v1")
    if legacy._digest(contract.get("environment", {}).get("reward_spec")) != legacy._digest(_goals().movement_reward_spec(expected_reward)):
        raise ValueError("Checkpoint requires the exact declared movement reward profile")
    if reward_initialization:
        projected = deepcopy(contract)
        projected["environment"]["reward_spec"] = _goals().movement_reward_spec("progress_v2")
        _reward_source_contract(projected, contract)
    if cfg not in (_ppo_profile(action["active_actions"]), _ppo_profile(action["active_actions"], exploration=True)):
        raise ValueError("Require an exact known movement PPO baseline/exploration profile")
    return path, frozen, manifest


def binding(env, spec):
    canonical = spec.get("movement_frame") == CANONICAL_FRAME
    controller = env.contracts["controller"]
    if (env.observation_size != 718 or env.contracts["abi"] != spec["controller_abi"]
            or env.contracts["observation_version"] != (CANONICAL_OBSERVATION if canonical else OBSERVATION)
            or controller.get("id") != spec["controller_abi"]
            or (not canonical and controller.get("canonical_input") is not None)
            or env.active_actions != (26 if spec["action_interface"] == "motor_rates" else 3)
            or env.identity["model_xml_sha256"] != env.bank["model_xml_sha256"]):
        raise ValueError("Movement environment/controller/718 ABI mismatch")
    if canonical:
        fields = _canonical_controller_fields(spec["action_interface"])
        if _legacy()._digest({key: controller.get(key) for key in fields}) != _legacy()._digest(fields):
            raise ValueError("Canonical environment controller/reflection contract mismatch")
    reward = env.contracts.get("reward_spec", env.reward_spec)
    if _legacy()._digest(reward) != _legacy()._digest(_goals().movement_reward_spec(spec.get("movement_reward", "v1"))):
        raise ValueError("Movement environment reward profile mismatch")
    return dict(model_abi=dict(family=FAMILY, nq=32, nv=31, nu=25,
            physical_parameters=env.bank["physical_parameters"]),
        observation=dict(id=env.contracts["observation_version"], size=718,
            layout=env.contracts["observation_layout"], goal_schema=spec["goal_schema"],
            scenario_config_sha256=spec["scenario_config_sha256"]),
        action=dict(id=env.contracts["abi"], interface=spec["action_interface"], size=26, active_actions=env.active_actions), profile="baseline",
        environment=dict(controller=deepcopy(env.contracts["controller"]),
            layout_family_contract_sha256=_legacy()._digest(_legacy()._curriculum().contract()),
              bank_controller=deepcopy(env.bank["controller"]), reward_spec=deepcopy(reward),
             quality_measurements=deepcopy(_goals().QUALITY_MEASUREMENTS),
            gpu_option_overrides=env.identity["gpu_option_overrides"], original_physical_limits=True,
            horizon_s=10., inner_period_s=.02, policy_period_s=.2,
            episode_geometry_binding="strict_V2_factory_plus_goal_qualification_history"))


def _physical_positive(b, env, initial):
    """Independent geometry/feedback proposal, never a teacher or feasibility certificate."""
    xp, a = b.jp, env.goal_arrays
    feedback = POSITIVE_CONTROLLER["feedback"]
    indices = initial.stance.start_index
    cold = env._bank_qpos[indices]
    rotation = b.rotation(cold[:, 3:7], xp)
    side = a["next_limb_codes"] % 2
    hip_offset = xp.stack((xp.where(side == 0, -.1275, .1275),
                           xp.zeros(env.nworld), xp.full((env.nworld,), -.049)), axis=1)
    hip = cold[:, :3] + (rotation @ hip_offset[..., None])[..., 0]
    lateral = xp.clip(a["target_positions_m"][:, 0] - xp.where(a["kind_codes"] == 1,
        cold[:, 0], hip[:, 0]), -POSITIVE_CONTROLLER["lateral_clip_m"], POSITIVE_CONTROLLER["lateral_clip_m"])
    unload = a["objective_codes"] == _goals().OBJECTIVES.index("unload")
    fraction = xp.where(a["objective_codes"] >= 2, 1., a["desired_force_ratios"])
    clearance = xp.where(unload, POSITIVE_CONTROLLER["unload_clearance_m"], 0.)
    if env.action_interface == "posture_rates":
        return _legacy()._world_goal_policy(b, env, xp.stack((lateral, fraction, clearance), axis=1))
    target_x = cold[:, 0] + lateral
    def policy(state):
        m = state.stance.metrics
        rate = xp.max(xp.abs(state.rate), axis=1)
        ready = m["three_support_ready"] & xp.isfinite(rate) & (rate <= feedback["reference_rate_max_abs_rad_s"])
        error_x = xp.abs(state.data.qpos[:, 0]-target_x)
        shifted = xp.isfinite(error_x) & (error_x <= feedback["root_x_error_max_m"])
        gated_fraction = xp.where(ready & shifted, fraction, state.support_fraction)
        applied, endpoint = (m[name] for name in feedback["target_force_epochs"])
        clear = (ready & xp.isfinite(applied) & xp.isfinite(endpoint)
            & (xp.maximum(applied, endpoint) <= feedback["target_force_max_N"]))
        gated_clearance = xp.where(clear, clearance, m["clearance_command_m"])
        if env.action_interface == "posture_goals":
            return xp.concatenate((xp.stack((lateral/.1, 1.-gated_fraction, gated_clearance/.01), axis=1),
                xp.zeros((env.nworld, 23))), axis=1)
        mapped = b.mapper(cold, state.reference, lateral, gated_clearance, initial.moving-2,
            env.weight_shift_hand_points[indices], env.weight_shift_hand_normals[indices],
            env.weight_shift_foot_points[indices], env.weight_shift_foot_rotations[indices],
            env.ranges, env.motor_names, reference_tau_s=env.reference_tau_s,
            action_scale=env.weight_shift_action_scale, xp=xp)
        intent = xp.clip((state.support_fraction-gated_fraction)/(.5*.2), -.5, .5)
        return xp.concatenate((mapped.motor_requests, intent[:, None]), axis=1)
    return policy


def _positive(b, env, initial):
    physical = _physical_positive(b, env, initial)
    if env.contracts["abi"] != CANONICAL_ABI:
        return physical
    def policy(state):
        action = physical(state)
        mirrored = (b.reflect_action(action, env._canonical_motor_names, xp=b.jp)
            if env.action_interface == "motor_rates" else b.jp.concatenate((-action[:, :1], action[:, 1:]), axis=1))
        return b.jp.where((state.moving == 3)[:, None], mirrored, action)
    return policy


def row_classifier(row):
    """Preserve the new summary predicates; never call legacy .9-stability rules."""
    physical = row.get("physical_valid") is True
    success = physical and row.get("task_success") is True
    return dict(physical_valid=physical, task_success=success, success=success,
        unload_success=success and row.get("task_goal") == "unload",
        redistribution_success=success and row.get("task_goal") == "redistribution")


def strategy_record(row):
    """Select measured quality fields without inventing absent phase evidence."""
    api = _goals()
    return dict(match_signature=deepcopy(row["match_signature"]),
        physical_valid=row.get("physical_valid"), task_success=row.get("task_success"),
        phases={name: {key: values.get(key) for key in api.QUALITY_METRICS}
            for name, values in row.get("phases", {}).items()},
        totals={key: row.get("quality_totals", {}).get(key) for key in api.QUALITY_METRICS})


def _control_sources():
    return {path: _legacy()._sha(ROOT / path) for path in CONTROL_SOURCES}


def _physical_constraints_sha256(bank, gpu_options, perturbation, control_sources):
    return _legacy()._digest(dict(model_xml_sha256=bank["model_xml_sha256"],
        physical_parameters=bank["physical_parameters"], gpu_option_overrides=gpu_options,
        perturbation=perturbation, controller_sources_sha256=control_sources,
        reference_speed_max_rad_s=.5, reference_acceleration_max_rad_s2=2.,
        root_linear_speed_max_m_s=.1, root_angular_speed_max_rad_s=.5, hinge_speed_max_rad_s=1.,
        loaded_slip_max_m_s=.01, stance_normal_min_N_strict=5.,
        quality_measurements=_goals().QUALITY_MEASUREMENTS,
        horizon_s=10., native_period_s=.002, decimation=10, inner_period_s=.02, policy_period_s=.2))


def _expected_constraints_sha256(bank, perturbation, control_sources):
    """Pure native-collision preflight; never compile XML or trust claimed options."""
    xml = bank["fixture_metadata"]["mjcf_xml"]
    if hashlib.sha256(xml.encode()).hexdigest() != bank["model_xml_sha256"]:
        raise ValueError("Movement preflight XML identity mismatch")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as error:
        raise ValueError("Unsupported movement physical-constraints preflight XML/options") from error
    options = root.findall("option")
    # Only the current self-contained, flag-free MJCF subset has pure option semantics.
    if (root.tag != "mujoco" or "<!DOCTYPE" in xml or len(options) > 1
            or len(list(root.iter("option"))) != len(options)
            or any(node.tag in ("include", "attach", "model", "extension", "plugin", "flag")
                or "}" in node.tag for node in root.iter())):
        raise ValueError("Unsupported movement physical-constraints preflight XML/options")
    option = options[0] if options else ET.Element("option")
    if (list(option) or set(option.attrib) - {"timestep", "gravity", "integrator", "iterations",
            "tolerance", "cone", "ccd_tolerance"}
            or option.get("cone", "pyramidal") != "pyramidal"):
        raise ValueError("Unsupported movement physical-constraints preflight XML/options")
    try:
        tolerance = float(option.get("ccd_tolerance", "1e-6"))
        timestep = float(option.get("timestep", ".002"))
    except ValueError as error:
        raise ValueError("Unsupported movement physical-constraints preflight XML/options") from error
    if not np.isfinite(tolerance) or tolerance <= 0 or timestep != .002:
        raise ValueError("Unsupported movement physical-constraints preflight XML/options")
    # Stance selects native collision: neither the tolerance nor disableflags is overridden.
    gpu_options = dict(collision_mode="native", ccd_tolerance=tolerance, disableflags=0,
        native_ccd_tolerance=tolerance, native_disableflags=0)
    return _physical_constraints_sha256(bank, gpu_options, perturbation, control_sources)


def _constraints_sha256(env):
    if env.contracts["perturbation"]["enabled"] != env.perturb:
        raise ValueError("Movement perturbation identity differs from actual protocol")
    constraints_sha = _physical_constraints_sha256(env.bank, env.identity["gpu_option_overrides"],
        env.contracts["perturbation"], _control_sources())
    for goal in env.movement_goals:
        declared = goal["context"].get("physical_constraints_sha256")
        if declared is not None and declared != constraints_sha:
            raise ValueError("Declared movement constraints differ from actual physical limits")
    return constraints_sha


def _trials(b, env, c, budget, output, policies, *, batch=None):
    legacy = _legacy()
    constraints_sha = _constraints_sha256(env)
    initial = legacy._initial(b, env, c["seed"])
    common = {name: np.asarray(getattr(initial.data, name)) for name in ("qpos", "qvel", "ctrl", "eq_active")}
    common.update(stamina=np.asarray(initial.stamina), start_index=np.asarray(initial.stance.start_index),
        ticks=np.asarray(initial.ticks), source_preparation_valid=np.asarray(env.prep_valid)[np.asarray(initial.stance.start_index)]
            & ~np.asarray(initial.done) & ~np.asarray(initial.operational_abort),
        start_ids=[env.starts[int(i)]["id"] for i in np.asarray(initial.stance.start_index)])
    for world, goal in enumerate(env.movement_goals):
        source_hash = goal["context"].get("source_contacts_sha256")
        start = env.starts[int(common["start_index"][world])]
        if source_hash is not None and ("contacts" not in start or source_hash != legacy._digest(start["contacts"])):
            raise ValueError("Declared movement source contacts differ from the actual start")
    hashes, leaves = [], [np.asarray(leaf) for leaf in b.jax.tree.leaves(initial)]
    base_sha = legacy.core._initial_state_sha256(common)
    for world in range(env.nworld):
        digest = hashlib.sha256(base_sha.encode())
        for value in leaves:
            value = value[world] if value.ndim and value.shape[0] == env.nworld else value
            if value.dtype.hasobject:
                raise ValueError("Full initial-state hashing refuses object arrays")
            digest.update(json.dumps([str(value.dtype), list(value.shape)]).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        hashes.append(digest.hexdigest())
    policies = dict(zero=lambda state: b.jp.zeros((env.nworld, 26)), positive=_positive(b, env, initial), **policies)
    trials = {}
    for arm, policy in policies.items():
        label = arm if batch is None else f"batch-{batch:02d}-{arm}"
        rows, trace, status = legacy.core.evaluate(env, initial, policy, budget, output, label,
            backend=b, row_classifier=row_classifier)
        if len(rows) != env.nworld:
            raise ValueError("Every world must retain its actual result, including failures")
        for world, row in enumerate(rows):
            goal = env.movement_goals[world]
            if (row.get("movement_goal_sha256") != env.movement_goal_ids[world]
                    or row.get("start_id") != common["start_ids"][world]
                    or row.get("target_foot") != legacy.FEET[0 if goal["target_foot"] == "LF" else 1]
                    or row.get("task_goal") != goal["objective"]):
                raise ValueError("Evaluator changed exact per-world goal/source binding")
            row.update(row_classifier(row))
            if batch is not None:
                row.update(batch=batch, batch_world=world)
            row.update(world=world if batch is None else batch*env.nworld+world,
                arm=arm, seed=c["seed"], start_state_sha256=hashes[world],
                geometry_id=env.bank["layout"]["geometry_id"], scenario=goal["scenario"],
                source_preparation_valid=bool(common["source_preparation_valid"][world]),
                match_signature=dict(start_state_sha256=hashes[world], movement_goal_sha256=env.movement_goal_ids[world],
                    layout_geometry_id=env.bank["layout"]["geometry_id"], physical_constraints_sha256=constraints_sha))
        trials[arm] = dict(metrics=rows, status=status)
        legacy.core._save_traces(output, {label+"_"+key: value for key, value in (trace or {}).items()},
            append=arm != "zero" or batch is not None and batch > 0)
        if status["cooperative_headroom_stop"]:
            break
    return trials


def _environment(b, c, bank, goals, spec, qualification):
    owner = b.CanonicalEnv if spec.get("movement_frame") == CANONICAL_FRAME else b.Env
    env = owner(c["nworld"], bank, goals=goals, action_interface=spec["action_interface"], split="all",
        fixture=c["fixture"], horizon_s=10., seed=c["seed"], perturb=c.get("perturb", False),
        decimation=10, factory=partial(b.fixture, bank), reward_scale=.02, reward_profile=c.get("movement_reward", "v1"),
        train_only=c["operation"] == "train")
    if _constraints_sha256(env) != spec["physical_constraints_sha256"]:
        raise ValueError("Movement physical constraints/protocol identity differs from preflight")
    env.validate_preparation()
    contract = binding(env, spec)
    if qualification is not None and qualification["controller"] != contract["environment"]["controller"]:
        raise ValueError("Qualified physical controller changed")
    return env, contract


def _catalog_trials(b, c, bank, batches, spec, qualification, checkpoint, budget, output):
    """Serial fresh owners: goal arrays and compiled methods never change in place."""
    legacy = _legacy()
    trials, preparations, contract = {}, [], None
    learner = cfg = None
    stopped = False
    for batch, goals in enumerate(batches):
        budget.check()
        env, current = _environment(b, c, bank, goals, spec, qualification)
        try:
            if contract is None:
                contract = deepcopy(current)
                with (output / "model.xml").open("x") as stream:
                    stream.write(env.identity["xml"])
                if checkpoint is not None:
                    learner, cfg, manifest = b.g.load_checkpoint(checkpoint[0], expected_contracts=contract)
                    if int(learner.bc_attempts) or cfg.mode != "scratch" or cfg.active_actions != env.active_actions:
                        raise ValueError("Frozen policy must be exact and teacher-free")
                    if _exposed_geometry(manifest, bank):
                        raise ValueError("Heldout geometry was exposed during training")
            elif current != contract:
                raise ValueError("Movement catalog batch contract changed")
            name = f"batch-{batch:02d}-preparation.json"
            legacy._write(output / name, dict(report=env.prep_report, contracts=env.contracts, goal_binding=spec,
                movement_goals=goals, batch=batch))
            policies = {} if c["operation"] == "validate" else {"ppo": lambda state: b.g.infer(learner, state.obs, config=cfg)}
            measured = _trials(b, env, c, budget, output, policies, batch=batch)
            trial_name = f"batch-{batch:02d}-trials.json"
            legacy._write(output / trial_name, measured)
            preparations.append(dict(batch=batch, preparation=name, trials=trial_name))
            for arm, trial in measured.items():
                total = trials.setdefault(arm, dict(metrics=[], batch_statuses=[]))
                total["metrics"].extend(trial["metrics"])
                total["batch_statuses"].append(dict(batch=batch, **trial["status"]))
            stopped = any(trial["status"]["cooperative_headroom_stop"] for trial in measured.values())
        finally:
            del env
            b.jax.clear_caches()
            gc.collect()
        if stopped:
            break
    for trial in trials.values():
        statuses = trial["batch_statuses"]
        full = len(statuses) == len(batches) and all(status.get("horizon_executed") is True for status in statuses)
        trial["status"] = dict(complete=True, status="COOPERATIVE_STOP" if stopped else "HORIZON" if full else "PHYSICAL_TERMINAL",
            horizon_executed=full, cooperative_headroom_stop=stopped, planned_batches=len(batches),
            executed_batches=len(statuses), completed_batches=sum(status.get("horizon_executed") is True for status in statuses),
            expected_rows=len(batches)*c["nworld"], recorded_rows=len(trial["metrics"]),
            policy_decisions=sum(status["policy_decisions"] for status in statuses))
    legacy._write(output / "preparation.json", dict(contracts=contract, goal_binding=spec,
        planned_batches=len(batches), batches=preparations))
    return trials, contract


def _qualification(spec, bank, trials, controller, require_gate=False):
    """All source/goal pairs, including heldout poses, must have actual witnesses."""
    witnesses = {}
    for arm in ("zero", "positive"):
        for row in trials.get(arm, {}).get("metrics", []):
            key = (row["start_id"], row["movement_goal_sha256"])
            witnesses.setdefault(key, {}).setdefault(arm, []).append(row)
    evidence = []
    for start in bank["starts"]:
        for goal_sha in dict.fromkeys(spec["movement_goal_sha256"]):
            requirement = spec["goal_requirements"][goal_sha]
            pair = witnesses.get((start["id"], goal_sha), {})
            zero, positive = pair.get("zero", []), pair.get("positive", [])
            zero_hold = bool(zero) and all(row_classifier(row)["physical_valid"]
                and row.get("source_preparation_valid") is True and row.get("bad_contact_s") == 0
                and row.get("readiness_s", -1) >= .5 and row.get("torque_measurement_valid") is True
                and all(len(row.get("foot_load_"+epoch+"_min_N", [])) == 2
                    and all(np.isfinite(v) and v > 5 for v in row["foot_load_"+epoch+"_min_N"])
                     for epoch in ("applied", "endpoint")) for row in zero)
            controlled_source = bool(positive) and all(row.get("source_preparation_valid") is True
                and row_classifier(row)["physical_valid"] and row.get("torque_measurement_valid") is True
                and row.get("four_support_source_window_max_s", 0.) >= .5-1e-6 for row in positive)
            source = zero_hold or controlled_source
            matched = bool(zero and positive) and len(zero) == len(positive) and all(
                z["start_state_sha256"] == p["start_state_sha256"] and z["world"] == p["world"]
                and z.get("match_signature") == p.get("match_signature")
                and z.get("match_signature", {}).get("movement_goal_sha256") == goal_sha
                and z.get("match_signature", {}).get("start_state_sha256") == z["start_state_sha256"]
                and z.get("match_signature", {}).get("layout_geometry_id") == spec["geometry_id"]
                and z.get("match_signature", {}).get("physical_constraints_sha256") == spec["physical_constraints_sha256"]
                and z["target_foot"] == p["target_foot"] == _legacy().FEET[0 if requirement["target_foot"] == "LF" else 1]
                and z["seed"] == p["seed"] == spec["seed"] and z["geometry_id"] == p["geometry_id"] == spec["geometry_id"]
                for z, p in zip(zero, positive))
            acquired = bool(positive) and all(row_classifier(row)["task_success"]
                and row.get("task_goal") == requirement["objective"]
                and row.get("goal_ready_window_s", -1) >= requirement["stable_window_s"]-1e-6
                and row.get("required_support_fraction", 0) >= .999 for row in positive)
            nontrivial = bool(zero) and all(not row_classifier(row)["task_success"] for row in zero)
            maintenance = bool(positive) and all(row["task_goal"] in ("rest", "recovery") for row in positive)
            evidence.append(dict(start_id=start["id"], movement_goal_sha256=goal_sha, source_hold_valid=source,
                zero_whole_horizon_hold_valid=zero_hold, controlled_four_support_source_valid=controlled_source,
                matched=matched, positive_success=acquired, nontrivial=nontrivial,
                maintenance_only=maintenance and not nontrivial,
                qualified=source and matched and acquired and (nontrivial or maintenance)))
    gate = bool(evidence) and all(row["qualified"] for row in evidence) and all(
        arm in trials and trials[arm]["status"].get("horizon_executed") is True
        and not trials[arm]["status"].get("cooperative_headroom_stop", True) for arm in ("zero", "positive"))
    if (controller.get("id") != spec["controller_abi"] or controller.get("action_interface") != spec["action_interface"]
            or require_gate and not gate):
        raise ValueError("Movement qualification lacks actual matched source/goal/controller evidence")
    return dict(binding=deepcopy(spec), controller=deepcopy(controller), trials=trials,
        source_evidence=evidence, training_gate=gate, physical_qualified=gate,
        status="GOAL_QUALIFIED" if gate else "UNQUALIFIED", stage3_qualified=False,
        quality_scope="phase_and_whole_measurements_only_no_unmatched_ranking")


def _ppo_profile(active, *, exploration=False):
    if type(active) is not int or active not in (3, 26):
        raise ValueError("Movement PPO requires 3 or 26 active actions")
    return dict(mode="scratch", learning_rate=.0002, initial_std=.5 if exploration else .4 if active == 26 else .2,
        clip_ratio=.2, value_coefficient=.5, entropy_coefficient=.01 if exploration else .001,
        max_grad_norm=.5, max_kl=.02, gamma=.999, gae_lambda=.995, discount_dt=.02, residual_scale=.1,
        epochs=2, minibatches=2, actor_mean_bound=2., active_actions=active)


def _exposed_geometry(manifest, bank):
    history = manifest["curriculum"]
    exposed = set(history["trained_geometry_ids"]) | set(history.get("parameter_initialization", {}).get("source_exposed_geometry_ids", []))
    return bank["layout"]["partition"] != "train" and bank["layout"]["geometry_id"] in exposed


def _learner(b, c, contract, checkpoint):
    """Exact resume or explicit same-contract parameter initialization, never BC."""
    if (contract["action"]["id"] == CANONICAL_ABI) != _canonical(c):
        raise ValueError("Learner contract must match the explicit canonical movement frame")
    progress = _progress_reward(c)
    variant = c.get("variant", 0)
    if type(variant) is not int or variant not in (0, 1, 2, 3):
        raise ValueError("Movement learner supports only exact resume or explicit parameter initialization")
    if variant == 2 and (c.get("operation") != "train" or not _canonical(c) or progress
            or contract["action"]["interface"] != "posture_rates" or checkpoint is None):
        raise ValueError("Variant=2 requires a physical posture_rates checkpoint and explicit canonical LF target")
    if variant == 3 and (c.get("operation") != "train" or not progress or checkpoint is None):
        raise ValueError("Variant=3 requires a canonical V1 reward checkpoint and explicit progress_v2 target")
    if _legacy()._digest(contract["environment"]["reward_spec"]) != _legacy()._digest(
            _goals().movement_reward_spec(c.get("movement_reward", "v1"))):
        raise ValueError("Learner contract must match the explicit movement reward profile")
    active = contract["action"]["active_actions"]
    if (contract["observation"]["size"] != 718 or contract["model_abi"]["family"] != FAMILY
            or contract["action"]["size"] != 26):
        raise ValueError("Parameter initialization/resume requires the exact 718-feature movement ABI")
    cfg = b.g.PPOConfig(**_ppo_profile(active, exploration=variant in (1, 2, 3)))
    history = dict(teacher_free=True, stage=FAMILY, qualification_history=[], trained_geometry_ids=[], jobs=[])
    if checkpoint is None:
        return b.g.init_learner(718, seed=c["seed"], config=cfg), cfg, history
    expected_contract = (_canonical_source_contract(contract, checkpoint[2]["contracts"]) if variant == 2 else
        _reward_source_contract(contract, checkpoint[2]["contracts"]) if variant == 3 else contract)
    old, restored, manifest = b.g.load_checkpoint(checkpoint[0], expected_contracts=expected_contract)
    declared = manifest.get("config", {})
    if (manifest != checkpoint[2] or manifest.get("contracts") != expected_contract
            or declared not in (_ppo_profile(active), _ppo_profile(active, exploration=True))
            or restored != b.g.PPOConfig(**declared)
            or any(int(getattr(old, name)) for name in old._fields if name.startswith("bc_"))
            or manifest.get("curriculum", {}).get("teacher_free") is not True):
        raise ValueError("Resume/initialization requires exact authenticated teacher-free contract and known PPO profile; BC is forbidden")
    if not variant:
        return old, restored, deepcopy(manifest["curriculum"])
    fresh = b.g.init_learner(718, seed=c["seed"], config=cfg)
    params = dict(fresh.params, hidden=old.params["hidden"], actor=old.params["actor"])
    learner = fresh._replace(params=params, stats=old.stats, opt_state=b.g.optimizer(cfg).init(params))
    for name in ("hidden", "actor"):
        if not all(np.array_equal(np.asarray(a), np.asarray(v)) for a, v in zip(
                b.jax.tree.leaves(old.params[name]), b.jax.tree.leaves(learner.params[name]), strict=True)):
            raise ValueError("Parameter initialization changed actor parameters")
    if (not all(np.array_equal(np.asarray(a), np.asarray(v)) for a, v in zip(
            b.jax.tree.leaves(old.stats), b.jax.tree.leaves(learner.stats), strict=True))
            or not all(np.asarray(value).dtype.kind in "bifuc" and np.isfinite(np.asarray(value)).all()
                for value in b.jax.tree.leaves(learner))):
        raise ValueError("Nonfinite or changed parameter-initialization statistics/state")
    observations = np.linspace(-1., 1., 8*718, dtype=np.float32).reshape(8, 718)
    if variant == 2:
        observations[:, 17:19] = [1., 0.]
    elif variant == 3:
        observations[:, 17:19] = np.tile([[1., 0.], [0., 1.]], (4, 1))
    before = np.asarray(b.g.infer(old, b.jp.asarray(observations), config=restored))
    after = np.asarray(b.g.infer(learner, b.jp.asarray(observations), config=cfg))
    if (before.shape != (8, 26) or after.shape != before.shape or not np.isfinite(before).all()
            or not np.isfinite(after).all() or not np.array_equal(before, after)):
        raise ValueError("Parameter initialization changed deterministic actor means/actions")
    source_history = manifest["curriculum"]
    exposed = set(source_history["trained_geometry_ids"]) | set(
        source_history.get("parameter_initialization", {}).get("source_exposed_geometry_ids", []))
    history["parameter_initialization"] = dict(status="PARAMETER_INITIALIZATION_NOT_RESUME", qualified_resume=False,
        source=deepcopy(checkpoint[1]), source_checkpoint=str(checkpoint[0]), source_manifest_config=deepcopy(declared),
        source_curriculum_provenance=deepcopy(source_history), source_exposed_geometry_ids=sorted(exposed),
        copied=["hidden", "actor", "observation_stats"],
        reset=["critic", "log_std", "optimizer", "RNG", "all_training_and_BC_counters"],
        inherited_interactions=0, teacher_targets=False, trajectory_labels=False,
        actor_parameters_and_stats_exact=True, deterministic_actor_mean_preserved=True,
        deterministic_action_probe=dict(shape=[8, 718], bounds=[-1., 1.],
            observations_sha256=_legacy()._digest(observations.tolist()), exact_equal=True))
    if variant == 2:
        history["parameter_initialization"].update(frame_from="physical_world", frame_to=CANONICAL_FRAME,
            preservation_scope="LF_raw_full_718_observations_and_LF_actions_only_RF_uses_canonical_reflection")
        history["parameter_initialization"]["deterministic_action_probe"]["frame"] = "LF_raw_full_718"
    elif variant == 3:
        history["parameter_initialization"].update(reward_from="v1", reward_to="progress_v2",
            reward_spec_from=deepcopy(expected_contract["environment"]["reward_spec"]),
            reward_spec_to=deepcopy(contract["environment"]["reward_spec"]),
            preservation_scope="both_feet_same_canonical_718_inputs_and_actor_actions")
        history["parameter_initialization"]["deterministic_action_probe"].update(frame=CANONICAL_FRAME, feet=["LF", "RF"])
    return learner, cfg, history


def _train(b, env, c, budget, output, contract, qualification, checkpoint):
    from scripts.rest_worker import headroom, PolicyPeriod
    legacy = _legacy()
    learner, cfg, history = _learner(b, c, contract, checkpoint)
    if int(learner.bc_attempts):
        raise ValueError("BC/teacher state is forbidden")
    history["qualification_history"].append(dict(bank_job=c["bank_job"], binding=qualification["binding"],
        qualification_sha256=legacy._digest(qualification)))
    history["jobs"] = list(dict.fromkeys([*history["jobs"], budget.job["id"]]))
    state, completed, attempted, reason, last = env.reset(), 0, 0, None, 0.
    initial_transitions, initial_attempts = int(learner.environment_transitions), budget.actual["optimizer_updates"]
    rollout = PolicyPeriod(env, legacy.POLICY_PERIOD)
    kernels = b.g.training_kernels(rollout, c["horizon"], cfg)
    def save():
        name = f"checkpoint-{int(learner.rollouts):010d}"
        if not (output / name).exists():
            b.g.save_checkpoint(output / name, learner, config=cfg, contracts=contract, curriculum=history)
        return name
    import time
    with (output / "metrics.jsonl").open("x") as log:
        for cycle in range(c["updates"]):
            if not headroom(budget, 360. + 2.5*last + 60.):
                break
            amount = c["nworld"]*c["horizon"]
            legacy.core._quota_room(budget, amount)
            budget.charge("policy_decisions", amount)
            before = time.monotonic()
            next_state, proposal, metric = b.g.train(rollout, state, updates=1, horizon=c["horizon"],
                budget=budget, learner=learner, config=cfg, kernels=kernels)
            b.jax.block_until_ready(proposal)
            attempted += 1
            last = time.monotonic()-before
            finite = all(np.isfinite(np.asarray(value)).all() for value in b.jax.tree.leaves((proposal, metric))
                if np.asarray(value).dtype.kind in "bifuc")
            if not finite or not bool(metric.get("proposals_finite", False)):
                reason = "Nonfinite PPO proposal; retained last valid checkpoint"
                break
            state, learner = next_state, proposal
            completed += 1
            history["trained_geometry_ids"] = sorted(set(history["trained_geometry_ids"]) | {env.bank["layout"]["geometry_id"]})
            rows = legacy.column_metrics(env, state)
            for row in rows:
                row.update(row_classifier(row))
            log.write(json.dumps(dict(cycle=cycle, metrics={key: np.asarray(value).tolist() for key, value in metric.items()},
                goal_phase_rows=rows, physical_policy_qualification=False), allow_nan=False)+"\n")
            log.flush()
            if completed % 16 == 0:
                save()
    return dict(complete=True, status="SCIENTIFIC_FAILURE" if reason else
        "PLANNED_CYCLES_COMPLETED" if completed == c["updates"] else "COOPERATIVE_STOP",
        reason=reason, final_checkpoint=save(), completed_updates=completed, teacher_targets=False,
        imitation=False, BC_attempts=int(learner.bc_attempts), physical_policy_qualification=False,
        RL_transitions=attempted*c["nworld"]*c["horizon"],
        retained_checkpoint_RL_transitions=int(learner.environment_transitions)-initial_transitions,
        PPO_optimizer_attempts=budget.actual["optimizer_updates"]-initial_attempts,
        stage3_qualified=False, contracts=contract, actual_resources=deepcopy(budget.actual))


def run(c, budget, output, supervisor):
    """Supervised validate/train/evaluate only; no authority or halt mutation."""
    canonical = _canonical(c)
    progress = _progress_reward(c)
    operation = c.get("operation")
    if operation not in OPERATIONS:
        raise NotImplementedError("New 718 movement ABI requires dedicated Native/export/select/video adapters; never reinterpret 671")
    variant = c.get("variant", 0)
    if (c.get("mode") != OPERATIONS[operation] or type(variant) is not int
            or variant not in ((0, 1, 2, 3) if operation == "train" else (0,))
            or c.get("action_scale", 1.) != 1. or c.get("reward_variant", "rest") != "rest"):
        raise ValueError("Movement operation/mode mismatch or forbidden parameter transfer")
    budget.check()
    if type(c.get("repeats", 1)) is not int or c.get("repeats", 1) != 1:
        raise ValueError("Movement requires repeats=1; repeated trials are not implemented")
    if c.get("model_variant", "goal_relative") != "goal_relative":
        raise ValueError("Movement supports only model_variant='goal_relative'; select the new interface with movement_action")
    if operation == "train" and c.get("phase") != "anchor":
        raise NotImplementedError("Movement training expansion is not implemented; only anchor phase is supported")
    if variant == 2 and (not canonical or progress or c.get("movement_action") != "posture_rates" or c.get("checkpoint_job") is None):
        raise ValueError("Variant=2 requires a physical posture_rates checkpoint and explicit canonical LF target")
    if variant == 3 and (not progress or c.get("checkpoint_job") is None):
        raise ValueError("Variant=3 requires a canonical V1 reward checkpoint and explicit progress_v2 target")
    legacy, output = _legacy(), Path(output)
    bank = legacy.load_bank(c, supervisor, validated=operation != "validate")
    goals, spec = _spec(c, bank)
    catalog = _catalog(c)
    batches = [goals]
    if catalog is not None and operation != "train":
        batches = [[pair[world % len(pair)] for world in range(c["nworld"])]
            for offset in range(0, len(catalog), 2) for pair in [catalog[offset:offset+2]]]
        passes, limit = len(batches)*(2 if operation == "validate" else 3), 32 if operation == "validate" else 10
        if passes > limit:
            raise ValueError(f"Movement catalog requires {passes} passes; {operation} permits at most {limit}")
        legacy.core._quota_room(budget, passes*c["nworld"]*500)
    if bank["layout"]["partition"] == "test" or c.get("phase") == "test":
        raise NotImplementedError("Test rollouts require POLICY_SELECTED for the exact new ABI; new selection adapter is not implemented")
    legacy._split_guard(c, bank, supervisor)
    qualification = None if operation == "validate" else _admission(c, bank, supervisor, spec)
    checkpoint = _checkpoint(c, supervisor, spec) if c.get("checkpoint_job") is not None else None
    if operation == "evaluate" and checkpoint is None:
        raise ValueError("Frozen exact new checkpoint required")
    if operation != "train" and (c["nworld"] not in (6, 8) or c["decisions"] < 500
            or 2*len(bank["starts"]) > c["nworld"]):
        raise ValueError("Validation/evaluation requires 6/8 worlds, all source starts, and >=500 decisions")
    if operation != "train":
        assigned = {(bank["starts"][world//2 % len(bank["starts"])]["id"], _goals().goal_id(goal))
            for batch_goals in batches
            for world, goal in enumerate(batch_goals*c["nworld"] if len(batch_goals) == 1 else batch_goals)}
        required = {(start["id"], goal_sha) for start in bank["starts"] for goal_sha in spec["movement_goal_sha256"]}
        if not required <= assigned:
            raise ValueError("Single-batch validation/evaluation cannot cover the Cartesian source/goal assignments; multi-batch is unsupported")
    if operation == "train" and (c["updates"] < 1 or c["horizon"] != 64 or c["policy_lr"] != .0002):
        raise ValueError("Teacher-free training requires H64, positive cycles and LR=2e-4")
    if operation != "train" and "row_classifier" not in inspect.signature(legacy.evaluate).parameters:
        raise NotImplementedError("Main evaluator must provide row_classifier before movement integration")
    b = _device()
    if catalog is not None and operation != "train":
        trials, contract = _catalog_trials(b, c, bank, batches, spec, qualification, checkpoint, budget, output)
    else:
        env, contract = _environment(b, c, bank, goals, spec, qualification)
        legacy._write(output / "preparation.json", dict(report=env.prep_report, contracts=env.contracts, goal_binding=spec))
        with (output / "model.xml").open("x") as stream:
            stream.write(env.identity["xml"])
        if operation == "train":
            return _train(b, env, c, budget, output, contract, qualification, checkpoint)
        learner = cfg = None
        if checkpoint is not None:
            learner, cfg, manifest = b.g.load_checkpoint(checkpoint[0], expected_contracts=contract)
            if int(learner.bc_attempts) or cfg.mode != "scratch" or cfg.active_actions != env.active_actions:
                raise ValueError("Frozen policy must be exact and teacher-free")
            if _exposed_geometry(manifest, bank):
                raise ValueError("Heldout geometry was exposed during training")
        policies = {} if operation == "validate" else {"ppo": lambda state: b.g.infer(learner, state.obs, config=cfg)}
        trials = _trials(b, env, c, budget, output, policies)
    if operation == "validate":
        report = _qualification(spec, bank, trials, contract["environment"]["controller"])
        accepted = deepcopy(bank)
        for key in ("stage2_qualification", "qualification", "stage2_task_qualifications"):
            accepted.pop(key, None)
        accepted.update(goal_qualification=report, training_gate=report["training_gate"], physical_qualified=report["physical_qualified"],
            qualification_scope="goal_qualification_only_inherited_pose_flags_are_provenance_not_current_evidence")
        legacy._write(output / "validated-bank.json", accepted)
        legacy._write(output / "qualification.json", report)
    else:
        stopped = any(trial["status"]["cooperative_headroom_stop"] for trial in trials.values())
        policy_rows = trials.get("ppo", {}).get("metrics", [])
        comparisons = []
        for left, right in (("zero", "positive"), ("zero", "ppo"), ("positive", "ppo")):
            for a, other in zip(trials.get(left, {}).get("metrics", []), trials.get(right, {}).get("metrics", [])):
                comparisons.append(dict(arms=[left, right], world=a["world"],
                    **_goals().compare_strategies(strategy_record(a), strategy_record(other))))
        report = dict(complete=True, status="COOPERATIVE_STOP" if stopped else "EVALUATION_FINISHED", arms=trials, contracts=contract,
            strategy_comparisons=comparisons,
            frozen_checkpoint=checkpoint[1], stats_adaptation=False, optimizer_updates=0,
            cooperative_headroom_stop=stopped,
            physical_valid=bool(policy_rows) and not stopped and all(row_classifier(row)["physical_valid"] for row in policy_rows),
            task_success=bool(policy_rows) and not stopped and all(row_classifier(row)["task_success"] for row in policy_rows),
            goal_binding=spec, physical_policy_qualification=False, stage3_qualified=False,
            legacy_comparators=dict(available=False, fabricated_zero=False, reason="incompatible_goal_context_and_ABI"),
            quality_scope="matched_goal_source_and_phase_measurements_no_scalar_ranking")
        legacy._write(output / "evaluation.json", report)
    return dict(report, complete=True)
