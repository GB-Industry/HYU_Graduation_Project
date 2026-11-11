"""Fixed-duration, all-four-contact stance control, not a transfer or teacher.

Construction performs real GPU source preparation and belongs inside a granted
supervisor worker. Importing this module does not start physics. A pose bank is
geometry/capture admission input, never a trajectory or an imitation dataset.
The scripted controller is joint PD plus fixed authored motor feedforward, or
explicitly selected measured-posture support allocation. Planned forces only
produce motor torques; zero-rate and learned-rate policies share the controller.
"""
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np

from .gpu_env import GpuClimbingEnv, ROM_EPS
from .gpu_model import REST_FIXTURES
from .gpu_support import allocate, point_jacobians
from .rest_posture import (POSTURE2_DEFAULTS, POSTURE2_FRACTIONS, POSTURE2_GEOMETRY,
                           POSTURE2_VERSION, posture2_requests)

ABI = "boulder_gpu_stance_motor_v1"
OBSERVATION_VERSION = "boulder_gpu_stance_observation_v1"
BANK_SCHEMA = "stage1_pose_bank_v1"
REST_ABI = "resting_motor_v1"
REST_OBSERVATION_VERSION = "resting_observation_v1"
MEASURED_REST_ABI = "resting_measured_motor_v1"
MEASURED_REST_OBSERVATION_VERSION = "resting_measured_observation_v1"
MEASURED_CONTROLLER_VERSION = "resting_measured_support_feedforward_v1"
POSTURE2_ABI = "resting_posture2_motor_v1"
POSTURE2_OBSERVATION_VERSION = "resting_posture2_observation_v1"
REST_HOLD_ORDER = ("left_hand", "left_foot", "right_hand", "right_foot")
EFFORT_SCALE_FLOOR = 1e-4
LIMBS = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
PREPARATION_INTERVALS = 1250
REWARD_SPEC = dict(id="boulder_stance_reward_v2", sustained_ready_s=.5,
    stability_per_s=2., upper_effort_per_s=2., all_effort_per_s=.2,
    rom_free_half_range_fraction=.8, rom_envelope_per_s=.1,
    controlled_motion_per_s=.05, root_linear_velocity_scale_m_s=.02,
    root_angular_velocity_scale_rad_s=.05, joint_velocity_scale_rad_s=.1,
    filtered_acceleration_per_s=.02, filtered_acceleration_scale_rad_s2=2.,
    standardized_motion_cap=10., action_difference_squared_per_s=.005, work_per_J=.001,
    invalid_per_s=2., failure_base=100., failure_remaining_per_s=50.)
REST_REWARD_SPEC = dict(id="rest_v1", upper_effort_per_s=4., all_effort_per_s=1.,
    goal_rest_per_s=6., goal_progress=4., goal_height_scale_m=.1, reach_s=4.)
REST_REWARD_COMPONENTS = ("stability", "effort", "goal_rest", "goal_progress", "invalid",
                          "posture", "motion", "acceleration", "work", "action_difference", "failure",
                          "numerical_adjustment")


def _bank_document(bank):
    if isinstance(bank, (str, Path)):
        bank = json.loads(Path(bank).read_text())
    if not isinstance(bank, dict):
        raise ValueError("Require a JSON pose-bank dictionary or Path")
    try:
        return json.loads(json.dumps(bank, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("Pose bank must contain finite JSON values") from exc


def _rest_specs(bank):
    controller, reward = bank.get("controller"), bank.get("reward")
    controller_required = {"reference_velocity_scale", "action_scale"}
    controller_optional = {"feedforward_mode", "allocation_period_intervals", "nominal_feet_fraction",
                           "action_mode", *POSTURE2_DEFAULTS}
    if (not isinstance(controller, dict) or not controller_required <= controller.keys()
            or not controller.keys() <= controller_required | controller_optional
            or type(controller["reference_velocity_scale"]) not in (int, float)
            or controller["reference_velocity_scale"] not in (0, 1)
            or type(controller["action_scale"]) not in (int, float)
            or not .1 <= controller["action_scale"] <= 1.):
        raise ValueError("Resting controller requires reference_velocity_scale 0|1 and action_scale in [.1, 1]")
    period, feet_fraction = controller.get("allocation_period_intervals", 50), controller.get("nominal_feet_fraction", .8)
    if (controller.get("feedforward_mode", "fixed") not in ("fixed", "measured")
            or type(period) is not int or not 1 <= period <= 30000
            or type(feet_fraction) not in (int, float) or not math.isfinite(feet_fraction)
            or not 0. < feet_fraction < 1.):
        raise ValueError("Require fixed|measured feedforward, a 1..30000 interval period and nominal feet fraction in (0, 1)")
    if controller.get("action_mode", "motor_rates") not in ("motor_rates", "posture2"):
        raise ValueError("Require motor_rates or posture2 action_mode")
    for name, lower, upper in (("posture_height_range_m", 0., .15),
                               ("posture_elbow_range_rad", 0., .5), ("posture_reference_tau_s", .05, 5.)):
        value = controller.get(name, POSTURE2_DEFAULTS[name])
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not lower <= value <= upper or value <= 0.):
            raise ValueError("Invalid bounded posture2 parameter: " + name)
    required = {"id", "upper_scale", "all_scale", "pelvis_goal_z"}
    optional = {"reach_s", "upper_effort_per_s", "all_effort_per_s", "stability_per_s",
                 "goal_rest_per_s", "goal_progress", "goal_height_scale_m", "learning_reward_scale"}
    if (not isinstance(reward, dict) or not required <= reward.keys()
            or not reward.keys() <= required | optional or reward["id"] not in ("rest_v1", "baseline")):
        raise ValueError("Require a resting rest_v1 or baseline reward specification")
    for name, value in reward.items():
        if name != "id" and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError("Require finite real resting reward values: " + name)
    if (reward["upper_scale"] <= 0 or reward["all_scale"] <= 0 or not 0 < reward["pelvis_goal_z"] <= 3.
            or any(reward.get(k, 0.) < 0 for k in optional)
            or reward.get("goal_height_scale_m", .1) <= 0):
        raise ValueError("Require positive effort scales/goal height and nonnegative reward weights/times")
    if reward["id"] == "baseline" and reward.keys() & (optional - {"reach_s"}):
        raise ValueError("baseline retains the exact Stage1 reward coefficients")
    if not .001 <= reward.get("learning_reward_scale",1.) <= 1.:
        raise ValueError("Require a finite positive common learning-reward scale")
    spec = dict(REWARD_SPEC, reach_s=4.)
    if reward["id"] == "rest_v1":
        spec.update(REST_REWARD_SPEC)
    spec.update(reward, goal_tolerance_m=.025, effort_scale_floor=EFFORT_SCALE_FLOOR)
    return dict(controller), spec


def validate_pose_bank(bank, *, model_xml_sha256, ranges, hold_ids, affordances,
                       physical_parameters=None, gear=None, split="train", fixture=None, source_contacts=None):
    """Host-only structural/model check. Physical preparation is a separate gate.

    The exact XML hash binds all compiled physical parameters. If a bank also
    declares ``physical_parameters`` (the profile dictionary), it must match
    exactly, including non-XML fatigue parameters. Candidates are not starts.
    Resting banks additionally bind fixture/controller/reward, require Native
    admission evidence and fixed source intent, and forbid train/heldout overlap.
    Evidence flags are prerequisites, not a replacement for constructor capture
    and declared-preload checks or the subsequent real GPU preparation gate.
    """
    if split not in ("train", "heldout", "all"):
        raise ValueError("split must be train, heldout or all")
    if fixture is not None and (type(fixture) is not str or fixture not in ("high_reach", *REST_FIXTURES)):
        raise ValueError("Unknown climbing fixture")
    bank = _bank_document(bank)
    resting = fixture in REST_FIXTURES
    if resting:
        if bank.get("fixture") != fixture or tuple(hold_ids) != REST_HOLD_ORDER:
            raise ValueError("Resting bank fixture/ordered four-hold identity mismatch")
        _rest_specs(bank)
        if bank.get("physical_parameters") != physical_parameters:
            raise ValueError("Resting bank requires exact physical parameters")
        source_contacts = ({l: l.lower() for l in LIMBS} if source_contacts is None else source_contacts)
    elif bank.get("fixture") not in (None, "high_reach"):
        raise ValueError("Resting banks require an explicit matching fixture")
    if bank.get("schema") != BANK_SCHEMA or bank.get("model_xml_sha256") != model_xml_sha256:
        raise ValueError("Pose bank schema/model XML hash mismatch")
    if "physical_parameters" in bank and bank["physical_parameters"] != physical_parameters:
        raise ValueError("Pose bank physical parameters differ from the current model")
    starts = bank.get("starts")
    if not isinstance(starts, list) or not starts:
        raise ValueError("Pose bank requires admitted starts, not candidates")
    ranges, affordances = np.asarray(ranges), np.asarray(affordances)
    ids = set()
    selected = []
    for start in starts:
        if (not isinstance(start, dict) or not isinstance(start.get("id"), str) or not start["id"]
                or start["id"] in ids or start.get("split") not in ("train", "heldout")
                or not isinstance(start.get("family"), str) or not start["family"]):
            raise ValueError("Require unique start IDs, explicit split and family")
        ids.add(start["id"])
        contacts = start.get("contacts")
        if not isinstance(contacts, dict) or set(contacts) != set(LIMBS):
            raise ValueError("Every start requires exactly four original contacts")
        if resting:
            admission = start.get("admission")
            if (contacts != source_contacts or start.get("role") != "unoptimized_ppo_start"
                    or not isinstance(admission, dict) or type(admission.get("steps")) is not int
                    or admission["steps"] != 0 or any(admission.get(k) is not True for k in (
                        "geometry_feasible", "capture_admitted", "startup_admissible"))):
                raise ValueError("Resting starts require fixed source contacts and unoptimized Native admission evidence")
        for limb, name in enumerate(LIMBS):
            hold = contacts[name]
            if hold not in hold_ids or not affordances[limb, hold_ids.index(hold)]:
                raise ValueError("Start uses a non-original or ineligible contact: " + name)
        for name, size in (("qpos", 32), ("preload", 25), ("stance_feedforward", 25)):
            values = start.get(name)
            if (not isinstance(values, list) or len(values) != size
                    or any(type(v) not in (int, float) for v in values)
                    or not np.isfinite(np.asarray(values, dtype=float)).all()):
                raise ValueError(f"{start['id']}: {name} must be a finite [{size}] vector")
        q = np.asarray(start["qpos"], dtype=float)
        if (abs(np.linalg.norm(q[3:7]) - 1.) > ROM_EPS
                or np.any(q[7:] < ranges[:, 0]) or np.any(q[7:] > ranges[:, 1])):
            raise ValueError(start["id"] + ": invalid quaternion or joint ROM")
        if gear is not None and any(np.any(np.abs(start[k]) > np.asarray(gear))
                                    for k in ("preload", "stance_feedforward")):
            raise ValueError(start["id"] + ": feedforward exceeds original motor capacity")
        if split == "all" or start["split"] == split:
            selected.append(start)
    if not selected:
        raise ValueError("Pose bank has no starts in the requested split")
    if resting:
        train = {tuple(s["qpos"]) for s in starts if s["split"] == "train"}
        heldout = {tuple(s["qpos"]) for s in starts if s["split"] == "heldout"}
        if train & heldout:
            raise ValueError("Resting training and heldout poses must be disjoint")
    return bank, selected


class StanceState(NamedTuple):
    start_index: jax.Array
    key: jax.Array
    episode: jax.Array
    origin_qpos: jax.Array
    origin_pelvis: jax.Array
    origin_pelvis_rotation: jax.Array
    previous_acceleration: jax.Array
    origin_foot_yaw: jax.Array
    previous_foot_yaw: jax.Array
    perturb_sign: jax.Array
    metrics: dict


def _yaw(rotation):
    # Shoe local +Y is the toe direction; yaw is about WORLD +Z.
    return jp.arctan2(rotation[..., 1, 1], rotation[..., 0, 1])


def _rotation_distance(a, b):
    trace = jp.sum(a * b, axis=(-2, -1))
    return jp.arccos(jp.clip((trace - 1.) / 2., -1., 1.))


class GpuStanceEnv(GpuClimbingEnv):
    """Legacy six-second stance, or explicit model-bound ten-second resting task.

    Resting bank.reward selects rest_v1 (dense normalized effort and actual
    pelvis-height progress/rest) or baseline (unchanged Stage1 reward). Both
    require the same final +/-0.025 m goal region and sustained readiness.
    reach_s defaults to 4; scored_* metrics cover [reach_s, horizon_s], while
    absolute effort and efficiency qualification cover the entire task window.
    controller.feedforward_mode defaults to fixed. Measured mode holds a motor
    prior for allocation_period_intervals (default 50), with nominal feet share
    nominal_feet_fraction (default .8); no planned force is applied to physics.
    action_mode defaults to motor_rates. Explicit posture2 uses only two actor
    channels to select virtual height/elbow goals, never physical root commands.
    Construction performs source solves and device preparation; supervise it.
    """
    def __init__(self, nworld=32, bank=None, split="train", horizon_s=None, perturb=False,
                 *, seed=0, decimation=10, fixture=None, factory=None):
        if fixture is not None and (type(fixture) is not str or fixture not in ("high_reach", *REST_FIXTURES)):
            raise ValueError("Unknown climbing fixture")
        if factory is not None and (not callable(factory) or fixture != "symmetric_slope15"):
            raise ValueError("Custom factory requires the baseline symmetric_slope15 fixture")
        self.fixture, self.resting = fixture, fixture in REST_FIXTURES
        self.measured_feedforward = False
        self.posture2, self.active_actions = False, 26
        if horizon_s is None:
            horizon_s = 10. if self.resting else 6.
        if split not in ("train", "heldout", "all") or not isinstance(bank, (dict, str, Path)):
            raise ValueError("Require a pose bank and train, heldout or all split")
        if (type(nworld) is not int or not 1 <= nworld <= 4096 or type(seed) is not int
                or type(perturb) is not bool or type(horizon_s) not in (int, float)
                or not math.isfinite(horizon_s) or not .5 <= horizon_s <= 60.
                or not math.isclose(horizon_s / self.dt, round(horizon_s / self.dt), abs_tol=1e-8)):
            raise ValueError("Require bounded worlds, seed, boolean perturb and an integral native-interval horizon")
        if perturb and horizon_s < 3.:
            raise ValueError("Motor perturbation/recovery evaluation requires at least three seconds")
        self._bank_input, self.split, self.seed = bank, split, seed
        self.horizon_s, self.horizon_ticks = float(horizon_s), round(horizon_s / self.dt)
        self.perturb, self._preparing = perturb, True
        source_options = {}
        if self.resting:
            self._bank_input = _bank_document(bank)
            if self._bank_input.get("fixture") != fixture:
                raise ValueError("Resting bank fixture identity mismatch")
            self.controller_spec, self.reward_spec = _rest_specs(self._bank_input)
            self.measured_feedforward = self.controller_spec.get("feedforward_mode", "fixed") == "measured"
            self.posture2 = self.controller_spec.get("action_mode", "motor_rates") == "posture2"
            self.active_actions = 2 if self.posture2 else 26
            if (self.reward_spec["reach_s"] >= self.horizon_s or not math.isclose(
                    self.reward_spec["reach_s"]/self.dt, round(self.reward_spec["reach_s"]/self.dt), abs_tol=1e-8)):
                raise ValueError("Resting reach_s must use whole native intervals and leave a nonempty scored window")
            starts = self._bank_input.get("starts")
            if not isinstance(starts, list) or not starts or any(not isinstance(s, dict) for s in starts):
                raise ValueError("Resting bank requires starts")
            selected = [s for s in starts if split == "all" or s.get("split") == split]
            if not selected:
                raise ValueError("Pose bank has no starts in the requested split")
            source_options = dict(fixture=fixture, source_qpos=selected[0].get("qpos"))
            source = np.asarray(source_options["source_qpos"])
            if source.shape != (32,) or source.dtype.kind not in "fi" or not np.isfinite(source).all():
                raise ValueError("First selected resting source must be a finite real [32] vector")
        if factory is not None:
            source_options["factory"] = factory
        # Native source capture/checks are constructor work, never a hot-path
        # allocation or a settled-reference adoption.
        super().__init__(nworld=nworld, profile="baseline", task="stance", decimation=decimation,
                         collision_mode="native", warm_start=False, support_bank=False, **source_options)
        if (self.native.opt.timestep != self.dt or int(np.sum(self.upper_mask)) != 10
                or hashlib.sha256(self.identity["xml"].encode()).hexdigest() != self.identity["model_xml_sha256"]):
            raise ValueError("Current original physical/model/controller ABI changed")
        self._bank_qpos = jp.asarray([s["qpos"] for s in self.starts], jp.float32)
        self._bank_preload = jp.asarray([s["preload"] for s in self.starts], jp.float32)
        self._bank_feedforward = jp.asarray([s["stance_feedforward"] for s in self.starts], jp.float32)
        self._bank_contacts = jp.asarray([[self.holds.index(s["contacts"][l]) for l in LIMBS]
                                         for s in self.starts], jp.int32)
        equalities = np.zeros((len(self.starts), self.native.neq), bool)
        for index, contacts in enumerate(np.asarray(self._bank_contacts)):
            for hand in range(2):
                eq = int(self.eq_lookup[hand, contacts[hand]])
                if eq < 0:
                    raise ValueError("Authored hand contact has no original point equality")
                equalities[index, eq] = True
        self._bank_equalities = jp.asarray(equalities)
        self._blank_data = self.initial_data
        initial_indices = jp.arange(nworld) % len(self.starts)
        self.initial_data = self._blank_data.replace(qpos=self._bank_qpos[initial_indices],
            qvel=jp.zeros((nworld, 31)), eq_active=self._bank_equalities[initial_indices])
        offset = self.observation_size
        for name, size in (("stance_original_motor_reference", 25), ("stance_fixed_feedforward", 25),
                           ("stance_horizon_remaining", 1), ("stance_perturb_active", 1)):
            self.observation_layout[name] = [offset, offset + size]
            offset += size
        self.observation_size = offset
        if self.resting:
            self.observation_layout["resting_goal_context"] = [offset, offset + 3]
            self.observation_size += 3
            if self.observation_size != 459 or tuple(self.holds) != REST_HOLD_ORDER:
                raise ValueError("Resting four-hold observation ABI changed (404 + 52 + 3)")
            self.motor_names = [self.native.joint(int(j)).name for j in self.native.actuator_trnid[:, 0]]
            self.leg_mask = jp.asarray([any(k in name for k in ("hip", "knee", "ankle")) for name in self.motor_names])
            self.waist_mask = jp.asarray([name.startswith("waist") for name in self.motor_names])
            if int(jp.sum(self.leg_mask)) != 12 or int(jp.sum(self.waist_mask)) != 3:
                raise ValueError("Resting leg/waist motor ordering changed")
            if self.posture2:
                self.posture_hand_points = jp.asarray(self._posture_frames["hands"], jp.float32)
                self.posture_foot_points = jp.asarray(self._posture_frames["feet"], jp.float32)
                self.posture_foot_rotations = jp.asarray(self._posture_frames["rotations"], jp.float32)
            if self.measured_feedforward:
                self.body_mass = jp.asarray(self.native.body_mass, jp.float32)
                self.body_root_ids = jp.asarray(self.native.body_rootid)
                self.mass = float(self.native.body_subtreemass[self.root_body])
                self.observation_layout["stance_cached_feedforward"] = self.observation_layout.pop("stance_fixed_feedforward")
        self._prepared = None
        self._prepare_starts()
        self._preparing = False
        self.bank_sha256 = hashlib.sha256(json.dumps(self.bank, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        self.contracts.update(abi=ABI, task="stance", observation_version=OBSERVATION_VERSION,
            observation_size=self.observation_size, observation_layout=self.observation_layout,
            profile="baseline", physical_parameters=self.identity["profile"], bank_schema=BANK_SCHEMA,
            split=split, pose_bank_sha256=self.bank_sha256, start_ids=[s["id"] for s in self.starts], horizon_s=self.horizon_s,
            terminal="fixed_horizon_or_physical_failure_never_early_stance_or_transfer_success",
            controller="all_25_free_bounded_reference_rates_joint_PD_plus_fixed_per_start_motor_feedforward",
            teacher=False, imitation=False, candidates_used=False,
            action_channel_25="ignored_and_zero_in_control_history_and_observation",
            source="per_start_real_GPU_preparation_original_reference_retained_fresh_task_clocks",
            GPU_source_preparation_intervals=math.ceil(len(self.starts) / nworld)*nworld*PREPARATION_INTERVALS,
            preparation_intervals_per_start=PREPARATION_INTERVALS,
            effort_reward="valid_both_epochs_and_0.5s_ready_only_2_upper_plus_0.2_all_squared_normalized_torque",
            reward_spec=dict(REWARD_SPEC),
            metric_sampling="every_active_native_interval_applied_and_endpoint_not_decision_endpoints",
            metric_support_order=["LEFT_FOOT", "RIGHT_FOOT", "LEFT_HAND", "RIGHT_HAND"],
            motor_order=[self.native.joint(int(j)).name for j in self.native.actuator_trnid[:, 0]],
            stance_failure_codes={"13": "invalid_fixed_stance_or_nonfinite_torque", "14": "unready_at_horizon"},
            perturbation=dict(enabled=perturb, kind="motor_only_waist_pulse", start_s=2., end_s=2.1,
                              capacity_fraction=.05, recovery_ready_s=.5),
            reset_sampling="independent_per_world_PRNG_streams_only_reset_worlds_advance",
            diversity=dict(poses=len({tuple(s["qpos"]) for s in self.starts}),
                           contacts=len({tuple(s["contacts"][l] for l in LIMBS) for s in self.starts})))
        self.identity.update(stance_abi=ABI, stance_observation_version=OBSERVATION_VERSION,
            pose_bank_schema=BANK_SCHEMA, task="stance", teacher=False,
            stance_reward_version=REWARD_SPEC["id"],
            pose_bank_sha256=self.bank_sha256,
            stance_starts=[{k: s[k] for k in ("id", "split", "family", "contacts")} for s in self.starts],
            source_preload_scope="authored_per_start_fixed_motor_torques_no_runtime_source_allocation")
        if self.resting:
            self.contracts.update(abi=REST_ABI, observation_version=REST_OBSERVATION_VERSION,
                fixture=fixture, controller_spec=self.controller_spec, reward_spec=self.reward_spec,
                diversity_policy="fixed_contacts_pose_split", goal_context_order=["pelvis_goal_z_m",
                    "pelvis_goal_error_m", "reach_remaining_s"],
                terminal="fixed_horizon_final_goal_region_and_0.5s_ready_or_physical_failure",
                effort_reward=("both_epochs_valid_every_interval_fixed_scale_normalized" if
                    self.reward_spec["id"] == "rest_v1" else self.contracts["effort_reward"]),
                source="per_start_Native_capture_and_declared_preload_check_then_real_GPU_preparation",
                source_admission=self.source_admission,
                source_admission_solve_count_scope="explicit_preload_forwards_only_excludes_capture_queries",
                scored_window_s=[self.reward_spec["reach_s"], self.horizon_s],
                efficiency_window="entire_task_horizon_99.9pct_valid_90pct_stable",
                posture_joint_order=["left", "right"], hip_angle_order=["pitch", "roll", "yaw"],
                foot_pose="world_shoe_geom_pose_surface_yaw_about_support_normal_zero_forward",
                stance_failure_codes={"13": "invalid_fixed_stance_or_nonfinite_torque",
                                      "14": "unready_or_outside_goal_at_horizon"})
            self.identity.update(stance_abi=REST_ABI, stance_observation_version=REST_OBSERVATION_VERSION,
                fixture=fixture, stance_reward_version=self.reward_spec["id"],
                controller_spec=self.controller_spec, reward_spec=self.reward_spec)
            if self.measured_feedforward:
                descriptor = dict(id=MEASURED_CONTROLLER_VERSION, feedforward_mode="measured",
                    allocation_period_intervals=self.controller_spec.get("allocation_period_intervals", 50),
                    nominal_feet_fraction=self.controller_spec.get("nominal_feet_fraction", .8),
                    support_order=["LEFT_FOOT", "RIGHT_FOOT", "LEFT_HAND", "RIGHT_HAND"],
                    support_points="actual_admissible_source_foot_means_and_current_hand_sites",
                    solver="gpu_support_float64_Dykstra_max2000_iterations_float32_motor_torques",
                    execution="conditional_per_world_lax_map_disabled_worlds_never_call_allocator",
                    preparation="fixed_preload_blend_first_100_intervals_then_measured_refresh",
                    reset="bank_FF_cache_seed_then_recompute_first_active_task_interval",
                    application="derived_motor_feedforward_only_no_planned_force_or_root_wrench_injection",
                    observation="current_unperturbed_cached_motor_feedforward_over_gear_in_existing_25_slots",
                    decomposition_feedforward="motor_fixed_feedforward_Nm_actual_sample_held_prior_plus_declared_pulse")
                self.contracts.update(abi=MEASURED_REST_ABI, observation_version=MEASURED_REST_OBSERVATION_VERSION,
                    controller="all_25_free_bounded_reference_rates_PD_plus_cadenced_measured_posture_motor_feedforward",
                    measured_controller=descriptor)
                self.identity.update(stance_abi=MEASURED_REST_ABI,
                    stance_observation_version=MEASURED_REST_OBSERVATION_VERSION, measured_controller=descriptor,
                    source_preload_scope="authored_preload_then_cadenced_current_posture_motor_feedforward_no_trajectory")
            if self.posture2:
                descriptor = dict(id=POSTURE2_VERSION, action_mode="posture2", active_actions=2,
                    parameters={k: self.controller_spec.get(k, v) for k, v in POSTURE2_DEFAULTS.items()},
                    geometry=dict(POSTURE2_GEOMETRY), fractions=[*POSTURE2_FRACTIONS, 0.],
                    height_bounds="clip(initial_z+height_range*a0,goal_z-0.005,initial_z+0.02)",
                    elbow_bounds_rad=[.15, .75], root="virtual_only_initial_x_and_yaw_fixed_waist_counteryaw",
                    contacts="cold_initial_bank_pose_FK_hand_and_foot_END_points_and_shoe_rotations_no_added_compression",
                    line_search="whole_height_elbow_goal_from_initial_coordinates_fraction0_exact_bank_reference_no_joint_clipping",
                    rates="clip(2*(target_reference-current_reference)/tau/action_scale,-1,1)_then_original_integrator",
                    nonfinite="invalid_active_policy_channels_follow_base_failure1_unused24_ignored",
                    zero_action="exact_zero_motor_requests_hold_current_reference",
                    preparation="always_zero_motor_requests_no_posture_decode",
                    history="previous_action_is_25_decoded_pre_action_scale_motor_requests_plus_zero_not_policy2",
                    certification="analytic_sagittal_geometry_only_not_physical_or_safe_transition_evidence")
                self.contracts.update(abi=POSTURE2_ABI, observation_version=POSTURE2_OBSERVATION_VERSION,
                    active_actions=2, posture_mapper=descriptor,
                    controller="posture2_virtual_height_elbow_to_25_bounded_reference_rates_PD_plus_"+
                        ("measured_motor_feedforward" if self.measured_feedforward else "fixed_motor_feedforward"))
                self.identity.update(stance_abi=POSTURE2_ABI, stance_observation_version=POSTURE2_OBSERVATION_VERSION,
                    posture_mapper=descriptor, active_actions=2)
        self._compiled_reset = jax.jit(self._reset)
        self.reset = self._validated_reset

    def _source_startup(self, model, data, scene, physical):
        options = {}
        if getattr(self, "resting", False):
            options = dict(fixture=self.fixture,
                source_contacts={l.value: h for l, h in scene.start_configuration.items()})
        self.bank, self.starts = validate_pose_bank(self._bank_input, split=self.split,
            model_xml_sha256=self.identity["model_xml_sha256"], ranges=model.jnt_range[model.actuator_trnid[:, 0]],
            hold_ids=list(self.holds), affordances=self.affordances,
            physical_parameters=physical.to_dict(), gear=self.gear, **options)
        names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
        first = self.starts[0]
        if getattr(self, "resting", False):
            import mujoco
            from .static_state import _unexpected_loaded_contacts, initialize_static_reference
            from .support import FORCE_TOLERANCE
            self.source_admission = []
            if getattr(self, "posture2", False):
                self._posture_frames = dict(hands=[], feet=[], rotations=[])
            allowed = {frozenset((l.value.lower()+"_geom", "geom_"+h))
                       for l, h in scene.start_configuration.items()}
            for start in self.starts:
                scratch = mujoco.MjData(model)
                reference, manager = initialize_static_reference(model, scratch, scene, physical,
                    start["qpos"], scene.start_configuration)
                # Production capture normalizes quaternions; allow roundoff only.
                if not np.allclose(reference.qpos, start["qpos"], rtol=0, atol=1e-12):
                    raise ValueError(start["id"] + ": capture changed the declared source")
                scratch.ctrl[:] = np.asarray(start["preload"]) / model.actuator_gear[:, 0]
                mujoco.mj_forward(model, scratch)
                snapshot = manager.contact_snapshot()
                if (any(w.number for w in scratch.warning) or not np.isfinite(scratch.qacc).all()
                        or np.any(scratch.qfrc_applied) or np.any(scratch.xfrc_applied)
                        or np.any(scratch.qfrc_actuator[:6])
                        or not np.allclose(scratch.qfrc_actuator[6:], start["preload"], rtol=0, atol=1e-8)
                        or _unexpected_loaded_contacts(model, scratch, allowed)):
                    raise ValueError(start["id"] + ": invalid declared-preload solve")
                for limb, hold in scene.start_configuration.items():
                    contact = snapshot.hands[limb] if limb.is_hand else snapshot.feet[limb]
                    okay = (contact.active and contact.valid and contact.region_id == hold
                        and math.isfinite(contact.load) and math.isfinite(contact.capacity)
                        and contact.load <= contact.capacity) if limb.is_hand else (
                        contact.supporting and not contact.slipping and contact.support_regions == (hold,)
                        and math.isfinite(contact.normal_force) and contact.normal_force > 5.
                        and math.isfinite(contact.tangential_speed) and contact.tangential_speed <= .01
                        and not any(c.normal_force > FORCE_TOLERANCE and not c.admissible for c in contact.contacts))
                    if not contact.measurement_valid or not okay:
                        raise ValueError(start["id"] + ": declared preload rejects " + limb.value)
                self.source_admission.append(dict(id=start["id"], capture_admitted=True,
                    declared_preload_checked=True, native_intervals=0, optimizer_calls=0))
                if getattr(self, "posture2", False):
                    self._posture_frames["hands"].append(scratch.site_xpos[np.asarray(self.effectors[:2])].copy())
                    self._posture_frames["feet"].append(scratch.site_xpos[np.asarray(self.effectors[2:])].copy())
                    self._posture_frames["rotations"].append(scratch.geom_xmat[
                        np.asarray(self.effector_geoms[2:])].reshape(2, 3, 3).copy())
        return dict(admissible=True, feedforward_Nm=dict(zip(names, first["preload"])),
                    allocation=dict(torques_Nm=dict(zip(names, first["stance_feedforward"]))),
                    native_forward_solves=len(self.starts) if getattr(self, "resting", False) else 0)

    def _metrics(self, endpoint):
        n = self.nworld
        metrics = {name: jp.zeros(n) for name in (
            "duration_s", "valid_contact_s", "stable_s", "ready_s", "invalid_contact_s", "bad_contact_s",
            "all_motor_normalized_torque_squared_integral_s", "upper_motor_normalized_torque_squared_integral_s",
            "root_translation_path_m", "root_displacement_max_m", "root_orientation_max_rad",
            "root_orientation_path_rad", "pelvis_orientation_path_rad",
            "pelvis_translation_path_m", "pelvis_displacement_max_m", "pelvis_orientation_max_rad",
            "root_linear_speed_max_m_s", "root_angular_speed_max_rad_s", "joint_speed_max_rad_s",
            "raw_joint_jerk_squared_integral_rad2_s5", "filtered_joint_jerk_squared_integral_rad2_s5",
            "perturb_duration_s", "recovery_elapsed_s", "episode_return")}
        metrics.update(intervals=jp.zeros(n, jp.int32), recovery_ready_ticks=jp.zeros(n, jp.int32),
                       perturb_recovered=jp.zeros(n, bool), recovery_at_s=jp.full(n, -1.))
        for name in ("motor_normalized_torque_squared_integral_s", "motor_torque_squared_integral_Nm2_s"):
            metrics[name] = jp.zeros((n, 25))
        for name in ("raw_joint_acceleration_rad_s2", "raw_joint_jerk_rad_s3", "filtered_joint_jerk_rad_s3"):
            metrics[name] = jp.zeros((n, 25))
        for name in ("external_support_applied_impulse_Ns", "external_support_endpoint_impulse_Ns"):
            metrics[name] = jp.zeros((n, 4, 3))  # LF, RF, LH, RH; signed force ON actor.
        metrics["external_support_applied_N"] = jp.zeros((n, 4, 3))
        metrics["external_support_endpoint_N"] = jp.zeros((n, 4, 3))
        metrics["applied_contact_valid"] = jp.zeros(n, bool)
        metrics["endpoint_contact_valid"] = jp.zeros(n, bool)
        for name in ("foot_load_applied_min_N", "foot_load_endpoint_min_N", "foot_slip_max_m_s",
                     "hand_load_max_N", "hand_capacity_min_N", "foot_yaw_accumulated_rad", "foot_yaw_absolute_path_rad",
                     "foot_rotation_path_rad"):
            metrics[name] = jp.zeros((n, 2))
        yaw = _yaw(endpoint.geom_xmat[:, self.effector_geoms[2:]])
        metrics.update(foot_yaw_min_rad=yaw, foot_yaw_max_rad=yaw)
        if getattr(self, "resting", False):
            for name in ("leg_motor_normalized_torque_squared_integral_s",
                         "waist_motor_normalized_torque_squared_integral_s", "absolute_torque_integral_Nm_s", "raw_episode_return",
                         "scored_duration_s", "scored_valid_contact_s", "scored_stable_s", "scored_goal_region_s",
                         "scored_upper_effort_integral_s", "scored_all_effort_integral_s", "goal_region_s",
                         *("reward_" + k for k in REST_REWARD_COMPONENTS)):
                metrics[name] = jp.zeros(n)
            for name in ("motor_absolute_torque_integral_Nm_s", "motor_saturation_duration_s",
                         "motor_PD_position_Nm", "motor_PD_reference_velocity_Nm", "motor_PD_damping_Nm",
                         "motor_fixed_feedforward_Nm", "motor_requested_torque_Nm", "motor_applied_torque_Nm"):
                metrics[name] = jp.zeros((n, 25))
            metrics["torque_measurement_valid"] = jp.ones(n, bool)
            for epoch in ("initial", "final"):
                metrics[epoch + "_joint_position_rad"] = endpoint.qpos[:, 7:]
                metrics[epoch + "_pelvis_position_m"] = endpoint.xpos[:, self.root_body]
                metrics[epoch + "_pelvis_rotation"] = endpoint.xmat[:, self.root_body]
                metrics[epoch + "_foot_position_m"] = endpoint.geom_xpos[:, self.effector_geoms[2:]]
                metrics[epoch + "_foot_rotation"] = endpoint.geom_xmat[:, self.effector_geoms[2:]]
            if getattr(self, "measured_feedforward", False):
                metrics.update(controller_cached_feedforward_Nm=jp.zeros((n, 25)),
                    controller_feedforward_valid=jp.ones(n, bool),
                    controller_allocation_last_tick=jp.full(n, -self.controller_spec.get("allocation_period_intervals", 50), jp.int32),
                    controller_allocation_last_residual=jp.zeros(n, jp.float32))
                for name in ("refreshes", "calls", "iterations", "last_iterations", "failures", "geometry_failures"):
                    metrics["controller_allocation_"+name] = jp.zeros(n, jp.int32)
            if getattr(self, "posture2", False):
                for name in ("desired_height_m", "desired_elbow_rad", "selected_height_m", "selected_elbow_rad"):
                    metrics["posture_mapper_"+name] = jp.zeros(n)
                metrics.update(posture_mapper_virtual_root_position_m=jp.zeros((n, 3)),
                    posture_mapper_valid_fraction=jp.ones(n), posture_mapper_valid=jp.ones(n, bool),
                    posture_mapper_projected=jp.zeros(n, bool),
                    posture_mapper_projection_intervals=jp.zeros(n, jp.int32),
                    posture_mapper_invalid_intervals=jp.zeros(n, jp.int32))
        return metrics

    def _make_state(self, indices, keys, episodes, *, prepared):
        qpos = self._prepared["qpos"][indices] if prepared else self._bank_qpos[indices]
        qvel = self._prepared["qvel"][indices] if prepared else jp.zeros((self.nworld, 31))
        eq = self._prepared["eq_active"][indices] if prepared else self._bank_equalities[indices]
        data = self._blank_data.replace(qpos=qpos, qvel=qvel, eq_active=eq)
        assigned = self._bank_contacts[indices]
        s = self._empty()._replace(data=data, reference=self._bank_qpos[indices, 7:],
            assigned=assigned, source=assigned, goals=assigned,
            stamina=self._prepared["stamina"][indices] if prepared else jp.ones((self.nworld, 2)),
            admitted=jp.full(self.nworld, prepared, bool))
        endpoint = self.forward(data)
        local = StanceState(indices, keys, episodes, qpos, endpoint.xpos[:, self.root_body],
            endpoint.xmat[:, self.root_body], jp.zeros((self.nworld, 25)),
            _yaw(endpoint.geom_xmat[:, self.effector_geoms[2:]]),
            _yaw(endpoint.geom_xmat[:, self.effector_geoms[2:]]),
             jax.vmap(lambda k: jp.where(jax.random.bernoulli(k), 1., -1.))(keys), self._metrics(endpoint))
        if getattr(self, "measured_feedforward", False):
            local.metrics["controller_cached_feedforward_Nm"] = self._bank_feedforward[indices]
        if getattr(self, "posture2", False):
            initial = self._bank_qpos[indices]
            elbow = jp.mean(initial[:, jp.asarray([7+self.motor_names.index(side+"_elbow") for side in ("left", "right")])], axis=1)
            local.metrics.update(posture_mapper_desired_height_m=initial[:, 2],
                posture_mapper_selected_height_m=initial[:, 2], posture_mapper_desired_elbow_rad=elbow,
                posture_mapper_selected_elbow_rad=elbow, posture_mapper_virtual_root_position_m=initial[:, :3])
        return self._observe(s._replace(stance=local), endpoint, self.measure(endpoint, assigned, assigned, s.moving))

    def _prepare_starts(self):
        seeds = {name: [] for name in ("qpos", "qvel", "eq_active", "stamina")}
        reports = []
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(self.seed), i))(jp.arange(self.nworld))
        def prepare(s):
            def interval(current, _):
                candidate = self._native(current, jp.zeros((self.nworld, 26)))
                return self._select(current.done, candidate, current), None
            return jax.lax.scan(interval, s, None, length=PREPARATION_INTERVALS)[0]
        run = jax.jit(prepare)
        for offset in range(0, len(self.starts), self.nworld):
            count = min(self.nworld, len(self.starts) - offset)
            indices = jp.minimum(offset + jp.arange(self.nworld), len(self.starts) - 1)
            seed = run(self._make_state(indices, keys, jp.zeros(self.nworld, jp.int32), prepared=False))
            jax.block_until_ready(seed)
            endpoint = self.forward(seed.data)
            measurement = self.measure(endpoint, seed.source, seed.source, seed.moving)
            valid = self._contact_valid(measurement, seed.source, seed.stamina)
            valid &= self._stable(endpoint) & (seed.ready_ticks >= 250) & ~seed.done & ~seed.operational_abort
            valid &= jp.all(seed.reference == self._bank_qpos[indices, 7:], axis=1)
            preparation_metrics = self.metric_summary(seed) if getattr(self, "resting", False) else None
            for name in seeds:
                value = seed.stamina if name == "stamina" else getattr(seed.data, name)
                seeds[name].append(value[:count])
            for world in range(count):
                reports.append(dict(id=self.starts[offset + world]["id"], prep_valid=bool(valid[world]),
                    failure=int(seed.failure[world]), operational_abort=bool(seed.operational_abort[world]),
                    native_intervals=int(seed.ticks[world]), readiness_s=float(seed.ready_ticks[world]*self.dt),
                    actual_hand_holds=np.asarray(measurement.hand_hold[world]).tolist(),
                    actual_hand_rows=np.asarray(measurement.hand_rows[world]).tolist(),
                    actual_hand_active=np.asarray(measurement.hand_active[world]).tolist(),
                    actual_foot_force_N=np.asarray(measurement.foot_force[world]).tolist(),
                    actual_foot_slip_m_s=np.asarray(measurement.foot_slip[world]).tolist()))
                if preparation_metrics is not None:
                    reports[-1]["metrics"] = preparation_metrics[world]
        self._prepared = {name: jp.concatenate(values, axis=0) for name, values in seeds.items()}
        self.prep_report = reports
        self.prep_valid = np.asarray([r["prep_valid"] for r in reports], bool)

    def validate_preparation(self):
        rejected = [r["id"] for r in self.prep_report if not r["prep_valid"]]
        if rejected:
            raise ValueError("GPU stance preparation rejected starts (not filtered): " + ", ".join(rejected))
        if getattr(self, "resting", False):
            train = {tuple(s["qpos"]) for s in self.bank["starts"] if s["split"] == "train"}
            heldout = {tuple(s["qpos"]) for s in self.bank["starts"] if s["split"] == "heldout"}
            if self.split == "train" and (len(train) < 2 or not heldout or train & heldout):
                raise ValueError("fixed_contacts_pose_split requires >=2 training poses and disjoint heldout poses")
        elif self.split == "train" and (len({tuple(q) for q in np.asarray(self._bank_qpos)}) < 2
                or len({tuple(c) for c in np.asarray(self._bank_contacts)}) < 2):
            raise ValueError("Training requires multiple authored poses AND original contact configurations")
        return self.prep_report

    def _validated_reset(self):
        self.validate_preparation()
        return self._compiled_reset()

    def _sample_reset(self, keys, episodes):
        pairs = jax.vmap(jax.random.split)(keys)
        indices = jax.vmap(lambda k: jax.random.randint(k, (), 0, len(self.starts)))(pairs[:, 1])
        return self._make_state(indices, pairs[:, 0], episodes, prepared=True)

    def _reset(self):
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(self.seed), i))(jp.arange(self.nworld))
        return self._sample_reset(keys, jp.zeros(self.nworld, jp.int32))

    def _reset_done(self, s):
        mask = s.done & ~s.operational_abort
        return jax.lax.cond(jp.any(mask), lambda _: self._select(mask, s,
            self._sample_reset(s.stance.key, s.stance.episode + 1)), lambda _: s, None)

    def action_masks(self, s):
        return jp.zeros((self.nworld, 4, len(self.holds)), bool)

    def _perturb_active(self, ticks):
        return (ticks >= 1000) & (ticks < 1050) & self.perturb & (not self._preparing)

    def _feedforward(self, s):
        indices = s.stance.start_index
        ff = (s.stance.metrics["controller_cached_feedforward_Nm"] if getattr(self, "measured_feedforward", False)
              else self._bank_feedforward[indices])
        if self._preparing:
            blend = jp.clip(s.ticks*self.dt/.2, 0., 1.)
            blend = blend*blend*(3. - 2.*blend)
            fixed = (1.-blend[:, None])*self._bank_preload[indices] + blend[:, None]*self._bank_feedforward[indices]
            ff = jp.where((s.ticks < 100)[:, None], fixed, ff)
        pulse = self._perturb_active(s.ticks)*s.stance.perturb_sign*.05*self.gear[0]
        return ff.at[:, 0].add(pulse)

    def _allocation_geometry_valid(self, s, measurement):
        world = jp.arange(self.nworld)[:, None]
        points = measurement.foot_points[world, jp.arange(2), s.source[:, 2:]]
        count = measurement.foot_point_count[world, jp.arange(2), s.source[:, 2:]]
        return (self._contact_valid(measurement, s.source, s.stamina)
            & jp.all((count > 0) & jp.isfinite(count), axis=1) & jp.all(jp.isfinite(points), axis=(1, 2)))

    def _refresh_feedforward(self, s):
        """Refresh only due live worlds; float64 planned reactions stay in the solver.

        A scalar conditional inside lax.map avoids even entering the allocator
        for terminal, non-due, or geometrically unavailable worlds. The extra
        forward/contact query occurs only when some world needs a refresh.
        """
        old = s.stance.metrics
        period = self.controller_spec.get("allocation_period_intervals", 50)
        due = (~s.done & ~s.operational_abort & (s.ticks-old["controller_allocation_last_tick"] >= period))
        if self._preparing:
            due &= s.ticks >= 100

        def refresh(current):
            pre = self.forward(current.data)
            measurement = self.measure(pre, current.assigned, current.goals, current.moving)
            world = jp.arange(self.nworld)[:, None]
            foot_holds = current.source[:, 2:]
            foot_points = measurement.foot_points[world, jp.arange(2), foot_holds]
            points = jp.concatenate((foot_points, pre.site_xpos[:, self.effectors[:2]]), axis=1)
            bodies = jp.concatenate((self.effector_bodies[2:], self.effector_bodies[:2]))
            com = pre.subtree_com[:, self.body_root_ids[bodies]]
            jac = point_jacobians(self.dof_ancestors[None, bodies], pre.cdof, points, com)
            rows = jp.transpose(jac, (0, 3, 1, 2)).reshape(self.nworld, 31, 12)
            body_jac = point_jacobians(self.dof_ancestors[None], pre.cdof, pre.xipos,
                pre.subtree_com[:, self.body_root_ids])
            gravity = jp.asarray(self.native.opt.gravity, jp.float32)
            bias = -jp.einsum("nbid,b,i->nd", body_jac, self.body_mass, gravity)
            rotations = self.foot_surface_rotations[foot_holds]
            friction = jp.minimum(1.8, self.hold_friction[foot_holds])
            caps = self.grip_capacity*self.quality[current.source[:, :2]]*current.stamina
            geometry = (self._allocation_geometry_valid(current, measurement)
                & jp.all(jp.isfinite(points), axis=(1, 2)) & jp.all(jp.isfinite(rows), axis=(1, 2))
                & jp.all(jp.isfinite(bias), axis=1) & jp.all(jp.isfinite(rotations), axis=(1, 2, 3))
                & jp.all(jp.isfinite(friction) & (friction > 0), axis=1)
                & jp.all(jp.isfinite(caps) & (caps > 0), axis=1))
            enabled = due & geometry
            feet = self.controller_spec.get("nominal_feet_fraction", .8)
            shares = jp.asarray([feet/2., feet/2., (1.-feet)/2., (1.-feet)/2.], jp.float32)
            nominal = jp.broadcast_to((shares[:, None]*(-self.mass*gravity)).reshape(12), (self.nworld, 12))

            def one(inputs):
                def solve(_):
                    ff, valid, _, residual, iterations = allocate(*inputs[:-1], jp.ones(4, bool), inputs[-1])
                    return ff, valid, residual.astype(jp.float32), iterations
                return jax.lax.cond(inputs[-1], solve,
                    lambda _: (jp.zeros(25, jp.float32), jp.asarray(True),
                               jp.asarray(0., jp.float32), jp.asarray(0, jp.int32)), None)

            ff, valid, residual, iterations = jax.lax.map(one, (
                rows[:, :6], bias[:, :6], nominal, rotations, friction, caps, rows[:, 6:], bias[:, 6:],
                jp.broadcast_to(self.gear, (self.nworld, 25)), enabled))
            valid &= geometry & jp.all(jp.isfinite(ff) & (jp.abs(ff) <= self.gear), axis=1)
            m = dict(old)
            m.update(controller_cached_feedforward_Nm=jp.where((due & valid)[:, None], ff,
                    old["controller_cached_feedforward_Nm"]),
                controller_feedforward_valid=jp.where(due, valid, old["controller_feedforward_valid"]),
                controller_allocation_last_tick=jp.where(due, current.ticks, old["controller_allocation_last_tick"]),
                controller_allocation_last_residual=jp.where(due, jp.where(geometry, residual, jp.nan),
                    old["controller_allocation_last_residual"]),
                controller_allocation_last_iterations=jp.where(due, iterations, old["controller_allocation_last_iterations"]))
            for name, value in (("refreshes", due), ("calls", enabled), ("iterations", iterations),
                                ("failures", due & ~valid), ("geometry_failures", due & ~geometry)):
                m["controller_allocation_"+name] = old["controller_allocation_"+name]+value.astype(jp.int32)
            return current._replace(stance=current.stance._replace(metrics=m))

        return jax.lax.cond(jp.any(due), refresh, lambda current: current, s)

    def motor_control(self, s, pre, measurement, ref, rate, action, admitted):
        ff = self._feedforward(s)
        velocity_scale = self.controller_spec["reference_velocity_scale"] if getattr(self, "resting", False) else 1.
        control = jp.clip((self.kp*(ref-s.data.qpos[:, 7:]) + self.kd*(velocity_scale*rate-s.data.qvel[:, 6:]) + ff)/self.gear, -1., 1.)
        valid = jp.ones(self.nworld, bool)
        if getattr(self, "measured_feedforward", False):
            use = ~s.done & ~s.operational_abort & ((s.ticks >= 100) | (not self._preparing))
            valid = jp.where(use, s.stance.metrics["controller_feedforward_valid"]
                & self._allocation_geometry_valid(s, measurement), True)
        return control, s.support_fraction, valid

    def _reference_action(self, action):
        return action*self.controller_spec["action_scale"] if getattr(self, "resting", False) else action

    def _map_posture_action(self, s, action):
        indices = s.stance.start_index
        result = posture2_requests(self._bank_qpos[indices], s.reference, action,
            self.posture_hand_points[indices], self.posture_foot_points[indices], self.posture_foot_rotations[indices],
            self.ranges, self.motor_names, self.reward_spec["pelvis_goal_z"],
            action_scale=self.controller_spec["action_scale"], xp=jp,
            **{k: self.controller_spec.get(k, v) for k, v in POSTURE2_DEFAULTS.items()})
        live, old = ~s.done & ~s.operational_abort, s.stance.metrics
        m = dict(old)
        for name, value in dict(desired_height_m=result.desired_height_m,
                desired_elbow_rad=result.desired_elbow_rad, selected_height_m=result.virtual_root_position[:, 2],
                selected_elbow_rad=result.selected_elbow_rad, virtual_root_position_m=result.virtual_root_position,
                valid_fraction=result.valid_fraction, valid=result.valid, projected=result.projected).items():
            mask = live.reshape((self.nworld,)+(1,)*(value.ndim-1))
            m["posture_mapper_"+name] = jp.where(mask, value, old["posture_mapper_"+name])
        for name, value in (("projection", result.projected), ("invalid", ~result.valid)):
            key = "posture_mapper_"+name+"_intervals"
            m[key] = old[key]+(live & value).astype(jp.int32)
        requests = jp.where(live[:, None], result.motor_requests, 0.)
        # Preserve the base owner's nonfinite-action failure without allowing
        # unused actor dimensions to affect the decoded motor command.
        requests = requests.at[:, 0].set(jp.where(live & ~result.valid, jp.nan, requests[:, 0]))
        return s._replace(stance=s.stance._replace(metrics=m)), jp.concatenate((requests, jp.zeros((self.nworld, 1))), axis=1)

    def _native(self, s, action):
        if action.shape != (self.nworld, 26):
            raise ValueError("Stance retains the 26-channel actor ABI")
        if getattr(self, "posture2", False):
            if self._preparing:
                action = jp.zeros_like(action)
            else:
                s, action = self._map_posture_action(s, action)
        if getattr(self, "measured_feedforward", False):
            s = self._refresh_feedforward(s)
        return super()._native(s, action.at[:, 25].set(0.))

    def _contact_valid(self, m, contacts, stamina):
        world = jp.arange(self.nworld)[:, None]
        feet = m.foot_force[world, jp.arange(2), contacts[:, 2:]]
        slip = m.foot_slip[world, jp.arange(2), contacts[:, 2:]]
        capacity = self.grip_capacity*self.quality[contacts[:, :2]]*stamina
        hands = (m.hand_active == 1) & (m.hand_rows == 3) & (m.hand_hold == contacts[:, :2])
        hands &= jp.isfinite(m.hand_load) & (m.hand_load <= capacity)
        return (jp.all(hands, axis=1) & jp.all((feet > 5.) & (slip <= .01) & jp.isfinite(feet)
                & jp.isfinite(slip), axis=1) & jp.all(jp.isfinite(m.external_world), axis=(1, 2))
                & ~m.bad_contact & ~m.overflow)

    def _stable(self, data):
        v = data.qvel
        return ((jp.linalg.norm(v[:, :3], axis=1) <= .02) & (jp.linalg.norm(v[:, 3:6], axis=1) <= .05)
                & (jp.max(jp.abs(v[:, 6:]), axis=1) <= .1))

    def _native_transition(self, previous, current, pre, applied, endpoint, end):
        contacts = previous.source
        # Endpoint stamina is conservative for BOTH epochs of this interval.
        applied_valid = self._contact_valid(applied, contacts, current.stamina)
        endpoint_valid = self._contact_valid(end, contacts, current.stamina)
        valid = applied_valid & endpoint_valid
        stable = self._stable(current.data) & self._stable(endpoint)
        ready = valid & stable
        ready_ticks = jp.where(ready, jp.where(previous.ready_previous, previous.ready_ticks + 1, 0), 0)
        current = current._replace(assigned=contacts, source=contacts, goals=contacts,
            moving=jp.full(self.nworld, -1, jp.int32), ready_ticks=ready_ticks, ready_previous=ready,
            success=jp.zeros(self.nworld, bool), skill_complete=jp.zeros(self.nworld, bool),
            support_request=jp.zeros(self.nworld))
        resting = getattr(self, "resting", False)
        if self._preparing and not resting:
            return current._replace(done=(current.failure > 0) | current.operational_abort, reward=jp.zeros(self.nworld))
        local, old = previous.stance, previous.stance.metrics
        m = dict(old)
        dt = self.dt
        torque = current.data.qfrc_actuator[:, 6:]
        normalized_squared = jp.square(torque/self.gear)
        all_effort = jp.sum(normalized_squared, axis=1)
        upper_effort = jp.sum(normalized_squared*self.upper_mask, axis=1)
        m["intervals"] = old["intervals"] + 1
        m["applied_contact_valid"], m["endpoint_contact_valid"] = applied_valid, endpoint_valid
        for name, value in (("duration_s", jp.ones(self.nworld)), ("valid_contact_s", valid),
                            ("stable_s", stable), ("ready_s", ready), ("invalid_contact_s", ~valid),
                            ("bad_contact_s", applied.bad_contact | end.bad_contact),
                            ("all_motor_normalized_torque_squared_integral_s", all_effort),
                            ("upper_motor_normalized_torque_squared_integral_s", upper_effort),
                            ("motor_normalized_torque_squared_integral_s", normalized_squared),
                            ("motor_torque_squared_integral_Nm2_s", jp.square(torque))):
            m[name] = old[name] + dt*value
        order = jp.asarray([2, 3, 0, 1])
        for name, sample in (("external_support_applied_impulse_Ns", applied), ("external_support_endpoint_impulse_Ns", end)):
            m[name] = old[name] + dt*sample.external_world[:, order]
        m["external_support_applied_N"] = applied.external_world[:, order]
        m["external_support_endpoint_N"] = end.external_world[:, order]
        world = jp.arange(self.nworld)[:, None]
        for name, sample in (("foot_load_applied_min_N", applied), ("foot_load_endpoint_min_N", end)):
            load = sample.foot_force[world, jp.arange(2), contacts[:, 2:]]
            m[name] = jp.where((old["intervals"] == 0)[:, None], load, jp.minimum(old[name], load))
        slip = jp.maximum(jp.max(applied.foot_slip, axis=2), jp.max(end.foot_slip, axis=2))
        m["foot_slip_max_m_s"] = jp.maximum(old["foot_slip_max_m_s"], slip)
        m["hand_load_max_N"] = jp.maximum(old["hand_load_max_N"], jp.maximum(applied.hand_load, end.hand_load))
        capacity = self.grip_capacity*self.quality[contacts[:, :2]]*current.stamina
        m["hand_capacity_min_N"] = jp.where((old["intervals"] == 0)[:, None], capacity,
                                           jp.minimum(old["hand_capacity_min_N"], capacity))
        root_displacement = jp.linalg.norm(endpoint.qpos[:, :3]-local.origin_qpos[:, :3], axis=1)
        root_angle = 2.*jp.arccos(jp.clip(jp.abs(jp.sum(endpoint.qpos[:, 3:7]*local.origin_qpos[:, 3:7], axis=1)), 0., 1.))
        pelvis = endpoint.xpos[:, self.root_body]
        pelvis_rotation = endpoint.xmat[:, self.root_body]
        for name, value in (("root_displacement_max_m", root_displacement), ("root_orientation_max_rad", root_angle),
                            ("pelvis_displacement_max_m", jp.linalg.norm(pelvis-local.origin_pelvis, axis=1)),
                            ("pelvis_orientation_max_rad", _rotation_distance(pelvis_rotation, local.origin_pelvis_rotation)),
                            ("root_linear_speed_max_m_s", jp.linalg.norm(endpoint.qvel[:, :3], axis=1)),
                            ("root_angular_speed_max_rad_s", jp.linalg.norm(endpoint.qvel[:, 3:6], axis=1)),
                            ("joint_speed_max_rad_s", jp.max(jp.abs(endpoint.qvel[:, 6:]), axis=1))):
            m[name] = jp.maximum(old[name], value)
        m["root_translation_path_m"] += jp.linalg.norm(endpoint.qpos[:, :3]-pre.qpos[:, :3], axis=1)
        m["pelvis_translation_path_m"] += jp.linalg.norm(pelvis-pre.xpos[:, self.root_body], axis=1)
        root_dot = jp.abs(jp.sum(endpoint.qpos[:, 3:7]*pre.qpos[:, 3:7], axis=1))
        m["root_orientation_path_rad"] += 2.*jp.arccos(jp.clip(root_dot, 0., 1.))
        m["pelvis_orientation_path_rad"] += _rotation_distance(pelvis_rotation, pre.xmat[:, self.root_body])
        acceleration = (endpoint.qvel[:, 6:]-previous.data.qvel[:, 6:])/dt
        raw_jerk = (acceleration-local.previous_acceleration)/dt
        filtered_jerk = (current.filtered_acceleration-previous.filtered_acceleration)/dt
        m["raw_joint_acceleration_rad_s2"] = acceleration
        m["raw_joint_jerk_rad_s3"] = jp.where((old["intervals"] > 0)[:, None], raw_jerk, 0.)
        m["filtered_joint_jerk_rad_s3"] = jp.where((old["intervals"] > 0)[:, None], filtered_jerk, 0.)
        # No invented pre-reset acceleration sample: N intervals give N-1 jerk differences.
        for name, jerk in (("raw_joint_jerk_squared_integral_rad2_s5", raw_jerk),
                           ("filtered_joint_jerk_squared_integral_rad2_s5", filtered_jerk)):
            m[name] = old[name] + dt*jp.where(old["intervals"] > 0, jp.sum(jp.square(jerk), axis=1), 0.)
        foot_rotation = endpoint.geom_xmat[:, self.effector_geoms[2:]]
        yaw = _yaw(foot_rotation)
        yaw_delta = jp.arctan2(jp.sin(yaw-local.previous_foot_yaw), jp.cos(yaw-local.previous_foot_yaw))
        unwrapped = old["foot_yaw_accumulated_rad"] + yaw_delta
        absolute_yaw = local.origin_foot_yaw + unwrapped
        m["foot_yaw_accumulated_rad"] = unwrapped
        m["foot_yaw_min_rad"] = jp.minimum(old["foot_yaw_min_rad"], absolute_yaw)
        m["foot_yaw_max_rad"] = jp.maximum(old["foot_yaw_max_rad"], absolute_yaw)
        m["foot_yaw_absolute_path_rad"] += jp.abs(yaw_delta)
        m["foot_rotation_path_rad"] += _rotation_distance(foot_rotation, pre.geom_xmat[:, self.effector_geoms[2:]])
        pulse = self._perturb_active(previous.ticks)
        m["perturb_duration_s"] += pulse*dt
        recovering = self.perturb & (previous.ticks >= 1050) & ~old["perturb_recovered"]
        recovery_ticks = jp.where(recovering & ready, old["recovery_ready_ticks"] + 1, 0)
        recovered = recovering & (recovery_ticks >= 251)
        m["recovery_ready_ticks"] = recovery_ticks
        m["perturb_recovered"] |= recovered
        m["recovery_elapsed_s"] += recovering*dt
        m["recovery_at_s"] = jp.where(recovered, current.ticks*dt, old["recovery_at_s"])
        if resting:
            spec = self.reward_spec
            goal_region = jp.abs(pelvis[:, 2]-spec["pelvis_goal_z"]) <= spec["goal_tolerance_m"]
            scored = (previous.ticks*dt >= spec["reach_s"]) & (not self._preparing)
            for name, value in (
                    ("leg_motor_normalized_torque_squared_integral_s", jp.sum(normalized_squared*self.leg_mask, axis=1)),
                    ("waist_motor_normalized_torque_squared_integral_s", jp.sum(normalized_squared*self.waist_mask, axis=1)),
                    ("motor_absolute_torque_integral_Nm_s", jp.abs(torque)),
                    ("absolute_torque_integral_Nm_s", jp.sum(jp.abs(torque), axis=1)),
                    ("goal_region_s", goal_region), ("scored_duration_s", scored),
                    ("scored_valid_contact_s", scored & valid), ("scored_stable_s", scored & stable),
                    ("scored_goal_region_s", scored & goal_region),
                    ("scored_upper_effort_integral_s", jp.where(scored, upper_effort, 0.)),
                    ("scored_all_effort_integral_s", jp.where(scored, all_effort, 0.))):
                m[name] = old[name] + dt*value
            m["torque_measurement_valid"] = old["torque_measurement_valid"] & jp.all(jp.isfinite(torque), axis=1)
            ff = self._feedforward(previous)
            position_PD = self.kp*(current.reference-previous.data.qpos[:, 7:])
            reference_PD = self.kd*self.controller_spec["reference_velocity_scale"]*current.rate
            damping = -self.kd*previous.data.qvel[:, 6:]
            request = position_PD+reference_PD+damping+ff
            m.update(motor_PD_position_Nm=position_PD, motor_PD_reference_velocity_Nm=reference_PD,
                motor_PD_damping_Nm=damping, motor_fixed_feedforward_Nm=ff,
                motor_requested_torque_Nm=request, motor_applied_torque_Nm=torque,
                motor_saturation_duration_s=old["motor_saturation_duration_s"]+dt*(jp.abs(request) > self.gear),
                final_joint_position_rad=endpoint.qpos[:, 7:], final_pelvis_position_m=pelvis,
                final_pelvis_rotation=pelvis_rotation,
                final_foot_position_m=endpoint.geom_xpos[:, self.effector_geoms[2:]], final_foot_rotation=foot_rotation)
            if self._preparing:
                return current._replace(stance=local._replace(metrics=m, previous_acceleration=acceleration,
                    previous_foot_yaw=yaw), done=(current.failure > 0) | current.operational_abort,
                    reward=jp.zeros(self.nworld))
        # Base's 60-second timeout and early stance success do not own this task.
        failure = jp.where(current.failure == 9, 0, current.failure)
        failure = jp.where((failure == 0) & (~valid | ~jp.all(jp.isfinite(torque), axis=1)), 13, failure)
        at_horizon = current.ticks >= self.horizon_ticks
        qualified = valid & stable & (ready_ticks >= round(REWARD_SPEC["sustained_ready_s"]/dt))
        terminal_qualified = qualified & goal_region if resting else qualified
        failure = jp.where((failure == 0) & at_horizon & ~terminal_qualified, 14, failure)
        failure = jp.where(current.operational_abort, 0, failure)
        success = at_horizon & terminal_qualified & (failure == 0) & ~current.operational_abort
        strong_rest = resting and self.reward_spec["id"] == "rest_v1"
        spec = self.reward_spec if strong_rest else REWARD_SPEC
        upper_scale = max(spec["upper_scale"], EFFORT_SCALE_FLOOR) if strong_rest else 1.
        all_scale = max(spec["all_scale"], EFFORT_SCALE_FLOOR) if strong_rest else 1.
        effort_cost = jp.nan_to_num(spec["upper_effort_per_s"]*upper_effort/upper_scale
            + spec["all_effort_per_s"]*all_effort/all_scale, nan=25., posinf=25.)
        # A soft joint-limit envelope, not a target pose: the central 80% of
        # each original ROM is free, and either boundary has the same mild cost.
        half_range = jp.maximum((self.ranges[:, 1]-self.ranges[:, 0])/2., ROM_EPS)
        relative_pose = (endpoint.qpos[:, 7:]-jp.mean(self.ranges, axis=1))/half_range
        relative_pose = jp.nan_to_num(relative_pose, nan=1., posinf=1., neginf=-1.)
        envelope = jp.clip((jp.abs(relative_pose)-spec["rom_free_half_range_fraction"])
                           /(1.-spec["rom_free_half_range_fraction"]), 0., 1.)
        posture_cost = spec["rom_envelope_per_s"]*jp.mean(jp.square(envelope), axis=1)
        # Root norms use readiness speed scales; joint terms are means over 25
        # motors. Acceleration is the actual 50 ms filtered signal, NOT jerk.
        scales = jp.asarray([spec["root_linear_velocity_scale_m_s"]]*3
            + [spec["root_angular_velocity_scale_rad_s"]]*3 + [spec["joint_velocity_scale_rad_s"]]*25)
        cap = spec["standardized_motion_cap"]
        velocity = jp.clip(jp.nan_to_num(endpoint.qvel/scales, nan=cap, posinf=cap, neginf=-cap), -cap, cap)
        motion_cost = spec["controlled_motion_per_s"]*(jp.sum(jp.square(velocity[:, :6]), axis=1)
            + jp.mean(jp.square(velocity[:, 6:]), axis=1))
        filtered_acceleration = jp.clip(jp.nan_to_num(current.filtered_acceleration
            /spec["filtered_acceleration_scale_rad_s2"], nan=cap, posinf=cap, neginf=-cap), -cap, cap)
        acceleration_cost = spec["filtered_acceleration_per_s"]*jp.mean(jp.square(filtered_acceleration), axis=1)
        reward = jp.where(qualified, dt*(spec["stability_per_s"]-effort_cost), -spec["invalid_per_s"]*dt)
        reward -= dt*(posture_cost+motion_cost+acceleration_cost)
        reward -= spec["work_per_J"]*jp.nan_to_num(current.work-previous.work, posinf=0., neginf=0.)
        reward -= spec["action_difference_squared_per_s"]*dt*jp.sum(jp.square(
            current.previous_action[:, :25]-previous.previous_action[:, :25]), axis=1)
        reward -= (failure > 0)*(spec["failure_base"]
            + spec["failure_remaining_per_s"]*jp.maximum(self.horizon_s-current.ticks*dt, 0.))
        if resting:
            components = dict(stability=jp.where(qualified, dt*spec["stability_per_s"], 0.),
                effort=jp.where(qualified, -dt*effort_cost, 0.),
                invalid=jp.where(qualified, 0., -spec["invalid_per_s"]*dt),
                goal_rest=jp.zeros(self.nworld), goal_progress=jp.zeros(self.nworld),
                posture=-dt*posture_cost, motion=-dt*motion_cost, acceleration=-dt*acceleration_cost,
                work=-spec["work_per_J"]*jp.nan_to_num(current.work-previous.work, posinf=0., neginf=0.),
                action_difference=-spec["action_difference_squared_per_s"]*dt*jp.sum(jp.square(
                    current.previous_action[:, :25]-previous.previous_action[:, :25]), axis=1),
                failure=-1.*(failure > 0)*(spec["failure_base"]
                    + spec["failure_remaining_per_s"]*jp.maximum(self.horizon_s-current.ticks*dt, 0.)))
            if strong_rest:
                measurable = valid & jp.all(jp.isfinite(torque), axis=1)
                progress = (jp.abs(pre.xpos[:, self.root_body, 2]-spec["pelvis_goal_z"])
                    - jp.abs(pelvis[:, 2]-spec["pelvis_goal_z"]))/spec["goal_height_scale_m"]
                components.update(stability=dt*spec["stability_per_s"]*ready,
                    effort=jp.where(measurable, -dt*effort_cost, 0.),
                    invalid=-dt*spec["invalid_per_s"]*~ready,
                    goal_rest=dt*spec["goal_rest_per_s"]*(ready & goal_region),
                    goal_progress=jp.where(valid, spec["goal_progress"]*progress, 0.))
                reward = sum(components.values())
        reward = jp.nan_to_num(reward, nan=-100., posinf=-100., neginf=-100.)
        reward = jp.where(current.operational_abort, 0., reward)
        if resting:
            components = {name: jp.where(current.operational_abort, 0.,
                jp.nan_to_num(value, nan=0., posinf=0., neginf=0.)) for name, value in components.items()}
            components["numerical_adjustment"] = reward-sum(components.values())
            m["raw_episode_return"] = old["raw_episode_return"]+reward
            learning_scale=spec.get("learning_reward_scale",1.)
            reward=reward*learning_scale
            for name, value in components.items():
                m["reward_"+name] = old["reward_"+name]+value*learning_scale
        m["episode_return"] += reward
        return current._replace(stance=local._replace(metrics=m, previous_acceleration=acceleration,
            previous_foot_yaw=yaw), reward=reward, success=success, failure=failure,
            done=(failure > 0) | success | current.operational_abort)

    def _observe(self, s, endpoint, measurement):
        base = super()._observe(s, endpoint, measurement)
        indices = s.stance.start_index
        ff = (s.stance.metrics["controller_cached_feedforward_Nm"] if getattr(self, "measured_feedforward", False)
              else self._bank_feedforward[indices])
        extra = (self._bank_qpos[indices, 7:], ff/self.gear,
                 jp.maximum(0., 1.-s.ticks[:, None]/self.horizon_ticks),
                 self._perturb_active(s.ticks)[:, None].astype(jp.float32))
        if getattr(self, "resting", False):
            goal = jp.full((self.nworld, 1), self.reward_spec["pelvis_goal_z"])
            extra += (jp.concatenate((goal, goal-endpoint.xpos[:, self.root_body, 2:3],
                jp.maximum(0., self.reward_spec["reach_s"]-s.ticks[:, None]*self.dt)), axis=1),)
        if getattr(self, "resting", False) and base.obs.shape[1]+sum(v.shape[1] for v in extra) != self.observation_size:
            raise ValueError("Resting observation shape disagrees with its declared ABI")
        return base._replace(obs=jp.concatenate((base.obs, *extra), axis=1))

    def summarize(self, state):
        """Host JSON-friendly per-world arrays. Live physics remains in state.data."""
        local = state.stance
        values = dict(local.metrics)
        duration = jp.maximum(values["duration_s"], self.dt)
        values.update(start_index=local.start_index, episode=local.episode, success=state.success,
            failure=state.failure, done=state.done, operational_abort=state.operational_abort,
            actual_duration_s=state.ticks*self.dt, readiness_s=state.ready_ticks*self.dt, work_J=state.work,
            jerk_difference_samples=jp.maximum(values["intervals"]-1, 0),
            root_displacement_m=jp.linalg.norm(state.data.qpos[:, :3]-local.origin_qpos[:, :3], axis=1),
            all_motor_normalized_torque_squared_time_mean=values["all_motor_normalized_torque_squared_integral_s"]/duration,
            upper_motor_normalized_torque_squared_time_mean=values["upper_motor_normalized_torque_squared_integral_s"]/duration,
            mean_external_support_applied_N=values["external_support_applied_impulse_Ns"]/duration[:, None, None],
            mean_external_support_endpoint_N=values["external_support_endpoint_impulse_Ns"]/duration[:, None, None],
            completed_horizon=state.success & (state.ticks >= self.horizon_ticks))
        efficiency_valid = values["completed_horizon"]
        if getattr(self, "resting", False):
            efficiency_valid &= ((values["intervals"] >= self.horizon_ticks)
                & (values["valid_contact_s"]/duration >= .999)
                & (values["stable_s"]/duration >= .90) & values["torque_measurement_valid"])
            values.update(physical_valid=efficiency_valid,
                goal_region=jp.abs(values["final_pelvis_position_m"][:, 2]
                    - self.reward_spec["pelvis_goal_z"]) <= self.reward_spec["goal_tolerance_m"],
                motor_torque_RMS_Nm=jp.sqrt(values["motor_torque_squared_integral_Nm2_s"]/duration[:, None]),
                motor_absolute_torque_time_mean_Nm=values["motor_absolute_torque_integral_Nm_s"]/duration[:, None],
                motor_normalized_torque_squared_time_mean=values["motor_normalized_torque_squared_integral_s"]/duration[:, None],
                motor_saturation_fraction=values["motor_saturation_duration_s"]/duration[:, None])
            for group in ("leg", "waist"):
                values[group+"_motor_normalized_torque_squared_time_mean"] = values[
                    group+"_motor_normalized_torque_squared_integral_s"]/duration
            for group in ("upper", "all"):
                values["scored_"+group+"_effort_time_mean"] = jp.where(values["scored_duration_s"] > 0.,
                    values["scored_"+group+"_effort_integral_s"]/jp.maximum(values["scored_duration_s"], self.dt), jp.nan)
            for epoch in ("initial", "final"):
                q = values[epoch+"_joint_position_rad"]
                for group, names in (("elbow", ("elbow",)), ("knee", ("knee",)),
                                     ("hip", ("hip_pitch", "hip_roll", "hip_yaw")),
                                     ("ankle", ("ankle_pitch", "ankle_roll"))):
                    indices = jp.asarray([self.motor_names.index(side+"_"+name)
                        for side in ("left", "right") for name in names])
                    values[epoch+"_"+group+"_angles_rad"] = q[:, indices].reshape(self.nworld, 2, len(names))
                rotation = values[epoch+"_pelvis_rotation"]
                values[epoch+"_pelvis_yaw_pitch_roll_ZYX_rad"] = jp.stack((
                    jp.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]),
                    jp.arctan2(-rotation[:, 2, 0], jp.linalg.norm(rotation[:, 2, 1:], axis=1)),
                    jp.arctan2(rotation[:, 2, 1], rotation[:, 2, 2])), axis=1)
                relative = jp.einsum("fji,nfjk->nfik", self.foot_surface_rotations[self.source_holds[2:]],
                                     values[epoch+"_foot_rotation"])
                values[epoch+"_foot_surface_yaw_rad"] = jp.arctan2(-relative[:, :, 0, 1], relative[:, :, 1, 1])
                values[epoch+"_foot_sole_tilt_rad"] = jp.arccos(jp.clip(relative[:, :, 2, 2], -1., 1.))
        # Efficiency is deliberately unavailable for a shortened/failed episode.
        result = {name: np.asarray(value).tolist() for name, value in values.items()}
        result["start_id"] = [self.starts[int(i)]["id"] for i in np.asarray(local.start_index)]
        result["family"] = [self.starts[int(i)]["family"] for i in np.asarray(local.start_index)]
        result["contacts"] = [self.starts[int(i)]["contacts"] for i in np.asarray(local.start_index)]
        result["efficient_upper_time_mean"] = [float(v) if ok else None for v, ok in zip(
            values["upper_motor_normalized_torque_squared_time_mean"], np.asarray(efficiency_valid))]
        def finite_json(value):
            if isinstance(value, dict):
                return {k: finite_json(v) for k, v in value.items()}
            if isinstance(value, list):
                return [finite_json(v) for v in value]
            return None if isinstance(value, float) and not math.isfinite(value) else value
        return finite_json(result)

    def metric_summary(self, state):
        arrays = self.summarize(state)
        return [{name: values[world] for name, values in arrays.items()} for world in range(self.nworld)]
