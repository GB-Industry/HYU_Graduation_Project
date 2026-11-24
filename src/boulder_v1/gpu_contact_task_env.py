"""Versioned H8 contact tasks over the original motor/contact owner.

Import is inert. Construction belongs in an authorized GPU worker: it performs
Native forward-only source checks and actual device source preparation. Neither
analytic references nor allocated reactions are physical contact evidence.
"""
from collections import namedtuple
from functools import partial
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from . import contact_task_layout, contact_task_contact, contact_task_reward
from .contact_geometry import canonical_geometry
from .contact_task import LIMBS, OPERATIONS, FEATURE_NAMES, bind_task, task_arrays, task_features
from .contact_task_posture import contact_task_endpoint, contact_task_requests
from . import contact_task_brake, contact_task_stance
from .gpu_env import GpuClimbingEnv, Measurements, State, ROM_EPS
from .gpu_support import allocate, point_jacobians
from .static_state import initialize_static_reference, _unexpected_loaded_contacts
from .weight_shift_curriculum import geometry_id

ABI = "contact_task_motor_v1"
OBSERVATION_VERSION = "contact_task_observation_v1"
ALLOCATION_PERIOD = 50
PREPARATION_INTERVALS = 1250
ALLOCATOR_ORDER = (2, 3, 0, 1)
LANDMARKS = ("back", "pelvis", "left_hand", "right_hand", "left_foot", "right_foot")
ContactTaskState = namedtuple("ContactTaskState", (*State._fields,
    "metrics", "start_index", "episode", "key", "commands"), defaults=(None,)*6)
ContactTaskMeasurements = namedtuple("ContactTaskMeasurements", (*Measurements._fields,
    "assembled_contacts", "sole_normal_load"))


class GpuContactTaskEnv(GpuClimbingEnv):
    """Constant per-world tasks; no stance chain, phase reset or scripted motion.

    task_space accepts nine actor channels; task_space_brake adds raw channel 9
    for reference braking; task_space_stance keeps virtual-body goal tracking
    and uses raw channel 9 only for loaded-support sole impedance.
    task_space_target retains stance mechanics but channel 7 is an absolute
    support-fraction target (1-a7)/2, symmetrically slewed at .5/s; zero is .5.
    motor_rates explicitly accepts 26:
    0:25 are direct hinge rate requests; 25 is hand grip OR foot support intent,
    never a posture/plan channel. Both retain the original .25 action scale.
    """

    def __init__(self, nworld=8, bank=None, tasks=None, split="all", horizon_s=12.,
                 seed=0, controller="task_space", decimation=10, factory=None,
                 train_only=False):
        if (type(nworld) is not int or not 1 <= nworld <= 4096 or type(seed) is not int
                or type(train_only) is not bool or split not in ("all", "train", "heldout", "validation", "test")
                 or controller not in ("task_space", "task_space_brake", *contact_task_stance.MODES, "motor_rates")
                or type(decimation) is not int or not 1 <= decimation <= 10
                or type(horizon_s) not in (int, float) or not math.isfinite(horizon_s)
                or not .5 <= horizon_s < 60.
                or not math.isclose(horizon_s/self.dt, round(horizon_s/self.dt), abs_tol=1e-8)):
            raise ValueError("Require bounded worlds, task controller, split and an integral horizon in [.5,60)")
        if not isinstance(bank, (dict, str, Path)):
            raise ValueError("Require a contact_task_bank_v1 dictionary or path")
        if controller == contact_task_stance.REACH_MODE and horizon_s != 20.:
            raise ValueError("Reach20 requires the explicit 20s environment budget")
        if type(tasks) is not list or len(tasks) not in (1, nworld):
            raise ValueError("Supply one task or exactly one task per world")
        if factory is not None and not callable(factory):
            raise ValueError("factory must be callable")
        document = json.loads(Path(bank).read_text()) if isinstance(bank, (str, Path)) else bank
        self.bank = json.loads(json.dumps(document, allow_nan=False))
        contact_variant = "contact_variant" in self.bank
        diagnostic = contact_variant and "contact_adoption" not in self.bank
        if contact_variant:
            contact_task_contact.preflight(self.bank)
            if train_only and diagnostic:
                raise ValueError("Contact diagnostics cannot construct a training environment")
            factory = partial(contact_task_contact.make_fixture, self.bank)
        self.tasks = tasks
        self.split, self.seed, self.train_only = split, seed, train_only
        self.controller = controller
        self.reward_scale = (contact_task_reward.SCALE
            if "contact_adoption" in self.bank and controller in contact_task_stance.MODES else 1.)
        self.action_abi, self.action_size = contact_task_brake.action_contract(controller)
        self.active_actions = self.action_size
        self.horizon_s, self.horizon_ticks = float(horizon_s), round(horizon_s/self.dt)
        self.reference_tau_s, self.action_scale = 1.5, .25
        self._preparing, self._prepared = True, None
        starts = self.bank.get("starts", [])
        selected = [s for s in starts if split == "all" or s.get("split") == split]
        if not selected:
            raise ValueError("No starts in the requested split")
        super().__init__(nworld=nworld, profile="baseline", task="command", decimation=decimation,
            fixture=contact_task_layout.FIXTURE, source_qpos=selected[0]["qpos"],
            factory=factory if factory is not None else partial(contact_task_layout.make_fixture, self.bank),
            collision_mode="native", warm_start=False, support_bank=False)
        if self.observation_size != 500 or len(self.holds) != 8 or self.native.opt.timestep != self.dt:
            raise ValueError("Require the original (32,31,25) H8 / base500 ABI")
        if contact_variant:
            if self.identity["xml"] != self.bank["fixture_metadata"]["mjcf_xml"]:
                raise ValueError("GPU reconstruction did not retain exact diagnostic XML")
            self.identity["effective_options"] = contact_task_contact.effective_options(self.bank, self.native, self.model)
            self.identity.update(diagnostic_only=diagnostic,
                physical_scope="contact_diagnostic_only" if diagnostic else "contact_physical", training_gate=False)
        elif "contact_adoption" in self.bank.get("edge_source_bank", {}):
            self.identity["effective_options"] = contact_task_contact.effective_options(
                self.bank["edge_source_bank"], self.native, self.model)
        self._base_observation_layout = dict(self.observation_layout)
        self.observation_layout = {"contact_task": [0, 64], **{
            name: [a+64, b+64] for name, (a, b) in self._base_observation_layout.items()}}
        offset = 564
        for name, size in (("feedforward", 25), ("commands", 9), ("cold_reference", 25),
                           ("plan_valid", 2), ("source_task_separation_windows", 3),
                           ("root_goal_delta", 3), ("root_half_size", 3),
                           ("target_reference_feasible", 1), ("root_region_required", 1)):
            self.observation_layout[name] = [offset, offset+size]
            offset += size
        self.observation_size = offset
        self.motor_names = [self.native.joint(int(j)).name for j in self.native.actuator_trnid[:, 0]]
        self._reach_joints = jp.asarray([self.native.joint(side+"_"+joint).id
            for joint in ("shoulder_pitch", "hip_pitch") for side in ("left", "right")], jp.int32)
        self.leg_mask = jp.asarray([any(k in name for k in ("hip", "knee", "ankle")) for name in self.motor_names])
        self.waist_mask = jp.asarray([name.startswith("waist") for name in self.motor_names])
        self.body_mass = jp.asarray(self.native.body_mass, jp.float32)
        self.body_root_ids = jp.asarray(self.native.body_rootid)
        self.mass = float(self.native.body_subtreemass[self.root_body])
        self.back_geom = self.native.geom("chest_geom").id
        self._bank_qpos = jp.asarray([s["qpos"] for s in self.starts], jp.float32)
        self._bank_preload = jp.asarray([s["preload"] for s in self.starts], jp.float32)
        self._bank_feedforward = jp.asarray([s["stance_feedforward"] for s in self.starts], jp.float32)
        self._bank_contacts = jp.asarray([[self.holds.index(s["contacts"][l]) for l in LIMBS]
            for s in self.starts], jp.int32)
        self._bank_equalities = jp.asarray(self._source_equalities)
        self.cold_frames = {k: jp.asarray(v, jp.float32) for k, v in self.cold_frames.items()}
        self._reset_pool = jp.asarray([i for i, s in enumerate(self.starts)
            if not train_only or s["split"] == "train"], jp.int32)
        if not len(self._reset_pool):
            raise ValueError("train_only requires a nonempty training pool in this split")
        self._blank_data = self.initial_data
        self._prepare_starts()
        self._preparing = False
        descriptor = dict(id="contact_task_controller_v1", mode=controller, action_scale=.25,
            reference_tau_s=1.5, integrator_rate_limit_rad_s=.5,
            effective_hinge_authority_rad_s=.125, acceleration_limit_rad_s2=2.,
            task_space_rates=[.025, .015, .02, .1, .35, .015, .015, -.5],
            command_bounds=[[-.1, .1], [-.05, .05], [-.08, .08], [-.2, .2], [0., 1.],
                [0., .03], [-.04, .04], [0., 1.], [-1., 1.]],
            motor_channel_25="selected_hand_grip_or_selected_foot_support_intent_not_both",
            gain_scale=1., reference_velocity_scale=self.bank["controller"]["reference_velocity_scale"],
            allocation_period_intervals=ALLOCATION_PERIOD,
            allocator_order=[LIMBS[i] for i in ALLOCATOR_ORDER],
            allocation="actual_valid_contacts_high_selected_any_limb_excluded_low",
            allocation_points="loaded_normal_weighted_sole_centroid_else_declared_admissible_mean",
            disabled_points="finite_cold_placeholder_with_exact_zero_Jacobian_block",
            pending_hand_release="excluded_before_motor_calculation_first_detachment_interval",
            capture="no_feedforward_credit_until_next_actual_admitted_sample",
            preparation="1250_actual_all4_native_intervals_cold_reference_retained",
            writes_physical_root_pose=False, applies_root_wrench=False, attaches_feet=False,
            injects_planned_reactions=False, inherits_source_qualification=False)
        if controller in (contact_task_brake.MODE, *contact_task_stance.MODES):
            extension = contact_task_stance if controller in contact_task_stance.MODES else contact_task_brake
            options = dict(mode=controller) if controller in contact_task_stance.MODES else {}
            descriptor = extension.controller_contract(descriptor, **options)
        model_abi = {k: int(getattr(self.native, k)) for k in ("nq", "nv", "nu", "neq")}
        family = dict(model_abi=model_abi, physical_profile=self.identity["profile"],
            hold_slots=8, source_supports=4, prospective_targets=4,
            task_schema="contact_task_v1", goal_schema="actual_compiled_canonical_END_frames_v1")
        self.contracts.update(abi=self.action_abi, observation_version=OBSERVATION_VERSION,
            observation=dict(id=OBSERVATION_VERSION, size=636, hold_slots=8,
                task_feature_names=list(FEATURE_NAMES), layout=self.observation_layout),
            observation_size=636, observation_layout=self.observation_layout,
            action_size=self.action_size, active_actions=self.active_actions, task="contact_task",
            model_abi=model_abi, network_contract=family,
            tasks=self.tasks, task_ids=self.task_ids,
            task_assignment=[i % len(self.tasks) for i in range(nworld)],
            target_frames=dict(position_m=np.asarray(self.task_data["target_positions"]).tolist(),
                normal=np.asarray(self.task_data["target_normals"]).tolist(),
                rotation=np.asarray(self.target_rotations).tolist(),
                scope="actual_compiled_canonical_END_not_authored_command_coordinates"),
            root_regions=dict(centers_m=np.asarray(self.task_data["root_region_centers"]).tolist(),
                half_sizes_m=np.asarray(self.task_data["root_region_sizes"]).tolist(),
                required=np.asarray(self.task_data["root_region_required"]).tolist(),
                frame="physical_free_root_world_axis_aligned"),
            environment=dict(horizon_s=self.horizon_s, inner_period_s=self.decision_dt,
                physics_timestep_s=self.dt), controller=descriptor,
            source_admission=self.source_admission, native_qualified=False,
            source_preload_scope="one_declared_preload_forward_per_start_not_dynamic_qualification",
            source="per_start_capture_preload_then_actual_GPU_all4_preparation_cold_reference_retained_fresh_task_clocks",
            effort_reward="none_no_universal_effort_or_arm_penalty",
            preparation_intervals_per_start=PREPARATION_INTERVALS,
            prepared_state_fields=["qpos", "qvel", "eq_active", "ctrl", "stamina"],
            GPU_source_preparation_intervals=math.ceil(len(self.starts)/nworld)*nworld*PREPARATION_INTERVALS,
            prepare_goal="all4_source_support_and_exact_full_END_ROM_at_both_actual_root_SO3_frames_not_transfer",
            unload_release_geometry="exact_full_END_ROM_at_applied_pre_and_endpoint_root_no_line_fraction_or_projection",
            endpoint_reference_seed="current_controller_reference_in_original_motor_order",
            target_necessary_feasible_scope="diagnostic_1.1m_bound_only_never_task_goal_or_full_endpoint_certificate",
            root_region_goal="both_actual_free_root_positions_inside_explicit_region_when_required",
            force_baseline="positive_first_applied_force_required_for_ratio_credit_zero_load_active_grip_is_valid",
            transfer_clocks=dict(id="contact_task_concurrent_loading_and_stability_v1",
                foot_acquisition_s=.1, foot_loading_s=2., minimum_stable_task_window_s=.5,
                concurrent=True, first_sample_elapsed_s=0., contact_break_resets_loading=True,
                instability_resets_readiness_and_task=True, instability_preserves_valid_loading=True,
                root_region_required_during_stable_task_window=True),
            edge_probe=self.bank.get("edge_probe"),
            edge_qualification=dict(both_epochs=True, sole_band_columns=dict(medial=5, lateral=6),
                minimum_band_fraction=.70, minimum_signed_normalized_centroid=.5,
                minimum_sole_load_BW=.15, body_weight_N=self.mass*9.81,
                all_four_supports=True, sustained_s=.5, first_sample_elapsed_s=0.,
                yaw_criterion=False, independent_of_rest_task_success=True,
                scope="single_authored_source_probe_not_layout_generalization"),
            terminal="fixed_horizon_or_explicit_event_or_actual_transfer_qualified_no_phase_resets",
            failures={"12": "unresolved_allocation_not_infeasibility_certificate",
                "13": "invalid_required_support_or_nonfinite_motor_measurement", "14": "task_not_met_at_horizon"},
            reward_spec=contact_task_reward.spec(controller, "contact_adoption" in self.bank),
            metric_support_order=list(LIMBS), landmarks=list(LANDMARKS),
            reset_sampling="per_world_PRNG_only_reset_worlds_advance_training_pool_if_train_only")
        self.contracts["actual_identity"] = dict(model_xml_sha256=self.identity["model_xml_sha256"],
            geometry_id=geometry_id(self.scene.to_dict()), bank_sha256=hashlib.sha256(
                json.dumps(self.bank, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
        if "contact_adoption" in self.bank or "contact_adoption" in self.bank.get("edge_source_bank", {}):
            self.contracts["contact_numerics"] = contact_task_contact.contact_numerics()
        self.identity.update(contact_task_abi=self.action_abi, observation_version=OBSERVATION_VERSION,
            contact_task_controller=descriptor,
            source_preload_scope=self.contracts["source_preload_scope"])
        self._compiled_reset = jax.jit(self._reset)
        self.reset = self._validated_reset

    def _source_startup(self, model, data, scene, physical):
        # The layout factory owns full provenance validation. This boundary also
        # binds custom owners' declared bank columns to the actual compiled model.
        bank, document = self.bank, json.loads(json.dumps(scene.to_dict(), allow_nan=False))
        source = {l.value: h for l, h in scene.start_configuration.items()}
        profile_hash = hashlib.sha256(json.dumps(physical.to_dict(), sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if (bank.get("schema") != "contact_task_bank_v1" or bank.get("fixture") != contact_task_layout.FIXTURE
                or tuple(self.holds) != contact_task_layout.HOLD_ORDER
                or bank.get("model_xml_sha256") != self.identity["model_xml_sha256"]
                or bank.get("physical_parameters") != physical.to_dict()
                or bank.get("fixture_metadata", {}).get("scene") != document
                or bank.get("fixture_metadata", {}).get("profile_sha256") != profile_hash
                or bank.get("layout", {}).get("geometry_id") != geometry_id(document)):
            raise ValueError("Contact task bank/model/layout/profile mismatch")
        bound = [bind_task(t, document) for t in self.tasks]
        if any(t["source_contacts"] != source for t in bound):
            raise ValueError("Tasks must use this layout's fixed four source contacts")
        for t in bound:
            for key, expected in (("model_sha256", self.identity["model_xml_sha256"]),
                                  ("profile_sha256", profile_hash)):
                if t["context"].get(key, expected) != expected:
                    raise ValueError("Task actual physical identity mismatch")
        self.tasks = [{k: v for k, v in t.items() if k != "task_id"} for t in bound]
        self.task_ids = [t["task_id"] for t in bound]
        self.task_data = task_arrays([self.tasks[i % len(self.tasks)] for i in range(self.nworld)],
            document, self.holds, xp=jp)
        regions = {r.id: r for r in scene.contact_regions}
        self.target_rotations = jp.asarray([canonical_geometry(regions[t["target_hold"]]).foot_frame.rotation
            if t["moving_limb"] is not None else np.eye(3)
            for t in (self.tasks[i % len(self.tasks)] for i in range(self.nworld))], jp.float32)
        self.starts, seen, poses = [], set(), []
        for start in bank["starts"]:
            if (start.get("contacts") != source or not isinstance(start.get("id"), str)
                    or not start["id"] or start["id"] in seen
                    or start.get("split") not in ("train", "heldout", "validation", "test")):
                raise ValueError("Require unique starts with exact source contacts and explicit splits")
            seen.add(start["id"])
            for name, size in (("qpos", 32), ("preload", 25), ("stance_feedforward", 25)):
                v = start.get(name)
                if (type(v) is not list or len(v) != size or any(type(x) not in (int, float) for x in v)
                        or not np.isfinite(v).all()):
                    raise ValueError("Require finite original source/preload/feedforward columns")
            q = np.asarray(start["qpos"])
            limits, gear = np.asarray(self.ranges), np.asarray(self.gear)
            if (abs(np.linalg.norm(q[3:7])-1.) > ROM_EPS
                    or np.any((q[7:] < limits[:, 0]) | (q[7:] > limits[:, 1]))
                    or any(np.any(np.abs(start[k]) > gear) for k in ("preload", "stance_feedforward"))
                    or any(np.allclose(q, p, atol=1e-12, rtol=0) for p in poses)):
                raise ValueError("Invalid or duplicate cold source, ROM or motor capacity")
            poses.append(q)
            if self.split == "all" or start["split"] == self.split:
                self.starts.append(start)
        names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
        self.source_admission, self._source_equalities = [], []
        self.cold_frames = {k: [] for k in ("hand_points", "hand_normals", "foot_points", "foot_rotations")}
        allowed = {frozenset((l.value.lower()+"_geom", "geom_"+h)) for l, h in scene.start_configuration.items()}
        for start in self.starts:
            scratch = mujoco.MjData(model)
            reference, manager = initialize_static_reference(model, scratch, scene, physical,
                start["qpos"], scene.start_configuration)
            if not np.allclose(reference.qpos, start["qpos"], rtol=0, atol=1e-12):
                raise ValueError(start["id"]+": capture changed the original cold qpos")
            scratch.ctrl[:] = np.asarray(start["preload"])/model.actuator_gear[:, 0]
            mujoco.mj_forward(model, scratch)
            snapshot = manager.contact_snapshot()
            if (any(w.number for w in scratch.warning) or not np.isfinite(scratch.qacc).all()
                    or np.any(scratch.qfrc_applied) or np.any(scratch.xfrc_applied)
                    or np.any(scratch.qfrc_actuator[:6])
                    or not np.allclose(scratch.qfrc_actuator[6:], start["preload"], atol=1e-8, rtol=0)
                    or _unexpected_loaded_contacts(model, scratch, allowed)):
                raise ValueError(start["id"]+": invalid declared-preload forward")
            for limb, hold in scene.start_configuration.items():
                c = snapshot.hands[limb] if limb.is_hand else snapshot.feet[limb]
                valid = (c.active and c.valid and c.region_id == hold and math.isfinite(c.load)
                    and math.isfinite(c.capacity) and 0 <= c.load <= c.capacity) if limb.is_hand else (
                    c.supporting and not c.slipping and c.support_regions == (hold,)
                    and math.isfinite(c.normal_force) and c.normal_force > 5.
                    and math.isfinite(c.tangential_speed) and c.tangential_speed <= .01
                    and not any(p.normal_force > 1e-4 and not p.admissible for p in c.contacts))
                if not c.measurement_valid or not valid:
                    raise ValueError(start["id"]+": declared preload rejects "+limb.value)
            self._source_equalities.append(scratch.eq_active.copy())
            for key, value in (("hand_points", scratch.site_xpos[np.asarray(self.effectors[:2])]),
                    ("hand_normals", scratch.site_xmat[np.asarray(self.effectors[:2])].reshape(2, 3, 3)[:, :, 2]),
                    ("foot_points", scratch.site_xpos[np.asarray(self.effectors[2:])]),
                    ("foot_rotations", scratch.geom_xmat[np.asarray(self.effector_geoms[2:])].reshape(2, 3, 3))):
                self.cold_frames[key].append(value.copy())
            self.source_admission.append(dict(id=start["id"], capture_admitted=True,
                declared_preload_checked=True, native_forward_solves=1, native_intervals=0,
                dynamic_qualified=False))
        first = self.starts[0]
        return dict(admissible=True, feedforward_Nm=dict(zip(names, first["preload"])),
            allocation=dict(torques_Nm=dict(zip(names, first["stance_feedforward"]))),
            native_forward_solves=len(self.starts))

    def measure(self, data, assigned, goals, moving):
        sample = GpuClimbingEnv.measure(self, data, assigned, goals, moving)
        p = data._impl
        live = jp.arange(p.contact__geom.shape[0]) < p.nacon.reshape(-1)[0]
        world = jp.clip(p.contact__worldid, 0, self.nworld-1)
        match = jp.any(p.contact__geom[:, :, None] == self.effector_geoms[None, None, :], axis=1)
        count = jp.zeros((self.nworld, 4), jp.int32).at[world].add((live[:, None] & match).astype(jp.int32))
        # Base patch is an admissible sole-bottom normal-weighted centroid; its
        # availability bit is not its load. Recompute precisely that weight.
        address = p.contact__efc_address[:, 0]
        valid = live & (address >= 0) & (address < p.nefc[world])
        row = jp.clip(address[:, None]+jp.arange(4), 0, p.efc__force.shape[1]-1)
        pyramid = p.efc__force[world[:, None], row]
        normal_force = jp.where(p.contact__dim == 1, pyramid[:, 0], jp.sum(pyramid, axis=1))
        tangent = jp.stack((p.contact__friction[:, 0]*(pyramid[:, 0]-pyramid[:, 1]),
            p.contact__friction[:, 1]*(pyramid[:, 2]-pyramid[:, 3])), axis=1)
        tangential = jp.where(p.contact__dim == 1, 0., jp.linalg.norm(tangent, axis=1))
        geom = jp.maximum(p.contact__geom, 0)
        feet = self.effector_geoms[2:]
        normal = jp.where((geom[:, 1, None] == feet)[..., None],
            p.contact__frame[:, None, 0], -p.contact__frame[:, None, 0])
        other = jp.where(geom[:, 0, None] == feet, geom[:, 1, None], geom[:, 0, None])
        hold_match = other[:, :, None] == self.hold_geoms
        alignment = jp.einsum("cfi,hi->cfh", normal, self.foot_normals)
        sole = data.geom_xmat[world[:, None], feet[None], :, 2]
        admitted = ((jp.sum(sole*normal, axis=-1)[:, :, None] >= .9) & (alignment >= .9)
            & self.affordances[None, 2:] & hold_match)
        rotation = data.geom_xmat[world[:, None], feet[None]]
        local = jp.einsum("cfji,cfj->cfi", rotation,
            p.contact__pos[:, None]-data.geom_xpos[world[:, None], feet[None]])/self.sizes[feet]
        mu = jp.min(p.contact__friction[:, :2], axis=1)
        weight = jp.where(valid[:, None] & match[:, 2:] & jp.any(admitted, axis=2)
            & (normal_force[:, None] > 0.) & (tangential <= mu*normal_force+1e-4)[:, None]
            & (local[:, :, 2] <= -.8), normal_force[:, None], 0.)
        load = jp.zeros((self.nworld, 2)).at[world].add(weight)
        return ContactTaskMeasurements(*sample, count, load)

    def _support_parts(self, sample, contacts, stamina, gaps):
        world = jp.arange(self.nworld)[:, None]
        holds = jp.maximum(contacts, 0)
        force = sample.foot_force[world, jp.arange(2), holds[:, 2:]]
        slip = sample.foot_slip[world, jp.arange(2), holds[:, 2:]]
        capacity = self.grip_capacity*self.quality[holds[:, :2]]*stamina
        hands = ((sample.hand_active == 1) & (sample.hand_rows == 3)
            & (sample.hand_hold == contacts[:, :2]) & jp.isfinite(sample.hand_load)
            & (sample.hand_load >= 0.) & jp.isfinite(capacity) & (capacity > 0.)
            & (sample.hand_load <= capacity) & jp.isfinite(gaps[:, :2])
            & (gaps[:, :2] > -.001) & (gaps[:, :2] <= .01))
        feet = (force > 5.) & jp.isfinite(force) & jp.isfinite(slip) & (slip <= .01)
        return jp.concatenate((hands, feet), axis=1) & (contacts >= 0)

    def _sample_valid(self, sample):
        return (~sample.bad_contact & ~sample.overflow
            & jp.all(jp.isfinite(sample.external_world), axis=(1, 2))
            & jp.all(jp.isfinite(sample.foot_slip) & (sample.foot_slip <= .01), axis=(1, 2)))

    def _stable(self, data):
        v = data.qvel
        return (jp.all(jp.isfinite(v), axis=1) & (jp.linalg.norm(v[:, :3], axis=1) <= .02)
            & (jp.linalg.norm(v[:, 3:6], axis=1) <= .05) & (jp.max(jp.abs(v[:, 6:]), axis=1) <= .1))

    def _target_endpoint_feasible(self, data, reference, indices, moving):
        if self._preparing or all(t["moving_limb"] is None for t in self.tasks):
            return jp.zeros(self.nworld, bool)
        result = contact_task_endpoint(data.qpos[:, :3], data.xmat[:, self.root_body], reference,
            jp.clip(moving, 0, 3), self.cold_frames["hand_points"][indices],
            self.cold_frames["hand_normals"][indices], self.cold_frames["foot_points"][indices],
            self.cold_frames["foot_rotations"][indices], self.task_data["target_positions"],
            self.task_data["target_normals"], self.target_rotations, self.ranges, self.motor_names, xp=jp)
        # This query never drives motors and cannot substitute for landing.
        return (moving >= 0) & result.valid & (result.valid_fraction == 1.)

    def _root_region(self, data):
        required = self.task_data["root_region_required"]
        delta = self.task_data["root_region_centers"]-data.qpos[:, :3]
        inside = jp.all(jp.isfinite(delta) & (jp.abs(delta) <= self.task_data["root_region_sizes"]), axis=1)
        return jp.where(required[:, None], delta, 0.), ~required | inside

    def _geometry_distances(self, data, moving):
        outside = jp.maximum(jp.abs(data.qpos[:, :3]-self.task_data["root_region_centers"])
            -self.task_data["root_region_sizes"], 0.)
        outside = jp.where(self.task_data["root_region_required"], jp.linalg.norm(outside, axis=1), 0.)
        anchor = data.xanchor[jp.arange(self.nworld), self._reach_joints[jp.clip(moving, 0, 3)]]
        hand = moving < 2
        target = self.task_data["target_positions"]+jp.where(hand[:, None], .04*self.task_data["target_normals"], 0.)
        distance = jp.linalg.norm(target-anchor, axis=1)
        outer = jp.where(hand, .58, .42+math.hypot(.4, .02)+math.hypot(.09, .025))
        excess = jp.maximum(distance-outer, 0.)+jp.where(hand, jp.maximum(.04-distance, 0.), 0.)
        op = self.task_data["operation_codes"]
        # Length margins are necessary diagnostics, not IK/ROM or contact evidence.
        relevant = (moving >= 0) & (op >= 1) & (op <= 4)
        return outside, jp.where(relevant, excess, 0.)

    def _metrics(self, endpoint, indices):
        n = self.nworld
        m = {name: jp.zeros(n) for name in ("duration_s", "valid_support_s", "stable_s", "ready_s",
            "source_window_s", "task_window_s", "separation_window_s", "landing_window_s", "episode_return",
            "target_distance_m", "applied_target_distance_m", "target_necessary_bound_m", "edge_window_s", "edge_window_max_s",
            "edge_min_sole_load_N", "edge_fraction_min", "edge_centroid_min")}
        m.update(reward_root_region_progress=jp.zeros(n), reward_reach_progress=jp.zeros(n))
        if self.reward_scale != 1.:
            m["raw_episode_return"] = jp.zeros(n)
        if self.train_only:
            m["terminal_failure_counts"] = jp.zeros((n, 15), jp.int32)
        if self.controller in (contact_task_brake.MODE, *contact_task_stance.MODES):
            m["positive_brake_ready"] = jp.zeros(n, bool)
        if self.controller in contact_task_stance.MODES:
            m.update(self._stance_metrics(endpoint, self._bank_qpos[indices, 7:], jp.zeros((n, 25))))
            m.update(sole_impedance_torque_Nm=jp.zeros((n, 25)), sole_impedance_enabled=jp.zeros((n, 2), bool),
                sole_impedance_force_world_N=jp.zeros((n, 2, 3)), sole_impedance_moment_world_Nm=jp.zeros((n, 2, 3)))
        for name in ("intervals", "source_ticks", "task_ticks", "separation_samples", "landing_samples", "phase", "edge_samples"):
            m[name] = jp.zeros(n, jp.int32)
        for name in ("source_separated", "task_qualified", "target_acquired", "target_necessary_feasible", "pending_release",
                     "edge_sample_valid", "edge_qualified"):
            m[name] = jp.zeros(n, bool)
        moving = jp.full(n, -1, jp.int32) if self._preparing else self.task_data["moving_codes"]
        feasible = self._target_endpoint_feasible(endpoint, self._bank_qpos[indices, 7:], indices, moving)
        delta, inside = self._root_region(endpoint)
        outside, excess = self._geometry_distances(endpoint, moving)
        m.update(target_reference_feasible=feasible, applied_target_reference_feasible=jp.zeros(n, bool),
            root_region_outside_distance_m=outside, reach_excess_m=excess,
            endpoint_target_reference_feasible=feasible, root_goal_delta_m=delta,
            root_half_size_m=self.task_data["root_region_sizes"], root_region_required=self.task_data["root_region_required"],
            applied_root_region_inside=jp.zeros(n, bool), endpoint_root_region_inside=inside)
        m.update(force_baseline_N=jp.zeros((n, 4)), force_ratios=jp.zeros((n, 4)),
            force_baseline_available=jp.zeros(n, bool), active_contacts=jp.zeros((n, 4), bool),
            current_hold_ids=jp.full((n, 4), -1, jp.int32),
            source_hold_ids=self._bank_contacts[indices], desired_hold_ids=self.task_data["desired_after_ids"],
            target_hold_ids=self.task_data["target_ids"], required_mask=self.task_data["required_mask"],
            contact_forces=jp.zeros((n, 4, 3)), raw_action=jp.zeros((n, self.action_size)),
            mapper_valid=jp.ones(n, bool), mapper_valid_fraction=jp.ones(n),
            mapper_target_reference=self._bank_qpos[indices, 7:],
            mapper_virtual_root_position=self._bank_qpos[indices, :3],
            previous_acceleration=jp.zeros((n, 25)),
            cached_mask=jp.zeros((n, 4), bool), cached_holds=jp.full((n, 4), -1, jp.int32),
            cached_grip_mode=jp.zeros(n, jp.int32),
            allocation_last_tick=jp.full(n, -ALLOCATION_PERIOD, jp.int32),
            feedforward_Nm=self._bank_feedforward[indices])
        for name in ("low", "high"):
            m[name+"_feedforward_Nm"] = self._bank_feedforward[indices]
            m[name+"_valid"] = jp.zeros(n, bool)
            m[name+"_calls"] = jp.zeros(n, jp.int32)
            m[name+"_residual"] = jp.zeros(n)
        for epoch in ("applied", "endpoint"):
            m[epoch+"_support_valid"] = jp.zeros(n, bool)
            m[epoch+"_assembled_contacts"] = jp.zeros((n, 4), jp.int32)
            m[epoch+"_sole_normal_load_N"] = jp.zeros((n, 2))
            m[epoch+"_forces_N"] = jp.zeros((n, 4, 3))
            m[epoch+"_source_gap_m"] = jp.zeros((n, 4))
        # Five measured phases, no conditioning on successful motion. All failed
        # intervals contribute torque, work, jerk, force/slip and edge statistics.
        for name, shape in (("phase_duration_s", (5,)), ("phase_group_torque_squared_Nm2_s", (5, 4)),
                ("phase_work_J", (5,)), ("phase_jerk_squared_rad2_s5", (5,)),
                ("phase_peak_torque_Nm", (5, 4)), ("phase_saturation_s", (5, 25)),
                ("phase_force_impulse_Ns", (5, 4, 3)), ("phase_slip_integral_m", (5, 2)),
                ("phase_applied_force_impulse_Ns", (5, 4, 3)),
                ("phase_edge_fraction_integral_s", (5, 2, 4)), ("phase_edge_available_s", (5, 2)),
                ("phase_applied_edge_fraction_integral_s", (5, 2, 4)), ("phase_applied_edge_available_s", (5, 2)),
                ("motor_torque_squared_Nm2_s", (25,)), ("motor_saturation_s", (25,))):
            m[name] = jp.zeros((n, *shape))
        return dict(m, **self._camera_metrics(endpoint))

    def _camera_metrics(self, endpoint):
        radius = jp.sum(jp.abs(self.sizes), axis=1)[None, :, None]
        low = jp.min(jp.where(self.visible_actor[None, :, None], endpoint.geom_xpos-radius, jp.inf), axis=1)
        high = jp.max(jp.where(self.visible_actor[None, :, None], endpoint.geom_xpos+radius, -jp.inf), axis=1)
        back = endpoint.geom_xpos[:, self.back_geom]-endpoint.geom_xmat[:, self.back_geom, :, 1]*self.sizes[self.back_geom, 1]
        points = jp.concatenate((back[:, None], endpoint.xpos[:, self.root_body, None],
            endpoint.site_xpos[:, self.effectors]), axis=1)
        return dict(actor_bounds_min_world_m=jp.minimum(low, jp.min(points, axis=1)),
            actor_bounds_max_world_m=jp.maximum(high, jp.max(points, axis=1)), landmarks_world_m=points)

    def _stance_metrics(self, endpoint, reference, rate):
        return dict(actual_forward_qacc=endpoint.qacc,
            foot_geom_centers_world_m=endpoint.geom_xpos[:, self.effector_geoms[2:]],
            foot_geom_rotations=endpoint.geom_xmat[:, self.effector_geoms[2:]],
            reference=reference, reference_rate=rate,
            tracking_error_rad=reference-endpoint.qpos[:, 7:],
            tracking_rate_error_rad_s=rate-endpoint.qvel[:, 6:])

    def _make_state(self, indices, keys, episodes, *, prepared):
        cold = self._bank_qpos[indices]
        data = self._blank_data.replace(qpos=self._prepared["qpos"][indices] if prepared else cold,
            qvel=self._prepared["qvel"][indices] if prepared else jp.zeros((self.nworld, 31)),
            eq_active=self._prepared["eq_active"][indices] if prepared else self._bank_equalities[indices],
            ctrl=self._prepared["ctrl"][indices] if prepared else self._bank_preload[indices]/self.gear)
        base = GpuClimbingEnv._empty(self)
        assigned = self._bank_contacts[indices]
        moving = jp.full(self.nworld, -1, jp.int32) if self._preparing else self.task_data["moving_codes"]
        goals = assigned if self._preparing else self.task_data["target_ids"]
        s = ContactTaskState(*base)._replace(data=data, reference=cold[:, 7:], assigned=assigned,
            source=assigned, goals=goals, moving=moving, admitted=jp.full(self.nworld, prepared, bool),
            stamina=self._prepared["stamina"][indices] if prepared else jp.ones((self.nworld, 2)),
            start_index=indices, key=keys, episode=episodes,
            commands=jp.zeros((self.nworld, 9)).at[:, 7].set(1.))
        endpoint = self.forward(data)
        s = s._replace(metrics=self._metrics(endpoint, indices))
        return self._observe(s, endpoint, self.measure(endpoint, assigned, goals, moving))

    def _prepare_starts(self):
        seeds = {k: [] for k in ("qpos", "qvel", "eq_active", "ctrl", "stamina")}
        reports = []
        keys = jax.random.split(jax.random.PRNGKey(self.seed), self.nworld)
        def prepare(s):
            def interval(s, _):
                candidate = self._native(s, jp.zeros((self.nworld, 26)))
                return self._select(s.done, candidate, s), None
            return jax.lax.scan(interval, s, None, length=PREPARATION_INTERVALS)[0]
        run = jax.jit(prepare)
        for offset in range(0, len(self.starts), self.nworld):
            count = min(self.nworld, len(self.starts)-offset)
            indices = jp.minimum(offset+jp.arange(self.nworld), len(self.starts)-1)
            seed = run(self._make_state(indices, keys, jp.zeros(self.nworld, jp.int32), prepared=False))
            jax.block_until_ready(seed)
            endpoint = self.forward(seed.data)
            sample = self.measure(endpoint, seed.source, seed.source, seed.moving)
            valid = (jp.all(self._support_parts(sample, seed.source, seed.stamina,
                self._gap(endpoint, seed.source)), axis=1)
                & self._sample_valid(sample) & self._stable(endpoint) & (seed.ready_ticks >= 250)
                & (seed.ticks == PREPARATION_INTERVALS) & ~seed.done & ~seed.operational_abort
                & jp.all(seed.reference == self._bank_qpos[indices, 7:], axis=1))
            for name in seeds:
                seeds[name].append((seed.stamina if name == "stamina" else getattr(seed.data, name))[:count])
            for world in range(count):
                reports.append(dict(id=self.starts[offset+world]["id"], prep_valid=bool(valid[world]),
                    native_intervals=int(seed.ticks[world]), readiness_s=float(seed.ready_ticks[world]*self.dt),
                    failure=int(seed.failure[world]), operational_abort=bool(seed.operational_abort[world]),
                    actual_hand_active=np.asarray(sample.hand_active[world]).tolist(),
                    actual_hand_rows=np.asarray(sample.hand_rows[world]).tolist(),
                    actual_hand_holds=np.asarray(sample.hand_hold[world]).tolist(),
                    actual_foot_force_N=np.asarray(sample.foot_force[world]).tolist(),
                    dynamic_qualified=False))
        self._prepared = {k: jp.concatenate(v, axis=0) for k, v in seeds.items()}
        self.prep_report = reports
        self.prep_valid = np.asarray([r["prep_valid"] for r in reports], bool)

    def validate_preparation(self):
        rejected = [r["id"] for r in self.prep_report if not r["prep_valid"]]
        if rejected:
            raise ValueError("GPU contact-task preparation rejected starts (not filtered): "+", ".join(rejected))
        return self.prep_report

    def _validated_reset(self):
        self.validate_preparation()
        return self._compiled_reset()

    def _sample_reset(self, keys, episodes):
        pairs = jax.vmap(jax.random.split)(keys)
        choice = jax.vmap(lambda k: jax.random.randint(k, (), 0, len(self._reset_pool)))(pairs[:, 1])
        return self._make_state(self._reset_pool[choice], pairs[:, 0], episodes, prepared=True)

    def _reset(self):
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(self.seed), i))(jp.arange(self.nworld))
        return self._sample_reset(keys, jp.zeros(self.nworld, jp.int32))

    def _reset_done(self, s):
        mask = s.done & ~s.operational_abort
        after = jax.lax.cond(jp.any(mask), lambda _: self._select(mask, s,
            self._sample_reset(s.key, s.episode+1)), lambda _: s, None)
        if self.train_only:
            # Preserve the actual terminal failure before episode metrics reset.
            counts = s.metrics["terminal_failure_counts"]+jax.nn.one_hot(s.failure, 15, dtype=jp.int32)*(
                mask & (s.failure > 0))[:, None]
            after = after._replace(metrics=dict(after.metrics, terminal_failure_counts=counts))
        return after

    def _select(self, mask, original, replacement):
        # Warp pools are shared scratch; never tree-select the data owner.
        data = jax.vmap(lambda done, a, b: a.where(done, b))(mask, original.data, replacement.data)
        fields = {name: jax.tree.map(lambda a, b: jp.where(
            mask.reshape((self.nworld,)+(1,)*(a.ndim-1)), b, a),
            getattr(original, name), getattr(replacement, name))
            for name in ContactTaskState._fields if name != "data"}
        return original._replace(data=data, **fields)

    def action_masks(self, s):
        return jp.zeros((self.nworld, 4, len(self.holds)), bool)

    def _allocation_contacts(self, s, pre, sample, grip):
        # Current identities, not the intended source/target configuration.
        feet = jp.argmax(sample.foot_force, axis=2)
        contacts = jp.concatenate((sample.hand_hold, feet), axis=1)
        active = self._support_parts(sample, contacts, s.stamina, self._gap(pre, contacts))
        pending = (s.admitted & (s.moving >= 0) & (s.moving < 2) & (grip < -.5))
        selected = jp.arange(4)[None] == s.moving[:, None]
        return contacts, active & ~(pending[:, None] & selected), pending

    def _refresh_feedforward(self, s, grip):
        pre = self.forward(s.data)
        sample = self.measure(pre, s.assigned, s.goals, s.moving)
        contacts, high, pending = self._allocation_contacts(s, pre, sample, grip)
        old = s.metrics
        grip_mode = jp.where(grip < -.5, -1, jp.where(grip > .5, 1, 0))
        changed = (jp.any(high != old["cached_mask"], axis=1)
            | jp.any(contacts != old["cached_holds"], axis=1) | (pending != old["pending_release"])
            | (grip_mode != old["cached_grip_mode"]))
        due = ~s.done & ~s.operational_abort & (changed | (s.ticks-old["allocation_last_tick"] >= ALLOCATION_PERIOD))
        def refresh(_):
            n, world = self.nworld, jp.arange(self.nworld)[:, None]
            holds = jp.maximum(contacts, 0)
            feet = self.effector_geoms[2:]
            count = sample.foot_point_count[world, jp.arange(2), holds[:, 2:]]
            mean = sample.foot_points[world, jp.arange(2), holds[:, 2:]]
            local = sample.foot_patch[:, :, :3]*self.sizes[feet]
            cop = pre.geom_xpos[:, feet]+jp.einsum("nfij,nfj->nfi", pre.geom_xmat[:, feet], local)
            pressure = ((sample.foot_patch[:, :, 7] > 0.) & jp.isfinite(sample.foot_patch[:, :, 7])
                & (sample.sole_normal_load > 5.) & jp.isfinite(sample.sole_normal_load))
            # Explicit, observable fallback: an actual admissible contact mean,
            # never a hold center. Inactive blocks use finite cold FK only.
            measured = jp.where(pressure[:, :, None], cop, mean)
            if self.controller in contact_task_stance.MODES and not self._preparing:
                measured = mean
            geometry_feet = (count > 0.) & jp.isfinite(count) & jp.all(jp.isfinite(measured), axis=2)
            bodies = jp.concatenate((self.effector_bodies[2:], self.effector_bodies[:2]))
            body_jac = point_jacobians(self.dof_ancestors[None], pre.cdof, pre.xipos,
                pre.subtree_com[:, self.body_root_ids])
            gravity = jp.asarray(self.native.opt.gravity, jp.float32)
            bias = -jp.einsum("nbid,b,i->nd", body_jac, self.body_mass, gravity)
            rotations = self.foot_surface_rotations[holds[:, 2:]]
            friction = jp.minimum(1.8, self.hold_friction[holds[:, 2:]])
            caps = self.grip_capacity*self.quality[holds[:, :2]]*s.stamina
            m = dict(old)
            for name in ("low", "high"):
                active = high if name == "high" else high & ~(jp.arange(4)[None] == s.moving[:, None])
                mask = active[:, jp.asarray(ALLOCATOR_ORDER)]
                points = jp.concatenate((jp.where(active[:, 2:, None], measured,
                    self.cold_frames["foot_points"][s.start_index]), pre.site_xpos[:, self.effectors[:2]]), axis=1)
                jac = point_jacobians(self.dof_ancestors[None, bodies], pre.cdof, points,
                    pre.subtree_com[:, self.body_root_ids[bodies]])
                rows = jp.transpose(jac, (0, 3, 1, 2)).reshape(n, 31, 12)
                rows = jp.where(jp.repeat(mask, 3, axis=1)[:, None], rows, 0.)
                geometry = (self._sample_valid(sample) & jp.all(geometry_feet | ~active[:, 2:], axis=1)
                    & jp.all(jp.isfinite(rows), axis=(1, 2)) & jp.all(jp.isfinite(bias), axis=1)
                    & jp.all(jp.isfinite(rotations), axis=(1, 2, 3))
                    & jp.all(jp.isfinite(friction) & (friction > 0.), axis=1)
                    & jp.all((jp.isfinite(caps) & (caps > 0.)) | ~active[:, :2], axis=1))
                nf = jp.sum(mask[:, :2], axis=1, keepdims=True)
                nh = jp.sum(mask[:, 2:], axis=1, keepdims=True)
                foot_share = jp.where(nh > 0, .8, 1.)*mask[:, :2]/jp.maximum(nf, 1)
                hand_share = jp.where(nf > 0, .2, 1.)*mask[:, 2:]/jp.maximum(nh, 1)
                nominal = (jp.concatenate((foot_share, hand_share), axis=1)[:, :, None]*(-self.mass*gravity)).reshape(n, 12)
                enabled = due & geometry
                def one(inputs):
                    def solve(_):
                        ff, valid, _, residual, iterations = allocate(*inputs[:-1], True)
                        return ff, valid, residual.astype(jp.float32), iterations
                    return jax.lax.cond(inputs[-1], solve, lambda _: (jp.zeros(25, jp.float32),
                        jp.asarray(False), jp.asarray(0., jp.float32), jp.asarray(0, jp.int32)), None)
                ff, valid, residual, _ = jax.lax.map(one, (rows[:, :6], bias[:, :6], nominal,
                    rotations, friction, jp.where(active[:, :2], caps, 1.), rows[:, 6:], bias[:, 6:],
                    jp.broadcast_to(self.gear, (n, 25)), mask, enabled))
                valid &= geometry & jp.all(jp.isfinite(ff) & (jp.abs(ff) <= self.gear), axis=1)
                # Invalid old plans may not survive a topology change as authority.
                m[name+"_feedforward_Nm"] = jp.where(due[:, None], jp.where(valid[:, None], ff, 0.), old[name+"_feedforward_Nm"])
                m[name+"_valid"] = jp.where(due, valid, old[name+"_valid"])
                m[name+"_residual"] = jp.where(due, jp.where(geometry, residual, jp.nan), old[name+"_residual"])
                m[name+"_calls"] = old[name+"_calls"]+enabled.astype(jp.int32)
            m.update(cached_mask=jp.where(due[:, None], high, old["cached_mask"]),
                cached_holds=jp.where(due[:, None], contacts, old["cached_holds"]),
                cached_grip_mode=jp.where(due, grip_mode, old["cached_grip_mode"]),
                pending_release=jp.where(due, pending, old["pending_release"]),
                allocation_last_tick=jp.where(due, s.ticks, old["allocation_last_tick"]))
            return s._replace(metrics=m)
        return jax.lax.cond(jp.any(due), refresh, lambda _: s, None)

    def _feedforward(self, s):
        m, f = s.metrics, s.support_fraction[:, None]
        ff = (1.-f)*jp.where(f < 1., m["low_feedforward_Nm"], 0.)+f*jp.where(f > 0., m["high_feedforward_Nm"], 0.)
        if self._preparing:
            blend = jp.clip(s.ticks*self.dt/.2, 0., 1.)
            blend = blend*blend*(3.-2.*blend)
            ff = (1.-blend[:, None])*self._bank_preload[s.start_index]+blend[:, None]*ff
        return ff

    def motor_control(self, s, pre, measurement, ref, rate, action, admitted):
        f, m = s.support_fraction, s.metrics
        valid = ((f >= 1.) | m["low_valid"]) & ((f <= 0.) | m["high_valid"])
        velocity_scale = self.bank["controller"]["reference_velocity_scale"]
        control = jp.clip((self.kp*(ref-s.data.qpos[:, 7:])
            + self.kd*(velocity_scale*rate-s.data.qvel[:, 6:])+self._feedforward(s))/self.gear, -1., 1.)
        if self.controller in contact_task_stance.MODES and not self._preparing:
            correction = m["sole_impedance_torque_Nm"]
            control = jp.clip((self.kp*(ref-s.data.qpos[:, 7:])
                + self.kd*(velocity_scale*rate-s.data.qvel[:, 6:])+self._feedforward(s)+correction)/self.gear, -1., 1.)
            valid &= jp.all(jp.isfinite(correction), axis=1)
        return control, f, valid

    def _stance_support_torque(self, s, pre, sample):
        """World END impedance mapped to the original 25 motor DOFs, never root."""
        bodies = self.effector_bodies[2:]
        ancestors = self.dof_ancestors[None, bodies]
        points = pre.site_xpos[:, self.effectors[2:]]
        jv = point_jacobians(ancestors, pre.cdof, points, pre.subtree_com[:, self.body_root_ids[bodies]])
        jr = jp.swapaxes(pre.cdof[:, None, :, :3]*ancestors[..., None], -1, -2)
        velocity = jp.einsum("nfid,nd->nfi", jv, pre.qvel)
        omega = jp.einsum("nfid,nd->nfi", jr, pre.qvel)
        contacts = jp.concatenate((sample.hand_hold, jp.argmax(sample.foot_force, axis=2)), axis=1)
        support = self._support_parts(sample, contacts, s.stamina, self._gap(pre, contacts))[:, 2:]
        mask = (support & self._sample_valid(sample)[:, None] & s.admitted[:, None]
            & jp.isfinite(sample.sole_normal_load) & (sample.sole_normal_load > 5.)
            & (s.moving[:, None] != jp.arange(2)+2) & (s.metrics["raw_action"][:, 9:10] > .5)
            & ~s.done[:, None] & ~s.operational_abort[:, None] & (not self._preparing))
        force, moment = contact_task_stance.support_wrench(points, self.cold_frames["foot_points"][s.start_index],
            pre.geom_xmat[:, self.effector_geoms[2:]], self.cold_frames["foot_rotations"][s.start_index],
            velocity, omega, mask, xp=jp)
        # Include root velocity in damping, but discard ALL root Jacobian columns
        # when mapping the requested wrench to actual motor torque.
        motor_jv = jp.where(mask[..., None, None], jv[..., 6:], 0.)
        motor_jr = jp.where(mask[..., None, None], jr[..., 6:], 0.)
        torque = jp.einsum("nfid,nfi->nd", motor_jv, force)+jp.einsum("nfid,nfi->nd", motor_jr, moment)
        return torque, dict(sole_impedance_torque_Nm=torque, sole_impedance_enabled=mask,
            sole_impedance_force_world_N=force, sole_impedance_moment_world_Nm=moment)

    def _reference_action(self, action):
        return action*self.action_scale

    def integrate_commands(self, command, raw, state):
        rates = jp.asarray([.025, .015, .02, .1, .35, .015, .015, -.5, 0.])
        return jp.clip(command+self.dt*raw[:, :9]*rates,
            jp.asarray([-.1, -.05, -.08, -.2, 0., 0., -.04, 0., -1.]),
            jp.asarray([.1, .05, .08, .2, 1., .03, .04, 1., 1.]))

    def _native(self, s, action):
        if self._preparing:
            decoded = jp.zeros((self.nworld, 26))
            s = self._refresh_feedforward(s, jp.zeros(self.nworld))
        else:
            if action.shape != (self.nworld, self.action_size):
                raise ValueError("Actor shape differs from the declared controller ABI")
            finite = jp.all(jp.isfinite(action), axis=1)
            raw = jp.clip(jp.nan_to_num(action), -1., 1.)
            op = self.task_data["operation_codes"]
            can_grip = ((op == OPERATIONS.index("release")) | (op == OPERATIONS.index("transfer"))) & (s.moving < 2) & (s.moving >= 0)
            command = s.commands
            if self.controller in ("task_space", contact_task_brake.MODE, *contact_task_stance.MODES):
                command = self.integrate_commands(command, raw, s)
                if self.controller in (contact_task_stance.TARGET_MODE, contact_task_stance.REACH_MODE):
                    command = command.at[:, 7].set(contact_task_stance.integrate_support_target(
                        s.commands[:, 7], raw[:, 7], self.dt, xp=jp))
                command = command.at[:, 8].set(jp.where(can_grip, raw[:, 8], 0.))
                rest = s.moving < 0
                command = command.at[:, 4:7].set(jp.where(rest[:, None], 0., command[:, 4:7]))
                command = command.at[:, 7].set(jp.where(rest, 1., command[:, 7]))
                indices = s.start_index
                # Rest has no selected limb; this zero-progress hand carrier
                # lets the shared mapper retain all four cold END constraints.
                moving = jp.maximum(s.moving, 0)
                mapper = contact_task_requests
                options = {}
                if self.controller in (contact_task_brake.MODE, *contact_task_stance.MODES):
                    mapper = contact_task_stance.stance_requests if self.controller in contact_task_stance.MODES else contact_task_brake.brake_requests
                    if self.controller == contact_task_stance.REACH_MODE:
                        mapper = contact_task_stance.reach_requests
                    pre = self.forward(s.data)
                    options = dict(root_position=pre.qpos[:, :3], root_rotation=pre.xmat[:, self.root_body], brake=raw[:, 9])
                result = mapper(self._bank_qpos[indices], s.reference, command, moving,
                    self.cold_frames["hand_points"][indices], self.cold_frames["hand_normals"][indices],
                    self.cold_frames["foot_points"][indices], self.cold_frames["foot_rotations"][indices],
                    jp.where(rest[:, None], self.cold_frames["hand_points"][indices, 0], self.task_data["target_positions"]),
                    jp.where(rest[:, None], self.cold_frames["hand_normals"][indices, 0], self.task_data["target_normals"]),
                    self.target_rotations, self.ranges, self.motor_names,
                    reference_tau_s=self.reference_tau_s, action_scale=self.action_scale, xp=jp, **options)
                requests, valid = result.motor_requests, result.valid & finite
                m = dict(s.metrics, mapper_valid=valid, mapper_valid_fraction=result.valid_fraction,
                    mapper_target_reference=result.target_reference, mapper_virtual_root_position=result.virtual_root_position)
            else:
                requests, valid = raw[:, :25], finite
                foot = s.moving >= 2
                command = command.at[:, 7].set(jp.where(foot,
                    jp.clip(command[:, 7]-.5*self.dt*raw[:, 25], 0., 1.), 1.))
                command = command.at[:, 8].set(jp.where(can_grip, raw[:, 25], 0.))
                m = dict(s.metrics, mapper_valid=valid, mapper_valid_fraction=jp.ones(self.nworld))
            requests = requests.at[:, 0].set(jp.where(valid, requests[:, 0], jp.nan))
            s = s._replace(commands=command, support_fraction=command[:, 7], metrics=dict(m, raw_action=raw))
            s = self._refresh_feedforward(s, command[:, 8])
            decoded = jp.concatenate((requests, command[:, 8:9]), axis=1)
        s = s._replace(metrics=dict(s.metrics, feedforward_Nm=self._feedforward(s)))
        if self.controller in contact_task_stance.MODES and not self._preparing:
            pre = self.forward(s.data)
            sample = self.measure(pre, s.assigned, s.goals, s.moving)
            _, sole = self._stance_support_torque(s, pre, sample)
            s = s._replace(metrics=dict(s.metrics, **sole))
        return GpuClimbingEnv._native(self, s, decoded)

    def _native_transition(self, previous, current, pre, applied, endpoint, end):
        n, dt, old = self.nworld, self.dt, previous.metrics
        world, limbs = jp.arange(n), jp.arange(4)
        moving = previous.moving
        selected = limbs[None] == moving[:, None]
        index = jp.maximum(moving, 0)
        op = self.task_data["operation_codes"]
        required = jp.ones((n, 4), bool) if self._preparing else self.task_data["required_mask"]
        # Applied forces belong to PRE geometry, not the integrated data caches.
        gaps = (self._gap(pre, previous.source), self._gap(endpoint, previous.source))
        av = self._support_parts(applied, previous.source, current.stamina, gaps[0])
        ev = self._support_parts(end, previous.source, current.stamina, gaps[1])
        a_valid = jp.all(av | ~required, axis=1) & self._sample_valid(applied)
        e_valid = jp.all(ev | ~required, axis=1) & self._sample_valid(end)
        valid = a_valid & e_valid
        stable = self._stable(current.data) & self._stable(endpoint)
        ready = valid & stable
        ready_ticks = jp.where(ready, jp.where(previous.ready_previous, previous.ready_ticks+1, 0), 0)
        clear_parts = []
        loads = []
        for sample, gap in zip((applied, end), gaps):
            normal = jp.sum(sample.foot_force, axis=2)
            resultant = jp.linalg.norm(sample.external_world, axis=2)
            hands_clear = ((sample.hand_active == 0) & (sample.hand_rows == 0)
                & jp.isfinite(sample.hand_load) & (sample.hand_load >= 0.) & (sample.hand_load <= 1.))
            feet_clear = (jp.isfinite(normal) & (normal >= 0.) & (normal <= 1.)
                & jp.isfinite(sample.sole_normal_load) & (sample.sole_normal_load >= 0.) & (sample.sole_normal_load <= 1.))
            clear_parts.append((sample.assembled_contacts == 0) & (gap > .0002) & jp.isfinite(gap)
                & jp.isfinite(resultant) & (resultant <= 1.) & jp.concatenate((hands_clear, feet_clear), axis=1))
            loads.append(jp.concatenate((sample.hand_load, normal), axis=1))
        released = jp.all((clear_parts[0] & clear_parts[1]) | ~selected, axis=1) & (moving >= 0)
        separated = old["source_separated"] | released
        baseline = jp.where((old["intervals"] == 0)[:, None], loads[0], old["force_baseline_N"])
        force_valid = jp.isfinite(baseline) & (baseline > 0.)
        force_valid &= jp.isfinite(loads[0]) & jp.isfinite(loads[1]) & (loads[0] >= 0.) & (loads[1] >= 0.)
        ratios = jp.where(force_valid, jp.maximum(loads[0], loads[1])/jp.maximum(baseline, 1e-12), jp.nan)
        baseline_available = force_valid[world, index] & (moving >= 0)
        source_ready = jp.all(av & ev, axis=1) & ready
        source_ticks = jp.where(source_ready, old["source_ticks"]+1, 0)
        separation_samples = jp.where(released & ready, old["separation_samples"]+1, 0)
        goal_positions = endpoint.site_xpos[world[:, None], self.hold_sites[limbs, previous.goals]]
        distance = jp.linalg.norm(endpoint.site_xpos[:, self.effectors]-goal_positions, axis=2)[world, index]
        a_goal_positions = pre.site_xpos[world[:, None], self.hold_sites[limbs, previous.goals]]
        a_distance = jp.linalg.norm(pre.site_xpos[:, self.effectors]-a_goal_positions, axis=2)[world, index]
        a_target = self._support_parts(applied, previous.goals, current.stamina, self._gap(pre, previous.goals))
        e_target = self._support_parts(end, previous.goals, current.stamina, self._gap(endpoint, previous.goals))
        landed = ((a_target & e_target)[world, index] & separated & (moving >= 0)
            & (jp.maximum(a_distance, distance) <= self.task_data["target_tolerances"]))
        # Loading tracks actual target/required contacts, independent of stability
        # or root-region acquisition. Its first admitted sample has zero duration.
        landing_samples = jp.where(landed & valid, old["landing_samples"]+1, 0)
        landing_time = jp.maximum(landing_samples-1, 0)*dt
        # Retain the old sphere only as a diagnostic, never as a task goal or
        # full-endpoint certificate. The query below uses the actual root SO(3).
        bound_distance = jp.linalg.norm(self.task_data["target_positions"]-self._bank_qpos[previous.start_index, :3], axis=1)
        necessary = (moving >= 0) & jp.isfinite(bound_distance) & (bound_distance <= 1.1)
        a_feasible = self._target_endpoint_feasible(pre, previous.reference, previous.start_index, moving)
        e_feasible = self._target_endpoint_feasible(endpoint, current.reference, previous.start_index, moving)
        feasible = a_feasible & e_feasible
        _, a_inside = self._root_region(pre)
        root_delta, e_inside = self._root_region(endpoint)
        outside, excess = self._geometry_distances(endpoint, moving)
        relief = baseline_available & (ratios[world, index] <= .5)
        release_ratio_met = (baseline_available & jp.isfinite(ratios[world, index])
            & (ratios[world, index] <= self.task_data["desired_force_ratios"]))
        goal = jp.where((op == 0) | (op == 5), source_ready,
            jp.where(op == 1, source_ready & feasible,
            jp.where(op == 2, source_ready & relief & feasible,
            jp.where(op == 3, released & ready & feasible & release_ratio_met, landed & ready))))
        goal &= a_inside & e_inside
        if self._preparing:
            goal = source_ready
        task_ticks = jp.where(goal, old["task_ticks"]+1, 0)
        window = jp.maximum(task_ticks-1, 0)*dt
        task_window = window >= self.task_data["stable_windows"]
        load_qualified = (moving < 2) | (landing_time >= 2.)
        acquired = (moving < 2) | (landing_time >= .1)
        # The final stable task window runs concurrently, not after 2s of loading.
        qualified = task_window & (ready_ticks*dt >= .5)
        qualified &= (op != 4) | (landed & separated & acquired & load_qualified)
        torque = current.data.qfrc_actuator[:, 6:]
        failure = jp.where(current.failure == 9, 0, current.failure)
        failure = jp.where((failure == 0) & (~valid | ~jp.all(jp.isfinite(torque), axis=1)), 13, failure)
        horizon = current.ticks >= self.horizon_ticks
        if self._preparing:
            success = jp.zeros(n, bool)
        else:
            failure = jp.where((failure == 0) & horizon & ~qualified, 14, failure)
            success = qualified & (horizon | self.task_data["event_completion"] | (op == 4)) & (failure == 0) & ~current.operational_abort
        qualified &= (failure == 0) & ~current.operational_abort
        phase = jp.where(qualified, 4, jp.where(landed, 3, jp.where(released, 2, jp.where(relief & valid, 1, 0))))
        p = jax.nn.one_hot(phase, 5)
        groups = jp.stack((self.upper_mask, self.leg_mask, self.waist_mask, jp.ones(25, bool)))
        squared = jp.einsum("nm,gm->ng", jp.square(torque), groups)
        peaks = jp.max(jp.where(groups[None], jp.abs(torque[:, None]), 0.), axis=2)
        acceleration = (endpoint.qvel[:, 6:]-previous.data.qvel[:, 6:])/dt
        jerk = jp.where((old["intervals"] > 0)[:, None], (acceleration-old["previous_acceleration"])/dt, 0.)
        velocity_scale = self.bank["controller"]["reference_velocity_scale"]
        requested = (self.kp*(current.reference-previous.data.qpos[:, 7:])
            + self.kd*(velocity_scale*current.rate-previous.data.qvel[:, 6:])+old["feedforward_Nm"])
        if self.controller in contact_task_stance.MODES and not self._preparing:
            requested = requested+old["sole_impedance_torque_Nm"]
        saturation = jp.abs(requested) >= self.gear
        work = current.work-previous.work
        ids = jp.concatenate((end.hand_hold, jp.argmax(end.foot_force, axis=2)), axis=1)
        active = self._support_parts(end, ids, current.stamina, self._gap(endpoint, ids))
        m = dict(old, intervals=old["intervals"]+1, duration_s=old["duration_s"]+dt,
            valid_support_s=old["valid_support_s"]+dt*valid, stable_s=old["stable_s"]+dt*stable,
            ready_s=old["ready_s"]+dt*ready, source_ticks=source_ticks, task_ticks=task_ticks,
            separation_samples=separation_samples, landing_samples=landing_samples,
            landing_window_s=landing_time, target_acquired=landed & valid & acquired,
            source_window_s=jp.maximum(source_ticks-1, 0)*dt, task_window_s=window,
            separation_window_s=jp.maximum(separation_samples-1, 0)*dt, source_separated=separated,
            task_qualified=qualified, phase=phase, force_baseline_N=baseline, force_ratios=ratios,
            force_baseline_available=baseline_available, target_distance_m=jp.where(moving >= 0, distance, 0.),
            applied_target_distance_m=jp.where(moving >= 0, a_distance, 0.),
            target_necessary_bound_m=bound_distance, target_necessary_feasible=necessary,
            target_reference_feasible=feasible, applied_target_reference_feasible=a_feasible,
            endpoint_target_reference_feasible=e_feasible, root_goal_delta_m=root_delta,
            root_region_outside_distance_m=outside, reach_excess_m=excess,
            applied_root_region_inside=a_inside, endpoint_root_region_inside=e_inside,
            current_hold_ids=jp.where(active, ids, -1), active_contacts=active, contact_forces=end.external_world,
            applied_support_valid=a_valid, endpoint_support_valid=e_valid,
            previous_acceleration=acceleration,
            phase_duration_s=old["phase_duration_s"]+dt*p,
            phase_group_torque_squared_Nm2_s=old["phase_group_torque_squared_Nm2_s"]+dt*p[:, :, None]*squared[:, None],
            phase_peak_torque_Nm=jp.maximum(old["phase_peak_torque_Nm"], p[:, :, None]*peaks[:, None]),
            phase_work_J=old["phase_work_J"]+p*work[:, None],
            phase_jerk_squared_rad2_s5=old["phase_jerk_squared_rad2_s5"]+dt*p*jp.sum(jp.square(jerk), axis=1)[:, None],
            phase_saturation_s=old["phase_saturation_s"]+dt*p[:, :, None]*saturation[:, None],
            phase_force_impulse_Ns=old["phase_force_impulse_Ns"]+dt*p[:, :, None, None]*end.external_world[:, None],
            phase_applied_force_impulse_Ns=old["phase_applied_force_impulse_Ns"]+dt*p[:, :, None, None]*applied.external_world[:, None],
            phase_slip_integral_m=old["phase_slip_integral_m"]+dt*p[:, :, None]*jp.maximum(
                jp.max(applied.foot_slip, axis=2), jp.max(end.foot_slip, axis=2))[:, None],
            phase_edge_fraction_integral_s=old["phase_edge_fraction_integral_s"]+dt*p[:, :, None, None]*end.foot_patch[:, None, :, 3:7]*end.foot_patch[:, None, :, 7:8],
            phase_edge_available_s=old["phase_edge_available_s"]+dt*p[:, :, None]*end.foot_patch[:, None, :, 7],
            phase_applied_edge_fraction_integral_s=old["phase_applied_edge_fraction_integral_s"]+dt*p[:, :, None, None]*applied.foot_patch[:, None, :, 3:7]*applied.foot_patch[:, None, :, 7:8],
            phase_applied_edge_available_s=old["phase_applied_edge_available_s"]+dt*p[:, :, None]*applied.foot_patch[:, None, :, 7],
            motor_torque_squared_Nm2_s=old["motor_torque_squared_Nm2_s"]+dt*jp.square(torque),
            motor_saturation_s=old["motor_saturation_s"]+dt*saturation)
        if self.controller in (contact_task_brake.MODE, *contact_task_stance.MODES):
            m["positive_brake_ready"] = old["positive_brake_ready"] | (
                feasible & ready & (jp.maximum(source_ticks-1, 0)*dt >= .5) & (not self._preparing))
        if self.controller in contact_task_stance.MODES:
            m.update(self._stance_metrics(endpoint, current.reference, current.rate))
        for epoch, sample, gap in zip(("applied", "endpoint"), (applied, end), gaps):
            m[epoch+"_assembled_contacts"] = sample.assembled_contacts
            m[epoch+"_sole_normal_load_N"] = sample.sole_normal_load
            m[epoch+"_forces_N"] = sample.external_world
            m[epoch+"_source_gap_m"] = gap
        probe = self.bank.get("edge_probe")
        if probe is not None and not self._preparing:
            foot = LIMBS.index(probe["limb"])-2
            side = probe["side"]
            band = 5 if side == "medial" else 6
            sign = (1. if foot == 0 else -1.)*(1. if side == "medial" else -1.)
            load = jp.minimum(applied.sole_normal_load[:, foot], end.sole_normal_load[:, foot])
            fraction = jp.minimum(applied.foot_patch[:, foot, band], end.foot_patch[:, foot, band])
            centroid = jp.minimum(sign*applied.foot_patch[:, foot, 0], sign*end.foot_patch[:, foot, 0])
            available = ((applied.foot_patch[:, foot, 7] > 0.) & (end.foot_patch[:, foot, 7] > 0.))
            finite = jp.all(jp.isfinite(applied.foot_patch[:, foot]), axis=1)
            finite &= jp.all(jp.isfinite(end.foot_patch[:, foot]), axis=1) & jp.isfinite(load)
            all_four = jp.all(av & ev, axis=1) & valid & stable
            edge_ok = (all_four & available & finite & (load >= .15*self.mass*9.81)
                & (fraction >= .70) & (centroid >= .5))
            edge_samples = jp.where(edge_ok, old["edge_samples"]+1, 0)
            edge_window = jp.maximum(edge_samples-1, 0)*dt
            m.update(edge_samples=edge_samples, edge_sample_valid=edge_ok, edge_window_s=edge_window,
                edge_window_max_s=jp.maximum(old["edge_window_max_s"], edge_window),
                edge_qualified=(edge_window >= .5) & ((failure == 0) | (failure == 14)) & ~current.operational_abort)
            for name, value in (("edge_min_sole_load_N", load), ("edge_fraction_min", fraction),
                                ("edge_centroid_min", centroid)):
                m[name] = jp.where(edge_ok, jp.where(old["edge_samples"] > 0, jp.minimum(old[name], value), value), 0.)
        m.update(self._camera_metrics(endpoint))
        prior_distance = jp.linalg.norm(pre.site_xpos[:, self.effectors]-goal_positions, axis=2)[world, index]
        progress = jp.where((moving >= 0) & valid, prior_distance-distance, 0.)
        force_reward = jp.where(baseline_available & valid, jp.clip(1.-ratios[world, index], 0., 1.), 0.)
        reward = jp.where(self.task_data["event_completion"], 20.*success-.5*dt,
            dt*(ready.astype(jp.float32)+4.*goal+2.*qualified))
        reward += jp.where((op == 2) | (op == 3), 2.*dt*force_reward, 0.)
        reward += jp.where((op == 1) | (op == 4), 4.*progress, 0.)
        root_progress = jp.where(self.task_data["root_region_required"],
            10.*(old["root_region_outside_distance_m"]-outside), 0.)
        reach_progress = 30.*(old["reach_excess_m"]-excess)
        reward += root_progress+reach_progress
        credited = (failure == 0) & ~current.operational_abort & (not self._preparing)
        m.update(reward_root_region_progress=jp.where(credited, root_progress, 0.),
            reward_reach_progress=jp.where(credited, reach_progress, 0.))
        reward = jp.where(failure > 0, -100., reward)
        reward = jp.where(current.operational_abort & (failure == 0), 0., jp.nan_to_num(reward, nan=-100., posinf=-100., neginf=-100.))
        if self._preparing:
            reward = jp.zeros(n)
        if self.reward_scale != 1.:
            m["raw_episode_return"] = old["raw_episode_return"]+reward
            reward = reward*self.reward_scale
        m["episode_return"] = old["episode_return"]+reward
        sep = previous.separated | (selected & separated[:, None])
        # Base owns the real equality release/capture and motor integrator. Its
        # command-chain completion must not mutate this constant task or clocks.
        return current._replace(metrics=m, reward=reward, failure=failure, success=success,
            done=(failure > 0) | success | current.operational_abort,
            moving=previous.moving, goals=previous.goals, source=previous.source,
            separated=sep, ready_ticks=ready_ticks, ready_previous=ready,
            skill_complete=success & (op == 4), move=previous.move,
            support_request=previous.commands[:, 7],
            forbidden=previous.forbidden | (sep[:, :, None] & jax.nn.one_hot(previous.source, len(self.holds), dtype=bool)))

    def _observe(self, s, endpoint, measurement):
        base = GpuClimbingEnv._observe(self, s, endpoint, measurement)
        m = s.metrics
        ids = jp.concatenate((measurement.hand_hold, jp.argmax(measurement.foot_force, axis=2)), axis=1)
        active = self._support_parts(measurement, ids, s.stamina, self._gap(endpoint, ids))
        prefix = task_features(self.task_data, endpoint.site_xpos[:, self.effectors], active,
            m["force_ratios"], m["task_window_s"], m["phase"], s.commands,
            endpoint.qpos[:, :3], m["force_baseline_available"], xp=jp)
        tail = (m["feedforward_Nm"]/self.gear, s.commands, self._bank_qpos[s.start_index, 7:],
            jp.stack((m["low_valid"], m["high_valid"]), axis=1),
            jp.stack((m["source_window_s"], m["task_window_s"], m["separation_window_s"]), axis=1),
            m["root_goal_delta_m"], m["root_half_size_m"], m["target_reference_feasible"][:, None],
            m["root_region_required"][:, None])
        return base._replace(obs=jp.concatenate((prefix, base.obs, *tail), axis=1),
            metrics=dict(m, current_hold_ids=jp.where(active, ids, -1),
                active_contacts=active, contact_forces=measurement.external_world))

    def summarize(self, s):
        m = s.metrics
        duration = jp.maximum(m["duration_s"], self.dt)
        physical = ((s.failure == 0) | (s.failure == 14)) & ~s.operational_abort
        physical &= m["valid_support_s"] >= m["duration_s"]-1e-5
        values = dict(m, start_index=s.start_index, episode=s.episode, done=s.done,
            success=s.success, failure=s.failure, operational_abort=s.operational_abort,
            physical_valid=physical, task_success=s.success,
            actual_duration_s=s.ticks*self.dt, completed_horizon=s.ticks >= self.horizon_ticks,
            readiness_s=s.ready_ticks*self.dt, commands=s.commands, assigned=s.assigned,
            source=s.source, goals=s.goals, moving=s.moving, stamina=s.stamina,
            support_fraction=s.support_fraction, work_J=s.work,
            valid_support_fraction=m["valid_support_s"]/duration,
            stable_fraction=m["stable_s"]/duration,
            motor_torque_RMS_Nm=jp.sqrt(m["motor_torque_squared_Nm2_s"]/duration[:, None]),
            phase_group_order=jp.broadcast_to(jp.arange(4), (self.nworld, 4)),
            phase_applied_edge_fractions=m["phase_applied_edge_fraction_integral_s"]/jp.maximum(m["phase_applied_edge_available_s"][..., None], 1e-12),
            phase_edge_fractions=m["phase_edge_fraction_integral_s"]/jp.maximum(m["phase_edge_available_s"][..., None], 1e-12))
        result = {k: np.asarray(v).tolist() for k, v in values.items()}
        # Export clocks from integer ticks on the host, not accumulated float32
        # time (which can exceed a declared 12s horizon by almost a microsecond).
        result["actual_duration_s"] = (np.asarray(s.ticks, dtype=np.float64)*self.dt).tolist()
        result["world"] = list(range(self.nworld))
        result["start_id"] = [self.starts[int(i)]["id"] for i in np.asarray(s.start_index)]
        result["task"] = [self.tasks[i % len(self.tasks)] for i in range(self.nworld)]
        result["task_id"] = [self.task_ids[i % len(self.task_ids)] for i in range(self.nworld)]
        def finite(v):
            if isinstance(v, dict):
                return {k: finite(x) for k, x in v.items()}
            if isinstance(v, list):
                return [finite(x) for x in v]
            return None if isinstance(v, float) and not math.isfinite(v) else v
        return finite(result)

    def metric_summary(self, s):
        columns = self.summarize(s)
        return [{k: v[i] for k, v in columns.items()} for i in range(self.nworld)]
