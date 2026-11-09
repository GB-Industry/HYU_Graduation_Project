"""Fixed-duration, all-four-contact stance control, not a transfer or teacher.

Construction performs real GPU source preparation and belongs inside a granted
supervisor worker. Importing this module does not start physics. A pose bank is
geometry/capture admission input, never a trajectory or an imitation dataset.
The scripted controller is joint PD plus authored, fixed motor feedforward;
zero-rate and learned-rate policies use exactly that same controller.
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

ABI = "boulder_gpu_stance_motor_v1"
OBSERVATION_VERSION = "boulder_gpu_stance_observation_v1"
BANK_SCHEMA = "stage1_pose_bank_v1"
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


def validate_pose_bank(bank, *, model_xml_sha256, ranges, hold_ids, affordances,
                       physical_parameters=None, gear=None, split="train"):
    """Host-only structural/model check. Physical preparation is a separate gate.

    The exact XML hash binds all compiled physical parameters. If a bank also
    declares ``physical_parameters`` (the profile dictionary), it must match
    exactly, including non-XML fatigue parameters. Candidates are not starts.
    """
    if split not in ("train", "heldout", "all"):
        raise ValueError("split must be train, heldout or all")
    if isinstance(bank, (str, Path)):
        bank = json.loads(Path(bank).read_text())
    if not isinstance(bank, dict):
        raise ValueError("Require a JSON pose-bank dictionary or Path")
    try:
        bank = json.loads(json.dumps(bank, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("Pose bank must contain finite JSON values") from exc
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
    def __init__(self, nworld=32, bank=None, split="train", horizon_s=6., perturb=False,
                 *, seed=0, decimation=10):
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
        # No collision/solver/physical parameter overrides, transfer controller,
        # online allocation, settled-reference adoption or Native source solve.
        super().__init__(nworld=nworld, profile="baseline", task="stance", decimation=decimation,
                         collision_mode="native", warm_start=False, support_bank=False)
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
        self._compiled_reset = jax.jit(self._reset)
        self.reset = self._validated_reset

    def _source_startup(self, model, data, scene, physical):
        self.bank, self.starts = validate_pose_bank(self._bank_input, split=self.split,
            model_xml_sha256=self.identity["model_xml_sha256"], ranges=model.jnt_range[model.actuator_trnid[:, 0]],
            hold_ids=list(self.holds), affordances=self.affordances,
            physical_parameters=physical.to_dict(), gear=self.gear)
        names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
        first = self.starts[0]
        return dict(admissible=True, feedforward_Nm=dict(zip(names, first["preload"])),
                    allocation=dict(torques_Nm=dict(zip(names, first["stance_feedforward"]))),
                    native_forward_solves=0)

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
        self._prepared = {name: jp.concatenate(values, axis=0) for name, values in seeds.items()}
        self.prep_report = reports
        self.prep_valid = np.asarray([r["prep_valid"] for r in reports], bool)

    def validate_preparation(self):
        rejected = [r["id"] for r in self.prep_report if not r["prep_valid"]]
        if rejected:
            raise ValueError("GPU stance preparation rejected starts (not filtered): " + ", ".join(rejected))
        if self.split == "train" and (len({tuple(q) for q in np.asarray(self._bank_qpos)}) < 2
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

    def motor_control(self, s, pre, measurement, ref, rate, action, admitted):
        indices = s.stance.start_index
        if self._preparing:
            blend = jp.clip(s.ticks*self.dt/.2, 0., 1.)
            blend = blend*blend*(3. - 2.*blend)
            ff = (1.-blend[:, None])*self._bank_preload[indices] + blend[:, None]*self._bank_feedforward[indices]
        else:
            ff = self._bank_feedforward[indices]
        pulse = self._perturb_active(s.ticks)*s.stance.perturb_sign*.05*self.gear[0]
        ff = ff.at[:, 0].add(pulse)
        control = jp.clip((self.kp*(ref-s.data.qpos[:, 7:]) + self.kd*(rate-s.data.qvel[:, 6:]) + ff)/self.gear, -1., 1.)
        return control, s.support_fraction, jp.ones(self.nworld, bool)

    def _native(self, s, action):
        if action.shape != (self.nworld, 26):
            raise ValueError("Stance retains the 26-channel actor ABI")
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
        if self._preparing:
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
        # Base's 60-second timeout and early stance success do not own this task.
        failure = jp.where(current.failure == 9, 0, current.failure)
        failure = jp.where((failure == 0) & (~valid | ~jp.all(jp.isfinite(torque), axis=1)), 13, failure)
        at_horizon = current.ticks >= self.horizon_ticks
        qualified = valid & stable & (ready_ticks >= round(REWARD_SPEC["sustained_ready_s"]/dt))
        failure = jp.where((failure == 0) & at_horizon & ~qualified, 14, failure)
        failure = jp.where(current.operational_abort, 0, failure)
        success = at_horizon & qualified & (failure == 0) & ~current.operational_abort
        spec = REWARD_SPEC
        effort_cost = jp.nan_to_num(spec["upper_effort_per_s"]*upper_effort
            + spec["all_effort_per_s"]*all_effort, nan=25., posinf=25.)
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
        reward = jp.nan_to_num(reward, nan=-100., posinf=-100., neginf=-100.)
        reward = jp.where(current.operational_abort, 0., reward)
        m["episode_return"] += reward
        return current._replace(stance=local._replace(metrics=m, previous_acceleration=acceleration,
            previous_foot_yaw=yaw), reward=reward, success=success, failure=failure,
            done=(failure > 0) | success | current.operational_abort)

    def _observe(self, s, endpoint, measurement):
        base = super()._observe(s, endpoint, measurement)
        indices = s.stance.start_index
        extra = (self._bank_qpos[indices, 7:], self._bank_feedforward[indices]/self.gear,
                 jp.maximum(0., 1.-s.ticks[:, None]/self.horizon_ticks),
                 self._perturb_active(s.ticks)[:, None].astype(jp.float32))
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
        # Efficiency is deliberately unavailable for a shortened/failed episode.
        result = {name: np.asarray(value).tolist() for name, value in values.items()}
        result["start_id"] = [self.starts[int(i)]["id"] for i in np.asarray(local.start_index)]
        result["family"] = [self.starts[int(i)]["family"] for i in np.asarray(local.start_index)]
        result["contacts"] = [self.starts[int(i)]["contacts"] for i in np.asarray(local.start_index)]
        result["efficient_upper_time_mean"] = [float(v) if ok else None for v, ok in zip(
            values["upper_motor_normalized_torque_squared_time_mean"], np.asarray(values["completed_horizon"]))]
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
