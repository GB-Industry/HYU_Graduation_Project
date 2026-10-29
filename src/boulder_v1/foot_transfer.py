"""Maintained native foot release/landing; reference forces are never applied."""
from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from enum import Enum
import math
from numbers import Real
from types import MappingProxyType
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .contact_geometry import ContactMode, Frame
from .contact import effective_grip_capacity
from .fatigue import bounded_capacity
from .execution import NativeStats, canonical_geometry, execution_boundary, scratch_measurement, training
from .contact_ik import FootReferenceWorkspace, solve_contact_pose, solve_foot_reference
from .foot_planning import (MEASURED_ROOT_IK_TOLERANCE, FootPathSpec, assess_foot_path_support, foot_reference_goal,
                            check_source_departure_endpoint, initialize_source_departure,
                            initialize_coordinated_foot_reference, plan_foot_path,
                            sample_coordinated_foot_reference, sample_world_foot_reference)
from .contact_reference import ContactContinuationSpec
from .geometry_preflight import contact_pairs
from .hand_family import make_hand_family_fixture
from .locomotion import get_state_summary, _supported_hold_geometry
from .mjcf_builder import build_mjcf
from .motion_support import estimate_support_torques
from .runtime import compute_pose_control, validate_reference_pose
from .schema import Affordance, Limb, SourceType
from .single_hand import _shape_reference, minimum_jerk, reach_frame
from .static_state import (ReadinessEvidence, ReadinessTracker, _finite_state,
                           _canonical_surface, _foot_residual, _integration_state,
                           _unexpected_loaded_contacts, initialize_static_reference)
from .support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, fresh_data

class FootTransferStatus(str, Enum):
    SUCCESS = "SUCCESS"
    INITIALIZATION_FAILURE = "INITIALIZATION_FAILURE"
    INELIGIBLE_TARGET = "INELIGIBLE_TARGET"
    REACH_INFEASIBLE = "REACH_INFEASIBLE"
    PATH_PLAN_INFEASIBLE = "PATH_PLAN_INFEASIBLE"
    PREPARATION_REFERENCE_INFEASIBLE = "PREPARATION_REFERENCE_INFEASIBLE"
    REFERENCE_TRACKING_INFEASIBLE = "REFERENCE_TRACKING_INFEASIBLE"
    SOURCE_PHASE_FAILURE = "SOURCE_PHASE_FAILURE"
    SUPPORT_INFEASIBLE = "SUPPORT_INFEASIBLE"
    SUPPORT_PATH_UNRESOLVED = "SUPPORT_PATH_UNRESOLVED"
    ROM_FAILURE = "ROM_FAILURE"
    CONTACT_LOSS = "CONTACT_LOSS"
    GRIP_FAILURE = "GRIP_FAILURE"
    CONTROL_FAILURE = "CONTROL_FAILURE"
    LANDING_FAILURE = "LANDING_FAILURE"
    TIMEOUT = "TIMEOUT"


@dataclass(frozen=True)
class FootRequest:
    """Optional reference alignment/capture within the original transfer timing.

    Continuation requires coordinated tracking and timed whole-body preparation
    when present. capture_s bounds the reference stop, including its terminal
    hold; load_s always owns the full contact-loading duration and blend clock.
    """

    limb: Limb
    source: str
    target: str
    unload_s: float = 2.
    lift_s: float = 1.5
    support_s: float = .5
    reach_s: float = 3.
    contact_timeout_s: float = 3.
    load_s: float = 2.
    settle_timeout_s: float = 5.
    lift_m: float = .03
    clearance_m: float = .02
    airborne_pitch_rad: float = 0.
    separation_m: float = 0.
    separation_s: float = 0.
    path: FootPathSpec | None = None
    reference_continuation: ContactContinuationSpec | None = None


def _validate_separation(request, dt):
    """Both zero disables staging; otherwise both segments need native ticks."""
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v < 0
           for v in (request.separation_m, request.separation_s)):
        raise ValueError("Separation distance/time must be finite nonnegative numbers")
    if request.separation_m == request.separation_s == 0.:
        return
    if (not 0. < request.separation_m <= request.lift_m
            or not 0. < request.separation_s < request.lift_s):
        raise ValueError("Separation requires 0 < separation_m <= lift_m and 0 < separation_s < lift_s")
    if any(not math.isfinite(intervals := v / dt) or round(intervals) < 1
           or abs(intervals - round(intervals)) > 1e-8
           for v in (request.separation_s, request.lift_s - request.separation_s)):
        raise ValueError("Both lift segments require positive integral native intervals")


def _lift_frame(begin, clear, time, request):
    """Validated optional vertical separation, followed by ascent and shoe pitch."""
    if request.separation_s == 0.:
        return reach_frame(begin, clear, time, request.lift_s, 0.)
    x, y, z = begin.position
    if time <= request.separation_s:
        b, _ = minimum_jerk(time, request.separation_s)
        return Frame((x, y, z + b * request.separation_m), begin.rotation)
    separated = Frame((x, y, z + request.separation_m), begin.rotation)
    return reach_frame(separated, clear, time - request.separation_s,
                       request.lift_s - request.separation_s, 0.)


def _reference_values(value):
    """Detach immutable scratch diagnostics for runtime observers/JSON records."""
    if isinstance(value, Frame):
        return asdict(value)
    if isinstance(value, Mapping):
        return {key: _reference_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_reference_values(item) for item in value)
    return value


def make_foot_transfer_fixture(timestep=.002, *, profile=None, target_friction=.9):
    """Unchanged Stage4 body/source stance plus a separate canonical STEP box.

    The initial shoe's x minimum is -0.1675m; the target's right edge is
    -0.1725m, so it cannot secretly support the starting shoe.
    """
    _, _, scene, profile, seed = make_hand_family_fixture(timestep, profile=profile)
    source = scene.region("left_foot")
    target = replace(source, id="foot_target", friction=target_friction,
                     position=(source.position[0] - .105, source.position[1], source.position[2] + .02))
    scene = replace(scene, contact_regions=(*scene.contact_regions, target))
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep=str(timestep), iterations="100", tolerance="1e-10")
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    return model, mujoco.MjData(model), scene, profile, seed


@execution_boundary
def execute_foot_transfer(model, data, scene, profile, reference, manager, request, *,
                          observer=None, keep_samples=True, fault=None, whole_body=None, execution_mode=None,
                          reference_state=None):
    """Continue the bound episode with six-leg-hinge IK and default impedance.

    Source admission and candidate support allocation are scratch-only. Native
    contact, not an allocation/cache/equality, owns release and acquisition.
    Optional whole-body preparation changes scratch hinge references only.
    A declared support_loss fault is the sole optional external-force channel.
    Observers receive independent full copies; their exceptions propagate.
    """
    manager.require_session(model, data, scene)
    initial = get_state_summary(model, data, manager)
    start, dt = float(data.time), float(model.opt.timestep)
    phase, status, reason = "PREFLIGHT", FootTransferStatus.INITIALIZATION_FAILURE, "Execution not complete"
    steps, samples, phases, events = 0, [], [], []
    collect_rows = not training() or keep_samples
    native_stats = NativeStats(model) if not collect_rows else None
    intent, supports, new_contacts = {}, {}, {}
    request_summary, preflight, support_admission, final_reference = None, None, None, None
    command, qref, desired_frame, tracker = None, None, None, None
    qdref = np.zeros(model.nv)
    source_admitted, released = False, False
    release, touchdown, acquisition, first_support = None, None, None, None
    load_start, load_complete, support_since = None, None, None
    guard_failure, observer_error, owned_force = None, None, None
    source_changes, last_source_state = [], None
    landing_point = None
    cache_uses = 0
    hand_decisions = {}
    last_decisions = {}
    body_path = None
    preparation_plan, preparation_failure, preparation_plans = None, None, []
    flight_plan, reach_plan, path_plans = None, None, []
    path_samples, path_samples_dropped = [], 0
    path_trace_enabled = isinstance(request, FootRequest) and isinstance(request.path, FootPathSpec)
    contact_tracking = path_trace_enabled and request.path.tracking_mode == "contact"
    coordinated_tracking = (path_trace_enabled and isinstance(request.path.tracking_mode, str)
                            and request.path.tracking_mode in ("coordinated", "contact"))
    measured_tracking = (path_trace_enabled and isinstance(request.path.tracking_mode, str)
                          and request.path.tracking_mode in ("measured_root", "coordinated", "contact"))
    coordinated_state, rejected_proposal = None, None
    continuation_tracking = coordinated_tracking and request.reference_continuation is not None
    alignment_plan, capture_plan, continuation_plans = None, None, []
    capture_stop_s, capture_stop_time_s = None, None
    departure_bridge_start_s, unload_end_time_s, departure_endpoint = None, None, None
    unload_reference_start_s = None
    reference_generation, tracking_failure, load_intent, source_phase_failure = None, None, None, None
    load_transfer_fraction, tracking_workspace = 0., None
    contact_workspace = None
    contact_root_guide = None
    from .whole_body_control import current_dynamics, DynamicsCommand, apply_dynamics_command, dynamics_reference
    dynamics = current_dynamics()
    dynamics_phase_load_N = dynamics_phase_full_load_N = None
    path_sample_stride = (max(1, round(.05 / dt)) if path_trace_enabled and math.isfinite(dt)
                          and dt > 0 and math.isfinite(.05 / dt) else 1)
    joints = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    names = [model.joint(int(j)).name for j in joints]
    warnings = tuple(int(w.number) for w in data.warning)
    release_count = len(manager.releases)

    def observe(row):
        nonlocal observer_error
        if observer is not None:
            display_model = copy.copy(model)
            display_data = mujoco.MjData(display_model)
            mujoco.mj_copyData(display_data, display_model, data)
            before = _integration_state(model, data)
            try:
                observer(copy.deepcopy(row), display_model, display_data)
            except Exception as error:
                observer_error = error
                raise
            if not np.array_equal(before, _integration_state(model, data), equal_nan=True):
                if row["terminal"]:
                    observer_error = RuntimeError("Observer changed the authoritative live integration state")
                    raise observer_error
                audit_forces()
                raise RuntimeError("Live state changed outside the authoritative integration owner")

    def source_state(foot):
        contacts = [c for c in foot.contacts if c.surface_geom == "geom_" + request.source]
        return {"contact_count": len(contacts), "normal_force_N": sum(c.normal_force for c in contacts),
                "supporting": _supported_hold_geometry(foot, request.source)}

    def row(terminal=False):
        snapshot = manager.contact_snapshot()
        tracking_target = desired_frame
        if coordinated_tracking and coordinated_state is not None and phase in ("SOURCE_ALIGNMENT", "SOURCE_STABILIZE", "UNLOAD"):
            tracking_target = coordinated_state.foot_anchors[request.limb]
            if contact_tracking and phase == "UNLOAD" and reference_generation is not None:
                authored = reference_generation.get("desired_frame")
                if authored is not None:
                    tracking_target = Frame(tuple(authored["position"]), tuple(map(tuple, authored["rotation"])))
        actual, distance, measurement_error, source_contact = None, None, None, None
        scratch = None
        if isinstance(request, FootRequest) and isinstance(request.limb, Limb) and request.limb.is_foot:
            try:
                scratch = fresh_data(model, data)
                actual = scratch.site(f"{request.limb.value.lower()}_site").xpos.tolist()
                distance = float(mujoco.mj_geomDistance(model, scratch,
                                 model.geom(f"{request.limb.value.lower()}_geom").id,
                                 model.geom("geom_" + request.target).id, 1., None))
                source_contact = source_state(snapshot.feet[request.limb])
            except (ValueError, KeyError, TypeError) as error:
                measurement_error = str(error)
        control = asdict(command) if command is not None else None
        if terminal and control is not None:
            torque = data.ctrl * model.actuator_gear[:, 0]
            control.update(commanded_Nm=tuple(float(v) for v in torque),
                           utilization=tuple(float(v) for v in np.abs(torque) / command.limits_Nm),
                           matches_last_request=bool(np.array_equal(data.ctrl,
                               np.array(command.commanded_Nm) / model.actuator_gear[:, 0])))
        evidence = asdict(tracker.evidence if tracker is not None else ReadinessEvidence(reason=reason))
        linear, angular = float(np.linalg.norm(data.qvel[:3])), float(np.linalg.norm(data.qvel[3:6]))
        maximum = float(np.max(np.abs(data.qvel[vi]), initial=0.))
        if terminal:
            evidence.update(time=float(data.time), root_linear_speed=linear, root_angular_speed=angular,
                            max_hinge_speed=maximum, rms_hinge_speed=float(np.sqrt(np.mean(data.qvel[vi] ** 2))))
            if status != FootTransferStatus.SUCCESS:
                evidence.update(ready=False, duration=0., reason=reason)
        result = {"phase": phase, "time_s": float(data.time), "elapsed_s": float(data.time - start),
                "steps": steps, "integrated_elapsed_s": steps * dt,
                "qpos": data.qpos.tolist(), "qvel": data.qvel.tolist(),
                "q_ref": qref.tolist() if qref is not None else None,
                "qd_ref": qdref.tolist() if qref is not None else None,
                "source_reference_admitted": source_admitted, "root_pose": data.qpos[:7].tolist(),
                "source_motor_guide_valid": bool(dynamics is not None and qref is not None),
                "controller_backend": "native_response_whole_body_qp" if dynamics is not None else "reference_impedance",
                "root_linear_m_s": linear, "root_angular_rad_s": angular, "joint_max_rad_s": maximum,
                "ctrl": data.ctrl.tolist(), "command": control, "eq_active": data.eq_active.tolist(),
                "hands": {l.value: asdict(s) for l, s in snapshot.hands.items()},
                "feet": {l.value: asdict(s) for l, s in snapshot.feet.items()},
                "contacts": {l.value: h for l, h in snapshot.configuration.items()},
                "declared_support_contacts": {l.value: h for l, h in
                    (intent if phase in ("PREFLIGHT", "SOURCE_ALIGNMENT", "SOURCE_STABILIZE") else
                     new_contacts if acquisition is not None else supports).items()},
                "hand_decisions": copy.deepcopy(hand_decisions),
                "actual_foot_position_world_m": actual, "foot_distance_m": distance,
                "foot_position_measurement_error": measurement_error, "source_contact": source_contact,
                "tracking_error_m": float(np.linalg.norm(np.array(tracking_target.position) - actual))
                                    if tracking_target is not None and actual is not None else None,
                "desired_foot_frame": asdict(tracking_target) if tracking_target else None,
                "released": released, "touchdown": copy.deepcopy(touchdown),
                "first_support": copy.deepcopy(first_support), "acquisition": copy.deepcopy(acquisition),
                "readiness": evidence, "pose_available": _finite_state(model, data) and measurement_error is None,
                "external_force_world_N": data.xfrc_applied.tolist(), "qfrc_applied": data.qfrc_applied.tolist(),
                "terminal": terminal, "status": status.value if terminal else "RUNNING",
                "reason": reason if terminal else "Actual native foot execution"}
        if path_trace_enabled:
            measured_frame, shaped_frame, shape_error = None, None, None
            if scratch is not None and actual is not None:
                measured_frame = Frame(tuple(actual), tuple(map(tuple,
                    scratch.geom(f"{request.limb.value.lower()}_geom").xmat.reshape(3, 3))))
                if qref is not None:
                    try:
                        scratch.qpos[qi] = qref[qi]
                        mujoco.mj_kinematics(model, scratch)
                        site = scratch.site(f"{request.limb.value.lower()}_site")
                        rotation = scratch.geom(f"{request.limb.value.lower()}_geom").xmat.reshape(3, 3)
                        if not np.isfinite(site.xpos).all() or not np.isfinite(rotation).all():
                            raise ValueError("Nonfinite shaped foot kinematics")
                        shaped_frame = Frame(tuple(site.xpos), tuple(map(tuple, rotation)))
                    except (ValueError, KeyError, TypeError) as error:
                        shape_error = str(error)
            result["path_tracking"] = {
                "desired_frame": asdict(tracking_target) if tracking_target else None,
                "shaped_frame": asdict(shaped_frame) if shaped_frame else None,
                "measured_frame": asdict(measured_frame) if measured_frame else None,
                "desired_to_measured_error_m": result["tracking_error_m"],
                "desired_to_shaped_error_m": float(np.linalg.norm(np.array(tracking_target.position)
                    - shaped_frame.position)) if tracking_target and shaped_frame else None,
                "shaped_to_measured_error_m": float(np.linalg.norm(np.array(shaped_frame.position)
                    - measured_frame.position)) if shaped_frame and measured_frame else None,
                "shaped_frame_scope": "last motor q_ref over current measured root; scratch FK, not achieved pose",
                "measurement_error": shape_error or measurement_error}
            if measured_tracking:
                generation_frame = (reference_generation or {}).get("shaped_frame")
                generation_position = generation_frame["position"] if generation_frame else None
                generation_target = (reference_generation or {}).get("desired_frame") if coordinated_tracking else None
                generation_target_position = (generation_target["position"] if generation_target else
                                              tracking_target.position if tracking_target else None)
                result["path_tracking"].update(
                    reference_generation=copy.deepcopy(reference_generation),
                    generation_root_tracking_error_m=(float(np.linalg.norm(np.asarray(generation_target_position)
                        - generation_position)) if generation_target_position is not None and generation_position is not None else None),
                    endpoint_root_tracking_error_m=result["path_tracking"]["desired_to_shaped_error_m"],
                    endpoint_root_input_time_s=float(data.time),
                    tracking_semantics=("timed whole-body motor preparation; virtual root only"
                        if preparation_plan is not None and phase == "UNLOAD" else
                        "joint settle; no root Cartesian servo claim" if phase == "SETTLE" else
                        "world swing reference"))
                result["load_intent"] = copy.deepcopy(load_intent)
                if coordinated_tracking:
                    result["path_tracking"].update(rejected_proposal=copy.deepcopy(rejected_proposal),
                        tracking_semantics=("world-task torque control; nominal guide FK is not actual tracking or a hard tube"
                            if dynamics is not None else "governed-root two-foot reference; raw-root reference error is not achieved error"),
                        governor_handoff="accepted state and motor histories persist across all phase joins/replans")
        return result

    def save_path_sample(sample):
        nonlocal path_samples_dropped
        compact = {key: sample[key] for key in (
            "time_s", "phase", "steps", "terminal", "status", "reason", "qpos", "qvel", "q_ref", "qd_ref",
             "ctrl", "root_pose", "released", "source_contact", "path_tracking")}
        if measured_tracking:
            compact["load_intent"] = sample["load_intent"]
        if path_samples and path_samples[-1]["time_s"] == sample["time_s"]:
            path_samples[-1] = compact
        else:
            if len(path_samples) >= 1024:
                del path_samples[1]  # Keep the initial reference plus the latest bounded tail.
                path_samples_dropped += 1
            path_samples.append(compact)

    def finish():
        nonlocal hand_decisions
        if native_stats is not None:
            hand_decisions = {l.value: asdict(d) for l, d in last_decisions.items()}
        terminal = row(terminal=True)
        if path_trace_enabled:
            save_path_sample(terminal)
        final = get_state_summary(model, data, manager)
        observe(terminal)
        three = [s for s in samples if s["phase"] in ("THREE_POINT", "REACH", "LANDING")]
        result = {"success": status == FootTransferStatus.SUCCESS, "status": status.value, "reason": reason,
                  "request": request_summary, "initial_state": initial, "final_state": final,
                  "terminal_observation": terminal, "initial_contacts": intent,
                  "new_contacts": manager.contact_configuration(), "steps": steps, "duration_s": steps * dt,
                  "dt_s": dt, "phases": phases, "events": events, "released": released, "release": release,
                  "release_time_s": release["time_s"] if release else None, "touchdown": touchdown,
                  "first_support": first_support, "acquisition": acquisition,
                  "acquisition_time_s": acquisition["time_s"] if acquisition else None,
                  "load_start_time_s": load_start, "load_complete_time_s": load_complete,
                  "load_duration_s": load_complete - load_start if load_complete is not None else None,
                  "source_contact_changes": source_changes, "preflight": preflight,
                  "landing_point_cache_uses": cache_uses,
                  "support_admission": support_admission, "final_reference": final_reference,
                  "guard_failure": guard_failure, "readiness": terminal["readiness"], "fault": fault,
                  "release_events": copy.deepcopy(manager.releases),
                  "grip_releases": copy.deepcopy(manager.releases[release_count:]),
                  "three_point": {"duration_s": len(three) * dt,
                      "root_linear_max_m_s": max((s["root_linear_m_s"] for s in three), default=0.),
                      "root_angular_max_rad_s": max((s["root_angular_rad_s"] for s in three), default=0.),
                      "joint_max_rad_s": max((s["joint_max_rad_s"] for s in three), default=0.)},
                  "hand_load_max_N": {l.value: max((max(s["hands"][l.value]["load"],
                                          s["hand_decisions"].get(l.value, {}).get("required_load", 0.))
                                          for s in samples), default=0.)
                                      for l in (Limb.LEFT_HAND, Limb.RIGHT_HAND)},
                  "foot_slip_max_m_s": {l.value: max((s["feet"][l.value]["tangential_speed"] for s in samples), default=0.)
                                        for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)},
                  "actuator_utilization_max": max((max(s["command"]["utilization"]) for s in samples), default=0.),
                  "max_tracking_error_m": max((s["tracking_error_m"] for s in three
                                               if s["tracking_error_m"] is not None), default=None)}
        if keep_samples:
            result["samples"] = samples
        if contact_tracking:
            result["final_reference_state"] = coordinated_state or reference_state
        if native_stats is not None:
            result.update(native_stats.transfer_fields(dt))
            result["hand_load_max_N"] = dict(native_stats.hands)
        if path_plans:
            result["path_plans"] = tuple(path_plans)
        if continuation_tracking:
            result["reference_continuation"] = {
                "plans": tuple(continuation_plans), "native_capture_tolerances_changed": False,
                "capture_stop_s": capture_stop_s, "capture_stop_time_s": capture_stop_time_s,
                "load_s": request_summary["load_s"] if request_summary is not None else None,
                "scope": "joint-reference continuity only; native contact/readiness gates remain authoritative"}
            departure = coordinated_state.source_departure if coordinated_state is not None else None
            if departure is not None:
                result["reference_continuation"]["source_departure"] = {
                    "source_pair": departure.source_pair, "intended": False,
                    "classification": "DEPARTURE_CORRIDOR_UNCERTIFIED",
                    "release_time_s": departure.release_time_s, "deadline_time_s": departure.deadline_time_s,
                    "reference_index": departure.reference_index, "samples_checked": departure.samples_checked,
                    "pending_samples": departure.pending_samples, "below_margin_samples": departure.below_margin_samples,
                    "minimum_actual_gap_m": departure.minimum_actual_gap_m,
                    "minimum_reference_gap_m": departure.minimum_reference_gap_m,
                    "last_endpoint": departure_endpoint, "continuous_physical_certified": False}
        if path_trace_enabled:
            result["sparse_path_samples"] = tuple(path_samples)
            result["sparse_path_sampling"] = {"interval_s": path_sample_stride * dt if math.isfinite(dt) and dt > 0 else None,
                "phase_first_steps_and_terminal": True, "max_samples": 1024,
                "native_events_and_source_contact_changes": True,
                "dropped_samples": path_samples_dropped, "interpolation": False,
                 "scope": "literal owned rows and scratch shaped-frame FK; no replay or state adoption"}
        if measured_tracking:
            result.update(tracking_mode=request.path.tracking_mode, tracking_failure=tracking_failure,
                          source_phase_failure=source_phase_failure,
                          source_phase_contract={"late_unload_min_load_transfer_fraction": .95,
                              "load_transfer_fraction_scope": "minimum-jerk blend progress, not elapsed-time fraction",
                              "late_unload_approx_elapsed_fraction": .81},
                          landing_point_cache_scope="estimated torque point only; never actual support evidence")
        if coordinated_tracking and coordinated_state is not None:
            result["coordinated_reference"] = {
                "anchor_root_qpos": coordinated_state.anchor_root_qpos,
                "anchor_capture_time_s": coordinated_state.anchor_time_s,
                "anchor_capture_scope": "admitted execution-entry boundary before local SOURCE_STABILIZE readiness; never recaptured",
                "last_accepted_generation_root_qpos": coordinated_state.generation_root_qpos,
                "last_accepted_generation_root_input_time_s": coordinated_state.generation_root_input_time_s,
                "last_accepted_reference_target_time_s": coordinated_state.reference_target_time_s,
                "last_accepted_kind": "incoming_handoff" if coordinated_state.accepted_index == 0 else "coordinated_sample",
                "last_accepted_root_velocity_world": None if contact_tracking else coordinated_state.root_velocity_world,
                "reference_backend": ("native_response_whole_body_qp" if dynamics is not None else
                    "raw_root_constrained_motor_projection" if contact_tracking else "root_governor"),
                "accepted_index": coordinated_state.accepted_index,
                "fixed_foot_anchors": {l.value: asdict(f) for l, f in coordinated_state.foot_anchors.items()},
                "rejected_proposal": rejected_proposal, "continuous_certified": False,
                 "continuation_certified": False, "native_capture_tolerances_changed": False}
            if continuation_tracking:
                result["coordinated_reference"].update(
                    last_accepted_qdd_ref=coordinated_state.qdd_ref,
                    continuation_index=coordinated_state.continuation_index,
                    active_continuation_phase=(coordinated_state.continuation_plan.metadata["phase"]
                                               if coordinated_state.continuation_plan is not None else None))
        if whole_body is not None and body_path is not None:
            result["whole_body"] = {"root_target": asdict(whole_body.root_target),
                                    "waist_target": dict(whole_body.waist_target),
                                    "prepare_s": whole_body.prepare_s,
                                    "preparation_samples": len(body_path)}
        if preparation_plan is not None:
            result["preparation_plan"] = preparation_plans[-1]
            result["preparation_plans"] = tuple(preparation_plans)
            result["preparation_failure"] = preparation_failure
            result["whole_body"]["reference_mode"] = "timed"
        return result

    def enter(value):
        nonlocal phase, contact_root_guide, dynamics_phase_load_N, dynamics_phase_full_load_N
        phase = value
        if contact_tracking:
            from .contact_motion import RootReferenceGuide
            roots = ((coordinated_state.root_guide.at(float(data.time)) if coordinated_state.root_guide is not None
                      else coordinated_state.anchor_root_qpos) if dynamics is not None else tuple(data.qpos[:7]),)
            if value == "UNLOAD" and preparation_plan is not None:
                roots = tuple(tuple(p[:7]) for p in preparation_plan.qpos)
            contact_root_guide = RootReferenceGuide(roots, dt, float(data.time))
            if value == "UNLOAD" and dynamics is not None and dynamics.support_bias_fraction:
                from .whole_body_control import support_transfer_guide
                duration = request.unload_s if whole_body is None else whole_body.prepare_s
                contact_root_guide = support_transfer_guide(model, data, manager, request.limb,
                    roots, dt, duration, dynamics.support_bias_fraction)
                events.append(dict(event="BODY_TRANSFER_PLANNED", phase=value, time_s=float(data.time), step=steps,
                    root_start=contact_root_guide.roots[0], root_end=contact_root_guide.roots[-1],
                    requested_support_bias_fraction=dynamics.support_bias_fraction, geometry_scope="nine nominal poses; actual intervals remain guarded"))
        if dynamics is not None and value in ("UNLOAD", "LOAD"):
            dynamics_phase_load_N = float(manager.contact_snapshot().feet[request.limb].normal_force)
            dynamics_phase_full_load_N = max(dynamics_phase_load_N,
                .45 * float(model.body_subtreemass[model.body("climber_root").id]) * abs(float(model.opt.gravity[2])))
        phases.append(value)
        events.append({"phase": value, "time_s": float(data.time), "step": steps})

    def event(value, **details):
        item = {"event": value, "time_s": float(data.time), "step": steps, **details}
        events.append(item)
        return item.copy()

    def audit_forces():
        external = data.xfrc_applied.copy()
        if owned_force is not None:
            body, original, declared = owned_force
            if not np.array_equal(external[body, :3], declared):
                raise ValueError("Declared fault force channel was changed")
            external[body, :3] = original
        if np.any(data.qfrc_applied) or np.any(external):
            raise ValueError("Foot execution forbids undeclared generalized forces or body wrenches")

    def assess_support_path(plan):
        snapshot = manager.contact_snapshot()
        capacity_kwargs = copy.deepcopy(manager._capacity_kwargs(supports))
        capacities = {l: bounded_capacity(effective_grip_capacity(profile, scene.region(h), scene.region(h).normal),
                                         l, capacity_kwargs.get("grip_capacities"))
                      for l, h in supports.items() if l.is_hand}
        capacity_kwargs["grip_capacities"] = dict(capacities)
        points, point_error = {}, None
        for limb, hold in supports.items():
            if not limb.is_foot:
                continue
            foot = snapshot.feet[limb]
            own = [c.point for c in foot.contacts if c.surface_geom == "geom_" + hold and c.admissible]
            if (not own or not foot.measurement_valid or foot.slipping
                    or not _supported_hold_geometry(foot, hold)):
                point_error = f"{limb.value}: no valid own native stance point for sampled support"
            else:
                points[limb] = tuple(float(v) for v in np.mean(own, axis=0))
        ceiling = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        order = tuple(l for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT, Limb.LEFT_HAND, Limb.RIGHT_HAND) if l in supports)

        def check(pose):
            if point_error is not None:
                raise ValueError(point_error)
            estimate = estimate_support_torques(model, scene, profile, pose, supports, foot_points=points,
                                                **capacity_kwargs)
            utilization = float(np.max(np.abs([estimate["torques_Nm"][name] for name in names]) / ceiling))
            margins = {}
            if "forces_world_N" in estimate:
                forces = np.asarray(estimate["forces_world_N"], dtype=float)
                if forces.shape != (len(order), 3) or not np.isfinite(forces).all():
                    raise ValueError("Support estimate has invalid force blocks")
                margins = {l.value: float(capacities[l] - np.linalg.norm(forces[i]))
                           for i, l in enumerate(order) if l.is_hand}
            return {**estimate, "motor_utilization_max": utilization, "hand_capacity_margins_N": margins}

        report = assess_foot_path_support(plan, check,
            max_samples="all" if request.path.support_coverage == "all" else 64)
        return MappingProxyType({**report, "observed_time_s": float(data.time),
            "grip_capacity_bounds_N": MappingProxyType({l.value: cap for l, cap in capacities.items()}),
            "stance_points_world_m": MappingProxyType({l.value: point for l, point in points.items()}),
            "point_scope": "frozen own observed stance points; candidate shoe/hold patch checked by each estimate"})

    def plan_preparation(scope):
        nonlocal preparation_plan, preparation_failure, status
        from .whole_body_motion import plan_timed_preparation
        previous_status = status
        status = FootTransferStatus.PREPARATION_REFERENCE_INFEASIBLE
        preparation_plan = plan_timed_preparation(model, body_path, whole_body.prepare_s, dt,
                                                initial_qref=qref, initial_qdref=qdref,
                                                **({"history_join": True} if contact_tracking else {}))
        preparation_failure = ({"kind": scope, **preparation_plan.failure}
                               if preparation_plan.failure is not None else None)
        preparation_plans.append({"kind": "timed_preparation_reference", "scope": scope,
            "feasible": preparation_plan.feasible, "classification": preparation_plan.classification,
            "reason": preparation_plan.reason, "native_knots": len(preparation_plan.qpos),
            "failure": preparation_failure, "metadata": preparation_plan.metadata,
            "initial_q_ref": tuple(qref), "initial_qd_ref": tuple(qdref),
            "observed_time_s": float(data.time), "predictor_only": True,
            "native_execution": False, "continuous_certified": False})
        if not preparation_plan.feasible:
            raise ValueError(preparation_plan.reason)
        status = previous_status

    try:
        audit_forces()
        if (not math.isfinite(dt) or dt <= 0 or manager.mode != ContactMode.PHYSICAL
                or manager.profile is not profile or not _finite_state(model, data)):
            raise ValueError("Invalid bound physical profile or full live state")
        seed = np.asarray(reference.qpos, dtype=float).copy()
        if seed.shape != (model.nq,) or not np.isfinite(seed).all():
            raise ValueError("Reference requires a complete finite model.nq pose")
        try:
            validate_reference_pose(model, seed)
        except ValueError:
            status = FootTransferStatus.ROM_FAILURE
            raise
        proposed = reference.contact_intent
        if (not isinstance(proposed, Mapping) or set(proposed) != set(Limb)
                or any(not isinstance(l, Limb) for l in proposed)
                or any(not isinstance(h, str) or not h.strip() for h in proposed.values())):
            raise ValueError("Reference requires all four actual Limb keys and nonempty HOLD strings")
        if (not isinstance(reference.target_pose, Mapping) or set(reference.target_pose) != set(names)
                or any(isinstance(reference.target_pose[n], bool) or not isinstance(reference.target_pose[n], Real)
                       or not math.isfinite(reference.target_pose[n]) or float(reference.target_pose[n]) != float(seed[q])
                       for n, q in zip(names, qi))):
            raise ValueError("Reference target_pose must exactly match compiled hinge coordinates")
        if manager.contact_configuration() != dict(proposed):
            raise ValueError("Source reference intent differs from actual initialized contacts")
        if dynamics is None:
            initialize_static_reference(model, mujoco.MjData(model), replace(scene, start_configuration=dict(proposed)),
                                        profile, seed, proposed, **manager._capacity_kwargs(proposed))
        tracker = ReadinessTracker(model, data, manager)
        intent, qref, source_admitted = dict(proposed), seed, dynamics is None
    except Exception as error:
        reason = str(error)
        return finish()

    try:
        if (not isinstance(request, FootRequest) or not isinstance(request.limb, Limb) or not request.limb.is_foot
                or any(not isinstance(v, str) or not v.strip() for v in (request.source, request.target))
                or request.source == request.target or intent[request.limb] != request.source):
            raise ValueError("Invalid moving foot or source/target intent")
        if fault is not None and (not isinstance(fault, str) or fault != "support_loss"):
            raise ValueError("Unknown declared foot fault")
        if dynamics is not None and fault is not None:
            raise ValueError("Dynamics control does not yet support declared external-force fault injection")
        durations = (request.unload_s, request.lift_s, request.support_s, request.reach_s,
                     request.contact_timeout_s, request.load_s, request.settle_timeout_s)
        if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0
               or not math.isfinite(v / dt) or abs(v / dt - round(v / dt)) > 1e-8 for v in durations):
            raise ValueError("Durations must be positive integral native intervals")
        if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v < 0
                for v in (request.lift_m, request.clearance_m)):
            raise ValueError("Invalid lift/clearance distance")
        if (isinstance(request.airborne_pitch_rad, bool) or not isinstance(request.airborne_pitch_rad, Real)
                or not math.isfinite(request.airborne_pitch_rad) or abs(request.airborne_pitch_rad) > math.pi / 6):
            raise ValueError("Airborne shoe pitch must be finite and bounded by 30 degrees")
        _validate_separation(request, dt)
        if contact_tracking and request.reference_continuation is None:
            raise ValueError("Contact mode requires explicit alignment and capture deadlines")
        if request.reference_continuation is not None:
            if not isinstance(request.reference_continuation, ContactContinuationSpec) or not coordinated_tracking:
                raise ValueError("reference_continuation requires a ContactContinuationSpec and coordinated FootPathSpec")
            request.reference_continuation.validate(dt)
            if whole_body is not None and getattr(whole_body, "reference_mode", None) != "timed":
                status = FootTransferStatus.PREPARATION_REFERENCE_INFEASIBLE
                raise ValueError("Reference continuation requires timed whole-body preparation; legacy root/leg retargeting is unsupported")
        if request.path is not None:
            if not isinstance(request.path, FootPathSpec):
                raise ValueError("path requires a FootPathSpec or None")
            request.path.validate(dt)
            if measured_tracking:
                tracking_workspace = FootReferenceWorkspace(model)
            if coordinated_tracking:
                if contact_tracking:
                    from .contact_motion import ContactReferenceState
                    from .reference_control import ProjectionWorkspace
                    if (not isinstance(reference_state, ContactReferenceState) or reference_state.locked
                            or dict(reference_state.contact_ids) != intent
                            or not np.array_equal(reference_state.q_ref, qref)
                            or not math.isclose(reference_state.time_s, float(data.time), rel_tol=0, abs_tol=1e-9)):
                        raise ValueError("Contact foot requires the exact persistent source reference state")
                    coordinated_state = reference_state
                    qdref = np.asarray(reference_state.qd_ref).copy()
                    contact_workspace = ProjectionWorkspace(model)
                else:
                    coordinated_state = initialize_coordinated_foot_reference(
                        model, data.qpos, qref, qdref, measured_time_s=float(data.time))
        request_summary = asdict(request)
        if request.reference_continuation is None:
            request_summary.pop("reference_continuation")
        target = scene.region(request.target)
        if target.source_type != SourceType.HOLD or Affordance.STEP not in target.affordances:
            status = FootTransferStatus.INELIGIBLE_TARGET
            raise ValueError("Foot target must be an eligible STEP HOLD")
        geometry = _canonical_surface(model, fresh_data(model, data), target)
        frame = geometry.foot_frame
        ik_options = {"tolerance": MEASURED_ROOT_IK_TOLERANCE} if measured_tracking else {}
        if whole_body is None:
            endpoint = solve_foot_reference(model, data.qpos, request.limb, frame, **ik_options)
        else:
            from .whole_body_motion import prepare_whole_body
            _, body_path, _ = prepare_whole_body(model, scene, profile, reference, whole_body)
            if whole_body.reference_mode == "timed":
                plan_preparation("nominal_preflight")
            if manager.fatigue_enabled:
                for pose in body_path:
                    initialize_static_reference(model, mujoco.MjData(model),
                                                replace(scene, start_configuration=intent), profile, pose, intent,
                                                **manager._capacity_kwargs(intent))
            endpoint = solve_foot_reference(model, body_path[-1], request.limb, frame, **ik_options)
        preflight = asdict(endpoint)
        if measured_tracking:
            preflight["ik_tolerance"] = MEASURED_ROOT_IK_TOLERANCE
        if not endpoint.converged:
            status = (FootTransferStatus.REACH_INFEASIBLE if request.path is None else
                      FootTransferStatus.PATH_PLAN_INFEASIBLE)
            reason = endpoint.reason
            return finish()
        side = request.limb.value.lower().removesuffix("_foot")
        leg_q = model.jnt_qposadr[[model.joint(f"{side}_{n}").id for n in
                                  ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]]
        if measured_tracking:
            root_joint = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]
            root_q = int(model.jnt_qposadr[root_joint])
        opposite = Limb.RIGHT_FOOT if request.limb == Limb.LEFT_FOOT else Limb.LEFT_FOOT
        supports = {l: h for l, h in intent.items() if l != request.limb}
        new_contacts = {**intent, request.limb: request.target}
        if request.path is not None:
            status = FootTransferStatus.PATH_PLAN_INFEASIBLE
            nominal = np.array(body_path[-1] if body_path is not None else seed)
            scratch = mujoco.MjData(model)
            scratch.qpos[:] = nominal
            scratch.eq_active[:] = False
            mujoco.mj_forward(model, scratch)
            site = scratch.site(f"{request.limb.value.lower()}_site")
            nominal_begin = Frame(tuple(site.xpos), tuple(map(tuple,
                scratch.geom(f"{request.limb.value.lower()}_geom").xmat.reshape(3, 3))))
            flight_plan = plan_foot_path(
                model, nominal, request.limb, nominal_begin, frame, request.path, dt=dt,
                allowed_pairs=contact_pairs(model, supports),
                source_pair=contact_pairs(model, {request.limb: request.source})[0],
                target_pair=contact_pairs(model, {request.limb: request.target})[0],
                **({"reference_continuation": request.reference_continuation} if continuation_tracking else {}))
            path_plans.append({"scope": "nominal_preflight; predicted preparation root, not achieved native pose",
                               "classification": flight_plan.classification, "reason": flight_plan.reason,
                               "metadata": flight_plan.metadata})
            if not flight_plan.feasible:
                status, reason = FootTransferStatus.PATH_PLAN_INFEASIBLE, flight_plan.reason
                return finish()
            status = FootTransferStatus.SUPPORT_PATH_UNRESOLVED
            support = assess_support_path(flight_plan)
            path_plans[-1]["support"] = support
            if not support["feasible"]:
                path_plans[-1].update(classification=support["classification"], reason=support["reason"])
                reason = support["reason"]
                return finish()
    except Exception as error:
        if error is observer_error:
            raise
        if status not in (FootTransferStatus.INELIGIBLE_TARGET, FootTransferStatus.ROM_FAILURE,
                           FootTransferStatus.PATH_PLAN_INFEASIBLE, FootTransferStatus.SUPPORT_PATH_UNRESOLVED,
                           FootTransferStatus.PREPARATION_REFERENCE_INFEASIBLE):
            status = FootTransferStatus.REACH_INFEASIBLE
        reason = str(error)
        return finish()

    def allocation(contacts, *, snapshot=None, pose=None, capacity_kwargs=None):
        nonlocal landing_point, cache_uses
        if dynamics is not None:
            return {"torques_Nm": {n: 0. for n in names}}
        snapshot = manager.contact_snapshot() if snapshot is None else snapshot
        points = {}
        for limb, hold in contacts.items():
            if not limb.is_foot:
                continue
            foot = snapshot.feet[limb]
            actual = [c for c in foot.contacts if c.surface_geom == "geom_" + hold and c.admissible]
            if actual:
                points[limb] = np.mean([c.point for c in actual], axis=0)
                if limb == request.limb and hold == request.target and landing_point is None:
                    landing_point = points[limb].copy()
            elif (limb == request.limb and hold == request.target and touchdown is not None
                  and first_support is None and landing_point is not None):
                # A lightly loaded single corner may vanish for one solve. This
                # is an estimated torque point, NEVER evidence of actual support.
                points[limb] = landing_point
                cache_uses += 1
            else:
                raise ValueError(f"{limb.value}: no own admissible native force point for {hold}")
        return estimate_support_torques(model, scene, profile, data.qpos if pose is None else pose,
                                       contacts, foot_points=points,
                                       **(manager._capacity_kwargs(contacts) if capacity_kwargs is None else capacity_kwargs))

    def transition_allocation(weight, contacts):
        nonlocal load_intent
        if dynamics is not None:
            load_intent = dict(phase=phase, load_transfer_fraction=float(1. - weight if phase == "UNLOAD" else weight),
                moving_weight=float(weight), source_epoch_time_s=float(data.time),
                phase_entry_normal_force_N=dynamics_phase_load_N,
                moving_normal_force_target_N=(weight * dynamics_phase_load_N if phase == "UNLOAD" else
                    dynamics_phase_load_N + weight * (dynamics_phase_full_load_N - dynamics_phase_load_N)),
                estimated_only=True, backend="native_response_whole_body_qp")
            return {n: 0. for n in names}
        snapshot, pose = manager.contact_snapshot(), data.qpos.copy()
        check_source_phase(snapshot.feet[request.limb], "pre_command_endpoint")
        capacities = copy.deepcopy(manager._capacity_kwargs(contacts))
        three = allocation(supports, snapshot=snapshot, pose=pose, capacity_kwargs=capacities)
        moving = snapshot.feet[request.limb]
        hold = contacts[request.limb]
        own = [c for c in moving.contacts if c.surface_geom == "geom_" + hold]
        effective_weight = weight
        unloaded_source = (phase == "UNLOAD" and all(c.normal_force == 0. for c in own)
                           and not any(c.admissible for c in own))
        if weight == 0. or unloaded_source:
            four, effective_weight = None, 0.
        else:
            four = allocation(contacts, snapshot=snapshot, pose=pose, capacity_kwargs=capacities)
        predicted = None
        if four is not None and "forces_world_N" in four:
            order = [l for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT, Limb.LEFT_HAND, Limb.RIGHT_HAND) if l in contacts]
            normal = canonical_geometry(scene.region(hold)).foot_surface_frame.normal
            predicted = effective_weight * float(np.asarray(four["forces_world_N"])[order.index(request.limb)] @ normal)
        elif four is None:
            predicted = 0.
        load_intent = {"phase": phase, "requested_moving_weight": float(weight),
            "load_transfer_fraction": float(1. - weight if phase == "UNLOAD" else weight),
            "moving_weight": float(effective_weight), "estimated_moving_normal_force_N": predicted,
            "observed_moving_own_normal_force_N": float(sum(c.normal_force for c in own)),
            "source_epoch_time_s": float(data.time), "pose_epoch_time_s": float(data.time),
            "capacity_epoch_time_s": float(data.time), "observation_epoch": "fresh_endpoint_solve",
            "grip_capacities_N": {l.value: float(c) for l, c in capacities.get("grip_capacities", {}).items()},
            "estimated_only": True, "landing_point_cached": bool(phase == "LOAD" and not own and four is not None),
            "root_balance_residual_max": max(e["root_balance_residual"] for e in (three, four) if e is not None)}
        return {n: (1. - effective_weight) * three["torques_Nm"][n]
                + effective_weight * (four["torques_Nm"][n] if four is not None else 0.) for n in names}

    def check_source_phase(moving, epoch):
        nonlocal released, release, status, source_phase_failure, guard_failure
        if not measured_tracking or not moving.measurement_valid:
            return
        current = source_state(moving)
        if released and current["contact_count"]:
            status = FootTransferStatus.CONTACT_LOSS
            guard_failure = {"force_epoch": epoch, "source_contact": current, "moving_foot": asdict(moving)}
            raise ValueError("Native source recontact after actual separation")
        if released or moving.contacts or moving.normal_force != 0.:
            return
        # This is blend progress b: .95 opens at about 81% elapsed UNLOAD,
        # not a final-5%-of-time window. Contact absence still owns release.
        allowed = phase == "LIFT" or (phase == "UNLOAD" and load_transfer_fraction >= .95
                                                and current["normal_force_N"] <= MIN_FOOT_LOAD)
        if not allowed:
            status = FootTransferStatus.SOURCE_PHASE_FAILURE
            source_phase_failure = {"phase": phase, "force_epoch": epoch, "time_s": float(data.time),
                                    "load_transfer_fraction": load_transfer_fraction, **current}
            raise ValueError("Native separation outside LIFT or the unloaded UNLOAD load-transfer window (b >= 0.95)")
        released = True
        scratch = fresh_data(model, data)
        distance = float(mujoco.mj_geomDistance(model, scratch, model.geom(f"{request.limb.value.lower()}_geom").id,
                                               model.geom("geom_" + request.source).id, 1., None))
        release = event("SEPARATION", source_phase=phase, limb=request.limb.value, source=request.source,
                        signed_source_geom_distance_m=distance, force_epoch=epoch,
                        distance_epoch="fresh_endpoint_solve", distance_time_s=float(data.time),
                        source_epoch_time_s=float(data.time - dt if epoch == "applied_preintegration_solve" else data.time),
                        load_transfer_fraction=load_transfer_fraction, **current)

    def audit_support(epoch, measured, snapshot):
        nonlocal guard_failure, departure_endpoint
        allowed_contacts = dict(supports)
        if phase in ("SOURCE_ALIGNMENT", "SOURCE_STABILIZE") or phase in ("UNLOAD", "LIFT") and not released:
            allowed_contacts[request.limb] = request.source
        elif phase in ("LANDING", "LOAD", "SETTLE"):
            allowed_contacts[request.limb] = request.target
        allowed = {frozenset((f"{l.value.lower()}_geom", "geom_" + h)) for l, h in allowed_contacts.items()}
        unintended = _unexpected_loaded_contacts(model, measured, allowed)
        feet = manager.foot_sensor.measure(model, measured, scene, fresh=False)
        bad = unintended or any(not f.measurement_valid for f in feet.values())
        bad = bad or not _supported_hold_geometry(feet[opposite], intent[opposite]) or feet[opposite].slipping
        moving = feet[request.limb]
        check_source_phase(moving, epoch)
        departure = coordinated_state.source_departure if coordinated_state is not None else None
        if continuation_tracking and released and departure is not None:
            departure_endpoint = _reference_values(check_source_departure_endpoint(
                model, measured.qpos, departure, time_s=float(measured.time)))
            if not departure_endpoint["feasible"]:
                guard_failure = {"force_epoch": epoch, "source_departure_endpoint": departure_endpoint}
                raise ValueError("Released source geometry violates zero-gap boundary or the fixed 1 mm bridge-end deadline")
        source_contact = source_state(moving)
        bad = bad or released and source_contact["contact_count"] != 0
        loaded = [c for c in moving.contacts if c.normal_force > FORCE_TOLERANCE]
        bad = bad or any(not c.admissible or c.tangential_speed > MAX_SLIP_SPEED for c in loaded)
        if phase in ("SOURCE_ALIGNMENT", "SOURCE_STABILIZE"):
            bad = bad or not _supported_hold_geometry(moving, request.source) or moving.slipping
        elif phase in ("THREE_POINT", "REACH"):
            bad = bad or moving.contacting or moving.supporting
        elif phase in ("LIFT", "UNLOAD") and released:
            bad = bad or moving.contacting or moving.supporting
        if acquisition is not None:
            bad = bad or not _supported_hold_geometry(moving, request.target) or moving.primary_surface != "geom_" + request.target
        bad = bad or any(not snapshot.hands[l].active or not snapshot.hands[l].valid
                        or snapshot.hands[l].region_id != intent[l] for l in (Limb.LEFT_HAND, Limb.RIGHT_HAND))
        if bad:
            guard_failure = {"force_epoch": epoch, "unintended_contacts": unintended,
                             "source_contact": source_contact,
                             "feet": {l.value: asdict(f) for l, f in feet.items()},
                             "hands": {l.value: asdict(h) for l, h in snapshot.hands.items()}}
            raise ValueError("Native support/slip/identity or unintended loaded body contact failed")

    support_admission = {"admitted": False, "contacts": dict(supports),
                         "scope": "candidate reference estimate and native source; not global physical infeasibility"}
    try:
        snapshot = manager.contact_snapshot()
        if measured_tracking:
            phase = "SOURCE_STABILIZE"
            check_source_phase(snapshot.feet[request.limb], "preflight_endpoint")
            phase = "PREFLIGHT"
        points = {l: np.mean([c.point for c in snapshot.feet[l].contacts
                             if c.surface_geom == "geom_" + intent[l] and c.admissible], axis=0)
                  for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)}
        support_admission["native_feet"] = {l.value: asdict(f) for l, f in snapshot.feet.items()}
        support_admission["native_hands"] = {l.value: asdict(h) for l, h in snapshot.hands.items()}
        phase = "SOURCE_STABILIZE"
        audit_support("preflight_applied", data, snapshot)
        audit_support("preflight_endpoint", fresh_data(model, data), snapshot)
        phase = "PREFLIGHT"
        remaining_point = {opposite: points[opposite]}
        estimate = estimate_support_torques(model, scene, profile, data.qpos, supports, foot_points=remaining_point,
                                           **manager._capacity_kwargs(supports))
        candidate = mujoco.MjData(model)
        candidate.qpos[:] = endpoint.qpos
        candidate.eq_active[:] = False
        mujoco.mj_forward(model, candidate)
        target_point = _foot_residual(model, candidate, request.limb, target, geometry).support_point_world
        candidate_points = {opposite: points[opposite], request.limb: target_point}
        endpoint_estimate = estimate_support_torques(model, scene, profile, endpoint.qpos, supports, foot_points=remaining_point,
                                                    **manager._capacity_kwargs(supports))
        landing_estimate = estimate_support_torques(model, scene, profile, endpoint.qpos, new_contacts,
                                                   foot_points=candidate_points, **manager._capacity_kwargs(new_contacts))
        if body_path is not None:
            # Four-contact admission applies only to preparation, never the lifted leg.
            preparation_estimates = []
            for pose in body_path:
                preparation_estimates.append(estimate_support_torques(
                    model, scene, profile, pose, intent, foot_points=points, **manager._capacity_kwargs(intent)))
                preparation_estimates.append(estimate_support_torques(
                    model, scene, profile, pose, supports, foot_points=remaining_point, **manager._capacity_kwargs(supports)))
        support_admission.update(admitted=True, estimate=estimate, endpoint_estimate=endpoint_estimate,
                                 landing_estimate=landing_estimate,
                                 root_balance_residual=estimate["root_balance_residual"])
        ceiling = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        support_admission["motor_utilization_max"] = max(float(np.max(np.abs(
            [e["torques_Nm"][n] for n in names]) / ceiling)) for e in (estimate, endpoint_estimate, landing_estimate))
        if body_path is not None:
            support_admission["preparation_motor_utilization_max"] = max(float(np.max(np.abs(
                [e["torques_Nm"][n] for n in names]) / ceiling)) for e in preparation_estimates)
    except Exception as error:
        phase = "PREFLIGHT"
        if status not in (FootTransferStatus.SOURCE_PHASE_FAILURE, FootTransferStatus.CONTACT_LOSS):
            status = FootTransferStatus.SUPPORT_INFEASIBLE
        reason = str(error)
        support_admission["reason"] = reason
        return finish()

    expected_state = _integration_state(model, data)
    session_token = tracker._session_token()

    @scratch_measurement
    def step(goal, ff, *, planned=False, world=False, continuation=None, reference_index=None,
             nominal_tasks=False, departure_index=None, locked=False):
        nonlocal steps, command, qref, qdref, status, reason, released, release
        nonlocal last_source_state, first_support, acquisition, support_since, expected_state
        nonlocal hand_decisions, guard_failure, last_decisions
        nonlocal reference_generation, tracking_failure
        nonlocal preparation_failure
        nonlocal coordinated_state, rejected_proposal
        before = float(data.time)
        next_coordinated_state, next_generation = None, None
        event_count, source_change_count = len(events), len(source_changes)
        manager.require_session(model, data, scene)
        audit_forces()
        if (manager.profile is not profile or tracker._session_token() != session_token
                or float(model.opt.timestep) != dt or tuple(int(w.number) for w in data.warning) != warnings
                or not np.array_equal(_integration_state(model, data), expected_state)):
            status = FootTransferStatus.CONTROL_FAILURE
            raise ValueError("Live state/session changed outside the authoritative native step")
        audit_support("pre_command_endpoint", fresh_data(model, data), manager.contact_snapshot())
        if measured_tracking and not coordinated_tracking:
            reference_generation = None
        if coordinated_tracking:
            allowed_contacts = dict(supports)
            if not released and phase in ("SOURCE_ALIGNMENT", "SOURCE_STABILIZE", "UNLOAD", "LIFT"):
                allowed_contacts[request.limb] = request.source
            elif phase in ("LANDING", "LOAD", "SETTLE"):
                allowed_contacts[request.limb] = request.target
            target_frame = (coordinated_state.foot_anchors[request.limb]
                            if phase in ("SOURCE_ALIGNMENT", "SOURCE_STABILIZE", "UNLOAD") else
                             frame if phase in ("LOAD", "SETTLE") else desired_frame)
            if contact_tracking and phase == "UNLOAD":
                from .contact_motion import unloading_source_frame
                target_frame = unloading_source_frame(model, request.limb, coordinated_state.anchors[request.limb],
                    canonical_geometry(scene.region(request.source)), before + dt - unload_reference_start_s, preparation_s)
            # Stopping targets still supply a bounded nominal knot for nonleg
            # motors. Both legs are solved afresh, then the hard adapter decides.
            nominal = goal if planned or world else _shape_reference(model, goal, qref, qdref, dt)[0]
            task_options = {}
            if continuation_tracking:
                task_options["interval_clearance"] = True
                task_options["geometry_details"] = False
            if contact_tracking:
                task_options.update(contact_phase=phase, lock_reference=locked, root_guide=contact_root_guide)
                if dynamics is not None:
                    task_options.update(dynamics_data=data, dynamics_manager=manager,
                        moving_weight=(max(0., 1. - load_transfer_fraction) if phase == "UNLOAD" else
                            load_intent["moving_weight"] if phase == "LOAD" else 1.),
                        moving_normal_force_N=(load_intent["moving_normal_force_target_N"]
                            if phase in ("UNLOAD", "LOAD") else None))
            if continuation is not None:
                task_options.update(continuation_plan=continuation, continuation_index=reference_index,
                                    continuation_phase=phase)
            elif continuation_tracking and nominal_tasks and not contact_tracking:
                scratch = mujoco.MjData(model)
                scratch.qpos[:] = nominal
                scratch.eq_active[:] = False
                mujoco.mj_kinematics(model, scratch)
                task_options["foot_tasks"] = {
                    foot: Frame(tuple(scratch.site(f"{foot.value.lower()}_site").xpos), tuple(map(tuple,
                        scratch.geom(f"{foot.value.lower()}_geom").xmat.reshape(3, 3))))
                    for foot in coordinated_state.foot_anchors}
                task_options["preserve_nominal_legs"] = phase == "UNLOAD" and whole_body is not None
            if continuation_tracking and released and (phase == "UNLOAD" or phase == "LIFT" and departure_index is not None):
                departure = coordinated_state.source_departure
                bridge_start = unload_end_time_s if phase == "UNLOAD" else departure_bridge_start_s
                if departure is None:
                    departure = initialize_source_departure(model, data.qpos, data.qpos if dynamics is not None else qref, request.limb, flight_plan,
                        bridge_start_time_s=bridge_start, release_time_s=release["time_s"],
                        reference_index=0 if phase == "UNLOAD" else departure_index - 1, time_s=before)
                    event("SOURCE_DEPARTURE_CORRIDOR", source_pair=departure.source_pair,
                          deadline_time_s=departure.deadline_time_s, intended=False,
                          scope="native release owns this declaration; source interval separation remains UNCERTIFIED")
                elif phase == "LIFT" and departure.plan is not flight_plan:
                    departure = replace(departure, plan=flight_plan)
                task_options["source_departure"] = departure
            sample = sample_coordinated_foot_reference(model, data.qpos, qref, qdref, request.limb,
                target_frame, nominal, dt=dt, spec=request.path, state=coordinated_state,
                landing=phase in ("LANDING", "LOAD", "SETTLE"), measured_time_s=before, reference_time_s=before,
                allowed_pairs=contact_pairs(model, allowed_contacts),
                workspace=contact_workspace if contact_tracking else tracking_workspace, **task_options)
            if not sample.feasible:
                status = FootTransferStatus.REFERENCE_TRACKING_INFEASIBLE
                tracking_failure = {"phase": phase, "time_s": before, **sample.failure}
                if continuation_tracking and phase == "UNLOAD" and preparation_plan is not None:
                    status = FootTransferStatus.PREPARATION_REFERENCE_INFEASIBLE
                    preparation_failure = {"kind": "runtime_reference", **tracking_failure}
                    preparation_plans[-1]["runtime_failure"] = preparation_failure
                rejected_proposal = {"phase": phase, "time_s": before, "failure": dict(sample.failure),
                                     "metadata": _reference_values(sample.metadata)}
                raise ValueError(sample.reason)
            shaped, velocity = np.asarray(sample.q_ref), np.asarray(sample.qd_ref)
            next_coordinated_state = sample.governor_state
            controller_target = sample.metadata.get("controller_targets", {}).get(request.limb, target_frame)
            next_generation = {**_reference_values(sample.metadata), "shaped_frame": asdict(sample.shaped_frame),
                               "desired_frame": asdict(controller_target)}
        elif world:
            allowed_contacts = dict(supports)
            if not released and phase == "LIFT":
                allowed_contacts[request.limb] = request.source
            elif phase in ("LANDING", "LOAD"):
                allowed_contacts[request.limb] = request.target
            sample = sample_world_foot_reference(model, data.qpos, qref, qdref, request.limb,
                desired_frame, goal, dt=dt, root_translation_limit_m=request.path.root_translation_limit_m,
                root_rotation_limit_rad=request.path.root_rotation_limit_rad,
                measured_time_s=before, reference_time_s=before,
                allowed_pairs=contact_pairs(model, allowed_contacts), workspace=tracking_workspace)
            if not sample.feasible:
                status = FootTransferStatus.REFERENCE_TRACKING_INFEASIBLE
                tracking_failure = {"phase": phase, "time_s": before, **sample.failure}
                raise ValueError(sample.reason)
            shaped, velocity = np.asarray(sample.q_ref), np.asarray(sample.qd_ref)
            reference_generation = {key: sample.metadata.get(key) for key in (
                "generation_root_input_time_s", "reference_time_s", "reference_target_time_s",
                "generation_root_qpos", "nominal_root_qpos", "root_translation_m", "root_rotation_rad",
                "nominal_fast_path", "geometry_scope", "non_swing_reference_policy", "measured_joints_adopted",
                "ik_tolerance", "ik_source_kind", "ik_calls", "ik_iterations", "ik_position_error_m",
                "ik_orientation_error_rad")}
            reference_generation.update(shaped_frame=asdict(sample.shaped_frame),
                desired_frame=asdict(desired_frame), geometry_classification=sample.metadata["geometry"]["classification"])
        elif planned:
            try:
                _, shaped, velocity = foot_reference_goal(model, goal, qref, qdref, dt)
            except ValueError as error:
                if preparation_plan is not None and phase == "UNLOAD":
                    status = FootTransferStatus.PREPARATION_REFERENCE_INFEASIBLE
                    preparation_failure = {"kind": "runtime_reference", "stage": "runtime_reference",
                        "sample_index": round((before - preparation_plans[-1]["execution_entry_time_s"]) / dt) + 1,
                        "reason": str(error), **getattr(error, "metadata", {})}
                    preparation_plans[-1]["runtime_failure"] = preparation_failure
                else:
                    status = FootTransferStatus.PATH_PLAN_INFEASIBLE
                raise
        else:
            shaped, velocity = _shape_reference(model, goal, qref, qdref, dt)
        if dynamics is not None:
            command = apply_dynamics_command(model, data, shaped,
                DynamicsCommand(True, "Owned whole-body torque proposal", tuple(sample.metadata["total_motor_torque_Nm"])))
        else:
            command = compute_pose_control(model, data, dict(zip(names, shaped[qi])),
                                           target_velocity=dict(zip(names, velocity[vi])), feedforward=ff)
        if not contact_tracking:
            qref, qdref = shaped.copy(), velocity.copy()
        if coordinated_tracking and not contact_tracking:
            coordinated_state, reference_generation = next_coordinated_state, next_generation
        decisions = manager.evaluate_and_update()
        last_decisions = decisions
        if collect_rows or any(not d.maintain for d in decisions.values()):
            hand_decisions = {l.value: asdict(d) for l, d in decisions.items()}
        if any(not d.maintain for d in decisions.values()):
            status = FootTransferStatus.GRIP_FAILURE
            guard_failure = {"force_epoch": "pre_command_solve", "decisions": copy.deepcopy(hand_decisions)}
            raise ValueError("Bounded grasp failed before native integration")
        audit_forces()
        mujoco.mj_step(model, data)
        steps += 1
        if dynamics is not None and next_generation is not None:
            prediction = next_generation["dynamics"]
            prediction["native_forward_acceleration"] = tuple(data.qacc)
            prediction["native_step_velocity_error_inf"] = float(np.max(np.abs(
                data.qvel - prediction["predicted_next_velocity"])))
        time_advanced = abs(float(data.time) - before - dt) <= 1e-12
        try:
            if not time_advanced or tuple(int(w.number) for w in data.warning) != warnings:
                tracking_failure = dict(stage="native_endpoint", reference_interval_completed=time_advanced,
                    issued_q_ref=tuple(shaped), issued_qd_ref=tuple(velocity), expected_time_s=before + dt,
                    actual_time_s=float(data.time))
                manager.synchronize_from_live()
                raise ValueError("Numerical recovery or discontinuous clock")
            manager.completed_native_step(before, applied_data=data)
        finally:
            if contact_tracking and time_advanced:
                qref, qdref = shaped.copy(), velocity.copy()
                coordinated_state, reference_generation = next_coordinated_state, next_generation
        audit_forces()
        decisions = manager.evaluate_and_update(applied_data=data)
        last_decisions = decisions
        if collect_rows or any(not d.maintain for d in decisions.values()):
            hand_decisions = {l.value: asdict(d) for l, d in decisions.items()}
        if any(not d.maintain for d in decisions.values()):
            status = FootTransferStatus.GRIP_FAILURE
            guard_failure = {"force_epoch": "applied_and_endpoint_solve", "decisions": copy.deepcopy(hand_decisions)}
            raise ValueError("Bounded grasp failed in applied/endpoint solve")
        snapshot = manager.contact_snapshot()
        audit_support("applied_preintegration_solve", data, snapshot)
        audit_support("fresh_endpoint_solve", fresh_data(model, data), snapshot)
        if not _finite_state(model, data) or (np.linalg.norm(data.qvel[:3]) > .10
                or np.linalg.norm(data.qvel[3:6]) > .50 or np.max(np.abs(data.qvel[vi])) > 1.):
            raise ValueError("Explicit transition motion safety bounds failed")
        moving = snapshot.feet[request.limb]
        current = source_state(moving)
        signature = (current["contact_count"], current["supporting"])
        if signature != last_source_state:
            source_changes.append({"time_s": float(data.time), "phase": phase, **current})
            last_source_state = signature
        if not measured_tracking and phase == "LIFT" and not released and not moving.contacts and moving.normal_force == 0.:
            released = True
            scratch = fresh_data(model, data)
            distance = float(mujoco.mj_geomDistance(model, scratch, model.geom(f"{request.limb.value.lower()}_geom").id,
                                                  model.geom("geom_" + request.source).id, 1., None))
            release = event("SEPARATION", limb=request.limb.value, source=request.source,
                            signed_source_geom_distance_m=distance, **current)
        valid_target = (_supported_hold_geometry(moving, request.target) and not moving.slipping
                        and moving.primary_surface == "geom_" + request.target and current["contact_count"] == 0)
        if phase == "LOAD" and valid_target:
            if first_support is None:
                first_support = event("NATIVE_SUPPORT", normal_force_N=moving.normal_force,
                                      foot=asdict(moving))
            if support_since is None:
                support_since = float(data.time)
            if acquisition is None and data.time - support_since >= .1 - 1e-12:
                acquisition = event("ACQUIRED", first_support_time_s=first_support["time_s"],
                                    sustained_s=float(data.time - support_since), normal_force_N=moving.normal_force,
                                    foot=asdict(moving))
        elif phase == "LOAD":
            support_since = None
        tracker.sample_after_step(before)
        if collect_rows:
            sample = row()
            samples.append(sample)
        else:
            native_stats.sample(data, command, snapshot, phase, decisions)
        if path_trace_enabled and (not path_samples or path_samples[-1]["phase"] != phase
                                   or steps % path_sample_stride == 0 or len(events) != event_count
                                   or len(source_changes) != source_change_count):
            save_path_sample(sample if collect_rows else row())
        expected_state = _integration_state(model, data)
        if collect_rows and steps % max(1, round(.05 / dt)) == 0:
            observe(sample)
        return moving

    def leg_goal(frame):
        nonlocal status
        solution = solve_foot_reference(model, data.qpos, request.limb, frame)
        if not solution.converged:
            status = FootTransferStatus.REACH_INFEASIBLE
            raise ValueError("Leg-only local reference failed: " + solution.reason)
        goal = qref.copy()
        goal[leg_q] = np.array(solution.qpos)[leg_q]
        return goal

    def planned_goal(pose):
        # World sampling needs the plan's generation root, not the virtual q_ref
        # root. The sampler itself preserves the incoming reference's root.
        if measured_tracking:
            return np.asarray(pose)
        goal = qref.copy()
        goal[qi] = np.asarray(pose)[qi]
        return goal

    def replan(begin, scope, *, phase="flight"):
        nonlocal status
        status = FootTransferStatus.PATH_PLAN_INFEASIBLE
        world_velocity = None
        planning_seed = qref
        if dynamics is not None:
            from .whole_body_control import nominal_world_seed
            begin = coordinated_state.task_frames.get(request.limb, begin)
            planning_seed = nominal_world_seed(model, qref, data.qpos[:7],
                {**coordinated_state.anchors, **dict(coordinated_state.task_frames), request.limb: begin})
            world_velocity = np.asarray(coordinated_state.task_twists.get(request.limb, (0.,) * 6))
        elif contact_tracking:
            from .contact_motion import reference_twist
            world_velocity = reference_twist(model, data.qpos, qref, qdref, request.limb, data.qvel[:6])
        plan = plan_foot_path(
            model, planning_seed, request.limb, begin, frame, request.path, dt=dt,
            initial_velocity=qdref, measured_qpos=planning_seed if dynamics is not None else data.qpos,
            allowed_pairs=contact_pairs(model, supports),
            source_pair=contact_pairs(model, {request.limb: request.source})[0],
            target_pair=contact_pairs(model, {request.limb: request.target})[0], phase=phase,
            **({"reference_continuation": request.reference_continuation} if continuation_tracking else {}),
            **({"reference_world_velocity": world_velocity} if contact_tracking else {}))
        path_plans.append({"scope": scope, "classification": plan.classification,
                           "reason": plan.reason, "metadata": plan.metadata})
        if not plan.feasible:
            raise ValueError(plan.reason)
        status = FootTransferStatus.SUPPORT_PATH_UNRESOLVED
        support = assess_support_path(plan)
        path_plans[-1]["support"] = support
        if not support["feasible"]:
            path_plans[-1].update(classification=support["classification"], reason=support["reason"])
            raise ValueError(support["reason"])
        event("PATH_PLAN", scope=scope, durations_s=plan.metadata["durations_s"])
        status = FootTransferStatus.CONTROL_FAILURE
        return plan

    def admit_continuation(plan, phase_name, contacts):
        """Preflight every reference knot without advancing the native owner."""
        nonlocal status, tracking_failure, rejected_proposal
        status = FootTransferStatus.REFERENCE_TRACKING_INFEASIBLE
        record = {"phase": phase_name, "feasible": plan.feasible,
                  "classification": plan.classification, "reason": plan.reason,
                  "metadata": _reference_values(plan.metadata), "preflight_complete": False,
                  "observed_time_s": float(data.time), "native_execution": False}
        continuation_plans.append(record)
        if not plan.feasible:
            record["failure"] = _reference_values(plan.failure)
            tracking_failure = {"phase": phase_name, "stage": "continuation_plan", "reason": plan.reason,
                                "plan_failure": record["failure"]}
            raise ValueError(plan.reason)
        if dynamics is not None:
            # Do not advance a trial clock while keeping measured data frozen.
            from .whole_body_control import bind_dynamics_continuation
            bind_dynamics_continuation(model, coordinated_state, plan, 1, phase_name, dt)
            record.update(preflight_complete=True, native_knots=len(plan.qpos) - 1,
                scope="Nominal world-task/guide provision only; per-interval dynamics and actual geometry remain runtime-owned")
            status = FootTransferStatus.CONTROL_FAILURE
            return
        trial = coordinated_state
        trial_root_guide = None
        if contact_tracking:
            from .contact_motion import RootReferenceGuide
            trial_root_guide = RootReferenceGuide((plan.metadata["raw_root_qpos"],), dt, float(data.time))
        target_frame = trial.foot_anchors[request.limb] if phase_name == "SOURCE_ALIGNMENT" else frame
        for index, pose in enumerate(plan.qpos[1:], 1):
            sample = sample_coordinated_foot_reference(model, data.qpos, trial.q_ref, trial.qd_ref,
                request.limb, target_frame, pose, dt=dt, spec=request.path, state=trial,
                landing=True, allowed_pairs=contact_pairs(model, contacts),
                workspace=contact_workspace if contact_tracking else tracking_workspace,
                continuation_plan=plan, continuation_index=index, continuation_phase=phase_name,
                interval_clearance=True, geometry_details=False,
                **({"measured_time_s": trial.time_s, "reference_time_s": trial.time_s,
                    "root_guide": trial_root_guide} if contact_tracking else {}))
            if not sample.feasible:
                tracking_failure = {"phase": phase_name, "preflight": True, "reference_index": index, **sample.failure}
                rejected_proposal = {"phase": phase_name, "failure": dict(sample.failure),
                                     "metadata": _reference_values(sample.metadata)}
                record["failure"] = tracking_failure
                raise ValueError(sample.reason)
            trial = sample.governor_state
        record.update(preflight_complete=True, native_knots=len(plan.qpos) - 1)
        status = FootTransferStatus.CONTROL_FAILURE

    status = FootTransferStatus.CONTROL_FAILURE
    try:
        if continuation_tracking:
            from .contact_reference import plan_contact_alignment
            status = FootTransferStatus.REFERENCE_TRACKING_INFEASIBLE
            if dynamics is not None:
                from .whole_body_control import plan_dynamics_continuation
                alignment_plan = plan_dynamics_continuation(model, data.qpos, coordinated_state, dt=dt,
                    spec=request.reference_continuation, phase="alignment", clearance_m=request.path.clearance_margin_m)
            else:
                alignment_plan = plan_contact_alignment(model, data.qpos, qref, qdref, dt=dt,
                    spec=request.reference_continuation, foot_anchors=coordinated_state.foot_anchors,
                    allowed_pairs=contact_pairs(model, intent), clearance_m=request.path.clearance_margin_m,
                    workspace=tracking_workspace, path_spec=request.path,
                    incoming_qdd_ref=coordinated_state.qdd_ref or None,
                    **({"contact_anchors": coordinated_state.anchors} if contact_tracking else {}))
            admit_continuation(alignment_plan, "SOURCE_ALIGNMENT", intent)
            enter("SOURCE_ALIGNMENT")
            for index, pose in enumerate(alignment_plan.qpos[1:], 1):
                step(np.asarray(pose), allocation(intent)["torques_Nm"], planned=True,
                     continuation=alignment_plan, reference_index=index)
            event("SOURCE_ALIGNED", reference_index=len(alignment_plan.qpos) - 1)
            tracker = ReadinessTracker(model, data, manager)
        enter("SOURCE_STABILIZE")
        for _ in range(round(2. / dt)):
            step(qref if continuation_tracking else seed, allocation(intent)["torques_Nm"])
            if tracker.evidence.ready:
                event("SOURCE_READY")
                break
        if not tracker.evidence.ready:
            status = FootTransferStatus.INITIALIZATION_FAILURE
            raise ValueError("Source did not reach sustained Stage3 readiness")
        if preparation_plan is not None:
            changed = (not np.array_equal(qref, preparation_plan.qpos[0])
                       or not np.array_equal(qdref, preparation_plan.qd_ref[0]))
            if changed:
                plan_preparation("phase_entry")
            preparation_plans[-1].update(execution_entry_time_s=float(data.time),
                                        history_checked=True, replanned_at_entry=changed)
            status = FootTransferStatus.CONTROL_FAILURE
        enter("UNLOAD")
        unload_reference_start_s = float(data.time)
        source_hold = qref.copy() if continuation_tracking else seed
        ff4 = allocation(intent)["torques_Nm"] if not measured_tracking else None
        preparation_s = request.unload_s if whole_body is None else whole_body.prepare_s
        unload_end_time_s = float(data.time) + preparation_s
        for i in range(round(preparation_s / dt)):
            b, _ = minimum_jerk((i + 1) * dt, preparation_s)
            load_transfer_fraction = b
            if measured_tracking:
                ff = transition_allocation(1. - b, intent)
            else:
                ff3 = allocation(supports)["torques_Nm"]
                ff = {n: (1 - b) * ff4[n] + b * ff3[n] for n in names}
            goal = source_hold
            if preparation_plan is not None:
                goal = np.asarray(preparation_plan.qpos[i + 1])
            elif whole_body is not None:
                from .whole_body_motion import preparation_reference
                goal = preparation_reference(model, body_path, (i + 1) * dt, preparation_s)
            step(goal, ff, planned=preparation_plan is not None, world=False,
                 nominal_tasks=continuation_tracking and whole_body is not None)
        if measured_tracking:
            moving = manager.contact_snapshot().feet[request.limb]
            current = source_state(moving)
            passed = moving.measurement_valid and current["normal_force_N"] <= MIN_FOOT_LOAD
            event("UNLOAD_GATE", passed=bool(passed), own_source_normal_force_N=current["normal_force_N"])
            if not passed:
                status = FootTransferStatus.SOURCE_PHASE_FAILURE
                source_phase_failure = {"phase": phase, "time_s": float(data.time), **current}
                raise ValueError("Measured own-source compression exceeds 5 N before launch")
        scratch = fresh_data(model, data)
        site = scratch.site(f"{request.limb.value.lower()}_site")
        begin = Frame(tuple(site.xpos), tuple(map(tuple, scratch.geom(f"{request.limb.value.lower()}_geom").xmat.reshape(3, 3))))
        clear = Frame(tuple(np.array(begin.position) + request.lift_m * np.array(frame.normal)), begin.rotation)
        if request.airborne_pitch_rad:
            # A raised flight can need toe-down ankle room. The target landing
            # frame and every native loaded-foot requirement remain unchanged.
            c, s = math.cos(request.airborne_pitch_rad), math.sin(request.airborne_pitch_rad)
            rotation = np.array(begin.rotation) @ np.array(((1., 0., 0.), (0., c, -s), (0., s, c)))
            clear = Frame(clear.position, tuple(map(tuple, rotation)))
        if request.path is not None:
            flight_plan = replan(begin, "post_unload; current measured root and continuous reference rates")
        enter("LIFT")
        departure_bridge_start_s = float(data.time)
        if request.path is None:
            for i in range(round(request.lift_s / dt)):
                desired_frame = _lift_frame(begin, clear, (i + 1) * dt, request)
                step(leg_goal(desired_frame), allocation(supports)["torques_Nm"])
        else:
            for bridge, poses, frames in ((True, flight_plan.bridge_qpos, flight_plan.bridge_frames),
                                          (False, flight_plan.lift_qpos, flight_plan.lift_frames)):
                for index, (pose, desired_frame) in enumerate(zip(poses, frames), 1):
                    step(planned_goal(pose), allocation(supports)["torques_Nm"],
                         planned=True, world=measured_tracking, nominal_tasks=continuation_tracking,
                         departure_index=index if bridge else None)
        if not released or manager.contact_snapshot().feet[request.limb].contacting:
            status = FootTransferStatus.CONTACT_LOSS
            raise ValueError("Moving foot did not physically separate by lift completion")
        enter("THREE_POINT")
        support_ref = qref.copy()
        if contact_tracking:
            desired_frame = flight_plan.lift_frames[-1]
        elif measured_tracking:
            support_ref[root_q:root_q + 7] = np.asarray(flight_plan.lift_qpos[-1])[root_q:root_q + 7]
        for _ in range(round(request.support_s / dt)):
            step(support_ref, allocation(supports)["torques_Nm"], world=measured_tracking,
                 nominal_tasks=continuation_tracking)
        scratch = fresh_data(model, data)
        site = scratch.site(f"{request.limb.value.lower()}_site")
        begin = Frame(tuple(site.xpos), tuple(map(tuple, scratch.geom(f"{request.limb.value.lower()}_geom").xmat.reshape(3, 3))))
        if request.path is not None:
            reach_plan = replan(begin, "post_three_point; measured swing-start frame", phase="reach")
        enter("REACH")
        reach_ticks = (round((request.reach_s + request.contact_timeout_s) / dt) if reach_plan is None else
                        len(reach_plan.bridge_qpos) + len(reach_plan.reach_qpos) + round(request.contact_timeout_s / dt))
        landing_admitted = False
        for i in range(reach_ticks):
            if reach_plan is None:
                if phase == "REACH" and i * dt >= request.reach_s - .25 - 1e-12:
                    enter("LANDING")
                desired_frame = reach_frame(begin, frame, i * dt, request.reach_s, request.clearance_m)
            else:
                bridge_count = len(reach_plan.bridge_qpos)
                index = i - bridge_count
                if phase == "REACH" and index + 1 >= 3 * len(reach_plan.reach_qpos) // 4:
                    enter("LANDING")
                if index < 0:
                    pose, desired_frame = reach_plan.bridge_qpos[i], reach_plan.bridge_frames[i]
                else:
                    index = min(index, len(reach_plan.reach_qpos) - 1)
                    pose, desired_frame = reach_plan.reach_qpos[index], reach_plan.reach_frames[index]
            if fault == "support_loss" and i == round(.3 / dt):
                audit_forces()
                if not np.array_equal(_integration_state(model, data), expected_state):
                    status = FootTransferStatus.CONTROL_FAILURE
                    raise ValueError("Live state changed before declared fault")
                body = model.geom(f"{opposite.value.lower()}_geom").bodyid[0]
                owned_force = (body, data.xfrc_applied[body, :3].copy(), np.array([1500., 0., 0.]))
                data.xfrc_applied[body, :3] = owned_force[2]
                expected_state = _integration_state(model, data)
            if reach_plan is None:
                moving = step(leg_goal(desired_frame), allocation(supports)["torques_Nm"])
            else:
                moving = step(planned_goal(pose), allocation(supports)["torques_Nm"],
                              planned=True, world=measured_tracking, nominal_tasks=continuation_tracking)
            touch = [c for c in moving.contacts if c.surface_geom == "geom_" + request.target
                     and c.admissible and c.normal_force > 0. and c.tangential_speed <= MAX_SLIP_SPEED]
            if phase == "LANDING" and touch:
                if touchdown is None:
                    touchdown = event("TOUCHDOWN", normal_force_N=sum(c.normal_force for c in touch),
                                      supporting=moving.supporting, foot=asdict(moving))
                landing_point = np.mean([c.point for c in touch], axis=0)
                if dynamics is not None:
                    actual_site = fresh_data(model, data).site(request.limb.value.lower() + "_site").xpos
                    if np.linalg.norm(actual_site - frame.position) > .001:
                        continue  # Keep settling inside the original contact timeout.
                landing_admitted = True
                break
        if touchdown is None or not landing_admitted:
            status = FootTransferStatus.LANDING_FAILURE
            raise ValueError("No compressive own-target native touchdown before contact timeout")
        load_ticks = round(request.load_s / dt)
        if continuation_tracking:
            from .contact_reference import plan_contact_capture
            status = FootTransferStatus.REFERENCE_TRACKING_INFEASIBLE
            if dynamics is not None:
                capture_plan = plan_dynamics_continuation(model, data.qpos, coordinated_state, dt=dt,
                    spec=request.reference_continuation, phase="capture", moving=request.limb, target=frame,
                    clearance_m=request.path.clearance_margin_m)
            else:
                capture_plan = plan_contact_capture(model, data.qpos, qref, qdref, request.limb, frame,
                    dt=dt, spec=request.reference_continuation, foot_anchors=coordinated_state.foot_anchors,
                    allowed_pairs=contact_pairs(model, new_contacts), clearance_m=request.path.clearance_margin_m,
                    workspace=tracking_workspace, path_spec=request.path,
                    incoming_qdd_ref=coordinated_state.qdd_ref or None,
                    **({"contact_anchors": coordinated_state.anchors} if contact_tracking else {}))
            if capture_plan.feasible:
                capture_ticks = len(capture_plan.qpos) - 1
                capture_stop_s = capture_ticks * dt
                if not 1 <= capture_ticks <= load_ticks:
                    tracking_failure = {"phase": "LOAD", "stage": "capture_duration",
                        "capture_stop_s": capture_stop_s, "load_s": request.load_s,
                        "reason": "Capture stop must fit inside the original LOAD duration"}
                    raise ValueError(tracking_failure["reason"])
            admit_continuation(capture_plan, "LOAD", new_contacts)
        enter("LOAD")
        load_start = float(data.time)
        desired_frame = frame
        capture_hold = None
        if measured_tracking and not continuation_tracking:
            load_reference, load_velocity = qref.copy(), qdref.copy()
            load_nominal = qref.copy()
            # One LOAD-entry generation frame anchors every landing motor knot;
            # the virtual reference root is never interpolated into this curve.
            load_nominal[root_q:root_q + 7] = (coordinated_state.generation_root_qpos if coordinated_tracking
                                               else data.qpos[root_q:root_q + 7])
            landing = solve_foot_reference(model, load_nominal, request.limb, frame, workspace=tracking_workspace,
                                            tolerance=MEASURED_ROOT_IK_TOLERANCE)
            if not landing.converged:
                status = FootTransferStatus.REFERENCE_TRACKING_INFEASIBLE
                tracking_failure = {"phase": phase, "stage": "landing_alignment", "reason": landing.reason}
                raise ValueError("Landing alignment IK: " + landing.reason)
            # Touchdown must not abruptly stop coordinated non-swing references.
            delta = np.asarray(landing.qpos)[qi] - load_reference[qi]
            vt = load_velocity[vi] * request.load_s
            alignment = mujoco.MjData(model)
            alignment.eq_active[:] = False
        for i in range(load_ticks):
            b, _ = minimum_jerk((i + 1) * dt, request.load_s)
            if continuation_tracking:
                ff = transition_allocation(b, new_contacts)
                if i < capture_ticks:
                    step(np.asarray(capture_plan.qpos[i + 1]), ff,
                         planned=True, continuation=capture_plan, reference_index=i + 1)
                    if i + 1 == capture_ticks:
                        if np.any(qdref[vi] != 0.):
                            status = FootTransferStatus.REFERENCE_TRACKING_INFEASIBLE
                            tracking_failure = {"phase": phase, "stage": "capture_stop",
                                "reason": "Capture reference must stop before entering its LOAD hold"}
                            raise ValueError(tracking_failure["reason"])
                        capture_hold = qref.copy()
                        capture_hold[root_q:root_q + 7] = coordinated_state.generation_root_qpos
                        capture_stop_time_s = float(data.time)
                        event("CAPTURE_REFERENCE_STOPPED", capture_stop_s=capture_stop_s,
                              load_s=request.load_s, remaining_load_s=request.load_s - capture_stop_s,
                              reference_index=capture_ticks)
                else:
                    step(capture_hold, ff, planned=True, nominal_tasks=True, locked=contact_tracking)
            elif measured_tracking:
                s = (i + 1) * dt / request.load_s
                pose = load_nominal.copy()
                pose[qi] = (load_reference[qi] + vt * s + (10 * delta - 6 * vt) * s ** 3
                            + (-15 * delta + 8 * vt) * s ** 4 + (6 * delta - 3 * vt) * s ** 5)
                alignment.qpos[:] = pose
                mujoco.mj_kinematics(model, alignment)
                desired_frame = (frame if coordinated_tracking else Frame(
                    tuple(alignment.site(f"{request.limb.value.lower()}_site").xpos),
                    tuple(map(tuple, alignment.geom(f"{request.limb.value.lower()}_geom").xmat.reshape(3, 3)))))
                step(pose, transition_allocation(b, new_contacts), world=True)
            else:
                ff3, ff4 = allocation(supports)["torques_Nm"], allocation(new_contacts)["torques_Nm"]
                step(leg_goal(frame), {n: (1 - b) * ff3[n] + b * ff4[n] for n in names})
        load_complete = float(data.time)
        event("LOAD_COMPLETE", duration_s=load_complete - load_start)
        if acquisition is None:
            status = FootTransferStatus.LANDING_FAILURE
            raise ValueError("Target did not sustain native support for 0.1s during full loading")
        if continuation_tracking:
            if np.any(qdref[vi] != 0.):
                status = FootTransferStatus.REFERENCE_TRACKING_INFEASIBLE
                tracking_failure = {"phase": phase, "stage": "terminal_stop",
                                    "reason": "Final coordinated motor reference is not exactly stopped"}
                raise ValueError("Final coordinated motor reference must stop before static admission")
            if dynamics is not None:
                settled_reference = dynamics_reference(model, qref, new_contacts, contact_root_guide.at(float(data.time)))
            else:
                produced = qref.copy()
                produced[root_q:root_q + 7] = coordinated_state.generation_root_qpos
                settled_reference, _ = initialize_static_reference(model, mujoco.MjData(model),
                    replace(scene, start_configuration=new_contacts), profile, produced, new_contacts,
                    **manager._capacity_kwargs(new_contacts))
        else:
            final_pose = solve_contact_pose(model, scene, profile, data.qpos, new_contacts,
                                            **manager._capacity_kwargs(new_contacts))
            if not final_pose.admitted:
                raise ValueError("Loaded state could not form an admitted final reference: " + final_pose.reason)
            settled_reference = final_pose.reference
        enter("SETTLE")
        settle_start, settle_goal = qref.copy(), np.array(settled_reference.qpos)
        tangent = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, tangent, 1., settle_start, settle_goal)
        tracker = ReadinessTracker(model, data, manager)
        reference_stopped = False
        for i in range(round(request.settle_timeout_s / dt)):
            b, _ = minimum_jerk((i + 1) * dt, .5)
            goal = settle_start.copy()
            mujoco.mj_integratePos(model, goal, tangent, b)
            step(settle_goal if continuation_tracking else goal, allocation(new_contacts)["torques_Nm"],
                 planned=continuation_tracking, nominal_tasks=continuation_tracking, locked=contact_tracking)
            stopped = ((i + 1) * dt >= .5 and np.max(np.abs(qref[qi] - settle_goal[qi])) <= 1e-10
                       and np.max(np.abs(qdref[vi])) <= 1e-8)
            if continuation_tracking:
                stopped = ((i + 1) * dt >= .5 and np.array_equal(qref[qi], settle_goal[qi])
                           and not np.any(qdref[vi] != 0.))
            if stopped and not reference_stopped:
                reference_stopped = True
                tracker = ReadinessTracker(model, data, manager)
                event("REFERENCE_STOPPED")
            if stopped and tracker.evidence.ready:
                if contact_tracking:
                    if dynamics is not None:
                        settled_reference = dynamics_reference(model, qref, new_contacts, contact_root_guide.at(float(data.time)))
                    else:
                        produced = qref.copy()
                        produced[root_q:root_q + 7] = data.qpos[root_q:root_q + 7]
                        settled_reference, _ = initialize_static_reference(model, mujoco.MjData(model),
                            replace(scene, start_configuration=new_contacts), profile, produced, new_contacts,
                            **manager._capacity_kwargs(new_contacts))
                status, reason = FootTransferStatus.SUCCESS, "Separated, natively landed/loaded and sustained new Stage3 readiness"
                final_reference = settled_reference
                if contact_tracking:
                    from .contact_motion import finish_contact_move
                    coordinated_state = finish_contact_move(model, coordinated_state, settled_reference,
                        request.limb, frame, new_contacts)
                event("FINAL_READY")
                break
        else:
            status, reason = FootTransferStatus.TIMEOUT, "Post-load admitted-reference readiness timeout"
    except Exception as error:
        if error is observer_error:
            raise
        if guard_failure is not None and status != FootTransferStatus.GRIP_FAILURE:
            status = FootTransferStatus.CONTACT_LOSS
        reason = str(error)
    finally:
        if owned_force is not None:
            body, original, declared = owned_force
            force = data.xfrc_applied[body, :3]
            # Caller replacements are no longer owned by this executor.
            unchanged = force == declared
            force[unchanged] = original[unchanged]
            owned_force = None
    return finish()
