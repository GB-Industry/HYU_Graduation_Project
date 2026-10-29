"""Bounded foot reference guides, never native success or global infeasibility.

Pass the selected motion, and the EXACT incoming reference, to execute_transfer.
Selection does not adopt a scratch pose, initialize live data, or change timing,
control, contact, fatigue or readiness rules. The executor repeats its preflight.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import math
from numbers import Real
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np

from . import whole_body_motion
from .contact_geometry import ContactMode, Frame, canonical_geometry
from .contact_ik import HandReferenceResult, solve_foot_reference
from .grasp import AttachmentStateError
from .locomotion import _supported_hold_geometry
from .motion_support import estimate_support_torques
from .runtime import validate_reference_pose
from .schema import Limb
from .static_state import (StaticReference, _canonical_surface, _finite_state,
                           _integration_state, _unexpected_loaded_contacts,
                           initialize_static_reference)
from .support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, fresh_data
from .transfer_feasibility import _freeze
from .transfers import TransferRequest, _request_error
from .whole_body_motion import WholeBodyMotion, prepare_whole_body, reference_frames


FOOT_REFERENCE_CANDIDATES = (
    "stock", "stock_lateral_half_rise", "stock_lateral_no_rise",
    "half_lateral_no_rise", "no_translation", "small_down",
)


@dataclass(frozen=True)
class FootCandidateAssessment:
    feasible: bool
    classification: str
    reason: str
    motion: WholeBodyMotion | None
    geometric_feasible: bool | None
    support_feasible: bool | None
    source_reference: StaticReference | None
    preparation_qpos: tuple[tuple[float, ...], ...]
    endpoint: HandReferenceResult | None
    diagnostics: Mapping

    def __post_init__(self):
        object.__setattr__(self, "preparation_qpos", tuple(tuple(float(v) for v in q)
                                                         for q in self.preparation_qpos))
        object.__setattr__(self, "diagnostics", _freeze(self.diagnostics))


@dataclass(frozen=True)
class FootCandidateSelection:
    """Ordered attempted assessments only; the first passing candidate ends search.

    Assessment timing is always 4 s / 81 preparation samples. Only ``motion``
    carries the optional execution preparation duration. Feasible means sampled
    scratch geometry/admission and static estimates, NOT dynamic certification.
    """

    feasible: bool
    selected_name: str | None
    motion: WholeBodyMotion | None
    assessments: tuple[tuple[str, FootCandidateAssessment], ...]
    classification: str
    reason: str

    def __post_init__(self):
        object.__setattr__(self, "assessments", tuple((name, result) for name, result in self.assessments))


def _session_stamp(model, data, scene, profile, reference, manager):
    """Include solver outputs and lifecycle identities, not just integration qpos."""
    state = hashlib.sha256(_integration_state(model, data).tobytes())
    for name in ("ctrl", "qacc", "qacc_warmstart", "qfrc_actuator", "qfrc_constraint",
                 "efc_force", "eq_active", "qfrc_applied", "xfrc_applied"):
        state.update(getattr(data, name).tobytes())
    # Binary save is available on older MuJoCo versions without mj_serializeModel.
    compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=compiled)
    owners = (id(reference), id(manager.model), id(manager.data), id(manager.scene), id(manager.profile),
              id(manager._attachments), tuple((l, id(a)) for l, a in manager._attachments.items()),
              id(manager.capture_events), tuple(id(e) for e in manager.capture_events),
              id(manager.releases), len(manager.releases), manager.initialized,
              id(getattr(manager, "_constraints", None)), id(getattr(manager, "foot_sensor", None)),
              id(getattr(manager, "grip_controller", None)))
    fatigue = {name: value for name, value in vars(manager).items() if name.startswith("_fatigue")}
    source = repr(_freeze((scene, profile, reference, manager._attachments, manager.capture_events,
                           manager.releases, manager.last_capture_failure, fatigue,
                           getattr(manager, "_constraints", None), manager.mode)))
    return (state.hexdigest(), hashlib.sha256(compiled.tobytes()).hexdigest(), owners,
            hashlib.sha256(source.encode()).hexdigest(),
            tuple((int(w.number), int(w.lastinfo)) for w in data.warning))


def _assess_foot_candidate(model, data, scene, profile, reference, manager, request, motion):
    started = perf_counter()
    state = _integration_state(model, data)
    diagnostics = {"backend": "mujoco_scratch", "native_execution": False,
                   "scope": "local sampled geometry/static estimates; dynamics, capture and readiness untested",
                   "actual_integration_state": tuple(state), "actual_qpos": tuple(data.qpos),
                   "actual_state_digest": hashlib.sha256(state.tobytes()).hexdigest(),
                   "preparation_results": [], "candidate_support": [], "path_admitted_count": 0}
    source = endpoint = None
    path = ()
    geometric = support = None
    stage = "source"

    def finish(classification, reason, feasible=False):
        diagnostics["wall_s"] = perf_counter() - started
        return FootCandidateAssessment(feasible, classification, reason, motion, geometric, support,
                                       source, path, endpoint, diagnostics)

    def failed_result(result, index, root_target):
        qpos = np.asarray(result.qpos)
        margins = {model.joint(j).name: float(min(qpos[int(model.jnt_qposadr[j])] - model.jnt_range[j, 0],
                                                 model.jnt_range[j, 1] - qpos[int(model.jnt_qposadr[j])]))
                   for j in range(model.njnt) if model.jnt_limited[j]}
        diagnostics.update(failed_result=result, failed_qpos=tuple(qpos), failed_stage=stage,
                           failed_sample_index=index, failed_root_height_m=float(qpos[2]),
                           failed_requested_root_height_m=float(root_target.position[2]),
                           failed_limb_residuals=getattr(result, "residuals", ()),
                           rom_margins_rad=margins,
                           active_rom_limits=tuple(n for n, margin in margins.items() if margin <= 1e-5),
                           active_rom_tolerance_rad=1e-5)
        if stage == "endpoint":
            diagnostics["failed_limb_residuals"] = {request.limb: {
                "position_error_m": result.position_error, "orientation_error_rad": result.orientation_error,
                "orientation_alignment": result.orientation_alignment}}

    try:
        manager.require_session(model, data, scene)
        error = _request_error(scene, request, float(model.opt.timestep))
        if error:
            return finish(*error)
        if not request.limb.is_foot:
            return finish("UNSUPPORTED_PRIMITIVE", "This selector assesses foot transfers only")
        if request.whole_body is not None:
            return finish("INVALID_REQUEST", "Supply a transfer without a pre-existing whole-body goal")
        if (manager.mode != ContactMode.PHYSICAL or manager.profile is not profile
                or not _finite_state(model, data) or data.qfrc_applied.any() or data.xfrc_applied.any()):
            return finish("SOURCE_INFEASIBLE", "Require the owned physical profile, finite state and zero external forces")
        from .whole_body_control import geometric_planning_reference, DynamicsReference
        if isinstance(reference, DynamicsReference):
            diagnostics["geometric_planning_reference_only"] = True
            reference = geometric_planning_reference(model, scene, profile, reference,
                **manager._capacity_kwargs(reference.contact_intent))
        if not isinstance(reference, StaticReference):
            return finish("SOURCE_INFEASIBLE", "Require the exact incoming StaticReference")
        if (set(reference.contact_intent) != set(Limb)
                or any(not isinstance(l, Limb) for l in reference.contact_intent)):
            return finish("SOURCE_INFEASIBLE", "Reference requires all four actual Limb keys")
        seed = np.asarray(reference.qpos)
        validate_reference_pose(model, seed)
        validate_reference_pose(model, data.qpos)
        joints = model.actuator_trnid[:, 0]
        names = [model.joint(int(j)).name for j in joints]
        if (set(reference.target_pose) != set(names)
                or any(isinstance(reference.target_pose[n], bool) or not isinstance(reference.target_pose[n], Real)
                       or not math.isfinite(reference.target_pose[n])
                       or reference.target_pose[n] != seed[int(model.jnt_qposadr[j])]
                       for n, j in zip(names, joints))):
            return finish("SOURCE_INFEASIBLE", "Reference target_pose must exactly match compiled hinge coordinates")
        intent = dict(request.source_contacts)
        snapshot = manager.contact_snapshot()
        diagnostics["native_contacts"] = snapshot
        if dict(reference.contact_intent) != intent or snapshot.configuration != intent:
            return finish("SOURCE_INFEASIBLE", "Request, incoming reference and actual native source must agree")
        supports = {l: h for l, h in intent.items() if l != request.limb}
        for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
            hand = snapshot.hands[limb]
            if (not hand.active or not hand.valid or not hand.measurement_valid or hand.capacity is None
                    or hand.region_id != intent[limb]
                    or not np.isfinite([hand.load, hand.capacity, *hand.force_world]).all()
                    or hand.load > hand.capacity or np.linalg.norm(manager._reaction(limb, data)) > hand.capacity):
                return finish("SOURCE_INFEASIBLE", "Actual native hands must be valid and within remaining capacity")
        native_points = {}
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            foot = snapshot.feet[limb]
            own = [c for c in foot.contacts if c.surface_geom == "geom_" + intent[limb] and c.admissible]
            if (not foot.measurement_valid or not foot.supporting or foot.slipping or not own
                    or foot.normal_force <= MIN_FOOT_LOAD or foot.tangential_speed > MAX_SLIP_SPEED
                    or not np.isfinite([foot.normal_force, foot.tangential_speed, foot.friction_utilization]).all()
                    or not _supported_hold_geometry(foot, intent[limb])
                    or any(c.normal_force > FORCE_TOLERANCE and not c.admissible for c in foot.contacts)):
                return finish("SOURCE_INFEASIBLE", "Both feet require own native source support without slip")
            native_points[limb] = np.mean([c.point for c in own], axis=0).copy()
        measured = fresh_data(model, data)
        allowed = {frozenset((f"{l.value.lower()}_geom", "geom_" + h)) for l, h in intent.items()}
        if (_unexpected_loaded_contacts(model, data, allowed)
                or _unexpected_loaded_contacts(model, measured, allowed)):
            return finish("SOURCE_INFEASIBLE", "Actual source has unexpected loaded contacts")
        for limb, hold in (*intent.items(), (request.limb, request.target)):
            _canonical_surface(model, measured, scene.region(hold))
        target = _canonical_surface(model, measured, scene.region(request.target)).foot_frame
        configured = replace(scene, start_configuration=intent)
        source, _ = initialize_static_reference(model, mujoco.MjData(model), configured, profile,
                                                 seed, intent, **manager._capacity_kwargs(intent))
        diagnostics.update(source_admitted=True, target_frame=target, native_foot_points_world_m=native_points,
                           compiled_rom_rad={model.joint(j).name: tuple(model.jnt_range[j])
                                             for j in range(model.njnt) if model.jnt_limited[j]})
        if motion is None:
            return finish("INVALID_REQUEST", "No candidate motion")
        actual_root, _ = reference_frames(model, data.qpos)
        diagnostics.update(actual_root=actual_root, requested_root_delta_m=tuple(
            np.asarray(motion.root_target.position) - actual_root.position))
        stage = "prepare"
        original = whole_body_motion.solve_whole_body_reference

        def record_solve(*args, **kwargs):
            result = original(*args, **kwargs)
            index = len(diagnostics["preparation_results"])
            diagnostics["preparation_results"].append(result)
            if not result.converged:
                failed_result(result, index, kwargs["root_target"])
            return result

        # Keep the primitive's actual 81 solves/admissions, including its failures.
        with patch.object(whole_body_motion, "solve_whole_body_reference", new=record_solve):
            _, path, _ = prepare_whole_body(model, scene, profile, reference, motion)
        stage = "path_admission"
        for index, pose in enumerate(path):
            diagnostics["admission_sample_index"] = index
            initialize_static_reference(model, mujoco.MjData(model), configured, profile, pose, intent,
                                        **manager._capacity_kwargs(intent))
            diagnostics["path_admitted_count"] += 1
        stage = "endpoint"
        endpoint = solve_foot_reference(model, path[-1], request.limb, target)
        if not endpoint.converged:
            geometric = False
            failed_result(endpoint, len(path) - 1, motion.root_target)
            return finish("ROM_LIMITED_SEARCH" if diagnostics["active_rom_limits"] else "LOCAL_SEARCH_UNRESOLVED",
                          endpoint.reason)
        geometric = True
        stage = "support"
        ceiling = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        diagnostics["motor_ceiling_Nm"] = tuple(ceiling)
        support = True

        def record_support(pose, contacts, phase, index, points=None):
            nonlocal support
            evidence = {"phase": phase, "index": index, "contacts": contacts, "admitted": False,
                        "point_source": "own native source contacts" if points is not None else
                                        "prepared/reference sole geometry; not native support proof"}
            try:
                estimate = estimate_support_torques(model, scene, profile, pose, contacts,
                                                    foot_points=points, **manager._capacity_kwargs(contacts))
                utilization = float(np.max(np.abs([estimate["torques_Nm"][n] for n in names]) / ceiling))
                if not math.isfinite(utilization) or utilization > 1.:
                    raise ValueError("Support reference exceeds original motor capability")
                evidence.update(admitted=True, estimate=estimate, motor_utilization_max=utilization)
            except ValueError as error:
                evidence["reason"] = str(error)
                support = False
            diagnostics["candidate_support"].append(evidence)

        remaining = {l: p.copy() for l, p in native_points.items() if l in supports}
        record_support(data.qpos.copy(), supports, "actual_three", 0, remaining)
        for index, pose in enumerate(path):
            record_support(pose, intent, "prepare_four", index)
            record_support(pose, supports, "prepare_three", index)
        diagnostics["prepared_support_frames"] = {l: f for l, f in reference_frames(model, path[-1])[1].items()
                                                   if l in supports}
        record_support(endpoint.qpos, supports, "endpoint_three", 0)
        record_support(endpoint.qpos, {**intent, request.limb: request.target}, "landing_four", 0)
        if not support:
            return finish("SUPPORT_INFEASIBLE", "; ".join(dict.fromkeys(
                e["reason"] for e in diagnostics["candidate_support"] if not e["admitted"])))
        return finish("GEOMETRICALLY_FEASIBLE", "Sampled preparation and leg endpoint admitted with static estimates; "
                      "no native execution, capture or readiness certificate", True)
    except (ValueError, KeyError, AttachmentStateError) as error:
        diagnostics.update(failed_stage=stage, error=str(error))
        results = diagnostics["preparation_results"]
        if stage == "prepare" and results:
            failed_result(results[-1], len(results) - 1, results[-1].root_target)
            geometric = False if not results[-1].converged else None
        elif stage == "path_admission":
            index = diagnostics["admission_sample_index"]
            failed_result(results[index], index, results[index].root_target)
        if stage == "source":
            return finish("SOURCE_INFEASIBLE", str(error))
        if diagnostics.get("active_rom_limits"):
            return finish("ROM_LIMITED_SEARCH", str(error))
        return finish("LOCAL_SEARCH_UNRESOLVED", str(error))


def choose_foot_reference(model, data, scene, profile, reference, manager, request: TransferRequest,
                          *, prepare_s=4., candidate_admission=None) -> FootCandidateSelection:
    """Try at most six generic translations on the unchanged owned session.

    Stock is exactly ascending_sequence.foot_motion on current live geometry.
    Alternatives shrink that guide, without changing root orientation or waist.
    Assessment stays at 4 s; prepare_s overrides only the returned execution guide.
    Optional candidate_admission adds pure local checks before first-pass selection;
    a rejected candidate remains diagnostic evidence and search continues in order.
    Neither exhaustion nor a failed local IK proves physical impossibility.
    """
    dt = float(model.opt.timestep)
    if (isinstance(prepare_s, bool) or not isinstance(prepare_s, Real)
            or not math.isfinite(prepare_s) or prepare_s <= 0 or not math.isfinite(dt) or dt <= 0
            or not math.isfinite(intervals := prepare_s / dt)
            or abs(intervals - round(intervals)) > 1e-8
            or abs(4. / dt - round(4. / dt)) > 1e-8):
        raise ValueError("prepare_s requires positive finite integral native intervals; assessment is fixed at 4 s")
    if candidate_admission is not None and not callable(candidate_admission):
        raise ValueError("candidate_admission must be callable or None")

    def value_only(value):
        if isinstance(value, Mapping):
            return all(isinstance(k, (str, Real)) and value_only(v) for k, v in value.items())
        if isinstance(value, tuple):
            return all(value_only(v) for v in value)
        return value is None or isinstance(value, (str, Real))

    before = _session_stamp(model, data, scene, profile, reference, manager)
    assessments = []
    motions = (("stock", None),)
    try:
        manager.require_session(model, data, scene)
        if (_request_error(scene, request, dt) is None and request.limb.is_foot
                and request.whole_body is None and manager.profile is profile):
            from .ascending_sequence import foot_motion
            stock = foot_motion(model, data, scene, profile, request, 4.)
            root, _ = reference_frames(model, data.qpos)
            delta = np.asarray(stock.root_target.position) - root.position
            # Stock's extra rise is world vertical, independently of ledge tilt.
            rise = np.array((0., 0., min(.36 * max(0.,
                canonical_geometry(scene.region(request.target)).foot_frame.position[2]
                - canonical_geometry(scene.region(request.source)).foot_frame.position[2]),
                .04 * profile.leg_reach)))
            lateral = delta - rise
            offsets = (lateral + .5 * rise, lateral, .5 * lateral, np.zeros(3),
                       np.array((0., 0., -.01 * profile.leg_reach)))
            motions = (("stock", stock), *(
                (name, replace(stock, root_target=Frame(tuple(np.asarray(root.position) + offset), root.rotation)))
                for name, offset in zip(FOOT_REFERENCE_CANDIDATES[1:], offsets)))
    except (ValueError, KeyError, AttachmentStateError):
        # Source/request diagnostics belong to the same strict candidate preflight.
        pass
    finally:
        if _session_stamp(model, data, scene, profile, reference, manager) != before:
            raise RuntimeError("Foot candidate generation changed the authoritative session/model")
    for name, motion in motions:
        try:
            assessment = _assess_foot_candidate(model, data, scene, profile, reference, manager, request, motion)
        finally:
            if _session_stamp(model, data, scene, profile, reference, manager) != before:
                raise RuntimeError("Foot candidate assessment changed the authoritative session/model")
        admission_rejected = False
        if assessment.feasible and candidate_admission is not None:
            try:
                admission = candidate_admission(assessment)
                if (not isinstance(admission, Mapping) or type(admission.get("feasible")) is not bool
                        or any(not isinstance(admission.get(key), str) or not admission[key].strip()
                               for key in ("classification", "reason"))
                        or not isinstance(admission.get("metadata"), Mapping)):
                    raise ValueError("candidate_admission requires literal feasible, classification, reason and metadata")
                admission = _freeze(admission)
                if not value_only(admission):
                    raise ValueError("candidate_admission diagnostics must contain values only, never native owners")
                admission_rejected = not admission["feasible"]
                diagnostics = {**assessment.diagnostics, "candidate_admission": admission}
                assessment = replace(assessment, diagnostics=diagnostics,
                    **({"feasible": False, "classification": admission["classification"],
                        "reason": admission["reason"]} if not admission["feasible"] else {}))
            finally:
                if _session_stamp(model, data, scene, profile, reference, manager) != before:
                    raise RuntimeError("Foot candidate admission changed the authoritative session/model")
        assessments.append((name, assessment))
        if assessment.feasible:
            return FootCandidateSelection(True, name, replace(assessment.motion, prepare_s=float(prepare_s)),
                                          assessments, assessment.classification,
                                          "First passing local foot reference; static estimates only. Pass the exact "
                                          "incoming reference to the executor for independent native checks.")
        if not admission_rejected and assessment.classification in ("SOURCE_INFEASIBLE", "INVALID_REQUEST", "UNSUPPORTED_PRIMITIVE"):
            break
    return FootCandidateSelection(False, None, None, assessments, "LOCAL_FOOT_REFERENCE_SET_EXHAUSTED",
                                  "; ".join(f"{n}: {a.classification} ({a.reason})" for n, a in assessments)
                                  + ". Only this bounded local set failed, not a global physical impossibility proof; "
                                  "no native execution attempted.")
