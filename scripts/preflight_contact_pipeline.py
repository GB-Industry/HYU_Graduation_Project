#!/usr/bin/env python3
"""Full production reference-clock diagnostics, never native motion or approval.

--plan is stdlib-only. --run fences integration, actors, checkpoints and writes
before application imports. Actual speed caps are conditional assumptions, not
physical tracking guarantees. Synthetic contact events never become observations.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "outputs/functional-qualification-plan-v1"
DEFAULT_CONFIG = ROOT / "configs/functional_climbing_continuation_v3.json"
DEFAULT_JOBS = ("LF-bench-1ms", "RF-bench-1ms")
SCOPE = "SYNTHETIC frozen-root production references and conditional geometry/static support only; NOT physical success or authorization"
READINESS_SCOPE = "engineering readiness for separately authorized native qualification, not physical success or authority"


def plan(config=DEFAULT_CONFIG, jobs=None):
    """Describe the requested roles without importing an application or engine."""
    config = Path(config).resolve()
    if not config.is_relative_to(ROOT / "configs"):
        raise ValueError("Config must be within this worktree's configs tree")
    raw = config.read_bytes()
    payload = json.loads(raw)
    if payload.get("native_authorized") is not False or payload.get("training_authorized") is not False:
        raise ValueError("Require native_authorized=false and training_authorized=false")
    available = {job["id"]: job for job in payload["jobs"]}
    requested = list(DEFAULT_JOBS if jobs is None else jobs)
    if (not requested or len(set(requested)) != len(requested) or set(requested) - set(available)
            or len(available) != len(payload["jobs"])):
        raise ValueError("Require nonempty, distinct configured job IDs")
    return dict(format_version="contact_pipeline_diagnostics_v1", config=str(config),
        config_sha256=hashlib.sha256(raw).hexdigest(), jobs=[available[name] for name in requested],
        configured_roles=list(available), limits=dict(wall_s=3600., rss_bytes=2 * 1024**3,
            workers=1, blas_threads=1, retries=0, enforcement="cooperative safe points and sticky RSS sampler",
            wall_scope="selected-job sequence, not renewed per job; select one bench per invocation for independent budgets"),
        capture_fractions=[0., .5, 1.], capture_fraction_scope="admissible late-approach window, NOT quarter-curve capture guesses",
        source_boundaries=["exact_seed", "archived_LF_after_source", "archived_RF_after_source"],
        archive_scope="2 ms literal values are hypothetical boundary inputs to an exact 1 ms model, NOT 1 ms replay",
        native_steps=0, native_episodes=0, training=False, approval_created=False, scope=SCOPE)


def archived_source_boundary(job):
    """One checksummed, literal boundary; no restored contact/history owner."""
    from scripts.functional_climbing_support import file_sha, read_json

    name = "refinement-1" if job["fixture"] == "bench_lf" else "RF-bench-2ms"
    path = OLD / "generations/0001/jobs" / name / "functional-evidence.json"
    evidence = read_json(path)
    incoming = evidence["moves"][0]["incoming_reference"]
    first = evidence["moves"][0]["underlying_result"]["sparse_path_samples"][0]
    if incoming["qpos"] != first["q_ref"] or any(first["qd_ref"]):
        raise ValueError("Archived incoming reference/rate provenance mismatch")
    return dict(qpos=evidence["literal_after_source"]["qpos"], q_ref=incoming["qpos"],
        qd_ref=first["qd_ref"], provenance=dict(path=str(path.relative_to(ROOT)), sha256=file_sha(path),
            original_dt_s=.002, interpretation="hypothetical boundary, NOT native 1 ms replay",
            incoming_rate_source="actual first sparse qd_ref, verified zero; NOT physical qvel"))


def _require_guards():
    import mujoco

    entries = getattr(mujoco, "_nonphysical_entries", {})
    if "mj_step" not in entries or mujoco.mj_step is not entries["mj_step"][0]:
        raise RuntimeError("Install install_guards and IO/checkpoint/actor fences before application imports")


def assess_archived_alignment(job, *, budget=None):
    """Full alignment curve at the exact configured clock from literal old values."""
    started = time.monotonic()
    _require_guards()
    from boulder_v1.contact_reference import ContactContinuationSpec, plan_contact_alignment
    from boulder_v1.foot_planning import FootPathSpec, initialize_coordinated_foot_reference
    from boulder_v1.geometry_preflight import assess_interval_clearance, contact_pairs
    from scripts.functional_climbing_support import _geometry_budget, build_exact_fixture, value, value_sha

    bundle = build_exact_fixture(job)
    contact_mode = job["foot_path"]["tracking_mode"] == "contact"
    if contact_mode:
        from scripts.preflight_contact_control import recorded_boundary
        from boulder_v1.contact_motion import initialize_contact_reference
        side = "LF" if job["fixture"] == "bench_lf" else "RF"
        boundary, _ = recorded_boundary(side)
        state = initialize_contact_reference(bundle.model, boundary["qpos"], boundary["q_ref"], boundary["qd_ref"],
            bundle.scene.start_configuration, time_s=0.)
    else:
        boundary = archived_source_boundary(job)
        state = initialize_coordinated_foot_reference(bundle.model, boundary["qpos"], boundary["q_ref"], boundary["qd_ref"])
    pairs = contact_pairs(bundle.model, bundle.scene.start_configuration)
    planning_started = time.monotonic()
    with _geometry_budget(budget):
        planned = plan_contact_alignment(bundle.model, boundary["qpos"], state.q_ref, state.qd_ref,
            dt=job["timestep"], spec=ContactContinuationSpec(**job["reference_continuation"]),
            foot_anchors=state.foot_anchors, allowed_pairs=pairs, path_spec=FootPathSpec(**job["foot_path"]),
            **({"contact_anchors": state.anchors} if contact_mode else {}))
    planning_wall = time.monotonic() - planning_started
    interval = assess_interval_clearance(bundle.model, boundary["qpos"], job["timestep"], pairs)
    return value(dict(feasible=planned.feasible, classification=planned.classification, reason=planned.reason,
        wall_s=time.monotonic() - started, planning_wall_s={"alignment": planning_wall},
        source_boundary=boundary, source_boundary_sha256=value_sha(boundary),
        model_xml_sha256=bundle.inputs["model_xml_sha256"], job_sha256=value_sha(job),
        dt_s=job["timestep"], knots=len(planned.qpos), qpos_sha256=value_sha(planned.qpos),
        qd_ref_sha256=value_sha(planned.qd_ref), residual_envelopes_sha256=value_sha(planned.residual_envelopes),
        initial_history_exact=planned.metadata.get("initial_history_exact"),
        endpoint_stop_checked=planned.metadata.get("endpoint_stop_checked"),
        geometry=planned.metadata.get("geometry"), incoming_residuals=planned.metadata.get("initial_reference_residuals"),
        endpoint_residuals=planned.metadata.get("endpoint_reference_residuals"), failure=planned.failure,
        conditional_interval_feasible=interval.feasible, conditional_interval_lower_m=interval.minimum_interval_clearance_m,
        native_steps=0, native_episodes=0, physical_success=False, scope=SCOPE))


def _check_hypothetical_load_support(bundle, pose, contacts, limb, *, budget=None):
    """Same-pose allocation at a declared patch, NOT sole touch or observed force."""
    _require_guards()
    import mujoco
    import numpy as np
    from boulder_v1.contact import effective_grip_capacity
    from boulder_v1.contact_geometry import canonical_geometry
    from boulder_v1.motion_support import estimate_support_torques
    from boulder_v1.runtime import validate_reference_pose
    from boulder_v1.static_state import _foot_residual
    from boulder_v1.support import MIN_NORMAL_ALIGNMENT
    from boulder_v1.support_allocation import support_allocation_scope
    from scripts.preflight_physical_reliability import balance_problem, force_metrics

    if budget is not None:
        budget.check()
    model, _, scene, profile, _, _ = bundle
    validate_reference_pose(model, pose)
    target = canonical_geometry(scene.region(contacts[limb]))
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    scratch.qpos[:] = pose
    mujoco.mj_forward(model, scratch)
    shoe = model.geom(limb.value.lower() + "_geom")
    rotation = scratch.geom_xmat[shoe.id].reshape(3, 3)
    point = np.asarray(target.foot_surface_frame.position)
    shoe_local = rotation.T @ (point - scratch.geom_xpos[shoe.id])
    site_gap = float(np.linalg.norm(scratch.site(limb.value.lower() + "_site").xpos - target.foot_frame.position))
    gap = float(mujoco.mj_geomDistance(model, scratch, shoe.id, model.geom("geom_" + contacts[limb]).id, 1., None))
    if (site_gap > .001 or not -.001 < gap <= .001
            or float(rotation[:, 2] @ target.foot_frame.normal) < MIN_NORMAL_ALIGNMENT
            or np.any(np.abs(shoe_local[:2]) >= shoe.size[:2])):
        raise ValueError("Hypothetical LOAD point lacks an original-gate, interior own sole/target patch")
    points = {foot: _foot_residual(model, scratch, foot, scene.region(hold),
        canonical_geometry(scene.region(hold))).support_point_world
        for foot, hold in contacts.items() if foot.is_foot and foot != limb}
    points[limb] = point
    capacities = {hand: effective_grip_capacity(profile, scene.region(hold), scene.region(hold).normal)
        for hand, hold in contacts.items() if hand.is_hand}
    with support_allocation_scope("constrained"):
        estimate = estimate_support_torques(model, scene, profile, pose, contacts,
            foot_points=points, grip_capacities=capacities, allocation_mode="constrained")
    independent = force_metrics(balance_problem(model, scene, profile, pose, contacts,
        points, capacities), estimate["forces_world_N"])
    names = [model.joint(int(joint)).name for joint in model.actuator_trnid[:, 0]]
    if (not independent["statically_admissible"] or not np.allclose(
            [estimate["torques_Nm"][name] for name in names], independent["torques_Nm"], rtol=0, atol=1e-10)):
        raise ValueError("Hypothetical LOAD independent balance/friction/capacity/motor check failed")
    return dict(root_balance_residual=independent["root_balance_residual"],
        motor_utilization_max=independent["motor_utilization_max"], conditional_target_site_gap_m=site_gap,
        native_contact_verified=False, applied_force_verified=False)


def _load_reference_commands(capture, load_s, dt):
    """Stop on the selected curve, then hold; never shorten the LOAD clock."""
    if not math.isfinite(dt) or dt <= 0. or not math.isfinite(load_s):
        raise ValueError("LOAD requires finite positive native timing")
    count, stop = round(load_s / dt), len(capture.qpos) - 1
    if not capture.feasible or not 1 <= stop <= count or abs(count * dt - load_s) > 1e-10:
        raise ValueError("Selected capture stop must fit the original integral LOAD duration")
    return ((capture.qpos[min(index, stop)], index if index <= stop else None)
             for index in range(1, count + 1))


def _check_reference_support(bundle, pose, contacts, *, budget=None):
    """Conditional force-point allocation, NEVER observed contact or applied force.

    A reference tube can be slightly off-face. Every proposed foot point still
    passes the original 1 mm point API, own sole interior and normal gates.
    Physical support/compression/slip remains unverified and native-owned.
    """
    _require_guards()
    import mujoco
    import numpy as np
    from boulder_v1.contact import effective_grip_capacity
    from boulder_v1.contact_geometry import FOOT_SITE_OFFSET, canonical_geometry
    from boulder_v1.motion_support import estimate_support_torques
    from boulder_v1.support import MIN_NORMAL_ALIGNMENT
    from scripts.preflight_physical_reliability import balance_problem, force_metrics

    if budget is not None:
        budget.check()
    model, _, scene, profile, _, _ = bundle
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    scratch.qpos[:] = pose
    mujoco.mj_forward(model, scratch)
    points = {}
    for limb, hold in contacts.items():
        if not limb.is_foot:
            continue
        geometry = canonical_geometry(scene.region(hold))
        shoe = model.geom(limb.value.lower() + "_geom")
        rotation = scratch.geom_xmat[shoe.id].reshape(3, 3)
        face = geometry.foot_surface_frame
        axes = np.asarray(face.rotation)
        center = scratch.geom_xpos[shoe.id] - shoe.size[2] * rotation[:, 2]
        corners = np.asarray([center + x * shoe.size[0] * rotation[:, 0] + y * shoe.size[1] * rotation[:, 1]
                              for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        local = (corners - face.position) @ axes
        site = axes.T @ (scratch.site(limb.value.lower() + "_site").xpos - face.position)
        gap = float(mujoco.mj_geomDistance(model, scratch, shoe.id, model.geom("geom_" + hold).id, 1., None))
        if geometry.shape != "box":
            raise ValueError("Conditional reference support currently requires an explicit box face")
        polygon = list(local[:, :2])
        for axis, bound in enumerate(geometry.size[:2]):
            for sign in (-1, 1):
                clipped = []
                for k, current in enumerate(polygon):
                    previous = polygon[k - 1]
                    a, b = bound - sign * previous[axis], bound - sign * current[axis]
                    if (a >= 0) != (b >= 0):
                        clipped.append(previous + a / (a - b) * (current - previous))
                    if b >= 0:
                        clipped.append(current)
                polygon = clipped
        area = abs(sum(float(polygon[k - 1][0] * p[1] - polygon[k - 1][1] * p[0])
                       for k, p in enumerate(polygon))) / 2
        if (not -.001 < gap <= .001 or abs(site[2] - FOOT_SITE_OFFSET) > .001
                or rotation[:, 2] @ geometry.foot_frame.normal < MIN_NORMAL_ALIGNMENT
                or np.any(np.abs(site[:2]) > np.asarray(geometry.size[:2]) + 1e-6) or area <= 1e-12):
            raise ValueError("Conditional support point violates original own-sole/1 mm reference geometry")
        point = np.asarray(face.position) + axes[:, :2] @ np.mean(polygon, axis=0)
        points[limb] = point
    capacities = {l: effective_grip_capacity(profile, scene.region(h), scene.region(h).normal)
                  for l, h in contacts.items() if l.is_hand}
    estimate = estimate_support_torques(model, scene, profile, pose, contacts,
        foot_points=points, grip_capacities=capacities, allocation_mode="constrained")
    independent = force_metrics(balance_problem(model, scene, profile, pose, contacts, points, capacities),
                                estimate["forces_world_N"])
    if not independent["statically_admissible"]:
        raise ValueError("Conditional reference support balance/friction/capacity/motor check failed")
    return dict(root_balance_residual=independent["root_balance_residual"],
        motor_utilization_max=independent["motor_utilization_max"], native_contact_verified=False,
        applied_force_verified=False)


def assess_contact_pipeline(job, *, budget=None, source_boundary=None, capture_fractions=(0., .5, 1.), root_motion=None,
                            fixture=None, reference_state=None, handoffs=None):
    """Return detached evidence using production plans/sampling and an external clock.

    The initial boundary is literal; subsequent synthetic motor measurements equal
    the preceding accepted command with the input root frozen. Branches fork the
    exact accepted state, never initialize a new governor or recapture anchors.
    Callers must install the nonphysical guards BEFORE application imports.
    """
    started = time.monotonic()
    _require_guards()
    import mujoco
    import numpy as np
    from boulder_v1 import foot_planning as p
    from boulder_v1.contact_geometry import canonical_geometry
    from boulder_v1.contact_ik import FootReferenceWorkspace
    from boulder_v1.contact_reference import (ContactContinuationSpec, foot_reference_frames,
        plan_contact_alignment, plan_contact_capture)
    from boulder_v1.foot_transfer import FootRequest
    from boulder_v1.geometry_preflight import assess_interval_clearance, contact_pairs
    from boulder_v1.grasp import InitialContactError
    from boulder_v1.runtime import validate_reference_pose
    from boulder_v1.schema import Limb
    from boulder_v1.static_state import TOUCH_TOLERANCE, _foot_residual
    from scripts.functional_climbing_support import (_check_nominal_support, _geometry_budget,
        build_exact_fixture, value, value_sha)
    contact_mode = job.get("foot_path", {}).get("tracking_mode") == "contact"

    report = dict(format_version="contact_pipeline_assessment_v1", job_id=job.get("id"), job_sha256=value_sha(job),
        complete=False, reference_pipeline_feasible=False, native_review_readiness=False, native_dispatch_ready=False,
        physical_success=False, native_verified=False, native_capture_verified=False, native_steps=0, native_episodes=0,
        training=False, checkpoints_loaded=False, scratch_state_adopted=False, physical_continuous_certified=False,
        scope=SCOPE, readiness_scope=READINESS_SCOPE, phases={}, planning_wall_s={}, capture_windows=[],
        events=[], gaps=[], failure=None, geometry_details=False,
        measurement_law="initial literal qpos; thereafter previous accepted q_ref motors with initial root frozen; pure FK",
        support_scope="20 ms plus every phase/event/end; strict source/stance/stopped-target sole admission; "
            "off-face LOAD uses explicitly hypothetical canonical target patch points under the existing 1 mm force-point API; "
            "same-pose independent balance and frozen capacities, NOT native contact or applied forces",
        native_contact_maintenance_verified=False,
        transition_allocation_scope="three/four-contact independent allocations checked at the SAME selected pose and frozen-capacity epoch; not native blending",
        geometry_scope="all accepted command intervals under original continuous ACTUAL speed caps; intended pairs/corridors explicitly scoped, NOT robust support")
    phase, index, state, current, digest = "INPUT", 0, None, report, hashlib.sha256()
    active_phase, phase_started = None, None
    phase_root_guide = None

    def finish_phase():
        nonlocal active_phase, phase_started
        if active_phase is not None:
            active_phase["wall_s"] += time.monotonic() - phase_started
            active_phase["reference_commands"] = active_phase["intervals"]
            active_phase["wall_us_per_reference_command"] = (
                1e6 * active_phase["wall_s"] / active_phase["reference_commands"]
                if active_phase["reference_commands"] else None)
            active_phase, phase_started = None, None

    def performance():
        finish_phase()
        logs = [report, *report["capture_windows"]]
        phases = [row for log in logs for row in log["phases"].values()]
        commands = sum(row["reference_commands"] for row in phases)
        phase_wall = sum(row["wall_s"] for row in phases)
        planning_wall = sum(seconds for log in logs for seconds in log["planning_wall_s"].values())
        wall = time.monotonic() - started
        return dict(wall_s=wall, reference_phase_wall_s=phase_wall, planning_wall_s=planning_wall,
            other_wall_s=max(0., wall - phase_wall - planning_wall), reference_commands=commands,
            reference_command_attempts=sum(row["reference_command_attempts"] for row in phases),
            wall_us_per_reference_command=1e6 * phase_wall / commands if commands else None,
            scope="observed production-reference calls including governor/FK/interval/support checks; "
                "phase times exclude planning and alternate capture branches; shared prefix counted once; "
                "NOT native controller, integration or episode throughput")

    def safe():
        if budget is not None:
            budget.stage = f"{job.get('id')}/{phase}[{index}]"
            budget.check()

    def record_plan(label, planned):
        nonlocal index
        safe()
        metadata = value(planned.metadata)
        if isinstance(metadata.get("geometry"), dict):
            metadata["geometry"].pop("sample_parameters", None)
        if isinstance(metadata.get("source_departure"), dict):
            gaps = metadata["source_departure"].pop("reference_gaps_m")
            metadata["source_departure"].update(reference_gaps_sha256=value_sha(gaps),
                reference_gap_knots=len(gaps), initial_gap_m=gaps[0], final_gap_m=gaps[-1])
        poses = planned.qpos if hasattr(planned, "qpos") else (
            *planned.bridge_qpos, *planned.lift_qpos, *planned.reach_qpos)
        current[label] = dict(feasible=planned.feasible, classification=planned.classification,
            reason=planned.reason, wall_s=current["planning_wall_s"][label], metadata=metadata,
            failure=value(getattr(planned, "failure", None)),
            knots=len(poses), qpos_sha256=value_sha(poses),
            qd_ref_sha256=value_sha(planned.qd_ref) if hasattr(planned, "qd_ref") else None,
            task_frames_sha256=value_sha(planned.task_frames) if hasattr(planned, "task_frames") else None,
            residual_envelopes_sha256=value_sha(planned.residual_envelopes) if hasattr(planned, "residual_envelopes") else None)
        if not planned.feasible:
            failure = current[label]["failure"]
            index = failure.get("index") if failure is not None else None
            error = ValueError(f"{label}: {planned.reason}")
            error.metadata = dict(plan=label, plan_failure=failure)
            raise error

    try:
        safe()
        fractions = tuple(capture_fractions)
        if (not fractions or len(set(fractions)) != len(fractions)
                or any(type(f) not in (float, int) or not math.isfinite(f) or not 0 <= f <= 1 for f in fractions)):
            raise ValueError("Capture fractions must be distinct finite numbers in [0,1]")
        if (not job.get("fixture", "").startswith("bench_") or len(job["moves"]) != 1
                or job.get("preparation_mode") != "none"):
            raise ValueError("Frozen-root full pipeline currently covers single-foot stationary-UNLOAD benches only")
        bundle = build_exact_fixture(job) if fixture is None else fixture
        model, _, scene, _, seed, inputs = bundle
        if reference_state is not None:
            if not contact_mode:
                raise ValueError("Persistent handoff requires the contact controller")
            scene = replace(scene, start_configuration=dict(reference_state.contact_ids))
            bundle = replace(bundle, scene=scene)
        dt, limb = job["timestep"], Limb(job["moves"][0][0])
        path = p.FootPathSpec(**job["foot_path"])
        spec = ContactContinuationSpec(**job["reference_continuation"])
        path.validate(dt)
        spec.validate(dt)
        if path.tracking_mode not in ("coordinated", "contact") or path.clearance_margin_m != .001:
            raise ValueError("Require coordinated references and the unchanged 1 mm clearance")
        request = FootRequest(limb, scene.start_configuration[limb], job["moves"][0][1], path=path,
                              reference_continuation=spec)
        contacts = dict(scene.start_configuration)
        supports = {foot: hold for foot, hold in contacts.items() if foot != limb}
        final_contacts = {**contacts, limb: request.target}
        source_pairs, support_pairs, target_pairs = (contact_pairs(model, c) for c in (contacts, supports, final_contacts))
        source_pair = contact_pairs(model, {limb: request.source})[0]
        target_pair = contact_pairs(model, {limb: request.target})[0]
        target = canonical_geometry(scene.region(request.target)).foot_frame
        qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        boundary = source_boundary or dict(qpos=value(seed), q_ref=value(seed), qd_ref=[0.] * model.nv,
                                           provenance={"interpretation": "exact fixture seed; declared zero reference rates"})
        initial = np.asarray(boundary["qpos"], dtype=float).copy()
        if contact_mode:
            from boulder_v1.contact_motion import initialize_contact_reference
            from boulder_v1.reference_control import ProjectionWorkspace
            state = (initialize_contact_reference(model, initial, boundary["q_ref"], boundary["qd_ref"], contacts, time_s=0.)
                     if reference_state is None else reference_state)
            if (not np.array_equal(state.q_ref, boundary["q_ref"]) or not np.array_equal(state.qd_ref, boundary["qd_ref"])
                    or dict(state.contact_ids) != contacts):
                raise ValueError("Pipeline entry cannot replace a preceding handoff")
            projection_workspace = ProjectionWorkspace(model)
            report.update(measurement_law="initial literal pose; then previous accepted reference motors with declared changing root; pure FK, NOT dynamics",
                support_scope="SAME-pose conditional own-sole point allocations under original 1 mm API, NOT observed contacts/compression/applied forces",
                root_motion_supplied=root_motion is not None, reference_backend="raw_root_constrained_motor_projection")
        else:
            if root_motion is not None:
                raise ValueError("Changing-root protocol requires the explicit contact controller")
            state = p.initialize_coordinated_foot_reference(model, initial, boundary["q_ref"], boundary["qd_ref"], measured_time_s=0.)
        state = replace(state, qdd_ref=tuple(boundary.get("qdd_ref", state.qdd_ref if reference_state is not None else [0.] * model.nv)))
        anchors, root = state.foot_anchors, initial[:7].copy()
        workspace = FootReferenceWorkspace(model)
        report.update(model_xml_sha256=inputs["model_xml_sha256"], fixture_inputs_sha256=value_sha(inputs),
            source_boundary=value(boundary), source_boundary_sha256=value_sha(boundary),
            reference_continuation=asdict(spec), path_spec=asdict(path), original_target=value(target),
            original_target_sha256=value_sha(target), original_foot_anchors=value(anchors), dt_s=dt,
            incoming_acceleration_source="explicit boundary qdd_ref" if "qdd_ref" in boundary else
                "declared stopped-source reference acceleration, NOT physical acceleration",
            input_binding_sha256=value_sha(dict(job=job, model_xml_sha256=inputs["model_xml_sha256"],
                source_boundary=boundary, continuation=asdict(spec), path=asdict(path), target=target)))
        report["source_interval_benchmarks"] = {str(clock): assess_interval_clearance(
            model, initial, clock, source_pairs).to_summary() for clock in (.001, .002)}
        phase = "SOURCE_ALIGNMENT"
        planning_started = time.monotonic()
        try:
            with _geometry_budget(budget):
                alignment = plan_contact_alignment(model, initial, state.q_ref, state.qd_ref, dt=dt, spec=spec,
                    foot_anchors=anchors, allowed_pairs=source_pairs, path_spec=path,
                    incoming_qdd_ref=state.qdd_ref, workspace=workspace, clearance_m=path.clearance_margin_m,
                    **({"contact_anchors": state.anchors} if contact_mode else {}))
        finally:
            current["planning_wall_s"]["alignment"] = time.monotonic() - planning_started
        record_plan("alignment", alignment)
        report["alignment_reference_feasible"] = True
        if not report["source_interval_benchmarks"][str(dt)]["feasible"]:
            report.update(complete=True, classification="BLOCKED_SOURCE_INTERVAL",
                          gaps=["Original actual-speed interval envelope blocks launch; alignment remains separately feasible"])
            report["performance"] = performance()
            return value(report)
        def measured():
            pose = initial.copy() if state.accepted_index == 0 else np.asarray(state.q_ref).copy()
            capture_start = current.get("event", {}).get("tick")
            capture_start = None if capture_start is None else capture_start * dt
            pose[:7] = (root if root_motion is None else root_motion(state.accepted_index * dt,
                phase=phase, capture_start_s=capture_start))
            return pose

        def world_reference_velocity():
            from boulder_v1.contact_motion import reference_twist
            pose = measured()
            previous = pose.copy()
            if root_motion is not None:
                capture_start = current.get("event", {}).get("tick")
                previous[:7] = root_motion(max(0., state.time_s - dt), phase=phase,
                    capture_start_s=None if capture_start is None else capture_start * dt)
            velocity = np.zeros(model.nv)
            mujoco.mj_differentiatePos(model, velocity, dt, previous, pose)
            return reference_twist(model, pose, state.q_ref, state.qd_ref, limb, velocity[:6])

        def support_check(force=False):
            summary = current["phases"][phase]
            tick = state.accepted_index
            if tick == summary.get("last_support_tick") or not force and tick % max(1, round(.02 / dt)):
                return
            intents = [contacts] if phase in ("SOURCE_ALIGNMENT", "SOURCE_STABILIZE") else [supports]
            if phase in ("UNLOAD", "LOAD"):
                intents.append(contacts if phase == "UNLOAD" else final_contacts)
            if contact_mode and phase == "UNLOAD" and state.source_departure is not None:
                intents = [supports]
            if phase in ("SETTLE", "FINAL_HOLD"):
                intents = [final_contacts]
            for intent in intents:
                try:
                    metrics = (_check_reference_support(bundle, measured(), intent, budget=budget) if contact_mode else
                               _check_nominal_support(bundle, measured(), intent, budget))
                except InitialContactError:
                    if phase != "LOAD" or intent != final_contacts:
                        raise
                    metrics = _check_hypothetical_load_support(bundle, measured(), final_contacts, limb, budget=budget)
                    summary["conditional_target_patch_allocations"] += 1
                    summary["conditional_target_site_gap_max_m"] = max(
                        summary["conditional_target_site_gap_max_m"], metrics["conditional_target_site_gap_m"])
                summary["support_allocations"] += 1
                summary["motor_utilization_max"] = max(summary["motor_utilization_max"], metrics["motor_utilization_max"])
                summary["root_balance_residual_max"] = max(summary["root_balance_residual_max"], metrics["root_balance_residual"])
            summary["support_poses"] += 1
            summary["last_support_tick"] = tick

        def enter(name):
            nonlocal phase, active_phase, phase_started, phase_root_guide
            if phase in current["phases"]:
                support_check(True)
            finish_phase()
            phase = name
            current["phases"][phase] = dict(intervals=0, begin_tick=state.accepted_index,
                wall_s=0., reference_commands=0, reference_command_attempts=0, wall_us_per_reference_command=None,
                incoming_history_sha256=value_sha((state.q_ref, state.qd_ref, state.qdd_ref)),
                incoming_governor_sha256=(None if contact_mode else value_sha(
                    (state.generation_root_qpos, state.root_velocity_world, state.foot_anchors))),
                support_poses=0, support_allocations=0, motor_utilization_max=0., root_balance_residual_max=0.,
                conditional_target_patch_allocations=0, conditional_target_site_gap_max_m=0.,
                rate_max_rad_s=0., acceleration_max_rad_s2=0., interval_clearance_min_m=None,
                interval_worst_pair=None, interval_worst_tick=None, eligible_pairs=None,
                interval_checks=0, interval_pair_checks=0, whole_body_conditional_intervals=0, corridor_intervals=0)
            active_phase, phase_started = current["phases"][phase], time.monotonic()
            if contact_mode:
                from boulder_v1.contact_motion import RootReferenceGuide
                phase_root_guide = RootReferenceGuide((tuple(measured()[:7]),), dt, state.time_s)
                active_phase["incoming_contact_state_sha256"] = value_sha((state.q_ref, state.qd_ref, state.qdd_ref,
                    state.anchors, state.contact_ids, state.time_s, state.accepted_index))
            support_check(True)

        def advance(pose, desired, allowed, *, continuation=None, knot=None, departure=None):
            nonlocal state, index
            safe()
            index = current["phases"][phase]["intervals"] + 1
            options = dict(interval_clearance=True, geometry_details=False)
            if contact_mode:
                options.update(contact_phase=phase,
                    lock_reference=phase in ("SETTLE", "FINAL_HOLD") or phase == "LOAD" and continuation is None,
                    root_guide=phase_root_guide)
            if continuation is not None:
                options.update(continuation_plan=continuation, continuation_index=knot, continuation_phase=phase)
            elif not contact_mode:
                options["foot_tasks"] = foot_reference_frames(model, pose)
            if departure is not None:
                options["source_departure"] = departure
            current["phases"][phase]["reference_command_attempts"] += 1
            sample = p.sample_coordinated_foot_reference(model, measured(), state.q_ref, state.qd_ref, limb,
                desired, pose, dt=dt, spec=path, state=state, allowed_pairs=allowed,
                workspace=projection_workspace if contact_mode else workspace,
                landing=phase in ("LANDING", "LOAD", "SETTLE", "FINAL_HOLD"),
                measured_time_s=state.accepted_index * dt, reference_time_s=state.accepted_index * dt, **options)
            if not sample.feasible:
                current["rejected_sample"] = dict(failure=value(sample.failure),
                    actual_geometry=value(sample.metadata.get("actual_geometry")),
                    source_departure=value(sample.metadata.get("source_departure")),
                    geometry={k: value(v) for k, v in sample.metadata.get("geometry", {}).items()
                              if k not in ("pair_inventory", "geom_bounds")})
                raise ValueError(sample.reason)
            validate_reference_pose(model, sample.q_ref)
            rates = np.asarray(sample.qd_ref)
            speed = float(np.max(np.abs(rates[vi]), initial=0.))
            acceleration = float(np.max(np.abs(rates[vi] - np.asarray(state.qd_ref)[vi]), initial=0.)) / dt
            if speed > .5 + 1e-10 or acceleration > 2. + 1e-7:
                raise ValueError("Unchanged .5 rad/s or 2 rad/s^2 reference limit exceeded")
            if (sample.governor_state.foot_anchors != anchors
                    or sample.governor_state.anchor_root_qpos != tuple(root)):
                raise ValueError("A phase join recaptured contact/root anchors")
            if not contact_mode and not np.allclose(np.asarray(sample.q_ref)[qi], np.asarray(pose)[qi], atol=1e-10, rtol=0):
                raise ValueError("Production sampler changed the declared frozen-root motor curve")
            summary = current["phases"][phase]
            summary["intervals"] += 1
            summary["rate_max_rad_s"] = max(summary["rate_max_rad_s"], speed)
            summary["acceleration_max_rad_s2"] = max(summary["acceleration_max_rad_s2"], acceleration)
            geometry = sample.metadata["geometry"]
            minimum = geometry.get("minimum_interval_clearance_m")
            if minimum is not None:
                previous = summary["interval_clearance_min_m"]
                if previous is None or minimum < previous:
                    summary.update(interval_clearance_min_m=minimum, interval_worst_pair=geometry.get("worst_pair"),
                                   interval_worst_tick=state.accepted_index)
            expected_pairs = report["source_interval_benchmarks"][str(dt)]["eligible_pairs"]
            if geometry["eligible_pairs"] != expected_pairs or geometry["checked_pairs"] != expected_pairs:
                raise ValueError("Compact geometry omitted retained eligible pair checks")
            summary["eligible_pairs"] = geometry["eligible_pairs"]
            summary["interval_checks"] += 1
            summary["interval_pair_checks"] += geometry["checked_pairs"]
            corridor = sample.metadata.get("source_departure")
            summary["whole_body_conditional_intervals"] += int(geometry["conditional_interval_separation"])
            if corridor is not None:
                if (corridor["classification"] != "DEPARTURE_CORRIDOR_UNCERTIFIED" or corridor["intended"]
                        or geometry["conditional_interval_separation"]):
                    raise ValueError("Departure corridor must NOT claim intended support or whole-body interval separation")
                summary["corridor_intervals"] += 1
            state = sample.governor_state
            digest.update(np.asarray((sample.q_ref, ), dtype="<f8").tobytes())
            digest.update(np.asarray(sample.qd_ref, dtype="<f8").tobytes())
            summary.update(end_tick=state.accepted_index,
                outgoing_history_sha256=value_sha((state.q_ref, state.qd_ref, state.qdd_ref)))
            support_check()

        def hold(name, duration, desired, allowed):
            enter(name)
            pose = np.asarray(state.q_ref).copy()
            pose[:7] = root
            for _ in range(round(duration / dt)):
                advance(pose, desired, allowed)
            support_check(True)

        gap_scratch = mujoco.MjData(model)
        gap_scratch.eq_active[:] = False
        source_ids = tuple(model.geom(name).id for name in source_pair)

        def source_gap():
            gap_scratch.qpos[:] = measured()
            mujoco.mj_kinematics(model, gap_scratch)
            gap = float(mujoco.mj_geomDistance(model, gap_scratch, *source_ids, 2., None))
            if not math.isfinite(gap) or gap >= 2. or any(w.number for w in gap_scratch.warning):
                raise ValueError("Synthetic full-shoe source FK distance is unresolved")
            return gap

        enter("SOURCE_ALIGNMENT")
        for knot, pose in enumerate(alignment.qpos[1:], 1):
            advance(pose, anchors[limb], source_pairs, continuation=alignment, knot=knot)
        hold("SOURCE_STABILIZE", 2., anchors[limb], source_pairs)
        departure = None
        if contact_mode:
            from boulder_v1.contact_motion import unloading_source_frame
            enter("UNLOAD")
            guide = np.asarray(state.q_ref).copy()
            bridge_start = state.accepted_index * dt + request.unload_s
            planning_started = time.monotonic()
            with _geometry_budget(budget):
                departure_plan = p.plan_foot_path(model, state.q_ref, limb, foot_reference_frames(model, measured())[limb],
                    target, path, dt=dt, initial_velocity=state.qd_ref, measured_qpos=measured(),
                    allowed_pairs=support_pairs, source_pair=source_pair, target_pair=target_pair, reference_continuation=spec,
                    reference_world_velocity=world_reference_velocity())
            current["planning_wall_s"]["unload_departure"] = time.monotonic() - planning_started
            record_plan("unload_departure", departure_plan)
            for k in range(round(request.unload_s / dt)):
                desired = unloading_source_frame(model, limb, state.anchors[limb],
                    canonical_geometry(scene.region(request.source)), (k + 1) * dt, request.unload_s)
                progress = min(1., (k + 1) * dt / request.unload_s)
                blend = progress ** 3 * (10. - 15. * progress + 6. * progress * progress)
                if departure is None and blend >= .95 and source_gap() > 0.:
                    departure = p.initialize_source_departure(model, measured(), state.q_ref, limb, departure_plan,
                        bridge_start_time_s=bridge_start, release_time_s=state.accepted_index * dt,
                        reference_index=0, time_s=state.accepted_index * dt)
                    report["events"].append(dict(kind="SYNTHETIC_SEPARATION", phase="UNLOAD", tick=state.accepted_index,
                        observed=False, load_transfer_fraction=blend, native_actual_source_contact_guard_required=True))
                advance(guide, desired, source_pairs if departure is None else support_pairs, departure=departure)
                if departure is not None:
                    departure = state.source_departure
                    endpoint = p.check_source_departure_endpoint(model, measured(), departure, time_s=state.accepted_index * dt)
                    if not endpoint["feasible"]:
                        raise ValueError("Declared UNLOAD release violates actual-source nonpenetration")
        else:
            hold("UNLOAD", request.unload_s, anchors[limb], source_pairs)
        report["events"].append(dict(kind="SYNTHETIC_UNLOAD", tick=state.accepted_index,
            own_source_force_N=0., observed=False, scope="externally declared flag only; no force owner advanced"))
        support_check(True)
        finish_phase()
        phase = "FLIGHT_PLAN"
        safe()
        planning_started = time.monotonic()
        try:
            with _geometry_budget(budget):
                flight = p.plan_foot_path(model, state.q_ref, limb, foot_reference_frames(model, measured())[limb],
                    target, path, dt=dt, initial_velocity=state.qd_ref, measured_qpos=measured(),
                    allowed_pairs=support_pairs, source_pair=source_pair, target_pair=target_pair,
                    reference_continuation=spec,
                    **({"reference_world_velocity": world_reference_velocity()} if contact_mode else {}))
        finally:
            current["planning_wall_s"]["flight"] = time.monotonic() - planning_started
        record_plan("flight", flight)
        bridge_start = state.accepted_index * dt
        if departure is not None:
            departure = replace(departure, plan=flight)
        enter("LIFT")
        for knot, (pose, desired) in enumerate(zip(flight.bridge_qpos, flight.bridge_frames)):
            if departure is None and source_gap() > 0.:
                departure = p.initialize_source_departure(model, measured(), state.q_ref, limb, flight,
                    bridge_start_time_s=bridge_start, release_time_s=state.accepted_index * dt,
                    reference_index=knot, time_s=state.accepted_index * dt)
                report["events"].append(dict(kind="SYNTHETIC_SEPARATION", tick=state.accepted_index,
                    bridge_reference_index=knot, signed_source_gap_m=source_gap(), observed=False,
                    native_actual_source_contact_guard_required=True,
                    scope="first positive full-shoe analytical FK gap; external no-contact/zero-force flags only, NOT native release"))
                support_check(True)
            advance(pose, desired, source_pairs if departure is None else support_pairs, departure=departure)
            if departure is not None:
                departure = state.source_departure
                endpoint = p.check_source_departure_endpoint(model, measured(), departure, time_s=state.accepted_index * dt)
                if not endpoint["feasible"]:
                    report["source_departure_endpoint"] = value(endpoint)
                    raise ValueError("Synthetic source endpoint violates the production departure boundary/deadline")
        if departure is None:
            raise ValueError("Analytical bridge never reaches a positive full-shoe source gap")
        report["source_departure"] = dict(samples_checked=departure.samples_checked,
            pending_unload_samples=departure.pending_samples,
            below_margin_samples=departure.below_margin_samples, reference_index=departure.reference_index,
            minimum_actual_gap_m=departure.minimum_actual_gap_m, minimum_reference_gap_m=departure.minimum_reference_gap_m,
            release_time_s=departure.release_time_s, deadline_time_s=departure.deadline_time_s,
            endpoint=value(endpoint), classification="DEPARTURE_CORRIDOR_UNCERTIFIED", intended=False,
            native_release_verified=False, physical_continuous_certified=False,
            scope="only own-source pair is UNCERTIFIED during the declared bridge; every OTHER unintended pair retains original interval limits")
        for pose, desired in zip(flight.lift_qpos, flight.lift_frames):
            advance(pose, desired, support_pairs)
        hold("THREE_POINT", request.support_s, flight.lift_frames[-1], support_pairs)
        finish_phase()
        phase = "REACH_PLAN"
        safe()
        planning_started = time.monotonic()
        try:
            with _geometry_budget(budget):
                reach = p.plan_foot_path(model, state.q_ref, limb, foot_reference_frames(model, measured())[limb],
                    target, path, dt=dt, initial_velocity=state.qd_ref, measured_qpos=measured(),
                    allowed_pairs=support_pairs, source_pair=source_pair, target_pair=target_pair, phase="reach",
                    reference_continuation=spec,
                    **({"reference_world_velocity": world_reference_velocity()} if contact_mode else {}))
        finally:
            current["planning_wall_s"]["reach_replan"] = time.monotonic() - planning_started
        record_plan("reach_replan", reach)
        candidates, site_candidates, gaps = [], [], []
        entry_scratch = mujoco.MjData(model)
        entry_scratch.eq_active[:] = False
        target_geometry = canonical_geometry(scene.region(request.target))
        for knot, pose in enumerate(reach.reach_qpos):
            safe()
            entry_scratch.qpos[:] = pose
            mujoco.mj_kinematics(model, entry_scratch)
            gap = float(np.linalg.norm(entry_scratch.site(limb.value.lower() + "_site").xpos - target.position))
            gaps.append(gap)
            if knot + 1 >= 3 * len(reach.reach_qpos) // 4 and gap <= .001:
                site_candidates.append(knot)
                try:
                    _foot_residual(model, entry_scratch, limb, scene.region(request.target), target_geometry)
                except InitialContactError as error:
                    if len(site_candidates) == 1:
                        report["site_gate_without_support_face"] = dict(knot=knot, gap_m=gap,
                            support_face_admissible=False, reason=str(error), native_contact_verified=False)
                else:
                    candidates.append(knot)
        # Exclude the stopped endpoint: every exercised capture must brake rates.
        candidates = [k for k in candidates if k and np.any(np.asarray(reach.reach_qpos[k])[qi]
                                                          != np.asarray(reach.reach_qpos[k - 1])[qi])]
        if not candidates:
            raise ValueError("No late-approach canonical 1 mm entry with real sole/face overlap and nonzero reference rates")
        selected = {candidates[round(f * (len(candidates) - 1))]: f for f in sorted(fractions)}
        if len(selected) != len(fractions):
            raise ValueError("Capture windows collapse onto the same native-grid knot")
        report["capture_window_selection"] = dict(earliest_gate_knot=site_candidates[0],
            earliest_gap_m=gaps[site_candidates[0]], prior_knot=site_candidates[0] - 1,
            prior_gap_m=gaps[site_candidates[0] - 1], earliest_admissible_knot=candidates[0],
            earliest_admissible_gap_m=gaps[candidates[0]], latest_moving_gate_knot=candidates[-1],
            support_face_touch_tolerance_m=TOUCH_TOLERANCE,
            support_face_scope="unchanged _foot_residual sole touch/inside/real-overlap/normal/penetration gates; NOT native load",
            fraction_scope="quantiles of moving late-approach knots passing BOTH canonical 1 mm site and real support-face geometry gates")
        unsafe = site_candidates[0] - 1
        incoming = np.asarray(reach.reach_qpos[unsafe])
        prior = np.asarray(reach.reach_qpos[max(0, unsafe - 1)])
        unsafe_rate = np.zeros(model.nv)
        unsafe_rate[vi] = (incoming[qi] - prior[qi]) / dt
        rejected = plan_contact_capture(model, incoming, incoming, unsafe_rate, limb, target, dt=dt, spec=spec,
            foot_anchors=anchors, allowed_pairs=target_pairs, path_spec=path, workspace=workspace,
            **({"contact_anchors": state.anchors} if contact_mode else {}))
        report["unsafe_earlier_capture"] = dict(knot=unsafe, gap_m=gaps[unsafe], feasible=rejected.feasible,
            failure=value(rejected.failure), rejected_at_site_gate=not rejected.feasible and rejected.failure["stage"] == "capture_entry")
        if not report["unsafe_earlier_capture"]["rejected_at_site_gate"]:
            raise ValueError("Earlier capture did not reject at the original canonical site gate")
        enter("REACH")
        for pose, desired in zip(reach.bridge_qpos, reach.bridge_frames):
            advance(pose, desired, support_pairs)
        for knot, (pose, desired) in enumerate(zip(reach.reach_qpos, reach.reach_frames)):
            if knot + 1 == 3 * len(reach.reach_qpos) // 4:
                enter("LANDING")
            advance(pose, desired, target_pairs if phase == "LANDING" else support_pairs)
            if knot not in selected:
                continue
            support_check(True)
            finish_phase()
            prefix_state, prefix_log, prefix_digest = state, current, digest
            branch = dict(fraction=selected[knot], reach_knot=knot, gap_m=gaps[knot], phases={}, planning_wall_s={}, feasible=False,
                incoming_q_ref=value(state.q_ref), incoming_qd_ref=value(state.qd_ref), incoming_qdd_ref=value(state.qdd_ref),
                event=dict(kind="SYNTHETIC_CAPTURE", observed=False, tick=state.accepted_index,
                           force_capture_flags_only=True, native_capture_verified=False))
            report["capture_windows"].append(branch)
            current, digest = branch, digest.copy()
            phase, index = "CAPTURE_PLAN", None
            planning_started = time.monotonic()
            try:
                with _geometry_budget(budget):
                    capture = plan_contact_capture(model, measured(), state.q_ref, state.qd_ref, limb, target,
                        dt=dt, spec=spec, foot_anchors=anchors, allowed_pairs=target_pairs, path_spec=path,
                        incoming_qdd_ref=state.qdd_ref, workspace=workspace, clearance_m=path.clearance_margin_m,
                        **({"contact_anchors": state.anchors} if contact_mode else {}))
            finally:
                current["planning_wall_s"]["capture"] = time.monotonic() - planning_started
            record_plan("capture", capture)
            capture_ticks = len(capture.qpos) - 1
            if capture_ticks * dt > spec.capture_s + 1e-12:
                raise ValueError("Selected capture stop exceeds the declared maximum capture_s")
            load_commands = _load_reference_commands(capture, request.load_s, dt)
            branch.update(capture_stop_s=capture_ticks * dt, load_s=request.load_s,
                load_scope="full original LOAD clock with same-epoch hypothetical allocation checks; NOT native applied-force blending")
            enter("LOAD")
            current["phases"]["LOAD"].update(capture_stop_intervals=capture_ticks,
                post_stop_hold_intervals=round(request.load_s / dt) - capture_ticks)
            capture_hold = None
            for load_pose, load_knot in load_commands:
                if load_knot is not None:
                    advance(load_pose, target, target_pairs, continuation=capture, knot=load_knot)
                else:
                    advance(capture_hold, target, target_pairs)
                if load_knot == capture_ticks:
                    if np.any(np.asarray(state.qd_ref) != 0.):
                        raise ValueError("Selected capture stop did not stop the exact reference history")
                    capture_hold = np.asarray(state.q_ref).copy()
                    capture_hold[:7] = state.generation_root_qpos
                    current["phases"]["LOAD"].update(capture_stop_exact=True, capture_stop_tick=state.accepted_index)
                    support_check(True)
            hold("SETTLE", .5, target, target_pairs)
            hold("FINAL_HOLD", .1, target, target_pairs)
            finish_phase()
            if np.any(np.asarray(state.qd_ref) != 0.):
                raise ValueError("Final reference is not exactly stopped")
            if contact_mode:
                from boulder_v1.static_state import initialize_static_reference
                from boulder_v1.support_allocation import support_allocation_scope
                from boulder_v1.contact_motion import finish_contact_move
                produced = np.asarray(state.q_ref).copy()
                produced[:7] = measured()[:7]
                with support_allocation_scope("constrained"):
                    admitted, _ = initialize_static_reference(model, mujoco.MjData(model),
                        replace(scene, start_configuration=final_contacts), bundle.profile,
                        produced, final_contacts)
                state = finish_contact_move(model, state, admitted, limb, target, final_contacts)
                branch.update(produced_static_reference_admitted=True, persistent_anchor_handoff=True)
                if handoffs is not None:
                    handoffs[selected[knot]] = (state, admitted, produced.copy())
            branch.update(feasible=True, final_q_ref=value(state.q_ref), final_qd_ref=value(state.qd_ref),
                reference_sha256=digest.hexdigest(), reference_intervals=state.accepted_index,
                final_contacts=value(final_contacts), reference_clock_s=state.accepted_index * dt)
            state, current, digest, phase = prefix_state, prefix_log, prefix_digest, "LANDING"
            if contact_mode:
                phase_root_guide = state.root_guide
            active_phase, phase_started = current["phases"][phase], time.monotonic()
            if knot == max(selected):
                break
        support_check(True)
        finish_phase()
        if value(final_contacts) != job["goal_contacts"]:
            raise ValueError("Reference contact intent does not match declared target contacts")
        required = job.get("min_pelvis_rise_m")
        if required is not None and required > 0.:
            raise ValueError("Frozen-root bench cannot establish a positive reference pelvis rise")
        ready = all(branch["feasible"] for branch in report["capture_windows"])
        ready = ready and len(report["capture_windows"]) == len(fractions) and {0., .5, 1.}.issubset(fractions)
        report.update(complete=True, classification="REFERENCE_PIPELINE_CLEAR" if ready else "REFERENCE_WINDOWS_INCOMPLETE",
            reference_pipeline_feasible=True, native_review_readiness=ready, native_dispatch_ready=ready,
            reference_prefix_sha256=digest.hexdigest(), nominal_pelvis_rise_m=0., native_goal_observed=False)
    except Exception as error:
        report.update(classification="CONTACT_PIPELINE_REJECTED", failure=dict(phase=phase, index=index,
            reason=str(error), error_type=type(error).__name__, details=value(getattr(error, "metadata", {}))), gaps=[str(error)])
    finally:
        report["performance"] = performance()
    return value(report)


def run(request, output):
    started = time.monotonic()
    from scripts.preflight_functional_architecture import checked_output, inventory
    from scripts.run_reliability_tests import guard_child_processes, install_guards, install_io_fence, source_hashes

    output = checked_output(output)
    if any(word in output.name.lower() for word in ("v2", "proposal")):
        raise ValueError("Use a NEW contact diagnostic root, not a v2/proposal root")
    sys.dont_write_bytecode = True
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    guards = install_guards()
    install_io_fence(guards, OLD)
    guard_child_processes(guards)

    def output_fence(event, args):
        paths = []
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                paths = [(args[0], None)]
        elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.truncate", "os.utime"):
            paths = [(args[0], args[1] if event in ("os.remove", "os.rmdir") else args[-1] if event != "os.truncate" else None)]
        elif event in ("os.rename", "os.link"):
            paths = [(args[0], args[2]), (args[1], args[3])]
        elif event == "os.symlink":
            paths = [(args[1], args[2])]
        for raw, fd in paths:
            path = Path(os.fsdecode(raw))
            if not path.is_absolute() and fd not in (None, -1):
                path = Path(f"/proc/self/fd/{fd}").resolve() / path
            if not path.resolve().is_relative_to(output):
                guards.deny(f"write outside new contact diagnostic root: {path}")
    sys.addaudithook(output_fence)
    from scripts.functional_climbing_support import ResourceBudget, file_sha, preflight_job, write_json

    output.mkdir(exist_ok=False)
    before, old_before = source_hashes(), inventory(OLD)
    rows, errors, active = {}, [], None
    write_json(output / "sources-before.json", dict(files_sha256=before))
    write_json(output / "preservation-before.json", old_before)
    try:
        if file_sha(request["config"]) != request["config_sha256"]:
            raise ValueError("Config changed after planning")
        with ResourceBudget(wall_s=3600., rss_gib=2.) as active, ExitStack() as stack:
            from boulder_v1 import climbing_skills, static_control
            for owner, name in ((climbing_skills.NativeClimbingSession, "initialize"),
                    (climbing_skills.NativeClimbingSession, "move"), (climbing_skills, "execute_static_hold"),
                    (static_control, "execute_static_hold")):
                stack.enter_context(patch.object(owner, name, side_effect=lambda *a, **k: guards.deny("native execution owner")))
            for job in request["jobs"]:
                active.stage = job["id"]
                row = preflight_job(job, budget=active)
                rows[job["id"]] = row
                write_json(output / (job["id"] + "-preflight.json"), row)
                for key, suffix in (("reference_pipeline", "pipeline"), ("archived_alignment", "archived-alignment")):
                    if key in row:
                        write_json(output / (job["id"] + "-" + suffix + ".json"), row[key])
                active.check()
    except BaseException as error:
        errors.append(f"{type(error).__name__}: {error}")
    after, old_after = {}, {}
    try:
        after, old_after = source_hashes(), inventory(OLD)
    except BaseException as error:
        errors.append(f"Final preservation scan failed: {type(error).__name__}: {error}")
    write_json(output / "sources-after.json", dict(files_sha256=after))
    write_json(output / "preservation-after.json", old_after)
    if before != after or old_before != old_after:
        errors.append("Sources or closed historical campaign changed; no diagnostic release")
    if guards.violations:
        errors.append("Nonphysical guard violation")
    if active is not None and active.exceeded:
        errors.append(active.exceeded)
    selected = [job["id"] for job in request["jobs"]]
    complete = bool(not errors and rows and len(rows) == len(selected) and set(rows) == set(selected)
                    and all(row.get("complete") is True for row in rows.values()))
    ready = bool(complete and all(row.get("native_dispatch_ready") is True for row in rows.values()))
    artifacts = {path.name: file_sha(path) for path in sorted(output.iterdir()) if path.is_file()}
    write_json(output / "summary.json", dict(request=request, jobs=rows, errors=errors,
        wall_s=time.monotonic() - started, complete=complete, selected_jobs=selected,
        status="REFERENCE_REVIEW_READY" if ready else "DIAGNOSTICS_COMPLETE_BLOCKED" if complete else "FAILED_CLOSED",
        native_review_readiness=ready, native_budget_request_ready=ready,
        native_budget_request_ready_scope="selected job IDs only, not unselected roles or the whole LF/RF family; "
            "every selected preflight_job receipt must be complete and native_dispatch_ready within its own strict budget; NOT authority",
        native_dispatch_ready=ready, readiness_scope=READINESS_SCOPE, physical_success=False,
        native_steps=0, native_episodes=0, training=False,
        sources_unchanged=before == after, old_campaign_unchanged=old_before == old_after,
        guard_violations=guards.violations, guard_coverage=guards.coverage,
        resources=active.metrics() if active else None, artifacts_sha256=artifacts, scope=SCOPE))
    return 0 if complete else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--run", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--jobs", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.run and args.output is None:
        parser.error("--run requires a new --output directory")
    try:
        request = plan(args.config, args.jobs)
        if args.plan:
            print(json.dumps(request, sort_keys=True, indent=2))
            return 0
        return run(request, args.output)
    except Exception as error:
        print(json.dumps(dict(status="FAILED_CLOSED", error=f"{type(error).__name__}: {error}",
                              native_steps=0, native_episodes=0, training=False)), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    raise SystemExit(main())
