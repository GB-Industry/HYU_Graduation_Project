"""Lazy functional-climb fixtures, static receipts and independently checked evidence.

Importing this module is a stdlib-only operation. Static admission is discrete,
zero-velocity scratch evidence, never native success or permission to dispatch.
The episode entry point is for a future, explicitly authorized runner only.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("qpos", "qvel", "ctrl", "eq_active")
LIMBS = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
SCOPE = "DISCRETE nominal static scratch references; not continuous clearance, dynamics, native prefix or future fatigue"


class NativeStepTiming:
    """Time the original CPU entry below audit/recording wrappers, without extra calls."""

    def __init__(self, original, *, clock=time.perf_counter_ns):
        self.original, self.clock, self.phase = original, clock, "source"
        self.raw_native = (inspect.isbuiltin(original) and getattr(original, "__name__", "") == "mj_step"
                           and getattr(original, "__module__", "").startswith("mujoco"))
        self.rows = {name: dict(entered=0, returned=0, raised=0, wall_ns=0) for name in ("source", "actions")}

    def __call__(self, *args, **kwargs):
        row = self.rows[self.phase]
        row["entered"] += 1
        before = self.clock()
        try:
            result = self.original(*args, **kwargs)
        except BaseException:
            row["raised"] += 1
            raise
        else:
            row["returned"] += 1
            return result
        finally:
            row["wall_ns"] += self.clock() - before

    def snapshot(self):
        return dict(raw_cpu_native_entry=self.raw_native,
            measured=bool(self.raw_native and any(row["returned"] for row in self.rows.values())),
            phases={name: {**row, "wall_s": row["wall_ns"] / 1e9} for name, row in self.rows.items()},
            scope="Synchronous original mujoco.mj_step call wall time only when raw_cpu_native_entry=true; "
                  "otherwise wrapped/synthetic calls, not physics timing. Excludes outer audit, fatigue, "
                  "contact, control and recorder work. Wall includes scheduling; not CPU time or GPU timing.")


def value(obj):
    """Detach value evidence without importing a numerical or native package."""
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj):
        return {f.name: value(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(value(k)): value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [value(v) for v in obj]
    if obj is None or type(obj) in (bool, str, int, float):
        return obj
    if type(obj).__module__.startswith("numpy"):
        return value(obj.tolist())
    raise TypeError(f"Not value evidence: {type(obj).__name__}")


def value_sha(payload):
    return hashlib.sha256(json.dumps(value(payload), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("payload_sha256") != value_sha(
            {k: v for k, v in payload.items() if k != "payload_sha256"}):
        raise ValueError(f"JSON payload checksum mismatch: {path}")
    return payload


def checked_output(path):
    path = Path(path).absolute()
    if path != path.resolve() or not path.is_relative_to(ROOT / "outputs") or path == ROOT / "outputs":
        raise ValueError("Require a canonical new artifact beneath active outputs")
    return path


def write_json(path, payload):
    path = checked_output(path)
    payload = value({k: v for k, v in payload.items() if k != "payload_sha256"})
    payload["payload_sha256"] = value_sha(payload)
    text = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="ascii") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    return payload


def ResourceBudget(wall_s=1800., rss_gib=2., **kwargs):
    """Reuse the current-process RSS sampler, lazily, without installing guards."""
    from scripts.preflight_physical_reliability import ResourceBudget as Budget
    return Budget(wall_s, rss_gib, **kwargs)


@contextmanager
def no_native_steps(*, preserve_guards=False):
    """Deny integration; optionally retain the installed guard identity for assessors."""
    import mujoco
    import mujoco._functions
    import mujoco.rollout
    import mujoco._rollout
    from types import ModuleType
    from scripts.run_reliability_tests import NonphysicalViolation

    def denied(*args, **kwargs):
        raise NonphysicalViolation("Functional preflight forbids native integration/rollout")

    originals = [getattr(mujoco, name) for name in ("mj_step", "mj_step1", "mj_step2")]
    originals += [mujoco.rollout.rollout, mujoco._rollout.Rollout]
    with ExitStack() as stack:
        for module in tuple(sys.modules.values()):
            if isinstance(module, ModuleType) and module.__name__.startswith("mujoco"):
                for name, member in tuple(vars(module).items()):
                    if name in ("mj_step", "mj_step1", "mj_step2") or any(member is original for original in originals):
                        registered = getattr(module, "_nonphysical_entries", {}).get(name)
                        stack.enter_context(patch.object(module, name,
                            registered[0] if preserve_guards and registered else denied))
        stack.enter_context(patch.object(mujoco.rollout.Rollout, "rollout", denied))
        yield


@dataclass(frozen=True)
class FixtureBundle:
    model: object
    data: object
    scene: object
    profile: object
    seed: object
    inputs: dict

    def __iter__(self):
        return iter((self.model, self.data, self.scene, self.profile, self.seed, self.inputs))


def build_exact_fixture(job):
    """Build the declared original fixture at its exact dt; leave live data new."""
    import mujoco
    from boulder_v1.climbing_skills import _model_hash, build_skill_fixture
    from boulder_v1.foot_transfer import make_foot_transfer_fixture
    from boulder_v1.mjcf_builder import build_mjcf
    from boulder_v1.rl_fixture import TaskConfig
    from boulder_v1.schema import ClimberProfile

    dt, fixture = job["timestep"], job["fixture"]
    if type(dt) not in (int, float) or dt not in (.001, .002):
        raise ValueError("Exact fixtures require 1 ms or 2 ms")
    if fixture not in ("bench_lf", "bench_rf", "short", "outboard_two_level"):
        raise ValueError("Unknown exact functional fixture")
    profile = ClimberProfile(**job["profile"])
    task = TaskConfig(**job["task"])
    if not fixture.startswith("bench_"):
        return FixtureBundle(*build_skill_fixture(profile, dt, levels=1 if fixture == "short" else 2,
            task=task, layout="legacy" if fixture == "short" else "outboard"))
    if task.left_quality != 1. or task.right_quality != 1.:
        raise ValueError("Bench task qualities must remain canonical 1/1")
    _, _, scene, canonical_profile, seed = make_foot_transfer_fixture(dt)
    if {k: v for k, v in profile.to_dict().items() if k != "name"} != {
            k: v for k, v in canonical_profile.to_dict().items() if k != "name"}:
        raise ValueError("Bench requires the default nominal canonical profile")
    # Names are metadata, but preserve the factory's canonical profile literally.
    profile = canonical_profile
    if fixture == "bench_rf":
        left = scene.region("foot_target")
        scene = replace(scene, contact_regions=(*scene.contact_regions,
            replace(left, id="right_foot_target", position=(-left.position[0], *left.position[1:]))))
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep=str(dt), iterations="100", tolerance="1e-10")
    xml = ET.tostring(tree, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)
    inputs = dict(fixture=fixture, scene=scene.to_dict(), profile=profile.to_dict(), task=value(job["task"]),
        seed_qpos=value(seed), dt_s=float(dt), mjcf_xml=xml,
        model_xml_sha256=hashlib.sha256(xml.encode()).hexdigest(), model_binary_sha256=_model_hash(model))
    return FixtureBundle(model, mujoco.MjData(model), scene, profile, seed, inputs)


@contextmanager
def _geometry_budget(budget):
    """Safe points at scratch solves/admissions and all geometry inspections."""
    from boulder_v1 import geometry_preflight
    original = geometry_preflight._inspector

    def factory(*args, **kwargs):
        inspect = original(*args, **kwargs)

        def guarded(*args, **kwargs):
            if budget is not None:
                budget.check()
            return inspect(*args, **kwargs)
        return guarded

    def checked(function):
        def call(*args, **kwargs):
            if budget is not None:
                budget.check()
            return function(*args, **kwargs)
        return call

    with ExitStack() as stack:
        stack.enter_context(patch.object(geometry_preflight, "_inspector", factory))
        for name, module in tuple(sys.modules.items()):
            if name.startswith("boulder_v1."):
                for symbol in ("solve_whole_body_reference", "solve_contact_pose", "initialize_static_reference", "foot_reference_goal"):
                    function = getattr(module, symbol, None)
                    if callable(function):
                        stack.enter_context(patch.object(module, symbol, checked(function)))
        yield


def _assess_path(bundle, job, limb, target, reference, measured, contacts, budget, *, initial_velocity=None):
    import mujoco
    import numpy as np
    from boulder_v1.contact_geometry import Frame, canonical_geometry
    from boulder_v1.contact import effective_grip_capacity
    from boulder_v1.foot_planning import FootPathSpec, assess_foot_path_support, plan_foot_path
    from boulder_v1.geometry_preflight import contact_pairs
    from boulder_v1.motion_support import estimate_support_torques
    from boulder_v1.static_state import _foot_residual
    from boulder_v1.support_allocation import support_allocation_scope
    from scripts.preflight_physical_reliability import balance_problem, force_metrics

    model, _, scene, profile, _, _ = bundle
    spec = FootPathSpec(**job["foot_path"])
    spec.validate(job["timestep"])
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = measured
    scratch.eq_active[:] = False
    mujoco.mj_forward(model, scratch)
    prefix = limb.value.lower()
    begin = Frame(tuple(scratch.site(prefix + "_site").xpos),
                  tuple(map(tuple, scratch.geom(prefix + "_geom").xmat.reshape(3, 3))))
    supports = {l: h for l, h in contacts.items() if l != limb}
    points = {l: _foot_residual(model, scratch, l, scene.region(h), canonical_geometry(scene.region(h))).support_point_world
              for l, h in supports.items() if l.is_foot}
    capacities = {l: effective_grip_capacity(profile, scene.region(h), scene.region(h).normal)
                  for l, h in supports.items() if l.is_hand}
    velocity = np.zeros(model.nv) if initial_velocity is None else np.asarray(initial_velocity)
    options = dict(dt=job["timestep"], initial_velocity=velocity, measured_qpos=measured,
        allowed_pairs=contact_pairs(model, supports), source_pair=(prefix + "_geom", "geom_" + contacts[limb]),
        target_pair=(prefix + "_geom", "geom_" + target))
    # Reuse the planner's workspace and check every IK pose, not only support
    # callbacks. The geometry scope separately checks all inspected midpoints.
    from boulder_v1 import foot_planning
    solve = foot_planning.solve_foot_reference

    def checked_solve(*args, **kwargs):
        if budget is not None:
            budget.check()
        return solve(*args, **kwargs)

    with patch.object(foot_planning, "solve_foot_reference", checked_solve):
        plan = plan_foot_path(model, reference, limb, begin, canonical_geometry(scene.region(target)).foot_frame, spec, **options)

    def checker(pose):
        if budget is not None:
            budget.check()
        with support_allocation_scope("constrained"):
            estimate = estimate_support_torques(model, scene, profile, pose, supports, foot_points=points,
                                                grip_capacities=capacities, allocation_mode="constrained")
        independent = force_metrics(balance_problem(model, scene, profile, pose, supports, points, capacities),
                                    estimate["forces_world_N"])
        if not independent["statically_admissible"]:
            raise ValueError("Independent root <=1e-8 / L1 friction / Fn>5 / hand capacity / motor Nm check failed")
        names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
        if not np.allclose([estimate["torques_Nm"][n] for n in names], independent["torques_Nm"], rtol=0, atol=1e-10):
            raise ValueError("Independent motor torques differ from allocation")
        return estimate

    support = assess_foot_path_support(plan, checker, max_samples="all", budget_check=budget.check if budget else None)
    complete = bool(plan.feasible and plan.metadata.get("assessment_complete")
        and plan.metadata.get("canonical_target_checked") and plan.metadata.get("source_reentry_check_complete")
        and plan.metadata.get("source_reentry_passed") and support["feasible"]
        and support["samples_checked"] == support["total_poses"] and support["total_poses"] > 0)
    metadata = dict(plan.metadata)
    if metadata.get("geometry") is not None:
        metadata["geometry"] = {k: v for k, v in metadata["geometry"].items() if k != "sample_parameters"}
    return dict(feasible=complete, classification=plan.classification, reason=plan.reason, metadata=metadata,
        support={k: v for k, v in support.items() if k != "selected_indices"}, native_grid=True, dt_s=job["timestep"], stance_points_world_m=points,
        final_qpos=list(plan.reach_qpos[-1]) if complete else None,
        planning_capacities_N=capacities, stance_points_source="canonical sole/face overlap, NOT observed native support",
        capacity_source="canonical frozen grip bounds, NOT observed loads or advanced fatigue", scope=SCOPE)


def _check_nominal_support(bundle, pose, contacts, budget):
    """Independent static balance at this pose's real sole/face overlap points."""
    import mujoco
    import numpy as np
    from boulder_v1.contact import effective_grip_capacity
    from boulder_v1.contact_geometry import canonical_geometry
    from boulder_v1.motion_support import estimate_support_torques
    from boulder_v1.static_state import _foot_residual
    from boulder_v1.support_allocation import support_allocation_scope
    from scripts.preflight_physical_reliability import balance_problem, force_metrics

    if budget is not None:
        budget.check()
    model, _, scene, profile, _, _ = bundle
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = pose
    scratch.eq_active[:] = False
    mujoco.mj_forward(model, scratch)
    points = {l: _foot_residual(model, scratch, l, scene.region(h), canonical_geometry(scene.region(h))).support_point_world
              for l, h in contacts.items() if l.is_foot}
    capacities = {l: effective_grip_capacity(profile, scene.region(h), scene.region(h).normal)
                  for l, h in contacts.items() if l.is_hand}
    with support_allocation_scope("constrained"):
        estimate = estimate_support_torques(model, scene, profile, pose, contacts, foot_points=points,
                                            grip_capacities=capacities, allocation_mode="constrained")
    independent = force_metrics(balance_problem(model, scene, profile, pose, contacts, points, capacities),
                                estimate["forces_world_N"])
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    if (not independent["statically_admissible"] or not np.allclose(
            [estimate["torques_Nm"][n] for n in names], independent["torques_Nm"], rtol=0, atol=1e-10)):
        raise ValueError("Nominal independent root/L1 friction/Fn>5/hand capacity/motor Nm check failed")
    return dict(root_balance_residual=independent["root_balance_residual"],
        motor_utilization_max=independent["motor_utilization_max"],
        hand_margin_min_N=min((h["margin_N"] for h in independent["hands"].values()), default=None),
        foot_normal_min_N=min((f["normal_N"] for f in independent["feet"].values()), default=None))


def _source_clearance_envelopes(bundle, job, pose, contacts, budget, *, incoming=None):
    """Stress the declared root correction allowance, NOT an achieved tracking bound."""
    from boulder_v1.foot_planning import FootPathSpec
    from boulder_v1.geometry_preflight import (assess_pose_clearance_envelope,
        assess_segment_clearance_envelope, contact_pairs)

    spec = FootPathSpec(**job["foot_path"])
    bounds = dict(root_translation_error_m=spec.root_translation_limit_m,
        root_rotation_error_rad=spec.root_rotation_limit_rad, hinge_error_bounds_rad=0.)
    pairs = contact_pairs(bundle.model, contacts)
    with _geometry_budget(budget):
        pose_report = assess_pose_clearance_envelope(bundle.model, pose, pairs, **bounds).to_dict()
        segment = (None if incoming is None else assess_segment_clearance_envelope(
            bundle.model, incoming, pose, pairs, **bounds).to_dict())
    return dict(pose=pose_report, incoming_reference_segment=segment, declared_bounds=bounds,
        bound_source="declared path root correction limits with explicitly assumed zero hinge error; STRESS BOUND ONLY",
        achieved_tracking_bound=False, physical_clearance_certified=False, frozen_world_holds=True,
        scope="conditional rigid source geometry; failed broad stress bound is insufficient local evidence, NOT global task infeasibility; "
              "segment covers only the API's explicit interpolation, NOT a timed source handoff or landing continuation")


def _preview_hand_reference(bundle, job, request, reference, motion, *, budget=None):
    """Execute only the maintained hand reference mathematics on a nominal root.

    The executor seeds IK from measured joints; this shadow seeds it from the
    preceding SHAPED full pose instead. Root coordinates follow declared scratch
    preparation/settle metadata, not a prediction of the unactuated physical root.
    No contact owner, native clock, fatigue, capture or readiness is advanced.
    """
    import mujoco
    import numpy as np
    from boulder_v1.contact import CAPTURE_DISTANCE, CAPTURE_ORIENTATION, CAPTURE_SPEED
    from boulder_v1.contact_geometry import Frame, canonical_geometry
    from boulder_v1.contact_ik import solve_contact_pose, solve_hand_reference
    from boulder_v1.geometry_preflight import contact_pairs, inspect_path_geometry
    from boulder_v1.runtime import validate_reference_pose
    from boulder_v1.single_hand import SingleHandRequest, _shape_reference, minimum_jerk, reach_frame
    from boulder_v1.foot_planning import foot_reference_goal
    from boulder_v1.whole_body_motion import plan_timed_preparation, prepare_whole_body

    model, _, scene, profile, _, _ = bundle
    dt = job["timestep"]
    if float(model.opt.timestep) != dt or dt not in (.001, .002) or not request.limb.is_hand:
        raise ValueError("Hand preview requires the exact native clock and a hand request")
    primitive = SingleHandRequest(request.limb, request.source, request.target,
        reach_s=request.hand_reach_s, acquisition_policy=request.hand_acquisition_policy)
    if (motion is None or motion.prepare_s != job["preparation_s"] or motion.reference_mode != "timed"):
        raise ValueError("Connected hands require the exact declared timed execution preparation")
    contacts = dict(request.source_contacts)
    configured = replace(scene, start_configuration=contacts)
    supports = {l: h for l, h in contacts.items() if l != request.limb}
    final_contacts = {**contacts, request.limb: request.target}
    target = canonical_geometry(scene.region(request.target)).hand_frame
    source = canonical_geometry(scene.region(request.source)).hand_frame
    source_pairs, target_pairs = contact_pairs(model, contacts), contact_pairs(model, final_contacts)
    joints = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    side = request.limb.value.lower().removesuffix("_hand")
    arm_q = model.jnt_qposadr[[model.joint(f"{side}_{n}").id for n in
        ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")]]
    qref, qdref = np.array(reference.qpos), np.zeros(model.nv)
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    site_id = model.site(request.limb.value.lower() + "_site").id
    poses, policies = [qref.copy()], [source_pairs]
    phases = {"SOURCE": dict(intervals=0, duration_s=0., reference_movement=False)}
    support_summary = {}
    phase, tick, total, clipped = "SOURCE", 0, 0, 0
    max_speed = max_acceleration = 0.
    capture = endpoint_admission = None
    failure_details = {}
    geometry_end = 0
    geometry_reports = {}
    report = dict(feasible=False, classification="HAND_REFERENCE_PATH_UNRESOLVED", failure=None,
        native_grid=True, dt_s=dt, native_steps=0, nominal_reference_intervals=0, phases=phases,
        geometry=None, support=support_summary, continuous_certified=False, native_capture_verified=False,
        native_readiness_verified=False, future_fatigue_verified=False,
        native_source_support_observed=False, requires_native_source_admission=True,
        root_scope="declared nominal preparation/settle free-root metadata; actual unactuated root UNKNOWN",
        force_scope="independent zero-velocity allocation per pose with canonical frozen capacities; NOT executor forces; "
                    "timed native control recomputes ff4/ff3 at measured poses; actual feedback/fatigue remain unverified",
        reference_scope="timed C2 preparation with exact shaper reproduction; classic release/reach/settle shaper and nominal IK seeds; not actual kinematics",
        contact_policy_scope="source hand allowed through clearance only; target geometry permission after release is NOT native contact/capture permission",
        scope=SCOPE)

    def safe():
        if budget is not None:
            budget.check()

    def summarize_support(pose, intent, label):
        metrics = _check_nominal_support(bundle, pose, intent, budget)
        summary = support_summary.setdefault(label, dict(poses_checked=0, root_balance_residual_max=0.,
            motor_utilization_max=0., hand_margin_min_N=None, foot_normal_min_N=None))
        summary["poses_checked"] += 1
        for key in ("root_balance_residual", "motor_utilization_max"):
            output_key = "root_balance_residual_max" if key == "root_balance_residual" else key
            summary[output_key] = max(summary[output_key], metrics[key])
        for key in ("hand_margin_min_N", "foot_normal_min_N"):
            if metrics[key] is not None:
                summary[key] = metrics[key] if summary[key] is None else min(summary[key], metrics[key])

    def append(goal, allowed, four=None, *, timed_rate=None):
        nonlocal qref, qdref, total, clipped, max_speed, max_acceleration
        safe()
        previous, incoming_velocity = qref, qdref
        if timed_rate is None:
            shaped, rates = _shape_reference(model, goal, previous, incoming_velocity, dt)
        else:
            _, shaped, rates = foot_reference_goal(model, goal, previous, incoming_velocity, dt)
            position_error = float(np.max(np.abs(shaped - goal), initial=0.))
            rate_error = float(np.max(np.abs(rates - timed_rate), initial=0.))
            matched = report["preparation_reference_match"]
            matched["qpos_max_abs_error"] = max(matched["qpos_max_abs_error"], position_error)
            matched["qd_ref_max_abs_error"] = max(matched["qd_ref_max_abs_error"], rate_error)
            if position_error > 1e-10 or rate_error > 1e-10:
                raise ValueError("Timed preparation q_ref/qd_ref differs from exact native shaper reproduction")
            matched["intervals_checked"] += 1
        validate_reference_pose(model, shaped)
        speed = float(np.max(np.abs(rates[vi]), initial=0.))
        acceleration = float(np.max(np.abs(rates[vi] - incoming_velocity[vi]), initial=0.)) / dt
        if speed > .5 + 1e-10 or acceleration > 2. + 1e-7:
            raise ValueError("SHAPED reference exceeds the unchanged .5 rad/s or 2 rad/s^2 bounds")
        clipped += int(not np.allclose(shaped[qi], goal[qi], rtol=0, atol=1e-10))
        max_speed, max_acceleration = max(max_speed, speed), max(max_acceleration, acceleration)
        qref, qdref = shaped, rates
        poses.append(qref.copy())
        policies.append(allowed)
        total += 1
        summary = phases.setdefault(phase, dict(intervals=0, begin_parameter=total - 1, end_parameter=total))
        summary.update(intervals=summary["intervals"] + 1, end_parameter=total,
                       duration_s=(summary["intervals"] + 1) * dt,
                       reference_mode="timed" if timed_rate is not None else "classic")
        summarize_support(qref, supports, "three_contact")
        if four is not None:
            summarize_support(qref, four, "four_contact_" + phase.lower())

    def hand_frame_and_gate():
        scratch.qpos[:] = qref
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        site = scratch.site(request.limb.value.lower() + "_site")
        current = Frame(tuple(site.xpos), tuple(map(tuple, site.xmat.reshape(3, 3))))
        jacobian = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, scratch, jacobian, None, site_id)
        return current, dict(gap_m=float(np.linalg.norm(site.xpos - target.position)),
            orientation=float(np.array(current.normal) @ target.normal),
            relative_speed_m_s=float(np.linalg.norm(jacobian @ qdref)))

    def inspect_geometry():
        nonlocal geometry_end
        safe()
        segment, rules = poses[geometry_end:], policies[geometry_end:]
        with _geometry_budget(budget):
            geometry = inspect_path_geometry(model, segment, policies=rules, max_samples=2 * len(segment) - 1)
        raw = geometry.to_dict()
        geometry_reports[phase] = dict(begin_pose_index=geometry_end, end_pose_index=len(poses) - 1,
            **{k: v for k, v in raw.items() if k != "sample_parameters"})
        # Adjacent chunks share their boundary pose, retaining every midpoint
        # and policy intersection without repeatedly inspecting old prefixes.
        report["geometry"] = dict(feasible=geometry.feasible, phases=geometry_reports,
            knots_covered=len(poses) if geometry.feasible else geometry_end + 1,
            samples_checked=sum(g["samples_checked"] for g in geometry_reports.values()),
            continuous_certified=False, scope="all nominal knots and interval midpoints, including shared phase boundaries")
        if not geometry.feasible:
            raise ValueError("SHAPED full-body knot/midpoint geometry: " + geometry.reason)
        geometry_end = len(poses) - 1

    try:
        validate_reference_pose(model, qref)
        summarize_support(qref, supports, "three_contact")
        summarize_support(qref, contacts, "four_contact_source")
        safe()
        phase = "PREPARATION_PREFLIGHT"
        _, body_path, endpoint = prepare_whole_body(model, configured, profile, reference, motion,
            hand_target=target, limb=request.limb, target=request.target)
        if endpoint is None or not endpoint.converged:
            raise ValueError("Maintained whole-body endpoint IK did not converge")
        report["preparation_samples"] = len(body_path)
        with _geometry_budget(budget):
            preparation = plan_timed_preparation(model, body_path, job["preparation_s"], dt,
                initial_qref=qref, initial_qdref=qdref)
        report["timed_preparation"] = dict(feasible=preparation.feasible, classification=preparation.classification,
            reason=preparation.reason, failure=preparation.failure, metadata=preparation.metadata)
        if not preparation.feasible:
            failure_details = value(preparation.failure or {})
            raise ValueError(preparation.reason)
        if (len(preparation.qpos) != round(job["preparation_s"] / dt) + 1
                or len(preparation.qd_ref) != len(preparation.qpos)
                or not np.array_equal(qref, preparation.qpos[0]) or not np.array_equal(qdref, preparation.qd_ref[0])):
            raise ValueError("Timed preparation source/clock differs; no reference history reset allowed")
        report["preparation_reference_match"] = dict(intervals_checked=0, qpos_max_abs_error=0., qd_ref_max_abs_error=0.,
            endpoint_hold_checked=False, incoming_history_preserved=True)
        phase = "LOAD_TRANSFER"
        for tick, goal in enumerate(preparation.qpos[1:]):
            append(np.asarray(goal), source_pairs, contacts, timed_rate=preparation.qd_ref[tick + 1])
        _, stopped, stop_rate = foot_reference_goal(model, qref, qref, qdref, dt)
        if not np.allclose(stopped, qref, rtol=0, atol=1e-10) or np.max(np.abs(stop_rate[vi]), initial=0.) > 1e-8:
            raise ValueError("Timed preparation endpoint cannot join an unchanged stopped hold")
        report["preparation_reference_match"].update(endpoint_hold_checked=True,
            outgoing_motor_rate_max_rad_s=float(np.max(np.abs(qdref[vi]), initial=0.)))
        inspect_geometry()
        phase = "RELEASE_CLEARANCE"
        clear = Frame(tuple(np.array(source.position) + .01 * np.array(source.normal)), source.rotation)
        base = qref.copy()
        for tick in range(round(.5 / dt)):
            safe()
            desired = reach_frame(source, clear, (tick + 1) * dt, .5, 0.)
            solution = solve_hand_reference(model, qref, request.limb, desired)
            if not solution.converged:
                raise ValueError("Nominal shaped-pose release IK: " + solution.reason)
            goal = base.copy()
            goal[arm_q] = np.asarray(solution.qpos)[arm_q]
            append(goal, source_pairs)
        # A zero-duration policy change tests release itself, not merely the
        # first later pose. Source permission ends here and never returns.
        poses.append(qref.copy())
        policies.append(target_pairs)
        phases["RELEASE"] = dict(intervals=0, duration_s=0., native_interval_parameter=total,
                                 physical_release=False, source_geometry_permission_ends=True)
        phase = "THREE_POINT"
        hold = qref.copy()
        for tick in range(round(primitive.support_s / dt)):
            append(hold, target_pairs)
        inspect_geometry()
        begin, preceding = hand_frame_and_gate()
        phase = "REACH"
        for tick in range(round((primitive.reach_s + primitive.capture_timeout_s) / dt)):
            safe()
            desired = reach_frame(begin, target, tick * dt, primitive.reach_s, primitive.clearance_m)
            solution = solve_hand_reference(model, qref, request.limb, desired)
            if not solution.converged:
                raise ValueError("Nominal shaped-pose reach IK: " + solution.reason)
            goal = qref.copy()
            goal[arm_q] = np.asarray(solution.qpos)[arm_q]
            append(goal, target_pairs)
            _, gate = hand_frame_and_gate()
            stopped = float(np.max(np.abs(qdref[vi]), initial=0.)) <= 1e-8
            geometric = (gate["gap_m"] <= CAPTURE_DISTANCE + 1e-12 and gate["orientation"] >= CAPTURE_ORIENTATION
                         and gate["relative_speed_m_s"] <= CAPTURE_SPEED + 1e-12)
            preferred = (primitive.acquisition_policy == "first_eligible" or tick * dt >= primitive.reach_s + .1 - 1e-12
                and gate["relative_speed_m_s"] <= preceding["relative_speed_m_s"] + 1e-12
                and gate["gap_m"] <= preceding["gap_m"] + 1e-12)
            if stopped and geometric and preferred:
                capture = dict(**gate, reference_stopped=True, nominal_reference_time_s=tick * dt,
                    native_interval_parameter=total, physical_capture=False,
                    scope="nominal endpoint branch only; actual strict capture/reaction gate is required at runtime")
                break
            preceding = gate
        if capture is None:
            raise ValueError("Nominal target geometry/reference stop not attained within reach + capture timeout")
        inspect_geometry()
        phase, tick = "SETTLE", 0
        safe()
        solved = solve_contact_pose(model, configured, profile, qref, final_contacts)
        endpoint_admission = dict(admitted=solved.admitted, reason=solved.reason)
        if not solved.admitted:
            raise ValueError("Nominal captured all-HOLD endpoint admission: " + solved.reason)
        settle_start, settle_goal = qref.copy(), np.asarray(solved.qpos)
        tangent = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, tangent, 1., settle_start, settle_goal)
        for tick in range(round(primitive.settle_timeout_s / dt)):
            blend, _ = minimum_jerk((tick + 1) * dt, .5)
            goal = settle_start.copy()
            mujoco.mj_integratePos(model, goal, tangent, blend)
            append(goal, target_pairs, final_contacts)
            if ((tick + 1) * dt >= .5 and np.max(np.abs(qref[qi] - settle_goal[qi]), initial=0.) <= 1e-10
                    and np.max(np.abs(qdref[vi]), initial=0.) <= 1e-8):
                break
        else:
            raise ValueError("Nominal settle reference did not stop within maintained settle timeout")
        inspect_geometry()
        report.update(feasible=True, classification="NOMINAL_NATIVE_CLOCK_REFERENCE_CLEAR",
            reason="All shaped nominal hand knots/midpoints and frozen-bound support checks passed; native motion/capture/readiness unverified")
    except (ValueError, np.linalg.LinAlgError) as error:
        report.update(reason=str(error), failure={"phase": phase, "phase_index": tick,
            "native_interval_parameter": total, "nominal_elapsed_s": total * dt, "reason": str(error),
            **failure_details, **value(getattr(error, "metadata", {}))})
    report.update(nominal_reference_intervals=total, geometry_knots=len(poses),
        planned_qpos_sha256=hashlib.sha256(np.asarray(poses, dtype="<f8").tobytes()).hexdigest(),
        shaped_speed_max_rad_s=max_speed, shaped_acceleration_max_rad_s2=max_acceleration,
        shaped_not_raw_goal_intervals=clipped, nominal_capture=capture, endpoint_admission=endpoint_admission,
        incoming_qpos=value(reference.qpos), final_qpos=qref.tolist(), final_qdref=qdref.tolist(),
        final_contacts=value(final_contacts) if report["feasible"] else None)
    return report


def _preview_foot_reference(bundle, job, request, reference, motion, *, budget=None):
    """Nominal timed preparation and full flight, with no native-source predicate."""
    import numpy as np
    from boulder_v1.foot_planning import foot_reference_goal
    from boulder_v1.geometry_preflight import contact_pairs, inspect_path_geometry
    from boulder_v1.whole_body_motion import plan_timed_preparation, prepare_whole_body

    model, _, scene, profile, _, _ = bundle
    contacts = dict(request.source_contacts)
    supports = {l: h for l, h in contacts.items() if l != request.limb}
    qref, qdref = np.asarray(reference.qpos).copy(), np.zeros(model.nv)
    stage, tick, failure_details = "SOURCE_STATIC_BALANCE", 0, {}
    report = dict(feasible=False, classification="NOMINAL_FOOT_REFERENCE_REJECTED", reason="Not assessed",
        preparation=None, geometry=None, path=None, failure=None, source_static_balance=None,
        native_source_support_observed=False, requires_native_source_admission=True,
        future_fatigue_verified=False, native_steps=0, scope=SCOPE)
    try:
        report["source_static_balance"] = _check_nominal_support(bundle, qref, contacts, budget)
        _check_nominal_support(bundle, qref, supports, budget)
        stage = "PREPARATION_REFERENCE"
        _, nodes, _ = prepare_whole_body(model, replace(scene, start_configuration=contacts), profile, reference, motion)
        with _geometry_budget(budget):
            timed = plan_timed_preparation(model, nodes, job["preparation_s"], job["timestep"],
                initial_qref=qref, initial_qdref=qdref)
        report["preparation"] = dict(feasible=timed.feasible, classification=timed.classification,
            reason=timed.reason, failure=timed.failure, metadata=timed.metadata)
        if not timed.feasible:
            failure_details = value(timed.failure or {})
            raise ValueError(timed.reason)
        if (len(timed.qpos) != round(job["preparation_s"] / job["timestep"]) + 1
                or len(timed.qd_ref) != len(timed.qpos)
                or not np.array_equal(qref, timed.qpos[0]) or not np.array_equal(qdref, timed.qd_ref[0])):
            raise ValueError("Foot timed preparation source/clock differs; no history reset allowed")
        poses = [qref.copy()]
        report["preparation_reference_match"] = dict(intervals_checked=0, qpos_max_abs_error=0.,
            qd_ref_max_abs_error=0., endpoint_hold_checked=False)
        for tick, goal in enumerate(timed.qpos[1:]):
            if budget is not None:
                budget.check()
            _, qref, qdref = foot_reference_goal(model, goal, qref, qdref, job["timestep"])
            pose_error = float(np.max(np.abs(qref - goal), initial=0.))
            rate_error = float(np.max(np.abs(qdref - timed.qd_ref[tick + 1]), initial=0.))
            matched = report["preparation_reference_match"]
            matched["qpos_max_abs_error"] = max(matched["qpos_max_abs_error"], pose_error)
            matched["qd_ref_max_abs_error"] = max(matched["qd_ref_max_abs_error"], rate_error)
            if pose_error > 1e-10 or rate_error > 1e-10:
                raise ValueError("Foot timed q_ref/qd_ref differs from exact shaper reproduction")
            matched["intervals_checked"] += 1
            _check_nominal_support(bundle, qref, contacts, budget)
            _check_nominal_support(bundle, qref, supports, budget)
            poses.append(qref.copy())
        _, held, stopped = foot_reference_goal(model, qref, qref, qdref, job["timestep"])
        if not np.allclose(held, qref, rtol=0, atol=1e-10) or np.max(np.abs(stopped), initial=0.) > 1e-8:
            raise ValueError("Foot timed endpoint cannot join an unchanged stopped hold")
        matched["endpoint_hold_checked"] = True
        stage = "PREPARATION_GEOMETRY"
        with _geometry_budget(budget):
            geometry = inspect_path_geometry(model, poses, contact_pairs(model, contacts), max_samples=2 * len(poses) - 1)
        report["geometry"] = {k: v for k, v in geometry.to_dict().items() if k != "sample_parameters"}
        if not geometry.feasible:
            raise ValueError("Timed foot preparation geometry: " + geometry.reason)
        stage = "FLIGHT_REFERENCE_GEOMETRY_SUPPORT"
        report["path"] = _assess_path(bundle, job, request.limb, request.target, qref, qref, contacts, budget, initial_velocity=qdref)
        if not report["path"]["feasible"]:
            failure_details = value(report["path"].get("metadata", {}).get("reference_failure", {}))
            raise ValueError(report["path"]["reason"])
        report.update(feasible=True, classification="NOMINAL_FOOT_REFERENCE_CLEAR",
            reason="All nominal timed preparation/flight geometry and static support passed; native source/support/acquisition unobserved",
            final_qpos=report["path"]["final_qpos"])
    except (ValueError, np.linalg.LinAlgError) as error:
        report.update(reason=str(error), failure={"phase": stage, "phase_index": tick, "reason": str(error),
            **failure_details, **value(getattr(error, "metadata", {}))})
    return report


def _nominal_preview(bundle, job, budget):
    """Construct fixed-family nominal references; live source guards are not queried."""
    import mujoco
    import numpy as np
    from boulder_v1.ascending_sequence import foot_motion
    from boulder_v1.contact_geometry import Frame, canonical_geometry
    from boulder_v1.contact_ik import solve_contact_pose
    from boulder_v1.foot_reference_candidates import FOOT_REFERENCE_CANDIDATES
    from boulder_v1.foot_transfer import FootRequest
    from boulder_v1.reference_candidates import REFERENCE_CANDIDATES
    from boulder_v1.schema import Limb
    from boulder_v1.static_state import initialize_static_reference
    from boulder_v1.support_allocation import support_allocation_scope
    from boulder_v1.transfer_feasibility import _candidate_motion
    from boulder_v1.transfers import TransferRequest
    from boulder_v1.whole_body_motion import reference_frames
    from boulder_v1.foot_planning import FootPathSpec

    model, _, scene, profile, seed, _ = bundle
    contacts = dict(scene.start_configuration)
    rows, gaps = [], []
    pelvis = mujoco.MjData(model)
    pelvis.qpos[:] = seed
    mujoco.mj_kinematics(model, pelvis)
    initial_pelvis_z = float(pelvis.body("pelvis").xpos[2])
    for index, (name, target) in enumerate(job["moves"]):
        if budget is not None:
            budget.check()
        limb = Limb(name)
        configured = replace(scene, start_configuration=contacts)
        scratch = mujoco.MjData(model)
        row = dict(move_index=index, limb=name, target=target, nominal_only=True,
            native_source_support_observed=False, requires_native_source_admission=True,
            future_fatigue_verified=False, runtime_selection_required=True)
        rows.append(row)
        with support_allocation_scope("constrained"):
            try:
                reference, manager = initialize_static_reference(model, scratch, configured, profile, seed, contacts)
                snapshot = manager.contact_snapshot()
                row["source_admission"] = dict(admitted=True, reference_qpos=value(reference.qpos),
                    reference_residuals=value(reference.residuals), source_contacts=value(contacts),
                    scratch_snapshot=value(snapshot), scratch_time_s=float(scratch.time),
                    native_source_support_observed=False, requires_native_source_admission=True,
                    scope="nominal geometric/hand-bound admission; raw UNSETTLED forward-solve forces are NOT a native source guard")
                if job["foot_path"]["tracking_mode"] == "coordinated":
                    row["source_clearance_envelopes"] = _source_clearance_envelopes(
                        bundle, job, reference.qpos, contacts, budget, incoming=seed)
                row["source_static_balance"] = _check_nominal_support(bundle, reference.qpos, contacts, budget)
            except ValueError as error:
                row["source_admission"] = dict(admitted=False, reason=str(error))
                gaps.append(f"move {index}: nominal source geometry/static balance admission: {error}")
                break
            row["incoming_qpos_sha256"] = value_sha(reference.qpos)
            foot = FootRequest(limb, contacts[limb], target, path=FootPathSpec(**job["foot_path"])) if limb.is_foot else None
            request = TransferRequest(limb, contacts[limb], target, contacts,
                support_contacts={l: h for l, h in contacts.items() if l != limb}, hand_reach_s=3., foot_request=foot)
            if limb.is_hand:
                candidates = REFERENCE_CANDIDATES
            else:
                # Exactly the existing six geometric foot translations. No pose
                # adjustment is made to obtain native pressure or contact flags.
                stock = foot_motion(model, scratch, configured, profile, request, job["preparation_s"])
                root, _ = reference_frames(model, reference.qpos)
                delta = np.asarray(stock.root_target.position) - root.position
                rise = np.array((0., 0., min(.36 * max(0.,
                    canonical_geometry(scene.region(target)).foot_frame.position[2]
                    - canonical_geometry(scene.region(contacts[limb])).foot_frame.position[2]), .04 * profile.leg_reach)))
                lateral = delta - rise
                offsets = (lateral + .5 * rise, lateral, .5 * lateral, np.zeros(3),
                           np.array((0., 0., -.01 * profile.leg_reach)))
                candidates = ((FOOT_REFERENCE_CANDIDATES[0], stock), *tuple((candidate, replace(stock, root_target=Frame(
                    tuple(np.asarray(root.position) + offset), root.rotation)))
                    for candidate, offset in zip(FOOT_REFERENCE_CANDIDATES[1:], offsets)))
            selection = dict(feasible=False, selected_name=None, nominal_only=True, assessments=[])
            row["selection"] = selection
            selected = None
            for candidate_name, policy_or_motion in candidates:
                if budget is not None:
                    budget.check()
                try:
                    guide = (_candidate_motion(model, reference.qpos, configured, profile, request, policy_or_motion)[0]
                             if limb.is_hand else policy_or_motion)
                    guide = replace(guide, prepare_s=job["preparation_s"], reference_mode="timed")
                    checker = _preview_hand_reference if limb.is_hand else _preview_foot_reference
                    checked = checker(bundle, job, request, reference, guide, budget=budget)
                except (ValueError, np.linalg.LinAlgError) as error:
                    checked = dict(feasible=False, classification="NOMINAL_CANDIDATE_GENERATION_REJECTED",
                        reason=str(error), failure=value(getattr(error, "metadata", {})))
                selection["assessments"].append(dict(name=candidate_name, feasible=checked["feasible"],
                    classification=checked["classification"], reason=checked.get("reason"), failure=checked.get("failure"),
                    reference_evidence=checked))
                if checked["feasible"]:
                    selected = checked
                    selection.update(feasible=True, selected_name=candidate_name)
                    break
            if selected is None:
                failures = "; ".join(f"{a['name']}: {a['reason']}" for a in selection["assessments"])
                gaps.append(f"move {index}: fixed nominal {'hand' if limb.is_hand else 'foot'} candidate family exhausted: {failures}")
                break
            row["hand_reference" if limb.is_hand else "foot_reference"] = selected
            if limb.is_foot:
                row["path"] = selected["path"]
            contacts = {**contacts, limb: target}
            solved = solve_contact_pose(model, replace(scene, start_configuration=contacts), profile,
                                        selected["final_qpos"], contacts)
            row["endpoint_admission"] = dict(admitted=solved.admitted, reason=solved.reason, qpos_sha256=value_sha(solved.qpos),
                scope="nominal all-HOLD geometry/hand bounds, NOT a native supported handoff")
            if not solved.admitted:
                gaps.append(f"move {index}: nominal all-HOLD endpoint admission: {solved.reason}")
                break
            if not np.allclose(solved.qpos, selected["final_qpos"], rtol=0, atol=1e-10):
                gaps.append(f"move {index}: endpoint admission changed the planned reference; intervening reference history is unassessed")
                break
            try:
                row["endpoint_static_balance"] = _check_nominal_support(bundle, solved.qpos, contacts, budget)
            except ValueError as error:
                gaps.append(f"move {index}: nominal endpoint static balance: {error}")
                break
            seed = np.array(solved.qpos)
    if not gaps and value(contacts) != job["goal_contacts"]:
        gaps.append("Nominal shadow endpoint contact intent differs from the declared four goal contacts")
    pelvis.qpos[:] = seed
    mujoco.mj_kinematics(model, pelvis)
    rise = float(pelvis.body("pelvis").xpos[2]) - initial_pelvis_z
    required = job.get("min_pelvis_rise_m")
    if not gaps and required is not None and rise < required:
        gaps.append(f"Nominal reference-root pelvis rise {rise:.9g} m is below declared {required:.9g} m; actual unactuated root remains unobserved")
    return dict(moves=rows, gaps=gaps, feasible=not gaps and len(rows) == len(job["moves"]),
        nominal_pelvis_rise_m=rise, nominal_goal_contacts=value(contacts), native_goal_observed=False,
        native_source_support_observed=False, requires_native_source_admission=True, future_fatigue_verified=False,
        actual_root_feedback_verified=False,
        selection_scope="fixed nominal policy/IK families only; runtime selection and native source/foot guards are unchanged",
        scope=SCOPE, native_steps=0, fatigue_advanced=False, scratch_state_adopted=False,
        measured_runtime_preflight_required_after_every_move=True)


def _stationary_dynamics_bench_geometry(bundle, job, budget):
    """Sample the nominal hand task and optional foot path; no contact events."""
    import numpy as np
    from boulder_v1.contact_geometry import Frame, canonical_geometry
    from boulder_v1.contact_motion import reference_frames
    from boulder_v1.geometry_preflight import inspect_pose_geometry, contact_pairs
    from boulder_v1.schema import Limb
    from boulder_v1.single_hand import reach_frame
    from boulder_v1.whole_body_control import nominal_world_seed
    if job["moves"] not in ([["RIGHT_HAND", "reach_target"]], [["RIGHT_HAND", "reach_target"], ["LEFT_FOOT", "foot_target"]]):
        raise ValueError("Stationary dynamics bench must declare its exact hand or hand/foot benchmark")
    contacts = dict(bundle.scene.start_configuration)
    frames = dict(reference_frames(bundle.model, bundle.seed))
    moving = Limb.RIGHT_HAND
    source, target = frames[moving], canonical_geometry(bundle.scene.region("reach_target")).hand_frame
    clear = Frame(tuple(np.asarray(source.position) + .01 * np.asarray(source.normal)), source.rotation)
    pose, checked = np.array(bundle.seed), 0
    supports = {l: h for l, h in contacts.items() if l != moving}
    for stage, begin, end, count, arch in (("clearance", source, clear, 8, 0.), ("reach", clear, target, 24, .02)):
        for i in range(1, count + 1):
            budget.check()
            task = reach_frame(begin, end, i, count, arch)
            pose = nominal_world_seed(bundle.model, pose, bundle.seed[:7], {**frames, moving: task})
            allowed = contacts if stage == "clearance" and i < count else {**supports, moving: "reach_target"} if stage == "reach" else supports
            geometry = inspect_pose_geometry(bundle.model, pose, contact_pairs(bundle.model, allowed))
            checked += 1
            if not geometry.feasible:
                return dict(feasible=False, gaps=["Stationary hand task geometry: " + geometry.reason], samples=checked,
                    failure=geometry.to_dict(), physical_success=False)
    contacts[moving] = "reach_target"
    if len(job["moves"]) == 1:
        return dict(feasible=True, gaps=[], hand_task_samples=checked, physical_success=False,
            scope="Sparse stationary hand goal geometry only; no native release/capture, accepted history or readiness proof")
    foot = _assess_path(bundle, job, Limb.LEFT_FOOT, "foot_target", pose, pose, contacts, budget)
    return dict(feasible=foot["feasible"], gaps=[] if foot["feasible"] else ["Post-hand nominal foot path unresolved"],
        hand_task_samples=checked, foot=foot, physical_success=False,
        scope="Sparse stationary hand goal geometry plus full nominal foot geometry/static estimates; no native release/capture, executed history or continuous hand-path proof")


def _preflight_dynamics_job(job, *, output=None, budget=None, released_dependencies=None,
                            controller_source_sha256=None, baseline_only=False):
    """New-controller source QP and nominal geometry, never old-kernel replay."""
    started = time.monotonic()
    from scripts.run_reliability_tests import source_hashes
    frozen = source_hashes()
    result = dict(format_version="functional_climbing_preflight_v1", job=value(job), job_sha256=value_sha(job),
        request_sha256=value_sha(job), controller_source_sha256=controller_source_sha256, baseline_only=baseline_only,
        complete=False, gaps=[], native_steps=0, native_episodes=0, native_verified=False,
        native_validation_readiness=False, native_dispatch_ready=False, physical_success=False,
        training=False, checkpoints_loaded=False, scratch_state_adopted=False,
        scope="Instantaneous compliance-aware source QP and nominal task geometry only; no predicted native transfer, future force, fatigue or stability proof")
    with no_native_steps(preserve_guards=True):
        from scripts.run_reliability_tests import NonphysicalViolation
        try:
            import mujoco
            import numpy as np
            from boulder_v1.contact_motion import reference_frames
            from boulder_v1.schema import Limb
            from boulder_v1.geometry_preflight import contact_pairs, inspect_pose_geometry, assess_interval_clearance
            from boulder_v1.static_state import initialize_static_reference, _integration_state
            from boulder_v1.static_control import StaticStartupSpec, assess_static_startup
            from boulder_v1.support_allocation import support_allocation_scope
            from boulder_v1.whole_body_control import DynamicsSpec, solve_whole_body
            with _preflight_budget(budget, wall_s=3600.) as active, support_allocation_scope("constrained"):
                bundle = build_exact_fixture(job)
                spec = DynamicsSpec(**job["dynamics"])
                pairs = contact_pairs(bundle.model, bundle.scene.start_configuration)
                geometry = inspect_pose_geometry(bundle.model, bundle.seed, pairs)
                result.update(fixture_inputs=bundle.inputs, source_geometry=geometry.to_dict(),
                    model_xml_sha256=bundle.inputs["model_xml_sha256"], model_binary_sha256=bundle.inputs["model_binary_sha256"])
                if not geometry.feasible:
                    result["gaps"].append("Source geometry rejected")
                else:
                    scratch = mujoco.MjData(bundle.model)
                    reference, manager = initialize_static_reference(bundle.model, scratch, bundle.scene,
                        bundle.profile, bundle.seed, bundle.scene.start_configuration)
                    if "source_startup" in job:
                        startup = StaticStartupSpec(**job["source_startup"])
                        result["startup_assessment"] = value(assess_static_startup(bundle.model, scratch, manager.scene,
                            bundle.profile, reference, manager, spec=startup))
                        if not result["startup_assessment"]["admissible"]:
                            result["gaps"].append("Original instantaneous preload admission rejected")
                        spec = replace(spec, motor_reserve_fraction=max(spec.motor_reserve_fraction, startup.motor_reserve_fraction))
                    before = _integration_state(bundle.model, scratch).tobytes()
                    proposal = solve_whole_body(bundle.model, scratch, manager, reference_frames(bundle.model, reference.qpos),
                        reference.qpos[:7], reference.qpos, np.zeros(bundle.model.nv), stance_settled=False, spec=spec)
                    result["dynamics_source_command"] = dict(feasible=proposal.feasible, reason=proposal.reason,
                        metadata=dict(proposal.metadata), spec=value(spec), torque_Nm=proposal.torques_Nm)
                    if before != _integration_state(bundle.model, scratch).tobytes():
                        raise ValueError("Controller source query changed scratch observation inputs")
                    if not proposal.feasible:
                        result["gaps"].append("Instantaneous source dynamics command unresolved: " + proposal.reason)
                    interval = assess_interval_clearance(bundle.model, reference.qpos, job["timestep"], pairs,
                        retain_contributions=False)
                    result["source_interval_clearance"] = interval.to_summary()
                    if not interval.feasible:
                        result["gaps"].append("Conditional source interval clearance rejected")
                    if not baseline_only:
                        supplied = {} if released_dependencies is None else released_dependencies
                        missing = [name for name in job.get("requires_success", ()) if not (
                            name in supplied and supplied[name].get("controller_source_sha256") == controller_source_sha256
                            and qualify_episode(supplied[name])["success"] is True)]
                        if missing:
                            result["gaps"].append("Missing qualifying same-controller parents: " + ", ".join(missing))
                        if (job["fixture"].startswith("bench_") and len(job["moves"]) == 1
                                and Limb(job["moves"][0][0]).is_foot):
                            limb, target = job["moves"][0]
                            result["nominal_geometry"] = _assess_path(bundle, job, Limb(limb), target,
                                reference.qpos, reference.qpos, dict(reference.contact_intent), active)
                            if not result["nominal_geometry"]["feasible"]:
                                result["gaps"].append("Nominal world-task path geometry/support unresolved")
                        elif job["fixture"].startswith("bench_"):
                            result["nominal_geometry"] = _stationary_dynamics_bench_geometry(bundle, job, active)
                            result["gaps"].extend(result["nominal_geometry"]["gaps"])
                        else:
                            # The connected nominal preview may remain unresolved.
                            # Never release physical work by treating that as success.
                            result["nominal_preview"] = _nominal_preview(bundle, job, active)
                            result["gaps"].extend(result["nominal_preview"]["gaps"])
                active.check()
                result["complete"] = True
            if hasattr(active, "metrics"):
                result["resources"] = active.metrics()
        except (Exception, NonphysicalViolation) as error:
            result["gaps"].append(f"{type(error).__name__}: {error}")
    result["sources_unchanged"] = source_hashes() == frozen
    if not result["sources_unchanged"]:
        result["complete"] = False
        result["gaps"].append("Source changed during preflight")
    ready = result["complete"] and not result["gaps"] and not baseline_only
    result.update(native_dispatch_ready=bool(ready), native_validation_readiness=bool(ready),
        status="BASELINE_ONLY" if baseline_only and result["complete"] else "READY_FOR_NATIVE_REVIEW" if ready else "BLOCKED_PREFLIGHT",
        native_dispatch_ready_scope=result["scope"], wall_s=time.monotonic() - started)
    return write_json(output, result) if output is not None else value(result)


def preflight_job(job, *, output=None, budget=None, released_dependencies=None,
                  controller_source_sha256=None, baseline_only=False):
    """Return a static receipt without an episode, retry, native step or retiming."""
    if "dynamics" in job:
        return _preflight_dynamics_job(job, output=output, budget=budget,
            released_dependencies=released_dependencies, controller_source_sha256=controller_source_sha256,
            baseline_only=baseline_only)
    if output is not None:
        output = checked_output(output)
        if output.exists():
            raise FileExistsError(output)
    started = time.monotonic()
    if type(baseline_only) is not bool:
        raise ValueError("baseline_only must be a literal bool")
    contact_mode = isinstance(job.get("foot_path"), Mapping) and job["foot_path"].get("tracking_mode") == "contact"
    coordinated = isinstance(job.get("foot_path"), Mapping) and job["foot_path"].get("tracking_mode") in ("coordinated", "contact")
    contact_pair = contact_mode and len(job.get("moves", ())) == 2 and job.get("fixture") == "bench_lf"
    continuation = "reference_continuation" in job
    receipt = dict(format_version="functional_climbing_preflight_v1", job=value(job), job_sha256=value_sha(job),
        request_sha256=value_sha(job),
        status="BLOCKED_PREFLIGHT", complete=False, native_validation_readiness=False, native_verified=False,
        native_episodes=0, native_steps=0, training=False, checkpoints_loaded=False, scratch_state_adopted=False,
        continuous_certified=False, future_fatigue_verified=False, scope=SCOPE, gaps=[], source_geometry=None,
        native_source_support_observed=False, requires_native_source_admission=True,
        baseline_only=baseline_only, controller_source_sha256=controller_source_sha256,
        native_dispatch_ready_scope="deterministic nominal geometry/static-reference coverage only; NOT native support, capture, readiness, fatigue or authorization")
    sources = [Path(__file__).resolve(), *sorted((ROOT / "src/boulder_v1").glob("*.py"))]
    if continuation:
        sources.append(ROOT / "scripts/preflight_contact_pipeline.py")
        if contact_mode:
            sources.append(ROOT / "scripts/preflight_contact_control.py")
        receipt.update(native_review_readiness=False, physical_success=False, native_capture_verified=False,
            native_readiness_verified=False, physical_continuous_certified=False,
            scope="CONDITIONAL production command references/geometry and sampled static support; NOT native verification or physical success",
            native_dispatch_ready_scope="NATIVE REVIEW of the exact single-foot bench reference protocol only; "
                "conditional on continuous original ACTUAL speed caps, NOT authorization, equilibrium or physical success")
    receipt["source_sha256"] = {str(p.relative_to(ROOT)): file_sha(p) for p in sources}
    with no_native_steps(preserve_guards=continuation):
        from scripts.run_reliability_tests import NonphysicalViolation
        try:
            with _preflight_budget(budget, **({"wall_s": 3600.} if contact_mode else {})) as active:
                active.check()
                bundle = build_exact_fixture(job)
                from boulder_v1.foot_planning import FootPathSpec
                from boulder_v1.geometry_preflight import contact_pairs, inspect_pose_geometry
                from boulder_v1.schema import Limb
                FootPathSpec(**job["foot_path"]).validate(job["timestep"])
                if continuation:
                    from boulder_v1.contact_reference import ContactContinuationSpec
                    spec = ContactContinuationSpec(**job["reference_continuation"])
                    spec.validate(job["timestep"])
                    if not coordinated:
                        raise ValueError("reference_continuation requires coordinated foot tracking")
                    receipt["reference_continuation"] = value(spec)
                if float(bundle.model.opt.timestep) != job["timestep"]:
                    raise ValueError("Compiled timestep differs from exact job clock")
                with _geometry_budget(active):
                    geometry = inspect_pose_geometry(bundle.model, bundle.seed, contact_pairs(bundle.model, bundle.scene.start_configuration))
                    receipt["source_geometry"] = geometry.to_dict()
                    receipt["fixture_inputs"] = bundle.inputs
                    receipt.update({k: bundle.inputs.get(k) for k in ("model_xml_sha256", "model_binary_sha256")})
                    if continuation:
                        from boulder_v1.geometry_preflight import assess_interval_clearance
                        active.check()
                        receipt["source_interval_clearance"] = assess_interval_clearance(bundle.model, bundle.seed,
                            job["timestep"], contact_pairs(bundle.model, bundle.scene.start_configuration),
                            root_linear_speed_m_s=.10, root_angular_speed_rad_s=.50, hinge_speed_rad_s=1.,
                            clearance_m=.001, numeric_uncertainty_m=spec.numeric_uncertainty_m).to_summary()
                        receipt["source_interval_binding"] = dict(job_sha256=receipt["job_sha256"],
                            exact_seed_qpos_sha256=value_sha(bundle.seed), fixture_inputs_sha256=value_sha(bundle.inputs),
                            dt_s=job["timestep"], continuous_actual_speed_caps_assumed=True,
                            physical_continuous_certified=False, runtime_source_interval_guard_required=True)
                        active.check()
                    elif coordinated:
                        receipt["source_clearance_envelopes"] = _source_clearance_envelopes(
                            bundle, job, bundle.seed, bundle.scene.start_configuration, active)
                    if "source_startup" in job and geometry.feasible:
                        import mujoco
                        from boulder_v1.static_control import StaticStartupSpec, assess_static_startup
                        from boulder_v1.static_state import initialize_static_reference
                        from boulder_v1.support_allocation import support_allocation_scope

                        startup = StaticStartupSpec(**job["source_startup"])
                        scratch = mujoco.MjData(bundle.model)
                        with support_allocation_scope("constrained"):
                            reference, manager = initialize_static_reference(bundle.model, scratch, bundle.scene,
                                bundle.profile, bundle.seed, bundle.scene.start_configuration)
                            active.check()
                            receipt["startup_assessment"] = value(assess_static_startup(bundle.model, scratch,
                                manager.scene, bundle.profile, reference, manager, spec=startup))
                        receipt["startup_assessment_binding"] = dict(job_sha256=receipt["job_sha256"],
                            source_startup_sha256=value_sha(job["source_startup"]), fixture_inputs_sha256=value_sha(bundle.inputs),
                            exact_seed_qpos_sha256=value_sha(bundle.seed), initialized_reference_qpos_sha256=value_sha(reference.qpos),
                            dt_s=job["timestep"], scratch_time_s=float(scratch.time), scratch_state_adopted=False,
                            scope="fresh initialized scratch; instantaneous assessment only, NOT equilibrium, sustained readiness or future support")
                        if coordinated and not continuation:
                            receipt["startup_source_clearance_envelopes"] = _source_clearance_envelopes(
                                bundle, job, reference.qpos, bundle.scene.start_configuration, active, incoming=bundle.seed)
                        if receipt["startup_assessment"].get("admissible") is not True:
                            receipt["gaps"].append("Instantaneous source startup assessment rejected: "
                                + str(receipt["startup_assessment"].get("reason")))
                    supplied = {} if released_dependencies is None else released_dependencies
                    if not isinstance(supplied, Mapping):
                        raise ValueError("released_dependencies requires runner-verified raw role witnesses, not claimed success IDs")
                    if supplied and (not isinstance(controller_source_sha256, str) or len(controller_source_sha256) != 64
                            or any(c not in "0123456789abcdef" for c in controller_source_sha256)):
                        raise ValueError("Role witnesses require the runner's explicit expected controller source hash")
                    released = {key for key, result in supplied.items() if isinstance(result, Mapping)
                        and result.get("job", {}).get("qualification_role", result.get("job", {}).get("id")) == key
                        and result.get("controller_source_sha256") == controller_source_sha256
                        and qualify_episode(result)["success"] is True}
                    receipt["released_dependency_evidence_sha256"] = {key: value_sha(supplied[key]) for key in sorted(released)}
                    missing = set(job.get("requires_success", [])) - released
                    if continuation and missing and not baseline_only:
                        receipt["gaps"].append("Missing independently qualifying parent evidence: " + ", ".join(sorted(missing)))
                    if baseline_only:
                        receipt["baseline_scope"] = ("exact factory construction, source geometry and instantaneous startup only; no nominal motion analysis"
                            if "source_startup" in job else "exact factory construction and source geometry only; no nominal motion analysis")
                    elif not geometry.feasible:
                        receipt["gaps"].append("Source full-body geometry rejected before any scratch admission: " + geometry.reason)
                    elif continuation and not job["fixture"].startswith("bench_"):
                        receipt["gaps"].append("Connected continuation preflight not yet implemented/admitted")
                    elif len(job["moves"]) > 3 and missing:
                        receipt["baseline_scope"] = "exact fixture and source geometry only; nominal chain deferred"
                        receipt["gaps"].append("Conditional macro nominal chain deferred until independently qualifying parent evidence: " + ", ".join(sorted(missing)))
                    elif job["fixture"].startswith("bench_"):
                        if job["preparation_mode"] != "none" or len(job["moves"]) != 1 and not contact_pair:
                            raise ValueError("Bench must have one move and no whole-body preparation")
                        if contact_pair and (job["moves"] != [["RIGHT_HAND", "reach_target"], ["LEFT_FOOT", "foot_target"]]
                                or job.get("qualification_scope") != "prerequisite"):
                            raise ValueError("Contact pair must declare the exact stationary hand/foot prerequisite protocol")
                        name, target = job["moves"][-1] if contact_pair else job["moves"][0]
                        expected = ("LEFT_FOOT", "foot_target") if job["fixture"] == "bench_lf" else ("RIGHT_FOOT", "right_foot_target")
                        if (name, target) != expected:
                            raise ValueError("Bench move differs from exact original/mirrored target")
                        if continuation:
                            from scripts.preflight_contact_pipeline import assess_archived_alignment, assess_contact_pipeline
                            active.check()
                            receipt["archived_alignment"] = assess_archived_alignment(job, budget=active)
                            active.check()
                            if contact_mode:
                                from scripts.preflight_contact_control import changing_root, assess_connected_protocol
                                side = "LF" if job["fixture"] == "bench_lf" else "RF"
                                boundary, motion, declaration = changing_root(side, "coupled")
                                receipt["changing_root_inputs"] = declaration
                                receipt["reference_pipeline"] = (assess_connected_protocol(job, boundary=boundary,
                                    motion=motion, declaration=declaration, budget=active,
                                    order="hand-foot", moving_hand=Limb.RIGHT_HAND) if contact_pair else
                                    assess_contact_pipeline(job, budget=active, source_boundary=boundary, root_motion=motion))
                            else:
                                receipt["reference_pipeline"] = assess_contact_pipeline(job, budget=active)
                            receipt["gaps"].extend(receipt["reference_pipeline"].get("gaps", []))
                            active.check()
                        else:
                            receipt["path"] = _assess_path(bundle, job, Limb(name), target, bundle.seed, bundle.seed,
                                                           dict(bundle.scene.start_configuration), active)
                            if not receipt["path"]["feasible"]:
                                receipt["gaps"].append("Declared native-grid path/geometry/all-knot support is not fully admitted")
                    else:
                        receipt["nominal_preview"] = _nominal_preview(bundle, job, active)
                        receipt["gaps"].extend(receipt["nominal_preview"]["gaps"])
                active.check()
                receipt["complete"] = True
            if hasattr(active, "metrics"):
                receipt["resources"] = active.metrics()
            if getattr(active, "exceeded", None):
                receipt["complete"] = False
                receipt["gaps"].append(active.exceeded)
        except (Exception, NonphysicalViolation) as error:
            receipt["gaps"].append(f"{type(error).__name__}: {error}")
            if "active" in locals() and hasattr(active, "metrics"):
                receipt["resources"] = active.metrics()
    receipt["sources_unchanged"] = all(file_sha(ROOT / name) == digest for name, digest in receipt["source_sha256"].items())
    if not receipt["sources_unchanged"]:
        receipt["complete"] = False
        receipt["gaps"].append("Producer/physical source changed during static analysis; no readiness release")
    if continuation:
        pipeline = receipt.get("reference_pipeline", {})
        archived = receipt.get("archived_alignment", {})
        receipt["nominal_reference_feasible"] = pipeline.get("reference_pipeline_feasible") is True
        source_interval = receipt.get("source_interval_clearance", {}).get("feasible") is True
        startup_admissible = receipt.get("startup_assessment", {}).get("admissible") is True
        archived_valid = all(archived.get(key) is True for key in
            ("feasible", "initial_history_exact", "endpoint_stop_checked"))
        gaps = []
        if not baseline_only:
            if job.get("fixture", "").startswith("bench_"):
                if pipeline.get("complete") is not True:
                    gaps.append("Full production contact pipeline assessment incomplete or absent")
                if not receipt["nominal_reference_feasible"]:
                    gaps.append("Full production contact reference pipeline not feasible")
                if pipeline.get("native_review_readiness") is not True:
                    gaps.append("Full production contact pipeline has not admitted native review")
                if not archived_valid:
                    gaps.append("Standalone archived source alignment/history/terminal stop not admitted: "
                        + str(archived.get("reason", "assessment absent or history/terminal stop unchecked")))
            if not source_interval:
                gaps.append("Exact-seed source interval clearance rejected or absent under original continuous ACTUAL speed caps: "
                    + str(receipt.get("source_interval_clearance", {}).get("reason", "assessment absent")))
            if not startup_admissible:
                gaps.append("Instantaneous source startup assessment not admitted or absent for continuation protocol")
        if "reference_pipeline" in receipt and pipeline.get("complete") is not True:
            receipt["complete"] = False
        receipt["gaps"].extend(gaps)
        receipt["coordinated_readiness"] = dict(
            classification="CONTACT_CONTINUATION_BLOCKED" if receipt["gaps"] or baseline_only else "CONDITIONAL_REFERENCE_PIPELINE_CLEAR",
            gaps=list(receipt["gaps"]), reference_pipeline_feasible=receipt["nominal_reference_feasible"],
            source_interval_feasible=source_interval, startup_admissible=startup_admissible,
            archived_alignment_feasible=archived_valid, achieved_tracking_bound_certified=False,
            handoff_continuation_certified=False, landing_continuation_certified=False,
            job_sha256=receipt["job_sha256"], source_startup=value(job.get("source_startup")),
            foot_path=value(job["foot_path"]), reference_continuation=receipt.get("reference_continuation"),
            native_success_prerequisite=False,
            scope="exact single-foot bench production protocol only; command-interval separation is CONDITIONAL on original continuous ACTUAL speed caps; "
                "own-source departure corridor remains UNCERTIFIED and native-guarded; support is sampled at 20 ms plus phase/event/end boundaries, "
                 "NOT all-knot support; actual contact, applied forces, tracking and future fatigue remain unverified, not circular native-success prerequisites")
        if contact_pair:
            receipt["coordinated_readiness"]["scope"] = (
                "stationary hand-foot REFERENCE prerequisite, including exact handoff; NOT a climbing demonstration; "
                "conditional interval geometry and hypothetical support allocations, not native contacts, forces or readiness")
            receipt["native_dispatch_ready_scope"] = "Review of the stationary contact prerequisite only; native parent roles and explicit authorization still required"
    elif "source_startup" in job or coordinated:
        receipt["nominal_reference_feasible"] = receipt.get("path", receipt.get("nominal_preview", {})).get("feasible") is True
    if coordinated and not continuation:
        # The current FootPathSpec declares runtime rejection limits, but contains
        # no admitted source-handoff/achieved-tracking contract. Nominal green is
        # not that contract; nor should first verification require its own success.
        gaps = [
            "Missing achieved tracking bound: governor/tracking rejection limits are not a stance-conditioned physical error envelope",
            "Missing continuous initial handoff contract under the declared source_startup: incoming q_ref/qd_ref, captured stance anchors, "
                "handoff envelope and timed alignment must preserve the first motor speed/acceleration gate without a history reset",
            "Missing landing continuation contract under the declared source_startup: fixed-world stance/target clearance, "
                "strict acquisition and continuous reference history are not certified by nominal flight endpoints",
        ]
        envelopes = [receipt.get("source_clearance_envelopes"), receipt.get("startup_source_clearance_envelopes"), *[
            row.get("source_clearance_envelopes") for row in receipt.get("nominal_preview", {}).get("moves", [])]]
        if any(envelope is not None and (envelope["pose"].get("feasible") is not True
                or envelope["incoming_reference_segment"] is not None
                and envelope["incoming_reference_segment"].get("feasible") is not True) for envelope in envelopes):
            gaps.append("Current root correction allowance insufficient clearance without additional stance conditioned tracking bound; "
                "broad stress-bound failure is NOT global task infeasibility")
        if not any(envelope is not None for envelope in envelopes):
            gaps.append("Source clearance envelopes not assessed")
        receipt["coordinated_readiness"] = dict(classification="PENDING_ENGINEERING_CONTRACT", gaps=gaps,
            achieved_tracking_bound_certified=False, handoff_continuation_certified=False,
            landing_continuation_certified=False, nominal_reference_feasible=receipt["nominal_reference_feasible"],
            job_sha256=receipt["job_sha256"], source_startup=value(job.get("source_startup")),
            foot_path=value(job["foot_path"]), native_success_prerequisite=False,
            scope="current source-handoff/robust-clearance contract not yet admitted; not permanent infeasibility, "
                  "not a demand for native proof of itself, and not a closed-campaign parent witness")
        receipt["gaps"].extend(gaps)
    receipt["native_validation_readiness"] = bool(receipt["complete"] and not receipt["gaps"] and not baseline_only)
    if continuation:
        receipt["native_validation_readiness"] = bool(receipt["native_validation_readiness"]
            and pipeline.get("complete") is True and pipeline.get("reference_pipeline_feasible") is True
            and pipeline.get("native_review_readiness") is True and startup_admissible and source_interval and archived_valid)
        receipt["native_review_readiness"] = receipt["native_validation_readiness"]
    receipt["native_dispatch_ready"] = receipt["native_validation_readiness"]
    receipt["status"] = ("BASELINE_ONLY" if baseline_only and receipt["complete"] else
        "READY_FOR_NATIVE_REVIEW" if receipt["native_validation_readiness"] else "BLOCKED_PREFLIGHT")
    receipt["wall_s"] = time.monotonic() - started
    receipt = value(receipt)
    return write_json(output, receipt) if output is not None else receipt


@contextmanager
def _preflight_budget(budget, *, wall_s=1800.):
    with ResourceBudget(wall_s=wall_s) as active:
        check = active.check

        def combined():
            check()
            if budget is not None:
                budget.check()

        active.check = combined
        yield active


class SparseRecorder:
    """Owned literal states at 20 ms, boundaries and observed activation changes."""

    def __init__(self, session, *, interval_s=.02, max_rows=100000):
        if interval_s not in (.02, .05) or type(max_rows) is not int or max_rows < 2:
            raise ValueError("Require a bounded .02/.05 s recorder")
        self.session, self.interval_s, self.max_rows = session, interval_s, max_rows
        self.rows, self.boundaries = [], []
        self.index, self.step_calls, self.activation_changes = -1, 0, 0
        self.latest = self.previous = None
        self.phase = "source"
        self.physical = dict(format_version="functional_native_ticks_v1", available=True, errors=[],
            epochs=dict(kinematics="native_integration_endpoint", forces="applied_preintegration_solve_raw_arrays",
                external="literal pre/post native-call arrays; no force refresh",
                contacts="not queried by recorder; existing QualityMeter query coverage is reported separately"),
            source=self._empty_ticks(), actions=self._empty_ticks())
        try:
            import numpy as np
            model = session.model
            self._hinges = np.flatnonzero(np.asarray(model.jnt_type) == 3)
            self._limited = self._hinges[np.asarray(model.jnt_limited)[self._hinges].astype(bool)]
            self._qi = np.asarray(model.jnt_qposadr)[self._limited].copy()
            self._vi = np.asarray(model.jnt_dofadr)[self._hinges].copy()
            self._limits = np.asarray(model.jnt_range)[self._limited].copy()
            roots = np.flatnonzero(np.asarray(model.jnt_type) == 0)
            if len(roots) != 1 or not len(self._limited):
                raise ValueError("Physical metrics require one free root and limited scalar hinges")
            self._root_q = int(model.jnt_qposadr[roots[0]])
            self._root_v = int(model.jnt_dofadr[roots[0]])
            motor_joints = np.asarray(model.actuator_trnid)[:, 0]
            self._motor_vi = np.asarray(model.jnt_dofadr)[motor_joints].copy()
            self._motor_limits = np.asarray(model.actuator_gear)[:, 0] * np.minimum(
                -np.asarray(model.actuator_ctrlrange)[:, 0], np.asarray(model.actuator_ctrlrange)[:, 1])
            self.physical["model"] = dict(joint_names=[model.joint(int(j)).name for j in self._limited],
                qpos_indices=value(self._qi), limits_rad=value(self._limits),
                motor_limits_Nm=value(self._motor_limits), root_qposadr=self._root_q, root_dofadr=self._root_v,
                root_actuator_count=int(np.count_nonzero(motor_joints == roots[0])), timestep_s=float(model.opt.timestep))
            if np.any(self._motor_limits <= 0):
                raise ValueError("Original motor ceilings must be positive")
            self._last_native_time = None
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            self.physical.update(available=False, errors=[f"Metric layout unavailable: {error}"])

    @staticmethod
    def _empty_ticks():
        return dict(native_intervals=0, finite_samples=0, unavailable_intervals=0, clock_errors=0,
            start_time_s=None, end_time_s=None, qpos_min=None, qpos_max=None, rom_violation_max_rad=None,
            root_position_min_m=None, root_position_max_m=None, first_root_pose=None, last_root_pose=None,
            root_translation_drift_max_m=None, root_rotation_drift_max_rad=None,
            root_linear_speed_max_m_s=None, root_angular_speed_max_rad_s=None, hinge_speed_max_rad_s=None,
            actuator_torque_max_abs_Nm=None, motor_violation_max_Nm=None,
            applied_constraint_force_max_abs=None, external_force_max_abs=None, root_actuation_max_abs=None,
            warning_count_max=None, compiled_limits_changed=False,
            score_window=dict(samples=0, root_linear_speed_max_m_s=None, root_angular_speed_max_rad_s=None,
                              hinge_speed_max_rad_s=None))

    def _sample_physical(self, before, before_root, external_before):
        import numpy as np
        bucket = self.physical[self.phase]
        data, model = self.session.data, self.session.model
        bucket["native_intervals"] += 1
        try:
            if not self.physical["available"]:
                raise ValueError("Earlier physical metric/layout failure")
            dt, now = float(model.opt.timestep), float(data.time)
            if (dt != self.physical["model"]["timestep_s"] or abs(now - before - dt) > 1e-12
                    or self._last_native_time is not None and abs(before - self._last_native_time) > 1e-12):
                bucket["clock_errors"] += 1
                raise ValueError("Native physical metric clock gap/batch/reset")
            arrays = [data.qpos, data.qvel, data.qfrc_actuator, data.qfrc_constraint, data.qfrc_applied, data.xfrc_applied]
            if not all(np.isfinite(a).all() for a in arrays) or not math.isfinite(external_before):
                raise ValueError("Nonfinite raw engine metric arrays")
            self._last_native_time = now
            if bucket["start_time_s"] is None:
                bucket["start_time_s"] = before
                bucket["first_root_pose"] = value(before_root)
            bucket["end_time_s"] = now
            qpos = np.asarray(data.qpos)[self._qi]
            root = np.asarray(data.qpos)[self._root_q:self._root_q + 7]
            anchor = np.asarray(bucket["first_root_pose"])
            linear = float(np.linalg.norm(data.qvel[self._root_v:self._root_v + 3]))
            angular = float(np.linalg.norm(data.qvel[self._root_v + 3:self._root_v + 6]))
            hinge = float(np.max(np.abs(data.qvel[self._vi]), initial=0.))
            cosine = abs(float(root[3:] @ anchor[3:])) / (np.linalg.norm(root[3:]) * np.linalg.norm(anchor[3:]))
            if not math.isfinite(cosine):
                raise ValueError("Nonfinite physical root rotation")
            def peak(name, number):
                bucket[name] = number if bucket[name] is None else max(bucket[name], number)
            bucket["qpos_min"] = value(qpos if bucket["qpos_min"] is None else np.minimum(bucket["qpos_min"], qpos))
            bucket["qpos_max"] = value(qpos if bucket["qpos_max"] is None else np.maximum(bucket["qpos_max"], qpos))
            for key, operation in (("root_position_min_m", np.minimum), ("root_position_max_m", np.maximum)):
                bucket[key] = value(root[:3] if bucket[key] is None else operation(bucket[key], root[:3]))
            bucket["last_root_pose"] = value(root)
            peak("rom_violation_max_rad", float(np.max(np.maximum(self._limits[:, 0] - qpos, qpos - self._limits[:, 1]), initial=0.)))
            peak("root_translation_drift_max_m", float(np.linalg.norm(root[:3] - anchor[:3])))
            peak("root_rotation_drift_max_rad", 2. * math.acos(min(1., max(0., cosine))))
            peak("root_linear_speed_max_m_s", linear)
            peak("root_angular_speed_max_rad_s", angular)
            peak("hinge_speed_max_rad_s", hinge)
            torque = np.abs(np.asarray(data.qfrc_actuator)[self._motor_vi])
            peak("actuator_torque_max_abs_Nm", float(np.max(torque, initial=0.)))
            peak("motor_violation_max_Nm", float(np.max(torque - self._motor_limits, initial=0.)))
            peak("applied_constraint_force_max_abs", float(np.max(np.abs(data.qfrc_constraint), initial=0.)))
            peak("external_force_max_abs", max(external_before, float(np.max(np.abs(data.qfrc_applied), initial=0.)),
                                              float(np.max(np.abs(data.xfrc_applied), initial=0.))))
            peak("root_actuation_max_abs", float(np.max(np.abs(data.qfrc_actuator[self._root_v:self._root_v + 6]), initial=0.)))
            peak("warning_count_max", sum(int(w.number) for w in data.warning))
            bucket["compiled_limits_changed"] |= not np.array_equal(np.asarray(model.jnt_range)[self._limited], self._limits)
            bucket["finite_samples"] += 1
            if self.phase == "source" and now - bucket["start_time_s"] >= 1.5 - 1e-9:
                score = bucket["score_window"]
                score["samples"] += 1
                for name, number in (("root_linear_speed_max_m_s", linear), ("root_angular_speed_max_rad_s", angular),
                                     ("hinge_speed_max_rad_s", hinge)):
                    score[name] = number if score[name] is None else max(score[name], number)
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            bucket["unavailable_intervals"] += 1
            self.physical["available"] = False
            if len(self.physical["errors"]) < 16:
                self.physical["errors"].append(str(error))

    def physical_summary(self):
        return value(self.physical)

    def snapshot(self):
        data = self.session.data
        return dict(time_s=float(data.time), move_index=self.index,
                    **{name: getattr(data, name).copy() for name in FIELDS})

    def capture(self):
        row = self.snapshot()
        if self.latest is not None and value(self.latest["eq_active"]) != value(row["eq_active"]):
            self.activation_changes += 1
        if self.rows and self.rows[-1]["time_s"] == row["time_s"]:
            self.rows[-1] = row
        else:
            if len(self.rows) >= self.max_rows:
                raise RuntimeError("Sparse recorder row cap exceeded; no silent evidence truncation")
            self.rows.append(row)
        self.latest = row

    def boundary(self, index, **metadata):
        # Keep the adjacent native row when changing move labels at one clock.
        if self.rows and self.rows[-1]["time_s"] == float(self.session.data.time):
            self.rows.pop()
        if self.previous is not None and self.rows and self.rows[-1]["time_s"] < self.previous["time_s"]:
            self.rows.append(self.previous)
        self.index = index
        self.phase = "actions"
        self.capture()
        self.boundaries.append(dict(time_s=float(self.session.data.time), move_index=index, **metadata))

    def tap(self, original):
        def step(model, data, *args, **kwargs):
            owned = model is self.session.model and data is self.session.data
            if owned and self.latest is not None and value(data.eq_active) != value(self.latest["eq_active"]):
                self.capture()
            before = float(data.time)
            before_root, external_before = None, None
            if owned and self.physical["available"]:
                import numpy as np
                before_root = data.qpos[self._root_q:self._root_q + 7].copy()
                external_before = max(float(np.max(np.abs(data.qfrc_applied), initial=0.)),
                                      float(np.max(np.abs(data.xfrc_applied), initial=0.)))
            try:
                return original(model, data, *args, **kwargs)
            finally:
                if owned:
                    self.step_calls += 1
                    self._sample_physical(before, before_root, external_before)
                    self.previous, self.latest = self.latest, self.snapshot()
                    if not self.rows or self.latest["time_s"] - self.rows[-1]["time_s"] >= self.interval_s - 1e-10:
                        self.capture()
                    if float(data.time) < before:
                        raise RuntimeError("Recorder observed a backwards native clock")
        return step

    def save(self, directory, status, job):
        import numpy as np
        directory = checked_output(directory)
        self.capture()
        xml = self.session.fixture_inputs["mjcf_xml"].encode()
        if hashlib.sha256(xml).hexdigest() != self.session.fixture_inputs["model_xml_sha256"]:
            raise ValueError("Exact fixture XML hash changed")
        with (directory / "model.xml").open("xb") as stream:
            stream.write(xml)
        with (directory / "trajectory.npz").open("xb") as stream:
            np.savez_compressed(stream, **{key: np.asarray([r[key] for r in self.rows])
                for key in ("time_s", *FIELDS, "move_index")})
            stream.flush()
            os.fsync(stream.fileno())
        write_json(directory / "record.json", dict(format_version="native_sparse_skill_v1", status=status,
            model_xml_sha256=file_sha(directory / "model.xml"), trajectory_sha256=file_sha(directory / "trajectory.npz"),
            dt_s=job["timestep"], source_time_s=self.rows[0]["time_s"], move_boundaries=self.boundaries,
            sampling_s=self.interval_s, controller_mode=job["foot_reference_mode"], profile_name=job["profile"]["name"],
            phase="literal native interval", full_dynamics_checkpoint=False, interpolation=False,
            activation_epoch="same-clock row replaced by last literal observed activation; plot only, not physics resume",
            wrapper_stats=dict(step_calls=self.step_calls, activation_changes=self.activation_changes)))


def _finite(number):
    return type(number) in (int, float) and math.isfinite(number)


def _literal_valid(row):
    return isinstance(row, dict) and _finite(row.get("time_s")) and all(
        isinstance(row.get(k), list) and bool(row[k]) and all(type(n) in (int, float, bool) and math.isfinite(n) for n in row[k]) for k in FIELDS)


def _same_literal(a, b):
    return _literal_valid(a) and _literal_valid(b) and all(a[k] == b[k] for k in ("time_s", *FIELDS))


def _ready(readiness, clock):
    return (isinstance(readiness, dict) and readiness.get("ready") is True
        and _finite(readiness.get("duration")) and readiness["duration"] >= .5 - 1e-12
        and readiness.get("time") == clock)


def _foot_valid(foot, hold):
    if not isinstance(foot, dict):
        return False
    contacts = foot.get("contacts", [])
    own = [c for c in contacts if c.get("surface_geom") == "geom_" + hold and c.get("admissible") is True]
    return bool(foot.get("measurement_valid") is True and foot.get("supporting") is True
        and foot.get("slipping") is False and _finite(foot.get("normal_force")) and foot["normal_force"] > 5.
        and _finite(foot.get("tangential_speed")) and foot["tangential_speed"] <= .01 and own
        and sum(c.get("normal_force", 0.) for c in own) > 5.
        and all(_finite(c.get("normal_force")) and (c["normal_force"] <= 1e-6 or c.get("admissible") is True) for c in contacts))


def _contacts_valid(measurement, expected):
    if not isinstance(measurement, dict) or measurement.get("contacts") != expected or set(expected) != set(LIMBS):
        return False
    snapshot = measurement.get("contact_snapshot") or {}
    if snapshot.get("mode") != "physical":
        return False
    hands, feet = snapshot.get("hands", {}), snapshot.get("feet", {})
    for limb, hold in expected.items():
        if limb.endswith("FOOT"):
            if not _foot_valid(feet.get(limb), hold):
                return False
        else:
            hand = hands.get(limb, {})
            if not (all(hand.get(k) is True for k in ("active", "valid", "measurement_valid"))
                    and hand.get("region_id") == hold and _finite(hand.get("load"))
                    and _finite(hand.get("capacity")) and 0 <= hand["load"] <= hand["capacity"]):
                return False
    return True


def _source_reference_valid(terminal, dynamics=False):
    if dynamics:
        return (terminal.get("controller_backend") == "native_response_whole_body_qp"
                and terminal.get("source_reference_admitted") is False
                and terminal.get("source_motor_guide_valid") is True)
    return terminal.get("source_reference_admitted") is True and terminal.get("controller_backend") != "native_response_whole_body_qp"


def _foot_lifecycle(move, limb, source, target, *, dynamics=False):
    """Positive owner events and terminal force, never absence-as-success."""
    events = move.get("events", [])
    names = ("SEPARATION", "TOUCHDOWN", "NATIVE_SUPPORT", "ACQUIRED", "LOAD_COMPLETE", "FINAL_READY")
    chain = []
    for name in names:
        found = [e for e in events if e.get("event") == name]
        if len(found) != 1 or not _finite(found[0].get("time_s")):
            return False
        chain.append(found[0])
    if any(a["time_s"] > b["time_s"] for a, b in zip(chain, chain[1:])):
        return False
    release, touch, support, acquired, load, ready = chain
    load_duration_valid = _finite(load.get("duration_s")) and load["duration_s"] >= 2. - 1e-12
    if not load_duration_valid:
        # Long native clocks accumulate roundoff. Prove the unchanged two-second
        # requirement with completed owner intervals, not a widened duration gate.
        starts = [e for e in events if e.get("phase") == "LOAD"]
        dt = move.get("dt_s")
        if (len(starts) == 1 and dt in (.001, .002) and type(starts[0].get("step")) is int
                and type(load.get("step")) is int and _finite(load.get("duration_s"))):
            intervals = load["step"] - starts[0]["step"]
            load_duration_valid = intervals >= round(2. / dt) and abs(load["duration_s"] - intervals * dt) <= 1e-8
    if not (release.get("limb") == limb and release.get("source") == source
            and _finite(release.get("signed_source_geom_distance_m"))
            and release.get("contact_count") == 0 and release.get("supporting") is False
            and _finite(release.get("normal_force_N")) and release["normal_force_N"] == 0.
            and all(_finite(e.get("normal_force_N")) and e["normal_force_N"] > 5. for e in (support, acquired))
            and all(_foot_valid(e.get("foot"), target) for e in (support, acquired))
            and _finite(touch.get("normal_force_N")) and touch["normal_force_N"] > 0
            and _finite(acquired.get("sustained_s")) and acquired["sustained_s"] >= .1 - 1e-12
            and load_duration_valid):
        return False
    terminal = move.get("terminal_observation") or {}
    source_contact = terminal.get("source_contact") or {}
    admission = move.get("support_admission") or {}
    initial_contacts = (move.get("incoming_reference") or {}).get("contact_intent", {})
    if (admission.get("admitted") is not True or not _source_reference_valid(terminal, dynamics)
            or not _contacts_valid(dict(contacts=initial_contacts, contact_snapshot=dict(
                mode="physical", feet=admission.get("native_feet", {}), hands=admission.get("native_hands", {}))), initial_contacts)):
        return False
    if (source_contact.get("contact_count") != 0 or source_contact.get("supporting") is not False
            or not _finite(source_contact.get("normal_force_N")) or source_contact["normal_force_N"] != 0.
            or not _foot_valid(terminal.get("feet", {}).get(limb), target)
            or "guard_failure" not in move or move["guard_failure"] is not None):
        return False
    changes = [r for r in move.get("source_contact_changes", []) if r.get("time_s", -1) >= release["time_s"]]
    return bool(changes and all(r.get("contact_count") == 0 and r.get("supporting") is False
                and _finite(r.get("normal_force_N")) and r["normal_force_N"] == 0. for r in changes)
                and ready["time_s"] <= terminal.get("time_s", -1))


def _check_fixture_inputs(actual, admitted, job):
    actual, admitted = value(actual), value(admitted)
    required = {"scene", "profile", "task", "seed_qpos", "dt_s", "mjcf_xml", "model_xml_sha256", "model_binary_sha256"}
    if (not isinstance(actual, dict) or not required <= actual.keys() or actual != admitted
            or actual["dt_s"] != job.get("timestep") or actual["task"] != job.get("task")
            or not isinstance(actual["seed_qpos"], list) or not actual["seed_qpos"]
            or not all(_finite(x) for x in actual["seed_qpos"])
            or not isinstance(actual["scene"], dict) or not isinstance(actual["profile"], dict)
            or not isinstance(actual["mjcf_xml"], str)
            or hashlib.sha256(actual["mjcf_xml"].encode()).hexdigest() != actual["model_xml_sha256"]):
        raise ValueError("Full normalized fixture input binding differs (model/seed/scene/profile/task/dt)")
    value_sha(actual)
    return actual


def _check_fresh_fixture(bundle, admitted, job):
    inputs = _check_fixture_inputs(bundle.inputs, admitted, job)
    actual = dict(seed_qpos=value(bundle.seed), scene=value(bundle.scene.to_dict()),
                  profile=value(bundle.profile.to_dict()), dt_s=float(bundle.model.opt.timestep))
    if any(actual[key] != inputs[key] for key in actual) or float(bundle.data.time) != 0.:
        raise ValueError("Fresh factory-owned model/data/seed/scene/profile differs from its admitted inputs")
    return inputs


def _owner_ready(readiness, clock):
    return _ready(readiness, clock) and all(_finite(readiness.get(k)) and 0 <= readiness[k] <= limit for k, limit in (
        ("root_linear_speed", .02), ("root_angular_speed", .05), ("max_hinge_speed", .1), ("rms_hinge_speed", .1)))


def qualify_episode(result):
    """Recompute qualification from raw endpoints/counts/events, not summary flags."""
    result = value(result)
    issues, physical, control, constraints = [], [], [], []
    job = result.get("job", {})
    moves = result.get("moves", [])
    dt = job.get("timestep")
    source = result.get("initial_static") or {}
    inputs = {}
    try:
        inputs = _check_fixture_inputs(result.get("fixture_inputs"), result.get("admitted_fixture_inputs"), job)
        if result.get("fixture_inputs_sha256") != value_sha(inputs):
            raise ValueError("Fixture input digest differs")
        producer = result.get("controller_source_sha256")
        if not isinstance(producer, str) or len(producer) != 64 or any(c not in "0123456789abcdef" for c in producer):
            raise ValueError("Controller source binding unavailable")
    except (ValueError, TypeError) as error:
        issues.append(str(error))
    start, end = result.get("literal_source"), result.get("literal_end")
    counts = [result.get(k) for k in ("source_steps", "action_steps", "native_steps", "fatigue_updates")]
    if (dt not in (.001, .002) or any(type(n) is not int or n < 0 for n in counts)
            or not _literal_valid(start) or not _literal_valid(end)):
        issues.append("Missing/malformed literal endpoints or native counts")
    else:
        s, a, n, u = counts
        if n != s + a or n != u or a != sum(m.get("steps", -1) for m in moves):
            issues.append("Native/source/action/fatigue counts differ")
        if not math.isclose(end["time_s"] - start["time_s"], n * dt, rel_tol=0, abs_tol=1e-8):
            issues.append("Literal native clock/count differs")
        if source.get("steps") != s:
            issues.append("Source primitive count differs")
        quality = result.get("quality") or {}
        if quality.get("available") is not True:
            issues.append("Quality evidence unavailable")
        for phase, count in (("source", s), ("actions", a)):
            bucket = quality.get(phase, {})
            if bucket.get("native_intervals") != count or bucket.get("fatigue_updates") != count:
                issues.append(f"{phase} quality counts differ")
    if result.get("error"):
        issues.append("Episode exception: " + str(result["error"]))
    ticks = result.get("physical_metrics") or {}
    known_zero_rejection = (counts == [0, 0, 0, 0] and source.get("steps") == 0 and source.get("success") is False)
    if known_zero_rejection and any(ticks.get(phase, {}).get("native_intervals", 0) != 0 for phase in ("source", "actions")):
        issues.append("Zero-interval source rejection contradicts the physical tick stream")
    if not known_zero_rejection:
        try:
            if (ticks.get("format_version") != "functional_native_ticks_v1" or ticks.get("available") is not True
                    or ticks.get("errors") or ticks.get("epochs", {}).get("kinematics") != "native_integration_endpoint"
                    or ticks.get("epochs", {}).get("forces") != "applied_preintegration_solve_raw_arrays"):
                raise ValueError("Every-tick physical metric stream missing/unavailable or wrong epoch")
            model_metrics = ticks["model"]
            limits = model_metrics["limits_rad"]
            if (model_metrics.get("timestep_s") != dt or not limits
                    or len(limits) != len(model_metrics["joint_names"]) or len(limits) != len(model_metrics["qpos_indices"])
                    or any(len(pair) != 2 or not all(_finite(v) for v in pair) or pair[0] >= pair[1] for pair in limits)):
                raise ValueError("Original compiled ROM/clock metadata missing")
            if model_metrics.get("root_actuator_count") != 0:
                constraints.append("Compiled root actuator is forbidden")
            for phase, count in (("source", counts[0]), ("actions", counts[1])):
                bucket = ticks[phase]
                if (bucket.get("native_intervals") != count or bucket.get("finite_samples") != count
                        or bucket.get("unavailable_intervals") != 0 or bucket.get("clock_errors") != 0):
                    raise ValueError(phase + " every-tick physical sample coverage differs")
                if not count:
                    continue
                begin = start["time_s"] if phase == "source" else result["literal_after_source"]["time_s"]
                finish = result["literal_after_source"]["time_s"] if phase == "source" else end["time_s"]
                if bucket.get("start_time_s") != begin or bucket.get("end_time_s") != finish:
                    raise ValueError(phase + " physical stream clock boundaries differ")
                minima, maxima = bucket["qpos_min"], bucket["qpos_max"]
                if (len(minima) != len(limits) or len(maxima) != len(limits)
                        or any(not _finite(a) or not _finite(b) or a > b for a, b in zip(minima, maxima))):
                    raise ValueError(phase + " measured ROM extrema missing")
                violation = max(0., *[max(lo - a, b - hi) for (lo, hi), a, b in zip(limits, minima, maxima)])
                if bucket.get("rom_violation_max_rad") != violation:
                    raise ValueError(phase + " measured ROM extrema/violation disagree")
                checks = (("rom_violation_max_rad", 0.), ("root_linear_speed_max_m_s", .10),
                    ("root_angular_speed_max_rad_s", .50), ("hinge_speed_max_rad_s", 1.),
                    ("external_force_max_abs", 0.), ("root_actuation_max_abs", 0.),
                    ("motor_violation_max_Nm", 0.), ("warning_count_max", 0.))
                for key, maximum in checks:
                    number = bucket.get(key)
                    if not _finite(number) or number < 0:
                        raise ValueError(phase + " missing physical metric: " + key)
                    if number > maximum:
                        constraints.append(f"{phase}: {key}={number} exceeds {maximum}")
                for key in ("actuator_torque_max_abs_Nm", "applied_constraint_force_max_abs",
                            "root_translation_drift_max_m", "root_rotation_drift_max_rad"):
                    if not _finite(bucket.get(key)) or bucket[key] < 0:
                        raise ValueError(phase + " missing measured force/root extrema: " + key)
                if bucket.get("compiled_limits_changed") is not False:
                    constraints.append(phase + ": original compiled limits changed")
                for key, length in (("first_root_pose", 7), ("last_root_pose", 7),
                                    ("root_position_min_m", 3), ("root_position_max_m", 3)):
                    if len(bucket.get(key, [])) != length or not all(_finite(v) for v in bucket[key]):
                        raise ValueError(phase + " physical root pose coverage missing")
                final_row = result["literal_after_source"] if phase == "source" else end
                root_q = model_metrics["root_qposadr"]
                if (type(root_q) is not int or root_q < 0
                        or final_row["qpos"][root_q:root_q + 7] != bucket["last_root_pose"]):
                    raise ValueError(phase + " physical root endpoint differs from literal state")
            for phase in ("source", "actions"):
                coverage = result.get("force_query_coverage", {}).get(phase)
                if not isinstance(coverage, dict):
                    raise ValueError("Existing force-query coverage must be explicit, including unavailable epochs")
                for epoch in ("applied", "endpoint"):
                    row = coverage.get(epoch, {})
                    sampled = row.get("sampled_intervals")
                    if (type(sampled) is not int or not 0 <= sampled <= result["source_steps" if phase == "source" else "action_steps"]
                            or row.get("available") is not (sampled > 0)):
                        raise ValueError("Inconsistent force-query availability/coverage")
        except (KeyError, TypeError, ValueError, IndexError) as error:
            issues.append("Physical evidence incomplete: " + str(error))
    native_source = source.get("status") == "SUCCESS" and source.get("success") is True
    if native_source and (dt not in (.001, .002) or source.get("steps") != round(2. / dt)):
        issues.append("Source was not initialized exactly once for two seconds")
    if native_source:
        score = ticks.get("source", {}).get("score_window", {})
        owner_history = result.get("quality", {}).get("source", {}).get("owner_readiness", {})
        if (source.get("scored_window_s") != .5 or not _owner_ready(source.get("readiness"), (result.get("literal_after_source") or {}).get("time_s"))
                or type(score.get("samples")) is not int or dt not in (.001, .002) or score["samples"] < round(.5 / dt)
                or owner_history.get("sampled_intervals") != counts[0]
                or type(owner_history.get("ready_intervals")) is not int or owner_history["ready_intervals"] < score["samples"]
                or not _finite(owner_history.get("max_duration_s")) or owner_history["max_duration_s"] < .5):
            issues.append("Source sustained .5 s owner/physical score coverage is incomplete")
        for key, owner_key, maximum in (("root_linear_speed_max_m_s", "root_linear_m_s", .02),
                ("root_angular_speed_max_rad_s", "root_angular_rad_s", .05), ("hinge_speed_max_rad_s", "joint_max_rad_s", .1)):
            number, owner = score.get(key), source.get("scored", {}).get(owner_key)
            if not _finite(number) or not _finite(owner):
                issues.append("Source score extrema unavailable: " + key)
            elif number > maximum or owner > maximum:
                constraints.append("Source .5 s convergence speed exceeded: " + key)
        initial_contacts = (result.get("initial_measurement") or {}).get("contacts")
        if not isinstance(initial_contacts, dict) or "contact_snapshot" not in (result.get("initial_measurement") or {}):
            issues.append("Source endpoint contact evidence missing")
        elif not _contacts_valid(result["initial_measurement"], inputs.get("scene", {}).get("start_configuration", initial_contacts)):
            constraints.append("Source endpoint actual contacts are invalid or do not match the frozen source")
    boundaries = result.get("sequence_boundaries", [])
    previous = result.get("literal_after_source")
    prior_reference = None
    if native_source and (not _literal_valid(previous) or not _finite((result.get("initial_measurement") or {}).get("time_s"))
            or (result.get("initial_measurement") or {}).get("time_s") != (previous or {}).get("time_s")):
        issues.append("Source measurement/literal endpoint missing")
    for index, move in enumerate(moves):
        if index >= len(job.get("moves", [])) or index >= len(boundaries):
            issues.append("Unexpected move or missing boundary")
            break
        limb, target = job["moves"][index]
        boundary = boundaries[index]
        incoming = move.get("incoming_reference")
        terminal = move.get("terminal_observation") or {}
        terminal_matches = (_same_literal(boundary.get("after"), terminal) if terminal else
            move.get("steps") == 0 and move.get("status") != "SUCCESS" and _same_literal(boundary.get("before"), boundary.get("after")))
        if (not _same_literal(previous, boundary.get("before")) or not terminal_matches
                or (index and prior_reference != incoming)
                or any(boundary.get(k) is not True for k in ("owner_identity_equal", "reference_identity_equal", "integration_state_equal"))
                or move.get("reference_query_audit", {}).get("unchanged") is not True):
            issues.append(f"move {index}: native state/reference/owner continuity unproved")
        before_integration, after_integration = boundary.get("before_integration_state"), boundary.get("after_integration_state")
        expected_integration = ((result.get("initial_measurement") or {}).get("integration_state") if index == 0
                                else moves[index - 1].get("final_integration_state"))
        if (not isinstance(before_integration, list) or not before_integration or not isinstance(after_integration, list)
                or not after_integration or before_integration != expected_integration
                or before_integration != move.get("initial_integration_state")
                or after_integration != move.get("final_integration_state")):
            issues.append(f"move {index}: literal integration-state chain differs")
        before, after = boundary.get("before", {}), boundary.get("after", {})
        if (type(move.get("steps")) is not int or move["steps"] < 0 or not _finite(before.get("time_s"))
                or not _finite(after.get("time_s")) or dt not in (.001, .002)
                or not math.isclose(after["time_s"] - before["time_s"], move["steps"] * dt, rel_tol=0, abs_tol=1e-8)):
            issues.append(f"move {index}: primitive clock/count differs")
        raw = move.get("status", "UNKNOWN")
        if raw in ("CONTACT_LOSS", "GRIP_FAILURE", "LANDING_FAILURE"):
            physical.append(f"move {index}: {raw}")
        elif raw != "SUCCESS":
            control.append(f"move {index}: {raw}")
        if move.get("success") is True and raw != "SUCCESS":
            control.append(f"move {index}: success flag cannot promote raw status")
        if raw == "SUCCESS":
            intent = dict((incoming or {}).get("contact_intent", {}))
            intent[limb] = target
            final_reference = move.get("final_reference") or {}
            if (not _owner_ready(move.get("readiness"), after.get("time_s"))
                    or not _owner_ready(terminal.get("readiness"), after.get("time_s"))
                    or final_reference.get("contact_intent") != intent or terminal.get("contacts") != intent
                    or move.get("final_contacts") != intent):
                control.append(f"move {index}: missing current sustained readiness/reference")
            if ("guard_failure" not in move or move.get("guard_failure") is not None
                    or (move.get("support_admission") or {}).get("admitted") is not True
                    or not _source_reference_valid(terminal, "dynamics" in job)):
                issues.append(f"move {index}: maintained native guard/admission evidence missing")
            source_hold = (incoming or {}).get("contact_intent", {}).get(limb)
            if limb.endswith("FOOT") and (not source_hold or not _foot_lifecycle(move, limb, source_hold, target, dynamics="dynamics" in job)):
                control.append(f"move {index}: positive foot lifecycle/source no-recontact proof missing")
        if raw != "SUCCESS" and index != len(moves) - 1:
            issues.append("Execution continued after failed move")
        previous, prior_reference = boundary.get("after"), move.get("final_reference")
    if moves and not _same_literal(previous, end):
        issues.append("Last move does not match literal endpoint")
    if moves and moves[-1].get("final_integration_state") != (result.get("final_measurement") or {}).get("integration_state"):
        issues.append("Final measurement integration state differs from primitive")
    if result.get("final_measurement") and result["final_measurement"].get("time_s") != (end or {}).get("time_s"):
        issues.append("Final measurement clock differs from literal endpoint")
    if not moves and native_source and not _same_literal(previous, end):
        issues.append("Source endpoint changed without a move")
    goals = job.get("goal_contacts", {})
    goal_match = bool(goals and _contacts_valid(result.get("final_measurement"), goals))
    initial, final = result.get("initial_measurement") or {}, result.get("final_measurement") or {}
    pelvis_a, pelvis_b = initial.get("pelvis_world_m"), final.get("pelvis_world_m")
    rise = pelvis_b[2] - pelvis_a[2] if (isinstance(pelvis_a, list) and len(pelvis_a) == 3
        and isinstance(pelvis_b, list) and len(pelvis_b) == 3 and all(_finite(v) for v in (*pelvis_a, *pelvis_b))) else None
    required = job.get("min_pelvis_rise_m")
    rise_met = required is None or (_finite(required) and rise is not None and rise >= required)
    completed = len(moves) == len(job.get("moves", [])) and bool(moves) and all(
        m.get("status") == "SUCCESS" and m.get("success") is True for m in moves)
    success = bool(not issues and not physical and not control and not constraints and native_source and completed and goal_match and rise_met
        and _ready(moves[-1].get("readiness"), final.get("time_s")) and final.get("time_s") == (end or {}).get("time_s"))
    category = ("INCOMPLETE_EXCEPTION" if issues else "SUCCESS" if success else "NATIVE_PHYSICS_CONSTRAINTS" if constraints
                else "SOURCE_REJECTED" if not native_source else "PHYSICAL_CONTACT_FAILURE" if physical else "CONTROL_REFERENCE_SUPPORT_ERROR")
    return dict(success=success, complete=not issues, classification=category, issues=issues,
        physical_failures=physical, control_failures=control, raw_statuses=[source.get("status"), *[m.get("status") for m in moves]],
        native_physics_failures=constraints,
        goal_contacts_match=goal_match, completed_moves=sum(m.get("status") == "SUCCESS" and m.get("success") is True for m in moves),
        planned_moves=len(job.get("moves", [])), pelvis_rise_m=rise, min_pelvis_rise_met=rise_met)


def _root(directory):
    """Resolve a frozen worker's campaign/generation using the stdlib-only runner."""
    from scripts.validate_functional_climbing import manifest_path
    directory = checked_output(directory)
    request = read_json(directory / "worker-request.json")
    root = checked_output(request["campaign_root"])
    if not directory.is_relative_to(root):
        raise ValueError("Worker directory escaped its campaign root")
    return root, manifest_path(root)


def run_episode(job, output_dir, manifest, budget=None):
    """Future runner hook. Caller must authorize and write ahead a spent dispatch."""
    directory = checked_output(output_dir)
    root, manifest_path = _root(directory)
    dispatch = read_json(directory / "dispatch.json")
    if (read_json(manifest_path) != manifest or job not in manifest.get("config", {}).get("jobs", [])
            or dispatch.get("job_sha256") != value_sha(job) or dispatch.get("manifest_sha256") != file_sha(manifest_path)):
        raise ValueError("Episode requires an exact frozen, write-ahead dispatch binding")
    ledger = read_json(root / "execution.json")
    entry = ledger.get("attempts", {}).get(job["id"], {})
    if (ledger.get("manifest_sha256") != file_sha(root / "manifest.json") or entry.get("state") != "dispatched"
            or entry.get("job_sha256") != value_sha(job)):
        raise ValueError("Episode requires a current spent ledger dispatch")
    request_path = directory / "worker-request.json"
    request = read_json(request_path)
    attempt = read_json(directory / "attempt.json")
    if (dispatch.get("worker_request_sha256") != file_sha(request_path) or request.get("job") != job
            or request.get("job_sha256") != value_sha(job) or request.get("kind") != "episode"
            or attempt.get("job_sha256") != value_sha(job) or attempt.get("manifest_sha256") != file_sha(manifest_path)):
        raise ValueError("Episode requires the runner's exact worker request/attempt marker")
    if job.get("requires_success"):
        campaign = audit_campaign(root)
        verified = {r["id"] for r in campaign["records"] if r.get("success") is True}
        if not set(job["requires_success"]) <= verified:
            raise ValueError("Parent native successes are not independently qualified")
    if any((directory / p).exists() for p in ("functional-evidence.json", "record.json", "trajectory.npz", "model.xml")):
        raise FileExistsError("Dispatched episodes are spent; never retry or overwrite")
    import mujoco
    import numpy as np
    from boulder_v1.climbing_skills import NativeClimbingSession, _model_hash
    from boulder_v1.foot_planning import FootPathSpec
    from boulder_v1.foot_transfer import FootRequest
    from boulder_v1.schema import Limb
    from scripts.evaluation_support import QualityMeter
    from scripts.ppo_pilot_support import PilotEnv
    from scripts.validate_climbing_skills import _AuditSession

    bundle = build_exact_fixture(job)
    preflight_path = checked_output(entry["preflight_path"])
    if (file_sha(preflight_path) != entry.get("preflight_sha256")
            or dispatch.get("preflight_sha256") != entry.get("preflight_sha256")):
        raise ValueError("Frozen preflight file binding changed")
    preflight = read_json(preflight_path)["result"]
    if (preflight.get("complete") is not True or preflight.get("native_dispatch_ready") is not True
            or preflight.get("request_sha256") != value_sha(job)
            or preflight.get("controller_source_sha256") != manifest["controller_source_sha256"]
            or value(preflight.get("fixture_inputs")) != value(bundle.inputs)
            or any(preflight.get(k) != bundle.inputs[k] for k in ("model_xml_sha256", "model_binary_sha256"))):
        raise ValueError("Fresh exact fixture/request differs from admitted static preflight")
    _check_fresh_fixture(bundle, preflight.get("fixture_inputs"), job)
    if _model_hash(bundle.model) != preflight["fixture_inputs"]["model_binary_sha256"]:
        raise ValueError("Fresh compiled model differs from admitted model binary")
    session = NativeClimbingSession.__new__(NativeClimbingSession)
    startup_options = {}
    if "source_startup" in job:
        from boulder_v1.static_control import StaticStartupSpec
        startup_options["source_startup"] = StaticStartupSpec(**job["source_startup"])
    if "reference_continuation" in job:
        from boulder_v1.contact_reference import ContactContinuationSpec
        startup_options["reference_continuation"] = ContactContinuationSpec(**job["reference_continuation"])
    if "dynamics" in job:
        from boulder_v1.whole_body_control import DynamicsSpec
        startup_options["dynamics"] = DynamicsSpec(**job["dynamics"])
    session._bind(*bundle, foot_reference_mode="bounded", execution_mode="training", keep_samples=False,
                  allocation_mode="constrained", foot_path=FootPathSpec(**job["foot_path"]), preparation_s=job["preparation_s"],
                  **startup_options)
    meter, audit, recorder = QualityMeter(session), _AuditSession(session), SparseRecorder(session)
    recorder.capture()
    result = dict(format_version="functional_climbing_evidence_v1", job=job, manifest_sha256=dispatch["manifest_sha256"],
        controller_source_sha256=manifest["controller_source_sha256"],
        admitted_fixture_inputs=value(preflight["fixture_inputs"]), fixture_inputs_sha256=value_sha(bundle.inputs),
        preflight_path=str(preflight_path), preflight_sha256=entry["preflight_sha256"],
        literal_source=value(recorder.snapshot()), moves=[], sequence_boundaries=[], error=None,
        model_dimensions={k: int(getattr(session.model, k)) for k in ("nq", "nv", "nu", "neq")},
        force_epochs=dict(applied="applied_preintegration_solve", endpoint="fresh_endpoint_solve",
            reference="literal last motor q_ref/qd_ref; source seed is NOT a current action reference"),
        physics_resume=False, training=False, checkpoints_loaded=False, fixture_inputs=bundle.inputs)
    source = None
    initial = final = None
    owners = (session.model, session.data, session.scene, session.profile)
    native_timing = NativeStepTiming(mujoco.mj_step)
    try:
        # Install first so the existing audit and recorder wrap the timer, not vice versa.
        with patch.object(mujoco, "mj_step", native_timing), PilotEnv._audit_native(audit), \
                patch.object(mujoco, "mj_step", recorder.tap(mujoco.mj_step)):
            if budget is not None:
                budget.check()
            with meter.observe("source"):
                source = session.initialize()
                meter.record_completion(dict(readiness=source.get("readiness"), transfer_success=False))
            recorder.capture()
            result["literal_after_source"] = value(recorder.snapshot())
            if session.initialized:
                initial = final = session.measure()
            if source["success"]:
                for index, (name, target) in enumerate(job["moves"]):
                    if budget is not None:
                        budget.check()
                    limb, incoming = Limb(name), session.reference
                    recorder.boundary(index, limb=name, target=target)
                    before = value(recorder.snapshot())
                    state_before = final["integration_state"]
                    kwargs = dict(preparation_mode=job["preparation_mode"])
                    if limb.is_foot:
                        if "reference_continuation" in job:
                            kwargs["foot_request"] = FootRequest(limb, final["contacts"][limb], target, path=session.foot_path,
                                reference_continuation=session.reference_continuation)
                        else:
                            kwargs["foot_request"] = FootRequest(limb, final["contacts"][limb], target, path=session.foot_path)
                    native_timing.phase = "actions"
                    with meter.observe("actions", moving_limb=limb):
                        move = session.move(limb, target, **kwargs)
                        meter.record_completion(dict(readiness=move.get("readiness"), transfer_success=move.get("success")))
                    final = session.measure()
                    recorder.capture()
                    after = value(recorder.snapshot())
                    result["sequence_boundaries"].append(dict(before=before, after=after,
                        before_integration_state=value(state_before), after_integration_state=value(final["integration_state"]),
                        owner_identity_equal=all(a is b for a, b in zip(owners, (session.model, session.data, session.scene, session.profile))),
                        reference_identity_equal=incoming is move["incoming_reference"] and (not result["moves"]
                            or value(incoming) == result["moves"][-1]["final_reference"]),
                        integration_state_equal=np.asarray(state_before).tobytes() == np.asarray(move["initial_integration_state"]).tobytes()
                            and np.asarray(final["integration_state"]).tobytes() == np.asarray(move["final_integration_state"]).tobytes()))
                    # Foot paths expose sparse actual q_ref/qd_ref themselves; do
                    # not install a high-rate display observer in training mode.
                    result["moves"].append(value(move))
                    write_json(directory / f"move-{index:02d}.json", dict(move_index=index, raw=move))
                    if not move["success"]:
                        break
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        source = source or session.initial_static
        if (source is None and isinstance(error, ValueError) and session._initialization_attempted
                and not session.initialized and audit._native_steps == 0 and recorder.step_calls == 0):
            result["initial_static_native_result"] = None
            source = dict(success=False, status="SOURCE_ADMISSION_REJECTED", raw_status=None,
                reason=result["error"], steps=0, duration_s=0., scope="known admission exception before any native interval")
        if session.initialized:
            try:
                final = session.measure()
            except Exception:
                final = None
    recorder.capture()
    result.update(literal_constructed=result["literal_source"], literal_source=value(recorder.rows[0]),
        initial_static=value(source), initial_measurement=value(initial), final_measurement=value(final),
        literal_end=value(recorder.snapshot()), quality=value(meter.summary()), native_steps=audit._native_steps,
        fatigue_updates=audit._updates, source_steps=(source or {}).get("steps", 0),
        action_steps=sum(m["steps"] for m in result["moves"]), physical_metrics=recorder.physical_summary())
    result["performance"] = {"native_step_timing": native_timing.snapshot()}
    result["force_query_coverage"] = {phase: {epoch: result["quality"][phase].get("contacts", {}).get(epoch) or dict(
        available=False, sampled_intervals=0, unavailable_reason="No existing owned query recorded; no force refresh invented")
        for epoch in ("applied", "endpoint")} for phase in ("source", "actions")}
    # Geometry/admission rejection with no intervals is a confirmed negative,
    # not a refunded attempt. An exceptional clock advance remains incomplete.
    if result["error"] and source and source.get("steps") == 0 and audit._native_steps == 0 and not session.initialized:
        result["source_rejection_error"] = result.pop("error")
        result["error"] = None
    qualification = qualify_episode(result)
    result.update(qualification=qualification, complete=qualification["complete"], success=qualification["success"],
        raw_all_moves_success=bool(source and source.get("status") == "SUCCESS" and source.get("success") is True
            and len(result["moves"]) == len(job["moves"]) and all(m.get("status") == "SUCCESS" and m.get("success") is True
            for m in result["moves"])), physical_success=qualification["success"],
        qualification_passed=qualification["success"], status=qualification["classification"])
    recorder.save(directory, result["status"], job)
    result["artifacts_sha256"] = {p.name: file_sha(p) for p in directory.iterdir() if p.name in
        ("model.xml", "trajectory.npz", "record.json") or p.name.startswith("move-") and p.suffix == ".json"}
    return write_json(directory / "functional-evidence.json", result)


def audit_campaign(directory):
    """Read JSON/NPZ and hashes only. Never compile a model, step or trust flags."""
    directory = checked_output(directory)
    manifest = read_json(directory / "manifest.json")
    manifest_sha = file_sha(directory / "manifest.json")
    ledger_path = directory / "execution.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else dict(manifest_sha256=manifest_sha, attempts={})
    if ledger.get("manifest_sha256") != manifest_sha:
        raise ValueError("Campaign ledger/manifest binding differs")
    for name, digest in manifest.get("files_sha256", {}).items():
        path = ROOT / name
        if path != path.resolve() or not path.is_relative_to(ROOT) or file_sha(path) != digest:
            raise ValueError("Frozen source/input hash changed: " + name)
    jobs = manifest["config"]["jobs"]
    entries = ledger.get("attempts", {})
    if set(entries) - {j["id"] for j in jobs}:
        raise ValueError("Foreign spent dispatch")
    rows = []
    for job in jobs:
        entry = entries.get(job["id"])
        if entry is None:
            rows.append(dict(id=job["id"], state="unattempted", success=False))
            continue
        folder = checked_output(directory / "jobs" / job["id"])
        row = dict(id=job["id"], state=entry.get("state"), success=False, spent=True)
        rows.append(row)
        try:
            if entry.get("job_sha256") != value_sha(job):
                raise ValueError("Spent dispatch job differs")
            dispatch = read_json(folder / "dispatch.json")
            if dispatch.get("job_sha256") != value_sha(job) or dispatch.get("manifest_sha256") != manifest_sha:
                raise ValueError("Write-ahead dispatch differs")
            if entry.get("state") != "complete":
                row.update(classification="UNCONFIRMED_SPENT", complete=False)
                continue
            controller = manifest.get("controller_source_sha256")
            if controller is None or entry.get("controller_source_sha256") != controller:
                raise ValueError("Completed episode controller epoch differs from frozen manifest")
            path = folder / "functional-evidence.json"
            request_path = folder / "worker-request.json"
            request, envelope = read_json(request_path), read_json(folder / "worker-result.json")
            attempt = read_json(folder / "attempt.json")
            if (entry.get("result_sha256") != file_sha(folder / "worker-result.json")
                    or envelope.get("request_sha256") != file_sha(request_path)
                    or dispatch.get("worker_request_sha256") != file_sha(request_path)
                    or request.get("job") != job or request.get("kind") != "episode"
                    or request.get("job_sha256") != value_sha(job) or request.get("manifest_sha256") != manifest_sha
                    or request.get("controller_source_sha256") != controller or envelope.get("controller_source_sha256") != controller
                    or attempt.get("job_sha256") != value_sha(job) or attempt.get("manifest_sha256") != manifest_sha
                    or any(envelope.get(k) != request.get(k) for k in ("manifest_sha256", "job_sha256", "kind"))):
                raise ValueError("Completed worker envelope/request hash differs")
            evidence = read_json(path)
            if (envelope.get("result") != evidence or evidence.get("job") != job or evidence.get("manifest_sha256") != manifest_sha
                    or evidence.get("controller_source_sha256") != controller):
                raise ValueError("Episode identity differs")
            artifacts = evidence.get("artifacts_sha256", {})
            expected = {"model.xml", "trajectory.npz", "record.json", *[f"move-{i:02d}.json" for i in range(len(evidence.get("moves", [])))]}
            if set(artifacts) != expected:
                raise ValueError("Incomplete/foreign episode artifacts")
            for name, digest in artifacts.items():
                artifact = folder / name
                if artifact != artifact.resolve() or artifact.parent != folder or file_sha(artifact) != digest:
                    raise ValueError("Artifact checksum differs: " + name)
            for index, move in enumerate(evidence.get("moves", [])):
                if read_json(folder / f"move-{index:02d}.json").get("raw") != move:
                    raise ValueError("Raw move JSON differs")
            _audit_trajectory(folder, evidence)
            row.update(qualify_episode(evidence))
        except (ValueError, OSError, KeyError, TypeError) as error:
            row.update(complete=False, classification="UNCONFIRMED_SPENT", error=f"{type(error).__name__}: {error}")
    # Dependencies are actual independently qualified successes, never summaries.
    by_id = {r["id"]: r for r in rows}
    for job in jobs:
        row = by_id[job["id"]]
        if row.get("spent") and any(not by_id[k].get("success") for k in job.get("requires_success", [])):
            row.update(success=False, complete=False, classification="UNCONFIRMED_SPENT", error="Unreleased prerequisite dispatch")
    confirmed = all(not r.get("spent") or r.get("complete") is True for r in rows)
    return dict(format_version="functional_climbing_audit_v1", records=rows, ok=confirmed,
        complete=confirmed, success=all(r.get("success") is True for r in rows),
        all_jobs_collected=all(r.get("spent") is True and r.get("complete") is True for r in rows),
        confirmed_negatives=sum(r.get("complete") is True and not r["success"] for r in rows),
        unconfirmed_spent=sum(r.get("classification") == "UNCONFIRMED_SPENT" for r in rows),
        physics_resume=False, native_steps=0, source="JSON/NPZ/checksums only; no MuJoCo import or model compilation")


def _audit_trajectory(folder, evidence):
    import numpy as np
    _check_fixture_inputs(evidence.get("fixture_inputs"), evidence.get("admitted_fixture_inputs"), evidence["job"])
    preflight_path = checked_output(evidence["preflight_path"])
    root = checked_output(read_json(folder / "worker-request.json")["campaign_root"])
    if not preflight_path.is_relative_to(root / "preflight") or file_sha(preflight_path) != evidence.get("preflight_sha256"):
        raise ValueError("Recording's admitted full-fixture preflight binding differs")
    preflight = read_json(preflight_path)["result"]
    if (preflight.get("complete") is not True or preflight.get("native_dispatch_ready") is not True
            or preflight.get("controller_source_sha256") != evidence.get("controller_source_sha256")
            or preflight.get("job") != evidence["job"] or preflight.get("request_sha256") != value_sha(evidence["job"])
            or value(preflight.get("fixture_inputs")) != value(evidence["fixture_inputs"])):
        raise ValueError("Recording full fixture inputs differ from admitted preflight")
    record = read_json(folder / "record.json")
    if (record.get("format_version") != "native_sparse_skill_v1" or record.get("full_dynamics_checkpoint") is not False
            or record.get("model_xml_sha256") != file_sha(folder / "model.xml")
            or record.get("trajectory_sha256") != file_sha(folder / "trajectory.npz")
            or record.get("model_xml_sha256") != evidence["fixture_inputs"]["model_xml_sha256"]
            or record.get("dt_s") != evidence["job"]["timestep"]):
        raise ValueError("Renderer record binding differs")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in ("time_s", *FIELDS, "move_index")}
    times = arrays["time_s"]
    if (times.ndim != 1 or not 1 <= len(times) <= 100000 or any(a.dtype.kind not in "biuf" or not np.isfinite(a).all() for a in arrays.values())
            or any(len(a) != len(times) for a in arrays.values()) or np.any(np.diff(times) <= 0)
            or np.any(np.diff(times) > .05 + 1e-10) or not np.isin(arrays["eq_active"], (0, 1)).all()
            or not np.allclose(times / record["dt_s"], np.rint(times / record["dt_s"]), rtol=0, atol=1e-6)):
        raise ValueError("Malformed literal sparse trajectory")
    dimensions = evidence.get("model_dimensions", {})
    for key, size in zip(FIELDS, ("nq", "nv", "nu", "neq")):
        if type(dimensions.get(size)) is not int or dimensions[size] < 1 or arrays[key].shape != (len(times), dimensions[size]):
            raise ValueError("Missing/malformed literal model dimensions")
    labels = arrays["move_index"]
    if (labels.shape != times.shape or labels.dtype.kind not in "iu" or labels[0] != -1
            or np.any(np.diff(labels) < 0) or np.any(np.diff(labels) > 1)
            or np.any(labels < -1) or np.any(labels >= len(evidence["moves"]))
            or any(times[i] - times[i - 1] > record["dt_s"] + 1e-10 for i in np.flatnonzero(np.diff(labels)) + 1)):
        raise ValueError("Literal move labels/boundary adjacency differ")
    if (record.get("source_time_s") != float(times[0])
            or record.get("wrapper_stats", {}).get("step_calls") != evidence.get("native_steps")):
        raise ValueError("Recorder source/native counts differ")
    for row in (evidence["literal_source"], evidence["literal_end"], *[b[k] for b in evidence["sequence_boundaries"] for k in ("before", "after")]):
        indices = np.flatnonzero(times == row["time_s"])
        if len(indices) != 1 or any(not np.array_equal(arrays[k][indices[0]], row[k]) for k in FIELDS):
            raise ValueError("Literal JSON/NPZ endpoint or boundary differs")


def render_campaign(directory, budget=None):
    """Publication-only display of already audited native streams; never an episode."""
    from scripts import validate_functional_climbing as runner
    directory = checked_output(directory)
    current_path = runner.manifest_path(directory)
    manifest = read_json(current_path)

    def check(stage):
        if budget is not None:
            if isinstance(budget, runner.CampaignBudget):
                budget.check(stage, publication=True)
            else:
                budget.check()

    check("render audit")
    audit = (runner.generation_audit(directory, manifest, sys.modules[__name__])
             if manifest.get("generation_index", 0) else audit_campaign(directory))
    report = dict(format_version="functional_climbing_render_v1", complete=False, ok=False, selected=[], videos={},
        selection=dict(qualified_connected=None, failure=None),
        manifest_sha256=file_sha(current_path), audit_sha256=value_sha(audit), artifacts_sha256={},
        native_steps=0, forces_recomputed=False, physics_resume=False, actual_qualification_inferred_from_video=False,
        resolution=[1280, 720], fps=30., views=1, errors=[])
    ledger_path = directory / "execution.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"attempts": {}}
    successes, negatives = [], []
    for row in audit.get("records", []):
        if row.get("complete") is not True:
            continue
        entry = ledger.get("attempts", {}).get(row["id"], {})
        if (manifest.get("controller_source_sha256") is not None
                and entry.get("controller_source_sha256") != manifest["controller_source_sha256"]):
            continue
        folder = checked_output(entry["directory"] if "directory" in entry else directory / "jobs" / row["id"])
        if not folder.is_relative_to(directory):
            raise ValueError("Render input escaped its audited campaign")
        evidence = read_json(folder / "functional-evidence.json")
        verdict = qualify_episode(evidence)
        if verdict["complete"] is not True:
            continue
        limbs = {limb for limb, _ in evidence["job"]["moves"]}
        connected = (len(evidence["job"]["moves"]) > 1 and any(l.endswith("HAND") for l in limbs)
                     and any(l.endswith("FOOT") for l in limbs))
        candidate = (len(evidence["moves"]), evidence.get("native_steps", 0), row["id"], folder, evidence, verdict)
        if verdict["success"] and connected:
            successes.append(candidate)
        elif not verdict["success"] and evidence.get("native_steps", 0) > 0:
            negatives.append(candidate)
    selected = []
    if successes:
        selected.append(("qualified-connected", sorted(successes, key=lambda r: (-r[0], r[2]))[0]))
    if negatives:
        selected.append(("representative-failure", sorted(negatives, key=lambda r: (-r[0], -r[1], r[2]))[0]))
    report["selection"] = {"qualified_connected": selected[0][1][2] if successes else None,
        "failure": next((row[2] for category, row in selected if category == "representative-failure"), None)}
    frozen_selection = getattr(budget, "render_selection", None)
    if frozen_selection is not None and frozen_selection != report["selection"]:
        raise ValueError("Frozen render selection differs from independently qualified highest-move mixed-limb selection")
    if not selected:
        report["errors"].append("NO_VALID_NATIVE_RECORDINGS: no independently qualified connected recording or confirmed negative stream")
        return report
    # Importing the unchanged renderer and compiling display models is confined
    # to this separate render stage. Its encoder/probe use argv lists, not a shell.
    from scripts.render_skill_sequence import render_sequence
    supplied_output = getattr(budget, "render_output_dir", None)
    output = checked_output(supplied_output if supplied_output is not None else
                            directory / "renders" / ("native-" + str(time.time_ns())))
    if not output.is_relative_to(directory):
        raise ValueError("Render publication output escaped campaign")
    output.mkdir(parents=True, exist_ok=supplied_output is not None)
    report["output_directory"] = str(output)
    for category, (_, _, key, folder, evidence, verdict) in selected:
        check("before " + category)
        hashes = {name: file_sha(folder / name) for name in ("model.xml", "record.json", "trajectory.npz", "functional-evidence.json")}
        _audit_trajectory(folder, evidence)
        video = output / (category + ".mp4")
        os.environ.setdefault("MUJOCO_GL", "egl")
        with no_native_steps():
            import mujoco
            import mujoco._functions
            def no_force_refresh(*args, **kwargs):
                raise RuntimeError("Publication renderer forbids fresh force/inverse solves")
            with ExitStack() as stack:
                for module in (mujoco, mujoco._functions):
                    for name in ("mj_forward", "mj_forwardSkip", "mj_inverse", "mj_inverseSkip"):
                        if hasattr(module, name):
                            stack.enter_context(patch.object(module, name, no_force_refresh))
                rendered = render_sequence(folder, video, width=1280, height=720, fps=30., check=False)
        check("after " + category)
        if (rendered.get("physics_steps_executed") != 0 or rendered.get("forces_recomputed") is not False
                or rendered.get("dynamics_replayed") is not False or rendered.get("resolution") != [1280, 720]
                or rendered.get("fps") != 30. or rendered.get("video_alignment", {}).get("verified") is not True
                or not rendered.get("frame_cursor_fidelity_checked")):
            raise ValueError("Renderer did not attest literal kinematic-only stream/encoding fidelity")
        identity = rendered.get("input_identity", {})
        if (identity.get("model_xml_sha256") != hashes["model.xml"]
                or identity.get("trajectory_sha256") != hashes["trajectory.npz"]
                or identity.get("record_sha256") != hashes["record.json"]
                or any(file_sha(folder / name) != sha for name, sha in hashes.items())):
            raise ValueError("Native render input binding changed")
        expected = {"video": video, "report": video.with_suffix(".json"),
            "first": video.with_name(video.stem + "_first.png"), "final": video.with_name(video.stem + "_final.png")}
        for name, artifact in expected.items():
            if checked_output(rendered.get("artifacts", {}).get(name, "")) != artifact or not artifact.is_file():
                raise ValueError("Missing/foreign publication artifact: " + name)
            report["artifacts_sha256"][str(artifact.relative_to(directory))] = file_sha(artifact)
        report["selected"].append(dict(id=key, category=category, native_input=str(folder), input_sha256=hashes,
            qualification=verdict, video=str(video), force_scope="display only; no contact/force inference from frames"))
        report["videos"][key] = [str(video.relative_to(directory))]
    check("render publication seal")
    report.update(complete=True, ok=True, qualified_connected_available=bool(successes), confirmed_failure_available=bool(negatives))
    seal = write_json(output / "render-seal.json", report)
    return {**seal, "seal_path": str(output / "render-seal.json"), "seal_sha256": file_sha(output / "render-seal.json")}
