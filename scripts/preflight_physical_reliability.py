#!/usr/bin/env python3
"""STATIC evidence only. Cooperative caps stop at bounded safe points, not inside
native-library calls; use an external timeout/container for hard wall/RSS limits.
No native validation, training, checkpoint loading, retries or automatic retiming.
"""
import argparse
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import fields, is_dataclass, replace
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import resource
from threading import Event, Thread
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import psutil

from scripts.run_reliability_tests import NonphysicalViolation, file_sha as file_digest, install_guards, runtime_identity, source_hashes

ROOT = Path(__file__).resolve().parents[1]
STUDY = "climbing-skills-recovery-remaining-v1"
JOBS = ("cap-weak-B", "cap-low-B", "cap-strong-D")
INTENTIONAL = {"src/boulder_v1/" + name + ".py" for name in
               ("climbing_skills", "foot_transfer", "transfers", "motion_support", "static_control", "contact_ik", "transfer_feasibility")}


class BudgetExceeded(RuntimeError):
    pass


class ResourceBudget:
    """Current-process RSS samples, never the inherited kernel high-water mark."""
    def __init__(self, wall_s=600., rss_gib=2., *, process=None, clock=time.monotonic):
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (wall_s, rss_gib)) or not math.isfinite(rss_gib*1024**3):
            raise ValueError("Wall/RSS caps must be finite and positive")
        self.wall_s, self.rss_bytes = float(wall_s), float(rss_gib) * 1024**3
        self.process, self.clock, self.started = process or psutil.Process(), clock, clock()
        self.initial = self.final = self.peak = self.samples = 0
        self.exceeded, self.stage, self.stop_event = None, "startup", Event()
        self.inherited = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    def sample(self):
        try:
            self.final = int(self.process.memory_info().rss)
            if not self.samples: self.initial = self.final
            self.samples += 1; self.peak = max(self.peak, self.final)
            reason = "RSS_CAP_EXCEEDED" if self.final > self.rss_bytes else "WALL_CAP_EXCEEDED" if self.clock()-self.started > self.wall_s else None
            if reason and self.exceeded is None: self.exceeded = f"{reason} at {self.stage}"
        except Exception as error:
            self.exceeded = self.exceeded or f"RSS_SAMPLER_FAILED: {type(error).__name__}: {error}"

    def __enter__(self):
        self.sample()
        def watch():
            while not self.stop_event.wait(.02): self.sample()
        self.thread = Thread(target=watch, name="preflight-rss", daemon=True); self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_event.set(); self.thread.join(timeout=1.); self.sample()
        if self.thread.is_alive(): self.exceeded = self.exceeded or "RSS_SAMPLER_SHUTDOWN_FAILED"

    def check(self):
        if self.clock()-self.started > self.wall_s: self.exceeded = self.exceeded or f"WALL_CAP_EXCEEDED at {self.stage}"
        if self.exceeded: raise BudgetExceeded(self.exceeded)

    def run(self, function, *args, **kwargs):
        self.stage = function.__name__; self.check()
        result = function(*args, **kwargs); self.check()
        return result

    def metrics(self):
        return dict(peak_rss_bytes=self.peak, initial_rss_bytes=self.initial, final_rss_bytes=self.final,
            rss_samples=self.samples, rss_sample_interval_s=.02, rss_pid=self.process.pid,
            inherited_ru_maxrss_bytes=self.inherited, max_wall_s=self.wall_s, max_rss_bytes=self.rss_bytes,
            budget_exceeded=self.exceeded, rss_measurement="psutil current-process RSS; initial, ~20ms, final; analysis interval only",
            cap_enforcement="cooperative sticky sampler/checks between bounded stages; not a hard OS limit")


def write_metrics_csv(stream, report):
    writer = csv.writer(stream); writer.writerow(("metric", "value"))
    for name in ("program_wall_s", "peak_rss_bytes", "initial_rss_bytes", "final_rss_bytes", "rss_samples",
                 "rss_sample_interval_s", "rss_pid", "inherited_ru_maxrss_bytes", "max_wall_s", "max_rss_bytes",
                 "budget_exceeded", "rss_measurement", "complete", "native_verified", "native_validation_readiness",
                 "native_validation_budget_proposal_blocked"):
        writer.writerow((name, report.get(name)))


def read_json(path):
    value = json.loads(Path(path).read_text())
    payload = {k: v for k, v in value.items() if k != "payload_sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if value.get("payload_sha256") != digest: raise ValueError(f"JSON payload checksum mismatch: {path}")
    return value
def json_default(value):
    if is_dataclass(value): return {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, Mapping): return dict(value)
    if isinstance(value, (np.ndarray, np.generic)): return value.tolist()
    raise TypeError(f"Non-value report object: {type(value).__name__}")
def checked_output(path, suffix=".json"):
    path = Path(path).absolute()
    if path != path.resolve() or not path.is_relative_to(ROOT / "outputs") or path.suffix != suffix:
        raise ValueError("Report requires a new canonical output file beneath active outputs")
    return path
def validate_grid(grid):
    if (isinstance(grid, bool) or not math.isfinite(grid) or not .002 <= grid <= .02
            or abs(grid / .002 - round(grid / .002)) > 1e-8
            or any(abs(t / grid - round(t / grid)) > 1e-8 for t in (2., 8.)) or round(8. / grid) % 4):
        raise ValueError("path-grid must be 0.002..0.02, a native-dt multiple dividing all declared segments")
    return grid
def audit_sources(frozen, current):
    rows = {name: dict(old_sha256=sha, current_sha256=current.get(name), unchanged=current.get(name) == sha,
                       intentional_change=name in INTENTIONAL,
                       compatibility_note="Opt-in FootReferenceWorkspace; workspace=None retains the legacy fresh-data path"
                       if name == "src/boulder_v1/contact_ik.py" else None)
            for name, sha in frozen.items() if name.startswith("src/")}
    if any(r["current_sha256"] is None or not r["unchanged"] and not r["intentional_change"] for r in rows.values()):
        raise ValueError("Unexpected change/missing file among frozen physical sources")
    return rows
def native_ready(paths, geometry):
    return bool(paths and all(p["native_grid"] and p["feasible"] and p["support"] and p["support"]["feasible"]
        and p["support"]["samples_checked"] == p["support"]["total_poses"] for p in paths.values())
        and any(r["layout"] == "outboard" for r in geometry)
        and all(r["geometry"]["feasible"] for r in geometry if r["layout"] != "legacy"))
def input_inventory(evidence):
    manifest = read_json(evidence / STUDY / "manifest.json")
    preserved = read_json(evidence / "skill-recovery-preservation-v1.json")["files_sha256"]
    if len(preserved) != 362: raise ValueError("Require all 362 original preservation paths")
    old_root = Path(manifest["active_root"]) / "outputs"
    expected = {evidence / Path(n).relative_to(old_root) if Path(n).is_relative_to(old_root) else Path(n): sha for n, sha in preserved.items()}
    expected[evidence / "skill-recovery-preservation-v1.json"] = file_digest(evidence / "skill-recovery-preservation-v1.json")
    for relative in (f"{STUDY}/manifest.json", f"{STUDY}/results.json", *(f"{STUDY}/jobs/{j}/{f}" for j in JOBS
                     for f in ("result.json", "record.json", "model.xml", "trajectory.npz"))):
        expected[evidence / relative] = file_digest(evidence / relative)
    if any(p != p.resolve() or not (p.is_relative_to(evidence) or p.is_relative_to(ROOT.with_name("boulder_prototype-stage6") / "outputs")) for p in expected): raise ValueError("Noncanonical historical input")
    return manifest, expected
def load_case(evidence, name):
    from boulder_v1.climbing_skills import _model_hash
    from boulder_v1.mjcf_builder import build_mjcf
    from boulder_v1.schema import Affordance, BoulderScene, ClimberProfile, ContactRegion, Limb, SourceType, WallSurface
    folder = evidence / STUDY / "jobs" / name
    result, record = read_json(folder / "result.json"), read_json(folder / "record.json")
    ledger = read_json(evidence / STUDY / "results.json")
    if (set(result["artifacts_sha256"]) != {"model.xml", "record.json", "trajectory.npz"}
            or result != next(r["result"] for r in ledger["records"] if r["job"]["id"] == name)
            or result["manifest_sha256"] != file_digest(evidence / STUDY / "manifest.json")
            or any(file_digest(folder / f) != sha for f, sha in result["artifacts_sha256"].items())):
        raise ValueError("Historical result/manifest/artifact binding mismatch")
    raw, inputs = result["scene"], result["fixture_inputs"]
    scene = BoulderScene(**{**raw, "walls": tuple(WallSurface(**w) for w in raw["walls"]),
        "contact_regions": tuple(ContactRegion(**{**r, "source_type": SourceType(r["source_type"]),
            "affordances": frozenset(Affordance(a) for a in r["affordances"])}) for r in raw["contact_regions"]),
        "start_configuration": {Limb(l): h for l, h in raw["start_configuration"].items()}})
    profile = ClimberProfile(**inputs["profile"]); model = mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep=str(inputs["dt_s"]), iterations="100", tolerance="1e-10")
    rebuilt = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    if (inputs["scene"] != raw or hashlib.sha256(inputs["mjcf_xml"].encode()).hexdigest() != record["model_xml_sha256"]
            or _model_hash(model) != inputs["model_binary_sha256"] or _model_hash(rebuilt) != inputs["model_binary_sha256"]
            or file_digest(folder / "model.xml") != record["model_xml_sha256"]
            or file_digest(folder / "trajectory.npz") != record["trajectory_sha256"]):
        raise ValueError("Current physical rebuild/recording differs from frozen model binary")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in ("time_s", "qpos", "qvel", "ctrl", "eq_active")}
    terminal = result["moves"][-1]["terminal_observation"]
    if (not np.isfinite(arrays["time_s"]).all() or not np.all(np.diff(arrays["time_s"]) > 0)
            or arrays["time_s"][-1] != terminal["time_s"] or any(not np.array_equal(arrays[k][-1], terminal[k])
            for k in ("qpos", "qvel", "ctrl", "eq_active"))):
        raise ValueError("Literal NPZ/JSON endpoint mismatch")
    return model, scene, profile, result, arrays
def balance_problem(model, scene, profile, pose, contacts, points, capacities):
    from boulder_v1.contact_geometry import canonical_geometry
    from boulder_v1.schema import Limb
    data = mujoco.MjData(model); data.qpos[:] = pose; data.eq_active[:] = False
    mujoco.mj_forward(model, data)
    limbs = tuple(l for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT, Limb.LEFT_HAND, Limb.RIGHT_HAND) if l in contacts)
    blocks, nominal, feet, hands = [], [], {}, {}
    weight = -model.body_subtreemass[model.body("climber_root").id] * model.opt.gravity
    for i, limb in enumerate(limbs):
        region = scene.region(contacts[limb])
        if limb.is_foot:
            point, body = points[limb], int(model.geom(limb.value.lower() + "_geom").bodyid[0])
            feet[i] = (canonical_geometry(region).foot_surface_frame.rotation, min(1.8, region.friction))
            share = .9 / sum(l.is_foot for l in limbs)
        else:
            site = data.site(limb.value.lower() + "_site")
            point, body, share = site.xpos, int(model.site_bodyid[site.id]), .1 / sum(l.is_hand for l in limbs)
            hands[i] = capacities[limb]
            if not 0 <= hands[i] <= profile.grip_capacity * region.grip_quality: raise ValueError("Invalid recorded capacity")
        jac = np.zeros((3, model.nv)); mujoco.mj_jac(model, data, jac, None, point, body)
        blocks.append(jac.T); nominal.extend(share * weight)
    jacobian = np.concatenate(blocks, axis=1); dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    return dict(root=jacobian[:6], root_bias=data.qfrc_bias[:6].copy(), nominal=np.array(nominal),
        foot_constraints=feet, hand_capacities=hands, motor_rows=jacobian[dofs], motor_bias=data.qfrc_bias[dofs].copy(),
        motor_limits=model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]))
def force_metrics(problem, force):
    force = np.asarray(force).ravel(); residual = problem["root"] @ force - problem["root_bias"]
    torque = problem["motor_bias"] - problem["motor_rows"] @ force
    feet = {i: dict(normal_N=float((np.asarray(r).T @ force[3*i:3*i+3])[2]),
        l1_margin_N=float(mu * (np.asarray(r).T @ force[3*i:3*i+3])[2] - np.abs((np.asarray(r).T @ force[3*i:3*i+3])[:2]).sum()))
        for i, (r, mu) in problem["foot_constraints"].items()}
    hands = {i: dict(load_N=float(np.linalg.norm(force[3*i:3*i+3])), capacity_N=cap,
        margin_N=float(cap - np.linalg.norm(force[3*i:3*i+3]))) for i, cap in problem["hand_capacities"].items()}
    valid = bool(np.isfinite(force).all() and np.max(np.abs(residual)) <= 1e-8
        and all(f["normal_N"] > 5. and f["l1_margin_N"] >= -1e-8 for f in feet.values())
        and all(h["margin_N"] >= 0 for h in hands.values()) and np.all(np.abs(torque) <= problem["motor_limits"]))
    return dict(statically_admissible=valid, native_verified=False, forces_world_N=force.reshape(-1, 3), root_residual_6=residual,
        root_balance_residual=float(np.max(np.abs(residual))), feet=feet, hands=hands, torques_Nm=torque,
        motor_utilization_max=float(np.max(np.abs(torque) / problem["motor_limits"])),
        motor_margin_min_Nm=float(np.min(problem["motor_limits"] - np.abs(torque))))
def support_inputs(terminal):
    from boulder_v1.schema import Limb
    contacts = {Limb(l): h for l, h in terminal["declared_support_contacts"].items()}
    points = {l: np.mean([c["point"] for c in terminal["feet"][l.value]["contacts"] if c["admissible"]
                         and c["surface_geom"] == "geom_" + h], axis=0) for l, h in contacts.items() if l.is_foot}
    return contacts, points, {l: terminal["hands"][l.value]["capacity"] for l in contacts if l.is_hand}
def allocation_case(case):
    from boulder_v1.motion_support import estimate_support_torques
    model, scene, profile, result, _ = case; terminal = result["moves"][-1]["terminal_observation"]
    contacts, points, capacities = support_inputs(terminal)
    problem = balance_problem(model, scene, profile, terminal["qpos"], contacts, points, capacities)
    base, root = problem["nominal"], problem["root"]
    old_force = base + np.linalg.lstsq(root, problem["root_bias"] - root @ base, rcond=None)[0]
    options = dict(foot_points=points, grip_capacities=capacities)
    try:
        estimate_support_torques(model, scene, profile, terminal["qpos"], contacts, allocation_mode="legacy", **options)
    except ValueError as error: legacy_error = str(error)
    else: raise ValueError("Historical legacy capacity rejection was not reproduced")
    estimate = estimate_support_torques(model, scene, profile, terminal["qpos"], contacts, allocation_mode="constrained", **options)
    metrics = force_metrics(problem, estimate["forces_world_N"])
    if (legacy_error != "Support reference exceeds remaining-hand capacity" or not metrics["statically_admissible"]
            or not np.allclose(list(estimate["torques_Nm"].values()), metrics["torques_Nm"], rtol=0, atol=1e-10)):
        raise ValueError("Independent constrained balance/torque checks failed")
    return dict(time_s=terminal["time_s"], phase=terminal["phase"], points_world_m={l.value: p for l, p in points.items()},
        measured_endpoint_hands=terminal["hands"], last_guard_decisions=terminal["hand_decisions"], legacy_error=legacy_error,
        legacy=force_metrics(problem, old_force), constrained=metrics, allocation_diagnostics=estimate["allocation_diagnostics"],
        scope="zero-velocity predicted static admissibility only; tiny endpoint capacity margins, no native continuation")
def derivative_case(case, budget=None):
    from boulder_v1.contact_geometry import Frame
    from boulder_v1.contact_ik import FootReferenceWorkspace, solve_foot_reference
    from boulder_v1.schema import Limb
    from boulder_v1.single_hand import minimum_jerk
    model, _, _, result, arrays = case; move = result["moves"][-1]
    lift = next(e["time_s"] for e in move["events"] if e.get("phase") == "LIFT")
    index = np.flatnonzero(arrays["time_s"] < lift - 1e-9)[-1]; source = arrays["qpos"][index]
    data = mujoco.MjData(model); data.qpos[:] = source; data.eq_active[:] = False; mujoco.mj_forward(model, data)
    point, rotation = data.site("right_foot_site").xpos.copy(), data.geom("right_foot_geom").xmat.reshape(3, 3).copy()
    joints = model.actuator_trnid[:, 0]; qi = model.jnt_qposadr[joints]; knee = list(joints).index(model.joint("right_knee").id)
    rows = []; workspace = FootReferenceWorkspace(model)
    for duration in (.3, 1.):
        poses = [source.copy()]; failure = None
        for tick in range(1, round(duration / .002) + 1):
            if budget is not None: budget.check()
            b, _ = minimum_jerk(tick * .002, duration)
            solution = solve_foot_reference(model, poses[-1], Limb.RIGHT_FOOT, Frame(tuple(point + (0., 0., b * .01)), tuple(map(tuple, rotation))), tolerance=1e-10, workspace=workspace)
            if not solution.converged: failure = dict(tick=tick, reason=solution.reason); break
            poses.append(np.array(solution.qpos))
        velocity = np.diff(np.array(poses)[:, qi], axis=0) / .002
        acceleration = np.diff(np.vstack((np.zeros(len(qi)), velocity, np.zeros(len(qi)))), axis=0) / .002
        speed, accel = float(np.max(np.abs(velocity), initial=0.)), float(np.max(np.abs(acceleration), initial=0.))
        rows.append(dict(duration_s=duration, poses=len(poses), ik_failure=failure, speed_max_rad_s=speed,
            acceleration_max_rad_s2=accel, knee_speed_rad_s=float(np.max(np.abs(velocity[:, knee]), initial=0.)),
            knee_acceleration_rad_s2=float(np.max(np.abs(acceleration[:, knee]))),
            sampled_kinematics_within_bounds=failure is None and speed <= .5 and accel <= 2.))
    terminal = move["terminal_observation"]
    return dict(source_time_s=float(arrays["time_s"][index]), lift_time_s=lift, source_gap_s=lift-arrays["time_s"][index],
        source_qpos=source, ik_tolerance=1e-10, recorded_incoming_qref=move["incoming_reference"]["qpos"],
        recorded_terminal_qref=terminal["q_ref"], recorded_terminal_qdref=terminal["qd_ref"], terminal_time_s=terminal["time_s"],
        comparisons=rows, speed_ratio=rows[0]["speed_max_rad_s"]/rows[1]["speed_max_rad_s"] if rows[1]["speed_max_rad_s"] else None,
        acceleration_ratio=rows[0]["acceleration_max_rad_s2"]/rows[1]["acceleration_max_rad_s2"] if rows[1]["acceleration_max_rad_s2"] else None,
        terminal_reference_vs_measured_max_rad=float(np.max(np.abs(np.array(terminal["q_ref"])[qi]-np.array(terminal["qpos"])[qi]))),
        scope="fixed actual source root, orientation held, 10 mm vertical IK only; lift-start q_ref was not serialized; terminal reference is a different epoch")

def geometry_audit(budget=None):
    from boulder_v1.climbing_skills import build_skill_fixture
    from boulder_v1.geometry_preflight import contact_pairs, inspect_pose_geometry
    from boulder_v1.rl_fixture import make_rl_fixture
    from boulder_v1.schema import ClimberProfile
    rows = []; base = ClimberProfile("geometry_reference")
    for scale in (.95, 1., 1.05):
        profile = replace(base, **{n: getattr(base, n)*scale for n in ("upper_arm_length", "forearm_length", "thigh_length", "shin_length")})
        for layout in ("short", "legacy", "outboard"):
            if budget is not None: budget.check()
            model, _, scene, _, seed, inputs = (make_rl_fixture(profile) if layout == "short" else build_skill_fixture(profile, layout=layout))
            allowed = contact_pairs(model, scene.start_configuration); geometry = inspect_pose_geometry(model, seed, allowed)
            data = mujoco.MjData(model); data.qpos[:] = seed; mujoco.mj_kinematics(model, data)
            rows.append(dict(layout=layout, limb_length_scale=scale, model_xml_sha256=inputs["model_xml_sha256"],
                targets_world_m={r.id: r.position for r in scene.contact_regions}, allowed_pairs=allowed,
                collider_positions_world_m={model.geom(i).name: dict(body=model.body(int(model.geom_bodyid[i])).name,
                    position=data.geom_xpos[i].copy()) for i in range(model.ngeom) if model.body_weldid[model.geom_bodyid[i]]},
                geometry=geometry.to_dict(), rules=dict(clearance_m=0., penetration_tolerance_m=1e-6, intended_penetration_strict_m=.001)))
    return rows

def assess_path(model, scene, profile, grid, *, limb, source, target, reference, measured, velocity,
                contacts, points, capacities, spec, budget=None):
    from boulder_v1.contact_geometry import Frame, canonical_geometry
    from boulder_v1.foot_planning import assess_foot_path_support, plan_foot_path
    from boulder_v1.geometry_preflight import contact_pairs
    from boulder_v1.motion_support import estimate_support_torques
    if budget is not None: budget.check()
    prefix = limb.value.lower()
    data = mujoco.MjData(model); data.qpos[:] = measured; data.eq_active[:] = False; mujoco.mj_forward(model, data)
    begin = Frame(tuple(data.site(prefix+"_site").xpos), tuple(map(tuple, data.geom(prefix+"_geom").xmat.reshape(3, 3))))
    try:
        plan = plan_foot_path(model, reference, limb, begin, canonical_geometry(scene.region(target)).foot_frame,
            spec, dt=grid, initial_velocity=velocity, measured_qpos=measured, allowed_pairs=contact_pairs(model, contacts),
            source_pair=(prefix+"_geom", "geom_"+source), target_pair=(prefix+"_geom", "geom_"+target))
    except ValueError as error:
        return dict(feasible=False, classification="PATH_PLAN_INFEASIBLE", reason=str(error), support=None,
                    declared_clock_s=18., scratch_grid_s=grid, native_grid=grid == .002, native_verified=False)
    if budget is not None: budget.check()
    def checker(pose):
        if budget is not None: budget.check()
        estimate = estimate_support_torques(model, scene, profile, pose, contacts, foot_points=points,
                                           grip_capacities=capacities, allocation_mode="constrained")
        metrics = force_metrics(balance_problem(model, scene, profile, pose, contacts, points, capacities), estimate["forces_world_N"])
        if not metrics["statically_admissible"]: raise ValueError("Independent sampled support check failed")
        return estimate
    return dict(feasible=plan.feasible, classification=plan.classification, reason=plan.reason, metadata=plan.metadata,
        declared_clock_s=18., scratch_grid_s=grid, native_grid=grid == .002, native_verified=False,
        support=assess_foot_path_support(plan, checker, max_samples=64) if plan.feasible else None)

def path_case(case, grid, budget=None):
    from boulder_v1.foot_planning import FootPathSpec
    from boulder_v1.schema import Limb
    model, scene, profile, result, _ = case; move = result["moves"][-1]; terminal = move["terminal_observation"]
    contacts, points, capacities = support_inputs(terminal)
    return assess_path(model, scene, profile, grid, limb=Limb.RIGHT_FOOT, source=move["source"], target=move["target"],
        reference=terminal["q_ref"], measured=terminal["qpos"], velocity=terminal["qd_ref"], contacts=contacts,
        points=points, capacities=capacities, spec=FootPathSpec(airborne_pitch_rad=-.25).retimed(2.), budget=budget)


def bench_case(limb, grid, budget=None):
    from boulder_v1.contact_geometry import canonical_geometry
    from boulder_v1.foot_planning import FootPathSpec
    from boulder_v1.foot_transfer import make_foot_transfer_fixture
    from boulder_v1.mjcf_builder import build_mjcf
    from boulder_v1.schema import Limb
    from boulder_v1.static_state import _foot_residual
    _, _, scene, profile, seed = make_foot_transfer_fixture()
    target = "foot_target"
    if limb == Limb.RIGHT_FOOT:
        left = scene.region(target); target = "right_foot_target"
        scene = replace(scene, contact_regions=(*scene.contact_regions,
            replace(left, id=target, position=(-left.position[0], *left.position[1:]))))
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep="0.002", iterations="100", tolerance="1e-10")
    xml = ET.tostring(tree, encoding="unicode"); model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model); data.qpos[:] = seed; data.eq_active[:] = False; mujoco.mj_forward(model, data)
    contacts = {l: h for l, h in scene.start_configuration.items() if l != limb}
    points = {l: _foot_residual(model, data, l, scene.region(h), canonical_geometry(scene.region(h))).support_point_world
              for l, h in contacts.items() if l.is_foot}
    capacities = {l: profile.grip_capacity * scene.region(h).grip_quality for l, h in contacts.items() if l.is_hand}
    if any(c != 850. for c in capacities.values()): raise ValueError("Bench requires canonical 850 N planning capacities")
    report = assess_path(model, scene, profile, grid, limb=limb, source=scene.start_configuration[limb], target=target,
        reference=seed, measured=seed, velocity=np.zeros(model.nv), contacts=contacts, points=points, capacities=capacities,
        spec=FootPathSpec().retimed(2.), budget=budget)
    report.update(limb=limb.value, target=target, target_world_m=scene.region(target).position,
        source_world_m=scene.region(scene.start_configuration[limb]).position, seed_qpos=seed,
        model_xml_sha256=hashlib.sha256(xml.encode()).hexdigest(), profile=profile.to_dict(), scene=scene.to_dict(),
        stance_points_world_m={l.value: p for l, p in points.items()}, planning_capacities_N={l.value: c for l, c in capacities.items()},
        stance_points_source="canonical sole/face overlap, NOT measured native contact points",
        capacity_source="canonical planning bounds, NOT observed loads or fatigue", native_verified=False)
    return report


def build_report(evidence, grid, skip_paths, state, budget=None, bench_paths=True):
    call = budget.run if budget is not None else lambda f, *a, **kw: f(*a, **kw)
    started = time.monotonic(); before = source_hashes(); expected, observed = {}, {}
    report = dict(format_version="physical_reliability_static_v2", errors=[], native_verified=False,
        native_episodes=0, training=False, checkpoints_loaded=False, scratch_state_adopted=False, native_validation_readiness=False,
        limits=dict(path_samples=20000, support_samples=64, path_attempts=0 if skip_paths else 2+2*bench_paths,
                    geometry_variants=9, automatic_retiming=False),
        force_epochs=dict(estimated="scratch_zero_velocity_equalities_disabled", measured="fresh_endpoint", guard="max_applied_endpoint"))
    try:
        manifest, expected = call(input_inventory, evidence); observed = {str(p): call(file_digest, p) for p in expected}
        if observed != {str(p): sha for p, sha in expected.items()}: raise ValueError("Historical preservation hash mismatch")
        report["physical_source_comparison"] = audit_sources(manifest["files_sha256"], before)
        cases = {name: call(load_case, evidence, name) for name in JOBS}
        report["model_binary_verified_sha256"] = {j: c[3]["fixture_inputs"]["model_binary_sha256"] for j, c in cases.items()}
        report.update(allocations={j: call(allocation_case, cases[j]) for j in JOBS[:2]},
                      historical_separation=call(derivative_case, cases[JOBS[2]], budget=budget),
                      geometry=call(geometry_audit, budget=budget))
        report["paths"] = {} if skip_paths else {j: call(path_case, cases[j], grid, budget) for j in (JOBS[2], JOBS[0])}
        report["bench_paths"] = {}
        if bench_paths and not skip_paths:
            from boulder_v1.schema import Limb
            report["bench_paths"] = {l.value: call(bench_case, l, grid, budget) for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)}
        all_paths = {**report["paths"], **report["bench_paths"]}
        report["native_validation_readiness"] = native_ready(all_paths, report["geometry"])
    except (Exception, NonphysicalViolation) as error: report["errors"].append(f"{type(error).__name__}: {error}")
    try:
        after = call(source_hashes); observed_after = {str(p): call(file_digest, p) for p in expected}
    except (Exception, NonphysicalViolation) as error:
        report["errors"].append(f"Final audit incomplete: {type(error).__name__}: {error}"); after = observed_after = None
    report.update(source_sha256_before=before, source_sha256_after=after, sources_unchanged=before == after,
        input_sha256_before=observed, input_sha256_after=observed_after, historical_inputs_unchanged=observed == observed_after,
        preserved_paths=362 if expected else 0, guard_violations=state.violations, guard_coverage=state.coverage,
        wall_s=time.monotonic()-started)
    report["complete"] = not report["errors"] and before == after and observed == observed_after and not state.violations
    report["native_validation_readiness"] &= report["complete"]
    return report

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=ROOT.with_name("boulder_prototype-skill-adaptation") / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/physical-reliability-preflight/report.json")
    parser.add_argument("--path-grid", type=float, default=.02)
    parser.add_argument("--skip-paths", action="store_true", help="Skip historical AND canonical bench paths")
    parser.add_argument("--bench-paths", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-wall-s", type=float, default=600., help="Cooperative wall cap; no retry")
    parser.add_argument("--max-rss-gib", type=float, default=2., help="Sampled current-process RSS cap")
    parser.add_argument("--metrics-csv", type=Path, help="Optional exclusive resource-metrics CSV beneath active outputs")
    started = time.monotonic(); args = parser.parse_args(argv); grid = validate_grid(args.path_grid); output = checked_output(args.output)
    csv_path = checked_output(args.metrics_csv, ".csv") if args.metrics_csv else None
    budget = ResourceBudget(args.max_wall_s, args.max_rss_gib)
    evidence = args.evidence_root.absolute()
    if evidence != evidence.resolve() or not evidence.is_dir() or evidence.is_relative_to(ROOT):
        raise ValueError("Require a canonical read-only historical evidence-root outside active worktree")
    runtime = runtime_identity(); state = install_guards()  # Must precede EVERY project import; no I/O fence.
    state.phase = "static_preflight"; output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        stream = files.enter_context(output.open("x", encoding="ascii"))
        if csv_path:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            csv_stream = files.enter_context(csv_path.open("x", encoding="ascii", newline=""))
        with budget:
            report = build_report(evidence, grid, args.skip_paths, state, budget, args.bench_paths)
        report.update(budget.metrics())
        if budget.exceeded:
            report.update(complete=False, native_validation_readiness=False)
            report.setdefault("errors", []).append(budget.exceeded)
        report.update(runtime=runtime, evidence_root=str(evidence), path_grid_s=grid, skip_paths=args.skip_paths,
                      bench_paths_enabled=args.bench_paths and not args.skip_paths,
                      native_validation_budget_proposal_blocked=not report.get("native_validation_readiness", False),
                      program_wall_s=time.monotonic()-started, metrics_csv=str(csv_path) if csv_path else None)
        json.dump(report, stream, default=json_default, sort_keys=True, indent=2, allow_nan=False); stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        if csv_path:
            write_metrics_csv(csv_stream, report); csv_stream.flush(); os.fsync(csv_stream.fileno())
    print(f"STATIC complete={report['complete']} native_verified=False report={output}")
    return 0 if report["complete"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
