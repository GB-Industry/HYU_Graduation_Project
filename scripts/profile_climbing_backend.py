#!/usr/bin/env python3
"""Bounded static component profiling. Never step physics or consume a dispatch.

Native forward/IK/distance queries are permitted on scratch data. Physics-step,
training and alternative-backend throughput are deliberately NOT measured.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import cProfile
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import pstats
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PROPOSAL = ROOT / "outputs/functional-macro1-continuation-v3-plan"
PACKAGES = ("mujoco", "mujoco-mjx", "mujoco-warp", "jax", "jaxlib", "warp-lang",
            "isaaclab", "isaacsim", "genesis-world", "torch", "numpy", "sb3-contrib")
NATIVE_QUERIES = ("mj_forward", "mj_inverse", "mj_kinematics", "mj_comPos", "mj_collision",
                  "mj_geomDistance", "mj_jac", "mj_jacSite", "mj_copyData", "mj_contactForce")


def hardware():
    """Device discovery and distribution availability, NOT backend-use evidence."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    system = platform.uname()
    result = dict(platform=f"{system.system} {system.release} {system.machine}", cpu_count=os.cpu_count(),
                  cpu_affinity=sorted(os.sched_getaffinity(0)), packages_available=versions)
    command = ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.used,compute_cap",
               "--format=csv,noheader"]
    try:
        probe = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        result["gpu_query"] = dict(command=command, returncode=probe.returncode,
                                   stdout=probe.stdout.strip(), stderr=probe.stderr.strip(), gpu_compute_executed=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["gpu_query"] = dict(command=command, error=str(exc), gpu_compute_executed=False)
    return result


def measure(function, repeats):
    """Separate warmed wall measurements from slower cProfile/native instrumentation."""
    if type(repeats) is not int or not 1 <= repeats <= 50:
        raise ValueError("repeats must be an integer in [1, 50]")
    function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        function()
        samples.append((time.perf_counter_ns() - start) / 1e9)
    return dict(repeats=repeats, warmup_calls=1, median_s=statistics.median(samples),
                min_s=min(samples), max_s=max(samples), total_s=sum(samples))


def profiled(function, repeats, *, cprofile=True):
    """Attribute Python self time separately from whitelisted static native calls."""
    import mujoco

    native = {}
    with ExitStack() as stack:
        for name in NATIVE_QUERIES:
            original = getattr(mujoco, name)
            row = native[name] = dict(calls=0, wall_s=0.)

            def timed(*args, _original=original, _row=row, **kwargs):
                start = time.perf_counter_ns()
                try:
                    return _original(*args, **kwargs)
                finally:
                    _row["wall_s"] += (time.perf_counter_ns() - start) / 1e9
                    _row["calls"] += 1
            stack.enter_context(patch.object(mujoco, name, timed))
        profile = cProfile.Profile() if cprofile else None
        start = time.perf_counter()
        if profile is not None:
            profile.enable()
        try:
            for _ in range(repeats):
                function()
        finally:
            if profile is not None:
                profile.disable()
        wall = time.perf_counter() - start
    if profile is None:
        native_wall = sum(row["wall_s"] for row in native.values())
        if native_wall > wall + 1e-9:
            raise ValueError("Nested native-query timing cannot be treated as disjoint attribution")
        return dict(calls=repeats, wall_s=wall, native_static_queries=native,
                    native_static_query_s=native_wall,
                    non_query_remainder_s=max(0., wall - native_wall),
                    timing_scope="Native-query wrappers without cProfile. Remainder includes Python, NumPy, "
                                 "other builtins and timing overhead; NOT pure Python or physics stepping.")
    stats = pstats.Stats(profile)
    rows = [dict(file=key[0], line=key[1], function=key[2], primitive_calls=data[0], calls=data[1],
                 self_s=data[2], cumulative_s=data[3]) for key, data in stats.stats.items()]
    categories = Counter()
    for row in rows:
        name = row["file"].replace(str(ROOT) + "/", "")
        category = ("geometry_python" if name.endswith("geometry_preflight.py") else
                    "ik_python" if name.endswith(("contact_ik.py", "whole_body_reference.py")) else
                    "reference_python" if name.endswith(("foot_planning.py", "contact_reference.py", "single_hand.py")) else
                    "contact_python" if name.endswith(("grasp.py", "support.py", "static_state.py")) else
                    "support_control_python" if name.endswith(("runtime.py", "motion_support.py", "support_allocation.py")) else
                    "other_python_and_builtins")
        categories[category] += row["self_s"]
    accounting_valid = all(row["primitive_calls"] > 0 and row["calls"] >= row["primitive_calls"]
                           and row["cumulative_s"] + 1e-9 >= row["self_s"] for row in rows)
    return dict(profiled_calls=repeats, profiled_wall_s=wall, native_static_queries=native,
                cprofile_accounting_valid=accounting_valid,
                cprofile_caveat="Do not use self/cumulative percentages if callback/extension accounting is inconsistent; "
                                "use warmed wall and separate native-query attribution instead.",
                python_file_self_times_s=dict(categories),
                top_self=sorted(rows, key=lambda r: r["self_s"], reverse=True)[:20],
                top_cumulative=sorted(rows, key=lambda r: r["cumulative_s"], reverse=True)[:20],
                timing_scope="Instrumented wall/self times; native query times are inclusive per C call. "
                             "Categories and native totals are NOT additive. Not physics-step timing.")


def compatibility(model):
    """Match the retained compiled pair inventory against documented MJX-JAX gaps."""
    import mujoco
    from boulder_v1.geometry_preflight import _inspector

    records = {}
    _inspector(model, 0., 1e-6, .001, pair_records=records)
    names = {int(kind): kind.name.removeprefix("mjGEOM_") for kind in (
        mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
        mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX)}
    pairs, unsupported = Counter(), []
    for a, b in records:
        kinds = sorted((names.get(int(model.geom_type[a]), "OTHER"), names.get(int(model.geom_type[b]), "OTHER")))
        pairs["/".join(kinds)] += 1
        if ("ELLIPSOID" in kinds and any(k in kinds for k in ("BOX", "MESH", "HFIELD"))
                or "CYLINDER" in kinds and any(k in kinds for k in ("SPHERE", "BOX", "MESH", "HFIELD"))):
            unsupported.append(dict(geoms=[model.geom(a).name, model.geom(b).name], types=kinds))
    return dict(nq=model.nq, nv=model.nv, nu=model.nu, neq=model.neq, ngeom=model.ngeom,
                integrator=mujoco.mjtIntegrator(model.opt.integrator).name,
                solver=mujoco.mjtSolver(model.opt.solver).name, timestep_s=model.opt.timestep,
                iterations=model.opt.iterations, tolerance=model.opt.tolerance,
                equality_types=[mujoco.mjtEq(int(v)).name for v in model.eq_type],
                geom_types=dict(Counter(names.get(int(v), "OTHER") for v in model.geom_type)),
                eligible_pairs=len(records), eligible_pair_types=dict(pairs),
                documented_mjx_jax_unsupported_pairs=unsupported,
                assessment_scope="Structural comparison with upstream stable MJX feature table, NOT a tested GPU import. "
                                 "No pair, collider, solver or contact parameter was changed.",
                documentation="https://mujoco.readthedocs.io/en/stable/mjx.html#feature-parity")


def run(output, repeats):
    started = time.monotonic()
    output = Path(output).absolute()
    if output != output.resolve() or output.parent != ROOT / "outputs" or output.exists():
        raise ValueError("Require an exclusively new directory directly beneath active outputs")
    machine = hardware()  # Discovery is the only subprocess; before the child-process fence.
    from scripts.run_reliability_tests import install_guards, install_io_fence, guard_child_processes, source_hashes
    guards = install_guards()
    install_io_fence(guards, PROPOSAL)
    guard_child_processes(guards)
    from scripts.functional_climbing_support import (ResourceBudget, build_exact_fixture, read_json, value,
        write_json, file_sha, _check_nominal_support)
    from scripts.preflight_functional_architecture import OLD, OLD_ANCHOR, inventory
    import mujoco
    import numpy as np
    from boulder_v1 import climbing_skills, static_control
    from boulder_v1.contact_geometry import Frame
    from boulder_v1.contact_ik import FootReferenceWorkspace, solve_foot_reference
    from boulder_v1.contact_reference import (ContactContinuationSpec, foot_reference_frames,
                                             plan_contact_alignment, plan_contact_capture)
    from boulder_v1.foot_planning import FootPathSpec, initialize_coordinated_foot_reference, sample_coordinated_foot_reference
    from boulder_v1.geometry_preflight import contact_pairs, inspect_pose_geometry, assess_interval_clearance
    from boulder_v1.runtime import compute_pose_control
    from boulder_v1.schema import Limb
    from boulder_v1.static_state import initialize_static_reference, _integration_state

    output.mkdir()
    before, old_before, proposal_before = source_hashes(), inventory(OLD), inventory(PROPOSAL)
    if (old_before["file_count"], old_before["bytes"], old_before["aggregate_sha256"]) != OLD_ANCHOR:
        raise ValueError("Historical campaign preservation anchor mismatch")
    if set(proposal_before["files_sha256"]) != {"manifest.json"}:
        raise ValueError("Qualification root has execution artifacts; inspect before profiling")
    config = json.loads((ROOT / "configs/functional_climbing_native_continuation_v3.json").read_text())
    job = next(j for j in config["jobs"] if j["id"] == "RF-bench-1ms")
    result = dict(format_version="climbing_backend_profile_v1", hardware=machine,
        physics_step=dict(measured=False, reason="No new native runs authorized; integration guards remain installed"),
        accelerated_backend_throughput=dict(measured=False, reason="Backends absent; no installation, GPU simulation or migration authorized"),
        native_steps=0, native_episodes=0, training=False, gpu_compute=False, stages={}, complete=False)
    with ResourceBudget(wall_s=600., rss_gib=2.) as budget, ExitStack() as stack:
        for owner, name in ((climbing_skills.NativeClimbingSession, "initialize"),
                            (climbing_skills.NativeClimbingSession, "move"),
                            (static_control, "execute_static_hold")):
            stack.enter_context(patch.object(owner, name, side_effect=lambda *a, **k: guards.deny("execution owner")))
        bundle = build_exact_fixture(job)
        model, data, scene, profile, seed, _ = bundle
        reference, manager = initialize_static_reference(model, data, scene, profile, seed, scene.start_configuration)
        owner_before = _integration_state(model, data).copy()
        pairs = contact_pairs(model, scene.start_configuration)
        path = FootPathSpec(**job["foot_path"])
        state = initialize_coordinated_foot_reference(model, seed, seed, np.zeros(model.nv))
        workspace = FootReferenceWorkspace(model)
        frame = state.foot_anchors[Limb.RIGHT_FOOT]
        target = Frame(tuple(np.asarray(frame.position) + (0., 0., .001)), frame.rotation)
        corrected = seed.copy()
        corrected[2] += .0001
        scratch = mujoco.MjData(model)
        mujoco.mj_copyData(scratch, model, data)
        spec = ContactContinuationSpec(**job["reference_continuation"])
        capture_record = read_json(ROOT / "outputs/contact-continuation-rf-v4/RF-bench-1ms-pipeline.json")
        capture_boundary = capture_record["capture_windows"][0]
        anchors = {Limb(l): Frame(**f) for l, f in capture_record["original_foot_anchors"].items()}
        canonical = Frame(**capture_record["original_target"])
        final_contacts = {Limb(l): h for l, h in job["goal_contacts"].items()}
        final_pairs = contact_pairs(model, final_contacts)
        initial_reference = seed.copy()
        initial_reference[int(model.joint("right_ankle_pitch").qposadr[0])] += .0038

        def admitted(value):
            if not getattr(value, "feasible", getattr(value, "converged", True)):
                raise ValueError(getattr(value, "reason", "Static profile candidate rejected"))
            return value

        def reference_sample(measured):
            sample = sample_coordinated_foot_reference(model, measured, state.q_ref, state.qd_ref,
                Limb.RIGHT_FOOT, frame, seed, dt=.001, spec=path, state=state, allowed_pairs=pairs,
                interval_clearance=True, geometry_details=False, workspace=workspace)
            if not sample.feasible:
                raise ValueError(sample.reason)
            return sample

        stages = {
            "forward_solve_not_step": (lambda: mujoco.mj_forward(model, scratch), repeats),
            "motor_command_scratch": (lambda: compute_pose_control(model, scratch, reference.target_pose), repeats),
            "leg_ik_1mm_target": (lambda: admitted(solve_foot_reference(model, seed, Limb.RIGHT_FOOT, target,
                workspace=workspace, tolerance=1e-10)), repeats),
            "pose_geometry_all_pairs": (lambda: inspect_pose_geometry(model, seed, pairs, clearance_m=.001), repeats),
            "interval_geometry_all_pairs": (lambda: assess_interval_clearance(model, seed, .001, pairs,
                clearance_m=.001, retain_contributions=False), repeats),
            "fresh_endpoint_contact_snapshot": (manager.contact_snapshot, repeats),
            "static_support_estimate": (lambda: _check_nominal_support(bundle, seed, scene.start_configuration, None), repeats),
            "production_reference_stationary": (lambda: reference_sample(seed), repeats),
            "production_reference_synthetic_root_correction": (lambda: reference_sample(corrected), repeats),
            "source_alignment_plan": (lambda: admitted(plan_contact_alignment(model, seed, initial_reference,
                np.zeros(model.nv), dt=.001, spec=spec, foot_anchors=state.foot_anchors,
                allowed_pairs=pairs, path_spec=path, workspace=workspace)), 1),
            "event_capture_plan": (lambda: admitted(plan_contact_capture(model, capture_boundary["incoming_q_ref"],
                capture_boundary["incoming_q_ref"], capture_boundary["incoming_qd_ref"], Limb.RIGHT_FOOT, canonical,
                dt=.001, spec=spec, foot_anchors=anchors, allowed_pairs=final_pairs, path_spec=path,
                incoming_qdd_ref=capture_boundary["incoming_qdd_ref"], workspace=workspace)), 1),
        }
        result["fixture"] = dict(job=job, model_xml_sha256=bundle.inputs["model_xml_sha256"],
            forward_context="copied admitted source, actual active hand equalities and contacts; NOT settled equilibrium",
            active_source_equalities=int(np.count_nonzero(data.eq_active)),
            capture_evidence_sha256=file_sha(ROOT / "outputs/contact-continuation-rf-v4/RF-bench-1ms-pipeline.json"))
        result["model_compatibility"] = compatibility(model)
        for label, (function, count) in stages.items():
            budget.stage = label
            budget.check()
            print(f"STATIC PROFILE {label}", flush=True)
            result["stages"][label] = dict(wall=measure(function, count), profile=profiled(function, count),
                                           attribution=profiled(function, count, cprofile=False))
            budget.check()
        if not np.array_equal(owner_before, _integration_state(model, data)) or manager._fatigue_step_count != 0:
            raise ValueError("Profiling changed bound integration state or fatigue history")
        result["owner_state_unchanged"] = True
        result["resources"] = budget.metrics()
    after = source_hashes()
    old_after, proposal_after = inventory(OLD), inventory(PROPOSAL)
    result.update(sources_unchanged=before == after, old_campaign_unchanged=old_before == old_after,
                  approved_proposal_unchanged=proposal_before == proposal_after,
                  approved_dispatches_spent=0, guard_violations=guards.violations,
                  source_sha256=before, proposal_inventory=proposal_before, historical_inventory=old_before,
                  wall_s=time.monotonic() - started)
    result["complete"] = (before == after and old_before == old_after and proposal_before == proposal_after
                          and not guards.violations)
    write_json(output / "report.json", value(result))
    return 0 if result["complete"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args(argv)
    if not 1 <= args.repeats <= 50:
        parser.error("--repeats must be in [1, 50]")
    return run(args.output, args.repeats)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
