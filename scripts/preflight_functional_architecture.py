#!/usr/bin/env python3
"""Bounded engineering diagnostics, NOT a campaign, replay, approval or episode.

--plan is stdlib-only. --run permits compile/FK/forward/inverse/distance on
scratch data, never native integration, contact/fatigue history or training.
Resource caps are cooperative safe-point caps, not hard OS limits.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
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
OLD_ANCHOR = (122, 42_175_219, "9f13b8fd4bef52f4f2ce39b458ec6961bbcfd1b4001fef9971ca42257ddbb97b")
OLD_LEDGER = "eff3413771cc16864e6a8bc421715b1d9fb9b207ca013f02db6a1c58f90b7937"
BENCHES = ("LF-bench-2ms", "RF-bench-2ms", "LF-bench-1ms", "RF-bench-1ms")
SCOPE = "STATIC engineering diagnostics only; synthetic inputs and single literal archive boundaries are NOT native proof"


def inventory(root):
    files, size = {}, 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or path != path.resolve():
            raise ValueError(f"Noncanonical preservation input: {path}")
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
            size += path.stat().st_size
    digest = hashlib.sha256("".join(f"{files[name]}  {name}\n" for name in sorted(files)).encode()).hexdigest()
    return dict(files_sha256=files, file_count=len(files), bytes=size, aggregate_sha256=digest)


def checked_output(path):
    path = Path(path).absolute()
    if (path != path.resolve() or path.parent != ROOT / "outputs"
            or any(word in path.name.lower() for word in ("campaign", "qualification", "approval", "ledger"))):
        raise ValueError("Require an exclusively new diagnostic directory directly beneath active outputs")
    if path.exists():
        raise FileExistsError(path)
    return path


def plan(config, jobs=None):
    config = Path(config).resolve()
    if not config.is_relative_to(ROOT / "configs"):
        raise ValueError("Config must be within the frozen workspace configs tree")
    config_bytes = config.read_bytes()
    payload = json.loads(config_bytes)
    requested = list(BENCHES if jobs is None else jobs)
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(BENCHES):
        raise ValueError("--jobs requires a nonempty, duplicate-free explicit bench subset")
    if payload.get("native_authorized") is not False or payload.get("training_authorized") is not False:
        raise ValueError("Diagnostics require native_authorized=false and training_authorized=false")
    available = {j["id"]: j for j in payload["jobs"]}
    if len(available) != len(payload["jobs"]):
        raise ValueError("Duplicate configured job IDs")
    selected = [available[name] for name in requested]
    for job in selected:
        side, _, clock = job["id"].split("-")
        if (job["fixture"] != "bench_" + side.lower() or job["timestep"] != (.001 if clock == "1ms" else .002)
                or job["foot_path"]["tracking_mode"] != "coordinated"
                or job["foot_path"]["support_coverage"] != "all" or "source_startup" not in job):
            raise ValueError("Require exact dt/side coordinated benches with startup and all-knot support")
    return dict(format_version="functional_architecture_diagnostics_v1", config=str(config),
        config_sha256=hashlib.sha256(config_bytes).hexdigest(), jobs=selected,
        limits=dict(wall_s=1800, rss_bytes=2 * 1024**3, blas_threads=1, workers=1, retries=0),
        synthetic_input=dict(root_z_m=.0001, duration_s=.1, native_clock_samples={"1ms": 100, "2ms": 50},
            joints="fixed exact fixture seed", target="initial measured source frame", geometry="real, unmocked",
            path_spec="FootPathSpec defaults, tracking_mode=coordinated, support_coverage=all; expanded in receipt"),
        historical_anchor=dict(file_count=OLD_ANCHOR[0], bytes=OLD_ANCHOR[1], aggregate_sha256=OLD_ANCHOR[2]),
        native_steps=0, native_episodes=0, training=False, old_campaign_closed=True, approval_created=False, scope=SCOPE)


def failure_comparison(exact, coordinated):
    return dict(exact_raw_root_rejected_at_reference=not exact.feasible and (exact.failure or {}).get("stage") == "reference",
        coordinated_accepted=coordinated.feasible is True,
        classification="COORDINATED_ACCEPTED" if coordinated.feasible else "COORDINATED_REJECTED",
        native_proof=False)


def accepted_metrics(sample, incoming_rates, indices, dt):
    rates = [float(sample.qd_ref[i]) for i in indices]
    residuals = sample.metadata["raw_root_reference_residuals"].values()
    return dict(rate_max_rad_s=max(map(abs, rates), default=0.),
        acceleration_max_rad_s2=max((abs(rate - incoming_rates[i]) / dt for rate, i in zip(rates, indices)), default=0.),
        residual_position_max_m=max((r["position_m"] for r in residuals), default=0.),
        residual_rotation_max_rad=max((r["rotation_rad"] for r in residuals), default=0.),
        governor_lag_m=sample.metadata["governor_lag_m"], governor_lag_rad=sample.metadata["governor_lag_rad"],
        governor_speed_m_s=math.hypot(*sample.governor_state.root_velocity_world[:3]),
        governor_speed_rad_s=math.hypot(*sample.governor_state.root_velocity_world[3:]),
        governor_acceleration_m_s2=math.hypot(*sample.metadata["proposed_root_acceleration_world"][:3]),
        governor_acceleration_rad_s2=math.hypot(*sample.metadata["proposed_root_acceleration_world"][3:]))


def synthetic_stress(job, budget):
    import numpy as np
    from boulder_v1 import foot_planning as p
    from boulder_v1.contact_ik import FootReferenceWorkspace
    from boulder_v1.geometry_preflight import contact_pairs
    from boulder_v1.schema import Limb
    from scripts.functional_climbing_support import build_exact_fixture, value, value_sha

    b = build_exact_fixture(job)
    limb, dt = Limb(job["moves"][0][0]), job["timestep"]
    spec = p.FootPathSpec(tracking_mode="coordinated", support_coverage="all")
    spec.validate(dt)
    initial = p.initialize_coordinated_foot_reference(b.model, b.seed, b.seed, np.zeros(b.model.nv), measured_time_s=0.)
    pairs, workspace = contact_pairs(b.model, b.scene.start_configuration), FootReferenceWorkspace(b.model)
    indices = b.model.jnt_dofadr[b.model.actuator_trnid[:, 0]]

    def coordinated(measured, state, t):
        budget.check()
        return p.sample_coordinated_foot_reference(b.model, measured, state.q_ref, state.qd_ref, limb,
            initial.foot_anchors[limb], b.seed, dt=dt, spec=spec, state=state, allowed_pairs=pairs,
            workspace=workspace, measured_time_s=t, reference_time_s=t)

    abrupt = b.seed.copy()
    abrupt[2] += .0001
    budget.check()
    exact = p.sample_world_foot_reference(b.model, abrupt, initial.q_ref, initial.qd_ref, limb,
        initial.foot_anchors[limb], b.seed, dt=dt, allowed_pairs=pairs, workspace=workspace,
        measured_time_s=dt, reference_time_s=dt)
    governed = coordinated(abrupt, initial, dt)
    state, samples, failure = initial, [], None
    count = round(.1 / dt)
    for tick in range(1, count + 1):
        measured = b.seed.copy()
        blend, _ = p.minimum_jerk(tick * dt, .1)
        measured[2] += .0001 * blend
        sampled = coordinated(measured, state, tick * dt)
        if not sampled.feasible:
            failure = dict(tick=tick, measured_qpos=value(measured), incoming_state=value(state), sample=value(sampled))
            break
        metrics = accepted_metrics(sampled, state.qd_ref, indices, dt)
        samples.append(dict(tick=tick, measured_time_s=tick * dt, **metrics))
        state = sampled.governor_state
        if state.foot_anchors != initial.foot_anchors or state.anchor_root_qpos != initial.anchor_root_qpos:
            raise ValueError("Synthetic reference recaptured fixed anchors")
    return dict(job_id=job["id"], scope=SCOPE, synthetic_inputs=True, real_geometry=True, native_steps=0,
        native_episodes=0, training=False, dt_s=dt, duration_s=.1, root_z_amplitude_m=.0001,
        measurement_law="seed qpos with z += 0.0001 * minimum_jerk(t, 0.1); all joints fixed",
        seed_qpos=value(b.seed), fixture_inputs_sha256=value_sha(b.inputs),
        model_xml_sha256=b.inputs["model_xml_sha256"], path_spec=asdict(spec), initial_state=value(initial),
        abrupt_step=dict(exact=value(exact), coordinated=value(governed), comparison=failure_comparison(exact, governed)),
        expected_samples=count, accepted_samples=len(samples), all_accepted=len(samples) == count,
        accepted_metrics=samples, maxima={key: max(row[key] for row in samples) for key in metrics} if samples else {},
        stance_anchors_unchanged=state.foot_anchors == initial.foot_anchors,
        first_failure=failure, final_state=value(state), native_proof=False)


def archive_diagnostics(budget):
    import mujoco
    import numpy as np
    from boulder_v1 import foot_planning as p
    from boulder_v1.contact_geometry import Frame
    from boulder_v1.geometry_preflight import assess_pose_clearance_envelope, contact_pairs
    from boulder_v1.schema import Limb
    from scripts.functional_climbing_support import file_sha, read_json, value

    rows = {}
    handoff_spec = p.FootPathSpec(tracking_mode="coordinated", support_coverage="all")
    for name, limb in (("refinement-1", Limb.LEFT_FOOT), ("RF-bench-2ms", Limb.RIGHT_FOOT)):
        budget.check()
        path = OLD / "generations/0001/jobs" / name / "functional-evidence.json"
        evidence = read_json(path)
        inputs, incoming = evidence["fixture_inputs"], evidence["moves"][0]["incoming_reference"]
        xml = inputs["mjcf_xml"]
        if hashlib.sha256(xml.encode()).hexdigest() != inputs["model_xml_sha256"]:
            raise ValueError("Archived XML hash mismatch")
        model = mujoco.MjModel.from_xml_string(xml)
        first = evidence["moves"][0]["underlying_result"]["sparse_path_samples"][0]
        reference, velocity = np.asarray(incoming["qpos"]), np.asarray(first["qd_ref"])
        if not np.array_equal(reference, first["q_ref"]) or not np.array_equal(velocity, np.zeros(model.nv)):
            raise ValueError("Archived incoming zero reference-rate provenance mismatch")
        boundary = evidence["literal_after_source"]
        measured, t = np.asarray(boundary["qpos"]), boundary["time_s"]
        pairs = contact_pairs(model, {Limb(l): h for l, h in incoming["contact_intent"].items()})
        state = p.initialize_coordinated_foot_reference(model, measured, reference, velocity, measured_time_s=t)
        sample = p.sample_coordinated_foot_reference(model, measured, reference, velocity, limb,
            state.foot_anchors[limb], reference, dt=.002, spec=handoff_spec,
            state=state, allowed_pairs=pairs, measured_time_s=t, reference_time_s=t)
        row = dict(evidence_path=str(path.relative_to(ROOT)), evidence_sha256=file_sha(path),
            model_xml_sha256=inputs["model_xml_sha256"], scope="ONE literal boundary, no interpolation or restored owner/history",
            incoming_rate_source="actual first sparse qd_ref; verified zero and matching incoming q_ref, NOT physical qvel",
            time_s=t, path_spec=asdict(handoff_spec), measured_qpos=value(measured),
            initial_state=value(state), source_handoff=value(sample))
        raw = evidence["moves"][0]["underlying_result"]
        terminal, measured = raw["terminal_observation"], np.asarray(evidence["literal_end"]["qpos"])
        if not np.array_equal(measured, terminal["qpos"]):
            raise ValueError("Archived literal end differs from underlying terminal pose")
        budget.check()
        if limb == Limb.LEFT_FOOT:
            spec, metadata = p.FootPathSpec(**raw["request"]["path"]), raw["path_plans"][-1]["metadata"]
            begin, target = (Frame(**metadata["knots"][key]) for key in ("source", "target"))
            lift, _, _ = p.foot_path_frames(begin, target, spec, dt=.002)
            start = next(e["time_s"] for e in raw["events"] if e.get("phase") == "LIFT")
            index = round((terminal["time_s"] + .002 - start - spec.bridge_s) / .002) - 1
            nominal = np.asarray(terminal["q_ref"]).copy()
            nominal[:7] = metadata["measured_root_qpos"]
            witness = p.sample_world_foot_reference(model, measured, terminal["q_ref"], terminal["qd_ref"],
                limb, lift[index], nominal, dt=.002, allowed_pairs=pairs)
            row["terminal_motor_witness"] = dict(time_s=terminal["time_s"], desired_frame=value(lift[index]),
                path_index=index, sample=value(witness), incoming_q_ref=terminal["q_ref"], incoming_qd_ref=terminal["qd_ref"])
        else:
            row["terminal_measured_geometry"] = dict(time_s=evidence["literal_end"]["time_s"],
                measured_qpos=value(measured), report=assess_pose_clearance_envelope(model, measured, pairs,
                    numeric_uncertainty_m=0.).to_dict())
            seed = np.asarray(inputs["seed_qpos"])
            row["source_envelopes"] = {label: assess_pose_clearance_envelope(model, seed, pairs,
                root_translation_error_m=bound, root_rotation_error_rad=0., hinge_error_bounds_rad=0.).to_dict()
                for label, bound in (("nominal_zero_error", 0.), ("root_20mm_stress", .02))}
        rows[name] = row
    return dict(boundaries=rows, scope=SCOPE, native_steps=0, native_episodes=0, history_restored=False)


def summarize(receipts, requested, *, errors, sources_unchanged, old_unchanged, witnesses_complete):
    gaps = [f"{name}: {gap}" for name, row in receipts.items() for gap in row.get("gaps", [])]
    complete = (not errors and sources_unchanged and old_unchanged and witnesses_complete
        and set(receipts) == set(requested) and all(row.get("complete") is True for row in receipts.values()))
    return dict(complete=complete, status="DIAGNOSTICS_COMPLETE_BLOCKED" if complete and gaps else
        "DIAGNOSTICS_COMPLETE" if complete else "FAILED_CLOSED", errors=errors, gaps=gaps,
        jobs={name: dict(complete=row.get("complete") is True,
            nominal_reference_feasible=row.get("nominal_reference_feasible") is True,
            native_dispatch_ready=row.get("native_dispatch_ready") is True, gaps=row.get("gaps", []))
            for name, row in receipts.items()},
        native_budget_request_ready=bool(complete and receipts and not gaps
            and all(row.get("native_dispatch_ready") is True for row in receipts.values())),
        native_steps=0, native_episodes=0, training=False, old_campaign_closed=True, approval_created=False,
        sources_unchanged=sources_unchanged, old_campaign_unchanged=old_unchanged, native_verified=False, scope=SCOPE)


def run(request, output):
    from scripts.run_reliability_tests import (guard_child_processes, install_guards, install_io_fence, source_hashes)

    output = checked_output(output)
    sys.dont_write_bytecode = True
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    guards = install_guards()
    install_io_fence(guards, OLD)
    guard_child_processes(guards)
    # The shared fence protects OLD; this tighter fence permits no other output writes.
    def only_diagnostics(event, args):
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
                guards.deny(f"write outside new diagnostic directory {path}")
    sys.addaudithook(only_diagnostics)
    from scripts.functional_climbing_support import ResourceBudget, file_sha, preflight_job, read_json, write_json

    output.mkdir(exist_ok=False)
    started, receipts, errors, budget, witnesses = time.monotonic(), {}, [], None, False
    before, old_before = source_hashes(), inventory(OLD)
    write_json(output / "sources-before.json", dict(files_sha256=before, config_sha256=request["config_sha256"]))
    write_json(output / "preservation-before.json", old_before)
    try:
        if (old_before["file_count"], old_before["bytes"], old_before["aggregate_sha256"]) != OLD_ANCHOR:
            raise ValueError("Closed campaign does not match the required preservation anchor")
        if file_sha(request["config"]) != request["config_sha256"]:
            raise ValueError("Config changed after planning")
        seal = read_json(OLD / "seals/0003.json")
        links = {"manifest": "manifest.json", "approval": "approval.json", "ledger": "execution.json", "report": "reports/0003.json"}
        for key, path in links.items():
            # The original operator approval is raw JSON, not a checksummed payload.
            if key != "approval":
                read_json(OLD / path)
            if seal[key + "_sha256"] != old_before["files_sha256"][path]:
                raise ValueError(f"Historical seal {key} link mismatch")
        if seal["ledger_sha256"] != OLD_LEDGER:
            raise ValueError("Historical closed ledger hash mismatch")
        write_json(output / "historical-links.json", dict(verified_links=links, ledger_sha256=OLD_LEDGER,
            current_source_manifest_verification_applied=False, scope="historical payloads/links only; inventory anchors all archived bytes"))
        with ResourceBudget(wall_s=1800., rss_gib=2.) as budget, ExitStack() as stack:
            from boulder_v1 import climbing_skills, static_control
            for owner, name in ((climbing_skills.NativeClimbingSession, "initialize"),
                    (climbing_skills.NativeClimbingSession, "move"), (climbing_skills, "execute_static_hold"),
                    (static_control, "execute_static_hold")):
                stack.enter_context(patch.object(owner, name, side_effect=lambda *a, **k: guards.deny("execution owner")))
            for job in request["jobs"]:
                budget.stage = job["id"]
                budget.check()
                receipts[job["id"]] = preflight_job(job, output=output / (job["id"] + "-preflight.json"), budget=budget)
                budget.check()
                if receipts[job["id"]].get("complete") is not True or guards.violations:
                    raise RuntimeError(f"Incomplete/guarded preflight: {job['id']}")
                write_json(output / (job["id"] + "-synthetic.json"), synthetic_stress(job, budget))
            budget.stage = "single_literal_archive_boundaries"
            write_json(output / "archive-diagnostics.json", archive_diagnostics(budget))
            witnesses = True
            budget.check()
    except BaseException as error:
        errors.append(f"{type(error).__name__}: {error}")
    after, old_after = {}, {}
    try:
        after, old_after = source_hashes(), inventory(OLD)
    except BaseException as error:
        errors.append(f"Final preservation scan failed: {type(error).__name__}: {error}")
    write_json(output / "sources-after.json", dict(files_sha256=after))
    write_json(output / "preservation-after.json", old_after)
    if guards.violations:
        errors.append("Nonphysical guard violation; diagnostic results cannot be released")
    if budget is not None and budget.exceeded:
        errors.append(budget.exceeded)
    if before != after or old_before != old_after:
        errors.append("Source freeze or closed-campaign preservation changed; no diagnostic release")
    summary = summarize(receipts, [j["id"] for j in request["jobs"]], errors=errors,
        sources_unchanged=before == after, old_unchanged=old_before == old_after, witnesses_complete=witnesses)
    summary.update(request=request, wall_s=time.monotonic() - started, guard_violations=guards.violations,
        guard_coverage=guards.coverage, resources=budget.metrics() if budget else None)
    summary["artifacts_sha256"] = {p.name: file_sha(p) for p in output.iterdir() if p.is_file()}
    write_json(output / "summary.json", summary)
    return 0 if summary["complete"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/functional_climbing_engineering_v2.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", nargs="+", choices=BENCHES)
    args = parser.parse_args(argv)
    if args.run and args.output is None:
        parser.error("--run requires --output pointing to a new diagnostic directory")
    request = plan(args.config, args.jobs)
    if args.plan:
        print(json.dumps(request, sort_keys=True, indent=2))
        return 0
    return run(request, args.output)


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    raise SystemExit(main())
