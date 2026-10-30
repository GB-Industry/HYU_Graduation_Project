#!/usr/bin/env python3
"""Fresh natural-movement validation under the renewed local authority.

One supervised worker, write-ahead attempts, fixed source/configuration snapshots,
no replacement of prior evidence. Checks install non-stepping/actor/I/O guards
before application imports. Native success and visual naturalness are separate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts import validate_functional_climbing as receipts

ROOT = receipts.ROOT
DEVELOPMENT = ROOT / "outputs/natural-climbing-v1"


def valid_hand_peel(move):
    """Require measured separation before crediting three-point support."""
    events = move.get("events", [])
    release = [e for e in events if e.get("event") == "RELEASED"]
    separated = [e for e in events if e.get("event") == "SOURCE_SEPARATED"]
    support = [e for e in events if e.get("phase") == "THREE_POINT"]
    if len(release) != 1 or len(separated) != 1 or len(support) != 1:
        return False
    r, s, t = release[0], separated[0], support[0]
    return (s.get("limb") == move["moving_limb"] and s.get("source") == move["source"]
        and type(s.get("applied_contact_count")) is int and s["applied_contact_count"] == 0
        and type(s.get("endpoint_gap_m")) in (float, int) and math.isfinite(s["endpoint_gap_m"]) and s["endpoint_gap_m"] > .0002
        and r["step"] < s["step"] == t["step"] and r["time_s"] < s["time_s"] == t["time_s"]
        and math.isclose(s["time_s"] - r["time_s"], (s["step"] - r["step"]) * move["dt_s"], abs_tol=1e-8))


def profiles(name):
    from dataclasses import replace
    from boulder_v1.schema import ClimberProfile
    base = ClimberProfile("baseline")
    if name == "baseline":
        return base
    return replace(base, name="longer", upper_arm_length=1.05 * base.upper_arm_length,
        forearm_length=1.05 * base.forearm_length, thigh_length=1.05 * base.thigh_length, shin_length=1.05 * base.shin_length)


def run_worker(request):
    config, directory = request["config"], Path(request["output"])
    authority_path = DEVELOPMENT / "authorization.json"
    if receipts.file_sha(authority_path) != request["authorization_sha256"]:
        raise ValueError("Natural movement authority changed")
    journal = receipts.read_receipt(DEVELOPMENT / "journal.json")
    matching = [a for a in journal["attempts"] if a["output"] == str(directory)]
    if (len(matching) != 1 or matching[0]["state"] != "running" or matching[0]["kind"] != request["kind"]
            or matching[0]["request_sha256"] != receipts.file_sha(directory / "request.json")):
        raise ValueError("Worker requires its exact write-ahead attempt")
    if request["sources"] != receipts.source_hashes():
        raise ValueError("Frozen natural-movement source changed before worker")
    if request["kind"] == "render":
        from scripts.run_reliability_tests import install_guards
        guards = install_guards()
        import imageio_ffmpeg
        allowed = {Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve(), Path("/usr/bin/ffprobe").resolve()}
        def display_children(event, args):
            if event == "subprocess.Popen" and Path(args[0]).resolve() not in allowed:
                guards.deny("Non-display child in offline render")
        sys.addaudithook(display_children)
        from scripts.render_skill_sequence import render_sequence
        report = render_sequence(config["input"], directory / (config["view"] + ".mp4"),
            scene_only=True, view=config["view"])
        unchanged = request["sources"] == receipts.source_hashes()
        receipts.write_json(directory / "result.json", dict(complete=unchanged and not guards.violations,
            physical_success=False, visual_naturalness_verified=False, native_steps=0, native_episodes=0,
            sources_unchanged=unchanged, guard_violations=guards.violations, guard_coverage=guards.coverage,
            scope="Offline literal saved-state display; only FFmpeg/ffprobe child executables allowed. No physics or force refresh.",
            display=report))
        return
    guards = None
    if request["kind"] == "check":
        from scripts.run_reliability_tests import install_guards, install_io_fence, guard_child_processes
        guards = install_guards()
        install_io_fence(guards)
        guard_child_processes(guards)
        install_io_fence(guards, ROOT / "outputs/macro1-autonomous-local-v1")
        if config.get("tests"):
            import unittest
            suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_natural_climbing")
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            receipts.write_json(directory / "result.json", dict(complete=result.wasSuccessful(), tests_run=result.testsRun,
                failures=[(str(test), message) for test, message in result.failures],
                errors=[(str(test), message) for test, message in result.errors], guard_violations=guards.violations,
                native_steps=0, native_episodes=0, physical_success=False))
            if not result.wasSuccessful():
                raise ValueError("Guarded natural-movement tests failed")
            return
    import mujoco
    import numpy as np
    from dataclasses import asdict
    from unittest.mock import patch
    from boulder_v1.climbing_skills import NativeClimbingSession
    from boulder_v1.natural_climbing import make_natural_fixture, execute_natural_move, NaturalMotionSpec, visible_wall_clearance
    from boulder_v1.static_state import _integration_state, initialize_static_reference
    from boulder_v1.static_control import StaticStartupSpec, assess_static_startup
    from boulder_v1.geometry_preflight import inspect_pose_geometry, contact_pairs
    from scripts.functional_climbing_support import SparseRecorder, NativeStepTiming, value
    from scripts.evaluation_support import QualityMeter
    from scripts.ppo_pilot_support import PilotEnv
    from scripts.validate_climbing_skills import _AuditSession

    bundle = make_natural_fixture(profiles(config["profile"]), config["dt"], fixture=config["fixture"])
    model, data, scene, profile, seed, inputs = bundle
    geometry = inspect_pose_geometry(model, seed, contact_pairs(model, scene.start_configuration))
    visual = mujoco.MjData(model)
    visual.qpos[:] = seed
    mujoco.mj_kinematics(model, visual)
    source_wall = visible_wall_clearance(model, visual, scene)
    if request["kind"] == "check":
        scratch = mujoco.MjData(model)
        reference, manager = initialize_static_reference(model, scratch, scene, profile, seed, scene.start_configuration)
        startup = assess_static_startup(model, scratch, scene, profile, reference, manager, spec=StaticStartupSpec())
        result = dict(complete=True, native_steps=0, native_episodes=0, physical_success=False,
            source_geometry=geometry.to_dict(), geometric_source_reference_constructed=True,
            visible_wall_clearance_m=source_wall,
            source_startup=startup,
            inputs=inputs, guard_violations=guards.violations, scope="NONPHYSICAL source construction, not executed movement")
        if config["policy"] == "natural":
            from boulder_v1.schema import Limb
            from boulder_v1.transfers import TransferRequest
            from boulder_v1.natural_climbing import plan_natural_transfer
            limb, target = inputs["route"][0]
            limb = Limb(limb)
            contacts = dict(reference.contact_intent)
            request_plan = TransferRequest(limb, contacts[limb], target, contacts,
                support_contacts={l: h for l, h in contacts.items() if l != limb})
            _, result["first_movement_plan"] = plan_natural_transfer(model, scratch, scene, profile,
                reference, manager, request_plan)
        if config.get("preview"):
            import imageio.v3 as imageio
            scratch.qpos[:] = seed
            mujoco.mj_forward(model, scratch)
            camera = mujoco.MjvCamera()
            camera.lookat[:] = (0., -.25, 1.2)
            camera.distance, camera.azimuth, camera.elevation = 3.2, 135., -8.
            with mujoco.Renderer(model, height=720, width=960) as renderer:
                renderer.update_scene(scratch, camera)
                imageio.imwrite(directory / "NONPHYSICAL-source.png", renderer.render())
        result["sources_unchanged"] = request["sources"] == receipts.source_hashes()
        result["complete"] &= result["sources_unchanged"]
        receipts.write_json(directory / "result.json", value(result))
        return
    if not geometry.feasible:
        raise ValueError("Source geometry rejected: " + geometry.reason)
    if source_wall < .001:
        raise ValueError("Source visible rig intersects/crosses wall")
    session = NativeClimbingSession.__new__(NativeClimbingSession)
    session._bind(*bundle, foot_reference_mode="stock", execution_mode="training", keep_samples=False,
        allocation_mode="legacy" if config["policy"] == "baseline" and config["fixture"] == "historical" else "constrained",
        source_startup=StaticStartupSpec())
    recorder, audit, meter = SparseRecorder(session), _AuditSession(session), QualityMeter(session)
    timing = NativeStepTiming(mujoco.mj_step)
    minimum_visual_wall = source_wall
    def visual_tap(original):
        def step(owned_model, owned_data, *args, **kwargs):
            nonlocal minimum_visual_wall
            result = original(owned_model, owned_data, *args, **kwargs)
            if owned_model is model and owned_data is data:
                visual.qpos[:] = data.qpos
                mujoco.mj_kinematics(model, visual)
                minimum_visual_wall = min(minimum_visual_wall, visible_wall_clearance(model, visual, scene))
                if minimum_visual_wall < 0.:
                    raise ValueError("Visible rig crossed wall at a native endpoint")
            return result
        return step
    recorder.capture()
    moves, boundaries, initial, final, error = [], [], None, None, None
    spec = NaturalMotionSpec(**config.get("motion", {}))
    try:
        with patch.object(mujoco, "mj_step", timing), PilotEnv._audit_native(audit), patch.object(mujoco, "mj_step", recorder.tap(mujoco.mj_step)), \
                patch.object(mujoco, "mj_step", visual_tap(mujoco.mj_step)):
            with meter.observe("source"):
                source = session.initialize()
            recorder.capture()
            if source["success"]:
                initial = session.measure()
                from boulder_v1.schema import Limb
                for index, (name, target) in enumerate(inputs["route"]):
                    limb = Limb(name)
                    recorder.boundary(index, limb=name, target=target)
                    incoming = session.reference
                    before = tuple(_integration_state(model, data))
                    timing.phase = "actions"
                    with meter.observe("actions", moving_limb=limb):
                        move = execute_natural_move(session, limb, target, policy=config["policy"], spec=spec)
                        meter.record_completion(dict(readiness=move.get("readiness"), transfer_success=move["success"]))
                    after = tuple(_integration_state(model, data))
                    boundaries.append(dict(move_index=index, initial_state_equal=before == move["initial_integration_state"],
                        final_state_equal=after == move["final_integration_state"], reference_identity=incoming is move["incoming_reference"]
                            and (not moves or incoming is moves[-1]["final_reference"]),
                        initial_time_s=before[0], final_time_s=after[0]))
                    moves.append(move)
                    recorder.capture()
                    if not move["success"]:
                        break
            if session.initialized:
                final = session.measure()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    recorder.capture()
    metrics = recorder.physical_summary()
    problems = []
    for phase in ("source", "actions"):
        m = metrics[phase]
        if m["unavailable_intervals"] or m["clock_errors"] or m["compiled_limits_changed"]:
            problems.append(phase + ": incomplete/changed physical measurements")
        for key, cap in (("root_linear_speed_max_m_s", .1), ("root_angular_speed_max_rad_s", .5), ("hinge_speed_max_rad_s", 1.),
                ("motor_violation_max_Nm", 1e-8), ("rom_violation_max_rad", 1e-8), ("external_force_max_abs", 0.),
                ("root_actuation_max_abs", 0.), ("warning_count_max", 0.)):
            if m[key] is not None and m[key] > cap:
                problems.append(phase + ": " + key)
    if audit._native_steps != audit._updates or audit._native_steps != recorder.step_calls:
        problems.append("Native/fatigue/recorder interval mismatch")
    if not all(all(b[k] for k in ("initial_state_equal", "final_state_equal", "reference_identity")) for b in boundaries):
        problems.append("Movement boundary changed integration/reference state")
    gain = None if initial is None or final is None else final["pelvis_world_m"][2] - initial["pelvis_world_m"][2]
    goal = {limb.value: hold for limb, hold in scene.start_configuration.items()}
    goal.update(dict(inputs["route"]))
    from scripts.functional_climbing_support import _owner_ready, _foot_lifecycle
    from scripts.validate_morphology_envelope import _capture_valid
    for move in moves:
        if not move["success"]:
            continue
        raw = value(move)
        if not _owner_ready(raw.get("readiness"), raw["final_state"]["time"]):
            problems.append("Missing measured final movement readiness")
        limb = raw["moving_limb"]
        if limb.endswith("FOOT"):
            if not _foot_lifecycle(raw, limb, raw["source"], raw["target"]):
                problems.append("Incomplete native foot lifecycle")
            absent = False
            for change in raw.get("source_contact_changes", []):
                if absent and change["contact_count"]:
                    problems.append("Actual source recontact after observed separation")
                absent = absent or change["contact_count"] == 0
        else:
            if (raw.get("whole_body") or {}).get("reach_root_target") is not None and not valid_hand_peel(raw):
                problems.append("Missing measured palm separation before three-point support")
            # Fatigue evolves during settling: final capacity is NOT capture
            # capacity. Geometry/events remain unchanged; validate each decision
            # against the actual capacity recorded at its own activation epoch.
            decisions = (raw.get("capture") or {}).get("post_activation_decisions") or {}
            valid = _capture_valid(raw, raw["final_contacts"], bounded=False)
            valid &= set(decisions) == {l for l in raw["final_contacts"] if l.endswith("HAND")}
            valid &= all(d.get("maintain") is True and d.get("effective_capacity", 0.) > 0.
                and 0 <= d.get("required_load", -1.) <= d["effective_capacity"]
                and math.isclose(d.get("utilization", -1.), d["required_load"] / d["effective_capacity"], abs_tol=1e-8)
                for d in decisions.values())
            valid &= (raw.get("capture") or {}).get("initial_reaction_N", math.inf) <= decisions.get(limb, {}).get("effective_capacity", -1.)
            if not valid:
                problems.append("Strict native hand capture gate failed")
    complete = error is None and session.initial_static is not None
    success = bool(complete and session.initial_static["success"] and len(moves) == len(inputs["route"])
        and all(m["success"] for m in moves) and not problems and final["contacts_valid"]
        and value(final["contacts"]) == goal and gain >= .08)
    result = dict(format_version="natural_climbing_evidence_v1", complete=complete, physical_success=success,
        visual_naturalness_verified=False, training=False, checkpoints_loaded=False,
        status="SUCCESS" if success else "INCOMPLETE_NATURAL_ASCENT", error=error,
        config=config, fixture_inputs=inputs, initial_static=session.initial_static, initial_measurement=initial,
        final_measurement=final, moves=moves, boundaries=boundaries, actual_pelvis_rise_m=gain,
        native_steps=audit._native_steps, fatigue_updates=audit._updates, physical_metrics=metrics,
        visible_wall_clearance_min_m=minimum_visual_wall,
        validation_problems=problems, quality=meter.summary(), performance=timing.snapshot(),
        scope="Fresh native execution; physical acceptance and visual naturalness are separate")
    result["sources_unchanged"] = request["sources"] == receipts.source_hashes()
    if not result["sources_unchanged"]:
        result.update(complete=False, physical_success=False, status="SOURCE_CHANGED")
    recorder.save(directory, result["status"], dict(timestep=config["dt"], foot_reference_mode="stock", profile=asdict(profile)))
    receipts.write_json(directory / "result.json", value(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--render", action="store_true")
    modes.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixture", choices=("historical", "high_reach"), default="high_reach")
    parser.add_argument("--policy", choices=("baseline", "natural"), default="natural")
    parser.add_argument("--profile", choices=("baseline", "longer"), default="baseline")
    parser.add_argument("--dt", type=float, choices=(.001, .002), default=.002)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--tests", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--view", choices=("rear", "side", "front"), default="rear")
    args = parser.parse_args()
    if args.run and (args.preview or args.tests):
        parser.error("Preview/tests are nonphysical checks, not different native protocols")
    if args.render and (args.input is None or args.preview or args.tests):
        parser.error("Offline display requires --input and does not run preview/tests")
    receipts.runtime_identity()
    if args.worker:
        run_worker(receipts.read_receipt(args.worker))
        return 0
    authority_path = DEVELOPMENT / "authorization.json"
    authority = json.loads(authority_path.read_text())
    if not authority.get("native_authorized") or not authority.get("local_compute_only"):
        raise ValueError("Require renewed explicit local development authority")
    if receipts.file_sha(ROOT / authority["prior_macro_ledger"]) != authority["prior_macro_ledger_sha256"]:
        raise ValueError("Closed prior budget changed; do not reset or edit it")
    output = receipts.checked_output(args.output)
    config = dict(fixture=args.fixture, policy=args.policy, profile=args.profile, dt=args.dt, preview=args.preview, tests=args.tests)
    if args.render:
        source = args.input.resolve()
        if not source.is_dir() or not source.is_relative_to((ROOT / "outputs").resolve()):
            raise ValueError("Offline display requires an existing local outputs recording")
        config.update(input=str(source), view=args.view)
    sources = receipts.source_hashes()
    producer = receipts.committed_producer() if args.run else receipts.git_commit()
    journal_path = DEVELOPMENT / "journal.json"
    lock = DEVELOPMENT / "execution.lock"
    with lock.open("x"):
        pass
    process = None
    try:
        journal = receipts.read_receipt(journal_path) if journal_path.exists() else dict(attempts=[], native_dispatches=0, worker_wall_s=0.)
        if any(a["state"] == "running" for a in journal["attempts"]):
            raise ValueError("Unreconciled earlier attempt; never reset its journal")
        kind = "native" if args.run else "render" if args.render else "check"
        identity = receipts.value_sha(dict(kind=kind, config=config, sources=sources))
        if any(a["identity"] == identity for a in journal["attempts"]):
            raise ValueError("Equivalent attempt already recorded; change source/protocol, not its directory name")
        output.mkdir(exist_ok=False)
        request = dict(kind=kind, config=config, output=str(output), sources=sources, producer_git=producer,
            authorization_sha256=receipts.file_sha(authority_path), started_utc=datetime.now(timezone.utc).isoformat())
        receipts.write_json(output / "request.json", request)
        entry = dict(index=len(journal["attempts"]) + 1, identity=identity, kind=kind, state="running", output=str(output),
            producer_git=producer, started_utc=request["started_utc"], request_sha256=receipts.file_sha(output / "request.json"))
        journal["attempts"].append(entry)
        journal["native_dispatches"] += int(args.run)
        receipts.write_json(journal_path, journal, exclusive=False)
        started = time.monotonic()
        with (output / "worker.log").open("x") as stream:
            process = subprocess.Popen([str(receipts.RUNTIME), "-B", str(Path(__file__).resolve()), "--worker", str(output / "request.json")],
                cwd=ROOT, env=os.environ, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            entry["pid"] = process.pid
            receipts.write_json(journal_path, journal, exclusive=False)
            from scripts.run_reliability_tests import watch_process
            limits = authority["operational_limits"]
            observed = watch_process(process, limits["native_job_wall_s"] if args.run else limits["nonphysical_job_wall_s"], limits["process_tree_rss_bytes"])
        entry.update(state="finished" if process.returncode == 0 and (output / "result.json").exists() else "failed_or_incomplete",
            resources=observed, ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic() - started)
        if (output / "result.json").exists():
            result = receipts.read_receipt(output / "result.json")
            entry.update(result_sha256=receipts.file_sha(output / "result.json"),
                physical_success=result.get("physical_success", False), complete=result.get("complete", False),
                native_steps=result.get("native_steps", 0), status=result.get("status"))
        journal["worker_wall_s"] += entry["elapsed_s"]
        receipts.write_json(journal_path, journal, exclusive=False)
        print(json.dumps(entry, indent=2))
        return 0 if entry["state"] == "finished" else 1
    except BaseException as error:
        if process is not None and process.poll() is None:
            receipts.stop_worker(process)
        if "entry" in locals() and entry["state"] == "running":
            entry.update(state="failed_or_incomplete", error=f"{type(error).__name__}: {error}",
                elapsed_s=time.monotonic() - started if "started" in locals() else 0.)
            journal["worker_wall_s"] += entry["elapsed_s"]
            receipts.write_json(journal_path, journal, exclusive=False)
        raise
    finally:
        if process is not None and process.poll() is None:
            receipts.stop_worker(process)
        lock.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
