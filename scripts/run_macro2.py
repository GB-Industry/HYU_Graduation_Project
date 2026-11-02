#!/usr/bin/env python3
"""Approved serial Macro 2 jobs; one ledger, frozen sources and no implicit retry."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import macro2_budget as account


def checked_tests():
    from scripts.run_reliability_tests import install_guards, install_io_fence, guard_child_processes
    guards = install_guards()
    install_io_fence(guards)
    guard_child_processes(guards)
    import unittest
    names = ("tests.test_macro2_baseline", "tests.test_motor_skill", "tests.test_motor_env", "tests.test_macro2_budget")
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return dict(complete=result.wasSuccessful() and not result.skipped and not guards.violations,
        tests_run=result.testsRun, failures=[(str(t), m) for t, m in result.failures],
        errors=[(str(t), m) for t, m in result.errors], skips=result.skipped,
        guard_violations=guards.violations, native_execution=False, training=False)


def baseline(job, budget):
    import mujoco
    import numpy as np
    from unittest.mock import patch
    from boulder_v1.climbing_skills import NativeClimbingSession
    from boulder_v1.natural_climbing import make_natural_fixture, execute_natural_move
    from boulder_v1.static_control import StaticStartupSpec
    from boulder_v1.static_state import _integration_state
    from scripts.functional_climbing_support import SparseRecorder, value, _foot_lifecycle, _owner_ready
    from scripts.validate_morphology_envelope import _capture_valid
    from scripts.validate_natural_climbing import valid_hand_peel
    from scripts.ppo_pilot_support import PilotEnv
    from scripts.validate_climbing_skills import _AuditSession
    from scripts.evaluation_support import QualityMeter
    bundle = make_natural_fixture(timestep=job["config"]["dt"])
    session = NativeClimbingSession.__new__(NativeClimbingSession)
    session._bind(*bundle, foot_reference_mode="stock", execution_mode="training", keep_samples=False,
        allocation_mode="constrained", source_startup=StaticStartupSpec())
    budget.charge("episodes")
    budget.charge("evaluation")
    model, data = session.model, session.data
    recorder, audit, meter = SparseRecorder(session), _AuditSession(session), QualityMeter(session)
    moves, boundaries = [], []
    dense = []
    command_state = {}
    from boulder_v1 import single_hand, foot_transfer, static_control
    def tap(original):
        def compute(m, d, target, *args, **kwargs):
            command = original(m, d, target, *args, **kwargs)
            if m is model and d is data:
                pose = d.qpos.copy()
                joints = m.actuator_trnid[:, 0]
                for joint in joints:
                    pose[m.jnt_qposadr[joint]] = target[m.joint(int(joint)).name]
                command_state.update(qref=pose, torque=np.asarray(command.commanded_Nm))
            return command
        return compute
    original_step = mujoco.mj_step
    def dense_step(m, d):
        if m is model and d is data and command_state:
            dense.append((float(d.time), command_state["qref"].copy(), command_state["torque"].copy()))
        return original_step(m, d)
    initial, final, error = None, None, None
    recorder.capture()
    with ExitStack() as stack:
        for module in (single_hand, foot_transfer, static_control):
            stack.enter_context(patch.object(module, "compute_pose_control", tap(module.compute_pose_control)))
        stack.enter_context(patch.object(mujoco, "mj_step", dense_step))
        stack.enter_context(PilotEnv._audit_native(audit))
        stack.enter_context(patch.object(mujoco, "mj_step", recorder.tap(mujoco.mj_step)))
        try:
            with meter.observe("source"):
                source = session.initialize()
            if source["success"]:
                initial = session.measure()
                from boulder_v1.schema import Limb
                for index, (name, target) in enumerate(bundle[-1]["route"]):
                    recorder.boundary(index, limb=name, target=target)
                    before, incoming = tuple(_integration_state(model, data)), session.reference
                    with meter.observe("actions", moving_limb=Limb(name)):
                        move = execute_natural_move(session, Limb(name), target)
                        meter.record_completion(dict(readiness=move.get("readiness"), transfer_success=move["success"]))
                    boundaries.append(dict(initial_exact=before == move["initial_integration_state"],
                        final_exact=tuple(_integration_state(model, data)) == move["final_integration_state"],
                        reference_exact=incoming is move["incoming_reference"]))
                    moves.append(move)
                    if not move["success"]:
                        break
            if session.initialized:
                final = session.measure()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    recorder.capture()
    metrics = recorder.physical_summary()
    problems = []
    for name in ("source", "actions"):
        row = metrics[name]
        for field, cap in dict(unavailable_intervals=0, clock_errors=0, warning_count_max=0,
                external_force_max_abs=0, root_actuation_max_abs=0, motor_violation_max_Nm=1e-8,
                rom_violation_max_rad=1e-8, root_linear_speed_max_m_s=.1,
                root_angular_speed_max_rad_s=.5, hinge_speed_max_rad_s=1.).items():
            if row[field] is None or row[field] > cap:
                problems.append(name + ":" + field)
        if row["compiled_limits_changed"]:
            problems.append(name + ":compiled_limits_changed")
    if audit._native_steps != audit._updates or audit._native_steps != recorder.step_calls:
        problems.append("native/fatigue mismatch")
    for move in map(value, moves):
        if not move["success"]:
            continue
        if not _owner_ready(move["readiness"], move["final_state"]["time"]):
            problems.append("readiness")
        if move["moving_limb"].endswith("FOOT"):
            if not _foot_lifecycle(move, move["moving_limb"], move["source"], move["target"]):
                problems.append("foot lifecycle")
        elif not valid_hand_peel(move) or not _capture_valid(move, move["final_contacts"], bounded=False):
            problems.append("hand capture/peel")
    rise = None if initial is None or final is None else final["pelvis_world_m"][2] - initial["pelvis_world_m"][2]
    success = (not error and not problems and len(moves) == 4 and all(m["success"] for m in moves)
        and all(all(b.values()) for b in boundaries) and rise >= .08 and final["contacts_valid"])
    result = dict(complete=error is None, physical_success=bool(success), scope="Fresh frozen-algorithm impedance ascent; no learned policy",
        error=error, problems=problems, native_steps=audit._native_steps, fatigue_updates=audit._updates,
        actual_pelvis_rise_m=rise, moves=moves, boundaries=boundaries, initial_static=session.initial_static,
        physical_metrics=metrics, quality=meter.summary(), final_measurement=final,
        teacher_scope="Dense observed legacy command references are guide material, NOT exact actions of the new motor policy")
    directory = Path(job["output"])
    recorder.save(directory, "SUCCESS" if success else "NEGATIVE", dict(timestep=job["config"]["dt"], foot_reference_mode="stock", profile=asdict(session.profile)))
    if dense:
        np.savez_compressed(directory / "legacy_command_guide.npz", time_s=np.array([r[0] for r in dense]),
            reference=np.array([r[1] for r in dense]), commanded_torque_Nm=np.array([r[2] for r in dense]))
    return value(result)


def native_probe(job, budget):
    import numpy as np
    from boulder_v1.motor_env import MotorEnv, MotorInitializationError
    from boulder_v1.motor_skill import MotorSkillSpec
    from boulder_v1.schema import ClimberProfile
    from scripts.functional_climbing_support import value
    from dataclasses import replace
    config = job["config"]
    cases = []
    for dt in config.get("clocks", [.002, .001]):
        profile = ClimberProfile("baseline")
        if config.get("longer"):
            profile = replace(profile, name="known_longer_regression", upper_arm_length=profile.upper_arm_length * 1.05,
                forearm_length=profile.forearm_length * 1.05, thigh_length=profile.thigh_length * 1.05, shin_length=profile.shin_length * 1.05)
        budget.charge("evaluation")
        env = MotorEnv(budget=budget, profile=profile, spec=MotorSkillSpec(timestep_s=dt),
            mode=config.get("mode", "hold"), record_intervals=True)
        rows, error = [], None
        started = time.monotonic()
        try:
            obs, info = env.reset(seed=101)
            for index in range(config.get("decisions", 100)):
                action = np.zeros(26)
                obs, reward, terminated, truncated, info = env.step(action)
                rows.append(dict(index=index, reward=reward, info=value(info)))
                if terminated or truncated:
                    break
        except MotorInitializationError as exc:
            error, info = str(exc), exc.summary
        except Exception as exc:
            error, info = f"{type(exc).__name__}: {exc}", dict(traceback=traceback.format_exc())
        cases.append(dict(dt_s=dt, profile=profile.to_dict(), error=error, final_info=value(info),
            decisions=rows, elapsed_wall_s=time.monotonic() - started,
            native_time_s=float(env.data.time), events=getattr(env, "events", [])))
    return dict(complete=True, scope="New native motor-owner probe; HOLD is not ascent qualification", cases=cases,
        all_hold_success=all(c["error"] is None and c["final_info"].get("hold_success") for c in cases))


def worker(job):
    if job["sources"] != account.sources():
        raise ValueError("Frozen job sources changed")
    budget = account.WorkerBudget(job)
    result = None
    try:
        if job["kind"] == "check":
            result = checked_tests()
        else:
            with budget.native_guard():
                result = baseline(job, budget) if job["kind"] == "baseline" else native_probe(job, budget)
        result.update(actual_resources=budget.actual, sources_unchanged=job["sources"] == account.sources())
        account.write(Path(job["output"]) / "result.json", result)
    except BaseException as exc:
        account.write(Path(job["output"]) / "worker_failure.json", dict(error=f"{type(exc).__name__}: {exc}",
            actual_resources=budget.actual, traceback=traceback.format_exc()))
        raise
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--kind", choices=("check", "baseline", "native"))
    parser.add_argument("--dt", type=float, choices=(.001, .002), default=.002)
    parser.add_argument("--mode", choices=("hold", "route"), default="hold")
    parser.add_argument("--longer", action="store_true")
    parser.add_argument("--decisions", type=int, default=100)
    args = parser.parse_args()
    if args.worker:
        return worker(json.loads(args.worker.read_text()))
    if args.kind is None:
        parser.error("--kind is required for dispatch")
    quota = {name: 0 for name in account.COUNTERS}
    config = dict(dt=args.dt, mode=args.mode, longer=args.longer, decisions=args.decisions)
    if args.kind == "baseline":
        quota.update(episodes=1, evaluation=1, native_intervals=60000)
        cap = 1800
    elif args.kind == "native":
        config["clocks"] = [args.dt] if args.mode != "hold" else [.002, .001]
        n = len(config["clocks"])
        quota.update(episodes=n, evaluation=n, policy_decisions=args.decisions * n,
            native_intervals=n * (2000 + args.decisions * 20))
        cap = 600
    else:
        cap = 300
    job = account.reserve(args.kind, config, quota, cap)
    result = account.supervise(job, [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(Path(job["output"]) / "request.json")])
    print(json.dumps({key: result[key] for key in ("id", "state", "output", "resources")}, indent=2))
    return 0 if result["state"] == "finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
