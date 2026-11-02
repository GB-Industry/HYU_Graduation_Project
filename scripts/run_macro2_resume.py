#!/usr/bin/env python3
"""One versioned active-runtime account. No use of expired Macro 2 authority."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import active_budget as account


def tests():
    from scripts.run_reliability_tests import install_guards, install_io_fence, guard_child_processes
    guards = install_guards()
    install_io_fence(guards)
    guard_child_processes(guards)
    import unittest
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name)
        for name in ("tests.test_motor_skill", "tests.test_motor_env"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return dict(complete=result.wasSuccessful() and not result.skipped and not guards.violations,
        tests_run=result.testsRun, failures=[(str(t), m) for t, m in result.failures],
        errors=[(str(t), m) for t, m in result.errors], skips=result.skipped,
        guard_violations=guards.violations, scope="Guarded nonphysical owner contracts, not physical qualification")


def reproduce(job, budget):
    import mujoco
    import numpy as np
    from unittest.mock import patch
    from boulder_v1 import single_hand, foot_transfer, static_control
    from boulder_v1 import natural_climbing
    from boulder_v1.natural_climbing import visible_wall_clearance
    from scripts.run_macro2 import baseline
    from scripts.functional_climbing_support import value
    commands, issued = [], {}
    wall, fixture = [float("inf")], {}
    def tap(original):
        def compute(model, data, targets, *args, **kwargs):
            result = original(model, data, targets, *args, **kwargs)
            names = result.joint_names
            issued.update(data=data, pose=np.array([targets.get(n, 0.) for n in names]),
                velocity=np.array([(kwargs.get("target_velocity") or {}).get(n, 0.) for n in names]),
                ff=np.array([(kwargs.get("feedforward") or {}).get(n, 0.) for n in names]),
                torque=np.array(result.commanded_Nm))
            return result
        return compute
    # The existing verified algorithm remains unchanged; these taps observe its
    # actual pre-interval commands, not inferred sparse-display actions.
    with ExitStack() as stack:
        original_fixture = natural_climbing.make_natural_fixture
        def capture_fixture(*args, **kwargs):
            bundle = original_fixture(*args, **kwargs)
            fixture["scene"] = bundle[2]
            return bundle
        stack.enter_context(patch.object(natural_climbing, "make_natural_fixture", capture_fixture))
        for module in (single_hand, foot_transfer, static_control):
            stack.enter_context(patch.object(module, "compute_pose_control", tap(module.compute_pose_control)))
        original = mujoco.mj_step
        scratch = {}
        def step(model, data, *args, **kwargs):
            if issued.get("data") is data:
                commands.append((float(data.time), *(issued[k].copy() for k in ("pose", "velocity", "ff", "torque"))))
            result = original(model, data, *args, **kwargs)
            if id(model) not in scratch:
                scratch[id(model)] = mujoco.MjData(model)
            view = scratch[id(model)]
            view.qpos[:] = data.qpos
            mujoco.mj_kinematics(model, view)
            wall[0] = min(wall[0], visible_wall_clearance(model, view, fixture["scene"]))
            return result
        stack.enter_context(patch.object(mujoco, "mj_step", step))
        result = baseline(job, budget)
    np.savez_compressed(Path(job["output"]) / "dense_command_guide.npz",
        time_s=np.array([r[0] for r in commands]), target_position=np.array([r[1] for r in commands]),
        target_velocity=np.array([r[2] for r in commands]), feedforward_Nm=np.array([r[3] for r in commands]),
        commanded_torque_Nm=np.array([r[4] for r in commands]))
    expected = dict(LEFT_FOOT="foot_target", RIGHT_FOOT="right_foot_target", RIGHT_HAND="reach_target", LEFT_HAND="left_reach_target")
    result["final_contacts_match"] = (result.get("final_measurement") or {}).get("contacts") == expected
    result["visible_wall_clearance_min_m"] = wall[0] if math.isfinite(wall[0]) else None
    if wall[0] < 0. or not math.isfinite(wall[0]):
        result["problems"].append("visible wall clearance unavailable/violated")
    for move in result["moves"]:
        capture = move.get("capture")
        if capture is not None and move["success"]:
            decisions = capture.get("post_activation_decisions") or {}
            if not decisions or not all(d["maintain"] and 0 <= d["required_load"] <= d["effective_capacity"]
                    and math.isclose(d["utilization"], d["required_load"] / d["effective_capacity"], abs_tol=1e-8)
                    for d in decisions.values()):
                result["problems"].append("native capture epoch capacity")
    result["physical_success"] = bool(result["physical_success"] and result["final_contacts_match"] and not result["problems"])
    result["dense_guide"] = dict(rows=len(commands), scope="Observed legacy command guide only; not 50Hz rate-action BC labels")
    return value(result)


def probe(job, budget):
    import mujoco
    import numpy as np
    from unittest.mock import patch
    from boulder_v1.motor_env import MotorEnv
    from boulder_v1 import motor_env as owner_module, runtime
    from boulder_v1.motor_skill import MotorSkillSpec
    from boulder_v1.schema import ClimberProfile
    from scripts.functional_climbing_support import SparseRecorder, value
    from scripts.validate_climbing_skills import _AuditSession
    from scripts.ppo_pilot_support import PilotEnv
    from scripts.evaluation_support import QualityMeter
    config = job["config"]
    guide = None
    if config.get("guide"):
        from boulder_v1.motor_teacher import CommandGuide
        guide = CommandGuide(config["guide"], expected_sha256=config["guide_sha256"], tempo=config.get("tempo", 1.),
            support_feedback=config.get("support_feedback", False), cartesian_feedback=config.get("cartesian_feedback", False),
            expected_bundle=config.get("guide_files"), landing_load=config.get("landing_load", False))
    profile = ClimberProfile("baseline")
    if config.get("longer"):
        from dataclasses import replace
        profile = replace(profile, name="known_longer_regression", upper_arm_length=profile.upper_arm_length * 1.05,
            forearm_length=profile.forearm_length * 1.05, thigh_length=profile.thigh_length * 1.05, shin_length=profile.shin_length * 1.05)
    budget.charge("teacher" if job["kind"] == "teacher" else "evaluation")
    env = MotorEnv(budget=budget, profile=profile, spec=MotorSkillSpec(timestep_s=config["dt"], episode_s=16. if config["mode"] == "first_foot" else 60.),
        mode=config["mode"], record_intervals=True, feedforward_provider=None if guide is None else guide.feedforward)
    recorder, audit, meter = SparseRecorder(env), _AuditSession(env), QualityMeter(env)
    rows, info, error = [], {}, None
    observations, next_observations, actions, rewards, terminals = [], [], [], [], []
    recorder.capture()
    try:
        with PilotEnv._audit_native(audit), patch.object(mujoco, "mj_step", recorder.tap(mujoco.mj_step)):
            with meter.observe("source"):
                obs, info = env.reset(seed=101)
            recorder.boundary(0, limb="HOLD" if env.goal is None else env.goal[0].value, target="source" if env.goal is None else env.goal[1])
            # QualityMeter's legacy module list does not contain the new owner.
            # Route its unchanged impedance call through the already-tapped
            # runtime entry so command/interval epochs remain one-to-one.
            for index in range(config["decisions"]):
                with meter.observe("actions", moving_limb=None if env.goal is None else env.goal[0]), \
                        patch.object(owner_module, "compute_pose_control", runtime.compute_pose_control):
                    before = {k: v.copy() for k, v in obs.items()}
                    action = np.zeros(26) if guide is None else guide.action(env)
                    obs, reward, terminal, truncated, info = env.step(action)
                    observations.append(before)
                    next_observations.append({k: v.copy() for k, v in obs.items()})
                    actions.append(action.copy())
                    rewards.append(reward)
                    terminals.append(terminal)
                    rows.append(dict(index=index, reward=reward, info=value(info)))
                    if not env.observation_space.contains(obs):
                        raise ValueError("Native observation outside declared Gym ABI")
                    if terminal or truncated:
                        break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        info = dict(info, traceback=traceback.format_exc())
    recorder.capture()
    metrics = recorder.physical_summary()
    problems = []
    for phase in ("source", "actions"):
        row = metrics[phase]
        for field, cap in dict(unavailable_intervals=0, clock_errors=0, warning_count_max=0,
                external_force_max_abs=0, root_actuation_max_abs=0, motor_violation_max_Nm=1e-8,
                rom_violation_max_rad=1e-8, root_linear_speed_max_m_s=.1,
                root_angular_speed_max_rad_s=.5, hinge_speed_max_rad_s=1.).items():
            if row[field] is not None and row[field] > cap:
                problems.append(phase + ":" + field)
    if audit._native_steps != audit._updates or audit._native_steps != recorder.step_calls:
        problems.append("native/fatigue/recorder mismatch")
    success = not error and not problems and bool(info.get("physical_success"))
    recorder.save(Path(job["output"]), "SUCCESS" if success else "NEGATIVE", dict(timestep=config["dt"], foot_reference_mode="motor", profile=asdict(profile)))
    if observations:
        np.savez_compressed(Path(job["output"]) / "causal_transitions.npz",
            **{"obs__" + k: np.array([o[k] for o in observations]) for k in observations[0]},
            **{"next__" + k: np.array([o[k] for o in next_observations]) for k in observations[0]},
            actions=np.asarray(actions), rewards=np.asarray(rewards), terminated=np.asarray(terminals))
    return value(dict(complete=error is None, physical_success=success, mode=config["mode"], hold_success=success and config["mode"] == "hold",
        climb_success=success and config["mode"] == "route", error=error, problems=problems, final_info=info,
        foot_success=success and config["mode"] == "first_foot", causal_transition_count=len(actions),
        native_steps=audit._native_steps, fatigue_updates=audit._updates, decisions=rows, events=getattr(env, "events", []),
        physical_metrics=metrics, quality=meter.summary(), scope="New 50Hz motor-owner execution; HOLD/first_foot are not full climbing",
        guide_scope=None if guide is None else "New requested rate actions were actually executed; cached hinge torque prior is nonlearning control"))


def worker(request):
    job = json.loads(Path(request).read_text())
    supervisor = account.Supervisor()
    budget = account.WorkerBudget(job, supervisor)
    try:
        if job["kind"] == "check":
            result = tests()
        else:
            with budget.native_guard():
                result = reproduce(job, budget) if job["kind"] == "baseline" else probe(job, budget)
        result.update(actual_resources=budget.actual, sources_unchanged=job["sources"] == account.sources())
        account.write(Path(job["output"]) / "result.json", result)
        return 0
    except BaseException as exc:
        account.write(Path(job["output"]) / "failure.json", dict(error=f"{type(exc).__name__}: {exc}",
            actual_resources=budget.actual, traceback=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--kind", choices=("check", "baseline", "native", "teacher"))
    parser.add_argument("--dt", type=float, choices=(.001, .002), default=.002)
    parser.add_argument("--mode", choices=("hold", "route", "first_foot"), default="hold")
    parser.add_argument("--guide", type=Path)
    parser.add_argument("--tempo", type=float, default=1.)
    parser.add_argument("--support-feedback", action="store_true")
    parser.add_argument("--cartesian-feedback", action="store_true")
    parser.add_argument("--landing-load", action="store_true")
    parser.add_argument("--longer", action="store_true")
    parser.add_argument("--decisions", type=int, default=100)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    supervisor = account.Supervisor()
    if args.status or args.recover:
        result = supervisor.recover() if args.recover else supervisor.status()
        print(json.dumps(result, indent=2))
        return 0
    if args.kind is None:
        parser.error("Require --kind, --status or --recover")
    if args.kind != "check" and subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True):
        raise ValueError("Commit native execution sources first")
    producer = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    quota = dict.fromkeys(account.COUNTERS, 0)
    config = dict(dt=args.dt, mode=args.mode, longer=args.longer, decisions=args.decisions)
    if args.guide:
        guide = args.guide.resolve()
        if not guide.is_relative_to(account.RUNS.resolve()):
            raise ValueError("Use a fresh guide from this authorized account")
        config.update(guide=str(guide), guide_sha256=account.sha(guide / "dense_command_guide.npz"), tempo=args.tempo,
            support_feedback=args.support_feedback, cartesian_feedback=args.cartesian_feedback,
            landing_load=args.landing_load,
            guide_files={name: account.sha(guide / name) for name in ("dense_command_guide.npz", "legacy_command_guide.npz", "model.xml", "result.json")})
    if args.kind != "check":
        quota.update(episodes=1, evaluation=1, native_intervals=150000, policy_decisions=args.decisions)
        if args.kind == "teacher":
            quota.update(teacher=1, evaluation=0)
    if args.kind == "baseline":
        config["mode"] = "frozen_route"
    job = supervisor.reserve(args.kind, config, quota, 1800 if args.kind == "baseline" else 600,
        producer=producer)
    result = supervisor.execute(job, [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(Path(job["output"]) / "request.json")])
    print(json.dumps({key: result[key] for key in ("id", "state", "charged_runtime_s", "output", "details")}, indent=2))
    return 0 if result["state"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
