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
        guide.source_clearance = config.get("source_clearance", 0.)
    profile = ClimberProfile("baseline")
    if config.get("longer"):
        from dataclasses import replace
        profile = replace(profile, name="known_longer_regression", upper_arm_length=profile.upper_arm_length * 1.05,
            forearm_length=profile.forearm_length * 1.05, thigh_length=profile.thigh_length * 1.05, shin_length=profile.shin_length * 1.05)
    if job["kind"] != "training":
        budget.charge("teacher" if job["kind"] == "teacher" else "evaluation")
    env = MotorEnv(budget=budget, profile=profile, spec=MotorSkillSpec(timestep_s=config["dt"], episode_s=16. if config["mode"] == "first_foot" else 60.),
        mode=config["mode"], record_intervals=True, feedforward_provider=None if guide is None else guide.feedforward)
    policy = ppo = None
    if config.get("policy"):
        import torch
        from boulder_v1.motor_learning import load, compose, offset_action, skill_context, PPOContinuation, flatten, save
        torch.set_num_threads(1)
        torch.manual_seed(101)
        policy, policy_metadata = load(config["policy"], config["policy_sha256"])
        if policy_metadata.get("context_mask") and not config.get("context_mask"):
            raise ValueError("Checkpoint requires its declared skill-context decoder")
        if config["mode"] != "first_foot" or guide is None:
            raise ValueError("The trained policy is explicitly the LF residual skill only")
        if config.get("algorithm") == "ppo":
            ppo = PPOContinuation(policy, budget)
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
                    latent = old_logp = old_value = residual = None
                    if policy is not None:
                        authority = skill_context(obs) if config.get("context_mask") else np.ones(25, dtype=np.float32)
                        mask = (authority > 0.).astype(np.float32)
                        residual, latent, old_logp, old_value = policy.request(obs, sample=ppo is not None, mask=mask)
                        applied = residual * authority
                        action = offset_action(env, guide, applied) if policy_metadata.get("decoder") == "joint_reference_offset_0.05rad" else compose(guide.nominal_action(env), applied)
                    else:
                        action = np.zeros(26) if guide is None else guide.action(env)
                    obs, reward, terminal, truncated, info = env.step(action)
                    if policy is not None:
                        info.update(requested_residual=tuple(residual), latent_request=tuple(latent),
                            old_log_probability=old_logp, old_value=old_value,
                            policy_context_weights=tuple(authority),
                            policy_action_scope="Policy-request likelihood before the declared decoder and native projection")
                    observations.append(before)
                    next_observations.append({k: v.copy() for k, v in obs.items()})
                    actions.append(action.copy())
                    rewards.append(reward)
                    terminals.append(terminal)
                    rows.append(dict(index=index, reward=reward, info=value(info)))
                    if not env.observation_space.contains(obs):
                        raise ValueError("Native observation outside declared Gym ABI")
                    if ppo is not None:
                        if not info["observation_valid"] or info["elapsed_s"] <= 0.:
                            raise ValueError("Unavailable or zero-time rollout is not admitted to PPO")
                        ppo.record(before, latent, old_logp, old_value, reward, info["elapsed_s"], terminal, obs, mask=mask)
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
    learning = None
    if ppo is not None:
        checkpoint = Path(job["output"]) / "policy.pt"
        save(checkpoint, policy, dict(policy_metadata, continuation="one_episode_on_policy_ppo",
            optimizer_calls=budget.actual["optimizer_updates"], numerical_error=error, context_mask=config.get("context_mask", False)))
        learning = dict(checkpoint=str(checkpoint), policy_sha256=account.sha(checkpoint),
            optimizer_calls=budget.actual["optimizer_updates"], rollout_updates=ppo.history,
            scope="On-policy collection is training evidence, not an independent frozen-policy evaluation")
        initial_policy, _ = load(config["policy"], config["policy_sha256"])
        with torch.no_grad():
            matrix = torch.tensor(np.stack([flatten(o) for o in observations]))
            difference = policy.distribution(matrix).mean - initial_policy.distribution(matrix).mean
            learning["actor_output_change_rms"] = float(torch.sqrt((difference ** 2).mean()))
            active = torch.tensor(np.stack([(skill_context(o) > 0.) if config.get("context_mask") else np.ones(25) for o in observations]), dtype=torch.float32)
            learning["actor_active_output_change_rms"] = float(torch.sqrt((difference ** 2 * active).sum() / active.sum().clamp(min=1.)))
            learning["actor_parameters_changed"] = any(not torch.equal(a, b) for a, b in zip(policy.actor.parameters(), initial_policy.actor.parameters()))
    return value(dict(complete=error is None, physical_success=success, mode=config["mode"], hold_success=success and config["mode"] == "hold",
        training=ppo is not None, policy_role="on_policy_continuation" if ppo is not None else "frozen_learned" if policy is not None else "controller_only",
        climb_success=success and config["mode"] == "route", error=error, problems=problems, final_info=info,
        foot_success=success and config["mode"] == "first_foot", causal_transition_count=len(actions),
        learning=learning, deployed_policy_metadata=None if policy is None else policy_metadata,
        native_steps=audit._native_steps, fatigue_updates=audit._updates, decisions=rows, events=getattr(env, "events", []),
        physical_metrics=metrics, quality=meter.summary(), scope="New 50Hz motor-owner execution; HOLD/first_foot are not full climbing",
        guide_scope=None if guide is None else guide.scope,
        learned_action_scope=None if policy is None else dict(decoder=policy_metadata.get("decoder", "rate_residual"),
            teacher_jacobian_in_action_selection=False, native_state_adoption=False,
            actual_separation_swing_landing_mask=config.get("context_mask", False))))


def worker(request):
    job = json.loads(Path(request).read_text())
    supervisor = account.Supervisor()
    budget = account.WorkerBudget(job, supervisor)
    try:
        if job["kind"] == "check":
            result = tests()
        elif job["kind"] == "render":
            from scripts.run_reliability_tests import install_guards
            guards = install_guards()
            import imageio_ffmpeg
            allowed = {Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve(), Path("/usr/bin/ffprobe").resolve()}
            def display_children(event, args):
                if event == "subprocess.Popen" and Path(args[0]).resolve() not in allowed:
                    guards.deny("Non-display child in offline export")
            sys.addaudithook(display_children)
            from scripts.render_skill_sequence import render_sequence
            config = job["config"]
            if any(account.sha(Path(config["record"]) / name) != digest for name, digest in config["input_files"].items()):
                raise ValueError("Offline display inputs changed")
            display = render_sequence(config["record"], Path(job["output"]) / (config["view"] + ".mp4"),
                scene_only=True, view=config["view"])
            result = dict(complete=not guards.violations, native_steps=0, training=False,
                scope="Offline literal-state display; no physics or force replay. Negative input remains a failure recording.",
                display=display, video_sha256=account.sha(Path(job["output"]) / (config["view"] + ".mp4")), guard_violations=guards.violations)
        elif job["kind"] == "training" and job["config"].get("algorithm") == "bc":
            with budget.native_guard():
                from boulder_v1.motor_learning import train_bc
                result = train_bc(job, budget)
        else:
            with budget.native_guard():
                result = reproduce(job, budget) if job["kind"] == "baseline" else probe(job, budget)
        result.update(actual_resources=budget.actual, sources_unchanged=job["sources"] == account.sources())
        if not result["sources_unchanged"]:
            result.update(complete=False, physical_success=False, error="Frozen source inventory changed during job")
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
    parser.add_argument("--kind", choices=("check", "baseline", "native", "teacher", "bc", "ppo", "render"))
    parser.add_argument("--dt", type=float, choices=(.001, .002), default=.002)
    parser.add_argument("--mode", choices=("hold", "route", "first_foot"), default="hold")
    parser.add_argument("--guide", type=Path)
    parser.add_argument("--tempo", type=float, default=1.)
    parser.add_argument("--support-feedback", action="store_true")
    parser.add_argument("--cartesian-feedback", action="store_true")
    parser.add_argument("--landing-load", action="store_true")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--effect-fit", action="store_true")
    parser.add_argument("--offset-fit", action="store_true")
    parser.add_argument("--reference-augmentation", type=int, default=0)
    parser.add_argument("--context-mask", action="store_true")
    parser.add_argument("--source-clearance", type=float, default=0.)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--view", choices=("rear", "side", "front"), default="rear")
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
    if not math.isfinite(args.source_clearance) or not 0 <= args.source_clearance <= .01:
        parser.error("Source-clearance command floor must be finite and within 0..10mm")
    if args.kind != "check" and subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True):
        raise ValueError("Commit native execution sources first")
    producer = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    quota = dict.fromkeys(account.COUNTERS, 0)
    config = dict(dt=args.dt, mode=args.mode, longer=args.longer, decisions=args.decisions)
    config["context_mask"] = args.context_mask
    if args.kind in ("bc", "ppo"):
        config["algorithm"] = args.kind
    if args.dataset:
        dataset = args.dataset.resolve()
        if not dataset.is_relative_to(account.RUNS.resolve()):
            raise ValueError("Use only the fresh causal teacher in this account")
        config.update(dataset=str(dataset), updates=args.updates, effect_fit=args.effect_fit, offset_fit=args.offset_fit, reference_augmentation=args.reference_augmentation,
            dataset_files={name: account.sha(dataset / name) for name in ("result.json", "causal_transitions.npz")})
    if args.policy:
        policy_path = args.policy.resolve()
        if not policy_path.is_relative_to(account.RUNS.resolve()):
            raise ValueError("Use a locally produced, provenance-bound policy")
        record = supervisor.get(policy_path.parent.name)
        digest = account.sha(policy_path)
        if record["state"] != "succeeded" or record["details"].get("files", {}).get("policy.pt") != digest:
            raise ValueError("Policy is not a completed, immutable supervised output")
        config.update(policy=str(policy_path), policy_sha256=digest)
    if args.guide:
        guide = args.guide.resolve()
        if not guide.is_relative_to(account.RUNS.resolve()):
            raise ValueError("Use a fresh guide from this authorized account")
        config.update(guide=str(guide), guide_sha256=account.sha(guide / "dense_command_guide.npz"), tempo=args.tempo,
            support_feedback=args.support_feedback, cartesian_feedback=args.cartesian_feedback,
            landing_load=args.landing_load,
            source_clearance=args.source_clearance,
            guide_files={name: account.sha(guide / name) for name in ("dense_command_guide.npz", "legacy_command_guide.npz", "model.xml", "result.json")})
    if args.kind not in ("check", "bc", "render"):
        quota.update(episodes=1, evaluation=1, native_intervals=150000, policy_decisions=args.decisions)
        if args.kind == "teacher":
            quota.update(teacher=1, evaluation=0)
    if args.kind == "baseline":
        config["mode"] = "frozen_route"
    if args.kind == "bc":
        if not args.dataset or not args.guide:
            raise ValueError("BC needs a qualified causal teacher and pinned guide")
        quota["optimizer_updates"] = args.updates
    elif args.kind == "ppo":
        if not args.policy or not args.guide or args.mode != "first_foot":
            raise ValueError("PPO continuation needs the validated skill checkpoint and guide")
        quota.update(evaluation=0, optimizer_updates=1000)
    elif args.kind == "render":
        if args.record is None or not args.record.resolve().is_relative_to(account.RUNS.resolve()):
            raise ValueError("Offline exports require a recording from this account")
        config.update(record=str(args.record.resolve()), view=args.view,
            input_files={name: account.sha(args.record / name) for name in ("model.xml", "trajectory.npz", "record.json")})
    job = supervisor.reserve("training" if args.kind in ("bc", "ppo") else args.kind, config, quota, 1800 if args.kind in ("baseline", "bc", "ppo") else 600,
        producer=producer)
    result = supervisor.execute(job, [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(Path(job["output"]) / "request.json")])
    print(json.dumps({key: result[key] for key in ("id", "state", "charged_runtime_s", "output", "details")}, indent=2))
    return 0 if result["state"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
