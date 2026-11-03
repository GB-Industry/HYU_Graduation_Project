#!/usr/bin/env python3
"""CPU-only follow-up native dispatcher. Training worlds only; no actors or retries."""
import argparse
from dataclasses import asdict, fields, replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import followup_budget as account

PROTOCOL = ROOT / "configs/macro2_experiment_protocol.json"
RUNTIME = ROOT.with_name("boulder_prototype-stage6") / ".venv/bin/python"
OLD_GUIDE = ROOT / "outputs/macro2-active-v2/8059b992173343c8aa76ef7b95ee9004"
GUIDE_FILES = ("dense_command_guide.npz", "legacy_command_guide.npz", "model.xml",
               "result.json", "request.json", "supervisor.json")
OLD_GUIDE_HASHES = dict(zip(GUIDE_FILES, (
    "615114e4cd8025acc3affbb3fea62f696e1b4b845debb773a8feb1cad2bba8c6",
    "ddecc2d3325243f27f3c4d21422a8544310d711b4a165955b698fc313a8e37bd",
    "5f41a34db2ae0deba80b1e55dfc06a9dd6204f7844f8e72d0c0fa31a6f3e992c",
    "870167e8bd145c0eb0fcb75a216976e73a55d6e0ab30547b39c2341509207c51",
    "c4820785f8c6ea0d396f24bc387707ec8a992bd07fdcf17af083e87e78faef62",
    "f7f20aceddd4337997ca519223997b3b2c36a8d1cf2c346cd93463c0ba607257")))
PROFILE_FIELDS = {"torso_length", "shoulder_width", "hip_width", "upper_arm_length",
    "forearm_length", "thigh_length", "shin_length", "mass_scale", "strength_scale",
    "grip_capacity", "grip_fatigue_rate", "grip_recovery_rate"}
GOALS = [("LEFT_FOOT", "foot_target"), ("RIGHT_HAND", "reach_target"),
         ("RIGHT_FOOT", "right_foot_target"), ("LEFT_HAND", "left_reach_target")]


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def profile_scales(name, protocol):
    bank = protocol.get("profile_scales_relative_to_ClimberProfile_defaults")
    if not isinstance(bank, dict) or name not in bank or not isinstance(bank[name], dict):
        raise ValueError("Unknown/malformed protocol profile: " + name)
    scales = bank[name]
    if any(k not in PROFILE_FIELDS or not finite(v) or v <= 0 for k, v in scales.items()):
        raise ValueError("Profile scales must name physical fields with finite positive factors")
    return dict(scales)


def scaled_profile(base, name, scales):
    """Pure dataclass transform; no fixtures, model metadata tricks or native calls."""
    checked = profile_scales(name, {"profile_scales_relative_to_ClimberProfile_defaults": {name: scales}})
    if not set(checked) <= {f.name for f in fields(base)}:
        raise ValueError("Profile scale names do not match the physical dataclass")
    return replace(base, name=name, **{k: getattr(base, k) * v for k, v in checked.items()})


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    operation = result.add_mutually_exclusive_group(required=True)
    operation.add_argument("--status", action="store_true")
    operation.add_argument("--recover", action="store_true")
    operation.add_argument("--kind", choices=("check", "baseline", "native", "teacher"))
    operation.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    result.add_argument("--pool", choices=("diagnostic", "training", "evaluation"), default="diagnostic")
    result.add_argument("--dt", type=float, choices=(.001, .002), default=.002)
    result.add_argument("--mode", choices=("hold", "first_foot", "route"))
    result.add_argument("--world", choices=("train_nominal", "train_bias", "train_lower"), default="train_nominal",
                        help="Training worlds only; held-out dispatch requires frozen candidate selection")
    result.add_argument("--profile", default="train_baseline")
    result.add_argument("--guide", type=Path)
    result.add_argument("--tempo", type=float, default=1.)
    result.add_argument("--decisions", type=int, default=100,
                        help="1..horizon*50+4; HOLD/LF horizon 16 s, route 60 s")
    result.add_argument("--seed", type=int, default=101)
    for flag in ("support-feedback", "cartesian-feedback", "landing-load", "event-guidance", "profile-cpu",
                 "refine-hand", "refine-tail"):
        result.add_argument("--" + flag, action="store_true")
    result.add_argument("--source-clearance", type=float, default=0.)
    return result


def configuration(args, protocol):
    if args.kind not in ("check", "baseline", "native", "teacher"):
        raise ValueError("Only check/baseline/native/teacher dispatch is implemented")
    if args.pool == "training":
        raise ValueError("Training pool is unavailable until the native collection interface is implemented")
    if args.world not in ("train_nominal", "train_bias", "train_lower"):
        raise ValueError("Only declared training worlds are enabled before frozen evaluation")
    if args.profile.startswith(("test_", "validation_")):
        raise ValueError("Held-out profiles require a frozen evaluation protocol")
    mode = args.mode or ("route" if args.kind == "baseline" else "hold")
    horizon = 60. if mode == "route" else 16.
    if type(args.decisions) is not int or not 1 <= args.decisions <= round(horizon * 50) + 4:
        raise ValueError("Decisions must be positive and bounded by the task horizon at 50 Hz + 4 partial events")
    if args.dt not in (.001, .002) or type(args.dt) not in (float, int):
        raise ValueError("Require a 1 ms or 2 ms clock")
    if not finite(args.tempo) or not .5 <= args.tempo <= 1.5:
        raise ValueError("Tempo must be finite and within 0.5..1.5")
    if not finite(args.source_clearance) or not 0 <= args.source_clearance <= .01:
        raise ValueError("Source clearance must be finite and within 0..0.01 m")
    if type(args.seed) is not int or not 0 <= args.seed < 2**32:
        raise ValueError("Seed must be an integer within 0..2**32-1")
    scales = profile_scales(args.profile, protocol)
    guided = (args.support_feedback or args.cartesian_feedback or args.landing_load
              or args.event_guidance or args.source_clearance or args.tempo != 1. or args.refine_hand or args.refine_tail)
    if guided and args.guide is None:
        raise ValueError("Guide options require --guide")
    if args.source_clearance and not args.cartesian_feedback or args.landing_load and not args.cartesian_feedback:
        raise ValueError("Landing load/source clearance require --cartesian-feedback")
    if args.refine_hand and not args.cartesian_feedback:
        raise ValueError("Hand refinement requires --cartesian-feedback")
    if args.refine_tail and not args.cartesian_feedback:
        raise ValueError("Tail refinement requires --cartesian-feedback")
    if args.guide is not None and (mode == "hold" or args.kind not in ("native", "teacher")):
        raise ValueError("Guides apply only to native/teacher first_foot or route probes")
    if args.kind == "teacher" and args.guide is None:
        raise ValueError("Teacher collection requires a pinned guide")
    if args.kind == "baseline" and (mode != "route" or args.profile != "train_baseline" or scales or args.seed != 101
            or args.world != "train_nominal"):
        raise ValueError("Frozen baseline is physically unchanged BASE nominal route only (deterministic seed 101)")
    if args.kind == "check" and args.profile_cpu:
        raise ValueError("CPU profiling is for actual reproduction/probes, not nonphysical checks")
    return dict(pool=args.pool, dt=args.dt, mode=mode, world=args.world, profile=args.profile,
        world_config=protocol["worlds_fixed_independently_of_profile"][args.world],
        profile_scales=scales, episode_s=horizon, decisions=args.decisions, seed=args.seed,
        tempo=float(args.tempo), support_feedback=args.support_feedback,
        cartesian_feedback=args.cartesian_feedback, landing_load=args.landing_load,
        source_clearance=float(args.source_clearance), event_guidance=args.event_guidance,
        profile_cpu=args.profile_cpu, refine_hand=args.refine_hand, refine_tail=args.refine_tail, heldout_claim=False)


def resources(kind, config):
    # Validate again in workers: a malformed request must not expand its envelope.
    if kind not in ("check", "baseline", "native", "teacher") or config["pool"] not in ("diagnostic", "evaluation"):
        raise ValueError("Unimplemented kind/pool")
    expected_horizon = 60. if config["mode"] == "route" else 16.
    if (config["mode"] not in ("hold", "first_foot", "route") or config["episode_s"] != expected_horizon
            or type(config["decisions"]) is not int or not 1 <= config["decisions"] <= expected_horizon * 50 + 4
            or not finite(config["dt"]) or config["dt"] not in (.001, .002)):
        raise ValueError("Malformed task horizon/decision/native quota")
    quota = dict.fromkeys(account.COUNTERS, 0)
    if kind != "check":
        quota.update(episodes=1, native_intervals=round((expected_horizon + 2.) / config["dt"]),
            policy_decisions=0 if kind == "baseline" else config["decisions"])
        quota["teacher" if kind == "teacher" else "evaluation"] = 1
    return quota, 120 if kind == "check" else 1800, int(kind != "check")


def guide_binding(directory):
    directory = Path(directory).absolute()
    if directory != directory.resolve() or not (directory == OLD_GUIDE or directory.parent == account.RUNS):
        raise ValueError("Use the exact read-only 8059 baseline or a new follow-up baseline")
    if any((directory / name).is_symlink() or not (directory / name).is_file() for name in GUIDE_FILES):
        raise ValueError("Guide requires the full canonical files and provenance receipts")
    digests = {name: account.base.sha(directory / name) for name in GUIDE_FILES}
    if directory == OLD_GUIDE and digests != OLD_GUIDE_HASHES:
        raise ValueError("Exact historical guide bytes changed")
    request = json.loads((directory / "request.json").read_text())
    receipt = json.loads((directory / "supervisor.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    verifier = account.base.WorkerBudget if directory == OLD_GUIDE else account.WorkerBudget
    verifier.verify_request(request, receipt)
    moves = result.get("moves", [])
    if (request.get("id") != directory.name or request.get("output") != str(directory)
            or request.get("kind") != "baseline" or not request.get("producer_git") or not request.get("sources")
            or receipt.get("state") != "succeeded" or result.get("complete") is not True
            or result.get("physical_success") is not True or result.get("sources_unchanged") is not True
            or [(m.get("moving_limb"), m.get("target")) for m in moves] != GOALS
            or any(m.get("success") is not True for m in moves)):
        raise ValueError("Guide is not a provenance-bound successful four-transfer baseline")
    if directory != OLD_GUIDE and receipt.get("details", {}).get("files", {}).get("result.json") != digests["result.json"]:
        raise ValueError("New guide result is not bound to its supervisor receipt")
    return dict(guide=str(directory), guide_files=digests, guide_sha256=digests["dense_command_guide.npz"],
        guide_producer_git=request["producer_git"])


def source_identity(kind):
    if kind != "check" and subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True):
        raise ValueError("Noncheck jobs require clean committed sources; commit/review first")
    producer = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return producer, account.base.sources()


def snapshot(job):
    return dict(producer_git=job["producer_git"], sources=job["sources"],
        guide_files=job["config"].get("guide_files", {}))


def verify_inputs(job):
    if account.base.sources() != job["sources"]:
        raise ValueError("Frozen source inventory changed")
    if json.loads((Path(job["output"]) / "source_snapshot.json").read_text()) != snapshot(job):
        raise ValueError("Prelaunch source snapshot differs from the reservation")
    config = job["config"]
    if config.get("guide") and guide_binding(config["guide"]) != {
            k: config[k] for k in ("guide", "guide_files", "guide_sha256", "guide_producer_git")}:
        raise ValueError("Frozen guide files/provenance changed")


def physical_problems(result, config, *, baseline=False):
    """Fail closed on missing evidence; a success bit alone never certifies physics."""
    problems = []
    metrics, quality = result.get("physical_metrics") or {}, result.get("quality") or {}
    if metrics.get("available") is not True or metrics.get("errors"):
        problems.append("physical metrics unavailable")
    if quality.get("available") is not True or quality.get("timestep_s") != config["dt"]:
        problems.append("quality unavailable/clock mismatch")
    limits = metrics.get("model", {}).get("motor_limits_Nm", [])
    if len(limits) != 25 or not all(finite(v) and v > 0 for v in limits):
        problems.append("missing 25 physical motor limits")
    if len(quality.get("actuator_joints", [])) != 25:
        problems.append("missing all-hinge quality layout")
    model = metrics.get("model", {})
    ranges = model.get("limits_rad", [])
    if (len(model.get("joint_names", [])) != 25 or len(model.get("qpos_indices", [])) != 25
            or model.get("root_actuator_count") != 0 or model.get("timestep_s") != config["dt"]
            or len(ranges) != 25 or any(not isinstance(r, list) or len(r) != 2
                or not all(finite(v) for v in r) or r[0] >= r[1] for r in ranges)):
        problems.append("missing physical ROM/layout/clock evidence")
    native = 0
    caps = dict(unavailable_intervals=0, clock_errors=0, warning_count_max=0,
        external_force_max_abs=0, root_actuation_max_abs=0, motor_violation_max_Nm=1e-8,
        rom_violation_max_rad=1e-8, root_linear_speed_max_m_s=.1,
        root_angular_speed_max_rad_s=.5, hinge_speed_max_rad_s=1.)
    for phase in ("source", "actions"):
        row, q = metrics.get(phase, {}), quality.get(phase, {})
        n = row.get("native_intervals")
        if type(n) is not int or n <= 0:
            problems.append(phase + ":missing native metrics")
            continue
        native += n
        if (not finite(row.get("start_time_s")) or not finite(row.get("end_time_s"))
                or not math.isclose(row["end_time_s"] - row["start_time_s"], n * config["dt"], abs_tol=1e-9)):
            problems.append(phase + ":missing native time coverage")
        if row.get("finite_samples") != n or row.get("compiled_limits_changed") is not False:
            problems.append(phase + ":incomplete metrics/changed limits")
        for field, cap in caps.items():
            if not finite(row.get(field)) or not 0 <= row[field] <= cap:
                problems.append(phase + ":" + field)
        if (q.get("native_intervals") != n or q.get("fatigue_updates") != n
                or q.get("counts", {}).get("observed_unavailable_intervals") != 0):
            problems.append(phase + ":quality native/fatigue coverage")
        for field in ("hinge_velocity_rad_s", "fd_acceleration_rad_s2", "applied_torque_Nm",
                      "applied_native_qacc_rad_s2", "work_absolute_J", "work_positive_J", "work_negative_J",
                      "requested_torque_Nm", "commanded_torque_Nm", "command_limits_Nm",
                      "requested_clipped", "applied_at_limit", "fd_jerk_rad_s3", "torque_variation_Nm", "torque_rate_Nm_s"):
            sample = q.get("metrics", {}).get(field, {})
            expected = n - int(phase == "source" and field in ("fd_jerk_rad_s3", "torque_variation_Nm", "torque_rate_Nm_s"))
            if (sample.get("samples") != expected or not isinstance(sample.get("max_abs"), list)
                    or len(sample["max_abs"]) != 25 or not all(finite(v) for v in sample["max_abs"])):
                problems.append(phase + ":missing quality " + field)
        command_limits = q.get("metrics", {}).get("command_limits_Nm", {})
        if command_limits.get("min") != limits or command_limits.get("max") != limits:
            problems.append(phase + ":command limits changed/unavailable")
        for epoch in ("applied", "endpoint"):
            contacts = q.get("contacts", {}).get(epoch, {})
            sampled = contacts.get("sampled_intervals")
            # Legacy source/transfer guards often query owned endpoint scratch,
            # not the live applied sensor. Do not invent those absent queries.
            if type(sampled) is not int or not 0 <= sampled <= n or epoch == "endpoint" and sampled != n:
                problems.append(phase + ":" + epoch + " contact coverage")
            for field in ("required_stance_valid", "feet_measurement_valid", "attached_hands_valid"):
                if sampled and (epoch == "endpoint" or field != "attached_hands_valid") and contacts.get(field + "_fraction") != 1.:
                    problems.append(phase + ":" + epoch + ":" + field)
    if (not native or result.get("native_steps") != native or result.get("fatigue_updates") != native
            or result.get("recorder_steps", native) != native):
        problems.append("native/fatigue/recorder mismatch")
    if result.get("complete") is not True or result.get("error") or result.get("physical_success") is not True:
        problems.append("execution incomplete or native task not successful")
    if not baseline:
        info = result.get("final_info") or {}
        readiness = info.get("readiness") or {}
        success_flag = {"hold": "hold_success", "first_foot": "foot_success", "route": "climb_success"}[config["mode"]]
        if (info.get(success_flag) is not True or info.get("observation_valid") is not True
                or info.get("fatigue_accounting_valid") is not True or readiness.get("ready") is not True
                or not finite(readiness.get("duration")) or readiness["duration"] < .5 - 1e-12):
            problems.append("missing native task/readiness/fatigue evidence")
        if config["mode"] != "hold" and info.get("completed_moves") != (4 if config["mode"] == "route" else 1):
            problems.append("incorrect native completed-move count")
        if config["mode"] == "first_foot" and [(e.get("limb"), e.get("target")) for e in result.get("events", [])
                if e.get("event") == "MOVE_READY"] != GOALS[:1]:
            problems.append("missing first-foot completion (not route qualification)")
    if config["mode"] == "route":
        moves = result.get("moves", []) if baseline else [e for e in result.get("events", []) if e.get("event") == "MOVE_READY"]
        keys = ("moving_limb", "target") if baseline else ("limb", "target")
        if [(m.get(keys[0]), m.get(keys[1])) for m in moves] != GOALS:
            problems.append("missing ordered four route goals")
        if baseline and any(m.get("success") is not True for m in moves):
            problems.append("baseline transfer failed")
        rise = result.get("actual_pelvis_rise_m")
        final = result.get("final_measurement") or {}
        if not finite(rise) or rise < .08:
            problems.append("missing actual pelvis rise >= 0.08 m")
        if final.get("contacts") != dict(GOALS) or final.get("contacts_valid") is not True:
            problems.append("final actual route contacts unavailable/incorrect")
    return problems


def save_recording(recorder, directory, status, job):
    """SparseRecorder's literal rows, with flat exclusive writes and no mkdir helper."""
    import numpy as np
    from scripts.functional_climbing_support import FIELDS, value, value_sha
    directory = Path(directory)
    recorder.capture()
    xml = recorder.session.fixture_inputs["mjcf_xml"].encode()
    if hashlib.sha256(xml).hexdigest() != recorder.session.fixture_inputs["model_xml_sha256"]:
        raise ValueError("Fixture XML identity changed")
    with (directory / "model.xml").open("xb") as stream:
        stream.write(xml)
    with (directory / "trajectory.npz").open("xb") as stream:
        np.savez_compressed(stream, **{k: np.asarray([r[k] for r in recorder.rows])
            for k in ("time_s", *FIELDS, "move_index")})
    record = dict(format_version="native_sparse_skill_v1", status=status,
        model_xml_sha256=account.base.sha(directory / "model.xml"),
        trajectory_sha256=account.base.sha(directory / "trajectory.npz"), dt_s=job["timestep"],
        source_time_s=recorder.rows[0]["time_s"], move_boundaries=value(recorder.boundaries),
        sampling_s=recorder.interval_s, controller_mode=job["foot_reference_mode"], profile_name=job["profile"]["name"],
        phase="literal native interval", full_dynamics_checkpoint=False, interpolation=False,
        activation_epoch="last literal observed activation at each sparse clock; not a restart",
        wrapper_stats=dict(step_calls=recorder.step_calls, activation_changes=recorder.activation_changes))
    account.base.write(directory / "record.json", dict(record, payload_sha256=value_sha(record)))


def reproduce(job, budget):
    import numpy as np
    from unittest.mock import patch
    from scripts.functional_climbing_support import SparseRecorder
    from scripts.run_macro2_resume import reproduce as frozen_reproduce
    original_save = np.savez_compressed

    def exclusive_save(path, *args, **kwargs):
        if isinstance(path, (str, Path)):
            with Path(path).open("xb") as stream:
                return original_save(stream, *args, **kwargs)
        return original_save(path, *args, **kwargs)

    # Storage adapters only. No contact/control/planning/limit changes and no old ledger use.
    with patch.object(SparseRecorder, "save", save_recording), patch.object(np, "savez_compressed", exclusive_save):
        return frozen_reproduce(job, budget)


def partial_recording(env, recorder, directory, *, max_rows=4000):
    """Bounded, flushed literal sparse trace, never a qualification/restart receipt."""
    import numpy as np
    directory = Path(directory)
    fields = ("qpos", "qvel", "ctrl", "eq_active")
    widths = [len(getattr(env.data, name)) for name in fields]
    columns = 3 + sum(widths)
    frames = np.lib.format.open_memmap(directory / "partial_trajectory.npy", mode="w+",
        dtype=np.float64, shape=(max_rows, columns))
    xml = env.fixture_inputs["mjcf_xml"].encode()
    with (directory / "partial_model.xml").open("xb") as stream:
        stream.write(xml)
    account.base.write(directory / "partial_record.json", dict(complete=False,
        physical_success=False, full_dynamics_checkpoint=False, interpolation=False,
        model_xml_sha256=hashlib.sha256(xml).hexdigest(), dtype="float64", maximum_rows=max_rows,
        columns=["committed_row_marker", "time_s", "move_index", *fields], field_widths=[1, 1, 1, *widths],
        scope="Provisional sparse literal observations, including pre-admission; marker=index+1 written last, zero rows unused; repeated native clocks retain last observation; no physics resume or success claim"))
    original, count = recorder.capture, 0

    def capture():
        nonlocal count
        original()
        if count >= max_rows:
            raise RuntimeError("Partial sparse recording cap exhausted; no silent truncation")
        row = recorder.rows[-1]
        frames[count, 1:] = np.concatenate(([row["time_s"], row["move_index"]],
            *(np.asarray(row[name], dtype=np.float64) for name in fields)))
        frames[count, 0] = count + 1
        count += 1
        if count % 32 == 1:
            frames.flush()

    recorder.capture = capture
    return frames.flush


def probe(job, budget):
    import mujoco
    import numpy as np
    from unittest.mock import patch
    from boulder_v1.motor_env import MotorEnv
    from boulder_v1 import motor_env as owner_module
    from boulder_v1.motor_cases import case_fixture
    from boulder_v1.motor_skill import MotorSkillSpec
    from boulder_v1.motor_teacher import CommandGuide
    from boulder_v1.schema import ClimberProfile
    from scripts.functional_climbing_support import SparseRecorder, value
    from scripts.validate_climbing_skills import _AuditSession
    from scripts.ppo_pilot_support import PilotEnv
    from scripts.evaluation_support import QualityMeter
    config, directory = job["config"], Path(job["output"])
    profile = scaled_profile(ClimberProfile("baseline"), config["profile"], config["profile_scales"])
    guide = None
    if config.get("guide"):
        guide = CommandGuide(config["guide"], expected_sha256=config["guide_sha256"],
            expected_bundle=config["guide_files"], tempo=config["tempo"], support_feedback=config["support_feedback"],
            cartesian_feedback=config["cartesian_feedback"], landing_load=config["landing_load"],
            event_guidance=config["event_guidance"], refine_hand=config.get("refine_hand", False),
            refine_tail=config.get("refine_tail", False))
        guide.source_clearance = config["source_clearance"]
    # The fixed case world is compiled before source admission, never relocated
    # to the current profile. Existing frozen fixture/controller code is untouched.
    with patch.object(owner_module, "make_natural_fixture", side_effect=lambda *args, **kwargs:
            case_fixture(config["profile"], config["world"], config["dt"])):
        env = MotorEnv(budget=budget, profile=profile, spec=MotorSkillSpec(
            timestep_s=config["dt"], episode_s=config["episode_s"]), mode=config["mode"],
            record_intervals=False, interrupt_on_move=config["mode"] == "route",
            feedforward_provider=None if guide is None else guide.feedforward)
    profile = env.profile

    recorder, audit, meter = SparseRecorder(env), _AuditSession(env), QualityMeter(env)
    flush_partial = partial_recording(env, recorder, directory)
    rows, transitions = [], []
    info, initial, final, error = {}, None, None, None
    terminated = truncated = False
    recorder.capture()
    try:
        with PilotEnv._audit_native(audit), patch.object(mujoco, "mj_step", recorder.tap(mujoco.mj_step)):
            with meter.observe("source"):
                try:
                    obs, info = env.reset(seed=config["seed"])
                finally:
                    if budget.actual["episodes"]:
                        budget.charge("teacher" if job["kind"] == "teacher" else "evaluation")
                initial = PilotEnv._measure(audit)
            for index in range(config["decisions"]):
                move = env._move_index
                goal = env.goal
                if recorder.index != move:
                    recorder.boundary(move, limb="HOLD" if goal is None else goal[0].value,
                        target="source" if goal is None else goal[1])
                before = {k: v.copy() for k, v in obs.items()}
                before_time = float(env.data.time)
                context = {}
                with meter.observe("actions", moving_limb=None if goal is None else goal[0]):
                    action = np.zeros(26, dtype=np.float32) if guide is None else guide.action(env)
                    if guide is not None:
                        guide_time = guide.time(env, env.spec.policy_period_s)
                        context = dict(guide_time_s=guide_time, guide_anchor=guide.sample(guide.positions, guide_time).copy(),
                            profile_offset=guide._source_offset.copy())
                    obs, reward, terminated, truncated, info = env.step(action)
                row = dict(index=index, move_id=move, reward=reward, info=value(info), guide_context=value(context))
                rows.append(row)
                # Never replace an absent issued reference with a requested/guessed one.
                issued = np.asarray(info.get("issued_q_ref"))
                issued_rate = np.asarray(info.get("issued_qd_ref"))
                if (not env.observation_space.contains(obs) or not info.get("observation_valid")
                        or not info.get("reward_measurement_valid") or not finite(info.get("elapsed_s"))
                        or info["elapsed_s"] <= 0 or not finite(reward)
                        or not math.isclose(info["elapsed_s"], float(env.data.time) - before_time, rel_tol=0., abs_tol=1e-12)
                        or issued.shape != (env.model.nq,) or issued_rate.shape != (env.model.nv,)
                        or issued.dtype.kind not in "fi" or issued_rate.dtype.kind not in "fi"
                        or not np.isfinite(issued).all() or not np.isfinite(issued_rate).all()
                        or not np.array_equal(np.asarray(info.get("requested_action")), action)):
                    if terminated and info.get("physical_failure"):
                        row["causal_transition_retained"] = False
                        error = "Native physical failure; terminal transition unavailable: " + str(info.get("error"))
                        break
                    raise ValueError("Invalid causal transition/actual issued-reference evidence")
                transitions.append(dict(before=before, after={k: v.copy() for k, v in obs.items()}, action=action.copy(),
                    reward=reward, terminated=terminated, truncated=truncated, elapsed_s=info["elapsed_s"],
                    move_id=move, next_move_id=env._move_index, preaction_time_s=before_time,
                    issued_q_ref=info["issued_q_ref"], issued_qd_ref=info["issued_qd_ref"], **context))
                row["causal_transition_retained"] = True
                if env._move_index != move:
                    next_goal = env.goal
                    recorder.boundary(env._move_index, limb=next_goal[0].value, target=next_goal[1],
                        completed=env._move_index == env._task_moves)
                if terminated or truncated:
                    break
            final = PilotEnv._measure(audit)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        info = dict(info, traceback=traceback.format_exc(), initialization=value(env.last_initialization))
    finally:
        flush_partial()
    result = value(dict(complete=error is None and terminated and not truncated, physical_success=bool(info.get("physical_success")),
        error=error, mode=config["mode"], final_info=info, final_measurement=final,
        actual_pelvis_rise_m=None if initial is None or final is None else final["pelvis_world_m"][2] - initial["pelvis_world_m"][2],
        native_steps=audit._native_steps, fatigue_updates=audit._updates, recorder_steps=recorder.step_calls,
        physical_metrics=recorder.physical_summary(), quality=meter.summary(), decisions=rows,
        events=getattr(env, "events", []), causal_transition_count=len(transitions), profile=asdict(profile),
         guide_scope=None if guide is None else guide.scope, native_state_adoption=False, training=False,
        guide_context_scope="Nominal guide anchor and physical profile offset, not Cartesian/seam-corrected issued requests; issued_q_ref/issued_qd_ref are actual owner fields",
        scope="Nonlearning all-25-hinge motor owner; HOLD/first_foot are not route success"))
    problems = physical_problems(result, config)
    result.update(problems=problems, physical_success=not problems,
        hold_success=not problems and config["mode"] == "hold", foot_success=not problems and config["mode"] == "first_foot",
        climb_success=not problems and config["mode"] == "route")
    save_recording(recorder, directory, "NEGATIVE" if problems else "SUCCESS",
        dict(timestep=config["dt"], foot_reference_mode="motor", profile=asdict(profile)))
    if transitions:
        arrays = {prefix + k: np.asarray([t[side][k] for t in transitions])
            for prefix, side in (("obs__", "before"), ("next__", "after")) for k in transitions[0][side]}
        arrays.update({k: np.asarray([t[k] for t in transitions]) for k in transitions[0] if k not in ("before", "after", "action", "reward")})
        arrays.update(actions=np.asarray([t["action"] for t in transitions]), rewards=np.asarray([t["reward"] for t in transitions]))
        with (directory / "causal_transitions.npz").open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    return result


def profile_summary(stats, wall_s, process_s):
    top = []
    for (filename, line, name), (primitive, calls, own, cumulative, callers) in sorted(
            stats.items(), key=lambda item: item[1][3], reverse=True)[:40]:
        top.append(dict(file=filename, line=line, function=name, primitive_calls=primitive,
            total_calls=calls, self_wall_s=own, cumulative_wall_s=cumulative))
    return dict(operation_wall_s=wall_s, operation_process_cpu_s=process_s, top_cumulative=top,
        timer="cProfile default wall timer; process_time separately measured",
        scope="Actual CPU reproduction/probe including imports, source, control, native integration, auditing and artifacts; "
              "not a raw native benchmark. Cumulative entries overlap and are not a time partition.")


def checked_tests():
    from scripts.run_reliability_tests import install_guards, install_io_fence, guard_child_processes
    guards = install_guards()
    install_io_fence(guards)
    guard_child_processes(guards)
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_macro2_followup_runner")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return dict(complete=result.wasSuccessful() and result.testsRun > 0 and not result.skipped and not guards.violations,
        tests_run=result.testsRun, failures=[(str(t), m) for t, m in result.failures],
        errors=[(str(t), m) for t, m in result.errors], skips=result.skipped, guard_violations=guards.violations,
        native_execution=False, training=False, scope="Guarded nonphysical dispatcher contracts only")


def runtime_smoke(directory):
    """Exercise real imports and bounded output without launching physics or tests."""
    from scripts.run_reliability_tests import install_guards
    guards = install_guards()
    import mujoco
    import numpy as np
    from scripts.functional_climbing_support import SparseRecorder
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    with (directory / "smoke.npz").open("xb") as stream:
        np.savez_compressed(stream, clocks=np.array([.001, .002]))
    return dict(complete=not guards.violations, guard_violations=guards.violations,
        native_execution=False, training=False, model_nq=model.nq,
        artifact_sha256=account.base.sha(directory / "smoke.npz"),
        scope="Supervised import/compile/artifact smoke only; unit tests run separately, no native integration")


def worker(request):
    started, cpu_started = time.perf_counter(), time.process_time()
    job = json.loads(Path(request).read_text())
    supervisor = account.Supervisor()
    budget = account.WorkerBudget(job, supervisor)  # Installs artifact limits BEFORE all application/test imports.
    directory = Path(job["output"])
    result, failure = None, None
    try:
        verify_inputs(job)
        quota, cap, envs = resources(job["kind"], job["config"])
        if job["quota"] != quota or job["runtime_cap_s"] != cap or job["envs"] != envs:
            raise ValueError("Request resource quotas differ from the bounded dispatcher")
        if job["kind"] == "check":
            result = runtime_smoke(directory)
        else:
            import cProfile
            import marshal
            profiler = cProfile.Profile() if job["config"]["profile_cpu"] else None
            wall, cpu = time.perf_counter(), time.process_time()
            try:
                if profiler is not None:
                    profiler.enable()
                with budget.native_guard():
                    result = reproduce(job, budget) if job["kind"] == "baseline" else probe(job, budget)
            finally:
                if profiler is not None:
                    profiler.disable()
                    elapsed, cpu_elapsed = time.perf_counter() - wall, time.process_time() - cpu
                    profiler.create_stats()
                    with (directory / "profile.pstats").open("xb") as stream:
                        marshal.dump(profiler.stats, stream)
                    account.base.write(directory / "profile.json", profile_summary(profiler.stats, elapsed, cpu_elapsed))
            problems = list(result.get("problems", [])) + physical_problems(
                result, job["config"], baseline=job["kind"] == "baseline")
            if (budget.actual["episodes"] != 1 or budget.actual["native_intervals"] != result.get("native_steps")
                    or budget.actual["policy_decisions"] != (0 if job["kind"] == "baseline" else len(result.get("decisions", [])))
                    or budget.actual["evaluation"] != quota["evaluation"] or budget.actual["teacher"] != quota["teacher"]
                    or budget.actual["optimizer_updates"] != 0):
                problems.append("actual counters differ from observed execution")
            result.update(problems=sorted(set(problems)), physical_success=not problems)
            if problems:
                result.update(complete=False, hold_success=False, foot_success=False, climb_success=False)
        verify_inputs(job)
        result.update(sources_unchanged=True, producer_git=job["producer_git"], world=job["config"]["world"],
            world_variation_implemented=job["config"]["world"] != "train_nominal", heldout_claim=False, training=False)
        json.dumps(result, allow_nan=False)  # Serialization failures must precede counter sealing/final receipts.
    except BaseException as exc:
        failure = dict(complete=False, physical_success=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    # Seal even handled failures. No work after this other than the exclusive final receipt.
    try:
        budget.finish()
    except BaseException as exc:
        failure = dict(complete=False, physical_success=False, error=f"Counter finalization failed: {type(exc).__name__}: {exc}",
            prior_failure=failure, actual_complete=False)
    payload = failure if failure is not None else result
    payload.update(actual_resources=dict(budget.actual), worker_elapsed_wall_s=time.perf_counter() - started,
        worker_process_cpu_s=time.process_time() - cpu_started,
        runtime_scope="Worker entry to final receipt; supervisor charged_runtime_s separately covers process start through cleanup")
    account.base.write(directory / ("failure.json" if failure is not None else "result.json"), payload)
    return 0 if failure is None and result.get("complete") is True else 1


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if args.status or args.recover:
        supervisor = account.Supervisor()
        print(json.dumps(supervisor.recover() if args.recover else supervisor.status(), indent=2))
        return 0
    try:
        config = configuration(args, json.loads(PROTOCOL.read_text()))
        quota, cap, envs = resources(args.kind, config)
        if args.guide:
            config.update(guide_binding(args.guide))
    except ValueError as exc:
        command.error(str(exc))
    if Path(sys.executable).absolute() != RUNTIME:
        raise ValueError("Use the canonical read-only Stage6 Python: " + str(RUNTIME))
    producer, sources = source_identity(args.kind)
    supervisor = account.Supervisor()
    job = supervisor.reserve(args.kind, config, quota, cap, pool=args.pool, envs=envs,
        frozen_sources=sources, producer=producer)
    try:
        account.base.write(Path(job["output"]) / "source_snapshot.json", snapshot(job))
        if source_identity(args.kind) != (producer, sources):
            raise ValueError("Source/HEAD changed between reservation and launch")
        verify_inputs(job)
    except BaseException:
        supervisor.cancel(job["id"])
        raise
    result = supervisor.execute(job, [str(RUNTIME), "-B", str(Path(__file__).resolve()),
        "--worker", str(Path(job["output"]) / "request.json")])
    print(json.dumps({k: result[k] for k in ("id", "state", "charged_runtime_s", "output", "details")}, indent=2))
    return 0 if result["state"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
