#!/usr/bin/env python3
"""Offline target10/636 parity worker, to be launched by Main's local Runner.

CLI: python -B -m scripts.local_policy_parity --config CONFIG --output DIRECTORY
Config: checkpoint (directory), native_results (qualification.json paths), and
optional checkpoint_pins (manifest.json/state.npz SHA256), gpu_release_trace
(*-traces.npz), feature_block_limits ({block: {atol, rtol}}), audit_records (bool,
default true). Paths are relative to the launch working directory, like the other
local workers. Output is DIRECTORY/result.json; run(config, output) returns that
same JSON-compatible dict. main(argv=None) returns 0 only for operational parity.

Imports/help/tests start no engines. Only the lazy GPU reference restores JAX,
requires TRACK_A_RUN_DIR == output and an actual GPU, and uses g.load_checkpoint
directly. There is no Supervisor, physics construction/integration, adaptation,
optimizer update, sampling, or replay. Gaussian parameters, never PRNG draws,
are compared. Missing record evidence is explicitly unavailable, not a pass.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ATOL, RTOL = 2e-6, 2e-5
SIZE, ACTIONS, ACTIVE = 636, 26, 10


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(output, report):
    output = Path(output)
    fd, temporary = tempfile.mkstemp(prefix=".parity-", dir=output)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, output / "result.json")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def compare_arrays(actual, expected, *, atol=ATOL, rtol=RTOL):
    """Finite, shape-strict allclose with errors in the original feature units."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    result = dict(passed=False, actual_shape=list(actual.shape), expected_shape=list(expected.shape),
        actual_dtype=str(actual.dtype), expected_dtype=str(expected.dtype), atol=atol, rtol=rtol,
        max_absolute_error=None, rms_error=None, mismatch_count=None)
    if actual.shape != expected.shape or not actual.size:
        return result
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return result
    difference = np.abs(a - b)
    mismatch = difference > atol + rtol * np.abs(b)
    worst = np.unravel_index(int(np.argmax(difference)), difference.shape)
    result.update(passed=not bool(np.any(mismatch)), max_absolute_error=float(np.max(difference)),
        rms_error=float(np.sqrt(np.mean(np.square(difference)))), mismatch_count=int(np.sum(mismatch)),
        worst_index=list(map(int, worst)), actual_at_worst=float(a[worst]), expected_at_worst=float(b[worst]))
    return result


def _vector(value, size):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Require a finite [{size}] vector")
    return result


def _layout(manifest):
    contracts = manifest["contracts"]
    action, observation = contracts["action"], contracts["observation"]
    if (observation["size"] != SIZE or action["size"] != ACTIONS
            or action["active_actions"] != ACTIVE or action["environment_size"] != ACTIVE
            or action["inactive_carrier"] != "exact_zero"
            or action["interface"] not in ("task_space_target", "task_space_reach")
            or manifest["config"]["mode"] != "scratch" or manifest["config"]["actor_mean_bound"] != 2.
            or manifest["config"]["active_actions"] != ACTIVE):
        raise ValueError("Require the explicit scratch target10/26, observation636 ABI")
    layout = observation["layout"]
    covered = []
    for name, bounds in layout.items():
        if (not isinstance(name, str) or not isinstance(bounds, list) or len(bounds) != 2
                or any(type(i) is not int for i in bounds) or not 0 <= bounds[0] < bounds[1] <= SIZE):
            raise ValueError("Invalid manifest observation layout")
        covered.extend(range(*bounds))
    if sorted(covered) != list(range(SIZE)):
        raise ValueError("Manifest observation blocks must partition all 636 features")
    for name, size in dict(qpos=32, qvel=31, feedforward=25, commands=9, cold_reference=25, torque=25).items():
        lo, hi = layout[name]
        if hi - lo != size:
            raise ValueError("Invalid manifest block width: " + name)
    return layout


def _load_gpu_reference(checkpoint, manifest, output):
    # This guard precedes even importing JAX or restoring its learner template.
    marker = os.environ.get("TRACK_A_RUN_DIR")
    if not marker or Path(marker).resolve() != Path(output).resolve():
        raise RuntimeError("GPU restore/inference must run under Main's local Runner (TRACK_A_RUN_DIR)")
    import jax
    import jax.numpy as jp

    devices = [device for device in jax.devices() if device.platform == "gpu"]
    if not devices:
        raise RuntimeError("Actual GPU required; CPU fallback is not parity evidence")
    spec = importlib.util.spec_from_file_location("_local_parity_gpu_learning", ROOT / "src/boulder_v1/gpu_learning.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    try:
        spec.loader.exec_module(g)
        learner, cfg, restored = g.load_checkpoint(checkpoint, expected_contracts=manifest["contracts"])
        if restored != manifest or any(int(getattr(learner, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples")):
            raise ValueError("Restored manifest or zero-BC provenance mismatch")

        @jax.jit
        def forward(observations):
            mean, log_std, _ = g.actor_critic(learner.params, g.normalize(learner.stats, observations), cfg.actor_mean_bound)
            action = jp.where(jp.arange(ACTIONS) < cfg.active_actions, jp.tanh(mean), 0.)
            return mean, log_std, action

        def reference(observations):
            values = forward(jax.device_put(np.asarray(observations, np.float32), devices[0]))
            return tuple(np.asarray(value) for value in values)

        return reference, dict(devices=[str(d) for d in devices], backend="gpu",
            reference="g.actor_critic(g.normalize(frozen_stats, actual_Native_observations))",
            learned_log_std=np.asarray(learner.params["log_std"]).tolist(),
            stats_adaptation=False, optimizer_updates=0, random_draws=0)
    finally:
        sys.modules.pop(spec.name, None)


def compare_policy_records(records, reference, *, sampling, std_scale=1.):
    """Compare logged physical NumPy forwards with a batched GPU callable.

    reference(float32[N,636]) returns (bounded_mean, clipped_log_std,
    inactive-zeroed_squashed_mean_action), each [N,26]. No actor is sampled here.
    Invalid/missing observations remain failures even if other records compare.
    """
    report = dict(passed=False, observations=len(records), compared_observations=0,
        failures=[], comparisons={}, records=[], gaussian_draws_compared=False)
    if sampling not in ("mean", "gaussian", "frozen_gaussian"):
        raise ValueError("Unknown Native policy sampling mode")
    if (type(std_scale) not in (float, int) or not np.isfinite(std_scale) or not .25 <= std_scale <= 2.
            or sampling == "mean" and std_scale != 1.):
        raise ValueError("Invalid recorded sampling standard deviation scale")
    valid, last_interval = [], -1
    for index, record in enumerate(records):
        try:
            interval = record["interval_index"]
            if (type(interval) is not int or interval <= last_interval
                    or type(record["task_interval_index"]) is not int or record["task_interval_index"] < 0
                    or record["inference_index"] != index + 1
                    or record.get("label") != "actual_current_physical_PRE_observation636"
                    or record.get("distribution_input") != "same_actual_PRE_observation_as_action"
                    or record.get("action_valid") is not True):
                raise ValueError("Missing actual same-forward observation/distribution provenance or invalid indices")
            last_interval = interval
            values = {name: _vector(record[name], size) for name, size in
                dict(observation=SIZE, bounded_latent_mean=ACTIONS, clipped_log_std=ACTIONS, carrier_action=ACTIONS).items()}
            if "learned_log_std" in record:
                values["learned_log_std"] = _vector(record["learned_log_std"], ACTIONS)
            if record.get("policy_sampling_std_scale") != std_scale:
                raise ValueError("Record and policy sampling std scales differ")
            valid.append((record, values))
        except (KeyError, TypeError, ValueError) as exc:
            report["failures"].append(dict(record_index=index, error=str(exc), **{k: record.get(k) for k in
                ("interval_index", "task_interval_index", "inference_index") if isinstance(record, dict)}))
    if not valid:
        report["failures"].append(dict(error="No comparable actual Native observations"))
        return report
    observations = np.stack([v["observation"] for _, v in valid]).astype(np.float32)
    gpu_mean, gpu_log_std, gpu_action = (np.asarray(v) for v in reference(observations))
    if any(v.shape != (len(valid), ACTIONS) for v in (gpu_mean, gpu_log_std, gpu_action)):
        raise ValueError("GPU reference must return three [N,26] arrays")
    native_mean = np.stack([v["bounded_latent_mean"] for _, v in valid]).astype(np.float32)
    native_log_std = np.stack([v["clipped_log_std"] for _, v in valid]).astype(np.float32)
    native_action = np.stack([v["carrier_action"] for _, v in valid])
    squashed = np.tanh(native_mean)
    squashed[:, ACTIVE:] = 0.
    pairs = dict(bounded_latent_mean=(gpu_mean, native_mean), clipped_log_std=(gpu_log_std, native_log_std),
        squashed_mean_action=(gpu_action, squashed),
        scaled_std=(np.exp(gpu_log_std) * std_scale, np.exp(native_log_std) * std_scale))
    if sampling == "mean":
        pairs["recorded_mean_action"] = (gpu_action, native_action)
    report["comparisons"] = {name: compare_arrays(*pair) for name, pair in pairs.items()}
    for i, (record, values) in enumerate(valid):
        checks = {name: compare_arrays(a[i], b[i]) for name, (a, b) in pairs.items()}
        carrier = values["carrier_action"]
        abi_valid = bool(np.all(np.abs(carrier) <= 1.) and np.all(carrier[ACTIVE:] == 0.))
        if "learned_log_std" in values:
            checks["learned_log_std_clip"] = compare_arrays(gpu_log_std[i], np.clip(values["learned_log_std"], -7., .5))
        report["records"].append(dict(interval_index=record["interval_index"],
            task_interval_index=record["task_interval_index"], inference_index=record["inference_index"],
            decision_index=record.get("decision_index"), action_abi_valid=abi_valid,
            recorded_carrier_action=carrier.tolist(), observation_sha256=hashlib.sha256(observations[i].tobytes()).hexdigest(),
            comparisons=checks, passed=abi_valid and all(c["passed"] for c in checks.values())))
    report["compared_observations"] = len(valid)
    report["passed"] = not report["failures"] and all(r["passed"] for r in report["records"])
    return report


def _contracts(native, manifest, checkpoint, pins):
    info, expected = native["policy_info"], manifest["contracts"]
    checks = dict(policy_contracts=info.get("contracts") == expected, policy_config=info.get("config") == manifest["config"],
        policy_period=native.get("policy_period_s") == expected["environment"]["policy_period_s"],
        raw_period=native.get("raw_metrics_period_s") == expected["environment"]["physics_timestep_s"],
        frozen_statistics=native.get("stats_adaptation") is False and native.get("optimizer_updates") == 0,
        no_preparation_inference=native.get("policy_preparation_inference_calls") == 0,
        same_forward_distribution=native.get("distribution_diagnostic_calls") == 0)
    source = native.get("policy_source") or {}
    checks["policy_source"] = (source.get("manifest_sha256") == pins["manifest.json"]
        and source.get("state_sha256") == pins["state.npz"]
        and Path(source.get("path", "")).absolute() == checkpoint)
    checks["info_source"] = info.get("source_checkpoint") == native.get("policy_source")
    controller, actual = expected["environment"]["controller"], native.get("controller", {})
    aliases = dict(effective_hinge_authority_rad_s="effective_rate_rad_s", integrator_rate_limit_rad_s="rate_limit_rad_s")
    for key in ("action_scale", "effective_hinge_authority_rad_s", "integrator_rate_limit_rad_s", "acceleration_limit_rad_s2",
            "gain_scale", "reference_tau_s", "reference_velocity_scale", "allocation_period_intervals"):
        checks["controller." + key] = key in controller and actual.get(aliases.get(key, key)) == controller[key]
    for key in ("id", "mode", "support_target", "sole_impedance", "stance_feedback_channel", "stance_feedback_threshold"):
        checks["controller." + key] = key in controller and actual.get(key) == controller[key]
    checks["actor_call_count"] = native.get("policy_inference_calls") == len(native.get("policy_observations", []))
    return dict(passed=all(checks.values()), checks=checks)


def _motor_model(xml):
    """Read only the explicit direct-motor XML used by this bank, not a model."""
    root = ET.fromstring(xml)
    motors = root.findall("./actuator/*")
    if (len(motors) != 25 or root.findall(".//include") or root.findall(".//default/motor")
            or root.findall(".//*[@childclass]")):
        raise ValueError("Require 25 explicit motors without inherited actuator settings/includes")
    gears, ranges, names = [], [], []
    for motor in motors:
        gear = np.fromstring(motor.attrib["gear"], sep=" ")
        bounds = np.fromstring(motor.attrib["ctrlrange"], sep=" ")
        if (motor.tag != "motor" or "class" in motor.attrib or gear.size not in (1, 6)
                or not np.isfinite(gear).all() or gear[0] <= 0 or np.any(gear[1:] != 0)
                or bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= 0 or bounds[0] != -bounds[1]
                or motor.get("ctrllimited") != "true" or motor.get("forcelimited", "false") != "false"):
            raise ValueError("Unsupported direct-motor gear/control range")
        gears.append(float(gear[0]))
        ranges.append(bounds)
        names.append(motor.attrib["joint"])
    joints = root.findall("./worldbody//joint")
    if (names != [j.attrib["name"] for j in joints] or any(j.get("type", "hinge") != "hinge" for j in joints)
            or len(root.findall("./worldbody//freejoint")) != 1):
        raise ValueError("Require bank motor order to equal the 25 scalar qpos[7:]/qvel[6:] hinges")
    gear, bounds = np.asarray(gears), np.asarray(ranges)
    return dict(gear=gear, ctrlrange=bounds, limits_Nm=gear * bounds[:, 1], joint_names=names)


def _integrated_commands(previous, action, task, controller, dt):
    rates = np.r_[controller["task_space_rates"], 0.]
    bounds = np.asarray(controller["command_bounds"])
    result = np.clip(previous + dt * rates * action[:9], bounds[:, 0], bounds[:, 1])
    target = (1. - np.clip(action[7], -1., 1.)) / 2.
    step = controller["support_target"]["slew_limit_per_s"] * dt
    result[7] = np.clip(previous[7] + np.clip(target - previous[7], -step, step), 0., 1.)
    result[8] = action[8] if task["operation"] in ("release", "transfer") and task["moving_limb"] in ("LEFT_HAND", "RIGHT_HAND") else 0.
    if task["moving_limb"] is None:
        result[4:7], result[7] = 0., 1.
    return result


def audit_native_records(path, native, manifest, bank, model):
    """Stream exact predecessor rows; never substitute the nearest rich sample."""
    layout = manifest["contracts"]["observation"]["layout"]
    controller = manifest["contracts"]["environment"]["controller"]
    dt = manifest["contracts"]["environment"]["physics_timestep_s"]
    report = dict(passed=None, coverage="unavailable", records=[], missing=[], failures=[],
        nonzero_corrections_checked=0, distinguishable_corrections_checked=0, motor_correction_leak_detected=False,
        correction_exclusion_evidence="not_exercised",
        scope="recorded encoder blocks, command integration, requested-torque clamp and motor gear mapping",
        not_audited=["full geometric motor-request mapper", "contact sensor reconstruction", "cross-backend dynamics"])
    path = Path(path)
    if not path.is_file() or model is None:
        report["missing"].append("Native JSONL or authenticated explicit motor XML unavailable")
        return report
    gear, limits = model["gear"], model["limits_Nm"]
    expected_records = {r["interval_index"]: r for r in native.get("policy_observations", [])}
    previous, seen = None, set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if type(row["interval_index"]) is not int or (previous is not None and row["interval_index"] <= previous["interval_index"]):
                    raise ValueError("Invalid/nonmonotonic Native interval index")
            except (KeyError, TypeError, ValueError) as exc:
                report["failures"].append(dict(line_number=line_number, error=str(exc)))
                previous = None
                continue
            snapshot = row.get("policy_inference")
            if snapshot is not None:
                index = row["interval_index"]
                seen.add(index)
                item = dict(interval_index=index, task_interval_index=row.get("task_interval_index"),
                    native_start_s=row.get("native_start_s"), native_end_s=row.get("native_end_s"),
                    previous_interval_index=previous.get("interval_index") if previous else None,
                    comparisons={}, missing=[], metadata={k: row[k] for k in
                        ("pre_qpos", "pre_qvel", "ctrl", "eq_active", "motor_feedforward_Nm", "sole_impedance_torque_Nm",
                         "requested_torque_Nm", "motor_applied_torque_Nm", "integrated") if k in row})
                checks = item["comparisons"]
                obs = _vector(snapshot["observation"], SIZE)
                logged = expected_records.get(index)
                checks["qualification_snapshot"] = dict(passed=logged == snapshot and snapshot["interval_index"] == index
                    and snapshot["task_interval_index"] == row.get("task_interval_index"))
                contiguous = bool(previous is not None and previous["interval_index"] == index - 1
                    and previous.get("integrated") is True and previous.get("native_end_s") is not None
                    and row.get("native_start_s") is not None
                    and abs(previous["native_end_s"] - row["native_start_s"]) <= 1e-10)
                item["previous_row_contiguous"] = contiguous
                if contiguous:
                    item["previous_metadata"] = {k: previous[k] for k in
                        ("ctrl", "eq_active", "native_end_s", "motor_applied_torque_Nm") if k in previous}
                for block, field in (("qpos", "pre_qpos"), ("qvel", "pre_qvel")):
                    if field in row:
                        checks["encoder." + block] = compare_arrays(obs[slice(*layout[block])], row[field])
                    else:
                        item["missing"].append(field)
                for block, field in (("commands", "commands"), ("reference", "reference"), ("rate", "reference_rate"),
                        ("torque", "motor_applied_torque_Nm")):
                    if contiguous and field in previous:
                        value = np.asarray(previous[field]) / gear if block == "torque" else previous[field]
                        checks["encoder." + block] = compare_arrays(obs[slice(*layout[block])], value)
                    else:
                        item["missing"].append("exact_previous_row." + field)
                expected_ff, correction = None, None
                if row.get("task_interval_index") == 0 and bank is not None:
                    expected_ff = _vector(bank["starts"][native["candidate"]]["stance_feedforward"], 25)
                    item["feedforward_source"] = "fixed_cold_bank_stance_feedforward_not_preparation_motor_blend"
                elif contiguous and previous.get("stage") == "task" and all(k in previous for k in
                        ("motor_feedforward_Nm", "sole_impedance_torque_Nm")):
                    correction = _vector(previous["sole_impedance_torque_Nm"], 25)
                    expected_ff = _vector(previous["motor_feedforward_Nm"], 25) - correction
                    item["feedforward_source"] = "exact_previous_task_motor_feedforward_minus_sole_impedance"
                    item["previous_native_end_s"] = previous["native_end_s"]
                if expected_ff is None:
                    item["missing"].append("allocator_only_feedforward_source")
                else:
                    checks["encoder.allocator_only_feedforward"] = compare_arrays(obs[slice(*layout["feedforward"])], expected_ff / gear)
                    if correction is not None and np.any(correction != 0.):
                        report["nonzero_corrections_checked"] += 1
                        item["correction_max_absolute_Nm"] = float(np.max(np.abs(correction)))
                        including = compare_arrays(obs[slice(*layout["feedforward"])], np.asarray(previous["motor_feedforward_Nm"]) / gear)
                        item["matches_motor_including_correction"] = including["passed"]
                        item["correction_distinguishable"] = not compare_arrays(expected_ff / gear,
                            np.asarray(previous["motor_feedforward_Nm"]) / gear)["passed"]
                        report["distinguishable_corrections_checked"] += int(item["correction_distinguishable"])
                        report["motor_correction_leak_detected"] |= including["passed"] and not checks["encoder.allocator_only_feedforward"]["passed"]
                if "action" in row:
                    action = _vector(row["action"], ACTIVE)
                    checks["held_raw_action"] = compare_arrays(action, np.asarray(snapshot["carrier_action"])[:ACTIVE])
                    if contiguous and "commands" in previous and "commands" in row:
                        expected = _integrated_commands(_vector(previous["commands"], 9), action, native["task"], controller, dt)
                        checks["command_integration"] = compare_arrays(row["commands"], expected, atol=1e-10, rtol=1e-10)
                    else:
                        item["missing"].append("exact_previous_commands_for_float64_integration")
                if all(k in row for k in ("requested_torque_Nm", "ctrl")):
                    checks["torque_clamp_to_ctrl"] = compare_arrays(row["ctrl"], np.clip(_vector(row["requested_torque_Nm"], 25), -limits, limits) / gear,
                        atol=1e-10, rtol=1e-10)
                    if row.get("integrated") and "motor_applied_torque_Nm" in row:
                        checks["ctrl_to_applied_motor_torque"] = compare_arrays(row["motor_applied_torque_Nm"], np.asarray(row["ctrl"]) * gear,
                            atol=1e-8, rtol=1e-10)
                else:
                    item["missing"].append("requested_torque_Nm/ctrl")
                if "motor_limits_Nm" in row:
                    checks["XML_motor_limits"] = compare_arrays(row["motor_limits_Nm"], limits, atol=1e-10, rtol=1e-10)
                report["records"].append(item)
            previous = row
    for index in sorted(set(expected_records) - seen):
        report["missing"].append(f"policy row {index}")
    failed = report["failures"] + [dict(interval_index=r["interval_index"], comparison=k) for r in report["records"]
        for k, check in r["comparisons"].items() if not check["passed"]]
    report["failures"] = failed
    if report["records"] or failed:
        report["passed"] = not failed
        report["coverage"] = "partial" if failed or report["missing"] or any(r["missing"] for r in report["records"]) else "complete"
    if report["nonzero_corrections_checked"]:
        report["correction_exclusion_evidence"] = "exercised" if report["distinguishable_corrections_checked"] else "below_tolerance"
    return report


def _feature_comparisons(trace_path, native, manifest, bank, pins, limits, native_initial_row=None):
    """Bind worlds using actual evaluation rows, not a guessed world//2 mapping."""
    report = dict(available=False, comparisons=[], uncertainties=[], physical_state_matched=False,
        scope="identical_cold_source_not_identical_settled_state_or_dynamics", failures=[])
    trace_path = Path(trace_path)
    suffix = "-traces.npz"
    if not trace_path.name.endswith(suffix):
        raise ValueError("GPU release trace must use the local worker's *-traces.npz format")
    evaluation_path = trace_path.with_name(trace_path.name[:-len(suffix)] + ".json")
    environment_path = trace_path.parent / "environment.json"
    if not evaluation_path.is_file() or not environment_path.is_file() or bank is None:
        report["uncertainties"].append("Evaluation rows, environment/bank identity unavailable; no candidate/world match inferred")
        return report
    evaluation, environment = _read(evaluation_path), _read(environment_path)
    report["source"] = dict(trace=str(trace_path), trace_sha256=_sha(trace_path),
        evaluation_sha256=_sha(evaluation_path), environment_sha256=_sha(environment_path))
    source = evaluation.get("checkpoint", {})
    if source.get("state_sha256") != pins["state.npz"] or Path(source.get("path", "")).absolute() != Path(native["policy_source"]["path"]).absolute():
        raise ValueError("GPU trace evaluation checkpoint differs from the compared checkpoint")
    native_bank = native["policy_info"]["bank_source"]
    if (environment.get("bank_sha256") != native_bank["sha256"]
            or environment.get("contracts", {}).get("observation") != manifest["contracts"]["observation"]
            or environment.get("contracts", {}).get("action") != manifest["contracts"]["action"]):
        raise ValueError("GPU trace bank/observation/action binding mismatch")
    candidate = native["candidate"]
    if type(candidate) is not int or not 0 <= candidate < len(bank["starts"]):
        raise ValueError("Invalid Native candidate index")
    pose = bank["starts"][candidate]
    if pose["id"] != native["start_id"] or not compare_arrays(native["cold_qpos"], pose["qpos"], atol=1e-12, rtol=0.)["passed"]:
        raise ValueError("Native candidate/start/cold-qpos binding mismatch")
    records = native.get("policy_observations", [])
    if not records or records[0].get("task_interval_index") != 0:
        report["uncertainties"].append("Actual Native first task observation unavailable")
        return report
    layout = manifest["contracts"]["observation"]["layout"]
    first = _vector(records[0]["observation"], SIZE)
    with np.load(trace_path, allow_pickle=False) as archive:
        obs = archive["obs"]
        if obs.ndim != 3 or not obs.shape[0] or obs.shape[2] != SIZE or archive["time_s"][0] != 0.:
            raise ValueError("Require actual GPU initial [time,world,636] observations at time zero")
        for row in evaluation["rows"]:
            if row.get("start_id") != native["start_id"] or row.get("start_index") != candidate:
                continue
            if row.get("task") != native["task"]:
                continue
            world = row["world"]
            if type(world) is not int or not 0 <= world < obs.shape[1]:
                raise ValueError("Invalid actual GPU evaluation world index")
            gpu = _vector(obs[0, world], SIZE)
            cold = compare_arrays(gpu[slice(*layout["cold_reference"])], np.asarray(pose["qpos"], np.float32)[7:])
            item = dict(world=world, candidate=candidate, start_id=pose["id"],
                native_interval_index=records[0]["interval_index"], native_task_interval_index=0,
                gpu_time_index=0, gpu_time_s=0., matched_cold_source=cold["passed"], cold_reference=cold,
                settled_state_matched=False, blocks={}, raw_physical_state={})
            for name, bounds in layout.items():
                tolerance = dict(atol=ATOL, rtol=RTOL) | limits.get(name, {})
                item["blocks"][name] = compare_arrays(gpu[slice(*bounds)], first[slice(*bounds)], **tolerance)
                item["blocks"][name]["slice"] = bounds
            for name in ("qpos", "qvel"):
                if name in archive:
                    metadata = (native_initial_row or {}).get("metadata", {})
                    value = metadata.get("pre_" + name, first[slice(*layout[name])])
                    item["raw_physical_state"][name] = compare_arrays(archive[name][0, world], value)
                    item["raw_physical_state"][name]["native_source"] = "JSONL_actual_PRE_float64" if "pre_" + name in metadata else "policy_observation_float32"
            if (native_initial_row or {}).get("previous_row_contiguous"):
                previous = native_initial_row["previous_metadata"]
                for name in ("ctrl", "eq_active"):
                    if name in archive and name in previous:
                        item["raw_physical_state"][name] = compare_arrays(archive[name][0, world], previous[name])
                        item["raw_physical_state"][name]["native_source"] = "exact_previous_applied_interval_not_post_action_policy_row"
            if not cold["passed"]:
                report["failures"].append(dict(world=world, error="GPU cold_reference does not match the bound candidate"))
            report["comparisons"].append(item)
    report["available"] = bool(report["comparisons"])
    if not report["available"]:
        report["uncertainties"].append("No actual evaluation row matches Native start index, start id and task")
    report["uncertainties"].append("Feature limits are diagnostic numerical budgets, not physics-conformance acceptance limits")
    return report


def run(config, output):
    """Always publish comparisons and operational failures, including failed tasks."""
    output = Path(output).absolute()
    report = dict(schema="local_policy_parity_v1", complete=False, operational_pass=False, distribution_pass=False,
        failures=[], native_results=[], atol=ATOL, rtol=RTOL, physical_conformance=False,
        native_integrations=0, random_draws=0, stats_adaptation=False, optimizer_updates=0)
    reference, manifest, pins, layout = None, None, None, None
    try:
        checkpoint = Path(config["checkpoint"]).absolute()
        if checkpoint != checkpoint.resolve() or any((checkpoint / n).is_symlink() for n in ("manifest.json", "state.npz")):
            raise ValueError("Require canonical checkpoint files")
        pins = {name: _sha(checkpoint / name) for name in ("manifest.json", "state.npz")}
        report["checkpoint"] = dict(path=str(checkpoint), pins=pins)
        manifest = _read(checkpoint / "manifest.json")
        if manifest["state_sha256"] != pins["state.npz"] or config.get("checkpoint_pins", pins) != pins:
            raise ValueError("Explicit checkpoint pin mismatch")
        layout = _layout(manifest)
        limits = config.get("feature_block_limits", {})
        for name, tolerance in limits.items():
            if name not in layout or not isinstance(tolerance, dict) or set(tolerance) - {"atol", "rtol"} or any(
                    type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in tolerance.values()):
                raise ValueError("Invalid feature block limit: " + name)
        paths = config["native_results"]
        if not isinstance(paths, list) or not paths or any(not isinstance(p, str) for p in paths):
            raise ValueError("Require nonempty native_results qualification.json paths")
        reference, report["GPU"] = _load_gpu_reference(checkpoint, manifest, output)
    except Exception as exc:
        report["failures"].append(dict(scope="initialization", type=type(exc).__name__, error=str(exc)))
        paths = config.get("native_results", []) if isinstance(config, dict) else []
        paths = paths if isinstance(paths, list) else []
    for path in paths:
        item = dict(path=str(path), failures=[], distribution=None, contracts=None, record_audit=None,
            initial_features=None, uncertainties=[])
        report["native_results"].append(item)
        try:
            native = _read(path)
            item["physical_outcome"] = {k: native.get(k) for k in ("status", "stop_reason", "physical_valid", "task_success",
                "native_intervals", "task_intervals", "candidate", "start_id")}
            if manifest is None or pins is None or layout is None:
                raise ValueError("No validated checkpoint manifest available")
            item["contracts"] = _contracts(native, manifest, checkpoint, pins)
            if not item["contracts"]["passed"]:
                item["failures"].append(dict(scope="contracts", checks=[k for k, v in item["contracts"]["checks"].items() if not v]))
            # A different checkpoint must never be mislabeled as same-input parity.
            if not all(item["contracts"]["checks"][k] for k in ("policy_source", "info_source", "policy_contracts", "policy_config")):
                raise ValueError("Native checkpoint identity or actor contract mismatch")
            if reference is None:
                raise ValueError("GPU reference unavailable")
            info = native["policy_info"]
            item["sampling"] = dict(mode=native["policy_sampling"], std_scale=info.get("policy_sampling_std_scale", 1.),
                native_rng=native.get("policy_rng"), draws_compared=False,
                reason="JAX and NumPy PCG64 draws are not bitwise equivalent; compare distribution parameters")
            item["distribution"] = compare_policy_records(native.get("policy_observations", []), reference,
                sampling=native["policy_sampling"], std_scale=info.get("policy_sampling_std_scale", 1.))
            if not item["distribution"]["passed"]:
                item["failures"].append(dict(scope="distribution", error="Same-input distribution/action comparison failed"))
            bank, model = None, None
            bank_source = info.get("bank_source")
            if bank_source:
                try:
                    if _sha(bank_source["path"]) != bank_source["sha256"]:
                        raise ValueError("Native bank pin mismatch")
                    bank = _read(bank_source["path"])
                    xml = bank["fixture_metadata"]["mjcf_xml"]
                    if hashlib.sha256(xml.encode()).hexdigest() != native["model_sha256"]:
                        raise ValueError("Native bank XML/model pin mismatch")
                    pose = bank["starts"][native["candidate"]]
                    if pose["id"] != native["start_id"] or pose["qpos"] != native["cold_qpos"]:
                        raise ValueError("Native bank cold-source binding mismatch")
                    model = _motor_model(xml)
                    item["motor_model"] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in model.items()}
                except OSError as exc:
                    item["uncertainties"].append("Native bank unavailable: " + str(exc))
            else:
                item["uncertainties"].append("Native bank source identity unavailable")
            model_path = Path(path).parent / "model.xml"
            if model is None and model_path.is_file():
                if _sha(model_path) != native["model_sha256"]:
                    raise ValueError("Native recorded XML/model pin mismatch")
                model = _motor_model(model_path.read_text(encoding="utf-8"))
                item["motor_model"] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in model.items()}
            if config.get("audit_records", True):
                item["record_audit"] = audit_native_records(Path(path).parent / "native-samples.jsonl", native, manifest, bank, model)
                if item["record_audit"]["passed"] is False:
                    item["failures"].append(dict(scope="record_audit", error="Recorded encoder/command/motor contract failed"))
            if config.get("gpu_release_trace"):
                initial_row = next((r for r in (item["record_audit"] or {}).get("records", [])
                    if r["task_interval_index"] == 0), None)
                item["initial_features"] = _feature_comparisons(config["gpu_release_trace"], native, manifest, bank, pins, limits, initial_row)
                item["failures"].extend(item["initial_features"]["failures"])
        except Exception as exc:
            item["failures"].append(dict(scope="native_result", type=type(exc).__name__, error=str(exc)))
    if pins is not None:
        try:
            if any(_sha(checkpoint / name) != value for name, value in pins.items()):
                raise ValueError("Checkpoint changed during parity comparison")
        except Exception as exc:
            report["failures"].append(dict(scope="checkpoint_recheck", error=str(exc)))
    report["distribution_pass"] = bool(report["native_results"]) and all(
        r["distribution"] is not None and r["distribution"]["passed"] for r in report["native_results"])
    report["operational_pass"] = report["distribution_pass"] and not report["failures"] and not any(
        r["failures"] for r in report["native_results"])
    report["complete"] = True
    report["status"] = "PASSED" if report["operational_pass"] else "FAILED"
    _write(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        config = _read(args.config)
    except Exception as exc:
        report = dict(schema="local_policy_parity_v1", complete=False, status="FAILED", operational_pass=False,
            distribution_pass=False, failures=[dict(scope="config", type=type(exc).__name__, error=str(exc))], native_results=[])
        _write(args.output, report)
        return 1
    report = run(config, args.output)
    return 0 if report["operational_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
