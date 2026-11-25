#!/usr/bin/env python3
"""Local layout proposals, static admission, and zero-action Native support probes.

Use local_training_runner with --config CONFIG --output {output} on this worker.
--mode proposals is pure. --mode static runs IK and source admission, never mj_step.
--mode qualify (default) additionally runs bounded Native all-four rest episodes.
The default train split does not expose the validation or test families.
"""
import argparse
import hashlib
import importlib
from pathlib import Path
import json
import math
import os
import signal
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import contact_task_native as native
from scripts.local_training_runner import atomic_json


class _Stopped(RuntimeError):
    pass


def _layouts(pure=False):
    package = native._api()[1].__package__ if pure else "boulder_v1"
    return importlib.import_module(package + ".diverse_layouts")


def _native_owner(factory):
    # A private module namespace only for this worker. Do not patch the shared
    # Native module/registry or intercept any physics, controller, or guard calls.
    spec = importlib.util.spec_from_file_location("_local_diverse_native_owner", native.__file__)
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    original = owner._backend

    def backend():
        value = original()
        value.make_fixture = factory
        return value

    owner._backend = backend
    return owner


def _native_rest(owner, bank, output, horizon, runtime, cancelled):
    from boulder_v1.support_allocation import support_allocation_scope

    with support_allocation_scope("constrained"):
        return owner.run_physical(bank, bank["tasks"][0], output, candidate=0, controller="task_space",
            horizon_s=horizon, control="zero", runtime_s=runtime, cancel_check=cancelled)


def _dynamic_summary(report, directory):
    count = report["native_intervals"]
    prep, evidence = report["source_preparation"], report["evidence"]
    status = report["status"]
    passed = count > 0 and report["physical_valid"] and report["task_success"]
    if passed:
        outcome = "native_support_pass"
    elif status in ("CANCELLED", "RUNTIME_LIMIT"):
        outcome = "interrupted"
    elif count == 0:
        outcome = "pre_step_rejection"
    else:
        outcome = "native_support_failed"
    effort = report["quality"]["all"]
    q_final = report.get("terminal_state", {}).get("qpos")
    q_cold = report.get("cold_qpos")
    return dict(outcome=outcome, reason=report["stop_reason"] or None, status=status,
        native_intervals=count, preparation_intervals=report["source_preparation_intervals"],
        task_intervals=report["task_intervals"], preparation_stable_window_s=prep.get("task_window_s"),
        task_stable_window_s=evidence.get("task_window_s"), physical_valid=report["physical_valid"],
        task_success=report["task_success"], absolute_motor_work_J=effort["absolute_work_J"],
        peak_motor_torque_Nm=max(effort["peak_torque_Nm"]), start_id=report["start_id"], directory=directory,
        terminal_root_displacement_m=math.dist(q_final[:3], q_cold[:3]) if q_final is not None and q_cold is not None
            and all(v is not None for v in q_final[:3]) else None)


def _terminal_record(directory, report):
    """Record exactly one integrated endpoint for the existing three-view renderer."""
    state = report["terminal_state"]
    with (directory / "trajectory.npz").open("xb") as stream:
        np.savez_compressed(stream, time_s=np.asarray([state["native_s"]]),
            **{k: np.asarray([state[k]]) for k in ("qpos", "qvel", "ctrl", "eq_active")},
            move_index=np.asarray([0]), phase=np.asarray(["support_rest"]))
    with (directory / "trajectory.npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    atomic_json(directory / "record.json", dict(format_version="native_sparse_skill_v1", dt_s=native.DT,
        model_xml_sha256=report["model_sha256"], trajectory_sha256=digest, source_time_s=state["native_s"],
        geometry_id=report["geometry_id"], scope="Literal final Native support endpoint; not a motion video"))


def run(config, output, *, mode="qualify", split="train", families=(), samples=None,
        dynamic_cases=None, cancel_check=lambda: False):
    output = Path(output).absolute()
    runner_output = os.environ.get("TRACK_A_RUN_DIR")
    if (not output.is_dir() or output != output.resolve()
            or runner_output is not None and output != Path(runner_output).resolve()):
        raise ValueError("Require the existing canonical Runner output directory")
    runtime, horizon = config["runtime_s"], config["dynamic_horizon_s"]
    cap = config["dynamic_cases"] if dynamic_cases is None else dynamic_cases
    if (mode not in ("proposals", "static", "qualify") or type(cap) is not int or not 0 <= cap <= 64
            or type(runtime) not in (int, float) or not 0 < runtime <= 1800
            or type(horizon) not in (int, float) or not .502 <= horizon <= 10
            or not math.isclose(horizon/native.DT, round(horizon/native.DT), rel_tol=0, abs_tol=1e-9)):
        raise ValueError("Invalid layout qualification mode, runtime, horizon, or dynamic case cap")
    cap = cap if mode == "qualify" else 0
    api = _layouts(pure=mode == "proposals")
    candidates = api.proposals(config, split=split, families=families, samples=samples)
    # With a short dynamic cap, visit one candidate per family before repeats.
    candidates.sort(key=lambda c: c["intent"]["index"])
    started, used, errors = time.monotonic(), 0, 0
    deadline = started + runtime

    def check():
        if cancel_check():
            raise _Stopped("cancelled")
        if time.monotonic() >= deadline:
            raise _Stopped("runtime_limit")

    # Only a fresh child of the supplied run directory. Failed/rejected banks and
    # partial progress remain inspectable; never overwrite a previous run.
    artifacts = output / "layouts"
    if (output/"result.json").exists() or (output/"result.json").is_symlink():
        raise FileExistsError("This layout worker output already has a result")
    artifacts.mkdir()
    rows = [dict(id=c["id"], geometry_id=c["geometry_id"], family=c["family"], partition=c["partition"],
        mechanical=c["support_geometry"], static=dict(outcome="pending"), dynamic=dict(outcome="pending"),
        bank=f"layouts/{c['id']}/bank.json") for c in candidates]
    banks = []
    manifest = dict(schema=api.SCHEMA, config=config, proposals=candidates, split=split,
        mode=mode, dynamic_case_cap=cap, qualification="No positives, learned actors, or transfers run. Family splits precede outcomes.")
    atomic_json(artifacts / "manifest.json", manifest)
    owner = _native_owner(api.make_fixture) if cap else None

    def publish(complete=False, reason=None):
        counts = dict(proposals=len(rows), ik_converged=sum(r["static"].get("ik_converged", 0) for r in rows),
            static_admitted=sum(r["static"].get("admitted_starts", 0) for r in rows), attempted_native_episodes=used,
            integrated_native_episodes=sum((r["dynamic"].get("native_intervals") or 0) > 0 for r in rows),
            native_support_pass=sum(r["dynamic"]["outcome"] == "native_support_pass" for r in rows), errors=errors)
        result = dict(complete=complete, status=("WORKER_ERROR" if errors else "COMPLETE" if complete else
            "STOPPED" if reason else "RUNNING"), stop_reason=reason, counts=counts, geometry_results=rows,
            native_intervals=None if any("native_intervals" in r["dynamic"] and r["dynamic"]["native_intervals"] is None for r in rows) else
                sum((r["dynamic"].get("native_intervals") or 0) for r in rows),
            gpu=dict(executed=False, mixed_geometry_vectorization=False,
                strategy="One environment per geometry; fixed round-robin task slots, independent admitted start resets. "
                    "Reuse across a block of updates or evaluation sweeps, then release before building the next group.",
                groups={s: api.geometry_groups(banks, s) for s in api.SPLITS}),
            dynamics_scope="Unchanged Native zero-action task-space rest, not transfer, GPU, policy, or training qualification.",
            scientific_gating="No outcome-based change to family membership or geometry. All rejections retained.",
            elapsed_s=time.monotonic()-started)
        atomic_json(output/"result.json", result)
        return result

    reason = None
    for candidate, row in zip(candidates, rows):
        try:
            check()
        except _Stopped as exc:
            reason = str(exc)
            break
        path = artifacts / candidate["id"]
        path.mkdir()
        bank = api.prepare_bank(candidate)
        static_outcome = "proposal_only" if mode == "proposals" else "evaluated"
        if mode != "proposals":
            try:
                api.admit_bank(candidate, bank, config["start_offsets_m"], check=check)
            except _Stopped as exc:
                static_outcome, reason = "interrupted", str(exc)
            except Exception as exc:
                static_outcome = "worker_error"
                row["static"]["reason"] = f"{type(exc).__name__}: {exc}"
                errors += 1
        # Native startup diagnostics contain numpy arrays and nullable metrics.
        bank = native._json(bank) if mode != "proposals" else bank
        attempts = bank.get("static_attempts", [])
        ik_passes = sum(bool((a["ik"] or {}).get("converged")) for a in attempts)
        if static_outcome == "evaluated":
            static_outcome = "admitted" if bank["starts"] else "admission_rejected" if ik_passes else "ik_rejected"
        row["static"].update(outcome=static_outcome, admitted_starts=len(bank["starts"]),
            ik_converged=ik_passes, attempts=attempts)
        atomic_json(path/"bank.json", bank)
        banks.append(bank)
        if reason or static_outcome == "worker_error":
            row["dynamic"] = dict(outcome="not_run", reason=reason or "static_worker_error")
        elif mode != "qualify" or not cap:
            row["dynamic"] = dict(outcome="not_run", reason="mode_or_cap")
        elif not bank["starts"] or used >= cap:
            row["dynamic"] = dict(outcome="not_run", reason="no_static_admission" if not bank["starts"] else "case_cap")
        else:
            episode = path/"native-rest"
            try:
                check()
                episode.mkdir()
                used += 1
                directory = str(episode.relative_to(output))
                report = _native_rest(owner, bank, episode, horizon, max(.001, deadline-time.monotonic()), cancel_check)
                row["dynamic"] = _dynamic_summary(report, directory)
                if row["dynamic"]["outcome"] == "interrupted":
                    reason = report["status"].lower()
                if row["dynamic"]["outcome"] == "native_support_pass":
                    try:
                        _terminal_record(episode, report)
                        row["dynamic"]["replay"] = directory
                    except (OSError, ValueError, KeyError) as exc:
                        row["dynamic"]["replay_error"] = str(exc)
            except _Stopped as exc:
                reason = str(exc)
                row["dynamic"] = dict(outcome="not_run", reason=reason)
            except Exception as exc:
                # The Native owner opens the trace before the first integration.
                # Once opened, preserve unknown partial exposure after faults.
                count = None if (episode/"native-samples.jsonl").exists() else 0
                row["dynamic"] = dict(outcome="worker_error", native_intervals=count, reason=f"{type(exc).__name__}: {exc}",
                    directory=str(episode.relative_to(output)))
                errors += 1
        publish(reason=reason)
        if reason:
            break
    return publish(complete=reason is None and not errors, reason=reason)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("proposals", "static", "qualify"), default="qualify")
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), default="train")
    parser.add_argument("--family", action="append", default=[])
    parser.add_argument("--samples-per-family", type=int)
    parser.add_argument("--dynamic-cases", type=int)
    args = parser.parse_args(argv)
    cancelled = threading.Event()
    handlers = {s: signal.signal(s, lambda *_: cancelled.set()) for s in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)}
    try:
        report = run(json.loads(args.config.read_text()), args.output, mode=args.mode,
            split=args.split, families=args.family, samples=args.samples_per_family, dynamic_cases=args.dynamic_cases,
            cancel_check=cancelled.is_set)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    print(json.dumps(dict(status=report["status"], counts=report["counts"])))
    return int(report["status"] == "WORKER_ERROR")


if __name__ == "__main__":
    sys.exit(main())
