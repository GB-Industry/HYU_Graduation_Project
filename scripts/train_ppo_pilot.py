#!/usr/bin/env python3
"""Bounded, ordinary decision-time Scope A PPO pilot. Never runs on import.

Native execution requires a fresh passed mask audit and an exclusive output (or
its frozen manifest on resume). Resume restores an updated learner, NOT native
state: partial episodes are abandoned, never replayed. Dispatched but unconfirmed
decisions conservatively spend the same one-run budget as completed decisions.
Safety stops latch this output permanently; only external interruption permits
recovery, with trusted cumulative resource and decision evidence.
"""
from __future__ import annotations

import os

# Spawned children inherit these limits, before NumPy/Torch/native imports.
THREAD_LIMITS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _name in THREAD_LIMITS:
    os.environ[_name] = "1"

import argparse
from collections import Counter
from collections.abc import Mapping
import csv
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import partial
import getpass
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = {
    "algorithm": "MaskablePPO", "policy": "MultiInputPolicy", "n_envs": 4,
    "n_steps": 32, "batch_size": 64, "n_epochs": 3, "gamma": .99,
    "gae_lambda": .95, "learning_rate": .0003, "clip_range": .2,
    "ent_coef": .01, "vf_coef": .5, "max_grad_norm": .5,
    "net_arch": [64, 64], "seed": 314159, "checkpoints": [128, 256, 1024],
    "max_decisions": 1024, "device": "cpu", "max_rss_gib": 8,
    "max_wall_hours": 12,
}
EXPECTED_VERSIONS = {"stable-baselines3": "2.9.0", "sb3-contrib": "2.9.0",
                     "torch": "2.10.0", "psutil": "7.2.2",
                     "gymnasium": "1.4.0", "numpy": "2.5.3"}
ROLLOUT_DECISIONS = 128
SAFETY_LIMITS = {"post_update_kl": .2, "parameter_relative_l2": .1,
                 "parameter_max_abs_delta": .1, "native_command_timeout_s": 600.}


class PilotStop(RuntimeError):
    """Fail-closed numerical, provenance, budget or resource stop."""


class ExternalInterruption(PilotStop):
    """Only an explicit external signal/KeyboardInterrupt permits recovery."""


class LatchedSafetyStop(PilotStop):
    def __init__(self, marker):
        self.marker = marker
        super().__init__(marker["error"])


def json_value(value):
    if isinstance(value, Enum):
        return json_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(json_value(k)): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    return value


def atomic_json(path, value, exclusive=False):
    """Used for the ledger even while shared support is not yet importable."""
    path = Path(path)
    data = (json.dumps(json_value(value), sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode()
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
            temporary.unlink()
        else:
            os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def reject_json_constant(value):
    raise PilotStop(f"Nonfinite JSON constant: {value}")


def read_json(path):
    return json.loads(Path(path).read_text(), parse_constant=reject_json_constant)


def digest(value):
    return hashlib.sha256(json.dumps(json_value(value), sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_config(config):
    if not isinstance(config, dict) or set(config) - (set(DEFAULT_CONFIG) | {"target_kl"}):
        raise PilotStop("Unknown config keys; optimizer/normalization changes are forbidden")
    for name, expected in DEFAULT_CONFIG.items():
        if name not in config or isinstance(config[name], bool) or config[name] != expected:
            raise PilotStop(f"Frozen pilot config requires {name}={expected!r}")
        if isinstance(expected, int) and type(config[name]) is not int:
            raise PilotStop(f"{name} must be an integer, not an equal-valued float")
        if isinstance(expected, list) and (not isinstance(config[name], list)
                                          or any(type(v) is not int for v in config[name])):
            raise PilotStop(f"{name} must be a list of integers")
    target = config.get("target_kl", .03)
    if target is not None and (isinstance(target, bool) or not isinstance(target, (int, float))
                               or not math.isfinite(target) or not 0 < target <= .03):
        raise PilotStop("target_kl must be null or finite in (0, .03]")
    return dict(config, target_kl=target)


def validate_audit(report, hashes, case_names):
    required = ("audit_gate_passed", "mask_nontriviality_passed", "complete",
                "source_hashes_stable", "independent_spawned_workers",
                "reference_14_goals_4_weak_asymmetric_aborts_preserved")
    if any(report.get(key) is not True for key in required):
        raise PilotStop("Actual mask-audit report has not passed all native/nontriviality gates")
    if report.get("errors") != [] or report.get("episodes") != 18:
        raise PilotStop("Incomplete or erroneous audit evidence")
    gates = report.get("gates", {})
    required_gates = {"exact_18_fresh_native_witnesses", "mask_accounting_consistent",
                      "no_empty_actual_decision_masks", "not_nearly_all_success_singleton",
                      "multiple_choices_overall_gte_half", "multiple_choices_each_cell_gte_half",
                      "each_cell_has_native_goal"}
    if set(gates) != required_gates or any(v is not True for v in gates.values()):
        raise PilotStop("Missing/failed audit gates")
    if {c["scope_case"] for c in report.get("cells", [])} != set(case_names) or len(case_names) != 9:
        raise PilotStop("Audit must cover exactly the nine named Scope A cases")
    src = {k: v for k, v in hashes.items() if k.startswith("src/")}
    audited = report.get("source_hashes", {})
    if not src or src != {k: v for k, v in audited.items() if k.startswith("src/")}:
        raise PilotStop("Audit src hashes are stale")
    if report.get("source_hashes_end") != audited:
        raise PilotStop("Audit did not finish on its frozen sources")
    audit_name = "scripts/audit_pilot_masks.py"
    if audited.get(audit_name) != file_hash(ROOT / audit_name):
        raise PilotStop("Mask audit producer changed after evidence collection")


def resource_failure(state, config):
    if not isinstance(state, dict):
        return "Untrusted resource state: expected an object"
    for name in ("failure", "persistence_error"):
        value = state.get(name)
        if value is not None:
            return str(value) if isinstance(value, str) and value else f"Untrusted resource {name}"
    for name in ("wall_s", "peak_rss_bytes", "cpu_user_s", "cpu_system_s"):
        value = state.get(name)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            return f"Untrusted resource counter: {name}"
    if state["peak_rss_bytes"] > config["max_rss_gib"] * 1024 ** 3:
        return "Process-tree RSS exceeded 8 GiB (including previous peak)"
    if state["wall_s"] >= config["max_wall_hours"] * 3600:
        return "Cumulative active wall budget exhausted 12 hours"
    return None


def latch_safety_stop(output, error, resources=None, abandonment_reason="FAILED_CLOSED"):
    """Caller owns the run lock. Never replace or clear the first safety stop."""
    path = Path(output) / "safety_stop.json"
    marker = {"status": "FAILED_CLOSED", "error": str(error), "resources": resources,
              "abandonment_reason": abandonment_reason, "created_unix_s": time.time(),
              "renewed_authorization": False}
    if not path.exists() and not path.is_symlink():
        try:
            atomic_json(path, marker, exclusive=True)
            return marker
        except FileExistsError:
            pass  # The sampler/main may race to publish the same first stop.
    marker = read_json(path)
    if (not isinstance(marker, dict) or marker.get("status") != "FAILED_CLOSED"
            or not isinstance(marker.get("error"), str) or not marker["error"]
            or not isinstance(marker.get("abandonment_reason"), str)):
        raise PilotStop("Untrusted existing safety_stop.json; resume forbidden")
    return marker


def check_resume_safety(output, config, prior_report):
    """Under the run lock, before ledger recovery, checkpoint mirrors or workers."""
    output = Path(output)
    marker_path = output / "safety_stop.json"
    if marker_path.exists() or marker_path.is_symlink():
        raise LatchedSafetyStop(latch_safety_stop(output, "Existing run-level safety stop"))
    sessions = sorted(p for p in output.glob("session-*") if p.is_dir())
    reports = [prior_report] if prior_report is not None else []
    session_reports = {}
    resources = []
    for session in sessions:
        path = session / "report.json"
        if path.exists():
            session_reports[session] = read_json(path)
            reports.append(session_reports[session])
        path = session / "resource_state.json"
        if path.exists():
            resources.append(read_json(path))
    for report in reports:
        if not isinstance(report, dict):
            raise PilotStop("Untrusted previous run report")
        status = report.get("status")
        if (status not in ("INTERRUPTED", "CAP_REACHED", "RESIDUAL_BUDGET_BELOW_ROLLOUT")
                or (status == "INTERRUPTED" and report.get("abandonment_reason") != "EXTERNAL_INTERRUPTION")
                or (status != "INTERRUPTED" and report.get("error") is not None)):
            marker = latch_safety_stop(output, report.get("error") or f"Unsafe prior run status: {status}",
                report.get("resources"), report.get("abandonment_reason") or "FAILED_CLOSED")
            raise LatchedSafetyStop(marker)
        if report.get("resources") is not None:
            resources.append(report["resources"])
    # Include the committed checkpoint's resource history, not just the newest sample.
    state_path = output / "state.json"
    if state_path.exists():
        resources.append(read_json(state_path).get("resources"))
    for state in resources:
        failure = resource_failure(state, config)
        if failure:
            raise LatchedSafetyStop(latch_safety_stop(output, failure, state))
    latest_report = session_reports.get(sessions[-1]) if sessions else prior_report
    if latest_report is None:
        # Missing reports may be a SIGKILL. Do not infer a safe stop without a sample;
        # ledger/checkpoint/child-receipt consistency is still required by main.
        if not sessions or not (sessions[-1] / "resource_state.json").is_file():
            raise PilotStop("Unreported process exit has no trusted latest resource state")
        reason = "UNREPORTED_EXTERNAL_INTERRUPTION"
    else:
        reason = (latest_report["abandonment_reason"] if latest_report["status"] == "INTERRUPTED"
                  else latest_report["status"])
    if not resources:
        raise PilotStop("Resume has no trusted cumulative resource evidence")
    previous = {name: max(state[name] for state in resources)
                for name in ("wall_s", "peak_rss_bytes", "cpu_user_s", "cpu_system_s")}
    previous["failure"] = None
    return previous, reason


class DecisionLedger:
    """Durable write-ahead budget, not a per-learn or per-resume timestep count."""

    def __init__(self, path, cap=1024, resume=False):
        self.path, self.cap = Path(path), cap
        if resume:
            self.state = read_json(self.path)
            n = self.state.get("decisions_consumed")
            if (self.state.get("cap") != cap or type(n) is not int or not 0 <= n <= cap
                    or type(self.state.get("decisions_acknowledged")) is not int
                    or type(self.state.get("decisions_completed")) is not int
                    or not 0 <= self.state["decisions_acknowledged"] <= self.state["decisions_completed"] <= n
                    or n % 4):
                raise PilotStop("Invalid cumulative resume ledger")
            pending = self.state.get("pending")
            interrupted = self.state.get("interrupted_batches")
            if (not isinstance(interrupted, list)
                    or any(not isinstance(b, dict) or b.get("count") != 4 for b in interrupted)):
                raise PilotStop("Invalid interrupted batch history")
            if pending is not None:
                if (not isinstance(pending, dict) or type(pending.get("count")) is not int or pending["count"] != 4
                        or pending.get("end") != n):
                    raise PilotStop("Invalid pending native batch in resume ledger")
            accounted = self.state["decisions_acknowledged"] + sum(b["count"] for b in interrupted)
            if accounted + (pending["count"] if pending else 0) != n:
                raise PilotStop("Ledger completed/pending/interrupted counts do not reconcile")
            if pending is not None:
                self.state.setdefault("interrupted_batches", []).append(pending)
                self.state["pending"] = None
                self.flush()
        else:
            self.state = {"cap": cap, "decisions_consumed": 0, "decisions_acknowledged": 0, "decisions_completed": 0,
                          "pending": None, "interrupted_batches": [], "latest_checkpoint": None}
            atomic_json(self.path, self.state, exclusive=True)

    @property
    def consumed(self):
        return self.state["decisions_consumed"]

    @property
    def trainable_remaining(self):
        return (self.cap - self.consumed) // ROLLOUT_DECISIONS * ROLLOUT_DECISIONS

    def flush(self):
        atomic_json(self.path, self.state)

    def reserve(self, count=4):
        if count != 4 or self.state["pending"] is not None or self.consumed + count > self.cap:
            raise PilotStop("Native batch would exceed the one-run cap or overlap a pending batch")
        self.state["decisions_consumed"] += count
        self.state["pending"] = {"count": count, "end": self.consumed, "issued_unix_s": time.time()}
        self.flush()  # Must precede sending ANY native action.

    def acknowledge(self):
        if self.state["pending"] is None:
            raise PilotStop("Unreserved native decisions")
        self.state["decisions_acknowledged"] += self.state["pending"]["count"]
        self.state["decisions_completed"] += self.state["pending"]["count"]
        self.state["pending"] = None
        self.flush()


class ResourceSampler:
    """One sample/sec; sum RSS once per live PID (shared pages remain in RSS)."""

    def __init__(self, output, ledger, config, previous=None, run_output=None):
        import psutil
        self.psutil, self.parent = psutil, psutil.Process()
        self.output, self.ledger, self.config = Path(output), ledger, config
        self.run_output = Path(run_output) if run_output is not None else self.output
        self.started = time.monotonic()
        self.previous = previous or {}
        self.cpu = {}
        self.peak_rss = self.previous.get("peak_rss_bytes", 0)
        self.stop_event = threading.Event()
        self.failure = resource_failure(self.previous, config) if previous is not None else None
        self.persistence_error = None
        self.failure_persisted = False
        self.lock = threading.Lock()
        self.busy_since = None
        self.workers = None
        self.thread = threading.Thread(target=self.run, name="pilot-resources", daemon=True)

    def start(self):
        self.check()
        self.thread.start()

    def command_started(self):
        with self.lock:
            if self.busy_since is None:
                self.busy_since = time.monotonic()

    def command_finished(self):
        with self.lock:
            self.busy_since = None
        self.check()

    def check(self):
        self.failure = self.failure or resource_failure(self.snapshot(), self.config)
        if self.failure:
            self.persist_failure(self.failure)
            raise PilotStop(self.failure)

    def persist_failure(self, reason):
        self.failure = self.failure or reason
        try:
            if not self.failure_persisted:
                latch_safety_stop(self.run_output, self.failure, self.snapshot())
                atomic_json(self.output / "resource_state.json", self.snapshot())
                self.failure_persisted = True
        finally:
            self.terminate_workers()

    def terminate_workers(self):
        # Only our SubprocVecEnv workers, not unrelated children/resource trackers.
        for process in getattr(self.workers, "processes", ()):
            if process.is_alive():
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass

    def snapshot(self):
        wall = self.previous.get("wall_s", 0.) + time.monotonic() - self.started
        return {"wall_s": wall, "peak_rss_bytes": self.peak_rss,
                "cpu_user_s": self.previous.get("cpu_user_s", 0.) + sum(v[0] for v in self.cpu.values()),
                "cpu_system_s": self.previous.get("cpu_system_s", 0.) + sum(v[1] for v in self.cpu.values()),
                "decisions_per_hour": self.ledger.state["decisions_completed"] * 3600 / wall if wall else 0.,
                "dispatched_decisions_per_hour": self.ledger.consumed * 3600 / wall if wall else 0.,
                "rss_definition": "sum RSS once per unique live PID, including parent and all children; shared pages counted per process",
                "cpu_definition": "sampled CPU deltas; exited processes retain their last observed totals",
                "failure": self.failure, "persistence_error": self.persistence_error}

    def run(self):
        try:
            if self.failure:
                self.persist_failure(self.failure)
                return
            with (self.output / "resources.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["wall_s", "rss_bytes", "live_pids", "cpu_user_s", "cpu_system_s"])
                writer.writeheader()
                while not self.stop_event.is_set():
                    processes = {self.parent.pid: self.parent}
                    processes.update({p.pid: p for p in self.parent.children(recursive=True)})
                    rss = 0
                    for process in processes.values():
                        try:
                            rss += process.memory_info().rss
                            cpu = process.cpu_times()
                            key = (process.pid, process.create_time())
                            old = self.cpu.get(key)
                            if old is None:
                                # Do not charge parent CPU used before this invocation twice on resume.
                                base = (cpu.user, cpu.system) if process.pid == self.parent.pid else (0., 0.)
                            else:
                                base = old[2:]
                            self.cpu[key] = (cpu.user - base[0], cpu.system - base[1], *base)
                        except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                            continue
                    self.peak_rss = max(self.peak_rss, rss)
                    summary = self.snapshot()
                    with self.lock:
                        busy = self.busy_since
                    self.failure = self.failure or resource_failure(summary, self.config)
                    if not self.failure and busy is not None and time.monotonic() - busy > SAFETY_LIMITS["native_command_timeout_s"]:
                        self.failure = "Native worker command exceeded 600 seconds"
                    if self.failure:
                        self.persist_failure(self.failure)
                    writer.writerow({"wall_s": summary["wall_s"], "rss_bytes": rss,
                                     "live_pids": len(processes), "cpu_user_s": summary["cpu_user_s"],
                                     "cpu_system_s": summary["cpu_system_s"]})
                    stream.flush()
                    os.fsync(stream.fileno())
                    atomic_json(self.output / "resource_state.json", self.snapshot())
                    if self.failure:
                        return
                    self.stop_event.wait(1.)
        except Exception as error:
            self.failure = self.failure or f"Resource sampler failed: {type(error).__name__}: {error}"
            try:
                self.persist_failure(self.failure)
            except Exception as write_error:
                self.persistence_error = f"Safety/resource persistence failed: {type(write_error).__name__}: {write_error}"
                print(self.persistence_error, file=sys.stderr)

    def close(self):
        self.stop_event.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=5.)
        if self.failure:
            self.persist_failure(self.failure)
        atomic_json(self.output / "resource_state.json", self.snapshot())


# Optional imports let the CLI/ledger tests run before the separately owned install.
RL_IMPORT_ERROR = None
try:
    import numpy as np
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    import gymnasium as gym
    from sb3_contrib import MaskablePPO
    from sb3_contrib.ppo_mask.policies import MultiInputPolicy
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv
except ImportError as _error:
    RL_IMPORT_ERROR = str(_error)


def require_rl():
    if RL_IMPORT_ERROR is not None:
        raise PilotStop(f"Missing pilot dependencies (installation belongs to main): {RL_IMPORT_ERROR}")


def finite(name, value):
    valid = torch.isfinite(value).all().item() if isinstance(value, torch.Tensor) else np.isfinite(value).all()
    if not valid:
        raise PilotStop(f"Nonfinite {name}")


def check_distribution(masks, actions, probabilities, values, log_probs):
    masks = np.asarray(masks)
    actions = np.asarray(actions).reshape(-1)
    probabilities = np.asarray(probabilities)
    if (masks.ndim != 2 or masks.dtype != np.bool_ or probabilities.shape != masks.shape
            or not len(masks) or len(actions) != len(masks) or not masks.any(axis=1).all()):
        raise PilotStop("Malformed or all-zero structural action mask")
    if not np.issubdtype(actions.dtype, np.integer) or (actions < 0).any() or (actions >= masks.shape[1]).any():
        raise PilotStop("Invalid selected action index")
    if not masks[np.arange(len(actions)), actions].all():
        raise PilotStop("Selected action violates its pre-step structural mask")
    for name, value in (("probabilities", probabilities), ("values", values), ("log probabilities", log_probs)):
        finite(name, value)
    if np.asarray(values).size != len(actions) or np.asarray(log_probs).size != len(actions):
        raise PilotStop("Malformed value/log-probability batch")
    if ((probabilities < 0).any() or np.any(probabilities[~masks] != 0.)
            or not np.allclose(probabilities.sum(axis=1), 1., atol=2e-6, rtol=0.)):
        raise PilotStop("Masked probabilities must be zero and valid probabilities sum to one")
    selected = probabilities[np.arange(len(actions)), actions]
    if (selected <= 0).any() or not np.allclose(np.log(selected), np.asarray(log_probs).reshape(-1), atol=2e-5, rtol=2e-5):
        raise PilotStop("Selected-action log probability inconsistent with masked distribution")
    return {"decisions": len(actions), "multi_choice": int((masks.sum(axis=1) > 1).sum()),
            "mask_min": int(masks.sum(axis=1).min()), "mask_max": int(masks.sum(axis=1).max()),
            "invalid_probability_max": 0., "valid_probability_sum_max_error": float(np.abs(probabilities.sum(axis=1) - 1.).max()),
            "value_mean": float(np.asarray(values).mean())}


def check_update_limits(kl, relative_l2, max_abs_delta):
    for name, value in (("post-update KL", kl), ("parameter relative delta", relative_l2), ("parameter max delta", max_abs_delta)):
        if not math.isfinite(value):
            raise PilotStop(f"Nonfinite {name}")
    if (kl > SAFETY_LIMITS["post_update_kl"] or relative_l2 > SAFETY_LIMITS["parameter_relative_l2"]
            or max_abs_delta > SAFETY_LIMITS["parameter_max_abs_delta"]):
        raise PilotStop(f"Post-update safety limit exceeded: KL={kl:.6g}, relative L2={relative_l2:.6g}, max delta={max_abs_delta:.6g}")


if RL_IMPORT_ERROR is None:
    class CheckedMultiInputPolicy(MultiInputPolicy):
        """Same SB3 policy/optimizer, with pre-native forward validation only."""

        def forward(self, obs, deterministic=False, action_masks=None):
            if action_masks is None:
                raise PilotStop("Training forward requires structural masks")
            masks = np.asarray(action_masks)
            if masks.dtype != np.bool_ or masks.ndim != 2 or not masks.any(axis=1).all():
                raise PilotStop("All-zero or malformed mask before policy sampling")
            for name, value in obs.items():
                finite(f"observation {name}", value)
            actions, values, logs = super().forward(obs, deterministic, action_masks)
            with torch.no_grad():
                distribution = self.get_distribution(obs, action_masks=action_masks)
                check_distribution(masks, actions.detach().cpu().numpy(),
                                   distribution.distribution.probs.detach().cpu().numpy(),
                                   values.detach().cpu().numpy(), logs.detach().cpu().numpy())
            return actions, values, logs

        def evaluate_actions(self, obs, actions, action_masks=None):
            values, logs, entropy = super().evaluate_actions(obs, actions, action_masks)
            for name, value in (("minibatch values", values), ("minibatch log probabilities", logs),
                                ("minibatch entropy", entropy)):
                finite(name, value)
            return values, logs, entropy

        def predict_values(self, obs):
            values = super().predict_values(obs)
            finite("bootstrap values", values)
            return values


    class GuardedWorker(gym.Wrapper):
        """Reject bad requests before native work; durable completed-step receipts."""

        def __init__(self, env, output, frozen_hashes):
            super().__init__(env)
            self.output, self.frozen_hashes = Path(output), frozen_hashes
            self.completed = 0

        def action_masks(self):
            return self.env.action_masks()

        def reset(self, *, seed=None, options=None):
            from scripts.ppo_pilot_support import source_hashes
            if source_hashes() != self.frozen_hashes:
                raise PilotStop("Frozen sources changed before native reset")
            observation, info = self.env.reset(seed=seed, options=options)
            telemetry = info.get("pilot")
            if not isinstance(telemetry, dict):
                raise PilotStop("Worker reset omitted pilot telemetry")
            with (self.output / "resets.jsonl").open("a") as stream:
                stream.write(json.dumps(json_value(telemetry), allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            return observation, info

        def step(self, action):
            from scripts.ppo_pilot_support import source_hashes, write_json
            if source_hashes() != self.frozen_hashes:
                raise PilotStop("Frozen sources changed in native worker")
            mask = np.asarray(self.action_masks())
            if (mask.dtype != np.bool_ or mask.ndim != 1 or not mask.any()
                    or isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer))
                    or not 0 <= action < len(mask)
                    or not mask[action]):
                raise PilotStop("Worker rejected structurally invalid action BEFORE native step")
            result = self.env.step(action)
            self.completed += 1
            telemetry = result[4].get("pilot", {})
            write_json(self.output / "completed_steps.json", {"completed": self.completed,
                "last_episode_index": telemetry.get("episode_index"), "last_scope_case": telemetry.get("scope_case"),
                "last_episode_terminal": bool(result[2] or result[3])})
            return result


    class BudgetSubprocVecEnv(SubprocVecEnv):
        def __init__(self, env_fns, ledger, sampler):
            self.ledger, self.sampler = ledger, sampler
            sampler.workers = self
            sampler.check()
            sampler.command_started()
            try:
                super().__init__(env_fns, start_method="spawn")
            except BaseException:
                self.close()
                raise
            finally:
                sampler.command_finished()

        def step_async(self, actions):
            self.sampler.check()
            self.ledger.reserve(len(actions))
            self.sampler.command_started()
            super().step_async(actions)

        def step_wait(self):
            result = super().step_wait()
            self.ledger.acknowledge()
            self.sampler.command_finished()
            return result

        def reset(self):
            self.sampler.command_started()
            try:
                return super().reset()
            finally:
                self.sampler.command_finished()

        def env_method(self, method_name, *args, **kwargs):
            self.sampler.command_started()
            try:
                return super().env_method(method_name, *args, **kwargs)
            finally:
                self.sampler.command_finished()

        def has_attr(self, attr_name):
            self.sampler.command_started()
            try:
                return super().has_attr(attr_name)
            finally:
                self.sampler.command_finished()

        def get_attr(self, attr_name, indices=None):
            self.sampler.command_started()
            try:
                return super().get_attr(attr_name, indices)
            finally:
                self.sampler.command_finished()

        def env_is_wrapped(self, wrapper_class, indices=None):
            self.sampler.command_started()
            try:
                return super().env_is_wrapped(wrapper_class, indices)
            finally:
                self.sampler.command_finished()

        def close(self):
            # SB3's default close can block forever receiving a hung native step.
            if getattr(self, "closed", False):
                return
            for remote in getattr(self, "remotes", ()):
                try:
                    remote.send(("close", None))
                except (BrokenPipeError, EOFError, OSError):
                    pass
            for process in getattr(self, "processes", ()):
                process.join(timeout=2.)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2.)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=2.)
            for remote in getattr(self, "remotes", ()):
                remote.close()
            self.closed = True


    class PilotCallback(BaseCallback):
        def __init__(self, ledger=None, sampler=None, freeze_check=None):
            super().__init__()
            self.ledger, self.sampler, self.freeze_check = ledger, sampler, freeze_check
            self.rollout_checks = []
            self.telemetry = []
            self.episodes = []

        def _on_rollout_start(self):
            self.rollout_checks = []
            self.telemetry = []
            self.episodes = []

        def _on_step(self):
            if self.sampler:
                self.sampler.check()
            if self.freeze_check:
                self.freeze_check()
            if self.ledger and self.model.num_timesteps != self.ledger.consumed:
                raise PilotStop("SB3 timestep count differs from cumulative dispatched decision ledger")
            local = self.locals
            masks, actions = local["action_masks"], local["actions"]
            with torch.no_grad():
                distribution = self.model.policy.get_distribution(local["obs_tensor"], action_masks=masks)
                probs = distribution.distribution.probs.cpu().numpy()
            checked = check_distribution(masks, actions, probs, local["values"].cpu().numpy(),
                                         local["log_probs"].cpu().numpy())
            self.rollout_checks.append(checked)
            finite("step rewards", local["rewards"])
            for name, value in local["new_obs"].items():
                finite(f"next observation {name}", value)
            for info in local["infos"]:
                if self.ledger and "pilot" not in info:
                    raise PilotStop("Worker omitted shared-contract pilot telemetry")
                self.telemetry.append(info.get("pilot", {}))
                if "pilot_episode" in info:
                    if self.ledger and not isinstance(info.get("episode"), dict):
                        raise PilotStop("Terminal pilot episode omitted Monitor r/l/t")
                    self.episodes.append({"pilot_episode": info["pilot_episode"], "episode": info.get("episode")})
            return True

        def _on_rollout_end(self):
            # No checkpoint here: this rollout has NOT been optimized yet.
            for name in ("values", "log_probs", "advantages", "returns", "rewards"):
                finite(f"rollout {name}", getattr(self.model.rollout_buffer, name))
            self.model.pilot_rollout_evidence = {"mask_checks": self.rollout_checks,
                                                "telemetry": self.telemetry, "episodes": self.episodes}


    class CheckedMaskablePPO(MaskablePPO):
        """Delegate PPO math to pinned SB3; validate every optimizer step/update."""

        def _excluded_save_params(self):
            return super()._excluded_save_params() + ["pilot_after_update", "pilot_rollout_evidence", "pilot_last_metrics"]

        def train(self):
            before = [p.detach().clone() for p in self.policy.parameters()]
            steps = 0
            max_gradient = 0.

            def inspect_optimizer(optimizer, args, kwargs):
                nonlocal max_gradient
                for parameter in self.policy.parameters():
                    finite("parameter before optimizer step", parameter)
                    if parameter.grad is not None:
                        finite("clipped gradient", parameter.grad)
                        max_gradient = max(max_gradient, float(parameter.grad.detach().abs().max()))

            def after_optimizer(optimizer, args, kwargs):
                nonlocal steps
                steps += 1
                for parameter in self.policy.parameters():
                    finite("parameter after optimizer step", parameter)
                for state in optimizer.state.values():
                    for value in state.values():
                        if isinstance(value, torch.Tensor):
                            finite("optimizer state", value)

            pre = self.policy.optimizer.register_step_pre_hook(inspect_optimizer)
            post = self.policy.optimizer.register_step_post_hook(after_optimizer)
            try:
                super().train()
            finally:
                pre.remove()
                post.remove()
            norm_before = sum(float(p.square().sum()) for p in before) ** .5
            squared = 0.
            largest = 0.
            for old, new in zip(before, self.policy.parameters(), strict=True):
                finite("updated parameter", new)
                delta = new.detach() - old
                squared += float(delta.square().sum())
                largest = max(largest, float(delta.abs().max()))
            relative = squared ** .5 / max(norm_before, 1e-12)
            # Inspect the entire same rollout AFTER the update, without new native data.
            kls, ratios, value_means = [], [], []
            self.policy.set_training_mode(False)
            with torch.no_grad():
                for data in self.rollout_buffer.get(self.batch_size):
                    actions = data.actions.long().flatten()
                    values, logs, entropy = self.policy.evaluate_actions(data.observations, actions, action_masks=data.action_masks)
                    finite("updated values", values)
                    finite("updated log probabilities", logs)
                    finite("updated entropy", entropy)
                    distribution = self.policy.get_distribution(data.observations, action_masks=data.action_masks)
                    check_distribution(data.action_masks.cpu().numpy().astype(bool), actions.cpu().numpy(),
                                       distribution.distribution.probs.cpu().numpy(), values.cpu().numpy(), logs.cpu().numpy())
                    log_ratio = logs - data.old_log_prob
                    ratio = log_ratio.exp()
                    finite("updated importance ratio", ratio)
                    kls.extend(((ratio - 1) - log_ratio).cpu().tolist())
                    ratios.extend(ratio.cpu().tolist())
                    value_means.extend(values.flatten().cpu().tolist())
            kl = float(np.mean(kls))
            check_update_limits(kl, relative, largest)
            metrics = {}
            for name, value in self.logger.name_to_value.items():
                if name.startswith("train/"):
                    number = float(value)
                    if not math.isfinite(number):
                        if name != "train/explained_variance":
                            raise PilotStop(f"Nonfinite optimizer metric {name}")
                        metrics[name] = None  # Undefined for a constant return target.
                    else:
                        metrics[name] = number
            if metrics.get("train/approx_kl", 0.) > SAFETY_LIMITS["post_update_kl"]:
                raise PilotStop("Optimizer's approximate KL exceeded .2")
            if not steps:
                raise PilotStop("Rollout performed no optimizer updates; not an updated checkpoint")
            metrics.update(decisions=self.num_timesteps, optimizer_steps=steps,
                           max_abs_clipped_gradient=max_gradient, post_update_kl=kl,
                           parameter_relative_l2=relative, parameter_max_abs_delta=largest,
                           post_update_clip_fraction=float(np.mean(np.abs(np.asarray(ratios) - 1.) > .2)),
                           post_update_value_mean=float(np.mean(value_means)), numeric_checks_passed=True)
            metrics["policy_entropy"] = -metrics["train/entropy_loss"]
            evidence = getattr(self, "pilot_rollout_evidence", {})
            checks = evidence.get("mask_checks", [])
            metrics["mask_decisions_checked"] = sum(c["decisions"] for c in checks)
            metrics["mask_multi_choice_fraction"] = (sum(c["multi_choice"] for c in checks) / metrics["mask_decisions_checked"]
                                                      if checks else None)
            self.pilot_last_metrics = metrics
            after_update = getattr(self, "pilot_after_update", None)
            if after_update:
                after_update(self, metrics, evidence)


def make_worker(rank, output, seed, hashes):
    require_rl()
    import psutil
    from scripts.ppo_pilot_support import PilotEnv, write_json
    output = Path(output)
    output.mkdir()
    os.chdir(output)  # MuJoCo's process-local side-effect files must not collide.
    write_json(output / "worker.json", {"rank": rank, "pid": os.getpid(), "seed": seed,
                                       "process_create_time": psutil.Process().create_time(),
                                       "start_method": "spawn", "private_cwd": str(output),
                                       "thread_limits": {n: os.environ[n] for n in THREAD_LIMITS}}, exclusive=True)
    return GuardedWorker(PilotEnv(rank=rank, output=output, training=True, seed=seed), output, hashes)


def quiesce_previous_workers(output):
    """A SIGKILLed parent can leave a bounded native command running in an orphan."""
    import psutil
    for path in Path(output).glob("session-*/worker-*/worker.json"):
        identity = read_json(path)
        try:
            process = psutil.Process(identity["pid"])
            if process.create_time() != identity["process_create_time"]:
                continue  # Reused PID is NOT our worker.
            process.terminate()
            try:
                process.wait(timeout=2.)
            except psutil.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.)
        except psutil.NoSuchProcess:
            pass


def atomic_artifact(path, producer):
    path = Path(path)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}{path.suffix}")
    try:
        producer(temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(output, model, ledger, metrics, evidence, manifest_hash, resources):
    """State JSON is the transaction commit; orphan artifacts are never resumed."""
    output = Path(output)
    n = ledger.consumed
    if n != model.num_timesteps or ledger.state["pending"] is not None:
        raise PilotStop("Cannot checkpoint unacknowledged/uncounted decisions")
    model_path = output / f"model_{n}.zip"
    rng_path = output / f"rng_{n}.pt"
    state_path = output / f"checkpoint_{n}.json"
    if any(p.exists() for p in (model_path, rng_path, state_path)):
        raise PilotStop("Updated checkpoint already exists; refusing to overwrite evidence")
    atomic_artifact(model_path, lambda p: model.save(str(p)))
    atomic_artifact(rng_path, lambda p: torch.save({"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                                                  "python": random.getstate()}, p))
    state = {"decisions": n, "model_num_timesteps": model.num_timesteps,
             "decisions_completed": ledger.state["decisions_completed"],
             "updated": True, "metrics": metrics, "rollout_evidence": evidence,
             "manifest_sha256": manifest_hash, "model": model_path.name, "model_sha256": file_hash(model_path),
             "rng": rng_path.name, "rng_sha256": file_hash(rng_path), "resources": resources,
             "native_state_saved": False, "exact_trajectory_resume": False}
    atomic_json(state_path, state, exclusive=True)
    ledger.state["latest_checkpoint"] = {"state": state_path.name, "state_sha256": file_hash(state_path),
                                         "decisions": n}
    ledger.flush()
    publish_latest_checkpoint(output, state)
    return state


def publish_latest_checkpoint(output, state):
    # Repairable mirrors: the hash-verified ledger reference remains authoritative.
    output = Path(output)
    atomic_artifact(output / "model_latest.zip", lambda p: shutil.copyfile(output / state["model"], p))
    atomic_json(output / "state.json", state)


def validate_checkpoint(output, ledger, manifest_hash):
    reference = ledger.state.get("latest_checkpoint")
    if not reference:
        raise PilotStop("No committed updated checkpoint to resume; untrained/partial rollouts cannot resume")
    output = Path(output)
    path = output / reference["state"]
    if path.parent != output or path.is_symlink() or file_hash(path) != reference["state_sha256"]:
        raise PilotStop("Checkpoint state hash mismatch or unsafe reference")
    state = read_json(path)
    n = state.get("decisions")
    if (state.get("updated") is not True or state.get("manifest_sha256") != manifest_hash
            or type(n) is not int or n != reference["decisions"] or not 0 < n <= ledger.consumed
            or state.get("model_num_timesteps") != n or state.get("native_state_saved") is not False):
        raise PilotStop("Invalid updated checkpoint provenance/count")
    for name in ("model", "rng"):
        artifact = output / state[name]
        if artifact.parent != output or artifact.is_symlink() or file_hash(artifact) != state[f"{name}_sha256"]:
            raise PilotStop(f"Checkpoint {name} hash mismatch or unsafe reference")
    return state


def append_metrics(path, metrics):
    exists = Path(path).exists()
    with Path(path).open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics))
        if not exists:
            writer.writeheader()
        writer.writerow(metrics)
        stream.flush()
        os.fsync(stream.fileno())


def telemetry_summary(output):
    """Read preserved worker evidence; do not infer capabilities from pilot goals."""
    actions, episodes, resets, receipts, completed = [], [], [], 0, 0
    partial_episodes = []
    incomplete_lines = 0
    for session in sorted(Path(output).glob("session-*")):
        for worker in sorted(session.glob("worker-*")):
            worker_actions, worker_episodes, worker_resets = [], [], []
            receipt = worker / "completed_steps.json"
            worker_completed = 0
            if receipt.exists():
                worker_completed = read_json(receipt)["completed"]
                if type(worker_completed) is not int or worker_completed < 0:
                    raise PilotStop("Invalid completed child-step receipt")
                receipts += worker_completed
            for filename, destination in (("actions.jsonl", worker_actions), ("episodes.jsonl", worker_episodes),
                                          ("resets.jsonl", worker_resets)):
                path = worker / filename
                if path.exists():
                    lines = path.read_text().splitlines()
                    for index, line in enumerate(lines):
                        try:
                            destination.append(json.loads(line, parse_constant=reject_json_constant))
                        except json.JSONDecodeError:
                            if index != len(lines) - 1:
                                raise PilotStop("Corrupt durable worker telemetry")
                            incomplete_lines += 1
            actions.extend(worker_actions)
            episodes.extend(worker_episodes)
            resets.extend(worker_resets)
            # Support fsyncs actions before returning; a crash can precede our receipt.
            completed += max(worker_completed, len(worker_actions))
            terminal_indices = {e["episode_index"] for e in worker_episodes}
            for reset in worker_resets:
                index = reset["episode_index"]
                if index not in terminal_indices:
                    partial_episodes.append({"worker": str(worker.relative_to(output)),
                        "rank": reset["rank"], "episode_index": index, "scope_case": reset["scope_case"],
                        "completed_decisions": sum(a["episode_index"] == index for a in worker_actions),
                        "disposition": "DISCONTINUED_NO_REPLAY"})
    return {"actual_completed_decisions": completed,
            "completed_decisions_semantics": "durably confirmed lower bound; interrupted requests without receipts remain uncertain and spent",
            "durable_completed_step_receipts": receipts, "durable_action_rows": len(actions),
            "durable_episode_rows": len(episodes), "partial_jsonl_lines": incomplete_lines,
            "goal_episodes": sum(bool(e.get("goal_reached")) for e in episodes),
            "actor_status_counts": dict(Counter(str(a.get("status", "UNKNOWN")) for a in actions)),
            "requested_action_counts": dict(Counter(str(a["action_label"]) for a in actions)),
            "requested_action_index_counts": dict(Counter(str(a["action_index"]) for a in actions)),
            "actor_step_choices_by_case": {case: dict(Counter(a["action_label"] for a in actions if a["scope_case"] == case))
                                           for case in sorted({a["scope_case"] for a in actions})},
            "native_intervals": sum(a["native_intervals"] for a in actions),
            "source_native_intervals": sum(r["source_native_steps"] for r in resets),
            "physical_action_duration_s": sum(float(a.get("action_duration_s", 0.)) for a in actions),
            "source_physical_duration_s": sum(r["source_native_steps"] * .002 for r in resets),
            "mean_episode_return": sum(float(e["reward"]) for e in episodes) / len(episodes) if episodes else None,
            "discontinued_partial_episodes": partial_episodes}


def reconcile_completed_decisions(ledger, telemetry):
    observed = telemetry["actual_completed_decisions"]
    if (observed < ledger.state["decisions_completed"] or observed > ledger.consumed
            or observed < ledger.state["decisions_acknowledged"]):
        raise PilotStop("Durable child steps do not reconcile with the monotonic decision ledger")
    ledger.state["decisions_completed"] = observed
    ledger.flush()


def plot_curves(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = Path(output) / "metrics.csv"
    if not path.exists():
        return
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for ax, key in zip(axes.flat, ("train/loss", "policy_entropy", "post_update_kl", "post_update_value_mean",
                                  "episode_return_mean", "goal_episodes"), strict=True):
        pairs = [(float(r["decisions"]), float(r[key])) for r in rows if r.get(key) not in (None, "")]
        if pairs:
            ax.plot(*zip(*pairs), marker=".")
        ax.set(xlabel="Cumulative decisions (one run)", title=key)
    fig.suptitle("Scope A capped pilot: discovery only, no convergence claim")
    atomic_artifact(Path(output) / "training_curves.png", lambda p: fig.savefig(p))
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ppo_pilot.json")
    parser.add_argument("--output", default="outputs/stage6b-ppo-pilot")
    parser.add_argument("--audit-report", default="outputs/stage6b-ppo-mask-audit/report.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    require_rl()
    if sys.version_info < (3, 11):
        raise PilotStop("Python >=3.11 required")
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    from scripts.ppo_pilot_support import CASES, source_hashes, write_json
    import psutil  # noqa: F401 - confirm before authorizing a worker.
    import fcntl

    def resolve(path):
        path = Path(path)
        return path if path.is_absolute() else ROOT / path

    config_path, output, audit_path = map(resolve, (args.config, args.output, args.audit_report))
    if output.is_symlink() or not output.parent.is_dir():
        raise PilotStop("Verified output parent required; symlink output forbidden")
    config = validate_config(read_json(config_path))
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    for name, expected in EXPECTED_VERSIONS.items():
        allowed = (expected, expected + "+cpu") if name == "torch" else (expected,)
        if versions[name] not in allowed:
            raise PilotStop(f"Pinned dependency mismatch: {name}={versions[name]}, expected {expected}")
    if torch.version.cuda is not None:
        raise PilotStop("Pilot requires the CPU-only Torch build")
    versions.update({name: importlib.metadata.version(name) for name in ("mujoco", "matplotlib", "cloudpickle")})
    hashes = source_hashes()
    for required in ("scripts/ppo_pilot_support.py", "scripts/train_ppo_pilot.py"):
        if hashes.get(required) != file_hash(ROOT / required):
            raise PilotStop("Shared source_hashes must include support and training scripts")
    case_names = [c.name for c in CASES]
    audit = read_json(audit_path)
    validate_audit(audit, hashes, case_names)
    frozen = {"config": config, "config_file_sha256": file_hash(config_path),
              "source_hashes": hashes, "dependencies": versions, "python": sys.version,
              "executable": sys.executable, "audit_report_sha256": file_hash(audit_path),
              "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "test_file_sha256": file_hash(ROOT / "tests/test_ppo_pilot_training.py")}
    if args.resume:
        manifest = read_json(output / "manifest.json")
        if manifest.get("frozen") != frozen:
            raise PilotStop("Resume config/code/dependencies/audit/git/python do not match frozen manifest")
        if manifest.get("authorization", {}).get("user") != getpass.getuser():
            raise PilotStop("Resume authorization user differs")
    else:
        if output.exists():
            raise PilotStop("Output already exists; only --resume with its frozen manifest is allowed")
        output.mkdir()
        manifest = {"kind": "SCOPE_A_CAPPED_MASKABLE_PPO_PILOT", "frozen": frozen,
                    "created_unix_s": time.time(), "cases": json_value(CASES), "frozen_sha256": digest(frozen),
                    "authorization": {"scope": "A", "user": getpass.getuser(), "uid": os.getuid(),
                                      "basis": "Current user's explicit bounded pilot training request",
                                      "max_decisions_one_run_including_resume": 1024},
                    "safety_limits": SAFETY_LIMITS, "thread_limits": {n: os.environ[n] for n in THREAD_LIMITS},
                    "discount_contract": "ordinary_per_action", "reward_unchanged": True,
                    "observation_schema": 2, "observation_reward_normalization": False,
                    "optimizer": "unchanged SB3 default Adam", "native_state_replay": False,
                    "checkpoint_policy": "updated model + RNG + atomic committed state after every 128-decision rollout",
                    "historical_pretraining_flags_modified": False, "convergence_claim": False,
                    "capability_sensitive_policy_claim": False}
        write_json(output / "manifest.json", manifest, exclusive=True)
        provenance = output / "initial_sources"
        provenance.mkdir()
        for name in hashes:
            destination = provenance / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
            if file_hash(destination) != hashes[name]:
                raise PilotStop("Sources changed during physical initial provenance capture")
        shutil.copyfile(config_path, provenance / "config.json")
        shutil.copyfile(audit_path, provenance / "audit_report.json")
        shutil.copyfile(ROOT / "tests/test_ppo_pilot_training.py", provenance / "test_ppo_pilot_training.py")

    # An OS lock releases on process death; a second trainer cannot spend the ledger.
    lock = (output / ".run.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise PilotStop("Another trainer owns this one-run output")
    env = sampler = ledger = None
    status, error, session = "STOPPED", None, None
    prior_report = previous = safety_stop = None
    abandonment_reason = None
    resume_permitted = worker_launch_attempted = False
    previous_handlers = {}
    try:
        if args.resume:
            report_path = output / "report.json"
            prior_report = read_json(report_path) if report_path.exists() else None
            if prior_report is not None and not isinstance(prior_report, dict):
                prior_report = None
                raise PilotStop("Untrusted previous run report")
            previous, abandonment_reason = check_resume_safety(output, config, prior_report)
            resume_permitted = True
            quiesce_previous_workers(output)
        ledger = DecisionLedger(output / "ledger.json", resume=args.resume)
        prior_telemetry = telemetry_summary(output)
        reconcile_completed_decisions(ledger, prior_telemetry)
        manifest_hash = file_hash(output / "manifest.json")
        state = validate_checkpoint(output, ledger, manifest_hash) if args.resume else None
        if state:
            publish_latest_checkpoint(output, state)
        provenance = output / "initial_sources"
        initial_refs = {**hashes, "config.json": frozen["config_file_sha256"],
                        "audit_report.json": frozen["audit_report_sha256"],
                        "test_ppo_pilot_training.py": frozen["test_file_sha256"]}
        if any(file_hash(provenance / name) != sha for name, sha in initial_refs.items()):
            raise PilotStop("Physical initial provenance snapshot changed or is incomplete")
        if ledger.trainable_remaining:
            session_number = len(list(output.glob("session-*")))
            session = output / f"session-{session_number:03d}"
            session.mkdir()
            discontinued = prior_telemetry["discontinued_partial_episodes"] if args.resume else []
            write_json(session / "session.json", {"resume": args.resume, "start_decisions": ledger.consumed,
                "restored_updated_decisions": state["decisions"] if state else 0,
                "discarded_untrained_decisions": ledger.consumed - state["decisions"] if state else 0,
                "native_env_state_changed": bool(args.resume), "exact_trajectory_resume": False,
                "partial_episodes_abandoned": discontinued,
                "abandonment_reason": abandonment_reason,
                "old_worker_logs_preserved": True}, exclusive=True)
            sampler = ResourceSampler(session, ledger, config, previous, run_output=output)
            sampler.start()

            def interrupted(signum, frame):
                raise ExternalInterruption(f"External interruption signal {signum}")

            for signum in (signal.SIGTERM, signal.SIGINT):
                previous_handlers[signum] = signal.signal(signum, interrupted)

            def check_freeze():
                if (source_hashes() != hashes or file_hash(config_path) != frozen["config_file_sha256"]
                        or file_hash(audit_path) != frozen["audit_report_sha256"]
                        or file_hash(ROOT / "tests/test_ppo_pilot_training.py") != frozen["test_file_sha256"]):
                    raise PilotStop("Frozen source/config changed during run")
                sampler.check()

            check_freeze()
            worker_launch_attempted = True
            env = BudgetSubprocVecEnv([partial(make_worker, rank, str(session / f"worker-{rank}"),
                                                 config["seed"], hashes) for rank in range(4)], ledger, sampler)
            model_kwargs = {k: config[k] for k in ("n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
                           "learning_rate", "clip_range", "ent_coef", "vf_coef", "max_grad_norm", "seed", "device", "target_kl")}
            if args.resume:
                model = CheckedMaskablePPO.load(str(output / state["model"]), env=env, device="cpu", force_reset=True)
                rng = torch.load(output / state["rng"], map_location="cpu", weights_only=False)
                torch.set_rng_state(rng["torch"])
                np.random.set_state(rng["numpy"])
                random.setstate(rng["python"])
                model.num_timesteps = ledger.consumed  # Count discarded interrupted data too.
            else:
                model = CheckedMaskablePPO(CheckedMultiInputPolicy, env, policy_kwargs={"net_arch": config["net_arch"]},
                                           verbose=0, **model_kwargs)
                atomic_artifact(output / "untrained.zip", lambda p: model.save(str(p)))
                write_json(output / "untrained.json", {"decisions": 0, "updated": False,
                    "sha256": file_hash(output / "untrained.zip"), "manifest_sha256": manifest_hash}, exclusive=True)

            def after_update(model, metrics, evidence):
                check_freeze()
                if metrics["mask_decisions_checked"] != ROLLOUT_DECISIONS or metrics["numeric_checks_passed"] is not True:
                    raise PilotStop("Post-update checks did not cover the entire actual rollout")
                episodes = evidence.get("episodes", [])
                returns = [float(e["episode"]["r"]) for e in episodes if e.get("episode")]
                metrics["episode_return_mean"] = float(np.mean(returns)) if returns else None
                metrics["goal_episodes"] = sum(bool(e["pilot_episode"].get("goal_reached")) for e in episodes)
                committed = save_checkpoint(output, model, ledger, metrics, evidence, manifest_hash, sampler.snapshot())
                append_metrics(output / "metrics.csv", metrics)
                if model.num_timesteps in (128, 256):
                    # Focused checkpoint checks use the actual update, not extra native episodes.
                    validate_checkpoint(output, ledger, manifest_hash)
                    write_json(output / f"focused_checks_{model.num_timesteps}.json", {
                        "decisions": model.num_timesteps, "updated_checkpoint_verified": True,
                        "numeric_checks_passed": metrics["numeric_checks_passed"],
                        "mask_decisions_checked": metrics["mask_decisions_checked"],
                        "post_update_kl": metrics["post_update_kl"],
                        "parameter_relative_l2": metrics["parameter_relative_l2"],
                        "checkpoint_sha256": file_hash(output / f"checkpoint_{model.num_timesteps}.json"),
                        "native_decisions_for_checks": 0, "metrics": committed["metrics"]}, exclusive=True)
                print(json.dumps({"updated_decisions": model.num_timesteps, "post_update_kl": metrics["post_update_kl"],
                                  "checkpoint": f"model_{model.num_timesteps}.zip"}), flush=True)

            model.pilot_after_update = after_update
            callback = PilotCallback(ledger, sampler, check_freeze)
            # One learner/env lifetime: every128 update is committed, including 128/256/1024.
            # Constant LR/clip schedules avoid progress rescaling at checkpoint boundaries.
            model.learn(total_timesteps=ledger.trainable_remaining, reset_num_timesteps=False, callback=callback)
            check_freeze()
        status = "CAP_REACHED" if ledger.consumed == ledger.cap else "RESIDUAL_BUDGET_BELOW_ROLLOUT"
        abandonment_reason = status
    except BaseException as failure:
        error = f"{type(failure).__name__}: {failure}"
        if isinstance(failure, (ExternalInterruption, KeyboardInterrupt)):
            status, abandonment_reason = "INTERRUPTED", "EXTERNAL_INTERRUPTION"
        else:
            status = "FAILED_CLOSED"
            resources = sampler.snapshot() if sampler else previous
            safety_stop = (failure.marker if isinstance(failure, LatchedSafetyStop)
                           else latch_safety_stop(output, error, resources))
            error, abandonment_reason = safety_stop["error"], safety_stop["abandonment_reason"]
    finally:
        try:
            for resource in (env, sampler):
                if resource is not None:
                    try:
                        resource.close()
                    except BaseException as failure:
                        error = error or f"Cleanup failed: {type(failure).__name__}: {failure}"
                        status, abandonment_reason = "FAILED_CLOSED", "FAILED_CLOSED"
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
            if sampler and sampler.failure:
                error = sampler.failure
                status = "FAILED_CLOSED"
            telemetry = (prior_report or {}).get("telemetry")
            ledger_state = (prior_report or {}).get("ledger")
            if ledger is not None:
                ledger.flush()
                ledger_state = ledger.state
                try:
                    telemetry = telemetry_summary(output)
                    reconcile_completed_decisions(ledger, telemetry)
                except Exception as failure:
                    error = error or f"Telemetry validation failed: {type(failure).__name__}: {failure}"
                    status, telemetry = "FAILED_CLOSED", {"validation_error": str(failure)}
            elif (output / "ledger.json").is_file():
                # A refused resume reads evidence only; never recovers/refunds a pending batch.
                ledger_state = read_json(output / "ledger.json")
            resources = (sampler.snapshot() if sampler else
                         (safety_stop or {}).get("resources") or previous or (prior_report or {}).get("resources"))
            if status == "FAILED_CLOSED":
                safety_stop = safety_stop or latch_safety_stop(output, error or "Run failed closed", resources)
                error, abandonment_reason = safety_stop["error"], safety_stop["abandonment_reason"]
            report = dict(prior_report or {})
            report.update(status=status, error=error, abandonment_reason=abandonment_reason,
                          safety_stop=safety_stop, ledger=ledger_state, resources=resources,
                          telemetry=telemetry, scope="A", resume_attempted=bool(args.resume),
                          resume_permitted=resume_permitted, worker_launch_attempted=worker_launch_attempted,
                          native_state_changed_on_resume=bool(args.resume and worker_launch_attempted),
                          exact_trajectory_resume=False,
                          partial_episodes_abandoned_on_resume=bool(args.resume and worker_launch_attempted),
                          budget_semantics="All dispatched decisions spend the one-run cap; uncertain interrupted requests are never refunded/replayed",
                          interpretation="Pilot goal discovery only. No convergence or capability-sensitive action-change claim; separate later evaluation required.",
                          convergence_claim=False, capability_sensitive_policy_claim=False)
            # The immutable safety marker is published BEFORE any failed error report.
            write_json(output / "report.json", report)
            if session:
                write_json(session / "report.json", report)
            if ledger is not None:
                try:
                    plot_curves(output)
                except Exception as failure:
                    write_json(output / "plot_error.json", {"error": f"{type(failure).__name__}: {failure}",
                                                            "metrics_csv_preserved": True})
        except BaseException as failure:
            # I/O/finalization failures are not external-interruption authorization.
            # Persistence errors propagate visibly; a broken filesystem is not trusted.
            latch_safety_stop(output, error or f"Finalization failed: {type(failure).__name__}: {failure}",
                              sampler.snapshot() if sampler else previous)
            raise
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
    if error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PilotStop as failure:
        print(str(failure), file=sys.stderr)
        raise SystemExit(1)
