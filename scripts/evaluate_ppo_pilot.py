#!/usr/bin/env python3
"""Frozen, resumable 72-episode pilot comparison, not a convergence certificate.

Seeds diversify action RNG only: named native resets are physically deterministic.
Reference route A is preregistered for every cell, never selected from outcomes.
Torch and PPO imports/model loading happen in spawned workers, not the parent.
Final evaluation requires a committed 1024-decision archive; --allow-partial
explicitly labels a positive updated early-stop checkpoint. Parent monitoring
caps RSS at 8 GiB, cumulative wall time at six hours and each episode at 1800 s.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
from importlib import metadata
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np

from scripts.ppo_pilot_support import CASES, PilotEnv, evidence_value, source_hashes, write_json

POLICIES = ("reference", "random", "untrained", "trained")
REFERENCE_ROUTE_A = (("RIGHT_HAND", "reach_target"), ("LEFT_FOOT", "foot_target"),
                     ("LEFT_HAND", "left_reach_target"))
CHECKPOINTS = ("untrained", "trained")
MONITOR_LIMITS = {"max_rss_bytes": 8 * 1024**3, "max_wall_time_s": 6 * 3600.,
                  "episode_timeout_s": 1800., "poll_interval_s": 1., "shutdown_grace_s": 2.}
_MODELS = {}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def value_sha(value):
    return hashlib.sha256(json.dumps(evidence_value(value), sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=invalid)
    return evidence_value(value)


def dependency_versions():
    versions = {}
    for name in ("numpy", "mujoco", "gymnasium", "torch", "stable-baselines3", "sb3-contrib", "psutil"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "dependencies": versions,
            "device": "cpu", "torch_threads": 1}


def resolve_checkpoints(run, configuration_hash, *, allow_partial=False):
    """Resolve immutable archives from the committed ledger, never latest mirrors."""
    run = Path(run).resolve()
    ledger_path = run / "ledger.json"
    ledger_hash = file_sha(ledger_path)
    ledger = read_json(ledger_path)
    reference = ledger.get("latest_checkpoint")
    if not isinstance(reference, dict):
        raise RuntimeError("No committed updated checkpoint; no trained-policy evaluation is available")
    consumed = ledger.get("decisions_consumed")
    if ledger.get("cap") != 1024 or type(consumed) is not int or not 0 <= consumed <= 1024:
        raise RuntimeError("Invalid authoritative training ledger budget")
    n = reference.get("decisions")
    if type(n) is not int or not 0 < n <= consumed or n > 1024:
        raise RuntimeError("Invalid committed updated checkpoint count")
    state_path = run / f"checkpoint_{n}.json"
    if (reference.get("state") != state_path.name or state_path.is_symlink()
            or file_sha(state_path) != reference.get("state_sha256")):
        raise RuntimeError("Authoritative checkpoint state hash/path mismatch")
    state = read_json(state_path)
    if (state.get("updated") is not True or state.get("decisions") != n
            or type(state.get("model_num_timesteps")) is not int or state["model_num_timesteps"] != n
            or state.get("manifest_sha256") != configuration_hash or state.get("native_state_saved") is not False
            or state.get("model") != f"model_{n}.zip"):
        raise RuntimeError("Invalid updated checkpoint manifest/archive provenance")
    if n != 1024 and not allow_partial:
        raise RuntimeError(f"Final evaluation requires 1024 updated decisions; committed checkpoint is {n}. "
                           "Use --allow-partial only for an explicitly labeled early-stop comparison")
    checkpoints = {}
    for policy, path, provenance_path in (
            ("untrained", run / "untrained.zip", run / "untrained.json"),
            ("trained", run / state["model"], state_path)):
        provenance_hash = file_sha(provenance_path) if policy == "untrained" else reference["state_sha256"]
        provenance = read_json(provenance_path) if policy == "untrained" else state
        expected = 0 if policy == "untrained" else n
        digest = file_sha(path)
        if (path.is_symlink() or provenance_path.is_symlink()
                or provenance.get("manifest_sha256") != configuration_hash
                or type(provenance.get("decisions")) is not int or provenance["decisions"] != expected
                or provenance.get("updated") is not (policy == "trained")
                or file_sha(provenance_path) != provenance_hash
                or provenance.get("sha256" if policy == "untrained" else "model_sha256") != digest):
            raise RuntimeError(f"Invalid immutable {policy} checkpoint provenance")
        checkpoints[policy] = {"path": str(path), "sha256": digest, "provenance_path": str(provenance_path),
            "provenance_sha256": provenance_hash, "decisions": expected, "updated": provenance["updated"]}
    if file_sha(ledger_path) != ledger_hash:
        raise RuntimeError("Authoritative checkpoint ledger changed during resolution")
    return checkpoints, {"path": str(ledger_path), "sha256": ledger_hash,
                         "latest_checkpoint": reference, "decisions_consumed": consumed}


class ActionPolicy:
    """The sampled actor sees only the original observation and structural mask."""

    def __init__(self, kind, checkpoint=None, model=None, expected_timesteps=None):
        if kind not in POLICIES:
            raise ValueError("Unknown evaluation policy")
        self.kind, self.model = kind, model
        self.load_wall_time_s, self.cache_hit = None, False
        self.worker_load_wall_time_s = None
        self.parameter_sha256 = None
        if kind in CHECKPOINTS and model is None:
            import torch
            from sb3_contrib import MaskablePPO

            torch.set_num_threads(1)
            path = Path(checkpoint).resolve()
            key = (str(path), file_sha(path))
            if key in _MODELS:
                self.model, self.worker_load_wall_time_s = _MODELS[key]
                self.cache_hit = True
            else:
                started = time.perf_counter()
                self.model = MaskablePPO.load(str(path), device="cpu")
                self.model.policy.set_training_mode(False)
                self.load_wall_time_s = time.perf_counter() - started
                self.worker_load_wall_time_s = self.load_wall_time_s
                _MODELS[key] = (self.model, self.worker_load_wall_time_s)
            digest = hashlib.sha256()
            for name, parameter in self.model.policy.named_parameters():
                values = parameter.detach().cpu().numpy()
                if not np.isfinite(values).all():
                    raise RuntimeError("Nonfinite checkpoint parameters")
                digest.update(name.encode())
                digest.update(str((values.shape, values.dtype)).encode())
                digest.update(values.tobytes())
            self.parameter_sha256 = digest.hexdigest()
        self.loaded_timesteps = None if self.model is None else getattr(self.model, "num_timesteps", None)
        if expected_timesteps is not None and (
                type(self.loaded_timesteps) is not int or self.loaded_timesteps != expected_timesteps):
            raise RuntimeError(f"Loaded archive timesteps {self.loaded_timesteps!r} do not match committed {expected_timesteps}")

    def start_episode(self, seed):
        self.rng = np.random.default_rng(seed)
        if self.kind in CHECKPOINTS:
            import torch
            torch.set_num_threads(1)
            torch.manual_seed(seed)

    def probabilities(self, observation, mask):
        """Optional common-initial-state checkpoint readout, not an action oracle."""
        if self.kind not in CHECKPOINTS:
            return None
        if not np.asarray(mask).any() or observation["observation_valid"][0] != 1:
            raise RuntimeError("Cannot measure probabilities on a terminal/invalid observation")
        import torch
        with torch.no_grad():
            tensor, _ = self.model.policy.obs_to_tensor(observation)
            distribution = self.model.policy.get_distribution(tensor, action_masks=mask)
            probabilities = distribution.distribution.probs.detach().cpu().numpy().reshape(-1)
        if (probabilities.shape != np.asarray(mask).shape or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or not math.isclose(float(probabilities.sum()), 1., abs_tol=1e-6)
                or (probabilities[~np.asarray(mask, dtype=bool)] != 0).any()):
            raise RuntimeError("Invalid masked checkpoint probability distribution")
        return probabilities.tolist()

    def act(self, observation, mask, *, env=None, decision=0):
        mask = np.asarray(mask)
        if mask.ndim != 1 or not np.isin(mask, (0, 1)).all() or not mask.any():
            raise RuntimeError("Cannot act on an invalid or terminal all-zero mask")
        if not np.array_equal(observation["action_mask"], mask) or observation["observation_valid"][0] != 1:
            raise RuntimeError("Actor observation and structural mask disagree")
        if not all(np.isfinite(v).all() for v in observation.values()):
            raise RuntimeError("Nonfinite actor observation")
        if self.kind == "reference":
            # No cell name, outcome, admission oracle or route-B selection here.
            if decision >= len(REFERENCE_ROUTE_A):
                return int(env.wait_action)
            from boulder_v1.schema import Limb
            limb, target = REFERENCE_ROUTE_A[decision]
            return int(env.action_index(Limb(limb), target))
        if self.kind == "random":
            return int(self.rng.choice(np.flatnonzero(mask)))
        action, _ = self.model.predict(observation, deterministic=False, action_masks=mask)
        array = np.asarray(action)
        if array.size != 1 or not np.issubdtype(array.dtype, np.integer):
            raise RuntimeError("Actor did not return one integer action")
        action = int(array.item())
        if not 0 <= action < len(mask) or not mask[action]:
            raise RuntimeError("Sampled PPO actor violated the unchanged structural mask")
        return action


def episode_key(policy, case_index, seed):
    return f"{policy}-case{case_index:02d}-seed{seed}"


def episode_identity(manifest, policy, case_index, seed):
    return {"manifest_sha256": value_sha(manifest), "source_hashes": manifest["source_hashes"],
            "configuration_sha256": manifest["configuration_sha256"],
            "checkpoint_sha256": manifest["checkpoints"].get(policy, {}).get("sha256"),
            "checkpoint_decisions": manifest["checkpoints"].get(policy, {}).get("decisions"),
            "trained_decisions": manifest["trained_decisions"], "partial_evaluation": manifest["partial_evaluation"],
            "seed": seed, "action_seed": seed + 100003 * case_index,
            "case_index": case_index, "scope_case": CASES[case_index].name, "policy": policy}


def resume_episode(path, identity):
    if not Path(path).exists():
        return None
    record = read_json(path)
    if (record.get("identity") != identity or record.get("complete") is not True
            or record.get("checkpoint_loaded_timesteps") != identity["checkpoint_decisions"]
            or identity["checkpoint_decisions"] is not None and type(record.get("checkpoint_loaded_timesteps")) is not int
            or record.get("episode", {}).get("evidence_valid") is not True
            or not record.get("traces") or len(record["traces"]) != record["episode"].get("action_count")
            or not (record["traces"][-1].get("terminated") or record["traces"][-1].get("truncated"))
            or record.get("payload_sha256") != value_sha({k: v for k, v in record.items() if k != "payload_sha256"})):
        raise RuntimeError(f"Existing episode does not match the frozen complete evidence: {path}")
    return record


def validate_freeze(manifest):
    if source_hashes() != manifest["source_hashes"] or file_sha(__file__) != manifest["evaluation_sha256"]:
        raise RuntimeError("Frozen pilot/evaluation sources changed")
    if dependency_versions() != manifest["versions"]:
        raise RuntimeError("Frozen dependency/device configuration changed")
    if file_sha(manifest["configuration_path"]) != manifest["configuration_sha256"]:
        raise RuntimeError("Frozen training configuration changed")
    if file_sha(manifest["ledger"]["path"]) != manifest["ledger"]["sha256"]:
        raise RuntimeError("Frozen authoritative checkpoint ledger changed")
    for checkpoint in manifest["checkpoints"].values():
        if file_sha(checkpoint["path"]) != checkpoint["sha256"]:
            raise RuntimeError("Frozen checkpoint changed")
        if file_sha(checkpoint["provenance_path"]) != checkpoint["provenance_sha256"]:
            raise RuntimeError("Frozen checkpoint provenance changed")


def evaluate_episode(manifest, policy, case_index, seed, output):
    """One fresh episode per job; exceptions never publish a completed record."""
    output = Path(output)
    identity = episode_identity(manifest, policy, case_index, seed)
    path = output / "episodes" / (episode_key(policy, case_index, seed) + ".json")
    validate_freeze(manifest)
    existing = resume_episode(path, identity)
    if existing is not None:
        return existing
    worker = output / "workers" / f"worker-{os.getpid()}"
    worker.mkdir(parents=True, exist_ok=True)
    os.chdir(worker)  # Native warning logs belong to this child, not the worktree.
    started = time.perf_counter()
    checkpoint = manifest["checkpoints"].get(policy, {})
    actor = ActionPolicy(policy, checkpoint.get("path"), expected_timesteps=checkpoint.get("decisions"))
    actor.start_episode(identity["action_seed"])
    env = PilotEnv(rank=0, output=str(worker), training=False, case_index=case_index, seed=seed)
    traces = []
    try:
        observation, source = env.reset(seed=seed)
        initial_observation = evidence_value(observation)
        initial_probabilities = actor.probabilities(observation, env.action_masks())
        while True:
            mask = env.action_masks()
            action = actor.act(observation, mask, env=env, decision=len(traces))
            observation, _, terminated, truncated, info = env.step(action)
            traces.append(info["pilot"])
            if terminated or truncated:
                break  # Never predict a terminal observation or all-zero mask.
        validate_freeze(manifest)
        checkpoint_loads = []
        for kind, checkpoint in manifest["checkpoints"].items():
            key = (str(Path(checkpoint["path"]).resolve()), checkpoint["sha256"])
            if key in _MODELS:
                model, load_wall = _MODELS[key]
                checkpoint_loads.append({"policy": kind, "checkpoint_sha256": checkpoint["sha256"],
                    "loaded_timesteps": model.num_timesteps, "wall_time_s": load_wall, "worker_pid": os.getpid()})
        record = {"identity": identity, "complete": True, "episode": info["pilot_episode"],
                  "source": source["pilot"], "initial_observation": initial_observation,
                  "initial_observation_sha256": value_sha(initial_observation),
                  "initial_masked_probabilities": initial_probabilities,
                  "traces": traces, "wall_time_s": time.perf_counter() - started,
                  "checkpoint_load_wall_time_s": actor.load_wall_time_s,
                  "checkpoint_cache_hit": actor.cache_hit, "worker_pid": os.getpid(),
                  "checkpoint_parameter_sha256": actor.parameter_sha256,
                  "checkpoint_loaded_timesteps": actor.loaded_timesteps,
                  "worker_checkpoint_loads": checkpoint_loads,
                  "device": "cpu", "torch_threads": 1 if policy in CHECKPOINTS else None,
                  "seed_scope": "action_rng_only; physical reset deterministic; reference repeats not independent physics"}
        record["payload_sha256"] = value_sha(record)
        write_json(path, record, exclusive=True)
        return evidence_value(record)
    finally:
        env.close()


def load_worker_checkpoints(manifest):
    """Verify both archive counts in each child before any native episode starts."""
    validate_freeze(manifest)
    for policy in CHECKPOINTS:
        checkpoint = manifest["checkpoints"][policy]
        ActionPolicy(policy, checkpoint["path"], expected_timesteps=checkpoint["decisions"])
    validate_freeze(manifest)


def process_tree_rss():
    import psutil

    parent = psutil.Process()
    processes = {p.pid: p for p in [parent, *parent.children(recursive=True)]}
    rss, live = 0, []
    for process in processes.values():
        try:
            rss += process.memory_info().rss
            live.append(process.pid)
        except psutil.NoSuchProcess:
            continue
    return {"rss_bytes": rss, "live_pids": sorted(live)}


def shutdown_pool(pool, futures, *, abort, grace_s):
    """Only owned pool workers are killed; no executor/context-manager wait."""
    processes = tuple((pool._processes or {}).values())
    errors = []
    for future in futures:
        future.cancel()
    if abort:
        for process in processes:
            try:
                if process.is_alive():
                    process.terminate()
            except Exception as failure:
                errors.append(f"terminate: {type(failure).__name__}: {failure}")
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except Exception as failure:
        errors.append(f"shutdown: {type(failure).__name__}: {failure}")
    for kill in (False, True):
        deadline = time.monotonic() + grace_s
        for process in processes:
            try:
                if kill and process.is_alive():
                    process.kill()
                process.join(timeout=max(0., deadline - time.monotonic()))
            except Exception as failure:
                errors.append(f"worker cleanup: {type(failure).__name__}: {failure}")
    for process in processes:
        try:
            if process.is_alive():
                errors.append("Owned evaluation worker survived bounded terminate/kill cleanup")
        except Exception as failure:
            errors.append(f"worker exit inspection: {type(failure).__name__}: {failure}")
    return errors


def collect_episodes(manifest, pending, output, records):
    """At most n_workers dispatched tasks; periodic freeze/resource/deadline checks."""
    output = Path(output)
    limits = manifest["monitor_limits"]
    started = time.monotonic()
    resources = {"peak_rss_bytes": None, "rss_scope": "sum RSS once per live parent/descendant PID",
                 "limits": limits, "last_sample": None}
    errors, active, todo, pool = [], {}, list(pending), None
    stage = "pool_start"
    previous_wall_s = 0.

    def check_monitor():
        validate_freeze(manifest)
        sample = process_tree_rss()
        resources["last_sample"] = sample
        resources["peak_rss_bytes"] = max(resources["peak_rss_bytes"] or 0, sample["rss_bytes"])
        now = time.monotonic()
        if sample["rss_bytes"] > limits["max_rss_bytes"]:
            raise RuntimeError("Evaluation process-tree RSS exceeded 8 GiB")
        if previous_wall_s + now - started >= limits["max_wall_time_s"]:
            raise RuntimeError("Evaluation exceeded the six-hour wall deadline")
        for task in active.values():
            if now - task["started"] >= limits["episode_timeout_s"]:
                raise RuntimeError(f"Episode deadline exceeded: {episode_key(*task['job'])} (1800 seconds)")

    try:
        progress_path = output / "progress.json"
        if progress_path.exists():
            previous = read_json(progress_path)
            if previous.get("manifest_sha256") != value_sha(manifest):
                raise RuntimeError("Progress belongs to a different frozen evaluation")
            previous_wall_s = previous["resources"]["cumulative_wall_time_s"]
            if (isinstance(previous_wall_s, bool) or not isinstance(previous_wall_s, (int, float))
                    or previous_wall_s < 0):
                raise RuntimeError("Invalid cumulative evaluation wall budget")
            resources["peak_rss_bytes"] = previous["resources"]["peak_rss_bytes"]
        pool = ProcessPoolExecutor(max_workers=manifest["workers"], mp_context=mp.get_context("spawn"),
                                   initializer=load_worker_checkpoints, initargs=(manifest,))
        while todo or active:
            stage = "monitor"
            check_monitor()
            while todo and len(active) < manifest["workers"]:
                job = todo.pop(0)
                stage = episode_key(*job)
                dispatched = time.monotonic()
                future = pool.submit(evaluate_episode, manifest, *job, str(output))
                active[future] = {"job": job, "started": dispatched}
            done, _ = wait(tuple(active), timeout=limits["poll_interval_s"], return_when=FIRST_COMPLETED)
            stage = "monitor"
            check_monitor()  # Also checked when every native worker is busy/hung.
            for future in done:
                stage = episode_key(*active[future]["job"])
                records.append(future.result())
                del active[future]
            stage = "progress"
            resources["cumulative_wall_time_s"] = previous_wall_s + time.monotonic() - started
            write_json(output / "progress.json", {"completed": len(records), "requested": manifest["requested_episodes"],
                "manifest_sha256": value_sha(manifest), "errors": errors, "incomplete": True,
                "wall_time_s": time.monotonic() - started, "resources": resources})
            if done:
                print(f"[EVALUATION] {len(records)}/{manifest['requested_episodes']} complete", flush=True)
    except BaseException as failure:
        errors.append({"episode": stage, "error": f"{type(failure).__name__}: {failure}"})
    finally:
        if pool is not None:
            cleanup_errors = shutdown_pool(pool, tuple(active), abort=bool(errors), grace_s=limits["shutdown_grace_s"])
            errors.extend({"episode": "cleanup", "error": error} for error in cleanup_errors)
        resources["wall_time_s"] = time.monotonic() - started
        resources["cumulative_wall_time_s"] = previous_wall_s + resources["wall_time_s"]
        try:
            write_json(output / "progress.json", {"completed": len(records), "requested": manifest["requested_episodes"],
                "manifest_sha256": value_sha(manifest), "errors": errors, "incomplete": True,
                "wall_time_s": resources["wall_time_s"], "resources": resources})
        except Exception as failure:
            errors.append({"episode": "progress_cleanup", "error": f"{type(failure).__name__}: {failure}"})
    return errors, resources


def wilson_interval(goals, n):
    if n < 0 or not 0 <= goals <= n:
        raise ValueError("Invalid binomial counts")
    if n == 0:
        return None
    z = 1.959963984540054
    p, denominator = goals / n, 1. + z * z / n
    center = (p + z * z / (2. * n)) / denominator
    half = z * math.sqrt(p * (1. - p) / n + z * z / (4. * n * n)) / denominator
    return [max(0., center - half), min(1., center + half)]


def summarize(records, *, seeds=(7001, 7002), trained_decisions=None):
    """Descriptive bounded-bank comparisons; no confidence/convergence gate."""
    cells, choices, comparisons, probability_changes = [], [], [], []
    keys = [(r["identity"]["policy"], r["identity"]["case_index"], r["identity"]["seed"]) for r in records]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate evaluation episodes")
    contexts = {(r["identity"]["trained_decisions"], r["identity"]["partial_evaluation"]) for r in records}
    if len(contexts) > 1:
        raise RuntimeError("Evaluation records mix partial/final checkpoints")
    if trained_decisions is not None:
        context = (trained_decisions, trained_decisions < 1024)
        if contexts and contexts != {context}:
            raise RuntimeError("Records do not match the declared trained checkpoint")
    else:
        context = next(iter(contexts)) if contexts else (None, None)
    trained_decisions, partial = context
    trained_label = (f"trained@{trained_decisions} updated decisions" + (" (PARTIAL EARLY STOP)" if partial else " (FINAL)")) \
        if trained_decisions is not None else "trained checkpoint unavailable"
    lookup = dict(zip(keys, records))
    for index, case in enumerate(CASES):
        for policy in POLICIES:
            runs = [lookup[(policy, index, seed)] for seed in seeds if (policy, index, seed) in lookup]
            episodes = [r["episode"] for r in runs]
            goals = sum(e["goal_reached"] for e in episodes)
            def mean(key):
                values = [e[key] for e in episodes if e.get(key) is not None]
                return sum(values) / len(values) if values else None
            terms = sorted({key for e in episodes for key in e["reward_terms"]})
            cells.append({"scope_case": case.name, "policy": policy, "policy_label": trained_label if policy == "trained" else policy,
                "goals": goals, "n": len(runs),
                "goal_fraction": goals / len(runs) if runs else None, "wilson95": wilson_interval(goals, len(runs)),
                "means": {k: mean(k) for k in ("pelvis_gain_m", "com_gain_m", "native_duration_s", "action_count",
                    "rejections", "invalid_actions", "contact_invalid_decisions", "physical_failure", "large_fall",
                    "support_admission_failures", "reward")},
                "mean_reward_terms": {k: sum(e["reward_terms"].get(k, 0.) for e in episodes) / len(runs) for k in terms},
                "first_actions": [e["first_action"] for e in episodes],
                "full_action_traces": [e["action_labels"] for e in episodes],
                "native_contact_failure_classes": dict(sum((Counter(e["native_contact_failure_classes"])
                                                            for e in episodes), Counter())),
                "control_failure_classes": dict(sum((Counter(e["control_failure_classes"])
                                                      for e in episodes), Counter()))})
            labels = Counter(t["action_label"] for r in runs for t in r["traces"])
            first = Counter(e["first_action"] for e in episodes)
            choices.append({"scope_case": case.name, "profile": evidence_value(case.profile),
                "task": evidence_value(case.task), "policy": policy, "episodes": len(runs),
                "first_action_counts": dict(first), "first_action_frequencies": {k: v / len(runs) for k, v in first.items()},
                "all_decision_counts": dict(labels), "decisions": sum(labels.values()),
                "all_decision_frequencies": {k: v / sum(labels.values()) for k, v in labels.items()},
                "conditioning": "named capability/task cell only; not an inferred optimal-action label"})
        for seed in seeds:
            learned = lookup.get(("trained", index, seed))
            if learned is None:
                continue
            for baseline in ("reference", "random", "untrained"):
                other = lookup.get((baseline, index, seed))
                if other is None:
                    continue
                a, b = learned["episode"], other["episode"]
                pairs = list(zip(a["action_labels"], b["action_labels"]))
                comparisons.append({"scope_case": case.name, "seed": seed, "baseline": baseline,
                    "goal_difference": int(a["goal_reached"]) - int(b["goal_reached"]),
                    "reward_difference": a["reward"] - b["reward"],
                    "pelvis_gain_difference_m": a["pelvis_gain_m"] - b["pelvis_gain_m"],
                    "com_gain_difference_m": a["com_gain_m"] - b["com_gain_m"],
                    "native_duration_difference_s": a["native_duration_s"] - b["native_duration_s"],
                    "first_action_match": a["first_action"] == b["first_action"],
                    "identical_action_trace": a["action_labels"] == b["action_labels"],
                    "common_prefix_length": next((i for i, (x, y) in enumerate(pairs) if x != y), len(pairs)),
                    "matched_action_positions": sum(x == y for x, y in pairs), "compared_action_positions": len(pairs),
                    "action_match_fraction": sum(x == y for x, y in pairs) / len(pairs) if pairs else None,
                    "pairing_scope": "same reset/action seed, not matched later physical states"})
            untrained = lookup.get(("untrained", index, seed))
            if untrained is not None:
                same = learned["initial_observation_sha256"] == untrained["initial_observation_sha256"]
                p, q = learned["initial_masked_probabilities"], untrained["initial_masked_probabilities"]
                available = same and p is not None and q is not None
                probability_changes.append({"scope_case": case.name, "seed": seed,
                    "same_initial_observation": same, "available": available,
                    "trained_parameter_sha256": learned.get("checkpoint_parameter_sha256"),
                    "untrained_parameter_sha256": untrained.get("checkpoint_parameter_sha256"),
                    "different_parameters": learned["checkpoint_parameter_sha256"] != untrained["checkpoint_parameter_sha256"]
                        if learned.get("checkpoint_parameter_sha256") and untrained.get("checkpoint_parameter_sha256") else None,
                    "trained": p if available else None, "untrained": q if available else None,
                    "l1_difference": float(np.abs(np.asarray(p) - np.asarray(q)).sum()) if available else None,
                    "scope": "same initial observation, separate checkpoints; later states differ and are not comparable"})
    expected = {(policy, i, seed) for policy in POLICIES for i in range(len(CASES)) for seed in seeds}
    return {"complete": set(keys) == expected and all(r.get("complete") and r["episode"].get("evidence_valid") for r in records),
            "trained_decisions": trained_decisions, "partial_evaluation": partial, "trained_policy_label": trained_label,
            "requested_episodes": len(expected), "sample_count": len(records), "seeds": list(seeds),
            "per_cell": cells, "capability_conditioned_choice_frequencies": choices,
            "paired_baseline_comparisons": comparisons, "initial_probability_changes": probability_changes,
            "reference_route": evidence_value(REFERENCE_ROUTE_A), "reference_route_selection": "A for all cells, preregistered",
            "uncertainty": "Two action-RNG replicates per cell/policy by default. Wilson 95% intervals are descriptive and wide; "
                           "deterministic reference repeats are not independent physical samples. No confidence or convergence claim.",
            "seed_scope": "Named reset physics is deterministic. Seeds vary random/PPO actions only, paired across checkpoints.",
            "convergence_claimed": False, "global_feasibility_claimed": False}


def report_markdown(report):
    def number(value):
        return "unavailable" if value is None else f"{value:.3f}"
    lines = ["# PPO Pilot Evaluation", "", f"Trained checkpoint: {report['trained_policy_label']}.", "",
             report["uncertainty"], "", report["seed_scope"], "",
             f"Completed episodes: {report['sample_count']}/{report['requested_episodes']}. Complete: {report['complete']}.",
             "Reference is fixed route A in every cell. Actors use schema-2 observations and unchanged structural masks.", "",
             "| Cell | Policy | Goals/n | Wilson 95% | Pelvis m | COM m | Native s | Actions | Rejections | Invalid | Contact-invalid | Physical fail | Reward |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell in report["per_cell"]:
        m, interval = cell["means"], cell["wilson95"]
        values = [cell["scope_case"], cell["policy_label"], f"{cell['goals']}/{cell['n']}",
                  f"[{number(interval[0])}, {number(interval[1])}]" if interval else "unavailable"]
        values += [number(m[k]) for k in ("pelvis_gain_m", "com_gain_m", "native_duration_s", "action_count", "rejections",
                                          "invalid_actions", "contact_invalid_decisions", "physical_failure", "reward")]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", "## First Actions", ""]
    for cell in report["per_cell"]:
        lines.append(f"- `{cell['scope_case']}` {cell['policy']}: {', '.join(cell['first_actions']) or 'unavailable'}")
    lines += ["", "Full physical traces, reward breakdowns, capability-conditioned choice frequencies, paired seed comparisons, "
              "checkpoint timings and common-initial-state masked probability vectors are in `report.json`.",
              "Later checkpoint trajectories may visit different physical states; action/probability differences are not a causal capability test.",
              "No videos or native replays are generated."]
    if report.get("errors"):
        lines += ["", "## Errors", "", *[f"- {e['episode']}: {e['error']}" for e in report["errors"]]]
    return "\n".join(lines) + "\n"


def write_markdown(path, report):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(report_markdown(report))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def publish_reports(output, report, *, prefix=""):
    """Best-effort failure evidence even if one progress/report destination fails."""
    output = Path(output)
    okay = True
    for name, writer in (
            ("checkpoint_timings.json", lambda p: write_json(p, report.get("checkpoint_timings", []))),
            ("report.md", lambda p: write_markdown(p, report)),
            ("report.json", lambda p: write_json(p, report))):
        try:
            writer(output / (prefix + name))
        except Exception as failure:
            okay = False
            report["complete"] = False
            error = {"episode": "report_write", "error": f"{name}: {type(failure).__name__}: {failure}"}
            report["errors"].append(error)
            print(error["error"], file=sys.stderr, flush=True)
    if not okay:
        # A final JSON publication failure must not leave a newly written Markdown
        # summary advertising success; a separate abort file can also preserve it.
        for name, writer in (("report.md", lambda p: write_markdown(p, report)),
                             ("report_write_failure.json", lambda p: write_json(p, report))):
            try:
                writer(output / (prefix + name))
            except Exception as failure:
                print(f"Cannot publish {name}: {failure}", file=sys.stderr, flush=True)
    return okay


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/stage6b-ppo-pilot")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/stage6b-ppo-evaluation")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7001, 7002])
    parser.add_argument("--allow-partial", action="store_true",
                        help="Evaluate a committed updated early-stop checkpoint, visibly labeled partial; never trains")
    args = parser.parse_args(argv)
    run, output = args.run.resolve(), args.output.resolve()
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds)
            or any(not 0 <= s < 2**32 or s == 314159 for s in args.seeds)):
        parser.error("Use distinct unsigned action seeds separate from training seed 314159")
    if (output == run or output.is_relative_to(run) or not output.is_relative_to(ROOT / "outputs")
            or output == ROOT / "outputs" or args.output.is_symlink()):
        parser.error("Use a dedicated evaluation directory under outputs, separate from the training run")
    configuration = run / "manifest.json"
    try:
        configuration_hash = file_sha(configuration)
        config = read_json(configuration)
        hashes = source_hashes()
        if config.get("frozen", {}).get("source_hashes") != hashes:
            raise RuntimeError("Training manifest does not match frozen pilot source hashes")
        if file_sha(configuration) != configuration_hash:
            raise RuntimeError("Training manifest changed during checkpoint resolution")
        checkpoints, ledger = resolve_checkpoints(run, configuration_hash, allow_partial=args.allow_partial)
        manifest = {"kind": "FROZEN_PPO_PILOT_EVALUATION", "run": str(run), "source_hashes": hashes,
                    "evaluation_sha256": file_sha(__file__), "configuration_path": str(configuration),
                    "configuration_sha256": configuration_hash, "configuration": config,
                    "checkpoints": checkpoints, "versions": dependency_versions(), "seeds": args.seeds,
                    "ledger": ledger, "trained_decisions": checkpoints["trained"]["decisions"],
                    "partial_evaluation": checkpoints["trained"]["decisions"] < 1024,
                    "allow_partial": args.allow_partial, "monitor_limits": dict(MONITOR_LIMITS),
                    "workers": args.workers, "policies": list(POLICIES), "cases": [c.name for c in CASES],
                    "reference_route": evidence_value(REFERENCE_ROUTE_A), "after_reference_route": "WAIT until native terminal",
                    "requested_episodes": len(args.seeds) * len(CASES) * len(POLICIES)}
        if any(manifest["versions"]["dependencies"][name] is None for name in ("sb3-contrib", "psutil")):
            raise RuntimeError("Evaluation requires the caller-installed PPO dependencies")
        output.mkdir(parents=True, exist_ok=True)
        for name in ("episodes", "workers"):
            (output / name).mkdir(exist_ok=True)
        inputs_path = output / "run_inputs.json"
        if inputs_path.exists():
            if read_json(inputs_path) != manifest:
                raise RuntimeError("Evaluation directory belongs to a different frozen configuration")
        else:
            write_json(inputs_path, manifest, exclusive=True)
        validate_freeze(manifest)
        records, pending = [], []
        for policy in POLICIES:
            for index in range(len(CASES)):
                for seed in args.seeds:
                    path = output / "episodes" / (episode_key(policy, index, seed) + ".json")
                    existing = resume_episode(path, episode_identity(manifest, policy, index, seed))
                    if existing is not None:
                        records.append(existing)
                    else:
                        pending.append((policy, index, seed))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as failure:
        report = summarize([], seeds=args.seeds)
        report.update(errors=[{"episode": "preflight", "error": f"{type(failure).__name__}: {failure}"}],
                      status="PREFLIGHT_FAILED", checkpoint_timings=[], frozen_inputs_stable=False)
        try:
            output.mkdir(parents=True, exist_ok=True)
            publish_reports(output, report, prefix="abort_" if (output / "report.json").exists() else "")
        except OSError as write_failure:
            print(f"Cannot publish preflight abort report: {write_failure}", file=sys.stderr, flush=True)
        print(str(failure), file=sys.stderr, flush=True)
        return 1
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    errors = []
    started = time.perf_counter()
    resources = None
    if pending:
        errors, resources = collect_episodes(manifest, pending, output, records)
    stable = True
    try:
        validate_freeze(manifest)
    except (OSError, RuntimeError) as failure:
        stable = False
        errors.append({"episode": "freeze", "error": str(failure)})
    records.sort(key=lambda r: (r["identity"]["case_index"], r["identity"]["policy"], r["identity"]["seed"]))
    report = summarize(records, seeds=args.seeds, trained_decisions=manifest["trained_decisions"])
    report.update(manifest=manifest, records=records, errors=errors, frozen_inputs_stable=stable,
                  complete=report["complete"] and stable and not errors, wall_time_s=time.perf_counter() - started,
                  resources=resources, trained_decisions=manifest["trained_decisions"],
                  partial_evaluation=manifest["partial_evaluation"])
    timings = [{"identity": r["identity"], "checkpoint_load_wall_time_s": r["checkpoint_load_wall_time_s"],
                "checkpoint_cache_hit": r["checkpoint_cache_hit"], "episode_wall_time_s": r["wall_time_s"],
                "reset_wall_time_s": r["source"]["reset_wall_time_s"],
                "worker_checkpoint_loads": r["worker_checkpoint_loads"]} for r in records]
    report["checkpoint_timings"] = timings
    report["worker_checkpoint_loads"] = list({(load["worker_pid"], load["checkpoint_sha256"]): load
        for r in records for load in r["worker_checkpoint_loads"]}.values())
    published = publish_reports(output, report)
    return 0 if report["complete"] and published else 1


if __name__ == "__main__":
    raise SystemExit(main())
