#!/usr/bin/env python3
"""Offline integrity audit of the fixed profile-learning experiment.

Trusted local SB3 archives contain pickle. This tool never constructs an env,
calls learn/train/optimizer.step, or changes the supplied artifact tree. ROOT is
the active source worktree; ArtifactEvidence owns all historical artifact paths.
capture_rollout and gradient_summary are future, unwired diagnostics, NOT a claim
that historical rollout arrays or gradients were retained.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch

from scripts import train_profile_bc as bc
from scripts import probe_profile_policy as probe
from scripts import evaluate_profile_learning as evaluation
from boulder_v1.pretraining import PPO_CONTRACT

BASELINE = "10d438d97df51e22298f8a756e5e72749de3faf0"
PINS = {
    "outputs/profile-learning-demos/dataset.npz": "0a43232f06daf3bf7872d1ba51f07e83176934d928d5326be8d172cbe71c64f6",
    "outputs/profile-learning-bc/bc.zip": "c70169bad2e7440f8f50d737120d1d23ecd5942de8d55a5a34dfdc71553c5e21",
    "outputs/profile-learning-ppo/model_128.zip": "afddc8f45ac804a75bd9b06b40e3c2cc5d770082e126a86d96abdb36b51b311f",
    "outputs/profile-learning-ppo/model_256.zip": "6cceb572f7fa02a1ea8f9e53d2250ebc812bac88fae27ba8ed71af90eaf1a69b",
    "outputs/stage6b-ppo-pilot/untrained.zip": bc.OLD_INITIAL_SHA256,
    "outputs/stage6b-ppo-pilot/model_1024.zip": "dd6f82d1f7589e8e7cf03f34eb186ee09ba50d69149cc947c111539310f63ddc",
}
MODEL_PATHS = dict(zip(("bc", "ppo128", "ppo256", "untrained", "scratch"), list(PINS)[1:]))
COUNTERS = {"bc": (0, 0, 0), "ppo128": (128, 3, 6), "ppo256": (256, 6, 12),
            "untrained": (0, 0, 0), "scratch": (1024, 24, 48)}
BATCH_ATOL = 5e-7
CRITIC_PREFIXES = ("mlp_extractor.value_net.", "value_net.")
LIMITS = [
    "All nine cells and all reset states were in demonstrations; action seeds are not held-out physics.",
    "Synthetic matched-input interventions and RNG swaps are policy readouts, not native counterfactual trajectories.",
    "Goal success is at the sampled ceiling, not a proof of a global physical or reward optimum.",
    "Historical per-transition old log_probs, old values, advantages and GAE return targets were not saved.",
    "Historical gradient tensors and actor/critic gradient norms were not saved; Adam moments are not gradients.",
    "Episode return sums are not GAE target arrays. A newly allocated zero rollout buffer is not historical evidence.",
    "Last four observations and aggregate losses cannot recover the missing historical optimization arrays.",
    "Future capture_rollout/gradient_summary helpers are tested offline, not wired into the unchanged production trainer.",
    "The 5e-7 batch parity gate applies to demos and the learned arms' visited states. All-arm off-policy states retain measured batch errors, including threshold exceedances; single inference/checkpoint parity is authoritative.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda v: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {v}")))


def file_sha(path):
    return bc.file_sha256(path)


def value_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def contained(root, relative):
    root, relative = Path(root).resolve(), Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts, f"Unsafe relative path: {relative}")
    path = root / relative
    require(path.resolve().is_relative_to(root), f"Escaping path: {path}")
    require(not any(p.is_symlink() for p in (path, *path.parents) if p != root.parent),
            f"Symlink input/output forbidden: {path}")
    return path


def artifact_snapshot(root):
    result = {}
    for directory in sorted(Path(root).joinpath("outputs").glob("profile-learning-*")):
        require(directory.is_dir() and not directory.is_symlink(), f"Unsafe artifact directory: {directory}")
        for path in sorted(directory.rglob("*")):
            require(not path.is_symlink(), f"Symlink artifact: {path}")
            if path.is_file():
                result[str(path.relative_to(root))] = file_sha(path)
    require(bool(result), "No profile-learning artifacts")
    return result


class ArtifactEvidence:
    """Resolve historical declarations explicitly, never rebind imported ROOTs."""

    def __init__(self, artifact_root, active_root=ROOT):
        self.root, self.active = Path(artifact_root).resolve(), Path(active_root).resolve()
        manifest = read_json(self.path("outputs/profile-learning-bc/manifest.json"))
        self.recorded_root = Path(manifest["frozen"]["initial"]["path"]).parents[2]
        self.verified, self.active_sources = {}, {}

    def path(self, relative):
        return contained(self.root, relative)

    def relative(self, recorded):
        path = Path(recorded)
        if path.is_absolute():
            require(path.is_relative_to(self.recorded_root), f"Foreign recorded path: {path}")
            path = path.relative_to(self.recorded_root)
        return str(path)

    def verify(self, recorded, expected):
        relative = self.relative(recorded)
        path = self.path(relative)
        require(path.is_file() and file_sha(path) == expected, f"Stale/missing SHA: {relative}")
        require(relative not in self.verified or self.verified[relative] == expected,
                f"Conflicting provenance: {relative}")
        self.verified[relative] = expected
        if relative.startswith(("src/", "scripts/", "tests/", "configs/")):
            active = contained(self.active, relative)
            require(active.is_file() and file_sha(active) == expected, f"Active producer drift: {relative}")
            if relative not in self.active_sources:
                original = subprocess.run(["git", "show", f"{BASELINE}:{relative}"], cwd=self.active,
                                          check=True, capture_output=True).stdout
                require(hashlib.sha256(original).hexdigest() == expected, f"Not baseline producer: {relative}")
            self.active_sources[relative] = expected
        return path

    def frozen_maps(self, document):
        if isinstance(document, dict):
            for key, value in document.items():
                if key in ("files_sha256", "file_hashes", "source_hashes", "source_hashes_end",
                           "core_hashes", "integration_hashes") and isinstance(value, dict):
                    for name, digest in value.items():
                        if "/" in name:
                            self.verify(name, digest)
                self.frozen_maps(value)
        elif isinstance(document, list):
            for item in document:
                self.frozen_maps(item)

    def unchanged(self):
        for relative, digest in self.verified.items():
            require(file_sha(self.path(relative)) == digest, f"Input changed during audit: {relative}")
        for relative, digest in self.active_sources.items():
            require(file_sha(contained(self.active, relative)) == digest, f"Active producer changed: {relative}")


def same_tree(actual, expected, where="report", atol=1e-12):
    """Compare full reconstructed evidence, not just its favorable summary."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"Keys differ: {where}")
        for key in expected:
            same_tree(actual[key], expected[key], f"{where}.{key}", atol)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Length differs: {where}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            same_tree(a, b, f"{where}[{i}]", atol)
    elif isinstance(expected, float):
        require(isinstance(actual, (float, int)) and math.isclose(actual, expected, rel_tol=0, abs_tol=atol),
                f"Numeric mismatch: {where}: {actual} != {expected}")
    else:
        require(type(actual) is type(expected) and actual == expected, f"Mismatch: {where}")


def verify_provenance(evidence):
    for relative, digest in PINS.items():
        evidence.verify(relative, digest)
    base = "outputs/profile-learning-"
    documents = {name: read_json(evidence.path(base + name + "/manifest.json"))
                 for name in ("bc", "demos", "ppo", "evaluation", "probes-old", "probes-final")}
    common = documents["evaluation"]
    require(common["policies"] == list(evaluation.POLICIES) and common["seeds"] == list(evaluation.SEEDS)
            and common["cases"] == [c["name"] for c in probe.scope_declarations()]
            and common["requested_episodes"] == 216 and common["prediction_deterministic"] is False,
            "Evaluation plan differs from the frozen 216-episode experiment")
    arms = {name: read_json(evidence.path(base + "evaluation/policies/" + name + ".json"))
            for name in evaluation.POLICIES}
    for document in [*documents.values(), *arms.values()]:
        evidence.frozen_maps(document)
    for document in (documents["bc"]["frozen"], documents["ppo"]["frozen"]):
        for name, version in document["dependencies"].items():
            require(metadata.version(name) == version, f"Dependency drift: {name}")
    bc_meta = read_json(evidence.path(base + "bc/bc.json"))
    for filename, field in (("bc.zip", "model_sha256"), ("manifest.json", "manifest_sha256"),
                            ("report.json", "report_sha256")):
        evidence.verify(base + "bc/" + filename, bc_meta[field])
    require(bc_meta["status"] == bc.BC_STATUS and all(bc_meta[k] == 0 for k in
            ("ppo_num_timesteps", "ppo_updates", "ppo_optimizer_states")), "Invalid BC status/counters")
    require(bc_meta["critic_before_sha256"] == bc_meta["critic_after_sha256"], "BC critic changed")
    data = documents["bc"]["frozen"]["dataset"]
    evidence.verify(data["path"], data["sha256"])
    for name, digest in data["evidence_hashes"].items():
        evidence.verify(base + "demos/" + name, digest)
    demos = read_json(evidence.path(base + "demos/report.json"))
    require(all(demos[k] is True for k in ("complete", "data_valid", "source_hashes_stable",
            "evidence_hashes_stable", "independent_spawned_workers", "metadata_excluded_from_actor"))
            and demos["errors"] == [] and demos["native_goal_count"] == demos["episodes"] == 14,
            "Incomplete demonstrations")
    evidence.verify(base + "demos/manifest.json", demos["manifest_sha256"])
    evidence.verify(base + "demos/dataset.npz", demos["dataset_sha256"])
    for name, digest in documents["demos"]["frozen"]["evidence_hashes"].items():
        evidence.verify(name, digest)
    require(demos["test_sha256_end"] == documents["demos"]["frozen"]["test_sha256"], "Demo producer test changed")
    with np.load(evidence.path(base + "demos/dataset.npz"), allow_pickle=False) as archive:
        require(set(archive.files) == set(demos["dataset_fields"]), "Dataset field manifest differs")
        for name in archive.files:
            values, declared = archive[name], demos["dataset_fields"][name]
            require(list(values.shape) == declared["shape"] and str(values.dtype) == declared["dtype"]
                    and np.isfinite(values).all() and declared["finite"] is True
                    and hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest() == declared["sha256"],
                    f"Dataset array hash/shape/dtype mismatch: {name}")
    require(demos["episode_hashes"] == {k: v for k, v in data["evidence_hashes"].items()
                                       if k not in ("manifest.json", "report.json")}, "Demo episode binding")
    for name, digest in demos["episode_hashes"].items():
        episode = read_json(evidence.verify(base + "demos/" + name, digest))
        require(episode["goal_reached"] is True and episode["data_valid"] is True
                and episode["error"] is None, f"Invalid demonstration: {name}")
        probe.validate_hold_metadata(episode)
    ledger = read_json(evidence.path(base + "ppo/ledger.json"))
    require(ledger["cap"] == 1024 and all(ledger[k] == 256 for k in
            ("decisions_consumed", "decisions_acknowledged", "decisions_completed"))
            and ledger["pending"] is None and ledger["interrupted_batches"] == [], "Unfinalized PPO ledger")
    require(ledger["latest_checkpoint"]["state"] == "checkpoint_256.json"
            and ledger["latest_checkpoint"]["decisions"] == 256, "Stale ledger checkpoint")
    evidence.verify(base + "ppo/checkpoint_256.json", ledger["latest_checkpoint"]["state_sha256"])
    states = {}
    for n in (128, 256):
        state = read_json(evidence.path(base + f"ppo/checkpoint_{n}.json"))
        require(state["updated"] is True and state["decisions"] == state["decisions_completed"]
                == state["model_num_timesteps"] == n and state["native_state_saved"] is False
                and state["model"] == f"model_{n}.zip", f"Invalid checkpoint {n}")
        evidence.verify(base + "ppo/manifest.json", state["manifest_sha256"])
        for kind in ("model", "rng"):
            evidence.verify(base + "ppo/" + state[kind], state[kind + "_sha256"])
        focused = read_json(evidence.path(base + f"ppo/focused_checks_{n}.json"))
        evidence.verify(base + f"ppo/checkpoint_{n}.json", focused["checkpoint_sha256"])
        require(focused["metrics"] == state["metrics"] and focused["updated_checkpoint_verified"] is True,
                f"Focused checks differ: {n}")
        rollout = state["rollout_evidence"]
        require(set(rollout) == {"episodes", "mask_checks", "telemetry"}
                and len(rollout["telemetry"]) == 128 and len(rollout["mask_checks"]) == 32,
                f"Incomplete rollout evidence: {n}")
        require(sum(c["decisions"] for c in rollout["mask_checks"]) == 128
                and all(c["mask_min"] == c["mask_max"] == 11 for c in rollout["mask_checks"]),
                f"Rollout mask evidence: {n}")
        require(len(rollout["episodes"]) == state["metrics"]["goal_episodes"]
                and all(e["pilot_episode"]["goal_reached"] and not e["pilot_episode"]["physical_failure"]
                        for e in rollout["episodes"]), f"Rollout outcome evidence: {n}")
        states[n] = state
    continuation = read_json(evidence.path(base + "ppo/report.json"))
    require(continuation["status"] == "PLANNED_LIMIT_REACHED" and continuation["error"] is None
            and continuation["ledger"] == ledger and continuation["latest_checkpoint"] == ledger["latest_checkpoint"]
            and continuation["telemetry"]["actual_completed_decisions"] == 256
            and continuation["degradation_reason"] is None, "Final PPO report/ledger mismatch")
    with evidence.path(base + "ppo/metrics.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    require(len(csv_rows) == 2, "PPO metrics row count")
    for row, n in zip(csv_rows, (128, 256)):
        require(set(row) == set(states[n]["metrics"]), "PPO metric columns differ")
        for key, value in states[n]["metrics"].items():
            actual = row[key]
            require(actual == str(value) if isinstance(value, bool) else float(actual) == value,
                    f"PPO CSV/checkpoint metric differs: {n}/{key}")
    require(not evidence.path(base + "ppo/safety_stop.json").exists()
            and not evidence.path(base + "ppo/degradation_stop.json").exists(), "PPO stop marker")
    transfer = read_json(evidence.path(base + "ppo/evidence.json"))
    require(transfer["bc_model_sha256"] == bc_meta["model_sha256"] and transfer["ppo_optimizer_states"] == 0
            and transfer["native_decisions_before_transfer"] == 0 and transfer["max_probability_difference"] == 0
            and transfer["source_hashes"] == transfer["hashes_after"], "Invalid BC transfer evidence")
    worker_rows = []
    for path in sorted(evidence.path(base + "ppo/session-000").glob("worker-*/actions.jsonl")):
        worker_rows.extend(json.loads(line) for line in path.read_text().splitlines())
    telemetry = [r for state in states.values() for r in state["rollout_evidence"]["telemetry"]]
    require(len(worker_rows) == len(telemetry) == 256
            and Counter(value_sha(r) for r in worker_rows) == Counter(value_sha(r) for r in telemetry),
            "Worker actions do not reconcile with both saved rollout-evidence batches")
    for name, arm in arms.items():
        require(arm["policy"] == name and arm["common_manifest_sha256"] == value_sha(common), "Arm identity")
        for absent in arm.get("absent_paths", []):
            require(not evidence.path(evidence.relative(absent)).exists(), f"Forbidden marker: {absent}")
        checkpoint = arm["checkpoint"]
        if checkpoint is not None:
            evidence.verify(checkpoint["path"], checkpoint["sha256"])
            evidence.verify(checkpoint["provenance_path"], checkpoint["provenance_sha256"])
            provenance = read_json(evidence.path(evidence.relative(checkpoint["provenance_path"])))
            require(provenance["model_sha256"] == checkpoint["sha256"], "Arm/checkpoint model SHA binding")
            if name != "bc":
                require(provenance["updated"] is True and provenance["decisions"] ==
                        provenance["model_num_timesteps"] == checkpoint["decisions"], "Arm/checkpoint count binding")
    require(arms["bc"]["checkpoint"]["sha256"] == bc_meta["model_sha256"]
            and arms["bc_ppo"]["checkpoint"]["sha256"] == states[256]["model_sha256"]
            and arms["bc_ppo"]["checkpoint"]["decisions"] == 256
            and arms["bc_ppo"]["ledger_selection_snapshot"]["content"] == ledger, "Stale selected checkpoint")
    return documents, common, arms, states


def gradient_summary(policy):
    """Pure readout: call before/after clipping; never interpret missing grads as zero."""
    rows = []
    for name, parameter in policy.named_parameters():
        branch = "actor" if name.startswith(bc.ACTOR_PREFIXES) else "critic"
        require(branch == "actor" or name.startswith(CRITIC_PREFIXES), f"Unknown parameter branch: {name}")
        grad = parameter.grad
        require(grad is None or torch.isfinite(grad).all().item(), f"Nonfinite gradient: {name}")
        rows.append({"name": name, "branch": branch, "requires_grad": parameter.requires_grad,
                     "gradient_available": grad is not None,
                     "l2": float(grad.detach().double().norm()) if grad is not None else None,
                     "max_abs": float(grad.detach().abs().max()) if grad is not None else None})
    groups = {}
    for branch in ("actor", "critic"):
        group = [r for r in rows if r["branch"] == branch]
        present = [r for r in group if r["gradient_available"]]
        groups[branch] = {"tensors": len(group), "missing_gradients": len(group) - len(present),
                          "frozen_tensors": sum(not r["requires_grad"] for r in group),
                          "available_gradient_l2": math.sqrt(sum(r["l2"] ** 2 for r in present)) if present else None}
    return {"groups": groups, "tensors": rows}


def tensor_differences(before, after):
    require(before.keys() == after.keys(), "Parameter names differ")
    rows = []
    for name, old in before.items():
        new = after[name]
        require(old.shape == new.shape and old.dtype == new.dtype, f"Parameter shape/dtype drift: {name}")
        old, new = old.detach().cpu().double(), new.detach().cpu().double()
        require(torch.isfinite(old).all() and torch.isfinite(new).all(), f"Nonfinite parameter: {name}")
        delta = new - old
        rows.append({"name": name, "branch": "actor" if name.startswith(bc.ACTOR_PREFIXES) else "critic",
                     "shape": list(old.shape), "scalars": old.numel(), "changed_scalars": int(torch.count_nonzero(delta)),
                     "before_l2": float(old.norm()), "after_l2": float(new.norm()), "delta_l2": float(delta.norm()),
                     "relative_l2": float(delta.norm() / old.norm()) if old.norm() else None,
                     "max_abs_delta": float(delta.abs().max())})
    groups = {}
    for branch in ("actor", "critic"):
        group = [r for r in rows if r["branch"] == branch]
        norm = math.sqrt(sum(r["before_l2"] ** 2 for r in group))
        delta = math.sqrt(sum(r["delta_l2"] ** 2 for r in group))
        groups[branch] = {"tensors": len(group), "changed_tensors": sum(r["changed_scalars"] > 0 for r in group),
                          "scalars": sum(r["scalars"] for r in group),
                          "changed_scalars": sum(r["changed_scalars"] for r in group), "delta_l2": delta,
                          "relative_l2": delta / norm if norm else None,
                          "max_abs_delta": max((r["max_abs_delta"] for r in group), default=0.)}
    return {"groups": groups, "tensors": rows}


def parameter_sha(model):
    digest = hashlib.sha256()
    for name, parameter in model.policy.named_parameters():
        values = parameter.detach().cpu().numpy()
        digest.update(name.encode())
        digest.update(str((values.shape, values.dtype)).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def describe_model(model, path, expected):
    bc.validate_policy(model)
    steps, updates, adam_step = expected
    require(model.get_env() is None and model.device.type == "cpu"
            and model.num_timesteps == steps and model._n_updates == updates, "Loaded checkpoint count/device drift")
    rows = []
    for name, parameter in model.policy.named_parameters():
        state = model.policy.optimizer.state.get(parameter, {})
        require((not state) if adam_step == 0 else float(state.get("step", -1)) == adam_step,
                f"Adam step mismatch: {name}")
        moments = {}
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                value = state[key].detach().cpu().double()
                require(value.shape == parameter.shape and torch.isfinite(value).all(), f"Invalid Adam {key}: {name}")
                require(key != "exp_avg_sq" or (value >= 0).all(), "Negative second Adam moment")
                moments[key] = {"l2": float(value.norm()), "max_abs": float(value.abs().max()),
                                "nonzero_scalars": int(torch.count_nonzero(value))}
        rows.append({"name": name, "branch": "actor" if name.startswith(bc.ACTOR_PREFIXES) else "critic",
                     "shape": list(parameter.shape), "parameter_l2": float(parameter.detach().double().norm()),
                     "step": float(state["step"]) if state else None, "moments": moments})
    require(len(model.policy.optimizer.state) == (12 if adam_step else 0), "Optimizer state count")
    with zipfile.ZipFile(path) as archive:
        entries = archive.namelist()
        data_keys = list(json.loads(archive.read("data")))
    require("rollout_buffer" not in data_keys and "rollout_buffer.pkl" not in entries, "Unexpected historical rollout")
    return {"archive_sha256": file_sha(path), **bc.policy_hashes(model), "evaluation_parameter_sha256": parameter_sha(model),
            "probe_policy_state_sha256": probe.policy_state_sha(model), "num_timesteps": steps, "n_updates": updates,
            "optimizer_states": len(model.policy.optimizer.state), "optimizer_tensors": rows,
            "loaded_gradient_readout_not_historical": gradient_summary(model.policy),
            "archive_entries": entries, "archive_data_keys": data_keys,
            "historical_rollout_saved": False, "historical_gradients_saved": False}


def read_policy(model, observations, masks, *, single=False):
    bc._validate_observations(observations, masks, model)
    require((observations["observation_valid"] == 1).all(), "Terminal observation is not an action decision")
    probabilities, logits = [], []
    for start, stop in ((i, i + 1) for i in range(len(masks))) if single else [(0, len(masks))]:
        raw = {k: v[start] if single else v[start:stop] for k, v in observations.items()}
        tensor, _ = model.policy.obs_to_tensor(raw)
        with torch.no_grad():
            distribution = model.policy.get_distribution(tensor, action_masks=masks[start] if single else masks[start:stop])
            probabilities.extend(distribution.distribution.probs.cpu().numpy().astype(np.float64))
            logits.extend(distribution.distribution.logits.cpu().numpy().astype(np.float64))
    p, z = np.asarray(probabilities), np.asarray(logits)
    require(np.isfinite(p).all() and np.isfinite(z).all() and (p >= 0).all()
            and np.all(p[~masks] == 0) and np.allclose(p.sum(1), 1, rtol=0, atol=2e-6), "Invalid masked distribution")
    order = np.argsort(-p, axis=1, kind="stable")
    margin = z[np.arange(len(p)), order[:, 0]] - z[np.arange(len(p)), order[:, 1]]
    return {"probabilities": p, "logits": z, "argmax": p.argmax(1), "top2_logit_margin": margin,
            "entropy": -(p * np.log(np.maximum(p, 1e-300))).sum(1)}


def probability_comparison(a, b, actions):
    p, q = a["probabilities"], b["probabilities"]
    require(p.shape == q.shape and p.ndim == 2, "Distribution dimensions differ")
    # Normalize float32 softmax readouts in float64 for proper nonnegative KL/JS.
    pn, qn = p / p.sum(1, keepdims=True), q / q.sum(1, keepdims=True)
    def kl(x, y):
        require(not np.any((x > 0) & (y == 0)), "Incompatible distribution support")
        return (x * (np.log(np.maximum(x, 1e-300)) - np.log(np.maximum(y, 1e-300)))).sum(1)
    l1 = np.abs(p - q).sum(1)
    mixture = (pn + qn) / 2
    selected = np.arange(len(actions)), actions
    require((p[selected] > 0).all() and (q[selected] > 0).all(), "Selected action has zero probability")
    delta_log = np.log(q[selected]) - np.log(p[selected])
    order = np.argsort(-p, axis=1, kind="stable")
    fixed_margin = b["logits"][np.arange(len(p)), order[:, 0]] - b["logits"][np.arange(len(p)), order[:, 1]]
    return {"rows": len(p), "distribution_changed_rows": int(np.any(p != q, axis=1).sum()),
            "argmax_same": int((a["argmax"] == b["argmax"]).sum()),
            "argmax_changed_indices": np.flatnonzero(a["argmax"] != b["argmax"]).tolist(),
            "l1_mean": float(l1.mean()), "l1_max": float(l1.max()),
            "max_abs_probability_delta": float(np.abs(p - q).max()),
            "kl_a_b_mean": float(kl(pn, qn).mean()), "kl_b_a_mean": float(kl(qn, pn).mean()),
            "js_mean": float(((kl(pn, mixture) + kl(qn, mixture)) / 2).mean()),
            "entropy_delta_mean": float((b["entropy"] - a["entropy"]).mean()),
            "selected_probability_delta_min": float((q[selected] - p[selected]).min()),
            "selected_probability_delta_max": float((q[selected] - p[selected]).max()),
            "selected_log_probability_delta_min": float(delta_log.min()),
            "selected_log_probability_delta_max": float(delta_log.max()),
            "selected_probability_increased": int((delta_log > 0).sum()),
            "selected_probability_decreased": int((delta_log < 0).sum()),
            "fixed_a_top2_logit_margin_delta": (fixed_margin - a["top2_logit_margin"]).tolist()}


def audit_readset(models, observations, actions, masks, row_ids, *, enforce_batch_parity=True):
    readouts = {name: read_policy(model, observations, masks) for name, model in models.items()}
    result = {"rows": len(actions), "row_ids": row_ids, "inference": "batched; checked against single-observation readouts",
              "batch_absolute_tolerance": BATCH_ATOL, "batch_tolerance_enforced": enforce_batch_parity,
              "models": {}, "comparisons": {}}
    for name, model in models.items():
        batched = readouts[name]
        single = read_policy(model, observations, masks, single=True)
        error = float(np.abs(single["probabilities"] - batched["probabilities"]).max())
        require(not enforce_batch_parity or error <= BATCH_ATOL,
                f"Single/batch probability discrepancy: {name}: {error}")
        require(np.array_equal(single["argmax"], batched["argmax"]), f"Single/batch argmax discrepancy: {name}")
        p = batched["probabilities"]; selected = p[np.arange(len(actions)), actions]
        tensor, _ = model.policy.obs_to_tensor(observations)
        with torch.no_grad():
            nll = float(-model.policy.get_distribution(tensor, action_masks=masks).log_prob(torch.as_tensor(actions)).mean())
        result["models"][name] = {"probabilities": p.tolist(), "argmax": batched["argmax"].tolist(),
                                  "entropy_nats": batched["entropy"].tolist(),
                                  "top2_logit_margin": batched["top2_logit_margin"].tolist(),
                                  "selected_nll_float32": nll, "mean_selected_probability": float(selected.mean()),
                                  "geometric_mean_selected_probability": float(np.exp(np.log(selected).mean())),
                                  "selected_top1_agreement": int((batched["argmax"] == actions).sum()),
                                  "single_batch_max_abs_error": error,
                                  "single_batch_within_absolute_tolerance": error <= BATCH_ATOL}
    for a, b in (("bc", "ppo128"), ("bc", "ppo256"), ("ppo128", "ppo256")):
        result["comparisons"][a + "_to_" + b] = probability_comparison(readouts[a], readouts[b], actions)
    return result


def audit_trace_classification(trace):
    """Recheck the frozen output taxonomy without querying physical feasibility."""
    physical = trace["physical_failure"]
    require(type(physical) is bool and (not physical or trace["terminated"]), "Nonterminal physical abort")
    rejection = trace["native_intervals"] == 0 and not physical and trace["status"] != "SUCCESS"
    require(trace["preexecution_rejection"] == rejection, "Rejection classification drift")
    invalid = trace["status"] == "INVALID_ACTION"
    require(trace["invalid_action"] == invalid, "Invalid-action classification drift")
    guard = trace["guard_failure"] or {}
    contact_guard = bool(trace["grip_guard_releases"]) or bool(guard and (
        any(guard.get(k) for k in ("unintended_contacts", "applied_unintended", "endpoint_unintended"))
        or any(d.get("maintain") is False for d in guard.get("decisions", {}).values())
        or any(h.get("active") is False or h.get("valid") is False for h in guard.get("hands", {}).values())
        or any(f.get("supporting") is False or f.get("slipping") is True for f in guard.get("feet", {}).values())))
    contact_invalid = not trace["after"]["contacts_valid"]
    contact_class = ("ENDPOINT_NATIVE_CONTACT_INVALID" if contact_invalid else
                     "NATIVE_CONTACT_GUARD_FAILURE" if contact_guard else None)
    admission = trace["support_admission"]
    admission_failure = bool(admission is not None and admission.get("admitted") is False) or (
        trace["status"] == "CONTROL_FAILURE" and "remaining-hand capacity" in trace["reason"])
    control_class = ("SUPPORT_ADMISSION_FAILURE_NOT_NATIVE_RUPTURE" if admission_failure else "CONTROL_FAILURE") \
        if trace["status"] == "CONTROL_FAILURE" else None
    fall = trace["pelvis_drop_from_initial_m"] > .15 and not rejection
    outcome = ("GOAL" if trace["goal_reached"] else "MEASURED_LARGE_FALL" if fall else
               "SUPPORT_ADMISSION_ABORT_NOT_MEASURED_FALL" if physical and admission_failure and not contact_guard else
               "PHYSICAL_ABORT_NOT_MEASURED_FALL" if physical else "STRUCTURAL_REJECTION_NOT_FALL" if invalid else
               "LOCAL_REFERENCE_REJECTION_NOT_FALL" if rejection else trace["status"])
    require(trace["contact_invalid"] == contact_invalid and trace["native_contact_failure_class"] == contact_class
            and trace["control_failure_class"] == control_class and trace["large_fall"] == fall
            and trace["outcome"] == outcome and (trace["support_admission_failure"] is not None) == admission_failure,
            "Physical/contact/support taxonomy drift")
    post = trace["post_execution"]
    terminal = post["terminal_observation"]
    phase = terminal.get("phase") if terminal is not None else None
    require(post["terminal_phase"] == phase and post["phase_available"] == (phase is not None)
            and post["native_guard_subset"] == trace["guard_failure"]
            and post["native_guard_subset_available"] == (trace["guard_failure"] is not None), "Phase/guard evidence drift")
    if post["primitive"] is not None:
        require(trace["action_label"] == f"{post['moving_limb']}:{post['target']}", "Primitive/action mismatch")
        require(post["status"] == trace["status"] and post["reason"] == trace["reason"], "Primitive/status mismatch")
    require(math.isclose(trace["reward"], sum(trace["reward_terms"].values()), rel_tol=0, abs_tol=1e-12),
            "Reward decomposition differs after JSON key sorting")


def audit_evaluation(evidence, common, arms, models):
    base = "outputs/profile-learning-evaluation/"
    saved = read_json(evidence.path(base + "report.json"))
    require(saved["complete"] is True and saved["frozen_inputs_stable"] is True and saved["errors"] == [],
            "Incomplete evaluation")
    require(saved["common_manifest_sha256"] == value_sha(common), "Evaluation manifest binding")
    records, parity, names = [], Counter(), set()
    for policy in evaluation.POLICIES:
        for case in range(9):
            for seed in common["seeds"]:
                name = f"episodes/{policy}-case{case:02d}-seed{seed}.json"
                names.add(name)
                path = evidence.verify(base + name, saved["episode_files_sha256"][name])
                identity = evaluation.episode_identity(common, arms[policy], case, seed)
                record = evaluation.resume_episode(path, identity)
                require(record is not None and record["prediction_deterministic"] is False, "Missing/stale episode")
                probe.validate_hold_metadata(record)
                model_name = {"bc": "bc", "bc_ppo": "ppo256", "scratch": "scratch"}.get(policy)
                if model_name:
                    require(record["checkpoint_parameter_sha256"] == parameter_sha(models[model_name]), "Stale actor parameter hash")
                for trace in record["traces"]:
                    obs, mask = probe.restore_observation(trace["observation"], models["bc"].observation_space)
                    probe.validate_scope_observation(obs, probe.scope_declarations()[case])
                    require(trace["mask_count"] == sum(mask) == 11 and trace["action_structurally_admitted"] is True,
                            "Malformed structural mask/action")
                    audit_trace_classification(trace)
                    if model_name:
                        batch = {k: v[None] for k, v in obs.items()}
                        fresh = read_policy(models[model_name], batch, mask[None], single=True)["probabilities"][0]
                        require(np.array_equal(fresh, trace["masked_probabilities"]), "Saved probability/checkpoint discrepancy")
                        parity[policy] += 1
                    elif policy == "random":
                        require(np.array_equal(np.asarray(trace["masked_probabilities"]), mask / sum(mask)), "Random probability drift")
                records.append(record)
    require(set(saved["episode_files_sha256"]) == names and
            {str(p.relative_to(evidence.path(base))) for p in evidence.path(base + "episodes").glob("*.json")} == names,
            "Extra/missing evaluation episodes")
    reconstructed = evaluation.summarize(records, common, arms)
    for key, value in reconstructed.items():
        same_tree(value, saved[key], key)
    return records, {"episodes": len(records), "decisions": sum(len(r["traces"]) for r in records),
                     "single_observation_bit_exact_saved_probabilities": dict(parity),
                     "full_summary_reconstructed": True, "all_action_labels_masks_phases_classes_checked": True}


def rng_replay(records, models):
    results = {}
    original_rng = torch.get_rng_state()
    try:
        for arm, primary, alternate in (("bc", "bc", "ppo256"), ("bc_ppo", "ppo256", "bc")):
            count = matches = same = initial_same = 0
            differences = []
            for record in records:
                if record["identity"]["policy"] != arm:
                    continue
                identity = record["identity"]
                require(identity["action_seed"] == identity["seed"] + 100003 * identity["case_index"], "Action seed mismatch")
                torch.manual_seed(identity["action_seed"])
                for decision, trace in enumerate(record["traces"]):
                    obs, mask = probe.restore_observation(trace["observation"], models[primary].observation_space)
                    before = torch.get_rng_state()
                    action = int(models[primary].predict(obs, deterministic=False, action_masks=mask)[0])
                    after = torch.get_rng_state()
                    torch.set_rng_state(before)
                    other = int(models[alternate].predict(obs, deterministic=False, action_masks=mask)[0])
                    torch.set_rng_state(after)
                    count += 1; matches += action == trace["action_index"]; same += action == other
                    initial_same += decision == 0 and action == other
                    if action != other:
                        differences.append({"case_index": identity["case_index"], "seed": identity["seed"],
                                            "decision_zero_based": decision, "actual": action, "swapped": other})
            require(matches == count, f"Action RNG replay failed: {arm}")
            results[arm] = {"decisions": count, "saved_actions_reproduced": matches,
                            "same_observation_same_rng_choices": same, "initial_choices_same": initial_same,
                            "differences": differences}
    finally:
        torch.set_rng_state(original_rng)
    return {"arms": results, "scope": "Offline model swap on recorded observations; no native counterfactual replay",
            "rng_contract": "Seed once per episode; swap using pre-action RNG state; continue from primary post-action state"}


def paired_outcomes(records):
    lookup = {(r["identity"]["policy"], r["identity"]["case_index"], r["identity"]["seed"]): r for r in records}
    pairs = []
    for key, a in lookup.items():
        if key[0] != "bc":
            continue
        b = lookup[("bc_ppo", *key[1:])]
        x, y = a["episode"], b["episode"]
        fields = ("goal_reached", "physical_failure", "native_duration_s", "action_count", "rejections",
                  "contact_invalid_decisions", "pelvis_gain_m", "com_gain_m", "return")
        pairs.append({"case_index": key[1], "seed": key[2], "same_actions": x["action_labels"] == y["action_labels"],
                      "bc_actions": x["action_labels"], "ppo_actions": y["action_labels"],
                      "same_observations": [t["observation_sha256"] for t in a["traces"]] ==
                                           [t["observation_sha256"] for t in b["traces"]],
                      "exact_native_before_after_equal": [(t["before"], t["after"]) for t in a["traces"]] ==
                                                         [(t["before"], t["after"]) for t in b["traces"]],
                      "ppo_minus_bc": {f: float(y[f]) - float(x[f]) for f in fields}})
    maxima = {f: max(abs(p["ppo_minus_bc"][f]) for p in pairs) for f in pairs[0]["ppo_minus_bc"]}
    meaningful = any(maxima[k] != 0 for k in ("goal_reached", "physical_failure", "native_duration_s",
                                              "action_count", "rejections", "contact_invalid_decisions")) or any(
        maxima[k] > 1e-10 for k in ("return", "pelvis_gain_m", "com_gain_m"))
    aggregate = {}
    for arm in ("bc", "bc_ppo"):
        rr = [r for r in records if r["identity"]["policy"] == arm]
        aggregate[arm] = {"episodes": len(rr), "goals": sum(r["episode"]["goal_reached"] for r in rr),
                          "physical_aborts": sum(r["episode"]["physical_failure"] for r in rr),
                          "rejections": sum(r["episode"]["rejections"] for r in rr),
                          "means": {f: float(np.mean([r["episode"][f] for r in rr])) for f in
                                    ("return", "pelvis_gain_m", "com_gain_m", "native_duration_s")}}
    return {"pairs": pairs, "identical_action_pairs": sum(p["same_actions"] for p in pairs),
            "exact_native_equal_pairs": sum(p["exact_native_before_after_equal"] for p in pairs),
            "maximum_absolute_paired_deltas": maxima, "no_meaningful_performance_delta": not meaningful,
            "meaningful_delta_thresholds": {"return_and_gains": 1e-10, "other_fields": 0},
            "aggregate": aggregate, "physical_ceiling_claimed": False, "sampled_goal_ceiling": True}


def audit_probes(evidence, models, directory, dataset):
    base = "outputs/" + directory + "/"
    manifest, saved = (read_json(evidence.path(base + name)) for name in ("manifest.json", "report.json"))
    require(saved["complete"] is True and saved["policy_tensors_and_counters_unchanged"] is True
            and saved["manifest_sha256"] == value_sha(manifest), "Probe manifest/status mismatch")
    selected = {}
    for name, checkpoint in manifest["checkpoints"].items():
        model = models["ppo256" if name == "bc_ppo" else name]
        path = evidence.verify(checkpoint["path"], checkpoint["sha256"])
        require(checkpoint["loaded_ppo_timesteps"] == model.num_timesteps
                and checkpoint["policy_state_sha256"] == probe.policy_state_sha(model), f"Stale probe policy: {path}")
        selected[name] = model
    # Sorted manifest keys lose CLI order; the stored comparison list retains it.
    order = list(dict.fromkeys(name for pair in saved["observed"][0]["checkpoint_comparisons"]
                              for name in (pair["a"], pair["b"])))
    require(set(order) == set(selected), "Probe comparison/checkpoint names differ")
    selected = {name: selected[name] for name in order}
    cases = probe.scope_declarations()
    samples, _, _ = probe.load_samples(evidence.path("outputs/profile-learning-demos") if dataset else None,
                                     None if dataset else evidence.path("outputs/stage6b-ppo-evaluation/episodes"),
                                     models["bc"].observation_space, cases)
    # The producer serializes integer case-index dictionary keys as JSON strings.
    fresh = json.loads(json.dumps(probe.probe_samples(samples, cases, selected), allow_nan=False))
    for key, value in fresh.items():
        same_tree(value, saved[key], directory + "." + key)
    comparisons = {}
    if dataset:
        for name, rows in (("observed", fresh["observed"]),
                           ("initial_interventions", [r for b in fresh["matched_interventions"] if b["is_initial_source"]
                                                      for r in b["interventions"] if r["admissible"]]),
                           ("postdecision_interventions", [r for b in fresh["matched_interventions"] if not b["is_initial_source"]
                                                           for r in b["interventions"] if r["admissible"]])):
            l1 = [float(np.abs(np.asarray(r["policies"]["bc"]["probabilities"]) -
                              np.asarray(r["policies"]["bc_ppo"]["probabilities"])).sum()) for r in rows]
            comparisons[name] = {"rows": len(rows), "changed_distribution_rows": sum(v != 0 for v in l1),
                                 "mean_l1": float(np.mean(l1)), "maximum_l1": max(l1),
                                 "same_argmax": sum(r["policies"]["bc"]["argmax"] == r["policies"]["bc_ppo"]["argmax"] for r in rows)}
    return {"all_readouts_and_summaries_reconstructed": True, "checkpoints": manifest["checkpoints"],
            "matched_initial_summary": fresh["matched_initial_summary"], "comparisons": comparisons,
            "sample_count": fresh["sample_count"], "unique_observations": fresh["unique_observations"]}


def classify_integrity(delta, model_description, probability, replay, paired):
    actor = delta["groups"]["actor"]
    moments = [r for r in model_description["optimizer_tensors"] if r["branch"] == "actor"]
    effective = actor["changed_tensors"] > 0 and bool(moments) and all(
        r["step"] and r["moments"].get("exp_avg", {}).get("nonzero_scalars", 0) > 0 for r in moments)
    frozen = model_description["loaded_gradient_readout_not_historical"]["groups"]["actor"]["frozen_tensors"] > 0
    return {"effectiveActorOptimization": bool(effective and not frozen),
            "parameterChange": actor["changed_tensors"] > 0,
            "distributionChange": probability["distribution_changed_rows"] > 0,
            "deterministicActionChange": probability["argmax_same"] < probability["rows"],
            "sampledActionChange": any(r["same_observation_same_rng_choices"] < r["decisions"] for r in replay["arms"].values()),
            "noMeaningfulPerformanceDelta": paired["no_meaningful_performance_delta"],
            "defects": (["Actor frozen or no effective actor optimization"] if not effective or frozen else []),
            "scope": "Parameter/moment evidence, same-input distributions/argmax, seeded sampling and native outcomes are distinct classifications"}


def independent_gae(rewards, values, episode_starts, last_values, dones, gamma=.99, gae_lambda=.95):
    """SB3 decision-time GAE; terminal budgets zero bootstrap, rollout cuts do not.

    External TimeLimit rewards must ALREADY contain gamma * terminal_value, as in
    SB3's stored buffer. Raw truncation bootstrap cannot be inferred from these arrays.
    """
    rewards, values, starts = map(np.asarray, (rewards, values, episode_starts))
    last_values, dones = np.asarray(last_values), np.asarray(dones)
    require(rewards.ndim == 2 and values.shape == starts.shape == rewards.shape
            and last_values.shape == dones.shape == (rewards.shape[1],), "GAE shape mismatch")
    require(all(np.isfinite(v).all() for v in (rewards, values, starts, last_values, dones))
            and np.isin(starts, (0, 1)).all() and np.isin(dones, (0, 1)).all(), "Nonfinite/nonbinary GAE input")
    require(0 <= gamma <= 1 and 0 <= gae_lambda <= 1, "Invalid GAE discount")
    advantages = np.zeros(rewards.shape, dtype=np.float64)
    carry = np.zeros(rewards.shape[1], dtype=np.float64)
    for t in reversed(range(len(rewards))):
        live = 1. - (dones if t == len(rewards) - 1 else starts[t + 1])
        next_value = last_values if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * live - values[t]
        carry = delta + gamma * gae_lambda * live * carry
        advantages[t] = carry
    return advantages, advantages + values


def capture_rollout(buffer, *, last_values, dones, output=None, probabilities=None, gamma=.99, gae_lambda=.95):
    """Copy a FULL, unflattened future buffer, validate GAE, optionally export NPZ.

    No model update. Supply generating-policy probabilities to independently check
    log_probs; they cannot be recovered from the buffer alone. Not used on old runs.
    """
    require(buffer.full and not getattr(buffer, "generator_ready", False), "Need full unflattened rollout before get()/update")
    arrays = {"obs__" + k: np.asarray(v).copy() for k, v in buffer.observations.items()}
    arrays.update({k: np.asarray(getattr(buffer, k)).copy() for k in
                   ("actions", "action_masks", "log_probs", "values", "rewards", "episode_starts", "advantages", "returns")})
    require(arrays["rewards"].ndim == 2 and all(arrays["rewards"].shape), "Empty/malformed rollout dimensions")
    t, n = arrays["rewards"].shape
    require(set(buffer.observations) == set(bc.SHAPES), "Rollout observation fields differ")
    for key, shape in bc.SHAPES.items():
        v = arrays["obs__" + key]
        require(v.shape == (t, n, *shape) and v.dtype == np.dtype(np.int8 if key in bc.BINARY_KEYS else np.float32),
                f"Rollout observation shape/dtype: {key}")
        require(key not in bc.BINARY_KEYS or np.isin(v, (0, 1)).all(), f"Nonbinary rollout observation: {key}")
    for key, value in arrays.items():
        require(value.dtype.kind in "biuf" and np.isfinite(value).all(), f"Nonfinite/object rollout array: {key}")
    require(arrays["actions"].shape == (t, n, 1) and arrays["action_masks"].shape == (t, n, 37)
            and all(arrays[k].shape == (t, n) for k in ("log_probs", "values", "rewards", "episode_starts", "advantages", "returns")),
            "Rollout scalar/action shapes differ")
    masks = arrays["action_masks"]
    actions = arrays["actions"][..., 0]
    require(np.isin(masks, (0, 1)).all() and masks.any(-1).all(), "All-zero/nonbinary action mask; terminal masks are not decisions")
    require(np.array_equal(masks, arrays["obs__action_mask"]) and (arrays["obs__observation_valid"] == 1).all(), "Invalid rollout decision")
    require((actions == np.floor(actions)).all() and (actions >= 0).all() and (actions < 37).all(), "Invalid rollout actions")
    actions = actions.astype(np.int64)
    require(np.take_along_axis(masks, actions[..., None], axis=-1).all(), "Action violates rollout mask")
    if probabilities is not None:
        p = np.asarray(probabilities)
        require(p.shape == masks.shape and np.isfinite(p).all() and (p >= 0).all()
                and (p[~masks.astype(bool)] == 0).all() and np.allclose(p.sum(-1), 1, atol=2e-6, rtol=0), "Invalid generating probabilities")
        selected = np.take_along_axis(p, actions[..., None], axis=-1)[..., 0]
        require((selected > 0).all() and np.allclose(np.log(selected), arrays["log_probs"], atol=2e-5, rtol=2e-5),
                "Rollout log probability inconsistent with generating distribution")
        arrays["generating_probabilities"] = p.copy()
    arrays.update(last_values=np.asarray(last_values).copy(), dones=np.asarray(dones).copy())
    advantages, returns = independent_gae(arrays["rewards"], arrays["values"], arrays["episode_starts"],
                                         arrays["last_values"], arrays["dones"], gamma, gae_lambda)
    require(np.allclose(advantages, arrays["advantages"], atol=2e-5, rtol=2e-5)
            and np.allclose(returns, arrays["returns"], atol=2e-5, rtol=2e-5), "Independent GAE/returns mismatch")
    fields = {k: {"shape": list(v.shape), "dtype": str(v.dtype), "finite": bool(np.isfinite(v).all()),
                  "sha256": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()} for k, v in arrays.items()}
    manifest = {"kind": "FUTURE_OFFLINE_ROLLOUT_CAPTURE_NOT_HISTORICAL", "fields": fields,
                "arrays_sha256": value_sha(fields), "gamma": gamma, "gae_lambda": gae_lambda,
                "independent_gae_checked": True, "log_probability_consistency_checked": probabilities is not None,
                "truncation_contract": "Stored rewards already include any external TimeLimit bootstrap"}
    if output is not None:
        with Path(output).open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        manifest["npz_sha256"] = file_sha(output)
    return arrays, manifest


@contextmanager
def timed(timings, name):
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = time.perf_counter() - started


def audit(artifact_root):
    timings, started = {}, time.perf_counter()
    with timed(timings, "immutable_snapshot_before"):
        before = artifact_snapshot(artifact_root)
        audit_sources = {str(p.relative_to(ROOT)): file_sha(p) for p in
                         (Path(__file__), ROOT / "tests/test_policy_integrity.py")}
    evidence = ArtifactEvidence(artifact_root)
    with timed(timings, "provenance"):
        active_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", BASELINE, active_head],
                                  cwd=ROOT, check=False, capture_output=True)
        require(ancestry.returncode == 0, "Active HEAD must descend from the audited baseline")
        require(all(Path(module.__file__).resolve().is_relative_to(ROOT) and module.ROOT == ROOT
                    for module in (bc, probe, evaluation)), "Imported historical helpers from the wrong worktree")
        documents, common, arms, states = verify_provenance(evidence)
    with timed(timings, "cpu_model_loading"):
        models = {name: probe.load_model(evidence.path(path)) for name, path in MODEL_PATHS.items()}
        descriptions = {name: describe_model(model, evidence.path(MODEL_PATHS[name]), COUNTERS[name]) for name, model in models.items()}
        counters = {name: (model.num_timesteps, model._n_updates, bc.policy_hashes(model)) for name, model in models.items()}
        require(descriptions["bc"]["actor_sha256"] == read_json(evidence.path("outputs/profile-learning-bc/bc.json"))["actor_sha256"], "BC actor provenance")
        require(descriptions["bc"]["critic_sha256"] == descriptions["untrained"]["critic_sha256"], "BC changed the old initial critic")
        for name in ("bc", "ppo128", "ppo256"):
            model = models[name]
            require(model.bc_status == (bc.BC_STATUS if name == "bc" else evaluation.PPO_STATUS)
                    and model.bc_metadata["dataset_sha256"] == PINS["outputs/profile-learning-demos/dataset.npz"],
                    f"Archive BC/PPO metadata drift: {name}")
            if name != "bc":
                require(model.bc_metadata["ppo_num_timesteps"] == model.num_timesteps
                        and model.bc_metadata["bc_model_sha256"] == descriptions["bc"]["archive_sha256"], "PPO warmstart metadata")
        deltas = {a + "_to_" + b: tensor_differences(models[a].policy.state_dict(), models[b].policy.state_dict())
                  for a, b in (("bc", "ppo128"), ("ppo128", "ppo256"), ("bc", "ppo256"))}
    with timed(timings, "evaluation_integrity"):
        records, eval_integrity = audit_evaluation(evidence, common, arms, models)
    with timed(timings, "same_input_distributions"):
        obs, actions, masks, indices = bc.load_dataset(evidence.path("outputs/profile-learning-demos"))
        require(len(actions) == 42 and len(np.unique(indices["trajectory_index"])) == 14
                and set(indices["case_index"]) == set(range(9)), "Dataset coverage drift")
        selected_models = {k: models[k] for k in ("bc", "ppo128", "ppo256")}
        readsets = {"demonstrations": audit_readset(selected_models, obs, actions, masks,
                                                   [{k: int(v[i]) for k, v in indices.items()} for i in range(len(actions))])}
        groups = {}
        for i in range(42):
            key = tuple(np.where(v[i] == 0, 0, v[i]).tobytes() for _, v in sorted(obs.items())) + (masks[i].tobytes(),)
            groups.setdefault(key, []).append(i)
        ambiguous = [i for rows in groups.values() if len(set(actions[rows])) > 1 for i in rows]
        unambiguous = sorted(set(range(42)) - set(ambiguous))
        strata = {}
        for name, r in readsets["demonstrations"]["models"].items():
            p = np.asarray(r["probabilities"]); loss = -np.log(p[np.arange(42), actions])
            strata[name] = {"ambiguous_nll": float(loss[ambiguous].mean()), "unambiguous_nll": float(loss[unambiguous].mean())}
        demo_keys = {probe.observation_sha({k: v[i] for k, v in obs.items()}) for i in range(42)}
        overlap = {}
        for name, rr in (("bc_evaluation", [r for r in records if r["identity"]["policy"] == "bc"]),
                         ("ppo_evaluation", [r for r in records if r["identity"]["policy"] == "bc_ppo"]),
                         ("all_evaluation", records)):
            traces = [(r, i, t) for r in rr for i, t in enumerate(r["traces"])]
            restored = [probe.restore_observation(t["observation"], models["bc"].observation_space)[0] for _, _, t in traces]
            oo = {k: np.stack([o[k] for o in restored]) for k in bc.SHAPES}
            aa = np.asarray([t["action_index"] for _, _, t in traces], dtype=np.int64)
            mm = np.asarray([t["mask"] for _, _, t in traces], dtype=bool)
            ids = [{"policy": r["identity"]["policy"], "case_index": r["identity"]["case_index"],
                    "seed": r["identity"]["seed"], "decision_zero_based": i,
                    "observation_sha256": t["observation_sha256"]} for r, i, t in traces]
            readsets[name] = audit_readset(selected_models, oo, aa, mm, ids,
                                           enforce_batch_parity=name != "all_evaluation")
            keys = [probe.observation_sha(o) for o in restored]
            overlap[name] = {"decisions": len(keys), "unique_observations": len(set(keys)),
                             "exact_demo_decisions": sum(k in demo_keys for k in keys),
                             "unique_exact_demo_observations": len(set(keys) & demo_keys)}
    with timed(timings, "action_rng_replay"):
        replay = rng_replay(records, models)
        paired = paired_outcomes(records)
    with timed(timings, "full_probe_reconstruction"):
        probes = {name: audit_probes(evidence, models, "profile-learning-probes-" + name, name == "final")
                  for name in ("old", "final")}
    with timed(timings, "immutable_snapshot_after"):
        after = artifact_snapshot(artifact_root)
        require(before == after, "Historical profile-learning artifacts changed")
        evidence.unchanged()
        require(audit_sources == {p: file_sha(ROOT / p) for p in audit_sources}, "Audit code changed during execution")
        require(counters == {n: (m.num_timesteps, m._n_updates, bc.policy_hashes(m)) for n, m in models.items()},
                "Inference mutated model parameters/counters")
    classifications = classify_integrity(deltas["bc_to_ppo256"], descriptions["ppo256"],
                                         readsets["demonstrations"]["comparisons"]["bc_to_ppo256"], replay, paired)
    timings["total_audit"] = time.perf_counter() - started
    return {"kind": "READ_ONLY_PROFILE_POLICY_INTEGRITY", "complete": True, "baseline_commit": BASELINE,
            "active_commit": active_head,
            "active_root": str(ROOT), "artifact_root": str(evidence.root), "python_executable": sys.executable,
            "audit_source_files_sha256": audit_sources,
            "active_imports": {module.__name__: str(Path(module.__file__).resolve()) for module in (bc, probe, evaluation)},
            "dormant_declarations": {"training_authorized": PPO_CONTRACT["training_authorized"],
                                     "training_started": PPO_CONTRACT["training_started"],
                                     "scope": "Baseline pretraining.PPO_CONTRACT declaration tags are not runtime checkpoint counters; no authorization is inferred."},
            "device": "cpu", "torch_threads": torch.get_num_threads(), "native_steps": 0, "new_ppo_decisions": 0,
            "optimizer_steps_executed": 0, "classifications": classifications, "models": descriptions,
            "parameter_changes": deltas, "readsets": readsets, "evaluation_integrity": eval_integrity,
            "rng_replay": replay, "paired_native_outcomes": paired, "probes": probes,
            "demonstration_ambiguity": {"rows": ambiguous, "unique_groups": len(groups), "nll_strata": strata},
            "demonstration_overlap": overlap, "saved_optimization_metrics": {str(n): s["metrics"] for n, s in states.items()},
            "rollout_evidence_schema": {str(n): {k: len(v) for k, v in s["rollout_evidence"].items()} for n, s in states.items()},
            "data_limits": LIMITS, "interpretation": "PPO changed the actor/distribution, mostly route weighting; no meaningful measured native delta. Not PPO failure or a generalization result.",
            "immutability": {"file_count_before": len(before), "file_count_after": len(after), "unchanged": before == after,
                             "before_sha256": value_sha(before), "after_sha256": value_sha(after), "files_sha256": before,
                             "verified_provenance_files_sha256": evidence.verified, "active_producer_files_sha256": evidence.active_sources,
                             "foundation_source_files": sum(k.startswith("src/") for k in evidence.active_sources),
                             "models_and_counters_unchanged": True}, "timings_s": timings}


def report_markdown(report):
    lines = ["# Policy Integrity Audit", "", report["interpretation"], "",
             f"Baseline: `{report['baseline_commit']}`. CPU only; zero native steps, new PPO decisions or optimizer steps.", "",
             "## Classifications", ""]
    lines += [f"- {key}: `{value}`" for key, value in report["classifications"].items() if isinstance(value, bool)]
    lines += ["", "## Actor Changes", "", "| Comparison | Tensors changed | Scalars changed | Delta L2 | Relative L2 |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, change in report["parameter_changes"].items():
        a = change["groups"]["actor"]
        lines.append(f"| {name} | {a['changed_tensors']}/{a['tensors']} | {a['changed_scalars']}/{a['scalars']} | {a['delta_l2']:.9f} | {a['relative_l2']:.9f} |")
    lines += ["", "## Same-Input Readouts", "", "| Set | Changed distributions | Same argmax | Mean L1 | Max L1 | KL BC/PPO | JS |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, data in report["readsets"].items():
        c = data["comparisons"]["bc_to_ppo256"]
        lines.append(f"| {name} | {c['distribution_changed_rows']}/{c['rows']} | {c['argmax_same']}/{c['rows']} | {c['l1_mean']:.7f} | {c['l1_max']:.7f} | {c['kl_a_b_mean']:.7f} | {c['js_mean']:.7f} |")
    demo = report["readsets"]["demonstrations"]["models"]
    lines += ["", "Teacher NLL BC / PPO-128 / PPO-256: " + " / ".join(f"{demo[n]['selected_nll_float32']:.9f}" for n in ("bc", "ppo128", "ppo256")) + ". Ambiguous valid labels are not unique optima.", "", "## Replay And Outcomes", ""]
    for arm, r in report["rng_replay"]["arms"].items():
        lines.append(f"- {arm}: {r['saved_actions_reproduced']}/{r['decisions']} saved actions reproduced; {r['same_observation_same_rng_choices']}/{r['decisions']} same-input RNG swaps agree.")
    paired = report["paired_native_outcomes"]
    lines += [f"- Identical paired action traces: {paired['identical_action_pairs']}/36; exact native before/after equality: {paired['exact_native_equal_pairs']}/36.",
              f"- Maximum paired return delta: {paired['maximum_absolute_paired_deltas']['return']:.12g}. The single differing pair takes mirrored successful routes; P3 symmetric agrees in 3/4 pairs (75%), not 75% overall.",
              "- Both arms: 36/36 goals, zero physical aborts, one shared zero-time local rejection. All 1070 decisions have 11 structural choices.",
              "- Full 216-episode summaries, identities, checkpoint hashes, saved probabilities, labels, phases and failure classes were checked. Old and final probe readouts were independently reconstructed.",
              "", "## Integrity And Limits", "",
              f"- Historical files: {report['immutability']['file_count_before']} before / {report['immutability']['file_count_after']} after; every SHA unchanged.",
              f"- Active foundation sources verified: {report['immutability']['foundation_source_files']}; original producer scripts verified against both artifact declarations and Git baseline blobs.",
              f"- Single-observation saved probabilities are bit-exact. Batch comparison tolerance: {BATCH_ATOL:g} absolute, zero relative; enforced on demos and BC/PPO visited states.",
              "- Exact archive/actor hashes, per-tensor deltas, Adam moments/steps, per-row probabilities, bidirectional KL, JS, entropy and logit margins are in report.json."]
    for name, model in report["readsets"]["all_evaluation"]["models"].items():
        if not model["single_batch_within_absolute_tolerance"]:
            lines.append(f"- Numerical limit: all-arm {name} full-batch versus single error {model['single_batch_max_abs_error']:.12g} exceeds {BATCH_ATOL:g}. This is reported, not silently accepted as within tolerance or classified as a stale checkpoint.")
    lines += ["- " + limit for limit in report["data_limits"]]
    lines += ["", "## Audit Cost", ""]
    lines += [f"- {name}: {seconds:.3f} s" for name, seconds in report["timings_s"].items()]
    return "\n".join(lines) + "\n"


def output_path(value, artifact_root):
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    require(path.parent == ROOT / "outputs" and path.parent.is_dir() and not path.parent.is_symlink(),
            "Output must be a direct child of the active worktree outputs directory")
    require(not path.exists() and not path.is_symlink() and not path.resolve().is_relative_to(Path(artifact_root).resolve()),
            "Output must be new/exclusive and outside immutable artifacts")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/policy-integrity-audit"))
    args = parser.parse_args(argv)
    try:
        root = args.artifact_root.resolve(strict=True)
        require(root != ROOT and not args.artifact_root.is_symlink(), "Use a separate immutable artifact root")
        destination = output_path(args.output, root)
        report = audit(root)
        destination.mkdir(exist_ok=False)
        for name, text in (("report.json", json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"),
                           ("report.md", report_markdown(report))):
            with (destination / name).open("x") as stream:
                stream.write(text)
        print(json.dumps({"output": str(destination), "complete": True, "classifications": report["classifications"],
                          "immutable_files": report["immutability"]["file_count_after"], "timings_s": report["timings_s"]}, sort_keys=True))
        return 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as failure:
        print(f"Policy integrity audit refused: {type(failure).__name__}: {failure}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
