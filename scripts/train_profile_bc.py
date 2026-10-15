#!/usr/bin/env python3
"""Actor-only masked BC on original schema-2 observations. Never runs on import.

Public interfaces:
  load_dataset(path) -> (observations, actions, masks, metadata)
    path is dataset.npz or its directory; metadata contains only the three int64
    index arrays and is NEVER passed to the policy.
  fit_actor(model, observations, actions, masks, *, epochs=3000) -> report
    Mutates only the actor, restoring the best cloned training-NLL state.
  transfer_policy(model, bc_model, observations, masks) -> evidence
    Strict full-policy transfer into a fresh compatible PPO, with empty optimizer.
  initialize_from_bc(model, bc_path, dataset_path=None) -> evidence
    Hash-verifies bc.json/manifest and optionally checks the frozen dataset before
    transfer. With no dataset_path, uses the dataset path frozen in the manifest.

SB3 archives use pickle: load only trusted local archives. No native imports,
environment construction, PPO .learn(), reward fitting, or held-out claims here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from importlib import metadata as package_metadata
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gymnasium as gym
import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.torch_layers import CombinedExtractor
import torch
from torch import nn

DEFAULT_DATASET = ROOT / "outputs/profile-learning-demos"
DEFAULT_OUTPUT = ROOT / "outputs/profile-learning-bc"
DEFAULT_INITIAL = ROOT / "outputs/stage6b-ppo-pilot/untrained.zip"
OLD_INITIAL_SHA256 = "40ba0208fed3aeb7b72416e7f4ad34e230156812c39d528bb5455a731e1f7da2"
OLD_MANIFEST_SHA256 = "7365f8bc78d9f4b82a8c5efeb5c70b2c4d80287fe583ccbb31b1c6ae0294b9a4"
SHAPES = {
    "action_mask": (37,), "contacts": (4, 10), "control": (25,),
    "control_reference": (32,), "feet": (2, 5), "hands": (2, 6),
    "holds": (9, 12), "motor_limits": (25,), "observation_valid": (1,),
    "profile": (14,), "progress": (4,), "qpos": (32,), "qvel": (31,),
    "warmstart": (31,),
}
BINARY_KEYS = {"action_mask", "contacts", "observation_valid"}
INDEX_KEYS = ("case_index", "trajectory_index", "step_index")
ACTOR_PREFIXES = ("mlp_extractor.policy_net.", "action_net.")
CONFIG = {"seed": 2027, "epochs": 3000, "learning_rate": .001,
          "adam_eps": 1e-5, "max_grad_norm": .5, "batch": "full",
          "objective": "masked categorical negative log likelihood",
          "selection": "minimum training NLL, cloned actor state",
          "early_stopping": False, "hyperparameter_search": False,
          "held_out_state_validation": False, "normalization": False,
          "device": "cpu", "torch_threads": 1}
BC_STATUS = "ACTOR_ONLY_BEHAVIOR_CLONED_NOT_PPO_TRAINED"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=invalid)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def load_dataset(path):
    """Read strictly typed NPZ arrays without pickle; return four separate dict/arrays.

    Accepts exactly obs__<original key>, actions, masks, and INDEX_KEYS. No extra
    feature/metadata arrays, dtype coercion, normalization, or route identifiers.
    Observation-space membership is additionally checked by validate_dataset().
    """
    path = Path(path)
    path = path / "dataset.npz" if path.is_dir() or path.suffix != ".npz" else path
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not ready: {path}; collect demos before running BC")
    expected = {f"obs__{key}" for key in SHAPES} | {"actions", "masks", *INDEX_KEYS}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != expected or len(archive.files) != len(expected):
            raise ValueError(f"Dataset keys differ: missing={sorted(expected - set(archive.files))}, "
                             f"extra={sorted(set(archive.files) - expected)}")
        arrays = {key: archive[key].copy() for key in archive.files}
    actions, masks = arrays["actions"], arrays["masks"]
    if actions.dtype != np.int64 or actions.ndim != 1 or not len(actions):
        raise ValueError("actions must be a nonempty int64 vector")
    n = len(actions)
    observations = {key: arrays[f"obs__{key}"] for key in SHAPES}
    for key, shape in SHAPES.items():
        values = observations[key]
        dtype = np.dtype(np.int8 if key in BINARY_KEYS else np.float32)
        if values.shape != (n, *shape) or values.dtype != dtype or not np.isfinite(values).all():
            raise ValueError(f"Invalid observation {key}: expected finite {dtype} {(n, *shape)}")
        if key in BINARY_KEYS and not np.isin(values, (0, 1)).all():
            raise ValueError(f"Nonbinary observation {key}")
    metadata = {key: arrays[key] for key in INDEX_KEYS}
    for key, values in metadata.items():
        if values.dtype != np.int64 or values.shape != (n,) or (values < 0).any():
            raise ValueError(f"{key} must be a nonnegative int64 vector of length {n}")
    _validate_observations(observations, masks)
    if (actions < 0).any() or (actions >= 37).any() or not masks[np.arange(n), actions].all():
        raise ValueError("Teacher action violates its structural mask/range")
    if not (observations["observation_valid"] == 1).all():
        raise ValueError("Invalid source observation")
    for trajectory in np.unique(metadata["trajectory_index"]):
        rows = np.flatnonzero(metadata["trajectory_index"] == trajectory)
        if (len(np.unique(metadata["case_index"][rows])) != 1
                or not np.array_equal(metadata["step_index"][rows], np.arange(len(rows)))):
            raise ValueError("Trajectory must have one case and ordered consecutive zero-based steps")
    return observations, actions, masks, metadata


def _validate_observations(observations, masks, model=None, *, allow_terminal=False):
    if not isinstance(observations, dict) or set(observations) != set(SHAPES):
        raise ValueError("Actor inputs must contain exactly the original 14 observation fields")
    if (not isinstance(masks, np.ndarray) or masks.dtype != np.bool_ or masks.ndim != 2
            or masks.shape[1] != 37 or not len(masks)):
        raise ValueError("masks must be bool N x 37")
    if not allow_terminal and not masks.any(axis=1).all():
        raise ValueError("Empty mask at a source decision (terminal masks are not BC labels)")
    for key, shape in SHAPES.items():
        values = observations[key]
        if (not isinstance(values, np.ndarray) or values.shape != (len(masks), *shape)
                or values.dtype != np.dtype(np.int8 if key in BINARY_KEYS else np.float32)
                or not np.isfinite(values).all()):
            raise ValueError(f"Malformed actor observation {key}")
    if not np.isin(observations["action_mask"], (0, 1)).all() or not np.array_equal(
            observations["action_mask"], masks):
        raise ValueError("masks differ from original observation action_mask")
    if model is not None:
        for row in range(len(masks)):
            if not model.observation_space.contains({k: v[row] for k, v in observations.items()}):
                raise ValueError(f"Record {row} is outside the old model's original observation space")


def validate_policy(model):
    """Fail closed on schema, architecture, normalization, or trainable extractors."""
    policy = model.policy
    if (not isinstance(model, MaskablePPO) or not isinstance(model.observation_space, gym.spaces.Dict)
            or set(model.observation_space.spaces) != set(SHAPES)
            or model.action_space != gym.spaces.Discrete(37)):
        raise ValueError("Expected the old schema-2 MaskablePPO spaces")
    for key, shape in SHAPES.items():
        space = model.observation_space[key]
        if space.shape != shape or space.dtype != np.dtype(np.int8 if key in BINARY_KEYS else np.float32):
            raise ValueError(f"Old observation layout changed: {key}")
    extractor = policy.features_extractor
    if (type(extractor) is not CombinedExtractor or extractor.features_dim != 402
            or not policy.share_features_extractor
            or policy.pi_features_extractor is not extractor or policy.vf_features_extractor is not extractor
            or list(extractor.parameters()) or list(extractor.buffers())
            or list(extractor.extractors) != list(model.observation_space.spaces)
            or any(type(layer) is not nn.Flatten for layer in extractor.extractors.values())):
        raise ValueError("Expected the original parameterless shared CombinedExtractor")
    for net in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
        if ([type(layer) for layer in net] != [nn.Linear, nn.Tanh, nn.Linear, nn.Tanh]
                or (net[0].in_features, net[0].out_features, net[2].in_features, net[2].out_features)
                != (402, 64, 64, 64) or net[0].bias is None or net[2].bias is None):
            raise ValueError("Expected exact 402 -> 64 Tanh -> 64 Tanh architecture")
    if (type(policy.action_net) is not nn.Linear or policy.action_net.in_features != 64
            or policy.action_net.out_features != 37 or policy.action_net.bias is None
            or type(policy.value_net) is not nn.Linear or policy.value_net.in_features != 64
            or policy.value_net.out_features != 1 or policy.value_net.bias is None):
        raise ValueError("Expected original actor and critic heads")
    expected_names = {f"mlp_extractor.{branch}.{layer}.{part}"
                      for branch in ("policy_net", "value_net") for layer in (0, 2)
                      for part in ("weight", "bias")}
    expected_names |= {f"{head}.{part}" for head in ("action_net", "value_net") for part in ("weight", "bias")}
    if set(policy.state_dict()) != expected_names or any(
            p.dtype != torch.float32 or not torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError("Unexpected or nonfinite policy tensors")
    # normalize_images is SB3's original default; these inputs contain no images.
    if model.get_vec_normalize_env() is not None:
        raise ValueError("Observation/reward normalization is forbidden")


def validate_dataset(model, observations, actions, masks):
    validate_policy(model)
    _validate_observations(observations, masks, model)
    if (not isinstance(actions, np.ndarray) or actions.dtype != np.int64
            or actions.shape != (len(masks),) or (actions < 0).any() or (actions >= 37).any()
            or not masks[np.arange(len(masks)), actions].all()):
        raise ValueError("Invalid/masked teacher labels")


def verify_source_hashes(hashes):
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Missing source_hashes")
    for name, expected in hashes.items():
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Unsafe source hash path: {name}")
        path = ROOT / name
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"Stale source hash: {name}")


def load_initial(path):
    """Verify old provenance before trusted deserialization; never attach an env."""
    path = Path(path).resolve()
    provenance_path, manifest_path = path.with_suffix(".json"), path.parent / "manifest.json"
    provenance, manifest = read_json(provenance_path), read_json(manifest_path)
    actual, manifest_sha = file_sha256(path), file_sha256(manifest_path)
    if (type(provenance.get("decisions")) is not int or provenance["decisions"] != 0
            or provenance.get("updated") is not False or provenance.get("sha256") != actual
            or provenance.get("manifest_sha256") != manifest_sha
            or manifest.get("observation_schema") != 2
            or manifest.get("kind") != "SCOPE_A_CAPPED_MASKABLE_PPO_PILOT"):
        raise ValueError("Initial zero-checkpoint provenance/hash mismatch")
    if path == DEFAULT_INITIAL.resolve() and (actual != OLD_INITIAL_SHA256 or manifest_sha != OLD_MANIFEST_SHA256):
        raise ValueError("Historical initial checkpoint differs from the expected old pilot")
    verify_source_hashes(manifest.get("frozen", {}).get("source_hashes"))
    model = MaskablePPO.load(path, env=None, device="cpu")
    validate_policy(model)
    _require_zero_ppo(model)
    return model, {"path": str(path), "sha256": actual, "manifest_sha256": manifest_sha,
                   "provenance_sha256": file_sha256(provenance_path)}


def _require_zero_ppo(model):
    if (type(model.num_timesteps) is not int or model.num_timesteps != 0
            or type(model._n_updates) is not int or model._n_updates != 0
            or model.policy.optimizer.state):
        raise ValueError("Expected zero PPO timesteps/updates and an unused empty PPO optimizer")


def dataset_evidence(path):
    """Verify build_profile_demos manifest/report, source freeze and episode SHAs.

    Missing/incomplete evidence fails closed: collection may still be in progress.
    No producer import or native validation/reexecution is performed here.
    """
    path = Path(path).resolve()
    path = path / "dataset.npz" if path.suffix != ".npz" else path
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not ready: {path}")
    actual = file_sha256(path)
    manifest_path, report_path = path.parent / "manifest.json", path.parent / "report.json"
    manifest, report = read_json(manifest_path), read_json(report_path)
    gates = ("complete", "data_valid", "source_hashes_stable", "evidence_hashes_stable",
             "independent_spawned_workers", "metadata_excluded_from_actor")
    if (manifest.get("kind") != "SCHEMA2_VALIDATED_PROFILE_DEMONSTRATIONS"
            or any(report.get(key) is not True for key in gates) or report.get("errors") != []
            or report.get("episodes") != report.get("native_goal_count")
            or report.get("manifest_sha256") != file_sha256(manifest_path)
            or report.get("dataset_sha256") != actual):
        raise ValueError("Incomplete dataset evidence or dataset/manifest SHA mismatch")
    frozen = manifest["frozen"]
    hashes = frozen["source_hashes"]
    verify_source_hashes(hashes)
    if report.get("source_hashes_end") != hashes:
        raise ValueError("Dataset source hashes changed during collection")
    evidence = {"path": str(path), "sha256": actual, "source_hashes": hashes,
                "evidence_hashes": {"manifest.json": file_sha256(manifest_path),
                                    "report.json": file_sha256(report_path)}}
    for name, expected in frozen["evidence_hashes"].items():
        reference = Path(name)
        reference = reference if reference.is_absolute() else ROOT / reference
        if not reference.is_relative_to(ROOT) or file_sha256(reference) != expected:
            raise ValueError(f"Stale dataset upstream evidence hash: {name}")
    if frozen["test_sha256"] != report.get("test_sha256_end"):
        raise ValueError("Dataset producer test hash changed")
    episode_hashes = report.get("episode_hashes", {})
    if not episode_hashes or len(episode_hashes) != report["episodes"]:
        raise ValueError("Missing per-trajectory dataset evidence")
    for name, expected in episode_hashes.items():
        reference = path.parent / name
        if Path(name).is_absolute() or ".." in Path(name).parts or file_sha256(reference) != expected:
            raise ValueError(f"Stale dataset trajectory hash: {name}")
        episode = read_json(reference)
        if episode.get("goal_reached") is not True or episode.get("data_valid") is not True or episode.get("error") is not None:
            raise ValueError(f"Invalid dataset trajectory: {name}")
        evidence["evidence_hashes"][name] = expected
    return evidence


def tensor_hash(state):
    """Stable tensor-byte hash, including sorted names, shapes and dtypes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        values = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((values.shape, values.dtype)).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def policy_hashes(model):
    state = model.policy.state_dict()
    return {"policy_sha256": tensor_hash(state),
            "actor_sha256": tensor_hash({k: v for k, v in state.items() if k.startswith(ACTOR_PREFIXES)}),
            "critic_sha256": tensor_hash({k: v for k, v in state.items() if not k.startswith(ACTOR_PREFIXES)})}


def masked_probabilities(model, observations, masks):
    """Eval probabilities, including SB3's finite uniform all-zero-terminal fallback.

    An all-zero terminal mask is not an action decision. It is accepted only for
    transfer parity checks; it is never a training row or sampled native action.
    """
    _validate_observations(observations, masks, model, allow_terminal=True)
    model.policy.set_training_mode(False)
    tensors, _ = model.policy.obs_to_tensor(observations)
    with torch.no_grad():
        probs = model.policy.get_distribution(tensors, action_masks=masks).distribution.probs.cpu().numpy().copy()
    live = masks.any(axis=1)
    if (not np.isfinite(probs).all() or (probs < 0).any()
            or not np.allclose(probs.sum(axis=1), 1., atol=2e-6, rtol=0.)
            or np.any(probs[live][~masks[live]] != 0.)):
        raise ValueError("Nonfinite or structurally invalid policy probabilities")
    return probs


def empirical_entropy_floor(observations, actions, masks):
    """Frequency-weighted H(teacher action | identical original observation, mask)."""
    groups = {}
    for row, action in enumerate(actions):
        # Canonicalize signed zero: numerically identical float inputs are a tie.
        key = tuple(np.where(values[row] == 0, 0, values[row]).tobytes()
                    for _, values in sorted(observations.items())) + (masks[row].tobytes(),)
        groups.setdefault(key, Counter())[int(action)] += 1
    entropy_sum = 0.
    ambiguous = []
    for counts in groups.values():
        total = sum(counts.values())
        entropy = -sum((count / total) * math.log(count / total) for count in counts.values())
        entropy_sum += total * entropy
        if len(counts) > 1:
            ambiguous.append({"rows": total, "action_counts": dict(sorted(counts.items())), "entropy_nats": entropy})
    return {"nll_floor": entropy_sum / len(actions), "identical_input_groups": len(groups),
            "ambiguous_groups": len(ambiguous), "ambiguous_rows": sum(g["rows"] for g in ambiguous),
            "ambiguous_labels": ambiguous, "grouping": "all 14 original observation fields plus structural mask"}


def fit_actor(model, observations, actions, masks, *, epochs=3000):
    """One fixed full-batch fit; epochs < 3000 is for synthetic unit fixtures only."""
    if type(epochs) is not int or not 1 <= epochs <= CONFIG["epochs"]:
        raise ValueError("epochs must be an integer in [1, 3000]")
    validate_dataset(model, observations, actions, masks)
    _require_zero_ppo(model)
    torch.set_num_threads(1)
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    policy = model.policy
    if policy.device.type != "cpu":
        raise ValueError("BC requires CPU")
    before = policy_hashes(model)
    floor = empirical_entropy_floor(observations, actions, masks)
    parameters = [p for name, p in policy.named_parameters() if name.startswith(ACTOR_PREFIXES)]
    requires_grad = {name: p.requires_grad for name, p in policy.named_parameters()}
    tensors, _ = policy.obs_to_tensor(observations)
    labels = torch.as_tensor(actions, device=policy.device)
    optimizer = torch.optim.Adam(parameters, lr=CONFIG["learning_rate"], eps=CONFIG["adam_eps"])
    best_loss, best_epoch, best_state = math.inf, 0, None
    metrics = []
    try:
        for name, parameter in policy.named_parameters():
            parameter.requires_grad_(name.startswith(ACTOR_PREFIXES))
        # Eval mode is intentional: this architecture has no dropout/normalization.
        policy.set_training_mode(False)
        for epoch in range(epochs + 1):
            distribution = policy.get_distribution(tensors, action_masks=masks)
            loss = -distribution.log_prob(labels).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite masked BC NLL")
            nll = float(loss.detach())
            probs = distribution.distribution.probs.detach()
            metrics.append({"epoch": epoch, "training_nll": nll, "entropy_floor": floor["nll_floor"],
                            "nll_above_floor": nll - floor["nll_floor"],
                            "teacher_probability_mean": float(probs[torch.arange(len(labels)), labels].mean()),
                            "training_top1_accuracy": float((probs.argmax(1) == labels).float().mean())})
            if nll < best_loss:
                best_loss, best_epoch = nll, epoch
                best_state = {name: value.detach().clone() for name, value in policy.state_dict().items()
                              if name.startswith(ACTOR_PREFIXES)}
            if epoch == epochs:
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, CONFIG["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            state = policy.state_dict()
            for name, value in best_state.items():
                state[name].copy_(value)
    finally:
        for name, parameter in policy.named_parameters():
            parameter.requires_grad_(requires_grad[name])
        optimizer.zero_grad(set_to_none=True)
        policy.set_training_mode(False)
    validate_policy(model)
    after = policy_hashes(model)
    if before["critic_sha256"] != after["critic_sha256"]:
        raise ValueError("BC modified critic/non-actor tensor bytes")
    _require_zero_ppo(model)
    probabilities = masked_probabilities(model, observations, masks)
    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite restored best actor probabilities")
    model.bc_status = BC_STATUS
    return {"status": BC_STATUS, "best_epoch": best_epoch, "epochs_completed": epochs,
            "initial_training_nll": metrics[0]["training_nll"], "best_training_nll": best_loss,
            "nll_above_empirical_floor": best_loss - floor["nll_floor"], "empirical_floor": floor,
            "hashes_before": before, "hashes_after": after, "metrics": metrics,
            "selection": CONFIG["selection"], "held_out_state_validation": False,
            "interpretation": "In-sample imitation only; nine deterministic cells all train. "
                              "Ambiguous valid teacher labels need not have a unique top-1 action. "
                              "No native success, generalization, or PPO convergence claim.",
            "ppo_num_timesteps": model.num_timesteps, "ppo_updates": model._n_updates,
            "ppo_optimizer_states": len(policy.optimizer.state), "native_steps": 0}


def transfer_policy(model, bc_model, observations, masks):
    """Strict full-policy copy, not optimizer/learner-state continuation.

    Both models must be zero-timestep/update compatible MaskablePPOs. The source
    must have BC status and the target an unused optimizer. Critic bytes must
    ALREADY agree (the target uses the same old initial critic). All full-policy
    tensors are copied with strict=True, target Adam state is cleared, and masked
    probabilities must agree exactly, including any supplied terminal masks.
    Returns actor/critic hashes and maximum probability difference. No .learn().
    """
    for candidate in (model, bc_model):
        validate_policy(candidate)
        _require_zero_ppo(candidate)
    if getattr(bc_model, "bc_status", None) != BC_STATUS:
        raise ValueError("Source is not a labeled BC checkpoint")
    if model.observation_space != bc_model.observation_space or model.action_space != bc_model.action_space:
        raise ValueError("Transfer spaces differ from the original checkpoint")
    before, source = policy_hashes(model), policy_hashes(bc_model)
    if before["critic_sha256"] != source["critic_sha256"]:
        raise ValueError("Fresh PPO critic does not match the unchanged BC/old-initial critic")
    expected = masked_probabilities(bc_model, observations, masks)
    model.policy.load_state_dict(bc_model.policy.state_dict(), strict=True)
    model.policy.optimizer.state.clear()
    actual = masked_probabilities(model, observations, masks)
    after = policy_hashes(model)
    difference = float(np.max(np.abs(actual - expected)))
    if difference != 0. or after != source or before["critic_sha256"] != after["critic_sha256"]:
        raise ValueError("Policy transfer changed critic bytes or masked probabilities")
    model.bc_status = BC_STATUS
    return {"hashes_before": before, "hashes_after": after, "source_hashes": source,
            "max_probability_difference": difference, "critic_unchanged": True,
            "ppo_optimizer_states": len(model.policy.optimizer.state),
            "new_ppo_initial_num_timesteps_expected": 0, "new_ppo_initial_updates_expected": 0}


def initialize_from_bc(model, bc_path, dataset_path=None):
    """Trusted archive facade for transfer_policy; returns hash/probability evidence."""
    path = Path(bc_path).resolve()
    path = path / "bc.zip" if path.is_dir() else path
    provenance = read_json(path.parent / "bc.json")
    manifest = read_json(path.parent / "manifest.json")
    if (provenance.get("status") != BC_STATUS or provenance.get("model_sha256") != file_sha256(path)
            or provenance.get("manifest_sha256") != file_sha256(path.parent / "manifest.json")
            or provenance.get("report_sha256") != file_sha256(path.parent / "report.json")
            or provenance.get("new_ppo_initial_num_timesteps_expected") != 0
            or provenance.get("new_ppo_initial_updates_expected") != 0
            or provenance.get("ppo_num_timesteps") != 0 or provenance.get("ppo_updates") != 0
            or provenance.get("ppo_optimizer_states") != 0
            or manifest.get("status") != BC_STATUS
            or provenance.get("critic_before_sha256") != provenance.get("critic_after_sha256")):
        raise ValueError("BC provenance/hash/critic contract mismatch")
    frozen = manifest["frozen"]
    verify_source_hashes(frozen["source_hashes"])
    evidence = dataset_evidence(dataset_path or frozen["dataset"]["path"])
    if (any(evidence[key] != frozen["dataset"][key] for key in ("sha256", "evidence_hashes", "source_hashes"))
            or provenance.get("dataset_sha256") != evidence["sha256"]
            or provenance.get("initial_sha256") != frozen["initial"]["sha256"]):
        raise ValueError("Transfer dataset differs from frozen BC dataset")
    observations, _, masks, _ = load_dataset(evidence["path"])
    bc_model = MaskablePPO.load(path, env=None, device="cpu")
    hashes = policy_hashes(bc_model)
    if (hashes["actor_sha256"] != provenance.get("actor_sha256")
            or hashes["critic_sha256"] != provenance.get("critic_after_sha256")
            or getattr(bc_model, "bc_metadata", {}).get("dataset_sha256") != evidence["sha256"]
            or bc_model.bc_metadata.get("initial_sha256") != frozen["initial"]["sha256"]):
        raise ValueError("BC actor/critic tensor hash mismatch")
    result = transfer_policy(model, bc_model, observations, masks)
    result.update(bc_model_sha256=file_sha256(path), dataset_sha256=evidence["sha256"])
    return result


def source_hashes():
    paths = [p for p in (ROOT / "src").rglob("*") if p.is_file()
             and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")]
    paths += [ROOT / name for name in ("scripts/ppo_pilot_support.py", "scripts/train_ppo_pilot.py",
                                      "scripts/train_profile_bc.py", "tests/test_profile_bc.py")]
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted(paths)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--initial", type=Path, default=DEFAULT_INITIAL)
    args = parser.parse_args(argv)
    try:
        dataset = dataset_evidence(args.dataset)
        observations, actions, masks, indices = load_dataset(dataset["path"])
        if (len(actions) != 42 or len(np.unique(indices["trajectory_index"])) != 14
                or set(indices["case_index"]) != set(range(9))
                or any(np.count_nonzero(indices["trajectory_index"] == t) != 3
                       for t in np.unique(indices["trajectory_index"]))):
            raise ValueError("Expected exactly 42 source rows, 14 three-action successful trajectories, nine cells")
        model, initial = load_initial(args.initial)
        validate_dataset(model, observations, actions, masks)
        sources = source_hashes() | dataset["source_hashes"]
        versions = {name: package_metadata.version(name) for name in
                    ("numpy", "torch", "gymnasium", "stable-baselines3", "sb3-contrib", "matplotlib", "cloudpickle")}
        frozen = {"config": CONFIG, "source_hashes": sources, "dataset": dataset,
                  "initial": initial, "dependencies": versions, "python": sys.version}
        output = args.output.resolve()
        if not output.parent.is_dir() or output.is_symlink():
            raise ValueError("Existing output parent required; symlink output forbidden")
        output.mkdir(exist_ok=False)
        report = fit_actor(model, observations, actions, masks)
        if (source_hashes() | dataset["source_hashes"] != sources
                or dataset_evidence(args.dataset) != dataset
                or file_sha256(args.initial) != initial["sha256"]
                or file_sha256(args.initial.with_suffix(".json")) != initial["provenance_sha256"]
                or file_sha256(args.initial.parent / "manifest.json") != initial["manifest_sha256"]):
            raise ValueError("Frozen sources/data/initial changed during BC")
        verify_source_hashes(sources)
        manifest = {"kind": "PROFILE_MASKED_ACTOR_ONLY_BC", "status": BC_STATUS,
                    "observation_schema": 2, "frozen": frozen, "best_epoch": report["best_epoch"],
                    "held_out_state_validation": False, "historical_untrained_rewritten": False,
                    "ppo_num_timesteps": 0, "ppo_updates": 0, "native_steps": 0}
        model.bc_metadata = {"status": BC_STATUS, "dataset_sha256": dataset["sha256"],
                             "initial_sha256": initial["sha256"], "best_epoch": report["best_epoch"],
                             "new_ppo_initial_num_timesteps_expected": 0}
        model.save(output / "bc.zip")
        restored = MaskablePPO.load(output / "bc.zip", env=None, device="cpu")
        parity = transfer_policy(model, restored, observations, masks)
        report.update(archive_roundtrip=parity, rows=len(actions), trajectories=14, cells=9,
                      dataset_sha256=dataset["sha256"], initial_sha256=initial["sha256"])
        write_json(output / "manifest.json", manifest)
        with (output / "metrics.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report["metrics"][0]))
            writer.writeheader()
            writer.writerows(report.pop("metrics"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        with (output / "metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        ax.plot([int(row["epoch"]) for row in rows], [float(row["training_nll"]) for row in rows], label="Training NLL")
        ax.axhline(report["empirical_floor"]["nll_floor"], color="black", linestyle="--", label="Empirical label entropy floor")
        ax.set(xlabel="Full-batch actor epoch", ylabel="Nats per source decision", title="In-sample imitation, no held-out validation")
        ax.legend()
        fig.savefig(output / "curves.png", dpi=140)
        plt.close(fig)
        write_json(output / "report.json", report)
        write_json(output / "bc.json", {"status": BC_STATUS, "model": "bc.zip",
                   "model_sha256": file_sha256(output / "bc.zip"),
                   "manifest_sha256": file_sha256(output / "manifest.json"),
                   "report_sha256": file_sha256(output / "report.json"),
                   "actor_sha256": report["hashes_after"]["actor_sha256"],
                   "critic_before_sha256": report["hashes_before"]["critic_sha256"],
                   "critic_after_sha256": report["hashes_after"]["critic_sha256"],
                   "dataset_sha256": dataset["sha256"], "initial_sha256": initial["sha256"],
                   "ppo_num_timesteps": 0, "ppo_updates": 0, "ppo_optimizer_states": 0,
                   "new_ppo_initial_num_timesteps_expected": 0, "new_ppo_initial_updates_expected": 0,
                   "historical_untrained_rewritten": False})
        print(f"{BC_STATUS}: {output / 'bc.zip'}; best epoch {report['best_epoch']}, "
              f"NLL {report['best_training_nll']:.6g}, floor {report['empirical_floor']['nll_floor']:.6g}")
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"BC refused: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
