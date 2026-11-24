#!/usr/bin/env python3
"""Independent Native worker, with a pinned NumPy target10/636 checkpoint actor.

python -B -m scripts.local_native_worker --config native.json --output DIRECTORY

The caller (normally local_training_runner.Runner) owns execution exclusivity.
Config requires operation="native", bank (JSON path), and task (one task dict).
Learned control additionally requires checkpoint (directory) and checkpoint_pins
with manifest.json/state.npz SHA256 values. Optional keys: candidate, controller,
horizon_s, control, policy_sampling (mean/gaussian/frozen_gaussian),
policy_sampling_seed, policy_sampling_std_scale, seed, runtime_s. Independent
control is zero, positive, or random and never loads a checkpoint. SIGUSR1,
SIGTERM and SIGINT request cancellation at the next physical interval boundary.
No supervisor, account, source-epoch audit, quota or STOP file is consulted.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import threading

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]

from scripts import contact_task_native as native
from scripts import contact_task_target_policy as target
from scripts.local_endpoint_intents import STAGED, staged_descriptor


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _contract(manifest, controller, horizon_s):
    """Check the explicit inference/physical ABI, not a fixed training profile.

    Backend/source receipts are recorded identities, not admission to an old
    account. Physical reconstruction is checked independently by the Native owner.
    """
    config = manifest.get("config")
    if (not isinstance(config, dict) or set(config) != set(target.w._ppo_profile(10))
            or config["mode"] != "scratch" or type(config["active_actions"]) is not int
            or config["active_actions"] != 10):
        raise ValueError("Require the complete scratch target10 PPO config keyset")
    # Mirror PPOConfig validation without importing its JAX/Optax module. Only
    # inference-affecting settings stay fixed; training hyperparameters may vary.
    for name, value in config.items():
        if name not in ("mode", "epochs", "minibatches") and (
                type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError("Require finite numeric PPO config setting: " + name)
    if (config["actor_mean_bound"] != 2.
            or not 0 < config["learning_rate"] or not 0 < config["initial_std"] <= 1
            or not 0 < config["clip_ratio"] < 1 or not 0 < config["max_grad_norm"] or not 0 < config["max_kl"]
            or not 0 < config["discount_dt"] or not 0 < config["residual_scale"] <= 1
            or not 0 < config["gamma"] <= 1 or not 0 <= config["gae_lambda"] <= 1
            or config["value_coefficient"] < 0 or config["entropy_coefficient"] < 0
            or any(type(config[k]) is not int or config[k] < 1 for k in ("epochs", "minibatches"))):
        raise ValueError("Invalid PPO config ranges or target actor_mean_bound (must be 2)")
    api = target.w._pure()
    if controller not in (target.MODE, api.stance.REACH_MODE):
        raise ValueError("Local actor requires target10/26 or Reach20, not a shape-guessed ABI")
    if horizon_s != (20. if controller == api.stance.REACH_MODE else 12.):
        raise ValueError("Checkpoint controller/task horizon mismatch")
    abi, _ = api.brake.action_contract(controller)
    contracts = manifest.get("contracts", {})
    env = contracts.get("environment", {})
    baseline = api.layout.ClimberProfile("baseline").to_dict()
    reward = env.get("reward_spec")
    backend = env.get("backend_contract", {})
    layout_sha = env.get("layout_registry_sha256")
    expected = dict(model_abi=dict(family=target.w.FAMILY, nq=32, nv=31, nu=25, neq=8),
        observation=dict(id=target.w.OBSERVATION, size=636, hold_slots=8,
            task_feature_names=list(api.task.FEATURE_NAMES), layout=target.observation_layout()),
        action=dict(id=abi, interface=controller, size=26, active_actions=10,
            environment_size=10, inactive_carrier="exact_zero"), profile="baseline",
        environment=dict(controller=api.stance.controller_contract(target.numeric.controller_descriptor(), controller),
            physical_profile=baseline, network_contract=dict(model_abi=dict(nq=32, nv=31, nu=25, neq=8),
                physical_profile=baseline, hold_slots=8, source_supports=4, prospective_targets=4,
                task_schema="contact_task_v1", goal_schema="actual_compiled_canonical_END_frames_v1"),
            reward_spec=reward, contact_numerics=api.contact.contact_numerics(),
             backend_contract=backend, layout_registry_sha256=layout_sha, contact_policy=target.w.CONTACT_POLICY,
             horizon_s=horizon_s, inner_period_s=.02, physics_timestep_s=.002, policy_period_s=.2))
    if controller == api.stance.REACH_MODE and contracts.get("action", {}).get("id") == STAGED:
        expected["action"].update(id=STAGED, endpoint_targets=True)
        expected["environment"]["controller"]["endpoint_targets"] = staged_descriptor()
    if (manifest.get("schema") != "boulder_gpu_learner_v1" or contracts != expected
            or manifest.get("versions") != target.numeric.VERSIONS
            or manifest.get("dynamics_state_saved") is not False
            or manifest.get("resume_semantics") != "fresh_admitted_episode_resets_not_bit_exact_rollout"
            or manifest.get("curriculum", {}).get("teacher_free") is not True
            or manifest.get("curriculum", {}).get("stage") != target.w.FAMILY
            or not isinstance(reward, dict) or not isinstance(reward.get("id"), str) or not reward["id"]
            or backend.get("schema") != "contact_task_backend_versions_v1"
            or any(backend.get("installed_versions", {}).get(k) != v for k, v in target.numeric.VERSIONS.items())
            or not isinstance(layout_sha, str) or len(layout_sha) != 64
            or any(c not in "0123456789abcdef" for c in layout_sha)):
        raise ValueError("Require exact target10/636 inference/physics contract; reward and training profiles may differ")
    json.dumps(manifest, allow_nan=False)
    return contracts


def load_actor(checkpoint, *, pins, controller="task_space_target", horizon_s=12.,
               policy_sampling="mean", policy_sampling_seed=None, policy_sampling_std_scale=1.):
    """Restore a fully pinned numeric learner without JAX or supervised exports.

    Returns a callable with arrays, metadata, manifest, calls, distribution, and
    last_distribution attributes. last_distribution comes from the same forward
    pass that selected the action, so recording it causes no extra actor calls.
    """
    path = Path(checkpoint).absolute()
    names = ("manifest.json", "state.npz")
    if (not isinstance(pins, dict) or set(pins) != set(names)
            or any(not isinstance(pins[n], str) or len(pins[n]) != 64
                or any(c not in "0123456789abcdef" for c in pins[n]) for n in names)):
        raise ValueError("Require explicit manifest.json and state.npz SHA256 pins")
    for name in names:
        file = path / name
        if file != file.resolve() or not file.is_file() or _sha(file) != pins[name]:
            raise ValueError("Local numeric checkpoint pin mismatch")
    manifest = json.loads((path / "manifest.json").read_text())
    contracts = _contract(manifest, controller, horizon_s)
    inventory = target.numeric.numeric_inventory()
    if manifest.get("arrays") != inventory or manifest.get("state_sha256") != pins["state.npz"]:
        raise ValueError("Require the complete explicit 41-leaf target learner inventory/hash")
    if policy_sampling == "gaussian":
        policy_sampling = "frozen_gaussian"
    if (policy_sampling not in ("mean", "frozen_gaussian")
            or policy_sampling_seed is not None and (type(policy_sampling_seed) is not int
                or not 0 <= policy_sampling_seed <= 0xffffffff)
            or policy_sampling == "frozen_gaussian" and policy_sampling_seed is None
            or type(policy_sampling_std_scale) not in (int, float)
            or not math.isfinite(policy_sampling_std_scale) or not .25 <= policy_sampling_std_scale <= 2.
            or policy_sampling == "mean" and policy_sampling_std_scale != 1.):
        raise ValueError("Require mean or seeded Gaussian with finite std scale in [0.25,2.0]; mean scale is 1.0")
    mapping = dict(actor_b=0, actor_w=1, hidden0_b=4, hidden0_w=5,
        hidden1_b=6, hidden1_w=7, log_std=8, stats_count=29, stats_mean=30, stats_m2=31)
    with np.load(path / "state.npz", allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(inventory) or len(set(archive.files)) != len(inventory):
            raise ValueError("Local checkpoint numeric inventory mismatch")
        for name, spec in inventory.items():
            value = archive[name]
            if (value.dtype.kind not in "bifu" or not np.isfinite(value).all()
                    or dict(shape=list(value.shape), dtype=str(value.dtype)) != spec):
                raise ValueError("Invalid checkpoint numeric array: " + name)
        if any(int(archive[f"leaf_{i:04d}"]) != 0 for i in (38, 39, 40)):
            raise ValueError("Require zero BC attempts/accepted/samples")
        if any(float(archive[f"leaf_{i:04d}"]) < 0 for i in (9, 29, 32, 33, 34, 35, 36, 37)):
            raise ValueError("Negative learner counter")
        values = {name: archive[f"leaf_{i:04d}"].copy() for name, i in mapping.items()}
    if any(_sha(path / name) != pins[name] for name in names):
        raise ValueError("Checkpoint changed during numeric restore")
    gaussian = policy_sampling == "frozen_gaussian"
    std_scale = float(policy_sampling_std_scale)
    distribution = target._infer(values, dict(policy_sampling="frozen_gaussian",
        policy_sampling_seed=policy_sampling_seed if gaussian else 0,
        policy_sampling_std_scale=std_scale)).distribution
    rng = np.random.Generator(np.random.PCG64(policy_sampling_seed)) if gaussian else None

    def actor(observations):
        actor.calls += 1
        mean, log_std = distribution(observations)
        actor.last_distribution = dict(bounded_latent_mean=mean.copy(), clipped_log_std=log_std.copy())
        latent = mean
        if gaussian:
            latent = mean + np.exp(log_std) * np.float32(std_scale) * rng.standard_normal(mean.shape, dtype=np.float32)
        action = np.tanh(latent).astype(np.float32)
        action[..., 10:] = 0.
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite local target actor inference")
        return action

    actor.arrays = target.numeric._arrays({k: values[k] for k in target.ARRAY_SHAPES})
    actor.arrays["log_std"] = values["log_std"]
    actor.arrays["log_std"].flags.writeable = False
    actor.calls, actor.last_distribution, actor.distribution = 0, None, distribution
    actor.manifest = deepcopy(manifest)
    actor.metadata = dict(schema="local_native_actor_v1", abi=contracts["action"]["id"],
        source_checkpoint=dict(path=str(path), manifest_sha256=pins["manifest.json"], state_sha256=pins["state.npz"]),
        config=deepcopy(manifest["config"]), contracts=deepcopy(contracts),
        policy_sampling=policy_sampling, policy_sampling_seed=policy_sampling_seed,
        policy_sampling_std_scale=std_scale, learned_log_std=values["log_std"].tolist(),
        native_rng="numpy_PCG64_standard_normal_float32" if gaussian else None,
        distribution=dict(latent_mean="2*tanh(raw_actor_mean/2)", log_std_clip=[-7., .5],
            action="tanh(bounded_latent_mean+std_scale*exp(clipped_learned_log_std)*standard_normal)" if gaussian
                else "tanh(bounded_latent_mean)", policy_sampling_std_scale=std_scale,
            active_actions=10, carrier_size=26, inactive_carrier="exact_zero", policy_period_s=.2),
        stats_adaptation=False, optimizer_updates=0, BC_attempts=0, physical_conformance=False)
    return actor


def run(config, output, *, cancel_check=None):
    """Execute exactly the requested episode; no retries, resets or account shim."""
    if not isinstance(config, dict) or config.get("operation") != "native":
        raise ValueError("Local Native config requires operation=native")
    if not isinstance(config.get("task"), dict) or not isinstance(config.get("bank"), str):
        raise ValueError("Require a bank JSON path and one explicit task dict")
    output = Path(output).absolute()
    if not output.is_dir() or output != output.resolve():
        raise ValueError("Require an existing canonical local output directory")
    bank_path = Path(config["bank"]).absolute()
    bank = json.loads(bank_path.read_text())
    controller, horizon = config.get("controller", target.MODE), config.get("horizon_s", 12.)
    control = config.get("control", "closed_loop" if config.get("checkpoint") else "positive")
    sampling = dict(policy_sampling=config.get("policy_sampling", "mean"),
        policy_sampling_seed=config.get("policy_sampling_seed"),
        policy_sampling_std_scale=config.get("policy_sampling_std_scale", 1.))
    actor = None
    if control == "closed_loop":
        if not config.get("checkpoint") or not config.get("checkpoint_pins"):
            raise ValueError("Learned Native requires checkpoint and explicit checkpoint_pins")
        actor = load_actor(config["checkpoint"], pins=config["checkpoint_pins"],
            controller=controller, horizon_s=horizon, **sampling)
        if actor.metadata["contracts"]["environment"]["physical_profile"] != bank["physical_parameters"]:
            raise ValueError("Actor and bank physical profiles differ")
    elif control not in ("zero", "positive", "random") or any(
            config.get(k) is not None for k in ("checkpoint", "checkpoint_pins")):
        raise ValueError("Independent control requires zero/positive/random and no checkpoint")
    info = deepcopy(actor.metadata) if actor is not None else {}
    info["bank_source"] = dict(path=str(bank_path), sha256=_sha(bank_path))
    return native.run_physical(bank, config["task"], output, candidate=config.get("candidate", 0),
        controller=controller, horizon_s=horizon, policy=actor, policy_module=target if actor is not None else None,
        policy_info=info, control=control, seed=config.get("seed", 0),
        cancel_check=cancel_check, runtime_s=config.get("runtime_s", 1800.), **sampling)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cancelled, handlers = threading.Event(), {}
    exit_code = 0
    try:
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            handlers[sig] = signal.signal(sig, lambda signum, frame: cancelled.set())
        try:
            report = run(json.loads(args.config.read_text()), args.output, cancel_check=cancelled.is_set)
        except Exception as exc:
            # Do not relabel unknown partial exposure as a zero-step episode.
            report = dict(complete=False, status="WORKER_ERROR", physical_valid=False, task_success=False, success=False,
                error_type=type(exc).__name__, stop_reason=str(exc), native_intervals=None,
                actor_calls=None, all_failed_episodes_retained=True,
                native_samples_present=(args.output / "native-samples.jsonl").exists())
            exit_code = 1
        native._write(args.output / "result.json", report)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    print(json.dumps({k: report[k] for k in ("status", "task_success", "native_intervals", "actor_calls")}))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
