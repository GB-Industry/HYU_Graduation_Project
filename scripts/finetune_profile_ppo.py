#!/usr/bin/env python3
"""One preregistered BC-to-PPO experiment: 256 decisions, never an automatic 1024.

No resume, retries, hyperparameter search or extra native evaluation. Imports do
not construct environments. All PPO math, worker guards and durable accounting
belong to train_ppo_pilot. Load only trusted local SB3 archives (pickle).
"""
from __future__ import annotations

import argparse
from functools import partial
from importlib import metadata
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import first: the pilot sets thread limits before NumPy/Torch imports.
from scripts import train_ppo_pilot as pilot
from scripts import train_profile_bc as bc

EXPERIMENT = {"planned_decisions": 256, "authorized_max_decisions": 1024,
              "anchor_nll_max_increase": .15, "physical_abort_fraction": .10,
              "min_completed_episodes_per_rollout": 10,
              "hyperparameter_search": False, "automatic_budget_increase": False,
              "resume": False, "retry": False}
PPO_STATUS = "BC_INITIALIZED_PPO"


class DegradationStop(RuntimeError):
    """A valid updated policy degraded; not numerical/protocol corruption."""


class PlannedLedger(pilot.DecisionLedger):
    def __init__(self, path):
        super().__init__(path, cap=1024)

    def reserve(self, count=4):
        if self.consumed + count > 256:
            raise pilot.PilotStop("Dispatch would exceed the preregistered 256 decisions")
        super().reserve(count)


def new_model(env, config):
    """Seed 314159 must recreate the old critic; BC transfer fails if it does not."""
    kwargs = {k: config[k] for k in ("n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
              "learning_rate", "clip_range", "ent_coef", "vf_coef", "max_grad_norm", "seed", "device", "target_kl")}
    return pilot.CheckedMaskablePPO(pilot.CheckedMultiInputPolicy, env, verbose=0,
                                   policy_kwargs={"net_arch": config["net_arch"]}, **kwargs)


def anchor_nll(model, observations, actions, masks):
    bc.validate_dataset(model, observations, actions, masks)
    model.policy.set_training_mode(False)
    tensors, _ = model.policy.obs_to_tensor(observations)
    with pilot.torch.no_grad():
        distribution = model.policy.get_distribution(tensors, action_masks=masks)
        nll = -distribution.log_prob(pilot.torch.as_tensor(actions, device=model.device)).mean()
    pilot.finite("anchor NLL", nll)
    return float(nll)


def commit_update(output, model, ledger, sampler, manifest_hash, metrics, evidence,
                  arrays, baseline, freeze_check):
    """Only an actual checked update is committed; degradation stops AFTER commit."""
    freeze_check()
    if (model.num_timesteps not in (128, 256) or metrics["decisions"] != model.num_timesteps
            or metrics["mask_decisions_checked"] != 128 or metrics["numeric_checks_passed"] is not True
            or metrics["optimizer_steps"] <= 0 or not model.policy.optimizer.state):
        raise pilot.PilotStop("Incomplete actual post-update checks")
    observations, actions, masks, _ = arrays
    current = anchor_nll(model, observations, actions, masks)
    episodes = [e["pilot_episode"] for e in evidence.get("episodes", [])]
    if any(type(e.get("physical_failure")) is not bool for e in episodes):
        raise pilot.PilotStop("Completed episode omitted physical-abort telemetry")
    aborts = sum(e["physical_failure"] for e in episodes)
    fraction = aborts / len(episodes) if episodes else None
    reasons = []
    if current - baseline > EXPERIMENT["anchor_nll_max_increase"]:
        reasons.append("anchor NLL increased by more than 0.15 nats")
    if (len(episodes) >= EXPERIMENT["min_completed_episodes_per_rollout"]
            and fraction > EXPERIMENT["physical_abort_fraction"]):
        reasons.append("completed-episode physical-abort fraction exceeds 0.10")
    metrics.update(anchor_nll=current, baseline_anchor_nll=baseline, anchor_nll_increase=current - baseline,
                   completed_episodes=len(episodes), physical_abort_episodes=aborts,
                   physical_abort_fraction=fraction, goal_episodes=sum(bool(e.get("goal_reached")) for e in episodes),
                   degradation_stop=bool(reasons))
    model.bc_status = PPO_STATUS
    model.bc_metadata.update(status=PPO_STATUS, ppo_num_timesteps=model.num_timesteps)
    state = pilot.save_checkpoint(output, model, ledger, metrics, evidence, manifest_hash, sampler.snapshot())
    pilot.validate_checkpoint(output, ledger, manifest_hash)
    restored = pilot.CheckedMaskablePPO.load(output / state["model"], env=None, device="cpu")
    if (restored.num_timesteps != state["decisions"] or restored._n_updates != model._n_updates
            or restored.bc_status != PPO_STATUS or restored.bc_metadata != model.bc_metadata
            or not restored.policy.optimizer.state or bc.policy_hashes(restored) != bc.policy_hashes(model)):
        raise pilot.PilotStop("Updated archive count/status/tensor/optimizer regression")
    pilot.append_metrics(output / "metrics.csv", metrics)
    pilot.atomic_json(output / f"focused_checks_{model.num_timesteps}.json", {
        "decisions": model.num_timesteps, "archive_num_timesteps": restored.num_timesteps,
        "ppo_updates": restored._n_updates, "bc_status": restored.bc_status,
        "updated_checkpoint_verified": True, "numeric_checks_passed": True,
        "checkpoint_sha256": pilot.file_hash(output / f"checkpoint_{model.num_timesteps}.json"),
        "native_decisions_for_checks": 0, "metrics": metrics}, exclusive=True)
    freeze_check()
    if reasons:
        raise DegradationStop("; ".join(reasons))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc", type=Path, default=ROOT / "outputs/profile-learning-bc/bc.zip")
    parser.add_argument("--dataset", type=Path, default=ROOT / "outputs/profile-learning-demos")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/profile-learning-ppo")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/ppo_pilot.json")
    args = parser.parse_args(argv)
    paths = [p if p.is_absolute() else ROOT / p for p in (args.bc, args.dataset, args.output, args.config)]
    bc_path, dataset_path, output, config_path = paths
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise pilot.PilotStop("Exclusive fresh output with existing parent required; no resume/additional run")
    output = output.resolve()
    config = pilot.validate_config(pilot.read_json(config_path))
    if config != pilot.validate_config(pilot.DEFAULT_CONFIG):
        raise pilot.PilotStop("This experiment requires the unchanged default PPO configuration")
    versions = {name: metadata.version(name) for name in
                (*pilot.EXPECTED_VERSIONS, "mujoco", "matplotlib", "cloudpickle")}
    for name, expected in pilot.EXPECTED_VERSIONS.items():
        if versions[name] not in ((expected, expected + "+cpu") if name == "torch" else (expected,)):
            raise pilot.PilotStop(f"Pinned dependency mismatch: {name}={versions[name]}")
    if pilot.torch.version.cuda is not None:
        raise pilot.PilotStop("CPU-only Torch required")
    from scripts.ppo_pilot_support import CASES, source_hashes

    core_hashes = source_hashes()  # EXACT old GuardedWorker contract, no added scripts.
    dataset = bc.dataset_evidence(dataset_path)
    arrays = bc.load_dataset(dataset["path"])
    _, actions, _, indices = arrays
    if (len(actions) != 42 or len(pilot.np.unique(indices["trajectory_index"])) != 14
            or set(indices["case_index"]) != set(range(9))
            or any(pilot.np.count_nonzero(indices["trajectory_index"] == t) != 3
                   for t in pilot.np.unique(indices["trajectory_index"]))):
        raise pilot.PilotStop("Expected the frozen 42-row, 14-trajectory, nine-cell BC dataset")
    bc_manifest = bc.read_json(bc_path.parent / "manifest.json")
    integration = dict(bc_manifest["frozen"]["source_hashes"])
    for name in ("scripts/finetune_profile_ppo.py", "tests/test_profile_finetune.py",
                 "scripts/train_profile_bc.py", "tests/test_profile_bc.py",
                 "scripts/build_profile_demos.py", "scripts/probe_profile_policy.py"):
        integration[name] = pilot.file_hash(ROOT / name)
    files = [config_path, bc_path, *(bc_path.parent / n for n in ("manifest.json", "bc.json", "report.json")),
             Path(dataset["path"]), *(Path(dataset["path"]).parent / n for n in dataset["evidence_hashes"])]
    upstream = bc.read_json(Path(dataset["path"]).parent / "manifest.json")["frozen"]["evidence_hashes"]
    files.extend(Path(n) if Path(n).is_absolute() else ROOT / n for n in upstream)
    initial = Path(bc_manifest["frozen"]["initial"]["path"])
    files.extend((initial, initial.with_suffix(".json"), initial.parent / "manifest.json"))
    file_hashes = {str(p.resolve()): pilot.file_hash(p) for p in files}
    audit_path = ROOT / "outputs/stage6b-ppo-mask-audit/report.json"
    pilot.validate_audit(pilot.read_json(audit_path), core_hashes, [c.name for c in CASES])
    file_hashes[str(audit_path)] = pilot.file_hash(audit_path)
    frozen = {"config": config, "experiment": dict(EXPERIMENT), "core_hashes": core_hashes,
              "integration_hashes": integration, "file_hashes": file_hashes,
              "dataset": dataset, "dependencies": versions, "python": sys.version}
    output.mkdir(exist_ok=False)
    env = sampler = ledger = None
    status, error, degradation = "FAILED_CLOSED", None, None
    handlers = {}
    transfer = None
    try:
        pilot.atomic_json(output / "manifest.json", {
            "kind": "PROFILE_BC_INITIALIZED_MASKABLE_PPO", "observation_schema": 2,
            "planned_decisions": 256, "authorized_max_decisions": 1024,
            "authorization": {"planned_decisions": 256, "max_decisions_one_run": 1024},
            "frozen": frozen, "bc_warmstart": {"path": str(bc_path.resolve()),
                                               "sha256": file_hashes[str(bc_path.resolve())]},
            "checkpoint_policy": "updated 128/256; ledger.latest_checkpoint is authoritative",
            "safety_limits": pilot.SAFETY_LIMITS, "reward_unchanged": True,
            "observation_reward_normalization": False, "discount_contract": "ordinary_per_action",
            "native_state_replay": False, "convergence_claim": False}, exclusive=True)
        manifest_hash = pilot.file_hash(output / "manifest.json")
        ledger = PlannedLedger(output / "ledger.json")
        session = output / "session-000"
        session.mkdir()
        sampler = pilot.ResourceSampler(session, ledger, config, run_output=output)

        def interrupted(signum, frame):
            raise pilot.ExternalInterruption(f"External interruption signal {signum}")

        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, interrupted)
        sampler.start()

        def check_freeze():
            bc.verify_source_hashes(integration)
            if (source_hashes() != core_hashes or EXPERIMENT != frozen["experiment"]
                    or pilot.file_hash(output / "manifest.json") != manifest_hash
                    or any(pilot.file_hash(Path(n)) != h for n, h in file_hashes.items())
                    or any(metadata.version(n) != v for n, v in versions.items())):
                raise pilot.PilotStop("Frozen code/data/checkpoint/config/dependencies changed")
            sampler.check()

        check_freeze()
        env = pilot.BudgetSubprocVecEnv([partial(pilot.make_worker, rank, str(session / f"worker-{rank}"),
                                                config["seed"], core_hashes) for rank in range(4)], ledger, sampler)
        model = new_model(env, config)
        transfer = bc.initialize_from_bc(model, bc_path, dataset_path)
        if not isinstance(model.policy.optimizer, pilot.torch.optim.Adam):
            raise pilot.PilotStop("Expected a fresh default Adam optimizer")
        baseline = anchor_nll(model, *arrays[:3])
        floor = bc.empirical_entropy_floor(*arrays[:3])
        model.bc_metadata = {"status": bc.BC_STATUS, "bc_model_sha256": transfer["bc_model_sha256"],
                             "dataset_sha256": dataset["sha256"],
                             "initial_sha256": bc_manifest["frozen"]["initial"]["sha256"]}
        transfer.update(rows=len(actions), baseline_anchor_nll=baseline, empirical_floor=floor,
                        ppo_num_timesteps=model.num_timesteps, ppo_updates=model._n_updates,
                        native_decisions_before_transfer=ledger.consumed,
                        optimizer="fresh default Adam; no BC optimizer state")
        pilot.atomic_json(output / "evidence.json", transfer, exclusive=True)
        check_freeze()

        def after_update(model, metrics, evidence):
            commit_update(output, model, ledger, sampler, manifest_hash, metrics, evidence,
                          arrays, baseline, check_freeze)

        model.pilot_after_update = after_update
        # One learner, one env lifetime, exactly two rollouts unless a stop occurs.
        model.learn(total_timesteps=256, reset_num_timesteps=False,
                    callback=pilot.PilotCallback(ledger, sampler, check_freeze))
        check_freeze()
        if ledger.consumed != 256 or model.num_timesteps != 256:
            raise pilot.PilotStop("Preregistered decision count mismatch")
        status = "PLANNED_LIMIT_REACHED"
    except DegradationStop as failure:
        status, degradation = "STOP_DEGRADATION", str(failure)
        pilot.atomic_json(output / "degradation_stop.json", {"status": status, "reason": degradation,
                          "numerical_corruption": False, "retry": False}, exclusive=True)
    except (pilot.ExternalInterruption, KeyboardInterrupt) as failure:
        status, error = "INTERRUPTED", str(failure)
    except BaseException as failure:
        error = f"{type(failure).__name__}: {failure}"
        pilot.latch_safety_stop(output, error, sampler.snapshot() if sampler else None)
    finally:
        try:
            for resource in (env, sampler):
                if resource is not None:
                    try:
                        resource.close()
                    except BaseException as failure:
                        status, error = "FAILED_CLOSED", f"Cleanup failed: {failure}"
            if sampler and sampler.failure:
                status, error = "FAILED_CLOSED", sampler.failure
            telemetry = pilot.telemetry_summary(output)
            if ledger:
                pilot.reconcile_completed_decisions(ledger, telemetry)
            resources = sampler.snapshot() if sampler else None
            if status == "FAILED_CLOSED":
                pilot.latch_safety_stop(output, error or "Finalization failed", resources)
            pilot.atomic_json(output / "report.json", {
                "status": status, "error": error, "degradation_reason": degradation,
                "planned_decisions": 256, "authorized_max_decisions": 1024,
                "ledger": ledger.state if ledger else None, "resources": resources,
                "telemetry": telemetry, "bc_warmstart": transfer,
                "latest_checkpoint": ledger.state["latest_checkpoint"] if ledger else None,
                "resume_permitted": False, "retry": False, "extra_native_evaluation_decisions": 0,
                "budget_semantics": "Every dispatch, including uncertain interrupted batches, remains spent",
                "interpretation": "In-sample anchor and native training telemetry only; later evaluation required"})
        except BaseException as failure:
            pilot.latch_safety_stop(output, f"Finalization failed: {failure}", sampler.snapshot() if sampler else None)
            raise
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    return 0 if status in ("PLANNED_LIMIT_REACHED", "STOP_DEGRADATION") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (pilot.PilotStop, OSError, ValueError, KeyError) as failure:
        print(f"Profile PPO refused: {failure}", file=sys.stderr)
        raise SystemExit(1)
