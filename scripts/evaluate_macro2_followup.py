#!/usr/bin/env python3
"""Frozen-mean CPU policy validation only; no fitting, heldout selection or retries.

The launcher hashes checkpoint bytes but never deserializes them. Only a proved,
limited evaluation worker may import Torch and load the exact CPU checkpoint.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
sys.dont_write_bytecode = True
from scripts import followup_budget as account
from scripts import run_macro2_followup as native
from scripts import train_macro2_followup as training
from scripts.audit_macro2_active_v2 import git_sources

RUNTIME = training.RUNTIME
GUIDE_KEYS = ("guide", "guide_files", "guide_sha256", "guide_producer_git")
POLICY_FILES = ("policy.pt", "request.json", "supervisor.json", "result.json",
                "source_snapshot.json", "input_manifest.json")
MODEL_SCOPE = ("Frozen CPU 64x64 BC mean policy: learned offsets for all 25 motor hinges; "
    "shared nonlearning guide clock, deterministic hand events and actual-native-pose support feedforward; "
    "no Cartesian/seam target correction, root action, state adoption or training. "
    "Validation attempt only, not heldout generalization or frozen family selection")


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    operation = command.add_mutually_exclusive_group(required=True)
    operation.add_argument("--status", action="store_true")
    operation.add_argument("--policy", type=Path)
    operation.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    command.add_argument("--guide", type=Path)
    command.add_argument("--profile", default="train_baseline")
    command.add_argument("--world", default="train_nominal")
    command.add_argument("--dt", type=float, choices=(.001, .002), default=.002)
    command.add_argument("--seed", type=int, choices=(101, 202, 303), default=101)
    command.add_argument("--stage", choices=("validation",), default="validation")
    return command


def archived_sources(producer, sources):
    if (not isinstance(producer, str) or len(producer) != 40
            or any(c not in "0123456789abcdef" for c in producer)
            or not isinstance(sources, dict) or not sources or git_sources(producer) != sources):
        raise ValueError("Producer/source inventory differs from archived Git")


def policy_binding(path, *, archived_git=True):
    """Read only final training JSON and hashes, never Torch checkpoint metadata."""
    from boulder_v1 import motor_followup_learning as learning
    path = Path(path).absolute()
    directory = path.parent
    if path != path.resolve() or path.name != "policy.pt" or directory.parent != account.RUNS:
        raise ValueError("Require canonical successful fresh training job/policy.pt, not a partial checkpoint")
    if any((directory / n).is_symlink() or not (directory / n).is_file() for n in POLICY_FILES):
        raise ValueError("Final policy requires all canonical training evidence files")
    files = {n: account.base.sha(directory / n) for n in POLICY_FILES}
    job, receipt, result, snapshot, manifest = [json.loads((directory / n).read_text()) for n in
        ("request.json", "supervisor.json", "result.json", "source_snapshot.json", "input_manifest.json")]
    account.WorkerBudget.verify_request(job, receipt)
    config, details = job["config"], receipt.get("details", {})
    quota, cap, envs = training.resources(config)
    if (job.get("id") != directory.name or job.get("output") != str(directory)
            or job.get("kind") != "training" or job.get("pool") != "training"
            or job.get("quota") != quota or job.get("runtime_cap_s") != cap or job.get("envs") != envs
            or job.get("authorization_sha256") != account.base.sha(account.AUTH)
            or job.get("proposal_sha256") != account.PROPOSAL_SHA256
            or receipt.get("state") != "succeeded" or receipt.get("actual_complete") is not True
            or details.get("returncode") != 0 or details.get("hard_limit") or details.get("reason")
            or receipt.get("watchdog_stop") or receipt.get("hard_limit")
            or any(details.get("files", {}).get(n) != files[n] for n in ("result.json", "policy.pt"))):
        raise ValueError("Policy is not bound to successful final training authority/receipt")
    if (snapshot != training.snapshot(job) or manifest != training.input_manifest(config)
            or files["input_manifest.json"] != config.get("input_manifest_sha256")
            or training.manifest_sha(manifest) != config["input_manifest_sha256"]
            or result.get("input_manifest_sha256") != config["input_manifest_sha256"]):
        raise ValueError("Training request/input manifest/source snapshot hash mismatch")
    if archived_git:
        archived_sources(job.get("producer_git"), job.get("sources"))
    for counts in (result.get("actual_resources"), receipt.get("actual"), receipt.get("charged_counts")):
        account.valid_counts(counts, quota)
    if (any(result.get(k) is not True for k in ("complete", "training", "sources_unchanged"))
            or any(result.get(k) is not False for k in ("native_qualified", "physical_success", "phys_success"))
            or result.get("native_steps") != 0 or result.get("error") or result.get("problems")
            or result.get("kind") != "training" or result.get("algorithm") != "bc"
            or result.get("producer_git") != job["producer_git"] or result.get("checkpoint") != str(path)
            or result.get("policy_sha256") != files["policy.pt"]
            or type(result.get("optimizer_updates")) is not int or result["optimizer_updates"] != config["updates"]
            or result.get("actual_resources") != quota or receipt.get("actual") != quota
            or receipt.get("charged_counts") != quota):
        raise ValueError("Incomplete/failed training or optimizer/checkpoint mismatch; BC is not native qualification")
    metadata = result["metadata"]
    if (metadata.get("training") != "causal_route_BC" or metadata.get("complete", True) is not True
            or metadata.get("native_qualified", False) is not False
            or metadata.get("physical_generalization_verified") is not False
            or type(metadata.get("optimizer_updates")) is not int or metadata["optimizer_updates"] != config["updates"]
            or metadata.get("seed") != config["seed"]
            or metadata.get("producer_git") != job["producer_git"] or metadata.get("sources") != job["sources"]
            or metadata.get("proposal_sha256") != account.PROPOSAL_SHA256
            or metadata.get("decoder") != learning.DECODER or config.get("decoder") != learning.DECODER
            or config.get("protocol_sha256") != training.PROTOCOL_SHA256
            or config.get("split_manifest") != training.split_manifest()
            or metadata.get("split_manifest") != config.get("split_manifest")
            or metadata.get("whole_route_gate") != config.get("whole_route_gate")):
        raise ValueError("Final BC metadata differs from its training request")
    learning._action_abi(metadata["action_abi"])
    learning.Normalizer(**metadata["normalization"])
    if metadata.get("observation_abi") != {k: list(s) for k, s in learning.OBSERVATION_SHAPES.items()}:
        raise ValueError("Policy observation ABI mismatch")
    expected = [dict(directory=p, files=config["dataset_files"][p],
                     physical_traincase=config["physical_traincases"][p]) for p in config["dataset"]]
    dataset = metadata.get("dataset", [])
    if len(dataset) != len(expected) or not expected:
        raise ValueError("Checkpoint dataset manifest mismatch")
    guide, shared = None, None
    for entry, actual in zip(expected + [config["whole_route_gate"]], dataset + [config["whole_route_gate"]]):
        if any(actual.get(k) != v for k, v in entry.items()):
            raise ValueError("Checkpoint dataset/gate manifest mismatch")
        source = Path(entry["directory"])
        if source != source.resolve() or source.parent != account.RUNS:
            raise ValueError("Require fresh canonical training dataset/gate")
        if not learning.REQUIRED_FILES <= set(entry["files"]):
            raise ValueError("Training dataset/gate requires complete evidence manifest")
        for name, digest in entry["files"].items():
            item = source / name
            if Path(name).name != name or item.is_symlink() or account.base.sha(item) != digest:
                raise ValueError("Training dataset/gate file hash mismatch")
        request = json.loads((source / "request.json").read_text())
        if (request.get("authorization_sha256") != job["authorization_sha256"]
                or request.get("proposal_sha256") != account.PROPOSAL_SHA256
                or request.get("pool") not in ("training", "diagnostic")
                or actual.get("producer_git", request.get("producer_git")) != request.get("producer_git")):
            raise ValueError("Training dataset/gate authority/producer mismatch")
        pinned = {k: request["config"][k] for k in GUIDE_KEYS}
        # Keep support loading/clock behavior, but NEVER the teacher's Cartesian action selection.
        support = {k: request["config"][k] for k in ("tempo", "support_feedback", "landing_load", "event_guidance")}
        if guide is not None and (pinned != guide or support != shared):
            raise ValueError("Training dataset/gate guide provenance or shared schedule differs")
        guide, shared = pinned, support
    if (shared["support_feedback"] is not True or shared["event_guidance"] is not False
            or guide != native.guide_binding(guide["guide"])):
        raise ValueError("Unsupported/changed training guide provenance")
    return dict(policy=str(path), policy_sha256=files["policy.pt"], training_job=job["id"],
        policy_producer_git=job["producer_git"], training_files=files,
        metadata_sha256=training.manifest_sha(metadata), action_abi=metadata["action_abi"],
        decoder=metadata["decoder"], guide_binding=guide, shared_guide=shared,
        training_native_qualified=False)


def resources(config):
    if (config.get("pool") != "evaluation" or config.get("evaluation_stage") != "validation"
            or config.get("mode") != "route" or config.get("episode_s") != 60.
            or type(config.get("decisions")) is not int or config["decisions"] != 3004
            or type(config.get("dt")) not in (float, int) or config["dt"] not in (.001, .002)
            or type(config.get("seed")) is not int or config["seed"] not in (101, 202, 303)
            or config.get("sample") is not False or config.get("heldout_claim") is not False
            or config.get("cartesian_feedback") is not False or config.get("support_feedback") is not True
            or config.get("event_guidance") is not False or config.get("source_clearance") != 0.
            or config.get("profile_cpu") is not False):
        raise ValueError("Require bounded frozen-mean validation evaluation envelope")
    quota = dict.fromkeys(account.COUNTERS, 0)
    quota.update(episodes=1, native_intervals=round(62. / config["dt"]), policy_decisions=3004, evaluation=1)
    return quota, 1800, 1


def configuration(args, *, archived_git=True):
    from boulder_v1 import motor_followup_learning as learning
    if args.stage != "validation":
        raise ValueError("Only validation enabled before a frozen family/bank manifest")
    manifest = training.split_manifest()
    if (not args.profile.startswith("train_") or args.profile not in manifest["profiles"]
            or not args.world.startswith("train_") or args.world not in manifest["worlds"]):
        raise ValueError("Validation stage currently permits declared training physical cases only; known/heldout bank is separate")
    case = dict(profile=args.profile, world=args.world, seed=args.seed,
        profile_physical=manifest["profiles"][args.profile]["physical"],
        world_physical=manifest["worlds"][args.world]["physical"])
    learning.validate_fit_cases([case], manifest)  # Also reject physical aliases of heldouts.
    proof = policy_binding(args.policy, archived_git=archived_git)
    if args.guide is not None and native.guide_binding(args.guide) != proof["guide_binding"]:
        raise ValueError("Evaluation guide differs from checkpoint dataset/gate guide provenance")
    protocol = json.loads(training.PROTOCOL.read_text())
    config = dict(pool="evaluation", evaluation_stage="validation", mode="route", episode_s=60.,
        decisions=3004, dt=args.dt, seed=args.seed, profile=args.profile, world=args.world,
        profile_scales=native.profile_scales(args.profile, protocol), world_config=case["world_physical"],
        sample=False, heldout_claim=False, frozen_family_selection=False, cartesian_feedback=False,
        source_clearance=0., profile_cpu=False, policy_proof=proof, **proof["guide_binding"], **proof["shared_guide"])
    resources(config)
    config["input_manifest_sha256"] = training.manifest_sha(training.input_manifest(config))
    return config


def verify_inputs(job, *, archived_git=True):
    native.verify_inputs(job)  # Exact native producer/sources/guide_files snapshot shape.
    config, directory = job["config"], Path(job["output"])
    manifest = training.input_manifest(config)
    if (training.manifest_sha(manifest) != config["input_manifest_sha256"]
            or account.base.sha(directory / "input_manifest.json") != config["input_manifest_sha256"]
            or json.loads((directory / "input_manifest.json").read_text()) != manifest):
        raise ValueError("Evaluation input manifest hash mismatch")
    proof = config["policy_proof"]
    # Rebuild physical configuration as well: a rehashed request cannot select another bank.
    args = argparse.Namespace(policy=Path(proof["policy"]), guide=Path(config["guide"]), stage=config["evaluation_stage"],
        profile=config["profile"], world=config["world"], seed=config["seed"], dt=config["dt"])
    expected = configuration(args, archived_git=archived_git)
    if expected["policy_proof"] != proof:
        raise ValueError("Pinned policy/training evidence changed")
    if expected != config:
        raise ValueError("Evaluation configuration differs from declared validation contract")
    if archived_git:
        archived_sources(job.get("producer_git"), job.get("sources"))


def learned_action(policy, guide, env):
    """Action-selection adapter only; observations/references/physics remain owner-owned."""
    import numpy as np
    from boulder_v1.motor_followup_learning import decode_request, guide_context
    abi = dict(joint_names=list(env._names), qpos_indices=env._qi.tolist(), qvel_indices=env._vi.tolist(),
               actor_size=25, native_size=26)
    if policy.action_abi != abi:
        raise ValueError("Checkpoint/native owner action ABI mismatch")
    guide.scope = MODEL_SCOPE
    if guide._source_offset is None:
        guide._source_offset = np.asarray(env.reference.qpos)[env._qi].copy() - guide.positions[0]
        guide._owner, guide._source_reference = env, env.reference
    elif guide._owner is not env or guide._source_reference is not env.reference:
        raise ValueError("Learned evaluation cannot rebind/reset its admitted source")
    obs = env._last_observation
    context = guide_context(env, guide)
    request, _, _, _ = policy.request(obs, sample=False)
    return decode_request(obs, request, **context, dt=env.spec.timestep_s, steps=env.spec.frame_skip)


def evaluate_probe(job, budget):
    # No actor import/load before both the live worker proof and all frozen inputs.
    if (not isinstance(budget, account.WorkerBudget) or budget.job != job or budget._finished
            or account._WORKER_LIMITS is None or account._WORKER_LIMITS[0] != job["id"]
            or budget.supervisor.rules.get("unit_test_only")
            or job.get("authorization_sha256") != account.base.sha(account.AUTH)
            or job.get("proposal_sha256") != account.PROPOSAL_SHA256):
        raise ValueError("Require proved limited real evaluation WorkerBudget before model import")
    live = budget.supervisor.get(job["id"])
    account.WorkerBudget.verify_request(job, live)
    if live.get("state") != "running" or live.get("actual_complete") or not live.get("worker_budget_claimed"):
        raise ValueError("Evaluation reservation is not live/worker-bound")
    quota, cap, envs = resources(job["config"])
    if (job.get("kind") != "evaluation" or job.get("pool") != "evaluation"
            or job.get("quota") != quota or job.get("runtime_cap_s") != cap or job.get("envs") != envs):
        raise ValueError("Evaluation request resource mismatch")
    # The launcher checked archived Git before admission/launch. Recheck every
    # pinned byte here, without spawning unsupervised Git children in a worker.
    verify_inputs(job, archived_git=False)
    import torch
    account.configure_torch(torch)
    from boulder_v1 import motor_followup_learning as learning
    from boulder_v1.motor_teacher import CommandGuide
    from unittest.mock import patch
    proof = job["config"]["policy_proof"]
    policy, metadata = learning.load(proof["policy"], proof["policy_sha256"])  # CPU weights_only=True.
    if training.manifest_sha(metadata) != proof["metadata_sha256"] or policy.action_abi != proof["action_abi"]:
        raise ValueError("Loaded policy metadata differs from hash-bound training result")
    policy.requires_grad_(False)
    with patch.object(CommandGuide, "action", lambda guide, env: learned_action(policy, guide, env)):
        result = native.probe(job, budget)
    result.update(scope=MODEL_SCOPE, model_scope=MODEL_SCOPE, guide_scope=MODEL_SCOPE,
        policy_sha256=proof["policy_sha256"], policy=proof["policy"], policy_producer_git=proof["policy_producer_git"],
        training_job=proof["training_job"], training_files=proof["training_files"],
        request_decoder=proof["decoder"], policy_metadata_sha256=proof["metadata_sha256"],
        training_native_qualified=False, sample=False, training=False, native_state_adoption=False)
    return result


def worker(request):
    training.runtime_identity()
    started, cpu_started = time.perf_counter(), time.process_time()
    request = Path(request).absolute()
    if request.name != "request.json" or request != request.resolve() or request.parent.parent != account.RUNS:
        raise ValueError("Require canonical supervised evaluation request")
    job = json.loads(request.read_text())
    supervisor = account.Supervisor()
    budget = account.WorkerBudget(job, supervisor)
    result, failure = None, None
    try:
        quota, cap, envs = resources(job["config"])
        if (job.get("kind") != "evaluation" or job.get("pool") != "evaluation" or job.get("output") != str(request.parent)
                or job.get("quota") != quota or job.get("runtime_cap_s") != cap or job.get("envs") != envs):
            raise ValueError("Evaluation request differs from bounded envelope")
        verify_inputs(job, archived_git=False)
        with budget.native_guard():
            result = evaluate_probe(job, budget)
        account.valid_counts(budget.actual, quota)
        problems = list(result.get("problems", [])) + native.physical_problems(result, job["config"])
        if (budget.actual["episodes"] != 1 or budget.actual["evaluation"] != 1
                or budget.actual["native_intervals"] != result.get("native_steps")
                or budget.actual["policy_decisions"] != len(result.get("decisions", []))
                or budget.actual["teacher"] != 0 or budget.actual["optimizer_updates"] != 0):
            problems.append("actual counters differ from observed evaluation")
        result.update(problems=sorted(set(problems)), physical_success=not problems, complete=not problems,
            climb_success=not problems, native_qualified=not problems, hold_success=False, foot_success=False)
        verify_inputs(job, archived_git=False)
        result.update(sources_unchanged=True, producer_git=job["producer_git"], world=job["config"]["world"],
            world_variation_implemented=job["config"]["world"] != "train_nominal", evaluation_stage="validation",
            heldout_claim=False, frozen_family_selection=False, training=False,
            input_manifest_sha256=job["config"]["input_manifest_sha256"])
        json.dumps(result, allow_nan=False)
    except BaseException as exc:
        failure = dict(complete=False, physical_success=False, native_qualified=False, training=False,
            error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    try:
        budget.finish()
    except BaseException as exc:
        failure = dict(complete=False, physical_success=False, native_qualified=False, training=False,
            error=f"Counter finalization failed: {type(exc).__name__}: {exc}", prior_failure=failure, actual_complete=False)
    payload = failure if failure is not None else result
    payload.update(actual_resources=dict(budget.actual), worker_elapsed_wall_s=time.perf_counter() - started,
        worker_process_cpu_s=time.process_time() - cpu_started,
        runtime_scope="Worker entry to final receipt; supervisor separately charges process start through cleanup")
    account.base.write(request.parent / ("failure.json" if failure is not None else "result.json"), payload)
    return 0 if failure is None and result.get("complete") is True else 1


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    training.runtime_identity()
    if args.worker or args.status:
        if (args.guide is not None or args.profile != "train_baseline" or args.world != "train_nominal"
                or args.dt != .002 or args.seed != 101):
            command.error("Status/worker modes do not accept evaluation overrides")
        if args.worker:
            return worker(args.worker)
        print(json.dumps(account.Supervisor().status(), indent=2))
        return 0
    try:
        os.environ.update(account.THREAD_ENV)
        if "torch" in sys.modules:
            raise ValueError("Launcher must not preimport Torch")
        config = configuration(args)
        quota, cap, envs = resources(config)
        if len(os.listdir("/proc/self/task")) != 1:
            raise ValueError("Require dedicated single-thread launcher")
        producer, sources = native.source_identity("evaluation")
        archived_sources(producer, sources)
        if len(json.dumps(dict(config=config, sources=sources))) > account.RECEIPT_HEADROOM // 4 - 8192:
            raise ValueError("Pinned evaluation request exceeds receipt headroom")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        command.error(str(exc))
    supervisor = account.Supervisor()
    job = supervisor.reserve("evaluation", config, quota, cap, pool="evaluation", envs=envs,
        frozen_sources=sources, producer=producer)
    try:
        account.base.write(Path(job["output"]) / "source_snapshot.json", native.snapshot(job))
        account.base.write(Path(job["output"]) / "input_manifest.json", training.input_manifest(config))
        if native.source_identity("evaluation") != (producer, sources):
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
