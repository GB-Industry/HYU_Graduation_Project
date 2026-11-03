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
MODEL_SCOPE = ("Frozen CPU 64x64 BC/PPO mean policy with v3 decoder: actual designated-limb separation gates "
    "all 25 free-phase motor offsets through the C2 0.1..0.3 s authority ramp; "
    "source preparation, guide clock, actual-native-pose support feedforward and grip events remain nonlearning; "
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


def policy_binding(path, *, archived_git=True, expected_algorithm=None):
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
    algorithm = config.get("algorithm")
    if algorithm not in ("bc", "ppo") or expected_algorithm not in (None, algorithm):
        raise ValueError("Require a final BC/PPO checkpoint of the expected training algorithm")
    if config.get("decoder") != learning.DECODER:
        raise ValueError("Checkpoint decoder/source version incompatible with current v3; archived v2 is not v3")
    if algorithm == "ppo":
        from scripts import collect_macro2_followup as collector
        quota, cap, envs = collector.resources(config)
    else:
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
    actual = result["actual_resources"]
    if (any(result.get(k) is not True for k in ("complete", "training", "sources_unchanged"))
            or any(result.get(k) is not False for k in ("native_qualified", "physical_success", "phys_success"))
            or result.get("error") or result.get("problems")
            or result.get("kind") != "training" or result.get("algorithm") != algorithm
            or result.get("producer_git") != job["producer_git"] or result.get("checkpoint") != str(path)
            or result.get("policy_sha256") != files["policy.pt"]
            or type(result.get("optimizer_updates")) is not int or result["optimizer_updates"] != actual["optimizer_updates"]
            or actual != receipt["actual"] or actual != receipt["charged_counts"]
            or result.get("native_steps") != actual["native_intervals"]):
        raise ValueError("Incomplete/failed training or optimizer/checkpoint mismatch; training is not native qualification")
    if algorithm == "bc" and (actual != quota or result.get("native_steps") != 0):
        raise ValueError("BC requires all requested offline updates and zero native work")
    metadata = result["metadata"]
    if (metadata.get("training") != ("causal_route_BC" if algorithm == "bc" else "PPO_pilot_not_independent_qualification")
            or metadata.get("complete", True) is not True
            or metadata.get("native_qualified", False) is not False
            or metadata.get("physical_generalization_verified") is not False
            or type(metadata.get("optimizer_updates")) is not int or metadata["optimizer_updates"] != actual["optimizer_updates"]
            or metadata.get("seed") != config["seed"]
            or metadata.get("producer_git") != job["producer_git"] or metadata.get("sources") != job["sources"]
            or metadata.get("proposal_sha256") != account.PROPOSAL_SHA256
            or metadata.get("decoder") != learning.DECODER or config.get("decoder") != learning.DECODER
            or config.get("protocol_sha256") != training.PROTOCOL_SHA256
            or config.get("split_manifest") != training.split_manifest()):
        raise ValueError("Final training metadata differs from its request/current v3 decoder")
    learning._action_abi(metadata["action_abi"])
    learning.Normalizer(**metadata["normalization"])
    if metadata.get("observation_abi") != {k: list(s) for k, s in learning.OBSERVATION_SHAPES.items()}:
        raise ValueError("Policy observation ABI mismatch")
    expected = [dict(directory=p, files=config["dataset_files"][p],
                     physical_traincase=config["physical_traincases"][p]) for p in config["dataset"]]
    dataset = metadata.get("dataset", []) if algorithm == "bc" else expected
    if len(dataset) != len(expected) or not expected:
        raise ValueError("Checkpoint dataset manifest mismatch")
    guide, shared = None, None
    for entry, provenance in zip(expected + [config["whole_route_gate"]], dataset + [config["whole_route_gate"]]):
        if any(provenance.get(k) != v for k, v in entry.items()):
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
                or provenance.get("producer_git", request.get("producer_git")) != request.get("producer_git")):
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
    preflight = training.preflight(config, check_resources=False)
    data = learning.load_dataset(config)
    if (config.get("preflight") != preflight or metadata["action_abi"] != data["action_abi"]
            or metadata["normalization"] != learning.Normalizer.fit(data["x"]).metadata()):
        raise ValueError("Checkpoint ABI/frozen teacher-only normalization/preflight mismatch")
    initial, outcomes = None, []
    if algorithm == "bc":
        if (metadata.get("split_manifest") != config["split_manifest"]
                or metadata.get("whole_route_gate") != config["whole_route_gate"]
                or metadata.get("source_prep_learning_claim") is not False
                or metadata.get("excluded_features") != ["previous_action"]
                or metadata.get("full_authority_imitation_rows") != preflight["imitation_rows"]
                or metadata.get("source_or_ramp_rows_excluded_from_imitation") != preflight["ignored_source_or_ramp_rows"]
                or metadata.get("partial_windows_excluded_from_imitation") != preflight["partial_windows"]
                or metadata.get("partial_windows_retained_for_returns") is not True):
            raise ValueError("BC full-authority/full-window supervision metadata mismatch")
    else:
        initial = config["initial_policy_proof"]
        if initial is not None and policy_binding(initial["policy"], archived_git=archived_git, expected_algorithm="bc") != initial:
            raise ValueError("PPO initial BC checkpoint proof changed")
        expected_config = collector.configuration(argparse.Namespace(dataset=[Path(p) for p in config["dataset"]],
            gate=Path(config["whole_route_gate"]["directory"]), seed=config["seed"], episodes=config["episodes"],
            runtime_cap_s=config["runtime_cap_s"], initial_policy=None if initial is None else Path(initial["policy"])),
            archived_git=archived_git)
        if config != expected_config:
            raise ValueError("PPO request differs from exact collector protocol/resource configuration")
        files.update(ppo_evidence(directory, config, result, receipt, metadata, actual))
        outcomes = metadata["training_episode_outcomes"]
    return dict(policy=str(path), policy_sha256=files["policy.pt"], training_job=job["id"],
        policy_producer_git=job["producer_git"], training_files=files,
        metadata_sha256=training.manifest_sha(metadata), action_abi=metadata["action_abi"],
        decoder=metadata["decoder"], guide_binding=guide, shared_guide=shared,
        algorithm=algorithm, policy_source="teacher_bc" if algorithm == "bc" else "scratch" if initial is None else "initial_bc",
        initial_policy_proof=initial, training_episode_outcomes=outcomes,
        training_resources=dict(quota=quota, actual=actual, runtime_cap_s=cap, envs=envs), training_native_qualified=False)


def ppo_evidence(directory, config, result, receipt, metadata, actual):
    """Pure sealed training-history validation, never frozen-policy qualification."""
    import numpy as np
    from boulder_v1 import motor_followup_learning as learning
    episodes, cases = result.get("episodes"), config["collection_cases"]
    n = config["episodes"]
    if (not isinstance(episodes, list) or len(episodes) != n or len(cases) != n
            or actual["episodes"] != n or actual["teacher"] or actual["evaluation"]
            or not actual["native_intervals"] or not actual["policy_decisions"] or not actual["optimizer_updates"]
            or result.get("scheduled_episodes") != n or result.get("actual_episode_starts") != n
            or result.get("unstarted_reserved_starts") != 0
            or type(result.get("optimizer_calls_completed")) is not int
            or result["optimizer_calls_completed"] != actual["optimizer_updates"]
            or metadata.get("input_manifest_sha256") != config["input_manifest_sha256"]
            or metadata.get("initial_policy_proof") != config["initial_policy_proof"]
            or metadata.get("collection_cases") != cases or metadata.get("source_prep_learning_claim") is not False
            or metadata.get("native_qualified") is not False
            or not native.finite(result.get("checkpoint_output_change_rms")) or result["checkpoint_output_change_rms"] < 0):
        raise ValueError("PPO final metadata/episode/actual optimizer completion mismatch")
    learning.validate_fit_cases(cases, config["split_manifest"])
    names = ["numerical_history.json"] + [name for i in range(n) for name in
        (f"episode-{i:03d}-summary.json", f"episode-{i:03d}-replay.npz")]
    files = {}
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("PPO requires canonical complete numerical/episode/replay evidence")
        digest = account.base.sha(path)
        if receipt["details"].get("files", {}).get(name) != digest:
            raise ValueError("PPO history/replay file not bound to final supervisor receipt")
        files[name] = digest
    history = json.loads((directory / "numerical_history.json").read_text())
    if (history.get("training") is not True or history.get("native_qualified") is not False
            or history.get("operational_abort") is not False or history.get("scheduled_episodes") != n
            or history.get("written_episode_summaries") != n or history.get("completed_episodes") != n
            or history.get("unstarted_scheduled_episodes") != 0 or history.get("actual_resources") != actual
            or history.get("optimizer_calls_completed") != actual["optimizer_updates"]
            or not isinstance(history.get("history"), list) or not history["history"]):
        raise ValueError("PPO numerical history is incomplete/aborted or differs from sealed counters")
    total_updates, total_rows, outcome_rows = 0, 0, 0
    for row in history["history"]:
        rows = learning._integer(row.get("transitions"), "PPO history rows", 1)
        total_rows += rows
        total_updates += learning._integer(row.get("optimizer_updates"), "PPO history optimizer calls", 1)
        outcome_rows += learning._integer(row.get("outcome_only_rows"), "PPO outcome rows")
        active = learning._integer(row.get("actor_active_rows"), "PPO active rows")
        if (active > rows or row["outcome_only_rows"] > rows or row.get("training") is not True
                or row.get("physical_success") is not False or row.get("native_qualified") is not False
                or type(row.get("nonterminal_boundary")) is not bool
                or row.get("logp_replay_tolerance") != learning.LOGP_REPLAY_TOLERANCE
                or not native.finite(row.get("old_logp_replay_max_error"))
                or not 0 <= row["old_logp_replay_max_error"] <= learning.LOGP_REPLAY_TOLERANCE
                or not native.finite(row.get("maximum_sampled_kl")) or row["maximum_sampled_kl"] < 0):
            raise ValueError("PPO numerical/replay diagnostics unavailable or invalid")
    totals = dict.fromkeys(account.COUNTERS, 0)
    outcomes = []
    retained, payoff_only = 0, 0
    for i, (summary, case) in enumerate(zip(episodes, cases)):
        saved = json.loads((directory / f"episode-{i:03d}-summary.json").read_text())
        counts = summary.get("actual_resources")
        account.valid_counts(counts, actual)
        if (summary != saved or summary.get("episode") != i or summary.get("physical_traincase") != case
                or any(summary.get(k) is not True for k in ("complete", "training", "source_admitted"))
                or summary.get("native_qualified") is not False or summary.get("source_prep_learning_claim") is not False
                or summary.get("operational_abort") or summary.get("error")
                or type(summary.get("native_outcome_success")) is not bool or counts["episodes"] != 1
                or counts["teacher"] or counts["evaluation"] or not counts["native_intervals"] or not counts["policy_decisions"]
                or any(summary.get(k) != counts["native_intervals"] for k in ("native_steps", "fatigue_updates", "recorder_steps"))
                or summary.get("transitions") != counts["policy_decisions"]
                or summary.get("retained_transitions") != summary["transitions"]
                or summary.get("replay_sha256") != files[f"episode-{i:03d}-replay.npz"]):
            raise ValueError("PPO episode summary/outcome/counters/replay mismatch")
        model = summary.get("physical_metrics", {}).get("model", {})
        abi = metadata["action_abi"]
        if (model.get("joint_names") != abi["joint_names"] or model.get("qpos_indices") != abi["qpos_indices"]
                or model.get("root_actuator_count") != 0 or model.get("timestep_s") != config["dt"]
                or summary.get("quality", {}).get("actuator_joints") != abi["joint_names"]):
            raise ValueError("PPO actual compiled motor ABI differs from checkpoint")
        with np.load(directory / f"episode-{i:03d}-replay.npz", allow_pickle=False) as archive:
            replay = {key: archive[key] for key in archive.files}
            m = counts["policy_decisions"]
            if (str(replay["format_version"]) != "motor_followup_ppo_replay_v3"
                    or not np.array_equal(replay["episode_id"], np.full(m, i))
                    or json.loads(str(replay["physical_traincase__json"])) != case
                    or not learning._flags(replay["retained"], m, "PPO retained rows").all()):
                raise ValueError("PPO replay version/case/episode/retention mismatch")
            elapsed = learning._real(replay["elapsed_s"], (m,), "PPO actual durations")
            learning.full_window_mask(elapsed)
            times = learning._real(replay["preaction_time_s"], (m,), "PPO actual clocks")
            terminal = learning._flags(replay["terminated"], m, "PPO physical terminals")
            truncated = learning._flags(replay["truncated"], m, "PPO truncations")
            if (not terminal[-1] or terminal[:-1].any() or truncated.any() or np.any(times < 0)
                    or not np.allclose(times[1:], times[:-1] + elapsed[:-1], rtol=0., atol=1e-9)
                    or not np.allclose(elapsed / config["dt"], np.rint(elapsed / config["dt"]), rtol=0., atol=1e-8)):
                raise ValueError("PPO replay actual terminal/native clock continuity invalid")
            for prefix in ("obs__", "next__"):
                for key, shape in learning.OBSERVATION_SHAPES.items():
                    learning._real(replay[prefix + key], (m, *shape), "PPO observation " + key)
            requests = learning._real(replay["request"], (m, 25), "PPO bounded requests")
            actions = learning._real(replay["action"], (m, 26), "PPO native actions")
            latent = learning._real(replay["latent"], (m, 25), "PPO latents")
            issued = learning._real(replay["returned__issued_q_ref"], (m, 32), "PPO issued position")
            issued_rate = learning._real(replay["returned__issued_qd_ref"], (m, 31), "PPO issued velocity")
            for key in ("old_logp", "old_value", "reward", "authority"):
                learning._real(replay[key], (m,), "PPO " + key)
            authorities = np.asarray([learning.phase_authority({k: replay["obs__" + k][j] for k in learning.KEYS}) for j in range(m)])
            if (np.any(np.abs(requests) > 1.) or np.any(np.abs(actions) > 1.)
                    or not np.allclose(np.tanh(latent), requests, rtol=0., atol=2e-7)
                    or not np.allclose(replay["authority"], authorities, rtol=0., atol=1e-12)
                    or not np.array_equal(learning._flags(replay["actor_active"], m, "PPO actor activity"), authorities > 0.)
                    or not np.array_equal(replay["returned__requested_action"], actions)
                    or not np.allclose(replay["next__reference_position"], issued[:, abi["qpos_indices"]], rtol=0., atol=2e-7)
                    or not np.allclose(replay["next__reference_velocity"], issued_rate[:, abi["qvel_indices"]], rtol=0., atol=2e-7)):
                raise ValueError("PPO replay request/authority/action provenance mismatch")
        for key in totals:
            totals[key] += counts[key]
        retained += summary["retained_transitions"]
        payoff_only += learning._integer(summary.get("outcome_only_transitions"), "PPO payoff-only transitions")
        outcomes.append(dict(episode=i, native_outcome_success=summary["native_outcome_success"]))
    if (totals != actual or total_updates != actual["optimizer_updates"] or total_rows != retained
            or outcome_rows != payoff_only or metadata.get("training_episode_outcomes") != outcomes
            or result.get("training_episode_successes") != sum(row["native_outcome_success"] for row in outcomes)):
        raise ValueError("PPO training histories/outcomes do not sum to sealed actual counts")
    return files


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
        source_clearance=0., profile_cpu=False, policy_algorithm=proof["algorithm"], policy_source=proof["policy_source"],
        policy_proof=proof, **proof["guide_binding"], **proof["shared_guide"])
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
        policy_algorithm=proof["algorithm"], policy_source=proof["policy_source"],
        initial_policy_proof=proof["initial_policy_proof"], training_resources=proof["training_resources"],
        training_episode_outcomes=proof["training_episode_outcomes"], source_prep_learning_claim=False,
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
