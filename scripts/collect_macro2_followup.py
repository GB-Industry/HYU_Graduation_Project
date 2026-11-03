#!/usr/bin/env python3
"""Bounded CPU PPO pilot, BASE/nominal/2ms only. Real paths are NOT guarded-test coverage.

Main owns dispatch. No native/Torch import, checkpoint deserialization or policy
construction occurs in parent preflight. Physical failures are training outcomes,
not independent checkpoint qualification; operational failures stop the batch.
"""
import argparse
from contextlib import contextmanager
import hashlib
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
sys.dont_write_bytecode = True
from scripts import followup_budget as account
from scripts import train_macro2_followup as training

RUNTIME = training.RUNTIME
GUIDE_KEYS = ("guide", "guide_files", "guide_sha256", "guide_producer_git")
SHARED_KEYS = ("tempo", "support_feedback", "landing_load", "event_guidance")
TRACE_ROWS_PER_EPISODE = 4000


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    operation = command.add_mutually_exclusive_group(required=True)
    operation.add_argument("--status", action="store_true")
    operation.add_argument("--dataset", type=Path, nargs="+")
    operation.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    command.add_argument("--gate", type=Path)
    command.add_argument("--initial-policy", type=Path)
    command.add_argument("--seed", type=int, choices=(101, 202, 303))
    command.add_argument("--episodes", type=int, choices=range(1, 7), default=4)
    command.add_argument("--runtime-cap-s", type=int, choices=(3600, 7200), default=7200)
    return command


def resources(config):
    if (config.get("algorithm") != "ppo" or config.get("pool") != "training"
            or type(config.get("episodes")) is not int or not 1 <= config["episodes"] <= 6
            or type(config.get("seed")) is not int or config["seed"] not in (101, 202, 303)
            or type(config.get("runtime_cap_s")) is not int or config["runtime_cap_s"] not in (3600, 7200)
            or config.get("dt") != .002 or config.get("episode_s") != 60.
            or type(config.get("decisions")) is not int or config["decisions"] != 3004
            or type(config.get("rollout_rows")) is not int or config["rollout_rows"] != 128
            or config.get("profile") != "train_baseline" or config.get("world") != "train_nominal"):
        raise ValueError("Require a 1..6 episode CPU BASE/nominal/2ms PPO training pilot")
    n = config["episodes"]
    quota = dict.fromkeys(account.COUNTERS, 0)
    quota.update(episodes=n, native_intervals=n * 31000, policy_decisions=n * 3004, optimizer_updates=n * 200)
    return quota, config["runtime_cap_s"], 1


def guide_inputs(config):
    from scripts import run_macro2_followup as native
    guide, shared = None, None
    for directory in [*config["dataset"], config["whole_route_gate"]["directory"]]:
        source = json.loads((Path(directory) / "request.json").read_text())["config"]
        pinned = {k: source[k] for k in GUIDE_KEYS}
        settings = {k: source[k] for k in SHARED_KEYS}
        if guide is not None and (pinned != guide or settings != shared):
            raise ValueError("Teacher/gate nominal guide or shared support schedule differs")
        guide, shared = pinned, settings
    if (shared["support_feedback"] is not True or shared["event_guidance"] is not False
            or native.guide_binding(guide["guide"]) != guide):
        raise ValueError("Require exact pinned non-Cartesian nominal guide with shared support feedback")
    return dict(**guide, shared_guide=shared)


def policy_binding(path, config, *, archived_git=True):
    """Only final successful same-v3 BC; hash/JSON/source proof, never Torch."""
    from scripts import evaluate_macro2_followup as evaluation
    from boulder_v1 import motor_followup_learning as learning
    proof = evaluation.policy_binding(path, archived_git=archived_git, expected_algorithm="bc")
    if (proof["decoder"] != learning.DECODER or proof["guide_binding"] != {k: config[k] for k in GUIDE_KEYS}
            or proof["shared_guide"] != config["shared_guide"]):
        raise ValueError("Initial BC decoder/guide differs from this pilot")
    source = json.loads((Path(proof["policy"]).parent / "result.json").read_text())["metadata"]
    data = learning.load_dataset(config)
    expected = learning.Normalizer.fit(data["x"]).metadata()
    if source["normalization"] != expected:
        raise ValueError("Initial BC frozen normalization differs from the selected training-only teachers")
    return proof


def configuration(args, *, archived_git=True):
    from boulder_v1 import motor_followup_learning as learning
    config = dict(algorithm="ppo", pool="training", seed=args.seed, episodes=args.episodes,
        runtime_cap_s=args.runtime_cap_s, dt=.002, episode_s=60., decisions=3004, rollout_rows=128,
        profile="train_baseline", world="train_nominal", decoder=learning.DECODER.copy(),
        protocol_sha256=training.PROTOCOL_SHA256, heldout_claim=False, source_prep_learning_claim=False)
    resources(config)
    if not args.dataset or args.gate is None:
        raise ValueError("Require --dataset and --gate with explicit --seed")
    config.update(training.dataset_inputs(args.dataset, args.gate))
    config["preflight"] = training.preflight(config, check_resources=False)
    gate = config["whole_route_gate"]
    request = json.loads((Path(gate["directory"]) / "request.json").read_text())["config"]
    if any(request.get(k) != config[k] for k in ("profile", "world", "dt")):
        raise ValueError("Initial PPO collection is qualified BASE/nominal/2ms gate only; morphology gate is separate")
    config.update(guide_inputs(config))
    case = gate["physical_traincase"]
    config["world_config"] = case["world_physical"]
    config["collection_cases"] = [dict(case, seed=args.seed + i) for i in range(args.episodes)]
    learning.validate_fit_cases(config["collection_cases"], config["split_manifest"])
    config["initial_policy_proof"] = None if args.initial_policy is None else policy_binding(args.initial_policy, config, archived_git=archived_git)
    config["input_manifest_sha256"] = training.manifest_sha(training.input_manifest(config))
    return config


def verify_inputs(job, *, archived_git=True):
    training.verify_inputs(job)
    config = job["config"]
    expected = configuration(argparse.Namespace(dataset=[Path(p) for p in config["dataset"]],
        gate=Path(config["whole_route_gate"]["directory"]), seed=config["seed"], episodes=config["episodes"],
        runtime_cap_s=config["runtime_cap_s"], initial_policy=None if config["initial_policy_proof"] is None
        else Path(config["initial_policy_proof"]["policy"])), archived_git=archived_git)
    if config != expected:
        raise ValueError("PPO physical cases/guide/policy/input manifest changed")


class LiteralTrace:
    """One append-only provisional memmap for all sources/episodes, <32 MiB.

    A marker is committed last. Uncommitted rows are not evidence. Duplicate
    clocks are retained, never overwritten; this is not a restart checkpoint.
    """
    def __init__(self, env, directory, episodes, file_limit):
        import numpy as np
        self.directory, self.count, self.limit = Path(directory), 0, episodes * TRACE_ROWS_PER_EPISODE
        self.fields = ("qpos", "qvel", "ctrl", "eq_active")
        self.widths = [len(getattr(env.data, k)) for k in self.fields]
        columns = 4 + sum(self.widths)
        if self.limit * columns * 8 + 4096 > min(file_limit, 32 * 1024 ** 2):
            raise ValueError("Literal trace exceeds the existing per-file envelope")
        xml = env.fixture_inputs["mjcf_xml"].encode()
        self.xml_sha = hashlib.sha256(xml).hexdigest()
        if self.xml_sha != env.fixture_inputs["model_xml_sha256"]:
            raise ValueError("Native model XML identity mismatch")
        with (self.directory / "model.xml").open("xb") as stream:
            stream.write(xml)
        path = self.directory / "partial_trajectory.npy"
        if path.exists():
            raise FileExistsError(path)
        self.frames = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(self.limit, columns))
        account.base.write(self.directory / "partial_record.json", dict(format_version="motor_followup_literal_trace_v3",
            complete=False, native_qualified=False,
            model_xml_sha256=self.xml_sha, maximum_rows=self.limit, dtype="float64",
            columns=["committed_row_marker", "episode_id", "native_time_s", "move_id", *self.fields],
            field_widths=[1, 1, 1, 1, *self.widths], interpolation=False, full_dynamics_checkpoint=False,
            scope="Append-only provisional literal observations; marker=index+1 committed last; unused rows zero"))

    def bind(self, env, recorder, episode):
        import numpy as np
        if hashlib.sha256(env.fixture_inputs["mjcf_xml"].encode()).hexdigest() != self.xml_sha:
            raise ValueError("BASE model changed between scheduled episodes")
        original = recorder.capture
        def capture():
            original()
            if self.count >= self.limit:
                raise RuntimeError("Provisional trace cap exhausted; no silent truncation")
            row = recorder.rows[-1]
            self.frames[self.count, 1:] = np.concatenate(([episode, row["time_s"], row["move_index"]],
                *(np.asarray(row[k], dtype=np.float64) for k in self.fields)))
            self.frames[self.count, 0] = self.count + 1
            self.count += 1
            if self.count % 32 == 1:
                self.flush()
        recorder.capture = capture

    def flush(self):
        self.frames.flush()


def make_episode(config, budget):
    """All native imports/construction are inside the proved worker, never parent."""
    import mujoco
    from unittest.mock import patch
    from boulder_v1 import motor_env as owner
    from boulder_v1.motor_cases import case_fixture
    from boulder_v1.motor_skill import MotorSkillSpec
    from boulder_v1.motor_teacher import CommandGuide
    from boulder_v1.schema import ClimberProfile
    from scripts.functional_climbing_support import SparseRecorder, value
    from scripts.validate_climbing_skills import _AuditSession
    from scripts.ppo_pilot_support import PilotEnv
    from scripts.evaluation_support import QualityMeter
    from scripts.run_macro2_followup import physical_problems
    guide = CommandGuide(config["guide"], expected_sha256=config["guide_sha256"], expected_bundle=config["guide_files"],
        cartesian_feedback=False, refine_hand=False, **config["shared_guide"])
    guide.source_clearance = 0.
    guide.scope = ("V3 all-25 joint offsets with actual-separation C2 authority; shared nominal guide clock/grip and "
                   "measured-profile support feedback; no teacher action/Jacobian, source-prep learning or native state adoption")
    with patch.object(owner, "make_natural_fixture", side_effect=lambda *a, **kw:
            case_fixture(config["profile"], config["world"], .002)):
        env = owner.MotorEnv(budget=budget, profile=ClimberProfile("baseline"),
            spec=MotorSkillSpec(timestep_s=.002, episode_s=60.), mode="route", interrupt_on_move=True,
            record_intervals=False, feedforward_provider=guide.feedforward)
    recorder, audit, meter = SparseRecorder(env, max_rows=TRACE_ROWS_PER_EPISODE), _AuditSession(env), QualityMeter(env)
    @contextmanager
    def observe_native():
        with PilotEnv._audit_native(audit), patch.object(mujoco, "mj_step", recorder.tap(mujoco.mj_step)):
            yield
    return SimpleNamespace(env=env, guide=guide, recorder=recorder, audit=audit, meter=meter,
        native_context=observe_native, measure=lambda: PilotEnv._measure(audit), value=value, validate_success=physical_problems)


def policy_action(policy, guide, env, obs):
    import numpy as np
    from boulder_v1 import motor_followup_learning as learning
    abi = dict(joint_names=list(env._names), qpos_indices=env._qi.tolist(), qvel_indices=env._vi.tolist(), actor_size=25, native_size=26)
    if policy.action_abi != abi:
        raise ValueError("Policy/native model action ABI mismatch")
    if guide._source_offset is None:
        guide._source_offset = np.asarray(env.reference.qpos)[env._qi].copy() - guide.positions[0]
        guide._owner, guide._source_reference = env, env.reference
    elif guide._owner is not env or guide._source_reference is not env.reference:
        raise ValueError("Guide cannot reset/rebind an admitted episode")
    context = learning.guide_context(env, guide)
    request, latent, logp, value = policy.request(obs, sample=True)
    action = learning.decode_request(obs, request, **context, dt=.002, steps=env.spec.frame_skip)
    context["guide_time_s"] = guide.time(env, env.spec.policy_period_s)
    return action, request, latent, logp, value, context


def initialize_policy(job, budget, data):
    from boulder_v1 import motor_followup_learning as learning
    learning._approved_job(job, budget)
    import torch
    import numpy as np
    account.configure_torch(torch)
    torch.manual_seed(job["config"]["seed"])
    normalizer = learning.Normalizer.fit(data["x"])
    proof = job["config"]["initial_policy_proof"]
    if proof is None:
        policy = learning.create_policy(job, budget, normalizer, data["action_abi"])
    else:
        policy, metadata = learning.load(proof["policy"], proof["policy_sha256"])
        if (policy.action_abi != data["action_abi"] or metadata["normalization"] != normalizer.metadata()
                or training.manifest_sha(metadata) != proof["metadata_sha256"]):
            raise ValueError("Initial BC weights/normalization/action ABI differ from preflight")
    probe = np.asarray(data["x"][:128], dtype=np.float32)
    with torch.no_grad():
        initial = policy.distribution(torch.from_numpy(probe)).mean.tanh().numpy().copy()
    if not np.isfinite(initial).all():
        raise ValueError("Nonfinite initial policy")
    return policy, probe, initial


def finish_policy(job, budget, policy, probe, initial, summaries):
    import torch
    import numpy as np
    from boulder_v1 import motor_followup_learning as learning
    with torch.no_grad():
        x = torch.from_numpy(probe)
        prediction, values = policy.distribution(x).mean.tanh(), policy.value(x)
        if not torch.isfinite(prediction).all() or not torch.isfinite(values).all():
            raise ValueError("Nonfinite final actor/critic output")
    metadata = dict(seed=job["config"]["seed"], training="PPO_pilot_not_independent_qualification",
        producer_git=job["producer_git"], sources=job["sources"], proposal_sha256=account.PROPOSAL_SHA256,
        input_manifest_sha256=job["config"]["input_manifest_sha256"], initial_policy_proof=job["config"]["initial_policy_proof"],
        optimizer_updates=budget.actual["optimizer_updates"], collection_cases=job["config"]["collection_cases"],
        physical_generalization_verified=False, native_qualified=False, source_prep_learning_claim=False,
        training_episode_outcomes=[dict(episode=s["episode"], native_outcome_success=s["native_outcome_success"]) for s in summaries])
    path = Path(job["output"]) / "policy.pt"
    digest = learning.save(path, policy, metadata)
    restored, metadata = learning.load(path, digest)
    with torch.no_grad():
        if not torch.equal(prediction, restored.distribution(x).mean.tanh()) or not torch.equal(values, restored.value(x)):
            raise ValueError("PPO final checkpoint output roundtrip failed")
    return dict(checkpoint=str(path), policy_sha256=digest, metadata=metadata,
                checkpoint_output_change_scope="Deterministic request means on training teacher probe, not decoded/native performance",
                checkpoint_output_change_rms=float(np.sqrt(np.mean((prediction.numpy() - initial) ** 2))))


def save_replay(path, rows, *, episode, physical_traincase):
    import numpy as np
    from boulder_v1.motor_followup_learning import KEYS
    arrays = dict(format_version=np.asarray("motor_followup_ppo_replay_v3"),
        episode_id=np.full(len(rows), episode, dtype=np.int64),
        physical_traincase__json=np.asarray(json.dumps(physical_traincase, sort_keys=True, allow_nan=False)))
    if rows:
        arrays.update({prefix + k: np.asarray([r[side][k] for r in rows])
            for prefix, side in (("obs__", "before"), ("next__", "after")) for k in KEYS})
        for key in ("action", "request", "latent", "old_logp", "old_value", "reward", "elapsed_s", "terminated",
                    "truncated", "preaction_time_s", "move_id", "next_move_id", "authority", "retained"):
            arrays[key] = np.asarray([r[key] for r in rows])
        for key in ("requested_action", "issued_q_ref", "issued_qd_ref"):
            values = [r["info"].get(key) for r in rows]
            if all(v is not None for v in values) and len({np.asarray(v).shape for v in values}) == 1:
                arrays["returned__" + key] = np.asarray(values, dtype=float)
            else:
                arrays["returned__" + key + "__json"] = np.asarray([json.dumps(v, allow_nan=False) for v in values])
        for key in ("reward_measurement_valid", "cost_measurement_valid", "bootstrap", "physical_failure"):
            values = [r["info"].get(key) for r in rows]
            if all(type(v) is bool for v in values):
                arrays[key] = np.asarray(values, dtype=bool)
            else:
                arrays[key + "__json"] = np.asarray([json.dumps(v, allow_nan=False) for v in values])
        for key in ("reward_terms", "measured_costs", "error"):
            arrays[key + "__json"] = np.asarray([json.dumps(r["info"].get(key), allow_nan=False) for r in rows])
        arrays["reward_scope"] = np.asarray([r.get("reward_scope", "unadmitted returned transition; see episode error") for r in rows])
        arrays["actor_active"] = np.asarray([r["authority"] > 0. for r in rows])
        for key in ("guide_anchor", "profile_offset", "guide_time_s", "grip_request"):
            arrays[key] = np.asarray([r["context"][key] for r in rows])
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def run_collection(job, budget):
    """Scheduled episodes only; no autoreset or recovery from operational failures."""
    import numpy as np
    from boulder_v1 import motor_followup_learning as learning
    learning._approved_job(job, budget)
    config, directory = job["config"], Path(job["output"])
    data = learning.load_dataset(config)
    policy, probe, initial_prediction = initialize_policy(job, budget, data)
    learner = learning.PPOContinuation(policy, job, budget)
    trace, summaries, aborted = None, [], True
    try:
        for episode, case in enumerate(config["collection_cases"]):
            rows, component, error, final_info = [], None, None, {}
            before = dict(budget.actual)
            summary = dict(episode=episode, physical_traincase=case, training=True, native_qualified=False,
                native_outcome_success=False, complete=False, source_admitted=False, source_prep_learning_claim=False)
            try:
                component = make_episode(config, budget)
                env, guide, recorder = component.env, component.guide, component.recorder
                if trace is None:
                    trace = LiteralTrace(env, directory, config["episodes"], job["file_limit_bytes"])
                trace.bind(env, recorder, episode)
                recorder.capture()
                with component.native_context():
                    with component.meter.observe("source"):
                        obs, final_info = env.reset(seed=case["seed"])
                    if final_info.get("observation_valid") is not True or final_info.get("fatigue_accounting_valid") is not True:
                        raise ValueError("Source admission measurements unavailable")
                    summary["source_admitted"] = True
                    initial = component.measure()
                    for index in range(config["decisions"]):
                        if recorder.index != env._move_index:
                            recorder.boundary(env._move_index)
                        moving = None if env.goal is None else env.goal[0]
                        pretime, move = float(env.data.time), env._move_index
                        action, request, latent, logp, value, context = policy_action(policy, guide, env, obs)
                        with component.meter.observe("actions", moving_limb=moving):
                            next_obs, reward, terminal, truncated, final_info = env.step(action)
                        if env._move_index != move:
                            recorder.boundary(env._move_index)
                        row = dict(before={k: v.copy() for k, v in obs.items()}, after={k: v.copy() for k, v in next_obs.items()},
                            action=action.copy(), request=np.asarray(request).copy(), latent=np.asarray(latent).copy(),
                            old_logp=logp, old_value=value, reward=reward, elapsed_s=final_info.get("elapsed_s"),
                            terminated=terminal, truncated=truncated, preaction_time_s=pretime, move_id=move,
                            next_move_id=env._move_index, authority=learning.phase_authority(obs), retained=False,
                            info=component.value(final_info), context=context)
                        rows.append(row)  # Preserve a returned row even if it is unfit for learning.
                        if (not np.array_equal(final_info.get("requested_action"), action)
                                or not np.isclose(float(env.data.time) - pretime, final_info.get("elapsed_s"), rtol=0., atol=1e-9)
                                or np.asarray(final_info.get("issued_q_ref")).shape != (32,)
                                or np.asarray(final_info.get("issued_qd_ref")).shape != (31,)
                                or not np.isfinite(final_info["issued_q_ref"]).all()
                                or not np.isfinite(final_info["issued_qd_ref"]).all()
                                or not np.allclose(next_obs["reference_position"], np.asarray(final_info["issued_q_ref"])[env._qi], rtol=0., atol=2e-7)
                                or not np.allclose(next_obs["reference_velocity"], np.asarray(final_info["issued_qd_ref"])[env._vi], rtol=0., atol=2e-7)):
                            raise ValueError("Returned action/reference/actual-duration provenance mismatch")
                        scope = learning.transition_reward_scope(reward, row["elapsed_s"], terminal, truncated, final_info)
                        if truncated:
                            raise ValueError("Unexpected external truncation in the owned native pilot; batch stops")
                        learner.record(obs, latent, logp, value, reward, row["elapsed_s"], terminal, truncated, next_obs,
                            episode_id=episode, preaction_time_s=pretime, physical_traincase=case, info=final_info)
                        row.update(retained=True, **scope)
                        obs = next_obs
                        if len(learner.buffer) >= config["rollout_rows"] or terminal or truncated:
                            learner.flush()  # Includes every normal nonterminal short buffer boundary.
                        if terminal or truncated:
                            break
                    else:
                        raise RuntimeError("Decision bound without a returned physical terminal; batch stops, not autoreset")
                    final = component.measure()
                    summary.update(complete=True, mode="route", final_measurement=final,
                        actual_pelvis_rise_m=final["pelvis_world_m"][2] - initial["pelvis_world_m"][2],
                        native_outcome_success=final_info.get("climb_success") is True)
            except BaseException as exc:
                error = exc
                learner.discard_abort()
                summary["operational_abort"] = True
                summary["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                if component is not None:
                    component.recorder.capture()
                    summary.update(native_steps=component.audit._native_steps, fatigue_updates=component.audit._updates,
                        recorder_steps=component.recorder.step_calls, physical_metrics=component.recorder.physical_summary(),
                        quality=component.meter.summary(), events=component.value(getattr(component.env, "events", [])))
                if trace is not None:
                    trace.flush()
                summary.update(final_info=component.value(final_info) if component else final_info,
                    transitions=len(rows), retained_transitions=sum(r["retained"] for r in rows),
                    outcome_only_transitions=sum(r.get("outcome_only", False) for r in rows),
                    actual_resources={k: budget.actual[k] - before[k] for k in budget.actual})
                if error is None and (summary.get("native_steps") != summary["actual_resources"]["native_intervals"]
                        or summary.get("fatigue_updates") != summary.get("native_steps")
                        or summary.get("recorder_steps") != summary.get("native_steps")
                        or summary["actual_resources"]["episodes"] != 1):
                    error = RuntimeError("Native/fatigue/recorder/episode resource counts disagree")
                    summary.update(complete=False, operational_abort=True, error=str(error))
                    learner.discard_abort()
                if error is None and summary["native_outcome_success"]:
                    candidate = dict(summary, physical_success=True, complete=True, error=None)
                    problems = component.validate_success(candidate, dict(config, mode="route"))
                    if problems:
                        error = RuntimeError("Native success metrics incomplete: " + repr(problems))
                        summary.update(complete=False, operational_abort=True, error=str(error))
                        learner.discard_abort()
                replay = directory / f"episode-{episode:03d}-replay.npz"
                save_replay(replay, rows, episode=episode, physical_traincase=case)
                summary["replay_sha256"] = account.base.sha(replay)
                account.base.write(directory / f"episode-{episode:03d}-summary.json", summary)
                summaries.append(summary)
            if error is not None:
                raise error
            # Guide/recorder callbacks form cycles; release the old native owner
            # before constructing the next scheduled (single active) environment.
            component = env = guide = recorder = None
            gc.collect()
        checkpoint = finish_policy(job, budget, policy, probe, initial_prediction, summaries)
        aborted = False
        return dict(complete=True, training=True, kind="training", algorithm="ppo", physical_success=False,
            phys_success=False, native_qualified=False, native_steps=budget.actual["native_intervals"],
            optimizer_updates=budget.actual["optimizer_updates"], scheduled_episodes=config["episodes"],
            optimizer_calls_completed=learner.optimizer_calls_completed,
            actual_episode_starts=budget.actual["episodes"], episodes=summaries,
            training_episode_successes=sum(s["native_outcome_success"] for s in summaries),
            denominator_scope="All scheduled starts, including source failures/unstarted reservations; not independent evaluation",
            scope="Changing-policy CPU PPO pilot only; no frozen-checkpoint native qualification", **checkpoint)
    finally:
        if aborted:
            learner.discard_abort()
        if trace is not None:
            trace.flush()
        account.base.write(directory / "numerical_history.json", dict(training=True, native_qualified=False,
            operational_abort=aborted, scheduled_episodes=config["episodes"], written_episode_summaries=len(summaries),
            completed_episodes=sum(s["complete"] for s in summaries),
            unstarted_scheduled_episodes=config["episodes"] - budget.actual["episodes"], actual_resources=dict(budget.actual),
            optimizer_calls_completed=learner.optimizer_calls_completed, history=learner.history,
            optimizer_charge_scope="Cooperative charges; ledger failure can leave unknown exposure, never refunded here"))


def worker(request):
    training.runtime_identity()
    started = time.perf_counter()
    request = Path(request).absolute()
    if request != request.resolve() or request.name != "request.json" or request.parent.parent != account.RUNS:
        raise ValueError("Require canonical supervised PPO request")
    job = json.loads(request.read_text())
    supervisor = account.Supervisor()
    budget = account.WorkerBudget(job, supervisor)  # Irreversible limits before all native/actor imports.
    result, failure = None, None
    try:
        quota, cap, envs = resources(job["config"])
        if (job.get("kind") != "training" or job.get("pool") != "training" or job.get("quota") != quota
                or job.get("runtime_cap_s") != cap or job.get("envs") != envs or job.get("output") != str(request.parent)):
            raise ValueError("PPO reservation differs from bounded pilot")
        # Parent preflight proved archived Git; workers recheck bytes/provenance without helpers.
        verify_inputs(job, archived_git=False)
        with budget.native_guard():
            result = run_collection(job, budget)
        verify_inputs(job, archived_git=False)
        account.valid_counts(budget.actual, quota)
        if (result.get("complete") is not True or result.get("training") is not True
                or any(result.get(k) is not False for k in ("physical_success", "phys_success", "native_qualified"))
                or budget.actual["episodes"] != job["config"]["episodes"]
                or result.get("optimizer_updates") != budget.actual["optimizer_updates"]
                or result.get("optimizer_calls_completed") != budget.actual["optimizer_updates"]
                or result.get("native_steps") != budget.actual["native_intervals"]
                or result.get("actual_episode_starts") != budget.actual["episodes"]
                or len(result.get("episodes", [])) != job["config"]["episodes"]
                or any(s.get("complete") is not True for s in result.get("episodes", []))
                or result.get("checkpoint") != str(request.parent / "policy.pt")
                or account.base.sha(request.parent / "policy.pt") != result.get("policy_sha256")):
            raise ValueError("PPO completion/counter/checkpoint mismatch")
        result.update(producer_git=job["producer_git"], sources_unchanged=True,
                      input_manifest_sha256=job["config"]["input_manifest_sha256"])
        json.dumps(result, allow_nan=False)
    except BaseException as exc:
        failure = dict(complete=False, training=True, algorithm="ppo", physical_success=False, phys_success=False,
                       native_qualified=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(),
                       scheduled_episodes=job["config"].get("episodes"), actual_episode_starts=budget.actual["episodes"])
    try:
        budget.finish()
    except BaseException as exc:
        failure = dict(complete=False, training=True, physical_success=False, phys_success=False, native_qualified=False,
                       error=f"Counter finalization failed: {type(exc).__name__}: {exc}", prior_failure=failure, actual_complete=False)
    payload = result if failure is None else failure
    payload.update(actual_resources=dict(budget.actual), optimizer_updates=budget.actual["optimizer_updates"],
                   kind="training", algorithm="ppo", scheduled_episodes=job["config"]["episodes"],
                   actual_episode_starts=budget.actual["episodes"],
                   unstarted_reserved_starts=max(0, job["config"]["episodes"] - budget.actual["episodes"]),
                   worker_elapsed_wall_s=time.perf_counter() - started)
    account.base.write(request.parent / ("result.json" if failure is None else "failure.json"), payload)
    return 0 if failure is None else 1


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    training.runtime_identity()
    if args.status or args.worker:
        if args.gate is not None or args.initial_policy is not None or args.seed is not None or args.episodes != 4 or args.runtime_cap_s != 7200:
            command.error("Status/worker mode does not accept collection overrides")
        if args.worker:
            return worker(args.worker)
        print(json.dumps(account.Supervisor().status(), indent=2))
        return 0
    try:
        os.environ.update(account.THREAD_ENV)
        if "torch" in sys.modules:
            raise ValueError("No Torch preimport in the parent launcher")
        config = configuration(args)
        quota, cap, envs = resources(config)
        if len(os.listdir("/proc/self/task")) != 1:
            raise ValueError("Require dedicated single-thread launcher before admission")
        producer, sources = training.source_identity()
        if len(json.dumps(dict(config=config, sources=sources))) > account.RECEIPT_HEADROOM // 4 - 8192:
            raise ValueError("PPO pinned request exceeds receipt headroom")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        command.error(str(exc))
    supervisor = account.Supervisor()
    job = supervisor.reserve("training", config, quota, cap, pool="training", envs=envs, frozen_sources=sources, producer=producer)
    try:
        account.base.write(Path(job["output"]) / "source_snapshot.json", training.snapshot(job))
        account.base.write(Path(job["output"]) / "input_manifest.json", training.input_manifest(config))
        if training.source_identity() != (producer, sources):
            raise ValueError("PPO source/HEAD changed before launch")
        verify_inputs(job)
    except BaseException:
        supervisor.cancel(job["id"])
        raise
    result = supervisor.execute(job, [str(RUNTIME), "-B", str(Path(__file__).resolve()), "--worker", str(Path(job["output"]) / "request.json")])
    print(json.dumps({k: result[k] for k in ("id", "state", "output", "charged_runtime_s", "details")}, indent=2))
    return 0 if result["state"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
