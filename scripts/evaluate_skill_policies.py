#!/usr/bin/env python3
"""Frozen BC/PPO x stock/bounded x three cases: 12 deterministic native episodes.

Config cases have EvaluationCase's five fields plus reference_jobs={B: id, D: id}.
Only these six completed short-fixture references are required, not the full study.
The legacy scope='held_out' marker is not a held-out generalization claim.
Plan reads metadata/XML/hashes only; native execution needs --resume --authorize-native.
run_episode(job, activeoutput) consumes a frozen, write-ahead-dispatched job once.
No training, action remapping, rejection early stop, or native-state adoption.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, TimeoutError
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import time
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
ROOT = Path(__file__).resolve().parents[1]
from scripts import evaluate_generalization as old
from scripts import validate_climbing_skills as physical

SEED = 9701
LIMITS = dict(workers=1, max_wall_s=7200, max_episodes=12, max_rss_bytes=8 * 1024**3,
              episode_timeout_s=1800, publication_reserve_s=60)
ROUTES = {"B": [["LEFT_HAND", "left_reach_target"], ["RIGHT_FOOT", "right_foot_target"],
                ["RIGHT_HAND", "reach_target"]],
          "D": [["LEFT_HAND", "left_reach_target"], ["RIGHT_HAND", "reach_target"],
                ["RIGHT_FOOT", "right_foot_target"]]}
file_sha, value_sha, checked_path = old.file_sha, old.value_sha, old.checked_path
read_json, write_json = physical.read_json, physical.write_json


def validate_config(config):
    from scripts.evaluation_support import EvaluationCase
    if (not isinstance(config, dict) or set(config) != {"cases"}
            or not isinstance(config["cases"], list) or len(config["cases"]) != 3):
        raise ValueError("Declare exactly three cases; resource limits and seed are fixed")
    cases, triplets = [], []
    for row in config["cases"]:
        case = EvaluationCase.from_dict({k: v for k, v in row.items() if k != "reference_jobs"})
        refs = row.get("reference_jobs")
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", case.id)
                or case.task.left_quality != 1. or case.task.right_quality != .3
                or not isinstance(refs, dict) or set(refs) != {"B", "D"}
                or any(not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", v) for v in refs.values())):
            raise ValueError("Require safe case/reference IDs and the same actual task L=1, R=.3")
        cases.append(case)
        triplets.append((case.profile.grip_capacity, case.profile.grip_fatigue_rate, case.profile.grip_recovery_rate))
    if (len({c.id for c in cases}) != 3 or triplets != [(850., .01, .05), (425., .05, .1), (382.5, .05, .02)]
            or [c.category for c in cases] != ["training-bank control", "training-bank control", "limited extrapolation"]
            or len({v for r in config["cases"] for v in r["reference_jobs"].values()}) != 6):
        raise ValueError("Keep ordered strong/weak controls, low extrapolation and six distinct references, without outcome selection")
    return cases


def xml_physics(xml):
    tree = ET.fromstring(xml)
    tree.attrib.pop("model", None)  # Profile names are labels, not body/motor/option/friction changes.
    return hashlib.sha256(ET.tostring(tree)).hexdigest()


def validate_reference(record, row, route):
    from boulder_v1.schema import ClimberProfile, Limb
    job, inputs = record["job"], record["fixture_inputs"]
    scene = record["scene"]
    task = row["task"]
    regions = {r["id"]: r for r in scene["contact_regions"] if r["source_type"] == "HOLD"}
    start = scene.get("start_configuration")
    if (not isinstance(start, dict) or set(start) != {limb.value for limb in Limb}
            or any(hold not in regions for hold in start.values())):
        raise ValueError("Reference scene must declare all four physical start contacts")
    goal_contacts = start | dict(ROUTES[route])
    if (record.get("format_version") != "climbing_skill_result_v1" or record.get("complete") is not True
            or record.get("error") is not None or type(record.get("success")) is not bool
            or job["fixture"] != "short" or job["foot_reference_mode"] != "bounded" or job["timestep"] != .002
            or job["id"] != row["reference_jobs"][route] or job["moves"] != ROUTES[route]
            or job["goal_contacts"] != goal_contacts or any(hold not in regions for hold in goal_contacts.values())
            or job["min_pelvis_rise_m"] != .07
            or ClimberProfile(**job["profile"]) != ClimberProfile(**row["profile"])
            or inputs["profile"] != ClimberProfile(**row["profile"]).to_dict()
            or job.get("task") != task or inputs.get("task") != task or inputs["scene"] != scene
            or len(regions) != 9 or any(regions[h]["grip_quality"] != task[k] for h, k in (
                ("left_hand", "left_quality"), ("left_reach_target", "left_quality"),
                ("right_hand", "right_quality"), ("reach_target", "right_quality")))
            or record["source_steps"] != 1000 or record["source_duration_s"] != 2.
            or record["initial_static"]["success"] is not True
            or record["initial_measurement"]["contacts_valid"] is not True
            or inputs["model_xml_sha256"] != hashlib.sha256(inputs["mjcf_xml"].encode()).hexdigest()
            or inputs["baseline_model_xml_sha256"] != inputs["model_xml_sha256"]
            or not re.fullmatch(r"[0-9a-f]{64}", inputs["model_binary_sha256"])):
        raise ValueError("Reference must bind the actual short scene, task, body, model and B/D recipe")
    old.validate_quality(record["quality"], record["action_steps"])
    if (record["native_steps"] != 1000 + record["action_steps"] or record["fatigue_updates"] != record["native_steps"]
            or record["steps"] != record["action_steps"] or record["action_steps"] != sum(m["steps"] for m in record["moves"])
            or record["successful_prefix"] != next((i for i, m in enumerate(record["moves"]) if not m["success"]), len(record["moves"]))):
        raise ValueError("Reference driver/step/prefix evidence mismatch")
    return record


def build_manifest(config_path, study, baseline, output):
    config_path, study, baseline = checked_path(config_path, ROOT / "configs"), checked_path(study, ROOT / "outputs"), checked_path(baseline)
    if baseline != old.ARTIFACT_ROOT or baseline == ROOT or output == study or output.is_relative_to(study):
        raise ValueError("Use the read-only stage6 artifacts and a separate comparison output")
    config = old.read_json(config_path)
    validate_config(config)
    reference_manifest = read_json(study / "manifest.json")
    native = physical.build_manifest(reference_manifest["config_path"], study)
    files = {str(checked_path(ROOT / p, ROOT)): sha for p, sha in native["files_sha256"].items()}
    if {k: v for k, v in reference_manifest.items() if k != "payload_sha256"} != native:
        raise RuntimeError("Physical reference producers/config/runtime changed; refreeze with the current runner and complete source inventory")
    ledger = read_json(study / "execution.json")
    if ledger["manifest_sha256"] != file_sha(study / "manifest.json"):
        raise ValueError("Physical study ledger belongs to another frozen plan")
    references, scenes, models, jobs = {}, set(), set(), []
    for row in config["cases"]:
        references[row["id"]] = {}
        for route, key in row["reference_jobs"].items():
            job = next(j for j in reference_manifest["config"]["jobs"] if j["id"] == key)
            entry = ledger["dispatched"][key]
            if entry["state"] != "complete" or entry["job_sha256"] != value_sha(job):
                raise ValueError("All six specified references must be complete, including physical failures")
            record = physical.load_result(job, study, file_sha(study / "manifest.json"), entry["sha256"])
            validate_reference(record, row, route)
            references[row["id"]][route] = record
            scenes.add(value_sha(record["scene"]))
            models.add(xml_physics(record["fixture_inputs"]["mjcf_xml"]))
            for path in [study / "jobs" / key / "result.json", study / "jobs" / key / "dispatch.json",
                         *(study / "jobs" / key / p for p in record["artifacts_sha256"])]:
                files[str(checked_path(path, study))] = file_sha(path)
        for controller in ("stock", "bounded"):
            for policy in ("bc", "ppo"):
                jobs.append(dict(id=f"{row['id']}-{controller}-{policy}", case={k: v for k, v in row.items() if k != "reference_jobs"},
                    controller=controller, policy=policy, seed=SEED,
                    reference_paths={r: str(study / "jobs" / key / "result.json") for r, key in row["reference_jobs"].items()}))
    if len(scenes) != 1 or len(models) != 1:
        raise ValueError("Q_Morph requires exactly identical serialized scenes/qualities and physics XML except model names")
    for path in (config_path, study / "manifest.json", study / "execution.json"):
        files[str(path)] = file_sha(path)
    # Historical validators run against the historical root only: no relaxed old ABI/source guard.
    core = old.freeze_core(baseline, baseline, files)
    checkpoints, absent = old.freeze_artifacts(baseline, baseline, files, core)
    manifest = dict(format_version="skill_policy_plan_v1", active_source_root=str(ROOT), artifact_root=str(baseline),
        output_root=str(output), config_path=str(config_path), config=config, reference_study=str(study), references=references,
        jobs=jobs, checkpoints={p: checkpoints[p] for p in ("bc", "ppo")}, files_sha256=files, absent_paths=absent,
        package_core35=core, runtime=old.runtime_guard(ROOT, baseline), limits=LIMITS,
        common_scene_sha256=next(iter(scenes)), common_physics_sha256=next(iter(models)),
        case_classification={row["id"]: row["category"] for row in config["cases"]},
        declaration_scope="EvaluationCase.scope='held_out' is a legacy API marker, not a generalization claim",
        held_out_generalization_claimed=False,
        prediction_deterministic=True, original_prediction_deterministic=False, seed=SEED, n_per_cell=1,
        training_authorized=False, native_state_adoption=False, inference_architecture="shared flatten402; actor/critic 64/64; obs14/action37")
    old.validate_freeze(manifest)
    return manifest


def verify_manifest(output):
    manifest = read_json(output / "manifest.json")
    if manifest["output_root"] != str(output) or manifest["limits"] != LIMITS:
        raise ValueError("Foreign output or changed resource limits")
    old.validate_freeze(manifest)
    return manifest


def make_env(case, controller):
    import gymnasium as gym
    from boulder_v1.pretraining import BoundedGripEnv
    from boulder_v1.rl_env import BoulderEnv
    from scripts.evaluation_support import DeclaredEvaluationEnv, QualityMeter

    class BoundGripWrapper(BoundedGripEnv):
        def __init__(self):
            self._case = case
            gym.Wrapper.__init__(self, BoulderEnv(case.profile, task=case.task, foot_reference_mode=controller,
                execution_mode="training", fatigue_enabled=True, timestep=.002, max_actions=12, max_time_s=120., record_samples=False))

        def _scope_info(self, *args, **kwargs):
            return super()._scope_info(*args, **kwargs) | {"training_scope": case.scope}

    class ControllerEnv(DeclaredEvaluationEnv):
        def _make_env(self, index):
            env = BoundGripWrapper()
            self.meter = QualityMeter(env)
            return env

    return ControllerEnv(case, meter=True)


def decision(actor, observation, mask):
    import numpy as np
    import torch
    saved, saved_mask = old.actor_snapshot(observation, mask)
    if not actor.model.observation_space.contains(observation):
        raise RuntimeError("Original actor space mismatch; never remap the extended hold bank")
    probabilities = actor.probabilities(observation, mask)
    with torch.no_grad():
        tensor, _ = actor.model.policy.obs_to_tensor(observation)
        value = float(actor.model.policy.predict_values(tensor).detach().cpu().numpy().item())
        raw, _ = actor.model.predict(observation, action_masks=mask, deterministic=True)
    diagnostic = old.probability_diagnostics(probabilities, mask)
    action = np.asarray(raw)
    if (action.size != 1 or not np.issubdtype(action.dtype, np.integer) or not math.isfinite(value)
            or int(action.item()) != diagnostic["deterministic_action_index"]
            or not mask[int(action.item())] or old.actor_snapshot(observation, mask) != (saved, saved_mask)):
        raise RuntimeError("Deterministic actor changed observation/mask or violated masked argmax")
    return int(action.item()), {**diagnostic, "observation": saved, "mask": saved_mask, "critic_value": value,
        "prediction_deterministic": True, "deterministic_scope": "primary native deterministic trajectory, not an extra rollout"}


def run_episode(job, activeoutput):
    output = physical.checked_output(activeoutput)
    manifest = verify_manifest(output)
    directory = checked_path(output / "jobs" / job["id"], output)
    entry = read_json(output / "execution.json")["dispatched"][job["id"]]
    if job not in manifest["jobs"] or entry != {"state": "dispatched", "job_sha256": value_sha(job)}:
        raise ValueError("Require frozen job and a current write-ahead dispatch; never retry")
    write_json(directory / "attempt.json", {"job_sha256": value_sha(job)}, exclusive=True)
    os.chdir(directory)  # Native warning files may never land in a historical root.
    from scripts.evaluation_support import EvaluationCase
    from scripts.ppo_pilot_support import evidence_value
    from scripts.train_profile_bc import policy_hashes
    env, actor, source, episode, error, source_diagnostics = None, None, None, None, None, None
    traces = []
    try:
        actor = old.EvaluationPolicy(job["policy"], manifest["checkpoints"][job["policy"]])
        if actor.model.device.type != "cpu" or actor.model.get_env() is not None:
            raise RuntimeError("Require CPU-only inference with no training environment")
        actor.start_episode(SEED)
        env = make_env(EvaluationCase.from_dict(job["case"]), job["controller"])
        observation, info = env.reset(seed=SEED)
        base = env.env.unwrapped
        source = evidence_value(info["pilot"])
        source.update(actual_profile=evidence_value(base.profile), actual_task=base.fixture_inputs["task"],
                      scene=evidence_value(base.scene.to_dict()), fixture_inputs=evidence_value(base.fixture_inputs))
        if (base.fixture_inputs["task"] != job["case"]["task"] or base.profile != env.case.profile
                or source["scene"] != manifest["references"][env.case.id]["B"]["scene"]
                or base.fixture_inputs["model_xml_sha256"] != manifest["references"][env.case.id]["B"]["fixture_inputs"]["baseline_model_xml_sha256"]
                or source["compiled_model_sha256"] != manifest["references"][env.case.id]["B"]["fixture_inputs"]["model_binary_sha256"]
                or source["source_native_steps"] != 1000 or int(observation["action_mask"].sum()) != 11):
            raise RuntimeError("Actual scene/task/profile/model/source mask differs from preregistration")
        old.validate_quality(env.quality, 0)
        for index in range(12):
            action, event = decision(actor, observation, env.action_masks())
            event.update(decision=index, action_index=action)
            if index == 0:
                source_diagnostics = event
            old.stream_event(directory / "decisions.jsonl", event)
            observation, _, terminated, truncated, info = env.step(action)
            row = {k: v for k, v in info["pilot"].items() if k != "quality"}
            selections = {}
            for key in ("last_selection", "last_foot_selection"):
                selection = getattr(base, key)
                fields = ("selected_name", "classification", "reason") + (("selected_index",) if key == "last_selection" else ())
                selections[key] = None if selection is None else {name: getattr(selection, name) for name in fields}
            row.update(event, post_execution=evidence_value(dict(selections=selections, final_reference=base.reference,
                reference_matches_final=base.reference is base.last_transfer["final_reference"] if info.get("transfer_success") else None)))
            traces.append(row)
            if terminated or truncated:
                episode = {k: v for k, v in info["pilot_episode"].items() if k != "quality"}
                break
        if episode is None:
            raise RuntimeError("Original 12-action/120-second horizon did not terminate")
        old.validate_quality(env.quality, sum(t["native_intervals"] for t in traces))
        old.validate_loaded_model(job["policy"], actor.model, manifest["checkpoints"][job["policy"]], policy_hashes(actor.model))
        if policy_hashes(actor.model) != actor.hashes:
            raise RuntimeError("Inference changed checkpoint actor/critic parameters")
        verify_manifest(output)
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
    finally:
        quality = env.quality if env else None
        if env:
            env.close()
    record = evidence_value(dict(format_version="skill_policy_result_v1", job=job, manifest_sha256=file_sha(output / "manifest.json"),
        complete=error is None, error=error, source=source, traces=traces, episode=episode, quality=quality,
        checkpoint_loaded_timesteps=actor.loaded_timesteps if actor else None, checkpoint_parameter_hashes=actor.hashes if actor else None,
        source_diagnostics=source_diagnostics, reference_paths=job.get("reference_paths", {})))
    write_json(directory / "result.json", record, exclusive=True)
    return record


def summarize(manifest, records, errors):
    cells, lookup = [], {r["job"]["id"]: r for r in records}
    if len(lookup) != len(records) or any(r["job"] not in manifest["jobs"] for r in records):
        raise ValueError("Duplicate or foreign comparison record")
    for job in manifest["jobs"]:
        record = lookup.get(job["id"], dict(complete=False, error="Missing or unconfirmed job", episode=None, quality=None, traces=[]))
        episode = record.get("episode") or {}
        refs = manifest["references"][job["case"]["id"]]
        cells.append(dict(case_id=job["case"]["id"], classification=manifest["case_classification"][job["case"]["id"]],
            policy=job["policy"], controller=job["controller"], n=int(job["id"] in lookup),
            complete=record["complete"], error=record["error"], episode=episode, quality=record["quality"],
            reasons=[{k: t.get(k) for k in ("status", "reason", "preexecution_rejection", "physical_failure")} for t in record["traces"]],
            fixed_B_D={r: {k: v.get(k) for k in ("success", "successful_prefix", "status", "steps", "duration_s", "pelvis_rise_m", "climber_com_rise_m", "quality")} for r, v in refs.items()},
            quality_only_external_control="B", diagnosis="high-level recipe/exploration/demo coverage, not global physical impossibility"
                if record["complete"] and not episode.get("goal_reached") and refs["D"]["success"] else "inspect nominal outcomes"))
    source_hashes = {}
    for r in records:
        if r["traces"]:
            source_hashes.setdefault(r["job"]["case"]["id"], set()).add(value_sha(r["traces"][0]["observation"]))
    if any(len(v) != 1 for v in source_hashes.values()):
        errors = [*errors, "Controllers/checkpoints did not share an identical physical source observation"]
    return dict(format_version="skill_policy_comparison_v1", complete=len(records) == 12 and all(r["complete"] for r in records) and not errors,
        cells=cells, errors=errors, requested_episodes=12, seed=SEED, prediction_deterministic=True,
        uncertainty="n=1 deterministic structural competence, not success probability or confidence intervals; old evaluator was stochastic",
        reference_scope="Six fixed nominal B/D physical references reused, not stochastic replicates; no new rule episodes",
        case_classification=manifest["case_classification"], declaration_scope=manifest["declaration_scope"],
        held_out_generalization_claimed=False,
        library_gate={cid: refs["D"]["success"] and not refs["B"]["success"] for cid, refs in manifest["references"].items()},
        interpretation="Model confidence is not feasibility; the chosen B/D library contrast is not a global impossibility test",
        global_infeasibility_claimed=False, training_authorized=False)


def run_jobs(output):
    started = time.monotonic()
    manifest = verify_manifest(output)
    path, lock = output / "execution.json", output / "execution.lock"
    with lock.open("x"):
        pass
    ledger = dict(manifest_sha256=file_sha(output / "manifest.json"),
        wall_spent_s=0., wall_reserved_s=0., peak_rss_bytes=0, dispatched={})
    pool, active, records, errors, reserved = None, [], [], [], False
    previous = 0.
    def guard(launch=None):
        now, rss = time.monotonic(), old.process_tree_rss()["rss_bytes"]
        ledger["peak_rss_bytes"] = max(ledger["peak_rss_bytes"], rss)
        if (previous + now - started >= 7140 or rss > LIMITS["max_rss_bytes"]
                or launch is not None and now - launch >= LIMITS["episode_timeout_s"]):
            raise RuntimeError("Cumulative two-hour/reserve, 8 GiB RSS or 1800-second episode cap reached")
    try:
        if path.exists():
            ledger = read_json(path)
        if (ledger["manifest_sha256"] != file_sha(output / "manifest.json")
                or any(type(ledger[k]) not in (int, float) or not math.isfinite(ledger[k]) or ledger[k] < 0 for k in ("wall_spent_s", "wall_reserved_s"))
                or set(ledger["dispatched"]) - {j["id"] for j in manifest["jobs"]}):
            raise ValueError("Foreign ledger or invalid cumulative budget")
        previous = ledger["wall_spent_s"] + ledger["wall_reserved_s"]
        for job in manifest["jobs"]:
            entry, directory = ledger["dispatched"].get(job["id"]), checked_path(output / "jobs" / job["id"], output)
            if entry:
                record = read_json(directory / "result.json")
                if (entry != dict(state="complete", job_sha256=value_sha(job), sha256=file_sha(directory / "result.json"))
                        or record["job"] != job or record["manifest_sha256"] != ledger["manifest_sha256"] or not record["complete"]):
                    raise RuntimeError("Unconfirmed/failed dispatch is spent; never retry or adopt state")
                records.append(record)
            elif directory.exists():
                raise RuntimeError("Unregistered job directory; never overwrite")
        guard()
        ledger.update(wall_spent_s=previous, wall_reserved_s=7200 - previous)
        write_json(path, ledger)
        reserved = True
        pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        for job in manifest["jobs"]:
            if job["id"] in ledger["dispatched"]:
                continue
            verify_manifest(output)
            guard()
            ledger["dispatched"][job["id"]] = dict(state="dispatched", job_sha256=value_sha(job))
            write_json(path, ledger)
            checked_path(output / "jobs" / job["id"], output).mkdir(parents=True, exist_ok=False)
            guard()
            launch = time.monotonic()
            active = [pool.submit(run_episode, job, output)]
            while True:
                guard(launch)
                try:
                    active[0].result(timeout=1.)
                    break
                except TimeoutError:
                    continue
            guard(launch)
            record = read_json(output / "jobs" / job["id"] / "result.json")
            records.append(record)
            if record["job"] != job or record["manifest_sha256"] != ledger["manifest_sha256"] or not record["complete"]:
                raise RuntimeError(f"Incomplete episode, never retry: {job['id']}")
            ledger["dispatched"][job["id"]].update(state="complete", sha256=file_sha(output / "jobs" / job["id"] / "result.json"))
            write_json(path, ledger)
            active = []
    except Exception as failure:
        errors.append(f"{type(failure).__name__}: {failure}")
    finally:
        cleanup = old.shutdown_pool(pool, active, abort=bool(errors), grace_s=5.) if pool else []
        errors.extend(cleanup)
        if reserved:
            seal = time.monotonic()
            ledger.update(wall_spent_s=7200. if cleanup else previous + seal - started + 60, wall_reserved_s=0., errors=errors)
            write_json(path, ledger)
            report = summarize(manifest, records, errors)
            write_json(output / "report.json", report)
            if time.monotonic() - seal >= 60 or ledger["wall_spent_s"] >= 7200:
                ledger.update(wall_spent_s=max(7200., ledger["wall_spent_s"]), errors=[*errors, "Publication exceeded prepaid 60s/two-hour cap"])
                write_json(path, ledger)
                write_json(output / "report.json", summarize(manifest, records, ledger["errors"]))
                errors = ledger["errors"]
        if not cleanup:
            lock.unlink()
    return not errors and reserved and report["complete"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/skill_policy_cases.json")
    parser.add_argument("--reference-study", type=Path, default=ROOT / "outputs/climbing-skills-physical")
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/skill-policy-comparison")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-native", action="store_true")
    args = parser.parse_args(argv)
    try:
        output = physical.checked_output(args.output)
        if args.plan:
            if args.authorize_native:
                raise ValueError("Plan never authorizes native execution")
            manifest = build_manifest(args.config.absolute(), args.reference_study.absolute(), args.artifact_root, output)
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / "manifest.json", manifest, exclusive=True)
            print(json.dumps(dict(episodes=12, checkpoint_models_loaded=0, native_episodes_started=0, **LIMITS), sort_keys=True))
        else:
            manifest = verify_manifest(output)
            if (not args.authorize_native or manifest["config_path"] != str(args.config.absolute())
                    or manifest["reference_study"] != str(args.reference_study.absolute()) or manifest["artifact_root"] != str(args.artifact_root)):
                raise ValueError("Resume requires authorization and the unchanged frozen CLI inputs")
            return 0 if run_jobs(output) else 1
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration) as failure:
        parser.exit(1, f"evaluate_skill_policies: {failure}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
