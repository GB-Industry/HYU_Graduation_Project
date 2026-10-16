#!/usr/bin/env python3
"""Evaluation only; --plan freezes an independently produced benchmark first.

Support contract: scripts.strategy_support.execute_episode returns the original
source/quality/traces/episode evidence plus complete. Its
chooser is (actor_observation, raw_mask, env, zero_based_index) -> integer.
No checkpoint, native environment, or training is loaded on import or --plan.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

from scripts import evaluate_generalization as old

ROOT = Path(__file__).resolve().parents[1]
ARMS = tuple(f"{p}_{v}" for p in ("bc", "ppo") for v in
             ("true", "profile_only_nominal", "capability_bundle_nominal")) + ("quality_only",)
SEEDS = (9401, 9402, 9403, 9404)
LIMITS = dict(workers=4, max_wall_s=10800, max_rss_gib=8, episode_timeout_s=1800)
RESERVE_S = 60.
FINAL_IO_ALLOWANCE_S = RESERVE_S
file_sha, value_sha, read_json = old.file_sha, old.value_sha, old.read_json
atomic_write, checked_path = old.atomic_write, old.checked_path
EvaluationPolicy = old.EvaluationPolicy


def validate_benchmark(benchmark):
    """All nominees, including inconclusive validation, stay in the matrix."""
    cases, recipes = benchmark.get("cases"), benchmark.get("recipe_definitions")
    if (benchmark.get("frozen") is not True or not isinstance(cases, list) or not 1 <= len(cases) <= 4
            or not isinstance(benchmark.get("selection"), dict)
            or not isinstance(benchmark.get("config_sha256"), str) or len(benchmark["config_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in benchmark["config_sha256"])
            or not isinstance(recipes, dict) or set(recipes) != set("ABCD")):
        raise ValueError("Require frozen benchmark, config SHA, selection, 1..4 cases and recipes A/B/C/D")
    for route in recipes.values():
        if (not isinstance(route, list) or len(route) != 3 or any(not isinstance(r, list) or len(r) != 2
                or any(not isinstance(s, str) or not s for s in r) for r in route)):
            raise ValueError("Each recipe must contain three actual [LIMB, target] requests")
    from scripts.strategy_support import ROUTES
    if recipes != ROUTES:
        raise ValueError("Benchmark recipes must be the original physical A/B/C/D requests")
    ids = []
    from scripts.evaluation_support import EvaluationCase
    for row in cases:
        case = EvaluationCase.from_dict(row["case"])
        if (row.get("case_id") != case.id or type(row.get("robust")) is not bool
                or not isinstance(row.get("validation_status"), str) or "conditions" not in row
                or not isinstance(row.get("reference_summary"), dict)
                or not set("ABCD") <= row["reference_summary"].keys()):
            raise ValueError("Incomplete frozen case/reference declaration")
        for key in ("preferred_routes", "disfavored_routes"):
            routes = row.get(key)
            if not isinstance(routes, list) or len(set(routes)) != len(routes) or not set(routes) <= set("ABCD"):
                raise ValueError("Preferred/disfavored routes must be distinct A/B/C/D lists")
        if set(row["preferred_routes"]) & set(row["disfavored_routes"]):
            raise ValueError("Preferred and disfavored routes overlap")
        ids.append(case.id)
    if len(set(ids)) != len(ids) or benchmark.get("case_ids") != ids:
        raise ValueError("Ordered case_ids must retain every unique nominee")
    value_sha(benchmark)
    return benchmark


def scientific_tiers(benchmark):
    from scripts.evaluation_support import EvaluationCase
    pairs, mirrors, quality_flips = [], [], []
    cases = benchmark["cases"]
    profiles = {r["case_id"]: {k: v for k, v in asdict(EvaluationCase.from_dict(r["case"]).profile).items() if k != "name"}
                for r in cases}
    goals = {r["case_id"]: {k for k in "ABCD" if r["reference_summary"][k].get("goal") is True} for r in cases}
    selection = benchmark["selection"]
    anchors = (selection.get("nominees") or [{}])[0].get("crossover_case_ids")

    def opposing_contrasts(a, b):
        p, q = a["preferred_routes"], b["preferred_routes"]
        return (all(r["robust"] and r.get("mode") == "profile_crossover"
                    and r["validation_status"] == "ROBUST_PROFILE_CROSSOVER" for r in (a, b))
                and len(p) == len(q) == 1 and p != q and a["disfavored_routes"] == q and b["disfavored_routes"] == p
                and set(p) <= goals[a["case_id"]] and set(q) <= goals[b["case_id"]]
                and a.get("selected_contrast_routes") == p + q and b.get("selected_contrast_routes") == q + p)

    anchor_cases = [r for cid in anchors or [] for r in cases if r["case_id"] == cid]
    anchored = (selection.get("rule") == "profile_crossover" and isinstance(anchors, list)
                and len(anchors) == len(set(anchors)) == len(anchor_cases) == 2
                and opposing_contrasts(*anchor_cases)
                and anchor_cases[0]["case"]["task"] == anchor_cases[1]["case"]["task"]
                and profiles[anchors[0]] != profiles[anchors[1]]
                and all(goals[r["case_id"]] for r in anchor_cases)
                and goals[anchors[0]].isdisjoint(goals[anchors[1]]))
    for i, a in enumerate(cases):
        for b in cases[i + 1:]:
            pa, pb = (set(r["preferred_routes"]) for r in (a, b))
            if not (a["robust"] and b["robust"] and pa and pb and pa.isdisjoint(pb)):
                continue
            ca, cb = a["case"], b["case"]
            pair = [a["case_id"], b["case_id"]]
            different_profile = profiles[pair[0]] != profiles[pair[1]]
            ga, gb = (goals[cid] for cid in pair)
            disjoint = bool(ga and gb and ga.isdisjoint(gb))
            if ca["task"] == cb["task"] and different_profile:
                if anchored and disjoint and opposing_contrasts(a, b) and pa <= ga and pb <= gb:
                    pairs.append(pair)
                elif ga & gb and all(r.get("mode") == "quality_dominance" for r in (a, b)):
                    quality_flips.append(pair)
            if (not different_profile and ca["task"]["left_quality"] == cb["task"]["right_quality"]
                    and ca["task"]["right_quality"] == cb["task"]["left_quality"] and ca["task"] != cb["task"] and disjoint):
                mirrors.append(pair)
    both_feasible = [r["case_id"] for r in cases if all(r["reference_summary"][k].get("goal") is True for k in "AB")]
    return {"robust_profile_crossover_count": len(pairs), "same_environment_disjoint_preferences": pairs,
            "environment_mirror_discrimination": mirrors,
            "same_environment_quality_preference_flips": quality_flips,
            "nominal_goal_routes": {cid: sorted(routes) for cid, routes in goals.items()},
            "both_A_B_feasible": both_feasible,
            "robust_subset": [r["case_id"] for r in cases if r["robust"]],
            "tier": "profile_crossover" if pairs else "environment_mirror" if mirrors else
                "quality_preference_flip_overlapping_goals" if quality_flips else
                "both_feasible_quality_comparison" if both_feasible else "no_robust_crossover",
            "scope": "Full A/B/C/D goal sets are nominal evidence only. Robust crossover requires the selected anchored opposing "
                "two-recipe contrasts, not validation of every neighboring recipe or global route uniqueness/infeasibility."}


def job_matrix(benchmark):
    return [(arm, i, seed) for i in range(len(benchmark["cases"])) for arm in ARMS
            for seed in (SEEDS[:1] if arm == "quality_only" else SEEDS)]


def build_manifest(benchmark_path, artifact_root, output):
    benchmark_path = checked_path(benchmark_path, ROOT / "outputs")
    study_root = benchmark_path.parent
    if (study_root.parent != ROOT / "outputs" or not (study_root.name == "adaptive-strategy-study"
            or study_root.name.startswith("adaptive-strategy-study-"))):
        raise ValueError("Benchmark must belong to a direct active outputs/adaptive-strategy-study[-*] child")
    benchmark = validate_benchmark(read_json(benchmark_path))
    from scripts.validate_adaptive_strategies import freeze_benchmark, job_specs, select_nominees, verified_study_records
    discovery_path = checked_path(benchmark_path.parent / "manifest.json")
    discovery = read_json(discovery_path)
    if (checked_path(discovery["output_root"], ROOT / "outputs") != study_root
            or discovery.get("active_source_root") != str(ROOT)):
        raise ValueError("Discovery output_root/active_source_root must match this study parent and active project exactly")
    old.validate_freeze(discovery, header=True)
    config_path = checked_path(discovery["config_path"], ROOT)
    if (read_json(config_path) != discovery["config"] or file_sha(config_path) != discovery["config_sha256"]
            or discovery["config_sha256"] != benchmark["config_sha256"]):
        raise RuntimeError("Discovery embedded cases/config differ from the frozen config file/hash")
    nominal = verified_study_records(benchmark_path.parent, discovery, "discover")
    if len(nominal) != 48 or [r["job"] for r in nominal] != job_specs(discovery, "discover"):
        raise RuntimeError("Require all 48 receipt-verified nominal reference jobs")
    selection = select_nominees(discovery, nominal)
    if read_json(checked_path(benchmark_path.parent / "selection.json")) != selection:
        raise RuntimeError("Persisted selection does not match verified nominal reference records")
    validation = verified_study_records(benchmark_path.parent, discovery, "validate")
    if [r["job"] for r in validation] != job_specs(discovery, "validate", selection):
        raise RuntimeError("Require every receipt-verified selected validation job")
    if any(r["result"].get("complete") is not True or r["result"].get("error") is not None for r in nominal + validation):
        raise RuntimeError("Reference study contains incomplete/error results; no policy queries")
    native_files = {}
    for record in nominal + validation:
        path = checked_path(benchmark_path.parent / "jobs" / record["job"]["id"] / "native.json", benchmark_path.parent)
        # Exact bytes emitted by the frozen ppo_pilot_support.write_json producer.
        expected = hashlib.sha256((json.dumps(record["result"], sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
        if file_sha(path) != expected or read_json(path) != record["result"]:
            raise RuntimeError(f"Native reference file differs from its authoritative receipt: {path}")
        native_files[str(path)] = expected
    if (benchmark.get("manifest_sha256") != value_sha(discovery)
            or file_sha(config_path) != benchmark["config_sha256"]
            or benchmark != freeze_benchmark(discovery, selection, validation)):
        raise RuntimeError("Frozen benchmark/config/reference provenance mismatch")
    runtime = old.runtime_guard(ROOT, artifact_root)
    files = dict(discovery["files_sha256"])
    files.update(native_files)
    files.update({str(benchmark_path): file_sha(benchmark_path), str(discovery_path): file_sha(discovery_path)})
    core = old.freeze_core(ROOT, artifact_root, files)
    checkpoints, absent = old.freeze_artifacts(artifact_root, ROOT, files, core)
    # Bind the entire read-only discovery receipt set, not just favorable witnesses.
    for path in sorted(benchmark_path.parent.rglob("*")):
        checked_path(path, benchmark_path.parent)
        if path.is_file() and "__pycache__" not in path.parts:
            digest = file_sha(path)
            if str(path) in files and files[str(path)] != digest:
                raise RuntimeError(f"Frozen discovery input changed: {path}")
            files[str(path)] = digest
    for name in ("scripts/evaluate_adaptive_policies.py", "tests/test_adaptive_policy_evaluation.py",
                  "scripts/strategy_support.py", "tests/test_strategy_support.py",
                  "scripts/evaluation_support.py", "scripts/evaluate_generalization.py", "scripts/validate_adaptive_strategies.py"):
        path = checked_path(ROOT / name, ROOT)
        digest = file_sha(path)
        if str(path) in files and files[str(path)] != digest:
            raise RuntimeError(f"Frozen discovery producer changed: {path}")
        files[str(path)] = digest
    manifest = {"kind": "FROZEN_ADAPTIVE_POLICY_EVALUATION", "schema": 1, "benchmark": benchmark,
        "benchmark_path": str(benchmark_path), "benchmark_sha256": file_sha(benchmark_path),
        "config_sha256": benchmark["config_sha256"], "files_sha256": files, "package_core35": core,
        "checkpoints": {k: checkpoints[k] for k in ("bc", "ppo")}, "absent_paths": absent,
        "active_source_root": str(ROOT), "artifact_root": str(artifact_root), "output_root": str(output),
        "runtime": runtime, "config": dict(LIMITS), "scientific_tiers": scientific_tiers(benchmark),
        "jobs": [list(j) for j in job_matrix(benchmark)], "seeds": list(SEEDS),
        "action_seed_rule": "seed + 100003 * case_index, paired across all arms; deterministic physical resets",
        "prediction_deterministic": False, "timestep_s": .002, "source_settling_s": 2.,
        "max_requests": 12, "native_max_time_s": 120., "finalization_reserve_s": RESERVE_S,
        "final_ledger_io_allowance_s": FINAL_IO_ALLOWANCE_S,
        "publication_protocol": "prepaid_final_io_v2", "completion_file": "execution.json",
        "fixed_witnesses": "Reuse frozen A/B/C/D reference provenance; no reruns or independent-physics seed claim",
        "intervention_scope": "Synthetic sensor interventions only. Profile-only is not full capability blindness. "
            "Bundle is a distribution shift; raw dynamic state, qvel and masks can leak capability; quality stays visible.",
        "eval_only": True, "training_authorized": False, "naturalness_claimed": False}
    old.validate_freeze(manifest)
    return manifest


def identity(manifest, job):
    arm, index, seed = job
    checkpoint = manifest["checkpoints"].get(arm.split("_", 1)[0], {})
    return {"manifest_sha256": value_sha(manifest), "arm": arm, "case_index": index,
            "case_id": manifest["benchmark"]["case_ids"][index], "seed": seed,
            "action_seed": seed + 100003 * index, "checkpoint_sha256": checkpoint.get("sha256"),
            "checkpoint_decisions": checkpoint.get("decisions")}


def load_demos(artifact_root):
    import numpy as np
    with np.load(Path(artifact_root) / "outputs/profile-learning-demos/dataset.npz", allow_pickle=False) as archive:
        observations = {k: archive[f"obs__{k}"].copy() for k in old.SHAPES}
    for key, shape in old.SHAPES.items():
        a = observations[key]
        if (a.shape != (42, *shape) or a.dtype != np.dtype(np.int8 if key in old.BINARY_KEYS else np.float32)
                or not np.isfinite(a).all()):
            raise RuntimeError("Require exactly 42 finite original-dtype demonstration observations")
    return observations


def demo_overlap(observation, demos):
    import numpy as np
    old.actor_snapshot(observation, observation["action_mask"])
    return [i for i in range(42) if all(np.array_equal(observation[k], demos[k][i]) for k in old.SHAPES)]


def recipe_signature(traces, recipes):
    labels = [t["action_label"] for t in traces]
    success = [t["action_label"] for t in traces if t.get("transfer_success") is True and t["action_label"] != "WAIT"]
    routes = {k: [f"{limb}:{target}" for limb, target in v] for k, v in recipes.items()}
    exact = [k for k, v in routes.items() if labels == v]
    transfers = [k for k, v in routes.items() if success == v]
    failure = next((i for i, t in enumerate(traces) if t.get("preexecution_rejection") or t.get("physical_failure")), None)
    prefix = labels[:failure + 1] if failure is not None else []
    failed = [k for k, v in routes.items() if prefix and prefix == v[:len(prefix)]]
    chosen = exact if exact else transfers
    return {"requests": labels, "successful_transfer_order": success, "exact_requests": exact,
            "successful_transfer_recipes": transfers, "failed_prefix": failed,
            "kind": "exact_requests" if exact else "successful_transfer_order" if transfers else "failed_prefix" if failed else "other",
            "chosen_recipe": chosen[0] if len(chosen) == 1 else None}


def evaluate_episode(manifest, job):
    import numpy as np
    from scripts import strategy_support as support
    arm, index, seed = job
    ident, key = identity(manifest, job), old.episode_key(job)
    workspace = checked_path(Path(manifest["output_root"]) / "workers" / key)
    workspace.mkdir(exist_ok=False)
    os.chdir(workspace)
    diagnostics, current, record, actor = [], {}, {}, None
    try:
        old.validate_freeze(manifest, header=True)
        demos = load_demos(manifest["artifact_root"])
        if arm != "quality_only":
            policy, variant = arm.split("_", 1)
            actor = EvaluationPolicy(policy, manifest["checkpoints"][policy])
            if actor.model.device.type != "cpu" or actor.model.get_env() is not None:
                raise RuntimeError("Inference must be CPU-only with no attached training environment")
            actor.start_episode(ident["action_seed"])

        def transform(observation):
            old.actor_snapshot(observation, observation["action_mask"])
            raw = {k: v.copy() for k, v in observation.items()}
            actor_obs = {k: v.copy() for k, v in observation.items()}
            if actor is not None and variant != "true":
                actor_obs = getattr(support, variant)(actor_obs)
            old.actor_snapshot(actor_obs, raw["action_mask"])
            if any(not np.array_equal(observation[k], raw[k]) for k in raw):
                raise RuntimeError("Sensor intervention mutated raw observation")
            if any(np.shares_memory(raw[k], actor_obs[k]) for k in raw):
                raise RuntimeError("Actor observation must be a fourteen-key copy")
            current.update(raw=raw, actor=actor_obs)
            return actor_obs

        def choose(observation, mask, env, decision):
            current["env"] = env
            raw = current["raw"]
            raw_saved, saved_mask = old.actor_snapshot(raw, mask)
            saved, _ = old.actor_snapshot(observation, mask)
            if (not env.observation_space.contains(observation)
                    or actor is not None and not actor.model.observation_space.contains(observation)):
                raise RuntimeError("Actor observation outside original observation space")
            overlap = demo_overlap(raw, demos)
            if overlap:
                current["overlap"] = overlap
                raise RuntimeError(f"Held-out claim blocked: exact demonstration overlap rows={overlap}")
            original_mask = np.asarray(mask).copy()
            if actor is not None:
                action, diagnostic = actor.act(observation, mask)
            else:
                if decision == 0:
                    current["route"] = support.quality_only_route(observation)
                    if current["route"] not in ("A", "B"):
                        raise RuntimeError("quality_only_route must return A or B")
                from boulder_v1.schema import Limb
                request = manifest["benchmark"]["recipe_definitions"][current["route"]]
                action = env.wait_action if decision >= 3 else env.action_index(Limb(request[decision][0]), request[decision][1])
                p = np.zeros(37)
                p[action] = 1.
                diagnostic = old.probability_diagnostics(p, mask)
            if not np.array_equal(mask, original_mask):
                raise RuntimeError("Actor changed the raw structural mask")
            if type(action) is not int or not 0 <= action < 37 or not mask[action]:
                raise RuntimeError("Invalid action or changed raw mask; never clip/replace policy actions")
            p = diagnostic["masked_probabilities"]
            if p[action] <= 0:
                raise RuntimeError("Selected action has zero probability")
            masses = None
            if decision == 0:
                from boulder_v1.schema import Limb
                masses = {k: p[env.action_index(Limb(route[0][0]), route[0][1])]
                          for k, route in manifest["benchmark"]["recipe_definitions"].items()}
            event = {"decision": decision, "raw_observation": raw_saved, "actor_observation": saved,
                "mask": saved_mask, "action_index": action, "log_choice_probability": math.log(p[action]),
                **diagnostic, "source_recipe_first_action_mass": masses,
                "source_A_B_sum": masses["A"] + masses["B"] if masses else None,
                "mass_scope": "37-action masked distribution, NOT route probabilities; A/C share RH first action, dual-counted, never renormalized",
                "exact_demo_matches": overlap,
                "profile_triplet_novel": not any(np.array_equal(raw["profile"][11:14], v[11:14]) for v in demos["profile"])}
            diagnostics.append(event)
            old.stream_event(workspace / "policy-decisions.jsonl", event)
            return action

        case = manifest["benchmark"]["cases"][index]["case"]
        record = support.execute_episode(case, choose, output=workspace / "native.json", seed=ident["action_seed"], timestep=.002,
            transform=transform, stop_on_rejection=False, max_requests=12, label=arm)
        record.pop("payload_sha256", None)
        record["source_quality"] = {k: v for k, v in record["quality"].items() if k != "actions"}
        validate_native_record(record, diagnostics)
        old.validate_freeze(manifest, header=True)
        if actor is not None:
            from scripts.train_profile_bc import policy_hashes
            old.validate_loaded_model(policy, actor.model, manifest["checkpoints"][policy], policy_hashes(actor.model))
            if policy_hashes(actor.model) != actor.hashes:
                raise RuntimeError("Inference changed checkpoint parameters")
        record.update(complete=True, error=None)
    except Exception as failure:
        record.pop("payload_sha256", None)
        record = dict(record, complete=False, error=f"{type(failure).__name__}: {failure}")
        env = current.get("env")
        admission = old.source_admission_evidence(env, failure)
        record.update(source_admission=admission,
            source_valid=admission["admitted"] if admission else record.get("source_valid"),
            observed_native_intervals=getattr(env, "_native_steps", None),
            observed_fatigue_updates=getattr(env, "_updates", None),
            held_out_claim_blocked=bool(current.get("overlap")), exact_demo_matches=current.get("overlap", []))
        if env is not None:
            try:
                record["partial_quality"] = env.quality
            except Exception as quality_failure:
                record["partial_quality_error"] = f"{type(quality_failure).__name__}: {quality_failure}"
    signature = recipe_signature(record.get("traces", []), manifest["benchmark"]["recipe_definitions"])
    case = manifest["benchmark"]["cases"][index]
    record.update(identity=ident, policy_decisions=diagnostics, recipe_signature=signature,
        preferred_recipe=signature["chosen_recipe"] in case["preferred_routes"]
            if case["robust"] and case["preferred_routes"] and signature["chosen_recipe"] else None,
        checkpoint_loaded_timesteps=actor.loaded_timesteps if actor else None,
        checkpoint_parameter_hashes=actor.hashes if actor else None, checkpoint_cache_hit=actor.cache_hit if actor else None)
    record["payload_sha256"] = value_sha(record)
    path = Path(manifest["output_root"]) / "episodes" / f"{key}.json"
    atomic_write(path, record, exclusive=True)
    return {"key": key, "file_sha256": file_sha(path), "complete": record["complete"]}


def validate_native_record(record, decisions):
    if record.get("complete") is not True or record.get("error") is not None:
        raise RuntimeError(f"Native episode incomplete: {record.get('error')}")
    traces, episode = record["traces"], record["episode"]
    if (not traces or len(traces) != len(decisions) or len(traces) > 12 or episode.get("evidence_valid") is not True
            or episode.get("action_count") != len(traces) or record["source"].get("source_native_steps") != 1000
            or record["source"].get("initial", {}).get("contacts_valid") is not True
            or record["source"].get("initial", {}).get("contact_measurement_valid") is not True
            or episode.get("action_labels") != [t["action_label"] for t in traces]
            or any(t["terminated"] or t["truncated"] for t in traces[:-1])
            or not (traces[-1]["terminated"] or traces[-1]["truncated"])):
        raise RuntimeError("Native source/count/terminal evidence mismatch; no local rejection early stop")
    old.validate_quality(record["quality"], sum(t["native_intervals"] for t in traces))
    for trace, decision in zip(traces, decisions):
        if (trace["action_index"] != decision["action_index"] or trace["observation"] != decision["raw_observation"]
                or trace["actor_observation"] != decision["actor_observation"] or trace["mask"] != decision["mask"]
                or "post_execution" not in trace):
            raise RuntimeError("Native dispatch/action mismatch")


def resume_episode(path, ident, sha):
    if sha is None or file_sha(checked_path(path)) != sha:
        raise RuntimeError("Missing/mismatched immutable episode SHA")
    record = read_json(path)
    if (record.get("identity") != ident or type(record.get("complete")) is not bool
            or record.get("payload_sha256") != value_sha({k: v for k, v in record.items() if k != "payload_sha256"})):
        raise RuntimeError("Episode identity/payload checksum mismatch")
    if record["complete"]:
        validate_native_record(record, record["policy_decisions"])
        if record.get("checkpoint_loaded_timesteps") != ident["checkpoint_decisions"]:
            raise RuntimeError("Loaded checkpoint count mismatch")
        import numpy as np
        for event in record["policy_decisions"]:
            for name in ("raw_observation", "actor_observation"):
                observation = {k: np.asarray(v, dtype=np.int8 if k in old.BINARY_KEYS else np.float32)
                               for k, v in event[name].items()}
                saved, _ = old.actor_snapshot(observation, event["mask"])
                if saved != event[name]:
                    raise RuntimeError("Changed original-dtype observation")
            diagnostic = old.probability_diagnostics(event["masked_probabilities"], event["mask"])
            action = event["action_index"]
            if (type(action) is not int or not 0 <= action < 37 or not event["mask"][action]
                    or event["exact_demo_matches"] or any(event[k] != v for k, v in diagnostic.items())
                    or not math.isclose(event["log_choice_probability"], math.log(event["masked_probabilities"][action]), abs_tol=1e-12)):
                raise RuntimeError("Frozen action/probability/held-out evidence mismatch")
    elif not record.get("error"):
        raise RuntimeError("Incomplete episode needs an explicit error")
    return record


def collect_episodes(manifest, jobs, ledger, started):
    """Small bounded dispatcher; historical process death/RSS helpers are reused."""
    output, base = Path(manifest["output_root"]), ledger["wall_spent_s"]
    active, todo, pool, errors = {}, list(jobs), None, []
    def persist():
        old.write_execution(output / "execution.json", ledger)
    def monitor(reserve=RESERVE_S):
        old.validate_freeze(manifest, header=True)
        sample, now = old.process_tree_rss(), time.monotonic()
        ledger["peak_rss_bytes"] = max(ledger["peak_rss_bytes"], sample["rss_bytes"])
        if sample["rss_bytes"] > 8 * 1024**3:
            raise RuntimeError("Process-tree RSS exceeded 8 GiB")
        if base + now - started >= 10800 - reserve:
            raise RuntimeError("Cumulative three-hour budget/finalization reserve exhausted")
        if any(now - t >= 1800 for _, t in active.values()):
            raise RuntimeError("Per-task 1800-second deadline exceeded")
    try:
        monitor()
        pool = ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn"))
        while todo or active:
            monitor()
            while todo and len(active) < 4:
                job = todo.pop(0)
                ledger["dispatched"][old.episode_key(job)] = {"job": list(job), "state": "dispatched"}
                persist()
                monitor()
                active[pool.submit(evaluate_episode, manifest, job)] = (job, time.monotonic())
            done, _ = wait(tuple(active), timeout=1., return_when=FIRST_COMPLETED)
            monitor()
            for future in done:
                job, _ = active[future]
                receipt = future.result()
                if receipt["key"] != old.episode_key(job):
                    raise RuntimeError("Foreign worker receipt")
                resume_episode(output / "episodes" / f"{receipt['key']}.json", identity(manifest, job), receipt["file_sha256"])
                ledger["dispatched"][receipt["key"]].update(state="recorded", file_sha256=receipt["file_sha256"])
                persist()
                del active[future]
                monitor()  # Persistence itself spends budget, even with other workers pending.
                if not receipt["complete"]:
                    raise RuntimeError(f"Episode incomplete, never retried: {receipt['key']}")
    except BaseException as failure:
        errors.append(f"{type(failure).__name__}: {failure}")
    finally:
        cleanup = old.shutdown_pool(pool, tuple(active), abort=bool(errors), grace_s=5.) if pool else []
        errors.extend(cleanup)
        if any("still alive" in e for e in cleanup):
            errors.append("Cleanup unverified; keep execution lock and full wall reservation")
        elif errors:
            for key, entry in ledger["dispatched"].items():
                if entry["state"] != "dispatched":
                    continue
                path = checked_path(output / "episodes" / f"{key}.json")
                ident = identity(manifest, tuple(entry["job"]))
                if not path.exists():
                    partial = {"identity": ident, "complete": False, "error": "; ".join(errors),
                        "source_valid": None, "source_admission": None, "traces": [], "episode": None,
                        "native_replayed": False, "stop_reason": "parent_guard_abort",
                        "stream_path": str(output / "workers" / key / "policy-decisions.jsonl")}
                    partial["payload_sha256"] = value_sha(partial)
                    atomic_write(path, partial, exclusive=True)
                digest = file_sha(path)
                resume_episode(path, ident, digest)
                entry.update(state="recorded", file_sha256=digest)
        ledger["errors"].extend(errors)
        persist()
    return errors


def summarize(manifest, records, errors=()):
    lookup = {}
    for r in records:
        ident = r["identity"]
        job = (ident["arm"], ident["case_index"], ident["seed"])
        if job in lookup or job not in job_matrix(manifest["benchmark"]) or ident != identity(manifest, job):
            raise RuntimeError("Duplicate/foreign evaluation record")
        lookup[job] = r
    cells, comparisons = [], []
    for i, case in enumerate(manifest["benchmark"]["cases"]):
        for arm in ARMS:
            runs = [r for j, r in lookup.items() if j[:2] == (arm, i)]
            valid = [r for r in runs if r["complete"]]
            episodes = [r["episode"] for r in valid]
            goals = sum(e["goal_reached"] for e in episodes)
            labeled = [r for r in valid if case["robust"] and case["preferred_routes"] and type(r.get("preferred_recipe")) is bool]
            preferred = sum(r["preferred_recipe"] for r in labeled)
            cells.append({"case_id": case["case_id"], "arm": arm, "n": len(valid), "goals": goals,
                "planned_n": 1 if arm == "quality_only" else 4, "wilson95": old.wilson_interval(goals, len(valid)),
                "metrics": {k: old.statistics_summary([e.get(k) for e in episodes]) for k in old.METRICS},
                "recipe_signatures": [r["recipe_signature"] for r in valid],
                "preferred_recipe_count": preferred, "preferred_recipe_labeled_denominator": len(labeled),
                "preferred_recipe_rate": preferred / len(labeled) if labeled else None,
                "quality_by_seed": [{"seed": r["identity"]["seed"], "source": r.get("source_quality"),
                                    "actions": r.get("quality")} for r in runs],
                "failure_phase_snapshots": [t.get("post_execution") for r in runs for t in r.get("traces", [])
                                            if t.get("physical_failure") or t.get("preexecution_rejection")],
                "source_failures": [{k: r.get(k) for k in ("source", "source_admission", "source_valid", "error",
                    "observed_native_intervals", "observed_fatigue_updates", "partial_quality", "held_out_claim_blocked")}
                                    for r in runs if not r["complete"]],
                "missing_or_incomplete": (1 if arm == "quality_only" else 4) - len(valid)})
        rule = lookup.get(("quality_only", i, SEEDS[0]))
        for policy in ("bc", "ppo"):
            for seed in SEEDS:
                true = lookup.get((f"{policy}_true", i, seed))
                if not true or not true["complete"]:
                    continue
                others = {v: lookup.get((f"{policy}_{v}", i, seed)) for v in
                          ("profile_only_nominal", "capability_bundle_nominal")}
                comparisons.append({"case_id": case["case_id"], "policy": policy, "seed": seed,
                    "native_goal": true["episode"]["goal_reached"], "actual_recipe": true["recipe_signature"],
                    "fixed_A_B": {k: case["reference_summary"][k] for k in "AB"},
                    "quality_only_native_goal": bool(rule and rule["complete"] and rule["episode"]["goal_reached"]),
                    "quality_only_matches": rule["recipe_signature"]["chosen_recipe"] == true["recipe_signature"]["chosen_recipe"]
                        if rule and rule["complete"] and true["recipe_signature"]["chosen_recipe"] else None,
                    "ablations": {v: {"complete": bool(r and r["complete"]),
                        "recipe": r.get("recipe_signature") if r else None,
                        "paired_delta": {k: float(r["episode"][k]) - float(true["episode"][k]) for k in
                            ("goal_reached", "return", "pelvis_gain_m", "com_gain_m", "native_duration_s")}
                            if r and r["complete"] else None} for v, r in others.items()}})
    successes = [c for c in comparisons if c["native_goal"]]
    matches = bool(successes) and all(c["quality_only_matches"] is True and c["quality_only_native_goal"] for c in successes)
    return {"complete": len(lookup) == len(manifest["jobs"]) and all(r["complete"] for r in records) and not errors,
        "requested_episodes": len(manifest["jobs"]), "record_count": len(records), "per_case_policies": cells,
        "candidates": manifest["benchmark"]["cases"], "scientific_tiers": manifest["scientific_tiers"],
        "paired_comparisons": comparisons, "errors": list(errors), "incremental_profile_benefit":
            "No incremental profile benefit established: nonadaptive quality-only rule matches successful learned route patterns"
            if matches else "Not established; inspect paired outcomes, route signatures and frozen physical crossover tier",
        "scope": manifest["intervention_scope"], "uncertainty": "Four paired action-RNG seeds, not independent physics. "
            "Wilson95 is descriptive. Later states are not matched; no causal/profile-blindness claim.",
        "global_infeasibility_claimed": False, "naturalness_claimed": False, "training_authorized": False}


def finalize_report(output, report, ledger, *, base, started):
    """Prepay bounded publication; the small ledger certifies the large report.

    A complete report additionally requires a complete checksum-bound completion
    ledger matching report_sha256 and no execution.lock. Observed I/O is only a
    measured prefix, never an exact counter including the write recording it.
    """
    output, limit = checked_path(output), LIMITS["max_wall_s"]
    path, before_io = output / "execution.json", time.monotonic()
    observed = max(base + before_io - started, ledger["wall_spent_s"])
    charged = observed + FINAL_IO_ALLOWANCE_S
    evidence_complete = report["complete"]
    ledger.update(observed_pre_final_io=observed, charged_wall_s=charged,
        observed_pre_final_io_scope="Prior charged/reserved wall plus current-invocation elapsed wall before publication",
        final_io_allowance_s=FINAL_IO_ALLOWANCE_S, actual_observed_final_io=None,
        actual_observed_final_io_scope="Measured through report publication/hash; excludes completion-ledger persistence",
        wall_spent_s=charged, wall_reserved_s=max(0., limit - charged),
        publication_protocol="prepaid_final_io_v2", publication_state="pending", report_sha256=None)
    report.update(publication_protocol="prepaid_final_io_v2", completion_file="execution.json",
        completion_requires="Complete checksum-bound completion ledger matching report_sha256, and no execution.lock",
        resources_scope="Prepaid publication snapshot; completion_file holds final status and observed-I/O prefix")

    def guard():
        sample, now = old.process_tree_rss(), time.monotonic()
        ledger["peak_rss_bytes"] = max(ledger["peak_rss_bytes"], sample["rss_bytes"])
        if sample["rss_bytes"] > LIMITS["max_rss_gib"] * 1024**3:
            raise RuntimeError("Process-tree RSS exceeded 8 GiB during finalization")
        if charged >= limit or base + now - started >= limit:
            raise RuntimeError("Three-hour budget exhausted during finalization/publication")
        if now - before_io > FINAL_IO_ALLOWANCE_S:
            raise RuntimeError("Final publication I/O exceeded its prepaid 60-second allowance")
        return now - before_io

    def publish():
        report["errors"] = list(dict.fromkeys([*report["errors"], *ledger["errors"]]))
        report.update(complete=evidence_complete and not report["errors"],
                      resources={k: v for k, v in ledger.items() if k != "payload_sha256"})
        atomic_write(output / "report.json", report)

    try:
        # Persist the charge with all unused budget still reserved before publication.
        old.write_execution(path, ledger)
        if any("still alive" in e or "Cleanup unverified" in e for e in ledger["errors"]):
            raise RuntimeError("Cleanup unverified; no publication certification")
        guard()
        publish()
        ledger["report_sha256"] = file_sha(output / "report.json")
        ledger["actual_observed_final_io"] = guard()
        ledger.update(publication_state="complete", wall_reserved_s=0.)
        old.write_execution(path, ledger)
        guard()  # The completion write itself must also fit the prepaid envelope.
    except BaseException as failure:
        now = time.monotonic()
        ledger["errors"].append(f"Finalization/publication failed closed: {type(failure).__name__}: {failure}")
        # Uncertain repair I/O cannot create credit for a resumed invocation.
        spent = max(float(limit), charged, base + now - started)
        ledger.update(wall_spent_s=spent, charged_wall_s=spent, wall_reserved_s=0.,
            publication_state="failed", report_sha256=None, actual_observed_final_io=now - before_io,
            actual_observed_final_io_scope="Measured through failure detection; excludes failure-repair I/O")
        old.write_execution(path, ledger)
        publish()
        ledger["report_sha256"] = file_sha(output / "report.json")
        old.write_execution(path, ledger)
    return report["complete"]


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("outputs/adaptive-strategy-study-v2/benchmark.json"))
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/adaptive-strategy-policy-evaluation"))
    for flag in ("plan", "resume", "authorize-native"):
        parser.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.plan and not args.authorize_native:
            raise RuntimeError("Explicit --authorize-native required; evaluation only, never training")
        baseline = checked_path(args.artifact_root)
        output = checked_path(args.output if args.output.is_absolute() else ROOT / args.output)
        benchmark = checked_path(args.benchmark if args.benchmark.is_absolute() else ROOT / args.benchmark)
        if (not args.artifact_root.is_absolute() or output.parent != ROOT / "outputs"
                or not (output.name == "adaptive-strategy-policy-evaluation"
                        or output.name.startswith("adaptive-strategy-policy-evaluation-"))
                or baseline == ROOT):
            raise ValueError("Require absolute separate artifact root and dedicated adaptive-strategy-policy-evaluation output")
        if output.exists() and any(output.iterdir()) and not (output / "manifest.json").is_file():
            raise RuntimeError("Refuse existing non-evaluation output")
        manifest = build_manifest(benchmark, baseline, output)  # MUST precede all new output writes.
        output.mkdir(exist_ok=True)
        header = output / "manifest.json"
        if header.exists():
            if read_json(checked_path(header)) != manifest:
                raise RuntimeError("Exclusive manifest changed; refuse overwrite")
        else:
            atomic_write(header, manifest, exclusive=True)
        old.validate_freeze(manifest, header=True)
        if args.plan:
            print(json.dumps({"manifest_sha256": value_sha(manifest), "episodes": len(manifest["jobs"]),
                "checkpoint_models_loaded": 0, "native_episodes_started": 0, **LIMITS}, sort_keys=True))
            return 0
        for name in ("episodes", "workers"):
            checked_path(output / name).mkdir(exist_ok=True)
        path = output / "execution.json"
        ledger = read_json(checked_path(path)) if path.exists() else {"manifest_sha256": value_sha(manifest),
            "wall_spent_s": 0., "wall_reserved_s": 0., "peak_rss_bytes": 0, "dispatched": {}, "errors": []}
        if path.exists() and (not args.resume or ledger.get("manifest_sha256") != value_sha(manifest)
                or ledger.get("payload_sha256") != value_sha({k: v for k, v in ledger.items() if k != "payload_sha256"})):
            raise RuntimeError("Resume requires matching checksum-bound execution ledger")
        if any(type(ledger.get(k)) not in (int, float) or not math.isfinite(ledger[k]) or ledger[k] < 0
               for k in ("wall_spent_s", "wall_reserved_s")):
            raise RuntimeError("Invalid cumulative wall accounting")
        base = ledger["wall_spent_s"] + ledger["wall_reserved_s"]
        ledger.update(wall_spent_s=base, wall_reserved_s=max(0., 10800 - base))
        lock = checked_path(output / "execution.lock")
        with lock.open("x") as stream:
            stream.write(str(os.getpid()))
        sealed = False
        try:
            old.write_execution(path, ledger)
            jobs = [tuple(j) for j in manifest["jobs"]]
            names = {old.episode_key(j) for j in jobs}
            if set(ledger["dispatched"]) - names or any(p.stem not in names for p in (output / "episodes").iterdir()):
                raise RuntimeError("Extra episodes/dispatched jobs outside frozen matrix")
            for job in jobs:
                key, entry = old.episode_key(job), ledger["dispatched"].get(old.episode_key(job))
                episode_path = checked_path(output / "episodes" / f"{key}.json")
                if entry:
                    if entry.get("job") != list(job) or entry.get("state") != "recorded":
                        raise RuntimeError("Dispatched/partial job spent; never retry or adopt native state")
                    if not resume_episode(episode_path, identity(manifest, job), entry.get("file_sha256"))["complete"]:
                        ledger["errors"].append(f"Incomplete episode spent: {key}")
                elif episode_path.exists() or (output / "workers" / key).exists():
                    raise RuntimeError("Unregistered existing evidence; refuse state adoption")
            pending = [j for j in jobs if old.episode_key(j) not in ledger["dispatched"]]
            if pending and not ledger["errors"]:
                collect_episodes(manifest, pending, ledger, started)
            records = [resume_episode(output / "episodes" / f"{k}.json", identity(manifest, tuple(e["job"])), e["file_sha256"])
                       for k, e in ledger["dispatched"].items() if e["state"] == "recorded"]
            old.validate_freeze(manifest, header=True)
            report = summarize(manifest, records, ledger["errors"])
            report.update(manifest_sha256=value_sha(manifest), episode_files_sha256={k: e.get("file_sha256")
                          for k, e in ledger["dispatched"].items()})
            finalize_report(output, report, ledger, base=base, started=started)
            sealed = True
            return 0 if report["complete"] else 1
        finally:
            if sealed and not any("still alive" in e or "Cleanup unverified" in e for e in ledger["errors"]):
                lock.unlink()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as failure:
        print(f"Adaptive policy evaluation refused: {type(failure).__name__}: {failure}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
