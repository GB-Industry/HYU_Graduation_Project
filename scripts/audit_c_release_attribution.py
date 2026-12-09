#!/usr/bin/env python3
"""Frozen 32,768-decision loaded-release attribution on the historical Warp carrier."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import monotonic
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "boulder_prototype-c-release/outputs/c-release-user/loaded/release_loaded"
COMPLETION_SHA = "b4972577ab4bf81a1404bf16d422db74976db969b73b923b50cf33a68bb94b01"
SOURCE_SHA = "40dd41ebd07860681c3ec815f86e3c71091535612352c529f7cd9d173dd25f10"
SOURCE_COMMIT = "13a9c5cb9e5914ec205d4d84d7ba1cd9a7f870bd"
WORLDS, WIDTH, SEED, HORIZON = 24, 31, 42, 62
SEEDS = (3101, 3102, 3103)
CASES = (420, 421)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def dump(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _resolve_under_loaded(raw_path, archive_dir):
    path = Path(raw_path)
    if path.is_relative_to(archive_dir):
        resolved = path.resolve(strict=True)
    else:
        parts = path.parts
        require("release_loaded" in parts, f"Cannot relocate archive path outside release_loaded: {raw_path}")
        idx = len(parts) - 1 - parts[::-1].index("release_loaded")
        resolved = archive_dir.joinpath(*parts[idx + 1:]).resolve(strict=True)
    require(resolved.is_relative_to(archive_dir), "Archive run outside loaded release root")
    return resolved


def read_archive(target, archive_dir=ARCHIVE):
    archive_dir = Path(archive_dir).resolve(strict=True)
    completed = archive_dir / "100k/completed.json"
    require(hash_file(completed) == COMPLETION_SHA, "Loaded pilot completion pin changed")
    ledger = read_json(completed)
    inputs = {}
    for tag in ("initial", "frozen", "feedback"):
        entry = ledger[tag]
        run = _resolve_under_loaded(entry["run"], archive_dir)
        for stem in ("run", "result", "environment", "evaluation"):
            require(hash_file(run / f"{stem}.json") == entry[f"{stem}_sha256"], f"{tag} {stem} pin changed")
        inputs[tag] = (run, read_json(run / "run.json"), read_json(run / "result.json"),
                       read_json(run / "environment.json"), read_json(run / "evaluation.json"))
    run, metadata, _, _, _ = inputs["frozen"]
    src = target / "historical-source"
    src_zip = run / "source.zip"
    require(hash_file(src_zip) == SOURCE_SHA, "Historical source zip pin changed")
    source = metadata["source"]
    require(source["commit"] == SOURCE_COMMIT and source["dirty"] is False, "Not the clean historical release")
    with ZipFile(src_zip) as archive:
        entries = archive.namelist()
        require(len(entries) == len(set(entries)) and set(entries) == set(source["sha256"]), "Source inventory mismatch")
        for name in entries:
            rel = Path(name)
            require(not rel.is_absolute() and ".." not in rel.parts, "Non-local member in source zip")
            require(sha256(archive.read(name)).hexdigest() == source["sha256"][name], f"Source mismatch: {name}")
        archive.extractall(src)
    sys.path[:0] = [str(src / "src"), str(src)]
    return ledger, inputs, src, len(entries)


def audit(target, archive_dir=ARCHIVE):
    started = monotonic()
    archive_dir = Path(archive_dir).resolve(strict=True)
    ledger, archives, src, entries = read_archive(target, archive_dir=archive_dir)
    import jax
    import jax.numpy as jp
    import numpy as np
    import warp
    from boulder_v1 import c_release_env, c_release_fixture, gpu_learning as g, unified_gpu
    from boulder_v1.contact_curriculum import INTEGRATION_FIELDS
    from boulder_v1.unified_body import Variant
    from scripts import unified_learning_worker as worker

    for mod in (c_release_env, c_release_fixture, g, unified_gpu, worker):
        require(Path(mod.__file__).is_relative_to(src), f"Imported {mod.__name__} outside archive")
    warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    require(jax.default_backend() == "gpu", "This audit requires the CUDA backend")
    frozen_run, metadata, frozen_result, archived_env, frozen_eval = archives["frozen"]
    runtime = {k: version(k) for k in metadata["dependencies"]}
    require(runtime == metadata["dependencies"], "Live dependencies differ from the frozen archive")
    recipe = metadata["config"]
    stance = dict(task="release", goal_family="release_loaded", distribution="fixed", eval_bank="development")
    for tag, (_, meta, result, env_record, profiles) in archives.items():
        expected = dict(nworld=WORLDS, seed=SEED, operation="evaluate", unified_variant="directional-v1",
                        unified_layout="c_release_high_step", whole_body=stance)
        require(all(meta["config"].get(k) == v for k, v in expected.items()), f"Protocol mismatch for {tag}")
        require(result["complete"] and all(p["complete"] and not p["stats_adaptation"] and p["optimizer_updates"] == 0
                                           for p in profiles), f"Not a complete frozen evaluation: {tag}")
        require(env_record["contracts"] == archived_env["contracts"], f"Archived dev carrier differs: {tag}")
    pin = ledger["budget"]["checkpoint"]
    folder = _resolve_under_loaded(pin["path"], archive_dir)
    require(folder.is_relative_to(archive_dir) and recipe["checkpoint"] == pin["path"]
            and pin["committed_decisions"] == 32768, "Wrong archived checkpoint selection")
    manifest_path, state_path = folder / "manifest.json", folder / "state.npz"
    manifest_hash, state_hash = hash_file(manifest_path), hash_file(state_path)
    manifest = read_json(manifest_path)
    require(manifest_hash == pin["manifest_sha256"] and state_hash == pin["state_sha256"]
            == manifest["state_sha256"] == recipe["checkpoint_state_sha256"]
            and all(p["checkpoint"]["state_sha256"] == state_hash for p in frozen_eval), "Checkpoint hash mismatch")
    train_recipe = read_json(folder.parent / "run.json")["config"]
    train_result = read_json(folder.parent / "result.json")
    _, initial_meta, initial_result, _, initial_eval = archives["initial"]
    require(train_recipe["seed"] == SEED and train_recipe["initial_std"] == initial_meta["config"]["initial_std"]
            and train_recipe["max_transitions"] == 32768 and not train_recipe.get("checkpoint")
            and initial_meta["config"]["initial_policy"] is True and train_result["config"] == manifest["config"]
            == initial_result["config"] == frozen_result["config"]
            and all(p["checkpoint"].get("mode") == "seeded_initial_policy"
                    and p["checkpoint"].get("seed") == SEED and p["checkpoint"].get("state_sha256") is None
                    for p in initial_eval), "Seeded initialization is not supported by the archive")
    print("Archive, source, manifest and state pins verified; admitting historical dev batch", flush=True)

    cm, env = worker._stance_carrier(recipe["unified_layout"], Variant(recipe["unified_variant"]), stance, WORLDS, SEED)
    require(isinstance(env, c_release_env.CReleaseEnv) and (env.action_size, env.observation_size, env.horizon_steps)
            == (WIDTH, 183, HORIZON), "Unexpected release ABI")
    require(all((a[0] / "model.xml").read_bytes() == cm.xml.encode() for a in archives.values()), "Model XML differs")
    preadmission = dict(env.contracts)
    initial = env.initial()
    source_preparation = env.contracts["GPU_source_preparation_intervals"]
    identity = dict(variant=recipe["unified_variant"], layout=recipe["unified_layout"], whole_body=stance,
                    seed=SEED, nworld=WORLDS, model_sha256=cm.model_sha256, decision_dt=env.decision_dt,
                    horizon_steps=HORIZON, active_actions=WIDTH, metric_names=list(env.metric_names), matmul_precision="highest")
    live = dict(env.contracts, unified_worker=identity)
    live["GPU_source_preparation_intervals"] = preadmission["GPU_source_preparation_intervals"]
    live = json.loads(json.dumps(live, allow_nan=False))
    require(live == archived_env["contracts"], "Live development contracts differ from archive")
    trained, cfg, _ = g.load_checkpoint(folder, expected_contracts=worker.frozen_contract(manifest["contracts"], live))
    fresh = g.init_learner(env.observation_size, seed=SEED, config=cfg)
    counters = {k: int(getattr(trained, k)) for k in frozen_result["cumulative_learner_counters"]}
    require(counters == frozen_result["cumulative_learner_counters"] == train_result["cumulative_learner_counters"]
            and counters["environment_transitions"] == 32768, "Deserialized counters mismatch")
    names = tuple(env.metric_names)
    case_index = names.index("case")
    lane_cases = np.asarray(initial.task.case)
    require(not bool(jp.any(initial.done | initial.operational_abort)) and sorted(lane_cases.tolist()) == [420]*12 + [421]*12
            and np.array_equal(lane_cases, initial.episode_metrics[:, case_index]), "Dev cohort admission failed")
    for _, _, _, _, profiles in archives.values():
        for profile in profiles:
            require([r["world"] for r in profile["rows"]] == list(range(WORLDS)) and
                    [r["reset_case"] for r in profile["rows"]] == lane_cases.tolist(), "Archived lane order differs")

    def digest(tree):
        h = sha256()
        for leaf in jax.tree.leaves(tree):
            value = np.asarray(leaf)
            h.update(f"{value.dtype}:{value.shape}:".encode())
            h.update(value.tobytes())
        return h.hexdigest()

    d = initial.dynamics.data
    start_fields = dict(**{k: getattr(d, k) for k in INTEGRATION_FIELDS}, obs=initial.obs,
                        reference=initial.reference, rate=initial.rate,
                        **{f"owner_{k}": getattr(initial.dynamics, k) for k in initial.dynamics._fields[1:]},
                        **{f"task_{k}": getattr(initial.task, k) for k in initial.task._fields})
    start_hash = digest(start_fields)
    np.savez_compressed(target / "initial.npz", **start_fields, stats_count=trained.stats.count,
                        stats_mean=trained.stats.mean, stats_m2=trained.stats.m2)
    traces = {}
    for tag, (run, _, _, _, profiles) in archives.items():
        p = next(p for p in profiles if p.get("trace"))
        lane = p["trace_world"]
        with np.load(run / p["trace"], allow_pickle=False) as trace:
            delta = np.abs(np.asarray(d.qpos[lane]) - trace["qpos"][0])
        traces[tag] = dict(world=lane, qpos_max_abs_delta=float(delta.max()), qpos_exact=bool((delta == 0).all()))

    actors = dict(initial=fresh, trained=trained)
    stats = dict(empty=fresh.stats, learned=trained.stats,
                 center_only=g.ObsStats(trained.stats.count, trained.stats.mean,
                                        jp.full_like(trained.stats.m2, trained.stats.count)),
                 scale_only=trained.stats._replace(mean=jp.zeros_like(trained.stats.mean)))
    scales = {name: policy.params["log_std"] for name, policy in actors.items()}
    state_hashes = {name: digest(p) for name, p in actors.items()}
    controls = [("initial", "empty"), ("initial", "learned"), ("trained", "empty"), ("trained", "learned")]
    specs = [(a, n, "mean", None, 0) for a, n in controls]
    specs += [(a, n, "gaussian", s, k) for a, n in controls for s in scales for k in SEEDS]
    specs += [("initial", "empty", "random", s, k) for s in scales for k in SEEDS]
    specs += [("initial", "empty", "positive", None, 0)]
    for n in ("center_only", "scale_only"):
        specs += [("trained", n, "mean", None, 0)]
        specs += [("trained", n, "gaussian", "trained", k) for k in SEEDS]
    modes = worker._EVAL_MODES + worker._WITNESS_MODES

    @jax.jit
    def advance(state, policy, key, mode):
        key, draw = jax.random.split(key)
        actions = tuple(lambda m=m: worker._evaluation_action(jax, jp, g, policy, state.obs, cfg, m, draw)
                        for m in worker._EVAL_MODES)
        actions += (lambda: jp.zeros((WORLDS, WIDTH)), lambda: jp.zeros((WORLDS, WIDTH)))
        action = jax.lax.switch(mode, actions)
        after = env.step(state, jp.where(state.done[:, None], 0., action))
        data = after.dynamics.data
        valid = (~after.operational_abort.any() & jp.all(after.elapsed >= 0.)
                 & jp.all((data.eq_active == 0) | (data.eq_active == 1))
                 & jp.all(after.episode_metrics[:, case_index] == state.episode_metrics[:, case_index]))
        for value in (action, after.obs, after.reward, after.elapsed, after.episode_metrics, data.qpos, data.qvel,
                      data.time, after.dynamics.anchors):
            valid &= jp.isfinite(value).all()
        return after, key, valid, action

    def by_case(rows):
        output = {}
        for case in CASES:
            selected = [r for r in rows if r["reset_case"] == case]
            output[str(case)] = dict(successes=sum(r["success"] for r in selected), episodes=len(selected),
                                     failures=dict(sorted(Counter(str(r["failure"]) for r in selected
                                                                  if not r["success"]).items())))
        return output

    comparisons = {}
    for tag, (_, _, _, _, profiles) in archives.items():
        for p in profiles:
            mode, seed = p["profile"]["mode"], p["profile"].get("seed", 0)
            actor = "trained" if tag == "frozen" else "initial"
            norm = "learned" if tag == "frozen" and mode != "random" else "empty"
            spread = actor if mode in ("random", "gaussian") else None
            comparisons[("initial" if mode == "random" else actor, norm, mode, spread, seed)] = (tag, p["rows"])
    reports = []
    for a, n, mode, spread, seed in specs:
        policy = actors[a]._replace(stats=stats[n], params=dict(actors[a].params, log_std=scales[spread or a]))
        state, key = initial, jax.random.PRNGKey(seed)
        active = np.ones(WORLDS, dtype=bool)
        decisions, ticks, returns = np.zeros(WORLDS, int), np.zeros(WORLDS, int), np.zeros(WORLDS)
        first_action = None
        for _ in range(HORIZON):
            state, key, valid, action = advance(state, policy, key, modes.index(mode))
            valid, done, reward, elapsed = jax.device_get((valid, state.done, state.reward, state.elapsed))
            require(bool(valid), f"Operational/finite guard: {a}/{n}/{mode}/{spread}/{seed}")
            if first_action is None:
                first_action = digest(action)
            decisions[active] += 1
            ticks[active] += np.rint(elapsed[active] / env.dt).astype(int)
            returns[active] += reward[active]
            active &= ~done
            if not active.any():
                break
        require(not active.any(), f"Incomplete bounded rollout: {a}/{n}/{mode}/{spread}/{seed}")
        success, failure, terminated, metrics = jax.device_get((state.success, state.failure, state.terminated, state.episode_metrics))
        rows = [dict(world=i, reset_case=int(lane_cases[i]), success=bool(success[i]), failure=int(failure[i]),
                     terminated=bool(terminated[i]), decisions=int(decisions[i]), ticks=int(ticks[i]),
                     simulated_seconds=ticks[i].item() * env.dt, return_sum=float(returns[i]),
                     episode_metrics=dict(zip(names, metrics[i].tolist(), strict=True))) for i in range(WORLDS)]
        direct = comparisons.get((a, n, mode, spread, seed))
        parity = None
        if direct:
            tag, old = direct
            differences = [dict(world=r["world"], reset_case=r["reset_case"], archive_success=o["success"],
                                archive_failure=o["failure"], ticks_delta=r["ticks"]-round(o["simulated_seconds"]/env.dt),
                                decisions_delta=r["decisions"]-o["decisions"],
                                outcome_match=all(r[k] == o[k] for k in ("success", "failure", "terminated")))
                           for r, o in zip(rows, old, strict=True)]
            parity = dict(archive=tag, by_case=by_case(old), outcome_matches=sum(r["outcome_match"] for r in differences),
                          outcome_and_tick_matches=sum(r["outcome_match"] and r["ticks_delta"] == 0 for r in differences),
                          archive_initial_source_N=[r["episode_metrics"]["initial_source_n"] for r in old], lane_deltas=differences)
        counts = by_case(rows)
        reports.append(dict(actor=None if mode in ("random", "positive") else a,
                            observation_stats=None if mode in ("random", "positive") else n,
                            mode=mode, scale=spread, seed=seed, by_case=counts, archive_comparison=parity,
                            first_action_sha256=first_action, rows=rows))
        print(f"{len(reports):2}/{len(specs)} {a}/{n}/{mode}/{spread}/{seed}: " +
              " ".join(f"{k}={v['successes']}/{v['episodes']}" for k, v in counts.items()), flush=True)

    require(digest(start_fields) == start_hash and all(digest(p) == state_hashes[k] for k, p in actors.items())
            and hash_file(manifest_path) == manifest_hash and hash_file(state_path) == state_hash,
            "An input state changed during the audit")
    require(sum(r["archive_comparison"] is not None for r in reports) == len(comparisons) == 15,
            "Missing direct archived replay")
    dump(target / "report.json", dict(schema="c-loaded-release-attribution-v1", complete=True,
         checkpoint=dict(path=str(folder), manifest_sha256=manifest_hash, state_sha256=state_hash,
                         manifest=manifest, counters=counters, simulated_seconds=float(trained.simulated_seconds),
                         leaves_verified=len(manifest["arrays"]), learner_tree_sha256=state_hashes),
         reconstruction=dict(initial_learner_seed=SEED, initial_learner_saved=False,
                             training_run_sha256=hash_file(folder.parent / "run.json"),
                             training_result_sha256=hash_file(folder.parent / "result.json"),
                             initial_state_sha256=start_hash, archive_trace_start=traces,
                             lane_cases=lane_cases.tolist(), entry_source_N=np.asarray(initial.task.initial_load).tolist(),
                             initial_state_reused=True, stats_counts={k: float(v.count) for k, v in stats.items()},
                             normalizer_mean=np.asarray(trained.stats.mean).tolist(),
                             normalizer_variance=np.asarray(trained.stats.m2/trained.stats.count).tolist(),
                             latent_std={k: np.asarray(jp.exp(jp.clip(v, -7., .5))).tolist() for k, v in scales.items()}),
         source=dict(archive_sha256=SOURCE_SHA, commit=SOURCE_COMMIT, verified_files=entries,
                     model_sha256=cm.model_sha256, completion_sha256=COMPLETION_SHA,
                     archives={tag: {"run": str(archives[tag][0]),
                                     **{k: v for k, v in ledger[tag].items() if k.endswith("_sha256")}}
                               for tag in archives}),
         runtime=dict(dependencies=runtime, gpu=jax.devices()[0].device_kind, seconds=monotonic()-started),
         protocol=dict(worlds=WORLDS, action_width=WIDTH, physics_dt=env.dt, decision_dt=env.decision_dt,
                       rng_shape=[WORLDS, WIDTH], evaluation_seeds=SEEDS, max_decisions_per_lane=HORIZON,
                       max_evaluation_decisions=WORLDS*HORIZON*len(specs), profiles=len(specs),
                       source_preparation_intervals=source_preparation,
                       actual_evaluation_decisions=sum(row["decisions"] for p in reports for row in p["rows"]),
                       actual_evaluation_intervals=sum(row["ticks"] for p in reports for row in p["rows"]),
                       training_decisions=0, optimizer_updates=0, stats_adaptation=False), profiles=reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Fresh direct child of outputs/c-release-attribution")
    parser.add_argument("--archive-dir", type=Path, default=None,
                        help="Optional relocated release_loaded archive directory")
    args = parser.parse_args()
    output = ROOT / "outputs/c-release-attribution"
    target = (output / args.name).resolve()
    if not output.resolve().is_relative_to(ROOT) or target.parent != output.resolve():
        parser.error("Use a fresh direct child of the local output root")
    archive_dir = args.archive_dir or Path(os.environ.get("BOULDER_C_RELEASE_LOADED_ARCHIVE", str(ARCHIVE)))
    target.mkdir(parents=True, exist_ok=False)
    sys.dont_write_bytecode = True
    os.environ.update(JAX_PLATFORMS="cuda", JAX_DEFAULT_MATMUL_PRECISION="highest",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", WARP_CACHE_PATH=str(output / "warp-cache"),
                      JAX_COMPILATION_CACHE_DIR=str(output / "jax-cache"), CUDA_CACHE_PATH=str(output / "cuda-cache"),
                      BOULDER_LOCAL_CACHE_ROOT=str(output))
    audit(target, archive_dir=archive_dir)


if __name__ == "__main__":
    main()
