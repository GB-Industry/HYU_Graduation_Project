#!/usr/bin/env python3
"""Run bounded Track A experiments on a host you already control. No cloud API."""
import argparse
import json
from pathlib import Path
import sys

from scripts.local_training_runner import REPO, Runner, atomic_json


def measurement(run):
    receipt = json.loads((run/"result.json").read_text())
    timing = receipt["timings"]
    cycles = timing["cycles"][1:] or timing["cycles"]
    transitions = sum(c["transitions"] for c in cycles)
    intervals = sum(c["physics_intervals"] for c in cycles)
    rollout = sum(c["rollout_s"] for c in cycles)
    total = sum(c["total_s"] for c in cycles)
    if intervals <= transitions:
        return dict(stop="Degenerate rollout: at most one physics interval per transition",
                    completed_cycles=len(timing["cycles"]), timing=timing)
    return dict(physics_intervals_per_rollout_s=intervals/rollout,
        physics_intervals_per_transition=intervals/transitions,
        ppo_transitions_per_rollout_s=transitions/rollout, ppo_transitions_per_update_s=transitions/total,
        whole_job_transitions_per_s=receipt["counts"]["training_interactions"]/receipt["elapsed_s"],
        warm_zero_physics_intervals_per_s=timing["warm_zero_physics_intervals"]/timing["warm_zero_step_s"],
        completed_cycles=len(timing["cycles"]), timing=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--runtime-s", type=float, default=1800, help="Per job cap; sweep also obeys aggregate cap")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--worlds", type=int, nargs="+")
    parser.add_argument("--benchmark-evaluate", action="store_true",
                        help="Also time one small frozen eval per completed continuous-policy shape")
    parser.add_argument("--rollout-backend", choices=("optimized", "reference"),
                        help="Override rollout engine backend (defaults to config or optimized)")
    args = parser.parse_args()
    root = args.root.resolve()
    if (REPO/"track_a_package_manifest.json").exists():
        from scripts.pack_track_a import verify_package
        verify_package(REPO)
        if root.is_relative_to(REPO):
            parser.error("Use a run directory outside the verified package")
    if args.runtime_s <= 0:
        parser.error("Runtime must be positive")
    doc = json.loads(args.config.read_text())
    if doc.get("readiness") == "blocked":
        parser.error(doc["blocker"])
    config = dict(doc["worker"])
    if args.rollout_backend is not None:
        config["rollout_backend"] = args.rollout_backend
    else:
        config.setdefault("rollout_backend", "optimized")
    if args.resume:
        if config["operation"] != "train" or args.benchmark:
            parser.error("Continuation requires a single training configuration")
        config.update(checkpoint=str(args.resume.resolve()))
        config.pop("checkpoint_state_sha256", None)
    runner = Runner(root=root)
    command = [sys.executable, "-B", "-m", "scripts.local_gpu_worker", "--output", "{output}"]
    env = dict(PYTHONDONTWRITEBYTECODE="1", JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_DEFAULT_MATMUL_PRECISION="highest",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.update(WARP_CACHE_PATH=str(root/"warp-cache"), JAX_COMPILATION_CACHE_DIR=str(root/"jax-cache"))
    if not args.benchmark:
        if args.worlds:
            if len(args.worlds) != 1:
                parser.error("A single run needs exactly one world count")
            config["nworld"] = args.worlds[0]
        result = runner.run(config, command, runtime_s=args.runtime_s, env=env)
        print(json.dumps(result), flush=True)
        return int(result["status"] != "succeeded")

    bench = doc["benchmark"]
    worlds = args.worlds or bench["worlds"]
    if worlds != sorted(set(worlds)) or any(not 1 <= n <= 4096 for n in worlds):
        parser.error("Unique increasing world counts, 1..4096; 8192 is outside this backend's limits")
    remaining = min(14400, bench.get("total_active_s", 10800))
    if remaining <= 0:
        parser.error("Benchmark total must be positive")
    previous, summaries = None, []
    for count in worlds:
        if remaining < 180:
            break
        worker = dict(config, operation="train", nworld=count, profile=True, updates=bench["updates"],
            rollout_horizon=bench["rollout_horizon"], checkpoint_every=bench["updates"], save_all_traces=False,
            save_trace_labels=[], evaluation_profiles=[])
        # Compare the same cold task/horizon and algorithm; world count necessarily changes batch size.
        result = runner.run(worker, command, runtime_s=min(args.runtime_s, remaining-45), env=env)
        remaining -= result["active_s"]
        run = Path(result["run_dir"])
        row = dict(nworld=count, receipt=result)
        if result["status"] == "succeeded":
            row.update(measurement(run))
            if "stop" in row:
                summaries.append(row)
                atomic_json(run/"scaling.json", summaries)
                print(json.dumps(row), flush=True)
                break
            with (root/"runs.jsonl").open() as stream:
                samples = [s for line in stream if (s := json.loads(line)).get("run") == run.name and s["event"] == "sample"]
            if samples:
                row["peak_sampled_vram_fraction"] = max(s["gpu_used_bytes"]/s["gpu_total_bytes"] for s in samples)
                row["peak_sampled_rss_bytes"] = max(s["rss_bytes"] for s in samples)
            rate = row["ppo_transitions_per_update_s"]
            if row.get("peak_sampled_vram_fraction", 1.) >= .78:
                row["stop"] = "VRAM headroom"
            elif previous is not None and rate < previous*1.1:
                row["stop"] = "throughput gain below 10 percent"
            previous = rate
            if args.benchmark_evaluate and remaining >= 180 and not config.get("hybrid_grip"):
                trained = json.loads((run/"result.json").read_text())
                evaluation = dict(config, operation="evaluate", nworld=6, checkpoint=trained["final_checkpoint"],
                    profile=False, save_all_traces=False, save_trace_labels=[],
                    profiles=[dict(label="scaling-evaluation", mode="gaussian", seed=24001)])
                evaluation.pop("checkpoint_state_sha256", None)
                ev = runner.run(evaluation, command, runtime_s=min(args.runtime_s, remaining-45), env=env)
                remaining -= ev["active_s"]
                row["evaluation_receipt"] = ev
                row["effective_transitions_per_s_including_eval"] = (trained["counts"]["training_interactions"] /
                    (result["active_s"]+ev["active_s"])) if ev["status"] == "succeeded" else None
                if ev["status"] != "succeeded":
                    row["stop"] = "evaluation did not complete"
        else:
            row["stop"] = "failed or interrupted workload; retain evidence"
        summaries.append(row)
        atomic_json(run/"scaling.json", summaries)
        print(json.dumps(row), flush=True)
        if "stop" in row:
            break
    return int(not any("ppo_transitions_per_update_s" in s for s in summaries))


if __name__ == "__main__":
    sys.exit(main())
