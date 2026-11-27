#!/usr/bin/env python3
"""End-to-end validation of genuine PPO learning, checkpoint restore, hybrid grip, and reverse curriculum."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from boulder_v1.tensorboard_logger import read_tfevents
from scripts.local_training_runner import Runner, atomic_json


ANCHOR_BANK = ROOT / "outputs/macro2-research-mode-v2/cd859f6df1bc4e8dbe2f6d046daa54b7/bank.json"
HELDOUT_BANK = ROOT / "outputs/track-a-local-v1/20261124T125532Z-79e87b336f73/bank.json"
STAGED20_CKPT = ROOT / "outputs/track-a-local-v1/20261124T100754Z-2c0bc45705d0/checkpoint-0000000020"
STAGED20_SHA = "79e27813192bdd9785c20ed9e4e39da27ceef83d6c46310a63cec5dbe97d79b9"
REACH20_00_CKPT = ROOT / "outputs/macro2-research-mode-v2/2755c3f2b5ea4994926d178eeefccdcf/checkpoint-0000000000"
REACH20_00_SHA = "c8460a1de900a771688d3240330b2d22369aec1299d251e2861c46fe3e7a59a6"


def _worker_env() -> dict:
    return dict(
        PYTHONDONTWRITEBYTECODE="1",
        JAX_PLATFORMS="cuda",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_DEFAULT_MATMUL_PRECISION="highest",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        WARP_CACHE_PATH=str(ROOT / "outputs/track-a-throughput-v1/warp-cache"),
        JAX_COMPILATION_CACHE_DIR=str(ROOT / "outputs/track-a-throughput-v1/jax-cache"),
    )


def _inspect_train_run(run_dir: Path) -> dict:
    res = json.loads((run_dir / "result.json").read_text())
    updates = []
    events = (run_dir / "events.jsonl").read_text().splitlines()
    for line in events:
        ev = json.loads(line)
        if ev.get("event") == "ppo_update":
            updates.append(ev)
    tb_files = sorted((run_dir / "tb").glob("events.out.tfevents.*"))
    tb_records = read_tfevents(tb_files[0]) if tb_files else []
    tb_tags = sorted({t for rec in tb_records for t in rec["scalars"]})
    all_finite = True
    for u in updates:
        om = u["optimizer_metrics"]
        vals = [u["mean_reward"], om["policy_loss"], om["value_loss"], om["proposal_kl"], om["gradient_norm"], om["loss"]]
        if any(v is None or not math.isfinite(float(v)) for v in vals):
            all_finite = False
    return dict(
        run_dir=str(run_dir),
        status=res["status"],
        complete=res["complete"],
        elapsed_s=res["elapsed_s"],
        rollout_backend=res.get("rollout_backend"),
        counts=res["counts"],
        cumulative_learner_counters=res["cumulative_learner_counters"],
        fresh_learner_counter_deltas=res["fresh_learner_counter_deltas"],
        final_checkpoint=res["final_checkpoint"],
        update_count=len(updates),
        all_update_scalars_finite=all_finite,
        mean_reward_first=updates[0]["mean_reward"] if updates else None,
        mean_reward_last=updates[-1]["mean_reward"] if updates else None,
        mean_kl=sum(u["optimizer_metrics"]["proposal_kl"] for u in updates) / len(updates) if updates else None,
        tb_event_count=len(tb_records),
        tb_tag_count=len(tb_tags),
        tb_sample_tags=tb_tags[:12],
        cycles=res.get("timings", {}).get("cycles", []),
        last_task_summary=updates[-1].get("task_summary") if updates else None,
    )


def _inspect_eval_run(run_dir: Path) -> dict:
    res = json.loads((run_dir / "result.json").read_text())
    profiles = {}
    for f in sorted(run_dir.glob("*.json")):
        if f.name in ("run.json", "result.json", "latest.json", "progress.json", "environment.json", "curriculum.json"):
            continue
        doc = json.loads(f.read_text())
        if "rows" not in doc:
            continue
        rows = doc["rows"]
        dists = [float(r["target_distance_m"]) for r in rows]
        profiles[doc["profile"]["label"]] = dict(
            n=len(rows),
            task_successes=sum(int(bool(r["task_success"])) for r in rows),
            physical_valid=sum(int(bool(r["physical_valid"])) for r in rows),
            released=sum(int(bool(r["source_separated"])) for r in rows),
            attached=sum(int(bool(r["target_acquired"])) for r in rows),
            min_distance_m=min(dists),
            mean_distance_m=sum(dists) / len(dists),
            mean_stabilization_window_s=sum(float(r["task_window_s"]) for r in rows) / len(rows),
        )
    return dict(run_dir=str(run_dir), elapsed_s=res["elapsed_s"], profiles=profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/track-a-throughput-v1/learning-validation",
    )
    parser.add_argument("--large-worlds", type=int, default=48)
    parser.add_argument("--large-horizon", type=int, default=32)
    parser.add_argument("--large-updates", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-B", "-m", "scripts.local_gpu_worker", "--output", "{output}"]
    env = _worker_env()
    runner = Runner(root=args.output / "runs")
    report = {}

    # 1a. Continuous staged20 PPO at nworld=12, H=64, U=8 (6,144 transitions, 8 PPO epochs/cycles)
    cfg_n12 = dict(
        operation="train",
        reach=True,
        seed=0,
        nworld=12,
        updates=8,
        rollout_horizon=64,
        checkpoint_every=4,
        profile=True,
        rollout_backend="optimized",
        bank=str(ANCHOR_BANK),
        checkpoint=str(STAGED20_CKPT),
        checkpoint_state_sha256=STAGED20_SHA,
        save_all_traces=False,
        save_trace_labels=[],
        evaluation_profiles=[],
    )
    r_n12 = runner.run(cfg_n12, cmd, runtime_s=900, env=env)
    if r_n12["status"] != "succeeded":
        raise RuntimeError(f"continuous n12 failed: {r_n12}")
    info_n12 = _inspect_train_run(Path(r_n12["run_dir"]))
    report["continuous_n12_6144"] = info_n12

    # 1b. Fresh-process checkpoint restore (+2 updates)
    cfg_n12_res = dict(
        cfg_n12,
        updates=2,
        checkpoint=info_n12["final_checkpoint"],
        checkpoint_state_sha256=json.loads((Path(r_n12["run_dir"]) / "latest.json").read_text())["state_sha256"],
    )
    r_n12_res = runner.run(cfg_n12_res, cmd, runtime_s=600, env=env)
    if r_n12_res["status"] != "succeeded":
        raise RuntimeError(f"continuous n12 resume failed: {r_n12_res}")
    info_n12_res = _inspect_train_run(Path(r_n12_res["run_dir"]))
    report["continuous_n12_resume_1536"] = info_n12_res

    # Frozen evaluations of restored continuous policy on anchor & heldout
    eval_profiles = [
        {"label": "gaussian-9929", "mode": "gaussian", "seed": 9929},
        {"label": "gaussian-10459", "mode": "gaussian", "seed": 10459},
        {"label": "gaussian-12547", "mode": "gaussian", "seed": 12547},
    ]
    resumed_ckpt = info_n12_res["final_checkpoint"]
    resumed_sha = json.loads((Path(r_n12_res["run_dir"]) / "latest.json").read_text())["state_sha256"]
    report["continuous_n12_eval"] = {}
    for bname, bpath in (("anchor", ANCHOR_BANK), ("heldout", HELDOUT_BANK)):
        ev = runner.run(
            dict(
                operation="evaluate",
                reach=True,
                seed=0,
                nworld=6,
                rollout_backend="optimized",
                bank=str(bpath),
                checkpoint=resumed_ckpt,
                checkpoint_state_sha256=resumed_sha,
                profiles=eval_profiles,
            ),
            cmd,
            runtime_s=600,
            env=env,
        )
        if ev["status"] != "succeeded":
            raise RuntimeError(f"eval continuous {bname} failed: {ev}")
        report["continuous_n12_eval"][bname] = _inspect_eval_run(Path(ev["run_dir"]))

    # 2. High-throughput larger-batch matched transition budget
    cfg_large = dict(
        operation="train",
        reach=True,
        seed=0,
        nworld=args.large_worlds,
        updates=args.large_updates,
        rollout_horizon=args.large_horizon,
        checkpoint_every=args.large_updates,
        profile=True,
        rollout_backend="optimized",
        compact_pools=True,
        bank=str(ANCHOR_BANK),
        checkpoint=str(STAGED20_CKPT),
        checkpoint_state_sha256=STAGED20_SHA,
        save_all_traces=False,
        save_trace_labels=[],
        evaluation_profiles=[],
    )
    r_large = runner.run(cfg_large, cmd, runtime_s=900, env=env)
    if r_large["status"] != "succeeded":
        raise RuntimeError(f"large batch failed: {r_large}")
    info_large = _inspect_train_run(Path(r_large["run_dir"]))
    report["continuous_large_matched"] = info_large
    large_ckpt = info_large["final_checkpoint"]
    large_sha = json.loads((Path(r_large["run_dir"]) / "latest.json").read_text())["state_sha256"]
    report["continuous_large_eval"] = {}
    for bname, bpath in (("anchor", ANCHOR_BANK), ("heldout", HELDOUT_BANK)):
        ev = runner.run(
            dict(
                operation="evaluate",
                reach=True,
                seed=0,
                nworld=6,
                rollout_backend="optimized",
                bank=str(bpath),
                checkpoint=large_ckpt,
                checkpoint_state_sha256=large_sha,
                profiles=eval_profiles,
            ),
            cmd,
            runtime_s=600,
            env=env,
        )
        if ev["status"] != "succeeded":
            raise RuntimeError(f"eval large {bname} failed: {ev}")
        report["continuous_large_eval"][bname] = _inspect_eval_run(Path(ev["run_dir"]))

    # 3. Hybrid categorical-grip Reach20 PPO + fresh-process restore + frozen hybrid eval
    cfg_hyb = dict(
        operation="train",
        reach=True,
        seed=0,
        nworld=12,
        updates=4,
        rollout_horizon=32,
        checkpoint_every=2,
        hybrid_grip=True,
        profile=True,
        rollout_backend="optimized",
        bank=str(ANCHOR_BANK),
        checkpoint=str(STAGED20_CKPT),
        checkpoint_state_sha256=STAGED20_SHA,
        save_all_traces=False,
        save_trace_labels=[],
        evaluation_profiles=[],
    )
    r_hyb = runner.run(cfg_hyb, cmd, runtime_s=600, env=env)
    if r_hyb["status"] != "succeeded":
        raise RuntimeError(f"hybrid failed: {r_hyb}")
    info_hyb = _inspect_train_run(Path(r_hyb["run_dir"]))
    report["hybrid_n12"] = info_hyb

    hyb_sha = json.loads((Path(r_hyb["run_dir"]) / "latest.json").read_text())["state_sha256"]
    cfg_hyb_res = dict(
        cfg_hyb,
        updates=2,
        checkpoint=info_hyb["final_checkpoint"],
        checkpoint_state_sha256=hyb_sha,
        evaluation_profiles=[
            {"label": "hybrid-9929", "mode": "hybrid", "seed": 9929},
            {"label": "hybrid-mean", "mode": "hybrid_mean"},
        ],
    )
    r_hyb_res = runner.run(cfg_hyb_res, cmd, runtime_s=600, env=env)
    if r_hyb_res["status"] != "succeeded":
        raise RuntimeError(f"hybrid resume failed: {r_hyb_res}")
    report["hybrid_n12_resume"] = _inspect_train_run(Path(r_hyb_res["run_dir"]))
    report["hybrid_n12_eval"] = _inspect_eval_run(Path(r_hyb_res["run_dir"]))

    # 4. Reverse curriculum Reach20 PPO (reverse_stage=0, nworld=4, H=32, U=4) + cold eval
    cfg_rev = dict(
        operation="train",
        reach=True,
        seed=0,
        nworld=4,
        updates=4,
        rollout_horizon=32,
        checkpoint_every=2,
        reverse_stage=0,
        reverse_probability=0.75,
        profile=True,
        rollout_backend="optimized",
        bank=str(ANCHOR_BANK),
        checkpoint=str(REACH20_00_CKPT),
        checkpoint_state_sha256=REACH20_00_SHA,
        save_all_traces=False,
        save_trace_labels=[],
        evaluation_profiles=[{"label": "reverse-cold-9929", "mode": "gaussian", "seed": 9929}],
    )
    r_rev = runner.run(cfg_rev, cmd, runtime_s=900, env=env)
    if r_rev["status"] != "succeeded":
        raise RuntimeError(f"reverse failed: {r_rev}")
    info_rev = _inspect_train_run(Path(r_rev["run_dir"]))
    info_rev["curriculum"] = json.loads((Path(r_rev["run_dir"]) / "curriculum.json").read_text())
    info_rev["cold_eval"] = _inspect_eval_run(Path(r_rev["run_dir"]))
    report["reverse_stage0_n4"] = info_rev

    atomic_json(args.output / "learning_validation_report.json", report)
    print(f"Wrote {args.output / 'learning_validation_report.json'}", flush=True)


if __name__ == "__main__":
    main()
