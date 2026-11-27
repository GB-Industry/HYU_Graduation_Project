#!/usr/bin/env python3
"""Isolated-subprocess scaling sweep across world counts, backends, and memory limits."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.local_gpu_worker import task
from scripts.local_training_runner import GPU, GPU_LOCK, Runner, _acquire_lock, _foreign_compute, atomic_json


ANCHOR_BANK = ROOT / "outputs/macro2-research-mode-v2/cd859f6df1bc4e8dbe2f6d046daa54b7/bank.json"
STAGED20_CKPT = ROOT / "outputs/track-a-local-v1/20261124T100754Z-2c0bc45705d0/checkpoint-0000000020"
STAGED20_SHA = "79e27813192bdd9785c20ed9e4e39da27ceef83d6c46310a63cec5dbe97d79b9"
NATIVE_PYTHON = ROOT.with_name("boulder_prototype-stage6") / ".venv/bin/python"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nvidia_gpu_used_bytes() -> int:
    text = subprocess.check_output(
        ["nvidia-smi", "-i", GPU, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    return int(float(text.strip().splitlines()[0]) * 1024 * 1024)


def _worker_run(mode: str, nworld: int, out_file: Path, *, horizon: int = 32):
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / "outputs/track-a-throughput-v1/warp-cache"))
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / "outputs/track-a-throughput-v1/jax-cache"))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    import mujoco.mjx.third_party.mujoco_warp as mjwarp
    import numpy as np
    import warp as wp

    from boulder_v1 import gpu_fast_rollout as fast, gpu_learning as g
    from boulder_v1.gpu_contact_task_env import GpuContactTaskEnv
    from scripts import contact_task_worker as numeric

    if [pid for pid in _foreign_compute() if pid != os.getpid()]:
        raise RuntimeError("Foreign GPU compute active")

    bank = json.loads(ANCHOR_BANK.read_text())

    with ExitStack() as stack:
        stack.enter_context(_acquire_lock(GPU_LOCK))
        if mode == "mjwarp_direct_physics":
            gpu_model = mujoco.MjModel.from_xml_string(bank["fixture_metadata"]["mjcf_xml"])
            mw = mjwarp.put_model(gpu_model)
            naconmax, njmax = fast.recommended_pool_sizes(nworld)
            dw = mjwarp.make_data(gpu_model, nworld=nworld, naconmax=naconmax, njmax=njmax)
            start_qpos = np.asarray(bank["starts"][0]["qpos"], dtype=np.float32)
            with wp.ScopedStream(None):
                wp.copy(dw.qpos, wp.array(np.broadcast_to(start_qpos, (nworld, 32)).copy(), dtype=wp.float32))
                wp.copy(dw.eq_active, wp.zeros((nworld, gpu_model.neq), dtype=wp.uint8))
                mjwarp.forward(mw, dw)
                wp.synchronize()

                t_cap0 = time.perf_counter()
                with wp.ScopedCapture() as cap:
                    for _ in range(100):
                        mjwarp.step(mw, dw)
                capture_s = time.perf_counter() - t_cap0
                wp.capture_launch(cap.graph)
                wp.synchronize()

                samples = []
                for _ in range(8):
                    t0 = time.perf_counter()
                    wp.capture_launch(cap.graph)
                    wp.synchronize()
                    samples.append(time.perf_counter() - t0)
            med = statistics.median(samples)
            payload = dict(
                mode=mode,
                nworld=nworld,
                status="ok",
                naconmax=naconmax,
                njmax=njmax,
                capture_s=capture_s,
                scan100_median_s=med,
                world_physics_intervals_per_s=(100.0 * nworld) / med,
                vectorized_sim_calls_per_s=100.0 / med,
                simulated_s_per_wall_s=(0.2 * nworld) / med,
                peak_vram_bytes=_nvidia_gpu_used_bytes(),
            )
            atomic_json(out_file, payload)
            return

        env = GpuContactTaskEnv(
            nworld=nworld,
            bank=bank,
            tasks=[task("transfer", "LEFT_HAND")],
            split="all",
            train_only=True,
            seed=0,
            controller="task_space_reach",
            horizon_s=20.0,
        )
        env.validate_preparation()
        if nworld >= 32:
            fast.resize_warp_pools(env)
        naconmax, njmax = env._blank_data._impl.contact__geom.shape[0], env._blank_data._impl.efc__force.shape[1]

        if mode == "mjx_physics_only":
            state0 = env.reset()
            d0 = state0.data

            def scan100(d):
                def body(cur, _):
                    return env.physics(cur), None

                return jax.lax.scan(body, d, None, length=100)[0]

            t_cmp0 = time.perf_counter()
            fn = jax.jit(scan100).lower(d0).compile()
            compile_s = time.perf_counter() - t_cmp0
            jax.block_until_ready(fn(d0))
            samples = []
            for _ in range(8):
                t0 = time.perf_counter()
                out = fn(d0)
                jax.block_until_ready(out)
                samples.append(time.perf_counter() - t0)
            med = statistics.median(samples)
            mem_stats = jax.devices()[0].memory_stats() or {}
            payload = dict(
                mode=mode,
                nworld=nworld,
                status="ok",
                naconmax=naconmax,
                njmax=njmax,
                compile_s=compile_s,
                scan100_median_s=med,
                world_physics_intervals_per_s=(100.0 * nworld) / med,
                vectorized_sim_calls_per_s=100.0 / med,
                simulated_s_per_wall_s=(0.2 * nworld) / med,
                jax_peak_bytes=int(mem_stats.get("peak_bytes_in_use", 0)),
                peak_vram_bytes=_nvidia_gpu_used_bytes(),
            )
            atomic_json(out_file, payload)
            return

        if mode == "optimized_controller_rollout":
            state = env.reset()
            staged_manifest = json.loads((STAGED20_CKPT / "manifest.json").read_text())
            learner, _, _ = g.load_checkpoint(STAGED20_CKPT, expected_contracts=staged_manifest["contracts"])
            cfg = g.PPOConfig(**numeric._ppo_profile(10))
            carrier = fast.optimize_carrier(
                numeric._TrainingCarrier(type("Arrays", (), dict(jp=jp, jax=jax)), env),
                env,
                compact_pools=False,
            )
            collect, _ = g.training_kernels(carrier, horizon, cfg)
            t_cmp0 = time.perf_counter()
            collect_fn = collect.lower(state, learner).compile()
            compile_s = time.perf_counter() - t_cmp0

            state, learner, r_warm = collect_fn(state, learner)
            jax.block_until_ready(r_warm)

            rollouts = []
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                state, learner, r = collect_fn(state, learner)
                jax.block_until_ready(r)
                times.append(time.perf_counter() - t0)
                rollouts.append(r)

            total_wall = sum(times)
            total_trans = len(times) * horizon * nworld
            total_sim_s = sum(float(jp.sum(r.duration)) for r in rollouts)
            total_intervals = total_sim_s / float(env.dt)
            resets = sum(int(jp.sum(r.reset_mask)) for r in rollouts)
            succ = sum(int(jp.sum(r.success & r.reset_mask)) for r in rollouts)
            fail = sum(int(jp.sum((r.failure != 0) & r.reset_mask)) for r in rollouts)
            abort = any(bool(jp.any(r.operational_abort)) for r in rollouts)
            mem_stats = jax.devices()[0].memory_stats() or {}
            payload = dict(
                mode=mode,
                nworld=nworld,
                horizon=horizon,
                status="ok" if not abort else "operational_abort",
                naconmax=naconmax,
                njmax=njmax,
                compile_s=compile_s,
                warm_rollout_s_per_cycle=statistics.median(times),
                ppo_transitions_per_s=total_trans / total_wall,
                world_physics_intervals_per_s=total_intervals / total_wall,
                vectorized_sim_calls_per_s=(total_intervals / nworld) / total_wall,
                simulated_s_per_wall_s=total_sim_s / total_wall,
                physics_intervals_per_transition=total_intervals / total_trans,
                physically_valid_episodes_per_s=succ / total_wall,
                episode_resets=resets,
                episode_successes=succ,
                episode_failures=fail,
                operational_abort=abort,
                jax_peak_bytes=int(mem_stats.get("peak_bytes_in_use", 0)),
                peak_vram_bytes=_nvidia_gpu_used_bytes(),
            )
            atomic_json(out_file, payload)
            return

        raise ValueError(f"Unknown worker mode: {mode}")


def _run_isolated_gpu_mode(mode: str, nworld: int, per_dir: Path, *, horizon: int = 32) -> dict:
    out_file = per_dir / f"{mode}_n{nworld}.json"
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--worker-mode",
        mode,
        "--worker-nworld",
        str(nworld),
        "--horizon",
        str(horizon),
        "--worker-out",
        str(out_file),
    ]
    env = os.environ | dict(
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
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not out_file.exists():
        err = (proc.stderr or proc.stdout)[-1200:]
        is_oom = any(
            tok in err.lower()
            for tok in ("out of memory", "resource_exhausted", "cudaerror", "memory allocation", "failed to allocate")
        )
        return dict(
            mode=mode,
            nworld=nworld,
            status="oom_stopped" if is_oom else f"error_rc_{proc.returncode}",
            error_tail=err,
        )
    return json.loads(out_file.read_text())


def _run_runner_ppo(nworld: int, root: Path, *, horizon: int = 32, updates: int = 3, rollout_backend: str = "optimized") -> dict:
    runner = Runner(root=root)
    command = [sys.executable, "-B", "-m", "scripts.local_gpu_worker", "--output", "{output}"]
    env = dict(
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
    worker_cfg = dict(
        operation="train",
        reach=True,
        seed=0,
        nworld=nworld,
        updates=updates,
        rollout_horizon=horizon,
        checkpoint_every=updates,
        profile=True,
        rollout_backend=rollout_backend,
        compact_pools=(nworld >= 32) if rollout_backend == "optimized" else False,
        bank=str(ANCHOR_BANK),
        checkpoint=str(STAGED20_CKPT),
        checkpoint_state_sha256=STAGED20_SHA,
        save_all_traces=False,
        save_trace_labels=[],
        evaluation_profiles=[],
    )
    mode_label = f"{rollout_backend}_ppo_complete"
    receipt = runner.run(worker_cfg, command, runtime_s=900 if rollout_backend == "reference" else 600, env=env)
    # Inspect runs.jsonl peak gpu_used_bytes for this run_dir.
    run_id = Path(receipt["run_dir"]).name
    peak_gpu_bytes = 0
    runs_log = root / "runs.jsonl"
    if runs_log.exists():
        for line in runs_log.read_text().splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("run") == run_id and "gpu_used_bytes" in ev:
                peak_gpu_bytes = max(peak_gpu_bytes, int(ev["gpu_used_bytes"]))
    if receipt["status"] != "succeeded":
        return dict(
            mode=mode_label,
            nworld=nworld,
            status=receipt["status"],
            active_s=receipt["active_s"],
            peak_vram_bytes=peak_gpu_bytes,
            run_dir=receipt["run_dir"],
        )

    res = json.loads((Path(receipt["run_dir"]) / "result.json").read_text())
    cycles = res["timings"]["cycles"]
    warm = cycles[1:] or cycles
    transitions = sum(c["transitions"] for c in warm)
    intervals = sum(c["physics_intervals"] for c in warm)
    warm_wall = sum(c["total_s"] for c in warm)
    warm_rollout = sum(c["rollout_s"] for c in warm)
    warm_opt = sum(c["optimizer_s"] for c in warm)

    resets, succ, fail = 0, 0, 0
    events_path = Path(receipt["run_dir"]) / "events.jsonl"
    for line in events_path.read_text().splitlines():
        ev = json.loads(line)
        if ev.get("event") == "ppo_update" and ev.get("cycle", 0) >= 1:
            ts = ev.get("task_summary") or {}
            resets += int(ts.get("episode_resets", 0))
            succ += int(ev.get("success_episodes", 0))
            fail += int(ev.get("failure_episodes", 0))

    return dict(
        mode=mode_label,
        nworld=nworld,
        horizon=horizon,
        updates=updates,
        status="ok",
        run_dir=receipt["run_dir"],
        complete_job_elapsed_s=float(res["elapsed_s"]),
        complete_job_transitions_per_s=float(res["counts"]["training_interactions"]) / float(res["elapsed_s"]),
        rollout_compile_s=float(res["timings"].get("rollout_compile_s", 0.0)),
        optimizer_compile_s=float(cycles[0].get("optimizer_compile_s", 0.0)),
        warm_ppo_transitions_per_s=transitions / warm_wall,
        warm_rollout_transitions_per_s=transitions / warm_rollout,
        warm_world_physics_intervals_per_s=intervals / warm_wall,
        warm_vectorized_sim_calls_per_s=(intervals / nworld) / warm_wall,
        warm_simulated_s_per_wall_s=(intervals * 0.002) / warm_wall,
        warm_physics_intervals_per_transition=intervals / transitions,
        warm_optimizer_s_total=warm_opt,
        warm_physically_valid_episodes_per_s=succ / warm_wall,
        warm_episode_resets=resets,
        warm_episode_successes=succ,
        warm_episode_failures=fail,
        peak_vram_bytes=peak_gpu_bytes,
    )


def _run_native_cpu(workers: int, out_dir: Path) -> dict:
    if not NATIVE_PYTHON.exists():
        return dict(workers=workers, status="skipped_missing_native_venv")
    manifest_path = STAGED20_CKPT / "manifest.json"
    state_path = STAGED20_CKPT / "state.npz"
    pins = {"manifest.json": _sha256(manifest_path), "state.npz": _sha256(state_path)}
    env = os.environ | dict(
        PYTHONDONTWRITEBYTECODE="1",
        JAX_PLATFORMS="cpu",
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    procs = []
    job_dirs = []
    t0 = time.perf_counter()
    num_starts = len(json.loads(ANCHOR_BANK.read_text())["starts"])
    for i in range(workers):
        jdir = out_dir / f"w{workers}_proc{i}"
        shutil.rmtree(jdir, ignore_errors=True)
        jdir.mkdir(parents=True, exist_ok=True)
        cfg_path = jdir / "config.json"
        cfg = dict(
            operation="native",
            bank=str(ANCHOR_BANK),
            task=task("transfer", "LEFT_HAND"),
            controller="task_space_reach",
            horizon_s=20.0,
            control="closed_loop",
            checkpoint=str(STAGED20_CKPT),
            checkpoint_pins=pins,
            candidate=i % num_starts,
            policy_sampling="gaussian",
            policy_sampling_seed=9929 + i,
            runtime_s=300.0,
        )
        atomic_json(cfg_path, cfg)
        procs.append(
            subprocess.Popen(
                [str(NATIVE_PYTHON), "-B", "-m", "scripts.local_native_worker", "--config", str(cfg_path), "--output", str(jdir)],
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
        job_dirs.append(jdir)
    for proc in procs:
        _, stderr = proc.communicate(timeout=360)
        if proc.returncode != 0:
            return dict(workers=workers, status=f"error_rc_{proc.returncode}", error_tail=stderr[-800:])
    wall_s = time.perf_counter() - t0
    intervals, actor_calls, succ, phys_valid = 0, 0, 0, 0
    for jdir in job_dirs:
        rep = json.loads((jdir / "result.json").read_text())
        intervals += int(rep.get("native_intervals") or 0)
        actor_calls += int(rep.get("actor_calls") or 0)
        succ += int(bool(rep.get("task_success")))
        phys_valid += int(bool(rep.get("physical_valid")))
    return dict(
        mode="native_cpu_reach20",
        workers=workers,
        status="ok",
        wall_s=wall_s,
        native_intervals=intervals,
        actor_calls=actor_calls,
        world_physics_intervals_per_s=intervals / wall_s,
        simulated_s_per_wall_s=(intervals * 0.002) / wall_s,
        equiv_ppo_transitions_per_s=(intervals / 100.0) / wall_s,
        task_successes=succ,
        physical_valid=phys_valid,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/track-a-throughput-v1/scaling-sweep")
    parser.add_argument("--worlds", type=int, nargs="+", default=[1, 6, 12, 24, 48, 64, 128, 256, 512])
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--matched-reference", action="store_true")
    parser.add_argument("--worker-mode", type=str)
    parser.add_argument("--worker-nworld", type=int)
    parser.add_argument("--worker-out", type=Path)
    args = parser.parse_args()

    if args.worker_mode:
        _worker_run(args.worker_mode, args.worker_nworld, args.worker_out, horizon=args.horizon)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    if args.native_only:
        report_path = args.output / "scaling_report.json"
        if report_path.exists():
            results = json.loads(report_path.read_text())
        else:
            results = dict(worlds=args.worlds, horizon=args.horizon, tracks={})
        native_rows = []
        for workers in (1, 2, 4):
            nrow = _run_native_cpu(workers, args.output / "native_cpu")
            native_rows.append(nrow)
            print(f"[native_cpu w={workers}] -> {nrow.get('status')} equiv_trans/s={nrow.get('equiv_ppo_transitions_per_s')}", flush=True)
        results.setdefault("tracks", {})["native_cpu_reach20"] = native_rows
        atomic_json(report_path, results)
        print(f"Updated {report_path}", flush=True)
        return

    per_dir = args.output / "per_world"
    per_dir.mkdir(exist_ok=True)

    results = dict(worlds=args.worlds, horizon=args.horizon, tracks={})
    for mode in ("mjwarp_direct_physics", "mjx_physics_only", "optimized_controller_rollout"):
        rows = []
        for nw in args.worlds:
            row = _run_isolated_gpu_mode(mode, nw, per_dir, horizon=args.horizon)
            rows.append(row)
            print(f"[{mode} n={nw}] -> {row.get('status')} intervals/s={row.get('world_physics_intervals_per_s')}", flush=True)
            if row["status"] != "ok":
                break
        results["tracks"][mode] = rows

    ppo_rows = []
    ppo_root = args.output / "runner_ppo"
    for nw in args.worlds:
        row = _run_runner_ppo(nw, ppo_root, horizon=args.horizon, updates=3)
        ppo_rows.append(row)
        print(
            f"[optimized_ppo_complete n={nw}] -> {row.get('status')} warm_trans/s={row.get('warm_ppo_transitions_per_s')} "
            f"job_trans/s={row.get('complete_job_transitions_per_s')}",
            flush=True,
        )
        if row["status"] != "ok":
            break
    results["tracks"]["optimized_ppo_complete"] = ppo_rows

    if args.matched_reference:
        ref_rows = []
        ref_root = args.output / "runner_ppo_reference"
        for nw in [n for n in (6, 12) if n in args.worlds] or [6, 12]:
            row = _run_runner_ppo(nw, ref_root, horizon=args.horizon, updates=3, rollout_backend="reference")
            ref_rows.append(row)
            print(
                f"[reference_ppo_complete n={nw}] -> {row.get('status')} warm_trans/s={row.get('warm_ppo_transitions_per_s')} "
                f"job_trans/s={row.get('complete_job_transitions_per_s')}",
                flush=True,
            )
        results["tracks"]["reference_ppo_complete"] = ref_rows

    if not args.skip_native:
        native_rows = []
        for workers in (1, 2, 4):
            nrow = _run_native_cpu(workers, args.output / "native_cpu")
            native_rows.append(nrow)
            print(f"[native_cpu w={workers}] -> {nrow.get('status')} equiv_trans/s={nrow.get('equiv_ppo_transitions_per_s')}", flush=True)
        results["tracks"]["native_cpu_reach20"] = native_rows

    atomic_json(args.output / "scaling_report.json", results)
    print(f"Wrote {args.output / 'scaling_report.json'}", flush=True)


if __name__ == "__main__":
    main()
