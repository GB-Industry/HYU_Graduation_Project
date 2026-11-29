#!/usr/bin/env python3
"""User-operated Track A training, monitoring, evaluation, and video rendering CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.local_training_runner import GPU, atomic_json


BANKS = {
    "anchor": "outputs/macro2-research-mode-v2/cd859f6df1bc4e8dbe2f6d046daa54b7/bank.json",
    "heldout": "outputs/track-a-local-v1/20261124T125532Z-79e87b336f73/bank.json",
    "lateral": "outputs/macro2-research-mode-v2/6d59e0d1c8094348a0c931b10e041a66/bank.json",
    "validation": "outputs/macro2-research-mode-v2/de864bba32204cef9d3f5ec120c292e6/bank.json",
}

STAGED20_CKPT = "outputs/track-a-local-v1/20261124T100754Z-2c0bc45705d0/checkpoint-0000000020"
STAGED20_SHA = "79e27813192bdd9785c20ed9e4e39da27ceef83d6c46310a63cec5dbe97d79b9"
REACH20_00_CKPT = "outputs/macro2-research-mode-v2/2755c3f2b5ea4994926d178eeefccdcf/checkpoint-0000000000"
REACH20_00_SHA = "c8460a1de900a771688d3240330b2d22369aec1299d251e2861c46fe3e7a59a6"
NN32_CKPT = "outputs/macro2-research-mode-v2/9b0307fc56c54b3aafb95a1c0d154d72/checkpoint-0000000032"
NN32_SHA = "86b9d99a35c39a56b2690fc20d380487b311e7b1ae144407e248a2deceaa97df"

UNIFIED_TRAIN_LAYOUTS = ("compact_anchor", "wide")
UNIFIED_EVAL_LAYOUTS = (*UNIFIED_TRAIN_LAYOUTS, "asymmetric_high_step")
UNIFIED_LIMBS = ("LEFT_HAND", "RIGHT_HAND")
UNIFIED_TRACE = "unified-trace.npz"


@dataclass(frozen=True)
class PresetSpec:
    name: str
    description: str
    worker: dict


PRESETS = {
    "reach20_continuous": PresetSpec(
        name="reach20_continuous",
        description="Teacher-free Reach20 PPO continuation from staged20 (nworld=12, H=64).",
        worker={
            "operation": "train",
            "reach": True,
            "seed": 0,
            "nworld": 12,
            "updates": 8,
            "rollout_horizon": 64,
            "checkpoint_every": 4,
            "rollout_backend": "optimized",
            "bank": BANKS["anchor"],
            "checkpoint": STAGED20_CKPT,
            "checkpoint_state_sha256": STAGED20_SHA,
            "save_all_traces": False,
            "save_trace_labels": [],
            "evaluation_profiles": [],
        },
    ),
    "reach20_high_throughput": PresetSpec(
        name="reach20_high_throughput",
        description="High-throughput Reach20 PPO with compact Warp pools (nworld=128, H=32).",
        worker={
            "operation": "train",
            "reach": True,
            "seed": 0,
            "nworld": 128,
            "updates": 8,
            "rollout_horizon": 32,
            "checkpoint_every": 4,
            "rollout_backend": "optimized",
            "compact_pools": True,
            "bank": BANKS["anchor"],
            "checkpoint": STAGED20_CKPT,
            "checkpoint_state_sha256": STAGED20_SHA,
            "save_all_traces": False,
            "save_trace_labels": [],
            "evaluation_profiles": [],
        },
    ),
    "reach20_hybrid": PresetSpec(
        name="reach20_hybrid",
        description="Categorical-grip hybrid policy PPO initialized from staged20.",
        worker={
            "operation": "train",
            "reach": True,
            "seed": 0,
            "nworld": 12,
            "updates": 4,
            "rollout_horizon": 32,
            "checkpoint_every": 2,
            "hybrid_grip": True,
            "rollout_backend": "optimized",
            "bank": BANKS["anchor"],
            "checkpoint": STAGED20_CKPT,
            "checkpoint_state_sha256": STAGED20_SHA,
            "save_all_traces": False,
            "save_trace_labels": [],
            "evaluation_profiles": [{"label": "hybrid-24001", "mode": "hybrid", "seed": 24001}],
        },
    ),
    "reach20_reverse": PresetSpec(
        name="reach20_reverse",
        description="Positive-state initialized reverse curriculum Reach20 PPO.",
        worker={
            "operation": "train",
            "reach": True,
            "seed": 0,
            "nworld": 4,
            "updates": 4,
            "rollout_horizon": 32,
            "checkpoint_every": 2,
            "reverse_stage": 0,
            "reverse_probability": 0.75,
            "rollout_backend": "optimized",
            "bank": BANKS["anchor"],
            "checkpoint": REACH20_00_CKPT,
            "checkpoint_state_sha256": REACH20_00_SHA,
            "save_all_traces": False,
            "save_trace_labels": [],
            "evaluation_profiles": [],
        },
    ),
    "release12_eval": PresetSpec(
        name="release12_eval",
        description="Frozen NN32 12-second release evaluation baseline check.",
        worker={
            "operation": "evaluate",
            "reach": False,
            "seed": 0,
            "nworld": 6,
            "rollout_backend": "optimized",
            "bank": BANKS["anchor"],
            "checkpoint": NN32_CKPT,
            "checkpoint_state_sha256": NN32_SHA,
            "profiles": [
                {"label": "gaussian-1103", "mode": "gaussian", "seed": 1103},
                {"label": "random-1103", "mode": "random", "seed": 1103},
                {"label": "mean", "mode": "mean"},
            ],
        },
    ),
}

for _name, _variant in (
    ("unified_attach_a_v1", "track-a-v1"),
    ("unified_attach_b_v1", "body-v1"),
    ("unified_attach_c_v1", "directional-v1"),
):
    PRESETS[_name] = PresetSpec(
        name=_name,
        description=f"Experimental unified attachment PPO from scratch ({_variant}, nworld=12, H=16).",
        worker=dict(
            operation="train",
            task="attachment",
            unified_variant=_variant,
            unified_layout="compact_anchor",
            limb="LEFT_HAND",
            seed=0,
            nworld=12,
            updates=4,
            rollout_horizon=16,
            checkpoint_every=2,
            rollout_backend="optimized",
            save_all_traces=False,
            save_trace_labels=[],
            evaluation_profiles=[],
        ),
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_repo_path(path_or_alias: str, aliases: dict[str, str] | None = None) -> Path:
    if aliases and path_or_alias in aliases:
        p = Path(aliases[path_or_alias])
    else:
        p = Path(path_or_alias)
    return (p if p.is_absolute() else (ROOT / p)).resolve()


def _worker_env(run_root: Path) -> dict[str, str]:
    warp_cache = run_root / "warp-cache"
    jax_cache = run_root / "jax-cache"
    warp_cache.mkdir(parents=True, exist_ok=True)
    jax_cache.mkdir(parents=True, exist_ok=True)
    return dict(
        PYTHONDONTWRITEBYTECODE="1",
        JAX_PLATFORMS="cuda",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_DEFAULT_MATMUL_PRECISION="highest",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        WARP_CACHE_PATH=str(warp_cache),
        JAX_COMPILATION_CACHE_DIR=str(jax_cache),
    )


def _unified_task_config(args, source: dict) -> dict:
    limb = getattr(args, "limb", None)
    if not source.get("unified_variant"):
        if args.unified_layout is not None or limb is not None:
            raise ValueError("--unified-layout and --limb require a unified attachment run")
        return {}
    if args.bank is not None:
        raise ValueError("--bank is not supported for unified attachment")
    if args.rollout_backend == "reference":
        raise ValueError("Unified attachment requires the optimized rollout backend")
    return dict(
        task=source["task"],
        unified_variant=source["unified_variant"],
        unified_layout=args.unified_layout or source["unified_layout"],
        limb=limb or source["limb"],
    )


def build_worker_config(args) -> dict:
    spec = PRESETS[args.preset]
    cfg = json.loads(json.dumps(spec.worker))
    unified = _unified_task_config(args, cfg)
    if unified:
        cfg.update(unified)
    else:
        cfg["bank"] = str(_resolve_repo_path(args.bank or cfg["bank"], BANKS))
    if cfg.get("checkpoint"):
        cfg["checkpoint"] = str(_resolve_repo_path(cfg["checkpoint"]))
    if args.resume:
        ckpt = Path(args.resume).resolve()
        state_npz = ckpt / "state.npz"
        if not state_npz.is_file():
            raise FileNotFoundError(f"Resume checkpoint missing state.npz: {ckpt}")
        cfg["checkpoint"] = str(ckpt)
        cfg["checkpoint_state_sha256"] = _sha256(state_npz)
    if args.worlds is not None:
        cfg["nworld"] = int(args.worlds)
        if cfg["nworld"] >= 32:
            cfg["compact_pools"] = True
    if args.horizon is not None:
        cfg["rollout_horizon"] = int(args.horizon)
    if args.updates is not None:
        cfg["updates"] = int(args.updates)
        cfg.pop("max_transitions", None)
    elif args.transitions is not None:
        cfg.pop("updates", None)
        cfg["max_transitions"] = int(args.transitions)
    if args.checkpoint_every is not None:
        cfg["checkpoint_every"] = int(args.checkpoint_every)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.rollout_backend is not None:
        cfg["rollout_backend"] = args.rollout_backend
    return cfg


def _latest_run_dir(run_root: Path) -> Path | None:
    if not run_root.exists():
        return None
    candidates = [
        p
        for p in run_root.iterdir()
        if p.is_dir() and p.name not in ("warp-cache", "jax-cache", "evals", "renders") and (p / "run.json").exists()
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _find_worker_pids(run_dir: Path | None = None) -> list[int]:
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        except OSError:
            continue
        if "scripts.local_gpu_worker" not in parts:
            continue
        if run_dir is None or str(run_dir) in parts or str(run_dir.resolve()) in parts:
            pids.append(int(entry.name))
    return sorted(pids)


def _gpu_status() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                GPU,
                "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        name, used, free, total, util, temp = [x.strip() for x in out.split(",")]
        apps = subprocess.check_output(
            ["nvidia-smi", "-i", GPU, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return dict(
            name=name,
            memory_used_mib=float(used),
            memory_free_mib=float(free),
            memory_total_mib=float(total),
            utilization_percent=float(util),
            temperature_c=float(temp),
            compute_apps=apps.splitlines() if apps else [],
        )
    except Exception as exc:
        return dict(error=str(exc))


def _tmux_session_alive(name: str | None) -> bool:
    if not name or not shutil.which("tmux"):
        return False
    res = subprocess.run(["tmux", "has-session", "-t", name], capture_output=True)
    return res.returncode == 0


def cmd_presets(_args) -> int:
    rows = []
    for name, spec in PRESETS.items():
        rows.append(dict(name=name, description=spec.description, default_worker=spec.worker))
    print(json.dumps(rows, indent=2))
    return 0


def _check_packaged_run_root(run_root: Path) -> None:
    if (ROOT / "track_a_package_manifest.json").exists():
        from scripts.pack_track_a import verify_package

        verify_package(ROOT)
        if run_root.resolve().is_relative_to(ROOT):
            raise ValueError("Use a --run-root outside the verified package directory")


def _execute_runner_job(run_root: Path, cfg: dict, runtime_s: float) -> dict:
    from scripts.local_training_runner import Runner

    runner = Runner(root=run_root)
    command = [sys.executable, "-B", "-m", "scripts.local_gpu_worker", "--output", "{output}"]
    env = _worker_env(run_root)
    receipt = runner.run(cfg, command, runtime_s=runtime_s, env=env)
    return receipt


def cmd_start(args) -> int:
    run_root = Path(args.run_root).resolve()
    _check_packaged_run_root(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    cfg = build_worker_config(args)
    job_file = run_root / "pending_job.json"
    atomic_json(job_file, dict(worker=cfg, runtime_s=float(args.runtime_s), preset=args.preset))

    session = args.session_name or f"track-a-{run_root.name}"
    meta = dict(
        preset=args.preset,
        run_root=str(run_root),
        tmux_session=session if args.tmux else None,
        worker=cfg,
        tensorboard_cmd=f"tensorboard --logdir {shlex.quote(str(run_root))}",
    )
    atomic_json(run_root / "session_meta.json", meta)

    if args.tmux:
        if not shutil.which("tmux"):
            raise RuntimeError("tmux executable not found on PATH")
        if _tmux_session_alive(session):
            raise RuntimeError(f"tmux session '{session}' already exists; stop it or pass --session-name")
        log_file = run_root / "tmux-runner.log"
        inner = (
            f"cd {shlex.quote(str(ROOT))} && "
            f"{shlex.quote(sys.executable)} -B {shlex.quote(str(Path(__file__).resolve()))} "
            f"_exec --run-root {shlex.quote(str(run_root))} --job-json {shlex.quote(str(job_file))} "
            f"2>&1 | tee -a {shlex.quote(str(log_file))}"
        )
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "bash", "-lc", inner], check=True)
        print(
            json.dumps(
                dict(
                    status="launched_tmux",
                    tmux_session=session,
                    run_root=str(run_root),
                    log_file=str(log_file),
                    attach_cmd=f"tmux attach -t {session}",
                    status_cmd=f"{sys.executable} -B scripts/train_track_a.py status --run-root {run_root}",
                    stop_cmd=f"{sys.executable} -B scripts/train_track_a.py stop --run-root {run_root}",
                    tensorboard_cmd=meta["tensorboard_cmd"],
                ),
                indent=2,
            )
        )
        return 0

    receipt = _execute_runner_job(run_root, cfg, float(args.runtime_s))
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["status"] == "succeeded" else 1


def cmd_exec(args) -> int:
    run_root = Path(args.run_root).resolve()
    job = json.loads(Path(args.job_json).read_text())
    receipt = _execute_runner_job(run_root, job["worker"], float(job["runtime_s"]))
    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


def _extract_last_ppo_update(run_dir: Path) -> dict | None:
    ev_path = run_dir / "events.jsonl"
    if not ev_path.exists():
        return None
    last = None
    for line in ev_path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "ppo_update":
            last = row
    return last


def cmd_status(args) -> int:
    run_root = Path(args.run_root).resolve()
    meta_path = run_root / "session_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    run_dir = _latest_run_dir(run_root)
    active_pids = _find_worker_pids(run_dir)
    tmux_name = meta.get("tmux_session")
    payload = dict(
        run_root=str(run_root),
        latest_run_dir=str(run_dir) if run_dir else None,
        tmux_session=tmux_name,
        tmux_alive=_tmux_session_alive(tmux_name),
        active_worker_pids=active_pids,
        gpu=_gpu_status(),
        tensorboard_dir=str(run_dir / "tb") if run_dir and (run_dir / "tb").exists() else str(run_root),
    )
    if run_dir:
        if (run_dir / "result.json").exists():
            res = json.loads((run_dir / "result.json").read_text())
            payload["worker_status"] = res.get("status")
            payload["elapsed_s"] = res.get("elapsed_s")
            payload["counts"] = res.get("counts")
            payload["final_checkpoint"] = res.get("final_checkpoint")
        elif (run_dir / "progress.json").exists():
            prog = json.loads((run_dir / "progress.json").read_text())
            payload["worker_status"] = "running" if active_pids else "incomplete"
            payload["counts"] = prog.get("counts")
            payload["latest_event"] = prog.get("latest", {}).get("event")
            payload["elapsed_s"] = prog.get("latest", {}).get("elapsed_s")
        if (run_dir / "latest.json").exists():
            payload["latest_checkpoint"] = json.loads((run_dir / "latest.json").read_text())
        last_ppo = _extract_last_ppo_update(run_dir)
        if last_ppo:
            payload["physical_metrics"] = last_ppo.get("task_summary")
            payload["throughput_metrics"] = last_ppo.get("throughput_summary")
            payload["learner_metrics"] = dict(
                cycle=last_ppo.get("cycle"),
                mean_reward=last_ppo.get("mean_reward"),
                optimizer_metrics=last_ppo.get("optimizer_metrics"),
            )
    print(json.dumps(payload, indent=2))
    return 0


def cmd_stop(args) -> int:
    run_root = Path(args.run_root).resolve()
    run_dir = _latest_run_dir(run_root)
    if run_dir is None:
        raise FileNotFoundError(f"No worker run directory found under {run_root}")
    pids = _find_worker_pids(run_dir)
    if not pids:
        result = run_dir / "result.json"
        if result.exists():
            res = json.loads(result.read_text())
            print(json.dumps(dict(status="already_finished", worker_status=res.get("status"), final_checkpoint=res.get("final_checkpoint")), indent=2))
            return 0
        raise RuntimeError(f"No active local_gpu_worker process found for {run_dir}")
    for pid in pids:
        os.kill(pid, signal.SIGUSR1)
    deadline = time.monotonic() + float(args.timeout_s)
    result_path = run_dir / "result.json"
    while time.monotonic() < deadline:
        if result_path.exists() and not _find_worker_pids(run_dir):
            res = json.loads(result_path.read_text())
            print(
                json.dumps(
                    dict(
                        status="stopped",
                        signaled_pids=pids,
                        worker_status=res.get("status"),
                        final_checkpoint=res.get("final_checkpoint"),
                        counts=res.get("counts"),
                    ),
                    indent=2,
                )
            )
            return 0
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for graceful checkpoint after SIGUSR1 to {pids}")


def cmd_eval(args) -> int:
    run_root = Path(args.run_root).resolve()
    _check_packaged_run_root(run_root)
    eval_root = run_root / "evals"
    if args.checkpoint:
        ckpt = Path(args.checkpoint).resolve()
    else:
        run_dir = _latest_run_dir(run_root)
        if run_dir is None or not (run_dir / "latest.json").exists():
            raise FileNotFoundError(f"No latest.json checkpoint found under {run_root}; pass --checkpoint")
        ckpt = Path(json.loads((run_dir / "latest.json").read_text())["checkpoint"]).resolve()
    state_npz = ckpt / "state.npz"
    if not state_npz.is_file():
        raise FileNotFoundError(f"Checkpoint missing state.npz: {ckpt}")

    meta_path = run_root / "session_meta.json"
    source = json.loads(meta_path.read_text()).get("worker", {}) if meta_path.exists() else {}
    run_meta = ckpt.parent / "run.json"
    if run_meta.exists():
        # A run root can be reused; prefer the configuration recorded with this checkpoint.
        source = json.loads(run_meta.read_text()).get("config", source)
    unified = _unified_task_config(args, source)
    if unified and args.release:
        raise ValueError("--release is not supported for unified attachment")

    profiles = [
        {"label": f"{args.mode}-{seed}", "mode": args.mode, "seed": int(seed)}
        for seed in args.seeds
    ] if args.mode not in ("mean", "hybrid_mean", "zero", "positive") else [
        {"label": args.mode, "mode": args.mode}
    ]
    cfg = dict(
        operation="evaluate",
        seed=0,
        rollout_backend=args.rollout_backend,
        checkpoint=str(ckpt),
        checkpoint_state_sha256=_sha256(state_npz),
        profiles=profiles,
        save_all_traces=bool(args.save_traces),
        save_trace_labels=[],
    )
    if unified:
        cfg.update(unified, seed=source["seed"], nworld=source["nworld"] if args.worlds is None else args.worlds)
    else:
        cfg.update(reach=not args.release, nworld=6 if args.worlds is None else args.worlds,
                   bank=str(_resolve_repo_path(args.bank if args.bank is not None else "anchor", BANKS)))
    eval_root.mkdir(parents=True, exist_ok=True)
    receipt = _execute_runner_job(eval_root, cfg, float(args.runtime_s))
    out = dict(receipt=receipt)
    if receipt["status"] == "succeeded":
        rdir = Path(receipt["run_dir"])
        out["result"] = json.loads((rdir / "result.json").read_text())
        traces = list(rdir.glob("*-traces.npz"))
        if unified and (rdir / UNIFIED_TRACE).is_file():
            traces.append(rdir / UNIFIED_TRACE)
        out["traces"] = [str(p) for p in sorted(traces)]
    print(json.dumps(out, indent=2))
    return 0 if receipt["status"] == "succeeded" else 1


def _find_render_python() -> str:
    check_mod = "import mujoco, imageio, PIL, imageio_ffmpeg"
    for cand in (sys.executable, str(ROOT.with_name("boulder_prototype-stage6") / ".venv/bin/python")):
        if not Path(cand).exists():
            continue
        res = subprocess.run([cand, "-B", "-c", check_mod], capture_output=True)
        if res.returncode == 0:
            return cand
    raise RuntimeError("No Python environment with mujoco + Pillow + imageio + imageio-ffmpeg found")


def cmd_render(args) -> int:
    if args.unified:
        if not args.run_root or args.trace or args.model_xml:
            raise ValueError("Unified rendering takes --run-root, not --trace or --model-xml")
        run_root = args.run_root.resolve()
        source = run_root
        if not (source / UNIFIED_TRACE).is_file():
            trace = max((p for p in run_root.rglob(UNIFIED_TRACE) if p.is_file()),
                        key=lambda p: p.stat().st_mtime, default=None)
            if trace is None:
                raise FileNotFoundError(f"No {UNIFIED_TRACE} found under {run_root}")
            source = trace.parent
        output = args.output.resolve() if args.output else source / "renders" / "unified"
        from scripts.render_unified_learning import render_run

        sheet = render_run(source, output)
        print(json.dumps(dict(source=str(source), contact_sheet=str(sheet)), indent=2))
        return 0

    if args.trace:
        trace_path = Path(args.trace).resolve()
    else:
        if not args.run_root:
            raise ValueError("Pass either --trace or --run-root")
        traces = sorted(Path(args.run_root).resolve().rglob("*-traces.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not traces:
            raise FileNotFoundError(f"No *-traces.npz found under {args.run_root}")
        trace_path = traces[0]
    model_xml = Path(args.model_xml).resolve() if args.model_xml else (trace_path.parent / "model.xml")
    if not model_xml.is_file():
        raise FileNotFoundError(f"Model XML not found: {model_xml}")
    if args.output:
        out_dir = Path(args.output).resolve()
    else:
        out_dir = trace_path.parent / f"video-{trace_path.stem}-w{args.world_index}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "render_config.json"
    atomic_json(
        cfg_path,
        dict(
            operation="render",
            trace=str(trace_path),
            model_xml=str(model_xml),
            world_index=int(args.world_index),
            label=args.label or trace_path.stem,
            fps=int(args.fps),
            width=int(args.width),
            height=int(args.height),
        ),
    )
    py = _find_render_python()
    subprocess.run(
        [py, "-B", str(ROOT / "scripts/local_trace_video.py"), "--config", str(cfg_path), "--output", str(out_dir)],
        cwd=ROOT,
        check=True,
    )
    video_report = json.loads((out_dir / "video.json").read_text())
    print(json.dumps(dict(render_python=py, output_dir=str(out_dir), video=video_report), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("presets", help="List available Track A training/eval presets.")
    p_pre.set_defaults(func=cmd_presets)

    p_start = sub.add_parser("start", help="Launch a Track A training/eval job via Runner (optional tmux).")
    p_start.add_argument("--preset", choices=tuple(PRESETS), default="reach20_continuous")
    p_start.add_argument("--run-root", type=Path, default=ROOT / "outputs/track-a-runs/default")
    p_start.add_argument("--bank", type=str)
    p_start.add_argument("--resume", type=Path)
    p_start.add_argument("--unified-layout", choices=UNIFIED_TRAIN_LAYOUTS, help="Layout for a unified attachment preset.")
    p_start.add_argument("--limb", choices=UNIFIED_LIMBS, help="Moving limb for a unified attachment preset.")
    p_start.add_argument("--worlds", type=int)
    p_start.add_argument("--transitions", type=int)
    p_start.add_argument("--updates", type=int)
    p_start.add_argument("--horizon", type=int)
    p_start.add_argument("--checkpoint-every", type=int)
    p_start.add_argument("--seed", type=int)
    p_start.add_argument("--rollout-backend", choices=("optimized", "reference"))
    p_start.add_argument("--runtime-s", type=float, default=1800.0)
    p_start.add_argument("--tmux", action="store_true")
    p_start.add_argument("--session-name", type=str)
    p_start.set_defaults(func=cmd_start)

    p_exec = sub.add_parser("_exec", help=argparse.SUPPRESS)
    p_exec.add_argument("--run-root", type=Path, required=True)
    p_exec.add_argument("--job-json", type=Path, required=True)
    p_exec.set_defaults(func=cmd_exec)

    p_st = sub.add_parser("status", help="Show live physical/throughput/learner metrics and GPU state.")
    p_st.add_argument("--run-root", type=Path, default=ROOT / "outputs/track-a-runs/default")
    p_st.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="Send graceful SIGUSR1 checkpoint-stop to the active worker.")
    p_stop.add_argument("--run-root", type=Path, default=ROOT / "outputs/track-a-runs/default")
    p_stop.add_argument("--timeout-s", type=float, default=60.0)
    p_stop.set_defaults(func=cmd_stop)

    p_ev = sub.add_parser("eval", help="Evaluate latest or explicit checkpoint (optionally saving traces).")
    p_ev.add_argument("--run-root", type=Path, default=ROOT / "outputs/track-a-runs/default")
    p_ev.add_argument("--checkpoint", type=Path)
    p_ev.add_argument("--bank", type=str, help="Legacy bank path or alias (default: anchor).")
    p_ev.add_argument("--worlds", type=int, help="World count (default: 6 for legacy, training world count for unified).")
    p_ev.add_argument("--unified-layout", choices=UNIFIED_EVAL_LAYOUTS, help="Override the recorded unified attachment layout.")
    p_ev.add_argument("--mode", choices=("gaussian", "mean", "random", "hybrid", "hybrid_mean", "zero", "positive"), default="gaussian")
    p_ev.add_argument("--seeds", type=int, nargs="+", default=[9929])
    p_ev.add_argument("--release", action="store_true")
    p_ev.add_argument("--rollout-backend", choices=("optimized", "reference"), default="optimized")
    p_ev.add_argument("--save-traces", action="store_true")
    p_ev.add_argument("--runtime-s", type=float, default=900.0)
    p_ev.set_defaults(func=cmd_eval)

    p_ren = sub.add_parser("render", help="Render 3-view MP4s and contact-sheet PNG from evaluation traces.")
    p_ren.add_argument("--unified", action="store_true", help="Render a unified contact sheet from --run-root.")
    p_ren.add_argument("--trace", type=Path)
    p_ren.add_argument("--run-root", type=Path)
    p_ren.add_argument("--model-xml", type=Path)
    p_ren.add_argument("--world-index", type=int, default=0)
    p_ren.add_argument("--label", type=str)
    p_ren.add_argument("--fps", type=int, choices=(15, 20), default=20)
    p_ren.add_argument("--width", type=int, default=640)
    p_ren.add_argument("--height", type=int, default=480)
    p_ren.add_argument("--output", type=Path)
    p_ren.set_defaults(func=cmd_render)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
