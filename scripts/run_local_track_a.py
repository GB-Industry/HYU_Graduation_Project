#!/usr/bin/env python3
"""Small serial recipes for the independently authorized local Track A work."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.local_training_runner import Runner, atomic_json
from scripts.local_gpu_worker import task

RUNS = ROOT/"outputs/track-a-local-v1"
GPU_PYTHON = ROOT/".venv/bin/python"
NATIVE_PYTHON = ROOT.with_name("boulder_prototype-stage6")/".venv/bin/python"
OLD = ROOT/"outputs/macro2-research-mode-v2"
BANKS = dict(anchor="cd859f6df1bc4e8dbe2f6d046daa54b7", lateral="6d59e0d1c8094348a0c931b10e041a66",
    validation="de864bba32204cef9d3f5ec120c292e6")
CHECKPOINTS = dict(nn32=OLD/"9b0307fc56c54b3aafb95a1c0d154d72/checkpoint-0000000032",
    nn16=OLD/"59b0d97f30a34ce2aaf64f5b6185ed48/checkpoint-0000000016",
    reach_init=OLD/"2755c3f2b5ea4994926d178eeefccdcf/checkpoint-0000000000")


def run(args):
    runner = Runner()
    index_path = RUNS/"index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    environment = dict(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_PLATFORMS="cuda", JAX_DEFAULT_MATMUL_PRECISION="highest",
        MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        WARP_CACHE_PATH=str(RUNS/"warp-cache"), JAX_COMPILATION_CACHE_DIR=str(RUNS/"jax-cache"))

    def job(label, c, cap=3600, interrupt=None, native=False, retries=0, module=None):
        if label in index:
            raise ValueError("Recipe label already exists; preserve its outcome: "+label)
        c = dict(c, authorization="configs/track_a_local_v1.json", seed=c.get("seed", 0))
        command = [str(NATIVE_PYTHON if native else GPU_PYTHON), "-B", "-m",
            module or ("scripts.local_native_worker" if native else "scripts.local_gpu_worker"), "--output", "{output}"]
        if native or module:
            request = RUNS/(label+"-config.json")
            atomic_json(request, c)
            command += ["--config", str(request)]
        receipt = runner.run(c, command, runtime_s=cap, planned_interrupt_s=interrupt, retries=retries,
            env=environment | (dict(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="") if native else {}))
        index[label] = receipt
        atomic_json(index_path, index)
        print(json.dumps(dict(label=label, **receipt)), flush=True)
        if receipt["status"] not in ("succeeded", "planned_interrupt", "deadline") and not c.get("crash_after_updates"):
            raise RuntimeError("Inspect worker failure before another experiment: "+label)
        return receipt

    bank = str(Path(args.bank).resolve()) if args.bank else str(OLD/BANKS[args.layout]/"bank.json")
    base = dict(bank=bank, seed=0, nworld=6, reach=args.reach, task=task("transfer" if args.reach else "release", args.limb))
    if args.stage == "readiness":
        cold = job("readiness-cold", base | dict(operation="readiness", nworld=4, updates=1, rollout_horizon=16), 1800)
        if cold["status"] != "succeeded":
            return
        path = Path(cold["run_dir"])
        checkpoint = json.loads((path/"latest.json").read_text())["checkpoint"]
        restored = job("readiness-restore-interrupt", base | dict(operation="readiness", nworld=4, updates=1,
            rollout_horizon=16, checkpoint=checkpoint, wait_for_interrupt=True), 1200, interrupt=300)
        if restored["status"] != "planned_interrupt":
            return
        checkpoint = json.loads((Path(restored["run_dir"])/"latest.json").read_text())["checkpoint"]
        crash = job("readiness-planned-crash", base | dict(operation="readiness", nworld=4, updates=1,
            rollout_horizon=16, checkpoint=checkpoint, crash_after_updates=1), 1200)
        if crash["status"] != "crashed":
            return
        checkpoint = json.loads((Path(crash["run_dir"])/"latest.json").read_text())["checkpoint"]
        job("readiness-crash-recovery", base | dict(operation="readiness", nworld=4, updates=1,
            rollout_horizon=16, checkpoint=checkpoint), 1200)
    elif args.stage == "release":
        profiles = [dict(label="zero", mode="zero"), dict(label="positive", mode="positive"), dict(label="mean", mode="mean")]
        for mode, scales, seeds in (("gaussian", [1.], [1103, 2207, 3301, 4409, 5501]),
                ("random", [1.], [1103, 2207, 3301, 4409, 5501]),
                ("gaussian", [.5, 1.5], [1103, 2207, 3301])):
            profiles += [dict(label=f"{mode}-{scale}-{seed}", mode=mode, scale=scale, seed=seed) for scale in scales for seed in seeds]
        profiles += [dict(label=f"grip-only-{seed}", mode="gaussian", seed=seed, ablation=3) for seed in (1103, 2207, 3301)]
        profiles += [dict(label=f"mean-grip-{seed}", mode="gaussian", seed=seed, ablation=1) for seed in (1103, 2207, 3301)]
        job(args.label or "frozen-release-"+args.policy+"-"+args.layout+"-"+args.limb, base | dict(operation="evaluate",
            checkpoint=str(CHECKPOINTS[args.policy]), profiles=profiles,
            save_trace_labels=["zero", "positive", "mean", "gaussian-1.0-1103", "random-1.0-1103"]), 14400)
    elif args.stage == "expand":
        profiles = [dict(label="zero", mode="zero"), dict(label="positive", mode="positive"), dict(label="mean", mode="mean")]
        profiles += [dict(label=f"gaussian-1.0-{seed}", mode="gaussian", seed=seed, scale=1.) for seed in (1103, 2207, 3301)]
        profiles += [dict(label=f"random-1.0-{seed}", mode="random", seed=seed, scale=1.) for seed in (1103, 2207, 3301)]
        job(args.label or "release-expand-"+args.layout+"-"+args.limb, base | dict(operation="evaluate",
            checkpoint=str(CHECKPOINTS[args.policy]), profiles=profiles,
            save_trace_labels=["positive", "gaussian-1.0-1103"]), 7200)
    elif args.stage == "previous":
        profiles = [dict(label="mean", mode="mean")]
        profiles += [dict(label=f"gaussian-{seed}", mode="gaussian", seed=seed) for seed in (1103, 2207, 3301, 4409, 5501)]
        job(args.label or "previous-nn16-release", base | dict(operation="evaluate", checkpoint=str(CHECKPOINTS["nn16"]),
            profiles=profiles, save_trace_labels=["gaussian-1103"]), 7200)
    elif args.stage == "native":
        from scripts.local_gpu_worker import sha
        checkpoint = Path(args.checkpoint) if args.checkpoint else CHECKPOINTS[args.policy]
        pins = {n: sha(checkpoint/n) for n in ("manifest.json", "state.npz")}
        modes = [("gaussian", s) for s in (args.extra_seeds or [1103, 2207, 3301])]
        if not args.gaussian_only:
            modes.insert(0, ("mean", 1103))
        for mode, seed in modes:
            for candidate in args.candidates:
                c = base | dict(operation="native", controller="task_space_reach" if args.reach else "task_space_target",
                    horizon_s=20. if args.reach else 12., control="closed_loop", checkpoint=str(checkpoint),
                    checkpoint_pins=pins, policy_sampling=mode, policy_sampling_seed=seed, candidate=candidate)
                job((args.label or "native-"+args.policy)+f"-{mode}-{seed}-{candidate}", c, 1800, native=True)
    elif args.stage == "native-positive":
        for candidate in range(3):
            c = base | dict(operation="native", controller="task_space_reach" if args.reach else "task_space_target",
                horizon_s=20. if args.reach else 12., control="positive", candidate=candidate)
            job((args.label or "native-positive")+f"-{candidate}", c, 1800, native=True)
    elif args.stage == "parity":
        from scripts.local_gpu_worker import sha
        checkpoint = Path(args.checkpoint) if args.checkpoint else CHECKPOINTS[args.policy]
        native_results = [str(Path(row["run_dir"])/"qualification.json") for label, row in index.items()
            if label.startswith(args.native_prefix) and row["status"] == "succeeded"]
        c = dict(operation="parity", checkpoint=str(checkpoint), native_results=native_results,
            checkpoint_pins={n: sha(checkpoint/n) for n in ("manifest.json", "state.npz")},
            gpu_release_trace=str(Path(index["frozen-release-nn32-anchor-LEFT_HAND"]["run_dir"])/"mean-traces.npz"))
        job(args.label or "corrected-native-gpu-parity", c, 1200, module="scripts.local_policy_parity")
    elif args.stage == "render":
        c = dict(operation="render", trace=args.trace, model_xml=args.model, world_index=args.world,
            label=args.label or "recorded episode", fps=15, width=640, height=480)
        job(args.label or "video", c, 1800, native=True, module="scripts.local_trace_video")
    elif args.stage == "reach":
        checkpoint = str(Path(args.checkpoint)) if args.checkpoint else str(CHECKPOINTS["reach_init"])
        c = base | dict(operation="train", reach=True, task=task("transfer", args.limb), nworld=6,
            checkpoint=checkpoint, updates=args.updates, rollout_horizon=args.horizon,
            gae_lambda=args.gae_lambda, gamma=args.gamma, end_progress_gain=args.end_gain, near_target_gain=args.near_gain,
            distance_cost_per_m_s=args.distance_cost,
            endpoint_targets=args.endpoint_targets, initialize_endpoint_actor=args.initialize_endpoint_actor,
            precision_targets=args.precision_targets,
            staged_precision=args.staged_precision,
            near_target_scale_m=args.near_scale, acquisition_bonus=args.acquisition_bonus,
            evaluation_profiles=[dict(label="frozen-mean", mode="mean"), dict(label="frozen-gaussian-1103", mode="gaussian", seed=1103)],
            save_trace_labels=["frozen-mean", "frozen-gaussian-1103"])
        if (args.precision_targets and args.initialize_endpoint_actor) or (args.staged_precision and not args.checkpoint):
            c["pretraining_profiles"] = [dict(label="adapted-initializer-gaussian-1103", mode="gaussian", seed=1103)]
            c["save_trace_labels"].append("adapted-initializer-gaussian-1103")
        if args.extra_seeds:
            for seed in args.extra_seeds:
                label = f"frozen-gaussian-{seed}"
                c["evaluation_profiles"].append(dict(label=label, mode="gaussian", seed=seed))
                c["save_trace_labels"].append(label)
        job(args.label or "reach-train", c, args.runtime)
    elif args.stage == "reach-baseline":
        job(args.label or "reach-baseline", base | dict(operation="evaluate", reach=True, task=task("transfer", args.limb),
            checkpoint=str(CHECKPOINTS["reach_init"]), save_all_traces=True,
            profiles=[dict(label=mode, mode=mode, seed=1103) for mode in ("zero", "positive", "mean", "gaussian", "random")]), 7200)
    elif args.stage == "frozen-reach":
        if not args.reach or not args.checkpoint:
            raise ValueError("Use --reach and an explicit frozen checkpoint")
        seeds = args.extra_seeds or [9929, 10459, 12547]
        profiles = [dict(label=f"gaussian-{s}", mode="gaussian", seed=s) for s in seeds]
        profiles += [dict(label=f"random-{s}", mode="random", seed=s) for s in seeds] if args.random_controls else []
        job(args.label or "frozen-reach-"+args.layout, base | dict(operation="evaluate",
            checkpoint=str(Path(args.checkpoint).resolve()), profiles=profiles, save_all_traces=True), args.runtime)
    elif args.stage == "reach-positive":
        job(args.label or "reach-positive-"+args.layout, base | dict(operation="evaluate", reach=True,
            task=task("transfer", args.limb), checkpoint=str(CHECKPOINTS["reach_init"]), save_all_traces=True,
            profiles=[dict(label=mode, mode=mode) for mode in ("positive", "zero")]), 3600)
    elif args.stage == "heldout-bank":
        if not args.checkpoint:
            raise ValueError("Freeze the checkpoint before authoring the test geometry")
        from scripts.local_gpu_worker import sha
        path = Path(args.checkpoint).resolve()
        job(args.label or "heldout-bank", dict(operation="derive", bank=bank,
            checkpoint=dict(path=str(path), state_sha256=sha(path/"state.npz"))), 120, native=True,
            module="scripts.local_heldout_bank")
    else:
        raise ValueError(args.stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--label")
    parser.add_argument("--layout", default="anchor", choices=BANKS)
    parser.add_argument("--bank")
    parser.add_argument("--policy", default="nn32", choices=CHECKPOINTS)
    parser.add_argument("--checkpoint")
    parser.add_argument("--limb", default="LEFT_HAND")
    parser.add_argument("--reach", action="store_true")
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--gae-lambda", type=float, default=.999)
    parser.add_argument("--end-gain", type=float, default=50.)
    parser.add_argument("--near-gain", type=float, default=0.)
    parser.add_argument("--distance-cost", type=float, default=0.)
    parser.add_argument("--gamma", type=float, default=.999)
    parser.add_argument("--endpoint-targets", action="store_true")
    parser.add_argument("--precision-targets", action="store_true")
    parser.add_argument("--staged-precision", action="store_true")
    parser.add_argument("--initialize-endpoint-actor", action="store_true")
    parser.add_argument("--near-scale", type=float, default=.01)
    parser.add_argument("--acquisition-bonus", type=float, default=0.)
    parser.add_argument("--extra-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--candidates", type=int, nargs="+", default=[0, 1, 2], choices=[0, 1, 2])
    parser.add_argument("--gaussian-only", action="store_true")
    parser.add_argument("--random-controls", action="store_true")
    parser.add_argument("--runtime", type=float, default=7200)
    parser.add_argument("--native-prefix", default="native-corrected-v2")
    parser.add_argument("--trace")
    parser.add_argument("--model")
    parser.add_argument("--world", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
