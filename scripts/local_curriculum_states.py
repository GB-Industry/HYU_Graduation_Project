#!/usr/bin/env python3
"""Collect and validate a small in-process reset bank on an explicitly authorized local GPU.

Import collect() in the local worker and keep the returned bank on that owner.
The standalone command emits receipts only, never a restart file or action data.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def collect(env, *, seed=0, max_steps=1000, stopping=None):
    """Use the existing feedback positive, actual GPU integration and train starts."""
    import jax
    import jax.numpy as jp
    from boulder_v1.contact_curriculum import collect_positive
    from boulder_v1.gpu_contact_task_env import GpuContactTaskEnv
    from scripts.contact_task_worker import _positive

    if not isinstance(env, GpuContactTaskEnv) or not env.train_only:
        raise ValueError("Use the actual training GPU contact owner, not an evaluation owner or trace")
    if not any(device.platform == "gpu" for device in env.initial_data.qpos.devices()):
        raise RuntimeError("Curriculum collection requires the live GPU owner")
    env.validate_preparation()
    lanes = jp.arange(env.nworld)
    indices = env._reset_pool[lanes % len(env._reset_pool)]
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(lanes)
    initial = env._make_state(indices, keys, jp.zeros(env.nworld, jp.int32), prepared=True)
    policy = _positive(SimpleNamespace(jp=jp), env, initial)
    return collect_positive(env, initial, policy, max_steps=max_steps, stopping=stopping)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-local-gpu", action="store_true", help="Explicitly enable local GPU simulation")
    parser.add_argument("--bank", type=Path, required=True, help="Prepared contact task training bank input")
    parser.add_argument("--nworld", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--limb", choices=("LEFT_HAND", "RIGHT_HAND"), default="LEFT_HAND")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not args.run_local_gpu or not 1 <= args.max_steps <= 1000:
        parser.error("Require --run-local-gpu and 1 <= --max-steps <= 1000")
    document = json.loads(args.bank.read_text())
    if document.get("layout", {}).get("partition") != "train":
        parser.error("Curriculum validation uses training geometry only")

    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    import jax
    import jax.numpy as jp
    from boulder_v1.contact_curriculum import DISTANCE_BANDS_M
    from boulder_v1.gpu_contact_task_env import GpuContactTaskEnv
    from scripts.local_gpu_worker import task

    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("No local GPU; never fall back to CPU physics")
    env = GpuContactTaskEnv(nworld=args.nworld, bank=document, tasks=[task("transfer", args.limb)],
                            split="train", seed=args.seed, controller="task_space_reach", horizon_s=20.,
                            train_only=True)
    bank, report = collect(env, seed=args.seed, max_steps=args.max_steps)
    fresh = env.reset()
    report["reconstructed_lanes"] = []
    for stage in range(len(DISTANCE_BANDS_M)):
        _, accepted = bank.restore(env, fresh, jp.ones(args.nworld, bool), stage=stage)
        report["reconstructed_lanes"].append(accepted.tolist())
    report["source_preparation_intervals"] = env.contracts["GPU_source_preparation_intervals"]
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if any(any(row) for row in report["reconstructed_lanes"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
