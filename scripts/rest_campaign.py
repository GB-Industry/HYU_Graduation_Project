#!/usr/bin/env python3
"""Natural-rest account using Stage1 supervision; no backend or worker imports.

rest_worker.run(config, budget, output, supervisor) is loaded only after proof.
Fixture/variant and diagnostic knobs are explicit in the validated request and
source-bound fingerprint. Checkpoints must also bind them in worker contracts.
"""
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import stage1_campaign as stage

AUTH_ID = "macro2-natural-rest-v1"
AUTH = ROOT / "configs/macro2_natural_rest_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-natural-rest-v1"
SCRIPT = Path(__file__).resolve()
MODES = stage.MODES
FIXTURES = ("symmetric", "asymmetric", "symmetric_slope15", "symmetric_slope25",
    "asymmetric_slope15", "asymmetric_slope25")


class Supervisor(stage.Supervisor):
    authorization_id = AUTH_ID
    canonical_authorization = AUTH
    canonical_directory = RUNS
    worker_script = SCRIPT
    worker_module = "scripts.rest_worker"
    limit_ceilings = stage.Supervisor.limit_ceilings | dict(aggregate_runtime_s=21600,
        native_episode_starts=6, native_per_job_runtime_s=300, max_native_intervals=12000,
        max_updates=512, max_decisions=1000, max_gpus=1)

    def reserve(self,config,runtime_cap_s=180):
        if isinstance(config,dict) and config.get("mode")=="gpu_train" and (self.directory/"POLICY_SELECTED.json").exists():
            raise RuntimeError("Training closed by frozen policy selection; do not tune on final tests")
        return super().reserve(config,runtime_cap_s)

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("Require a natural-rest config object")
        extra = dict(fixture="symmetric", variant=0, policy_lr=1e-4, action_scale=1., reward_variant="rest")
        c = super().validate_config({k: v for k, v in config.items() if k not in extra})
        c.update(extra | {k: v for k, v in config.items() if k in extra})
        if not isinstance(c["fixture"], str) or c["fixture"] not in FIXTURES:
            raise ValueError("Unknown natural-rest fixture")
        if type(c["variant"]) is not int or not 0 <= c["variant"] <= 8:
            raise ValueError("Invalid natural-rest variant")
        for key, lo, hi in (("policy_lr", 1e-6, 3e-4), ("action_scale", .1, 1.)):
            if type(c[key]) is not float or not math.isfinite(c[key]) or not lo <= c[key] <= hi:
                raise ValueError("Invalid natural-rest knob: " + key)
        if not isinstance(c["reward_variant"], str) or c["reward_variant"] not in ("baseline", "rest"):
            raise ValueError("Unknown natural-rest reward variant")
        if c["mode"] == "pose_opt" and c["updates"] > 64:
            raise ValueError("Pose optimization permits at most 64 invocations")
        return c


def main(argv=None):
    return stage.main(argv, supervisor_type=Supervisor)


if __name__ == "__main__":
    raise SystemExit(main())
