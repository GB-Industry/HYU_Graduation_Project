#!/usr/bin/env python3
"""Fresh goal-conditioned authority; inherit the complete long Stage2 lifecycle.

Capability is not worker qualification. No backend/worker is imported here, and
no stopped historical account is adopted, remetered, reset or reopened.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import long_stage2_campaign as long

stage = long.stage
AUTH_ID = "macro2-stage2-goal-conditioned-v1"
AUTH = ROOT / "configs/macro2_stage2_goal_conditioned_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-stage2-goal-conditioned-v1"
SCRIPT = Path(__file__).resolve()
QUOTA_CONTRACT = "goal_conditioned_stage2_quota_v1"
QUOTA_VERSION = 2
OPERATIONS = {"import": "pose_opt", "author": "pose_opt", "validate": "gpu_validate",
    "train": "gpu_train", "evaluate": "gpu_eval", "native": "native_qual", "export": "pose_opt",
    "select": "pose_opt", "video": "video_export", "monitor_probe": "pose_opt",
    "legacy_probe": "gpu_validate"}
GIB = 1024**3
RESOURCE_AUTHORITY = dict(aggregate_runtime_s=86400, per_job_runtime_s=10800,
    native_per_job_runtime_s=1800, native_episode_starts=None, max_native_intervals=30000,
    max_workers=1, max_gpus=1, max_application_processes=2,
    aggregate_cpu_tree_rss_bytes=8 * GIB, system_available_reserve_bytes=8 * GIB,
    gpu_vram_bytes=5 * GIB, gpu_capacity_reserve_bytes=GIB, max_gpu_temperature_c=83,
    checkpoint_reserve_s=360, cleanup_reserve_s=5, sqlite_busy_deadline_s=3,
    worker_startup_deadline_s=15, max_nworld=32, max_updates=8192, max_horizon=128, max_decisions=4000)


class Supervisor(long.Supervisor):
    authorization_id = AUTH_ID
    canonical_authorization = AUTH
    canonical_directory = RUNS
    worker_script = SCRIPT
    worker_module = "scripts.goal_conditioned_stage2_worker"

    def __init__(self, directory=None, authorization=None):
        # Reject new authority before the inherited constructor can inspect an account.
        rules = stage.read_json(self.canonical_authorization if authorization is None else authorization)
        if (not isinstance(rules, dict) or rules.get("quota_contract") != QUOTA_CONTRACT
                or type(rules.get("quota_version")) is not int or rules["quota_version"] != QUOTA_VERSION):
            raise ValueError("Require exact goal-conditioned quota_contract/quota_version")
        for key, expected in RESOURCE_AUTHORITY.items():
            if key not in rules or type(rules[key]) is not type(expected) or rules[key] != expected:
                raise ValueError("Require exact goal-conditioned resource authority: " + key)
        super().__init__(directory, authorization)

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("Require a goal-conditioned Stage2 config object")
        if (config.get("quota_contract", QUOTA_CONTRACT) != QUOTA_CONTRACT
                or type(config.get("quota_version", QUOTA_VERSION)) is not int
                or config.get("quota_version", QUOTA_VERSION) != QUOTA_VERSION):
            raise ValueError("Invalid goal-conditioned quota_contract/quota_version")
        mode, operation = config.get("mode", "pose_opt"), config.get("operation")
        if not isinstance(mode, str) or mode not in stage.MODES:
            raise ValueError("Unknown goal-conditioned Stage2 mode")
        if "operation" in config and (not isinstance(operation, str) or operation not in OPERATIONS
                or OPERATIONS[operation] != mode):
            raise ValueError("Goal-conditioned Stage2 operation/mode mismatch")
        if operation == "legacy_probe" and any(k in config for k in ("movement_goals", "movement_action", "movement_goal_catalog", "movement_frame")):
            raise ValueError("legacy_probe requires absent movement goals/action; frozen comparisons only")
        optional = ("movement_goal_catalog", "native_control", "trace_world", "movement_frame", "movement_reward")
        inherited = {k: v for k, v in config.items() if k != "quota_contract" and k not in optional}
        rate_interface = inherited.get("movement_action") == "posture_rates"
        if rate_interface:
            inherited["movement_action"] = "posture_goals"
        catalog = config.get("movement_goal_catalog")
        if "movement_goal_catalog" in config:
            if not isinstance(catalog, list) or not 1 <= len(catalog) <= 16:
                raise ValueError("Require 1..16 explicit catalog goals")
            inherited.setdefault("movement_goals", [catalog[0]])
        if operation == "legacy_probe":
            inherited["operation"] = "validate"
        c = super().validate_config(inherited)
        if rate_interface:
            c["movement_action"] = "posture_rates"
        if "movement_frame" in config:
            if config["movement_frame"] != "canonical_LF_v2" or not c.get("movement_goals"):
                raise ValueError("Require explicit canonical_LF_v2 movement goals")
            c["movement_frame"] = config["movement_frame"]
        if "movement_reward" in config:
            if (config["movement_reward"] != "progress_v2" or c.get("movement_frame") != "canonical_LF_v2"
                    or c.get("movement_action") != "posture_rates" or operation not in ("validate", "train", "evaluate")):
                raise ValueError("Progress reward requires explicit canonical posture-rate GPU work")
            c["movement_reward"] = config["movement_reward"]
        if catalog is not None:
            import importlib.util
            spec = importlib.util.spec_from_file_location("_goal_campaign_contract", ROOT / "src/boulder_v1/movement_preparation.py")
            api = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(api)
            c["movement_goal_catalog"] = [api.validate_goal(goal) for goal in catalog]
            ids = {api.goal_id(goal) for goal in c["movement_goal_catalog"]}
            if len(ids) != len(catalog):
                raise ValueError("Duplicate catalog goals")
            if "movement_goals" not in config:
                c["movement_goals"] = [c["movement_goal_catalog"][i % len(catalog)] for i in range(c["nworld"])]
            if any(api.goal_id(goal) not in ids for goal in c["movement_goals"]):
                raise ValueError("Execution goal is absent from catalog")
        if "native_control" in config:
            if operation != "native" or config["native_control"] not in ("zero", "positive", "closed_loop", "gpu_command_replay"):
                raise ValueError("Invalid explicit Native control source")
            c["native_control"] = config["native_control"]
        if "trace_world" in config:
            value = config["trace_world"]
            if operation != "native" or type(value) is not int or not 0 <= value < 32:
                raise ValueError("Invalid explicit Native trace world")
            c["trace_world"] = value
        if operation == "legacy_probe":
            c["operation"] = operation
        return c | dict(quota_contract=QUOTA_CONTRACT, quota_version=QUOTA_VERSION)

    def quota(self, c):
        if (c.get("quota_contract") != QUOTA_CONTRACT or type(c.get("quota_version")) is not int
                or c["quota_version"] != QUOTA_VERSION):
            raise ValueError("Require frozen goal-conditioned quota_contract/quota_version")
        # All six counters are local: later parent formula/default changes cannot remeter this account.
        q = dict(episodes=0, evaluation=0, teacher=0, policy_decisions=0, native_intervals=0, optimizer_updates=0)
        mode = c["mode"]
        if mode == "pose_opt":
            q["optimizer_updates"] = c["updates"]
        elif mode == "gpu_validate":
            q["policy_decisions"] = 32 * c["decisions"] * c["nworld"]
        elif mode == "gpu_train":
            q["optimizer_updates"] = 4 * c["updates"]
            q["policy_decisions"] = c["nworld"] * (c["updates"] * c["horizon"]
                + (c["updates"] // 64 + 2) * 500)
        elif mode == "gpu_eval":
            q["policy_decisions"] = 5 * 2 * c["repeats"] * c["decisions"] * c["nworld"]
        elif mode == "native_qual":
            q.update(episodes=1, native_intervals=30000, policy_decisions=c["decisions"])
        elif mode != "video_export":
            raise ValueError("Unknown frozen quota mode")
        return q


def main(argv=None):
    return stage.main(argv, supervisor_type=Supervisor)


if __name__ == "__main__":
    raise SystemExit(main())
