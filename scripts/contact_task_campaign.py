#!/usr/bin/env python3
"""Independent contact-task authority; no worker, engine or GPU imports.

The inherited long supervisor owns lifecycle, STOP, SQL and source bundles. The
contact worker owns task execution/ABI/qualification, not the legacy task_goal.
"""
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import long_stage2_campaign as long

stage = long.stage
AUTH_ID = "macro2-task-driven-support-v1"
AUTH = ROOT / "configs/macro2_task_driven_support_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-task-driven-support-v1"
SCRIPT = Path(__file__).resolve()
TASK_CONTRACT = ROOT / "src/boulder_v1/contact_task.py"
QUOTA_CONTRACT = "task_driven_support_quota_v1"
QUOTA_VERSION = 1
OPERATIONS = {"author": "pose_opt", "validate": "gpu_validate", "train": "gpu_train",
    "evaluate": "gpu_eval", "native": "native_qual", "video": "video_export", "import": "pose_opt",
    "export": "pose_opt", "select": "pose_opt", "monitor_probe": "pose_opt", "legacy_probe": "gpu_validate",
    "edge_native": "native_qual", "edge_gpu": "gpu_validate", "legacy_video": "video_export", "edge_author": "pose_opt"}
LAYOUTS = ("movement_anchor", "hand_lateral", "asymmetric", "validation_support", "test_support")
CONFIG_DEFAULTS = dict(task_list=None, controller="task_space", task_id=None,
    probe_limb=None, edge_side=None, edge_roll_deg=None, native_control="positive",
    horizon_s=12., prior_job=None, prior_checkpoint=None)
OBSERVATION_CONTRACT = dict(id="contact_task_observation_v1", size=636,
    components=dict(task_features=64, base=500, tail=72))
GIB = 1024**3
RESOURCE_AUTHORITY = dict(aggregate_runtime_s=86400, per_job_runtime_s=10800,
    native_per_job_runtime_s=1800, native_episode_starts=None, max_native_intervals=30000,
    max_workers=1, max_gpus=1, max_application_processes=2,
    aggregate_cpu_tree_rss_bytes=8 * GIB, system_available_reserve_bytes=8 * GIB,
    gpu_vram_bytes=5 * GIB, gpu_capacity_reserve_bytes=GIB, max_gpu_temperature_c=83,
    checkpoint_reserve_s=360, cleanup_reserve_s=5, sqlite_busy_deadline_s=3,
    worker_startup_deadline_s=15, max_nworld=32, max_updates=8192, max_horizon=128, max_decisions=4000)
QUOTA_FORMULA = dict(
    defaults=dict(episodes=0, evaluation=0, teacher=0, policy_decisions=0, native_intervals=0, optimizer_updates=0),
    pose_opt=dict(optimizer_updates="updates"),
    gpu_validate=dict(policy_decisions="32*decisions*nworld"),
    gpu_eval=dict(policy_decisions="8*decisions*nworld"),
    gpu_train=dict(policy_decisions="nworld*(updates*horizon+2*500)", optimizer_updates="4*updates"),
    native_qual=dict(episodes=1, native_intervals=30000, policy_decisions="decisions"),
    video_export={})


class Supervisor(long.Supervisor):
    authorization_id = AUTH_ID
    canonical_authorization = AUTH
    canonical_directory = RUNS
    worker_script = SCRIPT
    worker_module = "scripts.contact_task_worker"

    def __init__(self, directory=None, authorization=None):
        # Freeze the new identity and all formulas before any account inspection.
        rules = stage.read_json(self.canonical_authorization if authorization is None else authorization)
        if (not isinstance(rules, dict) or rules.get("authorization_id") != AUTH_ID
                or rules.get("worker_module") != self.worker_module
                or rules.get("quota_contract") != QUOTA_CONTRACT
                or type(rules.get("quota_version")) is not int or rules["quota_version"] != QUOTA_VERSION):
            raise ValueError("Require exact contact-task identity/quota_contract/quota_version")
        for key, expected in (("quota_formula", QUOTA_FORMULA), ("config_defaults", CONFIG_DEFAULTS),
                ("observation_contract", OBSERVATION_CONTRACT)):
            if json.dumps(rules.get(key), sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError("Require exact contact-task " + key)
        for key, expected in RESOURCE_AUTHORITY.items():
            if key not in rules or type(rules[key]) is not type(expected) or rules[key] != expected:
                raise ValueError("Require exact contact-task resource authority: " + key)
        super().__init__(directory, authorization)

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("Require a contact-task config object")
        if (config.get("quota_contract", QUOTA_CONTRACT) != QUOTA_CONTRACT
                or type(config.get("quota_version", QUOTA_VERSION)) is not int
                or config.get("quota_version", QUOTA_VERSION) != QUOTA_VERSION):
            raise ValueError("Invalid contact-task quota_contract/quota_version")
        mode = config.get("mode", "pose_opt")
        if not isinstance(mode, str) or mode not in stage.MODES:
            raise ValueError("Unknown contact-task mode")
        operation = config.get("operation", next(op for op, bound in OPERATIONS.items() if bound == mode))
        if not isinstance(operation, str) or operation not in OPERATIONS or OPERATIONS[operation] != mode:
            raise ValueError("Contact-task operation/mode mismatch")
        defaults = CONFIG_DEFAULTS
        extra = defaults | {k: v for k, v in config.items() if k in defaults}
        layout = config.get("layout_id", "movement_anchor")
        if not isinstance(layout, str) or layout not in LAYOUTS:
            raise ValueError("Unknown declared contact-task layout")
        if any(k in config for k in ("movement_goals", "movement_action")) or config.get("task_goal", "redistribution") != "redistribution":
            raise ValueError("Legacy task_goal is redistribution plumbing only; use task_list")
        inherited = {k: v for k, v in config.items() if k not in defaults and k != "quota_contract"}
        inherited.update(operation={"legacy_probe": "validate", "edge_gpu": "validate",
            "edge_native": "native", "legacy_video": "video", "edge_author": "author"}.get(operation, operation), layout_id="anchor15")
        c = super().validate_config(inherited)
        c.update(extra, operation=operation, layout_id=layout,
            quota_contract=QUOTA_CONTRACT, quota_version=QUOTA_VERSION)
        if not isinstance(c["controller"], str) or c["controller"] not in ("task_space", "motor_rates"):
            raise ValueError("Unknown contact-task controller")
        if not isinstance(c["native_control"], str) or c["native_control"] not in ("zero", "positive", "closed_loop"):
            raise ValueError("Unknown contact-task native_control")
        if (type(c["horizon_s"]) is not float or c["horizon_s"] not in (10., 12., 20.)
                or c["horizon_s"] != 12. and mode != "native_qual"):
            raise ValueError("Require horizon_s=12.0, or 10.0/20.0 for Native only")
        if c["prior_job"] is not None and (not isinstance(c["prior_job"], str)
                or re.fullmatch(r"[0-9a-f]{32}", c["prior_job"]) is None):
            raise ValueError("Require same-account prior_job id")
        if c["prior_checkpoint"] is not None and (c["prior_job"] is None
                or not isinstance(c["prior_checkpoint"], str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", c["prior_checkpoint"]) is None):
            raise ValueError("Require prior_job and a bounded single prior_checkpoint component")
        if c["task_id"] is not None and (not isinstance(c["task_id"], str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", c["task_id"]) is None):
            raise ValueError("Require a bounded task identifier, not a path")
        if c["probe_limb"] is not None and (not isinstance(c["probe_limb"], str) or c["probe_limb"] not in ("LF", "RF")):
            raise ValueError("Invalid probe_limb")
        if c["edge_side"] is not None and (not isinstance(c["edge_side"], str) or c["edge_side"] not in ("medial", "lateral")):
            raise ValueError("Invalid edge_side")
        if c["edge_roll_deg"] is not None and (type(c["edge_roll_deg"]) is not int or c["edge_roll_deg"] not in (3, 5, 8)):
            raise ValueError("Invalid edge_roll_deg")
        if operation in ("edge_author", "edge_native", "edge_gpu"):
            if any(c[k] is None for k in ("probe_limb", "edge_side", "edge_roll_deg")):
                raise ValueError("Edge probes require explicit limb, side and roll")
        elif c["edge_side"] is not None or c["edge_roll_deg"] is not None:
            raise ValueError("Edge parameters require an explicit edge operation")
        tasks = c["task_list"]
        if operation in ("legacy_probe", "legacy_video") and tasks is not None:
            raise ValueError("Legacy comparisons require absent contact tasks")
        if tasks is None and operation not in ("author", "edge_author", "import", "monitor_probe", "legacy_probe", "legacy_video"):
            raise ValueError("This operation requires an explicit contact task_list")
        if tasks is not None:
            if (not isinstance(tasks, list) or len(tasks) not in (1, c["nworld"])
                    or any(not isinstance(task, dict) or task.get("schema") != "contact_task_v1" for task in tasks)):
                raise ValueError("Supply one contact_task_v1 object or one per world")
            # Load only the fixed pure contract, never a package initializer/backend.
            if not TASK_CONTRACT.is_file():
                raise ValueError("Pure src/boulder_v1/contact_task.py contract is not available yet")
            package = ModuleType("_contact_task_campaign_contract")
            package.__path__ = [str(TASK_CONTRACT.parent)]
            sys.modules[package.__name__] = package
            spec = importlib.util.spec_from_file_location(package.__name__ + ".contact_task", TASK_CONTRACT)
            api = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = api
            spec.loader.exec_module(api)
            c["task_list"] = [api.validate_task(task) for task in tasks]
        return c

    def reserve(self, config, runtime_cap_s=7200):
        # Normalize first so the parent's prospective V2 insertion cannot reach this account.
        return super().reserve(self.validate_config(config), runtime_cap_s)

    def quota(self, c):
        if (c.get("quota_contract") != QUOTA_CONTRACT or type(c.get("quota_version")) is not int
                or c["quota_version"] != QUOTA_VERSION):
            raise ValueError("Require frozen contact-task quota_contract/quota_version")
        # Every counter is local; parent versions and formulas have no meaning here.
        q = dict(episodes=0, evaluation=0, teacher=0, policy_decisions=0, native_intervals=0, optimizer_updates=0)
        mode = c["mode"]
        if mode == "pose_opt":
            q["optimizer_updates"] = c["updates"]
        elif mode == "gpu_validate":
            q["policy_decisions"] = 32 * c["decisions"] * c["nworld"]
        elif mode == "gpu_eval":
            q["policy_decisions"] = 8 * c["decisions"] * c["nworld"]
        elif mode == "gpu_train":
            q.update(policy_decisions=c["nworld"] * (c["updates"] * c["horizon"] + 2 * 500),
                optimizer_updates=4 * c["updates"])
        elif mode == "native_qual":
            q.update(episodes=1, native_intervals=30000, policy_decisions=c["decisions"])
        elif mode != "video_export":
            raise ValueError("Unknown frozen quota mode")
        return q


def main(argv=None):
    return stage.main(argv, supervisor_type=Supervisor)


if __name__ == "__main__":
    raise SystemExit(main())
