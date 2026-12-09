#!/usr/bin/env python3
"""User-operated Track A training, monitoring, evaluation, and video rendering CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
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

C_LANDING_LAYOUT = "asymmetric_high_step"
C_RELEASE_LAYOUT = "c_release_high_step"
C_CONNECTED_LAYOUT = "c_connected_high_step"
DIVERSE_FOOT_TASK = "diverse_foot"
ACTIVE_REFERENCE_TASK = "active_reference"
GOAL_CONTROL_TASK = "goal_control"
TRANSFER_TASK = "transfer"
SUPPORT_TASK = "support"
RELEASE_TASK = "release"
CONNECTED_TASK = "connected"
CORE_CONNECTED_TASK = "core_connected"
CONNECTED_CASE_TASKS = (CONNECTED_TASK, CORE_CONNECTED_TASK)
SOURCE_CASE_TASKS = (RELEASE_TASK, *CONNECTED_CASE_TASKS)
DIVERSE_CASE_TASKS = (DIVERSE_FOOT_TASK, ACTIVE_REFERENCE_TASK)
FIXED_CASE_TASKS = (TRANSFER_TASK, SUPPORT_TASK, *SOURCE_CASE_TASKS)
CASE_TASK_PRESETS = {task: f"unified_c_{task}_v1" for task in (*DIVERSE_CASE_TASKS, GOAL_CONTROL_TASK, *FIXED_CASE_TASKS)}
C_HIGH_STEP_TASKS = {"landing": "C landing", "foot_motion": "C foot motion", DIVERSE_FOOT_TASK: "C diverse foot",
                     ACTIVE_REFERENCE_TASK: "C active reference", TRANSFER_TASK: "C transfer"}
DIVERSE_FOOT_CHOICES = dict(distribution=("nominal", "fixed", "progressive"), eval_bank=("train", "development", "final"))
FIXED_CASE_FAMILIES = {TRANSFER_TASK: ("land_near", "land_approach", "land_move"),
                        SUPPORT_TASK: ("support_shift", "unload", "hand_support"),
                         RELEASE_TASK: ("release_ready", "release_light", "release_moderate", "release_loaded"),
                         **{task: ("connected", "connected_mixed", "improved_release") for task in CONNECTED_CASE_TASKS}}
SUPPORT_LAYOUTS = ("easy_slab", "compact_anchor")
DIVERSE_FOOT_MAX_DIFFICULTY = 4
GOAL_HAND_LAYOUT, GOAL_HAND_FAMILY = "slab_hand", "detached_hand"
GOAL_LAYOUTS = ("compact_anchor", "easy_slab", "easy_slab_offset", GOAL_HAND_LAYOUT)
GOAL_STAGE_FAMILIES = ("shift", "rise", "heel", "unload", "contact_transition")
GOAL_CHOICES = dict(capability=("baseline", "grip_90"), goal_family=(*GOAL_STAGE_FAMILIES, GOAL_HAND_FAMILY),
                    distribution=("fixed", "sequential", "mixed", "adaptive"), eval_bank=DIVERSE_FOOT_CHOICES["eval_bank"])
GOAL_DEFAULT_RETENTION = .4
GOAL_ONLY_SETTINGS = ("capability", "goal_family", "retention")
FOOT_MOTION_BOUNDS = {"motion_duration": (1.2, 3.0), "motion_distance": (.08, .14)}
UNIFIED_TRAIN_LAYOUTS = ("compact_anchor", "wide")
UNIFIED_EVAL_LAYOUTS = (*UNIFIED_TRAIN_LAYOUTS, C_LANDING_LAYOUT)
WHOLE_BODY_DEV_LAYOUTS = (C_LANDING_LAYOUT, "slab", "overhang")
WHOLE_BODY_EVAL_LAYOUTS = (*UNIFIED_TRAIN_LAYOUTS, *WHOLE_BODY_DEV_LAYOUTS)
WHOLE_BODY_TASK = "whole_body_stance_v1"
EXPERIMENTAL_STANCE_CHOICES = dict(shoe=("stock", "toe-v1"), motion_profile=("cubic", "quintic"))
WHOLE_BODY_CHOICES = dict(task=("shift", "unload", "edge", "hold", "traverse", "excursion", *C_HIGH_STEP_TASKS,
                               GOAL_CONTROL_TASK, SUPPORT_TASK, *SOURCE_CASE_TASKS), side=("right", "left"),
                          controller=("residual", "locked"), schedule=("standard", "coherent", "persistent"),
                          exploration=("independent", "coordinated"), reset_bank=("nominal", "perturbed", "heldout"),
                          **EXPERIMENTAL_STANCE_CHOICES)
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

for _suffix, _variant in (
    ("a", "track-a-v1"),
    ("b", "body-v1"),
    ("c", "directional-v1"),
):
    _name = f"unified_attach_{_suffix}_v1"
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
for _suffix in ("a", "b", "c"):
    _name = f"unified_reach_{_suffix}_v1"
    _attachment = PRESETS[f"unified_attach_{_suffix}_v1"].worker
    PRESETS[_name] = PresetSpec(
        name=_name,
        description=f"Opt-in progressive reach PPO from scratch ({_attachment['unified_variant']}, starts at stage 1).",
        worker=dict(_attachment, progressive_reach=dict(stage=1, direction="normal", orientation_deg=0.0, mode="fixed")),
    )


def normalize_whole_body(raw: dict) -> dict:
    diverse_keys = DIVERSE_FOOT_CHOICES.keys() | {"difficulty"}
    if isinstance(raw, dict) and raw.get("task") in FIXED_CASE_TASKS:
        task = raw["task"]
        choices = dict(goal_family=FIXED_CASE_FAMILIES[task], distribution=("fixed",), eval_bank=DIVERSE_FOOT_CHOICES["eval_bank"])
        if raw.keys() - (choices.keys() | {"task"}):
            raise ValueError(f"whole_body.{task} accepts only --stance-goal-family, --stance-distribution and --stance-eval-bank")
        result = dict(task=task)
        for key, values in choices.items():
            value = raw.get(key, values[0])
            if value not in values:
                raise ValueError(f"Invalid whole_body.{key} for {task}: {value!r}; expected one of {values}")
            result[key] = value
        return result
    if isinstance(raw, dict) and raw.get("task") == GOAL_CONTROL_TASK:
        if raw.keys() - (GOAL_CHOICES.keys() | {"task", "difficulty", "retention"}):
            raise ValueError("whole_body.goal_control accepts only goal-control stance settings")
        result = dict(task=GOAL_CONTROL_TASK)
        for key, choices in GOAL_CHOICES.items():
            value = raw.get(key, choices[0])
            if value not in choices:
                raise ValueError(f"Invalid whole_body.{key}: {value!r}; expected one of {choices}")
            result[key] = value
        difficulty = raw.get("difficulty", 0)
        if type(difficulty) is not int or not 0 <= difficulty < len(GOAL_STAGE_FAMILIES):
            raise ValueError("whole_body.difficulty must be an integer in [0, 4]")
        result["difficulty"] = difficulty
        if "retention" in raw and result["distribution"] not in ("mixed", "adaptive"):
            raise ValueError("--stance-retention requires the mixed or adaptive goal-control distribution")
        if result["distribution"] in ("mixed", "adaptive"):
            retention = raw.get("retention", GOAL_DEFAULT_RETENTION)
            if type(retention) not in (int, float) or not 0. <= retention <= 1.:
                raise ValueError("whole_body.retention must be a fraction in [0, 1]")
            if result["distribution"] == "adaptive" and retention == 1.:
                raise ValueError("Adaptive goal-control retention must be less than 1 to retain current-family cases")
            result["retention"] = float(retention)
        return result
    if isinstance(raw, dict) and raw.keys() & set(GOAL_ONLY_SETTINGS):
        raise ValueError("--stance-capability, --stance-goal-family and --stance-retention require goal_control")
    if not isinstance(raw, dict) or raw.keys() - (WHOLE_BODY_CHOICES.keys() | FOOT_MOTION_BOUNDS.keys() | diverse_keys):
        raise ValueError("whole_body contains an unknown stance setting")
    # Keep opt-in settings absent when unspecified, including in old checkpoint contracts.
    result = {key: raw.get(key, choices[0]) for key, choices in WHOLE_BODY_CHOICES.items()
              if key in raw or key in ("task", "side", "controller")}
    for key, choices in WHOLE_BODY_CHOICES.items():
        if key not in result:
            continue
        if result[key] not in choices:
            raise ValueError(f"Invalid whole_body.{key}: {result[key]!r}; expected one of {choices}")
    if result["task"] in DIVERSE_CASE_TASKS:
        if result.get("shoe", "toe-v1") != "toe-v1":
            raise ValueError(f"{C_HIGH_STEP_TASKS[result['task']]} requires the calibrated toe-v1 shoe")
        result["shoe"] = "toe-v1"
        for key, choices in DIVERSE_FOOT_CHOICES.items():
            value = raw.get(key, {"distribution": "fixed", "eval_bank": "train"}[key])
            if value not in choices:
                raise ValueError(f"Invalid whole_body.{key}: {value!r}; expected one of {choices}")
            result[key] = value
        difficulty = raw.get("difficulty", DIVERSE_FOOT_MAX_DIFFICULTY)
        if type(difficulty) is not int or not 0 <= difficulty <= DIVERSE_FOOT_MAX_DIFFICULTY:
            raise ValueError("whole_body.difficulty must be an integer in [0, 4]")
        result["difficulty"] = difficulty
    elif raw.keys() & diverse_keys:
        raise ValueError("--stance-distribution, --stance-eval-bank and --stance-difficulty require diverse_foot, active_reference or goal_control")
    if result["task"] != "foot_motion":
        if result.get("shoe") == "toe-v1" and result["task"] not in DIVERSE_CASE_TASKS:
            raise ValueError("whole_body.shoe=toe-v1 requires C high-step foot motion (--stance-task foot_motion)")
        if "motion_profile" in result:
            raise ValueError("whole_body.motion_profile requires --stance-task foot_motion")
    if result["task"] in ("traverse", "excursion") and result.get("exploration") == "coordinated":
        raise ValueError("This large-movement task requires independent coordinates")
    if label := C_HIGH_STEP_TASKS.get(result["task"]):
        if result["side"] != "right" or result.get("reset_bank", "nominal") != "nominal":
            raise ValueError(f"{label} requires side='right' and the nominal reset bank")
        if (result["controller"] != "residual" or result.get("schedule", "standard") != "standard"
                or result.get("exploration", "independent") != "independent"):
            raise ValueError(f"{label} requires standard independent residual control")
    for key, (low, high) in FOOT_MOTION_BOUNDS.items():
        if key not in raw:
            continue
        if result["task"] != "foot_motion":
            raise ValueError(f"whole_body.{key} requires --stance-task foot_motion")
        value = raw[key]
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"Invalid whole_body.{key}: {value!r}; expected a number in [{low}, {high}]")
        result[key] = float(value)
    return result


for _suffix in ("b", "c"):
    _name = f"unified_stance_{_suffix}_v1"
    _stance = dict(PRESETS[f"unified_attach_{_suffix}_v1"].worker, task=WHOLE_BODY_TASK, initial_std=.18,
                   whole_body=normalize_whole_body({}))
    _stance.pop("limb")
    PRESETS[_name] = PresetSpec(
        name=_name,
        description=f"Opt-in whole-body stance PPO from scratch ({_stance['unified_variant']}).",
        worker=_stance,
    )

PRESETS["unified_stance_c_unload_v1"] = PresetSpec(
    name="unified_stance_c_unload_v1",
    description="C compact right-foot unload PPO with coherent scheduling and coordinated exploration; BC is opt-in.",
    worker=dict(PRESETS["unified_stance_c_v1"].worker, learning_rate=.00004,
                whole_body=normalize_whole_body(dict(task="unload", schedule="coherent", exploration="coordinated"))),
)

PRESETS["unified_c_landing_v1"] = PresetSpec(
    name="unified_c_landing_v1",
    description="Experimental C right-foot landing PPO from a calibrated 10 mm high-step hover; not full transfer.",
    worker=dict(PRESETS["unified_stance_c_v1"].worker, unified_layout=C_LANDING_LAYOUT,
                learning_rate=.00004, initial_std=.12, whole_body=normalize_whole_body(dict(task="landing"))),
)

PRESETS["unified_c_foot_motion_v1"] = PresetSpec(
    name="unified_c_foot_motion_v1",
    description="Experimental detached C right-foot motion PPO from the calibrated high-step reverse hover; not landing or transfer.",
    worker=dict(PRESETS["unified_c_landing_v1"].worker, whole_body=normalize_whole_body(dict(task="foot_motion"))),
)

_foot_motion = PRESETS["unified_c_foot_motion_v1"].worker
PRESETS["unified_c_toe_foot_motion_v1"] = PresetSpec(
    name="unified_c_toe_foot_motion_v1",
    description="Experimental toe-v1 shoe for detached C high-step right-foot motion; not landing or transfer.",
    worker=dict(_foot_motion, whole_body=dict(_foot_motion["whole_body"], shoe="toe-v1")),
)

PRESETS["unified_c_diverse_foot_v1"] = PresetSpec(
    name="unified_c_diverse_foot_v1",
    description="Opt-in C detached right-foot motion across calibrated Toe-v1 high-step conditions.",
    worker=dict(_foot_motion, whole_body=normalize_whole_body(dict(task=DIVERSE_FOOT_TASK))),
)
PRESETS["unified_c_active_reference_v1"] = PresetSpec(
    name="unified_c_active_reference_v1",
    description="C detached right-foot motion with a separate reference-rate action (31 actions).",
    worker=dict(_foot_motion, whole_body=normalize_whole_body(dict(task=ACTIVE_REFERENCE_TASK))),
)
PRESETS["unified_c_goal_control_v1"] = PresetSpec(
    name="unified_c_goal_control_v1",
    description="Goal-conditioned C stance PPO with fixed or staged physical goal families (40 actions).",
    worker=dict(PRESETS["unified_stance_c_v1"].worker, whole_body=normalize_whole_body(dict(task=GOAL_CONTROL_TASK))),
)
PRESETS["unified_c_transfer_v1"] = PresetSpec(
    name="unified_c_transfer_v1",
    description="C high-step landing from admitted detached-foot starts (31 actions, fixed case banks).",
    worker=dict(PRESETS["unified_c_landing_v1"].worker, whole_body=normalize_whole_body(dict(task=TRANSFER_TASK))),
)
PRESETS["unified_c_support_v1"] = PresetSpec(
    name="unified_c_support_v1",
    description="C support shift or unload on easy slab or compact anchor (40 actions, fixed case banks).",
    worker=dict(PRESETS["unified_stance_c_v1"].worker, unified_layout="easy_slab",
                whole_body=normalize_whole_body(dict(task=SUPPORT_TASK))),
)
PRESETS["unified_c_release_v1"] = PresetSpec(
    name="unified_c_release_v1",
    description="C high-step source release with fixed case banks (31 actions), from scratch or an exact release resume.",
    worker=dict(PRESETS["unified_c_landing_v1"].worker, unified_layout=C_RELEASE_LAYOUT,
                whole_body=normalize_whole_body(dict(task=RELEASE_TASK))),
)
PRESETS["unified_c_connected_v1"] = PresetSpec(
    name="unified_c_connected_v1",
    description="C connected high-step PPO with fixed case banks (40 actions), from scratch or an exact connected resume.",
    worker=dict(PRESETS["unified_c_landing_v1"].worker, unified_layout=C_CONNECTED_LAYOUT,
                whole_body=normalize_whole_body(dict(task=CONNECTED_TASK))),
)
PRESETS["unified_c_core_connected_v1"] = PresetSpec(
    name="unified_c_core_connected_v1",
    description="Opt-in C core connected PPO (40 actions, frozen identity normalization and dual checkpoint pins).",
    worker=dict(PRESETS["unified_c_connected_v1"].worker, task=CORE_CONNECTED_TASK,
                whole_body=normalize_whole_body(dict(task=CORE_CONNECTED_TASK))),
)


def case_policy_task(condition: dict) -> str | None:
    task = condition.get("task")
    return task if task in CASE_TASK_PRESETS else None


def validate_stance_job(condition: dict, variant: str, operation: str, *, saved_condition: dict | None = None) -> None:
    task = condition["task"]
    label = {GOAL_CONTROL_TASK: "C goal control", SUPPORT_TASK: "C support", RELEASE_TASK: "C release",
             CONNECTED_TASK: "C connected", CORE_CONNECTED_TASK: "C core connected"}.get(
        task, C_HIGH_STEP_TASKS.get(task))
    if label and variant != "directional-v1":
        raise ValueError(f"{label} requires variant C (directional-v1)")
    if case_policy_task(condition):
        if operation == "train" and condition["eval_bank"] != "train":
            raise ValueError(f"{label} development and final banks are evaluation-only")
        if condition["distribution"] == "nominal" and condition["eval_bank"] != "train":
            raise ValueError(f"{label} nominal comparison is not a held-out bank")
        if task == GOAL_CONTROL_TASK and operation == "evaluate":
            distribution = condition["distribution"]
            saved_adaptive = (saved_condition or {}).get("distribution") == "adaptive"
            if distribution == "adaptive" or (saved_adaptive and distribution not in ("fixed", "mixed")):
                raise ValueError("Adaptive goal control is training-only; evaluation requires an explicit "
                                 "--stance-distribution fixed or mixed override")
    validate_whole_body_reset_bank(condition.get("reset_bank", "nominal"), variant, operation)


def validate_unified_layout(layout: str, operation: str, *, condition: dict | None) -> None:
    task = condition["task"] if condition is not None else None
    if task in SOURCE_CASE_TASKS:
        required_layout = C_RELEASE_LAYOUT if task == RELEASE_TASK else C_CONNECTED_LAYOUT
        if layout != required_layout:
            raise ValueError(f"C {task} requires layout {required_layout!r}")
        return
    if task == SUPPORT_TASK:
        if condition["goal_family"] == "hand_support":
            if layout != GOAL_HAND_LAYOUT:
                raise ValueError("The experimental hand_support family requires slab_hand")
            return
        if layout not in SUPPORT_LAYOUTS:
            raise ValueError(f"Layout {layout!r} is outside the C support fixture partition: {SUPPORT_LAYOUTS}")
        return
    if task == GOAL_CONTROL_TASK:
        if layout not in GOAL_LAYOUTS:
            raise ValueError(f"Layout {layout!r} is outside the goal-control fixture partition: {GOAL_LAYOUTS}")
        if (layout == GOAL_HAND_LAYOUT) != (condition["goal_family"] == GOAL_HAND_FAMILY):
            raise ValueError("Layout 'slab_hand' and goal family 'detached_hand' must be used together")
        if layout == GOAL_HAND_LAYOUT and (condition["distribution"] != "fixed" or condition["capability"] != "baseline"):
            raise ValueError("The slab_hand/detached_hand pairing requires fixed distribution and baseline capability")
        if layout == "easy_slab_offset" and (operation != "evaluate" or condition["eval_bank"] != "final"):
            raise ValueError("Layout 'easy_slab_offset' requires the final evaluation bank")
        return
    if label := C_HIGH_STEP_TASKS.get(task):
        if layout != C_LANDING_LAYOUT:
            raise ValueError(f"{label} requires layout {C_LANDING_LAYOUT!r}")
        return
    layouts = UNIFIED_TRAIN_LAYOUTS if operation == "train" else (
        WHOLE_BODY_EVAL_LAYOUTS if condition is not None else UNIFIED_EVAL_LAYOUTS)
    if layout not in layouts:
        partition = "whole-body stance" if condition is not None else "attachment"
        raise ValueError(f"Layout {layout!r} is outside this job's {partition} partition: {layouts}")


def validate_whole_body_reset_bank(reset_bank: str, variant: str, operation: str) -> None:
    if reset_bank != "nominal" and variant != "directional-v1":
        raise ValueError(f"whole_body.reset_bank={reset_bank} requires variant C (directional-v1)")
    if reset_bank == "heldout" and operation != "evaluate":
        raise ValueError("whole_body.reset_bank=heldout is evaluation-only")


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
    cache = Path(os.environ["BOULDER_LOCAL_CACHE_ROOT"]).resolve() if "BOULDER_LOCAL_CACHE_ROOT" in os.environ else run_root
    warp_cache = cache / "warp-cache"
    jax_cache = cache / "jax-cache"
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
    stance = "whole_body" in source
    stance_overrides = {key: value for key in (*WHOLE_BODY_CHOICES, *FOOT_MOTION_BOUNDS, *DIVERSE_FOOT_CHOICES,
                                              "difficulty", *GOAL_ONLY_SETTINGS)
                        if (value := getattr(args, f"stance_{key}", None)) is not None}
    if stance_overrides and not stance:
        raise ValueError("--stance-* options require a unified_stance or C high-step preset, or a whole-body checkpoint")
    if not source.get("unified_variant"):
        if args.unified_layout is not None or limb is not None:
            raise ValueError("--unified-layout and --limb require a unified run")
        return {}
    if args.bank is not None:
        raise ValueError("--bank is not supported for unified runs")
    if args.rollout_backend == "reference":
        raise ValueError("Unified runs require the optimized rollout backend")
    layout = args.unified_layout or source["unified_layout"]
    operation = "train" if args.command == "start" else "evaluate"
    task = case_policy_task(source.get("whole_body", {}))
    cfg = dict(task=CORE_CONNECTED_TASK if task == CORE_CONNECTED_TASK else WHOLE_BODY_TASK if stance else source["task"],
               unified_variant=source["unified_variant"], unified_layout=layout)
    if stance:
        if limb is not None:
            raise ValueError("--limb is not supported for whole-body stance; use --stance-side")
        saved = source["whole_body"]
        requested = dict(saved, **stance_overrides)
        if case_policy_task(requested) != case_policy_task(saved):
            task = case_policy_task(requested) or case_policy_task(saved)
            raise ValueError(f"Use {CASE_TASK_PRESETS[task]} (or its checkpoint) for {task}; task cannot cross its policy ABI")
        if (requested.get("task") == GOAL_CONTROL_TASK and requested.get("distribution") not in ("mixed", "adaptive")
                and "retention" not in stance_overrides):
            requested.pop("retention", None)
        condition = normalize_whole_body(requested)
        validate_stance_job(condition, cfg["unified_variant"], operation, saved_condition=saved)
        checkpoint_backed = args.resume is not None if operation == "train" else not args.initial_policy
        if checkpoint_backed:
            checkpoint_job = "Exact resume" if operation == "train" else "Frozen evaluation"
            if (operation == "evaluate" and condition["task"] in CONNECTED_CASE_TASKS
                    and condition["goal_family"] != saved["goal_family"]):
                raise ValueError("Frozen evaluation requires the saved C connected family; only the case bank may change")
            for key, choices in EXPERIMENTAL_STANCE_CHOICES.items():
                default = choices[0]
                if condition.get(key, default) != saved.get(key, default):
                    raise ValueError(f"{checkpoint_job} requires the saved whole_body.{key}; "
                                     f"omit changed --stance-{key.replace('_', '-')} overrides")
                # Restating an implicit default must not change a historical checkpoint contract.
                if key not in saved:
                    condition.pop(key, None)
        cfg["whole_body"] = condition
    else:
        cfg["limb"] = limb or source["limb"]
    validate_unified_layout(layout, operation, condition=cfg.get("whole_body"))
    return cfg


def _recorded_config(path: Path, key: str) -> dict:
    return json.loads(path.read_text()).get(key, {}) if path.is_file() else {}


def _checkpoint_source(ckpt: Path, fallback: dict, manifest: dict) -> dict:
    recorded_run = _recorded_config(ckpt.parent / "run.json", "config")
    source = recorded_run or fallback.copy()
    worker = manifest.get("contracts", {}).get("unified_worker")
    if worker and "whole_body" in worker:
        # Use the admitted condition even when the checkpoint was copied or the run root reused.
        source.update(task=WHOLE_BODY_TASK, unified_variant=worker["variant"], unified_layout=worker["layout"],
                      whole_body=worker["whole_body"])
        for key in ("seed", "nworld"):
            if key in worker:
                source[key] = worker[key]
        if case_policy_task(worker["whole_body"]) and "rollout_horizon" in worker:
            source["rollout_horizon"] = worker["rollout_horizon"]
        source.pop("limb", None)
        source.pop("progressive_reach", None)
    elif worker and not recorded_run:
        source.update(task="attachment", unified_variant=worker["variant"],
                      unified_layout=worker["layout"], limb=worker["limb"])
        source.pop("whole_body", None)
        source.pop("progressive_reach", None)
    task = case_policy_task(source.get("whole_body", {}))
    if task in SOURCE_CASE_TASKS and case_policy_task((worker or {}).get("whole_body", {})) != task:
        raise ValueError(f"C {task} requires a checkpoint manifest with the {task} policy ABI")
    curriculum = manifest.get("curriculum")
    if isinstance(curriculum, dict) and "progressive_reach" in curriculum:
        recorded = source.get("progressive_reach", {})
        reach = dict(curriculum["progressive_reach"])
        if "promotion_report" in recorded:
            reach["promotion_report"] = recorded["promotion_report"]
        return dict(source, progressive_reach=reach)
    return source


def _progressive_reach_config(args, source: dict, *, preset_reach: dict | None = None) -> dict:
    reach = source.get("progressive_reach")
    overrides = {key: value for key, value in dict(
        stage=args.stage, direction=args.approach_direction, orientation_deg=args.orientation_deg,
        mode=args.curriculum_mode, replay_fraction=args.replay_fraction, response=args.reach_response,
    ).items() if value is not None}
    if args.start_distance_mm is not None:
        overrides["distance_m"] = [bound / 1000.0 for bound in args.start_distance_mm]
    if args.promotion_report is not None:
        overrides["promotion_report"] = str(args.promotion_report.resolve())
    if reach is None:
        if not overrides:
            return {}
        if preset_reach is None:
            raise ValueError("Progressive reach options require a unified_reach preset or checkpoint")
        reach = preset_reach
    # Leave stage-specific distance defaults and geometry validation to the worker.
    return {"progressive_reach": dict(reach, **overrides)}


def _checkpoint_pin(ckpt: Path) -> dict:
    state = ckpt / "state.npz"
    if not state.is_file():
        raise FileNotFoundError(f"Checkpoint missing state.npz: {ckpt}")
    return dict(checkpoint=str(ckpt), checkpoint_state_sha256=_sha256(state))


def _checkpoint_inputs(ckpt: Path, args, *, latest: dict | None = None, require_core: bool = False):
    pins = _checkpoint_pin(ckpt)
    candidate = ckpt / "manifest.json"
    raw = candidate.read_bytes() if candidate.is_file() else None
    supplied = (args.checkpoint_manifest_sha256, args.checkpoint_state_sha256)
    if any(pin is not None for pin in supplied) and not all(pin is not None for pin in supplied):
        raise ValueError("Pass both checkpoint SHA-256 pins together")
    explicit = supplied[0] is not None
    manifest_sha = hashlib.sha256(raw).hexdigest() if raw is not None else None
    state_sha = pins["checkpoint_state_sha256"]
    # If external pins are available, authenticate before inspecting manifest metadata.
    if explicit and supplied != (manifest_sha, state_sha):
        raise ValueError("Explicit checkpoint manifest/state pin mismatch")
    if latest is not None and "manifest_sha256" in latest and (
            latest.get("manifest_sha256"), latest.get("state_sha256")) != (manifest_sha, state_sha):
        raise ValueError("latest.json checkpoint manifest/state pin mismatch")
    manifest = json.loads(raw) if raw is not None else {}
    condition = manifest.get("contracts", {}).get("unified_worker", {}).get("whole_body", {})
    core = case_policy_task(condition) == CORE_CONNECTED_TASK
    if require_core and not core:
        raise ValueError("Use a matching preset and checkpoint manifest; checkpoints cannot cross the stance task's policy ABI")
    if core or explicit:
        if candidate.is_symlink() or (ckpt / "state.npz").is_symlink() or manifest.get("state_sha256") != state_sha:
            raise ValueError("Invalid checkpoint manifest/state binding")
        if core and latest is not None and not explicit and latest.get("manifest_sha256") != manifest_sha:
            raise ValueError("Core latest.json must record both checkpoint pins")
        pins["checkpoint_manifest_sha256"] = manifest_sha
    return pins, manifest


def build_worker_config(args) -> dict:
    spec = PRESETS[args.preset]
    cfg = json.loads(json.dumps(spec.worker))
    task = case_policy_task(cfg.get("whole_body", {}))
    if task in SOURCE_CASE_TASKS:
        if args.initialize_from is not None:
            raise ValueError(f"C {task} starts from scratch or an exact resume; --initialize-from is not supported")
        if args.stance_bc_steps is not None or args.stance_bc_only or args.stance_bc_features is not None:
            raise ValueError(f"C {task} does not support --stance-bc-* options")
    if args.stance_ppo_lr is not None:
        if "whole_body" not in cfg or not 0. < args.stance_ppo_lr <= .001:
            raise ValueError("--stance-ppo-lr requires a stance preset and a rate in (0, .001]")
        cfg["learning_rate"] = args.stance_ppo_lr
    if args.stance_initial_std is not None:
        if "whole_body" not in cfg or args.resume is not None or not 0. < args.stance_initial_std <= 1.:
            raise ValueError("--stance-initial-std requires fresh stance training and a standard deviation in (0, 1]")
        cfg["initial_std"] = args.stance_initial_std
    if args.stance_initial_std_groups is not None:
        if "whole_body" not in cfg or args.resume is not None or args.initialize_from is not None:
            raise ValueError("--stance-initial-std-groups requires fresh stance training without a checkpoint")
        cfg["initial_std_groups"] = args.stance_initial_std_groups
    if args.stance_bc_steps is not None or args.stance_bc_only or args.stance_bc_features is not None:
        if "whole_body" not in cfg or cfg["operation"] != "train":
            raise ValueError("--stance-bc-* options require a unified_stance training preset or C high-step training preset")
        if args.resume is not None:
            raise ValueError("--stance-bc-* options are incompatible with --resume")
        if args.stance_bc_steps is None:
            raise ValueError("--stance-bc-only requires --stance-bc-steps")
        if args.stance_bc_steps <= 0:
            raise ValueError("--stance-bc-steps must be a positive integer")
        cfg["stance_bc_steps"] = args.stance_bc_steps
        if args.stance_bc_features is not None:
            cfg["stance_bc_features"] = args.stance_bc_features
        if args.stance_bc_only:
            cfg["stance_bc_only"] = True
    if args.initialize_from is not None and (not cfg.get("unified_variant") or cfg["operation"] != "train"):
        raise ValueError("--initialize-from requires a unified training preset")
    source = cfg.copy()
    ckpt_path = args.resume or args.initialize_from
    if ckpt_path is not None:
        ckpt = ckpt_path.resolve()
        pins, manifest = _checkpoint_inputs(ckpt, args, require_core=task == CORE_CONNECTED_TASK)
        cfg.update(pins)
        saved = _checkpoint_source(ckpt, source, manifest)
        if case_policy_task(saved.get("whole_body", {})) != case_policy_task(source.get("whole_body", {})):
            raise ValueError("Use a matching preset and checkpoint; checkpoints cannot cross the stance task's policy ABI")
        if args.resume and cfg.get("unified_variant"):
            if "whole_body" in source or "whole_body" in saved:
                if ("whole_body" not in source or "whole_body" not in saved
                        or saved.get("unified_variant", source["unified_variant"]) != source["unified_variant"]):
                    raise ValueError("Use a matching whole-body preset to resume a whole-body checkpoint")
                source["whole_body"] = saved["whole_body"]
                cfg["nworld"] = saved.get("nworld", cfg["nworld"])
                if case_policy_task(saved["whole_body"]):
                    for key in ("nworld", "rollout_horizon"):
                        if key in saved:
                            source[key] = saved[key]
            for key in ("unified_layout", "limb", "seed"):
                if key in saved:
                    source[key] = saved[key]
            if "progressive_reach" in saved:
                source["progressive_reach"] = saved["progressive_reach"]
            else:
                source.pop("progressive_reach", None)
    elif args.checkpoint_manifest_sha256 is not None or args.checkpoint_state_sha256 is not None:
        raise ValueError("Checkpoint pins require --resume or --initialize-from")
    unified = _unified_task_config(args, source)
    if unified:
        cfg.update(unified)
        if args.resume and "whole_body" in unified:
            stance = unified["whole_body"]
            saved_stance = source["whole_body"]
            exact_tasks = {"foot_motion", *CASE_TASK_PRESETS}
            if (exact_tasks & {stance["task"], saved_stance.get("task")}
                     and stance != normalize_whole_body(saved_stance)):
                task = stance["task"]
                label = f"C {task}" if task in (SUPPORT_TASK, *SOURCE_CASE_TASKS) else C_HIGH_STEP_TASKS.get(task, "C goal control")
                raise ValueError(f"Exact resume requires the saved {label} condition; omit changed --stance-* overrides")
            if case_policy_task(stance) and stance["task"] != DIVERSE_FOOT_TASK:
                if unified["unified_layout"] != source["unified_layout"] or args.seed not in (None, source["seed"]):
                    raise ValueError("Exact resume requires the saved layout and seed")
            if stance["task"] in C_HIGH_STEP_TASKS or case_policy_task(stance):
                # Let the worker restore saved PPO settings instead of imposing fresh preset defaults.
                cfg.pop("initial_std", None)
                cfg.pop("initial_std_groups", None)
                if args.stance_ppo_lr is None:
                    cfg.pop("learning_rate", None)
    else:
        cfg["bank"] = str(_resolve_repo_path(args.bank or cfg["bank"], BANKS))
    cfg.pop("progressive_reach", None)
    cfg.update(_progressive_reach_config(args, source, preset_reach=spec.worker.get("progressive_reach")))
    if args.initialize_from is not None:
        cfg["checkpoint_mode"] = "initialize"
    if cfg.get("checkpoint"):
        cfg["checkpoint"] = str(_resolve_repo_path(cfg["checkpoint"]))
    if args.worlds is not None:
        cfg["nworld"] = int(args.worlds)
        if cfg["nworld"] >= 32:
            cfg["compact_pools"] = True
    if args.horizon is not None:
        cfg["rollout_horizon"] = int(args.horizon)
    if args.resume and case_policy_task(cfg.get("whole_body", {})):
        batch = {key: source[key] for key in ("nworld", "rollout_horizon") if key in source}
        if any((args.worlds if key == "nworld" else args.horizon) not in (None, value) for key, value in batch.items()):
            raise ValueError("Exact resume requires the saved world count and rollout horizon")
        cfg.update(batch)
    if args.updates is not None:
        cfg["updates"] = int(args.updates)
        cfg.pop("max_transitions", None)
    elif args.transitions is not None:
        cfg.pop("updates", None)
        cfg["max_transitions"] = int(args.transitions)
    if args.checkpoint_every is not None:
        cfg["checkpoint_every"] = int(args.checkpoint_every)
    cfg["seed"] = source["seed"] if args.seed is None else args.seed
    if args.rollout_backend is not None:
        cfg["rollout_backend"] = args.rollout_backend
    for key in ("epochs", "minibatches"):
        if (value := getattr(args, key)) is not None:
            if not unified or cfg["operation"] != "train" or value < 1:
                raise ValueError(f"--{key} requires unified training and a positive integer")
            cfg[key] = value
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
    cfg = build_worker_config(args)
    if args.resume or args.initialize_from:
        ckpt = Path(cfg["checkpoint"])
        if run_root.is_relative_to(ckpt) or (
            (ckpt.parent / "run.json").is_file() and run_root.is_relative_to(ckpt.parent)
        ):
            raise ValueError("Use a --run-root outside the source run and checkpoint directories")
    run_root.mkdir(parents=True, exist_ok=True)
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
    if args.initial_policy:
        if args.checkpoint_manifest_sha256 is not None or args.checkpoint_state_sha256 is not None:
            raise ValueError("Checkpoint pins cannot be used with --initial-policy")
        if args.preset is not None:
            source = PRESETS[args.preset].worker
        else:
            run_dir = _latest_run_dir(run_root)
            source = (_recorded_config(run_root / "run.json", "config")
                      or (_recorded_config(run_dir / "run.json", "config") if run_dir else {})
                      or _recorded_config(run_root / "session_meta.json", "worker"))
        if not source.get("unified_variant") or source.get("operation") != "train":
            raise ValueError("--initial-policy requires a unified training --preset or --run-root")
        policy_source = {"initial_policy": True}
    else:
        if args.preset is not None or args.seed is not None:
            raise ValueError("Eval --preset and --seed require --initial-policy")
        ckpt = args.checkpoint
        latest = None
        if ckpt is None:
            run_dir = _latest_run_dir(run_root)
            if run_dir is None or not (run_dir / "latest.json").exists():
                raise FileNotFoundError(f"No latest.json checkpoint found under {run_root}; pass --checkpoint")
            latest = json.loads((run_dir / "latest.json").read_text())
            ckpt = Path(latest["checkpoint"])
        ckpt = ckpt.resolve()
        policy_source, manifest = _checkpoint_inputs(ckpt, args, latest=latest)
        # A run root can be reused; prefer the configuration recorded with this checkpoint.
        source = _checkpoint_source(ckpt, _recorded_config(run_root / "session_meta.json", "worker"), manifest)
    unified = _unified_task_config(args, source)
    if unified and args.release:
        raise ValueError("--release is not supported for unified runs")
    if args.mode == "neutral" and "whole_body" not in unified:
        raise ValueError("Neutral witness playback requires a whole-body preset or checkpoint")
    if args.stance_initial_std_groups is not None and (not args.initial_policy or "whole_body" not in unified):
        raise ValueError("--stance-initial-std-groups requires --initial-policy with a stance preset or run")

    profiles = [
        {"label": f"{args.mode}-{seed}", "mode": args.mode, "seed": int(seed)}
        for seed in args.seeds
    ] if args.mode not in ("mean", "hybrid_mean", "zero", "positive", "neutral") else [
        {"label": args.mode, "mode": args.mode}
    ]
    labels = {profile["label"] for profile in profiles}
    profiles.extend({"label": f"random-{seed}", "mode": "random", "seed": seed}
                    for seed in dict.fromkeys(args.random_seed) if f"random-{seed}" not in labels)
    cfg = dict(
        operation="evaluate",
        seed=0,
        rollout_backend=args.rollout_backend,
        profiles=profiles,
        save_all_traces=bool(args.save_traces),
        save_trace_labels=[],
        **policy_source,
    )
    if unified:
        cfg.update(unified, seed=source.get("seed", 0) if args.seed is None else args.seed,
                   nworld=source.get("nworld", 6) if args.worlds is None else args.worlds)
        if args.initial_policy:
            for key in ("learning_rate", "initial_std", "initial_std_groups", "entropy_coefficient", "gamma",
                        "gae_lambda", "epochs", "minibatches"):
                if key in source:
                    cfg[key] = source[key]
            if args.stance_initial_std_groups is not None:
                cfg["initial_std_groups"] = args.stance_initial_std_groups
    else:
        cfg.update(reach=not args.release, nworld=6 if args.worlds is None else args.worlds,
                   bank=str(_resolve_repo_path(args.bank if args.bank is not None else "anchor", BANKS)))
    cfg.update(_progressive_reach_config(args, source))
    eval_root.mkdir(parents=True, exist_ok=True)
    receipt = _execute_runner_job(eval_root, cfg, float(args.runtime_s))
    out = dict(receipt=receipt)
    if receipt["status"] == "succeeded":
        rdir = Path(receipt["run_dir"])
        out["result"] = json.loads((rdir / "result.json").read_text())
        traces = list(rdir.glob("*-traces.npz"))
        if unified and (rdir / UNIFIED_TRACE).is_file():
            traces.append(rdir / UNIFIED_TRACE)
            traces.extend(rdir.glob(f"example-*/{UNIFIED_TRACE}"))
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
    if not args.unified and args.mp4:
        raise ValueError("--mp4 is specific to unified rendering")
    if args.unified:
        if not args.run_root or args.trace or args.model_xml:
            raise ValueError("Unified rendering takes --run-root, not --trace or --model-xml")
        run_root = args.run_root.resolve()
        source = run_root
        if not (source / UNIFIED_TRACE).is_file():
            trace = max((p for p in run_root.rglob(UNIFIED_TRACE) if p.is_file()
                         and not p.parent.name.startswith("example-")),
                        key=lambda p: p.stat().st_mtime, default=None)
            if trace is None:
                raise FileNotFoundError(f"No {UNIFIED_TRACE} found under {run_root}")
            source = trace.parent
        output = args.output.resolve() if args.output else source / "renders" / "unified"
        from scripts.render_unified_learning import render_run

        artifact = (render_run(source, output, video=True, speed=args.speed, fps=args.video_fps,
                               target_geom=args.target_geom, label=args.label) if args.mp4 else render_run(source, output))
        print(json.dumps(dict(source=str(source), **{"video" if args.mp4 else "contact_sheet": str(artifact)}), indent=2))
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


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


def _std_groups_json(value: str) -> list:
    try:
        groups = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected JSON groups such as [[[0,1],0.05],[[30],0.2]]") from exc
    if not isinstance(groups, list) or any(
        not isinstance(group, list) or len(group) != 2 or not isinstance(group[0], list) or not group[0]
        or any(type(i) is not int or i < 0 for i in group[0])
        or type(group[1]) not in (int, float) or not math.exp(-7.) <= group[1] <= 1. for group in groups
    ):
        raise argparse.ArgumentTypeError("expected [indices, std] groups with zero-based indices and std in [exp(-7), 1]")
    indices = [i for group, _ in groups for i in group]
    if len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError("each action index may appear only once across std groups")
    return groups


def _add_progressive_reach_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("progressive reach (unified_reach presets)")
    group.add_argument("--stage", type=int, choices=(1, 2, 3))
    group.add_argument("--start-distance-mm", type=_finite_float, nargs=2, metavar=("MIN", "MAX"),
                       help="Detached start-distance bounds in mm; repeat a value for a fixed distance.")
    group.add_argument("--approach-direction", choices=("normal", "left", "right", "up", "down"))
    group.add_argument("--orientation-deg", type=_finite_float)
    group.add_argument("--curriculum-mode", choices=("fixed", "progressive"))
    group.add_argument("--replay-fraction", type=_finite_float)
    group.add_argument("--reach-response", choices=("servo-v1", "micro-v2", "micro-v3"),
                       help="Select the original reach response or calibrated micro-reach ablation.")
    group.add_argument("--promotion-report", type=Path, help="Path to an external stage-promotion report.")


def _add_whole_body_args(parser: argparse.ArgumentParser, *, training: bool = False) -> None:
    group = parser.add_argument_group("whole-body stance (unified_stance and C stance presets)")
    help_by_key = {
        "task": "Stance goal; excursion targets a supported shift of at least 0.10 m.",
        "schedule": "Standard uses the original cadence and reward (fresh-run default); coherent slows decisions "
                    "and rewards sustained goals; persistent holds actions longer.",
        "exploration": "Policy action coordinates: independent (fresh-run default) or coordinated joint directions. "
                       "Omit on resume or checkpoint evaluation to inherit the recorded setting.",
        "reset_bank": "Stance start states: nominal by default, perturbed for C training or evaluation, "
                       "heldout for C evaluation only. Landing and foot motion are nominal-only. "
                       "Omit on resume or checkpoint evaluation to inherit the recorded bank.",
        "shoe": "Stock is the default; toe-v1 is optional for C high-step foot motion and required for diverse_foot. "
                 "Active reference also requires toe-v1. Omit on resume or frozen eval to inherit the saved shoe.",
        "motion_profile": "Experimental goal ramp for C high-step foot motion (cubic by default). "
                          "Omit on resume or frozen eval to inherit the saved profile.",
    }
    for key, choices in WHOLE_BODY_CHOICES.items():
        group.add_argument(f"--stance-{key.replace('_', '-')}", choices=choices, help=help_by_key.get(key))
    group.add_argument("--stance-motion-duration", type=_finite_float, metavar="SECONDS",
                       help="Foot-motion goal ramp duration (1.2 to 3 seconds); omit to inherit on resume or frozen eval.")
    group.add_argument("--stance-motion-distance", type=_finite_float, metavar="METERS",
                       help="Foot-motion goal distance along the calibrated direction (0.08 to 0.14 m); "
                            "omit to inherit on resume or frozen eval.")
    group.add_argument("--stance-distribution", choices=tuple(dict.fromkeys(
        (*DIVERSE_FOOT_CHOICES["distribution"], *GOAL_CHOICES["distribution"]))),
         help="Diverse foot and active reference: nominal/fixed/progressive. Goal control: fixed/sequential/mixed/adaptive. "
                "Adaptive is training-only; use fixed or mixed to evaluate an adaptive checkpoint. "
                 "Transfer/support/release/connected: fixed only.")
    group.add_argument("--stance-eval-bank", choices=DIVERSE_FOOT_CHOICES["eval_bank"],
                       help="Case bank (default: train); development and final are evaluation-only.")
    group.add_argument("--stance-difficulty", type=int, choices=range(DIVERSE_FOOT_MAX_DIFFICULTY + 1),
                       help="Diverse foot/active reference: maximum difficulty (default: 4). "
                            "Non-fixed goal control: family stage (default: 0).")
    group.add_argument("--stance-capability", choices=GOAL_CHOICES["capability"], help="Goal-control fixture capability.")
    group.add_argument("--stance-goal-family", choices=tuple(dict.fromkeys(
         (*GOAL_CHOICES["goal_family"], *(family for group in FIXED_CASE_FAMILIES.values() for family in group)))),
          help="Fixed goal family for goal control, transfer, support, release or connected; "
               "detached_hand is goal control on slab_hand only.")
    group.add_argument("--stance-retention", type=_finite_float, metavar="FRACTION",
                       help="Mixed or adaptive goal control: probability mass for earlier families (default: 0.4).")
    group.add_argument("--stance-initial-std-groups", type=_std_groups_json, metavar="JSON",
                       help="Fresh policy latent std by zero-based action index, e.g. '[[[0,1],0.05],[[30],0.2]]'. "
                            "Unlisted indices use the scalar initial std; not for checkpoint jobs.")
    if training:
        group.add_argument("--stance-ppo-lr", type=_finite_float,
                           help="PPO optimizer learning rate (not the cloning rate); omit for checkpoint resume.")
        group.add_argument("--stance-initial-std", type=_finite_float,
                           help="Fresh stance policy's diagonal latent standard deviation; omit on resume.")
        group.add_argument("--stance-bc-steps", type=int, metavar="N",
                           help="Run N behavior-cloning steps before PPO (N must be positive; not with --resume).")
        group.add_argument("--stance-bc-features", choices=("full", "clock"),
                           help="Clock-only cloning is an open-loop imitation control, not adaptive feedback.")
        group.add_argument("--stance-bc-only", action="store_true",
                           help="Requires --stance-bc-steps. Save the cloned policy without running PPO; "
                                "to run PPO later, use --resume with the same stance settings and omit both BC flags.")


class _TrackAParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        if (parsed.command == "start" and parsed.unified_layout == C_LANDING_LAYOUT
                and parsed.preset != CASE_TASK_PRESETS[TRANSFER_TASK]):
            self.error(f"Explicit --unified-layout {C_LANDING_LAYOUT} for training requires {CASE_TASK_PRESETS[TRANSFER_TASK]}")
        return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = _TrackAParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("presets", help="List available Track A training/eval presets.")
    p_pre.set_defaults(func=cmd_presets)

    p_start = sub.add_parser("start", help="Launch a Track A training/eval job via Runner (optional tmux).")
    p_start.add_argument("--preset", choices=tuple(PRESETS), default="reach20_continuous")
    p_start.add_argument("--run-root", type=Path, default=ROOT / "outputs/track-a-runs/default")
    p_start.add_argument("--bank", type=str)
    checkpoint = p_start.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume", type=Path, help="Exactly resume the supplied checkpoint.")
    p_start.add_argument("--checkpoint-manifest-sha256", help="Verify an independently recorded manifest pin.")
    p_start.add_argument("--checkpoint-state-sha256", help="Verify an independently recorded state pin.")
    checkpoint.add_argument("--initialize-from", type=Path, help="Initialize a new unified run from this checkpoint.")
    p_start.add_argument("--unified-layout", choices=(*UNIFIED_TRAIN_LAYOUTS, "easy_slab", GOAL_HAND_LAYOUT,
                                                     C_LANDING_LAYOUT, C_RELEASE_LAYOUT, C_CONNECTED_LAYOUT),
                          help="Override the training layout. easy_slab is for goal control or support; slab_hand is for "
                               "detached_hand. asymmetric_high_step is explicit for transfer only; "
                               "c_release_high_step and c_connected_high_step are task-specific.")
    p_start.add_argument("--limb", choices=UNIFIED_LIMBS, help="Moving limb for a unified attachment preset.")
    p_start.add_argument("--worlds", type=int)
    p_start.add_argument("--transitions", type=int)
    p_start.add_argument("--updates", type=int)
    p_start.add_argument("--horizon", type=int)
    p_start.add_argument("--epochs", type=int, help="PPO epochs per unified rollout (default: 2 for new runs).")
    p_start.add_argument("--minibatches", type=int, help="PPO minibatches per unified epoch (default: 2 for new runs).")
    p_start.add_argument("--checkpoint-every", type=int)
    p_start.add_argument("--seed", type=int)
    p_start.add_argument("--rollout-backend", choices=("optimized", "reference"))
    p_start.add_argument("--runtime-s", type=float, default=1800.0)
    p_start.add_argument("--tmux", action="store_true")
    p_start.add_argument("--session-name", type=str)
    _add_progressive_reach_args(p_start)
    _add_whole_body_args(p_start, training=True)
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

    p_ev = sub.add_parser("eval", help="Evaluate a frozen checkpoint or a freshly seeded unified policy.")
    p_ev.add_argument("--run-root", type=Path, default=ROOT / "outputs/track-a-runs/default")
    policy = p_ev.add_mutually_exclusive_group()
    policy.add_argument("--checkpoint", type=Path)
    policy.add_argument("--initial-policy", action="store_true", help="Use a freshly seeded policy, not a checkpoint.")
    p_ev.add_argument("--checkpoint-manifest-sha256", help="Verify an independently recorded manifest pin.")
    p_ev.add_argument("--checkpoint-state-sha256", help="Verify an independently recorded state pin.")
    p_ev.add_argument("--preset", choices=tuple(name for name, spec in PRESETS.items()
                                                if spec.worker.get("unified_variant")),
                      help="Configuration source for --initial-policy (otherwise use the run root).")
    p_ev.add_argument("--seed", type=int, help="Override the policy initialization seed with --initial-policy.")
    p_ev.add_argument("--bank", type=str, help="Legacy bank path or alias (default: anchor).")
    p_ev.add_argument("--worlds", type=int, help="World count (default: 6 for legacy, training world count for unified).")
    p_ev.add_argument("--unified-layout", choices=(*WHOLE_BODY_EVAL_LAYOUTS, *GOAL_LAYOUTS[1:], C_RELEASE_LAYOUT, C_CONNECTED_LAYOUT),
                        help="Override the recorded layout. easy_slab is for goal control or support; easy_slab_offset "
                             "(final only) and slab_hand (detached_hand only) are goal-control fixtures.")
    p_ev.add_argument("--mode", choices=("gaussian", "mean", "random", "hybrid", "hybrid_mean", "zero", "positive", "neutral"),
                      default="gaussian")
    p_ev.add_argument("--seeds", type=int, nargs="+", default=[9929])
    p_ev.add_argument("--random-seed", type=int, action="append", default=[],
                      help="Add a seeded zero-mean random baseline with matched policy std; repeat to add more.")
    p_ev.add_argument("--release", action="store_true")
    p_ev.add_argument("--rollout-backend", choices=("optimized", "reference"), default="optimized")
    p_ev.add_argument("--save-traces", action="store_true")
    p_ev.add_argument("--runtime-s", type=float, default=900.0)
    _add_progressive_reach_args(p_ev)
    _add_whole_body_args(p_ev)
    p_ev.set_defaults(func=cmd_eval)

    p_ren = sub.add_parser("render", help="Render 3-view MP4s and contact-sheet PNG from evaluation traces.")
    p_ren.add_argument("--unified", action="store_true", help="Render a unified contact sheet from --run-root.")
    p_ren.add_argument("--mp4", action="store_true", help="Play recorded unified states as a three-view MP4.")
    p_ren.add_argument("--speed", type=_finite_float, default=1., help="Unified MP4 playback rate (e.g. 0.25).")
    p_ren.add_argument("--video-fps", type=int, default=50, help="Unified MP4 display frames per second.")
    p_ren.add_argument("--target-geom", help="Optional model geom name to mark a target in a historical trace.")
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
