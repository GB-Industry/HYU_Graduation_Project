#!/usr/bin/env python3
"""Numerical precision diagnosis, component parity, short-horizon trajectory checks, and frozen evaluations."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cuda")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import jax
jax.config.update("jax_default_matmul_precision", os.environ["JAX_DEFAULT_MATMUL_PRECISION"])
import jax.numpy as jp
import numpy as np

from boulder_v1 import contact_task_stance, gpu_fast_rollout as fast, gpu_learning as g, gpu_support
from boulder_v1.gpu_contact_task_env import ALLOCATOR_ORDER, GpuContactTaskEnv
from boulder_v1.weight_shift_posture import MOTOR_NAMES, ORIENTATION_TOLERANCE, _root_rotation
from scripts import contact_task_worker as numeric
from scripts.local_gpu_worker import task
from scripts.local_training_runner import GPU_LOCK, Runner, _acquire_lock, _foreign_compute, atomic_json


ANCHOR_BANK = ROOT / "outputs/macro2-research-mode-v2/cd859f6df1bc4e8dbe2f6d046daa54b7/bank.json"
HELDOUT_BANK = ROOT / "outputs/track-a-local-v1/20261124T125532Z-79e87b336f73/bank.json"
NN32_CKPT = ROOT / "outputs/macro2-research-mode-v2/9b0307fc56c54b3aafb95a1c0d154d72/checkpoint-0000000032"
NN32_SHA = "86b9d99a35c39a56b2690fc20d380487b311e7b1ae144407e248a2deceaa97df"
STAGED20_CKPT = ROOT / "outputs/track-a-local-v1/20261124T100754Z-2c0bc45705d0/checkpoint-0000000020"
STAGED20_SHA = "79e27813192bdd9785c20ed9e4e39da27ceef83d6c46310a63cec5dbe97d79b9"


def _to_tf32_np(x: np.ndarray) -> np.ndarray:
    """Truncate IEEE-754 float32 mantissa from 23 to 10 bits (SM>=8.0 TF32 input precision)."""
    f32 = np.asarray(x, dtype=np.float32)
    bits = f32.view(np.uint32)
    # Round-to-nearest-even to 10 mantissa bits (preserve NaN/Inf).
    exponent = bits & np.uint32(0x7F800000)
    is_special = exponent == np.uint32(0x7F800000)
    round_bias = np.uint32(0x00000FFF) + ((bits >> np.uint32(13)) & np.uint32(1))
    rounded = (bits + round_bias) & np.uint32(0xFFFFE000)
    out = np.where(is_special, bits, rounded)
    return out.view(np.float32)


def _tf32_matmul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Simulate SM>=8.0 TF32 matrix multiply (TF32 inputs, FP32 accumulation)."""
    return (_to_tf32_np(a).astype(np.float32) @ _to_tf32_np(b).astype(np.float32)).astype(np.float32)


def diagnose_tf32_precision(env: GpuContactTaskEnv, state) -> dict:
    """Quantify why JAX default TF32 on SM>=8.0 GPUs fails mapper orthogonality/FK guards."""
    pre = env.forward(state.data)
    q0 = np.asarray(env._bank_qpos[state.start_index], dtype=np.float32)
    root_q = np.asarray(pre.qpos[:, 3:7], dtype=np.float32)
    rot_fp32 = np.asarray(_root_rotation(jp.asarray(root_q), xp=jp), dtype=np.float32)
    eye3 = np.eye(3, dtype=np.float32)

    # 1. Orthogonality check max|R^T R - I| under FP32 vs SM>=8.0 simulated TF32 vs JAX config.
    rtr_fp32 = np.swapaxes(rot_fp32, -1, -2) @ rot_fp32
    ortho_err_fp32 = np.max(np.abs(rtr_fp32 - eye3), axis=(-2, -1))
    rtr_sim_tf32 = _tf32_matmul_np(np.swapaxes(rot_fp32, -1, -2), rot_fp32)
    ortho_err_sim_tf32 = np.max(np.abs(rtr_sim_tf32 - eye3), axis=(-2, -1))

    # 2. Check yaw post-multiply cold_rotation @ Rz(yaw) + FK orthogonality under simulated TF32.
    yaws = np.linspace(-0.2, 0.2, 21, dtype=np.float32)
    worst_yaw_ortho_fp32 = 0.0
    worst_yaw_ortho_tf32 = 0.0
    tf32_ortho_fail_count = 0
    total_yaw_checks = 0
    for y in yaws:
        cy, sy = np.float32(np.cos(y)), np.float32(np.sin(y))
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        for w in range(rot_fp32.shape[0]):
            total_yaw_checks += 1
            r_fp32 = (rot_fp32[w] @ rz).astype(np.float32)
            r_tf32 = _tf32_matmul_np(rot_fp32[w], rz)
            err_f = float(np.max(np.abs(r_fp32.T @ r_fp32 - eye3)))
            err_t = float(np.max(np.abs(_tf32_matmul_np(r_tf32.T, r_tf32) - eye3)))
            worst_yaw_ortho_fp32 = max(worst_yaw_ortho_fp32, err_f)
            worst_yaw_ortho_tf32 = max(worst_yaw_ortho_tf32, err_t)
            if err_t > ORIENTATION_TOLERANCE:
                tf32_ortho_fail_count += 1

    # 3. Measure actual JAX contact_task_endpoint / reach_requests under highest vs default/tensorfloat32 on local device.
    cmd = jp.zeros((env.nworld, 9), dtype=jp.float32).at[:, 4].set(0.3).at[:, 7].set(1.0)
    holds = jp.maximum(state.source, 0)
    ranges = env.ranges
    s_hand_pt = env.cold_frames["hand_points"][state.start_index]
    s_hand_n = env.cold_frames["hand_normals"][state.start_index]
    s_foot_pt = env.cold_frames["foot_points"][state.start_index]
    s_foot_rot = env.cold_frames["foot_rotations"][state.start_index]
    t_pos = env.task_data["target_positions"]
    t_n = env.task_data["target_normals"]
    t_rot = env.target_rotations
    root_p = pre.qpos[:, :3]
    root_r = _root_rotation(pre.qpos[:, 3:7], xp=jp)

    with jax.default_matmul_precision("highest"):
        res_hi = jax.jit(
            lambda: contact_task_stance.reach_requests(
                env._bank_qpos[state.start_index],
                state.reference,
                cmd,
                state.moving,
                s_hand_pt,
                s_hand_n,
                s_foot_pt,
                s_foot_rot,
                t_pos,
                t_n,
                t_rot,
                ranges,
                MOTOR_NAMES,
                root_position=root_p,
                root_rotation=root_r,
                brake=jp.ones(env.nworld),
                xp=jp,
            )
        )()
    with jax.default_matmul_precision("tensorfloat32"):
        res_tf = jax.jit(
            lambda: contact_task_stance.reach_requests(
                env._bank_qpos[state.start_index],
                state.reference,
                cmd,
                state.moving,
                s_hand_pt,
                s_hand_n,
                s_foot_pt,
                s_foot_rot,
                t_pos,
                t_n,
                t_rot,
                ranges,
                MOTOR_NAMES,
                root_position=root_p,
                root_rotation=root_r,
                brake=jp.ones(env.nworld),
                xp=jp,
            )
        )()

    return dict(
        orientation_tolerance=float(ORIENTATION_TOLERANCE),
        tf32_mantissa_bits=10,
        tf32_unit_roundoff=float(2.0**-10),
        fp32_mantissa_bits=23,
        fp32_unit_roundoff=float(2.0**-23),
        local_device=str(jax.devices()[0]),
        local_sm_note="Local GTX 1660 (sm_75) lacks Tensor Core TF32 and executes FP32 even under tensorfloat32 mode; simulated TF32 reproduces Ampere/Ada/Blackwell (SM>=8.0, including RTX 5090 sm_120) rounding.",
        initial_root_ortho_err_fp32_max=float(np.max(ortho_err_fp32)),
        initial_root_ortho_err_sim_tf32_max=float(np.max(ortho_err_sim_tf32)),
        yaw_composed_ortho_err_fp32_max=worst_yaw_ortho_fp32,
        yaw_composed_ortho_err_sim_tf32_max=worst_yaw_ortho_tf32,
        yaw_composed_sim_tf32_fail_fraction=float(tf32_ortho_fail_count / max(total_yaw_checks, 1)),
        local_jax_highest_valid=bool(np.all(np.asarray(res_hi.valid))),
        local_jax_tensorfloat32_valid=bool(np.all(np.asarray(res_tf.valid))),
        cold_fk_samples_tested=int(q0.shape[0]),
    )


def verify_component_parity(env: GpuContactTaskEnv, state) -> dict:
    """Measure component-level numerical differences on prepared + active states."""
    pre = env.forward(state.data)
    cmd = jp.zeros((env.nworld, 9), dtype=jp.float32).at[:, 4].set(0.35).at[:, 7].set(0.8).at[:, 8].set(-1.0)

    # 1. measure vs measure_fast
    m_ref = jax.jit(env.measure)(pre, state.assigned, state.goals, state.moving)
    m_fast = jax.jit(lambda d: fast.measure_fast(env, d, state.assigned, state.goals, state.moving))(pre)
    measure_diffs = {}
    for field in type(m_ref)._fields:
        a = np.asarray(getattr(m_ref, field))
        b = np.asarray(getattr(m_fast, field))
        if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
            measure_diffs[field] = dict(exact_match=bool(np.array_equal(a, b)))
        else:
            measure_diffs[field] = dict(max_abs_diff=float(np.max(np.abs(a - b))))

    # 2. reach_requests vs reach_requests_fast
    args = (
        env._bank_qpos[state.start_index],
        state.reference,
        cmd,
        state.moving,
        env.cold_frames["hand_points"][state.start_index],
        env.cold_frames["hand_normals"][state.start_index],
        env.cold_frames["foot_points"][state.start_index],
        env.cold_frames["foot_rotations"][state.start_index],
        env.task_data["target_positions"],
        env.task_data["target_normals"],
        env.target_rotations,
        env.ranges,
        MOTOR_NAMES,
    )
    kw = dict(
        root_position=pre.qpos[:, :3],
        root_rotation=_root_rotation(pre.qpos[:, 3:7], xp=jp),
        brake=jp.ones(env.nworld),
        xp=jp,
    )
    r_ref = jax.jit(lambda: contact_task_stance.reach_requests(*args, **kw))()
    r_fast = jax.jit(lambda: fast.reach_requests_fast(*args, **kw))()
    reach_diffs = dict(
        valid_exact_match=bool(np.array_equal(np.asarray(r_ref.valid), np.asarray(r_fast.valid))),
        motor_requests_max_abs_diff=float(np.max(np.abs(np.asarray(r_ref.motor_requests) - np.asarray(r_fast.motor_requests)))),
        target_reference_max_abs_diff=float(np.max(np.abs(np.asarray(r_ref.target_reference) - np.asarray(r_fast.target_reference)))),
        valid_fraction_max_abs_diff=float(np.max(np.abs(np.asarray(r_ref.valid_fraction) - np.asarray(r_fast.valid_fraction)))),
    )

    # 3. _refresh_feedforward (reference scalar allocator) vs solve_low_high_allocations (batched allocator)
    s_due = state._replace(metrics=dict(state.metrics, allocation_last_tick=state.ticks - 100))
    ref_state_alloc = jax.jit(lambda st: env._refresh_feedforward(st, jp.full(env.nworld, -1.0)))(s_due)
    pre2 = env.forward(s_due.data)
    meas2 = fast.measure_fast(env, pre2, s_due.assigned, s_due.goals, s_due.moving)
    feet = jp.argmax(meas2.foot_force, axis=2)
    contacts_alloc = jp.concatenate((meas2.hand_hold, feet), axis=1)
    active_alloc = env._support_parts(meas2, contacts_alloc, s_due.stamina, env._gap(pre2, contacts_alloc))
    high_alloc = active_alloc & ~(
        (s_due.admitted & (s_due.moving >= 0) & (s_due.moving < 2))[:, None]
        & (jp.arange(4)[None] == s_due.moving[:, None])
    )
    low_alloc = high_alloc & ~(jp.arange(4)[None] == s_due.moving[:, None])
    holds_a = jp.maximum(contacts_alloc, 0)
    mean_a = meas2.foot_points[jp.arange(env.nworld)[:, None], jp.arange(2), holds_a[:, 2:]]
    body_jac = gpu_support.point_jacobians(
        env.dof_ancestors[None], pre2.cdof, pre2.xipos, pre2.subtree_com[:, env.body_root_ids]
    )
    gravity = jp.asarray(env.native.opt.gravity, jp.float32)
    bias_a = -jp.einsum("nbid,b,i->nd", body_jac, env.body_mass, gravity)
    rot_a = env.foot_surface_rotations[holds_a[:, 2:]]
    fric_a = jp.minimum(1.8, env.hold_friction[holds_a[:, 2:]])
    caps_a = env.grip_capacity * env.quality[holds_a[:, :2]] * s_due.stamina
    (ff_l, val_l, res_l, _), (ff_h, val_h, res_h, _) = jax.jit(
        lambda: fast.solve_low_high_allocations(
            env,
            s_due,
            pre2,
            mean_a,
            body_jac,
            bias_a,
            rot_a,
            fric_a,
            caps_a,
            low_alloc,
            high_alloc,
            jp.ones(env.nworld, bool),
        )
    )()
    alloc_diffs = dict(
        low_valid_exact_match=bool(np.array_equal(np.asarray(val_l), np.asarray(ref_state_alloc.metrics["low_valid"]))),
        high_valid_exact_match=bool(
            np.array_equal(np.asarray(val_h), np.asarray(ref_state_alloc.metrics["high_valid"]))
        ),
        low_feedforward_max_abs_diff_Nm=float(
            np.max(np.abs(np.asarray(ff_l) - np.asarray(ref_state_alloc.metrics["low_feedforward_Nm"])))
        ),
        high_feedforward_max_abs_diff_Nm=float(
            np.max(np.abs(np.asarray(ff_h) - np.asarray(ref_state_alloc.metrics["high_feedforward_Nm"])))
        ),
        low_residual_max=float(np.max(np.asarray(res_l))),
        high_residual_max=float(np.max(np.asarray(res_h))),
    )

    return dict(measure=measure_diffs, reach_requests=reach_diffs, allocator=alloc_diffs)


def verify_short_horizon_trajectories(env: GpuContactTaskEnv, state0, learner) -> dict:
    """Compare 100-substep (0.2s) and 500-substep (1.0s) trajectories between reference and optimized."""
    arrs = type("Arrays", (), dict(jp=jp, jax=jax))
    ref_carrier = numeric._TrainingCarrier(arrs, env)
    fast_carrier = fast.optimize_carrier(ref_carrier, env, compact_pools=False)
    pos_fn = jax.jit(numeric._positive(type("Arrays", (), dict(jp=jp)), env, state0))
    infer_fn = jax.jit(lambda pol, obs: g.infer(pol, obs, config=g.PPOConfig(**numeric._ppo_profile(10))))

    out = {}
    regimes = ("zero", "positive", "staged20")
    for regime in regimes:
        sr, sf = state0, state0
        snapshots = {}
        for step_idx in range(1, 6):
            if regime == "zero":
                act_r = jp.zeros((env.nworld, 26), dtype=jp.float32)
                act_f = act_r
            elif regime == "positive":
                act_r = pos_fn(sr)
                act_f = pos_fn(sf)
            else:
                act_r = infer_fn(learner, sr.obs)
                act_f = infer_fn(learner, sf.obs)
            sr = ref_carrier.step(sr, act_r)
            sf = fast_carrier.step(sf, act_f)
            if step_idx in (1, 5):
                horizon_label = f"{step_idx * 100}_substeps"
                snapshots[horizon_label] = dict(
                    done_exact_match=bool(np.array_equal(np.asarray(sf.done), np.asarray(sr.done))),
                    failure_exact_match=bool(np.array_equal(np.asarray(sf.failure), np.asarray(sr.failure))),
                    operational_abort_exact_match=bool(
                        np.array_equal(np.asarray(sf.operational_abort), np.asarray(sr.operational_abort))
                    ),
                    applied_support_valid_match=bool(
                        np.array_equal(
                            np.asarray(sf.metrics["applied_support_valid"]),
                            np.asarray(sr.metrics["applied_support_valid"]),
                        )
                    ),
                    endpoint_support_valid_match=bool(
                        np.array_equal(
                            np.asarray(sf.metrics["endpoint_support_valid"]),
                            np.asarray(sr.metrics["endpoint_support_valid"]),
                        )
                    ),
                    source_separated_match=bool(
                        np.array_equal(np.asarray(sf.metrics["source_separated"]), np.asarray(sr.metrics["source_separated"]))
                    ),
                    target_acquired_match=bool(
                        np.array_equal(np.asarray(sf.metrics["target_acquired"]), np.asarray(sr.metrics["target_acquired"]))
                    ),
                    qpos_max_abs_diff=float(np.max(np.abs(np.asarray(sf.data.qpos) - np.asarray(sr.data.qpos)))),
                    qvel_max_abs_diff=float(np.max(np.abs(np.asarray(sf.data.qvel) - np.asarray(sr.data.qvel)))),
                    reward_max_abs_diff=float(np.max(np.abs(np.asarray(sf.reward) - np.asarray(sr.reward)))),
                    target_distance_max_abs_diff_m=float(
                        np.max(
                            np.abs(
                                np.asarray(sf.metrics["target_distance_m"]) - np.asarray(sr.metrics["target_distance_m"])
                            )
                        )
                    ),
                    obs_max_abs_diff=float(np.max(np.abs(np.asarray(sf.obs) - np.asarray(sr.obs)))),
                    valid_support_s_max_abs_diff=float(
                        np.max(
                            np.abs(
                                np.asarray(sf.metrics["valid_support_s"]) - np.asarray(sr.metrics["valid_support_s"])
                            )
                        )
                    ),
                )
        out[regime] = snapshots
    return out


def _summarize_eval_run(run_dir: Path) -> dict:
    result = json.loads((run_dir / "result.json").read_text())
    per_profile = {}
    totals = dict(
        worlds=0,
        task_successes=0,
        physical_valid=0,
        released=0,
        attached=0,
        within_10mm=0,
        dists=[],
        windows=[],
        support_fracs=[],
    )
    for prof_file in sorted(run_dir.glob("*.json")):
        if prof_file.name in ("run.json", "result.json", "latest.json", "progress.json", "environment.json"):
            continue
        doc = json.loads(prof_file.read_text())
        if "rows" not in doc:
            continue
        rows = doc["rows"]
        label = doc["profile"]["label"]
        dists = [float(r["target_distance_m"]) for r in rows]
        windows = [float(r["task_window_s"]) for r in rows]
        sup = [float(r["valid_support_fraction"]) for r in rows]
        succ = sum(int(bool(r["task_success"])) for r in rows)
        phys = sum(int(bool(r["physical_valid"])) for r in rows)
        rel = sum(int(bool(r["source_separated"])) for r in rows)
        att = sum(int(bool(r["target_acquired"])) for r in rows)
        w10 = sum(int(d <= 0.01) for d in dists)
        per_profile[label] = dict(
            n=len(rows),
            task_successes=succ,
            physical_valid=phys,
            released=rel,
            attached=att,
            within_10mm=w10,
            min_distance_m=min(dists),
            mean_distance_m=sum(dists) / len(dists),
            mean_stabilization_window_s=sum(windows) / len(windows),
            mean_valid_support_fraction=sum(sup) / len(sup),
            failures=[int(r["failure"]) for r in rows],
        )
        totals["worlds"] += len(rows)
        totals["task_successes"] += succ
        totals["physical_valid"] += phys
        totals["released"] += rel
        totals["attached"] += att
        totals["within_10mm"] += w10
        totals["dists"].extend(dists)
        totals["windows"].extend(windows)
        totals["support_fracs"].extend(sup)
    return dict(
        run_dir=str(run_dir),
        elapsed_s=float(result["elapsed_s"]),
        rollout_backend=result.get("rollout_backend", "reference"),
        profiles=per_profile,
        aggregate=dict(
            worlds=totals["worlds"],
            task_successes=totals["task_successes"],
            physical_valid=totals["physical_valid"],
            released=totals["released"],
            attached=totals["attached"],
            within_10mm=totals["within_10mm"],
            min_distance_m=min(totals["dists"]),
            mean_distance_m=sum(totals["dists"]) / len(totals["dists"]),
            mean_stabilization_window_s=sum(totals["windows"]) / len(totals["windows"]),
            mean_valid_support_fraction=sum(totals["support_fracs"]) / len(totals["support_fracs"]),
        ),
    )


def run_frozen_evaluations(eval_root: Path) -> dict:
    """Run matched full-horizon independent frozen evaluations for reference and optimized backends."""
    runner = Runner(root=eval_root)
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

    jobs = {
        "nn32_release_anchor": dict(
            operation="evaluate",
            reach=False,
            seed=0,
            nworld=6,
            bank=str(ANCHOR_BANK),
            checkpoint=str(NN32_CKPT),
            checkpoint_state_sha256=NN32_SHA,
            profiles=[
                {"label": "gaussian-1103", "mode": "gaussian", "seed": 1103},
                {"label": "random-1103", "mode": "random", "seed": 1103},
                {"label": "mean", "mode": "mean"},
            ],
        ),
        "staged20_reach20_anchor": dict(
            operation="evaluate",
            reach=True,
            seed=0,
            nworld=6,
            bank=str(ANCHOR_BANK),
            checkpoint=str(STAGED20_CKPT),
            checkpoint_state_sha256=STAGED20_SHA,
            profiles=[
                {"label": "gaussian-9929", "mode": "gaussian", "seed": 9929},
                {"label": "gaussian-10459", "mode": "gaussian", "seed": 10459},
                {"label": "gaussian-12547", "mode": "gaussian", "seed": 12547},
                {"label": "random-13513", "mode": "random", "seed": 13513},
            ],
        ),
        "staged20_reach20_heldout": dict(
            operation="evaluate",
            reach=True,
            seed=0,
            nworld=6,
            bank=str(HELDOUT_BANK),
            checkpoint=str(STAGED20_CKPT),
            checkpoint_state_sha256=STAGED20_SHA,
            profiles=[
                {"label": "gaussian-9929", "mode": "gaussian", "seed": 9929},
                {"label": "gaussian-10459", "mode": "gaussian", "seed": 10459},
                {"label": "gaussian-12547", "mode": "gaussian", "seed": 12547},
                {"label": "random-13513", "mode": "random", "seed": 13513},
            ],
        ),
    }

    results = {}
    for suite_name, base_cfg in jobs.items():
        results[suite_name] = {}
        for backend in ("reference", "optimized"):
            cfg = dict(base_cfg, rollout_backend=backend)
            receipt = runner.run(cfg, command, runtime_s=900, env=env)
            if receipt["status"] != "succeeded":
                raise RuntimeError(f"Evaluation {suite_name}/{backend} failed: {receipt}")
            results[suite_name][backend] = _summarize_eval_run(Path(receipt["run_dir"]))
    return results


def _run_device_phase(output_dir: Path) -> dict:
    if [pid for pid in _foreign_compute() if pid != os.getpid()]:
        raise RuntimeError("Foreign GPU compute active; refusing shared GPU regression")
    part = {"created_at_s": time.time()}
    with ExitStack() as stack:
        stack.enter_context(_acquire_lock(GPU_LOCK))
        bank = json.loads(ANCHOR_BANK.read_text())
        env = GpuContactTaskEnv(
            nworld=6,
            bank=bank,
            tasks=[task("transfer", "LEFT_HAND")],
            split="all",
            train_only=True,
            seed=0,
            controller="task_space_reach",
            horizon_s=20.0,
        )
        env.validate_preparation()
        state0 = env.reset()
        staged_manifest = json.loads((STAGED20_CKPT / "manifest.json").read_text())
        learner, _, _ = g.load_checkpoint(STAGED20_CKPT, expected_contracts=staged_manifest["contracts"])

        part["precision_diagnosis"] = diagnose_tf32_precision(env, state0)
        print("Precision diagnosis:", json.dumps(part["precision_diagnosis"], indent=2), flush=True)
        part["component_parity"] = verify_component_parity(env, state0)
        part["short_horizon_parity"] = verify_short_horizon_trajectories(env, state0, learner)
        print("Short-horizon parity:", json.dumps(part["short_horizon_parity"], indent=2), flush=True)
    atomic_json(output_dir / "partial_device.json", part)
    return part


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/track-a-throughput-v1/semantic-regression",
    )
    parser.add_argument("--phase", choices=("all", "device", "evals"), default="all")
    parser.add_argument("--skip-evals", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.phase == "device":
        _run_device_phase(args.output)
        return

    partial_path = args.output / "partial_device.json"
    if args.phase == "all":
        # Run device phase in a child process so its CUDA context exits completely before Runner preflight.
        subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--phase", "device", "--output", str(args.output)],
            cwd=ROOT,
            check=True,
        )
    report = json.loads(partial_path.read_text())

    if not args.skip_evals:
        report["frozen_evaluations"] = run_frozen_evaluations(args.output / "evals")
        print("Frozen evaluations:", json.dumps(report["frozen_evaluations"], indent=2), flush=True)

    atomic_json(args.output / "regression_report.json", report)
    print(f"Wrote {args.output / 'regression_report.json'}", flush=True)


if __name__ == "__main__":
    main()
