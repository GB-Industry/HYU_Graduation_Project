#!/usr/bin/env python3
"""Reproducible Track A rollout architecture profiler and component benchmark.

Decomposes end-to-end Reach20 PPO throughput into:
1. Physics-only integration (MJX-Warp step/forward, raw MuJoCo-Warp CUDA graph).
2. Controller-only execution (command integration, PD, sole impedance, allocator).
3. Reference-mapper execution (reach_requests, stance_requests, endpoint IK/FK).
4. Observation encoding (636-feature vector construction).
5. Contact extraction (Warp contact/constraint pool reduction).
6. Physical guard evaluation (capture gates, 15-axis SAT gaps, wall/ROM/slip).
7. Reward and termination computation (base + contact_task + Reach20 shaping).
8. State masking / Data.where overhead.
9. Policy inference (continuous and hybrid actor-critic).
10. Rollout storage and GAE batch construction.
11. PPO optimization (value_and_grad + transactional KL-gated Adam).
12. Environment resets (cold reset, reset_done idle vs active).
13. Host-device synchronization, transfer guard audit, and JAX GPU trace analysis.

Acquires the shared GPU lock to coordinate safely with Track B.
Writes outputs exclusively to a fresh directory under outputs/.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.local_training_runner import GPU, GPU_LOCK, _acquire_lock, _foreign_compute, atomic_json


def sync_tree(x):
    import jax
    return jax.block_until_ready(x)


def compiled_stats(compiled) -> dict:
    """Extract XLA HLO cost_analysis and memory_analysis safely."""
    info = {}
    try:
        ca = compiled.cost_analysis()
        if isinstance(ca, list) and ca:
            ca = ca[0]
        if isinstance(ca, dict):
            info["cost_analysis"] = {
                str(k): (float(v) if isinstance(v, (int, float)) else str(v))
                for k, v in ca.items()
            }
    except Exception as exc:
        info["cost_analysis_error"] = str(exc)
    try:
        ma = compiled.memory_analysis()
        if ma is not None:
            info["memory_analysis"] = {
                attr: int(getattr(ma, attr))
                for attr in (
                    "temp_size_in_bytes",
                    "argument_size_in_bytes",
                    "output_size_in_bytes",
                    "alias_size_in_bytes",
                    "generated_code_size_in_bytes",
                )
                if hasattr(ma, attr)
            }
    except Exception as exc:
        info["memory_analysis_error"] = str(exc)
    return info


def bench_jax(fn, *args, warmup=3, repeats=15, include_hlo_stats=False):
    """Compile separately, warm up, and measure synchronized device wall time."""
    t0 = time.perf_counter()
    compiled = fn.lower(*args).compile()
    compile_s = time.perf_counter() - t0

    for _ in range(warmup):
        sync_tree(compiled(*args))

    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = compiled(*args)
        sync_tree(out)
        samples.append(time.perf_counter() - t0)

    res = dict(
        compile_s=compile_s,
        warmup=warmup,
        repeats=repeats,
        median_s=statistics.median(samples),
        mean_s=statistics.mean(samples),
        min_s=min(samples),
        max_s=max(samples),
        stdev_s=statistics.stdev(samples) if len(samples) > 1 else 0.0,
    )
    if include_hlo_stats:
        res["hlo"] = compiled_stats(compiled)
    return res


def parse_jax_trace(trace_dir: Path) -> dict:
    """Parse XPlane/Perfetto JSON trace emitted by jax.profiler.trace."""
    gz_files = list(trace_dir.rglob("*.trace.json.gz"))
    json_files = list(trace_dir.rglob("*.trace.json"))
    target = gz_files[0] if gz_files else (json_files[0] if json_files else None)
    if target is None:
        return {"available": False, "reason": "no trace.json(.gz) found"}

    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "rt", encoding="utf-8", errors="replace") as stream:
        raw_text = stream.read()
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError:
        return {"available": False, "reason": "trace JSON parse error", "file": str(target)}

    events = doc.get("traceEvents", doc if isinstance(doc, list) else [])
    threads = {}
    processes = {}
    for ev in events:
        if ev.get("ph") == "M":
            if ev.get("name") == "process_name":
                processes[ev.get("pid")] = ev.get("args", {}).get("name", "")
            elif ev.get("name") == "thread_name":
                threads[(ev.get("pid"), ev.get("tid"))] = ev.get("args", {}).get("name", "")

    gpu_events = []
    host_events = []
    for ev in events:
        if ev.get("ph") != "X" or "dur" not in ev:
            continue
        pid = ev.get("pid")
        tid = ev.get("tid")
        pname = processes.get(pid, "")
        tname = threads.get((pid, tid), "")
        dur_us = float(ev["dur"])
        name = ev.get("name", "unknown")
        hlo = ev.get("args", {}).get("hlo_op", "")
        if "/device:GPU" in pname or "Stream" in tname or "gpu" in pname.lower():
            gpu_events.append((dur_us, name, hlo, tname))
        else:
            host_events.append((dur_us, name, tname))

    def categorize(name: str, hlo: str) -> str:
        low = (name + " " + hlo).lower()
        if "warp" in low or "ffi" in low or "custom-call" in low or "custom_call" in low:
            return "warp_ffi_or_custom_call"
        if "while" in low:
            return "xla_while_loop"
        if "dot" in low or "gemm" in low or "cublas" in low or "matmul" in low:
            return "matmul_gemm"
        if "scatter" in low or "gather" in low:
            return "scatter_gather"
        if "reduce" in low:
            return "reduction"
        if "copy" in low or "memcpy" in low or "memset" in low:
            return "memory_copy_memset"
        if "fusion" in low or "wrapped_" in low:
            return "xla_fusion_kernel"
        return "other_gpu_event"

    # Separate leaf stream kernels vs HLO annotation tracks if multiple tids exist.
    by_tid = {}
    for dur_us, name, hlo, tname in gpu_events:
        by_tid.setdefault(tname or "default_gpu_tid", []).append((dur_us, name, hlo))

    tid_summaries = {}
    for tname, rows in by_tid.items():
        cat_us = {}
        name_us = {}
        for dur_us, name, hlo in rows:
            cat = categorize(name, hlo)
            cat_us[cat] = cat_us.get(cat, 0.0) + dur_us
            key = f"{name} [{hlo}]" if hlo and hlo != name else name
            prev = name_us.get(key, [0, 0.0])
            name_us[key] = [prev[0] + 1, prev[1] + dur_us]
        top_ops = sorted(
            [{"op": k, "calls": v[0], "total_ms": v[1] / 1000.0} for k, v in name_us.items()],
            key=lambda r: r["total_ms"],
            reverse=True,
        )[:25]
        tid_summaries[tname] = dict(
            event_count=len(rows),
            total_ms=sum(r[0] for r in rows) / 1000.0,
            categories_ms={k: v / 1000.0 for k, v in sorted(cat_us.items(), key=lambda x: -x[1])},
            top_ops=top_ops,
        )

    return dict(
        available=True,
        file=str(target),
        total_trace_events=len(events),
        gpu_tracks=tid_summaries,
    )


def build_reach20_env(nworld: int, bank: dict, saved_reward: dict, seed: int = 0):
    import jax.numpy as jp
    from boulder_v1.gpu_contact_task_env import GpuContactTaskEnv
    from scripts.local_endpoint_intents import precision_targets
    from scripts.local_gpu_worker import task

    request_task = task("transfer", "LEFT_HAND")
    gain = float(saved_reward.get("end_progress_gain", 4.0))
    near_gain = float(saved_reward.get("near_target_gain", 0.0))
    distance_cost = float(saved_reward.get("distance_cost_per_m_s", 0.0))
    near_scale = float(saved_reward.get("distance_scale_m", 0.01))
    acquisition_bonus = float(saved_reward.get("acquisition_bonus", 0.0))

    class ProfiledReachEnv(GpuContactTaskEnv):
        def _metrics(self, endpoint, indices):
            metrics = super()._metrics(endpoint, indices)
            metrics["local_acquired_ever"] = jp.zeros(self.nworld, dtype=bool)
            return metrics

        def integrate_commands(self, command, raw, state):
            updated = super().integrate_commands(command, raw, state)
            targets = precision_targets(raw, jp)
            limit = self.dt * jp.asarray([0.35, 0.015, 0.015])
            position = command[:, 4:7] + jp.clip(targets - command[:, 4:7], -limit, limit)
            world = jp.arange(self.nworld)
            separated = state.separated[world, jp.clip(state.moving, 0, 3)]
            position = jp.where(separated[:, None], position, updated[:, 4:7])
            return updated.at[:, 4:7].set(position)

        def _native_transition(self, previous, current, pre, applied, endpoint, end):
            after = super()._native_transition(previous, current, pre, applied, endpoint, end)
            if self._preparing:
                return after
            world = jp.arange(self.nworld)
            moving = jp.clip(self.task_data["moving_codes"], 0, 3)
            goal = self.task_data["target_positions"]
            before_d = jp.linalg.norm(pre.site_xpos[world, self.effectors[moving]] - goal, axis=1)
            after_d = jp.linalg.norm(endpoint.site_xpos[world, self.effectors[moving]] - goal, axis=1)
            progress = (gain - 4.0) * (before_d - after_d)
            progress += near_gain * (jp.exp(-after_d / near_scale) - jp.exp(-before_d / near_scale))
            progress -= distance_cost * after_d * self.dt
            valid = (
                (self.task_data["operation_codes"] == 4)
                & (after.failure == 0)
                & ~after.operational_abort
                & after.metrics["applied_support_valid"]
                & after.metrics["endpoint_support_valid"]
            )
            raw = jp.where(valid, progress, 0.0)
            added = raw * self.reward_scale
            acquired = after.metrics["landing_samples"] > 0
            first = acquired & ~previous.metrics["local_acquired_ever"] & valid
            bonus = acquisition_bonus * first.astype(jp.float32)
            added = added + bonus * self.reward_scale
            metrics = dict(
                after.metrics,
                local_acquired_ever=previous.metrics["local_acquired_ever"] | acquired,
                episode_return=after.metrics["episode_return"] + added,
                raw_episode_return=after.metrics["raw_episode_return"] + raw + bonus,
            )
            return after._replace(reward=after.reward + added, metrics=metrics)

    t0 = time.perf_counter()
    prep_Holder = {}
    orig_prep = ProfiledReachEnv._prepare_starts

    def timed_prep(self):
        tp = time.perf_counter()
        orig_prep(self)
        prep_Holder["prep_s"] = time.perf_counter() - tp

    ProfiledReachEnv._prepare_starts = timed_prep
    env = ProfiledReachEnv(
        nworld=nworld,
        bank=bank,
        tasks=[request_task],
        split="all",
        seed=seed,
        controller="task_space_reach",
        horizon_s=20.0,
        train_only=True,
    )
    env.validate_preparation()
    env._fast_reach_reward_config = dict(
        gain=gain,
        near_gain=near_gain,
        distance_cost=distance_cost,
        near_scale=near_scale,
        acquisition_bonus=acquisition_bonus,
    )
    init_s = time.perf_counter() - t0
    return env, dict(env_init_total_s=init_s, source_prep_including_compile_s=prep_Holder["prep_s"])


def run_profile(nworld: int, output_dir: Path, *, rollout_backend: str = "reference", trace: bool = False):
    if rollout_backend not in ("reference", "optimized"):
        raise ValueError(f"Unknown rollout_backend: {rollout_backend}")
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    os.environ.setdefault("WARP_CACHE_PATH", str(output_dir.parent / "warp-cache"))
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(output_dir.parent / "jax-cache"))

    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    import mujoco.mjx.third_party.mujoco_warp as mjwarp
    import numpy as np
    import warp as wp

    from boulder_v1 import contact_task_stance
    from boulder_v1 import gpu_learning as g
    from boulder_v1 import hybrid_contact_policy as hybrid
    from boulder_v1.gpu_env import GpuClimbingEnv, motor_reference, release_invalid_grips, stamina_step, support_clock, capture_facing
    from boulder_v1.gpu_support import allocate
    from scripts import contact_task_worker as numeric

    fast = None
    if rollout_backend == "optimized":
        from boulder_v1 import gpu_fast_rollout as fast

    bank_path = ROOT / "outputs/macro2-research-mode-v2/cd859f6df1bc4e8dbe2f6d046daa54b7/bank.json"
    ckpt_path = ROOT / "outputs/track-a-local-v1/20261124T100754Z-2c0bc45705d0/checkpoint-0000000020"
    bank = json.loads(bank_path.read_text())
    manifest = json.loads((ckpt_path / "manifest.json").read_text())

    env, init_timings = build_reach20_env(
        nworld, bank, manifest["contracts"]["environment"]["reward_spec"], seed=0
    )
    learner, cfg, _ = g.load_checkpoint(ckpt_path, expected_contracts=manifest["contracts"])
    hybrid_learner = hybrid.initialize(learner, cfg)

    # Advance 8 PPO transitions (0.2s * 8 = 1.6s = 800 physics intervals) using the real
    # learned staged20 policy so states have nontrivial contact dynamics, active separation,
    # transit kinematics, and realistic contact/constraint counts!
    carrier = numeric._TrainingCarrier(type("Arrays", (), dict(jp=jp, jax=jax)), env)
    if rollout_backend == "optimized":
        carrier = fast.optimize_carrier(carrier, env)
    state0 = env.reset()
    collect_warmup, _ = g.training_kernels(carrier, 8, cfg)
    mid_state, learner_after_warm, warm_rollout = collect_warmup(state0, learner)
    sync_tree(mid_state)

    # Inspect actual contact/constraint pool occupancy on mid_state
    pre_mid = env.forward(mid_state.data)
    sync_tree(pre_mid)
    nacon_val = int(np.asarray(pre_mid._impl.nacon).reshape(-1)[0])
    nefc_vals = np.asarray(pre_mid._impl.nefc)
    mid_sep = np.asarray(mid_state.separated)
    mid_ticks = np.asarray(mid_state.ticks)
    state_diagnostics = dict(
        nworld=nworld,
        nacon_active_total=nacon_val,
        nacon_per_world_mean=nacon_val / nworld,
        naconmax_allocated=int(pre_mid._impl.contact__geom.shape[0]),
        nefc_max=int(nefc_vals.max()),
        nefc_mean=float(nefc_vals.mean()),
        njmax_allocated=int(pre_mid._impl.efc__force.shape[1]),
        worlds_separated=int(mid_sep[:, 0].sum()),
        mean_ticks=float(mid_ticks.mean()),
    )
    print("Representative state diagnostics:", json.dumps(state_diagnostics), flush=True)

    key = jax.random.PRNGKey(12345)
    sample_action, _, _, _, _, _ = g.policy_action(
        learner, mid_state.obs, key=key, mean_bound=cfg.actor_mean_bound, active_actions=cfg.active_actions
    )
    act10 = sample_action[:, :10]
    sync_tree(act10)

    components = {}

    # -------------------------------------------------------------------------
    # 1. Physics-only integration
    # -------------------------------------------------------------------------
    @jax.jit
    def mjx_step_1(d):
        return env.physics(d)

    @jax.jit
    def mjx_forward_1(d):
        return env.forward(d)

    @jax.jit
    def mjx_step_and_forward_1(d):
        d2 = env.physics(d)
        d3 = env.forward(d2)
        return d3

    @jax.jit
    def mjx_step_scan100(d):
        def body(cur, _):
            return env.physics(cur), None
        return jax.lax.scan(body, d, None, length=100)[0]

    @jax.jit
    def mjx_step_plus_forward_scan100(d):
        def body(cur, _):
            nxt = env.physics(cur)
            end = env.forward(nxt)
            return nxt, end.site_xpos[:, 0, 0]
        return jax.lax.scan(body, d, None, length=100)

    @jax.jit
    def mjx_current_5forward_1step_scan100(d):
        """Simulates the exact 5x forward + 1x step Warp FFI load of current _native."""
        def body(cur, _):
            f1 = env.forward(cur)
            f2 = env.forward(cur)
            f3 = env.forward(cur)
            f4 = env.forward(cur)
            nxt = env.physics(cur.replace(ctrl=cur.ctrl + 0.0 * (f1.qpos[:, :25] + f2.qpos[:, :25] + f3.qpos[:, :25] + f4.qpos[:, :25])))
            f5 = env.forward(nxt)
            return nxt, f5.site_xpos[:, 0, 0]
        return jax.lax.scan(body, d, None, length=100)

    components["1a_mjx_step_single"] = bench_jax(mjx_step_1, pre_mid)
    components["1b_mjx_forward_single"] = bench_jax(mjx_forward_1, pre_mid)
    components["1c_mjx_step_plus_forward_single"] = bench_jax(mjx_step_and_forward_1, pre_mid)
    components["1d_mjx_step_only_scan100"] = bench_jax(mjx_step_scan100, pre_mid, repeats=10)
    components["1e_mjx_1step_1forward_scan100"] = bench_jax(mjx_step_plus_forward_scan100, pre_mid, repeats=10)
    components["1f_mjx_1step_5forward_scan100_current_load"] = bench_jax(mjx_current_5forward_1step_scan100, pre_mid, repeats=10)

    # Also test tighter naconmax/njmax (e.g. naconmax=32*nworld, njmax=128)
    gpu_model = mujoco.MjModel.from_xml_string(env.identity["xml"])
    tight_single = mjx.make_data(gpu_model, impl="warp", naconmax=32 * nworld, njmax=128)
    tight_single = tight_single.replace(
        qpos=pre_mid.qpos[0], qvel=pre_mid.qvel[0], ctrl=pre_mid.ctrl[0], eq_active=pre_mid.eq_active[0]
    )
    tight_data = jax.vmap(lambda i: tight_single.replace(
        qpos=pre_mid.qpos[i], qvel=pre_mid.qvel[i], ctrl=pre_mid.ctrl[i], eq_active=pre_mid.eq_active[i]
    ))(jp.arange(nworld))
    sync_tree(tight_data)

    @jax.jit
    def mjx_tight_1step_1forward_scan100(d):
        def body(cur, _):
            nxt = env.physics(cur)
            end = env.forward(nxt)
            return nxt, (end.site_xpos[:, 0, 0], end._impl.overflow)
        return jax.lax.scan(body, d, None, length=100)

    components["1g_mjx_tight_pool_1step_1forward_scan100"] = bench_jax(
        mjx_tight_1step_1forward_scan100, tight_data, repeats=10
    )
    _, (_, tight_overflow) = mjx_tight_1step_1forward_scan100(tight_data)
    state_diagnostics["tight_pool_overflow_any"] = bool(np.any(np.asarray(tight_overflow)))

    # Raw MuJoCo-Warp CUDA graph (no JAX FFI) for comparison
    t0 = time.perf_counter()
    mw = mjwarp.put_model(gpu_model)
    dw = mjwarp.make_data(gpu_model, nworld=nworld, naconmax=32 * nworld, njmax=128)
    wp.copy(dw.qpos, wp.from_numpy(np.asarray(pre_mid.qpos, dtype=np.float32), dtype=wp.float32))
    wp.copy(dw.qvel, wp.from_numpy(np.asarray(pre_mid.qvel, dtype=np.float32), dtype=wp.float32))
    wp.copy(dw.ctrl, wp.from_numpy(np.asarray(pre_mid.ctrl, dtype=np.float32), dtype=wp.float32))
    wp.copy(dw.eq_active, wp.from_numpy(np.asarray(pre_mid.eq_active, dtype=bool), dtype=wp.bool))

    def raw_step_fwd():
        mjwarp.step(mw, dw)
        mjwarp.forward(mw, dw)

    raw_step_fwd()
    raw_step_fwd()
    with wp.ScopedCapture() as cap:
        for _ in range(100):
            mjwarp.step(mw, dw)
            mjwarp.forward(mw, dw)
    wp.synchronize()
    raw_compile_s = time.perf_counter() - t0
    raw_samples = []
    for _ in range(15):
        t0 = time.perf_counter()
        wp.capture_launch(cap.graph)
        wp.synchronize()
        raw_samples.append(time.perf_counter() - t0)
    components["1h_raw_mjwarp_cuda_graph_1step_1forward_100x"] = dict(
        compile_s=raw_compile_s,
        warmup=2,
        repeats=15,
        median_s=statistics.median(raw_samples),
        mean_s=statistics.mean(raw_samples),
        min_s=min(raw_samples),
        max_s=max(raw_samples),
    )

    # -------------------------------------------------------------------------
    # 2 & 3. Reference-mapper and Controller components
    # -------------------------------------------------------------------------
    sample_mid = env.measure(pre_mid, mid_state.assigned, mid_state.goals, mid_state.moving)
    sync_tree(sample_mid)

    @jax.jit
    def mapper_reach_requests_1(s, raw, pre):
        command = env.integrate_commands(s.commands, raw, s)
        command = command.at[:, 7].set(
            contact_task_stance.integrate_support_target(s.commands[:, 7], raw[:, 7], env.dt, xp=jp)
        )
        indices = s.start_index
        moving = jp.maximum(s.moving, 0)
        return contact_task_stance.reach_requests(
            env._bank_qpos[indices], s.reference, command, moving,
            env.cold_frames["hand_points"][indices], env.cold_frames["hand_normals"][indices],
            env.cold_frames["foot_points"][indices], env.cold_frames["foot_rotations"][indices],
            env.task_data["target_positions"], env.task_data["target_normals"],
            env.target_rotations, env.ranges, env.motor_names,
            root_position=pre.qpos[:, :3], root_rotation=pre.xmat[:, env.root_body], brake=raw[:, 9],
            reference_tau_s=env.reference_tau_s, action_scale=env.action_scale, xp=jp,
        )

    @jax.jit
    def mapper_stance_only_1(s, raw, pre):
        command = env.integrate_commands(s.commands, raw, s)
        indices = s.start_index
        moving = jp.maximum(s.moving, 0)
        return contact_task_stance.stance_requests(
            env._bank_qpos[indices], s.reference, command, moving,
            env.cold_frames["hand_points"][indices], env.cold_frames["hand_normals"][indices],
            env.cold_frames["foot_points"][indices], env.cold_frames["foot_rotations"][indices],
            env.task_data["target_positions"], env.task_data["target_normals"],
            env.target_rotations, env.ranges, env.motor_names,
            root_position=pre.qpos[:, :3], root_rotation=pre.xmat[:, env.root_body], brake=raw[:, 9],
            reference_tau_s=env.reference_tau_s, action_scale=env.action_scale, xp=jp,
        )

    @jax.jit
    def mapper_endpoint_feasibility_1(pre, s):
        return env._target_endpoint_feasible(pre, s.reference, s.start_index, s.moving)

    components["3a_mapper_reach_requests_single"] = bench_jax(mapper_reach_requests_1, mid_state, act10, pre_mid)
    components["3b_mapper_stance_requests_single"] = bench_jax(mapper_stance_only_1, mid_state, act10, pre_mid)
    components["3c_mapper_endpoint_feasible_single"] = bench_jax(mapper_endpoint_feasibility_1, pre_mid, mid_state)

    # Support allocator: due=False vs due=1 world vs due=all worlds, lax.map vs vmap!
    state_not_due = mid_state._replace(
        metrics=dict(mid_state.metrics, allocation_last_tick=mid_state.ticks)
    )
    # First force a refresh so cached_mask/holds/grip_mode match grip=0
    state_synced_cache = jax.jit(lambda s: env._refresh_feedforward(s, jp.zeros(nworld)))(mid_state)
    state_not_due = state_synced_cache._replace(
        metrics=dict(state_synced_cache.metrics, allocation_last_tick=state_synced_cache.ticks)
    )
    state_due_one = state_not_due._replace(
        metrics=dict(
            state_not_due.metrics,
            allocation_last_tick=state_not_due.metrics["allocation_last_tick"].at[0].set(-100),
        )
    )
    state_due_all = state_not_due._replace(
        metrics=dict(
            state_not_due.metrics,
            allocation_last_tick=jp.full(nworld, -100, jp.int32),
        )
    )
    sync_tree((state_not_due, state_due_one, state_due_all))

    @jax.jit
    def allocator_current(s):
        return env._refresh_feedforward(s, jp.zeros(nworld))

    components["2a_allocator_current_due_false_incl_forward_measure"] = bench_jax(allocator_current, state_not_due)
    components["2b_allocator_current_due_1world_lax_map"] = bench_jax(allocator_current, state_due_one, repeats=10)
    components["2c_allocator_current_due_all_worlds_lax_map"] = bench_jax(allocator_current, state_due_all, repeats=10)

    # Measure actual iteration counts of allocate() on mid_state
    @jax.jit
    def inspect_allocate_iters(s, pre, sample):
        from boulder_v1.gpu_support import point_jacobians
        from boulder_v1.gpu_contact_task_env import ALLOCATOR_ORDER
        contacts, high, _ = env._allocation_contacts(s, pre, sample, jp.zeros(nworld))
        holds = jp.maximum(contacts, 0)
        world = jp.arange(nworld)[:, None]
        mean = sample.foot_points[world, jp.arange(2), holds[:, 2:]]
        bodies = jp.concatenate((env.effector_bodies[2:], env.effector_bodies[:2]))
        body_jac = point_jacobians(env.dof_ancestors[None], pre.cdof, pre.xipos, pre.subtree_com[:, env.body_root_ids])
        gravity = jp.asarray(env.native.opt.gravity, jp.float32)
        bias = -jp.einsum("nbid,b,i->nd", body_jac, env.body_mass, gravity)
        rotations = env.foot_surface_rotations[holds[:, 2:]]
        friction = jp.minimum(1.8, env.hold_friction[holds[:, 2:]])
        caps = env.grip_capacity * env.quality[holds[:, :2]] * s.stamina
        out = {}
        for name in ("low", "high"):
            active = high if name == "high" else high & ~(jp.arange(4)[None] == s.moving[:, None])
            mask = active[:, jp.asarray(ALLOCATOR_ORDER)]
            points = jp.concatenate((
                jp.where(active[:, 2:, None], mean, env.cold_frames["foot_points"][s.start_index]),
                pre.site_xpos[:, env.effectors[:2]],
            ), axis=1)
            jac = point_jacobians(env.dof_ancestors[None, bodies], pre.cdof, points, pre.subtree_com[:, env.body_root_ids[bodies]])
            rows = jp.transpose(jac, (0, 3, 1, 2)).reshape(nworld, 31, 12)
            rows = jp.where(jp.repeat(mask, 3, axis=1)[:, None], rows, 0.0)
            nf = jp.sum(mask[:, :2], axis=1, keepdims=True)
            nh = jp.sum(mask[:, 2:], axis=1, keepdims=True)
            foot_share = jp.where(nh > 0, 0.8, 1.0) * mask[:, :2] / jp.maximum(nf, 1)
            hand_share = jp.where(nf > 0, 0.2, 1.0) * mask[:, 2:] / jp.maximum(nh, 1)
            nominal = (jp.concatenate((foot_share, hand_share), axis=1)[:, :, None] * (-env.mass * gravity)).reshape(nworld, 12)
            _, valid, _, residual, iters = jax.vmap(
                lambda r6, b6, nom, rot, fric, cap, mr, mb, ml, msk: allocate(r6, b6, nom, rot, fric, cap, mr, mb, ml, msk, True)
            )(
                rows[:, :6], bias[:, :6], nominal, rotations, friction,
                jp.where(active[:, :2], caps, 1.0), rows[:, 6:], bias[:, 6:],
                jp.broadcast_to(env.gear, (nworld, 25)), mask,
            )
            out[name] = (valid, residual, iters)
        return out

    alloc_diag = inspect_allocate_iters(mid_state, pre_mid, sample_mid)
    sync_tree(alloc_diag)
    state_diagnostics["allocator_low_iters"] = np.asarray(alloc_diag["low"][2]).tolist()
    state_diagnostics["allocator_low_valid"] = np.asarray(alloc_diag["low"][0]).tolist()
    state_diagnostics["allocator_high_iters"] = np.asarray(alloc_diag["high"][2]).tolist()
    state_diagnostics["allocator_high_valid"] = np.asarray(alloc_diag["high"][0]).tolist()
    print("Allocator iterations:", {k: state_diagnostics[k] for k in ("allocator_low_iters", "allocator_low_valid", "allocator_high_iters", "allocator_high_valid")}, flush=True)

    components["2d_allocator_vmap_both_low_high_excl_forward"] = bench_jax(
        inspect_allocate_iters, mid_state, pre_mid, sample_mid, repeats=10
    )

    @jax.jit
    def controller_sole_and_pd_excl_forward(s, pre, sample, raw):
        _, sole = env._stance_support_torque(s, pre, sample)
        s2 = s._replace(metrics=dict(s.metrics, **sole))
        ref, rate, infeasible = motor_reference(
            s2.reference, s2.rate, env._reference_action(jp.zeros((nworld, 25))), env.ranges, env.dt
        )
        ctrl, sf, valid = env.motor_control(s2, pre, sample, ref, rate, jp.zeros((nworld, 26)), s2.admitted)
        return ctrl, ref, rate, sf, valid & ~infeasible

    components["2e_sole_impedance_and_motor_pd_single"] = bench_jax(
        controller_sole_and_pd_excl_forward, mid_state, pre_mid, sample_mid, act10
    )

    # -------------------------------------------------------------------------
    # 4. Observation encoding
    # -------------------------------------------------------------------------
    @jax.jit
    def observe_only(s, end_data, end_meas):
        return env._observe(s, end_data, end_meas).obs

    components["4_observation_encoding_single"] = bench_jax(observe_only, mid_state, pre_mid, sample_mid)

    # -------------------------------------------------------------------------
    # 5. Contact extraction
    # -------------------------------------------------------------------------
    @jax.jit
    def measure_base_only(d, s):
        return GpuClimbingEnv.measure(env, d, s.assigned, s.goals, s.moving)

    @jax.jit
    def measure_full(d, s):
        return env.measure(d, s.assigned, s.goals, s.moving)

    components["5a_contact_measure_base_single"] = bench_jax(measure_base_only, pre_mid, mid_state)
    components["5b_contact_measure_full_single"] = bench_jax(measure_full, pre_mid, mid_state)

    # -------------------------------------------------------------------------
    # 6. Physical guard evaluation (capture gates, 32x 15-axis SAT box gaps, wall/ROM)
    # -------------------------------------------------------------------------
    @jax.jit
    def physical_guards_only(s, pre, endpoint, applied, end):
        world = jp.arange(nworld)
        limbs = jp.arange(4)
        target_site = env.hold_sites[limbs, s.goals]
        source_site = pre.site_xpos[:, env.effectors]
        target_pos = pre.site_xpos[world[:, None], target_site]
        site_vel = env._point_velocity(pre, jp.broadcast_to(env.effector_bodies, (nworld, 4)), source_site, world[:, None])
        gap = env._gap(pre, s.goals)
        orientation = capture_facing(pre.site_xmat[:, env.effectors], pre.site_xmat[world[:, None], target_site])
        capture_gate = (
            (jp.linalg.norm(source_site - target_pos, axis=-1) <= 0.001)
            & (jp.linalg.norm(site_vel, axis=-1) <= 0.05)
            & (orientation >= np.cos(np.pi / 6))
            & (gap <= 0.001) & (gap > -0.001) & s.separated
        )
        all_gaps = jax.vmap(lambda h: env._gap(endpoint, jp.full((nworld, 4), h)), out_axes=2)(jp.arange(len(env.holds)))
        recontact = jp.any(s.forbidden & ((applied.contacts + end.contacts > 0) | (all_gaps <= 0.0)), axis=(1, 2))
        qvel = endpoint.qvel
        speed = (jp.linalg.norm(qvel[:, :3], axis=1) > 0.1) | (jp.linalg.norm(qvel[:, 3:6], axis=1) > 0.5) | (jp.max(jp.abs(qvel[:, 6:]), axis=1) > 1.0)
        rom = jp.any((endpoint.qpos[:, 7:] < env.ranges[:, 0] - 2e-6) | (endpoint.qpos[:, 7:] > env.ranges[:, 1] + 2e-6), axis=1)
        local_normal = endpoint.geom_xmat[:, :, 1, :]
        shape = env.geom_types[None, :]
        sizes = env.sizes[None, :, :]
        radius = jp.where(shape == 6, jp.sum(jp.abs(local_normal) * sizes, axis=-1), sizes[..., 0])
        wall = jp.any(env.visible_actor[None, :] & (-endpoint.geom_xpos[:, :, 1] - radius < -2e-6), axis=1)
        return capture_gate, recontact, speed, rom, wall

    components["6_physical_guards_single"] = bench_jax(
        physical_guards_only, mid_state, pre_mid, pre_mid, sample_mid, sample_mid
    )

    # -------------------------------------------------------------------------
    # 7. Reward and termination computation
    # -------------------------------------------------------------------------
    @jax.jit
    def reward_and_termination_only(prev_s, cur_s, pre, applied, endpoint, end):
        return env._native_transition(prev_s, cur_s, pre, applied, endpoint, end)

    components["7_reward_and_termination_transition_single"] = bench_jax(
        reward_and_termination_only, mid_state, mid_state, pre_mid, sample_mid, pre_mid, sample_mid
    )

    # -------------------------------------------------------------------------
    # 8. State masking / Data.where overhead
    # -------------------------------------------------------------------------
    mask_sample = jp.arange(nworld) < (nworld // 2)

    @jax.jit
    def data_where_only(m, d1, d2):
        return jax.vmap(lambda done, a, b: a.where(done, b))(m, d1, d2)

    @jax.jit
    def state_select_full(m, s1, s2):
        return env._select(m, s1, s2)

    components["8a_data_where_single"] = bench_jax(data_where_only, mask_sample, pre_mid, mid_state.data)
    components["8b_state_select_full_single"] = bench_jax(state_select_full, mask_sample, mid_state, state0)

    # -------------------------------------------------------------------------
    # 9. Policy inference
    # -------------------------------------------------------------------------
    @jax.jit
    def policy_infer_cont(pol, obs, k):
        return g.policy_action(pol, obs, key=k, mean_bound=cfg.actor_mean_bound, active_actions=cfg.active_actions)

    @jax.jit
    def policy_infer_hybrid(pol, obs, k):
        return hybrid.policy_action(pol, obs, key=k, mean_bound=cfg.actor_mean_bound)

    components["9a_policy_inference_continuous"] = bench_jax(policy_infer_cont, learner, mid_state.obs, key)
    components["9b_policy_inference_hybrid"] = bench_jax(policy_infer_hybrid, hybrid_learner, mid_state.obs, key)

    # -------------------------------------------------------------------------
    # 10 & 11. Full Substep, Inner Step (20ms), Carrier Step (200ms), Rollout Storage, GAE, PPO Update
    # -------------------------------------------------------------------------
    @jax.jit
    def full_native_substep_1(s, act):
        return env._native(s, act)

    @jax.jit
    def full_inner_step_20ms(s, act):
        return env.step(s, act)

    @jax.jit
    def full_carrier_step_200ms(s, act26):
        return carrier.step(s, act26)

    components["10a_full_native_substep_2ms"] = bench_jax(
        full_native_substep_1, mid_state, act10, repeats=10, include_hlo_stats=True
    )
    components["10b_full_inner_step_20ms_10substeps"] = bench_jax(
        full_inner_step_20ms, mid_state, act10, repeats=8, include_hlo_stats=True
    )
    components["10c_full_carrier_step_200ms_100substeps"] = bench_jax(
        full_carrier_step_200ms, mid_state, sample_action, warmup=2, repeats=5, include_hlo_stats=True
    )

    # Rollout H=8 (800 substeps) + GAE + PPO optimization
    collect_h8, update_fn = g.training_kernels(carrier, 8, cfg)
    components["10d_collect_rollout_H8"] = bench_jax(
        collect_h8, mid_state, learner_after_warm, warmup=1, repeats=3, include_hlo_stats=True
    )

    _, _, sample_rollout = collect_h8(mid_state, learner_after_warm)
    sync_tree(sample_rollout)

    @jax.jit
    def gae_batch_fn(roll, stats):
        return g.rollout_batch(roll, stats, cfg)

    components["10e_rollout_gae_and_batch_H8"] = bench_jax(gae_batch_fn, sample_rollout, learner_after_warm.stats)
    full_batch = gae_batch_fn(sample_rollout, learner_after_warm.stats)
    sync_tree(full_batch)
    samples_n = full_batch.obs.shape[0]
    mini_batch = jax.tree.map(lambda x: x[: samples_n // cfg.minibatches], full_batch)
    components["11_ppo_minibatch_update_single"] = bench_jax(
        update_fn, learner_after_warm, mini_batch, full_batch, include_hlo_stats=True
    )

    if fast is not None:
        from boulder_v1.gpu_support import point_jacobians
        from boulder_v1.gpu_contact_task_env import ALLOCATOR_ORDER

        @jax.jit
        def fast_alloc_both(s, pre, sample):
            contacts, high, _ = env._allocation_contacts(s, pre, sample, jp.zeros(nworld))
            holds = jp.maximum(contacts, 0)
            world = jp.arange(nworld)[:, None]
            mean = sample.foot_points[world, jp.arange(2), holds[:, 2:]]
            bodies = jp.concatenate((env.effector_bodies[2:], env.effector_bodies[:2]))
            body_jac = point_jacobians(
                env.dof_ancestors[None], pre.cdof, pre.xipos, pre.subtree_com[:, env.body_root_ids]
            )
            gravity = jp.asarray(env.native.opt.gravity, jp.float32)
            bias = -jp.einsum("nbid,b,i->nd", body_jac, env.body_mass, gravity)
            rotations = env.foot_surface_rotations[holds[:, 2:]]
            friction = jp.minimum(1.8, env.hold_friction[holds[:, 2:]])
            caps = env.grip_capacity * env.quality[holds[:, :2]] * s.stamina
            low_active = high & ~(jp.arange(4)[None] == s.moving[:, None])
            return fast.solve_low_high_allocations(
                env, s, pre, mean, body_jac, bias, rotations, friction, caps, low_active, high, jp.ones(nworld, bool)
            )

        @jax.jit
        def fast_mapper_reach(s, raw, pre):
            command = env.integrate_commands(s.commands, raw, s)
            command = command.at[:, 7].set(
                contact_task_stance.integrate_support_target(s.commands[:, 7], raw[:, 7], env.dt, xp=jp)
            )
            indices = s.start_index
            moving = jp.maximum(s.moving, 0)
            return fast.reach_requests_fast(
                env._bank_qpos[indices], s.reference, command, moving,
                env.cold_frames["hand_points"][indices], env.cold_frames["hand_normals"][indices],
                env.cold_frames["foot_points"][indices], env.cold_frames["foot_rotations"][indices],
                env.task_data["target_positions"], env.task_data["target_normals"],
                env.target_rotations, env.ranges, env.motor_names,
                root_position=pre.qpos[:, :3], root_rotation=pre.xmat[:, env.root_body], brake=raw[:, 9],
                reference_tau_s=env.reference_tau_s, action_scale=env.action_scale, xp=jp,
            )

        @jax.jit
        def fast_measure_fn(d, s):
            return fast.measure_fast(env, d, s.assigned, s.goals, s.moving)

        fast_eval_advance = fast.build_fast_advance(env)
        fast_epoch_update = fast.make_ppo_epoch_updater(g, cfg, samples_n)

        components["opt_2d_allocator_fused_low_high_excl_forward"] = bench_jax(
            fast_alloc_both, mid_state, pre_mid, sample_mid, repeats=15
        )
        components["opt_3a_mapper_reach_requests_fast"] = bench_jax(
            fast_mapper_reach, mid_state, act10, pre_mid, repeats=15
        )
        components["opt_5b_measure_fast_single"] = bench_jax(
            fast_measure_fn, pre_mid, mid_state, repeats=15
        )
        components["opt_10b_fast_eval_step_20ms_10substeps"] = bench_jax(
            fast_eval_advance, mid_state, sample_action, repeats=10, include_hlo_stats=True
        )
        components["opt_11_fused_ppo_epochs_minibatches"] = bench_jax(
            fast_epoch_update, learner_after_warm, full_batch, jax.random.PRNGKey(99), repeats=15
        )

    # -------------------------------------------------------------------------
    # 12. Environment resets
    # -------------------------------------------------------------------------
    @jax.jit
    def reset_cold_fn():
        return env._reset()

    @jax.jit
    def reset_done_fn(s):
        return env._reset_done(s)

    state_none_done = mid_state._replace(done=jp.zeros(nworld, bool))
    state_half_done = mid_state._replace(done=mask_sample, failure=jp.where(mask_sample, 14, 0))
    components["12a_reset_cold"] = bench_jax(reset_cold_fn)
    components["12b_reset_done_when_none_done"] = bench_jax(reset_done_fn, state_none_done)
    components["12c_reset_done_when_half_done"] = bench_jax(reset_done_fn, state_half_done)

    # -------------------------------------------------------------------------
    # 13. Host-device synchronization, metric_summary I/O, and transfer_guard audit
    # -------------------------------------------------------------------------
    transfer_audit = {}
    compiled_h2, _ = g.training_kernels(carrier, 2, cfg)
    compiled_h2 = compiled_h2.lower(mid_state, learner_after_warm).compile()
    compiled_upd = update_fn.lower(learner_after_warm, mini_batch, full_batch).compile()
    try:
        with jax.transfer_guard("disallow"):
            s_tmp, l_tmp, r_tmp = compiled_h2(mid_state, learner_after_warm)
            sync_tree(r_tmp)
        transfer_audit["collect_rollout_zero_host_transfers"] = True
    except Exception as exc:
        transfer_audit["collect_rollout_zero_host_transfers"] = False
        transfer_audit["collect_rollout_transfer_error"] = str(exc)

    try:
        with jax.transfer_guard("disallow"):
            l_tmp2, m_tmp = compiled_upd(learner_after_warm, mini_batch, full_batch)
            sync_tree(m_tmp)
        transfer_audit["ppo_minibatch_zero_host_transfers"] = True
    except Exception as exc:
        transfer_audit["ppo_minibatch_zero_host_transfers"] = False
        transfer_audit["ppo_minibatch_transfer_error"] = str(exc)

    # Measure host transfer of env.metric_summary(mid_state) (called each PPO update in local_gpu_worker.py)
    t_sum_samples = []
    env.metric_summary(mid_state)
    for _ in range(10):
        t0 = time.perf_counter()
        env.metric_summary(mid_state)
        t_sum_samples.append(time.perf_counter() - t0)
    components["13a_host_metric_summary_transfer"] = dict(
        repeats=10,
        median_s=statistics.median(t_sum_samples),
        mean_s=statistics.mean(t_sum_samples),
    )

    # Actor device sync vs host transfer
    @jax.jit
    def infer_only(pol, obs):
        return g.infer(pol, obs, config=cfg)

    inf_compiled = infer_only.lower(learner, mid_state.obs).compile()
    sync_tree(inf_compiled(learner, mid_state.obs))
    dev_sync_s, host_copy_s = [], []
    for _ in range(30):
        t0 = time.perf_counter()
        sync_tree(inf_compiled(learner, mid_state.obs))
        dev_sync_s.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        np.asarray(inf_compiled(learner, mid_state.obs))
        host_copy_s.append(time.perf_counter() - t0)
    components["13b_actor_device_sync_vs_host_copy"] = dict(
        device_sync_median_us=statistics.median(dev_sync_s) * 1e6,
        host_copy_median_us=statistics.median(host_copy_s) * 1e6,
    )

    # -------------------------------------------------------------------------
    # 14. Optional JAX GPU Trace (opt-in; GraphMode.WARP can deadlock CUPTI on CUDA 12.9)
    # -------------------------------------------------------------------------
    trace_summary = {
        "available": False,
        "reason": "skipped_by_default_cupti_warp_cuda_graph_deadlock_cuda12_9" if not trace else "not_run",
    }
    if trace:
        trace_dir = output_dir / f"jax_trace_n{nworld}"
        sync_tree(compiled_h2(mid_state, learner_after_warm))
        with jax.profiler.trace(str(trace_dir)):
            _, _, traced_roll = compiled_h2(mid_state, learner_after_warm)
            sync_tree(traced_roll)
        trace_summary = parse_jax_trace(trace_dir)

    # Summarize per-PPO-transition (100 substeps) contribution of each component
    substeps_per_transition = 100
    per_transition_ms = {
        "measured_carrier_step_200ms": components["10c_full_carrier_step_200ms_100substeps"]["median_s"] * 1000.0,
        "measured_rollout_per_step_ms": (components["10d_collect_rollout_H8"]["median_s"] / 8.0) * 1000.0,
        "100x_full_native_substep_isolated_ms": components["10a_full_native_substep_2ms"]["median_s"] * substeps_per_transition * 1000.0,
        "100x_mjx_step_only_in_scan_ms": components["1d_mjx_step_only_scan100"]["median_s"] * 1000.0,
        "100x_mjx_1step_1forward_in_scan_ms": components["1e_mjx_1step_1forward_scan100"]["median_s"] * 1000.0,
        "100x_mjx_1step_5forward_current_load_in_scan_ms": components["1f_mjx_1step_5forward_scan100_current_load"]["median_s"] * 1000.0,
        "100x_mjx_tight_pool_1step_1forward_in_scan_ms": components["1g_mjx_tight_pool_1step_1forward_scan100"]["median_s"] * 1000.0,
        "100x_raw_mjwarp_cuda_graph_1step_1forward_ms": components["1h_raw_mjwarp_cuda_graph_1step_1forward_100x"]["median_s"] * 1000.0,
        "100x_mapper_reach_requests_ms": components["3a_mapper_reach_requests_single"]["median_s"] * substeps_per_transition * 1000.0,
        "100x_mapper_stance_only_ms": components["3b_mapper_stance_requests_single"]["median_s"] * substeps_per_transition * 1000.0,
        "200x_mapper_endpoint_feasible_ms": components["3c_mapper_endpoint_feasible_single"]["median_s"] * 200 * 1000.0,
        "2x_allocator_due_all_lax_map_ms": components["2c_allocator_current_due_all_worlds_lax_map"]["median_s"] * 2 * 1000.0,
        "2x_allocator_due_1world_lax_map_ms": components["2b_allocator_current_due_1world_lax_map"]["median_s"] * 2 * 1000.0,
        "2x_allocator_vmap_excl_forward_ms": components["2d_allocator_vmap_both_low_high_excl_forward"]["median_s"] * 2 * 1000.0,
        "100x_sole_and_motor_pd_ms": components["2e_sole_impedance_and_motor_pd_single"]["median_s"] * substeps_per_transition * 1000.0,
        "500x_contact_measure_full_current_ms": components["5b_contact_measure_full_single"]["median_s"] * 500 * 1000.0,
        "200x_contact_measure_full_needed_ms": components["5b_contact_measure_full_single"]["median_s"] * 200 * 1000.0,
        "100x_observation_encoding_current_ms": components["4_observation_encoding_single"]["median_s"] * substeps_per_transition * 1000.0,
        "1x_observation_encoding_needed_ms": components["4_observation_encoding_single"]["median_s"] * 1 * 1000.0,
        "100x_physical_guards_ms": components["6_physical_guards_single"]["median_s"] * substeps_per_transition * 1000.0,
        "100x_reward_and_termination_ms": components["7_reward_and_termination_transition_single"]["median_s"] * substeps_per_transition * 1000.0,
        "300x_data_where_current_ms": components["8a_data_where_single"]["median_s"] * 300 * 1000.0,
        "100x_state_select_full_current_ms": components["8b_state_select_full_single"]["median_s"] * 100 * 1000.0,
        "1x_policy_inference_continuous_ms": components["9a_policy_inference_continuous"]["median_s"] * 1000.0,
        "ppo_4minibatches_amortized_per_step_H32_ms": (components["11_ppo_minibatch_update_single"]["median_s"] * 4 / 32.0) * 1000.0,
    }
    if fast is not None:
        per_transition_ms.update({
            "opt_2x_allocator_fused_excl_forward_ms": components["opt_2d_allocator_fused_low_high_excl_forward"]["median_s"] * 2 * 1000.0,
            "opt_100x_mapper_reach_requests_fast_ms": components["opt_3a_mapper_reach_requests_fast"]["median_s"] * substeps_per_transition * 1000.0,
            "opt_100x_measure_fast_ms": components["opt_5b_measure_fast_single"]["median_s"] * substeps_per_transition * 1000.0,
            "opt_10x_fast_eval_step_20ms_100substeps_ms": components["opt_10b_fast_eval_step_20ms_10substeps"]["median_s"] * 10 * 1000.0,
            "opt_ppo_epochs_minibatches_amortized_H32_ms": (components["opt_11_fused_ppo_epochs_minibatches"]["median_s"] / 32.0) * 1000.0,
        })
    per_transition_ms["implied_ppo_transitions_per_s_current"] = (
        nworld / (per_transition_ms["measured_rollout_per_step_ms"] / 1000.0)
    )

    rollout_step_ms = per_transition_ms["measured_rollout_per_step_ms"]
    carrier_ms = per_transition_ms["measured_carrier_step_200ms"]
    mjx_2ffi_ms = per_transition_ms["100x_mjx_1step_1forward_in_scan_ms"]
    attribution_inclusive_vs_exclusive = {
        "inclusive_rollout_per_transition_ms": rollout_step_ms,
        "inclusive_carrier_step_ms": carrier_ms,
        "exclusive_policy_and_reset_overhead_ms": max(0.0, rollout_step_ms - carrier_ms),
        "inclusive_physics_step_plus_forward_ms": mjx_2ffi_ms,
        "exclusive_non_physics_controller_state_overhead_ms": max(0.0, carrier_ms - mjx_2ffi_ms),
        "component_standalone_note": (
            "Standalone single-call microbenchmarks include per-dispatch launch overhead and "
            "lack cross-component XLA fusion present inside the compiled scan; use scan100 "
            "measurements and exclusive differences alongside standalone microbenchmarks."
        ),
    }

    return dict(
        rollout_backend=rollout_backend,
        nworld=nworld,
        gpu_uuid=GPU,
        jax_default_matmul_precision=os.environ["JAX_DEFAULT_MATMUL_PRECISION"],
        init_timings=init_timings,
        state_diagnostics=state_diagnostics,
        transfer_audit=transfer_audit,
        per_ppo_transition_breakdown_ms=per_transition_ms,
        attribution_inclusive_vs_exclusive=attribution_inclusive_vs_exclusive,
        components=components,
        jax_gpu_trace=trace_summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, nargs="+", default=[6, 12])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollout-backend", choices=("reference", "optimized"), default="reference")
    parser.add_argument("--jax-trace", action="store_true", help="Opt-in JAX profiler trace (disabled by default due to CUDA 12.9 CUPTI + Warp CUDA graph deadlock)")
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        stack.enter_context(_acquire_lock(GPU_LOCK))
        foreign = _foreign_compute()
        if foreign:
            raise RuntimeError(f"Foreign GPU compute active on {GPU}: {foreign}; yielding to Track B")
        results = {}
        for nw in args.worlds:
            print(f"\n=== Profiling Reach20 Rollout Architecture ({args.rollout_backend}): nworld={nw} ===", flush=True)
            res = run_profile(nw, out, rollout_backend=args.rollout_backend, trace=(args.jax_trace and nw == args.worlds[-1]))
            results[str(nw)] = res
            atomic_json(out / f"profile_n{nw}.json", res)
            print(json.dumps(res["per_ppo_transition_breakdown_ms"], indent=2), flush=True)
        atomic_json(out / "profile_summary.json", results)


if __name__ == "__main__":
    main()
