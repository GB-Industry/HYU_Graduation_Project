#!/usr/bin/env python3
"""Measure real native rollouts, exclusive bottlenecks and spawned CPU scaling.

No PPO, no recorded-state transition cache, and no physics/safety overrides.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


class Timings:
    """Nested inclusive timers, charging elapsed time exclusively to the leaf."""
    def __init__(self, clock=time.perf_counter):
        self.clock, self.active, self.stamp = clock, "python_other", clock()
        self.exclusive, self.inclusive, self.calls = {}, {}, {}

    def wrap(self, category, function):
        def call(*args, **kwargs):
            entered = self.clock()
            self.exclusive[self.active] = self.exclusive.get(self.active, 0.) + entered - self.stamp
            parent, self.active, self.stamp = self.active, category, entered
            self.calls[category] = self.calls.get(category, 0) + 1
            try:
                return function(*args, **kwargs)
            finally:
                end = self.clock()
                self.exclusive[self.active] = self.exclusive.get(self.active, 0.) + end - self.stamp
                self.inclusive[category] = self.inclusive.get(category, 0.) + end - entered
                self.active, self.stamp = parent, end
        return call

    def finish(self):
        end = self.clock()
        self.exclusive[self.active] = self.exclusive.get(self.active, 0.) + end - self.stamp
        self.stamp = end
        return {"exclusive_s": self.exclusive, "inclusive_s_not_additive": self.inclusive,
                "calls": self.calls}


def episode(mode="training", route="left_step", *, ledger=None, profile=False, seed=17):
    import numpy as np
    import mujoco
    from boulder_v1 import rl_env, single_hand, foot_transfer, static_control, reference_candidates
    from boulder_v1.grasp import GraspManager
    from boulder_v1.static_state import _integration_state
    from scripts.validate_stage6a import ROUTES
    from scripts.validate_whole_body import _evidence_value

    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    digest, step_count, fatigue_count = hashlib.sha256(), [0], [0]
    timer = Timings()
    original_step = mujoco.mj_step
    original_complete = GraspManager.completed_native_step

    def native_step(model, data):
        original_step(model, data)
        step_count[0] += 1
        digest.update(_integration_state(model, data).tobytes())
        digest.update(data.efc_force.tobytes())

    with ExitStack() as stack:
        sink = stack.enter_context(Path(ledger).open("w")) if ledger else None

        def complete(manager, before, *, applied_data):
            original_complete(manager, before, applied_data=applied_data)
            fatigue_count[0] += 1
            snapshot = manager.fatigue_snapshot()
            digest.update(np.asarray([snapshot[l].stamina for l in snapshot]).tobytes())
            if sink is not None:
                writer = lambda: sink.write(json.dumps(_evidence_value(snapshot), allow_nan=False) + "\n")
                timer.wrap("evidence_recording_serialization", writer)() if profile else writer()

        stack.enter_context(patch.object(mujoco, "mj_step", timer.wrap("native_integration", native_step) if profile else native_step))
        stack.enter_context(patch.object(GraspManager, "completed_native_step", timer.wrap("fatigue_update", complete) if profile else complete))
        if profile:
            for name in ("contact_snapshot", "evaluate_and_update", "_capture_measurement"):
                original = getattr(GraspManager, name)
                stack.enter_context(patch.object(GraspManager, name, timer.wrap("contact_grasp_evaluation", original)))
            for module in (rl_env, single_hand, foot_transfer, static_control):
                for name in ("compute_pose_control", "_shape_reference"):
                    if hasattr(module, name):
                        stack.enter_context(patch.object(module, name, timer.wrap("torque_reference_control", getattr(module, name))))
                for name in ("_finite_state", "_unexpected_loaded_contacts"):
                    if hasattr(module, name):
                        stack.enter_context(patch.object(module, name, timer.wrap("required_safety_checks", getattr(module, name))))
                if hasattr(module, "asdict"):
                    stack.enter_context(patch.object(module, "asdict", timer.wrap("evidence_recording_serialization", module.asdict)))
            for module in (single_hand, foot_transfer):
                for name in ("solve_hand_reference", "solve_foot_reference", "solve_contact_pose"):
                    if hasattr(module, name):
                        stack.enter_context(patch.object(module, name, timer.wrap("reference_generation_search", getattr(module, name))))
            stack.enter_context(patch.object(reference_candidates, "assess_hand_transfer",
                timer.wrap("reference_generation_search", reference_candidates.assess_hand_transfer)))
            for name in ("_observation", "_info", "_pelvis_z"):
                original = getattr(rl_env.BoulderEnv, name)
                stack.enter_context(patch.object(rl_env.BoulderEnv, name, timer.wrap("reward_observation", original)))

        def reset():
            e = rl_env.BoulderEnv(execution_mode=mode, record_samples=False)
            e.reset(seed=seed)
            return e
        begin = time.perf_counter()
        env = timer.wrap("reset_source_preparation", reset)() if profile else reset()
        reset_wall = time.perf_counter() - begin
        actions = []
        total_reward = 0.
        for limb, target in ROUTES[route]:
            before = _integration_state(env.model, env.data)
            reference = env.reference
            begin = time.perf_counter()
            _, reward, terminated, truncated, info = env.step(env.action_index(limb, target))
            move = env.last_transfer
            actions.append({"limb": limb.value, "target": target, "wall_s": time.perf_counter() - begin,
                "native_s": info["action_duration_s"], "status": info["status"],
                "steps": move["steps"] if move else 0, "reward": reward, "reward_terms": info["reward_terms"],
                "terminated": terminated, "truncated": truncated,
                "incoming_reference_preserved": bool(move and np.array_equal(before, move["initial_integration_state"])),
                "native_valid": bool(move and move["success"] and info["readiness"]["ready"]),
                "slip_max": move.get("foot_slip_max_m_s") if move else None})
            total_reward += reward
            if terminated or truncated:
                break
        wall = time.perf_counter() - started
        cpu_after = resource.getrusage(resource.RUSAGE_SELF)
        cpu = cpu_after.ru_utime + cpu_after.ru_stime - cpu_before.ru_utime - cpu_before.ru_stime
        result = {"mode": mode, "route": route, "ledger": bool(ledger), "profiled": profile,
            "pid": os.getpid(), "wall_s": wall, "reset_wall_s": reset_wall, "cpu_s": cpu,
            "cpu_percent_one_core": 100. * cpu / wall, "peak_rss_mib": cpu_after.ru_maxrss / 1024.,
            "native_s": env._elapsed, "native_steps_including_setup": step_count[0],
            "fatigue_updates": fatigue_count[0], "native_trajectory_sha256": digest.hexdigest(),
            "goal": bool(info["goal_reached"]), "reward": total_reward,
            "final_stamina": {l.value: s for l, s in env.manager.stamina.items()},
            "final_contacts": {l.value: h for l, h in env.manager.contact_configuration().items()},
            "independent_owned_session": env.manager.model is env.model and env.manager.data is env.data,
            "accepted": bool(info["goal_reached"] and len(actions) == 3 and step_count[0] == fatigue_count[0]
                             and all(a["native_valid"] and a["incoming_reference_preserved"] for a in actions)),
            "actions": actions, "timings": timer.finish() if profile else None}
        env.close()
    return result


def _worker(rank, mode, episodes):
    return [episode(mode, "left_step" if rank % 2 == 0 else "right_step", seed=17 + i)
            for i in range(episodes)]


def parallel_group(workers, episodes=1):
    started = time.perf_counter()
    peak_sum_rss = 0.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(_worker, rank, "training", episodes) for rank in range(workers)]
        while not all(f.done() for f in futures):
            rss = 0.
            for process in pool._processes.values():
                try:
                    rss += int(Path(f"/proc/{process.pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
                except (OSError, IndexError, ValueError):
                    pass
            peak_sum_rss = max(peak_sum_rss, rss / 2**20)
            time.sleep(.2)
        results = [r for future in futures for r in future.result()]
    wall = time.perf_counter() - started
    transitions = sum(len(r["actions"]) for r in results)
    cpu = sum(r["cpu_s"] for r in results)
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {"workers": workers, "episodes": len(results), "transitions": transitions,
        "wall_s": wall, "episodes_per_hour": len(results) * 3600. / wall,
        "transitions_per_hour": transitions * 3600. / wall,
        "aggregate_cpu_percent_one_core": cpu / wall * 100.,
        "available_cpus": available, "fraction_available_cpu": cpu / wall / available,
        "sampled_peak_worker_rss_sum_mib": peak_sum_rss,
        "peak_individual_rss_mib": max(r["peak_rss_mib"] for r in results),
        "independent_pids": len({r["pid"] for r in results}) == workers,
        "accepted": all(r["accepted"] and r["independent_owned_session"] for r in results), "results": results}


def scaling(groups):
    base = next(g for g in groups if g["workers"] == 1)["transitions_per_hour"]
    for group in groups:
        group["speedup"] = group["transitions_per_hour"] / base
        group["scaling_efficiency"] = group["speedup"] / group["workers"]
        group["budget_hours"] = {str(n): n / group["transitions_per_hour"] for n in (128, 1024, 10000, 50000)}
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("profile", "parallel", "all"), default="all")
    parser.add_argument("--episodes-per-worker", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "stage6b0-throughput")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (args.episodes_per_worker < 1 or not output.parent.is_dir() or not output.is_relative_to(ROOT / "outputs")
            or output == ROOT / "outputs" or output.exists() and any(output.iterdir())):
        parser.error("Use a new dedicated output directory and positive episode count")
    output.mkdir(exist_ok=True)
    # Same scheduling setting for every group; no physics timestep change.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [Path(__file__), *sorted((ROOT / "src" / "boulder_v1").glob("*.py"))]}
    profiles, groups = [], []
    if args.suite in ("profile", "all"):
        for mode, ledger in (("audited", True), ("audited", False), ("training", False)):
            print(f"[PROFILE] {mode}, ledger={ledger}", flush=True)
            result = episode(mode, ledger=output / "audited_intervals.jsonl" if ledger else None, profile=True)
            profiles.append(result)
            (output / f"profile_{mode}_{'ledger' if ledger else 'no_ledger'}.json").write_text(json.dumps(result, indent=2))
    if args.suite in ("parallel", "all"):
        for workers in (1, 2, 4):
            print(f"[PARALLEL] {workers} independent spawned environments", flush=True)
            group = parallel_group(workers, args.episodes_per_worker)
            groups.append(group)
            (output / f"parallel_{workers}.json").write_text(json.dumps(group, indent=2))
        scaling(groups)
    stable = all(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest for path, digest in hashes.items())
    equivalent = len({r["native_trajectory_sha256"] for r in profiles}) == 1 if profiles else None
    accepted = stable and all(r["accepted"] for r in profiles + groups) and (equivalent is not False)
    report = {"source_hashes": hashes, "source_hashes_stable": stable, "accepted": accepted,
        "trajectory_equivalence": equivalent, "profiles": profiles, "parallel": groups,
        "measurement_scope": "Real 2ms native episodes; profiling/hashing overhead included, no PPO; one repetition is not a throughput confidence interval",
        "thread_limits": {n: os.environ[n] for n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "training_ready": False}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"accepted": accepted, "trajectory_equivalence": equivalent,
                      "parallel": [{k: g[k] for k in ("workers", "transitions_per_hour", "episodes_per_hour", "scaling_efficiency")} for g in groups]}), flush=True)
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
