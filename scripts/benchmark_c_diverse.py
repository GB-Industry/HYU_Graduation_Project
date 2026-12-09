#!/usr/bin/env python3
"""Benchmark C detached-foot and goal-control rollouts, without optimizer updates.

Run on an idle NVIDIA GPU. Each environment/world-count pair runs in a fresh
subprocess. --plan prints the bounded sweep without importing JAX or querying a GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import statistics
import subprocess
import sys
from threading import Event, Thread
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENVIRONMENTS = ("nominal", "diverse")
CONNECTED = ("connected", "core_connected")
ENVIRONMENTS = (*DEFAULT_ENVIRONMENTS, "goal", "active_reference", "transfer", "release", *CONNECTED)
SHOES = ("toe-v1", "stock")
SCHEMA = "c_diverse_benchmark_v1"
RESULT_PREFIX = "C_DIVERSE_BENCHMARK_RESULT "
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
GPU_FIELDS = {
    "utilization.gpu": "gpu_util_pct",
    "utilization.memory": "gpu_memory_util_pct",
    "memory.used": "gpu_memory_used_mib",
    "memory.total": "gpu_memory_total_mib",
    "temperature.gpu": "gpu_temperature_c",
}
SMI_TIMEOUT_S = 2.0


def _validate(case, timeout_s):
    if case["environment"] not in ENVIRONMENTS:
        raise ValueError(f"environment must be one of {ENVIRONMENTS}")
    if case["shoe"] not in SHOES or (case["environment"] != "nominal" and case["shoe"] != "toe-v1"):
        raise ValueError("Only nominal allows stock; all other environments require toe-v1")
    if case.get("normalize_first_batch") and (case.get("frozen_identity") or case["environment"] == "core_connected"):
        raise ValueError("Frozen identity cannot fit initial observation stats")
    for key, low, high in (("nworld", 1, 1024), ("horizon", 1, 128), ("repeats", 1, 20),
                           ("warmups", 1, 5), ("seed", 0, 2**32 - 1)):
        value = case[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key} must be an integer in [{low}, {high}]")
    interval = case["sample_interval_s"]
    if not (interval == 0 or .25 <= interval <= 30):
        raise ValueError("sample_interval_s must be 0 (disabled) or in [0.25, 30]")
    if not 1 <= timeout_s <= 1800:
        raise ValueError("timeout_s must be in [1, 1800]")
    if case["gpu"] is not None and not GPU_UUID.fullmatch(case["gpu"]):
        raise ValueError("gpu must be a full physical NVIDIA GPU UUID (GPU-...)")


def _sample_gpu(gpu, interval, stop, samples):
    command = ["nvidia-smi", "-i", gpu, "--query-gpu=" + ",".join(GPU_FIELDS),
               "--format=csv,noheader,nounits"]
    while not stop.is_set():
        start = time.monotonic()
        try:
            stdout = subprocess.run(command, capture_output=True, text=True, check=True,
                                    timeout=SMI_TIMEOUT_S).stdout
            row, = csv.reader(stdout.splitlines(), skipinitialspace=True)
            values = {}
            for key, cell in zip(GPU_FIELDS.values(), row, strict=True):
                try:
                    value = float(cell)
                except ValueError:  # nvidia-smi can return N/A or [Not Supported].
                    value = None
                values[key] = value if value is not None and math.isfinite(value) else None
        except (OSError, subprocess.SubprocessError, ValueError, csv.Error) as exc:
            values = {"error": str(exc)[-300:]}
        end = time.monotonic()
        samples.append(((start + end) / 2., end - start, values))
        if "error" in values:
            break  # Benchmark timings remain useful; don't repeatedly invoke a failing monitor.
        stop.wait(max(0., interval - (end - start)))


def _measure(jax, kernel, inputs, project, case):
    """Compile, warm, then time synchronized invocations with fixed resident inputs."""
    started = time.monotonic()
    run = jax.jit(kernel).lower(*inputs).compile()
    compile_s = time.monotonic() - started
    started = time.monotonic()
    for _ in range(case["warmups"]):
        jax.block_until_ready(run(*inputs))
    warmup_s = time.monotonic() - started

    stop, samples = Event(), []
    monitor = None
    if case["sample_interval_s"]:
        monitor = Thread(target=_sample_gpu, args=(case["gpu"], case["sample_interval_s"], stop, samples))
        monitor.start()
    records, windows = [], []
    before = resource.getrusage(resource.RUSAGE_SELF)
    try:
        for i in range(case["repeats"]):
            start = time.monotonic()
            result = jax.block_until_ready(run(*inputs))
            windows.append((start, time.monotonic()))
            record, extra = project(result, i == case["repeats"] - 1)
            records.append(record)
            del result  # Keep only accounting fields and, if needed, the last action tape source.
    finally:
        after = resource.getrusage(resource.RUSAGE_SELF)
        stop.set()
        if monitor is not None:
            monitor.join()

    walls = [end - start for start, end in windows]
    origin = windows[0][0]
    telemetry = [dict(offset_s=midpoint - origin, query_s=latency,
                      in_timed_call=any(start <= midpoint <= end for start, end in windows), **values)
                 for midpoint, latency, values in samples]
    in_call = [row for row in telemetry if row["in_timed_call"] and "error" not in row]
    means, peaks = {}, {}
    for key in GPU_FIELDS.values():
        values = [row[key] for row in in_call if row[key] is not None]
        means[key] = statistics.fmean(values) if values else None
        peaks[key] = max(values) if values else None
    user, system = after.ru_utime - before.ru_utime, after.ru_stime - before.ru_stime
    return dict(compile_s=compile_s, warmup_s=warmup_s, wall_s=sum(walls), median_wall_s=statistics.median(walls),
                sample_wall_s=walls, cpu_user_s=user, cpu_system_s=system,
                cpu_pct_one_core=100. * (user + system) / (windows[-1][1] - origin),
                lifetime_peak_rss_mib=after.ru_maxrss / 1024.,
                gpu=dict(samples=telemetry, in_call_sample_count=len(in_call), mean=means, sampled_max=peaks)), records, extra


def _account(jax, jp, phase, records, reference, case, dt, substeps):
    """Reduce on device after timing; transfer only seven counters per repetition."""
    @jax.jit
    def summarize(records, reference):
        duration, reset, failure, abort, final_abort = (jp.stack(fields) for fields in zip(*records))
        ticks = jp.rint(duration / dt)
        valid = jp.isfinite(duration) & (duration >= 0) & (ticks <= substeps) & (jp.abs(duration / dt - ticks) < .001)
        axes = (1, 2)
        matched = jp.all(ticks == jp.rint(reference[0] / dt), axis=axes)
        for actual, expected in zip((reset, failure, abort), reference[1:4]):
            matched &= jp.all(actual == expected, axis=axes)
        matched &= jp.all(final_abort == reference[4], axis=1)
        return jp.stack((jp.where(valid, ticks, 0).astype(jp.int32).sum(axes), reset.sum(axes),
                         ((failure != 0) & reset).sum(axes), abort.sum(axes), final_abort.sum(1),
                         (~valid).sum(axes), matched), axis=1)

    samples = []
    for wall, row in zip(phase.pop("sample_wall_s"), jax.device_get(summarize(tuple(records), reference)).tolist(), strict=True):
        intervals, resets, failures, aborts, final_aborts, invalid, matches = row
        samples.append(dict(wall_s=wall, active_physics_intervals=intervals, episode_resets=resets,
                            physical_failures=failures, step_operational_aborts=aborts,
                            final_operational_abort_lanes=final_aborts, invalid_durations=invalid,
                            activity_matches_last_collect=bool(matches)))
    intervals = sum(row["active_physics_intervals"] for row in samples)
    decisions = case["nworld"] * case["horizon"] * case["repeats"]
    invalid = any(row["invalid_durations"] for row in samples)
    aborted = any(row["step_operational_aborts"] or row["final_operational_abort_lanes"] for row in samples)
    phase.update(samples=samples, status="invalid_duration" if invalid else "operational_abort" if aborted else "ok",
                 decisions=decisions, decisions_per_s=decisions / phase["wall_s"],
                 active_physics_intervals=intervals, active_physics_intervals_per_s=intervals / phase["wall_s"],
                 active_fraction=intervals / (decisions * substeps), simulated_seconds=intervals * dt)


def _worker(case):
    sys.path.insert(0, str(ROOT / "src"))
    import jax
    import jax.numpy as jp
    import mujoco

    from boulder_v1 import gpu_learning as g

    environment = case["environment"]
    if environment == "goal":
        from boulder_v1.c_goal_env import CGoalEnv
        from boulder_v1.c_goal_tasks import build_fixture
    elif environment == "release":
        from boulder_v1.c_release_env import CReleaseEnv
        from boulder_v1.c_release_fixture import build_c_release_fixture
    elif environment in CONNECTED:
        from boulder_v1.c_connected_env import CConnectedEnv
        from boulder_v1.c_connected_fixture import build_connected_fixture
        from boulder_v1.c_core_connected_env import CCoreConnectedEnv
    else:
        from boulder_v1.unified_body import Variant
        from boulder_v1.unified_contact import build_contact_model
        from boulder_v1.unified_layouts import make_unified_layout

        if environment == "nominal":
            from boulder_v1.c_foot_motion_env import CFootMotionEnv as Environment
        elif environment == "diverse":
            from boulder_v1.c_diverse_env import CDiverseFootEnv as Environment
        elif environment == "transfer":
            from boulder_v1.c_transfer_env import CTransferEnv as Environment
        else:
            from boulder_v1.c_active_reference_env import CActiveReferenceEnv as Environment

    started = time.monotonic()
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError("Benchmark requires exactly one visible NVIDIA JAX GPU")
    nworld = case["nworld"]
    if environment == "goal":
        cm, fixture = build_fixture("compact_anchor", "baseline")
        env = CGoalEnv(cm, nworld, fixture=fixture, seed=case["seed"], distribution="mixed", difficulty=2)
    elif environment == "release":
        fixture = build_c_release_fixture()
        cm = fixture.cm
        env = CReleaseEnv(fixture,nworld,seed=case["seed"])
    elif environment in CONNECTED:
        fixture=build_connected_fixture()
        cm=fixture.cm
        env=(CCoreConnectedEnv if environment == "core_connected" else CConnectedEnv)(fixture,nworld,seed=case["seed"])
    else:
        cm = build_contact_model(make_unified_layout("asymmetric_high_step"), Variant.DIRECTIONAL, shoe=case["shoe"])
        env = Environment(cm, nworld, **({"seed": case["seed"]} if environment in ("active_reference", "transfer") else {}))
    dt, cadence = float(env.dt), float(env.decision_dt)
    substeps = round(cadence / dt)
    if substeps < 1 or not math.isclose(cadence, substeps * dt, rel_tol=1e-6):
        raise ValueError("Environment cadence must be a positive multiple of the physics timestep")
    initial = jax.block_until_ready(env.initial())
    horizon = case["horizon"]
    # Match the nominal C preset's scratch exploration; PPO update settings are unused.
    normalization = (g.FROZEN_IDENTITY if case.get("frozen_identity") or environment == "core_connected"
                     else g.RUNNING_NORMALIZATION)
    config = g.PPOConfig(action_size=env.action_size, active_actions=env.action_size,
                         discount_dt=cadence, initial_std=.12, normalization=normalization)
    learner = jax.block_until_ready(g.init_learner(env.observation_size, seed=case["seed"], config=config))
    if case.get("normalize_first_batch", False):
        # Seed the stats as the training worker does for its first collect, but outside timing.
        learner = learner._replace(stats=jax.block_until_ready(g.update_stats(learner.stats, initial.obs)))
    report = dict(schema=SCHEMA, case=case, optimizer_updates=0, device=str(devices[0]),
                  jax_version=jax.__version__, mujoco_version=mujoco.__version__, model_sha256=cm.model_sha256,
                  observation_size=env.observation_size, action_size=env.action_size, initial_std=config.initial_std,
                  dt_s=dt, decision_dt_s=cadence, substeps=substeps, setup_s=time.monotonic() - started,
                  source_preparation_intervals=env.contracts.get("GPU_source_preparation_intervals"),
                  normalization=normalization)
    if environment != "nominal":
        from collections import Counter
        report["initial_case_counts"] = dict(Counter(env.curriculum_report["initial_lane_cases"]))
    if environment == "core_connected":
        from boulder_v1.c_live_skill import ArtifactProvenance, capture_live_endpoint, refresh_live_endpoint

        token = capture_live_endpoint(env.owner,initial.dynamics,initial.reference,initial.rate,
                                      provenance=ArtifactProvenance("live","benchmark admission"))
        refresh_live_endpoint(env.owner,token)  # Exclude first compilation.
        walls = []
        for _ in range(case["repeats"]):
            start = time.monotonic()
            refresh_live_endpoint(env.owner,token)
            walls.append(time.monotonic()-start)
        report["refresh_batch_wall_s"] = walls

    def collect(state, policy):
        return g.collect_rollout(env, state, policy, horizon, config)

    def collect_record(result, last):
        final, _, r = result
        return (r.duration, r.reset_mask, r.failure, r.operational_abort, final.operational_abort), (
            r.latent if last and case["feedback"] else None)

    collected, records, latent = _measure(jax, collect, (initial, learner), collect_record, case)
    reference = records[-1]
    _account(jax, jp, collected, records, reference, case, dt, substeps)
    del records
    report.update(collect_rollout=collected, feedback_replay=None, status=collected["status"])
    if not case["feedback"] or report["status"] != "ok":
        return report

    # For scratch with all actions active, the physical action is tanh(latent).
    # Reconstruct once, outside timing; scan consumes the tape on device.
    actions = jax.block_until_ready(jp.tanh(latent))
    del latent

    def replay(state, actions):
        def advance(current, action):
            after = env.step(current, action)
            return env.reset_done(after), (after.elapsed, after.done, after.failure, after.operational_abort)

        return jax.lax.scan(advance, state, actions)

    def replay_record(result, _last):
        final, records = result
        return (*records, final.operational_abort), None

    feedback, records, _ = _measure(jax, replay, (initial, actions), replay_record, case)
    _account(jax, jp, feedback, records, reference, case, dt, substeps)
    report.update(feedback_replay=feedback, status=feedback["status"])
    report["matched_activity"] = all(row["activity_matches_last_collect"]
                                     for phase in (collected, feedback) for row in phase["samples"])
    return report


def run_case(environment, nworld, *, gpu, shoe="toe-v1", horizon=16, repeats=3, warmups=1, seed=0,
             sample_interval_s=1., timeout_s=600, feedback=True, normalize_first_batch=False, frozen_identity=False,
             python=sys.executable):
    """Run one GPU case in an isolated subprocess and return its JSON-ready result."""
    case = dict(environment=environment, nworld=nworld, gpu=gpu, shoe=shoe, horizon=horizon, repeats=repeats,
                warmups=warmups, seed=seed, sample_interval_s=sample_interval_s, feedback=feedback)
    if normalize_first_batch:
        case["normalize_first_batch"] = True
    if frozen_identity:
        case["frozen_identity"] = True
    _validate(case, timeout_s)
    if gpu is None:
        raise ValueError("A physical GPU UUID is required to run")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and gpu.lower() not in {identifier.lower() for identifier in visible.split(",")}:
        raise ValueError("Selected GPU UUID is not in inherited CUDA_VISIBLE_DEVICES; use an allowed full UUID")
    env = os.environ | dict(CUDA_VISIBLE_DEVICES=gpu, JAX_PLATFORMS="cuda", JAX_DEFAULT_MATMUL_PRECISION="highest",
                            XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                            MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    command = [os.fspath(python), "-B", str(Path(__file__).resolve()), "--_worker", json.dumps(case)]
    with subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
        try:
            output, _ = proc.communicate(timeout=timeout_s)
        except BaseException as exc:
            # The session also owns any in-flight nvidia-smi probe.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            output, _ = proc.communicate()
            if isinstance(exc, subprocess.TimeoutExpired):
                return dict(case=case, status="timeout", timeout_s=timeout_s, log_tail=output[-2000:])
            raise
        if proc.returncode == 0:
            for line in reversed(output.splitlines()):
                if line.startswith(RESULT_PREFIX):
                    return json.loads(line.removeprefix(RESULT_PREFIX))
        return dict(case=case, status="worker_error", returncode=proc.returncode, log_tail=output[-2000:])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=(*ENVIRONMENTS, "both", "connected-pair"), default="both",
                        help="both runs only nominal and diverse (default); goal uses compact_anchor/baseline, mixed difficulty 2")
    parser.add_argument("--nominal-shoe", choices=SHOES, default="toe-v1",
                        help="nominal model shoe; default toe-v1 matches diverse")
    parser.add_argument("--worlds", type=int, nargs="+", default=[8], help="1-1024 worlds per case, up to 12 counts; check GPU headroom")
    parser.add_argument("--horizon", type=int, default=16, help="1-128 decisions per rollout")
    parser.add_argument("--repeats", type=int, default=3, help="1-20 timed rollouts per phase")
    parser.add_argument("--warmups", type=int, default=1, help="1-5 untimed synchronized rollouts per phase")
    parser.add_argument("--seed", type=int, default=0,
                        help="initial learner seed; also seeds goal and active_reference (nominal/diverse use constructor defaults)")
    parser.add_argument("--normalize-first-batch", action="store_true",
                        help="fit observation stats to the admitted initial batch before timing, as in the first training collect")
    parser.add_argument("--gpu", help="full physical NVIDIA GPU UUID; required except with --plan")
    parser.add_argument("--sample-interval-s", type=float, default=1., help="nvidia-smi period, 0 to disable")
    parser.add_argument("--timeout-s", type=float, default=600, help="per-case subprocess timeout, including setup")
    parser.add_argument("--python", default=sys.executable, help="worker Python executable")
    parser.add_argument("--no-feedback", action="store_true", help="time collect_rollout only")
    parser.add_argument("--keep-going", action="store_true", help="try remaining cases after a failure")
    parser.add_argument("--output", type=Path, help="write a new JSON report instead of stdout")
    parser.add_argument("--plan", action="store_true", help="print the plan to stdout without a GPU or subprocesses")
    parser.add_argument("--_worker", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._worker is not None:
        case = json.loads(args._worker)
        _validate(case, args.timeout_s)
        if not case["gpu"] or os.environ.get("CUDA_VISIBLE_DEVICES") != case["gpu"] or os.environ.get("JAX_PLATFORMS") != "cuda":
            parser.error("Internal worker must be launched by run_case")
        print(RESULT_PREFIX + json.dumps(_worker(case), allow_nan=False), flush=True)
        return 0
    if not 1 <= len(args.worlds) <= 12 or len(set(args.worlds)) != len(args.worlds):
        parser.error("choose 1-12 distinct world counts")
    envs = DEFAULT_ENVIRONMENTS if args.env == "both" else CONNECTED if args.env == "connected-pair" else (args.env,)
    cases = [dict(environment=env, nworld=n, gpu=args.gpu, shoe=args.nominal_shoe if env == "nominal" else "toe-v1",
                  horizon=args.horizon, repeats=args.repeats,
                  warmups=args.warmups, seed=args.seed, sample_interval_s=args.sample_interval_s,
                  feedback=not args.no_feedback) for n in args.worlds for env in envs]
    try:
        for case in cases:
            if args.env == "connected-pair":
                case["frozen_identity"] = True
            if args.normalize_first_batch:
                case["normalize_first_batch"] = True
            _validate(case, args.timeout_s)
        if not args.plan and args.gpu is None:
            raise ValueError("--gpu is required to run; use --plan to review without a GPU")
        if not args.plan and args.output and (args.output.exists() or not args.output.parent.is_dir()):
            raise ValueError("--output must be a new file in an existing directory")
    except ValueError as exc:
        parser.error(str(exc))

    report = dict(schema=SCHEMA, cases=cases, timeout_s=args.timeout_s, optimizer_updates=0)
    if args.plan:
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    rows = []
    for case in cases:
        try:
            rows.append(run_case(**case, timeout_s=args.timeout_s, python=args.python))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if rows[-1]["status"] != "ok" and not args.keep_going:
            break
    report.update(results=rows, complete=len(rows) == len(cases),
                  measurement_scope=dict(
                       input="Same admitted initial state and initial learner PRNG key on each collect repeat."
                             + (" Observation stats fit once to the admitted initial batch before timing."
                                if args.normalize_first_batch else ""),
                      feedback="Replays the last collect's sampled actions with env.step and reset_done; omits actor/critic, RNG and PPO buffers. Activity matching is not a trajectory equality check or an additive cost breakdown.",
                      physics="Active lane-ticks from per-lane transition duration; excludes setup/reset forward solves and work on frozen lanes.",
                      gpu="Device-wide nvidia-smi samples, not process memory or true peaks. Summaries use query midpoints in timed calls; hardware utilization has its own trailing window. Short calls may have no samples. Both phases share the worker's allocator.",
                      cpu="Worker-process user/system CPU over the measurement window, excluding the nvidia-smi child; RSS is the process lifetime high-water mark."))
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output is None:
        print(text)
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    return int(any(row["status"] != "ok" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
