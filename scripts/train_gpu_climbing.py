#!/usr/bin/env python3
"""Supervised scratch PPO, gated by an explicit trusted-local user grant.

Never rents instances, uploads files, or stops provider rental/storage billing.
No external training is authorized merely by shipping this executable pipeline.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import gpu_budget as gpu

SCRIPT = Path(__file__).resolve()


def authorization_preflight(document, *, now=None, check_expiry=True):
    d = document
    synthetic = d.get("unit_test_only", False) if isinstance(d, dict) else False
    if (not isinstance(d, dict) or d.get("schema") != "boulder_gpu_external_training_v1"
            or d.get("kind") not in ("large_local", "paid_gpu") or type(synthetic) is not bool
            or not isinstance(d.get("grant_id"), str) or not d["grant_id"]
            or not isinstance(d.get("approval"), dict)
            or d["approval"].get("by") != ("unit_test" if synthetic else "user")
            or d["approval"].get("approved") is not True
            or d.get("currency") != "USD"):
        raise ValueError("Require a new explicit user-approved external training grant")
    models = d.get("allowed_gpu_models")
    if (not isinstance(models, list) or not models or any(not isinstance(m, str) or not m for m in models)
            or d.get("selected_gpu_model") not in models):
        raise ValueError("Selected GPU must be explicitly included in the grant")
    for key in ("max_runtime_s", "per_job_runtime_s", "hourly_price_usd", "max_total_cost_usd", "storage_cost_ceiling_usd"):
        if type(d.get(key)) not in (int, float) or not math.isfinite(d[key]) or d[key] < 0:
            raise ValueError("Invalid resource/financial ceiling: " + key)
    if not 6 <= d["per_job_runtime_s"] <= d["max_runtime_s"]:
        raise ValueError("Require runtime caps including five seconds of cleanup")
    worst = d["hourly_price_usd"] * d["max_runtime_s"] / 3600 + d["storage_cost_ceiling_usd"]
    if worst > d["max_total_cost_usd"]:
        raise ValueError("Worst-case active compute plus storage exceeds the financial ceiling")
    if d["kind"] == "paid_gpu":
        if (d.get("provider") != "vast.ai" or d.get("cloud_authorized") is not True
                or d["hourly_price_usd"] <= 0 or d["max_total_cost_usd"] <= 0):
            raise ValueError("Paid execution requires explicit Vast/cloud approval and financial ceilings")
    elif (d.get("provider") != "local" or d.get("cloud_authorized") is not False
            or any(d[k] != 0 for k in ("hourly_price_usd", "max_total_cost_usd", "storage_cost_ceiling_usd"))):
        raise ValueError("A large-local grant cannot authorize cloud spending")
    for key in ("gpu_vram_bytes", "gpu_capacity_reserve_bytes", "aggregate_cpu_tree_rss_bytes"):
        if type(d.get(key)) is not int or d[key] <= 0:
            raise ValueError("Require explicit positive resource caps: " + key)
    if d["gpu_capacity_reserve_bytes"] < 1024**3:
        raise ValueError("Require at least 1 GiB GPU free")
    for key in ("account", "worktree", "python"):
        p = Path(d.get(key, ""))
        if not p.is_absolute() or p != Path(os.path.abspath(p)) or (key != "python" and p != p.resolve()):
            raise ValueError("Require canonical absolute grant paths: " + key)
    account, worktree = Path(d["account"]), Path(d["worktree"])
    if account == worktree or any(account.is_relative_to(worktree / name) for name in
            ("src", "scripts", "configs", "tests", ".venv", "outputs/macro2", "outputs/macro2-active-v2",
             "outputs/macro2-followup-v1", "outputs/macro2-video-export-v1", "outputs/macro2-gpu-v1")):
        raise ValueError("Require a separate account, never an old grant or source directory")
    if not isinstance(d.get("sources"), dict) or not d["sources"]:
        raise ValueError("Require the complete source inventory")
    for digest in [d.get("requirements_sha256"), *d["sources"].values()]:
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Require explicit source/requirements SHA256 hashes")
    c = d.get("job_config", {})
    if (not isinstance(c, dict) or set(c) != {"gpu_model", "backend", "profile", "task", "mode", "seed", "nworld", "decimation",
             "updates", "updates_per_job", "horizon", "epochs", "minibatches", "checkpoint_every", "learning_rate", "max_kl", "collision_mode"}
            or c["gpu_model"] != d["selected_gpu_model"] or c["backend"] != "mjx-warp"
            or c["profile"] not in gpu.PROFILES or c["task"] not in ("stance", "transfer", "route")
             or c["mode"] != "scratch" or c["collision_mode"]!="analytic_box"):
        raise ValueError("Require an exact scratch job config; validated BC/residual remain library-only")
    for key in ("seed", "nworld", "decimation", "updates", "updates_per_job", "horizon", "epochs", "minibatches", "checkpoint_every"):
        if type(c[key]) is not int or not (0 if key == "seed" else 1) <= c[key] <= 2**31 - 1:
            raise ValueError("Invalid integer training knob: " + key)
    if (c["nworld"] > 4096 or c["decimation"] > 10 or c["updates_per_job"] > c["updates"]
            or c["nworld"] * c["horizon"] % c["minibatches"]
            or max(c["updates"] * c["nworld"] * c["horizon"], c["updates"] * c["epochs"] * c["minibatches"]) > 2**31 - 1):
        raise ValueError("Training batch/decimation/counter envelope invalid")
    if any(type(c[k]) not in (int, float) or not math.isfinite(c[k]) or c[k] <= 0 for k in ("learning_rate", "max_kl")):
        raise ValueError("Invalid learner learning-rate/KL settings")
    try:
        expires = datetime.fromisoformat(d["expires_at_utc"].replace("Z", "+00:00"))
        if expires.utcoffset() is None or (check_expiry and expires <= (now or datetime.now(timezone.utc))):
            raise ValueError("Expired or timezone-free external grant")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Require an explicit grant expiry") from exc
    return dict(envelope_valid=True, dispatch_authorized=not synthetic, cryptographically_verified=False,
        warning="Trusted-local operator approval, not cryptographic verification; provider billing remains external")


class TrainingSupervisor(gpu.Supervisor):
    def __init__(self, authorization, directory=None):
        self.authorization = Path(authorization).absolute()
        self.grant = d = json.loads(self.authorization.read_text())
        authorization_preflight(d, check_expiry=False)  # Expired guardians must still be able to clean up.
        self.directory = Path(d["account"] if directory is None else directory).absolute()
        if (self.authorization != self.authorization.resolve() or str(self.directory) != d["account"]
                or d["worktree"] != str(ROOT) or self.directory != self.directory.resolve()):
            raise ValueError("Grant binds exactly one canonical worktree/account/authorization")
        if d.get("unit_test_only") and not all(p.is_relative_to("/tmp/opencode") for p in (self.directory, self.authorization)):
            raise ValueError("Synthetic grants must stay under /tmp/opencode")
        if self.directory.exists() and not (self.directory / "ledger.sqlite3").is_file() and any(self.directory.iterdir()):
            raise ValueError("Nonempty account has no ledger; never reset exposure or adopt unrelated artifacts")
        self.rules = d | dict(authorization_id="boulder-gpu-training:" + d["grant_id"],
            aggregate_runtime_s=d["max_runtime_s"], max_workers=1, max_application_processes=2,
            old_account_sha256=d.get("old_account_sha256", {}))

    def verify_old_accounts(self):
        authorization_preflight(self.grant)
        if self.grant["sources"] != gpu.base.sources() or self.grant["requirements_sha256"] != gpu.base.sha(ROOT / "requirements-gpu.lock"):
            raise RuntimeError("Grant source/requirements hashes changed")
        super().verify_old_accounts()  # Optional read-only inventory; no old host paths are required in a container.

    def validate_config(self, config):
        if {k: v for k, v in config.items() if k != "resume"} != self.grant["job_config"]:
            raise ValueError("Training config differs from the user-approved grant")
        return config

    def reserve(self, runtime_cap_s=None):
        self.verify_old_accounts()
        if not self.rules.get("unit_test_only") and Path(sys.executable).absolute() != Path(self.grant["python"]):
            raise ValueError("Use the grant-bound Python runtime")
        with self.db() as db:
            status = self._status(db)
            if status["halt_reason"] or any(j["state"] not in gpu.base.FINAL or j["state"] == "uncertain" for j in status["jobs"]):
                raise RuntimeError("Account halted, unknown, or already owns an application worker")
            c, resume, completed = dict(self.grant["job_config"]), None, 0
            candidates = [(name, j) for j in status["jobs"] for name, digest in j.get("details", {}).get("files", {}).items()
                if name.startswith("checkpoint-") and name.endswith("/manifest.json") and isinstance(digest, str)]
            if candidates:
                name, producer = max(candidates, key=lambda pair: pair[0])
                path = Path(producer["output"]) / name
                if (gpu.base.sha(path) != producer["details"]["files"][name]
                        or gpu.base.sha(path.parent / "state.npz") != producer["details"]["files"].get(name.replace("manifest.json", "state.npz"))):
                    raise RuntimeError("Sealed resume checkpoint changed")
                completed = json.loads(path.read_text())["curriculum"]["completed_rollouts"]
                resume = dict(path=str(path.parent), manifest_sha256=gpu.base.sha(path))
            spent = sum(j.get("actual_resources", gpu.ZERO if j["state"] == "cancelled" and not j.get("pid") else j["quota"])["optimizer_updates"]
                for j in status["jobs"])
            if spent and resume is None:
                raise RuntimeError("Optimizer work has no sealed checkpoint; cannot silently restart")
            remaining = c["updates"] - completed
            calls = min(c["updates_per_job"], remaining) * c["epochs"] * c["minibatches"]
            if remaining <= 0 or calls > c["updates"] * c["epochs"] * c["minibatches"] - spent:
                raise RuntimeError("Authorized training target/optimizer budget exhausted; no rollback or reset")
            cap = min(self.rules["per_job_runtime_s"], status["remaining_unreserved_runtime_s"],
                datetime.fromisoformat(self.grant["expires_at_utc"].replace("Z", "+00:00")).timestamp() - time.time())
            if runtime_cap_s is not None:
                if type(runtime_cap_s) not in (int, float) or not math.isfinite(runtime_cap_s) or runtime_cap_s > cap:
                    raise ValueError("Runtime exceeds remaining grant/reservation/expiry")
                cap = runtime_cap_s
            if cap < 6:
                raise RuntimeError("Insufficient cumulative runtime including cleanup reserve")
            identity = uuid.uuid4().hex
            job = dict(id=identity, state="reserved", kind="training", config=c | dict(resume=resume),
                quota=gpu.ZERO | {"optimizer_updates": calls}, runtime_cap_s=float(cap), sources=self.grant["sources"],
                fingerprint=identity, producer_git=None, output=str(self.directory / identity),
                authorization_sha256=gpu.base.sha(self.authorization), charged_runtime_s=0., boot_id=gpu.base.boot(), reserved_at_utc=time.time())
            db.execute("INSERT INTO jobs VALUES(?,?)", (identity, json.dumps(job)))
        try:
            Path(job["output"]).mkdir(exist_ok=False)
            gpu.base.write(Path(job["output"]) / "request.json", job)
        except BaseException:
            self.cancel(identity)
            raise
        return job

    def watcher_command(self, identity):
        return [self.grant["python"], "-B", str(SCRIPT), "--watch", identity,
            "--authorization", str(self.authorization), "--output", str(self.directory)]

    def worker_command(self, job):
        return [self.grant["python"], "-B", str(SCRIPT), "--worker", str(Path(job["output"]) / "request.json"),
            "--authorization", str(self.authorization)]

    def execute(self, job, command):
        gpu.base.WorkerBudget.verify_request(job, self.get(job["id"]))
        self.verify_old_accounts()
        if not self.rules.get("unit_test_only"):
            if Path(sys.executable).absolute() != Path(self.grant["python"]) or command != self.worker_command(job):
                raise ValueError("Only the grant-bound Python and exact training worker command are allowed")
            if any(n.split(".")[0] in ("mujoco", "jax", "warp", "torch") for n in sys.modules):
                raise RuntimeError("Training launcher must be a fresh backend-free process")
        return gpu.base.Supervisor.execute(self, job, command)

    def close(self, identity, state, *, verified_end=False, details=None):
        job, details = self.get(identity), dict(details or {})
        if job["state"] not in gpu.base.FINAL | {"reserved"} and not self.rules.get("unit_test_only"):
            actual = job.get("actual_resources", {})
            if set(actual) != set(gpu.ZERO) or any(type(v) is not int or not 0 <= v <= job["quota"][k] for k, v in actual.items()):
                details.update(hard_limit=True, reason="Unknown optimizer exposure; full reservation spent, no retry")
        return super().close(identity, state, verified_end=verified_end, details=details)

    def usage(self, job):
        import psutil
        if self.rules["aggregate_cpu_tree_rss_bytes"] > psutil.virtual_memory().total:
            raise RuntimeError("Granted RSS cap exceeds actual host capacity")
        return super().usage(job)

    def graphics(self, job):
        used, total, free, peak = super().graphics(job)
        if self.rules["gpu_vram_bytes"] + self.rules["gpu_capacity_reserve_bytes"] > total:
            raise RuntimeError("Granted VRAM cap/reserve exceeds actual device capacity")
        if not getattr(self, "gpu_identity_verified", False):
            executable = gpu.shutil.which("nvidia-smi")
            if executable is None:
                raise RuntimeError("GPU identity monitor unavailable")
            env = dict(os.environ); env.pop("MACRO2_ACTIVE_JOB_TOKEN", None)
            with subprocess.Popen([executable, "--query-gpu=name", "--format=csv,noheader"],
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as query:
                try:
                    deadline = time.monotonic() + 2.
                    self._monitor_query = (query, gpu.base.process_start(query.pid), deadline, Path(executable).resolve())
                    while True:
                        peak = max(peak, self.usage(job))
                        try:
                            output, _ = query.communicate(timeout=.03)
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= deadline:
                                raise RuntimeError("GPU identity query timeout")
                    if query.returncode or output.strip().splitlines() != [self.grant["selected_gpu_model"]]:
                        raise RuntimeError("Require exactly one GPU with the exact user-approved model name")
                    self.gpu_identity_verified = True
                finally:
                    self._monitor_query = None
                    if query.poll() is None:
                        query.kill(); query.wait(timeout=1.)
        return used, total, free, peak


def run_training(supervisor, job, budget):
    """Only the proven worker calls this; imports and physics start below this fence."""
    if supervisor.rules.get("unit_test_only"):
        raise RuntimeError("Synthetic grants cannot initialize a physical training environment")
    os.environ.update(JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false", MUJOCO_GL="egl",
        WARP_CACHE_PATH=str(supervisor.directory / "warp-cache"), JAX_COMPILATION_CACHE_DIR=str(supervisor.directory / "jax-cache"))
    import jax
    from boulder_v1.gpu_env import GpuClimbingEnv
    from boulder_v1 import gpu_learning as learning
    c, output = job["config"], Path(job["output"])
    env = GpuClimbingEnv(**{k: c[k] for k in ("nworld", "profile", "task", "backend", "decimation", "collision_mode")})
    contracts = dict(model_abi={k: env.identity[k] for k in ("model_xml_sha256", "nq", "nv", "nu")},
        observation=dict(id=env.contracts["abi"] + ":observation", size=env.observation_size),
        action=dict(id=env.contracts["abi"] + ":action", size=26), profile=c["profile"],
        environment=env.contracts | dict(task=c["task"], backend=c["backend"], decision_dt=env.decision_dt),
        grant_id=supervisor.grant["grant_id"], job_config=supervisor.grant["job_config"],
        requirements_sha256=supervisor.grant["requirements_sha256"])
    config = learning.PPOConfig(**{k: c[k] for k in ("mode", "epochs", "minibatches", "learning_rate", "max_kl")})
    learner = learning.init_learner(env.observation_size, seed=c["seed"], config=config)
    if c["resume"]:
        path = Path(c["resume"]["path"])
        if gpu.base.sha(path / "manifest.json") != c["resume"]["manifest_sha256"]:
            raise RuntimeError("Resume manifest changed after reservation")
        learner, restored_config, _ = learning.load_checkpoint(path, expected_contracts=contracts)
        if restored_config != config:
            raise ValueError("Resumed learner settings differ from grant")
    state = env.reset()  # A newly admitted episode, never a claimed dynamics restart.
    kernels=learning.training_kernels(env,c["horizon"],config)
    end = min(c["updates"], int(learner.rollouts) + c["updates_per_job"])
    with (output / "metrics.jsonl").open("x", encoding="ascii") as log:
        while int(learner.rollouts) < end:
            state, learner, metrics = learning.train(env, state, learner=learner, config=config, budget=budget,
                updates=min(c["checkpoint_every"], end - int(learner.rollouts)), horizon=c["horizon"],kernels=kernels)
            metrics = jax.tree.map(lambda x: x.tolist() if hasattr(x, "tolist") else x, jax.device_get(metrics))
            log.write(json.dumps(metrics | dict(completed_rollouts=int(learner.rollouts)), allow_nan=False) + "\n")
            log.flush(); os.fsync(log.fileno())
            if not metrics["proposals_finite"]:
                raise RuntimeError("Nonfinite training proposal; do not continue")
            status = supervisor.status()
            active = status["completed_runtime_s"] + status["running_runtime_s"]
            learning.save_checkpoint(output / f"checkpoint-{int(learner.rollouts):010d}", learner, config=config, contracts=contracts,
                curriculum=dict(stage=c["task"], completed_rollouts=int(learner.rollouts)),
                external_cost_totals=dict(active_runtime_s_at_snapshot=active,
                    active_compute_estimate_usd_at_snapshot=active * supervisor.grant["hourly_price_usd"] / 3600))
    return dict(complete=True, training_target_complete=int(learner.rollouts) == c["updates"],
        completed_rollouts=int(learner.rollouts), physical_qualification=False)


def worker(request, authorization):
    supervisor, budget = TrainingSupervisor(authorization), None
    job = json.loads(Path(request).read_text())
    if Path(request) != supervisor.directory / job["id"] / "request.json":
        raise ValueError("Noncanonical training request")
    try:
        budget = gpu.prove_worker(job, supervisor)
        result = run_training(supervisor, job, budget)
        gpu.base.write(Path(job["output"]) / "result.json", result | dict(actual_resources=budget.actual))
        return 0
    except BaseException as exc:
        if gpu.resource_failure(exc): supervisor.record_resource_failure(job["id"],exc)
        gpu.base.write(Path(job["output"]) / "failure.json", dict(error=f"{type(exc).__name__}: {exc}"))
        return 1
    finally:
        with supervisor.db() as db:
            live = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (job["id"],)).fetchone()[0])
            supervisor._put(db, live | dict(actual_resources=gpu.ZERO.copy() if budget is None else budget.actual))


def proposal():
    return dict(status="proposal_only_not_a_grant", dispatch_authorized=False,
        curriculum=json.loads((ROOT / "configs/macro2_gpu_curriculum.json").read_text()),
        worktree=str(ROOT), python=str(Path(sys.executable).absolute()), sources=gpu.base.sources(),
        requirements_sha256=gpu.base.sha(ROOT / "requirements-gpu.lock"),
        warning="An explicit new user-approved grant is required; no crypto claim and no provider billing control")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--proposal", action="store_true")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--output", type=Path)
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--watch", help=argparse.SUPPRESS)
    modes.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--runtime-cap-s", type=float)
    knobs = ("task", "seed", "mode", "updates", "updates_per_job", "horizon", "epochs", "minibatches", "nworld", "decimation", "checkpoint_every")
    for name in knobs:
        parser.add_argument("--" + name.replace("_", "-"), type=str if name in ("task", "mode") else int)
    args = parser.parse_args(argv)
    if args.proposal or not args.authorization:
        if args.output or args.worker or args.watch or args.status or args.runtime_cap_s is not None or any(getattr(args, k) is not None for k in knobs):
            parser.error("Explicit --authorization is required for execution/status")
        print(json.dumps(proposal(), indent=2, allow_nan=False))
        return 0
    supervisor = TrainingSupervisor(args.authorization, args.output)
    if args.watch:
        supervisor.watch(args.watch)
        return 0
    if args.worker:
        return worker(args.worker, args.authorization)
    if args.status:
        print(json.dumps(supervisor.status(), indent=2, allow_nan=False))
        return 0
    if supervisor.rules.get("unit_test_only"):
        parser.error("Synthetic grants cannot dispatch the training worker")
    for key, value in vars(args).items():
        if key in supervisor.grant["job_config"] and value is not None and value != supervisor.grant["job_config"][key]:
            parser.error("CLI config differs from the approved grant: " + key)
    print(authorization_preflight(supervisor.grant)["warning"], file=sys.stderr)
    job = supervisor.reserve(args.runtime_cap_s)
    try:
        result = supervisor.execute(job, supervisor.worker_command(job))
    except BaseException:
        if supervisor.get(job["id"])["state"] == "reserved":
            supervisor.cancel(job["id"])
        raise
    print(json.dumps({k: result[k] for k in ("id", "state", "output", "charged_runtime_s", "details")}, indent=2, allow_nan=False))
    return 0 if result["state"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
