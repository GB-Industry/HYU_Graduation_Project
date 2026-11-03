#!/usr/bin/env python3
"""BC-only follow-up dispatcher; no native collection, PPO dispatch or retries.

Parent preflight is JSON/NumPy only and precedes admission. Real Torch imports,
finite-gradient checks and checkpoint roundtrip belong exclusively to the future
supervised worker. The real actor path has not been executed by guarded tests.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
sys.dont_write_bytecode = True
from scripts import followup_budget as account

RUNTIME = ROOT.with_name("boulder_prototype-stage6") / ".venv/bin/python"
PROTOCOL = ROOT / "configs/macro2_experiment_protocol.json"
PROTOCOL_SHA256 = "9fdd47fe89c59da43a58c4c816ab4a051e2a1b03eb8c88db72984de863781029"
MAX_UPDATES = 12000


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    operation = result.add_mutually_exclusive_group(required=True)
    operation.add_argument("--status", action="store_true")
    operation.add_argument("--dataset", nargs="+", type=Path)
    operation.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    result.add_argument("--gate", type=Path)
    result.add_argument("--updates", type=int)
    result.add_argument("--seed", type=int, choices=(101, 202, 303))
    result.add_argument("--runtime-cap-s", type=int, choices=(1800, 10800), default=1800,
                        help="Default 1800; 10800 must be explicitly requested within the same account")
    return result


def runtime_identity():
    if Path(sys.executable).absolute() != RUNTIME or Path(sys.prefix).absolute() != RUNTIME.parents[1]:
        raise ValueError("Use the canonical read-only Stage6 Python: " + str(RUNTIME))


def source_identity():
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True):
        raise ValueError("Training requires clean committed sources; review/commit before dispatch")
    producer = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return producer, account.base.sources()


def split_manifest():
    """All protocol cases, grouped by physical values rather than profile labels."""
    from boulder_v1.motor_followup_learning import _physical_group
    from boulder_v1.motor_skill import CAPABILITY_FIELDS
    from boulder_v1.schema import ClimberProfile
    raw = PROTOCOL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Experiment protocol identity changed")
    protocol = json.loads(raw)
    manifest = dict(profiles={}, worlds={})
    base = ClimberProfile("baseline")
    for kind, bank in (("profiles", "profile_scales_relative_to_ClimberProfile_defaults"),
                       ("worlds", "worlds_fixed_independently_of_profile")):
        for name, values in protocol[bank].items():
            if name.startswith("known_") and protocol.get("known_regression_training_allowed_not_blind_heldout") is True:
                split = "known"
            elif name.startswith(("train_", "validation_", "test_")):
                split = name.split("_", 1)[0]
            else:
                raise ValueError("Undeclared physical split: " + name)
            if kind == "profiles":
                if not set(values) <= set(CAPABILITY_FIELDS):
                    raise ValueError("Profile scales must name physical capability fields")
                physical = asdict(replace(base, name=name, **{k: getattr(base, k) * v for k, v in values.items()}))
            else:
                physical = values
            _physical_group(physical, kind)
            manifest[kind][name] = dict(split=split, physical=physical)
    return manifest


def binding(directory, manifest):
    """Fresh follow-up evidence only. Never rewrite/backfill a teacher receipt."""
    from boulder_v1.motor_followup_learning import REQUIRED_FILES, _read_bundle
    directory = Path(directory).absolute()
    if directory != directory.resolve() or directory.parent != account.RUNS:
        raise ValueError("Use a canonical fresh follow-up episode directory")
    names = set(REQUIRED_FILES)
    names.update(n for n in ("model.xml", "record.json", "trajectory.npz") if (directory / n).exists())
    files = {name: account.base.sha(directory / name) for name in sorted(names)}
    _, payload = _read_bundle(directory, files)
    request = json.loads(payload["request.json"])
    if request.get("authorization_sha256") != account.base.sha(account.AUTH) or request.get("pool") not in ("diagnostic", "training"):
        raise ValueError("Require fresh follow-up authority and non-evaluation source data")
    config = request["config"]
    case = dict(profile=config["profile"], world=config["world"], seed=config["seed"],
        profile_physical=manifest["profiles"][config["profile"]]["physical"],
        world_physical=manifest["worlds"][config["world"]]["physical"])
    return dict(directory=str(directory), files=files, physical_traincase=case)


def resources(config):
    if (config.get("algorithm") != "bc" or config.get("pool") != "training"
            or type(config.get("updates")) is not int or not 1 <= config["updates"] <= MAX_UPDATES
            or type(config.get("seed")) is not int or config["seed"] not in (101, 202, 303)
            or type(config.get("runtime_cap_s")) is not int or config["runtime_cap_s"] not in (1800, 10800)):
        raise ValueError("Require BC, training pool, 1..12000 updates, a declared seed and bounded runtime")
    quota = dict.fromkeys(account.COUNTERS, 0)
    quota["optimizer_updates"] = config["updates"]
    return quota, config["runtime_cap_s"], 0


def verify_bindings(config):
    for directory in config["dataset"]:
        expected = dict(directory=directory, files=config["dataset_files"][directory],
                        physical_traincase=config["physical_traincases"][directory])
        if binding(directory, config["split_manifest"]) != expected:
            raise ValueError("Pinned dataset bytes/traincase changed")
    gate = config["whole_route_gate"]
    if binding(gate["directory"], config["split_manifest"]) != gate:
        raise ValueError("Pinned gate bytes/traincase changed")


def preflight(config, *, check_resources=True):
    """Read-only schema/causality/decoder checks; no admission or model creation."""
    import numpy as np
    from boulder_v1 import motor_followup_learning as learning
    if check_resources:
        resources(config)
    if config.get("protocol_sha256") != PROTOCOL_SHA256 or config["split_manifest"] != split_manifest():
        raise ValueError("Physical split manifest differs from the unchanged protocol")
    if config.get("decoder") != learning.DECODER:
        raise ValueError("Decoder metadata changed")
    verify_bindings(config)
    gate = config["whole_route_gate"]
    learning.validate_fit_cases([gate["physical_traincase"]], config["split_manifest"])
    qualified = learning._episode(gate["directory"], gate["files"], gate["physical_traincase"], teacher=False)
    data = learning.load_dataset(config)
    if qualified["action_abi"] != data["action_abi"]:
        raise ValueError("Gate/dataset action ABI mismatch")
    arrays, mask = data["arrays"], data["imitation"]
    effects = (arrays["issued_q_ref"][:, data["action_abi"]["qpos_indices"]]
               - arrays["guide_anchor"] - arrays["profile_offset"])
    full = learning.full_window_mask(arrays["elapsed_s"])
    return dict(episodes=len(data["provenance"]), transitions=len(mask), full_windows=int(full.sum()),
        partial_windows=int((~full).sum()), imitation_rows=int(mask.sum()),
        ignored_source_or_ramp_rows=int((data["authority"] < 1.).sum()), source_prep_learning_claim=False,
        max_abs_effect_rad=float(np.abs(effects[mask]).max()),
        max_abs_label=float(np.abs(effects[mask] / learning.DECODER["offset_rad"]).max()),
        physical_policy_qualification=False)


def input_manifest(config):
    return {k: v for k, v in config.items() if k != "input_manifest_sha256"}


def manifest_sha(value):
    # Exactly account.base.write's exclusive JSON byte representation.
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def dataset_inputs(dataset, gate):
    manifest = split_manifest()
    episodes = [binding(p, manifest) for p in dataset]
    return dict(split_manifest=manifest, dataset=[e["directory"] for e in episodes],
        dataset_files={e["directory"]: e["files"] for e in episodes},
        physical_traincases={e["directory"]: e["physical_traincase"] for e in episodes},
        whole_route_gate=binding(gate, manifest))


def configuration(args):
    from boulder_v1.motor_followup_learning import DECODER
    config = dict(algorithm="bc", pool="training", updates=args.updates, seed=args.seed,
                  runtime_cap_s=args.runtime_cap_s, protocol_sha256=PROTOCOL_SHA256, decoder=DECODER.copy())
    resources(config)
    if not args.dataset or args.gate is None:
        raise ValueError("BC requires --dataset, --gate, --updates and --seed")
    config.update(dataset_inputs(args.dataset, args.gate))
    config["preflight"] = preflight(config)
    config["input_manifest_sha256"] = manifest_sha(input_manifest(config))
    return config


def snapshot(job):
    return dict(producer_git=job["producer_git"], sources=job["sources"],
                input_manifest_sha256=job["config"]["input_manifest_sha256"])


def verify_inputs(job):
    from boulder_v1.motor_followup_learning import DECODER
    config, directory = job["config"], Path(job["output"])
    if account.base.sources() != job["sources"]:
        raise ValueError("Frozen source inventory changed")
    if json.loads((directory / "source_snapshot.json").read_text()) != snapshot(job):
        raise ValueError("Source snapshot differs from reservation")
    expected = input_manifest(config)
    if (manifest_sha(expected) != config["input_manifest_sha256"]
            or account.base.sha(directory / "input_manifest.json") != config["input_manifest_sha256"]
            or json.loads((directory / "input_manifest.json").read_text()) != expected):
        raise ValueError("Hashed input manifest changed")
    if config["decoder"] != DECODER or config["protocol_sha256"] != PROTOCOL_SHA256 or config["split_manifest"] != split_manifest():
        raise ValueError("Protocol/decoder/physical partitions changed")
    verify_bindings(config)


def run_training(job, budget):
    from boulder_v1.motor_followup_learning import train_bc
    return train_bc(job, budget)


def worker(request):
    runtime_identity()
    started, cpu_started = time.perf_counter(), time.process_time()
    request = Path(request).absolute()
    if request.name != "request.json" or request != request.resolve() or request.parent.parent != account.RUNS:
        raise ValueError("Require the canonical supervised training request")
    job = json.loads(request.read_text())
    supervisor = account.Supervisor()
    budget = account.WorkerBudget(job, supervisor)  # Installs I/O/CPU limits BEFORE application imports.
    result, failure = None, None
    try:
        quota, cap, envs = resources(job["config"])
        if (job.get("kind") != "training" or job.get("pool") != "training" or job.get("output") != str(request.parent)
                or job.get("quota") != quota or job.get("runtime_cap_s") != cap or job.get("envs") != envs):
            raise ValueError("Training request differs from its offline resource envelope")
        verify_inputs(job)
        # Even an accidental mj_step is denied: this reservation has zero starts.
        with budget.native_guard():
            result = run_training(job, budget)
        account.valid_counts(budget.actual, job["quota"])
        if (result.get("complete") is not True or result.get("training") is not True
                or result.get("physical_success") is not False or result.get("native_qualified") is not False
                or result.get("phys_success") is not False
                or result.get("native_steps") != 0 or budget.actual != quota
                or result.get("optimizer_updates") != budget.actual["optimizer_updates"]
                or result.get("checkpoint") != str(request.parent / "policy.pt")
                or account.base.sha(request.parent / "policy.pt") != result.get("policy_sha256")):
            raise ValueError("Training result/actual optimizer calls/checkpoint mismatch")
        verify_inputs(job)
        result.update(producer_git=job["producer_git"], sources_unchanged=True,
                      input_manifest_sha256=job["config"]["input_manifest_sha256"])
        json.dumps(result, allow_nan=False)
    except BaseException as exc:
        failure = dict(complete=False, training=True, physical_success=False, phys_success=False, native_qualified=False,
                       error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    try:
        budget.finish()
    except BaseException as exc:
        failure = dict(complete=False, training=True, physical_success=False, phys_success=False, native_qualified=False,
                       error=f"Counter finalization failed: {type(exc).__name__}: {exc}", prior_failure=failure, actual_complete=False)
    payload = failure if failure is not None else result
    payload.update(actual_resources=dict(budget.actual), optimizer_updates=budget.actual["optimizer_updates"],
        worker_elapsed_wall_s=time.perf_counter() - started, worker_process_cpu_s=time.process_time() - cpu_started,
        runtime_scope="Worker entry to final receipt; supervisor separately charges process start through cleanup")
    account.base.write(request.parent / ("failure.json" if failure is not None else "result.json"), payload)
    return 0 if failure is None else 1


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    runtime_identity()
    if args.status or args.worker:
        if args.gate is not None or args.updates is not None or args.seed is not None or args.runtime_cap_s != 1800:
            command.error("Status/worker modes do not accept training overrides")
        if args.worker:
            return worker(args.worker)
        print(json.dumps(account.Supervisor().status(), indent=2))
        return 0
    try:
        # NumPy preflight happens in the launcher, before execute() sets these.
        os.environ.update(account.THREAD_ENV)
        if "torch" in sys.modules:
            raise ValueError("The launcher must not preimport Torch")
        config = configuration(args)  # Pure validation BEFORE admission; no Torch.
        quota, cap, envs = resources(config)
        if len(os.listdir("/proc/self/task")) != 1:
            raise ValueError("Preflight requires a dedicated single-thread launcher before admission")
        producer, sources = source_identity()
        if len(json.dumps(dict(config=config, sources=sources))) > account.RECEIPT_HEADROOM // 4 - 8192:
            raise ValueError("Pinned request exceeds safe receipt headroom")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        command.error(str(exc))
    supervisor = account.Supervisor()
    job = supervisor.reserve("training", config, quota, cap, pool="training", envs=envs,
                             frozen_sources=sources, producer=producer)
    try:
        account.base.write(Path(job["output"]) / "source_snapshot.json", snapshot(job))
        account.base.write(Path(job["output"]) / "input_manifest.json", input_manifest(job["config"]))
        if source_identity() != (producer, sources):
            raise ValueError("Source/HEAD changed between admission and launch")
        verify_inputs(job)
    except BaseException:
        supervisor.cancel(job["id"])
        raise
    result = supervisor.execute(job, [str(RUNTIME), "-B", str(Path(__file__).resolve()),
        "--worker", str(Path(job["output"]) / "request.json")])
    print(json.dumps({k: result[k] for k in ("id", "state", "charged_runtime_s", "output", "details")}, indent=2))
    return 0 if result["state"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
