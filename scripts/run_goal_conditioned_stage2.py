#!/usr/bin/env python3
"""Backend-free serial runner for the independent goal-conditioned Stage2 account.

Only a complete sealed training success can supply the next resume checkpoint.
No retry, account recovery, authorization generation or historical execution.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sealed(job, name):
    output = Path(job["output"])
    path = output / name
    if (not output.is_absolute() or path != path.resolve() or not path.is_relative_to(output)
            or ".." in Path(name).parts):
        raise RuntimeError("Noncanonical sealed artifact; no continuation")
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or job.get("details", {}).get("files", {}).get(name) != _sha(path)):
        raise RuntimeError("Artifact is not sealed: " + name)
    return path


def run(config, *, jobs=2, runtime_cap_s=7200, supervisor=None):
    if type(jobs) is not int or not 1 <= jobs <= 100:
        raise ValueError("jobs must be an integer in 1..100")
    if type(runtime_cap_s) not in (int, float) or not math.isfinite(runtime_cap_s) or runtime_cap_s < 6:
        raise ValueError("runtime cap must be finite and at least 6 cleanup-inclusive seconds")
    if supervisor is None:
        from scripts.goal_conditioned_stage2_campaign import Supervisor
        supervisor = Supervisor()
    request = supervisor.validate_config(config)
    directory = Path(supervisor.directory)
    if not directory.is_absolute() or directory != directory.resolve():
        raise RuntimeError("Require a canonical account directory")
    summaries = []
    for index in range(jobs):
        try:
            directory.lstat()
        except FileNotFoundError:
            # status() must not initialize a virgin account, nor hide a lost one.
            if index or getattr(supervisor, "_directory_identity", None) is not None:
                raise RuntimeError("Account disappeared; no continuation")
            remaining = supervisor.rules["aggregate_runtime_s"]
        else:
            status = supervisor.status()
            if (status.get("halt_reason") or any(j["state"] == "uncertain" for j in status["jobs"])
                    or (directory / "STOP.json").is_symlink() or (directory / "STOP.json").exists()):
                raise RuntimeError("Goal-conditioned Stage2 stopped or uncertain; no continuation")
            remaining = status["remaining_unreserved_runtime_s"]
        if type(remaining) not in (int, float) or not math.isfinite(remaining) or remaining < 0:
            raise RuntimeError("Invalid remaining runtime budget")
        if (runtime_cap_s > remaining or request["mode"] == "gpu_train"
                and not supervisor.rules.get("unit_test_only") and runtime_cap_s < 3600):
            print(json.dumps(dict(status="BUDGET_STOP", remaining_runtime_s=remaining,
                runtime_cap_s=runtime_cap_s), sort_keys=True), flush=True)
            break
        job = supervisor.execute(supervisor.reserve(request, runtime_cap_s))
        details = job.get("details", {})
        summary = dict(job=job["id"], state=job["state"],
            hard_limit=bool(details.get("hard_limit") or job.get("hard_limit")))
        summaries.append(summary)
        if job["state"] == "uncertain" or summary["hard_limit"]:
            print(json.dumps(summary, sort_keys=True), flush=True)
            raise RuntimeError("Hard STOP/uncertain exposure; no continuation")
        if Path(job["output"]) != directory / job["id"]:
            raise RuntimeError("Job output differs from the canonical account")
        result_path = Path(job["output"]) / "result.json"
        if result_path.exists() or result_path.is_symlink():
            result = json.loads(_sealed(job, "result.json").read_text())
            if not isinstance(result, dict):
                raise RuntimeError("Sealed result must be an object")
            summary.update(status=result.get("status"), checkpoint=result.get("final_checkpoint"))
        else:
            if job["state"] == "succeeded":
                raise RuntimeError("Sealed successful result missing; no continuation")
            result = {}
        print(json.dumps(summary, sort_keys=True), flush=True)
        if (job["state"] != "succeeded" or result.get("complete") is not True
                or result.get("status") in ("SCIENTIFIC_FAILURE", "ScientificFailure", "CURRICULUM_READY")
                or result.get("scientific_training_completed") is False or result.get("training_gate") is False):
            break
        if request["operation"] != "train" or not result.get("final_checkpoint"):
            break
        name = result["final_checkpoint"]
        if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
            raise RuntimeError("Invalid sealed checkpoint name")
        manifest = json.loads(_sealed(job, name + "/manifest.json").read_text())
        state = _sealed(job, name + "/state.npz")
        if not isinstance(manifest, dict) or manifest.get("state_sha256") != _sha(state):
            raise RuntimeError("Checkpoint manifest/state receipt mismatch")
        if index + 1 < jobs:
            request = supervisor.validate_config(request | dict(checkpoint_job=job["id"], checkpoint=name, variant=0))
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON configuration object (not a file path)")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--runtime-cap-s", type=float, default=7200)
    args = parser.parse_args(argv)
    summaries = run(json.loads(args.config), jobs=args.jobs, runtime_cap_s=args.runtime_cap_s)
    return int(any(s["state"] != "succeeded" or s.get("status") in ("SCIENTIFIC_FAILURE", "ScientificFailure")
        for s in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
