#!/usr/bin/env python3
"""Backend-free serial looper over the one long Stage2 supervisor/account.

No source edits are permitted between reserve and execute/sealing. Scientific
failure ends this invocation without retrying the same fingerprint; only a
sealed successful training checkpoint becomes the next request's resume input.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def reserve_execute(supervisor, config, runtime_cap_s):
    return supervisor.execute(supervisor.reserve(config, runtime_cap_s))


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(config, *, jobs=2, runtime_cap_s=7200, supervisor=None):
    if type(jobs) is not int or not 1 <= jobs <= 100:
        raise ValueError("jobs must be an integer in 1..100")
    if supervisor is None:
        from scripts.long_stage2_campaign import Supervisor
        supervisor = Supervisor()
    request = supervisor.validate_config(config)
    summaries = []
    for _ in range(jobs):
        status = supervisor.status()
        if (status.get("halt_reason") or any(j["state"] == "uncertain" for j in status["jobs"])
                or (Path(supervisor.directory)/"STOP.json").exists()):
            raise RuntimeError("Long Stage2 stopped or uncertain; no continuation")
        job = reserve_execute(supervisor, request, runtime_cap_s)
        details = job.get("details", {})
        summary = dict(job=job["id"], state=job["state"], hard_limit=bool(details.get("hard_limit")))
        summaries.append(summary)
        if job["state"] == "uncertain" or details.get("hard_limit") or job.get("hard_limit"):
            raise RuntimeError("Hard STOP/uncertain exposure; no continuation")
        result_path = Path(job["output"])/"result.json"
        if result_path.is_file():
            if result_path != result_path.resolve() or details.get("files", {}).get("result.json") != _sha(result_path):
                raise RuntimeError("Result is not sealed; no continuation")
            result = json.loads(result_path.read_text())
            summary.update(status=result.get("status"), checkpoint=result.get("final_checkpoint"))
        else:
            if job["state"] == "succeeded":
                raise RuntimeError("Sealed successful result missing; no continuation")
            result = {}
        print(json.dumps(summary, sort_keys=True), flush=True)
        if (job["state"] != "succeeded" or result.get("complete") is not True
                or result.get("status") in ("SCIENTIFIC_FAILURE", "CURRICULUM_READY")):
            break
        if request["operation"] != "train" or not result.get("final_checkpoint"):
            break
        name = result["final_checkpoint"]
        if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
            raise RuntimeError("Invalid sealed checkpoint name")
        for leaf in ("manifest.json", "state.npz"):
            path = Path(job["output"])/name/leaf
            if path != path.resolve() or details.get("files", {}).get(name+"/"+leaf) != _sha(path):
                raise RuntimeError("Checkpoint not sealed; no continuation")
        request = supervisor.validate_config(request | dict(checkpoint_job=job["id"], checkpoint=name, variant=0))
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON configuration object (not a file path)")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--runtime-cap-s", type=float, default=7200)
    args = parser.parse_args(argv)
    try:
        summaries = run(json.loads(args.config), jobs=args.jobs, runtime_cap_s=args.runtime_cap_s)
    except (RuntimeError, ValueError, OSError) as exc:
        print(json.dumps(dict(status="STOPPED", reason=str(exc)[:512]), sort_keys=True), flush=True)
        return 1
    return int(not summaries or any(s["state"] != "succeeded" or s.get("status") == "SCIENTIFIC_FAILURE" for s in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
