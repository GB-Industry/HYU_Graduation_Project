#!/usr/bin/env python3
"""Serial fresh-account runner. No activation, recovery, backend or old supervisor."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def run(config, *, jobs=2, runtime_cap_s=7200, supervisor=None):
    from scripts.contact_task_worker import _request_guard
    _request_guard(config)
    if supervisor is None:
        from scripts.contact_task_campaign import Supervisor
        supervisor = Supervisor()
    from scripts.run_goal_conditioned_stage2 import run as serial_run, _sealed

    class GuardedSupervisor:
        def __getattr__(self, name):
            return getattr(supervisor, name)

        def reserve(self, request, cap):
            directory = Path(supervisor.directory)
            if any((directory/name).exists() or (directory/name).is_symlink() for name in ("STOP.json", "CLOSED.json")):
                raise RuntimeError("Contact-task account stopped/closed; no continuation")
            marker = directory/"POLICY_SELECTED.json"
            if request.get("operation") == "train" and (marker.exists() or marker.is_symlink()):
                from scripts.contact_task_worker import _categories, _selected
                selected = _selected(supervisor)
                scope = {(row["operation"], row["moving_limb"]) for row in selected["categories"]}
                if scope & set(_categories(request["task_list"])):
                    raise RuntimeError("Training ended for the selected user scope; no reservation")
            return supervisor.reserve(request, cap)

        def execute(self, identity):
            job = supervisor.execute(identity)
            directory = Path(supervisor.directory)
            status = supervisor.status()
            if status.get("halt_reason") or any(row["state"] == "uncertain" for row in status["jobs"]):
                raise RuntimeError("Contact-task account stopped/uncertain; no continuation")
            if any((directory/name).exists() or (directory/name).is_symlink() for name in ("STOP.json", "CLOSED.json")):
                raise RuntimeError("Contact-task account stopped/closed; no continuation")
            if job["state"] == "succeeded" and job["config"]["operation"] == "train":
                result = json.loads(_sealed(job, "result.json").read_text())
                name = result.get("final_checkpoint")
                if name:
                    if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
                        raise RuntimeError("Invalid contact-task checkpoint name")
                    manifest = json.loads(_sealed(job, name+"/manifest.json").read_text())
                    contract = manifest.get("contracts", {})
                    active = 9 if job["config"]["controller"] == "task_space" else 26
                    if (contract.get("model_abi", {}).get("family") != "contact_task_policy_v1"
                            or contract.get("observation", {}).get("id") != "contact_task_observation_v1"
                            or contract.get("observation", {}).get("size") != 636
                            or contract.get("action", {}).get("id") != "contact_task_motor_v1"
                            or contract.get("action", {}).get("active_actions") != active
                            or manifest.get("config", {}).get("mode") != "scratch"
                            or manifest.get("curriculum", {}).get("teacher_free") is not True):
                        raise RuntimeError("Continuation requires a sealed teacher-free contact-task 636 checkpoint")
                    from scripts.contact_task_worker import _numeric_state
                    try:
                        _numeric_state(_sealed(job, name+"/state.npz"), manifest)
                    except (ValueError, OSError, TypeError) as exc:
                        raise RuntimeError("Invalid numeric/BC state in contact-task continuation checkpoint") from exc
            return job

    return serial_run(config, jobs=jobs, runtime_cap_s=runtime_cap_s, supervisor=GuardedSupervisor())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON object, not a path")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--runtime-cap-s", type=float, default=7200)
    args = parser.parse_args(argv)
    summaries = run(json.loads(args.config), jobs=args.jobs, runtime_cap_s=args.runtime_cap_s)
    return int(any(row["state"] != "succeeded" or row.get("status") in
        ("SCIENTIFIC_FAILURE", "ScientificFailure") for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
