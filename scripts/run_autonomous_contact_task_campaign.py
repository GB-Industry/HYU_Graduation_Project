#!/usr/bin/env python3
"""Serial autonomous-authority runner; reuse all sealed H8/636 continuation guards."""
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
        from scripts.autonomous_contact_task_campaign import Supervisor
        supervisor = Supervisor()
    if (getattr(supervisor, "authorization_id", None) != "macro2-autonomous-task-support-v2"
            or getattr(supervisor, "worker_module", None) != "scripts.autonomous_contact_task_worker"):
        raise ValueError("Require the explicit autonomous contact-task supervisor")
    from scripts.run_contact_task_campaign import run as serial_run
    return serial_run(config, jobs=jobs, runtime_cap_s=runtime_cap_s, supervisor=supervisor)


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
