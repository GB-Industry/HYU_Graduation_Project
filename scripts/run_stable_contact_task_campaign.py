#!/usr/bin/env python3
"""Canonical fixed-argv launcher; a bounded JSON request arrives on stdin."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def main():
    if len(sys.argv) != 1:
        raise ValueError("Stable-contact launcher takes only bounded JSON stdin")
    raw = sys.stdin.read(1024**2 + 1)
    if len(raw) > 1024**2:
        raise ValueError("Stable-contact launcher request exceeds bound")
    request = json.loads(raw)
    if not isinstance(request, dict) or set(request) - {"config", "jobs", "runtime_cap_s"} or "config" not in request:
        raise ValueError("Require config and optional jobs/runtime_cap_s")
    from scripts.stable_contact_task_campaign import Supervisor
    from scripts.run_contact_task_campaign import run
    result = run(request["config"], jobs=request.get("jobs", 1),
        runtime_cap_s=request.get("runtime_cap_s", 7200), supervisor=Supervisor())
    return int(any(row["state"] != "succeeded" for row in result))


if __name__ == "__main__":
    raise SystemExit(main())
