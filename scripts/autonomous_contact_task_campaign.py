#!/usr/bin/env python3
"""Fresh autonomous-task identity; activation requires a separate fresh grant.

The V1 contact quota retains its exact meaning. No historical account is adopted
or re-metered. Physical execution still uses the unchanged Stage1 dispatcher.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import contact_task_campaign as contact

long, stage = contact.long, contact.stage
AUTH_ID = "macro2-autonomous-task-support-v2"
AUTH = ROOT / "configs/macro2_autonomous_task_support_authorization_v2.json"
RUNS = ROOT / "outputs/macro2-autonomous-task-support-v2"
SCRIPT = Path(__file__).resolve()
QUOTA_CONTRACT, QUOTA_VERSION = contact.QUOTA_CONTRACT, contact.QUOTA_VERSION
QUOTA_FORMULA = contact.QUOTA_FORMULA
CONFIG_DEFAULTS = contact.CONFIG_DEFAULTS
OBSERVATION_CONTRACT = contact.OBSERVATION_CONTRACT
RESOURCE_AUTHORITY = contact.RESOURCE_AUTHORITY


class Supervisor(contact.Supervisor):
    # Inherit the V1 validator (including its super() chain), never its hard-ID
    # constructor. All lifecycle methods remain the long supervisor's methods.
    authorization_id = AUTH_ID
    canonical_authorization = AUTH
    canonical_directory = RUNS
    worker_script = SCRIPT
    worker_module = "scripts.autonomous_contact_task_worker"

    def __init__(self, directory=None, authorization=None):
        rules = stage.read_json(self.canonical_authorization if authorization is None else authorization)
        if (not isinstance(rules, dict) or rules.get("authorization_id") != AUTH_ID
                or rules.get("worker_module") != self.worker_module
                or rules.get("quota_contract") != QUOTA_CONTRACT
                or type(rules.get("quota_version")) is not int or rules["quota_version"] != QUOTA_VERSION):
            raise ValueError("Require exact autonomous-task identity/quota_contract/quota_version")
        for key, expected in (("quota_formula", QUOTA_FORMULA), ("config_defaults", CONFIG_DEFAULTS),
                ("observation_contract", OBSERVATION_CONTRACT)):
            if json.dumps(rules.get(key), sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError("Require exact autonomous-task " + key)
        for key, expected in RESOURCE_AUTHORITY.items():
            if key not in rules or type(rules[key]) is not type(expected) or rules[key] != expected:
                raise ValueError("Require exact autonomous-task resource authority: " + key)
        if not rules.get("unit_test_only") and any(key.startswith("protocol_") for key in rules):
            raise ValueError("Protocol probes are temporary synthetic authority only")
        long.Supervisor.__init__(self, directory, authorization)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--synthetic-protocol" in argv:
        from scripts import contact_task_protocol_probe
        return contact_task_protocol_probe.main(argv)
    return stage.main(argv, supervisor_type=Supervisor)


if __name__ == "__main__":
    raise SystemExit(main())
