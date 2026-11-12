#!/usr/bin/env python3
"""Generate the new authorization once, after the consolidated base is committed.

This bootstrap never instantiates a supervisor, creates an account, launches a
worker or publishes analysis. Historical SQL is read only by the audited reader.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import goal_conditioned_stage2_campaign as campaign
from scripts import summarize_long_stage2 as audit

stage = campaign.stage
OLD_PIN_COUNT = 99


def prepare_authorization(base_commit, grant_evidence):
    """Exclusively publish the canonical JSON; return it without opening an account."""
    target = campaign.AUTH
    stage.checked(target.parent, directory=True)
    if stage.checked(target, missing=True) is not None:
        raise FileExistsError("Authorization already exists; never overwrite: " + str(target))
    if os.path.lexists(campaign.RUNS):
        raise FileExistsError("Fresh account path must be absent: " + str(campaign.RUNS))
    if not isinstance(grant_evidence, str) or not grant_evidence.strip():
        raise ValueError("Require the latest explicit user-grant evidence")
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
        check=True, capture_output=True, text=True).stdout.strip()
    if not isinstance(base_commit, str) or base_commit != head or len(head) != 40:
        raise ValueError("--base-commit must be the full current consolidated HEAD commit")
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT,
        check=True, capture_output=True, text=True).stdout
    if dirty.strip():
        raise ValueError("Commit the consolidated base before generating authorization")
    sources = stage.source_inventory()
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
    old = stage.read_json(campaign.long.AUTH)
    pins = old.get("old_account_sha256")
    if (old.get("authorization_id") != campaign.long.AUTH_ID or not isinstance(pins, dict)
            or len(pins) != OLD_PIN_COUNT):
        raise ValueError("Require the unchanged long Stage2 authorization with all 99 historical pins")
    audit.base.verify_hashes(pins)
    report = audit.analyze(campaign.long.RUNS, campaign.long.AUTH)
    audit.base.verify_preservation(report)
    if report["historical_pins"] != pins:
        raise ValueError("Long Stage2 audit historical pins differ from authorization")
    preservation = report["preservation_sha256"]
    for path in (campaign.long.AUTH, campaign.long.RUNS / "ledger.sqlite3", campaign.long.RUNS / "STOP.json"):
        if str(path) not in preservation:
            raise ValueError("Missing old long account preservation hash: " + str(path))
    for path, digest in preservation.items():
        if path in pins and pins[path] != digest:
            raise ValueError("Conflicting historical preservation hash: " + path)
    flattened = pins | preservation
    rules = dict(authorization_id=campaign.AUTH_ID, worktree=str(ROOT),
        runs=str(campaign.RUNS.relative_to(ROOT)), **campaign.RESOURCE_AUTHORITY,
        quota_contract=campaign.QUOTA_CONTRACT, quota_version=campaign.QUOTA_VERSION,
        native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
        bc_authorized=False, cloud_authorized=False, push_authorized=False, merge_authorized=False, cost_usd=0,
        approval=dict(by="user", approved=True, evidence=grant_evidence,
            scope="Fresh independent 24h aggregate account for Stage2 goal-conditioned engineering, qualification, "
                "teacher-free training, debugging, evaluation, selection and videos. All expensive work shares "
                "one account. No Stage3/HL, BC, cloud, paid resources, push, merge or historical reopening.",
            activation_required="Synthetic supervisor tests and worker qualification must pass before expensive work. "
                "Capability does not establish implemented worker support or scientific qualification."),
        base_git_commit=head, base_source_inventory_sha256=source_digest, base_source_inventory=sources,
        old_account_sha256=flattened, long_account_preservation_sha256=preservation,
        source_bindings=dict(worker_module=campaign.Supervisor.worker_module,
            inventory="Inherited current-worktree source inventory/config fingerprint and exact source.zip/sourcezip.json. "
                "The committed-base inventory is captured before this generated JSON exists; live reservations also bind it. "
                "Never edit inventoried sources while a reservation is open.",
            operations=campaign.OPERATIONS,
            movement_goals="Optional pure goal batch, currently one goal or one per world, validated by the inherited "
                "contract. No supervisor-side training-phase expansion ban; the worker must gate competence, "
                "goal/ABI compatibility and held-out isolation before learning.",
            legacy_probe="gpu_validate only, no movement_goals/movement_action, zero optimizer updates. "
                "Frozen 671-feature GPU comparisons only; never reinterpret an old actor as a new goal ABI.",
            quotas="Frozen goal_conditioned_stage2_quota_v1, version 2 on every normalized config. "
                "All six counters are computed locally; no parent quota formula is used. Train policy decisions: "
                "nworld*(updates*horizon+(updates//64+2)*500); optimizer attempts: 4*updates.",
            preservation="All 99 previous pins plus the complete read-only long analyzer preservation inventory: "
                "old long authorization, ledger, STOP and every preserved sealed/partial artifact. Byte hashes "
                "only in the supervisor; bootstrap analysis uses SELECT-only immutable read-only SQL. "
                "Independent historical STOPs remain intact, permanently halted and without transferable credit."),
        contract="86400 aggregate active cleanup-inclusive seconds, one serial GPU worker and at most two application "
            "processes. Real train jobs 3600..10800 seconds, default 7200; Native at most 1800 seconds and "
            "30000 metered intervals per episode, with counted nonrefundable starts but no independent start cap. "
            "8 GiB aggregate process-tree RSS plus 8 GiB available reserve; stricter cgroup limits win. "
            "5 GiB total-device VRAM, at least 1 GiB free; stop at >=83 C. Cooperative checkpoint publication "
            "headroom 360 seconds, hard cleanup reserve 5 seconds. Bounded SQLite busy deadline 3 seconds, "
            "worker startup proof 15 seconds, guard freshness unchanged at 3 seconds. First hard STOP is sticky; "
            "ordinary scientific failures are not resource aborts. No idle-time charge, account reset or historical credit.")
    # Recheck bytes after analysis and immediately before the one exclusive publication.
    audit.base.verify_preservation(report)
    if sources != stage.source_inventory() or head != subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip():
        raise ValueError("Committed base/source inventory changed during authorization preparation")
    stage.write_json(target, rules, readonly=True)
    return rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True, help="Full committed consolidated HEAD, not a ledger hash")
    parser.add_argument("--grant-evidence", required=True, help="Latest explicit user grant, quoted verbatim")
    args = parser.parse_args(argv)
    try:
        rules = prepare_authorization(args.base_commit, args.grant_evidence)
    except (OSError, ValueError, KeyError, TypeError, audit.AuditError, audit.sqlite3.Error, subprocess.SubprocessError) as exc:
        parser.exit(1, "Authorization preparation failed: " + str(exc) + "\n")
    print(json.dumps(dict(authorization=str(campaign.AUTH), base_git_commit=rules["base_git_commit"],
        base_source_inventory_sha256=rules["base_source_inventory_sha256"],
        preservation_pins=len(rules["old_account_sha256"])), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
