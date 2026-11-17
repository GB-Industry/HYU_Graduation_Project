#!/usr/bin/env python3
"""Offline, exclusive Research Mode bootstrap; never starts an account or worker.

Main supplies the verbatim user grant and already-verified capacity after committing
the clean consolidated base. This module hashes NVML but never loads or queries it.
Historical SQLite is opened immutable/read-only, with only two authorized SELECTs.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import research_campaign as campaign
from scripts import summarize_contact_task_campaign as audit
from scripts.process_gpu_telemetry import gpu_monitor_policy

archive, contact = campaign.archive, campaign.contract
GRANT_BASE = "f4c47cc"
OLD_ID = "macro2-stable-contact-support-v3"
OLD_PIN_COUNT, OLD_FILE_COUNT = 8967, 142
OLD_TERMINAL_SHA256 = {
    "authorization": "72d6b67419e610098eebf19ce28d7000b37df25051418ead8f08b141164e1669",
    "ledger.sqlite3": "0c434c9e1b0690cc9195bb5dae2f335b07a47d54e4bd35438da87e6d1ca77ac7",
    "STOP.json": "508673d8c0b642f122600cbf782db9a6cb9b3f30f665ec2abe753210ddf5a291",
}


def _old_preservation():
    account = audit.checked(ROOT / "outputs" / OLD_ID, directory=True)
    authorization = ROOT / "configs/macro2_stable_contact_support_authorization_v3.json"
    terminal = {str(authorization if name == "authorization" else account / name): digest
        for name, digest in OLD_TERMINAL_SHA256.items()}
    audit.verify_hashes(terminal)
    old = audit.read_json(authorization)
    pins = old.get("old_account_sha256")
    if (old.get("authorization_id") != OLD_ID or old.get("worker_module") != "scripts.stable_contact_task_worker"
            or not isinstance(pins, dict) or len(pins) != OLD_PIN_COUNT):
        raise ValueError("Require unchanged v3 identity and all 8967 historical pins")
    for name in pins:
        if not Path(name).is_absolute() or str(audit.checked(name)) != name:
            raise ValueError("Noncanonical historical pin")
    audit.verify_hashes(pins)
    inventory = audit.inventory(account)
    if len(inventory["files"]) != OLD_FILE_COUNT:
        raise ValueError("Require all 142 current v3 account files")
    preservation = {str(account / name): audit.sha256(account / name) for name in inventory["files"]}
    preservation[str(authorization)] = audit.sha256(authorization)
    if any(preservation.get(name) != digest for name, digest in terminal.items()):
        raise ValueError("Old terminal bytes changed during inventory")
    ledger = audit.checked(account / "ledger.sqlite3")
    audit.no_sidecars(ledger)
    db = sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in
            (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ) else sqlite3.SQLITE_DENY)
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        raw = list(db.execute("SELECT id,payload FROM jobs ORDER BY rowid"))
    finally:
        db.close()
    stop = audit.read_json(account / "STOP.json")
    if (metadata.get("authorization_id") != OLD_ID
            or metadata.get("authorization_sha256") != terminal[str(authorization)]
            or stop.get("schema") != "stage1_stop_v1" or not stop.get("reason")
            or metadata.get("halt") != stop["reason"] or len(raw) != 7):
        raise ValueError("Require permanently STOPped seven-job v3 ledger/authority binding")
    jobs, identities = [], set()
    evidence = audit.Evidence(account, preservation)
    for identity, payload in raw:
        job = audit.loads(payload)
        if (not isinstance(identity, str) or re.fullmatch("[0-9a-f]{32}", identity) is None
                or identity in identities or not isinstance(job, dict) or job.get("id") != identity
                or job.get("output") != str(account / identity)
                or job.get("authorization_sha256") != terminal[str(authorization)]):
            raise ValueError("Old job identity/authority mismatch")
        identities.add(identity)
        directory = account / identity
        receipt = audit.read_json(directory / "supervisor.json")
        required = {"id", "output", "state", "config", "quota", "sources", "fingerprint", "authorization_sha256",
            "details", "charged_runtime_s", "runtime_cap_s"}
        if not required <= receipt.keys() or any(key not in job or job[key] != value for key, value in receipt.items()):
            raise ValueError("Old supervisor receipt/ledger mismatch")
        if (job["quota"] != audit.quota(job["config"])
                or job["fingerprint"] != hashlib.sha256(json.dumps(dict(config=job["config"],
                    sources=job["sources"]), sort_keys=True).encode()).hexdigest()):
            raise ValueError("Old quota/source/config fingerprint mismatch")
        request = audit.read_json(directory / "request.json")
        for key in ("id", "output", "config", "quota", "sources", "fingerprint", "authorization_sha256", "runtime_cap_s"):
            if key not in request or request[key] != job[key]:
                raise ValueError("Old request/ledger mismatch: " + key)
        files = job["details"].get("files")
        if (not isinstance(files, dict) or "supervisor.json" in files
                or not {"request.json", "source.zip", "sourcezip.json"} <= files.keys()
                or job["state"] == "succeeded" and "result.json" not in files):
            raise ValueError("Missing old request/source/result seals")
        for name, digest in files.items():
            if preservation.get(str(directory / audit.safe_name(name))) != audit.digest_value(digest):
                raise ValueError("Old sealed artifact missing/changed: " + name)
        audit.source_archive(evidence, job)
        jobs.append(dict(id=identity, state=job["state"], charged_runtime_s=job["charged_runtime_s"],
            runtime_cap_s=job["runtime_cap_s"], actual_resources=job.get("actual_resources",
                job["details"].get("actual_resources"))))
    uncertain = [job for job in jobs if job["state"] == "uncertain"]
    if (Counter(job["state"] for job in jobs) != Counter(succeeded=5, failed=1, uncertain=1)
            or uncertain[0]["id"] != stop.get("job") or uncertain[0]["charged_runtime_s"] != 900):
        raise ValueError("Preserve five succeeded, one failed, one uncertain, including the unchanged 900-second charge")
    flattened = dict(pins)
    for name, digest in preservation.items():
        if name in flattened and flattened[name] != digest:
            raise ValueError("Conflicting historical preservation pin: " + name)
        flattened[name] = digest
    audit.verify_hashes(flattened)
    return dict(pins=flattened, preservation=preservation, terminal=terminal, inventory=inventory,
        account=str(account), jobs=jobs)


def prepare(base_commit, grant_evidence, capacity):
    """Write only fresh canonical 0400 authority, never a ledger or readiness job."""
    target = campaign.AUTH
    archive.checked(target.parent, directory=True)
    archive.checked(campaign.RUNS.parent, directory=True)
    if os.path.lexists(target) or os.path.lexists(campaign.RUNS):
        raise FileExistsError("Research authorization and account must both be absent")
    if not isinstance(grant_evidence, str) or not grant_evidence.strip():
        raise ValueError("Require main's latest explicit user grant verbatim")
    if not isinstance(capacity, dict) or not capacity:
        raise ValueError("Require main's already-verified capacity evidence")
    json.dumps(capacity, allow_nan=False)

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()

    head = git("rev-parse", "--verify", "HEAD")
    if not isinstance(base_commit, str) or base_commit != head or re.fullmatch("[0-9a-f]{40}", head) is None:
        raise ValueError("Require full current clean consolidated HEAD")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Commit the consolidated clean base before preparation")
    grant_base = git("rev-parse", "--verify", GRANT_BASE + "^{commit}")
    git("merge-base", "--is-ancestor", grant_base, head)
    if head == grant_base:
        raise ValueError("Require committed descendant of " + GRANT_BASE)
    sources = archive.source_inventory()
    if not isinstance(sources, dict) or not sources or str(target.relative_to(ROOT)) in sources:
        raise ValueError("Require nonempty preauthorization source inventory")
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
    old = _old_preservation()
    rules = dict(campaign.POLICY, authorization_id=campaign.AUTH_ID,
        worker_module="scripts.contact_task_worker", worktree=str(ROOT), runs=str(campaign.RUNS.relative_to(ROOT)),
        quota_contract=contact.QUOTA_CONTRACT, quota_version=contact.QUOTA_VERSION, quota_formula=contact.QUOTA_FORMULA,
        config_defaults=contact.CONFIG_DEFAULTS, observation_contract=contact.OBSERVATION_CONTRACT,
        gpu_monitor=gpu_monitor_policy(capacity["gpu_uuid"]),
        native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
        bc_authorized=False, teacher_authorized=False, cloud_authorized=False, push_authorized=False,
        merge_authorized=False, cost_usd=0, prepared_at_utc=time.time(), verified_capacity=capacity,
        approval=dict(by="user", approved=True, evidence=grant_evidence,
            scope="ONE independent local Research Mode campaign, 48h / 172800 aggregate active seconds. "
                "All GPU work, readiness, startup, compilation, Native physics, rendering, inference, teacher-free "
                "training, evaluation, checkpointing and cleanup consume this same budget. No idle charge. "
                "No BC/teacher, cloud, paid execution, push or merge. All prior STOPs remain permanent; "
                "no historical adoption, credit, refund, reset or resumption.",
            activation_required="Main verifies capacity and CPU checks before activation. This bootstrap establishes "
                "no hardware/physics/learned-policy or inspected-video result; readiness uses the fresh account."),
        grant_base_git_commit=grant_base, base_git_commit=head, base_source_inventory=sources,
        base_source_inventory_sha256=source_digest, old_account_sha256=old["pins"],
        stable_task_account_preservation_sha256=old["preservation"], stable_task_terminal_sha256=old["terminal"],
        old_account_evidence=dict(authorization_id=OLD_ID, permanently_stopped=True, total_jobs=7,
            account_file_count=OLD_FILE_COUNT, jobs=old["jobs"],
            scope="All 8967 inherited pins, all 142 v3 account files and v3 authority are byte-preserved. "
                "Five successes, one failure and one uncertain job retain their original states/counters/charges. "
                "The uncertain 900-second charge is not reinterpreted or refunded. Missing actuals stay unknown. "
                "Archived sources are verified data only, never imported or executed."),
        contract="Research policy research_local_v1 is separate from all sealed legacy policies. "
            "One scheduled worker / GPU training worker; compiler/runtime descendants are resource-accounted, "
            "not process-count capped or subject to an exact argv allowlist. 8 GiB aggregate CPU-tree RSS plus "
            "8 GiB available reserve (stricter cgroups win); 5 GiB total-device VRAM plus 1 GiB free; STOP at >=83 C. "
            "Mandatory monitoring has a bounded 12-second recovery grace. Ordinary job failure is recoverable, "
            "not account STOP; at most three failed attempts for unchanged configuration AND source inventory. "
            "Confirmed integrity/resource violations remain sticky hard STOPs. Task quota V1 arithmetic and "
            "legacy source/result schemas remain unchanged for authenticated same-account producer reuse.")
    audit.verify_hashes(old["pins"])
    if audit.inventory(old["account"]) != old["inventory"]:
        raise ValueError("Old account inventory changed during preparation")
    if (sources != archive.source_inventory() or head != git("rev-parse", "--verify", "HEAD")
            or git("status", "--porcelain", "--untracked-files=all")):
        raise ValueError("Committed HEAD/source inventory changed during preparation")
    if os.path.lexists(campaign.RUNS):
        raise FileExistsError("Fresh research account appeared during preparation")
    archive.write_json(target, rules, readonly=True)
    audit.verify_hashes(old["pins"])
    if audit.inventory(old["account"]) != old["inventory"]:
        raise ValueError("Old account inventory changed after publication")
    return rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True, help="Full clean HEAD descendant of f4c47cc")
    parser.add_argument("--grant-evidence", required=True, help="Main's latest explicit user grant, verbatim")
    parser.add_argument("--verified-capacity-json", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        rules = prepare(args.base_commit, args.grant_evidence, audit.read_json(args.verified_capacity_json))
    except (OSError, ValueError, KeyError, TypeError, archive.HardViolation, sqlite3.Error,
            subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        parser.exit(1, "Research authorization preparation failed: " + str(exc) + "\n")
    print(json.dumps(dict(authorization=str(campaign.AUTH), base_git_commit=rules["base_git_commit"],
        policy=rules["schema"], preservation_pins=len(rules["old_account_sha256"]),
        hardware_readiness_passed=False), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
