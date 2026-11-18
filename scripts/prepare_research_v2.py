#!/usr/bin/env python3
"""Offline V2 bootstrap. Never construct an old Supervisor or activate an account.

Main supplies a fresh verbatim grant and already-verified capacity. Old SQLite is
immutable/read-only with two SELECTs; archived code and checkpoints are data only.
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
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import research_v2_campaign as campaign
from scripts import research_import as importer
from scripts import summarize_contact_task_campaign as audit
from scripts.process_gpu_telemetry import gpu_monitor_policy

archive, contact = campaign.archive, campaign.base.contract
GRANT_BASE = "e8b9901"
OLD_ID, OLD_PIN_COUNT = "macro2-research-mode-v1", 9110
OLD_CHARGED_RUNTIME_S = 15392.798230247572
HARD_EVENT = "hard-events/46c48ae9bded4d20bc6bd22a1f456036.json"
HARD_REASON = "Reliable resource supervision lost beyond recovery window"
OLD_TERMINAL_SHA256 = {
    "authorization": "76565a36500c2da75937fe0565eeba285af4f4e18153b8aec96ccdaa5382d5e9",
    "ledger.sqlite3": "2b09f16385c30d34fe0d4a5829c5bc70687950b30f72d6736cb308452630b846",
    "STOP.json": "1fd0435cb54c4ad2c073a684195a69a010a38fe1728452003f3bca1f2d7ae6ab",
    "cleanup-incident-review.json": "2c87078b6eb3acd85dcbbbd96f59b5ea7d4a66371f169aebff766fc94d990607",
    HARD_EVENT: "a1decffea9fdbbfca28cec965eb2148213235cd60b455ee979f14cd88c3645c4",
}


def _inventory(account):
    # The pure auditor's 4096-entry bound is per job, not per whole campaign.
    files, directories = [], []
    for path in sorted(audit.checked(account, directory=True).iterdir()):
        if path.is_dir():
            own = audit.inventory(path)
            directories.extend([path.name, *(path.name + "/" + n for n in own["directories"])])
            files.extend(path.name + "/" + n for n in own["files"])
        else:
            audit.checked(path)
            files.append(path.name)
    return dict(files=sorted(files), directories=sorted(directories))


def _verify_preservation(old):
    audit.verify_hashes(old["pins"])
    if _inventory(old["account"]) != old["inventory"]:
        raise ValueError("V1 account inventory changed")


def validate_manifest(path, pins):
    """Validate historical numeric bytes, not their eligibility as a new producer."""
    manifest = audit.read_json(path / "manifest.json")
    if (manifest.get("schema") != "boulder_gpu_learner_v1"
            or manifest.get("state_sha256") != pins["state.npz"]
            or any(audit.sha256(path / n) != sha for n, sha in pins.items())):
        raise ValueError("Historical checkpoint manifest/state seal mismatch")
    importer.w._numeric_state(path / "state.npz", manifest)
    return manifest


def _old_preservation():
    """Read-only audit API, also usable without preparing/publishing authority."""
    account = audit.checked(ROOT / "outputs" / OLD_ID, directory=True)
    authorization = ROOT / "configs/macro2_research_mode_authorization_v1.json"
    terminal = {str(authorization if n == "authorization" else account / n): sha
        for n, sha in OLD_TERMINAL_SHA256.items()}
    audit.verify_hashes(terminal)
    rules = audit.read_json(authorization)
    inherited = rules.get("old_account_sha256")
    if (rules.get("authorization_id") != OLD_ID or rules.get("schema") != "research_local_v1"
            or rules.get("worker_module") != importer.WORKER
            or not isinstance(inherited, dict) or len(inherited) != OLD_PIN_COUNT):
        raise ValueError("Require pinned V1 identity and all 9110 inherited pins")
    if any(not Path(n).is_absolute() or str(audit.checked(n)) != n for n in inherited):
        raise ValueError("Noncanonical inherited pin")
    audit.verify_hashes(inherited)
    inventory = _inventory(account)
    preservation = {str(account / n): audit.sha256(account / n) for n in inventory["files"]}
    preservation[str(authorization)] = audit.sha256(authorization)
    if any(preservation.get(n) != sha for n, sha in terminal.items()):
        raise ValueError("V1 terminal bytes changed during inventory")
    pins = dict(inherited)
    for n, sha in preservation.items():
        if pins.setdefault(n, sha) != sha:
            raise ValueError("Conflicting old-account byte pins")
    ledger = account / "ledger.sqlite3"
    audit.no_sidecars(ledger)
    db = sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in
            (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ) else sqlite3.SQLITE_DENY)
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        raw = list(db.execute("SELECT id,payload FROM jobs ORDER BY rowid"))
    finally:
        db.close()
    if metadata.get("authorization_sha256") != terminal[str(authorization)] or len(raw) != 41:
        raise ValueError("Require terminal 41-job V1 ledger/authority binding")
    jobs, summaries, members, checkpoints = {}, [], 0, 0
    evidence = audit.Evidence(account, preservation)
    for identity, payload in raw:
        job = audit.loads(payload)
        directory = account / identity
        if (re.fullmatch("[0-9a-f]{32}", identity) is None or identity in jobs
                or job.get("id") != identity or job.get("output") != str(directory)
                or job.get("authorization_sha256") != terminal[str(authorization)]
                or job.get("state") not in ("succeeded", "failed")
                or audit.read_json(directory / "supervisor.json") != job):
            raise ValueError("V1 terminal receipt/ledger identity mismatch or open job")
        config, details = job["config"], job["details"]
        quota_config = config | dict(operation="train") if config["operation"] == "runtime_probe" else config
        fingerprint = hashlib.sha256(json.dumps(dict(config=config, sources=job["sources"]), sort_keys=True).encode()).hexdigest()
        request = audit.read_json(directory / "request.json")
        if (job["quota"] != audit.quota(quota_config) or job["fingerprint"] != fingerprint
                or any(request.get(k) != job[k] for k in ("id", "output", "config", "quota", "sources",
                    "fingerprint", "authorization_sha256", "runtime_cap_s"))):
            raise ValueError("V1 frozen request/quota/source fingerprint mismatch")
        files = details.get("files")
        if (not isinstance(files, dict) or "supervisor.json" in files
                or not {"request.json", "source.zip", "sourcezip.json"} <= files.keys()):
            raise ValueError("Missing V1 source/request seals")
        for n, sha in files.items():
            if pins.get(str(directory / audit.safe_name(n))) != audit.digest_value(sha):
                raise ValueError("V1 sealed artifact missing/changed: " + n)
        bundle, _ = audit.source_archive(evidence, job)
        members += bundle["member_count"]
        for n in files:
            if re.fullmatch(r"checkpoint-[0-9]{10}/manifest\.json", n):
                name = n.split("/")[0]
                validate_manifest(directory / name, {f: files[name + "/" + f] for f in ("manifest.json", "state.npz")})
                checkpoints += 1
        actual = job.get("actual_resources")
        if actual != details.get("actual_resources"):
            raise ValueError("V1 actual-counter receipts disagree")
        if actual is not None and (set(actual) != set(campaign.base.ZERO)
                or any(type(v) is not int or not 0 <= v <= job["quota"][k] for k, v in actual.items())):
            raise ValueError("Invalid V1 actual counters")
        if job["state"] == "succeeded":
            result = audit.read_json(directory / "result.json")
            if ("result.json" not in files or result.get("schema") != "stage1_result_v1"
                    or result.get("complete") is not True or result.get("actual_resources") != actual
                    or actual is None or details.get("hard_limit")):
                raise ValueError("V1 success lacks sealed complete result")
        audit.number(job["charged_runtime_s"], "unchanged V1 charge")
        jobs[identity] = job
        summaries.append({k: job.get(k) for k in ("id", "state", "charged_runtime_s", "runtime_cap_s", "actual_resources")})
    last, hard = summaries[-1], audit.read_json(account / HARD_EVENT)
    if (Counter(j["state"] for j in summaries) != Counter(succeeded=38, failed=3)
            or sum(j["charged_runtime_s"] for j in summaries) != OLD_CHARGED_RUNTIME_S
            or last["id"] != importer.APPROVED["prepare169"][0] or last["state"] != "failed"
            or last["actual_resources"] is not None or hard.get("schema") != "research_hard_stop_v1"
            or hard.get("job") != last["id"] or hard.get("reason") != HARD_REASON
            or jobs[last["id"]]["details"].get("failure_category") != "hard_stop"):
        raise ValueError("Preserve 38 successes/3 failures, original charge, unknown final actuals and genuine STOP")
    specs = {}
    for key, (identity, name, state) in importer.APPROVED.items():
        job = jobs[identity]
        if job["state"] != state or job["config"]["operation"] != "train" or job["config"]["mode"] != "gpu_train":
            raise ValueError("Approved initializer producer changed")
        root = account / identity
        names = ("supervisor.json", "request.json", "source.zip", "sourcezip.json", name + "/manifest.json", name + "/state.npz")
        specs[key] = dict(source_root=str(root), job=identity, checkpoint=name, state=state,
            sources=job["sources"], files={n: pins[str(root / n)] for n in names})
    old = dict(pins=pins, preservation=preservation, terminal=terminal, inventory=inventory, account=str(account),
        jobs=summaries, source_spec=specs, archive_members=members, checkpoints=checkpoints,
        prior_grant=rules["approval"]["evidence"])
    _verify_preservation(old)
    return old


def prepare(base_commit, grant, capacity):
    """Publish only fresh canonical 0400 authority; do not create RUNS or a ledger."""
    target, runs = campaign.AUTH, campaign.RUNS
    archive.checked(target.parent, directory=True)
    archive.checked(runs.parent, directory=True)
    if os.path.lexists(target) or os.path.lexists(runs):
        raise FileExistsError("V2 authorization and account must both be absent")
    if (target != ROOT / "configs/macro2_research_mode_authorization_v2.json"
            or runs != ROOT / "outputs/macro2-research-mode-v2"):
        raise ValueError("Require canonical independent V2 AUTH/RUNS")
    if not isinstance(grant, str) or not grant.strip():
        raise ValueError("Require Main's fresh explicit 48-hour user grant verbatim")
    if not isinstance(capacity, dict) or not capacity:
        raise ValueError("Require Main's already-verified capacity evidence")
    capacity = json.loads(json.dumps(capacity, allow_nan=False))

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()

    head = git("rev-parse", "--verify", "HEAD")
    if not isinstance(base_commit, str) or base_commit != head or re.fullmatch("[0-9a-f]{40}", head) is None:
        raise ValueError("Require full current clean consolidated HEAD")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Commit the consolidated clean base before preparation")
    ancestor = git("rev-parse", "--verify", GRANT_BASE + "^{commit}")
    git("merge-base", "--is-ancestor", ancestor, head)
    if head == ancestor:
        raise ValueError("Require committed descendant of " + GRANT_BASE)
    sources = archive.source_inventory()
    if not sources or str(target.relative_to(ROOT)) in sources:
        raise ValueError("Require full preauthorization source inventory")
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
    old = _old_preservation()
    if grant == old["prior_grant"]:
        raise ValueError("A historical grant is not fresh V2 approval")
    rules = dict(campaign.POLICY, authorization_id=campaign.AUTH_ID, worker_module=importer.WORKER,
        worktree=str(ROOT), runs=str(runs.relative_to(ROOT)), quota_contract=contact.QUOTA_CONTRACT,
        quota_version=contact.QUOTA_VERSION, quota_formula=contact.QUOTA_FORMULA,
        config_defaults=contact.CONFIG_DEFAULTS, observation_contract=contact.OBSERVATION_CONTRACT,
        gpu_monitor=gpu_monitor_policy(capacity["gpu_uuid"]), native_authorized=True,
        gpu_physics_authorized=True, training_authorized=True, bc_authorized=False, teacher_authorized=False,
        cloud_authorized=False, push_authorized=False, merge_authorized=False, cost_usd=0,
        prepared_at_utc=time.time(), verified_capacity=capacity, hardware_readiness_passed=False,
        hardware_validation="pending; CPU tests do not certify GPU hardware, physics, inference or videos",
        approval=dict(by="user", approved=True, evidence=grant,
            scope="ONE fresh independent local Research V2 campaign, 48h / 172800 aggregate active seconds. "
                "All readiness, startup, compilation, Native/GPU physics, PPO, evaluation, inference, rendering, "
                "videos, checkpointing and cleanup use this same budget. No idle charge. No BC/teacher, cloud, "
                "paid execution, push or merge. No historical adoption, refund, credit, reset or resumption; "
                "unlogged actual work stays unknown, never zero. All old STOPs and charges remain unchanged.",
            activation_required="Main verifies capacity and real V2 hardware/supervision readiness before sustained work. "
                "Independent frozen prepare169 evaluation is required BEFORE sustained training; only the bounded "
                "one-cycle H64 runtime_probe with <=8 worlds may precede it as readiness, not scientific qualification."),
        grant_base_git_commit=ancestor, base_git_commit=head, base_source_inventory=sources,
        base_source_inventory_sha256=source_digest, old_account_sha256=old["pins"], source_spec=old["source_spec"],
        research_v1_account_preservation_sha256=old["preservation"], research_v1_terminal_sha256=old["terminal"],
        old_account_evidence=dict(authorization_id=OLD_ID, permanently_stopped=True, total_jobs=41,
            inherited_pin_count=OLD_PIN_COUNT, account_file_count=len(old["inventory"]["files"]),
            charged_runtime_s=OLD_CHARGED_RUNTIME_S, jobs=old["jobs"], hard_event=HARD_EVENT, reason=HARD_REASON,
            archive_members_verified=old["archive_members"], checkpoints_verified=old["checkpoints"],
            original_stop_and_review_preserved=True, historical_qualification_inherited=False))
    authority = SimpleNamespace(authorization_id=campaign.AUTH_ID, worker_module=importer.WORKER, directory=runs, rules=rules)
    for key in importer.APPROVED:
        importer._source_spec(authority, key)
        spec = rules["source_spec"][key]
        importer._numeric(Path(spec["source_root"]) / spec["checkpoint"],
            {n: spec["files"][spec["checkpoint"] + "/" + n] for n in ("manifest.json", "state.npz")})
    _verify_preservation(old)
    if (sources != archive.source_inventory() or head != git("rev-parse", "--verify", "HEAD")
            or git("status", "--porcelain", "--untracked-files=all")):
        raise ValueError("Committed HEAD/source inventory changed during preparation")
    if os.path.lexists(runs):
        raise FileExistsError("V2 account appeared during preparation")
    archive.write_json(target, rules, readonly=True)
    _verify_preservation(old)
    return rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True, help="Full clean HEAD descendant of e8b9901")
    parser.add_argument("--grant-evidence", required=True, help="Main's fresh explicit user grant, verbatim")
    parser.add_argument("--verified-capacity-json", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        rules = prepare(args.base_commit, args.grant_evidence, audit.read_json(args.verified_capacity_json))
    except (OSError, ValueError, KeyError, TypeError, archive.HardViolation, sqlite3.Error,
            subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        parser.exit(1, "Research V2 preparation failed: " + str(exc) + "\n")
    print(json.dumps(dict(authorization=str(campaign.AUTH), policy=rules["schema"],
        preservation_pins=len(rules["old_account_sha256"]), hardware_readiness_passed=False), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
