#!/usr/bin/env python3
"""Main-only, backend-free bootstrap after the consolidated autonomous commit.

Exclusively publish fresh authority, never an account. Old archives are data;
only the immutable read-only contact-task analyzer may inspect the halted ledger.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import autonomous_contact_task_campaign as campaign
from scripts import summarize_contact_task_campaign as audit

stage = campaign.stage
GRANT_BASE = "40bd4fb"
OLD_PIN_COUNT = 8006
OLD_JOB_COUNT = 4
OLD_FAILED_NATIVE_JOB = "89c8ab183f9f412884ed8929f8dbe138"
OLD_TERMINAL_SHA256 = {
    "authorization": "4ec7072dc50ffdf83ce02220bb6c888328e83217b88ecde429d09fd31955ecf5",
    "ledger.sqlite3": "7d297f2d9d9804ddf59ff84160a67c81c900b8f97609c24a7724ccba2c6c4a2b",
    "STOP.json": "09158c9552dd35919f530b1f027644daa66dab2a088893e7c6905889ff596565"}


def prepare_authorization(base_commit, grant_evidence, *, verified_capacity):
    """Return the exclusively written canonical JSON without activating it.

    Main supplies the fresh verbatim user grant and verified OS/host/cgroup/GPU
    capacity evidence as a nonempty JSON dict; this function performs no device
    query and does not certify that evidence or physical qualification itself.
    """
    target = campaign.AUTH
    stage.checked(target.parent, directory=True)
    stage.checked(campaign.RUNS.parent, directory=True)
    if stage.checked(target, missing=True) is not None:
        raise FileExistsError("Authorization already exists; never overwrite: " + str(target))
    if os.path.lexists(campaign.RUNS):
        raise FileExistsError("Fresh account path must be absent: " + str(campaign.RUNS))
    if not isinstance(grant_evidence, str) or not grant_evidence.strip():
        raise ValueError("Require the latest explicit user grant verbatim")
    if not isinstance(verified_capacity, dict) or not verified_capacity:
        raise ValueError("Require main's verified OS/capacity evidence")
    json.dumps(verified_capacity, allow_nan=False)

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()

    head = git("rev-parse", "--verify", "HEAD")
    if not isinstance(base_commit, str) or base_commit != head or len(head) != 40:
        raise ValueError("--base-commit must be the full current consolidated HEAD commit")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Commit the consolidated base before generating authorization")
    grant_base = git("rev-parse", "--verify", GRANT_BASE + "^{commit}")
    git("merge-base", "--is-ancestor", grant_base, head)
    if head == grant_base:
        raise ValueError("Require a consolidated committed descendant of " + GRANT_BASE)
    sources = stage.source_inventory()
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
    terminal = {str(audit.AUTH if name == "authorization" else audit.RUNS / name): digest
        for name, digest in OLD_TERMINAL_SHA256.items()}
    audit.verify_hashes(terminal)
    old = audit.read_json(audit.AUTH)
    pins = old.get("old_account_sha256")
    if old.get("authorization_id") != audit.AUTH_ID or not isinstance(pins, dict) or len(pins) != OLD_PIN_COUNT:
        raise ValueError("Require unchanged contact-task authority with all 8006 historical pins")
    audit.verify_hashes(pins)
    report = audit.analyze(audit.RUNS, audit.AUTH)
    audit.verify_preservation(report)
    if report["historical_pins"] != pins or report["historical_pin_count"] != OLD_PIN_COUNT:
        raise ValueError("Contact-task audit historical pins differ from authorization")
    jobs, archives = report["jobs"], report["source_archives"]
    if (report["total_jobs"] != OLD_JOB_COUNT or len(jobs) != OLD_JOB_COUNT
            or any(job["state"] not in ("succeeded", "failed", "cancelled") for job in jobs)
            or len(archives) != OLD_JOB_COUNT or {a["job"] for a in archives} != {j["id"] for j in jobs}
            or report["accounting"]["halted"] is not True or not report["metadata"].get("halt")
            or report["lifecycle_files_present"]["STOP.json"] is not True):
        raise ValueError("Require the permanently halted four-job contact-task account and all source archives")
    preservation = report["preservation_sha256"].copy()
    required = list(terminal)
    for job in jobs:
        archive = next(a for a in archives if a["job"] == job["id"])
        # The audit verifies bytes/members even when a hard STOP precludes a trusted final seal.
        if not (job["state"] == "succeeded" and archive["final_sealed"] is True):
            if (archive["final_sealed"] is not False or job["id"] != OLD_FAILED_NATIVE_JOB
                    or job["state"] != "failed" or job["hard_limit"] is not True
                    or job["mode"] != "native_qual" or job["operation"] != "native"
                    or job["reason"] != report["metadata"]["halt"] or job["reason"] != audit.STOP_REASON):
                raise ValueError("Require final-sealed success or exact old hard-failed Native archive as data")
        directory = audit.RUNS / job["id"]
        required.extend(str(directory / name) for name in ("request.json", "source.zip", "sourcezip.json"))
        required.extend(str(directory / name) for name in report["job_inventories"][job["id"]]["files"])
    for name in required:
        if name not in preservation:
            raise ValueError("Missing old contact-task preservation hash: " + name)
    if any(preservation[name] != digest for name, digest in terminal.items()):
        raise ValueError("Old contact-task terminal authority/ledger/STOP pins differ")
    # Published reports are not analyzer inputs; pin their current bytes separately.
    analysis = audit.RUNS / "analysis-v1"
    analysis_present, analysis_files = os.path.lexists(analysis), []
    if analysis_present:
        audit.checked(analysis, directory=True)
        analysis_files = sorted(p for p in analysis.iterdir() if p.suffix in (".json", ".csv"))
        preservation.update({str(p): audit.sha256(p) for p in analysis_files})
    for name, digest in preservation.items():
        if name in pins and pins[name] != digest:
            raise ValueError("Conflicting historical preservation hash: " + name)
    flattened = pins | preservation
    rules = dict(authorization_id=campaign.AUTH_ID, worker_module=campaign.Supervisor.worker_module,
        worktree=str(ROOT), runs=str(campaign.RUNS.relative_to(ROOT)), **campaign.RESOURCE_AUTHORITY,
        quota_contract=campaign.QUOTA_CONTRACT, quota_version=campaign.QUOTA_VERSION,
        quota_formula=campaign.QUOTA_FORMULA, config_defaults=campaign.CONFIG_DEFAULTS,
        observation_contract=campaign.OBSERVATION_CONTRACT,
        native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
        bc_authorized=False, cloud_authorized=False, push_authorized=False, merge_authorized=False, cost_usd=0,
        prepared_at_utc=time.time(), verified_capacity=verified_capacity,
        approval=dict(by="user", approved=True, evidence=grant_evidence,
            scope="ONE fresh independent local 24h aggregate autonomous task-driven support campaign. "
                "Physical Native, GPU physics, teacher-free PPO, authoring, debugging, qualification, evaluation "
                "and video all share the same 86400 cleanup-inclusive active seconds. All prior STOPs are permanent; "
                "no historical credit, BC, paid/cloud execution, push or merge. No legacy Stage3/HL campaign; "
                "actual target-bound foot/hand release/capture/continuation benchmarks are explicitly IN-SCOPE.",
            activation_required="Main must first pass the real CPU-only 17-test protocol suite in "
                "tests/test_contact_task_protocol.py via the fixed scripts/autonomous_contact_task_campaign.py "
                "and scripts/contact_task_protocol_probe.py synthetic lane, including the sealed-parent fix, "
                "launcher death, quota excess and concurrent status/guardian checks, plus OS/capacity checks. "
                "That temporary protocol is not physical dispatch or qualification. Separately check the actual "
                "physical dispatcher with a first monitored monitor_probe and Native qualification before costly "
                "GPU work; source-bound Native/GPU physical qualification gates PPO. This JSON alone establishes "
                "no physical, learned or inspected-frame result."),
        grant_base_git_commit=grant_base, base_git_commit=head,
        base_source_inventory_sha256=source_digest, base_source_inventory=sources,
        old_account_sha256=flattened, contact_task_account_preservation_sha256=preservation,
        contact_task_terminal_sha256=terminal,
        source_bindings=dict(worker_module=campaign.Supervisor.worker_module,
            operations=campaign.contact.OPERATIONS, layouts=list(campaign.contact.LAYOUTS),
            task_contract="src/boulder_v1/contact_task.py:validate_task(contact_task_v1)",
            task_goal="redistribution is inherited plumbing, never the actual task definition; worker owns execution gates",
            references="Only authenticated sealed same-account producers and numeric policy/checkpoint packets. "
                "prior_job/prior_checkpoint are bounded references, never arbitrary paths or historical execution.",
            native="One nonrefundable episode per Native job, no independent episode-start cap, <=30000 original "
                "2ms intervals and config.decisions policy decisions. Explicit native_control and horizon_s defaults "
                "retain their exact source-bound meaning; schema acceptance is not an implemented adapter or qualification.",
            inventory="Current-worktree source inventory/config fingerprint and exact source.zip/sourcezip.json. "
                "Committed-base inventory precedes this generated JSON; reservations also bind generated authority. "
                "Never edit inventoried sources while ANY reservation is open. Task/controller revisions may occur "
                "only between closed jobs and require fresh source-bound physical qualification before PPO. "
                "Accounting, quota interpretation and integrity semantics remain fixed for the account lifetime.",
            quotas="Exact task_driven_support_quota_v1 version 1 formula, not inherited quota versions. Train reserves "
                "two constant 500-decision batches, not periodic validation; evaluation at most four arms times two "
                "batches, independent of repeats. Excess execution must fail closed, never expand the formula.",
            preservation="All 8006 historical flat pins, including frozen Macro1, all 47 prior goal-conditioned "
                "source archives and partial artifacts. Also all four halted contact-task source archives and current "
                "artifacts, including result.json wherever present, authority/ledger/STOP and current analysis-v1 "
                "JSON/CSV bytes. Archived sources are data only, never executed or imported.",
            evidence="Missing old Native actual counters remain unknown, not zero or success. Old static admission "
                "and the offline parent fix confer no physical qualification. Actor/camera/resource metadata are "
                "snapshots, not a loaded actor, decoded/inspected frames, visible-video proof or live capacity checks."),
        contract="86400 aggregate active cleanup-inclusive seconds, no idle charge, one serial GPU worker and "
            "two application processes. Real training 3600..10800 seconds, default 7200; Native <=1800 seconds. "
            "8 GiB aggregate process-tree RSS plus 8 GiB available reserve, stricter cgroups win. 5 GiB total-device "
            "VRAM plus >=1 GiB free; hard STOP at >=83 C. Publication reserve 360 seconds, cleanup reserve 5 seconds, "
            "SQLite busy deadline 3 seconds, startup proof 15 seconds, guard freshness unchanged at 3 seconds. "
            "First hard STOP is sticky; scientific failure grants no refund, reset, transferred credit or resumption.")
    audit.verify_preservation(report)
    audit.verify_hashes(flattened)
    if (os.path.lexists(analysis) != analysis_present or analysis_present and
            sorted(p for p in audit.checked(analysis, directory=True).iterdir() if p.suffix in (".json", ".csv")) != analysis_files):
        raise ValueError("Published old analysis inventory changed during preparation")
    if sources != stage.source_inventory() or head != git("rev-parse", "--verify", "HEAD") or git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Committed base/source inventory changed during authorization preparation")
    if os.path.lexists(campaign.RUNS):
        raise FileExistsError("Fresh account appeared during authorization preparation")
    stage.write_json(target, rules, readonly=True)
    return rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True, help="Full clean consolidated HEAD, descendant of 40bd4fb")
    parser.add_argument("--grant-evidence", required=True, help="Fresh explicit user grant, quoted verbatim")
    parser.add_argument("--verified-capacity-json", required=True, type=Path, help="Main's previously verified OS/capacity evidence")
    args = parser.parse_args(argv)
    try:
        rules = prepare_authorization(args.base_commit, args.grant_evidence,
            verified_capacity=audit.read_json(args.verified_capacity_json))
    except (OSError, ValueError, KeyError, TypeError, stage.HardViolation, audit.sqlite3.Error, subprocess.SubprocessError) as exc:
        parser.exit(1, "Authorization preparation failed: " + str(exc) + "\n")
    print(json.dumps(dict(authorization=str(campaign.AUTH), base_git_commit=rules["base_git_commit"],
        base_source_inventory_sha256=rules["base_source_inventory_sha256"],
        preservation_pins=len(rules["old_account_sha256"])), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
