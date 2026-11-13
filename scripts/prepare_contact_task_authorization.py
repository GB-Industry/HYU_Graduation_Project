#!/usr/bin/env python3
"""Exclusively publish contact-task authority after a clean consolidated commit.

Only main may invoke this bootstrap with the fresh verbatim grant and its verified
OS/capacity evidence. No supervisor/account, archive execution or GPU query occurs.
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
from scripts import contact_task_campaign as campaign
from scripts import summarize_goal_conditioned_stage2 as audit

stage = campaign.stage
GRANT_BASE = "1d586e7"
OLD_PIN_COUNT = 2043
OLD_JOB_COUNT = 47
OLD_TERMINAL_SHA256 = {
    "authorization": "004d967ff0e064d4a26f369f5313c1131b7f56d2b60bb51e9cfd6876fd304df5",
    "ledger.sqlite3": "de9d4bea3fc4978939db27a68868fccb3e7252b17eb185202010230852f3c8f4",
    "STOP.json": "98bc96bac5d9d92c97446efae611dc6748c89bc0551370fa4c65729f950364c8"}
NATURAL_REST_INPUTS = (
    "0faea7287fbd47828ff9902baf7c8518/validated-bank.json",
    "0faea7287fbd47828ff9902baf7c8518/model.xml",
    "0faea7287fbd47828ff9902baf7c8518/supervisor.json",
    "8ccc706d46da458eaa3473cfc5e98963/checkpoint-0000000100/manifest.json",
    "8ccc706d46da458eaa3473cfc5e98963/checkpoint-0000000100/state.npz",
    "POLICY_SELECTED.json",
    "fdbe6b3ed7284014ad9371d9250c0781/bank.json",
    "fdbe6b3ed7284014ad9371d9250c0781/model.xml",
    "fdbe6b3ed7284014ad9371d9250c0781/request.json",
    "fdbe6b3ed7284014ad9371d9250c0781/result.json",
    "fdbe6b3ed7284014ad9371d9250c0781/supervisor.json",
    "fdbe6b3ed7284014ad9371d9250c0781/worker.log")
PARTIAL_INPUTS = (
    "ac4ad24237094de284b7798bd6d4d990/checkpoint-0000000155/manifest.json",
    "ac4ad24237094de284b7798bd6d4d990/checkpoint-0000000155/state.npz",
    "4258df0446a645709fa20498f67c74c4/evaluation.json",
    "4258df0446a645709fa20498f67c74c4/traces.npz")


def prepare_authorization(base_commit, grant_evidence, *, verified_capacity):
    """Return the exclusively written canonical JSON; never initialize an account.

    verified_capacity is JSON evidence supplied by main after its OS/host/cgroup/GPU
    checks, not an assertion that this backend-free bootstrap performed them.
    """
    target = campaign.AUTH
    stage.checked(target.parent, directory=True)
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
    sources = stage.source_inventory()
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
    old = audit.read_json(audit.AUTH)
    pins = old.get("old_account_sha256")
    if old.get("authorization_id") != audit.AUTH_ID or not isinstance(pins, dict) or len(pins) != OLD_PIN_COUNT:
        raise ValueError("Require unchanged goal-conditioned authority with all 2043 historical pins")
    audit.verify_hashes(pins)
    terminal = {str(audit.AUTH if name == "authorization" else audit.RUNS / name): digest
        for name, digest in OLD_TERMINAL_SHA256.items()}
    audit.verify_hashes(terminal)
    report = audit.analyze(audit.RUNS, audit.AUTH)
    audit.verify_preservation(report)
    if report["historical_pins"] != pins:
        raise ValueError("Goal-conditioned audit historical pins differ from authorization")
    if (report["total_jobs"] != OLD_JOB_COUNT or len(report["jobs"]) != OLD_JOB_COUNT
            or any(job["state"] not in ("succeeded", "failed", "cancelled") for job in report["jobs"])
            or report["source_archive_verification"]["archives_verified"] != OLD_JOB_COUNT
            or report["accounting"]["open_jobs"] or report["accounting"]["uncertain_jobs"]
            or not report["accounting"]["halt_reason"] or not report["lifecycle_files_present"]["STOP.json"]):
        raise ValueError("Require the permanently halted 47-job goal-conditioned account and all source archives")
    preservation = report["preservation_sha256"].copy()
    required = [audit.AUTH, audit.RUNS / "ledger.sqlite3", audit.RUNS / "STOP.json"]
    for job in report["jobs"]:
        required.extend(audit.RUNS / job["id"] / name for name in ("source.zip", "sourcezip.json"))
    required.extend(audit.RUNS / name for name in PARTIAL_INPUTS)
    for path in required:
        if str(path) not in preservation:
            raise ValueError("Missing old goal-conditioned preservation hash: " + str(path))
    if any(preservation[name] != digest for name, digest in terminal.items()):
        raise ValueError("Old goal-conditioned terminal authority/ledger/STOP pins differ")
    natural = ROOT / "outputs/macro2-natural-rest-v1"
    for name in NATURAL_REST_INPUTS:
        if str(natural / name) not in pins:
            raise ValueError("Missing selected Natural Rest historical pin: " + name)
    # Published reports are not analyzer inputs; preserve their exact current bytes too.
    analysis = audit.RUNS / "analysis-v1"
    analysis_files = []
    if os.path.lexists(analysis):
        audit.checked(analysis, directory=True)
        analysis_files = sorted(p for p in analysis.iterdir() if p.suffix in (".json", ".csv", ".svg"))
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
            scope="ONE fresh independent local 24h aggregate task-driven support campaign. Authoring, debugging, "
                "qualification, teacher-free training, evaluation, Native diagnostics and videos share one account. "
                "All prior STOPs including the goal-conditioned account are permanent. No historical credit, "
                "BC, paid/cloud execution, push or merge. No legacy Stage3/HL campaign; target-bound hand/foot "
                "release/capture/continuation benchmarks are explicitly IN-SCOPE.",
            activation_required="Offline supervisor/worker contract tests and OS checks precede activation; "
                "actual physical qualification is the first expensive phase and gates PPO. "
                "This JSON alone establishes no physics/scientific result."),
        grant_base_git_commit=grant_base, base_git_commit=head,
        base_source_inventory_sha256=source_digest, base_source_inventory=sources,
        old_account_sha256=flattened, goal_conditioned_account_preservation_sha256=preservation,
        goal_conditioned_terminal_sha256=terminal,
        source_bindings=dict(worker_module=campaign.Supervisor.worker_module, operations=campaign.OPERATIONS,
            layouts=list(campaign.LAYOUTS), task_contract="src/boulder_v1/contact_task.py:validate_task(contact_task_v1)",
            task_goal="redistribution is inherited plumbing, never the contact-task definition; worker owns execution gates",
            references="prior_job is a bounded same-account producer ID. A null prior_checkpoint denotes a sealed "
                "pose_opt/export frozen-prior packet; otherwise it is one bounded checkpoint component of a sealed "
                "gpu_train/train producer. Worker authenticates mode, seals, numeric policy state and ABI before use. "
                "Both are policy references, never arbitrary paths or historical account execution.",
            native="native_control defaults to positive; zero/positive/closed_loop are declarations only. "
                "Closed-loop execution fails closed until an authenticated contact-task adapter is implemented. "
                "horizon_s defaults explicitly to 12.0; Native permits 10.0/12.0/20.0, GPU remains fixed at 12 seconds. "
                "20 seconds plus 2.5 seconds of source preparation is 11250 original 2ms intervals, within the "
                "unchanged 30000-interval quota; no clocks or safety thresholds are weakened.",
            inventory="Current-worktree source inventory/config fingerprint and exact source.zip/sourcezip.json. "
                "Committed-base inventory precedes this generated JSON; reservations also bind the generated authority. "
                "Never edit inventoried sources while ANY reservation is open. Qualified task/controller revisions "
                "may occur only between closed jobs and require fresh source-bound physical qualification before PPO. "
                "Quota interpretation and integrity semantics remain frozen for the account lifetime.",
            quotas="All six counters are local task_driven_support_quota_v1 version 1. See exact quota_formula. "
                "Train reserves exactly two 500-decision batches, not periodic validation. Evaluation permits at most "
                "four arms times two batches, independent of inherited repeats; worker must reject excess execution.",
            preservation="All 2043 historical pins, all 47 goal-conditioned source archives and analyzer-preserved "
                "sealed/partial artifacts including numeric source/checkpoint/trace arrays, authorization, ledger, "
                "STOP and existing analysis-v1 JSON/CSV/SVG bytes. "
                "Includes prior long descendants, Macro1, selected Natural Rest and canonical-155/eval4258 traces. "
                "Archived source is data only. Unsealed observations are not qualified producer seals."),
        contract="86400 aggregate active cleanup-inclusive seconds, one serial GPU worker, two application processes. "
            "Real training 3600..10800 seconds, default 7200; Native <=1800 seconds, one nonrefundable episode/job, "
            "<=30000 intervals and config.decisions policy decisions; no independent Native start cap. "
            "8 GiB aggregate process-tree RSS plus 8 GiB available reserve, stricter cgroups win. "
            "5 GiB total-device VRAM plus >=1 GiB free, STOP at >=83 C. Publication reserve 360 seconds, "
            "hard cleanup reserve 5 seconds, SQLite busy deadline 3 seconds, startup proof 15 seconds, "
            "guard freshness unchanged at 3 seconds. First hard STOP is sticky; scientific failures do not clear it. "
            "No idle charge, resets, transferred historical credit or unsupported periodic-validation claims.")
    audit.verify_preservation(report)
    audit.verify_hashes(flattened)
    if os.path.lexists(analysis) and sorted(p for p in analysis.iterdir() if p.suffix in (".json", ".csv", ".svg")) != analysis_files:
        raise ValueError("Published old analysis inventory changed during preparation")
    if sources != stage.source_inventory() or head != git("rev-parse", "--verify", "HEAD") or git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Committed base/source inventory changed during authorization preparation")
    if os.path.lexists(campaign.RUNS):
        raise FileExistsError("Fresh account appeared during authorization preparation")
    stage.write_json(target, rules, readonly=True)
    return rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True, help="Full clean consolidated HEAD, descendant of 1d586e7")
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
