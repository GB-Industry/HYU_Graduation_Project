#!/usr/bin/env python3
"""Offline fresh V3 opener; no account, worker, GPU query or old Supervisor.

prepare(base_commit, grant, capacity) accepts Main's exact fresh authorization
text and already-verified capacity (including full gpu_uuid). It freezes CURRENT
source bytes and git status; it does not require a commit of pending integration.
V2 is immutable/read-only data: exactly two authorized SQLite SELECTs, no numeric
checkpoint initialization, and byte pins for every output including caches and
partial/unsealed artifacts. No historical qualification or budget is transferred.
Each historical path is byte-authenticated once per invocation; later checks
require identical canonical inode/stat stamps, never a persisted hash cache.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import research_v3_campaign as campaign
from scripts import summarize_contact_task_campaign as audit
from scripts.process_gpu_telemetry import gpu_monitor_policy

archive, contact = campaign.archive, campaign.v2.base.contract
OLD_ID = "macro2-research-mode-v2"
TERMINAL_JOB = "f43371e0c562429d872ee4662b1d3545"
HARD_EVENT = "hard-events/3a69706bacb24e0d922aab3568767b1b.json"
OLD_TERMINAL_SHA256 = {
    "authorization": "3ac28a500c29fc0956292ccc6c007e315b7665bdd6527a800aa548934b4f4d98",
    "ledger.sqlite3": "edb262dd00a1612be870e34da4a3e816e12567dab9f87e6d9e645c5d67c4d9d0",
    "STOP.json": "91c17d37013f9b36a89c86362c49279e2ac3824aa2314befd2a85adde3289d9b",
    "worker-observation-review.json": "0c9d003e13431c1d98d07853ee5bbf6e47fdd6db28442e22563edc5b30e80048",
    HARD_EVENT: "19a1c481b46a6bf67781f13a68ab1d0af3173fcf0ce287e5ace2f7bdd0d7d507",
}
HISTORY_FILE_LIMIT = 8 * 1024**3
STAMP_FIELDS = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")


class _HistoryHashes:
    """Invocation-local authenticated bytes, immutable thereafter (including mode)."""
    def __init__(self):
        self.entries = {}
        self.started = self.last_progress = time.monotonic()
        self.bytes_hashed = 0

    def report(self, stage, **details):
        self.last_progress = time.monotonic()
        print("[prepare-v3] " + stage + " " + json.dumps(dict(
            elapsed_s=round(self.last_progress-self.started, 3), authenticated_files=len(self.entries),
            authenticated_bytes=self.bytes_hashed, **details), sort_keys=True), file=sys.stderr, flush=True)

    @staticmethod
    def stamp(info):
        return tuple(getattr(info, key) for key in STAMP_FIELDS)

    def digest(self, name, expected=None):
        path = Path(name)
        if not path.is_absolute() or str(path) != os.fspath(name):
            raise ValueError("Noncanonical historical pin: " + str(name))
        if expected is not None:
            audit.digest_value(expected)
        before = audit.checked(path).lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("Nonregular/linked historical file: " + str(path))
        stamp = self.stamp(before)
        if before.st_size > HISTORY_FILE_LIMIT:
            raise ValueError(f"Historical file exceeds {HISTORY_FILE_LIMIT}-byte read limit: {path} ({before.st_size} bytes)")
        cached = self.entries.get(str(path))
        if cached is not None:
            if stamp != cached[0]:
                raise ValueError("Historical inode/stat changed after authentication: " + str(path))
            digest = cached[1]
        else:
            if before.st_size >= 64 * 1024**2 or time.monotonic()-self.last_progress >= 2:
                self.report("hashing file", path=str(path), file_bytes=before.st_size)
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
            try:
                if self.stamp(os.fstat(fd)) != stamp:
                    raise ValueError("Historical file changed before hash open: " + str(path))
                hashed, size = hashlib.sha256(), 0
                while True:
                    chunk = os.read(fd, min(4 * 1024**2, before.st_size+1-size))
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > before.st_size:
                        raise ValueError("Historical file grew during hash: " + str(path))
                    hashed.update(chunk)
                    if time.monotonic()-self.last_progress >= 2:
                        self.report("hashing file", path=str(path), file_bytes=before.st_size, read_bytes=size)
                if (size != before.st_size or self.stamp(os.fstat(fd)) != stamp
                        or self.stamp(audit.checked(path).lstat()) != stamp):
                    raise ValueError("Historical file changed during hash: " + str(path))
                digest = hashed.hexdigest()
            finally:
                os.close(fd)
            if expected is not None and digest != expected:
                raise ValueError("Preservation/historical hash mismatch: " + str(path))
            self.entries[str(path)] = stamp, digest
            self.bytes_hashed += before.st_size
        if expected is not None and digest != expected:
            raise ValueError("Conflicting preservation/historical hash: " + str(path))
        if str(path).endswith(".sqlite3"):
            audit.no_sidecars(path)
        return digest

    def verify(self, pins, stage):
        self.report(stage, files=len(pins))
        for index, (name, expected) in enumerate(sorted(pins.items()), 1):
            if time.monotonic()-self.last_progress >= 2:
                self.report(stage, checked_files=index-1, files=len(pins), path=name)
            self.digest(name, expected)
        self.report(stage + " complete", checked_files=len(pins))


def inspect_history_metadata(*, timeout_s=15, max_entries=100000):
    """Bounded diagnostic only: read the authority index, never artifact contents.

    This does NOT authenticate history or prepare authority. Report partial
    coverage explicitly if the metadata time/entry bound is reached.
    """
    started = time.monotonic()
    authorization = ROOT / "configs/macro2_research_mode_authorization_v2.json"
    if audit.checked(authorization).stat().st_size > 64 * 1024**2:
        raise ValueError("Historical authority index exceeds 64 MiB")
    rules = audit.read_json(authorization)
    paths = set(rules["old_account_sha256"]) | {str(authorization)}
    pending = [ROOT / "outputs" / OLD_ID]
    sizes, problems, scanned, complete = [], [], 0, True
    while pending:
        if time.monotonic()-started >= timeout_s or scanned >= max_entries:
            complete = False
            break
        with os.scandir(pending.pop()) as children:
            for entry in children:
                scanned += 1
                if time.monotonic()-started >= timeout_s or scanned > max_entries:
                    complete = False
                    break
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                else:
                    paths.add(entry.path)
        if not complete:
            break
    for name in sorted(paths):
        if time.monotonic()-started >= timeout_s or len(sizes)+len(problems) >= max_entries:
            complete = False
            break
        try:
            info = audit.checked(name).lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Nonregular/linked historical file: " + name)
            sizes.append((info.st_size, name))
        except (OSError, ValueError) as exc:
            problems.append(dict(path=name, error=str(exc)))
    return dict(metadata_only=True, complete=complete, elapsed_s=round(time.monotonic()-started, 3),
        inherited_pins=len(rules["old_account_sha256"]), files_checked=len(sizes),
        total_bytes=sum(size for size, _ in sizes), max_file_read_bytes=HISTORY_FILE_LIMIT,
        oversized_files=[dict(path=name, bytes=size) for size, name in sizes if size > HISTORY_FILE_LIMIT],
        largest_files=[dict(path=name, bytes=size) for size, name in sorted(sizes, reverse=True)[:10]],
        problem_count=len(problems), problems=problems[:20])


def _inventory(account):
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
    old["hashes"].verify(old["pins"], "checking historical authenticated stamps")
    old["hashes"].report("checking terminal V2 inventory")
    if _inventory(old["account"]) != old["inventory"]:
        raise ValueError("Terminal V2 inventory changed")


def _old_preservation(hashes=None):
    hashes = _HistoryHashes() if hashes is None else hashes
    account = audit.checked(ROOT / "outputs" / OLD_ID, directory=True)
    authorization = ROOT / "configs/macro2_research_mode_authorization_v2.json"
    terminal = {str(authorization if name == "authorization" else account / name): digest
                for name, digest in OLD_TERMINAL_SHA256.items()}
    hashes.verify(terminal, "authenticating terminal V2 byte pins")
    rules = audit.read_json(authorization)
    inherited = rules.get("old_account_sha256")
    if (rules.get("authorization_id") != OLD_ID or rules.get("schema") != "research_local_v2"
            or rules.get("worker_module") != campaign.Supervisor.worker_module
            or not isinstance(inherited, dict) or not inherited):
        raise ValueError("Require terminal V2 authority and all inherited historical pins")
    hashes.verify(inherited, "authenticating ALL inherited historical byte pins")
    hashes.report("inventorying ALL terminal V2 outputs")
    inventory = _inventory(account)
    hashes.report("authenticating ALL terminal V2 outputs", files=len(inventory["files"]))
    preservation = {str(account / name): hashes.digest(str(account / name)) for name in inventory["files"]}
    preservation[str(authorization)] = hashes.digest(str(authorization))
    if any(preservation.get(name) != digest for name, digest in terminal.items()):
        raise ValueError("V2 terminal bytes changed during snapshot")
    pins = dict(inherited)
    for name, digest in preservation.items():
        if pins.setdefault(name, digest) != digest:
            raise ValueError("Conflicting historical byte pins")
    ledger = audit.checked(account / "ledger.sqlite3")
    hashes.report("validating immutable V2 SQLite SELECTs and receipts")
    audit.no_sidecars(ledger)
    db = sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in
            (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ) else sqlite3.SQLITE_DENY)
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        raw = list(db.execute("SELECT id,payload FROM jobs ORDER BY rowid"))
    finally:
        db.close()
    if metadata.get("authorization_sha256") != terminal[str(authorization)] or not raw:
        raise ValueError("Terminal V2 ledger/authority mismatch")
    jobs, summaries = {}, []
    for identity, payload in raw:
        if time.monotonic()-hashes.last_progress >= 2:
            hashes.report("validating V2 receipts", checked_jobs=len(jobs), jobs=len(raw), job=identity)
        job = audit.loads(payload)
        output = account / identity
        if (not isinstance(identity, str) or re.fullmatch("[0-9a-f]{32}", identity) is None or identity in jobs
                or job.get("id") != identity or job.get("output") != str(output)
                or job.get("authorization_sha256") != terminal[str(authorization)]
                or job.get("state") not in campaign.v2.base.FINAL
                or audit.read_json(output / "supervisor.json") != job):
            raise ValueError("V2 open job or terminal receipt/identity mismatch")
        request = audit.read_json(output / "request.json")
        if any(request.get(k) != job[k] for k in ("id", "output", "config", "quota", "sources",
                "fingerprint", "authorization_sha256", "runtime_cap_s")):
            raise ValueError("V2 request/ledger mismatch")
        fingerprint = hashlib.sha256(json.dumps(dict(config=job["config"], sources=job["sources"]), sort_keys=True).encode()).hexdigest()
        files = job["details"].get("files")
        if (job["fingerprint"] != fingerprint or not isinstance(files, dict) or "supervisor.json" in files
                or not {"request.json", "source.zip", "sourcezip.json"} <= files.keys()):
            raise ValueError("V2 frozen request/source seals missing")
        for name, digest in files.items():
            if preservation.get(str(output / audit.safe_name(name))) != audit.digest_value(digest):
                raise ValueError("Changed V2 artifact: " + name)
        actual = job.get("actual_resources")
        if actual != job["details"].get("actual_resources") or actual is not None and (
                set(actual) != set(campaign.v2.base.ZERO) or any(type(v) is not int or not 0 <= v <= job["quota"][k] for k, v in actual.items())):
            raise ValueError("V2 actual counters disagree; unknown work must remain unknown")
        audit.number(job["charged_runtime_s"], "unchanged V2 charge")
        jobs[identity] = job
        summaries.append({k: job.get(k) for k in ("id", "state", "charged_runtime_s", "runtime_cap_s", "actual_resources")})
    stop, hard = audit.read_json(account / "STOP.json"), audit.read_json(account / HARD_EVENT)
    last = jobs.get(TERMINAL_JOB, {})
    if (raw[-1][0] != TERMINAL_JOB or last.get("state") != "failed" or last.get("actual_resources") is not None
            or last.get("details", {}).get("failure_category") != "hard_stop" or hard.get("job") != TERMINAL_JOB
            or hard.get("schema") != "research_v2_hard_stop" or "supervision_lost" not in hard.get("reason", "")
            or stop.get("schema") != "research_v2_hard_stop" or stop.get("job") not in jobs or not stop.get("reason")):
        raise ValueError("Require genuine terminal V2 hard stop, unchanged unknown actuals and prior STOP")
    old = dict(pins=pins, preservation=preservation, terminal=terminal, inventory=inventory, account=str(account),
        jobs=summaries, charged_runtime_s=sum(j["charged_runtime_s"] for j in summaries),
        prior_grant=rules["approval"]["evidence"], inherited_pin_count=len(inherited), hashes=hashes)
    _verify_preservation(old)
    return old


def _publish(target, rules):
    """Exclusive complete publication; normal failures leave the fresh path retryable."""
    fd, temporary = tempfile.mkstemp(prefix=".research-v3-", dir=target.parent)
    staged = os.fstat(fd)
    published = False
    try:
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            json.dump(rules, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fchmod(stream.fileno(), 0o400)
            os.fsync(stream.fileno())
        os.link(temporary, target, follow_symlinks=False)  # No overwrite, even against another opener.
        published = True
        Path(temporary).unlink()
        parent = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    except BaseException:
        if published:
            try:
                current = target.lstat()
                if (current.st_dev, current.st_ino) == (staged.st_dev, staged.st_ino):
                    target.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        Path(temporary).unlink(missing_ok=True)


def prepare(base_commit, grant, capacity):
    """Publish only fresh canonical 0400 AUTH. Never create RUNS or touch old bytes."""
    target, runs = campaign.AUTH, campaign.RUNS
    archive.checked(target.parent, directory=True)
    archive.checked(runs.parent, directory=True)
    if (target != ROOT / "configs/macro2_research_mode_authorization_v3.json"
            or runs != ROOT / "outputs/macro2-research-mode-v3"):
        raise ValueError("Require canonical independent V3 AUTH/RUNS")
    if os.path.lexists(target) or os.path.lexists(runs):
        raise FileExistsError("ONE fresh V3 authorization/account; both paths must be absent")
    if not isinstance(grant, str) or not grant.strip():
        raise ValueError("Require Main's fresh exact Resource Authorization text")
    if not isinstance(capacity, dict) or not capacity:
        raise ValueError("Require Main's already-verified capacity evidence")
    capacity = json.loads(json.dumps(capacity, allow_nan=False))
    campaign.safety.gpu_uuid_key(capacity["gpu_uuid"])

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()

    hashes = _HistoryHashes()
    hashes.report("freezing current HEAD and source inventory", max_file_read_bytes=HISTORY_FILE_LIMIT)
    head = git("rev-parse", "--verify", "HEAD")
    if base_commit != head or re.fullmatch("[0-9a-f]{40}", head) is None:
        raise ValueError("Require full current HEAD; current source bytes are separately frozen")
    status = git("status", "--porcelain", "--untracked-files=all")
    sources = archive.source_inventory()
    if not sources or str(target.relative_to(ROOT)) in sources:
        raise ValueError("Require fresh current preauthorization source inventory")
    hashes.report("current source inventory frozen", source_files=len(sources))
    old = _old_preservation(hashes)
    if grant == old["prior_grant"]:
        raise ValueError("Historical V2 grant is not fresh V3 authorization")
    hashes.report("pinning NVML library bytes without loading/querying the driver")
    gpu_monitor = gpu_monitor_policy(capacity["gpu_uuid"])
    rules = dict(campaign.POLICY, authorization_id=campaign.AUTH_ID, worker_module=campaign.Supervisor.worker_module,
        worktree=str(ROOT), runs=str(runs.relative_to(ROOT)), quota_contract=contact.QUOTA_CONTRACT,
        quota_version=contact.QUOTA_VERSION, quota_formula=contact.QUOTA_FORMULA,
        config_defaults=contact.CONFIG_DEFAULTS, observation_contract=contact.OBSERVATION_CONTRACT,
        gpu_monitor=gpu_monitor, verified_capacity=capacity,
        native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
        bc_authorized=False, teacher_authorized=False, cloud_authorized=False, push_authorized=False,
        merge_authorized=False, cost_usd=0, prepared_at_utc=time.time(), hardware_readiness_passed=False,
        approval=dict(by="user", approved=True, evidence=grant,
            scope="ONE fresh independent Track A Research V3 account, 48 active hours / 172800 seconds. "
                "All startup, compilation, Native/GPU physics, training, evaluation, inference, rendering, "
                "videos, checkpointing and cleanup use the same account. Automatic normal checkpoint-job "
                "continuation is allowed. One worker, exclusive with Track B via shared GPU-UUID lock. "
                "No historical adoption, resumption, refund, credit or reset; unknown work is not zero. "
                "Every historical STOP, review, ledger, state, charge and output remains unchanged.",
            activation_required="Main integrates explicit V3 scientific authority routing and validates readiness. "
                "Preparation and CPU tests certify no GPU/physics/learned-policy/video result."),
        base_git_commit=head, base_git_status=status, base_source_inventory=sources,
        base_source_inventory_sha256=hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest(),
        old_account_sha256=old["pins"], research_v2_account_preservation_sha256=old["preservation"],
        research_v2_terminal_sha256=old["terminal"], old_account_evidence=dict(authorization_id=OLD_ID,
            permanently_stopped=True, terminal_job=TERMINAL_JOB, hard_event=HARD_EVENT,
            total_jobs=len(old["jobs"]), charged_runtime_s=old["charged_runtime_s"], jobs=old["jobs"],
            inherited_pin_count=old["inherited_pin_count"], account_file_count=len(old["inventory"]["files"]),
            original_stop_and_reviews_preserved=True, historical_qualification_inherited=False))
    _verify_preservation(old)
    hashes.report("rechecking current source inventory and HEAD")
    if (sources != archive.source_inventory() or head != git("rev-parse", "--verify", "HEAD")
            or status != git("status", "--porcelain", "--untracked-files=all")):
        raise ValueError("Current source inventory/HEAD changed during preparation")
    if os.path.lexists(runs):
        raise FileExistsError("Fresh V3 account appeared during preparation")
    hashes.report("publishing fresh authority only; no account or activation", target=str(target))
    _publish(target, rules)
    _verify_preservation(old)
    hashes.report("preparation complete; no account or activation", preservation_pins=len(old["pins"]))
    return rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--grant-evidence", required=True)
    parser.add_argument("--verified-capacity-json", required=True, type=Path)
    args = parser.parse_args(argv)
    rules = prepare(args.base_commit, args.grant_evidence, audit.read_json(args.verified_capacity_json))
    print(json.dumps(dict(authorization=str(campaign.AUTH), policy=rules["schema"],
        preservation_pins=len(rules["old_account_sha256"]), hardware_readiness_passed=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
