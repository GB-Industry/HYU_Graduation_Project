#!/usr/bin/env python3
"""Offline policy preflight and the exclusive, already-sealed v3 bootstrap.

Call only after the consolidated clean commit and CPU readiness. Capacity and
test results are supplied evidence, not checks performed here. Executables are
hashed/stat'ed, never run; historical ZIP members are data, never imported.
production_policy() now describes prospective strict_process_tree_v2 only; it
does not reopen v3, authorize a new account, or establish hardware readiness.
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
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import stable_contact_task_campaign as campaign
from scripts import process_supervision as process
from scripts.process_gpu_telemetry import gpu_monitor_policy
from scripts import summarize_contact_task_campaign as audit

stage = campaign.stage
GRANT_BASE = "03fe1a9"
OLD_ID = "macro2-autonomous-task-support-v2"
OLD_PIN_COUNT, OLD_JOB_COUNT, OLD_RECEIPT_FILE_COUNT = 8041, 21, 902
OLD_FAILED_JOB = "c8e958c351b746d2b76e1a088fd7efdf"
OLD_TERMINAL_SHA256 = {
    "ledger.sqlite3": "00cd9d4a1cae8f74bd02eb50f21328b6eac6dc0896c03ae3bf659d76e835e497",
    "STOP.json": "a4af89cd971a6c84e6ed396a178b8b9b5ca916d10b7df436d34113d8f1b5ab67",
    "authorization": "05f4d82ca38a6c2a06a58af798b5b3c56e630c14186254ac5e4ef4d364a5e1ff",
}
FFMPEG = Path("/home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/lib/python3.12/site-packages/"
    "imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
NVLINK = Path("/usr/local/cuda/bin/nvlink")


def production_policy():
    """Return preflight-validated exact production pins, without tool execution."""
    tools, grouped = {}, {}
    modes, phases = list(stage.MODES), list(process.PHASES)
    runtime, native = str(stage.RUNTIME), str(stage.NATIVE)
    script = str(ROOT / "scripts/stable_contact_task_campaign.py")

    def add(name, path, role, commands, allowed_modes=modes, allowed_phases=phases, *, aliases=()):
        rules = [dict(modes=list(allowed_modes), phases=list(allowed_phases), argv=argv) for argv in commands]
        key = (str(Path(path).resolve()), role)
        if key in grouped:
            for rule in rules:
                if rule not in tools[grouped[key]]["rules"]:
                    tools[grouped[key]]["rules"].append(rule)
        else:
            tools[name] = process.tool_pin(path, role, rules, aliases=aliases)
            grouped[key] = name

    add("launcher", runtime, "launcher", [[runtime, "-B", str(ROOT / "scripts/run_stable_contact_task_campaign.py")]])
    for name, executable in (("worker", runtime), ("native_worker", native)):
        add(name, executable, "worker", [[executable, "-B", script, "--worker", "{request}"]])
    add("guardian", runtime, "guardian", [[runtime, "-B", script, "--watch", "{job}",
        "--directory", "{directory}", "--authorization", "{authorization}", "--owned", "{owned}"]])
    add("tracer", "/usr/bin/strace", "tracer", [])
    add("query", "/usr/bin/nvidia-smi", "query", [["/usr/bin/nvidia-smi",
        "--query-gpu=memory.used,memory.total,memory.free,temperature.gpu,"
        "ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total",
        "--format=csv,noheader,nounits"]])
    cuda = ROOT / ".venv/lib/python3.12/site-packages/nvidia/cuda_nvcc"
    ptxas = str(cuda / "bin/ptxas")
    add("ptxas", ptxas, "compiler", [[ptxas, "--version"],
        [ptxas, {"output_path": True}, "-o", {"output_path": True}, "-arch=sm_75", "--warn-on-spills"]],
        ["gpu_validate", "gpu_train", "gpu_eval"], ["compile", "run"])
    # Warp initializes its CPU descriptor with platform.processor(), whose Linux
    # implementation performs exactly this bounded, read-only runtime query.
    add("uname", "/usr/bin/uname", "runtime", [["uname", "-p"]],
        ["gpu_validate", "gpu_train", "gpu_eval"], ["compile", "run"])
    # Upstream CUDA-root discovery may use this exact installed alias even when
    # CUDA_ROOT/PATH select the package NVCC tree. No linking command is allowed.
    nvlink = str(NVLINK)
    add("nvlink_version", nvlink, "runtime", [[nvlink, "--version"]],
        ["gpu_validate", "gpu_train", "gpu_eval"], ["compile", "run"], aliases=[nvlink])
    views = ("behind_climber", "rear_oblique", "side")
    videos = {"one_of": ["{output}/" + name for name in
        ("comparison.mp4", "learned-only.mp4", *(view + "-comparison.mp4" for view in views))]}
    encoder, probe = str(FFMPEG), "/usr/bin/ffprobe"
    video_phases = ["encode", "probe"]
    add("ffmpeg", encoder, "encoder", [[encoder, "-version"],
        [encoder, "-n", "-threads", "1", "-f", "rawvideo", "-vcodec", "rawvideo", "-s",
            {"one_of": [str(width) + "x540" for width in (480, 960, 1440, 1920)]},
            "-pix_fmt", "rgb24", "-r", "30", "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-v", "error", "-threads", "1", "-filter_threads", "1", "-filter_complex_threads", "1", videos],
        [encoder, "-nostdin", "-n", "-v", "error", "-threads", "1", "-i",
            {"one_of": ["{output}/" + view + "-comparison.mp4" for view in views]}, "-map", "0:v:0", "-an", "-vf",
            {"frame_select": [0, 359]}, "-vsync", "0", "-frames:v", "1", "-c:v", "png", "-threads", "1",
            "-filter_threads", "1", "-filter_complex_threads", "1", {"output_path_suffix": ".png"}]],
        ["video_export"], video_phases)
    add("ffprobe", probe, "probe", [[probe, "-version"], [probe, "-v", "error", "-threads", "1", "-count_frames",
        "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,duration",
        "-of", "json", videos]], ["video_export"], video_phases)
    environment = dict(process.ENVIRONMENT, CUDA_ROOT=str(cuda), PATH="/usr/bin:/bin",
        TF_CPP_MIN_LOG_LEVEL="0", TF_CPP_MAX_VLOG_LEVEL="0", TF_CPP_VMODULE="")
    return process.validate_policy(process.supervision_policy(tools, environment))


def _old_preservation():
    """Two immutable SELECTs only. No historical Supervisor or v1 analyze()."""
    account = audit.checked(ROOT / "outputs" / OLD_ID, directory=True)
    authorization = ROOT / "configs/macro2_autonomous_task_support_authorization_v2.json"
    terminal = {str(authorization if name == "authorization" else account / name): digest
        for name, digest in OLD_TERMINAL_SHA256.items()}
    audit.verify_hashes(terminal)
    old = audit.read_json(authorization)
    pins = old.get("old_account_sha256")
    if (old.get("authorization_id") != OLD_ID or old.get("worker_module") != "scripts.autonomous_contact_task_worker"
            or not isinstance(pins, dict) or len(pins) != OLD_PIN_COUNT):
        raise ValueError("Require unchanged v2 identity and all 8041 historical pins")
    for name in pins:
        if not Path(name).is_absolute() or str(audit.checked(name)) != name:
            raise ValueError("Noncanonical historical pin")
    audit.verify_hashes(pins)
    inventory = audit.inventory(account)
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
            or stop.get("job") != OLD_FAILED_JOB or metadata.get("halt") != stop["reason"]
            or len(raw) != OLD_JOB_COUNT):
        raise ValueError("Require permanently STOPped 21-job v2 ledger/authority binding")
    jobs, sealed_count = [], 0
    for identity, payload in raw:
        job = audit.loads(payload)
        if (not isinstance(identity, str) or re.fullmatch("[0-9a-f]{32}", identity) is None
                or identity in {j["id"] for j in jobs} or not isinstance(job, dict) or job.get("id") != identity
                or job.get("output") != str(account / identity)
                or job.get("authorization_sha256") != terminal[str(authorization)]):
            raise ValueError("Old job identity/authority mismatch")
        details = job.get("details", {})
        hard = job.get("hard_limit") is True or details.get("hard_limit") is True
        failed = identity == OLD_FAILED_JOB
        if (job.get("state") != ("failed" if failed else "succeeded") or hard is not failed
                or failed and details.get("reason") != stop["reason"]):
            raise ValueError("Require exactly 20 successes and the one hard-failed STOP job")
        directory = account / identity
        receipt = audit.read_json(directory / "supervisor.json")
        required = {"id", "output", "state", "config", "quota", "sources", "fingerprint", "authorization_sha256",
            "details", "charged_runtime_s", "runtime_cap_s"}
        if not required <= receipt.keys() or any(key not in job or job[key] != value for key, value in receipt.items()):
            raise ValueError("Old supervisor receipt/ledger mismatch")
        config, sources = job["config"], job["sources"]
        quota = audit.quota(config)
        if (job["quota"] != quota or any(type(v) is not int for v in job["quota"].values())
                or job["fingerprint"] != hashlib.sha256(json.dumps(dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest()):
            raise ValueError("Old quota/source/config fingerprint mismatch")
        request = audit.read_json(directory / "request.json")
        for key in ("id", "output", "config", "quota", "sources", "fingerprint", "authorization_sha256", "runtime_cap_s"):
            if key not in request or request[key] != job[key]:
                raise ValueError("Old request/ledger mismatch: " + key)
        files = details.get("files")
        if (not isinstance(files, dict) or "supervisor.json" in files
                or not {"request.json", "source.zip", "sourcezip.json"} <= files.keys()
                or not failed and "result.json" not in files):
            raise ValueError("Missing old request/source/result seals")
        for name, digest in files.items():
            if preservation.get(str(directory / audit.safe_name(name))) != audit.digest_value(digest):
                raise ValueError("Old sealed artifact missing/changed: " + name)
        sealed_count += len(files)
        manifest = audit.read_json(directory / "sourcezip.json")
        if (set(manifest) != {"schema", "sha256", "sources"} or manifest["schema"] != "long_stage2_sourcezip_v1"
                or not isinstance(sources, dict) or not sources or manifest["sources"] != sources
                or manifest["sha256"] != preservation[str(directory / "source.zip")]):
            raise ValueError("Old source archive manifest mismatch")
        with zipfile.ZipFile(audit.checked(directory / "source.zip")) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if len(names) > 4096 or len(set(names)) != len(names) or set(names) != set(sources):
                raise ValueError("Old source archive duplicate/missing/extra members")
            if sum(entry.file_size for entry in entries) > 512 * 1024**2:
                raise ValueError("Old source archive exceeds byte bound")
            for entry in entries:
                name = audit.safe_name(entry.filename)
                if entry.is_dir() or entry.flag_bits & 1 or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG):
                    raise ValueError("Unsafe old source member")
                with archive.open(entry) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != audit.digest_value(sources[name]):
                        raise ValueError("Old source member hash mismatch")
        # A failed worker's current result is preserved but never a counter receipt.
        actuals = [packet["actual_resources"] for packet in (job, details, receipt) if "actual_resources" in packet]
        if actuals and any(value != actuals[0] for value in actuals):
            raise ValueError("Conflicting old actual resource receipts")
        actual = actuals[0] if actuals else None
        if actual is not None:
            if not isinstance(actual, dict) or set(actual) != set(quota):
                raise ValueError("Invalid old actual counters")
            for name, value in actual.items():
                audit.number(value, "old actual " + name, integer=True)
                if value > quota[name]:
                    raise ValueError("Old actual exceeds reservation")
        jobs.append(dict(id=identity, state=job["state"], hard_limit=hard, actual_resources=actual,
            worker_final_receipt_trusted=not failed, source_archive_final_sealed=not failed))
    if sealed_count != OLD_RECEIPT_FILE_COUNT or sum(j["hard_limit"] for j in jobs) != 1:
        raise ValueError("Require all 902 old receipt files and exactly one hard failure")
    flattened = dict(pins)
    for name, digest in preservation.items():
        if name in flattened and flattened[name] != digest:
            raise ValueError("Conflicting old preservation pin: " + name)
        flattened[name] = digest
    return dict(pins=flattened, preservation=preservation, terminal=terminal, inventory=inventory, jobs=jobs,
        account=str(account), sealed_file_count=sealed_count)


def prepare_authorization(base_commit, grant_evidence, *, verified_capacity, cpu_readiness_evidence):
    """Exclusively write canonical 0400 authority, never an account or readiness job.

    CPU evidence is a finite JSON object with passed=true, cpu_only=true,
    base_git_commit, base_source_inventory_sha256, nonempty test_source_sha256
    (relative tests/*.py -> inventoried hash), and a nonempty evidence string.
    Main supplies truthful results; this bootstrap verifies their source binding,
    not their execution. Hardware/production readiness remains pending.
    """
    target = campaign.AUTH
    stage.checked(target.parent, directory=True)
    stage.checked(campaign.RUNS.parent, directory=True)
    if os.path.lexists(target):
        raise FileExistsError("Never overwrite authorization: " + str(target))
    if os.path.lexists(campaign.RUNS):
        raise FileExistsError("Fresh account path must be absent: " + str(campaign.RUNS))
    if not isinstance(grant_evidence, str) or not grant_evidence.strip():
        raise ValueError("Require latest explicit user grant verbatim")
    for label, value in (("verified capacity", verified_capacity), ("CPU readiness evidence", cpu_readiness_evidence)):
        if not isinstance(value, dict) or not value:
            raise ValueError("Require nonempty " + label)
        json.dumps(value, allow_nan=False)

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
    sources = stage.source_inventory()
    if not isinstance(sources, dict) or not sources or str(target.relative_to(ROOT)) in sources:
        raise ValueError("Require nonempty preauthorization source inventory")
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
    cpu = cpu_readiness_evidence
    tests = cpu.get("test_source_sha256")
    if (cpu.get("passed") is not True or cpu.get("cpu_only") is not True or cpu.get("base_git_commit") != head
            or cpu.get("base_source_inventory_sha256") != source_digest
            or not isinstance(cpu.get("evidence"), str) or not cpu["evidence"].strip()
            or not isinstance(tests, dict) or not tests):
        raise ValueError("Require passed CPU readiness evidence bound to committed test sources")
    for name, digest in tests.items():
        if (not isinstance(name, str) or not name.startswith("tests/") or not name.endswith(".py")
                or audit.safe_name(name) != name or sources.get(name) != audit.digest_value(digest)
                or audit.sha256(ROOT / name) != digest):
            raise ValueError("CPU test source binding mismatch")
    old = _old_preservation()
    policy = production_policy()
    gpu_policy = gpu_monitor_policy(verified_capacity.get("gpu_uuid"))
    rules = dict(authorization_id=campaign.AUTH_ID, worker_module=campaign.Supervisor.worker_module,
        worktree=str(ROOT), runs=str(campaign.RUNS.relative_to(ROOT)), **campaign.RESOURCE_AUTHORITY,
        quota_contract=campaign.QUOTA_CONTRACT, quota_version=campaign.QUOTA_VERSION,
        quota_formula=campaign.QUOTA_FORMULA, config_defaults=campaign.CONFIG_DEFAULTS,
        observation_contract=campaign.OBSERVATION_CONTRACT, supervision_policy=policy, gpu_monitor=gpu_policy,
        native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
        bc_authorized=False, cloud_authorized=False, push_authorized=False, merge_authorized=False, cost_usd=0,
        prepared_at_utc=time.time(), verified_capacity=verified_capacity, cpu_readiness_evidence=cpu,
        approval=dict(by="user", approved=True, evidence=grant_evidence,
            scope="ONE fresh independent local campaign: 86400 aggregate active cleanup-inclusive seconds shared by "
                "all readiness, startup, compilation, physics, Native/GPU qualification, teacher-free PPO, evaluation, "
                "checkpointing, shutdown, authoring and video. No BC, cloud, paid execution, push or merge. "
                "All prior STOPs are permanent; no adoption, reset, refund or historical credit.",
            activation_required="Passed source-bound CPU evidence and verified capacity are prerequisites, not hardware "
                "qualification. The first hardware-backed startup/compile/evaluation/checkpoint/shutdown jobs must use "
                "this same fresh account and consume its active budget. No sustained PPO before fresh source-bound "
                "Native/GPU qualification AND production-path readiness. This bootstrap claims neither."),
        readiness=dict(status="pending_hardware_readiness", passed=False, hardware_backed=False, jobs=[],
            same_account_required=True, aggregate_budget_s=86400,
            required_stages=["startup", "compile", "evaluation", "checkpoint", "shutdown"],
            production_path_ready=False, native_qualified=False, gpu_qualified=False, sustained_ppo_ready=False),
        grant_base_git_commit=grant_base, base_git_commit=head, base_source_inventory_sha256=source_digest,
        base_source_inventory=sources, old_account_sha256=old["pins"],
        autonomous_task_account_preservation_sha256=old["preservation"], autonomous_task_terminal_sha256=old["terminal"],
        old_account_evidence=dict(authorization_id=OLD_ID, permanently_stopped=True, total_jobs=OLD_JOB_COUNT,
            sealed_file_count=old["sealed_file_count"], jobs=old["jobs"],
            scope="All current v2 files, including caches, supervisor receipts, unsealed results and extras, are byte pins. "
                "Failed-job missing actual counters remain unknown, not zero. Failed worker results and archives are "
                "untrusted data, never qualification or resumption authority."),
        source_bindings=dict(worker_module=campaign.Supervisor.worker_module, operations=campaign.contact.OPERATIONS,
            layouts=list(campaign.contact.LAYOUTS),
            inventory="Inventory precedes authorization; reservations bind generated authority too. Never edit sources "
                "while ANY reservation is open. Revisions only between closed jobs require fresh source-bound physical "
                "qualification. Accounting, quota interpretation and integrity stay fixed for the account lifetime.",
            preservation="All 8041 prior flat pins plus ALL current v2 account files and terminal authority/ledger/STOP. "
                "Archived sources are data only, never executed or imported. Historical accounts remain permanently STOPped.",
            evidence="CPU fixtures, capacity snapshots and tool preflight hashes establish no hardware, physical, learned, "
                "decoded/inspected-frame or production-readiness result."),
        contract="Exact contact v1 resource authority and task_driven_support_quota_v1 integer version 1. "
            "One serial GPU worker; two application processes total: worker plus one serial helper, never widened. "
            "Ordinary training 3600..10800 seconds, default 7200; Native <=1800 seconds. "
            "8 GiB tree RSS plus 8 GiB available reserve; stricter cgroups win. 5 GiB total-device VRAM plus 1 GiB free. "
            "Hard STOP at >=83 C; publication/cleanup reserves 360/5 seconds. First hard STOP is sticky.")
    audit.verify_hashes(old["pins"])
    if audit.inventory(old["account"]) != old["inventory"]:
        raise ValueError("Old account inventory changed during preparation")
    process.validate_policy(policy)
    if (sources != stage.source_inventory() or head != git("rev-parse", "--verify", "HEAD")
            or git("status", "--porcelain", "--untracked-files=all")):
        raise ValueError("Committed HEAD/source inventory changed during preparation")
    if os.path.lexists(campaign.RUNS):
        raise FileExistsError("Fresh account appeared during preparation")
    stage.write_json(target, rules, readonly=True)
    return rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True, help="Full clean HEAD descendant of 03fe1a9")
    parser.add_argument("--grant-evidence", required=True, help="Latest explicit user grant, verbatim")
    parser.add_argument("--verified-capacity-json", required=True, type=Path)
    parser.add_argument("--cpu-readiness-evidence-json", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        rules = prepare_authorization(args.base_commit, args.grant_evidence,
            verified_capacity=audit.read_json(args.verified_capacity_json),
            cpu_readiness_evidence=audit.read_json(args.cpu_readiness_evidence_json))
    except (OSError, ValueError, KeyError, TypeError, stage.HardViolation, sqlite3.Error,
            subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        parser.exit(1, "Authorization preparation failed: " + str(exc) + "\n")
    print(json.dumps(dict(authorization=str(campaign.AUTH), base_git_commit=rules["base_git_commit"],
        base_source_inventory_sha256=rules["base_source_inventory_sha256"],
        preservation_pins=len(rules["old_account_sha256"]), hardware_readiness_passed=False), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
