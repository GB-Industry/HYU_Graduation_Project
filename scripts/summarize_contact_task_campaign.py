#!/usr/bin/env python3
"""Standard-library, read-only contact-task campaign audit.

analyze() returns data without publishing. Only an explicit --output publishes to
a fresh direct ACCOUNT/analysis-* directory. Archived code is data, never loaded;
no application, supervisor, numerical backend, model or policy is instantiated.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import zipfile

if __package__:
    from .summarize_goal_conditioned_stage2 import (
        AuditError, Evidence, checked, digest_value, loads, no_sidecars, number,
        read_json, safe_name, sha256, source_archive, verify_hashes,
    )
else:
    from summarize_goal_conditioned_stage2 import (
        AuditError, Evidence, checked, digest_value, loads, no_sidecars, number,
        read_json, safe_name, sha256, source_archive, verify_hashes,
    )


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/macro2-task-driven-support-v1"
AUTH = ROOT / "configs/macro2_task_driven_support_authorization_v1.json"
AUTH_ID = "macro2-task-driven-support-v1"
QUOTA_CONTRACT = "task_driven_support_quota_v1"
QUOTA_VERSION = 1
COUNTERS = ("episodes", "evaluation", "teacher", "policy_decisions", "native_intervals", "optimizer_updates")
FINAL = {"succeeded", "failed", "cancelled", "uncertain"}
STATES = FINAL | {"reserved", "running"}
STOP_REASON = "Stage1 worker: Worker must not precreate supervisor.json"
QUOTA_FORMULA = dict(
    defaults=dict.fromkeys(COUNTERS, 0), pose_opt=dict(optimizer_updates="updates"),
    gpu_validate=dict(policy_decisions="32*decisions*nworld"),
    gpu_eval=dict(policy_decisions="8*decisions*nworld"),
    gpu_train=dict(policy_decisions="nworld*(updates*horizon+2*500)", optimizer_updates="4*updates"),
    native_qual=dict(episodes=1, native_intervals=30000, policy_decisions="decisions"), video_export={})
OPERATIONS = dict(author="pose_opt", edge_author="pose_opt", import_="pose_opt", export="pose_opt",
    select="pose_opt", monitor_probe="pose_opt", validate="gpu_validate", legacy_probe="gpu_validate",
    edge_gpu="gpu_validate", train="gpu_train", evaluate="gpu_eval", native="native_qual",
    edge_native="native_qual", video="video_export", legacy_video="video_export")
OPERATIONS["import"] = OPERATIONS.pop("import_")
PIN_GROUPS = ("old_account_sha256", "goal_conditioned_account_preservation_sha256", "goal_conditioned_terminal_sha256")
PEAKS = ("peak_total_rss_bytes", "peak_device_vram_bytes", "peak_gpu_temperature_c")
LIMIT_KEYS = ("aggregate_runtime_s", "per_job_runtime_s", "native_per_job_runtime_s", "max_native_intervals",
    "aggregate_cpu_tree_rss_bytes", "system_available_reserve_bytes", "gpu_vram_bytes",
    "gpu_capacity_reserve_bytes", "max_gpu_temperature_c", "max_workers", "max_gpus",
    "max_application_processes", "checkpoint_reserve_s", "cleanup_reserve_s", "sqlite_busy_deadline_s",
    "worker_startup_deadline_s", "max_nworld", "max_updates", "max_horizon", "max_decisions")


def quota(config):
    """Frozen local V1 arithmetic, not an inherited supervisor quota method."""
    if (config.get("quota_contract") != QUOTA_CONTRACT or type(config.get("quota_version")) is not int
            or config["quota_version"] != QUOTA_VERSION):
        raise AuditError("Require frozen contact-task quota identity/version")
    mode = config.get("mode")
    if mode not in QUOTA_FORMULA or OPERATIONS.get(config.get("operation")) != mode:
        raise AuditError("Unknown or mismatched contact-task operation/mode")
    for key in ("updates", "horizon", "decisions", "nworld"):
        number(config.get(key), "config " + key, integer=True)
    if not config["nworld"] or not config["horizon"]:
        raise AuditError("Require positive nworld/horizon")
    q = dict.fromkeys(COUNTERS, 0)
    if mode == "pose_opt":
        q["optimizer_updates"] = config["updates"]
    elif mode in ("gpu_validate", "gpu_eval"):
        q["policy_decisions"] = (32 if mode == "gpu_validate" else 8) * config["decisions"] * config["nworld"]
    elif mode == "gpu_train":
        q.update(policy_decisions=config["nworld"] * (config["updates"] * config["horizon"] + 2 * 500),
            optimizer_updates=4 * config["updates"])
    elif mode == "native_qual":
        q.update(episodes=1, native_intervals=30000, policy_decisions=config["decisions"])
    return q


def inventory(directory):
    """Bounded inventory of this job only; reject aliases, including directories."""
    files, directories, pending = [], [], [checked(directory, directory=True)]
    while pending:
        parent = pending.pop()
        for path in sorted(parent.iterdir()):
            if len(files) + len(directories) >= 4096:
                raise AuditError("Job inventory exceeds entry bound")
            name = str(path.relative_to(directory))
            safe_name(name)
            if path.is_dir():
                pending.append(checked(path, directory=True))
                directories.append(name)
            else:
                checked(path)
                files.append(name)
    return dict(files=sorted(files), directories=sorted(directories))


def verify_preservation(report):
    verify_hashes(report["historical_pins"])
    verify_hashes(report["preservation_sha256"])
    account = checked(report["account"], directory=True)
    for name, present in report["lifecycle_files_present"].items():
        path = account / name
        if (path.exists() or path.is_symlink()) != present:
            raise AuditError("Account lifecycle changed: " + name)
    for job, expected in report["job_inventories"].items():
        if inventory(account / job) != expected:
            raise AuditError("Job inventory changed: " + job)


def archived_diagnosis(account, job, parent, parent_receipt):
    """Check the relevant archived call chain with ASTs, without importing it."""
    paths = ("scripts/contact_task_worker.py", "scripts/contact_task_native.py", "scripts/stage1_campaign.py")
    trees, records = {}, []
    with zipfile.ZipFile(checked(account / job["id"] / "source.zip")) as archive:
        for path in paths:
            if path not in job["sources"]:
                return dict(proven=False, reason="archived call-chain source unavailable")
            text = archive.read(path).decode("utf-8")
            trees[path] = ast.parse(text)
    checks = (
        (paths[0], "_producer", "supervisor.integrity(job)"),
        (paths[0], "load_bank", "_producer(supervisor, c.get('bank_job'), ('pose_opt', 'gpu_validate'))"),
        (paths[1], "_load_bank", "load_bank(c, supervisor)"),
        (paths[1], "run", "_load_bank(c, supervisor)"),
        (paths[1], "run", "budget.charge('episodes')"),
        (paths[1], "run", "_backend()"),
        (paths[2], "integrity", "self.receipt_files(Path(job['output']), hashes=False)"),
        (paths[0], "_producer", "supervisor.get(identity)"),
    )
    for path, function, expression in checks:
        functions = [n for n in ast.walk(trees[path]) if isinstance(n, ast.FunctionDef) and n.name == function]
        calls = [n for f in functions for n in ast.walk(f) if isinstance(n, ast.Call) and ast.unparse(n) == expression]
        if len(functions) != 1 or len(calls) != 1:
            return dict(proven=False, reason="archived call chain differs", source=path, function=function)
        records.append(dict(source=path, sha256=job["sources"][path], function=function,
            line=calls[0].lineno, expression=expression))
    guards = [n for n in ast.walk(trees[paths[2]]) if isinstance(n, ast.FunctionDef) and n.name == "receipt_files"]
    guard = [n for f in guards for n in ast.walk(f) if isinstance(n, ast.If)
        and ast.unparse(n.test) == "path == directory / 'supervisor.json'"
        and any(isinstance(r, ast.Raise) and r.exc is not None
            and ast.unparse(r.exc) == "HardViolation('Worker must not precreate supervisor.json')" for r in n.body)]
    finalizers = [n for n in ast.walk(trees[paths[2]]) if isinstance(n, ast.FunctionDef) and n.name == "execute"]
    closes = [n for f in finalizers for n in ast.walk(f) if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute) and ast.unparse(n.func) == "self.close"]
    receipts = [n for f in finalizers for n in ast.walk(f) if isinstance(n, ast.Call)
        and ast.unparse(n) == "write_json(Path(live['output']) / 'supervisor.json', result)"]
    # closeout writes supervisor.json afterwards, so it cannot be in its own seal.
    proven = (len(guard) == len(closes) == len(receipts) == 1 and closes[0].lineno < receipts[0].lineno
        and records[3]["line"] < records[4]["line"] < records[5]["line"]
        and parent is not None and parent["state"] == "succeeded" and parent_receipt is not None
        and "bank.json" in parent.get("details", {}).get("files", {})
        and "supervisor.json" not in parent.get("details", {}).get("files", {})
        and parent["sources"].get(paths[2]) == job["sources"][paths[2]])
    return dict(proven=proven, classification="sealed_parent_passed_to_live_output_integrity_guard" if proven else "unproven",
        parent_job=parent["id"] if parent else None, parent_supervisor_identity_verified=parent_receipt is not None,
        parent_receipt_is_legitimate_post_finalization=proven, archived_evidence=records,
        before_episode_charge_and_model_setup=proven,
        guard_line=guard[0].lineno if guard else None,
        post_close_receipt_line=receipts[0].lineno if receipts else None,
        counter_receipt_substitute=False,
        note="The live-output guard remains valid. The producer helper misuses its context; this is not proof of worker precreation.",
        resumption_authorized=False)


def bank_report(evidence, job, result, pins):
    bank = evidence.json(job, "bank.json", required=True)
    if bank.get("schema") != "contact_task_bank_v1":
        raise AuditError("Require contact_task_bank_v1")
    model = evidence.path(job, "model.xml")
    if bank.get("model_xml_sha256") != sha256(model) or bank.get("layout", {}).get("id") != job["config"].get("layout_id"):
        raise AuditError("Bank layout/model binding mismatch")
    metadata = bank["fixture_metadata"]
    scene, starts, tasks = metadata["scene"], bank["starts"], bank["tasks"]
    regions = scene["contact_regions"]
    if (not isinstance(regions, list) or len({r["id"] for r in regions}) != len(regions)
            or not isinstance(starts, list) or not starts or len({s["id"] for s in starts}) != len(starts)
            or not isinstance(tasks, list) or len({t["id"] for t in tasks}) != len(tasks)):
        raise AuditError("Duplicate/invalid bank regions, starts or tasks")
    source = metadata.get("source_bank")
    matches = [name for name, digest in pins.items() if source and name.endswith("/" + safe_name(source))
        and digest == metadata.get("source_bank_sha256")]
    if len(matches) != 1:
        raise AuditError("Bank foundation lacks a unique historical byte pin")
    own = []
    for start in starts:
        own.append({k: start.get(k) for k in ("id", "split", "family", "role", "root_z_offset_m", "admission",
            "physical_validated", "physical_qualified")} | dict(root_position_m=start["qpos"][:3]))
    for task in tasks:
        context = task.get("context", {})
        if (task.get("schema") != "contact_task_v1"
                or context.get("model_sha256") != bank["model_xml_sha256"]
                or context.get("geometry_id") != bank["layout"]["geometry_id"]
                or task.get("source_contacts") != scene["start_configuration"]
                or task.get("target_hold") is not None and task["target_hold"] not in {r["id"] for r in regions}):
            raise AuditError("Bank task geometry/source binding mismatch")
    authoring = bank.get("authoring")
    if (authoring != result.get("authoring") or not isinstance(authoring, dict)
            or authoring.get("admitted_starts") != len(starts)):
        raise AuditError("Bank/result authoring receipt mismatch")
    actual = job.get("actual_resources", job.get("details", {}).get("actual_resources"))
    if actual is not None and authoring.get("optimizer_calls") != actual["optimizer_updates"]:
        raise AuditError("Bank static optimizer receipt mismatch")
    return dict(job=job["id"], bank_sha256=job["details"]["files"]["bank.json"], layout=bank["layout"],
        model_xml_sha256=bank["model_xml_sha256"], foundation=dict(path=matches[0], sha256=pins[matches[0]],
            scope="historical_cold_source_bytes_not_transferred_qualification"), starts=own, start_count=len(own),
        physical_qualified=bank.get("physical_qualified"), physical_validated=metadata.get("physical_validated"),
        result_physical_validated=result.get("physical_validated"), training_gate=result.get("training_gate"),
        authoring=authoring, tasks=tasks, contact_regions=regions, contact_region_count=len(regions),
        geometry_scope="recorded_actual_scene_geometry_only_not_mechanics_success_or_qualification",
        qualification_granted_by_analysis=False)


def analyze(account=RUNS, authorization=AUTH) -> dict:
    """Audit immutable SELECTs and saved bytes only; never writes or resumes."""
    account, authorization = checked(account, directory=True), checked(authorization)
    ledger = checked(account / "ledger.sqlite3")
    no_sidecars(ledger)
    preservation = {str(p): sha256(p) for p in (authorization, ledger)}
    rules = read_json(authorization)
    if (rules.get("authorization_id") != AUTH_ID or rules.get("quota_contract") != QUOTA_CONTRACT
            or type(rules.get("quota_version")) is not int or rules["quota_version"] != QUOTA_VERSION
            or rules.get("worker_module") != "scripts.contact_task_worker"
            or json.dumps(rules.get("quota_formula"), sort_keys=True) != json.dumps(QUOTA_FORMULA, sort_keys=True)):
        raise AuditError("Require exact contact-task authorization and frozen V1 quota formula")
    pins, pin_counts = {}, {}
    for group in PIN_GROUPS:
        own = rules.get(group)
        if not isinstance(own, dict) or not own:
            raise AuditError("Missing historical pin group: " + group)
        pin_counts[group] = len(own)
        for name, digest in own.items():
            if not Path(name).is_absolute() or str(checked(name)) != name:
                raise AuditError("Noncanonical historical pin")
            if pins.setdefault(name, digest_value(digest)) != digest:
                raise AuditError("Conflicting historical pins")
    verify_hashes(pins)
    # Exactly two SELECTs. No PRAGMA, transaction, mutable DB or supervisor API.
    db = sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in (
            sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ) else sqlite3.SQLITE_DENY)
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        raw = list(db.execute("SELECT id,payload FROM jobs ORDER BY rowid"))
    finally:
        db.close()
    if metadata.get("authorization_id") != AUTH_ID or metadata.get("authorization_sha256") != preservation[str(authorization)]:
        raise AuditError("Ledger authorization binding mismatch")
    lifecycle, presence = {}, {}
    for name in ("STOP.json", "CLOSED.json", "POLICY_SELECTED.json"):
        path = account / name
        presence[name] = path.exists() or path.is_symlink()
        if presence[name]:
            preservation[str(path)] = sha256(path)
            lifecycle[name] = read_json(path)
    stop = lifecycle.get("STOP.json")
    if metadata.get("halt") is not None and stop is None:
        raise AuditError("Ledger halt missing STOP")
    if stop is not None and (stop.get("schema") != "stage1_stop_v1" or not stop.get("reason")
            or metadata.get("halt") != stop["reason"]):
        raise AuditError("Ledger/STOP first-cause mismatch")
    if metadata.get("closed") is not None and lifecycle.get("CLOSED.json", {}).get("reason") != metadata["closed"]:
        raise AuditError("Ledger/closure mismatch")
    jobs, inventories, receipts, results, archives, rows, banks, holes = {}, {}, {}, {}, [], [], [], []
    evidence = Evidence(account, preservation)
    for identity, payload in raw:
        job = loads(payload)
        if (not isinstance(job, dict) or "/" in safe_name(identity) or identity in jobs or job.get("id") != identity
                or job.get("output") != str(account / identity) or job.get("state") not in STATES
                or job.get("authorization_sha256") != preservation[str(authorization)]):
            raise AuditError("Job identity/authority/state mismatch")
        config, details = job["config"], job.get("details", {})
        expected = quota(config)
        reserved = job.get("quota")
        if not isinstance(reserved, dict) or set(reserved) != set(COUNTERS):
            raise AuditError("Require all six quota counters")
        for key in COUNTERS:
            number(reserved[key], "reserved " + key, integer=True)
        if reserved != expected:
            raise AuditError("Reservation differs from frozen local formula")
        fingerprint = hashlib.sha256(json.dumps(dict(config=config, sources=job.get("sources")), sort_keys=True).encode()).hexdigest()
        if job.get("fingerprint") != fingerprint:
            raise AuditError("Job source/config fingerprint mismatch")
        number(job.get("charged_runtime_s"), "charged runtime")
        number(job.get("runtime_cap_s"), "runtime cap")
        directory = checked(account / identity, directory=True)
        inventories[identity] = inventory(directory)
        for name in inventories[identity]["files"]:
            path = directory / name
            preservation[str(path)] = sha256(path)
        files = details.get("files", {})
        if not isinstance(files, dict) or "supervisor.json" in files:
            raise AuditError("Invalid worker seal; final supervisor receipt cannot self-seal")
        for name, digest in files.items():
            path = directory / safe_name(name)
            if preservation.get(str(path)) != digest_value(digest):
                raise AuditError("Sealed artifact missing/changed: " + str(path))
        if not {"request.json", "source.zip", "sourcezip.json"} <= files.keys():
            raise AuditError("Missing request/source seals")
        if set(read_json(directory / "sourcezip.json")) != {"schema", "sha256", "sources"}:
            raise AuditError("Require exact long_stage2_sourcezip_v1 manifest fields")
        request = read_json(directory / "request.json")
        for key in ("id", "output", "config", "quota", "sources", "fingerprint", "authorization_sha256", "runtime_cap_s"):
            if request.get(key) != job.get(key):
                raise AuditError("Frozen request/ledger mismatch: " + key)
        receipt = None
        if "supervisor.json" in inventories[identity]["files"]:
            receipt = read_json(directory / "supervisor.json")
            required = {"id", "output", "state", "config", "quota", "sources", "fingerprint", "authorization_sha256",
                "details", "charged_runtime_s", "runtime_cap_s"}
            if not required <= receipt.keys() or any(key not in job or value != job[key] for key, value in receipt.items()):
                raise AuditError("Final supervisor receipt/ledger identity mismatch")
        else:
            holes.append(dict(job=identity, missing="supervisor.json", expected_hard_stop_hole=False))
        hard = bool(job.get("hard_limit") or details.get("hard_limit"))
        result = read_json(directory / "result.json") if "result.json" in files else None
        if job["state"] == "succeeded" and (hard or result is None):
            raise AuditError("Succeeded job lacks sealed result")
        if job["state"] in FINAL:
            for name in ("result.json", "failure.json"):
                if name not in inventories[identity]["files"] and (name == "result.json" or job["state"] == "failed"):
                    holes.append(dict(job=identity, missing=name, expected_hard_stop_hole=hard))
        archive, _ = source_archive(evidence, job)
        archives.append(archive)
        actuals = [(label, packet["actual_resources"]) for label, packet in (
            ("ledger", job), ("ledger.details", details), ("sealed_result", result if result and not hard else {}),
            ("final_supervisor", receipt or {})) if "actual_resources" in packet]
        if actuals and any(value != actuals[0][1] for _, value in actuals):
            raise AuditError("Conflicting actual resource receipts")
        actual = actuals[0][1] if actuals else None
        if actuals:
            if not isinstance(actual, dict) or set(actual) != set(COUNTERS):
                raise AuditError("Require all six actual resource counters")
            for key in COUNTERS:
                number(actual[key], "actual " + key, integer=True)
                if actual[key] > reserved[key]:
                    raise AuditError("Actual resource exceeds reservation")
        resource = {key: job.get(key) for key in PEAKS}
        for key, value in resource.items():
            if value is not None:
                number(value, key)
        rows.append(dict(id=identity, state=job["state"], mode=config["mode"], operation=config["operation"],
            config=config, quota=reserved, charged_runtime_s=job["charged_runtime_s"], runtime_cap_s=job["runtime_cap_s"],
            hard_limit=hard, reason=details.get("reason"), actual_resources=actual,
            actual_counter_sources=[label for label, _ in actuals], exposure_unknown=actual is None,
            worker_final_receipt_present="result.json" in inventories[identity]["files"],
            worker_final_receipt_trusted=result is not None and not hard,
            worker_final_receipt_status="sealed_trusted" if result is not None and not hard else
                "current_bytes_only" if "result.json" in inventories[identity]["files"] else "missing",
            supervisor_receipt_present=receipt is not None, supervisor_identity_verified=receipt is not None,
            supervisor_sha256=preservation.get(str(directory / "supervisor.json")),
            current_inventory=inventories[identity], sealed_files=files, resource_snapshots=resource,
            graphics_monitor=job.get("graphics_monitor"), monitor_context=job.get("monitor_context"),
            snapshot_scope="persisted_monitor_observations_not_live_host_checks",
            result=result, failure=read_json(directory / "failure.json") if "failure.json" in files else None))
        jobs[identity], receipts[identity], results[identity] = job, receipt, result
    if stop is not None:
        stopped = jobs.get(stop.get("job"))
        if stopped is None or not (stopped.get("hard_limit") or stopped.get("details", {}).get("hard_limit")):
            raise AuditError("STOP does not identify a hard-stopped ledger job")
        if stopped.get("details", {}).get("reason") != stop["reason"]:
            raise AuditError("STOP/job first-cause mismatch")
    diagnoses = []
    for row in rows:
        job = jobs[row["id"]]
        if row["operation"] == "author" and row["worker_final_receipt_trusted"]:
            banks.append(bank_report(evidence, job, results[job["id"]], pins))
        if row["mode"] == "native_qual" and row["hard_limit"] and row["reason"] == STOP_REASON:
            parent = jobs.get(job["config"].get("bank_job"))
            diagnosis = archived_diagnosis(account, job, parent, receipts.get(parent["id"]) if parent else None)
            diagnosis.update(job=job["id"], preserved_first_cause=stop["reason"] if stop else None)
            diagnoses.append(diagnosis)
    usage = {}
    for key in COUNTERS:
        unknown = [row["id"] for row in rows if row["actual_resources"] is None]
        known = sum(row["actual_resources"][key] for row in rows if row["actual_resources"] is not None)
        usage[key] = dict(reserved=sum(row["quota"][key] for row in rows), actual_known=known,
            actual_total=None if unknown else known, unknown_jobs=unknown)
    train = [row for row in rows if row["mode"] == "gpu_train"]
    native = [row for row in rows if row["mode"] == "native_qual"]
    static = [row for row in rows if row["mode"] == "pose_opt" and row["operation"] in ("author", "edge_author")]
    peaks = {key: dict(observed_max=max((row["resource_snapshots"][key] for row in rows
        if row["resource_snapshots"][key] is not None), default=None),
        observed_jobs=sum(row["resource_snapshots"][key] is not None for row in rows),
        unknown_jobs=[row["id"] for row in rows if row["resource_snapshots"][key] is None]) for key in PEAKS}
    geometry_deltas = []
    anchor = next((b for b in banks if b["layout"]["id"] == "movement_anchor"), None)
    if anchor:
        base = {r["id"]: r for r in anchor["contact_regions"]}
        for bank in banks:
            if bank is anchor:
                continue
            regions = {r["id"]: r for r in bank["contact_regions"]}
            deltas = {name: [regions[name]["position"][i] - base[name]["position"][i] for i in range(3)]
                for name in sorted(base.keys() & regions.keys())}
            geometry_deltas.append(dict(job=bank["job"], relative_to_job=anchor["job"], region_position_delta_m=deltas,
                hand_mean_height_delta_m=sum(deltas[k][2] for k in ("left_hand", "right_hand")) / 2,
                foot_span_ratio=(regions["right_foot"]["position"][0] - regions["left_foot"]["position"][0]) /
                    (base["right_foot"]["position"][0] - base["left_foot"]["position"][0]),
                scope="actual_saved_geometry_not_a_mechanical_success_claim"))
    report = dict(schema="contact_task_campaign_analysis_v1", account=str(account), authorization=str(authorization),
        authorization_id=AUTH_ID, authorization_sha256=preservation[str(authorization)], ledger_sha256=preservation[str(ledger)],
        quota_contract=QUOTA_CONTRACT, quota_version=QUOTA_VERSION, quota_formula=QUOTA_FORMULA,
        historical_pins=pins, historical_pin_groups=pin_counts, historical_pin_count=len(pins),
        preservation_sha256=preservation, lifecycle_files_present=presence, lifecycle=lifecycle, job_inventories=inventories,
        metadata=metadata, total_jobs=len(rows), jobs=rows, source_archives=archives, banks=banks,
        admitted_job_counts={mode: sum(row["mode"] == mode for row in rows) for mode in QUOTA_FORMULA if mode != "defaults"},
        evidence_holes=holes, stop_diagnoses=diagnoses, geometry_deltas=geometry_deltas,
        accounting=dict(charged_runtime_s=sum(row["charged_runtime_s"] for row in rows), counters=usage,
            halted=stop is not None, scope="persisted_charges_and_receipts_not_refunds_or_resumption_authority"),
        static_optimizer_updates=dict(actual_known=sum(row["actual_resources"]["optimizer_updates"] for row in static
            if row["actual_resources"] is not None), unknown_jobs=[row["id"] for row in static if row["actual_resources"] is None],
            scope="static_pose_authoring_not_PPO"),
        ppo=dict(admitted_jobs=len(train), optimizer_updates=0 if not train else None,
            RL_transitions=0 if not train else None, status="known_zero_no_gpu_train_admissions" if not train else "unverified_training_receipts",
            scope="this_account_only_not_historical_actor_exposure"),
        native=dict(actual_known_intervals=sum(row["actual_resources"]["native_intervals"] for row in native
            if row["actual_resources"] is not None), unknown_jobs=[row["id"] for row in native if row["actual_resources"] is None],
            actual_total_intervals=None if any(row["actual_resources"] is None for row in native) else
                sum(row["actual_resources"]["native_intervals"] for row in native),
            qualification_demonstrated=False),
        actor_status="unverified_snapshot_no_policy_loaded_or_qualified",
        camera_status="unverified_snapshot_no_camera_export_executed_by_analysis",
        resource_limits={key: rules.get(key) for key in LIMIT_KEYS}, resource_peaks=peaks,
        readiness=dict(training_continue_authorized=False, real_execution_resumption_supported=False,
            policy_selection_authorized=False, physical_qualification_granted=False,
            explanation="A helper fix would not clear the sticky STOP or authorize resumption."),
        limitations=["Missing counters/receipts remain unknown, not zero, even with a zero reservation.",
            "Ledger actual_resources receipts, including explicit zeros, are retained independently of missing worker results.",
            "Static optimizer calls are separate from PPO; static admission is not integrated mechanical or task success.",
            "The archived pre-episode call order explains the STOP but does not fabricate a Native counter receipt.",
            "Supervisor receipts are post-finalization current-byte observations bound to ledger identity, not self-sealed worker files.",
            "Resource peaks and actor/camera statuses are persisted snapshots, not live verification.",
            "Historical pins are byte-verified only; archived Python, models, policies and camera exporters never execute."])
    verify_preservation(report)
    return report


def write_analysis(report, output):
    """Publish exclusively after rechecking every input, never overwrite evidence."""
    account, output = checked(report["account"], directory=True), Path(output).absolute()
    if (output != output.resolve() or output.parent != account or not output.name.startswith("analysis-")
            or output.name == "analysis-" or output.exists() or output.is_symlink()
            or output.name in report["job_inventories"]):
        raise AuditError("Require a fresh direct ACCOUNT/analysis-* directory")
    verify_preservation(report)
    documents = {"report.json": json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"}
    for name, rows in (("jobs.csv", report["jobs"]), ("source.csv", report["source_archives"]),
            ("bank.csv", report["banks"]), ("limits.csv", [dict(limit=key, value=value)
                for key, value in report["resource_limits"].items()])):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)) or ["job"], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, (dict, list, tuple))
                else value for key, value in row.items()})
        documents[name] = stream.getvalue()
    output.mkdir()
    for name, content in documents.items():
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(content)
    verify_preservation(report)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", type=Path, default=RUNS)
    parser.add_argument("--authorization", type=Path, default=AUTH)
    parser.add_argument("--output", type=Path, help="Explicit fresh direct ACCOUNT/analysis-* publication directory")
    args = parser.parse_args(argv)
    try:
        report = analyze(args.account, args.authorization)
        if args.output is not None:
            write_analysis(report, args.output)
        print(json.dumps(dict(total_jobs=report["total_jobs"], ledger_sha256=report["ledger_sha256"],
            output=str(args.output) if args.output is not None else None), sort_keys=True))
    except (AuditError, OSError, ValueError, TypeError, KeyError, SyntaxError, sqlite3.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, "Contact-task analysis failed: " + str(exc) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
