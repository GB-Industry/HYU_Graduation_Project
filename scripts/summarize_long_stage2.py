#!/usr/bin/env python3
"""Stdlib-only audit of the permanently stopped long Stage2 campaign.

analyze() is read-only. Only an explicit write_analysis()/CLI call publishes a
new direct analysis-* directory. No archived source or checkpoint is executed.
"""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path, PurePosixPath
import sqlite3
import stat
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import summarize_stage2 as base

RUNS = ROOT / "outputs/macro2-stage2-long-v1"
AUTH = ROOT / "configs/macro2_stage2_long_authorization_v1.json"
AuditError = base.AuditError
DIRECTION_SCOPE = ("MEASURED_DIRECTION_DIAGNOSTIC: final minus initial pelvis world-X, "
    "LEFT_FOOT positive / RIGHT_FOOT negative, >=0.005 m. Endpoint diagnostic only; "
    "historical supportward objective only, not a universal climbing requirement; "
    "not retroactive continuous qualification, full release, or a naturalness judgment.")
OBJECTIVE_SCOPE = ("Historical force_only and later direction-qualified objectives are incompatible; "
    "do not pool them for promotion. Training tail states are not frozen episode qualification.")


def measured_direction(row):
    positions = [row.get(epoch + "_pelvis_position_m") for epoch in ("initial", "final")]
    known = row.get("target_foot") in base.FEET and all(
        isinstance(p, list) and len(p) == 3 and all(base.finite(x) for x in p) for p in positions)
    dx = positions[1][0] - positions[0][0] if known else None
    signed = dx * (1 if row["target_foot"] == "LEFT_FOOT" else -1) if known else None
    return dict(world_x_displacement_m=dx, supportward_displacement_m=signed,
        endpoint_supportward_ge_005m=signed >= .005 if known else None,
        scope=DIRECTION_SCOPE)


def _sealed(report, job, name, *, required=False):
    files = job.get("details", {}).get("files", {})
    path = Path(report["account"]) / job["id"] / name
    if (job.get("hard_limit") or job.get("details", {}).get("hard_limit")
            or name not in files or report["preservation_sha256"].get(str(path)) != files[name]):
        if required:
            raise AuditError("Missing trusted sealed artifact: " + str(path))
        return None
    return base.read_json(base.artifact_path(Path(report["account"]) / job["id"], name))


def _checkpoint(report, job, name, expected=None):
    if job["state"] != "succeeded" or job["config"]["mode"] != "gpu_train":
        raise AuditError("Checkpoint lacks a succeeded training producer")
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise AuditError("Invalid frozen checkpoint name")
    files = job["details"]["files"]
    state = files.get(name + "/state.npz")
    base.digest_value(state)
    path = Path(report["account"]) / job["id"] / name / "state.npz"
    if report["preservation_sha256"].get(str(path)) != state:
        raise AuditError("Missing trusted checkpoint state seal")
    manifest = _sealed(report, job, name + "/manifest.json", required=True)
    if manifest.get("state_sha256") != state or (expected is not None and expected != state):
        raise AuditError("Frozen checkpoint state binding mismatch")
    return dict(policy_job=job["id"], checkpoint=name, state_sha256=state,
        checkpoint_manifest_sha256=files[name + "/manifest.json"]), manifest


def _objective(contracts):
    reward = contracts.get("environment", {}).get("reward_spec", {})
    return "direction_qualified" if reward.get("goal_bonus_requires_direction") is True else "force_only"


def _measured(row, contracts, **context):
    force = base.task_success(row)
    objective = _objective(contracts)
    direction = measured_direction(row)
    continuous = all(base.finite(row.get(k)) for k in (
        "direction_window_s", "direction_displacement_m", "direction_displacement_applied_m")) and (
        row.get("direction_qualified") is True and row["direction_window_s"] >= .5 - 1e-6
        and row["direction_displacement_m"] >= .005 and row["direction_displacement_applied_m"] >= .005)
    return dict(row, **base.episode_metrics(row, contracts.get("motor_order", base.MOTOR_NAMES),
        stage1=context.get("arm") == "stage1"), **context,
        objective=objective, historical_force_success=force,
        recorded_objective_success=bool(force and (objective == "force_only" or continuous)),
        measured_direction=direction,
        movement_context_available=bool(row.get("movement_goal_sha256")),
        contextual_preparation_usefulness=("requires_goal_conditioned_phase_evidence" if row.get("movement_goal_sha256")
            else "unassessed_without_recorded_preparation_goal"),
        contextual_naturalness="not_inferred_from_pelvis_direction_or_arm_effort")


def _foot_summary(rows):
    out = {}
    for foot in base.FEET:
        own = [r for r in rows if r.get("target_foot") == foot]
        values = [r["measured_direction"]["supportward_displacement_m"] for r in own
            if r["measured_direction"]["supportward_displacement_m"] is not None]
        successful = [r["measured_direction"]["supportward_displacement_m"] for r in own
            if r["historical_force_success"] and r["measured_direction"]["supportward_displacement_m"] is not None]
        quality = {}
        for key in sorted({k for r in own for k in r if any(term in k for term in (
                "slip", "jerk", "saturation", "acceleration", "root_linear_speed", "root_angular_speed"))}):
            known = [r[key] for r in own if base.finite(r.get(key))]
            if known:
                quality[key] = dict(known_episodes=len(known), unknown_episodes=len(own)-len(known),
                    episode_mean=sum(known)/len(known), minimum=min(known), maximum=max(known))
        out[foot] = dict(base.summarize_rows(own),
            recorded_objective_successes=sum(r["recorded_objective_success"] for r in own),
            historical_force_successes=sum(r["historical_force_success"] for r in own),
            measured_direction_known=len(values),
            measured_direction_endpoint_passes=sum(r["measured_direction"]["endpoint_supportward_ge_005m"] is True for r in own),
            force_success_with_endpoint_direction=sum(r["historical_force_success"] and
                r["measured_direction"]["endpoint_supportward_ge_005m"] is True for r in own),
            supportward_displacement_min_m=min(values) if values else None,
            supportward_displacement_max_m=max(values) if values else None,
            force_success_supportward_displacement_min_m=min(successful) if successful else None,
            force_success_supportward_displacement_max_m=max(successful) if successful else None,
            quality_metrics=quality)
    return out


def verify_source_archive(report, job):
    """Hash every member without extraction or consulting today's source tree."""
    manifest = _sealed(report, job, "sourcezip.json", required=True)
    sources, files = job.get("sources"), job["details"]["files"]
    archive_path = Path(report["account"]) / job["id"] / "source.zip"
    if (not isinstance(sources, dict) or not sources
            or manifest.get("schema") != "long_stage2_sourcezip_v1"
            or manifest.get("sources") != sources
            or manifest.get("sha256") != files.get("source.zip")
            or report["preservation_sha256"].get(str(archive_path)) != files.get("source.zip")
            or "source.zip" not in files):
        raise AuditError("Source archive manifest/seal/inventory mismatch: " + job["id"])
    members = []
    try:
        with zipfile.ZipFile(base.checked(archive_path)) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if len(set(names)) != len(names) or set(names) != set(sources):
                raise AuditError("Source archive duplicate/missing/extra members: " + job["id"])
            for entry in sorted(entries, key=lambda e: e.filename):
                name = entry.filename
                path = PurePosixPath(name)
                kind = stat.S_IFMT(entry.external_attr >> 16)
                if (name in ("", ".") or path.is_absolute() or ".." in path.parts or str(path) != name
                        or "\\" in name or "\x00" in name or entry.is_dir()
                        or kind not in (0, stat.S_IFREG) or entry.flag_bits & 1):
                    raise AuditError("Unsafe source archive member: " + name)
                expected = base.digest_value(sources[name])
                with archive.open(entry) as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected:
                    raise AuditError("Source member hash mismatch: " + name)
                members.append(dict(path=name, sha256=actual, bytes=entry.file_size))
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise AuditError("Unreadable source archive: " + job["id"]) from exc
    return dict(job=job["id"], archive_sha256=files["source.zip"],
        manifest_sha256=files["sourcezip.json"], member_count=len(members),
        uncompressed_bytes=sum(m["bytes"] for m in members), members=members,
        scope="Exact per-job historical source bytes; no imports, extraction or live-source comparison")


def analyze(account=RUNS, authorization=AUTH):
    """Extend the old analyzer, retaining all its raw rows and conservative gates."""
    report = base.analyze(account, authorization)
    account = Path(report["account"])
    # Raw immutable ledger only: never normalize old configs through live quota code.
    db = sqlite3.connect((account / "ledger.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        raw = list(db.execute("SELECT id,payload FROM jobs ORDER BY rowid"))
    finally:
        db.close()
    jobs = [json.loads(payload) for _, payload in raw]
    if [j["id"] for j in jobs] != [j["id"] for j in report["jobs"]]:
        raise AuditError("Ledger changed during analysis")
    rules = base.read_json(authorization)
    by_id = {j["id"]: j for j in jobs}
    archives, receipts, frozen, frozen_rows, curves, controllers = [], {}, [], [], [], []
    admission_quotas, training_publications, standalone = [], [], []
    for job, own in zip(jobs, report["jobs"]):
        identity, config = job["id"], job["config"]
        archives.append(verify_source_archive(report, job))
        result = _sealed(report, job, "result.json") or {}
        receipts[identity] = result
        own.update(mode=config["mode"], operation=config.get("operation"),
            peak_gpu_temperature_c=job.get("peak_gpu_temperature_c"),
            graphics_monitor=job.get("graphics_monitor"), monitor_context=job.get("monitor_context"))
        if config["mode"] == "gpu_train":
            n, updates, horizon = (config.get(k) for k in ("nworld", "updates", "horizon"))
            if all(type(v) is int and v > 0 for v in (n, updates, horizon)):
                old = n * (updates * horizon + (updates // 64 + 1) * 500)
                new = n * (updates * horizon + (updates // 64 + 2) * 500)
                admission_quotas.append(dict(job=identity, nworld=n, updates=updates, horizon=horizon,
                    persisted_policy_decisions=job["quota"].get("policy_decisions"),
                    plus1_policy_decisions=old, plus2_policy_decisions=new, delta=new-old,
                    matches_plus1=job["quota"].get("policy_decisions") == old,
                    unversioned="quota_version" not in config))
            final = result.get("final_checkpoint")
            reference, manifest = _checkpoint(report, job, final) if final else (None, {})
            resume = None
            if config.get("checkpoint_job"):
                producer = by_id.get(config["checkpoint_job"])
                if not producer or producer["config"]["mode"] != "gpu_train":
                    raise AuditError("Resume lacks a sealed training producer")
                source, source_manifest = _checkpoint(report, producer, config.get("checkpoint"))
                resume = dict(source=source, exact_contracts=source_manifest.get("contracts") == result.get("contracts"),
                    parameter_transfer=result.get("curriculum", {}).get("parameter_transfer"))
            training_publications.append(dict(job=identity, state=job["state"],
                charged_runtime_s=job["charged_runtime_s"], runtime_cap_s=job["runtime_cap_s"],
                status=result.get("status"), cooperative_headroom_stop=result.get("cooperative_headroom_stop"),
                final_checkpoint=reference, resume=resume))
            contract = result.get("contracts", {})
            controller = contract.get("environment", {}).get("controller")
            if controller:
                controllers.append(dict(job=identity, artifact="result.json", controller=controller,
                    source_archive_sha256=archives[-1]["archive_sha256"], historical_sources=job["sources"]))
            validations = _sealed(report, job, "frozen-validations.json")
            seen_metrics = set()
            for index, sample in enumerate((validations or {}).get("validations", [])):
                reference, manifest = _checkpoint(report, job, sample.get("checkpoint"),
                    base.digest_value(sample.get("state_sha256")))
                if manifest.get("contracts") != result.get("contracts"):
                    raise AuditError("Frozen checkpoint/producer contracts mismatch")
                metrics_file = sample.get("metrics_file")
                packet = _sealed(report, job, metrics_file, required=True)
                if metrics_file in seen_metrics:
                    raise AuditError("Duplicate frozen metrics reference")
                seen_metrics.add(metrics_file)
                if sample.get("stats_adaptation") is not False or sample.get("optimizer_updates") != 0:
                    raise AuditError("Frozen evaluation adapted statistics or optimized")
                rows = [_measured(r, manifest.get("contracts", {}), job=identity, arm="ppo",
                    validation_index=index, checkpoint=reference["checkpoint"], phase=sample.get("split"),
                    metrics_file=metrics_file) for r in packet.get("metrics", [])]
                if any(r.get("target_foot") not in base.FEET for r in rows):
                    raise AuditError("Frozen evaluation missing target foot")
                per_foot = _foot_summary(rows)
                if {foot: dict(episodes=s["episodes"], successes=s["recorded_objective_successes"])
                        for foot, s in per_foot.items()} != sample.get("per_foot"):
                    raise AuditError("Frozen per-foot receipt/raw episode mismatch")
                controller = manifest.get("contracts", {}).get("environment", {}).get("controller", {})
                item = dict(job=identity, validation_index=index, frozen_checkpoint=reference,
                    objective=_objective(manifest.get("contracts", {})), controller=controller,
                    phase=sample.get("split"), task_goal=result.get("task_goal", config.get("task_goal")),
                    metrics_file=metrics_file, metrics_sha256=job["details"]["files"][metrics_file],
                    index_sha256=job["details"]["files"]["frozen-validations.json"],
                    raw_receipt=sample, per_foot=per_foot, scope=validations.get("scope"),
                    source_archive_sha256=archives[-1]["archive_sha256"])
                frozen.append(item)
                frozen_rows.extend(rows)
                for foot, summary in per_foot.items():
                    curves.append(dict(job=identity, checkpoint=reference["checkpoint"],
                        checkpoint_rollout=int(reference["checkpoint"].rsplit("-", 1)[-1]),
                        state_sha256=reference["state_sha256"], validation_index=index,
                        target_foot=foot, phase=item["phase"], task_goal=item["task_goal"],
                        controller_id=controller.get("id"), objective=item["objective"],
                        metrics_file=metrics_file, metrics_sha256=item["metrics_sha256"],
                        episodes=summary["episodes"], successes=summary["recorded_objective_successes"],
                        success_rate=summary["recorded_objective_successes"] / summary["episodes"] if summary["episodes"] else None,
                        historical_force_successes=summary["historical_force_successes"],
                        direction_endpoint_passes=summary["measured_direction_endpoint_passes"],
                        quality_metrics=dict(effort=summary["metrics"], motion=summary["quality_metrics"])))
        evaluation = _sealed(report, job, "evaluation.json")
        if config["mode"] == "gpu_eval" and evaluation:
            contract = evaluation.get("contracts", {})
            rows = [_measured(r, contract, job=identity, arm=arm)
                for arm, episodes in evaluation.get("arms", {}).items() for r in episodes]
            standalone.append(dict(job=identity, objective=_objective(contract),
                frozen_checkpoint=evaluation["frozen_checkpoint"], controller=evaluation.get("controller"),
                comparator_bindings={key: evaluation.get(key) for key in ("arm_abis", "previous_stage2_baseline",
                    "stage1_baseline", "positive_control_policy")},
                arms={arm: _foot_summary([r for r in rows if r["arm"] == arm])
                    for arm in evaluation["arms"]}, episodes=rows,
                scope="Matched standalone comparators; force relief is not a bilateral task/naturalness win"))
        q = _sealed(report, job, "qualification.json")
        if q and q.get("controller"):
            controllers.append(dict(job=identity, artifact="qualification.json", controller=q["controller"],
                source_archive_sha256=archives[-1]["archive_sha256"], historical_sources=job["sources"]))

    reason = report["stop"]["reason"]
    quota_failure = "Invalid persisted Stage1 job identity/config/quota" in reason
    stop_time = report["stop"].get("at_utc")
    reservation_times = [j.get("reserved_at_utc") for j in jobs]
    no_new = (report["stop"].get("job", "missing") is None and base.finite(stop_time)
        and all(base.finite(t) and t < stop_time for t in reservation_times))
    report.update(schema="long_stage2_stopped_evidence_analysis_v1",
        base_analysis_source_sha256=report["analysis_source_sha256"],
        analysis_source_sha256=base.sha256(Path(__file__).resolve()), raw_jobs=jobs, raw_results=receipts,
        source_archive_verification=dict(archives_verified=len(archives),
            members_verified=sum(a["member_count"] for a in archives), archives=archives),
        admission_failure=dict(reason=reason, stop_job=report["stop"].get("job"),
            metadata_halt_present="halt" in report["metadata"],
            invalid_persisted_quota=quota_failure, no_job_admitted_at_failure=no_new,
            reservation_rollback=dict(new_records=0, new_charged_runtime_s=0,
                new_open_jobs=0, new_uncertain_jobs=0) if no_new else None,
            quota_reconstruction=admission_quotas,
            diagnosis=("Unversioned live quota formula drift +1 -> +2 revalidated persisted reservations; "
                "the extra frozen validation adds nworld*500 decisions. Admission failed before launch."
                if quota_failure and no_new and any(q["unversioned"] and q["matches_plus1"] for q in admission_quotas)
                else "See the intact STOP reason; quota-drift diagnosis is not established for this fixture."),
            future_fix="Persist a versioned quota/source_epoch contract prospectively; never remeter history or clear STOP.",
            cap_exhausted=report["accounting"]["unspent_nominal_seconds"] <= 0
                if report["accounting"]["unspent_nominal_seconds"] is not None else None,
            halt_blocks_all_work=True),
        resource_limits={k: rules.get(k) for k in ("aggregate_cpu_tree_rss_bytes", "gpu_vram_bytes",
            "system_available_reserve_bytes", "max_gpu_temperature_c", "checkpoint_reserve_s")},
        peak_gpu_temperature_c=max((j["peak_gpu_temperature_c"] for j in jobs
            if base.finite(j.get("peak_gpu_temperature_c"))), default=None),
        training_publications=training_publications, standalone_evaluations=standalone,
        frozen_evaluations=frozen, frozen_evaluation_episodes=frozen_rows, frozen_evaluation_curves=curves,
        sealed_controllers=controllers, objective_scope=OBJECTIVE_SCOPE,
        measured_direction_scope=DIRECTION_SCOPE)
    report["training_totals"]["rollout_scopes"] = report["training_totals"]["cycles"]

    # Preserve standalone references, but never rank incompatible objectives together.
    references = [dict(item["frozen_checkpoint"], job=item["job"], objective=item["objective"],
        controller=item["controller"], per_foot=item["per_foot"], metrics_file=item["metrics_file"],
        metrics_sha256=item["metrics_sha256"], reference_scope="frozen_diagnostic_only_not_qualified_selection")
        for item in frozen]
    right = [r for r in references if r["objective"] == "direction_qualified"
        and r["per_foot"]["RIGHT_FOOT"]["episodes"]]
    strongest_right = max(right, key=lambda r: (
        r["per_foot"]["RIGHT_FOOT"]["recorded_objective_successes"] / r["per_foot"]["RIGHT_FOOT"]["episodes"],
        r["per_foot"]["LEFT_FOOT"]["recorded_objective_successes"]), default=None)
    report["retained_policy"].update(frozen_diagnostic_references=references,
        strongest_right_direction_observed=strongest_right, objective_scope=OBJECTIVE_SCOPE,
        bilateral_task_demonstrated=False, naturalness_win_demonstrated=False)
    native_rows = []
    for job in jobs:
        if job["config"]["mode"] != "native_qual":
            continue
        q = _sealed(report, job, "qualification.json") or receipts[job["id"]]
        native_rows.append(dict(job=job["id"], raw_qualification=q,
            target_foot=q.get("target_foot"), physical_valid=q.get("physical_valid"),
            max_unload_window_s=q.get("max_unload_s"),
            integrated_intervals=q.get("integrated_intervals"),
            closed_loop_policy_inference=q.get("closed_loop_policy_inference") is True))
    controls = []
    for q in report["qualifications"]:
        if q["task_goal"] == "unload":
            controls.append(dict(job=q["job"], per_foot=q["per_foot"],
                status="VERIFIED_CONTROL_COMPARATOR" if q["actual_positive"]["episodes"] and
                    q["actual_positive"]["strict_successes"] == q["actual_positive"]["episodes"] else "CONTROL_FAILURE_OR_PARTIAL",
                PPO_evidence=False, raw_qualifications=q["raw_qualifications"]))
    report.update(native_episode_audits=native_rows, unload_control_comparators=controls,
        training_task_counts={goal: sum(j["config"]["mode"] == "gpu_train" and
            j["config"].get("task_goal") == goal for j in jobs) for goal in ("redistribution", "unload")},
        layout_execution=dict(trained_geometry_ids=report["trained_geometry_ids"],
            trained_layout_ids=sorted({j["config"]["layout_id"] for j in jobs if j["config"]["mode"] == "gpu_train"}),
            qualification_attempts=[dict(job=j["id"], layout_id=j["config"].get("layout_id"),
                layout_seed=j["config"].get("layout_seed"), training_gate=q["training_gate"],
                source_heldout_kind=q["source_heldout_kind"], actual_source=q["actual_source"])
                for q in report["qualifications"] for j in jobs if j["id"] == q["job"]],
            randomized_training_jobs=[j["id"] for j in jobs if j["config"]["mode"] == "gpu_train"
                and j["config"].get("layout_seed") is not None],
            randomized_geometry_jobs=[j["id"] for j in jobs if j["config"].get("layout_seed") is not None],
            whole_layout_policy_test_jobs=report["test_evaluation_jobs"]),
        post_halt_source_scope=dict(canonicalization_and_parameter_transfer=
            "OBSERVED_NOT_QUALIFIED" if any(c["controller"].get("observation_reflection")
                for c in controllers) else "UNEXECUTED",
            scope="V6 canonicalization/parameter transfer is source-only unless sealed execution is present. "
                "The stopped admission is not an executed solution. Current source never relabels archived V2/V5 jobs."),
        readiness=dict(stage3_ready=False, training_continue_authorized=False, policy_selection_authorized=False,
            full_release_PPO_demonstrated=False, native_conformance_demonstrated=False,
            scope="This permanently stopped campaign cannot become ready through report claims or source changes."))
    report["limitations"].extend([DIRECTION_SCOPE, OBJECTIVE_SCOPE,
        "Source-only Native PHYSD3 is not execution evidence. Executed KD/filter negative controls are not causal proof of a failure mechanism.",
        "GPU contact-free positive controls are control comparators, not a trained full-unload PPO actor."])
    base.verify_preservation(report)
    return report


def frozen_evaluation_svg(rows):
    """Arithmetic-only curves, split by objective, foot, phase, task and controller."""
    keys = sorted({(r["objective"], r["target_foot"], str(r["phase"]), str(r["task_goal"]),
        str(r["controller_id"])) for r in rows})
    height = 75 + 210 * max(1, len(keys))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}">',
        f'<rect width="1200" height="{height}" fill="white"/>',
        '<text x="35" y="25" font-family="monospace">Frozen episodes only; force_only != direction_qualified; no pooled promotion</text>']
    if not keys:
        svg.append('<text x="35" y="55">No sealed frozen evaluations</text>')
    for index, key in enumerate(keys):
        top = 65 + 210 * index
        label = " | ".join(key)
        svg.append(f'<text x="35" y="{top}" font-family="monospace" font-size="11">{escape(label)}</text>')
        svg.append(f'<path d="M65 {top+15} V{top+155} H1140" fill="none" stroke="#aaaaaa"/>')
        own = [r for r in rows if (r["objective"], r["target_foot"], str(r["phase"]), str(r["task_goal"]),
            str(r["controller_id"])) == key]
        lo = min(r["checkpoint_rollout"] for r in own)
        hi = max(r["checkpoint_rollout"] for r in own)
        for job in sorted({r["job"] for r in own}):
            segment = []
            for row in sorted([r for r in own if r["job"] == job], key=lambda r: r["checkpoint_rollout"]):
                rate = row["success_rate"]
                if not base.finite(rate):
                    segment.append(None)
                    continue
                x = 65 + 1075 * (row["checkpoint_rollout"]-lo) / max(1, hi-lo)
                y = top + 155 - 130 * rate
                segment.append(f"{x:.3f},{y:.3f}")
                svg.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3" fill="#245e87"><title>{escape(job)} {row["successes"]}/{row["episodes"]}</title></circle>')
            points = []
            for value in [*segment, None]:
                if value is not None:
                    points.append(value)
                elif points:
                    svg.append(f'<polyline data-job="{escape(job, quote=True)}" data-objective="{escape(key[0], quote=True)}" points="{" ".join(points)}" fill="none" stroke="#245e87"/>')
                    points = []
        svg.append(f'<text x="65" y="{top+180}" font-family="monospace">Checkpoint rollout {lo}..{hi}; y=successes/all saved episodes, 0..1</text>')
    return "\n".join([*svg, '</svg>', ''])


def write_analysis(report, output):
    """Explicit publication only; reuse the base exclusive-directory writer."""
    svg = frozen_evaluation_svg(report["frozen_evaluation_curves"])
    output = base.write_analysis(report, output)
    base.write_csv(output / "frozen-evaluation-curves.csv", report["frozen_evaluation_curves"],
        ("job", "checkpoint", "target_foot", "phase", "task_goal", "controller_id", "objective"))
    with (output / "frozen-evaluation-curves.svg").open("x", encoding="utf-8") as stream:
        stream.write(svg)
    base.verify_preservation(report)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", "--directory", type=Path, default=RUNS)
    parser.add_argument("--authorization", type=Path, default=AUTH)
    parser.add_argument("--output", type=Path, help="New direct analysis-* directory (default: ACCOUNT/analysis-v1)")
    args = parser.parse_args(argv)
    try:
        report = analyze(args.account, args.authorization)
        output = write_analysis(report, args.output or args.account / "analysis-v1")
    except (AuditError, OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, "Long Stage2 analysis failed: " + str(exc) + "\n")
    print(json.dumps(dict(output=str(output), total_jobs=report["total_jobs"],
        charged_runtime_s=report["charged_runtime_s"], ledger_sha256=report["ledger_sha256"],
        stop_sha256=report["stop_sha256"], stage3_ready=False), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
