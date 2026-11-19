"""Zero-work Research V2 adoption of one sealed diagnostic physical model."""
from pathlib import Path

from scripts import contact_task_worker as w
from scripts.research_import import (ZERO, REVIEWED_REWARD_BRIDGES, REVIEWED_TARGET_BRIDGES,
    REVIEWED_PROGRESSION_BRIDGES, REVIEWED_PROGRESSION_SOURCES, _authority)


def _proof(supervisor, identity, mode, names):
    job = w._producer(supervisor, identity, (mode,), names)
    if (job.get("authorization_sha256") != supervisor._authorization_sha256
            or job.get("details", {}).get("failure_category") == "hard_stop"):
        raise ValueError("Adoption requires actual same-account proofs without hard stops")
    return job, dict(job=identity, authorization_sha256=job["authorization_sha256"],
        fingerprint=job["fingerprint"], files={n: job["details"]["files"][n]
            for n in (*names, "source.zip", "sourcezip.json", "result.json")})


def evidence(supervisor):
    """Authenticate historical motivation, never turn it into current admission."""
    _authority(supervisor)
    w._own_jobs(supervisor)
    contact = w._pure().contact
    _proof(supervisor, contact.PARENT_JOB, "pose_opt", ("bank.json",))
    author, author_ref = _proof(supervisor, contact.DIAGNOSTIC_AUTHOR, "pose_opt", ("bank.json", "model.xml"))
    ac = author["config"]
    if (ac.get("operation") != "author" or ac.get("phase") != contact.PHASE
            or ac.get("contact_impratio") != 100 or ac.get("updates") != 0 or ac.get("decisions") != 0):
        raise ValueError("Adoption requires the sealed impratio100 diagnostic author")
    bank = w.load_bank(ac | dict(operation="validate", bank_job=author["id"]), supervisor)
    if author_ref["files"]["model.xml"] != bank["model_xml_sha256"]:
        raise ValueError("Diagnostic author model seal mismatch")
    gpu, gpu_ref = _proof(supervisor, contact.DIAGNOSTIC_GPU, "gpu_validate",
        ("qualification.json", "validated-bank.json", "model.xml", "traces.npz"))
    gc = gpu["config"]
    if (gc.get("operation") != "validate" or gc.get("phase") != contact.PHASE
            or gc.get("bank_job") != author["id"] or gc.get("controller") != "task_space_stance"
            or gc.get("nworld") != 6 or gc.get("updates") != 0 or gc.get("horizon_s") != w.HORIZON):
        raise ValueError("Require the full six-world diagnostic GPU proof")
    if w._digest(w.load_bank(gc | dict(bank_job=gpu["id"]), supervisor)) != w._digest(bank):
        raise ValueError("Diagnostic GPU bank differs from author")
    # Unchanged physics/learner/locks stay exact. Reviewed opt-in owners are
    # historical here; fresh standard qualification must use ALL current hashes.
    reviewed = {"scripts/contact_task_worker.py", "scripts/contact_task_native.py",
        "src/boulder_v1/gpu_contact_task_env.py", "src/boulder_v1/contact_task_brake.py",
        "src/boulder_v1/contact_task_stance.py", "src/boulder_v1/contact_task_contact.py",
        "src/boulder_v1/contact_task_edge.py"}
    reward_helper = "src/boulder_v1/contact_task_reward.py"
    current = w._physical_sources()
    edge_helper = "src/boulder_v1/contact_task_edge.py"
    if current.get(edge_helper) != REVIEWED_PROGRESSION_BRIDGES[edge_helper]:
        raise ValueError("Historical calibration requires the exact reviewed adopted-edge factory epoch")
    for job in (author, gpu):
        if job["sources"].get(edge_helper) not in (current[edge_helper], REVIEWED_PROGRESSION_SOURCES[edge_helper]):
            raise ValueError("Diagnostic edge-helper source differs from the exact reviewed archive")
        if any(job["sources"].get(n) != sha and not (n == reward_helper
                and job["sources"].get(n) is None and sha in (REVIEWED_REWARD_BRIDGES.get(n), REVIEWED_TARGET_BRIDGES.get(n), REVIEWED_PROGRESSION_BRIDGES.get(n)))
                for n, sha in current.items() if n not in reviewed):
            raise ValueError("Diagnostic proof changed nonreviewed physics/learner/locks")
    spec = w._spec(gc, bank)[1]
    spec["physical_signature_sha256"] = w._physical_signature(bank,
        sources={n: gpu["sources"][n] for n in current if n in gpu["sources"]})
    report = w._read(Path(gpu["output"]) / "qualification.json")
    rebuilt = w._qualification(spec, bank, report["trials"])
    if (any(report.get(k) != v for k, v in rebuilt.items()) or report.get("diagnostic_success") is not True
            or gpu_ref["files"]["model.xml"] != bank["model_xml_sha256"]
            or {(t["operation"], t["moving_limb"]) for t in spec["tasks"]} !=
                {("unload", "LEFT_HAND"), ("release", "LEFT_HAND")}):
        raise ValueError("Diagnostic GPU proof does not establish unload and real release")
    for arm in ("zero", "positive"):
        trial = report["trials"][arm]
        if len(trial["metrics"]) != 12 or len(trial.get("batch_statuses", [])) != 2:
            raise ValueError("Require unfiltered diagnostic task/source coverage")
        for batch, task in enumerate(spec["tasks"]):
            rows = [r for r in trial["metrics"] if r.get("batch") == batch]
            status = trial["batch_statuses"][batch]
            if (len(rows) != 6 or {r["world"] for r in rows} != set(range(6))
                    or status.get("complete") is not True or status.get("cooperative_headroom_stop") is not False
                    or any(r["task"] != task or r["start_id"] != bank["starts"][r["world"]//2]["id"] for r in rows)
                    or arm == "positive" and task["operation"] == "release"
                        and any(r.get("source_separated") is not True for r in rows)):
                raise ValueError("Diagnostic proof lacks complete physical source-separated coverage")
    options = report.get("effective_options", [])
    if len(options) != 2 or any(o.get("native_impratio") != 100 or o.get("gpu_impratio") != 100
            or o.get("gpu_options_verified") is not True or o.get("model_xml_sha256") != bank["model_xml_sha256"] for o in options):
        raise ValueError("Diagnostic compiled contact options were not verified")
    native_refs = []
    for identity, operation, candidate, horizon in zip(contact.NATIVE_PROOFS, ("unload", "release"), (2, 0), (12., 20.)):
        native, ref = _proof(supervisor, identity, "native_qual", ("qualification.json",))
        nc = native["config"]
        nr = w._read(Path(native["output"]) / "qualification.json")
        if (nc.get("operation") != "native" or nc.get("phase") != contact.PHASE
                or nc.get("bank_job") != author["id"] or nc.get("controller") != gc["controller"]
                or nc.get("seed") != gc["seed"] or nc.get("native_control") != "positive"
                or nc.get("candidate") != candidate or nc.get("horizon_s") != horizon
                or w._digest(w.load_bank(nc, supervisor)) != w._digest(bank)
                or any(native["sources"].get(n) != sha and not (n == reward_helper
                    and native["sources"].get(n) is None and sha in (REVIEWED_REWARD_BRIDGES.get(n), REVIEWED_TARGET_BRIDGES.get(n), REVIEWED_PROGRESSION_BRIDGES.get(n)))
                    for n, sha in current.items() if n not in reviewed)):
            raise ValueError("Native adoption proof lineage/profile mismatch")
        task = next(t for t in spec["tasks"] if t["operation"] == operation)
        duration, ticks = nr.get("actual_task_duration_s"), nr.get("task_intervals")
        ev = nr.get("evidence", {})
        options = nr.get("effective_options", {})
        if native["sources"].get(edge_helper) not in (current[edge_helper], REVIEWED_PROGRESSION_SOURCES[edge_helper]):
            raise ValueError("Native calibration edge-helper source differs from the exact reviewed archive")
        if (any(nr.get(k) is not True for k in ("complete", "physical_valid", "task_success", "success"))
                or nr.get("status") != "TASK_SUCCESS" or nr.get("task") != task
                or nr.get("task_id") != w._pure().task.bind_task(task, bank["fixture_metadata"]["scene"])["task_id"]
                or nr.get("start_id") != bank["starts"][candidate]["id"] or nr.get("cold_qpos") != bank["starts"][candidate]["qpos"]
                or nr.get("model_sha256") != bank["model_xml_sha256"]
                or nr.get("profile_sha256") != bank["fixture_metadata"]["profile_sha256"]
                or nr.get("physical_signature_sha256") != w._physical_signature(bank,
                    sources={n: native["sources"][n] for n in current if n in native["sources"]})
                or options.get("native_impratio") != 100 or options.get("model_xml_sha256") != bank["model_xml_sha256"]
                or nr.get("learned_inference") is not False or nr.get("policy_inference_calls") != 0
                or nr.get("horizon_s") != horizon or type(duration) not in (int, float) or not 0 < duration <= horizon
                or type(ticks) is not int or abs(duration-ticks*w.PHYSICS_DT) > 1e-9
                or nr.get("source_preparation_intervals") != 1250 or nr.get("native_intervals") != 1250+ticks
                or nr.get("integrated_intervals") != 1250+ticks
                or nr.get("source_preparation", {}).get("task_qualified") is not True
                or any(ev.get(k) is not True for k in ("valid", "stable", "ready", "task_qualified",
                    "applied_target_reference_feasible", "endpoint_target_reference_feasible"))
                or ev.get("task_window_s", 0) < task["stable_window_s"]-1e-6
                or operation == "release" and (ev.get("released_now") is not True or ev.get("selected_load_N") != 0)):
            raise ValueError("Native adoption proof is not actual physical event success")
        native_refs.append(ref)
    return bank, dict(author=author_ref, gpu=gpu_ref, native=native_refs)


def adopt_contact(c, budget, output, supervisor):
    _authority(supervisor)
    budget.check()
    job = budget.job
    live = supervisor.get(job["id"])
    if (c != supervisor.validate_config(c) or c != job["config"] or live.get("config") != c
            or c.get("operation") != "adopt_contact" or live.get("state") != "running"
            or Path(output) != Path(output).resolve() or Path(output) != Path(job["output"])
            or Path(output) != Path(supervisor.directory)/job["id"] or str(output) != live.get("output")
            or job.get("authorization_sha256") != supervisor._authorization_sha256
            or live.get("authorization_sha256") != job["authorization_sha256"]
            or job.get("quota") != ZERO or budget.actual != ZERO):
        raise ValueError("Require current normalized zero-resource adoption job")
    adopted = authored(c, supervisor)
    w._bank_identity(adopted, c)
    budget.check()
    supervisor.integrity(job)
    if budget.actual != ZERO:
        raise ValueError("Contact adoption consumed forbidden execution resources")
    w._write(Path(output)/"bank.json", adopted)
    with (Path(output)/"model.xml").open("x") as stream:
        stream.write(adopted["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True, status="CONTACT_ADOPTED", training_gate=False, physical_qualified=False,
        inherited_qualification=False, fresh_physical_admission_required=True,
        contact_adoption=adopted["contact_adoption"], model_xml_sha256=adopted["model_xml_sha256"],
        optimizer_updates=0, physics_steps=0, actor_calls=0, actual_resources=dict(ZERO))


def authored(c, supervisor):
    """Reconstruct adoption from sealed original authors and calibration proofs."""
    contact = w._pure().contact
    diagnostic, references = evidence(supervisor)
    if c.get("bank_job") == contact.DIAGNOSTIC_AUTHOR:
        return contact.adopt_bank(diagnostic, references)
    parent_job = w._producer(supervisor, c.get("bank_job"), ("pose_opt",), ("bank.json", "model.xml"))
    pc = parent_job["config"]
    if (pc.get("operation") != "author" or pc.get("bank_job") is not None
            or pc.get("phase") not in ("anchor", "layout_family")
            or pc.get("layout_id") != c.get("layout_id")
            or pc.get("layout_id") not in ("hand_lateral", "validation_support")
            or parent_job.get("authorization_sha256") != supervisor._authorization_sha256):
        raise ValueError("Calibration transfer requires a same-account full registered original author")
    parent = w.load_bank(pc | dict(operation="edge_author", bank_job=parent_job["id"]), supervisor)
    if parent_job["details"]["files"]["model.xml"] != parent["model_xml_sha256"]:
        raise ValueError("Calibration parent XML seal mismatch")
    return contact.transfer_bank(parent, parent_job=parent_job["id"],
        parent_bank_sha256=parent_job["details"]["files"]["bank.json"], diagnostic=diagnostic, references=references)
