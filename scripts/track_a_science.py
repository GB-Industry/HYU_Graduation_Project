"""Explicit V3 frozen DATA reuse. Historical Python and Supervisors never run.

The fresh authority pins immutable V2 receipts, not execution rights. Imported
learner bytes/counters remain historical; current physical admission and actual
resource accounting always belong to the new account.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from scripts import contact_task_worker as w
from scripts.research_import import _archive, _pinned, _relative, ZERO

AUTH_ID = "macro2-research-mode-v3"
OLD_ID = "macro2-research-mode-v2"
ROOT = w.ROOT
APPROVED = {
    "nn32": ("9b0307fc56c54b3aafb95a1c0d154d72", "checkpoint-0000000032", "train", "task_space_target"),
    "nn16": ("59b0d97f30a34ce2aaf64f5b6185ed48", "checkpoint-0000000016", "train", "task_space_target"),
    "reach20_init": ("2755c3f2b5ea4994926d178eeefccdcf", "checkpoint-0000000000", "initialize_reach", "task_space_reach"),
    "anchor_bank": ("cd859f6df1bc4e8dbe2f6d046daa54b7", None, "adopt_contact", "movement_anchor"),
    "lateral_bank": ("6d59e0d1c8094348a0c931b10e041a66", None, "adopt_contact", "hand_lateral"),
    "validation_bank": ("de864bba32204cef9d3f5ec120c292e6", None, "adopt_contact", "validation_support"),
}
STATE_PINS = {
    "nn32": "86b9d99a35c39a56b2690fc20d380487b311e7b1ae144407e248a2deceaa97df",
    "nn16": "5b4b7584f9d025efb224de3b93bad71af956ed8f55c6969be4c2630fd2824f5e",
    "reach20_init": "c8460a1de900a771688d3240330b2d22369aec1299d251e2861c46fe3e7a59a6",
}


def authority(supervisor):
    rules = getattr(supervisor, "rules", {})
    if (not w._science_authority(supervisor) or rules.get("authorization_id") != AUTH_ID
            or rules.get("worker_module") != "scripts.contact_task_worker"
            or rules.get("approval", {}).get("approved") is not True):
        raise ValueError("Require approved fresh Research V3 scientific authority")


def import_request(c):
    if (c.get("operation") != "import" or c.get("mode") != "pose_opt"
            or not isinstance(c.get("import_key"), str) or c["import_key"] not in APPROVED
            or any(type(c.get(k)) is not int or c[k] != v for k, v in
                (("updates", 0), ("decisions", 0), ("nworld", 1)))
            or c.get("task_list") is not None or c.get("perturb", False) is not False
            or c.get("phase", "anchor") != "anchor" or c.get("controller", "task_space") != "task_space"
            or c.get("variant", 0) != 0 or c.get("action_scale", 1.) != 1. or c.get("repeats", 1) != 1
            or c.get("model_variant", "goal_relative") != "goal_relative" or c.get("reward_variant", "rest") != "rest"
            or c.get("candidate", 0) != 0 or "contact_impratio" in c
            or any(c.get(k) is not None for k in ("bank_job", "checkpoint_job", "checkpoint", "prior_job", "prior_checkpoint", "trace_job"))
            or any(k in c for k in ("policy_sampling", "policy_sampling_seed", "policy_sampling_std_scale", "release_random_control"))):
        raise ValueError("Require pinned V3 data-only import, pose_opt, zero work, nworld=1 and absent task_list/producer references")


def random_control_request(c):
    if "release_random_control" in c and (c["release_random_control"] is not True
            or c.get("operation") != "evaluate" or c.get("mode") != "gpu_eval"
            or not c.get("checkpoint_job") or not c.get("checkpoint")
            or not isinstance(c.get("task_list"), list) or len(c["task_list"]) != 1):
        raise ValueError("release_random_control=True is V3 evaluation-only with one task and a frozen checkpoint")


def implementation_sources(job=None):
    pins = w._physical_sources() | {name: w._sha(w.ROOT/name) for name in (
        "scripts/track_a_science.py", "scripts/contact_task_target_policy.py", "scripts/contact_task_policy.py")}
    if job is not None and any(job.get("sources", {}).get(n) != sha for n, sha in pins.items()):
        raise ValueError("V3 scientific implementation changed; require fresh current-source evidence")
    return pins


def _old_job(supervisor, identity, names=(), budget=None):
    """Read only pinned JSON/ZIP bytes. Never open any historical ledger."""
    authority(supervisor)
    if not isinstance(identity, str) or re.fullmatch("[0-9a-f]{32}", identity) is None:
        raise ValueError("Invalid historical data identity")
    root = ROOT/"outputs"/OLD_ID/identity
    old_auth = ROOT/"configs/macro2_research_mode_authorization_v2.json"
    pins = supervisor.rules.get("old_account_sha256", {})
    def pinned(path):
        sha = pins.get(str(path))
        if not isinstance(sha, str) or len(sha) != 64:
            raise ValueError("Missing fresh-authorization historical pin: " + str(path))
        _pinned(path, sha)
        return sha
    pinned(old_auth)
    old_rules = w._read(old_auth)
    if (old_rules.get("authorization_id") != OLD_ID or old_rules.get("schema") != "research_local_v2"
            or old_rules.get("worker_module") != "scripts.contact_task_worker"):
        raise ValueError("Wrong immutable V2 data authority")
    for name in ("supervisor.json", "request.json", "source.zip", "sourcezip.json", "result.json", *names):
        if not _relative(name):
            raise ValueError("Invalid historical artifact name")
        pinned(root/name)
    job, request = w._read(root/"supervisor.json"), w._read(root/"request.json")
    files, sources = job.get("details", {}).get("files", {}), job.get("sources", {})
    fingerprint = hashlib.sha256(json.dumps(dict(config=job.get("config"), sources=sources), sort_keys=True).encode()).hexdigest()
    keys = ("id", "output", "config", "quota", "sources", "fingerprint", "authorization_sha256", "runtime_cap_s")
    if (job.get("id") != identity or job.get("output") != str(root) or root != root.resolve()
            or root.is_relative_to(Path(supervisor.directory)) or Path(supervisor.directory).is_relative_to(root)
            or job.get("state") != "succeeded"
            or job.get("authorization_sha256") != pins[str(old_auth)] or job.get("fingerprint") != fingerprint
            or any(request.get(k) != job.get(k) for k in keys) or not sources or not files
            or any(owner.get(k) for owner in (job, job.get("details", {})) for k in
                ("hard_limit", "watchdog_stop", "resource_violation", "hard_stop"))
            or any(not _relative(n) or pins.get(str(root/n)) != sha for n, sha in files.items())
            or any(files.get(n) != pins.get(str(root/n)) for n in
                ("request.json", "source.zip", "sourcezip.json", "result.json", *names))):
        raise ValueError("Historical source/request/supervisor seals disagree; no old producer promotion")
    bundle, result = w._read(root/"sourcezip.json"), w._read(root/"result.json")
    actual = result.get("actual_resources")
    if (bundle != dict(schema="long_stage2_sourcezip_v1", sources=sources, sha256=files["source.zip"])
            or result.get("schema") != "stage1_result_v1" or result.get("complete") is not True
            or not isinstance(actual, dict) or set(actual) != set(ZERO)
            or any(type(v) is not int or not 0 <= v <= job["quota"][k] for k, v in actual.items())
            or actual != job.get("actual_resources") or actual != job.get("details", {}).get("actual_resources")):
        raise ValueError("Invalid immutable historical source/result/resource receipt")
    _archive(root/"source.zip", sources, budget or w.SimpleNamespace(check=lambda: None))
    return job, result


def _numeric(path, pins):
    from scripts import contact_task_target_policy as target
    for n in ("manifest.json", "state.npz"):
        _pinned(path/n, pins[n])
    manifest = w._read(path/"manifest.json")
    target._contract(manifest)
    inventory = target.numeric.numeric_inventory()
    history = manifest["curriculum"]
    if (manifest.get("arrays") != inventory or manifest.get("state_sha256") != pins["state.npz"]
            or any(not isinstance(history.get(k), list) for k in ("jobs", "qualification_history", "trained_geometry_ids"))):
        raise ValueError("Require full41/noBC learner and preserved historical curriculum")
    with zipfile.ZipFile(path/"state.npz") as archive:
        members = archive.infolist()
        if len(members) != 41 or {m.filename for m in members} != {n+".npy" for n in inventory}:
            raise ValueError("Invalid full41 numeric archive")
        for m in members:
            entry = inventory[m.filename[:-4]]
            if m.flag_bits & 1 or m.file_size > int(np.prod(entry["shape"]))*np.dtype(entry["dtype"]).itemsize+512:
                raise ValueError("Oversized/encrypted numeric learner leaf")
    w._numeric_state(path/"state.npz", manifest)
    with np.load(path/"state.npz", allow_pickle=False) as arrays:
        if (any(np.any(arrays[f"leaf_{i:04d}"] < 0) for i in (9, 29, 31, 32, 33, 34, 35, 36, 37))
                or int(arrays["leaf_0032"]) != int(arrays["leaf_0033"])+int(arrays["leaf_0034"])):
            raise ValueError("Invalid historical statistics/learner counters")
    for n in ("manifest.json", "state.npz"):
        _pinned(path/n, pins[n])
    return manifest


def _source(supervisor, key, budget=None):
    identity, name, role, semantic = APPROVED[key]
    names = (name+"/manifest.json", name+"/state.npz") if name else ("bank.json", "model.xml")
    if role == "initialize_reach":
        names += ("initializer.json", "provenance.json")
    job, result = _old_job(supervisor, identity, names, budget)
    pc, root = job["config"], Path(job["output"])
    if (pc.get("operation") != role or pc.get("phase") != "contact_physical"
            or pc.get("mode") != ("gpu_train" if role == "train" else "pose_opt")):
        raise ValueError("Historical data train/initializer/author role mismatch")
    record = dict(job=identity, role=role, output=str(root), sources=job["sources"],
        receipt_sha256=supervisor.rules["old_account_sha256"][str(root/"supervisor.json")],
        files={n: job["details"]["files"][n] for n in ("request.json", "source.zip", "sourcezip.json", "result.json", *names)},
        actual_resources=deepcopy(result["actual_resources"]))
    if name:
        learner_source = "src/boulder_v1/gpu_learning.py"
        if job["sources"].get(learner_source) != w._sha(w.ROOT/learner_source):
            raise ValueError("Historical numeric learner ABI implementation mismatch")
        pins = {n: job["details"]["files"][name+"/"+n] for n in ("manifest.json", "state.npz")}
        manifest = _numeric(root/name, pins)
        if pins["state.npz"] != STATE_PINS[key] or pc.get("controller") != semantic or manifest["contracts"]["action"]["interface"] != semantic:
            raise ValueError("Historical checkpoint exact state/controller mismatch")
        history = manifest["curriculum"]
        if result.get("final_checkpoint") != name or result.get("contracts") != manifest["contracts"]:
            raise ValueError("Historical final checkpoint/contract receipt mismatch")
        if role == "train":
            if identity not in history["jobs"] or not history["qualification_history"]:
                raise ValueError("Missing actual historical teacher-free training/exposure")
            for jid in history["jobs"]:
                old, receipt = (job, result) if jid == identity else _old_job(supervisor, jid, budget=budget)
                if (old["config"].get("operation") != "train" or old["config"].get("controller") != semantic
                        or receipt.get("contracts") != manifest["contracts"] or receipt.get("BC_attempts") != 0
                        or receipt.get("teacher_targets") is not False or receipt.get("imitation") is not False
                        or not receipt.get("completed_updates", 0) > 0 or not receipt.get("RL_transitions", 0) > 0
                        or receipt["actual_resources"]["policy_decisions"] != receipt["RL_transitions"]
                        or receipt["actual_resources"]["optimizer_updates"] <= 0
                        or receipt["actual_resources"]["teacher"] != 0):
                    raise ValueError("Source is not actual historical teacher-free RL")
        else:
            provenance = w._read(root/"provenance.json")
            if (result.get("initializer_only") is not True or result.get("untrained_semantics") is not True
                    or result["actual_resources"] != ZERO or history["jobs"] or history["qualification_history"]
                    or provenance.get("source_job") != APPROVED["nn32"][0]
                    or provenance.get("source_state_sha256") != STATE_PINS["nn32"]
                    or result.get("provenance_sha256") != record["files"]["provenance.json"]):
                raise ValueError("Untrained Reach20 initializer cannot be promoted to RL")
        counters = ("step", "accepted", "rejected", "rollouts", "environment_transitions", "simulated_seconds",
            "bc_attempts", "bc_accepted", "bc_samples")
        with np.load(root/name/"state.npz", allow_pickle=False) as arrays:
            record["historical_learner_counters"] = {k: arrays[f"leaf_{i:04d}"].item() for i, k in enumerate(counters, 32)}
        if role == "initialize_reach" and (any(record["historical_learner_counters"].values())
                or result.get("learner_counters") != record["historical_learner_counters"]):
            raise ValueError("Untrained Reach20 initializer must retain exact zero counters")
        record.update(checkpoint=name, historical_curriculum=deepcopy(history),
            historical_external_cost_totals=deepcopy(manifest.get("external_cost_totals")))
        return root/name, manifest, record
    contact = w._pure().contact
    bank = w._read(root/"bank.json")
    contact.preflight(bank)
    authored = contact.authored_bank(bank)
    for field in ("task_qualification", "physical_signature_sha256", "qualification", "validation"):
        authored.pop(field, None)
    authored.update(training_gate=False, physical_qualified=False)
    if ("contact_adoption" not in authored or authored["layout"]["id"] != semantic
            or authored["contact_variant"]["contact_impratio"] != 100
            or record["files"]["model.xml"] != authored["model_xml_sha256"]):
        raise ValueError("Require pinned authored contact100 bank, not historical qualification")
    contact.preflight(authored)
    w._bank_identity(authored, pc)
    return root/"bank.json", authored, record


def _provenance(job, key, source):
    return dict(schema="track_a_frozen_data_import_v3", authorization_id=AUTH_ID,
        authorization_sha256=job["authorization_sha256"], import_job=job["id"], import_key=key,
        source=source, implementation_sources=implementation_sources(job), old_producer_promoted=False,
        checkpoint_bytes_unchanged=APPROVED[key][1] is not None, inherited_qualification=False,
        fresh_physical_admission_required=True, fresh_RL_training=False, historical_refund=False,
        original_counters_and_history_preserved=True)


def import_data(c, budget, output, supervisor):
    authority(supervisor)
    import_request(c)
    job, output = budget.job, Path(output)
    if (supervisor.get(job["id"]).get("state") != "running" or c != supervisor.validate_config(c)
            or c != job["config"] or output != Path(job["output"]) or output != output.resolve()
            or output != Path(supervisor.directory)/job["id"] or not output.is_dir()
            or job.get("quota") != ZERO or budget.actual != ZERO
            or job.get("authorization_sha256") != supervisor._authorization_sha256):
        raise ValueError("Require current supervised zero-resource V3 data import")
    budget.check()
    supervisor.integrity(job)
    key = c["import_key"]
    path, value, source = _source(supervisor, key, budget)
    provenance = _provenance(job, key, source)
    name = APPROVED[key][1]
    if name:
        (output/name).mkdir()
        for n in ("manifest.json", "state.npz"):
            with (path/n).open("rb") as src, (output/name/n).open("xb") as dst:
                while block := src.read(1024*1024):
                    budget.check()
                    dst.write(block)
            if w._sha(output/name/n) != source["files"][name+"/"+n]:
                raise ValueError("Frozen checkpoint copy changed bytes")
    else:
        w._write(output/"bank.json", value)
        with (output/"model.xml").open("x") as stream:
            stream.write(value["fixture_metadata"]["mjcf_xml"])
    w._write(output/"provenance.json", provenance)
    if _source(supervisor, key, budget)[1:] != (value, source):
        raise ValueError("Historical source changed during data import")
    supervisor.integrity(job)
    if budget.actual != ZERO:
        raise ValueError("Data import cannot consume physical/learning/inference resources")
    return dict(complete=True, status="FROZEN_DATA_IMPORTED", import_key=key, checkpoint=name,
        provenance_sha256=w._sha(output/"provenance.json"), old_producer_promoted=False,
        fresh_RL_training=False, training_gate=False, inherited_qualification=False,
        stats_adaptation=False, optimizer_updates=0, physics_steps=0, actor_calls=0, actual_resources=deepcopy(ZERO))


def _imported(identity, supervisor):
    authority(supervisor)
    w._own_jobs(supervisor)
    job = w._producer(supervisor, identity, ("pose_opt",), ("provenance.json",))
    import_request(job["config"])
    if (job.get("authorization_sha256") != supervisor._authorization_sha256
            or job["config"] != supervisor.validate_config(job["config"]) or job.get("quota") != ZERO):
        raise ValueError("Require sealed same-account V3 data import")
    key = job["config"]["import_key"]
    _, original, source = _source(supervisor, key)
    provenance = w._read(Path(job["output"])/"provenance.json")
    if provenance != _provenance(job, key, source):
        raise ValueError("Frozen import exact historical/current implementation provenance mismatch")
    result = w._read(Path(job["output"])/"result.json")
    if (result.get("status") != "FROZEN_DATA_IMPORTED" or result.get("actual_resources") != ZERO
            or result.get("provenance_sha256") != w._sha(Path(job["output"])/"provenance.json")
            or result.get("old_producer_promoted") is not False or result.get("fresh_RL_training") is not False):
        raise ValueError("Invalid zero-work frozen import result")
    return job, original, provenance


def imported_checkpoint(c, supervisor, contract=None, *, portable=False):
    """Portable numeric proof is independent of installed GPU execution packages."""
    job, manifest, provenance = _imported(c.get("checkpoint_job"), supervisor)
    name = APPROVED[job["config"]["import_key"]][1]
    if (name is None or c.get("checkpoint") != name
            or manifest["contracts"]["action"]["interface"] != c.get("controller")
            or manifest["contracts"]["environment"]["horizon_s"] != w._task_horizon(c)
            or not portable and manifest["contracts"]["environment"]["backend_contract"] != w._backend_contract()
            or contract is not None and manifest["contracts"] != contract):
        raise ValueError("Frozen imported checkpoint requires exact current controller/physics/NN contract")
    names = (name+"/manifest.json", name+"/state.npz")
    w._producer(supervisor, job["id"], ("pose_opt",), names)
    path = Path(job["output"])/name
    pins = {n: job["details"]["files"][name+"/"+n] for n in ("manifest.json", "state.npz")}
    if (any(sha != provenance["source"]["files"][name+"/"+n] for n, sha in pins.items())
            or _numeric(path, pins) != manifest):
        raise ValueError("Frozen imported learner differs from original historical bytes")
    if c.get("operation") == "train" and job["config"]["import_key"] == "reach20_init":
        _reach_baseline(c, supervisor, manifest)
    return path, manifest


def _reach_baseline(c, supervisor, manifest):
    """A failed frozen policy is a valid baseline, not physical qualification."""
    bank = w.load_bank(c, supervisor, validated=True)
    _, spec = w._spec(c, bank)
    binding_keys = ("layout_geometry_id", "physical_signature_sha256", "model_xml_sha256", "task_horizon_s", "task_budget_contract")
    binding = {k: spec[k] for k in binding_keys}
    frozen = dict(job=c["checkpoint_job"], artifact=c["checkpoint"], sha256=manifest["state_sha256"])
    current = implementation_sources()
    for candidate in w._own_jobs(supervisor):
        ec = candidate["config"]
        if (candidate["state"] != "succeeded" or ec.get("operation") != "evaluate" or ec.get("mode") != "gpu_eval"
                or any(ec.get(k) != c.get(k) for k in ("checkpoint_job", "checkpoint", "bank_job", "task_list", "controller", "phase", "horizon_s", "seed"))
                or ec.get("updates") != 0 or ec.get("nworld") not in (6, 8) or ec.get("decisions", 0) < 1000
                or any(candidate.get("sources", {}).get(n) != sha for n, sha in current.items())):
            continue
        sealed = w._producer(supervisor, candidate["id"], ("gpu_eval",), ("evaluation.json", "traces.npz", "model.xml"))
        if (sealed.get("authorization_sha256") != supervisor._authorization_sha256
                or ec != supervisor.validate_config(ec) or sealed["details"]["files"]["model.xml"] != spec["model_xml_sha256"]):
            continue
        root = Path(sealed["output"])
        report, result = w._read(root/"evaluation.json"), w._read(root/"result.json")
        actual = result["actual_resources"]
        mode, seed = w._policy_sampling(ec)
        if (report.get("schema") != "contact_task_evaluation_v1" or report.get("complete") is not True
                or report.get("catalog_complete") is not True or report.get("display_complete") is not True
                or report.get("status") != "EVALUATION_FINISHED" or report.get("contracts") != manifest["contracts"]
                or report.get("frozen_checkpoint") != frozen or report.get("binding") != binding
                or report.get("layout_id") != bank["layout"]["id"] or report.get("partition") != bank["layout"]["partition"]
                or report.get("seed") != c["seed"] or report.get("stats_adaptation") is not False
                or report.get("optimizer_updates") != 0 or actual["optimizer_updates"] != 0 or actual["teacher"] != 0
                or report.get("policy_sampling", "mean") != mode or report.get("policy_sampling_seed") != seed
                or w._policy_sampling_std_scale(report) != w._policy_sampling_std_scale(ec)
                or any(result.get(k) != v for k, v in report.items() if k != "schema")):
            continue
        arms, catalog = report.get("arms", {}), report.get("catalog_trials", {})
        if not {"zero", "positive", "ppo"} <= arms.keys() or arms.keys() != catalog.keys():
            continue
        complete, decisions = True, 0
        reference = {(r.get("batch"), r.get("world")): r.get("match_signature") for r in catalog["zero"].get("metrics", [])}
        for arm, trial in catalog.items():
            statuses, rows = trial.get("batch_statuses", []), trial.get("metrics", [])
            complete &= (trial.get("status", {}).get("complete") is True
                and trial["status"].get("cooperative_headroom_stop") is False
                and len(statuses) == len(spec["tasks"]) and len(rows) == ec["nworld"]*len(spec["tasks"]))
            for batch, task in enumerate(spec["tasks"]):
                own = [r for r in rows if r.get("batch") == batch]
                complete &= ({r.get("world") for r in own} == set(range(ec["nworld"])) and len(own) == ec["nworld"])
                for row in own:
                    world = row.get("world")
                    signature = row.get("match_signature", {})
                    complete &= (type(world) is int and 0 <= world < ec["nworld"] and row.get("task") == task
                        and row.get("start_id") == spec["start_ids"][world//2 % len(spec["start_ids"])]
                        and row.get("seed") == c["seed"] and row.get("arm") == arm
                        and row.get("done") is True and row.get("operational_abort") is False
                        and signature == reference.get((batch, world))
                        and all(signature.get(k) == v for k, v in binding.items())
                        and signature.get("contact_task_sha256") == w._digest(task))
            for batch, status in enumerate(statuses):
                steps = status.get("actual_inner_steps")
                valid = (type(steps) is int and 0 < steps <= 1000 and status.get("complete") is True
                    and status.get("cooperative_headroom_stop") is False)
                complete &= valid
                decisions += steps*ec["nworld"] if valid else 0
                if valid:
                    prefix = f"batch_{batch}_{arm}_"
                    with np.load(root/"traces.npz", allow_pickle=False) as traces:
                        names = ("time_s", "done", "actual_carrier_action", "policy_observation")
                        if not all(prefix+n in traces.files for n in names):
                            complete = False
                            continue
                        complete &= (np.array_equal(traces[prefix+"time_s"], np.arange(steps+1)*w.INNER_DT)
                            and traces[prefix+"done"].shape == (steps+1, ec["nworld"])
                            and np.all(traces[prefix+"done"][-1])
                            and traces[prefix+"actual_carrier_action"].shape == (steps+1, ec["nworld"], 26)
                            and traces[prefix+"policy_observation"].shape == (steps+1, ec["nworld"], w.OBSERVATION_SIZE))
        if complete and decisions == actual["policy_decisions"]:
            return
    raise ValueError("Reach20 training requires the complete current frozen initializer baseline first")


def imported_bank(identity, supervisor):
    job, expected, _ = _imported(identity, supervisor)
    if APPROVED[job["config"]["import_key"]][1] is not None:
        raise ValueError("Require a bank import, not a checkpoint")
    w._producer(supervisor, identity, ("pose_opt",), ("bank.json", "model.xml"))
    if (w._read(Path(job["output"])/"bank.json") != expected
            or job["details"]["files"]["model.xml"] != expected["model_xml_sha256"]):
        raise ValueError("Imported bank differs from exact pinned historical author")
    return expected
