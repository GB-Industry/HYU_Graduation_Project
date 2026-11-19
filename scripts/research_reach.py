"""Explicit NN32 numeric-data initialization for the separately qualified Reach20 ABI."""
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts import contact_task_worker as w
from scripts import research_import as r
from scripts import contact_task_target_policy as portable

SOURCE = "9b0307fc56c54b3aafb95a1c0d154d72"
CHECKPOINT = "checkpoint-0000000032"
INITIAL = "checkpoint-0000000000"
PINS = {
    "request.json": "0de6a055ded0d04e7a9ec84718cc0b64d5e4ef0ae0e8bee0b930bb59ecc6b3a2",
    CHECKPOINT+"/manifest.json": "8fd3b1ed4c4bf64a39bb3bbc567d295495c26406cf039c4951b7789ed7d72c7f",
    CHECKPOINT+"/state.npz": "86b9d99a35c39a56b2690fc20d380487b311e7b1ae144407e248a2deceaa97df"}


def _config(c, supervisor):
    if (c != supervisor.validate_config(c) or c.get("operation") != "initialize_reach"
            or c.get("mode") != "pose_opt" or c.get("controller") != w._pure().stance.REACH_MODE
            or c.get("checkpoint_job") != SOURCE or c.get("checkpoint") != CHECKPOINT
            or w._task_horizon(c) != 20. or c.get("updates") != 0 or c.get("decisions") != 0):
        raise ValueError("Require explicit zero-work Reach20 initialization from sealed NN32")


def _source(supervisor, budget=None):
    r._authority(supervisor)
    job = w._producer(supervisor, SOURCE, ("gpu_train",), tuple(PINS))
    if (job.get("authorization_sha256") != supervisor._authorization_sha256
            or job["config"].get("operation") != "train"
            or job["config"].get("controller") != portable.MODE
            or job["config"].get("phase") != "contact_physical"):
        raise ValueError("Reach data source must be the same-account teacher-free target NN32")
    root = Path(job["output"])
    for name, digest in PINS.items():
        r._pinned(root/name, digest)
    portable._source_seals(job)
    r._archive(root/"source.zip", job["sources"], budget or w.SimpleNamespace(check=lambda: None))
    path = root/CHECKPOINT
    original = w._read(path/"manifest.json")
    portable._contract(original)
    if (original["contracts"]["action"]["interface"] != portable.MODE
            or original.get("arrays") != portable.numeric.numeric_inventory()):
        raise ValueError("Reach source must retain the complete target10/636/41-leaf contract")
    w._numeric_state(path/"state.npz", original)
    result = w._read(root/"result.json")
    if (result.get("final_checkpoint") != CHECKPOINT or result.get("RL_transitions") != 8192
            or result.get("teacher_targets") is not False or result.get("imitation") is not False
            or result.get("BC_attempts") != 0 or result.get("contracts") != original["contracts"]):
        raise ValueError("Reach source actual training/zero-BC receipt mismatch")
    return path, original


def _contract(original):
    contracts = w._pure().stance.initializer_contract(original["contracts"], w._pure().stance.REACH_MODE)
    contracts["environment"]["horizon_s"] = 20.
    return contracts


def _provenance(job, c, path, original, key):
    if (job["sources"].get("scripts/research_reach.py") != w._sha(Path(__file__))
            or not isinstance(key, list) or len(key) != 2
            or any(type(v) is not int or not 0 <= v <= 0xffffffff for v in key)):
        raise ValueError("Reach initializer implementation/CPU RNG metadata mismatch")
    return dict(schema="research_reach20_initializer_v1", authorization_id=r.AUTH_ID,
        authorization_sha256=job["authorization_sha256"], initializer_job=job["id"],
        implementation_sha256=job["sources"]["scripts/research_reach.py"], source_job=SOURCE,
        source_checkpoint=CHECKPOINT, source_pins=PINS, source_curriculum=deepcopy(original["curriculum"]),
        source_manifest_sha256=w._sha(path/"manifest.json"), source_state_sha256=original["state_sha256"],
        source_contracts=original["contracts"], target_contracts=_contract(original),
        copied="all_ten_actor_parameters_hidden_scaled_critic_log_std_and_observation_statistics_exact",
        semantic_status="untrained_selected_arm_measured_root_tracking_and_20s_task_contract",
        optimizer="fresh_init_on_copied_parameters", counters="fresh_zero", fresh_rng_key=key, seed=c["seed"],
        qualification_history_reset=True, historical_exposure_only=True, inherited_qualification=False,
        checkpoint_resume=False, initializer_only=True, fresh_physical_admission_required=True,
        pretraining_baseline_evaluation_required=True, teacher_targets=False, imitation=False, BC_attempts=0)


def _history(original, provenance, digest):
    return dict(stage=w.FAMILY, teacher_free=True, jobs=[], qualification_history=[],
        trained_geometry_ids=deepcopy(original["curriculum"]["trained_geometry_ids"]),
        data_initializer=dict(kind="explicit_NN32_data_to_untrained_Reach20", source_job=SOURCE,
            source_checkpoint=CHECKPOINT, provenance_sha256=digest, historical_exposure_only=True,
            inherited_qualification=False, source_curriculum=deepcopy(original["curriculum"]),
            semantic_status=provenance["semantic_status"]))


def _numeric(path, pins, source, original, key):
    legacy = deepcopy(original)
    legacy["contracts"]["action"] = dict(id=w.ABI, interface="task_space", size=26,
        active_actions=9, environment_size=9, inactive_carrier="exact_zero")
    legacy["contracts"]["environment"]["controller"] = portable.numeric.controller_descriptor()
    legacy["contracts"]["environment"].pop("contact_numerics", None)
    legacy["contracts"]["environment"]["reward_spec"] = w._pure().reward.raw_spec()
    manifest = r._numeric(path, pins, original=legacy, target_contract=_contract(original))
    with np.load(source/"state.npz", allow_pickle=False) as old, np.load(path/"state.npz", allow_pickle=False) as new:
        if any(not np.array_equal(old[f"leaf_{i:04d}"], new[f"leaf_{i:04d}"]) for i in (*range(9), 29, 30, 31)):
            raise ValueError("Reach initializer changed copied NN32 parameters or observation statistics")
        if (any(np.any(new[f"leaf_{i:04d}"] != 0) for i in (*range(9, 28), *range(32, 41)))
                or not np.array_equal(new["leaf_0028"], np.asarray(key, np.uint32))):
            raise ValueError("Reach optimizer/RNG/counters are not fresh")
    return manifest


def initialize(c, budget, output, supervisor):
    r._authority(supervisor)
    _config(c, supervisor)
    budget.check()
    job, output = budget.job, Path(output)
    live = supervisor.get(job["id"])
    if (live.get("state") != "running" or c != job["config"] or live.get("config") != c
            or output != output.resolve() or output != Path(job["output"])
            or output != Path(supervisor.directory)/job["id"] or live.get("output") != str(output)
            or job.get("quota") != r.ZERO or budget.actual != r.ZERO
            or job.get("authorization_sha256") != supervisor._authorization_sha256):
        raise ValueError("Require current owned zero-resource Reach20 initializer job")
    supervisor.integrity(job)
    path, original = _source(supervisor, budget)
    jax, g = r._cpu_learning()
    with jax.default_device(jax.devices("cpu")[0]):
        old, cfg, restored = g.load_checkpoint(path, expected_contracts=original["contracts"])
        if restored != original or vars(cfg) != w._ppo_profile(10):
            raise ValueError("Reach source full CPU restore/config mismatch")
        fresh = g.init_learner(636, seed=c["seed"], config=cfg)
        learner = fresh._replace(params=old.params, stats=old.stats, opt_state=g.optimizer(cfg).init(old.params))
        jax.block_until_ready(learner)
        key = np.asarray(learner.key).tolist()
        provenance = _provenance(job, c, path, original, key)
        w._write(output/"provenance.json", provenance)
        digest = w._sha(output/"provenance.json")
        manifest = g.save_checkpoint(output/INITIAL, learner, config=cfg, contracts=_contract(original),
            curriculum=_history(original, provenance, digest))
    if _source(supervisor, budget) != (path, original):
        raise ValueError("Reach source changed during CPU initialization")
    saved = output/INITIAL
    if _numeric(saved, {n: w._sha(saved/n) for n in ("manifest.json", "state.npz")}, path, original, key) != manifest:
        raise ValueError("Reach saved numeric initializer mismatch")
    receipt = r._brake_receipt(digest, manifest) | dict(status="REACH20_INITIALIZED", untrained_semantics=True,
        pretraining_baseline_evaluation_required=True, task_horizon_s=20.)
    w._write(output/"initializer.json", receipt)
    budget.check()
    supervisor.integrity(job)
    if budget.actual != r.ZERO:
        raise ValueError("Reach initialization consumed forbidden physical/learning resources")
    return receipt


def initialized_checkpoint(c, supervisor, contract=None, purpose="evaluate"):
    r._authority(supervisor)
    w._own_jobs(supervisor)
    if (c.get("controller") != w._pure().stance.REACH_MODE or w._task_horizon(c) != 20.
            or c.get("checkpoint") != INITIAL or purpose not in ("train", "evaluate")):
        raise ValueError("Require explicit Reach20 initializer evaluation/training")
    job = w._producer(supervisor, c.get("checkpoint_job"), ("pose_opt",),
        ("provenance.json", "initializer.json", INITIAL+"/manifest.json", INITIAL+"/state.npz"))
    _config(job["config"], supervisor)
    if job.get("authorization_sha256") != supervisor._authorization_sha256 or job.get("quota") != r.ZERO:
        raise ValueError("Reach initializer current authorization/zero-resource mismatch")
    source, original = _source(supervisor)
    output = Path(job["output"])
    provenance = w._read(output/"provenance.json")
    if provenance != _provenance(job, job["config"], source, original, provenance.get("fresh_rng_key")):
        raise ValueError("Reach initializer exact source/semantic provenance mismatch")
    path = output/INITIAL
    manifest = _numeric(path, {n: job["details"]["files"][INITIAL+"/"+n] for n in ("manifest.json", "state.npz")},
        source, original, provenance["fresh_rng_key"])
    digest = w._sha(output/"provenance.json")
    receipt = r._brake_receipt(digest, manifest) | dict(status="REACH20_INITIALIZED", untrained_semantics=True,
        pretraining_baseline_evaluation_required=True, task_horizon_s=20.)
    result = w._read(output/"result.json")
    if (w._read(output/"initializer.json") != receipt or any(result.get(k) != v for k, v in receipt.items())
            or manifest.get("curriculum") != _history(original, provenance, digest)
            or manifest.get("external_cost_totals") is not None or contract is not None and manifest["contracts"] != contract):
        raise ValueError("Reach initializer exact contract/history/receipt mismatch")
    if purpose == "train":
        baseline = False
        for candidate in w._own_jobs(supervisor):
            ec = candidate["config"]
            if (candidate["state"] != "succeeded" or ec.get("operation") != "evaluate"
                    or any(ec.get(k) != c.get(k) for k in ("controller", "phase", "horizon_s", "seed", "bank_job", "task_list"))
                    or ec.get("checkpoint_job") != job["id"] or ec.get("checkpoint") != INITIAL
                    or any(candidate["sources"].get(n) != sha for n, sha in w._physical_sources().items())):
                continue
            sealed = w._producer(supervisor, candidate["id"], ("gpu_eval",), ("evaluation.json",))
            evaluation = w._read(Path(sealed["output"])/"evaluation.json")
            baseline |= (evaluation.get("complete") is True and evaluation.get("catalog_complete") is True
                and evaluation.get("stats_adaptation") is False and evaluation.get("optimizer_updates") == 0
                and evaluation.get("contracts") == manifest["contracts"]
                and evaluation.get("frozen_checkpoint") == dict(job=job["id"], artifact=INITIAL, sha256=manifest["state_sha256"]))
        if not baseline:
            raise ValueError("Reach20 training requires the complete current frozen initializer baseline first")
    return path, manifest
