"""Sealed target10/636 NumPy actor and measured Native encoder, never replay.

The nine-action portable ABI is deliberately not accepted here. CPU JAX is used
only by explicit supervised export to prove the complete learner mapping.
"""
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import sys
import zipfile

import numpy as np

from scripts import contact_task_policy as numeric
from scripts import contact_task_worker as w

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "contact_task_target_portable_policy_v1"
GAUSSIAN_SCHEMA = "contact_task_target_gaussian_policy_v1"
REACH_SCHEMA = "contact_task_reach20_portable_policy_v1"
REACH_GAUSSIAN_SCHEMA = "contact_task_reach20_gaussian_policy_v1"
ABI = "contact_task_target_motor_v1"
MODE = "task_space_target"
FILES = ("target-policy.npz", "target-policy.json")
LIMBS = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
SOURCE_WORKER = "bc54962ebcfc6085cd6ced2b7a4d2f3ac60ab56311193637b2e8a71f27dae277"
ARRAY_SHAPES = numeric.ARRAY_SHAPES
GAUSSIAN_ARRAY_SHAPES = ARRAY_SHAPES | dict(log_std=(26,))
MEAN_ADAPTER_SOURCE = "5c7ea74ad3cd810468b757f0d11327c95902ceac5fcf8fef15b7fac7c9dc3ebb"
DISTRIBUTION = dict(schema="contact_task_frozen_gaussian_v1", learned_log_std_leaf="leaf_0008",
    latent_mean="2*tanh(raw_actor_mean/2)", log_std_clip=[-7., .5],
    action="tanh(bounded_latent_mean+exp(clipped_learned_log_std)*standard_normal)",
    active_actions=10, carrier_size=26, inactive_carrier="exact_zero", policy_period_s=.2,
    stats_adaptation=False, optimizer_updates=0, prng_bitwise_equivalence=False)
observation_layout = numeric.observation_layout


def _contract(manifest):
    api = w._pure()
    mode = manifest.get("contracts", {}).get("action", {}).get("interface", MODE)
    if mode not in (MODE, api.stance.REACH_MODE):
        raise ValueError("Unsupported portable ten-action controller")
    abi, _ = api.brake.action_contract(mode)
    horizon = 20. if mode == api.stance.REACH_MODE else 12.
    baseline = api.layout.ClimberProfile("baseline").to_dict()
    expected = dict(model_abi=dict(family=w.FAMILY, nq=32, nv=31, nu=25, neq=8),
        observation=dict(id=w.OBSERVATION, size=636, hold_slots=8,
            task_feature_names=list(api.task.FEATURE_NAMES), layout=observation_layout()),
        action=dict(id=abi, interface=mode, size=26, active_actions=10,
            environment_size=10, inactive_carrier="exact_zero"), profile="baseline")
    contracts = manifest.get("contracts", {})
    env = contracts.get("environment", {})
    backend = env.get("backend_contract", {})
    expected["environment"] = dict(controller=api.stance.controller_contract(numeric.controller_descriptor(), mode),
        physical_profile=baseline, network_contract=dict(model_abi=dict(nq=32, nv=31, nu=25, neq=8),
            physical_profile=baseline, hold_slots=8, source_supports=4, prospective_targets=4,
            task_schema="contact_task_v1", goal_schema="actual_compiled_canonical_END_frames_v1"),
        reward_spec=api.reward.scaled_spec(), contact_numerics=api.contact.contact_numerics(),
        backend_contract=backend, layout_registry_sha256=w._sha(api.layout.CONTRACT), contact_policy=w.CONTACT_POLICY,
        horizon_s=horizon, inner_period_s=.02, physics_timestep_s=.002, policy_period_s=.2)
    if (manifest.get("schema") != "boulder_gpu_learner_v1" or contracts != expected
            or manifest.get("config") != w._ppo_profile(10) or manifest.get("versions") != numeric.VERSIONS
            or manifest.get("dynamics_state_saved") is not False
            or manifest.get("resume_semantics") != "fresh_admitted_episode_resets_not_bit_exact_rollout"
            or manifest.get("curriculum", {}).get("teacher_free") is not True
            or manifest.get("curriculum", {}).get("stage") != w.FAMILY
            or backend.get("schema") != "contact_task_backend_versions_v1"
            or backend.get("requirements_sha256") != {n: w._sha(ROOT/n) for n in w.REQUIREMENTS}
            or any(backend.get("installed_versions", {}).get(n) != v for n, v in numeric.VERSIONS.items())):
        raise ValueError("Require exact target10/636/contact100/reward-v3 learner contract")
    return contracts


def _source_seals(job):
    from scripts.research_import import (REVIEWED_GAUSSIAN_TARGET_BRIDGES, REVIEWED_NATIVE_TARGET_BRIDGES,
        REVIEWED_TARGET_BRIDGES, REVIEWED_PROGRESSION_BRIDGES, REVIEWED_PROGRESSION_SOURCES,
        REVIEWED_REACH_TRACKING_BRIDGES, REVIEWED_REACH_CLEARANCE_BRIDGES, REVIEWED_REACH20_BRIDGES,
        REVIEWED_POSTSTOP_OBSERVATION_BRIDGES)
    current, sources = w._physical_sources(), job.get("sources", {})
    for name, sha in current.items():
        old = SOURCE_WORKER if name == "scripts/contact_task_worker.py" else REVIEWED_TARGET_BRIDGES.get(name, REVIEWED_PROGRESSION_SOURCES.get(name))
        reviewed = {old, REVIEWED_NATIVE_TARGET_BRIDGES.get(name)} - {None}
        if sha == REVIEWED_POSTSTOP_OBSERVATION_BRIDGES.get(name):
            reviewed |= {epoch.get(name) for epoch in (REVIEWED_GAUSSIAN_TARGET_BRIDGES,
                REVIEWED_PROGRESSION_BRIDGES, REVIEWED_REACH_TRACKING_BRIDGES,
                REVIEWED_REACH_CLEARANCE_BRIDGES, REVIEWED_REACH20_BRIDGES)} - {None}
        if sources.get(name) != sha and not (sources.get(name) in reviewed
                and sha in (REVIEWED_NATIVE_TARGET_BRIDGES.get(name), REVIEWED_GAUSSIAN_TARGET_BRIDGES.get(name),
                    REVIEWED_PROGRESSION_BRIDGES.get(name), REVIEWED_REACH_TRACKING_BRIDGES.get(name),
                    REVIEWED_REACH_CLEARANCE_BRIDGES.get(name), REVIEWED_REACH20_BRIDGES.get(name),
                    REVIEWED_POSTSTOP_OBSERVATION_BRIDGES.get(name))):
            raise ValueError("Unreviewed target actor source epoch: " + name)
    with zipfile.ZipFile(Path(job["output"])/"source.zip") as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate archived target source names")
        import hashlib
        for name in current:
            if hashlib.sha256(archive.read(name)).hexdigest() != sources[name]:
                raise ValueError("Archived target source seal mismatch")
    return {name: sources[name] for name in current}


def _infer(values, metadata):
    if metadata.get("policy_sampling", "mean") not in ("mean", "frozen_gaussian"):
        raise ValueError("Unknown target policy sampling")
    std_scale = w._policy_sampling_std_scale(metadata)
    gaussian = metadata.get("policy_sampling", "mean") == "frozen_gaussian"
    if set(values) != set(GAUSSIAN_ARRAY_SHAPES if gaussian else ARRAY_SHAPES):
        raise ValueError("Target distribution array inventory mismatch")
    arrays = numeric._arrays({k: values[k] for k in ARRAY_SHAPES})
    if gaussian:
        raw = np.asarray(values["log_std"])
        if raw.shape != (26,) or raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ValueError("Require finite float32 learned log_std[26]")
        arrays["log_std"] = raw.copy()
        arrays["log_std"].flags.writeable = False
        seed = metadata.get("policy_sampling_seed")
        if type(seed) is not int or not 0 <= seed <= 0xffffffff:
            raise ValueError("Require explicit uint32 Native Gaussian sampling seed")
        rng = np.random.Generator(np.random.PCG64(seed))
    variance = (arrays["stats_m2"]/np.maximum(arrays["stats_count"], np.float32(1.))
        if arrays["stats_count"] > 1 else np.ones(636, np.float32))
    scale = np.sqrt(np.maximum(variance, np.float32(1e-4)))

    def distribution(observations):
        hidden = np.asarray(observations, np.float32)
        if hidden.ndim < 1 or hidden.shape[-1] != 636 or not np.isfinite(hidden).all():
            raise ValueError("Require finite current target [...,636] observation")
        hidden = np.clip((hidden-arrays["stats_mean"])/scale, -10., 10.)
        for i in range(2):
            hidden = np.tanh(hidden @ arrays[f"hidden{i}_w"]+arrays[f"hidden{i}_b"])
        mean = hidden @ arrays["actor_w"]+arrays["actor_b"]
        bounded = np.float32(2.)*np.tanh(mean/np.float32(2.))
        return bounded, np.broadcast_to(np.clip(arrays["log_std"], -7., .5), bounded.shape)

    def infer(observations):
        if gaussian:
            mean, log_std = distribution(observations)
            latent = mean+np.exp(log_std)*np.float32(std_scale)*rng.standard_normal(mean.shape, dtype=np.float32)
            action = np.tanh(latent).astype(np.float32)
        else:
            hidden = np.asarray(observations, np.float32)
            if hidden.ndim < 1 or hidden.shape[-1] != 636 or not np.isfinite(hidden).all():
                raise ValueError("Require finite current target [...,636] observation")
            hidden = np.clip((hidden-arrays["stats_mean"])/scale, -10., 10.)
            for i in range(2):
                hidden = np.tanh(hidden @ arrays[f"hidden{i}_w"]+arrays[f"hidden{i}_b"])
            mean = hidden @ arrays["actor_w"]+arrays["actor_b"]
            action = np.tanh(np.float32(2.)*np.tanh(mean/np.float32(2.))).astype(np.float32)
        action[..., 10:] = 0.
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite target actor inference")
        infer.calls += 1
        return action

    infer.arrays, infer.metadata, infer.calls = arrays, deepcopy(metadata), 0
    if gaussian:
        infer.distribution = distribution
    return infer


def from_numeric_checkpoint(path, *, pins, policy_sampling="mean", policy_sampling_seed=None, policy_sampling_std_scale=1.):
    path = Path(path)
    for name in ("manifest.json", "state.npz"):
        file = path/name
        if file != file.resolve() or not file.is_file() or pins.get(name) != w._sha(file):
            raise ValueError("Target numeric checkpoint pin mismatch")
    manifest = w._read(path/"manifest.json")
    _contract(manifest)
    if manifest.get("arrays") != numeric.numeric_inventory() or manifest.get("state_sha256") != pins["state.npz"]:
        raise ValueError("Require complete exact 41-leaf target learner inventory")
    w._numeric_state(path/"state.npz", manifest)
    mapping = dict(actor_b=0, actor_w=1, hidden0_b=4, hidden0_w=5,
        hidden1_b=6, hidden1_w=7, stats_count=29, stats_mean=30, stats_m2=31)
    if policy_sampling not in ("mean", "frozen_gaussian"):
        raise ValueError("Unknown target policy sampling")
    if policy_sampling == "frozen_gaussian":
        mapping["log_std"] = 8
    metadata = dict(policy_sampling=policy_sampling, policy_sampling_seed=policy_sampling_seed,
        policy_sampling_std_scale=policy_sampling_std_scale)
    with np.load(path/"state.npz", allow_pickle=False) as archive:
        infer = _infer({name: archive[f"leaf_{i:04d}"] for name, i in mapping.items()}, metadata)
        arrays = infer.arrays
        if any(float(archive[f"leaf_{i:04d}"]) < 0 for i in (9, 32, 33, 34, 35, 36, 37)):
            raise ValueError("Negative target learner counter")
    if any(w._sha(path/n) != pins[n] for n in pins):
        raise ValueError("Target checkpoint changed during restore")
    return infer, arrays, manifest


def _request(c, *, native=False):
    w._policy_sampling(c)
    w._policy_sampling_std_scale(c)
    reach = c.get("controller") == w._pure().stance.REACH_MODE
    horizon = w._task_horizon(c)
    if (c.get("controller") not in (MODE, w._pure().stance.REACH_MODE) or c.get("phase") != "contact_physical"
            or c.get("native_control") != "closed_loop" or c.get("horizon_s", 12.) != horizon
            or not c.get("checkpoint_job") or not c.get("checkpoint") or not c.get("bank_job")
            or c.get("perturb", False) or c.get("prior_job") is not None or c.get("prior_checkpoint") is not None
            or c.get("operation") != ("native" if native else "export")
            or c.get("mode") != ("native_qual" if native else "pose_opt")
            or native and not c.get("trace_job")
            or not native and (c.get("trace_job") is not None or c.get("updates") != 0 or c.get("decisions") != 0)):
        raise ValueError("Require explicit target closed-loop physical export/Native checkpoint and fresh validated bank")
    tasks = c.get("task_list")
    if not isinstance(tasks, list) or not tasks or native and len(tasks) != 1:
        raise ValueError("Require explicit target tasks")
    for raw in tasks:
        task = w._pure().task.validate_task(raw)
        if reach:
            if task["operation"] != "transfer" or task["moving_limb"] not in LIMBS[:2]:
                raise ValueError("Reach20 Native supports hand transfer only")
            continue
        if task["operation"] not in ("rest", "prepare", "unload", "release") or (task["operation"] != "rest"
                and task["moving_limb"] not in LIMBS[:2]):
            raise ValueError("Unsupported target Native task: rest/hand prepare/unload/release only; transfer not admitted")


def _prove(c, budget, supervisor, bank=None):
    """Fresh target proof is mandatory; archived proof authenticates exposure only."""
    sealed = w.load_bank(c, supervisor, validated=True)
    if bank is not None and bank != sealed:
        raise ValueError("Target Native bank differs from sealed validated bank")
    bank = sealed
    if "contact_adoption" not in bank or "edge_probe" in bank:
        raise ValueError("Target export requires the explicitly adopted contact100 bank")
    _, target = w._spec(c, bank)
    w._admission(c, bank, supervisor, target)
    witnesses = w._native_admission(c, bank, target, supervisor, budget)
    name = c["checkpoint"]
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Require bounded explicit target checkpoint")
    science = None
    if w._science_authority(supervisor):
        from scripts import track_a_science as science
        science.authority(supervisor)
        if supervisor.get(c["checkpoint_job"])["config"].get("operation") == "import":
            path, manifest = science.imported_checkpoint(c, supervisor, portable=True)
            producer = w._producer(supervisor, c["checkpoint_job"], ("pose_opt",), ("provenance.json",))
            provenance = w._read(path.parent/"provenance.json")
            source = provenance["source"]
            if source["role"] != "train":
                raise ValueError("Portable source requires actual historical teacher-free RL, never untrained initializer promotion")
            pins = {n: producer["details"]["files"][name+"/"+n] for n in ("manifest.json", "state.npz")}
            infer, arrays, restored = from_numeric_checkpoint(path, pins=pins,
                policy_sampling=w._policy_sampling(c)[0], policy_sampling_seed=w._policy_sampling(c)[1],
                policy_sampling_std_scale=w._policy_sampling_std_scale(c))
            if restored != manifest or manifest["contracts"]["environment"]["physical_profile"] != bank["physical_parameters"]:
                raise ValueError("Imported portable source differs from current physical profile")
            proof = dict(scientific_authorization_id=science.AUTH_ID,
                source_checkpoint=dict(job=producer["id"], checkpoint=name,
                    manifest_sha256=pins["manifest.json"], state_sha256=pins["state.npz"]),
                original_source_checkpoint=dict(job=source["job"], checkpoint=source["checkpoint"],
                    manifest_sha256=source["files"][name+"/manifest.json"], state_sha256=source["files"][name+"/state.npz"]),
                frozen_import_provenance=dict(job=producer["id"], sha256=w._sha(path.parent/"provenance.json"),
                    old_producer_promoted=False, fresh_RL_training=False, inherited_qualification=False),
                historical_training_exposure=deepcopy(source), source_seals=source["sources"],
                archived_qualification_bindings=[], target_qualification=target, current_native_witnesses=witnesses,
                implementation_sources=science.implementation_sources(producer))
            return infer, arrays, manifest, proof, path
    producer = w._producer(supervisor, c["checkpoint_job"], ("gpu_train",), (name+"/manifest.json", name+"/state.npz"))
    if science is not None:
        science.implementation_sources(producer)
    pc = producer["config"]
    mode, horizon = c["controller"], w._task_horizon(c)
    if pc.get("operation") != "train" or pc.get("controller") != mode or pc.get("phase") != "contact_physical":
        raise ValueError("Target NN source must be succeeded actual target training, never initializer promotion")
    source_seals = _source_seals(producer)
    path = Path(producer["output"])/name
    pins = {n: producer["details"]["files"][name+"/"+n] for n in ("manifest.json", "state.npz")}
    sampling, sampling_seed = w._policy_sampling(c)
    infer, arrays, manifest = from_numeric_checkpoint(path, pins=pins,
        policy_sampling=sampling, policy_sampling_seed=sampling_seed, policy_sampling_std_scale=w._policy_sampling_std_scale(c))
    if manifest["contracts"]["action"]["interface"] != mode or manifest["contracts"]["environment"]["horizon_s"] != horizon:
        raise ValueError("Portable request differs from exact controller/task budget")
    history, contracts = manifest["curriculum"], manifest["contracts"]
    jobs = history.get("jobs", [])
    if not jobs or producer["id"] not in jobs or not history.get("qualification_history"):
        raise ValueError("Missing actual target training/exposure history")
    trained = set()
    for identity in jobs:
        budget.check()
        job = w._producer(supervisor, identity, ("gpu_train",), ("result.json",))
        _source_seals(job)
        result = w._read(Path(job["output"])/"result.json")
        if (job["config"].get("operation") != "train" or job["config"].get("controller") != mode
                or result.get("contracts") != contracts or result.get("BC_attempts") != 0
                or result.get("teacher_targets") is not False or result.get("imitation") is not False
                or not result.get("completed_updates", 0) > 0 or not result.get("RL_transitions", 0) > 0):
            raise ValueError("Require actual teacher-free target training, no initializer or BC promotion")
        trained.add(job["config"].get("bank_job"))
    archived, exposed, matched = [], set(), False
    for entry in history["qualification_history"]:
        budget.check()
        if entry.get("bank_job") not in trained:
            raise ValueError("Target exposure history not bound to training")
        job = w._producer(supervisor, entry["bank_job"], ("gpu_validate",), ("validated-bank.json", "qualification.json"))
        seals = _source_seals(job)
        source_bank = w._read(Path(job["output"])/"validated-bank.json")
        w._bank_identity(source_bank, job["config"])
        unpinned = deepcopy(source_bank)
        unpinned.pop("physical_signature_sha256", None)
        _, spec = w._spec(job["config"], unpinned)
        spec["physical_signature_sha256"] = w._physical_signature(source_bank, sources=seals,
            horizon_s=w._task_horizon(job["config"]))
        report = w._read(Path(job["output"])/"qualification.json")
        rebuilt = w._qualification(spec, source_bank, report["trials"])
        rebuilt["effective_options"] = report.get("effective_options", [])
        if (job["config"].get("operation") != "validate" or job["config"].get("controller") != mode
                or source_bank["layout"]["partition"] != "train" or entry.get("binding") != spec
                or entry.get("qualification_sha256") != w._digest(report) or report.get("binding") != spec
                or source_bank.get("task_qualification") != report or rebuilt != report
                or report.get("training_gate") is not True):
            raise ValueError("Archived target task/source qualification mismatch")
        required = {(s["id"], t) for s in source_bank["starts"] for t in spec["task_ids"]}
        proven = set()
        for witness in entry.get("native_witnesses", []):
            nj = w._producer(supervisor, witness.get("job"), ("native_qual",), ("qualification.json",))
            nr = w._read(Path(nj["output"])/"qualification.json")
            cold = next((s for s in source_bank["starts"] if s["id"] == nr.get("start_id")), None)
            task = nr.get("task", {})
            event = task.get("context", {}).get("completion_mode") == "event"
            steps = nr.get("task_intervals", -1)
            if (witness.get("qualified") is not True or _source_seals(nj) != seals
                    or witness.get("qualification_sha256") != nj["details"]["files"]["qualification.json"]
                    or nj["config"].get("operation") != "native" or nj["config"].get("controller") != mode
                    or nj["config"].get("native_control", "positive") != "positive"
                    or nr.get("physical_signature_sha256") != spec["physical_signature_sha256"]
                    or nr.get("task_success") is not True or nr.get("physical_valid") is not True
                    or nr.get("status") != ("TASK_SUCCESS" if event else "HORIZON")
                    or cold is None or nr.get("cold_qpos") != cold["qpos"]
                    or nr.get("model_sha256") != spec["model_xml_sha256"] or nr.get("horizon_s") != horizon
                    or type(steps) is not int or not 0 < steps <= round(horizon/.002) or not event and steps != round(horizon/.002)
                    or nr.get("source_preparation_intervals") != 1250 or nr.get("native_intervals") != 1250+steps
                    or nr.get("learned_inference") is not False or nr.get("policy_inference_calls") != 0
                    or witness.get("start_id") != nr.get("start_id") or witness.get("task_id") != nr.get("task_id")):
                raise ValueError("Archived target Native witness mismatch")
            proven.add((nr["start_id"], nr["task_id"]))
        if not required <= proven:
            raise ValueError("Incomplete archived target Native source/task history")
        keys = ("controller", "layout_geometry_id", "model_xml_sha256", "source_sha256", "start_ids")
        matched |= all(spec[k] == target[k] for k in keys) and set(target["task_ids"]) <= set(spec["task_ids"])
        exposed.add(spec["layout_geometry_id"])
        archived.append(spec)
    if (not matched or not history.get("trained_geometry_ids") or not set(history["trained_geometry_ids"]) <= exposed
            or contracts["environment"]["physical_profile"] != bank["physical_parameters"]):
        raise ValueError("Target model/candidates/tasks differ from authenticated training exposure")
    proof = dict(source_checkpoint=dict(job=producer["id"], checkpoint=name,
        manifest_sha256=pins["manifest.json"], state_sha256=pins["state.npz"]), source_seals=source_seals,
        archived_qualification_bindings=archived, target_qualification=target, current_native_witnesses=witnesses,
        implementation_sources={**w._physical_sources(), "scripts/contact_task_target_policy.py": w._sha(Path(__file__)),
            "scripts/contact_task_policy.py": w._sha(ROOT/"scripts/contact_task_policy.py")})
    if science is not None:
        proof.update(scientific_authorization_id=science.AUTH_ID, implementation_sources=science.implementation_sources())
    return infer, arrays, manifest, proof, path


def _cpu_restore(path, manifest, arrays):
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        raise ValueError("Target export requires explicit CPU-only JAX selection")
    import jax
    if any(d.platform != "cpu" for d in jax.devices()):
        raise ValueError("Target export requires CPU-only JAX")
    spec = importlib.util.spec_from_file_location("_target_policy_learning", ROOT/"src/boulder_v1/gpu_learning.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    try:
        spec.loader.exec_module(g)
        learner, cfg, restored = g.load_checkpoint(path, expected_contracts=manifest["contracts"])
        template = g.init_learner(636, config=cfg)
        inventory = {f"leaf_{i:04d}": dict(shape=list(v.shape), dtype=str(v.dtype))
            for i, v in enumerate(jax.tree.leaves(template))}
        if (restored != manifest or vars(cfg) != w._ppo_profile(10) or inventory != numeric.numeric_inventory()
                or any(int(getattr(learner, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Target full CPU learner/template/config/zero-BC mismatch")
        actual = numeric._arrays(dict(hidden0_w=learner.params["hidden"][0]["w"], hidden0_b=learner.params["hidden"][0]["b"],
            hidden1_w=learner.params["hidden"][1]["w"], hidden1_b=learner.params["hidden"][1]["b"],
            actor_w=learner.params["actor"]["w"], actor_b=learner.params["actor"]["b"], stats_count=learner.stats.count,
            stats_mean=learner.stats.mean, stats_m2=learner.stats.m2))
        if "log_std" in arrays:
            actual["log_std"] = np.asarray(learner.params["log_std"])
        if any(not np.array_equal(actual[k], arrays[k]) for k in actual):
            raise ValueError("Target CPU semantic parameter mapping mismatch")
        obs = np.concatenate((np.zeros((1, 636), np.float32),
            np.random.default_rng(636).normal(size=(7, 636)).astype(np.float32), np.full((1, 636), 1e4, np.float32)))
        expected, action = np.asarray(g.infer(learner, obs, config=cfg)), _infer({k: arrays[k] for k in ARRAY_SHAPES}, {})(obs)
        if not np.allclose(action, expected, rtol=2e-5, atol=2e-6):
            raise ValueError("Actual target10 CPU JAX/NumPy parity failed")
        parity = dict(reference="actual_CPU_g.infer_target10", observations=len(obs), reference_calls=1, numpy_calls=1,
            rtol=2e-5, atol=2e-6, max_absolute_error=float(np.max(np.abs(action-expected))), physical_conformance=False)
        if "log_std" in arrays:
            reference = g.actor_critic(learner.params, g.normalize(learner.stats, obs), cfg.actor_mean_bound)[:2]
            actor = _infer(arrays, dict(policy_sampling="frozen_gaussian", policy_sampling_seed=0))
            actual = actor.distribution(obs)
            if any(not np.allclose(a, b, rtol=2e-5, atol=2e-6) for a, b in zip(actual, reference)):
                raise ValueError("Target CPU JAX/NumPy distribution parameter parity failed")
            parity["distribution_parameters"] = dict(reference="actual_CPU_g.actor_critic_normalize",
                reference_calls=1, numpy_calls=1,
                bounded_mean_max_absolute_error=float(np.max(np.abs(actual[0]-np.asarray(reference[0])))),
                clipped_log_std_max_absolute_error=float(np.max(np.abs(actual[1]-np.asarray(reference[1])))),
                learned_log_std_exact=True, prng_bitwise_equivalence=False, random_draws=0)
        return parity
    finally:
        sys.modules.pop(spec.name, None)


def export(c, budget, output, supervisor):
    from scripts.research_import import _authority, ZERO
    if w._science_authority(supervisor):
        from scripts.track_a_science import authority as _authority
    _authority(supervisor)
    _request(c)
    job, output = budget.job, Path(output)
    live = supervisor.get(job["id"])
    if (c != job["config"] or live.get("config") != c or live.get("state") != "running"
            or output != output.resolve() or not output.is_dir() or output != Path(job["output"])
            or output != Path(supervisor.directory)/job["id"] or live.get("output") != str(output)
            or job.get("quota") != ZERO or budget.actual != ZERO
            or job.get("authorization_sha256") != supervisor._authorization_sha256):
        raise ValueError("Require current supervised zero-resource target portable export")
    budget.check()
    supervisor.integrity(job)
    _, arrays, manifest, proof, path = _prove(c, budget, supervisor)
    sampling, sampling_seed = w._policy_sampling(c)
    gaussian = sampling == "frozen_gaussian"
    reach = c["controller"] == w._pure().stance.REACH_MODE
    parity = _cpu_restore(path, manifest, arrays)
    if _prove(c, budget, supervisor)[2:4] != (manifest, proof):
        raise ValueError("Target source/qualification changed during export")
    supervisor.integrity(job)
    if budget.actual != ZERO:
        raise ValueError("Target export consumed forbidden physical/learning resources")
    with (output/FILES[0]).open("xb") as stream:
        np.savez(stream, **arrays)
    packet = dict(schema=(REACH_GAUSSIAN_SCHEMA if gaussian else REACH_SCHEMA) if reach else GAUSSIAN_SCHEMA if gaussian else SCHEMA,
        abi=manifest["contracts"]["action"]["id"], source_manifest=manifest, **proof,
        arrays={k: list(v) for k, v in (GAUSSIAN_ARRAY_SHAPES if gaussian else ARRAY_SHAPES).items()},
        portable_policy_sha256=w._sha(output/FILES[0]), policy_sampling=sampling, policy_sampling_seed=sampling_seed,
        deterministic=not gaussian, stats_adaptation=False, optimizer_updates=0, BC_attempts=0, cpu_parity=parity,
        supported_native_tasks=["hand_transfer"] if reach else ["rest", "hand_prepare", "hand_unload", "hand_release"], frame_replay=False)
    if reach:
        packet.update(task_horizon_s=20., task_budget_contract="contact_task_reach20_v1")
    if "policy_sampling_std_scale" in c:
        packet["policy_sampling_std_scale"] = w._policy_sampling_std_scale(c)
    if gaussian:
        packet.update(distribution=deepcopy(DISTRIBUTION), native_rng="numpy_PCG64_standard_normal_float32",
            learned_log_std=arrays["log_std"].tolist())
        if "policy_sampling_std_scale" in c:
            packet["distribution"].update(policy_sampling_std_scale=w._policy_sampling_std_scale(c),
                action="tanh(bounded_latent_mean+policy_sampling_std_scale*exp(clipped_learned_log_std)*standard_normal)")
    w._write(output/FILES[1], packet)
    return dict(complete=True, status="TARGET_POLICY_EXPORTED", portable_policy={n: w._sha(output/n) for n in FILES},
        source_checkpoint=proof["source_checkpoint"], actor_calls=4 if gaussian else 2,
        actor_observations=(4 if gaussian else 2)*parity["observations"],
        policy_sampling=sampling, policy_sampling_seed=sampling_seed,
        policy_sampling_std_scale=w._policy_sampling_std_scale(c),
        stats_adaptation=False, optimizer_updates=0, physics_steps=0, BC_attempts=0, physical_conformance=False)


def load_np(path, pins):
    path = Path(path)
    files = (path, path.with_suffix(".json"))
    for file in files:
        if file != file.resolve() or not file.is_file() or pins.get(file.name) != w._sha(file):
            raise ValueError("Target portable external file/hash mismatch")
    packet = w._read(files[1])
    contract = _contract(packet.get("source_manifest", {}))
    reach = contract["action"]["interface"] == w._pure().stance.REACH_MODE
    current = {**w._physical_sources(), "scripts/contact_task_target_policy.py": w._sha(Path(__file__)),
        "scripts/contact_task_policy.py": w._sha(ROOT/"scripts/contact_task_policy.py")}
    from scripts.research_import import REVIEWED_NATIVE_TARGET_BRIDGES
    old = current | REVIEWED_NATIVE_TARGET_BRIDGES | {"scripts/contact_task_target_policy.py": MEAN_ADAPTER_SOURCE}
    gaussian = packet.get("schema") in (GAUSSIAN_SCHEMA, REACH_GAUSSIAN_SCHEMA)
    sources = packet.get("implementation_sources")
    scientific = "scientific_authorization_id" in packet
    if scientific:
        from scripts import track_a_science as science
        if packet["scientific_authorization_id"] != science.AUTH_ID:
            raise ValueError("Invalid portable scientific authority")
        current = science.implementation_sources()
    if (packet.get("schema") not in ((REACH_SCHEMA, REACH_GAUSSIAN_SCHEMA) if reach else (SCHEMA, GAUSSIAN_SCHEMA))
            or packet.get("abi") != contract["action"]["id"]
            or sources != current and not (not scientific and not gaussian and sources == old)
            or packet["source_manifest"].get("arrays") != numeric.numeric_inventory()
            or packet.get("portable_policy_sha256") != w._sha(path)
            or packet.get("arrays") != {k: list(v) for k, v in (GAUSSIAN_ARRAY_SHAPES if gaussian else ARRAY_SHAPES).items()}
            or packet.get("deterministic") is not (not gaussian) or packet.get("stats_adaptation") is not False
            or packet.get("optimizer_updates") != 0 or packet.get("BC_attempts") != 0
            or packet.get("frame_replay") is not False
            or packet.get("cpu_parity", {}).get("reference") != "actual_CPU_g.infer_target10"):
        raise ValueError("Target portable ABI/source/frozen metadata mismatch")
    if reach and (packet.get("task_horizon_s") != 20. or packet.get("task_budget_contract") != "contact_task_reach20_v1"):
        raise ValueError("Reach20 portable task budget mismatch")
    distribution = deepcopy(DISTRIBUTION)
    if "policy_sampling_std_scale" in packet:
        distribution.update(policy_sampling_std_scale=w._policy_sampling_std_scale(packet),
            action="tanh(bounded_latent_mean+policy_sampling_std_scale*exp(clipped_learned_log_std)*standard_normal)")
    if gaussian and (packet.get("policy_sampling") != "frozen_gaussian" or packet.get("distribution") != distribution
            or packet.get("native_rng") != "numpy_PCG64_standard_normal_float32"
            or packet.get("cpu_parity", {}).get("distribution_parameters", {}).get("reference") != "actual_CPU_g.actor_critic_normalize"):
        raise ValueError("Target Gaussian distribution/parity metadata mismatch")
    if not gaussian and packet.get("policy_sampling", "mean") != "mean":
        raise ValueError("Mean packet cannot be relabelled Gaussian")
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Duplicate target portable arrays")
        infer = _infer(archive, packet)
        if gaussian and packet.get("learned_log_std") != infer.arrays["log_std"].tolist():
            raise ValueError("Target learned log_std metadata mismatch")
    if any(w._sha(file) != pins[file.name] for file in files):
        raise ValueError("Target portable changed during restore")
    return infer


def native_policy(c, budget, supervisor, bank):
    _request(c, native=True)
    from scripts.research_import import _authority
    if w._science_authority(supervisor):
        from scripts.track_a_science import authority as _authority
    _authority(supervisor)
    _, arrays, manifest, proof, _ = _prove(c, budget, supervisor, bank)
    job = w._producer(supervisor, c["trace_job"], ("pose_opt",), FILES)
    _request(job["config"])
    infer = load_np(Path(job["output"])/FILES[0], job["details"]["files"])
    if (w._policy_sampling(job["config"]) != w._policy_sampling(c)
            or w._policy_sampling_std_scale(job["config"]) != w._policy_sampling_std_scale(c)
            or w._policy_sampling_std_scale(infer.metadata) != w._policy_sampling_std_scale(c)
            or (infer.metadata.get("policy_sampling", "mean"), infer.metadata.get("policy_sampling_seed")) != w._policy_sampling(c)
            or infer.metadata.get("source_manifest") != manifest or any(infer.metadata.get(k) != v for k, v in proof.items())
            or any(job["sources"].get(k) != v for k, v in proof["implementation_sources"].items())
            or any(not np.array_equal(infer.arrays[k], v) for k, v in arrays.items())):
        raise ValueError("Target export differs from exact checkpoint/current qualification")
    return infer


def observation_state(task, bank, pre_goal, *, controller=MODE, horizon_s=12.):
    """Fresh task clocks after 1250 physical preparation intervals, like GPU reset."""
    arrays = w._pure().task.task_arrays([task], bank["fixture_metadata"]["scene"], w._pure().layout.HOLD_ORDER)
    if controller == w._pure().stance.REACH_MODE:
        w._task_horizon(dict(controller=controller, phase="contact_physical", horizon_s=horizon_s))
    return dict(controller=controller, horizon_s=horizon_s,
        assigned=arrays["source_ids"][0].copy(), goals=arrays["target_ids"][0].copy(),
        separated=np.zeros(4, bool), support_ticks=np.zeros(4, int), release_ticks=np.zeros(2, int),
        ready_ticks=0, ready_previous=False, admitted=True, skill_complete=False, intervals=0,
        evidence=dict(force_baseline_N=np.zeros(4), force_ratios=np.zeros(4), force_baseline_available=False,
            source_window_s=0., task_window_s=0., separation_window_s=0., phase_index=0,
            source_ticks=0, task_ticks=0, landing_ticks=0, landing_window_s=0.,
            separation_samples=0, applied_target_reference_feasible=False,
            endpoint_target_reference_feasible=pre_goal["target_reference_feasible"],
            target_reference_feasible=pre_goal["target_reference_feasible"],
            applied_root_region_inside=False, endpoint_root_region_inside=_inside(task, pre_goal["root_position"])))


def _inside(task, position):
    region = task["root_region"]
    return bool(region is None or np.all(np.abs(np.asarray(position)-region["center_m3"]) <= region["half_size_m3"]))


def advance_observation_state(state, task, applied, endpoint, evidence, holds):
    """Record actual two-epoch moving fields; never infer separation from offload."""
    result = deepcopy(state)
    moving = LIMBS.index(task["moving_limb"]) if task["moving_limb"] else -1
    source = np.array([holds.index(task["source_contacts"][l]) for l in LIMBS])
    counts = applied["hold_contact_counts"][np.arange(4), source]+endpoint["hold_contact_counts"][np.arange(4), source]
    intent = {getattr(l, "value", l): h for l, h in endpoint["current_intent"].items()}
    attached_source = np.r_[(endpoint["hand_active_counts"] > 0)
        & np.array([intent[l] == task["source_contacts"][l] for l in LIMBS[:2]]), [False, False]]
    clear = (counts == 0) & (endpoint["source_gap_m"] > .0002) & ~attached_source
    base_separated = state["separated"] | ((np.arange(4) == moving) & clear)
    result["separated"] |= (np.arange(4) == moving) & evidence["released"]
    for i in range(2):
        if endpoint["hand_active_counts"][i] > 0:
            # The manager's actual current intent is available even when a grip
            # is invalid. Physical validity is checked separately by the owner.
            result["assigned"][i] = holds.index(intent[LIMBS[i]])
    result["release_ticks"] = np.where((endpoint["hand_active_counts"] == 0)
        & ~base_separated[:2], state["release_ticks"]+1, 0)
    ready = bool(evidence["ready"])
    result["ready_ticks"] = state["ready_ticks"]+1 if ready and state["ready_previous"] else 0
    result["ready_previous"] = ready
    # Supported Native tasks never move feet. Reject rather than fabricate their
    # target acquisition clocks if this owner is extended without implementing it.
    if moving >= 2:
        raise ValueError("Foot moving observation clocks not implemented")
    result["support_ticks"] = np.zeros(4, int)
    result["skill_complete"] = bool(task["operation"] == "transfer" and evidence["task_qualified"])
    old = state["evidence"]
    loads = np.array([s["loads_N"] for s in (applied, endpoint)])
    baseline = loads[0].copy() if state.get("intervals", 0) == 0 else old["force_baseline_N"]
    valid = np.isfinite(baseline) & (baseline > 0.) & np.isfinite(loads).all(axis=0) & (loads >= 0.).all(axis=0)
    ratios = np.divide(loads.max(axis=0), baseline, out=np.full(4, np.nan), where=valid)
    samples = old["separation_samples"]+1 if evidence["released_now"] and ready else 0
    phase = (4 if evidence["task_qualified"] else 3 if evidence["landed"] else
        2 if evidence["released_now"] else 1 if moving >= 0 and valid[moving]
        and ratios[moving] <= .5 and evidence["valid"] else 0)
    result["evidence"] = dict(evidence, force_baseline_N=baseline, force_ratios=ratios,
        force_baseline_available=bool(moving >= 0 and valid[max(moving, 0)]), phase_index=phase,
        separation_samples=samples, separation_window_s=max(samples-1, 0)*.002)
    result["intervals"] = state.get("intervals", 0)+1
    return result


def native_observation(model, data, scene, profile, manager, bank, pose, task, sample, state):
    """Measured task64 + base500 + tail72. Missing state is an error, not zero.

    Moving hand fields are encoded even for detached/source-separated/landed
    states. Execution admission remains restricted independently in _request.
    """
    api, layout = w._pure().task, w._pure().layout
    task = api.validate_task(task)
    if state.get("controller") == w._pure().stance.REACH_MODE and state.get("horizon_s") != 20.:
        raise ValueError("Reach20 observation requires the actual 20s task clock")
    if task["moving_limb"] in LIMBS[2:] or pose["contacts"] != task["source_contacts"]:
        raise ValueError("Unsupported Native target observation task/source")
    required_state = {"ticks", "commands", "reference", "rate", "previous_action", "feedforward", "plan_valid",
        "forbidden", "assigned", "goals", "separated", "support_ticks", "release_ticks", "ready_ticks",
        "admitted", "skill_complete", "ready_previous", "intervals", "evidence"}
    required_sample = {"hands", "native_contacts", "hand_active_counts", "hand_rows", "current_intent",
        "hold_gaps_m", "hold_contact_counts", "target_distance_m", "limb_positions"}
    required_evidence = {"force_baseline_N", "force_ratios", "force_baseline_available", "source_window_s",
        "task_window_s", "separation_window_s", "separation_samples", "phase_index", "target_reference_feasible",
        "source_ticks", "task_ticks", "landing_ticks", "landing_window_s",
        "applied_target_reference_feasible", "endpoint_target_reference_feasible",
        "applied_root_region_inside", "endpoint_root_region_inside"}
    if (not required_state <= state.keys() or not required_sample <= sample.keys()
            or not required_evidence <= state.get("evidence", {}).keys()):
        raise ValueError("Missing actual Native target636 sensor/controller/evidence field")
    for owner, names in ((data, ("qpos", "qvel", "qfrc_actuator", "geom_xpos", "geom_xmat", "subtree_com")),
            (model, ("jnt_range", "actuator_trnid", "actuator_gear"))):
        if any(not hasattr(owner, n) for n in names):
            raise ValueError("Missing actual Native target636 physical field")
    for name, shape in dict(commands=(9,), reference=(25,), rate=(25,), previous_action=(26,), feedforward=(25,),
            plan_valid=(2,), forbidden=(4, 8), assigned=(4,), goals=(4,), separated=(4,),
            support_ticks=(4,), release_ticks=(2,)).items():
        value = np.asarray(state[name])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Invalid actual target observation state: " + name)
    evidence = state["evidence"]
    for name in ("force_baseline_N", "force_ratios"):
        if np.shape(evidence[name]) != (4,):
            raise ValueError("Invalid actual target force evidence")
    if (type(state["ticks"]) not in (int, np.int32, np.int64) or state["ticks"] < 0
            or any(np.any(np.asarray(state[n]) < 0) for n in ("support_ticks", "release_ticks", "ready_ticks"))
            or any(np.asarray(state[n]).dtype.kind not in "iu" or np.any(np.asarray(state[n]) < 0)
                or np.any(np.asarray(state[n]) >= 8) for n in ("assigned", "goals"))
            or type(evidence["phase_index"]) not in (int, np.int32, np.int64) or not 0 <= evidence["phase_index"] < 5):
        raise ValueError("Invalid actual target IDs/clocks/phase")
    holds = tuple(r.id for r in scene.contact_regions)
    if holds != layout.HOLD_ORDER or profile.to_dict() != bank["physical_parameters"]:
        raise ValueError("Native target profile/H8 mismatch")
    arrays = api.task_arrays([task], bank["fixture_metadata"]["scene"], holds)
    if not np.array_equal(state["goals"], arrays["target_ids"][0]):
        raise ValueError("Actual target goals differ from bound task")
    moving = int(arrays["moving_codes"][0])
    by_name = {l.value: l for l in scene.start_configuration}
    intent = {getattr(l, "value", l): h for l, h in sample["current_intent"].items()}
    attachments = manager.active_attachments()
    hand_ids = np.full(2, -1, int)
    for i, limb in enumerate(LIMBS[:2]):
        active = manager.is_attached(by_name[limb])
        if active:
            hand_ids[i] = holds.index(attachments[by_name[limb]].region.id)
            if intent[limb] != holds[hand_ids[i]]:
                raise ValueError("Current managed hand intent mismatch")
        if (sample["hand_active_counts"][i] != int(active)
                or sample["hand_rows"][i] != 3*int(active)):
            raise ValueError("Actual hand equality/manager mismatch")
    gear = np.asarray(model.actuator_gear[:, 0])
    ranges = model.jnt_range[model.actuator_trnid[:, 0]]
    torque = np.asarray(data.qfrc_actuator[6:])/gear
    positions = np.array([data.site(l.lower()+"_site").xpos for l in LIMBS])
    if not np.allclose(positions, sample["limb_positions"], rtol=0, atol=1e-9):
        raise ValueError("Actual Native target END positions differ from sample")
    targets = np.array([data.site(("site_step_" if i >= 2 else "site_")+holds[state["goals"][i]]).xpos
        for i in range(4)])
    stamina = np.array([manager.stamina[by_name[l]] for l in LIMBS[:2]])
    loads = np.array([sample["hands"][by_name[l]]["load_N"] for l in LIMBS[:2]])
    quality = np.array([r.grip_quality for r in scene.contact_regions])
    capacity = profile.grip_capacity*quality[np.maximum(hand_ids, 0)]*stamina
    forces, slip, utilization, patch = (np.zeros((2, 8)) for _ in range(4))
    counts = np.zeros((4, 8), int)
    shoes = [model.geom(l.lower()+"_geom") for l in LIMBS[2:]]
    rotations = np.array([data.geom_xmat[g.id].reshape(3, 3) for g in shoes])
    weight = np.zeros(2)
    contact_fields = {"geom_ids", "assembled", "wrench_contact_frame_on_geom2", "tangential_speed_m_s",
        "friction_coefficient", "frame_world_from_contact", "point_world_m"}
    for row in sample["native_contacts"]:
        if not contact_fields <= row.keys():
            raise ValueError("Missing actual raw contact observation field")
        for i, limb in enumerate(LIMBS):
            gid, pair = model.geom(limb.lower()+"_geom").id, row["geom_ids"]
            if gid not in pair:
                continue
            side = int(pair[1] == gid)
            other = model.geom(pair[1-side]).name
            if not other.startswith("geom_") or other[5:] not in holds:
                continue
            h = holds.index(other[5:])
            counts[i, h] += 1
            if i < 2 or not row["assembled"]:
                continue
            f = i-2
            wrench = np.asarray(row["wrench_contact_frame_on_geom2"])
            fn, ft = float(wrench[0]), float(np.linalg.norm(wrench[1:3]))
            # Observation reductions use GPU's versioned cutoff, not the
            # independent stricter Native physical safety predicate.
            if fn > 1e-4:
                slip[f, h] = max(slip[f, h], row["tangential_speed_m_s"])
                utilization[f, h] = max(utilization[f, h], ft/max(row["friction_coefficient"]*fn, 1e-12))
            normal = (1. if side else -1.)*np.asarray(row["frame_world_from_contact"])[:, 0]
            region = scene.region(holds[h])
            surface = layout.canonical_geometry(region).foot_surface_frame.normal
            admitted = (any(a.value == "STEP" for a in region.affordances) and fn > 0.
                and rotations[f, :, 2] @ normal >= .9 and np.asarray(surface) @ normal >= .9
                and ft <= row["friction_coefficient"]*fn+1e-4)
            if not admitted:
                continue
            forces[f, h] += fn
            local = ((np.asarray(row["point_world_m"])-data.geom_xpos[gid]) @ rotations[f])/shoes[f].size
            if local[2] <= -.8:
                medial = local[0]*(1. if f == 0 else -1.)
                patch[f, :7] += fn*np.r_[local, local[1] >= .6, local[1] <= -.6, medial >= .6, medial <= -.6]
                weight[f] += fn
    patch[:, :7] /= np.maximum(weight[:, None], 1e-12)
    patch[:, 7] = weight > 0.
    if not np.array_equal(counts, sample["hold_contact_counts"]):
        raise ValueError("Actual raw/per-hold contact inventory mismatch")
    ids = np.r_[hand_ids, np.argmax(forces, axis=1)]
    gaps = np.asarray(sample["hold_gaps_m"])
    if gaps.shape != (4, 8) or not np.isfinite(gaps).all():
        raise ValueError("Missing actual per-hold gaps")
    hand_gaps = gaps[np.arange(2), np.maximum(hand_ids, 0)]
    active_hands = ((sample["hand_active_counts"] == 1) & (sample["hand_rows"] == 3) & (hand_ids >= 0)
        & np.isfinite(loads) & (loads >= 0.) & np.isfinite(capacity) & (capacity > 0.) & (loads <= capacity)
        & (hand_gaps > -.001) & (hand_gaps <= .01))
    active = np.r_[active_hands, (forces[np.arange(2), ids[2:]] > 5.) & (slip[np.arange(2), ids[2:]] <= .01)]
    prefix = api.task_features(arrays, positions[None], active[None], np.asarray(evidence["force_ratios"])[None],
        np.array([evidence["task_window_s"]]), np.array([evidence["phase_index"]], int),
        np.asarray(state["commands"])[None], data.qpos[None, :3], np.array([evidence["force_baseline_available"]]))[0]
    physical = profile.to_dict()
    region = task["root_region"]
    delta = np.asarray(region["center_m3"])-data.qpos[:3] if region is not None else np.zeros(3)
    root = model.body("climber_root").id
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    upper = np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in names])
    phase = 0 if not state["admitted"] else 5 if moving < 0 else 3 if state["separated"][moving] else 1
    base = (data.qpos, data.qvel, state["reference"], state["rate"], state["previous_action"],
        (targets-positions).ravel(), np.eye(8)[state["assigned"]].ravel(), np.eye(8)[state["goals"]].ravel(),
        np.arange(4) == moving, np.eye(6)[phase], stamina, loads/850., capacity/850., forces.ravel()/800., slip.ravel(),
        state["separated"], np.maximum(np.asarray(state["support_ticks"])-1, 0)*.002,
        [state["ready_ticks"]*.002], [state["ticks"]*.002],
        [v for k, v in physical.items() if k not in ("name", "power_scale")], torque, ranges.ravel(),
        np.asarray(state["forbidden"]).ravel(), (counts > 0).ravel(), np.asarray(state["release_ticks"])*.002,
        [state["admitted"]], [state["skill_complete"]], utilization.ravel(),
        [r.friction for r in scene.contact_regions], quality, sample["hand_active_counts"], sample["hand_rows"]/3.,
        rotations[:, :, 1:].ravel(), patch.ravel(),
        (data.subtree_com[root]-np.array([data.geom_xpos[g.id] for g in shoes])).ravel(), [np.sum(torque*torque*upper)])
    tail = (state["feedforward"]/gear, state["commands"], np.asarray(pose["qpos"])[7:], state["plan_valid"],
        [evidence[k] for k in ("source_window_s", "task_window_s", "separation_window_s")], delta,
        arrays["root_region_sizes"][0], [evidence["target_reference_feasible"]], [region is not None])
    for (name, width), value in zip((*numeric.BASE_BLOCKS, *numeric.TAIL_BLOCKS), (*base, *tail)):
        if np.size(value) != width:
            raise ValueError("Invalid actual target observation block: " + name)
    result = np.concatenate((prefix, *(np.asarray(v).ravel() for v in (*base, *tail)))).astype(np.float32)
    if result.shape != (636,) or not np.isfinite(result).all():
        raise ValueError("Missing/nonfinite actual target636 observation")
    return result
