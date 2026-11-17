"""Sealed H8/636 frozen-actor diagnostics, not checkpoint/physics migration.

Import, numeric restore, observation encoding and inference are NumPy-only.
Only supervised closed-loop export restores the exact learner on CPU. The
separate frozen-prior export keeps its unchanged admission and artifact contract.
"""
from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "contact_task_portable_policy_v1"
ABI = "contact_task_motor_v1"
OBSERVATION = "contact_task_observation_v1"
FAMILY = "contact_task_policy_v1"
FILES = ("portable-policy.npz", "portable-policy.json")
# Numeric pytree ABI from the sealed requirements-gpu.lock, not Native installs.
VERSIONS = dict(jax="0.8.2", optax="0.2.8")
# The first campaign epoch predates only the reviewed diagnostic adapters. Other
# historical owner revisions need an explicit compatibility review, not a wildcard.
ARCHIVED_OWNER_SOURCES = {
    "scripts/contact_task_native.py": "cb4a6a6703abff71d2178f88deb0e60fa7279df2ce0987b659ca171273bd7822",
    "scripts/contact_task_worker.py": "bbe6d3ad54a7a90979ac0060496607acf49ad2df124cc7cce43fe338206b86b8",
    "scripts/autonomous_contact_task_worker.py": "879e838dff9d9507810c081184877c5e4c2981ad8d482e3f557cbd2cb6fe4fcc"}
ARRAY_SHAPES = dict(hidden0_w=(636, 128), hidden0_b=(128,), hidden1_w=(128, 128),
    hidden1_b=(128,), actor_w=(128, 26), actor_b=(26,), stats_count=(),
    stats_mean=(636,), stats_m2=(636,))
BASE_BLOCKS = (("qpos", 32), ("qvel", 31), ("reference", 25), ("rate", 25),
    ("previous_action", 26), ("target_delta", 12), ("assigned", 32), ("goals", 32),
    ("moving", 4), ("phase", 6), ("stamina", 2), ("hand_load", 2), ("capacity", 2),
    ("foot_force", 16), ("foot_slip", 16), ("separated", 4), ("support_time", 4),
    ("readiness", 1), ("age", 1), ("profile", 13), ("torque", 25), ("ranges", 50),
    ("forbidden", 32), ("contact_presence", 32), ("release_time", 2), ("admitted", 1),
    ("skill_complete", 1), ("friction_utilization", 16), ("hold_friction", 8),
    ("hold_quality", 8), ("hand_active", 2), ("hand_rows", 2),
    ("shoe_toe_and_sole_axes", 12), ("sole_contact_patch", 16),
    ("COM_relative_to_shoes", 6), ("upper_squared_normalized_torque", 1))
TAIL_BLOCKS = (("feedforward", 25), ("commands", 9), ("cold_reference", 25),
    ("plan_valid", 2), ("source_task_separation_windows", 3), ("root_goal_delta", 3),
    ("root_half_size", 3), ("target_reference_feasible", 1), ("root_region_required", 1))


def _worker():
    from scripts import contact_task_worker
    return contact_task_worker


def observation_layout():
    result, offset = {"contact_task": [0, 64]}, 64
    for name, width in (*BASE_BLOCKS, *TAIL_BLOCKS):
        result[name] = [offset, offset + width]
        offset += width
    assert offset == 636
    return result


def controller_descriptor():
    return dict(id="contact_task_controller_v1", mode="task_space", action_scale=.25,
        reference_tau_s=1.5, integrator_rate_limit_rad_s=.5,
        effective_hinge_authority_rad_s=.125, acceleration_limit_rad_s2=2.,
        task_space_rates=[.025, .015, .02, .1, .35, .015, .015, -.5],
        command_bounds=[[-.1, .1], [-.05, .05], [-.08, .08], [-.2, .2], [0., 1.],
            [0., .03], [-.04, .04], [0., 1.], [-1., 1.]],
        motor_channel_25="selected_hand_grip_or_selected_foot_support_intent_not_both",
        gain_scale=1., reference_velocity_scale=0, allocation_period_intervals=50,
        allocator_order=["LEFT_FOOT", "RIGHT_FOOT", "LEFT_HAND", "RIGHT_HAND"],
        allocation="actual_valid_contacts_high_selected_any_limb_excluded_low",
        allocation_points="loaded_normal_weighted_sole_centroid_else_declared_admissible_mean",
        disabled_points="finite_cold_placeholder_with_exact_zero_Jacobian_block",
        pending_hand_release="excluded_before_motor_calculation_first_detachment_interval",
        capture="no_feedforward_credit_until_next_actual_admitted_sample",
        preparation="1250_actual_all4_native_intervals_cold_reference_retained",
        writes_physical_root_pose=False, applies_root_wrench=False, attaches_feet=False,
        injects_planned_reactions=False, inherits_source_qualification=False)


def numeric_inventory():
    # JAX sorts dict keys: actor, critic, hidden[0:2], log_std. Adam's mu/nu
    # repeat precisely that tree. ObsStats and LearnerState are namedtuples.
    params = [(26,), (128, 26), (1,), (128, 1), (128,), (636, 128),
        (128,), (128, 128), (26,)]
    specs = [(s, "float32") for s in params]
    specs += [((), "int32")] + [(s, "float32") for s in params * 2]
    specs += [((2,), "uint32"), ((), "float32"), ((636,), "float32"), ((636,), "float32")]
    specs += [((), "int32")] * 5 + [((), "float32")] + [((), "int32")] * 3
    return {f"leaf_{i:04d}": dict(shape=list(shape), dtype=dtype)
        for i, (shape, dtype) in enumerate(specs)}


def reward_descriptor():
    return dict(id="contact_task_reward_v2", failure_cost=100., effort_penalty=False,
        event_mode=dict(context="completion_mode=event", terminal_success_bonus=20.,
            time_cost_per_s=.5, living_ready_goal_qualified_reward=False,
            force_reach_geometry_progress="unchanged"),
        root_region_progress_per_m=10., reach_progress_per_m=30.,
        geometry_progress="previous_measured_distance_minus_current_initialized_at_reset",
        reach_geometry="actual_joint_xanchor_to_target_wrist_or_foot_END_necessary_lengths_only_not_success",
        hand_reach_interval_m=[.04, .58],
        foot_outer_reach_m=.42 + math.hypot(.4, .02) + math.hypot(.09, .025))


def _check_source_versions(sources):
    current = _worker()._physical_sources()
    if not isinstance(sources, dict) or any(not isinstance(sources.get(name), str)
            or len(sources[name]) != 64 or any(c not in "0123456789abcdef" for c in sources[name])
            or sources[name] != sha and (name not in ARCHIVED_OWNER_SOURCES or sources[name] != ARCHIVED_OWNER_SOURCES[name])
            for name, sha in current.items()):
        raise ValueError("Unsupported archived NN/action/observation/physics source version")
    return current


def _source_seals(job):
    """Authenticate archived bytes, allowing owner-only epoch changes, not NN changes."""
    sources = job.get("sources", {})
    current = _check_source_versions(sources)
    with zipfile.ZipFile(Path(job["output"]) / "source.zip") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archived source names")
        import hashlib
        for name in current:
            if hashlib.sha256(archive.read(name)).hexdigest() != sources[name]:
                raise ValueError("Archived source differs from producer source seals")
    return {name: sources[name] for name in current}


def _contract(manifest):
    w = _worker()
    api = w._pure()
    contracts = manifest.get("contracts", {})
    env = contracts.get("environment", {})
    baseline = api.layout.ClimberProfile("baseline").to_dict()
    observation = dict(id=OBSERVATION, size=636, hold_slots=8,
        task_feature_names=list(api.task.FEATURE_NAMES), layout=observation_layout())
    if (manifest.get("schema") != "boulder_gpu_learner_v1"
            or manifest.get("dynamics_state_saved") is not False
            or manifest.get("resume_semantics") != "fresh_admitted_episode_resets_not_bit_exact_rollout"
            or manifest.get("versions") != VERSIONS
            or manifest.get("config") != w._ppo_profile(9)
            or contracts.get("model_abi") != dict(family=FAMILY, nq=32, nv=31, nu=25, neq=8)
            or contracts.get("observation") != observation or contracts.get("profile") != "baseline"
            or contracts.get("action") != dict(id=ABI, interface="task_space", size=26, active_actions=9,
                environment_size=9, inactive_carrier="exact_zero")
            or any(k in contracts for k in ("baseline", "demonstrations"))
            or env.get("controller") != controller_descriptor()
            or env.get("physical_profile") != baseline
            or env.get("network_contract") != dict(model_abi=dict(nq=32, nv=31, nu=25, neq=8),
                physical_profile=baseline, hold_slots=8, source_supports=4, prospective_targets=4,
                task_schema="contact_task_v1", goal_schema="actual_compiled_canonical_END_frames_v1")
            or env.get("reward_spec") != reward_descriptor()
            or env.get("backend_contract", {}).get("schema") != "contact_task_backend_versions_v1"
            or env.get("backend_contract", {}).get("requirements_sha256") != {n: w._sha(ROOT / n) for n in w.REQUIREMENTS}
            or any(env.get("backend_contract", {}).get("installed_versions", {}).get(n) != v for n, v in VERSIONS.items())
            or env.get("layout_registry_sha256") != w._sha(api.layout.CONTRACT)
            or env.get("contact_policy") != w.CONTACT_POLICY
            or any(env.get(k) != v for k, v in dict(horizon_s=12., inner_period_s=.02,
                physics_timestep_s=.002, policy_period_s=.2).items())
            or manifest.get("curriculum", {}).get("teacher_free") is not True
            or manifest.get("curriculum", {}).get("stage") != FAMILY):
        raise ValueError("Require exact new636 scratch/9ACT/source contract; no historical459/718 migration")
    return contracts


def _arrays(values):
    if set(values) != set(ARRAY_SHAPES):
        raise ValueError("Portable numeric inventory mismatch")
    result = {}
    for name, shape in ARRAY_SHAPES.items():
        value = np.asarray(values[name])
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("Invalid portable float32 array: " + name)
        result[name] = value.copy()
        result[name].flags.writeable = False
    if result["stats_count"] < 0 or np.any(result["stats_m2"] < 0):
        raise ValueError("Invalid frozen observation statistics")
    return result


def _infer(values, metadata):
    a = _arrays(values)
    variance = a["stats_m2"] / np.maximum(a["stats_count"], np.float32(1.)) if a["stats_count"] > 1 else np.ones(636, np.float32)
    scale = np.sqrt(np.maximum(variance, np.float32(1e-4)))

    def infer(observations):
        hidden = np.asarray(observations, np.float32)
        if hidden.ndim < 1 or hidden.shape[-1] != 636 or not np.isfinite(hidden).all():
            raise ValueError("Require finite current [...,636] observations")
        hidden = np.clip((hidden - a["stats_mean"]) / scale, -10., 10.)
        for i in range(2):
            hidden = np.tanh(hidden @ a[f"hidden{i}_w"] + a[f"hidden{i}_b"])
        mean = hidden @ a["actor_w"] + a["actor_b"]
        action = np.tanh(np.float32(2.) * np.tanh(mean / np.float32(2.))).astype(np.float32)
        action[..., 9:] = 0.
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite frozen policy inference")
        return action

    infer.metadata = deepcopy(metadata)
    infer.arrays = a
    return infer


def from_numeric_checkpoint(path, *, pins, source_seals):
    """Externally sealed source only. No JAX, width heuristics or optimizer restore."""
    w, path = _worker(), Path(path)
    for name in ("manifest.json", "state.npz"):
        file = path / name
        if file != file.resolve() or not file.is_file() or pins.get(name) != w._sha(file):
            raise ValueError("Numeric checkpoint source pin mismatch")
    manifest = w._read(path / "manifest.json")
    _contract(manifest)
    # Bind explicit leaf semantics to inspected learning sources and locked versions.
    _check_source_versions(source_seals)
    w._numeric_state(path / "state.npz", manifest)
    if manifest.get("arrays") != numeric_inventory() or manifest.get("state_sha256") != pins["state.npz"]:
        raise ValueError("Require full exact learner shape/dtype inventory, not width matching")
    mapping = dict(actor_b=0, actor_w=1, hidden0_b=4, hidden0_w=5,
        hidden1_b=6, hidden1_w=7, stats_count=29, stats_mean=30, stats_m2=31)
    with np.load(path / "state.npz", allow_pickle=False) as archive:
        arrays = _arrays({name: archive[f"leaf_{i:04d}"] for name, i in mapping.items()})
    if any(w._sha(path / name) != pins[name] for name in ("manifest.json", "state.npz")):
        raise ValueError("Numeric checkpoint changed during restore")
    return _infer(arrays, dict(source_manifest=manifest, source_seals=source_seals)), arrays


def _source_checkpoint(c, supervisor):
    w = _worker()
    identity, name = c.get("checkpoint_job"), c.get("checkpoint")
    packet = None
    if identity is None:
        identity, name = c.get("prior_job"), c.get("prior_checkpoint")
        source = w._producer(supervisor, identity, ("gpu_train", "pose_opt"))
        if source["config"]["mode"] == "pose_opt":
            w._producer(supervisor, identity, ("pose_opt",), ("frozen-prior.json", "frozen-prior.npz"))
            packet = w._read(Path(source["output"]) / "frozen-prior.json")
            ref = packet.get("source_checkpoint", {})
            if (source["config"].get("operation") != "export" or packet.get("schema") != "contact_task_frozen_prior_v1"
                    or packet.get("state_artifact") != "frozen-prior.npz"
                    or packet.get("state_sha256") != w._sha(Path(source["output"]) / "frozen-prior.npz")
                    or name is not None and name != ref.get("checkpoint")):
                raise ValueError("Invalid frozen-prior source packet")
            identity, name = ref.get("job"), ref.get("checkpoint")
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Require an explicit sealed new636 checkpoint")
    job = w._producer(supervisor, identity, ("gpu_train",), (name + "/manifest.json", name + "/state.npz"))
    path = Path(job["output"]) / name
    manifest = w._read(path / "manifest.json")
    files = job["details"]["files"]
    if (job["config"].get("operation") != "train"
            or w._sha(path / "manifest.json") != files[name + "/manifest.json"]
            or manifest.get("state_sha256") != files[name + "/state.npz"]):
        raise ValueError("Require an actual training producer")
    if packet is not None and (packet.get("source_manifest") != manifest or packet.get("contracts") != manifest.get("contracts")
            or packet.get("observation") != manifest.get("contracts", {}).get("observation")
            or packet.get("state_sha256") != manifest.get("state_sha256")
            or packet["source_checkpoint"].get("manifest_sha256") != w._sha(path / "manifest.json")
            or packet.get("stats_adaptation") is not False or packet.get("optimizer_updates") != 0 or packet.get("BC_attempts") != 0):
        raise ValueError("Prior packet differs from authenticated numeric source")
    return job, path, manifest


def _prove(c, budget, supervisor, bank=None):
    """Current physical proof and archived actor provenance are different scopes."""
    w = _worker()
    sealed = w.load_bank(c, supervisor, validated=True)
    if bank is not None and sealed != bank:
        raise ValueError("Native bank differs from sealed target environment")
    bank = sealed
    _, target = w._spec(c, bank)
    w._admission(c, bank, supervisor, target)
    witnesses = w._native_admission(c, bank, target, supervisor, budget)
    producer, path, manifest = _source_checkpoint(c, supervisor)
    contracts = _contract(manifest)
    seals = _source_seals(producer)
    infer, arrays = from_numeric_checkpoint(path, pins={n: producer["details"]["files"][path.name + "/" + n]
        for n in ("manifest.json", "state.npz")}, source_seals=seals)
    history = manifest["curriculum"]
    if (not history.get("jobs") or producer["id"] not in history["jobs"] or not history.get("qualification_history")
            or contracts["environment"]["physical_profile"] != bank["physical_parameters"]):
        raise ValueError("Unsupported actor profile/source history")
    trained = set()
    for identity in history["jobs"]:
        budget.check()
        job = w._producer(supervisor, identity, ("gpu_train",), ("result.json",))
        _source_seals(job)
        result = w._read(Path(job["output"]) / "result.json")
        if (job["config"].get("operation") != "train" or result.get("contracts") != contracts
                or result.get("BC_attempts") != 0 or result.get("teacher_targets") is not False
                or result.get("imitation") is not False):
            raise ValueError("Teacher-derived or mismatched training history")
        trained.add(job["config"].get("bank_job"))
    matched, exposed, archived = False, set(), []
    for entry in history["qualification_history"]:
        budget.check()
        identity = entry.get("bank_job")
        if identity not in trained:
            raise ValueError("Qualification history not bound to training jobs")
        job = w._producer(supervisor, identity, ("gpu_validate",), ("validated-bank.json", "qualification.json"))
        source_seals = _source_seals(job)
        source_bank = w._read(Path(job["output"]) / "validated-bank.json")
        w._bank_identity(source_bank, job["config"])
        report = w._read(Path(job["output"]) / "qualification.json")
        unpinned = deepcopy(source_bank)
        unpinned.pop("physical_signature_sha256", None)
        _, spec = w._spec(job["config"], unpinned)
        spec["physical_signature_sha256"] = w._digest(dict(model_xml_sha256=source_bank["model_xml_sha256"],
            profile=source_bank["physical_parameters"], controller=source_bank["controller"], edge_probe=source_bank.get("edge_probe"),
            clocks=[12., .02, .002, .2], contact_policy=w.CONTACT_POLICY, sources=source_seals))
        if (job["config"].get("operation") != "validate" or source_bank["layout"]["partition"] != "train"
                or entry.get("binding") != spec or entry.get("qualification_sha256") != w._digest(report)
                or source_bank.get("task_qualification") != report or report.get("binding") != spec
                or w._qualification(spec, source_bank, report["trials"]) != report or report.get("training_gate") is not True):
            raise ValueError("Archived source/task qualification history mismatch")
        required = {(s["id"], t) for s in source_bank["starts"] for t in spec["task_ids"]}
        proven = set()
        for witness in entry.get("native_witnesses", []):
            nj = w._producer(supervisor, witness.get("job"), ("native_qual",), ("qualification.json",))
            native_seals = _source_seals(nj)
            nr = w._read(Path(nj["output"]) / "qualification.json")
            cold = next((s for s in source_bank["starts"] if s["id"] == nr.get("start_id")), None)
            if (witness.get("qualified") is not True or witness.get("qualification_sha256") != nj["details"]["files"]["qualification.json"]
                    or native_seals != source_seals or nj["config"].get("operation") != "native"
                    or nj["config"].get("native_control", "positive") != "positive"
                    or nr.get("physical_signature_sha256") != spec["physical_signature_sha256"]
                    or nr.get("success") is not True or nr.get("control") != "positive"
                    or cold is None or nr.get("cold_qpos") != cold["qpos"]
                    or nr.get("model_sha256") != spec["model_xml_sha256"]
                    or nr.get("physical_valid") is not True or nr.get("status") != "HORIZON"
                    or nr.get("horizon_s") != 12. or nr.get("native_intervals") != 7250
                    or nr.get("learned_inference") is not False or nr.get("policy_inference_calls") != 0
                    or witness.get("start_id") != nr.get("start_id") or witness.get("task_id") != nr.get("task_id")):
                raise ValueError("Archived Native source history mismatch")
            proven.add((nr["start_id"], nr["task_id"]))
        if not required <= proven:
            raise ValueError("Incomplete archived Native source/task history")
        exposed.add(spec["layout_geometry_id"])
        keys = ("controller", "layout_geometry_id", "model_xml_sha256", "source_sha256", "start_ids")
        matched |= all(spec[k] == target[k] for k in keys) and set(target["task_ids"]) <= set(spec["task_ids"])
        archived.append(spec)
    if (not matched or not history.get("trained_geometry_ids") or not set(history["trained_geometry_ids"]) <= exposed
            or bank["layout"]["partition"] != "train" and target["layout_geometry_id"] in history["trained_geometry_ids"]):
        raise ValueError("Unsupported SourceBank/model/profile/poses/tasks or exposed heldout geometry")
    provenance = dict(source_checkpoint=dict(job=producer["id"], checkpoint=path.name,
        manifest_sha256=w._sha(path / "manifest.json"), state_sha256=manifest["state_sha256"]),
        source_seals=seals, archived_qualification_bindings=archived,
        target_qualification=target, current_native_witnesses=witnesses,
        implementation_sources={**w._physical_sources(), "scripts/contact_task_policy.py": w._sha(Path(__file__))})
    return infer, arrays, manifest, provenance, path


def _cpu_restore(path, manifest, arrays):
    """CPU learner only; no public boulder package or environment constructor."""
    import jax
    if any(d.platform != "cpu" for d in jax.devices()):
        raise ValueError("Portable export requires CPU-only JAX selection by the launcher")
    spec = importlib.util.spec_from_file_location("_contact_task_policy_learning", ROOT / "src/boulder_v1/gpu_learning.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    try:
        spec.loader.exec_module(g)
        with jax.default_device(jax.devices("cpu")[0]):
            learner, cfg, restored = g.load_checkpoint(path, expected_contracts=manifest["contracts"])
            template = g.init_learner(636, config=cfg)
            inventory = {f"leaf_{i:04d}": dict(shape=list(v.shape), dtype=str(v.dtype))
                for i, v in enumerate(jax.tree.leaves(template))}
            if restored != manifest or inventory != numeric_inventory() or any(int(getattr(learner, k))
                    for k in ("bc_attempts", "bc_accepted", "bc_samples")):
                raise ValueError("CPU restored full learner/template differs from numeric ABI")
            actual = _arrays(dict(hidden0_w=learner.params["hidden"][0]["w"], hidden0_b=learner.params["hidden"][0]["b"],
                hidden1_w=learner.params["hidden"][1]["w"], hidden1_b=learner.params["hidden"][1]["b"],
                actor_w=learner.params["actor"]["w"], actor_b=learner.params["actor"]["b"], stats_count=learner.stats.count,
                stats_mean=learner.stats.mean, stats_m2=learner.stats.m2))
            if any(not np.array_equal(actual[k], arrays[k]) for k in actual):
                raise ValueError("Semantic CPU template mapping differs from numeric restore")
            rng = np.random.default_rng(636)
            obs = np.concatenate((np.zeros((1, 636), np.float32), rng.normal(size=(7, 636)).astype(np.float32),
                np.full((1, 636), 1e4, np.float32)), axis=0)
            expected = np.asarray(g.infer(learner, obs, config=cfg))
            action = _infer(arrays, {})(obs)
            if not np.allclose(action, expected, rtol=2e-5, atol=2e-6):
                raise ValueError("Actual CPU JAX deterministic inference parity failed")
            return dict(reference="actual_CPU_g.infer", observations=len(obs), rtol=2e-5, atol=2e-6,
                reference_calls=1, numpy_calls=1,
                max_absolute_error=float(np.max(np.abs(action - expected))), physical_conformance=False)
    finally:
        sys.modules.pop(spec.name, None)


def export(c, budget, output, supervisor):
    """Explicit closed-loop export; the default strict prior route is unchanged.

    The launcher enables CPU JAX for POSE_OPT. Reviewed old-epoch actors can use
    this route with fresh qualification without relaxing strict prior admission.
    """
    w, output, job = _worker(), Path(output), budget.job
    live = supervisor.get(job["id"])
    authority = getattr(supervisor, "authorization_id", None)
    rules = getattr(supervisor, "rules", None)
    if (not isinstance(authority, str) or authority not in w.AUTHORITIES
            or getattr(supervisor, "worker_module", None) != w.AUTHORITIES[authority]
            or not isinstance(rules, dict) or rules.get("authorization_id") != authority
            or rules.get("worker_module") != w.AUTHORITIES[authority]
            or c.get("mode") != "pose_opt" or c.get("operation") != "export" or c != job["config"]
            or c.get("native_control") != "closed_loop"
            or live.get("config") != c or live.get("state") != "running"
            or output != output.resolve() or not output.is_dir()
            or output != Path(job["output"]) or output != Path(supervisor.directory) / job["id"]):
        raise ValueError("Require current supervised portable-policy export")
    budget.check()
    _, arrays, manifest, proof, path = _prove(c, budget, supervisor)
    parity = _cpu_restore(path, manifest, arrays)
    if _prove(c, budget, supervisor)[2:4] != (manifest, proof):
        raise ValueError("Policy/source changed during CPU export")
    with (output / FILES[0]).open("xb") as stream:
        np.savez(stream, **arrays)
    packet = dict(schema=SCHEMA, source_manifest=manifest, **proof,
        portable_policy_sha256=w._sha(output / FILES[0]), arrays={k: list(v) for k, v in ARRAY_SHAPES.items()},
        deterministic=True, stats_adaptation=False, optimizer_updates=0, BC_attempts=0,
        diagnostic="frozen_actor_evaluation_not_reuse_of_old_physical_proof", cpu_parity=parity)
    w._write(output / FILES[1], packet)
    return dict(complete=True, status="FROZEN_ACTOR_EXPORTED", portable_policy={n: w._sha(output / n) for n in FILES},
        source_checkpoint=proof["source_checkpoint"], actor_calls=parity["reference_calls"] + parity["numpy_calls"],
        actor_observations=2 * parity["observations"],
        stats_adaptation=False, optimizer_updates=0, physics_steps=0, physical_conformance=False)


def load_np(path, pins):
    w, path = _worker(), Path(path)
    for file in (path, path.with_suffix(".json")):
        if file != file.resolve() or not file.is_file() or pins.get(file.name) != w._sha(file):
            raise ValueError("Portable file/hash mismatch")
    packet = w._read(path.with_suffix(".json"))
    _contract(packet["source_manifest"])
    _check_source_versions(packet.get("source_seals"))
    current = {**w._physical_sources(), "scripts/contact_task_policy.py": w._sha(Path(__file__))}
    if (packet.get("schema") != SCHEMA or packet.get("implementation_sources") != current
            or packet["source_manifest"].get("arrays") != numeric_inventory()
            or packet.get("source_seals", {}).get("src/boulder_v1/gpu_learning.py") != current["src/boulder_v1/gpu_learning.py"]
            or packet.get("portable_policy_sha256") != w._sha(path)
            or packet.get("arrays") != {k: list(v) for k, v in ARRAY_SHAPES.items()}
            or packet.get("deterministic") is not True or packet.get("stats_adaptation") is not False
            or packet.get("optimizer_updates") != 0 or packet.get("BC_attempts") != 0
            or packet.get("cpu_parity", {}).get("reference") != "actual_CPU_g.infer"):
        raise ValueError("Portable new636 ABI/source/frozen metadata mismatch")
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Duplicate portable numeric arrays")
        infer = _infer(archive, packet)
    if any(w._sha(file) != pins[file.name] for file in (path, path.with_suffix(".json"))):
        raise ValueError("Portable policy changed during restore")
    return infer


def native_policy(c, budget, supervisor, bank):
    """A sealed export is a policy source, never a replay or physical witness."""
    if (c.get("horizon_s", 12.) != 12. or c.get("controller") != "task_space"
            or not c.get("checkpoint_job") or not c.get("checkpoint") or not c.get("trace_job")):
        raise ValueError("Require sealed new636 adapter export/checkpoint and matched 12s horizon")
    if ("edge_probe" in bank or any(t.get("operation") != "rest" for t in c.get("task_list", []))):
        raise ValueError("Unsupported learned Native task: only rest observation clocks are proved; no foot/hand fallback")
    w = _worker()
    _, arrays, manifest, proof, _ = _prove(c, budget, supervisor, bank)
    job = w._producer(supervisor, c["trace_job"], ("pose_opt",), FILES)
    if job["config"].get("operation") != "export":
        raise ValueError("Native learned source must be a portable export, not a rollout trace")
    infer = load_np(Path(job["output"]) / FILES[0], job["details"]["files"])
    packet = infer.metadata
    if (packet.get("source_manifest") != manifest or any(packet.get(k) != v for k, v in proof.items())
            or any(job["sources"].get(k) != v for k, v in packet["implementation_sources"].items())
            or any(not np.array_equal(infer.arrays[k], v) for k, v in arrays.items())):
        raise ValueError("Sealed export differs from exact source checkpoint/current qualification")
    return infer


def native_observation(model, data, scene, profile, manager, bank, pose, task, sample, state):
    """Exact 64+500+72 physical-world rest encoding; no engine calls or padding.

    Zero separation/release/loading fields follow from the admitted immutable
    all-four rest task, not from unavailable sensors. Moving tasks fail closed.
    """
    from scripts.contact_task_native import _api, LIMBS
    api, layout, _, _ = _api()
    task = api.validate_task(task)
    if task["operation"] != "rest" or pose["contacts"] != task["source_contacts"]:
        raise ValueError("Unsupported Native observation task/source")
    for owner, names in ((data, ("qpos", "qvel", "qfrc_actuator", "geom_xpos", "geom_xmat", "subtree_com")),
            (model, ("jnt_range", "actuator_trnid", "actuator_gear"))):
        if any(not hasattr(owner, name) for name in names):
            raise ValueError("Missing actual Native636 physical observation field")
    required_state = {"ticks", "commands", "reference", "rate", "previous_action", "evidence",
        "feedforward", "plan_valid", "forbidden"}
    if not required_state <= state.keys() or not {"hands", "native_contacts", "support_valid", "active_hold_ids",
            "hand_active_counts", "hand_rows"} <= sample.keys():
        raise ValueError("Missing actual Native636 sensor/controller state")
    evidence = state["evidence"]
    if (type(state["ticks"]) not in (int, np.int32, np.int64) or state["ticks"] < 0
            or state["ticks"] > 0 and not {"source_ticks", "source_window_s", "task_window_s", "task_qualified"} <= evidence.keys()
            or np.any(state["forbidden"]) or not np.all(sample["support_valid"])
            or sample["active_hold_ids"] != [task["source_contacts"][l] for l in LIMBS]):
        raise ValueError("Rest observation lacks actual all-four source state/clocks")
    holds = tuple(r.id for r in scene.contact_regions)
    if holds != layout.HOLD_ORDER or profile.to_dict() != bank["physical_parameters"]:
        raise ValueError("Native observation profile/H8 mismatch")
    by_name = {l.value: l for l in scene.start_configuration}
    attachments = manager.active_attachments()
    if any(not manager.is_attached(by_name[l]) or attachments[by_name[l]].region.id != task["source_contacts"][l] for l in LIMBS[:2]):
        raise ValueError("Rest observation requires actual managed source grips")
    ranges = model.jnt_range[model.actuator_trnid[:, 0]]
    gear = model.actuator_gear[:, 0]
    torque = np.asarray(data.qfrc_actuator[6:]) / gear
    positions = np.array([data.site(l.lower() + "_site").xpos for l in LIMBS])
    targets = np.array([data.site(("site_step_" if i >= 2 else "site_") + task["source_contacts"][l]).xpos
        for i, l in enumerate(LIMBS)])
    ids = np.array([holds.index(task["source_contacts"][l]) for l in LIMBS])
    stamina = np.array([manager.stamina[by_name[l]] for l in LIMBS[:2]])
    loads = np.array([sample["hands"][by_name[l]]["load_N"] for l in LIMBS[:2]])
    quality = np.array([r.grip_quality for r in scene.contact_regions])
    capacity = profile.grip_capacity * quality[ids[:2]] * stamina
    forces, slip, utilization, patch = np.zeros((2, 8)), np.zeros((2, 8)), np.zeros((2, 8)), np.zeros((2, 8))
    counts = np.zeros((4, 8), int)
    shoes = [model.geom(l.lower() + "_geom") for l in LIMBS[2:]]
    rotations = np.array([data.geom_xmat[g.id].reshape(3, 3) for g in shoes])
    weight = np.zeros(2)
    for row in sample["native_contacts"]:
        for i, limb in enumerate(LIMBS):
            gid = model.geom(limb.lower() + "_geom").id
            pair = row["geom_ids"]
            if gid not in pair:
                continue
            side = int(pair[1] == gid)
            other = model.geom(pair[1 - side]).name
            if not other.startswith("geom_") or other[5:] not in holds:
                continue
            h = holds.index(other[5:])
            counts[i, h] += 1
            if i < 2 or not row["assembled"]:
                continue
            f = i - 2
            wrench = np.asarray(row["wrench_contact_frame_on_geom2"])
            fn, ft = float(wrench[0]), float(np.linalg.norm(wrench[1:3]))
            # The physical guard remains Native 1e-6. These are GPU observation
            # reductions, whose versioned cutoff is independently 1e-4.
            if fn > 1e-4:
                slip[f, h] = max(slip[f, h], row["tangential_speed_m_s"])
                utilization[f, h] = max(utilization[f, h], ft / max(row["friction_coefficient"] * fn, 1e-12))
            normal = (1. if side else -1.) * np.asarray(row["frame_world_from_contact"])[:, 0]
            region = scene.region(holds[h])
            surface = layout.canonical_geometry(region).foot_surface_frame.normal
            admitted = (any(a.value == "STEP" for a in region.affordances) and fn > 0.
                and rotations[f, :, 2] @ normal >= .9 and np.asarray(surface) @ normal >= .9
                and ft <= row["friction_coefficient"] * fn + 1e-4)
            if not admitted:
                continue
            forces[f, h] += fn
            local = ((np.asarray(row["point_world_m"]) - data.geom_xpos[gid]) @ rotations[f]) / shoes[f].size
            if local[2] <= -.8:
                medial = local[0] * (1. if f == 0 else -1.)
                patch[f, :7] += fn * np.r_[local, local[1] >= .6, local[1] <= -.6, medial >= .6, medial <= -.6]
                weight[f] += fn
    patch[:, :7] /= np.maximum(weight[:, None], 1e-12)
    patch[:, 7] = weight > 0.
    arrays = api.task_arrays([task], bank["fixture_metadata"]["scene"], holds)
    prefix = api.task_features(arrays, positions[None], np.asarray(sample["support_valid"])[None],
        np.zeros((1, 4)), np.array([evidence.get("task_window_s", 0.)]),
        np.array([4 if evidence.get("task_qualified", False) else 0], int), state["commands"][None],
        data.qpos[None, :3], np.array([False]))[0]
    physical = profile.to_dict()
    region = task["root_region"]
    delta = np.asarray(region["center_m3"]) - data.qpos[:3] if region is not None else np.zeros(3)
    root = model.body("climber_root").id
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    upper = np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in names])
    base = (data.qpos, data.qvel, state["reference"], state["rate"], state["previous_action"],
        (targets - positions).ravel(), np.eye(8)[ids].ravel(), np.eye(8)[ids].ravel(), np.zeros(4),
        np.eye(6)[5], stamina, loads / 850., capacity / 850., forces.ravel() / 800., slip.ravel(),
        np.zeros(4), np.zeros(4), [max(0, evidence.get("source_ticks", 0) - 1) * .002], [state["ticks"] * .002],
        [v for k, v in physical.items() if k not in ("name", "power_scale")], torque, ranges.ravel(),
        state["forbidden"].ravel(), (counts > 0).ravel(), np.zeros(2), [1.], [0.], utilization.ravel(),
        [r.friction for r in scene.contact_regions], quality, sample["hand_active_counts"], sample["hand_rows"] / 3.,
        rotations[:, :, 1:].ravel(), patch.ravel(),
        (data.subtree_com[root] - np.array([data.geom_xpos[g.id] for g in shoes])).ravel(), [np.sum(torque * torque * upper)])
    tail = (state["feedforward"] / gear, state["commands"], np.asarray(pose["qpos"])[7:], state["plan_valid"],
        [evidence.get("source_window_s", 0.), evidence.get("task_window_s", 0.), 0.], delta,
        arrays["root_region_sizes"][0], [False], [region is not None])
    for (name, width), value in zip((*BASE_BLOCKS, *TAIL_BLOCKS), (*base, *tail)):
        if np.size(value) != width:
            raise ValueError("Invalid actual Native observation block: " + name)
    result = np.concatenate((prefix, *(np.asarray(v).ravel() for v in (*base, *tail)))).astype(np.float32)
    if result.shape != (636,) or not np.isfinite(result).all():
        raise ValueError("Missing/nonfinite actual Native636 observation field")
    return result
