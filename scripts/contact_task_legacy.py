"""Historical comparisons, called lazily AFTER the fresh host ownership proof.

Routes: legacy_probe/gpu_validate -> run; import/pose_opt -> import_recording;
legacy_video/video_export -> legacy_video (explicitly unavailable for now).
There is no launcher, account construction, archived-source execution, policy
transfer, or H8/636 qualification here. Only _device/_envconstruct own a backend.
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import stat
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUTH_ID = "macro2-task-driven-support-v1"
NATURAL = "macro2-natural-rest-v1"
MOVEMENT = "macro2-stage2-goal-conditioned-v1"
REST_BANK = "0faea7287fbd47828ff9902baf7c8518"
REST_POLICY = "8ccc706d46da458eaa3473cfc5e98963"
REST_CHECKPOINT = "checkpoint-0000000100"
RECORDING = "4258df0446a645709fa20498f67c74c4"
MOVEMENT_BANK = "830abc715aa042308c81e426e4444c31"
MOVEMENT_POLICY = "ac4ad24237094de284b7798bd6d4d990"
MOVEMENT_CHECKPOINT = "checkpoint-0000000155"
HORIZON, INNER_DT, POLICY_DT, PHYSICS_DT = 10., .02, .2, .002
STEPS, POLICY_PERIOD, PREPARATION_INTERVALS = 500, 10, 1250
FIELDS = ("qpos", "qvel", "ctrl", "eq_active")
REST_STARTS = tuple("symmetric_slope15_"+s for s in
    ("nominal", "raised02", "raised04", "raised06", "heldout03", "heldout05"))
CONTROL_SOURCES = tuple("src/boulder_v1/"+name+".py" for name in
    ("gpu_stance_env", "gpu_env", "gpu_model", "gpu_support", "gpu_learning",
     "rest_posture", "natural_stance", "resting_layouts", "motor_cases",
     "mjcf_builder", "contact_geometry", "static_state", "static_control", "runtime", "schema"))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _regular(path):
    info = path.lstat()
    if path != path.resolve() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
        raise ValueError("Require nonempty canonical single-link historical file: "+str(path))
    return path


def _sha(path, budget):
    digest = hashlib.sha256()
    with _regular(path).open("rb") as stream:
        while block := stream.read(1024*1024):
            budget.check()
            digest.update(block)
    budget.check()
    return digest.hexdigest()


def _read(path):
    return json.loads(_regular(path).read_text(encoding="utf-8"))


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False)+"\n")


def _entry(c, budget, output, supervisor, operation, mode):
    budget.check()
    from scripts.contact_task_worker import AUTHORITIES

    output = Path(output)
    identity = getattr(supervisor, "authorization_id", None)
    worker = AUTHORITIES.get(identity) if isinstance(identity, str) else None
    rules = getattr(supervisor, "rules", None)
    if (c != budget.job["config"] or c.get("operation") != operation or c.get("mode") != mode
            or output != Path(budget.job["output"]) or output != Path(supervisor.directory)/budget.job["id"]
            or output != output.resolve() or not output.is_dir()
            or worker is None or getattr(supervisor, "worker_module", None) != worker
            or not isinstance(rules, dict) or rules.get("authorization_id") != identity
            or rules.get("worker_module") != worker
            or c.get("quota_contract") != "task_driven_support_quota_v1"
            or type(c.get("quota_version")) is not int or c["quota_version"] != 1
            or c.get("updates") != 0 or c.get("task_list") is not None
            or c.get("perturb", False) is not False
            or any(c.get(k) is not None for k in ("prior_job", "prior_checkpoint"))):
        raise ValueError("Require current proven fresh legacy job, zero updates and absent contact tasks/priors")
    supervisor.integrity(budget.job)
    return output


def _path(account, name):
    # All callers use module-owned constants, never config paths or old resolve().
    return ROOT/"outputs"/account/name


def _pins(supervisor, paths, budget):
    pins = supervisor.rules.get("old_account_sha256")
    if not isinstance(pins, dict):
        raise ValueError("Fresh authority must explicitly pin historical inputs")
    result = {}
    for path in paths:
        expected = pins.get(str(path))
        if (not isinstance(expected, str) or len(expected) != 64
                or any(c not in "0123456789abcdef" for c in expected) or _sha(path, budget) != expected):
            raise ValueError("Missing/changed fresh-authority historical pin: "+str(path))
        result[str(path)] = expected
    return result


def _receipt(account, identity, names, supervisor, budget, hashes, *, required=True):
    path = _path(account, identity)/"supervisor.json"
    if not required and str(path) not in supervisor.rules["old_account_sha256"]:
        return None
    hashes.update(_pins(supervisor, [path], budget))
    receipt = _read(path)
    directory = _path(account, identity)
    if (receipt.get("id") != identity or receipt.get("output") != str(directory)
            or receipt.get("state") != "succeeded"):
        raise ValueError("Historical receipt identity/state differs from fixed source")
    files = receipt.get("details", {}).get("files", {})
    for name in names:
        if files.get(name) != hashes.get(str(directory/name)) or name not in files:
            raise ValueError("Historical receipt does not seal exact input bytes: "+name)
    return receipt


def _exclusive(output, names):
    for name in names:
        path = output/name
        if path.exists() or path.is_symlink():
            raise FileExistsError("Never overwrite legacy output: "+str(path))


def _copy(output, sources, hashes, budget):
    _exclusive(output, sources)
    artifacts = {}
    for name, source in sources.items():
        budget.check()
        with _regular(source).open("rb") as old, (output/name).open("xb") as new:
            while block := old.read(1024*1024):
                budget.check()
                new.write(block)
        expected = hashes[str(source)]
        if _sha(output/name, budget) != expected or _sha(source, budget) != expected:
            raise ValueError("Historical input changed during exclusive copy")
        artifacts[name] = dict(source=str(source), sha256=expected)
    return artifacts


def _numeric_state(path, manifest, width, budget):
    declared = manifest.get("arrays", {})
    names = sorted(declared)
    shapes = [entry.get("shape") for entry in declared.values()]
    if (len(names) < 6 or names != [f"leaf_{i:04d}" for i in range(len(names))]
            or [width, 128] not in shapes or shapes.count([width]) < 2):
        raise ValueError("Historical numeric NN/statistics width or leaf inventory changed")
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != names or len(set(archive.files)) != len(names):
            raise ValueError("Historical checkpoint numeric inventory mismatch")
        for name in names:
            budget.check()
            value = archive[name]
            if (value.dtype.kind not in "bifu" or not np.isfinite(value).all()
                    or declared[name] != dict(shape=list(value.shape), dtype=str(value.dtype))):
                raise ValueError("Invalid/nonfinite historical checkpoint leaf")
        # These are the last three LearnerState leaves, not PPO training counts.
        if any(archive[name].shape != () or archive[name].dtype.kind not in "iu"
                or int(archive[name]) != 0 for name in names[-3:]):
            raise ValueError("Historical BC attempts/accepted/samples must all be zero")


def _rest_inputs(supervisor, budget):
    bank_dir = _path(NATURAL, REST_BANK)
    checkpoint = _path(NATURAL, REST_POLICY)/REST_CHECKPOINT
    sources = {"validated-bank.json": bank_dir/"validated-bank.json", "model.xml": bank_dir/"model.xml",
        "legacy-bank-supervisor.json": bank_dir/"supervisor.json",
        "legacy-checkpoint-manifest.json": checkpoint/"manifest.json",
        "legacy-checkpoint-state.npz": checkpoint/"state.npz",
        "legacy-policy-selected.json": _path(NATURAL, "POLICY_SELECTED.json")}
    hashes = _pins(supervisor, sources.values(), budget)
    receipt = _receipt(NATURAL, REST_BANK, ("validated-bank.json", "model.xml"), supervisor, budget, hashes)
    policy_receipt = _receipt(NATURAL, REST_POLICY,
        (REST_CHECKPOINT+"/manifest.json", REST_CHECKPOINT+"/state.npz"), supervisor, budget, hashes, required=False)
    if policy_receipt is not None:
        sources["legacy-policy-supervisor.json"] = _path(NATURAL, REST_POLICY)/"supervisor.json"
        if policy_receipt["config"].get("bank_job") != REST_BANK or policy_receipt["config"].get("mode") != "gpu_train":
            raise ValueError("Natural Rest policy was not trained on the fixed validated bank")
    bank, manifest, selected = (_read(sources[key]) for key in
        ("validated-bank.json", "legacy-checkpoint-manifest.json", "legacy-policy-selected.json"))
    contract = manifest.get("contracts", {})
    environment = contract.get("environment", {})
    controller = dict(action_mode="posture2", action_scale=.25, allocation_period_intervals=50,
        feedforward_mode="measured", nominal_feet_fraction=.8, posture_elbow_range_rad=.45,
        posture_height_range_m=.06, posture_reference_tau_s=3., reference_velocity_scale=0)
    if (manifest.get("schema") != "boulder_gpu_learner_v1"
            or manifest.get("state_sha256") != hashes[str(checkpoint/"state.npz")]
            or selected.get("schema") != "natural_rest_policy_selection_v1" or selected.get("training_ended") is not True
            or selected.get("policy_job") != REST_POLICY or selected.get("checkpoint") != REST_CHECKPOINT
            or selected.get("checkpoint_manifest_sha256") != hashes[str(checkpoint/"manifest.json")]
            or selected.get("state_sha256") != manifest["state_sha256"]
            or contract.get("observation") != dict(id="resting_posture2_observation_v1", size=459)
            or contract.get("action") != dict(id="resting_posture2_motor_v1:reference_rates", size=26)
            or contract.get("profile") != "baseline" or environment.get("controller_spec") != controller
            or environment.get("horizon_s") != HORIZON or environment.get("policy_decimation") != POLICY_PERIOD
            or environment.get("observation_size") != 459 or environment.get("abi") != "resting_posture2_motor_v1"
            or environment.get("pose_bank_sha256") != _digest(bank)
            or bank.get("schema") != "stage1_pose_bank_v1" or bank.get("fixture") != "symmetric_slope15"
            or environment.get("fixture") != bank["fixture"] or bank.get("controller") != controller
            or bank.get("policy_decimation") != POLICY_PERIOD
            or bank.get("physical_parameters", {}).get("name") != "baseline"
            or bank.get("qualification", {}).get("passed") is not True
            or bank.get("validation", {}).get("job") != REST_BANK
            or bank["validation"].get("training_gate") is not True
            or tuple(s.get("id") for s in bank.get("starts", [])) != REST_STARTS
            or receipt["config"].get("mode") != "gpu_validate"
            or any(environment.get("reward_spec", {}).get(k) != value for k, value in bank.get("reward", {}).items())
            or manifest.get("curriculum") != dict(stage="natural_rest", completed_rollouts=100)
            or manifest.get("config") != _rest_profile()):
        raise ValueError("Require selected exact original459/posture2 Natural Rest checkpoint100 and validated0fae bank")
    model_hash = hashes[str(bank_dir/"model.xml")]
    xml = _regular(bank_dir/"model.xml").read_text(encoding="utf-8")
    tree = ET.fromstring(xml)
    if (bank.get("model_xml_sha256") != model_hash or environment.get("model_xml_sha256") != model_hash
            or contract.get("model_abi") != dict(model_xml_sha256=model_hash, nq=32, nv=31, nu=25)
            or bank["fixture_metadata"].get("mjcf_xml") != xml
            or bank["fixture_metadata"].get("profile") != bank["physical_parameters"]
            or environment["reward_spec"].get("pelvis_goal_z") != bank["fixture_metadata"].get("layout_goal_pelvis_z")
            or len(bank["fixture_metadata"]["scene"]["contact_regions"]) != 4
            or tree.find("option").get("timestep") != "0.002"
            or len(tree.findall("./actuator/*")) != 25 or len(tree.findall("./equality/*")) != 4):
        raise ValueError("Historical four-hold model/profile/goal-Z identity mismatch")
    _numeric_state(checkpoint/"state.npz", manifest, 459, budget)
    code = {}
    for name in CONTROL_SOURCES:
        actual = _sha(ROOT/name, budget)
        if receipt.get("sources", {}).get(name) != actual:
            raise ValueError("Current unchanged legacy execution source differs from historical seal: "+name)
        code[name] = actual
    return SimpleNamespace(bank=bank, manifest=manifest, checkpoint=checkpoint,
        sources=sources, hashes=hashes, code=code)


def _rest_profile():
    return dict(mode="scratch", learning_rate=.0002, initial_std=.4, clip_ratio=.2,
        value_coefficient=.5, entropy_coefficient=.001, max_grad_norm=.5, max_kl=.02,
        gamma=.999, gae_lambda=.995, discount_dt=.02, residual_scale=.1,
        epochs=2, minibatches=2, actor_mean_bound=2., active_actions=2)


def _device():
    import jax
    import jax.numpy as jp
    from boulder_v1 import gpu_learning as g
    from boulder_v1.gpu_stance_env import GpuStanceEnv
    return SimpleNamespace(jax=jax, jp=jp, g=g, Env=GpuStanceEnv)


def _envconstruct(b, c, bank):
    return b.Env(nworld=c["nworld"], bank=bank, split="all", fixture="symmetric_slope15",
        horizon_s=HORIZON, seed=c["seed"], perturb=False, decimation=10)


def _room(budget, amount):
    budget.check()
    if budget.actual["policy_decisions"]+amount > budget.job["quota"]["policy_decisions"]:
        raise ValueError("Legacy GPU intervals cannot fit the fresh frozen quota")


def _headroom(budget, reserve=420.):
    budget.check()
    return budget.job["runtime_cap_s"]-(time.clock_gettime(time.CLOCK_BOOTTIME)-budget._started_clock) > reserve


def _binding(env, manifest, bank):
    # Rebuild exactly the old binding, not the new worker's 636 binding. The old
    # manifest's bank hash covers ALL six starts, even though training split=4.
    common = {k: deepcopy(env.contracts[k]) for k in ("abi", "model_xml_sha256", "observation_version",
        "observation_size", "pose_bank_sha256", "horizon_s", "controller", "reward_spec")}
    common.update(gpu_option_overrides=env.identity["gpu_option_overrides"], fixture=env.fixture,
        controller_spec=env.controller_spec, measured_controller=env.contracts.get("measured_controller"),
        policy_decimation=env.bank["policy_decimation"])
    contract = dict(model_abi={k: env.identity[k] for k in ("model_xml_sha256", "nq", "nv", "nu")},
        observation=dict(id=env.contracts["observation_version"], size=env.observation_size),
        action=dict(id=env.contracts["abi"]+":reference_rates", size=26), profile="baseline", environment=common)
    if (contract != manifest["contracts"] or env.observation_size != 459 or env.active_actions != 2
            or len(env.holds) != 4 or env.decision_dt != INNER_DT or env.dt != PHYSICS_DT
            or env.horizon_s != HORIZON or env.identity["profile"] != bank["physical_parameters"]
            or env.bank != bank or tuple(s["id"] for s in env.starts) != REST_STARTS):
        raise ValueError("Actual original GpuStanceEnv does not match authenticated historical contract")


def _initial(b, env, seed):
    indices = b.jp.arange(env.nworld) % len(env.starts)
    keys = b.jax.vmap(lambda i: b.jax.random.fold_in(b.jax.random.PRNGKey(seed), i))(b.jp.arange(env.nworld))
    state = env._make_state(indices, keys, b.jp.zeros(env.nworld, b.jp.int32), prepared=True)
    bad = ~b.jp.asarray(env.prep_valid)[indices]
    return state._replace(done=bad, failure=b.jp.where(bad, 13, 0))


def _rest_result(row):
    # Original rest_worker.stable_hold/policy_success: a stable high zero pose
    # with failure14 is a physical hold, but is NOT goal/effort task success.
    duration = row.get("duration_s", 0.)
    physical = bool(row.get("failure") in (0, 14) and row.get("operational_abort") is False
        and duration >= HORIZON-.01 and row.get("valid_contact_s", 0.)/max(duration, .001) >= .999
        and row.get("stable_s", 0.)/max(duration, .001) >= .90 and row.get("readiness_s", 0.) >= .5-.002)
    effort = row.get("upper_motor_normalized_torque_squared_time_mean")
    success = bool(physical and row.get("goal_region") is True and row.get("failure") == 0
        and type(effort) in (float, int) and math.isfinite(effort) and effort <= .15)
    return dict(physical_valid=physical, task_success=success)


def _evaluate(b, env, initial, policy, budget):
    """Dedicated original 500x.02 clock; no reset, stats adaptation or PPO."""
    def step(state, action):
        return env._select(state.done, env.step(state, action), state)
    advance = b.jax.jit(step)
    state, held, completed, actor_calls, last = initial, b.jp.zeros((env.nworld, 26)), 0, 0, 0.
    saved = {}
    def snapshot():
        values = {k: getattr(state.data, k) for k in FIELDS}
        values.update(done=state.done, failure=state.failure, policy_actions=held,
            ticks=state.ticks, **{"metric_"+k: v for k, v in state.stance.metrics.items()})
        for name, value in values.items():
            saved.setdefault(name, []).append(np.asarray(value).copy())
    snapshot()
    while completed < STEPS:
        if not _headroom(budget, 360.+max(30., 2.5*last)):
            break
        if completed % POLICY_PERIOD == 0 and np.any(~np.asarray(state.done)):
            held = b.jp.asarray(policy(state))
            actor_calls += 1
            if held.shape != (env.nworld, 26) or not np.isfinite(np.asarray(held)).all():
                raise ValueError("Original459 policy must produce a finite 26-wide carrier")
            if np.any(np.asarray(held)[:, 2:] != 0):
                raise ValueError("Original posture2 inactive channels must remain exact zero")
        held = b.jp.where(state.done[:, None], 0., held)
        _room(budget, env.nworld)
        budget.charge("policy_decisions", env.nworld)
        before = time.monotonic()
        state = advance(state, held)
        b.jax.block_until_ready(state)
        last = time.monotonic()-before
        completed += 1
        if np.any(np.asarray(state.operational_abort)):
            raise RuntimeError("Operational legacy simulation overflow, not a scientific failure")
        snapshot()
    rows = env.metric_summary(state)
    if len(rows) != env.nworld:
        raise ValueError("Retain every failed/successful historical world")
    trace = {name: np.stack(values) for name, values in saved.items()}
    for name, value in tuple(trace.items()):
        if name.startswith("metric_") and value.dtype.kind in "fc" and not np.isfinite(value).all():
            trace[name] = value.astype(str)
    trace["time_s"] = np.arange(completed+1)*INNER_DT
    return rows, trace, dict(complete=completed == STEPS, actual_inner_steps=completed,
        horizon_executed=completed == STEPS, cooperative_headroom_stop=completed != STEPS,
        policy_decisions=completed*env.nworld, policy_calls=actor_calls)


def run(c, budget, output, supervisor):
    """Fresh actual-physics zero versus selected frozen Stage1, original world."""
    output = _entry(c, budget, output, supervisor, "legacy_probe", "gpu_validate")
    if (c.get("bank_job") != REST_BANK or c.get("checkpoint_job") != REST_POLICY
            or c.get("checkpoint") != REST_CHECKPOINT or c.get("fixture") != "symmetric_slope15"
            or type(c.get("nworld")) is not int or c["nworld"] not in (6, 8)
            or type(c.get("decisions")) is not int or c["decisions"] < STEPS
            or c.get("horizon_s", 12.) not in (10., 12.) or type(c.get("seed")) is not int):
        raise ValueError("Explicit fixed0fae/checkpoint100 source and 6/8 worlds, >=500 decisions required")
    inputs = _rest_inputs(supervisor, budget)
    _exclusive(output, (*inputs.sources, "legacy-import.json", "legacy-evaluation.json", "traces.npz", "preparation.json"))
    preparation = math.ceil(len(inputs.bank["starts"])/c["nworld"])*c["nworld"]*PREPARATION_INTERVALS
    prep_decisions = preparation//10
    _room(budget, prep_decisions+2*c["nworld"]*STEPS)
    if not _headroom(budget):
        return dict(complete=False, status="COOPERATIVE_STOP", training_gate=False, physical_policy_qualification=False)
    artifacts = _copy(output, inputs.sources, inputs.hashes, budget)
    provenance = dict(schema="contact_task_legacy_probe_import_v1", old_source_files=inputs.hashes,
        artifacts=artifacts, current_unchanged_sources_sha256=inputs.code,
        frozen_checkpoint=dict(job=REST_POLICY, checkpoint=REST_CHECKPOINT,
            state_sha256=inputs.manifest["state_sha256"]), contracts=inputs.manifest["contracts"],
        source_assignment="world_index_modulo_six_original_starts_no_pool_truncation",
        training_gate=False, task_conversion=False, stats_adaptation=False)
    _write(output/"legacy-import.json", provenance)
    budget.check()
    b = _device()
    # Constructor performs real GPU preparation. Precharge it exactly once; it
    # is GPU work, never the Native integration counter or inherited credit.
    budget.charge("policy_decisions", prep_decisions)
    env = _envconstruct(b, c, inputs.bank)
    if env.contracts.get("GPU_source_preparation_intervals") != preparation:
        raise ValueError("Actual source preparation count differs from precharged original protocol")
    _binding(env, inputs.manifest, inputs.bank)
    env.validate_preparation()
    _write(output/"preparation.json", dict(report=env.prep_report, contracts=env.contracts,
        GPU_native_intervals=preparation, charged_GPU_inner_steps=prep_decisions,
        preparation_charged_once=True, native_intervals=0))
    _pins(supervisor, inputs.sources.values(), budget)
    learner, cfg, restored = b.g.load_checkpoint(inputs.checkpoint, expected_contracts=inputs.manifest["contracts"])
    if (restored != inputs.manifest or asdict(cfg) != _rest_profile()
            or any(int(getattr(learner, name)) for name in ("bc_attempts", "bc_accepted", "bc_samples"))):
        raise ValueError("Frozen Stage1 must retain its exact historical PPO profile and zero BC")
    before = [np.asarray(value).copy() for value in b.jax.tree.leaves(learner)]
    initial = _initial(b, env, c["seed"])
    hashes = []
    for world in range(env.nworld):
        digest = hashlib.sha256()
        for leaf in b.jax.tree.leaves(initial):
            value = np.asarray(leaf)
            value = value[world] if value.ndim and value.shape[0] == env.nworld else value
            if value.dtype.hasobject:
                raise ValueError("Initial state cannot contain object arrays")
            digest.update(json.dumps([str(value.dtype), list(value.shape)]).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        hashes.append(digest.hexdigest())
    arms, traces = {}, {}
    policies = dict(zero=lambda state: b.jp.zeros((env.nworld, 26)),
        frozen_stage1=b.jax.jit(lambda state: b.g.infer(learner, state.obs, config=cfg)))
    for arm, policy in policies.items():
        rows, trace, status = _evaluate(b, env, initial, policy, budget)
        for world, row in enumerate(rows):
            index = world % len(env.starts)
            if row.get("start_id") != env.starts[index]["id"]:
                raise ValueError("Legacy evaluator changed original indexed source")
            row.update(world=world, arm=arm, seed=c["seed"], **_rest_result(row),
                source_preparation_valid=bool(env.prep_valid[index]),
                match_signature=dict(start_state_sha256=hashes[world],
                    model_xml_sha256=inputs.bank["model_xml_sha256"], pose_bank_sha256=_digest(inputs.bank)))
        arms[arm] = dict(metrics=rows, status=status)
        traces.update({arm+"_"+name: value for name, value in trace.items()})
        if status["cooperative_headroom_stop"]:
            break
    after = b.jax.tree.leaves(learner)
    if len(before) != len(after) or any(not np.array_equal(a, np.asarray(z)) for a, z in zip(before, after)):
        raise ValueError("Frozen Stage1 learner/statistics changed during inference")
    _pins(supervisor, inputs.sources.values(), budget)
    complete = len(arms) == 2 and all(a["status"]["complete"] for a in arms.values())
    pairs = []
    for zero, learned in zip(arms.get("zero", {}).get("metrics", []), arms.get("frozen_stage1", {}).get("metrics", [])):
        valid = zero["physical_valid"] and learned["task_success"] and zero["match_signature"] == learned["match_signature"]
        ratio = learned["upper_motor_normalized_torque_squared_time_mean"]/max(
            zero["upper_motor_normalized_torque_squared_time_mean"], 1e-8) if valid else None
        pairs.append(dict(world=zero["world"], start_id=zero["start_id"], valid_pair=valid,
            zero_goal_success=zero["task_success"], ppo_goal_success=learned["task_success"],
            arm_effort_ratio=ratio, arm_effort_improvement=ratio is not None and ratio <= .9))
    report = dict(schema="contact_task_legacy_evaluation_v1", complete=complete,
        status="EVALUATION_FINISHED" if complete else "COOPERATIVE_STOP", arms=arms, paired_results=pairs,
        contracts=inputs.manifest["contracts"], import_provenance="legacy-import.json",
        recorded_clock=dict(horizon_s=HORIZON, inner_period_s=INNER_DT, policy_period_s=POLICY_DT,
            physics_timestep_s=PHYSICS_DT, planned_inner_steps=STEPS),
        new_job_horizon_default_s=c.get("horizon_s", 12.), actual_resources=deepcopy(budget.actual),
        GPU_preparation_native_intervals=preparation, GPU_preparation_inner_steps=prep_decisions,
        optimizer_updates=0, BC_attempts=0, stats_adaptation=False, learner_state_unchanged=True,
        training_gate=False, stage3_qualified=False, native_conformance_claimed=False,
        new_task_conformance_claimed=False, physical_policy_qualification=False,
        scope="original_four_hold_Natural_Rest_only_not_new_H8_contact_task_conformance")
    with (output/"traces.npz").open("xb") as stream:
        np.savez_compressed(stream, **traces)
    _write(output/"legacy-evaluation.json", report)
    return report


def import_recording(c, budget, output, supervisor):
    """Copy only fixed canonical155/eval4258 bytes under fresh runtime accounting."""
    output = _entry(c, budget, output, supervisor, "import", "pose_opt")
    if (c.get("decisions") != 0 or c.get("nworld") != 1 or c.get("trace_job") != RECORDING
            or c.get("bank_job") != MOVEMENT_BANK or c.get("checkpoint_job") != MOVEMENT_POLICY
            or c.get("checkpoint") != MOVEMENT_CHECKPOINT):
        raise ValueError("Recording import requires explicit fixed4258/validated830/canonical155 and zero decisions")
    directory, bank_dir = _path(MOVEMENT, RECORDING), _path(MOVEMENT, MOVEMENT_BANK)
    checkpoint = _path(MOVEMENT, MOVEMENT_POLICY)/MOVEMENT_CHECKPOINT
    sources = {name: directory/name for name in ("evaluation.json", "traces.npz", "model.xml")}
    sources.update({"old-request.json": directory/"request.json", "old-supervisor.json": directory/"supervisor.json",
        "validated-bank.json": bank_dir/"validated-bank.json", "old-bank-model.xml": bank_dir/"model.xml",
        "old-bank-request.json": bank_dir/"request.json", "old-bank-supervisor.json": bank_dir/"supervisor.json",
        "legacy-checkpoint-manifest.json": checkpoint/"manifest.json", "legacy-checkpoint-state.npz": checkpoint/"state.npz"})
    hashes = _pins(supervisor, sources.values(), budget)
    receipts = {}
    for identity, names in ((RECORDING, ("evaluation.json", "traces.npz", "model.xml", "request.json")),
            (MOVEMENT_BANK, ("validated-bank.json", "model.xml", "request.json")),
            (MOVEMENT_POLICY, (MOVEMENT_CHECKPOINT+"/manifest.json", MOVEMENT_CHECKPOINT+"/state.npz"))):
        receipt = _receipt(MOVEMENT, identity, names, supervisor, budget, hashes, required=identity != MOVEMENT_POLICY)
        if receipt is not None:
            receipts[identity] = receipt
            if identity == MOVEMENT_POLICY:
                sources["old-policy-supervisor.json"] = _path(MOVEMENT, identity)/"supervisor.json"
    request = _read(directory/"request.json")
    ec = request.get("config", {})
    evaluation, bank, manifest = (_read(path) for path in
        (directory/"evaluation.json", bank_dir/"validated-bank.json", checkpoint/"manifest.json"))
    frozen = dict(policy_job=MOVEMENT_POLICY, checkpoint=MOVEMENT_CHECKPOINT,
        checkpoint_manifest_sha256=hashes[str(checkpoint/"manifest.json")], state_sha256=hashes[str(checkpoint/"state.npz")])
    contracts = evaluation.get("contracts", {})
    environment = contracts.get("environment", {})
    if (request.get("id") != RECORDING or request.get("output") != str(directory)
            or receipts[RECORDING].get("config") != ec or ec.get("operation") != "evaluate"
            or ec.get("mode") != "gpu_eval" or ec.get("bank_job") != MOVEMENT_BANK
            or ec.get("checkpoint_job") != MOVEMENT_POLICY or ec.get("checkpoint") != MOVEMENT_CHECKPOINT
            or ec.get("movement_frame") != "canonical_LF_v2" or ec.get("movement_action") != "posture_rates"
            or evaluation.get("complete") is not True or evaluation.get("stats_adaptation") is not False
            or evaluation.get("optimizer_updates") != 0 or evaluation.get("frozen_checkpoint") != frozen
            or manifest.get("schema") != "boulder_gpu_learner_v1" or manifest.get("contracts") != contracts
            or manifest.get("state_sha256") != frozen["state_sha256"]
            or contracts.get("observation", {}).get("size") != 718
            or contracts.get("observation", {}).get("id") != "movement_preparation_canonical_lf_observation_v2"
            or contracts.get("action") != dict(id="movement_preparation_canonical_lf_motor_v2",
                interface="posture_rates", size=26, active_actions=3)
            or contracts.get("profile") != "baseline" or environment.get("horizon_s") != HORIZON
            or environment.get("inner_period_s") != INNER_DT or environment.get("policy_period_s") != POLICY_DT
            or receipts[MOVEMENT_BANK]["config"].get("mode") != "gpu_validate"
            or bank.get("model_xml_sha256") != hashes[str(directory/"model.xml")]
            or hashes[str(bank_dir/"model.xml")] != hashes[str(directory/"model.xml")]):
        raise ValueError("Fixed4258 recording/source/config/frozen canonical155 ABI mismatch")
    _numeric_state(checkpoint/"state.npz", manifest, 718, budget)
    _exclusive(output, (*sources, "legacy-recording.json"))
    artifacts = _copy(output, sources, hashes, budget)
    report = dict(schema="contact_task_legacy_recording_v1", complete=True, status="HISTORICAL_RECORDING_IMPORTED",
        old_source_files=hashes, artifacts=artifacts, old_config=ec,
        selected_bank=dict(job=MOVEMENT_BANK, artifact="validated-bank.json", sha256=hashes[str(bank_dir/"validated-bank.json")]),
        frozen_checkpoint_state=dict(**frozen, manifest_artifact="legacy-checkpoint-manifest.json",
            state_artifact="legacy-checkpoint-state.npz", contracts=contracts),
        recorded_clock=dict(horizon_s=HORIZON, inner_period_s=INNER_DT, policy_period_s=POLICY_DT,
            physics_timestep_s=PHYSICS_DT, trace_clock="ordinal inner-step samples from original sealed status, not wall time"),
        training_gate=False, new_task_conformance_claimed=False, native_conformance_claimed=False,
        task_conversion=False, stats_adaptation=False, physics_steps=0, actor_calls=0, optimizer_updates=0,
        RL_transitions=0, BC_attempts=0, actual_resources=deepcopy(budget.actual),
        historical_interactions_transferred=0, runtime_accounting="current fresh worker, no historical credit",
        rendering_status="UNAVAILABLE: corrected-camera legacy renderer not implemented")
    _write(output/"legacy-recording.json", report)
    return report


def legacy_video(c, budget, output, supervisor):
    """Fail before any renderer until literal-state camera reconstruction exists."""
    _entry(c, budget, output, supervisor, "legacy_video", "video_export")
    raise NotImplementedError("Legacy corrected-camera rendering is unavailable; do not route through the H8/636 video verifier or rewrite old videos")
