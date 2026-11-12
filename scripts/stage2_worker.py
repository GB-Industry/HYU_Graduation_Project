"""Supervised Stage2 worker. Importing this file does not load an engine.

Protocol completion, physical qualification, and policy selection are distinct.
All backend entry points are lazy; there is deliberately no standalone CLI.
"""
from copy import deepcopy
from functools import cache, partial
import gc
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEET = ("LEFT_FOOT", "RIGHT_FOOT")
TASK_GOALS = ("redistribution", "unload")
OPERATIONS = dict(author="pose_opt", export="pose_opt", validate="gpu_validate", train="gpu_train",
    evaluate="gpu_eval", native="native_qual", select="pose_opt", video="video_export")
HORIZON = 10.
INNER_DT = .02
POLICY_PERIOD = 10
STEPS = 500
TRACE_FIELDS = ("qpos", "qvel", "ctrl", "eq_active", "done", "failure", "policy_actions")
COMMON_INITIAL_FIELDS = ("qpos", "qvel", "ctrl", "eq_active", "stamina", "start_index")
MATCHED_INITIAL_SCOPE = "matched_common_prepared_physical_state_original_reference_retained"
POSITIVE_CONTROL_POLICY = dict(id="stage2_shift_settle_unload_positive_control_v3", revision=3,
    scope="positive_constant_goal_comparator_only", feedback_sampling="each_0.2s_policy_decision",
    support_unload_gate=dict(actual_root_x="state.data.qpos[:,0]",
        target_root_x="env._bank_qpos[state.stance.start_index,0]+goal_lateral_m",
        root_x_error_max_m=.01, three_support_ready_required=True,
        reference_rate="max(abs(state.rate),axis=1)", reference_rate_max_abs_rad_s=.03,
        blocked_rate_max=0., reloading_allowed=True),
    clearance_gate=dict(target_force="max(target_force_applied_N,target_force_endpoint_N)",
        target_force_max_N=10., three_support_ready_required=True,
        reference_rate_max_abs_rad_s=.03, blocked_rate_max=0., retraction_allowed=True,
        loaded_release_rate_fraction=.2, until_both_epochs_contact_absence=True,
        assembled_contact_counts=["target_contacts_applied", "target_contacts_endpoint"],
        contact_count_validation="both_epochs_finite_nonnegative_integer",
        invalid_contact_counts_positive_rate_cap=0.),
    nonfinite_gate_measurements="block_positive_rate", clock_schedule=False,
    trajectory_replay=False, PPO_rates_constrained=False)
BASELINE = (ROOT / "outputs/macro2-natural-rest-v1/8ccc706d46da458eaa3473cfc5e98963"
    / "checkpoint-0000000100")


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value, *, readonly=False):
    from scripts.stage1_campaign import write_json
    write_json(Path(path), value, readonly=readonly)


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


@cache
def _curriculum():
    # Import the pure contract without executing boulder_v1's engine-owning __init__.
    spec = importlib.util.spec_from_file_location("stage2_layout_contract",
        ROOT / "src/boulder_v1/weight_shift_curriculum.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _device():
    import jax
    import jax.numpy as jp
    from boulder_v1 import gpu_learning as g
    from boulder_v1.gpu_weight_shift_env import GpuWeightShiftEnv
    from boulder_v1.weight_shift_layout import make_fixture
    from types import SimpleNamespace
    return SimpleNamespace(jax=jax, jp=jp, g=g, Env=GpuWeightShiftEnv, fixture=make_fixture)


def _producer(supervisor, identity, modes, names=()):
    job = supervisor.get(identity)
    directory = Path(job["output"])
    if (job["id"] != identity or job["state"] != "succeeded"
            or job["config"]["mode"] not in modes
            or directory != Path(supervisor.directory) / identity or directory != directory.resolve()):
        raise ValueError("Require sealed same-account producer of the expected mode")
    for name in names:
        path = directory / name
        if (Path(name).is_absolute() or ".." in Path(name).parts
                or path != path.resolve() or not path.is_file()
                or job.get("details", {}).get("files", {}).get(name) != _sha(path)):
            raise ValueError("Missing, changed or unsealed producer artifact: " + name)
    return job


def _historical(path, supervisor):
    path = Path(path)
    expected = supervisor.rules["old_account_sha256"].get(str(path))
    if expected is None or path != path.resolve() or _sha(path) != expected:
        raise ValueError("Historical source pin mismatch: " + str(path))
    return path


def _bank_identity(bank, c):
    api = _curriculum()
    layout = bank["layout"]
    api.assert_layout_split([layout])
    metadata = bank["fixture_metadata"]
    xml_hash = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
    if (bank["fixture"] != c["fixture"] or layout["region_id"] != c["layout_id"]
            or metadata["scene"] != layout["scene"] or xml_hash != bank["model_xml_sha256"]
            or xml_hash != metadata["model_xml_sha256"] or xml_hash != layout["model_sha256"]
            or bank["physical_parameters"] != metadata["profile"]
            or _digest(metadata["profile"]) != layout["profile_sha256"]):
        raise ValueError("Exact layout/model/profile bank binding mismatch")
    return layout


def load_bank(c, supervisor, *, validated=False):
    job = _producer(supervisor, c["bank_job"], ("pose_opt", "gpu_validate"))
    name = "validated-bank.json" if job["config"]["mode"] == "gpu_validate" else "bank.json"
    _producer(supervisor, job["id"], (job["config"]["mode"],), (name,))
    if validated and name != "validated-bank.json":
        raise ValueError("A sealed Stage2 validation producer is required")
    bank = _read(Path(job["output"]) / name)
    _bank_identity(bank, c)
    if job["config"].get("operation") not in ("author", "validate"):
        raise ValueError("Not a Stage2 bank producer")
    return bank


def _split_guard(c, bank, supervisor):
    partition = bank["layout"]["partition"]
    if partition == "test" and c["operation"] in ("validate", "native"):
        if not (Path(supervisor.directory) / "POLICY_SELECTED.json").is_file():
            raise ValueError("No test-layout rollouts before policy selection")
    if c["operation"] == "train":
        if (Path(supervisor.directory) / "POLICY_SELECTED.json").exists():
            raise ValueError("Training closed by frozen policy selection")
        if partition != "train" or c["phase"] not in ("anchor", "layout_family", "qualified_randomization"):
            raise ValueError("Held-out geometry/calibration must never enter training")
        if c["phase"] == "anchor" and bank["layout"]["region_id"] != "anchor15":
            raise ValueError("Anchor training requires anchor geometry")
    if c["operation"] == "evaluate":
        if not ((c["phase"] == "validation" and partition in ("train", "validation"))
                or (c["phase"] == "test" and partition == "test")):
            raise ValueError("Validation may diagnose seen training geometry, never reserved test geometry")
        if partition == "test":
            selected = _read(Path(supervisor.directory) / "POLICY_SELECTED.json")
            policy = _checkpoint(c, supervisor)
            if any(selected.get(k) != v for k, v in policy.items()):
                raise ValueError("Test rollouts require the exact preselected frozen checkpoint")


def _checkpoint(c, supervisor):
    name = c["checkpoint"]
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Require one checkpoint directory name")
    job = _producer(supervisor, c["checkpoint_job"], ("gpu_train",),
        (name + "/manifest.json", name + "/state.npz"))
    if job["config"].get("operation") != "train":
        raise ValueError("Require a Stage2 policy checkpoint producer")
    return dict(policy_job=job["id"], checkpoint=name,
        checkpoint_manifest_sha256=job["details"]["files"][name + "/manifest.json"],
        state_sha256=job["details"]["files"][name + "/state.npz"])


def binding(env, supervisor):
    """Collection-level ABI, not a single training episode's XML/pose-bank hash."""
    api = _curriculum()
    rules = api.contract()
    source = _historical(ROOT / rules["foundation"]["source_bank"], supervisor)
    foundation = _read(source)
    layouts = [api.layout_candidate(foundation["fixture_metadata"]["scene"], r["id"])
        for r in rules["candidate_regions"]]
    api.assert_layout_split(layouts + [env.bank["layout"]])
    descriptor = deepcopy(env.contracts["controller"])
    descriptor["target_foot"] = "per_world_LEFT_FOOT_or_RIGHT_FOOT"
    if (env.task_goal not in TASK_GOALS or env.observation_size != 635
            or env.active_actions != (2 if env.task_goal == "redistribution" else 3)
            or env.identity["model_xml_sha256"] != env.bank["model_xml_sha256"]):
        raise ValueError("Stage2 exact constructor model/635-observation/task-action ABI mismatch")
    if env.bank["physical_parameters"] != foundation["physical_parameters"]:
        raise ValueError("Layout family must retain the original physical profile and limits")
    return dict(model_abi=dict(nq=32, nv=31, nu=25, family="stage2_original_physical_layout_family_v1",
            physical_parameters=env.bank["physical_parameters"],
            foundation_model_sha256=foundation["model_xml_sha256"]),
        observation=dict(id=env.contracts["observation_version"], size=635,
            layout=env.contracts["observation_layout"]),
        action=dict(id=env.contracts["abi"] + ":reference_rates", size=26, active_actions=env.active_actions),
        profile="baseline", environment=dict(family_contract_sha256=_digest(rules),
            source_bank_sha256=_sha(source), original_physical_limits=True,
            registered_train_geometry_ids=sorted(x["geometry_id"] for x in layouts if x["partition"] == "train"),
            all_source_geometry_ids=sorted(x["geometry_id"] for x in layouts),
            registered_regions=rules["candidate_regions"], randomization_half_width=rules["randomization_half_width"],
            exact_episode_XML_binding="strict_bank_constructor_per_job_not_checkpoint_single_XML",
            controller=descriptor, bank_controller=env.bank["controller"], reward_spec=env.reward_spec,
            task_goal=env.task_goal, active_actions=env.active_actions,
            goal_context=env._rest_observation_spec["pelvis_goal_z"],
            gpu_option_overrides=env.identity["gpu_option_overrides"], horizon_s=HORIZON,
            inner_period_s=INNER_DT, policy_period_s=.2, learning_reward_scale=.02))


def column_metrics(env, state):
    columns = env.summarize(state)
    if not isinstance(columns, dict) or any(not isinstance(v, (list, tuple, np.ndarray))
            or len(v) != env.nworld for v in columns.values()):
        raise ValueError("Expected per-world column-oriented environment summary")
    return [{key: values[i] for key, values in columns.items()} for i in range(env.nworld)]


def stable_hold(row):
    def finite(key):
        value = row.get(key)
        return isinstance(value, (int, float)) and math.isfinite(value)
    required = ("duration_s", "actual_duration_s", "valid_contact_s", "stable_s", "readiness_s")
    return bool(all(finite(k) for k in required) and not row.get("operational_abort", True)
        # Native float32 interval sums drift; the independent integer-tick clock
        # still has to cover the exact full horizon.
        and row.get("failure") in (0, 14) and row["duration_s"] >= HORIZON - .01
        and abs(row["actual_duration_s"] - HORIZON) <= 1e-5
        and row["valid_contact_s"] / row["duration_s"] >= .999
        and row["stable_s"] / row["duration_s"] >= .9 and row["readiness_s"] >= .5 - 1e-6
        and row.get("torque_measurement_valid") is True)


def unload_success(row):
    w = row.get("unload_window", {})
    values = [w.get(k) for k in ("duration_s", "gap_min_m", "normal_force_max_N",
        "resultant_force_max_N", "other_three_valid_fraction", "ready_s")]
    initial_force = row.get("target_force_initial_N")
    return bool(row.get("task_goal") == "unload" and stable_hold(row)
        and row.get("failure") == 0 and row.get("success") is True
        and row.get("readiness_contract") == "weight_shift_three_support_v1"
        and row.get("target_foot") in FEET and isinstance(initial_force, (int, float))
        and math.isfinite(initial_force) and initial_force > 5.
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
        and .5 - 1e-6 <= values[0] <= HORIZON and values[1] > .0002
        and 0. <= values[2] <= 1. and 0. <= values[3] <= 1.
        and .999 <= values[4] <= 1. and .5 - 1e-6 <= values[5] <= values[0] + 1e-6
        and w.get("assembled_contacts_max") == 0 and w.get("both_epochs_measured") is True)


def redistribution_success(row):
    initial = row.get("target_force_initial_N")
    forces = [row.get("target_force_" + epoch + "_N") for epoch in ("applied", "endpoint")]
    window = row.get("redistribution_window_s")
    return bool(row.get("task_goal") == "redistribution" and stable_hold(row)
        and row.get("readiness_contract") == "weight_shift_redistribution_support_v1"
        and row.get("failure") == 0 and row.get("success") is True
        and row.get("target_foot") in FEET
        and isinstance(initial, (int, float)) and math.isfinite(initial) and initial > 5.
        and all(isinstance(f, (int, float)) and math.isfinite(f) and 0. <= f <= .5 * initial for f in forces)
        and isinstance(window, (int, float)) and math.isfinite(window) and .5 - 1e-6 <= window <= HORIZON
        and row.get("applied_contact_valid") is True and row.get("endpoint_contact_valid") is True)


def task_success(row, task_goal):
    if task_goal not in TASK_GOALS:
        raise ValueError("Unknown Stage2 task goal")
    return redistribution_success(row) if task_goal == "redistribution" else unload_success(row)


def _task_goal(c, bank):
    qualification = bank.get("stage2_qualification", {})
    task_goal = qualification.get("task_goal", "redistribution")
    if c["operation"] == "validate" or not qualification:
        task_goal = "unload" if c.get("clearance_m", 0.) > 0. else "redistribution"
    if task_goal not in TASK_GOALS:
        raise ValueError("Unknown bank task goal")
    return task_goal


def competence(rows, task_goal):
    if task_goal not in TASK_GOALS:
        raise ValueError("Unknown competence task goal")
    identities = [(r["repeat"], r["world"], r["start_id"], r["target_foot"]) for r in rows]
    if len(identities) != len(set(identities)) or any(r["target_foot"] not in FEET for r in rows):
        raise ValueError("Competence requires unique actual per-foot episodes")
    result = {}
    for foot in FEET:
        own = [r for r in rows if r["target_foot"] == foot]
        result[foot] = dict(episodes=len(own), **{"valid_" + task_goal + "_rate":
            sum(task_success(r, task_goal) for r in own) / max(1, len(own))})
    return result


def partial_success(row):
    fraction = row.get("target_force_reduction_fraction")
    initial_force = row.get("target_force_initial_N")
    return bool(stable_hold(row) and not unload_success(row)
        and isinstance(initial_force, (int, float)) and math.isfinite(initial_force) and initial_force > 5.
        and isinstance(fraction, (int, float)) and math.isfinite(fraction) and fraction >= .5)


def four_point_hold(row):
    loads = [row.get("foot_load_" + epoch + "_min_N", []) for epoch in ("applied", "endpoint")]
    slips = row.get("foot_slip_max_m_s", [])
    return bool(stable_hold(row) and all(len(v) == 2 and all(isinstance(x, (int, float))
        and math.isfinite(x) and x > 5. for x in v) for v in loads)
        and len(slips) == 2 and all(isinstance(x, (int, float)) and 0. <= x <= .01 for x in slips)
        and row.get("bad_contact_s") == 0.)


def control_grid(c):
    """Constant goals only; positive lateral moves toward RF for an LF target."""
    lateral = abs(c.get("lateral_m", 0.))
    if lateral > .1 or c.get("clearance_m", 0.) > .01:
        raise ValueError("Goal exceeds the implemented Stage2 command bounds")
    if lateral or c.get("clearance_m", 0.) or c.get("support_fraction", 1.) != 1.:
        return [(lateral, c["support_fraction"], c["clearance_m"])]
    grid = [(.03, .4, 0.)]
    candidate = c.get("candidate", 0)
    if candidate:
        expanded = [(x, f, z) for x in (.04, .08, .1) for f in (1., .5, 0.) for z in (0., .002, .005)]
        if not 1 <= candidate <= len(expanded):
            raise ValueError("candidate must select a declared constant-goal variant")
        grid = [expanded[candidate - 1]]
    return grid


def goal_rates(command, goals, *, xp=np):
    """Pure vectorized rates. Support intent has the opposite sign to fraction."""
    return xp.clip((goals - command) / xp.asarray([.025, -.5, .01]) / .2, -1., 1.)


def _goal_policy(b, env, goals):
    goals = b.jp.asarray(goals)
    unload_gate = POSITIVE_CONTROL_POLICY["support_unload_gate"]
    clearance_gate = POSITIVE_CONTROL_POLICY["clearance_gate"]
    def policy(state):
        m = state.stance.metrics
        command = b.jp.stack((m["lateral_command_m"], state.support_fraction, m["clearance_command_m"]), axis=1)
        rates = goal_rates(command, goals, xp=b.jp)
        reference_rate = b.jp.max(b.jp.abs(state.rate), axis=1)
        settled = b.jp.isfinite(reference_rate) & (reference_rate <= unload_gate["reference_rate_max_abs_rad_s"])
        target_x = env._bank_qpos[state.stance.start_index, 0] + goals[:, 0]
        error_x = b.jp.abs(state.data.qpos[:, 0] - target_x)
        shifted = b.jp.isfinite(error_x) & (error_x <= unload_gate["root_x_error_max_m"])
        unload = shifted & m["three_support_ready"] & settled
        support = b.jp.where(unload, rates[:, 1], b.jp.minimum(rates[:, 1], 0.))
        if env.task_goal == "redistribution":
            return b.jp.concatenate((rates[:, :1], support[:, None], b.jp.zeros((env.nworld, 24))), axis=1)
        load = b.jp.maximum(m["target_force_applied_N"], m["target_force_endpoint_N"])
        clear = (b.jp.isfinite(load) & (load <= clearance_gate["target_force_max_N"])
            & m["three_support_ready"] & b.jp.isfinite(reference_rate)
            & (reference_rate <= clearance_gate["reference_rate_max_abs_rad_s"]))
        counts = []
        for name in clearance_gate["assembled_contact_counts"]:
            value = m.get(name)
            if isinstance(value, np.ndarray) and value.dtype.kind == "O":
                value = value.tolist()
            if isinstance(value, (list, tuple)):
                value = [b.jp.nan if count is None else count for count in value]
            value = b.jp.asarray(b.jp.nan if value is None else value, dtype=goals.dtype)
            counts.append(b.jp.broadcast_to(value, (env.nworld,)))
        counts = b.jp.stack(counts, axis=1)
        measured = b.jp.all(b.jp.isfinite(counts) & (counts >= 0.) & (counts == b.jp.floor(counts)), axis=1)
        absent = b.jp.all(counts == 0., axis=1)
        cap = b.jp.where(measured, b.jp.where(absent, 1., clearance_gate["loaded_release_rate_fraction"]), 0.)
        clearance = b.jp.where(clear, b.jp.minimum(rates[:, 2], cap), b.jp.minimum(rates[:, 2], 0.))
        return b.jp.concatenate((rates[:, :1], support[:, None], clearance[:, None], b.jp.zeros((env.nworld, 23))), axis=1)
    return policy


def _env(b, c, bank, split="all"):
    return b.Env(c["nworld"], bank, split=split, fixture=c["fixture"], horizon_s=HORIZON,
        seed=c["seed"], perturb=c.get("perturb", False), target_foot="alternating", decimation=10,
        factory=partial(b.fixture, bank), reward_scale=.02, task_goal=_task_goal(c, bank))


def _initial(b, env, seed, offset=0):
    indices = (b.jp.arange(env.nworld) // 2 + offset) % len(env.starts)
    keys = b.jax.vmap(lambda i: b.jax.random.fold_in(b.jax.random.PRNGKey(seed), i))(b.jp.arange(env.nworld))
    state = env._make_state(indices, keys, b.jp.zeros(env.nworld, b.jp.int32), prepared=True)
    bad = ~b.jp.asarray(env.prep_valid)[indices]
    return state._replace(done=bad, failure=b.jp.where(bad, 13, 0))


def _quota_room(budget, amount):
    if budget.actual["policy_decisions"] + amount > budget.job["quota"]["policy_decisions"]:
        raise ValueError("Insufficient reserved policy decisions for the next bounded chunk")


def evaluate(env, initial, policy, budget, output, label, *, backend=None, record=True, minimum_headroom_s=180., row_classifier=None):
    """No resets: terminal worlds freeze; only actual batched env.step calls charge."""
    from scripts.rest_worker import headroom
    b = _device() if backend is None else backend
    jax, jp = b.jax, b.jp
    if not math.isclose(env.decision_dt, INNER_DT) or not math.isclose(env.horizon_s, HORIZON):
        raise ValueError("Evaluation requires the fixed .02s inner/10s task clocks")
    metric_names = tuple(sorted(initial.stance.metrics))
    def snapshot(s, a):
        return (s.data.qpos, s.data.qvel, s.data.ctrl, s.data.eq_active, s.done, s.failure, a,
            *(s.stance.metrics[k] for k in metric_names))
    def chunk(carry, count):
        def one(carry, index):
            state, held, calls = carry
            active = (index < count) & jp.any(~state.done)
            due = active & (state.ticks % (env.decimation * POLICY_PERIOD) == 0) & ~state.done
            proposed = jax.lax.cond(jp.any(due), lambda _: policy(state), lambda _: held, None)
            held = jp.where(due[:, None], proposed, held)
            after = jax.lax.cond(active, lambda _: env.step(state, held), lambda _: state, None)
            return (after, held, calls + active.astype(jp.int32)), snapshot(after, held)
        return jax.lax.scan(one, carry, jp.arange(32))
    chunk = jax.jit(chunk)
    state, held, calls = initial, jp.zeros((env.nworld, 26)), jp.asarray(0, jp.int32)
    saved = [[np.asarray(v)[None]] for v in snapshot(state, held)] if record else None
    completed = actual = 0
    last = None
    stopped = False
    with (Path(output) / (label + "-progress.jsonl")).open("x") as log:
        while completed < STEPS:
            if not bool(jp.any(~state.done)):
                break
            if not headroom(budget, max(minimum_headroom_s, 2.5 * (last or 0.) + 45.)):
                stopped = True
                break
            count = min(32, STEPS - completed)
            _quota_room(budget, count * env.nworld)
            before = time.monotonic()
            previous_calls = int(calls)
            (state, held, calls), trace = chunk((state, held, calls), jp.asarray(count, jp.int32))
            jax.block_until_ready(state)
            last = time.monotonic() - before
            used = int(calls) - previous_calls
            budget.charge("policy_decisions", used * env.nworld)
            actual += used
            completed += used
            if saved is not None:
                for rows, value in zip(saved, trace):
                    rows.append(np.asarray(value[:used]))
            log.write(json.dumps(dict(inner_steps=actual, charged_world_steps=actual * env.nworld,
                chunk_wall_s=last)) + "\n")
            log.flush()
            if bool(jp.any(state.operational_abort)):
                raise RuntimeError("Operational simulation overflow, not a physical qualification failure")
    status = dict(complete=True, status="COOPERATIVE_STOP" if stopped else "HORIZON" if actual == STEPS else "PHYSICAL_TERMINAL",
        horizon_executed=actual == STEPS, cooperative_headroom_stop=stopped,
        actual_inner_steps=actual, policy_decisions=actual * env.nworld, planned_inner_steps=STEPS)
    metrics = column_metrics(env, state)
    for row in metrics:
        if row_classifier is not None:
            row.update(row_classifier(row))
            continue
        weight_shift = row.get("task_goal") in TASK_GOALS
        row.update(stage2_qualification_applicable=weight_shift,
            unload_success=weight_shift and unload_success(row),
            redistribution_success=weight_shift and redistribution_success(row),
            task_success=weight_shift and task_success(row, env.task_goal),
            meaningful_partial=weight_shift and partial_success(row))
        if weight_shift:
            row["physical_valid"] = row["task_success"]
    _write(Path(output) / (label + ".json"), dict(metrics=metrics, status=status,
        task_goal=getattr(env, "task_goal", "stage1_posture")))
    trace = None if saved is None else {k: np.concatenate(v) for k, v in zip(
        (*TRACE_FIELDS, *("metric_" + k for k in metric_names)), saved)}
    return metrics, trace, status


def _save_traces(output, traces, *, append=False):
    if traces:
        # Stream one pass at a time: repeats must not accumulate entire device
        # trajectories in host RAM under the campaign's aggregate RSS cap.
        with zipfile.ZipFile(Path(output) / "traces.npz", "a" if append else "x",
                compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for name, values in traces.items():
                if name + ".npy" in archive.namelist():
                    raise ValueError("Refuse to replace an already recorded trace array")
                with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, np.asarray(values), allow_pickle=False)


def export(c, budget, output, supervisor):
    from scripts.stage2_policy import export as portable_export
    return portable_export(c, budget, output, supervisor)


def author(c, budget, output, supervisor):
    if c.get("trace_job") is not None and c["candidate"] == 255:
        from scripts.stage2_diagnose import run as diagnose
        return diagnose(c, budget, output, supervisor, load_bank(c, supervisor))
    from boulder_v1.weight_shift_layout import author_bank
    bank = author_bank(c, budget)
    _bank_identity(bank, c)
    _write(output / "bank.json", bank)
    (output / "model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True, status="ADMISSION_ONLY", admitted_starts=len(bank["starts"]),
        rejected=len(bank["rejected"]), authoring=bank["authoring"], training_gate=False,
        task_goal=_task_goal(c, bank), unload_gate=False,
        physical_validated=False, RL_transitions=0, scope="Genuine static admission, not integrated task qualification")


def validate(c, budget, output, supervisor):
    bank = load_bank(c, supervisor)
    _split_guard(c, bank, supervisor)
    if c["decisions"] < STEPS or c["nworld"] not in (6, 8) or 2 * len(bank["starts"]) > c["nworld"]:
        raise ValueError("Validation requires 6 or 8 worlds covering every start/foot and decisions >= 500")
    grid = control_grid(c)
    task_goal = _task_goal(c, bank)
    if task_goal == "redistribution" and any(goal[2] != 0. for goal in grid):
        raise ValueError("Use an explicit positive clearance probe to qualify unloading")
    if 1 + len(grid) > 32:
        raise ValueError("Qualification grid exceeds 32 total passes")
    b = _device()
    env = _env(b, c, bank)
    initial = _initial(b, env, c["seed"])
    _write(output / "preparation.json", dict(task_goal=task_goal, report=env.prep_report, contracts=env.contracts))
    (output / "model.xml").write_text(env.identity["xml"])
    trials, trace_written = {}, False
    for index, goal in enumerate([None, *grid]):
        label = "zero" if goal is None else f"positive-{index:02d}"
        goals = np.tile([0., 1., 0.] if goal is None else goal, (env.nworld, 1))
        goals[:, 0] *= np.where(np.asarray(initial.moving) == 2, 1., -1.)
        policy = (lambda s: b.jp.zeros((env.nworld, 26))) if goal is None else _goal_policy(b, env, goals)
        rows, trace, status = evaluate(env, initial, policy, budget, output, label, backend=b)
        for row, commanded in zip(rows, goals):
            row.update(goal_command=commanded.tolist(), trial=label,
                geometry_id=bank["layout"]["geometry_id"], model_sha256=bank["model_xml_sha256"])
        trials[label] = dict(metrics=rows, status=status,
            comparator="zero_rates" if goal is None else POSITIVE_CONTROL_POLICY["id"])
        traces = {label + "_" + k: v for k, v in trace.items()}
        traces[label + "_time_s"] = np.arange(len(trace["qpos"])) * INNER_DT
        _save_traces(output, traces, append=trace_written)
        trace_written = True
        if status["cooperative_headroom_stop"]:
            break
    qualifications, accepted = {}, deepcopy(bank)
    accepted["starts"] = []
    for start in bank["starts"]:
        zero = [r for r in trials["zero"]["metrics"] if r["start_id"] == start["id"]]
        source = bool(zero and {r["target_foot"] for r in zero} == set(FEET) and all(four_point_hold(r) for r in zero))
        positive, partial_controls, observations = {}, {}, {}
        positive_rows = [r for label, trial in trials.items() if label != "zero"
            for r in trial["metrics"] if r["start_id"] == start["id"]]
        for foot in FEET:
            for label, trial in trials.items():
                if label == "zero":
                    continue
                own = [r for r in trial["metrics"] if r["start_id"] == start["id"] and r["target_foot"] == foot]
                if own and all(unload_success(r) for r in own) and foot not in positive:
                    positive[foot] = dict(goal=own[0]["goal_command"], trial=label, evidence=own,
                        policy_id=POSITIVE_CONTROL_POLICY["id"])
                if own and all(redistribution_success(r) for r in own) and foot not in partial_controls:
                    partial_controls[foot] = dict(goal=own[0]["goal_command"], trial=label, evidence=own,
                        policy_id=POSITIVE_CONTROL_POLICY["id"])
                if own and any(partial_success(r) for r in own):
                    observations.setdefault(foot, []).extend(own)
        qualifications[start["id"]] = dict(split=start["split"], four_point_hold=source, source_evidence=zero,
            positive_controls=positive, partial_controls=partial_controls, positive_trials=positive_rows,
            independent_partial_observations=observations,
            failed_positive_trials=sum(not task_success(r, task_goal) for r in positive_rows),
            unload_both_feet=source and set(positive) == set(FEET),
            redistribution_both_feet=source and set(partial_controls) == set(FEET),
            resting_goal_qualified=False, resting_goal_scope="Separate historical task, not a Stage2 gate")
        if source:
            accepted["starts"].append(dict(start, physical_validated=True, validation_job=budget.job["id"]))
    complete_sweep = len(trials) == 1 + len(grid) and not any(t["status"]["cooperative_headroom_stop"] for t in trials.values())
    train = [s for s in accepted["starts"] if s["split"] == "train"]
    source_gate = bool(complete_sweep and len(train) >= 2 and any(s["split"] == "heldout" for s in accepted["starts"]))
    feasible = [s["id"] for s in train if qualifications[s["id"]]["redistribution_both_feet"]]
    redistribution_gate = task_goal == "redistribution" and source_gate and bool(feasible)
    unload_gate = bool(task_goal == "unload" and source_gate and all(q["unload_both_feet"] for q in qualifications.values()))
    gate = redistribution_gate if task_goal == "redistribution" else unload_gate
    cooperative_stop = any(t["status"]["cooperative_headroom_stop"] for t in trials.values())
    report = dict(complete=True, status="COOPERATIVE_STOP" if cooperative_stop else
        "REDISTRIBUTION_QUALIFIED" if redistribution_gate else "UNLOAD_QUALIFIED" if unload_gate else "PARTIAL_ONLY" if any(
        q["independent_partial_observations"] for q in qualifications.values()) else "NOT_QUALIFIED",
        task_goal=task_goal, redistribution_gate=bool(redistribution_gate), unload_gate=unload_gate,
        feasible_train_start_ids=feasible if task_goal == "redistribution" else [],
        source_admitted_start_ids=[s["id"] for s in accepted["starts"]],
        source_rejected_start_ids=[s["id"] for s in bank["starts"] if not qualifications[s["id"]]["four_point_hold"]],
        all_proposed_start_ids=[s["id"] for s in bank["starts"]],
        failed_positive_trials=sum(q["failed_positive_trials"] for q in qualifications.values()),
        training_gate=gate, geometry_id=bank["layout"]["geometry_id"], model_sha256=bank["model_xml_sha256"],
        profile_sha256=bank["layout"]["profile_sha256"], validation_job=budget.job["id"],
        qualifications=qualifications, backend="MJX-Warp", native_conformance_claimed=False,
        controller=deepcopy(env.contracts["controller"]), positive_control_policy=deepcopy(POSITIVE_CONTROL_POLICY),
        resting_goal_qualified=False, completed_sweep=complete_sweep, passes=len(trials),
        teacher_targets=False, scripted_comparators_only=True,
        policy_decisions=sum(t["status"]["policy_decisions"] for t in trials.values()),
        cooperative_headroom_stop=cooperative_stop)
    accepted["stage2_qualification"] = report
    _write(output / "validated-bank.json", accepted)
    _write(output / "qualification.json", report)
    _write(output / "evaluation.json", dict(report, arms=trials, contracts=env.contracts))
    _save_traces(output, dict(
        start_ids=np.array([env.starts[int(i)]["id"] for i in np.asarray(initial.stance.start_index)]),
        target_feet=np.array([FEET[int(i)-2] for i in np.asarray(initial.moving)])), append=trace_written)
    return report


def training_admission(bank, validation):
    q = bank.get("stage2_qualification", {})
    starts = bank.get("starts", [])
    task_goal = q.get("task_goal")
    if (task_goal not in TASK_GOALS or q.get("training_gate") is not True or validation.get("training_gate") is not True
            or q != validation or q.get("geometry_id") != bank["layout"]["geometry_id"]
            or q.get("model_sha256") != bank["model_xml_sha256"]
            or sum(s["split"] == "train" for s in starts) < 2
            or not any(s["split"] == "heldout" for s in starts)):
        raise ValueError("Exact sealed task-specific physical gate must precede PPO")
    feasible = []
    for start in starts:
        own = q["qualifications"].get(start["id"], {})
        source = own.get("source_evidence", [])
        if (start.get("physical_validated") is not True or own.get("split") != start["split"] or not own.get("four_point_hold")
                or {r.get("target_foot") for r in source} != set(FEET)
                or not all(four_point_hold(r) and r.get("start_id") == start["id"]
                    and r.get("task_goal") == task_goal and r.get("geometry_id") == q["geometry_id"]
                    and r.get("model_sha256") == q["model_sha256"] for r in source)):
            raise ValueError("Unqualified physical training source")
        controls = own.get("partial_controls" if task_goal == "redistribution" else "positive_controls", {})
        witnessed = set()
        for foot, control in controls.items():
            if (foot not in FEET or not control.get("evidence") or not all(task_success(r, task_goal) and r["target_foot"] == foot
                    and r.get("start_id") == start["id"]
                    and r["geometry_id"] == q["geometry_id"] and r["model_sha256"] == q["model_sha256"]
                    for r in control["evidence"])):
                raise ValueError("Command/IK intent is not measured task evidence")
            if task_goal == "redistribution" and control["goal"][2] != 0.:
                raise ValueError("Redistribution witnesses cannot command clearance")
            witnessed.add(foot)
        if task_goal == "unload" and witnessed != set(FEET):
            raise ValueError("Full unloading still requires both feet for every source")
        if start["split"] == "train" and witnessed == set(FEET):
            feasible.append(start["id"])
    if task_goal == "redistribution":
        if q.get("redistribution_gate") is not True or q.get("unload_gate") is not False or not feasible:
            raise ValueError("Redistribution requires a realizable two-foot maneuver on a training start, not heldout inheritance")
    elif q.get("unload_gate") is not True:
        raise ValueError("Full unloading gate missing")
    admitted = {s["id"] for s in starts}
    rejected = set(q.get("source_rejected_start_ids", []))
    if (set(q.get("source_admitted_start_ids", [])) != admitted or admitted & rejected
            or admitted | rejected != set(q.get("all_proposed_start_ids", []))):
        raise ValueError("Source exclusions must be reported without silent split relabeling")


def _expansion(c, bank, supervisor):
    """Authenticate competence before expanding the pure contract's layout family."""
    if c["phase"] == "anchor":
        return
    frozen = _checkpoint(c, supervisor)
    previous = supervisor.get(c["checkpoint_job"])
    manifest = _read(Path(previous["output"]) / c["checkpoint"] / "manifest.json")
    producer = _producer(supervisor, c["trace_job"], ("gpu_eval",), ("evaluation.json",))
    report = _read(Path(producer["output"]) / "evaluation.json")
    task_goal = _task_goal(c, bank)
    if (producer["config"].get("phase") != "validation" or report.get("evaluation_scope") != "validation"
            or report.get("partition") not in ("train", "validation") or report.get("frozen_checkpoint") != frozen
            or report.get("task_goal") != task_goal or report.get("optimizer_updates") != 0
            or report.get("cooperative_headroom_stop") or report.get("stats_adaptation") is not False):
        raise ValueError("Layout expansion requires sealed frozen two-foot validation competence")
    rows = report.get("arms", {}).get("ppo", [])
    identities = [(r["repeat"], r["world"], r["start_id"], r["target_foot"]) for r in rows]
    if len(identities) != len(set(identities)) or any(
            r.get("frozen_policy_sha256") != frozen["state_sha256"] or r.get("geometry_id") != report["geometry_id"] for r in rows):
        raise ValueError("Expansion competence must consist of unique checkpoint-bound actual episodes")
    measured_competence = competence(rows, task_goal)
    layouts = {l["geometry_id"]: l for l in manifest["curriculum"].get("qualified_layouts", [])}
    layouts[bank["layout"]["geometry_id"]] = bank["layout"]
    allowed = _curriculum().training_layouts(list(layouts.values()), set(layouts), stage=c["phase"],
        competence=measured_competence, task=task_goal)
    if bank["layout"]["geometry_id"] not in {l["geometry_id"] for l in allowed}:
        raise ValueError("Exact training layout is not admitted to this curriculum phase")


def train(c, budget, output, supervisor):
    bank = load_bank(c, supervisor, validated=True)
    _split_guard(c, bank, supervisor)
    producer = _producer(supervisor, c["bank_job"], ("gpu_validate",), ("qualification.json",))
    training_admission(bank, _read(Path(producer["output"]) / "qualification.json"))
    _expansion(c, bank, supervisor)
    if not c["updates"] or c["nworld"] * c["horizon"] % 2:
        raise ValueError("Require positive PPO cycles and samples divisible into two minibatches")
    from scripts.rest_worker import headroom, PolicyPeriod
    b = _device()
    env = _env(b, c, bank, split="train")
    env.validate_preparation()
    contract = binding(env, supervisor)
    cfg = b.g.PPOConfig(mode="scratch", learning_rate=c.get("policy_lr", .0002), initial_std=.4,
        epochs=2, minibatches=2, gamma=.999, gae_lambda=.995, active_actions=env.active_actions, entropy_coefficient=.001)
    curriculum = dict(stage="weight_shift", task_goal=env.task_goal, trained_geometry_ids=[], qualified_layouts=[], jobs=[], completed_rollouts=0)
    if c.get("checkpoint_job") is None:
        learner = b.g.init_learner(635, seed=c["seed"], config=cfg)
    else:
        _checkpoint(c, supervisor)
        previous = supervisor.get(c["checkpoint_job"])
        learner, restored, manifest = b.g.load_checkpoint(Path(previous["output"]) / c["checkpoint"], expected_contracts=contract)
        if restored != cfg or int(learner.bc_attempts):
            raise ValueError("Resume requires exactly the same scratch/no-BC PPO configuration")
        curriculum = deepcopy(manifest["curriculum"])
        if curriculum.get("task_goal") != env.task_goal:
            raise ValueError("Resume cannot reinterpret a different task's checkpoint")
    qualified = {layout["geometry_id"]: layout for layout in curriculum["qualified_layouts"]}
    qualified[bank["layout"]["geometry_id"]] = deepcopy(bank["layout"])
    curriculum["qualified_layouts"] = list(qualified.values())
    state = env.reset()
    b.jax.block_until_ready(state)
    _write(output / "preparation.json", dict(task_goal=env.task_goal, report=env.prep_report, contracts=env.contracts,
        model_sha256=bank["model_xml_sha256"], geometry_id=bank["layout"]["geometry_id"]))
    start = {k: int(getattr(learner, k)) for k in ("environment_transitions", "step", "accepted", "rejected")}
    initial_simulated_seconds = float(learner.simulated_seconds)
    rollout_env = PolicyPeriod(env, POLICY_PERIOD)
    kernels = b.g.training_kernels(rollout_env, c["horizon"], cfg)
    last, completed = None, 0
    with (output / "metrics.jsonl").open("x") as log:
        for index in range(c["updates"]):
            if not headroom(budget, max(240., 2.5 * (last or 0.) + 45.)):
                break
            amount = c["nworld"] * c["horizon"]
            _quota_room(budget, amount)
            budget.charge("policy_decisions", amount)
            before = time.monotonic()
            state, learner, metric = b.g.train(rollout_env, state, updates=1, horizon=c["horizon"],
                budget=budget, learner=learner, config=cfg, kernels=kernels)
            b.jax.block_until_ready(learner)
            last = time.monotonic() - before
            completed += 1
            curriculum["trained_geometry_ids"] = sorted(set(curriculum["trained_geometry_ids"]) | {bank["layout"]["geometry_id"]})
            curriculum["jobs"] = list(dict.fromkeys([*curriculum["jobs"], budget.job["id"]]))
            curriculum["completed_rollouts"] = int(learner.rollouts)
            row = {k: np.asarray(v).tolist() if v is not None else None for k, v in b.jax.device_get(metric).items()}
            row.update(cycle=index, cycle_wall_s=last, geometry_id=bank["layout"]["geometry_id"],
                task_goal=env.task_goal, active_actions=env.active_actions)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if not row["proposals_finite"]:
                raise RuntimeError("Nonfinite PPO proposal")
            if completed % 16 == 0:
                b.g.save_checkpoint(output / f"checkpoint-{int(learner.rollouts):010d}", learner,
                    config=cfg, contracts=contract, curriculum=curriculum)
    name = f"checkpoint-{int(learner.rollouts):010d}"
    if not (output / name).exists():
        b.g.save_checkpoint(output / name, learner, config=cfg, contracts=contract, curriculum=curriculum)
    return dict(complete=True, status="COOPERATIVE_STOP" if completed < c["updates"] else "PLANNED_CYCLES_COMPLETED",
        task_goal=env.task_goal, active_actions=env.active_actions, unload_gate=False,
        cooperative_headroom_stop=completed < c["updates"], planned_updates=c["updates"], completed_updates=completed,
        final_checkpoint=name, RL_transitions=int(learner.environment_transitions) - start["environment_transitions"],
        policy_decisions=completed * c["nworld"] * c["horizon"],
        inner_environment_calls=completed * c["horizon"] * POLICY_PERIOD,
        simulated_world_seconds=float(learner.simulated_seconds) - initial_simulated_seconds,
        PPO_optimizer_attempts=int(learner.step) - start["step"], PPO_accepted=int(learner.accepted) - start["accepted"],
        PPO_rejected=int(learner.rejected) - start["rejected"], BC_attempts=int(learner.bc_attempts),
        teacher_targets=False, imitation=False, stats_calibration_split="train_only", policy_period_s=.2,
        physical_policy_qualification=False, curriculum=curriculum, contracts=contract)


def _stage1_baseline(b, c, bank, supervisor):
    from boulder_v1.gpu_stance_env import GpuStanceEnv
    historical = _read(_historical(BASELINE / "manifest.json", supervisor))
    _historical(BASELINE / "state.npz", supervisor)
    original = historical["contracts"]
    if (original["observation"] != dict(id="resting_posture2_observation_v1", size=459)
            or original["action"] != dict(id="resting_posture2_motor_v1:reference_rates", size=26)
            or historical["config"]["active_actions"] != 2):
        raise ValueError("Pinned historical posture2 ABI is not 459 observations/two actions")
    learner, cfg, _ = b.g.load_checkpoint(BASELINE, expected_contracts=original)
    if cfg.mode != "scratch" or int(learner.bc_attempts):
        raise ValueError("Historical baseline is not a frozen scratch policy")
    clone = deepcopy(bank)
    clone["controller"] = deepcopy(original["environment"]["controller_spec"])
    reward_keys = ("id", "upper_scale", "all_scale", "pelvis_goal_z", "reach_s", "upper_effort_per_s",
        "all_effort_per_s", "stability_per_s", "goal_rest_per_s", "goal_progress", "goal_height_scale_m", "learning_reward_scale")
    clone["reward"] = {k: original["environment"]["reward_spec"][k] for k in reward_keys}
    clone["policy_decimation"] = 10
    env = GpuStanceEnv(c["nworld"], clone, split="all", fixture=c["fixture"], horizon_s=HORIZON,
        seed=c["seed"], perturb=c.get("perturb", False), decimation=10, factory=partial(b.fixture, clone))
    if (env.observation_size != 459 or env.active_actions != 2
            or env.contracts["observation_version"] != original["observation"]["id"]
            or env.identity["model_xml_sha256"] != bank["model_xml_sha256"]
            or env.controller_spec != original["environment"]["controller_spec"]):
        raise ValueError("Stage1 transfer environment does not preserve its own feature/action semantics")
    return env, lambda s: b.g.infer(learner, s.obs, config=cfg).at[:, 25].set(0.), dict(
        task_goal="stage1_posture",
        available=True, scope="baseline_fixed_posture_ABI_explicit_geometry_transfer_not_old_layout_qualification",
        stage2_action_authority=False, historical_contracts=original,
        manifest_sha256=_sha(BASELINE / "manifest.json"), state_sha256=_sha(BASELINE / "state.npz"))


def _initial_state_sha256(common):
    return _digest({name: dict(dtype=str(np.asarray(common[name]).dtype),
        shape=list(np.asarray(common[name]).shape), values=np.asarray(common[name]).tolist())
        for name in COMMON_INITIAL_FIELDS} | dict(start_ids=list(common["start_ids"]),
            ticks=np.asarray(common["ticks"]).tolist(),
            source_preparation_valid=np.asarray(common["source_preparation_valid"]).tolist()))


def _matched_stage1_initial(b, env, common, seed, *, expected_size=459):
    """One task-start reset, never an in-run state projection or reference adoption."""
    jp = b.jp
    n = env.nworld
    if (expected_size not in (459, 635) or env.observation_size != expected_size
            or env.active_actions not in ((2,) if expected_size == 459 else (2, 3))):
        raise ValueError("Matched initialization requires Stage1's own 459/posture2 ABI")
    indices = np.asarray(common["start_index"])
    if (indices.shape != (n,) or indices.dtype.kind not in "iu" or np.any(indices < 0)
            or np.any(indices >= len(env.starts))
            or [env.starts[int(i)]["id"] for i in indices] != common["start_ids"]):
        raise ValueError("Common state does not match Stage1's exact source order")
    shapes = dict(qpos=(n, 32), qvel=(n, 31), ctrl=(n, 25),
        eq_active=np.asarray(env._bank_equalities[indices]).shape, stamina=(n, 2))
    for field, shape in shapes.items():
        value = np.asarray(common[field])
        if value.shape != shape or value.dtype.kind not in "fibu" or not np.isfinite(value).all():
            raise ValueError("Invalid common initial " + field)
    ticks = np.asarray(common["ticks"])
    source_valid = np.asarray(common["source_preparation_valid"])
    if ticks.shape != (n,) or np.any(ticks != 0) or source_valid.shape != (n,) or source_valid.dtype.kind != "b":
        raise ValueError("Matched initialization is restricted to fresh task starts")
    if (np.any(np.abs(common["ctrl"]) > 1.) or not np.isin(common["eq_active"], (0, 1)).all()
            or np.any(np.asarray(common["stamina"]) <= 0.) or np.any(np.asarray(common["stamina"]) > 1.)
            or not np.allclose(np.linalg.norm(np.asarray(common["qpos"])[:, 3:7], axis=1), 1., atol=.003, rtol=0)):
        raise ValueError("Common physical state violates original initialization bounds")
    digest = _initial_state_sha256(common)
    if digest != common["initial_state_sha256"]:
        raise ValueError("Common initial state changed after recording")
    indices = jp.asarray(indices, jp.int32)
    keys = b.jax.vmap(lambda i: b.jax.random.fold_in(b.jax.random.PRNGKey(seed), i))(jp.arange(n))
    own = env._make_state(indices, keys, jp.zeros(n, jp.int32), prepared=False)
    if bool(jp.any(own.ticks != 0)) or bool(jp.any(own.stance.metrics["intervals"] != 0)):
        raise ValueError("Stage1 template is not a fresh cold reset")
    data = env._blank_data.replace(**{field: jp.asarray(common[field], dtype=getattr(env._blank_data, field).dtype)
        for field in ("qpos", "qvel", "ctrl", "eq_active")}, time=jp.zeros_like(env._blank_data.time))
    stamina = jp.asarray(common["stamina"], dtype=own.stamina.dtype)
    for field in ("qpos", "qvel", "ctrl", "eq_active"):
        if not np.array_equal(np.asarray(getattr(data, field)), np.asarray(common[field])):
            raise ValueError("Stage1 cannot represent the exact common initial " + field)
    if not np.array_equal(np.asarray(stamina), np.asarray(common["stamina"])):
        raise ValueError("Stage1 cannot represent the exact common initial stamina")
    state = own._replace(data=data, stamina=stamina, reference=env._bank_qpos[indices, 7:],
        rate=jp.zeros_like(own.rate), admitted=jp.zeros(n, bool))
    applied = env.forward(data)
    measurement = env.measure(applied, state.source, state.source, state.moving)
    applied_valid = env._contact_valid(measurement, state.source, stamina)
    applied_stable = env._stable(applied)
    applied_overflow = measurement.overflow
    b.jax.block_until_ready((applied_valid, applied_stable, applied_overflow))
    applied_hands = dict(rows=np.asarray(measurement.hand_rows).tolist(), holds=np.asarray(measurement.hand_hold).tolist())
    endpoint = env.forward(data)
    measurement = env.measure(endpoint, state.source, state.source, state.moving)
    endpoint_valid = env._contact_valid(measurement, state.source, stamina)
    endpoint_stable = env._stable(endpoint)
    if bool(jp.any(applied_overflow | measurement.overflow)):
        raise RuntimeError("Operational simulation overflow during matched initialization")
    equality_valid = jp.all(data.eq_active == env._bank_equalities[indices], axis=1)
    admitted = (jp.asarray(source_valid) & equality_valid & applied_valid & endpoint_valid
        & applied_stable & endpoint_stable)
    metrics = env._metrics(endpoint)
    metrics["controller_cached_feedforward_Nm"] = env._bank_feedforward[indices]
    # These are controller goals in the cold bank frame, not measured origins.
    for name in ("desired_height_m", "selected_height_m", "desired_elbow_rad", "selected_elbow_rad",
            "virtual_root_position_m"):
        key = "posture_mapper_" + name
        if expected_size == 459 or key in own.stance.metrics:
            metrics[key] = own.stance.metrics[key]
    if expected_size == 635:
        for key in ("target_foot_index", "mapper_target_reference", "mapper_virtual_root_position",
                "controller_cached_low_Nm", "controller_cached_high_Nm"):
            metrics[key] = own.stance.metrics[key]
    feet = endpoint.geom_xmat[:, env.effector_geoms[2:]]
    yaw = jp.arctan2(feet[..., 0, 1], feet[..., 1, 1])
    local = own.stance._replace(origin_qpos=data.qpos, origin_pelvis=endpoint.xpos[:, env.root_body],
        origin_pelvis_rotation=endpoint.xmat[:, env.root_body], previous_acceleration=jp.zeros_like(own.rate),
        origin_foot_yaw=yaw, previous_foot_yaw=yaw, metrics=metrics)
    state = env._observe(state._replace(stance=local, admitted=admitted, done=~admitted,
        failure=jp.where(admitted, 0, 13)), endpoint, measurement)
    b.jax.block_until_ready(state)
    proof = dict(initial_state_scope=MATCHED_INITIAL_SCOPE, common_initial_state_sha256=digest,
        original_reference_retained=True, reference_rate_zero=True, original_feedforward_cache=True,
        initialization_integration_intervals=0, admission_sampling="two_fresh_initial_state_solves_no_integrated_interval",
        applied_hands=applied_hands, endpoint_hands=dict(rows=np.asarray(measurement.hand_rows).tolist(),
            holds=np.asarray(measurement.hand_hold).tolist()), source_contacts=np.asarray(state.source).tolist(),
        applied_four_support_valid=np.asarray(applied_valid).tolist(), endpoint_four_support_valid=np.asarray(endpoint_valid).tolist(),
        applied_stable=np.asarray(applied_stable).tolist(), endpoint_stable=np.asarray(endpoint_stable).tolist(),
        equality_identity_valid=np.asarray(equality_valid).tolist(), admitted=np.asarray(admitted).tolist())
    return state, proof


def _release_device_cache(b):
    gc.collect()
    b.jax.clear_caches()
    gc.collect()


def gpu_evaluation(c, budget, output, supervisor):
    bank = load_bank(c, supervisor, validated=True)
    _split_guard(c, bank, supervisor)  # In particular, before any test backend construction.
    if c["decisions"] < STEPS or c["nworld"] < 2 * len(bank["starts"]):
        raise ValueError("Matched evaluation must cover all starts/both feet and reserve >=500 inner steps")
    frozen = _checkpoint(c, supervisor)
    b = _device()
    env = _env(b, c, bank)
    task_goal = env.task_goal
    contract = binding(env, supervisor)
    policy_job = supervisor.get(c["checkpoint_job"])
    learner, cfg, manifest = b.g.load_checkpoint(Path(policy_job["output"]) / c["checkpoint"], expected_contracts=contract)
    if cfg.mode != "scratch" or cfg.active_actions != env.active_actions or int(learner.bc_attempts):
        raise ValueError("Frozen teacher-free Stage2 checkpoint required")
    if manifest["curriculum"].get("task_goal") != task_goal:
        raise ValueError("Frozen checkpoint curriculum has a different task goal")
    trained = manifest["curriculum"]["trained_geometry_ids"]
    seen = bank["layout"]["geometry_id"] in trained
    if seen and bank["layout"]["partition"] != "train":
        raise ValueError("Held-out geometry already appeared in actual training curriculum")
    _write(output / "preparation.json", dict(task_goal=task_goal, report=env.prep_report, contracts=env.contracts))
    (output / "model.xml").write_text(env.identity["xml"])
    controller = deepcopy(env.contracts["controller"])
    arms, statuses, trace_written = {k: [] for k in ("zero", "stage1", "positive", "ppo")}, {}, False
    baseline = dict(available=False, status="NOT_ATTEMPTED", fabricated_zero=False)
    initials = []

    def record(arm, repeat, rows, trace, status):
        nonlocal trace_written
        reference = initials[repeat]
        label = f"r{repeat:02d}_{arm}"
        for world, row in enumerate(rows):
            if row["start_id"] != reference["start_ids"][world]:
                raise ValueError("Comparator summary does not match the recorded start order")
            if arm != "stage1" and row.get("task_goal") != task_goal:
                raise ValueError("Comparator task identity must come from its actual environment")
            row.update(repeat=repeat, world=world, target_foot=reference["target_feet"][world],
                common_initial_state_sha256=reference["initial_state_sha256"],
                task_goal="stage1_posture" if arm == "stage1" else task_goal, comparison_task_goal=task_goal,
                layout_id=c["layout_id"], geometry_id=bank["layout"]["geometry_id"],
                frozen_policy_sha256=frozen["state_sha256"], episode_id=f"{label}_w{world:02d}",
                arm=arm, policy_sha256=frozen["state_sha256"] if arm == "ppo" else
                    baseline["state_sha256"] if arm == "stage1" else None,
                goal_command=reference["goals"][world] if arm == "positive" else [0., 1., 0.] if arm == "zero" else None,
                comparison_positive_goal=reference["goals"][world],
                positive_goal_qualified_for_start=reference["proven_goals"][world] if arm == "positive" else None)
            row["unload_success"] = arm != "stage1" and unload_success(row)
            row["redistribution_success"] = arm != "stage1" and redistribution_success(row)
            row["task_success"] = arm != "stage1" and task_success(row, task_goal)
        arms[arm].extend(rows)
        statuses[label] = status
        traces = {label + "_" + k: v for k, v in trace.items()}
        traces[label + "_start_ids"] = np.array([r["start_id"] for r in rows])
        traces[label + "_target_feet"] = np.array([r["target_foot"] for r in rows])
        traces[label + "_time_s"] = np.arange(len(trace["qpos"])) * INNER_DT
        _save_traces(output, traces, append=trace_written)
        trace_written = True

    stop = False
    for repeat in range(2 * c["repeats"]):
        initial = _initial(b, env, c["seed"] + repeat, offset=repeat)
        goals, proven_goals = [], []
        for i, moving in zip(np.asarray(initial.stance.start_index), np.asarray(initial.moving)):
            start_id, foot = env.starts[int(i)]["id"], FEET[int(moving)-2]
            qualified = bank["stage2_qualification"]["qualifications"].get(start_id, {})
            controls = qualified.get("partial_controls" if task_goal == "redistribution" else "positive_controls", {})
            control = controls.get(foot)
            attempted = next((r["goal_command"] for r in qualified.get("positive_trials", [])
                if r["target_foot"] == foot and r.get("task_goal") == task_goal), None)
            goals.append(control["goal"] if control else attempted)
            proven_goals.append(control is not None)
        initials.append(dict(
            **{field: np.array(getattr(initial.data, field), copy=True)
                for field in ("qpos", "qvel", "ctrl", "eq_active")},
            stamina=np.array(initial.stamina, copy=True), start_index=np.array(initial.stance.start_index, copy=True),
            ticks=np.array(initial.ticks, copy=True),
            source_preparation_valid=np.asarray(env.prep_valid)[np.asarray(initial.stance.start_index)]
                & ~np.asarray(initial.done) & ~np.asarray(initial.operational_abort),
            start_ids=[env.starts[int(i)]["id"] for i in np.asarray(initial.stance.start_index)],
            target_feet=[FEET[int(i)-2] for i in np.asarray(initial.moving)], goals=goals, proven_goals=proven_goals))
        initials[-1]["initial_state_sha256"] = _initial_state_sha256(initials[-1])
        _save_traces(output, {f"r{repeat:02d}_common_initial_" + field: initials[-1][field]
            for field in (*COMMON_INITIAL_FIELDS, "ticks", "source_preparation_valid", "start_ids")}, append=trace_written)
        trace_written = True
        policies = dict(zero=lambda s: b.jp.zeros((env.nworld, 26)),
            ppo=lambda s: b.g.infer(learner, s.obs, config=cfg).at[:, env.active_actions:].set(0.))
        if all(goal is not None for goal in goals):
            policies["positive"] = _goal_policy(b, env, goals)
        for arm in ("zero", "positive", "ppo"):
            if arm not in policies:
                statuses[f"r{repeat:02d}_{arm}"] = dict(status="MISSING_OR_FAILED", complete=True, policy_decisions=0)
                continue
            label = f"r{repeat:02d}_{arm}"
            rows, trace, status = evaluate(env, initial, policies[arm], budget, output, label, backend=b)
            record(arm, repeat, rows, trace, status)
            if status["cooperative_headroom_stop"]:
                stop = True
                break
        if stop:
            break

    # Only detached host initial states survive the owner switch. Stage1 uses
    # them once at reset, with its own original reference and fresh histories.
    del env, initial, policies, learner
    _release_device_cache(b)
    from scripts.rest_worker import headroom
    if not stop and not headroom(budget, 180.):
        stop = True
    baseline_env = baseline_policy = initial = None
    if not stop:
        try:
            baseline_env, baseline_policy, baseline = _stage1_baseline(b, c, bank, supervisor)
        except (ValueError, KeyError, OSError, ImportError) as exc:
            baseline = dict(available=False, status="MISSING_OR_FAILED", reason=str(exc), fabricated_zero=False)
    else:
        baseline.update(status="COOPERATIVE_STOP", reason="No baseline construction after a cooperative stop")
    try:
        if baseline_env is not None:
            baseline.update(initial_state_scope=MATCHED_INITIAL_SCOPE, independent_preparation_used_for_task_start=False,
                independent_preparation_report=baseline_env.prep_report, matched_initializations=[])
            for repeat, reference in enumerate(initials):
                if not headroom(budget, 180.):
                    stop = True
                    break
                try:
                    initial, proof = _matched_stage1_initial(b, baseline_env, reference, c["seed"] + repeat)
                except ValueError as exc:
                    baseline.update(available=False, status="INITIALIZATION_FAILED", reason=str(exc))
                    break
                baseline["matched_initializations"].append(dict(repeat=repeat, **proof))
                if not all(proof["admitted"]):
                    baseline["status"] = "INITIAL_ADMISSION_FAILED"
                rows, trace, status = evaluate(baseline_env, initial, baseline_policy, budget, output,
                    f"r{repeat:02d}_stage1", backend=b)
                record("stage1", repeat, rows, trace, status)
                if status["cooperative_headroom_stop"]:
                    stop = True
                    break
    finally:
        del initial, baseline_env, baseline_policy
        _release_device_cache(b)
    for repeat in range(len(initials)):
        statuses.setdefault(f"r{repeat:02d}_stage1", dict(status="COOPERATIVE_STOP" if stop else "MISSING_OR_FAILED",
            complete=True, policy_decisions=0))
    _write(output / "matched-initialization.json", dict(initial_state_scope=MATCHED_INITIAL_SCOPE,
        common_states=[dict(repeat=i, common_initial_state_sha256=r["initial_state_sha256"],
            start_ids=r["start_ids"], start_index=r["start_index"].tolist(),
            source_preparation_valid=r["source_preparation_valid"].tolist()) for i, r in enumerate(initials)],
        stage1_admissions=baseline.get("matched_initializations", [])))
    report = dict(complete=True, status="COOPERATIVE_STOP" if stop else "EVALUATION_FINISHED",
        task_goal=task_goal, active_actions=cfg.active_actions, unload_gate=False,
        full_unload_demonstrated=False, generalization_unmet=True,
        geometry_exposure="seen" if seen else "unseen", claim_scope=task_goal + "_only_not_climbing_or_transfer",
        competence=competence(arms["ppo"], task_goal),
        cooperative_headroom_stop=stop, evaluation_scope=c["phase"], policy_source=c["checkpoint_job"],
        checkpoint=c["checkpoint"], frozen_checkpoint=frozen, trained_geometry_ids=trained,
        geometry_id=bank["layout"]["geometry_id"], partition=bank["layout"]["partition"],
        layout_id=c["layout_id"], arms=arms, statuses=statuses, stage1_baseline=baseline,
        optimizer_updates=0, stats_adaptation=False, native_closed_loop_claimed=False,
        positive_control_scope="Measured shift-and-settle before support unloading; low-force/settled clearance; no clock schedule or trajectory imitation",
        positive_control_policy=deepcopy(POSITIVE_CONTROL_POLICY), controller=controller,
        environment_execution="Serial Stage2 then Stage1; matched common physical initialization, original Stage1 cold reference retained, no in-run projection",
        initial_state_scope=MATCHED_INITIAL_SCOPE, initial_state_provenance="matched-initialization.json",
        contracts=contract, exact_model_sha256=bank["model_xml_sha256"],
        policy_decisions=sum(s["policy_decisions"] for s in statuses.values()),
        planned_passes=4 * 2 * c["repeats"], metrics_sampling="Native-cadence accumulators; recorded .02s state snapshots")
    _write(output / "evaluation.json", report)
    return report


def select(c, budget, output, supervisor):
    if (Path(supervisor.directory) / "POLICY_SELECTED.json").exists():
        raise ValueError("Policy selection is write-once")
    frozen = _checkpoint(c, supervisor)
    producer = _producer(supervisor, c["trace_job"], ("gpu_eval",), ("evaluation.json", "traces.npz", "model.xml"))
    report = _read(Path(producer["output"]) / "evaluation.json")
    policy = supervisor.get(c["checkpoint_job"])
    manifest = _read(Path(policy["output"]) / c["checkpoint"] / "manifest.json")
    task_goal = manifest["contracts"]["environment"]["task_goal"]
    if task_goal not in TASK_GOALS:
        raise ValueError("Unknown checkpoint task goal")
    trained = manifest["curriculum"]["trained_geometry_ids"]
    if (producer["config"].get("operation") != "evaluate" or producer["config"].get("phase") != "validation"
            or producer["config"].get("checkpoint_job") != frozen["policy_job"]
            or producer["config"].get("checkpoint") != frozen["checkpoint"]
            or report.get("evaluation_scope") != "validation" or report.get("partition") not in ("train", "validation")
            or report.get("task_goal") != task_goal or report.get("trained_geometry_ids") != trained
            or manifest["config"]["active_actions"] != (2 if task_goal == "redistribution" else 3)
            or report.get("cooperative_headroom_stop") or report.get("frozen_checkpoint") != frozen
            or report.get("policy_source") != frozen["policy_job"] or report.get("checkpoint") != frozen["checkpoint"]
            or report.get("optimizer_updates") != 0 or report.get("stats_adaptation") is not False
            or (report.get("partition") == "validation" and report.get("geometry_id") in trained)):
        raise ValueError("Selection requires complete matched frozen validation, never test/training evidence")
    learned, zero, positive = (report.get("arms", {}).get(k, []) for k in ("ppo", "zero", "positive"))
    key = lambda r: (r["repeat"], r["world"], r["start_id"], r["target_foot"])
    zmap, pmap = {key(r): r for r in zero}, {key(r): r for r in positive}
    keys = {key(r) for r in learned}
    if (not learned or len(keys) != len(learned) or len(zmap) != len(zero) or len(pmap) != len(positive)
            or set(zmap) != keys or set(pmap) != keys):
        raise ValueError("Selection requires unique actual validation episodes")
    coverage, scored = {}, []
    for row in learned:
        z, p = zmap.get(key(row)), pmap.get(key(row))
        goal = p.get("goal_command")
        if (not isinstance(goal, list) or len(goal) != 3 or goal == [0., 1., 0.]
                or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in goal)
                or (task_goal == "redistribution" and goal[2] != 0.)
                or any(r.get("task_goal") != task_goal or r.get("geometry_id") != report["geometry_id"]
                    or r.get("frozen_policy_sha256") != frozen["state_sha256"] for r in (row, z, p))):
            raise ValueError("Selection requires task-bound nontrivial matched comparator attempts")
        valid = four_point_hold(z) and not task_success(z, task_goal) and task_success(row, task_goal)
        scored.append(row if valid else row | dict(success=False))
        coverage.setdefault(row["start_id"], set()).add(row["target_foot"])
    if any(feet != set(FEET) for feet in coverage.values()):
        raise ValueError("Validate both target feet for every evaluated start")
    measured = competence(scored, task_goal)
    if any(r["episodes"] < 10 or r["valid_" + task_goal + "_rate"] < .8 for r in measured.values()):
        raise ValueError("Selection requires >=10 actual episodes and >=.8 genuine nontrivial success for each foot")
    frozen.update(schema="stage2_policy_selection_v1", validation_job=producer["id"], task_goal=task_goal,
        active_actions=manifest["config"]["active_actions"], competence=measured,
        redistribution_gate=task_goal == "redistribution", unload_gate=task_goal == "unload",
        full_unload_demonstrated=task_goal == "unload", generalization_unmet=True,
        fixed_layout_only=report["partition"] == "train" or len(set(trained)) < 2,
        selection_scope="fixed_layout_" + task_goal if report["partition"] == "train" else "unseen_validation_" + task_goal,
        positive_control_competence=competence(positive, task_goal),
        validation_sha256=producer["details"]["files"]["evaluation.json"],
        validation_geometry_id=report["geometry_id"], training_ended=True,
        selection_source="Genuine task-specific two-foot validation; fixed-layout results are not layout generalization or climbing")
    _write(output / "selection.json", frozen)
    _write(Path(supervisor.directory) / "POLICY_SELECTED.json", frozen, readonly=True)
    return dict(complete=True, task_goal=task_goal, unload_gate=task_goal == "unload", policy_selected=frozen)


def video(c, budget, output, supervisor):
    """Small matched display export. Only recorded states enter kinematics/rendering."""
    from scripts import stage1_video as v
    producer = _producer(supervisor, c["trace_job"], ("gpu_eval",), ("evaluation.json", "traces.npz", "model.xml"))
    directory = Path(producer["output"])
    evaluation = _read(directory / "evaluation.json")
    xml, neq = v._model_xml(directory / "model.xml")
    report = dict(complete=True, status="COOPERATIVE_STOP", artifacts={}, commands=[], fps=30,
        task_goal=evaluation["task_goal"], full_unload_demonstrated=False,
        physics_steps_executed=0, actor_calls=0, optimizer_calls=0, forces_recomputed=False,
        native_closed_loop_claimed=False, source_job=producer["id"],
        source_sha256=producer["details"]["files"], frozen_checkpoint=evaluation["frozen_checkpoint"],
        scope="Recorded literal past states only; recorded contact labels, never display forces")
    renderers = []
    try:
        v._check(budget)
        with np.load(directory / "traces.npz", allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files if k.startswith("r00_")}
        world = c["candidate"]
        panels = []
        for arm in ("zero", "stage1", "positive", "ppo"):
            prefix = "r00_" + arm + "_"
            if prefix + "qpos" not in arrays:
                continue
            times, ids = arrays[prefix + "time_s"], arrays[prefix + "start_ids"]
            if not 0 <= world < len(ids) or not np.allclose(times, np.arange(len(times)) * INNER_DT):
                raise ValueError("Invalid recorded world/clock")
            selected = {k: arrays[prefix + k][:, world] for k in TRACE_FIELDS}
            selected["time_s"] = times
            for field, width in v.FIELDS.items():
                value = selected[field]
                if value.shape != (len(times), neq if width is None else width) or not np.isfinite(value).all():
                    raise ValueError("Invalid literal recorded display states")
            terminal = np.flatnonzero(selected["done"])
            last = int(terminal[0]) if len(terminal) else len(times) - 1
            if any(not np.all(selected[f][last:] == selected[f][last]) for f in v.FIELDS):
                raise ValueError("Recorded terminal worlds must already be frozen")
            row = next(r for r in evaluation["arms"][arm] if r["repeat"] == 0 and r["world"] == world)
            panels.append(dict(name=arm, title=arm.upper(), arrays=selected, last=last,
                qualified=arm != "stage1" and task_success(row, evaluation["task_goal"]), metrics=row,
                contact=arrays.get(prefix + "metric_target_contacts_endpoint")))
        if not {"zero", "positive", "ppo"} <= {p["name"] for p in panels}:
            raise ValueError("Video needs matched zero/positive/PPO recorded panels")
        if len({p["metrics"]["start_id"] for p in panels}) != 1:
            raise ValueError("Video panels are not matched starts")
        import mujoco
        from PIL import Image, ImageDraw
        for panel in panels:
            model = mujoco.MjModel.from_xml_string(xml)
            if (model.nq, model.nv, model.nu, model.neq) != (32, 31, 25, neq):
                raise ValueError("Saved XML dimensions do not match recorded states")
            model.vis.global_.offwidth = max(v.SIZE, model.vis.global_.offwidth)
            model.vis.global_.offheight = max(v.SIZE, model.vis.global_.offheight)
            renderer = mujoco.Renderer(model, height=v.SIZE, width=v.SIZE)
            renderers.append(renderer)
            panel.update(model=model, data=mujoco.MjData(model), renderer=renderer)
        encoder, probe = v._tools(budget, report)
        cursors = np.arange(300) / 30.
        for view in ("front", "side"):
            camera = v._camera(mujoco, panels, budget, view=view)
            for panel in panels:
                panel["indices"] = np.minimum(panel["last"], v._past_indices(panel["arrays"]["time_s"], cursors))
            def frames():
                cam, options = mujoco.MjvCamera(), mujoco.MjvOption()
                cam.lookat[:] = camera["lookat_world_m"]
                cam.distance, cam.azimuth, cam.elevation = camera["distance_m"], camera["azimuth_deg"], camera["elevation_deg"]
                options.sitegroup[:] = 0
                for frame, cursor in enumerate(cursors):
                    v._check(budget)
                    image = Image.new("RGB", (v.SIZE * len(panels), v.SIZE + v.HEADER), (16, 22, 30))
                    draw = ImageDraw.Draw(image)
                    for col, panel in enumerate(panels):
                        index = int(panel["indices"][frame])
                        v._copy_state(mujoco, panel, index)
                        panel["renderer"].update_scene(panel["data"], camera=cam, scene_option=options)
                        image.paste(Image.fromarray(panel["renderer"].render()), (col * v.SIZE, v.HEADER))
                        contacts = panel["contact"]
                        contact = "unmeasured" if contacts is None else str(int(contacts[index, world]))
                        frozen = " FROZEN" if index == panel["last"] and cursor > panel["arrays"]["time_s"][index] else ""
                        for line, text in enumerate((panel["title"] + frozen,
                                f"t={cursor:.2f} recorded={panel['arrays']['time_s'][index]:.2f}",
                                "recorded target contacts=" + contact + " (not display force)")):
                            draw.text((col * v.SIZE + 5, 3 + line * 19), text, fill=(230, 230, 230))
                    yield np.asarray(image)
            name = view + "-comparison.mp4"
            path, width = output / name, v.SIZE * len(panels)
            v._encode(path, frames(), width, encoder, budget, report)
            report["artifacts"][name] = v._probe(path, width, 300, probe, budget, report)
        report.update(status="EXPORTED", cameras=dict(front=315., side=0.), duration_s=10.,
            panels=[p["name"] for p in panels], contact_labels="Recorded metric transitions, not renderer-derived contacts")
    except v._Stopped as exc:
        report.update(reason=str(exc), artifacts={})
    finally:
        for renderer in reversed(renderers):
            renderer.close()
    _write(output / "video.json", report)
    return report


def run(c, budget, output, supervisor):
    operation = c.get("operation")
    if operation not in OPERATIONS or OPERATIONS[operation] != c.get("mode"):
        raise ValueError("Stage2 operation/mode mismatch")
    if c.get("action_scale", 1.) != 1. or c.get("reward_variant", "rest") != "rest" or c.get("variant", 0) != 0:
        raise ValueError("Only nominal actor scale, Stage2/rest reward and variant=0 are implemented")
    diagnostic = operation == "author" and c.get("trace_job") is not None and c.get("candidate") == 255
    if operation in ("author", "validate", "train", "evaluate") and not diagnostic:
        control_grid(c)  # Reject goals outside the actual ABI, never silently clip config.
    output = Path(output)
    if operation == "native":
        from scripts.stage2_native import run as native
        bank = load_bank(c, supervisor)
        _split_guard(c, bank, supervisor)
        return native(c, budget, output, supervisor, bank)
    return dict(author=author, export=export, validate=validate, train=train, evaluate=gpu_evaluation,
        select=select, video=video)[operation](c, budget, output, supervisor)
