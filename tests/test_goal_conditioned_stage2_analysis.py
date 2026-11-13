"""Synthetic accounts only; no application, generator, real ledger, or backend.

Run: PYTHONDONTWRITEBYTECODE=1 python -B tests/test_goal_conditioned_stage2_analysis.py
"""
import ast
import builtins
import contextlib
from copy import deepcopy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import stat
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORIGINAL_IMPORT = builtins.__import__


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] in {"numpy", "jax", "optax", "torch", "mujoco", "warp", "boulder_v1", "matplotlib"}:
        raise AssertionError("No numerical backend/application imports: " + name)
    if name.startswith("scripts.") and name != "scripts.summarize_goal_conditioned_stage2":
        raise AssertionError("No worker/supervisor imports: " + name)
    if name == "scripts" and set(fromlist) - {"summarize_goal_conditioned_stage2"}:
        raise AssertionError("No worker/supervisor imports: " + repr(fromlist))
    return ORIGINAL_IMPORT(name, globals, locals, fromlist, level)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    from scripts import summarize_goal_conditioned_stage2 as a


ZERO = dict.fromkeys(a.COUNTERS, 0)
GOAL, STATE, CONSTRAINT = "a" * 64, "b" * 64, "c" * 64
CONTRACT = dict(model_abi=dict(family=a.FAMILY), observation=dict(size=718),
    action=dict(id=a.ABI, size=26, interface="posture_rates", active_actions=3))
SOURCE = ("raise RuntimeError('archived Python must never execute')\n"
    "class LearnerState(NamedTuple):\n" + "".join("    " + key + ": int\n" for key in
    ("params", "opt_state", "key", "stats", *a.LEARNER_TAIL))).encode()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="ascii")


def npz_bytes(values, *, object_array=False):
    output, inventory = io.BytesIO(), {}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for i, (key, value) in enumerate(values.items()):
            name = f"leaf_{i:04d}"
            floating = key == "simulated_seconds"
            descr = "|O8" if object_array and i == 0 else "<f8" if floating else "<i8"
            header = repr(dict(descr=descr, fortran_order=False, shape=())).encode("ascii")
            header += b" " * ((-10-len(header)-1) % 64) + b"\n"
            raw = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
            raw += struct.pack("<d" if floating else "<q", value)
            archive.writestr(name + ".npy", raw)
            inventory[name] = dict(shape=[], dtype="object" if descr == "|O8" else "float64" if floating else "int64")
    return output.getvalue(), inventory


def actor_bytes():
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, shape in a.ACTOR_SHAPES.items():
            header = repr(dict(descr="<f4", fortran_order=False, shape=tuple(shape))).encode("ascii")
            header += b" " * ((-10-len(header)-1) % 64) + b"\n"
            count = 1
            for size in shape:
                count *= size
            body = struct.pack("<f", 2. if name == "actor_mean_bound" else 0.) * count
            archive.writestr(name + ".npy", b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + body)
    return output.getvalue()


def binding(goals=None):
    goals = goals or [GOAL]
    return dict(movement_goal_sha256=goals, geometry_id="anchor-geometry", physical_constraints_sha256=CONSTRAINT,
        observation_size=718, controller_abi=a.ABI,
        goal_requirements={g: dict(objective="unload", target_foot="LF", stable_window_s=.5) for g in goals})


def episode(world=0, start="source0", goal=GOAL, success=False, **changes):
    return dict(world=world, start_id=start, movement_goal_sha256=goal, target_foot="LEFT_FOOT",
        task_goal="unload", geometry_id="anchor-geometry", physical_valid=True, task_success=success,
        completed_horizon=True, failure=0 if success else 14, start_state_sha256=STATE,
        match_signature=dict(start_state_sha256=STATE, movement_goal_sha256=goal,
            layout_geometry_id="anchor-geometry", physical_constraints_sha256=CONSTRAINT),
        phases={a.PHASES[0]: dict(arm_peak_Nm=9., duration_s=2.)},
        quality_totals=dict(total_work_J=12., arm_peak_Nm=9., duration_s=10., final_stable_quality=None)) | changes


class FakeAccount:
    def __init__(self, root, pins=2):
        self.account = root / "account space &?#"
        self.account.mkdir()
        self.authorization = root / "authorization.json"
        historical = {}
        for index in range(pins):
            path = root / f"historical-{index}.sqlite3"
            path.write_bytes(b"not SQL, only hash these bytes " + str(index).encode())
            historical[str(path)] = a.sha256(path)
        self.rules = dict(authorization_id=a.AUTH_ID, quota_contract=a.QUOTA_CONTRACT,
            quota_version=2, aggregate_runtime_s=86400, old_account_sha256=historical)
        write_json(self.authorization, self.rules)
        self.ledger = self.account / "ledger.sqlite3"
        with sqlite3.connect(self.ledger) as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY,payload TEXT NOT NULL)")
            db.executemany("INSERT INTO metadata VALUES(?,?)", [("authorization_id", a.AUTH_ID),
                ("authorization_sha256", a.sha256(self.authorization))])
        self.jobs = {}

    def save(self, job):
        job["fingerprint"] = hashlib.sha256(json.dumps(dict(config=job["config"], sources=job["sources"]), sort_keys=True).encode()).hexdigest()
        self.jobs[job["id"]] = job
        with sqlite3.connect(self.ledger) as db:
            db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?)", (job["id"], json.dumps(job)))

    def metadata(self, key, value):
        with sqlite3.connect(self.ledger) as db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES(?,?)", (key, value))

    def seal(self, job, name, value):
        path = self.account / job["id"] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            write_json(path, value)
        job["details"]["files"][name] = a.sha256(path)
        self.save(job)

    def archive(self, job, entries=None, sources=None):
        entries = entries if entries is not None else [("src/boulder_v1/gpu_learning.py", SOURCE)]
        sources = sources if sources is not None else {name if isinstance(name, str) else name.filename:
            hashlib.sha256(raw).hexdigest() for name, raw in entries}
        job["sources"] = sources
        path = self.account / job["id"] / "source.zip"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, raw in entries:
                    archive.writestr(name, raw)
        job["details"]["files"]["source.zip"] = a.sha256(path)
        self.seal(job, "sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=sources, sha256=a.sha256(path)))

    def job(self, identity="job", mode="pose_opt", actual=None, state="succeeded", **config):
        directory = self.account / identity
        directory.mkdir()
        actual = ZERO.copy() if actual is None else actual
        job = dict(id=identity, output=str(directory), state=state, authorization_sha256=a.sha256(self.authorization),
            config=dict(mode=mode, operation="import", quota_contract=a.QUOTA_CONTRACT, quota_version=2) | config,
            actual_resources=actual, quota={key: max(100, actual[key]) for key in a.COUNTERS},
            charged_runtime_s=3., runtime_cap_s=7200., details=dict(files={}, actual_resources=actual))
        self.archive(job)
        self.seal(job, "result.json", dict(complete=True, actual_resources=actual))
        return job

    def checkpoint(self, job, name, values, *, object_array=False, contracts=None, curriculum=None, config=None):
        data, inventory = npz_bytes(values, object_array=object_array)
        self.seal(job, name + "/state.npz", data)
        self.seal(job, name + "/manifest.json", dict(schema="boulder_gpu_learner_v1", contracts=contracts or CONTRACT,
            arrays=inventory, state_sha256=hashlib.sha256(data).hexdigest(), config=config or dict(mode="scratch", active_actions=3),
            dynamics_state_saved=False, curriculum=curriculum or dict(teacher_free=True, stage=a.FAMILY, jobs=[job["id"]])))
        return dict(policy_job=job["id"], checkpoint=name, state_sha256=hashlib.sha256(data).hexdigest(),
            checkpoint_manifest_sha256=job["details"]["files"][name + "/manifest.json"])

    def training(self, identity="train", resume=None, dropped=0):
        actual = ZERO | dict(optimizer_updates=8+dropped, policy_decisions=128*(2+bool(dropped)))
        job = self.job(identity, "gpu_train", actual=actual, operation="train", updates=2, horizon=64, nworld=2)
        values = dict(step=8, accepted=5, rejected=3, rollouts=2, environment_transitions=256,
            simulated_seconds=51.2, bc_attempts=0, bc_accepted=0, bc_samples=0)
        if resume:
            old_job, old_ref, old_values = resume
            job["config"].update(checkpoint_job=old_job["id"], checkpoint=old_ref["checkpoint"])
            values = {key: value+old_values[key] for key, value in values.items()}
        reference = self.checkpoint(job, f"checkpoint-{values['rollouts']:010d}", values)
        rows = [dict(cycle=i, metrics=dict(optimizer_attempted=4, optimizer_accepted=3-i, optimizer_rejected=1+i,
            environment_transitions=128, mean_reward=.1*i), goal_phase_rows=[episode(success=False)]) for i in range(2)]
        self.seal(job, "metrics.jsonl", ("\n".join(json.dumps(r) for r in rows)+"\n").encode())
        result = dict(complete=True, contracts=CONTRACT, final_checkpoint=reference["checkpoint"], completed_updates=2,
            PPO_optimizer_attempts=8+dropped, RL_transitions=256+(128 if dropped else 0),
            retained_checkpoint_RL_transitions=256, BC_attempts=0, actual_resources=actual)
        self.seal(job, "result.json", result)
        return job, reference, values

    def hardstopped_training(self, *, ledger_hashes=False):
        source = self.training("source")
        job, reference, values = self.training("interrupted", resume=source)
        increment = dict(step=4, accepted=3, rejected=1, rollouts=1, environment_transitions=128,
            simulated_seconds=25.6, bc_attempts=0, bc_accepted=0, bc_samples=0)
        self.checkpoint(job, "checkpoint-0000000003", {key: source[2][key] + increment[key] for key in increment})
        self.seal(job, "preparation.json", dict(diagnostic_only=True))
        self.seal(job, "model.xml", b"<model>hash only, never load</model>")
        (self.account / job["id"] / "result.json").unlink()
        job["state"], job["hard_limit"] = "failed", True
        reason = "Stage1 watchdog: Stage1 stopped or launcher died"
        job["details"].update(hard_limit=True, reason=reason)
        job["details"]["files"].pop("result.json")
        if not ledger_hashes:
            job["details"]["files"] = {}
        job.pop("actual_resources")
        job["details"].pop("actual_resources")
        self.save(job)
        self.metadata("halt", reason)
        write_json(self.account / "STOP.json", dict(schema="stage1_stop_v1", job=job["id"], reason=reason))
        return source, (job, reference, values)

    def initialized_training(self, variant=2):
        source_contract = deepcopy(CONTRACT)
        source_contract["observation"]["id"] = "movement_preparation_observation_v1"
        source_contract["environment"] = dict(original_physical_limits=True,
            reward_spec=dict(id="movement_preparation_task_reward_v1", valid_support_per_s=1.,
                measured_force_progress_per_s=2., preparation_ready_per_s=1., attained_per_s=6., physical_failure_base=100.,
                physical_failure_remaining_per_s=50., task_miss=10., learning_reward_scale=.02,
                quality_costs="report_only_no_universal_penalties"),
            controller=dict(id=a.ABI, revision=1, action_interface="posture_rates", active_actions=3,
                actor_to_world="identity_hinge_rates_or_signed_world_primitive_no_foot_side_transform",
                command_frame="physical_world_no_supportward_requirement", archived_controller_detail="preserve_exactly"))
        target_contract = deepcopy(source_contract)
        for contract in ([target_contract] if variant == 2 else [source_contract, target_contract] if variant == 3 else []):
            contract["observation"]["id"] = "movement_preparation_canonical_lf_observation_v2"
            contract["action"]["id"] = a.CANONICAL_ABI
            contract["environment"]["controller"].update(id=a.CANONICAL_ABI, revision=2,
                canonical_input="LF", command_frame="canonical_LF_actor_to_physical_world_once",
                actor_to_world="LF_identity_RF_negate_channel_0_signed_world_X_channels_1_2_unchanged_3_26_ignored",
                source_observation_version="movement_preparation_observation_v1",
                observation_reflection=dict(source_observation_version="movement_preparation_observation_v1",
                    canonical_target="LF", physical_state_unchanged=True))
        if variant == 3:
            target_contract["environment"]["reward_spec"] = dict(id="movement_preparation_progress_reward_v2",
                valid_support_per_s=1., preparation_ready_per_s=1., attained_per_s=20., measured_force_potential_gain=30.,
                potential_discount_per_0_02s=.999, physical_failure_base=100., physical_failure_remaining_per_s=0.,
                task_miss=10., learning_reward_scale=.02, quality_costs="report_only_no_universal_penalties")
        actual = ZERO | dict(optimizer_updates=568, policy_decisions=290816)
        source_job = self.job("source", "gpu_train", actual=actual, operation="train", variant=0)
        source_values = dict(step=568, accepted=562, rejected=6, rollouts=142, environment_transitions=290816,
            simulated_seconds=5816.32, bc_attempts=0, bc_accepted=0, bc_samples=0)
        source_history = dict(teacher_free=True, stage=a.FAMILY, jobs=[source_job["id"]],
            trained_geometry_ids=["source-geometry"], qualification_history=[])
        source_ref = self.checkpoint(source_job, "checkpoint-0000000142", source_values,
            contracts=source_contract, curriculum=source_history)
        rows = [dict(cycle=i, metrics=dict(optimizer_attempted=4, optimizer_accepted=3 if i < 6 else 4,
            optimizer_rejected=1 if i < 6 else 0, environment_transitions=2048)) for i in range(142)]
        self.seal(source_job, "metrics.jsonl", ("\n".join(json.dumps(r) for r in rows)+"\n").encode())
        self.seal(source_job, "result.json", dict(contracts=source_contract, final_checkpoint=source_ref["checkpoint"],
            completed_updates=142, PPO_optimizer_attempts=568, RL_transitions=290816,
            retained_checkpoint_RL_transitions=290816, BC_attempts=0, teacher_targets=False, imitation=False, actual_resources=actual))
        actual = ZERO | dict(optimizer_updates=8, policy_decisions=256)
        config = dict(operation="train", variant=variant, checkpoint_job=source_job["id"], checkpoint=source_ref["checkpoint"])
        if variant in (2, 3):
            config["movement_frame"] = "canonical_LF_v2"
        if variant == 3:
            config["movement_reward"] = "progress_v2"
        job = self.job("initialized", "gpu_train", actual=actual, **config)
        record = dict(status="PARAMETER_INITIALIZATION_NOT_RESUME", qualified_resume=False,
            source=deepcopy(source_ref), source_checkpoint=str(self.account / source_job["id"] / source_ref["checkpoint"]),
            source_manifest_config=dict(mode="scratch", active_actions=3), source_curriculum_provenance=deepcopy(source_history),
            source_exposed_geometry_ids=["source-geometry"], copied=["hidden", "actor", "observation_stats"],
            reset=["critic", "log_std", "optimizer", "RNG", "all_training_and_BC_counters"], inherited_interactions=0,
            teacher_targets=False, trajectory_labels=False, actor_parameters_and_stats_exact=True,
            deterministic_actor_mean_preserved=True, deterministic_action_probe=dict(shape=[8, 718], bounds=[-1., 1.],
                observations_sha256="f"*64, exact_equal=True))
        if variant == 2:
            record.update(frame_from="physical_world", frame_to="canonical_LF_v2")
            record["deterministic_action_probe"]["frame"] = "LF_raw_full_718"
        elif variant == 3:
            record.update(reward_from="v1", reward_to="progress_v2",
                reward_spec_from=deepcopy(source_contract["environment"]["reward_spec"]),
                reward_spec_to=deepcopy(target_contract["environment"]["reward_spec"]))
            record["deterministic_action_probe"].update(frame="canonical_LF_v2", feet=["LF", "RF"])
        history = dict(teacher_free=True, stage=a.FAMILY, jobs=[job["id"]], trained_geometry_ids=["target-geometry"],
            qualification_history=[], parameter_initialization=record)
        values = dict(step=8, accepted=8, rejected=0, rollouts=2, environment_transitions=256,
            simulated_seconds=51.2, bc_attempts=0, bc_accepted=0, bc_samples=0)
        ref = self.checkpoint(job, "checkpoint-0000000002", values, contracts=target_contract, curriculum=history,
            config=dict(mode="scratch", active_actions=3, initial_std=.5))
        rows = [dict(cycle=i, metrics=dict(optimizer_attempted=4, optimizer_accepted=4,
            optimizer_rejected=0, environment_transitions=128)) for i in range(2)]
        self.seal(job, "metrics.jsonl", ("\n".join(json.dumps(r) for r in rows)+"\n").encode())
        self.seal(job, "result.json", dict(contracts=target_contract, final_checkpoint=ref["checkpoint"], completed_updates=2,
            PPO_optimizer_attempts=8, RL_transitions=256, retained_checkpoint_RL_transitions=256,
            BC_attempts=0, teacher_targets=False, imitation=False, actual_resources=actual))
        return (source_job, source_ref, source_values), (job, ref, values)

    def qualification(self, *, missing=False):
        goals = [GOAL, "d"*64]
        job = self.job("qualification", "gpu_validate", operation="validate")
        trials = {arm: dict(metrics=[episode(world=i*2+j, start=start, goal=goal, success=arm == "positive",
            physical_valid=not (start == "source1" and arm == "positive"))
            for i, start in enumerate(("source0", "source1")) for j, goal in enumerate(goals)], status=dict(horizon_executed=True))
            for arm in ("zero", "positive")}
        if missing:
            trials["positive"]["metrics"].pop()
        q = dict(binding=binding(goals), trials=trials, training_gate=False, physical_qualified=False,
            source_evidence=[dict(start_id=start, movement_goal_sha256=goal, qualified=False)
                for start in ("source0", "source1") for goal in goals])
        self.seal(job, "qualification.json", q)
        self.seal(job, "validated-bank.json", dict(starts=[dict(id=s) for s in ("source0", "source1")], goal_qualification=q))
        return job, q

    def evaluation(self, training):
        job = self.job("evaluation", "gpu_eval", operation="evaluate")
        arms = {arm: dict(metrics=[episode(world=i, start="source"+str(i), success=arm != "zero" and i == 0)
            for i in range(2)], status=dict(horizon_executed=True)) for arm in ("zero", "positive", "ppo")}
        comparisons = []
        for i in range(2):
            eligible = i == 0
            comparisons.append(dict(arms=["positive", "ppo"], world=i, eligible=eligible,
                match_signature=arms["ppo"]["metrics"][i]["match_signature"],
                metric_deltas_b_minus_a={} if eligible else None, pareto_relation="not_requested" if eligible else "ineligible"))
        self.seal(job, "evaluation.json", dict(arms=arms, contracts=CONTRACT, goal_binding=binding(),
            frozen_checkpoint=training[1], strategy_comparisons=comparisons, stats_adaptation=False, optimizer_updates=0,
            physical_policy_qualification=False, legacy_comparators=dict(available=False, fabricated_zero=False)))
        return job

    def export(self, training):
        job = self.job("export", operation="export")
        producer, reference, _ = training
        manifest = a.read_json(self.account / producer["id"] / reference["checkpoint"] / "manifest.json")
        self.seal(job, "portable-policy.npz", actor_bytes())
        metadata = dict(schema="movement_preparation_portable_actor_v1", controller_id=a.ABI,
            contracts=CONTRACT, config=manifest["config"], curriculum=manifest["curriculum"],
            frozen_checkpoint=reference, producer_result_sha256=producer["details"]["files"]["result.json"],
            portable_policy_sha256=job["details"]["files"]["portable-policy.npz"], arrays=a.ACTOR_SHAPES,
            normalization_abi="movement_preparation_observation_v1", observation_frame="physical_noncanonical_V2_suffix",
            active_actions=3, actor_mean_bound=2., deterministic=True, stats_adaptation=False,
            teacher_targets=False, imitation=False, BC_attempts=0, implementation_sources_sha256=job["sources"])
        self.seal(job, "portable-policy.json", metadata)
        return job

    def native(self, control, training=None, export=None, evaluation=None, full=False):
        intervals = 6250 if full else 17
        config = dict(operation="native", native_control=control)
        if training:
            config.update(checkpoint_job=training[0]["id"], checkpoint=training[1]["checkpoint"])
        job = self.job(control, "native_qual", actual=ZERO | dict(native_intervals=intervals, episodes=1), **config)
        native = dict(native_control=control, integrated_intervals=intervals, measured_intervals=intervals if full else intervals-1,
            task_intervals=5000 if full else 0, measured_task_intervals=5000 if full else 0,
            measurement_complete=full, completed_horizon=full, physical_valid=full, task_success=False,
            closed_loop_policy_inference=control == "closed_loop", inference_calls=1 if control == "closed_loop" else 0,
            quality_totals=dict(total_work_J=None))
        if export:
            native["policy_proof"] = dict(export_job=export["id"], frozen_checkpoint=training[1], observation_size=718,
                portable_files={name: export["details"]["files"][name] for name in ("portable-policy.json", "portable-policy.npz")})
        if evaluation:
            self.seal(evaluation, "traces.npz", b"opaque_trace_hash_only_not_executed")
            native["replay_proof"] = dict(source_evaluation=evaluation["id"], frozen_checkpoint=training[1],
                trace_sha256=evaluation["details"]["files"]["traces.npz"])
        self.seal(job, "qualification.json", native)
        return job


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fake = FakeAccount(self.root)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))

    def analyze(self):
        return a.analyze(self.fake.account, self.fake.authorization)

    def snapshot(self):
        return {str(path.relative_to(self.root)): (a.sha256(path), path.stat().st_mtime_ns, path.stat().st_size)
            for path in self.root.rglob("*") if path.is_file()}

    @contextlib.contextmanager
    def read_guard(self):
        original_open, original_io, original_os, connect = builtins.open, io.open, os.open, sqlite3.connect
        statements = []

        def file_open(original, file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+"):
                raise AssertionError("Analysis attempted file write: " + str(file))
            return original(file, mode, *args, **kwargs)

        def os_open(file, flags, *args, **kwargs):
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                raise AssertionError("Analysis attempted os.open write")
            return original_os(file, flags, *args, **kwargs)

        class Connection:
            def __init__(inner, db):
                inner.db = db

            def execute(inner, sql, *args):
                if not sql.startswith("SELECT "):
                    raise AssertionError("Non-SELECT SQL: " + sql)
                statements.append(sql)
                return inner.db.execute(sql, *args)

            def set_authorizer(inner, callback):
                inner.db.set_authorizer(callback)

            def close(inner):
                inner.db.close()

        def readonly_connect(database, **kwargs):
            self.assertEqual(database, self.fake.ledger.as_uri() + "?mode=ro&immutable=1")
            self.assertEqual(kwargs, dict(uri=True))
            return Connection(connect(database, **kwargs))

        with patch.object(builtins, "open", side_effect=lambda *args, **kwargs: file_open(original_open, *args, **kwargs)), \
                patch.object(io, "open", side_effect=lambda *args, **kwargs: file_open(original_io, *args, **kwargs)), \
                patch.object(os, "open", side_effect=os_open), patch.object(sqlite3, "connect", side_effect=readonly_connect), \
                patch.object(Path, "mkdir", side_effect=AssertionError("Analysis attempted mkdir")):
            yield statements

    def test_read_only_api_select_only_and_no_import_execution(self):
        training = self.fake.training()
        self.fake.evaluation(training)
        self.fake.qualification()
        before = self.snapshot()
        with self.read_guard() as statements:
            report = self.analyze()
        self.assertEqual(len(statements), 2)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(report["total_jobs"], 3)
        self.assertEqual(report["historical_pins_verified"], 2)
        self.assertEqual(report["source_archive_verification"]["members_verified"], 3)
        self.assertFalse(report["readiness"]["training_continue_authorized"])

    def test_stdlib_import_inventory(self):
        tree = ast.parse((ROOT / "scripts/summarize_goal_conditioned_stage2.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertTrue(all(alias.name.split(".")[0] in sys.stdlib_module_names for alias in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertIn(node.module.split(".")[0], sys.stdlib_module_names)

    def test_2043_historical_pins_are_all_byte_verified(self):
        other = self.root / "many"
        other.mkdir()
        fixture = FakeAccount(other, pins=2043)
        report = a.analyze(fixture.account, fixture.authorization)
        self.assertEqual(report["historical_pins_verified"], 2043)
        self.assertTrue(report["historical_pin_count_matches_2043"])
        Path(next(reversed(fixture.rules["old_account_sha256"]))).write_bytes(b"changed")
        with self.assertRaisesRegex(a.AuditError, "historical hash"):
            a.analyze(fixture.account, fixture.authorization)

    def test_nested_metrics_numeric_checkpoint_and_resume_not_double_counted(self):
        first = self.fake.training()
        self.fake.training("resume", resume=first)
        report = self.analyze()
        totals = report["training_totals"]
        for key, value in (("PPO_optimizer_attempts", 16), ("PPO_accepted", 10), ("PPO_rejected", 6), ("RL_transitions", 512), ("BC_attempts", 0)):
            self.assertEqual(totals[key]["total"], value)
        self.assertEqual(report["training"][1]["checkpoint_delta"]["step"], 8)
        self.assertEqual(len(report["training_curves"]), 4)
        self.assertEqual(report["evaluation_episodes"], [])

    def test_variant_two_canonical_initialization_uses_verified_zero_not_source_562_6(self):
        source, initialized = self.fake.initialized_training(variant=2)
        before = self.snapshot()
        with self.read_guard():
            report = self.analyze()
        self.assertEqual(before, self.snapshot())
        own = report["training"][1]
        self.assertEqual(own["checkpoint_delta"], initialized[2])
        self.assertEqual((own["PPO_accepted"], own["PPO_rejected"]), (8, 0))
        self.assertEqual(own["counter_baseline"], "verified_parameter_initialization_zero")
        self.assertIsNone(own["resume"])
        self.assertEqual(own["parameter_initialization"]["source"], source[1])
        for key, total in (("PPO_accepted", 570), ("PPO_rejected", 6), ("PPO_optimizer_attempts", 576),
                ("completed_updates", 144), ("RL_transitions", 291072), ("BC_attempts", 0)):
            self.assertEqual(report["training_totals"][key]["total"], total)

    def test_variant_one_same_contract_reset_profile_excludes_source_counters(self):
        self.fake.initialized_training(variant=1)
        report = self.analyze()
        self.assertEqual(report["training"][1]["checkpoint_delta"]["rejected"], 0)
        self.assertEqual(report["training_totals"]["PPO_optimizer_attempts"]["total"], 576)

    def test_canonical_reset_counters_can_be_read_from_npz_without_metrics(self):
        _, (job, _, _) = self.fake.initialized_training(variant=2)
        job["details"]["files"].pop("metrics.jsonl")
        self.fake.save(job)
        report = self.analyze()
        own = report["training"][1]
        self.assertIsNone(own["recorded_cycles"])
        self.assertEqual(own["checkpoint_delta"]["environment_transitions"], 256)
        self.assertEqual((own["PPO_accepted"], own["PPO_rejected"]), (8, 0))
        self.assertEqual(report["training_totals"]["PPO_accepted"]["total"], 570)

    def test_future_variant_three_reward_only_reset_uses_exact_sealed_canonical_controller(self):
        _, initialized = self.fake.initialized_training(variant=3)
        report = self.analyze()
        self.assertEqual(report["training"][1]["PPO_accepted"], 8)
        manifest = report["checkpoints"][1]["manifest"]
        self.assertEqual(manifest["contracts"]["environment"]["reward_spec"]["id"], "movement_preparation_progress_reward_v2")
        self.assertEqual(manifest["contracts"]["environment"]["controller"]["archived_controller_detail"], "preserve_exactly")
        job, ref, _ = initialized
        manifest["contracts"]["environment"]["controller"]["archived_controller_detail"] = "changed"
        self.fake.seal(job, ref["checkpoint"] + "/manifest.json", manifest)
        result = a.read_json(self.fake.account / job["id"] / "result.json")
        result["contracts"] = manifest["contracts"]
        self.fake.seal(job, "result.json", result)
        with self.assertRaisesRegex(a.AuditError, "exact canonical source and reward-only"):
            self.analyze()

    def test_future_variant_three_requires_explicit_bound_reward_provenance(self):
        _, (job, ref, _) = self.fake.initialized_training(variant=3)
        manifest = a.read_json(self.fake.account / job["id"] / ref["checkpoint"] / "manifest.json")
        for key, value in (("reward_from", "unknown"), ("reward_to", "unknown"),
                ("reward_spec_from", {}), ("reward_spec_to", {})):
            with self.subTest(key=key):
                bad = deepcopy(manifest)
                bad["curriculum"]["parameter_initialization"][key] = value
                self.fake.seal(job, ref["checkpoint"] + "/manifest.json", bad)
                with self.assertRaisesRegex(a.AuditError, "exact canonical source and reward-only"):
                    self.analyze()
        self.fake.seal(job, ref["checkpoint"] + "/manifest.json", manifest)
        job["config"].pop("movement_reward")
        self.fake.save(job)
        with self.assertRaisesRegex(a.AuditError, "exact canonical source and reward-only"):
            self.analyze()

    def test_variant_zero_after_initialization_is_resume_not_another_counter_reset(self):
        _, initialized = self.fake.initialized_training(variant=2)
        job, ref, values = self.fake.training("resume", resume=initialized)
        initial_manifest = a.read_json(self.fake.account / initialized[0]["id"] / initialized[1]["checkpoint"] / "manifest.json")
        history = deepcopy(initial_manifest["curriculum"])
        history["jobs"].append(job["id"])
        self.fake.checkpoint(job, ref["checkpoint"], values, contracts=initial_manifest["contracts"],
            curriculum=history, config=initial_manifest["config"])
        result = a.read_json(self.fake.account / job["id"] / "result.json")
        result["contracts"] = initial_manifest["contracts"]
        self.fake.seal(job, "result.json", result)
        report = self.analyze()
        own = report["training"][-1]
        self.assertEqual(own["counter_baseline"], "sealed_source_delta")
        self.assertIsNone(own["parameter_initialization"])
        self.assertEqual(own["resume"], initialized[1])
        self.assertEqual((own["PPO_accepted"], own["PPO_rejected"]), (5, 3))
        self.assertEqual(report["training_totals"]["PPO_optimizer_attempts"]["total"], 584)
        self.assertEqual(report["training_totals"]["PPO_accepted"]["total"], 575)

    def test_parameter_initialization_requires_complete_authenticated_reset_provenance(self):
        _, (job, ref, _) = self.fake.initialized_training()
        manifest = a.read_json(self.fake.account / job["id"] / ref["checkpoint"] / "manifest.json")
        changes = (
            ("source", dict(policy_job="source", checkpoint="checkpoint-0000000142", state_sha256="0"*64,
                checkpoint_manifest_sha256="0"*64)),
            ("status", "RESUME"), ("qualified_resume", True), ("inherited_interactions", 12),
            ("inherited_interactions", False), ("reset", ["critic", "optimizer"]), ("copied", ["actor"]),
            ("source_manifest_config", dict(mode="bc_initialized")), ("source_curriculum_provenance", {}),
            ("source_checkpoint", "/unbound/checkpoint"), ("source_exposed_geometry_ids", []),
            ("teacher_targets", True), ("trajectory_labels", True), ("actor_parameters_and_stats_exact", False),
            ("deterministic_actor_mean_preserved", False), ("frame_from", "canonical_LF_v2"))
        for key, value in changes:
            with self.subTest(key=key, value=value):
                bad = deepcopy(manifest)
                bad["curriculum"]["parameter_initialization"][key] = value
                self.fake.seal(job, ref["checkpoint"] + "/manifest.json", bad)
                with self.assertRaises(a.AuditError):
                    self.analyze()

    def test_negative_normal_resume_delta_is_still_rejected(self):
        first = self.fake.training()
        job, ref, values = self.fake.training("resume", resume=first)
        values.update(step=8, accepted=8, rejected=0)
        self.fake.checkpoint(job, ref["checkpoint"], values)
        with self.assertRaisesRegex(a.AuditError, "Invalid nonnegative checkpoint counter delta rejected"):
            self.analyze()

    def test_dropped_proposal_charges_not_fabricated_as_rejected(self):
        self.fake.training(dropped=4)
        report = self.analyze()
        self.assertEqual(report["training"][0]["unretained_optimizer_attempts"], 4)
        self.assertEqual(report["training_totals"]["PPO_rejected"]["total"], 3)
        self.assertEqual(report["training_totals"]["PPO_optimizer_attempts"]["total"], 12)
        self.assertEqual(report["training_totals"]["RL_transitions"]["total"], 384)

    def test_metric_fallback_when_archived_counter_layout_is_unknown(self):
        job, _, _ = self.fake.training()
        self.fake.archive(job, [("src/other.py", b"raise RuntimeError('never run')\n")])
        report = self.analyze()
        self.assertIsNone(report["checkpoints"][0]["counters"])
        self.assertEqual(report["training"][0]["PPO_accepted"], 5)

    def test_missing_metrics_and_checkpoint_do_not_become_zero(self):
        job = self.fake.job("incomplete", "gpu_train", state="failed", operation="train")
        report = self.analyze()
        self.assertIsNone(report["training"][0]["PPO_accepted"])
        self.assertIsNone(report["training_totals"]["PPO_accepted"]["total"])
        self.assertIsNone(report["training_totals"]["BC_attempts"]["total"])
        self.assertEqual(report["training_totals"]["BC_attempts"]["unknown_jobs"], [job["id"]])

    def test_qualification_cartesian_counts_positive_zero_and_missing_rows(self):
        self.fake.qualification(missing=True)
        report = self.analyze()
        self.assertEqual(len(report["qualifications"]), 4)
        self.assertEqual(sum(r["positive_count"] for r in report["qualifications"]), 3)
        self.assertEqual(sum(r["zero_count"] for r in report["qualifications"]), 4)
        missing = report["qualifications"][-1]
        self.assertEqual(missing["positive"]["episodes"], 0)
        self.assertIsNone(missing["positive"]["task_success_rate"])
        self.assertFalse(missing["matched_observed"])
        self.assertEqual(report["qualifications"][2]["positive"]["failed_rows"], 1)

    def test_evaluation_failed_denominators_quality_and_declared_comparisons(self):
        self.fake.evaluation(self.fake.training())
        report = self.analyze()
        ppo = [r for r in report["evaluation_summary"] if r["arm"] == "ppo"]
        self.assertEqual(sum(r["episodes"] for r in ppo), 2)
        self.assertEqual(sum(r["task_successes"] for r in ppo), 1)
        self.assertEqual(sum(r["failed_rows"] for r in ppo), 1)
        self.assertEqual(len(report["evaluation_episodes"]), 6)
        self.assertNotIn("stage1", {r["arm"] for r in report["evaluation_episodes"]})
        self.assertEqual(ppo[1]["quality"]["quality_totals"]["total_work_J"]["episode_mean"], 12.)
        self.assertIsNone(ppo[1]["quality"]["quality_totals"]["final_stable_quality"]["episode_mean"])
        comparisons = report["declared_strategy_comparisons"]
        self.assertEqual([c["eligible_observed"] for c in comparisons], [True, False])
        self.assertIsNone(comparisons[1]["declared"]["metric_deltas_b_minus_a"])

    def test_corrupt_sealed_result_fails_closed(self):
        job = self.fake.job()
        (self.fake.account / job["id"] / "result.json").write_bytes(b"{}")
        with self.assertRaisesRegex(a.AuditError, "Sealed artifact hash"):
            self.analyze()

    def test_bad_source_member_hash_even_with_updated_archive_seal(self):
        job = self.fake.job()
        self.fake.archive(job, [("src/frozen.py", b"changed")], {"src/frozen.py": "0"*64})
        with self.assertRaisesRegex(a.AuditError, "Source member hash"):
            self.analyze()

    def test_source_manifest_duplicate_extra_traversal_and_symlink_fail_closed(self):
        for index, kind in enumerate(("duplicate", "extra", "traversal", "symlink", "manifest")):
            with self.subTest(kind=kind):
                root = self.root / str(index)
                root.mkdir()
                fixture = FakeAccount(root)
                job = fixture.job()
                if kind == "duplicate":
                    fixture.archive(job, [("src/a.py", b"a"), ("src/a.py", b"a")])
                elif kind == "extra":
                    fixture.archive(job, [("src/a.py", b"a"), ("extra.py", b"b")], {"src/a.py": hashlib.sha256(b"a").hexdigest()})
                elif kind == "traversal":
                    fixture.archive(job, [("../escape.py", b"a")])
                elif kind == "symlink":
                    entry = zipfile.ZipInfo("src/link.py")
                    entry.create_system = 3
                    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                    fixture.archive(job, [(entry, b"/tmp/target")])
                else:
                    fixture.seal(job, "sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=job["sources"], sha256="0"*64))
                with self.assertRaises(a.AuditError):
                    a.analyze(fixture.account, fixture.authorization)

    def test_checkpoint_counter_and_state_pin_mismatches_fail_closed(self):
        job, reference, values = self.fake.training()
        values["accepted"] += 1
        self.fake.checkpoint(job, reference["checkpoint"], values)
        with self.assertRaisesRegex(a.AuditError, "accepted/rejected"):
            self.analyze()
        values["accepted"] -= 1
        self.fake.checkpoint(job, reference["checkpoint"], values)
        manifest = a.read_json(self.fake.account / job["id"] / reference["checkpoint"] / "manifest.json")
        manifest["state_sha256"] = "0"*64
        self.fake.seal(job, reference["checkpoint"] + "/manifest.json", manifest)
        with self.assertRaisesRegex(a.AuditError, "manifest/state"):
            self.analyze()

    def test_object_npz_refused_without_unpickling(self):
        job, reference, values = self.fake.training()
        self.fake.checkpoint(job, reference["checkpoint"], values, object_array=True)
        with self.assertRaisesRegex(a.AuditError, "object"):
            self.analyze()

    def test_actual_bc_nonzero_and_legacy_abi_refused(self):
        job, reference, values = self.fake.training()
        values["bc_attempts"] = 1
        self.fake.checkpoint(job, reference["checkpoint"], values)
        with self.assertRaisesRegex(a.AuditError, "BC counters"):
            self.analyze()
        values["bc_attempts"] = 0
        self.fake.checkpoint(job, reference["checkpoint"], values)
        path = self.fake.account / job["id"] / reference["checkpoint"] / "manifest.json"
        manifest = a.read_json(path)
        manifest["contracts"]["observation"]["size"] = 671
        self.fake.seal(job, reference["checkpoint"] + "/manifest.json", manifest)
        with self.assertRaisesRegex(a.AuditError, "movement718"):
            self.analyze()

    def test_six_actual_counters_charges_open_halt_and_closed(self):
        actual = ZERO | dict(policy_decisions=20, optimizer_updates=2)
        self.fake.job("sealed", actual=actual)
        self.fake.job("open", state="running")
        self.fake.job("uncertain", state="uncertain")
        self.fake.metadata("halt", "resource safety halt")
        write_json(self.fake.account / "STOP.json", dict(schema="stage1_stop_v1", reason="resource safety halt"))
        self.fake.metadata("closed", "closed at user request")
        write_json(self.fake.account / "CLOSED.json", dict(schema="stage1_closed_v1", reason="closed at user request"))
        report = self.analyze()
        accounting = report["accounting"]
        self.assertEqual(set(accounting["counters"]), set(a.COUNTERS))
        self.assertEqual(accounting["charged_runtime_s"], 9.)
        self.assertEqual(accounting["open_reserved_runtime_s"], 7200.)
        self.assertEqual(accounting["counters"]["policy_decisions"]["actual_known"], 20)
        self.assertEqual(accounting["counters"]["policy_decisions"]["unknown_jobs"], ["open"])
        self.assertEqual(accounting["halt_reason"], "resource safety halt")
        self.assertTrue(accounting["closed"])

    def test_hard_limit_result_not_trusted_as_zero_usage(self):
        job = self.fake.job(state="failed")
        job["details"]["hard_limit"] = True
        self.fake.save(job)
        report = self.analyze()
        self.assertEqual(report["accounting"]["counters"]["native_intervals"]["unknown_jobs"], [job["id"]])
        self.assertFalse(report["jobs"][0]["result_trusted"])

    def test_hardstop_observations_are_read_only_lower_bounds_not_official_totals(self):
        source, (job, reference, values) = self.fake.hardstopped_training()
        before = self.snapshot()
        with self.read_guard() as statements:
            report = self.analyze()
            a.verify_preservation(report)
        self.assertEqual(statements, ["SELECT key,value FROM metadata", "SELECT id,payload FROM jobs ORDER BY rowid"])
        self.assertEqual(before, self.snapshot())
        own = report["unsealed_training_observations"][0]
        self.assertEqual((own["job"], own["job_state"], own["source_job_state"]), (job["id"], "failed", "succeeded"))
        self.assertIn("NOT_finalized", own["scope"])
        self.assertIn("not_resumable", own["authority"])
        self.assertFalse(own["producer_qualified"] or own["qualified_resume"] or own["final_receipt_trusted"])
        self.assertEqual(report["unsealed_training_missing_final_receipt_count"], 1)
        self.assertEqual(own["source_checkpoint"]["reference"], source[1])
        self.assertEqual(own["source_checkpoint"]["counters"], source[2])
        self.assertEqual(len(own["snapshots"]), 2)
        latest = own["snapshots"][-1]
        self.assertEqual(latest["counters"], values)
        self.assertEqual(latest["checkpoint"], reference["checkpoint"])
        self.assertEqual(latest["source_prefix_delta"]["step"], 8)
        self.assertEqual(latest["source_prefix_delta"]["environment_transitions"], 256)
        self.assertTrue(all(latest["log_prefix_counter_matches"].values()))
        self.assertEqual(own["metrics"]["complete_cycles"], 2)
        for name in ("metrics.jsonl", "preparation.json", "model.xml", reference["checkpoint"] + "/manifest.json",
                reference["checkpoint"] + "/state.npz"):
            path = str(self.fake.account / job["id"] / name)
            self.assertEqual(own["files"][path]["sha256"], report["preservation_sha256"][path])
        for key in report["training_totals"]:
            self.assertEqual(report["training_totals"][key]["unknown_jobs"], [job["id"]])
            self.assertIsNone(report["training_totals"][key]["total"])
        self.assertEqual(report["training_totals"]["PPO_optimizer_attempts"]["actual_known"], 8)
        self.assertEqual(report["training_totals"]["PPO_accepted"]["actual_known"], 5)
        self.assertEqual(report["training_totals"]["PPO_rejected"]["actual_known"], 3)
        self.assertEqual(report["training_totals"]["RL_transitions"]["actual_known"], 256)
        self.assertEqual(len(report["training"]), 2)
        self.assertIsNone(report["training"][-1]["checkpoint_delta"])
        self.assertIsNone(report["jobs"][-1]["actual_resources_verified"])
        self.assertEqual({row["job"] for row in report["training_curves"]}, {source[0]["id"]})
        self.assertEqual({row["job"] for row in report["checkpoints"]}, {source[0]["id"]})
        self.assertEqual(report["accounting"]["open_jobs"], [])
        self.assertFalse(report["source_archive_verification"]["archives"][-1]["final_sealed"])
        for key in a.COUNTERS:
            self.assertEqual(report["accounting"]["counters"][key]["unknown_jobs"], [job["id"]])

    def test_hardstop_partial_jsonl_tail_is_hashed_unknown_not_counted(self):
        _, (job, _, _) = self.fake.hardstopped_training()
        path = self.fake.account / job["id"] / "metrics.jsonl"
        prefix = path.read_bytes()
        tail = b'{"cycle":2,"metrics":\xff'
        path.write_bytes(prefix + tail)
        before = self.snapshot()
        with self.read_guard():
            report = self.analyze()
        self.assertEqual(before, self.snapshot())
        metric = report["unsealed_training_observations"][0]["metrics"]
        self.assertEqual((metric["line_count"], metric["complete_lines"], metric["complete_cycles"]), (3, 2, 2))
        self.assertEqual(metric["complete_valid_prefix_bytes"], len(prefix))
        self.assertEqual(metric["complete_valid_prefix_sha256"], hashlib.sha256(prefix).hexdigest())
        self.assertEqual(metric["sha256"], hashlib.sha256(prefix + tail).hexdigest())
        self.assertEqual(metric["truncated_tail_bytes"], len(tail))
        self.assertEqual(metric["truncated_tail_sha256"], hashlib.sha256(tail).hexdigest())
        self.assertEqual(metric["counter_totals"]["optimizer_attempted"], 8)
        self.assertTrue(metric["finalized_work_unknown"])
        self.assertEqual(report["training_totals"]["completed_updates"]["unknown_jobs"], [job["id"]])
        path.write_bytes(prefix.rstrip(b"\n"))
        metric = self.analyze()["unsealed_training_observations"][0]["metrics"]
        self.assertEqual(metric["complete_cycles"], 1)
        self.assertGreater(metric["truncated_tail_bytes"], 0)
        path.write_bytes(tail)
        metric = self.analyze()["unsealed_training_observations"][0]["metrics"]
        self.assertEqual(metric["complete_cycles"], 0)
        self.assertTrue(all(value is None for value in metric["counter_totals"].values()))

    def test_hardstop_malformed_complete_jsonl_and_counter_prefix_fail_closed(self):
        _, (job, _, _) = self.fake.hardstopped_training()
        path = self.fake.account / job["id"] / "metrics.jsonl"
        original = path.read_bytes()
        for data in (original + b'{"cycle":2\n', original.replace(b'"cycle": 1', b'"cycle": 7'),
                original.replace(b'"optimizer_attempted": 4', b'"optimizer_attempted": true'),
                original.replace(b'"environment_transitions": 128', b'"environment_transitions": 129')):
            with self.subTest(data=data[:80]):
                path.write_bytes(data)
                with self.assertRaises((a.AuditError, ValueError)):
                    self.analyze()

    def test_hardstop_same_byte_mtime_tamper_and_added_file_block_publication(self):
        _, (job, _, _) = self.fake.hardstopped_training()
        report = self.analyze()
        path = self.fake.account / job["id"] / "preparation.json"
        old = path.stat()
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 1000000))
        self.assertEqual(a.sha256(path), report["preservation_sha256"][str(path)])
        output = self.fake.account / "analysis-stale-unsealed"
        with self.assertRaisesRegex(a.AuditError, "snapshot changed"):
            a.write_analysis(report, output)
        self.assertFalse(output.exists())
        report = self.analyze()
        (self.fake.account / job["id"] / "checkpoint-0000000004" / "extra.json").write_bytes(b"{}")
        with self.assertRaisesRegex(a.AuditError, "inventory changed"):
            a.verify_preservation(report)

    def test_hardstop_mtime_change_during_numeric_header_read_fails_closed(self):
        _, (job, _, _) = self.fake.hardstopped_training()
        original = a.numeric_npz

        def tamper(path, inventory):
            values = original(path, inventory)
            if path.parent.parent.name == job["id"]:
                old = path.stat()
                os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 1000000))
            return values

        with patch.object(a, "numeric_npz", side_effect=tamper), self.assertRaisesRegex(a.AuditError, "snapshot changed"):
            self.analyze()

    def test_hardstop_unsealed_npz_objects_hash_contract_bc_and_dtype_fail_closed(self):
        _, (job, ref, values) = self.fake.hardstopped_training()
        path = self.fake.account / job["id"] / ref["checkpoint"] / "manifest.json"
        for kind in ("object", "hash", "contracts", "config", "BC", "dtype", "negative_delta"):
            with self.subTest(kind=kind):
                counters = values | ({"bc_attempts": 1} if kind == "BC" else {})
                if kind == "negative_delta":
                    counters.update(step=8, accepted=8, rejected=0)
                self.fake.checkpoint(job, ref["checkpoint"], counters, object_array=kind == "object")
                manifest = a.read_json(path)
                if kind == "hash":
                    manifest["state_sha256"] = "0" * 64
                elif kind == "contracts":
                    manifest["contracts"]["observation"]["size"] = 671
                elif kind == "config":
                    manifest["config"]["mode"] = "bc_initialized"
                elif kind == "dtype":
                    manifest["arrays"]["leaf_0000"]["dtype"] = "float64"
                write_json(path, manifest)
                job["details"]["files"] = {}
                self.fake.save(job)
                with self.assertRaises(a.AuditError):
                    self.analyze()
        self.fake.checkpoint(job, ref["checkpoint"], values)
        job["details"]["files"] = {}
        self.fake.save(job)
        self.assertEqual(len(self.analyze()["unsealed_training_observations"][0]["snapshots"]), 2)

    def test_hardstop_ledger_hash_mismatch_still_fails_before_observation(self):
        _, (job, _, _) = self.fake.hardstopped_training(ledger_hashes=True)
        path = self.fake.account / job["id"] / "model.xml"
        path.write_bytes(b"changed current bytes cannot override the ledger digest")
        with patch.object(a, "unsealed_training_observation", side_effect=AssertionError("ledger checks must run first")):
            with self.assertRaisesRegex(a.AuditError, "Sealed artifact hash mismatch"):
                self.analyze()

    def test_hardstop_symlink_hardlink_missing_state_and_bounded_reads_fail_closed(self):
        _, (job, _, _) = self.fake.hardstopped_training()
        directory = self.fake.account / job["id"]
        path = directory / "model.xml"
        original = path.read_bytes()
        target = self.root / "model-copy.xml"
        target.write_bytes(original)
        path.unlink()
        path.symlink_to(target)
        with self.assertRaisesRegex(a.AuditError, "Aliased"):
            self.analyze()
        path.unlink()
        os.link(target, path)
        with self.assertRaisesRegex(a.AuditError, "Nonregular/linked"):
            self.analyze()
        path.unlink()
        path.write_bytes(original)
        with self.read_guard(), self.assertRaisesRegex(a.AuditError, "byte bound"):
            a.snapshot_file(path, limit=1)
        (directory / "checkpoint-0000000004" / "state.npz").unlink()
        with self.assertRaisesRegex(a.AuditError, "Incomplete unsealed"):
            self.analyze()

    def test_hardstop_unknown_archived_learner_fields_never_infer_counter_positions(self):
        _, (job, _, _) = self.fake.hardstopped_training()
        self.fake.archive(job, [("src/boulder_v1/gpu_learning.py", SOURCE.replace(b"step: int", b"unknown_step: int"))])
        report = self.analyze()
        for snapshot in report["unsealed_training_observations"][0]["snapshots"]:
            self.assertIsNone(snapshot["counters"])
            self.assertIsNone(snapshot["source_prefix_delta"])
        self.assertIsNone(report["training_totals"]["PPO_accepted"]["total"])

    def test_hardstop_result_bytes_and_source_cannot_be_promoted_to_authority(self):
        source, (job, _, _) = self.fake.hardstopped_training()
        self.fake.seal(job, "result.json", dict(completed_updates=999, PPO_optimizer_attempts=999, RL_transitions=999))
        report = self.analyze()
        own = report["unsealed_training_observations"][0]
        self.assertEqual(own["final_receipt_status"], "untrusted_current_bytes_only")
        self.assertFalse(own["final_receipt_trusted"])
        self.assertIsNone(report["training"][-1]["PPO_optimizer_attempts"])
        source[0].update(state="failed", hard_limit=True)
        self.fake.save(source[0])
        with self.assertRaisesRegex(a.AuditError, "sealed succeeded training producer"):
            self.analyze()

    def test_open_job_partial_training_result_is_not_final_evidence(self):
        job, _, _ = self.fake.training()
        job["state"] = "running"
        self.fake.save(job)
        report = self.analyze()
        self.assertFalse(report["jobs"][0]["result_trusted"])
        self.assertEqual(report["training_curves"], [])
        self.assertEqual(report["unsealed_training_observations"], [])
        self.assertIsNone(report["training"][0]["PPO_accepted"])
        self.assertEqual(report["accounting"]["open_jobs"], [job["id"]])

    def test_counter_conflicts_sidecars_and_aliased_artifacts_refused(self):
        job = self.fake.job()
        job["actual_resources"] = ZERO | dict(teacher=1)
        self.fake.save(job)
        with self.assertRaisesRegex(a.AuditError, "Conflicting actual"):
            self.analyze()
        job["actual_resources"] = ZERO.copy()
        self.fake.save(job)
        sidecar = Path(str(self.fake.ledger) + "-wal")
        sidecar.write_bytes(b"")
        with self.assertRaisesRegex(a.AuditError, "sidecar"):
            self.analyze()
        sidecar.unlink()
        result = self.fake.account / job["id"] / "result.json"
        target = self.root / "result-copy.json"
        result.rename(target)
        result.symlink_to(target)
        with self.assertRaisesRegex(a.AuditError, "Aliased"):
            self.analyze()

    def test_native_positive_zero_replay_not_closed_loop_and_partial_not_full(self):
        training = self.fake.training()
        evaluation = self.fake.evaluation(training)
        export = self.fake.export(training)
        for control in ("zero", "positive"):
            self.fake.native(control)
        self.fake.native("gpu_command_replay", training, evaluation=evaluation)
        self.fake.native("closed_loop", training, export=export)
        report = self.analyze()
        rows = report["native_qualifications"]
        self.assertEqual(sum(r["integrated_intervals"] for r in rows), 68)
        self.assertEqual([r["closed_loop_policy_inference"] for r in rows], [False, False, False, True])
        self.assertFalse(any(r["full_window_observed"] for r in rows))
        self.assertTrue(all(r["quality_totals"]["total_work_J"] is None for r in rows))

    def test_native_full_window_requires_actual_integration_and_measurements(self):
        job = self.fake.native("positive", full=True)
        self.assertTrue(self.analyze()["native_qualifications"][0]["full_window_observed"])
        q = a.read_json(self.fake.account / job["id"] / "qualification.json")
        q["measured_task_intervals"] = 4999
        self.fake.seal(job, "qualification.json", q)
        self.assertFalse(self.analyze()["native_qualifications"][0]["full_window_observed"])

    def test_actor_metadata_state_pin_and_native_proof_fail_closed(self):
        training = self.fake.training()
        export = self.fake.export(training)
        native = self.fake.native("closed_loop", training, export=export)
        report = self.analyze()
        self.assertEqual(report["portable_exports"][0]["metadata"]["contracts"]["observation"]["size"], 718)
        self.assertTrue(report["native_qualifications"][0]["closed_loop_policy_inference"])
        q = a.read_json(self.fake.account / native["id"] / "qualification.json")
        q["policy_proof"]["frozen_checkpoint"]["state_sha256"] = "0"*64
        self.fake.seal(native, "qualification.json", q)
        with self.assertRaisesRegex(a.AuditError, "Native actor/export/checkpoint"):
            self.analyze()
        q["policy_proof"]["frozen_checkpoint"] = training[1]
        self.fake.seal(native, "qualification.json", q)
        metadata = a.read_json(self.fake.account / export["id"] / "portable-policy.json")
        metadata["frozen_checkpoint"]["state_sha256"] = "0"*64
        self.fake.seal(export, "portable-policy.json", metadata)
        with self.assertRaisesRegex(a.AuditError, "manifest/state"):
            self.analyze()

    def test_unknown_success_fields_and_quality_are_not_zero_fabricated(self):
        training = self.fake.training()
        job = self.fake.evaluation(training)
        evaluation = a.read_json(self.fake.account / job["id"] / "evaluation.json")
        evaluation["strategy_comparisons"] = []
        row = evaluation["arms"]["ppo"]["metrics"][0]
        row.pop("physical_valid")
        row.pop("task_success")
        row["quality_totals"]["total_work_J"] = None
        self.fake.seal(job, "evaluation.json", evaluation)
        report = self.analyze()
        own = next(r for r in report["evaluation_summary"] if r["arm"] == "ppo" and r["start_id"] == "source0")
        self.assertEqual(own["task_unknown"], 1)
        self.assertEqual(own["physical_unknown"], 1)
        self.assertIsNone(own["task_success_rate"])
        self.assertIsNone(own["quality"]["quality_totals"]["total_work_J"]["episode_mean"])
        self.assertEqual(own["quality"]["quality_totals"]["total_work_J"]["unknown_rows"], 1)

    def test_exclusive_publication_and_cli_without_output_is_read_only(self):
        self.fake.training()
        before = self.snapshot()
        with self.read_guard(), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(a.main(["--account", str(self.fake.account), "--authorization", str(self.fake.authorization)]), 0)
        self.assertEqual(before, self.snapshot())
        report = self.analyze()
        for bad in (self.root / "analysis-outside", self.fake.account / "report", self.fake.account / "sub" / "analysis-nested"):
            with self.assertRaises(a.AuditError):
                a.write_analysis(report, bad)
        output = a.write_analysis(report, self.fake.account / "analysis-test")
        self.assertEqual(a.read_json(output / "report.json")["ledger_sha256"], report["ledger_sha256"])
        with (output / "training.csv").open(newline="") as stream:
            self.assertEqual(next(csv.DictReader(stream))["PPO_accepted"], "5")
        self.assertIn("<svg", (output / "learning-curve.svg").read_text())
        for name in before:
            self.assertEqual(self.snapshot()[name], before[name])
        with self.assertRaises(a.AuditError):
            a.write_analysis(report, output)

    def test_stale_report_cannot_publish_after_stop_or_seal_changes(self):
        self.fake.job()
        report = self.analyze()
        write_json(self.fake.account / "STOP.json", dict(reason="new hard stop"))
        output = self.fake.account / "analysis-stale"
        with self.assertRaisesRegex(a.AuditError, "lifecycle changed"):
            a.write_analysis(report, output)
        self.assertFalse(output.exists())

    def test_halt_and_closure_cannot_silently_conflict_or_disappear(self):
        self.fake.metadata("halt", "hard stop")
        with self.assertRaisesRegex(a.AuditError, "missing preserved STOP"):
            self.analyze()
        write_json(self.fake.account / "STOP.json", dict(schema="stage1_stop_v1", reason="different reason"))
        with self.assertRaisesRegex(a.AuditError, "halt mismatch"):
            self.analyze()
        write_json(self.fake.account / "STOP.json", dict(schema="stage1_stop_v1", reason="hard stop"))
        self.fake.metadata("closed", "voluntary closure")
        with self.assertRaisesRegex(a.AuditError, "missing preserved CLOSED"):
            self.analyze()

    def test_svg_keeps_missing_reward_gaps_and_escapes_job_names(self):
        svg = a.learning_svg([dict(job='a<"', metrics=dict(mean_reward=value)) for value in (1., None, 2.)])
        self.assertEqual(svg.count("<polyline"), 2)
        self.assertIn("a&lt;&quot;", svg)

    def test_bad_report_or_changed_sealed_result_cannot_publish(self):
        job = self.fake.job()
        report = self.analyze()
        report["invalid"] = float("nan")
        output = self.fake.account / "analysis-invalid"
        with self.assertRaises(ValueError):
            a.write_analysis(report, output)
        self.assertFalse(output.exists())
        report.pop("invalid")
        (self.fake.account / job["id"] / "result.json").write_bytes(b"{}")
        with self.assertRaisesRegex(a.AuditError, "hash mismatch"):
            a.write_analysis(report, output)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
