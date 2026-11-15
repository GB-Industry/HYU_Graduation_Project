"""Fake CPU owners/files only; no historical accounts, engines, GPU or render.

Run: .venv/bin/python -B tests/test_contact_task_legacy.py
"""
import builtins
from collections import namedtuple
from copy import deepcopy
from dataclasses import make_dataclass
import importlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMPORT = builtins.__import__


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    forbidden = ("mujoco", "jax", "warp", "torch", "boulder_v1", "optax", "OpenGL")
    if name.split(".")[0] in forbidden or "campaign" in name or "Supervisor" in (fromlist or ()):
        raise AssertionError("No backend/account imports: "+name)
    return IMPORT(name, globals, locals, fromlist, level)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    from scripts import contact_task_legacy as w
    from scripts.contact_task_worker import AUTHORITIES


def leaves(value):
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in leaves(item)]
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in leaves(item)]
    return [value]


Data = namedtuple("Data", "qpos qvel ctrl eq_active")
Stance = namedtuple("Stance", "start_index metrics")
State = namedtuple("State", "data stance done failure operational_abort ticks obs")
Learner = namedtuple("Learner", "params stats bc_attempts bc_accepted bc_samples")
Config = make_dataclass("Config", [(k, type(v)) for k, v in w._rest_profile().items()])
ZERO = dict(episodes=0, evaluation=0, teacher=0, native_intervals=0, optimizer_updates=0, policy_decisions=0)


class FakeEnv:
    """Synthetic counters/outcomes, not a physical simulation or task witness."""
    early_failure = False
    abort = False

    def __init__(self, nworld, bank, manifest, **kwargs):
        self.nworld, self.bank, self.starts = nworld, bank, bank["starts"]
        self.fixture, self.holds = bank["fixture"], range(4)
        self.horizon_s, self.decision_dt, self.dt = 10., .02, .002
        self.observation_size, self.active_actions = 459, 2
        self.controller_spec = bank["controller"]
        self.contracts = deepcopy(manifest["contracts"]["environment"])
        self.contracts["GPU_source_preparation_intervals"] = nworld*1250
        self.identity = dict(manifest["contracts"]["model_abi"], profile=bank["physical_parameters"],
            gpu_option_overrides=self.contracts["gpu_option_overrides"])
        self.prep_valid = np.ones(6, bool)
        self.prep_report = [dict(id=s["id"], prep_valid=True) for s in self.starts]
        self.calls = 0
        self.initial_calls = 0

    def validate_preparation(self):
        if not np.all(self.prep_valid):
            raise ValueError("Fake rejected source")

    def _make_state(self, indices, keys, episodes, prepared):
        self.initial_calls += 1
        assert prepared is True
        q = np.zeros((self.nworld, 32))
        q[:, 3] = 1.
        q[:, 2] = .8+indices*.02
        return State(Data(q, np.zeros((self.nworld, 31)), np.zeros((self.nworld, 25)),
                np.zeros((self.nworld, 4), bool)), Stance(indices,
                dict(controlled=np.zeros(self.nworld, bool), absent_measure=np.full(self.nworld, np.nan))),
            np.zeros(self.nworld, bool), np.zeros(self.nworld, int), np.zeros(self.nworld, bool),
            np.zeros(self.nworld, int), np.zeros((self.nworld, 459)))

    def step(self, state, action):
        self.calls += 1
        assert action.shape == (self.nworld, 26)
        ticks = state.ticks+10
        q = state.data.qpos.copy()
        q[:, 0] += action[:, 0]*.001
        metrics = dict(state.stance.metrics, controlled=state.stance.metrics["controlled"] | np.any(action != 0, axis=1))
        done, failure = ticks >= 5000, np.zeros(self.nworld, int)
        if self.early_failure:
            done[0], failure[0] = ticks[0] >= 30, 13 if ticks[0] >= 30 else 0
        return state._replace(data=state.data._replace(qpos=q), ticks=ticks,
            stance=state.stance._replace(metrics=metrics), done=done, failure=failure,
            operational_abort=np.full(self.nworld, self.abort))

    def _select(self, mask, original, replacement):
        def select(a, b):
            if isinstance(a, dict):
                return {key: select(value, b[key]) for key, value in a.items()}
            if isinstance(a, tuple):
                return type(a)(*(select(x, y) for x, y in zip(a, b)))
            return np.where(mask.reshape((self.nworld,)+(1,)*(a.ndim-1)), b, a)
        return select(original, replacement)

    def metric_summary(self, state):
        return [dict(start_id=self.starts[int(state.stance.start_index[i])]["id"],
            failure=int(state.failure[i]), done=bool(state.done[i]), operational_abort=bool(state.operational_abort[i]),
            duration_s=float(state.ticks[i]*.002), actual_duration_s=float(state.ticks[i]*.002),
            completed_horizon=bool(state.ticks[i] == 5000), valid_contact_s=float(state.ticks[i]*.002),
            stable_s=float(state.ticks[i]*.002), readiness_s=.5, goal_region=bool(state.stance.metrics["controlled"][i]),
            upper_motor_normalized_torque_squared_time_mean=.05 if state.stance.metrics["controlled"][i] else .1)
            for i in range(self.nworld)]


class LegacyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No SQL")))
        self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("No subprocess")))
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.enterContext(patch.object(w, "ROOT", self.root))
        self.output = self.root/"fresh"/("f"*32)
        self.output.mkdir(parents=True)
        self.c = dict(operation="legacy_probe", mode="gpu_validate", task_list=None, updates=0, decisions=500,
            nworld=6, seed=0, fixture="symmetric_slope15", horizon_s=12., bank_job=w.REST_BANK,
            checkpoint_job=w.REST_POLICY, checkpoint=w.REST_CHECKPOINT,
            quota_contract="task_driven_support_quota_v1", quota_version=1)
        self.rules = dict(authorization_id=w.AUTH_ID, worker_module="scripts.contact_task_worker", old_account_sha256={})
        self.supervisor = S(authorization_id=w.AUTH_ID, worker_module="scripts.contact_task_worker",
            rules=self.rules, directory=self.output.parent,
            integrity=Mock(), get=Mock(side_effect=AssertionError("No historical/same-account resolver needed")),
            resolve=Mock(side_effect=AssertionError("Never old Supervisor.resolve")))
        self.budget = S(job=dict(id=self.output.name, config=self.c, output=str(self.output), runtime_cap_s=7200.,
            quota=ZERO | dict(policy_decisions=100000)), actual=ZERO.copy(), check=Mock(),
            _started_clock=time.clock_gettime(time.CLOCK_BOOTTIME))
        def charge(counter, amount=1):
            assert type(amount) is int and amount >= 0
            assert self.budget.actual[counter]+amount <= self.budget.job["quota"][counter]
            self.budget.check()
            self.budget.actual[counter] += amount
        self.budget.charge = Mock(side_effect=charge)
        self.device = self.enterContext(patch.object(w, "_device", side_effect=AssertionError("No actual device")))

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            path.write_text(json.dumps(value, allow_nan=False))
        self.pin(path)

    def pin(self, path):
        self.rules["old_account_sha256"][str(path)] = w._sha(path, self.budget)

    def receipt(self, account, identity, config, names, sources=None):
        directory = w._path(account, identity)
        receipt = dict(id=identity, output=str(directory), state="succeeded", config=config,
            sources=sources or {}, details=dict(files={name: w._sha(directory/name, self.budget) for name in names}))
        self.write(directory/"supervisor.json", receipt)
        return receipt

    def checkpoint(self, path, contract, config, curriculum):
        path.mkdir(parents=True)
        width = contract["observation"]["size"]
        arrays = dict(leaf_0000=np.zeros((width, 128), np.float32), leaf_0001=np.zeros(width, np.float32),
            leaf_0002=np.ones(width, np.float32), leaf_0003=np.asarray(0, np.int32),
            leaf_0004=np.asarray(0, np.int32), leaf_0005=np.asarray(0, np.int32))
        with (path/"state.npz").open("xb") as stream:
            np.savez(stream, **arrays)
        self.pin(path/"state.npz")
        manifest = dict(schema="boulder_gpu_learner_v1", state_sha256=w._sha(path/"state.npz", self.budget),
            contracts=contract, config=config, curriculum=curriculum,
            arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in arrays.items()})
        self.write(path/"manifest.json", manifest)
        return manifest

    def rest(self):
        self.bank_dir = w._path(w.NATURAL, w.REST_BANK)
        code = {}
        for name in w.CONTROL_SOURCES:
            self.write(self.root/name, b"# Synthetic unexecuted source fixture\n")
            code[name] = w._sha(self.root/name, self.budget)
        self.xml = '<mujoco><option timestep="0.002"/><worldbody/><actuator>'+"<motor/>"*25+"</actuator><equality>"+"<connect/>"*4+"</equality></mujoco>"
        self.write(self.bank_dir/"model.xml", self.xml.encode())
        model_hash = w._sha(self.bank_dir/"model.xml", self.budget)
        controller = dict(action_mode="posture2", action_scale=.25, allocation_period_intervals=50,
            feedforward_mode="measured", nominal_feet_fraction=.8, posture_elbow_range_rad=.45,
            posture_height_range_m=.06, posture_reference_tau_s=3., reference_velocity_scale=0)
        profile = dict(name="baseline", strength_scale=1.)
        reward = dict(id="rest_v1", pelvis_goal_z=.8, upper_scale=.02, all_scale=1.2, reach_s=4., learning_reward_scale=.02)
        bank = dict(schema="stage1_pose_bank_v1", fixture="symmetric_slope15", controller=controller, reward=reward,
            model_xml_sha256=model_hash, physical_parameters=profile, policy_decimation=10,
            qualification=dict(passed=True), validation=dict(job=w.REST_BANK, training_gate=True),
            fixture_metadata=dict(mjcf_xml=self.xml, profile=profile, layout_goal_pelvis_z=.8,
                scene=dict(contact_regions=[dict(id=str(i)) for i in range(4)])),
            starts=[dict(id=name, split="heldout" if i >= 4 else "train", family="fake") for i, name in enumerate(w.REST_STARTS)])
        self.write(self.bank_dir/"validated-bank.json", bank)
        self.rest_receipt = self.receipt(w.NATURAL, w.REST_BANK, dict(mode="gpu_validate"),
            ("validated-bank.json", "model.xml"), sources=code)
        environment = dict(abi="resting_posture2_motor_v1", controller="synthetic_posture2", controller_spec=controller,
            measured_controller=dict(id="synthetic"), fixture="symmetric_slope15", gpu_option_overrides=dict(collision_mode="native"),
            horizon_s=10., model_xml_sha256=model_hash, observation_size=459, observation_version="resting_posture2_observation_v1",
            policy_decimation=10, pose_bank_sha256=w._digest(bank), reward_spec=reward)
        contract = dict(action=dict(id="resting_posture2_motor_v1:reference_rates", size=26),
            environment=environment, observation=dict(id="resting_posture2_observation_v1", size=459),
            model_abi=dict(model_xml_sha256=model_hash, nq=32, nv=31, nu=25), profile="baseline")
        self.checkpoint_path = w._path(w.NATURAL, w.REST_POLICY)/w.REST_CHECKPOINT
        self.manifest = self.checkpoint(self.checkpoint_path, contract, w._rest_profile(), dict(stage="natural_rest", completed_rollouts=100))
        self.selected_path = w._path(w.NATURAL, "POLICY_SELECTED.json")
        self.selected = dict(schema="natural_rest_policy_selection_v1", training_ended=True, policy_job=w.REST_POLICY,
            checkpoint=w.REST_CHECKPOINT, checkpoint_manifest_sha256=w._sha(self.checkpoint_path/"manifest.json", self.budget),
            state_sha256=self.manifest["state_sha256"])
        self.write(self.selected_path, self.selected)
        self.learner = Learner(np.zeros((459, 2)), np.ones(459), np.asarray(0), np.asarray(0), np.asarray(0))
        self.infer = Mock(side_effect=lambda learner, obs, config: np.tile([.2, .1]+[0.]*24, (len(obs), 1)))
        self.load = Mock(return_value=(self.learner, Config(**w._rest_profile()), deepcopy(self.manifest)))
        self.backend = S(jp=np, jax=S(jit=lambda f: f, block_until_ready=lambda value: value,
            tree=S(leaves=leaves), vmap=lambda f: lambda values: np.asarray([f(v) for v in values]),
            random=S(PRNGKey=lambda seed: np.asarray([seed, seed]), fold_in=lambda key, index: key+index)),
            g=S(load_checkpoint=self.load, infer=self.infer))
        def construct(b, c, bank):
            self.assertEqual(self.budget.actual["policy_decisions"], c["nworld"]*125)
            self.env = FakeEnv(c["nworld"], bank, self.manifest)
            return self.env
        self.device.side_effect = None
        self.device.return_value = self.backend
        self.construct = self.enterContext(patch.object(w, "_envconstruct", side_effect=construct))
        return bank

    def recording(self):
        self.c.update(operation="import", mode="pose_opt", nworld=1, decisions=0, trace_job=w.RECORDING,
            bank_job=w.MOVEMENT_BANK, checkpoint_job=w.MOVEMENT_POLICY, checkpoint=w.MOVEMENT_CHECKPOINT)
        directory, bank_dir = w._path(w.MOVEMENT, w.RECORDING), w._path(w.MOVEMENT, w.MOVEMENT_BANK)
        contract = dict(action=dict(id="movement_preparation_canonical_lf_motor_v2", interface="posture_rates", size=26, active_actions=3),
            observation=dict(id="movement_preparation_canonical_lf_observation_v2", size=718), profile="baseline",
            environment=dict(horizon_s=10., inner_period_s=.02, policy_period_s=.2))
        checkpoint = w._path(w.MOVEMENT, w.MOVEMENT_POLICY)/w.MOVEMENT_CHECKPOINT
        manifest = self.checkpoint(checkpoint, contract, dict(mode="scratch"), dict(teacher_free=True))
        frozen = dict(policy_job=w.MOVEMENT_POLICY, checkpoint=w.MOVEMENT_CHECKPOINT,
            checkpoint_manifest_sha256=w._sha(checkpoint/"manifest.json", self.budget), state_sha256=manifest["state_sha256"])
        ec = dict(operation="evaluate", mode="gpu_eval", nworld=8, seed=0, bank_job=w.MOVEMENT_BANK,
            checkpoint_job=w.MOVEMENT_POLICY, checkpoint=w.MOVEMENT_CHECKPOINT,
            movement_frame="canonical_LF_v2", movement_action="posture_rates")
        self.write(directory/"model.xml", b"<mujoco/>")
        self.write(bank_dir/"model.xml", b"<mujoco/>")
        self.write(bank_dir/"validated-bank.json", dict(model_xml_sha256=w._sha(directory/"model.xml", self.budget)))
        self.write(bank_dir/"request.json", dict(id=w.MOVEMENT_BANK, config=dict(mode="gpu_validate")))
        self.write(directory/"traces.npz", b"Synthetic recording bytes, never evaluated or converted")
        self.write(directory/"evaluation.json", dict(complete=True, stats_adaptation=False, optimizer_updates=0,
            frozen_checkpoint=frozen, contracts=contract, arms={arm: dict(metrics=[]) for arm in ("zero", "positive", "ppo")}))
        self.write(directory/"request.json", dict(id=w.RECORDING, output=str(directory), config=ec))
        self.receipt(w.MOVEMENT, w.RECORDING, ec, ("evaluation.json", "model.xml", "traces.npz", "request.json"))
        self.receipt(w.MOVEMENT, w.MOVEMENT_BANK, dict(mode="gpu_validate"), ("validated-bank.json", "model.xml", "request.json"))
        self.recording_dir, self.recording_checkpoint = directory, checkpoint

    def test_import_module_is_backend_and_account_free(self):
        importlib.reload(w)
        # reload restores ROOT, so restore only this test's temporary namespace.
        w.ROOT = self.root

    def test_exact_probe_clock_matched_reset_six_sources_and_frozen_inference(self):
        self.rest()
        report = w.run(self.c, self.budget, self.output, self.supervisor)
        self.assertTrue(report["complete"])
        self.assertEqual(self.env.initial_calls, 1)
        self.assertEqual(self.env.calls, 1000)
        self.assertEqual(self.infer.call_count, 50)
        self.assertEqual(self.budget.actual, ZERO | dict(policy_decisions=6*(125+2*500)))
        self.assertEqual(report["recorded_clock"]["horizon_s"], 10.)
        self.assertEqual(report["new_job_horizon_default_s"], 12.)
        self.load.assert_called_once_with(self.checkpoint_path, expected_contracts=self.manifest["contracts"])
        for zero, learned in zip(report["arms"]["zero"]["metrics"], report["arms"]["frozen_stage1"]["metrics"]):
            self.assertEqual(zero["match_signature"], learned["match_signature"])
            self.assertTrue(zero["physical_valid"])
            self.assertFalse(zero["task_success"])
            self.assertTrue(learned["task_success"])
        self.assertFalse(report["training_gate"])
        self.assertFalse(report["new_task_conformance_claimed"])
        self.assertEqual(set(p["start_id"] for p in report["paired_results"]), set(w.REST_STARTS))
        with np.load(self.output/"traces.npz", allow_pickle=False) as traces:
            self.assertEqual(traces["zero_qpos"].shape, (501, 6, 32))
            np.testing.assert_array_equal(traces["zero_qpos"][0], traces["frozen_stage1_qpos"][0])
            np.testing.assert_array_equal(traces["frozen_stage1_time_s"], np.arange(501)*.02)
            self.assertEqual(traces["zero_metric_absent_measure"].dtype.kind, "U")

    def test_eight_worlds_do_not_truncate_to_three_or_five_sources(self):
        self.rest()
        self.c["nworld"] = 8
        report = w.run(self.c, self.budget, self.output, self.supervisor)
        self.assertEqual([r["start_id"] for r in report["arms"]["zero"]["metrics"]], list(w.REST_STARTS)+list(w.REST_STARTS[:2]))
        self.assertEqual(self.budget.actual["policy_decisions"], 8*1125)

    def test_terminal_world_is_frozen_not_reset_or_posthoc_padded(self):
        self.rest()
        with patch.object(FakeEnv, "early_failure", True):
            report = w.run(self.c, self.budget, self.output, self.supervisor)
        self.assertTrue(report["complete"])
        self.assertFalse(report["arms"]["frozen_stage1"]["metrics"][0]["physical_valid"])
        with np.load(self.output/"traces.npz", allow_pickle=False) as traces:
            self.assertEqual(traces["frozen_stage1_ticks"][3, 0], 30)
            for field in (*w.FIELDS, "ticks", "failure"):
                value = traces["frozen_stage1_"+field][3:, 0]
                self.assertTrue(np.all(value == value[0]))

    def test_fixed_sources_and_tasks_fail_before_device(self):
        for key, value in (("bank_job", "arbitrary/path"), ("checkpoint", "checkpoint-0000000066"),
                ("nworld", 3), ("task_list", [{}]), ("updates", 1), ("decisions", 499)):
            with self.subTest(key=key), patch.dict(self.c, {key: value}):
                with self.assertRaises(ValueError):
                    w.run(self.c, self.budget, self.output, self.supervisor)
        self.device.assert_not_called()

    def test_unpinned_or_tampered_historical_bytes_fail_before_device(self):
        self.rest()
        self.device.reset_mock()
        del self.rules["old_account_sha256"][str(self.bank_dir/"supervisor.json")]
        with self.assertRaisesRegex(ValueError, "pin"):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.pin(self.bank_dir/"supervisor.json")
        with (self.checkpoint_path/"state.npz").open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "pin"):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.device.assert_not_called()

    def test_symlink_input_and_output_overwrite_are_rejected(self):
        self.rest()
        self.device.reset_mock()
        self.write(self.output/"model.xml", b"Must not overwrite")
        with self.assertRaises(FileExistsError):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.assertEqual((self.output/"model.xml").read_bytes(), b"Must not overwrite")
        self.device.assert_not_called()
        link = self.root/"link.json"
        link.symlink_to(self.selected_path)
        self.rules["old_account_sha256"][str(link)] = self.rules["old_account_sha256"][str(self.selected_path)]
        with self.assertRaisesRegex(ValueError, "canonical"):
            w._pins(self.supervisor, [link], self.budget)

    def test_receipt_and_policy_selection_must_match_fresh_pins(self):
        self.rest()
        self.device.reset_mock()
        self.rest_receipt["details"]["files"]["model.xml"] = "0"*64
        self.write(self.bank_dir/"supervisor.json", self.rest_receipt)
        with self.assertRaisesRegex(ValueError, "seal"):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.rest_receipt["details"]["files"]["model.xml"] = w._sha(self.bank_dir/"model.xml", self.budget)
        self.write(self.bank_dir/"supervisor.json", self.rest_receipt)
        self.selected["state_sha256"] = "1"*64
        self.write(self.selected_path, self.selected)
        with self.assertRaisesRegex(ValueError, "checkpoint100"):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.device.assert_not_called()

    def test_changed_original_code_and_quota_fail_before_construction(self):
        self.rest()
        self.device.reset_mock()
        source = self.root/w.CONTROL_SOURCES[0]
        original = source.read_bytes()
        self.write(source, b"# Changed execution source\n")
        with self.assertRaisesRegex(ValueError, "execution source"):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.write(source, original)
        self.budget.job["quota"]["policy_decisions"] = 6749
        with self.assertRaisesRegex(ValueError, "quota"):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(self.budget.actual, ZERO)

    def test_historical_bc_counter_and_wrong_numeric_width_rejected(self):
        self.rest()
        self.manifest["arrays"]["leaf_0000"]["shape"][0] = 636
        with self.assertRaisesRegex(ValueError, "width"):
            w._numeric_state(self.checkpoint_path/"state.npz", self.manifest, 459, self.budget)
        self.manifest["arrays"]["leaf_0000"]["shape"][0] = 459
        state = self.checkpoint_path/"state.npz"
        with np.load(state, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        arrays["leaf_0005"] = np.asarray(1, np.int32)
        with state.open("wb") as stream:
            np.savez(stream, **arrays)
        with self.assertRaisesRegex(ValueError, "BC"):
            w._numeric_state(state, self.manifest, 459, self.budget)

    def test_loaded_profile_and_all_bc_counters_checked(self):
        self.rest()
        self.load.return_value = (self.learner._replace(bc_samples=np.asarray(1)), Config(**w._rest_profile()), self.manifest)
        with self.assertRaisesRegex(ValueError, "zero BC"):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.infer.assert_not_called()
        self.assertEqual(self.budget.actual["policy_decisions"], 750)

    def test_inference_cannot_adapt_statistics(self):
        self.rest()
        def adapting(learner, obs, config):
            learner.stats[0] += 1
            return np.tile([.2, .1]+[0.]*24, (len(obs), 1))
        self.infer.side_effect = adapting
        with self.assertRaisesRegex(ValueError, "statistics changed"):
            w.run(self.c, self.budget, self.output, self.supervisor)

    def test_stop_and_operational_abort_propagate(self):
        self.rest()
        with patch.object(FakeEnv, "abort", True), self.assertRaisesRegex(RuntimeError, "overflow"):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.assertFalse((self.output/"legacy-evaluation.json").exists())
        self.budget.check.side_effect = RuntimeError("sticky STOP")
        with self.assertRaisesRegex(RuntimeError, "sticky STOP"):
            w.run(self.c, self.budget, self.output, self.supervisor)

    def test_headroom_stop_does_not_construct_or_charge(self):
        self.rest()
        self.device.reset_mock()
        self.budget.job["runtime_cap_s"] = 400.
        report = w.run(self.c, self.budget, self.output, self.supervisor)
        self.assertFalse(report["complete"])
        self.assertEqual(self.budget.actual, ZERO)
        self.device.assert_not_called()

    def test_original_rest_criteria_distinguish_hold_goal_and_effort(self):
        row = dict(failure=14, operational_abort=False, duration_s=10., valid_contact_s=9.999,
            stable_s=9., readiness_s=.498, goal_region=False, upper_motor_normalized_torque_squared_time_mean=.1)
        self.assertEqual(w._rest_result(row), dict(physical_valid=True, task_success=False))
        self.assertTrue(w._rest_result(row | dict(failure=0, goal_region=True))["task_success"])
        for delta in (dict(duration_s=9.98), dict(valid_contact_s=9.98), dict(stable_s=8.99),
                dict(readiness_s=.497), dict(failure=13), dict(operational_abort=True)):
            self.assertFalse(w._rest_result(row | delta)["physical_valid"])
        self.assertFalse(w._rest_result(row | dict(failure=0, goal_region=True,
            upper_motor_normalized_torque_squared_time_mean=.151))["task_success"])

    def test_fixed_recording_import_preserves_every_byte_without_backend(self):
        self.recording()
        report = w.import_recording(self.c, self.budget, self.output, self.supervisor)
        self.assertEqual(report["schema"], "contact_task_legacy_recording_v1")
        self.assertTrue(report["complete"])
        self.assertEqual(report["actual_resources"], ZERO)
        self.assertEqual(report["old_config"]["movement_frame"], "canonical_LF_v2")
        self.assertFalse(report["training_gate"])
        self.assertFalse(report["task_conversion"])
        self.assertEqual(report["frozen_checkpoint_state"]["contracts"]["observation"]["size"], 718)
        for name, artifact in report["artifacts"].items():
            self.assertEqual((self.output/name).read_bytes(), Path(artifact["source"]).read_bytes())
        self.device.assert_not_called()
        self.supervisor.get.assert_not_called()
        self.supervisor.resolve.assert_not_called()
        self.budget.charge.assert_not_called()
        with self.assertRaises(FileExistsError):
            w.import_recording(self.c, self.budget, self.output, self.supervisor)

    def test_recording_requires_fixed_source_and_pinned_request_and_receipt(self):
        self.recording()
        with patch.dict(self.c, dict(trace_job="a"*32)), self.assertRaisesRegex(ValueError, "fixed4258"):
            w.import_recording(self.c, self.budget, self.output, self.supervisor)
        del self.rules["old_account_sha256"][str(self.recording_dir/"supervisor.json")]
        with self.assertRaisesRegex(ValueError, "pin"):
            w.import_recording(self.c, self.budget, self.output, self.supervisor)
        self.pin(self.recording_dir/"supervisor.json")
        del self.rules["old_account_sha256"][str(self.recording_dir/"request.json")]
        with self.assertRaisesRegex(ValueError, "pin"):
            w.import_recording(self.c, self.budget, self.output, self.supervisor)
        self.assertFalse((self.output/"evaluation.json").exists())
        self.device.assert_not_called()

    def test_recording_trace_tamper_rejected_even_with_other_valid_inputs(self):
        self.recording()
        self.write(self.recording_dir/"traces.npz", b"Repinned but not historically sealed replacement")
        with self.assertRaisesRegex(ValueError, "seal"):
            w.import_recording(self.c, self.budget, self.output, self.supervisor)
        self.assertEqual(self.budget.actual, ZERO)

    def test_recording_source_cannot_become_636_or_change_clock(self):
        self.recording()
        path = self.recording_dir/"evaluation.json"
        evaluation = json.loads(path.read_text())
        evaluation["contracts"]["observation"]["size"] = 636
        self.write(path, evaluation)
        ec = json.loads((self.recording_dir/"request.json").read_text())["config"]
        self.receipt(w.MOVEMENT, w.RECORDING, ec, ("evaluation.json", "model.xml", "traces.npz", "request.json"))
        with self.assertRaisesRegex(ValueError, "ABI mismatch"):
            w.import_recording(self.c, self.budget, self.output, self.supervisor)

    def test_current_job_output_and_new_authority_required(self):
        self.supervisor.authorization_id = "historical-account"
        with self.assertRaisesRegex(ValueError, "fresh legacy job"):
            w.run(self.c, self.budget, self.output, self.supervisor)
        self.supervisor.authorization_id = w.AUTH_ID
        with self.assertRaisesRegex(ValueError, "fresh legacy job"):
            w.run(dict(self.c, seed=3), self.budget, self.output, self.supervisor)

    def test_explicit_old_and_new_authority_pairs_accept_without_changing_job_state(self):
        self.budget.job["authorization_sha256"] = "a"*64
        for identity, worker in AUTHORITIES.items():
            self.supervisor.authorization_id, self.supervisor.worker_module = identity, worker
            self.rules.update(authorization_id=identity, worker_module=worker)
            for operation, mode in (("legacy_probe", "gpu_validate"), ("import", "pose_opt"),
                    ("legacy_video", "video_export")):
                with self.subTest(identity=identity, operation=operation):
                    self.c.update(operation=operation, mode=mode)
                    before = deepcopy(self.budget.job)
                    self.supervisor.integrity.reset_mock()
                    self.assertEqual(w._entry(self.c, self.budget, self.output, self.supervisor, operation, mode), self.output)
                    self.supervisor.integrity.assert_called_once_with(self.budget.job)
                    self.assertEqual(self.budget.job, before)
                    self.assertEqual(self.supervisor.authorization_id, identity)
                    self.assertEqual(self.supervisor.worker_module, worker)
        self.device.assert_not_called()
        self.supervisor.get.assert_not_called()
        self.supervisor.resolve.assert_not_called()
        self.budget.charge.assert_not_called()

    def test_wrong_worker_and_mixed_rules_reject_before_integrity_or_historical_inputs(self):
        for identity, worker in AUTHORITIES.items():
            self.supervisor.authorization_id, self.supervisor.worker_module = identity, worker
            self.rules.update(authorization_id=identity, worker_module=worker)
            wrong_worker = next(value for value in AUTHORITIES.values() if value != worker)
            wrong_identity = next(value for value in AUTHORITIES if value != identity)
            cases = ((dict(worker_module=wrong_worker), {}), ({}, dict(worker_module=wrong_worker)),
                ({}, dict(authorization_id=wrong_identity)),
                (dict(worker_module=wrong_worker), dict(worker_module=wrong_worker)),
                (dict(authorization_id="historical-account"), dict(authorization_id="historical-account")))
            for owner_update, rules_update in cases:
                with self.subTest(identity=identity, owner=owner_update, rules=rules_update), \
                        patch.dict(vars(self.supervisor), owner_update), patch.dict(self.rules, rules_update):
                    with self.assertRaisesRegex(ValueError, "fresh legacy job"):
                        w._entry(self.c, self.budget, self.output, self.supervisor, "legacy_probe", "gpu_validate")
        self.supervisor.integrity.assert_not_called()
        self.device.assert_not_called()
        self.supervisor.get.assert_not_called()
        self.supervisor.resolve.assert_not_called()
        self.budget.charge.assert_not_called()

    def test_legacy_video_explicitly_unavailable_without_render_or_wrong_verifier(self):
        self.c.update(operation="legacy_video", mode="video_export", updates=0, decisions=0, nworld=1)
        with self.assertRaisesRegex(NotImplementedError, "corrected-camera rendering is unavailable"):
            w.legacy_video(self.c, self.budget, self.output, self.supervisor)
        self.device.assert_not_called()
        self.budget.charge.assert_not_called()


if __name__ == "__main__":
    unittest.main()
