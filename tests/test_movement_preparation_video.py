"""Fake/NumPy-only movement718 export tests: no engine, GL, account or FFmpeg."""
import builtins
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

from scripts import movement_preparation_video as video
from scripts import movement_preparation_worker as worker
from scripts import stage1_video as v
from tests.test_stage1_video import FakeData, FakeModel, FakeRenderer


class MovementVideoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.account = self.root / "synthetic-account"
        self.account.mkdir()
        self.output = self.account / ("a" * 32)
        self.output.mkdir()
        self.trace_id, self.bank_id = "b" * 32, "c" * 32
        self.producers = {}
        self.supervisor = SimpleNamespace(directory=self.account, get=lambda identity: self.producers[identity], integrity=Mock())
        self.api = worker._goals()
        self.goals = [self.api.validate_goal(dict(schema=self.api.SCHEMA, id=f"goal-{i}", scenario="near_hold",
            objective="redistribution", target_foot="LF" if i % 2 == 0 else "RF",
            next_contact=dict(limb="LH", position_m3=[i * .01, 0., 1.], normal3=[0., -1., 0.], half_size_m3=[.1, .1, .1])))
            for i in range(4)]
        self.ec = dict(operation="evaluate", mode="gpu_eval", seed=7, nworld=2, movement_action="motor_rates",
            movement_goals=self.goals[:2], movement_goal_catalog=self.goals, bank_job=self.bank_id,
            fixture="symmetric_slope15", layout_id="anchor15", layout_seed=None,
            checkpoint_job="d" * 32, checkpoint="checkpoint-0000000001")
        self.c = self.ec | dict(operation="video", mode="video_export", nworld=1, updates=0, decisions=0,
            trace_job=self.trace_id, candidate=3, movement_goals=[self.goals[3]])
        self.job = dict(id="a" * 32, state="running", output=str(self.output), config=self.c, runtime_cap_s=200.)
        self.budget = SimpleNamespace(job=self.job, check=Mock(), _started_clock=100., charge=Mock(side_effect=AssertionError("No charges")))
        self.enterContext(patch.object(v.time, "clock_gettime", return_value=100.))
        self.xml = "<mujoco><worldbody/><equality><weld/><weld/></equality></mujoco>"
        model_hash = hashlib.sha256(self.xml.encode()).hexdigest()
        self.bank = dict(layout=dict(geometry_id="geometry", model_sha256=model_hash),
            fixture_metadata=dict(mjcf_xml=self.xml, model_xml_sha256=model_hash), model_xml_sha256=model_hash,
            physical_parameters={}, controller=dict(id="source-controller"), starts=[dict(id="source-0")])
        self.spec = dict(schema=worker.QUALIFICATION_SCHEMA, observation_size=718, goal_schema=self.api.SCHEMA,
            controller_abi=worker.ABI, action_interface="motor_rates", seed=7, geometry_id="geometry",
            source_geometry_sha256=video._digest(self.bank), source_controller=self.bank["controller"],
            physical_constraints_sha256="f" * 64, movement_goal_sha256=sorted(self.api.goal_id(g) for g in self.goals))
        self.evaluation = dict(complete=True, stats_adaptation=False, optimizer_updates=0,
            frozen_checkpoint=dict(state_sha256="e" * 64), goal_binding=self.spec,
            contracts=dict(model_abi=dict(family=worker.FAMILY, nq=32, nv=31, nu=25),
                observation=dict(id=worker.OBSERVATION, size=718, goal_schema=self.api.SCHEMA),
                action=dict(id=worker.ABI, interface="motor_rates"),
                environment=dict(horizon_s=10., inner_period_s=.02)), arms={})
        self.arrays = {}
        for arm in video.ARMS:
            rows, statuses = [], []
            for batch in range(2):
                statuses.append(self.status(batch=batch))
                prefix = f"batch-{batch:02d}-{arm}_"
                for field, width in v.FIELDS.items():
                    value = np.zeros((501, 2, 2 if width is None else width))
                    if field == "qpos":
                        value[..., 3] = 1.
                        value[:, :, 0] = np.arange(501)[:, None] * .001 * (1 + video.ARMS.index(arm))
                        value[:, :, 1] = batch
                    self.arrays[prefix + field] = value
                self.arrays[prefix + "done"] = np.zeros((501, 2), bool)
                self.arrays[prefix + "done"][-1] = True
                self.arrays[prefix + "failure"] = np.zeros((501, 2), np.int32)
                for name in video.CONTACTS:
                    self.arrays[prefix + "metric_" + name] = np.ones((501, 2), np.int32)
                for local in range(2):
                    goal = self.goals[batch * 2 + local]
                    sha, initial = self.api.goal_id(goal), str(local + 1) * 64
                    rows.append(dict(world=batch * 2 + local, batch=batch, batch_world=local, arm=arm,
                        start_id="source-0", target_foot="LEFT_FOOT" if local == 0 else "RIGHT_FOOT",
                        seed=7, geometry_id="geometry", scenario=goal["scenario"], task_goal=goal["objective"],
                        movement_goal_sha256=sha, start_state_sha256=initial, source_preparation_valid=True,
                        match_signature=dict(start_state_sha256=initial, movement_goal_sha256=sha,
                            layout_geometry_id="geometry", physical_constraints_sha256="f" * 64),
                        done=True, completed_horizon=True, actual_duration_s=10., physical_valid=True,
                        task_success=arm != "zero", failure=0, operational_abort=False))
            self.evaluation["arms"][arm] = dict(metrics=rows, status=dict(complete=True), batch_statuses=statuses)
        self.write_inputs()
        self.mj = ModuleType("mujoco")
        self.mj.__version__ = "fake"
        self.mj.MjModel = SimpleNamespace(from_xml_string=Mock(side_effect=FakeModel))
        self.data, self.renderers = [], []

        def data(model):
            result = FakeData(model)
            self.data.append(result)
            return result

        def renderer(*args, **kwargs):
            result = FakeRenderer(*args, **kwargs)
            self.renderers.append(result)
            return result

        def kinematics(model, data):
            data.geom_xpos[1] = data.qpos[:3]
            data.geom_xpos[2] = data.qpos[:3] + [0., 0., 1.]

        self.mj.MjData = data
        self.mj.Renderer = Mock(side_effect=renderer)
        self.mj.MjvCamera = lambda: SimpleNamespace(lookat=np.zeros(3))
        self.mj.MjvOption = lambda: SimpleNamespace(sitegroup=np.ones(6))
        self.mj.mj_kinematics = Mock(side_effect=kinematics)
        self.mj.mj_camlight = Mock()
        for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_inverse", "mj_collision", "mj_contactForce"):
            setattr(self.mj, name, Mock(side_effect=AssertionError("Forbidden Native/dynamics call " + name)))
        self.enterContext(patch.dict(sys.modules, {"mujoco": self.mj}))
        original_import = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("jax", "warp", "torch", "boulder_v1", "OpenGL") or name in (
                    "scripts.long_stage2_worker", "scripts.stage2_worker", "scripts.movement_preparation_policy"):
                raise AssertionError("No backend/policy import " + name)
            return original_import(name, *args, **kwargs)

        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded))
        self.spawn = self.enterContext(patch.object(v.subprocess, "Popen", side_effect=AssertionError("No real encoder")))
        self.query = self.enterContext(patch.object(v.subprocess, "run", side_effect=AssertionError("No real tools")))
        self.tools = self.enterContext(patch.object(v, "_tools", side_effect=self.fake_tools))
        self.encode = self.enterContext(patch.object(v, "_encode", side_effect=self.fake_encode))
        self.probe = self.enterContext(patch.object(v, "_probe", side_effect=self.fake_probe))
        self.frames = self.enterContext(patch.object(video, "_frames", side_effect=self.fake_frames))
        self.encoded = []

    @staticmethod
    def status(**changes):
        return dict(complete=True, status="HORIZON", actual_inner_steps=500, horizon_executed=True,
            cooperative_headroom_stop=False) | changes

    def terminate(self, last, actual_duration, *, arm="ppo", local=1):
        prefix = f"batch-01-{arm}_"
        for field in v.FIELDS:
            self.arrays[prefix + field][last:, local] = self.arrays[prefix + field][last, local]
        self.arrays[prefix + "done"][last:, local] = True
        self.arrays[prefix + "failure"][last:, local] = 13
        row = self.evaluation["arms"][arm]["metrics"][2 + local]
        row.update(done=True, actual_duration_s=actual_duration, failure=13,
            completed_horizon=False, physical_valid=False, task_success=False)
        return row

    def seal(self, identity, config):
        directory = self.account / identity
        self.producers[identity] = dict(id=identity, state="succeeded", output=str(directory), config=config,
            details=dict(files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}))

    def write_inputs(self):
        directory = self.account / self.trace_id
        directory.mkdir(exist_ok=True)
        (directory / "model.xml").write_text(self.xml)
        (directory / "evaluation.json").write_text(json.dumps(self.evaluation))
        np.savez(directory / "traces.npz", **self.arrays)
        self.seal(self.trace_id, self.ec)
        bank_dir = self.account / self.bank_id
        bank_dir.mkdir(exist_ok=True)
        (bank_dir / "validated-bank.json").write_text(json.dumps(self.bank))
        self.seal(self.bank_id, dict(operation="validate", mode="gpu_validate"))

    def fake_tools(self, budget, report, *, query_timeout_s):
        self.assertEqual(query_timeout_s, 10.)
        report["versions"] = {}
        return "owned-encoder", "owned-probe"

    def fake_encode(self, path, frames, width, encoder, budget, report):
        self.assertEqual(encoder, "owned-encoder")
        self.encoded.append((path.name, width, sum(1 for _ in frames)))

    def fake_probe(self, path, width, count, probe, budget, report, *, query_timeout_s):
        self.assertEqual(query_timeout_s, 10.)
        self.assertEqual(probe, "owned-probe")
        return dict(verified=True, frame_count=count, encoded_duration_s=count / 30., resolution=[width, 540])

    def fake_frames(self, mj, panels, camera, cursors, budget):
        for frame in range(len(cursors)):
            v._check(budget)
            for panel in panels:
                v._copy_state(mj, panel, int(panel["indices"][frame]))
            yield np.zeros((540, 1440, 3), np.uint8)

    def run_video(self):
        return video.video(self.c, self.budget, self.output, self.supervisor)

    def invalid_before_backend(self, pattern=None):
        with self.assertRaisesRegex(ValueError, pattern or "."):
            self.run_video()
        self.mj.MjModel.from_xml_string.assert_not_called()
        self.mj.Renderer.assert_not_called()
        self.tools.assert_not_called()
        self.spawn.assert_not_called()

    def test_catalog_global_candidate_actual_prefix_and_fixed_timing(self):
        report = self.run_video()
        self.assertTrue(report["complete"])
        self.assertEqual((report["candidate"], report["batch"], report["local_world"]), (3, 1, 1))
        self.assertEqual([p["trace_prefix"] for p in report["panels"]], [f"batch-01-{arm}_" for arm in video.ARMS])
        self.assertEqual(self.encoded, [("front-comparison.mp4", 1440, 300), ("side-comparison.mp4", 1440, 300)])
        self.assertEqual(report["duration_s"], 10.)
        self.assertEqual(report["query_timeout_s"], 10.)
        self.assertEqual(report["frame_cursor_s"][-1], 299 / 30.)
        for panel in report["panels"]:
            self.assertEqual(panel["recorded_indices"][-1], 498)
            self.assertTrue(all(t <= cursor for t, cursor in zip(panel["sample_time_s"], report["frame_cursor_s"])))
        self.assertEqual([p["recorded_task_success"] for p in report["panels"]], [False, True, True])
        self.assertEqual(report["cameras"]["front"]["azimuth_deg"], 315.)
        self.assertEqual(report["cameras"]["side"]["azimuth_deg"], 0.)
        self.assertEqual(len(self.renderers), 1)
        self.assertTrue(self.renderers[0].closed)
        self.assertFalse(report["native_conformance_claimed"])
        self.assertFalse(report["physical_policy_qualification"])
        self.assertEqual(len(report["input_sha256"]), 4)
        self.supervisor.integrity.assert_called_once_with(self.job)
        self.budget.charge.assert_not_called()
        for data in self.data:
            self.assertTrue(np.all(data.qfrc_applied == 77.))
            self.assertTrue(np.all(data.qacc == 99.))
        for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_inverse", "mj_collision", "mj_contactForce"):
            getattr(self.mj, name).assert_not_called()

    def test_canonical_policy_recording_displays_literal_physical_rf_states(self):
        self.c["movement_frame"] = self.ec["movement_frame"] = self.spec["movement_frame"] = worker.CANONICAL_FRAME
        self.spec["controller_abi"] = self.evaluation["contracts"]["action"]["id"] = worker.CANONICAL_ABI
        self.evaluation["contracts"]["observation"]["id"] = worker.CANONICAL_OBSERVATION
        for arm in video.ARMS:
            prefix = f"batch-01-{arm}_"
            self.arrays[prefix + "qpos"][:, 1, 7:] = np.arange(25) * .01
            self.arrays[prefix + "qvel"][:, 1] = np.arange(31) * .02
            self.arrays[prefix + "ctrl"][:, 1] = np.arange(25) * .03
        self.write_inputs()
        for name in ("_canonical", "_canonical_controller_fields", "_spec", "_control_sources", "_device", "_legacy"):
            self.enterContext(patch.object(worker, name, side_effect=AssertionError("No reflection/inference/requalification: " + name)))
        for interface in ("motor_rates", "posture_goals", "posture_rates"):
            with self.subTest(interface=interface):
                self.c["movement_action"] = self.ec["movement_action"] = interface
                self.spec["action_interface"] = self.evaluation["contracts"]["action"]["interface"] = interface
                panels, _, local, _ = video._panels(self.c, self.ec, self.evaluation, self.bank,
                    self.account / self.trace_id / "traces.npz", 2, self.budget)
                self.assertEqual(local, 1)
                for panel in panels:
                    self.assertEqual(panel["metrics"]["target_foot"], "RIGHT_FOOT")
                    for field in v.FIELDS:
                        np.testing.assert_array_equal(panel["arrays"][field],
                            self.arrays[panel["trace_prefix"] + field][:, local])
        self.write_inputs()
        report = self.run_video()
        self.assertEqual(report["recorded_policy_frame"], worker.CANONICAL_FRAME)
        self.assertEqual(report["observation_id"], worker.CANONICAL_OBSERVATION)
        self.assertEqual(report["controller_abi"], worker.CANONICAL_ABI)
        self.assertEqual(report["display_state_frame"], "physical_world")
        self.assertFalse(report["native_conformance_claimed"])
        self.assertFalse(report["native_closed_loop_claimed"])
        self.budget.charge.assert_not_called()
        for panel, data in zip(report["panels"], self.data):
            for field in v.FIELDS:
                np.testing.assert_array_equal(getattr(data, field),
                    self.arrays[panel["trace_prefix"] + field][panel["recorded_indices"][-1], 1])

    def test_unknown_or_mixed_frame_abi_observation_declarations_fail_before_backend(self):
        absent = (Ellipsis,) * 3
        canonical = (worker.CANONICAL_FRAME,) * 3
        old, new = worker.ABI, worker.CANONICAL_ABI
        old_obs, new_obs = worker.OBSERVATION, worker.CANONICAL_OBSERVATION
        cases = [
            ("implicit canonical", absent, new, new, new_obs),
            ("canonical old action", canonical, new, old, new_obs),
            ("canonical old spec", canonical, old, new, new_obs),
            ("canonical old pair", canonical, old, old, old_obs),
            ("canonical old observation", canonical, new, new, old_obs),
            ("canonical missing observation", canonical, new, new, None),
            ("canonical unknown observation", canonical, new, new, "unknown_718"),
            ("physical canonical observation", absent, old, old, new_obs),
            ("physical missing observation", absent, old, old, None),
            ("physical unknown pair", absent, "unknown_718", "unknown_718", old_obs),
            ("canonical unknown pair", canonical, "unknown_718", "unknown_718", new_obs),
            ("unknown frame", ("canonical_RF_v2",) * 3, new, new, new_obs),
            ("explicit null frame", (None,) * 3, old, old, old_obs),
            ("explicit physical frame", ("physical_world",) * 3, old, old, old_obs),
            ("missing request frame", (Ellipsis, *canonical[1:]), new, new, new_obs),
            ("missing producer frame", (canonical[0], Ellipsis, canonical[2]), new, new, new_obs),
            ("missing spec frame", (*canonical[:2], Ellipsis), new, new, new_obs),
        ]
        for label, frames, spec_abi, action_abi, observation in cases:
            with self.subTest(label=label):
                c, ec, evaluation = deepcopy((self.c, self.ec, self.evaluation))
                for metadata, frame in zip((c, ec, evaluation["goal_binding"]), frames):
                    if frame is not Ellipsis:
                        metadata["movement_frame"] = frame
                evaluation["goal_binding"]["controller_abi"] = spec_abi
                evaluation["contracts"]["action"]["id"] = action_abi
                evaluation["contracts"]["observation"]["id"] = observation
                with self.assertRaisesRegex(ValueError, "frame|ABI"):
                    video._panels(c, ec, evaluation, self.bank,
                        self.account / self.trace_id / "traces.npz", 2, self.budget)
        self.mj.MjModel.from_xml_string.assert_not_called()
        self.mj.Renderer.assert_not_called()
        self.tools.assert_not_called()

    def test_sealed_physical_recording_does_not_requalify_current_control_sources(self):
        self.spec["controller_sources_sha256"] = {"historical-controller.py": "1" * 64}
        self.write_inputs()
        for name in ("_spec", "_control_sources", "_admission", "_constraints_sha256", "_device", "_legacy"):
            self.enterContext(patch.object(worker, name, side_effect=AssertionError("No current-source qualification: " + name)))
        panels, _, _, _ = video._panels(self.c, self.ec, self.evaluation, self.bank,
            self.account / self.trace_id / "traces.npz", 2, self.budget)
        self.assertEqual([panel["qualified"] for panel in panels], [False, True, True])
        self.mj.MjModel.from_xml_string.assert_not_called()

    def test_non_catalog_uses_plain_arm_prefix(self):
        self.ec.pop("movement_goal_catalog")
        self.c.pop("movement_goal_catalog")
        self.ec["movement_goals"] = self.goals[:2]
        self.c.update(candidate=1, movement_goals=[self.goals[1]])
        self.spec["movement_goal_sha256"] = sorted(self.api.goal_id(g) for g in self.goals[:2])
        self.arrays = {key.removeprefix("batch-00-"): value for key, value in self.arrays.items() if key.startswith("batch-00-")}
        for trial in self.evaluation["arms"].values():
            trial["metrics"] = trial["metrics"][:2]
            for row in trial["metrics"]:
                row.pop("batch")
                row.pop("batch_world")
            trial["status"] = self.status()
        self.write_inputs()
        report = self.run_video()
        self.assertEqual([p["trace_prefix"] for p in report["panels"]], [arm + "_" for arm in video.ARMS])
        self.assertIsNone(report["batch"])

    def test_early_failed_world_honest_freeze_and_recorded_labels(self):
        first = 4
        self.terminate(first, .08)
        self.write_inputs()
        captured = []
        original = self.fake_frames

        def capture(mj, panels, camera, cursors, budget):
            captured.extend(panels)
            return original(mj, panels, camera, cursors, budget)

        self.frames.side_effect = capture
        report = self.run_video()
        panel = report["panels"][2]
        self.assertFalse(panel["recorded_task_success"])
        self.assertEqual(panel["recorded_indices"][-1], first)
        headers = video._headers(captured[2], 9., first)
        self.assertIn("NOT SUCCESSFUL", headers[0])
        self.assertIn("FROZEN FAILURE 13", headers[1])
        self.assertIn("A/E=1/1", headers[2])

    def test_full_horizon_float32_duration_accumulation_is_not_the_tick_clock(self):
        native = np.r_[np.float32(0), np.cumsum(np.full(5000, .002, np.float32))]
        metric = np.repeat(native[::10, None], 2, axis=1)
        self.assertAlmostEqual(float(metric[-1, 0]), 9.999640464782715)
        for arm in video.ARMS:
            for batch in range(2):
                self.arrays[f"batch-{batch:02d}-{arm}_metric_duration_s"] = metric.copy()
            for row in self.evaluation["arms"][arm]["metrics"]:
                row["duration_s"] = float(metric[-1, 0])
        self.write_inputs()
        report = self.run_video()
        self.assertEqual([p["recorded_task_success"] for p in report["panels"]], [False, True, True])
        for panel in report["panels"]:
            self.assertEqual(panel["metrics"]["actual_duration_s"], 10.)
            self.assertEqual(panel["metrics"]["duration_s"], float(metric[-1, 0]))
            self.assertEqual(panel["terminal_index"], 500)
            self.assertEqual(panel["sample_time_s"][-1], 9.96)

    def test_accumulated_duration_drift_without_metric_trace_is_display_only(self):
        for trial in self.evaluation["arms"].values():
            for row in trial["metrics"]:
                row["duration_s"] = 9.999640464782715
        self.write_inputs()
        report = self.run_video()
        self.assertEqual([p["recorded_task_success"] for p in report["panels"]], [False, True, True])

    def test_subsample_terminal_tick_keeps_literal_sample_time_state_and_freeze(self):
        row = self.terminate(15, float(np.float32(.286)))
        metric = np.minimum(np.arange(501)[:, None] * .02, [10., row["actual_duration_s"]]).astype(np.float32)
        self.arrays["batch-01-ppo_metric_duration_s"] = metric
        row["duration_s"] = float(metric[-1, 1])
        literal = {field: self.arrays["batch-01-ppo_" + field][:, 1].copy() for field in v.FIELDS}
        self.write_inputs()
        captured = []
        def capture(mj, panels, camera, cursors, budget):
            captured.extend(panels)
            return self.fake_frames(mj, panels, camera, cursors, budget)
        self.frames.side_effect = capture
        report = self.run_video()
        panel = report["panels"][2]
        self.assertFalse(panel["recorded_task_success"])
        self.assertEqual(panel["terminal_index"], 15)
        self.assertEqual(panel["sample_time_s"][-1], .3)
        self.assertEqual(panel["recorded_indices"][-1], 15)
        headers = video._headers(captured[2], 9., 15)
        self.assertIn("sample=0.300s", headers[1])
        self.assertIn("FROZEN FAILURE 13 end=0.286s", headers[1])
        np.testing.assert_array_equal(v._past_indices(captured[2]["arrays"]["time_s"],
            [row["actual_duration_s"], np.nextafter(.3, 0.), .3]), [14, 14, 15])
        for field, value in literal.items():
            np.testing.assert_array_equal(captured[2]["arrays"][field], value)

    def test_subsample_failure_in_unselected_world_is_validated_without_promoting_it(self):
        self.terminate(15, .2840000092983246, arm="zero", local=0)
        self.write_inputs()
        report = self.run_video()
        self.assertEqual(report["panels"][0]["terminal_index"], 500)
        failed = self.evaluation["arms"]["zero"]["metrics"][2]
        self.assertFalse(failed["physical_valid"])
        self.assertFalse(failed["task_success"])
        self.assertEqual(failed["actual_duration_s"], .2840000092983246)

    def test_terminal_duration_must_be_a_native_tick_in_its_own_sample_interval(self):
        row = self.terminate(15, .286)
        for duration in (.28, float(np.float32(.28)), .278, .302, .285, 9., -1., float("nan"), float("inf"), True, None):
            with self.subTest(duration=duration):
                row["actual_duration_s"] = duration
                self.write_inputs()
                self.invalid_before_backend("status/duration")
        for duration in (.282, .284, .286, .298, .3):
            with self.subTest(valid=duration):
                row["actual_duration_s"] = duration
                self.write_inputs()
                panels, _, _, _ = video._panels(self.c, self.ec, self.evaluation, self.bank,
                    self.account / self.trace_id / "traces.npz", 2, self.budget)
                self.assertFalse(panels[2]["qualified"])
                self.assertEqual(panels[2]["arrays"]["time_s"][15], .3)
        self.mj.MjModel.from_xml_string.assert_not_called()

    def test_subsample_terminal_row_done_failure_and_completed_flags_must_match(self):
        row = self.terminate(15, .286)
        for key, value in (("done", False), ("done", 1), ("failure", 0), ("failure", True),
                ("completed_horizon", True), ("completed_horizon", 0)):
            original = row[key]
            with self.subTest(key=key, value=value):
                row[key] = value
                self.write_inputs()
                self.invalid_before_backend("status/duration")
            row[key] = original

    def test_failure_inside_final_sample_is_not_a_completed_horizon(self):
        self.terminate(500, 9.986)
        self.write_inputs()
        report = self.run_video()
        panel = report["panels"][2]
        self.assertEqual(panel["terminal_index"], 500)
        self.assertFalse(panel["metrics"]["completed_horizon"])
        self.assertFalse(panel["recorded_task_success"])

    def test_nonterminal_cooperative_end_cannot_claim_a_subsample_clock(self):
        prefix = "batch-01-ppo_"
        for key in tuple(self.arrays):
            if key.startswith(prefix):
                self.arrays[key] = self.arrays[key][:16]
        trial = self.evaluation["arms"]["ppo"]
        trial["batch_statuses"][1] = self.status(batch=1, actual_inner_steps=15,
            horizon_executed=False, cooperative_headroom_stop=True, status="COOPERATIVE_STOP")
        for row in trial["metrics"][2:]:
            row.update(done=False, actual_duration_s=.3, completed_horizon=False, physical_valid=False, task_success=False)
        trial["metrics"][3]["actual_duration_s"] = .286
        self.write_inputs()
        self.invalid_before_backend("status/duration")

    def test_accumulated_and_recorded_metric_durations_reject_gross_mismatches(self):
        row = self.evaluation["arms"]["ppo"]["metrics"][3]
        for duration in (9., 9.998, None, float("nan"), -1., True):
            with self.subTest(row_duration=duration):
                row["duration_s"] = duration
                self.write_inputs()
                self.invalid_before_backend("accumulated duration")
        row["duration_s"] = 10.
        for metric in (np.zeros((501, 2)), np.zeros((501, 1)), np.full((501, 2), np.nan),
                np.full((501, 2), -1.), np.ones((501, 2), bool),
                np.minimum(np.arange(501)[:, None] * .02, [10., 9.998])):
            with self.subTest(metric_shape=metric.shape, metric_dtype=metric.dtype):
                self.arrays["batch-01-ppo_metric_duration_s"] = metric
                self.write_inputs()
                self.invalid_before_backend("metric duration")

    def test_metric_duration_must_match_row_even_within_accumulator_allowance(self):
        self.evaluation["arms"]["ppo"]["metrics"][3]["duration_s"] = 9.999640464782715
        self.arrays["batch-01-ppo_metric_duration_s"] = np.repeat(np.arange(501)[:, None] * .02, 2, axis=1)
        self.write_inputs()
        self.invalid_before_backend("metric duration")

    def test_short_cooperative_trace_and_missing_contacts_stay_unmeasured(self):
        for arm in video.ARMS:
            prefix = f"batch-01-{arm}_"
            for key in tuple(self.arrays):
                if key.startswith(prefix):
                    self.arrays[key] = self.arrays[key][:1]
            for name in video.CONTACTS:
                self.arrays.pop(prefix + "metric_" + name)
            trial = self.evaluation["arms"][arm]
            trial["batch_statuses"][1] = self.status(batch=1, actual_inner_steps=0,
                horizon_executed=False, cooperative_headroom_stop=True, status="COOPERATIVE_STOP")
            for row in trial["metrics"][2:]:
                row.update(done=False, actual_duration_s=0., completed_horizon=False, physical_valid=False, task_success=False)
        self.write_inputs()
        captured = []
        self.frames.side_effect = lambda mj, panels, camera, cursors, budget: (captured.extend(panels) or iter([None] * 300))
        report = self.run_video()
        self.assertTrue(report["complete"], "export completion is not task success")
        self.assertEqual(report["panels"][2]["recorded_indices"], [0] * 300)
        self.assertIn("unmeasured/unmeasured", video._headers(captured[2], 5., 0)[2])

    def test_invalid_shapes_nonfinite_quaternion_flags_and_contact_counts_fail_before_backend(self):
        prefix = "batch-01-ppo_"
        cases = {"qpos": [np.zeros((501, 2, 31)), np.zeros((501, 2, 32))],
            "qvel": [np.zeros((501, 31))], "ctrl": [np.full((501, 2, 25), np.nan)],
            "eq_active": [np.full((501, 2, 2), .5)], "done": [np.zeros((501, 2), float)],
            "failure": [np.zeros((501, 2), float), np.full((501, 2), -1, int)],
            "metric_target_contacts_endpoint": [np.full((501, 2), .5), np.full((501, 2), -1), np.zeros((501, 1))]}
        for field, values in cases.items():
            original = self.arrays[prefix + field]
            for value in values:
                with self.subTest(field=field, shape=value.shape):
                    self.arrays[prefix + field] = value
                    self.write_inputs()
                    self.invalid_before_backend()
            self.arrays[prefix + field] = original

    def test_reset_unfrozen_terminal_and_missing_arrays_fail_before_backend(self):
        for bad in ("reset", "post-terminal", "missing"):
            arrays = deepcopy(self.arrays)
            with self.subTest(bad=bad):
                if bad == "reset":
                    self.arrays["batch-01-ppo_done"][3:5, 0] = True
                elif bad == "post-terminal":
                    self.arrays["batch-01-ppo_done"][3:, 0] = True
                else:
                    self.arrays.pop("batch-01-positive_ctrl")
                self.write_inputs()
                self.invalid_before_backend()
            self.arrays = arrays

    def test_duplicate_npz_members_and_wrong_prefix_fail_before_backend(self):
        path = self.account / self.trace_id / "traces.npz"
        with zipfile.ZipFile(path, "a") as archive:
            member = archive.read("batch-01-ppo_done.npy")
            with self.assertWarns(UserWarning):
                archive.writestr("batch-01-ppo_done.npy", member)
        self.seal(self.trace_id, self.ec)
        self.invalid_before_backend("Duplicate")
        self.arrays = {key.replace("batch-01-", "batch-01_"): value for key, value in self.arrays.items()}
        self.write_inputs()
        self.invalid_before_backend("Missing")

    def test_wrong_world_mapping_and_unmatched_goal_source_signature_fail_before_backend(self):
        cases = [("batch_world", 0), ("batch", 0), ("start_id", "different"), ("movement_goal_sha256", "0" * 64),
            ("target_foot", "LEFT_FOOT"), ("task_goal", "unload"), ("match_signature", {}),
            ("seed", 8), ("actual_duration_s", 9.), ("completed_horizon", 1)]
        for key, value in cases:
            row = self.evaluation["arms"]["positive"]["metrics"][3]
            original = row[key]
            with self.subTest(key=key):
                row[key] = value
                self.write_inputs()
                self.invalid_before_backend()
            row[key] = original
        self.c.pop("movement_goal_catalog")
        self.c["movement_goals"] = [self.goals[0]]
        self.write_inputs()
        self.invalid_before_backend("Video goal")

    def test_full_catalog_can_select_later_world_without_reassigning_execution_goals(self):
        self.c["movement_goals"] = self.ec["movement_goals"]
        report = self.run_video()
        self.assertEqual(report["movement_goal"], self.goals[3])

    def test_video_cannot_reorder_recorded_catalog(self):
        self.c["movement_goal_catalog"] = list(reversed(self.goals))
        self.invalid_before_backend("catalog")

    def test_candidate_must_be_unique_nonboolean_global_world(self):
        for candidate in (True, -1, 4, 1.5):
            with self.subTest(candidate=candidate):
                self.c["candidate"] = candidate
                self.invalid_before_backend()
        self.c["candidate"] = 3
        self.evaluation["arms"]["zero"]["metrics"].append(self.evaluation["arms"]["zero"]["metrics"][3])
        self.write_inputs()
        self.invalid_before_backend("unique")

    def test_initial_recorded_state_mismatch_is_not_hidden_by_matching_signature(self):
        self.arrays["batch-01-positive_ctrl"][0, 1, 0] = 7.
        self.write_inputs()
        self.invalid_before_backend("initial display states")

    def test_wrong_abi_status_clock_and_sealed_model_fail_before_backend(self):
        for key, value in (("observation_size", 671), ("geometry_id", "other"),
                ("source_geometry_sha256", "0" * 64), ("physical_constraints_sha256", None)):
            original = self.spec[key]
            self.spec[key] = value
            self.write_inputs()
            self.invalid_before_backend("ABI")
            self.spec[key] = original
        self.evaluation["arms"]["ppo"]["batch_statuses"][1]["actual_inner_steps"] = 499
        self.write_inputs()
        self.invalid_before_backend("status/clock")

    def test_full_horizon_without_terminal_flag_is_not_a_recorded_success(self):
        self.arrays["batch-01-ppo_done"][:] = False
        self.write_inputs()
        self.invalid_before_backend("terminal trace")

    def test_completed_horizon_alone_does_not_promote_recorded_failed_predicate(self):
        self.evaluation["arms"]["ppo"]["metrics"][3]["physical_valid"] = False
        self.write_inputs()
        report = self.run_video()
        self.assertFalse(report["panels"][2]["recorded_task_success"])
        self.assertIn("NOT SUCCESSFUL", report["panels"][2]["status"])

    def test_sealed_hash_inventory_same_account_mode_and_symlinks_are_strict(self):
        producer = self.producers[self.trace_id]
        for key, value in (("state", "running"), ("output", str(self.root)), ("config", dict(mode="gpu_train"))):
            original = producer[key]
            producer[key] = value
            self.invalid_before_backend("same-account")
            producer[key] = original
        path = self.account / self.trace_id / "evaluation.json"
        path.write_text(path.read_text() + " ")
        self.invalid_before_backend("Changed sealed")
        self.write_inputs()
        self.producers[self.trace_id]["details"]["files"].pop("traces.npz")
        self.invalid_before_backend("sealed inventory")
        self.write_inputs()
        path.unlink()
        path.symlink_to(self.account / self.trace_id / "model.xml")
        self.invalid_before_backend("canonical regular")

    def test_model_identity_external_xml_and_dimensions(self):
        self.bank["model_xml_sha256"] = "0" * 64
        self.write_inputs()
        self.invalid_before_backend("model hash")
        self.bank["model_xml_sha256"] = hashlib.sha256(self.xml.encode()).hexdigest()
        self.xml = '<mujoco><include file="external.xml"/></mujoco>'
        self.write_inputs()
        self.invalid_before_backend("standalone")

    def test_wrong_compiled_dimensions_fail_before_renderer_or_tools(self):
        wrong = FakeModel()
        wrong.nq = 33
        self.mj.MjModel.from_xml_string.side_effect = None
        self.mj.MjModel.from_xml_string.return_value = wrong
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.run_video()
        self.mj.Renderer.assert_not_called()
        self.tools.assert_not_called()

    def test_integrity_and_hard_stop_propagate_without_backend_or_report_write(self):
        self.supervisor.integrity.side_effect = RuntimeError("sealed integrity failure")
        with self.assertRaisesRegex(RuntimeError, "integrity"):
            self.run_video()
        self.assertFalse((self.output / "video.json").exists())
        self.mj.MjModel.from_xml_string.assert_not_called()
        self.supervisor.integrity.side_effect = None
        self.budget.check.side_effect = RuntimeError("hard stop")
        with self.assertRaisesRegex(RuntimeError, "hard stop"):
            self.run_video()
        self.tools.assert_not_called()

    def test_cooperative_headroom_returns_incomplete_and_does_no_backend_work(self):
        with patch.object(v.time, "clock_gettime", return_value=286.):
            report = self.run_video()
        self.assertFalse(report["complete"])
        self.assertEqual(report["artifacts"], {})
        self.mj.MjModel.from_xml_string.assert_not_called()
        self.supervisor.integrity.assert_not_called()

    def test_outputs_never_overwrite_and_execution_config_cannot_escape(self):
        for key, value in (("updates", 1), ("decisions", 1), ("nworld", 2), ("operation", "native")):
            original = self.c[key]
            self.c[key] = value
            self.invalid_before_backend("supervised")
            self.c[key] = original
        (self.output / "front-comparison.mp4").write_bytes(b"existing")
        self.invalid_before_backend("overwrite")

    def test_shared_helpers_have_exact_sequential_child_ownership_and_300_frames(self):
        # Restore the real helpers only with all process creation replaced below.
        binary_dir = self.root / "binaries"
        binary_dir.mkdir()
        for name in ("ffmpeg", "ffprobe"):
            (binary_dir / name).write_bytes(b"never executed")
        package, definitions = ModuleType("imageio_ffmpeg"), ModuleType("imageio_ffmpeg._definitions")
        package.__file__, package.__version__ = str(self.root / "__init__.py"), "fake"
        definitions.FNAME_PER_PLATFORM, definitions.get_platform = {"fake": "ffmpeg"}, lambda: "fake"
        events, children = [], []

        def spawn(command, **kwargs):
            self.assertFalse(any(p.returncode is None for p in children), "worker plus at most one helper")
            process = SimpleNamespace(args=command, returncode=None, count=0)
            def write(value):
                self.assertEqual(len(value), 540 * 1440 * 3)
                process.count += 1
            def wait(timeout):
                self.assertLessEqual(timeout, 2.)
                process.returncode = 0 if process.returncode is None else process.returncode
                return process.returncode
            process.stdin = SimpleNamespace(write=write, close=lambda: None)
            process.poll, process.wait = lambda: process.returncode, wait
            process.kill = lambda: setattr(process, "returncode", -9)
            children.append(process)
            events.append("encoder")
            return process

        def query(command, **kwargs):
            self.assertFalse(any(p.returncode is None for p in children), "queries never overlap encoder")
            self.assertEqual(kwargs["timeout"], 10.)
            if "-version" in command:
                events.append("version")
                return SimpleNamespace(stdout="fake tool version\n")
            events.append("probe")
            stream = dict(codec_name="h264", pix_fmt="yuv420p", width=1440, height=540,
                avg_frame_rate="30/1", r_frame_rate="30/1", nb_read_frames=str(children[-1].count), duration="10")
            return SimpleNamespace(stdout=json.dumps(dict(streams=[stream])))

        self.spawn.side_effect, self.query.side_effect = spawn, query
        with patch.dict(sys.modules, {"imageio_ffmpeg": package, "imageio_ffmpeg._definitions": definitions}), \
                patch.object(v.shutil, "which", return_value=str(binary_dir / "ffprobe")), \
                patch.object(v, "_tools", self.real_tools), patch.object(v, "_encode", self.real_encode), \
                patch.object(v, "_probe", self.real_probe):
            report = self.run_video()
        self.assertTrue(report["complete"])
        self.assertEqual(events, ["version", "version", "encoder", "probe", "encoder", "probe"])
        self.assertEqual([p.count for p in children], [300, 300])
        for child in children:
            self.assertEqual(child.args[0], str(binary_dir / "ffmpeg"))
            self.assertEqual([child.args[i + 1] for i, arg in enumerate(child.args) if arg == "-threads"], ["1", "1"])
        self.assertEqual(len(report["tool_sha256"]), 2)

    real_tools, real_encode, real_probe = staticmethod(v._tools), staticmethod(v._encode), staticmethod(v._probe)

    def test_stop_during_encoding_closes_renderer_and_skips_probe_or_second_export(self):
        def encode(*args):
            raise v._Stopped("encoder headroom")
        self.encode.side_effect = encode
        report = self.run_video()
        self.assertFalse(report["complete"])
        self.assertEqual(report["artifacts"], {})
        self.probe.assert_not_called()
        self.assertEqual(self.encode.call_count, 1)
        self.assertTrue(all(r.closed for r in self.renderers))

    def test_version_query_timeout_propagates_as_ordinary_error_without_encoding(self):
        self.tools.side_effect = v.subprocess.TimeoutExpired(["/usr/bin/ffprobe", "-version"], 10.)
        with self.assertRaises(v.subprocess.TimeoutExpired):
            self.run_video()
        self.assertEqual(self.tools.call_args.kwargs, dict(query_timeout_s=10.))
        self.encode.assert_not_called()
        self.probe.assert_not_called()
        self.mj.Renderer.assert_not_called()
        self.budget.charge.assert_not_called()
        self.assertFalse((self.output / "video.json").exists())

    def test_decode_query_timeout_closes_renderer_and_skips_second_export(self):
        self.probe.side_effect = v.subprocess.TimeoutExpired(["owned-probe"], 10.)
        with self.assertRaises(v.subprocess.TimeoutExpired):
            self.run_video()
        self.assertEqual(self.probe.call_args.kwargs, dict(query_timeout_s=10.))
        self.assertEqual(self.encode.call_count, 1)
        self.assertEqual(self.probe.call_count, 1)
        self.assertTrue(all(r.closed for r in self.renderers))
        self.budget.charge.assert_not_called()
        self.assertFalse((self.output / "video.json").exists())

    def test_hard_stop_during_encoding_only_cleans_up(self):
        self.encode.side_effect = RuntimeError("hard stop during encoder")
        with self.assertRaisesRegex(RuntimeError, "hard stop"):
            self.run_video()
        self.probe.assert_not_called()
        self.assertEqual(self.encode.call_count, 1)
        self.assertTrue(all(r.closed for r in self.renderers))
        self.assertFalse((self.output / "video.json").exists())

    def test_actual_encoder_helper_kills_only_owned_child_on_stops(self):
        for stop in (v._Stopped("cooperative headroom"), RuntimeError("hard stop")):
            process = SimpleNamespace(returncode=None, stdin=SimpleNamespace(close=Mock(), write=Mock()))
            process.poll = lambda: process.returncode
            process.kill = Mock(side_effect=lambda: setattr(process, "returncode", -9))
            process.wait = Mock(return_value=-9)
            self.spawn.side_effect, self.spawn.return_value = None, process
            def stopped_frames():
                raise stop
                yield
            with self.subTest(stop=type(stop)), self.assertRaises(type(stop)):
                self.real_encode(self.output / "fake.mp4", stopped_frames(), 1440, "owned-encoder",
                    self.budget, dict(commands=[]))
            process.kill.assert_called_once_with()
            process.wait.assert_called_once_with(timeout=1.)
            self.query.assert_not_called()

    def test_composition_has_separate_headers_recorded_labels_and_literal_state_only(self):
        panels, _, _, _ = video._panels(self.c, self.ec, self.evaluation, self.bank,
            self.account / self.trace_id / "traces.npz", 2, self.budget)
        model = FakeModel()
        alpha = model.geom_rgba.copy()
        for panel in panels:
            panel.update(model=model, data=FakeData(model), renderer=FakeRenderer(model, width=480, height=480), indices=[0])
        texts = []
        class Image:
            def __init__(self, pixels):
                self.pixels = pixels
            def paste(self, image, origin):
                x, y = origin
                self.pixels[y:y + image.pixels.shape[0], x:x + image.pixels.shape[1]] = image.pixels
            def __array__(self, dtype=None, copy=None):
                return np.asarray(self.pixels, dtype=dtype)
        pil = ModuleType("PIL")
        pil.Image = SimpleNamespace(new=lambda mode, size, color: Image(np.full((size[1], size[0], 3), color, np.uint8)), fromarray=Image)
        pil.ImageDraw = SimpleNamespace(Draw=lambda image: SimpleNamespace(text=lambda xy, text, **kw: texts.append((xy, text))))
        camera = dict(lookat_world_m=[0., 0., 0.], distance_m=4., azimuth_deg=315., elevation_deg=-8.)
        with patch.dict(sys.modules, {"PIL": pil}):
            frame, = self.real_frames(self.mj, panels, camera, [0.], self.budget)
        self.assertEqual(frame.shape, (540, 1440, 3))
        self.assertTrue(np.all(frame[60:] == 123))
        self.assertEqual(len(texts), 9)
        self.assertTrue(all(xy[1] < 60 for xy, _ in texts))
        self.assertEqual(sum("Recorded target contacts A/E=1/1" in text for _, text in texts), 3)
        np.testing.assert_array_equal(model.geom_rgba, alpha)
        for panel in panels:
            for field in v.FIELDS:
                np.testing.assert_array_equal(getattr(panel["data"], field), panel["arrays"][field][0])
            self.assertTrue(np.all(panel["data"].qfrc_applied == 77.))
            self.assertTrue(np.all(panel["data"].xfrc_applied == 88.))

    real_frames = staticmethod(video._frames)

    def test_literal_past_selection_never_uses_future_sample(self):
        times = np.array([0., .02, .04, .06])
        cursors = np.array([0., 1 / 30., np.nextafter(.04, 0.), .04, 10.])
        np.testing.assert_array_equal(v._past_indices(times, cursors), [0, 1, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
