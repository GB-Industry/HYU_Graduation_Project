"""Synthetic CPU-only export tests: no real GL, FFmpeg, physics or inference."""
import builtins
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import stage1_video as video


class FakeModel:
    nq, nv, nu, neq = 32, 31, 25, 2
    nbody, ngeom = 4, 3

    def __init__(self, xml=""):
        self.vis = SimpleNamespace(global_=SimpleNamespace(fovy=50. if "native" in xml else 45., offwidth=320, offheight=320))
        self.body_parentid = np.array([0, 0, 0, 2])
        self.geom_bodyid = np.array([1, 2, 3])
        self.geom_rgba = np.ones((3, 4))
        self.geom_rbound = np.array([1000., .25, .125])

    def body(self, name):
        assert name == "climber_root"
        return SimpleNamespace(id=2)


class FakeData:
    def __init__(self, model):
        for field, width in video.FIELDS.items():
            setattr(self, field, np.zeros(model.neq if width is None else width))
        self.geom_xpos = np.zeros((model.ngeom, 3))
        self.time = -1.
        self.qfrc_applied = np.full(31, 77.)
        self.xfrc_applied = np.full((4, 6), 88.)
        self.qacc = np.full(31, 99.)


class FakeRenderer:
    def __init__(self, model, *, width, height):
        assert (width, height) == (480, 480)
        self.closed = False
        self.color = 123
        self.render_count = 0
        self.model = model

    def update_scene(self, data, **kwargs):
        self.last_data = data
        self.camera = kwargs["camera"]

    def render(self):
        self.render_count += 1
        return np.full((480, 480, 3), self.color, dtype=np.uint8)

    def close(self):
        self.closed = True


class Stage1VideoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.account = self.root / "account"
        self.account.mkdir()
        self.output = self.account / ("a" * 32)
        self.output.mkdir()
        self.c = dict(mode="video_export", candidate=1, trace_job="b" * 32, bank_job=None,
                      nworld=1, updates=0, decisions=0)
        self.job = dict(id="a" * 32, output=str(self.output), config=self.c, runtime_cap_s=200.)
        self.budget = SimpleNamespace(job=self.job, _started_clock=100., check=Mock())
        self.producers = {}
        self.s = SimpleNamespace(directory=self.account, get=lambda identity: self.producers[identity], integrity=Mock())
        self.enterContext(patch.object(video.time, "clock_gettime", return_value=100.))
        self.mj = ModuleType("mujoco")
        self.mj.__version__ = "fake-mujoco"
        self.mj.MjModel = SimpleNamespace(from_xml_string=Mock(side_effect=FakeModel))
        self.mj.MjData = FakeData
        self.mj.MjvCamera = lambda: SimpleNamespace(lookat=np.zeros(3))
        self.mj.MjvOption = lambda: SimpleNamespace(sitegroup=np.ones(6))
        self.mj.mj_kinematics = Mock(side_effect=self.kinematics)
        self.mj.mj_camlight = Mock()
        self.renderers = []

        def renderer(*args, **kwargs):
            result = FakeRenderer(*args, **kwargs)
            self.renderers.append(result)
            return result

        self.mj.Renderer = Mock(side_effect=renderer)
        self.enterContext(patch.dict(sys.modules, {"mujoco": self.mj}))
        original_import = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("jax", "warp", "torch", "boulder_v1", "OpenGL") or name == "scripts.stage1_worker":
                raise AssertionError("No application/GPU/inference import: " + name)
            return original_import(name, *args, **kwargs)

        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded))
        self.popen = self.enterContext(patch.object(video.subprocess, "Popen", side_effect=AssertionError("No real encoder")))
        self.query = self.enterContext(patch.object(video.subprocess, "run", side_effect=AssertionError("No real FFmpeg/FFprobe")))
        self.gpu = self.gpu_arrays()
        self.metrics = {arm: [dict(start_id=name, completed_horizon=True, actual_duration_s=6.)
                             for name in ("start-0", "start-1")] for arm in ("zero", "ppo")}
        self.write_gpu()

    @staticmethod
    def kinematics(model, data):
        # Fake geometry calculation, not a backend or physics operation.
        data.geom_xpos[:] = [10000., 10000., 10000.]
        data.geom_xpos[1] = data.qpos[:3]
        data.geom_xpos[2] = data.qpos[:3] + [0., 0., 1.]

    @staticmethod
    def gpu_arrays():
        arrays = dict(time_s=np.arange(301) * .02, start_ids=np.array(["start-0", "start-1"]))
        for arm in ("zero", "ppo"):
            for field, width in video.FIELDS.items():
                value = np.zeros((301, 2, 2 if width is None else width))
                if field == "qpos":
                    value[..., 3] = 1.
                    value[:, 0, 0] = np.arange(301) * .001
                    value[:, 1, 0] = np.arange(301) * (.002 if arm == "zero" else -.003)
                arrays[arm + "_" + field] = value
            arrays[arm + "_done"] = np.zeros((301, 2), dtype=bool)
            arrays[arm + "_done"][-1] = True
            arrays[arm + "_failure"] = np.zeros((301, 2), dtype=np.int32)
        return arrays

    def seal(self, identity, mode):
        directory = self.account / identity
        self.producers[identity] = dict(id=identity, state="succeeded", config=dict(mode=mode), output=str(directory),
                                        details=dict(files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                            for p in directory.iterdir()}))
        return directory

    def write_gpu(self):
        directory = self.account / self.c["trace_job"]
        directory.mkdir(exist_ok=True)
        (directory / "model.xml").write_text("<mujoco><worldbody/><equality><weld/><weld/></equality></mujoco>")
        np.savez(directory / "traces.npz", **self.gpu)
        (directory / "evaluation.json").write_text(json.dumps(dict(arms=self.metrics)))
        return self.seal(self.c["trace_job"], "gpu_eval")

    def write_native(self, pose="start-1", end=8.5, valid=True):
        self.c["bank_job"] = "c" * 32
        directory = self.account / self.c["bank_job"]
        directory.mkdir(exist_ok=True)
        (directory / "model.xml").write_text('<mujoco model="native"><worldbody/><equality><weld/><weld/></equality></mujoco>')
        times = np.arange(round(end * 50) + 1) * .02
        arrays = dict(time_s=times)
        for field, width in video.FIELDS.items():
            arrays[field] = np.zeros((len(times), 2 if width is None else width))
        arrays["qpos"][:, 3] = 1.
        arrays["qpos"][:, 0] = 10. + times
        np.savez(directory / "native-trace.npz", **arrays)
        (directory / "qualification.json").write_text(json.dumps(dict(pose_id=pose, physical_valid=valid)))
        return self.seal(self.c["bank_job"], "native_qual")

    def mock_tools(self):
        binary = self.root / "binaries"
        binary.mkdir()
        for name in ("ffmpeg", "ffprobe"):
            (binary / name).write_bytes(b"mock executable, never execute")
        package = ModuleType("imageio_ffmpeg")
        package.__file__ = str(self.root / "__init__.py")
        package.__version__ = "fake-imageio-ffmpeg"
        definitions = ModuleType("imageio_ffmpeg._definitions")
        definitions.FNAME_PER_PLATFORM = {"mock": "ffmpeg"}
        definitions.get_platform = lambda: "mock"
        self.enterContext(patch.dict(sys.modules, {"imageio_ffmpeg": package, "imageio_ffmpeg._definitions": definitions}))
        self.enterContext(patch.object(video.shutil, "which", return_value=str(binary / "ffprobe")))
        self.children, self.events = [], []

        def spawn(command, **kwargs):
            self.assertFalse(any(p.poll() is None for p in self.children), "only one application child")
            process = SimpleNamespace(args=command, returncode=None, writes=0)
            process.stdin = SimpleNamespace(closed=False)

            def write(value):
                self.assertFalse(process.stdin.closed)
                width, height = map(int, command[command.index("-s") + 1].split("x"))
                self.assertEqual(len(value), width * height * 3)
                process.writes += 1

            def close():
                process.stdin.closed = True

            def wait(timeout):
                self.assertLessEqual(timeout, 2.)
                self.assertTrue(process.stdin.closed)
                if process.returncode is None:
                    process.returncode = 0
                    self.events.append(("encoder_closed", command[-1]))
                return process.returncode

            process.stdin.write, process.stdin.close = write, close
            process.wait = wait
            process.poll = lambda: process.returncode
            process.kill = lambda: setattr(process, "returncode", -9)
            self.children.append(process)
            self.events.append(("encoder", command[-1]))
            return process

        def query(command, **kwargs):
            self.assertFalse(any(p.poll() is None for p in self.children), "query must follow encoder close/reap")
            self.assertEqual(kwargs["timeout"], 2.)
            if "-version" in command:
                self.events.append(("version", command[0]))
                return SimpleNamespace(stdout="mock tool version 1\n")
            process = next(p for p in self.children if p.args[-1] == command[-1])
            width, height = map(int, process.args[process.args.index("-s") + 1].split("x"))
            stream = dict(codec_name="h264", pix_fmt="yuv420p", width=width, height=height,
                          avg_frame_rate="30/1", r_frame_rate="30/1", nb_read_frames=str(process.writes),
                          duration=str(process.writes / 30))
            self.events.append(("probe", command[-1]))
            return SimpleNamespace(stdout=json.dumps(dict(streams=[stream])))

        self.popen.side_effect, self.query.side_effect = spawn, query

        def frames(mujoco, panels, camera, cursors, budget, **kwargs):
            image = np.zeros((540, 480 * len(panels), 3), dtype=np.uint8)
            for _ in cursors:
                yield image

        self.enterContext(patch.object(video, "_frames", side_effect=frames))

    def run_video(self):
        result = video.run(self.c, self.budget, self.output, self.s)
        self.assertEqual(list(self.output.iterdir()), [], "mock export must not create real artifacts")
        return result

    def test_two_gpu_panels_valid_learned_and_sequential_single_thread_children(self):
        self.mock_tools()
        report = self.run_video()
        self.assertTrue(report["complete"])
        self.assertEqual(set(report["artifacts"]), {"comparison.mp4", "learned-only.mp4"})
        self.assertEqual(report["artifacts"]["comparison.mp4"]["resolution"], [960, 540])
        self.assertEqual(report["artifacts"]["learned-only.mp4"]["resolution"], [480, 540])
        self.assertEqual(report["artifacts"]["comparison.mp4"]["frame_count"], 181)
        self.assertEqual(report["candidate"], 1)
        self.assertEqual(report["start_id"], "start-1")
        self.assertEqual(report["physics_steps_executed"], 0)
        self.assertFalse(report["forces_recomputed"])
        self.assertTrue(any("scripted stance prior" in text for text in report["limitations"]))
        self.assertEqual(report["input_sha256"], {str(self.account / self.c["trace_job"] / k): v
                                                for k, v in self.producers[self.c["trace_job"]]["details"]["files"].items()})
        self.s.integrity.assert_called_once_with(self.job)
        self.assertEqual(len(self.renderers), 1, "reuse GPU model/renderer for both arms")
        self.assertTrue(all(r.closed and r.render_count == 0 for r in self.renderers))
        self.assertEqual([event[0] for event in self.events], ["version", "version", "encoder", "encoder_closed", "probe",
                                                             "encoder", "encoder_closed", "probe"])
        self.assertEqual(len(report["commands"]), 6)
        for process in self.children:
            command = process.args
            self.assertEqual([command[i + 1] for i, value in enumerate(command) if value == "-threads"], ["1", "1"])
            self.assertEqual(process.writes, 181)
        self.assertEqual(report["versions"]["imageio_ffmpeg"], "fake-imageio-ffmpeg")

    def test_matched_native_uses_scored_window_shared_union_camera_and_three_panels(self):
        self.write_native()
        self.mock_tools()
        report = self.run_video()
        self.assertEqual([p["name"] for p in report["panels"]], ["zero", "ppo", "native"])
        self.assertEqual(report["artifacts"]["comparison.mp4"]["resolution"], [1440, 540])
        native = report["panels"][-1]
        self.assertEqual(native["recorded_time_s"][0], 2.5)
        self.assertEqual(native["recorded_time_s"][-1], 8.5)
        self.assertEqual(native["recorded_indices"][0], 125)
        self.assertEqual(native["recorded_indices"][-1], 425)
        self.assertTrue(native["qualified"])
        self.assertTrue(all(t <= cursor + 2.5 for t, cursor in zip(native["recorded_time_s"], report["frame_cursor_s"])))
        self.assertIn("NOT bit-matched", report["native_comparison"])
        self.assertGreater(report["camera"]["maximum_world_m"][0], 18.)
        self.assertLess(report["camera"]["minimum_world_m"][0], -1.)
        self.assertEqual(report["camera"]["azimuth_deg"], 135.)
        self.assertEqual(report["camera"]["wall_display"], "visible")
        self.assertLess(report["camera"]["distance_m"], 100., "exclude huge environment geometry")
        self.assertEqual(len(self.renderers), 2)
        self.assertEqual([r.model.vis.global_.fovy for r in self.renderers], [45., 45.])
        self.assertEqual(len(report["input_sha256"]), 6)

    def test_mismatched_native_is_never_a_hybrid_comparison(self):
        self.write_native(pose="different-start")
        self.mock_tools()
        report = self.run_video()
        self.assertEqual(len(report["panels"]), 2)
        self.assertIn("differs", report["native_comparison"])
        self.assertEqual(len(self.renderers), 1)
        self.assertNotIn("native", [p["name"] for p in report["panels"]])

    def test_native_short_scored_failure_is_invalid_and_freezes_actual_end(self):
        self.write_native(end=3., valid=False)
        self.mock_tools()
        report = self.run_video()
        native = report["panels"][-1]
        self.assertEqual(native["name"], "native")
        self.assertFalse(native["qualified"])
        self.assertEqual(native["recorded_time_s"][-1], 3.)
        self.assertEqual(report["frame_cursor_s"][-1], 6.)
        self.assertEqual(native["time_offset_s"], 2.5)
        self.assertEqual(report["artifacts"]["comparison.mp4"]["resolution"], [1440, 540])

    def test_native_preparation_failure_is_not_presented_as_a_scored_comparison(self):
        self.write_native(end=2., valid=False)
        self.mock_tools()
        report = self.run_video()
        self.assertEqual(len(report["panels"]), 2)
        self.assertIn("preparation", report["native_comparison"])

    def test_native_trace_shapes_and_qualification_are_validated_even_when_ids_differ(self):
        directory = self.write_native(pose="different-start")
        native = {"time_s": np.array([0., 2.5, 8.5]), "qpos": np.zeros((3, 31)),
                  "qvel": np.zeros((3, 31)), "ctrl": np.zeros((3, 25)), "eq_active": np.zeros((3, 2))}
        np.savez(directory / "native-trace.npz", **native)
        self.seal(self.c["bank_job"], "native_qual")
        with self.assertRaisesRegex(ValueError, "qpos"):
            self.run_video()
        self.write_native()
        (directory / "qualification.json").write_text(json.dumps(dict(pose_id="start-1", physical_valid="yes")))
        self.seal(self.c["bank_job"], "native_qual")
        with self.assertRaisesRegex(ValueError, "qualification"):
            self.run_video()
        self.mj.Renderer.assert_not_called()

    def test_failed_policy_stays_invalid_and_frozen_without_learned_video(self):
        terminal = 4
        for field in video.FIELDS:
            self.gpu["ppo_" + field][terminal:, 1] = self.gpu["ppo_" + field][terminal, 1]
        self.gpu["ppo_done"][terminal:, 1] = True
        self.gpu["ppo_failure"][terminal:, 1] = 13
        self.metrics["ppo"][1].update(completed_horizon=False, actual_duration_s=.08)
        self.write_gpu()
        self.mock_tools()
        report = self.run_video()
        self.assertTrue(report["complete"], "an invalid comparison is still a completed export")
        self.assertFalse(report["learned_only_eligible"])
        self.assertEqual(set(report["artifacts"]), {"comparison.mp4"})
        panel = report["panels"][1]
        self.assertEqual(panel["recorded_indices"][-1], terminal)
        self.assertEqual(panel["recorded_time_s"][-1], .08)
        selected = {key: self.gpu["ppo_" + key][:, 1] for key in (*video.FIELDS, "failure")}
        selected["time_s"] = self.gpu["time_s"]
        headers = video._headers(dict(name="ppo", title="GPU PPO POLICY", arrays=selected,
                                      offset=0., last=terminal, qualified=False), 6., terminal, False)
        self.assertIn("INVALID", headers[0])
        self.assertIn("FROZEN FAILURE 13", headers[1])

    def test_single_initial_failure_sample_still_exports_honest_invalid_comparison(self):
        self.gpu = {key: value if key == "start_ids" else value[:1] for key, value in self.gpu.items()}
        self.gpu["ppo_done"][:] = True
        self.gpu["ppo_failure"][:] = 13
        for arm in self.metrics:
            for metrics in self.metrics[arm]:
                metrics.update(completed_horizon=False, actual_duration_s=0.)
        self.write_gpu()
        self.mock_tools()
        report = self.run_video()
        self.assertTrue(report["complete"])
        self.assertEqual(set(report["artifacts"]), {"comparison.mp4"})
        self.assertEqual(report["panels"][1]["recorded_indices"], [0] * 181)
        self.assertEqual(report["panels"][1]["recorded_time_s"], [0.] * 181)

    def test_completed_flag_alone_cannot_qualify_short_abort_or_invalid_policy(self):
        arrays = {field: self.gpu["ppo_" + field][:, 1] for field in (*video.FIELDS, "done", "failure")}
        arrays["time_s"] = self.gpu["time_s"]
        for metrics in (dict(completed_horizon=False), dict(completed_horizon=True, physical_valid=False),
                        dict(completed_horizon=True, operational_abort=True), dict(completed_horizon=True, actual_duration_s=5.98),
                        dict(completed_horizon=True, success=False), dict(completed_horizon=True, failure=13)):
            with self.subTest(metrics=metrics):
                self.assertFalse(video._qualified(metrics, arrays))
        short = {key: value[:-1] for key, value in arrays.items()}
        self.assertFalse(video._qualified(dict(completed_horizon=True), short))

    def test_literal_past_hold_no_epsilon_no_interpolation_and_final_endpoint(self):
        times = np.array([0., .02, .04, .06])
        cursor = np.array([0., 1 / 30, np.nextafter(.04, 0.), .04, .06, 6.])
        selected = video._past_indices(times, cursor)
        np.testing.assert_array_equal(selected, [0, 1, 1, 2, 3, 3])
        self.assertTrue(np.all(times[selected] <= cursor))
        self.gpu["time_s"] = self.gpu["time_s"].astype(np.float32)
        self.gpu["time_s"][-1] = np.nextafter(np.float32(6.), np.float32(7.))
        self.write_gpu()
        self.mock_tools()
        report = self.run_video()
        self.assertEqual(report["panels"][1]["recorded_indices"][-1], 300)
        self.assertEqual(report["panels"][1]["recorded_time_s"][-1], report["frame_cursor_s"][-1])
        for panel in report["panels"]:
            self.assertTrue(all(t <= c for t, c in zip(panel["recorded_time_s"], report["frame_cursor_s"])))

    def test_trace_rejects_wrong_shapes_nonfinite_bad_clock_flags_and_nonunit_pose(self):
        cases = {
            "wrong qpos width": ("ppo_qpos", np.zeros((301, 2, 31))),
            "wrong eq width": ("zero_eq_active", np.zeros((301, 2, 3))),
            "world axis": ("ppo_qvel", np.zeros((301, 31))),
            "NaN ctrl": ("zero_ctrl", np.full((301, 2, 25), np.nan)),
            "clock gap": ("time_s", np.arange(301) * .021),
            "clock reset": ("time_s", np.zeros(301)),
            "non-string ids": ("start_ids", np.array([0, 1])),
            "empty ids": ("start_ids", np.array(["start-0", ""])),
            "nonunit pose": ("ppo_qpos", np.zeros((301, 2, 32))),
            "nonboolean eq": ("ppo_eq_active", np.full((301, 2, 2), .5)),
            "noninteger failure": ("ppo_failure", np.zeros((301, 2))),
            "negative failure": ("ppo_failure", np.full((301, 2), -1, dtype=int)),
        }
        for label, (key, value) in cases.items():
            with self.subTest(label=label):
                original = self.gpu[key]
                self.gpu[key] = value
                directory = self.write_gpu()
                with self.assertRaises(ValueError):
                    video._trace(directory / "traces.npz", 2, self.budget)
                self.gpu[key] = original
        directory = self.write_gpu()
        del self.gpu["ppo_ctrl"]
        self.write_gpu()
        with self.assertRaisesRegex(ValueError, "Missing"):
            video._trace(directory / "traces.npz", 2, self.budget)
        self.mj.MjModel.from_xml_string.assert_not_called()
        self.popen.assert_not_called()

    def test_done_resets_and_changed_postfailure_states_are_rejected_not_replayed(self):
        self.gpu["ppo_done"][5:10, 0] = True
        directory = self.write_gpu()
        with self.assertRaisesRegex(ValueError, "reset"):
            video._trace(directory / "traces.npz", 2, self.budget)
        self.gpu["ppo_done"][5:, 0] = True
        self.gpu["ppo_failure"][5:, 0] = 13
        self.write_gpu()
        with self.assertRaisesRegex(ValueError, "post-terminal"):
            video._trace(directory / "traces.npz", 2, self.budget)

    def test_metrics_world_shape_identity_and_candidate_validate_before_gl(self):
        for change in (lambda: self.c.update(candidate=2), lambda: self.c.update(candidate=True),
                       lambda: self.metrics["ppo"].pop(),
                       lambda: self.metrics["zero"][0].update(start_id="wrong"),
                       lambda: self.metrics["ppo"][1].update(completed_horizon=1)):
            self.c["candidate"] = 1
            self.metrics = {arm: [dict(start_id=name, completed_horizon=True) for name in ("start-0", "start-1")]
                            for arm in ("zero", "ppo")}
            change()
            self.write_gpu()
            with self.assertRaises(ValueError):
                self.run_video()
        self.mj.MjModel.from_xml_string.assert_not_called()
        self.mj.Renderer.assert_not_called()

    def test_required_sealed_files_same_account_mode_and_alias_validation(self):
        parent = self.producers[self.c["trace_job"]]
        for key, value in (("state", "running"), ("output", str(self.root)), ("config", dict(mode="gpu_train"))):
            original = parent[key]
            parent[key] = value
            with self.assertRaisesRegex(ValueError, "same-account"):
                self.run_video()
            parent[key] = original
        digest = parent["details"]["files"].pop("traces.npz")
        with self.assertRaisesRegex(ValueError, "sealed inventory"):
            self.run_video()
        parent["details"]["files"]["traces.npz"] = digest
        target = self.account / self.c["trace_job"] / "traces.npz"
        target.unlink()
        target.symlink_to(self.account / self.c["trace_job"] / "model.xml")
        with self.assertRaisesRegex(ValueError, "canonical regular"):
            self.run_video()
        self.mj.Renderer.assert_not_called()

    def test_integrity_failure_external_mjcf_and_compiled_dimensions_fail_closed(self):
        self.s.integrity.side_effect = RuntimeError("sealed hash mismatch")
        with self.assertRaisesRegex(RuntimeError, "sealed hash"):
            self.run_video()
        self.s.integrity.side_effect = None
        directory = self.account / self.c["trace_job"]
        (directory / "model.xml").write_text('<mujoco><include file="other.xml"/></mujoco>')
        self.seal(self.c["trace_job"], "gpu_eval")
        with self.assertRaisesRegex(ValueError, "standalone"):
            self.run_video()
        self.write_gpu()
        wrong = FakeModel()
        wrong.nq = 33
        self.mj.MjModel.from_xml_string.side_effect = None
        self.mj.MjModel.from_xml_string.return_value = wrong
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.run_video()
        self.mj.Renderer.assert_not_called()
        self.popen.assert_not_called()

    def test_cooperative_stop_before_work_and_hard_stop_propagates_without_queries(self):
        with patch.object(video.time, "clock_gettime", return_value=286.):
            report = self.run_video()
        self.assertFalse(report["complete"])
        self.assertIn("headroom", report["stop_reason"])
        self.s.integrity.assert_not_called()
        self.budget.check.side_effect = RuntimeError("hard stop")
        with self.assertRaisesRegex(RuntimeError, "hard stop"):
            self.run_video()
        self.mj.Renderer.assert_not_called()
        self.query.assert_not_called()

    def test_stop_during_encoder_kills_child_and_skips_probe_and_second_video(self):
        self.mock_tools()
        original = video._check

        def check(budget):
            if self.children and self.children[0].writes == 2:
                raise video._Stopped("cooperative encoder headroom")
            original(budget)

        with patch.object(video, "_check", side_effect=check):
            report = self.run_video()
        self.assertFalse(report["complete"])
        self.assertEqual(report["artifacts"], {})
        self.assertEqual(len(self.children), 1)
        self.assertEqual(self.children[0].returncode, -9)
        self.assertNotIn("probe", [e[0] for e in self.events])
        self.assertTrue(all(r.closed for r in self.renderers))

    def test_hard_stop_during_encoder_only_cleans_up_without_probe_or_rehash(self):
        self.mock_tools()
        original = video._check

        def check(budget):
            if self.children and self.children[0].writes == 2:
                raise RuntimeError("hard runtime stop")
            original(budget)

        with patch.object(video, "_check", side_effect=check):
            with self.assertRaisesRegex(RuntimeError, "hard runtime stop"):
                self.run_video()
        self.assertEqual(len(self.children), 1)
        self.assertEqual(self.children[0].returncode, -9)
        self.assertNotIn("probe", [e[0] for e in self.events])
        self.s.integrity.assert_called_once()
        self.assertTrue(all(r.closed for r in self.renderers))

    def test_ffprobe_rejects_wrong_count_duration_rate_and_resolution(self):
        stream = dict(codec_name="h264", pix_fmt="yuv420p", width=960, height=540,
                      avg_frame_rate="30/1", r_frame_rate="30/1", nb_read_frames="181", duration=str(181 / 30))
        report = dict(commands=[])
        for key, value in (("nb_read_frames", "180"), ("duration", "6"), ("avg_frame_rate", "25/1"),
                           ("width", 1440), ("codec_name", "mpeg4"), ("pix_fmt", "rgb24")):
            self.query.side_effect = None
            self.query.return_value = SimpleNamespace(stdout=json.dumps(dict(streams=[stream | {key: value}])))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "verification"):
                video._probe(self.output / "mock.mp4", 960, 181, "fake-ffprobe", self.budget, report)

    def test_query_timeout_default_two_and_opt_in_ten_forward_without_command_or_report_changes(self):
        self.mock_tools()
        stream = dict(codec_name="h264", pix_fmt="yuv420p", width=960, height=540,
            avg_frame_rate="30/1", r_frame_rate="30/1", nb_read_frames="181", duration=str(181 / 30))
        timeouts = []
        def query(command, **kwargs):
            timeouts.append(kwargs["timeout"])
            self.assertEqual(kwargs, dict(check=True, capture_output=True, text=True, timeout=kwargs["timeout"]))
            return SimpleNamespace(stdout="fake version\n" if "-version" in command else json.dumps(dict(streams=[stream])))
        self.query.side_effect = query
        baseline = None
        for options in ({}, dict(query_timeout_s=2.), dict(query_timeout_s=10.),
                dict(query_timeout_s=10), dict(query_timeout_s=.01)):
            with self.subTest(options=options):
                timeouts.clear()
                report = dict(commands=[])
                _, probe = video._tools(self.budget, report, **options)
                artifact = video._probe(self.output / "mock.mp4", 960, 181, probe, self.budget, report, **options)
                self.assertEqual(timeouts, [options.get("query_timeout_s", 2.)] * 3)
                if baseline is None:
                    baseline = report, artifact
                self.assertEqual((report, artifact), baseline)
        self.popen.assert_not_called()

    def test_invalid_query_timeouts_fail_before_any_subprocess(self):
        for timeout in (0, -1., 10.001, float("nan"), float("inf"), float("-inf"), True, False, None, "10"):
            for helper in ("tools", "probe"):
                with self.subTest(timeout=timeout, helper=helper):
                    report = dict(commands=[])
                    with self.assertRaisesRegex(ValueError, "query_timeout_s"):
                        if helper == "tools":
                            video._tools(self.budget, report, query_timeout_s=timeout)
                        else:
                            video._probe(self.output / "mock.mp4", 960, 181, "fake-ffprobe", self.budget, report,
                                query_timeout_s=timeout)
                    self.assertEqual(report, dict(commands=[]))
                    self.query.assert_not_called()
                    self.popen.assert_not_called()

    def test_opt_in_query_timeout_never_bypasses_worker_hard_stop(self):
        self.budget.check.side_effect = RuntimeError("hard worker stop")
        with self.assertRaisesRegex(RuntimeError, "hard worker stop"):
            video._tools(self.budget, dict(commands=[]), query_timeout_s=10.)
        with self.assertRaisesRegex(RuntimeError, "hard worker stop"):
            video._probe(self.output / "mock.mp4", 960, 181, "fake-ffprobe", self.budget, dict(commands=[]),
                query_timeout_s=10.)
        self.query.assert_not_called()
        self.popen.assert_not_called()

    def test_copy_and_camera_preserve_literal_states_ignore_forces_and_union_all_poses(self):
        model = FakeModel()
        panels = []
        for xs in ((0., 4., 0.), (-3., -1.)):
            count = len(xs)
            arrays = {field: np.full((count, 2 if width is None else width), i + .25)
                      for i, (field, width) in enumerate(video.FIELDS.items())}
            arrays["qpos"][:, :3] = 0.
            arrays["qpos"][:, 0] = xs
            arrays["time_s"] = np.arange(count) * .02
            panels.append(dict(model=model, data=FakeData(model), arrays=arrays))
        before = {key: value.copy() for key, value in panels[0]["arrays"].items()}
        video._copy_state(self.mj, panels[0], 1)
        for field in video.FIELDS:
            np.testing.assert_array_equal(getattr(panels[0]["data"], field), before[field][1])
        self.assertEqual(panels[0]["data"].time, .02)
        camera = video._camera(self.mj, panels, self.budget)
        self.assertEqual(camera["minimum_world_m"], [-3.25, -.25, -.25])
        self.assertEqual(camera["maximum_world_m"], [4.25, .25, 1.125])
        np.testing.assert_array_equal(camera["lookat_world_m"], [.5, 0., .4375])
        for key, value in before.items():
            np.testing.assert_array_equal(panels[0]["arrays"][key], value)
        for panel in panels:
            self.assertTrue(np.all(panel["data"].qfrc_applied == 77.))
            self.assertTrue(np.all(panel["data"].xfrc_applied == 88.))
            self.assertTrue(np.all(panel["data"].qacc == 99.))
        self.mj.mj_camlight.assert_called()

    def test_readonly_tool_hardlinks_do_not_relax_writable_evidence(self):
        source = self.root / "tool"
        source.write_bytes(b"synthetic installed binary; never execute")
        linked = self.root / "tool-linked"
        os.link(source, linked)
        with self.assertRaises(ValueError):
            video._regular(linked)
        self.assertEqual(video._regular(linked, single_link=False), linked)

    def test_composition_has_480_square_scenes_separate_headers_and_no_wall_alpha_edit(self):
        texts = []

        class Image:
            def __init__(self, pixels):
                self.pixels = pixels

            def paste(self, image, origin):
                x, y = origin
                self.pixels[y:y + image.pixels.shape[0], x:x + image.pixels.shape[1]] = image.pixels

            def __array__(self, dtype=None, copy=None):
                return np.asarray(self.pixels, dtype=dtype)

        image_module = SimpleNamespace(new=lambda mode, size, color: Image(np.full((size[1], size[0], 3), color, dtype=np.uint8)),
                                       fromarray=Image)
        pil = ModuleType("PIL")
        pil.Image, pil.ImageDraw, pil.ImageFont = image_module, SimpleNamespace(
            Draw=lambda image: SimpleNamespace(text=lambda xy, text, **kwargs: texts.append((xy, text)))), SimpleNamespace(load_default=lambda: None)
        arrays = {field: self.gpu["ppo_" + field][:, 1] for field in (*video.FIELDS, "failure")}
        arrays["time_s"] = self.gpu["time_s"]
        model = FakeModel()
        alpha = model.geom_rgba.copy()
        panel = dict(model=model, data=FakeData(model), arrays=arrays, indices=[0], renderer=FakeRenderer(model, width=480, height=480),
                     name="ppo", title="GPU PPO POLICY", offset=0., last=300, qualified=True)
        camera = dict(lookat_world_m=[0., 0., 0.], distance_m=4., azimuth_deg=135., elevation_deg=-8.)
        with patch.dict(sys.modules, {"PIL": pil}):
            frame, = video._frames(self.mj, [panel, panel], camera, [0.], self.budget, matched_native=True)
        self.assertEqual(frame.shape, (540, 960, 3))
        self.assertTrue(np.all(frame[60:] == 123))
        self.assertEqual(len(texts), 6)
        self.assertTrue(all(xy[1] < 60 for xy, _ in texts))
        self.assertTrue(any("NOT bit-matched" in text for _, text in texts))
        np.testing.assert_array_equal(model.geom_rgba, alpha)


if __name__ == "__main__":
    unittest.main()
