"""Synthetic CPU-only REST display checks; never start GL, physics or tools."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import rest_video, stage1_video as video
from tests import test_stage1_video as legacy


class DisplayModel(legacy.FakeModel):
    def geom(self, index):
        return SimpleNamespace(name=("wall_main", "actor_torso", "actor_head")[index])


class RestVideoTests(unittest.TestCase):
    seal = legacy.Stage1VideoTests.seal
    mock_tools = legacy.Stage1VideoTests.mock_tools
    kinematics = staticmethod(legacy.Stage1VideoTests.kinematics)

    def setUp(self):
        self.metadata = dict(evaluation_scope="independent_final_test", excluded_test_start_ids=[],
                             policy_source="d" * 32, checkpoint="checkpoint-0000000016",
                             optimizer_updates=0, stats_adaptation=False, perturb=False,
                             contracts=dict(fixture="symmetric", controller_spec=dict(
                                 action_mode="posture2", feedforward_mode="measured", action_scale=.25)))
        legacy.Stage1VideoTests.setUp(self)
        self.c.update(variant=1, fixture="symmetric")
        for arm in self.metrics.values():
            for row in arm:
                row.update(actual_duration_s=10., duration_s=10., physical_valid=True,
                           goal_region=True, valid_contact_s=10., stable_s=10., readiness_s=.5,
                           success=True, failure=0, operational_abort=False)
        self.write_gpu()
        self.mj.MjModel.from_xml_string.side_effect = DisplayModel
        for name in ("mj_forward", "mj_step", "mj_inverse", "mj_fwdPosition", "mj_fwdVelocity"):
            setattr(self.mj, name, Mock(side_effect=AssertionError("No dynamics/forces: " + name)))

    @staticmethod
    def gpu_arrays():
        arrays = dict(time_s=np.arange(501) * .02, start_ids=np.array(["start-0", "start-1"]))
        for arm in ("zero", "ppo"):
            for field, width in video.FIELDS.items():
                value = np.zeros((501, 2, 2 if width is None else width))
                if field == "qpos":
                    value[..., 3] = 1.
                    value[:, 1, 0] = np.arange(501) * (.002 if arm == "zero" else -.003)
                arrays[arm + "_" + field] = value
            arrays[arm + "_done"] = np.zeros((501, 2), dtype=bool)
            arrays[arm + "_done"][-1] = True
            arrays[arm + "_failure"] = np.zeros((501, 2), dtype=np.int32)
        # Unknown extras are not even loaded, including object arrays.
        arrays["ppo_policy_actions"] = np.array([object()], dtype=object)
        return arrays

    def write_gpu(self):
        directory = legacy.Stage1VideoTests.write_gpu(self)
        (directory / "evaluation.json").write_text(json.dumps(self.metadata | dict(arms=self.metrics)))
        return self.seal(self.c["trace_job"], "gpu_eval")

    def write_native(self, **changes):
        directory = legacy.Stage1VideoTests.write_native(self, end=12.5)
        (directory / "model.xml").write_bytes((self.account / self.c["trace_job"] / "model.xml").read_bytes())
        row = dict(pose_id="start-1", physical_valid=True, fixture="symmetric",
                   controller=self.metadata["contracts"]["controller_spec"])
        (directory / "qualification.json").write_text(json.dumps(row | changes))
        return self.seal(self.c["bank_job"], "native_qual")

    def run_video(self):
        result = rest_video.run(self.c, self.budget, self.output, self.s)
        self.assertEqual(list(self.output.iterdir()), [], "mock export must not write artifacts/result.json")
        for name in ("mj_forward", "mj_step", "mj_inverse", "mj_fwdPosition", "mj_fwdVelocity"):
            getattr(self.mj, name).assert_not_called()
        return result

    def test_two_views_same_job_501_samples_shared_camera_sequential_tools_and_metadata(self):
        self.mock_tools()
        before = (self.account / self.c["trace_job"] / "model.xml").read_bytes()
        report = self.run_video()
        self.assertTrue(report["complete"])
        self.assertEqual(report["mode"], "video_export")
        self.assertEqual(report["horizon_s"], 10.)
        self.assertEqual(video.HORIZON, 6.)
        self.assertEqual(report["candidate"], 1)
        self.assertEqual(report["variant"], 1)
        self.assertEqual(report["evaluation_scope"], "independent_final_test")
        self.assertEqual(report["evaluation_metadata"], self.metadata)
        self.assertFalse(report["stats_adaptation"])
        self.assertEqual(report["actor_calls"], 0)
        self.assertEqual(report["optimizer_calls"], 0)
        self.assertEqual(report["physics_steps_executed"], 0)
        self.assertFalse(report["forces_recomputed"])
        self.assertEqual(set(report["artifacts"]), {
            "front-comparison.mp4", "side-comparison.mp4", "front-learned-only.mp4", "side-learned-only.mp4"})
        for name, artifact in report["artifacts"].items():
            self.assertEqual(Path(artifact["path"]), self.output / name)
            self.assertEqual(artifact["frame_count"], 301)
            self.assertEqual(artifact["encoded_duration_s"], 301 / 30)
        for view, azimuth in (("front", 315.), ("side", 0.)):
            result = report["views"][view]
            self.assertEqual(result["camera"]["azimuth_deg"], azimuth)
            self.assertEqual(result["frame_cursor_s"][-1], 10.)
            self.assertEqual(result["panels"][1]["recorded_indices"][-1], 500)
            for panel in result["panels"]:
                self.assertTrue(all(t <= c for t, c in zip(panel["recorded_time_s"], result["frame_cursor_s"])))
        calls = video._frames.call_args_list
        self.assertIs(calls[0].args[2], calls[1].args[2], "comparison and learned-only share camera")
        self.assertIs(calls[2].args[2], calls[3].args[2])
        self.assertEqual(report["views"]["front"]["hidden_geoms"], ["wall_main"])
        self.assertEqual(report["views"]["side"]["camera"]["wall_display"], "visible")
        self.assertEqual([r.model.geom_rgba[0, 3] for r in self.renderers], [0., 1.])
        self.assertTrue(all(r.closed for r in self.renderers))
        self.assertEqual((self.account / self.c["trace_job"] / "model.xml").read_bytes(), before)
        self.assertEqual(len(report["tool_sha256"]), 2)
        self.assertEqual(report["versions"]["mujoco"], "fake-mujoco")
        self.assertEqual(len(self.children), 4)
        self.assertEqual([event[0] for event in self.events],
                         ["version", "version", "encoder", "encoder_closed", "probe", "encoder", "encoder_closed", "probe"] * 2)
        for process in self.children:
            self.assertEqual([process.args[i + 1] for i, value in enumerate(process.args) if value == "-threads"], ["1", "1"])
        self.assertEqual(self.s.integrity.call_count, 2)

    def test_goal_missed_zero_is_stable_not_physically_invalid_and_header_labels_wall(self):
        self.metrics["zero"][1].update(completed_horizon=False, physical_valid=False, success=False,
                                       failure=14, goal_region=False)
        self.gpu["zero_failure"][-1, 1] = 14
        self.write_gpu()
        self.mock_tools()
        report = self.run_video()
        for result in report["views"].values():
            self.assertEqual(result["panels"][0]["status"], "STABLE / REST GOAL MISSED")
            self.assertFalse(result["panels"][0]["qualified"])
        panel = video._frames.call_args_list[0].args[1][0]
        headers = video._headers(panel, 10., 500, False, 10.)
        self.assertIn("STABLE / REST GOAL MISSED", headers[0])
        self.assertNotIn("INVALID", headers[0])
        self.assertIn("WALL HIDDEN (DISPLAY ONLY)", headers[2])

    def test_goal_miss_label_requires_full_healthy_hold(self):
        arrays = {field: self.gpu["zero_" + field][:, 1] for field in ("done", "failure")}
        arrays["time_s"] = self.gpu["time_s"]
        arrays["failure"][-1] = 14
        row = self.metrics["zero"][1] | dict(failure=14, goal_region=False)
        self.assertTrue(video._stable_goal_miss(row, arrays, 10.))
        self.assertTrue(video._stable_goal_miss(row | dict(duration_s=9.99964, valid_contact_s=9.99964,
                                                         stable_s=9.), arrays, 10.))
        for changes in (dict(stable_s=8.99), dict(valid_contact_s=9.98), dict(readiness_s=.49),
                        dict(duration_s=9.98), dict(actual_duration_s=9.98), dict(operational_abort=True)):
            with self.subTest(changes=changes):
                self.assertFalse(video._stable_goal_miss(row | changes, arrays, 10.))

    def test_learned_only_requires_explicit_physical_valid_full_goal_and_holds(self):
        arrays = {field: self.gpu["ppo_" + field][:, 1] for field in ("done", "failure")}
        arrays["time_s"] = self.gpu["time_s"]
        row = self.metrics["ppo"][1]
        self.assertTrue(video._qualified(row, arrays, 10.))
        self.assertTrue(video._qualified(row | dict(duration_s=9.99964, valid_contact_s=9.99964,
                                                   stable_s=9.), arrays, 10.))
        for changes in (dict(physical_valid=False), dict(goal_region=False), dict(completed_horizon=False),
                        dict(stable_s=8.99), dict(valid_contact_s=9.98), dict(readiness_s=.49),
                        dict(actual_duration_s=10. + 1.1e-6), dict(failure=14)):
            with self.subTest(changes=changes):
                self.assertFalse(video._qualified(row | changes, arrays, 10.))
        for missing in ("physical_valid", "goal_region", "duration_s", "stable_s", "readiness_s"):
            self.assertFalse(video._qualified({k: v for k, v in row.items() if k != missing}, arrays, 10.))
        self.metrics["ppo"][1]["physical_valid"] = False
        self.write_gpu()
        self.mock_tools()
        self.assertEqual(set(self.run_video()["artifacts"]), {"front-comparison.mp4", "side-comparison.mp4"})

    def test_matched_native_requires_exact_pose_model_fixture_and_actual_controller(self):
        self.write_native()
        self.mock_tools()
        report = self.run_video()
        for result in report["views"].values():
            native = result["panels"][-1]
            self.assertEqual(native["name"], "native")
            self.assertTrue(native["qualified"])
            self.assertEqual(native["recorded_time_s"][0], 2.5)
            self.assertEqual(native["recorded_time_s"][-1], 12.5)
            self.assertEqual(native["recorded_indices"][0], 125)
            self.assertEqual(native["recorded_indices"][-1], 625)
            self.assertIn("actual controller descriptor", result["native_comparison"])
            self.assertEqual(next(iter(result["artifacts"].values()))["resolution"], [1440, 540])
        self.assertEqual(len(report["input_sha256"]), 6)

    def test_native_pose_alone_or_srcref_cannot_establish_matching(self):
        self.mock_tools()
        for changes in (dict(pose_id="heldout05"), dict(fixture="asymmetric"),
                        dict(controller={}), dict(controller="NativeSrcRef"),
                        dict(controller={"source": "NativeSrcRef"}), dict(controller={"action_mode": "other"})):
            with self.subTest(changes=changes):
                self.write_native(**changes)
                report = self.run_video()
                self.assertEqual(len(report["views"]["front"]["panels"]), 2)
                self.assertIn("Omitted", report["native_comparison"])
        directory = self.write_native()
        model = directory / "model.xml"
        model.write_text(model.read_text().replace("<mujoco>", '<mujoco model="different">'))
        self.seal(self.c["bank_job"], "native_qual")
        report = self.run_video()
        self.assertEqual(len(report["views"]["side"]["panels"]), 2)
        self.assertIn("hash", report["native_comparison"])

    def test_shape_clock_and_horizon_validation_precedes_display(self):
        directory = self.account / self.c["trace_job"]
        for key, value in (("ppo_qpos", np.zeros((501, 2, 31))),
                           ("ppo_qvel", np.zeros((501, 31))), ("time_s", np.arange(501) * .0201)):
            original = self.gpu[key]
            self.gpu[key] = value
            self.write_gpu()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_video()
            self.gpu[key] = original
        self.write_gpu()
        with self.assertRaisesRegex(ValueError, "clock"):
            video._trace(directory / "traces.npz", 2, self.budget)
        self.assertEqual(video._trace(directory / "traces.npz", 2, self.budget, horizon_s=10.)["time_s"].shape, (501,))
        for horizon in (True, None, "10", .49, 30.01, float("nan"), float("inf")):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(ValueError, "horizon_s"):
                video.run(self.c, self.budget, self.output, self.s, horizon_s=horizon)
        for kwargs in (dict(view="top"), dict(artifact_prefix="../"), dict(artifact_prefix="/absolute")):
            with self.assertRaises(ValueError):
                video.run(self.c, self.budget, self.output, self.s, **kwargs)
        self.mj.MjModel.from_xml_string.assert_not_called()
        self.popen.assert_not_called()

    def test_canonical_job_output_and_producer_account_mode_are_not_overridable(self):
        nested = self.output / "front"
        nested.mkdir()
        with self.assertRaisesRegex(ValueError, "config/output"):
            rest_video.run(self.c, self.budget, nested, self.s)
        parent = self.producers[self.c["trace_job"]]
        for key, value in (("output", str(self.root)), ("state", "running"), ("config", dict(mode="gpu_train"))):
            original = parent[key]
            parent[key] = value
            with self.assertRaisesRegex(ValueError, "same-account"):
                rest_video.run(self.c, self.budget, self.output, self.s)
            parent[key] = original
        self.mj.Renderer.assert_not_called()

    def test_terminal_freeze_is_visible_and_cannot_generate_learned_only(self):
        for field in video.FIELDS:
            self.gpu["ppo_" + field][4:, 1] = self.gpu["ppo_" + field][4, 1]
        self.gpu["ppo_done"][4:, 1] = True
        self.gpu["ppo_failure"][4:, 1] = 13
        self.metrics["ppo"][1].update(completed_horizon=False, physical_valid=False, actual_duration_s=.08)
        self.write_gpu()
        self.mock_tools()
        report = self.run_video()
        for result in report["views"].values():
            self.assertEqual(result["panels"][1]["recorded_indices"][-1], 4)
        panel = video._frames.call_args_list[0].args[1][1]
        self.assertIn("FROZEN FAILURE 13", video._headers(panel, 10., 4, False, 10.)[1])
        self.assertEqual(len(self.children), 2)

    def test_headroom_stop_skips_next_view_and_second_view_stop_clears_complete(self):
        with patch.object(video.time, "clock_gettime", return_value=286.):
            report = self.run_video()
        self.assertFalse(report["complete"])
        self.assertEqual(list(report["views"]), ["front"])
        self.query.assert_not_called()
        self.mock_tools()
        original = video._check

        def check(budget):
            if len(self.renderers) == 1 and self.renderers[0].closed:
                raise video._Stopped("side headroom")
            original(budget)

        with patch.object(video, "_check", side_effect=check):
            report = self.run_video()
        self.assertFalse(report["complete"])
        self.assertEqual(report["artifacts"], {})
        self.assertEqual(list(report["views"]), ["front", "side"])
        self.assertEqual(len(self.children), 2)

    def test_opt_in_prefix_view_does_not_mutate_legacy_defaults(self):
        self.mock_tools()
        front = video.run(self.c, self.budget, self.output, self.s, horizon_s=10., view="front", artifact_prefix="front-")
        self.assertEqual(front["camera"]["azimuth_deg"], 315.)
        self.gpu = legacy.Stage1VideoTests.gpu_arrays()
        for arm in self.metrics.values():
            for row in arm:
                row.update(actual_duration_s=6., duration_s=6., stable_s=6., valid_contact_s=6.)
        self.write_gpu()
        rear = video.run(self.c, self.budget, self.output, self.s)
        self.assertEqual(rear["camera"]["azimuth_deg"], 135.)
        self.assertEqual(rear["horizon_s"], 6.)
        self.assertEqual(rear["artifacts"]["comparison.mp4"]["frame_count"], 181)
        self.assertEqual(set(rear["artifacts"]), {"comparison.mp4", "learned-only.mp4"})


if __name__ == "__main__":
    unittest.main()
