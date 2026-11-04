"""Synthetic schema/display tests only, NOT native-valid physical evidence.

Toy XML and manually assigned NPZ states exercise the renderer contract. No
native engine, controller, training, GL context or real episode is executed.
"""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import imageio.v2 as iio
import mujoco
import numpy as np
from PIL import Image

from scripts import render_skill_sequence as render


def toy_xml():
    """Match array dimensions without constructing any production fixture."""
    hinges = "".join(f'<body pos="0 0 .03"><joint name="j{i}" type="hinge"/>'
                     '<geom type="capsule" size=".02 .04"/>' for i in range(25))
    motors = "".join(f'<motor joint="j{i}"/>' for i in range(25))
    return ('<mujoco><option timestep=".002"/><worldbody><geom type="plane" size="10 10 .1"/>'
            '<body name="actor" pos="0 0 1"><freejoint/><geom type="sphere" size=".1"/>'
            '<site name="actual_hand" pos=".1 0 0"/>' + hinges + '</body>' * 25 + '</body></worldbody>'
            '<equality><connect body1="actor" anchor="0 0 1" active="false"/>'
            '<joint joint1="j0" active="false"/></equality><actuator>' + motors + '</actuator></mujoco>')


class RenderSkillSequenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.input = self.directory / "input"
        self.input.mkdir()
        self.output = self.directory / "outputs" / "view.mp4"
        self.xml = toy_xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.times = np.array([2., 2.024, 2.048, 2.05, 2.074, 2.098, 2.104])
        count = len(self.times)
        qpos = np.tile(self.model.qpos0, (count, 1))
        qpos[:, 0] = [0., .01, .4, .5, .04, -.2, -.6]
        qpos[:, 2] = [1., 1.01, 1.05, 1., .8, .4, .1]
        qpos[:, 7:] = np.arange(count)[:, None] * .005
        self.arrays = {"time_s": self.times.copy(), "qpos": qpos,
                       "qvel": np.arange(count * 31, dtype=float).reshape(count, 31) * .01,
                       "ctrl": np.arange(count * 25, dtype=float).reshape(count, 25) * -.01,
                       "eq_active": np.array([[i % 2, (i + 1) % 2] for i in range(count)], dtype=bool),
                       "move_index": np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.int32),
                       "phase": np.array(["SOURCE", "REACH", "REACH", "SOURCE", "REACH", "FAILED", "FAILED"])}
        self.metadata = {"format_version": render.FORMAT, "dt_s": .002,
                         "source_time_s": 2., "model_xml_sha256": hashlib.sha256(self.xml.encode()).hexdigest(),
                         "move_boundaries": [{"time_s": 2., "move_index": 0}, {"time_s": 2.05, "move_index": 1}],
                         "status": "FAILURE", "controller_mode": "bounded", "profile_name": "neighbor-toy",
                         "unit_evidence": "Synthetic schema only; NOT a native-valid physical recording",
                         "physics_certified": False, "source": {"frozen_sha256": "toy-source-not-a-certificate"}}
        self.save()
        stack = self.enterContext(ExitStack())
        stack.enter_context(mock.patch("imageio_ffmpeg.get_ffmpeg_exe", return_value="/synthetic/ffmpeg"))
        for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_inverse", "mj_resetData",
                     "mj_integratePos", "mj_normalizeQuat", "mj_fwdPosition", "mj_fwdVelocity",
                     "mj_fwdActuation", "mj_fwdAcceleration", "mj_fwdConstraint"):
            stack.enter_context(mock.patch.object(mujoco, name, side_effect=AssertionError("Forbidden " + name)))

    def save(self, *, hash_trajectory=True):
        (self.input / "model.xml").write_bytes(self.xml.encode())
        np.savez(self.input / "trajectory.npz", **self.arrays)
        if hash_trajectory:
            self.metadata["trajectory_sha256"] = render._sha256(self.input / "trajectory.npz")
        (self.input / "record.json").write_text(json.dumps(self.metadata), encoding="ascii")

    def load(self):
        return render.load_recording(self.input)

    def test_literal_loading_preserves_frozen_metadata_and_does_not_certify(self):
        before = {path.name: path.read_bytes() for path in self.input.iterdir()}
        model, arrays, metadata, identity = self.load()
        self.assertEqual((model.nq, model.nv, model.nu, model.neq), (32, 31, 25, 2))
        self.assertEqual(metadata, self.metadata)
        self.assertEqual(metadata["source"]["frozen_sha256"], "toy-source-not-a-certificate")
        self.assertTrue(identity["trajectory_hash_checked_against_metadata"])
        for key in self.arrays:
            np.testing.assert_array_equal(arrays[key], self.arrays[key])
            self.assertFalse(arrays[key].flags.writeable)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.input.iterdir()})

    def test_optional_phase_hash_and_source_minus_one_are_supported(self):
        del self.arrays["phase"]
        del self.metadata["trajectory_sha256"]
        self.arrays["move_index"] -= 1
        for boundary in self.metadata["move_boundaries"]:
            boundary["move_index"] -= 1
        self.save(hash_trajectory=False)
        _, arrays, _, identity = self.load()
        self.assertNotIn("phase", arrays)
        self.assertFalse(identity["trajectory_hash_checked_against_metadata"])

    def test_hash_and_format_failures(self):
        for key, value, message in (("format_version", "old", "format_version"),
                                    ("model_xml_sha256", "0" * 64, "model.xml SHA256"),
                                    ("trajectory_sha256", "0" * 64, "trajectory.npz SHA256")):
            with self.subTest(key=key):
                before = copy.deepcopy(self.metadata)
                self.metadata[key] = value
                self.save(hash_trajectory=False)
                with self.assertRaisesRegex(ValueError, message):
                    self.load()
                self.metadata = before
        self.save()
        (self.input / "model.xml").write_bytes((self.xml + "\n").encode())
        with self.assertRaisesRegex(ValueError, "model.xml SHA256"):
            self.load()

    def test_positive_timestep_and_compiled_timestep_identity(self):
        for value in (0., -.002, float("nan"), float("inf"), True, ".002", None, .001):
            with self.subTest(value=value):
                self.metadata["dt_s"] = value
                self.save()
                with self.assertRaisesRegex(ValueError, "timestep"):
                    self.load()

    def test_shape_numeric_finite_and_boolean_validation(self):
        cases = [("qpos", np.zeros((7, 31))), ("qvel", np.full((7, 31), np.nan)),
                 ("ctrl", np.full((7, 25), np.inf)), ("eq_active", np.full((7, 2), 2)),
                 ("eq_active", np.zeros((7, 1))), ("time_s", np.empty(0)),
                 ("qpos", np.full((7, 32), "1")), ("move_index", np.arange(7, dtype=float)),
                 ("move_index", np.array([0, 0, 0, 2, 2, 2, 2])),
                 ("move_index", np.array([0, 0, 1, 0, 0, 0, 0])),
                 ("phase", np.ones((7, 2))), ("phase", np.array([{}] * 7, dtype=object))]
        original = copy.deepcopy(self.arrays)
        for key, value in cases:
            with self.subTest(key=key, shape=value.shape):
                self.arrays = {**original, key: value}
                self.save()
                with self.assertRaises(ValueError):
                    self.load()
        self.arrays = original
        del self.arrays["ctrl"]
        self.save()
        with self.assertRaisesRegex(ValueError, "Missing required"):
            self.load()

    def test_grid_monotonic_spacing_source_and_move_boundaries(self):
        changes = (("off_grid", lambda: self.arrays["time_s"].__setitem__(1, 2.025)),
                   ("reset", lambda: self.arrays["time_s"].__setitem__(2, 1.)),
                   ("gap", lambda: self.arrays["time_s"].__setitem__(-1, 2.2)),
                   ("move_gap", lambda: self.arrays["time_s"].__setitem__(2, 2.046)),
                   ("source", lambda: self.metadata.update(source_time_s=0.)),
                   ("boundary", lambda: self.metadata["move_boundaries"][1].update(time_s=2.052)))
        arrays, metadata = copy.deepcopy(self.arrays), copy.deepcopy(self.metadata)
        for label, change in changes:
            with self.subTest(label=label):
                self.arrays, self.metadata = copy.deepcopy(arrays), copy.deepcopy(metadata)
                change()
                self.save()
                with self.assertRaisesRegex(ValueError, "grid|spacing|boundary"):
                    self.load()

    def test_duplicate_time_allows_identical_handoff_but_never_changed_state(self):
        self.arrays["time_s"][3] = self.arrays["time_s"][2]
        self.metadata["move_boundaries"][1]["time_s"] = float(self.arrays["time_s"][3])
        for key in render.STATE_FIELDS:
            self.arrays[key][3] = self.arrays[key][2]
        self.save()
        self.load()
        for key in render.STATE_FIELDS:
            with self.subTest(key=key):
                old = self.arrays[key][3].copy()
                self.arrays[key][3, 0] = not old[0] if key == "eq_active" else old[0] + .001
                self.save()
                with self.assertRaisesRegex(ValueError, "duplicate timestamp"):
                    self.load()
                self.arrays[key][3] = old

    def test_nonunit_quaternion_rejected_without_normalization(self):
        self.arrays["qpos"][-1, 3:7] *= 2.
        self.save()
        with self.assertRaisesRegex(ValueError, "non-unit quaternion"):
            self.load()

    def test_canonical_copy_keeps_every_equality_and_never_touches_force_channels(self):
        model, arrays, _, _ = self.load()
        data = mujoco.MjData(model)
        data.qfrc_applied[:] = 123.
        data.xfrc_applied[:] = 456.
        data.qacc[:] = 789.
        data.qacc_warmstart[:] = 987.
        data.qfrc_constraint[:] = 654.
        untouched = {key: getattr(data, key).copy() for key in
                     ("qfrc_applied", "xfrc_applied", "qacc", "qacc_warmstart", "qfrc_constraint")}
        before = model.eq_data.copy()
        with mock.patch.object(mujoco, "mj_kinematics", wraps=mujoco.mj_kinematics) as fk, \
                mock.patch.object(mujoco, "mj_comPos", wraps=mujoco.mj_comPos) as com, \
                mock.patch.object(mujoco, "mj_camlight", wraps=mujoco.mj_camlight) as light:
            for index in (0, 6, 2, 3):
                render._copy_state(mujoco, model, data, arrays, index)
                for key in render.STATE_FIELDS:
                    np.testing.assert_array_equal(getattr(data, key), arrays[key][index])
                self.assertEqual(data.time, arrays["time_s"][index])
                np.testing.assert_allclose(data.body("actor").xpos, arrays["qpos"][index, :3])
                np.testing.assert_allclose(data.site("actual_hand").xpos, arrays["qpos"][index, :3] + [.1, 0., 0.])
        self.assertEqual((fk.call_count, com.call_count, light.call_count), (4, 4, 4))
        for key, value in untouched.items():
            np.testing.assert_array_equal(getattr(data, key), value)
        np.testing.assert_array_equal(model.eq_data, before)

    def test_sample_and_hold_is_floor_on_absolute_clock_no_early_samples_or_endpoint_replacement(self):
        cursors, indices = render.frame_cursor(self.times, 30.)
        np.testing.assert_array_equal(indices, [0, 1, 3, 5])
        np.testing.assert_array_equal(cursors, 2. + np.arange(4) / 30.)
        self.assertTrue(np.all(self.times[indices] <= cursors))
        self.assertTrue(np.all(cursors - self.times[indices] <= .05))
        self.assertNotEqual(indices[-1], 6)
        ties = np.array([0., .04, .04, .08, .1])
        np.testing.assert_array_equal(render.frame_cursor(ties, 25.)[1], [0, 2, 3])
        np.testing.assert_array_equal(render.frame_cursor(np.array([0., .05, .1]), 20.)[1], [0, 1, 2])
        for fps in (0., -.1, 61., float("nan"), float("inf")):
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                render.frame_cursor(self.times, fps)

    def test_check_stream_never_opens_gl_encoder_or_output_and_preserves_inputs(self):
        before = {path.name: path.read_bytes() for path in self.input.iterdir()}
        with mock.patch.object(mujoco, "Renderer", side_effect=AssertionError("No GL")), \
                mock.patch.object(iio, "get_writer", side_effect=AssertionError("No encoder")), \
                mock.patch.object(render.subprocess, "run", side_effect=AssertionError("No ffprobe")), \
                mock.patch.object(render, "_copy_state", wraps=render._copy_state) as copy_state:
            report = render.render_sequence(self.input, self.output, check=True)
        self.assertTrue(report["check_only"])
        self.assertTrue(report["frame_cursor_fidelity_checked"])
        self.assertEqual(report["native_sample_indices"], [0, 1, 3, 5])
        self.assertEqual([call.args[-1] for call in copy_state.call_args_list[-4:]], [0, 1, 3, 5])
        self.assertEqual(copy_state.call_count, 7 + 4)
        self.assertEqual(report["video_time_offset_s"], 2.)
        self.assertFalse(report["physics_certified"])
        self.assertFalse(report["forces_recomputed"])
        self.assertEqual(report["physics_steps_executed"], 0)
        self.assertIsNone(report["video_alignment"])
        self.assertEqual(report["artifacts"], {})
        self.assertFalse(self.output.parent.exists())
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.input.iterdir()})

    def test_zero_epoch_source_and_single_terminal_frame_are_not_shifted_to_two_seconds(self):
        for single in (False, True):
            with self.subTest(single=single):
                if single:
                    self.arrays = {key: value[-1:].copy() for key, value in self.arrays.items()}
                    self.arrays["move_index"][:] = 0
                self.arrays["time_s"] -= self.arrays["time_s"][0]
                self.metadata["source_time_s"] = 0.
                self.metadata.pop("move_boundaries", None)
                self.save()
                report = render.render_sequence(self.input, self.output, check=True)
                self.assertEqual(report["video_time_offset_s"], 0.)
                if single:
                    self.assertEqual(report["native_sample_indices"], [0])
                    self.assertTrue(report["terminal_sample_in_video"])

    def test_opted_views_report_layout_camera_and_only_hide_display_wall_alpha(self):
        geoms = "".join(f'<geom name="{name}" type="box" size=".1 .1 .1" rgba=".2 .4 .6 .8"/>'
                        for name in ("wall_main_geom", "bench_wall_geom", "geom_reach_target",
                                     "wallpaper", "hold_wall_grip"))
        self.xml = self.xml.replace("<worldbody>", "<worldbody>" + geoms)
        self.metadata["model_xml_sha256"] = hashlib.sha256(self.xml.encode()).hexdigest()
        self.save()
        before = {path.name: path.read_bytes() for path in self.input.iterdir()}
        original_load = render.load_recording
        loaded = []

        def load(directory):
            result = original_load(directory)
            loaded.append((result[0], result[0].geom_rgba.copy(), result[0].geom_contype.copy(),
                           result[0].geom_conaffinity.copy()))
            return result

        with mock.patch.object(render, "load_recording", side_effect=load), \
                mock.patch.object(mujoco, "Renderer", side_effect=AssertionError("No GL")), \
                mock.patch.object(iio, "get_writer", side_effect=AssertionError("No encoder")), \
                mock.patch.object(render.subprocess, "run", side_effect=AssertionError("No subprocess")):
            for scene_only in (False, True):
                for view, azimuth in (("rear", 135.), ("side", 0.), ("front", 315.)):
                    with self.subTest(scene_only=scene_only, view=view):
                        report = render.render_sequence(self.input, self.output, check=True,
                                                        scene_only=scene_only, view=view)
                        scene_width = 1280 if scene_only else 960
                        self.assertEqual(report["scene_viewport"], [0, 0, scene_width, 720])
                        self.assertEqual(report["sidebar"], None if scene_only else [960, 0, 320, 720])
                        self.assertEqual(report["camera"]["azimuth_deg"], azimuth)
                        self.assertEqual(report["camera"]["elevation_deg"], -8.)
                        expected_hidden = ["wall_main_geom", "bench_wall_geom"] if view == "front" else []
                        if scene_only or view != "rear":
                            self.assertEqual(report["scene_only"], scene_only)
                            self.assertEqual(report["view"], view)
                            self.assertEqual(report["hidden_geoms"], expected_hidden)
                        else:
                            self.assertNotIn("scene_only", report)  # Preserve the legacy report schema.
                        if view == "front":
                            self.assertIn("display model only", report["wall_visibility_reason"])
                            self.assertIn("input XML", report["wall_visibility_reason"])
                        model, rgba, contype, conaffinity = loaded[-1]
                        for name in expected_hidden:
                            rgba[model.geom(name).id, 3] = 0.
                        np.testing.assert_array_equal(model.geom_rgba, rgba)
                        np.testing.assert_array_equal(model.geom_contype, contype)
                        np.testing.assert_array_equal(model.geom_conaffinity, conaffinity)
                        self.assertEqual(report["native_sample_indices"], [0, 1, 3, 5])
                        self.assertTrue(report["frame_cursor_fidelity_checked"])
                        self.assertEqual(report["physics_steps_executed"], 0)
                        self.assertEqual(report["record_metadata"], self.metadata)
        self.assertEqual(len({id(item[0]) for item in loaded}), 6)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.input.iterdir()})
        self.assertFalse(self.output.parent.exists())

    def test_scene_only_mocked_export_bypasses_sidebar_and_keeps_exact_endpoints(self):
        renderer = mock.Mock()
        renderer.render.return_value = np.full((720, 1280, 3), 71, dtype=np.uint8)
        writer = mock.MagicMock()
        writer.__enter__.return_value = writer
        with mock.patch.object(mujoco, "Renderer", return_value=renderer) as create_renderer, \
                mock.patch.object(iio, "get_writer", return_value=writer), \
                mock.patch.object(render.subprocess, "run", return_value=SimpleNamespace(stdout=" V....D libx264 H.264\n")), \
                mock.patch.object(render, "_compose", side_effect=AssertionError("No sidebar")), \
                mock.patch.object(render, "_copy_state", wraps=render._copy_state) as copy_state, \
                mock.patch.object(render, "_video_timing", return_value={"verified": True}) as timing:
            report = render.render_sequence(self.input, self.output, scene_only=True, view="side")
        self.assertEqual(create_renderer.call_args.kwargs, {"width": 1280, "height": 720})
        self.assertEqual(renderer.update_scene.call_args.kwargs["camera"].azimuth, 0.)
        self.assertEqual([call.args[-1] for call in copy_state.call_args_list[-6:]], [0, 1, 3, 5, 0, 6])
        self.assertEqual(writer.append_data.call_count, 4)
        for call in writer.append_data.call_args_list:
            self.assertEqual(call.args[0].shape, (720, 1280, 3))
        timing.assert_called_once_with(self.output, 30., 4, self.times[-1] - self.times[0], 1280, 720)
        self.assertEqual(json.loads(self.output.with_suffix(".json").read_text()), report)
        for label in ("first", "final"):
            with Image.open(self.output.with_name("view_" + label + ".png")) as image:
                np.testing.assert_array_equal(np.asarray(image), renderer.render.return_value)
        renderer.close.assert_called_once()

    def test_invalid_view_fails_before_loading_or_opening_outputs(self):
        with mock.patch.object(render, "load_recording", side_effect=AssertionError("No load")), \
                mock.patch.object(mujoco, "Renderer", side_effect=AssertionError("No GL")):
            with self.assertRaisesRegex(ValueError, "view must be"):
                render.render_sequence(self.input, self.output, scene_only=True, view="overhead")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                render.main(["--input", str(self.input), "--output", str(self.output), "--view", "overhead"])
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.parent.exists())

    def test_all_native_pose_bounds_include_intermediate_and_failed_endpoint_not_just_root(self):
        model, arrays, _, _ = self.load()
        _, framing = render._camera(mujoco, model, arrays, 960, 720)
        self.assertEqual(framing["saved_poses_swept"], 7)
        self.assertTrue(framing["fixed_over_entire_recording"])
        data = mujoco.MjData(model)
        for index in range(7):
            render._copy_state(mujoco, model, data, arrays, index)
            actor_geoms = np.flatnonzero(model.geom_bodyid > 0)
            lo = data.geom_xpos[actor_geoms] - model.geom_rbound[actor_geoms, None]
            hi = data.geom_xpos[actor_geoms] + model.geom_rbound[actor_geoms, None]
            self.assertTrue(np.all(lo >= np.array(framing["minimum_world_m"]) - 1e-12))
            self.assertTrue(np.all(hi <= np.array(framing["maximum_world_m"]) + 1e-12))
        lo, hi = np.array(framing["minimum_world_m"]), np.array(framing["maximum_world_m"])
        radius = np.linalg.norm((hi - lo) / 2.)
        self.assertAlmostEqual(framing["distance_m"], radius * 1.12 / math.sin(math.radians(22.5)))

    def test_panel_is_off_body_and_labels_sampling_experimental_mode_and_outcome_without_fake_forces(self):
        scene = Image.new("RGB", (960, 720), (71, 113, 157))
        for mode in ("stock", "bounded"):
            self.metadata["controller_mode"] = mode
            drawing = render.ImageDraw.Draw(Image.new("RGB", (1280, 720)))
            spy = mock.Mock(wraps=drawing)
            with mock.patch.object(render.ImageDraw, "Draw", return_value=spy):
                image = render._compose(scene, self.arrays, self.metadata, 6, 2.104, 1280, 720)
            np.testing.assert_array_equal(np.asarray(image)[:, :960], np.asarray(scene))
            text = " ".join(call.args[1] for call in spy.text.call_args_list)
            self.assertIn("Sparse native sample-and-hold, no interpolation", text)
            self.assertIn("Controller: experimental", text)
            self.assertIn("Mode: " + mode, text)
            self.assertIn("Recorded outcome: FAILURE", text)
            self.assertIn("Speed 1x", text)
            self.assertNotIn("SUCCESS", text)
            bottom = 0
            for call in spy.text.call_args_list:
                box = drawing.textbbox(call.args[0], call.args[1], font=call.kwargs["font"])
                self.assertGreaterEqual(box[0], 982)
                self.assertLessEqual(box[2], 1258)
                self.assertGreaterEqual(box[1], bottom)
                self.assertLessEqual(box[3], 720)
                bottom = box[3]

    def shared_camera(self):
        _, framing = render._camera(mujoco, self.model, self.arrays, 1280, 720)
        return {key: value for key, value in framing.items()
                if key not in ("fixed_over_entire_recording", "saved_poses_swept")}

    def test_shared_camera_preserves_union_values_inputs_and_literal_stream_without_gl(self):
        camera = self.shared_camera()
        lo = np.asarray(camera["minimum_world_m"]) - .2
        hi = np.asarray(camera["maximum_world_m"]) + .3
        camera.update(minimum_world_m=lo.tolist(), maximum_world_m=hi.tolist(),
                      lookat_world_m=((lo + hi) / 2.).tolist(),
                      distance_m=float(np.linalg.norm((hi - lo) / 2.) * 1.12 / math.sin(math.radians(22.5))))
        before = copy.deepcopy(camera)
        inputs = {path.name: path.read_bytes() for path in self.input.iterdir()}
        with mock.patch.object(mujoco, "Renderer", side_effect=AssertionError("No GL")), \
                mock.patch.object(iio, "get_writer", side_effect=AssertionError("No encoder")):
            report = render.render_sequence(self.input, self.output, check=True, scene_only=True,
                                            shared_camera=camera)
            self.assertEqual(inputs, {path.name: path.read_bytes() for path in self.input.iterdir()})
            self.arrays["qpos"][:, 0] += .01
            self.save()
            inputs = {path.name: path.read_bytes() for path in self.input.iterdir()}
            second = render.render_sequence(self.input, self.output, check=True, scene_only=True,
                                             shared_camera=camera)
        for key, value in camera.items():
            self.assertEqual(report["camera"][key], value)
            self.assertEqual(second["camera"][key], value)
        self.assertTrue(report["shared_camera"])
        self.assertNotEqual(report["recording_pose_bounds"], second["recording_pose_bounds"])
        self.assertEqual(report["native_sample_indices"], [0, 1, 3, 5])
        self.assertTrue(report["frame_cursor_fidelity_checked"])
        self.assertEqual(report["physics_steps_executed"], 0)
        self.assertEqual(camera, before)
        self.assertFalse(self.output.parent.exists())
        self.assertEqual(inputs, {path.name: path.read_bytes() for path in self.input.iterdir()})

    def test_invalid_shared_camera_fails_without_gl_or_output(self):
        good = self.shared_camera()
        changes = [[], {}, good | {"extra": 1}, good | {"distance_m": float("nan")},
                   good | {"distance_m": True}, good | {"distance_m": .001},
                   good | {"distance_m": "10"}, good | {"lookat_world_m": [0., 0.]},
                   good | {"lookat_world_m": [0., 0., 0.]}, good | {"minimum_world_m": [0., 0., 0.]},
                   good | {"maximum_world_m": good["minimum_world_m"]},
                   good | {"framing_margin_factor": .9}, good | {"elevation_deg": 91.},
                   good | {"azimuth_deg": 0.}]
        with mock.patch.object(mujoco, "Renderer", side_effect=AssertionError("No GL")):
            for camera in changes:
                with self.subTest(camera=camera), self.assertRaisesRegex(ValueError, "shared_camera"):
                    render.render_sequence(self.input, self.output, scene_only=True, shared_camera=camera)
        self.assertFalse(self.output.parent.exists())

    def test_shared_camera_mocked_export_uses_exact_camera_and_endpoints(self):
        camera = self.shared_camera()
        renderer = mock.Mock()
        renderer.render.return_value = np.full((720, 1280, 3), 71, dtype=np.uint8)
        writer = mock.MagicMock()
        writer.__enter__.return_value = writer
        with mock.patch.object(mujoco, "Renderer", return_value=renderer), \
                mock.patch.object(iio, "get_writer", return_value=writer), \
                mock.patch.object(render.subprocess, "run", return_value=SimpleNamespace(stdout=" V....D libx264 H.264\n")), \
                mock.patch.object(render, "_video_timing", return_value={"verified": True}), \
                mock.patch.object(render, "_copy_state", wraps=render._copy_state) as copy_state:
            report = render.render_sequence(self.input, self.output, scene_only=True, shared_camera=camera)
        actual = renderer.update_scene.call_args.kwargs["camera"]
        np.testing.assert_array_equal(actual.lookat, camera["lookat_world_m"])
        self.assertEqual(actual.distance, camera["distance_m"])
        self.assertEqual(actual.azimuth, camera["azimuth_deg"])
        self.assertEqual(actual.elevation, camera["elevation_deg"])
        self.assertEqual([call.args[-1] for call in copy_state.call_args_list[-6:]], [0, 1, 3, 5, 0, 6])
        self.assertTrue(report["shared_camera"])
        self.assertEqual(json.loads(self.output.with_suffix(".json").read_text()), report)
        renderer.close.assert_called_once()

    def stream(self, **changes):
        return {"codec_name": "h264", "pix_fmt": "yuv420p", "width": 1280, "height": 720,
                "avg_frame_rate": "30/1", "r_frame_rate": "30/1", "nb_read_frames": "4",
                "duration": str(4. / 30.), **changes}

    def test_ffprobe_decoded_count_rates_codec_resolution_and_duration_within_one_frame(self):
        response = SimpleNamespace(stdout=json.dumps({"streams": [self.stream()]}))
        with mock.patch.object(render.subprocess, "run", return_value=response) as probe:
            result = render._video_timing(self.output, 30., 4, .104, 1280, 720)
        self.assertTrue(result["verified"])
        self.assertEqual(result["decoded_frame_count"], 4)
        self.assertEqual(result["playback_speed"], 1.)
        self.assertLessEqual(abs(result["duration_error_s"]), 1. / 30.)
        self.assertEqual(probe.call_args.args[0][0], "/usr/bin/ffprobe")
        self.assertIn("-count_frames", probe.call_args.args[0])
        for key, value in (("nb_read_frames", "3"), ("avg_frame_rate", "60/1"), ("r_frame_rate", "60/1"),
                           ("duration", ".2"), ("duration", "nan"), ("codec_name", "mpeg4"),
                           ("pix_fmt", "yuv444p"), ("width", 960), ("avg_frame_rate", "0/0")):
            with self.subTest(key=key, value=value), mock.patch.object(render.subprocess, "run",
                    return_value=SimpleNamespace(stdout=json.dumps({"streams": [self.stream(**{key: value})]}))), \
                    self.assertRaises(ValueError):
                render._video_timing(self.output, 30., 4, .104, 1280, 720)
        for response in ({}, {"streams": []}, {"streams": [{}, {}]}):
            with mock.patch.object(render.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(response))), \
                    self.assertRaises(ValueError):
                render._video_timing(self.output, 30., 4, .104, 1280, 720)

    def test_mocked_export_uses_same_actual_stream_exact_failed_endpoint_and_closes_resources(self):
        renderer = mock.Mock()
        renderer.render.return_value = np.full((720, 960, 3), 71, dtype=np.uint8)
        writer = mock.MagicMock()
        writer.__enter__.return_value = writer
        observed = []

        def update(data, *, camera, scene_option):
            observed.append({key: getattr(data, key).copy() for key in render.STATE_FIELDS})
            self.assertFalse(scene_option.sitegroup.any())
            self.assertFalse(scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE])

        renderer.update_scene.side_effect = update
        codec = SimpleNamespace(stdout=" V....D libx264 H.264 encoder\n")
        with mock.patch.object(mujoco, "Renderer", return_value=renderer), \
                mock.patch.object(iio, "get_writer", return_value=writer) as get_writer, \
                mock.patch.object(render.subprocess, "run", return_value=codec), \
                mock.patch.object(render, "_video_timing", return_value={"verified": True}) as timing:
            report = render.render_sequence(self.input, self.output)
        self.assertEqual(report["native_sample_indices"], [0, 1, 3, 5])
        self.assertFalse(report["terminal_sample_in_video"])
        self.assertEqual(len(observed), 6)
        for state, index in zip(observed, [0, 1, 3, 5, 0, 6]):
            for key in render.STATE_FIELDS:
                np.testing.assert_array_equal(state[key], self.arrays[key][index])
        self.assertEqual(writer.append_data.call_count, 4)
        self.assertEqual(get_writer.call_args.kwargs["codec"], "libx264")
        self.assertEqual(get_writer.call_args.kwargs["pixelformat"], "yuv420p")
        timing.assert_called_once_with(self.output, 30., 4, self.times[-1] - self.times[0], 1280, 720)
        renderer.close.assert_called_once()
        writer.__exit__.assert_called_once_with(None, None, None)
        self.assertEqual(json.loads(self.output.with_suffix(".json").read_text()), report)
        for label in ("first", "final"):
            with Image.open(self.output.with_name("view_" + label + ".png")) as image:
                self.assertEqual(image.size, (1280, 720))

    def test_existing_video_report_or_endpoint_are_never_overwritten_even_in_check(self):
        self.output.parent.mkdir()
        for name in ("view.mp4", "view.json", "view_first.png", "view_final.png"):
            path = self.output.parent / name
            path.write_bytes(b"existing-output")
            for check in (False, True):
                with self.subTest(name=name, check=check), self.assertRaises(FileExistsError), \
                        mock.patch.object(mujoco, "Renderer") as renderer:
                    render.render_sequence(self.input, self.output, check=check)
                renderer.assert_not_called()
                self.assertEqual(path.read_bytes(), b"existing-output")
            path.unlink()

    def test_bad_record_never_creates_outputs_and_renderer_closes_on_append_failure(self):
        self.arrays["qvel"][1, 0] = np.nan
        self.save()
        with mock.patch.object(mujoco, "Renderer") as renderer, self.assertRaises(ValueError):
            render.render_sequence(self.input, self.output)
        renderer.assert_not_called()
        self.assertFalse(self.output.parent.exists())
        self.arrays["qvel"][1, 0] = 0.
        self.save()
        renderer = mock.Mock()
        renderer.render.return_value = np.zeros((720, 960, 3), dtype=np.uint8)
        writer = mock.MagicMock()
        writer.__enter__.return_value = writer
        writer.append_data.side_effect = RuntimeError("append failed")
        with mock.patch.object(mujoco, "Renderer", return_value=renderer), \
                mock.patch.object(iio, "get_writer", return_value=writer), \
                mock.patch.object(render.subprocess, "run", return_value=SimpleNamespace(stdout=" V....D libx264 H.264\n")), \
                self.assertRaisesRegex(RuntimeError, "append failed"):
            render.render_sequence(self.input, self.output)
        renderer.close.assert_called_once()
        self.assertEqual(writer.__exit__.call_args.args[0], RuntimeError)
        self.assertFalse(self.output.with_suffix(".json").exists())

    def test_cli_check_reports_json_uses_this_root_and_invalid_input_fails_cleanly(self):
        with mock.patch.object(render, "ROOT", self.directory), redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(render.main(["--input", str(self.input), "--output", str(self.output), "--check"]), 0)
        self.assertTrue(json.loads(stdout.getvalue())["check_only"])
        self.assertFalse(self.output.parent.exists())
        for output in (self.directory / "view.mp4", self.directory / "outputs-other" / "view.mp4"):
            with mock.patch.object(render, "ROOT", self.directory), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                render.main(["--input", str(self.input), "--output", str(output), "--check"])
        self.metadata["format_version"] = "unsupported"
        self.save()
        with mock.patch.object(render, "ROOT", self.directory), redirect_stderr(io.StringIO()) as stderr, \
                self.assertRaises(SystemExit) as error:
            render.main(["--input", str(self.input), "--output", str(self.output), "--check"])
        self.assertEqual(error.exception.code, 1)
        self.assertIn("format_version", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_cli_forwards_scene_only_and_view(self):
        with mock.patch.object(render, "ROOT", self.directory), \
                mock.patch.object(render, "render_sequence", return_value={}) as render_sequence, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(render.main(["--input", str(self.input), "--output", str(self.output),
                                          "--scene-only", "--view", "front", "--check"]), 0)
        render_sequence.assert_called_once_with(self.input, self.output.absolute(), width=1280, height=720,
                                                fps=30., check=True, scene_only=True, view="front")


if __name__ == "__main__":
    unittest.main()
