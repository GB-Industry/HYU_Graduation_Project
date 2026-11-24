"""Fake engines/encoders/PNG writer only; no physics, GL, GPU or inference."""
import builtins
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from scripts import local_trace_video as video


XML = '''<mujoco><worldbody>
<body name="wall" pos="0 .05 1.5"><geom name="panel" type="box" size="1.15 .05 1.5"/></body>
<body name="climber_root" pos="0 -.46 1.25"><freejoint/></body>
<body name="contact_target" pos="1.7 -.04 2.5"><geom name="geom_target" type="sphere" size=".04"/></body>
</worldbody></mujoco>'''


class LocalTraceVideoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model_path, self.trace, self.output = self.root / "model.xml", self.root / "trace.npz", self.root / "video"
        self.model_path.write_text(XML)
        self.config = dict(trace=str(self.trace), model_xml=str(self.model_path), world_index=1, label="failed baseline", fps=20)
        self.arrays = dict(time_s=np.arange(8) * .02)
        for key, width in video.FIELDS.items():
            self.arrays[key] = np.zeros((8, 2, 2 if width is None else width))
        self.arrays["qpos"][..., 3] = 1.
        self.arrays["qpos"][..., 1:3] = [-.46, 1.1]
        self.arrays["qpos"][:, 1, 0] = np.arange(8) * .1
        self.arrays["qvel"][:, 1] = np.arange(31) / 100.
        self.arrays["ctrl"][:, 1] = np.arange(25) / 50.
        self.arrays["eq_active"][:, 1] = 1
        self.arrays["failure"] = np.full((8, 2), 13)
        self.arrays["metric_active_contacts"] = np.broadcast_to([False, True, False, True], (8, 2, 4))
        self.arrays["metric_contact_forces"] = np.broadcast_to([[0., 0., 0.], [3., 4., 0.], [0., 0., 0.], [0., 0., 12.]], (8, 2, 4, 3))
        self.arrays["metric_current_hold_ids"] = np.broadcast_to([-1, 2, -1, 7], (8, 2, 4))
        self.task = dict(operation="release", moving_limb="LEFT_HAND", target_hold="target")
        (self.root / "environment.json").write_text(json.dumps(dict(task=self.task)))
        self.save()
        self.model = S(nq=32, nv=31, nu=25, neq=2, nbody=2, ngeom=6, body_parentid=np.array([0, 0]),
            geom_bodyid=np.ones(6, int), geom_rgba=np.ones((6, 4)), geom_rbound=np.full(6, .12),
            body=lambda name: S(id=1), geom=lambda name: S(size=np.array([.2, .1, .2])),
            vis=S(global_=S(fovy=45., offwidth=32, offheight=32)))
        self.data = S(**{key: np.zeros(2 if width is None else width) for key, width in video.FIELDS.items()},
            time=0., geom_xpos=np.zeros((6, 3)), xpos=np.zeros((2, 3)))
        self.data.geom = lambda name: S(xpos=self.data.geom_xpos[0], xmat=np.eye(3))
        self.data.site = lambda name: S(xpos=self.data.geom_xpos[2 + ("left_hand", "right_hand", "left_foot", "right_foot").index(name[:-5])])
        self.states, self.rendered, self.writers, self.images, self.texts = [], [], [], [], []
        self.encoder_error = None
        self.mj = ModuleType("mujoco")
        self.mj.MjModel = S(from_xml_path=Mock(return_value=self.model))
        self.mj.MjData = Mock(return_value=self.data)
        self.mj.MjvCamera = lambda: S(lookat=np.zeros(3))
        self.mj.MjvOption = lambda: S(sitegroup=np.ones(6))
        self.mj.mj_kinematics = Mock(side_effect=self.kinematics)
        self.mj.mj_camlight = Mock()
        for name in ("mj_forward", "mj_step", "mj_step1", "mj_step2", "mj_inverse", "mj_collision", "mj_contactForce"):
            setattr(self.mj, name, Mock(side_effect=AssertionError("Forbidden physics: " + name)))
        self.renderer = S(update_scene=Mock(side_effect=lambda data, **kw: self.rendered.append(data.qpos.copy())),
            render=Mock(return_value=np.zeros((480 - video.HEADER, 640, 3), np.uint8)), close=Mock())
        self.mj.Renderer = Mock(return_value=self.renderer)
        imageio = ModuleType("imageio")
        imageio.v2 = ModuleType("imageio.v2")
        imageio.v2.get_writer = Mock(side_effect=self.writer)
        self.enterContext(patch.dict(sys.modules, {"mujoco": self.mj, "imageio": imageio, "imageio.v2": imageio.v2}))
        self.enterContext(patch.object(Image.Image, "save", autospec=True, side_effect=self.png))
        text = ImageDraw.ImageDraw.text
        def draw(drawer, position, value, **kwargs):
            self.texts.append(value)
            return text(drawer, position, value, **kwargs)
        self.enterContext(patch.object(ImageDraw.ImageDraw, "text", autospec=True, side_effect=draw))
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in {"boulder_v1", "jax", "jaxlib", "torch", "warp", "optax", "OpenGL"} or name.startswith("scripts.stage"):
                raise AssertionError("Forbidden backend/admission import: " + name)
            return original(name, *args, **kwargs)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded))

    def save(self):
        np.savez(self.trace, **self.arrays)

    def kinematics(self, model, data):
        self.states.append({k: getattr(data, k).copy() for k in video.FIELDS} | dict(time_s=data.time))
        data.xpos[1] = data.qpos[:3]
        data.geom_xpos[:] = data.qpos[:3] + np.array([[0., -.2, .3], [0., 0., 1.], [-.3, .4, .5], [.3, .4, .5], [-.2, .3, -1.], [.2, .3, -1.]])

    def writer(self, path, **kwargs):
        record = S(path=path, options=kwargs, frames=[], closed=False)
        self.writers.append(record)
        class Writer:
            def __enter__(self):
                Path(path).write_bytes(b"fake MP4, never encoded")
                return self
            def append_data(self, frame):
                if self_test.encoder_error:
                    raise self_test.encoder_error
                record.frames.append(frame.shape)
            def __exit__(self, *args):
                record.closed = True
        self_test = self
        return Writer()

    def png(self, image, stream, *, format):
        self.assertEqual(format, "PNG")
        self.images.append(image.copy())
        stream.write(b"fake PNG, never encoded")

    def test_three_views_literal_state_failed_world_and_metadata(self):
        report = video.run(self.config, self.output)
        self.assertEqual(json.loads((self.output / "video.json").read_text()), report)
        self.mj.MjModel.from_xml_path.assert_called_once_with(str(self.model_path))
        self.assertEqual([Path(w.path).name for w in self.writers], [v + ".mp4" for v in video.VIEWS])
        self.assertTrue(all(w.closed and w.options["fps"] == 20 and w.frames == [(480, 640, 3)] * 4 for w in self.writers))
        self.assertEqual(report["sample_indices"], [0, 2, 5, 7])
        for state in self.states:
            index = int(np.searchsorted(self.arrays["time_s"], state["time_s"]))
            for field in video.FIELDS:
                np.testing.assert_array_equal(state[field], self.arrays[field][index, 1])
        self.assertTrue(any(np.array_equal(p, self.arrays["qpos"][-1, 1]) for p in self.rendered))
        self.assertIn("failure=13", "\n".join(self.texts))
        self.assertIn("Recorded |F| N: LH=0 RH=5 LF=0 RF=12", self.texts)
        self.assertTrue(any("support LH/RH/LF/RF=[false,true,false,true] holds=[-1,2,-1,7]" in s for s in self.texts))
        self.assertTrue(any("Grasp LH/RH=unavailable eq_active=[1.0,1.0]" in s for s in self.texts))
        self.assertEqual(report["inputs_sha256"][str(self.trace)], hashlib.sha256(self.trace.read_bytes()).hexdigest())
        self.assertEqual(self.model_path.read_text(), XML)
        self.assertEqual(self.images[0].size, (640 * 4, 480 * 3))
        self.assertFalse(report["physical_success_claimed"])
        self.assertFalse(report["pixel_visibility_verified"])
        self.assertEqual(report["actor_calls"], 0)
        self.renderer.close.assert_called_once()
        for view, angle in zip(video.VIEWS, (0., 35., 75.)):
            camera = report["cameras"][view]
            self.assertAlmostEqual(camera["oblique_angle_deg"], angle)
            np.testing.assert_allclose(camera["eye_world_m"], camera["reconstructed_eye_world_m"], atol=1e-12)
            self.assertGreater(camera["wallclearance"], 0.)
            self.assertEqual(camera["world_up"], [0., 0., 1.])
            self.assertGreater(camera["screen_up_world"][2], 0.)
            self.assertGreaterEqual(camera["maximum_world_m"][2], 2.54)  # Target, above actor head.
            self.assertLessEqual(camera["minimum_world_m"][2], -.02 + 1e-12)  # Actual foot sphere.

    def test_recorded_geometry_expands_framing_and_landmarks_are_snapshots(self):
        self.arrays["metric_actor_bounds_min_world_m"] = np.broadcast_to([-2., -1., -.5], (8, 2, 3))
        self.arrays["metric_actor_bounds_max_world_m"] = np.broadcast_to([2., .1, 3.], (8, 2, 3))
        # An early failed pose across the wall must not become the final pose's LOS.
        self.arrays["qpos"][0, 1, 1] = 1.
        self.save()
        report = video.run(self.config, self.output)
        camera = report["cameras"]["behind_climber"]
        self.assertLessEqual(camera["minimum_world_m"][0], -2.)
        self.assertGreaterEqual(camera["maximum_world_m"][2], 3.)
        pelvis = camera["ray_checks"]["landmarks"]["pelvis"]
        self.assertEqual(pelvis["ray_count"], 8)
        self.assertEqual([hit["sample_index"] for hit in pelvis["intersections"]], [0])

    def test_wall_relative_views_rotate_with_xml_not_hardcoded_azimuth(self):
        self.model_path.write_text(XML.replace("<worldbody>", '<worldbody><body pos="2 3 0" euler="0 0 37">')
                                  .replace("</worldbody>", "</body></worldbody>"))
        report = video.run(self.config, self.output)
        theta = np.radians(37.)
        normal, tangent = np.array([np.sin(theta), -np.cos(theta), 0.]), np.array([np.cos(theta), np.sin(theta), 0.])
        for view, angle in zip(video.VIEWS, (0., 35., 75.)):
            camera = report["cameras"][view]
            offset = (np.array(camera["eye_world_m"]) - camera["lookat_world_m"]) / camera["distance_m"]
            expected = normal * np.cos(np.radians(angle)) + tangent * np.sin(np.radians(angle))
            np.testing.assert_allclose(offset, expected, atol=1e-12)

    def test_sparse_native_snapshots_keep_terminal_failure_and_interval_literals(self):
        trace = self.root / "native-samples.jsonl"
        saved = []
        for tick in range(13):
            row = dict(interval_index=tick, native_start_s=tick * .002, native_end_s=(tick + 1) * .002,
                visual_state_sample=tick in (0, 10, 12), ctrl=self.arrays["ctrl"][0, 1].tolist(), eq_active=[1, 1])
            if row["visual_state_sample"]:
                row.update(endpoint_qpos=self.arrays["qpos"][min(tick, 7), 1].tolist(), endpoint_qvel=[0.] * 31,
                    phase="released", endpoint=dict(support_valid=[False, True, False, True],
                    external_world_on_actor_N=self.arrays["metric_contact_forces"][0, 1].tolist(),
                    active_hold_ids=[None, "right_hand", None, "right_foot"], hand_active_counts=[0, 1]))
            if tick == 12:
                row["stop_reason"] = "recorded failed interval"
            saved.append(row)
        trace.write_text("".join(json.dumps(row) + "\n" for row in saved))
        (self.root / "qualification.json").write_text(json.dumps(dict(task=self.task, success=False)))
        report = video.run(self.config | dict(trace=str(trace), world_index=0, fps=15), self.output)
        self.assertEqual((report["source_records"], report["saved_samples"]), (13, 3))
        self.assertEqual(report["sample_indices"], [0, 12])
        self.assertAlmostEqual(report["sample_time_s"][-1], .026)
        self.assertTrue(any("recorded failed interval" in s for s in self.texts))
        self.assertTrue(any('holds=[null,"right_hand",null,"right_foot"]' in s for s in self.texts))
        self.assertTrue(any("Grasp LH/RH=[0,1]" in s for s in self.texts))
        self.assertTrue(report["all_failed_episodes_retained"])

    def test_bad_inputs_fail_without_constructing_a_backend(self):
        for change in (dict(world_index=2), dict(world_index=True), dict(fps=30), dict(width=639), dict(task={})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                video.run(self.config | change, self.output)
        self.arrays["eq_active"][0, 1, 0] = 2
        self.save()
        with self.assertRaisesRegex(ValueError, "boolean"):
            video.run(self.config, self.output)
        self.mj.MjModel.from_xml_path.assert_not_called()

    def test_missing_literals_nonfinite_clock_and_quaternion_are_not_repaired(self):
        for key in ("ctrl", "eq_active"):
            value = self.arrays.pop(key)
            self.save()
            with self.assertRaises(KeyError):
                video._load(self.trace, 1)
            self.arrays[key] = value
        for key, index, value in (("qpos", (0, 1, 3), 2.), ("qvel", (0, 1, 0), np.nan), ("time_s", 1, 0.)):
            original = self.arrays[key][index]
            self.arrays[key][index] = value
            self.save()
            with self.assertRaises(ValueError):
                video._load(self.trace, 1)
            self.arrays[key][index] = original

    def test_absent_metrics_are_unavailable_not_contacts_from_eq_flags(self):
        row = dict(source_index=0, time_s=0., eq_active=[1] * 8)
        headers = video._headers(row, "baseline", "side", 0, 0, 0., {})
        self.assertIn("Recorded support LH/RH/LF/RF=unavailable holds=unavailable", headers)
        self.assertIn("Recorded |F| N: unavailable", headers)
        self.assertTrue(any("Grasp LH/RH=unavailable" in s for s in headers))
        headers = video._headers(row | dict(metric_active_contacts=3, metric_contact_forces=12.), "baseline", "side", 0, 0, 0., {})
        self.assertIn("Recorded active_contacts count=3 holds=unavailable", headers)
        self.assertIn("Recorded |F| N: 12 (recorded scalar)", headers)

    def test_renderer_closes_on_encoder_error_and_existing_artifacts_are_not_overwritten(self):
        self.encoder_error = RuntimeError("fake encoder failure")
        with self.assertRaisesRegex(RuntimeError, "fake encoder failure"):
            video.run(self.config, self.output)
        self.renderer.close.assert_called_once()
        self.assertTrue(self.writers[0].closed)
        self.assertFalse((self.output / "video.json").exists())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            video.run(self.config, self.output)

    def test_clean_import_and_cli_help_are_backend_free(self):
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in {"mujoco", "imageio", "PIL", "boulder_v1", "jax", "torch", "warp"}:
                raise AssertionError("No display backend during import/help")
            return original(name, *args, **kwargs)
        spec = importlib.util.spec_from_file_location("_fresh_local_trace_video", video.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.object(builtins, "__import__", side_effect=guarded), patch("sys.stdout", new_callable=io.StringIO):
            spec.loader.exec_module(module)
            with self.assertRaises(SystemExit) as exit_info:
                module.main(["--help"])
        self.assertEqual(exit_info.exception.code, 0)
        with patch.object(video, "run") as run:
            config = self.root / "config.json"
            config.write_text(json.dumps(self.config))
            video.main(["--config", str(config), "--output", str(self.output)])
            run.assert_called_once_with(self.config, self.output)


if __name__ == "__main__":
    unittest.main()
