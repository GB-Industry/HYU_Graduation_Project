"""Fake-only supervised display tests. No real account, renderer or processes."""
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

import numpy as np
from PIL import ImageFont

from scripts import contact_task_video as video
from scripts import stage1_video as v
from scripts import contact_task_worker as worker
from tests.test_evaluation_camera import fixture
from tests.test_stage1_video import FakeData, FakeModel, FakeRenderer


class FakeImage:
    """Fake image/PNG codec. Pixel equality tests do not certify real PNG output."""
    def __init__(self, pixels):
        self.pixels = np.asarray(pixels)
        self.format = "PNG"
        self.size = (self.pixels.shape[1], self.pixels.shape[0])

    def verify(self):
        pass

    def paste(self, image, origin):
        x, y = origin
        self.pixels[y:y+image.pixels.shape[0], x:x+image.pixels.shape[1]] = image.pixels

    def save(self, stream, *, format):
        assert format == "PNG"
        np.save(stream, self.pixels, allow_pickle=False)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.pixels, dtype=dtype)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class ContactVideoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.account = self.root/"fake-account"
        self.account.mkdir()
        self.output = self.account/("a"*32)
        self.output.mkdir()
        self.trace_id, self.bank_id, self.prior_id = "b"*32, "c"*32, "d"*32
        self.producers = {}
        self.supervisor = SimpleNamespace(directory=self.account, get=lambda identity: self.producers[identity], integrity=Mock())
        self.enterContext(patch.object(worker, "_producer", side_effect=lambda s, identity, modes, names=(): self.producers[identity]))
        self.task = dict(schema="contact_task_v1", id="contact-1", operation="transfer", moving_limb="LEFT_HAND",
            target_hold="H1", source_contacts={limb: "H1" for limb in ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")})
        self.ec = dict(operation="evaluate", mode="gpu_eval", bank_job=self.bank_id, seed=7,
            nworld=2, task_list=[self.task])
        self.c = self.ec | dict(operation="video", mode="video_export", nworld=1, updates=0, decisions=0,
            trace_job=self.trace_id, candidate=1)
        self.job = dict(id="a"*32, output=str(self.output), config=self.c, runtime_cap_s=200.)
        self.budget = SimpleNamespace(job=self.job, _started_clock=100., check=Mock(),
            charge=Mock(side_effect=AssertionError("No charges")))
        self.enterContext(patch.object(v.time, "clock_gettime", return_value=100.))
        self.bank, self.xml = fixture()
        self.bank.update(model_xml_sha256=hashlib.sha256(self.xml.encode()).hexdigest(),
            physical_signature_sha256="f"*64, layout=dict(geometry_id="layout-1"), starts=[dict(id="start-0")])
        self.evaluation = dict(schema=video.SCHEMA, complete=True, stats_adaptation=False, optimizer_updates=0,
            contracts=dict(observation=dict(id=video.OBSERVATION, size=636, hold_slots=8),
                model_abi=dict(nq=32, nv=31, nu=25, neq=2),
                environment=dict(horizon_s=.5, inner_period_s=.02, physics_timestep_s=.002)),
            binding=dict(layout_geometry_id="layout-1", physical_signature_sha256="f"*64,
                model_xml_sha256=self.bank["model_xml_sha256"]), arms={})
        self.arrays = {}
        for arm in video.ARMS:
            self.add_arm(arm, 25)
        self.write_inputs()
        self.models, self.data, self.renderers, self.encoded, self.captured = [], [], [], [], []
        self.mj = ModuleType("mujoco")
        self.mj.__version__ = "fake"
        def model(xml):
            result = FakeModel(xml)
            self.models.append(result)
            return result
        def data(model):
            result = FakeData(model)
            self.data.append(result)
            return result
        def renderer(*args, **kwargs):
            result = FakeRenderer(*args, **kwargs)
            self.renderers.append(result)
            return result
        self.mj.MjModel = SimpleNamespace(from_xml_string=Mock(side_effect=model))
        self.mj.MjData = data
        self.mj.Renderer = Mock(side_effect=renderer)
        self.mj.MjvCamera = lambda: SimpleNamespace(lookat=np.zeros(3))
        self.mj.MjvOption = lambda: SimpleNamespace(sitegroup=np.ones(6))
        self.mj.mj_kinematics, self.mj.mj_camlight = Mock(), Mock()
        for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_inverse", "mj_collision", "mj_contactForce"):
            setattr(self.mj, name, Mock(side_effect=AssertionError("No physics: " + name)))
        self.enterContext(patch.dict(sys.modules, {"mujoco": self.mj}))
        pil = ModuleType("PIL")
        pil.Image = SimpleNamespace(new=lambda mode, size, color: FakeImage(np.full((size[1], size[0], 3), color, np.uint8)),
            fromarray=FakeImage, open=lambda path: FakeImage(np.load(path, allow_pickle=False)))
        pil.ImageDraw = SimpleNamespace(Draw=lambda image: SimpleNamespace(text=lambda *args, **kwargs: None))
        self.enterContext(patch.dict(sys.modules, {"PIL": pil}))
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if (name.split(".")[0] in ("boulder_v1", "jax", "torch", "warp", "OpenGL")
                    or name.endswith("_worker") and name != "scripts.contact_task_worker" or name.endswith("_policy")):
                raise AssertionError("No backend/worker/policy import: " + name)
            return original(name, *args, **kwargs)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded))
        self.decode_commands = []
        self.spawn = self.enterContext(patch.object(v.subprocess, "Popen", side_effect=self.fake_decoder))
        self.query = self.enterContext(patch.object(v.subprocess, "run", side_effect=AssertionError("No real ffprobe")))
        self.tools = self.enterContext(patch.object(v, "_tools", side_effect=self.fake_tools))
        self.encode = self.enterContext(patch.object(v, "_encode", side_effect=self.fake_encode))
        self.probe = self.enterContext(patch.object(v, "_probe", side_effect=self.fake_probe))
        self.frames = self.enterContext(patch.object(video, "_frames", side_effect=self.fake_frames))

    def add_arm(self, arm, steps):
        count = steps+1
        prefix = arm+"_"
        self.arrays[prefix+"time_s"] = np.arange(count)*.02
        for field, width in v.FIELDS.items():
            a = np.zeros((count, 2, 2 if width is None else width))
            if field == "qpos":
                a[..., 3] = 1.
                a[..., 1] = -.46
                a[:, :, 0] = np.arange(count)[:, None]*.001
            self.arrays[prefix+field] = a
        done = np.zeros((count, 2), bool)
        done[-1] = True
        self.arrays[prefix+"done"] = done
        self.arrays[prefix+"failure"] = np.zeros((count, 2), np.int32)
        points = np.array([[0., -.65, 1.4], [0., -.46, 1.1], [-.3, -.04, 1.8],
            [.3, -.04, 1.8], [-.2, -.03, .4], [.2, -.03, .4]])
        for key, value in zip(video.GEOMETRY, ([-.5, -.9, .2], [.5, 0., 2.], points)):
            self.arrays[prefix+key] = np.broadcast_to(value, (count, 2, *np.shape(value))).copy()
        self.arrays[prefix+"metric_active_contacts"] = np.full((count, 2), 4, np.int32)
        self.arrays[prefix+"metric_contact_forces"] = np.broadcast_to(
            [[3., -4., 0.], [-12., 0., 5.], [0., 0., 0.], [8., -15., 0.]], (count, 2, 4, 3)).copy()
        self.arrays[prefix+"metric_phase"] = np.full((count, 2), "hold", dtype="U8")
        self.arrays[prefix+"metric_phase"][3:] = "reach"
        horizon = self.evaluation["contracts"]["environment"]["horizon_s"]
        rows = [dict(world=i, arm=arm, seed=7, start_id="start-0", task=self.task,
            match_signature=dict(start_state_sha256=str(i+1)*64,
                contact_task_sha256=video.movement._digest(self.task), **self.evaluation["binding"]),
            actual_duration_s=steps*.02, done=True, failure=0, completed_horizon=steps*.02 == horizon,
            physical_valid=True, task_success=arm != "zero", operational_abort=False) for i in range(2)]
        self.evaluation["arms"][arm] = dict(metrics=rows, status=dict(complete=True, actual_inner_steps=steps,
            horizon_executed=steps*.02 == horizon, cooperative_headroom_stop=False))

    def test_gaussian_profile_is_literal_labeled_and_cannot_be_reinterpreted_as_mean(self):
        self.ec.update(policy_sampling="frozen_gaussian", policy_sampling_seed=0)
        self.c.update(policy_sampling="frozen_gaussian", policy_sampling_seed=0)
        self.evaluation.update(policy_sampling="frozen_gaussian", policy_sampling_seed=0)
        self.write_inputs()
        panels = video._panels(self.c, self.ec, self.evaluation, self.bank,
            self.account/self.trace_id/"traces.npz", self.budget)[0]
        self.assertEqual(panels[-1]["title"], "PPO GAUSSIAN seed=0")
        for change in (dict(policy_sampling="mean"), dict(policy_sampling_seed=1)):
            with self.assertRaisesRegex(ValueError, "sampling profile"):
                video._panels(self.c | change, self.ec, self.evaluation, self.bank,
                    self.account/self.trace_id/"traces.npz", self.budget)

    def seal(self, identity, config):
        directory = self.account/identity
        self.producers[identity] = dict(id=identity, state="succeeded", config=config, output=str(directory),
            details=dict(files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}))

    def write_inputs(self):
        directory = self.account/self.trace_id
        directory.mkdir(exist_ok=True)
        (directory/"model.xml").write_text(self.xml)
        (directory/"evaluation.json").write_text(json.dumps(self.evaluation))
        np.savez(directory/"traces.npz", **self.arrays)
        self.seal(self.trace_id, self.ec)
        directory = self.account/self.bank_id
        directory.mkdir(exist_ok=True)
        (directory/"validated-bank.json").write_text(json.dumps(self.bank))
        self.seal(self.bank_id, dict(operation="validate", mode="gpu_validate"))

    def fake_tools(self, budget, report, *, query_timeout_s):
        self.assertEqual(query_timeout_s, 10.)
        report["versions"] = {}
        directory = self.root/"fake-tools"
        directory.mkdir(exist_ok=True)
        for name in ("ffmpeg", "ffprobe"):
            (directory/name).write_bytes(b"test placeholder executable, never executed")
        self.encoder, self.ffprobe = str(directory/"ffmpeg"), str(directory/"ffprobe")
        report["tool_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
        return self.encoder, self.ffprobe

    def fake_encode(self, path, frames, width, encoder, budget, report):
        self.assertEqual(encoder, self.encoder)
        self.encoded.append((path.name, width, sum(1 for _ in frames)))
        with path.open("xb") as stream:
            stream.write(b"test placeholder MP4, no real codec executed")

    def fake_probe(self, path, width, count, probe, budget, report, *, query_timeout_s):
        self.assertEqual((query_timeout_s, probe), (10., self.ffprobe))
        return dict(verified=True, frame_count=count, encoded_duration_s=count/30., resolution=[width, 540],
            ffprobe=dict(codec_name="h264", pix_fmt="yuv420p"))

    def fake_decoder(self, command, **kwargs):
        self.assertEqual(command[0], self.encoder)
        self.assertNotEqual(command[command.index("-i")+1], "-")
        self.assertIn("-n", command)
        self.decode_commands.append(command)
        expression = command[command.index("-vf")+1]
        index = int(expression.split("\\,")[1].rstrip(")"))
        width = self.encoded[-1][1] if self.encoded else 1440
        with Path(command[-1]).open("xb") as stream:
            FakeImage(np.full((540, width, 3), (index+17) % 256, np.uint8)).save(stream, format="PNG")
        return SimpleNamespace(poll=Mock(return_value=0), wait=Mock(return_value=0), kill=Mock())

    def fake_frames(self, mj, panels, camera, cursors, budget):
        self.captured.extend(panels)
        for frame in range(len(cursors)):
            v._check(budget)
            for p in panels:
                v._copy_state(mj, p, int(p["indices"][frame]))
            yield np.full((540, 480*len(panels), 3), frame % 256, np.uint8)

    def run_video(self):
        return video.video(self.c, self.budget, self.output, self.supervisor)

    def decode_inputs(self):
        report = dict(commands=[], artifacts={}, decoded_frame_paths={}, decoded_keyframes={}, frame_count=15, panels=[])
        encoder, probe = self.fake_tools(self.budget, report, query_timeout_s=10.)
        path = self.output/"behind_climber-comparison.mp4"
        path.write_bytes(b"test placeholder MP4, never really decoded")
        report["artifacts"][path.name] = self.fake_probe(path, 1440, 15, probe, self.budget, report, query_timeout_s=10.)
        return path, encoder, report

    def invalid(self, pattern="."):
        with self.assertRaisesRegex(ValueError, pattern):
            self.run_video()
        self.mj.MjModel.from_xml_string.assert_not_called()
        self.mj.Renderer.assert_not_called()
        self.tools.assert_not_called()
        self.spawn.assert_not_called()

    def terminate(self, arm="ppo", last=4, duration=.08):
        for k in (*v.FIELDS, *video.GEOMETRY):
            self.arrays[arm+"_"+k][last:, 1] = self.arrays[arm+"_"+k][last, 1]
        self.arrays[arm+"_done"][last:, 1] = True
        self.arrays[arm+"_failure"][last:, 1] = 13
        self.evaluation["arms"][arm]["metrics"][1].update(actual_duration_s=duration,
            failure=13, completed_horizon=False, physical_valid=False, task_success=False)

    def test_fixed_camera_three_exports_exact_keyframes_and_honest_visibility(self):
        report = self.run_video()
        self.assertTrue(report["complete"])
        self.assertEqual(video.VIEWS, ("behind_climber", "rear_oblique", "side"))
        self.assertEqual(report["observation_size"], 636)
        self.assertEqual(report["hold_slots"], 8)
        self.assertEqual(self.encoded, [(view+"-comparison.mp4", 1440, 15) for view in video.VIEWS])
        self.assertEqual(report["prior_comparison"]["status"], "UNAVAILABLE")
        self.assertEqual(len(report["panels"]), 3)
        self.assertEqual(len(report["keyframes"]), 12)
        self.assertEqual(len(report["decoded_keyframes"]), 12)
        self.assertEqual(len(report["terminal_physical_frames"]), 3)
        self.assertEqual(report["frame_cursor_s"][-1], 14/30.)
        self.assertFalse(report["pixel_visibility_verified"])
        from PIL import Image
        for name, record in report["keyframes"].items():
            with Image.open(self.output/name) as image:
                self.assertTrue(np.all(np.asarray(image) == record["frame_index"]))
            self.assertFalse(record["pixel_inspected"])
        for name, record in report["decoded_keyframes"].items():
            path = self.output/name
            self.assertEqual(report["decoded_frame_paths"][record["view"]][name.split("-decoded-")[1][:-4]], str(path))
            self.assertEqual(record["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(record["timestamp_s"], record["frame_index"]/30.)
            self.assertEqual(record["source_codec"], "h264")
            self.assertFalse(record["pixel_inspected"])
            self.assertFalse(record["pixel_visibility_verified"])
            with Image.open(path) as image:
                self.assertTrue(np.all(np.asarray(image) == record["frame_index"]+17))
        for view in video.VIEWS:
            self.assertTrue(report["cameras"][view]["ray_checks"]["all_clear"])
            self.assertEqual(report["cameras"][view]["ray_checks"]["landmarks"]["back"]["ray_count"], 78)
            self.assertEqual(report["cameras"][view]["minimum_world_m"], report["bounds"]["minimum_world_m"])
            self.assertEqual(report["cameras"][view]["maximum_world_m"], report["bounds"]["maximum_world_m"])
            self.assertGreater(report["cameras"][view]["wallclearance"], 0.)
        self.assertEqual(report["cameras"]["side"]["oblique_angle_deg"], 75.)
        self.assertEqual(report["bounds"]["minimum_world_m"], [-.5, -.9, .2])
        self.budget.charge.assert_not_called()
        self.assertEqual(len(self.renderers), 1)
        self.assertTrue(self.renderers[0].closed)

    def test_literal_physical_arrays_alpha_and_forces_are_untouched(self):
        originals = {k: a.copy() for k, a in self.arrays.items()}
        source_xml = (self.account/self.trace_id/"model.xml").read_bytes()
        report = self.run_video()
        for p, data in zip(report["panels"], self.data):
            for k in v.FIELDS:
                np.testing.assert_array_equal(getattr(data, k), originals[p["trace_prefix"]+k][p["terminal_index"], 1])
            self.assertTrue(np.all(data.qfrc_applied == 77.))
            self.assertTrue(np.all(data.xfrc_applied == 88.))
            self.assertTrue(np.all(data.qacc == 99.))
        for k in originals:
            np.testing.assert_array_equal(self.arrays[k], originals[k])
        for model in self.models:
            self.assertTrue(np.all(model.geom_rgba == 1.))
        self.assertEqual((self.account/self.trace_id/"model.xml").read_bytes(), source_xml)
        for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_inverse", "mj_collision", "mj_contactForce"):
            getattr(self.mj, name).assert_not_called()

    def test_failed_frame_freeze_counts_and_recorded_labels(self):
        self.terminate(last=4, duration=.078)
        self.arrays["ppo_actor_bounds_max_world_m"][4:, 1, 0] = 3.
        self.write_inputs()
        report = self.run_video()
        p = report["panels"][2]
        self.assertFalse(p["recorded_task_success"])
        self.assertFalse(p["completed_horizon"])
        self.assertEqual(p["recorded_indices"][-1], 4)
        self.assertEqual(report["bounds"]["maximum_world_m"][0], 3.)
        headers = video._headers(self.captured[2], .4, 4)
        self.assertIn("FROZEN FAILURE 13 end=0.078s", headers[1])
        self.assertIn("LEFT_HAND -> H1 | phase=reach", headers[2])
        self.assertIn("active_contacts=4", headers[3])
        self.assertIn("|F| N LH/RH/LF/RF=5/13/0/17", headers[3])
        self.assertIn("NOT IN MP4", video._headers(self.captured[3], .5, 25)[0])
        terminal = report["terminal_physical_frames"]["behind_climber-terminal-physical.png"]
        self.assertEqual(terminal["panel_samples"]["ppo"]["sample_index"], 4)
        self.assertEqual(terminal["panel_samples"]["ppo"]["actual_duration_s"], .078)
        np.testing.assert_array_equal(v._past_indices(np.arange(26)*.02, [.078, np.nextafter(.08, 0.), .08]), [3, 3, 4])

    def test_early_success_terminal_is_successful_without_completing_horizon(self):
        self.terminate(last=4, duration=.078)
        self.arrays["ppo_failure"][4:, 1] = 0
        self.evaluation["arms"]["ppo"]["metrics"][1].update(failure=0, physical_valid=True, task_success=True)
        self.write_inputs()
        report = self.run_video()
        p = report["panels"][2]
        self.assertTrue(p["recorded_task_success"])
        self.assertFalse(p["completed_horizon"])
        self.assertTrue(p["execution_status"]["horizon_executed"])
        self.assertTrue(report["panels"][1]["recorded_task_success"])
        self.assertTrue(report["panels"][1]["completed_horizon"])
        self.assertFalse(report["panels"][0]["recorded_task_success"])
        self.assertTrue(report["panels"][0]["completed_horizon"])
        self.assertEqual(p["terminal_index"], 4)
        self.assertEqual(p["recorded_indices"][-1], 4)
        headers = video._headers(self.captured[2], .4, 4)
        self.assertIn("RECORDED TASK SUCCESS", headers[0])
        self.assertNotIn("NOT SUCCESSFUL", headers[0])
        self.assertIn("completed_horizon=False", headers[0])
        self.assertIn("FROZEN END/TERMINAL end=0.078s", headers[1])
        for view in video.VIEWS:
            self.assertEqual(report["decoded_keyframes"][f"{view}-decoded-last.png"]["panel_sample_indices"]["ppo"], 4)
            terminal = report["terminal_physical_frames"][f"{view}-terminal-physical.png"]["panel_samples"]["ppo"]
            self.assertEqual((terminal["sample_index"], terminal["done"], terminal["failure"]), (4, True, 0))
            self.assertEqual(terminal["actual_duration_s"], .078)

    def test_recorded_success_still_requires_valid_task_without_abort_or_failure(self):
        self.terminate()
        row = self.evaluation["arms"]["ppo"]["metrics"][1]
        for key, value in (("physical_valid", False), ("task_success", False),
                ("operational_abort", True), ("failure", 13)):
            with self.subTest(key=key):
                row.update(physical_valid=True, task_success=True, operational_abort=False, failure=0)
                row[key] = value
                self.arrays["ppo_failure"][4:, 1] = row["failure"]
                self.write_inputs()
                panels, _, _, _ = video._panels(self.c, self.ec, self.evaluation, self.bank,
                    self.account/self.trace_id/"traces.npz", self.budget)
                self.assertFalse(panels[2]["qualified"])
                self.assertIn("RECORDED TASK NOT SUCCESSFUL", video._headers(panels[2], .4, 4)[0])
        self.mj.MjModel.from_xml_string.assert_not_called()

    def test_vector_force_magnitudes_fit_header_without_mutating_recorded_arrays(self):
        self.arrays["ppo_metric_active_contacts"] = np.broadcast_to([True, False, True, True], (26, 2, 4)).copy()
        self.arrays["ppo_metric_contact_forces"][1, 1] = [[1.2345e100, 0., 0.]]*4
        self.arrays["ppo_metric_contact_forces"][2, 1] = [[1.2345e-100, 0., 0.]]*4
        self.write_inputs()
        path = self.account/self.trace_id/"traces.npz"
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        panels, _, _, _ = video._panels(self.c, self.ec, self.evaluation, self.bank, path, self.budget)
        p = panels[2]
        originals = {k: a.copy() for k, a in p["arrays"].items()}
        for a in p["arrays"].values():
            a.setflags(write=False)
        self.assertEqual(p["arrays"]["metric_contact_forces"].shape, (26, 4, 3))
        font = ImageFont.load_default()
        for index, magnitudes in enumerate(("5/13/0/17", "/".join(["1.23e+100"]*4), "/".join(["1.23e-100"]*4))):
            headers = video._headers(p, index*.02, index)
            self.assertEqual(headers[3], "Recorded: active_contacts=[1,0,1,1] |F| N LH/RH/LF/RF=" + magnitudes)
            self.assertEqual(len(headers), 4)
            for line, text in enumerate(headers):
                bbox = font.getbbox(text)
                self.assertLessEqual(4+bbox[2], v.SIZE)
                self.assertLessEqual(2+line*14+bbox[3], v.HEADER)
        for key, original in originals.items():
            np.testing.assert_array_equal(p["arrays"][key], original)
            np.testing.assert_array_equal(self.arrays["ppo_"+key] if key == "time_s" else self.arrays["ppo_"+key][:, 1], original)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), source_hash)
        self.mj.MjModel.from_xml_string.assert_not_called()

    def test_scalar_force_metric_stays_a_scalar_not_a_limb_magnitude_or_total(self):
        self.arrays["ppo_metric_contact_forces"] = np.full((26, 2), 80.)
        self.arrays["ppo_metric_contact_forces"][1, 1] = -80.
        self.write_inputs()
        panels, _, _, _ = video._panels(self.c, self.ec, self.evaluation, self.bank,
            self.account/self.trace_id/"traces.npz", self.budget)
        for index, value in enumerate(("80", "-80")):
            headers = video._headers(panels[2], index*.02, index)
            self.assertIn("active_contacts=4", headers[3])
            self.assertIn(f"contact_forces={value} N (scalar)", headers[3])
            self.assertNotIn("|F|", headers[3])
        self.mj.MjModel.from_xml_string.assert_not_called()

    def test_default_ten_second_horizon_has_exactly_300_frames(self):
        self.evaluation["contracts"]["environment"].pop("horizon_s")
        # add_arm uses the declared horizon while producing this synthetic trace.
        self.evaluation["contracts"]["environment"]["horizon_s"] = 10.
        for arm in video.ARMS:
            self.add_arm(arm, 500)
        self.evaluation["contracts"]["environment"].pop("horizon_s")
        self.write_inputs()
        # Count all frames without allocating full-resolution fake images.
        self.frames.side_effect = lambda *args: iter([np.zeros((1, 1, 3), np.uint8)]*len(args[3]))
        report = self.run_video()
        self.assertEqual(report["frame_count"], 300)
        self.assertEqual(report["duration_s"], 10.)
        self.assertEqual([x[2] for x in self.encoded], [300]*3)
        self.assertEqual(report["panels"][0]["recorded_indices"][-1], 498)

    def test_twelve_seconds_decodes_360_frame_indices_and_separate_exact_terminal(self):
        self.evaluation["contracts"]["environment"]["horizon_s"] = 12.
        for arm in video.ARMS:
            self.add_arm(arm, 600)
        self.write_inputs()
        self.frames.side_effect = lambda *args: iter([np.zeros((1, 1, 3), np.uint8)]*len(args[3]))
        report = self.run_video()
        self.assertEqual(report["frame_count"], 360)
        self.assertEqual([x[2] for x in self.encoded], [360]*3)
        for view in video.VIEWS:
            records = report["decoded_keyframes"]
            self.assertEqual([records[f"{view}-decoded-{label}.png"]["frame_index"] for label in ("initial", "mid", "last")], [0, 180, 359])
            self.assertEqual(records[f"{view}-decoded-mid.png"]["timestamp_s"], 6.)
            self.assertEqual(records[f"{view}-decoded-last.png"]["timestamp_s"], 359/30.)
            terminal = report["terminal_physical_frames"][f"{view}-terminal-physical.png"]
            self.assertFalse(terminal["in_mp4"])
            self.assertIn("NOT IN MP4", terminal["source"])
            self.assertEqual(terminal["cursor_s"], 12.)
            self.assertTrue(all(p["sample_index"] == 600 and p["sample_time_s"] == 12. for p in terminal["panel_samples"].values()))
        self.assertEqual(report["keyframes"]["behind_climber-final.png"]["panel_sample_indices"]["ppo"], 598)
        self.assertEqual(report["terminal_physical_frames"]["behind_climber-terminal-physical.png"]["panel_samples"]["ppo"]["sample_index"], 600)

    def test_recorded_observation_width_remains_variable_without_old_family_assumption(self):
        for width in (137, 636, 701):
            self.evaluation["contracts"]["observation"]["size"] = width
            _, _, observation, _ = video._panels(self.c, self.ec, self.evaluation, self.bank,
                self.account/self.trace_id/"traces.npz", self.budget)
            self.assertEqual(observation["size"], width)
        self.mj.MjModel.from_xml_string.assert_not_called()

    def test_missing_signatures_and_mismatched_rows_rejected_before_native(self):
        row = self.evaluation["arms"]["positive"]["metrics"][1]
        for key in ("start_id", "task", "match_signature"):
            original = row.pop(key)
            self.write_inputs()
            self.invalid("start|signature")
            row[key] = original
        for key in tuple(row["match_signature"]):
            original = row["match_signature"].pop(key)
            self.write_inputs()
            self.invalid("signature")
            row["match_signature"][key] = original
        row["match_signature"]["start_state_sha256"] = "0"*64
        self.write_inputs()
        self.invalid("Unmatched comparator")

    def test_absent_physical_source_or_observation_contract_is_not_inferred(self):
        for key in ("physical_signature_sha256", "model_xml_sha256"):
            original = self.bank.pop(key)
            self.write_inputs()
            self.invalid("binding|hash")
            self.bank[key] = original
        obs = self.evaluation["contracts"]["observation"]
        for key, value in (("id", "movement718"), ("size", None), ("hold_slots", 7), ("size", True)):
            original = obs[key]
            obs[key] = value
            self.write_inputs()
            self.invalid("observation")
            obs[key] = original

    def test_unfrozen_state_or_geometry_reset_and_invalid_counts_fail(self):
        original = deepcopy(self.arrays)
        for key in ("qpos", "landmarks_world_m", "actor_bounds_max_world_m"):
            self.arrays = deepcopy(original)
            self.terminate()
            self.arrays["ppo_"+key][-1, 1].flat[0] += .01
            self.write_inputs()
            self.invalid("frozen")
        self.arrays = deepcopy(original)
        self.arrays["ppo_done"][2:4, 1] = True
        self.write_inputs()
        self.invalid("reset")
        self.arrays = deepcopy(original)
        self.evaluation["arms"]["ppo"]["status"]["actual_inner_steps"] = 24
        self.write_inputs()
        self.invalid("status|count")

    def test_wrong_shapes_flags_nonfinite_and_missing_arrays_fail_before_native(self):
        for key, bad in (("qpos", np.zeros((26, 2, 31))), ("qvel", np.full((26, 2, 31), np.nan)),
                ("eq_active", np.full((26, 2, 2), .5)), ("done", np.zeros((26, 2), float)),
                ("failure", np.full((26, 2), -1, int)), ("landmarks_world_m", np.zeros((26, 2, 5, 3))),
                ("metric_active_contacts", np.zeros((26, 1))), ("metric_contact_forces", np.zeros((26, 2, 4))),
                ("metric_contact_forces", np.full((26, 2), "80"))):
            original = self.arrays["ppo_"+key]
            self.arrays["ppo_"+key] = bad
            self.write_inputs()
            self.invalid()
            self.arrays["ppo_"+key] = original
        self.arrays.pop("positive_ctrl")
        self.write_inputs()
        self.invalid("Missing")

    def test_invalid_active_contact_counts_and_unselected_start_mismatch_fail(self):
        original = self.arrays["ppo_metric_active_contacts"]
        for bad in (np.full((26, 2), -1, int), np.full((26, 2), 5, int), np.full((26, 2), .5)):
            self.arrays["ppo_metric_active_contacts"] = bad
            self.write_inputs()
            self.invalid("active contacts")
        self.arrays["ppo_metric_active_contacts"] = original
        self.arrays["positive_ctrl"][0, 0, 0] = 7.
        self.write_inputs()
        self.invalid("initial physical")

    def test_one_sample_cooperative_recording_freezes_without_fabricating_states(self):
        for arm, trial in self.evaluation["arms"].items():
            for key in tuple(self.arrays):
                if key.startswith(arm+"_"):
                    self.arrays[key] = self.arrays[key][:1]
            self.arrays[arm+"_done"][:] = False
            trial["status"].update(actual_inner_steps=0, horizon_executed=False, cooperative_headroom_stop=True)
            for row in trial["metrics"]:
                row.update(actual_duration_s=0., done=False, completed_horizon=False, task_success=False)
        for key in tuple(self.arrays):
            if "_metric_" in key:
                del self.arrays[key]
        self.write_inputs()
        report = self.run_video()
        self.assertEqual(report["panels"][0]["recorded_indices"], [0]*15)
        self.assertIn("FROZEN END/TERMINAL", video._headers(self.captured[0], .4, 0)[1])
        self.assertIsNone(report["transition_time_s"])
        self.assertFalse(report["transition_reached_in_video"])
        self.assertIn("phase=UNAVAILABLE", video._headers(self.captured[0], .4, 0)[2])
        self.assertIn("active_contacts=UNAVAILABLE", video._headers(self.captured[0], .4, 0)[3])
        self.assertEqual(len(report["decoded_keyframes"]), 9)
        self.assertTrue(all("transition" not in paths for paths in report["decoded_frame_paths"].values()))

    def test_transition_at_excluded_horizon_is_not_misrepresented_as_decoded(self):
        for arm in video.ARMS:
            self.arrays[arm+"_metric_phase"][:] = "hold"
        self.write_inputs()
        report = self.run_video()
        self.assertEqual(report["transition_time_s"], .5)
        self.assertFalse(report["transition_reached_in_video"])
        self.assertEqual(len(report["decoded_keyframes"]), 9)

    def test_decoded_output_preflight_refuses_existing_files_and_symlinks(self):
        for name in ("behind_climber-decoded-last.png", "rear_oblique-terminal-physical.png",
                "side-comparison.mp4", "side-initial.png", "side-decoded-last.png", "side-terminal-physical.png"):
            path = self.output/name
            path.symlink_to(self.root/"nonexistent-target")
            self.invalid("overwrite")
            path.unlink()

    def test_decode_rejects_invalid_query_timing_before_child_or_budget_work(self):
        for timeout in (None, True, 0, -1., float("nan"), float("inf"), 10.01):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(ValueError, "query_timeout_s"):
                video._decode_keyframes(self.output/"behind_climber-comparison.mp4", "behind_climber",
                    dict(initial=0), "never resolved", self.budget, {}, query_timeout_s=timeout)
        self.spawn.assert_not_called()
        self.budget.check.assert_not_called()

    def test_decode_requires_probed_frame_and_pinned_tool_bytes(self):
        path, encoder, report = self.decode_inputs()
        for index in (-1, 15, True, .5):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "existing decoded frame"):
                video._decode_keyframes(path, "behind_climber", dict(initial=index), encoder, self.budget, report)
        Path(encoder).write_bytes(b"changed tool body")
        with self.assertRaisesRegex(ValueError, "pinned bundled"):
            video._decode_keyframes(path, "behind_climber", dict(initial=0), encoder, self.budget, report)
        self.spawn.assert_not_called()

    def test_decoder_timeout_kills_only_owned_child_and_propagates(self):
        path, encoder, report = self.decode_inputs()
        process = SimpleNamespace(returncode=None)
        process.poll = lambda: process.returncode
        process.kill = Mock(side_effect=lambda: setattr(process, "returncode", -9))
        process.wait = Mock(return_value=-9)
        self.spawn.side_effect = lambda *args, **kwargs: process
        with patch.object(v.time, "monotonic", side_effect=[100., 111.]):
            with self.assertRaises(v.subprocess.TimeoutExpired) as raised:
                video._decode_keyframes(path, "behind_climber", dict(initial=0), encoder, self.budget, report)
        self.assertEqual(raised.exception.timeout, 10.)
        process.kill.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=1.)
        self.assertEqual(report["decoded_keyframes"], {})

    def test_decoder_supervisor_and_cooperative_stops_reap_owned_child(self):
        path, encoder, report = self.decode_inputs()
        for stop in (RuntimeError("supervisor hard stop"), v._Stopped("cooperative stop")):
            started = False
            process = SimpleNamespace(returncode=None)
            process.poll = lambda: process.returncode
            process.kill = Mock(side_effect=lambda: setattr(process, "returncode", -9))
            process.wait = Mock(return_value=-9)
            def spawn(*args, **kwargs):
                nonlocal started
                started = True
                return process
            def check():
                if started:
                    raise stop
            self.spawn.side_effect, self.budget.check.side_effect = spawn, check
            with self.subTest(stop=type(stop)), self.assertRaises(type(stop)):
                video._decode_keyframes(path, "behind_climber", dict(initial=0), encoder, self.budget, report)
            process.kill.assert_called_once_with()
            process.wait.assert_called_once_with(timeout=1.)
        self.assertEqual(report["decoded_keyframes"], {})

    def test_decoder_short_poll_timeout_does_not_skip_budget_or_repeat_frame(self):
        path, encoder, report = self.decode_inputs()
        def spawn(command, **kwargs):
            process = self.fake_decoder(command, **kwargs)
            process.wait.side_effect = [v.subprocess.TimeoutExpired(command, .1), 0, 0]
            return process
        self.spawn.side_effect = spawn
        video._decode_keyframes(path, "behind_climber", dict(initial=0), encoder, self.budget, report)
        self.assertEqual(len(report["decoded_keyframes"]), 1)
        self.assertEqual(self.spawn.call_count, 1)

    def test_decoder_nonzero_or_missing_png_never_publishes_a_frame(self):
        path, encoder, report = self.decode_inputs()
        self.spawn.side_effect = lambda *args, **kwargs: SimpleNamespace(
            poll=Mock(return_value=1), wait=Mock(return_value=1), kill=Mock())
        with self.assertRaisesRegex(ValueError, "extraction failed"):
            video._decode_keyframes(path, "behind_climber", dict(initial=0), encoder, self.budget, report)
        self.spawn.side_effect = lambda *args, **kwargs: SimpleNamespace(
            poll=Mock(return_value=0), wait=Mock(return_value=0), kill=Mock())
        with self.assertRaises(FileNotFoundError):
            video._decode_keyframes(path, "behind_climber", dict(initial=0), encoder, self.budget, report)
        self.assertEqual(report["decoded_frame_paths"], {})

    def test_decoded_png_resolution_must_match_the_actual_probed_export(self):
        path, encoder, report = self.decode_inputs()
        self.encoded.append((path.name, 1, 15))
        with self.assertRaisesRegex(ValueError, "PNG format/resolution"):
            video._decode_keyframes(path, "behind_climber", dict(initial=0), encoder, self.budget, report)
        self.assertEqual(report["decoded_keyframes"], {})

    def test_decode_timeout_closes_renderer_and_skips_second_export_and_report(self):
        with patch.object(video, "_decode_keyframes", side_effect=v.subprocess.TimeoutExpired(["pinned-ffmpeg"], 10.)):
            with self.assertRaises(v.subprocess.TimeoutExpired):
                self.run_video()
        self.assertTrue(self.renderers[0].closed)
        self.assertEqual(self.encode.call_count, 1)
        self.assertEqual(self.probe.call_count, 1)
        self.assertFalse((self.output/"video.json").exists())

    def test_decode_stop_leaves_no_complete_artifacts_or_second_export(self):
        with patch.object(video, "_decode_keyframes", side_effect=v._Stopped("decode headroom")):
            report = self.run_video()
        self.assertFalse(report["complete"])
        self.assertEqual(report["decoded_frame_paths"], {})
        self.assertEqual(report["artifacts"], {})
        self.assertEqual(self.encode.call_count, 1)
        self.assertEqual(self.probe.call_count, 1)
        self.assertTrue(self.renderers[0].closed)

    def test_declared_bad_normal_fails_before_native_and_no_wall_hiding(self):
        self.bank["scene"]["walls"][0]["normal"] = [0., 1., 0.]
        self.write_inputs()
        self.invalid("source character")

    def test_no_prior_substitute_and_unproven_prior_is_rejected(self):
        self.add_arm("frozen_prior", 25)
        self.write_inputs()
        self.invalid("actual sealed prior")

    def test_genuine_prior_requires_sealed_packet_and_recorded_state_identity(self):
        self.add_arm("frozen_prior", 25)
        directory = self.account/self.prior_id
        directory.mkdir()
        np.savez(directory/"frozen-prior.npz", fake_test_state=np.zeros(3))
        state_hash = hashlib.sha256((directory/"frozen-prior.npz").read_bytes()).hexdigest()
        packet = dict(schema="contact_task_frozen_prior_v1", state_artifact="frozen-prior.npz", state_sha256=state_hash,
            observation=self.evaluation["contracts"]["observation"], physical_signature_sha256="f"*64)
        (directory/"frozen-prior.json").write_text(json.dumps(packet))
        self.seal(self.prior_id, dict(mode="pose_opt"))
        trial = self.evaluation["arms"]["frozen_prior"]
        trial["prior_packet"] = dict(job=self.prior_id, artifact="frozen-prior.json",
            sha256=self.producers[self.prior_id]["details"]["files"]["frozen-prior.json"])
        for row in trial["metrics"]:
            row["policy_state_sha256"] = state_hash
        trial["metrics"][0]["policy_state_sha256"] = "0"*64
        self.write_inputs()
        self.invalid("prior packet")
        trial["metrics"][0]["policy_state_sha256"] = state_hash
        self.write_inputs()
        report = self.run_video()
        self.assertEqual(report["prior_comparison"]["status"], "AVAILABLE")
        self.assertEqual(len(report["panels"]), 4)
        self.assertEqual([x[1] for x in self.encoded], [1920]*3)

    def test_changed_seal_wrong_account_and_initial_state_mismatch(self):
        path = self.account/self.trace_id/"evaluation.json"
        path.write_text(path.read_text()+" ")
        self.invalid("Changed sealed")
        self.write_inputs()
        original = self.producers[self.trace_id]["output"]
        self.producers[self.trace_id]["output"] = str(self.root)
        self.invalid("same-account")
        self.producers[self.trace_id]["output"] = original
        self.arrays["positive_ctrl"][0, 1, 0] = 9.
        self.write_inputs()
        self.invalid("initial physical")

    def test_targets_supports_extend_the_shared_bounds(self):
        self.xml = self.xml.replace('pos="0 -.04 1.4"', 'pos="4 -.04 1.4"')
        self.bank["model_xml_sha256"] = hashlib.sha256(self.xml.encode()).hexdigest()
        self.evaluation["binding"]["model_xml_sha256"] = self.bank["model_xml_sha256"]
        for trial in self.evaluation["arms"].values():
            for row in trial["metrics"]:
                row["match_signature"]["model_xml_sha256"] = self.bank["model_xml_sha256"]
        self.write_inputs()
        report = self.run_video()
        self.assertEqual(report["bounds"]["maximum_world_m"][0], 4.1)
        for view in video.VIEWS:
            self.assertEqual(report["cameras"][view]["maximum_world_m"], report["bounds"]["maximum_world_m"])

    def test_cooperative_stop_and_hard_stop_never_run_backend(self):
        with patch.object(v.time, "clock_gettime", return_value=286.):
            report = self.run_video()
        self.assertFalse(report["complete"])
        self.mj.MjModel.from_xml_string.assert_not_called()
        (self.output/"video.json").unlink()
        self.budget.check.side_effect = RuntimeError("hard stop")
        with self.assertRaisesRegex(RuntimeError, "hard stop"):
            self.run_video()
        self.assertFalse((self.output/"video.json").exists())

    def test_encode_stop_cleans_up_and_never_probes_second_view(self):
        self.encode.side_effect = v._Stopped("headroom")
        report = self.run_video()
        self.assertFalse(report["complete"])
        self.assertEqual(report["artifacts"], {})
        self.assertEqual(self.encode.call_count, 1)
        self.probe.assert_not_called()
        self.assertTrue(self.renderers[0].closed)

    def test_timeout_propagates_and_cleans_renderer_without_finalization(self):
        self.probe.side_effect = v.subprocess.TimeoutExpired(["owned-ffprobe"], 10.)
        with self.assertRaises(v.subprocess.TimeoutExpired):
            self.run_video()
        self.assertTrue(self.renderers[0].closed)
        self.assertFalse((self.output/"video.json").exists())
        self.assertEqual(self.encode.call_count, 1)

    def test_actual_frame_composition_uses_fake_renderer_only(self):
        # Restore composition, not any real rendering or encoder implementation.
        self.frames.side_effect = self.real_frames
        calls = []
        def update_scene(data, *, camera, scene_option):
            calls.append((data, camera, camera.lookat.copy(), camera.distance, camera.azimuth, camera.elevation))
        with patch.object(FakeRenderer, "update_scene", side_effect=update_scene):
            report = self.run_video()
        self.assertTrue(report["complete"])
        self.assertEqual(self.renderers[0].render_count, 144)
        for i, view in enumerate(video.VIEWS):
            camera = report["cameras"][view]
            view_calls = calls[i*48:(i+1)*48]
            self.assertEqual(len(view_calls), 48)
            for j, (data, cam, lookat, distance, azimuth, elevation) in enumerate(view_calls):
                self.assertIs(data, self.data[j % 3])
                # The separate terminal snapshot reconstructs the same camera.
                self.assertIs(cam, view_calls[0 if j < 45 else 45][1])
                np.testing.assert_array_equal(lookat, camera["lookat_world_m"])
                self.assertEqual((distance, azimuth, elevation),
                    (camera["distance_m"], camera["azimuth_deg"], camera["elevation_deg"]))
        from PIL import Image
        with Image.open(self.output/"behind_climber-initial.png") as image:
            pixels = np.asarray(image)
            self.assertEqual(pixels.shape, (540, 1440, 3))
            self.assertTrue(np.all(pixels[60:] == 123))

    def test_owned_encoder_and_probe_queries_are_serial_and_bounded(self):
        binaries = self.root/"binaries"
        binaries.mkdir()
        for name in ("ffmpeg", "ffprobe"):
            (binaries/name).write_bytes(b"fake, never executed")
        package, definitions = ModuleType("imageio_ffmpeg"), ModuleType("imageio_ffmpeg._definitions")
        package.__file__, package.__version__ = str(self.root/"__init__.py"), "fake"
        definitions.FNAME_PER_PLATFORM, definitions.get_platform = {"fake": "ffmpeg"}, lambda: "fake"
        children, events = [], []
        def spawn(command, **kwargs):
            self.assertFalse(any(c.returncode is None for c in children))
            is_encoder = command[command.index("-i")+1] == "-"
            child = SimpleNamespace(returncode=None, count=0, args=command, kind="encoder" if is_encoder else "decode")
            def write(value):
                self.assertEqual(len(value), 540*1440*3)
                child.count += 1
            def wait(timeout):
                self.assertLessEqual(timeout, 2.)
                if child.returncode is None:
                    with Path(command[-1]).open("xb") as stream:
                        if is_encoder:
                            stream.write(b"fake encoded MP4 bytes, never executed a codec")
                        else:
                            FakeImage(np.full((540, 1440, 3), 73, np.uint8)).save(stream, format="PNG")
                    child.returncode = 0
                return child.returncode
            child.stdin = SimpleNamespace(write=write, close=lambda: None)
            child.poll, child.wait = lambda: child.returncode, wait
            child.kill = lambda: setattr(child, "returncode", -9)
            children.append(child)
            events.append(child.kind)
            return child
        def query(command, **kwargs):
            self.assertFalse(any(c.returncode is None for c in children))
            self.assertEqual(kwargs["timeout"], 10.)
            if "-version" in command:
                events.append("version")
                return SimpleNamespace(stdout="fake tool version\n")
            events.append("probe")
            stream = dict(codec_name="h264", pix_fmt="yuv420p", width=1440, height=540,
                avg_frame_rate="30/1", r_frame_rate="30/1", nb_read_frames=str(children[-1].count), duration=".5")
            return SimpleNamespace(stdout=json.dumps(dict(streams=[stream])))
        self.spawn.side_effect, self.query.side_effect = spawn, query
        with patch.dict(sys.modules, {"imageio_ffmpeg": package, "imageio_ffmpeg._definitions": definitions}), \
                patch.object(v.shutil, "which", return_value=str(binaries/"ffprobe")), \
                patch.object(v, "_tools", self.real_tools), patch.object(v, "_encode", self.real_encode), patch.object(v, "_probe", self.real_probe):
            report = self.run_video()
        self.assertTrue(report["complete"])
        self.assertEqual(events, ["version", "version"] + ["encoder", "probe", *(["decode"]*4)]*3)
        self.assertEqual([c.count for c in children if c.kind == "encoder"], [15]*3)
        for child in children:
            self.assertEqual([child.args[i+1] for i, a in enumerate(child.args) if a == "-threads"], ["1", "1"])

    real_frames = staticmethod(video._frames)
    real_tools, real_encode, real_probe = staticmethod(v._tools), staticmethod(v._encode), staticmethod(v._probe)


if __name__ == "__main__":
    unittest.main()
