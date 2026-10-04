import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from boulder_v1.runtime import mujoco_available
from boulder_v1.schema import Limb

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
class RenderDemoTests(unittest.TestCase):
    def test_static_stance_observes_authoritative_simulator(self):
        import mujoco
        from scripts import render_demo

        profile = render_demo.PROFILES["base"]
        scene = render_demo.make_synthetic_scene()
        model = render_demo.compile_model(render_demo.build_mjcf(scene, profile))
        baseline_data = mujoco.MjData(model)
        manager = render_demo.initialize_episode(model, baseline_data, scene, profile=profile)
        baseline = render_demo.simulate_static_stance(
            model, baseline_data, scene, profile, steps=40, manager=manager)
        original_render_frame = render_demo._render_frame
        original_hud = render_demo._draw_hud

        def check_frame(mj, live_model, data, scratch, renderer, camera):
            self.assertIsNot(data, scratch)
            for field in ("qpos", "qvel", "ctrl", "eq_active", "qacc_warmstart"):
                np.testing.assert_array_equal(getattr(data, field), getattr(baseline_data, field))
            image = original_render_frame(mj, live_model, data, scratch, renderer, camera)
            for field in ("qpos", "qvel", "ctrl", "eq_active", "qacc_warmstart"):
                np.testing.assert_array_equal(getattr(data, field), getattr(baseline_data, field))
            return image

        with tempfile.TemporaryDirectory() as tmpdir, \
                mock.patch.object(render_demo, "simulate_static_stance", wraps=render_demo.simulate_static_stance) as simulate, \
                mock.patch.object(render_demo, "initialize_episode", wraps=render_demo.initialize_episode) as initialize, \
                mock.patch.object(render_demo, "_render_frame", side_effect=check_frame), \
                mock.patch.object(render_demo, "_draw_hud", wraps=original_hud) as hud:
            out_file = render_demo.render_static_stance("base", Path(tmpdir), width=640, height=360)
            self.assertEqual(out_file.name, "stance_base.png")
            self.assertGreater(out_file.stat().st_size, 1000)
            with Image.open(out_file) as image:
                self.assertEqual(image.size, (640, 360))
            simulate.assert_called_once()
            initialize.assert_called_once()
            self.assertIs(simulate.call_args.kwargs["manager"].data, simulate.call_args.args[1])
            manifest = json.loads((Path(tmpdir) / "stance_base.json").read_text())
            self.assertEqual(manifest["physics_result"], render_demo._json_value(baseline))
            self.assertEqual(manifest["observation"]["contact_configuration"],
                             {Limb.LEFT_HAND.value: "H3", Limb.RIGHT_HAND.value: "H4"})
            self.assertEqual(hud.call_args.args[3]["status_label"], "STATIC OBSERVATION")
            self.assertIsNone(hud.call_args.args[3]["phase"])

    def test_short_single_transition_is_incomplete_with_observed_keyframes(self):
        from boulder_v1 import TransitionStatus
        from scripts import render_demo

        with tempfile.TemporaryDirectory() as tmpdir, \
                mock.patch.object(render_demo, "execute_transition_sequence", wraps=render_demo.execute_transition_sequence) as execute:
            res = render_demo.render_single_limb_reach_transition(
                "base", Path(tmpdir), steps=35, width=640, height=360)
            execute.assert_called_once()
            self.assertEqual(len(execute.call_args.kwargs["requests"]), 1)
            physics = res["physics_result"]
            result = physics.transition_results[0]
            self.assertFalse(physics.success)
            self.assertEqual(result.status, TransitionStatus.INCOMPLETE)
            self.assertEqual(physics.total_steps, 35)
            self.assertEqual(res["frame_count"], 37)  # Initial + 35 physics steps + terminal.
            self.assertEqual(res["resolution"], (640, 360))
            self.assertFalse(res["reattached"])
            self.assertFalse(res["eligibility_detected"])
            self.assertEqual(set(res["keyframes"]), {
                "transition_00_initial.png", "transition_01_pre_shift.png",
                "transition_02_release.png", "transition_03_support.png", "transition_endpoint.png",
            })
            manifest = json.loads(res["manifest"].read_text())
            self.assertEqual(manifest, res["metadata"])
            endpoint = manifest["endpoint"]
            self.assertEqual(endpoint["status_label"], "FAILURE/INCOMPLETE")
            self.assertEqual(endpoint["phase"], "support_phase")
            self.assertEqual(endpoint["limb"], Limb.RIGHT_HAND.value)
            self.assertEqual(endpoint["source_hold"], "H4")
            self.assertEqual(endpoint["target_hold"], "H5")
            self.assertNotIn(Limb.RIGHT_HAND.value, endpoint["contact_configuration"])
            self.assertNotIn(Limb.RIGHT_HAND.value, endpoint["active_attachments"])
            release = manifest["keyframes"]["transition_02_release.png"]
            self.assertEqual(release["phase"], "release_limb")
            self.assertNotIn(Limb.RIGHT_HAND.value, release["active_attachments"])
            self.assertTrue(all(frame["status"] == "RUNNING" for frame in manifest["frames"][:-1]))
            self.assertEqual(manifest["frames"][-1]["steps"], 35)
            self.assertTrue(res["endpoint"].exists())
            self.assertTrue(res["gif"].exists())
            if res["mp4"] is not None:
                self.assertGreater(res["mp4"].stat().st_size, 0)
            with Image.open(res["montage"]) as image:
                self.assertEqual(image.size, (2560, 720))

    def test_full_single_transition_keyframes_are_observations_not_certificates(self):
        from boulder_v1 import TransitionStatus
        from scripts import render_demo

        with tempfile.TemporaryDirectory() as tmpdir:
            res = render_demo.render_single_limb_reach_transition(
                "base", Path(tmpdir), width=320, height=180)
            result = res["physics_result"].transition_results[0]
            self.assertEqual(result.status, TransitionStatus.SUCCESS)
            self.assertEqual(result.steps, 250)
            self.assertEqual(res["frame_count"], 252)
            self.assertTrue(res["reattached"])
            self.assertTrue(res["eligibility_detected"])
            keyframes = res["metadata"]["keyframes"]
            for phase, name in (
                ("pre_shift", "transition_01_pre_shift.png"),
                ("release_limb", "transition_02_release.png"),
                ("support_phase", "transition_03_support.png"),
                ("reach_phase", "transition_04_reach.png"),
                ("attach_phase", "transition_05_attach.png"),
                ("stabilized_stance", "transition_06_stabilized.png"),
            ):
                self.assertEqual(keyframes[name]["phase"], phase)
                self.assertEqual(keyframes[name]["status"], "RUNNING")
                self.assertFalse(keyframes[name]["terminal"])
                self.assertTrue(res["keyframes"][name].exists())
            endpoint = res["metadata"]["endpoint"]
            self.assertEqual(endpoint["status"], "SUCCESS")
            self.assertEqual(endpoint["contact_configuration"][Limb.RIGHT_HAND.value], "H5")
            self.assertEqual(endpoint["steps"], 250)

    def test_short_sequence_halts_after_incomplete_first_move(self):
        from boulder_v1 import TransitionStatus
        from scripts import render_demo

        with tempfile.TemporaryDirectory() as tmpdir:
            res = render_demo.render_transition_sequence(
                "base", Path(tmpdir), steps_per_move=40, width=640, height=360)
            physics = res["physics_result"]
            self.assertFalse(physics.success)
            self.assertEqual(physics.failed_move_index, 0)
            self.assertEqual(physics.completed_moves, 0)
            self.assertEqual(len(physics.transition_results), 1)
            self.assertEqual(physics.transition_results[0].status, TransitionStatus.INCOMPLETE)
            self.assertEqual(physics.total_steps, 40)
            self.assertEqual(res["frame_count"], 26)  # Subsampled steps, phase events, initial, terminal.
            self.assertEqual(set(res["keyframes"]), {"00_initial", "01_move1_rh"})
            self.assertEqual({frame["move_index"] for frame in res["metadata"]["frames"]}, {0})
            endpoint = res["metadata"]["endpoint"]
            self.assertEqual(endpoint["phase"], "reach_phase")
            self.assertEqual(endpoint["status_label"], "FAILURE/INCOMPLETE")
            self.assertNotIn(Limb.RIGHT_HAND, physics.final_contact_configuration)
            self.assertEqual(physics.final_contact_configuration[Limb.LEFT_FOOT], "H1")
            self.assertEqual(physics.final_contact_configuration[Limb.LEFT_HAND], "H3")
            with Image.open(res["montage"]) as image:
                self.assertEqual(image.size, (1280, 720))

    def test_captured_then_lost_target_is_not_reported_as_reattached(self):
        from boulder_v1 import GraspManager, TransitionRequest, TransitionStatus
        from scripts import render_demo

        def break_after_capture(manager, profile):
            if manager.contact_configuration().get(Limb.RIGHT_HAND) == "H5":
                manager.detach(Limb.RIGHT_HAND)
                return {Limb.RIGHT_HAND: mock.Mock(maintain=False)}
            return {}

        with tempfile.TemporaryDirectory() as tmpdir, \
                mock.patch.object(GraspManager, "evaluate_and_update", autospec=True, side_effect=break_after_capture):
            res = render_demo._render_transitions(
                "base", Path(tmpdir), [TransitionRequest(Limb.RIGHT_HAND, "H4", "H5", check_grip=True)],
                30, 320, 180, False, sequence=False)
            result = res["physics_result"].transition_results[0]
            self.assertEqual(result.status, TransitionStatus.GRIP_FAILURE)
            self.assertTrue(result.target_captured)
            self.assertNotIn(Limb.RIGHT_HAND, result.final_contact_configuration)
            self.assertFalse(res["reattached"])
            manifest = json.loads(res["manifest"].read_text())
            self.assertTrue(manifest["physics_result"]["transition_results"][0]["target_captured"])
            self.assertEqual(manifest["endpoint"]["status_label"], "FAILURE/GRIP_FAILURE")
            self.assertEqual(manifest["endpoint"]["phase"], "attach_phase")
            self.assertNotIn(Limb.RIGHT_HAND.value, manifest["endpoint"]["contact_configuration"])
            self.assertNotIn(Limb.RIGHT_HAND.value, manifest["endpoint"]["active_attachments"])
            self.assertTrue(res["endpoint"].exists())

    def test_controlled_capture_refusal_and_observer_physics_equality(self):
        import mujoco
        from boulder_v1 import GraspManager, TransitionRequest, TransitionStatus
        from scripts import render_demo

        original_can_attach = GraspManager.can_attach

        def refuse_capture(manager, limb, region, *args, **kwargs):
            if limb == Limb.LEFT_HAND and region.id == "H7":
                return False
            return original_can_attach(manager, limb, region, *args, **kwargs)

        # Corrected mass/inertia, shoulder ROM and collision proxies allow normal
        # long-profile success. Inject only a capture gate, not a fake result/pose.
        self.enterContext(mock.patch.object(
            GraspManager, "can_attach", autospec=True, side_effect=refuse_capture))
        profile = render_demo.PROFILES["long_reach_lower_grip"]
        scene = render_demo.make_synthetic_scene()
        model = render_demo.compile_model(render_demo.build_mjcf(scene, profile))
        data = mujoco.MjData(model)
        manager = render_demo.initialize_episode(model, data, scene, profile=profile, attach_feet=True)
        requests = [
            TransitionRequest(Limb.RIGHT_HAND, "H4", "H5"),
            TransitionRequest(Limb.LEFT_FOOT, "H1", "H6"),
            TransitionRequest(Limb.LEFT_HAND, "H3", "H7"),
        ]
        baseline = render_demo.execute_transition_sequence(
            model, data, scene, profile, requests, manager=manager)
        original_render_frame = render_demo._render_frame
        state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        original_hud = render_demo._draw_hud

        def check_observer(mj, live_model, live_data, scratch, renderer, camera):
            before = np.empty(mj.mj_stateSize(live_model, state_spec))
            after = np.empty_like(before)
            mj.mj_getState(live_model, live_data, before, state_spec)
            self.assertIsNot(live_data, scratch)
            image = original_render_frame(mj, live_model, live_data, scratch, renderer, camera)
            mj.mj_getState(live_model, live_data, after, state_spec)
            np.testing.assert_array_equal(before, after)
            return image

        with tempfile.TemporaryDirectory() as tmpdir, \
                mock.patch.object(render_demo, "_render_frame", side_effect=check_observer) as observer, \
                mock.patch.object(render_demo, "_draw_hud", wraps=original_hud) as hud, \
                mock.patch.object(render_demo, "generate_transition_montage", wraps=render_demo.generate_transition_montage) as montage:
            res = render_demo.render_transition_sequence(
                profile.name, Path(tmpdir), width=320, height=180)
            physics = res["physics_result"]
            self.assertEqual(render_demo._json_value(physics), render_demo._json_value(baseline))
            self.assertEqual(observer.call_count, res["frame_count"])
            self.assertFalse(physics.success)
            self.assertEqual(physics.completed_moves, 2)
            self.assertEqual(physics.failed_move_index, 2)
            self.assertEqual([result.status for result in physics.transition_results],
                             [TransitionStatus.SUCCESS, TransitionStatus.SUCCESS, TransitionStatus.ATTACH_FAILURE])
            self.assertEqual(physics.total_steps, 710)
            self.assertEqual([result.steps for result in physics.transition_results], [250, 250, 210])
            self.assertFalse(physics.transition_results[-1].target_captured)
            self.assertFalse(physics.transition_results[-1].eligibility_detected)
            self.assertNotIn(Limb.LEFT_HAND, physics.final_contact_configuration)
            np.testing.assert_array_equal(physics.final_state_summary.qpos, data.qpos)
            np.testing.assert_array_equal(physics.final_state_summary.qvel, data.qvel)
            np.testing.assert_array_equal(physics.final_state_summary.ctrl, data.ctrl)
            np.testing.assert_array_equal(physics.final_state_summary.eq_active, data.eq_active)
            np.testing.assert_array_equal(physics.final_state_summary.qacc_warmstart, data.qacc_warmstart)
            endpoint = res["metadata"]["endpoint"]
            self.assertEqual(endpoint["status_label"], "FAILURE/ATTACH_FAILURE")
            self.assertEqual(endpoint["move_index"], 2)
            self.assertEqual(endpoint["limb"], Limb.LEFT_HAND.value)
            self.assertEqual(endpoint["source_hold"], "H3")
            self.assertEqual(endpoint["target_hold"], "H7")
            self.assertEqual(endpoint["phase"], physics.transition_results[-1].phases_traversed[-1])
            expected_contacts = {Limb.RIGHT_HAND.value: "H5", Limb.LEFT_FOOT.value: "H6",
                                 Limb.RIGHT_FOOT.value: "H2"}
            self.assertEqual(endpoint["contact_configuration"], expected_contacts)
            self.assertEqual(set(endpoint["active_attachments"]), set(expected_contacts))
            self.assertEqual(physics.final_contact_configuration, manager.contact_configuration())
            for limb, attachment in manager.active_attachments().items():
                self.assertTrue(data.eq_active[attachment.eq_id])
                self.assertEqual(endpoint["active_attachments"][limb.value]["eq_name"], attachment.eq_name)
                self.assertEqual(endpoint["active_attachments"][limb.value]["region"]["id"], attachment.region.id)
            for hold in ("H3", "H7"):
                self.assertFalse(data.eq_active[model.equality(f"grasp_left_hand_{hold}").id])
            self.assertEqual(hud.call_args.args[3], endpoint)
            self.assertIn("FAILURE/ATTACH_FAILURE", montage.call_args.args[2]["03_move3_lh"])
            manifest = json.loads(res["manifest"].read_text())
            self.assertEqual(manifest["physics_result"], render_demo._json_value(baseline))
            self.assertTrue(res["endpoint"].exists())
            self.assertTrue(res["keyframes"]["03_move3_lh"].exists())
            frames = manifest["frames"]
            self.assertEqual(len(frames), res["frame_count"])
            self.assertEqual({frame["move_index"] for frame in frames}, {0, 1, 2})
            self.assertEqual([frame["steps"] for frame in frames if frame["terminal"]], [250, 250, 210])
            for index in (1, 2):
                previous = next(frame for frame in frames if frame["move_index"] == index - 1 and frame["terminal"])
                initial = next(frame for frame in frames if frame["move_index"] == index)
                self.assertEqual(initial["time"], previous["time"])
                self.assertEqual(initial["contact_configuration"], previous["contact_configuration"])
                self.assertEqual(initial["steps"], 0)

    def test_validation_and_export_failure_keep_endpoint_and_manifest(self):
        from boulder_v1 import TransitionStatus
        from scripts import render_demo

        original_save = Image.Image.save

        def save(image, path, *args, **kwargs):
            if Path(path).suffix == ".gif":
                raise RuntimeError("GIF unavailable")
            return original_save(image, path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir, \
                mock.patch("imageio.v3.imwrite", side_effect=RuntimeError("MP4 unavailable")), \
                mock.patch.object(Image.Image, "save", autospec=True, side_effect=save):
            res = render_demo.render_single_limb_reach_transition(
                "base", Path(tmpdir), from_region_id="H4", to_region_id="H4",
                width=320, height=180, save_keyframes=False)
            self.assertEqual(res["status"], TransitionStatus.INVALID_REQUEST)
            self.assertEqual(res["physics_result"].total_steps, 0)
            self.assertEqual(res["frame_count"], 1)  # Rejected requests emit only a terminal observation.
            self.assertEqual(res["keyframes"], {})
            self.assertIsNone(res["mp4"])
            self.assertIsNone(res["gif"])
            self.assertIsNone(res["montage"])
            self.assertTrue(res["endpoint"].exists())
            manifest = json.loads(res["manifest"].read_text())
            self.assertEqual(set(manifest["export_errors"]), {"mp4", "gif"})
            self.assertEqual(manifest["endpoint"]["status_label"], "FAILURE/INVALID_REQUEST")
            self.assertIsNone(manifest["endpoint"]["phase"])
            self.assertEqual(manifest["endpoint"]["contact_configuration"][Limb.RIGHT_HAND.value], "H4")
            self.assertEqual(manifest["frames"], [manifest["endpoint"]])
            self.assertTrue(manifest["frames"][0]["terminal"])

    def test_numerical_failures_preserve_actual_endpoint_without_fake_pose(self):
        import mujoco
        from boulder_v1 import TransitionStatus
        from scripts import render_demo

        real_step = mujoco.mj_step
        initialize = render_demo.initialize_episode
        render_frame = render_demo._render_frame
        warnings = []
        # Capture native warnings without creating MuJoCo's default log file.
        self.addCleanup(mujoco.set_mju_user_warning, mujoco.get_mju_user_warning())
        mujoco.set_mju_user_warning(warnings.append)
        for failure in ("nan", "native_recovery"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmpdir:
                live = []

                def initialize_failure(*args, **kwargs):
                    manager = initialize(*args, **kwargs)
                    live.append(manager.data)
                    if failure == "native_recovery":
                        manager.data.qfrc_applied[:] = 1e30
                    return manager

                def step(model, data):
                    self.assertIs(data, live[0])
                    real_step(model, data)
                    if failure == "nan":
                        data.qpos[2] = float("nan")

                def check_frame(mj, model, data, scratch, renderer, camera):
                    self.assertIsNot(data, live[0])
                    self.assertTrue(np.isfinite(data.qpos).all())
                    return render_frame(mj, model, data, scratch, renderer, camera)

                with mock.patch.object(render_demo, "initialize_episode", side_effect=initialize_failure), \
                        mock.patch.object(mujoco, "mj_step", side_effect=step) as integrate, \
                        mock.patch.object(render_demo, "_render_frame", side_effect=check_frame) as render:
                    res = render_demo.render_transition_sequence(
                        "base", Path(tmpdir), width=320, height=180, save_keyframes=False)
                integrate.assert_called_once()
                physics = res["physics_result"]
                self.assertFalse(physics.success)
                self.assertEqual(physics.failed_move_index, 0)
                self.assertEqual(physics.total_steps, 1)
                self.assertEqual(len(physics.transition_results), 1)
                self.assertEqual(res["status"], TransitionStatus.NONFINITE_STATE)
                self.assertFalse(res["reattached"])
                self.assertEqual(res["frame_count"], 2)
                manifest = json.loads(res["manifest"].read_text())
                self.assertEqual(manifest, res["metadata"])
                endpoint = manifest["endpoint"]
                self.assertEqual(endpoint["status_label"], "FAILURE/NONFINITE_STATE")
                self.assertEqual(endpoint["phase"], "initial_stance")
                self.assertEqual(endpoint["steps"], 1)
                self.assertTrue(endpoint["terminal"])
                self.assertEqual(endpoint["contact_configuration"],
                                 manifest["physics_result"]["final_contact_configuration"])
                self.assertEqual(set(endpoint["active_attachments"]), set(endpoint["contact_configuration"]))
                state = physics.final_state_summary
                for field in ("qpos", "qvel", "eq_active", "ctrl", "qacc_warmstart"):
                    np.testing.assert_array_equal(getattr(state, field), getattr(live[0], field))
                with Image.open(res["endpoint"]) as image:
                    self.assertEqual(image.size, (320, 180))
                    if failure == "nan":
                        self.assertEqual(image.getpixel((0, 0)), (10, 14, 22))
                        self.assertEqual(image.getpixel((319, 179)), (10, 14, 22))
                if failure == "nan":
                    self.assertEqual(render.call_count, 1)  # Only the valid initial pose is rendered.
                    self.assertFalse(state.finite)
                    self.assertTrue(np.isnan(state.qpos[2]))
                    self.assertIsNone(endpoint["root_pos"][2])
                    self.assertFalse(endpoint["finite"])
                    self.assertFalse(endpoint["pose_available"])
                    self.assertIsNone(manifest["physics_result"]["final_state_summary"]["qpos"][2])
                    invalid_hud = {**endpoint, "time": float("nan"), "root_pos": [0, 0, float("nan")]}
                    for metadata in (invalid_hud, render_demo._json_value(invalid_hud)):
                        with mock.patch.object(render_demo.ImageDraw, "Draw") as draw:
                            render_demo._draw_hud(Image.new("RGB", (320, 180)), "Failure", "base", metadata)
                        texts = [call.args[1] for call in draw.return_value.text.call_args_list]
                        self.assertIn("Step 1 | t=nonfinite | z=nonfinite", texts)
                        self.assertIn("POSE UNAVAILABLE: nonfinite state", texts)
                else:
                    self.assertEqual(endpoint["contact_configuration"], {})
                    self.assertEqual(endpoint["active_attachments"], {})
                    self.assertFalse(any(state.eq_active))
                    self.assertGreater(live[0].warning[mujoco.mjtWarning.mjWARN_BADQACC].number, 0)
                    self.assertTrue(any("QACC" in warning for warning in warnings))

    def test_cli_exit_status_and_artifacts(self):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        for mode, expected_code in (("stance", 0), ("sequence", 1)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmpdir:
                proc = subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / "render_demo.py"), "--mode", mode,
                     "--profile", "base", "--width", "320", "--height", "180",
                     "--steps", "40", "--no-keyframes", "--output", tmpdir],
                    cwd=ROOT, env=env, capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, expected_code, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
                self.assertNotIn("[SUCCESS]", proc.stdout)
                if mode == "stance":
                    self.assertTrue((Path(tmpdir) / "stance_compact_strong.png").exists())
                    self.assertTrue((Path(tmpdir) / "stance_base.png").exists())
                else:
                    self.assertIn("FAILURE/INCOMPLETE", proc.stdout)
                    manifest = json.loads((Path(tmpdir) / "sequence_base.json").read_text())
                    self.assertFalse(manifest["success"])
                    self.assertEqual(manifest["physics_result"]["failed_move_index"], 0)
                    self.assertTrue(Path(manifest["artifacts"]["endpoint"]).exists())
                    self.assertEqual(manifest["artifacts"]["keyframes"], {})

    def test_cli_production_sequence_success_preserves_live_endpoint_and_manifest(self):
        from scripts import render_demo

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "render_demo.py"), "--mode", "sequence",
                 "--profile", "long_reach_lower_grip", "--width", "320", "--height", "180",
                 "--no-keyframes", "--output", tmpdir],
                cwd=ROOT, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
            self.assertIn("[SUCCESS]", proc.stdout)
            self.assertNotIn("FAILURE/", proc.stdout)
            manifest = json.loads((Path(tmpdir) / "sequence_long_reach_lower_grip.json").read_text())
            # Model corrections invalidate the old physical-failure expectation;
            # SUCCESS records scripted completion, not a feasibility certificate.
            self.assertTrue(manifest["success"])
            self.assertEqual(manifest["status"], "SUCCESS")
            self.assertEqual(manifest["resolution"], [320, 180])
            self.assertEqual([(request["steps"], request["settle_steps_after"])
                              for request in manifest["requests"]], [(210, 40)] * 3)
            physics = manifest["physics_result"]
            self.assertTrue(physics["success"])
            self.assertEqual(physics["completed_moves"], 3)
            self.assertIsNone(physics["failed_move_index"])
            self.assertEqual(physics["total_steps"], 750)
            self.assertAlmostEqual(physics["total_time"], 1.5)
            self.assertEqual([result["status"] for result in physics["transition_results"]],
                             ["SUCCESS"] * 3)
            self.assertEqual([result["steps"] for result in physics["transition_results"]], [250] * 3)
            self.assertTrue(physics["transition_results"][-1]["target_captured"])
            self.assertTrue(physics["transition_results"][-1]["eligibility_detected"])
            endpoint = manifest["endpoint"]
            self.assertEqual(endpoint["status_label"], "SUCCESS")
            self.assertTrue(endpoint["terminal"])
            self.assertEqual(endpoint["move_index"], 2)
            self.assertEqual(endpoint["limb"], Limb.LEFT_HAND.value)
            self.assertEqual((endpoint["source_hold"], endpoint["target_hold"]), ("H3", "H7"))
            self.assertEqual(endpoint["phase"], physics["transition_results"][-1]["phases_traversed"][-1])
            self.assertEqual(endpoint["phase"], "stabilized_stance")
            contacts = {Limb.RIGHT_HAND.value: "H5", Limb.LEFT_FOOT.value: "H6",
                        Limb.RIGHT_FOOT.value: "H2", Limb.LEFT_HAND.value: "H7"}
            self.assertEqual(endpoint["contact_configuration"], contacts)
            self.assertEqual(physics["final_contact_configuration"], contacts)
            self.assertEqual(set(endpoint["active_attachments"]), set(contacts))
            model = render_demo.compile_model(render_demo.build_mjcf(
                render_demo.make_synthetic_scene(), render_demo.PROFILES["long_reach_lower_grip"]))
            constraints = {limb: f"grasp_{limb.lower()}_{hold}" for limb, hold in contacts.items()}
            self.assertEqual(physics["final_state_summary"]["attachment_constraints"], constraints)
            self.assertEqual({index for index, active in enumerate(physics["final_state_summary"]["eq_active"])
                              if active}, {model.equality(name).id for name in constraints.values()})
            for limb, hold in contacts.items():
                attachment = endpoint["active_attachments"][limb]
                self.assertEqual(attachment["limb"], limb)
                self.assertEqual(attachment["region"]["id"], hold)
                self.assertEqual(attachment["eq_name"], constraints[limb])
                self.assertEqual(attachment["eq_id"], model.equality(constraints[limb]).id)
            self.assertEqual(endpoint["steps"], 250)
            self.assertAlmostEqual(endpoint["time"], 1.5)
            self.assertTrue(endpoint["finite"])
            self.assertTrue(endpoint["pose_available"])
            self.assertEqual([frame["steps"] for frame in manifest["frames"] if frame["terminal"]], [250] * 3)
            self.assertEqual(manifest["frames"][-1], endpoint)
            self.assertEqual(manifest["artifacts"]["keyframes"], {})
            endpoint_path = Path(manifest["artifacts"]["endpoint"])
            self.assertTrue(endpoint_path.exists())
            with Image.open(endpoint_path) as image:
                self.assertEqual(image.size, (320, 180))

    def test_renderer_closed_when_observation_raises(self):
        import mujoco
        from scripts import render_demo

        for render in (render_demo.render_static_stance, render_demo.render_single_limb_reach_transition):
            with self.subTest(render=render.__name__), tempfile.TemporaryDirectory() as tmpdir:
                renderer = mock.Mock()
                with mock.patch.object(mujoco, "Renderer", return_value=renderer), \
                        mock.patch.object(render_demo, "_render_frame", side_effect=RuntimeError("render failed")):
                    with self.assertRaisesRegex(RuntimeError, "render failed"):
                        render("base", Path(tmpdir), width=320, height=180)
                renderer.close.assert_called_once_with()
