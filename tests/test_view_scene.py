from contextlib import nullcontext, redirect_stdout
from io import StringIO
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from boulder_v1 import (
    ClimberProfile, GraspManager, Limb, TransitionStatus,
    build_mjcf, compile_model, make_synthetic_scene,
)
from boulder_v1.runtime import mujoco_available
from scripts import view_scene
from scripts.view_scene import PROFILES, configure_camera, validate_scene_headlessly


def _integration_state(model, data):
    import mujoco

    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return tuple(state)


class _FakeViewer:
    def __init__(self, close_after=None, overlay=True):
        import mujoco

        self.cam = mujoco.MjvCamera()
        self.model = None
        self.data = None
        self.live_model = None
        self.live_data = None
        self.result = None
        self.closed = False
        self.close_after = close_after
        self.snapshots = []
        self.live_snapshots = []
        self.text_frames = []
        self.frozen_frames = 0
        if overlay:
            self.set_texts = self.text_frames.append

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def is_running(self):
        return not self.closed

    def launch(self, model, data):
        import mujoco

        self.model, self.data = model, data
        # The installed passive launcher forwards its supplied data before returning.
        mujoco.mj_forward(model, data)
        return self

    def lock(self):
        return nullcontext()

    def sync(self):
        import mujoco

        self.snapshots.append((
            float(self.data.time), tuple(self.data.qpos), tuple(self.data.qvel),
            tuple(self.data.eq_active), tuple(self.data.ctrl),
        ))
        if self.live_data is not None:
            self.live_snapshots.append(_integration_state(self.live_model, self.live_data))
        # Emulate native GUI forwarding, resets, controls, equalities, and perturbations.
        mujoco.mj_forward(self.model, self.data)
        self.data.qacc_warmstart[:] = 123.0
        self.data.time += 1.0
        self.data.qpos[0] += 0.5
        self.data.qvel[:] = 0.5
        self.data.ctrl[:] = 0.25
        self.data.eq_active[:] = False
        self.data.xfrc_applied[:] = 25.0
        self.data.qfrc_applied[:] = 25.0
        self.model.opt.gravity[2] = -1.0
        self.model.opt.timestep = 0.003
        if self.result is not None:
            self.frozen_frames += 1
            if self.frozen_frames >= 3:
                self.closed = True
        if self.close_after is not None and len(self.snapshots) >= self.close_after:
            self.closed = True


@unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
class ViewSceneTests(unittest.TestCase):
    def test_headless_validation_base_profile(self):
        self.assertTrue(validate_scene_headlessly("base", mode="stance", steps=50, verbose=False))
        self.assertFalse(validate_scene_headlessly("base", mode="transition", steps=50, verbose=False))
        self.assertTrue(validate_scene_headlessly("base", mode="pose", steps=50, verbose=False))
        self.assertTrue(validate_scene_headlessly("base", mode="free", steps=50, verbose=False))

    def test_headless_validation_all_profiles(self):
        for profile_name in PROFILES:
            with self.subTest(profile=profile_name):
                self.assertTrue(validate_scene_headlessly(profile_name, mode="stance", steps=50, verbose=False))
                self.assertFalse(validate_scene_headlessly(profile_name, mode="transition", steps=50, verbose=False))
                self.assertTrue(validate_scene_headlessly(profile_name, mode="transition", steps=210, verbose=False))
                self.assertTrue(validate_scene_headlessly(profile_name, mode="sequence", verbose=False))
                self.assertTrue(validate_scene_headlessly(profile_name, mode="pose", steps=50, verbose=False))
                self.assertTrue(validate_scene_headlessly(profile_name, mode="free", steps=50, verbose=False))

    def test_headless_sequence_success(self):
        output = StringIO()
        with redirect_stdout(output):
            self.assertTrue(validate_scene_headlessly("base", mode="sequence", steps=210))
        text = output.getvalue()
        self.assertIn("Completed moves: 3/3", text)
        self.assertIn("Total steps: 750", text)
        for move in (
            "Move 1/3: RIGHT_HAND H4 -> H5 status=SUCCESS",
            "Move 2/3: LEFT_FOOT H1 -> H6 status=SUCCESS",
            "Move 3/3: LEFT_HAND H3 -> H7 status=SUCCESS",
        ):
            self.assertIn(move, text)
        final_contacts = next(line for line in text.splitlines() if "Final attachments:" in line)
        for contact in ("RIGHT_HAND:H5", "LEFT_FOOT:H6", "LEFT_HAND:H7", "RIGHT_FOOT:H2"):
            self.assertIn(contact, final_contacts)
        self.assertIn("Finite: True", text)
        self.assertIn("duration:", text)
        self.assertIn("[SUCCESS] Requested movement completed", text)

    def test_headless_controlled_capture_refusal(self):
        original_can_attach = GraspManager.can_attach

        def refuse_capture(manager, limb, region, *args, **kwargs):
            if limb == Limb.LEFT_HAND and region.id == "H7":
                return False
            return original_can_attach(manager, limb, region, *args, **kwargs)

        output = StringIO()
        # The corrected model normally succeeds; exercise a real trajectory with
        # only LH/H7 eligibility refused, leaving native stepping/results intact.
        with redirect_stdout(output), patch.object(
            GraspManager, "can_attach", autospec=True, side_effect=refuse_capture
        ), patch.object(view_scene, "_report_sequence_result", wraps=view_scene._report_sequence_result) as report:
            self.assertFalse(validate_scene_headlessly("long_reach_lower_grip", mode="sequence"))
        report.assert_called_once()
        result = report.call_args.args[0]
        self.assertFalse(result.success)
        self.assertEqual(result.completed_moves, 2)
        self.assertEqual(result.failed_move_index, 2)
        self.assertEqual(result.total_steps, 710)
        self.assertEqual([move.status for move in result.transition_results],
                         [TransitionStatus.SUCCESS, TransitionStatus.SUCCESS, TransitionStatus.ATTACH_FAILURE])
        self.assertEqual([move.steps for move in result.transition_results], [250, 250, 210])
        self.assertEqual(result.final_contact_configuration,
                         {Limb.RIGHT_HAND: "H5", Limb.LEFT_FOOT: "H6", Limb.RIGHT_FOOT: "H2"})
        self.assertFalse(result.transition_results[-1].target_captured)
        self.assertFalse(result.transition_results[-1].eligibility_detected)
        text = output.getvalue()
        self.assertIn("Completed moves: 2/3", text)
        self.assertIn("Failed move: 3", text)
        self.assertIn("Move 3/3: LEFT_HAND H3 -> H7 status=ATTACH_FAILURE", text)
        self.assertIn("Total steps: 710", text)
        final_contacts = next(line for line in text.splitlines() if "Final attachments:" in line)
        self.assertNotIn("LEFT_HAND:", final_contacts)
        self.assertIn("RIGHT_HAND:H5", final_contacts)
        self.assertIn("LEFT_FOOT:H6", final_contacts)
        self.assertIn("RIGHT_FOOT:H2", final_contacts)
        self.assertIn("[FAILURE]", text)
        self.assertNotIn("[SUCCESS]", text)

    def test_headless_insufficient_budget_is_not_expanded(self):
        for mode in ("transition", "sequence"):
            with self.subTest(mode=mode):
                output = StringIO()
                with redirect_stdout(output), patch.object(
                    view_scene, "initialize_episode", wraps=view_scene.initialize_episode
                ) as initialize:
                    self.assertFalse(validate_scene_headlessly("base", mode=mode, steps=50))
                initialize.assert_called_once()
                self.assertTrue(initialize.call_args.kwargs["attach_feet"])
                text = output.getvalue()
                self.assertIn("status=INCOMPLETE", text)
                self.assertIn("Steps: 50;", text)
                self.assertIn("Total steps: 50;", text)
                self.assertNotIn("Move 2/", text)
                self.assertNotIn("[SUCCESS]", text)

    @unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
    def test_camera_framing_derived_from_model_stat(self):
        import mujoco
        scene = make_synthetic_scene()
        model = compile_model(build_mjcf(scene, ClimberProfile(name="base")))
        cam = mujoco.MjvCamera()
        configure_camera(cam, model)

        # Distance should comfortably encompass model extent (~3.78m * 1.15)
        self.assertAlmostEqual(cam.distance, float(model.stat.extent * 1.15), places=3)
        self.assertGreater(cam.distance, 4.0)

        # Lookat should center between wall and climber, at mid-wall height
        self.assertEqual(cam.lookat[0], float(model.stat.center[0]))
        self.assertAlmostEqual(cam.lookat[1], float(model.stat.center[1] - 0.30), places=3)
        self.assertAlmostEqual(cam.lookat[2], float(model.stat.center[2] * 0.95), places=3)

        # Camera angle should provide slight 3D perspective
        self.assertEqual(cam.azimuth, 105.0)
        self.assertEqual(cam.elevation, -12.0)

    def test_cli_headless_flag(self):
        root = Path(__file__).resolve().parents[1]
        for mode in ("stance", "transition", "sequence", "pose", "free"):
            with self.subTest(mode=mode):
                cmd = [sys.executable, str(root / "scripts" / "view_scene.py"), "--headless", "--mode", mode]
                proc = subprocess.run(
                    cmd,
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
                self.assertIn("[SUCCESS]", proc.stdout)
                self.assertIn("left_hand_site", proc.stdout)
                self.assertIn("right_hand_site", proc.stdout)
                self.assertIn("left_foot_site", proc.stdout)
                self.assertIn("right_foot_site", proc.stdout)
                if mode in ("pose", "free"):
                    self.assertIn("NOT transition validation", proc.stdout)

    def test_cli_movement_failures_exit_one(self):
        root = Path(__file__).resolve().parents[1]
        for profile, mode, steps, status in (
            ("base", "transition", 50, "INCOMPLETE"),
            ("base", "sequence", 50, "INCOMPLETE"),
            ("long_reach_lower_grip", "sequence", 50, "INCOMPLETE"),
        ):
            with self.subTest(profile=profile, mode=mode, steps=steps):
                proc = subprocess.run(
                    [sys.executable, str(root / "scripts" / "view_scene.py"), "--headless",
                     "--profile", profile, "--mode", mode, "--steps", str(steps)],
                    cwd=str(root), capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc.returncode, 1, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
                self.assertIn(f"status={status}", proc.stdout)
                self.assertIn("[FAILURE]", proc.stdout)
                self.assertNotIn("[SUCCESS]", proc.stdout)

    def test_main_default_budget_and_ssh_failure_exit(self):
        for flags in (["--headless"], []):
            output = StringIO()
            with self.subTest(flags=flags), redirect_stdout(output), patch.object(
                sys, "argv", ["view_scene.py", "--mode", "transition", *flags]
            ), patch.object(view_scene, "is_ssh_session", return_value=True), patch.object(
                view_scene, "validate_scene_headlessly", return_value=False
            ) as validate:
                self.assertEqual(view_scene.main(), 1)
                validate.assert_called_once_with(profile_name="base", mode="transition", steps=210)
            if not flags:
                text = output.getvalue()
                self.assertNotIn("Windows", text)
                self.assertNotIn("PowerShell", text)
                self.assertIn("graphical desktop terminal", text)
                self.assertIn(repr(sys.executable), text)
                self.assertIn(repr(str(view_scene.HERE / "scripts" / "view_scene.py")), text)
                self.assertIn("--gui --profile base --mode transition --steps 210", text)

    def test_main_gui_failure_does_not_rerun_headlessly(self):
        with redirect_stdout(StringIO()), patch.object(
            sys, "argv", ["view_scene.py", "--gui", "--mode", "sequence", "--steps", "50"]
        ), patch.object(view_scene, "launch_visual_viewer", side_effect=RuntimeError("observer failed")) as launch, patch.object(
            view_scene, "validate_scene_headlessly"
        ) as validate:
            self.assertEqual(view_scene.main(), 1)
            launch.assert_called_once_with(profile_name="base", mode="sequence", duration=None, steps=50)
            validate.assert_not_called()

    def test_interactive_executor_matches_headless_and_freezes_endpoint(self):
        import mujoco.viewer

        original_can_attach = GraspManager.can_attach

        def refuse_capture(manager, limb, region, *args, **kwargs):
            if limb == Limb.LEFT_HAND and region.id == "H7":
                return False
            return original_can_attach(manager, limb, region, *args, **kwargs)

        for profile, mode, steps, success, overlay, injected in (
            ("base", "transition", 210, True, True, False),
            ("base", "sequence", 210, True, True, False),
            ("long_reach_lower_grip", "sequence", 210, True, True, False),
            ("long_reach_lower_grip", "sequence", 210, False, True, True),
            ("base", "transition", 50, False, False, False),
        ):
            # Apply the same capture-only fault to baseline and GUI execution.
            with self.subTest(profile=profile, mode=mode, steps=steps, injected=injected), (
                patch.object(GraspManager, "can_attach", autospec=True, side_effect=refuse_capture)
                if injected else nullcontext()
            ):
                viewer = _FakeViewer(overlay=overlay)
                output = StringIO()
                executor = view_scene.execute_transition_sequence
                initializer = view_scene.initialize_episode
                observations = []
                scene = make_synthetic_scene()
                baseline_model = compile_model(build_mjcf(scene, PROFILES[profile]))
                baseline_data = mujoco.MjData(baseline_model)
                baseline_manager = initializer(
                    baseline_model, baseline_data, scene, profile=PROFILES[profile], attach_feet=True
                )
                baseline = executor(
                    baseline_model, baseline_data, scene, PROFILES[profile],
                    view_scene._transition_requests(mode, steps), manager=baseline_manager,
                )

                def initialize(model, data, *args, **kwargs):
                    manager = initializer(model, data, *args, **kwargs)
                    viewer.live_model, viewer.live_data = model, data
                    return manager

                def execute(*args, **kwargs):
                    callback = kwargs["frame_callback"]

                    def observe(observation, data, manager):
                        self.assertIsNot(data, viewer.data)
                        before = _integration_state(args[0], data)
                        contacts = manager.contact_configuration()
                        callback(observation, data, manager)
                        self.assertEqual(before, _integration_state(args[0], data))
                        self.assertEqual(contacts, manager.contact_configuration())
                        observations.append(observation)

                    kwargs["frame_callback"] = observe
                    self.assertTrue(all(request.steps == steps for request in args[4]))
                    self.assertEqual(len(args[4]), 3 if mode == "sequence" else 1)
                    viewer.result = executor(*args, **kwargs)
                    return viewer.result

                with redirect_stdout(output), patch.object(
                    mujoco.viewer, "launch_passive", side_effect=viewer.launch
                ), patch.object(view_scene, "initialize_episode", side_effect=initialize) as initialize_call, patch.object(
                    view_scene, "execute_transition_sequence", side_effect=execute
                ) as run, patch.object(view_scene.time, "sleep"), patch.object(
                    view_scene, "compute_pose_control", side_effect=AssertionError("viewer must not control transitions")
                ):
                    self.assertEqual(view_scene.launch_visual_viewer(profile, mode, steps=steps), 0 if success else 1)
                initialize_call.assert_called_once()
                run.assert_called_once()
                self.assertTrue(initialize_call.call_args.kwargs["attach_feet"])
                self.assertIsNot(viewer.model, viewer.live_model)
                self.assertIsNot(viewer.data, viewer.live_data)
                self.assertFalse(np.shares_memory(viewer.model.eq_data, viewer.live_model.eq_data))
                self.assertFalse(np.shares_memory(viewer.model.opt.gravity, viewer.live_model.opt.gravity))
                self.assertFalse(np.shares_memory(viewer.data.qacc_warmstart, viewer.live_data.qacc_warmstart))
                self.assertEqual(viewer.result, baseline)
                self.assertEqual(viewer.result.success, success)
                if injected:
                    self.assertEqual(viewer.result.failed_move_index, 2)
                    self.assertEqual(viewer.result.completed_moves, 2)
                    self.assertEqual(viewer.result.total_steps, 710)
                    self.assertEqual([move.status for move in viewer.result.transition_results],
                                     [TransitionStatus.SUCCESS, TransitionStatus.SUCCESS, TransitionStatus.ATTACH_FAILURE])
                    self.assertEqual([move.steps for move in viewer.result.transition_results], [250, 250, 210])
                    self.assertNotIn(Limb.LEFT_HAND, viewer.result.final_contact_configuration)
                    self.assertFalse(viewer.result.transition_results[-1].target_captured)
                    self.assertFalse(viewer.result.transition_results[-1].eligibility_detected)
                    for hold in ("H3", "H7"):
                        self.assertFalse(viewer.live_data.eq_active[
                            viewer.live_model.equality(f"grasp_left_hand_{hold}").id])
                self.assertEqual(viewer.frozen_frames, 3)
                self.assertEqual(viewer.snapshots[-4:], [viewer.snapshots[-1]] * 4)
                self.assertEqual(viewer.live_snapshots[-4:], [viewer.live_snapshots[-1]] * 4)
                self.assertEqual(_integration_state(viewer.live_model, viewer.live_data), viewer.live_snapshots[-1])
                self.assertEqual(_integration_state(viewer.live_model, viewer.live_data),
                                 _integration_state(baseline_model, baseline_data))
                self.assertEqual(viewer.live_data.time, viewer.result.final_state_summary.time)
                self.assertEqual(viewer.snapshots[-1][0], viewer.result.final_state_summary.time)
                self.assertEqual(viewer.snapshots[-1][1], viewer.result.final_state_summary.qpos)
                self.assertNotEqual(_integration_state(viewer.model, viewer.data), viewer.live_snapshots[-1])
                self.assertEqual(viewer.live_model.opt.timestep, baseline_model.opt.timestep)
                np.testing.assert_array_equal(viewer.live_model.opt.gravity, baseline_model.opt.gravity)
                terminals = [observation for observation in observations if observation.result is not None]
                self.assertEqual([observation.result for observation in terminals], list(viewer.result.transition_results))
                self.assertEqual([observation.move_index for observation in terminals], list(range(len(terminals))))
                self.assertEqual(terminals[-1].state.contact_configuration, viewer.result.final_contact_configuration)
                self.assertTrue(all(observation.state.finite for observation in observations))
                self.assertIn("Endpoint frozen", output.getvalue())
                if overlay:
                    self.assertTrue(viewer.text_frames)
                    for frame in viewer.text_frames:
                        self.assertEqual(len(frame), 1)
                        self.assertIsInstance(frame[0], tuple)
                        self.assertEqual(len(frame[0]), 4)
                        self.assertIsInstance(frame[0][2], str)
                        self.assertIsInstance(frame[0][3], str)
                    final_text = viewer.text_frames[-1][0][2]
                    self.assertIn(f"status={terminals[-1].result.status.value}", final_text)
                    self.assertIn(f"phase={terminals[-1].phase.value}", final_text)
                    self.assertIn("Attachments:", final_text)
                    self.assertIn(f"Reason: {terminals[-1].result.reason}", final_text)
                    if not success:
                        self.assertIn(f"FAILURE/{terminals[-1].result.status.value}", final_text)
                    if injected:
                        self.assertIn("Move 3/3: LEFT_HAND H3 -> H7", final_text)
                        self.assertIn("phase=stabilized_stance", final_text)
                        attachments = next(line for line in final_text.splitlines() if "Attachments:" in line)
                        self.assertNotIn("LEFT_HAND:", attachments)
                        for contact in ("RIGHT_HAND:H5", "LEFT_FOOT:H6", "RIGHT_FOOT:H2"):
                            self.assertIn(contact, attachments)
                else:
                    self.assertFalse(viewer.text_frames)
                    self.assertIn("FAILURE/INCOMPLETE", output.getvalue())

    def test_interactive_close_or_duration_cancels_without_completion(self):
        import mujoco.viewer

        for close_after, duration in ((10, None), (None, 0.0)):
            with self.subTest(close_after=close_after, duration=duration):
                viewer = _FakeViewer(close_after=close_after)
                output = StringIO()

                with redirect_stdout(output), patch.object(
                    mujoco.viewer, "launch_passive", side_effect=viewer.launch
                ), patch.object(view_scene, "execute_transition_sequence", wraps=view_scene.execute_transition_sequence) as run, patch.object(
                    view_scene.time, "sleep"
                ):
                    self.assertEqual(view_scene.launch_visual_viewer(mode="sequence", duration=duration), 1)
                run.assert_called_once()
                live_model, live_data = run.call_args.args[:2]
                self.assertIsNot(viewer.model, live_model)
                self.assertIsNot(viewer.data, live_data)
                self.assertLess(live_data.time, 210 * live_model.opt.timestep)
                self.assertIn("[INTERRUPTED] Movement not complete", output.getvalue())
                self.assertNotIn("[SUCCESS]", output.getvalue())
                self.assertNotIn("Endpoint frozen", output.getvalue())


if __name__ == "__main__":
    unittest.main()
