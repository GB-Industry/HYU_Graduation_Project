"""Real native reaction traces: no fabricated loads or altered motor/contact law."""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from boulder_v1.contact_ik import solve_contact_pose
from boulder_v1.foot_transfer import FootRequest, execute_foot_transfer, make_foot_transfer_fixture
from boulder_v1.grasp import GraspManager, InitialContactError, initialize_episode, simulate_static_stance
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.schema import Limb
from boulder_v1.single_hand import SingleHandRequest, execute_single_hand, make_single_hand_fixture
from boulder_v1.static_control import execute_static_hold
from boulder_v1.static_state import initialize_static_reference
from boulder_v1.support import fresh_data
from boulder_v1.transfer_feasibility import _support_evidence


HANDS = (Limb.LEFT_HAND, Limb.RIGHT_HAND)


def session(dt=.002, *, rate=.01, quality=1., enabled=True):
    model, data, scene, profile, seed = make_single_hand_fixture(dt)
    profile = replace(profile, grip_fatigue_rate=rate)
    scene = replace(scene, contact_regions=tuple(
        replace(r, grip_quality=quality) if r.id in ("left_hand", "right_hand", "reach_target") else r
        for r in scene.contact_regions))
    reference, manager = initialize_static_reference(model, data, scene, profile, seed, scene.start_configuration)
    if enabled:
        manager.enable_fatigue()
    return model, data, scene, profile, reference, manager


def hold(args, duration=2.):
    return execute_static_hold(*args, duration=duration, settle=1., score_window=.5, keep_samples=False)


def model_arrays(model):
    return {name: getattr(model, name).copy() for name in dir(model)
            if not name.startswith("_") and isinstance(getattr(model, name), np.ndarray)}


class NativeFatigueTests(unittest.TestCase):
    def test_default_off_and_zero_rate_preserve_native_state_and_outputs(self):
        off = session(enabled=False)
        zero = session(rate=0.)
        parameters = model_arrays(off[0])
        disabled_evidence = off[-1].fatigue_snapshot()
        result_off, result_zero = hold(off), hold(zero)
        self.assertEqual(result_off["status"], "SUCCESS")
        self.assertEqual(result_zero["status"], "SUCCESS")
        for name in ("qpos", "qvel", "ctrl", "qacc", "qfrc_actuator", "qfrc_constraint", "efc_force"):
            np.testing.assert_array_equal(getattr(off[1], name), getattr(zero[1], name))
        self.assertEqual(result_off["capture_events"], result_zero["capture_events"])
        self.assertEqual(result_off["max_applied_hand_load_N"], result_zero["max_applied_hand_load_N"])
        self.assertNotIn("fatigue", result_off)
        self.assertEqual(off[-1].fatigue_snapshot(), disabled_evidence)
        self.assertEqual(dict(off[-1].stamina), {l: 1. for l in HANDS})
        for name, value in parameters.items():
            np.testing.assert_array_equal(getattr(off[0], name), value)

    def test_native_trace_counts_queries_episode_reset_and_constructor_opt_in(self):
        args = session()
        model, data, scene, profile, reference, manager = args
        parameters = model_arrays(model)
        traced = []
        complete = manager.completed_native_step

        def count(before, *, applied_data):
            previous = dict(manager.stamina)
            loads = {l: math.hypot(*manager._reaction(l, applied_data)) for l in HANDS}
            qpos, qvel, ctrl = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()
            complete(before, applied_data=applied_data)
            for limb in HANDS:
                evidence = manager.fatigue_snapshot()[limb]
                self.assertEqual(evidence.load, loads[limb])
                self.assertAlmostEqual(evidence.stamina, previous[limb] - .01 * (loads[limb] / 850.) ** 2 * .002)
            np.testing.assert_array_equal(data.qpos, qpos)
            np.testing.assert_array_equal(data.qvel, qvel)
            np.testing.assert_array_equal(data.ctrl, ctrl)
            traced.append(manager.fatigue_snapshot())

        with patch.object(manager, "completed_native_step", side_effect=count):
            result = hold(args)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(len(traced), 1000)
        before = manager.fatigue_snapshot()
        self.assertEqual(before[HANDS[0]].step_count, 1000)
        self.assertLess(before[HANDS[0]].stamina, 1.)
        for _ in range(4):
            manager.evaluate_and_update()
            manager.contact_snapshot()
            manager.get_grasp_load(HANDS[0])
            manager.fatigue_snapshot()
        self.assertEqual(manager.fatigue_snapshot(), before)
        with self.assertRaises(ValueError):
            manager.completed_native_step(data.time - .002, applied_data=data)
        self.assertEqual(manager.fatigue_snapshot(), before)
        manager.synchronize_from_live()
        self.assertEqual(manager.fatigue_snapshot(), before)
        # A rejected explicit reset must preserve both native state and exposure.
        bad = list(reference.qpos)
        bad[0] += 1.
        with self.assertRaises(InitialContactError):
            initialize_episode(model, data, scene, profile, manager=manager, initial_qpos=bad)
        self.assertEqual(manager.fatigue_snapshot(), before)
        initialize_episode(model, data, scene, profile, manager=manager, initial_qpos=reference.qpos)
        self.assertTrue(manager.fatigue_enabled)
        self.assertEqual(dict(manager.stamina), {l: 1. for l in HANDS})
        self.assertEqual(manager.fatigue_snapshot()[HANDS[0]].step_count, 0)
        gm = GraspManager(model, data, scene, profile, fatigue_enabled=True)
        initialize_episode(model, data, scene, profile, manager=gm, initial_qpos=reference.qpos)
        self.assertTrue(gm.fatigue_enabled)
        result = simulate_static_stance(model, data, scene, profile, steps=2, manager=gm,
                                        target_pose=reference.target_pose)
        self.assertEqual(gm.fatigue_snapshot()[HANDS[0]].step_count, result.steps)
        for name, value in parameters.items():
            np.testing.assert_array_equal(getattr(model, name), value)

    def test_zero_capacity_reports_finite_utilization_and_true_margin(self):
        model, data, scene, profile, reference, manager = session()
        manager._fatigue[Limb.LEFT_HAND] = replace(manager.fatigue_snapshot()[Limb.LEFT_HAND], stamina=0.)
        snapshot = manager.contact_snapshot()
        self.assertEqual(snapshot.hands[Limb.LEFT_HAND].capacity, 0.)
        self.assertEqual(snapshot.hands[Limb.LEFT_HAND].margin, -snapshot.hands[Limb.LEFT_HAND].load)
        decisions = manager.evaluate_and_update()
        self.assertFalse(decisions[Limb.LEFT_HAND].maintain)
        self.assertTrue(math.isfinite(decisions[Limb.LEFT_HAND].utilization))
        self.assertEqual(decisions[Limb.LEFT_HAND].effective_capacity, 0.)

    def test_unowned_direct_steps_do_not_advance_snapshot_and_gap_is_rejected(self):
        model, data, scene, profile, reference, manager = session()
        before = manager.fatigue_snapshot()
        mujoco.mj_step(model, data)
        self.assertEqual(manager.fatigue_snapshot(), before)
        mujoco.mj_step(model, data)
        with self.assertRaises(ValueError):
            manager.completed_native_step(.002, applied_data=data)
        self.assertEqual(manager.fatigue_snapshot(), before)
        with self.assertRaises(ValueError):
            manager.completed_native_step(0., applied_data=fresh_data(model, data))

    def test_remaining_capacity_bounds_planning_and_native_capture(self):
        model, data, scene, profile, reference, manager = session(quality=.15)
        self.assertTrue(hold((model, data, scene, profile, reference, manager))["success"])
        supports = {l: h for l, h in scene.start_configuration.items() if l != Limb.RIGHT_HAND}
        low = {Limb.LEFT_HAND: 850. * .05}
        with self.assertRaisesRegex(ValueError, "remaining-hand capacity"):
            estimate_support_torques(model, scene, profile, data.qpos, supports, grip_capacities=low)
        evidence = _support_evidence(model, scene, profile, data.qpos, supports, grip_capacities=low)
        self.assertFalse(evidence["admitted"])
        self.assertEqual(evidence["margins"][Limb.LEFT_HAND]["capacity_N"], 42.5)
        self.assertLess(evidence["margins"][Limb.LEFT_HAND]["margin_N"], 0.)
        with self.assertRaisesRegex(InitialContactError, "remaining capacity"):
            initialize_static_reference(model, mujoco.MjData(model), scene, profile, reference.qpos,
                                        scene.start_configuration, grip_capacities={l: 0. for l in HANDS})
        projected = solve_contact_pose(model, scene, profile, reference.qpos, scene.start_configuration,
                                       max_iterations=0, grip_capacities={l: 0. for l in HANDS})
        self.assertFalse(projected.admitted)
        # Synthetic exhausted state tests the acquisition gate, not the native trace.
        manager._fatigue[Limb.RIGHT_HAND] = replace(manager.fatigue_snapshot()[Limb.RIGHT_HAND], stamina=.2)
        manager.detach(Limb.RIGHT_HAND)
        self.assertFalse(manager.attach(Limb.RIGHT_HAND, scene.region("right_hand")))
        self.assertIn("capacity", manager.last_capture_failure[Limb.RIGHT_HAND])

    def test_native_weak_hold_challenge_releases_against_reduced_capacity(self):
        args = session(rate=.2, quality=.15)
        model, data, scene, profile, reference, manager = args
        parameters = model_arrays(model)
        initial = hold(args)
        self.assertEqual(initial["status"], "SUCCESS")
        source = manager.fatigue_snapshot()
        self.assertEqual(source[Limb.LEFT_HAND].step_count, 1000)
        self.assertAlmostEqual(source[Limb.LEFT_HAND].stamina, .9539523164051155, places=8)
        result = hold(args, duration=30.)
        self.assertEqual(result["status"], "GRASP_OVERLOAD")
        self.assertTrue(manager.releases)
        final = manager.fatigue_snapshot()
        self.assertEqual(final[Limb.LEFT_HAND].step_count, 1000 + result["steps"])
        self.assertGreater(final[Limb.LEFT_HAND].load, 0.)
        self.assertEqual(final[Limb.LEFT_HAND].base_capacity, 127.5)
        for event in manager.releases:
            limb = Limb(event["limb"])
            self.assertLess(event["required_load_N"], 127.5)
            self.assertGreater(event["required_load_N"], event["capacity_N"])
            self.assertEqual(event["capacity_N"], 127.5 * manager.stamina[limb])
            self.assertAlmostEqual(event["required_load_N"], math.hypot(*event["force_world_N"]))
            self.assertIn(event["force_epoch"], ("fresh_endpoint_solve", "applied_preintegration_solve"))
            self.assertFalse(manager.is_attached(limb))
        for name, value in parameters.items():
            np.testing.assert_array_equal(getattr(model, name), value)
        # The old depleted capacity cannot veto a legitimate S=1 episode preflight.
        initialize_episode(model, data, scene, profile, manager=manager, initial_qpos=reference.qpos)
        self.assertEqual(dict(manager.stamina), {l: 1. for l in HANDS})
        self.assertEqual(manager.fatigue_snapshot()[Limb.LEFT_HAND].step_count, 0)

    def test_foot_transfer_counts_every_native_interval_without_resetting_exposure(self):
        model, data, scene, profile, seed = make_foot_transfer_fixture()
        reference, manager = initialize_static_reference(model, data, scene, profile, seed, scene.start_configuration)
        manager.enable_fatigue()
        args = model, data, scene, profile, reference, manager
        self.assertEqual(hold(args)["status"], "SUCCESS")
        source = manager.fatigue_snapshot()
        result = execute_foot_transfer(*args, FootRequest(Limb.LEFT_FOOT, "left_foot", "foot_target"),
                                       keep_samples=False)
        self.assertEqual(result["status"], "SUCCESS", result["reason"])
        for limb in HANDS:
            evidence = manager.fatigue_snapshot()[limb]
            self.assertEqual(evidence.step_count, 1000 + result["steps"])
            self.assertLess(evidence.stamina, source[limb].stamina)
            self.assertTrue(evidence.attached)
            self.assertEqual(evidence.interval_start_time + evidence.dt, evidence.time)

    def test_transfer_paired_dt_real_unload_exposure_and_recovery(self):
        finals = []
        for dt in (.002, .001):
            with self.subTest(dt=dt):
                args = session(dt)
                model, data, scene, profile, reference, manager = args
                self.assertEqual(hold(args)["status"], "SUCCESS")
                source = manager.fatigue_snapshot()
                trace = []
                complete = manager.completed_native_step

                def count(before, *, applied_data):
                    complete(before, applied_data=applied_data)
                    trace.append(manager.fatigue_snapshot())

                with patch.object(manager, "completed_native_step", side_effect=count):
                    result = execute_single_hand(model, data, scene, profile, reference, manager,
                                                 SingleHandRequest(Limb.RIGHT_HAND, "right_hand", "reach_target",
                                                                   acquisition_policy="endpoint_settle"),
                                                 keep_samples=False)
                self.assertEqual(result["status"], "SUCCESS", result["reason"])
                final = manager.fatigue_snapshot()
                self.assertEqual(final[Limb.LEFT_HAND].step_count, round(2. / dt) + result["steps"])
                self.assertEqual(len(trace), result["steps"])
                detached = [s for s in trace if not s[Limb.RIGHT_HAND].attached]
                self.assertTrue(detached)
                self.assertGreater(detached[-1][Limb.RIGHT_HAND].stamina, detached[0][Limb.RIGHT_HAND].stamina)
                self.assertGreater(max(s[Limb.LEFT_HAND].load for s in detached),
                                   1.5 * source[Limb.LEFT_HAND].load)
                self.assertLess(final[Limb.LEFT_HAND].stamina, final[Limb.RIGHT_HAND].stamina)
                self.assertEqual(final[Limb.RIGHT_HAND].region_id, "reach_target")
                # The final capture event is independent of the fatigue step ledger.
                self.assertTrue(any(e["region_id"] == "reach_target" for e in manager.capture_events))
                finals.append(dict(manager.stamina))
        for limb in HANDS:
            self.assertAlmostEqual(finals[0][limb], finals[1][limb], delta=3e-5)


if __name__ == "__main__":
    unittest.main()
