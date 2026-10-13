"""Training diagnostics must not change any authoritative native interval."""
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import time
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from boulder_v1 import execution, foot_transfer, grasp, reference_candidates, rl_env, single_hand, transfers
from boulder_v1.contact_geometry import canonical_geometry as uncached_geometry
from boulder_v1.execution import canonical_geometry, execution_scope, scratch_measurement
from boulder_v1.rl_env import BoulderEnv
from boulder_v1.schema import ContactRegion, Affordance, Limb, SourceType
from boulder_v1.static_control import execute_static_hold
from boulder_v1.static_state import _integration_state
from boulder_v1.support import fresh_data


class ScratchTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
            '<body pos="0 0 .05"><freejoint/><geom type="sphere" size=".1"/>'
            '</body></worldbody></mujoco>')
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def test_general_data_and_retained_capsule_views_are_never_reused(self):
        with execution_scope("training", self.model):
            first = fresh_data(self.model, self.data)
            qpos, force = first.qpos[:], first.efc_force[:]
            old_qpos, old_force = qpos.copy(), force.copy()
            nested = fresh_data(self.model, first)
            self.assertIsNot(nested, first)
            nested.eq_active[:] = False
            del first
            self.data.qpos[2] += .2
            for _ in range(12):
                fresh_data(self.model, self.data)
            np.testing.assert_array_equal(qpos, old_qpos)
            np.testing.assert_array_equal(force, old_force)

    def test_private_value_measurements_reuse_only_after_return_and_forward_every_time(self):
        @scratch_measurement
        def inner(data):
            d = fresh_data(self.model, data)
            return id(d), d.qpos.copy(), d.efc_force.copy()

        @scratch_measurement
        def outer():
            first = fresh_data(self.model, self.data)
            original = first.qpos.copy()
            nested = inner(first)
            np.testing.assert_array_equal(first.qpos, original)
            return id(first), nested

        forward, copied = mujoco.mj_forward, mujoco.mj_copyData
        with execution_scope("training", self.model) as context, \
                patch("mujoco.mj_forward", wraps=forward) as forwards, \
                patch("mujoco.mj_copyData", wraps=copied) as copies:
            first, nested = outer()
            self.assertNotEqual(first, nested[0])
            self.assertEqual(inner(self.data)[0], first)
            self.data.qpos[2] += .2
            _, qpos, force = inner(self.data)
            np.testing.assert_array_equal(qpos, self.data.qpos)
            np.testing.assert_array_equal(force, fresh_data(self.model, self.data).efc_force)
            self.assertEqual(forwards.call_count, 5)
            self.assertEqual(copies.call_count, 5)
            self.assertEqual(len(context._scratch), 2)
            self.assertFalse(context._busy)

    def test_model_and_state_finite_checks_survive_pool_and_geometry_cache(self):
        @scratch_measurement
        def sample():
            return float(fresh_data(self.model, self.data).time)

        with execution_scope("training", self.model):
            sample()
            for name in ("geom_size", "geom_friction", "body_mass", "body_inertia", "geom_pos"):
                array = getattr(self.model, name)
                old = array.flat[0]
                array.flat[0] = np.nan
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Nonfinite compiled"):
                    sample()
                array.flat[0] = old
            self.data.qvel[0] = np.nan
            with self.assertRaisesRegex(ValueError, "Nonfinite state"):
                sample()

    def test_immutable_geometry_cache_is_bounded_context_local_and_audit_is_uncached(self):
        region = ContactRegion("hold", SourceType.HOLD, (0., 0., 1.), (0., -1., 0.),
                               .9, frozenset((Affordance.GRASP,)))
        with execution_scope("training", self.model) as first:
            geometry = canonical_geometry(region)
            self.assertIs(canonical_geometry(region), geometry)
            self.assertEqual(geometry, uncached_geometry(region))
            with self.assertRaises(FrozenInstanceError):
                geometry.hand_frame.position = (0., 0., 0.)
            changed = replace(region, position=(1., 0., 1.))
            self.assertNotEqual(canonical_geometry(changed), geometry)
            with execution_scope("audited", self.model):
                self.assertIsNot(canonical_geometry(region), canonical_geometry(region))
            for index in range(270):
                canonical_geometry(replace(region, id=str(index)))
            self.assertEqual(len(first._geometry), 256)
        with execution_scope("training", self.model) as second:
            self.assertFalse(second._scratch or second._geometry)
            self.assertIsNot(canonical_geometry(region), geometry)
        self.assertFalse(execution.training())

    def test_exception_and_thread_boundaries_do_not_leak_resources(self):
        @scratch_measurement
        def fail():
            fresh_data(self.model, self.data)
            raise RuntimeError("measurement failure")

        with execution_scope("training", self.model) as context:
            with self.assertRaisesRegex(RuntimeError, "measurement failure"):
                fail()
            self.assertFalse(context._busy)
            with ThreadPoolExecutor(max_workers=1) as worker:
                self.assertFalse(worker.submit(execution.training).result())
                def isolated():
                    with execution_scope("training", self.model) as other:
                        return other
                self.assertIsNot(worker.submit(isolated).result(), context)
        self.assertFalse(execution.training())


class TrainingSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = BoulderEnv()
        cls.env.reset(seed=17)

    def source(self, profile=None):
        e = self.env
        profile = e.profile if profile is None else profile
        model = copy.copy(e.model)
        data = mujoco.MjData(model)
        mujoco.mj_copyData(data, model, e.data)
        manager = grasp.GraspManager(model, data, e.scene, profile)
        manager.synchronize_from_live()
        manager.capture_events = copy.deepcopy(e.manager.capture_events)
        manager.enable_fatigue()
        return model, data, e.scene, profile, e.reference, manager

    def environment(self, mode, profile=None):
        env = copy.copy(self.env)
        env.model, env.data, env.scene, env.profile, env.reference, env.manager = self.source(profile)
        env.execution_mode = mode
        env._readiness = dict(env._readiness)
        return env

    def test_mode_validation_and_observers_reject_before_commands(self):
        for mode in ("fast", True, None):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                BoulderEnv(execution_mode=mode)
        args = self.source()
        state = _integration_state(*args[:2])
        hand = single_hand.SingleHandRequest(Limb.RIGHT_HAND, "right_hand", "reach_target")
        foot = foot_transfer.FootRequest(Limb.LEFT_FOOT, "left_foot", "foot_target")
        generic = transfers.TransferRequest(hand.limb, hand.source, hand.target, args[4].contact_intent)
        for executor, request in ((single_hand.execute_single_hand, hand),
                                  (foot_transfer.execute_foot_transfer, foot), (transfers.execute_transfer, generic)):
            with self.subTest(executor=executor.__name__), \
                    patch("mujoco.mj_step", side_effect=AssertionError("observer rejection stepped")), \
                    self.assertRaisesRegex(ValueError, "does not support observers"):
                executor(*args, request, observer=lambda *_: None, execution_mode="training")
            np.testing.assert_array_equal(_integration_state(*args[:2]), state)
        with self.assertRaisesRegex(ValueError, "does not support observers"):
            execute_static_hold(*args, observer=lambda *_: None, execution_mode="training")
        with self.assertRaisesRegex(ValueError, "does not support observers"):
            transfers.execute_transfer_sequence(*args[:4], (generic,), *args[4:],
                                                 observer=lambda *_: None, execution_mode="training")
        np.testing.assert_array_equal(_integration_state(*args[:2]), state)

    def test_wait_matches_every_native_interval_and_readiness_without_advancing_queries(self):
        runs = []
        for mode in ("audited", "training"):
            env = self.environment(mode)
            incoming = env.reference
            digest = hashlib.sha256()
            native_step, completed = mujoco.mj_step, env.manager.completed_native_step
            count = 0

            def step(model, data):
                nonlocal count
                digest.update(_integration_state(model, data).tobytes())
                native_step(model, data)
                digest.update(_integration_state(model, data).tobytes())
                digest.update(data.efc_force.tobytes())
                digest.update(data.qfrc_constraint.tobytes())
                count += 1

            def interval(before_time, *, applied_data=None):
                completed(before_time, applied_data=applied_data)
                digest.update(repr(tuple(env.manager.fatigue_snapshot().items())).encode("ascii"))
                digest.update(repr(env.manager.contact_snapshot()).encode("ascii"))

            with patch("mujoco.mj_step", side_effect=step), \
                    patch.object(env.manager, "completed_native_step", side_effect=interval):
                result = env.step(env.wait_action)
            self.assertEqual(count, 500)
            self.assertEqual(result[4]["status"], "SUCCESS")
            self.assertTrue(result[4]["readiness"]["ready"])
            self.assertIs(env.reference, incoming)
            runs.append((digest.hexdigest(), result))
        self.assertEqual(runs[0][0], runs[1][0])
        for key in runs[0][1][0]:
            np.testing.assert_array_equal(runs[0][1][0][key], runs[1][1][0][key])
        self.assertEqual(runs[0][1][1:], runs[1][1][1:])

    def test_failed_candidates_are_all_recomputed_for_each_action(self):
        env = self.environment("training")
        state, fatigue = _integration_state(env.model, env.data), dict(env.manager.fatigue_snapshot())
        incoming = env.reference
        assess = reference_candidates.assess_hand_transfer
        with patch.object(reference_candidates, "assess_hand_transfer", wraps=assess) as assessments, \
                patch("mujoco.mj_step", side_effect=AssertionError("rejected candidate integrated")):
            for index in range(2):
                result = env.step(env.action_index(Limb.RIGHT_HAND, "unreachable_target"))
                self.assertEqual(result[4]["status"], "BOUNDED_CANDIDATE_SET_EXHAUSTED")
                self.assertEqual(result[4]["action_duration_s"], 0.)
                self.assertFalse(result[2] or result[3])
                self.assertEqual(len(env.last_selection.assessments), 3)
                self.assertEqual(assessments.call_count, 3 * (index + 1))
                np.testing.assert_array_equal(_integration_state(env.model, env.data), state)
                self.assertEqual(dict(env.manager.fatigue_snapshot()), fatigue)
                self.assertIs(env.reference, incoming)

    def test_static_corruption_and_native_warning_are_not_bypassed(self):
        for mode in ("audited", "training"):
            for corruption in ("model", "warning"):
                args = self.source()
                model, data = args[:2]
                step = mujoco.mj_step
                def corrupt(m, d):
                    step(m, d)
                    if corruption == "warning":
                        d.warning[0].number += 1
                    else:
                        m.geom_friction[0, 0] = np.nan
                with self.subTest(mode=mode, corruption=corruption), patch("mujoco.mj_step", side_effect=corrupt):
                    result = execute_static_hold(*args, duration=.5, settle=.2, score_window=.05,
                                                 keep_samples=False, execution_mode=mode)
                self.assertFalse(result["success"])
                self.assertEqual(result["status"], "NONFINITE_STATE")
                self.assertEqual(result["steps"], 1)
                self.assertEqual(data.time, self.env.data.time + model.opt.timestep)
                self.assertFalse(data.qfrc_applied.any() or data.xfrc_applied.any())

    def test_true_zero_stamina_capacity_releases_identically_without_integrating(self):
        results = []
        for mode in ("audited", "training"):
            args = self.source()
            model, data, _, _, _, manager = args
            manager._fatigue = {l: replace(s, stamina=0.) for l, s in manager._fatigue.items()}
            before = float(data.time)
            with patch("mujoco.mj_step", side_effect=AssertionError("zero-capacity guard stepped")):
                result = execute_static_hold(*args, duration=.5, settle=.2, score_window=.05,
                                             keep_samples=False, execution_mode=mode)
            self.assertEqual(result["status"], "REFERENCE_INVALID")
            self.assertEqual(result["steps"], 0)
            self.assertEqual(data.time, before)
            self.assertTrue(all(manager.is_attached(l) for l in (Limb.LEFT_HAND, Limb.RIGHT_HAND)))
            with execution_scope(mode, model):
                decisions = manager.evaluate_and_update()
            self.assertTrue(all(not d.maintain and d.effective_capacity == 0. for d in decisions.values()))
            self.assertFalse(any(manager.is_attached(l) for l in (Limb.LEFT_HAND, Limb.RIGHT_HAND)))
            self.assertTrue(all(e["capacity_N"] == 0. for e in manager.releases))
            results.append((result["final_state"], manager.releases, dict(manager.fatigue_snapshot())))
        self.assertEqual(*results)

    def test_low_capacity_native_fatigue_failure_matches_applied_and_endpoint_releases(self):
        # Only physiological parameters differ; this cloned, settled source has
        # identical compiled mechanics. Fast fatigue makes the native failure short.
        profile = replace(self.env.profile, grip_capacity=50., grip_fatigue_rate=100.)
        runs = []
        for mode in ("audited", "training"):
            env = self.environment(mode, profile)
            digest = hashlib.sha256()
            native_step = mujoco.mj_step
            count = 0
            before = float(env.data.time)

            def step(model, data):
                nonlocal count
                self.assertFalse(data.qfrc_applied.any() or data.xfrc_applied.any())
                digest.update(_integration_state(model, data).tobytes())
                native_step(model, data)
                digest.update(_integration_state(model, data).tobytes())
                digest.update(data.efc_force.tobytes())
                digest.update(data.qfrc_constraint.tobytes())
                np.testing.assert_array_equal(data.qfrc_actuator[:6], 0.)
                count += 1

            with patch("mujoco.mj_step", side_effect=step):
                result = env.step(env.wait_action)
            self.assertEqual(result[4]["status"], "GRASP_OVERLOAD")
            self.assertTrue(result[2] and result[4]["physical_failure"])
            self.assertFalse(result[3] or result[4]["goal_reached"])
            self.assertGreater(count, 0)
            self.assertAlmostEqual(env.data.time - before, count * env.timestep, places=12)
            self.assertTrue(env.manager.releases)
            self.assertTrue(all(e["required_load_N"] > e["capacity_N"] for e in env.manager.releases))
            for state in env.manager.fatigue_snapshot().values():
                self.assertEqual(state.step_count, count)
            runs.append((digest.hexdigest(), count, result, env.manager.releases))
        self.assertEqual(runs[0][:2], runs[1][:2])
        self.assertEqual(runs[0][3], runs[1][3])
        for key in runs[0][2][0]:
            np.testing.assert_array_equal(runs[0][2][0][key], runs[1][2][0][key])
        self.assertEqual(runs[0][2][1:], runs[1][2][1:])

    def test_structural_queries_and_undeclared_forces_remain_observational(self):
        e = BoulderEnv(execution_mode="training")
        e.reset(seed=17)
        before, fatigue = _integration_state(e.model, e.data), dict(e.manager.fatigue_snapshot())
        with execution_scope("training", e.model), \
                patch.object(rl_env, "choose_hand_reference", side_effect=AssertionError("query searched")):
            snapshot = e.manager.contact_snapshot()
            for _ in range(5):
                self.assertEqual(e.manager.contact_snapshot(), snapshot)
                self.assertTrue(e.action_masks()[e.action_index(Limb.RIGHT_HAND, "unreachable_target")])
                e._observation()
        np.testing.assert_array_equal(_integration_state(e.model, e.data), before)
        self.assertEqual(dict(e.manager.fatigue_snapshot()), fatigue)
        e.data.xfrc_applied[e.model.body("climber_root").id, 0] = 1.
        before = _integration_state(e.model, e.data)
        with patch("mujoco.mj_step", side_effect=AssertionError("undeclared force stepped")):
            _, _, terminated, truncated, info = e.step(e.wait_action)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["physical_failure"])
        np.testing.assert_array_equal(_integration_state(e.model, e.data), before)


class NativeEquivalenceTests(unittest.TestCase):
    def test_paired_primary_ascent_every_native_state_force_and_fatigue_interval(self):
        declarations = ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_FOOT, "foot_target"),
                        (Limb.LEFT_HAND, "left_reach_target"))
        runs = []
        for mode in ("audited", "training"):
            env = BoulderEnv(execution_mode=mode)
            digest = hashlib.sha256()
            steps = 0
            native_step, completed = mujoco.mj_step, grasp.GraspManager.completed_native_step
            native_execute = rl_env.execute_transfer

            def execute(model, data, scene, profile, reference, manager, request, **kwargs):
                self.assertIs(reference, env.reference)
                self.assertEqual(manager.contact_configuration(), dict(reference.contact_intent))
                return native_execute(model, data, scene, profile, reference, manager, request, **kwargs)

            def forces(model, data):
                digest.update(data.efc_force.tobytes())
                digest.update(data.qfrc_constraint.tobytes())
                for index, contact in enumerate(data.contact):
                    force = np.zeros(6)
                    mujoco.mj_contactForce(model, data, index, force)
                    digest.update(np.array((contact.geom1, contact.geom2, contact.dist)).tobytes())
                    digest.update(force.tobytes())

            def step(model, data):
                nonlocal steps
                self.assertIs(model, env.model)
                self.assertIs(data, env.data)
                self.assertFalse(data.qfrc_applied.any() or data.xfrc_applied.any())
                digest.update(_integration_state(model, data).tobytes())
                native_step(model, data)
                steps += 1
                digest.update(_integration_state(model, data).tobytes())
                forces(model, data)
                np.testing.assert_array_equal(data.qfrc_actuator[:6], 0.)

            def interval(manager, before_time, *, applied_data=None):
                completed(manager, before_time, applied_data=applied_data)
                digest.update(repr(tuple(manager.fatigue_snapshot().items())).encode("ascii"))
                forces(manager.model, fresh_data(manager.model, manager.data))

            start = time.perf_counter()
            with patch("mujoco.mj_step", side_effect=step), \
                    patch.object(grasp.GraspManager, "completed_native_step", new=interval), \
                    patch.object(rl_env, "execute_transfer", side_effect=execute):
                observation, info = env.reset(seed=11)
                reset = observation, info
                boundaries = []
                selections = []
                results = []
                baseline = {name: getattr(env.model, name).copy() for name in (
                    "body_mass", "body_inertia", "jnt_range", "dof_damping", "dof_armature", "geom_size",
                    "geom_friction", "geom_solref", "geom_solimp", "actuator_gear", "actuator_ctrlrange", "eq_data")}
                for index, (limb, target) in enumerate(declarations):
                    value = env.step(env.action_index(limb, target))
                    self.assertIs(env.reference, env.last_transfer["final_reference"])
                    self.assertTrue(value[4]["transfer_success"], value[4]["reason"])
                    self.assertEqual(value[2], index == 2)
                    self.assertFalse(value[3])
                    self.assertNotIn("samples", env.last_transfer)
                    self.assertTrue(env.last_transfer["terminal_observation"]["pose_available"])
                    boundaries.append(value)
                    results.append(env.last_transfer)
                    selections.append((env.last_selection.selected_index, env.last_selection.selected_name,
                        tuple((n, a.classification, a.feasible) for n, a in env.last_selection.assessments))
                        if env.last_selection is not None else None)
                for name, original in baseline.items():
                    np.testing.assert_array_equal(getattr(env.model, name), original)
                for fatigue in env.manager.fatigue_snapshot().values():
                    self.assertEqual(fatigue.step_count, steps)
            wall = time.perf_counter() - start
            print(f"paired {mode}: {wall:.3f}s, {steps} steps, native SHA256 {digest.hexdigest()}", flush=True)
            runs.append((digest.hexdigest(), steps, reset, boundaries, selections, results, env.initial_static))
        audited, trained = runs
        self.assertEqual(audited[:2], trained[:2])
        self.assertEqual(audited[4], trained[4])
        for a, b in zip((audited[2], *audited[3]), (trained[2], *trained[3])):
            for key in a[0]:
                np.testing.assert_array_equal(a[0][key], b[0][key])
            self.assertEqual(a[1:], b[1:])
        for a, b in zip(audited[5], trained[5]):
            for key in ("steps", "duration_s", "phases", "events", "capture_events", "release_events",
                        "final_state", "final_integration_state", "final_reference", "readiness",
                        "three_point", "foot_slip_max_m_s", "actuator_utilization_max"):
                self.assertEqual(a.get(key), b.get(key), key)
            self.assertIsNone(b["max_tracking_error_m"])
            self.assertFalse(b["diagnostics"]["per_tick_rows"])
            if "hand_load_max_N" in a:
                self.assertEqual(a["hand_load_max_N"], b["hand_load_max_N"])
            else:
                self.assertEqual(a["remaining_hand_load_max_N"], b["remaining_hand_load_max_N"])
                for limb in a["foot_loads"]:
                    for metric in a["foot_loads"][limb]:
                        self.assertAlmostEqual(a["foot_loads"][limb][metric], b["foot_loads"][limb][metric], places=10)
        self.assertEqual(audited[6]["readiness"], trained[6]["readiness"])


if __name__ == "__main__":
    unittest.main()
