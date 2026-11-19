"""Pure target semantics and fenced owners, never physical qualification/jobs."""
from collections import namedtuple
from copy import deepcopy
import os
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_contact_task_stance import stance, native, worker
from tests.test_contact_task_control import feedback_fixture
from tests.test_contact_task import scene_fixture, task_fixture


class TargetTests(unittest.TestCase):
    def arrays(self, operation="unload", moving="LEFT_HAND"):
        scene = scene_fixture()
        return worker._pure().task.task_arrays([task_fixture(operation, moving)], scene,
            [r["id"] for r in scene["contact_regions"]])

    def test_zero_is_half_target_symmetric_slew_reload_bounds_and_rest(self):
        f = stance.integrate_support_target
        self.assertEqual(f(1., 0., .2), .9)
        self.assertEqual(f(0., 0., .2), .1)
        self.assertEqual(f(.5, 0., .2), .5)
        self.assertEqual(f(.49, 0., .2), .5)
        self.assertEqual(f(.51, 0., .2), .5)
        self.assertEqual(f(0., 1., .2), 0.)
        self.assertEqual(f(1., -1., .2), 1.)
        fraction = 1.
        for _ in range(1000):
            fraction = f(fraction, 1., .002)
        self.assertEqual(fraction, 0.)
        for _ in range(1000):
            fraction = f(fraction, -1., .002)
        self.assertEqual(fraction, 1.)
        command = np.array([.004, .001, .003, .01, .2, .004, .002, .7, 0.])
        for raw in (-1., 0., .5, 1.):
            action = np.array([.1]*7+[raw, -1.])
            task = task_fixture("release", "LEFT_HAND")
            old = native.integrate_commands(command, action, task)
            new = native.integrate_commands(command, action, task, stance.TARGET_MODE)
            np.testing.assert_array_equal(np.delete(new, 7), np.delete(old, 7))
            self.assertEqual(new[7], f(command[7], raw, native.DT))
            for mode in ("task_space", "task_space_brake", stance.MODE):
                np.testing.assert_array_equal(native.integrate_commands(command, action, task, mode), old)
            rest = native.integrate_commands(command, action, task_fixture("rest", None), stance.TARGET_MODE)
            self.assertEqual(rest[7], 1.)
            np.testing.assert_array_equal(rest[4:7], 0.)

    def test_numpy_jax_jit_vmap_slew_and_positive_parity(self):
        self.assertEqual(os.environ.get("JAX_PLATFORMS"), "cpu")
        import jax
        import jax.numpy as jp
        from jax._src import xla_bridge
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            for x64 in (True, False):
                with jax.enable_x64(x64):
                    dtype = np.float64 if x64 else np.float32
                    fraction = np.array([[1., .5, 0.], [.2, .99, .01]], dtype=dtype)
                    action = np.array([0., 1., -1.], dtype=dtype)
                    run = lambda f, a: stance.integrate_support_target(f, a, .02, xp=jp)
                    expected = stance.integrate_support_target(fraction, action, .02)
                    for mapped in (jax.jit(run), jax.jit(jax.vmap(run, in_axes=(0, None)))):
                        np.testing.assert_allclose(mapped(fraction, action), expected, atol=1e-7, rtol=0.)
            arrays, feedback = self.arrays("release"), feedback_fixture((1,))
            feedback["positive_brake_ready"] = np.ones(1, bool)
            expected = stance.positive_action(arrays, feedback, mode=stance.TARGET_MODE)
            actual = jax.jit(lambda a, f: stance.positive_action(a, f, mode=stance.TARGET_MODE, xp=jp))(arrays, feedback)
            np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0.)

    def test_positive_target_encoding_live_gates_latch_and_old_body_grip_sole(self):
        for operation, desired in (("prepare", 1.), ("unload", .5), ("release", 0.), ("transfer", 0.)):
            arrays, feedback = self.arrays(operation), feedback_fixture((1,))
            feedback["commands"][:, 7] = 1.
            feedback["source_window_s"][:] = 0.
            old = worker._pure().brake.positive_action(arrays, feedback)
            before = deepcopy(feedback)
            action = native._positive_action(arrays, feedback, stance.TARGET_MODE)
            self.assertEqual(action[0, 7], -1.)
            feedback["source_window_s"][:] = .5
            feedback["positive_brake_ready"] = np.ones(1, bool)
            action = native._positive_action(arrays, feedback, stance.TARGET_MODE)
            self.assertEqual(action[0, 7], 1.-2.*desired)
            expected = worker._pure().brake.positive_action(arrays, feedback)
            np.testing.assert_array_equal(np.delete(action, 7, axis=-1), np.delete(expected, 7, axis=-1))
            for key, value in (("stable", False), ("required_support_valid", False),
                    ("target_reference_feasible", False), ("reference_rate_max", .031)):
                changed = deepcopy(feedback)
                changed["commands"][:, 7] = .75
                changed[key][:] = value
                held = native._positive_action(arrays, changed, stance.TARGET_MODE)
                self.assertEqual(held[0, 7], -.5)
            feedback["source_window_s"][:] = 0.
            latched = native._positive_action(arrays, feedback, stance.TARGET_MODE)
            self.assertEqual(latched[0, 7], 1.-2.*desired)
            for key in before:
                if key not in ("source_window_s",):
                    np.testing.assert_array_equal(before[key], feedback[key])
            np.testing.assert_array_equal(stance.positive_action(arrays, before), old)
        rest = native._positive_action(self.arrays("rest", None), feedback_fixture((1,)), stance.TARGET_MODE)
        self.assertEqual(rest[0, 7], -1.)

    def test_contract_changes_only_action_and_explicit_target_descriptor_reward_retained(self):
        from scripts.contact_task_policy import controller_descriptor
        original = dict(observation=dict(size=636), environment=dict(controller=controller_descriptor(),
            reward_spec=worker._pure().reward.scaled_spec(), contact_numerics=worker._pure().contact.contact_numerics()))
        original = stance.initializer_contract(original)
        before = deepcopy(original)
        target = stance.initializer_contract(original, mode=stance.TARGET_MODE)
        self.assertEqual(original, before)
        self.assertEqual(worker._pure().brake.action_contract(stance.TARGET_MODE), (stance.TARGET_ABI, 10))
        self.assertEqual(target["action"]["id"], "contact_task_target_motor_v1")
        descriptor = target["environment"]["controller"]
        self.assertEqual(descriptor, stance.controller_contract(descriptor, stance.TARGET_MODE))
        self.assertEqual(descriptor["support_target"]["raw_zero_target"], .5)
        self.assertFalse(descriptor["support_target"]["raw_zero_is_hold"])
        self.assertFalse(descriptor["support_target"]["actor_eligibility_mask"])
        reduced = deepcopy(target)
        reduced["action"] = original["action"]
        reduced["environment"]["controller"] = original["environment"]["controller"]
        self.assertEqual(reduced, original)
        old_descriptor = deepcopy(descriptor)
        old_descriptor.pop("support_target")
        old_descriptor.update(mode=stance.MODE, id="contact_task_controller_stance_v2")
        self.assertEqual(old_descriptor, original["environment"]["controller"])
        self.assertEqual(worker._pure().reward.spec(stance.TARGET_MODE, True), worker._pure().reward.scaled_spec())
        self.assertEqual(worker._pure().reward.spec(stance.TARGET_MODE, False), worker._pure().reward.raw_spec())


class FencedTargetTests(unittest.TestCase):
    def test_native_owner_source_hold_then_gated_target_uses_stance_mapper(self):
        from tests import test_contact_task_native as fixtures
        harness = fixtures.NativeTests()
        calls = []
        def setup(b):
            for name in ("qacc", "qfrc_bias", "qfrc_passive", "qfrc_constraint"):
                setattr(b.data, name, np.zeros(31))
            b.data.subtree_linvel = np.zeros((b.model.nbody, 3))
            b.data.subtree_angmom = np.zeros((b.model.nbody, 3))
            b.mujoco.mj_subtreeVel = lambda model, data: None
            b.mujoco.mj_jac = lambda model, data, jv, jr, point, body: None
            allocation = b.allocation
            b.allocation = lambda *args, **kwargs: allocation(*args)
        mapper = native._stance_api().stance_requests
        def mapped(*args, **kwargs):
            calls.append((np.array(args[2]), kwargs["brake"]))
            return mapper(*args, **kwargs)
        with patch.object(native, "PREPARATION_INTERVALS", 252), \
                patch.object(fixtures.posture, "contact_task_endpoint", return_value=type("Endpoint", (), dict(valid=True, valid_fraction=1.))()), \
                patch.object(native._stance_api(), "stance_requests", side_effect=mapped), \
                patch.object(native._brake_api(), "brake_requests", side_effect=AssertionError("Wrong mapper")):
            result = harness.execute(config=harness.config(fixtures.task_fixture("unload"), native_control="positive",
                controller=stance.TARGET_MODE, horizon_s=12.), fail_step=654, backend_setup=setup)
        self.assertTrue(result.report["positive_brake_ready"])
        self.assertEqual(result.report["controller"]["id"], "contact_task_controller_target_v1")
        self.assertEqual(calls[0][0][7], 1.)
        self.assertEqual(calls[0][1], 0.)
        self.assertLess(calls[-1][0][7], 1.)
        self.assertEqual(calls[-1][1], 1.)
        scored = [row for row in result.rows if "commands" in row and row["interval_index"] >= 252]
        self.assertEqual(scored[0]["action"][7], -1.)
        self.assertTrue(any(row["action"][7] == 0. for row in scored))
        for previous, after in zip(scored, scored[1:]):
            self.assertLessEqual(abs(after["commands"][7]-previous["commands"][7]), .5*native.DT+1e-12)

    def test_worker_exact_target_binding_checkpoint_and_fresh_adopted_admission(self):
        from tests import test_contact_task_adoption as fixtures
        from tests import test_contact_task_worker as owners
        harness = fixtures.AdoptionTests()
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        bank, refs = fixtures.adoption.evidence(harness.supervisor)
        bank = worker._pure().contact.adopt_bank(bank, refs)
        c = harness.c | dict(controller=stance.TARGET_MODE, phase="contact_physical")
        tasks, spec, _ = worker._preflight(c, bank, harness.budget, research=True)
        self.assertFalse(bank["training_gate"])
        with self.assertRaisesRegex(ValueError, "Native AND GPU"):
            worker._native_admission(c | dict(operation="train"), bank, spec, harness.supervisor, harness.budget)
        env = owners.FakeEnv(6, bank, tasks, controller=stance.TARGET_MODE)
        env.contracts["controller"] = stance.controller_contract(env.contracts["controller"], stance.TARGET_MODE)
        env.contracts["contact_numerics"] = worker._pure().contact.contact_numerics()
        contract = worker.binding(env)
        self.assertEqual(contract["action"]["id"], stance.TARGET_ABI)
        self.assertEqual(contract["environment"]["reward_spec"], worker._pure().reward.scaled_spec())
        env.contracts["controller"]["support_target"]["raw_zero_is_hold"] = True
        with self.assertRaisesRegex(ValueError, "explicit controller descriptor"):
            worker.binding(env)
        job, manifest = owners.WorkerTests.sealed_checkpoint(harness, "target-actor", contract=contract)
        harness.jobs[job["id"]] = job
        request = c | dict(checkpoint_job=job["id"], checkpoint="checkpoint")
        self.assertEqual(worker._checkpoint(request, harness.supervisor, contract)[1], manifest)
        for mode in ("task_space", "task_space_brake", stance.MODE):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "636 checkpoint"):
                worker._checkpoint(request | dict(controller=mode), harness.supervisor)

    def test_gpu_native_target_dispatch_parity_no_actor_readiness_mask_and_636(self):
        import jax
        import jax.numpy as jp
        from jax._src import xla_bridge
        from tests import test_gpu_contact_task_env as fixtures
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            harness = fixtures.ContactTaskTests()
            self.addCleanup(harness.doCleanups)
            harness.document = fixtures.layout_candidate(fixtures._foundation()[0]["fixture_metadata"]["scene"])["scene"]
            harness.setUp()
            class Data(namedtuple("TargetData", (*fixtures.ContactData._fields, "qacc"), defaults=(jp.zeros((2, 31)),))):
                replace = fixtures.ContactData.replace
                where = fixtures.ContactData.where
            with patch.object(fixtures, "ContactData", Data):
                env, state, _ = harness.fixture("release", controller=stance.MODE)
            env.controller = stance.TARGET_MODE
            env._refresh_feedforward = lambda s, grip: s
            # No source witness, deliberately unstable. Actors retain raw choice.
            state = state._replace(data=state.data.replace(qvel=state.data.qvel.at[:, 0].set(.2)))
            with patch.object(fixtures.GpuClimbingEnv, "_native", lambda env, s, a: s._replace(previous_action=a)):
                for channel in (-1., 0., 1.):
                    raw = np.array([[.1]*7+[channel, 0., 1.]]*2, np.float32)
                    after = jax.jit(env._native)(state, jp.asarray(raw))
                    for world in range(2):
                        task = dict(operation="release", moving_limb=native.LIMBS[int(state.moving[world])])
                        expected = native.integrate_commands(np.asarray(state.commands[world]), raw[world, :9], task, stance.TARGET_MODE)
                        np.testing.assert_allclose(after.commands[world], expected, atol=1e-7, rtol=0.)
                    np.testing.assert_array_equal(after.metrics["positive_brake_ready"], False)
                    np.testing.assert_array_equal(after.metrics["raw_action"], raw)
                    self.assertEqual(after.obs.shape, (2, 636))
                    np.testing.assert_array_equal(after.data.qfrc_applied, 0.)
                    np.testing.assert_array_equal(after.data.xfrc_applied, 0.)
                rest = state._replace(moving=jp.full(2, -1, jp.int32))
                after = env._native(rest, jp.ones((2, 10)))
                np.testing.assert_array_equal(after.commands[:, 7], 1.)


if __name__ == "__main__":
    unittest.main()
