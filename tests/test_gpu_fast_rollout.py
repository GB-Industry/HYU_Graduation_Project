"""Component parity and regression tests for boulder_v1.gpu_fast_rollout."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest

os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_default_matmul_precision", os.environ["JAX_DEFAULT_MATMUL_PRECISION"])
import jax.numpy as jp
import numpy as np

from boulder_v1 import contact_task_stance, gpu_fast_rollout as fast, gpu_learning as g, gpu_support
from boulder_v1.gpu_contact_task_env import GpuContactTaskEnv
from boulder_v1.weight_shift_posture import MOTOR_NAMES
from scripts import contact_task_worker as numeric
from scripts.local_training_runner import GPU_LOCK, _acquire_lock, _foreign_compute


ROOT = Path(__file__).resolve().parents[1]
ANCHOR_BANK = ROOT / "outputs/macro2-research-mode-v2/cd859f6df1bc4e8dbe2f6d046daa54b7/bank.json"


class CpuFastRolloutUnitTests(unittest.TestCase):
    def test_recommended_pool_sizes(self):
        self.assertEqual(fast.recommended_pool_sizes(1), (512, 128))
        self.assertEqual(fast.recommended_pool_sizes(6), (512, 128))
        self.assertEqual(fast.recommended_pool_sizes(48), (48 * 48, 128))

    def test_allocate_batch_fast_matches_reference_scalar_allocator(self):
        rng = np.random.default_rng(7)
        B = 5
        # Build well-conditioned contact wrenches from known feasible force vectors;
        # case 4 uses tight hand_cap to force non-zero Dykstra iterations.
        root = rng.normal(0.0, 0.25, size=(B, 6, 12))
        foot_rot = np.broadcast_to(np.eye(3), (B, 2, 3, 3)).copy()
        friction = np.full((B, 2), 1.0)
        hand_cap = np.full((B, 2), 200.0)
        hand_cap[4] = [30.0, 30.0]
        motor_rows = rng.normal(0.0, 0.05, size=(B, 25, 12))
        motor_limits = np.full((B, 25), 120.0)
        f_true = np.array(
            [
                [0.0, 0.0, 220.0, 0.0, 0.0, 220.0, 10.0, -5.0, 40.0, -10.0, 5.0, 40.0],
                [5.0, -5.0, 260.0, -5.0, 5.0, 260.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0],
                [0.0, 0.0, 300.0, 0.0, 0.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 220.0, 0.0, 0.0, 220.0, 0.0, 0.0, 50.0, 0.0, 0.0, 50.0],
                [0.0, 0.0, 220.0, 0.0, 0.0, 220.0, 0.0, 0.0, 20.0, 0.0, 0.0, 20.0],
            ],
            dtype=np.float64,
        )
        active = np.array(
            [
                [True, True, True, True],
                [True, True, False, True],
                [True, True, False, False],
                [True, True, True, True],
                [True, True, True, True],
            ],
            dtype=bool,
        )
        enabled = np.array([True, True, True, False, True], dtype=bool)
        bias = np.einsum("bij,bj->bi", root, f_true)
        nominal = f_true * 0.9
        nominal[4, 6:12] = np.array([0.0, 0.0, 80.0, 0.0, 0.0, 80.0])  # Exceeds cap 30N, needs Dykstra sweeps
        motor_bias = np.einsum("bmj,bj->bm", motor_rows, f_true) + rng.normal(0.0, 1.0, size=(B, 25))

        batched = jax.jit(fast.allocate_batch_fast)(
            root, bias, nominal, foot_rot, friction, hand_cap, motor_rows, motor_bias, motor_limits, active, enabled
        )
        b_torque, b_valid, b_force, b_res, b_iters = [np.asarray(x) for x in batched]
        self.assertGreater(int(b_iters[4]), 0)

        ref_jit = jax.jit(
            lambda r, b, n_, fr, f, hc, mr, mb, ml, act, en: gpu_support.allocate(
                r, b, n_, fr, f, hc, mr, mb, ml, act, en
            ),
            static_argnums=(10,),
        )
        for i in range(B):
            ref = ref_jit(
                root[i],
                bias[i],
                nominal[i],
                foot_rot[i],
                friction[i],
                hand_cap[i],
                motor_rows[i],
                motor_bias[i],
                motor_limits[i],
                active[i],
                bool(enabled[i]),
            )
            r_torque, r_valid, r_force, r_res, r_iters = [np.asarray(x) for x in ref]
            self.assertEqual(bool(b_valid[i]), bool(r_valid), f"world {i}")
            self.assertEqual(int(b_iters[i]), int(r_iters), f"world {i}")
            np.testing.assert_allclose(b_torque[i], r_torque, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(b_force[i], r_force, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(b_res[i], r_res, rtol=1e-9, atol=1e-9)

        # Two additional actuators with their own slabs, as on the unified rig.
        extended = (root, bias, nominal, foot_rot, friction, hand_cap,
                    np.pad(motor_rows, ((0, 0), (0, 2), (0, 0))),
                    np.pad(motor_bias, ((0, 0), (0, 2))),
                    np.pad(motor_limits, ((0, 0), (0, 2)), constant_values=20.), active, enabled)
        rolled = jax.jit(lambda *a: fast.allocate_batch_fast(*a, roll_motors=True, unroll_block=1))(*extended)
        self.assertEqual(rolled[0].shape, (B, 27))
        np.testing.assert_allclose(rolled[0][:, :25], b_torque, atol=1e-5)
        np.testing.assert_array_equal(rolled[0][:, 25:], 0.)
        np.testing.assert_array_equal(rolled[1], b_valid)
        np.testing.assert_allclose(rolled[2], b_force, atol=1e-5)

    def test_reach_requests_fast_matches_reference(self):
        from tests.test_contact_task_posture import NAMES, arguments, fixture, root_rotation, rot

        data = fixture(True)
        root = data[0][:3] + np.array([0.003, 0.002, 0.006])
        rotation = rot(0, 0.012) @ rot(1, -0.017) @ root_rotation(data[0][3:7])

        cases = []
        for moving in (0, 1, 2):
            for motion in (False, True):
                cmd = [0.004, 0.002, -0.003, 0.01, 0.5 if motion else 0.0, 0.003 if motion else 0.0, 0.0, 0.5, -1.0]
                args = arguments(data, cmd, moving)
                cases.append((args, moving))

        # Stack into batch for JIT comparison.
        stacked_args = [jp.asarray(np.stack([c[0][k] for c in cases])) for k in range(11)]
        ranges = jp.asarray(cases[0][0][11])
        root_b = jp.broadcast_to(jp.asarray(root), (len(cases), 3))
        rot_b = jp.broadcast_to(jp.asarray(rotation), (len(cases), 3, 3))
        brake_b = jp.ones((len(cases),))

        ref_fn = jax.jit(
            lambda *a, rp, rr, br: contact_task_stance.reach_requests(
                *a, NAMES, root_position=rp, root_rotation=rr, brake=br, xp=jp
            )
        )
        fast_fn = jax.jit(
            lambda *a, rp, rr, br: fast.reach_requests_fast(
                *a, NAMES, root_position=rp, root_rotation=rr, brake=br, xp=jp
            )
        )
        ref = ref_fn(*stacked_args, ranges, rp=root_b, rr=rot_b, br=brake_b)
        act = fast_fn(*stacked_args, ranges, rp=root_b, rr=rot_b, br=brake_b)

        np.testing.assert_array_equal(np.asarray(act.valid), np.asarray(ref.valid))
        np.testing.assert_allclose(np.asarray(act.motor_requests), np.asarray(ref.motor_requests), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(act.target_reference), np.asarray(ref.target_reference), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(act.valid_fraction), np.asarray(ref.valid_fraction), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(
            np.asarray(act.selected_target_position), np.asarray(ref.selected_target_position), atol=1e-6, rtol=1e-6
        )

    def test_make_ppo_epoch_updater_matches_sequential_loop(self):
        cfg = g.PPOConfig(
            learning_rate=1e-4,
            initial_std=0.05,
            epochs=2,
            minibatches=2,
            max_kl=0.05,
            actor_mean_bound=2.0,
            active_actions=10,
            initial_std_groups=[[[4, 5, 6], .2]],
        )
        obs_dim = 64
        samples = 16
        learner0 = g.init_learner(obs_dim, seed=11, config=cfg)
        rng = np.random.default_rng(19)
        mean0 = jp.asarray(rng.normal(0.0, 0.2, (samples, g.ACTION_SIZE)).astype(np.float32))
        log_std0 = jp.broadcast_to(learner0.params["log_std"], mean0.shape)
        latent0 = jp.asarray(rng.normal(0.0, 0.05, (samples, g.ACTION_SIZE)).astype(np.float32))
        obs0 = jp.asarray(rng.normal(0.0, 0.5, (samples, obs_dim)).astype(np.float32))
        batch = g.Batch(
            obs=obs0,
            latent=latent0,
            log_prob=jp.asarray(rng.normal(-1.0, 0.1, (samples,)).astype(np.float32)),
            mean=mean0,
            log_std=log_std0,
            value=jp.asarray(rng.normal(0.0, 0.3, (samples,)).astype(np.float32)),
            advantage=jp.asarray(rng.normal(0.0, 1.0, (samples,)).astype(np.float32)),
            returns=jp.asarray(rng.normal(0.0, 0.5, (samples,)).astype(np.float32)),
        )

        # Sequential loop matching local_gpu_worker reference path.
        l_ref = learner0
        ref_update = jax.jit(lambda policy, mini, full: g.ppo_minibatch(policy, mini, full, cfg))
        mb = samples // cfg.minibatches
        acc_ref, rej_ref, kl_ref = 0, 0, []
        for _ in range(cfg.epochs):
            key, draw = jax.random.split(l_ref.key)
            l_ref = l_ref._replace(key=key)
            perm = jax.random.permutation(draw, samples)
            for idx in range(cfg.minibatches):
                ids = perm[idx * mb : (idx + 1) * mb]
                mini = jax.tree.map(lambda v: v[ids], batch)
                l_ref, m_ref = ref_update(l_ref, mini, batch)
                acc_ref += int(m_ref["accepted"])
                rej_ref += int(not m_ref["accepted"])
                kl_ref.append(float(m_ref["proposal_kl"]))

        fast_updater = fast.make_ppo_epoch_updater(g, cfg, samples)
        l_fast, summary = fast_updater(learner0, batch)

        self.assertEqual(int(summary["attempts"]), cfg.epochs * cfg.minibatches)
        self.assertEqual(int(summary["accepted_count"]), acc_ref)
        self.assertEqual(int(summary["rejected_count"]), rej_ref)
        self.assertTrue(bool(summary["all_finite"]))
        np.testing.assert_allclose(summary["proposal_kl_max"], max(kl_ref), rtol=1e-6)
        np.testing.assert_allclose(summary["proposal_kl_mean"], np.mean(kl_ref), rtol=1e-6)
        self.assertEqual(int(summary["proposal_kl_rejected_count"]), rej_ref)
        self.assertEqual(int(summary["proposal_nonfinite_rejected_count"]), 0)
        self.assertEqual(int(l_fast.step), int(l_ref.step))
        self.assertEqual(int(l_fast.accepted), int(l_ref.accepted))
        for a, b in zip(jax.tree.leaves(l_fast.params), jax.tree.leaves(l_ref.params)):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)

    def test_epoch_diagnostics_do_not_hide_earlier_rejections(self):
        cfg = g.PPOConfig(epochs=2, minibatches=2)

        def update(learner, mini, full, config):
            i = learner.step
            kl = jp.asarray([.07, jp.nan, .03, .01])[i]
            # A proposal may have a finite KL and still be rejected for nonfinite gradients/critic.
            return learner._replace(step=i+1), dict(proposal_kl=kl, proposal_finite=(i == 0) | (i == 3),
                                                     accepted=i == 3)

        run = fast.make_ppo_epoch_updater(SimpleNamespace(ppo_minibatch=update), cfg, 4)
        _, summary = run(g.init_learner(3, config=cfg), jp.zeros((4, 3)))
        np.testing.assert_allclose(summary["proposal_kl"], .01)  # Last attempt, as before.
        np.testing.assert_allclose(summary["proposal_kl_max"], .07)
        np.testing.assert_allclose(summary["proposal_kl_mean"], (.07 + .03 + .01) / 3)
        self.assertEqual(int(summary["proposal_kl_finite_count"]), 3)
        self.assertEqual(int(summary["proposal_kl_rejected_count"]), 1)
        self.assertEqual(int(summary["proposal_nonfinite_rejected_count"]), 2)
        self.assertEqual(int(summary["rejected_count"]), 3)
        self.assertFalse(bool(summary["all_finite"]))


class GpuFastRolloutParityTests(unittest.TestCase):
    _lock = None
    _env = None

    @classmethod
    def setUpClass(cls):
        if not any(d.platform == "gpu" for d in jax.devices()):
            raise unittest.SkipTest("CUDA GPU device required for GpuFastRolloutParityTests")
        if [pid for pid in _foreign_compute() if pid != os.getpid()]:
            raise RuntimeError("Foreign GPU compute process active; refusing shared GPU test")
        cls._lock = _acquire_lock(GPU_LOCK)
        import json
        from scripts.local_gpu_worker import task

        bank = json.loads(ANCHOR_BANK.read_text())
        cls._env = GpuContactTaskEnv(
            nworld=2,
            bank=bank,
            tasks=[task("transfer", "LEFT_HAND")],
            split="all",
            train_only=True,
            seed=0,
            controller="task_space_reach",
            horizon_s=20.0,
        )
        cls._env.validate_preparation()

    @classmethod
    def tearDownClass(cls):
        if cls._lock is not None:
            cls._lock.close()
            cls._lock = None

    def test_measure_fast_matches_reference(self):
        state = self._env.reset()
        pre = self._env.forward(state.data)
        ref = jax.jit(self._env.measure)(pre, state.assigned, state.goals, state.moving)
        act = jax.jit(lambda d, a, g_, m: fast.measure_fast(self._env, d, a, g_, m))(
            pre, state.assigned, state.goals, state.moving
        )
        for field in type(ref)._fields:
            rv = np.asarray(getattr(ref, field))
            av = np.asarray(getattr(act, field))
            if rv.dtype == bool or np.issubdtype(rv.dtype, np.integer):
                np.testing.assert_array_equal(av, rv, err_msg=field)
            else:
                np.testing.assert_allclose(av, rv, rtol=1e-5, atol=1e-5, err_msg=field)

    def test_short_horizon_advance_and_carrier_parity(self):
        state0 = self._env.reset()
        arrs = type("Arrays", (), dict(jp=jp, jax=jax))
        carrier_ref = numeric._TrainingCarrier(arrs, self._env)
        carrier_fast = fast.optimize_carrier(carrier_ref, self._env, compact_pools=False)
        adv_ref = jax.jit(lambda s, a: self._env._select(s.done, self._env.step(s, a[:, :10]), s))
        adv_fast = fast.build_fast_advance(self._env)

        pos_fn = jax.jit(numeric._positive(type("Arrays", (), dict(jp=jp)), self._env, state0))
        actions = {
            "zero": jp.zeros((2, 26), dtype=jp.float32),
            "positive": pos_fn(state0),
            "nontrivial": jp.asarray(np.full((2, 26), 0.15, dtype=np.float32)).at[:, 7].set(0.8).at[:, 8].set(-0.9),
        }
        for label, act in actions.items():
            with self.subTest(action=label):
                sr = carrier_ref.step(state0, act)
                sf = carrier_fast.step(state0, act)
                self.assertEqual(np.asarray(sf.done).tolist(), np.asarray(sr.done).tolist())
                self.assertEqual(np.asarray(sf.failure).tolist(), np.asarray(sr.failure).tolist())
                self.assertEqual(np.asarray(sf.operational_abort).tolist(), np.asarray(sr.operational_abort).tolist())
                self.assertEqual(
                    np.asarray(sf.metrics["applied_support_valid"]).tolist(),
                    np.asarray(sr.metrics["applied_support_valid"]).tolist(),
                )
                np.testing.assert_allclose(np.asarray(sf.data.qpos), np.asarray(sr.data.qpos), rtol=2e-4, atol=2e-4)
                np.testing.assert_allclose(np.asarray(sf.data.qvel), np.asarray(sr.data.qvel), rtol=2e-3, atol=2e-3)
                np.testing.assert_allclose(np.asarray(sf.reward), np.asarray(sr.reward), rtol=5e-4, atol=5e-4)
                np.testing.assert_allclose(np.asarray(sf.obs), np.asarray(sr.obs), rtol=5e-3, atol=5e-3)

        # Also check 10x build_fast_advance matches reference inner stepping with diagnostics.
        se_r, se_f = state0, state0
        for _ in range(10):
            se_r = adv_ref(se_r, actions["nontrivial"])
            se_f = adv_fast(se_f, actions["nontrivial"])
        np.testing.assert_allclose(np.asarray(se_f.data.qpos), np.asarray(se_r.data.qpos), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(
            np.asarray(se_f.metrics["valid_support_s"]), np.asarray(se_r.metrics["valid_support_s"]), rtol=1e-5, atol=1e-5
        )
        self.assertIn("actor_bounds_min_world_m", se_f.metrics)

    def test_resize_warp_pools_preserves_reset_and_rollout(self):
        saved = (self._env.initial_data, self._env._blank_data, self._env._compiled_reset, self._env.reset_done)
        try:
            fast.resize_warp_pools(self._env, naconmax=512, njmax=128)
            state = self._env.reset()
            self.assertEqual(state.data._impl.contact__geom.shape[0], 512)
            self.assertEqual(state.data._impl.efc__force.shape[1], 128)
            carrier = fast.optimize_carrier(
                numeric._TrainingCarrier(type("Arrays", (), dict(jp=jp, jax=jax)), self._env),
                self._env,
                compact_pools=False,
            )
            nxt = carrier.step(state, jp.zeros((2, 26), dtype=jp.float32))
            jax.block_until_ready(nxt)
            self.assertFalse(bool(np.any(np.asarray(nxt.operational_abort))))
        finally:
            self._env.initial_data, self._env._blank_data, self._env._compiled_reset, self._env.reset_done = saved


if __name__ == "__main__":
    unittest.main()
