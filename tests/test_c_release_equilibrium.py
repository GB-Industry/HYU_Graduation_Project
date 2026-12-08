from dataclasses import replace
import unittest

import mujoco as mj
import numpy as np

from boulder_v1.c_goal_tasks import build_fixture
from boulder_v1.c_release_equilibrium import solve_native_release_equilibrium, solve_release_equilibrium
from boulder_v1.runtime import IMPEDANCE_GAINS
from boulder_v1.schema import Limb
from boulder_v1.support import FORCE_TOLERANCE, MIN_FOOT_LOAD
from boulder_v1.unified_native import NativeContactEnv


class NativeReleaseEquilibriumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cm, seed = build_fixture("compact_anchor")
        cls.env = env = NativeContactEnv(cls.cm, seed["seed_qpos"])
        m, d = env.model, env.data
        cls.joints = joints = m.actuator_trnid[:, 0]
        cls.motors = vadr = m.jnt_dofadr[joints]
        qadr = m.jnt_qposadr[joints]
        names = [m.joint(j).name.removeprefix("left_").removeprefix("right_") for j in joints]
        kp, kd = np.array([IMPEDANCE_GAINS.get(n.split("_")[0], (18., 1.5)) for n in names]).T
        for tick in range(310):
            tau = seed["feedforward_tau"] + kp * (seed["ref"] - d.qpos[qadr]) - kd * d.qvel[vadr]
            step = env.step(tau / m.actuator_gear[:, 0], np.full(2, int(tick == 0)), cls.cm.source[:2])
            if tick == 0 and not step.acquired.all():
                raise AssertionError("Both hands must actually acquire for the test fixture")
        cls.source = dict(cls.cm.layout.scene.start_configuration)

    def _check_balance(self, result, retained, horizon):
        self.assertEqual(result.status, "feasible", result.detail)
        cm, m, d = self.cm, self.env.model, self.env.data
        static = mj.MjData(m)
        static.qpos[:] = d.qpos
        mj.mj_forward(m, static)
        reactions = np.zeros(m.nv)
        total_force = np.zeros(3)
        moment_at_com = np.zeros(3)
        feet = {}
        self.assertEqual({r.limb: r.hold for r in result.reactions}, retained)
        for r in result.reactions:
            i, h = tuple(Limb).index(r.limb), cm.hold_ids.index(r.hold)
            force, pos = np.asarray(r.force_world_N), np.asarray(r.point_world_m)
            body = cm.limb_bodies[i]
            mj.mj_applyFT(m, static, force, np.zeros(3), pos, body, reactions)
            total_force += force
            moment_at_com += np.cross(pos - static.subtree_com[m.body("climber_root").id], force)
            if r.limb.is_hand:
                eq = cm.eq_lookup[i, h]
                anchor = d.xpos[body] + d.xmat[body].reshape(3, 3) @ m.eq_data[eq, :3]
                np.testing.assert_allclose(pos, anchor, atol=1e-12, rtol=0.)
                self.assertGreater(np.linalg.norm(pos - d.site_xpos[cm.limb_sites[i]]), .001)
                self.assertIsNone(r.contact_id)
                pull = d.geom_xmat[cm.hold_geoms[h]].reshape(3, 3) @ cm.pull_local[h]
                norm = np.linalg.norm(force)
                self.assertGreaterEqual(-pull @ force + 1e-6, cm.cone_cos[h] * norm)
                base = cm.capacity[h]
                self.assertLessEqual(norm, r.capacity_N + 1e-6)
                self.assertAlmostEqual(r.capacity_N, base * (self.env.stamina[i] - horizon * cm.rules.fatigue_rate
                                                             * (r.capacity_N / base)**2))
            else:
                row = d.contact[r.contact_id]
                shoe = cm.collision_geoms[i]
                self.assertEqual({row.geom1, row.geom2}, {shoe, cm.hold_geoms[h]})
                np.testing.assert_allclose(pos, row.pos, atol=1e-12, rtol=0.)
                measured = np.zeros(6)
                mj.mj_contactForce(m, d, r.contact_id, measured)
                self.assertGreater(measured[0], FORCE_TOLERANCE)
                local = row.frame.reshape(3, 3) @ force * (1 if row.geom2 == shoe else -1)
                self.assertAlmostEqual(r.normal_N, local[0])
                self.assertGreaterEqual(local[0], -1e-6)
                self.assertLessEqual(np.sum(np.abs(local[1:]) / row.friction[:2]), local[0] + 1e-6)
                feet.setdefault(r.limb, []).append(r.normal_N)
        self.assertTrue(any(len(loads) > 1 for loads in feet.values()), "must exercise a multi-point patch")
        self.assertTrue(all(sum(loads) > MIN_FOOT_LOAD for loads in feet.values()))
        torque = np.asarray(result.torque_targets_Nm)
        self.assertEqual(tuple(result.torques_Nm), tuple(m.joint(j).name for j in self.joints))
        np.testing.assert_array_equal(torque, tuple(result.torques_Nm.values()))
        ctrl = torque / m.actuator_gear[:, 0]
        self.assertTrue(np.all(ctrl >= .9 * m.actuator_ctrlrange[:, 0] - 1e-8))
        self.assertTrue(np.all(ctrl <= .9 * m.actuator_ctrlrange[:, 1] + 1e-8))
        reactions[self.motors] += torque
        np.testing.assert_allclose(reactions, static.qfrc_bias - static.qfrc_passive, atol=1e-6, rtol=0.)
        np.testing.assert_allclose(total_force, -m.opt.gravity * m.body_subtreemass[m.body("climber_root").id],
                                   atol=1e-6, rtol=0.)
        np.testing.assert_allclose(moment_at_com, 0., atol=1e-6, rtol=0.)
        np.testing.assert_allclose(result.free_root_residual, np.zeros(6), atol=1e-6, rtol=0.)

    def test_native_four_support_and_three_support_witnesses_without_force_injection(self):
        env, cm = self.env, self.cm
        m, d = env.model, env.data
        spec = mj.mjtState.mjSTATE_INTEGRATION
        before, after = np.empty((2, mj.mj_stateSize(m, spec)))
        mj.mj_getState(m, d, before, spec)
        anchors, old_constraint = m.eq_data.copy(), d.efc_force.copy()
        self._check_balance(solve_native_release_equilibrium(env), self.source, m.opt.timestep)
        for drop in (Limb.RIGHT_HAND, Limb.RIGHT_FOOT):
            with self.subTest(drop=drop):
                retained = {l: h for l, h in self.source.items() if l != drop}
                indices = {tuple(Limb).index(l): cm.hold_ids.index(h) for l, h in retained.items()}
                result = solve_release_equilibrium(cm, d, indices, stamina=env.stamina, fatigue_horizon_s=.2)
                self._check_balance(result, retained, .2)
        mj.mj_getState(m, d, after, spec)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(anchors, m.eq_data)
        np.testing.assert_array_equal(old_constraint, d.efc_force)
        self.assertFalse(np.any(d.qfrc_applied) or np.any(d.xfrc_applied))
        root = m.joint("root").dofadr[0]
        np.testing.assert_array_equal(d.qfrc_actuator[root:root + 6], 0.)

    def test_negative_when_fatigued_or_motor_box_too_small(self):
        for options in ({"stamina": (0., 0.)}, {"stamina": self.env.stamina, "motor_reserve_fraction": .99}):
            with self.subTest(options=options):
                result = solve_release_equilibrium(self.cm, self.env.data, **options)
                self.assertEqual((result.status, result.reason), ("negative", "relaxed_lp_infeasible"))
                self.assertIsNone(result.torque_targets_Nm)
                self.assertFalse(result.reactions)

    def test_inner_only_direction_failure_is_inconclusive(self):
        # Oppose every pull axis, with a large bypass to distinguish the LPs.
        cm = replace(self.cm, pull_local=-self.cm.pull_local,
                     rules=replace(self.cm.rules, cone_min_load=500.))
        result = solve_release_equilibrium(cm, self.env.data, stamina=self.env.stamina)
        self.assertEqual((result.status, result.reason), ("inconclusive", "inner_lp_infeasible"))
        self.assertIsNone(result.torque_targets_Nm)

    def test_rejects_rom_missing_grip_missing_patch_and_external_support(self):
        env, cm = self.env, self.cm
        m = env.model
        scratch = mj.MjData(m)
        for expected in ("rom_violation", "hand_evidence", "foot_evidence", "external_forces"):
            with self.subTest(expected=expected):
                mj.mj_copyData(scratch, m, env.data)
                retained = self.source.copy()
                if expected == "rom_violation":
                    j = self.joints[0]
                    scratch.qpos[m.jnt_qposadr[j]] = m.jnt_range[j, 1] + .01
                elif expected == "hand_evidence":
                    scratch.eq_active[cm.eq_lookup[0, cm.source[0]]] = False
                elif expected == "foot_evidence":
                    retained[Limb.RIGHT_FOOT] = cm.hold_ids[cm.destinations[3]]
                else:
                    scratch.qfrc_applied[0] = 1.
                result = solve_release_equilibrium(cm, scratch, retained, stamina=env.stamina)
                self.assertEqual(result.reason, expected)
                self.assertEqual(result.status, "negative" if expected == "rom_violation" else "inconclusive")
                self.assertIsNone(result.torque_targets_Nm)


if __name__ == "__main__":
    unittest.main()
