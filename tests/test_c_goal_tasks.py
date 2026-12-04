import hashlib
from dataclasses import replace
import unittest

import mujoco as mj
import numpy as np

from boulder_v1 import c_goal_tasks as tasks
from boulder_v1.contact_geometry import Frame
from boulder_v1.contact_ik import solve_foot_reference
from boulder_v1.goal_motor import GoalMotor
from boulder_v1.schema import Limb
from boulder_v1.support import MIN_NORMAL_ALIGNMENT
from boulder_v1.unified_body import Variant


class CatalogTests(unittest.TestCase):
    def test_stable_ids_and_disjoint_bank_commands(self):
        self.assertEqual(tuple(tasks.CASE_BANKS), ("train", "development", "final"))
        self.assertEqual(tuple(map(len, tasks.CASE_BANKS.values())), (40, 40, 60))
        self.assertEqual(tuple(sorted(tasks.CASES)), tasks.CASES)
        self.assertEqual([c.case_id for c in tasks.CASES], list(range(140)))
        self.assertEqual(len({c.id for c in tasks.CASES}), len(tasks.CASES))
        self.assertEqual(tasks.CASES[0].id, "train:compact_anchor:baseline:shift:near")
        self.assertEqual(tasks.CASES[0].categorical_ids, (0, 0, 0, 0, 0, -1))
        self.assertEqual(tasks.CASES[-1].categorical_ids, (2, 2, 1, 4, 1, 3))
        for layout in tasks.LAYOUTS[:2]:
            for profile in tasks.PROFILES:
                commands = [{(c.family, c.moving_limb, c.value) for c in cases
                             if (c.layout, c.profile) == (layout, profile)}
                            for cases in tasks.CASE_BANKS.values()]
                for command_bank in commands:
                    self.assertEqual({family for family, _, _ in command_bank}, set(tasks.FAMILIES))
                    self.assertEqual(len(command_bank), 10)
                self.assertEqual(len(set.union(*commands)), sum(map(len, commands)))
        self.assertTrue(all(c.split == "final" for c in tasks.CASES if c.layout == "easy_slab_offset"))

    def test_curriculum_family_weights_and_retention(self):
        def weights(table):
            self.assertEqual(list(table), [c.case_id for c in tasks.TRAIN_CASES])
            self.assertAlmostEqual(sum(table.values()), 1.)
            return [sum(table[c.case_id] for c in tasks.TRAIN_CASES if c.family == f) for f in tasks.FAMILIES]

        np.testing.assert_allclose(weights(tasks.fixed_probabilities("heel")), (0., 0., 1., 0., 0.))
        np.testing.assert_allclose(weights(tasks.sequential_probabilities(3)), (0., 0., 0., 1., 0.))
        self.assertEqual(tasks.mixed_probabilities(0), tasks.sequential_probabilities(0))
        np.testing.assert_allclose(weights(tasks.mixed_probabilities(2)), (.2, .2, .6, 0., 0.))
        np.testing.assert_allclose(weights(tasks.mixed_probabilities(4)), (.1, .1, .1, .1, .6))
        success = {c.case_id: float(c.family != "shift") for c in tasks.TRAIN_CASES}
        np.testing.assert_allclose(weights(tasks.adaptive_probabilities(2, success)), (.6, .1, .3, 0., 0.))
        all_success = dict.fromkeys(success, 1.)
        self.assertEqual(tasks.adaptive_probabilities(4, all_success), tasks.mixed_probabilities(4))
        with self.assertRaises(ValueError):
            tasks.mixed_probabilities(True)
        with self.assertRaises(ValueError):
            tasks.fixed_probabilities("unknown")
        for data in ({0: np.nan}, {0: 1.01}, {False: 1.}, {0: True},
                     {tasks.CASE_BANKS["development"][0].case_id: .5}, {tasks.CASE_BANKS["final"][0].case_id: .5}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                tasks.adaptive_probabilities(2, data)


class FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = {(layout, profile): tasks.build_fixture(layout, profile)
                        for layout in tasks.LAYOUTS for profile in tasks.PROFILES}

    def test_matches_historical_models_and_pointed_seed(self):
        from scripts.probe_c_active_toe import pointed_setup
        from scripts.probe_c_easy_transfer import easy_slab

        cm, seed = self.fixtures["compact_anchor", "baseline"]
        old, qpos, tau, ik = pointed_setup()
        self.assertEqual(cm.xml, old.xml)
        np.testing.assert_array_equal(seed["seed_qpos"], qpos)
        np.testing.assert_array_equal(seed["feedforward_tau"], tau)
        self.assertEqual(seed["pointed_ik"]["changed_joints"], tuple(ik["changed_joints"]))
        self.assertEqual(seed["pointed_ik"]["pitch_deg"], -15.)
        self.assertEqual(self.fixtures["easy_slab", "baseline"][0].layout, easy_slab())

    def test_fresh_toe_models_and_exact_identities(self):
        for cm, seed in self.fixtures.values():
            m = cm.native
            self.assertEqual((cm.variant, cm.shoe, m.nq, m.nu), (Variant.DIRECTIONAL, "toe-v1", 34, 27))
            self.assertEqual(m.opt.timestep, .002)
            self.assertFalse(m.eq_active0.any())
            self.assertTrue(np.all(m.geom_type[cm.collision_geoms[2:]] == mj.mjtGeom.mjGEOM_MESH))
            self.assertEqual(set(cm.eq_hands), {0, 1})
            np.testing.assert_array_equal(m.eq_obj1id, cm.limb_bodies[cm.eq_hands])
            self.assertEqual(seed["source_holds"], ("left_hand", "right_hand", "left_foot", "right_foot"))
            joint_ids = m.actuator_trnid[:, 0]
            self.assertTrue(np.all(m.jnt_type[joint_ids] == mj.mjtJoint.mjJNT_HINGE))
            np.testing.assert_array_equal(seed["ref"], seed["seed_qpos"][m.jnt_qposadr[joint_ids]])
            self.assertTrue(np.isfinite(seed["feedforward_tau"]).all())
            self.assertGreater(seed["reset_destination_gap_m"], .0002)
            buf = np.empty(mj.mj_sizeModel(m), np.uint8)
            mj.mj_saveModel(m, buffer=buf)
            self.assertEqual(seed["compiled_model_sha256"], hashlib.sha256(buf).hexdigest())
            for key, value in tasks.fixture_identity(cm).items():
                self.assertEqual(seed[key], value)
        cm, seed = self.fixtures["compact_anchor", "baseline"]
        fresh, again = tasks.build_fixture("compact_anchor")
        self.assertIsNot(cm.native, fresh.native)
        self.assertFalse(np.shares_memory(seed["seed_qpos"], again["seed_qpos"]))
        self.assertEqual(seed["seed_sha256"], again["seed_sha256"])
        self.assertEqual(seed["contact_sha256"], again["contact_sha256"])
        with self.assertRaises(ValueError):
            tasks.build_fixture("slab")

    def test_layout_and_capability_change_real_compiled_or_contact_fields(self):
        slab, slab_seed = self.fixtures["easy_slab", "baseline"]
        variant, variant_seed = self.fixtures["easy_slab_offset", "baseline"]
        dst = slab.destinations[3]
        keep = np.arange(len(slab.hold_ids)) != dst
        one, two = (mj.MjData(cm.native) for cm in (slab, variant))
        for cm, data in ((slab, one), (variant, two)):
            mj.mj_kinematics(cm.native, data)
        np.testing.assert_array_equal(one.geom_xpos[slab.hold_geoms[keep]], two.geom_xpos[variant.hold_geoms[keep]])
        np.testing.assert_array_equal(one.geom_xmat[slab.hold_geoms[keep]], two.geom_xmat[variant.hold_geoms[keep]])
        self.assertAlmostEqual(two.geom_xpos[variant.hold_geoms[dst], 0] - one.geom_xpos[slab.hold_geoms[dst], 0], .015)
        a, b = (cm.layout.scene.region(cm.hold_ids[dst]) for cm in (slab, variant))
        self.assertAlmostEqual(b.position[0] - a.position[0], .015)
        self.assertGreater(b.position[2], a.position[2])
        np.testing.assert_allclose(slab.foot_normals[dst] @ variant.foot_normals[dst], np.cos(np.deg2rad(4.)))
        self.assertNotEqual(slab_seed["compiled_model_sha256"], variant_seed["compiled_model_sha256"])
        self.assertNotEqual(slab_seed["contact_sha256"], variant_seed["contact_sha256"])
        for layout in tasks.LAYOUTS:
            cm, seed = self.fixtures[layout, "baseline"]
            reduced, identity = self.fixtures[layout, "grip_90"]
            self.assertEqual((cm.profile.grip_capacity, reduced.profile.grip_capacity), (850., 765.))
            np.testing.assert_allclose(reduced.capacity[cm.source[:2]], cm.capacity[cm.source[:2]] * .9)
            self.assertNotEqual(seed["profile_sha256"], identity["profile_sha256"])
            self.assertNotEqual(seed["contact_sha256"], identity["contact_sha256"])
            # Changing capacity without changing the MJB must still change the contact digest.
            edited = tasks.fixture_identity(replace(cm, capacity=reduced.capacity))
            self.assertEqual(seed["compiled_model_sha256"], edited["compiled_model_sha256"])
            self.assertNotEqual(seed["contact_sha256"], edited["contact_sha256"])

    def test_resolved_goal_uses_world_axes_and_compiled_tread(self):
        for case in tasks.CASES:
            cm, seed = self.fixtures[case.layout, case.profile]
            with self.subTest(case=case.id):
                g = tasks.goal_condition(case, cm, seed)
                self.assertEqual((g.family_id, g.level_id, g.moving_limb), case.categorical_ids[-3:])
                self.assertAlmostEqual(np.linalg.norm(g.axis_world), 1.)
                if case.family in ("shift", "rise"):
                    np.testing.assert_allclose(g.target_displacement_world, np.asarray(g.axis_world) * case.value)
                elif case.family in ("heel", "unload"):
                    self.assertEqual(case.moving_limb, Limb.RIGHT_FOOT)
                    self.assertEqual(g.target_scalar, case.value)
                    np.testing.assert_array_equal(g.axis_world, cm.foot_normals[cm.source[3]])
                else:
                    m = cm.native
                    data = mj.MjData(m)
                    data.qpos[:] = seed["seed_qpos"]
                    mj.mj_kinematics(m, data)
                    self.assertEqual(g.destination_hold, cm.destinations[3])
                    self.assertEqual(g.source_hold, cm.source[3])
                    geom = cm.hold_geoms[g.destination_hold]
                    rot = data.geom_xmat[geom].reshape(3, 3)
                    np.testing.assert_array_equal(g.target_rotation_world, rot)
                    target = np.asarray(g.target_site_world)
                    local = (target - data.geom_xpos[geom]) @ rot
                    np.testing.assert_allclose(local[:2], (0., case.value), atol=1e-12)
                    self.assertGreater(local[2], m.geom_size[geom, 2])
                    np.testing.assert_allclose(target - data.site_xpos[cm.limb_sites[3]], g.target_displacement_world)
        cm, seed = self.fixtures["easy_slab", "baseline"]
        with self.assertRaisesRegex(ValueError, "do not match"):
            tasks.goal_condition(tasks.CASES[0], cm, seed)

    def test_transition_scratch_endpoints_only(self):
        for case in (c for c in tasks.CASES if c.family == "contact_transition"):
            with self.subTest(case=case.id):
                cm, seed = self.fixtures[case.layout, case.profile]
                g = tasks.goal_condition(case, cm, seed)
                m = cm.native
                shoe, src, dst = (int(i) for i in (cm.collision_geoms[3], cm.hold_geoms[g.source_hold],
                                                  cm.hold_geoms[g.destination_hold]))
                # Tiny closure for a geometric manifold, not a runtime reset/reference.
                normal = cm.foot_normals[g.destination_hold]
                touch = np.asarray(g.target_site_world) - .00005 * normal
                q = solve_foot_reference(m, seed["seed_qpos"], Limb.RIGHT_FOOT,
                                         Frame(tuple(touch), g.target_rotation_world),
                                         max_iterations=55, tolerance=1e-6)
                self.assertTrue(q.converged, q.reason)
                d = mj.MjData(m)
                d.qpos[:] = q.qpos
                mj.mj_fwdPosition(m, d)
                self.assertGreater(mj.mj_geomDistance(m, d, shoe, src, 1., None), .0002)
                rows = [row for row in d.contact if shoe in (row.geom1, row.geom2)]
                self.assertTrue(rows)
                for row in rows:
                    self.assertEqual({row.geom1, row.geom2}, {shoe, dst})
                    self.assertGreater(row.dist, -cm.rules.max_penetration_m)
                    self.assertLessEqual(row.dist, 0.)
                    axis = row.frame[:3] * (1. if row.geom2 == shoe else -1.)
                    self.assertGreaterEqual(axis @ normal, MIN_NORMAL_ALIGNMENT)

    def test_native_entry_only(self):
        from scripts.probe_c_easy_transfer import NativeAudit
        from scripts.probe_large_body_motion import CALM, WINDOW, MotorMap, guard, speed

        for layout, profile in self.fixtures:
            with self.subTest(layout=layout, profile=profile):
                # The Native owner may update model-local anchors. Do not reuse the audited model.
                cm, seed = tasks.build_fixture(layout, profile)
                env = NativeAudit(cm, seed["seed_qpos"])
                m, d = env.model, env.data
                motors, goal = MotorMap.from_model(m), GoalMotor(m)
                required = dict(enumerate(map(int, cm.source)))
                allowed = {frozenset((int(g), int(h))) for g, h in zip(cm.collision_geoms, cm.hold_geoms[cm.source])}
                ff, prior = seed["feedforward_tau"], seed["ref"]
                ref, rate = prior.copy(), np.zeros(m.nu)
                calm = 0
                for tick in range(round(tasks.ENTRY_S / env.dt)):
                    pre = speed(d, motors)
                    if layout == "compact_anchor":
                        tau = ff + motors.kp * (prior - d.qpos[motors.qadr]) - motors.kd * d.qvel[motors.vadr]
                        ctrl = np.clip(tau / motors.gear, *m.actuator_ctrlrange.T)
                    else:
                        ref, rate, ctrl = goal.command(d, ref, rate, prior, ff)
                    env.raw.clear()
                    step = env.step(ctrl, np.full(2, int(tick == 0)), cm.source[:2])
                    if tick == 0:
                        self.assertTrue(step.acquired.all(), step.trial_reason)
                    self.assertEqual(guard(env, step, motors, required, allowed), {}, f"tick {tick}")
                    for epoch in (step.applied, step.endpoint, step.current):
                        raw = env.raw[id(epoch)]
                        self.assertGreater(raw[1, 0], .0002)
                        self.assertEqual(raw[1, 1], 0)
                        self.assertEqual(raw[0, 4], 0)  # no inadmissible loaded source RF rows
                    quiet = (np.maximum(pre, speed(d, motors)) <= CALM).all() and not step.violation_s.any()
                    calm = calm + 1 if quiet else 0
                self.assertGreaterEqual(calm, round(WINDOW / env.dt))


if __name__ == "__main__":
    unittest.main()
