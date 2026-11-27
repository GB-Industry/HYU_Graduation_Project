import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import GripRules, build_contact_model, grip_update
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv, ReleaseReason


def _rig(variant=Variant.DIRECTIONAL, *, gap=-.0001, pull=1., capacity=850.):
    connect = ('body1="hand" body2="hold" anchor="0 0 0"'
               if variant is Variant.DIRECTIONAL else 'site1="legacy" site2="target"')
    xml = f"""
    <mujoco>
      <option timestep=".002" integrator="implicitfast" gravity="0 0 0"/>
      <worldbody>
        <body name="hold"><geom name="grasp" type="box" size=".1 .1 .1" margin=".002" condim="1"/>
          <site name="target" pos="0 0 .1"/>
        </body>
        <geom name="step" type="box" size=".1 .13 .1" pos=".5 0 0"/>
        <body name="hand" pos="0 0 {.15 + gap}"><freejoint/>
          <inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>
          <geom name="lh" size=".05" mass="1" condim="1"/>
          <site name="legacy" pos="0 0 -.05"/>
          <site name="capture" zaxis="0 0 -1"/>
        </body>
        <body name="shoe" pos=".5 0 .14995"><freejoint/>
          <geom name="lf" type="box" size=".04 .095 .05" mass="1"/>
        </body>
        <geom name="rh" size=".01" pos="2 0 0"/>
        <geom name="rf" size=".01" pos="2 0 1"/>
      </worldbody>
      <equality><connect {connect} active="false" solref=".004 1" solimp=".99 .99 .001"/></equality>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    limbs = np.array([m.geom(name).id for name in ("lh", "rh", "lf", "rf")])
    return SimpleNamespace(
        xml=xml, native=m, variant=variant, rules=GripRules(), hold_ids=("grasp", "step"),
        limb_geoms=limbs, limb_bodies=m.geom_bodyid[limbs],
        limb_sites=np.array([m.site("legacy").id, -1, -1, -1]),
        capture_sites=np.array([m.site("capture").id, -1]),
        hold_geoms=np.array([m.geom("grasp").id, m.geom("step").id]),
        hold_sites=np.array([[m.site("target").id, -1], [-1, -1], [-1, -1], [-1, -1]]),
        eq_lookup=np.array([[0, -1], [-1, -1]]), eq_hands=np.array([0]), eq_holds=np.array([0]),
        stepable=np.array([False, True]), foot_normals=np.array([[0., 0., 1.], [0., 0., 1.]]),
        pull_local=np.array([[pull, 0., 0.], [0., 0., 0.]]),
        cone_cos=np.array([.8, -1.]), capacity=np.array([capacity, 0.]),
    )


class NativeContactTests(unittest.TestCase):
    def test_real_layout_builds_and_steps_detached_for_every_variant(self):
        layout = make_unified_layout("compact_anchor")
        for variant in Variant:
            with self.subTest(variant=variant):
                model = build_contact_model(layout, variant)
                env = NativeContactEnv(model)
                result = env.step(np.zeros(model.native.nu), [0, 0], [-1, -1])
                self.assertFalse(env.data.eq_active.any())
                self.assertEqual(result.applied.contacts.count.shape, (4, len(model.hold_ids)))
                self.assertEqual(result.applied.time_s, 0.)
                self.assertAlmostEqual(result.current.time_s, env.dt)

    def test_c_rejects_speculative_separating_and_deep_contacts(self):
        for gap, vz in ((.0004, 0.), (-.0001, .01), (-.0001, -.06), (-.0011, 0.)):
            with self.subTest(gap=gap, vz=vz):
                env = NativeContactEnv(_rig(gap=gap))
                env.data.qvel[2] = vz
                result = env.step([], [1, 0], [0, -1])
                self.assertFalse(result.acquired[0])
                self.assertFalse(env.data.eq_active.any())
                if gap > 0.:
                    self.assertEqual(result.applied.contacts.count[0, 0], 0)
                    self.assertGreater(result.applied.collision_world[0, 0, 2], 0.)

    def test_legacy_capture_allows_sub_mm_positive_gap(self):
        env = NativeContactEnv(_rig(Variant.BODY, gap=.0004))
        result = env.step([], [1, 0], [0, -1])
        self.assertTrue(result.acquired[0])
        self.assertAlmostEqual(result.candidate[0].site_gap_m, .0004)
        self.assertEqual(result.applied.hand_hold[0], 0)

    def test_trial_capacity_and_cone_failure_leave_anchors_unchanged(self):
        for pull, cap, reason in ((1., 10., ReleaseReason.CAPACITY), (-1., 850., ReleaseReason.DIRECTION)):
            with self.subTest(reason=reason):
                env = NativeContactEnv(_rig(pull=pull, capacity=cap))
                anchors = env.model.eq_data.copy()
                env.data.xfrc_applied[env.model.body("hand").id, 0] = 80.
                result = env.step([], [1, 0], [0, -1])
                self.assertTrue(result.candidate[0].eligible)
                self.assertEqual(result.trial_reason[0], reason)
                self.assertEqual(result.release_reason[0], ReleaseReason.NONE)
                self.assertFalse(env.data.eq_active.any())
                np.testing.assert_array_equal(env.model.eq_data, anchors)

    def test_capture_anchors_and_force_sign_are_session_local(self):
        cm = _rig()
        a, b = NativeContactEnv(cm), NativeContactEnv(cm)
        anchors = cm.native.eq_data.copy()
        for env, x in ((a, -.02), (b, .03)):
            env.data.qpos[0] = x
            env.data.xfrc_applied[env.model.body("hand").id, 0] = 80.
            result = env.step([], [1, 0], [0, -1])
            self.assertTrue(result.acquired[0])
            self.assertEqual(result.release_reason[0], ReleaseReason.NONE)
            self.assertAlmostEqual(env.model.eq_data[0, 3], x, places=6)
            applied = result.applied
            self.assertGreater(applied.load_world[0, 0], env.rules.cone_min_load)
            self.assertLess(applied.equality_world[0, 0], 0.)
            np.testing.assert_allclose(applied.load_world[0],
                                       -(applied.equality_world[0] + applied.collision_world[0, 0]))
        self.assertAlmostEqual(a.model.eq_data[0, 3], -.02, places=6)
        np.testing.assert_array_equal(cm.native.eq_data, anchors)
        a.reset()
        np.testing.assert_array_equal(a.model.eq_data, anchors)
        self.assertTrue(b.data.eq_active[0])

    def test_direction_uses_one_timer_interval_and_releases_at_endpoint(self):
        env = NativeContactEnv(_rig())
        hand = env.model.body("hand").id
        env.data.xfrc_applied[hand, 0] = 80.
        self.assertTrue(env.step([], [1, 0], [0, -1]).acquired[0])
        env.data.xfrc_applied[hand, 0] = -80.
        ticks = round(env.rules.directional_patience_s / env.dt)
        for i in range(1, ticks + 1):
            result = env.step([], [0, 0], [-1, -1])
            self.assertEqual(result.applied.hand_hold[0], 0)
            self.assertEqual(result.endpoint.hand_hold[0], 0)
            if i < ticks:
                self.assertAlmostEqual(result.violation_s[0], i * env.dt)
                self.assertEqual(result.release_reason[0], ReleaseReason.NONE)
        self.assertEqual(result.release_reason[0], ReleaseReason.DIRECTION)
        self.assertEqual(result.current.hand_hold[0], -1)
        self.assertFalse(env.data.eq_active[0])
        self.assertAlmostEqual(result.cooldown_s[0], env.rules.cooldown_s)
        self.assertIsNone(env.step([], [1, 0], [0, -1]).candidate[0])

    def test_only_applied_load_spends_stamina_and_command_releases_before_step(self):
        cm = _rig()
        env = NativeContactEnv(cm)
        env.data.xfrc_applied[env.model.body("hand").id, 0] = 80.
        result = env.step([], [1, 0], [0, -1])
        epoch = result.applied
        expected, *_ = grip_update(np, cm.rules, env.dt, np.ones(2), np.zeros(2), np.zeros(2),
                                   np.array([True, False]), np.array([cm.capacity[0], 0.]),
                                   epoch.equality_N, epoch.load_world, epoch.pull_world,
                                   np.array([cm.cone_cos[0], -1.]), epoch.grip_valid)
        self.assertTrue(result.acquired[0])
        np.testing.assert_allclose(result.stamina, expected, rtol=0., atol=1e-12)
        released = env.step([], [-1, 0], [-1, -1])
        self.assertEqual(released.release_reason[0], ReleaseReason.COMMAND)
        self.assertEqual(released.applied.hand_hold[0], -1)
        self.assertEqual(released.endpoint.hand_hold[0], -1)
        self.assertAlmostEqual(released.cooldown_s[0], cm.rules.cooldown_s - env.dt)

    def test_foot_support_is_collision_only_and_reports_sole_regions(self):
        env = NativeContactEnv(_rig())
        env.data.xfrc_applied[env.model.body("shoe").id, 2] = -80.
        epoch = env.step([], [1, 0], [1, -1]).applied
        self.assertFalse(env.data.eq_active.any())
        self.assertTrue(epoch.foot_support[0, 1])
        self.assertGreater(epoch.contacts.count[2, 1], 0)
        self.assertGreater(epoch.contacts.force_world[2, 1, 2], 5.)
        np.testing.assert_allclose(epoch.contacts.normal_world[2, 1], [0., 0., 1.])
        self.assertLess(epoch.contacts.local_pos[2, 1, 2], -.049)
        self.assertTrue(np.all(epoch.contacts.regions_N[2, 1] > 0.))


if __name__ == "__main__":
    unittest.main()
