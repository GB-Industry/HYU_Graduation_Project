"""CPU JAX math and synthetic contact/contract tests, never native integration."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jp
import numpy as np
import mujoco

from boulder_v1.gpu_env import GpuClimbingEnv, motor_reference, stamina_step, sphere_box_gap, box_gap, support_clock, release_invalid_grips, capture_facing


class GpuMechanicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.config.jax_platforms != "cpu":
            raise RuntimeError("Run these nonphysical math tests with JAX_PLATFORMS=cpu")
        from jax._src import xla_bridge
        cls.plugins=patch.object(xla_bridge,"discover_pjrt_plugins",return_value=None)
        cls.plugins.start(); cls.addClassCleanup(cls.plugins.stop)

    def setUp(self):
        for module in (mujoco,mujoco._functions):
            for name in ("mj_step","mj_step1","mj_step2"):
                self.enterContext(patch.object(module,name,side_effect=AssertionError("No native integration")))

    def test_braking_history_obeys_speed_acceleration_and_rom(self):
        ranges=jp.tile(jp.asarray([[-.1,.1]]),(25,1))
        ref=jp.zeros((4,25)); rate=jp.zeros_like(ref)
        advance=jax.jit(lambda r,v:motor_reference(r,v,jp.ones_like(r),ranges,.002))
        for _ in range(260):
            new,velocity,bad=advance(ref,rate)
            self.assertFalse(np.any(bad))
            self.assertLessEqual(float(jp.max(jp.abs(velocity))),.500001)
            self.assertLessEqual(float(jp.max(jp.abs(velocity-rate))),.004002)
            self.assertLessEqual(float(jp.max(new)),.100002)
            ref,rate=new,velocity
        self.assertLess(float(jp.max(jp.abs(rate))),.01)

    def test_zero_action_brakes_instead_of_erasing_reference_history(self):
        q=jp.zeros((2,25)); rate=jp.full_like(q,.1)
        ref,new_rate,bad=motor_reference(q,rate,jp.zeros_like(q),jp.tile(jp.array([[-1.,1.]]),(25,1)),.002)
        np.testing.assert_allclose(new_rate,.096,atol=1e-7)
        np.testing.assert_allclose(ref,.000192,atol=1e-8)
        self.assertFalse(np.any(bad))

    def test_fatigue_uses_base_capacity_and_detached_recovery(self):
        s=jp.array([[.5,.5],[1.,1.]])
        result=stamina_step(s,jp.array([[100.,100.],[0.,0.]]),jp.full((2,2),200.),
            jp.array([[True,False],[True,False]]),.002)
        self.assertAlmostEqual(float(result[0,0]),.5-.01*.25*.002,places=7)
        self.assertAlmostEqual(float(result[0,1]),1.-.5*np.exp(-.05*.002),places=7)
        self.assertEqual(float(result[1,0]),1.)

    def test_loading_never_credits_target_support_before_actual_separation(self):
        ticks=jp.zeros((2,2),jp.int32)
        supported=jp.ones((2,2),bool); not_separated=jp.zeros_like(supported)
        for _ in range(60): ticks=support_clock(ticks,supported,not_separated)
        np.testing.assert_array_equal(ticks,0)
        ticks=support_clock(ticks,supported,~not_separated)
        np.testing.assert_array_equal(ticks,1)  # First endpoint duration is zero.
        for _ in range(50): ticks=support_clock(ticks,supported,~not_separated)
        np.testing.assert_array_equal(ticks,51)  # 0.1 seconds of valid history.
        np.testing.assert_array_equal(support_clock(ticks,~supported,~not_separated),0)

    def test_terminal_grip_failure_releases_only_the_invalid_hands(self):
        active=jp.array([[True,False,False,True],[True,False,False,True]])
        hands=jp.array([0,0,1,1]); invalid=jp.array([[True,False],[False,True]])
        released=release_invalid_grips(active,hands,invalid)
        np.testing.assert_array_equal(released,[[False,False,False,True],[True,False,False,False]])
        np.testing.assert_array_equal(release_invalid_grips(active,hands,jp.zeros((2,2),bool)),active)

    def test_capture_facing_matches_native_double_normal_convention(self):
        from boulder_v1.contact import orientation_compatibility
        for angle in (0.,20.,30.,40.,180.):
            a=np.radians(angle); rot=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
            native=orientation_compatibility(-rot[:,2],np.array([0.,0.,1.]))
            self.assertAlmostEqual(float(capture_facing(jp.asarray(rot),jp.eye(3))),native,places=6)

    def test_sphere_box_signed_gap_inside_face_and_corner(self):
        centers=jp.zeros((3,3)); rotations=jp.broadcast_to(jp.eye(3),(3,3,3))
        spheres=jp.asarray([[2.,0.,0.],[0.,0.,0.],[2.,2.,0.]])
        gap=sphere_box_gap(centers,rotations,jp.ones((3,3)),spheres,jp.full(3,.2))
        np.testing.assert_allclose(gap,[.8,-1.2,np.sqrt(2)-.2],atol=2e-7)

    def test_sat_gap_is_conservative_not_false_euclidean_clearance(self):
        origin=jp.zeros((3,3)); eye=jp.broadcast_to(jp.eye(3),(3,3,3)); size=jp.ones((3,3))
        gap=box_gap(origin,eye,size,jp.asarray([[3.,0.,0.],[3.,3.,0.],[1.,0.,0.]]),eye,size)
        np.testing.assert_allclose(gap,[1.,1.,-1.],atol=1e-7)
        self.assertLess(float(gap[1]),np.sqrt(2))

    def contact_fixture(self):
        e=object.__new__(GpuClimbingEnv); e.nworld=2
        e.holds=("left","right"); e.hold_geoms=jp.array([4,5]); e.effector_geoms=jp.arange(4)
        e.effector_bodies=jp.arange(4); e.body_ids=jp.array([0,1,2,3,4,5]); e.body_roots=jp.zeros(6,jp.int32)
        e.native=SimpleNamespace(neq=4); e.eq_hands=jp.array([0,0,1,1]); e.eq_holds=jp.array([0,1,0,1])
        e.dof_ancestors=jp.zeros((6,1)).at[2,0].set(1.)
        e.sizes=jp.ones((6,3))
        e.foot_normals=jp.asarray([[0.,0.,1.],[0.,0.,1.]])
        e.affordances=jp.array([[False,False],[False,False],[True,True],[True,True]])
        force=jp.tile(jp.asarray([3.,4.,0.,0.,0.,12.,3.,3.,3.,3.,3.,3.,3.,3.]),(2,1))
        p=SimpleNamespace(contact__geom=jp.array([[4,2],[5,3],[4,2],[5,3]]),nacon=jp.array([4]),
            contact__worldid=jp.array([0,0,1,1]),contact__efc_address=jp.array([[6],[10],[6],[10]]),
            nefc=jp.array([14,14]),efc__force=force,contact__dim=jp.full(4,3),
            contact__friction=jp.full((4,5),.9),contact__frame=jp.tile(jp.asarray(
                [[[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]]]),(4,1,1)),contact__pos=jp.zeros((4,3)),
            efc__type=jp.tile(jp.array([0]*6+[6]*8),(2,1)),
            efc__id=jp.tile(jp.array([0,0,0,2,2,2]+[0]*8),(2,1)),overflow=jp.zeros(2,jp.int32))
        d=SimpleNamespace(_impl=p,eq_active=jp.tile(jp.array([True,False,True,False]),(2,1)),
            cvel=jp.zeros((2,6,6)),subtree_com=jp.zeros((2,6,3)),qvel=jp.zeros((2,1)),
            cdof=jp.tile(jp.array([[[0.,0.,0.,1.,0.,0.]]]),(2,1,1)),
            geom_xmat=jp.tile(jp.eye(3),(2,6,1,1)),geom_xpos=jp.zeros((2,6,3)))
        assigned=jp.tile(jp.array([0,1,0,1]),(2,1))
        return e,d,assigned

    def test_real_constraint_rows_and_pyramidal_contacts_reduce_per_world(self):
        e,d,a=self.contact_fixture(); result=e.measure(d,a,a,jp.full(2,-1))
        np.testing.assert_allclose(result.hand_load,[[5.,12.],[5.,12.]])
        np.testing.assert_array_equal(result.hand_rows,[[3,3],[3,3]])
        np.testing.assert_allclose(result.foot_force,[[[12.,0.],[0.,12.]]]*2)
        self.assertFalse(np.any(result.bad_contact))
        self.assertFalse(np.any(result.overflow))

    def test_contact_patch_uses_actual_local_force_points_and_anatomical_side(self):
        e,d,a=self.contact_fixture()
        d.geom_xpos=d.geom_xpos.at[:,2:,2].set(1.)
        d._impl.contact__pos=d._impl.contact__pos.at[:,0].set(jp.array([1.,-1.,1.,-1.]))
        result=jax.jit(lambda:e.measure(d,a,a,jp.full(2,-1)))()
        np.testing.assert_allclose(result.foot_patch[:,:,5],1.)  # medial fraction, both feet
        np.testing.assert_allclose(result.foot_patch[:,:,6],0.)
        np.testing.assert_allclose(result.foot_patch[:,:,7],1.)
        np.testing.assert_allclose(result.foot_patch[:,:,2],-1.)

    def test_signed_world_vectors_keep_equality_components_and_contact_direction(self):
        e,d,a=self.contact_fixture();e.body_roots=jp.array([1,1,1,1,0,0])
        result=e.measure(d,a,a,jp.full(2,-1))
        np.testing.assert_allclose(result.external_world[:,:2],[[[3.,4.,0.],[0.,0.,12.]]]*2)
        np.testing.assert_allclose(result.external_world[:,2:,2],12.)

    def test_applied_contact_velocity_uses_endpoint_qvel_not_stale_cvel(self):
        e,d,a=self.contact_fixture(); d.qvel=d.qvel.at[1,0].set(.02)
        result=e.measure(d,a,a,jp.full(2,-1))
        self.assertAlmostEqual(float(result.foot_slip[1,0,0]),.02,places=7)
        self.assertEqual(float(result.foot_slip[0,0,0]),0.)
        self.assertEqual(float(result.foot_slip[1,1,1]),0.)

    def test_unassembled_contact_is_not_misreported_as_separation(self):
        e,d,a=self.contact_fixture(); d._impl.contact__efc_address=d._impl.contact__efc_address.at[0,0].set(-1)
        result=e.measure(d,a,a,jp.full(2,-1))
        self.assertEqual(int(result.contacts[0,2,0]),1)
        self.assertEqual(float(result.foot_force[0,0,0]),0.)

    def test_nonfinite_force_and_wrong_loaded_contact_fail_closed(self):
        for change in ("force","geometry"):
            e,d,a=self.contact_fixture()
            if change=="force": d._impl.efc__force=d._impl.efc__force.at[1,6].set(jp.nan)
            else: d._impl.contact__geom=d._impl.contact__geom.at[2].set(jp.array([4,4]))
            result=e.measure(d,a,a,jp.full(2,-1))
            self.assertTrue(bool(result.bad_contact[1]))
            self.assertFalse(bool(result.bad_contact[0]))

    def command_fixture(self):
        e=object.__new__(GpuClimbingEnv); e.nworld=2; e.task="command"; e.holds=tuple(range(6))
        e.source_holds=jp.arange(4); e.target_holds=jp.array([4,4,5,5]); e.initial_data=None
        e._initial_reference=jp.zeros((2,25)); e.observation_size=1
        e.affordances=jp.array([[True]*6,[True]*6,[False,False,True,True,False,True],[False,False,True,True,False,True]])
        return e,e._empty()._replace(ready_ticks=jp.full(2,300),ticks=jp.full(2,1100))

    def test_high_level_masks_do_not_claim_reachability_and_preserve_forbidden_history(self):
        e,s=self.command_fixture(); s=s._replace(forbidden=s.forbidden.at[0,0,4].set(True))
        next_state,accepted=e.command(s,0,4)
        np.testing.assert_array_equal(accepted,[False,True])
        np.testing.assert_array_equal(next_state.moving,[-1,0])
        np.testing.assert_array_equal(next_state.goals[:,0],[0,4])
        np.testing.assert_array_equal(next_state.forbidden,s.forbidden)
        np.testing.assert_array_equal(next_state.data,s.data)

    def test_unready_or_out_of_range_high_level_requests_do_not_change_goal(self):
        e,s=self.command_fixture(); s=s._replace(ready_ticks=jp.zeros(2,jp.int32))
        for limb,target in ((0,4),(-1,0),(4,0),(1,999)):
            new,accepted=e.command(s,limb,target)
            self.assertFalse(np.any(accepted)); np.testing.assert_array_equal(new.goals,s.goals)

    def test_high_level_wait_and_busy_skill_cannot_preempt_a_transfer(self):
        e,s=self.command_fixture(); s=s._replace(moving=jp.array([2,-1]))
        mask=e.high_level_mask(s)
        self.assertEqual(mask.shape,(2,25))
        self.assertFalse(np.any(mask[0,:24])); self.assertTrue(bool(mask[0,24]))
        next_state,accepted=e.command_discrete(s,jp.array([4,24]))
        np.testing.assert_array_equal(accepted,[False,True])
        np.testing.assert_array_equal(next_state.goals,s.goals)
        with self.assertRaises(ValueError): e.command_discrete(s,.5)


if __name__=="__main__":
    unittest.main()
