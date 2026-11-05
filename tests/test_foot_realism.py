"""Synthetic geometry/accounting checks, not dynamic biomechanics evidence."""
import unittest
import numpy as np
from boulder_v1.foot_realism import shoe_orientation,contact_style,signed_load_sharing,normalized_effort,foot_only_support_margin,shoe_plane_clearance


class FootRealismTests(unittest.TestCase):
    def test_yaw_changes_without_sole_tilt(self):
        a=np.radians(35);r=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
        yaw,tilt,valid=shoe_orientation(r)
        self.assertAlmostEqual(yaw,35.);self.assertAlmostEqual(tilt,0.);self.assertTrue(valid)

    def test_degenerate_yaw_is_explicitly_unavailable(self):
        r=np.array([[1.,0,0],[0,0,-1.],[0,1.,0]])
        yaw,tilt,valid=shoe_orientation(r)
        self.assertFalse(valid);self.assertEqual(yaw,0.);self.assertAlmostEqual(tilt,90.)

    def test_balanced_box_corners_are_not_deliberate_edging(self):
        points=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1]],float)
        style=contact_style(points,np.ones(4)*25,np.zeros(3),np.eye(3),np.ones(3))
        np.testing.assert_allclose(style["cop_normalized"],[0,0,-1])
        self.assertEqual(style["medial_fraction"],.5);self.assertEqual(style["lateral_fraction"],.5)
        self.assertFalse(style["dominant_medial"]);self.assertFalse(style["dominant_lateral"])

    def test_same_local_side_is_medial_on_left_and_lateral_on_right(self):
        points=np.array([[1.,-.2,-1.],[1.,.8,-1.]])
        left=contact_style(points,[40,60],np.zeros(3),np.eye(3),np.ones(3),left=True)
        right=contact_style(points,[40,60],np.zeros(3),np.eye(3),np.ones(3),left=False)
        self.assertTrue(left["dominant_medial"]);self.assertTrue(right["dominant_lateral"])

    def test_sidewall_and_ineligible_contacts_do_not_become_sole_edges(self):
        style=contact_style([[1.,0.,0.],[1.,0.,-1.]],[100,100],np.zeros(3),np.eye(3),np.ones(3),eligible=[True,False])
        self.assertFalse(style["measurement_available"]);self.assertFalse(style["dominant_medial"])

    def test_world_to_shoe_transform_preserves_region_under_rotation(self):
        r=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        center=np.array([3.,2.,1.]);local=np.array([[.04,.03,-.018]])
        world=local@r.T+center
        style=contact_style(world,[50],center,r,[.04,.095,.018])
        np.testing.assert_allclose(style["local_points_m"],local)
        self.assertTrue(style["dominant_medial"])

    def test_signed_support_cannot_substitute_hand_norm_or_assume_equilibrium(self):
        result=signed_load_sharing([[0.,0.,900.]],[[0.,300.,-100.]],800.)
        self.assertEqual(result["feet_weight_fraction"],1.125)
        self.assertEqual(result["hands_weight_fraction"],-.125)
        self.assertAlmostEqual(result["net_hand_external_force_norm_sum_N"],np.sqrt(100000))

    def test_static_torque_effort_is_nonzero_even_without_mechanical_work(self):
        self.assertEqual(normalized_effort([5.,0.],[10.,10.]),.25)

    def test_foot_hull_margin_is_not_centroid_distance(self):
        square=[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]
        self.assertAlmostEqual(foot_only_support_margin(square,[0,.8,2]),.2)
        self.assertAlmostEqual(foot_only_support_margin(square,[0,1.2,2]),-.2)
        self.assertIsNone(foot_only_support_margin(np.empty((0,3)),[0,0,0]))

    def test_finite_hold_horizontal_escape_is_not_vertical_liftoff(self):
        height=shoe_plane_clearance([1.,0.,.019],np.eye(3),[.04,.095,.018],[0,0,0],[0,0,1])
        self.assertAlmostEqual(height,.001)
        self.assertLess(height,.02)

    def test_whole_shoe_clearance_accounts_for_tilt_not_yaw(self):
        yaw=np.array([[0.,-1,0],[1.,0,0],[0,0,1.]])
        tilt=np.array([[0.,0,1.],[0,1.,0],[-1.,0,0]])
        self.assertAlmostEqual(shoe_plane_clearance([0,0,.038],yaw,[.04,.095,.018],[0,0,0],[0,0,1]),.02)
        self.assertAlmostEqual(shoe_plane_clearance([0,0,.038],tilt,[.04,.095,.018],[0,0,0],[0,0,1]),-.002)


if __name__=="__main__":unittest.main()
