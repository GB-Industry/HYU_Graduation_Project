"""Pure report/projection contracts; no dynamics, IK, optimization or GL."""
import json
import math
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
from scripts import analyze_resting_layouts as analysis


class RestingAnalysisTests(unittest.TestCase):
    def original(self):
        design=analysis.layout_design("symmetric")
        joints=design["joints"] | dict(waist_yaw=0.,waist_pitch=.2)
        for side in ("left","right"):
            for name,value in dict(hip_pitch=.45,hip_roll=0.,hip_yaw=0.,knee=.9,ankle_pitch=.45,
                    shoulder_pitch=1.95,elbow=.35,wrist=math.pi/2-2.5).items():
                joints[side+"_"+name]=value
        start=dict(id="C0_start_0",qpos=[0.,-.4818887114,1.099999,1.,0.,0.,0.,*joints.values()])
        bank=dict(starts=[start],physical_parameters=design["design_profile"],authoring=dict(torque_order=list(joints)))
        tree=ET.Element("mujoco");world=ET.SubElement(tree,"worldbody")
        for side,sign in (("left",-1),("right",1)):
            for kind,position,shape,size in (("hand",(sign*.21,-.049,1.895057795),"sphere",(.02,)),
                    ("foot",(sign*.1275,-.375180459,.237934065),"box",(.06,.05,.03))):
                body=ET.SubElement(world,"body",name="contact_"+side+"_"+kind,pos=" ".join(map(str,position)))
                ET.SubElement(body,"geom",name="geom_"+side+"_"+kind,type=shape,size=" ".join(map(str,size)))
        return analysis.historical_design(bank,ET.tostring(tree,encoding="unicode"))

    def test_historical_fk_and_conditional_reach_floor(self):
        old=self.original();points=old["analytic_points"]
        self.assertAlmostEqual(points["shoulders"]["right"][2],1.509067142,places=8)
        self.assertAlmostEqual(points["foot_sites"]["left"][2],.278933065,places=8)
        d=analysis.reach_diagnosis(old,[])
        self.assertAlmostEqual(d["arm_wrist_max_m"],.58)
        self.assertAlmostEqual(d["arm_site_outer_max_m"],.62)
        self.assertAlmostEqual(d["available_fixed_root_xy_lowering_m"],.01292916,places=7)
        self.assertAlmostEqual(d["any_orientation_paired_hand_pelvis_outer_floor_m"],.860557795,places=10)
        self.assertFalse(d["nominal"]["left"]["violates_outer_bound"])

    def test_original_crouch_fails_even_the_generous_outer_bound(self):
        old=self.original()
        failed=[dict(id="C0_start_3",stage="start",parameters=[-.009,-.017,-.019,-.035,.02,.045])]
        d=analysis.reach_diagnosis(old,failed)
        self.assertTrue(all(v["violates_outer_bound"] for v in d["failed_prescribed_crouches"]["C0_start_3"].values()))
        new=analysis.layout_design("symmetric")
        self.assertLess(new["root_position"][2],d["any_orientation_paired_hand_pelvis_outer_floor_m"])

    def test_center_and_contact_surface_separations_are_distinct(self):
        old=self.original();new=analysis.layout_design("symmetric")
        before=analysis.geometry_measures(old)["left"]
        after=analysis.geometry_measures(new)["left"]
        self.assertAlmostEqual(before["hand_foot_center_vertical_separation_m"],1.65712373,places=8)
        self.assertAlmostEqual(before["hand_anchor_to_foot_top_vertical_separation_m"],1.62712373,places=8)
        self.assertAlmostEqual(after["hand_anchor_to_foot_top_vertical_separation_m"],1.209615067,places=8)
        self.assertAlmostEqual(before["foot_back_face_wall_gap_m"],.325180459)
        self.assertAlmostEqual(after["foot_back_face_wall_gap_m"],0.)

    def test_views_are_finite_geometry_only_same_scale_and_no_force_patch_claim(self):
        designs=[self.original(),analysis.layout_design("symmetric"),analysis.layout_design("asymmetric")]
        for view in ("front","side"):
            svg=analysis.comparison_svg(designs,view)
            ET.fromstring(svg)
            self.assertIn("NOT PHYSICAL VALIDATION",svg)
            self.assertIn("SAME METRE SCALE",svg)
            self.assertNotIn("nan",svg.lower())
            self.assertIn("K 82.1 deg",svg)
            self.assertIn("K 51.6 deg",svg)
        foot=analysis.foot_svg(designs);ET.fromstring(foot)
        self.assertIn("NOT A MEASURED PRESSURE PATCH",foot)
        self.assertIn("no loaded-edge claim",foot)
        with self.assertRaises(ValueError):analysis.comparison_svg(designs,"rear")

    def test_proposal_is_not_authority_and_has_finite_nonrefundable_caps(self):
        proposal=json.loads(analysis.PROPOSAL.read_text())
        for flag in (proposal["authorization"],proposal["dispatch_authorized"],proposal["approval"]["approved"]):
            self.assertIs(flag,False)
        self.assertEqual(sum(proposal["budget"]["stage_runtime_s"].values()),1800)
        self.assertEqual(len(proposal["native_cases"]),6)
        self.assertTrue(proposal["budget"]["native"]["starts_nonrefundable"])
        self.assertEqual(proposal["budget"]["gpu"]["training_updates"],0)
        self.assertEqual(proposal["budget"]["maximum_application_processes_including_worker"],2)
        for name,digest in proposal["input_sha256"].items():self.assertEqual(analysis.sha(analysis.ROOT/name),digest)


if __name__=="__main__":unittest.main()
