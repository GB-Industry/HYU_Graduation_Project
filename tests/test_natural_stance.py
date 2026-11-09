"""Guarded construction/kinematic checks; no physical force solve or integration."""
import unittest
import numpy as np
import mujoco
from boulder_v1.natural_stance import make_fixture,FIXTURES
from boulder_v1.contact_geometry import canonical_geometry
from boulder_v1.static_control import estimate_static_feedforward


class NaturalStanceTests(unittest.TestCase):
    def test_shared_models_are_fixed_and_seed_matches_real_support_planes(self):
        for fixture in FIXTURES:
            model,data,scene,profile,seed,metadata=make_fixture(fixture)
            self.assertEqual((model.nq,model.nv,model.nu,model.neq),(32,31,25,4))
            self.assertEqual(data.time,0.)
            self.assertFalse(data.eq_active.any())
            qi=model.jnt_qposadr[model.actuator_trnid[:,0]]
            ranges=model.jnt_range[model.actuator_trnid[:,0]]
            self.assertTrue(np.all(seed[qi]>=ranges[:,0]))
            self.assertTrue(np.all(seed[qi]<=ranges[:,1]))
            data.qpos[:]=seed;mujoco.mj_kinematics(model,data)
            for side in ("left","right"):
                foot=canonical_geometry(scene.region(side+"_foot"))
                np.testing.assert_allclose(data.geom(side+"_foot_geom").xmat.reshape(3,3),foot.foot_frame.rotation,atol=1e-12)
                target=np.asarray(foot.foot_frame.position)+np.asarray(foot.foot_frame.rotation)@np.array([0.,.01,0.])
                np.testing.assert_allclose(data.site(side+"_foot_site").xpos,target+[0,0,-1e-6],atol=1e-12)
            self.assertEqual(metadata["source_compression_m"],1e-6)
            self.assertFalse(metadata["physical_validated"])

    def test_historical_fixture_is_not_silently_selected(self):
        with self.assertRaises(ValueError):make_fixture("high_reach")

    def test_invalid_support_priors_are_rejected_before_any_native_work(self):
        for fraction in (True,0.,1.,-.1,float("nan"),float("inf"),"0.9"):
            with self.assertRaises(ValueError):
                estimate_static_feedforward(None,None,None,None,nominal_feet_fraction=fraction)


if __name__=="__main__":unittest.main()
