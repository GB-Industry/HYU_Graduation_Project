"""Shared-account and geometry admission tests; no physics integration or GPU."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.local_learning import Supervisor,AUTH
from scripts import gpu_budget as gpu


class LocalGrantTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir="/tmp/opencode");self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.auth=self.root/"auth.json"
        sentinel=self.root/"old";sentinel.write_text("immutable synthetic evidence")
        self.rules=json.loads(AUTH.read_text())|dict(unit_test_only=True,
            old_account_sha256={str(sentinel):gpu.base.sha(sentinel)})
        self.auth.write_text(json.dumps(self.rules));self.s=Supervisor(self.root/"runs",self.auth)

    def test_all_eight_native_attempts_spend_slots_even_if_cancelled(self):
        for _ in range(8):self.s.cancel(self.s.reserve(dict(mode="native"),8)["id"])
        with self.assertRaisesRegex(RuntimeError,"episode slots"):self.s.reserve(dict(mode="native"),8)
        self.assertEqual(self.s.status()["episode_slots_spent"],8)
        # GPU learning still available; Native slot cap is not a GPU run cap.
        self.s.cancel(self.s.reserve(dict(mode="train"),8)["id"])

    def test_native_authorization_and_runtime_are_explicit(self):
        with self.assertRaisesRegex(ValueError,"15 minutes"):self.s.reserve(dict(mode="native"),901)
        self.auth.write_text(json.dumps(self.rules|dict(native_authorized=False)))
        with self.assertRaises(ValueError):Supervisor(self.root/"other",self.auth)

    def test_persistent_halt_blocks_reserved_launch(self):
        a=self.s.reserve(dict(mode="train"),8);self.s.close(a["id"],"failed",verified_end=True)
        b=self.s.reserve(dict(mode="train"),8)
        self.s.record_resource_failure(a["id"],MemoryError("synthetic late stop"))
        with self.assertRaisesRegex(RuntimeError,"halted"):
            self.s.execute(b,["must-not-launch"])
        self.s.cancel(b["id"])


class SoleAdmissionTests(unittest.TestCase):
    def fixture(self,x=0.,roll=0.):
        import mujoco
        import numpy as np
        from boulder_v1.schema import ContactRegion,Affordance,SourceType
        from boulder_v1.contact_geometry import canonical_geometry
        z=.036*np.cos(roll)+.04*abs(np.sin(roll))
        xml=f'''<mujoco><worldbody><geom name="geom_test" type="box" size=".06 .15 .03" pos="0 0 -.03"/>
        <body pos="{x} 0 {z}"><freejoint/><geom name="left_foot_geom" type="box" size=".04 .095 .018" pos="0 .035 -.018"/>
        <site name="left_foot_site" pos="0 .09 -.025"/></body></worldbody></mujoco>'''
        m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
        mujoco.mju_axisAngle2Quat(d.qpos[3:7],np.array([0.,1.,0.]),roll);mujoco.mj_forward(m,d)
        region=ContactRegion(id="test",source_type=SourceType.HOLD,position=(0.,0.,-.03),normal=(0.,-1.,0.),
            radius=.06,friction=.9,grip_quality=1.,affordances=(Affordance.STEP,),half_size=(.06,.15,.03))
        return m,d,region,canonical_geometry(region)

    def test_real_partial_sole_overlap_does_not_require_forefoot_site_inside(self):
        from boulder_v1.static_state import _foot_residual
        from boulder_v1.schema import Limb
        for x in (-.08,.08):
            m,d,r,g=self.fixture(x=x);e=_foot_residual(m,d,Limb.LEFT_FOOT,r,g)
            self.assertGreater(e.overlap_area,0);self.assertGreater(abs(e.tangential_offset[0]),.06)

    def test_tilted_real_edge_touch_admitted_but_no_overlap_rejected(self):
        import numpy as np
        from boulder_v1.static_state import _foot_residual
        from boulder_v1.schema import Limb
        m,d,r,g=self.fixture(roll=np.radians(5));e=_foot_residual(m,d,Limb.LEFT_FOOT,r,g)
        self.assertGreater(e.site_normal_residual,.001)
        self.assertGreater(e.support_point_world[0],.03)  # Actual low edge, not projected footprint center.
        m,d,r,g=self.fixture(x=.2)
        with self.assertRaises(ValueError):_foot_residual(m,d,Limb.LEFT_FOOT,r,g)


if __name__=="__main__":unittest.main()
