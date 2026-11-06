"""Algebraic regression for rate-to-stopping-goal cancellation, no integration."""
import unittest
import numpy as np
from boulder_v1.motor_cases import case_fixture
from boulder_v1.motor_skill import motor_knot,direct_motor_knot


class DirectMotorRateTests(unittest.TestCase):
    def test_viable_braking_history_stays_in_exact_ROM_without_stopping_goal_roundtrip(self):
        model,_,_,_,seed,_=case_fixture();q=np.array(seed);v=np.zeros(model.nv)
        joint=model.joint("right_elbow");qi=int(joint.qposadr[0]);vi=int(joint.dofadr[0])
        index=list(model.actuator_trnid[:,0]).index(joint.id);a=np.zeros(26);a[index]=-1.
        q[qi]=.00017199216894680795;v[vi]=-.028285154924772113
        with self.assertRaisesRegex(ValueError,"compiled ROM"):motor_knot(model,q,v,a,dt=.002)
        for _ in range(50):
            knot=direct_motor_knot(model,q,v,a,dt=.002);new=np.array(knot.q_ref);rate=np.array(knot.qd_ref)
            self.assertGreaterEqual(new[qi],model.jnt_range[joint.id,0])
            self.assertLessEqual(abs(rate[vi]-v[vi]),.004+1e-10)
            np.testing.assert_array_equal(new[:7],q[:7]);np.testing.assert_array_equal(rate[:6],0.)
            q,v=new,rate
        self.assertLess(abs(v[vi]),1e-10)


if __name__=="__main__":unittest.main()
