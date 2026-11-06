"""Nonphysical target/intent/label contracts; never a skill qualification."""
from types import SimpleNamespace as S
import unittest
import numpy as np
from boulder_v1.target_control import FootTarget,foot_waypoints,integrate_support_intent,PolicySupportController,partial_imitation_mse,prepare_target_control,pack_target_observation,TargetControlEpisode
from boulder_v1.schema import Limb


def terminal():
    return dict(measurement_valid=True,limits_valid=True,other_supports_valid=True,friction_valid=True,
        history_preserved=True,both_epoch_loading_attested=True,source_separated=True,operational_abort=False,
        physical_failure=False,target_hold="foot_target",foot_attachments=0,acquisition_s=.1,loading_s=2.,readiness_s=.5,
        target_error_m=.0013,slip_m_s=.001,applied_normal_N=100.,endpoint_normal_N=105.)


class TargetControlTests(unittest.TestCase):
    def test_grounded_positive_and_clearance_wrong_target_negatives(self):
        goal=FootTarget("left_foot","foot_target")
        self.assertTrue(goal.assess(terminal())["qualified"])
        for changes in (dict(target_hold="left_foot"),dict(target_error_m=.172),dict(loading_s=.2),
                dict(readiness_s=0.),dict(both_epoch_loading_attested=False),dict(endpoint_normal_N=5.),
                dict(foot_attachments=1),dict(operational_abort=True),dict(physical_failure=True)):
            self.assertFalse(goal.assess(terminal()|changes)["qualified"],changes)
        with self.assertRaises(ValueError):FootTarget("source","source")

    def test_zero_intent_does_not_unload_as_a_function_of_age(self):
        fraction=1.
        for _ in range(2000):fraction=integrate_support_intent(fraction,0.,.002)
        self.assertEqual(fraction,1.)
        self.assertEqual(integrate_support_intent(.5,-1.,.5),0.)
        self.assertEqual(integrate_support_intent(0.,0.,.02),0.)

    def test_transit_clears_a_destination_higher_than_source_lift(self):
        source=np.array([0.,0.,.35]);target=np.array([-.12,0.,.432])
        lift,cross,land=foot_waypoints(source,target)
        self.assertAlmostEqual(lift[2],.482);self.assertAlmostEqual(cross[2],.482)
        self.assertLess(.35+.05,target[2])  # Concrete v3 source-only-height bug.
        np.testing.assert_allclose(land,target-[0,0,.0003])

    def test_partial_BC_does_not_invent_support_intent_labels(self):
        labels=np.zeros((3,26));prediction=labels.copy();prediction[:,-1]=100.
        mask=np.ones((3,26));mask[:,-1]=0.
        self.assertEqual(partial_imitation_mse(prediction,labels,mask),0.)
        prediction[:,0]=1.
        self.assertAlmostEqual(partial_imitation_mse(prediction,labels,mask),1/25)

    def fixture(self):
        contacts={l:l.value.lower() for l in Limb}
        feet={l:S(contacts=[S(point=np.zeros(3),admissible=True,region_id=contacts[l])],supporting=True) for l in (Limb.LEFT_FOOT,Limb.RIGHT_FOOT)}
        manager=S(contact_configuration=lambda:{l:h for l,h in contacts.items() if l.is_hand},
            foot_sensor=S(measure=lambda *a,**k:feet),_capacity_kwargs=lambda c:{})
        env=S(model=object(),data=S(time=0.),manager=manager,reference=object(),profile=object(),scene=object(),
            goal=(Limb.LEFT_FOOT,"foot_target"),contact_intent=contacts,_sources=contacts,_separated=False,
            _valid_foot=lambda f,h:f.supporting)
        calls=[]
        def estimate(model,scene,profile,qpos,required,**kwargs):
            calls.append((dict(required),kwargs));return {"torques_Nm":{"left_knee":10. if len(required)==4 else 2.}}
        return env,feet,estimate,calls

    def test_support_controller_uses_real_points_and_existing_motor_estimator(self):
        env,feet,estimate,calls=self.fixture();c=PolicySupportController(initial_time_s=0.,estimate=estimate)
        endpoint=S(qpos=np.zeros(32))
        self.assertEqual(c(env,endpoint),{"left_knee":10.})
        c.set_request(-1.,0.)
        for i in range(1,251):env.data.time=i*.002;c(env,endpoint)
        self.assertAlmostEqual(c.fraction,.5)
        self.assertAlmostEqual(c(env,endpoint)["left_knee"],6.)
        c.set_request(0.,env.data.time)
        env.data.time+=.02;c(env,endpoint);self.assertAlmostEqual(c.fraction,.5)
        feet[Limb.LEFT_FOOT].contacts=[]
        self.assertEqual(c(env,endpoint),{"left_knee":2.})
        self.assertTrue(all(k["allocation_mode"]=="constrained" for _,k in calls))
        self.assertTrue(all(not any("root" in n for n in c(env,endpoint)) for _ in range(1)))

    def test_no_new_execution_authority_and_no_reset_history_reuse(self):
        with self.assertRaises(PermissionError):prepare_target_control(None,None,S(native_guard_installed=False))
        env,_,estimate,_=self.fixture();c=PolicySupportController(initial_time_s=0.,estimate=estimate);c(env,S(qpos=np.zeros(32)))
        env.reference=object()
        with self.assertRaises(ValueError):c(env,S(qpos=np.zeros(32)))

    def test_candidate_observation_layout_has_explicit_intent_availability_not_absolute_time(self):
        from boulder_v1.motor_skill import OBSERVATION_SHAPES
        values={k:np.zeros(s,np.float32) for k,s in OBSERVATION_SHAPES.items() if k!="clocks"}
        values["support_intent_state"]=np.array([1.,0.,1.],np.float32)
        flat,layout=pack_target_observation(values)
        self.assertNotIn("clocks",layout);self.assertEqual(len(flat),362)
        np.testing.assert_array_equal(flat[layout["support_intent_state"][0]:],[1.,0.,1.])
        values["support_intent_state"]=np.zeros(3,np.float32)
        missing,_=pack_target_observation(values)
        self.assertEqual(missing[-1],0.)

    def test_preintegration_failure_is_not_a_zero_duration_learning_transition(self):
        env=S(data=S(time=0.),step=lambda a:({},0.,True,False,dict(observation_valid=True,cost_measurement_valid=True,elapsed_s=0.)))
        candidate=TargetControlEpisode(env,None,S(native_guard_installed=True),FootTarget("left_foot","foot_target"))
        candidate.control=PolicySupportController(initial_time_s=0.);candidate.done=False
        with self.assertRaises(RuntimeError):candidate.step(np.zeros(26))
        self.assertTrue(candidate.done)


if __name__=="__main__":unittest.main()
