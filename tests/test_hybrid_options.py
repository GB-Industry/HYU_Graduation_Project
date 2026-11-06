"""Scripted fake-owner tests only. No fake trajectory is physical evidence."""
from copy import deepcopy
from types import SimpleNamespace as S
import unittest
import numpy as np
from boulder_v1.hybrid_options import HybridOptionLibrary,NativeHybridSession,GraphState,fingerprint,prepare_current_hybrid
from boulder_v1.native_skill_evidence import SOURCE,ROUTE,CAPABILITIES
from boulder_v1.motor_skill import OBSERVATION_SHAPES
from boulder_v1.schema import Limb


def fixture():
    holds=(*SOURCE,"foot_target","reach_target","right_foot_target","left_reach_target")
    profile={k:1. for k in CAPABILITIES};config=dict(dt=.002,world="synthetic",support_feedback=True,cartesian_feedback=True,
        landing_load=True,event_guidance=False,tempo=1.,source_clearance=0.)
    source=list(SOURCE);options=[]
    for index,(limb,target) in enumerate(ROUTE):
        end=source.copy();end[limb]=target
        options.append(dict(index=index,limb=limb,target=target,source=tuple(source),destination=tuple(end)))
        source=end
    witness=dict(domain="synthetic",capabilities=tuple(profile.values()),config=config,profile=profile,
        model_sha256="a"*64,source_pins={"src/boulder_v1/synthetic.py":"f"*64},options=options,
        hold_positions={h:[i*.1,0.,1.] for i,h in enumerate(holds)})
    library=HybridOptionLibrary([witness]);budget=S(native_guard_installed=True)
    class Guide:
        def __init__(self):
            for k,v in config.items():setattr(self,k,v)
            self.refine_hand=self.refine_tail=False
        def action(self,env):return np.zeros(26)
        def feedforward(self,*a):return {}
    guide=Guide()
    class Env:
        def __init__(self):
            self.model=object();self.manager=object();self.reference=object()
            self.data=S(time=0.);self.profile=S(**profile);self.fixture_inputs={"model_xml_sha256":"a"*64}
            self.spec=S(timestep_s=.002);self.mode="route";self.interrupt_on_move=True
            self.feedforward_provider=guide.feedforward;self.reset_calls=0;self.q_ref=0.;self.qd_ref=.01
        @property
        def contact_intent(self):return {l:self.contacts[i] for i,l in enumerate(Limb)}
        @property
        def goal(self):
            limb,target=ROUTE[min(self._move_index,3)];return tuple(Limb)[limb],target
        def observe(self):
            obs={k:np.zeros(shape,np.float32) for k,shape in OBSERVATION_SHAPES.items()}
            obs["root_orientation_6d"][:]=[1,0,0,0,1,0];obs["capabilities"][:]=list(profile.values());obs["measurement_valid"][:]=1
            for i,h in enumerate(self.contacts):
                obs["contact_frames_relative"][i,:3]=witness["hold_positions"][h]
                obs["end_effector_relative"][i]=witness["hold_positions"][h]
            return obs
        def reset(self):
            self.reset_calls+=1;self.data.time=2.;self.contacts=list(SOURCE);self._move_index=0;self.steps=0;self._done=False
            return self.observe(),dict(source_summary=dict(success=True))
        def step(self,a):
            self.data.time+=.02;self.steps+=1;self.q_ref+=.001;self.qd_ref=.01
            events=[]
            if self.steps%2==0:
                limb,target=ROUTE[self._move_index];self.contacts[limb]=target
                events=[dict(event="MOVE_READY",move_index=self._move_index,target=target)]
                self._move_index+=1;self._done=self._move_index==4
            info=dict(observation_valid=True,cost_measurement_valid=True,physical_failure=False,
                measured_costs=dict(work_absolute_J=.1),events=events)
            return self.observe(),.2,self._done,False,info
    env=Env();session=NativeHybridSession(library,"synthetic",env,guide,budget,runtime_source_fingerprint=fingerprint(witness["source_pins"]))
    return library,session,env,guide,budget


class HybridOptionTests(unittest.TestCase):
    def test_same_live_owner_continues_reference_and_contact_history(self):
        library,session,env,_,_=fixture();session.reset()
        first=library.rule_action(session.snapshot());_,r=session.execute(first)
        self.assertTrue(r["grounded_complete"]);self.assertTrue(r["ppo_admissible"])
        q=env.q_ref;_,r=session.execute(library.rule_action(session.snapshot()))
        self.assertGreater(env.q_ref,q);self.assertEqual(env.qd_ref,.01);self.assertEqual(env.reset_calls,1)
        self.assertAlmostEqual(r["duration_s"],.04)

    def test_busy_continuation_is_not_an_unqualified_boundary_wait(self):
        library,session,env,_,_=fixture();session.reset()
        with self.assertRaises(ValueError):session.execute(library.continue_action)
        _,r=session.execute(library.rule_action(session.snapshot()),max_low_decisions=1)
        self.assertTrue(r["option_timeout"]);self.assertFalse(r["ppo_admissible"])
        self.assertEqual(np.flatnonzero(library.mask(session.snapshot())).tolist(),[library.continue_action])
        _,r=session.execute(library.continue_action)
        self.assertTrue(r["complete"]);self.assertAlmostEqual(r["duration_s"],.04)

    def test_changed_code_recipe_or_replacement_cannot_borrow_qualification(self):
        library,session,env,guide,budget=fixture()
        with self.assertRaises(ValueError):NativeHybridSession(library,"synthetic",env,guide,budget,runtime_source_fingerprint="different")
        candidate=NativeHybridSession(library,"synthetic",env,guide,budget,runtime_source_fingerprint="different",allow_revalidation=True)
        candidate.reset();_,r=candidate.execute(library.rule_action(candidate.snapshot()));self.assertFalse(r["ppo_admissible"])
        library,session,env,guide,_=fixture();session.reset();guide.landing_load=False
        with self.assertRaises(ValueError):session.execute(4)
        library,session,_,_,_=fixture();session.reset()
        _,r=session.execute(library.rule_action(session.snapshot()),low_policy=lambda o:np.zeros(26))
        self.assertFalse(r["ppo_admissible"])

    def test_HL_does_not_observe_next_fixed_route_goal_or_absolute_clock(self):
        library,session,_,_,_=fixture();state=session.reset();a,mask,layout=library.observation(state)
        modified=deepcopy(state.observation);modified["target_relative"][:]=99;modified["goal_limb"][:]=1;modified["clocks"][:]=88
        other=GraphState(state.domain,state.contacts,state.cursor,state.ready,state.busy,state.terminal,state.owner_token,modified)
        b,_,_=library.observation(other);np.testing.assert_array_equal(a,b)
        blank,_,_=library.observation(state,profile_conditioned=False);lo,hi=layout["profile"]
        np.testing.assert_array_equal(blank[lo:hi],0);np.testing.assert_array_equal(blank[:lo],a[:lo]);np.testing.assert_array_equal(blank[hi:],a[hi:])
        self.assertEqual(int(mask.sum()),1)

    def test_chain_is_not_misrepresented_as_meaningful_planning(self):
        library,session,_,_,_=fixture();state=session.reset();self.assertFalse(library.readiness()["meaningful_planning_qualified"])
        option=deepcopy(library.witnesses["synthetic"]["options"][0]);option["target"]="right_foot_target"
        end=list(option["destination"]);end[2]="right_foot_target";option["destination"]=tuple(end)
        library.witnesses["synthetic"]["options"].append(option)
        self.assertEqual(int(library.mask(state).sum()),2);self.assertTrue(library.readiness()["meaningful_planning_qualified"])
        # This extra edge is SYNTHETIC test data, never installed in the catalog.

    def test_no_physical_permission_and_no_sparse_state_reset(self):
        with self.assertRaises(PermissionError):prepare_current_hybrid(None,None,S(native_guard_installed=False))
        library,session,_,_,budget=fixture();budget.native_guard_installed=False
        with self.assertRaises(PermissionError):session.reset()
        budget.native_guard_installed=True;session.reset()
        with self.assertRaises(ValueError):session.reset()

    def test_operational_abort_is_sticky_and_never_a_physical_transition(self):
        library,session,env,_,_=fixture();session.reset()
        def abort(a):raise RuntimeError("synthetic meter abort, not physics")
        env.step=abort
        with self.assertRaises(RuntimeError):session.execute(library.rule_action(session.snapshot()))
        self.assertTrue(session.snapshot().terminal);self.assertFalse(library.mask(session.snapshot()).any())

    def test_no_profile_also_removes_explicit_current_grip_capacity(self):
        library,session,_,_,_=fixture();state=session.reset();state.observation["hand_state"][:,1]=850.
        full,_,layout=library.observation(state);blank,_,_=library.observation(state,profile_conditioned=False)
        lo,hi=layout["hand_state"]
        self.assertEqual(full[lo:hi].reshape(2,4)[0,1],850.)
        self.assertEqual(blank[lo:hi].reshape(2,4)[0,1],0.)

    def test_reference_reset_or_owner_replacement_cannot_cross_a_handoff(self):
        for mutate in (lambda e:setattr(e,"q_ref",0.),lambda e:setattr(e,"qd_ref",0.),lambda e:setattr(e,"reference",object())):
            library,session,env,_,_=fixture();session.reset();session.execute(library.rule_action(session.snapshot()))
            mutate(env)
            with self.assertRaises(ValueError):session.snapshot()
            self.assertTrue(session.terminal)

    def test_out_of_tolerance_handoff_does_not_unlock_next_option(self):
        library,session,env,_,_=fixture();original=env.observe
        def inaccurate():
            obs=original()
            if env._move_index:obs["end_effector_relative"][2,0]+=.02
            return obs
        env.observe=inaccurate;session.reset();_,r=session.execute(library.rule_action(session.snapshot()))
        self.assertFalse(r["grounded_complete"]);self.assertFalse(r["ppo_admissible"])
        self.assertTrue(session.terminal);self.assertFalse(library.mask(session.snapshot()).any())

    def test_fixed_route_owner_rejects_an_alternative_before_any_step(self):
        library,session,env,_,_=fixture();state=session.reset()
        alternative=deepcopy(library.witnesses["synthetic"]["options"][0]);alternative["target"]="right_foot_target"
        library.witnesses["synthetic"]["options"].append(alternative)
        with self.assertRaisesRegex(ValueError,"cannot command"):
            session.execute(library.action(2,"right_foot_target"))
        self.assertEqual(env.steps,0)

    def test_final_MOVE_READY_waits_for_actual_route_terminal_criterion(self):
        library,session,env,_,_=fixture();session.reset();original=env.step
        def delayed(action):
            if env._move_index==4:
                env.data.time+=.02;env._done=True
                return env.observe(),0.,True,False,dict(observation_valid=True,cost_measurement_valid=True,physical_failure=False,
                    measured_costs=dict(work_absolute_J=0.),events=[])
            obs,r,done,t,info=original(action)
            if env._move_index==4:env._done=False;done=False
            return obs,r,done,t,info
        env.step=delayed
        for _ in range(3):session.execute(library.rule_action(session.snapshot()))
        _,r=session.execute(library.rule_action(session.snapshot()),max_low_decisions=2)
        self.assertTrue(r["option_timeout"]);self.assertFalse(r["ppo_admissible"])
        _,r=session.execute(library.continue_action)
        self.assertTrue(r["grounded_complete"]);self.assertTrue(r["terminal"]);self.assertAlmostEqual(r["duration_s"],.06)

    def test_preintegration_failure_has_no_positive_duration_PPO_receipt(self):
        library,session,env,_,_=fixture();session.reset()
        def fail(action):
            env._done=True
            return env.observe(),-5.,True,False,dict(observation_valid=True,cost_measurement_valid=True,physical_failure=True,
                measured_costs=dict(work_absolute_J=0.),events=[])
        env.step=fail;_,r=session.execute(library.rule_action(session.snapshot()))
        self.assertEqual(r["duration_s"],0.);self.assertFalse(r["ppo_admissible"])

    def test_nonfinite_or_discontinuous_clock_never_issues_a_PPO_receipt(self):
        for bad_time in (float("inf"),float("nan"),99.):
            library,session,env,_,_=fixture();session.reset();original=env.step
            def bad(action):
                result=original(action);env.data.time=bad_time;return result
            env.step=bad
            with self.assertRaises(RuntimeError):session.execute(library.rule_action(session.snapshot()))
            self.assertTrue(session.terminal)


if __name__=="__main__":unittest.main()
