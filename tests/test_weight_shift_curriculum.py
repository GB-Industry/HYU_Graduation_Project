"""Synthetic contract tests; no engines, optimizers, training or physical evidence."""
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
import unittest

PATH=Path(__file__).resolve().parents[1]/"src/boulder_v1/weight_shift_curriculum.py"
SPEC=importlib.util.spec_from_file_location("weight_shift_contract_under_test",PATH)
stage=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(stage)


class WeightShiftCurriculumTests(unittest.TestCase):
    def scene(self):
        regions=[]
        for side,sign in (("left",-1),("right",1)):
            angle=math.pi/12
            for kind,x,y,z,size in (("hand",.21,-.02,1.4775491327752097,None),
                    ("foot",.1275,-(.075*math.cos(angle)+.03*math.sin(angle)),.2679340653885804-.03*math.cos(angle),[.06,.075,.03])):
                regions.append(dict(id=side+"_"+kind,source_type="HOLD",position=[sign*x,y,z],
                    normal=[0.,-1.,0.] if kind=="hand" else [0.,-math.cos(math.pi/12),-math.sin(math.pi/12)],
                    half_size=size,radius=.02 if kind=="hand" else .06,friction=.9,grip_quality=1.,
                    affordances=["GRASP"] if kind=="hand" else ["STEP"]))
        return dict(scale=1.,coordinate_system="world metres",walls=[dict(id="wall",center=[0,.05,1.5],size=[1.15,.05,1.5],normal=[0,-1,0],friction=.9)],
            contact_regions=regions,start_configuration={limb:limb.lower() for limb in stage.LIMBS},goal_regions=[],metadata={})

    def candidates(self):
        return [stage.layout_candidate(self.scene(),r["id"]) for r in stage.contract()["candidate_regions"]]

    def trial(self,layout,foot=None,backend="mjx-warp",**changes):
        return dict(receipt_id=f"synthetic-{backend}-{foot}",episode_id="episode0",geometry_id=layout["geometry_id"],model_sha256="a"*64,profile_sha256="b"*64,
            backend=backend,task="four_point_hold" if foot is None else "unload",target_foot=foot,
            complete=True,duration_s=6.,expected_duration_s=6.,integrated_intervals=3000,native_dt_s=.002,
            both_epochs_measured=True,valid_support_fraction=1.,stable_fraction=.99,final_ready_s=1.,
            slip_max_m_s=.001,stance_normal_min_N=100.,normal_alignment_min=.99,friction_utilization_max=.5,
            root_linear_speed_max_m_s=.01,root_angular_speed_max_rad_s=.01,hinge_speed_max_rad_s=.1,
            reference_speed_max_rad_s=.2,reference_acceleration_max_rad_s2=1.,
            physical_failures=0,operational_aborts=0,ROM_violations=0,torque_violations=0,hand_capacity_violations=0,
            unintended_contacts=0,foot_equalities=0,root_force_max_abs_N=0.,readiness_contract="weight_shift_three_support_v1",
            unload_window=dict(duration_s=.7,gap_min_m=.001,normal_force_max_N=.1,resultant_force_max_N=.2,
                assembled_contacts_max=0,other_three_valid_fraction=1.,ready_s=.7,both_epochs_measured=True),
            upper_effort_integral_s=.1,absolute_arm_RMS_Nm=10.,total_effort_integral_s=1.,
            leg_effort_integral_s=.8,waist_effort_integral_s=.1,work_J=5.,
            jerk_integral_rad2_s5=1.,contact_forces_world_N=[[0.,0.,100.]]*4)|changes

    def qualified(self,item):
        item=deepcopy(item);item["geometric_checks"]={k:True for k in stage.GEOMETRIC_CHECKS}
        item.update(model_sha256="a"*64,profile_sha256="b"*64)
        return item

    def test_requirements_never_grant_execution_or_reopen_an_account(self):
        rules=stage.contract()
        self.assertEqual(rules["status"],"mandatory_requirements_not_execution_authority")
        for key in ("execution_authorized","create_separate_campaign","reuse_closed_accounts"):
            self.assertIs(rules[key],False)
        self.assertFalse(rules["foundation"]["stage2_left_right_unloading_qualified"])

    def test_family_changes_real_geometry_without_changing_the_anchor_or_physics(self):
        base=self.scene();before=deepcopy(base);items=self.candidates()
        self.assertEqual(len({x["geometry_id"] for x in items}),4)
        self.assertEqual(items[0]["geometry_id"],stage.geometry_id(base))
        self.assertEqual(items[0]["geometry_id"],stage.contract()["foundation"]["geometry_id"])
        self.assertEqual(base,before)
        for item in items:
            self.assertFalse(item["physical_qualified"])
            self.assertFalse(any(item["geometric_checks"].values()))
            for a,b in zip(base["contact_regions"],item["scene"]["contact_regions"]):
                for key in ("normal","half_size","friction","affordances","grip_quality"):self.assertEqual(a[key],b[key])
        stage.assert_layout_split(items)

    def test_anchor_requires_the_exact_qualified_geometry(self):
        scene=self.scene();scene["contact_regions"][0]["position"][0]+=.001
        with self.assertRaisesRegex(ValueError,"exact qualified"):
            stage.layout_candidate(scene,"anchor15")

    def test_postures_profiles_names_and_metadata_cannot_fake_new_layout_identity(self):
        scene=self.scene();renamed=deepcopy(scene);renamed["metadata"]={"pose":"heldout","profile":"shorter"}
        renamed["walls"][0]["id"]="another-name"
        renamed["walls"][0]["friction"]=.8
        for row in renamed["contact_regions"]:
            old=row["id"];row["id"]="renamed_"+old
            row["friction"]=.8
            for limb,name in renamed["start_configuration"].items():
                if name==old:renamed["start_configuration"][limb]=row["id"]
        self.assertEqual(stage.geometry_id(scene),stage.geometry_id(renamed))
        renamed["scale"]=1
        renamed["walls"][0]["normal"]=[0.,-1.,0.]
        self.assertEqual(stage.geometry_id(scene),stage.geometry_id(renamed))
        items=self.candidates();items[-1]["scene"]=deepcopy(items[0]["scene"]);items[-1]["geometry_id"]=items[0]["geometry_id"]
        with self.assertRaisesRegex(ValueError,"leaked"):stage.assert_layout_split(items)

    def test_randomization_is_bounded_reproducible_and_not_qualified_by_parent(self):
        seed=stage.layout_candidate(self.scene(),"wide_stagger15")
        a=stage.layout_candidate(self.scene(),"wide_stagger15",seed=42)
        self.assertEqual(a,stage.layout_candidate(self.scene(),"wide_stagger15",seed=42))
        self.assertNotEqual(a["geometry_id"],seed["geometry_id"])
        self.assertEqual(a["parent_geometry_id"],seed["geometry_id"])
        self.assertTrue(stage.qualification_errors(a,[],verified_receipts=(),required_backends=("mjx-warp",)))
        stage.assert_layout_split([seed,a])
        a["parameters"][0]+=1.
        with self.assertRaises(ValueError):stage.assert_layout_split([a])

    def test_region_seed_and_parent_must_describe_the_actual_geometry(self):
        item=stage.layout_candidate(self.scene(),"wide_stagger15",seed=42)
        fake=deepcopy(item);fake["randomization_seed"]=None
        with self.assertRaisesRegex(ValueError,"declared seed"):stage.assert_layout_split([fake])
        fake=deepcopy(item);fake["parent_geometry_id"]="a"*64
        with self.assertRaisesRegex(ValueError,"parent"):stage.assert_layout_split([fake])
        fake=deepcopy(item);fake["scene"]["contact_regions"][0]["position"][0]+=.001
        fake["geometry_id"]=stage.geometry_id(fake["scene"])
        with self.assertRaisesRegex(ValueError,"parameter region"):stage.assert_layout_split([fake])

    def test_randomized_regions_round_trip_to_the_frozen_anchor(self):
        for region in stage.contract()["candidate_regions"]:
            for seed in range(20):
                with self.subTest(region=region["id"],seed=seed):
                    item=stage.layout_candidate(self.scene(),region["id"],seed=seed)
                    stage.assert_layout_split([item])

    def test_ik_flags_or_one_sided_success_never_qualify_a_layout(self):
        item=self.qualified(self.candidates()[0])
        trials=[self.trial(item),self.trial(item,"LEFT_FOOT")]
        receipts={t["receipt_id"] for t in trials}
        self.assertIn("missing sealed integrated mjx-warp/unload/RIGHT_FOOT",stage.qualification_errors(item,trials,verified_receipts=receipts,required_backends=("mjx-warp",)))
        trials.append(self.trial(item,"RIGHT_FOOT"));receipts={t["receipt_id"] for t in trials}
        self.assertEqual(stage.qualification_errors(item,trials,verified_receipts=receipts,required_backends=("mjx-warp",)),[])
        self.assertTrue(stage.qualification_errors(item,trials,verified_receipts=(),required_backends=("mjx-warp",)))
        bad=self.qualified(item);bad["profile_sha256"]="c"*64
        self.assertTrue(stage.qualification_errors(bad,trials,verified_receipts=receipts,required_backends=("mjx-warp",)))
        self.assertTrue(stage.qualification_errors(item,trials,verified_receipts=receipts,required_backends=("native","mjx-warp")))
        exhausted=iter(("mjx-warp",));next(exhausted)
        for backends in ((),iter(()),exhausted):
            with self.assertRaisesRegex(ValueError,"backend coverage"):
                stage.qualification_errors(item,[],verified_receipts=receipts,required_backends=backends)
        self.assertEqual(stage.qualification_errors(item,trials,verified_receipts=receipts,required_backends=iter(("mjx-warp",))),[])
        self.assertTrue(stage.qualification_errors(item,[],verified_receipts=receipts,required_backends=iter(("mjx-warp",))))

    def test_actual_support_and_unload_gates_fail_closed(self):
        layout=self.candidates()[0];good=self.trial(layout,"LEFT_FOOT")
        self.assertEqual(stage.physical_trial_errors(good),[])
        changes=(dict(complete=False),dict(integrated_intervals=1),dict(duration_s=1.),dict(both_epochs_measured=False),
            dict(root_force_max_abs_N=1.),dict(foot_equalities=1),dict(torque_violations=1),dict(hand_capacity_violations=1),
            dict(valid_support_fraction=1.1),dict(slip_max_m_s=.02),dict(normal_alignment_min=.8),
            dict(friction_utilization_max=1.1),dict(reference_acceleration_max_rad_s2=3.),
            dict(final_ready_s=7.),dict(normal_alignment_min=1.1),dict(native_dt_s=float("nan")),dict(ROM_violations=False),dict(unload_window=None))
        for change in changes:self.assertTrue(stage.physical_trial_errors(good|change),change)
        for change in (dict(gap_min_m=0.),dict(normal_force_max_N=2.),dict(resultant_force_max_N=2.),
                dict(assembled_contacts_max=1),dict(ready_s=.1),dict(duration_s=.1),dict(both_epochs_measured=False),
                dict(normal_force_max_N=-1.),dict(resultant_force_max_N=-1.),dict(other_three_valid_fraction=1.1),
                dict(ready_s=.8),dict(duration_s=7.),dict(gap_min_m=float("nan"))):
            self.assertTrue(stage.physical_trial_errors(good|dict(unload_window=good["unload_window"]|change)))

    def test_fixed_posture_interface_is_not_lateral_authority(self):
        item=self.candidates()[0]
        descriptor=dict(id="stage2_test",coordinates=["lateral_pelvis_goal","target_support_intent_rate","target_foot_clearance"],
            writes_physical_root_pose=False,applies_root_wrench=False,attaches_feet=False,injects_planned_reactions=False)
        trials=[self.trial(item,foot,controller_abi="stage2_test",authority_direction=direction,
            measured_lateral_displacement_m=direction*.01) for foot,direction in zip(stage.FEET,(-1,1))]
        receipts={x["receipt_id"] for x in trials}
        self.assertEqual(stage.action_authority_errors(descriptor,trials,verified_receipts=receipts),[])
        self.assertTrue(stage.action_authority_errors(descriptor|dict(coordinates=["height","elbow"]),trials,verified_receipts=receipts))
        self.assertTrue(stage.action_authority_errors(descriptor,trials[:1],verified_receipts=receipts))
        holds=[t|dict(task="four_point_hold") for t in trials]
        self.assertTrue(stage.action_authority_errors(descriptor,holds,verified_receipts=receipts))
        same_foot=[t|dict(target_foot="LEFT_FOOT") for t in trials]
        self.assertTrue(stage.action_authority_errors(descriptor,same_foot,verified_receipts=receipts))
        unbound=[t|dict(controller_abi=None) for t in trials]
        self.assertTrue(stage.action_authority_errors(descriptor|dict(id=None),unbound,verified_receipts=receipts))

    def test_curriculum_requires_both_sides_and_two_real_training_layouts(self):
        items=self.candidates();qualified={x["geometry_id"] for x in items}
        self.assertEqual([x["region_id"] for x in stage.training_layouts(items,qualified,stage="anchor")],["anchor15"])
        with self.assertRaises(ValueError):stage.training_layouts(items,qualified,stage="layout_family")
        competence={f:dict(episodes=10,valid_unload_rate=.8) for f in stage.FEET}
        family=stage.training_layouts(items,qualified,stage="layout_family",competence=competence)
        self.assertEqual(len(family),2);self.assertTrue(all(x["partition"]=="train" for x in family))
        with self.assertRaises(ValueError):stage.training_layouts(items,{items[0]["geometry_id"]},stage="layout_family",competence=competence)
        child=stage.layout_candidate(self.scene(),"wide_stagger15",seed=2)
        self.assertNotIn(child,stage.training_layouts([*items,child],qualified,stage="qualified_randomization",competence=competence))
        self.assertIn(child,stage.training_layouts([*items,child],qualified|{child["geometry_id"]},stage="qualified_randomization",competence=competence))

    def test_curriculum_rejects_nonfinite_or_invalid_competence(self):
        items=self.candidates();qualified={x["geometry_id"] for x in items}
        good={f:dict(episodes=10,valid_unload_rate=.8) for f in stage.FEET}
        changes=(dict(episodes=float("nan")),dict(episodes=float("inf")),dict(episodes=10.),
            dict(valid_unload_rate=float("nan")),dict(valid_unload_rate=float("inf")),dict(valid_unload_rate=1.1),dict(valid_unload_rate=-.1))
        for foot in stage.FEET:
            for change in changes:
                competence=deepcopy(good);competence[foot].update(change)
                with self.subTest(foot=foot,change=change),self.assertRaises(ValueError):
                    stage.training_layouts(items,qualified,stage="layout_family",competence=competence)

    def test_partial_competence_does_not_qualify_full_unloading(self):
        items=self.candidates();qualified={x["geometry_id"] for x in items}
        competence={f:dict(episodes=10,valid_redistribution_rate=.8) for f in stage.FEET}
        family=stage.training_layouts(items,qualified,stage="layout_family",competence=competence,task="redistribution")
        self.assertEqual(len(family),2)
        with self.assertRaises(ValueError):stage.training_layouts(items,qualified,stage="layout_family",competence=competence)

    def test_observation_changes_with_geometry_and_target_foot_not_layout_label(self):
        item=self.candidates()[0];state={l:dict(present=True,valid=True,force_world=[0.,0.,100.],slip_m_s=.001) for l in stage.LIMBS}
        identity=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]];goal=[0.,.001,.5,-.02]
        a=stage.relative_geometry_goal(item["scene"],[0.,-.6,.8],identity,state,"LEFT_FOOT",goal)
        b=stage.relative_geometry_goal(item["scene"],[0.,-.6,.8],identity,state,"RIGHT_FOOT",goal)
        self.assertEqual(len(a),86);self.assertEqual(a[:80],b[:80]);self.assertEqual(a[80:82],[1.,0.]);self.assertEqual(b[80:82],[0.,1.])
        other=stage.relative_geometry_goal(self.candidates()[1]["scene"],[0.,-.6,.8],identity,state,"LEFT_FOOT",goal)
        self.assertNotEqual(a[:56],other[:56])
        with self.assertRaises(ValueError):stage.relative_geometry_goal(item["scene"],[0.,0.,0.],[[-1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],state,"LEFT_FOOT",goal)

    def test_fixed_layout_posture_holdout_is_not_unseen_layout_generalization(self):
        train=self.candidates()[0];test=self.candidates()[-1]
        episodes=[self.trial(train,f) for f in stage.FEET]
        report=stage.summarize_evaluations(episodes,{train["geometry_id"]},{test["geometry_id"]})
        self.assertEqual(report["claim"],"fixed_layout_only")
        self.assertFalse(report["layout_generalization_objective_met"])
        with self.assertRaises(ValueError):stage.summarize_evaluations(episodes,{train["geometry_id"]},{train["geometry_id"]})

    def test_generalization_needs_frozen_sealed_per_layout_per_side_coverage(self):
        items=self.candidates();train={x["geometry_id"] for x in items if x["partition"]=="train"};test=items[-1]
        episodes=[self.trial(test,foot,receipt_id=f"synthetic-{foot}-{i}",policy_sha256="c"*64) for foot in stage.FEET for i in range(10)]
        receipts={t["receipt_id"] for t in episodes}
        self.assertFalse(stage.summarize_evaluations(episodes,train,{test["geometry_id"]})["layout_generalization_objective_met"])
        report=stage.summarize_evaluations(episodes,train,{test["geometry_id"]},frozen_policy_sha256="c"*64,verified_receipts=receipts)
        self.assertTrue(report["layout_generalization_objective_met"])
        self.assertEqual({g["target_foot"] for g in report["groups"]},set(stage.FEET))
        failed=[t|dict(complete=False) for t in episodes]
        report=stage.summarize_evaluations(failed,train,{test["geometry_id"]},frozen_policy_sha256="c"*64,verified_receipts=receipts)
        self.assertFalse(report["layout_generalization_objective_met"])
        self.assertEqual(report["groups"][0]["episode_metrics"][0]["metrics"]["work_J"],5.)

    def test_four_point_holds_cannot_count_as_unloading_generalization(self):
        items=self.candidates();train={x["geometry_id"] for x in items if x["partition"]=="train"};test=items[-1]
        episodes=[self.trial(test,f,receipt_id=f"hold-{f}-{i}",task="four_point_hold",policy_sha256="c"*64) for f in stage.FEET for i in range(10)]
        for trial in episodes:trial.pop("unload_window")
        report=stage.summarize_evaluations(episodes,train,{test["geometry_id"]},frozen_policy_sha256="c"*64,verified_receipts={t["receipt_id"] for t in episodes})
        self.assertFalse(report["layout_generalization_objective_met"])
        self.assertTrue(all(g["successes"]==0 for g in report["groups"]))

    def test_evaluation_rejects_replayed_episodes_and_accepts_distinct_vector_episodes(self):
        items=self.candidates();train={x["geometry_id"] for x in items if x["partition"]=="train"};test=items[-1]
        episodes=[self.trial(test,f,receipt_id="vector-receipt",episode_id=f"{f}-{i}",policy_sha256="c"*64) for f in stage.FEET for i in range(10)]
        kwargs=dict(frozen_policy_sha256="c"*64,verified_receipts={"vector-receipt"})
        report=stage.summarize_evaluations(episodes,train,{test["geometry_id"]},**kwargs)
        self.assertTrue(report["layout_generalization_objective_met"])
        with self.assertRaisesRegex(ValueError,"Repeated"):
            stage.summarize_evaluations([*episodes,episodes[0]],train,{test["geometry_id"]},**kwargs)
        with self.assertRaisesRegex(ValueError,"episode identities"):
            stage.summarize_evaluations([episodes[0]|dict(episode_id=None)],train,{test["geometry_id"]},**kwargs)

    def test_generalization_requires_every_layout_side_policy_and_effort_metric(self):
        items=self.candidates();train={x["geometry_id"] for x in items if x["partition"]=="train"};test=items[-1]
        episodes=[self.trial(test,f,receipt_id=f"{f}-{i}",policy_sha256="c"*64) for f in stage.FEET for i in range(10)]
        kwargs=dict(frozen_policy_sha256="c"*64,verified_receipts={t["receipt_id"] for t in episodes})
        for changes in (dict(policy_sha256="d"*64),dict(leg_effort_integral_s=None),dict(waist_effort_integral_s=float("nan")),dict(contact_forces_world_N=[[1.,2.]])):
            report=stage.summarize_evaluations([t|changes for t in episodes],train,{test["geometry_id"]},**kwargs)
            self.assertFalse(report["layout_generalization_objective_met"],changes)
        report=stage.summarize_evaluations(episodes,train,{test["geometry_id"],items[-2]["geometry_id"]},**kwargs)
        self.assertFalse(report["layout_generalization_objective_met"])
        report=stage.summarize_evaluations(episodes[:10],train,{test["geometry_id"]},**kwargs)
        self.assertFalse(report["layout_generalization_objective_met"])
        failed=[t|dict(complete=False) if i<3 else t for i,t in enumerate(episodes)]
        report=stage.summarize_evaluations(failed,train,{test["geometry_id"]},**kwargs)
        self.assertFalse(report["layout_generalization_objective_met"])
        self.assertEqual(report["groups"][0]["verified_attempts"],10)
        self.assertEqual(report["groups"][0]["verified_successes"],7)
        self.assertAlmostEqual(report["groups"][0]["verified_success_rate"],.7)


if __name__=="__main__":unittest.main()
