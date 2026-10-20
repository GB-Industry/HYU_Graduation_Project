"""Pure value/fake-clock evidence tests; never construct or execute an episode."""
import ast
import copy
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import functional_climbing_support as support


def literal(clock, position=0.):
    return dict(time_s=clock, qpos=[0., 0., 1., 1., 0., 0., 0., position], qvel=[0.] * 7, ctrl=[0.], eq_active=[True, True])


def physical_evidence(result):
    """Explicit synthetic tick extrema, not missing metrics filled with zeros."""
    ticks = dict(format_version="functional_native_ticks_v1", available=True, errors=[],
        epochs=dict(kinematics="native_integration_endpoint", forces="applied_preintegration_solve_raw_arrays"),
        model=dict(joint_names=["test_hinge"], qpos_indices=[7], limits_rad=[[-2., 2.]], motor_limits_Nm=[10.],
                   root_qposadr=0, root_dofadr=0, root_actuator_count=0, timestep_s=.002))
    coverage = {}
    for phase in ("source", "actions"):
        count = result["source_steps" if phase == "source" else "action_steps"]
        bucket = support.SparseRecorder._empty_ticks()
        bucket.update(native_intervals=count, finite_samples=count)
        coverage[phase] = {epoch: dict(available=bool(count), sampled_intervals=count) for epoch in ("applied", "endpoint")}
        if count:
            start = result["literal_source"] if phase == "source" else result["literal_after_source"]
            end = result["literal_after_source"] if phase == "source" else result["literal_end"]
            bucket.update(start_time_s=start["time_s"], end_time_s=end["time_s"],
                qpos_min=[min(start["qpos"][-1], end["qpos"][-1])], qpos_max=[max(start["qpos"][-1], end["qpos"][-1])],
                rom_violation_max_rad=0., root_position_min_m=[0., 0., 1.], root_position_max_m=[0., 0., 1.],
                first_root_pose=[0., 0., 1., 1., 0., 0., 0.], last_root_pose=[0., 0., 1., 1., 0., 0., 0.],
                root_translation_drift_max_m=0., root_rotation_drift_max_rad=0., root_linear_speed_max_m_s=0.,
                root_angular_speed_max_rad_s=0., hinge_speed_max_rad_s=0. if phase == "source" else .2,
                actuator_torque_max_abs_Nm=1., motor_violation_max_Nm=0., applied_constraint_force_max_abs=700.,
                external_force_max_abs=0., root_actuation_max_abs=0., warning_count_max=0)
            if phase == "source":
                bucket["score_window"] = dict(samples=251, root_linear_speed_max_m_s=0.,
                    root_angular_speed_max_rad_s=0., hinge_speed_max_rad_s=0.)
        ticks[phase] = bucket
    result.update(physical_metrics=ticks, force_query_coverage=coverage)
    return result


def foot(hold):
    return dict(measurement_valid=True, supporting=True, slipping=False, normal_force=100., tangential_speed=0.,
        contacts=[dict(surface_geom="geom_" + hold, admissible=True, normal_force=100.)])


def successful_evidence():
    source_contacts = dict(LEFT_HAND="left_hand", RIGHT_HAND="right_hand", LEFT_FOOT="left_foot", RIGHT_FOOT="right_foot")
    goals = source_contacts | {"LEFT_FOOT": "foot_target"}
    incoming = dict(qpos=literal(2.)["qpos"], contact_intent=source_contacts)
    outgoing = dict(qpos=literal(10., 1.)["qpos"], contact_intent=goals)
    before, after = literal(2.), literal(10., 1.)
    ready = dict(ready=True, duration=.5, time=10., root_linear_speed=0., root_angular_speed=0., max_hinge_speed=0., rms_hinge_speed=0.)
    terminal = after | dict(q_ref=outgoing["qpos"], qd_ref=[0.] * 7, contacts=goals,
        feet={"LEFT_FOOT": foot("foot_target"), "RIGHT_FOOT": foot("right_foot")}, readiness=ready,
        source_reference_admitted=True, source_contact=dict(contact_count=0, supporting=False, normal_force_N=0.))
    events = [dict(event="SEPARATION", time_s=3., limb="LEFT_FOOT", source="left_foot",
                   signed_source_geom_distance_m=.002, contact_count=0, supporting=False, normal_force_N=0.),
        dict(event="TOUCHDOWN", time_s=5., normal_force_N=1.),
        dict(event="NATIVE_SUPPORT", time_s=6., normal_force_N=100., foot=foot("foot_target")),
        dict(event="ACQUIRED", time_s=6.2, normal_force_N=100., sustained_s=.2, foot=foot("foot_target")),
        dict(event="LOAD_COMPLETE", time_s=8., duration_s=2.), dict(event="FINAL_READY", time_s=10.)]
    move = dict(status="SUCCESS", success=True, steps=4000, duration_s=8., incoming_reference=incoming,
        initial_integration_state=[2.], final_integration_state=[10.],
        final_reference=outgoing, final_contacts=goals, readiness=ready, terminal_observation=terminal,
        events=events, source_contact_changes=[dict(time_s=3., contact_count=0, supporting=False, normal_force_N=0.)],
        reference_query_audit=dict(unchanged=True), guard_failure=None)
    move["support_admission"] = dict(admitted=True, native_feet={"LEFT_FOOT": foot("left_foot"), "RIGHT_FOOT": foot("right_foot")},
        native_hands={name: dict(active=True, valid=True, measurement_valid=True, region_id=source_contacts[name],
            load=100., capacity=850.) for name in ("LEFT_HAND", "RIGHT_HAND")})
    measurement = dict(time_s=10., contacts=goals, contacts_valid=True, pelvis_world_m=[0., 0., 1.1], integration_state=[10.],
        contact_snapshot=dict(mode="physical", feet=terminal["feet"], hands={name: dict(active=True, valid=True, measurement_valid=True,
            region_id=goals[name], load=100., capacity=850.) for name in ("LEFT_HAND", "RIGHT_HAND")}))
    xml = "<not-a-native-model/>"
    task = dict(left_quality=1., right_quality=1.)
    fixture = dict(scene=dict(start_configuration=source_contacts), profile=dict(name="synthetic"), task=task,
        seed_qpos=literal(0.)["qpos"], dt_s=.002, mjcf_xml=xml,
        model_xml_sha256=support.hashlib.sha256(xml.encode()).hexdigest(), model_binary_sha256="b" * 64)
    initial_snapshot = dict(mode="physical", feet=move["support_admission"]["native_feet"], hands=move["support_admission"]["native_hands"])
    return physical_evidence(dict(job=dict(id="bench-lf", fixture="bench_lf", timestep=.002, task=task, moves=[["LEFT_FOOT", "foot_target"]],
        goal_contacts=goals, min_pelvis_rise_m=None, requires_success=[]),
        initial_static=dict(status="SUCCESS", success=True, steps=1000, scored_window_s=.5,
            readiness=ready | dict(time=2., duration=1.998), scored=dict(root_linear_m_s=0., root_angular_rad_s=0., joint_max_rad_s=0.)), literal_source=literal(0.),
        literal_after_source=before, literal_end=after, initial_measurement=dict(time_s=2., pelvis_world_m=[0., 0., 1.], integration_state=[2.],
            contacts=source_contacts, contact_snapshot=initial_snapshot),
        final_measurement=measurement, moves=[move],
        sequence_boundaries=[dict(before=before, after=after, owner_identity_equal=True,
            reference_identity_equal=True, integration_state_equal=True, before_integration_state=[2.], after_integration_state=[10.])], error=None,
        source_steps=1000, action_steps=4000, native_steps=5000, fatigue_updates=5000,
        quality=dict(available=True, source=dict(native_intervals=1000, fatigue_updates=1000,
            owner_readiness=dict(sampled_intervals=1000, ready_intervals=750, max_duration_s=1.998)),
                     actions=dict(native_intervals=4000, fatigue_updates=4000)),
        controller_source_sha256="a" * 64, fixture_inputs=fixture, admitted_fixture_inputs=support.value(fixture),
        fixture_inputs_sha256=support.value_sha(fixture), complete=True, success=True, status="SUCCESS"))


def connected_evidence(*, extra_hand=False):
    result = successful_evidence()
    result["job"].update(id="connected", fixture="short")
    first = result["moves"][0]
    goals = dict(first["final_contacts"], RIGHT_HAND="reach_target")
    ready = dict(first["readiness"], time=18.)
    terminal = dict(first["terminal_observation"], **literal(18., 1.), contacts=goals, readiness=ready)
    hand = dict(first, steps=4000, incoming_reference=copy.deepcopy(first["final_reference"]),
        final_reference=dict(qpos=terminal["qpos"], contact_intent=goals), final_contacts=goals,
        initial_integration_state=[10.], final_integration_state=[18.], readiness=ready, terminal_observation=terminal)
    result["job"]["moves"].append(["RIGHT_HAND", "reach_target"])
    result["job"]["goal_contacts"] = goals
    result["moves"].append(hand)
    result["sequence_boundaries"].append(dict(result["sequence_boundaries"][0], before=literal(10., 1.), after=literal(18., 1.),
        before_integration_state=[10.], after_integration_state=[18.]))
    result["final_measurement"] = copy.deepcopy(result["final_measurement"])
    result["final_measurement"].update(time_s=18., contacts=goals, integration_state=[18.])
    result["final_measurement"]["contact_snapshot"]["hands"]["RIGHT_HAND"]["region_id"] = "reach_target"
    result.update(literal_end=literal(18., 1.), action_steps=8000, native_steps=9000, fatigue_updates=9000)
    result["quality"]["actions"] = dict(native_intervals=8000, fatigue_updates=8000)
    if extra_hand:
        before = literal(18., 1.)
        after = literal(26., 1.)
        goals = dict(goals, LEFT_HAND="left_reach_target")
        ready = dict(ready, time=26.)
        third = dict(hand, incoming_reference=copy.deepcopy(hand["final_reference"]),
            final_reference=dict(qpos=after["qpos"], contact_intent=goals), final_contacts=goals,
            initial_integration_state=[18.], final_integration_state=[26.], readiness=ready,
            terminal_observation=dict(terminal, **after, contacts=goals, readiness=ready))
        result["job"]["moves"].append(["LEFT_HAND", "left_reach_target"])
        result["job"]["goal_contacts"] = goals
        result["moves"].append(third)
        result["sequence_boundaries"].append(dict(result["sequence_boundaries"][0], before=before, after=after,
            before_integration_state=[18.], after_integration_state=[26.]))
        result["final_measurement"].update(time_s=26., contacts=goals, integration_state=[26.])
        result["final_measurement"]["contact_snapshot"]["hands"]["LEFT_HAND"]["region_id"] = "left_reach_target"
        result.update(literal_end=after, action_steps=12000, native_steps=13000, fatigue_updates=13000)
        result["quality"]["actions"] = dict(native_intervals=12000, fatigue_updates=12000)
    return physical_evidence(result)


class FunctionalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))

    def test_positive_owner_evidence_qualifies_independently_of_summary(self):
        result = successful_evidence()
        result.update(success=False, complete=False, status="SUMMARY_IS_NOT_AUTHORITY")
        checked = support.qualify_episode(result)
        self.assertTrue(checked["success"], checked)
        self.assertTrue(checked["complete"])
        self.assertEqual(checked["completed_moves"], 1)
        self.assertEqual(checked["classification"], "SUCCESS")

    def test_success_flags_cannot_promote_raw_primitive_failures(self):
        for raw, category in (("CONTACT_LOSS", "PHYSICAL_CONTACT_FAILURE"), ("GRIP_FAILURE", "PHYSICAL_CONTACT_FAILURE"),
                              ("LANDING_FAILURE", "PHYSICAL_CONTACT_FAILURE"), ("PATH_PLAN_INFEASIBLE", "CONTROL_REFERENCE_SUPPORT_ERROR"),
                              ("SUPPORT_INFEASIBLE", "CONTROL_REFERENCE_SUPPORT_ERROR"), ("TIMEOUT", "CONTROL_REFERENCE_SUPPORT_ERROR")):
            result = successful_evidence()
            result["moves"][0]["status"] = raw
            checked = support.qualify_episode(result)
            self.assertFalse(checked["success"])
            self.assertTrue(checked["complete"])
            self.assertEqual(checked["classification"], category)
            self.assertEqual(checked["raw_statuses"][-1], raw)

    def test_goal_requires_all_moves_and_all_four_actual_contacts(self):
        mutations = [lambda r: r["job"]["moves"].append(["RIGHT_HAND", "upper"]),
            lambda r: r["final_measurement"]["contacts"].update(RIGHT_HAND="wrong"),
            lambda r: r["final_measurement"]["contact_snapshot"]["feet"]["RIGHT_FOOT"].update(normal_force=0.),
            lambda r: r["final_measurement"]["contact_snapshot"]["hands"]["RIGHT_HAND"].update(capacity=99.),
            lambda r: r["job"]["goal_contacts"].pop("RIGHT_FOOT")]
        for mutate in mutations:
            result = successful_evidence()
            mutate(result)
            with self.subTest(mutate=mutate):
                self.assertFalse(support.qualify_episode(result)["success"])

    def test_absent_or_zero_force_cannot_certify_a_foot_lifecycle(self):
        for event in ("SEPARATION", "TOUCHDOWN", "NATIVE_SUPPORT", "ACQUIRED", "LOAD_COMPLETE", "FINAL_READY"):
            result = successful_evidence()
            result["moves"][0]["events"] = [e for e in result["moves"][0]["events"] if e["event"] != event]
            with self.subTest(event=event):
                self.assertFalse(support.qualify_episode(result)["success"])
        for event in ("TOUCHDOWN", "NATIVE_SUPPORT", "ACQUIRED"):
            result = successful_evidence()
            next(e for e in result["moves"][0]["events"] if e["event"] == event)["normal_force_N"] = 0.
            self.assertFalse(support.qualify_episode(result)["success"])
        result = successful_evidence()
        result["moves"][0]["events"][0].pop("normal_force_N")
        self.assertFalse(support.qualify_episode(result)["success"])

    def test_source_recontact_guard_or_unknown_source_blocks_promotion(self):
        mutations = [lambda m: m.update(source_contact_changes=[]),
            lambda m: m["source_contact_changes"].append(dict(time_s=7., contact_count=1, supporting=False)),
            lambda m: m.update(guard_failure={"force_epoch": "applied_preintegration_solve"}),
            lambda m: m["terminal_observation"]["source_contact"].update(contact_count=1),
            lambda m: m["events"][0].update(signed_source_geom_distance_m=float("nan"))]
        for mutate in mutations:
            result = successful_evidence()
            mutate(result["moves"][0])
            self.assertFalse(support.qualify_episode(result)["success"])

    def test_literal_zero_release_gap_is_valid_but_unknown_or_nonfinite_gap_is_not(self):
        result = successful_evidence()
        result["moves"][0]["events"][0]["signed_source_geom_distance_m"] = 0.
        self.assertTrue(support.qualify_episode(result)["success"])
        for gap in (None, float("nan"), float("inf")):
            result["moves"][0]["events"][0]["signed_source_geom_distance_m"] = gap
            self.assertFalse(support.qualify_episode(result)["success"])

    def test_readiness_must_be_current_sustained_and_on_actual_clock(self):
        for update in ({"ready": False}, {"duration": .499}, {"time": 9.9}, {"duration": float("nan")}):
            result = successful_evidence()
            result["moves"][0]["readiness"].update(update)
            with self.subTest(update=update):
                self.assertFalse(support.qualify_episode(result)["success"])

    def test_native_counts_and_clock_are_not_refunded_by_an_exception(self):
        for update in ({"native_steps": 4999}, {"fatigue_updates": 4999}, {"source_steps": 999},
                       {"action_steps": 0}, {"error": "native owner failed after advancing"}):
            checked = support.qualify_episode(successful_evidence() | update)
            with self.subTest(update=update):
                self.assertFalse(checked["success"])
                self.assertFalse(checked["complete"])
                self.assertEqual(checked["classification"], "INCOMPLETE_EXCEPTION")

    def test_quality_counts_must_cover_source_and_actions(self):
        for phase in ("source", "actions"):
            for key in ("native_intervals", "fatigue_updates"):
                result = successful_evidence()
                result["quality"][phase][key] -= 1
                self.assertFalse(support.qualify_episode(result)["complete"])

    def test_literal_continuity_cannot_be_replaced_by_boolean_claims(self):
        result = successful_evidence()
        result["sequence_boundaries"][0]["before"] = literal(2., 2.)
        self.assertFalse(support.qualify_episode(result)["complete"])
        result = successful_evidence()
        result["sequence_boundaries"][0]["reference_identity_equal"] = False
        self.assertFalse(support.qualify_episode(result)["complete"])
        result = successful_evidence()
        result["moves"][0]["final_reference"]["contact_intent"] = {}
        self.assertFalse(support.qualify_episode(result)["success"])

    def test_rise_is_derived_from_measured_pelvis_and_optional(self):
        result = successful_evidence()
        result["pelvis_rise_m"] = 999.
        result["min_pelvis_rise_met"] = True
        result["job"]["min_pelvis_rise_m"] = .2
        self.assertFalse(support.qualify_episode(result)["success"])
        result["job"]["min_pelvis_rise_m"] = None
        self.assertTrue(support.qualify_episode(result)["success"])

    def test_full_fixture_identity_rejects_seed_or_metadata_changes_with_same_xml(self):
        for field, replacement in (("seed_qpos", [0.] * 8), ("scene", {"changed": True}),
                                   ("profile", {"name": "different"}), ("task", {"left_quality": .3, "right_quality": 1.}),
                                   ("dt_s", .001)):
            result = successful_evidence()
            old_xml = result["fixture_inputs"]["model_xml_sha256"]
            result["fixture_inputs"][field] = replacement
            self.assertEqual(result["fixture_inputs"]["model_xml_sha256"], old_xml)
            checked = support.qualify_episode(result)
            self.assertFalse(checked["complete"])
            self.assertFalse(checked["success"])

    def test_physical_success_cannot_be_promoted_by_raw_success_when_goal_or_rise_fails(self):
        for mutation in (lambda r: r["job"].update(min_pelvis_rise_m=10.),
                         lambda r: r["final_measurement"]["contact_snapshot"]["feet"]["RIGHT_FOOT"].update(normal_force=0.)):
            result = successful_evidence() | dict(raw_all_moves_success=True, physical_success=True, qualification_passed=True)
            mutation(result)
            self.assertFalse(support.qualify_episode(result)["success"])
        tree = ast.parse(Path(support.__file__).read_text())
        run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_episode")
        self.assertIn("physical_success=qualification['success']", ast.unparse(run))
        calls = [n for n in ast.walk(run) if isinstance(n, ast.Call)]
        check = next(n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "_check_fresh_fixture")
        bind = next(n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == "_bind")
        self.assertLess(check.lineno, bind.lineno)

    def test_fresh_bundle_seed_mutation_is_rejected_even_if_saved_inputs_and_xml_are_unchanged(self):
        result = successful_evidence()
        inputs = copy.deepcopy(result["fixture_inputs"])
        bundle = SimpleNamespace(inputs=inputs, seed=inputs["seed_qpos"].copy(),
            scene=SimpleNamespace(to_dict=lambda: copy.deepcopy(inputs["scene"])),
            profile=SimpleNamespace(to_dict=lambda: copy.deepcopy(inputs["profile"])),
            model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)), data=SimpleNamespace(time=0.))
        support._check_fresh_fixture(bundle, result["admitted_fixture_inputs"], result["job"])
        bundle.seed[-1] += .1
        with self.assertRaisesRegex(ValueError, "factory-owned"):
            support._check_fresh_fixture(bundle, result["admitted_fixture_inputs"], result["job"])

    def test_missing_tick_coverage_is_incomplete_and_measured_violations_are_physical(self):
        for mutation in (lambda r: r.pop("physical_metrics"),
                         lambda r: r["physical_metrics"]["actions"].update(finite_samples=3999),
                         lambda r: r["physical_metrics"]["source"]["score_window"].update(samples=249),
                         lambda r: r["physical_metrics"]["actions"].update(external_force_max_abs=None)):
            result = successful_evidence()
            mutation(result)
            checked = support.qualify_episode(result)
            self.assertFalse(checked["complete"])
            self.assertFalse(checked["success"])
        for field, number in (("root_linear_speed_max_m_s", .10001), ("root_angular_speed_max_rad_s", .50001),
                              ("hinge_speed_max_rad_s", 1.00001), ("external_force_max_abs", .001),
                              ("root_actuation_max_abs", .001), ("warning_count_max", 1), ("motor_violation_max_Nm", .001)):
            result = successful_evidence()
            result["physical_metrics"]["actions"][field] = number
            checked = support.qualify_episode(result)
            self.assertTrue(checked["complete"], checked)
            self.assertFalse(checked["success"])
            self.assertEqual(checked["classification"], "NATIVE_PHYSICS_CONSTRAINTS")

    def test_force_epochs_can_be_explicitly_partial_but_not_falsely_available(self):
        result = successful_evidence()
        result["force_query_coverage"]["actions"]["endpoint"] = dict(available=False, sampled_intervals=0,
            unavailable_reason="Synthetic test intentionally did not query this epoch")
        self.assertTrue(support.qualify_episode(result)["success"])
        result["force_query_coverage"]["actions"]["endpoint"]["available"] = True
        self.assertFalse(support.qualify_episode(result)["complete"])

    def test_complete_source_rejection_is_distinct_from_unconfirmed_exception(self):
        result = successful_evidence()
        result.update(initial_static=dict(status="GEOMETRY_PREFLIGHT_FAILED", success=False, steps=0),
            moves=[], sequence_boundaries=[], literal_end=literal(0.), initial_measurement=None, final_measurement=None,
            source_steps=0, action_steps=0, native_steps=0, fatigue_updates=0,
            quality=dict(available=True, source=dict(native_intervals=0, fatigue_updates=0),
                         actions=dict(native_intervals=0, fatigue_updates=0)))
        physical_evidence(result)
        checked = support.qualify_episode(result)
        self.assertTrue(checked["complete"], checked)
        self.assertFalse(checked["success"])
        self.assertEqual(checked["classification"], "SOURCE_REJECTED")
        result["physical_metrics"]["source"]["native_intervals"] = 1
        self.assertFalse(support.qualify_episode(result)["complete"])
        result["physical_metrics"]["source"]["native_intervals"] = 0
        result["native_steps"] = 1
        self.assertEqual(support.qualify_episode(result)["classification"], "INCOMPLETE_EXCEPTION")

    def test_zero_step_reference_rejection_is_a_complete_control_negative(self):
        result = successful_evidence()
        result["moves"][0].update(status="GEOMETRY_PREFLIGHT_FAILED", success=False, steps=0,
                                 terminal_observation=None, final_reference=None, final_integration_state=[2.])
        result["sequence_boundaries"][0]["after"] = literal(2.)
        result["sequence_boundaries"][0]["after_integration_state"] = [2.]
        result["final_measurement"]["integration_state"] = [2.]
        result["final_measurement"]["time_s"] = 2.
        result.update(action_steps=0, native_steps=1000, fatigue_updates=1000, literal_end=literal(2.))
        result["quality"]["actions"] = dict(native_intervals=0, fatigue_updates=0)
        physical_evidence(result)
        checked = support.qualify_episode(result)
        self.assertTrue(checked["complete"], checked)
        self.assertFalse(checked["success"])
        self.assertEqual(checked["classification"], "CONTROL_REFERENCE_SUPPORT_ERROR")

    def _fake_recorder(self):
        import numpy as np
        data = SimpleNamespace(time=0., qpos=np.array([0.]), qvel=np.array([0.]), ctrl=np.array([0.]), eq_active=np.array([False]))
        session = SimpleNamespace(model=object(), data=data)
        return support.SparseRecorder(session), session

    def _fake_physical_recorder(self):
        import numpy as np
        model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), jnt_type=np.array([0, 3]),
            jnt_limited=np.array([False, True]), jnt_qposadr=np.array([0, 7]), jnt_dofadr=np.array([0, 6]),
            jnt_range=np.array([[0., 0.], [-1., 1.]]), actuator_trnid=np.array([[1, -1]]),
            actuator_gear=np.array([[10., 0., 0., 0., 0., 0.]]), actuator_ctrlrange=np.array([[-1., 1.]]),
            joint=lambda index: SimpleNamespace(name="test_hinge"))
        data = SimpleNamespace(time=0., **{k: np.asarray(v) for k, v in literal(0.).items() if k != "time_s"},
            qfrc_actuator=np.array([0.] * 6 + [1.]), qfrc_constraint=np.array([0., 0., 700., 0., 0., 0., 0.]),
            qfrc_applied=np.zeros(7), xfrc_applied=np.zeros((1, 6)), warning=[SimpleNamespace(number=0)])
        session = SimpleNamespace(model=model, data=data)
        return support.SparseRecorder(session), session

    def test_every_tick_stream_catches_strict_rom_excursion_between_sparse_rows(self):
        recorder, session = self._fake_physical_recorder()
        recorder.capture()
        calls = [0]
        def fake_step(model, data):
            calls[0] += 1
            data.time += .002
            data.qpos[-1] = 1. + 1e-12 if calls[0] == 2 else .1
        callback = recorder.tap(fake_step)
        for _ in range(12):
            callback(session.model, session.data)
        metrics = recorder.physical_summary()
        self.assertTrue(metrics["available"], metrics)
        self.assertEqual(metrics["source"]["native_intervals"], 12)
        self.assertEqual(metrics["source"]["finite_samples"], 12)
        self.assertGreater(metrics["source"]["rom_violation_max_rad"], 0.)
        self.assertTrue(all(row["qpos"][-1] <= 1. for row in recorder.rows))
        result = successful_evidence()
        result["physical_metrics"]["model"]["limits_rad"] = [[-1., 1.]]
        result["physical_metrics"]["actions"].update(qpos_max=[1. + 1e-12], rom_violation_max_rad=1. + 1e-12 - 1.)
        self.assertEqual(support.qualify_episode(result)["classification"], "NATIVE_PHYSICS_CONSTRAINTS")

    def test_tick_stream_separates_source_actions_and_preserves_applied_force_epochs(self):
        recorder, session = self._fake_physical_recorder()
        recorder.capture()
        callback = recorder.tap(lambda model, data: setattr(data, "time", data.time + .002))
        callback(session.model, session.data)
        callback(session.model, session.data)
        recorder.boundary(0)
        session.data.qfrc_applied[0] = .01
        callback(session.model, session.data)
        metrics = recorder.physical_summary()
        self.assertEqual(metrics["source"]["finite_samples"], 2)
        self.assertEqual(metrics["actions"]["finite_samples"], 1)
        self.assertEqual(metrics["actions"]["external_force_max_abs"], .01)
        self.assertEqual(metrics["source"]["applied_constraint_force_max_abs"], 700.)
        self.assertEqual(metrics["epochs"]["forces"], "applied_preintegration_solve_raw_arrays")
        detached = recorder.physical_summary()
        detached["source"]["qpos_max"][0] = 999.
        self.assertNotEqual(recorder.physical_summary()["source"]["qpos_max"][0], 999.)

    def test_recorder_is_observational_owned_and_replaces_same_clock_activation(self):
        import numpy as np
        recorder, session = self._fake_recorder()
        recorder.capture()
        before = session.data.qpos.copy()
        session.data.eq_active[:] = True
        callback = recorder.tap(lambda model, data: setattr(data, "time", data.time + .002))
        callback(session.model, session.data)
        self.assertEqual(len(recorder.rows), 1)
        self.assertTrue(recorder.rows[0]["eq_active"][0])
        self.assertTrue(np.array_equal(before, session.data.qpos))
        self.assertEqual(recorder.step_calls, 1)
        self.assertEqual(recorder.activation_changes, 1)
        foreign = SimpleNamespace(time=0.)
        callback(object(), foreign)
        self.assertEqual(recorder.step_calls, 1)

    def test_recorder_keeps_adjacent_rows_at_move_boundaries(self):
        recorder, session = self._fake_recorder()
        recorder.capture()
        callback = recorder.tap(lambda model, data: setattr(data, "time", data.time + .002))
        for _ in range(11):
            callback(session.model, session.data)
        recorder.capture()
        recorder.boundary(0, limb="LEFT_FOOT", target="foot_target")
        self.assertAlmostEqual(recorder.rows[-1]["time_s"] - recorder.rows[-2]["time_s"], .002)
        self.assertEqual(recorder.rows[-2]["move_index"], -1)
        self.assertEqual(recorder.rows[-1]["move_index"], 0)
        self.assertEqual(len({r["time_s"] for r in recorder.rows}), len(recorder.rows))

    def test_recorder_cap_fails_instead_of_silently_dropping_source(self):
        recorder, session = self._fake_recorder()
        recorder.max_rows = 2
        recorder.capture()
        session.data.time = .02
        recorder.capture()
        session.data.time = .04
        with self.assertRaisesRegex(RuntimeError, "row cap"):
            recorder.capture()
        self.assertEqual(recorder.rows[0]["time_s"], 0.)

    def test_future_episode_code_instruments_before_source_and_uses_explicit_path(self):
        tree = ast.parse(Path(support.__file__).read_text())
        run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_episode")
        text = ast.unparse(run)
        self.assertLess(text.index("PilotEnv._audit_native"), text.index("session.initialize()"))
        self.assertLess(text.index("meter.observe('source')"), text.index("session.initialize()"))
        self.assertIn("preparation_mode=job['preparation_mode']", text)
        self.assertIn("FootRequest(limb, final['contacts'][limb], target, path=session.foot_path)", text)
        self.assertIn("keep_samples=False", text)
        self.assertIn("preparation_s=job['preparation_s']", text)
        self.assertNotIn("observer=", text)
        self.assertNotIn("reset(", text)

    def test_campaign_auditor_has_no_native_imports_and_does_not_trust_summary(self):
        tree = ast.parse(Path(support.__file__).read_text())
        for name in ("audit_campaign", "_audit_trajectory", "qualify_episode"):
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            code = ast.unparse(node)
            self.assertNotIn("import mujoco", code)
            self.assertNotIn("boulder_v1", code)
            self.assertNotIn("MjModel", code)
        self.assertIn("allow_pickle=False", ast.unparse(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_audit_trajectory")))

    def test_campaign_spent_dispatch_remains_unconfirmed_without_artifacts(self):
        with patch.object(support, "ROOT", self.folder):
            campaign = self.folder / "outputs/campaign"
            job = successful_evidence()["job"]
            support.write_json(campaign / "manifest.json", dict(config=dict(jobs=[job]), files_sha256={}))
            sha = support.file_sha(campaign / "manifest.json")
            folder = campaign / "jobs" / job["id"]
            support.write_json(folder / "dispatch.json", dict(job_sha256=support.value_sha(job), manifest_sha256=sha))
            support.write_json(campaign / "execution.json", dict(manifest_sha256=sha,
                attempts={job["id"]: dict(state="unconfirmed", job_sha256=support.value_sha(job))}))
            checked = support.audit_campaign(campaign)
            self.assertEqual(checked["unconfirmed_spent"], 1)
            self.assertEqual(checked["confirmed_negatives"], 0)
            self.assertFalse(checked["complete"])
            self.assertFalse(checked["success"])

    def _synthetic_campaign(self, *, physical_failure=False, records=None):
        """Value/NPZ fixture only. The XML is deliberately not a MuJoCo model."""
        import numpy as np
        if records is None:
            result = successful_evidence()
            if physical_failure:
                result["moves"][0].update(status="CONTACT_LOSS", success=True)
            records = [result]
        campaign = self.folder / "outputs/campaign"
        support.write_json(campaign / "manifest.json", dict(config=dict(jobs=[r["job"] for r in records]), files_sha256={},
            generation_index=0, controller_source_sha256="a" * 64))
        manifest_sha = support.file_sha(campaign / "manifest.json")
        attempts = {}
        for result in records:
            job = result["job"]
            folder = campaign / "jobs" / job["id"]
            folder.mkdir(parents=True)
            request_path = folder / "worker-request.json"
            support.write_json(request_path, dict(kind="episode", job=job, job_sha256=support.value_sha(job),
                manifest_sha256=manifest_sha, campaign_root=str(campaign), controller_source_sha256=result["controller_source_sha256"]))
            support.write_json(folder / "dispatch.json", dict(job_sha256=support.value_sha(job), manifest_sha256=manifest_sha,
                                                            worker_request_sha256=support.file_sha(request_path)))
            support.write_json(folder / "attempt.json", dict(job_sha256=support.value_sha(job), manifest_sha256=manifest_sha))
            (folder / "model.xml").write_text(result["fixture_inputs"]["mjcf_xml"])
            times = sorted({round(i * .02, 12) for i in range(round(result["literal_end"]["time_s"] / .02) + 1)}
                | {b["before"]["time_s"] - .002 for b in result["sequence_boundaries"]})
            rows = [literal(t, min(1., max(0., (t - 2.) / 7.))) for t in times]
            labels = [max((i for i, b in enumerate(result["sequence_boundaries"]) if t >= b["before"]["time_s"]), default=-1) for t in times]
            with (folder / "trajectory.npz").open("xb") as stream:
                np.savez_compressed(stream, **{k: np.asarray([r[k] for r in rows]) for k in ("time_s", *support.FIELDS)}, move_index=np.asarray(labels))
            support.write_json(folder / "record.json", dict(format_version="native_sparse_skill_v1", dt_s=.002,
                model_xml_sha256=support.file_sha(folder / "model.xml"), trajectory_sha256=support.file_sha(folder / "trajectory.npz"),
                source_time_s=0., full_dynamics_checkpoint=False, wrapper_stats=dict(step_calls=result["native_steps"])))
            for i, move in enumerate(result["moves"]):
                support.write_json(folder / f"move-{i:02d}.json", dict(move_index=i, raw=move))
            preflight_path = campaign / "preflight" / job["id"] / "worker-result.json"
            support.write_json(preflight_path, dict(result=dict(job=job, request_sha256=support.value_sha(job),
                controller_source_sha256=result["controller_source_sha256"],
                complete=True, native_dispatch_ready=True, fixture_inputs=result["admitted_fixture_inputs"])))
            names = ("model.xml", "trajectory.npz", "record.json", *[f"move-{i:02d}.json" for i in range(len(result["moves"]))])
            result.update(manifest_sha256=manifest_sha, model_dimensions=dict(nq=8, nv=7, nu=1, neq=2),
                preflight_path=str(preflight_path), preflight_sha256=support.file_sha(preflight_path),
                artifacts_sha256={name: support.file_sha(folder / name) for name in names})
            evidence = support.write_json(folder / "functional-evidence.json", result)
            support.write_json(folder / "worker-result.json", dict(request_sha256=support.file_sha(request_path), manifest_sha256=manifest_sha,
                job_sha256=support.value_sha(job), kind="episode", result=evidence, controller_source_sha256=result["controller_source_sha256"]))
            attempts[job["id"]] = dict(state="complete", job_sha256=support.value_sha(job), result_sha256=support.file_sha(folder / "worker-result.json"),
                                      controller_source_sha256=result["controller_source_sha256"])
        support.write_json(campaign / "execution.json", dict(manifest_sha256=manifest_sha, attempts=attempts))
        return campaign, campaign / "jobs" / records[0]["job"]["id"]

    def test_offline_audit_qualifies_literal_npz_and_raw_events_without_native_model(self):
        with patch.object(support, "ROOT", self.folder):
            campaign, _ = self._synthetic_campaign()
            checked = support.audit_campaign(campaign)
        self.assertTrue(checked["complete"], checked)
        self.assertTrue(checked["ok"])
        self.assertTrue(checked["success"])

    def test_offline_audit_preserves_complete_negatives_despite_success_summary(self):
        with patch.object(support, "ROOT", self.folder):
            campaign, _ = self._synthetic_campaign(physical_failure=True)
            checked = support.audit_campaign(campaign)
        self.assertTrue(checked["complete"], checked)
        self.assertTrue(checked["ok"])
        self.assertFalse(checked["success"])
        self.assertEqual(checked["confirmed_negatives"], 1)
        self.assertEqual(checked["records"][0]["classification"], "PHYSICAL_CONTACT_FAILURE")

    def test_offline_audit_detects_changed_artifact_bytes(self):
        with patch.object(support, "ROOT", self.folder):
            campaign, folder = self._synthetic_campaign()
            (folder / "model.xml").write_text("<changed/>")
            checked = support.audit_campaign(campaign)
        self.assertFalse(checked["complete"])
        self.assertFalse(checked["success"])
        self.assertEqual(checked["unconfirmed_spent"], 1)

    def test_literal_npz_boundary_mismatch_is_not_a_resumable_checkpoint(self):
        with patch.object(support, "ROOT", self.folder):
            _, folder = self._synthetic_campaign()
            evidence = support.read_json(folder / "functional-evidence.json")
            evidence["sequence_boundaries"][0]["before"] = literal(2., 9.)
            with self.assertRaisesRegex(ValueError, "JSON/NPZ"):
                support._audit_trajectory(folder, evidence)

    def test_recording_audit_binds_full_fixture_to_preflight_not_just_model_hashes(self):
        with patch.object(support, "ROOT", self.folder):
            _, folder = self._synthetic_campaign()
            evidence = support.read_json(folder / "functional-evidence.json")
            evidence["fixture_inputs"]["seed_qpos"][-1] = .2
            evidence["admitted_fixture_inputs"] = support.value(evidence["fixture_inputs"])
            evidence["fixture_inputs_sha256"] = support.value_sha(evidence["fixture_inputs"])
            with self.assertRaisesRegex(ValueError, "fixture inputs differ"):
                support._audit_trajectory(folder, evidence)

    def _fake_encoder(self, calls, *, after=None):
        module = ModuleType("scripts.render_skill_sequence")
        def render_sequence(folder, output, **options):
            calls.append(dict(folder=folder, output=output, options=options))
            artifacts = dict(video=output, report=output.with_suffix(".json"),
                first=output.with_name(output.stem + "_first.png"), final=output.with_name(output.stem + "_final.png"))
            report = dict(physics_steps_executed=0, forces_recomputed=False, dynamics_replayed=False,
                resolution=[1280, 720], fps=30., frame_cursor_fidelity_checked=True, video_alignment=dict(verified=True),
                input_identity=dict(model_xml_sha256=support.file_sha(folder / "model.xml"),
                    trajectory_sha256=support.file_sha(folder / "trajectory.npz"), record_sha256=support.file_sha(folder / "record.json")),
                artifacts={k: str(v) for k, v in artifacts.items()})
            for key, path in artifacts.items():
                if key != "report":
                    path.write_bytes(b"synthetic encoder unit-test artifact; NOT a video/image")
            artifacts["report"].write_text(json.dumps(report))
            if after is not None:
                after()
            return report
        module.render_sequence = render_sequence
        return module

    def test_render_stage_selects_qualified_connected_and_confirmed_negative_with_hash_seal(self):
        first, second = connected_evidence(extra_hand=True), connected_evidence()
        first["job"]["id"], second["job"]["id"] = "z-long-connected", "a-short-connected"
        negative = successful_evidence()
        negative["job"]["id"] = "confirmed-negative"
        negative["moves"][0]["status"] = "CONTACT_LOSS"
        calls = []
        with patch.object(support, "ROOT", self.folder):
            campaign, _ = self._synthetic_campaign(records=[second, negative, first])
            target = campaign / "publication/artifacts"
            target.mkdir(parents=True)
            frozen = dict(qualified_connected="z-long-connected", failure="confirmed-negative")
            with patch.dict("sys.modules", {"scripts.render_skill_sequence": self._fake_encoder(calls)}):
                rendered = support.render_campaign(campaign, budget=SimpleNamespace(check=lambda: None,
                    render_output_dir=target, render_selection=frozen))
            self.assertTrue(rendered["complete"], rendered)
            self.assertEqual([r["id"] for r in rendered["selected"]], ["z-long-connected", "confirmed-negative"])
            self.assertEqual(len(rendered["artifacts_sha256"]), 8)
            self.assertEqual(rendered["selection"], frozen)
            self.assertEqual(set(rendered["videos"]), {"z-long-connected", "confirmed-negative"})
            self.assertTrue(all((campaign / p).is_relative_to(target) for p in rendered["artifacts_sha256"]))
            self.assertEqual(rendered["native_steps"], 0)
            self.assertFalse(rendered["actual_qualification_inferred_from_video"])
            self.assertEqual(support.file_sha(rendered["seal_path"]), rendered["seal_sha256"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["options"], dict(width=1280, height=720, fps=30., check=False))

    def test_render_stage_reports_no_native_recordings_without_fabricating_animation(self):
        calls = []
        with patch.object(support, "ROOT", self.folder):
            campaign = self.folder / "outputs/campaign"
            support.write_json(campaign / "manifest.json", dict(config=dict(jobs=[]), files_sha256={}, generation_index=0))
            with patch.dict("sys.modules", {"scripts.render_skill_sequence": self._fake_encoder(calls)}):
                rendered = support.render_campaign(campaign)
        self.assertFalse(rendered["complete"])
        self.assertIn("NO_VALID_NATIVE_RECORDINGS", rendered["errors"][0])
        self.assertEqual(calls, [])

    def test_render_budget_failure_cannot_publish_a_success_seal(self):
        calls, clock = [], SimpleNamespace(expired=False)
        def check():
            if clock.expired:
                raise RuntimeError("publication deadline exceeded")
        with patch.object(support, "ROOT", self.folder):
            campaign, _ = self._synthetic_campaign(records=[connected_evidence()])
            with patch.dict("sys.modules", {"scripts.render_skill_sequence": self._fake_encoder(calls,
                    after=lambda: setattr(clock, "expired", True))}), self.assertRaisesRegex(RuntimeError, "deadline"):
                support.render_campaign(campaign, budget=SimpleNamespace(check=check))
            self.assertFalse(list((campaign / "renders").glob("*/render-seal.json")))

    def test_future_episode_rejects_missing_write_ahead_before_numeric_imports(self):
        with patch.object(support, "ROOT", self.folder), patch.object(support, "build_exact_fixture", side_effect=AssertionError("No fixture")):
            with self.assertRaises(FileNotFoundError):
                support.run_episode({}, self.folder / "outputs/campaign/jobs/no-dispatch", {})

    def test_worker_root_uses_frozen_campaign_and_generation_not_parent_guessing(self):
        with patch.object(support, "ROOT", self.folder):
            root = self.folder / "outputs/campaign"
            generation = root / "generations/0001"
            job = generation / "jobs/refinement-1"
            support.write_json(root / "manifest.json", dict(generation_index=0))
            support.write_json(generation / "manifest.json", dict(generation_index=1))
            support.write_json(job / "worker-request.json", dict(campaign_root=str(root)))
            actual_root, manifest = support._root(job)
        self.assertEqual(actual_root, root)
        self.assertEqual(manifest, generation / "manifest.json")


if __name__ == "__main__":
    unittest.main()
