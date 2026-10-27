"""Static regressions of the two spent native boundaries, never extra episodes."""
from dataclasses import replace
from pathlib import Path
import unittest

import mujoco
import numpy as np

if "mj_step" not in getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install integration/rollout guards before application/test imports")

from boulder_v1.contact_reference import _continuation_bounds, ContactContinuationSpec, plan_contact_alignment
from boulder_v1.foot_planning import (FootPathSpec, initialize_coordinated_foot_reference,
                                     sample_coordinated_foot_reference)
from boulder_v1.geometry_preflight import contact_pairs
from boulder_v1.schema import Limb
from scripts.functional_climbing_support import read_json


class AlignmentFeedbackBudgetTests(unittest.TestCase):
    cases = {}

    @classmethod
    def case(cls, side):
        if side not in cls.cases:
            path = Path(__file__).resolve().parents[1] / (
                f"outputs/functional-macro1-continuation-native-v1/jobs/{side}-bench-1ms/functional-evidence.json")
            if not path.exists():
                raise unittest.SkipTest("Read-only spent native boundary is not installed")
            record = read_json(path)
            model = mujoco.MjModel.from_xml_string(record["fixture_inputs"]["mjcf_xml"])
            incoming = record["moves"][0]["incoming_reference"]
            source = record["literal_after_source"]
            state = initialize_coordinated_foot_reference(model, source["qpos"], incoming["qpos"],
                np.zeros(model.nv), measured_time_s=source["time_s"])
            pairs = contact_pairs(model, {Limb(l): h for l, h in incoming["contact_intent"].items()})
            spec = FootPathSpec(**record["job"]["foot_path"])
            plan = plan_contact_alignment(model, source["qpos"], state.q_ref, state.qd_ref, dt=.001,
                spec=ContactContinuationSpec(**record["job"]["reference_continuation"]),
                foot_anchors=state.foot_anchors, allowed_pairs=pairs, path_spec=spec)
            if not plan.feasible:
                raise AssertionError((plan.reason, plan.failure))
            cls.cases[side] = model, record, state, pairs, spec, plan
        return cls.cases[side]

    def sample(self, case, state, index, measured, *, plan=None):
        model, record, _, pairs, spec, original = case
        plan = original if plan is None else plan
        limb = Limb(record["job"]["moves"][0][0])
        time = record["literal_after_source"]["time_s"] + (index - 1) * .001
        return sample_coordinated_foot_reference(model, measured, state.q_ref, state.qd_ref, limb,
            state.foot_anchors[limb], plan.qpos[index], dt=.001, spec=spec, state=state,
            allowed_pairs=pairs, continuation_plan=plan, continuation_index=index,
            continuation_phase="SOURCE_ALIGNMENT", measured_time_s=time, reference_time_s=time,
            interval_clearance=True, geometry_details=False)

    def test_nominal_plus_online_triangle_budget_keeps_terminal_limits_and_capture_unchanged(self):
        errors = np.array(((.0008, .004, .0003, .0007), (.0004, .002, .0002, .0003),
                           (.00001, .00001, .000005, .000008)))
        limits = np.array((.00025, .001, .00025, .00025))
        nominal, total, reserve = _continuation_bounds(errors, limits, "alignment")
        np.testing.assert_array_equal(total[-1], limits)
        np.testing.assert_allclose(total, nominal + reserve, atol=1e-18, rtol=0)
        self.assertTrue(np.all(np.diff(total, axis=0) <= 0.))
        self.assertTrue(np.all(reserve >= 0.))
        self.assertTrue(np.all(errors + .5 * reserve <= total))
        _, capture, capture_reserve = _continuation_bounds(errors, limits, "capture")
        np.testing.assert_array_equal(capture, np.maximum(nominal, limits))
        np.testing.assert_array_equal(capture_reserve, np.zeros(4))
        with self.assertRaises(ValueError):
            _continuation_bounds(errors, limits * .001, "alignment")

    def test_both_spent_second_command_boundaries_admit_static_proposals_without_history_reset(self):
        for side in ("LF", "RF"):
            with self.subTest(side=side):
                case = self.case(side)
                _, record, state, _, spec, plan = case
                raw = record["moves"][0]["underlying_result"]
                terminal = raw["terminal_observation"]
                old = terminal["path_tracking"]["rejected_proposal"]["metadata"]["fixed_contact_reference_residuals"]["LEFT_FOOT"]
                self.assertGreater(old["rotation_rad"], old["rotation_limit_rad"])
                self.assertAlmostEqual(old["rotation_rad"] - old["rotation_limit_rad"], 2.407514111865e-6, places=15)
                first = self.sample(case, state, 1, record["literal_after_source"]["qpos"])
                self.assertTrue(first.feasible, first.failure)
                np.testing.assert_array_equal(first.q_ref, terminal["q_ref"])
                np.testing.assert_array_equal(first.qd_ref, terminal["qd_ref"])
                second = self.sample(case, first.governor_state, 2, terminal["qpos"])
                self.assertTrue(second.feasible, second.failure)
                self.assertEqual(second.governor_state.accepted_index, 2)
                self.assertEqual(second.governor_state.foot_anchors, state.foot_anchors)
                self.assertIs(second.governor_state.continuation_plan, plan)
                for foot in state.foot_anchors:
                    task = second.metadata["raw_root_reference_residuals"][foot.value]
                    self.assertLessEqual(task["position_limit_m"], spec.landing_position_limit_m)
                    self.assertLessEqual(task["rotation_limit_rad"], spec.landing_rotation_limit_rad)
                    self.assertLess(task["position_m"], task["position_limit_m"])
                    self.assertLess(task["rotation_rad"], task["rotation_limit_rad"])
                    self.assertEqual(plan.residual_envelopes[-1][foot]["position_limit_m"], .00025)
                    self.assertEqual(plan.residual_envelopes[-1][foot]["rotation_limit_rad"], .001)
                self.assertFalse(second.metadata["native_execution"] or second.metadata["continuous_physical_certified"])
                self.assertEqual(record["native_steps"], 2001)  # Original outcome is not rewritten.

    def test_excess_online_task_error_rejects_without_adopting_the_proposal(self):
        case = self.case("LF")
        _, record, state, _, _, _ = case
        first = self.sample(case, state, 1, record["literal_after_source"]["qpos"])
        self.assertTrue(first.feasible, first.failure)
        measured = np.asarray(record["literal_end"]["qpos"]).copy()
        mujoco.mju_quatIntegrate(measured[3:7], np.array((0., 0., .003)), 1.)
        rejected = self.sample(case, first.governor_state, 2, measured)
        self.assertFalse(rejected.feasible)
        self.assertEqual(rejected.failure["stage"], "residual")
        self.assertIn("original-target", rejected.reason)
        self.assertIs(rejected.governor_state, first.governor_state)
        self.assertEqual((rejected.q_ref, rejected.qd_ref), ((), ()))

    def test_reserve_forgery_is_not_an_execution_permission(self):
        case = self.case("LF")
        _, record, state, _, _, plan = case
        envelopes = [dict(row) for row in plan.residual_envelopes]
        envelopes[1][Limb.LEFT_FOOT] = {**envelopes[1][Limb.LEFT_FOOT], "rotation_tracking_reserve_rad": .01}
        forged = replace(plan, residual_envelopes=envelopes)
        rejected = self.sample(case, state, 1, record["literal_after_source"]["qpos"], plan=forged)
        self.assertFalse(rejected.feasible)
        self.assertEqual(rejected.failure["stage"], "continuation_binding")
        self.assertIs(rejected.governor_state, state)
