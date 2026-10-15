"""Synthetic mask/gate tests only; these fixtures are never native evidence."""
from collections import Counter
import copy
import unittest
from unittest.mock import patch

from scripts import audit_pilot_masks as audit


def fixture():
    cases, records = [], []
    for capacity, name in ((850., "strong"), (425., "weak_slow"), (425., "weak_fast")):
        for task in ("symmetric", "left_grip_easy", "right_grip_easy"):
            case = {"name": f"{name}/{task}", "profile_key": name, "task_key": task,
                    "profile": {"grip_capacity": capacity}}
            cases.append(case)
            for route in audit.ROUTES:
                failed = capacity == 425. and (task, route) in (("left_grip_easy", "A"), ("right_grip_easy", "B"))
                decisions = [{"structural_mask_count": 3, "allowed_actions": [{"index": i} for i in range(3)],
                    "requested_reference_admissible": True, "forced_singleton": False, "requested_action": {"index": 0},
                    "info": {"status": "CONTROL_FAILURE" if failed and i == 2 else "SUCCESS"}} for i in range(3)]
                records.append({"kind": "FRESH_NATIVE_MASK_AUDIT", "scope_case": case["name"], "route": route,
                    "source_valid": True, "evidence_valid": True, "source_hashes_stable": True,
                    "goal_reached": not failed, "outcome": "SUPPORT_ADMISSION_ABORT_NOT_FALL" if failed else "GOAL",
                    "native_steps_including_source": 2000, "decisions": decisions})
    return cases, records


def set_count(decision, count):
    decision.update(structural_mask_count=count, allowed_actions=[{"index": i} for i in range(count)],
                    requested_reference_admissible=count > 0, forced_singleton=count == 1)


class MaskGateTests(unittest.TestCase):
    def test_nontrivial_bank_counts_choices_separately_from_known_goal_routes(self):
        cases, records = fixture()
        result = audit.analyze(records, cases)
        self.assertTrue(result["mask_nontriviality_passed"], result["gates"])
        self.assertTrue(result["reference_14_goals_4_weak_asymmetric_aborts_preserved"])
        self.assertEqual(result["native_goal_count"], 14)
        self.assertEqual(result["route_goal_counts"], {"A": 7, "B": 7})
        self.assertEqual(result["statistics"]["decisions"], 54)
        self.assertEqual(result["statistics"]["success_decisions"], 50)
        self.assertEqual(result["statistics"]["reference_forced"], 0)
        self.assertEqual(result["statistics"]["fraction_multi"], 1.)
        self.assertEqual(Counter(c["choice_interpretation"] for c in result["cells"]), {
            "MIRROR_SYMMETRIC_TIE": 3, "CAPABILITY_SENSITIVE_WRONG_ROUTE_ABORT": 4,
            "BOTH_ROUTES_SUCCEED_ASYMMETRIC_TASK": 2})
        self.assertFalse(result["global_feasibility_claim"] or result["training_started"] or result["training_authorized"])

    def test_singleton_routes_with_fourteen_goals_still_fail_nontriviality(self):
        cases, records = fixture()
        for record in records:
            for decision in record["decisions"]:
                set_count(decision, 1)
        result = audit.analyze(records, cases)
        self.assertTrue(result["gates"]["each_cell_has_native_goal"])
        self.assertTrue(result["stop_for_nearly_all_success_singleton"])
        self.assertFalse(result["mask_nontriviality_passed"])
        self.assertEqual(result["statistics"]["reference_forced"], 54)

    def test_ninety_percent_success_singleton_threshold_is_inclusive(self):
        cases, records = fixture()
        successes = [d for r in records for d in r["decisions"] if d["info"]["status"] == "SUCCESS"]
        for decision in successes[:44]:
            set_count(decision, 1)
        self.assertFalse(audit.analyze(records, cases)["stop_for_nearly_all_success_singleton"])
        set_count(successes[44], 1)
        self.assertTrue(audit.analyze(records, cases)["stop_for_nearly_all_success_singleton"])

    def test_half_multi_required_in_every_cell_not_only_overall(self):
        cases, records = fixture()
        for decision in records[0]["decisions"]:
            set_count(decision, 1)
        result = audit.analyze(records, cases)
        self.assertTrue(result["gates"]["multiple_choices_each_cell_gte_half"])
        set_count(records[1]["decisions"][0], 1)
        result = audit.analyze(records, cases)
        self.assertTrue(result["gates"]["multiple_choices_overall_gte_half"])
        self.assertFalse(result["gates"]["multiple_choices_each_cell_gte_half"])

    def test_empty_mask_is_not_an_unforced_choice_and_fails_closed(self):
        cases, records = fixture()
        set_count(records[0]["decisions"][0], 0)
        result = audit.analyze(records, cases)
        self.assertFalse(result["mask_nontriviality_passed"])
        self.assertFalse(result["gates"]["no_empty_actual_decision_masks"])
        self.assertEqual(result["statistics"]["empty_decisions"], 1)
        self.assertEqual(result["statistics"]["reference_rejected"], 1)
        self.assertEqual(result["statistics"]["reference_forced"], 0)

    def test_admissibility_singleton_and_count_must_match_explicit_actions(self):
        for mutate in (lambda d: d.update(structural_mask_count=8),
                       lambda d: d.update(forced_singleton=True),
                       lambda d: d.update(requested_reference_admissible=False),
                       lambda d: d["allowed_actions"].append({"index": 0})):
            cases, records = fixture()
            mutate(records[0]["decisions"][0])
            self.assertFalse(audit.analyze(records, cases)["gates"]["mask_accounting_consistent"])

    def test_missing_duplicate_stale_invalid_or_replayed_evidence_cannot_pass(self):
        for mutate in (lambda r: r.pop(), lambda r: r.__setitem__(1, copy.deepcopy(r[0])),
                       lambda r: r[0].update(source_valid=False), lambda r: r[0].update(evidence_valid=False),
                       lambda r: r[0].update(source_hashes_stable=False),
                       lambda r: r[0].update(kind="REPLAY"),
                       lambda r: r[0].update(native_steps_including_source=1000)):
            cases, records = fixture()
            mutate(records)
            self.assertFalse(audit.analyze(records, cases)["mask_nontriviality_passed"])

    def test_goal_each_cell_not_just_aggregate_count(self):
        cases, records = fixture()
        records[0]["goal_reached"] = records[1]["goal_reached"] = False
        result = audit.analyze(records, cases)
        self.assertFalse(result["gates"]["each_cell_has_native_goal"])

    def test_no_decisions_or_no_success_has_no_vacuous_pass(self):
        self.assertFalse(audit.analyze([], fixture()[0])["mask_nontriviality_passed"])
        cases, records = fixture()
        for record in records:
            record["decisions"] = []
        self.assertFalse(audit.analyze(records, cases)["mask_nontriviality_passed"])
        cases, records = fixture()
        for record in records:
            for decision in record["decisions"]:
                decision["info"]["status"] = "BOUNDED_CANDIDATE_SET_EXHAUSTED"
        self.assertFalse(audit.analyze(records, cases)["gates"]["not_nearly_all_success_singleton"])

    def test_freeze_rejects_source_or_owned_file_change(self):
        freeze = {"source_hashes": {"src/native.py": "frozen"},
                  "owned_file_hashes": {"tests/test_pilot_masks.py": "tested"}}
        with patch.object(audit, "source_hashes", return_value=freeze["source_hashes"]) as source, \
                patch.object(audit, "owned_hashes", return_value=freeze["owned_file_hashes"]) as own:
            self.assertTrue(audit.freeze_matches(freeze))
            source.return_value = {"src/native.py": "changed"}
            self.assertFalse(audit.freeze_matches(freeze))
            source.return_value = freeze["source_hashes"]
            own.return_value = {"tests/test_pilot_masks.py": "changed"}
            self.assertFalse(audit.freeze_matches(freeze))


class OutcomeTests(unittest.TestCase):
    def test_structural_and_local_rejections_are_not_falls(self):
        for status, expected in (("INVALID_ACTION", "STRUCTURAL_REJECTION_NOT_FALL"),
                                 ("BOUNDED_CANDIDATE_SET_EXHAUSTED", "LOCAL_REFERENCE_REJECTION_NOT_FALL")):
            self.assertEqual(audit.outcome({"status": status, "physical_failure": False}, 0), expected)

    def test_support_abort_is_not_rupture_or_fall_even_with_native_failure_flag(self):
        info = {"status": "CONTROL_FAILURE", "physical_failure": True}
        self.assertEqual(audit.outcome(info, 100, [{"reason": "capacity"}]), "SUPPORT_ADMISSION_ABORT_NOT_FALL")
        self.assertEqual(audit.outcome(info, 100, [{"reason": "capacity"}], [{"released": True}]), "PHYSICAL_ABORT")
        self.assertEqual(audit.outcome({"status": "NONFINITE_STATE", "physical_failure": True}, 1), "NUMERICAL_ABORT")

    def test_success_status_is_not_automatically_a_goal(self):
        self.assertEqual(audit.outcome({"status": "SUCCESS", "transfer_success": True}, 100), "SUCCESS")
        self.assertEqual(audit.outcome({"status": "SUCCESS", "goal_reached": True}, 100), "GOAL")


if __name__ == "__main__":
    unittest.main()
