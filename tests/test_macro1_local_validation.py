"""Pure fake-clock macro-budget tests; never imports native/application code."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import macro1_local_validation as macro


class MacroBudgetTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=macro.ROOT / "outputs", prefix="macro-budget-test-")
        self.root = Path(self.folder.name)
        (self.root / "authorization.md").write_text("TEST_ONLY: no native authorization")
        self.now = 100.
        macro.campaign.write_json(self.root / "ledger.json", dict(limits=macro.LIMITS,
            authorization_sha256=macro.campaign.file_sha(self.root / "authorization.md"), boot_id=macro.campaign.boot_id(),
            expensive_worker_seconds=0., conservative_outer_deadline_monotonic_s=100000., native_spent=0,
            native_reserved=0, active=None, validations=[], peak_process_tree_rss_bytes=0))
        self.budget = macro.MacroBudget(self.root, clock=lambda: self.now, sampler=lambda: 1000)
        self.producer = patch.object(macro.campaign, "committed_producer", return_value="test-source")
        self.producer.start()

    def tearDown(self):
        self.producer.stop()
        self.folder.cleanup()

    def test_global_reservation_is_persistent_before_any_dispatch(self):
        self.budget.begin("native_campaign", "one", 2, "TEST_ONLY")
        stored = macro.campaign.read_receipt(self.root / "ledger.json")
        self.assertEqual(stored["native_reserved"], 2)
        with self.assertRaises(ValueError):
            macro.MacroBudget(self.root).begin("native_campaign", "two", 1, "TEST_ONLY")

    def test_overlapping_worker_time_is_charged_without_nested_episode_double_count(self):
        self.budget.begin("native_campaign", "one", 1, "TEST_ONLY")
        self.now += 5.
        self.budget.tick()
        self.budget.workers.update(a={}, b={})
        self.now += 7.
        self.budget.tick()
        self.budget.workers.clear()
        self.budget.finish(spent=1, status="test")
        self.assertEqual(self.budget.ledger["expensive_worker_seconds"], 19.)
        self.assertEqual(self.budget.ledger["native_spent"], 1)

    def test_uncertain_dispatch_burns_reservation_and_cannot_reset_twenty_limit(self):
        self.budget.ledger["native_spent"] = 19
        with self.assertRaises(ValueError):
            self.budget.begin("native_campaign", "two", 2, "TEST_ONLY")
        self.budget.begin("native_campaign", "one", 1, "TEST_ONLY")
        self.budget.finish(spent=1, status="uncertain")
        self.assertEqual(self.budget.ledger["state"], "exhausted")
        with self.assertRaises(ValueError):
            self.budget.begin("native_campaign", "three", 1, "TEST_ONLY")

    def test_interruption_keeps_unpersisted_active_time_chargeable(self):
        self.budget.begin("native_campaign", "one", 1, "TEST_ONLY")
        self.now += 25.
        recovered = macro.MacroBudget(self.root, clock=lambda: self.now, sampler=lambda: 1)
        recovered.tick()
        self.assertEqual(recovered.ledger["expensive_worker_seconds"], 25.)

    def test_resource_violation_is_sticky_and_does_not_invent_rss(self):
        self.budget.sampler = lambda: macro.LIMITS["process_tree_rss_bytes"] + 1
        with self.assertRaises(RuntimeError):
            self.budget.sample()
        self.budget.sampler = lambda: 100
        with self.assertRaises(RuntimeError):
            self.budget.sample()

    def test_duplicate_identity_cannot_be_relaunched(self):
        self.budget.begin("native_campaign", "same", 1, "TEST_ONLY")
        self.budget.finish(spent=1, status="test")
        with self.assertRaises(ValueError):
            self.budget.begin("native_campaign", "same", 1, "TEST_ONLY")

    def test_job_renaming_is_not_a_new_same_controller_experiment(self):
        first = dict(id="a", profile=dict(name="label", grip_capacity=850.), fixture="bench_lf", requires_success=[])
        second = {**first, "id": "renamed", "profile": dict(name="other label", grip_capacity=850.)}
        self.assertEqual(macro.fingerprint("controller", first), macro.fingerprint("controller", second))
        self.assertNotEqual(macro.fingerprint("new-controller", first), macro.fingerprint("controller", first))

    def test_budget_configuration_and_authorization_are_not_mutable_grants(self):
        (self.root / "authorization.md").write_text("changed")
        with self.assertRaises(ValueError):
            macro.MacroBudget(self.root)
