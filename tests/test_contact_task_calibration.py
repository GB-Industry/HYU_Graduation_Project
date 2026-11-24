"""Pure calibration transfer and strict edge-factory regression tests."""
from copy import deepcopy
import hashlib
import subprocess
import unittest
from unittest.mock import patch

from scripts import contact_task_worker as w
from scripts import research_import as epochs
from tests import test_contact_task_adoption as adoption_tests
from tests import test_contact_task_layout as layout_tests


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.h = adoption_tests.AdoptionTests()
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)
        self.contact = w._pure().contact
        self.diagnostic, self.references = adoption_tests.adoption.evidence(self.h.supervisor)
        self.layout = layout_tests.ContactTaskLayoutTests()
        self.layout.setUp()
        self.addCleanup(self.layout.doCleanups)

    def test_archived_physical_epoch_pins_match_without_overwriting_historical_maps(self):
        for name, digest in epochs.CURRENT_REVIEWED_BRIDGES.items():
            if name in w._physical_sources():
                data = subprocess.check_output(["git", "show", "273ec7d:" + name], cwd=w.ROOT)
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
        self.assertEqual(epochs.REVIEWED_TARGET_BRIDGES["src/boulder_v1/contact_task_stance.py"],
            "2e157e0a887993ac6e68e1b5f2fc5da27493d425e28071e67e31aba92d54ee67")
        self.assertNotEqual(epochs.REVIEWED_REACH_CLEARANCE_BRIDGES["src/boulder_v1/contact_task_stance.py"],
            epochs.REVIEWED_REACH_TRACKING_BRIDGES["src/boulder_v1/contact_task_stance.py"])

    def test_only_exact_registered_parent_XML_delta_all_starts_no_qualification(self):
        for identity in ("hand_lateral", "validation_support"):
            parent = self.layout.fake_author(dict(layout_id=identity)).bank
            child = self.contact.transfer_bank(parent, parent_job="a"*32, parent_bank_sha256="b"*64,
                diagnostic=self.diagnostic, references=self.references)
            self.contact.preflight(child)
            self.assertEqual(child["starts"], parent["starts"])
            self.assertEqual(child["layout"], parent["layout"])
            self.assertFalse(child["training_gate"])
            self.assertFalse(child["contact_adoption"]["inherited_qualification"])
            self.assertEqual(child["fixture_metadata"]["mjcf_xml"].replace("impratio='100' ", "", 1),
                parent["fixture_metadata"]["mjcf_xml"])
            changed = deepcopy(child)
            changed["fixture_metadata"]["mjcf_xml"] += " "
            with self.assertRaises(ValueError):
                self.contact.preflight(changed)
        for identity in ("movement_anchor", "test_support", "unknown"):
            parent = deepcopy(self.h.bank)
            parent["layout"]["id"] = identity
            with self.assertRaises(ValueError):
                self.contact.transfer_bank(parent, parent_job="a"*32, parent_bank_sha256="b"*64,
                    diagnostic=self.diagnostic, references=self.references)

    def test_edge_source_factory_routes_only_explicit_adoption_and_keeps_original(self):
        edge = w._pure().edge
        adopted = self.contact.adopt_bank(self.diagnostic, self.references)
        with patch.object(self.contact, "make_fixture", return_value="contact") as calibrated, \
                patch.object(edge.layout, "make_fixture", return_value="ordinary") as ordinary:
            self.assertEqual(edge._source_fixture(adopted), "contact")
            calibrated.assert_called_once_with(adopted, None)
            self.assertEqual(edge._source_fixture(self.h.bank), "ordinary")
            ordinary.assert_called_once_with(self.h.bank, None)
            with self.assertRaises(ValueError):
                edge._source_fixture(self.diagnostic)


if __name__ == "__main__":
    unittest.main()
