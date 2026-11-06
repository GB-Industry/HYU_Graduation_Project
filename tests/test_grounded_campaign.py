"""Fresh campaign atomic accounting only; no backend or real account dispatch."""
import json
import os
from pathlib import Path
import sys
import sqlite3
import tempfile
import unittest
from scripts.grounded_campaign import Supervisor,AUTH
from scripts import gpu_budget as gpu


class GroundedCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir="/tmp/opencode");self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);sentinel=self.root/"old";sentinel.write_text("preserve immutable old halt")
        parent=self.root/"parent.json";parent.write_text(json.dumps({"old_account_sha256":{str(sentinel):gpu.base.sha(sentinel)}}))
        rules=json.loads(AUTH.read_text())|dict(unit_test_only=True,inherit_inventory=str(parent),inherit_inventory_sha256=gpu.base.sha(parent),
            old_account_sha256={str(parent):gpu.base.sha(parent)})
        self.auth=self.root/"authorization.json";self.auth.write_text(json.dumps(rules));self.s=Supervisor(self.root/"runs",self.auth)

    def test_twelve_nonrefundable_qualification_slots_do_not_block_training(self):
        for _ in range(12):self.s.cancel(self.s.reserve(dict(mode="native_qual"),8)["id"])
        with self.assertRaisesRegex(RuntimeError,"qualification slots"):self.s.reserve(dict(mode="native_qual"),8)
        job=self.s.reserve(dict(mode="native_hl"),8);self.s.cancel(job["id"])
        self.assertEqual(self.s.status()["episode_slots_spent"],13)

    def test_stage_and_aggregate_caps_and_Native_cleanup_limit(self):
        self.s.rules["stage_runtime_s"]["native_qual"]=7
        with self.assertRaisesRegex(RuntimeError,"stage"):self.s.reserve(dict(mode="native_qual"),8)
        with self.assertRaises(ValueError):self.s.reserve(dict(mode="native_qual"),901)
        with self.assertRaises(ValueError):self.s.reserve(dict(mode="native_hl"),901)
        with self.assertRaises(ValueError):self.s.reserve(dict(mode="native_qual",episodes=2),8)

    def test_late_halt_cannot_launch_reserved_worker(self):
        a=self.s.reserve(dict(mode="native_qual"),8);self.s.close(a["id"],"failed",verified_end=True)
        b=self.s.reserve(dict(mode="gpu_conformance"),8);self.s.record_resource_failure(a["id"],MemoryError("synthetic stop"))
        with self.assertRaisesRegex(RuntimeError,"halted"):self.s.execute(b,[sys.executable,"-B","-c","raise AssertionError('never launch')"])
        self.s.cancel(b["id"])

    def test_monitor_uses_the_exact_new_account_and_training_does_not_use_old_worker(self):
        command=self.s.watcher_command("synthetic")
        self.assertIn(str(self.s.directory),command);self.assertIn(str(self.auth),command)
        job=self.s.reserve(dict(mode="native_qual"),8)
        self.assertIn("grounded_campaign.py",self.s.command(job)[2]);self.s.cancel(job["id"])
        self.s.verify_old_accounts()

    def test_linked_ledgers_rejected_before_any_SQLite_write(self):
        for link in ("symbolic","hard"):
            directory=self.root/link;directory.mkdir();old=self.root/(link+"-closed.sqlite3")
            with sqlite3.connect(old) as db:db.execute("CREATE TABLE sealed(value TEXT)")
            before=gpu.base.sha(old);ledger=directory/"ledger.sqlite3"
            if link=="hard":os.link(old,ledger)
            else:ledger.symlink_to(old)
            s=Supervisor(directory,self.auth)
            with self.assertRaisesRegex(ValueError,"Aliased"):s.status()
            self.assertEqual(gpu.base.sha(old),before)


if __name__=="__main__":unittest.main()
