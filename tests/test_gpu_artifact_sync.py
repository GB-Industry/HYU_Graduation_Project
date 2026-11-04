"""Command construction and synthetic stopped snapshots; no network or native use."""
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from scripts import sync_gpu_artifacts as sync


class ArtifactSyncTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.output=self.root/"outputs"; self.output.mkdir()
        self.known=self.root/"known_hosts"; self.known.write_text("synthetic fixture, not an actual trusted key")

    def test_pull_only_dry_run_and_strict_host_key_with_allowlist(self):
        with patch.object(sync,"ROOT",self.root):
            command=sync.pull_command("research@example.test","/artifacts/account",self.output/"download",self.known)
            self.assertIn("--dry-run",command); self.assertIn("StrictHostKeyChecking=yes",command[command.index("-e")+1])
            self.assertEqual(command[-2],"research@example.test:/artifacts/account/")
            self.assertEqual(command[-1],str(self.output/"download")+"/")
            self.assertIn("--exclude=*",command); self.assertIn("--no-links",command)
            self.assertNotIn("--delete",command)
            executed=sync.pull_command("research@example.test","/artifacts/account",self.output/"download",self.known,True)
            self.assertNotIn("--dry-run",executed)

    def test_bad_host_remote_root_existing_destination_and_unverified_key_rejected(self):
        with patch.object(sync,"ROOT",self.root):
            for host,source,dest,key in (("-oProxyCommand=bad","/artifacts/a",self.output/"new",self.known),
                    ("u@h","/",self.output/"new",self.known),("u@h","/a/../b",self.output/"new",self.known),
                    ("u@h","/artifacts/a",self.output,self.known),("u@h","/artifacts/a",self.root/"outside",self.known),
                    ("u@h","/artifacts/a",self.output/"new",self.root/"missing")):
                with self.assertRaises(ValueError): sync.pull_command(host,source,dest,key)

    def test_snapshot_hashes_closed_states_and_tampering(self):
        identity="a"*32; jobdir=self.output/identity; jobdir.mkdir()
        file=jobdir/"failure.json"; file.write_text('{"synthetic_failure":true}')
        job=dict(id=identity,state="failed",details=dict(files={"failure.json":hashlib.sha256(file.read_bytes()).hexdigest()}))
        with sqlite3.connect(self.output/"ledger.sqlite3") as db:
            db.execute("CREATE TABLE jobs(payload TEXT)"); db.execute("INSERT INTO jobs VALUES(?)",(json.dumps(job),))
        self.assertEqual(sync.verify_snapshot(self.output)["verified_files"],1)
        file.write_text("tampered")
        with self.assertRaisesRegex(ValueError,"hash mismatch"): sync.verify_snapshot(self.output)
        job["state"]="running"
        with sqlite3.connect(self.output/"ledger.sqlite3") as db: db.execute("UPDATE jobs SET payload=?",(json.dumps(job),))
        with self.assertRaisesRegex(ValueError,"stopped account"): sync.verify_snapshot(self.output)


if __name__=="__main__": unittest.main()
