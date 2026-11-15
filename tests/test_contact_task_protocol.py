"""Real CPU CLI/worker/guardian protocol tests; only /tmp/opencode SQL.

Run: .venv/bin/python -B tests/test_contact_task_protocol.py
No engine, device, real authority, manual success receipt, or fake WorkerBudget.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import importlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
from threading import Event
import time
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import autonomous_contact_task_campaign as campaign
from scripts import contact_task_protocol_probe as probe

stage, long, contact = campaign.stage, campaign.long, campaign.contact


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.history = self.root/"history.sqlite3"
        self.history.write_bytes(b"Inert history sentinel. Never SQL, never executed.\n")
        self.history_bytes = self.history.read_bytes()
        self.directory, self.auth = self.root/"runs", self.root/"authorization.json"
        self.rules = campaign.RESOURCE_AUTHORITY | dict(authorization_id=campaign.AUTH_ID,
            worker_module=campaign.Supervisor.worker_module, quota_contract=campaign.QUOTA_CONTRACT,
            quota_version=1, quota_formula=campaign.QUOTA_FORMULA, config_defaults=campaign.CONFIG_DEFAULTS,
            observation_contract=campaign.OBSERVATION_CONTRACT, unit_test_only=True,
            approval=dict(by="user", approved=True, evidence="Temporary CPU protocol fixture, NOT real authority"),
            native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
            bc_authorized=False, cloud_authorized=False, push_authorized=False, merge_authorized=False, cost_usd=0,
            old_account_sha256={str(self.history): stage.base.sha(self.history)},
            protocol_probe=probe.PROTOCOL, protocol_sources=probe.source_binding(), protocol_capacity=probe.CAPACITY)
        stage.write_json(self.auth, self.rules)
        self.s = probe.SyntheticAuthority(self.directory, self.auth)
        self.addCleanup(self.assert_history)

    def assert_history(self):
        self.assertEqual(self.history.read_bytes(), self.history_bytes)

    def command(self, case="parent", cap=20, **config):
        return [sys.executable, "-B", str(campaign.SCRIPT), "--run",
            json.dumps(dict(protocol_case=case, updates=2) | config), "--synthetic-protocol",
            "--directory", str(self.directory), "--authorization", str(self.auth), "--runtime-cap-s", str(cap)]

    def run_cli(self, case="parent", expected=0, **config):
        result = subprocess.run(self.command(case, **config), capture_output=True, text=True, timeout=45)
        if result.returncode != expected:
            try:
                final = json.loads(result.stdout)
                diagnostic = json.dumps(final.get("details")) + (Path(final["output"])/"worker.log").read_text()
            except (OSError, ValueError, KeyError):
                diagnostic = result.stdout
            self.fail(f"CLI {result.returncode} != {expected}: " + diagnostic + result.stderr)
        job = json.loads(result.stdout)
        self.assertEqual(job, self.s.get(job["id"]))
        self.assertFalse(self.s.members(job, exhaustive=True))
        self.assertGreater(job["charged_runtime_s"], 0)
        self.assertLess(job["charged_runtime_s"], job["runtime_cap_s"])
        self.assertEqual(stage.read_json(Path(job["output"])/"supervisor.json"), job)
        self.assertEqual(stage.read_json(Path(job["output"])/"body.json")["parent"], job["owner_pid"])
        self.assertTrue(stage.read_json(Path(job["output"])/"body.json")["guards_installed"])
        return job

    def wait_for_body(self, launcher):
        deadline = time.monotonic()+20
        while time.monotonic() < deadline:
            if launcher.poll() is not None:
                out, err = launcher.communicate()
                self.fail("Launcher exited before proof/body: " + out + err)
            if (self.directory/"ledger.sqlite3").exists():
                jobs = self.s.status()["jobs"]
                if jobs:
                    job = self.s.get(jobs[-1]["id"])
                    if job.get("watchdog_ready") and (Path(job["output"])/"body.json").exists():
                        return job
            time.sleep(.03)
        self.fail("Real worker/guardian startup timed out")

    def test_identity_exact_contract_and_inherited_lifecycle(self):
        self.assertEqual(campaign.AUTH_ID, "macro2-autonomous-task-support-v2")
        self.assertEqual(campaign.AUTH, ROOT/"configs/macro2_autonomous_task_support_authorization_v2.json")
        self.assertEqual(campaign.RUNS, ROOT/"outputs/macro2-autonomous-task-support-v2")
        self.assertEqual(campaign.Supervisor.worker_module, "scripts.autonomous_contact_task_worker")
        self.assertTrue(issubclass(campaign.Supervisor, long.Supervisor))
        self.assertIs(campaign.Supervisor.validate_config, contact.Supervisor.validate_config)
        self.assertIs(campaign.Supervisor.quota, contact.Supervisor.quota)
        for name in ("execute", "watch", "cleanup", "close", "db", "members", "get", "status", "live_integrity",
                "_validate_job", "integrity", "record_hard_stop", "usage", "finish"):
            self.assertIs(getattr(probe.SyntheticAuthority, name), getattr(long.Supervisor, name), name)
        self.assertEqual(self.s.worker_startup_deadline_s, 15.)
        self.assertIs(self.s.connection_factory, long.LongBoundedConnection)
        self.assertEqual(stage.SQLITE_TIMEOUT_S, .75)
        self.assertEqual(long.SQLITE_BUSY_DEADLINE_S, 3.)
        self.assertEqual(self.s.rules["cleanup_reserve_s"], 5)
        self.assertEqual(self.s.rules["max_application_processes"], 2)
        self.assertFalse(self.directory.exists())
        plain = campaign.Supervisor(self.directory, self.auth)
        c = plain.validate_config({})
        job = dict(config=c, output=str(self.root/"not-created"))
        self.assertEqual(plain.command(job), [str(stage.RUNTIME), "-B", str(campaign.SCRIPT),
            "--worker", str(self.root/"not-created/request.json")])
        with self.assertRaises(ValueError):
            plain.validate_config(dict(protocol_case="parent"))
        with self.assertRaisesRegex(ValueError, "temporary SyntheticAuthority"):
            probe.dispatch(self.root/"not-a-request.json", plain)
        self.assertFalse(self.directory.exists())

    def test_bad_new_authority_rejected_before_existing_account_inspection(self):
        # A nonempty fake account would raise HardViolation if _account ran first.
        self.directory.mkdir()
        (self.directory/"untouched").write_bytes(b"not a ledger")
        changes = [("authorization_id", contact.AUTH_ID), ("worker_module", "scripts.contact_task_worker"),
            ("quota_contract", "other"), ("quota_version", True), ("quota_version", 2),
            ("quota_formula", {}), ("config_defaults", {}), ("observation_contract", dict(size=628))]
        changes += [(key, None if value is not None else 1) for key, value in campaign.RESOURCE_AUTHORITY.items()]
        for index, (key, value) in enumerate(changes):
            path = self.root/f"invalid-{index}.json"
            stage.write_json(path, self.rules | {key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                campaign.Supervisor(self.directory, path)
        self.assertEqual((self.directory/"untouched").read_bytes(), b"not a ledger")
        self.assertFalse((self.directory/"ledger.sqlite3").exists())

    def test_synthetic_authority_paths_sources_selectors_and_backend_SQL_fences(self):
        for value in (False, 1, None):
            path = self.root/f"unit-{value}.json"
            stage.write_json(path, self.rules | dict(unit_test_only=value))
            with self.assertRaises(ValueError):
                probe.SyntheticAuthority(self.directory, path)
        for key, value in (("protocol_probe", "other"), ("protocol_sources", {}), ("protocol_capacity", "nvidia-smi")):
            path = self.root/(key+".json")
            stage.write_json(path, self.rules | {key: value})
            with self.assertRaises(ValueError):
                probe.SyntheticAuthority(self.directory, path)
        with self.assertRaises(ValueError):
            probe.SyntheticAuthority(campaign.RUNS, self.auth)
        rejected = subprocess.run([sys.executable, "-B", str(campaign.SCRIPT), "--watch", "a"*32,
            "--synthetic-protocol", "--directory", str(campaign.RUNS), "--authorization", str(self.auth),
            "--owned", "{}"], capture_output=True, text=True, timeout=10)
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("requires canonical /tmp/opencode paths", rejected.stderr)
        for c in (dict(protocol_case="unknown"), dict(protocol_case=[]), dict(protocol_case="parent", module="os"),
                dict(protocol_case="parent", command=["true"]), dict(protocol_case="parent", source_path="x"),
                dict(protocol_case="child_reads_parent"), dict(protocol_case="parent", mode="native_qual")):
            with self.subTest(config=c), self.assertRaises(ValueError):
                self.s.validate_config(c)
        for name in ("mujoco", "jax", "torch", "boulder_v1", "scripts.autonomous_contact_task_worker"):
            with self.subTest(module=name), self.assertRaises(RuntimeError):
                importlib.import_module(name)
            with self.assertRaises(RuntimeError):
                __import__(name)
        for database in (":memory:", "/tmp/outside-protocol.sqlite3", "file:///etc/passwd?mode=ro",
                "file:/tmp/opencode/../outside.sqlite3?mode=ro"):
            with self.subTest(database=database), self.assertRaises(RuntimeError):
                sqlite3.connect(database, uri=database.startswith("file:"))
        with self.assertRaises(RuntimeError):
            subprocess.run([sys.executable, "-c", "pass"], check=True)
        self.assertFalse(self.directory.exists())

    def test_real_cli_parent_then_child_uses_current_sealed_producer_helper(self):
        parent = self.run_cli()
        output = Path(parent["output"])
        self.assertEqual(parent["state"], "succeeded")
        self.assertFalse(parent["details"]["hard_limit"])
        self.assertTrue(parent["watchdog_ready"])
        self.assertEqual(parent["actual_resources"], stage.ZERO | dict(optimizer_updates=2))
        self.assertEqual(parent["actual_resources"], parent["details"]["actual_resources"])
        self.assertEqual(parent["sources"], stage.source_inventory())
        required = {"scripts/autonomous_contact_task_campaign.py", "scripts/contact_task_protocol_probe.py",
            "tests/test_contact_task_protocol.py"}
        self.assertTrue(required <= parent["sources"].keys())
        with zipfile.ZipFile(output/"source.zip") as archive:
            self.assertEqual(set(archive.namelist()), set(parent["sources"]))
            for name, digest in parent["sources"].items():
                self.assertEqual(stage.hashlib.sha256(archive.read(name)).hexdigest(), digest)
        self.assertEqual(stage.read_json(output/"sourcezip.json")["sources"], parent["sources"])
        from scripts.contact_task_worker import _producer
        self.assertEqual(_producer(self.s, parent["id"], ("pose_opt",), ("opaque.json",)), parent)
        # This LIVE guard is deliberately invalid for sealed parents, since the
        # genuine launcher has now created its own supervisor.json receipt.
        with self.assertRaisesRegex(stage.HardViolation, "precreate supervisor.json"):
            self.s.integrity(parent)
        self.assertIsNone(stage.stop_reason(self.directory))
        child = self.run_cli("child_reads_parent", bank_job=parent["id"])
        read = stage.read_json(Path(child["output"])/"parent-read.json")
        self.assertEqual(read, dict(parent=parent["id"], value=stage.read_json(output/"opaque.json")))
        self.assertEqual(child["state"], "succeeded")
        self.assertIsNone(self.s.status()["halt_reason"])
        self.assertNotIn("bank.json", parent["details"]["files"])
        self.assertNotIn("model.xml", parent["details"]["files"])
        status = subprocess.run(self.command()[:3] + ["--status", "--synthetic-protocol", "--directory",
            str(self.directory), "--authorization", str(self.auth)], capture_output=True, text=True, timeout=10)
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertEqual(len(json.loads(status.stdout)["jobs"]), 2)

    def test_scientific_failure_and_positive_exitcodes_preserve_failure_without_STOP(self):
        scientific = self.run_cli("scientific_failure", expected=1)
        self.assertEqual(scientific["state"], "failed")
        self.assertEqual(scientific["details"]["returncode"], 1)
        self.assertFalse(scientific["details"]["hard_limit"])
        result = stage.read_json(Path(scientific["output"])/"result.json")
        self.assertIs(result["complete"], False)
        self.assertEqual(result["actual_resources"], scientific["actual_resources"])
        for code in (7, 9):
            job = self.run_cli("exit"+str(code), expected=1)
            self.assertEqual(job["state"], "failed")
            self.assertEqual(job["details"]["returncode"], code)
            self.assertFalse(job["details"]["hard_limit"])
            self.assertEqual(stage.read_json(Path(job["output"])/"failure.json")["error"], "SystemExit: "+str(code))
            self.assertFalse((Path(job["output"])/"result.json").exists())
        self.assertIsNone(self.s.status()["halt_reason"])
        self.assertEqual(self.run_cli()["state"], "succeeded")

    def test_one_counter_excess_hard_STOP_no_later_marker(self):
        job = self.run_cli("quota_overrun", expected=1)
        output = Path(job["output"])
        self.assertEqual(stage.read_json(output/"quota-filled.json")["actual_resources"], job["quota"])
        # Hard cleanup may preempt finally, just as in physical dispatch. Any
        # persisted final counters must still agree with the last admitted work.
        if "actual_resources" in job:
            self.assertEqual(job["actual_resources"], job["quota"])
        self.assertTrue(job["details"]["hard_limit"])
        self.assertIn("quota/type violation", self.s.status()["halt_reason"])
        self.assertFalse((Path(job["output"])/"after-excess.json").exists())
        self.assertFalse((Path(job["output"])/"result.json").exists())
        first = (self.directory/"STOP.json").read_bytes()
        restarted = probe.SyntheticAuthority(self.directory, self.auth)
        restarted.record_hard_stop(job["id"], "later")
        self.assertEqual((self.directory/"STOP.json").read_bytes(), first)
        with self.assertRaises(RuntimeError):
            restarted.reserve(dict(protocol_case="parent"), 20)

    def test_illegal_current_launcher_receipt_hard_STOP_live_inventory(self):
        # execute cannot overwrite the deliberately illegal exclusive receipt.
        result = subprocess.run(self.command("bad_child_receipt"), capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 1)
        job = self.s.status()["jobs"][0]
        job = self.s.get(job["id"])
        self.assertEqual(job["state"], "failed")
        self.assertTrue(job["details"]["hard_limit"])
        self.assertIn("precreate supervisor.json", self.s.status()["halt_reason"])
        self.assertFalse(self.s.members(job, exhaustive=True))
        self.assertTrue(stage.read_json(Path(job["output"])/"supervisor.json")["illegal_worker_receipt"])
        self.assertFalse((Path(job["output"])/"result.json").exists())

    def test_request_tampering_fails_prebody(self):
        job = self.s.reserve(dict(protocol_case="parent", updates=2), 20)
        path = Path(job["output"])/"request.json"
        changed = stage.read_json(path)
        changed["config"]["protocol_case"] = "exit9"
        path.write_text(json.dumps(changed), encoding="ascii")
        with self.assertRaisesRegex(RuntimeError, "config"):
            self.s.execute(job)
        self.assertIn("prelaunch integrity failure", self.s.status()["halt_reason"])
        self.assertFalse((path.parent/"body.json").exists())
        self.assertFalse((path.parent/"worker.log").exists())
        self.s.cancel(job["id"])

    def test_source_zip_tampering_fails_prebody(self):
        job = self.s.reserve(dict(protocol_case="parent"), 20)
        output = Path(job["output"])
        (output/"source.zip").write_bytes(b"corrupt archive")
        with self.assertRaisesRegex(stage.HardViolation, "bundle changed"):
            self.s.execute(job)
        self.assertIsNotNone(self.s.status()["halt_reason"])
        self.assertFalse((output/"body.json").exists())
        self.assertFalse((output/"worker.log").exists())
        self.s.cancel(job["id"])

    def test_nonboolean_complete_is_hard_STOP_not_a_success_receipt(self):
        job = self.run_cli("invalid_complete", expected=1)
        self.assertTrue(job["details"]["hard_limit"])
        self.assertIn("boolean complete flag", self.s.status()["halt_reason"])
        self.assertFalse((Path(job["output"])/"result.json").exists())

    def test_result_receipt_is_exclusive_and_cannot_be_precreated_by_body(self):
        job = self.run_cli("precreate_result", expected=1)
        self.assertTrue(job["details"]["hard_limit"])
        self.assertIn("Result sealing unavailable", self.s.status()["halt_reason"])
        self.assertEqual(stage.read_json(Path(job["output"])/"result.json"), dict(illegal_worker_result=True))

    def test_noncanonical_worker_request_rejected_by_actual_CLI(self):
        job = self.s.reserve(dict(protocol_case="parent"), 20)
        path = self.root/"copied-request.json"
        path.write_bytes((Path(job["output"])/"request.json").read_bytes())
        cmd = self.s.command(job)
        cmd[4] = str(path)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Noncanonical CPU protocol request", self.s.status()["halt_reason"])
        self.assertFalse((Path(job["output"])/"body.json").exists())
        self.s.cancel(job["id"])

    def test_numeric_checkpoint_two_real_worker_process_handoff(self):
        first = self.run_cli("checkpoint", updates=3)
        second = self.run_cli("checkpoint", updates=4, checkpoint_job=first["id"], checkpoint="checkpoint")
        self.assertNotEqual((first["pid"], first["process_start"]), (second["pid"], second["process_start"]))
        for job, start, value in ((first, 0, 3), (second, 3, 7)):
            output = Path(job["output"])
            result = stage.read_json(output/"result.json")
            self.assertEqual((result["start_step"], result["value"]), (start, value))
            self.assertIs(result["complete"], True)
            self.assertEqual(job["actual_resources"]["optimizer_updates"], value-start)
            self.assertTrue({"checkpoint/manifest.json", "checkpoint/state.npz"} <= job["details"]["files"].keys())
            self.assertEqual(stage.read_json(output/"checkpoint/manifest.json")["step"], value)
        self.assertIsNone(self.s.status()["halt_reason"])

    def test_concurrent_real_get_status_and_guardian_heartbeat_advances(self):
        with subprocess.Popen(self.command("sleep"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as launcher:
            job = self.wait_for_body(launcher)
            first = job["watch_verified_clock"]
            done = Event()

            def poll():
                count, clocks = 0, []
                while not done.is_set():
                    self.assertIsNone(self.s.status()["halt_reason"])
                    clocks.append(self.s.get(job["id"])["watch_verified_clock"])
                    count += 1
                    done.wait(.01)
                return count, clocks

            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [pool.submit(poll) for _ in range(3)]
                try:
                    out, err = launcher.communicate(timeout=40)
                finally:
                    done.set()
                observations = [future.result(timeout=10) for future in futures]
            self.assertEqual(launcher.returncode, 0, out+err)
        final = self.s.get(job["id"])
        self.assertEqual(final["state"], "succeeded")
        self.assertGreater(final["watch_verified_clock"], first+.5)
        self.assertTrue(all(count > 5 for count, _ in observations), observations)
        self.assertTrue(any(max(clocks) > first for _, clocks in observations))
        self.assertFalse(self.s.members(final, exhaustive=True))
        with self.s.db(write=False) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "delete")

    def test_actual_launcher_death_with_independent_subreaper(self):
        libc = ctypes.CDLL(None, use_errno=True)
        previous = ctypes.c_int()
        self.assertEqual(libc.prctl(37, ctypes.byref(previous), 0, 0, 0), 0)
        self.assertEqual(libc.prctl(36, 1, 0, 0, 0), 0)
        launcher = subprocess.Popen(self.command("launcher_death", cap=25), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)
        job = None
        try:
            job = self.wait_for_body(launcher)
            self.assertEqual(job["owner_pid"], launcher.pid)
            self.assertTrue(stage.base.alive(job["pid"], job["process_start"]))
            self.assertTrue(stage.base.alive(job["watchdog_pid"], job["watchdog_start"]))
            self.assertNotEqual(os.getpid(), launcher.pid)
            launcher.kill()
            launcher.communicate(timeout=5)
            self.assertEqual(launcher.returncode, -signal.SIGKILL)
            deadline = time.monotonic()+10
            while self.s.get(job["id"])["state"] not in stage.base.FINAL:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.03)
            final = self.s.get(job["id"])
            self.assertEqual(final["state"], "failed")
            self.assertTrue(final["details"]["hard_limit"])
            self.assertIn("launcher died", self.s.status()["halt_reason"])
            self.assertGreater(final["charged_runtime_s"], 0)
            self.assertLess(final["charged_runtime_s"], 25)
            self.assertFalse(self.s.members(final, exhaustive=True))
            self.assertFalse(stage.base.alive(job["pid"], job["process_start"]))
            self.assertFalse((Path(job["output"])/"result.json").exists())
            # Reap only this test's adopted worker and guardian, not other agents.
            for pid in (job["pid"], job["watchdog_pid"]):
                while True:
                    try:
                        reaped, _ = os.waitpid(pid, os.WNOHANG)
                    except ChildProcessError:
                        break
                    if reaped:
                        break
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.03)
        finally:
            if launcher.poll() is None:
                launcher.kill()
                launcher.communicate(timeout=5)
            if job is not None:
                self.s.cleanup(job)
            libc.prctl(36, previous.value, 0, 0, 0)

    def test_hard_deadline_keeps_five_second_cleanup_reserve(self):
        job = self.run_cli("launcher_death", expected=1, cap=9)
        self.assertEqual(job["state"], "failed")
        self.assertTrue(job["details"]["hard_limit"])
        self.assertIn("deadline", self.s.status()["halt_reason"])
        self.assertFalse((Path(job["output"])/"result.json").exists())

    def test_real_SQL_busy_budget_is_three_seconds_and_STOP_sticky(self):
        job = self.s.reserve(dict(protocol_case="parent"), 20)
        connection = sqlite3.connect(self.directory/"ledger.sqlite3", timeout=0)
        try:
            connection.execute("BEGIN EXCLUSIVE")
            started = time.monotonic()
            with self.assertRaises(sqlite3.OperationalError):
                self.s.get(job["id"])
            elapsed = time.monotonic()-started
            self.assertGreaterEqual(elapsed, 2.8)
            self.assertLess(elapsed, 4.5)
            self.assertIsNotNone(stage.stop_reason(self.directory))
            first = (self.directory/"STOP.json").read_bytes()
        finally:
            connection.rollback()
            connection.close()
        self.s.cancel(job["id"])
        self.assertEqual((self.directory/"STOP.json").read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
