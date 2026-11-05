"""Stdlib CPU fixtures only. All provider, SSH, rsync and systemd calls are fake."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

from scripts import sync_gpu_artifacts as sync
from scripts import vast_pilot as pilot

REPO = Path(__file__).resolve().parents[1]


class FakeProvider:
    def __init__(self, grant):
        self.current = copy.deepcopy(grant["instance"]) | dict(actual_status="running", intended_status="running",
            is_bid=False, ssh_host="example.invalid", ssh_port=2222)
        for key, field in (("dph_base", "gpu_usd_per_hour"), ("dph_total", "total_usd_per_hour"),
                ("storage_total_cost", "active_disk_usd_per_hour"), ("storage_cost", "storage_usd_per_gb_month"),
                ("inet_down_cost", "download_usd_per_gb"), ("inet_up_cost", "upload_usd_per_gb")):
            self.current[key] = grant["quote"][field]
        self.events, self.failures = [], {}
        self.absent = False

    def get_instance(self):
        self.events.append("get")
        return None if self.absent else copy.deepcopy(self.current)

    def stop(self):
        self.events.append("stop")
        if self.failures.get("stop", 0):
            self.failures["stop"] -= 1
            raise RuntimeError("Synthetic secret that must not appear in errors")
        self.current.update(actual_status="exited", intended_status="stopped")

    def destroy(self):
        self.events.append("destroy")
        if self.failures.get("destroy", 0):
            self.failures["destroy"] -= 1
            raise RuntimeError("Synthetic provider failure")
        self.absent = True


class VastPilotTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        (self.root / "outputs").mkdir()
        self.enterContext(patch.object(pilot, "ROOT", self.root))
        self.enterContext(patch.object(sync, "ROOT", self.root))
        self.plan = json.loads(pilot.PLAN.read_text())
        self.now = time.time()
        self.known = self.root / "known_hosts"
        self.known.write_text("example.invalid ssh-ed25519 SYNTHETIC-NOT-A-REAL-HOST-KEY\n")
        self.known.chmod(0o644)
        self.key = self.root / "synthetic-ssh-identity"
        self.key.write_text("not an SSH private key; subprocesses are fake")
        self.key.chmod(0o600)
        self.api_key = self.root / "synthetic-api-key"
        self.api_key.write_text("synthetic-not-a-provider-api-key")
        self.api_key.chmod(0o600)
        iso = lambda offset: datetime.fromtimestamp(self.now + offset, timezone.utc).isoformat()
        quote = copy.deepcopy(self.plan["selected_offer"])
        quote.update(host_id=222, retrieved_at_utc=iso(-30))
        self.grant = dict(schema="boulder_vast_pilot_lifecycle_v1", kind="paid_gpu", provider="vast.ai", currency="USD",
            status="approved", grant_id="synthetic-fixture", approval=dict(by="user", approved=True),
            actions=["pull", "stop", "destroy"], approved_at_utc=iso(-10), expires_at_utc=iso(4000),
            plan_sha256=pilot.sha(pilot.PLAN), quote=quote, limits=copy.deepcopy(self.plan["limits"]),
            finance_verification=dict(verified=True, tax_rate=.1, payment_fee_usd=.2, additional_platform_fee_usd=.05,
                stopped_storage_usd_per_gb_hour=.001, evidence="Synthetic arithmetic fixture, not a real fee quote"),
            instance=dict(id=123, machine_id=self.plan["selected_offer"]["machine_id"], host_id=222, gpu_name="RTX 3060", gpu_ram=12288,
                num_gpus=1, disk_space=30, label="boulder:synthetic-fixture:" + "a"*32, start_date=self.now - 60),
            schedule=dict(retrieve_by_utc=iso(2400), stop_by_utc=iso(3600), destroy_by_utc=iso(3660)),
            watchdog=dict(independently_armed_by_operator=True, stop_timer="boulder-vast-stop-synthetic-fixture.timer",
                destroy_timer="boulder-vast-destroy-synthetic-fixture.timer"),
            artifact=dict(ssh_host="root@example.invalid", ssh_port=2222, source="/artifacts/synthetic-account",
                remote_python="/opt/venv/bin/python",
                remote_account_closed_by_operator=True, destination=str(self.root / "outputs" / "new-snapshot"),
                known_hosts=str(self.known), known_hosts_sha256=pilot.sha(self.known), identity_file=str(self.key),
                training_grant_sha256="f"*64))

    def snapshot(self, directory=None, state="failed"):
        directory = Path(self.grant["artifact"]["destination"]) if directory is None else directory
        directory.mkdir()
        jobdir = directory / ("b"*32)
        jobdir.mkdir()
        result = jobdir / "failure.json"
        result.write_text('{"error":"synthetic evidence, no training"}')
        job = dict(id=jobdir.name, state=state, authorization_sha256="f"*64,
            output=self.grant["artifact"]["source"] + "/" + jobdir.name,
            details=dict(files={"failure.json": pilot.sha(result)}))
        with sqlite3.connect(directory / "ledger.sqlite3") as db:
            db.execute("CREATE TABLE jobs(payload TEXT)")
            db.execute("CREATE TABLE metadata(key TEXT,value TEXT)")
            db.execute("INSERT INTO jobs VALUES(?)", (json.dumps(job),))
            db.execute("INSERT INTO metadata VALUES('authorization_sha256',?)", ("f"*64,))
        return directory

    def receipt(self, stopped=False):
        receipt = dict(grant_sha256=hashlib.sha256(json.dumps(self.grant, sort_keys=True, allow_nan=False).encode()).hexdigest(),
            instance=self.grant["instance"], ledger_sha256=pilot.sha(Path(self.grant["artifact"]["destination"]) / "ledger.sqlite3"),
            stopped_verified=stopped, retrieved_at_utc=datetime.fromtimestamp(self.now, timezone.utc).isoformat())
        pilot.receipt_path(self.grant).write_text(json.dumps(receipt))

    def pull(self, grant):
        self.provider.events.append("pull")
        self.snapshot()
        self.receipt()

    def lifecycle(self, action="finalize", pull=None):
        return pilot.finalize(self.plan, self.grant, 123, self.provider, action,
            pull=self.pull if pull is None else pull, sleep=lambda _: None, now=lambda: self.now)

    def test_default_and_explicit_plan_are_offline_and_never_read_credentials(self):
        for args in ([], ["--plan"], ["--dry-run", "--credential-file", "/does-not-exist"]):
            with patch.object(pilot, "credential", side_effect=AssertionError("No credential reads")), \
                    patch.object(pilot, "http_json", side_effect=AssertionError("No HTTP")), \
                    patch.object(subprocess, "run", side_effect=AssertionError("No subprocess")), \
                    patch("sys.stdout", new_callable=io.StringIO) as output:
                self.assertEqual(pilot.main(args), 0)
            result = json.loads(output.getvalue())
            self.assertFalse(result["approved"])
            self.assertFalse(result["estimate"]["all_in_verified"])
            self.assertAlmostEqual(result["estimate"]["known_subtotal_usd"], 1.3989479166666667)

    def test_entrypoint_has_no_backend_imports_even_if_dependencies_are_blocked(self):
        code = ("import runpy,sys; sys.modules.update({n:None for n in ('jax','mujoco','warp','torch','optax')}); "
            f"sys.argv=['vast_pilot.py','--plan']; runpy.run_path({str(REPO / 'scripts/vast_pilot.py')!r},run_name='__main__')")
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["approved"])

    def test_offline_preflight_reads_only_static_sources_not_docker_or_backends(self):
        with patch.object(pilot, "ROOT", REPO), patch.object(subprocess, "run", side_effect=AssertionError("No daemon")), \
                patch.object(pilot, "credential", side_effect=AssertionError("No keys")), \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(pilot.main(["--preflight"]), 0)
        result = json.loads(output.getvalue())
        self.assertFalse(result["docker_daemon_contacted"])
        self.assertFalse(result["immutable_base_digests"])
        self.assertFalse(result["backend_imports_performed"])

    def test_grant_dry_run_uses_approved_quote_fees_and_exact_target_without_credentials(self):
        path = self.root / "synthetic-lifecycle-fixture.json"
        path.write_text(json.dumps(self.grant))
        with patch.object(pilot, "credential", side_effect=AssertionError("No keys")), \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(pilot.main(["--dry-run", "--grant", str(path), "--instance-id", "123"]), 0)
        result = json.loads(output.getvalue())
        self.assertTrue(result["estimate"]["all_in_verified"])
        self.assertTrue(result["lifecycle_preview"]["grant_validated"])
        self.assertIn("/123/", result["lifecycle_preview"]["provider_requests"][0]["url"])
        self.assertFalse(result["approved"])
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(pilot.main(["--dry-run", "--grant", str(path), "--instance-id", "123", "--action", "stop"]), 0)
        preview = json.loads(output.getvalue())["lifecycle_preview"]
        self.assertEqual([r["method"] for r in preview["provider_requests"]], ["GET", "PUT"])

    def test_plan_is_not_an_authorization_and_never_mints_one(self):
        self.assertEqual(self.plan["status"], "proposal_only")
        self.assertIs(self.plan["approved"], False)
        with self.assertRaisesRegex(ValueError, "separate explicit"):
            pilot.validate_grant(self.plan, self.plan, 123, now=self.now)
        self.assertEqual(self.plan["minimum_gpu_ram_mb"], 12288)
        self.assertEqual(self.plan["limits"]["max_running_s"], (2+18+2)*3600)

    def test_finite_verified_all_in_finance_includes_stopped_disk_tax_and_fees(self):
        result = pilot.finance(self.plan, self.grant["quote"], self.grant["finance_verification"])
        self.assertTrue(result["all_in_verified"])
        expected = (1.3989479166666667 + 30*120/3600*.001 + .05)*1.1 + .2
        self.assertAlmostEqual(result["bounded_schedule_worst_case_usd"], expected)
        for key in ("tax_rate", "payment_fee_usd", "additional_platform_fee_usd", "stopped_storage_usd_per_gb_hour"):
            for value in (None, True, float("nan"), float("inf"), -1):
                fees = self.grant["finance_verification"] | {key: value}
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    pilot.finance(self.plan, self.grant["quote"], fees)
        for change in (dict(verified=False), dict(evidence=""), dict(payment_fee_usd=7), dict(tax_rate=10)):
            with self.assertRaises(ValueError):
                pilot.finance(self.plan, self.grant["quote"], self.grant["finance_verification"] | change)

    def test_valid_grant_checks_identity_schedule_quote_freshness_and_watchdog(self):
        self.assertIs(pilot.validate_grant(self.plan, self.grant, 123, now=self.now), self.grant)
        for mutate in (
                lambda g: g["approval"].update(approved=False), lambda g: g.update(unit_test_only=True),
                lambda g: g.update(plan_sha256="0"*64), lambda g: g["instance"].update(id=124),
                lambda g: g["instance"].update(host_id=333), lambda g: g["instance"].update(num_gpus=True),
                lambda g: g["instance"].update(label="unowned"), lambda g: g["quote"].update(gpu_ram_mb=6144),
                lambda g: g["quote"].update(retrieved_at_utc="2020-01-01T00:00:00Z"),
                lambda g: g["quote"].update(source_url="https://evil.invalid/api/v0/bundles/"),
                lambda g: g["limits"].update(max_running_s=79201), lambda g: g["limits"].update(max_total_cost_usd=8),
                lambda g: g["limits"].update(max_hourly_usd=.26), lambda g: g["limits"].update(planned_stopped_s=1),
                lambda g: g["schedule"].update(retrieve_by_utc=g["schedule"]["stop_by_utc"]),
                lambda g: g["watchdog"].update(independently_armed_by_operator=False),
                lambda g: g["watchdog"].update(stop_timer="unrelated.timer"),
                lambda g: g["artifact"].update(source="/home/user"),
                lambda g: g["artifact"].update(remote_python="python3"),
                lambda g: g["artifact"].update(remote_account_closed_by_operator=False),
                lambda g: g["finance_verification"].update(stopped_storage_usd_per_gb_hour=None)):
            grant = copy.deepcopy(self.grant)
            mutate(grant)
            with self.subTest(grant=grant), self.assertRaises((ValueError, KeyError)):
                pilot.validate_grant(self.plan, grant, 123, now=self.now)

    def test_expired_grant_only_allows_decommissioning_never_late_retrieval(self):
        later = self.now + 5000
        with self.assertRaisesRegex(ValueError, "deadline"):
            pilot.validate_grant(self.plan, self.grant, 123, now=later)
        for action in ("stop", "destroy"):
            pilot.validate_grant(self.plan, self.grant, 123, action, now=later)

    def test_invalid_execute_fails_before_key_http_or_systemd(self):
        document = self.root / "not-a-grant.json"
        document.write_text(json.dumps(self.plan))
        with patch.object(pilot, "credential", side_effect=AssertionError("No keys")), \
                patch.object(pilot, "http_json", side_effect=AssertionError("No HTTP")), \
                patch.object(subprocess, "run", side_effect=AssertionError("No commands")), \
                patch("sys.stderr", new_callable=io.StringIO) as error:
            self.assertEqual(pilot.main(["--execute", "--grant", str(document), "--instance-id", "123",
                "--credential-file", str(self.api_key)]), 2)
        self.assertNotIn(str(self.api_key), error.getvalue())

    def test_provider_rejects_unverified_finance_before_reading_api_credentials(self):
        self.grant["finance_verification"]["verified"] = False
        with patch.object(pilot, "credential", side_effect=AssertionError("No credential reads")), \
                self.assertRaisesRegex(ValueError, "verified evidence"):
            pilot.Provider(self.plan, self.grant, 123, self.api_key, now=self.now)

    def test_cli_requires_both_independent_active_timers_before_provider_creation(self):
        grant_file = self.root / "synthetic-lifecycle-fixture.json"
        grant_file.write_text(json.dumps(self.grant))
        with patch.object(pilot, "Provider", side_effect=AssertionError("No provider before timers")) as provider, \
                patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(3, ["systemctl"])) as run, \
                patch("sys.stderr", new_callable=io.StringIO):
            result = pilot.main(["--execute", "--grant", str(grant_file), "--instance-id", "123",
                "--credential-file", str(self.api_key)])
        self.assertEqual(result, 2)
        provider.assert_not_called()
        self.assertEqual(run.call_args.args[0], ["systemctl", "--user", "is-active", "--quiet",
            self.grant["watchdog"]["stop_timer"]])

    def test_explicit_mode_0600_key_only_no_symlink_hardlink_or_secret_errors(self):
        self.assertEqual(pilot.credential(self.api_key), "synthetic-not-a-provider-api-key")
        self.api_key.chmod(0o644)
        with self.assertRaises(ValueError):
            pilot.credential(self.api_key)
        self.api_key.chmod(0o600)
        alias = self.root / "alias"
        alias.symlink_to(self.api_key)
        with self.assertRaises(ValueError):
            pilot.credential(alias)
        alias.unlink(); os.link(self.api_key, alias)
        with self.assertRaises(ValueError):
            pilot.credential(self.api_key)

    def test_public_quote_refresh_whitelists_hardware_prices_provenance_not_ips_or_tokens(self):
        offer = dict(id=self.plan["selected_offer"]["offer_id"], machine_id=self.plan["selected_offer"]["machine_id"], host_id=222, gpu_name="RTX 3060", num_gpus=1,
            gpu_ram=12288, cpu_name="synthetic CPU", cpu_cores_effective=8, cpu_ram=16384, disk_name="nvme", disk_space=64,
            dph_base=.05333333333333334, storage_total_cost=.008333333333333333, dph_total=.06166666666666667,
            storage_cost=.2, inet_down_cost=.006510416666666667, inet_up_cost=.006510416666666667,
            rentable=True, rented=False, verification="verified", public_ipaddr="DO-NOT-EMIT", jupyter_token="SECRET")
        request = MagicMock(return_value={"offers": [offer]})
        quote = pilot.refresh_quote(self.plan, request, self.now)
        self.assertEqual(quote["offer_id"],self.plan["selected_offer"]["offer_id"])
        self.assertEqual(quote["gpu_ram_mb"], 12288)
        self.assertEqual(quote["allocated_disk_gb"], 30)
        self.assertIn("tax_rate", quote["unknown"])
        self.assertNotIn("host_id", quote["unknown"])
        self.assertNotIn("DO-NOT-EMIT", json.dumps(quote))
        self.assertNotIn("SECRET", json.dumps(quote))
        self.assertEqual(request.call_args.args[0], "GET")
        self.assertFalse(request.call_args.kwargs)
        for change in (dict(id=1), dict(num_gpus=2), dict(rented=True), dict(gpu_ram=6144),dict(dph_total=.3)):
            request.return_value = {"offers": [offer | change]}
            with self.assertRaises((ValueError, KeyError)):
                pilot.refresh_quote(self.plan, request, self.now)
        request.return_value={"offers":[offer|dict(host_id=None)]}
        incomplete=pilot.refresh_quote(self.plan,request,self.now)
        self.assertIn("host_id",incomplete["unknown"])
        with self.assertRaises(ValueError): pilot.quote_check(self.plan,incomplete)

    def test_http_fixed_https_no_rental_start_post_or_redirect_credential_leak(self):
        for method, url, data in (("POST", pilot.API + "/api/v0/asks/1/", {}),
                ("GET", "https://evil.invalid/api/v0/instances/123/", None),
                ("GET", "http://console.vast.ai/api/v0/instances/123/", None),
                ("PUT", pilot.API + "/api/v0/instances/123/", {"state": "running"}),
                ("GET", pilot.API + "/api/v0/instances/123/?api_key=secret", None)):
            with patch.object(pilot.urllib.request, "build_opener", side_effect=AssertionError("No network")), \
                    self.assertRaises(ValueError):
                pilot.http_json(method, url, "synthetic-token", data)
        with self.assertRaisesRegex(ValueError, "redirect"):
            pilot.NoRedirect().redirect_request(None, None, 302, "", {}, "https://evil.invalid")

    def test_http_bearer_header_response_size_and_redacted_errors(self):
        opener = MagicMock()
        opener.open.return_value = io.BytesIO(b'{"instances":{"id":123}}')
        with patch.object(pilot.urllib.request, "build_opener", return_value=opener):
            response = pilot.http_json("GET", pilot.API + "/api/v0/instances/123/", "SYNTHETIC-TOKEN")
            self.assertEqual(response["instances"]["id"], 123)
            request = opener.open.call_args.args[0]
            self.assertEqual(request.get_header("Authorization"), "Bearer SYNTHETIC-TOKEN")
            self.assertNotIn("SYNTHETIC", request.full_url)
            opener.open.side_effect = urllib.error.HTTPError(request.full_url, 429, "SECRET", {}, io.BytesIO(b"SECRET"))
            with self.assertRaisesRegex(RuntimeError, "status 429") as error:
                pilot.http_json("GET", request.full_url, "SYNTHETIC-TOKEN")
            self.assertNotIn("SECRET", str(error.exception))
            opener.open.side_effect = urllib.error.HTTPError(request.full_url, 404, "", {}, None)
            self.assertIsNone(pilot.http_json("GET", request.full_url, "SYNTHETIC-TOKEN"))

    def test_provider_adapter_rechecks_identity_before_each_mutation(self):
        self.provider = FakeProvider(self.grant)
        calls = []
        def request(method, url, **kwargs):
            calls.append((method, url, kwargs))
            if method == "GET":
                return {"instances": self.provider.get_instance()}
            return {"success": True}
        provider = pilot.Provider(self.plan, self.grant, 123, self.api_key, action="stop", request=request, now=self.now)
        provider.stop()
        self.assertEqual([call[0] for call in calls], ["GET", "PUT"])
        self.provider.current["host_id"] = 444
        with self.assertRaisesRegex(ValueError, "identity"):
            provider.stop()
        self.assertEqual(sum(c[0] == "PUT" for c in calls), 1)
        self.provider.current["host_id"] = 222
        self.provider.current.update(actual_status="exited", intended_status="stopped")
        with self.assertRaises((ValueError, FileNotFoundError)):
            provider.destroy()
        self.assertFalse(any(c[0] == "DELETE" for c in calls))

    def test_provider_adapter_success_uses_only_exact_instance_bearer_get_put_delete(self):
        self.snapshot(); self.receipt(stopped=True)
        fake = FakeProvider(self.grant)
        calls = []
        def request(method, url, **kwargs):
            self.assertEqual(url, pilot.API + "/api/v0/instances/123/")
            self.assertEqual(kwargs["token"], "synthetic-not-a-provider-api-key")
            calls.append(method)
            if method == "GET":
                value = fake.get_instance()
                return None if value is None else {"instances": value}
            if method == "PUT":
                self.assertEqual(kwargs["data"], {"state": "stopped"})
                fake.stop()
            else:
                self.assertEqual(method, "DELETE")
                fake.destroy()
            return {"success": True}
        provider = pilot.Provider(self.plan, self.grant, 123, self.api_key, "destroy", request=request, now=self.now)
        provider.stop(); provider.destroy()
        self.assertIsNone(provider.get_instance())
        self.assertEqual(calls, ["GET", "PUT", "GET", "DELETE", "GET"])

    def test_successful_lifecycle_orders_pull_verify_stop_destroy(self):
        self.provider = FakeProvider(self.grant)
        result = self.lifecycle()
        events = [e for e in self.provider.events if e != "get"]
        self.assertEqual(events, ["pull", "stop", "destroy"])
        self.assertTrue(result["snapshot_verified"])
        self.assertTrue(result["stopped_verified"])
        self.assertTrue(result["destroyed_verified"])
        self.assertFalse(result["billing_closed"])
        self.assertTrue(pilot.verify_retrieval(self.grant)["stopped_verified"])

    def test_retrieval_failure_stops_but_never_destroys_or_claims_financial_closure(self):
        self.provider = FakeProvider(self.grant)
        def failed(_):
            raise RuntimeError("SYNTHETIC-CREDENTIAL-IN-ERROR")
        result = self.lifecycle(pull=failed)
        self.assertTrue(result["stopped_verified"])
        self.assertFalse(result["snapshot_verified"])
        self.assertFalse(result["destroyed_verified"])
        self.assertNotIn("destroy", self.provider.events)
        self.assertIn("Storage billing may continue", result["warning"])
        self.assertNotIn("SYNTHETIC-CREDENTIAL", json.dumps(result))

    def test_changed_price_stops_owned_instance_without_pulling_or_destroying(self):
        self.provider = FakeProvider(self.grant)
        self.provider.current["dph_total"] = 1
        result = self.lifecycle()
        self.assertTrue(result["stopped_verified"])
        self.assertNotIn("pull", self.provider.events)
        self.assertNotIn("destroy", self.provider.events)

    def test_wrong_instance_identity_cannot_be_stopped_even_in_failure_recovery(self):
        for key, value in (("id", 999), ("host_id", 333), ("machine_id", 999), ("label", "someone-elses"),
                ("gpu_name", "RTX 3090"), ("gpu_ram", 6144), ("disk_space", 60), ("num_gpus", True)):
            self.provider = FakeProvider(self.grant)
            self.provider.current[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.lifecycle()
            self.assertNotIn("stop", self.provider.events)
            self.assertNotIn("destroy", self.provider.events)

    def test_stop_and_destroy_retry_are_bounded_and_acknowledgements_verified(self):
        self.provider = FakeProvider(self.grant)
        self.provider.failures.update(stop=2, destroy=1)
        result = self.lifecycle()
        self.assertTrue(result["destroyed_verified"], result)
        self.assertEqual(self.provider.events.count("stop"), 3)
        self.assertEqual(self.provider.events.count("destroy"), 2)
        self.assertLess(len(self.provider.events), 40)

    def test_stop_failure_preserves_verified_snapshot_without_destroy(self):
        self.provider = FakeProvider(self.grant)
        self.provider.failures["stop"] = 100
        result = self.lifecycle()
        self.assertFalse(result["stopped_verified"])
        self.assertFalse(result["destroyed_verified"])
        self.assertNotIn("destroy", self.provider.events)
        self.assertLessEqual(self.provider.events.count("stop"), 6)
        self.assertTrue(Path(self.grant["artifact"]["destination"]).is_dir())

    def test_stop_only_does_not_need_ssh_or_delete_unretrieved_data(self):
        self.provider = FakeProvider(self.grant)
        self.key.unlink(); self.known.unlink()
        result = self.lifecycle("stop")
        self.assertTrue(result["stopped_verified"])
        self.assertFalse(result["destroyed_verified"])
        self.assertEqual([e for e in self.provider.events if e != "get"], ["stop"])

    def test_stop_timer_finishes_receipt_after_crash_following_verified_pull(self):
        self.provider = FakeProvider(self.grant)
        self.snapshot(); self.receipt(stopped=False)
        stopped = self.lifecycle("stop")
        self.assertTrue(stopped["snapshot_verified"])
        self.assertTrue(pilot.verify_retrieval(self.grant)["stopped_verified"])
        self.assertTrue(self.lifecycle("destroy")["destroyed_verified"])

    def test_recovery_destroy_requires_bound_stopped_receipt_not_old_snapshot_or_running_instance(self):
        self.provider = FakeProvider(self.grant)
        self.snapshot(); self.receipt(stopped=True)
        result = self.lifecycle("destroy")
        self.assertFalse(result["destroyed_verified"])
        self.assertNotIn("destroy", self.provider.events)
        # The failed running-instance recovery stopped it, but did not destroy.
        result = self.lifecycle("destroy")
        self.assertTrue(result["destroyed_verified"])

    def test_tampered_or_wrong_grant_receipt_cannot_authorize_destroy(self):
        self.provider = FakeProvider(self.grant)
        self.snapshot(); self.receipt(stopped=True)
        self.provider.current.update(actual_status="exited", intended_status="stopped")
        receipt = json.loads(pilot.receipt_path(self.grant).read_text())
        receipt["grant_sha256"] = "0"*64
        pilot.receipt_path(self.grant).write_text(json.dumps(receipt))
        result = self.lifecycle("destroy")
        self.assertFalse(result["destroyed_verified"])
        self.assertNotIn("destroy", self.provider.events)

    def test_pull_checks_remote_closed_first_then_rsync_then_local_and_remote_integrity(self):
        source = self.snapshot(self.root / "remote-fixture")
        ledger_sha = pilot.sha(source / "ledger.sqlite3")
        events = []
        def run(command, **kwargs):
            if command[0] == "ssh":
                events.append("remote_closed")
                self.assertIn("StrictHostKeyChecking=yes", command)
                self.assertIn("2222", command)
                self.assertIn("/opt/venv/bin/python", command[-1])
                return subprocess.CompletedProcess(command, 0, json.dumps(dict(ledger_sha256=ledger_sha, jobs=1, bytes=1000)), "")
            events.append("rsync")
            self.assertEqual(command[0], "rsync")
            self.assertNotIn("--dry-run", command)
            self.assertIn("--exclude=*", command)
            self.assertIn("-F /dev/null", command[command.index("-e") + 1])
            self.assertEqual(kwargs["timeout"], 600)
            self.assertEqual(command[-2], "root@example.invalid:/artifacts/synthetic-account/")
            shutil.copytree(source, self.grant["artifact"]["destination"])
            return subprocess.CompletedProcess(command, 0, b"", b"")
        result = pilot.pull_snapshot(self.grant, now=lambda: self.now, run=run)
        self.assertEqual(events, ["remote_closed", "rsync", "remote_closed"])
        self.assertEqual(result["verified_files"], 1)
        self.assertFalse(pilot.verify_retrieval(self.grant, require_stopped=False)["stopped_verified"])

    def test_pull_refuses_changed_host_key_before_any_subprocess(self):
        self.known.write_text("unapproved replacement host key")
        run = MagicMock(side_effect=AssertionError("No commands"))
        with self.assertRaisesRegex(ValueError, "known_hosts"):
            pilot.pull_snapshot(self.grant, run=run)
        run.assert_not_called()
        self.provider = FakeProvider(self.grant)
        result = self.lifecycle(pull=lambda grant: pilot.pull_snapshot(grant, run=run))
        self.assertTrue(result["stopped_verified"])
        self.assertFalse(result["destroyed_verified"])
        self.assertNotIn("destroy", self.provider.events)
        run.assert_not_called()

    def test_remote_closure_failure_or_timeout_never_starts_rsync(self):
        for error in (subprocess.CalledProcessError(1, ["ssh"], stderr="unclosed source"),
                subprocess.TimeoutExpired(["ssh", "synthetic-secret"], 30)):
            run = MagicMock(side_effect=error)
            with self.assertRaises(type(error)):
                pilot.pull_snapshot(self.grant, now=lambda: self.now, run=run)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][0], "ssh")
            self.assertFalse(pilot.receipt_path(self.grant).exists())

    def test_remote_ledger_change_during_copy_retains_partial_snapshot_without_receipt(self):
        source = self.snapshot(self.root / "remote-fixture")
        calls = []
        def run(command, **kwargs):
            calls.append(command[0])
            if command[0] == "rsync":
                shutil.copytree(source, self.grant["artifact"]["destination"])
                return subprocess.CompletedProcess(command, 0)
            hashed = pilot.sha(source / "ledger.sqlite3") if len(calls) == 1 else "0"*64
            return subprocess.CompletedProcess(command, 0, json.dumps(dict(ledger_sha256=hashed, jobs=1, bytes=1000)))
        with self.assertRaisesRegex(ValueError, "changed"):
            pilot.pull_snapshot(self.grant, now=lambda: self.now, run=run)
        self.assertTrue(Path(self.grant["artifact"]["destination"]).is_dir())
        self.assertFalse(pilot.receipt_path(self.grant).exists())

    def test_destroy_ack_without_observed_absence_is_not_success_or_invoice_closure(self):
        self.provider = FakeProvider(self.grant)
        def unverified_destroy():
            self.provider.events.append("destroy")
        self.provider.destroy = unverified_destroy
        result = self.lifecycle()
        self.assertFalse(result["destroyed_verified"])
        self.assertFalse(result["billing_closed"])
        self.assertEqual(self.provider.events.count("destroy"), 3)

    def test_file_hash_tampering_invalidates_retrieval_receipt(self):
        self.snapshot(); self.receipt(stopped=True)
        file = Path(self.grant["artifact"]["destination"]) / ("b"*32) / "failure.json"
        file.write_text("tampered after retrieval")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            pilot.verify_retrieval(self.grant)

    def test_live_or_wrong_account_snapshot_is_rejected(self):
        self.snapshot(state="running")
        with self.assertRaises(ValueError):
            pilot.verify_local(self.grant)
        for directory in (self.root / "outputs", self.root / "outputs" / "macro2-gpu-v1", self.root / "outside"):
            grant = copy.deepcopy(self.grant)
            grant["artifact"]["destination"] = str(directory)
            with self.assertRaises(ValueError):
                pilot.destination_path(grant)

    def test_source_bundle_only_reviewed_commit_whitelisted_regular_files_and_hash_manifest(self):
        names = ["scripts/train_gpu_climbing.py", "scripts/vast_pilot.py", "requirements-gpu.lock",
            "deploy/gpu/Dockerfile.dockerignore", "configs/macro2_vast_pilot_plan_v1.json"]
        forbidden = ["outputs/checkpoint.npz", ".venv/secret.py", "configs/authorization.json", "configs/credentials.json", "scripts/token.py"]
        tree = b"\0".join(b"100644 blob " + b"a"*40 + b"\t" + n.encode() for n in names + forbidden) + b"\0"
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for name in names:
                info = tarfile.TarInfo(name); info.size = 7
                archive.addfile(info, io.BytesIO(b"fixture"))
        destination = self.root / "approved-source.tar"
        with patch.object(subprocess, "check_output", side_effect=[tree, buffer.getvalue()]) as command:
            result = pilot.source_bundle("a"*40, destination)
        self.assertEqual(set(result["files"]), set(names))
        self.assertEqual(result["archive_sha256"], pilot.sha(destination))
        self.assertTrue(Path(str(destination) + ".manifest.json").is_file())
        self.assertEqual(command.call_args_list[1].args[0][0:4], ["git", "archive", "--format=tar", "a"*40])
        self.assertFalse(any(name in command.call_args_list[1].args[0] for name in forbidden))
        for bad in ("HEAD", "main", "--help", "a"*39):
            with self.assertRaises(ValueError):
                pilot.source_bundle(bad)

    def test_bundle_refuses_missing_revision_files_and_source_symlinks(self):
        for tree in (b"", b"120000 blob " + b"a"*40 + b"\tscripts/linked.py\0"):
            with patch.object(subprocess, "check_output", return_value=tree), self.assertRaises(ValueError):
                pilot.source_bundle("a"*40)

    def test_static_container_context_default_is_cpu_plan_and_bootstrap_is_environment_only(self):
        dockerfile = (REPO / "deploy/gpu/Dockerfile").read_text()
        self.assertIn('CMD ["--plan"]', dockerfile)
        self.assertIn('"/app/scripts/vast_pilot.py"', dockerfile)
        self.assertIn('CUDA_VISIBLE_DEVICES=""', dockerfile)
        self.assertIn("JAX_PLATFORMS=cpu", dockerfile)
        self.assertIn("uv python install 3.12.13", dockerfile)
        self.assertIn("--require-hashes --only-binary :all:", dockerfile)
        self.assertNotIn("COPY .", dockerfile)
        ignore = (REPO / "deploy/gpu/Dockerfile.dockerignore").read_text()
        self.assertTrue(ignore.splitlines()[1] == "**")
        self.assertNotIn("!outputs", ignore)
        self.assertIn("**/*credential*", ignore)
        bootstrap = (REPO / "deploy/gpu/bootstrap_vast_ssh.sh").read_text()
        self.assertIn("uv 0.11.26", bootstrap)
        self.assertIn("--proposal", bootstrap)
        self.assertNotIn("--authorization", bootstrap)
        ast.parse(pilot.REMOTE_CLOSED)


if __name__ == "__main__":
    unittest.main()
