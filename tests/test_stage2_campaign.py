"""Offline Stage2 supervision only: synthetic accounts, no backend/GPU queries."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import builtins
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import textwrap
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import rest_campaign as rest
from scripts import stage1_campaign as stage
from scripts import stage2_campaign as campaign
from tests import test_rest_campaign as legacy


class Stage2CampaignTests(unittest.TestCase):
    # Reuse account mechanics, not REST's fixed-identity/config assertions.
    reserve = legacy.RestCampaignTests.reserve
    completed = legacy.RestCampaignTests.completed
    budget = legacy.RestCampaignTests.budget
    test_six_nonrefundable_native_slots_do_not_block_gpu_or_video = legacy.RestCampaignTests.test_six_nonrefundable_native_slots_do_not_block_gpu_or_video
    test_job_caps_and_exact_21600_active_second_exhaustion = legacy.RestCampaignTests.test_job_caps_and_exact_21600_active_second_exhaustion
    test_same_account_sealed_producers_are_rechecked = legacy.RestCampaignTests.test_same_account_sealed_producers_are_rechecked
    test_native_aliases_share_all_12000_metered_calls = legacy.RestCampaignTests.test_native_aliases_share_all_12000_metered_calls
    test_watchdog_account_failure_cleans_cached_identity_first = legacy.RestCampaignTests.test_watchdog_account_failure_cleans_cached_identity_first
    test_launcher_deadline_is_independent_of_stalled_CPU_guardian = legacy.RestCampaignTests.test_launcher_deadline_is_independent_of_stalled_CPU_guardian

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = self.root / "historical-sentinel"
        self.old.write_bytes(b"closed history: hash only, never open as SQL")
        self.rules = stage.read_json(campaign.AUTH) | dict(unit_test_only=True,
            approval=dict(by="user", approved=True), old_account_sha256={str(self.old): stage.base.sha(self.old)})
        self.auth = self.root / "authorization.json"
        self.auth.write_text(json.dumps(self.rules))
        self.s = campaign.Supervisor(self.root / "runs", self.auth)
        self.enterContext(patch.object(stage, "source_inventory", return_value={"synthetic.py": "a" * 64}))
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("mujoco", "jax", "warp", "torch", "boulder_v1") or name in (
                    "scripts.stage2_worker", "scripts.rest_worker", "scripts.stage1_worker"):
                raise AssertionError("No backend/application imports in offline tests: " + name)
            return original_import(name, *args, **kwargs)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded))
        self.enterContext(patch.object(stage.Supervisor, "graphics", side_effect=AssertionError("No GPU queries")))

    def test_independent_identity_and_inherited_safety_methods(self):
        self.assertEqual(campaign.AUTH_ID, "macro2-weight-shift-stage2-v1")
        self.assertEqual(campaign.AUTH, campaign.ROOT / "configs/macro2_weight_shift_stage2_authorization_v1.json")
        self.assertEqual(campaign.RUNS, campaign.ROOT / "outputs/macro2-weight-shift-stage2-v1")
        self.assertEqual(campaign.SCRIPT, campaign.ROOT / "scripts/stage2_campaign.py")
        self.assertEqual((self.s.authorization_id, self.s.canonical_authorization, self.s.canonical_directory,
            self.s.worker_script, self.s.worker_module),
            (campaign.AUTH_ID, campaign.AUTH, campaign.RUNS, campaign.SCRIPT, "scripts.stage2_worker"))
        self.assertTrue(issubclass(campaign.Supervisor, rest.Supervisor))
        self.assertIs(campaign.Supervisor.limit_ceilings, rest.Supervisor.limit_ceilings)
        for name in ("__init__", "_account", "db", "reserve", "execute", "watch", "cleanup", "members", "usage",
                "graphics", "verify_old_accounts", "integrity", "live_integrity", "record_hard_stop", "close",
                "finish", "recover", "command", "watcher_command", "_validate_job"):
            self.assertIs(getattr(campaign.Supervisor, name), getattr(rest.Supervisor, name), name)
        self.assertIsNot(campaign.Supervisor.get, rest.Supervisor.get)
        self.assertIsNot(campaign.Supervisor.quota, rest.Supervisor.quota)
        self.assertEqual((rest.Supervisor.authorization_id, rest.Supervisor.worker_module),
            (rest.AUTH_ID, "scripts.rest_worker"))
        self.assertEqual((stage.Supervisor.authorization_id, stage.Supervisor.worker_module),
            (stage.AUTH_ID, "scripts.stage1_worker"))

    def test_get_releases_read_lock_before_blocked_validation(self):
        job = self.reserve()
        entered, release = Event(), Event()
        validate = self.s._validate_job
        def blocked_validate(current):
            entered.set()
            self.assertTrue(release.wait(5))
            return validate(current)
        with ThreadPoolExecutor(max_workers=1) as pool, \
                patch.object(self.s, "_validate_job", side_effect=blocked_validate):
            fetched = pool.submit(self.s.get, job["id"])
            try:
                self.assertTrue(entered.wait(3))
                with closing(sqlite3.connect(self.s.directory / "ledger.sqlite3",
                        timeout=stage.SQLITE_TIMEOUT_S)) as writer:
                    writer.execute("BEGIN IMMEDIATE")
                    writer.execute("INSERT INTO metadata VALUES('synthetic_writer','committed')")
                    writer.execute("COMMIT")
                self.assertFalse(fetched.done())
            finally:
                release.set()
            self.assertEqual(fetched.result(timeout=3), job)
        self.assertIsNone(stage.stop_reason(self.s.directory))

    def test_get_unknown_id_preserves_ValueError_without_stop(self):
        self.reserve()
        with self.assertRaisesRegex(ValueError, "^Unknown Stage1 job$"):
            self.s.get("not-a-persisted-id")
        self.assertIsNone(stage.stop_reason(self.s.directory))

    def test_get_malformed_rows_and_invalid_identity_keep_first_stop(self):
        for malformed in (True, False):
            with self.subTest(malformed_json=malformed):
                supervisor = campaign.Supervisor(self.root / str(malformed), self.auth)
                job = supervisor.reserve({}, 8)
                invalid = json.dumps(job | dict(output=str(self.root / "foreign-output")))
                payload = "{" if malformed else invalid
                message = ("Malformed persisted Stage1 job" if malformed
                    else "Invalid persisted Stage1 job identity/config/quota")
                with supervisor.db() as db:
                    db.execute("UPDATE jobs SET payload=? WHERE id=?", (payload, job["id"]))
                with self.assertRaisesRegex(stage.HardViolation, message) as failure:
                    supervisor.get(job["id"])
                reason = "Stage1 accounting/integrity failure: " + str(failure.exception)
                self.assertEqual(stage.stop_reason(supervisor.directory), reason)
                if malformed:
                    self.assertIsInstance(failure.exception.__cause__, json.JSONDecodeError)
                stop = supervisor.directory / "STOP.json"
                first = stop.read_bytes()
                with supervisor.db() as db:
                    db.execute("UPDATE jobs SET payload=? WHERE id=?", (invalid if malformed else "{", job["id"]))
                with self.assertRaises(stage.HardViolation):
                    supervisor.get(job["id"])
                self.assertEqual(stop.read_bytes(), first)
                with supervisor.db() as db:
                    db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps(job), job["id"]))
                self.assertEqual(supervisor.get(job["id"]), job)
                with self.assertRaisesRegex(ValueError, "^Unknown Stage1 job$"):
                    supervisor.get("not-a-persisted-id")
                self.assertEqual(supervisor.status()["halt_reason"], reason)
                self.assertEqual(stop.read_bytes(), first)
                with self.assertRaisesRegex(RuntimeError, "halted"):
                    supervisor.reserve({}, 8)

    def test_strict_authorization_caps_and_identity_before_account_creation(self):
        ceilings = dict(aggregate_runtime_s=21600, per_job_runtime_s=1800, native_per_job_runtime_s=300,
            native_episode_starts=6, max_native_intervals=12000, max_workers=1, max_gpus=1,
            max_application_processes=2, aggregate_cpu_tree_rss_bytes=4 * 1024**3, gpu_vram_bytes=5 * 1024**3,
            max_nworld=32, max_updates=512, max_horizon=128, max_decisions=1000)
        self.assertEqual(self.s.limit_ceilings, ceilings)
        self.assertEqual({key: self.rules[key] for key in ceilings}, ceilings)
        changes = [(key, value) for key, ceiling in ceilings.items() for value in (ceiling + 1, 0, True, float(ceiling))]
        changes += list(dict(authorization_id=rest.AUTH_ID, cleanup_reserve_s=4,
            gpu_capacity_reserve_bytes=1024**3 - 1, unit_test_only=1, bc_authorized=True,
            cloud_authorized=True, push_authorized=True, merge_authorized=True, cost_usd=False).items())
        changes += [("authorization_id", stage.AUTH_ID), ("cleanup_reserve_s", True),
            ("gpu_capacity_reserve_bytes", True), ("approval", dict(by="user", approved=False)),
            ("approval", dict(by="agent", approved=True))]
        for key, value in changes:
            self.auth.write_text(json.dumps(self.rules | {key: value}))
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                campaign.Supervisor(self.root / "runs", self.auth)
        self.assertFalse(self.s.directory.exists())

    def test_unapproved_real_authorization_cannot_access_account(self):
        rules = stage.read_json(campaign.AUTH)
        self.assertEqual(rules["approval"]["by"], "user")
        self.assertIs(rules["approval"]["approved"], True)
        self.assertIn("Current explicit user grant", rules["approval"]["evidence"])
        self.assertIn("21600", rules["approval"]["evidence"])
        self.assertIn("6 standalone Native", rules["approval"]["evidence"])
        for term in ("environment", "qualification", "PPO", "debugging", "evaluation", "videos", "No Stage3"):
            self.assertIn(term, rules["approval"]["scope"])
        before = self.s.directory.exists()
        with patch.object(stage, "read_json", return_value=rules | dict(approval=dict(by="user", approved=False))), \
                patch.object(campaign.Supervisor, "_account", side_effect=AssertionError("No real account access")):
            with self.assertRaisesRegex(ValueError, "approved"):
                campaign.Supervisor(self.s.directory, self.auth)
        self.assertEqual(self.s.directory.exists(), before)

    def test_real_alternates_synthetic_aliases_and_cross_account_ledgers_rejected(self):
        self.auth.write_text(json.dumps(self.rules | dict(unit_test_only=False)))
        with self.assertRaisesRegex(ValueError, "canonical"):
            campaign.Supervisor(self.root / "runs", self.auth)
        self.auth.write_text(json.dumps(self.rules))
        alias = self.root / "alias"
        alias.symlink_to(self.s.directory)
        with self.assertRaisesRegex(ValueError, "canonical"):
            campaign.Supervisor(alias, self.auth)
        auth_alias = self.root / "auth-alias"
        auth_alias.symlink_to(self.auth)
        with self.assertRaises(stage.HardViolation):
            campaign.Supervisor(self.s.directory, auth_alias)
        job = self.reserve()
        with self.s.db() as db:
            self.assertEqual(dict(db.execute("SELECT key,value FROM metadata"))["authorization_id"], campaign.AUTH_ID)
            db.execute("UPDATE metadata SET value=? WHERE key='authorization_id'", (rest.AUTH_ID,))
        with self.assertRaisesRegex(stage.HardViolation, "never adopt/reset"):
            self.s.get(job["id"])
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_closed_history_is_flattened_and_hash_only(self):
        rules = stage.read_json(campaign.AUTH)
        inherited = stage.read_json(rest.AUTH)["old_account_sha256"]
        self.assertEqual(len(inherited), 28)
        paths = [rest.AUTH, rest.RUNS / "ledger.sqlite3", rest.RUNS / "CLOSED.json",
            rest.RUNS / "analysis-v1/report.json", rest.RUNS / "analysis-v1/physical-references.json",
            rest.RUNS / "POLICY_SELECTED.json"]
        source = rest.RUNS / "fdbe6b3ed7284014ad9371d9250c0781"
        selected = rest.RUNS / "8ccc706d46da458eaa3473cfc5e98963"
        physical = rest.RUNS / "0faea7287fbd47828ff9902baf7c8518"
        paths += list(source.iterdir())
        paths += list((selected / "checkpoint-0000000100").iterdir()) + [selected / "supervisor.json"]
        paths += [physical / name for name in ("validated-bank.json", "model.xml", "supervisor.json")]
        with patch.object(stage.sqlite3, "connect", side_effect=AssertionError("Never open historical SQL")), \
                patch.object(rest.Supervisor, "__init__", side_effect=AssertionError("Never instantiate historical supervisor")), \
                patch.object(self.s, "rules", rules):
            expected = inherited | {str(path): stage.base.sha(path) for path in paths}
            self.assertEqual(rules["old_account_sha256"], expected)
            self.assertEqual(len(expected), 46)
            self.s.verify_old_accounts()
            for directory, names in ((source, ("bank.json", "model.xml")),
                    (selected, ("checkpoint-0000000100/manifest.json", "checkpoint-0000000100/state.npz")),
                    (physical, ("validated-bank.json", "model.xml"))):
                receipt = stage.read_json(directory / "supervisor.json")
                self.assertEqual(receipt["state"], "succeeded")
                for name in names:
                    self.assertEqual(expected[str(directory / name)], receipt["details"]["files"][name])
        self.assertNotIn("inherit_inventory", rules)
        self.assertNotIn(str(campaign.CONTRACT), expected)
        self.assertFalse(any(Path(name).suffix == ".py" for name in expected))
        binding = rules["source_bindings"]
        self.assertEqual(binding["worker_module"], self.s.worker_module)
        self.assertIn("NOT an execution grant", binding["requirement_contract"])
        for key in ("operation", "layout_id", "target_foot", "phase", "repeats", "lateral_m", "clearance_m",
                "support_fraction", "policy_lr", "action_scale", "reward_variant"):
            self.assertIn(key, binding)

    def test_mode_defaults_operation_bindings_and_idempotence(self):
        for operation, mode in campaign.OPERATIONS.items():
            cfg = dict(mode=mode, operation=operation)
            if mode == "gpu_eval":
                cfg.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            c = self.s.validate_config(cfg)
            self.assertEqual(self.s.validate_config(c), c)
            self.assertEqual((c["layout_id"], c["target_foot"], c["phase"], c["repeats"]),
                ("anchor15", "LEFT_FOOT", "anchor", 1))
            self.assertEqual((c["lateral_m"], c["clearance_m"], c["support_fraction"]), (0., 0., 1.))
            self.assertEqual((c["fixture"], c["variant"], c["policy_lr"], c["action_scale"], c["reward_variant"]),
                ("symmetric_slope15", 0, 1e-4, 1., "rest"))
            del cfg["operation"]
            default = self.s.validate_config(cfg)["operation"]
            self.assertEqual(default, "author" if mode == "pose_opt" else operation)
            for other_mode in campaign.MODES:
                if other_mode != mode:
                    with self.subTest(operation=operation, mode=other_mode), self.assertRaises(ValueError):
                        self.s.validate_config(cfg | dict(operation=operation, mode=other_mode))

    def test_declared_layouts_phases_and_numeric_boundaries(self):
        for region in stage.read_json(campaign.CONTRACT)["candidate_regions"]:
            for phase in campaign.PHASES:
                for foot in ("LEFT_FOOT", "RIGHT_FOOT"):
                    c = self.s.validate_config(dict(layout_id=region["id"], phase=phase, target_foot=foot))
                    self.assertEqual((c["layout_id"], c["phase"], c["target_foot"]), (region["id"], phase, foot))
        for lateral, clearance, support, repeats in ((-.18, 0., 0., 1), (.18, .02, 1., 32)):
            c = self.s.validate_config(dict(lateral_m=lateral, clearance_m=clearance,
                support_fraction=support, repeats=repeats, variant=8, policy_lr=1e-6, action_scale=.1, reward_variant="baseline"))
            self.assertEqual((c["lateral_m"], c["clearance_m"], c["support_fraction"], c["repeats"]),
                (lateral, clearance, support, repeats))

    def test_unknown_keys_strict_types_ranges_and_mode_purity(self):
        bad = [None, [], dict(operation="bc"), dict(operation=["author"]), dict(operation="train"),
            dict(layout_id="unknown"), dict(layout_id=1), dict(target_foot="LEFT_HAND"), dict(target_foot=[]),
            dict(phase="stage3"), dict(phase=True), dict(repeats=True), dict(repeats=0), dict(repeats=33), dict(repeats=1.),
            dict(fixture="symmetric"), dict(fixture="asymmetric_slope15"), dict(fixture=1), dict(variant=True), dict(variant=9),
            dict(policy_lr=1), dict(policy_lr=True), dict(policy_lr=1e-7), dict(policy_lr=3.01e-4), dict(policy_lr=float("nan")),
            dict(action_scale=.09), dict(action_scale=1.01), dict(action_scale=float("inf")), dict(reward_variant="bc"),
            dict(worker_module="scripts.rest_worker"), dict(layout_parameters=[1., 1., 0., 0., 0.]), dict(bc_updates=1),
            dict(mode="pose_opt", updates=65), dict(mode="gpu_eval"), dict(mode="native_qual", nworld=2),
            dict(mode="video_export", updates=1), dict(mode="pose_opt", decisions=1), dict(mode="gpu_validate", updates=1),
            dict(bank_job="../old"), dict(checkpoint_job="a" * 32, checkpoint=".."), dict(mode="gpu_train", nworld=33),
            dict(mode="gpu_train", updates=513), dict(horizon=129), dict(decisions=1001), dict(perturb=1)]
        for key, lo, hi in (("lateral_m", -.18, .18), ("clearance_m", 0., .02), ("support_fraction", 0., 1.)):
            bad += [{key: value} for value in (True, 0, "0.0", None, float("nan"), float("inf"), lo - .001, hi + .001)]
        for config in bad:
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.s.reserve(config, 8)
        self.assertFalse(self.s.directory.exists())

    def test_comparator_grid_PPO_and_single_native_quotas(self):
        for repeats in (1, 32):
            c = self.s.validate_config(dict(mode="gpu_eval", checkpoint_job="a" * 32, checkpoint="checkpoint-1",
                repeats=repeats, decisions=1000, nworld=32))
            self.assertEqual(self.s.quota(c), stage.ZERO | dict(policy_decisions=4 * 2 * repeats * 1000 * 32))
        c = self.s.validate_config(dict(mode="gpu_validate", decisions=1000, nworld=32, repeats=32))
        self.assertEqual(self.s.quota(c), stage.ZERO | dict(policy_decisions=32 * 1000 * 32))
        c = self.s.validate_config(dict(mode="gpu_train", updates=512, nworld=32, horizon=128, decisions=1000))
        self.assertEqual(self.s.quota(c), stage.ZERO | dict(optimizer_updates=4 * 512,
            policy_decisions=32 * (512 * 128 + 2 * 1000)))
        c = self.s.validate_config(dict(updates=64))
        self.assertEqual(self.s.quota(c), stage.ZERO | dict(optimizer_updates=64))
        c = self.s.validate_config(dict(mode="native_qual", decisions=1000, repeats=32))
        self.assertEqual(self.s.quota(c), stage.ZERO | dict(episodes=1, native_intervals=12000, policy_decisions=1000))
        self.assertEqual(self.s.quota(self.s.validate_config(dict(mode="video_export"))), stage.ZERO)

    def test_new_knobs_and_current_sources_are_fingerprint_bound(self):
        first = self.reserve()
        self.s.cancel(first["id"])
        for change in (dict(operation="select"), dict(layout_id="wide_stagger15"), dict(target_foot="RIGHT_FOOT"),
                dict(phase="layout_family"), dict(repeats=2), dict(lateral_m=.18), dict(clearance_m=.02),
                dict(support_fraction=0.), dict(variant=8), dict(policy_lr=1e-6), dict(action_scale=.1),
                dict(reward_variant="baseline")):
            job = self.reserve(**change)
            self.assertNotEqual(job["fingerprint"], first["fingerprint"])
            self.assertEqual(job["sources"], {"synthetic.py": "a" * 64})
            self.assertEqual(stage.read_json(Path(job["output"]) / "request.json")["config"], job["config"])
            self.s.cancel(job["id"])
        job = self.reserve()
        with patch.object(stage, "source_inventory", return_value={"synthetic.py": "b" * 64}):
            final = self.s.cancel(job["id"])
        self.assertEqual(final["state"], "failed")
        self.assertIn("source inventory changed", self.s.status()["halt_reason"])

    def test_serial_open_reservation_and_sticky_close_after_restart(self):
        first = self.reserve()
        for mode in ("pose_opt", "gpu_validate", "gpu_train", "native_qual", "video_export"):
            with self.assertRaisesRegex(RuntimeError, "One open"):
                self.reserve(mode)
        self.s.cancel(first["id"])
        reason = self.s.finish()
        closed = stage.read_json(self.s.directory / "CLOSED.json")
        self.assertEqual(closed["schema"], "stage1_closed_v1")
        self.assertFalse(closed["resource_violation"])
        restarted = campaign.Supervisor(self.s.directory, self.auth)
        self.assertEqual(restarted.finish(), reason)
        self.s.record_hard_stop(first["id"], "late notification")
        self.assertFalse((self.s.directory / "STOP.json").exists())
        for mode in ("pose_opt", "native_qual", "gpu_train", "video_export"):
            with self.assertRaisesRegex(RuntimeError, "halted"):
                restarted.reserve(dict(mode=mode), 8)
        with self.assertRaisesRegex(RuntimeError, "no recovery"):
            restarted.recover()

    def test_selected_policy_closes_training_after_restart_but_allows_evaluation_video(self):
        producer = self.reserve()
        checkpoint = Path(producer["output"]) / "checkpoint-1"
        checkpoint.mkdir()
        stage.write_json(checkpoint / "manifest.json", dict(synthetic=True))
        (checkpoint / "state.npz").write_bytes(b"fake state; never load")
        self.completed(producer)
        stage.write_json(self.s.directory / "POLICY_SELECTED.json", dict(training_ended=True), readonly=True)
        restarted = campaign.Supervisor(self.s.directory, self.auth)
        with self.assertRaisesRegex(RuntimeError, "Training closed"):
            restarted.reserve(dict(mode="gpu_train"), 8)
        for mode in ("gpu_eval", "gpu_validate", "video_export"):
            job = restarted.reserve(dict(mode=mode, checkpoint_job=producer["id"], checkpoint="checkpoint-1"), 8)
            self.assertEqual(restarted.cancel(job["id"])["state"], "cancelled")
        self.assertIsNone(restarted.status()["halt_reason"])

    def test_first_hard_stop_and_historical_bytes_survive_restart(self):
        job = self.reserve()
        before = self.old.read_bytes()
        os.link(self.old, Path(job["output"]) / "alias")
        self.assertTrue(self.s.cancel(job["id"])["details"]["hard_limit"])
        self.assertEqual(self.old.read_bytes(), before)
        stop = (self.s.directory / "STOP.json").read_bytes()
        self.assertEqual(stage.read_json(self.s.directory / "STOP.json")["schema"], "stage1_stop_v1")
        self.s.record_hard_stop(job["id"], "later violation")
        self.assertEqual((self.s.directory / "STOP.json").read_bytes(), stop)
        with self.assertRaises(RuntimeError):
            campaign.Supervisor(self.s.directory, self.auth).reserve(dict(mode="gpu_train"), 8)

    def test_CLI_delegates_and_commands_bind_stage2_identity(self):
        with patch.object(stage, "main", return_value=17) as delegated:
            self.assertEqual(campaign.main(["--status"]), 17)
        delegated.assert_called_once_with(["--status"], supervisor_type=campaign.Supervisor)
        for mode in campaign.MODES:
            cfg = dict(checkpoint_job="a" * 32, checkpoint="checkpoint-1") if mode == "gpu_eval" else {}
            job = dict(id="a" * 32, config=self.s.validate_config(dict(mode=mode) | cfg),
                output=str(self.s.directory / ("a" * 32)), pid=123, process_start=1., started_clock=1.,
                owner_pid=124, owner_start=1., boot_id="fake", runtime_cap_s=8.)
            python = stage.NATIVE if mode in ("native_qual", "video_export") else stage.RUNTIME
            self.assertEqual(self.s.command(job), [str(python), "-B", str(campaign.SCRIPT), "--worker",
                str(Path(job["output"]) / "request.json")])
            self.s._known[job["id"]] = job
            watcher = self.s.watcher_command(job["id"])
            self.assertEqual(watcher[:9], [sys.executable, "-B", str(campaign.SCRIPT), "--watch", job["id"],
                "--directory", str(self.s.directory), "--authorization", str(self.auth)])
            self.assertEqual(json.loads(watcher[10])["id"], job["id"])

    def test_dispatch_requires_proof_and_denies_synthetic_worker_import(self):
        job = self.reserve()
        request = Path(job["output"]) / "request.json"
        with patch.object(stage, "prove_worker", side_effect=stage.HardViolation("no proof")), \
                patch.object(stage.importlib, "import_module", side_effect=AssertionError("No worker import")) as imported:
            self.assertEqual(stage.dispatch(request, self.s), 1)
        imported.assert_not_called()
        self.assertIn("no proof", self.s.status()["halt_reason"])
        (request.parent / "failure.json").unlink()
        with patch.object(stage, "prove_worker", return_value=self.budget(job)), \
                patch.object(stage.importlib, "import_module", side_effect=AssertionError("No synthetic import")) as imported:
            self.assertEqual(stage.dispatch(request, self.s), 1)
        imported.assert_not_called()
        self.assertNotIn("scripts.stage2_worker", sys.modules)

    def test_proven_dispatch_uses_stage2_module_and_common_result_schema(self):
        job = self.reserve(lateral_m=.12, clearance_m=.01, support_fraction=.2)
        budget, events = self.budget(job), []
        def prove(*args):
            events.append("proof")
            return budget
        def load(name):
            self.assertEqual(events, ["proof"])
            self.assertEqual(name, "scripts.stage2_worker")
            events.append("import")
            def run(c, b, output, supervisor):
                self.assertEqual(c, job["config"])
                self.assertIs(b, budget)
                self.assertIs(supervisor, self.s)
                self.assertEqual(output, Path(job["output"]))
                return dict(complete=True)
            return SimpleNamespace(run=run)
        with patch.dict(self.s.rules, unit_test_only=False), patch.dict(os.environ), \
                patch.object(stage, "prove_worker", side_effect=prove), \
                patch.object(stage, "integration_fence", return_value=nullcontext()), \
                patch.object(stage.os, "sched_setaffinity"), patch.object(stage.importlib, "import_module", side_effect=load):
            self.assertEqual(stage.dispatch(Path(job["output"]) / "request.json", self.s), 0)
        self.assertEqual(stage.read_json(Path(job["output"]) / "result.json"),
            dict(complete=True, schema="stage1_result_v1", actual_resources=stage.ZERO))

    def test_real_CPU_proof_with_stage2_CLI_watchdog_no_backends(self):
        job = self.reserve(cap=12)
        guard = """
            import builtins
            original = builtins.__import__
            def guarded(name, *args, **kwargs):
                if name.split('.')[0] in ('mujoco', 'jax', 'warp', 'torch', 'boulder_v1') or name in (
                        'scripts.stage2_worker', 'scripts.rest_worker', 'scripts.stage1_worker'):
                    raise AssertionError('No backend/application imports')
                return original(name, *args, **kwargs)
            builtins.__import__ = guarded
            from scripts import stage2_campaign as campaign
            from scripts import stage1_campaign as stage
            stage.source_inventory = lambda: {'synthetic.py': 'a' * 64}
            stage.Supervisor.graphics = lambda *a: (_ for _ in ()).throw(AssertionError('No GPU queries'))
        """
        watcher = self.s.watcher_command
        def command(identity):
            return [sys.executable, "-B", "-c", textwrap.dedent(guard) + "\ncampaign.main()", *watcher(identity)[3:]]
        code = textwrap.dedent(guard) + textwrap.dedent(f"""
            supervisor = campaign.Supervisor({str(self.s.directory)!r}, {str(self.auth)!r})
            job = supervisor.get({job['id']!r})
            budget = stage.prove_worker(job, supervisor)
            assert budget.actual == stage.ZERO and not budget.native_guard_installed
            stage.write_json(stage.Path(job['output']) / 'result.json',
                dict(schema='stage1_result_v1', complete=True, actual_resources=budget.actual))
        """)
        with patch.object(self.s, "watcher_command", side_effect=command):
            final = self.s.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["state"], "succeeded", str(final) + (Path(job["output"]) / "worker.log").read_text())
        self.assertIsNone(self.s.status()["halt_reason"])
        self.assertFalse(self.s.members(final, exhaustive=True))
        self.assertGreater(final["charged_runtime_s"], 0.)


if __name__ == "__main__":
    unittest.main()
