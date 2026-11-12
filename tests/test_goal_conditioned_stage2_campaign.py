"""Native Python synthetic tests; every write/SQL account stays in /tmp/opencode.

Run: .venv/bin/python -B tests/test_goal_conditioned_stage2_campaign.py
No engine, real SQL, worker process, GPU query or real authorization generation.
"""
import builtins
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
ORIGINAL_IMPORT = builtins.__import__


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    workers = {"goal_conditioned_stage2_worker", "long_stage2_worker", "stage2_worker",
        "rest_worker", "stage1_worker", "movement_preparation_worker"}
    if (name.split(".")[0] in ("mujoco", "jax", "warp", "torch", "boulder_v1", "optax", "OpenGL")
            or name.removeprefix("scripts.") in workers
            or name == "scripts" and set(fromlist or ()) & workers):
        raise AssertionError("No engine/worker imports: " + name)
    return ORIGINAL_IMPORT(name, globals, locals, fromlist, level)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    from scripts import goal_conditioned_stage2_campaign as campaign
    from scripts import prepare_goal_conditioned_authorization as prepare
    import test_long_stage2_campaign as old_tests

long, stage = campaign.long, campaign.stage
ZERO = dict(episodes=0, evaluation=0, teacher=0, policy_decisions=0, native_intervals=0, optimizer_updates=0)
MEMORY = dict(total_bytes=64 * campaign.GIB, effective_limit_bytes=64 * campaign.GIB,
    available_bytes=38 * campaign.GIB, cgroups=[])
GOAL = dict(schema="movement_preparation_goal_v1", id="synthetic-cross", scenario="cross_body",
    objective="unload", target_foot="LF", next_contact=dict(limb="LF", position_m3=[.3, -.1, .4],
        normal3=[0., -1., 0.], half_size_m3=[.06, .075, .03]))


class GoalConditionedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = self.root / "old.sqlite3"
        self.old.write_bytes(b"hash only: never open historical SQL")
        self.old_stop = self.root / "old-STOP.json"
        self.old_stop.write_bytes(b'{"reason":"permanently halted historical sentinel"}\n')
        self.source = self.root / "synthetic.py"
        self.source.write_bytes(b"# exact synthetic source; never executed\n")
        self.sources = {self.source.name: stage.base.sha(self.source)}
        self.rules = campaign.RESOURCE_AUTHORITY | dict(authorization_id=campaign.AUTH_ID,
            quota_contract=campaign.QUOTA_CONTRACT, quota_version=2, unit_test_only=True,
            approval=dict(by="user", approved=True, evidence="synthetic fixture, not real authority"),
            native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
            bc_authorized=False, cloud_authorized=False, push_authorized=False, merge_authorized=False, cost_usd=0,
            old_account_sha256={str(p): stage.base.sha(p) for p in (self.old, self.old_stop)})
        self.auth = self.root / "authorization.json"
        stage.write_json(self.auth, self.rules)
        connect = sqlite3.connect
        def temporary_connect(database, *args, **kwargs):
            name = os.fspath(database)
            if name != ":memory:" and not name.startswith(("/tmp/opencode/", "file:///tmp/opencode/")):
                raise AssertionError("No real SQL: " + name)
            return connect(database, *args, **kwargs)
        self.enterContext(patch.object(sqlite3, "connect", side_effect=temporary_connect))
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(stage.subprocess, "Popen", side_effect=AssertionError("No process launch")))
        self.enterContext(patch.object(long.shutil, "which", side_effect=AssertionError("No GPU query")))
        self.enterContext(patch.object(long, "ROOT", self.root))
        self.enterContext(patch.object(stage, "source_inventory", return_value=self.sources))
        self.enterContext(patch.object(long, "memory_snapshot", return_value=MEMORY))
        self.s = campaign.Supervisor(self.root / "runs", self.auth)

    def reserve(self, mode="pose_opt", cap=8, **config):
        return self.s.reserve(dict(mode=mode) | config, cap)

    def test_thin_identity_preserves_all_lifecycle_methods_and_source_root(self):
        self.assertEqual(campaign.AUTH_ID, "macro2-stage2-goal-conditioned-v1")
        self.assertEqual(campaign.AUTH, ROOT / "configs/macro2_stage2_goal_conditioned_authorization_v1.json")
        self.assertEqual(campaign.RUNS, ROOT / "outputs/macro2-stage2-goal-conditioned-v1")
        self.assertEqual(campaign.ROOT, ROOT)
        self.assertEqual(long.SCRIPT.parents[1], ROOT)
        self.assertEqual(self.s.worker_module, "scripts.goal_conditioned_stage2_worker")
        self.assertTrue(issubclass(campaign.Supervisor, long.Supervisor))
        for name in ("reserve", "_validate_job", "execute", "watch", "cleanup", "members", "close", "db",
                "recover", "finish", "get", "status", "integrity", "live_integrity", "record_hard_stop",
                "usage", "graphics", "memory", "_put", "native_episode_limit", "command", "watcher_command"):
            with self.subTest(method=name):
                self.assertIs(getattr(campaign.Supervisor, name), getattr(long.Supervisor, name))
        self.assertIs(self.s.connection_factory, long.LongBoundedConnection)
        self.assertEqual(self.s.worker_startup_deadline_s, 15.)
        self.assertEqual(self.s.default_runtime_cap_s, 7200)
        self.assertIsNone(self.s.native_episode_limit())
        self.assertEqual({k: self.rules[k] for k in self.s.limit_ceilings}, self.s.limit_ceilings)
        job = self.reserve()
        self.assertEqual(self.s.command(job), [str(stage.RUNTIME), "-B", str(campaign.SCRIPT), "--worker",
            str(Path(job["output"]) / "request.json")])

    def test_exact_quota_and_resource_authority_rejected_before_account_inspection(self):
        invalid = [(key, value) for key, expected in campaign.RESOURCE_AUTHORITY.items()
            for value in ("missing", True, str(expected), 0, (expected + 1) if type(expected) is int else 1)]
        invalid += [("quota_contract", value) for value in ("missing", None, "parent", [], {})]
        invalid += [("quota_version", value) for value in ("missing", None, True, 1, 3, 2., "2", [])]
        invalid += [("approval", dict(by="user", approved=False)), ("bc_authorized", True)]
        bad_account = self.root / "already-present-account"
        bad_account.mkdir()
        sentinel = bad_account / "not-a-ledger"
        sentinel.write_bytes(b"must never inspect or change")
        for index, (key, value) in enumerate(invalid):
            bad = self.rules.copy()
            if value == "missing":
                bad.pop(key)
            else:
                bad[key] = value
            path = self.root / f"bad-{index}.json"
            path.write_text(json.dumps(bad), encoding="ascii")
            with self.subTest(key=key, value=value), patch.object(stage.Supervisor, "_account",
                    side_effect=AssertionError("Invalid authority must not inspect an account")), self.assertRaises(ValueError):
                campaign.Supervisor(bad_account, path)
        self.assertEqual(list(bad_account.iterdir()), [sentinel])
        self.assertFalse(self.s.directory.exists())

    def test_goal_catalog_and_native_options_are_explicit_idempotent_and_bounded(self):
        catalog = [GOAL, GOAL | dict(id="right", target_foot="RF")]
        c = self.s.validate_config(dict(operation="validate", mode="gpu_validate", nworld=6,
            movement_goal_catalog=catalog))
        self.assertEqual(len(c["movement_goals"]), 6)
        self.assertEqual([goal["target_foot"] for goal in c["movement_goals"]], ["LF", "RF"]*3)
        self.assertEqual(self.s.validate_config(c), c)
        rate = self.s.validate_config(c | dict(movement_action="posture_rates"))
        self.assertEqual(rate["movement_action"], "posture_rates")
        self.assertEqual(self.s.validate_config(rate), rate)
        framed = self.s.validate_config(rate | dict(movement_frame="canonical_LF_v2"))
        self.assertEqual(self.s.validate_config(framed), framed)
        progress = self.s.validate_config(framed | dict(movement_reward="progress_v2"))
        self.assertEqual(self.s.validate_config(progress), progress)
        self.assertNotIn("movement_reward", framed)
        for reward in (None, "v1", "unversioned", True):
            with self.assertRaises(ValueError):
                self.s.validate_config(framed | dict(movement_reward=reward))
        self.assertNotIn("movement_frame", rate)
        for frame in (None, "canonical_RF", "physical", True):
            with self.assertRaises(ValueError):
                self.s.validate_config(rate | dict(movement_frame=frame))
        native = self.s.validate_config(dict(operation="native", mode="native_qual", movement_goals=[GOAL],
            native_control="positive", trace_world=0))
        self.assertEqual(self.s.validate_config(native), native)
        for changes in (dict(movement_goal_catalog=[]), dict(movement_goal_catalog=[GOAL]*17),
                dict(movement_goal_catalog=[GOAL, GOAL]), dict(native_control="positive"), dict(trace_world=True)):
            with self.assertRaises(ValueError):
                self.s.validate_config(dict(mode="gpu_validate", operation="validate") | changes)

    def test_strict_frozen_config_contract_and_defaults(self):
        for mode in stage.MODES:
            cfg = dict(mode=mode)
            if mode == "gpu_eval":
                cfg.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            original = json.dumps(cfg)
            normalized = self.s.validate_config(cfg)
            self.assertEqual(json.dumps(cfg), original)
            self.assertEqual(normalized["quota_contract"], campaign.QUOTA_CONTRACT)
            self.assertIs(type(normalized["quota_version"]), int)
            self.assertEqual(normalized["quota_version"], 2)
            self.assertEqual(self.s.validate_config(normalized), normalized)
            self.assertNotIn("movement_goals", normalized)
            for key in ("quota_contract", "quota_version"):
                missing = {k: v for k, v in normalized.items() if k != key}
                with self.assertRaisesRegex(ValueError, "quota_contract/quota_version"):
                    self.s.quota(missing)
        for key, values in (("quota_version", (None, True, False, 0, 1, 3, -1, 2., "2", [], {}, float("nan"))),
                ("quota_contract", (None, True, "", "long_stage2", [], {}))):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.s.reserve({key: value}, 8)
        self.assertFalse(self.s.directory.exists())

    def test_all_operation_mode_bindings_and_future_expansion_capability(self):
        for operation, mode in campaign.OPERATIONS.items():
            cfg = dict(mode=mode, operation=operation)
            if mode == "gpu_eval":
                cfg.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            c = self.s.validate_config(cfg)
            self.assertEqual(c["operation"], operation)
            self.assertEqual(self.s.validate_config(c), c)
            for wrong in set(stage.MODES) - {mode}:
                with self.subTest(operation=operation, mode=wrong), self.assertRaises(ValueError):
                    self.s.validate_config(cfg | dict(mode=wrong))
        for cfg in (dict(operation=None), dict(operation=[]), dict(operation="arbitrary"), dict(mode=[]),
                dict(mode="arbitrary"), dict(worker_module="scripts.long_stage2_worker"),
                dict(mode="gpu_train", nworld=33), dict(mode="gpu_train", updates=8193),
                dict(horizon=129), dict(decisions=4001), dict(updates=65), dict(expansion={})):
            with self.subTest(config=cfg), self.assertRaises(ValueError):
                self.s.validate_config(cfg)
        for phase in ("anchor", "layout_family", "qualified_randomization"):
            c = self.s.validate_config(dict(mode="gpu_train", phase=phase))
            self.assertEqual(c["phase"], phase)
        with patch.dict(self.s.rules, unit_test_only=False):
            for cap in (3599, 10801):
                with self.assertRaises(ValueError):
                    self.s.reserve(dict(mode="gpu_train"), cap)
        self.assertFalse(self.s.directory.exists())

    def test_optional_pure_goals_keep_inherited_validation_and_no_expansion_ban(self):
        for nworld, goals in ((1, [GOAL]), (2, [GOAL]), (2, [GOAL, GOAL])):
            for phase in ("anchor", "layout_family", "qualified_randomization"):
                cfg = dict(mode="gpu_train", nworld=nworld, movement_goals=goals, phase=phase)
                before = json.dumps(cfg)
                c = self.s.validate_config(cfg)
                self.assertEqual(json.dumps(cfg), before)
                self.assertEqual(c["task_goal"], "movement_preparation")
                self.assertEqual(c["movement_action"], "motor_rates")
                self.assertEqual(self.s.validate_config(c), c)
        for cfg in (dict(movement_goals=[]), dict(nworld=3, movement_goals=[GOAL, GOAL]),
                dict(movement_goals=[GOAL | dict(technique="backstep")]),
                dict(movement_goals=[GOAL], movement_action="scripted"), dict(movement_action="motor_rates")):
            with self.subTest(config=cfg), self.assertRaises(ValueError):
                self.s.validate_config(dict(mode="gpu_validate") | cfg)

    def test_legacy_probe_normalizes_without_mutation_or_learning_and_requires_no_goal(self):
        cfg = dict(operation="legacy_probe", mode="gpu_validate", model_variant="legacy")
        original = json.dumps(cfg)
        c = self.s.validate_config(cfg)
        self.assertEqual(json.dumps(cfg), original)
        self.assertEqual(c["updates"], 0)
        self.assertNotIn("movement_goals", c)
        self.assertEqual(self.s.quota(c), ZERO | dict(policy_decisions=32 * 256))
        self.assertEqual(self.s.validate_config(c), c)
        for changes in (dict(movement_goals=None), dict(movement_goals=[GOAL]), dict(movement_action=None),
                dict(updates=1), dict(mode="gpu_train")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.s.validate_config(cfg | changes)
        old = object.__new__(long.Supervisor)
        old.rules = self.rules
        before = old.validate_config(dict(mode="gpu_validate"))
        self.s.validate_config(cfg)
        self.assertEqual(old.validate_config(before), before)
        self.assertEqual(before["operation"], "validate")
        with self.assertRaises(ValueError):
            old.validate_config(cfg)

    def test_all_six_quota_formulas_are_frozen_independent_of_every_parent(self):
        configs = []
        for mode in stage.MODES:
            cfg = dict(mode=mode)
            if mode == "gpu_eval":
                cfg.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1", repeats=32, nworld=32, decisions=4000)
            elif mode == "gpu_validate":
                cfg.update(nworld=32, decisions=4000)
            elif mode == "native_qual":
                cfg.update(decisions=4000)
            configs.append(self.s.validate_config(cfg))
        expected = [ZERO | dict(optimizer_updates=32), ZERO | dict(policy_decisions=4096000),
            ZERO | dict(optimizer_updates=128, policy_decisions=2024),
            ZERO | dict(policy_decisions=40960000), ZERO | dict(episodes=1, native_intervals=30000, policy_decisions=4000), ZERO]
        with patch.object(long.Supervisor, "quota", side_effect=AssertionError("No parent formula")), \
                patch.object(long.stage2.Supervisor, "quota", side_effect=AssertionError("No Stage2 formula")), \
                patch.object(stage.Supervisor, "quota", side_effect=AssertionError("No Stage1 formula")), \
                patch.object(stage, "ZERO", {"future_parent_counter": 999}):
            for c, q in zip(configs, expected):
                with self.subTest(mode=c["mode"]):
                    actual = self.s.quota(c)
                    self.assertEqual(actual, q)
                    self.assertEqual(set(actual), set(ZERO))
                    self.assertTrue(all(type(v) is int for v in actual.values()))
            for updates in (0, 63, 64, 65, 128, 8192):
                c = self.s.validate_config(dict(mode="gpu_train", updates=updates, horizon=128, nworld=32))
                self.assertEqual(self.s.quota(c), ZERO | dict(optimizer_updates=4 * updates,
                    policy_decisions=32 * (updates * 128 + (updates // 64 + 2) * 500)))

    def test_reservation_contract_fingerprint_archive_and_counter_room(self):
        job = self.reserve("gpu_train", cap=7200, updates=8192, nworld=32, horizon=64, decisions=500)
        self.assertEqual(job["quota"], ZERO | dict(optimizer_updates=32768, policy_decisions=18857216))
        output = Path(job["output"])
        self.assertEqual(stage.read_json(output / "request.json"), job)
        self.assertEqual(stage.read_json(output / "sourcezip.json")["sources"], self.sources)
        with zipfile.ZipFile(output / "source.zip") as archive:
            self.assertEqual(archive.read(self.source.name), self.source.read_bytes())
        self.assertEqual(job["fingerprint"], hashlib.sha256(json.dumps(
            dict(config=job["config"], sources=self.sources), sort_keys=True).encode()).hexdigest())
        budget = object.__new__(stage.WorkerBudget)
        budget.job, budget.supervisor, budget.actual = job, self.s, ZERO.copy()
        with patch.object(budget, "check"):
            for amount in (32 * 500, 32 * 8192 * 64, 32 * (8192 // 64 + 1) * 500):
                budget.charge("policy_decisions", amount)
        self.assertEqual(budget.actual["policy_decisions"], 18857216)
        with patch.object(long.Supervisor, "quota", side_effect=AssertionError("Parent formula drift")):
            self.assertEqual(self.s.get(job["id"]), job)
            self.s.integrity(job)
        for key in ("quota_contract", "quota_version"):
            cfg = {k: v for k, v in job["config"].items() if k != key}
            with self.assertRaises(stage.HardViolation):
                self.s._validate_job(job | dict(config=cfg))
        self.s.cancel(job["id"])

    def test_legacy_unversioned_defaults_and_quotas_remain_byte_unchanged(self):
        old = object.__new__(long.Supervisor)
        old.rules = self.rules
        cfg = dict(mode="gpu_train", nworld=32, updates=8192, horizon=64, decisions=500)
        c = old.validate_config(cfg)
        frozen = json.dumps(c)
        self.assertNotIn("quota_contract", c)
        self.assertNotIn("quota_version", c)
        for _ in range(3):
            self.s.validate_config(cfg)
            self.assertEqual(json.dumps(old.validate_config(c)), frozen)
            self.assertEqual(old.quota(c)["policy_decisions"], 18841216)
            self.assertEqual(old.quota(c | dict(quota_version=2))["policy_decisions"], 18857216)
        self.assertEqual(stage.SQLITE_TIMEOUT_S, .75)
        for cls in (stage.Supervisor, long.stage2.rest.Supervisor, long.stage2.Supervisor):
            self.assertIs(cls.connection_factory, stage.BoundedConnection)
            self.assertEqual(cls.worker_startup_deadline_s, 3.)

    def test_reused_long_SQL_connection_deadlines(self):
        old_tests.LongStage2Tests.test_connection_factory_deadlines_and_legacy_defaults_are_unchanged(self)

    def test_reused_long_SQL_lock_expiry_and_sticky_STOP(self):
        with patch.object(old_tests, "campaign", campaign):
            old_tests.LongStage2Tests.test_exclusive_lock_beyond_three_seconds_expires_and_STOP_stays_sticky(self)
        self.s.verify_old_accounts()

    def test_reused_long_SQL_corruption_is_not_retried(self):
        old_tests.LongStage2Tests.test_long_connection_does_not_retry_corruption(self)

    def test_reused_long_SQL_read_locks_release_before_validation(self):
        old_tests.LongStage2Tests.test_status_and_get_release_DELETE_read_lock_before_delayed_validation(self)

    def test_reused_long_malformed_status_sticky_STOP_without_poller_hashing(self):
        old_tests.LongStage2Tests.test_malformed_status_sticky_stop_and_no_hashing_in_pollers(self)


class AuthorizationBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        configs = self.root / "configs"
        configs.mkdir()
        outputs = self.root / "outputs"
        outputs.mkdir()
        self.old_runs = outputs / "old-long"
        self.old_runs.mkdir()
        self.old_auth = configs / "old-long.json"
        self.target = configs / "new.json"
        self.pins = {}
        for index in range(99):
            path = self.root / f"history-{index}.sqlite3"
            path.write_bytes(f"hash-only historical sentinel {index}".encode())
            self.pins[str(path)] = stage.base.sha(path)
        stage.write_json(self.old_auth, dict(authorization_id=long.AUTH_ID, old_account_sha256=self.pins))
        for name in ("ledger.sqlite3", "STOP.json", "sealed-result.json", "sealed-checkpoint.npz", "source.zip"):
            (self.old_runs / name).write_bytes(("never execute: " + name).encode())
        self.preservation = {str(p): stage.base.sha(p) for p in [self.old_auth, *self.old_runs.iterdir()]}
        self.report = dict(historical_pins=self.pins, preservation_sha256=self.preservation)
        self.sources = {"scripts/synthetic.py": "c" * 64}
        self.head = "a" * 40
        self.grant = "Latest explicit synthetic user grant: one independent 24h aggregate account; all prior STOPs preserved."
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No real or historical SQL")))
        self.enterContext(patch.object(long.Supervisor, "__init__", side_effect=AssertionError("No supervisor creation")))
        self.enterContext(patch.object(prepare, "ROOT", self.root))
        self.enterContext(patch.object(campaign, "AUTH", self.target))
        self.enterContext(patch.object(campaign, "RUNS", outputs / "new"))
        self.enterContext(patch.object(long, "AUTH", self.old_auth))
        self.enterContext(patch.object(long, "RUNS", self.old_runs))
        self.enterContext(patch.object(stage, "source_inventory", return_value=self.sources))
        self.analyze = self.enterContext(patch.object(prepare.audit, "analyze", return_value=self.report))
        self.verify = self.enterContext(patch.object(prepare.audit.base, "verify_preservation",
            wraps=prepare.audit.base.verify_preservation))
        self.git = self.enterContext(patch.object(prepare.subprocess, "run", side_effect=lambda cmd, **kw:
            SimpleNamespace(stdout="" if cmd[1] == "status" else self.head + "\n")))

    def test_exclusive_generated_authority_flattens_full_preservation_and_binds_base(self):
        rules = prepare.prepare_authorization(self.head, self.grant)
        self.analyze.assert_called_once_with(self.old_runs, self.old_auth)
        self.assertEqual(self.verify.call_count, 2)
        self.assertEqual(rules["old_account_sha256"], self.pins | self.preservation)
        self.assertEqual(rules["long_account_preservation_sha256"], self.preservation)
        self.assertEqual(rules["base_git_commit"], self.head)
        self.assertEqual(rules["base_source_inventory"], self.sources)
        self.assertEqual(rules["base_source_inventory_sha256"], hashlib.sha256(json.dumps(
            self.sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest())
        self.assertEqual(rules["approval"]["evidence"], self.grant)
        self.assertEqual(rules["source_bindings"]["operations"], campaign.OPERATIONS)
        self.assertEqual(rules["source_bindings"]["worker_module"], campaign.Supervisor.worker_module)
        self.assertEqual({k: rules[k] for k in campaign.RESOURCE_AUTHORITY}, campaign.RESOURCE_AUTHORITY)
        self.assertEqual(stage.read_json(self.target), rules)
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o400)
        before = self.target.read_bytes()
        with self.assertRaises(FileExistsError):
            prepare.prepare_authorization(self.head, self.grant)
        self.assertEqual(self.target.read_bytes(), before)
        prepare.audit.base.verify_hashes(self.pins | self.preservation)
        self.assertFalse(campaign.RUNS.exists())

    def test_uncommitted_or_wrong_base_and_missing_grant_never_publish(self):
        for base, grant in (("b" * 40, self.grant), (self.head[:7], self.grant), (self.head, "")):
            with self.subTest(base=base, grant=grant), self.assertRaises(ValueError):
                prepare.prepare_authorization(base, grant)
        with patch.object(prepare.subprocess, "run", side_effect=lambda cmd, **kw:
                SimpleNamespace(stdout=" M scripts/new.py\n" if cmd[1] == "status" else self.head + "\n")):
            with self.assertRaisesRegex(ValueError, "Commit the consolidated base"):
                prepare.prepare_authorization(self.head, self.grant)
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_changed_pins_fail_closed_without_publication(self):
        Path(next(iter(self.pins))).write_bytes(b"changed historical evidence")
        with self.assertRaises(prepare.audit.AuditError):
            prepare.prepare_authorization(self.head, self.grant)
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_incomplete_pin_inventory_is_not_silently_upgraded(self):
        self.old_auth.write_text(json.dumps(dict(authorization_id=long.AUTH_ID,
            old_account_sha256=dict(list(self.pins.items())[:-1]))), encoding="ascii")
        with self.assertRaisesRegex(ValueError, "99 historical pins"):
            prepare.prepare_authorization(self.head, self.grant)
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_missing_preservation_and_source_drift_fail_closed(self):
        self.report["preservation_sha256"] = {p: h for p, h in self.preservation.items() if not p.endswith("STOP.json")}
        with self.assertRaisesRegex(ValueError, "Missing old long account"):
            prepare.prepare_authorization(self.head, self.grant)
        self.report["preservation_sha256"] = self.preservation
        with patch.object(stage, "source_inventory", side_effect=[self.sources, {"changed.py": "d" * 64}]):
            with self.assertRaisesRegex(ValueError, "inventory changed"):
                prepare.prepare_authorization(self.head, self.grant)
        self.assertFalse(self.target.exists())

    def test_existing_account_never_adopted_or_modified(self):
        campaign.RUNS.mkdir()
        stop = campaign.RUNS / "STOP.json"
        stop.write_bytes(b"sticky new-account STOP sentinel")
        with self.assertRaises(FileExistsError):
            prepare.prepare_authorization(self.head, self.grant)
        self.assertEqual(stop.read_bytes(), b"sticky new-account STOP sentinel")
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
