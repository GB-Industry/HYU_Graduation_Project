"""Offline REST authorization/accounting tests; no physics, GPU queries or learning."""
from contextlib import nullcontext
import builtins
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import rest_campaign as rest
from scripts import stage1_campaign as stage


class RestCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = self.root / "historical-sentinel"
        self.old.write_bytes(b"closed account; never modify or open as SQLite")
        self.rules = stage.read_json(rest.AUTH) | dict(unit_test_only=True,
            approval=dict(by="user", approved=True), old_account_sha256={str(self.old): stage.base.sha(self.old)})
        self.auth = self.root / "authorization.json"
        self.auth.write_text(json.dumps(self.rules))
        self.s = rest.Supervisor(self.root / "runs", self.auth)
        self.enterContext(patch.object(stage, "source_inventory", return_value={"synthetic.py": "a" * 64}))
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("mujoco", "jax", "warp", "torch") or name in (
                    "scripts.rest_worker", "scripts.stage1_worker", "boulder_v1.natural_stance"):
                raise AssertionError("No backend/application imports in offline tests: " + name)
            return original_import(name, *args, **kwargs)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded))
        self.enterContext(patch.object(stage.Supervisor, "graphics", side_effect=AssertionError("No GPU queries")))

    def reserve(self, mode="pose_opt", cap=8, **config):
        return self.s.reserve(dict(mode=mode) | config, cap)

    def completed(self, job, duration=2):
        stage.write_json(Path(job["output"]) / "result.json",
            dict(schema="stage1_result_v1", complete=True, actual_resources=stage.ZERO))
        with self.s.db() as db:
            self.s._put(db, job | dict(state="running", started_clock=100.))
        with patch.object(stage.base, "clock", return_value=100. + duration):
            result = self.s.close(job["id"], "succeeded", verified_end=True)
        self.assertEqual(result["state"], "succeeded", result)
        return result

    def budget(self, job):
        budget = object.__new__(stage.WorkerBudget)
        budget.job, budget.supervisor = job, self.s
        budget.actual = stage.ZERO.copy()
        budget._started_clock = stage.base.clock()
        budget.native_guard_installed = False
        return budget

    def test_stage1_defaults_and_safety_implementation_are_unchanged(self):
        self.assertEqual(stage.Supervisor.authorization_id, stage.AUTH_ID)
        self.assertEqual(stage.Supervisor.canonical_authorization, stage.AUTH)
        self.assertEqual(stage.Supervisor.canonical_directory, stage.RUNS)
        self.assertEqual(stage.Supervisor.worker_script, stage.SCRIPT)
        self.assertEqual(stage.Supervisor.worker_module, "scripts.stage1_worker")
        self.assertEqual(stage.Supervisor.limit_ceilings, dict(aggregate_runtime_s=5400,
            per_job_runtime_s=1800, native_per_job_runtime_s=180, native_episode_starts=3,
            max_native_intervals=6000, max_workers=1, max_application_processes=2,
            aggregate_cpu_tree_rss_bytes=4 * 1024**3, gpu_vram_bytes=5 * 1024**3,
            max_nworld=32, max_updates=256, max_horizon=128, max_decisions=500))
        for name in ("__init__", "db", "quota", "execute", "watch", "cleanup", "members", "usage",
                "graphics", "integrity", "live_integrity", "record_hard_stop", "close", "finish", "recover"):
            self.assertIs(getattr(rest.Supervisor, name), getattr(stage.Supervisor, name))

    def test_unapproved_authorization_cannot_touch_or_create_real_account(self):
        rules = stage.read_json(rest.AUTH)
        self.assertEqual(rules["approval"]["by"], "user")
        self.assertIn("21600", rules["approval"]["evidence"])
        self.assertIn("6 standalone Native", rules["approval"]["evidence"])
        self.assertIn("focused", rules["approval"]["activation_required"].lower())
        before=rest.RUNS.exists()
        rules=rules|dict(approval=rules["approval"]|dict(approved=False))
        with patch.object(stage,"read_json",return_value=rules),patch.object(rest.Supervisor, "_account", side_effect=AssertionError("No real account access")):
            with self.assertRaisesRegex(ValueError, "approved"):
                rest.Supervisor()
        self.assertEqual(rest.RUNS.exists(),before)

    def test_selected_policy_closes_training_without_blocking_evaluation(self):
        self.s.cancel(self.reserve()["id"])
        stage.write_json(self.s.directory/"POLICY_SELECTED.json",dict(training_ended=True))
        with self.assertRaisesRegex(RuntimeError,"Training closed"):
            self.reserve("gpu_train")
        job=self.reserve("gpu_validate")
        self.s.cancel(job["id"])

    def test_flattened_26_historical_pins_plus_report_and_proposal(self):
        rules = stage.read_json(rest.AUTH)
        proposal_path = rest.ROOT / "configs/macro2_resting_qualification_proposal_v1.json"
        proposal = stage.read_json(proposal_path)
        historical = stage.read_json(stage.AUTH)["old_account_sha256"] | {
            row["path"]: row["sha256"] for row in proposal["historical_preservation"]["additional_pins"]}
        self.assertEqual(len(historical), 26)
        report = rest.ROOT / "outputs/macro2-resting-layout-design-v1/report.json"
        expected = historical | {str(report): "89bb21d6e59e3670099d364586f49e20a60d9017abf0c016b3c8b323c21857ed",
            str(proposal_path): "4473f98cedee4e830d5a68a8121084b67418d77969fb0cc75b7be2ad1fddc1f2"}
        self.assertEqual(rules["old_account_sha256"], expected)
        self.assertFalse(any(Path(name).suffix == ".py" for name in expected))
        with patch.object(stage.sqlite3, "connect", side_effect=AssertionError("Never open historical SQLite")), \
                patch.object(self.s, "rules", rules):
            self.s.verify_old_accounts()
        binding = rules["source_bindings"]
        self.assertEqual(binding["worker_module"], rest.Supervisor.worker_module)
        self.assertEqual(binding["environment_module"], "boulder_v1.natural_stance")
        for key in ("policy_lr", "action_scale", "reward_variant"):
            self.assertIn(key, binding)

    def test_strict_authorization_caps_and_identity(self):
        self.assertEqual({k: self.rules[k] for k in self.s.limit_ceilings}, self.s.limit_ceilings)
        bad = dict(authorization_id=stage.AUTH_ID, cleanup_reserve_s=4,
            gpu_capacity_reserve_bytes=1024**3 - 1, unit_test_only=1,
            bc_authorized=True, cloud_authorized=True, push_authorized=True, merge_authorized=True, cost_usd=False)
        for key, ceiling in self.s.limit_ceilings.items():
            for value in (ceiling + 1, 0, True, float(ceiling)):
                self.auth.write_text(json.dumps(self.rules | {key: value}))
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    rest.Supervisor(self.root / "runs", self.auth)
        for key, value in bad.items():
            self.auth.write_text(json.dumps(self.rules | {key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                rest.Supervisor(self.root / "runs", self.auth)
        self.assertFalse(self.s.directory.exists())

    def test_real_alternate_accounts_and_synthetic_aliases_are_rejected(self):
        self.auth.write_text(json.dumps(self.rules | dict(unit_test_only=False)))
        with self.assertRaisesRegex(ValueError, "canonical"):
            rest.Supervisor(self.root / "runs", self.auth)
        self.auth.write_text(json.dumps(self.rules))
        alias = self.root / "alias"
        alias.symlink_to(self.root / "runs")
        with self.assertRaisesRegex(ValueError, "canonical"):
            rest.Supervisor(alias, self.auth)
        auth_alias = self.root / "auth-alias"
        auth_alias.symlink_to(self.auth)
        with self.assertRaises(stage.HardViolation):
            rest.Supervisor(self.root / "runs", auth_alias)

    def test_modes_defaults_fixtures_and_diagnostic_ranges(self):
        for fixture in rest.FIXTURES:
            for variant in range(9):
                c = self.s.validate_config(dict(fixture=fixture, variant=variant))
                self.assertEqual((c["fixture"], c["variant"]), (fixture, variant))
                self.assertEqual(self.s.validate_config(c), c)
        for mode in rest.MODES:
            cfg = dict(mode=mode)
            if mode == "gpu_eval":
                cfg.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            c = self.s.validate_config(cfg)
            self.assertEqual((c["fixture"], c["variant"], c["policy_lr"], c["action_scale"], c["reward_variant"]),
                ("symmetric", 0, 1e-4, 1., "rest"))
            self.assertEqual(c["updates"], 32 if mode in ("pose_opt", "gpu_train") else 0)
        for lr, scale, reward in ((1e-6, .1, "baseline"), (3e-4, 1., "rest")):
            c = self.s.validate_config(dict(policy_lr=lr, action_scale=scale, reward_variant=reward))
            self.assertEqual((c["policy_lr"], c["action_scale"], c["reward_variant"]), (lr, scale, reward))

    def test_unknown_keys_types_and_mode_purity_fail_before_account_creation(self):
        bad = [None, [], dict(mode="bc"), dict(worker_module="scripts.stage1_worker"), dict(bc_updates=1),
            dict(fixture="historical"), dict(fixture=1), dict(variant=True), dict(variant=9), dict(variant=-1),
            dict(policy_lr=1), dict(policy_lr=True), dict(policy_lr=1e-7), dict(policy_lr=3.01e-4),
            dict(policy_lr=float("nan")), dict(action_scale=0.09), dict(action_scale=1.01),
            dict(action_scale=float("inf")), dict(action_scale=True), dict(reward_variant="imitation"),
            dict(mode="pose_opt", updates=65), dict(mode="gpu_eval"), dict(mode="native_qual", nworld=2),
            dict(mode="video_export", updates=1), dict(mode="pose_opt", decisions=1),
            dict(mode="gpu_validate", updates=1), dict(perturb=1), dict(bank_job="../old"),
            dict(checkpoint_job="a" * 32, checkpoint=".."), dict(mode="gpu_train", nworld=33),
            dict(mode="gpu_train", updates=513), dict(horizon=129), dict(decisions=1001)]
        for config in bad:
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.s.reserve(config, 8)
        self.assertFalse(self.s.directory.exists())

    def test_pose_64_and_PPO_four_attempts_per_update_quotas(self):
        c = self.s.validate_config(dict(updates=64))
        self.assertEqual(self.s.quota(c), stage.ZERO | dict(optimizer_updates=64))
        c = self.s.validate_config(dict(mode="gpu_train", updates=512, nworld=32, horizon=128, decisions=1000))
        q = self.s.quota(c)
        self.assertEqual(q["optimizer_updates"], 2048)
        self.assertEqual(q["policy_decisions"], 32 * (512 * 128 + 2 * 1000))
        for mode in rest.MODES:
            cfg = dict(mode=mode)
            if mode == "gpu_eval":
                cfg.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            q = self.s.quota(self.s.validate_config(cfg))
            self.assertEqual(q["episodes"], int(mode == "native_qual"))
            self.assertEqual(q["native_intervals"], 12000 if mode == "native_qual" else 0)
            self.assertEqual((q["teacher"], q["evaluation"]), (0, 0))

    def test_six_nonrefundable_native_slots_do_not_block_gpu_or_video(self):
        for _ in range(6):
            self.s.cancel(self.reserve("native_qual")["id"])
        with self.assertRaisesRegex(RuntimeError, "6 nonrefundable Native slots"):
            self.reserve("native_qual")
        for mode in ("gpu_train", "gpu_validate", "video_export"):
            self.s.cancel(self.reserve(mode)["id"])
        self.assertEqual(self.s.status()["episode_slots_spent"], 6)
        self.assertIsNone(self.s.status()["halt_reason"])

    def test_job_caps_and_exact_21600_active_second_exhaustion(self):
        for mode, cap in (("native_qual", 301), ("gpu_train", 1801), ("pose_opt", 5), ("pose_opt", True)):
            with self.assertRaises(ValueError):
                self.reserve(mode, cap)
        self.s.cancel(self.reserve("native_qual", 300)["id"])
        for _ in range(12):
            self.completed(self.reserve(cap=1800), duration=1800)
        with patch.object(stage.base, "clock", return_value=1e12):
            status = self.s.status()
        self.assertEqual(status["completed_runtime_s"], 21600.)
        self.assertEqual(status["remaining_unreserved_runtime_s"], 0.)
        with self.assertRaisesRegex(RuntimeError, "Aggregate"):
            self.reserve(cap=6)

    def test_ledger_binds_rest_identity_and_never_adopts_stage1(self):
        job = self.reserve()
        with self.s.db() as db:
            self.assertEqual(dict(db.execute("SELECT key,value FROM metadata"))["authorization_id"], rest.AUTH_ID)
            db.execute("UPDATE metadata SET value=? WHERE key='authorization_id'", (stage.AUTH_ID,))
        with self.assertRaisesRegex(stage.HardViolation, "never adopt/reset"):
            self.s.get(job["id"])
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_diagnostic_knobs_are_normalized_and_source_bound(self):
        first = self.reserve()
        self.s.cancel(first["id"])
        for change in (dict(fixture="asymmetric"), dict(variant=8), dict(policy_lr=1e-6),
                dict(action_scale=.1), dict(reward_variant="baseline")):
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

    def test_same_account_sealed_producers_are_rechecked(self):
        producer = self.reserve()
        checkpoint = Path(producer["output"]) / "checkpoint-1"
        checkpoint.mkdir()
        stage.write_json(checkpoint / "manifest.json", dict(synthetic=True))
        (checkpoint / "state.npz").write_bytes(b"fake state; never load")
        self.completed(producer)
        job = self.reserve("gpu_eval", bank_job=producer["id"], checkpoint_job=producer["id"],
            checkpoint="checkpoint-1", trace_job=producer["id"])
        self.s.integrity(job)
        (checkpoint / "state.npz").write_bytes(b"external change")
        with patch.object(stage.subprocess, "Popen", side_effect=AssertionError("No physical launch")):
            with self.assertRaisesRegex(stage.HardViolation, "changed"):
                self.s.execute(job)
        self.assertIsNotNone(self.s.status()["halt_reason"])

    def test_native_aliases_share_all_12000_metered_calls(self):
        job = self.reserve("native_qual")
        budget = self.budget(job)
        public, private = (ModuleType(name) for name in ("mujoco", "mujoco._functions"))
        calls = []
        def step(*args):
            calls.append(1)
        public.mj_step = private.alias = step
        budget.charge("episodes")
        with patch.object(budget, "check"), stage.integration_fence(budget, [public, private]):
            for _ in range(6000):
                public.mj_step(None, None)
                private.alias(None, None)
            with self.assertRaisesRegex(stage.HardViolation, "quota"):
                private.alias(None, None)
        self.assertEqual(len(calls), 12000)
        self.assertEqual(budget.actual["native_intervals"], 12000)
        self.assertFalse(budget.native_guard_installed)
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_sticky_close_and_hard_stop_survive_restart(self):
        job = self.reserve()
        self.s.cancel(job["id"])
        reason = self.s.finish()
        self.assertFalse(stage.read_json(self.s.directory / "CLOSED.json")["resource_violation"])
        restarted = rest.Supervisor(self.s.directory, self.auth)
        self.assertEqual(restarted.finish(), reason)
        self.s.record_hard_stop(job["id"], "late notification")
        self.assertFalse((self.s.directory / "STOP.json").exists())
        for mode in ("pose_opt", "native_qual", "gpu_train", "video_export"):
            with self.assertRaisesRegex(RuntimeError, "halted"):
                restarted.reserve(dict(mode=mode), 8)
        with self.assertRaisesRegex(RuntimeError, "no recovery"):
            restarted.recover()

    def test_artifact_alias_stops_without_modifying_historical_bytes(self):
        job = self.reserve()
        before = self.old.read_bytes()
        os.link(self.old, Path(job["output"]) / "alias")
        self.assertTrue(self.s.cancel(job["id"])["details"]["hard_limit"])
        self.assertEqual(self.old.read_bytes(), before)
        first = (self.s.directory / "STOP.json").read_bytes()
        self.s.record_hard_stop(job["id"], "later violation")
        self.assertEqual((self.s.directory / "STOP.json").read_bytes(), first)
        with self.assertRaises(RuntimeError):
            rest.Supervisor(self.s.directory, self.auth).reserve(dict(mode="gpu_train"), 8)

    def test_canonical_commands_and_exact_watcher_account(self):
        for mode in rest.MODES:
            cfg = dict(checkpoint_job="a" * 32, checkpoint="checkpoint-1") if mode == "gpu_eval" else {}
            c = self.s.validate_config(dict(mode=mode) | cfg)
            job = dict(id="a" * 32, config=c, output=str(self.s.directory / ("a" * 32)), pid=123,
                process_start=1., started_clock=1., owner_pid=124, owner_start=1., boot_id="fake", runtime_cap_s=8.)
            python = stage.NATIVE if mode in ("native_qual", "video_export") else stage.RUNTIME
            self.assertEqual(self.s.command(job), [str(python), "-B", str(rest.SCRIPT), "--worker",
                str(Path(job["output"]) / "request.json")])
            self.s._known[job["id"]] = job
            watcher = self.s.watcher_command(job["id"])
            self.assertEqual(watcher[:5], [sys.executable, "-B", str(rest.SCRIPT), "--watch", job["id"]])
            self.assertEqual(watcher[5:9], ["--directory", str(self.s.directory), "--authorization", str(self.auth)])

    def test_dispatch_cannot_import_worker_without_proof_or_for_synthetic_account(self):
        job = self.reserve()
        request = Path(job["output"]) / "request.json"
        with patch.object(stage, "prove_worker", side_effect=stage.HardViolation("no proof")), \
                patch.object(stage.importlib, "import_module", side_effect=AssertionError("No worker import")) as imported:
            self.assertEqual(stage.dispatch(request, self.s), 1)
        imported.assert_not_called()
        self.assertIn("no proof", self.s.status()["halt_reason"])
        self.assertNotIn("scripts.rest_worker", sys.modules)
        # Even a stubbed proof cannot turn a synthetic account into dispatch authority.
        (Path(job["output"]) / "failure.json").unlink()
        with patch.object(stage, "prove_worker", return_value=self.budget(job)), \
                patch.object(stage.importlib, "import_module", side_effect=AssertionError("No synthetic import")):
            self.assertEqual(stage.dispatch(request, self.s), 1)

    def test_proven_dispatch_uses_class_module_only_and_generic_receipt(self):
        job = self.reserve(policy_lr=3e-4, action_scale=.1, reward_variant="baseline")
        budget, events = self.budget(job), []
        def prove(*args):
            events.append("proof")
            return budget
        def load(name):
            self.assertEqual(events, ["proof"])
            self.assertEqual(name, rest.Supervisor.worker_module)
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
        result = stage.read_json(Path(job["output"]) / "result.json")
        self.assertEqual(result, dict(complete=True, schema="stage1_result_v1", actual_resources=stage.ZERO))

    def test_watchdog_account_failure_cleans_cached_identity_first(self):
        job = self.reserve()
        cached = job | dict(pid=99999998, process_start=1., owner_pid=os.getpid(),
            owner_start=stage.base.process_start(os.getpid()), started_clock=stage.base.clock())
        events = []
        with patch.object(self.s, "get", side_effect=sqlite3.OperationalError("offline locked ledger")), \
                patch.object(self.s, "cleanup", side_effect=lambda owned: events.append(("cleanup", owned["pid"])) or True), \
                patch.object(self.s, "record_hard_stop", side_effect=lambda *args: events.append(("stop", args[1]))):
            self.s.watch(job["id"], cached)
        self.assertEqual(events[0], ("cleanup", cached["pid"]))
        self.assertEqual(events[1][0], "stop")

    def test_launcher_deadline_is_independent_of_stalled_CPU_guardian(self):
        job = self.reserve(cap=6)
        sleeper = [sys.executable, "-B", "-c", "import time; time.sleep(20)"]
        with patch.object(self.s, "watcher_command", return_value=sleeper):
            final = self.s.execute(job, sleeper)
        self.assertEqual(final["state"], "failed")
        self.assertIn("Launcher runtime deadline", self.s.status()["halt_reason"])
        self.assertLess(final["charged_runtime_s"], 6.)
        self.assertFalse(self.s.members(final, exhaustive=True))

    def test_real_CPU_proof_with_rest_CLI_watchdog_and_no_backends(self):
        job = self.reserve(cap=12)
        guard = """
            import builtins
            original = builtins.__import__
            def guarded(name, *args, **kwargs):
                if name.split('.')[0] in ('mujoco', 'jax', 'warp', 'torch') or name in (
                        'scripts.rest_worker', 'scripts.stage1_worker', 'boulder_v1.natural_stance'):
                    raise AssertionError('No backend/application import')
                return original(name, *args, **kwargs)
            builtins.__import__ = guarded
            from scripts import rest_campaign as rest
            from scripts import stage1_campaign as stage
            stage.source_inventory = lambda: {'synthetic.py': 'a' * 64}
            stage.Supervisor.graphics = lambda *a: (_ for _ in ()).throw(AssertionError('No GPU queries'))
        """
        watcher = self.s.watcher_command
        def command(identity):
            return [sys.executable, "-B", "-c", textwrap.dedent(guard) + "\nrest.main()", *watcher(identity)[3:]]
        code = textwrap.dedent(guard) + textwrap.dedent(f"""
            supervisor = rest.Supervisor({str(self.s.directory)!r}, {str(self.auth)!r})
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
