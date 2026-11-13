"""Synthetic /tmp/opencode accounts only; no real SQL, GPU, worker or engine.

Run: .venv/bin/python -B tests/test_contact_task_campaign.py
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
    workers = {"contact_task_worker", "goal_conditioned_stage2_worker", "long_stage2_worker",
        "stage2_worker", "rest_worker", "stage1_worker", "movement_preparation_worker",
        "contact_task_native", "contact_task_video", "contact_task_legacy"}
    if (name.split(".")[0] in ("mujoco", "jax", "warp", "torch", "boulder_v1", "optax", "OpenGL")
            or name.removeprefix("scripts.") in workers
            or name == "scripts" and set(fromlist or ()) & workers):
        raise AssertionError("No backend/worker import: " + name)
    return ORIGINAL_IMPORT(name, globals, locals, fromlist, level)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    from scripts import contact_task_campaign as campaign
    from scripts import prepare_contact_task_authorization as prepare
    import test_long_stage2_campaign as long_tests

long, stage = campaign.long, campaign.stage
ZERO = dict(episodes=0, evaluation=0, teacher=0, policy_decisions=0, native_intervals=0, optimizer_updates=0)
MEMORY = dict(total_bytes=64 * campaign.GIB, effective_limit_bytes=64 * campaign.GIB,
    available_bytes=38 * campaign.GIB, cgroups=[])
CONTACTS = dict(LEFT_HAND="left_hand", RIGHT_HAND="right_hand", LEFT_FOOT="left_foot", RIGHT_FOOT="right_foot")
REST = dict(schema="contact_task_v1", id="synthetic-rest", operation="rest", moving_limb=None,
    target_hold=None, source_contacts=CONTACTS, required_during=list(CONTACTS), desired_after=CONTACTS,
    desired_force_ratio=1, stable_window_s=1, target_tolerance_m=.01, target_landing_required=False)


class ContactTaskTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = self.root / "old.sqlite3"
        self.old.write_bytes(b"hash-only historical sentinel, not SQL")
        self.old_stop = self.root / "old-STOP.json"
        self.old_stop.write_bytes(b'{"reason":"permanent historical STOP"}\n')
        self.source = self.root / "synthetic.py"
        self.source.write_bytes(b"# Exact source bytes, never executed.\n")
        self.sources = {self.source.name: stage.base.sha(self.source)}
        self.rules = campaign.RESOURCE_AUTHORITY | dict(authorization_id=campaign.AUTH_ID,
            worker_module=campaign.Supervisor.worker_module, quota_contract=campaign.QUOTA_CONTRACT,
            quota_version=1, quota_formula=campaign.QUOTA_FORMULA, unit_test_only=True,
            config_defaults=campaign.CONFIG_DEFAULTS, observation_contract=campaign.OBSERVATION_CONTRACT,
            approval=dict(by="user", approved=True, evidence="Synthetic fixture, not real authority"),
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
        self.enterContext(patch.object(stage.subprocess, "Popen", side_effect=AssertionError("No launch")))
        self.enterContext(patch.object(long.shutil, "which", side_effect=AssertionError("No GPU query")))
        self.enterContext(patch.object(long, "ROOT", self.root))
        self.enterContext(patch.object(stage, "source_inventory", return_value=self.sources))
        self.enterContext(patch.object(long, "memory_snapshot", return_value=MEMORY))
        self.s = campaign.Supervisor(self.root / "runs", self.auth)

    def reserve(self, mode="pose_opt", cap=8, **config):
        operation = config.get("operation", next(op for op, bound in campaign.OPERATIONS.items() if bound == mode))
        if operation not in ("author", "edge_author", "import", "monitor_probe", "legacy_probe", "legacy_video"):
            config = dict(task_list=[REST]) | config
        return self.s.reserve(dict(mode=mode) | config, cap)

    def test_actual_fixed_pure_task_contract_without_package_initializer_or_backends(self):
        before = set(sys.modules)
        original = json.dumps(REST)
        c = self.s.validate_config(dict(task_list=[REST]))
        package_name = "_contact_task_campaign_contract"
        api = sys.modules[package_name + ".contact_task"]
        self.assertEqual(Path(api.__file__), ROOT / "src/boulder_v1/contact_task.py")
        self.assertEqual(api.__package__, package_name)
        self.assertEqual(sys.modules[package_name].__path__, [str(campaign.TASK_CONTRACT.parent)])
        self.assertFalse(hasattr(sys.modules[package_name], "__file__"))
        for module in ("contact_geometry", "schema", "weight_shift_curriculum"):
            self.assertEqual(Path(sys.modules[package_name + "." + module].__file__),
                campaign.TASK_CONTRACT.parent / (module + ".py"))
        normalized = api.validate_task(REST)
        self.assertEqual(c["task_list"], [normalized])
        self.assertEqual((c["mode"], c["updates"], c["decisions"]), ("pose_opt", 32, 0))
        self.assertIsNone(normalized["moving_limb"])
        self.assertIsNone(normalized["target_hold"])
        self.assertEqual(normalized["required_during"], list(CONTACTS))
        self.assertEqual(normalized["desired_after"], CONTACTS)
        self.assertEqual(normalized["context"], {})
        self.assertIs(type(normalized["desired_force_ratio"]), float)
        self.assertIs(type(normalized["stable_window_s"]), float)
        self.assertEqual(json.dumps(REST), original)
        for key in REST:
            incomplete = {k: v for k, v in REST.items() if k != key}
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.s.validate_config(dict(task_list=[incomplete]))
        added = set(sys.modules) - before
        self.assertFalse({name for name in added if name.split(".")[0] in
            ("boulder_v1", "mujoco", "jax", "warp", "torch", "optax", "OpenGL")})
        self.assertFalse(self.s.directory.exists())

    def test_actual_static_rest_region_and_hand_targets_are_pure_geometry_not_physics(self):
        self.s.validate_config(dict(task_list=[REST]))
        api = sys.modules["_contact_task_campaign_contract.contact_task"]
        layout = campaign.importlib.import_module(api.__package__ + ".contact_task_layout")
        rules = layout.contract()
        source_path = ROOT / rules["foundation"]["source_bank"]
        self.assertEqual(stage.base.sha(source_path), rules["foundation"]["source_bank_sha256"])
        source = stage.read_json(source_path)
        with patch.object(layout, "_backend", side_effect=AssertionError("No engine/model/authoring")):
            geometry = layout.layout_candidate(source["fixture_metadata"]["scene"])
            tasks = layout._tasks(geometry["scene"], geometry, "a" * 64, "b" * 64)
        rest = next(t for t in tasks if t["id"] == "A_rest")
        self.assertEqual(rest["root_region"]["center_m3"], source["fixture_metadata"]["seed_qpos"][:3])
        self.assertEqual(rest["root_region"]["half_size_m3"], [.05, .06, .012])
        for task in [rest, *[t for t in tasks if t["id"].startswith("B_hand_")]]:
            c = self.s.validate_config(dict(mode="gpu_validate", task_list=[task]))
            self.assertEqual(self.s.validate_config(c), c)
            bound = api.bind_task(c["task_list"][0], geometry["scene"])
            if task["moving_limb"] is not None:
                self.assertEqual(bound["target_hold"], layout.TARGETS[task["moving_limb"]])
                self.assertIsNone(bound["root_region"])
        arrays = api.task_arrays([REST], geometry["scene"], layout.HOLD_ORDER)
        self.assertEqual(arrays["root_region_required"].tolist(), [False])
        self.assertIsNone(self.s.validate_config(dict(task_list=[REST]))["task_list"][0]["root_region"])
        with self.assertRaises(ValueError):
            self.s.validate_config(dict(task_list=[REST | dict(root_region=False)]))
        self.assertEqual(api.FEATURE_SIZE, 64)
        self.assertEqual(campaign.OBSERVATION_CONTRACT["size"], 636)
        self.assertEqual(sum(campaign.OBSERVATION_CONTRACT["components"].values()), 636)
        self.assertFalse(self.s.directory.exists())

    def test_identity_and_inherited_lifecycle_SQL_hooks(self):
        self.assertEqual(campaign.AUTH_ID, "macro2-task-driven-support-v1")
        self.assertEqual(campaign.AUTH, ROOT / "configs/macro2_task_driven_support_authorization_v1.json")
        self.assertEqual(campaign.RUNS, ROOT / "outputs/macro2-task-driven-support-v1")
        self.assertEqual(campaign.Supervisor.__bases__, (long.Supervisor,))
        self.assertEqual(self.s.worker_module, "scripts.contact_task_worker")
        self.assertEqual(campaign.TASK_CONTRACT, ROOT / "src/boulder_v1/contact_task.py")
        for name in ("_validate_job", "execute", "watch", "cleanup", "members", "close", "db", "recover",
                "finish", "get", "status", "integrity", "live_integrity", "record_hard_stop", "usage", "graphics",
                "memory", "_put", "native_episode_limit", "command", "watcher_command"):
            self.assertIs(getattr(campaign.Supervisor, name), getattr(long.Supervisor, name), name)
        self.assertIs(self.s.connection_factory, long.LongBoundedConnection)
        self.assertEqual(self.s.worker_startup_deadline_s, 15.)
        self.assertEqual(self.s.default_runtime_cap_s, 7200)
        self.assertIsNone(self.s.native_episode_limit())
        job = self.reserve()
        self.assertEqual(self.s.command(job), [str(stage.RUNTIME), "-B", str(campaign.SCRIPT), "--worker",
            str(Path(job["output"]) / "request.json")])

    def test_authority_rejected_before_any_account_inspection(self):
        invalid = [(k, v) for k, expected in campaign.RESOURCE_AUTHORITY.items()
            for v in ("missing", True, str(expected), 0, (expected + 1) if type(expected) is int else 1)]
        invalid += [("quota_version", v) for v in ("missing", None, True, 2, 1., "1")]
        invalid += [("quota_contract", "old"), ("quota_formula", {}), ("authorization_id", long.AUTH_ID),
            ("config_defaults", {}), ("observation_contract", campaign.OBSERVATION_CONTRACT | dict(size=628)),
            ("worker_module", "scripts.long_stage2_worker"), ("approval", dict(by="user", approved=False)),
            ("bc_authorized", True)]
        for index, (key, value) in enumerate(invalid):
            bad = self.rules.copy()
            if value == "missing":
                bad.pop(key)
            else:
                bad[key] = value
            path = self.root / f"bad-{index}.json"
            stage.write_json(path, bad)
            with self.subTest(key=key, value=value), patch.object(stage.Supervisor, "_account",
                    side_effect=AssertionError("Do not inspect an account")), self.assertRaises(ValueError):
                campaign.Supervisor(self.root / "bad-account", path)
        self.assertFalse(self.s.directory.exists())

    def test_explicit_defaults_idempotence_and_no_legacy_task_definition(self):
        for mode in stage.MODES:
            config = dict(mode=mode)
            if mode != "pose_opt":
                config["task_list"] = [REST]
            if mode == "gpu_eval":
                config.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            before = json.dumps(config)
            c = self.s.validate_config(config)
            self.assertEqual(json.dumps(config), before)
            self.assertEqual(self.s.validate_config(c), c)
            self.assertEqual((c["quota_contract"], c["quota_version"]), (campaign.QUOTA_CONTRACT, 1))
            self.assertEqual((c["layout_id"], c["task_goal"], c["controller"]),
                ("movement_anchor", "redistribution", "task_space"))
            if mode == "pose_opt":
                self.assertIsNone(c["task_list"])
            else:
                self.assertEqual(c["task_list"][0]["operation"], "rest")
            for key in ("task_id", "probe_limb", "edge_side", "edge_roll_deg"):
                self.assertIsNone(c[key])
            for key in ("native_control", "horizon_s", "prior_job", "prior_checkpoint"):
                self.assertEqual(c[key], campaign.CONFIG_DEFAULTS[key])
                self.assertIs(type(c[key]), type(campaign.CONFIG_DEFAULTS[key]))
            self.assertNotIn("movement_goals", c)
        for layout in campaign.LAYOUTS:
            c = self.s.validate_config(dict(layout_id=layout, controller="motor_rates", task_id="hand-target.1"))
            self.assertEqual(c["layout_id"], layout)
            self.assertEqual(self.s.validate_config(c), c)
        for change in (dict(quota_version=2), dict(quota_version=True), dict(quota_version=1.),
                dict(quota_contract="old"), dict(movement_goals=[]), dict(movement_action="motor_rates"),
                dict(task_goal="unload"), dict(task_list=[]), dict(task_list=[{}]), dict(layout_id="anchor15"),
                dict(controller="arbitrary"), dict(controller=None), dict(schema="arbitrary"),
                dict(task_list=[REST | dict(schema="arbitrary")]), dict(task_id="../task"), dict(worker_module="arbitrary"),
                dict(source_path="/tmp/any"), dict(task_module="other"), dict(candidate=True),
                dict(checkpoint_job="a" * 32, checkpoint="../checkpoint"), dict(updates=65)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.s.reserve(change, 8)
        self.assertFalse(self.s.directory.exists())

    def test_task_list_uses_only_fixed_pure_loader_and_one_or_nworld(self):
        for nworld, tasks in ((1, [REST]), (3, [REST]), (3, [REST] * 3)):
            config = dict(mode="gpu_validate", nworld=nworld, task_list=tasks)
            before = json.dumps(config)
            c = self.s.validate_config(config)
            self.assertEqual(json.dumps(config), before)
            self.assertTrue(all(t["context"] == {} for t in c["task_list"]))
            self.assertEqual(self.s.validate_config(c), c)
        for tasks in ([REST] * 2, [REST | dict(arbitrary_path="/tmp/a")]):
            with self.assertRaises(ValueError):
                self.s.validate_config(dict(nworld=3, task_list=tasks))
        with patch.object(campaign, "TASK_CONTRACT", self.root / "missing.py"):
            self.assertIsNone(self.s.validate_config(dict(operation="author"))["task_list"])
            imported = self.s.validate_config(dict(operation="import", task_list=None))
            self.assertIsNone(imported["task_list"])
            self.assertEqual(self.s.validate_config(imported), imported)
            with self.assertRaisesRegex(ValueError, "not available"):
                self.s.validate_config(dict(task_list=[REST]))

    def test_tasks_are_mandatory_except_author_import_monitor_and_absent_for_legacy(self):
        for operation, mode in campaign.OPERATIONS.items():
            config = dict(mode=mode, operation=operation)
            if mode == "gpu_eval":
                config.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            if operation in ("edge_author", "edge_native", "edge_gpu"):
                config.update(probe_limb="LF", edge_side="medial", edge_roll_deg=3)
            if operation in ("author", "edge_author", "import", "monitor_probe", "legacy_probe", "legacy_video"):
                c = self.s.validate_config(config)
                self.assertIsNone(c["task_list"])
                self.assertEqual(self.s.validate_config(c | dict(task_list=None)), c)
            else:
                for tasks in ({}, dict(task_list=None), dict(task_list=[])):
                    with self.subTest(operation=operation, tasks=tasks), self.assertRaises(ValueError):
                        self.s.reserve(config | tasks, 8)
                c = self.s.validate_config(config | dict(task_list=[REST]))
                self.assertEqual(c["task_list"][0]["operation"], "rest")
        default = self.s.validate_config({})
        self.assertEqual((default["mode"], default["operation"], default["updates"], default["decisions"]),
            ("pose_opt", "author", 32, 0))
        self.assertFalse(self.s.directory.exists())

    def test_native_20_second_target_continuation_fits_unchanged_quota(self):
        foot = REST | dict(id="synthetic-foot-transfer", operation="transfer", moving_limb="LEFT_FOOT",
            target_hold="foot_target", required_during=[limb for limb in CONTACTS if limb != "LEFT_FOOT"],
            desired_after=CONTACTS | dict(LEFT_FOOT="foot_target"), target_landing_required=True)
        job = self.reserve("native_qual", cap=1800, task_list=[foot], horizon_s=20., decisions=100)
        c = job["config"]
        self.assertEqual((c["horizon_s"], c["quota_version"]), (20., 1))
        self.assertEqual(self.s.get(job["id"]), job)
        self.assertEqual(job["quota"], ZERO | dict(episodes=1, native_intervals=30000, policy_decisions=100))
        integrated_intervals = round((c["horizon_s"] + 2.5) / .002)
        self.assertEqual(integrated_intervals, 11250)
        self.assertLess(integrated_intervals, job["quota"]["native_intervals"])
        self.assertEqual(round(c["horizon_s"] / .2), job["quota"]["policy_decisions"])
        self.s.cancel(job["id"])

    def test_all_operations_probe_fields_and_strict_mode_binding(self):
        for operation, mode in campaign.OPERATIONS.items():
            config = dict(operation=operation, mode=mode)
            if operation not in ("legacy_probe", "legacy_video"):
                config["task_list"] = [REST]
            if mode == "gpu_eval":
                config.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            if operation in ("edge_author", "edge_native", "edge_gpu"):
                config.update(probe_limb="RF", edge_side="lateral", edge_roll_deg=5)
            c = self.s.validate_config(config)
            self.assertEqual(c["operation"], operation)
            self.assertEqual(self.s.validate_config(c), c)
            for wrong in set(stage.MODES) - {mode}:
                with self.subTest(operation=operation, mode=wrong), self.assertRaises(ValueError):
                    self.s.validate_config(config | dict(mode=wrong))
        edge = dict(operation="edge_gpu", mode="gpu_validate", probe_limb="LF", edge_side="medial",
            edge_roll_deg=3, task_list=[REST])
        for key, value in (("probe_limb", "LH"), ("probe_limb", None), ("edge_side", "other"),
                ("edge_roll_deg", 4), ("edge_roll_deg", 5.), ("edge_roll_deg", True), ("edge_roll_deg", None)):
            with self.assertRaises(ValueError):
                self.s.validate_config(edge | {key: value})
        for operation in ("legacy_probe", "legacy_video"):
            with self.assertRaises(ValueError):
                self.s.validate_config(dict(operation=operation, mode=campaign.OPERATIONS[operation], task_list=[]))
        with self.assertRaises(ValueError):
            self.s.validate_config(dict(edge_side="medial"))

    def test_edge_author_requires_exact_probe_fields_without_task_or_native_charge(self):
        for limb in ("LF", "RF"):
            for side in ("medial", "lateral"):
                for roll in (3, 5, 8):
                    c = self.s.validate_config(dict(operation="edge_author", probe_limb=limb,
                        edge_side=side, edge_roll_deg=roll))
                    self.assertEqual(self.s.validate_config(c), c)
                    self.assertIsNone(c["task_list"])
                    self.assertEqual(self.s.quota(c), ZERO | dict(optimizer_updates=32))
                    for key in ("probe_limb", "edge_side", "edge_roll_deg"):
                        with self.assertRaises(ValueError):
                            self.s.validate_config(c | {key: None})
        self.assertFalse(self.s.directory.exists())

    def test_native_controls_and_horizons_are_explicit_strict_and_idempotent(self):
        for control in ("zero", "positive", "closed_loop"):
            for horizon in (10., 12., 20.):
                c = self.s.validate_config(dict(mode="native_qual", task_list=[REST],
                    native_control=control, horizon_s=horizon))
                self.assertEqual((c["native_control"], c["horizon_s"]), (control, horizon))
                self.assertEqual(self.s.validate_config(c), c)
                self.assertEqual(self.s.quota(c), ZERO | dict(episodes=1, native_intervals=30000, policy_decisions=256))
        for mode in stage.MODES:
            if mode == "native_qual":
                continue
            for horizon in (10., 20.):
                c = dict(mode=mode, task_list=[REST], horizon_s=horizon)
                if mode == "gpu_eval":
                    c.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
                with self.assertRaisesRegex(ValueError, "horizon_s"):
                    self.s.validate_config(c)
        for change in [dict(native_control=v) for v in (None, True, [], "replay", "")] + [
                dict(horizon_s=v) for v in (None, True, 10, 12, 20, "12.0", 11., 20.001, float("nan"), float("inf"))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.s.validate_config(dict(mode="native_qual", task_list=[REST]) | change)
        self.assertFalse(self.s.directory.exists())

    def test_prior_packet_and_checkpoint_references_are_bounded_pure_and_idempotent(self):
        with patch.object(self.s, "get", side_effect=AssertionError("Config normalization must not open SQL")):
            for checkpoint in (None, "checkpoint-0000000001"):
                c = self.s.validate_config(dict(mode="gpu_eval", task_list=[REST], checkpoint_job="a" * 32,
                    checkpoint="checkpoint-1", prior_job="b" * 32, prior_checkpoint=checkpoint))
                self.assertEqual((c["prior_job"], c["prior_checkpoint"]), ("b" * 32, checkpoint))
                self.assertEqual(self.s.validate_config(c), c)
        for identity in (True, 1, [], "", "a" * 31, "a" * 33, "A" * 32, "../old", "/tmp/old"):
            with self.assertRaises(ValueError):
                self.s.validate_config(dict(prior_job=identity))
        for name in (True, 1, [], "", ".", "..", "../checkpoint", "a/b", "a\\b", "/tmp/c", "a\0b", "a" * 129):
            with self.assertRaises(ValueError):
                self.s.validate_config(dict(prior_job="b" * 32, prior_checkpoint=name))
        with self.assertRaises(ValueError):
            self.s.validate_config(dict(prior_checkpoint="checkpoint-1"))
        for mode, changes in (("gpu_train", dict(seed=True)), ("gpu_train", dict(nworld=33)),
                ("native_qual", dict(nworld=2)), ("gpu_validate", dict(decisions=4001))):
            with self.assertRaises(ValueError):
                self.s.validate_config(dict(mode=mode, task_list=[REST]) | changes)
        self.assertFalse(self.s.directory.exists())

    def test_all_six_formulas_are_local_constant_two_and_ignore_repeats(self):
        with patch.object(long.Supervisor, "quota", side_effect=AssertionError("No parent quota")), \
                patch.object(stage, "ZERO", {"future_counter": 999}):
            for mode, expected in (
                    ("pose_opt", ZERO | dict(optimizer_updates=32)),
                    ("gpu_validate", ZERO | dict(policy_decisions=8192)),
                    ("gpu_train", ZERO | dict(optimizer_updates=128, policy_decisions=2024)),
                    ("gpu_eval", ZERO | dict(policy_decisions=2048)),
                    ("native_qual", ZERO | dict(episodes=1, native_intervals=30000, policy_decisions=256)),
                    ("video_export", ZERO)):
                config = dict(mode=mode, task_list=[REST])
                if mode == "gpu_eval":
                    config.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1", repeats=32)
                c = self.s.validate_config(config)
                self.assertEqual(self.s.quota(c), expected)
                for key in ("quota_contract", "quota_version"):
                    with self.assertRaises(ValueError):
                        self.s.quota({k: v for k, v in c.items() if k != key})
            for updates in (0, 63, 64, 65, 128, 8192):
                c = self.s.validate_config(dict(mode="gpu_train", updates=updates, nworld=32, horizon=128, task_list=[REST]))
                self.assertEqual(self.s.quota(c), ZERO | dict(optimizer_updates=4 * updates,
                    policy_decisions=32 * (updates * 128 + 1000)))
            c = self.s.validate_config(dict(mode="gpu_eval", checkpoint_job="a" * 32, checkpoint="c",
                nworld=32, decisions=4000, repeats=32, task_list=[REST]))
            self.assertEqual(self.s.quota(c)["policy_decisions"], 1024000)

    def test_reservations_freeze_V1_defaults_fingerprints_bundles_and_persisted_schema(self):
        job = self.reserve("gpu_train", cap=7200, updates=8192, nworld=32, horizon=64)
        self.assertEqual(job["config"]["quota_version"], 1)
        self.assertEqual(job["quota"], ZERO | dict(optimizer_updates=32768, policy_decisions=16809216))
        output = Path(job["output"])
        self.assertEqual(stage.read_json(output / "request.json"), job)
        self.assertEqual(stage.read_json(output / "sourcezip.json")["sources"], self.sources)
        with zipfile.ZipFile(output / "source.zip") as archive:
            self.assertEqual(archive.read(self.source.name), self.source.read_bytes())
        self.assertEqual(job["fingerprint"], hashlib.sha256(json.dumps(
            dict(config=job["config"], sources=self.sources), sort_keys=True).encode()).hexdigest())
        with patch.object(long.Supervisor, "quota", side_effect=AssertionError("No parent formula")):
            self.assertEqual(self.s.get(job["id"]), job)
            self.s.integrity(job)
        for key in job["config"]:
            c = {k: v for k, v in job["config"].items() if k != key}
            with self.assertRaises(stage.HardViolation):
                self.s._validate_job(job | dict(config=c))
        with self.assertRaises(stage.HardViolation):
            self.s._validate_job(job | dict(quota=job["quota"] | dict(policy_decisions=18857216)))
        self.s.cancel(job["id"])
        with patch.dict(self.s.rules, unit_test_only=False):
            for cap in (3599, 10801):
                with self.assertRaises(ValueError):
                    self.reserve("gpu_train", cap=cap)

    def test_source_and_history_tampering_fail_closed_without_launch(self):
        self.old_stop.write_bytes(b"tampered historical STOP")
        with self.assertRaisesRegex(stage.HardViolation, "old account bytes"):
            self.reserve()
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_exact_training_counter_room_and_excess_fails_closed(self):
        job = self.reserve("gpu_train", cap=7200, nworld=32, updates=128, horizon=64)
        budget = object.__new__(stage.WorkerBudget)
        budget.job, budget.supervisor, budget.actual = job, self.s, ZERO.copy()
        with patch.object(budget, "check"):
            for amount in (32 * 500, 32 * 128 * 64, 32 * 500):
                budget.charge("policy_decisions", amount)
            budget.charge("optimizer_updates", 4 * 128)
            self.assertEqual(budget.actual, job["quota"])
            with self.assertRaisesRegex(stage.HardViolation, "quota/type violation"):
                budget.charge("policy_decisions", 1)
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_legacy_parent_config_and_quota_defaults_are_unchanged(self):
        old = object.__new__(long.Supervisor)
        old.rules = self.rules
        config = dict(mode="gpu_train", updates=8192, horizon=64, nworld=32)
        legacy = old.validate_config(config)
        before = json.dumps(legacy)
        for _ in range(2):
            self.s.validate_config(config | dict(task_list=[REST]))
            self.assertEqual(json.dumps(old.validate_config(legacy)), before)
            self.assertNotIn("quota_version", legacy)
            self.assertEqual(old.quota(legacy)["policy_decisions"], 18841216)
            self.assertEqual(old.quota(legacy | dict(quota_version=2))["policy_decisions"], 18857216)

    def test_source_bundle_corruption_and_sticky_new_STOP(self):
        job = self.reserve()
        (Path(job["output"]) / "source.zip").write_bytes(b"corrupt")
        with self.assertRaisesRegex(stage.HardViolation, "bundle changed"):
            self.s.integrity(job)
        self.s.record_hard_stop(job["id"], "Synthetic integrity STOP")
        first = (self.s.directory / "STOP.json").read_bytes()
        restarted = campaign.Supervisor(self.s.directory, self.auth)
        restarted.record_hard_stop(job["id"], "later STOP")
        self.assertEqual((self.s.directory / "STOP.json").read_bytes(), first)
        with self.assertRaisesRegex(RuntimeError, "halted"):
            restarted.reserve({}, 8)
        with self.assertRaisesRegex(RuntimeError, "no recovery"):
            restarted.recover()

    def test_inherited_SQL_deadlines(self):
        long_tests.LongStage2Tests.test_connection_factory_deadlines_and_legacy_defaults_are_unchanged(self)

    def test_inherited_SQL_expiry_and_sticky_STOP(self):
        with patch.object(long_tests, "campaign", campaign):
            long_tests.LongStage2Tests.test_exclusive_lock_beyond_three_seconds_expires_and_STOP_stays_sticky(self)

    def test_inherited_SQL_short_reads(self):
        long_tests.LongStage2Tests.test_status_and_get_release_DELETE_read_lock_before_delayed_validation(self)

    def test_inherited_SQL_corruption_no_retry(self):
        long_tests.LongStage2Tests.test_long_connection_does_not_retry_corruption(self)

    def test_inherited_poller_no_hashing_and_malformed_STOP(self):
        long_tests.LongStage2Tests.test_malformed_status_sticky_stop_and_no_hashing_in_pollers(self)


class AuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "configs").mkdir()
        (self.root / "outputs").mkdir()
        self.old_runs = self.root / "outputs/old-goal"
        self.old_runs.mkdir()
        self.old_auth = self.root / "configs/old.json"
        self.target = self.root / "configs/new.json"
        natural = self.root / "outputs/macro2-natural-rest-v1"
        self.pins = {}
        history = [natural / n for n in prepare.NATURAL_REST_INPUTS]
        history += [self.root / "prior-long/STOP.json", self.root / "frozen-Macro1/STOP.json"]
        history += [self.root / f"history-{i}.sqlite3" for i in range(2043 - len(history))]
        for path in history:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(("Hash only, never execute: " + path.name).encode())
            self.pins[str(path)] = stage.base.sha(path)
        stage.write_json(self.old_auth, dict(authorization_id=prepare.audit.AUTH_ID, old_account_sha256=self.pins))
        jobs = [dict(id=f"{i + 1:032x}", state="succeeded") for i in range(47)]
        required = [self.old_auth, self.old_runs / "ledger.sqlite3", self.old_runs / "STOP.json"]
        required += [self.old_runs / j["id"] / n for j in jobs for n in ("source.zip", "sourcezip.json", "result.json")]
        required += [self.old_runs / n for n in prepare.PARTIAL_INPUTS]
        for path in required[1:]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(("Preserved artifact, never execute: " + path.name).encode())
        self.preservation = {str(p): stage.base.sha(p) for p in required}
        self.terminal = {name: stage.base.sha(self.old_auth if name == "authorization" else self.old_runs / name)
            for name in prepare.OLD_TERMINAL_SHA256}
        self.enterContext(patch.object(prepare, "OLD_TERMINAL_SHA256", self.terminal))
        analysis = self.old_runs / "analysis-v1"
        analysis.mkdir()
        for name in ("report.json", "training.csv", "training-curves.csv", "evaluation.csv", "evaluation-summary.csv",
                "qualification.csv", "qualification-episodes.csv", "learning-curve.svg"):
            (analysis / name).write_bytes(("Published old bytes: " + name).encode())
        self.analysis_pins = {str(p): stage.base.sha(p) for p in analysis.iterdir()}
        self.report = dict(account=str(self.old_runs), historical_pins=self.pins,
            preservation_sha256=self.preservation, total_jobs=47, jobs=jobs,
            source_archive_verification=dict(archives_verified=47),
            accounting=dict(open_jobs=[], uncertain_jobs=[], halt_reason="Permanent old STOP"),
            lifecycle_files_present={"STOP.json": True, "CLOSED.json": False, "POLICY_SELECTED.json": False},
            unsealed_training_observations=[])
        self.sources = {"scripts/synthetic.py": "c" * 64}
        self.head = "a" * 40
        self.grant_base = "1d586e7" + "b" * 33
        self.grant = "Fresh synthetic grant verbatim:\nONE 24h account, historical STOPs permanent."
        self.capacity = dict(os="synthetic Linux", verified_at_utc=100., evidence="Mock capacity, not real authority")
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No historical SQL")))
        self.enterContext(patch.object(long.Supervisor, "__init__", side_effect=AssertionError("No supervisor")))
        self.enterContext(patch.object(prepare, "ROOT", self.root))
        self.enterContext(patch.object(campaign, "AUTH", self.target))
        self.enterContext(patch.object(campaign, "RUNS", self.root / "outputs/new"))
        self.enterContext(patch.object(prepare.audit, "AUTH", self.old_auth))
        self.enterContext(patch.object(prepare.audit, "RUNS", self.old_runs))
        self.enterContext(patch.object(stage, "source_inventory", return_value=self.sources))
        self.analyze = self.enterContext(patch.object(prepare.audit, "analyze", return_value=self.report))
        self.verify = self.enterContext(patch.object(prepare.audit, "verify_preservation", wraps=prepare.audit.verify_preservation))
        def git(cmd, **kwargs):
            return SimpleNamespace(stdout=self.grant_base if cmd[-1] == prepare.GRANT_BASE + "^{commit}" else
                self.head if cmd[1] == "rev-parse" else "")
        self.git = self.enterContext(patch.object(prepare.subprocess, "run", side_effect=git))

    def prepare(self, base=None, grant=None, capacity=None):
        return prepare.prepare_authorization(self.head if base is None else base,
            self.grant if grant is None else grant, verified_capacity=self.capacity if capacity is None else capacity)

    def test_exclusive_publication_full_history_formula_identity_and_evidence(self):
        rules = self.prepare()
        self.analyze.assert_called_once_with(self.old_runs, self.old_auth)
        self.assertEqual(self.verify.call_count, 2)
        self.assertEqual(rules["old_account_sha256"], self.pins | self.preservation | self.analysis_pins)
        self.assertEqual(len(self.analysis_pins), 8)
        self.assertEqual(rules["goal_conditioned_account_preservation_sha256"], self.preservation | self.analysis_pins)
        self.assertEqual(rules["quota_formula"], campaign.QUOTA_FORMULA)
        self.assertEqual(rules["quota_version"], 1)
        self.assertEqual(rules["config_defaults"], campaign.CONFIG_DEFAULTS)
        self.assertEqual(rules["observation_contract"], campaign.OBSERVATION_CONTRACT)
        self.assertEqual(rules["goal_conditioned_terminal_sha256"], {str(self.old_auth if name == "authorization"
            else self.old_runs / name): digest for name, digest in self.terminal.items()})
        self.assertEqual(rules["worker_module"], "scripts.contact_task_worker")
        self.assertEqual(rules["source_bindings"]["task_contract"],
            "src/boulder_v1/contact_task.py:validate_task(contact_task_v1)")
        self.assertEqual(rules["approval"]["evidence"], self.grant)
        self.assertIn("Offline supervisor/worker contract tests and OS checks precede activation",
            rules["approval"]["activation_required"])
        self.assertIn("actual physical qualification is the first expensive phase and gates PPO",
            rules["approval"]["activation_required"])
        self.assertIn("No legacy Stage3/HL campaign; target-bound hand/foot release/capture/continuation benchmarks "
            "are explicitly IN-SCOPE", rules["approval"]["scope"])
        self.assertIn("while ANY reservation is open", rules["source_bindings"]["inventory"])
        self.assertIn("only between closed jobs", rules["source_bindings"]["inventory"])
        self.assertIn("fresh source-bound physical qualification before PPO", rules["source_bindings"]["inventory"])
        self.assertIn("Quota interpretation and integrity semantics remain frozen for the account lifetime",
            rules["source_bindings"]["inventory"])
        self.assertIn("Native permits 10.0/12.0/20.0", rules["source_bindings"]["native"])
        self.assertEqual(rules["verified_capacity"], self.capacity)
        self.assertEqual(rules["base_git_commit"], self.head)
        self.assertEqual(rules["grant_base_git_commit"], self.grant_base)
        self.assertIn(["git", "merge-base", "--is-ancestor", self.grant_base, self.head],
            [call.args[0] for call in self.git.call_args_list])
        self.assertEqual(rules["base_source_inventory_sha256"], hashlib.sha256(json.dumps(
            self.sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest())
        self.assertIsInstance(rules["prepared_at_utc"], float)
        self.assertEqual(stage.read_json(self.target), rules)
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o400)
        before = self.target.read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(self.target.read_bytes(), before)
        self.assertFalse(campaign.RUNS.exists())
        prepare.audit.verify_hashes(rules["old_account_sha256"])

    def test_wrong_base_dirty_tree_missing_grant_and_capacity_do_not_publish(self):
        for kwargs in (dict(base="b" * 40), dict(base=self.head[:7]), dict(grant=""), dict(capacity={})):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.prepare(**kwargs)
        original = self.git.side_effect
        self.git.side_effect = lambda cmd, **kw: SimpleNamespace(stdout=" M scripts/new.py") if cmd[1] == "status" else original(cmd, **kw)
        with self.assertRaisesRegex(ValueError, "Commit the consolidated base"):
            self.prepare()
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_changed_historical_bytes_and_incomplete_2043_pins_fail_closed(self):
        path = Path(next(iter(self.pins)))
        path.write_bytes(b"changed old bytes")
        with self.assertRaises(prepare.audit.AuditError):
            self.prepare()
        self.old_auth.write_text(json.dumps(dict(authorization_id=prepare.audit.AUTH_ID,
            old_account_sha256=dict(list(self.pins.items())[:-1]))), encoding="ascii")
        with self.assertRaisesRegex(ValueError, "2043 historical pins"):
            self.prepare()
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_unrelated_git_base_is_rejected_before_old_audit(self):
        original = self.git.side_effect
        def unrelated(cmd, **kwargs):
            if cmd[1] == "merge-base":
                raise prepare.subprocess.CalledProcessError(1, cmd)
            return original(cmd, **kwargs)
        self.git.side_effect = unrelated
        with self.assertRaises(prepare.subprocess.CalledProcessError):
            self.prepare()
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_require_all_47_archives_STOP_and_selected_inputs(self):
        for key, value in (("total_jobs", 46), ("accounting", dict(open_jobs=[], uncertain_jobs=[], halt_reason=None))):
            with patch.dict(self.report, {key: value}), self.assertRaisesRegex(ValueError, "halted 47-job"):
                self.prepare()
        for missing in (self.old_runs / "STOP.json", self.old_runs / self.report["jobs"][0]["id"] / "source.zip",
                self.old_runs / prepare.PARTIAL_INPUTS[0]):
            with patch.dict(self.report, preservation_sha256={p: h for p, h in self.preservation.items() if p != str(missing)}):
                with self.assertRaisesRegex(ValueError, "Missing old goal-conditioned"):
                    self.prepare()
        self.assertFalse(self.target.exists())

    def test_changed_terminal_ledger_or_STOP_is_not_reinterpreted_as_new_evidence(self):
        for name in ("ledger.sqlite3", "STOP.json"):
            path = self.old_runs / name
            before = path.read_bytes()
            path.write_bytes(b"Changed terminal evidence")
            with self.subTest(name=name), self.assertRaises(prepare.audit.AuditError):
                self.prepare()
            path.write_bytes(before)
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_all_47_rows_must_really_be_terminal(self):
        self.report["jobs"][0]["state"] = "running"
        with self.assertRaisesRegex(ValueError, "halted 47-job"):
            self.prepare()
        self.assertFalse(self.target.exists())

    def test_absent_selected_Natural_Rest_pin_is_not_replaced_by_other_history(self):
        pins = self.pins.copy()
        pins.pop(str(self.root / "outputs/macro2-natural-rest-v1" / prepare.NATURAL_REST_INPUTS[0]))
        other = self.root / "other-history.json"
        other.write_bytes(b"Other history cannot replace the selected bank")
        pins[str(other)] = stage.base.sha(other)
        self.old_auth.write_text(json.dumps(dict(authorization_id=prepare.audit.AUTH_ID,
            old_account_sha256=pins)), encoding="ascii")
        self.report["historical_pins"] = pins
        self.preservation[str(self.old_auth)] = stage.base.sha(self.old_auth)
        self.terminal["authorization"] = stage.base.sha(self.old_auth)
        with self.assertRaisesRegex(ValueError, "Missing selected Natural Rest"):
            self.prepare()
        self.assertFalse(self.target.exists())

    def test_source_drift_analysis_drift_and_existing_account_never_publish(self):
        with patch.object(stage, "source_inventory", side_effect=[self.sources, {"changed.py": "d" * 64}]):
            with self.assertRaisesRegex(ValueError, "inventory changed"):
                self.prepare()
        verify = prepare.audit.verify_preservation
        def changed_report(report):
            verify(report)
            if self.verify.call_count == 2:
                (self.old_runs / "analysis-v1/training.csv").write_bytes(b"changed analysis")
        self.verify.reset_mock()
        with patch.object(prepare.audit, "verify_preservation", side_effect=changed_report):
            with self.assertRaises(prepare.audit.AuditError):
                self.prepare()
        campaign.RUNS.mkdir()
        stop = campaign.RUNS / "STOP.json"
        stop.write_bytes(b"Existing new-account STOP")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(stop.read_bytes(), b"Existing new-account STOP")
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
