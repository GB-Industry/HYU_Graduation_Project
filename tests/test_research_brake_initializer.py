"""CPU numeric initialization/parity only. No real accounts, SQL, jobs or physics.

JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    .venv/bin/python -B -m unittest tests.test_research_brake_initializer
"""
import builtins
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import contact_task_worker as w
from scripts import research_import as imp
from scripts import research_v2_campaign as v2
from scripts.stage1_campaign import HardViolation
from tests import test_research_import as fixtures
from tests.test_contact_task_policy import fenced
from tests.test_contact_task_worker import sealed_receipts
from tests.test_research_campaign import REST


class BrakeInitializerTests(unittest.TestCase):
    get = fixtures.ResearchImportTests.get
    fixture = fixtures.ResearchImportTests.fixture
    seal = fixtures.ResearchImportTests.seal

    @classmethod
    def setUpClass(cls):
        if os.environ.get("JAX_PLATFORMS") != "cpu":
            raise RuntimeError("Require explicit JAX_PLATFORMS=cpu for numeric-only tests")
        with patch.object(builtins, "__import__", side_effect=fenced):
            import jax
            from jax._src import xla_bridge
            cls.plugins = patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None)
            cls.plugins.start()
            cls.addClassCleanup(cls.plugins.stop)
            cls.jax, cls.g = imp._cpu_learning()

    def setUp(self):
        self.enterContext(patch.object(builtins, "__import__", side_effect=fenced))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No SQL/accounts")))
        self.enterContext(patch.object(w, "_device", side_effect=AssertionError("No device/environment")))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.serial, self.jobs = 0, {}
        directory = self.root / "new"
        directory.mkdir()
        normalizer = object.__new__(v2.Supervisor)
        normalizer.rules = dict(v2.POLICY)
        normalizer._normalizer = object.__new__(v2.base.contract.Supervisor)
        normalizer._normalizer.rules = normalizer.rules
        self.supervisor = S(directory=directory, authorization_id=imp.AUTH_ID, worker_module=imp.WORKER,
            _authorization_sha256="a" * 64, integrity=Mock(), get=Mock(side_effect=self.get),
            validate_config=normalizer.validate_config,
            status=lambda: dict(jobs=list(self.jobs.values()), halt_reason=None),
            rules=dict(schema="research_local_v2", authorization_id=imp.AUTH_ID, worker_module=imp.WORKER,
                approval=dict(approved=True), source_spec={}, old_account_sha256={}))
        self.backend = dict(schema="contact_task_backend_versions_v1", installed_versions=imp.policy.VERSIONS,
            requirements_sha256={n: w._sha(ROOT / n) for n in w.REQUIREMENTS})
        self.enterContext(patch.object(w, "_backend_contract", return_value=self.backend))
        self.source_bytes = {"scripts/contact_task_worker.py": b"# inert owner\n",
            "src/boulder_v1/gpu_learning.py": b"# fixed learner\n", "requirements-gpu.lock": b"# fixed locks\n"}
        self.physical = {n: hashlib.sha256(v).hexdigest() for n, v in self.source_bytes.items()}
        self.enterContext(patch.object(w, "_physical_sources", return_value=self.physical))

    def evaluation(self, f, **kwargs):
        job = fixtures.ResearchImportTests.evaluation(self, f, **kwargs)
        job["config"]["controller"] = "task_space"
        job["authorization_sha256"] = self.supervisor._authorization_sha256
        self.fingerprint(job)
        return job

    def fingerprint(self, job):
        job["fingerprint"] = hashlib.sha256(json.dumps(dict(config=job["config"], sources=job["sources"]), sort_keys=True).encode()).hexdigest()

    def initializer(self, *, evaluated=True, mutate=None):
        def historical(a):
            a["leaf_0009"] = np.asarray(41, np.int32)
            for i in range(10, 28):
                a[f"leaf_{i:04d}"] = np.full_like(a[f"leaf_{i:04d}"], .125)
            a["leaf_0028"] = np.array([173, 991], np.uint32)
            for i in range(32, 37):
                a[f"leaf_{i:04d}"] = np.asarray(169, np.int32)
            a["leaf_0037"] = np.asarray(1234., np.float32)
            if mutate:
                mutate(a)
        f = self.fixture(mutate=historical)
        self.seal(f)
        evaluation = self.evaluation(f) if evaluated else None
        c = self.supervisor.validate_config(dict(operation="initialize_brake", controller="task_space_brake",
            checkpoint_job=f.job["id"], checkpoint=f.name, updates=0, decisions=0, seed=17))
        identity = f"{256 + self.serial:032x}"
        output = self.supervisor.directory / identity
        output.mkdir()
        job = dict(id=identity, output=str(output), config=c, state="running", quota=deepcopy(imp.ZERO),
            authorization_sha256=self.supervisor._authorization_sha256, details=dict(files={}))
        self.jobs[identity] = job
        budget = S(job=job, actual=deepcopy(imp.ZERO), check=Mock())
        return S(source=f, evaluation=evaluation, c=c, output=output, job=job, budget=budget)

    def initialize(self, f):
        return imp.initialize_brake(f.c, f.budget, f.output, self.supervisor)

    def seal_initializer(self, f):
        report = self.initialize(f)
        sealed_receipts(f.job)
        (f.output / "result.json").write_text(json.dumps(report | dict(schema="stage1_result_v1")))
        f.job["details"]["files"] = {str(p.relative_to(f.output)): w._sha(p)
            for p in f.output.rglob("*") if p.is_file()}
        f.job["state"] = "succeeded"
        return dict(controller="task_space_brake", checkpoint_job=f.job["id"], checkpoint=imp.BRAKE_CHECKPOINT)

    def test_normalization_idempotent_explicit_zero_work_and_no_external_paths(self):
        with patch.dict(os.environ, JAX_PLATFORMS="cuda"), self.assertRaisesRegex(ValueError, "CPU-only"):
            imp._cpu_learning()
        validate = self.supervisor.validate_config
        request = dict(operation="initialize_brake", controller="task_space_brake", updates=0, decisions=0,
            checkpoint_job="1" * 32, checkpoint="checkpoint-0000000169")
        c = validate(request)
        self.assertEqual(validate(c), c)
        self.assertEqual(c["mode"], "pose_opt")
        self.assertEqual(v2.base.contract.Supervisor.quota(None, c), imp.ZERO)
        evaluation = validate(dict(operation="evaluate", mode="gpu_eval", controller="task_space_brake",
            checkpoint_job="2" * 32, checkpoint=imp.BRAKE_CHECKPOINT, task_list=[REST]))
        self.assertEqual(validate(evaluation), evaluation)
        for change in (dict(updates=1), dict(updates=False), dict(decisions=1), dict(mode="gpu_train"),
                dict(controller="task_space"), dict(nworld=2), dict(checkpoint="checkpoint-0000000041"),
                dict(checkpoint_job="foreign"), dict(checkpoint_job=None), dict(bank_job="2" * 32),
                dict(import_key="prepare169"), dict(task_list=[REST]), dict(external_path="/tmp/arbitrary")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(request | change)
        for field in ("updates", "decisions"):
            with self.subTest(missing=field), self.assertRaises(ValueError):
                validate({k: v for k, v in request.items() if k != field})

    def test_actual_cpu_copy_fresh_optimizer_rng_counters_and_no_actor_calls(self):
        f = self.initializer()
        source = f.source.output / f.source.name
        original = {n: (source / n).read_bytes() for n in ("manifest.json", "state.npz")}
        with patch.object(self.g, "infer", side_effect=AssertionError("No initializer actor inference")), \
                patch.object(self.g, "load_checkpoint", wraps=self.g.load_checkpoint) as load:
            report = self.initialize(f)
        load.assert_called_once_with(source, expected_contracts=f.source.manifest["contracts"])
        self.assertEqual(report["status"], "BRAKE_INITIALIZED")
        self.assertEqual(report["actual_resources"], imp.ZERO)
        self.assertEqual(set(report["learner_counters"].values()), {0})
        self.assertFalse((f.output / "result.json").exists())
        self.assertEqual({n: (source / n).read_bytes() for n in original}, original)
        manifest = w._read(f.output / imp.BRAKE_CHECKPOINT / "manifest.json")
        new, cfg, _ = self.g.load_checkpoint(f.output / imp.BRAKE_CHECKPOINT, expected_contracts=manifest["contracts"])
        old, _, _ = self.g.load_checkpoint(source, expected_contracts=f.source.manifest["contracts"])
        self.assertEqual(cfg.active_actions, 10)
        for name in ("hidden", "critic"):
            for a, b in zip(self.jax.tree.leaves(old.params[name]), self.jax.tree.leaves(new.params[name])):
                np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(old.params["actor"]["w"][:, :9], new.params["actor"]["w"][:, :9])
        np.testing.assert_array_equal(old.params["actor"]["b"][:9], new.params["actor"]["b"][:9])
        np.testing.assert_array_equal(old.params["log_std"][:9], new.params["log_std"][:9])
        np.testing.assert_array_equal(new.params["actor"]["w"][:, 9], np.zeros(128, np.float32))
        self.assertEqual(float(new.params["actor"]["b"][9]), 0.)
        self.assertEqual(float(new.params["log_std"][9]), float(np.float32(math.log(.5))))
        for a, b in zip(old.stats, new.stats):
            np.testing.assert_array_equal(a, b)
        fresh = self.g.init_learner(636, seed=17, config=cfg)
        np.testing.assert_array_equal(new.key, fresh.key)
        self.assertFalse(np.array_equal(new.key, old.key))
        self.assertTrue(all(np.all(np.asarray(a) == 0) for a in self.jax.tree.leaves(new.opt_state)))
        history = manifest["curriculum"]
        self.assertEqual(history["jobs"], [])
        self.assertEqual(history["qualification_history"], [])
        self.assertEqual(history["trained_geometry_ids"], ["old-exposed-geometry"])
        self.assertTrue(history["data_initializer"]["historical_exposure_only"])
        self.assertFalse(w._read(f.output / "provenance.json")["old_producer_promoted"])

    def test_actual_cpu_first9_parity_zero_new_action_and_strict_new_contract(self):
        f = self.initializer()
        c = self.seal_initializer(f)
        path, manifest = imp.initialized_brake_checkpoint(c, self.supervisor)
        new, cfg10, _ = self.g.load_checkpoint(path, expected_contracts=manifest["contracts"])
        old, cfg9, _ = self.g.load_checkpoint(f.source.output / f.source.name, expected_contracts=f.source.manifest["contracts"])
        obs = np.random.default_rng(636).normal(size=(8, 636)).astype(np.float32)
        before, after = np.asarray(self.g.infer(old, obs, config=cfg9)), np.asarray(self.g.infer(new, obs, config=cfg10))
        np.testing.assert_allclose(before[:, :9], after[:, :9], rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(after[:, 9:], np.zeros((8, 17), np.float32))
        self.assertNotEqual(manifest["contracts"], f.source.manifest["contracts"])
        self.assertEqual(manifest["contracts"]["action"]["id"], "contact_task_brake_motor_v1")
        self.assertEqual(manifest["contracts"]["observation"], f.source.manifest["contracts"]["observation"])
        with self.assertRaises(ValueError):
            self.g.load_checkpoint(path, expected_contracts=f.source.manifest["contracts"])
        with self.assertRaises(ValueError):
            imp.initialized_brake_checkpoint(c, self.supervisor, f.source.manifest["contracts"])
        self.assertEqual(imp.initialized_brake_checkpoint(c, self.supervisor, manifest["contracts"], purpose="train"), (path, manifest))

    def test_current_complete_frozen_evaluation_required_before_cpu_restore(self):
        f = self.initializer(evaluated=False)
        with patch.object(imp, "_cpu_learning", side_effect=AssertionError("Gate must precede CPU work")):
            with self.assertRaisesRegex(ValueError, "evaluation first"):
                self.initialize(f)
            job = self.evaluation(f.source, complete=False)
            with self.assertRaisesRegex(ValueError, "evaluation first"):
                self.initialize(f)
            path = Path(job["output"]) / "evaluation.json"
            report = w._read(path) | dict(complete=True, catalog_complete=True)
            path.write_text(json.dumps(report))
            job["details"]["files"]["evaluation.json"] = w._sha(path)
            for change in (dict(authorization_sha256="b" * 64), dict(state="failed"),
                    dict(config=job["config"] | dict(phase="research_nominal")),
                    dict(config=job["config"] | dict(checkpoint_job=imp.APPROVED["prepare169"][0])),
                    dict(details=job["details"] | dict(failure_category="hard_stop"))):
                with self.subTest(change=change), patch.dict(job, change), self.assertRaisesRegex(ValueError, "evaluation first"):
                    self.initialize(f)
            for change in (dict(stats_adaptation=True), dict(optimizer_updates=1),
                    dict(frozen_checkpoint=dict(job=f.source.job["id"], artifact=f.source.name, sha256="f" * 64))):
                path.write_text(json.dumps(report | change))
                job["details"]["files"]["evaluation.json"] = w._sha(path)
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "evaluation first"):
                    self.initialize(f)

    def test_malformed_full_numeric_abi_bc_and_nonshape_contract_changes_rejected(self):
        mutations = [lambda a: a.pop("leaf_0010"), lambda a: a.update(leaf_0005=np.zeros((718, 128), np.float32)),
            lambda a: a.update(leaf_0030=np.zeros(636, np.float64)),
            lambda a: a.update(leaf_0012=np.full((1,), np.nan, np.float32))]
        mutations += [lambda a, i=i: a.update({f"leaf_{i:04d}": np.asarray(1, np.int32)}) for i in (38, 39, 40)]
        for mutate in mutations:
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.initializer(mutate=mutate)
        for change in (lambda m: m["config"].update(initial_std=.2),
                lambda m: m["contracts"]["environment"]["controller"].update(gain_scale=2.),
                lambda m: m["contracts"]["environment"]["reward_spec"].update(id="arbitrary_reward")):
            f = self.fixture(metadata=change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.seal(f)

    def test_foreign_current_job_old_producer_and_hard_promotion_forbidden(self):
        f = self.initializer()
        for attr, value in (("authorization_id", "macro2-research-mode-v1"), ("worker_module", "foreign"),
                ("_authorization_sha256", "c" * 64)):
            with self.subTest(attr=attr), patch.object(self.supervisor, attr, value), self.assertRaises(ValueError):
                self.initialize(f)
        for change in (dict(state="succeeded"), dict(output=str(f.source.output)), dict(quota=imp.ZERO | dict(optimizer_updates=1))):
            with self.subTest(change=change), patch.dict(f.job, change), self.assertRaises(ValueError):
                self.initialize(f)
        with patch.dict(f.budget.actual, optimizer_updates=1), self.assertRaises(ValueError):
            self.initialize(f)
        c = self.seal_initializer(f)
        for change in (dict(state="failed"), dict(details=f.job["details"] | dict(hard_limit=True)),
                dict(details=f.job["details"] | dict(failure_category="hard_stop")), dict(authorization_sha256="c" * 64)):
            with self.subTest(change=change), patch.dict(f.job, change), self.assertRaises((ValueError, HardViolation)):
                imp.initialized_brake_checkpoint(c, self.supervisor)
        for change in (dict(checkpoint=f.source.name), dict(controller="task_space"), dict(checkpoint_job=f.source.job["id"]),
                dict(checkpoint_job=imp.APPROVED["prepare169"][0])):
            with self.subTest(change=change), self.assertRaises((ValueError, HardViolation)):
                imp.initialized_brake_checkpoint(c | change, self.supervisor)
        for purpose in ("export", "runtime_probe", "arbitrary"):
            with self.subTest(purpose=purpose), self.assertRaises(ValueError):
                imp.initialized_brake_checkpoint(c, self.supervisor, purpose=purpose)

    def test_resealed_initializer_semantic_counter_contract_history_provenance_tampering(self):
        f = self.initializer()
        c = self.seal_initializer(f)
        path = f.output / imp.BRAKE_CHECKPOINT
        original = {str(p.relative_to(f.output)): p.read_bytes() for p in f.output.rglob("*") if p.is_file()}
        manifest = w._read(path / "manifest.json")
        for mutation in ("counter", "optimizer", "old_actor", "stats", "contract", "history", "provenance", "BC"):
            m = deepcopy(manifest)
            if mutation in ("counter", "optimizer", "old_actor", "stats", "BC"):
                with np.load(path / "state.npz", allow_pickle=False) as a:
                    arrays = {n: a[n].copy() for n in a.files}
                index = {"counter": 32, "optimizer": 10, "old_actor": 1, "stats": 30, "BC": 38}[mutation]
                arrays[f"leaf_{index:04d}"] += 1
                with (path / "state.npz").open("wb") as stream:
                    np.savez(stream, **arrays)
                m["state_sha256"] = w._sha(path / "state.npz")
            elif mutation == "contract":
                m["contracts"] = f.source.manifest["contracts"]
            elif mutation == "history":
                m["curriculum"]["qualification_history"] = [dict(old_producer_promoted=True)]
            else:
                provenance = w._read(f.output / "provenance.json") | dict(inherited_qualification=True)
                (f.output / "provenance.json").write_text(json.dumps(provenance))
            (path / "manifest.json").write_text(json.dumps(m))
            f.job["details"]["files"].update({n: w._sha(f.output / n) for n in original})
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                imp.initialized_brake_checkpoint(c, self.supervisor)
            for n, value in original.items():
                (f.output / n).write_bytes(value)
            f.job["details"]["files"].update({n: w._sha(f.output / n) for n in original})

    def test_source_bridge_exact_archived_and_current_hashes_only(self):
        f = self.fixture()
        native, env = imp.REVIEWED_BRAKE_SOURCES
        # Only _source_spec is exercised here; these synthetic source hashes do
        # not claim that an archive containing different bytes passed _archive.
        for i, (name, old_hash) in enumerate(imp.REVIEWED_BRAKE_SOURCES.items()):
            f.spec["sources"].pop(f"archive/file_{i:04d}.py")
            f.spec["sources"][name] = old_hash
        bridges = {native: "c" * 64, env: "d" * 64, "src/boulder_v1/contact_task_brake.py": "e" * 64}
        self.physical.update(bridges)
        pins = deepcopy(self.supervisor.rules["old_account_sha256"])
        with patch.object(imp, "REVIEWED_BRAKE_BRIDGES", bridges):
            self.assertEqual(imp._source_spec(self.supervisor, "prepare169"), f.spec)
            for name in (*bridges, "src/boulder_v1/gpu_learning.py", "requirements-gpu.lock"):
                with self.subTest(name=name), patch.dict(self.physical, {name: "f" * 64}), self.assertRaisesRegex(ValueError, "nonowner"):
                    imp._source_spec(self.supervisor, "prepare169")
            with patch.dict(f.spec["sources"], {native: "0" * 64}), self.assertRaisesRegex(ValueError, "nonowner"):
                imp._source_spec(self.supervisor, "prepare169")
        self.assertEqual(self.supervisor.rules["old_account_sha256"], pins)

    def test_reviewed_bridge_hashes_match_checked_out_sources(self):
        # The old map remains brake02's provenance, not the current source epoch.
        for name, digest in imp.CURRENT_REVIEWED_BRIDGES.items():
            with self.subTest(name=name):
                self.assertEqual(w._sha(ROOT / name), digest)


if __name__ == "__main__":
    unittest.main()
