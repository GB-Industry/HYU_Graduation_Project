"""Synthetic sealed 94 -> value78 -> target lineage, CPU only, no real jobs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import contact_task_worker as w, research_import as imp
from tests import test_research_value_initializer as value_tests
from tests.test_contact_task_worker import sealed_receipts


class TargetInitializerTests(unittest.TestCase):
    setUpClass = classmethod(value_tests.ValueInitializerTests.setUpClass.__func__)
    setUp = value_tests.ValueInitializerTests.setUp
    get = value_tests.ValueInitializerTests.get

    def fixture(self):
        value = value_tests.ValueInitializerTests.fixture(self)
        old_id = value.job["id"]
        value.output.rename(self.supervisor.directory/imp.TARGET_SOURCE)
        value.output = self.supervisor.directory/imp.TARGET_SOURCE
        value.job.update(id=imp.TARGET_SOURCE, output=str(value.output))
        del self.jobs[old_id]
        self.jobs[value.job["id"]] = value.job
        value_tests.ValueInitializerTests.sealed(self, value)
        w._write(value.output/"request.json", {k: value.job[k] for k in
            ("id", "output", "config", "sources", "fingerprint", "authorization_sha256")})
        value.job["details"]["files"]["request.json"] = w._sha(value.output/"request.json")
        pins = {n: w._sha(value.output/n) for n in imp.TARGET_SOURCE_PINS}
        self.enterContext(patch.object(imp, "TARGET_SOURCE_PINS", pins))
        c = self.supervisor.validate_config(dict(operation="initialize_target", mode="pose_opt", phase="contact_physical",
            controller="task_space_target", checkpoint_job=imp.TARGET_SOURCE, checkpoint=imp.BRAKE_CHECKPOINT,
            decisions=0, updates=0, seed=43))
        output = self.supervisor.directory/("d"*32)
        output.mkdir()
        job = dict(id=output.name, output=str(output), state="running", config=c, quota=dict(imp.ZERO),
            authorization_sha256=self.supervisor._authorization_sha256, details=dict(files={}))
        self.jobs[job["id"]] = job
        return S(value=value, path=value.output/imp.BRAKE_CHECKPOINT, output=output, job=job, c=c,
            budget=S(job=job, actual=dict(imp.ZERO), check=Mock()))

    def sealed(self, f):
        report = imp.initialize_target(f.c, f.budget, f.output, self.supervisor)
        sealed_receipts(f.job)
        (f.output/"result.json").write_text(w.json.dumps(report | dict(schema="stage1_result_v1")))
        f.job["details"]["files"] = {str(p.relative_to(f.output)): w._sha(p) for p in f.output.rglob("*") if p.is_file()}
        f.job["state"] = "succeeded"
        return f.c | dict(operation="evaluate", mode="gpu_eval", checkpoint_job=f.job["id"])

    def baseline(self, c, manifest):
        directory = self.supervisor.directory/("e"*32)
        directory.mkdir()
        job = dict(id=directory.name, state="succeeded", output=str(directory), sources=dict(self.physical),
            config=c, authorization_sha256=self.supervisor._authorization_sha256, details=dict(files={}))
        report = dict(schema="contact_task_evaluation_v1", complete=True, catalog_complete=True,
            stats_adaptation=False, optimizer_updates=0, contracts=manifest["contracts"],
            frozen_checkpoint=dict(job=c["checkpoint_job"], artifact=c["checkpoint"], sha256=manifest["state_sha256"]))
        w._write(directory/"evaluation.json", report)
        sealed_receipts(job)
        job["details"]["files"]["evaluation.json"] = w._sha(directory/"evaluation.json")
        self.jobs[job["id"]] = job
        return job, report

    def test_explicit_normalization_source_and_zero_work(self):
        f = self.fixture()
        self.assertEqual(self.supervisor.validate_config(f.c), f.c)
        self.assertEqual(imp.ZERO, f.job["quota"])
        for change in (dict(checkpoint_job=imp.VALUE_SOURCE), dict(checkpoint=imp.VALUE_SOURCE_CHECKPOINT),
                dict(controller="task_space_stance"), dict(phase="anchor"), dict(updates=1), dict(decisions=False),
                dict(nworld=8), dict(bank_job="b"*32), dict(task_list=[{}]), dict(contact_impratio=10),
                dict(reward_scale=.02), dict(external_path="/tmp/foreign")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.supervisor.validate_config(f.c | change)

    def test_numeric_channel7_only_exact_critic_stats_fresh_state_and_baseline_gate(self):
        f = self.fixture()
        before = {n: (f.path/n).read_bytes() for n in ("manifest.json", "state.npz")}
        provenance78 = (f.path.parent/"provenance.json").read_bytes()
        with patch.object(self.g, "infer", side_effect=AssertionError("No initializer inference")):
            c = self.sealed(f)
        with patch.object(imp, "_cpu_learning", side_effect=AssertionError("Pure resolver only")):
            path, manifest = imp.initialized_target_checkpoint(c, self.supervisor)
            self.assertEqual(w._checkpoint(c, self.supervisor), (path, manifest))
            with self.assertRaisesRegex(ValueError, "baseline evaluation"):
                imp.initialized_target_checkpoint(c, self.supervisor, purpose="train")
            baseline, report = self.baseline(c, manifest)
            self.assertEqual(imp.initialized_target_checkpoint(c, self.supervisor, purpose="train"), (path, manifest))
            for change in (dict(catalog_complete=False), dict(stats_adaptation=True), dict(optimizer_updates=1)):
                (Path(baseline["output"])/"evaluation.json").write_text(w.json.dumps(report | change))
                baseline["details"]["files"]["evaluation.json"] = w._sha(Path(baseline["output"])/"evaluation.json")
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "baseline evaluation"):
                    imp.initialized_target_checkpoint(c, self.supervisor, purpose="train")
            (Path(baseline["output"])/"evaluation.json").write_text(w.json.dumps(report))
            baseline["details"]["files"]["evaluation.json"] = w._sha(Path(baseline["output"])/"evaluation.json")
        self.assertEqual(before, {n: (f.path/n).read_bytes() for n in before})
        self.assertEqual(provenance78, (f.path.parent/"provenance.json").read_bytes())
        original = w._read(f.path/"manifest.json")
        old, cfg, _ = self.g.load_checkpoint(f.path, expected_contracts=original["contracts"])
        new, _, _ = self.g.load_checkpoint(path, expected_contracts=manifest["contracts"])
        for name in ("hidden", "critic"):
            for a, b in zip(self.jax.tree.leaves(old.params[name]), self.jax.tree.leaves(new.params[name])):
                np.testing.assert_array_equal(a, b)
        for name in ("w", "b"):
            expected = np.array(old.params["actor"][name])
            expected[..., 7] = 0.
            np.testing.assert_array_equal(new.params["actor"][name], expected)
        expected = np.array(old.params["log_std"])
        expected[7] = np.float32(np.log(.5))
        np.testing.assert_array_equal(new.params["log_std"], expected)
        for a, b in zip(new.stats, old.stats):
            np.testing.assert_array_equal(a, b)
        fresh = self.g.init_learner(636, seed=43, config=cfg)
        np.testing.assert_array_equal(new.key, fresh.key)
        self.assertFalse(np.array_equal(new.key, old.key))
        self.assertTrue(all(np.all(np.asarray(a) == 0) for a in self.jax.tree.leaves(new.opt_state)))
        for name in ("step", "accepted", "rejected", "rollouts", "environment_transitions", "simulated_seconds",
                "bc_attempts", "bc_accepted", "bc_samples"):
            self.assertEqual(float(getattr(new, name)), 0.)
        restored = w._load_learner(S(g=self.g), c, manifest["contracts"], (path, manifest), supervisor=self.supervisor)
        np.testing.assert_array_equal(restored[0].key, new.key)
        history = manifest["curriculum"]
        self.assertEqual(history["jobs"], [])
        self.assertEqual(history["qualification_history"], [])
        self.assertEqual(history["data_initializer"]["source_curriculum"], original["curriculum"])
        self.assertEqual(history["data_initializer"]["transformation"]["neutral_target_fraction"], .5)
        self.assertEqual(f.budget.actual, imp.ZERO)

    def test_authentication_before_cpu_and_resealed_numeric_contract_provenance_tampering(self):
        f = self.fixture()
        with patch.dict(f.budget.actual, optimizer_updates=1), patch.object(imp, "_cpu_learning", side_effect=AssertionError), self.assertRaises(ValueError):
            imp.initialize_target(f.c, f.budget, f.output, self.supervisor)
        with patch.dict(self.physical, {"src/boulder_v1/gpu_learning.py": "f"*64}), \
                patch.object(imp, "_cpu_learning", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "nonowner"):
            imp.initialize_target(f.c, f.budget, f.output, self.supervisor)
        c = self.sealed(f)
        path = f.output/imp.BRAKE_CHECKPOINT
        before = {str(p.relative_to(f.output)): p.read_bytes() for p in f.output.rglob("*") if p.is_file()}
        manifest = w._read(path/"manifest.json")
        for index in (0, 1, 2, 3, 4, 8, 9, 10, 29, 30, 31, 32, 36, 38):
            with np.load(path/"state.npz", allow_pickle=False) as archive:
                arrays = {n: archive[n].copy() for n in archive.files}
            arrays[f"leaf_{index:04d}"] += 1
            with (path/"state.npz").open("wb") as stream:
                np.savez(stream, **arrays)
            (path/"manifest.json").write_text(w.json.dumps(manifest | dict(state_sha256=w._sha(path/"state.npz"))))
            f.job["details"]["files"].update({n: w._sha(f.output/n) for n in before})
            with self.subTest(leaf=index), self.assertRaises(ValueError):
                imp.initialized_target_checkpoint(c, self.supervisor)
            for name, data in before.items():
                (f.output/name).write_bytes(data)
        for change in (dict(controller="task_space_stance"), dict(phase="anchor"), dict(checkpoint_job=imp.TARGET_SOURCE)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                imp.initialized_target_checkpoint(c | change, self.supervisor)

    def test_reviewed_target_hashes_exact_and_frozen_historical_maps(self):
        from tests.test_research_stance_initializer import StanceInitializerTests
        f = StanceInitializerTests.fixture(self)
        maps = deepcopy((imp.REVIEWED_BRAKE_BRIDGES, imp.REVIEWED_STANCE_BRIDGES, imp.REVIEWED_REWARD_BRIDGES))
        for i, (name, digest) in enumerate(imp.REVIEWED_BRAKE_SOURCES.items()):
            f.spec["sources"].pop(f"archive/file_{i:04d}.py")
            f.spec["sources"][name] = digest
        self.physical.update(imp.REVIEWED_TARGET_BRIDGES)
        self.assertTrue(imp.REVIEWED_TARGET_BRIDGES)
        self.assertEqual(imp._source_spec(self.supervisor, "prepare169"), f.spec)
        for name, digest in imp.REVIEWED_TARGET_BRIDGES.items():
            self.assertEqual(w._sha(w.ROOT/name), imp.CURRENT_REVIEWED_BRIDGES[name])
            with self.subTest(name=name), patch.dict(self.physical, {name: "f"*64}), self.assertRaises(ValueError):
                imp._source_spec(self.supervisor, "prepare169")
        self.assertEqual(maps, (imp.REVIEWED_BRAKE_BRIDGES, imp.REVIEWED_STANCE_BRIDGES, imp.REVIEWED_REWARD_BRIDGES))


if __name__ == "__main__":
    unittest.main()
