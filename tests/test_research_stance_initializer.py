"""CPU-only full learner transformation, using synthetic sealed brake lineage."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import research_import as imp, contact_task_worker as w
from tests import test_research_brake_initializer as brake_tests
from tests.test_contact_task_worker import sealed_receipts


class StanceInitializerTests(unittest.TestCase):
    setUpClass = classmethod(brake_tests.BrakeInitializerTests.setUpClass.__func__)
    setUp = brake_tests.BrakeInitializerTests.setUp
    get = brake_tests.BrakeInitializerTests.get
    fixture = brake_tests.BrakeInitializerTests.fixture
    seal = brake_tests.BrakeInitializerTests.seal
    fingerprint = brake_tests.BrakeInitializerTests.fingerprint
    evaluation = brake_tests.BrakeInitializerTests.evaluation
    initializer = brake_tests.BrakeInitializerTests.initializer
    initialize = brake_tests.BrakeInitializerTests.initialize
    seal_initializer = brake_tests.BrakeInitializerTests.seal_initializer

    def source(self):
        f = self.initializer()
        old_id = f.job["id"]
        f.output.rmdir()
        f.output = self.supervisor.directory/imp.STANCE_SOURCE
        f.output.mkdir()
        f.job.update(id=imp.STANCE_SOURCE, output=str(f.output))
        del self.jobs[old_id]
        self.jobs[imp.STANCE_SOURCE] = f.job
        self.seal_initializer(f)
        return f

    def stance(self):
        source = self.source()
        c = self.supervisor.validate_config(dict(operation="initialize_stance", mode="pose_opt",
            phase="contact_physical", controller="task_space_stance", checkpoint_job=imp.STANCE_SOURCE,
            checkpoint=imp.BRAKE_CHECKPOINT, updates=0, decisions=0, seed=29))
        output = self.supervisor.directory/("c"*32)
        output.mkdir()
        job = dict(id=output.name, output=str(output), state="running", config=c, quota=dict(imp.ZERO),
            authorization_sha256=self.supervisor._authorization_sha256, details=dict(files={}))
        self.jobs[job["id"]] = job
        budget = S(job=job, actual=dict(imp.ZERO), check=Mock())
        return S(source=source, c=c, output=output, job=job, budget=budget)

    def sealed(self, f):
        report = imp.initialize_stance(f.c, f.budget, f.output, self.supervisor)
        sealed_receipts(f.job)
        (f.output/"result.json").write_text(w.json.dumps(report | dict(schema="stage1_result_v1")))
        f.job["details"]["files"] = {str(p.relative_to(f.output)): w._sha(p) for p in f.output.rglob("*") if p.is_file()}
        f.job["state"] = "succeeded"
        return f.c | dict(operation="train", checkpoint_job=f.job["id"])

    def test_explicit_source0_normalization_and_old169_still_exact(self):
        f = self.stance()
        self.assertEqual(self.supervisor.validate_config(f.c), f.c)
        for change in (dict(checkpoint="checkpoint-0000000169"), dict(checkpoint_job="a"*32),
                dict(controller="task_space_brake"), dict(phase="anchor"), dict(updates=1), dict(decisions=False),
                dict(bank_job="b"*32), dict(external_path="/tmp/foreign"), dict(task_list=[{}])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.supervisor.validate_config(f.c | change)

    def test_cpu_numeric_initializer_new_contract_fresh_state_zero_execution_and_resolution(self):
        f = self.stance()
        source = f.source.output/imp.BRAKE_CHECKPOINT
        original = {n: (source/n).read_bytes() for n in ("manifest.json", "state.npz")}
        with patch.object(self.g, "infer", side_effect=AssertionError("No actor calls")):
            c = self.sealed(f)
        with patch.object(imp, "_cpu_learning", side_effect=AssertionError("Resolver must be engine/device-free")):
            path, manifest = imp.initialized_stance_checkpoint(c, self.supervisor, purpose="train")
            self.assertEqual(w._checkpoint(c, self.supervisor), (path, manifest))
        self.assertEqual({n: (source/n).read_bytes() for n in original}, original)
        old, _, _ = self.g.load_checkpoint(source, expected_contracts=w._read(source/"manifest.json")["contracts"])
        learner, cfg, _ = self.g.load_checkpoint(path, expected_contracts=manifest["contracts"])
        for a, b in zip(self.jax.tree.leaves((old.params, old.stats)), self.jax.tree.leaves((learner.params, learner.stats))):
            np.testing.assert_array_equal(a, b)
        fresh = self.g.init_learner(636, seed=29, config=cfg)
        np.testing.assert_array_equal(learner.key, fresh.key)
        self.assertFalse(np.array_equal(learner.key, old.key))
        self.assertTrue(all(np.all(np.asarray(a) == 0) for a in self.jax.tree.leaves(learner.opt_state)))
        self.assertEqual(manifest["contracts"]["action"]["id"], "contact_task_stance_motor_v2")
        self.assertEqual(manifest["contracts"]["environment"]["contact_numerics"], w._pure().contact.contact_numerics())
        self.assertEqual(manifest["curriculum"]["jobs"], [])
        self.assertEqual(manifest["curriculum"]["qualification_history"], [])
        self.assertEqual(manifest["curriculum"]["trained_geometry_ids"], ["old-exposed-geometry"])
        loaded, _, history = w._load_learner(S(g=self.g), c, manifest["contracts"], (path, manifest), supervisor=self.supervisor)
        np.testing.assert_array_equal(loaded.key, learner.key)
        self.assertEqual(history, manifest["curriculum"])
        self.assertEqual(f.budget.actual, imp.ZERO)
        with self.assertRaises(ValueError):
            self.g.load_checkpoint(path, expected_contracts=w._read(source/"manifest.json")["contracts"])

    def test_resealed_contract_history_parameters_and_source_promotion_rejected(self):
        f = self.stance()
        c = self.sealed(f)
        path = f.output/imp.BRAKE_CHECKPOINT
        manifest = w._read(path/"manifest.json")
        for change in (dict(controller="task_space_brake"), dict(phase="anchor"), dict(checkpoint_job=imp.STANCE_SOURCE)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                imp.initialized_stance_checkpoint(c | change, self.supervisor)
        for field in ("state", "authorization_sha256", "details"):
            value = {"state": "failed", "authorization_sha256": "b"*64,
                "details": f.job["details"] | dict(failure_category="hard_stop")}[field]
            with patch.dict(f.job, {field: value}), self.assertRaises(ValueError):
                imp.initialized_stance_checkpoint(c, self.supervisor)
        state = (path/"state.npz").read_bytes()
        for index in (1, 10, 30, 32, 38):
            with np.load(path/"state.npz", allow_pickle=False) as archive:
                arrays = {n: archive[n].copy() for n in archive.files}
            arrays[f"leaf_{index:04d}"] += 1
            with (path/"state.npz").open("wb") as stream:
                np.savez(stream, **arrays)
            mutated = deepcopy(manifest)
            mutated["state_sha256"] = w._sha(path/"state.npz")
            (path/"manifest.json").write_text(w.json.dumps(mutated))
            for name in ("manifest.json", "state.npz"):
                f.job["details"]["files"][imp.BRAKE_CHECKPOINT+"/"+name] = w._sha(path/name)
            with self.subTest(leaf=index), self.assertRaises(ValueError):
                imp.initialized_stance_checkpoint(c, self.supervisor)
            (path/"state.npz").write_bytes(state)
        f.job["details"]["files"][imp.BRAKE_CHECKPOINT+"/state.npz"] = w._sha(path/"state.npz")
        mutated = deepcopy(manifest)
        mutated["curriculum"]["qualification_history"] = [dict(inherited=True)]
        (path/"manifest.json").write_text(w.json.dumps(mutated))
        f.job["details"]["files"][imp.BRAKE_CHECKPOINT+"/manifest.json"] = w._sha(path/"manifest.json")
        with self.assertRaises(ValueError):
            imp.initialized_stance_checkpoint(c, self.supervisor)

    def test_reviewed_stance_bridge_is_exact_and_old_brake_epoch_unchanged(self):
        f = self.fixture()
        old = deepcopy(imp.REVIEWED_BRAKE_BRIDGES)
        for i, (name, digest) in enumerate(imp.REVIEWED_BRAKE_SOURCES.items()):
            f.spec["sources"].pop(f"archive/file_{i:04d}.py")
            f.spec["sources"][name] = digest
        bridges = {n: "c"*64 for n in (*old, "src/boulder_v1/contact_task_stance.py", "src/boulder_v1/contact_task_contact.py")}
        self.physical.update(bridges)
        with patch.object(imp, "REVIEWED_STANCE_BRIDGES", bridges):
            self.assertEqual(imp._source_spec(self.supervisor, "prepare169"), f.spec)
            for name in (*bridges, "src/boulder_v1/gpu_learning.py", "requirements-gpu.lock"):
                with self.subTest(name=name), patch.dict(self.physical, {name: "f"*64}), self.assertRaises(ValueError):
                    imp._source_spec(self.supervisor, "prepare169")
        self.assertEqual(imp.REVIEWED_BRAKE_BRIDGES, old)
        self.assertEqual(old["scripts/contact_task_native.py"], "8eef854b964ae0e6d2f823083bcedbfcdd2e4c855a6f59f6b71fb9b4ae07ee7c")

    def test_reviewed_reward_epoch_import_keeps_old_brake_and_stance_provenance_bytes(self):
        f = self.fixture()
        old_brake, old_stance = deepcopy(imp.REVIEWED_BRAKE_BRIDGES), deepcopy(imp.REVIEWED_STANCE_BRIDGES)
        for i, (name, digest) in enumerate(imp.REVIEWED_BRAKE_SOURCES.items()):
            f.spec["sources"].pop(f"archive/file_{i:04d}.py")
            f.spec["sources"][name] = digest
        self.physical.update(imp.REVIEWED_REWARD_BRIDGES)
        self.assertEqual(imp._source_spec(self.supervisor, "prepare169"), f.spec)
        for name in (*imp.REVIEWED_REWARD_BRIDGES, "src/boulder_v1/gpu_learning.py", "requirements-gpu.lock"):
            with self.subTest(name=name), patch.dict(self.physical, {name: "f"*64}), self.assertRaises(ValueError):
                imp._source_spec(self.supervisor, "prepare169")
        self.assertEqual(imp.REVIEWED_BRAKE_BRIDGES, old_brake)
        self.assertEqual(imp.REVIEWED_STANCE_BRIDGES, old_stance)
        # Reconstruct old provenance using the producer's captured epoch, not current sources.
        old_job = f.job | dict(sources=old_brake)
        first = w.json.dumps(imp._provenance(old_job, "prepare169", f.spec), sort_keys=True)
        with patch.object(imp, "REVIEWED_REWARD_BRIDGES", {}):
            second = w.json.dumps(imp._provenance(old_job, "prepare169", f.spec), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
