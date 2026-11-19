"""Fenced CPU numeric-only v2-to-v3 units change, no real accounts or jobs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import contact_task_worker as w, research_import as imp
from scripts.stage1_campaign import HardViolation
from tests.test_contact_task_policy import numeric_checkpoint
from tests.test_contact_task_worker import sealed_receipts
from tests import test_research_brake_initializer as brake_tests


class ValueInitializerTests(unittest.TestCase):
    setUpClass = classmethod(brake_tests.BrakeInitializerTests.setUpClass.__func__)
    setUp = brake_tests.BrakeInitializerTests.setUp
    get = brake_tests.BrakeInitializerTests.get

    def fixture(self):
        directory = self.supervisor.directory/imp.VALUE_SOURCE
        directory.mkdir()
        def historical(a):
            a["leaf_0009"] = np.asarray(300, np.int32)
            for i in range(10, 28):
                a[f"leaf_{i:04d}"][:] = .125
            a["leaf_0028"] = np.array([173, 991], np.uint32)
            for i, value in ((32, 376), (33, 300), (34, 76), (35, 94), (36, 12032)):
                a[f"leaf_{i:04d}"] = np.asarray(value, np.int32)
            a["leaf_0037"] = np.asarray(2406.4, np.float32)
        path = directory/imp.VALUE_SOURCE_CHECKPOINT
        original = numeric_checkpoint(path, mutate=historical)
        original.update(config=w._ppo_profile(10), contracts=imp._stance_contract(original),
            curriculum=dict(stage=imp.policy.FAMILY, teacher_free=True, jobs=[imp.VALUE_SOURCE],
                qualification_history=[dict(bank_job="old-only", qualified=True)],
                trained_geometry_ids=["exposed-geometry"], data_initializer=dict(earlier_exposure="data-only")),
            external_cost_totals=imp.ZERO | dict(policy_decisions=12032, optimizer_updates=376))
        (path/"manifest.json").write_text(w.json.dumps(original))
        self.physical.update({n: w._sha(w.ROOT/n) for n in self.physical})
        source = dict(id=imp.VALUE_SOURCE, output=str(directory), state="succeeded",
            config=dict(operation="train", mode="gpu_train", controller="task_space_stance", phase="contact_physical"),
            sources=dict(self.physical), authorization_sha256=self.supervisor._authorization_sha256, details=dict(files={}))
        sealed_receipts(source)
        request = {k: source[k] for k in ("id", "output", "config", "sources", "fingerprint", "authorization_sha256")}
        w._write(directory/"request.json", request)
        result = dict(schema="stage1_result_v1", complete=True, final_checkpoint=imp.VALUE_SOURCE_CHECKPOINT,
            completed_updates=94, RL_transitions=12032, teacher_targets=False, imitation=False, BC_attempts=0,
            contracts=original["contracts"], actual_resources=original["external_cost_totals"])
        (directory/"result.json").write_text(w.json.dumps(result))
        source["details"]["files"] = {str(p.relative_to(directory)): w._sha(p) for p in directory.rglob("*") if p.is_file()}
        self.jobs[source["id"]] = source
        pins = {n: w._sha(directory/n) for n in imp.VALUE_SOURCE_PINS}
        self.enterContext(patch.object(imp, "VALUE_SOURCE_PINS", pins))
        c = self.supervisor.validate_config(dict(operation="initialize_value", mode="pose_opt", phase="contact_physical",
            controller="task_space_stance", checkpoint_job=imp.VALUE_SOURCE, checkpoint=imp.VALUE_SOURCE_CHECKPOINT,
            decisions=0, updates=0, seed=37))
        output = self.supervisor.directory/("c"*32)
        output.mkdir()
        job = dict(id=output.name, output=str(output), state="running", config=c, quota=dict(imp.ZERO),
            authorization_sha256=self.supervisor._authorization_sha256, details=dict(files={}))
        self.jobs[job["id"]] = job
        return S(source=source, original=original, path=path, output=output, c=c, job=job,
            budget=S(job=job, actual=dict(imp.ZERO), check=Mock()))

    def sealed(self, f):
        report = imp.initialize_value(f.c, f.budget, f.output, self.supervisor)
        sealed_receipts(f.job)
        (f.output/"result.json").write_text(w.json.dumps(report | dict(schema="stage1_result_v1")))
        f.job["details"]["files"] = {str(p.relative_to(f.output)): w._sha(p) for p in f.output.rglob("*") if p.is_file()}
        f.job["state"] = "succeeded"
        return f.c | dict(operation="train", mode="gpu_train", checkpoint_job=f.job["id"], checkpoint=imp.BRAKE_CHECKPOINT)

    def test_explicit_zero_work_normalization_and_only_source94(self):
        f = self.fixture()
        self.assertEqual(self.supervisor.validate_config(f.c), f.c)
        self.assertEqual(imp.ZERO, f.job["quota"])
        for change in (dict(checkpoint="checkpoint-0000000158"), dict(checkpoint_job="4"*32),
                dict(controller="task_space_brake"), dict(phase="anchor"), dict(updates=1), dict(decisions=False),
                dict(bank_job="b"*32), dict(task_list=[{}]), dict(prior_job="b"*32), dict(nworld=8),
                dict(contact_impratio=10), dict(reward_scale=.02), dict(external_path="/tmp/foreign")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.supervisor.validate_config(f.c | change)

    def test_numeric_copy_value_parity_fresh_optimizer_rng_counters_and_resolution(self):
        f = self.fixture()
        before = {n: (f.path/n).read_bytes() for n in ("manifest.json", "state.npz")}
        # Source authentication must not pass through the current-v3 checkpoint resolver.
        with patch.object(w, "_checkpoint", side_effect=AssertionError("No silent source resume")), \
                patch.object(self.g, "infer", side_effect=AssertionError("No initializer inference")):
            c = self.sealed(f)
        with patch.object(imp, "_cpu_learning", side_effect=AssertionError("Pure resolver only")):
            path, manifest = imp.initialized_value_checkpoint(c, self.supervisor, purpose="train")
            self.assertEqual(w._checkpoint(c, self.supervisor), (path, manifest))
            self.assertEqual(imp.initialized_value_checkpoint(c, self.supervisor, manifest["contracts"]), (path, manifest))
            with self.assertRaises(ValueError):
                imp.initialized_value_checkpoint(c, self.supervisor, f.original["contracts"])
            for purpose in ("export", "runtime_probe", "arbitrary"):
                with self.subTest(purpose=purpose), self.assertRaises(ValueError):
                    imp.initialized_value_checkpoint(c, self.supervisor, purpose=purpose)
        self.assertEqual(before, {n: (f.path/n).read_bytes() for n in before})
        old, cfg, _ = self.g.load_checkpoint(f.path, expected_contracts=f.original["contracts"])
        new, new_cfg, _ = self.g.load_checkpoint(path, expected_contracts=manifest["contracts"])
        self.assertEqual(cfg, new_cfg)
        for name in ("hidden", "actor", "log_std"):
            for a, b in zip(self.jax.tree.leaves(old.params[name]), self.jax.tree.leaves(new.params[name])):
                np.testing.assert_array_equal(a, b)
        for a, b in zip(old.stats, new.stats):
            np.testing.assert_array_equal(a, b)
        for name in ("w", "b"):
            np.testing.assert_array_equal(new.params["critic"][name], old.params["critic"][name]*np.float32(.01))
        observations = np.random.default_rng(636).normal(size=(8, 636)).astype(np.float32)
        np.testing.assert_array_equal(self.g.infer(new, observations, config=cfg), self.g.infer(old, observations, config=cfg))
        old_value = self.g.actor_critic(old.params, self.g.normalize(old.stats, observations), cfg.actor_mean_bound)[2]
        new_value = self.g.actor_critic(new.params, self.g.normalize(new.stats, observations), cfg.actor_mean_bound)[2]
        np.testing.assert_allclose(new_value, old_value*.01, rtol=2e-5, atol=1e-7)
        fresh = self.g.init_learner(636, seed=37, config=cfg)
        np.testing.assert_array_equal(new.key, fresh.key)
        self.assertFalse(np.array_equal(new.key, old.key))
        self.assertTrue(all(np.all(np.asarray(a) == 0) for a in self.jax.tree.leaves(new.opt_state)))
        for name in ("step", "accepted", "rejected", "rollouts", "environment_transitions", "simulated_seconds",
                "bc_attempts", "bc_accepted", "bc_samples"):
            self.assertEqual(float(getattr(new, name)), 0)
        expected = deepcopy(f.original["contracts"])
        expected["environment"]["reward_spec"] = w._pure().reward.scaled_spec()
        self.assertEqual(manifest["contracts"], expected)
        history = manifest["curriculum"]
        self.assertEqual(history["jobs"], [])
        self.assertEqual(history["qualification_history"], [])
        self.assertEqual(history["trained_geometry_ids"], ["exposed-geometry"])
        self.assertEqual(history["data_initializer"]["source_curriculum"], f.original["curriculum"])
        self.assertEqual(history["data_initializer"]["historical_learning_exposure"]["source_RL_transitions"], 12032)
        self.assertEqual(f.budget.actual, imp.ZERO)
        loaded, _, loaded_history = w._load_learner(S(g=self.g), c, manifest["contracts"], (path, manifest), supervisor=self.supervisor)
        np.testing.assert_array_equal(loaded.key, new.key)
        self.assertEqual(history, loaded_history)
        with self.assertRaises(ValueError):
            w._load_learner(S(g=self.g), c, expected, (f.path, f.original), supervisor=self.supervisor)

    def test_source_authentication_precedes_cpu_work(self):
        f = self.fixture()
        for change in (dict(state="failed"), dict(authorization_sha256="f"*64),
                dict(details=f.source["details"] | dict(failure_category="hard_stop")),
                dict(config=f.source["config"] | dict(controller="task_space_brake"))):
            with self.subTest(change=change), patch.dict(f.source, change), \
                    patch.object(imp, "_cpu_learning", side_effect=AssertionError("Gate first")), \
                    self.assertRaises((ValueError, HardViolation)):
                imp.initialize_value(f.c, f.budget, f.output, self.supervisor)
        with patch.dict(self.physical, {"src/boulder_v1/gpu_learning.py": "f"*64}), \
                self.assertRaisesRegex(ValueError, "nonowner"):
            imp._value_source(f.c, self.supervisor)
        with patch.dict(f.budget.actual, optimizer_updates=1), self.assertRaises(ValueError):
            imp.initialize_value(f.c, f.budget, f.output, self.supervisor)
        (f.path/"manifest.json").write_text(w.json.dumps(f.original | dict(config=w._ppo_profile(9))))
        f.source["details"]["files"][imp.VALUE_SOURCE_CHECKPOINT+"/manifest.json"] = w._sha(f.path/"manifest.json")
        with patch.object(imp, "_cpu_learning", side_effect=AssertionError("Gate first")), self.assertRaises(ValueError):
            imp.initialize_value(f.c, f.budget, f.output, self.supervisor)

    def test_resealed_initializer_parameter_counter_contract_history_and_provenance_tampering(self):
        f = self.fixture()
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
            for name in ("manifest.json", "state.npz"):
                f.job["details"]["files"][imp.BRAKE_CHECKPOINT+"/"+name] = w._sha(path/name)
            with self.subTest(leaf=index), self.assertRaises(ValueError):
                imp.initialized_value_checkpoint(c, self.supervisor)
            for name, data in before.items():
                (f.output/name).write_bytes(data)
        for mutation in ("reward", "qualification", "provenance"):
            altered = deepcopy(manifest)
            if mutation == "reward":
                altered["contracts"]["environment"]["reward_spec"]["reward_scale"] = .02
            elif mutation == "qualification":
                altered["curriculum"]["qualification_history"] = f.original["curriculum"]["qualification_history"]
            else:
                provenance = w._read(f.output/"provenance.json") | dict(inherited_qualification=True)
                (f.output/"provenance.json").write_text(w.json.dumps(provenance))
            (path/"manifest.json").write_text(w.json.dumps(altered))
            f.job["details"]["files"].update({n: w._sha(f.output/n) for n in before})
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                imp.initialized_value_checkpoint(c, self.supervisor)
            for name, data in before.items():
                (f.output/name).write_bytes(data)


if __name__ == "__main__":
    unittest.main()
