"""CPU-only scoped-bank receipts and fake PPO; no account, physics or GPU jobs."""
from collections import namedtuple
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "src")]
from scripts import research_campaign as research
from scripts import contact_task_worker as w
import test_contact_task_worker as fixtures


class ResearchCurriculumTests(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.WorkerTests(methodName="runTest")
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        f = self.f
        f.supervisor.authorization_id = research.AUTH_ID
        f.supervisor.rules = dict(schema="research_local_v1")
        f.budget.supervisor = f.supervisor
        self.parent = f.layout_bank("asymmetric")
        self.parent["authoring"] = dict(complete=True, admitted_starts=3, optimizer_calls=12)
        self.parent_job = f.seal_job("a" * 32, f.c | dict(operation="author", mode="pose_opt", layout_id="asymmetric"),
            {"bank.json": self.parent, "model.xml": self.parent["fixture_metadata"]["mjcf_xml"].encode()})
        self.request = f.c | dict(operation="author", mode="pose_opt", phase="research_nominal",
            layout_id="asymmetric", bank_job=self.parent_job["id"], updates=0, decisions=0)

    def scoped(self):
        bank = research.nominal_source(self.request, self.f.supervisor)
        job = self.f.seal_job("b" * 32, self.request, {"bank.json": bank,
            "model.xml": bank["fixture_metadata"]["mjcf_xml"].encode(), "source-scope.json": bank["research_scope"]})
        c = self.request | dict(operation="validate", mode="gpu_validate", decisions=600, bank_job=job["id"],
            task_list=[self.f.task("unload", 2)])
        return bank, c

    def test_derivation_preserves_exact_parent_and_excluded_manifest_without_optimization(self):
        f = self.f
        output = f.root / "derivation"
        output.mkdir()
        f.budget.job.update(id=output.name, output=str(output), config=self.request)
        before = (Path(self.parent_job["output"]) / "bank.json").read_bytes()
        result = research.derive_nominal(self.request, f.budget, output, f.supervisor)
        bank = w._read(output / "bank.json")
        scope = w._read(output / "source-scope.json")
        self.assertEqual(bank["starts"], self.parent["starts"][:1])
        self.assertEqual(scope["selected"], dict(index=0, start=self.parent["starts"][0], sha256=w._digest(self.parent["starts"][0])))
        self.assertEqual(scope["excluded"], [dict(index=i, start=s, sha256=w._digest(s)) for i, s in enumerate(self.parent["starts"]) if i])
        self.assertEqual(scope["parent_bank_sha256"], self.parent_job["details"]["files"]["bank.json"])
        self.assertEqual(scope["parent_job"], self.parent_job["id"])
        self.assertFalse(scope["whole_family_qualified"])
        self.assertFalse(bank["authoring"]["complete"])
        self.assertTrue(result["complete"] and bank["authoring"]["restricted_derivation_complete"])
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertEqual(f.budget.actual["optimizer_updates"], 0)
        self.assertEqual(bank["fixture_metadata"], self.parent["fixture_metadata"])
        self.assertEqual(bank["tasks"], self.parent["tasks"])
        self.assertEqual((output / "model.xml").read_bytes(), (Path(self.parent_job["output"]) / "model.xml").read_bytes())
        self.assertEqual((Path(self.parent_job["output"]) / "bank.json").read_bytes(), before)
        f.supervisor.integrity.assert_called_once_with(f.budget.job)
        with patch.dict(self.parent_job, state="failed"), self.assertRaises(ValueError):
            research.nominal_source(self.request, f.supervisor)

    def test_normalization_is_research_local_idempotent_and_quota_v1_unchanged(self):
        supervisor = object.__new__(research.Supervisor)
        supervisor.rules = deepcopy(research.POLICY)
        supervisor._normalizer = object.__new__(research.contract.Supervisor)
        supervisor._normalizer.rules = supervisor.rules
        c = supervisor.validate_config(self.request)
        self.assertEqual(supervisor.validate_config(c), c)
        self.assertEqual(c["phase"], "research_nominal")
        for change in (dict(updates=1), dict(decisions=1), dict(bank_job=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                supervisor.validate_config(self.request | change)
        with self.assertRaisesRegex(ValueError, "phase"):
            supervisor._normalizer.validate_config(self.request)
        for horizon in (16, 32, 64):
            c = supervisor.validate_config(self.request | dict(operation="train", mode="gpu_train", updates=9, horizon=horizon, nworld=8))
            self.assertEqual(supervisor.quota(c), research.ZERO | dict(policy_decisions=8 * (9 * horizon + 1000), optimizer_updates=36))
        with self.assertRaisesRegex(ValueError, "H64"):
            supervisor.validate_config(self.request | dict(operation="runtime_probe", updates=1, horizon=16))
        probe = supervisor.validate_config(self.request | dict(operation="runtime_probe", phase="anchor", updates=1, horizon=64, nworld=8))
        self.assertEqual((probe["operation"], probe["horizon"]), ("runtime_probe", 64))
        self.assertEqual(supervisor.validate_config(probe), probe)

    def test_scoped_bank_rejects_foreign_authority_schema_module_and_missing_phase(self):
        bank, c = self.scoped()
        self.assertEqual(w.load_bank(c, self.f.supervisor), bank)
        for key, value in (("authorization_id", "macro2-task-driven-support-v1"),
                ("rules", dict(schema="old")), ("worker_module", "scripts.other")):
            with self.subTest(key=key), patch.object(self.f.supervisor, key, value), self.assertRaises(ValueError):
                w.load_bank(c, self.f.supervisor)
        with self.assertRaises(ValueError):
            w.load_bank(c | dict(phase="anchor"), self.f.supervisor)
        with self.assertRaises(ValueError):
            w.load_bank(self.request, self.f.supervisor)

    def test_resigned_forged_scope_inserted_excluded_start_and_physical_changes_reject(self):
        bank, c = self.scoped()
        changes = [lambda b: b["research_scope"].__setitem__("parent_bank_sha256", "0" * 64),
            lambda b: b["research_scope"]["excluded"].pop(),
            lambda b: b["research_scope"]["selected"].__setitem__("sha256", "0" * 64),
            lambda b: b["starts"].append(deepcopy(self.parent["starts"][1])),
            lambda b: b["starts"][0].__setitem__("split", "heldout"),
            lambda b: b["starts"][0]["qpos"].__setitem__(0, 1.),
            lambda b: b["starts"][0]["qpos"].__setitem__(7, 0),
            lambda b: b["fixture_metadata"]["seed_qpos"].__setitem__(0, 1.),
            lambda b: b["controller"].__setitem__("gain_scale", 2.)]
        for change in changes:
            altered = deepcopy(bank)
            change(altered)
            self.f.rewrite_artifact(c["bank_job"], "bank.json", lambda b: (b.clear(), b.update(altered)))
            with self.subTest(change=change), self.assertRaises(ValueError):
                w.load_bank(c, self.f.supervisor)
        self.f.rewrite_artifact(c["bank_job"], "bank.json", lambda b: (b.clear(), b.update(bank)))
        self.f.rewrite_artifact(c["bank_job"], "source-scope.json", lambda s: s["excluded"].clear())
        with self.assertRaises(ValueError):
            w.load_bank(c, self.f.supervisor)

    def test_scope_binds_native_and_spec_but_not_the_network_or_default_spec(self):
        bank, c = self.scoped()
        _, spec = w._spec(c, bank)
        _, parent = w._spec(c, self.parent)
        self.assertEqual(set(parent), {"schema", "seed", "controller", "task_ids", "tasks", "layout_geometry_id",
            "physical_signature_sha256", "model_xml_sha256", "source_sha256", "start_ids"})
        self.assertEqual(parent["source_sha256"], w._digest({k: self.parent[k] for k in
            ("layout", "fixture_metadata", "physical_parameters", "controller", "starts")}))
        self.assertEqual(spec["scope_digest"], w._digest(bank["research_scope"]))
        self.assertNotEqual(spec["source_sha256"], parent["source_sha256"])
        unscoped = {k: v for k, v in bank.items() if k != "research_scope"}
        self.assertNotEqual(w._physical_signature(bank), w._physical_signature(unscoped))
        self.assertEqual(w.binding(fixtures.FakeEnv(6, bank, c["task_list"])),
            w.binding(fixtures.FakeEnv(6, self.parent, c["task_list"])))

    def test_preflight_preserves_strict_h64_and_requires_authenticated_scope_and_six_repeats(self):
        bank, c = self.scoped()
        train = c | dict(operation="train", mode="gpu_train", updates=1, nworld=8)
        for horizon in (16, 32, 64):
            w._preflight(train | dict(horizon=horizon), bank, self.f.budget, research=True)
            full = train | dict(phase="anchor", horizon=horizon)
            if horizon == 64:
                w._preflight(full, self.parent, self.f.budget)
            else:
                with self.assertRaisesRegex(ValueError, "H64"):
                    w._preflight(full, self.parent, self.f.budget)
        for horizon in (8, 128):
            with self.assertRaises(ValueError):
                w._preflight(train | dict(horizon=horizon), bank, self.f.budget, research=True)
        with self.assertRaises(ValueError):
            w._preflight(train, bank, self.f.budget)
        w._preflight(c, bank, self.f.budget, research=True)
        with self.assertRaisesRegex(ValueError, "six repeats"):
            w._preflight(c | dict(nworld=8), bank, self.f.budget, research=True)
        with self.assertRaises(ValueError):
            w._preflight(c, self.parent | dict(starts=self.parent["starts"][:1]), self.f.budget, research=True)

    def test_gpu_detects_research_instead_of_accepting_request_authority(self):
        f = self.f
        tasks = [f.task("unload", 2)]
        bank, _, _ = f.qualify_bank("full-validated", self.parent, tasks)
        f.native_witnesses("full-validated", bank, tasks)
        c = f.c | dict(operation="train", mode="gpu_train", layout_id="asymmetric", updates=1,
            bank_job="full-validated", task_list=tasks, horizon=16)
        with patch.object(w, "_headroom", return_value=False), patch.object(w, "_device", side_effect=AssertionError("No GPU")):
            self.assertEqual(w._gpu(c, f.budget, f.root, f.supervisor)["status"], "COOPERATIVE_STOP")
            with patch.object(f.supervisor, "worker_module", "foreign"), self.assertRaisesRegex(ValueError, "H64"):
                w._gpu(c, f.budget, f.root, f.supervisor)

    def test_scope_requires_fresh_native_one_and_gpu_six_positive_zero_rows_and_rejects_selection(self):
        f = self.f
        bank, c = self.scoped()
        tasks = c["task_list"]
        f.native_witnesses(self.parent_job["id"], self.parent, tasks)
        f.c = c
        accepted, spec, report = f.qualify_bank("restricted-validated", bank, tasks)
        request = c | dict(bank_job="restricted-validated")
        w._admission(request, accepted, f.supervisor, spec)
        with self.assertRaisesRegex(ValueError, "missing or failed"):
            w._native_admission(request, accepted, spec, f.supervisor, f.budget)
        f.native_witnesses(c["bank_job"], bank, tasks)
        witnesses = w._native_admission(request, accepted, spec, f.supervisor, f.budget)
        self.assertEqual(len(witnesses), 1)
        self.assertEqual(witnesses[0]["native_source_proof"]["scope_digest"], spec["scope_digest"])
        self.assertEqual(len(report["source_evidence"]), 1)
        self.assertEqual(report["research_scope"], bank["research_scope"])
        self.assertFalse(report["whole_family_qualified"])
        for arm in ("zero", "positive"):
            self.assertEqual(len(report["trials"][arm]["metrics"]), 6)
        for arm, field, value in (("positive", "task_success", False), ("positive", "physical_valid", False), ("zero", "task_success", True)):
            trials = deepcopy(report["trials"])
            trials[arm]["metrics"][0][field] = value
            self.assertFalse(w._qualification(spec, bank, trials)["training_gate"])
        trials = deepcopy(report["trials"])
        for arm in trials:
            trials[arm]["metrics"] = trials[arm]["metrics"][:2]
        self.assertFalse(w._qualification(spec, bank, trials)["training_gate"])
        with self.assertRaisesRegex(ValueError, "whole-family"):
            w.select(request | dict(operation="select", mode="pose_opt"), f.budget, f.root, f.supervisor)

    def test_training_uses_actual_horizon_everywhere_and_retains_scope_without_changing_ppo(self):
        f = self.f
        bank, c = self.scoped()
        _, spec = w._spec(c, bank)
        Learner = namedtuple("Learner", "rollouts environment_transitions bc_attempts")
        for horizon in (16, 32, 64):
            b, saved, kernels = fixtures.backend(), [], []
            env = fixtures.FakeEnv(8, bank, c["task_list"])
            env.reset = lambda: w._initial(b, env, c["seed"])
            contract = w.binding(env)
            def train(rollout, state, **kw):
                self.assertEqual((kw["horizon"], kw["updates"], kw["kernels"]), (horizon, 1, horizon))
                kw["budget"].charge("optimizer_updates", 4)
                learner = kw["learner"]
                return state, learner._replace(rollouts=learner.rollouts + 1,
                    environment_transitions=learner.environment_transitions + 8 * horizon), dict(proposals_finite=True)
            def save(path, learner, **kw):
                path.mkdir()
                saved.append(kw["curriculum"])
                self.assertEqual(kw["config"].initial_std, .5)
                self.assertEqual(kw["contracts"], contract)
            b.g = S(PPOConfig=lambda **kw: S(**kw), init_learner=lambda *a, **kw: Learner(0, 0, 0), train=train,
                training_kernels=lambda rollout, h, cfg: (kernels.append(h), h)[1], save_checkpoint=save)
            output = f.root / f"rollout-{horizon}"
            output.mkdir()
            f.budget.actual.update(policy_decisions=0, optimizer_updates=0)
            f.budget.job["quota"]["optimizer_updates"] = 8
            result = w._train(b, env, c | dict(operation="train", mode="gpu_train", horizon=horizon, updates=2, nworld=8), spec, {}, None,
                f.budget, output, contract, [], None)
            self.assertEqual(kernels, [horizon])
            self.assertEqual(result["RL_transitions"], 2 * 8 * horizon)
            self.assertEqual(f.budget.actual, dict(policy_decisions=2 * 8 * horizon, optimizer_updates=8))
            self.assertEqual(saved[0]["qualification_history"][0]["binding"]["research_scope"], bank["research_scope"])
            self.assertEqual(result["research_scope"], bank["research_scope"])


if __name__ == "__main__":
    unittest.main()
