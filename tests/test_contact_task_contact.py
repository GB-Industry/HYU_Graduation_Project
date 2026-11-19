"""CPU-only pure contracts and fake owners, fenced to /tmp/opencode; no accounts.

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest tests.test_contact_task_contact
"""
import ast
import builtins
from copy import deepcopy
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np

from scripts import contact_task_worker as w, research_v2_campaign as v2
from tests import test_contact_task_worker as fixtures


class ContactDerivativeTests(unittest.TestCase):
    task = fixtures.WorkerTests.task

    def setUp(self):
        fixtures.WorkerTests.setUp(self)
        self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("No jobs/processes")))
        self.enterContext(patch.object(v2.base.contract.Supervisor, "__init__", side_effect=AssertionError("No old account")))
        self.contact = self.api.contact
        self.supervisor.authorization_id = v2.AUTH_ID
        self.supervisor.rules = dict(schema="research_local_v2")
        self.parent = self.seal(self.contact.PARENT_JOB,
            dict(operation="author", mode="pose_opt", phase="anchor", layout_id="movement_anchor"), self.bank)
        self.author_config = dict(operation="author", mode="pose_opt", phase=self.contact.PHASE,
            contact_impratio=10, bank_job=self.parent["id"], updates=0, decisions=0, nworld=1, candidate=0)

    def seal(self, identity, config, bank, name="bank.json"):
        output = self.root/identity
        output.mkdir()
        w._write(output/name, bank)
        job = dict(id=identity, state="succeeded", output=str(output), config=config,
            details=dict(files={name: w._sha(output/name)}))
        fixtures.sealed_receipts(job)
        self.jobs[identity] = job
        return job

    def derive(self, impratio=10, parent=None):
        return self.contact.derive_bank(self.bank if parent is None else parent, impratio,
            parent_job=self.parent["id"], parent_bank_sha256=self.parent["details"]["files"]["bank.json"])

    def normalizer(self):
        supervisor = object.__new__(v2.Supervisor)
        supervisor._normalizer = object.__new__(v2.base.contract.Supervisor)
        supervisor._normalizer.rules = dict(max_nworld=32, max_updates=8192, max_horizon=128, max_decisions=4000)
        return supervisor

    def test_config_roundtrip_strict_whitelist_and_unchanged_quota(self):
        s = self.normalizer()
        for value in (10, 100):
            c = s.validate_config(self.author_config | dict(contact_impratio=value))
            self.assertEqual(c["phase"], self.contact.PHASE)
            self.assertEqual(c["contact_impratio"], value)
            self.assertEqual(s.validate_config(c), c)
            self.assertTrue(all(v == 0 for v in s.quota(c).values()))
        for op, mode in (("native", "native_qual"), ("validate", "gpu_validate")):
            request = self.c | dict(operation=op, mode=mode, bank_job="a"*32, phase=self.contact.PHASE)
            if op == "native":
                request["nworld"] = 1
            for field in ({}, dict(contact_impratio=100)):
                c = s.validate_config(request | field)
                self.assertEqual(s.validate_config(c), c)
                self.assertEqual("contact_impratio" in c, bool(field))
        invalid = [dict(contact_impratio=v) for v in (None, True, 1, 0, 11, 1000, 10., "10")]
        invalid += [dict(operation="contact_author"), dict(operation="train", mode="gpu_train"),
            dict(operation="evaluate", mode="gpu_eval"), dict(operation="export"), dict(phase="anchor"),
            dict(bank_job="a"*32), dict(updates=1), dict(decisions=1), dict(nworld=2), dict(candidate=1),
            dict(task_list=[self.task()]), dict(checkpoint_job="b"*32, checkpoint="actor"),
            dict(native_control="closed_loop"), dict(unknown_contact_option=True)]
        for change in invalid:
            with self.subTest(change=change), self.assertRaises(ValueError):
                s.validate_config(self.author_config | change)
        with self.assertRaises(ValueError):
            s.validate_config({k: v for k, v in self.author_config.items() if k != "contact_impratio"})

    def test_exact_single_XML_delta_and_all_starts_profile_geometry_preserved(self):
        original = deepcopy(self.bank)
        for value in (10, 100):
            child = self.derive(value)
            xml = child["fixture_metadata"]["mjcf_xml"]
            expected = original["fixture_metadata"]["mjcf_xml"].replace("<option ", f"<option impratio='{value}' ", 1)
            self.assertEqual(xml, expected)
            self.assertEqual(ET.fromstring(xml).find("option").get("impratio"), str(value))
            self.assertIsNone(ET.fromstring(original["fixture_metadata"]["mjcf_xml"]).find("option").get("impratio"))
            digest = hashlib.sha256(expected.encode()).hexdigest()
            self.assertNotEqual(digest, original["model_xml_sha256"])
            self.assertEqual(child["model_xml_sha256"], digest)
            self.assertEqual(child["fixture_metadata"]["model_xml_sha256"], digest)
            for key in ("starts", "layout", "controller", "physical_parameters"):
                self.assertEqual(child[key], original[key])
                self.assertIsNot(child[key], self.bank[key])
            for key in original["fixture_metadata"]:
                if key not in ("mjcf_xml", "model_xml_sha256"):
                    self.assertEqual(child["fixture_metadata"][key], original["fixture_metadata"][key])
            for before, after in zip(original["tasks"], child["tasks"]):
                expected_task = deepcopy(before)
                expected_task["context"]["model_sha256"] = digest
                self.assertEqual(after, expected_task)
            self.assertEqual(child["contact_variant"]["parent_bank"], original)
            self.assertFalse(child["training_gate"])
            self.assertFalse(child["physical_qualified"])
            w._bank_identity(child, self.c)
        self.assertEqual(self.bank, original)
        self.assertIn("src/boulder_v1/contact_task_contact.py", w._physical_sources())
        self.assertNotEqual(w._physical_signature(self.derive(10)), w._physical_signature(self.derive(100)))

    def test_reconstruction_rejects_every_field_drift_including_sub_epsilon(self):
        changes = [lambda b: b.update(extra=True), lambda b: b.update(training_gate=True),
            lambda b: b.update(task_qualification=dict(training_gate=True)),
            lambda b: b["starts"][0]["qpos"].__setitem__(0, 1e-15),
            lambda b: b["starts"][1]["preload"].__setitem__(0, 1e-15),
            lambda b: b["starts"][2]["stance_feedforward"].__setitem__(0, 1e-15),
            lambda b: b["physical_parameters"].update(grip_capacity=10000.),
            lambda b: b["fixture_metadata"].update(mjcf_xml=b["fixture_metadata"]["mjcf_xml"]+" "),
            lambda b: b["tasks"][0]["context"].update(model_sha256=self.bank["model_xml_sha256"]),
            lambda b: b["contact_variant"].update(contact_impratio=100),
            lambda b: b["contact_variant"].update(parent_job="a"*32),
            lambda b: b["contact_variant"].update(parent_effective_impratio=2)]
        for change in changes:
            bank = self.derive()
            change(bank)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.contact.preflight(bank)
        with self.assertRaises(ValueError):
            self.api.layout.make_fixture(self.derive())
        for value in (True, 1, 10., "10", 1000):
            with self.assertRaises(ValueError):
                self.derive(value)
        parent = deepcopy(self.bank)
        parent["fixture_metadata"]["mjcf_xml"] = parent["fixture_metadata"]["mjcf_xml"].replace("<option ", "<option impratio='1' ", 1)
        parent["model_xml_sha256"] = parent["fixture_metadata"]["model_xml_sha256"] = hashlib.sha256(parent["fixture_metadata"]["mjcf_xml"].encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "absent impratio"):
            self.derive(parent=parent)

    def test_parent_qualification_is_not_inherited(self):
        parent = deepcopy(self.bank)
        parent.update(task_qualification=dict(training_gate=True), qualification=dict(passed=True),
            validation=dict(training_gate=True), physical_signature_sha256="a"*64, training_gate=True)
        child = self.derive(parent=parent)
        for key in ("task_qualification", "qualification", "validation", "physical_signature_sha256"):
            self.assertNotIn(key, child)
        self.assertFalse(child["training_gate"])
        self.contact.preflight(child)

    def test_worker_author_is_pure_zero_work_and_source_parent_sealed(self):
        output = self.root/"current"
        output.mkdir()
        c = self.normalizer().validate_config(self.author_config)
        self.budget.job.update(config=c, output=str(output), quota=self.normalizer().quota(c))
        report = w.run(c, self.budget, output, self.supervisor)
        child = w._read(output/"bank.json")
        self.assertEqual(child, self.derive())
        self.assertEqual((output/"model.xml").read_text(), child["fixture_metadata"]["mjcf_xml"])
        self.assertTrue(report["complete"] and report["diagnostic_only"])
        self.assertFalse(report["training_gate"])
        self.assertTrue(all(value == 0 for value in self.budget.actual.values()))

    def test_load_bank_binds_same_account_parent_and_optional_variant_config(self):
        child = self.derive()
        author = self.seal("a"*32, self.author_config, child)
        c = self.c | dict(bank_job=author["id"], phase=self.contact.PHASE)
        self.assertEqual(w.load_bank(c, self.supervisor), child)
        self.assertEqual(w.load_bank(c | dict(contact_impratio=10), self.supervisor), child)
        for change in (dict(contact_impratio=100), dict(contact_impratio=10.), dict(phase="anchor"), dict(operation="train"),
                dict(operation="evaluate"), dict(operation="export"), dict(checkpoint="actor")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                w.load_bank(c | change, self.supervisor)
        validation = self.seal("b"*32, c, child, "validated-bank.json")
        self.assertEqual(w.load_bank(c | dict(bank_job=validation["id"]), self.supervisor), child)
        with patch.object(self.supervisor, "authorization_id", "macro2-research-mode-v1"), self.assertRaises(ValueError):
            w.load_bank(c, self.supervisor)
        with patch.dict(self.parent, state="failed"), self.assertRaises(ValueError):
            w.load_bank(c, self.supervisor)
        with patch.dict(self.parent["details"], hard_limit=True), self.assertRaises(w.importlib.import_module("scripts.stage1_campaign").HardViolation):
            w.load_bank(c, self.supervisor)
        # A self-consistent embedded parent is not permission to change its seal.
        forged_parent = deepcopy(self.bank)
        forged_parent["starts"][1]["preload"][0] = 1e-15
        forged = self.derive(parent=forged_parent)
        self.seal("c"*32, self.author_config, forged)
        with self.assertRaisesRegex(ValueError, "sealed original"):
            w.load_bank(c | dict(bank_job="c"*32), self.supervisor)
        (Path(self.parent["output"])/"bank.json").write_text("{}")
        with self.assertRaises(w.importlib.import_module("scripts.stage1_campaign").HardViolation):
            w.load_bank(c, self.supervisor)

    def test_preflight_and_perfect_GPU_evidence_never_open_training_gate(self):
        bank = self.derive()
        c = self.c | dict(phase=self.contact.PHASE)
        for operation in ("train", "evaluate"):
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                w._preflight(c | dict(operation=operation), bank, self.budget)
        tasks, spec, _ = w._preflight(c, bank, self.budget)
        trials = {}
        for arm in ("zero", "positive"):
            metrics = []
            for world in range(6):
                start = bank["starts"][world//2]
                metrics.append(dict(world=world, start_id=start["id"], task_id=spec["task_ids"][0],
                    seed=c["seed"], task=tasks[0], match_signature=dict(start_state_sha256="a"*64,
                        contact_task_sha256=w._digest(tasks[0]), **{k: spec[k] for k in
                            ("layout_geometry_id", "physical_signature_sha256", "model_xml_sha256")}),
                    source_preparation_valid=True, physical_valid=True, task_success=True,
                    both_epochs_support_valid=True, operational_abort=False, done=True, failure=0, task_window_s=1.))
            trials[arm] = dict(metrics=metrics, status=dict(complete=True, cooperative_headroom_stop=False))
        report = w._qualification(spec, bank, trials)
        self.assertTrue(report["diagnostic_success"])
        self.assertTrue(all(row["qualified"] for row in report["source_evidence"]))
        self.assertFalse(report["training_gate"] or report["physical_qualified"] or report["full_task_qualified"])
        self.assertEqual(report["physical_scope"], "contact_diagnostic_only")

    def test_factory_parent_first_fresh_child_XML_and_six_item_API(self):
        child, events = self.derive(), []
        original = self.api.layout.make_fixture
        def parent(bank, profile=None):
            events.append("parent")
            return original(bank, profile)
        def model(xml):
            self.assertEqual(events, ["parent"])
            events.append("child")
            self.assertEqual(xml, child["fixture_metadata"]["mjcf_xml"])
            return S(opt=S(impratio=10), xml=xml)
        parent_model = self.api.layout._backend().model
        backend = S(model=lambda xml: model(xml) if "impratio='10'" in xml else parent_model(xml),
            data=lambda m: S(model=m))
        with patch.object(self.api.layout, "make_fixture", side_effect=parent), \
                patch.object(self.api.layout, "_backend", return_value=backend), \
                patch.object(builtins, "__import__", side_effect=fixtures.guarded_import):
            bundle = self.contact.make_fixture(child)
        self.assertEqual(events, ["parent", "child"])
        self.assertEqual(len(bundle), 6)
        self.assertIs(bundle[1].model, bundle[0])
        self.assertEqual(bundle[5], child["fixture_metadata"])
        np.testing.assert_array_equal(bundle[4], self.bank["fixture_metadata"]["seed_qpos"])
        self.assertEqual(bundle[3].to_dict(), self.bank["physical_parameters"])
        bundle[5]["mjcf_xml"] = "not shared"
        self.contact.preflight(child)
        with patch.object(self.api.layout, "make_fixture", side_effect=ValueError("bad parent")), self.assertRaisesRegex(ValueError, "bad parent"):
            self.contact.make_fixture(child)
        with patch.object(self.api.layout, "_backend", return_value=S(model=lambda xml: S(opt=S(impratio=2.)), data=lambda m: None)), \
                self.assertRaisesRegex(ValueError, "default 1"):
            self.contact.make_fixture(child)

    def test_effective_options_fail_closed_for_native_and_Warp_derived_value(self):
        for value in (10, 100):
            bank = self.derive(value)
            native = S(opt=S(impratio=float(value)))
            gpu = S(opt=S(impratio=np.asarray(value, np.float32),
                _impl=S(impratio_invsqrt=np.asarray(1/math.sqrt(value), np.float32))))
            before = deepcopy(gpu)
            report = self.contact.effective_options(bank, native, gpu)
            self.assertEqual(report["native_impratio"], value)
            self.assertEqual(report["gpu_impratio"], value)
            self.assertTrue(report["gpu_options_verified"])
            np.testing.assert_array_equal(gpu.opt._impl.impratio_invsqrt, before.opt._impl.impratio_invsqrt)
            for key, bad in (("impratio", np.asarray(1.)), ("impratio", np.asarray([value, value])),
                    ("impratio_invsqrt", np.asarray(1.)), ("impratio_invsqrt", np.asarray(np.nan))):
                owner = gpu.opt if key == "impratio" else gpu.opt._impl
                with patch.object(owner, key, bad), self.assertRaises(ValueError):
                    self.contact.effective_options(bank, native, gpu)
            with patch.object(native.opt, "impratio", 1.), self.assertRaises(ValueError):
                self.contact.effective_options(bank, native, gpu)

    def test_GPU_constructor_selects_child_factory_before_base_conversion(self):
        # Execute the real constructor prefix against an inert base owner. No
        # JAX/MuJoCo import, conversion, device initialization or physics occurs.
        tree = ast.parse((w.ROOT/"src/boulder_v1/gpu_contact_task_env.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GpuContactTaskEnv")
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        stop = next(i for i, n in enumerate(init.body) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Attribute) and t.attr == "_base_observation_layout" for t in n.targets))
        init.body = init.body[:stop]
        cls.body = [init]
        child, calls = self.derive(100), []
        def fixture(bank, profile=None):
            calls.append("factory")
            self.assertEqual(bank, child)
            return S(opt=S(impratio=100., timestep=.002)), None, None, None, None, deepcopy(bank["fixture_metadata"])
        class Base:
            dt = .002
            def __init__(self, **kwargs):
                self.native, _, _, _, _, metadata = kwargs["factory"](profile=None)
                calls.append("conversion")
                xml = metadata["mjcf_xml"]
                ratio = float(ET.fromstring(xml).find("option").get("impratio", "1"))
                self.model = S(opt=S(impratio=np.asarray(ratio, np.float32),
                    _impl=S(impratio_invsqrt=np.asarray(1/math.sqrt(ratio), np.float32))))
                self.identity = dict(xml=xml)
                self.observation_size, self.holds = 500, range(8)
        namespace = dict(GpuClimbingEnv=Base, contact_task_layout=self.api.layout, contact_task_contact=self.contact,
            contact_task_brake=self.api.brake, contact_task_stance=self.api.stance,
            json=json, Path=Path, partial=partial, math=math)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<fenced-constructor>", "exec"), namespace)
        with patch.object(self.contact, "make_fixture", side_effect=fixture):
            env = namespace["GpuContactTaskEnv"](bank=child, tasks=[self.task()])
            self.assertEqual(calls, ["factory", "conversion"])
            self.assertEqual(env.identity["effective_options"]["gpu_impratio"], 100.)
            self.assertFalse(env.identity["training_gate"])
            with self.assertRaisesRegex(ValueError, "training"):
                namespace["GpuContactTaskEnv"](bank=child, tasks=[self.task()], train_only=True)

    def test_GPU_worker_passes_contact_factory_and_keeps_bank_unpromoted(self):
        child = self.derive()
        author = self.seal("a"*32, self.author_config, child)
        c = self.c | dict(bank_job=author["id"], phase=self.contact.PHASE)
        output = self.root/"gpu-output"
        output.mkdir()
        seen = []
        class Env(fixtures.FakeEnv):
            def __init__(env, *args, **kwargs):
                seen.append(kwargs["factory"])
                super().__init__(*args, **kwargs)
                env.identity["effective_options"] = dict(native_impratio=10., gpu_impratio=10., gpu_options_verified=True)
        backend = fixtures.backend()
        backend.Env, backend.contact_fixture = Env, Mock(side_effect=AssertionError("No physical construction"))
        with patch.object(w, "_device", return_value=backend), \
                patch.object(w, "_positive", side_effect=lambda b, e, s: lambda state:
                    np.tile(np.r_[np.ones(e.action_size), np.zeros(26-e.action_size)], (e.nworld, 1))):
            report = w._gpu(c, self.budget, output, self.supervisor)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0].func, backend.contact_fixture)
        self.assertEqual(seen[0].args, (child,))
        self.assertEqual(w._read(output/"validated-bank.json"), child)
        self.assertFalse(report["training_gate"])
        self.assertTrue(report["effective_options"][0]["gpu_options_verified"])

    def test_Native_selects_contact_factory_and_records_compiled_option(self):
        from tests import test_contact_task_native as native_fixtures
        harness = native_fixtures.NativeTests()
        for value in (10, 100):
            child = self.derive(value)
            selected = []
            def setup(backend):
                backend.model.opt.impratio = value
                backend.make_contact_fixture = Mock(wraps=backend.make_fixture)
                selected.append(backend.make_contact_fixture)
                backend.make_fixture = Mock(side_effect=AssertionError("Wrong Native factory"))
            config = harness.config(self.task(), phase=self.contact.PHASE)
            result = harness.execute(config=config, bank=child, fail_step=1, backend_setup=setup)
            selected[0].assert_called_once_with(child, profile=None)
            self.assertEqual(result.report["effective_options"]["native_impratio"], value)
            self.assertEqual(result.report["effective_options"]["model_xml_sha256"], child["model_xml_sha256"])
            self.assertTrue(result.report["diagnostic_only"])
            self.assertFalse(result.report["training_gate"])


if __name__ == "__main__":
    unittest.main()
