"""Synthetic sealed proof lineages in /tmp; no jobs, engines or accounts."""
import ast
from copy import deepcopy
from functools import partial
import math
from pathlib import Path
from unittest.mock import patch
import unittest

from scripts import contact_task_adoption as adoption, contact_task_worker as w, research_import as imp
from tests import test_contact_task_contact as diagnostic, test_contact_task_worker as fixtures


class AdoptionTests(unittest.TestCase):
    task = fixtures.WorkerTests.task
    normalizer = diagnostic.ContactDerivativeTests.normalizer
    derive = diagnostic.ContactDerivativeTests.derive

    def seal(self, identity, config, bank, name="bank.json"):
        output = self.root/identity
        output.mkdir()
        w._write(output/name, bank)
        names = [name]
        if name in ("bank.json", "validated-bank.json"):
            with (output/"model.xml").open("x") as stream:
                stream.write(bank["fixture_metadata"]["mjcf_xml"])
            names.append("model.xml")
        if config["mode"] == "gpu_validate":
            with (output/"traces.npz").open("xb") as stream:
                stream.write(b"inert trace seal")
            names.append("traces.npz")
        job = dict(id=identity, state="succeeded", output=str(output), config=config,
            authorization_sha256=self.supervisor._authorization_sha256, sources=w._physical_sources(),
            details=dict(files={n: w._sha(output/n) for n in names}))
        fixtures.sealed_receipts(job)
        self.jobs[identity] = job
        return job

    def setUp(self):
        fixtures.WorkerTests.setUp(self)
        self.contact = self.api.contact
        self.supervisor.authorization_id = imp.AUTH_ID
        self.supervisor._authorization_sha256 = "a"*64
        self.supervisor.rules = dict(schema="research_local_v2", authorization_id=imp.AUTH_ID,
            worker_module=imp.WORKER, approval=dict(approved=True))
        self.supervisor.validate_config = self.normalizer().validate_config
        self.parent = self.seal(self.contact.PARENT_JOB,
            dict(operation="author", mode="pose_opt", phase="anchor", layout_id="movement_anchor"), self.bank)
        self.diagnostic = self.derive(100)
        ac = self.supervisor.validate_config(dict(operation="author", mode="pose_opt", phase=self.contact.PHASE,
            controller="task_space_stance", contact_impratio=100, bank_job=self.parent["id"], updates=0, decisions=0))
        self.author = self.seal(self.contact.DIAGNOSTIC_AUTHOR, ac, self.diagnostic)
        tasks = [self.task(op) | dict(context=dict(completion_mode="event")) for op in ("unload", "release")]
        gc = self.supervisor.validate_config(self.c | dict(controller="task_space_stance", task_list=tasks*3,
            phase=self.contact.PHASE, bank_job=self.author["id"]))
        self.spec = w._spec(gc, self.diagnostic)[1]
        self.trials = {}
        for arm in ("zero", "positive"):
            rows = []
            for batch, task in enumerate(tasks):
                task_id = self.api.task.bind_task(task, self.bank["fixture_metadata"]["scene"])["task_id"]
                for world in range(6):
                    rows.append(dict(world=world, batch=batch, start_id=self.bank["starts"][world//2]["id"],
                        task_id=task_id, seed=gc["seed"], task=task,
                        match_signature=dict(start_state_sha256="b"*64, contact_task_sha256=w._digest(task),
                            **{k: self.spec[k] for k in ("layout_geometry_id", "physical_signature_sha256", "model_xml_sha256")}),
                        source_preparation_valid=True, physical_valid=True, task_success=arm == "positive",
                        source_separated=arm == "positive" and task["operation"] == "release",
                        both_epochs_support_valid=True, applied_target_reference_feasible=True,
                        endpoint_target_reference_feasible=True, operational_abort=False, done=True, failure=0, task_window_s=.5))
            self.trials[arm] = dict(metrics=rows, status=dict(complete=True, cooperative_headroom_stop=False),
                batch_statuses=[dict(complete=True, cooperative_headroom_stop=False)]*2)
        self.report = w._qualification(self.spec, self.diagnostic, self.trials)
        self.options = dict(native_impratio=100., gpu_impratio=100., gpu_options_verified=True,
            model_xml_sha256=self.diagnostic["model_xml_sha256"])
        self.report["effective_options"] = [self.options]*2
        gpu = self.seal(self.contact.DIAGNOSTIC_GPU, gc, self.diagnostic, "validated-bank.json")
        w._write(Path(gpu["output"])/"qualification.json", self.report)
        gpu["details"]["files"]["qualification.json"] = w._sha(Path(gpu["output"])/"qualification.json")
        self.gpu = gpu
        for identity, task, index, horizon in zip(self.contact.NATIVE_PROOFS, tasks, (2, 0), (12., 20.)):
            nc = self.supervisor.validate_config(gc | dict(operation="native", mode="native_qual", nworld=1,
                task_list=[task], candidate=index, horizon_s=horizon))
            nr = dict(complete=True, physical_valid=True, task_success=True, success=True, status="TASK_SUCCESS",
                task=task, task_id=self.api.task.bind_task(task, self.bank["fixture_metadata"]["scene"])["task_id"],
                start_id=self.bank["starts"][index]["id"], cold_qpos=self.bank["starts"][index]["qpos"],
                model_sha256=self.diagnostic["model_xml_sha256"], profile_sha256=self.bank["fixture_metadata"]["profile_sha256"],
                physical_signature_sha256=w._physical_signature(self.diagnostic), learned_inference=False,
                effective_options=dict(native_impratio=100., model_xml_sha256=self.diagnostic["model_xml_sha256"]),
                policy_inference_calls=0, horizon_s=horizon, actual_task_duration_s=1., task_intervals=500,
                source_preparation_intervals=1250, native_intervals=1750, integrated_intervals=1750,
                source_preparation=dict(task_qualified=True), evidence=dict(valid=True, stable=True, ready=True,
                    task_qualified=True, applied_target_reference_feasible=True, endpoint_target_reference_feasible=True,
                    task_window_s=.5, released_now=True, selected_load_N=0.))
            self.seal(identity, nc, nr, "qualification.json")
        self.request = dict(operation="adopt_contact", mode="pose_opt", phase=self.contact.PHYSICAL_PHASE,
            controller="task_space_stance", bank_job=self.author["id"], trace_job=gpu["id"],
            contact_impratio=100, updates=0, decisions=0)

    def reseal(self, job, name, value):
        path = Path(job["output"])/name
        path.write_text(w.json.dumps(value))
        job["details"]["files"][name] = w._sha(path)

    def test_explicit_normalizer_zero_work_and_no_flag_promotion(self):
        c = self.supervisor.validate_config(self.request)
        self.assertEqual(self.supervisor.validate_config(c), c)
        self.assertEqual(self.normalizer().quota(c), imp.ZERO)
        for change in (dict(phase="anchor"), dict(contact_impratio=10), dict(contact_impratio=True), dict(updates=1),
                dict(decisions=1), dict(nworld=6), dict(bank_job="a"*32), dict(trace_job="b"*32),
                dict(controller="task_space_brake"), dict(task_list=[self.task()]), dict(checkpoint="foreign")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.supervisor.validate_config(self.request | change)
        forged = deepcopy(self.diagnostic)
        forged["contact_variant"].update(diagnostic_only=False, phase=self.contact.PHYSICAL_PHASE)
        with self.assertRaises(ValueError):
            self.contact.preflight(forged)

    def test_actual_zero_work_author_exact_XML_sources_and_sealed_rederivation(self):
        c = self.supervisor.validate_config(self.request)
        output = self.root/"current"
        output.mkdir()
        job = dict(id="current", state="running", config=c, output=str(output), quota=dict(imp.ZERO),
            authorization_sha256=self.supervisor._authorization_sha256)
        self.jobs["current"] = job
        self.budget.job, self.budget.actual = job, dict(imp.ZERO)
        result = w.run(c, self.budget, output, self.supervisor)
        self.assertEqual(result["status"], "CONTACT_ADOPTED")
        self.assertFalse(result["training_gate"])
        bank = w._read(output/"bank.json")
        self.assertEqual(bank["fixture_metadata"], self.diagnostic["fixture_metadata"])
        self.assertEqual(bank["starts"], self.diagnostic["starts"])
        self.assertEqual(bank["contact_adoption"]["references"]["gpu"]["job"], self.gpu["id"])
        sealed = self.seal("a"*32, c, bank)
        request = self.c | dict(bank_job=sealed["id"], phase=self.contact.PHYSICAL_PHASE)
        self.assertEqual(w.load_bank(request, self.supervisor), bank)
        for change in (dict(phase="anchor"), dict(phase=self.contact.PHASE)):
            with self.assertRaises(ValueError):
                w.load_bank(request | change, self.supervisor)
        forged = deepcopy(bank)
        forged["starts"][0]["preload"][0] += 1e-15
        self.reseal(sealed, "bank.json", forged)
        with self.assertRaises(ValueError):
            w.load_bank(request, self.supervisor)

    def test_proofs_cannot_be_filtered_foreign_failed_or_resealed_to_release_without_separation(self):
        bank, refs = adoption.evidence(self.supervisor)
        self.assertEqual(bank, self.diagnostic)
        self.assertEqual(len(refs["native"]), 2)
        for change in (dict(authorization_sha256="f"*64), dict(state="failed"),
                dict(details=self.gpu["details"] | dict(failure_category="hard_stop"))):
            with patch.dict(self.gpu, change), self.assertRaises(ValueError):
                adoption.evidence(self.supervisor)
        for mutate in (lambda r: r["trials"]["positive"]["metrics"].pop(),
                lambda r: r["trials"]["positive"]["metrics"][-1].update(source_separated=False),
                lambda r: r["binding"].update(model_xml_sha256="f"*64)):
            report = deepcopy(self.report)
            mutate(report)
            self.reseal(self.gpu, "qualification.json", report)
            with self.assertRaises(ValueError):
                adoption.evidence(self.supervisor)
        self.reseal(self.gpu, "qualification.json", self.report)

    def test_historical_proof_without_exact_reviewed_reward_helper_remains_data_only(self):
        helper = "src/boulder_v1/contact_task_reward.py"
        current = w._physical_sources()
        historical = {n: sha for n, sha in current.items() if n != helper}
        old = AdoptionTests()
        self.addCleanup(old.doCleanups)
        with patch.object(w, "_physical_sources", return_value=historical):
            old.setUp()
        before = deepcopy(old.gpu)
        bank, refs = adoption.evidence(old.supervisor)
        self.assertEqual(bank, old.diagnostic)
        self.assertEqual(refs["gpu"]["job"], old.gpu["id"])
        self.assertEqual(old.gpu, before)
        with patch.object(w, "_physical_sources", return_value=current | {helper: "f"*64}):
            with self.assertRaisesRegex(ValueError, "nonreviewed"):
                adoption.evidence(old.supervisor)

    def test_adopted_preflight_keeps_standard_fresh_admission_and_numeric_binding(self):
        diagnostic_bank, refs = adoption.evidence(self.supervisor)
        bank = self.contact.adopt_bank(diagnostic_bank, refs)
        c = self.c | dict(controller="task_space_stance", phase=self.contact.PHYSICAL_PHASE)
        tasks, spec, _ = w._preflight(c, bank, self.budget, research=True)
        self.assertNotEqual(spec["physical_signature_sha256"], self.spec["physical_signature_sha256"])
        train = c | dict(operation="train", updates=1, policy_lr=.0002)
        w._preflight(train, bank, self.budget, research=True)
        with self.assertRaises(ValueError):
            w._preflight(train | dict(phase="anchor"), bank, self.budget, research=True)
        with self.assertRaisesRegex(ValueError, "Native AND GPU"):
            w._native_admission(train, bank, spec, self.supervisor, self.budget)
        env = fixtures.FakeEnv(6, bank, tasks, controller="task_space_stance")
        env.contracts["controller"] = self.api.stance.controller_contract(env.contracts["controller"])
        with self.assertRaisesRegex(ValueError, "contact numerics"):
            w.binding(env)
        env.contracts["contact_numerics"] = self.contact.contact_numerics()
        self.assertEqual(w.binding(env)["environment"]["contact_numerics"], self.contact.contact_numerics())
        model = fixtures.S(opt=fixtures.S(impratio=100., cone=0, noslip_iterations=0))
        self.contact.effective_options(bank, model)
        with patch.object(model.opt, "cone", 1), self.assertRaises(ValueError):
            self.contact.effective_options(bank, model)

    def test_only_fresh_full_source_qualification_opens_GPU_gate_and_Native_still_required(self):
        diagnostic_bank, refs = adoption.evidence(self.supervisor)
        bank = self.contact.adopt_bank(diagnostic_bank, refs)
        author = self.seal("a"*32, self.supervisor.validate_config(self.request), bank)
        c = self.gpu["config"] | dict(phase=self.contact.PHYSICAL_PHASE, bank_job=author["id"])
        spec = w._spec(c, bank)[1]
        trials = deepcopy(self.trials)
        for trial in trials.values():
            for row in trial["metrics"]:
                row["match_signature"]["physical_signature_sha256"] = spec["physical_signature_sha256"]
        report = w._qualification(spec, bank, trials)
        self.assertTrue(report["training_gate"])
        self.assertNotIn("diagnostic_only", report)
        options = self.options | dict(contact_numerics=self.contact.contact_numerics())
        report["effective_options"] = [options]*2
        accepted = dict(bank, task_qualification=report, training_gate=True,
            physical_signature_sha256=spec["physical_signature_sha256"])
        job = self.seal("b"*32, c, accepted, "validated-bank.json")
        w._write(Path(job["output"])/"qualification.json", report)
        job["details"]["files"]["qualification.json"] = w._sha(Path(job["output"])/"qualification.json")
        request = c | dict(operation="train", bank_job=job["id"])
        self.assertEqual(w.load_bank(request, self.supervisor, validated=True), accepted)
        self.assertEqual(w._admission(request, accepted, self.supervisor, spec), report)
        with self.assertRaisesRegex(ValueError, "Native AND GPU"):
            w._native_admission(request, accepted, spec, self.supervisor, self.budget)
        for mutation in ("missing", "duplicate", "incomplete"):
            forged = deepcopy(trials)
            if mutation == "missing":
                forged["positive"]["metrics"].pop()
            elif mutation == "duplicate":
                forged["positive"]["metrics"][-1]["world"] = 4
            else:
                forged["positive"]["batch_statuses"] = []
            with self.subTest(mutation=mutation):
                self.assertFalse(w._qualification(spec, bank, forged)["training_gate"])

    def test_GPU_constructor_adopted_training_uses_exact_XML_even_with_custom_factory(self):
        bank, refs = adoption.evidence(self.supervisor)
        bank = self.contact.adopt_bank(bank, refs)
        tree = ast.parse((w.ROOT/"src/boulder_v1/gpu_contact_task_env.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GpuContactTaskEnv")
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        stop = next(i for i, n in enumerate(init.body) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Attribute) and t.attr == "_base_observation_layout" for t in n.targets))
        init.body, cls.body = init.body[:stop], [init]
        def fixture(document, profile=None):
            self.assertEqual(document, bank)
            return fixtures.S(opt=fixtures.S(impratio=100., timestep=.002, cone=0, noslip_iterations=0)), \
                None, None, None, None, deepcopy(bank["fixture_metadata"])
        class Base:
            dt = .002
            def __init__(self, **kwargs):
                self.native, _, _, _, _, metadata = kwargs["factory"](profile=None)
                self.identity = dict(xml=metadata["mjcf_xml"])
                self.model = fixtures.S(opt=fixtures.S(impratio=fixtures.np.asarray(100., fixtures.np.float32),
                    _impl=fixtures.S(impratio_invsqrt=fixtures.np.asarray(.1, fixtures.np.float32))))
                self.observation_size, self.holds = 500, range(8)
        namespace = dict(GpuClimbingEnv=Base, contact_task_layout=self.api.layout, contact_task_contact=self.contact,
            contact_task_brake=self.api.brake, contact_task_stance=self.api.stance, contact_task_reward=self.api.reward,
            json=w.json, Path=Path, partial=partial, math=math)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<fenced-adopted-constructor>", "exec"), namespace)
        with patch.object(self.contact, "make_fixture", side_effect=fixture):
            env = namespace["GpuContactTaskEnv"](bank=bank, tasks=[self.task()], train_only=True,
                controller="task_space_stance", factory=lambda **kw: self.fail("Custom factory cannot override adopted XML"))
        self.assertFalse(env.identity["diagnostic_only"])
        self.assertFalse(env.identity["training_gate"])
        self.assertEqual(env.reward_scale, .01)
        self.assertEqual(env.identity["effective_options"]["contact_numerics"], self.contact.contact_numerics())


if __name__ == "__main__":
    unittest.main()
