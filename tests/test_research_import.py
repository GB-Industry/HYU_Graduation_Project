"""CPU/tmp-only import proofs. No authorization, account, inference or old writes."""
import builtins
from collections import namedtuple
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch
import warnings
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import contact_task_worker as w
from scripts import research_import as imp
from scripts.stage1_campaign import HardViolation
from tests.test_contact_task_policy import numeric_checkpoint
from tests.test_contact_task_worker import guarded_import, sealed_receipts


class ResearchImportTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No accounts/old SQL")))
        self.enterContext(patch.object(w, "_device", side_effect=AssertionError("No device/inference")))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.serial = 0
        directory = self.root / "new"
        directory.mkdir()
        self.jobs = {}
        self.supervisor = S(directory=directory, authorization_id=imp.AUTH_ID, worker_module=imp.WORKER,
            _authorization_sha256="a" * 64,
            rules=dict(schema="research_local_v2", authorization_id=imp.AUTH_ID, worker_module=imp.WORKER,
                approval=dict(approved=True), source_spec={}, old_account_sha256={}),
            integrity=Mock(), get=Mock(side_effect=self.get), status=lambda: dict(jobs=list(self.jobs.values()), halt_reason=None))
        self.backend = dict(schema="contact_task_backend_versions_v1", installed_versions=imp.policy.VERSIONS,
            requirements_sha256={n: w._sha(ROOT / n) for n in w.REQUIREMENTS})
        self.enterContext(patch.object(w, "_backend_contract", return_value=self.backend))
        self.source_bytes = {"scripts/contact_task_worker.py": b"raise AssertionError('archived source must never execute')\n",
            "src/boulder_v1/gpu_learning.py": b"# inspected fixed numeric ABI\n", "requirements-gpu.lock": b"# fixed locks\n"}
        self.physical = {n: hashlib.sha256(v).hexdigest() for n, v in self.source_bytes.items()}
        self.enterContext(patch.object(w, "_physical_sources", return_value=self.physical))
        self.enterContext(patch.object(imp, "REVIEWED_OWNER_SOURCES",
            {"scripts/contact_task_worker.py": frozenset((self.physical["scripts/contact_task_worker.py"],))}))

    def get(self, identity):
        if identity not in self.jobs:
            raise ValueError("Unknown same-account producer")
        return self.jobs[identity]

    def fixture(self, key="prepare169", *, mutate=None, metadata=None, archive_attack=None):
        self.serial += 1
        identity, name, state = imp.APPROVED[key]
        root = self.root / "old" / str(self.serial) / identity
        root.mkdir(parents=True)
        manifest = numeric_checkpoint(root / name, mutate=mutate)
        manifest["curriculum"].update(jobs=[identity], qualification_history=[dict(bank_job="old-only")],
            trained_geometry_ids=["old-exposed-geometry"])
        if metadata:
            metadata(manifest)
        (root / name / "manifest.json").write_text(json.dumps(manifest))
        source_bytes = dict(self.source_bytes)
        source_bytes.update({f"archive/file_{i:04d}.py": b"# inert\n" for i in range(imp.SOURCES[key] - len(source_bytes))})
        sources = {n: hashlib.sha256(v).hexdigest() for n, v in source_bytes.items()}
        with warnings.catch_warnings(), zipfile.ZipFile(root / "source.zip", "x") as archive:
            warnings.simplefilter("ignore", UserWarning)
            for n, value in source_bytes.items():
                member = zipfile.ZipInfo(n)
                member.external_attr = (stat.S_IFREG | 0o600) << 16
                if archive_attack == "symlink" and n == "scripts/contact_task_worker.py":
                    member.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(member, value if archive_attack != "hash" or n != "requirements-gpu.lock" else b"changed")
            if archive_attack == "duplicate":
                archive.writestr("requirements-gpu.lock", b"# fixed locks\n")
            if archive_attack == "traversal":
                archive.writestr("../escape.py", b"# inert\n")
        config = dict(operation="train", mode="gpu_train", controller="task_space")
        request = dict(id=identity, output=str(root), config=config, sources=sources, authorization_sha256="b" * 64,
            fingerprint=hashlib.sha256(json.dumps(dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest())
        w._write(root / "request.json", request)
        w._write(root / "sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=sources, sha256=w._sha(root / "source.zip")))
        files = {n: w._sha(root / n) for n in ("request.json", "source.zip", "sourcezip.json", name + "/manifest.json", name + "/state.npz")}
        terminal = request | dict(state=state, charged_runtime_s=2451., details=dict(files=files,
            failure_category="hard_stop" if state == "failed" else None))
        w._write(root / "supervisor.json", terminal)
        spec = dict(source_root=str(root), job=identity, checkpoint=name, state=state, sources=sources,
            files=files | {"supervisor.json": w._sha(root / "supervisor.json")})
        self.supervisor.rules["source_spec"][key] = spec
        self.supervisor.rules["old_account_sha256"].update({str(root / n): sha for n, sha in spec["files"].items()})
        new_id = f"{self.serial:032x}"
        output = self.supervisor.directory / new_id
        output.mkdir()
        c = dict(operation="import_checkpoint", mode="pose_opt", import_key=key, updates=0, decisions=0,
            quota_contract="task_driven_support_quota_v1", quota_version=1)
        job = dict(id=new_id, output=str(output), config=c, quota=deepcopy(imp.ZERO), state="running",
            authorization_sha256="a" * 64, details=dict(files={}))
        self.jobs[new_id] = job
        budget = S(job=job, actual=deepcopy(imp.ZERO), check=Mock(), supervisor=self.supervisor)
        return S(c=c, root=root, name=name, manifest=manifest, spec=spec, terminal=terminal,
            output=output, job=job, budget=budget, key=key)

    def seal(self, f, report=None):
        if report is None:
            report = w.run(f.c, f.budget, f.output, self.supervisor)
        f.job["details"]["files"] = {str(p.relative_to(f.output)): w._sha(p) for p in f.output.rglob("*") if p.is_file()}
        sealed_receipts(f.job)
        (f.output / "result.json").write_text(json.dumps(report | dict(schema="stage1_result_v1")))
        f.job["details"]["files"]["result.json"] = w._sha(f.output / "result.json")
        f.job["state"] = "succeeded"
        return dict(checkpoint_job=f.job["id"], checkpoint=f.name, controller="task_space", operation="evaluate")

    def evaluation(self, f, *, complete=True):
        identity = "3" * 32
        output = self.supervisor.directory / identity
        output.mkdir(exist_ok=True)
        c = dict(operation="evaluate", mode="gpu_eval", phase="anchor", checkpoint_job=f.job["id"], checkpoint=f.name)
        report = dict(schema="contact_task_evaluation_v1", complete=complete, catalog_complete=complete,
            contracts=f.manifest["contracts"], stats_adaptation=False, optimizer_updates=0,
            frozen_checkpoint=dict(job=f.job["id"], artifact=f.name, sha256=f.manifest["state_sha256"]),
            catalog_trials=dict(ppo=dict(metrics=[dict(task_success=False)])))
        w._write(output / "evaluation.json", report)
        job = dict(id=identity, output=str(output), config=c, state="succeeded",
            details=dict(files={"evaluation.json": w._sha(output / "evaluation.json")}))
        self.jobs[identity] = sealed_receipts(job)
        return job

    def test_exact_byte_copy_original_failed_state_zero_cost_and_sealed_resolution(self):
        f = self.fixture()
        before = {n: (f.root / n).read_bytes() for n in f.spec["files"]}
        receipt = w.run(f.c, f.budget, f.output, self.supervisor)
        self.assertEqual(receipt["status"], "CHECKPOINT_IMPORTED")
        self.assertEqual(receipt["checkpoint"], f.name)
        self.assertEqual(receipt["actual_resources"], imp.ZERO)
        self.assertEqual(f.budget.actual, imp.ZERO)
        self.assertFalse((f.output / "result.json").exists())
        for n in ("manifest.json", "state.npz"):
            self.assertEqual((f.output / f.name / n).read_bytes(), before[f.name + "/" + n])
        provenance = w._read(f.output / "provenance.json")
        self.assertEqual(provenance["old_producer_state"], "failed")
        self.assertFalse(provenance["old_producer_promoted"])
        self.assertFalse(provenance["inherited_qualification"])
        self.assertEqual(w._checkpoint(self.seal(f, receipt), self.supervisor), (f.output / f.name, f.manifest))
        self.assertEqual({n: (f.root / n).read_bytes() for n in before}, before)
        self.supervisor.integrity.assert_called_with(f.job)

    def test_foreign_identity_module_schema_approval_and_v1_gates(self):
        f = self.fixture()
        for attr, value in (("authorization_id", "macro2-research-mode-v1"), ("authorization_id", "foreign"),
                ("worker_module", "scripts.other")):
            with self.subTest(attr=attr, value=value), patch.object(self.supervisor, attr, value), self.assertRaises(ValueError):
                imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        for change in (dict(schema="research_local_v1"), dict(authorization_id="foreign"), dict(approval=dict(approved=False))):
            with self.subTest(change=change), patch.dict(self.supervisor.rules, change), self.assertRaises(ValueError):
                imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        self.assertTrue(w._research_authority(self.supervisor))
        with patch.object(self.supervisor, "authorization_id", "macro2-research-mode-v1"), \
                patch.dict(self.supervisor.rules, schema="research_local_v1"):
            self.assertTrue(w._research_authority(self.supervisor))
        with patch.dict(self.supervisor.rules, schema="research_local_v1"):
            self.assertFalse(w._research_authority(self.supervisor))

    def test_authorization_bounds_old_pins_current_job_and_zero_resource_request(self):
        f = self.fixture()
        for changes in (dict(import_key="arbitrary"), dict(import_key="../prepare169"), dict(updates=1), dict(decisions=1),
                dict(source_root=str(f.root)), dict(mode="gpu_train")):
            with self.subTest(changes=changes), patch.dict(f.c, changes), self.assertRaises(ValueError):
                imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        for change in (dict(job="foreign"), dict(checkpoint="../checkpoint"), dict(state="succeeded")):
            with self.subTest(change=change), patch.dict(f.spec, change), self.assertRaises(ValueError):
                imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        with patch.object(self.supervisor, "_authorization_sha256", "c" * 64), self.assertRaises(ValueError):
            imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        with patch.dict(self.supervisor.rules, old_account_sha256={}), self.assertRaises(ValueError):
            imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        with patch.dict(f.job, state="succeeded"), self.assertRaises(ValueError):
            imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        with patch.dict(f.budget.actual, optimizer_updates=1), self.assertRaises(ValueError):
            imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        self.assertFalse((f.output / f.name).exists())

    def test_old_hash_tampering_never_rewrites_or_promotes(self):
        f = self.fixture()
        (f.root / f.name / "state.npz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash/size"):
            imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        self.assertEqual(w._read(f.root / "supervisor.json")["state"], "failed")
        self.assertFalse((f.output / f.name).exists())

    def test_archive_duplicate_traversal_symlink_and_member_hash_rejected(self):
        for attack in ("duplicate", "traversal", "symlink", "hash"):
            with self.subTest(attack=attack):
                f = self.fixture(archive_attack=attack)
                with self.assertRaisesRegex(ValueError, "inventory|Unsafe|member hash"):
                    imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)

    def test_numeric_full_inventory_finite_dtype_shape_bc_and_stats_are_strict(self):
        mutations = [lambda a: a.pop("leaf_0010"), lambda a: a.update(leaf_0005=np.zeros((718, 128), np.float32)),
            lambda a: a.update(leaf_0030=np.zeros(636, np.float64)),
            lambda a: a.update(leaf_0012=np.full((1,), np.nan, np.float32)),
            lambda a: a.update(leaf_0031=np.full(636, -1., np.float32))]
        mutations += [lambda a, i=i: a.update({f"leaf_{i:04d}": np.asarray(1, np.int32)}) for i in (38, 39, 40)]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                f = self.fixture(mutate=mutate)
                with self.assertRaises(ValueError):
                    imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        changes = [lambda m: m["config"].update(initial_std=.2),
            lambda m: m["contracts"]["observation"].update(size=718),
            lambda m: m["contracts"]["environment"]["controller"].update(gain_scale=2.),
            lambda m: m["contracts"]["environment"]["reward_spec"].update(id="contact_task_reward_v1")]
        for metadata in changes:
            with self.subTest(metadata=metadata):
                f = self.fixture(metadata=metadata)
                with self.assertRaises(ValueError):
                    imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)

    def test_nonowner_source_mismatch_fails_and_only_reviewed_owner_epoch_is_allowed(self):
        f = self.fixture()
        with patch.dict(self.physical, {"src/boulder_v1/gpu_learning.py": "f" * 64}), self.assertRaisesRegex(ValueError, "nonowner"):
            imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        with patch.dict(self.physical, {"scripts/contact_task_worker.py": "e" * 64}):
            receipt = imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
            self.assertTrue(receipt["complete"])
            with patch.object(imp, "REVIEWED_OWNER_SOURCES", {}), self.assertRaisesRegex(ValueError, "unreviewed"):
                imp._source_spec(self.supervisor, f.key)

    def test_symlink_and_hardlink_source_or_destination_cannot_alias(self):
        f = self.fixture()
        state = f.root / f.name / "state.npz"
        alias = f.root / "alias.npz"
        alias.hardlink_to(state)
        with self.assertRaises(HardViolation):
            imp.import_checkpoint(f.c, f.budget, f.output, self.supervisor)
        alias.unlink()
        alias.symlink_to(f.output, target_is_directory=True)
        with self.assertRaises(ValueError):
            imp.import_checkpoint(f.c, f.budget, alias, self.supervisor)

    def test_old_failed_producer_and_unsealed_or_hard_stopped_new_producer_stay_forbidden(self):
        f = self.fixture()
        old = S(directory=f.root.parent, get=lambda _: f.terminal)
        with self.assertRaises(ValueError):
            w._producer(old, f.terminal["id"], ("gpu_train",))
        c = dict(checkpoint_job=f.job["id"], checkpoint=f.name, controller="task_space", operation="evaluate")
        with self.assertRaises(ValueError):
            w._checkpoint(c, self.supervisor)
        c = self.seal(f)
        for change in (dict(state="failed"), dict(details=f.job["details"] | dict(hard_stop=True)),
                dict(details=f.job["details"] | dict(failure_category="hard_stop")), dict(authorization_sha256="c" * 64)):
            with self.subTest(change=change), patch.dict(f.job, change), self.assertRaises((ValueError, HardViolation)):
                w._checkpoint(c, self.supervisor)
        with patch.object(self.supervisor, "authorization_id", "macro2-research-mode-v1"), self.assertRaises(ValueError):
            w._checkpoint(c, self.supervisor)

    def test_resealed_provenance_tamper_and_cpu_backend_contract_do_not_weaken_restore(self):
        f = self.fixture()
        c = self.seal(f)
        with patch.object(w, "_backend_contract", return_value=dict(cpu_metadata=True)):
            self.assertEqual(w._checkpoint(c, self.supervisor)[1], f.manifest)
        wrong = deepcopy(f.manifest["contracts"])
        wrong["environment"]["backend_contract"] = dict(cpu_metadata=True)
        with self.assertRaisesRegex(ValueError, "exact current"):
            imp.imported_checkpoint(c, self.supervisor, wrong)
        p = w._read(f.output / "provenance.json") | dict(old_producer_promoted=True)
        (f.output / "provenance.json").write_text(json.dumps(p))
        f.job["details"]["files"]["provenance.json"] = w._sha(f.output / "provenance.json")
        with self.assertRaisesRegex(ValueError, "provenance"):
            w._checkpoint(c, self.supervisor)

    def test_continuation_requires_full_evaluation_then_resets_only_executable_history(self):
        f = self.fixture()
        c = self.seal(f) | dict(operation="train")
        with self.assertRaisesRegex(ValueError, "evaluation first"):
            w._checkpoint(c, self.supervisor)
        evaluation = self.evaluation(f, complete=False)
        with self.assertRaisesRegex(ValueError, "evaluation first"):
            w._checkpoint(c, self.supervisor)
        report = w._read(Path(evaluation["output"]) / "evaluation.json") | dict(complete=True, catalog_complete=True)
        (Path(evaluation["output"]) / "evaluation.json").write_text(json.dumps(report))
        evaluation["details"]["files"]["evaluation.json"] = w._sha(Path(evaluation["output"]) / "evaluation.json")
        checkpoint = w._checkpoint(c, self.supervisor)
        cfg = S(**w._ppo_profile(9))
        learner = namedtuple("Learner", "weights rng stats rollouts bc_attempts bc_accepted bc_samples")(
            object(), object(), object(), 169, 0, 0, 0)
        g = S(PPOConfig=lambda **kw: S(**kw), load_checkpoint=Mock(return_value=(learner, cfg, deepcopy(f.manifest))))
        restored, restored_cfg, history = w._load_learner(S(g=g), c, f.manifest["contracts"], checkpoint, supervisor=self.supervisor)
        self.assertIs(restored, learner)
        self.assertIs(restored_cfg, cfg)
        self.assertEqual(history["jobs"], [])
        self.assertEqual(history["qualification_history"], [])
        self.assertEqual(history["trained_geometry_ids"], ["old-exposed-geometry"])
        self.assertEqual(history["data_initializer"]["original_manifest"], f.manifest)
        self.assertEqual(f.manifest["curriculum"]["jobs"], [f.terminal["id"]])
        self.assertEqual(w._read(f.output / f.name / "manifest.json"), f.manifest)
        g.load_checkpoint.assert_called_once_with(checkpoint[0], expected_contracts=f.manifest["contracts"])

    def test_prior41_actual_frozen_comparator_and_separate_pose_packet_preserve_admission(self):
        f = self.fixture("prior41")
        c = self.seal(f) | dict(prior_job=f.job["id"], prior_checkpoint=f.name)
        bank = dict(physical_parameters=f.manifest["contracts"]["environment"]["physical_profile"], layout=dict(partition="train"))
        spec = dict(physical_signature_sha256="c" * 64, layout_geometry_id="new-geometry")
        with patch.object(w, "_admission", return_value={}) as admission:
            prior = w._prior_checkpoint(c, self.supervisor, bank, spec)
            self.assertEqual(prior["comparison"]["status"], "AVAILABLE")
            self.assertIsNone(prior["packet_ref"])
            self.assertEqual(prior["checkpoint"][1], f.manifest)
            self.assertIn("import_provenance_sha256", prior["comparison"])
            admission.assert_called_once_with(c, bank, self.supervisor, spec)
        with patch.object(w, "_admission", side_effect=ValueError("fresh qualification missing")), self.assertRaises(ValueError):
            w._prior_checkpoint(c, self.supervisor, bank, spec)
        with patch.object(w, "_admission", return_value={}), self.assertRaisesRegex(ValueError, "exposed"):
            w._prior_checkpoint(c, self.supervisor, bank | dict(layout=dict(partition="validation")),
                spec | dict(layout_geometry_id="old-exposed-geometry"))
        output = self.supervisor.directory / ("4" * 32)
        output.mkdir()
        export = c | dict(operation="export", mode="pose_opt")
        budget = S(job=dict(id=output.name), check=Mock())
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_spec", return_value=([], spec)), \
                patch.object(w, "_admission", return_value={}):
            result = w.export_prior(export, budget, output, self.supervisor)
        self.assertEqual(result["status"], "FROZEN_PRIOR_EXPORTED")
        packet = w._read(output / "frozen-prior.json")
        self.assertEqual(packet["source_checkpoint"]["job"], f.job["id"])
        self.assertEqual((output / "frozen-prior.npz").read_bytes(), (f.root / f.name / "state.npz").read_bytes())
        self.assertFalse(packet["stats_adaptation"])
        packet_job = dict(id=output.name, output=str(output), config=export, state="succeeded",
            details=dict(files={n: w._sha(output / n) for n in ("frozen-prior.json", "frozen-prior.npz")}))
        self.jobs[packet_job["id"]] = sealed_receipts(packet_job)
        with patch.object(w, "_admission", return_value={}):
            separate = w._prior_checkpoint(c | dict(prior_job=packet_job["id"]), self.supervisor, bank, spec)
        self.assertEqual(separate["packet_ref"]["job"], packet_job["id"])
        self.assertEqual(separate["comparison"]["source_checkpoint"]["job"], f.job["id"])
        with self.assertRaisesRegex(ValueError, "frozen comparator"):
            imp.imported_checkpoint(c, self.supervisor, purpose="train")


if __name__ == "__main__":
    unittest.main()
