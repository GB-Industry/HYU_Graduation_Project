"""Pure/fake V3 science tests. No accounts, old SQL, devices or learner init."""
import builtins
from collections import namedtuple
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

from scripts import contact_task_worker as w
from scripts import contact_task_target_policy as target
from scripts import research_v3_campaign as v3
from scripts import track_a_science as science
from scripts import run_track_a as driver
from tests import test_contact_task_worker as fixtures


class Array(np.ndarray):
    """Only the immutable indexed-set surface needed by the fake PRNG owner."""
    @property
    def at(self):
        owner = self
        class Index:
            def __getitem__(self, index):
                def assign(value):
                    copy = owner.copy()
                    copy[index] = value
                    return copy
                return S(set=assign)
        return Index()


def array(value):
    return np.asarray(value).view(Array)


def fake_sampling_backend():
    def normal(key, shape):
        return array(np.random.default_rng(int(np.asarray(key).sum())).standard_normal(shape).astype(np.float32))
    xp = S(zeros=lambda *a: array(np.zeros(*a)), clip=np.clip, tanh=lambda x: array(np.tanh(x)),
        exp=np.exp, asarray=np.asarray, float32=np.float32, uint32=np.uint32)
    random = S(PRNGKey=lambda seed: np.array([seed, 0], np.uint32),
        split=lambda key: (key+np.array([0, 1], np.uint32), key+np.array([1, 0], np.uint32)),
        fold_in=lambda key, i: key+np.array([0, int(i)*1000], np.uint32), normal=normal)
    def vmap(f):
        return lambda *args: array([f(*values) for values in zip(*args)])
    def actor(params, obs, bound):
        return array(np.full(26, obs[0], np.float32)), np.clip(params["log_std"], -7., .5), None
    def infer(learner, obs, config, key):
        mean, std, _ = actor(learner.params, obs, config.actor_mean_bound)
        result = array(np.tanh(mean+np.exp(std)*normal(key, mean.shape)))
        return result.at[config.active_actions:].set(0.)
    return S(jp=xp, jax=S(jit=lambda f: f, vmap=vmap, random=random),
        g=S(infer=infer, actor_critic=actor, normalize=lambda stats, obs: obs))


class ScienceTests(unittest.TestCase):
    def setUp(self):
        self.harness = fixtures.WorkerTests()
        self.harness.setUp()
        self.addCleanup(self.harness.doCleanups)
        self.root, self.api = self.harness.root, w._pure()
        self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("No process execution")))
        self.enterContext(patch.object(v3.Supervisor, "__init__", side_effect=AssertionError("No account construction")))
        self.enterContext(patch.object(w, "_device", side_effect=AssertionError("No backend construction")))
        self.enterContext(patch.object(target, "_cpu_restore", side_effect=AssertionError("No learner/actor execution")))
        self.enterContext(patch.object(science, "ROOT", self.root))
        self.normalizer = object.__new__(v3.Supervisor)
        self.normalizer.rules = deepcopy(v3.POLICY)
        self.normalizer._normalizer = object.__new__(v3.v2.base.contract.Supervisor)
        self.normalizer._normalizer.rules = self.normalizer.rules
        self.runs = self.root/"new-account"
        self.runs.mkdir()
        self.jobs = {}
        self.rules = dict(schema="research_local_v3", authorization_id=science.AUTH_ID,
            worker_module="scripts.contact_task_worker", approval=dict(approved=True), old_account_sha256={})
        self.supervisor = S(authorization_id=science.AUTH_ID, worker_module="scripts.contact_task_worker",
            rules=self.rules, directory=self.runs, _authorization_sha256="f"*64, integrity=Mock(),
            validate_config=self.normalizer.validate_config, get=lambda identity: self.jobs[identity],
            status=lambda: dict(halt_reason=None, jobs=list(self.jobs.values())))
        (self.root/"configs").mkdir()
        self.old_auth = self.root/"configs/macro2_research_mode_authorization_v2.json"
        w._write(self.old_auth, dict(schema="research_local_v2", authorization_id=science.OLD_ID,
            worker_module="scripts.contact_task_worker"))
        self.pin(self.old_auth)
        (self.root/"outputs").mkdir()
        (self.root/"outputs"/science.OLD_ID).mkdir()
        self.state_pins = dict(science.STATE_PINS)
        self.enterContext(patch.object(science, "STATE_PINS", self.state_pins))
        self.current_sources = science.implementation_sources()

    def pin(self, path):
        self.rules["old_account_sha256"][str(path)] = w._sha(path)

    def contract(self, mode="task_space_target"):
        p = self.harness.bank["physical_parameters"]
        abi, _ = self.api.brake.action_contract(mode)
        return dict(model_abi=dict(family=w.FAMILY, nq=32, nv=31, nu=25, neq=8),
            observation=dict(id=w.OBSERVATION, size=636, hold_slots=8,
                task_feature_names=list(self.api.task.FEATURE_NAMES), layout=target.observation_layout()),
            action=dict(id=abi, interface=mode, size=26, active_actions=10, environment_size=10, inactive_carrier="exact_zero"),
            profile="baseline", environment=dict(controller=self.api.stance.controller_contract(target.numeric.controller_descriptor(), mode),
                physical_profile=p, network_contract=dict(model_abi=dict(nq=32, nv=31, nu=25, neq=8),
                    physical_profile=p, hold_slots=8, source_supports=4, prospective_targets=4,
                    task_schema="contact_task_v1", goal_schema="actual_compiled_canonical_END_frames_v1"),
                reward_spec=self.api.reward.scaled_spec(), contact_numerics=self.api.contact.contact_numerics(),
                backend_contract=w._backend_contract(), layout_registry_sha256=w._sha(self.api.layout.CONTRACT),
                contact_policy=w.CONTACT_POLICY, horizon_s=20. if mode == "task_space_reach" else 12.,
                inner_period_s=.02, physics_timestep_s=.002, policy_period_s=.2))

    def request(self, key="nn32"):
        return dict(operation="import", mode="pose_opt", import_key=key, updates=0, decisions=0, nworld=1)

    def seal(self, root, config, sources, result, *, old=False):
        job = dict(id=root.name, output=str(root), config=config, sources=sources, state="succeeded", runtime_cap_s=100.,
            authorization_sha256=w._sha(self.old_auth) if old else self.supervisor._authorization_sha256,
            quota=dict(science.ZERO) | result.get("actual_resources", {}), actual_resources=result.get("actual_resources", dict(science.ZERO)))
        job["fingerprint"] = hashlib.sha256(json.dumps(dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest()
        if not (root/"source.zip").exists():
            with zipfile.ZipFile(root/"source.zip", "x") as archive:
                for name in sources:
                    data = b"# Inert historical DATA, never executed.\n" if name == "inert.py" else (w.ROOT/name).read_bytes()
                    archive.writestr(name, data)
            w._write(root/"sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=sources, sha256=w._sha(root/"source.zip")))
        if not (root/"request.json").exists():
            w._write(root/"request.json", job)
        w._write(root/"result.json", dict(schema="stage1_result_v1", complete=True, actual_resources=dict(science.ZERO)) | result)
        job["details"] = dict(actual_resources=job["actual_resources"],
            files={str(p.relative_to(root)): w._sha(p) for p in root.rglob("*") if p.is_file()})
        w._write(root/"supervisor.json", job)
        if old:
            for p in root.rglob("*"):
                if p.is_file():
                    self.pin(p)
        else:
            self.jobs[job["id"]] = job
        return job

    def historical(self, key="nn32", *, bc=0):
        identity, name, role, semantic = science.APPROVED[key]
        root = self.root/"outputs"/science.OLD_ID/identity
        root.mkdir()
        config = dict(operation=role, mode="gpu_train" if role == "train" else "pose_opt", phase="contact_physical")
        result = dict(actual_resources=dict(science.ZERO))
        if name:
            path = root/name
            path.mkdir()
            values = {n: np.zeros(e["shape"], e["dtype"]) for n, e in target.numeric.numeric_inventory().items()}
            values["leaf_0008"][:] = -.5
            values["leaf_0029"] = np.asarray(2., np.float32)
            values["leaf_0031"][:] = 1.
            if role == "train":
                for i, value in ((9, 64), (32, 64), (33, 64), (35, 32), (36, 8192)):
                    values[f"leaf_{i:04d}"][...] = value
                result["actual_resources"].update(policy_decisions=8192, optimizer_updates=64)
            values["leaf_0038"][...] = bc
            with (path/"state.npz").open("xb") as stream:
                np.savez(stream, **values)
            contract = self.contract(semantic)
            history = dict(stage=w.FAMILY, teacher_free=True, jobs=[identity] if role == "train" else [],
                qualification_history=[dict(binding={"historical": True})] if role == "train" else [],
                trained_geometry_ids=["historically-exposed"])
            manifest = dict(schema="boulder_gpu_learner_v1", contracts=contract, config=w._ppo_profile(10),
                curriculum=history, versions=target.numeric.VERSIONS, dynamics_state_saved=False,
                resume_semantics="fresh_admitted_episode_resets_not_bit_exact_rollout", arrays=target.numeric.numeric_inventory(),
                state_sha256=w._sha(path/"state.npz"), external_cost_totals=dict(science.ZERO))
            w._write(path/"manifest.json", manifest)
            self.state_pins[key] = manifest["state_sha256"]
            config["controller"] = semantic
            result.update(contracts=contract, final_checkpoint=name, BC_attempts=0,
                teacher_targets=False, imitation=False, completed_updates=16 if role == "train" else 0,
                RL_transitions=8192 if role == "train" else 0)
            if role == "initialize_reach":
                w._write(root/"provenance.json", dict(source_job=science.APPROVED["nn32"][0], source_state_sha256=self.state_pins["nn32"]))
                w._write(root/"initializer.json", dict(initializer_only=True))
                result.update(initializer_only=True, untrained_semantics=True, provenance_sha256=w._sha(root/"provenance.json"),
                    learner_counters=dict.fromkeys(("step", "accepted", "rejected", "rollouts", "environment_transitions",
                        "simulated_seconds", "bc_attempts", "bc_accepted", "bc_samples"), 0))
        else:
            contact = self.api.contact
            diagnostic = contact.derive_bank(self.harness.bank, 100, parent_job=contact.PARENT_JOB, parent_bank_sha256="a"*64)
            refs = dict(author=dict(job=contact.DIAGNOSTIC_AUTHOR), gpu=dict(job=contact.DIAGNOSTIC_GPU),
                native=[dict(job=j) for j in contact.NATIVE_PROOFS])
            bank = (contact.adopt_bank(diagnostic, refs) if semantic == "movement_anchor" else
                contact.transfer_bank(self.harness.layout_bank(semantic), parent_job="e"*32,
                    parent_bank_sha256="a"*64, diagnostic=diagnostic, references=refs))
            config.update(layout_id=semantic, controller="task_space_stance", contact_impratio=100)
            w._write(root/"bank.json", bank)
            (root/"model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
        sources = {"inert.py": hashlib.sha256(b"# Inert historical DATA, never executed.\n").hexdigest(),
            "src/boulder_v1/gpu_learning.py": w._sha(w.ROOT/"src/boulder_v1/gpu_learning.py")}
        return self.seal(root, config, sources, result, old=True)

    def do_import(self, key="nn32"):
        config = self.normalizer.validate_config(self.request(key))
        output = self.runs/("a"*31+str(len(self.jobs)))
        output.mkdir()
        job = dict(id=output.name, output=str(output), config=config, state="running", sources=self.current_sources,
            quota=dict(science.ZERO), authorization_sha256=self.supervisor._authorization_sha256)
        self.jobs[job["id"]] = job
        budget = S(job=job, actual=dict(science.ZERO), check=Mock())
        result = w.run(config, budget, output, self.supervisor)
        del self.jobs[job["id"]]
        return self.seal(output, config, self.current_sources, result), budget, result

    def test_explicit_authority_normalization_and_zero_quota(self):
        self.assertTrue(w._research_authority(self.supervisor))
        self.assertTrue(w._science_authority(self.supervisor))
        for key in science.APPROVED:
            c = self.normalizer.validate_config(self.request(key))
            self.assertEqual(self.normalizer.validate_config(c), c)
            self.assertEqual(self.normalizer.quota(c), science.ZERO)
        for changes in (dict(import_key="prepare169"), dict(updates=1), dict(decisions=1), dict(nworld=2),
                dict(task_list=[]), dict(bank_job="a"*32), dict(controller="task_space_target"), dict(updates=False)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.normalizer.validate_config(self.request() | changes)
        for changes in (dict(authorization_id=science.OLD_ID), dict(rules=self.rules | dict(schema="research_local_v2"))):
            with self.assertRaises(ValueError):
                science.authority(S(**(vars(self.supervisor) | changes)))
        c = self.normalizer.validate_config(self.request())
        output = self.runs/("d"*32)
        output.mkdir()
        budget = S(check=Mock(), job=dict(id=output.name, output=str(output), config=c, sources=self.current_sources))
        spoofed = S(**(vars(self.supervisor) | dict(rules=self.rules | dict(schema="research_local_v2"))))
        with self.assertRaisesRegex(ValueError, "fresh Research V3"):
            w._run_guard(c, budget, output, spoofed)

    def test_checkpoint_import_exact_bytes_original_history_no_fresh_rl_or_sql(self):
        old = self.historical()
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in Path(old["output"]).rglob("*") if p.is_file()}
        imported, budget, result = self.do_import()
        name = science.APPROVED["nn32"][1]
        for n in ("manifest.json", "state.npz"):
            self.assertEqual((Path(old["output"])/name/n).read_bytes(), (Path(imported["output"])/name/n).read_bytes())
        request = dict(checkpoint_job=imported["id"], checkpoint=name, controller="task_space_target", phase="contact_physical")
        path, manifest = w._checkpoint(request, self.supervisor)
        self.assertEqual(path, Path(imported["output"])/name)
        provenance = w._read(path.parent/"provenance.json")
        self.assertFalse(provenance["old_producer_promoted"])
        self.assertFalse(provenance["fresh_RL_training"])
        self.assertEqual(provenance["source"]["historical_learner_counters"]["rollouts"], 32)
        self.assertEqual(provenance["source"]["historical_curriculum"], manifest["curriculum"])
        self.assertEqual(budget.actual, science.ZERO)
        self.assertNotIn("final_checkpoint", result)
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before})

    def test_reject_changed_or_unpinned_historical_seal_and_bc_before_backend(self):
        old = self.historical(bc=1)
        with self.assertRaisesRegex(ValueError, "BC attempts"):
            science._source(self.supervisor, "nn32")
        request = Path(old["output"])/"request.json"
        request.write_text("{}")
        with self.assertRaisesRegex(ValueError, "hash/size mismatch"):
            science._source(self.supervisor, "nn32")
        self.rules["old_account_sha256"].pop(str(request))
        with self.assertRaisesRegex(ValueError, "historical pin"):
            science._source(self.supervisor, "nn32")

    def test_authentic_bank_load_never_uses_v2_adoption_or_inherits_qualification(self):
        self.historical("anchor_bank")
        job, _, _ = self.do_import("anchor_bank")
        c = self.harness.c | dict(bank_job=job["id"], phase="contact_physical")
        with patch("scripts.contact_task_adoption.authored", side_effect=AssertionError("No V2 rederivation")):
            bank = w.load_bank(c, self.supervisor)
        self.assertFalse(bank["training_gate"])
        self.assertFalse(bank["physical_qualified"])
        self.assertNotIn("task_qualification", bank)
        self.assertNotIn("physical_signature_sha256", bank)
        self.assertEqual(bank["starts"], self.harness.bank["starts"])
        with self.assertRaises(ValueError):
            w.load_bank(c, self.supervisor, validated=True)
        with self.assertRaises(ValueError):
            w._admission(c, bank, self.supervisor, {})
        _, spec = w._spec(c, bank)
        with self.assertRaisesRegex(ValueError, "every source/task"):
            w._native_admission(c, bank, spec, self.supervisor, S(check=Mock()))

    def test_all_pinned_banks_preserve_authored_geometry_and_load_through_fresh_overlay(self):
        for key in ("anchor_bank", "lateral_bank", "validation_bank"):
            self.historical(key)
            imported, _, _ = self.do_import(key)
            layout_id = science.APPROVED[key][3]
            c = self.harness.c | dict(bank_job=imported["id"], layout_id=layout_id, phase="contact_physical")
            bank = w.load_bank(c, self.supervisor)
            _, spec = w._spec(c, bank)
            report = dict(binding=spec, training_gate=False)
            qualified = bank | dict(task_qualification=report, training_gate=False, physical_signature_sha256=spec["physical_signature_sha256"])
            output = self.runs/(str(len(self.jobs))*32)
            output.mkdir()
            w._write(output/"validated-bank.json", qualified)
            w._write(output/"qualification.json", report)
            self.seal(output, c | dict(operation="validate", mode="gpu_validate"), self.current_sources,
                dict(actual_resources=dict(science.ZERO)))
            loaded = w.load_bank(c | dict(bank_job=output.name), self.supervisor, validated=True)
            self.assertEqual(loaded["starts"], bank["starts"])
            self.assertEqual(loaded["fixture_metadata"], bank["fixture_metadata"])

    def test_prior_and_fake_restore_keep_old_counters_separate_from_current_history(self):
        self.historical("nn16")
        job, _, _ = self.do_import("nn16")
        c = dict(operation="evaluate", prior_job=job["id"], prior_checkpoint=science.APPROVED["nn16"][1],
            checkpoint_job=job["id"], checkpoint=science.APPROVED["nn16"][1], controller="task_space_target", phase="contact_physical")
        bank = dict(physical_parameters=self.harness.bank["physical_parameters"], layout=dict(partition="train"))
        with patch.object(w, "_admission") as admission:
            prior = w._prior_checkpoint(c, self.supervisor, bank, {})
        admission.assert_called_once()
        self.assertFalse(prior["comparison"]["fresh_RL_training"])
        checkpoint = prior["checkpoint"]
        manifest = checkpoint[1]
        learner = S(_fields=("bc_attempts",), bc_attempts=0, rollouts=32)
        cfg = S(**w._ppo_profile(10))
        b = S(g=S(PPOConfig=lambda **kwargs: S(**kwargs),
            init_learner=Mock(side_effect=AssertionError("No learner initialization")),
            load_checkpoint=Mock(return_value=(learner, cfg, manifest))))
        actual, _, history = w._load_learner(b, c | dict(operation="train"), manifest["contracts"], checkpoint, supervisor=self.supervisor)
        self.assertIs(actual, learner)
        self.assertEqual(actual.rollouts, 32)
        self.assertEqual(history["jobs"], [])
        self.assertEqual(history["qualification_history"], [])
        self.assertEqual(history["data_initializer"]["original_manifest"], manifest)
        self.assertEqual(history["trained_geometry_ids"], manifest["curriculum"]["trained_geometry_ids"])
        path = checkpoint[0]/"manifest.json"
        path.write_bytes(path.read_bytes()+b"\n")
        job["details"]["files"][c["checkpoint"]+"/manifest.json"] = w._sha(path)
        with self.assertRaisesRegex(ValueError, "original historical bytes"):
            w._checkpoint(c, self.supervisor)

    def test_initializer_retains_untrained_role_and_cannot_portably_promote(self):
        self.historical("reach20_init")
        job, _, _ = self.do_import("reach20_init")
        c = dict(checkpoint_job=job["id"], checkpoint=science.APPROVED["reach20_init"][1],
            controller="task_space_reach", phase="contact_physical", horizon_s=20.)
        self.assertEqual(w._checkpoint(c, self.supervisor)[1]["curriculum"]["jobs"], [])
        bank = {"contact_adoption": True}
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_spec", return_value=([], {})), \
                patch.object(w, "_admission"), patch.object(w, "_native_admission", return_value=[]):
            with self.assertRaisesRegex(ValueError, "never untrained initializer"):
                target._prove(c, S(check=Mock()), self.supervisor)

    def test_imported_portable_proof_requires_fresh_gpu_native_and_exact_original_pins(self):
        self.historical()
        job, _, _ = self.do_import()
        c = dict(checkpoint_job=job["id"], checkpoint=science.APPROVED["nn32"][1],
            controller="task_space_target", phase="contact_physical")
        bank = dict(contact_adoption=True, physical_parameters=self.harness.bank["physical_parameters"])
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_spec", return_value=([], {"current": True})), \
                patch.object(w, "_admission", side_effect=ValueError("Fresh GPU missing")):
            with self.assertRaisesRegex(ValueError, "Fresh GPU"):
                target._prove(c, S(check=Mock()), self.supervisor)
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_spec", return_value=([], {})), \
                patch.object(w, "_admission"), patch.object(w, "_native_admission", side_effect=ValueError("Fresh Native missing")):
            with self.assertRaisesRegex(ValueError, "Fresh Native"):
                target._prove(c, S(check=Mock()), self.supervisor)
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_spec", return_value=([], {"current": True})), \
                patch.object(w, "_admission"), patch.object(w, "_native_admission", return_value=[{"all_sources": True}]), \
                patch.object(target, "_source_seals", side_effect=AssertionError("No historical bridge bypass")):
            _, _, _, proof, _ = target._prove(c, S(check=Mock()), self.supervisor)
        self.assertEqual(proof["original_source_checkpoint"]["state_sha256"], self.state_pins["nn32"])
        self.assertEqual(proof["original_source_checkpoint"]["job"], science.APPROVED["nn32"][0])
        self.assertEqual(proof["source_checkpoint"]["job"], job["id"])
        self.assertEqual(proof["current_native_witnesses"], [{"all_sources": True}])
        self.assertFalse(proof["frozen_import_provenance"]["fresh_RL_training"])

    def test_portable_import_accepts_stage6_packages_but_gpu_restore_stays_strict(self):
        self.historical()
        job, _, _ = self.do_import()
        c = dict(operation="native", checkpoint_job=job["id"], checkpoint=science.APPROVED["nn32"][1],
            controller="task_space_target", phase="contact_physical")
        checkpoint = w._checkpoint(c, self.supervisor)
        manifest = checkpoint[1]
        stage6 = deepcopy(manifest["contracts"]["environment"]["backend_contract"])
        for name in ("jax", "jaxlib", "optax", "mujoco-mjx", "mujoco-warp", "warp-lang"):
            stage6["installed_versions"][name] = None
        b = S(g=Mock())
        with patch.object(w, "_backend_contract", return_value=stage6):
            self.assertEqual(science.imported_checkpoint(c, self.supervisor, portable=True), checkpoint)
            with self.assertRaisesRegex(ValueError, "exact current"):
                w._checkpoint(c | dict(operation="evaluate"), self.supervisor)
            with self.assertRaisesRegex(ValueError, "exact live GPU"):
                w._load_learner(b, c, manifest["contracts"], checkpoint, supervisor=self.supervisor)
            bank = dict(contact_adoption=True, physical_parameters=self.harness.bank["physical_parameters"])
            with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_spec", return_value=([], {})), \
                    patch.object(w, "_admission"), patch.object(w, "_native_admission", return_value=[{"fresh": True}]), \
                    patch.object(target, "from_numeric_checkpoint", return_value=(None, {}, manifest)):
                self.assertEqual(target._prove(c, S(check=Mock()), self.supervisor)[2], manifest)
        b.g.load_checkpoint.assert_not_called()
        b.g.init_learner.assert_not_called()

    def test_driver_reuse_requires_normalized_request_and_current_science_sources(self):
        raw = driver.config("validate", bank="c"*32)
        normalized = self.normalizer.validate_config(raw)
        previous = dict(state="succeeded", config=normalized, sources=self.current_sources | {"unrelated.py": "a"*64})
        self.assertTrue(driver._same_request(previous, normalized, self.current_sources))
        self.assertFalse(driver._same_request(previous, raw, self.current_sources))
        revised = self.normalizer.validate_config(raw | dict(bank_job="d"*32))
        self.assertFalse(driver._same_request(previous, revised, self.current_sources))
        for name in ("scripts/contact_task_worker.py", "scripts/track_a_science.py", "src/boulder_v1/gpu_contact_task_env.py"):
            with self.subTest(name=name):
                self.assertFalse(driver._same_request(previous, normalized, self.current_sources | {name: "e"*64}))
        self.assertFalse(driver._same_request(previous | dict(sources={}), normalized, self.current_sources))

    def test_reach_baseline_recipes_are_frozen_mean_and_explicit_gaussian(self):
        recipes = driver.reach_baselines("c"*32, "d"*32)
        self.assertEqual(len(recipes), 2)
        self.assertEqual(len({label for label, _ in recipes}), 2)
        for _, c in recipes:
            normalized = self.normalizer.validate_config(c)
            self.assertEqual(normalized["operation"], "evaluate")
            self.assertEqual(normalized["controller"], "task_space_reach")
            self.assertEqual(normalized["horizon_s"], 20.)
            self.assertEqual(normalized["seed"], 0)
            self.assertEqual(normalized["updates"], 0)
            self.assertEqual(normalized["decisions"], 1000)
            self.assertEqual(normalized["checkpoint"], "checkpoint-0000000000")
            self.assertEqual(normalized["checkpoint_job"], "d"*32)
            self.assertEqual(normalized["task_list"][0]["operation"], "transfer")
        self.assertEqual(w._policy_sampling(recipes[0][1]), ("mean", None))
        self.assertEqual(w._policy_sampling(recipes[1][1]), ("frozen_gaussian", 1103))

    def reach_baseline_fixture(self):
        self.historical("reach20_init")
        imported, _, _ = self.do_import("reach20_init")
        self.historical("anchor_bank")
        _, bank, _ = science._source(self.supervisor, "anchor_bank")
        train = driver.config("train", bank="c"*32, reach=True,
            checkpoint_job=imported["id"], checkpoint="checkpoint-0000000000")
        train.update(nworld=8, updates=8, policy_lr=.0002)
        train = self.normalizer.validate_config(train)
        evaluate = self.normalizer.validate_config(train | dict(operation="evaluate", mode="gpu_eval", nworld=6,
            updates=0, policy_sampling="mean"))
        manifest = w._checkpoint(evaluate, self.supervisor)[1]
        _, spec = w._spec(train, bank)
        binding = {k: spec[k] for k in ("layout_geometry_id", "physical_signature_sha256", "model_xml_sha256", "task_horizon_s", "task_budget_contract")}
        frozen = dict(job=imported["id"], artifact=train["checkpoint"], sha256=manifest["state_sha256"])
        catalog, arms, traces = {}, {}, {}
        for arm in ("zero", "positive", "ppo"):
            rows = [dict(batch=0, world=i, arm=arm, seed=0, task=train["task_list"][0],
                start_id=bank["starts"][i//2]["id"], done=True, operational_abort=False, physical_valid=False, task_success=False,
                match_signature=binding | dict(contact_task_sha256=w._digest(train["task_list"][0]), start_state_sha256=w._digest(i)))
                for i in range(6)]
            status = dict(complete=True, cooperative_headroom_stop=False, actual_inner_steps=2)
            catalog[arm] = dict(metrics=rows, batch_statuses=[status], status=dict(complete=True, cooperative_headroom_stop=False))
            arms[arm] = dict(metrics=deepcopy(rows), status=deepcopy(status))
            prefix = "batch_0_"+arm+"_"
            traces.update({prefix+"time_s": np.arange(3)*.02, prefix+"done": np.ones((3, 6), bool),
                prefix+"actual_carrier_action": np.zeros((3, 6, 26), np.float32),
                prefix+"policy_observation": np.zeros((3, 6, 636), np.float32)})
        report = dict(schema="contact_task_evaluation_v1", complete=True, catalog_complete=True, display_complete=True,
            status="EVALUATION_FINISHED", contracts=manifest["contracts"], frozen_checkpoint=frozen, binding=binding,
            layout_id=bank["layout"]["id"], partition=bank["layout"]["partition"], seed=0, stats_adaptation=False,
            optimizer_updates=0, policy_sampling="mean", policy_sampling_seed=None, arms=arms, catalog_trials=catalog)
        return train, evaluate, bank, manifest, report, traces

    def seal_baseline(self, evaluate, bank, report, traces):
        output = self.runs/("b"*32)
        output.mkdir()
        w._write(output/"evaluation.json", report)
        (output/"model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
        with (output/"traces.npz").open("xb") as stream:
            np.savez(stream, **traces)
        return self.seal(output, evaluate, self.current_sources,
            {k: v for k, v in report.items() if k != "schema"} | dict(actual_resources=dict(science.ZERO) | dict(policy_decisions=36)))

    def test_reach_import_training_needs_fresh_complete_baseline_not_success(self):
        train, evaluate, bank, manifest, report, traces = self.reach_baseline_fixture()
        with patch.object(w, "load_bank", return_value=bank):
            with self.assertRaisesRegex(ValueError, "initializer baseline first"):
                w._checkpoint(train, self.supervisor)
            self.seal_baseline(evaluate, bank, report, traces)
            self.assertEqual(w._checkpoint(train, self.supervisor)[1], manifest)
        self.assertTrue(all(not row["task_success"] for row in report["catalog_trials"]["ppo"]["metrics"]))

    def test_reach_baseline_rejects_stale_misbound_partial_adapted_or_teacher_receipts(self):
        train, evaluate, bank, _, report, traces = self.reach_baseline_fixture()
        job = self.seal_baseline(evaluate, bank, report, traces)
        output = Path(job["output"])
        originals = {name: (output/name).read_bytes() for name in ("evaluation.json", "result.json", "traces.npz")}
        sources, config = dict(job["sources"]), deepcopy(job["config"])
        with patch.object(w, "load_bank", return_value=bank):
            for change in (dict(checkpoint_job="e"*32), dict(checkpoint="checkpoint-0000000001"), dict(bank_job="e"*32),
                    dict(seed=1), dict(horizon_s=12.), dict(task_list=[driver.task("transfer", "RIGHT_HAND")])):
                with self.subTest(config=change), self.assertRaisesRegex(ValueError, "initializer baseline first"):
                    job["config"] = config | change
                    w._checkpoint(train, self.supervisor)
            job["config"] = config
            job["sources"] = sources | {"scripts/contact_task_worker.py": "e"*64}
            with self.assertRaisesRegex(ValueError, "initializer baseline first"):
                w._checkpoint(train, self.supervisor)
            job["sources"] = sources
            for change in (dict(complete=False), dict(catalog_complete=False), dict(display_complete=False),
                    dict(stats_adaptation=True), dict(optimizer_updates=1), dict(binding={}), dict(frozen_checkpoint={}),
                    dict(catalog_trials={}), dict(policy_sampling="frozen_gaussian")):
                altered = report | change
                result = {k: v for k, v in altered.items() if k != "schema"} | dict(schema="stage1_result_v1", actual_resources=dict(science.ZERO) | dict(policy_decisions=36))
                result["complete"] = True
                (output/"evaluation.json").write_text(json.dumps(altered))
                (output/"result.json").write_text(json.dumps(result))
                for name in ("evaluation.json", "result.json"):
                    job["details"]["files"][name] = w._sha(output/name)
                with self.subTest(report=change), self.assertRaisesRegex(ValueError, "initializer baseline first"):
                    w._checkpoint(train, self.supervisor)
            for name, data in originals.items():
                (output/name).write_bytes(data)
                job["details"]["files"][name] = w._sha(output/name)
            for field, value in (("batch_0_ppo_policy_observation", np.zeros((3, 5, 636), np.float32)),
                    ("batch_0_ppo_done", np.zeros((3, 6), bool))):
                with (output/"traces.npz").open("wb") as stream:
                    np.savez(stream, **(traces | {field: value}))
                job["details"]["files"]["traces.npz"] = w._sha(output/"traces.npz")
                with self.subTest(trace=field), self.assertRaisesRegex(ValueError, "initializer baseline first"):
                    w._checkpoint(train, self.supervisor)
            (output/"traces.npz").write_bytes(originals["traces.npz"])
            job["details"]["files"]["traces.npz"] = w._sha(output/"traces.npz")
            result = w._read(output/"result.json")
            result["actual_resources"]["teacher"] = 1
            job["quota"]["teacher"] = 1
            job["details"]["actual_resources"]["teacher"] = 1
            (output/"result.json").write_text(json.dumps(result))
            job["details"]["files"]["result.json"] = w._sha(output/"result.json")
            with self.assertRaisesRegex(ValueError, "initializer baseline first"):
                w._checkpoint(train, self.supervisor)

    def test_training_history_records_only_finite_completed_rollouts(self):
        Learner = namedtuple("FakeLearner", "rollouts environment_transitions")
        old = dict(teacher_free=True, jobs=["previous-actual"], qualification_history=[{"previous": True}], trained_geometry_ids=["old"])
        for case, fail, count in (("headroom", None, 0), ("nonfinite-first", 1, 0), ("nonfinite-second", 2, 1), ("finite", None, 5)):
            output = self.root/case
            output.mkdir()
            c = self.harness.c | dict(operation="train", updates=5, bank_job="bank")
            budget = S(check=Mock(), actual=dict(science.ZERO), job=dict(id="current-train", quota=dict(science.ZERO) | dict(policy_decisions=5*6*64, optimizer_updates=20)))
            budget.charge = lambda k, n=1: budget.actual.__setitem__(k, budget.actual[k]+n)
            state = S(metrics={})
            env = S(reset=lambda: state, metric_summary=lambda state: [])
            b, saved = fixtures.backend(), []
            def train(*args, **kwargs):
                budget.charge("optimizer_updates", 4)
                learner = kwargs["learner"]
                proposal = learner._replace(rollouts=learner.rollouts+1, environment_transitions=learner.environment_transitions+6*64)
                return state, proposal, dict(proposals_finite=b.g.train.call_count != fail)
            def save(path, learner, **kwargs):
                saved.append((path.name, deepcopy(kwargs["curriculum"]), deepcopy(kwargs["external_cost_totals"])))
                path.mkdir()
            b.g = S(training_kernels=Mock(return_value=None), train=Mock(side_effect=train), save_checkpoint=save)
            history = deepcopy(old)
            with patch.object(w, "_load_learner", return_value=(Learner(7, 100), S(), history)), \
                    patch.object(w, "_TrainingCarrier", return_value=S()), patch.object(w, "_headroom", return_value=case != "headroom"):
                result = w._train(b, env, c, dict(layout_geometry_id="new"), {}, None, budget, output, {}, [], None)
            with self.subTest(case=case):
                self.assertEqual(result["completed_updates"], count)
                self.assertEqual(history["jobs"], old["jobs"]+(["current-train"] if count else []))
                self.assertEqual(len(history["qualification_history"]), 1+int(count > 0))
                self.assertEqual(result["RL_transitions"], b.g.train.call_count*6*64)
                self.assertEqual(budget.actual["optimizer_updates"], b.g.train.call_count*4)
                self.assertEqual(saved[-1][1], history)
                if case == "finite":
                    self.assertEqual([name for name, _, _ in saved], ["checkpoint-0000000011", "checkpoint-0000000012"])

    def test_variance_profile_normalization_and_legacy_tuple_api(self):
        c = dict(operation="evaluate", mode="gpu_eval", phase="contact_physical", controller="task_space_target",
            checkpoint_job="a"*32, checkpoint="checkpoint-0000000032", policy_sampling="frozen_gaussian",
            policy_sampling_seed=7, policy_sampling_std_scale=.5, task_list=[self.harness.task("release")],
            updates=0, nworld=6, decisions=600, release_random_control=True)
        normalized = self.normalizer.validate_config(c)
        self.assertEqual(w._policy_sampling(normalized), ("frozen_gaussian", 7))
        self.assertEqual(w._policy_sampling_std_scale(normalized), .5)
        self.assertTrue(normalized["release_random_control"])
        self.assertEqual(self.normalizer.validate_config(normalized), normalized)
        for change in (dict(policy_sampling_std_scale=0.), dict(policy_sampling_std_scale=2.01),
                dict(policy_sampling_std_scale=float("nan")), dict(policy_sampling_std_scale=1),
                dict(policy_sampling="mean"), dict(operation="train", mode="gpu_train"),
                dict(task_list=c["task_list"]*6), dict(release_random_control=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.normalizer.validate_config(c | change)
        self.assertEqual(w._policy_sampling({}), ("mean", None))
        self.assertEqual(w._policy_sampling_std_scale({}), 1.)
        mean = {k: v for k, v in c.items() if k not in ("policy_sampling", "policy_sampling_seed")}
        self.assertEqual(w._policy_sampling(self.normalizer.validate_config(mean | dict(policy_sampling_std_scale=1.))), ("mean", None))

    def test_fake_export_packet_and_native_bind_the_exact_variance_profile(self):
        self.historical()
        imported, _, _ = self.do_import()
        config = self.normalizer.validate_config(dict(operation="export", mode="pose_opt", nworld=1, updates=0, decisions=0,
            controller="task_space_target", phase="contact_physical", native_control="closed_loop", bank_job="c"*32,
            task_list=[self.harness.task("release")], checkpoint_job=imported["id"], checkpoint=science.APPROVED["nn32"][1],
            policy_sampling="frozen_gaussian", policy_sampling_seed=7, policy_sampling_std_scale=.5))
        path, manifest = w._checkpoint(config, self.supervisor)
        pins = {n: w._sha(path/n) for n in ("manifest.json", "state.npz")}
        _, arrays, _ = target.from_numeric_checkpoint(path, pins=pins, policy_sampling="frozen_gaussian", policy_sampling_seed=7)
        proof = dict(scientific_authorization_id=science.AUTH_ID, implementation_sources=self.current_sources,
            source_checkpoint=dict(job=imported["id"], checkpoint=config["checkpoint"]), target_qualification={"fresh": True})
        output = self.runs/("b"*32)
        output.mkdir()
        job = dict(id=output.name, output=str(output), config=config, state="running", sources=self.current_sources,
            quota=dict(science.ZERO), authorization_sha256=self.supervisor._authorization_sha256)
        self.jobs[job["id"]] = job
        budget = S(job=job, actual=dict(science.ZERO), check=Mock())
        parity = dict(reference="actual_CPU_g.infer_target10", observations=9,
            distribution_parameters=dict(reference="actual_CPU_g.actor_critic_normalize"))
        with patch.object(target, "_prove", return_value=(None, arrays, manifest, proof, path)), \
                patch.object(target, "_cpu_restore", return_value=parity):
            result = target.export(config, budget, output, self.supervisor)
        self.seal(output, config, self.current_sources, result)
        export = self.jobs[job["id"]]
        policy = target.load_np(output/target.FILES[0], export["details"]["files"])
        self.assertEqual(policy.metadata["distribution"]["policy_sampling_std_scale"], .5)
        native = config | dict(operation="native", mode="native_qual", decisions=600, trace_job=job["id"])
        with patch.object(target, "_prove", return_value=(None, arrays, manifest, proof, path)):
            self.assertEqual(target.native_policy(native, budget, self.supervisor, {}).metadata["policy_sampling_std_scale"], .5)
            with self.assertRaisesRegex(ValueError, "exact checkpoint"):
                target.native_policy(native | dict(policy_sampling_std_scale=1.), budget, self.supervisor, {})

    def test_fake_sampling_scale_and_numpy_metadata_without_actor_execution(self):
        b = fake_sampling_backend()
        learner = S(params=dict(log_std=np.full(26, -.5, np.float32)), stats=None)
        before = learner.params["log_std"].copy()
        cfg = S(actor_mean_bound=2., active_actions=10)
        state = S(obs=np.zeros((2, 636), np.float32), done=np.zeros(2, bool))
        small = w._frozen_policy(b, learner, cfg, 7, 2, .5)(state)
        large = w._frozen_policy(b, learner, cfg, 7, 2, 1.)(state)
        np.testing.assert_allclose(np.arctanh(small[:, :10])*2., np.arctanh(large[:, :10]), rtol=2e-6)
        randomized = w._frozen_policy(b, learner, cfg, 7, 2, state_independent=True)
        r1 = randomized(state)
        self.assertEqual(randomized.sampling_metadata["world_actor_calls"], [0, 0])
        state.obs[:] = 10.
        r2 = w._frozen_policy(b, learner, cfg, 7, 2, state_independent=True)(state)
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(learner.params["log_std"], before)
        arrays = {k: np.zeros(shape, np.float32) for k, shape in target.GAUSSIAN_ARRAY_SHAPES.items()}
        arrays["log_std"][:] = -.5
        meta = dict(policy_sampling="frozen_gaussian", policy_sampling_seed=7)
        a = target._infer(arrays, meta | dict(policy_sampling_std_scale=.5))
        p = target._infer(arrays, meta)
        self.assertEqual(a.metadata["policy_sampling_std_scale"], .5)
        self.assertEqual((a.calls, p.calls), (0, 0))
        np.testing.assert_array_equal(p.arrays["log_std"], before)
        self.assertFalse(p.arrays["log_std"].flags.writeable)
        with self.assertRaises(ValueError):
            target._infer({k: arrays[k] for k in target.ARRAY_SHAPES}, dict(policy_sampling_std_scale=.5))

    def test_fake_five_arm_evaluation_retains_matched_observations_actions_and_quota(self):
        self.historical("anchor_bank")
        _, bank, _ = science._source(self.supervisor, "anchor_bank")
        c = self.harness.c | dict(operation="evaluate", mode="gpu_eval", seed=0, bank_job="bank", task_list=[self.harness.task("release")],
            controller="task_space_target", phase="contact_physical", checkpoint_job="actor", checkpoint="checkpoint",
            prior_job="prior", prior_checkpoint="checkpoint", policy_sampling="frozen_gaussian", policy_sampling_seed=7,
            policy_sampling_std_scale=.5, release_random_control=True)
        budget = self.harness.budget
        budget.job["config"] = c
        budget.supervisor = self.supervisor
        budget.job["quota"]["policy_decisions"] = 4*600*6
        with self.assertRaisesRegex(ValueError, "frozen quota"):
            w._preflight(c, bank, budget, research=True)
        budget.job["quota"]["policy_decisions"] = 8*600*6
        contract = self.contract()
        checkpoint = (self.root/"checkpoint", dict(contracts=contract, state_sha256="a"*64, curriculum=dict(trained_geometry_ids=[])))
        prior = dict(checkpoint=checkpoint, packet_ref={"synthetic": True}, comparison=dict(status="AVAILABLE"))
        b = fixtures.backend()
        class Env(fixtures.FakeEnv):
            terminal_ticks = 20
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.identity["effective_options"] = {}
        b.Env, b.contact_fixture = Env, Mock(side_effect=AssertionError("No physical construction"))
        fake_policy = lambda *args, **kwargs: lambda state: np.full((6, 26), .1, np.float32)*np.r_[np.ones(10), np.zeros(16)]
        self.jobs["actor"] = dict(config=dict(operation="train"))
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_admission"), \
                patch.object(w, "_native_admission", return_value=[]), patch.object(w, "_checkpoint", return_value=checkpoint), \
                patch.object(w, "_policy_guard"), patch.object(w, "_prior_checkpoint", return_value=prior), \
                patch.object(w, "_producer", return_value={}), patch.object(science, "implementation_sources"), \
                patch.object(w, "_device", return_value=b), patch.object(w, "binding", return_value=contract), \
                patch.object(w, "_load_learner", return_value=(None, None, None)), \
                patch.object(w, "_frozen_policy", side_effect=fake_policy) as frozen, \
                patch.object(w, "_positive", return_value=fake_policy()):
            report = w._gpu(c, budget, self.root, self.supervisor)
        self.assertEqual(set(report["arms"]), {"zero", "positive", "ppo", "frozen_prior", "random"})
        self.assertTrue(report["complete"])
        self.assertEqual(report["randomized_control"]["frozen_arm_passes"], 5)
        self.assertEqual(budget.actual["policy_decisions"], 5*2*6)
        self.assertTrue(frozen.call_args.kwargs["state_independent"])
        with np.load(self.root/"traces.npz", allow_pickle=False) as traces:
            for arm in report["arms"]:
                self.assertEqual(traces[f"batch_0_{arm}_policy_observation"].shape, (3, 6, 636))
                actions = traces[f"batch_0_{arm}_actual_carrier_action"]
                self.assertEqual(actions.shape, (3, 6, 26))
                np.testing.assert_array_equal(actions[-1], 0.)
                self.assertEqual(len(report["catalog_trials"][arm]["metrics"]), 6)
        signatures = [row["match_signature"] for row in report["arms"]["ppo"]["metrics"]]
        self.assertEqual(signatures, [row["match_signature"] for row in report["arms"]["random"]["metrics"]])


if __name__ == "__main__":
    unittest.main()
