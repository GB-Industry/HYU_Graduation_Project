"""CPU/fake-only target portability proofs. No jobs, engines or real accounts.

JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
    .venv/bin/python -B -m unittest discover -s newtests -p test_contact_task_target_policy.py
"""
import ast
import builtins
from collections import namedtuple
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

from scripts import contact_task_target_policy as p, contact_task_worker as w, research_import as imp
from scripts import contact_task_native as native, research_v2_campaign as v2
from tests import test_contact_task_policy as old, test_contact_task_native as fakes

ROOT = Path(__file__).resolve().parents[1]


def contract():
    result = imp._target_contract(dict(contracts=old.contract()))
    result["environment"].update(contact_numerics=w._pure().contact.contact_numerics(), reward_spec=w._pure().reward.scaled_spec())
    return result


def checkpoint(path, mutate=None):
    manifest = old.numeric_checkpoint(path, mutate=mutate)
    manifest.update(contracts=contract(), config=w._ppo_profile(10))
    (path/"manifest.json").write_text(json.dumps(manifest))
    return manifest


def restore(path):
    return p.from_numeric_checkpoint(path, pins={n: w._sha(path/n) for n in ("manifest.json", "state.npz")})


def observation_fixture(operation="unload", limb="LEFT_HAND", *, detached=False, landed=False):
    f = old.observation_fixture()
    task = fakes.task_fixture(operation, limb)
    task["root_region"] = dict(center_m3=f.pose["qpos"][:3], half_size_m3=[.05, .06, .012])
    f.task = w._pure().task.validate_task(task)
    f.sample["current_intent"] = {fakes.Limb(l): f.task["source_contacts"][l] for l in p.LIMBS}
    f.sample["limb_positions"] = f.all_sites[:4].copy()
    holds = fakes.layout.HOLD_ORDER
    f.sample["hold_gaps_m"][:] = .1
    for i, l in enumerate(p.LIMBS):
        f.sample["hold_gaps_m"][i, holds.index(f.task["source_contacts"][l])] = .001
    f.sample["hold_contact_counts"][:] = 0
    for row in f.sample["native_contacts"]:
        foot = row["geom_ids"][1]
        hold = f.model.geom(row["geom_ids"][0]).name[5:]
        f.sample["hold_contact_counts"][foot, holds.index(hold)] += 1
    initial = p.observation_state(f.task, f.bank, dict(root_position=f.data.qpos[:3], target_reference_feasible=True))
    f.state.update(initial)
    f.state.update(ready_ticks=47, support_ticks=np.array([0, 0, 11, 13]), release_ticks=np.array([4, 7]))
    f.state["evidence"].update(force_baseline_N=np.array([50., 70., 100., 150.]),
        force_ratios=np.array([.2, .4, 1., 1.]), force_baseline_available=True, source_window_s=.7,
        task_window_s=.4, separation_window_s=.08, phase_index=1,
        applied_target_reference_feasible=True, endpoint_target_reference_feasible=False,
        target_reference_feasible=False, applied_root_region_inside=True, endpoint_root_region_inside=False)
    if detached or landed:
        index = p.LIMBS.index(limb)
        f.state["separated"][index] = True
        f.state["forbidden"][index, holds.index(f.task["source_contacts"][limb])] = True
        f.sample["hold_gaps_m"][index, holds.index(f.task["source_contacts"][limb])] = .03
        f.sample["hand_active_counts"][index] = f.sample["hand_rows"][index] = 0
        f.sample["hands"][fakes.Limb(limb)]["load_N"] = 0.
        f.manager.detach(fakes.Limb(limb))
        f.state["evidence"]["phase_index"] = 2
    if landed:
        index = p.LIMBS.index(limb)
        hold = f.task["target_hold"]
        f.manager.attach(fakes.Limb(limb), f.scene.region(hold))
        f.sample["current_intent"][fakes.Limb(limb)] = hold
        f.state["assigned"][index] = holds.index(hold)
        f.sample["hand_active_counts"][index], f.sample["hand_rows"][index] = 1, 3
        f.sample["hands"][fakes.Limb(limb)]["load_N"] = 12.
        f.sample["hold_gaps_m"][index, holds.index(hold)] = .001
        f.state["evidence"]["phase_index"] = 3
    return f


def encode(f):
    return p.native_observation(f.model, f.data, f.scene, f.profile, f.manager,
        f.bank, f.pose, f.task, f.sample, f.state)


def config(**changes):
    return dict(operation="export", mode="pose_opt", phase="contact_physical", controller=p.MODE,
        native_control="closed_loop", checkpoint_job="a"*32, checkpoint="checkpoint-0000000016", bank_job="b"*32,
        task_list=[fakes.task_fixture("unload")], updates=0, decisions=0, nworld=1, horizon_s=12., seed=0) | changes


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(builtins, "__import__", side_effect=fakes.fenced_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No accounts")))

    def test_clean_import_is_numpy_only(self):
        source = """
import builtins, importlib, sys
from unittest.mock import patch
old, mod = builtins.__import__, importlib.import_module
blocked = {'jax', 'jaxlib', 'jax_plugins', 'mujoco', 'warp', 'torch', 'optax', 'boulder_v1'}
def check(n):
    if n.split('.')[0] in blocked: raise AssertionError(n)
def imp(n, *a, **k):
    check(n)
    return old(n, *a, **k)
def load(n, package=None):
    check(n)
    return mod(n, package)
with patch.object(builtins, '__import__', side_effect=imp), patch.object(importlib, 'import_module', side_effect=load):
    from scripts import contact_task_target_policy as p
    p.w._pure()
    assert p.ABI != p.numeric.ABI
    assert not any(n.split('.')[0] in blocked for n in sys.modules)
"""
        result = subprocess.run([sys.executable, "-B", "-c", source], cwd=ROOT,
            env=os.environ | dict(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_exact_new_contract_inventory_dtype_bc_and_seals(self):
        mutations = [None, lambda a: a.pop("leaf_0010"), lambda a: a.update(leaf_0030=np.zeros(636, np.float64)),
            lambda a: a.update(leaf_0005=np.zeros((718, 128), np.float32)),
            lambda a: a.update(leaf_0038=np.array(1, np.int32)), lambda a: a.update(leaf_0039=np.array(1, np.int32)),
            lambda a: a.update(leaf_0040=np.array(1, np.int32)), lambda a: a.update(leaf_0012=np.array([np.nan], np.float32)),
            lambda a: a.update(leaf_0031=np.full(636, -1., np.float32))]
        for mutate in mutations:
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
                path = Path(tmp)/"checkpoint"
                manifest = checkpoint(path, mutate)
                if mutate is None:
                    actor, arrays, _ = restore(path)
                    action = actor(np.zeros((2, 636)))
                    self.assertEqual(action.shape, (2, 26))
                    np.testing.assert_array_equal(action[:, 10:], 0.)
                    self.assertGreater(abs(action[0, 9]), 0.)
                    self.assertFalse(arrays["actor_w"].flags.writeable)
                    for change in (dict(config=w._ppo_profile(9)), dict(contracts=old.contract()), dict(versions={})):
                        with self.assertRaises(ValueError):
                            p._contract(manifest | change)
                    with self.assertRaises(ValueError):
                        p.from_numeric_checkpoint(path, pins={})
                else:
                    with self.assertRaises(ValueError):
                        restore(path)

    def test_normalization_explicit_export_only_and_unimplemented_task_guards(self):
        normalizer = object.__new__(v2.Supervisor)
        normalizer.rules = dict(v2.POLICY)
        normalizer._normalizer = object.__new__(v2.base.contract.Supervisor)
        normalizer._normalizer.rules = normalizer.rules
        c = normalizer.validate_config(config())
        self.assertEqual(normalizer.validate_config(c), c)
        self.assertEqual(normalizer.quota(c), imp.ZERO)
        for change in (dict(controller="task_space_stance"), dict(native_control="positive"), dict(phase="contact_diagnostic"),
                dict(updates=1), dict(decisions=1), dict(nworld=8), dict(trace_job="c"*32), dict(prior_job="c"*32),
                dict(task_list=[fakes.task_fixture("transfer")])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                normalizer.validate_config(config(**change))
        normalizer.validate_config(config(task_list=[fakes.task_fixture("release")]))
        for task in (fakes.task_fixture("transfer"), fakes.task_fixture("unload", "LEFT_FOOT")):
            with patch.object(p, "_prove", side_effect=AssertionError("No proof/backend/charge")), self.assertRaisesRegex(ValueError, "Unsupported"):
                p.native_policy(config(operation="native", mode="native_qual", decisions=60, trace_job="c"*32, task_list=[task]),
                    fakes.Budget(), object(), fakes.bank_fixture())

    def test_current_source_pins_are_separate_and_no_nn_or_lock_exception(self):
        for n, digest in imp.CURRENT_REVIEWED_BRIDGES.items():
            self.assertEqual(digest, w._sha(ROOT/n))
        self.assertEqual(imp.REVIEWED_TARGET_BRIDGES["scripts/contact_task_native.py"],
            "1d214154f8fc4744c5285aa0cd92936cffd1314e0384d99e31e244d4a9f5d64f")
        self.assertEqual(imp.REVIEWED_GAUSSIAN_TARGET_BRIDGES["scripts/contact_task_native.py"],
            "f750e14d883193a85867e0202e3d3feea323c34651cf190f45a244d5a0d663c1")
        self.assertEqual(imp.REVIEWED_REACH20_BRIDGES["scripts/contact_task_native.py"],
            "160816b9ae723cc83bc49ea6ccb8070f69ae3f2f44bf1aedd181f6723c9d38bb")
        self.assertEqual({n for n in imp.REVIEWED_REACH20_BRIDGES
            if imp.CURRENT_REVIEWED_BRIDGES[n] != imp.REVIEWED_REACH20_BRIDGES[n]},
            {"scripts/contact_task_native.py", "scripts/contact_task_target_policy.py"})
        current = w._physical_sources()
        old_sources = current | {"scripts/contact_task_native.py": imp.REVIEWED_TARGET_BRIDGES["scripts/contact_task_native.py"],
            "scripts/contact_task_worker.py": p.SOURCE_WORKER}
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            # Hash checks must happen before opening any archive.
            for n in current:
                with self.subTest(name=n), self.assertRaisesRegex(ValueError, "Unreviewed"):
                    p._source_seals(dict(output=tmp, sources=old_sources | {n: "f"*64}))

    def test_source_archive_is_authenticated_not_executed(self):
        name, learner = "scripts/contact_task_native.py", "src/boulder_v1/gpu_learning.py"
        archived = {name: b"# inert archived Native\n", learner: b"# fixed learner\n"}
        sources = {n: hashlib.sha256(v).hexdigest() for n, v in archived.items()}
        current = sources | {name: hashlib.sha256(b"# new target-only branch\n").hexdigest()}
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp)/"source.zip"
            with zipfile.ZipFile(path, "x") as archive:
                for n, value in archived.items():
                    archive.writestr(n, value)
            with patch.object(w, "_physical_sources", return_value=current), \
                    patch.object(imp, "REVIEWED_TARGET_BRIDGES", {name: sources[name]}), \
                    patch.object(imp, "REVIEWED_NATIVE_TARGET_BRIDGES", {name: current[name]}):
                self.assertEqual(p._source_seals(dict(output=tmp, sources=sources)), sources)
                path.unlink()
                with zipfile.ZipFile(path, "x") as archive:
                    for n, value in archived.items():
                        archive.writestr(n, b"tampered" if n == learner else value)
                with self.assertRaisesRegex(ValueError, "seal mismatch"):
                    p._source_seals(dict(output=tmp, sources=sources))

    def test_original_and_earlier_native_adapter_epochs_are_exact_not_wildcards(self):
        native_name, worker_name, learner_name = "scripts/contact_task_native.py", "scripts/contact_task_worker.py", "src/boulder_v1/gpu_learning.py"
        epochs = [{native_name: b"original native", worker_name: b"original worker", learner_name: b"fixed learner"},
            {native_name: b"earlier native adapter", worker_name: b"earlier worker", learner_name: b"fixed learner"},
            {native_name: b"Gaussian native", worker_name: b"Gaussian worker", learner_name: b"fixed learner"}]
        pins = [{k: hashlib.sha256(v).hexdigest() for k, v in epoch.items()} for epoch in epochs]
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp, patch.object(w, "_physical_sources", return_value=pins[2]), \
                patch.object(imp, "REVIEWED_TARGET_BRIDGES", {native_name: pins[0][native_name]}), \
                patch.object(imp, "REVIEWED_NATIVE_TARGET_BRIDGES", pins[1]), \
                patch.object(imp, "REVIEWED_GAUSSIAN_TARGET_BRIDGES", pins[2]), \
                patch.object(p, "SOURCE_WORKER", pins[0][worker_name]):
            for epoch, expected in zip(epochs, pins):
                path = Path(tmp)/"source.zip"
                with zipfile.ZipFile(path, "x") as archive:
                    for k, v in epoch.items():
                        archive.writestr(k, v)
                self.assertEqual(p._source_seals(dict(output=tmp, sources=expected)), expected)
                path.unlink()
            for key in pins[2]:
                with self.assertRaisesRegex(ValueError, "Unreviewed"):
                    p._source_seals(dict(output=tmp, sources=pins[0] | {key: "f"*64}))

    def test_poststop_numeric_bridge_accepts_only_exact_archived_epochs_without_execution(self):
        current = w._physical_sources()
        snapshots = deepcopy((imp.REVIEWED_GAUSSIAN_TARGET_BRIDGES, imp.REVIEWED_REACH20_BRIDGES))
        archives = (imp.REVIEWED_GAUSSIAN_TARGET_BRIDGES, imp.REVIEWED_PROGRESSION_BRIDGES,
            imp.REVIEWED_REACH_TRACKING_BRIDGES, imp.REVIEWED_REACH_CLEARANCE_BRIDGES, imp.REVIEWED_REACH20_BRIDGES)
        # Stop at the archive boundary: this test checks only exact source routing.
        with patch.object(p.zipfile, "ZipFile", side_effect=AssertionError("Archive boundary reached")):
            for epoch in archives:
                sources = {n: epoch.get(n, sha) for n, sha in current.items()}
                request = dict(output="/tmp/opencode", sources=sources)
                with self.assertRaisesRegex(AssertionError, "Archive boundary reached"):
                    p._source_seals(request)
                with self.assertRaisesRegex(ValueError, "Unreviewed"):
                    p._source_seals(request | dict(sources=sources | {"scripts/contact_task_native.py": "f"*64}))
                with patch.object(w, "_physical_sources", return_value=current | {"scripts/contact_task_native.py": "e"*64}), \
                        self.assertRaisesRegex(ValueError, "Unreviewed"):
                    p._source_seals(request)
        self.assertEqual(snapshots, (imp.REVIEWED_GAUSSIAN_TARGET_BRIDGES, imp.REVIEWED_REACH20_BRIDGES))

    def test_old_numeric_source_spec_accepts_only_exact_new_reviewed_epoch(self):
        current = w._physical_sources()
        snapshots = deepcopy((imp.REVIEWED_BRAKE_BRIDGES, imp.REVIEWED_STANCE_BRIDGES,
            imp.REVIEWED_REWARD_BRIDGES, imp.REVIEWED_TARGET_BRIDGES))
        identity, name, state = imp.APPROVED["prepare169"]
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)/"archived"/identity
            sources = current | imp.REVIEWED_BRAKE_SOURCES | {"scripts/contact_task_worker.py": sorted(imp.REVIEWED_OWNER_SOURCES["scripts/contact_task_worker.py"])[0]}
            sources.update({f"archive/file_{i:04d}.py": "a"*64 for i in range(imp.SOURCES["prepare169"]-len(sources))})
            files = dict.fromkeys(("supervisor.json", "request.json", "source.zip", "sourcezip.json", name+"/manifest.json", name+"/state.npz"), "b"*64)
            spec = dict(source_root=str(root), job=identity, checkpoint=name, state=state, sources=sources, files=files)
            rules = dict(schema="research_local_v2", authorization_id=imp.AUTH_ID, worker_module=imp.WORKER,
                approval=dict(approved=True), source_spec=dict(prepare169=spec), old_account_sha256={str(root/n): v for n, v in files.items()})
            supervisor = S(authorization_id=imp.AUTH_ID, worker_module=imp.WORKER, rules=rules, directory=Path(tmp)/"current")
            self.assertEqual(imp._source_spec(supervisor, "prepare169"), spec)
            for n in ("scripts/contact_task_native.py", "src/boulder_v1/gpu_learning.py", "requirements-gpu.lock"):
                with patch.object(w, "_physical_sources", return_value=current | {n: "f"*64}), self.assertRaisesRegex(ValueError, "unreviewed"):
                    imp._source_spec(supervisor, "prepare169")
        self.assertEqual(snapshots, (imp.REVIEWED_BRAKE_BRIDGES, imp.REVIEWED_STANCE_BRIDGES,
            imp.REVIEWED_REWARD_BRIDGES, imp.REVIEWED_TARGET_BRIDGES))

    def test_fresh_qualification_precedes_any_checkpoint_restore(self):
        bank = fakes.bank_fixture() | dict(contact_adoption={})
        for boundary in ("_admission", "_native_admission"):
            with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_spec", return_value=([], {})), \
                    patch.object(w, "_admission"), patch.object(w, "_native_admission"), \
                    patch.object(w, boundary, side_effect=ValueError("fresh epoch required")), \
                    patch.object(p, "from_numeric_checkpoint", side_effect=AssertionError("No source before fresh proof")), \
                    self.assertRaisesRegex(ValueError, "fresh epoch"):
                p._prove(config(), fakes.Budget(), object(), bank)
        stale = bank | dict(physical_signature_sha256="f"*64)
        with patch.object(w, "load_bank", return_value=stale), \
                patch.object(w, "_admission", side_effect=AssertionError("No stale proof admission")), \
                self.assertRaisesRegex(ValueError, "physical signature changed"):
            p._prove(config(), fakes.Budget(), object(), stale)

    def test_all_missing_important_moving_fields_fail_not_zero(self):
        f = observation_fixture()
        self.assertEqual(encode(f).shape, (636,))
        for owner in (f.state, f.state["evidence"], f.sample):
            for key in list(owner):
                if owner is f.sample and key not in {"hands", "native_contacts", "hand_active_counts", "hand_rows", "current_intent",
                        "hold_gaps_m", "hold_contact_counts", "target_distance_m", "limb_positions"}:
                    continue
                value = owner.pop(key)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    encode(f)
                owner[key] = value
        for key in list(f.sample["native_contacts"][0]):
            value = f.sample["native_contacts"][0].pop(key)
            with self.subTest(contact_field=key), self.assertRaises(ValueError):
                encode(f)
            f.sample["native_contacts"][0][key] = value
        for key in ("qpos", "qvel", "qfrc_actuator", "geom_xpos", "geom_xmat", "subtree_com"):
            value = getattr(f.data, key)
            delattr(f.data, key)
            with self.subTest(physical_field=key), self.assertRaises(ValueError):
                encode(f)
            setattr(f.data, key, value)

    def test_moving_geometry_availability_and_detached_landed_fields_are_real(self):
        slots = p.observation_layout()
        for operation, detached, landed in (("prepare", False, False), ("unload", False, False),
                ("release", True, False), ("transfer", False, True)):
            f = observation_fixture(operation, detached=detached, landed=landed)
            obs = encode(f)
            np.testing.assert_array_equal(obs[slice(*slots["moving"])], [1, 0, 0, 0])
            np.testing.assert_allclose(obs[slice(*slots["release_time"])], [.008, .014])
            self.assertEqual(obs[63], 1.)
            self.assertAlmostEqual(obs[28], .2)
            self.assertEqual(obs[slice(*slots["target_reference_feasible"])], [0.])
            if detached or landed:
                self.assertEqual(obs[slots["separated"][0]], 1.)
                self.assertEqual(obs[slots["forbidden"][0]], 1.)
            if detached:
                self.assertEqual(obs[slots["hand_active"][0]], 0.)
                self.assertEqual(obs[slots["hand_load"][0]], 0.)
            if landed:
                self.assertEqual(np.argmax(obs[slice(*slots["assigned"])].reshape(4, 8)[0]), f.state["goals"][0])
            f.state["evidence"]["force_ratios"][0] = np.nan
            f.state["evidence"]["force_baseline_available"] = False
            obs = encode(f)
            self.assertEqual((obs[28], obs[63]), (0., 0.))

    def test_actual_two_epoch_state_tracks_ratio_readiness_release_and_separation_clocks(self):
        bank, holds = fakes.bank_fixture(), fakes.layout.HOLD_ORDER
        task = w._pure().task.validate_task(fakes.task_fixture("unload"))
        state = p.observation_state(task, bank, dict(root_position=np.array(bank["starts"][0]["qpos"][:3]), target_reference_feasible=True))
        sample = fakes.sample_fixture(task)
        sample["current_intent"] = {fakes.Limb(l): task["source_contacts"][l] for l in p.LIMBS}
        evidence = native.update_evidence(task, {}, sample, sample, True)
        state = p.advance_observation_state(state, task, sample, sample, evidence, holds)
        self.assertEqual(state["ready_ticks"], 0)
        self.assertEqual(state["evidence"]["source_window_s"], 0.)
        baseline = sample["loads_N"][0]
        sample["loads_N"][0] *= .4
        evidence = native.update_evidence(task, evidence, sample, sample, True)
        state = p.advance_observation_state(state, task, sample, sample, evidence, holds)
        self.assertEqual(state["ready_ticks"], 1)
        self.assertEqual(state["evidence"]["force_baseline_N"][0], baseline)
        self.assertEqual(state["evidence"]["phase_index"], 1)
        self.assertTrue(state["evidence"]["force_baseline_available"])
        self.assertAlmostEqual(state["evidence"]["force_ratios"][0], .4)
        self.assertFalse(state["separated"].any())
        # Actual two-epoch evidence, not merely a cleared endpoint, owns release.
        task = w._pure().task.validate_task(fakes.task_fixture("release"))
        state = p.observation_state(task, bank, dict(root_position=sample["root_position"], target_reference_feasible=True))
        detached = fakes.cleared(sample, 0)
        detached["source_gap_m"][0] = .0001
        evidence = native.update_evidence(task, {}, detached, detached, True)
        state = p.advance_observation_state(state, task, detached, detached, evidence, holds)
        self.assertEqual(state["release_ticks"][0], 1)
        self.assertFalse(state["separated"][0])
        detached["source_gap_m"][0] = .001
        for i in range(2):
            evidence = native.update_evidence(task, evidence, detached, detached, True)
            state = p.advance_observation_state(state, task, detached, detached, evidence, holds)
            self.assertEqual(state["release_ticks"][0], 0)
            self.assertTrue(state["separated"][0])
            self.assertEqual(state["evidence"]["separation_window_s"], i*.002)
        one_epoch = deepcopy(detached)
        one_epoch["collision_counts"][0] = one_epoch["assembled_counts"][0] = 1
        fresh = p.observation_state(task, bank, dict(root_position=sample["root_position"], target_reference_feasible=True))
        e = native.update_evidence(task, {}, one_epoch, detached, True)
        after = p.advance_observation_state(fresh, task, one_epoch, detached, e, holds)
        self.assertFalse(after["separated"][0])

    def test_export_receipt_external_seals_and_native_exact_checkpoint_binding(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            base = Path(tmp)
            path, output = base/"checkpoint", base/("e"*32)
            output.mkdir()
            manifest = checkpoint(path)
            _, arrays, _ = restore(path)
            c = config()
            job = dict(id=output.name, output=str(output), config=c, quota=imp.ZERO, authorization_sha256="a"*64)
            supervisor = S(directory=base, authorization_id=imp.AUTH_ID, worker_module=imp.WORKER,
                rules=dict(schema="research_local_v2", authorization_id=imp.AUTH_ID, worker_module=imp.WORKER, approval=dict(approved=True)),
                _authorization_sha256="a"*64, get=lambda _: job | dict(state="running"), integrity=Mock())
            budget = S(job=job, actual=dict(imp.ZERO), check=Mock())
            proof = dict(source_checkpoint=dict(job=c["checkpoint_job"], checkpoint=c["checkpoint"]), source_seals=w._physical_sources(),
                target_qualification={"epoch": "fresh"}, current_native_witnesses=[{"epoch": "fresh"}],
                implementation_sources={**w._physical_sources(), "scripts/contact_task_target_policy.py": w._sha(Path(p.__file__)),
                    "scripts/contact_task_policy.py": w._sha(Path(old.policy.__file__))})
            with patch.object(p, "_prove", return_value=(None, arrays, manifest, proof, path)), \
                    patch.object(p, "_cpu_restore", return_value=dict(reference="actual_CPU_g.infer_target10", observations=9)):
                result = p.export(c, budget, output, supervisor)
            actor = p.load_np(output/p.FILES[0], result["portable_policy"])
            self.assertEqual(actor.metadata["schema"], p.SCHEMA)
            with self.assertRaisesRegex(ValueError, "external"):
                p.load_np(output/p.FILES[0], {})
            nc = config(operation="native", mode="native_qual", decisions=60, trace_job=output.name)
            producer = dict(job, sources=deepcopy(proof["implementation_sources"]), details=dict(files=result["portable_policy"]))
            with patch.object(p, "_prove", return_value=(None, arrays, manifest, proof, path)), \
                    patch.object(w, "_producer", return_value=producer):
                p.native_policy(nc, fakes.Budget(), supervisor, fakes.bank_fixture())
                for key in proof["implementation_sources"]:
                    value = producer["sources"].pop(key)
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, "exact checkpoint/current"):
                        p.native_policy(nc, fakes.Budget(), supervisor, fakes.bank_fixture())
                    producer["sources"][key] = value
                for key in proof:
                    altered = deepcopy(proof)
                    altered[key] = {"wrong": True}
                    with patch.object(p, "_prove", return_value=(None, arrays, manifest, altered, path)), self.assertRaises(ValueError):
                        p.native_policy(nc, fakes.Budget(), supervisor, fakes.bank_fixture())

    def test_archived_actor_history_is_not_relabelled_as_current_proof(self):
        bank = fakes.bank_fixture() | dict(contact_adoption={})
        c = config()
        target = dict(controller=p.MODE, layout_geometry_id=bank["layout"]["geometry_id"], model_xml_sha256=bank["model_xml_sha256"],
            source_sha256="same_cold_bank", start_ids=[bank["starts"][0]["id"]], task_ids=["task"])
        historical = target | dict(physical_signature_sha256="archived")
        target["physical_signature_sha256"] = "current"
        report = dict(binding=historical, trials=[], training_gate=True, effective_options=[])
        bank["task_qualification"] = report
        nr = dict(task=dict(context=dict(completion_mode="event")), task_id="task", start_id=bank["starts"][0]["id"],
            task_success=True, physical_valid=True, status="TASK_SUCCESS", cold_qpos=bank["starts"][0]["qpos"],
            model_sha256=bank["model_xml_sha256"], horizon_s=12., task_intervals=400, source_preparation_intervals=1250,
            native_intervals=1650, learned_inference=False, policy_inference_calls=0, physical_signature_sha256="archived")
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            base = Path(tmp)
            path = base/c["checkpoint"]
            manifest = checkpoint(path)
            val, nat = base/"validation", base/"native"
            val.mkdir()
            nat.mkdir()
            w._write(val/"validated-bank.json", bank)
            w._write(val/"qualification.json", report)
            w._write(nat/"qualification.json", nr)
            witness = dict(job="native", qualified=True, start_id=nr["start_id"], task_id="task",
                qualification_sha256=w._sha(nat/"qualification.json"))
            manifest["curriculum"].update(jobs=[c["checkpoint_job"]], trained_geometry_ids=[bank["layout"]["geometry_id"]],
                qualification_history=[dict(bank_job=c["bank_job"], binding=historical,
                    qualification_sha256=w._digest(report), native_witnesses=[witness])])
            (path/"manifest.json").write_text(json.dumps(manifest))
            training = dict(contracts=manifest["contracts"], completed_updates=16, RL_transitions=8192,
                BC_attempts=0, teacher_targets=False, imitation=False)
            w._write(base/"result.json", training)
            actor = dict(id=c["checkpoint_job"], output=str(base), config=config(operation="train", mode="gpu_train"),
                details=dict(files={path.name+"/"+n: w._sha(path/n) for n in ("manifest.json", "state.npz")}))
            jobs = {c["checkpoint_job"]: actor,
                c["bank_job"]: dict(output=str(val), config=config(operation="validate", mode="gpu_validate")),
                "native": dict(output=str(nat), config=config(operation="native", mode="native_qual", native_control="positive"),
                    details=dict(files={"qualification.json": witness["qualification_sha256"]}))}
            with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_spec", side_effect=lambda *a: ([], deepcopy(target))), \
                    patch.object(w, "_admission"), patch.object(w, "_native_admission", return_value=[{"epoch": "current"}]), \
                    patch.object(w, "_physical_signature", return_value="archived"), patch.object(w, "_bank_identity"), \
                    patch.object(w, "_qualification", return_value=deepcopy(report)), patch.object(p, "_source_seals", return_value={"epoch": "archived"}), \
                    patch.object(w, "_producer", side_effect=lambda _, identity, *a: jobs[identity]):
                proof = p._prove(c, fakes.Budget(), object(), bank)[3]
                self.assertEqual(proof["target_qualification"]["physical_signature_sha256"], "current")
                self.assertEqual(proof["archived_qualification_bindings"][0]["physical_signature_sha256"], "archived")
                self.assertEqual(proof["current_native_witnesses"], [{"epoch": "current"}])
                for change in (dict(teacher_targets=True), dict(BC_attempts=1), dict(imitation=True), dict(completed_updates=0)):
                    (base/"result.json").write_text(json.dumps(training | change))
                    with self.subTest(change=change), self.assertRaisesRegex(ValueError, "actual teacher-free"):
                        p._prove(c, fakes.Budget(), object(), bank)
                (base/"result.json").write_text(json.dumps(training))
                for key in ("operation", "controller", "phase"):
                    value = actor["config"][key]
                    actor["config"][key] = "initialize_target"
                    with self.subTest(source_key=key), self.assertRaisesRegex(ValueError, "actual target training"):
                        p._prove(c, fakes.Budget(), object(), bank)
                    actor["config"][key] = value

    def test_real_encoder_nn_unload_owner_abi_cadence_and_absolute_channel7(self):
        self.run_nn_owner("unload")

    def test_real_encoder_gaussian_release_owner_detaches_not_physical_claim(self):
        report, calls, b = self.run_nn_owner("release")
        slots = p.observation_layout()
        self.assertEqual(report["policy_sampling"], "frozen_gaussian")
        self.assertEqual(report["policy_sampling_seed"], 0)
        self.assertIn(("detach", fakes.Limb.LEFT_HAND), b.manager.calls)
        self.assertEqual(calls[0][0, slots["hand_active"][0]], 1.)
        self.assertEqual(calls[1][0, slots["hand_active"][0]], 0.)
        self.assertEqual(calls[1][0, slots["separated"][0]], 1.)
        self.assertEqual(calls[1][0, slots["forbidden"][0]], 1.)
        self.assertEqual(calls[1][0, slots["release_time"][0]], 0.)
        self.assertFalse(report["task_success"])
        self.assertFalse(report["physical_valid"])

    def run_nn_owner(self, operation):
        bank, budget = fakes.bank_fixture(), fakes.Budget()
        b = fakes.FakeBackend(budget, bank)
        b.data.qacc = np.zeros(31)
        b.data.qfrc_bias = b.data.qfrc_passive = b.data.qfrc_constraint = np.zeros(31)
        arrays = {k: np.zeros(shape, np.float32) for k, shape in p.ARRAY_SHAPES.items()}
        arrays["actor_b"][[0, 7, 9]] = [.05, 0., .8]
        settings = {}
        if operation == "release":
            arrays["actor_b"][8] = -4.
            arrays["log_std"] = np.full(26, -7., np.float32)
            settings = dict(policy_sampling="frozen_gaussian", policy_sampling_seed=0)
        nn, calls = p._infer(arrays, dict(source_checkpoint={}, target_qualification={}, **settings)), []

        def actor(obs):
            calls.append(obs.copy())
            return nn(obs)

        actor.metadata = nn.metadata
        task = fakes.task_fixture(operation)

        def measure(b, model, data, scene, manager, active_task, groups):
            sample = b.measure(b, model, data, scene, manager, active_task, groups)
            if active_task["operation"] == "release" and not manager.is_attached(fakes.Limb.LEFT_HAND):
                sample = fakes.cleared(sample, 0)
                sample["source_gap_m"][0] = .03
            sample["current_intent"] = {fakes.Limb(l): active_task["source_contacts"][l] for l in p.LIMBS}
            sample["hands"] = {fakes.Limb(l): dict(load_N=sample["loads_N"][i]) for i, l in enumerate(p.LIMBS[:2])}
            sample["native_contacts"] = []
            for i, limb in enumerate(p.LIMBS[2:], 2):
                hold = active_task["source_contacts"][limb]
                rotation = data.geom_xmat[i].reshape(3, 3)
                sample["native_contacts"].append(dict(geom_ids=(model.geom("geom_"+hold).id, i), assembled=True,
                    wrench_contact_frame_on_geom2=np.array([200., 0., 0., 0., 0., 0.]), tangential_speed_m_s=0.,
                    friction_coefficient=scene.region(hold).friction, frame_world_from_contact=rotation[:, [2, 0, 1]],
                    point_world_m=data.geom_xpos[i]-rotation[:, 2]*model.geom(i).size[2]))
                sample["hold_contact_counts"][i, fakes.layout.HOLD_ORDER.index(hold)] = 1
            sample["hold_gaps_m"][:] = .001
            if sample["hand_active_counts"][0] == 0:
                sample["hold_gaps_m"][0] = .03
            return sample

        feedback = []
        def sole(*args):
            feedback.append(args[-1])
            return np.zeros(25), {}

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp, patch.object(native, "_backend", return_value=b), \
                patch.object(native, "_load_bank", return_value=bank), patch.object(native, "_measure", side_effect=measure), \
                patch.object(native, "_allocation", side_effect=lambda *a, **k: b.allocation(*a)), \
                patch.object(native, "_stance_support_torque", side_effect=sole), patch.object(native, "_stance_diagnostics", return_value={}), \
                patch.object(p, "native_policy", return_value=actor):
            # Stop on a fake sensor fault after 201 task intervals, not a real
            # integration. The full 1250 preparation prefix remains unchanged.
            b.fail_step = 1452
            report = native.run(config(operation="native", mode="native_qual", decisions=60, trace_job="e"*32,
                task_list=[task], fixture=bank["fixture"], layout_id="movement_anchor", **settings), budget, tmp, object())
            rows = [json.loads(line) for line in (Path(tmp)/"native-samples.jsonl").read_text().splitlines()]
        self.assertEqual(report["source_preparation_intervals"], 1250)
        self.assertEqual(report["policy_preparation_inference_calls"], 0)
        self.assertEqual(report["policy_inference_calls"], len(calls))
        self.assertEqual(report["policy_abi"], p.ABI)
        self.assertFalse(report["learned_diagnostic"])
        self.assertEqual(len(calls), 3, report["stop_reason"])
        self.assertEqual(budget.actual["policy_decisions"], len(calls))
        self.assertEqual(budget.actual["episodes"], 1)
        self.assertTrue(any(feedback))
        self.assertFalse(any(feedback[:1250]))
        slots = p.observation_layout()
        np.testing.assert_allclose([x[0, slots["age"][0]] for x in calls], [0., .2, .4])
        if operation == "unload":
            np.testing.assert_allclose([x[0, slots["commands"][0]+7] for x in calls], [1., .9, .8], atol=1e-6)
        task_rows = [r for r in rows if r["stage"] == "task"]
        self.assertEqual(len(task_rows[0]["action"]), 10)
        self.assertGreater(task_rows[0]["action"][9], .5)
        np.testing.assert_array_equal(calls[0][0, slice(*slots["plan_valid"])], [0., 0.])
        np.testing.assert_array_equal(calls[1][0, slice(*slots["plan_valid"])], [1., 1.])
        return report, calls, b

    def test_sampling_normalization_inference_only_and_absent_bytes(self):
        s = object.__new__(v2.Supervisor)
        s.rules = dict(v2.POLICY)
        s._normalizer = object.__new__(v2.base.contract.Supervisor)
        s._normalizer.rules = s.rules
        base = s.validate_config(config())
        self.assertNotIn("policy_sampling", base)
        self.assertNotIn("policy_sampling_seed", base)
        original_bytes = json.dumps(base, sort_keys=True).encode()
        for operation, mode, nworld, decisions in (("export", "pose_opt", 1, 0), ("native", "native_qual", 1, 60),
                ("evaluate", "gpu_eval", 6, 600)):
            request = config(operation=operation, mode=mode, nworld=nworld, decisions=decisions,
                **({"trace_job": "c"*32} if operation == "native" else {}))
            for seed in (0, 1, 2, 0xffffffff):
                c = s.validate_config(request | dict(policy_sampling="frozen_gaussian", policy_sampling_seed=seed))
                self.assertEqual(s.validate_config(c), c)
                self.assertEqual(c["seed"], 0)
                self.assertEqual(s.quota(c), s.quota(s.validate_config(request)))
            for bad in (-1, True, 1., "1", None, 0x100000000):
                with self.subTest(operation=operation, seed=bad), self.assertRaises(ValueError):
                    s.validate_config(request | dict(policy_sampling="frozen_gaussian", policy_sampling_seed=bad))
            for invalid in (dict(policy_sampling="noise"), dict(policy_sampling_seed=0), dict(policy_sampling="frozen_gaussian")):
                with self.assertRaises(ValueError):
                    s.validate_config(request | invalid)
        for op in ("train", "validate", "author", "initialize_target", "select"):
            with self.assertRaisesRegex(ValueError, "inference-only"):
                s.validate_config(config(operation=op, policy_sampling="mean"))
        for control in ("zero", "positive"):
            with self.assertRaisesRegex(ValueError, "inference-only"):
                native.run(config(operation="native", mode="native_qual", native_control=control,
                    policy_sampling="frozen_gaussian", policy_sampling_seed=0), fakes.Budget(), "/unused", object())
        with self.assertRaisesRegex(ValueError, "environment seed remains 0"):
            s.validate_config(config(seed=1, policy_sampling="frozen_gaussian", policy_sampling_seed=0))
        self.assertEqual(json.dumps(s.validate_config(config()), sort_keys=True).encode(), original_bytes)

    def test_numpy_gaussian_exact_latent_replay_current_observation_and_sealed_logstd(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp)/"checkpoint"
            checkpoint(path)
            pins = {n: w._sha(path/n) for n in ("manifest.json", "state.npz")}
            settings = dict(policy_sampling="frozen_gaussian", policy_sampling_seed=2)
            actor, arrays, _ = p.from_numeric_checkpoint(path, pins=pins, **settings)
            with np.load(path/"state.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(arrays["log_std"], archive["leaf_0008"])
            self.assertFalse(arrays["log_std"].flags.writeable)
            obs = np.zeros((1, 636), np.float32)
            mean, log_std = actor.distribution(obs)
            noise = np.random.Generator(np.random.PCG64(2)).standard_normal(mean.shape, dtype=np.float32)
            expected = np.tanh(mean+np.exp(log_std)*noise)
            expected[:, 10:] = 0.
            np.testing.assert_array_equal(actor(obs), expected)
            replay = p._infer(arrays, settings)
            np.testing.assert_array_equal(replay(obs), expected)
            other = p._infer(arrays, settings | dict(policy_sampling_seed=1))
            self.assertFalse(np.array_equal(other(obs), expected))
            before = {k: v.copy() for k, v in arrays.items()}
            for _ in range(3):
                actor(obs+1.)
            self.assertEqual(actor.calls, 4)
            for k in before:
                np.testing.assert_array_equal(arrays[k], before[k])
            extreme = arrays | dict(log_std=np.linspace(-9., 2., 26, dtype=np.float32))
            mu, logs = p._infer(extreme, settings).distribution(obs)
            np.testing.assert_array_equal(logs[0], np.clip(extreme["log_std"], -7., .5))
            for value in (np.zeros(10, np.float32), np.full(26, np.nan, np.float32), np.zeros(26, np.float64)):
                with self.assertRaises(ValueError):
                    p._infer(arrays | dict(log_std=value), settings)

    def test_real_manager_detach_equality_drift_and_release_observation_fields(self):
        # Real GraspManager methods over inert model/data, no engine or integration.
        grasp = __import__(fakes.task_api.__package__+".grasp", fromlist=["GraspManager"])
        f = observation_fixture("release")
        manager = object.__new__(grasp.GraspManager)
        manager.model, manager.data, manager.scene = f.model, f.data, f.scene
        manager.model.neq = 8
        manager._fatigue_enabled = False
        manager._fatigue = {fakes.Limb(l): S(stamina=1.) for l in p.LIMBS[:2]}
        manager.capture_events = []
        manager._constraints = {i: grasp.GraspAttachment(fakes.Limb(l), f.scene.region(l.lower()), i, "grasp_"+l)
            for i, l in enumerate(p.LIMBS[:2])}
        manager._attachments = {a.limb: a for a in manager._constraints.values()}
        manager.data.eq_active = np.r_[True, True, np.zeros(6, bool)]
        # Constraint shape/type verification has separate tests; live-state registry
        # reads and detach are the unmodified real owner, not a fake manager.
        manager._validate_constraint = Mock()
        f.manager = manager
        encode(f)
        self.assertTrue(native.grip_lifecycle(manager, f.scene, f.task, -.6, False, .1))
        self.assertFalse(manager.data.eq_active[0])
        self.assertFalse(manager.is_attached(fakes.Limb.LEFT_HAND))
        with self.assertRaisesRegex(ValueError, "equality/manager"):
            encode(f)
        f.sample["hand_active_counts"][0] = f.sample["hand_rows"][0] = 0
        f.sample["hands"][fakes.Limb.LEFT_HAND]["load_N"] = 0.
        f.sample["hold_gaps_m"][0] = .03
        f.state["separated"][0] = f.state["forbidden"][0, 0] = True
        f.state["release_ticks"][0] = 0
        obs = encode(f)
        self.assertEqual(obs[p.observation_layout()["hand_active"][0]], 0.)
        manager.data.eq_active[0] = True
        with self.assertRaises(grasp.AttachmentStateError):
            encode(f)

    def test_gaussian_export_load_metadata_pins_and_no_mean_relabel(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            base = Path(tmp)
            path, output = base/"checkpoint", base/("e"*32)
            output.mkdir()
            manifest = checkpoint(path)
            settings = dict(policy_sampling="frozen_gaussian", policy_sampling_seed=1)
            _, arrays, _ = p.from_numeric_checkpoint(path, pins={n: w._sha(path/n) for n in
                ("manifest.json", "state.npz")}, **settings)
            c = config(**settings)
            job = dict(id=output.name, output=str(output), config=c, quota=imp.ZERO, authorization_sha256="a"*64)
            supervisor = S(directory=base, authorization_id=imp.AUTH_ID, worker_module=imp.WORKER,
                rules=dict(schema="research_local_v2", authorization_id=imp.AUTH_ID, worker_module=imp.WORKER, approval=dict(approved=True)),
                _authorization_sha256="a"*64, get=lambda _: job | dict(state="running"), integrity=Mock())
            budget = S(job=job, actual=dict(imp.ZERO), check=Mock())
            proof = dict(source_checkpoint=dict(job=c["checkpoint_job"], checkpoint=c["checkpoint"]),
                implementation_sources={**w._physical_sources(), "scripts/contact_task_target_policy.py": w._sha(Path(p.__file__)),
                    "scripts/contact_task_policy.py": w._sha(Path(old.policy.__file__))})
            parity = dict(reference="actual_CPU_g.infer_target10", observations=9,
                distribution_parameters=dict(reference="actual_CPU_g.actor_critic_normalize"))
            with patch.object(p, "_prove", return_value=(None, arrays, manifest, proof, path)), \
                    patch.object(p, "_cpu_restore", return_value=parity):
                receipt = p.export(c, budget, output, supervisor)
            pins = receipt["portable_policy"]
            actor = p.load_np(output/p.FILES[0], pins)
            self.assertEqual(actor.calls, 0)
            self.assertEqual(actor.metadata["schema"], p.GAUSSIAN_SCHEMA)
            self.assertEqual(actor.metadata["distribution"], p.DISTRIBUTION)
            np.testing.assert_array_equal(actor.arrays["log_std"], arrays["log_std"])
            nc = c | dict(operation="native", mode="native_qual", trace_job=job["id"], decisions=60)
            producer = job | dict(sources=proof["implementation_sources"], details=dict(files=pins))
            with patch.object(p, "_prove", return_value=(None, arrays, manifest, proof, path)), \
                    patch.object(w, "_producer", return_value=producer):
                self.assertEqual(p.native_policy(nc, budget, supervisor, fakes.bank_fixture()).calls, 0)
                with self.assertRaises(ValueError):
                    p.native_policy(nc | dict(policy_sampling_seed=2), budget, supervisor, fakes.bank_fixture())
            packet = actor.metadata
            for change in (dict(schema=p.SCHEMA), dict(distribution={}), dict(policy_sampling="mean"),
                    dict(learned_log_std=[0.]*26), dict(implementation_sources={})):
                (output/p.FILES[1]).unlink()
                w._write(output/p.FILES[1], packet | change)
                changed = pins | {p.FILES[1]: w._sha(output/p.FILES[1])}
                with self.subTest(change=change), self.assertRaises(ValueError):
                    p.load_np(output/p.FILES[0], changed)

    def test_old_mean_portable_epoch_is_readable_but_not_current_native_export(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp)/"checkpoint"
            manifest = checkpoint(path)
            _, arrays, _ = restore(path)
            output = Path(tmp)
            with (output/p.FILES[0]).open("xb") as stream:
                np.savez(stream, **arrays)
            sources = w._physical_sources() | imp.REVIEWED_NATIVE_TARGET_BRIDGES | {
                "scripts/contact_task_target_policy.py": p.MEAN_ADAPTER_SOURCE,
                "scripts/contact_task_policy.py": w._sha(Path(old.policy.__file__))}
            packet = dict(schema=p.SCHEMA, abi=p.ABI, source_manifest=manifest, implementation_sources=sources,
                arrays={k: list(v) for k, v in p.ARRAY_SHAPES.items()}, portable_policy_sha256=w._sha(output/p.FILES[0]),
                deterministic=True, stats_adaptation=False, optimizer_updates=0, BC_attempts=0, frame_replay=False,
                cpu_parity=dict(reference="actual_CPU_g.infer_target10"))
            w._write(output/p.FILES[1], packet)
            pins = {n: w._sha(output/n) for n in p.FILES}
            self.assertEqual(p.load_np(output/p.FILES[0], pins).metadata, packet)
            packet["implementation_sources"]["scripts/contact_task_native.py"] = "f"*64
            (output/p.FILES[1]).unlink()
            w._write(output/p.FILES[1], packet)
            with self.assertRaisesRegex(ValueError, "ABI/source/frozen"):
                p.load_np(output/p.FILES[0], pins | {p.FILES[1]: w._sha(output/p.FILES[1])})

    def test_pre_release_prior_is_explicit_inference_comparator_not_training_exposure(self):
        bank = fakes.bank_fixture()
        spec = dict(controller=p.MODE, layout_geometry_id=bank["layout"]["geometry_id"], physical_signature_sha256="current",
            model_xml_sha256=bank["model_xml_sha256"], source_sha256="same_cold_sources", start_ids=["cold"], task_ids=["release"])
        historical = spec | dict(physical_signature_sha256="archived", task_ids=["unload"])
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp)/"checkpoint"
            manifest = checkpoint(path)
            manifest["curriculum"].update(qualification_history=[dict(binding=historical)], trained_geometry_ids=[])
            (path/"manifest.json").write_text(json.dumps(manifest))
            job = dict(output=tmp, id="a"*32, config=dict(operation="train", mode="gpu_train"))
            supervisor = S(authorization_id=imp.AUTH_ID, get=lambda _: job)
            c = config(operation="evaluate", mode="gpu_eval", prior_job=job["id"], prior_checkpoint="checkpoint")
            with patch.object(w, "_producer", return_value=job), patch.object(w, "_checkpoint", return_value=(path, manifest)), \
                    patch.object(p, "_source_seals", return_value={"exact_epoch": "archived"}), \
                    patch.object(w, "_physical_signature", return_value="archived"):
                with self.assertRaisesRegex(ValueError, "lacks this permitted"):
                    w._prior_checkpoint(c, supervisor, bank, spec)
                for sampling in (dict(policy_sampling="mean"), dict(policy_sampling="frozen_gaussian", policy_sampling_seed=0)):
                    prior = w._prior_checkpoint(c | sampling, supervisor, bank, spec)
                    self.assertFalse(prior["comparison"]["task_training_exposure_claimed"])
                    self.assertTrue(prior["comparison"]["current_task_qualification_required"])
                    for key in ("controller", "layout_geometry_id", "source_sha256", "start_ids", "model_xml_sha256"):
                        with self.subTest(key=key), self.assertRaises(ValueError):
                            w._prior_checkpoint(c | sampling, supervisor, bank, spec | {key: "wrong"})
                with patch.object(p, "_source_seals", side_effect=ValueError("Unreviewed source")), self.assertRaisesRegex(ValueError, "Unreviewed"):
                    w._prior_checkpoint(c | dict(policy_sampling="mean"), supervisor, bank, spec)


class CpuTests(unittest.TestCase):
    setUpClass = classmethod(old.CpuParityTests.setUpClass.__func__)

    def setUp(self):
        old.CpuParityTests.setUp(self)
        # patch.dict(sys.modules) in CPU restore tests must not strand a cached
        # private contract whose package was first created inside that scope.
        w._pure.cache_clear()
        w._pure()

    def test_actual_target10_cpu_restore_and_numpy_actor_parity(self):
        spec = importlib.util.spec_from_file_location("_new_target_test_learning", ROOT/"src/boulder_v1/gpu_learning.py")
        g = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: g}):
            spec.loader.exec_module(g)
            cfg = g.PPOConfig(**w._ppo_profile(10))
            learner = g.init_learner(636, seed=93, config=cfg)
            import jax.numpy as jp
            learner = learner._replace(stats=g.ObsStats(jp.asarray(4., jp.float32), jp.linspace(-.5, .5, 636), jp.linspace(0., 5., 636)))
            learner = learner._replace(params=learner.params | dict(log_std=jp.linspace(-9., 2., 26)))
            before = [np.asarray(x).copy() for x in self.jax.tree.leaves(learner)]
            with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
                path = Path(tmp)/"checkpoint"
                manifest = g.save_checkpoint(path, learner, config=cfg, contracts=contract(),
                    curriculum=dict(stage=w.FAMILY, teacher_free=True))
                actor, arrays, _ = restore(path)
                parity = p._cpu_restore(path, manifest, arrays)
                self.assertLessEqual(parity["max_absolute_error"], 2e-6)
                obs = np.random.default_rng(23).normal(size=(2, 3, 636)).astype(np.float32)
                for count in (0., 1., 4.):
                    values = arrays | dict(stats_count=np.array(count, np.float32))
                    reference = learner._replace(stats=learner.stats._replace(count=jp.array(count, jp.float32)))
                    np.testing.assert_allclose(p._infer(values, {})(obs), g.infer(reference, obs, config=cfg), rtol=2e-5, atol=2e-6)
                self.assertGreater(np.max(np.abs(actor(obs)[..., 9])), 0.)
                np.testing.assert_array_equal(actor(obs)[..., 10:], 0.)
                gaussian, values, _ = p.from_numeric_checkpoint(path,
                    pins={n: w._sha(path/n) for n in ("manifest.json", "state.npz")},
                    policy_sampling="frozen_gaussian", policy_sampling_seed=0)
                proof = p._cpu_restore(path, manifest, values)
                self.assertTrue(proof["distribution_parameters"]["learned_log_std_exact"])
                self.assertFalse(proof["distribution_parameters"]["prng_bitwise_equivalence"])
                expected = g.actor_critic(learner.params, g.normalize(learner.stats, obs), cfg.actor_mean_bound)
                for a, b in zip(gaussian.distribution(obs), expected[:2]):
                    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
            for a, b in zip(before, self.jax.tree.leaves(learner)):
                np.testing.assert_array_equal(a, b)

    def test_worker_distribution_explicit_key_replay_and_no_dead_world_draws(self):
        import jax.numpy as jp
        spec = importlib.util.spec_from_file_location("_gaussian_test_learning", ROOT/"src/boulder_v1/gpu_learning.py")
        g = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: g}):
            spec.loader.exec_module(g)
            cfg = g.PPOConfig(**w._ppo_profile(10))
            learner = g.init_learner(636, seed=93, config=cfg)
            before = [np.asarray(x).copy() for x in self.jax.tree.leaves(learner)]
            b = S(jax=self.jax, jp=jp, g=g)
            state = S(obs=jp.arange(3*636, dtype=jp.float32).reshape(3, 636)/1000., done=jp.array([False]*3))
            sequences = []
            for seed in (0, 1, 2):
                policy = w._frozen_policy(b, learner, cfg, seed, 3)
                replay = w._frozen_policy(b, learner, cfg, seed, 3)
                key, draw = self.jax.random.split(self.jax.random.PRNGKey(seed))
                expected = self.jax.vmap(lambda obs, world: g.infer(learner, obs, config=cfg,
                    key=self.jax.random.fold_in(draw, world)))(state.obs, jp.arange(3))
                first = np.asarray(policy(state))
                np.testing.assert_allclose(first, expected, atol=1e-7)
                np.testing.assert_array_equal(first, replay(state))
                np.testing.assert_array_equal(first[:, 10:], 0.)
                state.done = jp.array([False, True, False])
                second = np.asarray(policy(state))
                np.testing.assert_array_equal(second, replay(state))
                np.testing.assert_array_equal(second[1], 0.)
                self.assertEqual(policy.sampling_metadata["world_actor_calls"], [2, 1, 2])
                self.assertEqual(policy.sampling_metadata["sampled_world_actions"], 5)
                frozen_key = policy.sampling_metadata["final_prng_key"][:]
                state.done = jp.ones(3, bool)
                np.testing.assert_array_equal(policy(state), 0.)
                self.assertEqual(policy.sampling_metadata["final_prng_key"], frozen_key)
                self.assertEqual(policy.sampling_metadata["decision_calls"], 2)
                state.done = jp.zeros(3, bool)
                sequences.append(first)
            self.assertFalse(np.array_equal(sequences[0], sequences[1]))
            for a, b in zip(before, self.jax.tree.leaves(learner)):
                np.testing.assert_array_equal(a, b)

    def test_worker_fake_evaluation_cadence_retains_failures_and_baselines(self):
        import jax.numpy as jp
        from tests import test_contact_task_worker as wf
        bank, task = fakes.bank_fixture(), w._pure().task.validate_task(fakes.task_fixture("release"))
        with patch.object(w, "_bank_identity", return_value=dict(nq=32, nv=31, nu=25, neq=8)):
            env = wf.FakeEnv(6, bank, [task], controller=p.MODE)
        env.terminal_ticks, env.terminal_failure = np.array([10, 110, 210, 210, 210, 210]), 13
        spec = importlib.util.spec_from_file_location("_eval_test_learning", ROOT/"src/boulder_v1/gpu_learning.py")
        g = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: g}):
            spec.loader.exec_module(g)
            cfg = g.PPOConfig(**w._ppo_profile(10))
            learner = g.init_learner(636, config=cfg)
            backend = S(jp=jp, g=g, jax=S(jit=lambda f: f, vmap=self.jax.vmap, random=self.jax.random,
                tree=self.jax.tree, block_until_ready=lambda x: x))
            initial = w._initial(backend, env, 0)
            policy = w._frozen_policy(backend, learner, cfg, 0, 6)
            budget = S(check=Mock(), actual=dict(policy_decisions=0), job=dict(quota=dict(policy_decisions=10000)))
            budget.charge = lambda key, n: budget.actual.update({key: budget.actual[key]+n})
            c = config(operation="evaluate", mode="gpu_eval", policy_sampling="frozen_gaussian", policy_sampling_seed=0)
            binding = dict(layout_geometry_id="geom", physical_signature_sha256="physical", model_xml_sha256="xml")
            positive = lambda s: np.broadcast_to(np.r_[np.full(10, .1), np.zeros(16)], (6, 26))
            with patch.object(w, "_headroom", return_value=True), patch.object(w, "_positive", return_value=positive):
                trials, _ = w._trials(backend, env, c, binding, budget, dict(ppo=policy))
            self.assertEqual(set(trials), {"zero", "positive", "ppo"})
            self.assertEqual(policy.sampling_metadata["world_actor_calls"], [1, 2, 3, 3, 3, 3])
            self.assertEqual(policy.sampling_metadata["decision_calls"], 3)
            self.assertEqual(trials["ppo"]["status"]["actual_inner_steps"], 21)
            self.assertEqual(len(trials["ppo"]["metrics"]), 6)
            for arm in trials:
                self.assertTrue(all(r["failure"] == 13 and not r["task_success"] for r in trials[arm]["metrics"]))
                self.assertEqual([r["match_signature"] for r in trials[arm]["metrics"]],
                    [r["match_signature"] for r in trials["zero"]["metrics"]])
            self.assertTrue(all("policy_sampling" not in r for r in trials["positive"]["metrics"]))
            self.assertEqual(trials["ppo"]["metrics"][0]["policy_sampling"], "frozen_gaussian")

    def test_all636_match_actual_gpu_observe_bodies_for_moving_hand_states(self):
        import jax.numpy as jp
        namespace = dict(jax=self.jax, jp=jp, task_features=fakes.task_api.task_features)
        for name, cls, methods in (("gpu_env", "GpuClimbingEnv", {"_observe"}),
                ("gpu_contact_task_env", "GpuContactTaskEnv", {"_observe", "_support_parts"})):
            tree = ast.parse((ROOT/"src/boulder_v1"/(name+".py")).read_text())
            original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
            body = [deepcopy(n) for n in original.body if isinstance(n, ast.FunctionDef) and n.name in methods]
            module = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name=cls, bases=[], keywords=[], body=body, decorator_list=[])], type_ignores=[]))
            exec(compile(module, name+"_actual_observation", "exec"), namespace)
        for op, limb, detached, landed in (("rest", "LEFT_HAND", False, False), ("prepare", "RIGHT_HAND", False, False),
                ("unload", "LEFT_HAND", False, False), ("release", "LEFT_HAND", True, False), ("transfer", "RIGHT_HAND", False, True)):
            with self.subTest(op=op, limb=limb):
                f = observation_fixture(op, limb, detached=detached, landed=landed)
                e, s, m = namespace["GpuContactTaskEnv"](), f.state, f.state["evidence"]
                e.nworld, e.holds, e.task, e.dt, e.grip_capacity = 1, fakes.layout.HOLD_ORDER, "contact_task", .002, 850.
                e.effectors, e.effector_geoms, e.root_body = jp.arange(4), jp.arange(4), 1
                e.gear, e.ranges = jp.array(f.model.actuator_gear[:, 0]), jp.array(f.model.jnt_range)
                e.hold_sites = jp.array([np.arange(4, 12)]*2+[np.arange(12, 20)]*2)
                e.profile = jp.array([v for k, v in f.profile.to_dict().items() if k not in ("name", "power_scale")])
                e.quality, e.hold_friction = jp.array([r.grip_quality for r in f.scene.contact_regions]), jp.array([r.friction for r in f.scene.contact_regions])
                e.upper_mask = jp.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in fakes.posture.MOTOR_NAMES])
                e._bank_qpos = jp.array([f.pose["qpos"]])
                e.task_data = fakes.task_api.task_arrays([f.task], f.bank["fixture_metadata"]["scene"], e.holds, xp=jp)
                e._gap = lambda data, contacts: jp.array(f.sample["hold_gaps_m"])[jp.arange(4)[None], jp.maximum(contacts, 0)]
                endpoint = S(qpos=jp.array(f.data.qpos[None]), qvel=jp.array(f.data.qvel[None]), qfrc_actuator=jp.array(f.data.qfrc_actuator[None]),
                    site_xpos=jp.array(f.all_sites[None]), geom_xpos=jp.array(f.data.geom_xpos[None]),
                    geom_xmat=jp.array(f.data.geom_xmat.reshape(1, 12, 3, 3)), subtree_com=jp.array(f.data.subtree_com[None]))
                hand_ids = [e.holds.index(f.manager.attachments[fakes.Limb(l)].region.id) if fakes.Limb(l) in f.manager.attachments else -1 for l in p.LIMBS[:2]]
                force, slip, utilization = np.zeros((2, 8)), np.zeros((2, 8)), np.zeros((2, 8))
                for foot, fn in enumerate((100., 150.)):
                    h = e.holds.index(f.task["source_contacts"][p.LIMBS[foot+2]])
                    force[foot, h], slip[foot, h], utilization[foot, h] = fn, .002+foot*.001, .5/(.8*fn)
                patch_data = np.array([[.8, .75, -1., 1., 0., 1., 0., 1.], [-.8, .75, -1., 1., 0., 1., 0., 1.]])
                measurement = S(hand_hold=jp.array([hand_ids]), hand_load=jp.array([[f.sample["hands"][fakes.Limb(l)]["load_N"] for l in p.LIMBS[:2]]]),
                    hand_active=jp.array(f.sample["hand_active_counts"][None]), hand_rows=jp.array(f.sample["hand_rows"][None]),
                    foot_force=jp.array(force[None]), foot_slip=jp.array(slip[None]), foot_utilization=jp.array(utilization[None]),
                    contacts=jp.array(f.sample["hold_contact_counts"][None]), foot_patch=jp.array(patch_data[None]), external_world=jp.zeros((1, 4, 3)))
                metrics = {k: jp.array([m[k]]) for k in ("force_ratios", "task_window_s", "force_baseline_available", "source_window_s", "separation_window_s", "target_reference_feasible")}
                metrics.update(phase=jp.array([m["phase_index"]]), feedforward_Nm=jp.array(s["feedforward"][None]),
                    low_valid=jp.array([s["plan_valid"][0]]), high_valid=jp.array([s["plan_valid"][1]]),
                    root_goal_delta_m=jp.array([np.array(f.task["root_region"]["center_m3"])-f.data.qpos[:3]]),
                    root_half_size_m=e.task_data["root_region_sizes"], root_region_required=jp.array([True]))
                values = {k: jp.array([s[k]]) for k in ("reference", "rate", "previous_action", "assigned", "goals", "admitted", "separated", "support_ticks", "ready_ticks", "ticks", "forbidden", "release_ticks", "skill_complete", "commands")}
                values.update(obs=jp.zeros((1, 636)), moving=e.task_data["moving_codes"], stamina=jp.array([[.93, .87]]), metrics=metrics, start_index=jp.array([0]))
                state = namedtuple("ObservationOnlyState", values)(**values)
                expected = np.asarray(e._observe(state, endpoint, measurement).obs)[0]
                np.testing.assert_allclose(encode(f), expected, atol=2e-6, rtol=2e-6)

    def test_dynamic_hand_release_clocks_and_reference_match_actual_jax_transition_prefix(self):
        import jax.numpy as jp
        tree = ast.parse((ROOT/"src/boulder_v1/gpu_contact_task_env.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GpuContactTaskEnv")
        names = {"_native_transition", "_support_parts", "_sample_valid", "_stable", "_root_region", "_target_endpoint_feasible"}
        methods = [deepcopy(n) for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
        transition = next(n for n in methods if n.name == "_native_transition")
        # Execute the actual observation-clock/goal prefix, stopping before
        # unrelated torque/reward integrals. No engine or environment instance.
        stop = next(i for i, n in enumerate(transition.body) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "p" for t in n.targets))
        transition.body = transition.body[:stop]+ast.parse("return locals()").body
        module = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="Reference", bases=[], keywords=[],
            body=methods, decorator_list=[])], type_ignores=[]))
        namespace = dict(jax=self.jax, jp=jp, contact_task_endpoint=fakes.posture.contact_task_endpoint)
        exec(compile(module, "actual_jax_release_clock_prefix", "exec"), namespace)
        for limb in p.LIMBS[:2]:
            f = observation_fixture("release", limb)
            f.task["root_region"] = None
            e = namespace["Reference"]()
            e.nworld, e.dt, e._preparing, e.grip_capacity, e.horizon_ticks = 1, .002, False, 850., 6000
            e.quality = jp.ones(8)
            e.tasks, e.root_body, e.motor_names = [f.task], 1, list(fakes.posture.MOTOR_NAMES)
            e.ranges = jp.array(f.model.jnt_range)
            e.task_data = fakes.task_api.task_arrays([f.task], f.bank["fixture_metadata"]["scene"], fakes.layout.HOLD_ORDER, xp=jp)
            e.hold_sites = jp.array([np.arange(4, 12)]*2+[np.arange(12, 20)]*2)
            e.effectors = jp.arange(4)
            e._bank_qpos = jp.array([f.pose["qpos"]])
            frames = f.data.frames
            e.cold_frames = {k: jp.array([v]) for k, v in zip(
                ("hand_points", "hand_normals", "foot_points", "foot_rotations"), frames)}
            e.target_rotations = jp.array([fakes.layout.canonical_geometry(f.scene.region(f.task["target_hold"])).foot_frame.rotation])
            e._geometry_distances = lambda *args: (jp.zeros(1), jp.zeros(1))
            e._gap = lambda data, ids: data.gaps[jp.arange(1)[:, None], jp.arange(4)[None], jp.maximum(ids, 0)]
            state = p.observation_state(f.task, f.bank, dict(root_position=f.data.qpos[:3], target_reference_feasible=False))
            moving = p.LIMBS.index(limb)
            old_evidence = {}

            def physical(sample, tick):
                angle = .003*tick
                rotation = np.array([[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
                qpos = np.array(f.pose["qpos"])
                qpos[:3] += [.0001*tick, -.0002*tick, .0001*tick]
                gaps = np.full((1, 4, 8), .1)
                for i, l in enumerate(p.LIMBS):
                    gaps[0, i, fakes.layout.HOLD_ORDER.index(f.task["source_contacts"][l])] = sample["source_gap_m"][i]
                return S(qpos=jp.array([qpos]), qvel=jp.zeros((1, 31)), xmat=jp.array([[np.eye(3), rotation]]),
                    qfrc_actuator=jp.zeros((1, 31)), site_xpos=jp.array([f.all_sites]), gaps=jp.array(gaps))

            def measured(sample):
                force = np.zeros((1, 2, 8))
                for i, l in enumerate(p.LIMBS[2:]):
                    force[0, i, fakes.layout.HOLD_ORDER.index(f.task["source_contacts"][l])] = sample["loads_N"][i+2]
                ids = [fakes.layout.HOLD_ORDER.index(f.task["source_contacts"][l]) if sample["hand_active_counts"][i] else -1
                    for i, l in enumerate(p.LIMBS[:2])]
                return S(hand_hold=jp.array([ids]), hand_load=jp.array([sample["loads_N"][:2]]),
                    hand_active=jp.array([sample["hand_active_counts"]]), hand_rows=jp.array([sample["hand_rows"]]),
                    foot_force=jp.array(force), foot_slip=jp.zeros((1, 2, 8)), sole_normal_load=jp.array([sample["sole_loads_N"]]),
                    external_world=jp.array([np.c_[np.zeros((4, 2)), sample["resultant_N"]]]),
                    assembled_contacts=jp.array([sample["assembled_counts"]]), bad_contact=jp.array([False]), overflow=jp.array([False]))

            for tick, stage in enumerate(("attached", "offload", "no_gap", "one_epoch", "released", "unstable", "released", "released")):
                a = fakes.sample_fixture(f.task)
                a["source_gap_m"][:2] = .001
                if stage == "offload":
                    a["loads_N"][moving] *= .4
                if stage not in ("attached", "offload"):
                    a = fakes.cleared(a, moving)
                    a["source_gap_m"][moving] = .0001 if stage == "no_gap" else .03
                z = deepcopy(a)
                if stage == "one_epoch":
                    a["assembled_counts"][moving] = a["collision_counts"][moving] = 1
                for sample in (a, z):
                    sample["current_intent"] = {fakes.Limb(l): f.task["source_contacts"][l] for l in p.LIMBS}
                pre, end = physical(a, tick), physical(z, tick+1)
                if stage == "unstable":
                    pre.qvel = end.qvel = jp.full((1, 31), .2)
                reference = jp.array([np.asarray(f.pose["qpos"])[7:]+tick*.0001])
                old = dict(intervals=jp.array([state["intervals"]]), source_separated=jp.array([bool(state["separated"][moving])]),
                    source_ticks=jp.array([state["evidence"]["source_ticks"]]), task_ticks=jp.array([state["evidence"]["task_ticks"]]),
                    separation_samples=jp.array([state["evidence"]["separation_samples"]]), landing_samples=jp.zeros(1, int),
                    force_baseline_N=jp.array([state["evidence"]["force_baseline_N"]]))
                previous = S(metrics=old, moving=jp.array([moving]), source=e.task_data["source_ids"], goals=e.task_data["target_ids"],
                    start_index=jp.zeros(1, int), ready_previous=jp.array([state["ready_previous"]]),
                    ready_ticks=jp.array([state["ready_ticks"]]), reference=reference)
                current = S(data=end, reference=reference+.0002, stamina=jp.ones((1, 2)), failure=jp.zeros(1, int),
                    ticks=jp.array([tick+1]), operational_abort=jp.zeros(1, bool))
                actual = e._native_transition(previous, current, pre, measured(a), end, measured(z))
                for sample, data, ref in ((a, pre, reference), (z, end, current.reference)):
                    rotation = np.asarray(data.xmat)[0, 1]
                    query = fakes.posture.contact_task_endpoint(np.asarray(data.qpos)[0, :3], rotation, np.asarray(ref)[0], moving,
                        *frames, np.asarray(e.task_data["target_positions"])[0], np.asarray(e.task_data["target_normals"])[0],
                        np.asarray(e.target_rotations)[0], f.model.jnt_range, e.motor_names, xp=np)
                    sample.update(root_position=np.asarray(data.qpos)[0, :3], target_reference_feasible=bool(query.valid and query.valid_fraction == 1.))
                evidence = native.update_evidence(f.task, old_evidence, a, z, stage != "unstable")
                state = p.advance_observation_state(state, f.task, a, z, evidence, fakes.layout.HOLD_ORDER)
                old_evidence = evidence
                self.assertEqual(state["ready_ticks"], int(actual["ready_ticks"][0]))
                self.assertEqual(bool(state["separated"][moving]), bool(actual["separated"][0]))
                for key, ref in (("force_ratios", "ratios"), ("source_ticks", "source_ticks"), ("task_ticks", "task_ticks"),
                        ("separation_samples", "separation_samples"), ("phase_index", "phase"),
                        ("target_reference_feasible", "feasible")):
                    np.testing.assert_allclose(state["evidence"][key], np.asarray(actual[ref])[0], rtol=2e-6, atol=2e-6,
                        err_msg=limb+" "+stage+" "+key)


if __name__ == "__main__":
    unittest.main()
