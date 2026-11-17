"""NumPy/fake proofs and actual CPU JAX inference parity. No accounts/physics.

JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    .venv/bin/python -B -m unittest tests.test_contact_task_policy
"""
import ast
import builtins
from collections import namedtuple
from copy import deepcopy
import importlib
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
from unittest.mock import patch
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import contact_task_policy as policy
from scripts import contact_task_worker as worker
from tests import test_contact_task_native as fixtures

IMPORT = builtins.__import__


def fenced(name, *args, **kwargs):
    if name.split(".")[0] in ("mujoco", "warp", "torch", "boulder_v1", "OpenGL") or name.startswith("jax_plugins."):
        raise AssertionError("No physical engine/public package/plugin: " + name)
    return IMPORT(name, *args, **kwargs)


def contract():
    bank = fixtures.bank_fixture()
    return dict(model_abi=dict(family=policy.FAMILY, nq=32, nv=31, nu=25, neq=8),
        observation=dict(id=policy.OBSERVATION, size=636, hold_slots=8,
            task_feature_names=list(fixtures.task_api.FEATURE_NAMES), layout=policy.observation_layout()),
        action=dict(id=policy.ABI, interface="task_space", size=26, active_actions=9,
            environment_size=9, inactive_carrier="exact_zero"), profile="baseline",
        environment=dict(controller=policy.controller_descriptor(), physical_profile=bank["physical_parameters"],
            network_contract=dict(model_abi=dict(nq=32, nv=31, nu=25, neq=8), physical_profile=bank["physical_parameters"],
                hold_slots=8, source_supports=4, prospective_targets=4, task_schema="contact_task_v1",
                goal_schema="actual_compiled_canonical_END_frames_v1"), reward_spec=policy.reward_descriptor(),
            backend_contract=worker._backend_contract(),
            layout_registry_sha256=worker._sha(worker._pure().layout.CONTRACT), contact_policy=worker.CONTACT_POLICY,
            horizon_s=12., inner_period_s=.02, physics_timestep_s=.002, policy_period_s=.2))


def numeric_checkpoint(path, *, mutate=None):
    path.mkdir()
    values = {name: np.zeros(spec["shape"], spec["dtype"]) for name, spec in policy.numeric_inventory().items()}
    rng = np.random.default_rng(7)
    for name in list(values)[:9]:
        values[name] = rng.normal(0., .03, values[name].shape).astype(np.float32)
    values["leaf_0029"] = np.asarray(3., np.float32)
    values["leaf_0031"] = np.full(636, 2., np.float32)
    if mutate:
        mutate(values)
    with (path / "state.npz").open("xb") as stream:
        np.savez(stream, **values)
    manifest = dict(schema="boulder_gpu_learner_v1", contracts=contract(), config=worker._ppo_profile(9),
        curriculum=dict(stage=policy.FAMILY, teacher_free=True), versions=policy.VERSIONS,
        dynamics_state_saved=False, resume_semantics="fresh_admitted_episode_resets_not_bit_exact_rollout",
        arrays={name: dict(shape=list(v.shape), dtype=str(v.dtype)) for name, v in values.items()},
        state_sha256=worker._sha(path / "state.npz"))
    worker._write(path / "manifest.json", manifest)
    return manifest


def restore(path):
    return policy.from_numeric_checkpoint(path, pins={n: worker._sha(path / n) for n in ("manifest.json", "state.npz")},
        source_seals=worker._physical_sources())


def observation_fixture():
    bank = fixtures.bank_fixture()
    b = fixtures.FakeBackend(fixtures.Budget(), bank)
    model, data, scene, manager = b.model, b.data, b.scene, b.manager
    profile = fixtures.schema.ClimberProfile(**bank["physical_parameters"])
    task, pose = bank["tasks"][0], bank["starts"][0]
    sites = np.array([data.site(l.lower() + "_site").xpos for l in fixtures.native.LIMBS])
    hands, feet = [], []
    for region in scene.contact_regions:
        geometry = fixtures.layout.canonical_geometry(region)
        hands.append(geometry.hand_frame.position)
        feet.append(geometry.foot_frame.position)
    all_sites = np.concatenate((sites, hands, feet))
    old_site = data.site

    def site(name):
        if name.startswith("site_"):
            foot = name.startswith("site_step_")
            hold = name[len("site_step_") if foot else len("site_"):]
            i = fixtures.layout.HOLD_ORDER.index(hold) + (12 if foot else 4)
            return S(id=i, xpos=all_sites[i].copy())
        return old_site(name)

    data.site = site
    data.subtree_com = np.tile([.03, -.4, .95], (6, 1))
    data.qfrc_actuator[6:] = np.linspace(-8., 11., 25)
    data.qpos[:3] += [.005, -.007, .02]
    manager.stamina = {fixtures.Limb.LEFT_HAND: .93, fixtures.Limb.RIGHT_HAND: .87}
    sample = fixtures.sample_fixture(task)
    sample["hands"] = {fixtures.Limb(l): dict(load_N=10. + i * 10.) for i, l in enumerate(fixtures.native.LIMBS[:2])}
    sample["native_contacts"] = []
    for f, limb in enumerate(fixtures.native.LIMBS[2:]):
        gid, hold = f + 2, task["source_contacts"][limb]
        rotation = np.asarray(fixtures.layout.canonical_geometry(scene.region(hold)).foot_surface_frame.rotation)
        data.geom_xmat[gid] = rotation.ravel()
        # Opposite shoe-local medial signs give the same medial fraction.
        local = np.array([.8 * (1. if f == 0 else -1.), .75, -1.])
        point = data.geom_xpos[gid] + rotation @ (local * model.geom(gid).size)
        frame = rotation[:, [2, 0, 1]]
        sample["native_contacts"].append(dict(geom_ids=(model.geom("geom_" + hold).id, gid),
            assembled=True, wrench_contact_frame_on_geom2=np.array([100. + f * 50., .5, 0., 0., 0., 0.]),
            tangential_speed_m_s=.002 + f * .001, friction_coefficient=.8,
            frame_world_from_contact=frame, point_world_m=point))
    command = np.zeros(9)
    command[:3], command[7] = [.01, -.02, .003], 1.
    state = dict(ticks=350, commands=command, reference=np.asarray(pose["qpos"])[7:] + .001,
        rate=np.linspace(-.01, .01, 25), previous_action=np.r_[np.linspace(-.1, .2, 25), 0.],
        evidence=dict(source_ticks=351, source_window_s=.7, task_window_s=.4, task_qualified=False),
        feedforward=np.linspace(-4., 7., 25), plan_valid=np.array([False, True]), forbidden=np.zeros((4, 8), bool))
    return S(bank=bank, model=model, data=data, scene=scene, manager=manager, profile=profile,
        pose=pose, task=task, sample=sample, state=state, all_sites=all_sites)


class PureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(builtins, "__import__", side_effect=fixtures.fenced_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No accounts")))

    def test_clean_import_and_numeric_loader_never_import_engines_or_jax(self):
        source = """
import builtins, importlib, sys
from unittest.mock import patch
original, module = builtins.__import__, importlib.import_module
forbidden = {'jax', 'jaxlib', 'jax_plugins', 'mujoco', 'warp', 'torch', 'boulder_v1', 'optax'}
def check(name):
    if name.split('.')[0] in forbidden: raise AssertionError(name)
def imp(name, *a, **kw):
    check(name)
    return original(name, *a, **kw)
def mod(name, package=None):
    check(name)
    return module(name, package)
with patch.object(builtins, '__import__', side_effect=imp), patch.object(importlib, 'import_module', side_effect=mod):
    from scripts import contact_task_policy as p
    assert len(p.numeric_inventory()) == 41
    assert p.observation_layout()['root_region_required'] == [635, 636]
    assert not any(n.split('.')[0] in forbidden for n in sys.modules)
"""
        run = subprocess.run([sys.executable, "-B", "-c", source], cwd=ROOT, capture_output=True, text=True,
            env=os.environ | dict(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES=""), timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_event_reward_and_new_exploration_contract_reject_old_profiles(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "checkpoint"
            manifest = numeric_checkpoint(path)
            policy._contract(manifest)
            self.assertEqual(manifest["config"]["initial_std"], .5)
            reward = manifest["contracts"]["environment"]["reward_spec"]
            self.assertEqual(reward["id"], "contact_task_reward_v2")
            self.assertEqual(reward["event_mode"]["terminal_success_bonus"], 20.)
            self.assertFalse(reward["event_mode"]["living_ready_goal_qualified_reward"])
            old_exploration = deepcopy(manifest)
            old_exploration["config"]["initial_std"] = .2
            with self.assertRaises(ValueError):
                policy._contract(old_exploration)
            old_reward = deepcopy(manifest)
            old_reward["contracts"]["environment"]["reward_spec"].pop("event_mode")
            old_reward["contracts"]["environment"]["reward_spec"]["id"] = "contact_task_reward_v1"
            with self.assertRaises(ValueError):
                policy._contract(old_reward)

    def test_full_inventory_sorted_dictionary_mapping_and_frozen_stats(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "checkpoint"
            numeric_checkpoint(path)
            infer, arrays = restore(path)
            with np.load(path / "state.npz", allow_pickle=False) as archive:
                for name, leaf in dict(actor_b=0, actor_w=1, hidden0_b=4, hidden0_w=5,
                        hidden1_b=6, hidden1_w=7, stats_count=29, stats_mean=30, stats_m2=31).items():
                    np.testing.assert_array_equal(arrays[name], archive[f"leaf_{leaf:04d}"])
                    self.assertFalse(arrays[name].flags.writeable)
            before = {k: v.copy() for k, v in arrays.items()}
            obs = np.random.default_rng(9).normal(size=(3, 636)).astype(np.float32)
            action = infer(obs)
            self.assertEqual(action.shape, (3, 26))
            np.testing.assert_array_equal(action[:, 9:], 0.)
            self.assertGreater(np.max(np.abs(infer(obs + 1.) - action)), 1e-6)
            np.testing.assert_array_equal(infer(obs), action)
            for key in arrays:
                np.testing.assert_array_equal(arrays[key], before[key])
            for bad in (np.zeros(459), np.zeros(718), np.full(636, np.nan)):
                with self.assertRaises(ValueError):
                    infer(bad)

    def test_shape_width_counter_dtype_and_bc_attacks_fail_closed(self):
        mutations = [lambda a: a.pop("leaf_0010"),
            lambda a: a.update(leaf_0000=np.zeros((636, 128), np.float32)),
            lambda a: a.update(leaf_0005=np.zeros((718, 128), np.float32)),
            lambda a: a.update(leaf_0030=np.zeros(636, np.float64)),
            lambda a: a.update(leaf_0038=np.asarray(1, np.int32)),
            lambda a: a.update(leaf_0039=np.asarray(1, np.int32)),
            lambda a: a.update(leaf_0040=np.asarray(1, np.int32)),
            lambda a: a.update(leaf_0012=np.full(a["leaf_0012"].shape, np.nan, np.float32)),
            lambda a: a.update(leaf_0031=np.full(636, -1., np.float32))]
        for mutate in mutations:
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
                path = Path(tmp) / "checkpoint"
                numeric_checkpoint(path, mutate=mutate)
                with self.assertRaises(ValueError):
                    restore(path)

    def test_metadata_historical_widths_source_version_and_pin_rejected(self):
        manifest = dict(schema="boulder_gpu_learner_v1", contracts=contract())
        for width in (459, 718):
            changed = deepcopy(manifest)
            changed["contracts"]["observation"]["size"] = width
            with self.assertRaises(ValueError):
                policy._contract(changed)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "checkpoint"
            numeric_checkpoint(path)
            pins = {n: worker._sha(path / n) for n in ("manifest.json", "state.npz")}
            with self.assertRaisesRegex(ValueError, "source version"):
                policy.from_numeric_checkpoint(path, pins=pins, source_seals={})
            with self.assertRaisesRegex(ValueError, "pin mismatch"):
                policy.from_numeric_checkpoint(path, pins={}, source_seals={})
            from importlib import metadata
            with patch.object(metadata, "version", side_effect=metadata.PackageNotFoundError("No JAX installed in Native")):
                infer, _ = restore(path)
                self.assertEqual(infer(np.zeros(636)).shape, (26,))

    def test_archived_owner_epoch_allowed_semantics_and_zip_tampering_rejected(self):
        sources = worker._physical_sources()
        sources["scripts/contact_task_native.py"] = "a" * 64
        # Use tiny archive bytes with independently sealed hashes, never execute them.
        import hashlib
        current = {"scripts/contact_task_native.py": "a" * 64,
            "src/boulder_v1/gpu_learning.py": hashlib.sha256(b"known learning source").hexdigest()}
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            source = dict(current, **{"scripts/contact_task_native.py": hashlib.sha256(b"old owner").hexdigest()})
            with zipfile.ZipFile(Path(tmp) / "source.zip", "x") as archive:
                archive.writestr("scripts/contact_task_native.py", b"old owner")
                archive.writestr("src/boulder_v1/gpu_learning.py", b"known learning source")
            with patch.object(worker, "_physical_sources", return_value=current), \
                    patch.object(policy, "ARCHIVED_OWNER_SOURCES", {"scripts/contact_task_native.py": source["scripts/contact_task_native.py"]}):
                self.assertEqual(policy._source_seals(dict(output=tmp, sources=source)), source)
                for key in current:
                    bad = dict(source, **{key: "b" * 64})
                    with self.assertRaises(ValueError):
                        policy._source_seals(dict(output=tmp, sources=bad))

    def test_only_explicitly_reviewed_owner_epochs_are_compatible(self):
        current = worker._physical_sources()
        for name, archived in policy.ARCHIVED_OWNER_SOURCES.items():
            with self.subTest(name=name):
                policy._check_source_versions(current | {name: archived})
                with self.assertRaisesRegex(ValueError, "source version"):
                    policy._check_source_versions(current | {name: "a" * 64})

    def test_null_missing_and_invalid_source_digests_are_rejected(self):
        current = worker._physical_sources()
        for name in current:
            for digest in (None, "", "a" * 63, "g" * 64, 0, []):
                with self.subTest(name=name, digest=digest), self.assertRaisesRegex(ValueError, "source version"):
                    policy._check_source_versions(current | {name: digest})
            with self.subTest(name=name, missing=True), self.assertRaisesRegex(ValueError, "source version"):
                policy._check_source_versions({k: v for k, v in current.items() if k != name})

    def test_checkpoint_job_only_params_priority_and_no_strict_prior_api_reuse(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "checkpoint"
            manifest = numeric_checkpoint(path)
            job = dict(id="actor", output=tmp, config=dict(mode="gpu_train", operation="train"),
                details=dict(files={"checkpoint/" + n: worker._sha(path / n) for n in ("manifest.json", "state.npz")}))
            with patch.object(worker, "_producer", return_value=job) as producer, \
                    patch.object(worker, "_prior_checkpoint", side_effect=AssertionError("No strict prior API change")):
                actual = policy._source_checkpoint(dict(checkpoint_job="actor", checkpoint="checkpoint", prior_job="ignored"), object())
                self.assertEqual(actual, (job, path, manifest))
                self.assertEqual(producer.call_args.args[1], "actor")

    def test_prior_packet_resolves_only_its_authenticated_numeric_source(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            base = Path(tmp)
            path = base / "checkpoint"
            manifest = numeric_checkpoint(path)
            packet_dir = base / "packet"
            packet_dir.mkdir()
            with (packet_dir / "frozen-prior.npz").open("xb") as stream:
                stream.write((path / "state.npz").read_bytes())
            packet = dict(schema="contact_task_frozen_prior_v1", source_manifest=manifest,
                contracts=manifest["contracts"], observation=manifest["contracts"]["observation"],
                state_artifact="frozen-prior.npz", state_sha256=manifest["state_sha256"],
                source_checkpoint=dict(job="actor", checkpoint="checkpoint", manifest_sha256=worker._sha(path / "manifest.json")),
                stats_adaptation=False, optimizer_updates=0, BC_attempts=0)
            worker._write(packet_dir / "frozen-prior.json", packet)
            jobs = dict(packet=dict(id="packet", output=str(packet_dir), config=dict(mode="pose_opt", operation="export")),
                actor=dict(id="actor", output=tmp, config=dict(mode="gpu_train", operation="train"),
                    details=dict(files={"checkpoint/" + n: worker._sha(path / n) for n in ("manifest.json", "state.npz")})))
            with patch.object(worker, "_producer", side_effect=lambda supervisor, identity, *a: jobs[identity]), \
                    patch.object(worker, "_prior_checkpoint", side_effect=AssertionError("No relaxed prior API")):
                self.assertEqual(policy._source_checkpoint(dict(prior_job="packet", prior_checkpoint=None), object()),
                    (jobs["actor"], path, manifest))
                with self.assertRaises(ValueError):
                    policy._source_checkpoint(dict(prior_job="packet", prior_checkpoint="other"), object())

    def test_unsupported_tasks_and_missing_export_reject_without_backend_or_episode(self):
        for task in (fixtures.task_fixture("transfer", "LEFT_FOOT"), fixtures.task_fixture("prepare")):
            budget = fixtures.Budget()
            with patch.object(policy, "_prove", side_effect=AssertionError("No model/proof work for unsupported task")), \
                    self.assertRaisesRegex(ValueError, "Unsupported"):
                policy.native_policy(dict(horizon_s=12., controller="task_space", checkpoint_job="p", checkpoint="c",
                    trace_job="e", task_list=[task]), budget, object(), fixtures.bank_fixture())
            self.assertEqual(budget.actual["episodes"], 0)

    def test_current_admissions_cannot_be_replaced_by_archived_actor_history(self):
        bank = fixtures.bank_fixture()
        for boundary in ("_admission", "_native_admission"):
            with patch.object(worker, "load_bank", return_value=bank), \
                    patch.object(worker, "_spec", return_value=([bank["tasks"][0]], {"epoch": "current"})), \
                    patch.object(worker, "_admission"), patch.object(worker, "_native_admission"), \
                    patch.object(worker, boundary, side_effect=ValueError("fresh current epoch required")), \
                    patch.object(policy, "_source_checkpoint", side_effect=AssertionError("No policy before current proof")), \
                    self.assertRaisesRegex(ValueError, "fresh current"):
                policy._prove({}, fixtures.Budget(), object(), bank)

    def test_native_policy_uses_only_exact_sealed_export_current_target_and_source(self):
        proof = dict(source_checkpoint=dict(job="actor", checkpoint="checkpoint"), target_qualification=dict(epoch="current"),
            implementation_sources={**worker._physical_sources(), "scripts/contact_task_policy.py": worker._sha(ROOT / "scripts/contact_task_policy.py")})
        arrays = {k: np.zeros(shape, np.float32) for k, shape in policy.ARRAY_SHAPES.items()}
        actor = policy._infer(arrays, dict(source_manifest={"manifest": "exact"}, **deepcopy(proof)))
        producer = dict(output="/tmp/opencode", config=dict(operation="export"), details=dict(files={}),
            sources=deepcopy(proof["implementation_sources"]))
        c = dict(horizon_s=12., controller="task_space", checkpoint_job="actor", checkpoint="checkpoint",
            trace_job="sealed_export", task_list=[fixtures.task_fixture()])
        budget = fixtures.Budget()
        with patch.object(policy, "_prove", return_value=(None, arrays, {"manifest": "exact"}, proof, None)), \
                patch.object(worker, "_producer", return_value=producer) as sealed, \
                patch.object(policy, "load_np", return_value=actor):
            self.assertIs(policy.native_policy(c, budget, object(), fixtures.bank_fixture()), actor)
            self.assertEqual(sealed.call_args.args[1:4], ("sealed_export", ("pose_opt",), policy.FILES))
            self.assertEqual(budget.actual["episodes"], 0)
            for key in proof:
                before = actor.metadata[key]
                actor.metadata[key] = {"wrong": "epoch_or_actor"}
                with self.assertRaisesRegex(ValueError, "exact source checkpoint/current qualification"):
                    policy.native_policy(c, budget, object(), fixtures.bank_fixture())
                actor.metadata[key] = before

    def test_archived_actor_proof_is_separate_from_fresh_target_qualification(self):
        bank = fixtures.bank_fixture()
        w = worker
        old_sources = dict(w._physical_sources(), **{"scripts/contact_task_native.py": "a" * 64})
        archived_signature = w._digest(dict(model_xml_sha256=bank["model_xml_sha256"], profile=bank["physical_parameters"],
            controller=bank["controller"], edge_probe=None, clocks=[12., .02, .002, .2],
            contact_policy=w.CONTACT_POLICY, sources=old_sources))
        target = dict(controller="task_space", seed=7, physical_signature_sha256="current_epoch",
            layout_geometry_id=bank["layout"]["geometry_id"], source_sha256="exact_same_source_bank",
            model_xml_sha256=bank["model_xml_sha256"], start_ids=[bank["starts"][0]["id"]], task_ids=["task"])
        old_spec = dict(target, physical_signature_sha256=archived_signature)
        report = dict(binding=old_spec, trials=[], training_gate=True)
        bank["task_qualification"] = report
        native_report = dict(start_id=bank["starts"][0]["id"], task_id="task", success=True, control="positive",
            physical_signature_sha256=archived_signature, cold_qpos=bank["starts"][0]["qpos"],
            model_sha256=bank["model_xml_sha256"], physical_valid=True, status="HORIZON", horizon_s=12., native_intervals=7250,
            learned_inference=False, policy_inference_calls=0)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            base = Path(tmp)
            path = base / "checkpoint"
            manifest = numeric_checkpoint(path)
            native_dir, val_dir = base / "native", base / "validation"
            native_dir.mkdir()
            val_dir.mkdir()
            w._write(native_dir / "qualification.json", native_report)
            w._write(val_dir / "validated-bank.json", bank)
            w._write(val_dir / "qualification.json", report)
            witness = dict(job="native", qualified=True, start_id=native_report["start_id"], task_id="task",
                qualification_sha256=w._sha(native_dir / "qualification.json"))
            manifest["curriculum"].update(jobs=["actor"], trained_geometry_ids=[target["layout_geometry_id"]],
                qualification_history=[dict(bank_job="validation", binding=old_spec,
                    qualification_sha256=w._digest(report), native_witnesses=[witness])])
            training_result = dict(contracts=manifest["contracts"], BC_attempts=0, teacher_targets=False, imitation=False)
            w._write(base / "result.json", training_result)
            actor = dict(id="actor", output=str(base), config=dict(operation="train", mode="gpu_train", bank_job="validation"),
                details=dict(files={"checkpoint/" + n: w._sha(path / n) for n in ("manifest.json", "state.npz")}))
            jobs = dict(actor=actor,
                validation=dict(id="validation", output=str(val_dir), config=dict(operation="validate", mode="gpu_validate")),
                native=dict(id="native", output=str(native_dir), config=dict(operation="native", mode="native_qual"),
                    details=dict(files={"qualification.json": witness["qualification_sha256"]})))
            _, arrays = restore(path)
            patches = [patch.object(w, "load_bank", return_value=bank),
                patch.object(w, "_spec", side_effect=lambda *a: ([bank["tasks"][0]], deepcopy(target))), patch.object(w, "_admission"),
                patch.object(w, "_native_admission", return_value=[{"epoch": "current"}]),
                patch.object(policy, "_source_checkpoint", return_value=(actor, path, manifest)),
                patch.object(policy, "from_numeric_checkpoint", return_value=(None, arrays)),
                patch.object(policy, "_source_seals", return_value=old_sources), patch.object(w, "_bank_identity"),
                patch.object(w, "_qualification", return_value=report),
                patch.object(w, "_producer", side_effect=lambda supervisor, identity, *a: jobs[identity])]
            for context in patches:
                self.enterContext(context)
            _, _, _, proof, _ = policy._prove({}, fixtures.Budget(), object(), bank)
            self.assertEqual(proof["target_qualification"]["physical_signature_sha256"], "current_epoch")
            self.assertEqual(proof["archived_qualification_bindings"][0]["physical_signature_sha256"], archived_signature)
            self.assertEqual(proof["current_native_witnesses"], [{"epoch": "current"}])
            self.assertEqual(proof["source_checkpoint"]["job"], "actor")
            for change in (dict(BC_attempts=1), dict(teacher_targets=True), dict(imitation=True)):
                with patch.object(w, "_read", side_effect=lambda file:
                        dict(training_result, **change) if Path(file).name == "result.json" else json.loads(Path(file).read_text())):
                    with self.assertRaisesRegex(ValueError, "Teacher-derived"):
                        policy._prove({}, fixtures.Budget(), object(), bank)
            with patch.object(w, "_native_admission", side_effect=ValueError("stale target epoch")), \
                    self.assertRaisesRegex(ValueError, "stale target"):
                policy._prove({}, fixtures.Budget(), object(), bank)

    def test_rest_observation_requires_real_fields_and_keeps_world_root_delta(self):
        f = observation_fixture()
        obs = policy.native_observation(f.model, f.data, f.scene, f.profile, f.manager,
            f.bank, f.pose, f.task, f.sample, f.state)
        slots = policy.observation_layout()
        self.assertEqual(obs.shape, (636,))
        np.testing.assert_allclose(obs[slice(*slots["root_goal_delta"])], [-.005, .007, -.02], atol=1e-7)
        self.assertEqual(obs[635], 1.)
        np.testing.assert_allclose(obs[slice(*slots["previous_action"])], f.state["previous_action"], atol=1e-7)
        patch_slot = obs[slice(*slots["sole_contact_patch"])].reshape(2, 8)
        np.testing.assert_allclose(patch_slot[:, :3], [[.8, .75, -1.], [-.8, .75, -1.]], atol=1e-6)
        np.testing.assert_array_equal(patch_slot[:, 3:], [[1., 0., 1., 0., 1.]] * 2)
        del f.data.subtree_com
        with self.assertRaisesRegex(ValueError, "Missing actual"):
            policy.native_observation(f.model, f.data, f.scene, f.profile, f.manager,
                f.bank, f.pose, f.task, f.sample, f.state)

    def test_portable_export_keeps_prior_packet_and_loader_requires_external_seals(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            base = Path(tmp)
            path, output = base / "checkpoint", base / "export"
            output.mkdir()
            manifest = numeric_checkpoint(path)
            _, arrays = restore(path)
            c = dict(mode="pose_opt", operation="export", native_control="closed_loop")
            job = dict(id="export", output=str(output), config=c)
            budget = S(job=job, check=lambda: None)
            authority = "macro2-task-driven-support-v1"
            module = worker.AUTHORITIES[authority]
            supervisor = S(directory=tmp, authorization_id=authority, worker_module=module,
                rules=dict(authorization_id=authority, worker_module=module), get=lambda identity: dict(job, state="running"))
            proof = dict(source_checkpoint=dict(job="old_epoch_actor", checkpoint="checkpoint", state_sha256=manifest["state_sha256"]),
                source_seals=worker._physical_sources(), archived_qualification_bindings=[{"epoch": "old"}],
                target_qualification={"epoch": "current"}, current_native_witnesses=[{"epoch": "current"}],
                implementation_sources={**worker._physical_sources(), "scripts/contact_task_policy.py": worker._sha(ROOT / "scripts/contact_task_policy.py")})
            for name in ("frozen-prior.json", "frozen-prior.npz"):
                with (output / name).open("xb") as stream:
                    stream.write(b"unchanged prior packet canary")
            prior = {name: worker._sha(output / name) for name in ("frozen-prior.json", "frozen-prior.npz")}
            with patch.object(policy, "_prove", return_value=(None, arrays, manifest, proof, path)), \
                    patch.object(policy, "_cpu_restore", return_value=dict(reference="actual_CPU_g.infer", observations=9,
                        reference_calls=1, numpy_calls=1)):
                report = policy.export(c, budget, output, supervisor)
            self.assertEqual(prior, {n: worker._sha(output / n) for n in prior})
            pins = report["portable_policy"]
            infer = policy.load_np(output / policy.FILES[0], pins)
            self.assertEqual(infer.metadata["target_qualification"]["epoch"], "current")
            self.assertEqual(infer.metadata["archived_qualification_bindings"][0]["epoch"], "old")
            self.assertEqual(infer(np.zeros((1, 636))).shape, (1, 26))
            native_c = dict(horizon_s=12., controller="task_space", checkpoint_job="old_epoch_actor", checkpoint="checkpoint",
                trace_job="export", task_list=[fixtures.task_fixture()])
            producer = dict(job, sources=deepcopy(proof["implementation_sources"]), details=dict(files=pins))
            with patch.object(policy, "_prove", return_value=(None, arrays, manifest, proof, path)), \
                    patch.object(worker, "_producer", return_value=producer), \
                    patch.object(policy.np, "load", wraps=np.load) as loads:
                native_actor = policy.native_policy(native_c, fixtures.Budget(), supervisor, fixtures.bank_fixture())
                self.assertEqual(loads.call_count, 1)
                np.testing.assert_array_equal(native_actor(np.zeros(636)), infer(np.zeros(636)))
                for name in proof["implementation_sources"]:
                    for digest in (None, "a" * 64):
                        producer["sources"][name] = digest
                        with self.subTest(exporter_source=name, digest=digest), \
                                self.assertRaisesRegex(ValueError, "exact source checkpoint/current qualification"):
                            policy.native_policy(native_c, fixtures.Budget(), supervisor, fixtures.bank_fixture())
                    del producer["sources"][name]
                    with self.subTest(exporter_source=name, missing=True), \
                            self.assertRaisesRegex(ValueError, "exact source checkpoint/current qualification"):
                        policy.native_policy(native_c, fixtures.Budget(), supervisor, fixtures.bank_fixture())
                    producer["sources"][name] = proof["implementation_sources"][name]
                packet = deepcopy(infer.metadata)
                for name in arrays:
                    substituted = {k: v.copy() for k, v in arrays.items()}
                    substituted[name].flat[0] += np.float32(1.)
                    with (output / policy.FILES[0]).open("wb") as stream:
                        np.savez(stream, **substituted)
                    packet["portable_policy_sha256"] = worker._sha(output / policy.FILES[0])
                    (output / policy.FILES[1]).unlink()
                    worker._write(output / policy.FILES[1], packet)
                    pins.update({n: worker._sha(output / n) for n in policy.FILES})
                    policy.load_np(output / policy.FILES[0], pins)
                    with self.subTest(substituted_array=name), \
                            self.assertRaisesRegex(ValueError, "exact source checkpoint/current qualification"):
                        policy.native_policy(native_c, fixtures.Budget(), supervisor, fixtures.bank_fixture())
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                policy.load_np(output / policy.FILES[0], {})
            with patch.object(worker, "_physical_sources", return_value={}):
                with self.assertRaises(ValueError):
                    policy.load_np(output / policy.FILES[0], pins)


class CpuParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("JAX_PLATFORMS") != "cpu":
            raise RuntimeError("CPU tests require explicit JAX_PLATFORMS=cpu")
        with patch.object(builtins, "__import__", side_effect=fenced):
            import jax
            from jax._src import xla_bridge
            cls.plugins = patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None)
            cls.plugins.start()
            cls.addClassCleanup(cls.plugins.stop)
            cls.jax = jax
            assert {d.platform for d in jax.devices()} == {"cpu"}

    def setUp(self):
        self.enterContext(patch.object(builtins, "__import__", side_effect=fenced))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No accounts")))

    def test_actual_g_load_checkpoint_template_and_deterministic_numpy_parity(self):
        spec = importlib.util.spec_from_file_location("_policy_test_learning", ROOT / "src/boulder_v1/gpu_learning.py")
        g = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: g}):
            spec.loader.exec_module(g)
            cfg = g.PPOConfig(**worker._ppo_profile(9))
            learner = g.init_learner(636, seed=636, config=cfg)
            import jax.numpy as jp
            learner = learner._replace(stats=g.ObsStats(jp.asarray(4., jp.float32),
                jp.linspace(-.5, .5, 636), jp.linspace(0., 5., 636)))
            before = [np.asarray(a).copy() for a in self.jax.tree.leaves(learner)]
            with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
                path = Path(tmp) / "checkpoint"
                manifest = g.save_checkpoint(path, learner, config=cfg, contracts=contract(),
                    curriculum=dict(stage=policy.FAMILY, teacher_free=True))
                infer, arrays = restore(path)
                parity = policy._cpu_restore(path, manifest, arrays)
                self.assertEqual(parity["reference"], "actual_CPU_g.infer")
                self.assertLessEqual(parity["max_absolute_error"], 2e-6)
                obs = np.random.default_rng(123).normal(size=(2, 3, 636)).astype(np.float32)
                np.testing.assert_allclose(infer(obs), np.asarray(g.infer(learner, obs, config=cfg)), atol=2e-6, rtol=2e-5)
                for count in (0., 1.):
                    altered = dict(arrays, stats_count=np.asarray(count, np.float32))
                    reference = learner._replace(stats=learner.stats._replace(count=jp.asarray(count, jp.float32)))
                    np.testing.assert_allclose(policy._infer(altered, {})(obs), np.asarray(g.infer(reference, obs, config=cfg)),
                        atol=2e-6, rtol=2e-5)
            for old, new in zip(before, self.jax.tree.leaves(learner)):
                np.testing.assert_array_equal(old, new)

    def test_full_native636_matches_actual_gpu_observe_method_bodies_on_cpu(self):
        import jax.numpy as jp
        # Execute the real observation method ASTs with CPU arrays and inert
        # fixtures, without importing either engine-bearing environment module.
        namespace = dict(jax=self.jax, jp=jp, task_features=fixtures.task_api.task_features)
        for name, class_name, methods in (("gpu_env", "GpuClimbingEnv", {"_observe"}),
                ("gpu_contact_task_env", "GpuContactTaskEnv", {"_observe", "_support_parts"})):
            tree = ast.parse((ROOT / "src/boulder_v1" / (name + ".py")).read_text())
            original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
            body = [deepcopy(node) for node in original.body if isinstance(node, ast.FunctionDef) and node.name in methods]
            selected = ast.ClassDef(name=class_name, bases=[], keywords=[], body=body, decorator_list=[])
            module = ast.fix_missing_locations(ast.Module(body=[selected], type_ignores=[]))
            exec(compile(module, name + "_actual_observation_methods", "exec"), namespace)
        f = observation_fixture()
        holds = fixtures.layout.HOLD_ORDER
        ids = np.array([holds.index(f.task["source_contacts"][l]) for l in fixtures.native.LIMBS])
        e = namespace["GpuContactTaskEnv"]()
        e.nworld, e.holds, e.task, e.dt, e.grip_capacity = 1, holds, "contact_task", .002, 850.
        e.effectors, e.effector_geoms, e.root_body = jp.arange(4), jp.arange(4), 1
        e.gear, e.ranges = jp.asarray(f.model.actuator_gear[:, 0]), jp.asarray(f.model.jnt_range)
        e.hold_sites = jp.array([np.arange(4, 12)] * 2 + [np.arange(12, 20)] * 2)
        e.profile = jp.array([v for k, v in f.profile.to_dict().items() if k not in ("name", "power_scale")])
        e.quality = jp.array([r.grip_quality for r in f.scene.contact_regions])
        e.hold_friction = jp.array([r.friction for r in f.scene.contact_regions])
        e.upper_mask = jp.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in fixtures.posture.MOTOR_NAMES])
        e._bank_qpos = jp.asarray([f.pose["qpos"]])
        e.task_data = fixtures.task_api.task_arrays([f.task], f.bank["fixture_metadata"]["scene"], holds, xp=jp)
        e._gap = lambda data, contacts: jp.zeros((1, 4))
        endpoint = S(qpos=jp.asarray(f.data.qpos[None]), qvel=jp.asarray(f.data.qvel[None]),
            qfrc_actuator=jp.asarray(f.data.qfrc_actuator[None]), site_xpos=jp.asarray(f.all_sites[None]),
            geom_xpos=jp.asarray(f.data.geom_xpos[None]), geom_xmat=jp.asarray(f.data.geom_xmat.reshape(1, 12, 3, 3)),
            subtree_com=jp.asarray(f.data.subtree_com[None]))
        force, slip, utilization, contacts = np.zeros((2, 8)), np.zeros((2, 8)), np.zeros((2, 8)), np.zeros((4, 8))
        for foot, fn in enumerate((100., 150.)):
            h = ids[foot + 2]
            force[foot, h], slip[foot, h], utilization[foot, h] = fn, .002 + foot * .001, .5 / (.8 * fn)
            contacts[foot + 2, h] = 1
        patch_data = np.array([[.8, .75, -1., 1., 0., 1., 0., 1.], [-.8, .75, -1., 1., 0., 1., 0., 1.]])
        measurement = S(hand_hold=jp.asarray(ids[None, :2]), hand_load=jp.array([[10., 20.]]),
            hand_active=jp.ones((1, 2), int), hand_rows=jp.full((1, 2), 3), foot_force=jp.asarray(force[None]),
            foot_slip=jp.asarray(slip[None]), foot_utilization=jp.asarray(utilization[None]),
            contacts=jp.asarray(contacts[None]), foot_patch=jp.asarray(patch_data[None]), external_world=jp.zeros((1, 4, 3)))
        metrics = dict(force_ratios=jp.zeros((1, 4)), task_window_s=jp.array([.4]), phase=jp.array([0]),
            force_baseline_available=jp.array([False]), feedforward_Nm=jp.asarray(f.state["feedforward"][None]),
            low_valid=jp.array([False]), high_valid=jp.array([True]), source_window_s=jp.array([.7]),
            separation_window_s=jp.array([0.]), root_goal_delta_m=jp.asarray([[ -.005, .007, -.02]]),
            root_half_size_m=e.task_data["root_region_sizes"], target_reference_feasible=jp.array([False]),
            root_region_required=jp.array([True]))
        values = dict(obs=jp.zeros((1, 636)), reference=jp.asarray(f.state["reference"][None]),
            rate=jp.asarray(f.state["rate"][None]), previous_action=jp.asarray(f.state["previous_action"][None]),
            assigned=jp.asarray(ids[None]), goals=jp.asarray(ids[None]), moving=jp.array([-1]), admitted=jp.array([True]),
            separated=jp.zeros((1, 4), bool), stamina=jp.array([[.93, .87]]), support_ticks=jp.zeros((1, 4), int),
            ready_ticks=jp.array([350]), ticks=jp.array([350]), forbidden=jp.zeros((1, 4, 8), bool),
            release_ticks=jp.zeros((1, 2), int), skill_complete=jp.array([False]), metrics=metrics,
            commands=jp.asarray(f.state["commands"][None]), start_index=jp.array([0]))
        state = namedtuple("ObservationOnlyState", values)(**values)
        expected = np.asarray(e._observe(state, endpoint, measurement).obs)[0]
        actual = policy.native_observation(f.model, f.data, f.scene, f.profile, f.manager,
            f.bank, f.pose, f.task, f.sample, f.state)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
