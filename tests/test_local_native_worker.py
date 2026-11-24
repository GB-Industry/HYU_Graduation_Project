"""Pure NumPy and fake-physics tests. Never construct an engine or an account.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    .venv/bin/python -B -m unittest tests.test_local_native_worker
"""
from copy import deepcopy
import builtins
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import local_native_worker as worker
from scripts import contact_task_native as native, contact_task_target_policy as target
from tests import test_contact_task_native as f


def checkpoint(path, *, change_manifest=None, change_arrays=None, controller=target.MODE):
    """Synthetic complete learner, not a trained policy or a physical witness."""
    path.mkdir()
    api = target.w._pure()
    bank = f.bank_fixture()
    baseline = bank["physical_parameters"]
    abi, _ = api.brake.action_contract(controller)
    contracts = dict(model_abi=dict(family=target.w.FAMILY, nq=32, nv=31, nu=25, neq=8),
        observation=dict(id=target.w.OBSERVATION, size=636, hold_slots=8,
            task_feature_names=list(api.task.FEATURE_NAMES), layout=target.observation_layout()),
        action=dict(id=abi, interface=controller, size=26, active_actions=10,
            environment_size=10, inactive_carrier="exact_zero"), profile="baseline",
        environment=dict(controller=api.stance.controller_contract(target.numeric.controller_descriptor(), controller),
            physical_profile=baseline, network_contract=dict(model_abi=dict(nq=32, nv=31, nu=25, neq=8),
                physical_profile=baseline, hold_slots=8, source_supports=4, prospective_targets=4,
                task_schema="contact_task_v1", goal_schema="actual_compiled_canonical_END_frames_v1"),
            reward_spec=dict(id="synthetic_local_reward", changed_reward_weights=[.1, 2.]),
            contact_numerics=api.contact.contact_numerics(),
            backend_contract=dict(schema="contact_task_backend_versions_v1",
                installed_versions=target.numeric.VERSIONS, requirements_sha256={}),
            layout_registry_sha256="a" * 64, contact_policy=target.w.CONTACT_POLICY,
            horizon_s=20. if controller == api.stance.REACH_MODE else 12.,
            inner_period_s=.02, physics_timestep_s=.002, policy_period_s=.2))
    arrays = {name: np.zeros(spec["shape"], spec["dtype"]) for name, spec in target.numeric.numeric_inventory().items()}
    rng = np.random.default_rng(73)
    for name in list(arrays)[:8]:
        arrays[name] = rng.normal(0., .02, arrays[name].shape).astype(np.float32)
    arrays["leaf_0008"] = np.linspace(-8., 1., 26, dtype=np.float32)
    arrays["leaf_0029"] = np.asarray(3., np.float32)
    arrays["leaf_0031"] = np.full(636, 2., np.float32)
    if change_arrays:
        change_arrays(arrays)
    with (path / "state.npz").open("xb") as stream:
        np.savez(stream, **arrays)
    manifest = dict(schema="boulder_gpu_learner_v1", config=target.w._ppo_profile(10), contracts=contracts,
        versions=deepcopy(target.numeric.VERSIONS), curriculum=dict(stage=target.w.FAMILY, teacher_free=True),
        dynamics_state_saved=False, resume_semantics="fresh_admitted_episode_resets_not_bit_exact_rollout",
        state_sha256=worker._sha(path / "state.npz"),
        arrays={name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name, value in arrays.items()})
    if change_manifest:
        change_manifest(manifest)
    with (path / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, allow_nan=False)
    return {name: worker._sha(path / name) for name in ("manifest.json", "state.npz")}


class LocalBackend(f.FakeBackend):
    """Inert integration plumbing with no Budget object or integration fence."""
    def __init__(self, bank, *, fail_step=None):
        super().__init__(None, bank, fail_step=fail_step)
        for name in ("qacc", "qfrc_bias", "qfrc_passive", "qfrc_constraint"):
            setattr(self.data, name, np.zeros(31))
        self.literal_controls = []

    def make_fixture(self, bank, profile=None):
        return (self.model, self.data, self.scene, f.schema.ClimberProfile(**bank["physical_parameters"]),
            self.data.qpos.copy(), deepcopy(bank["fixture_metadata"]))

    make_edge_fixture = make_fixture

    def initialize_static_reference(self, model, data, scene, profile, qpos, intent):
        np.testing.assert_array_equal(data.qpos, qpos)
        return S(qpos=tuple(qpos)), self.manager

    def fresh_data(self, model, data):
        return deepcopy(data)

    def compute_pose_control(self, model, data, target_pose=None, kp=None, kd=None, *, target_velocity=None, feedforward=None):
        self.controls.append(dict(kp=kp, kd=kd, target_velocity=target_velocity, feedforward=feedforward))
        data.ctrl[:] = [feedforward[name] / 100. for name in f.posture.MOTOR_NAMES]
        return S(desired_Nm=tuple(data.ctrl * 100.))

    def step(self, model, data):
        self.literal_controls.append((data.ctrl.copy(), data.eq_active.copy()))
        self.steps += 1
        data.time += .002
        data.qfrc_actuator[6:] = data.ctrl * 100.

    def measure(self, b, model, data, scene, manager, task, groups):
        if self.steps == self.fail_step:
            raise ValueError("Fake applied measurement failure")
        sample = f.sample_fixture(task)
        sample["current_intent"] = dict(scene.start_configuration)
        sample["limb_positions"] = np.array([data.site(l.lower() + "_site").xpos for l in native.LIMBS])
        sample["external_world_on_actor_N"] = np.c_[np.zeros((4, 2)), sample["loads_N"]]
        sample["hands"] = {f.Limb(l): dict(load_N=sample["loads_N"][i]) for i, l in enumerate(native.LIMBS[:2])}
        sample["native_contacts"] = []
        for i, limb in enumerate(native.LIMBS):
            h = f.layout.HOLD_ORDER.index(task["source_contacts"][limb])
            sample["hold_gaps_m"][i, h] = .001 if i < 2 else -1e-6
            if i < 2:
                continue
            sample["hold_contact_counts"][i, h] = 1
            rotation = data.geom_xmat[i].reshape(3, 3)
            sample["native_contacts"].append(dict(geom_ids=(model.geom("geom_" + task["source_contacts"][limb]).id, i),
                assembled=True, wrench_contact_frame_on_geom2=np.array([sample["loads_N"][i], 0., 0., 0., 0., 0.]),
                tangential_speed_m_s=0., friction_coefficient=scene.region(task["source_contacts"][limb]).friction,
                frame_world_from_contact=rotation[:, [2, 0, 1]],
                point_world_m=data.geom_xpos[i] - rotation[:, 2] * model.geom(i).size[2]))
        return sample

    def allocation(self, b, model, data, scene, manager, sample, active, cold_points, **kwargs):
        self.masks.append((self.steps, np.asarray(active).copy()))
        return np.zeros(25), dict(active_mask=np.asarray(active).copy(), estimates_only=True)


class LocalNativeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(builtins, "__import__", side_effect=f.fenced_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No accounts")))
        for owner, name in ((native, "_load_bank"), (target, "native_policy"), (target, "from_numeric_checkpoint"),
                (target.w, "_producer"), (target.w, "_physical_sources"), (target.w, "_policy_sampling")):
            self.enterContext(patch.object(owner, name, side_effect=AssertionError("No supervised admission: " + name)))
        self.enterContext(patch.object(native, "_backend", side_effect=AssertionError("No actual Native backend")))

    def execute(self, *, bank=None, task=None, preparation=252, setup=None, measure=None, allocation=None,
                correction=None, use_worker=False, **options):
        bank = f.bank_fixture() if bank is None else bank
        backend = LocalBackend(bank)
        if setup:
            setup(backend)
        step = backend.mujoco.mj_step
        mapper = lambda initial, reference, *a, **kw: S(valid=True, motor_requests=np.zeros(25), target_reference=reference)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory, \
                patch.object(native, "_backend", return_value=backend), \
                patch.object(native, "PREPARATION_INTERVALS", preparation), \
                patch.object(native, "_measure", side_effect=measure or backend.measure), \
                patch.object(native, "_allocation", side_effect=allocation or backend.allocation), \
                patch.object(native, "_stance_diagnostics", return_value={}), \
                patch.object(native, "_stance_support_torque", return_value=(np.zeros(25) if correction is None else correction, {})), \
                patch.object(native._stance_api(), "stance_requests", side_effect=mapper), \
                patch.object(native._stance_api(), "reach_requests", side_effect=mapper), \
                patch.object(f.posture, "contact_task_endpoint", return_value=S(valid=True, valid_fraction=1.)):
            if "cancel_after" in options:
                until = options.pop("cancel_after")
                options["cancel_check"] = lambda: backend.steps >= until
            if use_worker:
                path = Path(directory) / "fake-bank.json"
                with path.open("x") as stream:
                    json.dump(bank, stream)
                report = worker.run(dict(operation="native", bank=str(path), task=task or bank["tasks"][0], **options), directory)
            else:
                report = native.run_physical(bank, task or bank["tasks"][0], directory, **options)
            saved = json.loads((Path(directory) / "qualification.json").read_text())
            rows = [json.loads(line) for line in (Path(directory) / "native-samples.jsonl").read_text().splitlines()]
        self.assertEqual(report, saved)
        self.assertIs(backend.mujoco.mj_step, step)
        self.assertIsNone(backend.budget)
        return S(report=report, rows=rows, backend=backend)

    def test_clean_import_and_help_do_not_load_engines_or_accounts(self):
        source = """
import builtins, importlib, sys
from unittest.mock import patch
original, module = builtins.__import__, importlib.import_module
blocked = {'mujoco', 'jax', 'jaxlib', 'jax_plugins', 'warp', 'torch', 'optax', 'boulder_v1'}
def check(name):
    if name.split('.')[0] in blocked or name.startswith(('scripts.research_', 'scripts.track_a_science')):
        raise AssertionError(name)
def imp(name, *a, **kw):
    check(name)
    return original(name, *a, **kw)
def mod(name, package=None):
    check(name)
    return module(name, package)
with patch.object(builtins, '__import__', side_effect=imp), patch.object(importlib, 'import_module', side_effect=mod):
    from scripts import local_native_worker as w
    w.native._api()
    w.target.w._pure()
    assert not any(n.split('.')[0] in blocked for n in sys.modules)
"""
        result = subprocess.run([sys.executable, "-B", "-c", source], cwd=ROOT, capture_output=True, text=True,
            env=os.environ | dict(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1"), timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result = subprocess.run([sys.executable, "-B", "scripts/local_native_worker.py", "--help"],
            cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--config", result.stdout)

    def test_numeric_mean_gaussian_same_forward_parameters_and_sampling_parity(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory) / "checkpoint"
            pins = checkpoint(path)
            obs = np.random.default_rng(8).normal(size=(3, 636)).astype(np.float32)
            for mode, seed, scale in (("mean", None, 1.), ("gaussian", 71, .5), ("frozen_gaussian", 42, 2.)):
                actor = worker.load_actor(path, pins=pins, policy_sampling=mode,
                    policy_sampling_seed=seed, policy_sampling_std_scale=scale)
                metadata = dict(policy_sampling="mean" if mode == "mean" else "frozen_gaussian",
                    policy_sampling_seed=seed, policy_sampling_std_scale=scale)
                reference = target._infer({k: v for k, v in actor.arrays.items() if mode != "mean" or k != "log_std"}, metadata)
                before = {k: v.copy() for k, v in actor.arrays.items()}
                for call in range(3):
                    action = actor(obs)
                    np.testing.assert_array_equal(action, reference(obs))
                    self.assertEqual(actor.calls, call + 1)
                    np.testing.assert_array_equal(action[:, 10:], 0.)
                    mean, log_std = actor.distribution(obs)
                    np.testing.assert_array_equal(actor.last_distribution["bounded_latent_mean"], mean)
                    np.testing.assert_array_equal(actor.last_distribution["clipped_log_std"], log_std)
                    np.testing.assert_array_equal(log_std[0], np.clip(actor.arrays["log_std"], -7., .5))
                for name in before:
                    np.testing.assert_array_equal(actor.arrays[name], before[name])
                    self.assertFalse(actor.arrays[name].flags.writeable)
                self.assertEqual(actor.metadata["source_checkpoint"]["state_sha256"], pins["state.npz"])
                self.assertEqual(actor.metadata["config"], target.w._ppo_profile(10))
                self.assertEqual(actor.metadata["learned_log_std"], actor.arrays["log_std"].tolist())
                self.assertFalse(actor.metadata["physical_conformance"])

    def test_modified_reward_is_accepted_but_no_shape_or_config_guessing(self):
        mutations = [lambda m: m["config"].update(active_actions=9),
            lambda m: m["config"].update(actor_mean_bound=1.),
            lambda m: m["config"].update(learning_rate=0.),
            lambda m: m["contracts"]["action"].update(id=target.numeric.ABI),
            lambda m: m["contracts"]["observation"].update(size=718),
            lambda m: m["contracts"]["observation"]["layout"].update(qpos=[64, 97]),
            lambda m: m["contracts"]["environment"].update(physics_timestep_s=.004),
            lambda m: m["contracts"]["environment"]["controller"].update(action_scale=.5),
            lambda m: m["contracts"]["environment"]["physical_profile"].update(mass=1.),
            lambda m: m["contracts"]["environment"].update(reward_spec={})]
        for change in [None] + mutations:
            with self.subTest(change=change), tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
                path = Path(directory) / "checkpoint"
                pins = checkpoint(path, change_manifest=change)
                if change is None:
                    actor = worker.load_actor(path, pins=pins)
                    self.assertEqual(actor.metadata["contracts"]["environment"]["reward_spec"]["id"], "synthetic_local_reward")
                else:
                    with self.assertRaises(ValueError):
                        worker.load_actor(path, pins=pins)

    def test_modified_gae_lr_and_versioned_local_profile_restore_without_changing_inference(self):
        profiles = (dict(gae_lambda=.999), dict(learning_rate=.000075),
            dict(gae_lambda=.999, learning_rate=.01, entropy_coefficient=.02, epochs=3, minibatches=1),
            dict(initial_std=1., clip_ratio=.3, value_coefficient=0., entropy_coefficient=0.,
                max_grad_norm=1., max_kl=.1, gamma=1., gae_lambda=0., discount_dt=.1, residual_scale=1.))
        observation = np.random.default_rng(9).normal(size=(1, 636)).astype(np.float32)
        for controller, horizon in ((target.MODE, 12.), (target.w._pure().stance.REACH_MODE, 20.)):
            for settings in profiles:
                with self.subTest(controller=controller, settings=settings), tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
                    path = Path(directory) / "checkpoint"
                    def change(manifest):
                        manifest["config"].update(settings)
                        manifest["local_config"] = dict(schema="synthetic_local_training_config_v1", settings=settings)
                    pins = checkpoint(path, controller=controller, change_manifest=change)
                    actor = worker.load_actor(path, pins=pins, controller=controller, horizon_s=horizon)
                    self.assertEqual(actor.metadata["config"], target.w._ppo_profile(10) | settings)
                    self.assertEqual(actor.manifest["local_config"]["settings"], settings)
                    self.assertEqual(actor.metadata["contracts"]["environment"]["reward_spec"]["id"], "synthetic_local_reward")
                    reference = target._infer({k: v for k, v in actor.arrays.items() if k != "log_std"}, {})
                    np.testing.assert_array_equal(actor(observation), reference(observation))

    def test_ppo_config_keyset_types_finite_values_and_ranges_are_strict(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory) / "checkpoint"
            checkpoint(path)
            manifest = json.loads((path / "manifest.json").read_text())
        malformed = [None, [], {}, {k: v for k, v in manifest["config"].items() if k != "learning_rate"},
            manifest["config"] | dict(unknown_setting=1), manifest["config"] | dict(schema="ppo_v2")]
        for config in malformed:
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "PPO config"):
                worker._contract(manifest | dict(config=config), target.MODE, 12.)
        invalid = dict(mode=("bc_initialized", "residual", "unknown", None),
            active_actions=(9, 26, 10., True), actor_mean_bound=(0., 1., 2.0001),
            learning_rate=(0., -.01), initial_std=(0., 1.001), clip_ratio=(0., 1.),
            value_coefficient=(-.01,), entropy_coefficient=(-.01,), max_grad_norm=(0.,), max_kl=(0.,),
            gamma=(0., 1.001), gae_lambda=(-.001, 1.001), discount_dt=(0.,), residual_scale=(0., 1.001),
            epochs=(0, -1, 1., True, "2", None), minibatches=(0, -1, 1., True, "2", None))
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, "PPO config"):
                    worker._contract(manifest | dict(config=manifest["config"] | {name: value}), target.MODE, 12.)
        numeric = set(manifest["config"]) - {"mode", "epochs", "minibatches"}
        for name in sorted(numeric):
            for value in (True, "0.1", None, float("nan"), float("inf"), -float("inf")):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, "PPO config"):
                    worker._contract(manifest | dict(config=manifest["config"] | {name: value}), target.MODE, 12.)

    def test_full_hash_array_inventory_dtype_nonfinite_and_bc_checks(self):
        mutations = [lambda a: a.pop("leaf_0010"),
            lambda a: a.update(leaf_0005=np.zeros((718, 128), np.float32)),
            lambda a: a.update(leaf_0030=np.zeros(636, np.float64)),
            lambda a: a.update(leaf_0012=np.full((128, 1), np.nan, np.float32)),
            lambda a: a.update(leaf_0031=np.full(636, -1., np.float32)),
            lambda a: a.update(leaf_0032=np.asarray(-1, np.int32)),
            lambda a: a.update(leaf_0038=np.asarray(1, np.int32)),
            lambda a: a.update(leaf_0039=np.asarray(1, np.int32)),
            lambda a: a.update(leaf_0040=np.asarray(1, np.int32))]
        for change in mutations:
            with self.subTest(change=change), tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
                path = Path(directory) / "checkpoint"
                pins = checkpoint(path, change_arrays=change,
                    change_manifest=lambda m: m["config"].update(gae_lambda=.999, learning_rate=.000075))
                with self.assertRaises(ValueError):
                    worker.load_actor(path, pins=pins)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory) / "checkpoint"
            pins = checkpoint(path)
            for wrong in ({}, pins | {"state.npz": "0" * 64}, pins | {"manifest.json": "0" * 64}):
                with self.assertRaisesRegex(ValueError, "pins|pin mismatch"):
                    worker.load_actor(path, pins=wrong)
            with (path / "state.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "pin mismatch"):
                worker.load_actor(path, pins=pins)

    def test_invalid_sampling_and_cross_horizon_rejected_pre_backend(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory) / "checkpoint"
            pins = checkpoint(path)
            for options in (dict(policy_sampling="wrong"), dict(policy_sampling="gaussian"),
                    dict(policy_sampling="gaussian", policy_sampling_seed=True),
                    dict(policy_sampling="gaussian", policy_sampling_seed=-1),
                    dict(policy_sampling_std_scale=.5), dict(policy_sampling_std_scale=float("nan")),
                    dict(policy_sampling="gaussian", policy_sampling_seed=1, policy_sampling_std_scale=3.),
                    dict(controller="task_space"), dict(horizon_s=10.)):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    worker.load_actor(path, pins=pins, **options)

    def test_direct_local_steps_keep_full_preparation_and_literal_controls(self):
        result = self.execute(preparation=1250, horizon_s=.006, control="zero")
        report, backend = result.report, result.backend
        self.assertEqual(report["status"], "HORIZON")
        self.assertEqual(report["source_preparation_intervals"], 1250)
        self.assertEqual(report["native_intervals"], 1253)
        self.assertEqual(report["native_intervals"], backend.steps)
        self.assertEqual(report["task_intervals"], 3)
        self.assertEqual(report["policy_decisions"], 1)
        self.assertEqual(report["evaluation_transitions"], 1)
        self.assertEqual(report["actor_calls"], 0)
        self.assertEqual(report["training_transitions"], 0)
        self.assertEqual(report["integration_counter"], "local_direct_mj_step")
        self.assertEqual(backend.manager.calls.count("completed_step"), 1253)
        self.assertEqual(len(result.rows), 1253)
        for row, (ctrl, eq_active) in zip(result.rows, backend.literal_controls):
            np.testing.assert_array_equal(row["ctrl"], ctrl)
            np.testing.assert_array_equal(row["eq_active"], eq_active)
            self.assertIn("motor_applied_torque_Nm", row)
        self.assertIn("actual_qpos", result.rows[0])
        self.assertNotIn("actual_qpos", result.rows[1])
        self.assertTrue(result.rows[-1]["visual_state_sample"])
        self.assertEqual(report["quality"]["all"]["intervals"], 1253)

    def test_policy_uses_real_target_encoder_and_same_input_distribution_at_calls(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory) / "checkpoint"
            pins = checkpoint(path)
            actor = worker.load_actor(path, pins=pins, policy_sampling="gaussian", policy_sampling_seed=7)
            with patch.object(target, "native_observation", wraps=target.native_observation) as encode:
                result = self.execute(policy=actor, control="positive", horizon_s=12., cancel_after=455)
        report = result.report
        self.assertEqual(report["control"], "closed_loop")
        self.assertEqual(report["policy_inference_calls"], 3)
        self.assertEqual(actor.calls, 3)
        self.assertEqual(encode.call_count, 3)
        self.assertEqual(report["policy_preparation_inference_calls"], 0)
        self.assertEqual(report["evaluation_transitions"], 3)
        self.assertEqual(report["distribution_diagnostic_calls"], 0)
        self.assertEqual(report["source_preparation_intervals"], 252)
        self.assertEqual(report["status"], "CANCELLED")
        self.assertFalse(report["physical_valid"])
        for snapshot in report["policy_observations"]:
            obs = np.asarray(snapshot["observation"], np.float32)[None]
            self.assertEqual(obs.shape, (1, 636))
            mean, log_std = actor.distribution(obs)
            np.testing.assert_array_equal(snapshot["bounded_latent_mean"], mean[0])
            np.testing.assert_array_equal(snapshot["clipped_log_std"], log_std[0])
            self.assertEqual(snapshot["distribution_input"], "same_actual_PRE_observation_as_action")
            self.assertEqual(snapshot["learned_log_std"], actor.metadata["learned_log_std"])
            self.assertEqual(len(snapshot["carrier_action"]), 26)
        age = slice(*target.observation_layout()["age"])
        np.testing.assert_allclose([s["observation"][age][0] for s in report["policy_observations"]], [0., .2, .4])

    def test_allocator_only_policy_feedforward_preserves_motor_correction(self):
        allocated, correction = np.linspace(1., 2., 25), np.full(25, .75)
        calls = []
        def actor(observations):
            calls.append(observations.copy())
            action = np.zeros((1, 26), np.float32)
            action[0, 7], action[0, 9] = -1., 1.
            return action
        actor.metadata = {}
        result = self.execute(policy=actor, task=f.task_fixture("transfer"), horizon_s=12., cancel_after=354,
            allocation=lambda *a, **kw: (allocated.copy(), {}), correction=correction)
        self.assertEqual(len(calls), 2)
        slot = slice(*target.observation_layout()["feedforward"])
        np.testing.assert_array_equal(calls[0][0, slot], 0.)
        np.testing.assert_allclose(calls[1][0, slot], allocated / 100., atol=1e-9, rtol=0)
        for row in result.rows[252:]:
            np.testing.assert_allclose(row["motor_feedforward_Nm"], allocated + correction, atol=1e-15)
            np.testing.assert_allclose(row["ctrl"], (allocated + correction) / 100., atol=1e-15)
            self.assertEqual(row["action"][8], 0.)
            self.assertEqual(row["action"][9], 1.)
        tau = np.asarray([row["motor_applied_torque_Nm"] for row in result.rows])
        np.testing.assert_allclose(result.report["quality"]["all"]["torque_squared_Nm2_s"],
            .002 * np.square(tau).sum(axis=0), rtol=0, atol=1e-12)
        self.assertEqual(result.report["quality"]["all"]["intervals"], result.report["native_intervals"])

    def test_independent_random_is_seeded_zero_mean_and_sensor_independent(self):
        def measure(b, *args):
            sample = b.measure(b, *args)
            sample["loads_N"] *= 1.2
            sample["resultant_N"] *= 1.2
            return sample
        first = self.execute(control="random", seed=99, horizon_s=.202, policy_sampling_std_scale=.5)
        second = self.execute(control="random", seed=99, horizon_s=.202, policy_sampling_std_scale=.5, measure=measure)
        rng = np.random.Generator(np.random.PCG64(99))
        expected = [np.tanh(np.float32(.5) * rng.standard_normal(10, dtype=np.float32)) for _ in range(2)]
        for result in (first, second):
            self.assertEqual(result.report["actor_calls"], 0)
            self.assertFalse(result.report["learned_inference"])
            self.assertFalse(result.report["random_control"]["learned_feedback"])
            self.assertEqual(result.report["random_control"]["latent_mean"], "exact_zero")
            decisions = [r for r in result.rows if r["stage"] == "task" and r["task_interval_index"] % 100 == 0]
            self.assertEqual(len(decisions), 2)
            for row, action in zip(decisions, expected):
                np.testing.assert_array_equal(row["action"], action)

    def test_failed_integration_and_pre_guard_failure_remain_in_raw_metrics(self):
        def setup(b):
            b.fail_step = 3
        result = self.execute(setup=setup, control="zero")
        self.assertEqual(result.report["status"], "PHYSICAL_FAILURE")
        self.assertEqual(result.report["native_intervals"], 3)
        self.assertEqual(result.report["active_support_counts"]["unknown"], 1)
        self.assertEqual(result.report["quality"]["all"]["intervals"], 3)
        self.assertEqual(result.report["quality"]["unknown"]["intervals"], 1)
        self.assertTrue(result.rows[-1]["visual_state_sample"])
        self.assertTrue(result.rows[-1]["integrated"])
        self.assertIn("actual_qpos", result.rows[-1])
        self.assertIn("stop_reason", result.rows[-1])
        result = self.execute(control="zero", allocation=Mock(side_effect=ValueError("No allocation")))
        self.assertEqual(result.report["native_intervals"], 0)
        self.assertEqual(result.report["evaluation_transitions"], 0)
        self.assertFalse(result.rows[-1]["integrated"])
        self.assertIn("not an infeasibility certificate", result.report["stop_reason"])

    def test_actual_support_friction_rom_wrench_and_motor_guards_are_not_bypassed(self):
        def bad_support(b, model, data, scene, manager, task, groups):
            sample = b.measure(b, model, data, scene, manager, task, groups)
            sample["loaded_contacts_valid"] = False
            return sample
        result = self.execute(control="zero", measure=bad_support)
        self.assertEqual(result.report["native_intervals"], 0)
        self.assertIn("friction/slip", result.report["stop_reason"])
        for field, index, value, reason in (("qfrc_applied", 0, 1., "external wrench"),
                ("qpos", 7, 4., "ROM"), ("qfrc_actuator", 0, 1., "root authority")):
            def setup(b):
                if field == "qpos":
                    original = b.manager.evaluate_and_update
                    def guard(**kwargs):
                        b.data.qpos[index] = value
                        return original(**kwargs)
                    b.manager.evaluate_and_update = guard
                else:
                    getattr(b.data, field)[index] = value
            result = self.execute(control="zero", setup=setup)
            self.assertEqual(result.report["status"], "PHYSICAL_FAILURE")
            self.assertIn(reason, result.report["stop_reason"])
        def setup(b):
            b.manager.evaluate_and_update = lambda **kw: {f.Limb.LEFT_HAND: S(maintain=False)}
        result = self.execute(control="zero", setup=setup)
        self.assertEqual(result.report["native_intervals"], 0)
        self.assertIn("manager released", result.report["stop_reason"])

    def test_cancellation_runtime_and_input_checks_use_no_quotas_or_stop_files(self):
        result = self.execute(control="zero", cancel_after=3)
        self.assertEqual(result.report["status"], "CANCELLED")
        self.assertEqual(result.report["native_intervals"], 3)
        self.assertIn("terminal_state", result.report)
        def setup(b):
            self.enterContext(patch.object(native.time, "monotonic", side_effect=lambda: 10. if b.steps >= 3 else 0.))
        result = self.execute(control="zero", setup=setup, runtime_s=1.)
        self.assertEqual(result.report["status"], "RUNTIME_LIMIT")
        self.assertEqual(result.report["native_intervals"], 3)
        for options in (dict(horizon_s=-1.), dict(horizon_s=.003), dict(runtime_s=float("inf")),
                dict(runtime_s=0.), dict(controller="motor_rates"), dict(control="closed_loop"),
                dict(seed=True), dict(cancel_check=True), dict(policy_sampling=""), dict(policy=3)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                native.run_physical(f.bank_fixture(), f.task_fixture(), "/tmp/opencode", **options)
        with self.assertRaisesRegex(ValueError, "Foot-moving"):
            native.run_physical(f.bank_fixture(), f.task_fixture("transfer", "LEFT_FOOT"), "/tmp/opencode",
                policy=lambda obs: np.zeros((1, 26), np.float32))

    def test_worker_dispatch_and_cli_signal_cancellation(self):
        result = self.execute(use_worker=True, control="positive", horizon_s=.002)
        self.assertEqual(result.report["native_intervals"], 253)
        self.assertEqual(len(result.report["policy_info"]["bank_source"]["sha256"]), 64)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory) / "checkpoint"
            pins = checkpoint(path)
            def fail(b):
                b.fail_step = 354
            result = self.execute(use_worker=True, control="closed_loop", checkpoint=str(path), checkpoint_pins=pins,
                policy_sampling="gaussian", policy_sampling_seed=5, policy_sampling_std_scale=.5, setup=fail)
            self.assertEqual(result.report["status"], "PHYSICAL_FAILURE")
            self.assertEqual(result.report["actor_calls"], 2)
            self.assertEqual(result.report["policy_sampling"], "frozen_gaussian")
            self.assertEqual(result.report["policy_source"]["state_sha256"], pins["state.npz"])
            self.assertEqual(result.report["policy_info"]["policy_sampling_std_scale"], .5)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory) / "config.json"
            with path.open("x") as stream:
                json.dump(dict(operation="native"), stream)
            def cancelled(config, output, *, cancel_check):
                self.assertFalse(cancel_check())
                signal.raise_signal(signal.SIGUSR1)
                self.assertTrue(cancel_check())
                return dict(status="CANCELLED", task_success=False, native_intervals=0, actor_calls=0)
            previous = signal.getsignal(signal.SIGUSR1)
            with patch.object(worker, "run", side_effect=cancelled), patch("builtins.print"):
                self.assertEqual(worker.main(["--config", str(path), "--output", directory]), 0)
            self.assertIs(signal.getsignal(signal.SIGUSR1), previous)
            self.assertEqual(json.loads((Path(directory) / "result.json").read_text())["status"], "CANCELLED")
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            with patch.object(worker, "run", side_effect=ValueError("Bad input")), patch("builtins.print"):
                self.assertEqual(worker.main(["--config", "/nonexistent/config.json", "--output", directory]), 1)
            report = json.loads((Path(directory) / "result.json").read_text())
            self.assertEqual(report["status"], "WORKER_ERROR")
            self.assertIsNone(report["native_intervals"])
        for config in (dict(operation="evaluate"), dict(operation="native", bank="x", task=[]),
                dict(operation="native", bank="x", task={}, control="closed_loop")):
            with self.assertRaises((ValueError, FileNotFoundError)):
                worker.run(config, "/tmp/opencode")


if __name__ == "__main__":
    unittest.main()
