"""Synthetic sealed files and NumPy/fake-CPU arithmetic, never real engines."""
import ast
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import movement_preparation_policy as p, movement_preparation_worker as w
from tests import test_stage2_policy as old
from tests import test_long_stage2_worker as host


def goal(foot="LF", objective="redistribution", **changes):
    return dict(schema="movement_preparation_goal_v1", id="synthetic-"+foot, scenario="cross_body",
        objective=objective, target_foot=foot, preparation_region=dict(limb="PELVIS", center_m3=[0., 0., 1.],
            normal3=[0., -1., 0.], half_size_m3=[10., 10., 10.]), **changes)


def arrays():
    rng = np.random.default_rng(718)
    a = {name: rng.normal(0., .03, shape).astype(np.float32) for name, shape in p.ARRAY_SHAPES.items()}
    a.update(stats_count=np.asarray(17., np.float32), stats_m2=np.linspace(0., 20., 718, dtype=np.float32),
        actor_mean_bound=np.asarray(2., np.float32), actor_b=np.linspace(-3., 3., 26, dtype=np.float32))
    return a


def metadata_environment(bank, goals, interface):
    """Run the real three constructor bodies over a backend-free source owner."""
    class Stance:
        dt = .002

        def __init__(self, nworld, bank, **options):
            self.bank, self.starts, self.nworld = bank, bank["starts"], nworld
            self.root_body, self._preparing, self._weight_shift_frames = 1, False, {}
            self.reward_spec, self.contracts = {}, {}
            self.observation_layout, offset = {}, 0
            for name, size in p.physical.OBSERVATION_BLOCKS:
                if name == "weight_shift_geometry_goal":
                    break
                self.observation_layout[name] = [offset, offset+size]
                offset += size
            self.observation_size = offset
            self.observation_layout["stance_fixed_feedforward"] = self.observation_layout.pop("stance_cached_feedforward")
            self.native = S(actuator_trnid=np.c_[np.arange(25), np.zeros(25, int)], body_mass=np.ones(2),
                body_rootid=np.zeros(2, int), body_subtreemass=np.ones(2), joint=lambda index: S(id=0, name=str(index)))
            self.identity = dict(model_xml_sha256=bank["model_xml_sha256"], gpu_option_overrides=dict(
                collision_mode="native", ccd_tolerance=1e-6, disableflags=0, native_ccd_tolerance=1e-6, native_disableflags=0))

        def _reset(self):
            raise AssertionError("Metadata construction must not reset/integrate")

    api = p._pure("movement_preparation")
    bilateral = p._pure("bilateral_features")
    base = Stance
    for filename, name in (("gpu_weight_shift_env.py", "GpuWeightShiftEnv"),
            ("gpu_bilateral_shift_env_v2.py", "GpuBilateralShiftEnv"),
            ("gpu_movement_preparation_env.py", "GpuMovementPreparationEnv")):
        namespace = dict(np=np, jp=np, math=math, jax=S(jit=lambda value: value), REWARD_SPEC={},
            REST_FIXTURES=("symmetric_slope15",), TASK_FEATURE_SIZE=36, OBSERVATION_SIZE=718, LIMBS=p.physical.LIMBS,
            TASK_FEATURE_VERSION=bilateral.TASK_FEATURE_VERSION, TASK_FEATURE_NAMES=bilateral.TASK_FEATURE_NAMES,
            **{key: getattr(api, key) for key in ("FEATURE_NAMES", "FEATURE_SIZE", "QUALITY_MEASUREMENTS", "PERTURBATION",
                "validate_goal", "goal_id", "goal_arrays", "movement_reward_spec")})
        for node in ast.parse((ROOT/"src/boulder_v1"/filename).read_text()).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    namespace[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
        namespace[base.__name__] = base
        base = old.source_class(filename, name, {"__init__"}, namespace, bases=(base,))
    return base(nworld=len(goals), bank=bank, goals=goals, action_interface=interface)


class Account:
    """In-memory supervisor with temporary, externally pinned synthetic producers."""
    def __init__(self, directory, test, *, interface="motor_rates", objective="redistribution", foot="LF", catalog=None, scene=None):
        self.directory, self.jobs = Path(directory), {}
        test.enterContext(patch.object(w._legacy(), "_curriculum", return_value=host.Layouts()))
        self.c = host.config("native", mode="native_qual", movement_goals=[goal(foot, objective)],
            movement_action=interface, phase="validation", target_foot="LEFT_FOOT" if foot == "LF" else "RIGHT_FOOT")
        if catalog is not None:
            self.c.update(movement_goal_catalog=catalog, movement_goals=[catalog[0]],
                target_foot="LEFT_FOOT" if catalog[0]["target_foot"] == "LF" else "RIGHT_FOOT")
        self.bank = host.bank_document()
        self.bank["physical_parameters"] = deepcopy(p.physical.BASELINE)
        self.bank["fixture_metadata"].update(fixture=self.bank["fixture"], base_fixture=self.bank["fixture"])
        if scene is not None:
            self.bank["fixture_metadata"]["scene"] = deepcopy(scene)
            self.bank["layout"]["scene"] = deepcopy(scene)
        self.bank["fixture_metadata"]["profile"] = deepcopy(p.physical.BASELINE)
        self.bank["layout"]["profile_sha256"] = w._legacy()._digest(p.physical.BASELINE)
        self.bank["starts"] = [dict(id="synthetic-source", split="train", contacts={"actual": "source"},
            qpos=[0., 0., 1., 1., *([0.]*28)], preload=[2.]*25, stance_feedforward=[4.]*25)]
        self.bank["reward"] = dict(pelvis_goal_z=.8)
        self.bank["controller"] = dict(action_scale=.25, reference_velocity_scale=0,
            reference_tau_s=1.5, allocation_period_intervals=50, nominal_feet_fraction=.8)
        self.goals, self.spec = w._spec(self.c, self.bank)
        self.contracts = p.expected_contracts(self.bank, self.spec)
        rows = []
        for index, item in enumerate(w._catalog(self.c) or self.goals):
            signature = dict(start_state_sha256="1"*64, movement_goal_sha256=w._goals().goal_id(item),
                layout_geometry_id=self.bank["layout"]["geometry_id"], physical_constraints_sha256=self.spec["physical_constraints_sha256"])
            rows.append(dict(start_id="synthetic-source", target_foot="LEFT_FOOT" if item["target_foot"] == "LF" else "RIGHT_FOOT",
                movement_goal_sha256=signature["movement_goal_sha256"], source_preparation_valid=True,
                physical_valid=True, task_success=False, bad_contact_s=0., readiness_s=.6,
                torque_measurement_valid=True, foot_load_applied_min_N=[30., 30.], foot_load_endpoint_min_N=[30., 30.],
                world=index, seed=0, geometry_id=self.bank["layout"]["geometry_id"], start_state_sha256="1"*64,
                match_signature=signature, task_goal=item["objective"], goal_ready_window_s=item["stable_window_s"], required_support_fraction=1.))
        status = dict(horizon_executed=True, cooperative_headroom_stop=False)
        trials = dict(zero=dict(metrics=rows, status=status),
            positive=dict(metrics=[row | dict(task_success=True) for row in rows], status=status))
        qualification = w._qualification(self.spec, self.bank, trials, self.contracts["environment"]["controller"], require_gate=True)
        self.bank["goal_qualification"] = qualification
        validation = dict(self.c, operation="validate", mode="gpu_validate", phase="anchor")
        self.seal("bank", validation, {"validated-bank.json": self.bank, "qualification.json": qualification})
        self.checkpoint = "checkpoint-0000000001"
        training = dict(self.c, operation="train", mode="gpu_train", phase="anchor")
        self.manifest = dict(schema="boulder_gpu_learner_v1", dynamics_state_saved=False,
            state_sha256=hashlib.sha256(b"synthetic-not-a-learner").hexdigest(),
            config=w._ppo_profile(26 if interface == "motor_rates" else 3),
            contracts=self.contracts, curriculum=dict(teacher_free=True, stage=p.FAMILY, jobs=["train"],
                trained_geometry_ids=[self.bank["layout"]["geometry_id"]], qualification_history=[dict(bank_job="bank",
                    binding=self.spec, qualification_sha256=w._legacy()._digest(qualification))]))
        self.seal("train", training, {self.checkpoint+"/manifest.json": self.manifest,
            self.checkpoint+"/state.npz": b"synthetic-not-a-learner", "result.json": dict(complete=True,
                contracts=self.contracts, BC_attempts=0, teacher_targets=False, imitation=False)})
        self.c.update(checkpoint_job="train", checkpoint=self.checkpoint, trace_job="export")
        self.a = arrays()

    def seal(self, identity, config, files):
        directory = self.directory/identity
        directory.mkdir(exist_ok=True)
        for name, value in files.items():
            path = directory/name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(value) if isinstance(value, bytes) else path.write_text(json.dumps(value))
        pins = self.jobs.get(identity, {}).get("details", {}).get("files", {}) | {name: p._sha(directory/name) for name in files}
        self.jobs[identity] = dict(id=identity, state="succeeded", config=deepcopy(config), output=str(directory), details=dict(files=pins))

    def get(self, identity):
        if identity not in self.jobs:
            raise ValueError("No such synthetic producer")
        return deepcopy(self.jobs[identity])

    def output(self, identity, c):
        directory = self.directory/identity
        directory.mkdir()
        job = dict(id=identity, state="running", config=deepcopy(c), output=str(directory))
        self.jobs[identity] = job
        return directory, job

    def export(self, test, **changes):
        c = dict(self.c, operation="export", mode="pose_opt") | changes
        output, job = self.output("export", c)
        budget = S(job=job, check=lambda: None)
        learner = old.learner(self.a)
        learning = ModuleType("boulder_v1.gpu_learning")
        learning.load_checkpoint = lambda *args, **kwargs: (learner, S(**self.manifest["config"]), deepcopy(self.manifest))
        jax = ModuleType("jax")
        jax.devices = lambda backend: ["fake-cpu"] if backend == "cpu" else test.fail("CPU restore only")
        jax.default_device = lambda device: nullcontext()
        package = old.pure_package()
        package.gpu_learning = learning
        with patch.dict(sys.modules, {"jax": jax, "boulder_v1": package, "boulder_v1.gpu_learning": learning}):
            result = p.export(c, budget, output, self)
        self.seal("export", c, {"result.json": result})
        self.jobs["export"]["details"]["files"].update(result["files"])
        return result


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.enterContext(patch("builtins.__import__", side_effect=old.no_engines))

    def test_backend_free_import_and_frozen_legacy_array_inventories(self):
        fresh = old.module("_movement_policy_import_test", ROOT/"scripts/movement_preparation_policy.py")
        self.assertEqual(fresh.observation_layout()["qpos"], [83, 115])
        self.assertEqual(fresh.observation_layout()["movement_preparation_goal"], [0, 47])
        self.assertEqual(p.physical.array_shapes(671)["hidden0_w"], (671, 128))
        with self.assertRaises(ValueError):
            p.physical.array_shapes(718)

    def test_descriptor_is_exact_actual_constructor_not_V5(self):
        for interface in ("motor_rates", "posture_goals", "posture_rates"):
            with tempfile.TemporaryDirectory(dir=self.temp) as directory:
                account = Account(directory, self, interface=interface)
                env = metadata_environment(account.bank, account.goals, interface)
                descriptor = env.contracts["controller"]
                self.assertEqual(descriptor, p.controller_descriptor(interface))
                self.assertEqual(descriptor["revision"], 1)
                self.assertEqual(descriptor["foot_tracking"]["gate"], "positive_clearance_and_live_unload_only")
                self.assertEqual(descriptor["foot_tracking"]["enabled"], interface != "motor_rates")
                if interface == "posture_rates":
                    self.assertEqual(descriptor["coordinates"], ["signed_world_lateral_goal_rate", "target_support_intent_rate", "normal_clearance_rate"])
                    self.assertEqual(descriptor["rate_scales"], [.025, .5, .01])
                    self.assertEqual(descriptor["normalized_action_bounds"], [[-1., 1.]]*3)
                self.assertNotIn("observation_reflection", descriptor)
                self.assertNotIn("positive_lateral_intent", descriptor)

    def test_expected_contracts_match_actual_environment_constructor_metadata(self):
        for interface in ("motor_rates", "posture_goals", "posture_rates"):
            with tempfile.TemporaryDirectory(dir=self.temp) as directory:
                account = Account(directory, self, interface=interface)
                for nworld in (6, 32):
                    env = metadata_environment(account.bank, account.goals*nworld, interface)
                    self.assertEqual(p.expected_contracts(account.bank, account.spec), w.binding(env, account.spec))

    def test_full_catalog_admits_single_goal_and_exports_different_world_assignments(self):
        from scripts import movement_preparation_native as native
        self.enterContext(patch("builtins.__import__", side_effect=lambda name, *a, **kw:
            old.IMPORT(name, *a, **kw) if name == "jax" else old.no_engines(name, *a, **kw)))
        catalog = [goal("LF" if i % 2 == 0 else "RF") | dict(id=f"catalog-{i}") for i in range(6)]
        account = Account(self.temp, self, catalog=catalog)
        training = account.jobs["train"]["config"]
        training.update(nworld=32, movement_goals=[catalog[i % len(catalog)] for i in range(32)])
        account.c.update(movement_goals=[catalog[-1]], target_foot="RIGHT_FOOT")
        goals, spec = w._spec(account.c, account.bank)
        self.assertEqual(len(goals), 1)
        self.assertEqual(len(spec["movement_goal_sha256"]), 6)
        self.assertEqual(spec, account.spec)
        self.assertEqual(p._prove(account.c, account)[4], account.contracts)
        result = account.export(self, nworld=6, movement_goals=[catalog[0]]*6)
        infer = p.load_np(self.temp/"export/portable-policy.npz", result["files"])
        self.assertEqual(len(infer.metadata["movement_goals"]), 6)
        self.assertEqual(len(infer.metadata["movement_goal_catalog"]), 6)
        loaded = native._load_frozen_policy(account.c, account, account.bank)
        self.assertEqual(loaded.proof["goal_binding"], spec)
        np.testing.assert_array_equal(loaded.infer(np.zeros(718)), infer(np.zeros(718)))
        for changes in (dict(movement_goal_catalog=catalog[:-1]),
                dict(movement_goals=[catalog[0] | dict(id="not-in-catalog")])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                native._load_frozen_policy(account.c | changes, account, account.bank)

    def test_portable_catalog_must_match_all_admitted_goals_and_cover_execution(self):
        self.enterContext(patch("builtins.__import__", side_effect=lambda name, *a, **kw:
            old.IMPORT(name, *a, **kw) if name == "jax" else old.no_engines(name, *a, **kw)))
        catalog = [goal(), goal("RF")]
        account = Account(self.temp, self, catalog=catalog)
        result = account.export(self)
        path = self.temp/"export/portable-policy.npz"
        metadata_path = path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        self.assertEqual(len(metadata["movement_goals"]), 1)
        self.assertEqual(len(metadata["goal_binding"]["movement_goal_sha256"]), 2)
        p.load_np(path, result["files"])
        for changes in (dict(movement_goal_catalog=catalog[:1]), dict(movement_goal_catalog=[]),
                dict(movement_goals=[goal() | dict(id="unadmitted")])):
            metadata_path.chmod(0o600)
            metadata_path.write_text(json.dumps(metadata | changes))
            pins = result["files"] | {metadata_path.name: p._sha(metadata_path)}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                p.load_np(path, pins)

    def test_export_and_numpy_inference_both_interfaces_exact_arithmetic(self):
        # Fake JAX restore boundary, all inference arithmetic is real NumPy.
        self.enterContext(patch("builtins.__import__", side_effect=lambda name, *a, **kw:
            old.IMPORT(name, *a, **kw) if name == "jax" else old.no_engines(name, *a, **kw)))
        for interface in ("motor_rates", "posture_goals", "posture_rates"):
            with tempfile.TemporaryDirectory(dir=self.temp) as directory:
                account = Account(directory, self, interface=interface)
                result = account.export(self)
                infer = p.load_np(Path(directory)/"export/portable-policy.npz", result["files"])
                obs = np.linspace(-100., 100., 718, dtype=np.float32)
                a = account.a
                hidden = np.clip((obs-a["stats_mean"])/np.sqrt(np.maximum(a["stats_m2"]/17., 1e-4)), -10., 10.)
                hidden = np.tanh(hidden@a["hidden0_w"]+a["hidden0_b"])
                hidden = np.tanh(hidden@a["hidden1_w"]+a["hidden1_b"])
                mean = hidden@a["actor_w"]+a["actor_b"]
                expected = np.tanh(2.*np.tanh(mean/2.))
                expected[26 if interface == "motor_rates" else 3:] = 0.
                np.testing.assert_allclose(infer(obs), expected, atol=1e-7)
                np.testing.assert_array_equal(infer(obs), infer(obs))
                np.testing.assert_allclose(infer(np.stack((obs, obs)))[0], infer(obs), atol=1e-7)
                self.assertEqual(result["physics_intervals"], 0)
                for bad in (np.zeros(671), np.full(718, np.nan)):
                    with self.assertRaises(ValueError):
                        infer(bad)
                with self.assertRaisesRegex(ValueError, "hash"):
                    p.load_np(Path(directory)/"export/portable-policy.npz", {})

    def test_checkpoint_proof_rejects_legacy_teacher_and_seal_changes(self):
        account = Account(self.temp, self)
        p._prove(account.c, account)
        for key, value in (("config", dict(mode="scratch", active_actions=3, actor_mean_bound=2.)),
                ("dynamics_state_saved", True), ("curriculum", dict(teacher_free=False)), ("teacher_targets", True)):
            with self.subTest(key=key):
                manifest = dict(account.manifest, **{key: value})
                account.seal("train", account.jobs["train"]["config"], {account.checkpoint+"/manifest.json": manifest})
                with self.assertRaises((ValueError, KeyError)):
                    p._prove(account.c, account)
        account.jobs["train"]["details"]["files"][account.checkpoint+"/state.npz"] = "0"*64
        with self.assertRaises(ValueError):
            p._prove(account.c, account)

    def test_checkpoint_proof_still_rejects_unknown_complete_PPO_profile(self):
        account = Account(self.temp, self)
        manifest = deepcopy(account.manifest)
        manifest["config"]["learning_rate"] = .0001
        account.seal("train", account.jobs["train"]["config"], {account.checkpoint+"/manifest.json": manifest})
        with self.assertRaisesRegex(ValueError, "exact known movement PPO"):
            p._prove(account.c, account)

    def test_posture_rates_cannot_be_reinterpreted_as_absolute_goals(self):
        self.enterContext(patch("builtins.__import__", side_effect=lambda name, *a, **kw:
            old.IMPORT(name, *a, **kw) if name == "jax" else old.no_engines(name, *a, **kw)))
        account = Account(self.temp, self, interface="posture_rates")
        feedback = account.spec["positive_controller"]
        self.assertEqual(feedback["goal_policy"], "scripts.long_stage2_worker._world_goal_policy")
        self.assertEqual(feedback["feedback"], w._legacy().POSITIVE_CONTROL_POLICY)
        self.assertEqual(feedback["rate_horizon_s"], .2)
        with self.assertRaises(ValueError):
            p._prove(account.c | dict(movement_action="posture_goals"), account)
        result = account.export(self)
        path = self.temp/"export/portable-policy.npz"
        metadata_path = path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        metadata["contracts"]["action"]["interface"] = "posture_goals"
        metadata_path.chmod(0o600)
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "ABI"):
            p.load_np(path, result["files"] | {metadata_path.name: p._sha(metadata_path)})

    def test_array_validation_does_not_accept_671_or_invalid_normalizers(self):
        for key, value in (("hidden0_w", np.zeros((671, 128), np.float32)), ("stats_mean", np.zeros(718, np.float64)),
                ("stats_count", np.asarray(-1., np.float32)), ("stats_m2", -np.ones(718, np.float32)),
                ("actor_b", np.full(26, np.nan, np.float32))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p._arrays(arrays() | {key: value})

    def test_resealed_metadata_cannot_claim_canonical_legacy_or_teacher_actor(self):
        self.enterContext(patch("builtins.__import__", side_effect=lambda name, *a, **kw:
            old.IMPORT(name, *a, **kw) if name == "jax" else old.no_engines(name, *a, **kw)))
        account = Account(self.temp, self)
        result = account.export(self)
        path = self.temp/"export/portable-policy.npz"
        metadata_path = path.with_suffix(".json")
        original = json.loads(metadata_path.read_text())
        for key, value in (("observation_frame", "canonical_RIGHT_FOOT"), ("teacher_targets", True),
                ("implementation_sources_sha256", {}), ("normalization_abi", "old_671"), ("active_actions", 3)):
            metadata_path.chmod(0o600)
            metadata_path.write_text(json.dumps(original | {key: value}))
            pins = result["files"] | {metadata_path.name: p._sha(metadata_path)}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "ABI"):
                p.load_np(path, pins)

    def test_signed_world_posture_redecode_has_no_foot_transform_or_overshoot(self):
        actor = np.r_[-.0005, .0004, .0001, np.full(23, np.nan)]
        command = np.array([0., 1., 0.])
        rates = p.decode_rates(actor, command)
        self.assertLess(rates[0], 0.)
        command += .002*np.array([.025, -.5, .01])*rates
        np.testing.assert_allclose(p.decode_rates(actor, command), 0., atol=1e-12)
        for bad in (np.full(26, np.nan), np.zeros(25)):
            with self.assertRaises(ValueError):
                p.decode_rates(bad, command)


class ObservationTests(unittest.TestCase):
    setUp = old.PureTests.setUp

    def fixture718(self, foot="LEFT_FOOT", objective="redistribution"):
        args = list(old.PureTests.fixture(self, foot))
        model, data, scene, profile, bank, pose, measurement, state = args
        bank["layout"] = dict(geometry_id="synthetic-layout")
        g = p._pure("movement_preparation").validate_goal(goal("LF" if foot == "LEFT_FOOT" else "RF", objective,
            desired_force_ratio=.3 if objective == "redistribution" else 1. if objective in ("rest", "recovery") else 0.,
            stable_window_s=.8))
        for f, name in enumerate(p.physical.LIMBS[2:]):
            measurement["feet"][name].update(source_normal_N=23.+4*f, contacts=5, gap_m=.0003,
                assembled_contacts=5, source_contacts=5)
        state.update(movement_goal=g, movement_goal_sha256=p._pure("movement_preparation").goal_id(g),
            source_contacts_sha256=w._legacy()._digest({getattr(k, "value", k): v for k, v in scene.start_configuration.items()}),
            cold_foot_positions=np.array([[-.2, 0., .3], [.2, 0., .3]]),
            source_foot_normals=np.array([[0., 0., 1.], [0., 0., 1.]]), movement_phase=1,
            preparation_window_s=.4, target_force_initial_N=100., target_force_applied_N=40., target_force_endpoint_N=30.,
            target_gap_endpoint_m=.0003, three_support_ready=True, redistribution_ticks=81, unload_ticks=0,
            support_request=.2, perturb=False)
        return args

    def test_718_physical_suffix_unmirrored_and_exact_goal_slots_both_feet(self):
        for foot in p.physical.LIMBS[2:]:
            args = self.fixture718(foot)
            model, data, scene, profile, bank, pose, measurement, state = args
            before = deepcopy(state)
            result = p.native_observation(*args)
            expected = p.physical.native_observation(*args[:-1], dict(state, task_goal="unload"))
            local = p.observation_layout()["weight_shift_geometry_goal"][0]+82-83
            expected[local:local+3] = [.3, 0., .8]
            np.testing.assert_array_equal(result[83:], expected)
            np.testing.assert_array_equal(result[83:115], data.qpos.astype(np.float32))
            self.assertAlmostEqual(result[47+7], .3)
            self.assertEqual(result[47+18], 0.)
            self.assertAlmostEqual(result[45], .4)
            self.assertEqual(result[46], 1.)
            np.testing.assert_array_equal(state["previous_action"], before["previous_action"])
            self.assertEqual(result.shape, (718,))
            self.assertEqual(result.dtype, np.float32)

    def test_geometry_uses_actual_pelvis_or_joint_anchor_not_command(self):
        model, data, *rest = self.fixture718()
        g = goal()
        self.assertTrue(p.geometry_ready(model, data, g)[0])
        g.pop("preparation_region")
        g["next_contact"] = dict(limb="LH", position_m3=[.6, 0., 1.], normal3=[0., -1., 0.], half_size_m3=[.1]*3)
        model.joint = lambda name: S(id=0)
        data.xanchor = np.array([[0., 0., 1.]])
        valid, margin, region = p.geometry_ready(model, data, g)
        self.assertTrue(valid)
        self.assertAlmostEqual(margin, .02, places=6)
        self.assertFalse(region)
        data.xanchor[0, 0] = -1.
        self.assertFalse(p.geometry_ready(model, data, g)[0])
        data.xmat[1] *= -1.
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            p.geometry_ready(model, data, g)

    def test_observation_fails_closed_wrong_target_and_missing_force_history(self):
        args = self.fixture718()
        args[-1]["target_foot"] = "RIGHT_FOOT"
        with self.assertRaisesRegex(ValueError, "binding"):
            p.native_observation(*args)
        args = self.fixture718()
        args[-1]["target_force_initial_N"] = None
        with self.assertRaises(ValueError):
            p.native_observation(*args)
        args = self.fixture718()
        args[-1]["source_contacts_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "source"):
            p.native_observation(*args)


if __name__ == "__main__":
    unittest.main()
