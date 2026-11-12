"""Fake workers plus isolated CPU-JAX initialization math; no physics or accounts."""
from collections import namedtuple
from copy import deepcopy
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import movement_preparation_worker as w
from tests import test_long_stage2_worker as f


def goal(foot="LF", objective="redistribution", kind="next_contact", x=-.2):
    target = dict(limb="LH" if kind == "next_contact" else "PELVIS", normal3=[0, -1, 0],
                  half_size_m3=[.1, .05, .04])
    target["position_m3" if kind == "next_contact" else "center_m3"] = [x, 0, .8]
    return dict(schema="movement_preparation_goal_v1", id="goal-"+foot, scenario="near_hold",
                objective=objective, target_foot=foot, **{kind: target})


def config(operation="validate", **changes):
    return f.config(operation, movement_goals=[goal()], movement_action="motor_rates") | changes


def goal_catalog(count=12):
    goals = []
    for index in range(count):
        scenario = w._goals().SCENARIOS[index//2 % 6]
        objective = scenario if scenario in ("rest", "recovery") else "redistribution"
        item = goal("LF" if index % 2 == 0 else "RF", objective=objective,
            kind="preparation_region" if objective in ("rest", "recovery") else "next_contact")
        goals.append(dict(item, id=f"{scenario}-{index}", scenario=scenario))
    return goals


def bank_with_xml(xml):
    bank = f.bank_document()
    digest = w.hashlib.sha256(xml.encode()).hexdigest()
    bank["fixture_metadata"].update(mjcf_xml=xml, model_xml_sha256=digest)
    bank["model_xml_sha256"] = bank["layout"]["model_sha256"] = digest
    return bank


def pure_symmetry():
    name = "movement_worker_pure"
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(ROOT / "src/boulder_v1")]
        sys.modules[name] = package
    return importlib.import_module(name+".movement_symmetry")


State = namedtuple("MovementState", (*f.State._fields, "reference", "support_request", "source"))


class Env(f.Env):
    observation_size = 718
    reference_offset = 0.

    def __init__(self, nworld, bank, **options):
        super().__init__(nworld, bank, **options)
        self.task_goal = "unload"  # The real movement environment retains the unload parent plumbing.
        self.perturb = options.get("perturb", False)
        self.contracts["perturbation"] = dict(enabled=self.perturb, kind="motor_only_waist_pulse",
            start_s=2., end_s=2.1, capacity_fraction=.05, recovery_ready_s=.5)
        option = ET.fromstring(bank["fixture_metadata"]["mjcf_xml"]).find("option")
        tolerance = float(option.get("ccd_tolerance", "1e-6")) if option is not None else 1e-6
        self.identity["gpu_option_overrides"] = dict(collision_mode="native", ccd_tolerance=tolerance,
            disableflags=0, native_ccd_tolerance=tolerance, native_disableflags=0)
        self.action_interface = options["action_interface"]
        goals = options["goals"]
        self.movement_goals = goals*nworld if len(goals) == 1 else goals
        self.movement_goal_ids = [w._goals().goal_id(item) for item in self.movement_goals]
        self.goal_arrays = w._goals().goal_arrays(self.movement_goals)
        self.active_actions = 26 if self.action_interface == "motor_rates" else 3
        self.contracts.update(abi=w.ABI, observation_version="movement_preparation_observation_v1",
            observation_layout=dict(movement_preparation_goal=[0, 47], legacy=[47, 718]),
            controller=dict(w.PHYSICAL_CONTROLLER_FIELDS, action_interface=self.action_interface,
                active_actions=self.active_actions, direction_gate=False))
        self.reward_spec = w._goals().movement_reward_spec(options.get("reward_profile", "v1"), options.get("reward_scale", .02))
        self.contracts["reward_spec"] = deepcopy(self.reward_spec)
        self.weight_shift_hand_points = np.zeros((3, 2, 3))
        self.weight_shift_hand_normals = np.ones((3, 2, 3))
        self.weight_shift_foot_rotations = np.broadcast_to(np.eye(3), (3, 2, 3, 3))
        self.ranges, self.motor_names = np.tile([-3., 3.], (25, 1)), ["fake"+str(i) for i in range(25)]
        self.reference_tau_s, self.weight_shift_action_scale, self.decision_dt = 1.5, .25, .02

    def _make_state(self, indices, keys, episodes, *, prepared):
        state = super()._make_state(indices, keys, episodes, prepared=prepared)
        state = state._replace(moving=self.goal_arrays["target_foot_codes"]+2)
        return State(*state, reference=state.data.qpos[:, 7:]+self.reference_offset,
                     support_request=np.ones(self.nworld), source=np.tile(np.arange(4), (self.nworld, 1)))

    def summarize(self, state):
        columns = super().summarize(state)
        columns.update(movement_goal_sha256=self.movement_goal_ids,
            task_goal=[item["objective"] for item in self.movement_goals],
            phase_duration_s=[[0., 0., 0.]]*self.nworld,
            physical_valid=[False]*self.nworld, task_success=[False]*self.nworld,
            unload_success=[True]*self.nworld, redistribution_success=[True]*self.nworld)
        return columns


class CanonicalEnv(Env):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contracts.update(abi=w.CANONICAL_ABI, observation_version=w.CANONICAL_OBSERVATION)
        self.contracts["controller"].update(w._canonical_controller_fields(self.action_interface))
        self.motor_names = self._canonical_motor_names = pure_symmetry().MOTOR_NAMES


class Learning(f.Learning):
    def init_learner(self, size, **options):
        learner = super().init_learner(size, **options)
        params = dict(learner.params, log_std=np.full(26, np.log(options["config"].initial_std))) if "config" in options else learner.params
        return learner._replace(params=params, opt_state=self.optimizer(None).init(params))

    def optimizer(self, config):
        return SimpleNamespace(init=lambda params: dict(count=np.array(0),
            moments=[np.zeros_like(leaf) for leaf in f.Jax.tree.leaves(params)]))

    def train(self, env, state, *, learner, budget, horizon, **options):
        budget.charge("optimizer_updates", 4)
        return state, learner._replace(step=learner.step+4, accepted=learner.accepted+4,
            rollouts=learner.rollouts+1, environment_transitions=learner.environment_transitions+env.nworld*horizon), dict(
                proposals_finite=self.finite, mode="scratch")

    def save_checkpoint(self, directory, learner, **options):
        if options["contracts"].get("profile") != "baseline":
            raise AssertionError("The real checkpoint API requires an explicit profile contract")
        directory.mkdir()
        (directory / "state.npz").write_bytes(b"fake-state-not-a-model")
        f.write(directory / "manifest.json", dict(config=vars(options["config"]), contracts=options["contracts"],
            curriculum=options["curriculum"], fake_rollouts=int(learner.rollouts)))
        self.saved.append(learner)
        self.configs.append(options["config"])

    def load_checkpoint(self, directory, *, expected_contracts):
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["contracts"] != expected_contracts:
            raise ValueError("Exact contract mismatch")
        cfg = SimpleNamespace(**manifest["config"])
        learner = self.init_learner(expected_contracts["observation"]["size"], config=cfg)._replace(rollouts=manifest.get("fake_rollouts", 0))
        return learner, cfg, manifest

    def infer(self, learner, obs, **options):
        return np.zeros((len(obs), 26))


class MovementWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.supervisor, self.budget = f.Supervisor(self.root), f.Budget()
        self.legacy = w._legacy()
        self.enterContext(patch("builtins.__import__", side_effect=f.no_engines))
        self.enterContext(patch.object(self.legacy, "_curriculum", return_value=f.Layouts()))
        self.enterContext(patch.object(self.legacy, "_write", side_effect=f.write))
        self.device = self.enterContext(patch.object(w, "_device", side_effect=AssertionError("No real devices")))
        self.trace_writer = self.legacy.core._save_traces
        self.enterContext(patch.object(self.legacy.core, "_save_traces"))
        self.enterContext(patch.object(self.legacy, "evaluate", self.evaluate))
        self.enterContext(patch.object(self.legacy.core, "evaluate", self.evaluate))
        self.enterContext(patch("scripts.rest_worker.headroom", return_value=True))
        self.enterContext(patch("scripts.rest_worker.PolicyPeriod", side_effect=lambda env, count: env))
        self.maintenance = self.fail_positive = self.fail_ppo = self.fail_physical = self.stop = False
        self.calls, self.envs, self.mapper_calls = [], [], []
        self.learning = Learning()

    def output(self, name="current"):
        path = self.root / name
        path.mkdir()
        return path

    def backend(self):
        def constructor(*args, **kwargs):
            env = Env(*args, **kwargs)
            self.envs.append(env)
            return env
        def canonical_constructor(*args, **kwargs):
            env = CanonicalEnv(*args, **kwargs)
            self.envs.append(env)
            return env
        def mapper(*args, **kwargs):
            self.mapper_calls.append((args, kwargs))
            return SimpleNamespace(motor_requests=np.full((len(args[0]), 25), .125))
        return SimpleNamespace(jax=f.Jax, jp=np, g=self.learning, Env=constructor, CanonicalEnv=canonical_constructor,
            reflect_action=pure_symmetry().reflect_action,
            fixture=lambda bank, *args: None, mapper=mapper,
            rotation=lambda q, xp: np.broadcast_to(np.eye(3), (len(q), 3, 3)))

    def evaluate(self, env, initial, policy, budget, output, label, *, backend=None, row_classifier=None, **kwargs):
        self.assertIs(row_classifier, w.row_classifier)
        arm = label.rsplit("-", 1)[-1] if label.startswith("batch-") else label
        action = policy(initial)
        self.calls.append((label, action, initial))
        rows = []
        for world, start in enumerate(initial.stance.start_index):
            item = env.movement_goals[world]
            successful = self.maintenance if arm == "zero" else not (self.fail_positive if arm == "positive" else self.fail_ppo)
            work = dict(zero=8., positive=6., ppo=0. if self.fail_ppo else 4.)[arm]
            row = f.row(env.starts[int(start)]["id"], self.legacy.FEET[int(initial.moving[world])-2],
                item["objective"], stable_s=.1, physical_valid=not self.fail_physical, task_success=successful,
                movement_goal_sha256=env.movement_goal_ids[world], scenario=item["scenario"],
                goal_ready_window_s=.6 if successful else 0., required_support_fraction=1.,
                phase_duration_s=[3., 6.4, .6], phase_work_J=[1., 2., 3.],
                phase_arm_absolute_integral_Nm_s=[2., 3., 4.],
                phases=dict(contact_transition=dict(total_work_J=work/2, arm_peak_Nm=None, source="fake_measured")),
                quality_totals=dict(total_work_J=work, duration_s=10., final_stable_quality=None))
            row.update(row_classifier(row))
            rows.append(row)
        budget.charge("policy_decisions", 500*env.nworld)
        status = dict(horizon_executed=not self.stop, cooperative_headroom_stop=self.stop, policy_decisions=500*env.nworld)
        f.write(output / (label+".json"), dict(metrics=rows, status=status))
        return rows, dict(qpos=np.asarray(initial.data.qpos)[None]), status

    def author(self, bank=None):
        bank = deepcopy(bank or f.bank_document())
        self.supervisor.producer("bank", "author", {"bank.json": bank})
        return bank

    def qualify(self, goals=None, interface="motor_rates", nworld=6, catalog=None, frame=None, reward=None):
        self.author()
        c = config(movement_goals=goals or [goal()], movement_action=interface, nworld=nworld)
        extra = {} if catalog is None else dict(movement_goal_catalog=catalog)
        if frame is not None:
            extra["movement_frame"] = frame
        if reward is not None:
            extra["movement_reward"] = reward
        c.update(extra)
        output = self.output("validation")
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(c, self.budget, output, self.supervisor)
        files = {name: json.loads((output/name).read_text()) for name in ("validated-bank.json", "qualification.json")}
        self.supervisor.producer("qualified", "validate", files, movement_goals=c["movement_goals"],
            movement_action=c["movement_action"], nworld=nworld, **extra)
        return result, files["validated-bank.json"]

    def test_catalog_binding_is_full_normalized_unique_coverage_not_actual_world_order(self):
        bank, catalog = f.bank_document(), goal_catalog()
        original = deepcopy(catalog)
        normalized = [w._goals().validate_goal(item) for item in catalog]
        goals, spec = w._spec(config(movement_goals=[catalog[0]], movement_goal_catalog=catalog), bank)
        self.assertEqual(goals, normalized[:1])
        self.assertEqual(catalog, original)
        self.assertEqual(spec["movement_goal_sha256"], sorted(w._goals().goal_id(item) for item in catalog))
        self.assertEqual(set(spec["goal_requirements"]), set(spec["movement_goal_sha256"]))
        for operation, worlds in (("train", 32), ("native", 1)):
            actual = [catalog[5], catalog[1]]*16 if operation == "train" else [catalog[-1]]
            c = config() | dict(operation=operation, nworld=worlds, movement_goals=actual,
                movement_goal_catalog=list(reversed(normalized))+normalized[:2])
            returned, binding = w._spec(c, bank)
            self.assertEqual(returned, [w._goals().validate_goal(item) for item in actual])
            self.assertEqual(binding, spec)
        _, broadcast = w._spec(config(), bank)
        _, single_catalog = w._spec(config(movement_goal_catalog=[goal()]), bank)
        self.assertEqual(broadcast, single_catalog)

    def test_canonical_frame_is_explicit_gpu_only_and_absent_frame_keeps_old_spec_keys(self):
        bank = f.bank_document()
        _, physical = w._spec(config(), bank)
        _, canonical = w._spec(config(movement_frame=w.CANONICAL_FRAME), bank)
        self.assertNotIn("movement_frame", physical)
        self.assertNotIn("action_reflection", physical["positive_controller"])
        self.assertEqual(set(canonical), set(physical) | {"movement_frame"})
        self.assertEqual(canonical["controller_abi"], w.CANONICAL_ABI)
        self.assertEqual(physical["controller_abi"], w.ABI)
        self.assertEqual(canonical["positive_controller"]["action_reflection"]["applications"], 1)
        self.assertTrue({"src/boulder_v1/gpu_canonical_movement_env.py", "src/boulder_v1/movement_symmetry.py"}
            <= set(canonical["controller_sources_sha256"]))
        for frame in (None, "", "physical", "canonical_RF", True):
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "explicit movement_frame"):
                w._spec(config(movement_frame=frame), bank)
        for operation in ("native", "export", "select", "video"):
            c = config() | dict(operation=operation, movement_frame=w.CANONICAL_FRAME)
            with self.subTest(operation=operation), patch.object(w, "_legacy", side_effect=AssertionError("No producer access")):
                with self.assertRaisesRegex(NotImplementedError, "Canonical.*GPU.*unsupported"):
                    w._spec(c, bank)
                with self.assertRaisesRegex(NotImplementedError, "Canonical.*GPU.*unsupported"):
                    w.run(c, self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_canonical_metadata_pure_expectation_matches_actual_class_source_without_engine_imports(self):
        path = ROOT / "src/boulder_v1/gpu_canonical_movement_env.py"
        tree = ast.parse(path.read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GpuCanonicalMovementEnv")
        constructor = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        expressions = {node.targets[0].id: node.value for node in constructor.body if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("reflection", "mapping")}
        for interface in ("motor_rates", "posture_goals", "posture_rates"):
            fields = w._canonical_controller_fields(interface)
            scope = dict(SOURCE_OBSERVATION_VERSION=w.OBSERVATION, action_interface=interface)
            self.assertEqual(fields["observation_reflection"], eval(compile(ast.Expression(expressions["reflection"]), str(path), "eval"), scope))
            self.assertEqual(fields["actor_to_world"], eval(compile(ast.Expression(expressions["mapping"]), str(path), "eval"), scope))
        self.device.assert_not_called()

    def test_canonical_binding_and_environment_selection_check_actual_abi_observation_and_controller(self):
        bank = self.author()
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config(movement_frame=w.CANONICAL_FRAME, movement_action="posture_rates"),
                self.budget, self.output(), self.supervisor)
        self.assertTrue(result["training_gate"])
        env = self.envs[0]
        self.assertIsInstance(env, CanonicalEnv)
        contract = w.binding(env, result["binding"])
        self.assertEqual(contract["action"]["id"], w.CANONICAL_ABI)
        self.assertEqual(contract["observation"]["id"], w.CANONICAL_OBSERVATION)
        np.testing.assert_array_equal(self.calls[0][1], 0.)
        for field, value in (("abi", w.ABI), ("observation_version", w.OBSERVATION)):
            changed = deepcopy(env)
            changed.contracts[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "ABI mismatch"):
                w.binding(changed, result["binding"])
        for field in w._canonical_controller_fields("posture_rates"):
            changed = deepcopy(env)
            changed.contracts["controller"][field] = "wrong"
            with self.subTest(field=field), self.assertRaises(ValueError):
                w.binding(changed, result["binding"])

    def test_canonical_positive_inverts_rf_actions_once_and_keeps_physical_feedback_for_all_interfaces(self):
        bank, b = f.bank_document(), self.backend()
        b.mapper = lambda *args, **kwargs: SimpleNamespace(motor_requests=np.tile(np.linspace(-.3, .3, 25), (6, 1)))
        goals = [w._goals().validate_goal(goal(foot, "unload", "preparation_region", x))
            for foot, x in zip(("RF", "LF", "LF", "RF", "RF", "LF"), (.04, -.04, .03, -.03, .02, -.02))]
        for interface in ("motor_rates", "posture_goals", "posture_rates"):
            physical = Env(6, bank, goals=goals, action_interface=interface)
            canonical = CanonicalEnv(6, bank, goals=goals, action_interface=interface)
            state = self.legacy._initial(b, physical, 0)
            state.data.qpos[:, 0] = physical.goal_arrays["target_positions_m"][:, 0]
            state.stance.metrics["three_support_ready"][2] = False
            before = deepcopy(state)
            expected = w._positive(b, physical, state)(state)
            with patch.object(b, "reflect_action", wraps=b.reflect_action) as reflect:
                actor = w._positive(b, canonical, state)(state)
            rf = state.moving == 3
            if interface == "motor_rates":
                self.assertEqual(reflect.call_count, 1)
                decoded = np.where(rf[:, None], pure_symmetry().reflect_action(actor, canonical.motor_names), actor)
            else:
                reflect.assert_not_called()
                decoded = actor.copy()
                decoded[rf, 0] *= -1
                np.testing.assert_array_equal(actor[:, 1:], expected[:, 1:])
            np.testing.assert_array_equal(decoded, expected)
            np.testing.assert_array_equal(actor[~rf].view(np.uint64), expected[~rf].view(np.uint64))
            self.assertFalse(np.array_equal(actor[rf], expected[rf]))
            for original, after in zip(f.Jax.tree.leaves(before), f.Jax.tree.leaves(state), strict=True):
                np.testing.assert_array_equal(original, after)
        self.device.assert_not_called()

    def test_variant_two_contract_allowlist_rejects_all_other_mutations_and_nonfinite_fields(self):
        bank = f.bank_document()
        goals, physical_spec = w._spec(config(movement_action="posture_rates"), bank)
        _, spec = w._spec(config(movement_action="posture_rates", movement_frame=w.CANONICAL_FRAME), bank)
        source = w.binding(Env(6, bank, goals=goals, action_interface="posture_rates"), physical_spec)
        target = w.binding(CanonicalEnv(6, bank, goals=goals, action_interface="posture_rates"), spec)
        original = deepcopy((target, source))
        self.assertEqual(w._canonical_source_contract(target, source), source)
        self.assertEqual((target, source), original)
        paths = [("observation", key) for key in target["observation"]]
        paths += [("action", key) for key in target["action"]]
        paths += [("model_abi", key) for key in target["model_abi"]]
        paths += [("environment", key) for key in target["environment"] if key != "controller"]
        paths += [("environment", "controller", key) for key in target["environment"]["controller"]]
        paths += [("environment", "controller", "observation_reflection", key)
            for key in target["environment"]["controller"]["observation_reflection"]]
        paths += [("environment", "controller", "canonical_unknown"), ("canonical_unknown",), ("profile",),
            ("environment", "controller"), ("environment",), ("observation",), ("action",), ("model_abi",)]
        for path in paths:
            changed = deepcopy(target)
            node = changed
            for key in path[:-1]:
                node = node[key]
            value = node.get(path[-1])
            node[path[-1]] = not value if isinstance(value, bool) else "mutated"
            with self.subTest(path=path), self.assertRaises(ValueError):
                w._canonical_source_contract(changed, source)
        for path in (("observation", "id"), ("observation", "size"), ("action", "interface"),
                ("environment", "controller", "id"), ("environment", "controller", "revision"),
                ("environment", "controller", "canonical_input")):
            changed = deepcopy(source)
            node = changed
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = "unknown"
            with self.subTest(source_path=path), self.assertRaises(ValueError):
                w._canonical_source_contract(target, changed)
        for source_size in (671, 715):
            changed = deepcopy(source)
            changed["observation"]["size"] = source_size
            with self.assertRaises(ValueError):
                w._canonical_source_contract(target, changed)
        for pair in ((target, target), (source, target), (source, source)):
            with self.assertRaises(ValueError):
                w._canonical_source_contract(*pair)
        for value in (np.nan, np.inf, -np.inf):
            a, z = deepcopy(target), deepcopy(source)
            a["environment"]["bad"] = z["environment"]["bad"] = value
            with self.assertRaises(ValueError):
                w._canonical_source_contract(a, z)
        for key, value in (("physical_state_unchanged", 1), ("physical_action_history", 1)):
            changed = deepcopy(target)
            changed["environment"]["controller"]["observation_reflection"][key] = value
            with self.assertRaises(ValueError):
                w._canonical_source_contract(changed, source)
        changed = deepcopy(target)
        changed["observation"]["size"] = 718.
        with self.assertRaises(ValueError):
            w._canonical_source_contract(changed, source)

    def test_variant_two_requires_canonical_target_qualification_then_initializes_and_resumes(self):
        qualification, bank = self.qualify(interface="posture_rates", frame=w.CANONICAL_FRAME)
        goals, physical_spec = w._spec(config(movement_action="posture_rates"), bank)
        source = w.binding(Env(6, bank, goals=goals, action_interface="posture_rates"), physical_spec)
        manifest = dict(config=w._ppo_profile(3), contracts=source, fake_rollouts=142,
            curriculum=dict(teacher_free=True, stage=w.FAMILY, jobs=["past"], qualification_history=[], trained_geometry_ids=["past-geometry"]))
        self.supervisor.producer("physical-source", "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"fake-source"})
        c = config("train", bank_job="qualified", checkpoint_job="physical-source", checkpoint="checkpoint",
            movement_action="posture_rates", movement_frame=w.CANONICAL_FRAME, variant=2, updates=1, nworld=32)
        for variant in (0, 1):
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, "718-feature"):
                w.run(c | dict(variant=variant), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        with patch.object(w, "_device", return_value=self.backend()):
            trained = w.run(c, self.budget, self.output("canonical-train"), self.supervisor)
        name = trained["final_checkpoint"]
        saved = json.loads((self.root / "canonical-train" / name / "manifest.json").read_text())
        self.assertEqual(saved["fake_rollouts"], 1)
        self.assertEqual(saved["config"], w._ppo_profile(3, exploration=True))
        self.assertEqual(saved["contracts"]["action"]["id"], w.CANONICAL_ABI)
        record = saved["curriculum"]["parameter_initialization"]
        self.assertEqual(record["status"], "PARAMETER_INITIALIZATION_NOT_RESUME")
        self.assertEqual((record["frame_from"], record["frame_to"]), ("physical_world", w.CANONICAL_FRAME))
        self.assertFalse(record["qualified_resume"])
        self.assertEqual(record["inherited_interactions"], 0)
        self.assertEqual(record["deterministic_action_probe"]["frame"], "LF_raw_full_718")
        self.assertEqual(saved["curriculum"]["qualification_history"][-1]["binding"], qualification["binding"])
        self.supervisor.producer("canonical-trained", "train", {name+"/manifest.json": saved, name+"/state.npz": b"fake-canonical"})
        with self.assertRaisesRegex(ValueError, "718-feature"):
            w.run(c | dict(checkpoint_job="canonical-trained", checkpoint=name), self.budget, self.root, self.supervisor)
        with patch.object(w, "_device", return_value=self.backend()):
            resumed = w.run(c | dict(variant=0, checkpoint_job="canonical-trained", checkpoint=name),
                self.budget, self.output("canonical-resume"), self.supervisor)
        continued = json.loads((self.root / "canonical-resume" / resumed["final_checkpoint"] / "manifest.json").read_text())
        self.assertEqual(continued["config"], saved["config"])
        self.assertEqual(continued["fake_rollouts"], 2)

    def test_variant_two_has_no_source_or_target_qualification_exemptions(self):
        result, bank = self.qualify(interface="posture_rates")
        source = w.binding(self.envs[0], result["binding"])
        job = self.checkpoint(source)
        c = config("train", bank_job="qualified", checkpoint_job=job, checkpoint="checkpoint-0000000001",
            movement_action="posture_rates", movement_frame=w.CANONICAL_FRAME, variant=2, updates=1)
        with self.assertRaisesRegex(ValueError, "CURRENT"):
            w.run(c, self.budget, self.root, self.supervisor)
        for changes in (dict(movement_frame=None), dict(movement_action="motor_rates"), dict(movement_action="posture_goals"), dict(checkpoint_job=None)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                w.run(c | changes, self.budget, self.root, self.supervisor)
        no_frame = dict(c)
        del no_frame["movement_frame"]
        with self.assertRaisesRegex(ValueError, "Variant=2"):
            w.run(no_frame, self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_progress_reward_is_explicit_and_scoped_without_normalizing_old_specs(self):
        bank = f.bank_document()
        base = config(movement_frame=w.CANONICAL_FRAME, movement_action="posture_rates")
        _, old = w._spec(base, bank)
        _, new = w._spec(base | dict(movement_reward="progress_v2"), bank)
        self.assertNotIn("movement_reward", old)
        self.assertEqual(set(new), set(old) | {"movement_reward"})
        self.assertEqual(new["movement_reward"], "progress_v2")
        for key in set(old):
            self.assertEqual(new[key], old[key])
        self.assertNotIn("movement_reward", base)
        for reward in (None, "v1", "", "unknown", True, {}):
            with self.subTest(reward=reward), self.assertRaisesRegex(ValueError, "explicit movement_reward"):
                w._spec(base | dict(movement_reward=reward), bank)
        for changes in (dict(movement_frame=None), dict(movement_action="motor_rates"), dict(movement_action="posture_goals")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                w._spec(base | dict(movement_reward="progress_v2") | changes, bank)
        no_frame = config(movement_action="posture_rates", movement_reward="progress_v2")
        with self.assertRaisesRegex(ValueError, "canonical_LF_v2 posture_rates"):
            w._spec(no_frame, bank)
        for operation in ("native", "export", "select", "video"):
            with self.subTest(operation=operation), patch.object(w, "_legacy", side_effect=AssertionError("No producer access")):
                with self.assertRaises(NotImplementedError):
                    w.run(no_frame | dict(operation=operation), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_reward_initializer_allows_only_exact_canonical_v1_to_progress_spec_change(self):
        bank = f.bank_document()
        goals, spec = w._spec(config(movement_frame=w.CANONICAL_FRAME, movement_action="posture_rates"), bank)
        source = w.binding(CanonicalEnv(6, bank, goals=goals, action_interface="posture_rates"), spec)
        target = deepcopy(source)
        target["environment"]["reward_spec"] = w._goals().movement_reward_spec("progress_v2")
        original = deepcopy((target, source))
        self.assertEqual(w._reward_source_contract(target, source), source)
        self.assertEqual((target, source), original)
        paths = [("observation", key) for key in target["observation"]]
        paths += [("action", key) for key in target["action"]]
        paths += [("model_abi", key) for key in target["model_abi"]]
        paths += [("environment", key) for key in target["environment"] if key not in ("controller", "reward_spec")]
        paths += [("environment", "controller", key) for key in target["environment"]["controller"]]
        paths += [("environment", "reward_spec", key) for key in target["environment"]["reward_spec"]]
        paths += [("profile",), ("unknown",), ("environment", "reward_spec", "unknown_knob"),
            ("environment", "controller", "contact_threshold_N"), ("environment", "controller"), ("environment", "reward_spec")]
        for path in paths:
            changed = deepcopy(target)
            node = changed
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = "mutated"
            with self.subTest(path=path), self.assertRaises(ValueError):
                w._reward_source_contract(changed, source)
        for key in source["environment"]["reward_spec"]:
            changed = deepcopy(source)
            changed["environment"]["reward_spec"][key] = "mutated"
            with self.subTest(source_reward=key), self.assertRaises(ValueError):
                w._reward_source_contract(target, changed)
        for size in (617, 671, 715, 718.):
            changed = deepcopy(source)
            changed["observation"]["size"] = size
            with self.subTest(size=size), self.assertRaises(ValueError):
                w._reward_source_contract(target, changed)
        physical = deepcopy(source)
        physical["observation"]["id"], physical["action"]["id"] = w.OBSERVATION, w.ABI
        for a, z in ((target, physical), (source, target), (target, target), (source, source)):
            with self.assertRaises(ValueError):
                w._reward_source_contract(a, z)
        # The existing cross-frame migration must not acquire a reward exception.
        physical["environment"]["controller"].update(w.PHYSICAL_CONTROLLER_FIELDS)
        for key in ("canonical_input", "source_observation_version", "observation_reflection"):
            physical["environment"]["controller"].pop(key)
        with self.assertRaises(ValueError):
            w._canonical_source_contract(target, physical)
        for value in (np.nan, np.inf, -np.inf):
            a, z = deepcopy(target), deepcopy(source)
            a["environment"]["bad"] = z["environment"]["bad"] = value
            with self.assertRaises(ValueError):
                w._reward_source_contract(a, z)

    def test_variant_three_requires_new_qualification_and_exact_v1_source_then_initializes_and_resumes(self):
        qualification, bank = self.qualify(interface="posture_rates", frame=w.CANONICAL_FRAME, reward="progress_v2")
        env = self.envs[0]
        self.assertEqual(env.options["reward_profile"], "progress_v2")
        target = w.binding(env, qualification["binding"])
        source = deepcopy(target)
        source["environment"]["reward_spec"] = w._goals().movement_reward_spec("v1")
        manifest = dict(config=w._ppo_profile(3, exploration=True), contracts=source, fake_rollouts=142,
            curriculum=dict(teacher_free=True, stage=w.FAMILY, jobs=["past"], qualification_history=[], trained_geometry_ids=["source-geometry"]))
        self.supervisor.producer("v1-source", "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"fake-v1"})
        c = config("train", bank_job="qualified", checkpoint_job="v1-source", checkpoint="checkpoint", nworld=32,
            movement_action="posture_rates", movement_frame=w.CANONICAL_FRAME, movement_reward="progress_v2", variant=3, updates=1)
        for variant in (0, 1, 2):
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                w.run(c | dict(variant=variant), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(c, self.budget, self.output("reward-train"), self.supervisor)
        name = result["final_checkpoint"]
        saved = json.loads((self.root / "reward-train" / name / "manifest.json").read_text())
        self.assertEqual(saved["contracts"], target)
        self.assertEqual(saved["config"], w._ppo_profile(3, exploration=True))
        self.assertEqual(saved["fake_rollouts"], 1)
        record = saved["curriculum"]["parameter_initialization"]
        self.assertEqual(record["status"], "PARAMETER_INITIALIZATION_NOT_RESUME")
        self.assertEqual((record["reward_from"], record["reward_to"]), ("v1", "progress_v2"))
        self.assertEqual(record["reward_spec_from"], source["environment"]["reward_spec"])
        self.assertEqual(record["reward_spec_to"], target["environment"]["reward_spec"])
        self.assertFalse(record["qualified_resume"])
        self.assertEqual(record["inherited_interactions"], 0)
        self.assertEqual(record["deterministic_action_probe"]["feet"], ["LF", "RF"])
        self.assertEqual(saved["curriculum"]["qualification_history"][-1]["binding"], qualification["binding"])
        self.assertEqual(result["retained_checkpoint_RL_transitions"], 32*64)
        self.assertFalse(result["physical_policy_qualification"])
        self.supervisor.producer("progress-source", "train", {name+"/manifest.json": saved, name+"/state.npz": b"fake-v2"})
        with self.assertRaisesRegex(ValueError, "declared movement reward"):
            w.run(c | dict(checkpoint_job="progress-source", checkpoint=name), self.budget, self.root, self.supervisor)
        with patch.object(w, "_device", return_value=self.backend()):
            resumed = w.run(c | dict(variant=0, checkpoint_job="progress-source", checkpoint=name),
                self.budget, self.output("reward-resume"), self.supervisor)
        continued = json.loads((self.root / "reward-resume" / resumed["final_checkpoint"] / "manifest.json").read_text())
        self.assertEqual(continued["config"], saved["config"])
        self.assertEqual(continued["fake_rollouts"], 2)

    def test_variant_three_has_no_qualification_scope_or_checkpoint_exemptions(self):
        result, _ = self.qualify(interface="posture_rates", frame=w.CANONICAL_FRAME)
        source = w.binding(self.envs[0], result["binding"])
        self.assertEqual(self.envs[0].options["reward_profile"], "v1")
        job = self.checkpoint(source)
        c = config("train", bank_job="qualified", checkpoint_job=job, checkpoint="checkpoint-0000000001", updates=1,
            movement_action="posture_rates", movement_frame=w.CANONICAL_FRAME, movement_reward="progress_v2", variant=3)
        with self.assertRaisesRegex(ValueError, "CURRENT"):
            w.run(c, self.budget, self.root, self.supervisor)
        for changes in (dict(movement_reward=None), dict(movement_action="motor_rates"), dict(movement_action="posture_goals"),
                dict(movement_frame=None), dict(checkpoint_job=None)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                w.run(c | changes, self.budget, self.root, self.supervisor)
        without_reward = dict(c)
        without_reward.pop("movement_reward")
        with self.assertRaisesRegex(ValueError, "Variant=3"):
            w.run(without_reward, self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_catalog_bounds_membership_and_invalid_goals_fail_before_backend(self):
        self.author()
        for catalog in (None, [], {}, "goals", [goal()]*17):
            with self.subTest(catalog=catalog), self.assertRaisesRegex(ValueError, "movement_goal_catalog.*1..16"):
                w.run(config(movement_goal_catalog=catalog), self.budget, self.root, self.supervisor)
        with self.assertRaisesRegex(ValueError, "subset of movement_goal_catalog"):
            w.run(config(movement_goals=[goal(x=.3)], movement_goal_catalog=[goal()]),
                self.budget, self.root, self.supervisor)
        with self.assertRaisesRegex(ValueError, "objective"):
            w.run(config(movement_goal_catalog=[goal(), dict(goal(), objective="not-a-task")]),
                self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(self.budget.actual, dict(policy_decisions=0, optimizer_updates=0))

    def test_every_catalog_context_checked_even_if_not_in_actual_training_or_native_goals(self):
        bank, catalog = f.bank_document(), goal_catalog()
        contacts = dict(LH="left", RH="right", LF="left-foot", RF="right-foot")
        for start in bank["starts"]:
            start["contacts"] = deepcopy(contacts)
        _, spec = w._spec(config(movement_goals=[catalog[0]], movement_goal_catalog=catalog), bank)
        context = dict(layout_geometry_id=bank["layout"]["geometry_id"],
            physical_constraints_sha256=spec["physical_constraints_sha256"], source_contacts_sha256=self.legacy._digest(contacts))
        catalog[-1]["context"] = context
        for operation, worlds in (("validate", 6), ("train", 32), ("evaluate", 6), ("native", 1)):
            c = config() | dict(operation=operation, mode=w.OPERATIONS.get(operation, "pose_opt"),
                nworld=worlds, movement_goals=[catalog[0]], movement_goal_catalog=catalog)
            self.assertEqual(w._spec(c, bank)[1]["physical_constraints_sha256"], spec["physical_constraints_sha256"])
            for field, value, message in (("layout_geometry_id", "wrong", "actual bank geometry"),
                    ("physical_constraints_sha256", "0"*64, "physical limits.*preflight"),
                    ("source_contacts_sha256", "0"*64, "source contacts.*actual start")):
                changed = deepcopy(c)
                changed["movement_goal_catalog"][-1]["context"][field] = value
                with self.subTest(operation=operation, field=field), self.assertRaisesRegex(ValueError, message):
                    if operation == "native":
                        w._spec(changed, bank)
                    else:
                        with patch.object(self.legacy, "load_bank", return_value=bank):
                            w.run(changed, self.budget, self.root, self.supervisor)
            # A catalog claim must also hold for heldout sources, including during training.
            changed_bank = deepcopy(bank)
            changed_bank["starts"][-1]["contacts"] = dict(heldout="different")
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, "source contacts.*actual start"):
                w._spec(c, changed_bank)
        self.device.assert_not_called()

    def test_twelve_goal_six_scenario_catalog_qualifies_all_36_source_goal_pairs(self):
        bank, catalog = f.bank_document(), goal_catalog()
        for worlds in (6, 8):
            output = self.output("catalog"+str(worlds))
            budget = f.Budget()
            budget.job["quota"]["policy_decisions"] = 32*worlds*500
            self.envs.clear()
            self.calls.clear()
            with patch.object(self.legacy, "load_bank", return_value=bank), \
                    patch.object(w, "_device", return_value=self.backend()), \
                    patch.object(Env, "validate_preparation", autospec=True) as prepare, \
                    patch.object(self.legacy.core, "_save_traces", new=self.trace_writer):
                result = w.run(config(nworld=worlds, movement_goals=[catalog[0]], movement_goal_catalog=catalog),
                    budget, output, self.supervisor)
            self.assertTrue(result["training_gate"])
            self.assertEqual(len(result["source_evidence"]), 36)
            self.assertTrue(all(row["qualified"] for row in result["source_evidence"]))
            self.assertEqual(len(self.envs), 6)
            self.assertEqual(prepare.call_count, 6)
            self.assertEqual(len({id(env) for env in self.envs}), 6)
            self.assertEqual(budget.actual, dict(policy_decisions=12*worlds*500, optimizer_updates=0))
            self.assertEqual(budget.job["quota"]["policy_decisions"], 32*worlds*500)
            expected = {(start["id"], w._goals().goal_id(item)) for start in bank["starts"] for item in catalog}
            for arm, trial in result["trials"].items():
                self.assertEqual(len(trial["metrics"]), 6*worlds)
                self.assertEqual({(row["start_id"], row["movement_goal_sha256"]) for row in trial["metrics"]}, expected)
                self.assertEqual([row["world"] for row in trial["metrics"]], list(range(6*worlds)))
                self.assertEqual(trial["status"]["planned_batches"], 6)
                self.assertEqual(trial["status"]["executed_batches"], 6)
                self.assertEqual(trial["status"]["completed_batches"], 6)
                self.assertEqual(trial["status"]["recorded_rows"], trial["status"]["expected_rows"])
                self.assertEqual(trial["status"]["policy_decisions"], 6*worlds*500)
                self.assertEqual([status["batch"] for status in trial["batch_statuses"]], list(range(6)))
                for batch, env in enumerate(self.envs):
                    pair = catalog[2*batch:2*batch+2]
                    self.assertEqual(env.movement_goal_ids, [w._goals().goal_id(pair[i % 2]) for i in range(worlds)])
                    self.assertTrue((output / f"batch-{batch:02d}-{arm}.json").is_file())
            zero, positive = (result["trials"][arm]["metrics"] for arm in ("zero", "positive"))
            for z, p in zip(zero, positive):
                self.assertEqual((z["batch"], z["world"], z["match_signature"]), (p["batch"], p["world"], p["match_signature"]))
            with np.load(output / "traces.npz") as traces:
                self.assertEqual(set(traces.files), {f"batch-{batch:02d}-{arm}_qpos" for batch in range(6) for arm in ("zero", "positive")})
            preparation = json.loads((output / "preparation.json").read_text())
            self.assertEqual(len(preparation["batches"]), 6)
            for item in preparation["batches"]:
                self.assertTrue((output / item["preparation"]).is_file())
                measured = json.loads((output / item["trials"]).read_text())
                for trial in measured.values():
                    self.assertTrue(all(row["batch"] == item["batch"] for row in trial["metrics"]))
                    self.assertEqual([row["world"] for row in trial["metrics"]],
                        list(range(item["batch"]*worlds, (item["batch"]+1)*worlds)))
            for missing_goal, missing_start in ((catalog[-1], None), (catalog[-1], "h")):
                trials = deepcopy(result["trials"])
                missing = w._goals().goal_id(missing_goal)
                trials["positive"]["metrics"] = [row for row in trials["positive"]["metrics"] if not (
                    row["movement_goal_sha256"] == missing and (missing_start is None or row["start_id"] == missing_start))]
                self.assertFalse(w._qualification(result["binding"], bank, trials, result["controller"])["training_gate"])

    def test_catalog_maximum_and_odd_tail_keep_full_witnesses_within_validation_quota(self):
        for count in (5, 16):
            catalog, bank = goal_catalog(count), f.bank_document()
            budget = f.Budget()
            budget.job["quota"]["policy_decisions"] = 32*8*500
            with patch.object(self.legacy, "load_bank", return_value=bank), patch.object(w, "_device", return_value=self.backend()):
                result = w.run(config(nworld=8, movement_goals=[catalog[0]], movement_goal_catalog=catalog),
                    budget, self.output("count"+str(count)), self.supervisor)
            self.assertTrue(result["training_gate"])
            self.assertEqual(len(result["source_evidence"]), count*3)
            self.assertEqual(budget.actual["policy_decisions"], 2*((count+1)//2)*8*500)
            if count % 2:
                self.assertEqual(self.envs[-1].movement_goal_ids, [w._goals().goal_id(catalog[-1])]*8)

    def test_full_catalog_admission_accepts_ordered_training_subset_and_native_single_goal(self):
        catalog = goal_catalog()
        qualification, bank = self.qualify(goals=[catalog[0]], catalog=catalog)
        actual = [catalog[5]]*7 + [catalog[1]]*25
        c = config("train", bank_job="qualified", nworld=32, updates=1,
            movement_goals=actual, movement_goal_catalog=list(reversed(catalog)))
        returned, spec = w._spec(c, bank)
        self.assertEqual(len(returned), 32)
        self.assertEqual(spec, qualification["binding"])
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(c, self.budget, self.output("train"), self.supervisor)
        self.assertEqual(result["completed_updates"], 1)
        self.assertEqual(self.envs[-1].movement_goal_ids, [w._goals().goal_id(item) for item in actual])
        native = c | dict(operation="native", nworld=1, movement_goals=[catalog[-1]])
        returned, spec = w._spec(native, bank)
        self.assertEqual(len(returned), 1)
        self.assertEqual(spec, qualification["binding"])
        self.assertTrue(w._admission(native, bank, self.supervisor, spec)["training_gate"])
        for changed in (c | dict(movement_goal_catalog=catalog[:-1]),
                c | dict(movement_goal_catalog=catalog+[goal(x=.8)]),
                c | dict(movement_goals=[goal(x=.8)])):
            with self.assertRaisesRegex(ValueError, "CURRENT|subset of movement_goal_catalog"):
                w.run(changed, self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_catalog_evaluation_nine_passes_match_all_three_arms_without_trace_overwrite(self):
        catalog = goal_catalog(6)
        qualification, bank = self.qualify(goals=[catalog[0]], catalog=catalog)
        contract = w.binding(self.envs[0], qualification["binding"])
        job = self.checkpoint(contract)
        self.calls.clear()
        self.envs.clear()
        budget = f.Budget()
        budget.job["quota"]["policy_decisions"] = 10*6*500
        output = self.output("evaluation")
        with patch.object(w, "_device", return_value=self.backend()), \
                patch.object(self.legacy.core, "_save_traces", new=self.trace_writer):
            result = w.run(config("evaluate", phase="validation", bank_job="qualified", checkpoint_job=job,
                checkpoint="checkpoint-0000000001", movement_goals=[catalog[-1]], movement_goal_catalog=catalog),
                budget, output, self.supervisor)
        self.assertEqual(result["status"], "EVALUATION_FINISHED")
        self.assertTrue(result["physical_valid"])
        self.assertTrue(result["task_success"])
        self.assertEqual(budget.actual, dict(policy_decisions=9*6*500, optimizer_updates=0))
        self.assertEqual(len(self.envs), 3)
        self.assertEqual(len(self.calls), 9)
        expected_labels = {f"batch-{batch:02d}-{arm}" for batch in range(3) for arm in ("zero", "positive", "ppo")}
        self.assertEqual({call[0] for call in self.calls}, expected_labels)
        for label in expected_labels:
            self.assertTrue((output / (label+".json")).is_file())
        with np.load(output / "traces.npz") as traces:
            self.assertEqual(set(traces.files), {label+"_qpos" for label in expected_labels})
        self.assertEqual(len(result["strategy_comparisons"]), 54)
        for arm, trial in result["arms"].items():
            self.assertEqual(len(trial["metrics"]), 18)
            self.assertEqual(trial["status"]["completed_batches"], 3)
            self.assertEqual(trial["status"]["policy_decisions"], 3*6*500)
            for zero, row in zip(result["arms"]["zero"]["metrics"], trial["metrics"]):
                self.assertEqual((zero["world"], zero["match_signature"]), (row["world"], row["match_signature"]))
        for comparison in result["strategy_comparisons"]:
            self.assertEqual(comparison["match_signature"], result["arms"]["ppo"]["metrics"][comparison["world"]]["match_signature"])

    def test_oversized_catalog_evaluation_and_insufficient_reservation_fail_before_device(self):
        bank = f.bank_document()
        for count in (7, 12, 16):
            catalog = goal_catalog(count)
            with self.subTest(goals=count), patch.object(self.legacy, "load_bank", return_value=bank):
                with self.assertRaisesRegex(ValueError, "passes.*evaluate permits at most 10"):
                    w.run(config("evaluate", movement_goals=[catalog[0]], movement_goal_catalog=catalog),
                        self.budget, self.root, self.supervisor)
        catalog = goal_catalog(6)
        for operation, passes in (("validate", 6), ("evaluate", 9)):
            self.budget.job["quota"]["policy_decisions"] = passes*6*500-1
            with self.subTest(operation=operation), patch.object(self.legacy, "load_bank", return_value=bank):
                with self.assertRaisesRegex(ValueError, "Insufficient reserved policy decisions"):
                    w.run(config(operation, movement_goals=[catalog[0]], movement_goal_catalog=catalog),
                        self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(self.envs, [])
        self.assertEqual(self.budget.actual, dict(policy_decisions=0, optimizer_updates=0))

    def test_catalog_owners_are_collected_and_caches_cleared_between_measured_preparations(self):
        catalog, owners, prepared = goal_catalog(6), [], []
        backend = self.backend()
        def constructor(*args, **kwargs):
            self.assertTrue(all(owner() is None for owner in owners))
            env = Env(*args, **kwargs)
            env._compiled_reset = lambda: env  # Model the real owner's compiled-method cycle.
            owners.append(weakref.ref(env))
            return env
        backend.Env = constructor
        with patch.object(self.legacy, "load_bank", return_value=f.bank_document()), \
                patch.object(w, "_device", return_value=backend), \
                patch.object(Env, "validate_preparation", new=lambda env: prepared.append(id(env))), \
                patch.object(backend.jax, "clear_caches") as clear, patch.object(w.gc, "collect", wraps=w.gc.collect) as collect:
            result = w.run(config(movement_goals=[catalog[0]], movement_goal_catalog=catalog),
                self.budget, self.output(), self.supervisor)
        self.assertTrue(result["training_gate"])
        self.assertEqual(len(prepared), 3)
        self.assertEqual(clear.call_count, 3)
        self.assertEqual(collect.call_count, 3)
        self.assertTrue(all(owner() is None for owner in owners))

    def test_catalog_checks_every_batch_contract_and_actual_identity(self):
        catalog, backend = goal_catalog(4), self.backend()
        for index, field in enumerate(("controller", "gpu_option_overrides")):
            self.calls.clear()
            self.envs.clear()
            def constructor(*args, **kwargs):
                env = backend.Env(*args, **kwargs)
                if len(self.envs) == 2:
                    if field == "controller":
                        env.contracts[field]["changed"] = True
                    else:
                        env.identity[field]["ccd_tolerance"] = 2e-8
                return env
            changed = SimpleNamespace(**(vars(backend) | dict(Env=constructor)))
            with self.subTest(field=field), patch.object(self.legacy, "load_bank", return_value=f.bank_document()), \
                    patch.object(w, "_device", return_value=changed):
                with self.assertRaisesRegex(ValueError, "batch contract changed|identity differs from preflight"):
                    w.run(config(movement_goals=[catalog[0]], movement_goal_catalog=catalog),
                        self.budget, self.output("drift"+str(index)), self.supervisor)
            self.assertEqual([call[0] for call in self.calls], ["batch-00-zero", "batch-00-positive"])

    def test_catalog_later_failure_and_cooperative_stop_preserve_rows_and_block_qualification(self):
        catalog = goal_catalog(6)
        for index, cooperative in enumerate((False, True)):
            self.calls.clear()
            self.envs.clear()
            def evaluate(*args, **kwargs):
                label = args[5]
                self.stop = cooperative and label == "batch-01-zero"
                self.fail_positive = not cooperative and label == "batch-01-positive"
                rows, trace, status = self.evaluate(*args, **kwargs)
                if self.fail_positive:
                    status["horizon_executed"] = False
                return rows, trace, status
            with patch.object(self.legacy, "load_bank", return_value=f.bank_document()), \
                    patch.object(w, "_device", return_value=self.backend()), \
                    patch.object(self.legacy.core, "evaluate", side_effect=evaluate):
                result = w.run(config(movement_goals=[catalog[0]], movement_goal_catalog=catalog),
                    self.budget, self.output("stopped"+str(index)), self.supervisor)
            self.assertFalse(result["training_gate"])
            self.assertEqual(len(result["source_evidence"]), 18)
            if cooperative:
                self.assertEqual(len(self.envs), 2)
                self.assertEqual(len(result["trials"]["zero"]["metrics"]), 12)
                self.assertEqual(len(result["trials"]["positive"]["metrics"]), 6)
                self.assertTrue(result["trials"]["positive"]["status"]["cooperative_headroom_stop"])
                self.assertEqual(result["trials"]["positive"]["status"]["completed_batches"], 1)
                self.assertEqual(len(self.calls), 3)
            else:
                positive = result["trials"]["positive"]
                self.assertEqual(len(positive["metrics"]), 18)
                self.assertEqual(positive["status"]["completed_batches"], 2)
                self.assertFalse(positive["batch_statuses"][1]["horizon_executed"])
                self.assertTrue(all(not row["task_success"] for row in positive["metrics"][6:12]))
                self.assertEqual(len(self.calls), 6)

    def test_import_is_lazy_and_does_not_import_legacy_or_backend(self):
        spec = importlib.util.spec_from_file_location("isolated_movement_worker", ROOT / "scripts/movement_preparation_worker.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"scripts.long_stage2_worker": None}):
            spec.loader.exec_module(module)
        self.assertEqual(module.OPERATIONS, dict(validate="gpu_validate", train="gpu_train", evaluate="gpu_eval"))

    def test_unsupported_dispatch_and_halt_are_fail_closed_before_any_producer_or_backend(self):
        for operation in ("native", "export", "select", "video", "author", "import", None):
            with patch.object(w, "_legacy", side_effect=AssertionError("No legacy access")):
                with self.assertRaisesRegex(NotImplementedError, "718.*adapters"):
                    w.run(dict(operation=operation), self.budget, self.root, self.supervisor)
        with patch.object(self.budget, "check", side_effect=RuntimeError("IMMUTABLE HALT")):
            with self.assertRaisesRegex(RuntimeError, "IMMUTABLE HALT"):
                w.run(config(), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_validate_uses_new_predicates_two_measured_passes_and_unchanged_scene(self):
        source = self.author(f.bank_document(qualified=True))
        original = deepcopy(source)
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config(), self.budget, self.output(), self.supervisor)
        self.assertTrue(result["training_gate"])
        self.assertEqual([call[0] for call in self.calls], ["zero", "positive"])
        self.assertEqual(self.budget.actual["policy_decisions"], 2*6*500)
        self.assertEqual(self.budget.actual["optimizer_updates"], 0)
        self.assertEqual(source, original)
        env = self.envs[0]
        self.assertEqual(env.bank["fixture_metadata"]["scene"], source["fixture_metadata"]["scene"])
        self.assertTrue(callable(env.options["factory"].func))
        self.assertEqual(env.options["factory"].args, (env.bank,))
        self.assertFalse(any(key in env.options for key in ("target_collision", "next_contact_object", "model")))
        accepted = json.loads((self.root / "current/validated-bank.json").read_text())
        self.assertNotIn("stage2_qualification", accepted)
        self.assertEqual(accepted["fixture_metadata"]["mjcf_xml"], source["fixture_metadata"]["mjcf_xml"])
        self.assertEqual(accepted["starts"], source["starts"])
        self.assertEqual(len(result["source_evidence"]), 3)
        for zero, positive in zip(result["trials"]["zero"]["metrics"], result["trials"]["positive"]["metrics"]):
            self.assertEqual(zero["start_state_sha256"], positive["start_state_sha256"])
            self.assertEqual(zero["match_signature"], positive["match_signature"])
            self.assertEqual(positive["phase_work_J"], [1., 2., 3.])
            self.assertTrue(positive["task_success"])
            self.assertEqual(positive["stable_s"], .1)  # No legacy whole-episode .9 gate.

    def test_non_anchor_training_cannot_bypass_unimplemented_expansion_gate(self):
        for phase in ("layout_family", "qualified_randomization", "validation", "test"):
            with self.subTest(phase=phase), patch.object(w, "_legacy", side_effect=AssertionError("No producer access")):
                with self.assertRaisesRegex(NotImplementedError, "expansion.*only anchor"):
                    w.run(config("train", phase=phase, updates=1, checkpoint_job="policy", trace_job="evidence"),
                        self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(self.budget.actual, dict(policy_decisions=0, optimizer_updates=0))

    def test_unsupported_repeats_and_model_variants_fail_before_backend(self):
        for operation in ("validate", "train", "evaluate"):
            for changes, message in ((dict(repeats=2), "repeats=1"), (dict(repeats=0), "repeats=1"),
                                     (dict(repeats=True), "repeats=1"),
                                     (dict(model_variant="goal_relative_rates"), "model_variant='goal_relative'"),
                                     (dict(model_variant="legacy"), "model_variant='goal_relative'"),
                                     (dict(model_variant="unknown"), "model_variant='goal_relative'")):
                with self.subTest(operation=operation, changes=changes), \
                        patch.object(w, "_legacy", side_effect=AssertionError("No producer access")):
                    with self.assertRaisesRegex(ValueError, message):
                        w.run(config(operation, **changes), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(self.calls, [])

    def test_omitted_inherited_knobs_use_supported_defaults(self):
        self.author()
        c = config()
        for key in ("repeats", "model_variant"):
            del c[key]
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(c, self.budget, self.output(), self.supervisor)
        self.assertTrue(result["training_gate"])

    def test_positive_free_rates_use_cold_mapper_and_signed_posture_goals_have_no_direction_gate(self):
        bank = f.bank_document()
        for interface in ("motor_rates", "posture_goals"):
            c = config(movement_action=interface, movement_goals=[goal(x=-.5)])
            goals, _ = w._spec(c, bank)
            env = Env(6, bank, goals=goals, action_interface=interface)
            b = self.backend()
            state = self.legacy._initial(b, env, 0)
            state.data.qpos[:, 0] = env._bank_qpos[state.stance.start_index, 0] - .08
            state.stance.metrics["three_support_ready"][:] = True
            state.rate[:, 0] = .03
            for epoch in ("applied", "endpoint"):
                state.stance.metrics["target_force_"+epoch+"_N"][:] = 150.
            action = w._positive(b, env, state)(state)
            if interface == "motor_rates":
                np.testing.assert_array_equal(action[:, :25], .125)
                np.testing.assert_array_equal(action[:, 25], .5)
                args, kwargs = self.mapper_calls[-1]
                np.testing.assert_array_equal(args[0], env._bank_qpos[state.stance.start_index])
                np.testing.assert_array_equal(args[2], -.08)
                np.testing.assert_array_equal(args[3], 0.)
            else:
                np.testing.assert_allclose(action[:, :3], [[-.8, .5, 0]]*6)
                np.testing.assert_array_equal(action[:, 3:], 0.)
        region = goal(kind="preparation_region", objective="unload", x=.03)
        env = Env(6, bank, goals=[w._goals().validate_goal(region)], action_interface="posture_goals")
        state = self.legacy._initial(b, env, 0)
        state.data.qpos[:, 0] = env._bank_qpos[state.stance.start_index, 0] + .03
        np.testing.assert_allclose(w._positive(b, env, state)(state)[:, :3], [[.3, 1., 1.]]*6)

    def test_positive_feedback_holds_relief_or_clearance_until_measured_gates_allow_them(self):
        bank = f.bank_document()
        item = w._goals().validate_goal(goal(objective="unload", kind="preparation_region", x=.04))
        for interface in ("motor_rates", "posture_goals"):
            env = Env(6, bank, goals=[item], action_interface=interface)
            b = self.backend()
            state = self.legacy._initial(b, env, 0)._replace(support_fraction=np.full(6, .6))
            m = state.stance.metrics
            state.data.qpos[:, 0] = env._bank_qpos[state.stance.start_index, 0] + .04
            m["clearance_command_m"][:] = .002
            state.data.qpos[0, 0] -= .02  # Not at the measured pelvis target, even if the command has arrived.
            m["lateral_command_m"][:] = .04
            m["three_support_ready"][1] = False
            state.rate[2, -1] = -.030001
            m["target_force_applied_N"][:] = [151., 80., 80., 150.0001, 80., 150.]
            m["target_force_endpoint_N"][:] = [80., 80., 80., 80., 150.0001, 150.]
            policy = w._positive(b, env, state)
            action = policy(state)
            with self.subTest(interface=interface):
                if interface == "motor_rates":
                    np.testing.assert_array_equal(action[:, :25], .125)
                    np.testing.assert_allclose(action[:, 25], [0., 0., 0., .5, .5, .5])
                    args, _ = self.mapper_calls[-1]
                    np.testing.assert_array_equal(args[0], env._bank_qpos[state.stance.start_index])
                    np.testing.assert_allclose(args[2], .04)
                    np.testing.assert_allclose(args[3], [.002]*5+[.01])
                else:
                    np.testing.assert_allclose(action[:, 0], .4)
                    np.testing.assert_allclose(action[:, 1], [.4, .4, .4, 1., 1., 1.])
                    np.testing.assert_allclose(action[:, 2], [.2]*5+[1.])
                    np.testing.assert_array_equal(action[:, 3:], 0.)
                np.testing.assert_array_equal(state.support_fraction, .6)
                np.testing.assert_array_equal(m["clearance_command_m"], .002)
            # The same policy must consume new measurements, not cache its initial primitive action.
            state.data.qpos[:, 0] = env._bank_qpos[state.stance.start_index, 0] + .04
            m["three_support_ready"][:] = True
            state.rate[:] = 0.
            m["target_force_applied_N"][:] = m["target_force_endpoint_N"][:] = 150.
            action = policy(state)
            if interface == "motor_rates":
                np.testing.assert_array_equal(action[:, 25], .5)
                np.testing.assert_allclose(self.mapper_calls[-1][0][3], .01)
            else:
                np.testing.assert_allclose(action[:, :3], [[.4, 1., 1.]]*6)

    def test_positive_clearance_requires_both_force_epochs_finite(self):
        bank = f.bank_document()
        item = w._goals().validate_goal(goal(objective="unload", kind="preparation_region", x=.04))
        for interface in ("motor_rates", "posture_goals"):
            env = Env(6, bank, goals=[item], action_interface=interface)
            b = self.backend()
            state = self.legacy._initial(b, env, 0)
            state.data.qpos[:, 0] = env._bank_qpos[state.stance.start_index, 0] + .04
            m = state.stance.metrics
            m["clearance_command_m"][:] = .002
            m["target_force_applied_N"][:] = [np.nan, np.inf, -np.inf, 80., 80., 80.]
            m["target_force_endpoint_N"][:] = [80., 80., 80., np.nan, np.inf, -np.inf]
            action = w._positive(b, env, state)(state)
            with self.subTest(interface=interface):
                self.assertTrue(np.isfinite(action).all())
                if interface == "motor_rates":
                    np.testing.assert_array_equal(action[:, 25], .5)
                    np.testing.assert_allclose(self.mapper_calls[-1][0][3], .002)
                else:
                    np.testing.assert_allclose(action[:, :3], [[.4, 1., .2]]*6)

    def test_positive_feedback_descriptor_is_sealed_and_never_added_to_policy_authority(self):
        result, bank = self.qualify()
        descriptor = result["binding"]["positive_controller"]
        self.assertEqual(descriptor, w.POSITIVE_CONTROLLER)
        self.assertEqual(descriptor["id"], "movement_preparation_measured_geometry_v2")
        self.assertEqual(descriptor["revision"], 2)
        self.assertFalse(descriptor["direction_gate"])
        self.assertFalse(descriptor["teacher_targets"])
        self.assertFalse(descriptor["trajectory_labels"])
        self.assertEqual(descriptor["feedback"]["scope"], "independent_comparator_only_not_policy_gate")
        self.assertEqual(result["controller"], self.envs[0].contracts["controller"])
        self.assertNotIn("feedback", result["controller"])
        for field, value in (("root_x_error_max_m", .02), ("reference_rate_max_abs_rad_s", .04), ("target_force_max_N", 151.)):
            changed = deepcopy(w.POSITIVE_CONTROLLER)
            changed["feedback"][field] = value
            with self.subTest(field=field), patch.object(w, "POSITIVE_CONTROLLER", changed):
                with self.assertRaisesRegex(ValueError, "CURRENT"):
                    w.run(config("train", bank_job="qualified", updates=1), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_posture_rates_positive_exactly_matches_legacy_world_goals_and_restorative_rates(self):
        bank, b = f.bank_document(), self.backend()
        raw = [goal("LF", "unload", "preparation_region", -.004),
            goal("RF", "unload", "preparation_region", .004),
            goal("LF", x=-.1275-.003) | dict(desired_force_ratio=.3),
            goal("RF", x=.1275+.003) | dict(desired_force_ratio=.7),
            goal("LF", "rest", "preparation_region", .008),
            goal("RF", "recovery", "preparation_region", -.008)]
        raw[3]["next_contact"]["limb"] = "RH"
        goals, _ = w._spec(config(movement_action="posture_rates", movement_goals=raw), bank)
        env = Env(6, bank, goals=goals, action_interface="posture_rates")
        self.assertEqual(env.task_goal, "unload")
        state = self.legacy._initial(b, env, 0)
        cold = env._bank_qpos[state.stance.start_index]
        origins = cold[:, 0] + np.array([0., 0., -.1275, .1275, 0., 0.])
        lateral = np.clip(env.goal_arrays["target_positions_m"][:, 0]-origins, -.08, .08)
        fractions = np.asarray(env.goal_arrays["desired_force_ratios"])
        clearances = np.array([.01, .01, 0., 0., 0., 0.])
        rows = np.stack((lateral, fractions, clearances), axis=1)
        expected = self.legacy._world_goal_policy(b, env, rows)
        actual = w._positive(b, env, state)
        m = state.stance.metrics
        state.data.qpos[:, 0] = cold[:, 0] + lateral
        m["lateral_command_m"][:] = lateral - np.array([.001, -.001, .0005, -.0005, .00025, -.00025])
        state = state._replace(support_fraction=fractions + np.array([.03, .04, .02, .02, -.03, -.04]))
        m["clearance_command_m"][:] = [.009, .0095, .0005, .001, .0005, .001]
        state.rate[:, 0] = .03
        m["target_force_applied_N"][:] = m["target_force_endpoint_N"][:] = 150.
        action = actual(state)
        np.testing.assert_array_equal(action, expected(state))
        np.testing.assert_allclose(action[:, :3], np.array([[.2, .3, .5], [-.2, .4, .25],
            [.1, .2, -.25], [-.1, .2, -.5], [.05, -.3, -.25], [-.05, -.4, -.5]]))
        np.testing.assert_array_equal(action[:, 3:], 0.)
        state.data.qpos[0, 0] += .02
        m["three_support_ready"][[1, 4]] = False
        state.rate[2, -1] = -.030001
        state.rate[5, -1] = np.nan
        m["target_force_applied_N"][0] = 150.0001
        m["target_force_endpoint_N"][3] = np.inf
        action = actual(state)
        np.testing.assert_array_equal(action, expected(state))
        np.testing.assert_allclose(action[:, 1], [0., 0., 0., .2, -.3, -.4])
        np.testing.assert_allclose(action[:, 2], [0., 0., -.25, -.5, -.25, -.5])
        # Signed lateral rates are not reflected into a universal supportward direction.
        m["lateral_command_m"][:] = 0.
        action = actual(state)
        np.testing.assert_array_equal(action, expected(state))
        self.assertLess(action[0, 0], 0.)
        self.assertGreater(action[1, 0], 0.)
        self.assertEqual(self.mapper_calls, [])
        self.device.assert_not_called()

    def test_posture_rates_feedback_proof_is_bound_readonly_and_distinct_from_absolute_goals(self):
        proof = deepcopy(self.legacy.POSITIVE_CONTROL_POLICY)
        result, bank = self.qualify(interface="posture_rates")
        descriptor = result["binding"]["positive_controller"]
        self.assertEqual(descriptor["id"], "movement_preparation_posture_rates_feedback_v1")
        self.assertEqual(descriptor["branch"], "posture_rates_feedback")
        self.assertEqual(descriptor["rate_horizon_s"], .2)
        self.assertEqual(descriptor["goal_rate_scales_per_s"], [.025, -.5, .01])
        self.assertEqual(descriptor["feedback"], proof)
        self.assertEqual(descriptor["feedback"]["clearance_gate"]["target_force_max_N"], 150.)
        self.assertFalse(descriptor["direction_gate"])
        self.assertFalse(descriptor["teacher_targets"])
        self.assertFalse(descriptor["trajectory_labels"])
        self.assertEqual(self.legacy.POSITIVE_CONTROL_POLICY, proof)
        descriptor["feedback"]["clearance_gate"]["target_force_max_N"] = 9.
        self.assertEqual(self.legacy.POSITIVE_CONTROL_POLICY, proof)
        for interface in ("posture_goals", "motor_rates"):
            with self.assertRaisesRegex(ValueError, "CURRENT"):
                w.run(config("train", bank_job="qualified", updates=1, movement_action=interface),
                    self.budget, self.root, self.supervisor)
        _, spec = w._spec(config(movement_action="posture_rates"), bank)
        self.assertEqual(spec["positive_controller"]["feedback"], proof)
        self.assertTrue(w._admission(config("train", bank_job="qualified", movement_action="posture_rates"),
            bank, self.supervisor, spec)["training_gate"])
        self.device.assert_not_called()

    def test_posture_rates_718_active3_teacher_free_training_and_frozen_evaluation(self):
        name = self.trained_policy("posture_rates")
        self.assertEqual(self.learning.configs[-1].active_actions, 3)
        self.assertEqual(self.learning.configs[-1].initial_std, .2)
        self.assertEqual(self.learning.sizes, [718])
        self.calls.clear()
        updates = self.budget.actual["optimizer_updates"]
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config("evaluate", phase="validation", bank_job="qualified", checkpoint_job="trained",
                checkpoint=name, movement_action="posture_rates"), self.budget, self.output("evaluation"), self.supervisor)
        self.assertEqual(result["contracts"]["action"], dict(id=w.ABI, interface="posture_rates", size=26, active_actions=3))
        self.assertEqual(result["contracts"]["observation"]["size"], 718)
        self.assertEqual(result["goal_binding"]["positive_controller"]["branch"], "posture_rates_feedback")
        self.assertEqual([call[0] for call in self.calls], ["zero", "positive", "ppo"])
        np.testing.assert_array_equal(self.calls[-1][1], 0.)
        self.assertEqual(self.mapper_calls, [])
        self.assertEqual(self.budget.actual["optimizer_updates"], updates)
        self.assertFalse(result["stats_adaptation"])
        self.assertTrue(result["task_success"])

    def test_nontrivial_acquisition_vs_rest_maintenance_and_failed_physical(self):
        result, _ = self.qualify()
        self.assertTrue(all(row["nontrivial"] for row in result["source_evidence"]))
        self.maintenance = True
        goals = [goal(objective="rest", kind="preparation_region")]
        bank = f.bank_document()
        _, spec = w._spec(config(movement_goals=goals), bank)
        trials = deepcopy(result["trials"])
        for trial in trials.values():
            for row in trial["metrics"]:
                row.update(task_goal="rest", task_success=True, goal_ready_window_s=.6,
                    movement_goal_sha256=spec["movement_goal_sha256"][0])
                row["match_signature"]["movement_goal_sha256"] = spec["movement_goal_sha256"][0]
        maintenance = w._qualification(spec, bank, trials, result["controller"])
        self.assertTrue(maintenance["training_gate"])
        self.assertTrue(all(row["maintenance_only"] and not row["nontrivial"] for row in maintenance["source_evidence"]))
        trials["positive"]["metrics"][0]["physical_valid"] = False
        self.assertFalse(w._qualification(spec, bank, trials, result["controller"])["training_gate"])

    def test_actual_controlled_source_window_does_not_relabel_a_failed_zero_hold(self):
        result, bank = self.qualify()
        trials = deepcopy(result["trials"])
        trials["zero"]["metrics"][0].update(physical_valid=False, failure=6, readiness_s=0.,
            foot_load_applied_min_N=[300., 0.], foot_load_endpoint_min_N=[300., 0.])
        for row in trials["positive"]["metrics"]:
            row["four_support_source_window_max_s"] = .6
        updated = w._qualification(result["binding"], bank, trials, result["controller"])
        self.assertTrue(updated["training_gate"])
        self.assertFalse(updated["source_evidence"][0]["zero_whole_horizon_hold_valid"])
        self.assertTrue(updated["source_evidence"][0]["controlled_four_support_source_valid"])
        self.assertFalse(updated["trials"]["zero"]["metrics"][0]["physical_valid"])
        trials["positive"]["metrics"][0]["four_support_source_window_max_s"] = .499
        self.assertFalse(w._qualification(result["binding"], bank, trials, result["controller"])["training_gate"])

    def test_each_goal_needs_every_source_start_and_both_requested_feet(self):
        goals = [goal("LF"), goal("RF")]*3
        result, bank = self.qualify(goals)
        self.assertTrue(result["training_gate"])
        self.assertEqual(len(result["source_evidence"]), 6)
        del result["trials"]["positive"]["metrics"][1]
        self.assertFalse(w._qualification(result["binding"], bank, result["trials"], result["controller"])["training_gate"])

    def test_old_bank_qualification_and_goal_layout_mismatch_refused_before_backend(self):
        self.supervisor.producer("old", "validate", {"validated-bank.json": f.bank_document(qualified=True), "qualification.json": {}})
        with self.assertRaisesRegex(ValueError, "CURRENT"):
            w.run(config("train", bank_job="old", updates=1), self.budget, self.output(), self.supervisor)
        self.author()
        g = goal()
        g["context"] = dict(layout_geometry_id="different-actual-geometry")
        with self.assertRaisesRegex(ValueError, "actual bank geometry"):
            w.run(config(movement_goals=[g]), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_goal_seed_source_controller_and_interface_mismatches_rejected_before_backend(self):
        goals = [goal("LF"), goal("RF")]*3
        _, bank = self.qualify(goals)
        for changes in (dict(movement_goals=[goal(x=.4)]), dict(seed=1), dict(perturb=True),
                        dict(movement_action="posture_goals")):
            with self.assertRaisesRegex(ValueError, "CURRENT"):
                w.run(config("train", bank_job="qualified", updates=1, movement_goals=goals) | changes,
                    self.budget, self.root, self.supervisor)
        for key, value in (("starts", [dict(bank["starts"][0], qpos=[0.]*32), *bank["starts"][1:]]),
                           ("controller", dict(bank["controller"], changed=True))):
            changed = deepcopy(bank)
            changed[key] = value
            with patch.object(self.legacy, "load_bank", return_value=changed):
                with self.assertRaisesRegex(ValueError, "CURRENT"):
                    w.run(config("train", bank_job="qualified", updates=1, movement_goals=goals), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_production_control_source_drift_invalidates_seals_before_backend(self):
        result, _ = self.qualify()
        sources = result["binding"]["controller_sources_sha256"]
        self.assertEqual(set(sources), set(w.CONTROL_SOURCES))
        for path, digest in sources.items():
            self.assertTrue(path.startswith(("scripts/", "src/boulder_v1/")))
            self.assertNotIn("tests/", path)
            self.assertEqual(digest, self.legacy._sha(ROOT / path))
        sha = self.legacy._sha
        self.calls.clear()
        for source in w.CONTROL_SOURCES:
            def changed(path):
                return "f"*64 if Path(path) == ROOT / source else sha(path)
            for operation in ("train", "evaluate"):
                with self.subTest(source=source, operation=operation), patch.object(self.legacy, "_sha", side_effect=changed):
                    with self.assertRaisesRegex(ValueError, "CURRENT"):
                        w.run(config(operation, bank_job="qualified", updates=1,
                            phase="anchor" if operation == "train" else "validation"), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(len(self.envs), 1)
        self.assertEqual(self.calls, [])

    def test_six_world_coverage_reused_for_ordered_mixed_16_and_32_world_training(self):
        goals = [goal("LF"), goal("RF")]*3
        qualification, bank = self.qualify(goals)
        expected_ids = sorted({w._goals().goal_id(item) for item in goals})
        self.assertEqual(qualification["binding"]["movement_goal_sha256"], expected_ids)
        for worlds in (16, 32):
            ordered = [goal("RF")]*3 + [goal("LF")]* (worlds-3)
            with self.subTest(nworld=worlds), patch.object(w, "_device", return_value=self.backend()):
                result = w.run(config("train", nworld=worlds, bank_job="qualified", updates=1, movement_goals=ordered),
                    self.budget, self.output("train"+str(worlds)), self.supervisor)
            self.assertEqual(result["completed_updates"], 1)
            self.assertEqual(self.envs[-1].movement_goal_ids, [w._goals().goal_id(item) for item in ordered])
            self.assertTrue(self.envs[-1].options["train_only"])
            self.assertEqual(self.learning.configs[-1].active_actions, 26)
        _, broadcast = w._spec(config(movement_goals=[goal()]), bank)
        _, repeated = w._spec(config("train", nworld=32, movement_goals=[goal()]*32), bank)
        self.assertEqual(broadcast, repeated)

    def test_eight_world_coverage_reused_without_weakening_each_source_goal_witness(self):
        goals = [goal("LF"), goal("RF")]*4
        _, bank = self.qualify(goals, nworld=8)
        for worlds in (16, 32):
            c = config("train", bank_job="qualified", nworld=worlds, updates=1,
                movement_goals=[goal("RF"), goal("LF")]* (worlds//2))
            _, spec = w._spec(c, bank)
            self.assertTrue(w._admission(c, bank, self.supervisor, spec)["training_gate"])
            for missing_start in (None, "h"):
                report = deepcopy(bank["goal_qualification"])
                missing_goal = w._goals().goal_id(goal("RF"))
                for trial in report["trials"].values():
                    trial["metrics"] = [row for row in trial["metrics"] if not (
                        row["movement_goal_sha256"] == missing_goal and (missing_start is None or row["start_id"] == missing_start))]
                changed = dict(bank, goal_qualification=report)
                identity = "missing-"+str(worlds)+"-"+str(missing_start)
                self.supervisor.producer(identity, "validate", {"qualification.json": report, "validated-bank.json": changed},
                    movement_goals=goals, nworld=8)
                with patch.object(self.legacy, "load_bank", return_value=changed):
                    with self.assertRaisesRegex(ValueError, "actual matched source/goal/controller evidence"):
                        w.run(c | dict(bank_job=identity), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_test_phase_guard_never_accepts_legacy_selection_or_crosses_backend(self):
        self.author()
        f.write(self.root / "POLICY_SELECTED.json", dict(observation_size=671, policy_job="old"))
        with self.assertRaisesRegex(NotImplementedError, "POLICY_SELECTED.*selection adapter"):
            w.run(config(phase="test"), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_missing_evaluator_callback_fails_before_backend(self):
        self.author()
        with patch.object(self.legacy, "evaluate", lambda *args: None):
            with self.assertRaisesRegex(NotImplementedError, "row_classifier"):
                w.run(config(), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_fresh_training_dynamic_718_active26_or3_checkpoint_history_and_no_stage3(self):
        qualification, bank = self.qualify()
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config("train", bank_job="qualified", updates=17), self.budget, self.output("train"), self.supervisor)
        self.assertEqual(self.learning.sizes, [718])
        self.assertEqual(len(self.learning.saved), 2)
        self.assertEqual(self.learning.configs[-1].active_actions, 26)
        self.assertEqual(self.learning.configs[-1].initial_std, .4)
        self.assertEqual(result["completed_updates"], 17)
        self.assertEqual(result["PPO_optimizer_attempts"], 68)
        self.assertFalse(result["stage3_qualified"])
        self.assertEqual(result["contracts"]["profile"], "baseline")
        metrics = json.loads((self.root / "train/metrics.jsonl").read_text().splitlines()[0])
        self.assertIn("phase_duration_s", metrics["goal_phase_rows"][0])
        for row in metrics["goal_phase_rows"]:
            for key in ("success", "task_success", "unload_success", "redistribution_success"):
                self.assertFalse(row[key])
        manifest = json.loads((self.root / "train" / result["final_checkpoint"] / "manifest.json").read_text())
        self.assertEqual(manifest["curriculum"]["qualification_history"][0]["binding"], qualification["binding"])
        self.assertNotIn("movement_goal_sha256", manifest["contracts"]["observation"])
        goals, spec = w._spec(config(movement_action="posture_goals"), bank)
        env = Env(6, bank, goals=goals, action_interface="posture_goals")
        self.assertEqual(w.binding(env, spec)["action"]["active_actions"], 3)

    def checkpoint(self, contract, *, size=718):
        contract = deepcopy(contract)
        contract["observation"]["size"] = size
        manifest = dict(config=w._ppo_profile(contract["action"]["active_actions"]),
            contracts=contract, curriculum=dict(teacher_free=True, trained_geometry_ids=[]))
        self.supervisor.producer("policy"+str(size), "train", {"checkpoint-0000000001/manifest.json": manifest,
            "checkpoint-0000000001/state.npz": b"fake-not-a-model"})
        return "policy"+str(size)

    def trained_policy(self, interface="motor_rates"):
        self.qualify(interface=interface)
        output = self.output("train")
        with patch.object(w, "_device", return_value=self.backend()):
            trained = w.run(config("train", bank_job="qualified", movement_action=interface, updates=1),
                self.budget, output, self.supervisor)
        name = trained["final_checkpoint"]
        manifest = json.loads((output / name / "manifest.json").read_text())
        self.supervisor.producer("trained", "train", {name+"/manifest.json": manifest,
            name+"/state.npz": b"fake-not-a-model"}, movement_goals=[goal()], movement_action=interface)
        return name

    def test_frozen_evaluation_only_three_new_arms_and_physical_or_task_failure_retained(self):
        name = self.trained_policy()
        self.calls.clear()
        self.fail_physical = True
        before = self.budget.actual["optimizer_updates"]
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config("evaluate", phase="validation", bank_job="qualified",
                checkpoint_job="trained", checkpoint=name), self.budget, self.output("evaluation"), self.supervisor)
        self.assertEqual(list(result["arms"]), ["zero", "positive", "ppo"])
        self.assertEqual([call[0] for call in self.calls], ["zero", "positive", "ppo"])
        self.assertFalse(result["task_success"])
        self.assertFalse(result["physical_valid"])
        self.assertFalse(result["legacy_comparators"]["available"])
        self.assertFalse(result["legacy_comparators"]["fabricated_zero"])
        self.assertFalse(result["stats_adaptation"])
        self.assertEqual(self.budget.actual["optimizer_updates"], before)
        self.assertEqual(result["arms"]["ppo"]["metrics"][0]["phase_duration_s"], [3., 6.4, .6])
        self.assertEqual(len(result["strategy_comparisons"]), 18)
        for comparison in result["strategy_comparisons"]:
            self.assertFalse(comparison["eligible"])
            self.assertEqual(comparison["pareto_relation"], "ineligible")
            self.assertIsNone(comparison["metric_deltas_b_minus_a"])
            self.assertFalse(comparison["strategies"]["b"]["physical_valid"])

    def test_evaluation_compares_only_matched_measured_quality_without_universal_ranking(self):
        name = self.trained_policy()
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config("evaluate", phase="validation", bank_job="qualified", checkpoint_job="trained", checkpoint=name),
                self.budget, self.output("evaluation"), self.supervisor)
        comparisons = result["strategy_comparisons"]
        self.assertEqual(len(comparisons), 18)
        for comparison in comparisons:
            self.assertEqual(comparison["pareto_metrics"], {})
            self.assertNotIn("score", comparison)
            if comparison["arms"][0] == "zero":
                self.assertFalse(comparison["eligible"])
                self.assertIn("a.task_success", comparison["ineligible_reasons"])
                continue
            self.assertEqual(comparison["arms"], ["positive", "ppo"])
            self.assertTrue(comparison["eligible"])
            self.assertEqual(comparison["pareto_relation"], "not_requested")
            self.assertEqual(comparison["match_signature"],
                result["arms"]["ppo"]["metrics"][comparison["world"]]["match_signature"])
            deltas = comparison["metric_deltas_b_minus_a"]
            self.assertEqual(deltas["totals"]["total_work_J"], -2.)
            self.assertEqual(deltas["phases"]["contact_transition"]["total_work_J"], -1.)
            self.assertIsNone(deltas["totals"]["final_stable_quality"])
            self.assertIsNone(deltas["phases"]["contact_transition"]["arm_peak_Nm"])
            self.assertIsNone(deltas["phases"]["movement_preparation"]["total_work_J"])
            self.assertIsNone(comparison["strategies"]["b"]["phases"]["movement_preparation"]["total_work_J"])
        saved = json.loads((self.root / "evaluation/evaluation.json").read_text())
        self.assertEqual(saved["strategy_comparisons"], comparisons)

    def test_failed_cheap_ppo_and_missing_arms_are_not_efficiency_wins(self):
        name = self.trained_policy()
        self.fail_ppo = True
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config("evaluate", phase="validation", bank_job="qualified", checkpoint_job="trained", checkpoint=name),
                self.budget, self.output("failed-eval"), self.supervisor)
        self.assertFalse(result["task_success"])
        for comparison in result["strategy_comparisons"]:
            if comparison["arms"][1] == "ppo":
                self.assertFalse(comparison["eligible"])
                self.assertIn("b.task_success", comparison["ineligible_reasons"])
                self.assertEqual(comparison["strategies"]["b"]["totals"]["total_work_J"], 0.)
                self.assertIsNone(comparison["metric_deltas_b_minus_a"])
        self.stop = True
        with patch.object(w, "_device", return_value=self.backend()):
            stopped = w.run(config("evaluate", phase="validation", bank_job="qualified", checkpoint_job="trained", checkpoint=name),
                self.budget, self.output("stopped-eval"), self.supervisor)
        self.assertEqual(stopped["status"], "COOPERATIVE_STOP")
        self.assertEqual(stopped["strategy_comparisons"], [])
        self.assertEqual(list(stopped["arms"]), ["zero"])

    def test_evaluation_refuses_mismatched_comparison_signatures(self):
        name = self.trained_policy()
        original = w._trials
        def changed(*args, **kwargs):
            trials = original(*args, **kwargs)
            trials["ppo"]["metrics"][0]["match_signature"]["physical_constraints_sha256"] = "f"*64
            return trials
        with patch.object(w, "_device", return_value=self.backend()), patch.object(w, "_trials", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "match_signature mismatch"):
                w.run(config("evaluate", phase="validation", bank_job="qualified", checkpoint_job="trained", checkpoint=name),
                    self.budget, self.output("evaluation"), self.supervisor)
        self.assertFalse((self.root / "evaluation/evaluation.json").exists())

    def test_exact_resume_preserves_qualification_history_and_posture_active3_std(self):
        name = self.trained_policy("posture_goals")
        self.assertEqual(self.learning.configs[-1].active_actions, 3)
        self.assertEqual(self.learning.configs[-1].initial_std, .2)
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config("train", bank_job="qualified", updates=1, movement_action="posture_goals",
                checkpoint_job="trained", checkpoint=name), self.budget, self.output("resume"), self.supervisor)
        path = self.root / "resume" / result["final_checkpoint"] / "manifest.json"
        manifest = json.loads(path.read_text())
        self.assertEqual(len(manifest["curriculum"]["qualification_history"]), 2)
        self.assertEqual(manifest["config"]["active_actions"], 3)

    def test_only_explicit_training_variants_are_allowed_and_non_anchor_gate_stays_closed(self):
        for operation in w.OPERATIONS:
            for variant in (-1, 4, True, 1., "1", None, *(() if operation == "train" else (1, 2, 3))):
                with self.subTest(operation=operation, variant=variant), \
                        patch.object(w, "_legacy", side_effect=AssertionError("No producer access")):
                    with self.assertRaisesRegex(ValueError, "forbidden parameter transfer"):
                        w.run(config(operation, variant=variant), self.budget, self.root, self.supervisor)
        with patch.object(w, "_legacy", side_effect=AssertionError("No producer access")):
            with self.assertRaisesRegex(NotImplementedError, "only anchor"):
                w.run(config("train", variant=1, phase="layout_family"), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(self.budget.actual, dict(policy_decisions=0, optimizer_updates=0))

    def test_fresh_exploration_profiles_keep_exact_718_contract_and_zero_counters(self):
        bank, b = f.bank_document(), self.backend()
        for interface, baseline_std in (("motor_rates", .4), ("posture_goals", .2), ("posture_rates", .2)):
            goals, spec = w._spec(config(movement_action=interface), bank)
            contract = w.binding(Env(6, bank, goals=goals, action_interface=interface), spec)
            for variant, std, entropy in ((0, baseline_std, .001), (1, .5, .01)):
                with self.subTest(interface=interface, variant=variant):
                    learner, cfg, history = w._learner(b, config("train", variant=variant), contract, None)
                    self.assertEqual(cfg.initial_std, std)
                    self.assertEqual(cfg.entropy_coefficient, entropy)
                    self.assertEqual(cfg.actor_mean_bound, 2.)
                    np.testing.assert_allclose(np.exp(learner.params["log_std"]), std)
                    for name in ("step", "accepted", "rejected", "rollouts", "environment_transitions", "simulated_seconds", "bc_attempts"):
                        self.assertEqual(getattr(learner, name), 0)
                    self.assertEqual(history["trained_geometry_ids"], [])
                    self.assertNotIn("parameter_initialization", history)

    def test_variant_zero_continues_exploration_configuration_between_jobs(self):
        self.qualify(interface="posture_rates")
        with patch.object(w, "_device", return_value=self.backend()):
            first = w.run(config("train", bank_job="qualified", movement_action="posture_rates", nworld=32,
                updates=1, variant=1), self.budget, self.output("exploration"), self.supervisor)
        name = first["final_checkpoint"]
        manifest = json.loads((self.root / "exploration" / name / "manifest.json").read_text())
        self.assertEqual(manifest["config"], w._ppo_profile(3, exploration=True))
        self.supervisor.producer("exploration-source", "train", {name+"/manifest.json": manifest,
            name+"/state.npz": b"fake-exploration"}, movement_goals=[goal()], movement_action="posture_rates", variant=1)
        with patch.object(w, "_device", return_value=self.backend()):
            resumed = w.run(config("train", bank_job="qualified", movement_action="posture_rates", nworld=32,
                updates=1, variant=0, checkpoint_job="exploration-source", checkpoint=name),
                self.budget, self.output("continued"), self.supervisor)
        continued = json.loads((self.root / "continued" / resumed["final_checkpoint"] / "manifest.json").read_text())
        self.assertEqual(continued["config"], manifest["config"])
        self.assertEqual(continued["fake_rollouts"], 2)
        self.assertEqual(len(continued["curriculum"]["qualification_history"]), 2)
        self.assertEqual(resumed["RL_transitions"], 32*64)
        self.assertFalse(resumed["physical_policy_qualification"])

    def test_variant_one_authenticates_same_718_source_and_records_initialization_not_resume(self):
        name = self.trained_policy("posture_rates")
        source_manifest = json.loads((self.root / "train" / name / "manifest.json").read_text())
        self.budget.job["id"] = "parameter-initialized"
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config("train", bank_job="qualified", movement_action="posture_rates", nworld=32,
                updates=1, variant=1, checkpoint_job="trained", checkpoint=name),
                self.budget, self.output("initialized"), self.supervisor)
        manifest = json.loads((self.root / "initialized" / result["final_checkpoint"] / "manifest.json").read_text())
        self.assertEqual(manifest["contracts"], source_manifest["contracts"])
        self.assertEqual(manifest["config"], w._ppo_profile(3, exploration=True))
        self.assertEqual(manifest["fake_rollouts"], 1)
        history, record = manifest["curriculum"], manifest["curriculum"]["parameter_initialization"]
        self.assertEqual(history["jobs"], ["parameter-initialized"])
        self.assertEqual(len(history["qualification_history"]), 1)
        self.assertEqual(record["status"], "PARAMETER_INITIALIZATION_NOT_RESUME")
        self.assertFalse(record["qualified_resume"])
        self.assertEqual(record["source_manifest_config"], source_manifest["config"])
        self.assertEqual(record["source_curriculum_provenance"], source_manifest["curriculum"])
        frozen = self.legacy._checkpoint(config("train", checkpoint_job="trained", checkpoint=name), self.supervisor)
        self.assertEqual(record["source"], frozen)
        self.assertEqual(record["inherited_interactions"], 0)
        self.assertTrue(record["deterministic_actor_mean_preserved"])
        self.assertTrue(record["deterministic_action_probe"]["exact_equal"])
        self.assertEqual(result["retained_checkpoint_RL_transitions"], 32*64)
        self.assertEqual(result["PPO_optimizer_attempts"], 4)
        self.assertEqual(result["BC_attempts"], 0)

    def test_parameter_initialization_copies_only_actor_hidden_stats_and_rebuilds_optimizer(self):
        b, bank = self.backend(), f.bank_document()
        goals, spec = w._spec(config(movement_action="posture_rates"), bank)
        contract = w.binding(Env(6, bank, goals=goals, action_interface="posture_rates"), spec)
        cfg = b.g.PPOConfig(**w._ppo_profile(3))
        source = b.g.init_learner(718, config=cfg)
        stats_type = namedtuple("Stats", "count mean m2")
        source = source._replace(params=dict(hidden=[np.full((718, 2), .25)],
            actor=dict(w=np.full((2, 26), .03), b=np.arange(26)/100), critic=dict(w=np.full((2, 1), 9.)),
            log_std=np.full(26, -3.)), stats=stats_type(200., np.linspace(-.1, .1, 718), np.ones(718)),
            opt_state=dict(count=np.array(568), moments=[np.ones(3)]), step=568, accepted=562, rejected=6,
            rollouts=142, environment_transitions=290816, simulated_seconds=5816.32)
        history = dict(teacher_free=True, stage=w.FAMILY, qualification_history=[dict(old="seal")],
            trained_geometry_ids=["source-geometry"], jobs=["source-job"])
        manifest = dict(config=w._ppo_profile(3), contracts=contract, curriculum=history)
        checkpoint = (self.root / "synthetic-source", dict(state_sha256="a"*64, checkpoint_manifest_sha256="b"*64), manifest)
        with patch.object(b.g, "load_checkpoint", return_value=(source, cfg, manifest)) as load:
            learner, new_cfg, current = w._learner(b, config("train", variant=1), contract, checkpoint)
        load.assert_called_once_with(checkpoint[0], expected_contracts=contract)
        for key in ("hidden", "actor"):
            for actual, expected in zip(f.Jax.tree.leaves(learner.params[key]), f.Jax.tree.leaves(source.params[key]), strict=True):
                np.testing.assert_array_equal(actual, expected)
        self.assertIs(learner.stats, source.stats)
        np.testing.assert_array_equal(learner.params["critic"]["w"], 1.)
        np.testing.assert_allclose(np.exp(learner.params["log_std"]), .5)
        self.assertEqual(new_cfg.entropy_coefficient, .01)
        for value in f.Jax.tree.leaves(learner.opt_state):
            np.testing.assert_array_equal(value, 0)
        for name in ("step", "accepted", "rejected", "rollouts", "environment_transitions", "simulated_seconds", "bc_attempts"):
            self.assertEqual(getattr(learner, name), 0)
        self.assertEqual(source.environment_transitions, 290816)
        self.assertEqual(int(source.opt_state["count"]), 568)
        self.assertEqual(current["jobs"], [])
        self.assertEqual(current["trained_geometry_ids"], [])
        self.assertEqual(current["qualification_history"], [])
        self.assertTrue(w._exposed_geometry(dict(curriculum=current), dict(layout=dict(partition="validation", geometry_id="source-geometry"))))
        for bad_source, bad_cfg, bad_manifest, message in (
                (source._replace(bc_attempts=1), cfg, manifest, "BC is forbidden"),
                (source, cfg, manifest | dict(curriculum=history | dict(teacher_free=False)), "teacher-free"),
                (source, cfg, manifest | dict(contracts=contract | dict(profile="changed")), "authenticated")):
            with self.subTest(message=message), patch.object(b.g, "load_checkpoint", return_value=(bad_source, bad_cfg, bad_manifest)):
                with self.assertRaisesRegex(ValueError, message):
                    w._learner(b, config("train", variant=1), contract, checkpoint)
        with patch.object(b.g, "load_checkpoint", return_value=(source, cfg, manifest)), \
                patch.object(b.g, "infer", side_effect=lambda policy, obs, config: np.full((8, 26), config.initial_std)):
            with self.assertRaisesRegex(ValueError, "changed deterministic actor"):
                w._learner(b, config("train", variant=1), contract, checkpoint)

    def test_unknown_checkpoint_profiles_and_671_initialization_rejected_before_backend(self):
        result, bank = self.qualify(interface="posture_rates")
        contract = w.binding(self.envs[0], result["binding"])
        profile = w._ppo_profile(3)
        invalid = [dict(profile, **{field: value}) for field, value in (("initial_std", .3),
            ("entropy_coefficient", .01), ("learning_rate", .001), ("actor_mean_bound", 0.), ("epochs", 3), ("unknown", 1))]
        for index, cfg in enumerate(invalid):
            manifest = dict(config=cfg, contracts=contract, curriculum=dict(teacher_free=True, trained_geometry_ids=[]))
            identity = "unknown-profile-"+str(index)
            self.supervisor.producer(identity, "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"fake"})
            for variant in (0, 1):
                with self.subTest(config=cfg, variant=variant), self.assertRaisesRegex(ValueError, "known movement PPO"):
                    w.run(config("train", bank_job="qualified", movement_action="posture_rates", updates=1,
                        checkpoint_job=identity, checkpoint="checkpoint", variant=variant), self.budget, self.root, self.supervisor)
        identity = self.checkpoint(contract, size=671)
        with self.assertRaisesRegex(ValueError, "718-feature"):
            w.run(config("train", bank_job="qualified", movement_action="posture_rates", updates=1,
                checkpoint_job=identity, checkpoint="checkpoint-0000000001", variant=1), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(len(self.envs), 1)

    def test_short_stable_window_missing_source_or_motionless_acquisition_cannot_qualify(self):
        result, bank = self.qualify()
        spec, controller = result["binding"], result["controller"]
        for arm, key, value in (("positive", "goal_ready_window_s", .499),
                                ("positive", "task_success", False), ("zero", "readiness_s", .499),
                                ("zero", "source_preparation_valid", False), ("zero", "task_success", True)):
            trials = deepcopy(result["trials"])
            trials[arm]["metrics"][0][key] = value
            self.assertFalse(w._qualification(spec, bank, trials, controller)["training_gate"])

    def test_full_initial_hash_includes_reference_not_only_qpos(self):
        self.author()
        with patch.object(w, "_device", return_value=self.backend()):
            first = w.run(config(), self.budget, self.output("first"), self.supervisor)
            with patch.object(Env, "reference_offset", .01):
                second = w.run(config(), self.budget, self.output("second"), self.supervisor)
        first_row, second_row = [result["trials"]["zero"]["metrics"][0] for result in (first, second)]
        self.assertNotEqual(first_row["start_state_sha256"], second_row["start_state_sha256"])

    def test_unique_world_goals_do_not_claim_unmeasured_source_goal_cross_product(self):
        self.author()
        for worlds in (6, 8):
            incomplete = [goal(foot) for foot in ("LF", "LF", "RF", "RF", "LF", "RF")] if worlds == 6 else [
                goal(foot) for foot in ("LF", "LF", "LF", "RF", "LF", "RF", "LF", "LF")]
            cases = ([dict(goal(), id="distinct-"+str(index)) for index in range(worlds)], incomplete)
            for goals in cases:
                with self.subTest(nworld=worlds, goal_ids=[item["id"] for item in goals]):
                    with self.assertRaisesRegex(ValueError, "Cartesian source/goal.*multi-batch"):
                        w.run(config(nworld=worlds, movement_goals=goals), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(self.envs, [])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.budget.actual, dict(policy_decisions=0, optimizer_updates=0))

    def test_eight_world_coverage_uses_actual_assignments_including_extra_source_pair(self):
        goals = [goal("LF"), goal("LF"), goal("LF"), goal("RF"), goal("LF"), goal("RF"), goal("RF"), goal("LF")]
        result, _ = self.qualify(goals, nworld=8)
        self.assertTrue(result["training_gate"])
        self.assertEqual(len(result["source_evidence"]), 6)
        self.assertEqual(self.budget.actual["policy_decisions"], 2*8*500)

    def test_nonfinite_proposal_retains_checkpoint_and_reports_actual_not_retained_work(self):
        self.qualify()
        self.learning.finite = False
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(config("train", bank_job="qualified", updates=1), self.budget, self.output("failed"), self.supervisor)
        self.assertEqual(result["status"], "SCIENTIFIC_FAILURE")
        self.assertEqual(result["completed_updates"], 0)
        self.assertEqual(result["RL_transitions"], 6*64)
        self.assertEqual(result["retained_checkpoint_RL_transitions"], 0)
        self.assertEqual(result["PPO_optimizer_attempts"], 4)
        manifest = json.loads((self.root / "failed" / result["final_checkpoint"] / "manifest.json").read_text())
        self.assertEqual(manifest["curriculum"]["trained_geometry_ids"], [])

    def test_cooperative_validation_stop_is_unqualified_not_a_positive_success(self):
        self.stop = True
        result, _ = self.qualify()
        self.assertFalse(result["training_gate"])
        self.assertEqual(list(result["trials"]), ["zero"])

    def test_different_matched_goal_context_cannot_be_used_as_qualification_evidence(self):
        result, bank = self.qualify()
        for field in ("start_state_sha256", "movement_goal_sha256", "layout_geometry_id", "physical_constraints_sha256"):
            trials = deepcopy(result["trials"])
            trials["positive"]["metrics"][0]["match_signature"][field] = "different-context"
            self.assertFalse(w._qualification(result["binding"], bank, trials, result["controller"])["training_gate"])

    def test_source_context_mismatch_in_later_world_rejected_before_backend(self):
        bank = f.bank_document()
        for start in bank["starts"]:
            start["contacts"] = dict(LH="left", RH="right", LF="left-foot", RF="right-foot")
        self.author(bank)
        goals = [goal() for _ in range(6)]
        goals[-1]["context"] = dict(source_contacts_sha256="0"*64)
        with self.assertRaisesRegex(ValueError, "source contacts.*actual start"):
            w.run(config(movement_goals=goals), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(self.calls, [])

    def test_training_source_context_checks_all_reset_sources_not_only_first_episode(self):
        bank = f.bank_document()
        for start in bank["starts"]:
            start["contacts"] = dict(source=start["id"])
        item = goal()
        item["context"] = dict(source_contacts_sha256=self.legacy._digest(bank["starts"][0]["contacts"]))
        with self.assertRaisesRegex(ValueError, "source contacts.*actual start"):
            w._spec(config("train", nworld=1, movement_goals=[item]), bank)
        self.device.assert_not_called()

    def test_physical_context_mismatch_rejected_before_device_or_constructor_for_every_operation(self):
        bank = self.author()
        goals = [goal() for _ in range(6)]
        goals[-1]["context"] = dict(physical_constraints_sha256="0"*64)
        with patch.object(self.legacy, "load_bank", return_value=bank), \
                patch.object(Env, "__init__", side_effect=AssertionError("Constructor performs real preparation")) as constructor, \
                patch.object(Env, "validate_preparation") as prepare:
            for operation in w.OPERATIONS:
                with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, "constraints.*actual physical limits.*preflight"):
                    w.run(config(operation, movement_goals=goals), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        constructor.assert_not_called()
        prepare.assert_not_called()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.budget.actual, dict(policy_decisions=0, optimizer_updates=0))

    def test_pure_preflight_derives_default_and_explicit_native_collision_options(self):
        for index, (xml, tolerance) in enumerate((("<mujoco/>", 1e-6),
                ('<mujoco><option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" '
                 'iterations="100" tolerance="1e-10" cone="pyramidal" ccd_tolerance="2e-8"/></mujoco>', 2e-8))):
            bank = bank_with_xml(xml)
            _, spec = w._spec(config(), bank)
            options = dict(collision_mode="native", ccd_tolerance=tolerance, disableflags=0,
                native_ccd_tolerance=tolerance, native_disableflags=0)
            self.assertEqual(spec["physical_constraints_sha256"], w._physical_constraints_sha256(
                bank, options, spec["perturbation"], spec["controller_sources_sha256"]))
            item = goal()
            item["context"] = dict(physical_constraints_sha256=spec["physical_constraints_sha256"])
            with self.subTest(xml=xml), patch.object(self.legacy, "load_bank", return_value=bank), \
                    patch.object(w, "_device", return_value=self.backend()):
                result = w.run(config(movement_goals=[item]), self.budget, self.output("native"+str(index)), self.supervisor)
            self.assertTrue(result["training_gate"])
            self.assertEqual(self.envs[-1].identity["gpu_option_overrides"], options)

    def test_unsupported_preflight_xml_or_options_refused_before_backend_not_guessed(self):
        xmls = ("<mujoco>", "<other/>", '<mujoco xmlns="urn:unsupported"/>',
            "<mujoco><option/><option/></mujoco>", '<mujoco><include file="external.xml"/></mujoco>',
            '<mujoco><asset><model file="external.xml"/></asset></mujoco>',
            '<mujoco><worldbody><attach model="external"/></worldbody></mujoco>',
            '<mujoco><extension><plugin plugin="external"/></extension></mujoco>',
            '<mujoco><default><option ccd_tolerance="2e-8"/></default></mujoco>',
            '<mujoco><option><flag contact="disable"/></option></mujoco>',
            '<mujoco><option><flag contact="enable"/></option></mujoco>',
            '<mujoco><option future_option="1"/></mujoco>', '<mujoco><option cone="elliptic"/></mujoco>',
            '<mujoco><option timestep="0.001"/></mujoco>',
            *(f'<mujoco><option ccd_tolerance="{value}"/></mujoco>' for value in ("nan", "inf", "0", "-1", "invalid")))
        item = goal()
        item["context"] = dict(physical_constraints_sha256="0"*64)
        for xml in xmls:
            with self.subTest(xml=xml), patch.object(self.legacy, "load_bank", return_value=bank_with_xml(xml)):
                with self.assertRaisesRegex(ValueError, "Unsupported.*preflight XML/options"):
                    w.run(config(movement_goals=[item]), self.budget, self.root, self.supervisor)
        bank = f.bank_document()
        bank["fixture_metadata"]["mjcf_xml"] = '<mujoco><option ccd_tolerance="2e-8"/></mujoco>'
        with patch.object(self.legacy, "load_bank", return_value=bank):
            with self.assertRaisesRegex(ValueError, "preflight XML identity mismatch"):
                w.run(config(movement_goals=[item]), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()
        self.assertEqual(self.envs, [])
        self.assertEqual(self.budget.actual, dict(policy_decisions=0, optimizer_updates=0))

    def test_actual_identity_postcheck_retained_even_without_declared_context(self):
        self.author()
        backend = self.backend()
        for index, field in enumerate(("gpu_option_overrides", "perturbation")):
            def constructor(*args, **kwargs):
                env = backend.Env(*args, **kwargs)
                if field == "gpu_option_overrides":
                    env.identity[field]["ccd_tolerance"] = 2e-8
                else:
                    env.contracts[field]["capacity_fraction"] = .1
                return env
            changed = SimpleNamespace(**(vars(backend) | dict(Env=constructor)))
            with self.subTest(field=field), patch.object(w, "_device", return_value=changed), \
                    patch.object(Env, "validate_preparation") as prepare:
                with self.assertRaisesRegex(ValueError, "identity differs from preflight"):
                    w.run(config(), self.budget, self.output("changed"+str(index)), self.supervisor)
            prepare.assert_not_called()
        self.assertEqual(self.calls, [])

    def test_match_constraints_bind_perturb_flag_schedule_and_amplitude(self):
        self.author()
        results = []
        with patch.object(w, "_device", return_value=self.backend()):
            for perturb in (False, True):
                results.append(w.run(config(perturb=perturb), self.budget, self.output("perturb"+str(perturb)), self.supervisor))
        rows = [result["trials"]["positive"]["metrics"][0] for result in results]
        self.assertEqual(rows[0]["start_state_sha256"], rows[1]["start_state_sha256"])
        self.assertNotEqual(rows[0]["match_signature"]["physical_constraints_sha256"],
            rows[1]["match_signature"]["physical_constraints_sha256"])
        with self.assertRaisesRegex(ValueError, "match_signature mismatch"):
            w._goals().compare_strategies(*(w.strategy_record(row) for row in rows))
        env = self.envs[-1]
        original = deepcopy(env.contracts["perturbation"])
        for field, value in (("start_s", 1.), ("end_s", 3.), ("capacity_fraction", .1), ("recovery_ready_s", 1.)):
            with self.subTest(field=field):
                env.contracts["perturbation"] = original | {field: value}
                constraints = w._constraints_sha256(env)
                self.assertNotEqual(constraints, rows[1]["match_signature"]["physical_constraints_sha256"])
                changed = deepcopy(rows[1])
                changed["match_signature"]["physical_constraints_sha256"] = constraints
                with self.assertRaisesRegex(ValueError, "match_signature mismatch"):
                    w._goals().compare_strategies(w.strategy_record(rows[1]), w.strategy_record(changed))
        env.contracts["perturbation"] = original
        for value in (1, "true", None):
            with self.subTest(perturb=value), self.assertRaisesRegex(ValueError, "perturb must be boolean"):
                w.run(config(perturb=value), self.budget, self.root, self.supervisor)
        self.device.assert_not_called()

    def test_even_mutually_matched_evidence_requires_current_physical_protocol(self):
        result, bank = self.qualify()
        for arm in ("zero", "positive"):
            result["trials"][arm]["metrics"][0]["match_signature"]["physical_constraints_sha256"] = "f"*64
        report = w._qualification(result["binding"], bank, result["trials"], result["controller"])
        self.assertFalse(report["training_gate"])
        self.assertFalse(report["source_evidence"][0]["matched"])

    def test_matching_context_hashes_are_bound_and_rechecked_before_trials(self):
        bank = f.bank_document()
        for start in bank["starts"]:
            start["contacts"] = dict(LH="left", RH="right", LF="left-foot", RF="right-foot")
        item = w._goals().validate_goal(goal())
        env = Env(6, bank, goals=[item], action_interface="motor_rates")
        constraints = w._constraints_sha256(env)
        item["context"] = dict(layout_geometry_id=bank["layout"]["geometry_id"],
            source_contacts_sha256=self.legacy._digest(bank["starts"][0]["contacts"]),
            physical_constraints_sha256=constraints)
        self.author(bank)
        c = config(movement_goals=[item])
        with patch.object(w, "_device", return_value=self.backend()):
            result = w.run(c, self.budget, self.output(), self.supervisor)
        self.assertTrue(result["training_gate"])
        for trial in result["trials"].values():
            for row in trial["metrics"]:
                self.assertEqual(row["match_signature"]["physical_constraints_sha256"], constraints)
        self.calls.clear()
        env = self.envs[-1]
        env.starts[-1]["contacts"] = dict(changed=True)
        with self.assertRaisesRegex(ValueError, "source contacts.*actual start"):
            w._trials(self.backend(), env, c, self.budget, self.root, {})
        self.assertEqual(self.calls, [])
        env.identity["gpu_option_overrides"] = dict(changed=True)
        with self.assertRaisesRegex(ValueError, "constraints.*actual physical limits"):
            w._trials(self.backend(), env, c, self.budget, self.root, {})
        self.assertEqual(self.calls, [])

    def test_legacy_671_715_checkpoints_rejected_before_backend_and_718_host_guard_accepts(self):
        _, bank = self.qualify()
        goals, spec = w._spec(config(), bank)
        contract = w.binding(Env(6, bank, goals=goals, action_interface="motor_rates"), spec)
        for size in (671, 715, 718):
            job = self.checkpoint(contract, size=size)
            c = config("evaluate", phase="validation", bank_job="qualified", checkpoint_job=job, checkpoint="checkpoint-0000000001")
            if size != 718:
                with self.assertRaisesRegex(ValueError, "718-feature"):
                    w.run(c, self.budget, self.root, self.supervisor)
            else:
                self.assertEqual(w._checkpoint(c, self.supervisor, spec)[2]["contracts"]["observation"]["size"], 718)
        self.device.assert_not_called()

    def test_binding_is_goal_family_not_target_coordinates_and_classifier_never_legacy(self):
        bank = f.bank_document()
        contracts = []
        for x in (-.3, .4):
            goals, spec = w._spec(config(movement_goals=[goal(x=x)]), bank)
            contracts.append(w.binding(Env(6, bank, goals=goals, action_interface="motor_rates"), spec))
        self.assertEqual(*contracts)
        self.assertEqual(w.row_classifier(dict(physical_valid=True, task_success=True, stable_s=0)),
                         dict(physical_valid=True, task_success=True, success=True, unload_success=False, redistribution_success=False))
        self.assertFalse(w.row_classifier(dict(physical_valid=False, task_success=True))["task_success"])

    def test_legacy_success_fields_follow_new_per_row_objective_and_physical_predicates(self):
        for objective in ("redistribution", "unload", "rest", "recovery"):
            for physical, success in ((True, True), (True, False), (False, True), (False, False)):
                row = dict(task_goal=objective, physical_valid=physical, task_success=success, stable_s=0,
                    success=True, unload_success=True, redistribution_success=True, failure=14)
                row.update(w.row_classifier(row))
                self.assertEqual(row["success"], physical and success)
                self.assertEqual(row["task_success"], physical and success)
                self.assertEqual(row["unload_success"], physical and success and objective == "unload")
                self.assertEqual(row["redistribution_success"], physical and success and objective == "redistribution")
                self.assertEqual(row["failure"], 14)


class MovementInitializationCpuTests(unittest.TestCase):
    def test_real_jax_actor_only_initialization_and_both_exact_resume_profiles(self):
        if importlib.util.find_spec("jax") is None or importlib.util.find_spec("optax") is None:
            self.skipTest("CPU initialization math requires JAX and Optax")
        code = r'''
            import builtins, copy, importlib.util, os, sys
            from pathlib import Path
            from types import ModuleType, SimpleNamespace
            from unittest.mock import patch
            os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
            original_import = builtins.__import__
            def no_engines(name, *args, **kwargs):
                if name.split('.')[0] in ('boulder_v1', 'mujoco', 'warp', 'torch', 'cuda', 'nvidia') or name.startswith('jax_plugins.'):
                    raise AssertionError('CPU initialization crossed engine/plugin boundary: '+name)
                return original_import(name, *args, **kwargs)
            builtins.__import__ = no_engines
            import jax
            from jax._src import xla_bridge
            patch.object(xla_bridge, 'discover_pjrt_plugins', return_value=None).start()
            import jax.numpy as jp
            import numpy as np
            import optax
            assert jax.default_backend() == 'cpu'
            spec = importlib.util.spec_from_file_location('movement_learning_cpu', Path.cwd()/'src/boulder_v1/gpu_learning.py')
            g = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = g
            spec.loader.exec_module(g)
            from scripts import movement_preparation_worker as w
            b = SimpleNamespace(jax=jax, jp=jp, g=g)
            root = Path(os.environ['MOVEMENT_INITIALIZATION_TEST_TMP'])
            probe = jp.asarray(np.linspace(-1., 1., 8*718, dtype=np.float32).reshape(8, 718))
            def same(a, b):
                assert jax.tree.structure(a) == jax.tree.structure(b)
                for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
                    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
            def frozen(path, manifest):
                return (path, dict(policy_job='synthetic-only', checkpoint=path.name,
                    state_sha256=g._sha(path/'state.npz'), checkpoint_manifest_sha256=g._sha(path/'manifest.json')), manifest)
            for active in (3, 26):
                contract = dict(model_abi=dict(family=w.FAMILY, nq=32, nv=31, nu=25),
                    observation=dict(id=w.OBSERVATION, size=718),
                    action=dict(id=w.ABI, interface='posture_rates' if active == 3 else 'motor_rates', size=26, active_actions=active),
                    profile='baseline', environment=dict(physical_fixture='synthetic_only_no_engine', reward_spec=w._goals().movement_reward_spec('v1'),
                        controller=dict(w.PHYSICAL_CONTROLLER_FIELDS, action_interface='posture_rates' if active == 3 else 'motor_rates',
                            active_actions=active)))
                cfg = g.PPOConfig(**w._ppo_profile(active))
                old = g.init_learner(718, seed=0, config=cfg)
                params = dict(old.params, actor=dict(old.params['actor'], b=jp.linspace(-.1, .1, 26)),
                    critic=jax.tree.map(lambda x: x+2., old.params['critic']), log_std=jp.full(26, -3.))
                old = old._replace(params=params, stats=g.update_stats(old.stats, probe), key=jax.random.PRNGKey(99),
                    opt_state=jax.tree.map(lambda x: jp.ones_like(x)*5, old.opt_state),
                    step=jp.asarray(568), accepted=jp.asarray(562), rejected=jp.asarray(6), rollouts=jp.asarray(142),
                    environment_transitions=jp.asarray(290816), simulated_seconds=jp.asarray(5816.32))
                history = dict(teacher_free=True, stage=w.FAMILY, trained_geometry_ids=['source-only'],
                    qualification_history=[dict(scope='synthetic-provenance-only')], jobs=['source-job'])
                path = root/('baseline-'+str(active))
                manifest = g.save_checkpoint(path, old, config=cfg, contracts=contract, curriculum=history)
                checkpoint = frozen(path, manifest)
                resumed, resume_cfg, resume_history = w._learner(b, dict(seed=7, variant=0), contract, checkpoint)
                same(resumed, old)
                assert resume_cfg == cfg and resume_history == history
                if active == 3:
                    target = copy.deepcopy(contract)
                    target['observation']['id'], target['action']['id'] = w.CANONICAL_OBSERVATION, w.CANONICAL_ABI
                    target['environment']['controller'].update(w._canonical_controller_fields('posture_rates'))
                    canonical, canonical_cfg, canonical_history = w._learner(b,
                        dict(operation='train', seed=7, variant=2, movement_frame=w.CANONICAL_FRAME), target, checkpoint)
                    assert canonical_cfg == g.PPOConfig(**w._ppo_profile(3, exploration=True))
                    same(canonical.params['hidden'], old.params['hidden'])
                    same(canonical.params['actor'], old.params['actor'])
                    same(canonical.stats, old.stats)
                    fresh_canonical = g.init_learner(718, seed=7, config=canonical_cfg)
                    same(canonical.params['critic'], fresh_canonical.params['critic'])
                    same(canonical.params['log_std'], fresh_canonical.params['log_std'])
                    same(canonical.opt_state, g.optimizer(canonical_cfg).init(canonical.params))
                    same(canonical.key, fresh_canonical.key)
                    for name in ('step', 'accepted', 'rejected', 'rollouts', 'environment_transitions',
                            'simulated_seconds', 'bc_attempts', 'bc_accepted', 'bc_samples'):
                        assert float(getattr(canonical, name)) == 0., name
                    pure_name = 'movement_cpu_pure'
                    package = ModuleType(pure_name)
                    package.__path__ = [str(Path.cwd()/'src/boulder_v1')]
                    sys.modules[pure_name] = package
                    symmetry = importlib.import_module(pure_name+'.movement_symmetry')
                    sizes = importlib.import_module(pure_name+'.bilateral_symmetry')._BLOCK_SIZES
                    layout, offset = dict(movement_preparation_goal=[0, 47]), 47
                    for name, size in sizes.items():
                        layout[name] = [offset, offset+size]
                        offset += size
                    assert offset == 718
                    lf = np.asarray(probe).copy()
                    lf[:, 17:19], lf[:, 25:28] = [1., 0.], [0., -1., 0.]
                    lf[:, 28:37] = [1., 0., 0., 0., 0., -1., 0., 1., 0.]
                    lo, _ = layout['qpos']
                    lf[:, lo+3:lo+7] = [1., 0., 0., 0.]
                    canonical_lf = symmetry.canonicalize_observation(jp.asarray(lf), layout, symmetry.MOTOR_NAMES, xp=jp)
                    np.testing.assert_array_equal(np.asarray(canonical_lf).view(np.uint32), lf.view(np.uint32))
                    rf = symmetry.reflect_observation(jp.asarray(lf), layout, symmetry.MOTOR_NAMES, xp=jp)
                    canonical_rf = symmetry.canonicalize_observation(rf, layout, symmetry.MOTOR_NAMES, xp=jp)
                    same(canonical_rf, canonical_lf)
                    old_mean = g.actor_critic(old.params, g.normalize(old.stats, jp.asarray(lf)), cfg.actor_mean_bound)[0]
                    canonical_mean = g.actor_critic(canonical.params, g.normalize(canonical.stats, canonical_lf), canonical_cfg.actor_mean_bound)[0]
                    same(old_mean, canonical_mean)
                    same(g.infer(old, jp.asarray(lf), config=cfg), g.infer(canonical, canonical_lf, config=canonical_cfg))
                    same(g.infer(canonical, canonical_lf, config=canonical_cfg), g.infer(canonical, canonical_rf, config=canonical_cfg))
                    record = canonical_history['parameter_initialization']
                    assert record['frame_from'] == 'physical_world' and record['frame_to'] == w.CANONICAL_FRAME
                    assert not record['qualified_resume'] and record['inherited_interactions'] == 0
                    path = root/'canonical-initialized'
                    canonical_manifest = g.save_checkpoint(path, canonical, config=canonical_cfg, contracts=target, curriculum=canonical_history)
                    continued, continued_cfg, _ = w._learner(b, dict(operation='train', seed=7, variant=0,
                        movement_frame=w.CANONICAL_FRAME), target, frozen(path, canonical_manifest))
                    same(continued, canonical)
                    assert continued_cfg == canonical_cfg
                    reward_old = canonical._replace(params=dict(canonical.params,
                        critic=jax.tree.map(lambda x: x+3., canonical.params['critic']), log_std=jp.full(26, -4.)),
                        key=jax.random.PRNGKey(123), step=jp.asarray(568), accepted=jp.asarray(562), rejected=jp.asarray(6),
                        rollouts=jp.asarray(142), environment_transitions=jp.asarray(290816), simulated_seconds=jp.asarray(5816.32),
                        opt_state=jax.tree.map(lambda x: jp.ones_like(x)*11, canonical.opt_state))
                    path = root/'canonical-v1-reward-source'
                    reward_manifest = g.save_checkpoint(path, reward_old, config=canonical_cfg,
                        contracts=target, curriculum=canonical_history)
                    progress_target = copy.deepcopy(target)
                    progress_target['environment']['reward_spec'] = w._goals().movement_reward_spec('progress_v2')
                    progress_config = dict(operation='train', seed=7, variant=3, movement_frame=w.CANONICAL_FRAME,
                        movement_action='posture_rates', movement_reward='progress_v2')
                    progress, progress_cfg, progress_history = w._learner(b, progress_config,
                        progress_target, frozen(path, reward_manifest))
                    fresh_progress = g.init_learner(718, seed=7, config=progress_cfg)
                    assert progress_cfg.initial_std == .5 and progress_cfg.entropy_coefficient == .01
                    same(progress.params['hidden'], reward_old.params['hidden'])
                    same(progress.params['actor'], reward_old.params['actor'])
                    same(progress.stats, reward_old.stats)
                    same(progress.params['critic'], fresh_progress.params['critic'])
                    same(progress.params['log_std'], fresh_progress.params['log_std'])
                    same(progress.key, fresh_progress.key)
                    same(progress.opt_state, g.optimizer(progress_cfg).init(progress.params))
                    for name in ('step', 'accepted', 'rejected', 'rollouts', 'environment_transitions',
                            'simulated_seconds', 'bc_attempts', 'bc_accepted', 'bc_samples'):
                        assert float(getattr(progress, name)) == 0., name
                    different_rf = symmetry.canonicalize_observation(rf.at[:, 22].add(.025), layout, symmetry.MOTOR_NAMES, xp=jp)
                    for foot, observations in (('LF', canonical_lf), ('RF', different_rf)):
                        same(g.actor_critic(reward_old.params, g.normalize(reward_old.stats, observations), canonical_cfg.actor_mean_bound)[0],
                            g.actor_critic(progress.params, g.normalize(progress.stats, observations), progress_cfg.actor_mean_bound)[0])
                        old_action = g.infer(reward_old, observations, config=canonical_cfg)
                        new_action = g.infer(progress, observations, config=progress_cfg)
                        same(old_action, new_action)
                        if foot == 'RF':
                            same(old_action.at[:, 0].multiply(-1.), new_action.at[:, 0].multiply(-1.))
                    record = progress_history['parameter_initialization']
                    assert (record['reward_from'], record['reward_to']) == ('v1', 'progress_v2')
                    assert record['status'] == 'PARAMETER_INITIALIZATION_NOT_RESUME' and not record['qualified_resume']
                    assert record['inherited_interactions'] == 0 and record['deterministic_action_probe']['feet'] == ['LF', 'RF']
                    assert record['source_curriculum_provenance'] == canonical_history
                    path = root/'progress-initialized'
                    progress_manifest = g.save_checkpoint(path, progress, config=progress_cfg,
                        contracts=progress_target, curriculum=progress_history)
                    continued, continued_cfg, _ = w._learner(b, progress_config | dict(variant=0),
                        progress_target, frozen(path, progress_manifest))
                    same(continued, progress)
                    assert continued_cfg == progress_cfg
                    path = root/'progress-bc-counter'
                    bad_reward_manifest = g.save_checkpoint(path, reward_old._replace(bc_accepted=jp.asarray(1)),
                        config=canonical_cfg, contracts=target, curriculum=canonical_history)
                    try:
                        w._learner(b, progress_config, progress_target, frozen(path, bad_reward_manifest))
                    except ValueError as error:
                        assert 'BC is forbidden' in str(error)
                    else:
                        raise AssertionError('Reward initialization must reject nonzero BC counters')
                learner, new_cfg, current = w._learner(b, dict(seed=7, variant=1), contract, checkpoint)
                fresh = g.init_learner(718, seed=7, config=new_cfg)
                assert new_cfg == g.PPOConfig(**w._ppo_profile(active, exploration=True))
                same(learner.params['hidden'], old.params['hidden'])
                same(learner.params['actor'], old.params['actor'])
                same(learner.stats, old.stats)
                same(learner.params['critic'], fresh.params['critic'])
                same(learner.params['log_std'], fresh.params['log_std'])
                same(learner.key, fresh.key)
                same(learner.opt_state, g.optimizer(new_cfg).init(learner.params))
                for name in ('step', 'accepted', 'rejected', 'rollouts', 'environment_transitions',
                        'simulated_seconds', 'bc_attempts', 'bc_accepted', 'bc_samples'):
                    assert float(getattr(learner, name)) == 0., name
                np.testing.assert_allclose(np.exp(learner.params['log_std']), .5)
                old_mean = g.actor_critic(old.params, g.normalize(old.stats, probe), cfg.actor_mean_bound)[0]
                new_mean = g.actor_critic(learner.params, g.normalize(learner.stats, probe), new_cfg.actor_mean_bound)[0]
                same(old_mean, new_mean)
                same(g.infer(old, probe, config=cfg), g.infer(learner, probe, config=new_cfg))
                assert current['jobs'] == current['trained_geometry_ids'] == current['qualification_history'] == []
                record = current['parameter_initialization']
                assert record['status'] == 'PARAMETER_INITIALIZATION_NOT_RESUME'
                assert record['source_curriculum_provenance'] == history
                assert record['inherited_interactions'] == 0 and record['deterministic_actor_mean_preserved']
                assert w._exposed_geometry(dict(curriculum=current), dict(layout=dict(partition='validation', geometry_id='source-only')))
                learner = learner._replace(step=jp.asarray(4), accepted=jp.asarray(4), rollouts=jp.asarray(1),
                    environment_transitions=jp.asarray(2048), simulated_seconds=jp.asarray(409.6))
                path = root/('exploration-'+str(active))
                manifest = g.save_checkpoint(path, learner, config=new_cfg, contracts=contract, curriculum=current)
                continued, continued_cfg, continued_history = w._learner(b, dict(seed=7, variant=0), contract, frozen(path, manifest))
                same(continued, learner)
                assert continued_cfg == new_cfg and continued_history == current
                assert int(continued.environment_transitions) == 2048 and int(continued.rollouts) == 1
                bad = old._replace(bc_accepted=jp.asarray(1))
                path = root/('bc-counter-'+str(active))
                manifest = g.save_checkpoint(path, bad, config=cfg, contracts=contract, curriculum=history)
                try:
                    w._learner(b, dict(seed=7, variant=1), contract, frozen(path, manifest))
                except ValueError as error:
                    assert 'BC is forbidden' in str(error)
                else:
                    raise AssertionError('Nonzero BC counters must reject initialization')
                if active == 3:
                    try:
                        w._learner(b, dict(operation='train', seed=7, variant=2, movement_frame=w.CANONICAL_FRAME),
                            target, frozen(path, manifest))
                    except ValueError as error:
                        assert 'BC is forbidden' in str(error)
                    else:
                        raise AssertionError('Canonical initialization must reject nonzero BC counters')
                assert int(old.environment_transitions) == 290816 and int(old.step) == 568
            # JAX locates the installed NVCC namespace even for CPU-only execution.
            namespaces = {'nvidia', 'nvidia.cuda_nvcc'}
            for name in namespaces & set(sys.modules):
                origin = sys.modules[name].__spec__.origin
                assert origin is None or origin.endswith('/__init__.py'), (name, origin)
            unexpected = [name for name in sys.modules if (name.split('.')[0] in
                ('boulder_v1', 'mujoco', 'warp', 'torch', 'nvidia', 'cuda') and name not in namespaces)
                or name.startswith('jax_plugins.')]
            assert not unexpected, unexpected
            print('Real CPU-JAX initialization and exact resumes passed')
        '''
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(code)], cwd=ROOT,
                env=dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", JAX_ENABLE_X64="false",
                    XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                    JAX_COMPILATION_CACHE_DIR=str(Path(directory) / "jax-cache"),
                    MOVEMENT_INITIALIZATION_TEST_TMP=directory), capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)


if __name__ == "__main__":
    unittest.main()
