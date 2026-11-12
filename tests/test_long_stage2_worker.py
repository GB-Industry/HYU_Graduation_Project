"""Fake-only ABI, task, provenance and continuation tests. No real accounts/engines."""
from collections import namedtuple
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import long_stage2_worker as w
from scripts import run_long_stage2 as runner

ORIGINAL_IMPORT = __import__


def no_engines(name, *args, **kwargs):
    if name.split(".")[0] in ("boulder_v1", "jax", "mujoco", "warp", "optax", "torch"):
        raise AssertionError("Fake-only test crossed backend boundary: "+name)
    return ORIGINAL_IMPORT(name, *args, **kwargs)


def write(path, value, **options):
    with Path(path).open("x") as stream:
        json.dump(value, stream, allow_nan=False)


def config(operation="validate", **changes):
    return dict(operation=operation, mode=w.OPERATIONS[operation], bank_job="bank", checkpoint_job=None,
        checkpoint=None, trace_job=None, fixture="symmetric_slope15", layout_id="anchor15", layout_seed=None,
        target_foot="LEFT_FOOT", phase="anchor", nworld=6, seed=0, updates=0, horizon=64, decisions=500,
        repeats=1, candidate=0, perturb=False, lateral_m=0., support_fraction=1., clearance_m=0.,
        policy_lr=.0002, action_scale=1., variant=0, reward_variant="rest", task_goal="redistribution",
        model_variant="goal_relative") | changes


class Layouts:
    def contract(self):
        return dict(foundation=dict(source_bank="foundation.json"),
            candidate_regions=[dict(id="anchor15"), dict(id="wide_stagger15"),
                dict(id="validation_offset15"), dict(id="test_compact15")])

    def layout_candidate(self, scene, region, seed=None):
        partition = "test" if region.startswith("test") else "validation" if region.startswith("validation") else "train"
        return dict(schema="weight_shift_layout_candidate_v2", family="bilateral_layouts_v1",
            region_id=region, partition=partition, randomization_seed=seed,
            geometry_id=region+str(seed), parent_geometry_id=region+"None", scene=deepcopy(scene),
            stage2_task_qualifications=dict(redistribution=False, left_unload=False, right_unload=False))

    def assert_layout_split(self, layouts):
        if any(x["schema"] != "weight_shift_layout_candidate_v2" for x in layouts):
            raise ValueError("Not V2")

    def _geometry_metadata(self, layout):
        return dict(base_fixture="symmetric_slope15", actual_normals={})


def row(start="a", foot="LEFT_FOOT", task_goal="redistribution", **changes):
    return dict(start_id=start, target_foot=foot, task_goal=task_goal, duration_s=10., actual_duration_s=10.,
        valid_contact_s=10., stable_s=9.5, readiness_s=.6, failure=0, success=True,
        torque_measurement_valid=True, operational_abort=False, target_force_initial_N=80.,
        target_force_reduction_fraction=.6, bad_contact_s=0., target_force_applied_N=32., target_force_endpoint_N=31.,
        applied_contact_valid=True, endpoint_contact_valid=True, foot_load_applied_min_N=[30., 30.],
        foot_load_endpoint_min_N=[30., 30.], foot_slip_max_m_s=[0., 0.], redistribution_window_s=.6,
        readiness_contract="weight_shift_redistribution_support_v1", unload_window=dict(duration_s=0.)) | changes


def bank_document(qualified=False):
    xml = "<mujoco/>"
    digest = w.core.hashlib.sha256(xml.encode()).hexdigest()
    layout = Layouts().layout_candidate(dict(fake_scene=True), "anchor15")
    layout.update(model_sha256=digest, profile_sha256=w._digest(dict(fake_baseline=True)))
    bank = dict(schema="stage1_pose_bank_v1", fixture="symmetric_slope15", layout=layout,
        fixture_metadata=dict(scene=deepcopy(layout["scene"]), mjcf_xml=xml, model_xml_sha256=digest,
            profile=dict(fake_baseline=True)), physical_parameters=dict(fake_baseline=True), model_xml_sha256=digest,
        starts=[dict(id=name, split=split, qpos=[0., 0., .8, 1., *([0.]*28)], physical_validated=qualified)
            for name, split in (("a", "train"), ("b", "train"), ("h", "heldout"))],
        controller=dict(fake=True), rejected=[], authoring=dict(optimizer_calls=0))
    if qualified:
        q = dict(task_goal="redistribution", training_gate=True, redistribution_gate=True, unload_gate=False,
            positive_control_policy=deepcopy(w.POSITIVE_CONTROL_POLICY), geometry_id=layout["geometry_id"],
            model_sha256=digest, qualifications={}, source_admitted_start_ids=["a", "b", "h"],
            source_rejected_start_ids=[], all_proposed_start_ids=["a", "b", "h"])
        for start in bank["starts"]:
            evidence = [row(start["id"], f, geometry_id=layout["geometry_id"], model_sha256=digest) for f in w.FEET]
            q["qualifications"][start["id"]] = dict(split=start["split"], four_point_hold=True,
                source_evidence=[r | dict(failure=14, success=False) for r in evidence],
                partial_controls={r["target_foot"]: dict(goal=[.03, .4, 0.], evidence=[r]) for r in evidence})
        bank["stage2_qualification"] = q
    return bank


class Budget:
    def __init__(self):
        self.actual = dict(policy_decisions=0, optimizer_updates=0)
        self.job = dict(id="current", quota=dict(policy_decisions=1000000), runtime_cap_s=7200)
        self.checks = 0

    def check(self):
        self.checks += 1

    def charge(self, name, amount=1):
        self.actual[name] += amount


class Supervisor:
    def __init__(self, directory):
        self.directory, self.jobs = directory, {}
        self.rules = dict(old_account_sha256={})

    def get(self, identity):
        return self.jobs[identity]

    def status(self):
        return dict(jobs=list(self.jobs.values()), halt_reason=None)

    def producer(self, identity, operation, files, **changes):
        directory = self.directory/identity
        directory.mkdir()
        for name, value in files.items():
            path = directory/name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
        job = dict(id=identity, state="succeeded", config=config(operation, **changes), output=str(directory),
            details=dict(files={name: w._sha(directory/name) for name in files}))
        self.jobs[identity] = job
        return job


Data = namedtuple("Data", "qpos qvel ctrl eq_active")
Stance = namedtuple("Stance", "metrics start_index")
State = namedtuple("State", "data stance done failure ticks operational_abort moving support_fraction rate stamina obs")
Learner = namedtuple("Learner", "params stats opt_state step accepted rejected rollouts environment_transitions simulated_seconds bc_attempts")


class Jax:
    block_until_ready = staticmethod(lambda x: x)
    device_get = staticmethod(lambda x: x)
    clear_caches = staticmethod(lambda: None)
    vmap = staticmethod(lambda f: lambda a: np.asarray([f(x) for x in a]))
    random = SimpleNamespace(PRNGKey=lambda s: np.array([s, 0]), fold_in=lambda k, i: k+np.array([0, i]))

    class tree:
        @staticmethod
        def leaves(value):
            if isinstance(value, dict):
                return [leaf for v in value.values() for leaf in Jax.tree.leaves(v)]
            if isinstance(value, (tuple, list)):
                return [leaf for v in value for leaf in Jax.tree.leaves(v)]
            return [value]


def lateral_sign(points, foot, *, xp=np):
    return xp.where(points[:, 1, 0] >= points[:, 0, 0], 1., -1.)*xp.where(foot == 0, 1., -1.)


class Env:
    observation_size = 671

    def __init__(self, nworld=6, bank=None, **options):
        self.nworld, self.bank, self.options = nworld, bank or bank_document(), options
        self.starts = self.bank["starts"]
        self.task_goal = options.get("task_goal", "redistribution")
        self.active_actions = 2 if self.task_goal == "redistribution" else 3
        self.prep_valid, self.prep_report = [True]*3, dict(fake=True)
        self._bank_qpos = np.array([s["qpos"] for s in self.starts])
        self.weight_shift_foot_points = np.tile([[[-.1, 0., 0.], [.1, 0., 0.]]], (3, 1, 1))
        self.contracts = dict(controller=dict(id="bilateral_tracking", foot_tracking=dict(enabled=self.task_goal == "unload")),
            observation_version="bilateral671", observation_layout=dict(bilateral_task=[0, 36], legacy=[36, 671]), abi="bilateral")
        self.identity = dict(xml=self.bank["fixture_metadata"]["mjcf_xml"],
            model_xml_sha256=self.bank["model_xml_sha256"], gpu_option_overrides={})
        self.reward_spec = dict(task_goal=self.task_goal)
        self._rest_observation_spec = dict(pelvis_goal_z=.8)

    def _make_state(self, indices, keys, episodes, *, prepared):
        n = self.nworld
        q = self._bank_qpos[indices].copy()
        m = dict(lateral_command_m=np.zeros(n), clearance_command_m=np.zeros(n),
            three_support_ready=np.ones(n, bool), target_force_applied_N=np.full(n, 80.),
            target_force_endpoint_N=np.full(n, 80.), target_contacts_applied=np.ones(n), target_contacts_endpoint=np.ones(n))
        return State(Data(q, np.zeros((n, 31)), np.zeros((n, 25)), np.ones((n, 2), bool)), Stance(m, indices),
            np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool), np.arange(n)%2+2,
            np.ones(n), np.zeros((n, 25)), np.ones((n, 2)), np.zeros((n, self.observation_size)))

    def reset(self):
        pool = [i for i, s in enumerate(self.starts) if not self.options.get("train_only") or s["split"] == "train"]
        return self._make_state(np.array(pool)[np.arange(self.nworld)//2 % len(pool)], None, None, prepared=True)

    def validate_preparation(self):
        pass

    def summarize(self, state):
        rows = [row(self.starts[int(i)]["id"], w.FEET[int(f)-2]) for i, f in zip(state.stance.start_index, state.moving)]
        return {k: [r[k] for r in rows] for k in rows[0]}


class Learning:
    PPOConfig = SimpleNamespace

    def __init__(self, finite=True):
        self.finite, self.sizes, self.saved, self.configs = finite, [], [], []

    def init_learner(self, size, **options):
        self.sizes.append(size)
        params = dict(hidden=[np.ones((size, 2))], critic=dict(w=np.ones((2, 1))),
            actor=dict(w=np.ones((2, 26)), b=np.ones(26)), log_std=np.zeros(26))
        return Learner(params, np.zeros(size), "fresh-optimizer", 0, 0, 0, 0, 0, 0., 0)

    def training_kernels(self, *args):
        return None

    def train(self, env, state, *, learner, budget, **options):
        budget.charge("optimizer_updates", 4)
        return state, learner._replace(step=learner.step+4, accepted=learner.accepted+4,
            rollouts=learner.rollouts+1, environment_transitions=learner.environment_transitions+1024), dict(proposals_finite=self.finite)

    def save_checkpoint(self, directory, learner, **options):
        directory.mkdir()
        (directory/"state.npz").write_bytes(b"fake-state")
        write(directory/"manifest.json", dict(fake=True))
        self.saved.append(learner)
        self.configs.append(options["config"])


class LongWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root/"current"
        self.output.mkdir()
        self.s, self.budget = Supervisor(self.root), Budget()
        self.enterContext(patch("builtins.__import__", side_effect=no_engines))
        self.enterContext(patch.object(w, "_curriculum", return_value=Layouts()))
        self.enterContext(patch.object(w, "_write", side_effect=write))
        self.enterContext(patch.object(w, "_device", side_effect=AssertionError("No real devices")))

    def backend(self, learning=None):
        return SimpleNamespace(jax=Jax, jp=np, Env=Env, fixture=lambda *a: None,
            goal_lateral_sign=lateral_sign, g=learning or Learning())

    def test_private_core_import_does_not_import_or_mutate_public_legacy(self):
        public = sys.modules.get("scripts.stage2_worker")
        fresh_spec = importlib.util.spec_from_file_location("fresh_long_worker", ROOT/"scripts/long_stage2_worker.py")
        fresh = importlib.util.module_from_spec(fresh_spec)
        fresh_spec.loader.exec_module(fresh)
        self.assertIs(sys.modules.get("scripts.stage2_worker"), public)
        self.assertIn("import", fresh.OPERATIONS)
        self.assertIn("monitor_probe", fresh.OPERATIONS)
        spec = importlib.util.spec_from_file_location("public_legacy_sentinel", ROOT/"scripts/stage2_worker.py")
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        self.assertEqual(w.core.__name__, "_long_stage2_core")
        self.assertIsNot(old.POSITIVE_CONTROL_POLICY, w.POSITIVE_CONTROL_POLICY)
        self.assertEqual(old.POSITIVE_CONTROL_POLICY["clearance_gate"]["target_force_max_N"], 10.)
        self.assertEqual(old.POSITIVE_CONTROL_POLICY["clearance_gate"]["loaded_release_rate_fraction"], .2)
        self.assertNotEqual(old._device, w.core._device)
        self.assertEqual(w.core._task_goal(config(task_goal="unload"), {}), "unload")

    def test_hook_forwarders_resolve_new_functions(self):
        with patch.object(w, "binding", return_value="new") as hook:
            self.assertEqual(w.core.binding(1, 2), "new")
            hook.assert_called_once_with(1, 2)

    def test_env_uses_explicit_goal_and_train_only_all_start_carrier(self):
        b = self.backend()
        env = w._env(b, config("train", task_goal="unload", nworld=16), bank_document(), split="train")
        self.assertEqual(env.options["split"], "all")
        self.assertTrue(env.options["train_only"])
        self.assertEqual(env.task_goal, "unload")
        self.assertEqual(env.options["target_foot"], "alternating")
        self.assertEqual(env.options["reward_scale"], .02)
        self.assertTrue(all(env.starts[i]["split"] == "train" for i in env.reset().stance.start_index))
        initial = w._initial(b, env, 1, split="heldout")
        self.assertTrue(np.all(initial.stance.start_index == 2))
        for worlds in (4, 16):
            with self.assertRaises(ValueError):
                w._env(b, config(nworld=worlds), bank_document())

    def test_v2_bank_seed_xml_profile_are_exact(self):
        bank = bank_document()
        w._bank_identity(bank, config())
        for change in (lambda b: b["layout"].update(randomization_seed=3),
                lambda b: b["layout"].update(schema="weight_shift_layout_candidate_v1"),
                lambda b: b["fixture_metadata"].update(mjcf_xml="changed"),
                lambda b: b["physical_parameters"].update(fake_baseline=False)):
            changed = deepcopy(bank)
            change(changed)
            with self.assertRaises(ValueError):
                w._bank_identity(changed, config())

    def test_671_binding_is_family_bound_and_rejects_635(self):
        source = self.root/"foundation.json"
        write(source, bank_document())
        self.s.rules["old_account_sha256"][str(source)] = w._sha(source)
        env = Env()
        with patch.object(w, "ROOT", self.root):
            contract = w.binding(env, self.s)
            self.assertEqual(contract["observation"]["size"], 671)
            self.assertEqual(contract["observation"]["layout"]["bilateral_task"], [0, 36])
            env.observation_size = 635
            with self.assertRaises(ValueError):
                w.binding(env, self.s)

    def test_import_is_pinned_unqualified_and_does_not_load_optimizer_or_dynamics(self):
        source = self.root/"historical"
        source.mkdir()
        bank = bank_document(True)
        bank["fixture_metadata"].update(physical_validated=True, mjx_validated=True, native_steps=99)
        for name, value in (("validated-bank.json", bank), ("qualification.json", bank["stage2_qualification"]),
                ("supervisor.json", dict(historical=True))):
            write(source/name, value)
        (source/"model.xml").write_text(bank["fixture_metadata"]["mjcf_xml"])
        self.s.rules["old_account_sha256"] = {str(p): w._sha(p) for p in source.iterdir()}
        with patch.object(w, "BOOTSTRAP", source), patch.object(w, "ROOT", self.root):
            result = w.run(config("import"), self.budget, self.output, self.s)
        imported = json.loads((self.output/"bank.json").read_text())
        self.assertTrue(result["complete"])
        self.assertNotIn("stage2_qualification", imported)
        self.assertTrue(imported["historical_provenance"]["stage2_qualification"]["training_gate"])
        self.assertFalse(any(s["physical_validated"] for s in imported["starts"]))
        self.assertFalse(imported["fixture_metadata"]["mjx_validated"])
        self.assertEqual(self.budget.actual, dict(policy_decisions=0, optimizer_updates=0))
        self.assertEqual(w._sha(source/"validated-bank.json"), self.s.rules["old_account_sha256"][str(source/"validated-bank.json")])

    def test_positive_world_rate_converts_once_and_release_is_not_qualification(self):
        env, b = Env(task_goal="unload"), self.backend()
        state = env.reset()
        goals = np.tile([.03, 0., .01], (6, 1))
        goals[1::2, 0] *= -1.
        state.data.qpos[:, 0] += goals[:, 0]
        policy = w._goal_policy(b, env, goals)
        action = policy(state)
        np.testing.assert_array_equal(action[:, :3], np.ones((6, 3)))
        state.stance.metrics["target_force_endpoint_N"][0] = 150.001
        self.assertEqual(policy(state)[0, 2], 0.)
        state.rate[1, 0] = .030001
        self.assertEqual(policy(state)[1, 1], 0.)
        self.assertEqual(policy(state)[1, 2], 0.)
        env.weight_shift_foot_points[:, :, 0] *= -1.
        np.testing.assert_array_equal(policy(state)[:, 0], -np.ones(6))
        self.assertFalse(w.unload_success(row()))
        self.assertEqual(w.control_grid(config(task_goal="unload")), [(.03, 0., .01)])

    def test_partial_positive_has_no_clearance_authority_and_thresholds_unchanged(self):
        env, b = Env(), self.backend()
        state = env.reset()
        action = w._goal_policy(b, env, np.tile([.03, .4, 0.], (6, 1)))(state)
        np.testing.assert_array_equal(action[:, 2:], np.zeros((6, 24)))
        self.assertTrue(w.task_success(row(), "redistribution"))
        for change in (dict(stable_s=8.9), dict(target_force_endpoint_N=40.001), dict(valid_contact_s=9.98)):
            self.assertFalse(w.task_success(row(**change), "redistribution"))

    def test_absolute_positive_goals_keep_world_state_and_decode_once(self):
        env, b = Env(task_goal="unload"), self.backend()
        env.contracts["controller"]["action_mode"] = "absolute_normalized_supportward_goals"
        state = env.reset()
        goals = np.tile([.03, 0., .01], (6, 1))
        goals[1::2, 0] *= -1.
        state.data.qpos[:, 0] += goals[:, 0]
        before = state.data.qpos.copy()
        policy = w._goal_policy(b, env, goals)
        action = policy(state)
        np.testing.assert_allclose(action[:, 0], .375)
        np.testing.assert_allclose(action[:, 1:3], 1.)
        np.testing.assert_array_equal(state.data.qpos, before)
        state.stance.metrics["target_force_endpoint_N"][0] = 151.
        self.assertEqual(policy(state)[0, 2], 0.)

    def test_fresh_validation_hooks_write_identical_report_and_bank_qualification(self):
        bank = bank_document()
        def evaluate(env, state, policy, budget, output, label, **options):
            rows = [row(env.starts[int(i)]["id"], w.FEET[int(f)-2],
                **(dict(failure=14, success=False) if label == "zero" else {}))
                for i, f in zip(state.stance.start_index, state.moving)]
            return rows, dict(qpos=np.zeros((2, 6, 32))), dict(cooperative_headroom_stop=False, policy_decisions=0)
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_device", return_value=self.backend()), \
                patch.object(w, "evaluate", side_effect=evaluate):
            report = w.validate(config(), self.budget, self.output, self.s)
        validated = json.loads((self.output/"validated-bank.json").read_text())
        self.assertTrue(report["training_gate"])
        self.assertEqual(report, validated["stage2_qualification"])
        self.assertEqual(sum(s["split"] == "train" for s in validated["starts"]), 2)
        self.assertEqual(report["positive_control_policy"], w.POSITIVE_CONTROL_POLICY)
        w.training_admission(validated, report)

    def training(self, *, finite=True, headroom=True, **changes):
        bank = bank_document(True)
        self.s.producer("bank", "validate", {"qualification.json": bank["stage2_qualification"]})
        learning = Learning(finite)
        b = self.backend(learning)
        # Optimizer identity is a numeric toy so finite-tree checking is genuine.
        original = learning.init_learner
        learning.init_learner = lambda *a, **kw: original(*a, **kw)._replace(opt_state=np.array([0.]))
        rest = SimpleNamespace(headroom=lambda budget, seconds: headroom,
            PolicyPeriod=lambda env, count: env)
        c = config("train", nworld=16, updates=1, **changes)
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_device", return_value=b), \
                patch.object(w, "binding", return_value=dict(observation=dict(size=671))), \
                patch.dict(sys.modules, {"scripts.rest_worker": rest}), \
                patch.object(w, "evaluate", return_value=([], None, dict(cooperative_headroom_stop=False))):
            result = w.train(c, self.budget, self.output, self.s)
        return result, learning

    def test_teacher_free_scratch_dynamic_size_and_final_frozen_no_stats_adaptation(self):
        result, learning = self.training()
        self.assertTrue(result["complete"])
        self.assertEqual(learning.sizes, [671])
        self.assertEqual(self.budget.actual["optimizer_updates"], 4)
        self.assertFalse(result["teacher_targets"])
        self.assertEqual(result["BC_attempts"], 0)
        cfg = learning.configs[-1]
        self.assertEqual((cfg.mode, cfg.learning_rate, cfg.epochs, cfg.minibatches), ("scratch", .0002, 2, 2))
        self.assertEqual((cfg.initial_std, cfg.gae_lambda, cfg.gamma, cfg.entropy_coefficient), (.4, .995, .999, .001))
        self.assertFalse(result["physical_policy_qualification"])
        frozen = json.loads((self.output/"frozen-validations.json").read_text())["validations"]
        self.assertEqual(len(frozen), 1)
        self.assertFalse(frozen[0]["stats_adaptation"])
        self.assertEqual(frozen[0]["split"], "heldout")

    def test_nonfinite_is_sealed_ordinary_failure_retaining_last_valid_learner(self):
        result, learning = self.training(finite=False)
        self.assertTrue(result["complete"])
        self.assertEqual(result["status"], "SCIENTIFIC_FAILURE")
        self.assertEqual(result["final_checkpoint"], "checkpoint-0000000000")
        self.assertEqual(learning.saved[-1].step, 0)
        self.assertEqual(self.budget.actual["optimizer_updates"], 4)
        self.assertEqual(result["PPO_optimizer_attempts"], 4)
        self.assertEqual(result["RL_transitions"], 1024)
        self.assertEqual(result["retained_checkpoint_RL_transitions"], 0)
        self.assertFalse((self.root/"STOP.json").exists())

    def test_cooperative_stop_still_seals_a_valid_checkpoint(self):
        result, learning = self.training(headroom=False)
        self.assertTrue(result["complete"])
        self.assertEqual(result["status"], "COOPERATIVE_STOP")
        self.assertEqual(len(learning.saved), 1)

    def test_resource_or_stop_exceptions_are_not_scientific_failures(self):
        with patch.object(Learning, "train", side_effect=MemoryError("resource stop")):
            with self.assertRaises(MemoryError):
                self.training()

    def test_numerical_learning_exception_retains_checkpoint_without_hard_stop(self):
        with patch.object(Learning, "train", side_effect=FloatingPointError("invalid gradient")):
            result, learning = self.training()
        self.assertEqual(result["status"], "SCIENTIFIC_FAILURE")
        self.assertTrue(result["complete"])
        self.assertEqual(learning.saved[-1].step, 0)

    def test_no_historical_qualification_auto_admission(self):
        bank = bank_document(True)
        bank["stage2_qualification"]["positive_control_policy"] = dict(id="historical")
        self.s.producer("bank", "validate", {"qualification.json": bank["stage2_qualification"]})
        with patch.object(w, "load_bank", return_value=bank):
            with self.assertRaisesRegex(ValueError, "Fresh bilateral"):
                w.train(config("train", nworld=16, updates=1), self.budget, self.output, self.s)

    def test_test_positive_feasibility_allowed_but_learned_test_is_locked(self):
        bank = bank_document()
        bank["layout"]["partition"] = "test"
        w._split_guard(config(), bank, self.s)
        with self.assertRaises(FileNotFoundError):
            w._split_guard(config("evaluate", phase="test"), bank, self.s)
        write(self.root/"POLICY_SELECTED.json", dict(frozen=True))
        with self.assertRaises(ValueError):
            w._split_guard(config("train"), bank_document(), self.s)

    def test_monitor_probe_is_backend_free_and_checks_budget_throughout(self):
        with patch.object(w.time, "sleep") as sleep:
            result = w.run(config("monitor_probe"), self.budget, self.output, self.s)
        self.assertTrue(result["monitor_enabled"])
        self.assertEqual(sleep.call_count, 15)
        self.assertGreaterEqual(self.budget.checks, 16)

    def test_new_movement_dispatch_requires_context_and_never_reuses_supportward_protocol(self):
        with patch.object(w, "_device", side_effect=AssertionError("No backend")):
            for operation in ("validate", "train"):
                with self.assertRaisesRegex(ValueError, "movement_goals"):
                    w.run(config(operation), self.budget, self.output, self.s)
        from scripts import movement_preparation_worker as preparation
        sentinel = dict(complete=True, task_schema="movement_preparation_goal_v1")
        c = config("validate", movement_goals=[dict(id="validated-by-supervisor")])
        with patch.object(preparation, "run", return_value=sentinel) as dispatch:
            self.assertIs(w.run(c, self.budget, self.output, self.s), sentinel)
        dispatch.assert_called_once_with(c, self.budget, self.output, self.s)

    def test_exact_resume_checks_contract_config_and_does_not_relabel_legacy(self):
        b = self.backend()
        fresh = b.g.init_learner(671)
        job = self.s.producer("policy", "train", {"checkpoint/manifest.json": {}, "checkpoint/state.npz": b"fake"})
        contract, cfg = dict(observation=dict(size=671)), SimpleNamespace(mode="scratch")
        c = config("train", checkpoint_job=job["id"], checkpoint="checkpoint")
        b.g.load_checkpoint = lambda path, expected_contracts: (fresh, cfg, dict(curriculum=dict(task_goal="unload")))
        with self.assertRaisesRegex(ValueError, "EXACT"):
            w._learner(c, b, cfg, contract, self.s)

    def test_warm_start_only_transfers_verified_same_671_partial_parameters(self):
        b = self.backend()
        old = b.g.init_learner(671)._replace(step=90, stats=np.ones(671))
        env = dict(task_goal="unload", active_actions=3, controller=dict(task_goal="unload",
            foot_tracking=dict(enabled=True)), reward_spec=dict(task_goal="unload"))
        target = dict(observation=dict(size=671), action=dict(active_actions=3), environment=env)
        source = deepcopy(target)
        source["action"]["active_actions"] = 2
        source["environment"].update(task_goal="redistribution", active_actions=2)
        source["environment"]["controller"].update(task_goal="redistribution", foot_tracking=dict(enabled=False))
        source["environment"]["reward_spec"]["task_goal"] = "redistribution"
        manifest = dict(contracts=source, curriculum=dict(task_goal="redistribution"))
        job = self.s.producer("policy", "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"fake"})
        calls = []
        def load(path, *, expected_contracts):
            calls.append(expected_contracts)
            return old, SimpleNamespace(mode="scratch", active_actions=2), manifest
        b.g.load_checkpoint = load
        b.g.optimizer = lambda cfg: SimpleNamespace(init=lambda params: "new-optimizer")
        learner, curriculum = w._learner(config("train", task_goal="unload", variant=1,
            checkpoint_job=job["id"], checkpoint="checkpoint"), b, SimpleNamespace(), target, self.s)
        self.assertEqual(calls, [source])
        self.assertEqual(learner.step, 0)
        self.assertEqual(learner.opt_state, "new-optimizer")
        np.testing.assert_array_equal(learner.params["actor"]["w"][:, 2], 0.)
        np.testing.assert_array_equal(learner.stats, old.stats)
        self.assertFalse(curriculum["parameter_transfer"]["qualified_resume"])

    def test_canonical_initialization_preserves_learned_right_weights_without_resume_claim(self):
        b = self.backend()
        old = b.g.init_learner(671)._replace(step=90, stats=np.ones(671))
        target = dict(observation=dict(size=671, id="boulder_gpu_bilateral_canonical_right_observation_v6"),
            action=dict(active_actions=2), environment=dict(task_goal="redistribution", controller=dict(
                id="boulder_gpu_bilateral_canonical_right_supportward_pose_v6", revision=6,
                observation_reflection=dict(canonical_target="RIGHT_FOOT"), physical_gain=3.)))
        source = deepcopy(target)
        source["observation"]["id"] = "boulder_gpu_bilateral_goal_task_first_observation_v3"
        source["environment"]["controller"].pop("observation_reflection")
        source["environment"]["controller"].update(
            id="boulder_gpu_bilateral_absolute_supportward_pose_tracking_v5", revision=5)
        manifest = dict(contracts=source, curriculum=dict(task_goal="redistribution"))
        job = self.s.producer("policy", "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"source"})
        cfg = SimpleNamespace(mode="scratch")
        b.g.load_checkpoint = lambda path, expected_contracts: (old, cfg, manifest)
        b.g.optimizer = lambda cfg: SimpleNamespace(init=lambda params: "reset-optimizer")
        learner, curriculum = w._learner(config("train", variant=2, checkpoint_job=job["id"], checkpoint="checkpoint"),
            b, cfg, target, self.s)
        self.assertEqual(learner.step, 0)
        self.assertEqual(learner.opt_state, "reset-optimizer")
        np.testing.assert_array_equal(learner.stats, old.stats)
        np.testing.assert_array_equal(learner.params["actor"]["w"], old.params["actor"]["w"])
        self.assertFalse(curriculum["parameter_transfer"]["qualified_resume"])
        target["environment"]["controller"]["physical_gain"] = 4.
        with self.assertRaisesRegex(ValueError, "explicit verified"):
            w._learner(config("train", variant=2, checkpoint_job=job["id"], checkpoint="checkpoint"), b, cfg, target, self.s)

    def selection_inputs(self, failures=0):
        manifest = dict(contracts=dict(observation=dict(size=671), environment=dict(task_goal="redistribution")),
            config=dict(active_actions=2), curriculum=dict(trained_geometry_ids=["seen"]))
        self.s.producer("policy", "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"state"})
        c = config("select", checkpoint_job="policy", checkpoint="checkpoint", trace_job="validation")
        frozen = w._checkpoint(c, self.s)
        for identity, partition, geometry in (("seen", "train", "seen"), ("validation", "validation", "unseen")):
            rows = [row(start, foot, repeat=i, world=j, geometry_id=geometry,
                frozen_policy_sha256=frozen["state_sha256"],
                common_initial_state_sha256="common", failure=13 if i < failures else 0)
                for start in ("a", "b", "h") for i in range(10) for j, foot in enumerate(w.FEET)]
            report = dict(frozen_checkpoint=frozen, task_goal="redistribution", trained_geometry_ids=["seen"],
                evaluation_scope="validation", partition=partition, geometry_id=geometry, stats_adaptation=False,
                optimizer_updates=0, cooperative_headroom_stop=False, arms=dict(ppo=rows,
                    zero=[r | dict(failure=14, success=False) for r in rows],
                    positive=[r | dict(goal_command=[.03, .4, 0.]) for r in rows],
                    stage1=deepcopy(rows), previous=deepcopy(rows)))
            self.s.producer(identity, "evaluate", {"evaluation.json": report, "traces.npz": b"traces", "model.xml": b"xml"},
                phase="validation", checkpoint_job="policy", checkpoint="checkpoint")
        return c, frozen

    def test_selection_is_source_foot_minimum_seen_and_validation_and_write_once(self):
        c, frozen = self.selection_inputs(failures=2)
        result = w.select(c, self.budget, self.output, self.s)
        selected = result["policy_selected"]
        self.assertEqual(selected["state_sha256"], frozen["state_sha256"])
        self.assertEqual(selected["minimum_source_foot_success_rate"], .8)
        self.assertFalse(selected["full_unload_demonstrated"])
        self.assertFalse(selected["stage3_qualified"])
        with self.assertRaisesRegex(ValueError, "write-once"):
            w.select(c, self.budget, self.output, self.s)
        with self.assertRaisesRegex(ValueError, "closed"):
            w._split_guard(config("train"), bank_document(), self.s)

    def test_selection_preserves_failed_counts_and_cannot_use_only_seen_geometry(self):
        c, _ = self.selection_inputs(failures=3)
        with self.assertRaisesRegex(ValueError, "minimum success"):
            w.select(c, self.budget, self.output, self.s)
        self.s.jobs.pop("validation")
        with self.assertRaises(ValueError):
            w.select(c, self.budget, self.output, self.s)
        self.assertFalse((self.root/"POLICY_SELECTED.json").exists())

    def test_expansion_requires_new_v2_seeds_parents_and_sha_bound_current_competence(self):
        bank = bank_document(True)
        second = deepcopy(bank["layout"])
        second.update(region_id="wide_stagger15", geometry_id="wide", parent_geometry_id="wide")
        manifest = dict(curriculum=dict(qualified_layouts=[bank["layout"], second]))
        self.s.producer("policy", "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"state"})
        c = config("train", phase="layout_family", checkpoint_job="policy", checkpoint="checkpoint", trace_job="eval")
        frozen = w._checkpoint(c, self.s)
        rows = [row(foot=f, repeat=i, world=j, geometry_id="evaluated", frozen_policy_sha256=frozen["state_sha256"])
            for i in range(10) for j, f in enumerate(w.FEET)]
        report = dict(evaluation_scope="validation", partition="train", frozen_checkpoint=frozen,
            task_goal="redistribution", optimizer_updates=0, stats_adaptation=False,
            cooperative_headroom_stop=False, geometry_id="evaluated", arms=dict(ppo=rows))
        self.s.producer("eval", "evaluate", {"evaluation.json": report}, phase="validation")
        w._expansion(c, bank, self.s)
        child = deepcopy(bank)
        child["layout"].update(randomization_seed=3, parent_geometry_id="unqualified")
        with self.assertRaisesRegex(ValueError, "parent"):
            w._expansion(c | dict(phase="qualified_randomization"), child, self.s)
        with self.assertRaises(ValueError):
            w._expansion(c | dict(task_goal="unload"), bank, self.s)

    def test_five_arm_evaluation_serializes_owners_and_keeps_common_physics(self):
        bank, b = bank_document(True), self.backend()
        self.s.producer("policy", "train", {"checkpoint/manifest.json": {}, "checkpoint/state.npz": b"state"})
        c = config("evaluate", checkpoint_job="policy", checkpoint="checkpoint", phase="validation")
        b.g.load_checkpoint = lambda *a, **kw: (SimpleNamespace(bc_attempts=0),
            SimpleNamespace(mode="scratch", active_actions=2), dict(curriculum=dict(task_goal="redistribution",
                trained_geometry_ids=[bank["layout"]["geometry_id"]])))
        b.g.infer = lambda learner, obs, **kw: np.zeros((len(obs), 26))
        owners, events, hashes = [], [], []
        def owner(arm, **options):
            self.assertTrue(all(ref() is None for ref in owners))
            env = Env(bank=bank, **options)
            owners.append(weakref.ref(env))
            events.append(arm)
            return env
        def main_env(*args, **kw):
            return owner("current")
        def factory(arm):
            def create(*args):
                env = owner(arm, task_goal="stage1_posture" if arm == "stage1" else "redistribution")
                env.observation_size = 459 if arm == "stage1" else 635
                return env, lambda s: np.ones((6, 26))*.1, dict(available=True, state_sha256=arm)
            return create
        def matched(b, env, common, seed):
            hashes.append(common["initial_state_sha256"])
            state = env._make_state(common["start_index"], None, None, prepared=False)
            for field in ("qpos", "qvel", "ctrl", "eq_active"):
                np.testing.assert_array_equal(getattr(state.data, field), common[field])
            return state, dict(original_reference_retained=True, admitted=[True]*6)
        def evaluate(env, state, policy, budget, output, label, **options):
            self.assertEqual(policy(state).shape, (6, 26))
            rows = [row(env.starts[int(i)]["id"], w.FEET[int(f)-2], task_goal=env.task_goal,
                failure=13 if int(f) == 3 else 0) for i, f in zip(state.stance.start_index, state.moving)]
            return rows, dict(qpos=np.asarray(state.data.qpos)[None]), dict(cooperative_headroom_stop=False, policy_decisions=0)
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_device", return_value=b), \
                patch.object(w, "_env", new=main_env), \
                patch.object(w, "binding", new=lambda *a: dict(environment=dict(controller={}))), \
                patch.object(w, "evaluate", new=evaluate), \
                patch.object(w.core, "_stage1_baseline", new=factory("stage1")), \
                patch.object(w, "_previous_baseline", new=factory("previous")), \
                patch.object(w.core, "_matched_stage1_initial", new=matched), \
                patch.object(w.core, "_matched_previous_initial", new=matched), \
                patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *a: True)}):
            report = w.gpu_evaluation(c, self.budget, self.output, self.s)
        self.assertEqual(events, ["current", "stage1", "previous"])
        self.assertEqual(set(report["arms"]), {"zero", "stage1", "previous", "positive", "ppo"})
        self.assertEqual(report["arm_abis"]["stage1"]["observation_size"], 459)
        self.assertEqual(report["arm_abis"]["previous"]["observation_size"], 635)
        self.assertEqual(report["arm_abis"]["ppo"]["observation_size"], 671)
        self.assertTrue(all(len(rows) == 12 for rows in report["arms"].values()))
        self.assertEqual(hashes[:2], hashes[2:])
        self.assertEqual(report["competence"]["RIGHT_FOOT"]["valid_redistribution_rate"], 0.)
        self.assertFalse(report["full_unload_demonstrated"])


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.enterContext(patch("builtins.__import__", side_effect=no_engines))

    def supervisor(self, state="succeeded", scientific=False, hard=False):
        requests = []
        def reserve(c, cap):
            requests.append(deepcopy(c))
            return dict(id="job"+str(len(requests)), config=c)
        def execute(job):
            output = self.root/job["id"]
            output.mkdir()
            result = dict(complete=not scientific, status="SCIENTIFIC_FAILURE" if scientific else "COOPERATIVE_STOP",
                final_checkpoint="checkpoint")
            write(output/"result.json", result)
            (output/"checkpoint").mkdir()
            (output/"checkpoint/state.npz").write_bytes(b"fake")
            write(output/"checkpoint/manifest.json", {})
            files = {n: runner._sha(output/n) for n in ("result.json", "checkpoint/state.npz", "checkpoint/manifest.json")}
            return job | dict(output=str(output), state=state, details=dict(files=files, hard_limit=hard))
        return SimpleNamespace(directory=self.root, validate_config=lambda c: c, reserve=reserve, execute=execute,
            status=lambda: dict(jobs=[], halt_reason=None)), requests

    def test_serial_success_continues_from_sealed_checkpoint_and_clears_warm_variant(self):
        s, requests = self.supervisor()
        with patch("builtins.print"):
            result = runner.run(config("train", variant=1), supervisor=s)
        self.assertEqual(len(result), 2)
        self.assertEqual(requests[1]["checkpoint_job"], "job1")
        self.assertEqual(requests[1]["variant"], 0)

    def test_scientific_failure_does_not_retry_or_stop_account(self):
        s, requests = self.supervisor(state="failed", scientific=True)
        with patch("builtins.print"):
            result = runner.run(config("train"), supervisor=s)
        self.assertEqual(len(requests), 1)
        self.assertEqual(result[0]["status"], "SCIENTIFIC_FAILURE")
        self.assertFalse((self.root/"STOP.json").exists())

    def test_hard_or_uncertain_never_continues(self):
        for state, hard in (("uncertain", False), ("failed", True)):
            with self.subTest(state=state):
                s, requests = self.supervisor(state=state, hard=hard)
                with patch.object(runner, "reserve_execute", return_value=dict(id="x", state=state,
                        output=str(self.root), details=dict(hard_limit=hard))):
                    with self.assertRaises(RuntimeError):
                        runner.run(config("train"), supervisor=s)
                self.assertEqual(requests, [])

    def test_existing_stop_prevents_reservation(self):
        s, requests = self.supervisor()
        write(self.root/"STOP.json", dict(reason="sticky"))
        with self.assertRaises(RuntimeError):
            runner.run(config("train"), supervisor=s)
        self.assertEqual(requests, [])

    def test_missing_success_receipt_cannot_be_reported_as_success(self):
        s, _ = self.supervisor()
        with patch.object(runner, "reserve_execute", return_value=dict(id="x", state="succeeded",
                output=str(self.root), details=dict(files={}))):
            with self.assertRaisesRegex(RuntimeError, "result missing"):
                runner.run(config("train"), supervisor=s)


if __name__ == "__main__":
    unittest.main()
