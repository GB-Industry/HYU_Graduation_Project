"""CPU-only source contracts and extracted code with inert NumPy fakes.

Never import the GPU worker's runtime dependencies or execute run(), physics,
inference, or training. No run artifacts or checkpoint files are written.
"""
import ast
import builtins
from collections import namedtuple
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts/local_gpu_worker.py"
TREE = ast.parse(WORKER.read_text(), filename=str(WORKER))
RUN = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "run")
NUMERIC = ast.parse((ROOT / "scripts/contact_task_worker.py").read_text())
LEARNING = ast.parse((ROOT / "src/boulder_v1/gpu_learning.py").read_text())


def definition(tree, name):
    return next(n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)


def extracted(node, **namespace):
    """Compile the original definition, excluding only its JIT decorator."""
    node = deepcopy(node)
    node.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(WORKER), "exec"), namespace)
    return namespace[node.name], namespace


def calls(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


class LocalGpuWorkerTests(unittest.TestCase):
    def setUp(self):
        original = builtins.__import__

        def fenced(name, *args, **kwargs):
            if name.split(".")[0] in {"jax", "jaxlib", "jax_plugins", "mujoco", "warp", "optax", "torch", "boulder_v1"}:
                raise AssertionError("No real engine/learner imports: " + name)
            return original(name, *args, **kwargs)

        self.enterContext(patch.object(builtins, "__import__", side_effect=fenced))

    def reward_fixture(self, *, before=(.03, .03), after=(.01, .01), gain=8., near_gain=0., distance_cost=0.):
        Result = namedtuple("Result", "reward metrics failure operational_abort")
        base = Result(np.array([1., 2.]), dict(episode_return=np.array([10., 20.]),
            raw_episode_return=np.array([100., 200.]), applied_support_valid=np.ones(2, bool),
            endpoint_support_valid=np.ones(2, bool), success=np.array([False, True])),
            np.zeros(2, int), np.zeros(2, bool))

        class Base:
            def _native_transition(self, *args):
                self.base_calls.append(args)
                return base

        cls, namespace = extracted(definition(RUN, "ReachRewardEnv"), GpuContactTaskEnv=Base,
            jp=np, gain=gain, near_gain=near_gain, distance_cost=distance_cost, near_scale=.01, acquisition_bonus=0.)
        env = cls()
        env._preparing, env.nworld, env.dt, env.reward_scale = False, 2, .002, .25
        env.base_calls = []
        env.effectors = np.array([3, 1, 0, 2])
        env.task_data = dict(moving_codes=np.array([0, 1]), target_positions=np.zeros((2, 3)),
            operation_codes=np.full(2, 4))
        pre, endpoint = S(site_xpos=np.full((2, 4, 3), 99.)), S(site_xpos=np.full((2, 4, 3), -99.))
        pre.site_xpos[np.arange(2), [3, 1]] = np.c_[before, np.zeros((2, 2))]
        endpoint.site_xpos[np.arange(2), [3, 1]] = np.c_[after, np.zeros((2, 2))]
        # Commands deliberately have no site positions and cannot explain reward.
        args = (S(command_target="not measured"), S(), pre, S(), endpoint, S())
        return S(env=env, base=base, args=args, namespace=namespace)

    def evaluation_fixture(self, *, done_after=None, final_checkpoint=None, stopping=False):
        state = S(done=np.zeros(2, bool), operational_abort=np.zeros(2, bool))
        counts = dict(training_interactions=37, evaluation_interactions=0, actor_calls=0,
            optimizer_attempts=11, optimizer_accepted=9, optimizer_rejected=2)
        policy = S(params={}, stats=object())
        stepped, decisions = [], []

        def advance(current, action):
            stepped.append(action.copy())
            done = np.zeros(2, bool) if done_after is None else np.asarray(done_after) <= len(stepped)
            return S(done=done, operational_abort=current.operational_abort)

        def actor(current, params, stats, key, mode, scale, ablation):
            self.assertIs(params, policy.params)
            self.assertIs(stats, policy.stats)
            decisions.append(len(stepped))
            return np.full((2, 26), len(decisions), float), key, None, None

        identity = dict(path="/synthetic/initializer", state_sha256="initial-sha", teacher_free=True)
        namespace = dict(learner=policy, initial=state, jp=np, np=np, endpoint_targets=False,
            jax=S(random=S(PRNGKey=lambda seed: seed), block_until_ready=lambda value: value),
            traces_to_keep=set(), c={}, horizon_s=20., stopping=[stopping], actor=actor, advance=advance,
            positive=Mock(return_value=np.ones((2, 26))), counts=counts, final_checkpoint=final_checkpoint,
            initial_identity=identity, initial_hash=hashlib.sha256(b"fake initial state"),
            env=S(nworld=2, metric_summary=lambda current: [dict(task_success=False, physical_valid=False,
                failure=0, target_distance_m=.1) for _ in range(2)]), plain=lambda value: value,
            sha=Mock(return_value="final-sha"), Path=Path, output=Path("/synthetic/run"),
            atomic_json=Mock(), log=Mock())
        evaluate, namespace = extracted(definition(RUN, "evaluate"), **namespace)
        return S(evaluate=evaluate, namespace=namespace, counts=counts, policy=policy,
            stepped=stepped, decisions=decisions, identity=identity)

    def save_fixture(self):
        # Preserve save()'s real nonlocal binding rather than rewriting it.
        factory = ast.parse("def factory():\n final_checkpoint = None\n return save, lambda: final_checkpoint\n").body[0]
        factory.body.insert(1, deepcopy(definition(RUN, "save")))
        namespace = dict(learner=S(rollouts=7), output=Path("/synthetic/run"),
            g=S(save_checkpoint=Mock()), cfg=object(), contract={"fake": "contract"},
             history={"teacher_free": True}, counts={"training_interactions": 128}, time=time, timings={},
            atomic_json=Mock(), sha=Mock(return_value="saved-sha"), log=Mock())
        make, namespace = extracted(factory, **namespace)
        save, identity = make()
        return S(save=save, identity=identity, namespace=namespace)

    def test_task_release_preserves_three_supports_without_landing(self):
        task, _ = extracted(definition(TREE, "task"))
        result = task()
        self.assertEqual(result["schema"], "contact_task_v1")
        self.assertEqual(result["operation"], "release")
        self.assertEqual(result["moving_limb"], "LEFT_HAND")
        self.assertEqual(len(result["source_contacts"]), 4)
        self.assertNotIn("LEFT_HAND", result["desired_after"])
        self.assertEqual(set(result["required_during"]), set(result["desired_after"]))
        self.assertEqual(result["desired_force_ratio"], 0.)
        self.assertFalse(result["target_landing_required"])

    def test_task_transfer_binds_each_hand_target_and_unchanged_supports(self):
        task, _ = extracted(definition(TREE, "task"))
        for limb, target in (("LEFT_HAND", "left_reach_target"), ("RIGHT_HAND", "right_reach_target")):
            with self.subTest(limb=limb):
                result = task("transfer", limb)
                self.assertEqual(result["target_hold"], target)
                self.assertEqual(result["desired_after"][limb], target)
                self.assertEqual(result["desired_force_ratio"], 1.)
                self.assertTrue(result["target_landing_required"])
                self.assertEqual(result["stable_window_s"], .5)
                self.assertEqual(result["target_tolerance_m"], .01)
                self.assertEqual(result["context"]["completion_mode"], "event")
                self.assertIsNone(result["root_region"])
                for support in result["required_during"]:
                    self.assertEqual(result["source_contacts"][support], result["desired_after"][support])
        first = task()
        first["source_contacts"].clear()
        self.assertEqual(len(task()["source_contacts"]), 4)

    def test_plain_recursively_serializes_numpy_and_nonfinite_without_nan_json(self):
        plain, _ = extracted(definition(TREE, "plain"))
        result = plain(dict(a=np.array([1., np.nan, np.inf, -np.inf]),
            nested=(np.int32(7), [np.bool_(True), float("nan")]), text="keep"))
        self.assertEqual(result, dict(a=[1., None, None, None], nested=[7, [True, None]], text="keep"))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_sha_hashes_binary_contents_not_filename_without_writing_files(self):
        sha, _ = extracted(definition(TREE, "sha"), Path=Path, hashlib=hashlib)
        for payload in (b"", b"checkpoint\x00\xff", b"changed checkpoint"):
            with self.subTest(payload=payload), patch.object(Path, "open", return_value=io.BytesIO(payload)) as opened:
                self.assertEqual(sha("/synthetic/state.npz"), hashlib.sha256(payload).hexdigest())
                opened.assert_called_once_with("rb")

    def test_reward_uses_actual_pre_and_endpoint_effector_distance_not_commands(self):
        f = self.reward_fixture(before=(.03, .01), after=(.01, .03))
        result = f.env._native_transition(*f.args)
        np.testing.assert_allclose(result.reward - f.base.reward, [.02, -.02])
        self.assertEqual(f.env.base_calls, [f.args])
        # Reversing only measured positions reverses shaping with identical commands.
        args = (*f.args[:2], f.args[4], f.args[3], f.args[2], f.args[5])
        reverse = f.env._native_transition(*args)
        np.testing.assert_allclose(reverse.reward - f.base.reward, [-.02, .02])

    def test_reward_near_target_and_distance_cost_have_measured_units(self):
        f = self.reward_fixture(gain=4., near_gain=2., distance_cost=3.)
        result = f.env._native_transition(*f.args)
        raw = 2. * (np.exp(-1.) - np.exp(-3.)) - 3. * .01 * .002
        np.testing.assert_allclose(result.reward, f.base.reward + raw * .25)
        np.testing.assert_allclose(result.metrics["episode_return"], f.base.metrics["episode_return"] + raw * .25)
        np.testing.assert_allclose(result.metrics["raw_episode_return"], f.base.metrics["raw_episode_return"] + raw)
        np.testing.assert_array_equal(result.metrics["success"], f.base.metrics["success"])
        np.testing.assert_array_equal(f.base.reward, [1., 2.])
        np.testing.assert_array_equal(f.base.metrics["episode_return"], [10., 20.])

    def test_reward_preparation_and_default_weights_return_base_unchanged(self):
        for preparing, gain, near, cost in ((True, 8., 2., 3.), (False, 4., 0., 0.)):
            with self.subTest(preparing=preparing):
                f = self.reward_fixture(gain=gain, near_gain=near, distance_cost=cost)
                f.env._preparing = preparing
                self.assertIs(f.env._native_transition(*f.args), f.base)
                self.assertEqual(len(f.env.base_calls), 1)

    def test_reward_shaping_requires_transfer_and_all_physical_support_guards(self):
        for guard in ("operation", "failure", "abort", "applied_support_valid", "endpoint_support_valid"):
            with self.subTest(guard=guard):
                f = self.reward_fixture()
                if guard == "operation":
                    f.env.task_data["operation_codes"][0] = 3
                elif guard == "failure":
                    f.base.failure[0] = 1
                elif guard == "abort":
                    f.base.operational_abort[0] = True
                else:
                    f.base.metrics[guard][0] = False
                result = f.env._native_transition(*f.args)
                np.testing.assert_allclose(result.reward - f.base.reward, [0., .02])
                self.assertEqual(result.metrics["raw_episode_return"][0], 100.)
                np.testing.assert_array_equal(result.failure, f.base.failure)
                np.testing.assert_array_equal(result.operational_abort, f.base.operational_abort)

    def test_reach_selects_twenty_second_horizon_and_reach_controller(self):
        assignments = [n for n in RUN.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in {"horizon_s", "controller"} for t in n.targets)]
        self.assertEqual(len(assignments), 2)
        for reach, horizon, controller in ((True, 20., "task_space_reach"), (False, 12., "task_space_target")):
            namespace = {"c": {"reach": reach}}
            exec(compile(ast.Module(body=assignments, type_ignores=[]), str(WORKER), "exec"), namespace)
            self.assertEqual(namespace["horizon_s"], horizon)
            self.assertEqual(namespace["controller"], controller)

    def test_evaluation_runs_full_thousand_inner_steps_with_hundred_held_decisions(self):
        f = self.evaluation_fixture()
        result = f.evaluate(dict(label="full", mode="mean"))
        self.assertEqual(result["inner_steps"], 1000)
        self.assertEqual(result["horizon_s"], 20.)
        self.assertEqual(f.decisions, list(range(0, 1000, 10)))
        self.assertEqual(len(f.stepped), 1000)
        for i, action in enumerate(f.stepped):
            np.testing.assert_array_equal(action, np.full((2, 26), i // 10 + 1))
        self.assertEqual(result["actor_calls"], 200)
        self.assertEqual(f.counts["evaluation_interactions"], 2000)
        self.assertFalse(result["complete"])
        self.assertFalse(result["stats_adaptation"])
        self.assertEqual(result["optimizer_updates"], 0)

    def test_evaluation_counters_only_charge_live_worlds_and_never_training(self):
        f = self.evaluation_fixture(done_after=(3, 12))
        before = dict(f.counts)
        result = f.evaluate(dict(label="early"))
        self.assertEqual(result["inner_steps"], 12)
        self.assertTrue(result["complete"])
        self.assertEqual(f.counts["evaluation_interactions"], 15)
        self.assertEqual(f.counts["actor_calls"], 3)
        self.assertEqual(f.decisions, [0, 10])
        np.testing.assert_array_equal(f.stepped[10][0], 0.)
        for counter in ("training_interactions", "optimizer_attempts", "optimizer_accepted", "optimizer_rejected"):
            self.assertEqual(f.counts[counter], before[counter])

    def test_evaluation_zero_and_positive_controls_do_not_claim_actor_calls(self):
        for mode in ("zero", "positive"):
            with self.subTest(mode=mode):
                f = self.evaluation_fixture(done_after=(2, 2))
                result = f.evaluate(dict(label=mode, mode=mode))
                self.assertEqual(result["actor_calls"], 0)
                self.assertEqual(f.decisions, [])
                self.assertEqual(f.counts["evaluation_interactions"], 4)
                np.testing.assert_array_equal(f.stepped[0], 0. if mode == "zero" else 1.)

    def test_evaluation_interrupt_and_operational_abort_are_not_physical_success(self):
        f = self.evaluation_fixture(stopping=True)
        result = f.evaluate(dict(label="interrupt"))
        self.assertEqual(result["inner_steps"], 0)
        self.assertFalse(result["complete"])
        self.assertEqual(f.counts["evaluation_interactions"], 0)
        f = self.evaluation_fixture(done_after=(1, 1))
        f.namespace["initial"].operational_abort[:] = True
        with self.assertRaisesRegex(RuntimeError, "Operational simulation overflow"):
            f.evaluate(dict(label="overflow"))
        f.namespace["atomic_json"].assert_not_called()

    def test_evaluation_identity_uses_final_checkpoint_not_initializer(self):
        f = self.evaluation_fixture(done_after=(1, 1), final_checkpoint="/synthetic/final")
        result = f.evaluate(dict(label="trained"), f.policy)
        self.assertEqual(result["checkpoint"], dict(path="/synthetic/final", state_sha256="final-sha", teacher_free=True))
        self.assertEqual(result["initial_checkpoint"], f.identity)
        f.namespace["sha"].assert_called_once_with(Path("/synthetic/final/state.npz"))
        f.namespace["atomic_json"].assert_called_once_with(Path("/synthetic/run/trained.json"), result)

    def test_frozen_evaluation_preserves_initializer_identity(self):
        f = self.evaluation_fixture(done_after=(1, 1))
        result = f.evaluate(dict(label="frozen"))
        self.assertEqual(result["checkpoint"], f.identity)
        self.assertEqual(result["initial_checkpoint"], f.identity)
        f.namespace["sha"].assert_not_called()

    def test_restore_rejects_action_and_controller_abi_mismatches(self):
        loops = [n for n in ast.walk(RUN) if isinstance(n, ast.For)
            and isinstance(n.iter, ast.Tuple) and any(isinstance(x, ast.Constant)
                and x.value in {"action", "controller"} for x in n.iter.elts)]
        self.assertEqual(len(loops), 2)
        expected = dict(model_abi={"size": 32}, observation={"size": 636}, action={"size": 26}, profile="baseline",
            environment={key: "bound-" + key for key in ("controller", "physical_profile", "network_contract",
                "contact_numerics", "horizon_s", "physics_timestep_s", "inner_period_s", "policy_period_s")})
        module = ast.Module(body=loops, type_ignores=[])
        for key in (None, "model_abi", "observation", "action", "profile", *expected["environment"]):
            with self.subTest(key=key):
                restored = deepcopy(expected)
                if key in expected:
                    restored[key] = "wrong-ABI"
                elif key is not None:
                    restored["environment"][key] = "wrong-physics"
                namespace = dict(manifest={"contracts": restored}, contract=expected, endpoint_targets=False)
                if key is None:
                    exec(compile(module, str(WORKER), "exec"), namespace)
                else:
                    with self.assertRaisesRegex(ValueError, "mismatch: " + key):
                        exec(compile(module, str(WORKER), "exec"), namespace)
        load = next(n for n in calls(RUN) if ast.unparse(n.func) == "g.load_checkpoint")
        self.assertEqual(ast.unparse(load.keywords[0].value), "manifest['contracts']")

    def test_restore_checks_explicit_state_pin_manifest_and_zero_bc_provenance(self):
        restore = next(n for n in RUN.body if isinstance(n, ast.If) and ast.unparse(n.test) == "checkpoint")
        pin_guard = restore.body[0]
        for pin, raises in ((None, False), ("actual", False), ("wrong", True)):
            namespace = dict(c={"checkpoint_state_sha256": pin}, checkpoint=Path("/synthetic/checkpoint"), sha=lambda p: "actual")
            code = compile(ast.Module(body=[pin_guard], type_ignores=[]), str(WORKER), "exec")
            if raises:
                with self.assertRaisesRegex(ValueError, "pin mismatch"):
                    exec(code, namespace)
            else:
                exec(code, namespace)
        provenance = next(n for n in restore.body if isinstance(n, ast.If) and "restored" in ast.unparse(n.test))
        code = compile(ast.Module(body=[provenance], type_ignores=[]), str(WORKER), "exec")
        for nonzero in (None, "bc_attempts", "bc_accepted", "bc_samples", "manifest"):
            namespace = dict(learner=S(**{k: int(k == nonzero) for k in ("bc_attempts", "bc_accepted", "bc_samples")}),
                restored={"same": True}, manifest={"same": nonzero != "manifest"})
            if nonzero is None:
                exec(code, namespace)
            else:
                with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                    exec(code, namespace)

    def test_save_delegates_complete_learner_before_atomic_latest_publication(self):
        f = self.save_fixture()
        order = Mock()
        order.attach_mock(f.namespace["g"].save_checkpoint, "checkpoint")
        order.attach_mock(f.namespace["atomic_json"], "latest")
        with patch.object(Path, "exists", return_value=False):
            f.save()
        path = Path("/synthetic/run/checkpoint-0000000007")
        f.namespace["g"].save_checkpoint.assert_called_once_with(path, f.namespace["learner"],
            config=f.namespace["cfg"], contracts=f.namespace["contract"],
            curriculum=f.namespace["history"], external_cost_totals=f.namespace["counts"])
        self.assertEqual([call[0] for call in order.mock_calls], ["checkpoint", "latest"])
        f.namespace["atomic_json"].assert_called_once_with(Path("/synthetic/run/latest.json"),
            dict(checkpoint=str(path), state_sha256="saved-sha", counts=f.namespace["counts"]))
        self.assertEqual(f.identity(), str(path))

    def test_failed_checkpoint_does_not_publish_latest_or_final_identity(self):
        f = self.save_fixture()
        f.namespace["g"].save_checkpoint.side_effect = OSError("synthetic save failure")
        with patch.object(Path, "exists", return_value=False), self.assertRaisesRegex(OSError, "save failure"):
            f.save()
        self.assertIsNone(f.identity())
        f.namespace["atomic_json"].assert_not_called()

    def test_checkpoint_delegate_commits_state_then_hash_bound_manifest_with_fsync(self):
        saver = definition(LEARNING, "save_checkpoint")
        renames = [n for n in calls(saver) if ast.unparse(n.func) == "os.rename"]
        self.assertEqual([ast.unparse(n.args[1]) for n in renames],
            ["directory / 'state.npz'", "directory / 'manifest.json'"])
        digest = next(n for n in ast.walk(saver) if isinstance(n, ast.Assign)
            and any(ast.unparse(t) == "manifest['state_sha256']" for t in n.targets))
        self.assertLess(renames[0].lineno, digest.lineno)
        self.assertLess(digest.lineno, renames[1].lineno)
        self.assertEqual(ast.unparse(digest.value), "_sha(directory / 'state.npz')")
        syncs = [n.lineno for n in calls(saver) if ast.unparse(n.func) == "os.fsync"]
        self.assertTrue(any(line < renames[0].lineno for line in syncs))
        self.assertTrue(any(renames[0].lineno < line < renames[1].lineno for line in syncs))
        self.assertTrue(any(line > renames[1].lineno for line in syncs))

    def test_training_counts_policy_samples_separately_and_uses_ten_interval_carrier(self):
        charges = [n for n in ast.walk(RUN) if isinstance(n, ast.AugAssign)
            and ast.unparse(n.target) == "counts['training_interactions']"]
        self.assertEqual(len(charges), 1)
        self.assertEqual(ast.unparse(charges[0].value), "samples")
        sample = next(n for n in ast.walk(RUN) if isinstance(n, ast.Assign)
            and any(ast.unparse(t) == "samples" for t in n.targets))
        self.assertEqual(ast.unparse(sample.value), "horizon * env.nworld")
        self.assertNotIn("training_interactions", ast.unparse(definition(RUN, "evaluate")))
        carrier_call = next(n for n in calls(RUN) if ast.unparse(n.func) == "numeric._TrainingCarrier")
        self.assertEqual(ast.unparse(carrier_call.args[1]), "env")
        carrier = definition(NUMERIC, "_TrainingCarrier")
        scan = next(n for n in calls(carrier) if ast.unparse(n.func) == "b.jax.lax.scan")
        length = next(k.value for k in scan.keywords if k.arg == "length")
        constants = {}
        for n in NUMERIC.body:
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Tuple):
                        constants.update({k.id: ast.literal_eval(v) for k, v in zip(t.elts, n.value.elts)
                            if isinstance(k, ast.Name) and k.id in {"POLICY_PERIOD", "POLICY_DT"}})
        self.assertEqual(constants[ast.unparse(length)], 10)
        self.assertEqual(constants["POLICY_DT"], .2)

    def test_actor_uses_dynamic_mean_bound_and_exact_zero_inactive_carrier(self):
        actor = definition(RUN, "actor")
        forward = next(n for n in calls(actor) if ast.unparse(n.func) == "g.actor_critic")
        self.assertEqual(ast.unparse(forward.args[2]), "cfg.actor_mean_bound")
        normalize = forward.args[1]
        self.assertEqual(ast.unparse(normalize), "g.normalize(stats, state.obs)")
        profile, _ = extracted(definition(NUMERIC, "_ppo_profile"))
        self.assertEqual(profile(10)["actor_mean_bound"], 2.)
        action = next(n for n in ast.walk(actor) if isinstance(n, ast.Assign)
            and any(ast.unparse(t) == "action" for t in n.targets))
        self.assertEqual(ast.unparse(action.value), "jp.tanh(selected_mean + sigma * noise).at[:, 10:].set(0.0)")

    def test_worker_has_no_legacy_admission_supervisor_or_quota_calls(self):
        invoked = {ast.unparse(n.func) for n in calls(TREE)}
        forbidden = {"supervisor", "budget", "quota", "admission", "_producer", "_physical_sources",
            "_load_bank", "_quota_room", "_headroom", "_load_learner", "_policy_sampling"}
        for name in invoked:
            self.assertFalse(any(part.lower() in forbidden for part in name.split(".")), name)
        numeric_calls = {name for name in invoked if name.startswith("numeric.")}
        self.assertEqual(numeric_calls, {"numeric.binding", "numeric._ppo_profile", "numeric._initial",
            "numeric._positive", "numeric._TrainingCarrier"})
        imports = [n for n in TREE.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        self.assertFalse(any("research" in ast.unparse(n) or "supervision" in ast.unparse(n) for n in imports))
        # Physical source preparation is still required, not replaced by admission shortcuts.
        self.assertIn("env.validate_preparation", invoked)

    def test_clean_import_and_help_are_engine_and_account_free(self):
        source = """
import builtins, sqlite3, sys
from unittest.mock import patch
original = builtins.__import__
blocked = {'jax', 'jaxlib', 'jax_plugins', 'mujoco', 'warp', 'optax', 'torch', 'boulder_v1'}
def fenced(name, *args, **kwargs):
    if name.split('.')[0] in blocked or name.startswith(('scripts.research_', 'scripts.track_a_science')):
        raise AssertionError(name)
    return original(name, *args, **kwargs)
with patch.object(builtins, '__import__', side_effect=fenced), patch.object(sqlite3, 'connect', side_effect=AssertionError('No accounts')):
    from scripts import local_gpu_worker as worker
    sys.argv = ['local_gpu_worker', '--help']
    try:
        worker.main()
    except SystemExit as exc:
        assert exc.code == 0
    assert not any(name.split('.')[0] in blocked for name in sys.modules)
"""
        result = subprocess.run([sys.executable, "-B", "-c", source], cwd=ROOT, capture_output=True,
            text=True, timeout=15, env=os.environ | dict(JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1",
                OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--config", result.stdout)


if __name__ == "__main__":
    unittest.main()
