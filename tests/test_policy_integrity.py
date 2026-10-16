"""Offline math/integrity fixtures only: no env, PPO training or optimizer updates."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import audit_policy_integrity as audit


def observations(t=2, n=1):
    obs = {k: np.zeros((t, n, *shape), dtype=np.int8 if k in audit.bc.BINARY_KEYS else np.float32)
           for k, shape in audit.bc.SHAPES.items()}
    obs["action_mask"][..., [5, 13]] = 1
    obs["observation_valid"][:] = 1
    return obs


def rollout():
    obs = observations()
    rewards = np.array([[1.], [2.]], dtype=np.float32)
    values = np.array([[.25], [.5]], dtype=np.float32)
    starts = np.array([[1.], [0.]], dtype=np.float32)
    advantages, returns = audit.independent_gae(rewards, values, starts, np.array([3.]), np.array([False]))
    return SimpleNamespace(full=True, generator_ready=False, observations=obs,
                           actions=np.array([[[5.]], [[13.]]], dtype=np.float32),
                           action_masks=obs["action_mask"].astype(np.float32),
                           log_probs=np.full((2, 1), np.log(.5), dtype=np.float32),
                           values=values, rewards=rewards, episode_starts=starts,
                           advantages=advantages.astype(np.float32), returns=returns.astype(np.float32))


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.action_net = torch.nn.Linear(2, 2, bias=False)
        self.value_net = torch.nn.Linear(2, 1, bias=False)


class PathAndHashTests(unittest.TestCase):
    def test_new_output_exclusive_and_never_historical(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            root = Path(folder)
            (root / "outputs").mkdir()
            historical = root / "historical"
            historical.mkdir()
            with patch.object(audit, "ROOT", root):
                path = audit.output_path("outputs/new", historical)
                self.assertEqual(path, root / "outputs/new")
                path.mkdir()
                with self.assertRaisesRegex(ValueError, "new/exclusive"):
                    audit.output_path("outputs/new", historical)
                with self.assertRaises(ValueError):
                    audit.output_path(historical / "new", historical)
                with self.assertRaises(ValueError):
                    audit.output_path("outputs/../escape", historical)

    def test_containment_rejects_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            root = Path(folder)
            for value in ("../escape", "/absolute"):
                with self.assertRaises(ValueError):
                    audit.contained(root, value)
            (root / "link").symlink_to(root)
            with self.assertRaises(ValueError):
                audit.contained(root, "link/file")

    def test_snapshot_detects_changed_added_removed_artifacts(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            root = Path(folder)
            d = root / "outputs/profile-learning-toy"
            d.mkdir(parents=True)
            (d / "file").write_bytes(b"original")
            before = audit.artifact_snapshot(root)
            self.assertEqual(len(before), 1)
            (d / "file").write_bytes(b"changed")
            self.assertNotEqual(before, audit.artifact_snapshot(root))
            (d / "added").write_bytes(b"added")
            self.assertEqual(len(audit.artifact_snapshot(root)), 2)
            (d / "file").unlink()
            self.assertNotEqual(before, audit.artifact_snapshot(root))

    def test_artifact_resolver_does_not_monkeypatch_active_roots(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            root = Path(folder)
            (root / "outputs/profile-learning-bc").mkdir(parents=True)
            (root / "outputs/profile-learning-bc/manifest.json").write_text(json.dumps({"frozen": {
                "initial": {"path": "/recorded/outputs/old/untrained.zip"}}}))
            (root / "payload").write_bytes(b"known")
            active = audit.bc.ROOT
            evidence = audit.ArtifactEvidence(root, root)
            expected = hashlib.sha256(b"known").hexdigest()
            self.assertEqual(evidence.verify("/recorded/payload", expected), root / "payload")
            self.assertEqual(audit.bc.ROOT, active)
            with self.assertRaisesRegex(ValueError, "Foreign"):
                evidence.verify("/foreign/payload", expected)
            with self.assertRaisesRegex(ValueError, "Stale"):
                evidence.verify("payload", "0" * 64)
            (root / "payload").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "changed"):
                evidence.unchanged()

    def test_duplicate_json_nonfinite_and_halfblind_tree_rejected(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            path = Path(folder) / "bad.json"
            for text in ("{\"x\":1,\"x\":2}", "{\"x\":NaN}"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    audit.read_json(path)
        for actual, expected in (({"ok": True}, {"ok": True, "bad": False}),
                                 ([1], [1, 2]), (1., 2.), (True, 1)):
            with self.assertRaises(ValueError):
                audit.same_tree(actual, expected)


class GitGuardTests(unittest.TestCase):
    def check_guard(self, head, *, returncode=0, drift=None):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            root = Path(folder)
            historical, active = root / "historical", root / "active"
            (historical / "outputs/profile-learning-bc").mkdir(parents=True)
            (historical / "outputs/profile-learning-bc/manifest.json").write_text(json.dumps({"frozen": {
                "initial": {"path": "/recorded/outputs/old/untrained.zip"}}}))
            original = b"unchanged historical producer\n"
            for directory in (historical, active):
                (directory / "scripts").mkdir(parents=True)
                (directory / "scripts/producer.py").write_bytes(original)
            if drift in ("active", "historical"):
                directory = active if drift == "active" else historical
                (directory / "scripts/producer.py").write_bytes(b"changed producer\n")
            evidence = audit.ArtifactEvidence(historical, active)
            digest = hashlib.sha256(original).hexdigest()

            def git(command, **kwargs):
                if command[1] == "merge-base":
                    self.assertEqual(command, ["git", "merge-base", "--is-ancestor", audit.BASELINE, head])
                    self.assertEqual(kwargs["cwd"], audit.ROOT)
                    return SimpleNamespace(returncode=returncode)
                self.assertEqual(command, ["git", "show", f"{audit.BASELINE}:scripts/producer.py"])
                self.assertEqual(kwargs["cwd"], active)
                return SimpleNamespace(stdout=b"wrong baseline blob" if drift == "blob" else original)

            def verify(candidate):
                self.assertIs(candidate, evidence)
                candidate.verify("scripts/producer.py", digest)
                raise RuntimeError("fixture provenance accepted")

            message = ("must descend" if returncode else "Active producer drift" if drift == "active" else
                       "Stale/missing SHA" if drift == "historical" else "Not baseline producer" if drift == "blob" else
                       "fixture provenance accepted")
            error = ValueError if returncode or drift else RuntimeError
            with patch.object(audit, "ArtifactEvidence", return_value=evidence), \
                    patch.object(audit.subprocess, "check_output", return_value=head + "\n") as revision, \
                    patch.object(audit.subprocess, "run", side_effect=git) as commands, \
                    patch.object(audit, "verify_provenance", side_effect=verify) as provenance, \
                    patch.object(audit.probe, "load_model", side_effect=AssertionError("No model deserialization")) as load:
                with self.assertRaisesRegex(error, message):
                    audit.audit(historical)
                revision.assert_called_once_with(["git", "rev-parse", "HEAD"], cwd=audit.ROOT, text=True)
                load.assert_not_called()
                if returncode:
                    provenance.assert_not_called()
                    self.assertEqual(commands.call_count, 1)
                else:
                    provenance.assert_called_once_with(evidence)
                    if not drift:
                        self.assertEqual(evidence.active_sources, {"scripts/producer.py": digest})
                        self.assertEqual(commands.call_count, 2)

    def test_baseline_and_committed_descendant_accept_unchanged_producers(self):
        for head in (audit.BASELINE, "1" * 40):
            with self.subTest(head=head):
                self.check_guard(head)

    def test_unrelated_head_and_git_error_fail_before_deserialization(self):
        for returncode in (1, 128):
            with self.subTest(returncode=returncode):
                self.check_guard("2" * 40, returncode=returncode)

    def test_descendant_does_not_bypass_active_producer_identity(self):
        self.check_guard("1" * 40, drift="active")

    def test_descendant_does_not_bypass_historical_file_identity(self):
        self.check_guard("1" * 40, drift="historical")

    def test_descendant_does_not_bypass_original_baseline_blob_identity(self):
        self.check_guard("1" * 40, drift="blob")


class OptimizationMathTests(unittest.TestCase):
    def test_per_tensor_exact_counts_norms_and_identical_checkpoint(self):
        before = {"action_net.weight": torch.tensor([3., 4.]), "value_net.bias": torch.tensor([0.])}
        after = {"action_net.weight": torch.tensor([6., 8.]), "value_net.bias": torch.tensor([2.])}
        result = audit.tensor_differences(before, after)
        self.assertEqual(result["groups"]["actor"]["changed_scalars"], 2)
        self.assertEqual(result["groups"]["actor"]["delta_l2"], 5.)
        self.assertEqual(result["groups"]["actor"]["relative_l2"], 1.)
        self.assertIsNone(result["tensors"][1]["relative_l2"])
        same = audit.tensor_differences(before, before)
        self.assertEqual(same["groups"]["actor"]["changed_tensors"], 0)
        with self.assertRaises(ValueError):
            audit.tensor_differences(before, {"action_net.weight": torch.zeros(3)})

    def test_hand_computed_ce_and_critic_gradients_before_after_clipping(self):
        policy = TinyPolicy()
        with torch.no_grad():
            policy.action_net.weight.zero_()
            policy.value_net.weight.zero_()
        original = {k: v.clone() for k, v in policy.state_dict().items()}
        x = torch.tensor([[1., 2.]])
        loss = torch.nn.functional.cross_entropy(policy.action_net(x), torch.tensor([0]))
        loss = loss + .5 * (policy.value_net(x) - 1).square().mean()
        loss.backward()
        np.testing.assert_array_equal(policy.action_net.weight.grad.numpy(), [[-.5, -1.], [.5, 1.]])
        np.testing.assert_array_equal(policy.value_net.weight.grad.numpy(), [[-1., -2.]])
        before = audit.gradient_summary(policy)
        self.assertAlmostEqual(before["groups"]["actor"]["available_gradient_l2"], np.sqrt(2.5))
        self.assertAlmostEqual(before["groups"]["critic"]["available_gradient_l2"], np.sqrt(5.))
        torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
        after = audit.gradient_summary(policy)
        expected_scale = .5 / (np.sqrt(7.5) + 1e-6)
        self.assertAlmostEqual(after["groups"]["actor"]["available_gradient_l2"], np.sqrt(2.5) * expected_scale, places=7)
        self.assertAlmostEqual(after["groups"]["critic"]["available_gradient_l2"], np.sqrt(5.) * expected_scale, places=7)
        self.assertTrue(all(torch.equal(original[k], v) for k, v in policy.state_dict().items()))

    def test_missing_gradients_not_zero_and_actor_frozen_detected(self):
        policy = TinyPolicy()
        policy.action_net.requires_grad_(False)
        readout = audit.gradient_summary(policy)
        self.assertIsNone(readout["groups"]["actor"]["available_gradient_l2"])
        self.assertEqual(readout["groups"]["actor"]["frozen_tensors"], 1)
        delta = audit.tensor_differences(policy.state_dict(), policy.state_dict())
        description = {"optimizer_tensors": [{"branch": "actor", "step": None, "moments": {}}],
                       "loaded_gradient_readout_not_historical": readout}
        result = audit.classify_integrity(delta, description,
            {"distribution_changed_rows": 0, "argmax_same": 2, "rows": 2},
            {"arms": {"bc": {"same_observation_same_rng_choices": 2, "decisions": 2}}},
            {"no_meaningful_performance_delta": True})
        self.assertFalse(result["effectiveActorOptimization"])
        self.assertFalse(result["parameterChange"])
        self.assertTrue(result["defects"])

    def test_nonfinite_gradient_and_parameter_rejected(self):
        policy = TinyPolicy()
        policy.action_net.weight.grad = torch.full_like(policy.action_net.weight, float("nan"))
        with self.assertRaises(ValueError):
            audit.gradient_summary(policy)
        with self.assertRaises(ValueError):
            audit.tensor_differences({"action_net.bias": torch.tensor([float("inf")])},
                                     {"action_net.bias": torch.zeros(1)})

    def test_stale_checkpoint_99_counts_rejected_without_training(self):
        fake = SimpleNamespace(get_env=lambda: None, device=torch.device("cpu"), num_timesteps=99, _n_updates=6)
        with patch.object(audit.bc, "validate_policy"):
            with self.assertRaisesRegex(ValueError, "count/device"):
                audit.describe_model(fake, Path("never-opened.zip"), (256, 6, 12))


class ClassificationTests(unittest.TestCase):
    def trace(self):
        return {"physical_failure": False, "terminated": False, "native_intervals": 0,
                "status": "REACH_INFEASIBLE", "reason": "local reference rejection",
                "preexecution_rejection": True, "invalid_action": False, "guard_failure": None,
                "grip_guard_releases": [], "after": {"contacts_valid": True}, "contact_invalid": False,
                "native_contact_failure_class": None, "support_admission": None,
                "support_admission_failure": None, "control_failure_class": None,
                "pelvis_drop_from_initial_m": 0., "large_fall": False, "goal_reached": False,
                "outcome": "LOCAL_REFERENCE_REJECTION_NOT_FALL", "reward": -1., "reward_terms": {"reject": -1.},
                "post_execution": {"terminal_observation": None, "terminal_phase": None, "phase_available": False,
                                   "native_guard_subset": None, "native_guard_subset_available": False, "primitive": None}}

    def test_zero_time_rejection_not_fall_or_abort_and_corruption_rejected(self):
        trace = self.trace()
        audit.audit_trace_classification(trace)
        for key, value in (("large_fall", True), ("outcome", "MEASURED_LARGE_FALL"),
                           ("preexecution_rejection", False), ("contact_invalid", True), ("reward", 0)):
            bad = deepcopy(trace)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.audit_trace_classification(bad)

    def test_support_abort_is_not_native_rupture_or_measured_fall(self):
        trace = self.trace()
        trace.update(physical_failure=True, terminated=True, native_intervals=100, status="CONTROL_FAILURE",
                     reason="remaining-hand capacity", preexecution_rejection=False,
                     support_admission_failure={"scope": "estimate"},
                     control_failure_class="SUPPORT_ADMISSION_FAILURE_NOT_NATIVE_RUPTURE",
                     outcome="SUPPORT_ADMISSION_ABORT_NOT_MEASURED_FALL")
        audit.audit_trace_classification(trace)
        trace["control_failure_class"] = "CONTROL_FAILURE"
        with self.assertRaises(ValueError):
            audit.audit_trace_classification(trace)

    def test_phase_guard_and_primitive_action_corruption(self):
        trace = self.trace()
        trace["post_execution"]["terminal_phase"] = "REACH"
        with self.assertRaisesRegex(ValueError, "Phase"):
            audit.audit_trace_classification(trace)
        trace = self.trace()
        trace["action_label"] = "LEFT_HAND:left_reach_target"
        trace["post_execution"].update(primitive="hand", moving_limb="RIGHT_HAND", target="reach_target")
        with self.assertRaisesRegex(ValueError, "Primitive/action"):
            audit.audit_trace_classification(trace)


class RolloutCaptureTests(unittest.TestCase):
    def test_gae_terminal_native_budget_vs_rollout_cut(self):
        rewards = np.array([[2.]])
        values = np.array([[.5]])
        starts = np.array([[1.]])
        terminal, target = audit.independent_gae(rewards, values, starts, np.array([100.]), np.array([True]))
        self.assertEqual(terminal.item(), 1.5)
        self.assertEqual(target.item(), 2.)
        cut, target = audit.independent_gae(rewards, values, starts, np.array([3.]), np.array([False]))
        self.assertAlmostEqual(cut.item(), 2 + .99 * 3 - .5)
        self.assertAlmostEqual(target.item(), 2 + .99 * 3)

    def test_gae_internal_reset_boundary_and_external_truncation_reward(self):
        adv, ret = audit.independent_gae(np.array([[1.], [2.]]), np.array([[.25], [.5]]),
                                         np.array([[1.], [1.]]), np.array([9.]), np.array([True]))
        np.testing.assert_allclose(adv[:, 0], [.75, 1.5])
        np.testing.assert_allclose(ret[:, 0], [1., 2.])
        _, target = audit.independent_gae(np.array([[2. + .99 * 3]]), np.array([[.5]]),
                                          np.array([[1.]]), np.array([999.]), np.array([True]))
        self.assertAlmostEqual(target.item(), 4.97)

    def test_gae_two_env_reverse_calculation(self):
        rewards = np.array([[1., 2.], [3., 4.]])
        values = np.array([[.5, 1.], [1.5, 2.]])
        starts = np.array([[1., 1.], [0., 1.]])
        adv, ret = audit.independent_gae(rewards, values, starts, np.array([2.5, 9.]), np.array([False, True]))
        last = 3 + .99 * 2.5 - 1.5
        np.testing.assert_allclose(adv, [[1 + .99 * 1.5 - .5 + .99 * .95 * last, 1.], [last, 2.]])
        np.testing.assert_allclose(ret, adv + values)

    def test_capture_hashed_npz_shapes_log_prob_and_no_mutation(self):
        buffer = rollout()
        original = deepcopy(buffer)
        p = buffer.action_masks / 2
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            output = Path(folder) / "rollout.npz"
            arrays, manifest = audit.capture_rollout(buffer, last_values=np.array([3.]), dones=np.array([False]),
                                                     probabilities=p, output=output)
            self.assertTrue(manifest["independent_gae_checked"])
            self.assertTrue(manifest["log_probability_consistency_checked"])
            self.assertEqual(manifest["npz_sha256"], audit.file_sha(output))
            with np.load(output, allow_pickle=False) as archive:
                self.assertEqual(set(archive.files), set(arrays))
                for key in arrays:
                    np.testing.assert_array_equal(archive[key], arrays[key])
            with self.assertRaises(FileExistsError):
                audit.capture_rollout(buffer, last_values=np.array([3.]), dones=np.array([False]), output=output)
        np.testing.assert_array_equal(buffer.advantages, original.advantages)
        arrays["rewards"][:] = 99
        np.testing.assert_array_equal(buffer.rewards, original.rewards)

    def test_capture_never_claims_log_prob_check_without_generating_policy(self):
        _, manifest = audit.capture_rollout(rollout(), last_values=np.array([3.]), dones=np.array([False]))
        self.assertFalse(manifest["log_probability_consistency_checked"])
        self.assertIn("NOT_HISTORICAL", manifest["kind"])

    def test_capture_malformed_nonfinite_mask_terminal_logprob_and_gae(self):
        for defect in ("not_full", "flattened", "nan", "mask_zero", "mask_fraction", "invalid_action",
                       "terminal", "log_prob", "advantage", "return", "shape", "dtype"):
            with self.subTest(defect=defect):
                buffer = rollout()
                if defect == "not_full": buffer.full = False
                elif defect == "flattened": buffer.generator_ready = True
                elif defect == "nan": buffer.values[0, 0] = np.nan
                elif defect == "mask_zero": buffer.action_masks[0] = 0
                elif defect == "mask_fraction": buffer.action_masks[0, 0, 5] = .5
                elif defect == "invalid_action": buffer.actions[0, 0, 0] = 36
                elif defect == "terminal": buffer.observations["observation_valid"][0] = 0
                elif defect == "log_prob": buffer.log_probs[0] = 0
                elif defect == "advantage": buffer.advantages[0] += 1
                elif defect == "return": buffer.returns[0] += 1
                elif defect == "shape": buffer.actions = buffer.actions[..., 0]
                elif defect == "dtype": buffer.observations["qpos"] = buffer.observations["qpos"].astype(np.float64)
                with self.assertRaises(ValueError):
                    audit.capture_rollout(buffer, last_values=np.array([3.]), dones=np.array([False]),
                                          probabilities=rollout().action_masks / 2)

    def test_all_zero_terminal_observation_is_not_a_decision(self):
        obs = {k: v[:, 0] for k, v in observations().items()}
        masks = np.zeros((2, 37), dtype=bool)
        obs["action_mask"][:] = 0
        audit.bc._validate_observations(obs, masks, allow_terminal=True)
        with self.assertRaisesRegex(ValueError, "Empty mask"):
            audit.bc._validate_observations(obs, masks)


class ProbabilityAndRngTests(unittest.TestCase):
    def readout(self, p):
        p = np.array(p, dtype=float)
        z = np.log(np.maximum(p, 1e-300))
        order = np.argsort(-p, axis=1, kind="stable")
        return {"probabilities": p, "logits": z, "argmax": p.argmax(1),
                "top2_logit_margin": z[np.arange(len(p)), order[:, 0]] - z[np.arange(len(p)), order[:, 1]],
                "entropy": -(p * z).sum(1)}

    def test_proper_kl_js_entropy_margin_and_argmax_are_distinct(self):
        a = self.readout([[.5, .5], [.9, .1]])
        b = self.readout([[.25, .75], [.8, .2]])
        c = audit.probability_comparison(a, b, np.array([0, 1]))
        expected = np.mean([.5 * np.log(.5 / .25) + .5 * np.log(.5 / .75),
                            .9 * np.log(.9 / .8) + .1 * np.log(.1 / .2)])
        self.assertAlmostEqual(c["kl_a_b_mean"], expected)
        self.assertGreater(c["kl_b_a_mean"], 0)
        self.assertGreater(c["js_mean"], 0)
        self.assertLess(c["js_mean"], np.log(2))
        self.assertEqual(c["argmax_same"], 1)
        self.assertEqual(c["distribution_changed_rows"], 2)
        self.assertAlmostEqual(c["fixed_a_top2_logit_margin_delta"][0], -np.log(3))
        same = audit.probability_comparison(a, a, np.array([0, 1]))
        self.assertEqual(same["js_mean"], 0)
        self.assertEqual(same["kl_a_b_mean"], 0)

    def test_batch_error_never_silently_widens_primary_tolerance(self):
        obs = {k: v[:, 0] for k, v in observations().items()}
        masks = obs["action_mask"].astype(bool)
        p = np.zeros((2, 37))
        p[:, 5], p[:, 13] = .6, .4
        q = p.copy()
        q[:, 5] += 1e-6
        q[:, 13] -= 1e-6
        primary = self.readout(p)
        single = self.readout(q)
        policy = SimpleNamespace(obs_to_tensor=lambda o: (None, None),
                                 get_distribution=lambda *a, **kw: torch.distributions.Categorical(probs=torch.tensor(p)))
        models = {name: SimpleNamespace(policy=policy) for name in ("bc", "ppo128", "ppo256")}
        read = lambda *a, single=False, **kw: self.readout(q if single else p)
        with patch.object(audit, "read_policy", side_effect=read):
            with self.assertRaisesRegex(ValueError, "Single/batch"):
                audit.audit_readset(models, obs, np.array([5, 13]), masks, [{}, {}])
            result = audit.audit_readset(models, obs, np.array([5, 13]), masks, [{}, {}], enforce_batch_parity=False)
        self.assertFalse(result["batch_tolerance_enforced"])
        self.assertFalse(result["models"]["bc"]["single_batch_within_absolute_tolerance"])
        self.assertGreater(result["models"]["bc"]["single_batch_max_abs_error"], audit.BATCH_ATOL)

    def test_rng_replay_seeds_once_not_each_decision_and_restores_global_state(self):
        obs = {k: v[0, 0].tolist() for k, v in observations().items()}
        class Sample:
            observation_space = None
            def predict(self, observation, deterministic, action_masks):
                self.assert_not_deterministic = not deterministic
                action = torch.multinomial(torch.tensor([.4, .6]), 1).item()
                return np.array(5 if action == 0 else 13), None
        model = Sample()
        records = []
        torch.manual_seed(7)
        actions = [int(model.predict(None, False, None)[0]) for _ in range(12)]
        self.assertGreater(len(set(actions)), 1)
        for arm in ("bc", "bc_ppo"):
            records.append({"identity": {"policy": arm, "seed": 7, "case_index": 0, "action_seed": 7},
                            "traces": [{"observation": obs, "action_index": action} for action in actions]})
        state = torch.get_rng_state()
        restore = lambda raw, space: ({k: np.asarray(v) for k, v in raw.items()}, np.array([True]))
        with patch.object(audit.probe, "restore_observation", side_effect=restore):
            result = audit.rng_replay(records, {"bc": model, "ppo256": model})
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(result["arms"]["bc"]["saved_actions_reproduced"], 12)
        self.assertEqual(result["arms"]["bc"]["same_observation_same_rng_choices"], 12)
        records[0]["traces"][1]["action_index"] = 36
        with patch.object(audit.probe, "restore_observation", side_effect=restore):
            with self.assertRaisesRegex(ValueError, "replay failed"):
                audit.rng_replay(records, {"bc": model, "ppo256": model})


if __name__ == "__main__":
    unittest.main()
