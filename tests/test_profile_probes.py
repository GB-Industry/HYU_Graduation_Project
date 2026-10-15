"""Synthetic profile-probe checks. No native imports/factories/jobs or PPO updates."""
import copy
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from scripts import probe_profile_policy as probes


def cases():
    result = []
    for profile, grip, fatigue, recovery in (("strong", .85, .1, .5), ("weak02", .425, .5, .2), ("weak10", .425, .5, 1.)):
        for task, left, right in (("symmetric", 1., 1.), ("left_grip_easy", 1., .3), ("right_grip_easy", .3, 1.)):
            result.append({"name": f"{profile}/{task}", "profile_name": profile, "task_name": task,
                "profile": [.55, .42, .3, .31, .27, .42, .4, 1., 1., 1., 1., grip, fatigue, recovery],
                "left_quality": left, "right_quality": right})
    return result


def space():
    return gym.spaces.Dict({k: gym.spaces.MultiBinary(shape) if k in probes.BINARY_KEYS else
                           gym.spaces.Box(-np.inf, np.inf, shape, dtype=np.float32)
                           for k, shape in probes.SHAPES.items()})


def observation(case=None):
    case = case or cases()[0]
    obs = {k: np.zeros(shape, dtype=np.int8 if k in probes.BINARY_KEYS else np.float32)
           for k, shape in probes.SHAPES.items()}
    obs["profile"][:] = case["profile"]
    obs["action_mask"][[probes.LEFT_UPPER, probes.RIGHT_UPPER, 36]] = 1
    obs["observation_valid"][:] = 1
    obs["progress"][3] = 1
    obs["warmstart"][:] = np.linspace(-100., 100., 31)
    for row, hold in enumerate((1, 3, 0, 2)):
        obs["contacts"][row, hold] = 1
    for hold in ("left_hand", "right_hand", "reach_target", "left_reach_target", "unreachable_target"):
        obs["holds"][probes.HOLD_IDS.index(hold), 9] = 1
    obs["holds"][:, 7] = 1
    for hold, side in probes.QUALITY_SIDES.items():
        obs["holds"][probes.HOLD_IDS.index(hold), 7] = case[f"{side}_quality"]
    grip = 1000. * float(obs["profile"][11])
    for hand, hold in enumerate((1, 3)):
        stamina, load = .8, 30.
        cap = grip * stamina * float(obs["holds"][hold, 7])
        obs["hands"][hand] = (stamina, load / grip, cap / grip, load / cap, 1., 1.)
    return obs


class FakePolicy:
    """Fixed probabilities; only the production tensor/distribution methods exist."""
    def __init__(self, probabilities=None):
        self.probabilities = probabilities or (.2, .6, .2)
        self.seen = []
        self.mlp_extractor = SimpleNamespace(
            policy_net=torch.nn.Sequential(torch.nn.Linear(402, 64), torch.nn.Tanh(),
                                           torch.nn.Linear(64, 64), torch.nn.Tanh()),
            value_net=torch.nn.Sequential(torch.nn.Linear(402, 64), torch.nn.Tanh(),
                                          torch.nn.Linear(64, 64), torch.nn.Tanh()))

    def set_training_mode(self, value):
        assert value is False

    def obs_to_tensor(self, obs):
        self.seen.append({k: v.copy() for k, v in obs.items()})
        return {k: torch.as_tensor(v[None].copy()) for k, v in obs.items()}, False

    def features(self, obs):
        return torch.cat([obs[k].float().flatten(1) for k in sorted(obs)], dim=1)

    def get_distribution(self, obs, action_masks):
        self.mlp_extractor.policy_net(self.features(obs))
        probabilities = torch.zeros((1, 37))
        probabilities[0, [probes.LEFT_UPPER, probes.RIGHT_UPPER, 36]] = torch.tensor(self.probabilities)
        return SimpleNamespace(distribution=SimpleNamespace(probs=probabilities))

    def predict_values(self, obs):
        self.mlp_extractor.value_net(self.features(obs))
        return torch.zeros((1, 1))

    def state_dict(self):
        return {f"{branch}.{name}": value for branch, network in (
            ("actor", self.mlp_extractor.policy_net), ("critic", self.mlp_extractor.value_net))
            for name, value in network.state_dict().items()}


class CounterfactualTests(unittest.TestCase):
    def test_capacity_consistency_and_frozen_controller_fields(self):
        original = observation()
        before = probes.observation_sha(original)
        changed, evidence = probes.counterfactual(original, cases()[4])
        self.assertTrue(evidence["admissible"])
        np.testing.assert_allclose(changed["hands"][:, 1] * (1000 * changed["profile"][11]), [30., 30.], rtol=1e-6)
        np.testing.assert_allclose(changed["hands"][:, 2], [.8, .24], rtol=1e-6)
        np.testing.assert_allclose(changed["hands"][:, 3], np.array([30., 30.]) / [340., 102.], rtol=1e-6)
        for key in probes.FROZEN_KEYS:
            self.assertEqual(original[key].tobytes(), changed[key].tobytes(), key)
        self.assertEqual(original["warmstart"].tobytes(), changed["warmstart"].tobytes())
        self.assertEqual(original["hands"][:, [0, 4, 5]].tobytes(), changed["hands"][:, [0, 4, 5]].tobytes())
        self.assertEqual(original["holds"][6].tobytes(), changed["holds"][6].tobytes())
        self.assertEqual(probes.observation_sha(original), before)

    def test_capacity_inadmissibility_excluded_without_faking_validity(self):
        original = observation()
        original["hands"][:, 1] = .3
        before = probes.observation_sha(original)
        changed, evidence = probes.counterfactual(original, cases()[4])
        self.assertIsNone(changed)
        self.assertFalse(evidence["admissible"])
        self.assertIn("EXCEEDS", evidence["exclusion_reason"])
        self.assertEqual(probes.observation_sha(original), before)

    def test_morphology_and_mislabeled_scope_observations_rejected(self):
        original = observation()
        original["profile"][3] *= 1.05
        with self.assertRaisesRegex(ValueError, "Morphology"):
            probes.counterfactual(original, cases()[0])
        with self.assertRaisesRegex(ValueError, "outside"):
            probes.validate_scope_observation(original, cases()[0])

    def test_only_named_grasp_columns_change_not_coordinate_guesses(self):
        original = observation()
        original["holds"][:, 0] = 99.
        changed, _ = probes.counterfactual(original, cases()[5])
        self.assertEqual(changed["holds"][1, 7], np.float32(.3))
        self.assertEqual(changed["holds"][3, 7], 1.)
        self.assertEqual(changed["holds"][6, 7], 1.)
        np.testing.assert_array_equal(original["holds"][:, 0], changed["holds"][:, 0])


class ReadoutTests(unittest.TestCase):
    def test_fixed_distribution_entropy_argmax_exact_inputs_and_saturation(self):
        obs = observation()
        model = SimpleNamespace(policy=FakePolicy())
        result = probes.policy_readout(model, obs, obs["action_mask"].astype(bool))
        self.assertEqual(result["argmax"], probes.RIGHT_UPPER)
        self.assertAlmostEqual(result["entropy_nats"], -sum(p * np.log(p) for p in (.2, .6, .2)), places=6)
        self.assertEqual(set(model.policy.seen[0]), set(probes.SHAPES))
        for key in probes.SHAPES:
            self.assertEqual(model.policy.seen[0][key].tobytes(), obs[key].tobytes())
        self.assertEqual(set(result["tanh_preactivations"]), {"actor.1", "actor.3", "critic.1", "critic.3"})
        for network in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
            self.assertTrue(all(p.grad is None for p in network.parameters()))
            self.assertTrue(all(not module._forward_pre_hooks for module in network.modules()))

    def test_all_zero_nonfinite_and_probability_corruption_stop(self):
        for corruption in ("zero", "nan", "bad_probs"):
            with self.subTest(corruption=corruption):
                obs = observation()
                model = SimpleNamespace(policy=FakePolicy())
                if corruption == "zero":
                    obs["action_mask"][:] = 0
                elif corruption == "nan":
                    obs["warmstart"][0] = np.nan
                else:
                    model.policy.probabilities = (float("nan"), .5, .5)
                with self.assertRaises(ValueError):
                    probes.policy_readout(model, obs, obs["action_mask"].astype(bool))

    def test_unique_weighting_checkpoint_l1_and_no_poststate_oracle(self):
        obs = observation()
        post = observation()
        post["progress"][3] = .75
        samples = [{"observation": o, "mask": o["action_mask"].astype(bool), "case_index": 0,
                    "row": i, "trajectory_index": i, "step_index": int(i == 2)}
                   for i, o in enumerate((obs, copy.deepcopy(obs), post))]
        models = {"a": SimpleNamespace(policy=FakePolicy()),
                  "b": SimpleNamespace(policy=FakePolicy((.4, .4, .2)))}
        result = probes.probe_samples(samples, cases(), models)
        self.assertEqual(result["unique_observations"], 2)
        self.assertEqual(result["duplicate_rows"], 1)
        self.assertEqual(result["observed"][0]["multiplicity"], 2)
        self.assertAlmostEqual(result["observed"][0]["checkpoint_comparisons"][0]["l1"], .4, places=6)
        source, later = result["matched_interventions"]
        self.assertEqual(sum(r["expected_source_witness_preference"] is not None for r in source["interventions"]), 4)
        self.assertTrue(all(r["expected_source_witness_preference"] is None for r in later["interventions"]))
        self.assertEqual(result["native_steps"], 0)
        self.assertEqual(result["ppo_updates"], 0)
        self.assertEqual(result["stochastic_actions_sampled"], 0)
        for a, b in zip(models["a"].policy.seen, models["b"].policy.seen):
            self.assertEqual(probes.observation_sha(a), probes.observation_sha(b))


class InputTests(unittest.TestCase):
    def test_restore_original_dtypes_and_reject_hidden_fields(self):
        obs = observation()
        raw = {k: v.tolist() for k, v in obs.items()}
        restored, mask = probes.restore_observation(raw, space())
        self.assertEqual(mask.dtype, np.bool_)
        for key in probes.SHAPES:
            self.assertEqual(restored[key].dtype, np.int8 if key in probes.BINARY_KEYS else np.float32)
        raw["route"] = "A"
        with self.assertRaisesRegex(ValueError, "actor fields"):
            probes.restore_observation(raw, space())

    def test_stored_hold_and_action_labels_validated(self):
        self.assertGreater(probes.validate_hold_metadata({"hold_ids": list(probes.HOLD_IDS)}), 0)
        self.assertGreater(probes.validate_hold_metadata({"action_labels": dict(enumerate(probes.ACTION_LABELS))}), 0)
        with self.assertRaisesRegex(ValueError, "hold_ids"):
            probes.validate_hold_metadata({"hold_ids": list(reversed(probes.HOLD_IDS))})
        with self.assertRaisesRegex(ValueError, "label"):
            probes.validate_hold_metadata({"action_index": 5, "action_label": probes.ACTION_LABELS[13]})

    def test_npz_loader_and_metadata_do_not_leak_to_actor(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            obs = observation()
            (root / "manifest.json").write_text(json.dumps({"hold_ids": list(probes.HOLD_IDS), "route": "HIDDEN"}))
            np.savez(root / "demos.npz", **{f"obs__{k}": v[None] for k, v in obs.items()},
                masks=obs["action_mask"][None].astype(bool), actions=np.array([5]), case_index=np.array([0]),
                trajectory_index=np.array([0]), step_index=np.array([0]))
            (root / "report.json").write_text(json.dumps({"complete": True, "data_valid": True, "errors": [],
                "manifest_sha256": probes.file_sha(root / "manifest.json"), "dataset_sha256": probes.file_sha(root / "demos.npz")}))
            samples, files, _ = probes.load_samples(root, None, space(), cases())
            self.assertEqual(len(samples), 1)
            self.assertEqual(len(files), 3)
            self.assertEqual(set(samples[0]["observation"]), set(probes.SHAPES))
            self.assertNotIn("route", samples[0]["observation"])

    def test_archived_initial_loader_checks_identity_hashes_and_dtype(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index, case in enumerate(cases()):
                obs = {k: v.tolist() for k, v in observation(case).items()}
                record = {"complete": True, "identity": {"case_index": index, "scope_case": case["name"],
                    "policy": "trained", "seed": 7001}, "initial_observation": obs,
                    "initial_observation_sha256": probes.value_sha(obs),
                    "traces": [{"action_index": 5, "action_label": probes.ACTION_LABELS[5]}]}
                record["payload_sha256"] = probes.value_sha(record)
                (root / f"trained-case{index:02d}-seed7001.json").write_text(json.dumps(record))
            samples, _, _ = probes.load_samples(None, root, space(), cases())
            self.assertEqual(len(samples), 9)
            path = root / "trained-case00-seed7001.json"
            record["payload_sha256"] = "tampered"
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "identity/hash"):
                probes.load_samples(None, root, space(), cases())

    def test_freeze_detects_changed_input_and_producer(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text("{}")
            frozen = {str(path): probes.file_sha(path)}
            probes.check_freeze(frozen)
            path.write_text("{\"changed\": true}")
            with self.assertRaisesRegex(ValueError, "Frozen"):
                probes.check_freeze(frozen)
        with self.assertRaisesRegex(ValueError, "source hash"):
            probes.freeze_files([], [{"source_hashes": {"scripts/probe_profile_policy.py": "wrong"}}])

    def test_import_has_no_mujoco_or_foundation_import(self):
        command = [sys.executable, "-B", "-c", "import sys; from scripts import probe_profile_policy; "
                   "assert 'mujoco' not in sys.modules; assert 'boulder_v1' not in sys.modules"]
        subprocess.run(command, cwd=probes.ROOT, check=True, capture_output=True, text=True)

    def test_main_new_output_only_and_small_summary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "fake.zip"
            archive.write_bytes(b"synthetic not a model")
            obs = observation()
            sample = {"observation": obs, "mask": obs["action_mask"].astype(bool), "case_index": 0,
                      "trajectory_index": 0, "step_index": 0, "row": 0}
            model = SimpleNamespace(policy=FakePolicy(), observation_space=space(), num_timesteps=1024)
            output = root / "new-output"
            for i in range(9):
                (root / f"trained-case{i:02d}-seed7001.json").write_text("{}")
            argv = ["--initial-observations", str(root), "--checkpoints", f"scratch={archive}", "--output", str(output)]
            with patch.object(probes, "load_model", return_value=model), \
                    patch.object(probes, "scope_declarations", side_effect=cases), \
                    patch.object(probes, "load_samples", return_value=([sample], [], [])), \
                    redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(probes.main(argv), 0)
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["native_steps"], 0)
            self.assertTrue((output / "manifest.json").is_file())
            report = json.loads((output / "report.json").read_text())
            self.assertTrue(report["complete"])
            with redirect_stderr(io.StringIO()):
                self.assertEqual(probes.main(argv), 1)


if __name__ == "__main__":
    unittest.main()
