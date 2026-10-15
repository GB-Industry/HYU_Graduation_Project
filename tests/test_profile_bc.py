"""Fast real-SB3 SYNTHETIC schema-2 tests. No native construction or PPO learning.

Run: .venv/bin/python -m unittest tests.test_profile_bc -v
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from sb3_contrib import MaskablePPO
import torch

from scripts import train_profile_bc as bc


def synthetic_space():
    spaces = {}
    for key, shape in bc.SHAPES.items():
        if key in bc.BINARY_KEYS:
            spaces[key] = gym.spaces.MultiBinary(shape)
        else:
            low, high = (-1., 1.) if key == "control" else (0., np.inf) if key in (
                "profile", "motor_limits", "hands") else (-np.inf, np.inf)
            spaces[key] = gym.spaces.Box(low, high, shape, dtype=np.float32)
    return gym.spaces.Dict(spaces)


class SyntheticSpacesOnly(gym.Env):
    """Declares original-sized spaces; reset/step are forbidden even in tests."""
    observation_space = synthetic_space()
    action_space = gym.spaces.Discrete(37)

    def reset(self, **kwargs):
        raise AssertionError("BC must not reset an environment")

    def step(self, action):
        raise AssertionError("BC must not step an environment")


def synthetic_model(seed=314159):
    torch.set_num_threads(1)
    return MaskablePPO("MultiInputPolicy", SyntheticSpacesOnly(), n_steps=2,
                       batch_size=2, n_epochs=1, seed=seed, device="cpu",
                       policy_kwargs={"net_arch": [64, 64]})


def synthetic_arrays():
    # Two genuine identical-input teacher labels. Metadata cannot disambiguate.
    observations = {key: np.zeros((6, *shape), dtype=np.int8 if key in bc.BINARY_KEYS else np.float32)
                    for key, shape in bc.SHAPES.items()}
    masks = np.zeros((6, 37), dtype=bool)
    masks[:, [0, 2, 36]] = True
    observations["action_mask"][:] = masks
    observations["observation_valid"][:] = 1
    observations["progress"][:, 0] = [0, 1, 2, 0, 1, 2]
    actions = np.array([0, 2, 2, 2, 2, 2], dtype=np.int64)
    indices = {"case_index": np.zeros(6, dtype=np.int64),
               "trajectory_index": np.repeat(np.arange(2, dtype=np.int64), 3),
               "step_index": np.tile(np.arange(3, dtype=np.int64), 2)}
    return observations, actions, masks, indices


def save_arrays(path, observations, actions, masks, indices, **extra):
    np.savez(path, **{f"obs__{k}": v for k, v in observations.items()},
             actions=actions, masks=masks, **indices, **extra)


def json_file(path, value):
    path.write_text(json.dumps(value, sort_keys=True))


def sources():
    name = "scripts/train_profile_bc.py"
    return {name: bc.file_sha256(bc.ROOT / name)}


def dataset_fixture(folder):
    path = folder / "dataset.npz"
    arrays = synthetic_arrays()
    save_arrays(path, *arrays)
    sha = bc.file_sha256(path)
    test_sha = bc.file_sha256(bc.ROOT / "tests/test_profile_bc.py")
    json_file(folder / "manifest.json", {"kind": "SCHEMA2_VALIDATED_PROFILE_DEMONSTRATIONS",
              "frozen": {"source_hashes": sources(), "test_sha256": test_sha, "evidence_hashes": {}}})
    episode_hashes = {}
    for index in range(2):
        episode_path = folder / f"episode-{index}.json"
        json_file(episode_path, {"goal_reached": True, "data_valid": True, "error": None})
        episode_hashes[episode_path.name] = bc.file_sha256(episode_path)
    gates = {key: True for key in ("complete", "data_valid", "source_hashes_stable", "evidence_hashes_stable",
                                  "independent_spawned_workers", "metadata_excluded_from_actor")}
    json_file(folder / "report.json", gates | {"dataset_sha256": sha, "source_hashes_end": sources(),
               "errors": [], "episodes": 2, "native_goal_count": 2, "test_sha256_end": test_sha,
               "manifest_sha256": bc.file_sha256(folder / "manifest.json"), "episode_hashes": episode_hashes})
    return path, arrays


def initial_fixture(folder, model):
    path = folder / "untrained.zip"
    model.save(path)
    json_file(folder / "manifest.json", {"kind": "SCOPE_A_CAPPED_MASKABLE_PPO_PILOT",
               "observation_schema": 2, "frozen": {"source_hashes": sources()}})
    json_file(folder / "untrained.json", {"decisions": 0, "updated": False,
               "sha256": bc.file_sha256(path), "manifest_sha256": bc.file_sha256(folder / "manifest.json")})
    return path


class DatasetTests(unittest.TestCase):
    def test_roundtrip_original_types_and_separate_nonactor_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            path, arrays = dataset_fixture(Path(folder))
            loaded = bc.load_dataset(path.parent)
            for original, actual in zip(arrays, loaded):
                if isinstance(original, dict):
                    self.assertEqual(set(original), set(actual))
                    for key in original:
                        np.testing.assert_array_equal(original[key], actual[key])
                        self.assertEqual(original[key].dtype, actual[key].dtype)
                else:
                    np.testing.assert_array_equal(original, actual)
            self.assertEqual(set(loaded[0]), set(bc.SHAPES))
            self.assertEqual(set(loaded[3]), set(bc.INDEX_KEYS))
            self.assertEqual(bc.dataset_evidence(path)["sha256"], bc.file_sha256(path))

    def test_missing_dataset_is_actionable_without_any_output_or_native_work(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "Dataset not ready"):
                bc.load_dataset(Path(folder) / "not-collected")
            with self.assertRaisesRegex(FileNotFoundError, "Dataset not ready"):
                bc.dataset_evidence(Path(folder) / "not-collected")

    def test_bad_dtype_shape_nonfinite_masked_label_and_mask_disagreement(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.npz"
            for kind in ("dtype", "shape", "nan", "masked", "range", "mismatch", "empty", "indices", "binary", "object"):
                with self.subTest(kind=kind):
                    obs, actions, masks, indices = synthetic_arrays()
                    if kind == "dtype":
                        obs["qpos"] = obs["qpos"].astype(np.float64)
                    elif kind == "shape":
                        obs["profile"] = obs["profile"][:, :13]
                    elif kind == "nan":
                        obs["qvel"][0, 0] = np.nan
                    elif kind == "masked":
                        actions[0] = 1
                    elif kind == "range":
                        actions[0] = 37
                    elif kind == "mismatch":
                        masks[0, 1] = True
                    elif kind == "empty":
                        masks[0] = False
                        obs["action_mask"][0] = 0
                    elif kind == "indices":
                        indices["step_index"][0] = 99
                    elif kind == "binary":
                        obs["contacts"][0, 0, 0] = 2
                    else:
                        obs["qpos"] = obs["qpos"].astype(object)
                    save_arrays(path, obs, actions, masks, indices)
                    with self.assertRaises(ValueError):
                        bc.load_dataset(path)

    def test_future_metadata_or_additional_observation_cannot_enter_actor(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.npz"
            for name in ("future_goal", "obs__route", "obs__future_success"):
                save_arrays(path, *synthetic_arrays(), **{name: np.ones(6)})
                with self.assertRaisesRegex(ValueError, "extra="):
                    bc.load_dataset(path)
            obs, _, masks, indices = synthetic_arrays()
            with self.assertRaisesRegex(ValueError, "exactly the original"):
                bc.masked_probabilities(synthetic_model(), obs | indices, masks)

    def test_stale_dataset_source_trajectory_and_completion_gates_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, _ = dataset_fixture(root)
            report = bc.read_json(root / "report.json")
            for change in ("dataset", "source", "missing", "incomplete", "episode", "gate", "error"):
                bad = copy.deepcopy(report)
                if change == "dataset":
                    bad["dataset_sha256"] = "0" * 64
                elif change == "source":
                    bad["source_hashes_end"]["scripts/train_profile_bc.py"] = "0" * 64
                elif change == "missing":
                    del bad["dataset_sha256"]
                elif change == "incomplete":
                    bad["complete"] = False
                elif change == "episode":
                    bad["episode_hashes"]["episode-0.json"] = "0" * 64
                elif change == "gate":
                    bad["data_valid"] = False
                else:
                    bad["errors"] = ["collection failed"]
                json_file(root / "report.json", bad)
                with self.assertRaises(ValueError):
                    bc.dataset_evidence(path)

    def test_identical_input_entropy_floor_respects_both_valid_teacher_labels(self):
        obs, actions, masks, _ = synthetic_arrays()
        floor = bc.empirical_entropy_floor(obs, actions, masks)
        self.assertAlmostEqual(floor["nll_floor"], float(np.log(2.)) / 3)
        self.assertEqual(floor["identical_input_groups"], 3)
        self.assertEqual(floor["ambiguous_groups"], 1)
        self.assertEqual(floor["ambiguous_labels"][0]["action_counts"], {0: 1, 2: 1})
        # A real observable feature difference removes the ambiguity, unlike IDs.
        obs["qpos"][3, 0] = .25
        self.assertEqual(bc.empirical_entropy_floor(obs, actions, masks)["nll_floor"], 0.)


class ActorAndTransferTests(unittest.TestCase):
    def test_five_epoch_actual_masked_bc_changes_only_actor_and_not_ppo(self):
        model = synthetic_model()
        obs, actions, masks, _ = synthetic_arrays()
        original = {k: v.clone() for k, v in model.policy.state_dict().items()}
        probabilities = bc.masked_probabilities(model, obs, masks)
        with patch.object(model, "learn", side_effect=AssertionError("No PPO learn")), \
                patch.object(model.policy.optimizer, "step", side_effect=AssertionError("No PPO optimizer")), \
                patch.object(model.policy, "get_distribution", wraps=model.policy.get_distribution) as distribution:
            report = bc.fit_actor(model, obs, actions, masks, epochs=5)
        self.assertGreater(distribution.call_count, 5)
        self.assertEqual(report["best_epoch"], 5)
        self.assertLess(report["best_training_nll"], report["initial_training_nll"])
        self.assertEqual(report["best_training_nll"], min(r["training_nll"] for r in report["metrics"]))
        self.assertEqual(report["hashes_before"]["critic_sha256"], report["hashes_after"]["critic_sha256"])
        self.assertNotEqual(report["hashes_before"]["actor_sha256"], report["hashes_after"]["actor_sha256"])
        for name, value in model.policy.state_dict().items():
            if not name.startswith(bc.ACTOR_PREFIXES):
                self.assertEqual(value.cpu().numpy().tobytes(), original[name].cpu().numpy().tobytes())
        self.assertEqual(model.num_timesteps, 0)
        self.assertEqual(model._n_updates, 0)
        self.assertEqual(len(model.policy.optimizer.state), 0)
        after = bc.masked_probabilities(model, obs, masks)
        self.assertFalse(np.array_equal(probabilities, after))
        self.assertTrue(np.all(after[~masks] == 0))
        restored_nll = -np.log(after[np.arange(len(actions)), actions]).mean()
        self.assertAlmostEqual(float(restored_nll), report["best_training_nll"], places=5)

    def test_seeded_fit_is_reproducible(self):
        obs, actions, masks, _ = synthetic_arrays()
        first, second = synthetic_model(), synthetic_model()
        one = bc.fit_actor(first, obs, actions, masks, epochs=5)
        two = bc.fit_actor(second, obs, actions, masks, epochs=5)
        self.assertEqual(one["hashes_after"], two["hashes_after"])
        self.assertEqual(one["metrics"], two["metrics"])

    def test_best_state_is_cloned_not_last_state_when_later_epoch_is_worse(self):
        model = synthetic_model()
        obs, actions, masks, _ = synthetic_arrays()
        real_step = torch.optim.Adam.step
        calls = []

        def worsen(optimizer, *args, **kwargs):
            result = real_step(optimizer, *args, **kwargs)
            calls.append(True)
            if len(calls) >= 2:
                with torch.no_grad():
                    model.policy.action_net.bias[36] += 20.
            return result

        with patch.object(torch.optim.Adam, "step", worsen):
            report = bc.fit_actor(model, obs, actions, masks, epochs=5)
        self.assertEqual(report["best_epoch"], 1)
        actual = bc.masked_probabilities(model, obs, masks)
        self.assertAlmostEqual(float(-np.log(actual[np.arange(6), actions]).mean()), report["best_training_nll"], places=5)

    def test_space_contains_each_row_and_nonoriginal_architecture_rejected(self):
        model = synthetic_model()
        obs, actions, masks, _ = synthetic_arrays()
        with patch.object(model.observation_space, "contains", wraps=model.observation_space.contains) as contains:
            bc.validate_dataset(model, obs, actions, masks)
            self.assertEqual(contains.call_count, len(actions))
        obs["control"][0, 0] = 2.
        with self.assertRaisesRegex(ValueError, "outside the old"):
            bc.validate_dataset(model, obs, actions, masks)
        obs["control"][0, 0] = 0.
        model.policy.mlp_extractor.policy_net[1] = torch.nn.ReLU()
        with self.assertRaisesRegex(ValueError, "architecture"):
            bc.fit_actor(model, obs, actions, masks, epochs=5)

    def test_exact_full_transfer_with_terminal_masks_and_archive_roundtrip(self):
        source, target = synthetic_model(), synthetic_model()
        obs, actions, masks, _ = synthetic_arrays()
        bc.fit_actor(source, obs, actions, masks, epochs=5)
        # Terminals are not training labels, but must preserve SB3 inference parity.
        masks[-1] = False
        obs["action_mask"][-1] = 0
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bc.zip"
            source.save(path)
            loaded = MaskablePPO.load(path, env=None, device="cpu")
            evidence = bc.transfer_policy(target, loaded, obs, masks)
            self.assertIsNone(loaded.get_env())
        self.assertEqual(evidence["max_probability_difference"], 0.)
        self.assertTrue(evidence["critic_unchanged"])
        self.assertEqual(bc.policy_hashes(target), bc.policy_hashes(source))
        self.assertEqual(target.policy.optimizer.state_dict()["state"], {})
        self.assertEqual(target.num_timesteps, 0)
        self.assertEqual(target._n_updates, 0)
        np.testing.assert_array_equal(bc.masked_probabilities(target, obs, masks), bc.masked_probabilities(source, obs, masks))
        self.assertTrue(all(p.requires_grad for p in target.policy.parameters()))

    def test_transfer_refuses_wrong_critic_nonzero_ppo_and_unlabeled_source(self):
        source, target = synthetic_model(), synthetic_model()
        obs, actions, masks, _ = synthetic_arrays()
        with self.assertRaisesRegex(ValueError, "labeled BC"):
            bc.transfer_policy(target, source, obs, masks)
        bc.fit_actor(source, obs, actions, masks, epochs=5)
        with torch.no_grad():
            target.policy.value_net.bias.add_(1.)
        with self.assertRaisesRegex(ValueError, "critic"):
            bc.transfer_policy(target, source, obs, masks)
        target = synthetic_model()
        target.num_timesteps = 1
        with self.assertRaisesRegex(ValueError, "zero PPO"):
            bc.transfer_policy(target, source, obs, masks)
        target.num_timesteps = 0
        target.policy.optimizer.state[next(target.policy.parameters())]["step"] = torch.tensor(1.)
        with self.assertRaisesRegex(ValueError, "empty PPO optimizer"):
            bc.transfer_policy(target, source, obs, masks)

    def test_initial_chain_checked_before_load_and_old_metadata_not_rewritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = initial_fixture(root, synthetic_model())
            original = (root / "untrained.json").read_bytes()
            loaded, evidence = bc.load_initial(path)
            self.assertEqual(evidence["sha256"], bc.file_sha256(path))
            self.assertIsNone(loaded.get_env())
            self.assertEqual(original, (root / "untrained.json").read_bytes())
            provenance = bc.read_json(root / "untrained.json")
            for key, value in (("sha256", "stale"), ("manifest_sha256", "stale"),
                               ("decisions", 128), ("updated", True)):
                json_file(root / "untrained.json", provenance | {key: value})
                with patch.object(bc.MaskablePPO, "load", side_effect=AssertionError("must verify before pickle")):
                    with self.assertRaisesRegex(ValueError, "provenance/hash"):
                        bc.load_initial(path)

    def test_archive_facade_checks_hashes_and_transfers_without_optimizer_state(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "data"
            data.mkdir()
            dataset_path, (obs, actions, masks, _) = dataset_fixture(data)
            source = synthetic_model()
            report = bc.fit_actor(source, obs, actions, masks, epochs=5)
            source.bc_metadata = {"dataset_sha256": bc.file_sha256(dataset_path), "initial_sha256": "fixture"}
            source.save(root / "bc.zip")
            json_file(root / "manifest.json", {"status": bc.BC_STATUS, "frozen": {"source_hashes": sources(),
                       "dataset": bc.dataset_evidence(dataset_path), "initial": {"sha256": "fixture"}}})
            json_file(root / "report.json", {"kind": "SYNTHETIC_BC_FIXTURE"})
            critic = report["hashes_after"]["critic_sha256"]
            provenance = {"status": bc.BC_STATUS, "model_sha256": bc.file_sha256(root / "bc.zip"),
                          "manifest_sha256": bc.file_sha256(root / "manifest.json"),
                          "report_sha256": bc.file_sha256(root / "report.json"),
                          "new_ppo_initial_num_timesteps_expected": 0, "ppo_num_timesteps": 0,
                          "new_ppo_initial_updates_expected": 0, "ppo_optimizer_states": 0,
                          "dataset_sha256": bc.file_sha256(dataset_path), "initial_sha256": "fixture",
                          "ppo_updates": 0, "critic_before_sha256": critic, "critic_after_sha256": critic,
                          "actor_sha256": report["hashes_after"]["actor_sha256"]}
            json_file(root / "bc.json", provenance)
            result = bc.initialize_from_bc(synthetic_model(), root)
            self.assertEqual(result["max_probability_difference"], 0.)
            self.assertEqual(result["ppo_optimizer_states"], 0)
            for key in ("model_sha256", "manifest_sha256", "report_sha256", "actor_sha256", "dataset_sha256"):
                with self.subTest(key=key):
                    json_file(root / "bc.json", provenance | {key: "stale"})
                    with self.assertRaises(ValueError):
                        bc.initialize_from_bc(synthetic_model(), root, dataset_path)
            json_file(root / "bc.json", provenance)
            # Even an innocuous dataset-report rewrite invalidates the frozen evidence.
            dataset_report = bc.read_json(data / "report.json")
            json_file(data / "report.json", dataset_report | {"changed_after_bc": True})
            with self.assertRaisesRegex(ValueError, "frozen BC dataset"):
                bc.initialize_from_bc(synthetic_model(), root, dataset_path)


if __name__ == "__main__":
    unittest.main()
