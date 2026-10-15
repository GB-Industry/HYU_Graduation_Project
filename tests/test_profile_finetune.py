"""Fast real checked PPO on a SYNTHETIC schema-2 VecEnv; zero native work.

Run: .venv/bin/python -m unittest tests.test_profile_finetune -v
No test invokes the native worker factories or writes production outputs.
"""
from contextlib import ExitStack
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import finetune_profile_ppo as ft
from tests.test_profile_bc import (dataset_fixture, initial_fixture, json_file,
                                   sources, synthetic_arrays, synthetic_model, synthetic_space)

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

pilot, bc = ft.pilot, ft.bc


def bc_fixture(root):
    data, initial = root / "data", root / "initial"
    data.mkdir()
    initial.mkdir()
    dataset, _ = dataset_fixture(data)
    obs, actions, masks, _ = synthetic_arrays()
    obs = {k: np.tile(v, (7, *([1] * (v.ndim - 1)))) for k, v in obs.items()}
    actions, masks = np.tile(actions, 7), np.tile(masks, (7, 1))
    np.savez(dataset, **{f"obs__{k}": v for k, v in obs.items()}, actions=actions, masks=masks,
             trajectory_index=np.repeat(np.arange(14, dtype=np.int64), 3),
             step_index=np.tile(np.arange(3, dtype=np.int64), 14),
             case_index=np.repeat(np.arange(14, dtype=np.int64) % 9, 3))
    json_file(data / "report.json", bc.read_json(data / "report.json") | {"dataset_sha256": bc.file_sha256(dataset)})
    source = synthetic_model()
    initial_path = initial_fixture(initial, source)
    _, initial_evidence = bc.load_initial(initial_path)
    source.bc_status = bc.BC_STATUS
    with torch.no_grad():
        source.policy.action_net.bias[2] += .25
    source.bc_metadata = {"dataset_sha256": bc.file_sha256(dataset), "initial_sha256": initial_evidence["sha256"]}
    source.save(root / "bc.zip")
    json_file(root / "manifest.json", {"status": bc.BC_STATUS, "frozen": {
        "source_hashes": sources(), "dataset": bc.dataset_evidence(dataset), "initial": initial_evidence}})
    json_file(root / "report.json", {"kind": "SYNTHETIC_BC_FIXTURE_NO_NATIVE_OR_FITTING"})
    hashes = bc.policy_hashes(source)
    json_file(root / "bc.json", {"status": bc.BC_STATUS, "model_sha256": bc.file_sha256(root / "bc.zip"),
        "manifest_sha256": bc.file_sha256(root / "manifest.json"),
        "report_sha256": bc.file_sha256(root / "report.json"),
        "new_ppo_initial_num_timesteps_expected": 0, "new_ppo_initial_updates_expected": 0,
        "ppo_num_timesteps": 0, "ppo_updates": 0, "ppo_optimizer_states": 0,
        "critic_before_sha256": hashes["critic_sha256"], "critic_after_sha256": hashes["critic_sha256"],
        "actor_sha256": hashes["actor_sha256"], "dataset_sha256": bc.file_sha256(dataset),
        "initial_sha256": initial_evidence["sha256"]})
    return root / "bc.zip", dataset, source


class ToySchemaTwo(gym.Env):
    observation_space = synthetic_space()
    action_space = gym.spaces.Discrete(37)

    def __init__(self, physical=False, length=3):
        self.physical, self.length = physical, length
        self.steps, self.resets, self.total_steps = 0, 0, 0

    def action_masks(self):
        mask = np.zeros(37, dtype=bool)
        mask[[0, 2, 36]] = True
        return mask

    def observation(self):
        obs = {k: np.zeros(s.shape, dtype=s.dtype) for k, s in self.observation_space.spaces.items()}
        obs["action_mask"][:] = self.action_masks()
        obs["observation_valid"][:] = 1
        obs["progress"][0] = self.steps % 3
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.resets += 1
        return self.observation(), {}

    def step(self, action):
        assert self.action_masks()[action]
        self.steps += 1
        self.total_steps += 1
        done = self.steps == self.length
        info = {"pilot": {"kind": "SYNTHETIC", "physical_failure": self.physical}}
        if done:
            info.update(pilot_episode={"physical_failure": self.physical, "goal_reached": False},
                        episode={"r": 0., "l": self.steps, "t": 0.})
        return self.observation(), 0., done, False, info


class ToyVec(DummyVecEnv):
    def __init__(self, env_fns, ledger, sampler, physical=False, length=3):
        assert len(env_fns) == 4  # The supplied native factories are NEVER called.
        self.ledger = ledger
        super().__init__([lambda: ToySchemaTwo(physical, length) for _ in range(4)])
        sampler.workers = self

    def step_async(self, actions):
        self.ledger.reserve(len(actions))
        self.assert_reserved = pilot.read_json(self.ledger.path)["pending"]["count"] == 4
        super().step_async(actions)

    def step_wait(self):
        result = super().step_wait()
        self.ledger.acknowledge()
        return result


class FineTuneTests(unittest.TestCase):
    def run_synthetic(self, root, *, physical=False, length=3, bad=None, nll=None, mutate=None):
        bc_path, dataset, source = bc_fixture(root)
        output = root / "run"
        native_audit = ft.ROOT / "outputs/stage6b-ppo-mask-audit/report.json"
        original_read, original_hash, original_new = pilot.read_json, pilot.file_hash, ft.new_model
        vecs, models = [], []

        def construct(fns, ledger, sampler):
            vec = ToyVec(fns, ledger, sampler, physical, length)
            vecs.append(vec)
            return vec

        def model(env, config):
            result = original_new(env, config)
            models.append(result)
            if bad == "critic":
                with torch.no_grad():
                    result.policy.value_net.bias.add_(1.)
            if bad == "optimizer":
                result.policy.optimizer.state[next(result.policy.parameters())]["step"] = torch.tensor(1.)
            return result

        original_initialize = bc.initialize_from_bc

        def initialize(*args):
            self.assertEqual(vecs[0].envs[0].resets, 0)
            result = original_initialize(*args)
            if mutate:
                mutate(dataset, args[0])
            return result

        with ExitStack() as stack:
            stack.enter_context(patch.object(pilot, "BudgetSubprocVecEnv", side_effect=construct))
            stack.enter_context(patch.object(pilot, "make_worker", side_effect=AssertionError("No native workers")))
            stack.enter_context(patch.object(pilot, "validate_audit"))  # No synthetic native-audit claims.
            stack.enter_context(patch.object(pilot, "read_json", side_effect=lambda p:
                {} if Path(p) == native_audit else original_read(p)))
            stack.enter_context(patch.object(pilot, "file_hash", side_effect=lambda p:
                "synthetic-audit" if Path(p) == native_audit else original_hash(p)))
            stack.enter_context(patch.object(pilot, "telemetry_summary", side_effect=lambda p: {
                "actual_completed_decisions": sum(e.total_steps for e in vecs[0].envs) if vecs else 0,
                "native_intervals": 0, "kind": "SYNTHETIC"}))
            stack.enter_context(patch.object(ft, "new_model", side_effect=model))
            stack.enter_context(patch.object(bc, "initialize_from_bc", side_effect=initialize))
            if bad or mutate:
                stack.enter_context(patch.object(pilot.CheckedMaskablePPO, "learn",
                                                side_effect=AssertionError("Transfer/freeze must fail before learn")))
            if nll is not None:
                stack.enter_context(patch.object(ft, "anchor_nll", side_effect=nll))
            result = ft.main(["--bc", str(bc_path), "--dataset", str(dataset), "--output", str(output)])
        return result, output, vecs, models, source

    def test_256_only_real_checked_updates_exact_transfer_and_authoritative_archives(self):
        with tempfile.TemporaryDirectory() as folder:
            result, output, vecs, models, source = self.run_synthetic(Path(folder))
            self.assertEqual(result, 0)
            report = bc.read_json(output / "report.json")
            self.assertEqual(report["status"], "PLANNED_LIMIT_REACHED")
            self.assertEqual(report["ledger"]["cap"], 1024)
            self.assertEqual(report["ledger"]["decisions_consumed"], 256)
            self.assertEqual(models[0].num_timesteps, 256)
            self.assertEqual(sum(e.total_steps for e in vecs[0].envs), 256)
            self.assertTrue(vecs[0].assert_reserved)
            transfer = bc.read_json(output / "evidence.json")
            self.assertEqual(transfer["rows"], 42)
            self.assertEqual(transfer["max_probability_difference"], 0.)
            self.assertTrue(transfer["critic_unchanged"])
            for key in ("ppo_num_timesteps", "ppo_updates", "ppo_optimizer_states", "native_decisions_before_transfer"):
                self.assertEqual(transfer[key], 0)
            self.assertEqual(transfer["hashes_after"], bc.policy_hashes(source))
            manifest = bc.read_json(output / "manifest.json")
            from scripts.ppo_pilot_support import source_hashes
            self.assertEqual(manifest["frozen"]["core_hashes"], source_hashes())
            self.assertNotIn("scripts/finetune_profile_ppo.py", manifest["frozen"]["core_hashes"])
            self.assertIn("scripts/finetune_profile_ppo.py", manifest["frozen"]["integration_hashes"])
            self.assertEqual(manifest["planned_decisions"], 256)
            for n in (128, 256):
                loaded = pilot.CheckedMaskablePPO.load(output / f"model_{n}.zip", env=None)
                self.assertEqual(loaded.num_timesteps, n)
                self.assertEqual(loaded.bc_status, ft.PPO_STATUS)
                self.assertEqual(loaded.bc_metadata["status"], ft.PPO_STATUS)
                self.assertEqual(loaded.bc_metadata["bc_model_sha256"], transfer["bc_model_sha256"])
                self.assertTrue(loaded.policy.optimizer.state)
                check = bc.read_json(output / f"focused_checks_{n}.json")
                self.assertTrue(check["numeric_checks_passed"])
                self.assertEqual(check["metrics"]["mask_decisions_checked"], 128)
                self.assertEqual(check["native_decisions_for_checks"], 0)
            with (output / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["decisions"]) for r in rows], [128, 256])
            self.assertTrue(all(np.isfinite(float(r["train/loss"])) for r in rows))
            ledger = vecs[0].ledger
            committed = pilot.validate_checkpoint(output, ledger, pilot.file_hash(output / "manifest.json"))
            self.assertEqual(committed["decisions"], 256)
            self.assertEqual(bc.read_json(output / "state.json"), committed)
            self.assertFalse((output / "model_1024.zip").exists())
            with self.assertRaises(pilot.PilotStop):
                ledger.reserve()
            before = pilot.file_hash(output / "model_256.zip")
            with self.assertRaises(pilot.PilotStop):
                pilot.save_checkpoint(output, models[0], ledger, {}, {}, "manifest", {})
            self.assertEqual(pilot.file_hash(output / "model_256.zip"), before)

    def test_anchor_degradation_commits_128_then_stops_without_safety_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            result, output, _, models, _ = self.run_synthetic(Path(folder), nll=[1., 1.151])
            self.assertEqual(result, 0)
            self.assertEqual(models[0].num_timesteps, 128)
            report = bc.read_json(output / "report.json")
            self.assertEqual(report["status"], "STOP_DEGRADATION")
            self.assertIsNone(report["error"])
            self.assertIn("anchor NLL", report["degradation_reason"])
            self.assertTrue((output / "model_128.zip").is_file())
            self.assertFalse((output / "model_256.zip").exists())
            self.assertFalse((output / "safety_stop.json").exists())

    def test_physical_aborts_stop_at_first_updated_rollout_not_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            _, output, _, models, _ = self.run_synthetic(Path(folder), physical=True)
            self.assertEqual(models[0].num_timesteps, 128)
            report = bc.read_json(output / "report.json")
            self.assertEqual(report["status"], "STOP_DEGRADATION")
            state = bc.read_json(output / "state.json")
            self.assertGreaterEqual(state["metrics"]["completed_episodes"], 10)
            self.assertEqual(state["metrics"]["physical_abort_fraction"], 1.)
            self.assertFalse((output / "safety_stop.json").exists())

    def test_fewer_than_ten_completed_episodes_and_nll_boundary_do_not_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            _, output, _, models, _ = self.run_synthetic(Path(folder), physical=True, length=16,
                                                       nll=[0., .15, .15])
            self.assertEqual(models[0].num_timesteps, 256)
            self.assertEqual(bc.read_json(output / "state.json")["metrics"]["completed_episodes"], 8)

    def test_bad_critic_or_used_optimizer_fails_before_any_reset_step_or_learn(self):
        for bad in ("critic", "optimizer"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as folder:
                result, output, vecs, _, _ = self.run_synthetic(Path(folder), bad=bad)
                self.assertEqual(result, 1)
                self.assertTrue(all(e.resets == e.total_steps == 0 for e in vecs[0].envs))
                report = bc.read_json(output / "report.json")
                self.assertEqual(report["status"], "FAILED_CLOSED")
                self.assertIn(bad, report["error"])
                self.assertTrue((output / "safety_stop.json").is_file())

    def test_frozen_dataset_change_after_transfer_fails_before_learn(self):
        def mutate(dataset, model):
            with dataset.open("ab") as stream:
                stream.write(b"synthetic tampering")
        with tempfile.TemporaryDirectory() as folder:
            result, output, vecs, _, _ = self.run_synthetic(Path(folder), mutate=mutate)
            self.assertEqual(result, 1)
            self.assertEqual(vecs[0].envs[0].resets, 0)
            self.assertIn("Frozen", bc.read_json(output / "report.json")["error"])

    def test_exclusive_output_and_no_resume_or_budget_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(pilot, "BudgetSubprocVecEnv", side_effect=AssertionError("No launch")):
                with self.assertRaisesRegex(pilot.PilotStop, "Exclusive"):
                    ft.main(["--output", folder])
        for option in ("--resume", "--max-decisions", "--total-timesteps"):
            with self.assertRaises(SystemExit):
                ft.main([option])

    def test_ledger_pending_dispatch_remains_spent_on_interruption(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.json"
            ledger = ft.PlannedLedger(path)
            ledger.reserve()
            state = bc.read_json(path)
            self.assertEqual(state["decisions_consumed"], 4)
            self.assertEqual(state["decisions_completed"], 0)
            self.assertEqual(state["pending"]["count"], 4)
            with self.assertRaises(FileExistsError):
                ft.PlannedLedger(path)


if __name__ == "__main__":
    unittest.main()
