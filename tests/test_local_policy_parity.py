"""Synthetic records and mocked GPU arrays only; no real learner or physics.

Run with python -B -m unittest discover -s tests -p test_local_policy_parity.py.
"""
from copy import deepcopy
import builtins
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import local_policy_parity as parity


BLOCKS = (("contact_task", 64), ("qpos", 32), ("qvel", 31), ("reference", 25), ("rate", 25),
    ("previous_action", 26), ("target_delta", 12), ("assigned", 32), ("goals", 32), ("moving", 4),
    ("phase", 6), ("stamina", 2), ("hand_load", 2), ("capacity", 2), ("foot_force", 16), ("foot_slip", 16),
    ("separated", 4), ("support_time", 4), ("readiness", 1), ("age", 1), ("profile", 13), ("torque", 25),
    ("ranges", 50), ("forbidden", 32), ("contact_presence", 32), ("release_time", 2), ("admitted", 1),
    ("skill_complete", 1), ("friction_utilization", 16), ("hold_friction", 8), ("hold_quality", 8),
    ("hand_active", 2), ("hand_rows", 2), ("shoe_toe_and_sole_axes", 12), ("sole_contact_patch", 16),
    ("COM_relative_to_shoes", 6), ("upper_squared_normalized_torque", 1), ("feedforward", 25),
    ("commands", 9), ("cold_reference", 25), ("plan_valid", 2), ("source_task_separation_windows", 3),
    ("root_goal_delta", 3), ("root_half_size", 3), ("target_reference_feasible", 1), ("root_region_required", 1))


def reference(observations):
    """Inert input-dependent stand-in, deliberately not the actual JAX network."""
    observations = np.asarray(observations, np.float32)
    raw = np.linspace(-3., 3., 26, dtype=np.float32)[None] + observations[:, 64:65] * np.float32(.1)
    raw[:, 9] = 1.5
    mean = np.float32(2.) * np.tanh(raw / np.float32(2.))
    log_std = np.broadcast_to(np.clip(np.linspace(-8., 1., 26, dtype=np.float32), -7., .5), mean.shape)
    action = np.tanh(mean)
    action[:, 10:] = 0.
    return mean, log_std, action


def write_json(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


class Fixture:
    def __init__(self, root, *, sampling="mean"):
        self.root = Path(root)
        self.checkpoint = self.root / "checkpoint"
        self.checkpoint.mkdir()
        # A small dummy archive, never restored by a real learner in these tests.
        np.savez(self.checkpoint / "state.npz", mocked=np.zeros(3, np.float32))
        layout, offset = {}, 0
        for name, size in BLOCKS:
            layout[name] = [offset, offset + size]
            offset += size
        self.layout = layout
        controller = dict(id="contact_task_controller_target_v1", mode="task_space_target", action_scale=.25,
            effective_hinge_authority_rad_s=.125, integrator_rate_limit_rad_s=.5, acceleration_limit_rad_s2=2.,
            gain_scale=1., reference_tau_s=1.5, reference_velocity_scale=0., allocation_period_intervals=50,
            task_space_rates=[.025, .015, .02, .1, .35, .015, .015, -.5],
            command_bounds=[[-.1, .1], [-.05, .05], [-.08, .08], [-.2, .2], [0., 1.], [0., .03], [-.04, .04], [0., 1.], [-1., 1.]],
            support_target=dict(channel=7, mapping="f_star=(1-a7)/2", slew_limit_per_s=.5),
            sole_impedance=dict(authority="actuated_motors_only"), stance_feedback_channel=9, stance_feedback_threshold=.5)
        contracts = dict(observation=dict(size=636, id="contact_task_observation_v1", layout=layout),
            action=dict(size=26, active_actions=10, environment_size=10, inactive_carrier="exact_zero", interface="task_space_target"),
            environment=dict(controller=controller, physics_timestep_s=.002, inner_period_s=.02, policy_period_s=.2))
        self.manifest = dict(schema="boulder_gpu_learner_v1", contracts=contracts,
            config=dict(mode="scratch", actor_mean_bound=2., active_actions=10), state_sha256=parity._sha(self.checkpoint / "state.npz"))
        write_json(self.checkpoint / "manifest.json", self.manifest)
        self.pins = {name: parity._sha(self.checkpoint / name) for name in ("manifest.json", "state.npz")}
        self.gear = np.arange(10., 35.)
        xml = '<mujoco><worldbody><body><freejoint name="root"/>'
        xml += "".join(f'<joint name="hinge_{i}" type="hinge"/>' for i in range(25))
        xml += '</body></worldbody><actuator>'
        xml += "".join(f'<motor joint="hinge_{i}" gear="{gear}" ctrlrange="-1 1" ctrllimited="true"/>' for i, gear in enumerate(self.gear))
        xml += '</actuator></mujoco>'
        starts = []
        for i in range(3):
            qpos = np.r_[i * .02, 0., 1., 1., 0., 0., 0., np.linspace(-.5, .5, 25) + i * .01]
            starts.append(dict(id=f"cold-{i}", qpos=qpos.tolist(), stance_feedforward=(np.arange(25.) * .1 + 1. + i).tolist()))
        self.bank = dict(starts=starts, fixture_metadata=dict(mjcf_xml=xml))
        self.bank_path = self.root / "bank.json"
        write_json(self.bank_path, self.bank)
        self.native_dir = self.root / "native"
        self.native_dir.mkdir()
        (self.native_dir / "model.xml").write_text(xml, encoding="utf-8")
        self.path = self.native_dir / "qualification.json"
        source = dict(path=str(self.checkpoint), manifest_sha256=self.pins["manifest.json"], state_sha256=self.pins["state.npz"])
        actual_controller = deepcopy(controller)
        actual_controller["effective_rate_rad_s"] = actual_controller.pop("effective_hinge_authority_rad_s")
        actual_controller["rate_limit_rad_s"] = actual_controller.pop("integrator_rate_limit_rad_s")
        self.native = dict(status="PHYSICAL_FAILURE", physical_valid=False, task_success=False,
            stop_reason="synthetic retained task failure, not an operational error", native_intervals=1351, task_intervals=101,
            candidate=0, start_id=starts[0]["id"], cold_qpos=starts[0]["qpos"],
            task=dict(id="synthetic-release", operation="release", moving_limb="LEFT_HAND"),
            policy_info=dict(contracts=deepcopy(contracts), config=deepcopy(self.manifest["config"]), source_checkpoint=source,
                bank_source=dict(path=str(self.bank_path), sha256=parity._sha(self.bank_path)), policy_sampling_std_scale=1.),
            policy_source=source, policy_sampling=sampling, policy_inference_calls=2, policy_period_s=.2,
            raw_metrics_period_s=.002, stats_adaptation=False, optimizer_updates=0, policy_preparation_inference_calls=0,
            distribution_diagnostic_calls=0, controller=actual_controller, model_sha256=parity._sha(self.native_dir / "model.xml"))
        self.rows, records = [], []
        for inference, interval in enumerate((1250, 1350), 1):
            commands = np.array([.0123456789, -.01, .02, 0., 0., 0., 0., .9, 0.])
            if inference == 1:
                commands[:] = 0.
                commands[7] = 1.
            previous_ff = np.arange(25.) * .2 + 8.
            correction = np.full(25, .75) if inference > 1 else np.zeros(25)
            previous = dict(interval_index=interval - 1, stage="task" if inference > 1 else "source_preparation",
                integrated=True, native_start_s=(interval - 1) * .002, native_end_s=interval * .002,
                motor_feedforward_Nm=previous_ff.tolist(), sole_impedance_torque_Nm=correction.tolist(),
                commands=commands.tolist(), ctrl=np.full(25, .05).tolist(),
                motor_applied_torque_Nm=(self.gear * .05).tolist(), eq_active=[1, 1, 0, 0, 0, 0, 0, 0])
            obs = np.zeros(636, np.float32)
            for block, value in dict(qpos=np.asarray(starts[0]["qpos"]) + .0001, qvel=np.full(31, .001),
                    reference=np.asarray(starts[0]["qpos"])[7:], rate=np.zeros(25), cold_reference=np.asarray(starts[0]["qpos"])[7:],
                    commands=commands, torque=np.full(25, .05),
                    feedforward=(np.asarray(starts[0]["stance_feedforward"]) if inference == 1 else previous_ff - correction) / self.gear).items():
                obs[slice(*layout[block])] = value
            mean, log_std, action = reference(obs[None])
            if sampling != "mean":
                action[0, :10] = np.linspace(-.8, .8, 10)
            record = dict(interval_index=interval, task_interval_index=interval - 1250, inference_index=inference,
                decision_index=inference - 1, label="actual_current_physical_PRE_observation636", observation=obs.tolist(),
                distribution_input="same_actual_PRE_observation_as_action", bounded_latent_mean=mean[0].tolist(),
                clipped_log_std=log_std[0].tolist(), carrier_action=action[0].tolist(), action_valid=True,
                learned_log_std=np.linspace(-8., 1., 26, dtype=np.float32).tolist(), policy_sampling_std_scale=1.)
            raw = action[0, :10].astype(np.float64)
            expected_commands = np.clip(commands + .002 * np.r_[controller["task_space_rates"], 0.] * raw[:9],
                np.array(controller["command_bounds"])[:, 0], np.array(controller["command_bounds"])[:, 1])
            expected_commands[7] = np.clip(commands[7] + np.clip((1. - raw[7]) / 2. - commands[7], -.001, .001), 0., 1.)
            expected_commands[8] = raw[8]
            requested = np.linspace(-50., 50., 25)
            ctrl = np.clip(requested, -self.gear, self.gear) / self.gear
            current = dict(interval_index=interval, task_interval_index=interval - 1250, stage="task", integrated=True,
                native_start_s=interval * .002, native_end_s=(interval + 1) * .002,
                policy_inference=record, pre_qpos=obs[slice(*layout["qpos"])].astype(np.float64).tolist(),
                pre_qvel=obs[slice(*layout["qvel"])].astype(np.float64).tolist(), action=raw.tolist(), commands=expected_commands.tolist(),
                motor_feedforward_Nm=previous_ff.tolist(), sole_impedance_torque_Nm=correction.tolist(),
                requested_torque_Nm=requested.tolist(), ctrl=ctrl.tolist(), motor_applied_torque_Nm=(ctrl * self.gear).tolist(),
                motor_limits_Nm=self.gear.tolist(), eq_active=[1, 1, 0, 0, 0, 0, 0, 0])
            # Reference/rate are intentionally absent in a compact predecessor.
            self.rows.extend((previous, current))
            records.append(record)
        self.native["policy_observations"] = records
        self.config = dict(checkpoint=str(self.checkpoint), checkpoint_pins=self.pins, native_results=[str(self.path)])
        self.save()

    def save(self):
        write_json(self.path, self.native)
        with (self.native_dir / "native-samples.jsonl").open("w", encoding="utf-8") as stream:
            for row in self.rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")

    def trace(self):
        directory = self.root / "GPU-trace"
        directory.mkdir()
        path = directory / "release-traces.npz"
        observations, rows = [], []
        for world, candidate in enumerate((2, 0, 1, 0, 1, 2)):
            obs = np.array(self.native["policy_observations"][0]["observation"], np.float32)
            obs[slice(*self.layout["cold_reference"])] = self.bank["starts"][candidate]["qpos"][7:]
            obs[self.layout["qpos"][0]] += .03 + world * .01
            observations.append(obs)
            rows.append(dict(world=world, start_index=candidate, start_id=self.bank["starts"][candidate]["id"], task=self.native["task"]))
        observations = np.asarray(observations)[None]
        np.savez(path, obs=observations, qpos=observations[:, :, slice(*self.layout["qpos"])],
            qvel=observations[:, :, slice(*self.layout["qvel"])], ctrl=np.zeros((1, 6, 25)),
            eq_active=np.zeros((1, 6, 8), bool), time_s=np.array([0.]))
        write_json(directory / "release.json", dict(checkpoint=dict(path=str(self.checkpoint), state_sha256=self.pins["state.npz"]), rows=rows))
        write_json(directory / "environment.json", dict(bank_sha256=parity._sha(self.bank_path), contracts=self.manifest["contracts"]))
        self.config["gpu_release_trace"] = str(path)
        return path


class PolicyParityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "output"
        self.output.mkdir()
        self.f = Fixture(self.root)
        self.loader = self.enterContext(patch.object(parity, "_load_gpu_reference", return_value=(reference, dict(backend="mock_GPU", random_draws=0))))
        original = builtins.__import__

        def fenced(name, *args, **kwargs):
            if name.split(".")[0] in ("jax", "jaxlib", "optax", "mujoco", "warp", "torch", "boulder_v1"):
                raise AssertionError("No actual GPU/Native imports in mock tests: " + name)
            return original(name, *args, **kwargs)

        self.enterContext(patch.object(builtins, "__import__", side_effect=fenced))

    def execute(self):
        self.f.save()
        result = parity.run(self.f.config, self.output)
        self.assertEqual(result, json.loads((self.output / "result.json").read_text()))
        return result

    def test_failed_physical_task_still_passes_operational_distribution_and_record_parity(self):
        result = self.execute()
        self.assertTrue(result["operational_pass"], result)
        self.assertTrue(result["distribution_pass"])
        native = result["native_results"][0]
        self.assertFalse(native["physical_outcome"]["task_success"])
        self.assertEqual(native["physical_outcome"]["status"], "PHYSICAL_FAILURE")
        self.assertEqual(native["distribution"]["compared_observations"], 2)
        self.assertEqual(native["record_audit"]["nonzero_corrections_checked"], 1)
        self.assertFalse(native["record_audit"]["motor_correction_leak_detected"])
        self.assertEqual(native["record_audit"]["coverage"], "partial")
        self.assertEqual(result["native_integrations"], 0)
        self.assertFalse(result["physical_conformance"])
        self.assertEqual(native["distribution"]["comparisons"]["bounded_latent_mean"]["max_absolute_error"], 0.)

    def test_gaussian_draws_are_not_compared_even_when_unrelated_to_mean_actions(self):
        self.f.native["policy_sampling"] = "gaussian"
        for record in self.f.native["policy_observations"]:
            record["carrier_action"][:10] = np.linspace(.9, -.9, 10).tolist()
        self.f.config["audit_records"] = False
        result = self.execute()
        self.assertTrue(result["operational_pass"], result)
        distribution = result["native_results"][0]["distribution"]
        self.assertNotIn("recorded_mean_action", distribution["comparisons"])
        self.assertIn("squashed_mean_action", distribution["comparisons"])
        self.assertFalse(distribution["gaussian_draws_compared"])

    def test_mean_action_and_gaussian_parameter_failures_are_operational(self):
        for sampling, key in (("mean", "carrier_action"), ("gaussian", "bounded_latent_mean"),
                ("frozen_gaussian", "clipped_log_std")):
            with self.subTest(sampling=sampling, key=key):
                f = self.f
                saved = deepcopy(f.native)
                f.native["policy_sampling"] = sampling
                f.native["policy_observations"][0][key][0] += .01
                f.config["audit_records"] = False
                result = self.execute()
                self.assertFalse(result["operational_pass"])
                self.assertFalse(result["distribution_pass"])
                self.assertTrue(result["native_results"][0]["failures"])
                f.native = saved

    def test_inactive_gaussian_carrier_must_be_exact_zero(self):
        self.f.native["policy_sampling"] = "gaussian"
        self.f.native["policy_observations"][0]["carrier_action"][20] = 1e-12
        result = self.execute()
        self.assertFalse(result["distribution_pass"])
        self.assertFalse(result["native_results"][0]["distribution"]["records"][0]["action_abi_valid"])

    def test_missing_and_malformed_distribution_records_are_retained_not_zero_filled(self):
        for mutate in (lambda r: r.pop("bounded_latent_mean"), lambda r: r.update(observation=[0.] * 635),
                lambda r: r.update(distribution_input="synthetic_replay"), lambda r: r.update(learned_log_std=[0.]),
                lambda r: r.update(observation=[float("inf")] * 636)):
            saved = deepcopy(self.f.native)
            mutate(self.f.native["policy_observations"][0])
            # Nonfinite input is tested directly because strict JSON forbids it.
            result = parity.compare_policy_records(self.f.native["policy_observations"], reference, sampling="mean")
            self.assertFalse(result["passed"])
            self.assertEqual(result["compared_observations"], 1)
            self.assertTrue(result["failures"])
            self.f.native = saved
        self.f.native["policy_observations"] = []
        self.f.native["policy_inference_calls"] = 0
        self.assertFalse(self.execute()["distribution_pass"])

    def test_float32_math_tolerances_and_shape_strictness(self):
        self.assertTrue(parity.compare_arrays([0.], [1e-6])["passed"])
        self.assertFalse(parity.compare_arrays([0.], [3e-6])["passed"])
        self.assertTrue(parity.compare_arrays([1.00002], [1.])["passed"])
        self.assertFalse(parity.compare_arrays([1.00003], [1.])["passed"])
        self.assertFalse(parity.compare_arrays([[1.]], [1.])["passed"])
        self.assertFalse(parity.compare_arrays([np.nan], [np.nan])["passed"])

    def test_explicit_pins_and_native_source_pins_are_required_to_agree(self):
        self.f.config["checkpoint_pins"] = self.f.pins | {"state.npz": "0" * 64}
        result = self.execute()
        self.assertFalse(result["operational_pass"])
        self.loader.assert_not_called()
        self.f.config["checkpoint_pins"] = self.f.pins
        self.f.native["policy_source"]["manifest_sha256"] = "f" * 64
        result = self.execute()
        self.assertIsNone(result["native_results"][0]["distribution"])
        self.assertFalse(result["operational_pass"])

    def test_checkpoint_change_during_inference_is_reported(self):
        def change(obs):
            values = reference(obs)
            (self.f.checkpoint / "state.npz").write_bytes(b"changed dummy checkpoint")
            return values

        self.loader.return_value = (change, {})
        result = self.execute()
        self.assertTrue(result["distribution_pass"])
        self.assertFalse(result["operational_pass"])
        self.assertEqual(result["failures"][-1]["scope"], "checkpoint_recheck")

    def test_bad_result_does_not_hide_comparisons_for_other_results(self):
        self.f.config["native_results"].insert(0, str(self.root / "missing-qualification.json"))
        result = self.execute()
        self.assertEqual(len(result["native_results"]), 2)
        self.assertTrue(result["native_results"][0]["failures"])
        self.assertTrue(result["native_results"][1]["distribution"]["passed"])
        self.assertFalse(result["operational_pass"])

    def test_controller_scale_mismatch_fails_without_discarding_distribution(self):
        self.f.native["controller"]["action_scale"] = .5
        result = self.execute()
        self.assertTrue(result["distribution_pass"])
        self.assertFalse(result["operational_pass"])
        self.assertFalse(result["native_results"][0]["contracts"]["checks"]["controller.action_scale"])

    def test_allocator_only_feedforward_excludes_nonzero_sole_correction(self):
        second = self.execute()["native_results"][0]["record_audit"]["records"][1]
        self.assertTrue(second["comparisons"]["encoder.allocator_only_feedforward"]["passed"])
        self.assertFalse(second["matches_motor_including_correction"])
        self.assertEqual(second["previous_interval_index"], 1349)
        self.assertEqual(second["task_interval_index"], 100)
        self.assertEqual(second["previous_native_end_s"], 2.7)
        self.assertIn("exact_previous_row.reference", second["missing"])

    def test_old_motor_correction_leak_is_detected_even_with_matching_distribution(self):
        record = self.f.native["policy_observations"][1]
        obs = np.array(record["observation"], np.float32)
        obs[slice(*self.f.layout["feedforward"])] = np.asarray(self.f.rows[2]["motor_feedforward_Nm"]) / self.f.gear
        record["observation"] = obs.tolist()
        mean, std, action = reference(obs[None])
        record.update(bounded_latent_mean=mean[0].tolist(), clipped_log_std=std[0].tolist(), carrier_action=action[0].tolist())
        result = self.execute()
        self.assertTrue(result["distribution_pass"])
        self.assertFalse(result["operational_pass"])
        audit = result["native_results"][0]["record_audit"]
        self.assertTrue(audit["motor_correction_leak_detected"])

    def test_first_features_use_fixed_bank_not_last_preparation_motor_blend(self):
        first = self.execute()["native_results"][0]["record_audit"]["records"][0]
        self.assertEqual(first["feedforward_source"], "fixed_cold_bank_stance_feedforward_not_preparation_motor_blend")
        self.assertTrue(first["comparisons"]["encoder.allocator_only_feedforward"]["passed"])
        self.assertFalse(parity.compare_arrays(np.asarray(self.f.rows[0]["motor_feedforward_Nm"]) / self.f.gear,
            np.asarray(self.f.bank["starts"][0]["stance_feedforward"]) / self.f.gear)["passed"])

    def test_missing_exact_predecessor_does_not_use_nearest_rich_row(self):
        self.f.rows[2]["interval_index"] = 1340
        result = self.execute()
        self.assertTrue(result["operational_pass"], result)
        audit = result["native_results"][0]["record_audit"]
        self.assertEqual(audit["coverage"], "partial")
        self.assertEqual(audit["nonzero_corrections_checked"], 0)
        self.assertNotIn("encoder.allocator_only_feedforward", audit["records"][1]["comparisons"])
        self.assertIn("allocator_only_feedforward_source", audit["records"][1]["missing"])

    def test_missing_sole_torque_is_unknown_not_assumed_zero(self):
        self.f.rows[2].pop("sole_impedance_torque_Nm")
        result = self.execute()
        second = result["native_results"][0]["record_audit"]["records"][1]
        self.assertNotIn("encoder.allocator_only_feedforward", second["comparisons"])
        self.assertIn("allocator_only_feedforward_source", second["missing"])

    def test_sub_tolerance_corrections_do_not_claim_discriminating_leak_evidence(self):
        self.f.rows[2]["sole_impedance_torque_Nm"] = np.full(25, 1e-12).tolist()
        self.f.native["policy_observations"][1]["observation"][564:589] = (
            np.asarray(self.f.rows[2]["motor_feedforward_Nm"]) / self.f.gear).astype(np.float32).tolist()
        audit = self.execute()["native_results"][0]["record_audit"]
        self.assertEqual(audit["nonzero_corrections_checked"], 1)
        self.assertEqual(audit["distinguishable_corrections_checked"], 0)
        self.assertEqual(audit["correction_exclusion_evidence"], "below_tolerance")

    def test_missing_jsonl_is_unavailable_not_a_passing_audit(self):
        (self.f.native_dir / "native-samples.jsonl").unlink()
        result = parity.run(self.f.config, self.output)
        audit = result["native_results"][0]["record_audit"]
        self.assertIsNone(audit["passed"])
        self.assertEqual(audit["coverage"], "unavailable")
        self.assertTrue(audit["missing"])

    def test_truncated_jsonl_retains_completed_comparisons_and_reports_failure(self):
        with (self.f.native_dir / "native-samples.jsonl").open("a", encoding="utf-8") as stream:
            stream.write('{"interval_index":')
        result = parity.run(self.f.config, self.output)
        self.assertTrue(result["distribution_pass"])
        self.assertFalse(result["operational_pass"])
        audit = result["native_results"][0]["record_audit"]
        self.assertEqual(len(audit["records"]), 2)
        self.assertEqual(audit["failures"][0]["line_number"], 5)

    def test_recorded_motor_scale_and_encoder_failures_are_operational(self):
        self.f.rows[3]["ctrl"][0] += .01
        self.f.rows[3]["pre_qvel"][0] += .1
        result = self.execute()
        self.assertTrue(result["distribution_pass"])
        self.assertFalse(result["operational_pass"])
        checks = result["native_results"][0]["record_audit"]["records"][1]["comparisons"]
        self.assertFalse(checks["torque_clamp_to_ctrl"]["passed"])
        self.assertFalse(checks["encoder.qvel"]["passed"])

    def test_model_xml_fallback_and_missing_bank_preserve_uncertainty(self):
        self.f.bank_path.unlink()
        result = self.execute()
        self.assertTrue(result["operational_pass"], result)
        item = result["native_results"][0]
        self.assertEqual(item["motor_model"]["gear"], self.f.gear.tolist())
        self.assertTrue(item["uncertainties"])
        self.assertIn("allocator_only_feedforward_source", item["record_audit"]["records"][0]["missing"])
        self.assertTrue(item["record_audit"]["records"][1]["comparisons"]["encoder.allocator_only_feedforward"]["passed"])

    def test_xml_gear_is_explicit_not_inferred_from_torque_limits(self):
        xml = self.f.bank["fixture_metadata"]["mjcf_xml"]
        model = parity._motor_model(xml)
        np.testing.assert_array_equal(model["gear"], self.f.gear)
        for invalid in (xml.replace('gear="10.0"', 'gear="-10"'), xml.replace('type="hinge"', 'type="ball"', 1),
                xml.replace('<actuator>', '<default><motor gear="99"/></default><actuator>'),
                xml.replace('gear="10.0"', 'gear="10 1 0 0 0 0"')):
            with self.subTest(invalid=invalid[:50]), self.assertRaises(ValueError):
                parity._motor_model(invalid)

    def test_actual_candidate_world_indices_and_feature_drift_are_diagnostic_only(self):
        self.f.trace()
        self.f.config["feature_block_limits"] = dict(qpos=dict(atol=.001, rtol=0.))
        result = self.execute()
        self.assertTrue(result["operational_pass"], result)
        features = result["native_results"][0]["initial_features"]
        self.assertTrue(features["available"])
        self.assertFalse(features["physical_state_matched"])
        self.assertEqual([r["world"] for r in features["comparisons"]], [1, 3])
        for row in features["comparisons"]:
            self.assertEqual(row["candidate"], 0)
            self.assertEqual(row["native_interval_index"], 1250)
            self.assertTrue(row["matched_cold_source"])
            self.assertFalse(row["settled_state_matched"])
            self.assertEqual(row["blocks"]["feedforward"]["slice"], [564, 589])
            self.assertFalse(row["blocks"]["qpos"]["passed"])
            self.assertGreater(row["raw_physical_state"]["qpos"]["max_absolute_error"], .03)
            self.assertEqual(row["raw_physical_state"]["qpos"]["native_source"], "JSONL_actual_PRE_float64")
            self.assertEqual(row["raw_physical_state"]["ctrl"]["native_source"], "exact_previous_applied_interval_not_post_action_policy_row")
            self.assertFalse(row["raw_physical_state"]["eq_active"]["passed"])

    def test_no_candidate_world_match_is_invented_without_sidecars(self):
        path = self.f.trace()
        (path.parent / "release.json").unlink()
        result = self.execute()
        features = result["native_results"][0]["initial_features"]
        self.assertFalse(features["available"])
        self.assertEqual(features["comparisons"], [])
        self.assertTrue(features["uncertainties"])

    def test_bad_trace_checkpoint_binding_is_reported_after_distribution_comparison(self):
        path = self.f.trace()
        evaluation = parity._read(path.parent / "release.json")
        evaluation["checkpoint"]["state_sha256"] = "a" * 64
        write_json(path.parent / "release.json", evaluation)
        result = self.execute()
        self.assertTrue(result["distribution_pass"])
        self.assertFalse(result["operational_pass"])

    def test_cli_writes_failures_and_returns_nonzero_not_a_physical_task_assertion(self):
        path = self.root / "config.json"
        write_json(path, self.f.config)
        self.assertEqual(parity.main(["--config", str(path), "--output", str(self.output)]), 0)
        self.f.native["policy_observations"][0]["clipped_log_std"][0] += .02
        self.f.save()
        self.assertEqual(parity.main(["--config", str(path), "--output", str(self.output)]), 1)
        self.assertFalse(parity._read(self.output / "result.json")["operational_pass"])
        path.write_text("not JSON", encoding="utf-8")
        self.assertEqual(parity.main(["--config", str(path), "--output", str(self.output)]), 1)
        self.assertEqual(parity._read(self.output / "result.json")["failures"][0]["scope"], "config")


class LazyReferenceTests(unittest.TestCase):
    def test_guard_precedes_jax_import_and_no_cpu_fallback(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(builtins, "__import__", side_effect=AssertionError("No imports")):
            with self.assertRaisesRegex(RuntimeError, "Runner"):
                parity._load_gpu_reference(Path("missing"), {}, Path("/tmp/opencode"))
        fake_jax = ModuleType("jax")
        fake_jax.devices = lambda: [S(platform="cpu")]
        fake_jax.numpy = np
        with patch.dict(os.environ, TRACK_A_RUN_DIR="/tmp/opencode"), patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": np}):
            with self.assertRaisesRegex(RuntimeError, "Actual GPU required"):
                parity._load_gpu_reference(Path("missing"), {}, Path("/tmp/opencode"))

    def test_direct_restore_calls_normalize_and_actor_critic_with_frozen_arrays(self):
        fake_jax = ModuleType("jax")
        device = S(platform="gpu")
        fake_jax.devices = lambda: [device]
        fake_jax.numpy, fake_jax.jit = np, lambda function: function
        fake_jax.device_put = Mock(side_effect=lambda obs, target: np.asarray(obs))
        stats, params, manifest = object(), {"log_std": np.zeros(26, np.float32)}, {"contracts": {"mock": True}}
        learner = S(params=params, stats=stats, bc_attempts=0, bc_accepted=0, bc_samples=0)
        cfg = S(actor_mean_bound=2., active_actions=10)
        g = S(load_checkpoint=Mock(return_value=(learner, cfg, manifest)), normalize=Mock(side_effect=lambda saved, obs: obs),
            actor_critic=Mock(side_effect=lambda saved, obs, bound: (*reference(obs)[:2], np.zeros(len(obs)))))
        spec = S(name="_mock_parity_learning", loader=S(exec_module=Mock()))
        observations = np.zeros((2, 636), np.float32)
        with patch.dict(os.environ, TRACK_A_RUN_DIR="/tmp/opencode"), patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": np}), \
                patch.object(importlib.util, "spec_from_file_location", return_value=spec), \
                patch.object(importlib.util, "module_from_spec", return_value=g):
            predict, metadata = parity._load_gpu_reference(Path("synthetic"), manifest, Path("/tmp/opencode"))
            result = predict(observations)
        g.load_checkpoint.assert_called_once_with(Path("synthetic"), expected_contracts=manifest["contracts"])
        self.assertIs(g.normalize.call_args.args[0], stats)
        self.assertIs(g.actor_critic.call_args.args[0], params)
        self.assertEqual(g.actor_critic.call_args.args[2], 2.)
        fake_jax.device_put.assert_called_once()
        for actual, expected in zip(result, reference(observations)):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(metadata["backend"], "gpu")
        self.assertEqual(metadata["random_draws"], 0)

    def test_import_and_help_are_engine_free(self):
        source = """
import builtins, sys
from unittest.mock import patch
original = builtins.__import__
def fenced(name, *args, **kwargs):
    if name.split('.')[0] in {'jax', 'jaxlib', 'optax', 'mujoco', 'warp', 'torch', 'boulder_v1'}:
        raise AssertionError(name)
    return original(name, *args, **kwargs)
with patch.object(builtins, '__import__', side_effect=fenced):
    from scripts import local_policy_parity
    try:
        local_policy_parity.main(['--help'])
    except SystemExit as exc:
        assert exc.code == 0
"""
        result = subprocess.run([sys.executable, "-B", "-c", source], cwd=ROOT, text=True, capture_output=True,
            env=os.environ | dict(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1"), timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--config", result.stdout)


if __name__ == "__main__":
    unittest.main()
