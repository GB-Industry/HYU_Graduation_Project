"""Reconstruct rejected controller inputs, never native state or a motion replay."""
from dataclasses import replace
from pathlib import Path
import unittest

import mujoco
import numpy as np

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries or mujoco.mj_step is not _entries["mj_step"][0]:
    raise RuntimeError("Install integration/rollout guards before application/test imports")
GUARDS = _entries["mj_step"][1]

from boulder_v1.contact_reference import ContactContinuationSpec, plan_contact_alignment
from boulder_v1.foot_planning import (FootPathSpec, _root_rotation,
    initialize_coordinated_foot_reference, sample_coordinated_foot_reference)
from boulder_v1.geometry_preflight import contact_pairs
from boulder_v1.schema import Limb
from scripts.functional_climbing_support import file_sha, read_json


class AlignmentNativeRejectionTests(unittest.TestCase):
    cases = {}

    def setUp(self):
        self.assertFalse(GUARDS.violations)

    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    @classmethod
    def case(cls, side):
        if side not in cls.cases:
            path = Path(__file__).resolve().parents[1] / (
                f"outputs/functional-macro1-alignment-native-v1/jobs/{side}-bench-1ms/functional-evidence.json")
            if not path.exists():
                raise unittest.SkipTest("Read-only spent alignment qualification evidence is not installed")
            record = read_json(path)
            model = mujoco.MjModel.from_xml_string(record["fixture_inputs"]["mjcf_xml"])
            raw = record["moves"][0]["underlying_result"]
            terminal = raw["terminal_observation"]
            accepted = terminal["path_tracking"]["reference_generation"]
            rejected = terminal["path_tracking"]["rejected_proposal"]
            incoming = raw["reference_continuation"]["plans"][0]["metadata"]
            initial = initialize_coordinated_foot_reference(model, record["literal_after_source"]["qpos"],
                incoming["initial_q_ref"], incoming["initial_qd_ref"],
                measured_time_s=record["literal_after_source"]["time_s"])
            contacts = {Limb(limb): hold for limb, hold in record["moves"][0]["incoming_reference"]["contact_intent"].items()}
            pairs = contact_pairs(model, contacts)
            spec = FootPathSpec(**record["job"]["foot_path"])
            plan = plan_contact_alignment(model, record["literal_after_source"]["qpos"],
                initial.q_ref, initial.qd_ref, dt=.001,
                spec=ContactContinuationSpec(**record["job"]["reference_continuation"]),
                foot_anchors=initial.foot_anchors, allowed_pairs=pairs, path_spec=spec,
                incoming_qdd_ref=incoming["initial_qdd_ref"])
            if not plan.feasible:
                raise AssertionError((plan.reason, plan.failure))
            # Only sampler inputs are reconstructed. Unrecorded physical/history
            # state is neither inferred nor installed in a simulation owner.
            index = accepted["reference_continuation"]["reference_index"]
            state = replace(initial, q_ref=tuple(terminal["q_ref"]), qd_ref=tuple(terminal["qd_ref"]),
                generation_root_qpos=tuple(accepted["generation_root_qpos"]),
                root_velocity_world=tuple(accepted["proposed_root_velocity_world"]), accepted_index=index,
                generation_root_input_time_s=accepted["generation_root_input_time_s"],
                reference_target_time_s=accepted["reference_target_time_s"],
                continuation_plan=plan, continuation_index=index)
            cls.cases[side] = path, record, model, initial, state, pairs, spec, plan, rejected
        return cls.cases[side]

    def test_both_actual_seventy_sixth_commands_reject_without_history_adoption(self):
        for side in ("LF", "RF"):
            with self.subTest(side=side):
                path, record, model, initial, state, pairs, spec, plan, rejected = self.case(side)
                digest = file_sha(path)
                terminal = record["moves"][0]["underlying_result"]["terminal_observation"]
                measured = np.asarray(terminal["qpos"]).copy()
                before = measured.tobytes()
                index = state.continuation_index + 1
                self.assertEqual((state.accepted_index, index, terminal["steps"]), (75, 76, 75))
                np.testing.assert_array_equal(state.generation_root_qpos,
                    rejected["metadata"]["last_accepted_generation_root_qpos"])
                sample = sample_coordinated_foot_reference(model, measured, state.q_ref, state.qd_ref,
                    Limb(record["job"]["moves"][0][0]), initial.foot_anchors[Limb(record["job"]["moves"][0][0])],
                    plan.qpos[index], dt=.001, spec=spec, state=state, allowed_pairs=pairs,
                    continuation_plan=plan, continuation_index=index, continuation_phase="SOURCE_ALIGNMENT",
                    measured_time_s=rejected["time_s"], reference_time_s=rejected["time_s"],
                    interval_clearance=True, geometry_details=False)
                self.assertFalse(sample.feasible)
                self.assertEqual(dict(sample.failure), rejected["failure"])
                self.assertEqual(sample.failure["stage"], "residual")
                self.assertIs(sample.governor_state, state)
                self.assertEqual((sample.q_ref, sample.qd_ref), ((), ()))
                for key in ("generation_root_qpos", "proposed_root_velocity_world"):
                    np.testing.assert_array_equal(sample.metadata[key], rejected["metadata"][key])
                for key in ("position_m", "position_limit_m", "rotation_rad", "rotation_limit_rad"):
                    self.assertAlmostEqual(sample.metadata["raw_root_reference_residuals"]["LEFT_FOOT"][key],
                        rejected["metadata"]["raw_root_reference_residuals"]["LEFT_FOOT"][key], places=14)
                self.assertEqual(measured.tobytes(), before)
                self.assertEqual(file_sha(path), digest)
                self.assertEqual(record["native_steps"], 2075)
                self.assertFalse(sample.metadata["native_execution"])

    def test_root_translation_and_rotation_combine_to_exhaust_the_task_budget(self):
        for side in ("LF", "RF"):
            with self.subTest(side=side):
                _, _, _, _, _, _, spec, _, rejected = self.case(side)
                metadata = rejected["metadata"]
                raw = np.asarray(metadata["raw_root_qpos"])
                generated = np.asarray(metadata["generation_root_qpos"])
                target = np.asarray(metadata["controller_targets"]["LEFT_FOOT"]["position"])
                relative_rotation = _root_rotation(raw) @ _root_rotation(generated).T
                translation = raw[:3] - generated[:3]
                rotation = (relative_rotation - np.eye(3)) @ (target - generated[:3])
                residual = metadata["raw_root_reference_residuals"]["LEFT_FOOT"]
                error = float(np.linalg.norm(translation + rotation))
                self.assertLess(metadata["ik"]["LEFT_FOOT"]["position_error_m"], 1e-10)
                self.assertAlmostEqual(error, residual["position_m"], delta=1e-10)
                self.assertAlmostEqual(np.linalg.norm(translation), metadata["governor_lag_m"], places=14)
                self.assertLess(np.linalg.norm(translation), residual["position_limit_m"])
                self.assertLess(np.linalg.norm(rotation), residual["position_limit_m"])
                self.assertGreater(error, residual["position_limit_m"] + 3e-6)
                self.assertLess(metadata["governor_lag_m"], spec.governor_lag_m)
                self.assertLess(metadata["governor_lag_rad"], spec.governor_lag_rad)
                self.assertLess(residual["rotation_rad"], residual["rotation_limit_rad"])
