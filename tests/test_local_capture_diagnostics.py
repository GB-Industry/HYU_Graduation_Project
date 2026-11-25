import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import local_capture_diagnostics as diag


class LocalCaptureDiagnosticsTests(unittest.TestCase):
    def test_conjunction_uses_strict_grip_and_penetration_and_tri_state(self):
        sample = dict(controller_distance_m=.001, site_distance_m=.001, relative_speed_m_s=.05,
            facing_cos=diag.FACING, signed_target_gap_m=.001, grip=.51, separated=True, attached=False)
        self.assertTrue(diag.capture_gates(sample)["conjunction"])
        self.assertIsNone(diag.capture_gates(dict(sample, signed_target_gap_m=None))["conjunction"])
        self.assertFalse(diag.capture_gates(dict(sample, grip=.5, signed_target_gap_m=None))["conjunction"])
        for overrides in (dict(signed_target_gap_m=-.001), dict(controller_distance_m=.001 + 1e-13),
                          dict(relative_speed_m_s=.05001), dict(facing_cos=.86), dict(attached=True)):
            self.assertFalse(diag.capture_gates(dict(sample, **overrides))["conjunction"])

    def test_native_compact_geometry_and_exact_attempt_are_not_conflated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            xml = (b'<mujoco><worldbody><body name="contact_left_hand" xyaxes="1 0 0 0 1 0">'
                   b'<site name="site_left_hand" xyaxes="1 0 0 0 0 1"/></body>'
                   b'<body name="contact_left_reach_target" xyaxes="1 0 0 0 1 0">'
                   b'<site name="site_left_reach_target" xyaxes="1 0 0 0 0 1"/></body></worldbody></mujoco>')
            task = dict(moving_limb="LEFT_HAND", target_hold="left_reach_target", source_contacts={"LEFT_HAND": "left_hand"})
            report = dict(task=task, horizon_s=20., candidate=0, start_id="start", policy_sampling_seed=9,
                status="HORIZON", physical_valid=True, task_success=False, policy_source={}, stop_reason="not met",
                policy_info={"bank_source": {"sha256": "bank"}}, native_intervals=1252,
                model_sha256=hashlib.sha256(xml).hexdigest())
            (path / "model.xml").write_bytes(xml)
            (path / "qualification.json").write_text(json.dumps(report))
            end = dict(target_distance_m=.0008, hand_active_counts=[0, 1], current_intent={"LEFT_HAND": "left_hand"},
                hands={"LEFT_HAND": {"geometry": {"gap_m": .07, "relative_speed_m_s": .003,
                       "orientation": .99, "signed_geom_distance_m": .07}}})
            compact = dict(stage="task", task_interval_index=0, interval_index=1250, native_end_s=2.502,
                commands=[0.] * 9, released=True, endpoint=end)
            pre = dict(controller_distance_m=.0008, gap_m=.0008, relative_speed_m_s=.003, orientation=.99,
                signed_geom_distance_m=.0001, grip=.7, separated=True, attached=False,
                attempted=True, accepted=False, rejection="capture reaction exceeds bounded hand capacity")
            rich = dict(compact, task_interval_index=1, interval_index=1251, native_start_s=2.502,
                native_end_s=2.504, capture_pre=pre)
            (path / "native-samples.jsonl").write_text("\n".join(map(json.dumps, (compact, rich))))
            out = diag.native_run(path)
            self.assertTrue(out["historical_endpoint_facing_transferable"])
            nearest = out["endpoint"]["closest_separated_detached"]
            self.assertEqual(nearest["relative_speed_m_s"], .003)
            self.assertEqual(nearest["site_distance_m"], .0008)
            self.assertIsNone(nearest["signed_target_gap_m"])  # Do not recycle the source gap.
            self.assertFalse(nearest["gates"]["conjunction"])
            self.assertTrue(out["actual_attempts"][0]["gates"]["conjunction"])
            self.assertFalse(out["actual_attempts"][0]["accepted"])

    def test_gpu_trims_frozen_rows_and_never_treats_terminal_zero_action_as_intent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            name = "frozen-gaussian-9"
            row = dict(world=0, start_index=0, start_id="start", task_success=False, physical_valid=True, failure=14)
            report = dict(rows=[row], horizon_s=20., profile={"seed": 9}, checkpoint={})
            (path / (name + ".json")).write_text(json.dumps(report))
            (path / "model.xml").write_text('<mujoco><equality><connect name="grasp_left_hand_target"/></equality></mujoco>')
            distance = np.array([[0.], [.0008], [.0007], [.000001]])
            actions = np.ones((4, 1, 26)) * .75
            np.savez(path / (name + "-traces.npz"), time_s=np.arange(4) * .02, done=[[0], [0], [1], [1]],
                eq_active=np.zeros((4, 1, 1), bool), metric_target_distance_m=distance,
                metric_applied_target_distance_m=distance + .0001, metric_source_separated=np.ones((4, 1), bool),
                action=actions, metric_raw_action=actions * .5)
            out = diag.gpu_batch(path, 9, dict(moving_limb="LEFT_HAND", target_hold="target"))["worlds"][0]["endpoint"]
            self.assertEqual(out["samples"], 2)
            self.assertEqual(out["closest"]["controller_distance_m"], .0007)
            self.assertIsNone(out["terminal"]["grip"])
            self.assertEqual(out["terminal"]["incoming_grip"], .375)
            self.assertEqual(out["within_1mm_gate_counts"]["conjunction"]["unknown_count"], 2)


if __name__ == "__main__":
    unittest.main()
