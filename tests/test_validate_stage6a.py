"""Fast validator contracts; full native goal/challenge execution belongs to the CLI."""
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from boulder_v1.fatigue import HandFatigueState, advance_stamina
from boulder_v1.schema import Limb
from scripts import validate_stage6a as validator


def archived_trace():
    regions = [{"id": "hold", "grip_quality": 1.}]
    moves = []
    for index, limb in enumerate(("RIGHT_HAND", "LEFT_FOOT", "LEFT_HAND")):
        hands = {l.value: {"active": True, "region_id": "hold", "load": 85.,
                          "force_world": [0., 0., 85.], "capacity": 850.} for l in validator.HANDS}
        row = {"time_s": (index + 1) * .002, "steps": 1, "phase": "LOAD", "qpos": [1.], "ctrl": [0.],
               "hands": hands, "feet": {"LEFT_FOOT": {"normal_force": 500.}},
               "qfrc_applied": [0.], "external_force_world_N": [[0.]]}
        moves.append({"moving_limb": limb, "steps": 1, "dt_s": .002, "samples": [row],
                      "initial_state": {"time": index * .002}, "final_state": {"time": (index + 1) * .002}})
    return {"success": True, "fixture": "ascending_stage5.3", "steps": 3, "dt_s": .002, "moves": moves,
            "fixture_inputs": {"profile": {"name": "baseline", "grip_capacity": 850., "historical_extra": 1},
                               "scene": {"contact_regions": regions}}}


def native_summary(route, dt):
    return {"route": route, "dt_s": dt, "accepted": True, "goal_reached": True,
            "final_fatigue": {l.value: {"stamina": .998} for l in validator.HANDS},
            "final_contacts": {"LEFT_FOOT": route}, "foot_slip_peak_m_s": .002, "wall_time_s": 350.}


class TraceProjectionTests(unittest.TestCase):
    def test_historical_defaults_and_read_only_real_loads(self):
        saved = archived_trace()
        before = deepcopy(saved)
        result = validator.project_trace(saved)
        self.assertEqual(saved, before)
        self.assertFalse(result["fatigue_parameters_recorded"])
        self.assertEqual(result["projection_profile"]["grip_fatigue_rate"], .01)
        self.assertEqual(result["projection_profile"]["grip_recovery_rate"], .05)
        self.assertFalse(result["physical_acceptance"])
        self.assertFalse(result["source_settling_projected"])
        self.assertEqual(result["row_count"], 3)
        for hand in result["hand_traces"].values():
            self.assertAlmostEqual(hand[-1]["S"], 1. - 3 * .01 * .1 ** 2 * .002)
            self.assertEqual(hand[-1]["load_N"], 85.)
            self.assertEqual(hand[-1]["Cbase_N"], 850.)
            self.assertAlmostEqual(hand[-1]["Ceffective_N"], 850. * hand[-1]["S"])
        json.dumps(result, allow_nan=False)

    def test_counterfactual_dose_scales_without_manufacturing_native_forces(self):
        saved = archived_trace()
        normal = validator.project_trace(saved)
        hard = validator.project_trace(saved, quality=.5)
        weak = validator.project_trace(saved, grip_capacity=425.)
        fast = validator.project_trace(saved, fatigue_rate=.02)
        for key in normal["final_stamina"]:
            depletion = 1. - normal["final_stamina"][key]
            self.assertAlmostEqual(1. - hard["final_stamina"][key], 4. * depletion)
            self.assertEqual(hard["final_stamina"][key], weak["final_stamina"][key])
            self.assertAlmostEqual(1. - fast["final_stamina"][key], 2. * depletion)
            self.assertEqual(hard["hand_traces"][key][-1]["load_N"], 85.)
        self.assertFalse(hard["native_forces_recomputed"])

    def test_inactive_rows_recover_and_do_not_create_capacity_or_load(self):
        saved = archived_trace()
        hand = saved["moves"][1]["samples"][0]["hands"]["RIGHT_HAND"]
        hand.update(active=False, load=999., region_id=None, capacity=None)
        projected = validator.project_trace(saved)["hand_traces"]["RIGHT_HAND"]
        self.assertGreater(projected[1]["S"], projected[0]["S"])
        self.assertEqual(projected[1]["load_N"], 0.)
        self.assertIsNone(projected[1]["Cbase_N"])

    def test_attached_zero_load_is_not_recovery_and_zero_capacity_is_json_safe(self):
        saved = archived_trace()
        for hand in saved["moves"][1]["samples"][0]["hands"].values():
            hand.update(load=0., force_world=[0., 0., 0.])
        result = validator.project_trace(saved, fatigue_rate=1e9)
        for trace in result["hand_traces"].values():
            self.assertEqual(trace[0]["S"], 0.)
            self.assertEqual(trace[1]["S"], 0.)
            self.assertIsNone(trace[0]["Ueffective"])
        self.assertIsNotNone(result["first_predicted_capacity_exceedance"]["LEFT_HAND"])
        json.dumps(result, allow_nan=False)

    def test_rejects_missing_clock_force_and_capacity_evidence(self):
        mutations = (lambda s: s["moves"][0]["samples"].clear(),
                     lambda s: s["moves"][1]["samples"][0].update(time_s=.003),
                     lambda s: s["moves"][0]["samples"][0].update(qfrc_applied=[1.]),
                     lambda s: s["moves"][0]["samples"][0]["hands"]["LEFT_HAND"].update(load=40.),
                     lambda s: s["moves"][0]["samples"][0]["hands"]["LEFT_HAND"].update(capacity=900.))
        for mutate in mutations:
            saved = archived_trace()
            mutate(saved)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                validator.project_trace(saved)


class NativeEvidenceTests(unittest.TestCase):
    def test_completed_callback_is_chained_and_snapshots_walk_immutable_dataclasses(self):
        left, right = validator.HANDS
        states = {l: HandFatigueState(stamina=.9, step_count=1000) for l in validator.HANDS}
        manager = SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)),
            profile=SimpleNamespace(grip_fatigue_rate=.01, grip_recovery_rate=.05),
            fatigue_snapshot=lambda: MappingProxyType(dict(states)), is_attached=lambda l: l == left,
            _reaction=lambda l, d: (0., 0., 85.))
        data = SimpleNamespace(time=2.002, qpos=np.ones(2), qvel=np.zeros(2), ctrl=np.zeros(1),
            qfrc_applied=np.zeros(2), xfrc_applied=np.zeros((1, 6)), qfrc_actuator=np.zeros(6))
        manager.data = data
        calls = []

        def complete(before, *, applied_data):
            calls.append((before, applied_data))
            for limb in validator.HANDS:
                attached = limb == left
                load, base = (85., 850.) if attached else (0., None)
                stamina = advance_stamina(states[limb].stamina, attached=attached, load=load, base_capacity=base,
                                          fatigue_rate=.01, recovery_rate=.05, dt=.002)
                states[limb] = HandFatigueState(stamina, attached, "hold" if attached else None, base,
                    .1 if attached else 0., base * stamina if attached else None, load, 1001, data.time,
                    "applied_preintegration_solve" if attached else "detached_recovery", before, .002)

        manager.completed_native_step = complete
        sink = io.StringIO()
        observer = validator.observe_native(manager, sink)
        observer(2., applied_data=data)
        self.assertEqual(calls, [(2., data)])
        self.assertEqual(observer.count, 1)
        self.assertTrue(observer.valid)
        self.assertEqual(observer.recovery_intervals[right.value], 1)
        row = json.loads(sink.getvalue())
        self.assertEqual(row["hands"][left.value]["force_epoch"], "applied_preintegration_solve")
        self.assertEqual(row["hands"][left.value]["step_count"], 1001)

    def test_four_independent_goal_witnesses_required_and_never_train_ready(self):
        runs = [native_summary(route, dt) for route in validator.ROUTES for dt in (.002, .001)]
        bounded = [{"dt_s": dt, "accepted": True} for dt in (.002, .001)]
        report = validator.acceptance_report(runs, bounded, bounded, [], contracts=[{"accepted": True}])
        self.assertTrue(report["native_acceptance"])
        self.assertFalse(report["training_ready"])
        self.assertAlmostEqual(report["throughput"]["ten_thousand_episodes_single_worker_days"], 40.5092592593)
        self.assertEqual(report["throughput"]["by_timestep"]["2ms"]["measured_episodes"], 2)
        for selected in ([], runs[:1], runs[:2], runs + [runs[0]]):
            self.assertFalse(validator.acceptance_report(selected, bounded, bounded, [], contracts=[{"accepted": True}])["native_acceptance"])
        self.assertFalse(validator.acceptance_report(runs, bounded, bounded, [], contracts=[{"accepted": True}], stable=False)["native_acceptance"])
        self.assertFalse(validator.acceptance_report(runs, bounded, bounded, [{"error": "other gate failed"}],
                                                     contracts=[{"accepted": True}])["native_acceptance"])
        self.assertFalse(validator.acceptance_report(runs, bounded, bounded, [], contracts=[{"accepted": False}])["native_acceptance"])

    def test_timestep_comparison_checks_stamina_contacts_goal_and_slip(self):
        runs = [native_summary(route, dt) for route in validator.ROUTES for dt in (.002, .001)]
        self.assertTrue(all(c["accepted"] for c in validator.compare_routes(runs)))
        runs[0]["final_fatigue"]["LEFT_HAND"]["stamina"] -= .001
        self.assertFalse(validator.compare_routes(runs)[0]["accepted"])
        runs[0] = native_summary("left_step", .002)
        runs[0]["goal_reached"] = False
        self.assertFalse(validator.compare_routes(runs)[0]["accepted"])
        runs[0] = native_summary("left_step", .002)
        runs[0]["foot_slip_peak_m_s"] = .015
        runs[1]["foot_slip_peak_m_s"] = .015
        self.assertFalse(validator.compare_routes(runs)[0]["accepted"])

    def test_all_runs_offline_before_native_and_filtered_report_is_incomplete(self):
        order = []
        with tempfile.TemporaryDirectory(dir=validator.ROOT / "outputs", prefix="stage6a-test-") as tmp:
            output = Path(tmp)
            def traces(dt, archive, out):
                order.append("trace")
                return {"dt_s": dt}
            def route(name, dt, out):
                order.append("native")
                return native_summary(name, dt)
            with patch.object(validator, "run_traces", side_effect=traces), \
                    patch.object(validator, "run_route", side_effect=route), \
                    patch.object(validator, "run_contracts", return_value={"accepted": True}), \
                    patch.object(validator, "run_bounded", return_value={"dt_s": .002, "accepted": True}), \
                    patch.object(validator, "run_challenge", return_value={"dt_s": .002, "accepted": True}):
                self.assertEqual(validator.main(["--dt", ".002", "--route", "left_step", "--output", tmp]), 0)
            self.assertEqual(order, ["trace", "native"])
            report = json.loads((output / "report.json").read_text())
            self.assertFalse(report["native_complete"])
            self.assertFalse(report["native_acceptance"])
            self.assertFalse(report["training_ready"])
            progress = json.loads((output / "progress.json").read_text())
            self.assertTrue(progress["report_incomplete"])
            self.assertFalse(progress["native_acceptance"])

    def test_full_cli_requires_both_timesteps_and_traces_precede_every_native_case(self):
        order = []
        def traces(dt, archive, output):
            order.append("trace")
            return {"dt_s": dt}
        def route(name, dt, output):
            order.append("route")
            return native_summary(name, dt)
        def bounded(dt, output):
            return {"dt_s": dt, "accepted": True}
        with tempfile.TemporaryDirectory(dir=validator.ROOT / "outputs", prefix="stage6a-test-") as tmp:
            with patch.object(validator, "run_traces", side_effect=traces), \
                    patch.object(validator, "run_route", side_effect=route), \
                    patch.object(validator, "run_contracts", return_value={"accepted": True}), \
                    patch.object(validator, "run_bounded", side_effect=bounded), \
                    patch.object(validator, "run_challenge", side_effect=bounded):
                self.assertEqual(validator.main(["--output", tmp]), 0)
            self.assertEqual(order, ["trace", "trace", "route", "route", "route", "route"])
            report = json.loads((Path(tmp) / "report.json").read_text())
            self.assertTrue(report["native_complete"])
            self.assertTrue(report["native_acceptance"])
            self.assertFalse(report["training_ready"])

    def test_trace_failure_blocks_native_and_exit_is_failure(self):
        with tempfile.TemporaryDirectory(dir=validator.ROOT / "outputs", prefix="stage6a-test-") as tmp:
            with patch.object(validator, "run_traces", side_effect=ValueError("bad native archive")), \
                    patch.object(validator, "run_route") as route:
                self.assertEqual(validator.main(["--dt", ".002", "--output", tmp]), 1)
                route.assert_not_called()


if __name__ == "__main__":
    unittest.main()
