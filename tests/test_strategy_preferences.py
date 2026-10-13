"""Fast declaration/accounting tests only; no live native rollout or acceptance.

Fixture construction is mocked so this bank is safe while the core owner edits.
The frozen native bank belongs to scripts/compare_strategies.py, not these tests.
"""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from boulder_v1 import rl_fixture
from boulder_v1.fatigue import HandFatigueState
from boulder_v1.schema import Affordance, BoulderScene, ClimberProfile, ContactRegion, Limb, SourceType
from scripts import compare_strategies as study


def witness(route, *, stamina=(.98, .97), reward=5.3, goal=True):
    return {"route": route, "profile": ClimberProfile("baseline").to_dict(),
            "task": asdict(rl_fixture.TaskConfig()), "dt_s": .002,
            "source_valid": True, "evidence_valid": True, "goal_reached": goal,
            "native_reward_total": reward,
            "final_fatigue": {l.value: {"stamina": s} for l, s in zip(study.HANDS, stamina)}}


class TaskDeclarationTests(unittest.TestCase):
    def test_config_is_immutable_and_quality_is_finite_bounded(self):
        task = rl_fixture.TaskConfig(.3, 1)
        self.assertEqual(asdict(task), {"left_quality": .3, "right_quality": 1.})
        with self.assertRaises(FrozenInstanceError):
            task.left_quality = .15
        for value in (0, -.1, 1.01, float("nan"), float("inf"), True, "0.3", None):
            for name in ("left_quality", "right_quality"):
                with self.subTest(value=value, name=name), self.assertRaises(ValueError):
                    rl_fixture.TaskConfig(**{name: value})

    def test_named_tasks_are_exact_mirrors_and_symmetric_stays_one(self):
        self.assertEqual(study.study_tasks()["symmetric"], rl_fixture.TaskConfig())
        self.assertEqual(rl_fixture.TASKS["left_grip_easy"], rl_fixture.TaskConfig(1., .3))
        self.assertEqual(rl_fixture.TASKS["right_grip_easy"], rl_fixture.TaskConfig(.3, 1.))
        for quality in (.15, .3, 1.):
            tasks = study.study_tasks(quality)
            self.assertEqual(tasks["left_grip_easy"].right_quality, quality)
            self.assertEqual(tasks["right_grip_easy"].left_quality, quality)
            self.assertEqual(tasks["symmetric"], rl_fixture.TaskConfig())
        with self.assertRaises(ValueError):
            study.study_tasks(.0)

    def test_fixture_changes_only_declared_source_and_target_qualities(self):
        regions = tuple(ContactRegion(name, SourceType.HOLD, xyz, (0., -1., 0.), .9,
                                      frozenset((Affordance.GRASP if "hand" in name or "reach" in name else Affordance.STEP,)))
                        for name, xyz in (("left_hand", (-.2, 0., 1.)), ("right_hand", (.2, 0., 1.)),
                                          ("left_reach_target", (-.2, 0., 1.1)), ("reach_target", (.2, 0., 1.1)),
                                          ("unreachable_target", (.8, 0., 2.)),
                                          ("left_foot", (-.1275, 0., .2)), ("right_foot", (.1275, 0., .2)),
                                          ("foot_target", (-.2325, 0., .282))))
        scene = BoulderScene("test", 1., (), regions,
                             {l: l.value.lower() for l in Limb})
        model = SimpleNamespace(geom=lambda name: SimpleNamespace(size=(.04,)))
        profile, seed = ClimberProfile("baseline"), np.array([1., 2.])
        built = []

        def build(declared_scene, declared_profile):
            built.append(declared_scene)
            self.assertIs(declared_profile, profile)
            return "<mujoco><option/></mujoco>"

        with patch.object(rl_fixture, "make_ascending_fixture", return_value=(model, None, scene, profile, seed, {})), \
                patch.object(rl_fixture, "build_mjcf", side_effect=build), \
                patch.object(rl_fixture.mujoco, "MjModel") as model_class, \
                patch.object(rl_fixture.mujoco, "MjData", return_value=object()):
            default = rl_fixture.make_rl_fixture(profile)
            symmetric = rl_fixture.make_rl_fixture(profile, task="symmetric")
            left = rl_fixture.make_rl_fixture(profile, task="left_grip_easy")
            right = rl_fixture.make_rl_fixture(profile, task=rl_fixture.TASKS["right_grip_easy"])
            self.assertEqual(model_class.from_xml_string.call_count, 4)
            xmls = [call.args[0] for call in model_class.from_xml_string.call_args_list]
            self.assertEqual(len(set(xmls)), 1)
        self.assertEqual(default[2], symmetric[2])
        self.assertEqual(default[5], symmetric[5])
        self.assertIs(default[4], seed)
        self.assertAlmostEqual(default[2].region("foot_target").position[0], -.2725)
        self.assertAlmostEqual(default[2].region("right_foot_target").position[0], .2725)
        self.assertAlmostEqual(default[2].region("right_foot_target").position[2], .282)
        for fixture, poor_ids in ((left, {"right_hand", "reach_target"}),
                                  (right, {"left_hand", "left_reach_target"})):
            declared = fixture[2]
            self.assertEqual(declared.start_configuration, default[2].start_configuration)
            self.assertEqual(declared.goal_regions, default[2].goal_regions)
            self.assertIs(fixture[4], seed)
            for original, changed in zip(default[2].contact_regions, declared.contact_regions):
                quality = .3 if original.id in poor_ids else 1.
                self.assertEqual(changed, replace(original, grip_quality=quality))
            self.assertEqual(fixture[5]["task"], asdict(rl_fixture.TASKS[
                "left_grip_easy" if fixture is left else "right_grip_easy"]))

    def test_invalid_task_is_rejected_before_any_fixture_construction(self):
        for task in ("unknown", {}, False):
            with self.subTest(task=task), patch.object(rl_fixture, "make_ascending_fixture") as make:
                with self.assertRaises((TypeError, ValueError)):
                    rl_fixture.make_rl_fixture(task=task)
                make.assert_not_called()

    def test_declared_profile_grid_has_no_lateral_bias_or_unrequested_mechanics(self):
        profiles = study.study_profiles(matrix=True)
        self.assertEqual(len(profiles), 36)
        self.assertEqual({p.grip_capacity for p in profiles.values()}, {425., 850.})
        self.assertEqual({p.grip_fatigue_rate for p in profiles.values()}, {.01, .05, .2})
        self.assertEqual({p.grip_recovery_rate for p in profiles.values()}, {.02, .1})
        base = ClimberProfile("baseline")
        for p in profiles.values():
            for key in ("mass_scale", "strength_scale", "rom_scale", "power_scale", "torso_length",
                        "shoulder_width", "hip_width"):
                self.assertEqual(getattr(p, key), getattr(base, key))
            scales = [getattr(p, key) / getattr(base, key) for key in
                      ("upper_arm_length", "forearm_length", "thigh_length", "shin_length")]
            self.assertTrue(all(abs(value - scales[0]) < 1e-12 for value in scales))
            self.assertTrue(any(abs(scales[0] - value) < 1e-12 for value in (.95, 1., 1.05)))
        self.assertEqual(len(study.study_profiles()), 3)
        partial = study.study_profiles(grip=425.)
        self.assertEqual(len(partial), 1)
        self.assertEqual(next(iter(partial.values())).grip_fatigue_rate, .01)
        filtered = study.study_profiles(grip=425., fatigue_rate=.05, recovery_rate=.02, morphology="shorter")
        self.assertEqual(len(filtered), 1)


class PreferenceAccountingTests(unittest.TestCase):
    def test_scalar_profile_and_perfect_mirror_stay_equivalent(self):
        for profile in study.study_profiles(matrix=True).values():
            a, b = witness("A"), witness("B", stamina=(.97, .98), reward=5.3 + 1e-8)
            a["profile"] = b["profile"] = profile.to_dict()
            comparison = study.compare_pair(a, b)
            self.assertEqual(comparison["outcome"], "BOTH_GOAL_WITNESSES")
            self.assertTrue(comparison["mirror_swapped_stamina_equal"])
            self.assertIsNone(comparison["native_reward_preference"])
            self.assertIsNone(comparison["stamina_dominance"])
            self.assertFalse(comparison["meaningful_stamina_gap"])
        self.assertIn("remain A/B-equivalent", study.SYMMETRY_SCOPE)

    def test_stamina_dominance_does_not_invent_native_reward_preference(self):
        a, b = witness("A", stamina=(.99, .95)), witness("B", stamina=(.98, .90))
        a["task"] = b["task"] = asdict(rl_fixture.TaskConfig(.3, 1.))
        before = deepcopy((a, b))
        result = study.compare_pair(a, b)
        self.assertEqual(result["stamina_dominance"], "A")
        self.assertTrue(result["meaningful_stamina_gap"])
        self.assertAlmostEqual(result["minimum_stamina_delta_A_minus_B"], .05)
        self.assertIsNone(result["native_reward_preference"])
        self.assertEqual((a, b), before)

    def test_small_stamina_gap_is_reported_but_not_called_meaningful(self):
        result = study.compare_pair(witness("A", stamina=(.99, .951)), witness("B", stamina=(.99, .95)))
        self.assertEqual(result["stamina_dominance"], "A")
        self.assertFalse(result["meaningful_stamina_gap"])
        self.assertIsNone(result["native_reward_preference"])

    def test_stamina_tradeoff_is_not_arbitrarily_ranked(self):
        result = study.compare_pair(witness("A", stamina=(.96, .95)), witness("B", stamina=(.99, .94)))
        self.assertIsNone(result["stamina_dominance"])
        self.assertFalse(result["meaningful_stamina_gap"])

    def test_native_reward_and_goal_outcomes_are_separate(self):
        result = study.compare_pair(witness("A", reward=5.2), witness("B", reward=5.3))
        self.assertEqual(result["native_reward_preference"], "B")
        self.assertIsNone(result["goal_preference"])
        result = study.compare_pair(witness("A"), witness("B", reward=-3., goal=False))
        self.assertEqual(result["outcome"], "ONE_GOAL_WITNESS")
        self.assertEqual(result["goal_preference"], "A")
        result = study.compare_pair(witness("A", goal=False), witness("B", goal=False, reward=-3.))
        self.assertEqual(result["outcome"], "NO_GOAL_WITNESS")
        self.assertIsNone(result["native_reward_preference"])

    def test_source_failure_and_invalid_evidence_cannot_be_preferences(self):
        for field, outcome in (("source_valid", "SOURCE_INITIALIZATION_FAILURE"),
                               ("evidence_valid", "INVALID_EVIDENCE")):
            a, b = witness("A"), witness("B")
            b[field] = False
            result = study.compare_pair(a, b)
            self.assertEqual(result["outcome"], outcome)
            self.assertFalse(result["comparable"])
            self.assertIsNone(result["native_reward_preference"])
            self.assertIsNone(result["goal_preference"])

    def test_different_inputs_or_duplicate_routes_are_not_a_pair(self):
        for key, value in (("route", "A"), ("dt_s", .001), ("task", asdict(rl_fixture.TaskConfig(.3, 1.))),
                           ("profile", ClimberProfile("other").to_dict())):
            a, b = witness("A"), witness("B")
            b[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.compare_pair(a, b)


class StudyCLITests(unittest.TestCase):
    def test_plan_never_starts_native_and_is_not_acceptance(self):
        sink = io.StringIO()
        with patch.object(study, "run_strategy") as run, redirect_stdout(sink):
            self.assertEqual(study.main(["--plan"]), 0)
            run.assert_not_called()
        plan = json.loads(sink.getvalue())
        self.assertEqual(plan["requested_episodes"], 18)
        self.assertFalse(plan["training_ready"])
        self.assertIn("src/boulder_v1/rl_env.py", plan["source_hashes"])

    def test_native_requires_owner_freeze_before_any_episode(self):
        with patch.object(study, "run_strategy") as run, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                study.main([])
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()

    def test_mismatched_freeze_blocks_native(self):
        with patch.object(Path, "read_text", return_value='{"source_hashes": {}}'), \
                patch.object(study, "run_strategy") as run, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                study.main(["--freeze-manifest", "/tmp/opencode/freeze.json", "--output", "unused"])
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()

    def test_complete_mocked_bank_keeps_training_false_and_saves_negative_evidence(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temporary:
            root = Path(temporary)
            (root / "outputs").mkdir()
            manifest = root / "freeze.json"
            manifest.write_text(json.dumps({"source_hashes": {"frozen": "hash"}}))
            output = root / "outputs" / "stage6b0-strategies-test"

            def run(profile, task, route, dt):
                row = witness(route, goal=False)
                row.update(profile=profile.to_dict(), task=asdict(task), dt_s=dt,
                           status="BOUNDED_CANDIDATE_SET_EXHAUSTED", wall_time_s=1.)
                return row

            with patch.object(study, "ROOT", root), patch.object(study, "source_hashes", return_value={"frozen": "hash"}), \
                    patch.object(study, "run_strategy", side_effect=run), redirect_stdout(io.StringIO()):
                self.assertEqual(study.main(["--freeze-manifest", str(manifest), "--output", str(output),
                                            "--grip", "425", "--fatigue-rate", ".05", "--recovery-rate", ".02",
                                            "--morphology", "shorter", "--task", "symmetric"]), 0)
            report = json.loads((output / "report.json").read_text())
            self.assertTrue(report["native_study_complete"])
            self.assertFalse(report["training_ready"])
            self.assertFalse(report["two_native_choices_observed"])
            self.assertFalse(report["quality_side_preference_reversal_observed"])
            self.assertEqual(report["comparisons"][0]["outcome"], "NO_GOAL_WITNESS")
            self.assertEqual(report["native_reward_preferences_observed"], [])
            progress = json.loads((output / "progress.json").read_text())
            self.assertTrue(progress["report_incomplete"])
            self.assertFalse(progress["native_study_complete"])

    def test_mid_run_source_change_invalidates_evidence_and_stops_bank(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temporary:
            root = Path(temporary)
            (root / "outputs").mkdir()
            manifest = root / "freeze.json"
            frozen = {"frozen": "hash"}
            manifest.write_text(json.dumps({"source_hashes": frozen}))
            output = root / "outputs" / "stage6b0-strategies-test"
            hashes = Mock(side_effect=[frozen, frozen, {"frozen": "edited"}, {"frozen": "edited"}])

            def run(profile, task, route, dt):
                return witness(route) | {"profile": profile.to_dict(), "task": asdict(task), "dt_s": dt,
                                         "status": "SUCCESS", "wall_time_s": 1.}

            with patch.object(study, "ROOT", root), patch.object(study, "source_hashes", hashes), \
                    patch.object(study, "run_strategy", side_effect=run) as native, redirect_stdout(io.StringIO()):
                self.assertEqual(study.main(["--freeze-manifest", str(manifest), "--output", str(output)]), 1)
                self.assertEqual(native.call_count, 1)
            report = json.loads((output / "report.json").read_text())
            self.assertFalse(report["source_hashes_stable"])
            self.assertFalse(report["native_study_complete"])
            self.assertFalse(report["two_native_choices_observed"])
            self.assertFalse(report["runs"][0]["evidence_valid"])
            self.assertEqual(report["native_reward_preferences_observed"], [])


class MockedRunnerTests(unittest.TestCase):
    def test_aggregate_chains_completed_callback_once_and_preserves_native_return(self):
        profile = ClimberProfile("baseline")
        states = {l: HandFatigueState() for l in study.HANDS}
        complete_calls = []

        class Manager:
            def fatigue_snapshot(self):
                return dict(states)

            def contact_configuration(self):
                return {}

            def completed_native_step(self, before, *, applied_data):
                complete_calls.append(before)
                for limb in study.HANDS:
                    previous = states[limb]
                    stamina = previous.stamina - 1e-5
                    states[limb] = HandFatigueState(stamina=stamina, attached=True,
                        base_capacity=850., effective_capacity=850. * stamina,
                        load=85., step_count=previous.step_count + 1, time=applied_data.time,
                        interval_start_time=before, dt=.002, force_epoch="applied_preintegration_solve")

        class Env:
            def __init__(self):
                self.model = SimpleNamespace(neq=0)
                self.data = SimpleNamespace(time=0., qpos=np.zeros(1), warning=[],
                    qfrc_applied=np.zeros(1), xfrc_applied=np.zeros((1, 6)), qfrc_actuator=np.zeros(6))
                self.manager = Manager()
                self.reference = object()
                self.initial_static = {"success": True}
                self.fixture_inputs = {}
                self.observation_space = SimpleNamespace(contains=lambda observation: True)
                self.last_selection = None
                self.last_transfer = None
                self.actions = 0
                self.closed = False

            def tick(self):
                before = self.data.time
                self.data.time += .002
                self.manager.completed_native_step(before, applied_data=self.data)

            def reset(self, **kwargs):
                for _ in range(1000):
                    self.tick()
                return {"observation_valid": np.ones(1)}, {}

            def action_index(self, limb, target):
                return limb, target

            def action_masks(self):
                return {action: True for action in study.ROUTES["A"]}

            def step(self, action):
                initial = self.data.qpos.copy()
                self.tick()
                self.data.qpos[0] += 1.
                self.actions += 1
                self.reference = object()
                self.last_transfer = {"steps": 1, "initial_integration_state": initial,
                                      "final_integration_state": self.data.qpos.copy(),
                                      "final_reference": self.reference}
                info = {"status": "SUCCESS", "reason": "mocked", "transfer_success": True,
                        "physical_failure": False, "action_duration_s": .002,
                        "reward_terms": {"goal": 5. if self.actions == 3 else 0., "elapsed_time": -.0001},
                        "goal_reached": self.actions == 3}
                return {"observation_valid": np.ones(1)}, sum(info["reward_terms"].values()), self.actions == 3, False, info

            def close(self):
                self.closed = True

        env = Env()
        modules = {"boulder_v1.rl_env": SimpleNamespace(BoulderEnv=lambda *args, **kwargs: env),
                   "boulder_v1.grasp": SimpleNamespace(GraspManager=Manager),
                   "boulder_v1.static_state": SimpleNamespace(_integration_state=lambda model, data: data.qpos.copy())}
        with patch.dict(study.sys.modules, modules), patch.object(study, "_model_hash", return_value="fixed"):
            result = study.run_strategy(profile, rl_fixture.TaskConfig(), "A", .002)
        self.assertTrue(result["source_valid"])
        self.assertTrue(result["evidence_valid"])
        self.assertTrue(result["goal_reached"])
        self.assertEqual(len(complete_calls), 1003)
        self.assertTrue(env.closed)
        self.assertFalse(result["interval_ledger_recorded"])
        self.assertAlmostEqual(result["native_reward_total"], 4.9997)
        self.assertAlmostEqual(result["native_reward_terms"]["elapsed_time"], -.0003)
        for limb in study.HANDS:
            self.assertEqual(result["native_intervals_including_source"][limb.value], 1003)
            self.assertEqual(result["peak_applied_interval_hand"][limb.value]["load_N"], 85.)
            self.assertAlmostEqual(result["peak_applied_interval_hand"][limb.value]["effective_utilization"],
                                   85. / states[limb].effective_capacity)

    def test_source_failure_records_no_climb_or_success(self):
        env = SimpleNamespace(model=SimpleNamespace(neq=0), data=SimpleNamespace(time=0., warning=[]),
                              manager=None, fixture_inputs={}, close=lambda: None)
        env.reset = Mock(side_effect=RuntimeError("Native source initialization failed: capacity"))
        modules = {"boulder_v1.rl_env": SimpleNamespace(BoulderEnv=lambda *args, **kwargs: env),
                   "boulder_v1.grasp": SimpleNamespace(GraspManager=SimpleNamespace(completed_native_step=lambda: None)),
                   "boulder_v1.static_state": SimpleNamespace(_integration_state=lambda *args: None)}
        with patch.dict(study.sys.modules, modules), patch.object(study, "_model_hash", return_value="fixed"):
            result = study.run_strategy(ClimberProfile("baseline"), rl_fixture.TaskConfig(.15, 1.), "B", .002)
        self.assertEqual(result["status"], "SOURCE_INITIALIZATION_FAILURE")
        self.assertFalse(result["source_valid"])
        self.assertFalse(result["evidence_valid"])
        self.assertFalse(result["goal_reached"])
        self.assertEqual(result["actions"], [])
        self.assertEqual(result["native_reward_total"], 0.)


if __name__ == "__main__":
    unittest.main()
