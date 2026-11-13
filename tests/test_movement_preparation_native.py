"""All Native integration is a fake; no engine, GPU, training or real account."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import movement_preparation_native as n
from tests import test_stage2_native as fake
from tests import test_movement_preparation_policy as policy


class Budget(fake.Budget):
    def __init__(self, job):
        super().__init__()
        self.job = job
        self.actual = self.counts
        self.begins = self.ends = 0

    def check(self):
        pass

    def begin_native(self):
        assert self.inside and self.counts["episodes"] == 1
        self.begins += 1

    def end_native(self):
        assert self.inside
        self.ends += 1


class Backend(fake.PolicyBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.canonical_geometry = lambda region: S(foot_surface_frame=S(rotation=np.eye(3), normal=np.array([0., 0., 1.])))
        def jac(m, d, linear, angular, *rest):
            if linear is not None:
                linear[:] = 0.
            if angular is not None:
                angular[:] = 0.
        self.mujoco.mj_jac = jac

    def make_fixture(self, *args, **kwargs):
        assert self.budget.begins == 1 and self.budget.ends == 0
        return super().make_fixture(*args, **kwargs)

    def step(self, *args):
        assert self.budget.begins == 1 and self.budget.ends == 0
        super().step(*args)


class FixtureBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.enterContext(patch("builtins.__import__", side_effect=policy.old.no_engines))
        self.enterContext(patch.dict(sys.modules, {"boulder_v1": policy.old.pure_package()}))
        schema = policy.old.module("boulder_v1.schema", ROOT/"src/boulder_v1/schema.py")
        namespace = {key: getattr(schema, key) for key in
            ("BoulderScene", "WallSurface", "ContactRegion", "SourceType", "Affordance", "Limb")}
        tree = ast.parse((ROOT/"src/boulder_v1/weight_shift_layout.py").read_text())
        constructor = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_scene")
        exec(compile(ast.Module(body=[constructor], type_ignores=[]), "pure_factory_scene", "exec"), namespace)
        self.scene = namespace["_scene"]
        self.document = policy.old.scene_document() | dict(coordinate_system="world", goal_regions=[], metadata={})
        self.assertNotEqual(self.scene(self.document).to_dict(), self.document)

    def attempt(self, change, *, accepted):
        with tempfile.TemporaryDirectory(dir=self.temp) as directory:
            catalog = [policy.goal(), policy.goal("RF")]
            account = policy.Account(directory, self, interface="posture_rates", catalog=catalog, scene=self.document)
            c = dict(account.c, checkpoint_job=None, checkpoint=None, trace_job=None, native_control="zero")
            output, job = account.output("native", c)
            budget = Budget(job)
            construct_scene = self.scene
            class ReturnedMetadata(Backend):
                def make_fixture(self, bank, profile=None):
                    result = list(super().make_fixture(bank, profile=profile))
                    result[2] = construct_scene(bank["fixture_metadata"]["scene"])
                    metadata = result[-1]
                    metadata.update(scene=result[2].to_dict(), physical_validated=True, mjx_validated=True,
                        native_steps=123, reconstruction_note="fresh_factory_not_sealed_provenance")
                    change(result)
                    self.returned_metadata = metadata
                    return tuple(result)

                def initialize_static_reference(self, model, data, scene, profile, qpos, intent):
                    self.initializations += 1
                    self.capture_qpos = np.array(qpos, copy=True)
                    raise ValueError("fake capture boundary; no physics")
            backend = ReturnedMetadata(budget)
            before = deepcopy(account.bank)
            with patch.object(n, "_backend", return_value=backend):
                if accepted:
                    report = n.run(c, budget, output, account)
                    self.assertEqual(report["reason"], "Native cold-source admission: fake capture boundary; no physics")
                    self.assertEqual(report["integrated_intervals"], 0)
                    self.assertEqual(report["goal_binding"], account.spec)
                    np.testing.assert_array_equal(backend.capture_qpos, account.bank["starts"][0]["qpos"])
                    self.assertNotEqual(backend.returned_metadata, account.bank["fixture_metadata"])
                    self.assertEqual((output/"model.xml").read_text(), account.bank["fixture_metadata"]["mjcf_xml"])
                else:
                    with self.assertRaisesRegex(ValueError, "exact sealed source/model/profile"):
                        n.run(c, budget, output, account)
                    self.assertEqual(backend.initializations, 0)
            self.assertEqual(backend.steps, 0)
            self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=0))
            self.assertEqual((budget.begins, budget.ends), (1, 1))
            self.assertEqual(account.bank, before)

    def test_reconstructed_metadata_and_tuple_scene_encoding_are_accepted(self):
        self.attempt(lambda result: None, accepted=True)

    def test_changed_model_layout_profile_or_required_ids_are_rejected_before_capture(self):
        def xml_changed(result):
            result[-1]["mjcf_xml"] += " "
            result[-1]["model_xml_sha256"] = n.hashlib.sha256(result[-1]["mjcf_xml"].encode()).hexdigest()
        def actual_scene_changed(result):
            document = deepcopy(self.document)
            document["contact_regions"][0]["position"][0] += .001
            result[2] = self.scene(document)
            result[-1]["scene"] = result[2].to_dict()
        def actual_profile_changed(result):
            profile = deepcopy(result[-1]["profile"]) | dict(strength_scale=2.)
            result[-1]["profile"] = profile
            result[3] = S(to_dict=lambda: deepcopy(profile))
        cases = dict(xml=xml_changed, layout=actual_scene_changed, profile=actual_profile_changed,
            model_pin=lambda result: result[-1].update(model_xml_sha256="0"*64),
            missing_model_pin=lambda result: result[-1].pop("model_xml_sha256"),
            fixture=lambda result: result[-1].update(fixture="wrong_fixture"),
            base_fixture=lambda result: result[-1].update(base_fixture="wrong_base"),
            metadata_scene=lambda result: result[-1].update(scene={}),
            metadata_profile=lambda result: result[-1]["profile"].update(strength_scale=2.))
        for name, change in cases.items():
            with self.subTest(name=name):
                self.attempt(change, accepted=False)

    def test_native_only_source_pins_do_not_change_GPU_catalog_admission(self):
        account = policy.Account(self.temp, self, interface="posture_rates", catalog=[policy.goal(), policy.goal("RF")])
        worker = policy.w
        native_sources = {"scripts/movement_preparation_native.py", "scripts/movement_preparation_policy.py"}
        self.assertTrue(native_sources.isdisjoint(worker.CONTROL_SOURCES))
        original = n.portable._sha
        def changed(path):
            return "0"*64 if str(Path(path).relative_to(ROOT)) in native_sources else original(path)
        with patch.object(n.portable, "_sha", side_effect=changed):
            self.assertEqual(n.portable.implementation_sources()["scripts/movement_preparation_native.py"], "0"*64)
            goals, spec = worker._spec(account.c, account.bank)
            self.assertEqual(len(goals), 1)
            self.assertEqual(len(spec["movement_goal_sha256"]), 2)
            self.assertEqual(spec, account.spec)
            self.assertEqual(worker._admission(account.c, account.bank, account, spec), account.bank["goal_qualification"])


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.enterContext(patch("builtins.__import__", side_effect=lambda name, *a, **kw:
            policy.old.IMPORT(name, *a, **kw) if name == "jax" else policy.old.no_engines(name, *a, **kw)))

    def execute(self, *, source="zero", interface="motor_rates", objective="redistribution", foot="LF",
                backend_type=Backend, actor=None, observation=None, **options):
        account = policy.Account(self.temp, self, interface=interface, objective=objective, foot=foot)
        learned = source in ("closed_loop", "gpu_command_replay")
        if learned:
            account.export(self)
        c = dict(account.c, native_control=source)
        if not learned:
            c.update(checkpoint_job=None, checkpoint=None, trace_job=None)
        if source == "gpu_command_replay":
            self.replay_source(account)
            c["trace_job"] = "evaluation"
        output, job = account.output("native", c)
        budget = Budget(job)
        backend = backend_type(budget, **options)
        backend.target = c["target_foot"]
        states = []
        def observe(*args):
            self.assertIsNot(args[1], backend.data)
            self.assertEqual(args[1].time, backend.data.time)
            states.append(deepcopy(args[-1]))
            if observation is not None:
                return observation(*args)
            packet = np.zeros(718, np.float32)
            packet[83:115] = args[1].qpos
            packet[:4] = [args[-1][key] for key in ("ticks", "target_force_initial_N", "target_force_applied_N", "movement_phase")]
            return packet
        load = n.portable.load_np
        def infer(*args):
            original = load(*args)
            if actor is None:
                return original
            result = lambda obs: np.asarray(actor(obs), np.float32)
            result.metadata = original.metadata
            return result
        with patch.object(n, "_backend", return_value=backend), patch.object(n, "_measure", side_effect=backend.measure), \
                patch.object(n, "_allocation", side_effect=backend.allocate), \
                patch.object(n.portable, "native_observation", side_effect=observe), \
                patch.object(n.portable, "load_np", side_effect=infer):
            report = n.run(c, budget, output, account)
        self.assertEqual(budget.begins, budget.ends)
        self.assertFalse(budget.inside)
        return report, budget, backend, account, output, states

    def replay_source(self, account):
        config = dict(account.c, operation="evaluate", mode="gpu_eval")
        frozen = policy.w._legacy()._checkpoint(account.c, account)
        actions = np.zeros((501, 6, 26), np.float32)
        actions[1:, :, 0] = -.6
        actions[1:, :, 25] = .4
        directory = account.directory/"evaluation"
        directory.mkdir()
        with (directory/"traces.npz").open("xb") as stream:
            np.savez(stream, ppo_policy_actions=actions)
        rows = [dict(world=i, start_id=account.bank["starts"][0]["id"], target_foot=account.c["target_foot"],
            movement_goal_sha256=policy.w._goals().goal_id(account.goals[0]), start_state_sha256="3"*64) for i in range(6)]
        report = dict(complete=True, cooperative_headroom_stop=False, frozen_checkpoint=frozen, goal_binding=account.spec,
            contracts=account.contracts, stats_adaptation=False, optimizer_updates=0,
            arms=dict(ppo=dict(metrics=rows, status=dict(horizon_executed=True, cooperative_headroom_stop=False))))
        account.seal("evaluation", config, {"evaluation.json": report, "model.xml": account.bank["fixture_metadata"]["mjcf_xml"].encode()})
        account.jobs["evaluation"]["details"]["files"]["traces.npz"] = n.physical._sha(directory/"traces.npz")

    def test_zero_full_horizon_is_mechanically_valid_not_goal_success(self):
        report, budget, backend, _, output, _ = self.execute(unload=False)
        self.assertTrue(report["complete"])
        self.assertTrue(report["physical_valid"])
        self.assertFalse(report["task_success"])
        self.assertEqual(report["integrated_intervals"], 6250)
        self.assertEqual(report["task_intervals"], 5000)
        self.assertEqual(report["fatigue_steps"], 6250)
        self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=50))
        self.assertEqual((budget.begins, budget.ends), (1, 1))
        self.assertFalse(report["direction_gate"])
        self.assertFalse(report["closed_loop_policy_inference"])
        self.assertFalse(report["whole_episode_stability_gate"])
        self.assertEqual(backend.mapper_calls, [])
        self.assertEqual(report["controller"]["active_actions"], 26)
        self.assertEqual(report["controller"]["action_scale"], .25)
        self.assertFalse(report["controller"]["foot_pose_servo_enabled"])
        self.assertEqual(json.loads((output/"qualification.json").read_text()), report)
        self.assertAlmostEqual(sum(v["duration_s"] for v in report["phases"].values()), 10.)
        self.assertGreater(report["quality_totals"]["arm_absolute_integral_Nm_s"], 0.)
        self.assertIsNone(report["quality_totals"]["final_stable_quality"])

    def test_positive_motor_diagnostic_and_strict_unload_without_direction_gate(self):
        report, _, backend, _, output, _ = self.execute(source="positive", objective="unload", foot="RF", unload=True)
        self.assertTrue(report["task_success"])
        self.assertGreaterEqual(report["goal_ready_window_s"], .5)
        self.assertFalse(report["closed_loop_policy_inference"])
        self.assertFalse(report["physical_policy_qualification"])
        self.assertTrue(all(call[3] == 1 for call in backend.mapper_calls))
        with (output/"native-samples.jsonl").open() as stream:
            task = [json.loads(line) for line in stream if '"task_interval_index": null' not in line]
        self.assertTrue(all(row["command"][0] == 0. for row in task))
        self.assertTrue(all(row["foot_tracking_motor_Nm"] == [0.]*25 for row in task))
        self.assertEqual(report["criteria"]["gap_strictly_above_m"], .0002)

    def test_actual_closed_loop_718_observations_full_26_actions_and_committed_history(self):
        actor = lambda obs: np.r_[-.8, np.zeros(24), .4]
        report, budget, backend, account, output, states = self.execute(source="closed_loop", actor=actor,
            unload=False, release_at=1451)
        self.assertFalse(report["physical_valid"])
        self.assertTrue(report["closed_loop_policy_inference"])
        self.assertFalse(report["learned_action_replay"])
        self.assertEqual(report["inference_calls"], 3)
        self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=3))
        self.assertEqual([state["ticks"] for state in states], [0, 100, 200])
        self.assertEqual(states[0]["target_force_initial_N"], 0.)
        self.assertEqual(states[1]["target_force_initial_N"], 200.)
        self.assertAlmostEqual(states[1]["raw_action"][1], .4, places=6)
        self.assertEqual(states[1]["raw_action"][0], 0.)
        self.assertEqual(states[1]["previous_action"].shape, (26,))
        self.assertLess(states[1]["previous_action"][0], 0.)
        self.assertLess(states[1]["commands"][1], 1.)
        self.assertEqual(states[0]["allocation_last_tick"], -50)
        self.assertEqual(states[1]["allocation_last_tick"], 50)
        np.testing.assert_array_equal(states[0]["cached_high_Nm"], account.bank["starts"][0]["stance_feedforward"])
        self.assertEqual(backend.mapper_calls, [])
        np.testing.assert_allclose(backend.knots[0][0], -.2)
        self.assertEqual(backend.knots[0][-1], 0.)
        with np.load(output/"native-policy-decisions.npz", allow_pickle=False) as trace:
            self.assertEqual(trace["observations"].shape, (3, 718))
            np.testing.assert_allclose(trace["actor_actions"][0], actor(None))

    def test_posture_interface_redecodes_signed_world_commands_and_explicit_servo(self):
        actor = lambda obs: np.r_[-.0005, .0004, .0001, np.full(23, np.nan)]
        report, _, backend, _, output, states = self.execute(source="closed_loop", interface="posture_goals", actor=actor,
            unload=False, release_at=1351)
        self.assertTrue(report["closed_loop_policy_inference"])
        self.assertTrue(report["controller"]["foot_pose_servo_enabled"])
        self.assertTrue(backend.mapper_calls)
        with (output/"native-samples.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream if '"task_interval_index": null' not in line]
        self.assertLess(rows[0]["command"][0], 0.)
        np.testing.assert_allclose(rows[1]["raw_action"], 0., atol=1e-7)
        np.testing.assert_allclose(rows[0]["command"], rows[99]["command"], atol=1e-12)
        np.testing.assert_allclose(states[1]["raw_action"], 0., atol=1e-12)

    def test_zero_clearance_primitive_has_no_servo_torque_or_preparation_tracking(self):
        tracking = n._tracking
        intervals = []
        def observe(b, model, pre, scene, cold, target, clearance):
            self.assertTrue(b.budget.inside)
            self.assertGreaterEqual(b.steps, n.PREPARATION_INTERVALS)
            self.assertEqual(clearance, 0.)
            intervals.append(b.steps)
            torque = tracking(b, model, pre, scene, cold, target, clearance)
            np.testing.assert_array_equal(torque, 0.)
            return torque
        with patch.object(n, "_tracking", side_effect=observe):
            report, _, _, _, _, _ = self.execute(interface="posture_goals", unload=False, release_at=1251)
        self.assertEqual(intervals, [n.PREPARATION_INTERVALS])
        self.assertEqual(report["task_intervals"], 1)
        self.assertEqual(report["controller"]["foot_tracking"]["gate"], "positive_clearance_and_live_unload_only")

    def test_posture_rates_are_direct_signed_rates_for_both_feet_with_committed_counts(self):
        parent = self.temp
        actor = np.r_[-1.2, .4, 1.3, np.full(23, np.nan)]
        raw = np.clip(actor[:3], -1., 1.)
        for foot in ("LF", "RF"):
            with tempfile.TemporaryDirectory(dir=parent) as directory:
                self.temp = Path(directory)
                try:
                    report, _, backend, _, output, states = self.execute(source="closed_loop", interface="posture_rates", foot=foot,
                        actor=lambda obs: actor, unload=False, release_at=1351)
                finally:
                    self.temp = parent
                self.assertTrue(report["closed_loop_policy_inference"])
                self.assertEqual(report["controller"]["active_actions"], 3)
                self.assertTrue(report["controller"]["foot_pose_servo_enabled"])
                self.assertTrue(backend.mapper_calls)
                self.assertEqual(states[0]["target_contacts_applied"], 0)
                self.assertEqual(states[1]["target_contacts_applied"], 4)
                self.assertEqual(states[1]["target_contacts_endpoint"], 4)
                np.testing.assert_allclose(states[1]["raw_action"], raw)
                np.testing.assert_allclose(states[1]["commands"], [-.005, .96, .002], atol=1e-9)
                with (output/"native-samples.jsonl").open() as stream:
                    rows = [json.loads(line) for line in stream if '"task_interval_index": null' not in line]
                np.testing.assert_allclose(rows[0]["raw_action"], raw)
                self.assertLess(rows[1]["command"][0], rows[0]["command"][0])
                self.assertGreater(rows[1]["command"][2], rows[0]["command"][2])

    def test_full_motor_and_preparation_never_call_primitive_tracking(self):
        with patch.object(n, "_tracking", side_effect=AssertionError("Primitive tracking is not full-motor authority")):
            report, _, _, _, _, _ = self.execute(unload=False, release_at=1251)
        self.assertEqual(report["task_intervals"], 1)
        self.assertFalse(report["controller"]["foot_tracking"]["enabled"])

    def test_inference_bad_observation_is_scientific_failure_no_fallback(self):
        report, budget, backend, _, output, _ = self.execute(source="closed_loop", observation=lambda *a: np.zeros(671), unload=False)
        self.assertEqual(report["status"], "PHYSICAL_FAILURE")
        self.assertFalse(report["task_success"])
        self.assertFalse(report["closed_loop_policy_inference"])
        self.assertEqual(report["integrated_intervals"], 1250)
        self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=1))
        self.assertEqual(report["policy_decisions"], 1)
        self.assertFalse(report["policy_inference_error"]["positive_control_fallback"])
        self.assertEqual(backend.mapper_calls, [])
        with np.load(output/"native-policy-decisions.npz", allow_pickle=False) as trace:
            self.assertEqual(trace["observations"].shape, (0, 718))

    def test_nonfinite_active_actor_never_falls_back_or_claims_closed_loop(self):
        report, budget, _, _, _, _ = self.execute(source="closed_loop", actor=lambda obs: np.full(26, np.nan), unload=False)
        self.assertFalse(report["closed_loop_policy_inference"])
        self.assertFalse(report["task_success"])
        self.assertEqual(report["inference_calls"], 1)
        self.assertEqual(report["policy_decisions"], 1)
        self.assertEqual(report["integrated_intervals"], 1250)
        self.assertEqual(budget.counts["episodes"], 1)

    def test_goal_final_window_not_old_universal_point9_stability(self):
        class Motion(Backend):
            def step(self, model, data):
                super().step(model, data)
                data.qvel[0] = .03 if 1250 < self.steps < 5750 else 0.
        report, _, _, _, _, _ = self.execute(backend_type=Motion, unload=False, partial=True)
        self.assertTrue(report["task_success"])
        self.assertLess(report["stable_fraction"], .9)
        self.assertGreaterEqual(report["goal_ready_window_s"], .5)

    def test_initial_physical_admission_reject_is_scientific_and_episode_nonrefundable(self):
        class Rejected(Backend):
            def initialize_static_reference(self, *args):
                raise ValueError("measured cold source capture rejected")
        report, budget, backend, _, _, _ = self.execute(backend_type=Rejected, unload=False)
        self.assertEqual(report["status"], "PHYSICAL_FAILURE")
        self.assertEqual(report["integrated_intervals"], 0)
        self.assertEqual(budget.counts["episodes"], 1)
        self.assertEqual(backend.steps, 0)

    def test_unmeasured_failed_interval_is_not_dropped_or_given_zero_quality(self):
        report, _, _, _, _, _ = self.execute(unload=False, measurement_failure_at=1251)
        self.assertFalse(report["measurement_complete"])
        self.assertEqual(report["task_intervals"], 1)
        self.assertEqual(report["measured_task_intervals"], 0)
        self.assertFalse(report["physical_valid"])
        self.assertIsNone(report["quality_totals"]["total_work_J"])
        self.assertFalse(report["failed_interval"]["measurement_complete"])

    def test_gpu_command_replay_is_authenticated_and_never_labelled_closed_loop(self):
        report, _, backend, _, _, states = self.execute(source="gpu_command_replay", unload=False, release_at=1351)
        self.assertFalse(report["closed_loop_policy_inference"])
        self.assertTrue(report["learned_action_replay"])
        self.assertTrue(report["replay_proof"]["diagnostic_only"])
        self.assertFalse(report["replay_proof"]["native_initial_state_matched_to_GPU"])
        self.assertIn("NOT_Native_closed_loop", report["scope"])
        self.assertEqual(states, [])
        np.testing.assert_allclose(backend.knots[0][0], -.15, atol=1e-7)

    def test_unsealed_changed_or_cross_account_replay_is_rejected_without_backend(self):
        account = policy.Account(self.temp, self)
        self.replay_source(account)
        c = dict(account.c, trace_job="evaluation", native_control="gpu_command_replay")
        n._load_replay(c, account, account.bank, 0, account.goals[0])
        original = deepcopy(account.jobs["evaluation"])
        for change in ("running", "changed_file", "different_account", "wrong_checkpoint"):
            account.jobs["evaluation"] = deepcopy(original)
            producer = account.jobs["evaluation"]
            if change == "running":
                producer["state"] = "running"
            elif change == "changed_file":
                producer["details"]["files"]["traces.npz"] = "0"*64
            elif change == "different_account":
                producer["output"] = str(self.temp/"not-current-account"/"evaluation")
            else:
                producer["config"]["checkpoint"] = "another-checkpoint"
            with self.subTest(change=change), self.assertRaises(ValueError):
                n._load_replay(c, account, account.bank, 0, account.goals[0])

    def test_catalog_replay_selects_exact_batch_world_and_goal_not_execution_list(self):
        catalog = [policy.goal("LF" if i % 2 == 0 else "RF") | dict(id=f"catalog-{i}") for i in range(4)]
        account = policy.Account(self.temp, self, catalog=catalog)
        config = dict(account.c, operation="evaluate", mode="gpu_eval", movement_goals=catalog[:2]*3)
        rows = [dict(world=batch*6+world, batch=batch, batch_world=world,
            start_id=account.bank["starts"][0]["id"], target_foot="LEFT_FOOT" if world % 2 == 0 else "RIGHT_FOOT",
            movement_goal_sha256=policy.w._goals().goal_id(catalog[batch*2+world % 2]), start_state_sha256="3"*64)
            for batch in range(2) for world in range(6)]
        report = dict(complete=True, cooperative_headroom_stop=False,
            frozen_checkpoint=policy.w._legacy()._checkpoint(account.c, account), goal_binding=account.spec,
            contracts=account.contracts, stats_adaptation=False, optimizer_updates=0,
            arms=dict(ppo=dict(metrics=rows, status=dict(horizon_executed=True, cooperative_headroom_stop=False))))
        account.seal("evaluation", config, {"evaluation.json": report,
            "model.xml": account.bank["fixture_metadata"]["mjcf_xml"].encode()})
        path = self.temp/"evaluation/traces.npz"
        with path.open("xb") as stream:
            np.savez(stream, **{f"batch-{batch:02d}-ppo_policy_actions": np.full((501, 6, 26), .1+.5*batch, np.float32)
                for batch in range(2)})
        account.jobs["evaluation"]["details"]["files"]["traces.npz"] = n.physical._sha(path)
        c = dict(account.c, trace_job="evaluation", trace_world=7, movement_goals=[catalog[3]], target_foot="RIGHT_FOOT")
        replay = n._load_replay(c, account, account.bank, 0, catalog[3])
        self.assertEqual(replay.actions.shape, (500, 26))
        np.testing.assert_array_equal(replay.actions, np.full((500, 26), .6, np.float32))
        self.assertEqual(replay.proof["world"], 7)
        with self.assertRaisesRegex(ValueError, "identity"):
            n._load_replay(c | dict(movement_goals=[catalog[2]]), account, account.bank, 0, catalog[2])
        report["arms"]["ppo"]["metrics"][7]["batch_world"] = 2
        account.seal("evaluation", config, {"evaluation.json": report})
        with self.assertRaisesRegex(ValueError, "batch"):
            n._load_replay(c, account, account.bank, 0, catalog[3])

    def test_unsupported_or_unsealed_modes_fail_before_backend_and_episode(self):
        account = policy.Account(self.temp, self)
        for changes in (dict(perturb=True), dict(native_control="unknown"), dict(movement_goals=[policy.goal(), policy.goal()]*3),
                dict(phase="test"), dict(trace_job="not-an-export", checkpoint=None, checkpoint_job=None)):
            c = dict(account.c, **changes)
            if not c.get("trace_job") or c["trace_job"] == "export":
                c.update(trace_job=None, checkpoint_job=None, checkpoint=None)
            identity = "attempt"+str(len(account.jobs))
            output, job = account.output(identity, c)
            budget = Budget(job)
            with patch.object(n, "_backend", side_effect=AssertionError("No backend admission")), self.assertRaises((ValueError, NotImplementedError)):
                n.run(c, budget, output, account)
            self.assertEqual(budget.counts["episodes"], 0)

    def test_budget_stop_during_step_is_not_scientific_failure_and_fence_ends(self):
        class Stop(RuntimeError):
            pass
        class Stopped(Backend):
            def step(self, *args):
                raise Stop("immutable STOP")
        with self.assertRaisesRegex(Stop, "immutable STOP"):
            self.execute(backend_type=Stopped, unload=False)


class ReadinessTests(unittest.TestCase):
    def test_import_is_backend_free_without_mutating_frozen_native_module(self):
        original = n.physical._backend
        with patch("builtins.__import__", side_effect=policy.old.no_engines):
            fresh = policy.old.module("_movement_native_import_test", ROOT/"scripts/movement_preparation_native.py")
        self.assertIs(n.physical._backend, original)
        self.assertIs(fresh.physical, n.physical)

    def fixture(self, objective="redistribution", ratio=.3, window=.5):
        g = policy.goal(objective=objective, **(dict(desired_force_ratio=ratio) if objective == "redistribution" else {}), stable_window_s=window)
        state = dict(ticks=1, target_force_initial_N=100., ready_ticks=0, three_support_ready=False,
            preparation_ticks=0, redistribution_ticks=0, unload_ticks=0)
        foot = dict(source_normal_N=30., all_normal_N=30., resultant_N=30., gap_m=0., contacts=1,
            assembled_contacts=1, source_contacts=1, tangential_speed_max_m_s=0., sensor=S(slipping=False))
        sample = dict(support_valid=[True]*4, finite=True, unintended_contacts=[],
            feet=dict(LEFT_FOOT=foot, RIGHT_FOOT=deepcopy(foot)))
        return g, state, sample

    def update(self, g, state, applied, end=None, **flags):
        return n.update_readiness(g, state, applied, applied if end is None else end,
            **(dict(stable=True, geometry_applied=True, geometry_endpoint=True) | flags))

    def test_per_goal_ratio_both_epochs_and_first_sample_zero_duration(self):
        g, state, sample = self.fixture()
        for index in range(250):
            state.update(self.update(g, state, sample))
        self.assertFalse(state["goal_qualified"])
        self.assertAlmostEqual(state["preparation_window_s"], .498)
        state.update(self.update(g, state, sample))
        self.assertTrue(state["goal_qualified"])
        self.assertEqual(state["movement_phase"], 2)
        end = deepcopy(sample)
        end["feet"]["LEFT_FOOT"]["source_normal_N"] = 30.00001
        state.update(self.update(g, state, sample, end))
        self.assertFalse(state["goal_qualified"])
        self.assertEqual(state["preparation_ticks"], 0)
        self.assertGreater(state["redistribution_ticks"], 0)  # Frozen .5 plumbing is not the new .3 task.

    def test_unload_requires_strict_both_epoch_gap_count_and_force(self):
        g, state, sample = self.fixture("unload")
        sample["feet"]["LEFT_FOOT"].update(source_normal_N=0., all_normal_N=0., resultant_N=0., gap_m=.001,
            contacts=0, assembled_contacts=0, source_contacts=0)
        sample["support_valid"][2] = False
        self.assertTrue(self.update(g, state, sample)["released"])
        for key, value in (("contacts", 1), ("assembled_contacts", 1), ("gap_m", .0002),
                ("source_normal_N", 1.00001), ("all_normal_N", 1.00001), ("resultant_N", 1.00001)):
            end = deepcopy(sample)
            end["feet"]["LEFT_FOOT"][key] = value
            with self.subTest(key=key):
                self.assertFalse(self.update(g, state, sample, end)["released"])

    def test_missing_pre_measurement_is_rejected_not_zero_filled(self):
        _, _, sample = self.fixture()
        n._foot_evidence(sample)
        for key, value in (("source_normal_N", None), ("gap_m", np.nan), ("resultant_N", -1.), ("contacts", .5)):
            changed = deepcopy(sample)
            changed["feet"]["LEFT_FOOT"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                n._foot_evidence(changed)

    def test_geometry_support_stability_hard_gate_and_rest_all_four(self):
        g, state, sample = self.fixture()
        for flags in (dict(stable=False), dict(geometry_applied=False), dict(geometry_endpoint=False), dict(hard_valid=False)):
            self.assertFalse(self.update(g, state, sample, **flags)["goal_ready"])
        sample["support_valid"][3] = False
        self.assertFalse(self.update(g, state, sample)["goal_ready"])
        g, state, sample = self.fixture("rest")
        sample["support_valid"][2] = False
        self.assertFalse(self.update(g, state, sample)["goal_ready"])
        g, state, sample = self.fixture(window=.8)
        state["preparation_ticks"] = 250
        self.assertFalse(self.update(g, state, sample)["goal_qualified"])

    def test_explicit_pose_servo_is_internal_motor_only_and_both_shoe_orientation(self):
        budget = Budget({})
        backend = Backend(budget)
        model, pre = backend.model, backend.data
        theta = .1
        pre.geom_xmat[2] = np.array([[np.cos(theta), -np.sin(theta), 0.],
            [np.sin(theta), np.cos(theta), 0.], [0., 0., 1.]]).ravel()
        def jacobian(model, data, linear, angular, *args):
            if linear is not None:
                linear[:] = 0.
                linear[2, 6] = 1.
            if angular is not None:
                angular[:] = 0.
                angular[2, 7] = 1.
        backend.mujoco.mj_jac = jacobian
        cold = S(feet=np.array([pre.site(name.lower()+"_site").xpos for name in n.LIMBS[2:]]),
            shoes=np.tile(np.eye(3), (2, 1, 1)))
        before = deepcopy(pre)
        torque = n._tracking(backend, model, pre, backend.scene, cold, fake.Limb.LEFT_FOOT, .004)
        np.testing.assert_allclose(torque[:2], [14., -5.], atol=1e-12)
        np.testing.assert_array_equal(torque[2:], 0.)
        for key in ("qpos", "qvel", "qfrc_applied", "xfrc_applied", "qfrc_actuator"):
            np.testing.assert_array_equal(getattr(pre, key), getattr(before, key))
        np.testing.assert_array_equal(n._tracking(backend, model, pre, backend.scene, cold, fake.Limb.LEFT_FOOT, 0.), 0.)

    def test_positive_clearance_keeps_bounded_normal_tangent_and_both_foot_orientation_torques(self):
        backend = Backend(Budget({}))
        model, pre = backend.model, backend.data
        for foot, theta in enumerate((.1, -.1), 2):
            pre.geom_xmat[foot] = np.array([[np.cos(theta), -np.sin(theta), 0.],
                [np.sin(theta), np.cos(theta), 0.], [0., 0., 1.]]).ravel()
        def jacobian(model, data, linear, angular, point, body):
            self.assertIs(data, pre)
            if linear is not None:
                linear[:] = 0.
                linear[2, 6], linear[0, 8], linear[1, 10] = 1., 1., 1.
            if angular is not None:
                angular[:] = 0.
                angular[2, 7 if body == 4 else 9] = 1.
        backend.mujoco.mj_jac = jacobian
        cold = S(feet=np.array([pre.site(name.lower()+"_site").xpos for name in n.LIMBS[2:]]),
            shoes=np.tile(np.eye(3), (2, 1, 1)))
        cold.feet[0] += [.1, .1, .1]
        before = deepcopy(pre)
        np.testing.assert_array_equal(n._tracking(backend, model, pre, backend.scene, cold, fake.Limb.LEFT_FOOT, 0.), 0.)
        torque = n._tracking(backend, model, pre, backend.scene, cold, fake.Limb.LEFT_FOOT, .004)
        np.testing.assert_allclose(torque[:5], [80., -5., 20./np.sqrt(2.), 5., 20./np.sqrt(2.)], atol=1e-12)
        np.testing.assert_array_equal(torque[5:], 0.)
        cold.feet[0, 2] -= .2
        torque = n._tracking(backend, model, pre, backend.scene, cold, fake.Limb.LEFT_FOOT, .004)
        self.assertEqual(torque[0], -30.)
        for key in ("qpos", "qvel", "qfrc_applied", "xfrc_applied", "qfrc_actuator"):
            np.testing.assert_array_equal(getattr(pre, key), getattr(before, key))


class PositiveFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("builtins.__import__", side_effect=policy.old.no_engines))

    def fixture(self, interface="motor_rates", foot="LF", kind="preparation_region", objective="unload"):
        q0 = np.r_[.2, 0., 1., 1., 0., 0., 0., np.zeros(25)]
        goal = policy.goal(foot, objective)
        if objective == "redistribution":
            goal["desired_force_ratio"] = .3
        goal["preparation_region"]["center_m3"][0] = .16
        if kind == "next_contact":
            goal.pop("preparation_region")
            goal["next_contact"] = dict(limb="LH", position_m3=[.02, 0., 1.], normal3=[0., -1., 0.], half_size_m3=[.1]*3)
        arrays = policy.w._goals().goal_arrays([goal])
        origin = q0[0] if kind == "preparation_region" else q0[0]-.1275
        lateral = np.clip(float(arrays["target_positions_m"][0, 0])-origin, -.08, .08)
        cold = S(rotation=np.eye(3), hands=np.zeros((2, 3)), normals=np.zeros((2, 3)),
            feet=np.zeros((2, 3)), shoes=np.tile(np.eye(3), (2, 1, 1)))
        pre = S(qpos=q0.copy())
        pre.qpos[0] += lateral
        state = dict(reference=np.zeros(25), rate=np.full(25, .03), three_support_ready=True,
            commands=np.array([0., .8, .003]), target_force_applied_N=150., target_force_endpoint_N=150.,
            target_contacts_applied=4, target_contacts_endpoint=4, action_interface=interface)
        calls = []
        def mapper(q0, reference, lateral, clearance, target, *args, **kwargs):
            requests = np.zeros(np.shape(lateral)+(25,))
            requests[..., 0], requests[..., 1] = lateral, clearance
            calls.append((np.array(lateral), np.array(clearance), np.array(target)))
            return S(motor_requests=requests, valid=True)
        model = S(actuator_trnid=np.c_[np.arange(25), np.zeros(25, int)], jnt_range=np.tile([-3., 3.], (25, 1)))
        backend = S(weight_shift_requests=mapper)
        env = S(nworld=1, goal_arrays=arrays, _bank_qpos=q0[None], action_interface=interface, task_goal="unload",
            contracts=dict(abi=n.portable.ABI),
            weight_shift_hand_points=cold.hands[None], weight_shift_hand_normals=cold.normals[None],
            weight_shift_foot_points=cold.feet[None], weight_shift_foot_rotations=cold.shoes[None],
            ranges=model.jnt_range, motor_names=fake.NAMES, reference_tau_s=1.5, weight_shift_action_scale=.25)
        initial = S(stance=S(start_index=np.array([0])), moving=np.array([2+int(foot == "RF")]))
        device = S(jp=np, mapper=mapper, rotation=lambda q, xp: cold.rotation[None])
        return backend, model, pre, q0, state, cold, goal, env, initial, device, calls, lateral

    def check(self, fixture, *, expected_fraction, expected_clearance):
        backend, model, pre, q0, state, cold, goal, env, initial, device, calls, lateral = fixture
        before, metadata = deepcopy(state), deepcopy(policy.w.POSITIVE_CONTROLLER)
        actual = n.positive_action(backend, model, pre, q0, state, cold, goal, fake.NAMES)
        gpu_state = S(reference=state["reference"][None], rate=state["rate"][None], data=S(qpos=pre.qpos[None]),
            support_fraction=np.array([state["commands"][1]]), stance=S(metrics={
                **{key: np.array([state[key]]) for key in ("three_support_ready", "target_force_applied_N", "target_force_endpoint_N")},
                "clearance_command_m": np.array([state["commands"][2]])}))
        expected = policy.w._positive(device, env, initial)(gpu_state)[0]
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-14)
        if state["action_interface"] == "motor_rates":
            self.assertAlmostEqual(actual[25], np.clip((state["commands"][1]-expected_fraction)/.1, -.5, .5))
            self.assertAlmostEqual(calls[0][0], lateral)
            self.assertAlmostEqual(calls[0][1], expected_clearance)
        else:
            np.testing.assert_allclose(actual[:3], [lateral/.1, 1.-expected_fraction, expected_clearance/.01], atol=1e-14)
        np.testing.assert_array_equal(state["commands"], before["commands"])
        np.testing.assert_array_equal(state["reference"], before["reference"])
        self.assertEqual(policy.w.POSITIVE_CONTROLLER, metadata)

    def test_actual_shift_ready_reference_and_both_force_epochs_match_GPU(self):
        for interface in ("motor_rates", "posture_goals"):
            for foot in ("LF", "RF"):
                for kind in ("preparation_region", "next_contact"):
                    for case in ("ready", "root_unshifted", "root_nonfinite", "unready", "rate", "nonfinite_rate",
                            "applied_force", "endpoint_force", "applied_nonfinite", "endpoint_nonfinite"):
                        f = self.fixture(interface, foot, kind)
                        pre, state = f[2], f[4]
                        fraction, clearance = 0., .01
                        if case == "root_unshifted":
                            pre.qpos[0] = f[3][0]
                            fraction = .8
                        elif case == "root_nonfinite":
                            pre.qpos[0] = np.nan
                            fraction = .8
                        elif case == "unready":
                            state["three_support_ready"] = False
                            fraction, clearance = .8, .003
                        elif case in ("rate", "nonfinite_rate"):
                            state["rate"][7] = .030001 if case == "rate" else np.nan
                            fraction, clearance = .8, .003
                        elif case in ("applied_force", "applied_nonfinite"):
                            state["target_force_applied_N"] = 150.00001 if case == "applied_force" else np.nan
                            clearance = .003
                        elif case in ("endpoint_force", "endpoint_nonfinite"):
                            state["target_force_endpoint_N"] = 150.00001 if case == "endpoint_force" else np.inf
                            clearance = .003
                        with self.subTest(interface=interface, foot=foot, kind=kind, case=case):
                            self.check(f, expected_fraction=fraction, expected_clearance=clearance)

    def test_posture_rates_positive_matches_exact_legacy_and_worker_for_both_feet_and_rest(self):
        legacy = policy.w._legacy()
        for foot in ("LF", "RF"):
            for kind in ("preparation_region", "next_contact"):
                for objective in ("unload", "redistribution", "rest", "recovery"):
                    for case in ("ready", "unshifted", "unready", "rate", "nonfinite_rate", "applied_force", "endpoint_force",
                            "nonfinite_force", "absent_contacts", "missing_contacts", "fractional_contacts", "negative_contacts"):
                        f = self.fixture("posture_rates", foot, kind, objective)
                        backend, model, pre, q0, state, cold, goal, env, initial, device, calls, lateral = f
                        if case == "unshifted":
                            pre.qpos[0] = q0[0]
                        elif case == "unready":
                            state["three_support_ready"] = False
                        elif case in ("rate", "nonfinite_rate"):
                            state["rate"][7] = .030001 if case == "rate" else np.nan
                        elif case == "applied_force":
                            state["target_force_applied_N"] = 150.00001
                        elif case == "endpoint_force":
                            state["target_force_endpoint_N"] = 150.00001
                        elif case == "nonfinite_force":
                            state["target_force_applied_N"] = np.nan
                        elif case == "absent_contacts":
                            state["target_contacts_applied"] = state["target_contacts_endpoint"] = 0
                        elif case in ("missing_contacts", "fractional_contacts", "negative_contacts"):
                            state["target_contacts_endpoint"] = {"missing_contacts": None, "fractional_contacts": .5, "negative_contacts": -1}[case]
                        metrics = {key: np.array([state[key]]) for key in
                            ("three_support_ready", "target_force_applied_N", "target_force_endpoint_N")}
                        metrics.update(lateral_command_m=np.array([state["commands"][0]]), clearance_command_m=np.array([state["commands"][2]]),
                            target_contacts_applied=[state["target_contacts_applied"]], target_contacts_endpoint=[state["target_contacts_endpoint"]])
                        current = S(reference=state["reference"][None], rate=state["rate"][None], data=S(qpos=pre.qpos[None]),
                            support_fraction=np.array([state["commands"][1]]), stance=S(metrics=metrics, start_index=np.array([0])))
                        target = np.array([[lateral, float(env.goal_arrays["desired_force_ratios"][0]), .01 if objective == "unload" else 0.]])
                        with self.subTest(foot=foot, kind=kind, objective=objective, case=case):
                            actual = n.positive_action(backend, model, pre, q0, state, cold, goal, fake.NAMES)
                            expected = legacy._world_goal_policy(device, env, target)(current)[0]
                            np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-14)
                            np.testing.assert_allclose(actual, policy.w._positive(device, env, initial)(current)[0], rtol=0., atol=1e-14)
                            np.testing.assert_array_equal(actual[3:], 0.)
                            self.assertEqual(calls, [])
                            if objective in ("rest", "recovery"):
                                self.assertEqual(actual[1], -1.)
                                self.assertEqual(actual[2], -1.)
                            elif objective == "unload":
                                blocked = case in ("unshifted", "unready", "rate", "nonfinite_rate")
                                self.assertEqual(actual[1], 0. if blocked else 1.)
                                clear = case in ("ready", "unshifted", "absent_contacts")
                                self.assertEqual(actual[2], 1. if clear else 0.)


if __name__ == "__main__":
    unittest.main()
