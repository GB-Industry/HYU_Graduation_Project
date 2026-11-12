"""Fake Native loops and pure Jacobians only; no engines, training or accounts."""
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import long_stage2_native as n, stage2_native as public


def support(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


old = support("_long_native_legacy_test_support", ROOT/"tests/test_stage2_native.py")
policy_tests = support("_long_native_policy_test_support", ROOT/"tests/test_long_stage2_policy.py")


def rotation(axis, angle):
    axis = np.asarray(axis, float)/np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3)+np.sin(angle)*skew+(1.-np.cos(angle))*(skew@skew)


def gains():
    kp, kd = {}, {}
    for name in old.NAMES:
        kind = name.removeprefix("left_").removeprefix("right_").split("_")[0]
        leg = kind in ("hip", "knee", "ankle")
        stiffness, damping = old.FakeBackend.IMPEDANCE_GAINS[kind]
        kp[name], kd[name] = stiffness*(3. if leg else 1.), damping*(3.**.5 if leg else 1.)
    return kp, kd


class Backend(old.PolicyBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.canonical_geometry = lambda r: S(foot_surface_frame=S(rotation=np.eye(3), normal=np.array([0., 0., 1.])))
        def jacobian(model, data, jacp, jacr, point, body):
            if jacp is not None:
                jacp.fill(0.)
            if jacr is not None:
                jacr.fill(0.)
        self.mujoco.mj_jac = jacobian

    def compute_pose_control(self, model, data, target, *, kp, kd, target_velocity, feedforward):
        expected_kp, expected_kd = gains()
        assert self.budget.inside and kp == expected_kp
        assert kd == expected_kd
        self.control_calls.append((self.steps, dict(kp), dict(kd)))
        torque = np.array([feedforward[name] for name in old.NAMES])
        data.ctrl[:] = torque/100.
        control = old.SimpleControl(torque)
        control.update(stiffness_Nm_rad=[kp[name] for name in old.NAMES], damping_Nms_rad=[kd[name] for name in old.NAMES])
        return control

    def step(self, model, data):
        super().step(model, data)
        if self.target == "RIGHT_FOOT":
            data.qpos[0] -= .00002


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.enterContext(patch("builtins.__import__", side_effect=policy_tests.old.no_engines))
        self.old_backend, self.old_loader, self.old_rates = public._backend, public._load_frozen_policy, public.positive_control_rates

    def execute(self, *, learned=False, goal="unload", foot="LEFT_FOOT", backend_type=Backend, observation=None, actor=None, bundle_sources=False, **options):
        account = policy_tests.Account(self.temp, self, goal)
        if learned:
            account.export(self)
        c = dict(account.c, operation="native", mode="native_qual", trace_job="export" if learned else None,
            checkpoint_job="train" if learned else None, checkpoint=account.checkpoint if learned else None,
            lateral_m=.03, support_fraction=0. if goal == "unload" else .4, clearance_m=.01 if goal == "unload" else 0., target_foot=foot)
        output = self.temp/"native"
        output.mkdir()
        if bundle_sources:
            with zipfile.ZipFile(output/"source.zip", "x") as archive:
                for name in ("scripts/long_stage2_native.py", "scripts/long_stage2_policy.py"):
                    archive.write(ROOT/name, name)
        budget = old.Budget()
        backend = backend_type(budget, **options)
        backend.target = foot
        self.states = []

        def observe(model, data, scene, profile, bank, pose, measurement, state):
            self.assertIsNot(data, backend.data)
            self.assertEqual(data.time, backend.data.time)
            self.states.append(deepcopy(state))
            if observation:
                return observation(model, data, scene, profile, bank, pose, measurement, state)
            packet = np.zeros(671, np.float32)
            packet[36:68] = data.qpos
            packet[:4] = [state["intervals"], state["target_force_initial_N"], state["target_force_applied_N"], state["ready_ticks"]]
            return packet

        with patch.object(n, "_backend", return_value=backend), patch.object(n, "_measure", side_effect=backend.measure), \
                patch.object(n, "_allocation", side_effect=backend.allocate), \
                patch.object(n.portable, "native_observation", side_effect=observe):
            if learned:
                original = n.portable.load_np
                def load(*args):
                    actual = original(*args)
                    infer = lambda obs: np.asarray(actor(obs) if actor else np.r_[.4, .6, .7, np.zeros(23)], np.float32)
                    infer.metadata = actual.metadata
                    return infer
                with patch.object(n.portable, "load_np", side_effect=load), \
                        patch.object(n, "positive_control_rates", side_effect=AssertionError("No positive-control fallback")):
                    report = n.run(c, budget, output, account, account.bank)
            else:
                report = n.run(c, budget, output, account, account.bank)
        self.assertIs(public._backend, self.old_backend)
        self.assertIs(public._load_frozen_policy, self.old_loader)
        self.assertIs(public.positive_control_rates, self.old_rates)
        return report, budget, backend, account, output

    def test_independent_full_qualification_keeps_original_clock_gates_and_sidecar(self):
        report, budget, backend, account, output = self.execute(unload=True, bundle_sources=True)
        self.assertTrue(report["unload_qualified"])
        self.assertTrue(report["physical_valid"])
        self.assertEqual(report["task_intervals"], 5000)
        self.assertEqual(report["integrated_intervals"], 6250)
        self.assertEqual(report["fatigue_steps"], 6250)
        self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=50))
        self.assertEqual(report["criteria"]["gap_strictly_above_m"], .0002)
        self.assertEqual(report["criteria"]["normal_max_N"], 1.)
        self.assertEqual(report["controller"]["arm_waist_stiffness_scale"], 1.)
        self.assertEqual(report["controller"]["clearance_rate_gate"]["source_normal_max_N"], 150.)
        tracking = report["controller_tracking"]
        self.assertEqual(tracking["samples"], 6250)
        self.assertEqual(tracking["sha256"], n.core._sha(output/tracking["file"]))
        self.assertFalse(tracking["original_physical_thresholds_changed"])
        self.assertEqual(tracking["inertia_diagnostic"]["status"], "UNSUPPORTED_FAKE_BACKEND")
        self.assertIsNone(tracking["inertia_diagnostic"]["ankles"])
        self.assertTrue(report["direction_qualified"])
        expected_kp, nominal_kd = gains()
        np.testing.assert_array_equal(report["controller"]["stiffness_Nm_rad"], list(expected_kp.values()))
        np.testing.assert_array_equal(report["controller"]["damping_Nms_rad"], list(nominal_kd.values()))
        self.assertEqual(backend.control_calls[0][2], backend.control_calls[-1][2])
        self.assertFalse(np.any(backend.data.qfrc_applied))
        self.assertFalse(np.any(backend.data.xfrc_applied))
        self.assertFalse(np.any(backend.data.qfrc_actuator[:6]))
        self.assertIn("raw_planned", report["motor_feedforward_decomposition"]["native_samples_motor_feedforward_Nm"])
        self.assertFalse(tracking["planned_prior_filter"]["enabled"])
        for name, digest in tracking["implementation_sources_sha256"].items():
            self.assertEqual(digest, n.core._sha(ROOT/name))
        self.assertEqual(tracking["source_archive"], dict(file="source.zip", sha256=n.core._sha(output/"source.zip")))
        with zipfile.ZipFile(output/"source.zip") as archive:
            self.assertEqual(archive.read("scripts/long_stage2_native.py"), (ROOT/"scripts/long_stage2_native.py").read_bytes())
        self.assertEqual(json.loads((output/"qualification.json").read_text()), report)

    def test_partial50_is_not_full_release_and_zero_clearance_has_exact_legacy_controls(self):
        report, _, backend, _, output = self.execute(goal="redistribution", unload=False, partial=True, foot="RIGHT_FOOT")
        self.assertTrue(report["redistribution_qualified"])
        self.assertFalse(report["unload_qualified"])
        self.assertTrue(report["full_three_point_unmet"])
        self.assertTrue(report["partial_unload_only"])
        self.assertEqual(report["goal_command"][0], -.03)
        with (output/report["controller_tracking"]["file"]).open() as stream:
            for line in stream:
                sample = json.loads(line)
                self.assertFalse(sample["enabled"])
                self.assertEqual(sample["foot_tracking_motor_Nm"], [0.]*25)
                np.testing.assert_array_equal(sample["orientation_moment_Nm"], 0.)
                np.testing.assert_array_equal(sample["tangent_force_N"], 0.)
        np.testing.assert_array_equal(backend.data.qfrc_actuator[:6], 0.)

    def test_frozen671_validation_no_selection_current_history_and_RF_absolute_decode(self):
        report, budget, backend, account, output = self.execute(learned=True, foot="RIGHT_FOOT", unload=False, release_at=1451)
        self.assertFalse((self.temp/"POLICY_SELECTED.json").exists())
        self.assertFalse(report["physical_valid"])
        self.assertTrue(report["closed_loop_policy_inference"])
        self.assertEqual(report["task_goal"], "unload")
        self.assertEqual(report["native_policy"]["observation_size"], 671)
        self.assertEqual(report["native_policy"]["active_actions"], 3)
        self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=3))
        first, second = self.states[:2]
        self.assertEqual(first["target_force_initial_N"], 0.)
        self.assertEqual(first["target_force_applied_N"], 0.)
        self.assertEqual(first["redistribution_ticks"], 0)
        self.assertEqual(first["unload_ticks"], 0)
        self.assertFalse(first["three_support_ready"])
        self.assertEqual(second["target_force_initial_N"], 200.)
        self.assertEqual(second["target_force_applied_N"], 200.)
        np.testing.assert_allclose(second["raw_action"], [-1., 1., 1.])
        np.testing.assert_array_equal(first["cold_foot_positions"], [[2., 0., 2.], [3., 0., 2.]])
        with np.load(output/"native-policy-decisions.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["observations"].shape, (3, 671))
            np.testing.assert_allclose(archive["actor_actions"][0, :3], [.4, .6, .7])
        self.assertGreater(report["controller_tracking"]["enabled_intervals"], 0)
        with (output/"native-samples.jsonl").open() as stream:
            task = [json.loads(line) for line in stream if '"phase": "task_unload"' in line]
        self.assertGreater(task[0]["command"][2], 0.)
        self.assertEqual(report["controller"]["id"], n.portable.CONTROLLER)
        with (output/report["controller_tracking"]["file"]).open() as stream:
            controls = [json.loads(line) for line in stream]
        np.testing.assert_array_equal(first["cached_feedforward_Nm"], account.bank["starts"][0]["stance_feedforward"])
        np.testing.assert_array_equal(second["cached_feedforward_Nm"], controls[1349]["applied_prior_Nm"])
        np.testing.assert_array_equal(second["cached_feedforward_Nm"], controls[1349]["planned_prior_raw_Nm"])
        np.testing.assert_array_equal(second["cached_low_Nm"], np.full(25, 2.))
        np.testing.assert_array_equal(second["cached_high_Nm"], np.full(25, 4.))
        np.testing.assert_array_equal(controls[1249]["applied_prior_Nm"], np.full(25, 7.))
        for row, control in zip(task, controls[1250:]):
            self.assertFalse(control["prior_filter_enabled"])
            np.testing.assert_array_equal(control["applied_prior_Nm"], control["planned_prior_raw_Nm"])
            np.testing.assert_array_equal(row["motor_feedforward_Nm"], control["planned_prior_raw_Nm"])
            self.assertEqual(row["motor_control"], control["motor_control"])

    def test_held_actor_redecoded_every_interval_reaches_small_goal_without_overshoot(self):
        actor = np.r_[.0005, .0004, .0001, np.zeros(23)].astype(np.float32)
        report, _, backend, _, output = self.execute(learned=True, actor=lambda obs: actor, unload=False, release_at=1351)
        with (output/"native-samples.jsonl").open() as stream:
            task = [row for line in stream if (row := json.loads(line)).get("task_interval_index") is not None]
        expected = n.portable.decode_rates(actor, [0., 1., 0.], 1., "unload")
        np.testing.assert_allclose(task[0]["raw_action"], expected)
        np.testing.assert_array_equal(task[1]["raw_action"], 0.)
        np.testing.assert_array_equal(task[99]["raw_action"], 0.)
        np.testing.assert_array_equal(task[0]["command"], task[99]["command"])
        np.testing.assert_array_equal(self.states[1]["raw_action"], 0.)
        self.assertEqual(report["native_policy"]["inference_calls"], 2)

    def test_initial_zero_actor_keeps_initial_commands_and_reports_original_V2_gains(self):
        report, _, _, _, output = self.execute(learned=True, actor=lambda obs: np.zeros(26), unload=False, release_at=1351)
        with (output/"native-samples.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("task_interval_index") is not None:
                    np.testing.assert_array_equal(row["command"], [0., 1., 0.])
                    np.testing.assert_array_equal(row["raw_action"], 0.)
                    np.testing.assert_array_equal(row["motor_control"]["damping_Nms_rad"], report["controller"]["damping_Nms_rad"])

    def test_inference_failure_has_no_fallback_and_empty671_archive(self):
        report, budget, _, _, output = self.execute(learned=True, observation=lambda *a: np.zeros(635, np.float32), unload=False)
        self.assertFalse(report["physical_valid"])
        self.assertFalse(report["closed_loop_policy_inference"])
        self.assertEqual(report["native_policy"]["inference_calls"], 0)
        self.assertFalse(report["policy_inference_error"]["positive_control_fallback"])
        self.assertEqual(report["integrated_intervals"], 1250)
        with np.load(output/"native-policy-decisions.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["observations"].shape, (0, 671))

    def test_nonfinite_actor_records_current671_observation_without_fallback(self):
        report, budget, _, _, _ = self.execute(learned=True, actor=lambda obs: np.full(26, np.nan), unload=False)
        self.assertFalse(report["physical_valid"])
        self.assertEqual(report["native_policy"]["inference_calls"], 1)
        self.assertEqual(report["native_policy"]["count"], 0)
        self.assertEqual(len(report["policy_inference_error"]["observation"]), 671)
        self.assertFalse(report["policy_inference_error"]["positive_control_fallback"])

    def test_FnNone_failed_applied_interval_is_reported_not_zero_or_qualified(self):
        class MissingForce(Backend):
            def measure(self, *args, **kwargs):
                sample = super().measure(*args, **kwargs)
                if self.steps == 1251:
                    sample["feet"][old.Limb.LEFT_FOOT]["source_normal_N"] = None
                return sample
        parent = self.temp
        for learned in (False, True):
            with self.subTest(learned=learned), tempfile.TemporaryDirectory(dir=parent) as directory:
                self.temp = Path(directory)
                report, _, _, _, _ = self.execute(learned=learned, backend_type=MissingForce, unload=False)
                self.assertFalse(report["physical_valid"])
                self.assertEqual(report["task_intervals"], 1)
                self.assertEqual(report["measured_task_intervals"], 0)
                self.assertIsNone(report["initial_target_source_normal_N"])
                self.assertEqual(report["scoring_metrics"]["unmeasured_intervals"], 1)
                self.assertIn("Missing/nonfinite", report["failed_interval"]["reason"])
        self.temp = parent

    def test_redistribution_history_requires_both_actual_epochs_and_first_applied_baseline(self):
        class AsymmetricEpochs(Backend):
            def measure(self, *args, **kwargs):
                sample = super().measure(*args, **kwargs)
                if self.steps >= 1251:
                    applied = args[2] is self.data
                    normal = 120. if self.steps == 1251 and applied else 50. if applied or self.steps >= 1351 else 90.
                    sample["feet"][old.Limb.LEFT_FOOT]["source_normal_N"] = normal
                return sample
        self.execute(learned=True, goal="redistribution", backend_type=AsymmetricEpochs, unload=False, release_at=1451)
        first, second, third = self.states
        self.assertEqual(first["target_force_initial_N"], 0.)
        self.assertEqual(second["target_force_initial_N"], 120.)
        self.assertEqual(second["target_force_endpoint_N"], 90.)
        self.assertEqual(second["redistribution_ticks"], 0)
        self.assertEqual(third["redistribution_ticks"], 100)
        self.assertEqual(third["unload_ticks"], 0)
        self.assertEqual(third["raw_action"][2], 0.)

    def test_pose_servo_does_not_relax_corner_contact_force_gap_or_slip_gates(self):
        class CornerContact(Backend):
            def step(self, model, data):
                super().step(model, data)
                if self.steps >= 1250:
                    data.geom_xmat[2] = rotation([1., 2., -1.], .0254).reshape(9)

            def measure(self, *args, **kwargs):
                sample = super().measure(*args, **kwargs)
                if self.steps >= 1301:
                    sample["feet"][old.Limb.LEFT_FOOT].update(source_normal_N=6., all_normal_N=6., resultant_N=6.,
                        contacts=1, assembled_contacts=1, source_contacts=1, gap_m=-1e-6, tangential_speed_max_m_s=.012)
                return sample
        report, _, _, _, output = self.execute(learned=True, backend_type=CornerContact, unload=False)
        self.assertFalse(report["physical_valid"])
        self.assertFalse(report["unload_qualified"])
        self.assertEqual(report["status"], "PHYSICAL_FAILURE")
        self.assertIn("slip", report["reason"])
        self.assertEqual(report["criteria"]["normal_max_N"], 1.)
        self.assertEqual(report["criteria"]["gap_strictly_above_m"], .0002)
        self.assertEqual(report["final_force_window"]["endpoint"]["gap_min_m"], -1e-6)
        with (output/report["controller_tracking"]["file"]).open() as stream:
            records = [json.loads(line) for line in stream]
        self.assertTrue(any(np.linalg.norm(r["orientation_moment_Nm"][0]) > 0. for r in records))

    def test_perturb_rejects_first_without_backend_or_charge(self):
        budget = old.Budget()
        with patch.object(n, "_backend", side_effect=AssertionError("No backend")), self.assertRaisesRegex(ValueError, "not implemented"):
            n.run(dict(perturb=True), budget, self.temp, None, {})
        self.assertEqual(budget.counts, dict(episodes=0, policy_decisions=0))

    def test_export_and_checkpoint_seals_fail_before_episode_and_test_requires_selection(self):
        account = policy_tests.Account(self.temp, self, "unload")
        account.export(self)
        c = dict(account.c, operation="native", mode="native_qual", trace_job="export")
        frozen = n._load_frozen_policy(c, account, account.bank)
        self.assertEqual(frozen.observation_size, 671)
        original = deepcopy(account.jobs)
        for mode in ("export", "checkpoint", "bank", "result"):
            account.jobs = deepcopy(original)
            job, name = {"export": ("export", "portable-policy.npz"), "checkpoint": ("train", account.checkpoint+"/state.npz"),
                "bank": ("bank", "validated-bank.json"), "result": ("export", "result.json")}[mode]
            account.jobs[job]["details"]["files"][name] = "0"*64
            budget = old.Budget()
            with patch.object(n, "_backend", side_effect=AssertionError("Admission must precede engine")), self.assertRaises(ValueError):
                n.run(c, budget, self.temp, account, account.bank)
            self.assertEqual(budget.counts["episodes"], 0)
        account.jobs = original

    def test_TEST_requires_exact_readonly_final_selection_and_sealed_validation(self):
        account = policy_tests.Account(self.temp, self, "unload")
        bank = deepcopy(account.bank)
        bank["layout"] = account.api.layout_candidate(bank["layout"]["source_base_scene"], "test15") | {
            k: bank["layout"][k] for k in ("model_sha256", "profile_sha256")}
        account.seal("testbank", "gpu_validate", "validate", {"validated-bank.json": bank})
        account.c.update(bank_job="testbank", layout_id="test15", phase="test")
        account.export(self)
        c = dict(account.c, operation="native", mode="native_qual", trace_job="export")
        with self.assertRaisesRegex(ValueError, "write-once"):
            n._load_frozen_policy(c, account, bank)
        frozen = policy_tests.w._checkpoint(c, account)
        evaluation = dict(frozen_checkpoint=frozen, task_goal="unload", stats_adaptation=False, optimizer_updates=0)
        account.seal("validation", "gpu_eval", "evaluate", {"evaluation.json": evaluation, "traces.npz": b"fake", "model.xml": b"fake"}, phase="validation")
        selected = dict(frozen, schema="long_stage2_policy_selection_v1", training_ended=True, task_goal="unload", active_actions=3,
            validation_job="validation", validations=[dict(job="validation", sha256=account.jobs["validation"]["details"]["files"]["evaluation.json"])])
        path = self.temp/"POLICY_SELECTED.json"
        path.write_text(json.dumps(selected))
        with self.assertRaisesRegex(ValueError, "write-once"):
            n._load_frozen_policy(c, account, bank)
        path.chmod(0o444)
        policy = n._load_frozen_policy(c, account, bank)
        self.assertEqual(policy.proof["selection_sha256"], n.core._sha(path))
        account.jobs["validation"]["details"]["files"]["evaluation.json"] = "0"*64
        with self.assertRaises(ValueError):
            n._load_frozen_policy(c, account, bank)


class TrackingTests(unittest.TestCase):
    def fixture(self, task="unload", clearance=.004, foot=1):
        model = old.Model()
        live = old.Data(model)
        pre = deepcopy(live)
        positions = np.array([[.1, .2, .3], [.4, .5, .6]])
        pre.site = lambda name: S(id=2+int(name.startswith("right")), xpos=positions[int(name.startswith("right"))])
        cold_rotations = np.array([rotation([1., 2., -1.], .35), rotation([2., -1., 1.], -.6)])
        actual_rotations = np.array([r@rotation([1., -1., 2.], a) for r, a in zip(cold_rotations, (.0254, -.07))])
        pre.geom = lambda name: S(xmat=actual_rotations[int(name.startswith("right"))].reshape(9))
        pre.qvel[:] = np.linspace(-.01, .01, 31)
        jac = np.arange(93).reshape(3, 31)/100.
        pre.angular_jacobians = np.array([jac*.3, -jac[:, ::-1]*.2])
        normal = np.array([0., .6, .8])
        calls, records = [], []
        sentinel = S(desired_Nm=(3.,)*25, commanded_Nm=(2.,)*25, saturated=(False,)*25)
        def compute(m, d, targets, **kwargs):
            calls.append(kwargs)
            return sentinel
        def jacobian(m, d, jacp, jacr, point, body):
            self.assertIs(d, pre)
            if jacp is not None:
                jacp[:] = jac
            if jacr is not None:
                jacr[:] = pre.angular_jacobians[body-4]
        original = S(mujoco=S(mj_kinematics=lambda *a: None,
                mj_jac=jacobian),
            fresh_data=lambda *a: pre, compute_pose_control=compute, weight_shift_requests=lambda *a, **kw: "mapper",
            make_fixture=lambda *a, **kw: None, Limb=old.Limb,
            canonical_geometry=lambda r: S(foot_surface_frame=S(normal=normal)))
        cold = positions.copy()
        cold[foot] += .001*normal+[.003, -.002, .0015]
        scene = S(start_configuration={old.Limb.LEFT_FOOT: "left_foot", old.Limb.RIGHT_FOOT: "right_foot"}, region=lambda name: name)
        cache = S(pre=None, cold=cold.copy(), cold_rotations=cold_rotations.copy(), clearance=clearance, foot=foot, scene=scene,
            original_backend=original)
        backend = n._tracking_backend(original, task, records, cache)
        backend.fresh_data(model, live)
        kp, kd = gains()
        kwargs = dict(kp=kp, kd=kd, target_velocity={}, feedforward=dict(zip(old.NAMES, np.arange(25, dtype=float))))
        return model, live, pre, backend, cache, kwargs, calls, records, jac, normal, cold, positions, sentinel

    def test_motor_only_formula_current_PRE_root_velocity_and_original_result_preserved(self):
        for foot in (0, 1):
            model, live, pre, b, cache, kw, calls, records, jac, normal, cold, positions, sentinel = self.fixture(foot=foot)
            before = deepcopy(live)
            result = b.compute_pose_control(model, live, {}, **kw)
            delta, velocity = cold[foot]+cache.clearance*normal-positions[foot], jac@pre.qvel
            error = delta@normal
            force = np.clip(3500.*error-35.*(velocity@normal), -30., 80.)
            tangent = 500.*(delta-error*normal)-40.*(velocity-(velocity@normal)*normal)
            tangent *= min(1., 20./max(np.linalg.norm(tangent), 1e-12))
            motor = jac[:, 6:].T@(force*normal+tangent)
            for f, name in enumerate(n.core.LIMBS[2:]):
                angular = pre.angular_jacobians[f]
                actual_R = pre.geom(name.lower()+"_geom").xmat.reshape(3, 3)
                # Independently sum the three column cross-products in world XYZ.
                e = .5*sum(np.cross(actual_R[:, col], cache.cold_rotations[f, :, col]) for col in range(3))
                moment = 80.*e-2.*(angular@pre.qvel)
                moment *= min(1., 5./max(np.linalg.norm(moment), 1e-12))
                motor += angular[:, 6:].T@moment
                np.testing.assert_allclose(records[0]["foot_tracking_orientation_error"][f], e)
                np.testing.assert_allclose(records[0]["orientation_moment_Nm"][f], moment)
                self.assertGreater(np.linalg.norm(moment), 0.)
            self.assertIs(result, sentinel)
            np.testing.assert_allclose(list(calls[0]["feedforward"].values()), np.arange(25)+motor)
            np.testing.assert_array_equal(list(kw["feedforward"].values()), np.arange(25))
            np.testing.assert_allclose(records[0]["foot_tracking_motor_Nm"], motor)
            np.testing.assert_allclose(records[0]["tangent_force_N"][foot], tangent)
            np.testing.assert_array_equal(records[0]["tangent_force_N"][1-foot], 0.)
            np.testing.assert_array_equal(records[0]["tracking_generalized_Nm"][:6], 0.)
            np.testing.assert_allclose(records[0]["actual_END_world_m"], positions)
            self.assertFalse(np.array_equal(live.site("right_foot_site").xpos, positions[1]))
            for key in ("qpos", "qvel", "qfrc_applied", "xfrc_applied", "qfrc_actuator"):
                np.testing.assert_array_equal(getattr(live, key), getattr(before, key))

    def test_disabled_clearance_or_partial_is_exact_original_control_and_force_clips(self):
        for task, clearance in (("unload", 0.), ("redistribution", .004)):
            model, live, pre, b, cache, kw, calls, records, *rest = self.fixture(task, clearance)
            self.assertIs(b.compute_pose_control(model, live, {}, **kw), rest[-1])
            self.assertIs(calls[0]["feedforward"], kw["feedforward"])
            np.testing.assert_array_equal(records[0]["foot_tracking_motor_Nm"], 0.)
            np.testing.assert_array_equal(records[0]["orientation_moment_Nm"], 0.)
            np.testing.assert_array_equal(records[0]["tangent_force_N"], 0.)
        for displacement, bound in ((1., 80.), (-1., -30.)):
            model, live, pre, b, cache, kw, calls, records, jac, normal, *rest = self.fixture()
            cache.cold[1] += displacement*normal
            b.compute_pose_control(model, live, {}, **kw)
            self.assertEqual(records[0]["tracking_force_N"][1], bound)

    def test_moments_and_tangent_forces_use_norm_limits_not_component_clips(self):
        model, live, pre, b, cache, kw, calls, records, jac, normal, *rest = self.fixture()
        cache.cold_rotations = np.array([rotation([1., 2., 3.], 1.1)@pre.geom(name.lower()+"_geom").xmat.reshape(3, 3)
            for name in n.core.LIMBS[2:]])
        cache.cold[1] += [2., 1., -2.]
        b.compute_pose_control(model, live, {}, **kw)
        np.testing.assert_allclose(np.linalg.norm(records[0]["orientation_moment_Nm"], axis=1), [5., 5.])
        tangent = np.asarray(records[0]["tangent_force_N"])[1]
        self.assertAlmostEqual(np.linalg.norm(tangent), 20.)
        self.assertAlmostEqual(tangent@normal, 0.)

    def test_cold_kinematics_and_mapper_rotation_cache_are_owned_copies(self):
        model, live, pre, b, cache, kw, calls, records, *rest = self.fixture()
        b.mujoco.mj_kinematics(model, live)
        np.testing.assert_array_equal(cache.cold_rotations, np.tile(np.eye(3), (2, 1, 1)))
        cold = np.array([[-.2, .1, .3], [.4, .2, .5]])
        rotations = np.array([rotation([0., 1., 0.], .3), rotation([1., 0., 0.], -.4)])
        args = [None, None, .03, .005, 0, None, None, cold, rotations]
        self.assertEqual(b.weight_shift_requests(*args), "mapper")
        cold[:] = 0.
        rotations[:] = 0.
        self.assertFalse(np.shares_memory(cache.cold_rotations, rotations))
        self.assertGreater(np.linalg.norm(cache.cold_rotations), 0.)
        self.assertGreater(np.linalg.norm(cache.cold), 0.)
        self.assertEqual(cache.foot, 0)
        self.assertEqual(cache.clearance, .005)

    def test_zero_pose_error_and_velocity_add_no_feedforward_or_gravity_compensation(self):
        model, live, pre, b, cache, kw, calls, records, jac, normal, cold, positions, sentinel = self.fixture()
        pre.qvel[:] = 0.
        cache.cold_rotations = np.array([pre.geom(name.lower()+"_geom").xmat.reshape(3, 3) for name in n.core.LIMBS[2:]])
        cache.cold = positions.copy()
        cache.cold[cache.foot] -= cache.clearance*normal
        b.compute_pose_control(model, live, {}, **kw)
        np.testing.assert_allclose(list(calls[0]["feedforward"].values()), np.arange(25), atol=1e-12)
        np.testing.assert_allclose(records[0]["foot_tracking_motor_Nm"], 0., atol=1e-12)

    def test_original_V2_gain_maps_pass_through_unchanged_in_preparation_and_task(self):
        for task, clearance in (("redistribution", 0.), ("unload", 0.), ("unload", .004)):
            model, live, pre, b, cache, kw, calls, records, *rest = self.fixture(task, clearance)
            before = deepcopy(kw)
            b.compute_pose_control(model, live, {}, **kw)
            cache.task_started = task == "unload"
            pre.time = live.time = 2.5 if cache.task_started else 0.
            b.compute_pose_control(model, live, {}, **kw)
            expected = before["kd"]
            self.assertEqual(calls[0]["kd"], expected)
            self.assertIs(calls[0]["kd"], kw["kd"])
            self.assertIs(calls[0]["kp"], kw["kp"])
            self.assertEqual(kw, before)
            np.testing.assert_array_equal(cache.gains["damping_Nms_rad"], list(expected.values()))
            self.assertEqual(calls[0]["kp"], before["kp"])
            self.assertEqual(calls[0]["target_velocity"], before["target_velocity"])

    def test_inertia_estimate_both_fullM_APIs_without_mutating_PRE_or_inventing_zero(self):
        model, pre = old.Model(), old.Data(old.Model())
        mass = np.diag(np.linspace(1., 4., 31))
        mass[0, 24] = mass[24, 0] = .2
        pre.qM = mass.copy()
        names, (_, kd) = old.NAMES, gains()
        inverse = np.linalg.inv(mass)
        for legacy in (False, True):
            calls = []
            def full(model_arg, second, third):
                self.assertIs(model_arg, model)
                calls.append(True)
                if legacy:
                    if second is pre:
                        raise TypeError("fake legacy signature")
                    self.assertIs(third, pre.qM)
                    second[:] = third
                else:
                    self.assertIs(second, pre)
                    third[:] = mass
            before = deepcopy(pre)
            diagnostic = n._inertia_diagnostic(S(mujoco=S(mj_fullM=full)), model, pre, names, kd, kd)
            self.assertEqual(diagnostic["status"], "MEASURED_ESTIMATE")
            self.assertIn("not_contact_stability_proof", diagnostic["scope"])
            self.assertEqual(len(calls), 2 if legacy else 1)
            self.assertEqual(len(diagnostic["ankles"]), 4)
            for row in diagnostic["ankles"]:
                inertia = 1./inverse[row["motor_dof"], row["motor_dof"]]
                self.assertAlmostEqual(row["Ieff_kg_m2"], inertia)
                self.assertAlmostEqual(row["old_kd_dt_over_2Ieff"], kd[row["motor_name"]]*.002/(2.*inertia))
                self.assertAlmostEqual(row["new_kd_dt_over_2Ieff"], row["old_kd_dt_over_2Ieff"])
                self.assertEqual(row["new_kd_Nm_s_rad"], row["old_kd_Nm_s_rad"])
            for key in ("qpos", "qvel", "qM", "qfrc_applied", "xfrc_applied"):
                np.testing.assert_array_equal(getattr(pre, key), getattr(before, key))
        unsupported = n._inertia_diagnostic(S(mujoco=S()), model, pre, names, kd, kd)
        self.assertEqual(unsupported["status"], "UNSUPPORTED_FAKE_BACKEND")
        self.assertIsNone(unsupported["ankles"])
        with self.assertRaises(ValueError):
            n._inertia_diagnostic(S(mujoco=S(__name__="mujoco")), model, pre, names, kd, kd)

    def test_import_and_descriptor_do_not_require_JAX_or_any_engine(self):
        with patch("builtins.__import__", side_effect=policy_tests.old.no_engines):
            isolated = support("_pose_tracking_native_import_test", ROOT/"scripts/long_stage2_native.py")
            descriptor = isolated.portable.controller_descriptor("unload")
        self.assertEqual(descriptor["revision"], 6)
        self.assertEqual(descriptor["foot_tracking"]["orientation_scope"], "both_feet")

    def test_feedback_gates_full_rate_and_nonfinite_force_blocks_positive_clearance(self):
        command, goal = np.array([0., 1., 0.]), np.array([-.03, 0., .01])
        for force in (None, np.nan, np.inf, -1., 150.00001, 150., 0.):
            rates = n.positive_control_rates(command, goal, force, np.zeros(31), root_x=-.03,
                cold_root_x=0., reference_velocity=np.zeros(25), target_contacts=4)
            self.assertEqual(rates[1], 1.)
            self.assertEqual(rates[2], 1. if force is not None and np.isfinite(force) and 0 <= force <= 150 else 0.)
        for root, rate in ((0., 0.), (-.03, .030001)):
            rates = n.positive_control_rates(command, goal, 150., np.zeros(31), root_x=root,
                cold_root_x=0., reference_velocity=np.full(25, rate), target_contacts=4)
            self.assertEqual(rates[1], 0.)
        self.assertIsNot(n.core, public)

    def test_positive_world_goal_08_keeps_original_025_slew_without_new_cold_parameters(self):
        for sign in (-1., 1.):
            command = np.array([0., 1., 0.])
            goal = np.array([sign*.08, 0., .01])
            for tick in range(5000):
                if tick % 100 == 0:
                    action = n.positive_control_rates(command, goal, 0., np.zeros(31), root_x=goal[0],
                        cold_root_x=0., reference_velocity=np.zeros(25), target_contacts=0)
                previous = command.copy()
                command = n.core.integrate_rates(command, action)
                self.assertLessEqual(abs(command[0]-previous[0]), .025*.002+1e-15)
            np.testing.assert_allclose(command, goal, rtol=0., atol=1e-14)


class RawPriorTests(unittest.TestCase):
    fixture = TrackingTests.fixture

    def test_preparation_task_steps_and_impulses_pass_raw_prior_without_memory(self):
        model, live, pre, b, cache, kw, calls, records, *rest = self.fixture("redistribution", 0.)
        for time, value in ((0., 7.), (2.498, 9.), (2.5, -5.606), (2.502, -6.035), (2.504, 14.), (2.506, -6.035)):
            pre.time = live.time = time
            cache.task_started = time >= 2.5
            ff = dict(zip(old.NAMES, np.full(25, value)))
            b.compute_pose_control(model, live, {}, **(kw | dict(feedforward=ff)))
            self.assertIs(calls[-1]["feedforward"], ff)
            self.assertFalse(records[-1]["prior_filter_enabled"])
            np.testing.assert_array_equal(records[-1]["applied_prior_Nm"], value)
            np.testing.assert_array_equal(records[-1]["planned_prior_raw_Nm"], value)
        self.assertFalse(hasattr(cache, "applied_prior"))
        self.assertFalse(hasattr(cache, "prior_seed"))

    def test_raw_blend_PD_tracking_and_complete_TorqueCommand_match_original_V2(self):
        from dataclasses import dataclass
        model, live, pre, b, cache, kw, calls, records, *rest = self.fixture("unload", .004)
        cache.task_started = True
        pre.time = live.time = 2.5
        tree = ast.parse((ROOT/"src/boulder_v1/runtime.py").read_text())
        command_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TorqueCommand")
        namespace = dict(dataclass=dataclass)
        exec(compile(ast.Module(body=[command_class], type_ignores=[]), "runtime.py", "exec"), namespace)
        TorqueCommand = namespace["TorqueCommand"]
        def compute(m, data, targets, **kwargs):
            calls.append(kwargs)
            kp = np.array([kwargs["kp"][name] for name in old.NAMES])
            kd = np.array([kwargs["kd"][name] for name in old.NAMES])
            ref = np.array([targets[name] for name in old.NAMES])
            velocity = np.array([kwargs["target_velocity"][name] for name in old.NAMES])
            ff = np.array([kwargs["feedforward"][name] for name in old.NAMES])
            desired = kp*(ref-data.qpos[7:])+kd*(velocity-data.qvel[6:])+ff
            commanded = np.clip(desired, -100., 100.)
            data.ctrl[:] = commanded/100.
            return TorqueCommand(tuple(old.NAMES), tuple(kp), tuple(kd), tuple(desired), tuple(commanded),
                (100.,)*25, tuple(np.abs(commanded)/100.), tuple(np.abs(desired) > 100.))
        cache.original_backend.compute_pose_control = compute
        low, high, fraction = np.full(25, -5.606), np.full(25, -6.035), .4
        raw = (1.-fraction)*low+fraction*high
        raw_before = raw.copy()
        reference = dict(zip(old.NAMES, np.full(25, .03)))
        kw = kw | dict(feedforward=dict(zip(old.NAMES, raw)), target_velocity=dict(zip(old.NAMES, np.full(25, .01))))
        first = b.compute_pose_control(model, live, reference, **kw)
        tracking = np.asarray(records[-1]["foot_tracking_motor_Nm"])
        PD = np.array(first.stiffness_Nm_rad)*.03+np.array(first.damping_Nms_rad)*(.01-live.qvel[6:])
        np.testing.assert_allclose(first.desired_Nm, PD+raw+tracking, atol=1e-12)
        np.testing.assert_allclose(list(calls[-1]["feedforward"].values()), raw+tracking, atol=1e-12)
        np.testing.assert_array_equal(records[-1]["applied_prior_Nm"], raw)
        np.testing.assert_array_equal(raw, raw_before)
        np.testing.assert_array_equal(low, -5.606)
        np.testing.assert_array_equal(high, -6.035)
        self.assertEqual(set(records[-1]["motor_control"]), set(TorqueCommand.__dataclass_fields__))
        json.dumps(records[-1], allow_nan=False)
        pre.time = live.time = pre.time+.002
        second = b.compute_pose_control(model, live, {name: value+.05 for name, value in reference.items()}, **kw)
        np.testing.assert_allclose(np.asarray(second.desired_Nm)-first.desired_Nm,
            np.array(first.stiffness_Nm_rad)*.05, atol=1e-12)

    def test_nonfinite_raw_fails_without_zero_fallback(self):
        model, live, pre, b, cache, kw, calls, records, *rest = self.fixture("redistribution", 0.)
        bad = dict(kw["feedforward"], left_ankle_roll=np.nan)
        with self.assertRaises(ValueError):
            b.compute_pose_control(model, live, {}, **(kw | dict(feedforward=bad)))
        self.assertEqual(calls, [])


class DirectionTests(unittest.TestCase):
    def fixture(self, goal="unload", foot="LEFT_FOOT", qualified=True):
        report = dict(task_goal=goal, target_foot=foot, initial_target_source_normal_N=100., initial_qpos=[0.]*32,
            integrated_intervals=251, physical_valid=qualified, success=qualified, unload_qualified=qualified if goal == "unload" else False,
            redistribution_qualified=qualified if goal == "redistribution" else False, qualification_failures=[], unload_qualification_failures=[])
        sign = 1. if foot == "LEFT_FOOT" else -1.
        rows = [dict(task_interval_index=i, interval_index=i, pre_qpos=[sign*.005], endpoint_qpos=[sign*.005], ready=True, unloaded=True,
            applied=dict(feet={foot: dict(source_normal_N=50.)}), endpoint=dict(feet={foot: dict(source_normal_N=50.)})) for i in range(251)]
        return report, rows, np.array([[-.2, 0., .3], [.2, 0., .3]])

    def test_both_feet_simultaneous_half_second_force_and_direction_never_promotes_failure(self):
        for goal in ("redistribution", "unload"):
            for foot in ("LEFT_FOOT", "RIGHT_FOOT"):
                report, rows, cold = self.fixture(goal, foot)
                n._restrict_direction(report, rows, cold)
                self.assertTrue(report["physical_valid"])
                self.assertTrue(report["direction_qualified"])
                self.assertEqual(report["direction_window_s"], .5)
                report, rows, cold = self.fixture(goal, foot, qualified=False)
                n._restrict_direction(report, rows, cold)
                self.assertTrue(report["direction_qualification"]["window_met"])
                self.assertFalse(report["direction_qualified"])
                self.assertFalse(report["physical_valid"])
                self.assertFalse(report["success"])

    def test_short_wrong_way_pre_epoch_force_or_readiness_breaks_direction_window(self):
        for change in ("short", "wrong_way", "pre", "force", "ready", "unload", "unmeasured_terminal"):
            report, rows, cold = self.fixture("redistribution" if change == "force" else "unload")
            if change == "short":
                rows[0]["pre_qpos"][0] = np.nextafter(.005, 0.)
            elif change == "wrong_way":
                for row in rows:
                    row["pre_qpos"][0] = row["endpoint_qpos"][0] = -.005
            elif change == "pre":
                rows[-1]["pre_qpos"][0] = 0.
            elif change == "force":
                rows[-1]["endpoint"]["feet"]["LEFT_FOOT"]["source_normal_N"] = np.nextafter(50., np.inf)
            elif change == "ready":
                rows[-1]["ready"] = False
            elif change == "unload":
                rows[-1]["unloaded"] = False
            else:
                report["integrated_intervals"] += 1
            n._restrict_direction(report, rows, cold)
            self.assertFalse(report["physical_valid"], change)
            self.assertFalse(report["direction_qualified"], change)
            self.assertFalse(report["unload_qualified"], change)
            self.assertIn("supportward", report["qualification_failures"][-1])
            if change == "short":
                self.assertEqual(report["direction_window_s"], .498)

    def test_reversed_source_order_and_four_point_hold_are_not_reinterpreted(self):
        report, rows, cold = self.fixture()
        for row in rows:
            row["pre_qpos"][0] = row["endpoint_qpos"][0] = -.005
        n._restrict_direction(report, rows, cold[::-1])
        self.assertTrue(report["physical_valid"])
        report, rows, cold = self.fixture()
        report["task_goal"] = "four_point_hold"
        n._restrict_direction(report, rows, cold)
        self.assertTrue(report["physical_valid"])
        self.assertFalse(report["direction_qualification"]["enabled"])


class JaxTrackingParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        policy_tests.old.JaxParityTests.setUpClass.__func__(cls)

    setUp = policy_tests.old.JaxParityTests.setUp

    def test_original_V2_GPU_raw_feedforward_matches_memoryless_Native_prior(self):
        namespace = dict(jp=self.jp)
        cls = policy_tests.old.source_class("gpu_weight_shift_env.py", "GpuWeightShiftEnv", {"_feedforward"}, namespace)
        for goal in ("redistribution", "unload"):
            model, live, pre, b, cache, kw, calls, records, *rest = TrackingTests.fixture(self, goal, .004 if goal == "unload" else 0.)
            b.compute_pose_control(model, live, {}, **(kw | dict(feedforward=dict(zip(old.NAMES, np.full(25, 7.))))))
            e = object.__new__(cls)
            e._preparing, e.gear = False, self.jp.full(25, 100.)
            e._perturb_active = lambda ticks: self.jp.zeros_like(ticks)
            cache.task_started = True
            for tick in range(60):
                fraction = (0., 1., .4)[(tick//20) % 3]
                low, high = np.full(25, -5.606), np.full(25, -6.035)
                if fraction == 1.:
                    low[:] = np.nan  # Unselected invalid low cache must not enter either blend.
                raw = ((1.-fraction)*low if fraction < 1. else np.zeros(25))+(fraction*high if fraction > 0. else np.zeros(25))
                metrics = dict(controller_cached_low_Nm=self.jp.array(low)[None], controller_cached_high_Nm=self.jp.array(high)[None])
                state = S(support_fraction=self.jp.array([fraction]), ticks=self.jp.array([tick]),
                    stance=S(metrics=metrics, perturb_sign=self.jp.ones(1)))
                expected = e._feedforward(state)
                np.testing.assert_array_equal(np.asarray(expected), np.asarray(e._feedforward(state)))
                pre.time = live.time = 2.5+tick*.002
                b.compute_pose_control(model, live, {}, **(kw | dict(feedforward=dict(zip(old.NAMES, raw)))))
                np.testing.assert_allclose(records[-1]["applied_prior_Nm"], np.asarray(expected)[0], rtol=3e-6, atol=2e-6)
                np.testing.assert_array_equal(records[-1]["planned_prior_raw_Nm"], raw)
                self.assertFalse(hasattr(cache, "applied_prior"))

    def test_actual_GPU_pose_tracking_matches_fake_Native_normal_and_angular_jacobians(self):
        jp, jax = self.jp, self.jax
        namespace = dict(jp=jp, jax=jax)
        tree = ast.parse((ROOT/"src/boulder_v1/gpu_support.py").read_text())
        point_jacobian = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "point_jacobians")
        exec(compile(ast.Module(body=[point_jacobian], type_ignores=[]), "gpu_support.py", "exec"), namespace)
        cls = policy_tests.old.source_class("gpu_bilateral_shift_env_v2.py", "GpuBilateralShiftEnv", {"_foot_tracking"}, namespace)
        rng = np.random.default_rng(620)
        cdof = rng.normal(0., .15, (31, 6))
        ancestors = np.zeros((6, 31), bool)
        ancestors[4, :22], ancestors[5, :6], ancestors[5, 15:] = True, True, True
        root_com = np.array([.03, -.08, .6])
        normals = np.array([[.2, -.3, .9], [-.1, .4, .85]])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        cold_rotations = np.array([rotation([1., -2., 1.], .5), rotation([1., 2., -1.], -.4)])
        actual_rotations = np.array([r@rotation([1., 2., 3.], angle) for r, angle in zip(cold_rotations, (.0254, -.8))])
        positions = np.array([[-.2, .3, .4], [.3, .2, .5]])
        cold = positions+np.array([[.003, -.002, .001], [-.08, .06, -.001]])
        for task in ("redistribution", "unload"):
            for foot in (0, 1):
                for clearance in (0., .004):
                    with self.subTest(task=task, foot=foot, clearance=clearance):
                        model, live, records = old.Model(), old.Data(old.Model()), []
                        pre = deepcopy(live)
                        pre.qvel[:] = np.linspace(-.04, .05, 31)
                        live.qvel[:] = pre.qvel
                        pre.site = lambda name: S(id=2+int(name.startswith("right")), xpos=positions[int(name.startswith("right"))])
                        pre.geom = lambda name: S(xmat=actual_rotations[int(name.startswith("right"))].reshape(9))
                        def jacobian(m, d, jacp, jacr, point, body):
                            self.assertIs(d, pre)
                            if jacp is not None:
                                jacp[:] = (cdof[:, 3:]+np.cross(cdof[:, :3], point-root_com)).T*ancestors[body]
                            if jacr is not None:
                                jacr[:] = cdof[:, :3].T*ancestors[body]
                        original = S(mujoco=S(mj_jac=jacobian), Limb=old.Limb, fresh_data=lambda *args: pre,
                            compute_pose_control=lambda *args, **kw: S(feedforward=kw["feedforward"]),
                            canonical_geometry=lambda region: S(foot_surface_frame=S(normal=normals[int(region.startswith("right"))])))
                        cache = S(pre=None, cold=cold.copy(), cold_rotations=cold_rotations.copy(), foot=foot,
                            clearance=clearance, scene=S(start_configuration={l: l.value.lower() for l in old.Limb}, region=lambda name: name))
                        backend = n._tracking_backend(original, task, records, cache)
                        backend.fresh_data(model, live)
                        before = deepcopy(live)
                        kp, kd = gains()
                        backend.compute_pose_control(model, live, {}, kp=kp, kd=kd, feedforward=dict(zip(old.NAMES, np.full(25, 7.))))
                        e = object.__new__(cls)
                        e.nworld, e.task_goal, e._bilateral_ready, e._preparing = 1, task, True, False
                        e.orientation_damping = 2.
                        e.effector_bodies, e.effectors, e.effector_geoms = jp.arange(2, 6), jp.arange(4), jp.arange(4)
                        e.dof_ancestors, e.body_root_ids = jp.asarray(ancestors), jp.ones(6, int)
                        e.weight_shift_foot_points, e.weight_shift_foot_rotations = jp.array(cold)[None], jp.array(cold_rotations)[None]
                        e.weight_shift_region_support = jp.array([[0., -1., 0.], normals[0], [0., -1., 0.], normals[1]])
                        state = S(done=jp.array([False]), operational_abort=jp.array([False]), moving=jp.array([foot+2]),
                            source=jp.array([[0, 2, 1, 3]]), stance=S(start_index=jp.array([0]), metrics=dict(clearance_command_m=jp.array([clearance]))))
                        endpoint = S(site_xpos=jp.array(np.r_[np.zeros((2, 3)), positions])[None],
                            geom_xmat=jp.array(np.concatenate((np.tile(np.eye(3), (2, 1, 1)), actual_rotations)))[None],
                            cdof=jp.array(cdof)[None], subtree_com=jp.array(np.tile(root_com, (6, 1)))[None], qvel=jp.array(pre.qvel)[None])
                        expected = e._foot_tracking(state, endpoint)
                        for value, key in zip(expected, ("foot_tracking_motor_Nm", "tracking_force_N", "foot_tracking_error_m",
                                "orientation_moment_Nm", "angular_error_rad", "tangent_force_N")):
                            # GPU float32 point subtraction, amplified by the
                            # 3500/500 N/m gains, differs slightly from Native float64.
                            atol = 3e-7 if key in ("foot_tracking_error_m", "angular_error_rad") else 1e-5
                            np.testing.assert_allclose(records[0][key], np.asarray(value)[0], rtol=3e-6, atol=atol, err_msg=key)
                        np.testing.assert_array_equal(records[0]["tracking_generalized_Nm"][:6], 0.)
                        for key in ("qpos", "qvel", "qfrc_applied", "xfrc_applied", "qfrc_actuator"):
                            np.testing.assert_array_equal(getattr(live, key), getattr(before, key))


if __name__ == "__main__":
    unittest.main()
