"""Guarded pure IK/FK and TEST_ONLY sensor clocks, never native outcomes."""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco

# The harness must guard public/private entry points before importing tests.
_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries:
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards() before importing this test module")
GUARDS = _entries["mj_step"][1]

import numpy as np

from boulder_v1 import foot_planning as planning, foot_transfer as ft
from boulder_v1 import whole_body_motion as motion
from boulder_v1.contact_geometry import Frame
from boulder_v1.contact_ik import FootReferenceWorkspace, solve_foot_reference
from boulder_v1.geometry_preflight import GeometryPreflightResult, contact_pairs
from boulder_v1.schema import Limb
from boulder_v1.static_state import ReadinessEvidence, StaticReference, _integration_state
from boulder_v1.support import FootStatus
from tests import test_foot_planning as existing


def clear_geometry(*args, **kwargs):
    return GeometryPreflightResult(True, "CLEAR", "TEST_ONLY instantaneous geometry contract", (), None, {})


class FunctionalSamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, cls.scene, _, cls.seed = ft.make_foot_transfer_fixture()
        cls.pairs = contact_pairs(cls.model, cls.scene.start_configuration)

    @classmethod
    def tearDownClass(cls):
        del cls.model, cls.scene, cls.seed, cls.pairs

    def setUp(self):
        self.assertFalse(GUARDS.violations)

    def sample(self, limb=Limb.LEFT_FOOT, **kwargs):
        values = dict(measured_qpos=self.seed, q_ref=self.seed, qd_ref=np.zeros(self.model.nv),
                      limb=limb, desired_frame=existing.foot_frame(self.model, self.seed, limb),
                      nominal_pose=self.seed, dt=.002, allowed_pairs=self.pairs,
                      measured_time_s=1., reference_time_s=1.)
        values.update(kwargs)
        return planning.sample_world_foot_reference(self.model, **values)

    def test_defaults_validation_and_uniform_retiming(self):
        spec = planning.FootPathSpec()
        self.assertEqual((spec.tracking_mode, spec.root_translation_limit_m,
                          spec.root_rotation_limit_rad, spec.support_coverage), ("nominal", .02, .05, "sampled"))
        active = replace(spec, tracking_mode="measured_root", support_coverage="all")
        active.validate(.001)
        self.assertEqual(active.retimed(2.).root_translation_limit_m, .02)
        self.assertEqual(active.retimed(2.).tracking_mode, "measured_root")
        for name, value in (("tracking_mode", "servo"), ("support_coverage", "full"),
                            ("root_translation_limit_m", True), ("root_translation_limit_m", -.1),
                            ("root_rotation_limit_rad", math.nan)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                replace(spec, **{name: value}).validate(.002)

    def test_exact_nominal_fast_path_is_bitwise_and_does_not_solve_again(self):
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            for virtual in (False, True):
                reference = self.seed.copy()
                if virtual:
                    reference[0] += .04
                    mujoco.mju_quatIntegrate(reference[3:7], np.array((0., 0., .08)), 1.)
                with self.subTest(limb=limb, virtual=virtual), \
                        patch.object(planning, "solve_foot_reference", side_effect=AssertionError("resampled nominal")):
                    sample = self.sample(limb, q_ref=reference)
                self.assertTrue(sample.feasible, sample.reason)
                self.assertTrue(sample.metadata["nominal_fast_path"])
                self.assertEqual(np.asarray(sample.q_ref).tobytes(), reference.tobytes())
                self.assertEqual(sample.metadata["nominal_root_qpos"], tuple(self.seed[:7]))
                self.assertEqual(sample.metadata["generation_root_qpos"], tuple(self.seed[:7]))
                self.assertEqual(sample.metadata["generation_root_input_time_s"], 1.)
                self.assertEqual(sample.metadata["reference_target_time_s"], 1.002)
                self.assertEqual(sample.metadata["non_swing_reference_policy"], "nominal_continuous_knots")
                self.assertFalse(sample.metadata["measured_joints_adopted"])

    def test_both_feet_translation_and_rotation_track_world_or_reject_boundedly(self):
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            for kind in ("translation", "rotation"):
                measured = self.seed.copy()
                if kind == "translation":
                    measured[:3] += [.0001, -.0001, .00005]
                else:
                    mujoco.mju_quatIntegrate(measured[3:7], np.array((0., 0., .0001)), 1.)
                sample = self.sample(limb, measured_qpos=measured, dt=.1)
                self.assertTrue(sample.feasible, (limb, kind, sample.reason))
                target = existing.foot_frame(self.model, self.seed, limb)
                self.assertLess(np.linalg.norm(np.asarray(sample.shaped_frame.position) - target.position), 1e-7)
                np.testing.assert_allclose(sample.shaped_frame.rotation, target.rotation, atol=1e-7, rtol=0)
                self.assertFalse(sample.metadata["nominal_fast_path"])
                np.testing.assert_array_equal(np.asarray(sample.q_ref)[:7], self.seed[:7])
                self.assertLessEqual(np.max(np.abs(sample.qd_ref)), .5 + 1e-10)

    def test_native_interval_correction_rejects_instead_of_clipping(self):
        for dt in (.001, .002):
            measured = self.seed.copy()
            measured[2] += .001
            sample = self.sample(measured_qpos=measured, dt=dt)
            self.assertFalse(sample.feasible)
            self.assertEqual(sample.classification, "REFERENCE_TRACKING_INFEASIBLE")
            self.assertEqual(sample.failure["stage"], "reference")
            self.assertIn("0.5", sample.reason)
            self.assertEqual(sample.q_ref, ())

    def test_root_translation_and_rotation_limits_fail_before_ik(self):
        for kind in ("translation", "rotation"):
            measured, reference = self.seed.copy(), self.seed.copy()
            if kind == "translation":
                reference[0] += .04
                measured[0] += .03
            else:
                mujoco.mju_quatIntegrate(reference[3:7], np.array((0., 0., .08)), 1.)
                mujoco.mju_quatIntegrate(measured[3:7], np.array((0., 0., .06)), 1.)
            with patch.object(planning, "solve_foot_reference", side_effect=AssertionError("unbounded IK")):
                sample = self.sample(measured_qpos=measured, q_ref=reference)
            self.assertFalse(sample.feasible)
            self.assertEqual(sample.failure["stage"], "root_correction")

    def test_ik_seed_uses_reference_joints_and_only_measured_root(self):
        measured = self.seed.copy()
        measured[0] += 1e-6
        measured[int(self.model.joint("left_knee").qposadr[0])] += .01
        other = self.model.joint("right_knee")
        nominal, velocity = self.seed.copy(), np.zeros(self.model.nv)
        nominal[int(other.qposadr[0])] += .0002
        velocity[int(other.dofadr[0])] = .002
        original = planning.solve_foot_reference
        seeds = []

        def solve(model, seed, *args, **kwargs):
            seeds.append(np.array(seed))
            return original(model, seed, *args, **kwargs)

        with patch.object(planning, "solve_foot_reference", new=solve), \
                patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=clear_geometry):
            sample = self.sample(measured_qpos=measured, nominal_pose=nominal, qd_ref=velocity, dt=.1)
        self.assertTrue(sample.feasible, sample.reason)
        np.testing.assert_array_equal(seeds[0][:7], measured[:7])
        np.testing.assert_array_equal(seeds[0][7:], self.seed[7:])
        right = int(self.model.joint("right_knee").qposadr[0])
        self.assertEqual(sample.q_ref[right], nominal[right])
        self.assertAlmostEqual(sample.qd_ref[int(other.dofadr[0])], .002)

    def test_geometry_uses_measured_other_joints_not_reference_other_joints(self):
        measured = self.seed.copy()
        joint = self.model.joint("right_knee")
        other = int(joint.qposadr[0])
        measured[other] += .01
        nominal, velocity = self.seed.copy(), np.zeros(self.model.nv)
        nominal[other] += .0002
        velocity[int(joint.dofadr[0])] = .1
        seen = []

        def inspect(model, pose, pairs):
            seen.append(np.array(pose))
            return clear_geometry()

        with patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=inspect):
            sample = self.sample(measured_qpos=measured, nominal_pose=nominal, qd_ref=velocity)
        self.assertTrue(sample.feasible, sample.reason)
        self.assertEqual(seen[0][other], measured[other])
        self.assertEqual(sample.q_ref[other], nominal[other])
        self.assertIn("instantaneous predicted", sample.metadata["geometry_scope"])

    def test_geometry_rejection_returns_no_usable_reference(self):
        blocked = GeometryPreflightResult(False, "PENETRATION", "TEST_ONLY obstacle", (), -.01, {})
        with patch("boulder_v1.geometry_preflight.inspect_pose_geometry", return_value=blocked):
            sample = self.sample()
        self.assertFalse(sample.feasible)
        self.assertEqual(sample.failure["stage"], "geometry")
        self.assertEqual(sample.q_ref, ())

    def test_nonzero_swing_rate_survives_nominal_join_without_reset(self):
        q = int(self.model.joint("left_knee").qposadr[0])
        v = int(self.model.joint("left_knee").dofadr[0])
        nominal, velocity = self.seed.copy(), np.zeros(self.model.nv)
        nominal[q] += .0002
        velocity[v] = .1
        sample = self.sample(nominal_pose=nominal, qd_ref=velocity,
                             desired_frame=existing.foot_frame(self.model, nominal, Limb.LEFT_FOOT))
        self.assertTrue(sample.feasible, sample.reason)
        self.assertAlmostEqual(sample.qd_ref[v], .1)
        self.assertAlmostEqual(sample.q_ref[q] - self.seed[q], .0002)

    def test_non_swing_nominal_knots_progress_and_abrupt_changes_reject(self):
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            side = "right" if limb == Limb.LEFT_FOOT else "left"
            joint = self.model.joint(side + "_knee")
            q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
            for dt in (.001, .002):
                with self.subTest(limb=limb, dt=dt):
                    nominal, velocity = self.seed.copy(), np.zeros(self.model.nv)
                    velocity[v] = .099
                    nominal[q] += .1 * dt
                    reference = self.seed.copy()
                    reference[:3] += [.1, -.1, .05]
                    sample = self.sample(limb, q_ref=reference, qd_ref=velocity, nominal_pose=nominal, dt=dt)
                    self.assertTrue(sample.feasible, sample.reason)
                    self.assertAlmostEqual(sample.q_ref[q], nominal[q])
                    self.assertAlmostEqual(sample.qd_ref[v], .1)
                    self.assertNotEqual(sample.qd_ref[v], velocity[v])
                    np.testing.assert_array_equal(np.asarray(sample.q_ref)[:7], reference[:7])
                    following = nominal.copy()
                    following[q] += .101 * dt
                    next_sample = self.sample(limb, q_ref=sample.q_ref, qd_ref=sample.qd_ref,
                                              nominal_pose=following, dt=dt)
                    self.assertTrue(next_sample.feasible, next_sample.reason)
                    self.assertAlmostEqual(next_sample.qd_ref[v], .101)
                    self.assertGreater(next_sample.q_ref[q], sample.q_ref[q])
                    for delta in (0., .6 * dt):
                        abrupt = following.copy()
                        abrupt[q] += delta
                        rejected = self.sample(limb, q_ref=next_sample.q_ref, qd_ref=next_sample.qd_ref,
                                               nominal_pose=abrupt, dt=dt)
                        self.assertFalse(rejected.feasible)
                        self.assertEqual(rejected.failure["stage"], "reference")
                        self.assertIn("fixed 0.5 rad/s or 2 rad/s^2", rejected.reason)
                    velocity[v] = .001
                    stopped = self.sample(limb, qd_ref=velocity, dt=dt)
                    self.assertTrue(stopped.feasible, stopped.reason)
                    self.assertEqual(stopped.qd_ref[v], 0.)

    def test_desired_pose_and_braking_goal_rom_origins(self):
        joint = self.model.joint("left_knee")
        q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
        for origin in ("desired_pose", "braking_goal"):
            previous, wanted, velocity = self.seed.copy(), self.seed.copy(), np.zeros(self.model.nv)
            if origin == "desired_pose":
                wanted[q] = joint.range[1] + .001
            else:
                previous[q] = joint.range[1] - .001
                wanted[q] = previous[q] + .0002
                velocity[v] = .1
            with self.assertRaises(planning.FootReferenceROMError) as caught:
                planning.foot_reference_goal(self.model, wanted, previous, velocity, .002)
            evidence = caught.exception.metadata
            self.assertEqual(evidence["origin"], origin)
            self.assertEqual(evidence["joint"], "left_knee")
            self.assertEqual(evidence["bounds_rad"], tuple(joint.range))
            self.assertEqual(evidence["desired_rad"], wanted[q])
            self.assertEqual(evidence["incoming_rate_rad_s"], velocity[v])
            self.assertIn("ROM", str(caught.exception))
            if origin == "braking_goal":
                self.assertGreater(evidence["stopping_goal_rad"], joint.range[1])

    def test_plan_retains_structured_rom_failure(self):
        error = planning.FootReferenceROMError("Reference pose violates compiled ROM: left_knee",
                                               {"origin": "braking_goal", "joint": "left_knee"})
        begin = existing.foot_frame(self.model, self.seed, Limb.LEFT_FOOT)
        with patch.object(planning, "foot_reference_goal", side_effect=error):
            plan = planning.plan_foot_path(self.model, self.seed, Limb.LEFT_FOOT, begin, begin,
                                          planning.FootPathSpec(), dt=.02)
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.metadata["reference_failure"]["origin"], "braking_goal")

    def test_samples_and_inputs_are_immutable_and_workspace_equivalent(self):
        measured = self.seed.copy()
        measured[0] += .0001
        before = measured.tobytes(), self.seed.tobytes()
        compiled = np.empty(mujoco.mj_sizeModel(self.model), dtype=np.uint8)
        mujoco.mj_saveModel(self.model, buffer=compiled)
        sample = self.sample(measured_qpos=measured, dt=.1)
        reused = self.sample(measured_qpos=measured, dt=.1, workspace=FootReferenceWorkspace(self.model))
        self.assertEqual(sample, reused)
        self.assertTrue(sample.feasible, sample.reason)
        self.assertEqual(before, (measured.tobytes(), self.seed.tobytes()))
        after = np.empty_like(compiled)
        mujoco.mj_saveModel(self.model, buffer=after)
        np.testing.assert_array_equal(compiled, after)
        with self.assertRaises(FrozenInstanceError):
            sample.feasible = False
        with self.assertRaises(TypeError):
            sample.metadata["root_adopted"] = True
        self.assertFalse(GUARDS.violations)

    def test_one_ms_smooth_ten_mm_rise_refines_ik_not_reference_bounds(self):
        model, data, _, _, seed = ft.make_foot_transfer_fixture(.001)
        begin = existing.foot_frame(model, seed, Limb.LEFT_FOOT)
        qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        trajectories = []
        for tolerance in (1e-7, planning.MEASURED_ROOT_IK_TOLERANCE):
            workspace = FootReferenceWorkspace(model)
            current, poses, residuals = seed.copy(), [seed.copy()], []
            for tick in range(1, 2001):
                blend, _ = ft.minimum_jerk(tick * .001, 2.)
                target = replace(begin, position=tuple(np.asarray(begin.position) + .01 * blend * np.asarray(begin.normal)))
                result = solve_foot_reference(model, current, Limb.LEFT_FOOT, target,
                                              tolerance=tolerance, workspace=workspace)
                self.assertTrue(result.converged, result.reason)
                current = np.asarray(result.qpos)
                poses.append(current.copy())
                residuals.append(result.position_error)
            poses = np.asarray(poses)
            rates = np.diff(poses[:, qi], axis=0) / .001
            acceleration = np.diff(np.vstack((np.zeros(len(qi)), rates, np.zeros(len(qi)))), axis=0) / .001
            trajectories.append((poses, rates, acceleration))
            self.assertLessEqual(max(residuals), tolerance)
            np.testing.assert_array_equal(poses[:, :7], np.tile(seed[:7], (len(poses), 1)))
        coarse, precise = trajectories
        self.assertGreater(np.max(np.abs(coarse[2])), 2.)
        self.assertLess(np.max(np.abs(precise[2])), .3)
        self.assertLess(np.max(np.abs(precise[2])), .1 * np.max(np.abs(coarse[2])))
        self.assertAlmostEqual(float(np.max(np.abs(coarse[1]))), float(np.max(np.abs(precise[1]))), delta=1e-6)
        index, _ = np.unravel_index(np.argmax(np.abs(coarse[2])), coarse[2].shape)
        velocity = np.zeros(model.nv)
        velocity[vi] = coarse[1][index - 1] if index else 0.
        with self.assertRaisesRegex(ValueError, "fixed 0.5 rad/s or 2 rad/s"):
            planning.foot_reference_goal(model, coarse[0][index + 1], coarse[0][index], velocity, .001)
        previous, velocity = seed.copy(), np.zeros(model.nv)
        for wanted in precise[0][1:]:
            _, shaped, velocity = planning.foot_reference_goal(model, wanted, previous, velocity, .001)
            np.testing.assert_allclose(shaped[qi], wanted[qi], atol=1e-10, rtol=0)
            self.assertLessEqual(np.max(np.abs(velocity[vi])), .5 + 1e-10)
            previous = shaped
        planning.foot_reference_goal(model, previous, previous, velocity, .001)
        self.assertEqual(float(data.time), 0.)

    def test_mode_specific_planning_precision_preserves_legacy_default(self):
        seen = []

        def solve(model, pose, limb, frame, **kwargs):
            seen.append(kwargs)
            tolerance = kwargs.get("tolerance", 1e-7)
            return existing.HandReferenceResult(tuple(pose), True, 2, .5 * tolerance, .25 * tolerance,
                                                1., "TEST_ONLY precision forwarding, not geometric evidence")

        begin = existing.foot_frame(self.model, self.seed, Limb.LEFT_FOOT)
        for mode in ("nominal", "measured_root"):
            seen.clear()
            spec = planning.FootPathSpec(lift_s=.08, separation_s=.02, reach_s=.08, bridge_s=.04,
                                         tracking_mode=mode)
            with patch.object(planning, "solve_foot_reference", new=solve), \
                    patch("boulder_v1.geometry_preflight.inspect_path_geometry", new=existing.geometry_stub):
                plan = planning.plan_foot_path(self.model, self.seed, Limb.LEFT_FOOT, begin, begin, spec, dt=.01)
            self.assertTrue(plan.feasible, plan.reason)
            tolerance = 1e-10 if mode == "measured_root" else 1e-7
            self.assertTrue(all(options.get("tolerance", 1e-7) == tolerance for options in seen))
            if mode == "nominal":
                self.assertTrue(all("tolerance" not in options for options in seen))
            self.assertEqual(plan.metadata["ik_tolerance"], tolerance)
            self.assertEqual(plan.metadata["ik_calls"], len(seen))
            self.assertEqual(plan.metadata["ik_iterations_total"], 2 * len(seen))
            self.assertEqual(plan.metadata["ik_iterations_max"], 2)
            self.assertEqual(plan.metadata["ik_position_error_max_m"], .5 * tolerance)
            self.assertEqual(plan.metadata["ik_orientation_error_max_rad"], .25 * tolerance)
            self.assertEqual(plan.metadata["ik_last_result"]["phase"], "reach")
            self.assertEqual(plan.metadata["limits"], {"speed_rad_s": .5, "acceleration_rad_s2": 2.})

    def test_runtime_ik_precision_matches_metadata_and_is_not_capture_tolerance(self):
        measured = self.seed.copy()
        measured[0] += .0001
        original, seen = planning.solve_foot_reference, []

        def solve(*args, **kwargs):
            seen.append(kwargs["tolerance"])
            return original(*args, **kwargs)

        with patch.object(planning, "solve_foot_reference", new=solve):
            for options, tolerance in (({}, 1e-10), ({"ik_tolerance": 1e-9}, 1e-9)):
                sample = self.sample(measured_qpos=measured, dt=.1, **options)
                self.assertTrue(sample.feasible, sample.reason)
                self.assertEqual(sample.metadata["ik_tolerance"], tolerance)
                self.assertEqual(sample.metadata["ik_source_kind"], "measured_root_ik")
                self.assertGreater(sample.metadata["ik_iterations"], 0)
                self.assertLessEqual(sample.metadata["ik_position_error_m"], tolerance)
                self.assertLessEqual(sample.metadata["ik_orientation_error_rad"], tolerance)
                np.testing.assert_array_equal(np.asarray(sample.q_ref)[:7], self.seed[:7])
        self.assertEqual(seen, [1e-10, 1e-9])
        for invalid in (0., -1., True, math.inf, math.nan, None):
            sample = self.sample(ik_tolerance=invalid)
            self.assertFalse(sample.feasible)
            self.assertEqual(sample.failure["stage"], "input")
            self.assertEqual(sample.q_ref, ())


class FunctionalSupportCoverageTests(unittest.TestCase):
    def plan(self):
        return planning.FootPathPlan(True, "KINEMATICALLY_FEASIBLE", "TEST_ONLY pose markers",
            tuple((float(i),) for i in range(40)), tuple((float(i),) for i in range(40, 80)),
            tuple((float(i),) for i in range(80, 120)), (), (), (), {"initial_reference_qpos": (-1.,)})

    def test_all_streams_initial_and_every_phase_pose_in_order(self):
        seen, budgets = [], []

        def check(pose):
            seen.append(pose[0])
            return {"root_balance_residual": 0.}

        report = planning.assess_foot_path_support(self.plan(), check, "all", budget_check=lambda: budgets.append(1))
        self.assertEqual(seen, list(map(float, range(-1, 120))))
        self.assertEqual((report["samples_checked"], report["total_poses"], len(budgets)), (121, 121, 121))
        self.assertEqual(report["coverage"], "all")
        self.assertTrue(report["coverage_complete"])
        self.assertFalse(report["future_fatigue_verified"] or report["native_execution"])

    def test_default_64_is_not_reclassified_as_all(self):
        report = planning.assess_foot_path_support(self.plan(), lambda pose: {"root_balance_residual": 0.})
        self.assertEqual(report["samples_checked"], 64)
        self.assertEqual(report["coverage"], "sampled")
        self.assertFalse(report["coverage_complete"])

    def test_budget_cancellation_stops_before_next_checker_and_propagates(self):
        seen = []

        def budget():
            if len(seen) == 3:
                raise RuntimeError("TEST_ONLY cooperative budget stop")

        with self.assertRaisesRegex(RuntimeError, "budget stop"):
            planning.assess_foot_path_support(self.plan(),
                lambda pose: seen.append(pose) or {"root_balance_residual": 0.}, "all", budget_check=budget)
        self.assertEqual(len(seen), 3)

    def test_all_detects_failure_that_sampled_coverage_does_not_visit(self):
        plan = self.plan()
        sampled = planning.assess_foot_path_support(plan, lambda pose: {"root_balance_residual": 0.})
        missed = next(i for i in range(121) if i not in sampled["selected_indices"])

        def check(pose):
            if pose[0] == missed - 1:
                raise ValueError("TEST_ONLY omitted pose capacity")
            return {"root_balance_residual": 0.}

        report = planning.assess_foot_path_support(plan, check, "all")
        self.assertFalse(report["feasible"] or report["coverage_complete"])
        self.assertEqual(report["failure"]["path_index"], missed)

    def test_invalid_coverage_and_callback_are_atomic(self):
        for coverage, callback in (("full", None), (65, None), (True, None), ("all", object())):
            with self.assertRaises(ValueError):
                planning.assess_foot_path_support(self.plan(), lambda pose: self.fail("called"),
                                                 coverage, budget_check=callback)


class FunctionalExecutionTests(unittest.TestCase):
    """All states/contacts below are synthetic; fake clock never integrates."""

    def setUp(self):
        self.h = existing.FootPathExecutionTests("runTest")
        self.h.setUp()
        self.request = replace(self.h.request, unload_s=.008, load_s=.12,
            path=replace(self.h.spec, tracking_mode="measured_root", support_coverage="all"))
        self.release_tick, self.touch_tick = 5, None
        self.source_force = 4.
        self.sampler_calls, self.geometry_permissions = [], []
        original_feet = self.h.feet

        def feet():
            result = original_feet()
            if not self.h.moving_gone and self.h.tick >= 2:
                foot = result[Limb.LEFT_FOOT]
                result[Limb.LEFT_FOOT] = replace(foot, normal_force=self.source_force,
                    supporting=self.source_force > 5., status=FootStatus.CONTACTING,
                    contacts=tuple(replace(c, normal_force=self.source_force) for c in foot.contacts))
            if self.touch_tick is not None and self.h.tick >= self.touch_tick:
                stance = result[Limb.RIGHT_FOOT]
                contact = replace(stance.contacts[0], shoe_geom="left_foot_geom", region_id="foot_target",
                                  surface_geom="geom_foot_target")
                result[Limb.LEFT_FOOT] = replace(stance, contacts=(contact,), support_regions=("foot_target",),
                                               support_surfaces=("geom_foot_target",))
            return result

        self.h.feet = feet

    def clock(self, model, data):
        self.h.tick += 1
        data.time += model.opt.timestep
        self.h.moving_gone = self.h.tick >= self.release_tick

    def patches(self, stack):
        self.h.patches(stack, self.h.plan, clock=True)
        stack.enter_context(patch.object(mujoco, "mj_step", new=self.clock))
        stack.enter_context(patch.object(ft, "solve_contact_pose", return_value=SimpleNamespace(
            admitted=False, reason="TEST_ONLY stop after reference/load protocol; no physical success")))
        original = planning.sample_world_foot_reference

        def sample(*args, **kwargs):
            self.sampler_calls.append((args, kwargs))
            return original(*args, **kwargs)

        def inspect(model, pose, allowed_pairs):
            self.geometry_permissions.append(tuple(allowed_pairs))
            return clear_geometry()

        stack.enter_context(patch.object(ft, "sample_world_foot_reference", new=sample))
        stack.enter_context(patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=inspect))

    def run_fake(self, **kwargs):
        with ExitStack() as stack:
            self.patches(stack)
            return ft.execute_foot_transfer(*self.h.args, self.request, **kwargs)

    def use_virtual_reference(self):
        virtual = np.asarray(self.h.reference.qpos).copy()
        virtual[0] += .04
        mujoco.mju_quatIntegrate(virtual[3:7], np.array((0., 0., .08)), 1.)
        self.h.reference = replace(self.h.reference, qpos=tuple(virtual))
        self.h.args = (*self.h.args[:4], self.h.reference, self.h.manager)
        original = self.h.plan

        def plan(model, seed, *args, **kwargs):
            nominal = np.asarray(seed).copy()
            if "measured_qpos" in kwargs:
                nominal[:7] = kwargs["measured_qpos"][:7]
            return original(model, nominal, *args, **kwargs)

        self.h.plan = plan
        return virtual

    def source_contact_after(self, tick, *, normal_force=0., measurement_valid=True):
        original = self.h.feet

        def feet():
            values = original()
            if self.h.tick >= tick and not self.h.moving_gone:
                foot = values[Limb.LEFT_FOOT]
                records = tuple(replace(c, normal_force=normal_force, admissible=False,
                    force_world=(0., 0., normal_force)) for c in foot.contacts)
                values[Limb.LEFT_FOOT] = replace(foot, contacts=records, contacting=True,
                    supporting=False, normal_force=normal_force, status=FootStatus.CONTACTING,
                    support_surfaces=(), support_regions=(), measurement_valid=measurement_valid)
            return values

        self.h.feet = feet

    def test_every_world_phase_uses_generation_root_and_preserves_virtual_reference(self):
        virtual = self.use_virtual_reference()
        self.touch_tick = 26
        before = self.h.data.qpos.copy()
        load_root = before[:7].copy()
        load_root[0] += 1e-6
        original_clock, original_sample = self.clock, planning.sample_world_foot_reference
        records = []

        def clock(model, data):
            original_clock(model, data)
            if self.h.tick == 26:
                data.qpos[:7] = load_root  # TEST_ONLY endpoint input, not integration.

        def sample(*args, **kwargs):
            state, reference = self.h.data.qpos.copy(), np.array(args[2])
            nominal = np.array(args[6])
            result = original_sample(*args, **kwargs)
            np.testing.assert_array_equal(self.h.data.qpos, state)
            np.testing.assert_array_equal(args[2], reference)
            records.append((self.h.tick + 1, nominal, result))
            return result

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(mujoco, "mj_step", new=clock))
            stack.enter_context(patch.object(ft, "sample_world_foot_reference", new=sample))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertIsNotNone(result["load_complete_time_s"], result["reason"])
        rows = {row["steps"]: row for row in result["samples"]}
        self.assertEqual({rows[step]["phase"] for step, _, _ in records},
                         {"LIFT", "THREE_POINT", "REACH", "LANDING", "LOAD"})
        for step, nominal, sampled in records:
            row = rows[step]
            with self.subTest(phase=row["phase"], step=step):
                anchor = load_root if row["phase"] == "LOAD" else before[:7]
                self.assertTrue(sampled.feasible, sampled.reason)
                self.assertTrue(sampled.metadata["nominal_fast_path"])
                np.testing.assert_array_equal(nominal[:7], anchor)
                np.testing.assert_array_equal(np.asarray(sampled.q_ref)[:7], virtual[:7])
                np.testing.assert_array_equal(sampled.metadata["nominal_root_qpos"], anchor)
                np.testing.assert_array_equal(sampled.metadata["generation_root_qpos"], anchor)
                generation = row["path_tracking"]["reference_generation"]
                self.assertAlmostEqual(generation["generation_root_input_time_s"], row["time_s"] - .002)
                self.assertEqual(row["path_tracking"]["endpoint_root_input_time_s"], row["time_s"])
        for row in result["samples"]:
            np.testing.assert_array_equal(np.asarray(row["q_ref"])[:7], virtual[:7])
        expected = before.copy()
        expected[:7] = load_root
        np.testing.assert_array_equal(self.h.data.qpos, expected)
        self.assertFalse(result["success"] or GUARDS.violations)

    def test_world_phase_drift_is_bounded_against_plan_not_virtual_reference(self):
        for phase, drift_step in (("LIFT", 6), ("THREE_POINT", 15), ("REACH", 17),
                                  ("LANDING", 26), ("LOAD", 27)):
            with self.subTest(phase=phase):
                self.setUp()
                virtual = self.use_virtual_reference()
                self.touch_tick = 26 if phase == "LOAD" else None
                original_clock = self.clock

                def clock(model, data):
                    original_clock(model, data)
                    if self.h.tick == drift_step:
                        data.qpos[0] += .03  # TEST_ONLY drift after generation.

                with ExitStack() as stack:
                    self.patches(stack)
                    stack.enter_context(patch.object(mujoco, "mj_step", new=clock))
                    result = ft.execute_foot_transfer(*self.h.args, self.request)
                self.assertEqual(result["status"], "REFERENCE_TRACKING_INFEASIBLE", result["reason"])
                self.assertEqual(result["steps"], drift_step)
                self.assertEqual(result["tracking_failure"]["stage"], "root_correction")
                self.assertEqual(result["tracking_failure"]["phase"], phase)
                np.testing.assert_array_equal(np.asarray(result["terminal_observation"]["q_ref"])[:7], virtual[:7])
                self.assertFalse(GUARDS.violations)

    def test_measured_unload_gate_rejects_more_than_five_newtons(self):
        self.source_force, self.release_tick = 5.001, 1000
        result = self.run_fake()
        self.assertEqual(result["status"], "SOURCE_PHASE_FAILURE", result["reason"])
        self.assertNotIn("LIFT", result["phases"])
        gate = next(e for e in result["events"] if e.get("event") == "UNLOAD_GATE")
        self.assertFalse(gate["passed"])
        self.assertAlmostEqual(gate["own_source_normal_force_N"], 5.001)

    def test_zero_weight_needs_no_point_for_contacting_zero_force_source(self):
        self.release_tick = 1000
        self.source_contact_after(4)
        calls = []

        def estimate(model, scene, profile, pose, contacts, **kwargs):
            if self.h.tick >= 4:
                calls.append(len(contacts))
                self.assertNotIn(Limb.LEFT_FOOT, kwargs["foot_points"])
            return {"torques_Nm": dict.fromkeys(self.h.names, 0.), "root_balance_residual": 0.}

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "estimate_support_torques", new=estimate))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertTrue(calls)
        self.assertEqual(set(calls), {3})
        last = [row for row in result["samples"] if row["phase"] == "UNLOAD"][-1]
        self.assertEqual(last["load_intent"]["requested_moving_weight"], 0.)
        self.assertEqual(last["load_intent"]["estimated_moving_normal_force_N"], 0.)
        self.assertTrue(last["feet"]["LEFT_FOOT"]["contacting"])
        self.assertFalse(last["feet"]["LEFT_FOOT"]["contacts"][0]["admissible"])
        self.assertEqual(last["source_contact"]["normal_force_N"], 0.)
        self.assertFalse(last["released"] or result["released"])
        self.assertIsNone(result["release"])
        self.assertTrue(next(e["passed"] for e in result["events"] if e.get("event") == "UNLOAD_GATE"))
        self.assertEqual(result["status"], "CONTACT_LOSS")
        self.assertIn("did not physically separate", result["reason"])

    def test_unloaded_source_uses_three_points_before_requested_weight_reaches_zero(self):
        self.release_tick = 1000
        self.source_contact_after(2)
        calls = []

        def estimate(model, scene, profile, pose, contacts, **kwargs):
            if self.h.tick >= 2:
                calls.append(len(contacts))
                self.assertNotIn(Limb.LEFT_FOOT, kwargs["foot_points"])
            return {"torques_Nm": dict.fromkeys(self.h.names, 0.), "root_balance_residual": 0.}

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "estimate_support_torques", new=estimate))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertTrue(calls)
        self.assertEqual(set(calls), {3})
        unloaded = [row for row in result["samples"] if row["phase"] == "UNLOAD"
                    and row["load_intent"]["observed_moving_own_normal_force_N"] == 0.]
        self.assertTrue(any(row["load_intent"]["requested_moving_weight"] > 0. for row in unloaded))
        for row in unloaded:
            self.assertEqual(row["load_intent"]["moving_weight"], 0.)
            self.assertEqual(row["load_intent"]["estimated_moving_normal_force_N"], 0.)
            self.assertTrue(row["feet"]["LEFT_FOOT"]["contacting"])
            self.assertFalse(row["released"])
        self.assertIsNone(result["release"])
        self.assertTrue(next(e["passed"] for e in result["events"] if e.get("event") == "UNLOAD_GATE"))

    def test_zero_weight_does_not_waive_loaded_or_invalid_source_guard(self):
        for force, valid in ((.1, True), (-.1, False)):
            with self.subTest(force=force):
                self.setUp()
                self.release_tick = 1000
                original_jerk, original_feet = ft.minimum_jerk, self.h.feet
                enabled = False

                def jerk(time, duration):
                    nonlocal enabled
                    if time == duration == self.request.unload_s:
                        enabled = True
                    return original_jerk(time, duration)

                def feet():
                    values = original_feet()
                    if enabled:
                        foot = values[Limb.LEFT_FOOT]
                        values[Limb.LEFT_FOOT] = replace(foot, normal_force=force, measurement_valid=valid,
                            contacts=tuple(replace(c, normal_force=force, admissible=False) for c in foot.contacts))
                    return values

                self.h.feet = feet
                with ExitStack() as stack:
                    self.patches(stack)
                    stack.enter_context(patch.object(ft, "minimum_jerk", new=jerk))
                    result = ft.execute_foot_transfer(*self.h.args, self.request)
                self.assertEqual(result["status"], "CONTACT_LOSS", result["reason"])
                self.assertEqual(result["steps"], 4)
                self.assertEqual(result["guard_failure"]["force_epoch"], "pre_command_endpoint")
                self.assertFalse(result["released"])

    def test_unload_gate_counts_only_own_source_not_foreign_compression(self):
        feet = self.h.feet

        def foreign():
            values = feet()
            if self.h.tick >= 2:
                moving = values[Limb.LEFT_FOOT]
                if moving.contacts:
                    extra = replace(moving.contacts[0], surface_geom="geom_foreign", normal_force=20.)
                    values[Limb.LEFT_FOOT] = replace(moving, normal_force=24., contacts=(*moving.contacts, extra))
            return values

        self.h.feet = foreign
        self.release_tick = 1000
        result = self.run_fake()
        gate = next(e for e in result["events"] if e.get("event") == "UNLOAD_GATE")
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["own_source_normal_force_N"], 4.)
        self.assertNotEqual(result["status"], "SOURCE_PHASE_FAILURE")

    def test_late_unload_separation_is_latched_without_distance_threshold(self):
        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(mujoco, "mj_geomDistance", return_value=0.))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertTrue(result["released"])
        self.assertEqual(result["release"]["source_phase"], "UNLOAD")
        self.assertEqual(result["release"]["signed_source_geom_distance_m"], 0.)
        self.assertGreaterEqual(result["release"]["load_transfer_fraction"], .95)
        self.assertFalse(result["success"])

    def test_early_unload_separation_fails_and_does_not_launch(self):
        self.release_tick = 4
        result = self.run_fake()
        self.assertEqual(result["status"], "SOURCE_PHASE_FAILURE", result["reason"])
        self.assertFalse(result["released"])
        self.assertNotIn("LIFT", result["phases"])

    def test_release_window_is_load_transfer_progress_not_elapsed_fraction(self):
        for tick, allowed in ((17, False), (18, True)):
            with self.subTest(release_tick=tick):
                self.setUp()
                self.request = replace(self.request, unload_s=.04)
                self.release_tick = tick
                result = self.run_fake()
                fraction = (tick - 1) * .002 / self.request.unload_s
                blend, _ = ft.minimum_jerk(fraction, 1.)
                self.assertLess(fraction, .95)
                self.assertEqual(result["released"], allowed)
                evidence = result["release"] if allowed else result["source_phase_failure"]
                self.assertAlmostEqual(evidence["load_transfer_fraction"], blend)
                self.assertNotIn("unload_fraction", evidence)
                if not allowed:
                    self.assertEqual(result["status"], "SOURCE_PHASE_FAILURE")
                    self.assertLess(blend, .95)
                contract = result["source_phase_contract"]
                self.assertEqual(contract["late_unload_min_load_transfer_fraction"], .95)
                self.assertIn("not elapsed-time", contract["load_transfer_fraction_scope"])

    def test_source_stabilize_absence_fails_before_any_more_commands(self):
        self.release_tick = 1
        result = self.run_fake()
        self.assertEqual(result["status"], "SOURCE_PHASE_FAILURE", result["reason"])
        self.assertEqual(result["steps"], 1)

    def test_preflight_absence_retains_source_phase_failure_with_zero_commands(self):
        self.h.moving_gone = True
        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "compute_pose_control", side_effect=AssertionError("commanded")))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertEqual(result["status"], "SOURCE_PHASE_FAILURE", result["reason"])
        self.assertEqual(result["steps"], 0)
        self.assertFalse(result["released"])

    def test_recontact_in_unload_after_release_is_immediate_contact_loss(self):
        self.request = replace(self.request, unload_s=.04)

        def bounce(model, data):
            self.h.tick += 1
            data.time += model.opt.timestep
            self.h.moving_gone = self.h.tick == 18

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(mujoco, "mj_step", new=bounce))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertTrue(result["released"], result["reason"])
        self.assertEqual(result["status"], "CONTACT_LOSS")
        self.assertNotIn("LIFT", result["phases"])
        self.assertEqual(result["guard_failure"]["source_contact"]["contact_count"], 1)

    def test_actual_release_revokes_source_geometry_permission_immediately(self):
        result = self.run_fake()
        self.assertTrue(result["released"])
        self.assertTrue(self.geometry_permissions)
        self.assertTrue(all(("left_foot_geom", "geom_left_foot") not in pairs
                            for pairs in self.geometry_permissions))
        self.assertTrue(all(p["support"]["coverage"] == "all" for p in result["path_plans"]))

    def test_lift_release_revokes_permission_before_nominal_bridge_end(self):
        self.release_tick = 7
        result = self.run_fake()
        self.assertTrue(result["released"], result["reason"])
        pair = ("left_foot_geom", "geom_left_foot")
        self.assertIn(pair, self.geometry_permissions[0])
        self.assertIn(pair, self.geometry_permissions[1])
        self.assertTrue(all(pair not in pairs for pairs in self.geometry_permissions[2:]))

    def test_invalid_measurement_never_fabricates_separation(self):
        feet = self.h.feet

        def invalid():
            values = feet()
            if self.h.tick >= 1:
                values[Limb.LEFT_FOOT] = replace(values[Limb.LEFT_FOOT], contacts=(), normal_force=0.,
                                                measurement_valid=False)
            return values

        self.h.feet = invalid
        result = self.run_fake()
        self.assertEqual(result["status"], "CONTACT_LOSS", result["reason"])
        self.assertFalse(result["released"])
        self.assertIsNone(result["release"])

    def test_late_unload_absent_fourth_point_uses_three_only_after_release(self):
        self.request = replace(self.request, unload_s=.04)
        self.release_tick = 18
        seen = []

        def estimate(model, scene, profile, pose, contacts, **kwargs):
            if self.h.tick >= 18 and self.h.tick <= 20:
                seen.append(len(contacts))
            return {"torques_Nm": dict.fromkeys(self.h.names, 0.), "root_balance_residual": 0.}

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "estimate_support_torques", new=estimate))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertTrue(result["released"], result["reason"])
        self.assertTrue(seen)
        self.assertEqual(set(seen), {3})
        self.assertGreaterEqual(result["release"]["load_transfer_fraction"], .95)
        self.assertLess(result["release"]["load_transfer_fraction"], 1.)
        remaining = [row["load_intent"] for row in result["samples"]
                     if row["phase"] == "UNLOAD" and row["steps"] > result["release"]["step"]]
        self.assertTrue(remaining)
        self.assertTrue(all(intent["moving_weight"] == 0. for intent in remaining))
        self.assertTrue(any(intent["requested_moving_weight"] > 0. for intent in remaining))

    def test_source_recontact_during_load_is_not_permitted_by_target_contact(self):
        self.touch_tick = 26
        feet = self.h.feet

        def recontact():
            values = feet()
            if self.h.tick >= 28:
                moving = values[Limb.LEFT_FOOT]
                source = replace(moving.contacts[0], surface_geom="geom_left_foot", normal_force=1.)
                values[Limb.LEFT_FOOT] = replace(moving, contacts=(*moving.contacts, source))
            return values

        self.h.feet = recontact
        result = self.run_fake()
        self.assertEqual(result["status"], "CONTACT_LOSS", result["reason"])
        self.assertEqual(result["steps"], 28)
        self.assertIn("LOAD", result["phases"])

    def test_same_epoch_unload_estimates_and_observed_load_are_distinct(self):
        calls = []
        self.h.manager._capacity_kwargs = lambda contacts: {"grip_capacities": {
            l: 800. - self.h.tick for l in contacts if l.is_hand}}

        def estimate(model, scene, profile, pose, contacts, **kwargs):
            calls.append((float(self.h.data.time), np.array(pose), len(contacts), dict(kwargs["grip_capacities"])))
            return {"torques_Nm": dict.fromkeys(self.h.names, 0.), "root_balance_residual": 0.,
                    "forces_world_N": [[0., 0., 100.]] * len(contacts)}

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "estimate_support_torques", new=estimate))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        at_epoch = [c for c in calls if c[0] == .004]
        self.assertEqual({c[2] for c in at_epoch}, {3, 4})
        self.assertTrue(all(c[3] == at_epoch[0][3] for c in at_epoch))
        self.assertTrue(all(np.array_equal(c[1], at_epoch[0][1]) for c in at_epoch))
        final_unload = [c for c in calls if c[0] == .008]
        self.assertEqual([c[2] for c in final_unload], [3])
        intent = next(s["load_intent"] for s in result["samples"]
                      if s["phase"] == "UNLOAD" and s["load_intent"]["source_epoch_time_s"] == .004)
        self.assertEqual(intent["source_epoch_time_s"], intent["capacity_epoch_time_s"])
        self.assertNotEqual(intent["estimated_moving_normal_force_N"], intent["observed_moving_own_normal_force_N"])

    def test_generation_and_endpoint_root_tracking_have_separate_epochs(self):
        clock = self.clock

        def drift(model, data):
            clock(model, data)
            if self.h.tick == 6:
                data.qpos[0] += .001

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(mujoco, "mj_step", new=drift))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        row = next(s for s in result["samples"] if s["steps"] == 6)
        trace = row["path_tracking"]
        self.assertLess(trace["generation_root_tracking_error_m"], 1e-7)
        self.assertAlmostEqual(trace["endpoint_root_tracking_error_m"], .001)
        self.assertLess(trace["reference_generation"]["generation_root_input_time_s"],
                        trace["endpoint_root_input_time_s"])
        self.assertEqual(result["status"], "REFERENCE_TRACKING_INFEASIBLE")

    def test_early_touchdown_load_uses_incoming_reference_and_rate_history(self):
        self.touch_tick = 26
        original = planning.sample_world_foot_reference
        recorded = []
        q = int(self.h.model.joint("left_knee").qposadr[0])
        v = int(self.h.model.joint("left_knee").dofadr[0])
        other_q = int(self.h.model.joint("right_knee").qposadr[0])
        other_v = int(self.h.model.joint("right_knee").dofadr[0])

        def sample(*args, **kwargs):
            result = original(*args, **kwargs)
            if self.h.tick == 25 and result.feasible:
                pose, rate = np.asarray(result.q_ref).copy(), np.asarray(result.qd_ref).copy()
                pose[[q, other_q]] += .000002
                rate[[v, other_v]] = .001
                result = replace(result, q_ref=tuple(pose), qd_ref=tuple(rate))
            if self.h.tick == 26:
                recorded.append((np.array(args[2]), np.array(args[3]), np.array(args[6])))
            return result

        before = self.h.data.qpos.copy()
        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "sample_world_foot_reference", new=sample))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertIsNotNone(result["touchdown"], result["reason"])
        self.assertEqual(len(recorded), 1)
        incoming, rates, nominal = recorded[0]
        self.assertAlmostEqual(incoming[q] - before[q], .000002)
        self.assertAlmostEqual(rates[v], .001)
        self.assertGreater(nominal[q], incoming[q])
        self.assertAlmostEqual(incoming[other_q] - before[other_q], .000002)
        self.assertAlmostEqual(rates[other_v], .001)
        self.assertGreater(nominal[other_q], incoming[other_q])
        load_rows = [row for row in result["samples"] if row["phase"] == "LOAD"]
        self.assertGreater(load_rows[0]["q_ref"][other_q], incoming[other_q])
        self.assertGreater(load_rows[0]["qd_ref"][other_v], 0.)
        self.assertAlmostEqual(load_rows[-1]["q_ref"][other_q], incoming[other_q])
        self.assertLess(abs(load_rows[-1]["qd_ref"][other_v]), .004)
        self.assertIn("LOAD_COMPLETE", [e.get("event") for e in result["events"]])
        self.assertFalse(result["success"])
        np.testing.assert_array_equal(self.h.data.qpos, before)

    def test_load_estimates_share_epoch_and_never_claim_cache_is_support(self):
        self.touch_tick = 26
        calls = []
        self.h.manager._capacity_kwargs = lambda contacts: {"grip_capacities": {
            l: 800. - self.h.tick for l in contacts if l.is_hand}}

        def estimate(model, scene, profile, pose, contacts, **kwargs):
            if self.h.tick >= 26:
                calls.append((self.h.tick, len(contacts), np.array(pose), dict(kwargs["grip_capacities"])))
            return {"torques_Nm": dict.fromkeys(self.h.names, 0.), "root_balance_residual": 0.,
                    "forces_world_N": [[0., 0., 100.]] * len(contacts)}

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "estimate_support_torques", new=estimate))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertIsNotNone(result["load_complete_time_s"], result["reason"])
        for tick in range(26, 86):
            at_tick = [c for c in calls if c[0] == tick]
            self.assertEqual([c[1] for c in at_tick], [3, 4])
            np.testing.assert_array_equal(at_tick[0][2], at_tick[1][2])
            self.assertEqual(at_tick[0][3], at_tick[1][3])
        self.assertIn("never actual support", result["landing_point_cache_scope"])
        self.assertFalse(result["success"])

    def test_cached_landing_point_does_not_create_native_support(self):
        self.touch_tick = 26
        feet = self.h.feet

        def missing_corner():
            values = feet()
            if self.h.tick == 27:
                values[Limb.LEFT_FOOT] = replace(values[Limb.LEFT_FOOT], contacts=(), supporting=False,
                    contacting=False, normal_force=0., support_surfaces=(), support_regions=())
            return values

        self.h.feet = missing_corner
        result = self.run_fake()
        self.assertGreater(result["landing_point_cache_uses"], 0)
        row = next(s for s in result["samples"] if s["steps"] == 27)
        self.assertFalse(row["feet"]["LEFT_FOOT"]["supporting"])
        self.assertIsNone(row["first_support"])
        self.assertGreater(result["first_support"]["time_s"], row["time_s"])
        self.assertFalse(result["success"])

    def test_runtime_bridges_preserve_non_swing_history_without_reset_or_native_calls(self):
        self.touch_tick = 26
        joint = self.h.model.joint("right_knee")
        q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
        original_plan, original_shape = self.h.plan, ft._shape_reference

        def plan(model, seed, limb, begin, target, spec, *, dt, **kwargs):
            result = original_plan(model, seed, limb, begin, target, spec, dt=dt, **kwargs)
            initial = kwargs.get("initial_velocity", np.zeros(model.nv))
            vt = initial[v] * spec.bridge_s
            poses = []
            for tick in range(1, len(result.bridge_qpos) + 1):
                s = tick * dt / spec.bridge_s
                pose = np.asarray(seed).copy()
                pose[q] += vt * (s - 6 * s ** 3 + 8 * s ** 4 - 3 * s ** 5)
                poses.append(tuple(pose))
            return replace(result, bridge_qpos=tuple(poses))

        def shape(*args, **kwargs):
            pose, velocity = original_shape(*args, **kwargs)
            if self.h.tick == 4:
                pose[q] += .000002
                velocity[v] = .001
            return pose, velocity

        self.h.plan = plan
        before = _integration_state(self.h.model, self.h.data)
        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "_shape_reference", new=shape))
            result = ft.execute_foot_transfer(*self.h.args, self.request)
        self.assertFalse(result["success"])
        np.testing.assert_array_equal(self.h.data.qpos, self.h.reference.qpos)
        self.assertEqual(before[0], 0.)
        self.assertFalse(GUARDS.violations)
        self.assertIsNone(result["final_reference"])
        self.assertAlmostEqual(self.sampler_calls[0][0][3][v], .001)
        first_lift = next(row for row in result["samples"] if row["phase"] == "LIFT")
        self.assertGreater(first_lift["qd_ref"][v], 0.)
        self.assertGreater(first_lift["q_ref"][q] - self.h.reference.qpos[q], .000002)
        for phase in ("THREE_POINT", "REACH", "LOAD"):
            rows = [row for row in result["samples"] if row["phase"] == phase]
            self.assertTrue(rows, (phase, result["reason"]))
            self.assertAlmostEqual(rows[-1]["q_ref"][q] - self.h.reference.qpos[q], .000002)
            self.assertEqual(rows[-1]["path_tracking"]["reference_generation"]["non_swing_reference_policy"],
                             "nominal_continuous_knots")

    def test_test_only_load_to_settle_preserves_history_owner_and_source_guard(self):
        """Synthetic success dispatch is NOT a native goal/readiness witness."""
        for recontact in (False, True):
            with self.subTest(settle_source_recontact=recontact):
                self.setUp()
                self.touch_tick = 26
                model, data, scene = self.h.model, self.h.data, self.h.scene
                q = int(model.joint("right_wrist").qposadr[0])
                v = int(model.joint("right_wrist").dofadr[0])
                initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
                compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
                mujoco.mj_saveModel(model, buffer=compiled)
                goal = np.asarray(self.h.reference.qpos).copy()
                goal[q] += .002
                contacts = {**self.h.contacts, Limb.LEFT_FOOT: self.request.target}
                reference = StaticReference(tuple(goal), dict(zip(self.h.names, goal[self.h.qi])), contacts, ())
                history, receipts, bindings = [], [], []
                original_sample, original_shape = planning.sample_world_foot_reference, ft._shape_reference
                original_feet, original_snapshot = self.h.feet, self.h.snapshot

                def require_session(bound_model, bound_data, bound_scene):
                    self.assertIs(bound_model, model)
                    self.assertIs(bound_data, data)
                    self.assertIs(bound_scene, scene)
                    bindings.append(self.h.tick)

                def completed(before, *, applied_data):
                    self.assertIs(applied_data, data)
                    self.assertAlmostEqual(data.time - before, .002)
                    receipts.append(before)

                def feet():
                    values = original_feet()
                    if recontact and self.h.tick >= 87:
                        moving = values[Limb.LEFT_FOOT]
                        source = replace(moving.contacts[0], surface_geom="geom_left_foot", normal_force=0.,
                                         force_world=(0., 0., 0.), admissible=False)
                        values[Limb.LEFT_FOOT] = replace(moving, contacts=(*moving.contacts, source))
                    return values

                def snapshot():
                    measured = original_snapshot()
                    if self.h.tick >= 26:
                        measured.configuration[Limb.LEFT_FOOT] = self.request.target
                    return measured

                def sample(*args, **kwargs):
                    result = original_sample(*args, **kwargs)
                    if self.h.tick == 85 and result.feasible:
                        pose, rate = np.asarray(result.q_ref).copy(), np.asarray(result.qd_ref).copy()
                        pose[q] += .000002
                        rate[v] = .001
                        result = replace(result, q_ref=tuple(pose), qd_ref=tuple(rate))
                    return result

                def shape(bound_model, target, previous, velocity, dt):
                    if self.h.tick == 86:
                        history.append((previous.copy(), velocity.copy()))
                    return original_shape(bound_model, target, previous, velocity, dt)

                class Tracker:
                    created = 0

                    def __init__(self, *args):
                        Tracker.created += 1
                        self.initial = Tracker.created == 1
                        self.start = float(data.time)
                        self.evidence = ReadinessEvidence(ready=self.initial, duration=.5 if self.initial else 0.,
                            time=float(data.time), reason="TEST_ONLY sensor readiness; no physical claim")

                    def _session_token(self):
                        return "TEST_ONLY load/settle owner"

                    def sample_after_step(self, before):
                        duration = .5 if self.initial else float(data.time - self.start)
                        self.evidence = ReadinessEvidence(ready=duration >= .5 - 1e-12, duration=duration,
                            time=float(data.time), reason="TEST_ONLY sensor readiness; no physical claim")

                self.h.feet = feet
                self.h.manager.contact_snapshot = snapshot
                self.h.manager.contact_configuration = lambda: dict(snapshot().configuration)
                self.h.manager.require_session = require_session
                self.h.manager.completed_native_step = completed
                with ExitStack() as stack:
                    self.patches(stack)
                    stack.enter_context(patch.object(ft, "ReadinessTracker", Tracker))
                    stack.enter_context(patch.object(ft, "sample_world_foot_reference", new=sample))
                    stack.enter_context(patch.object(ft, "_shape_reference", new=shape))
                    stack.enter_context(patch.object(ft, "solve_contact_pose", return_value=SimpleNamespace(
                        admitted=True, reference=reference, reason="TEST_ONLY admitted reference substitute")))
                    result = ft.execute_foot_transfer(*self.h.args, self.request, keep_samples=False,
                                                      execution_mode="training")
                self.assertEqual(len(history), 1)
                self.assertAlmostEqual(history[0][0][q] - self.h.reference.qpos[q], .000002)
                self.assertAlmostEqual(history[0][1][v], .001)
                self.assertIn("SETTLE", result["phases"])
                self.assertEqual(len(receipts), result["steps"])
                self.assertGreaterEqual(len(bindings), result["steps"])
                self.assertEqual(result["diagnostics"]["mode"], "training")
                np.testing.assert_array_equal(data.qpos, initial_qpos)
                np.testing.assert_array_equal(data.qvel, initial_qvel)
                after = np.empty_like(compiled)
                mujoco.mj_saveModel(model, buffer=after)
                np.testing.assert_array_equal(after, compiled)
                self.assertFalse(np.any(data.qfrc_applied) or np.any(data.xfrc_applied) or GUARDS.violations)
                if recontact:
                    self.assertFalse(result["success"])
                    self.assertEqual((result["status"], result["steps"]), ("CONTACT_LOSS", 87))
                    self.assertEqual(result["guard_failure"]["source_contact"]["contact_count"], 1)
                    self.assertEqual(result["guard_failure"]["source_contact"]["normal_force_N"], 0.)
                else:
                    self.assertTrue(result["success"])  # Fake control-flow result only.
                    self.assertEqual(result["status"], "SUCCESS")
                    self.assertIs(result["final_reference"], reference)
                    stopped = next(e for e in result["events"] if e.get("event") == "REFERENCE_STOPPED")
                    self.assertGreaterEqual(data.time - stopped["time_s"], .5 - 1e-12)
                    self.assertEqual(result["terminal_observation"]["source_contact"]["contact_count"], 0)
                    self.assertEqual(result["terminal_observation"]["path_tracking"]["tracking_semantics"],
                                     "joint settle; no root Cartesian servo claim")


class TimedFootPreparationTests(unittest.TestCase):
    """Full-rig motor references with synthetic contacts/readiness and clock only."""

    def setUp(self):
        self.h = existing.FootPathExecutionTests("runTest")
        self.h.setUp()
        self.source_ticks = 1
        seed = np.asarray(self.h.reference.qpos)
        joints = self.h.model.actuator_trnid[:, 0]
        self.vi = self.h.model.jnt_dofadr[joints]
        delta = np.where(seed[self.h.qi] < self.h.model.jnt_range[joints].mean(axis=1), .004, -.004)
        middle, end = seed.copy(), seed.copy()
        middle[self.h.qi] += .5 * delta
        end[self.h.qi] += delta
        middle[0] += .0005
        end[0] += .001
        self.body_path = (seed.copy(), middle, end)
        self.motion = motion.WholeBodyMotion(Frame(tuple(end[:3]), tuple(map(tuple, np.eye(3)))),
            {n: float(end[int(self.h.model.joint(n).qposadr[0])])
             for n in ("waist_yaw", "waist_pitch", "waist_roll")}, prepare_s=4., reference_mode="timed")
        self.request = replace(self.h.request, unload_s=.008,
            path=replace(self.h.spec, tracking_mode="measured_root", support_coverage="all"))
        self.controls, self.world_calls = [], []
        original_feet = self.h.feet

        def feet():
            values = original_feet()
            if not self.h.moving_gone and self.h.tick > self.source_ticks:
                foot = values[Limb.LEFT_FOOT]
                values[Limb.LEFT_FOOT] = replace(foot, supporting=False, normal_force=4.,
                    status=FootStatus.CONTACTING, contacts=tuple(replace(c, normal_force=4.) for c in foot.contacts))
            return values

        self.h.feet = feet

    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    def clock(self, model, data):
        self.h.tick += 1
        data.time += model.opt.timestep
        self.h.moving_gone = self.h.tick >= self.source_ticks + round(self.motion.prepare_s / model.opt.timestep)

    def patches(self, stack):
        self.h.patches(stack, self.h.plan, clock=True)
        stack.enter_context(patch.object(mujoco, "mj_step", new=self.clock))
        stack.enter_context(patch.object(motion, "prepare_whole_body", return_value=({}, self.body_path, None)))
        owner = self

        class Tracker:
            def __init__(self, *args):
                self.evidence = ReadinessEvidence(reason="TEST_ONLY unsampled source")

            def _session_token(self):
                return "TEST_ONLY timed foot owner"

            def sample_after_step(self, *args):
                ready = owner.h.tick >= owner.source_ticks
                self.evidence = ReadinessEvidence(ready=ready, duration=.5 if ready else 0.,
                                                 reason="TEST_ONLY sustained sensor")

        stack.enter_context(patch.object(ft, "ReadinessTracker", Tracker))
        original_control = ft.compute_pose_control

        def control(model, data, targets, **kwargs):
            self.controls.append((self.h.tick, tuple(targets[n] for n in self.h.names),
                                  tuple(kwargs["target_velocity"][n] for n in self.h.names)))
            return original_control(model, data, targets, **kwargs)

        def stop_at_flight(*args, **kwargs):
            self.world_calls.append((np.array(args[2]), np.array(args[3]), float(self.h.data.time)))
            return planning.FootReferenceSample(False, "REFERENCE_TRACKING_INFEASIBLE",
                "TEST_ONLY stop after timed preparation; no physical flight witness", (), (), None,
                {"stage": "test_only_stop", "reason": "synthetic boundary probe"}, {})

        stack.enter_context(patch.object(ft, "compute_pose_control", new=control))
        stack.enter_context(patch.object(ft, "sample_world_foot_reference", new=stop_at_flight))

    def execute(self):
        return ft.execute_foot_transfer(*self.h.args, self.request, whole_body=self.motion,
                                       keep_samples=False, execution_mode="training")

    def test_timed_preflight_rejection_precedes_source_commands_and_clock(self):
        self.motion = replace(self.motion, prepare_s=.01)
        before = _integration_state(self.h.model, self.h.data)
        with ExitStack() as stack:
            self.patches(stack)
            result = self.execute()
        self.assertEqual(result["status"], "PREPARATION_REFERENCE_INFEASIBLE", result["reason"])
        self.assertEqual((result["steps"], result["phases"], self.controls), (0, [], []))
        self.assertFalse(result["preparation_plan"]["feasible"])
        self.assertEqual(result["preparation_failure"]["kind"], "nominal_preflight")
        self.assertTrue(result["preparation_plan"]["predictor_only"])
        self.assertFalse(result["preparation_plan"]["continuous_certified"])
        self.assertFalse(result["preparation_plan"]["metadata"]["automatic_retiming"])
        self.assertFalse(self.world_calls)
        np.testing.assert_array_equal(_integration_state(self.h.model, self.h.data), before)

    def test_four_second_timed_knots_follow_two_second_synthetic_source_without_reset(self):
        self.source_ticks = 1000
        expected = motion.plan_timed_preparation(self.h.model, self.body_path, 4., .002,
            initial_qref=self.h.reference.qpos, initial_qdref=np.zeros(self.h.model.nv))
        self.assertTrue(expected.feasible, expected.reason)
        before = self.h.data.qpos.copy()
        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(motion, "preparation_reference", side_effect=AssertionError("legacy interpolation")))
            result = self.execute()
        self.assertEqual(result["status"], "REFERENCE_TRACKING_INFEASIBLE", result["reason"])
        self.assertEqual((result["steps"], len(self.controls)), (3000, 3000))
        timed = self.controls[self.source_ticks:]
        self.assertEqual(len(timed), 2000)
        np.testing.assert_allclose([row[1] for row in timed], np.asarray(expected.qpos)[1:, self.h.qi], atol=1e-10, rtol=0)
        np.testing.assert_allclose([row[2] for row in timed], np.asarray(expected.qd_ref)[1:, self.vi], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(self.h.data.qpos, before)
        self.assertGreater(np.max(np.abs(np.asarray(expected.qpos)[:, :7] - before[:7])), .0005)
        self.assertEqual(len(self.world_calls), 1)
        np.testing.assert_allclose(self.world_calls[0][0], expected.qpos[-1], atol=1e-10, rtol=0)
        np.testing.assert_allclose(self.world_calls[0][1], expected.qd_ref[-1], atol=1e-10, rtol=0)
        phases = {e["phase"]: e["time_s"] for e in result["events"] if "phase" in e}
        self.assertAlmostEqual(phases["UNLOAD"] - phases["SOURCE_STABILIZE"], 2.)
        self.assertAlmostEqual(phases["LIFT"] - phases["UNLOAD"], 4.)
        report = result["preparation_plan"]
        self.assertEqual((report["metadata"]["duration_s"], report["metadata"]["native_intervals"],
                          report["native_knots"]), (4., 2000, 2001))
        self.assertTrue(report["history_checked"])
        self.assertFalse(report["replanned_at_entry"])
        self.assertEqual(result["whole_body"]["reference_mode"], "timed")
        self.assertEqual(result["whole_body"]["prepare_s"], 4.)
        self.assertEqual(result["whole_body"]["preparation_samples"], 3)
        trace = [row["path_tracking"] for row in result["sparse_path_samples"] if row["phase"] == "UNLOAD"]
        self.assertTrue(trace)
        self.assertTrue(all(row["tracking_semantics"] == "timed whole-body motor preparation; virtual root only"
                            and row["reference_generation"] is None for row in trace))
        self.assertFalse(result["success"] or np.any(self.h.data.xfrc_applied) or np.any(self.h.data.qfrc_applied))

    def test_phase_entry_rechecks_changed_reference_without_reset(self):
        original = ft._shape_reference
        q, v = int(self.h.qi[0]), int(self.vi[0])

        def changed(*args, **kwargs):
            pose, velocity = original(*args, **kwargs)
            pose[q] += .000001
            velocity[v] = .0005
            return pose, velocity

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "_shape_reference", new=changed))
            result = self.execute()
        self.assertEqual(result["status"], "PREPARATION_REFERENCE_INFEASIBLE", result["reason"])
        self.assertEqual((result["steps"], len(self.controls)), (1, 1))
        self.assertNotIn("UNLOAD", result["phases"])
        self.assertEqual(len(result["preparation_plans"]), 2)
        self.assertTrue(result["preparation_plans"][0]["feasible"])
        self.assertEqual(result["preparation_failure"]["kind"], "phase_entry")
        self.assertEqual(result["preparation_failure"]["origin"], "initial_qref")
        self.assertAlmostEqual(result["terminal_observation"]["q_ref"][q], self.h.reference.qpos[q] + .000001)
        self.assertAlmostEqual(result["terminal_observation"]["qd_ref"][v], .0005)
        self.assertFalse(self.world_calls)

    def test_phase_entry_never_zeros_an_incompatible_incoming_rate(self):
        original = ft._shape_reference
        v = int(self.vi[0])

        def changed(*args, **kwargs):
            pose, velocity = original(*args, **kwargs)
            velocity[v] = .0005
            return pose, velocity

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "_shape_reference", new=changed))
            result = self.execute()
        self.assertEqual(result["status"], "PREPARATION_REFERENCE_INFEASIBLE", result["reason"])
        self.assertEqual(result["steps"], 1)
        self.assertNotIn("UNLOAD", result["phases"])
        self.assertEqual(result["preparation_failure"]["origin"], "initial_qdref")
        self.assertAlmostEqual(result["preparation_plan"]["initial_qd_ref"][v], .0005)
        self.assertAlmostEqual(result["terminal_observation"]["qd_ref"][v], .0005)

    def test_runtime_reference_failure_is_local_before_next_command(self):
        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(ft, "foot_reference_goal", side_effect=ValueError("TEST_ONLY shaper rejection")))
            result = self.execute()
        self.assertEqual(result["status"], "PREPARATION_REFERENCE_INFEASIBLE", result["reason"])
        self.assertEqual((result["steps"], len(self.controls)), (1, 1))
        self.assertEqual(result["preparation_failure"]["kind"], "runtime_reference")
        self.assertEqual(result["preparation_failure"]["sample_index"], 1)
        self.assertEqual(result["preparation_plan"]["runtime_failure"], result["preparation_failure"])
        self.assertTrue(result["preparation_plan"]["feasible"])
        self.assertFalse(self.world_calls)

    def test_legacy_preparation_keeps_original_interpolation_and_shaping(self):
        self.motion = replace(self.motion, prepare_s=.008, reference_mode="legacy")
        original = ft._shape_reference
        shaped = []

        def shape(*args, **kwargs):
            shaped.append(self.h.tick)
            return original(*args, **kwargs)

        with ExitStack() as stack:
            self.patches(stack)
            stack.enter_context(patch.object(motion, "plan_timed_preparation", side_effect=AssertionError("legacy planned")))
            stack.enter_context(patch.object(ft, "_shape_reference", new=shape))
            result = self.execute()
        self.assertEqual(result["status"], "REFERENCE_TRACKING_INFEASIBLE", result["reason"])
        self.assertEqual((result["steps"], len(shaped)), (5, 5))
        self.assertNotIn("preparation_plan", result)
        self.assertNotIn("reference_mode", result["whole_body"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
