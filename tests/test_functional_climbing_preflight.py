"""Guarded unit/scratch/reference-math contracts; no episodes or native integration.

Install run_reliability_tests.install_guards BEFORE importing this test module.
Real models are disposable exact bench construction and bounded nominal hand math.
"""
import ast
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import functional_climbing_support as support


def bench_job(limb="lf", dt=.002):
    return dict(id=f"bench-{limb}-{dt}", fixture="bench_" + limb, timestep=dt,
        profile=dict(name="nominal", grip_capacity=850.), task=dict(left_quality=1., right_quality=1.),
        foot_reference_mode="bounded", allocation_mode="constrained", preparation_mode="none", preparation_s=4.,
        foot_path=dict(lift_s=4., reach_s=4., separation_s=1., bridge_s=1., tracking_mode="measured_root",
                       support_coverage="all", root_translation_limit_m=.02, root_rotation_limit_rad=.05),
        moves=[["LEFT_FOOT", "foot_target"]] if limb == "lf" else [["RIGHT_FOOT", "right_foot_target"]],
        goal_contacts={"LEFT_HAND": "left_hand", "RIGHT_HAND": "right_hand",
            "LEFT_FOOT": "foot_target" if limb == "lf" else "left_foot",
            "RIGHT_FOOT": "right_foot_target" if limb == "rf" else "right_foot"},
        min_pelvis_rise_m=None, requires_success=[], record=True)


class FunctionalPreflightTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))

    def test_helper_import_is_stdlib_only_even_with_numeric_imports_denied(self):
        import builtins
        original, seen = builtins.__import__, []

        def guarded(name, *args, **kwargs):
            seen.append(name)
            if name.split(".")[0] in ("numpy", "mujoco", "psutil", "boulder_v1", "torch"):
                self.fail("Numeric/project import during lazy helper import: " + name)
            return original(name, *args, **kwargs)

        name = "functional_support_lazy_probe"
        spec = importlib.util.spec_from_file_location(name, support.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {name: module}), patch.object(builtins, "__import__", guarded):
            spec.loader.exec_module(module)
        self.assertTrue(seen)
        self.assertTrue(callable(module.preflight_job))
        self.assertTrue(callable(module.audit_campaign))

    def test_public_private_native_entries_and_rollout_are_denied(self):
        import mujoco
        import mujoco._functions
        import mujoco.rollout
        import mujoco._rollout
        from scripts.run_reliability_tests import NonphysicalViolation
        with support.no_native_steps():
            for module in (mujoco, mujoco._functions):
                for name in ("mj_step", "mj_step1", "mj_step2"):
                    with self.subTest(module=module.__name__, name=name), self.assertRaises(NonphysicalViolation):
                        getattr(module, name)(None, None)
            for callback in (mujoco.rollout.rollout, mujoco._rollout.Rollout, mujoco.rollout.Rollout.rollout):
                with self.assertRaises(NonphysicalViolation):
                    callback()

    def test_preflight_never_calls_an_episode_or_native_primitive(self):
        tree = ast.parse(Path(support.__file__).read_text())
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name in ("preflight_job", "_nominal_preview", "_assess_path", "build_exact_fixture", "_preview_hand_reference"):
            code = ast.unparse(functions[name])
            for forbidden in ("mj_step(", "execute_static_hold(", "execute_transfer(", ".initialize(", "run_episode("):
                self.assertNotIn(forbidden, code)
        self.assertIn("max_samples='all'", ast.unparse(functions["_assess_path"]))
        self.assertIn("budget_check=", ast.unparse(functions["_assess_path"]))
        self.assertNotIn("retimed", ast.unparse(functions["_assess_path"]))

    def test_exact_benches_preserve_original_source_and_target_at_both_clocks(self):
        import numpy as np
        from boulder_v1.foot_transfer import make_foot_transfer_fixture
        from boulder_v1.schema import Limb
        from boulder_v1.climbing_skills import _model_hash
        with support.no_native_steps():
            for dt in (.002, .001):
                original_model, _, original_scene, original_profile, seed = make_foot_transfer_fixture(dt)
                for side in ("lf", "rf"):
                    with self.subTest(dt=dt, side=side):
                        bundle = support.build_exact_fixture(bench_job(side, dt))
                        self.assertEqual(bundle.model.opt.timestep, dt)
                        self.assertEqual(bundle.data.time, 0.)
                        self.assertEqual(bundle.profile, original_profile)
                        self.assertTrue(np.array_equal(bundle.seed, seed))
                        self.assertFalse(np.array_equal(bundle.data.qpos, seed))
                        self.assertEqual(tuple(bundle.scene.contact_regions[:len(original_scene.contact_regions)]), original_scene.contact_regions)
                        self.assertEqual(bundle.scene.start_configuration, original_scene.start_configuration)
                        source, target = bundle.scene.region("left_foot"), bundle.scene.region("foot_target")
                        self.assertAlmostEqual(target.position[0] - source.position[0], -.105)
                        self.assertAlmostEqual(target.position[2] - source.position[2], .02)
                        if side == "lf":
                            self.assertEqual(_model_hash(bundle.model), _model_hash(original_model))
                        else:
                            mirror = bundle.scene.region("right_foot_target")
                            self.assertEqual(mirror.position, (-target.position[0], *target.position[1:]))
                            self.assertEqual(bundle.scene.region(original_scene.start_configuration[Limb.LEFT_FOOT]), source)
                        self.assertEqual(bundle.inputs["model_binary_sha256"], _model_hash(bundle.model))
                        self.assertEqual(bundle.inputs["model_xml_sha256"], support.hashlib.sha256(bundle.inputs["mjcf_xml"].encode()).hexdigest())

    def test_bench_rejects_task_or_profile_changes_instead_of_moving_source(self):
        for update in ({"task": dict(left_quality=.3, right_quality=1.)},
                       {"profile": dict(name="changed", grip_capacity=849.)},
                       {"profile": dict(name="changed", thigh_length=.41)}, {"timestep": True}):
            with self.subTest(update=update), support.no_native_steps(), self.assertRaises(ValueError):
                support.build_exact_fixture(bench_job() | update)

    def test_all_knot_checker_uses_exact_clock_frozen_capacities_and_untouched_data(self):
        import numpy as np
        from boulder_v1 import foot_planning, motion_support
        from boulder_v1.schema import Limb
        from scripts import preflight_physical_reliability as algebra
        with support.no_native_steps():
            bundle = support.build_exact_fixture(bench_job())
            before = {k: getattr(bundle.data, k).copy() for k in support.FIELDS}
            seed = tuple(bundle.seed)
            plan = foot_planning.FootPathPlan(True, "KINEMATICALLY_FEASIBLE", "synthetic unit knots",
                (seed,), (seed,), (seed,), (), (), (), dict(initial_reference_qpos=seed,
                    assessment_complete=True, canonical_target_checked=True, source_reentry_check_complete=True,
                    source_reentry_passed=True))
            names = [bundle.model.joint(int(j)).name for j in bundle.model.actuator_trnid[:, 0]]
            estimate = dict(root_balance_residual=0., forces_world_N=np.zeros((3, 3)),
                torques_Nm={name: 0. for name in names}, hand_capacity_margins_N={"LEFT_HAND": 850., "RIGHT_HAND": 850.},
                allocation_diagnostics=dict(mode="constrained"))
            independent = dict(statically_admissible=True, torques_Nm=np.zeros(len(names)))
            with patch.object(foot_planning, "plan_foot_path", return_value=plan) as planner, \
                    patch.object(motion_support, "estimate_support_torques", return_value=estimate) as checker, \
                    patch.object(algebra, "balance_problem", return_value={}), \
                    patch.object(algebra, "force_metrics", return_value=independent):
                report = support._assess_path(bundle, bench_job(), Limb.LEFT_FOOT, "foot_target", bundle.seed,
                    bundle.seed, dict(bundle.scene.start_configuration), SimpleNamespace(check=lambda: None))
            self.assertTrue(report["feasible"], report)
            self.assertEqual(report["support"]["samples_checked"], 4)
            self.assertEqual(checker.call_count, 4)
            self.assertEqual(planner.call_args.kwargs["dt"], .002)
            self.assertTrue(np.array_equal(planner.call_args.kwargs["initial_velocity"], np.zeros(bundle.model.nv)))
            self.assertEqual(set(report["planning_capacities_N"].values()), {850.})
            self.assertEqual(checker.call_args.kwargs["allocation_mode"], "constrained")
            for k in support.FIELDS:
                self.assertTrue(np.array_equal(before[k], getattr(bundle.data, k)))

    def test_independent_algebra_rejects_root_friction_normal_capacity_and_motor_excess(self):
        import numpy as np
        from scripts.preflight_physical_reliability import force_metrics
        force = np.array((0., 0., 10., 0., 0., 1., 0., 0., 1.))
        motor = np.zeros((1, 9))
        motor[0, 2] = 1.
        problem = dict(root=np.vstack((np.tile(np.eye(3), (1, 3)), np.zeros((3, 9)))),
            root_bias=np.array((0., 0., 12., 0., 0., 0.)), foot_constraints={0: (np.eye(3), .9)},
            hand_capacities={1: 10., 2: 10.}, motor_rows=motor, motor_bias=np.array((12.,)), motor_limits=np.array((2.,)))
        self.assertTrue(force_metrics(problem, force)["statically_admissible"])
        for update in ({"hand_capacities": {1: .5, 2: 10.}}, {"motor_limits": np.array((1.,))},
                       {"root_bias": problem["root_bias"] + np.array((1e-7, 0., 0., 0., 0., 0.))}):
            self.assertFalse(force_metrics(problem | update, force)["statically_admissible"])
        self.assertFalse(force_metrics(problem, (6., 6., 10., -3., -3., 1., -3., -3., 1.))["statically_admissible"])
        self.assertFalse(force_metrics(problem, (0., 0., 5., 0., 0., 3., 0., 0., 4.))["statically_admissible"])

    def _receipt(self, *, geometry=True, path=True, partial=False, budget=None, job=None, released_dependencies=None,
                 controller_source_sha256=None, baseline_only=False):
        from boulder_v1 import geometry_preflight
        bundle = SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)), seed=(0.,),
            scene=SimpleNamespace(start_configuration={}), inputs={"exact": True, "seed_qpos": [0.], "scene": {}, "profile": {},
                "model_xml_sha256": "a" * 64, "model_binary_sha256": "b" * 64})
        report = SimpleNamespace(feasible=geometry, reason="synthetic geometry gap", to_dict=lambda: dict(feasible=geometry))
        result = dict(feasible=path and not partial, support=dict(feasible=path, total_poses=101,
                      samples_checked=64 if partial else 101), reason="synthetic local path gap")
        active = budget or SimpleNamespace(check=lambda: None)
        with patch.object(support, "build_exact_fixture", return_value=bundle) as build, \
                patch.object(geometry_preflight, "contact_pairs", return_value=()), \
                patch.object(geometry_preflight, "inspect_pose_geometry", return_value=report), \
                patch.object(support, "_assess_path", return_value=result) as assess, \
                patch.object(support, "_nominal_preview", return_value=dict(feasible=True, gaps=[], moves=[])):
            receipt = support.preflight_job(job or bench_job(), budget=active, released_dependencies=released_dependencies,
                controller_source_sha256=controller_source_sha256, baseline_only=baseline_only)
        return receipt, build.call_count, assess.call_count

    def test_source_geometry_precedes_path_and_any_admission(self):
        receipt, builds, paths = self._receipt(geometry=False)
        self.assertEqual((builds, paths), (1, 0))
        self.assertEqual(receipt["status"], "BLOCKED_PREFLIGHT")
        self.assertTrue(receipt["complete"])
        self.assertFalse(receipt["native_validation_readiness"])
        self.assertIn("before any scratch admission", receipt["gaps"][0])

    def test_static_readiness_never_promotes_partial_or_failed_paths(self):
        for path, partial in ((True, False), (True, True), (False, False)):
            with self.subTest(path=path, partial=partial):
                receipt, _, _ = self._receipt(path=path, partial=partial)
                self.assertEqual(receipt["native_validation_readiness"], path and not partial)
                self.assertFalse(receipt["native_verified"])
                self.assertEqual(receipt["native_episodes"], 0)
                self.assertEqual(receipt["native_steps"], 0)
                self.assertFalse(receipt["scratch_state_adopted"])
                self.assertIn("DISCRETE", receipt["scope"])

    def test_budget_cancellation_is_incomplete_no_retry_and_no_fixture(self):
        def stop():
            raise RuntimeError("WALL_CAP_EXCEEDED at test safe point")
        receipt, builds, paths = self._receipt(budget=SimpleNamespace(check=stop))
        self.assertEqual((builds, paths), (0, 0))
        self.assertFalse(receipt["complete"])
        self.assertFalse(receipt["native_validation_readiness"])
        self.assertIn("WALL_CAP_EXCEEDED", receipt["gaps"][0])

    def test_conditional_macro_always_builds_exact_baseline_before_deferring_expensive_chain(self):
        job = bench_job() | dict(fixture="outboard_two_level", moves=[["LEFT_HAND", "upper"]] * 6,
                                requires_success=["lower-native-gate"], preparation_mode="bounded")
        receipt, builds, paths = self._receipt(job=job)
        self.assertEqual((builds, paths), (1, 0))
        self.assertEqual(receipt["status"], "BLOCKED_PREFLIGHT")
        self.assertTrue(receipt["complete"])
        self.assertTrue(receipt["source_geometry"]["feasible"])
        self.assertEqual(receipt["model_xml_sha256"], "a" * 64)
        self.assertEqual(receipt["fixture_inputs"]["seed_qpos"], [0.])
        self.assertIn("independently qualifying parent evidence", receipt["gaps"][0])

    def test_conditional_macro_releases_only_with_raw_independently_qualified_parent_evidence(self):
        from tests.test_functional_climbing_evidence import successful_evidence
        parent = successful_evidence()
        key = parent["job"]["id"]
        job = bench_job() | dict(fixture="outboard_two_level", moves=[["LEFT_HAND", "upper"]] * 6,
                                requires_success=[key], preparation_mode="bounded")
        checked, _, _ = self._receipt(job=job, released_dependencies={key: parent}, controller_source_sha256="a" * 64)
        self.assertTrue(checked["native_dispatch_ready"], checked)
        parent["moves"][0]["status"] = "CONTACT_LOSS"
        blocked, _, _ = self._receipt(job=job, released_dependencies={key: parent}, controller_source_sha256="a" * 64)
        self.assertFalse(blocked["native_dispatch_ready"])
        self.assertNotIn(key, blocked["released_dependency_evidence_sha256"])

    def test_role_witnesses_require_raw_qualification_and_matching_controller_epoch(self):
        from tests.test_functional_climbing_evidence import successful_evidence
        witness = successful_evidence()
        witness["job"].update(id="refinement-1", qualification_role="LF-bench-2ms")
        job = bench_job() | dict(fixture="outboard_two_level", moves=[["LEFT_HAND", "upper"]] * 6,
                                requires_success=["LF-bench-2ms"], preparation_mode="bounded")
        released, _, _ = self._receipt(job=job, released_dependencies={"LF-bench-2ms": witness}, controller_source_sha256="a" * 64)
        self.assertTrue(released["native_dispatch_ready"], released)
        for role, controller in (("wrong-role", "a" * 64), ("LF-bench-2ms", "b" * 64)):
            witness["job"]["qualification_role"] = role
            blocked, _, _ = self._receipt(job=job, released_dependencies={"LF-bench-2ms": witness}, controller_source_sha256=controller)
            self.assertFalse(blocked["native_dispatch_ready"])
        witness["job"]["qualification_role"] = "LF-bench-2ms"
        implicit, _, _ = self._receipt(job=job, budget=SimpleNamespace(check=lambda: None,
            released_dependencies={"LF-bench-2ms": witness}))
        self.assertFalse(implicit["native_dispatch_ready"])

    def test_baseline_only_publishes_all_physical_inputs_without_path_or_dependency_release(self):
        for fixture, moves in (("bench_lf", bench_job()["moves"]), ("outboard_two_level", [["LEFT_HAND", "upper"]] * 8)):
            job = bench_job() | dict(fixture=fixture, moves=moves, requires_success=["unreleased-parent"])
            receipt, builds, paths = self._receipt(job=job, baseline_only=True)
            self.assertEqual((builds, paths), (1, 0))
            self.assertTrue(receipt["complete"])
            self.assertTrue(receipt["baseline_only"])
            self.assertFalse(receipt["native_dispatch_ready"])
            self.assertEqual(receipt["status"], "BASELINE_ONLY")
            self.assertEqual(receipt["fixture_inputs"]["seed_qpos"], [0.])
            self.assertTrue(receipt["source_geometry"]["feasible"])

    def _hand_reference_case(self, dt=.002, *, capture_gap=0., fail_geometry=False, cancel_after=None, timed_fault=None):
        import mujoco
        import numpy as np
        from boulder_v1 import contact_ik, geometry_preflight, whole_body_motion, single_hand
        from boulder_v1 import foot_planning
        from boulder_v1.contact_geometry import canonical_geometry
        from boulder_v1.schema import Limb
        from boulder_v1.transfers import TransferRequest
        bundle = support.build_exact_fixture(bench_job(dt=dt))
        seed = np.array(bundle.seed)
        reference = SimpleNamespace(qpos=seed, contact_intent=bundle.scene.start_configuration)
        request = TransferRequest(Limb.LEFT_HAND, "left_hand", "left_reach_target", bundle.scene.start_configuration, hand_reach_s=3.)
        motion = SimpleNamespace(prepare_s=4., reference_mode="timed")
        target = canonical_geometry(bundle.scene.region(request.target)).hand_frame
        hand_id = bundle.model.site("left_hand_site").id
        elbow = int(bundle.model.joint("left_elbow").qposadr[0])
        before = {k: getattr(bundle.data, k).copy() for k in support.FIELDS}
        original_kinematics = mujoco.mj_kinematics
        history, geometry_calls = [], []
        metrics = dict(root_balance_residual=0., motor_utilization_max=.1, hand_margin_min_N=100., foot_normal_min_N=100.)
        checks = [0]

        def budget_check():
            checks[0] += 1
            if cancel_after is not None and checks[0] > cancel_after:
                raise RuntimeError("synthetic budget cancellation")

        def nominal_kinematics(model, data):
            original_kinematics(model, data)
            data.site_xpos[hand_id] = np.asarray(target.position) + (capture_gap, 0., 0.)
            data.site_xmat[hand_id] = np.asarray(target.rotation).ravel()

        def solve_hand(model, qpos, limb, desired):
            q = np.asarray(qpos).copy()
            q[elbow] = seed[elbow] + .02
            return SimpleNamespace(converged=True, qpos=q, reason="synthetic arm IK")

        def shape(model, goal, previous, previous_velocity, clock):
            shaped, rates = original_shape(model, goal, previous, previous_velocity, clock)
            if len(history) < 2 or not np.array_equal(previous_velocity, np.zeros(model.nv)):
                history.append((previous[elbow], previous_velocity.copy(), shaped[elbow], rates.copy()))
            return shaped, rates

        def geometry(model, poses, *, policies, max_samples):
            geometry_calls.append(dict(knots=len(poses), max_samples=max_samples,
                source_allowed=[any("geom_left_hand" in pair and "left_hand_geom" in pair for pair in policy) for policy in policies]))
            return SimpleNamespace(feasible=not fail_geometry, reason="synthetic shaped collision" if fail_geometry else "synthetic clear",
                to_dict=lambda: dict(feasible=not fail_geometry, samples_checked=2 * len(poses) - 1,
                                     sample_parameters=list(range(len(poses)))))

        original_shape = single_hand._shape_reference
        original_plan = whole_body_motion.plan_timed_preparation

        def timed_plan(*args, **kwargs):
            from dataclasses import replace
            plan = original_plan(*args, **kwargs)
            if timed_fault == "rate_mismatch":
                rates = [list(row) for row in plan.qd_ref]
                rates[1][-1] += .0001
                return replace(plan, qd_ref=tuple(map(tuple, rates)))
            return plan

        def rom_failure(*args, **kwargs):
            raise foot_planning.FootReferenceROMError("synthetic stopping goal outside ROM", dict(
                origin="braking_goal", joint="right_knee", bounds_rad=(0., 2.), desired_rad=1.99,
                stopping_goal_rad=2.01, incoming_rate_rad_s=.1))

        with ExitStack() as stack:
            for owner, name, function in (
                (whole_body_motion, "prepare_whole_body", lambda *a, **k: (None, (seed.copy(), seed.copy()), SimpleNamespace(converged=True, qpos=seed))),
                (contact_ik, "solve_hand_reference", solve_hand),
                (contact_ik, "solve_contact_pose", lambda *a, **k: SimpleNamespace(admitted=True, qpos=seed.copy(), reason="synthetic admission")),
                (support, "_check_nominal_support", lambda *a, **k: metrics),
                (single_hand, "_shape_reference", shape), (geometry_preflight, "inspect_path_geometry", geometry),
                (mujoco, "mj_kinematics", nominal_kinematics)):
                stack.enter_context(patch.object(owner, name, new=function))
            if timed_fault == "rom":
                stack.enter_context(patch.object(foot_planning, "foot_reference_goal", new=rom_failure))
            elif timed_fault is not None:
                stack.enter_context(patch.object(whole_body_motion, "plan_timed_preparation", new=timed_plan))
            report = support._preview_hand_reference(bundle, bench_job(dt=dt), request, reference, motion,
                budget=SimpleNamespace(check=budget_check))
        for name in support.FIELDS:
            self.assertTrue(np.array_equal(before[name], getattr(bundle.data, name)))
        self.assertEqual(bundle.data.time, 0.)
        return report, history, geometry_calls

    def test_hand_preview_carries_shaped_rates_on_exact_native_clock_and_keeps_scope_nominal(self):
        import numpy as np
        for dt in (.002, .001):
            with self.subTest(dt=dt), support.no_native_steps():
                report, history, geometry = self._hand_reference_case(dt)
            self.assertTrue(report["feasible"], report)
            self.assertEqual(report["phases"]["LOAD_TRANSFER"]["intervals"], round(4. / dt))
            self.assertEqual(report["phases"]["LOAD_TRANSFER"]["reference_mode"], "timed")
            self.assertEqual(report["preparation_reference_match"]["intervals_checked"], round(4. / dt))
            self.assertEqual(report["preparation_reference_match"]["qpos_max_abs_error"], 0.)
            self.assertEqual(report["preparation_reference_match"]["qd_ref_max_abs_error"], 0.)
            self.assertTrue(report["preparation_reference_match"]["endpoint_hold_checked"])
            self.assertEqual(report["phases"]["RELEASE_CLEARANCE"]["intervals"], round(.5 / dt))
            self.assertEqual(report["phases"]["THREE_POINT"]["intervals"], round(.5 / dt))
            self.assertGreaterEqual(report["phases"]["REACH"]["intervals"], round(3.1 / dt))
            self.assertGreater(report["shaped_not_raw_goal_intervals"], 0)
            self.assertLessEqual(report["shaped_speed_max_rad_s"], .5 + 1e-10)
            self.assertLessEqual(report["shaped_acceleration_max_rad_s2"], 2. + 1e-7)
            self.assertTrue(any(np.any(v) for _, v, _, _ in history))
            self.assertEqual(report["native_steps"], 0)
            self.assertFalse(report["nominal_capture"]["physical_capture"])
            self.assertFalse(report["native_readiness_verified"])
            self.assertIn("actual unactuated root UNKNOWN", report["root_scope"])
            self.assertNotIn("sample_parameters", report["geometry"])
            self.assertTrue(all(g["max_samples"] == 2 * g["knots"] - 1 for g in geometry))
            permissions = [allowed for chunk in geometry for allowed in chunk["source_allowed"]]
            first_forbidden = permissions.index(False)
            self.assertFalse(any(permissions[first_forbidden:]))

    def test_hand_preview_reports_actual_reference_geometry_or_gate_failure_not_placeholder(self):
        for options, phase in ((dict(fail_geometry=True), "LOAD_TRANSFER"), (dict(capture_gap=.002), "REACH")):
            with self.subTest(options=options), support.no_native_steps():
                report, _, _ = self._hand_reference_case(**options)
            self.assertFalse(report["feasible"])
            self.assertEqual(report["failure"]["phase"], phase)
            self.assertNotIn("coverage unproved", report["reason"])

    def test_hand_preview_budget_cancellation_propagates_without_completing_or_stepping(self):
        with support.no_native_steps(), self.assertRaisesRegex(RuntimeError, "budget cancellation"):
            self._hand_reference_case(cancel_after=10)

    def test_timed_preparation_keeps_structured_rom_origin_and_rejects_rate_mismatch(self):
        with support.no_native_steps():
            rom, _, _ = self._hand_reference_case(timed_fault="rom")
            mismatch, _, _ = self._hand_reference_case(timed_fault="rate_mismatch")
        self.assertFalse(rom["feasible"])
        self.assertEqual(rom["failure"]["origin"], "braking_goal")
        self.assertEqual(rom["failure"]["joint"], "right_knee")
        self.assertEqual(rom["failure"]["stopping_goal_rad"], 2.01)
        self.assertFalse(mismatch["feasible"])
        self.assertIn("q_ref/qd_ref differs", mismatch["reason"])

    def _nominal_chain_case(self, *, foot=False, reject_first=0, all_fail=False):
        import numpy as np
        from boulder_v1 import contact_ik, reference_candidates, static_state, transfer_feasibility, foot_reference_candidates
        from boulder_v1.contact_geometry import Frame
        from boulder_v1.contact_geometry import ContactMode
        from boulder_v1.grasp import ContactSnapshot
        from boulder_v1.support import FootSupportState
        from boulder_v1.schema import Limb
        from boulder_v1.whole_body_motion import WholeBodyMotion
        bundle = support.build_exact_fixture(bench_job())
        job = bench_job() | dict(fixture="short", preparation_mode="bounded")
        if not foot:
            job.update(
            moves=[["LEFT_HAND", "left_reach_target"], ["RIGHT_HAND", "reach_target"]],
            goal_contacts=dict(LEFT_HAND="left_reach_target", RIGHT_HAND="reach_target", LEFT_FOOT="left_foot", RIGHT_FOOT="right_foot"))
        incoming, guides = [], []
        motion = WholeBodyMotion(Frame((0., 0., 0.), ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))), {}, 4.)

        def admission(model, data, scene, profile, seed, contacts):
            data.qpos[:] = seed
            snapshot = ContactSnapshot(0., ContactMode.PHYSICAL, {},
                {l: FootSupportState() for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)},
                {l: h for l, h in contacts.items() if l.is_hand}, ())
            return SimpleNamespace(qpos=np.asarray(seed).copy(), contact_intent=contacts, residuals=()), SimpleNamespace(
                contact_snapshot=lambda: snapshot)

        def candidate_motion(*args):
            return motion, None, None, None

        def preview(bundle, job, request, reference, motion, *, budget):
            self.assertEqual(motion.prepare_s, job["preparation_s"])
            self.assertEqual(motion.reference_mode, "timed")
            incoming.append(dict(contacts=dict(reference.contact_intent), qpos=np.asarray(reference.qpos).copy()))
            guides.append(motion)
            if all_fail or len(incoming) <= reject_first:
                return dict(feasible=False, classification="NOMINAL_REFERENCE_REJECTED", reason="synthetic true geometry failure",
                            failure=dict(phase="GEOMETRY", reason="synthetic true geometry failure"))
            q = np.asarray(reference.qpos).copy()
            if not foot:
                q[-1] += .001
            return dict(feasible=True, classification="NOMINAL_REFERENCE_CLEAR", reason="synthetic reference checks passed",
                        final_qpos=q.tolist(), path={})

        def native_forbidden(*args, **kwargs):
            self.fail("Offline nominal construction must never call live native-source candidate selectors")

        with support.no_native_steps(), ExitStack() as stack:
            for owner, name, callback in (
                (static_state, "initialize_static_reference", admission),
                (transfer_feasibility, "_candidate_motion", candidate_motion),
                (reference_candidates, "choose_hand_reference", native_forbidden),
                (foot_reference_candidates, "choose_foot_reference", native_forbidden),
                (support, "_check_nominal_support", lambda *a, **k: dict(statically_admissible=True)),
                (support, "_preview_hand_reference", preview),
                (support, "_preview_foot_reference", preview),
                (contact_ik, "solve_contact_pose", lambda *a, **k: SimpleNamespace(admitted=True, qpos=np.asarray(a[3]).copy(), reason="synthetic all-HOLD admission"))):
                stack.enter_context(patch.object(owner, name, new=callback))
            report = support._nominal_preview(bundle, job, SimpleNamespace(check=lambda: None))
        return report, incoming, guides

    def test_shadow_hand_chain_uses_shaped_endpoints_without_unconditional_gap(self):
        report, incoming, _ = self._nominal_chain_case()
        self.assertTrue(report["feasible"], report)
        self.assertEqual(report["gaps"], [])
        self.assertAlmostEqual(incoming[1]["qpos"][-1] - incoming[0]["qpos"][-1], .001)
        self.assertEqual(incoming[1]["contacts"][next(l for l in incoming[1]["contacts"] if l.value == "LEFT_HAND")], "left_reach_target")
        self.assertEqual(report["native_steps"], 0)
        self.assertFalse(report["scratch_state_adopted"])
        self.assertFalse(report["fatigue_advanced"])

    def test_nominal_foot_family_tries_all_fixed_candidates_without_native_force_gate(self):
        from boulder_v1.foot_reference_candidates import FOOT_REFERENCE_CANDIDATES
        report, incoming, guides = self._nominal_chain_case(foot=True, reject_first=5)
        self.assertTrue(report["feasible"], report)
        self.assertEqual(len(incoming), 6)
        self.assertEqual([a["name"] for a in report["moves"][0]["selection"]["assessments"]], list(FOOT_REFERENCE_CANDIDATES))
        self.assertEqual(report["moves"][0]["selection"]["selected_name"], "small_down")
        self.assertEqual(guides[0].root_target.rotation, guides[-1].root_target.rotation)

    def test_unsettled_shadow_zero_forces_are_recorded_without_becoming_native_success(self):
        report, _, _ = self._nominal_chain_case()
        self.assertTrue(report["feasible"])
        self.assertFalse(report["native_source_support_observed"])
        self.assertTrue(report["requires_native_source_admission"])
        self.assertFalse(report["future_fatigue_verified"])
        for row in report["moves"]:
            source = row["source_admission"]
            self.assertTrue(source["admitted"])
            self.assertFalse(source["native_source_support_observed"])
            self.assertEqual(source["scratch_snapshot"]["feet"]["LEFT_FOOT"]["normal_force"], 0.)
            self.assertFalse(source["scratch_snapshot"]["feet"]["LEFT_FOOT"]["supporting"])

    def test_nominal_hand_family_rejects_true_path_failures_and_remains_bounded(self):
        report, _, _ = self._nominal_chain_case(reject_first=1)
        self.assertTrue(report["feasible"])
        self.assertEqual([a["name"] for a in report["moves"][0]["selection"]["assessments"]], ["default", "neutral_yaw"])
        blocked, attempts, _ = self._nominal_chain_case(all_fail=True)
        self.assertFalse(blocked["feasible"])
        self.assertEqual(len(attempts), 3)
        self.assertIn("true geometry failure", blocked["gaps"][0])

    def test_nominal_foot_replays_every_preparation_knot_and_never_waives_sole_geometry(self):
        import numpy as np
        from boulder_v1 import geometry_preflight, whole_body_motion
        from boulder_v1.schema import Limb
        from boulder_v1.transfers import TransferRequest
        from boulder_v1.foot_transfer import FootRequest
        bundle = support.build_exact_fixture(bench_job())
        seed = np.asarray(bundle.seed)
        reference = SimpleNamespace(qpos=seed)
        request = TransferRequest(Limb.LEFT_FOOT, "left_foot", "foot_target", bundle.scene.start_configuration,
                                  foot_request=FootRequest(Limb.LEFT_FOOT, "left_foot", "foot_target"))
        before = {k: getattr(bundle.data, k).copy() for k in support.FIELDS}
        for overlap_failure in (False, True):
            calls = []

            def support_check(*args, **kwargs):
                calls.append(1)
                if overlap_failure and len(calls) == 3:
                    raise ValueError("canonical sole overlap failed")
                return {}

            with support.no_native_steps(), ExitStack() as stack:
                for owner, name, callback in (
                    (whole_body_motion, "prepare_whole_body", lambda *a, **k: (None, (seed.copy(), seed.copy()), None)),
                    (geometry_preflight, "inspect_path_geometry", lambda *a, **k: SimpleNamespace(feasible=True, to_dict=lambda: dict(feasible=True))),
                    (support, "_check_nominal_support", support_check),
                    (support, "_assess_path", lambda *a, **k: dict(feasible=True, final_qpos=seed.tolist(), reason="synthetic full flight"))):
                    stack.enter_context(patch.object(owner, name, new=callback))
                report = support._preview_foot_reference(bundle, bench_job(), request, reference, SimpleNamespace(),
                    budget=SimpleNamespace(check=lambda: None))
            self.assertEqual(report["feasible"], not overlap_failure)
            self.assertFalse(report["native_source_support_observed"])
            self.assertTrue(report["requires_native_source_admission"])
            if overlap_failure:
                self.assertIn("sole overlap failed", report["failure"]["reason"])
            else:
                self.assertEqual(report["preparation_reference_match"]["intervals_checked"], 2000)
                self.assertTrue(report["preparation_reference_match"]["endpoint_hold_checked"])
                self.assertEqual(len(calls), 4002)
        for name in support.FIELDS:
            self.assertTrue(np.array_equal(before[name], getattr(bundle.data, name)))

    def test_offline_candidates_are_pure_geometry_not_live_native_admission(self):
        tree = ast.parse(Path(support.__file__).read_text())
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        preview = ast.unparse(functions["_nominal_preview"])
        hand = ast.unparse(functions["_preview_hand_reference"])
        self.assertIn("_candidate_motion(", preview)
        self.assertIn("foot_motion(", preview)
        self.assertNotIn("choose_hand_reference", preview)
        self.assertNotIn("choose_foot_reference", preview)
        self.assertNotIn("_admit_functional_candidate", preview)
        self.assertNotIn("snapshot.configuration", preview)
        self.assertNotIn("_assess_foot_candidate", preview)
        self.assertIn("reference_mode='timed'", preview)
        self.assertIn("preparation.qpos[1:]", hand)
        self.assertIn("foot_reference_goal", hand)
        self.assertNotIn("preparation_reference(", hand)
        self.assertNotIn("prepare_s=2", preview)

    def test_new_output_is_checked_before_expensive_work(self):
        with patch.object(support, "ROOT", self.folder):
            output = self.folder / "outputs/static/report.json"
            written = support.write_json(output, {"native_verified": False})
            self.assertEqual(support.read_json(output), written)
            with patch.object(support, "build_exact_fixture", side_effect=AssertionError("must not build")):
                with self.assertRaises(FileExistsError):
                    support.preflight_job(bench_job(), output=output)
                with self.assertRaises(ValueError):
                    support.preflight_job(bench_job(), output=self.folder / "src/forbidden.json")

    def test_json_receipts_detach_values_and_reject_tampering(self):
        with patch.object(support, "ROOT", self.folder):
            path = self.folder / "outputs/static/receipt.json"
            support.write_json(path, {"native_verified": False, "raw_status": "PATH_PLAN_INFEASIBLE"})
            receipt = json.loads(path.read_text())
            receipt["native_verified"] = True
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                support.read_json(path)


if __name__ == "__main__":
    unittest.main()
