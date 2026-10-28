"""Guarded all-limb reference contracts, never native transfer execution."""
import ast
from dataclasses import replace
import inspect
import unittest

import mujoco
import numpy as np

if "mj_step" not in getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install integration/rollout and IO guards before test imports")
GUARDS = mujoco._nonphysical_entries["mj_step"][1]

from boulder_v1.contact_ik import solve_foot_reference, solve_hand_reference
from boulder_v1.contact_motion import (RootReferenceGuide, initialize_contact_reference,
    sample_contact_reference, unloading_source_frame, assess_reference_interval, reference_twist)
from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.contact_reference import ContactContinuationSpec, plan_contact_alignment
from boulder_v1.foot_planning import FootPathSpec, plan_foot_path
from boulder_v1.foot_transfer import execute_foot_transfer, make_foot_transfer_fixture
from boulder_v1.geometry_preflight import contact_pairs
from boulder_v1.reference_control import ProjectionWorkspace
from boulder_v1.schema import Limb


class ContactMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, cls.scene, _, cls.seed = make_foot_transfer_fixture(.001)
        cls.pairs = contact_pairs(cls.model, cls.scene.start_configuration)
        cls.path = FootPathSpec(tracking_mode="contact")

    def setUp(self):
        self.assertFalse(GUARDS.violations)
        self.state = initialize_contact_reference(self.model, self.seed, self.seed, np.zeros(self.model.nv),
            self.scene.start_configuration, time_s=0.)
        self.workspace = ProjectionWorkspace(self.model)

    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    def sample(self, state, measured, *, phase="UNLOAD", guide=None, **options):
        return sample_contact_reference(self.model, measured, state, Limb.LEFT_FOOT,
            state.anchors[Limb.LEFT_FOOT], state.q_ref, dt=.001, spec=self.path,
            phase=phase, time_s=state.time_s, allowed_pairs=self.pairs, workspace=self.workspace,
            root_guide=guide, **options)

    def test_entire_one_second_coupled_root_cycle_preserves_all_four_limb_tasks(self):
        state = self.state
        qi = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        vi = self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]
        for tick in range(1000):
            measured = np.asarray(state.q_ref).copy()
            t = tick * .001
            signal = np.sin(2. * np.pi * t)
            measured[:3] = self.seed[:3] + .0003 * signal * np.array((1., .4, .2))
            measured[3:7] = self.seed[3:7]
            mujoco.mju_quatIntegrate(measured[3:7], .0002 * signal * np.array((.7, .3, 1.)), 1.)
            if tick % 2:
                measured[3:7] *= -1.  # Quaternion representation must not add root motion.
            before = measured.copy()
            proposed = self.sample(state, measured)
            self.assertTrue(proposed.feasible, (tick, proposed.failure))
            expected = (np.asarray(proposed.q_ref)[qi] - np.asarray(state.q_ref)[qi]) / .001
            np.testing.assert_array_equal(np.asarray(proposed.qd_ref)[vi], expected)
            self.assertLessEqual(np.max(np.abs(expected)), .5 + 1e-10)
            self.assertLessEqual(np.max(np.abs(expected - np.asarray(state.qd_ref)[vi])) / .001, 2. + 1e-7)
            self.assertTrue(all(row["feasible"] for row in proposed.metadata["task_residuals"]))
            self.assertEqual(proposed.governor_state.anchors, self.state.anchors)
            self.assertEqual(proposed.governor_state.contact_ids, self.state.contact_ids)
            np.testing.assert_array_equal(measured, before)
            np.testing.assert_array_equal(np.asarray(proposed.q_ref)[:7], self.seed[:7])
            state = proposed.governor_state
        self.assertEqual(state.accepted_index, 1000)
        self.assertAlmostEqual(state.time_s, 1.)

    def test_body_guide_is_phase_bound_not_an_actuated_root_or_a_per_tick_reset(self):
        raw = self.seed.copy()
        raw[0] += .03
        # Counterfactual geometrically closed posture at a later planned body
        # position. No physical data owner, trajectory or clock is advanced.
        for limb in Limb:
            solve = solve_foot_reference if limb.is_foot else solve_hand_reference
            solved = solve(self.model, raw, limb, self.state.anchors[limb], tolerance=1e-10)
            self.assertTrue(solved.converged, solved.reason)
            raw = np.asarray(solved.qpos).copy()
        guide = RootReferenceGuide((tuple(raw[:7]),), .001, 4.)
        motor_reference = raw.copy()
        motor_reference[:7] = self.seed[:7]
        state = replace(self.state, q_ref=tuple(motor_reference), time_s=4., accepted_index=4000,
            generation_root_qpos=tuple(raw[:7]), root_guide=guide, phase="UNLOAD")
        proposed = self.sample(state, raw, guide=guide)
        self.assertTrue(proposed.feasible, proposed.failure)
        np.testing.assert_array_equal(proposed.q_ref[:7], self.seed[:7])
        self.assertFalse(proposed.metadata["root_is_actuated"])
        self.assertTrue(proposed.metadata["root_guide_bound"])
        reset = RootReferenceGuide(guide.roots, guide.dt, guide.start_time_s)
        rejected = self.sample(proposed.governor_state, raw, guide=reset)
        self.assertFalse(rejected.feasible)
        self.assertIs(rejected.governor_state, proposed.governor_state)
        no_guide = replace(state, root_guide=None)
        rejected = self.sample(no_guide, raw)
        self.assertFalse(rejected.feasible)
        self.assertIn("correction limits", rejected.reason)

    def test_continuation_cannot_forge_anchors_or_derived_reserves(self):
        plan = plan_contact_alignment(self.model, self.seed, self.state.q_ref, self.state.qd_ref,
            dt=.001, spec=ContactContinuationSpec(alignment_s=.02), path_spec=self.path,
            foot_anchors=self.state.foot_anchors, contact_anchors=self.state.anchors, allowed_pairs=self.pairs)
        self.assertTrue(plan.feasible, plan.failure)
        envelopes = [dict(row) for row in plan.residual_envelopes]
        envelopes[1][Limb.LEFT_FOOT] = {**envelopes[1][Limb.LEFT_FOOT], "position_limit_m": .001}
        forged = replace(plan, residual_envelopes=envelopes)
        proposed = sample_contact_reference(self.model, self.seed, self.state, Limb.LEFT_FOOT,
            self.state.anchors[Limb.LEFT_FOOT], forged.qpos[1], dt=.001, spec=self.path,
            phase="SOURCE_ALIGNMENT", time_s=0., allowed_pairs=self.pairs,
            plan=forged, index=1, workspace=self.workspace)
        self.assertFalse(proposed.feasible)
        self.assertEqual(proposed.failure["stage"], "continuation_binding")
        self.assertIs(proposed.governor_state, self.state)

    def test_reference_clock_and_root_correction_fail_atomically(self):
        measured = self.seed.copy()
        measured[0] += .021
        rejected = self.sample(self.state, measured)
        self.assertFalse(rejected.feasible)
        self.assertEqual((rejected.q_ref, rejected.qd_ref), ((), ()))
        self.assertIs(rejected.governor_state, self.state)
        wrong_clock = replace(self.state, time_s=.01)
        proposed = sample_contact_reference(self.model, self.seed, wrong_clock, Limb.LEFT_FOOT,
            wrong_clock.anchors[Limb.LEFT_FOOT], wrong_clock.q_ref, dt=.001, spec=self.path,
            phase="UNLOAD", time_s=0., allowed_pairs=self.pairs)
        self.assertFalse(proposed.feasible)
        self.assertIs(proposed.governor_state, wrong_clock)

    def test_contact_mode_cannot_weaken_task_root_or_clearance_limits(self):
        for changed in (dict(landing_position_limit_m=.000251), dict(landing_rotation_limit_rad=.0011),
                        dict(tracking_position_limit_m=.0021), dict(root_translation_limit_m=.021),
                        dict(root_rotation_limit_rad=.051), dict(clearance_margin_m=.0009)):
            with self.assertRaises(ValueError):
                replace(self.path, **changed).validate(.001)

    def test_unloading_removes_reference_compression_before_the_original_release_window(self):
        geometry = canonical_geometry(self.scene.region(self.scene.start_configuration[Limb.LEFT_FOOT]))
        anchor = self.state.anchors[Limb.LEFT_FOOT]
        normal = np.asarray(geometry.foot_surface_frame.normal)
        compressed = Frame(tuple(np.asarray(anchor.position) - .0002 * normal), anchor.rotation)
        self.assertEqual(unloading_source_frame(self.model, Limb.LEFT_FOOT, compressed, geometry, 0., 2.), compressed)
        end = unloading_source_frame(self.model, Limb.LEFT_FOOT, compressed, geometry, 2., 2.)
        self.assertGreater(np.linalg.norm(np.asarray(end.position) - compressed.position), .0002)
        gate = next(x for x in np.linspace(0., 1., 10001) if x ** 3 * (10. - 15. * x + 6. * x * x) >= .95)
        at_window = unloading_source_frame(self.model, Limb.LEFT_FOOT, compressed, geometry, 2. * gate, 2.)
        np.testing.assert_array_equal(at_window.position, end.position)
        solved = solve_foot_reference(self.model, self.seed, Limb.LEFT_FOOT, end, tolerance=1e-10)
        self.assertTrue(solved.converged, solved.reason)
        scratch = mujoco.MjData(self.model)
        scratch.eq_active[:] = False
        scratch.qpos[:] = solved.qpos
        mujoco.mj_kinematics(self.model, scratch)
        gap = mujoco.mj_geomDistance(self.model, scratch, self.model.geom("left_foot_geom").id,
            self.model.geom("geom_" + self.scene.start_configuration[Limb.LEFT_FOOT]).id, 1., None)
        self.assertGreaterEqual(gap, 1e-6 - 1e-10)
        self.assertLessEqual(gap, 1e-6 + 1e-10)
        with self.assertRaises(ValueError):
            invalid = Frame(tuple(np.asarray(anchor.position) - .0011 * normal), anchor.rotation)
            unloading_source_frame(self.model, Limb.LEFT_FOOT, invalid, geometry, 1., 2.)

    def test_actual_hand_clearance_cannot_be_inferred_from_a_cleared_reference(self):
        moving = Limb.RIGHT_HAND
        anchor = self.state.anchors[moving]
        target = Frame(tuple(np.asarray(anchor.position) + .01 * np.asarray(anchor.normal)), anchor.rotation)
        cleared = solve_hand_reference(self.model, self.seed, moving, target, tolerance=1e-10)
        self.assertTrue(cleared.converged, cleared.reason)
        supports = contact_pairs(self.model, {l: h for l, h in self.scene.start_configuration.items() if l != moving})
        before = self.seed.copy()
        rejected = assess_reference_interval(self.model, self.seed, cleared.qpos, dt=.001, allowed_pairs=supports)
        self.assertFalse(rejected["feasible"])
        self.assertFalse(rejected["actual_geometry"]["feasible"])
        admitted = assess_reference_interval(self.model, cleared.qpos, cleared.qpos, dt=.001, allowed_pairs=supports)
        self.assertTrue(admitted["feasible"], admitted)
        np.testing.assert_array_equal(self.seed, before)

    def test_preparation_bias_is_a_preference_inside_tubes_not_projected_away(self):
        nominal = self.seed.copy()
        knee = int(self.model.joint("left_knee").qposadr[0])
        nominal[knee] += 1e-6
        guide = RootReferenceGuide((tuple(self.seed[:7]), tuple(self.seed[:7])), .001, 0.)
        proposed = sample_contact_reference(self.model, self.seed, self.state, Limb.LEFT_FOOT,
            self.state.anchors[Limb.LEFT_FOOT], nominal, dt=.001, spec=self.path,
            phase="UNLOAD", time_s=0., allowed_pairs=self.pairs, workspace=self.workspace, root_guide=guide)
        self.assertTrue(proposed.feasible, proposed.failure)
        self.assertEqual(proposed.q_ref[knee], nominal[knee])
        self.assertTrue(all(row["feasible"] for row in proposed.metadata["task_residuals"]))

    def test_bridge_world_twist_composes_base_and_motor_motion_without_a_frozen_root_velocity(self):
        scratch = mujoco.MjData(self.model)
        scratch.eq_active[:] = False
        scratch.qpos[:] = self.seed
        mujoco.mj_kinematics(self.model, scratch)
        mujoco.mj_comPos(self.model, scratch)
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, scratch, jp, jr, self.model.site("left_foot_site").id)
        root_velocity = np.array((0., 0., .0002, 0., 0., 0.))
        dofs = self.model.jnt_dofadr[[self.model.joint("left_" + n).id for n in
            ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]]
        rate = np.zeros(self.model.nv)
        matrix = np.vstack((jp, jr))
        rate[dofs] = np.linalg.solve(matrix[:, dofs], -matrix[:, :6] @ root_velocity)
        world = reference_twist(self.model, self.seed, self.seed, rate, Limb.LEFT_FOOT, root_velocity)
        np.testing.assert_allclose(world, np.zeros(6), atol=1e-14, rtol=0)
        begin = self.state.anchors[Limb.LEFT_FOOT]
        target = Frame(tuple(np.asarray(begin.position) + .01 * np.asarray(begin.normal)), begin.rotation)
        path = replace(self.path, lift_s=.1, separation_s=.02, reach_s=.1)
        support = contact_pairs(self.model, {l: h for l, h in self.scene.start_configuration.items() if l != Limb.LEFT_FOOT})
        source = contact_pairs(self.model, {Limb.LEFT_FOOT: self.scene.start_configuration[Limb.LEFT_FOOT]})[0]
        planned = plan_foot_path(self.model, self.seed, Limb.LEFT_FOOT, begin, target, path, dt=.001,
            initial_velocity=rate, measured_qpos=self.seed, allowed_pairs=support, source_pair=source,
            reference_continuation=ContactContinuationSpec(), reference_world_velocity=world)
        self.assertTrue(planned.feasible, planned.reason)
        self.assertEqual(planned.metadata["source_departure"]["representation"], "world_task_curve")
        self.assertTrue(planned.metadata["nominal_motor_guides_only"])
        approximate_velocity = (np.asarray(planned.bridge_frames[0].position) - begin.position) / .001
        self.assertLess(np.linalg.norm(approximate_velocity), 1e-6)

    def test_foot_owner_adopts_contact_history_only_after_completed_native_interval(self):
        tree = ast.parse(inspect.getsource(inspect.unwrap(execute_foot_transfer)))
        step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "step")
        completed = next(n for n in ast.walk(step) if isinstance(n, ast.Call)
                         and ast.unparse(n.func) == "manager.completed_native_step")
        guarded = [n for n in ast.walk(step) if isinstance(n, ast.If) and ast.unparse(n.test) == "contact_tracking and time_advanced"]
        adoption = next(n for n in guarded if "next_coordinated_state" in ast.unparse(n))
        self.assertGreater(adoption.lineno, completed.lineno)
