"""Static-only allocation evidence: no stepping, episode setup, or artifact reads."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import math
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from boulder_v1.contact_geometry import canonical_geometry
from boulder_v1.mjcf_builder import build_mjcf
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.schema import Affordance, BoulderScene, ClimberProfile, ContactRegion, Limb, SourceType
from boulder_v1.static_control import estimate_static_feedforward
from boulder_v1.static_state import StaticReference, _foot_residual, _integration_state
from boulder_v1.support_allocation import (
    allocate_support_forces, current_allocation_mode, support_allocation_scope,
)


# Literal zero-velocity Jacobian/bias inputs from the final recorded poses in
# climbing-skills-recovery-remaining-v1/jobs/{cap-weak-B,cap-low-B}. These are
# portable numeric evidence, NOT MuJoCo objects or native feasibility fixtures.
# The six unsupported right-leg motor rows are exactly zero, not thresholded.
HISTORICAL = {
    "weak-B": {
        "result_sha256": "20446866784ee44449c38bda424582de3a0430c7a5af6e15f6c23c988b48602e",
        "angular_root": (
            (.0674046252502264, .8697184679369833, .08538458063567965,
             -.01698962707365924, -.36681766237718405, .3697405389411371,
             -.006186834123173971, -.23407507077446685, .4010403168444256),
            (-.8696059897326042, .05971342589015194, .1417261864658802,
             .3546848701042293, -.03689199476582048, .22072968687618677,
             .21024043511979867, -.007083228767626742, -.1976383441221141),
            (-.054939505851389, -.11339514571029691, -.003960253122364418,
             -.4022331967028333, -.20124271371912072, .000495230578036385,
             -.3954553523634978, .22174175776813151, .02015996475830246)),
        "root_bias": (0., 0., 768.123, 26.48769950884321, -10.31260627848266, 1.2084536060927127),
        "waist": (
            (-.4022331967028333, -.20124271371912072, .0004952305780363847,
             -.3954553523634978, .22174175776813151, .02015996475830246),
            (-.006384635443427232, -.22535038265448834, .3759535723823819,
             .004516793115345174, -.0926281777941455, .4075390378919242),
            (.18602660349091532, -.03973609388255128, .22451609481296725,
             .04235548312052258, .018108811805951038, -.1916098914624313)),
        "left_arm": (
            (.013850986973540105, .04416942230796922, .40612445724247104),
            (-.2846534430773846, .008782037458622577, .023705246659890156),
            (-.29368174718270856, .0018459363337270662, -.04143029036855113),
            (-.03188214794257894, -.20158939291329273, .21701715452292578),
            (-.005585991483129028, .00023791964624531037, .03960732373428355)),
        "right_arm": (
            (.024790881064006887, .17788165578775986, .4378214126976133),
            (-.36317965577123534, .01884628931507007, .025559862713659398),
            (-.3032427185904328, .002652265369168988, -.010757689268888038),
            (-.01122261968910083, -.09487650450850008, .2929569685646359),
            (-.0014271004241489214, -.0010870846792560285, .03995975014035402)),
        "left_leg": (
            (.06369493319961742, .8209085126288915, .08318766286031436),
            (-.8051636280357092, .06339598998992206, .013014295717468094),
            (.18117307125244575, .00497589415677735, -.0009664582007759479),
            (-.00031950904823021663, -.424965652592304, .049080152561940725),
            (.0007849576465969233, .03573553746262925, .045258073167306664),
            (-.035828972303843964, 9.146708375948288e-05, -.005178856962276879)),
        "motor_bias": (
            .31317419590311246, 8.1026724998469, -1.8667337863586138,
            8.457152140523075, .012231727760493527, -.4897867840294836, 2.4227835584538, .16027598640624507,
            8.022649530869417, .3350525736257879, -.12613335936079295, 3.388175650476577, .1617021239117098,
            8.305310341153518, 1.288354680988661, -.09285058704884097, 2.6472844101808373, .4120087841945106,
            7.124655694656923e-05, 12.296971416031408, -6.964544331330163, 2.232492977799269,
            5.391047944519762, .4001369255940221, -.00039921798866737745),
        "capacities": (414.8775367011087, 89.17084175503713),
        "legacy_right_load": 89.17245820715328,
        "witness": (76.64484754892413, -49.79176680443086, 696.8724609262606,
                    -53.50494587407367, 95.83729658865093, 4.015668267819843,
                    -23.13990167485045, -46.04552978421998, 67.23487080591963),
    },
    "low-B": {
        "result_sha256": "aa751aa030a9d9bdc28705ce29692b8d22431082693adf4ad292a93e3dc926c3",
        "angular_root": (
            (.0633338782143674, .8704766340639776, .08779155418976137,
             -.019369164912840346, -.36713485719696565, .37195917728739153,
             -.009108707026184876, -.2300363503612411, .40168762097448474),
            (-.8713853994237171, .056988512592538634, .1377824587338893,
             .3551427818127545, -.03428688926258162, .22332583185685936,
             .2106202144799813, -.007364559064752665, -.19527136473452716),
            (-.061892931159369606, -.1180404673762111, -.0038663039698244497,
             -.4016162328989972, -.20176040823925567, -.0021506445910280253,
             -.3957368438165174, .22002652465116088, .014908645310728991)),
        "root_bias": (0., 0., 768.123, 31.30824313179176, -1.0189848691151684, .6013490963575243),
        "waist": (
            (-.4016162328989974, -.20176040823925578, -.0021506445910280257,
             -.39573684381651764, .220026524651161, .014908645310728991),
            (-.0096052502960268, -.22556503963600705, .3771601972342221,
             .000910734911051629, -.0885143509147682, .40762875383044),
            (.1862401748965542, -.03804140758651893, .2258876835758967,
             .04244998480098726, .017197441794924165, -.1905862170492639)),
        "left_arm": (
            (.010159538096694096, .04445339620086458, .40601855173645607),
            (-.28453852529174983, .00820142122825765, .020915023163741664),
            (-.293340733316131, .0012559640402251687, -.04388196537958021),
            (-.033298401383036996, -.2016316320495285, .21682108625782417),
            (-.005917081705325435, .00018164387876179466, .03955951402120372)),
        "right_arm": (
            (.02069070899152848, .1819145555041981, .4365311218338436),
            (-.3637016807456843, .017633274923345293, .02308814099586265),
            (-.30310490363813014, .0011783622828391571, -.013113865235550318),
            (-.013066617858282427, -.09219718973146612, .2937283696804739),
            (-.0017314461907468534, -.0007025615064297774, .03995633243202168)),
        "left_leg": (
            (.05983436487628558, .8216399886011623, .085858818735589),
            (-.8080827451431637, .05895985670601189, .009485076599975703),
            (.1722363084137501, .00023815904270596544, -.0006797718852465939),
            (.00042849550304108566, -.42430416828735673, .043348228553368146),
            (.0002064877087323559, .035820370313175864, .054016731816759894),
            (-.035827265376583095, -2.0763353023295198e-05, 5.379182677567318e-06)),
        "motor_bias": (
            .20331856797660994, 8.426539507296239, -1.294245825883325,
            8.453104869256547, -.07502612467821024, -.5186979228251847, 2.420699349159674, .16008251842605348,
            7.965627340718779, .257621113518951, -.15376625599853622, 3.398043084757241, .16168829372772997,
            7.98047174458149, .7648618546271511, -.025425428504035175, 2.734112661238444, .41204276039760074,
            3.181451546474534e-05, 16.853051466732857, .513094788922098, .275377092866373,
            5.951068939496869, .3471807559040614, 2.0680369214209904e-05),
        "capacities": (375.2025205701859, 81.96787667395684),
        "legacy_right_load": 81.96810313850624,
        "witness": (68.45169610715698, -46.93935558274097, 697.3815597970088,
                    -47.63301403962915, 86.85661845757893, 7.205222505038234,
                    -20.81868206752778, -39.91726287483799, 63.53621769795294),
    },
}


def historical_problem(name):
    frozen = HISTORICAL[name]
    rows = np.zeros((25, 9))
    rows[:3, 3:] = frozen["waist"]
    rows[3:8, 3:6] = frozen["left_arm"]
    rows[8:13, 6:9] = frozen["right_arm"]
    rows[13:19, :3] = frozen["left_leg"]
    return {"root": np.vstack((np.tile(np.eye(3), (1, 3)), frozen["angular_root"])),
        "root_bias": np.array(frozen["root_bias"]),
        "nominal": np.array((0., 0., 691.3107000000001, 0., 0., 38.406150000000004, 0., 0., 38.406150000000004)),
        "foot_constraints": {0: (np.eye(3), .9)},
        "hand_capacities": dict(zip((1, 2), frozen["capacities"])),
        "motor_rows": rows, "motor_bias": np.array(frozen["motor_bias"]),
        "motor_limits": np.array((90., 110., 90., 85., 85., 75., 65., 35., 85., 85., 75., 65., 35.,
                                  140., 110., 80., 130., 55., 40., 140., 110., 80., 130., 55., 40.))}


def synthetic_problem():
    blocks = []
    for x, y, z in ((0., 0., 0.), (-1., 0., 1.), (1., 0., 1.)):
        blocks.append(np.vstack((np.eye(3), ((0., -z, y), (z, 0., -x), (-y, x, 0.)))))
    root = np.concatenate(blocks, axis=1)
    return {"root": root, "root_bias": np.array((0., 0., 12., 0., 0., 0.)),
        "nominal": np.array((0., 0., 2., 0., 0., 5., 0., 0., 5.)),
        "foot_constraints": {0: (np.eye(3), .9)}, "hand_capacities": {1: 100., 2: 100.},
        "motor_rows": np.zeros((1, 9)), "motor_bias": np.zeros(1), "motor_limits": np.ones(1) * 100.}


def legacy_force(problem):
    root, nominal = problem["root"], problem["nominal"]
    return nominal + np.linalg.lstsq(root, problem["root_bias"] - root @ nominal, rcond=None)[0]


class StaticOnlyTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        for name in ("mj_step", "mj_step1", "mj_step2", "mj_resetData", "mj_resetDataKeyframe"):
            stack.enter_context(patch.object(mujoco, name, side_effect=AssertionError("No native integration/reset")))
        for name in ("boulder_v1.grasp.initialize_episode", "boulder_v1.static_state.initialize_episode",
                     "boulder_v1.grasp.GraspManager.attach"):
            stack.enter_context(patch(name, side_effect=AssertionError("No new native episode/capture")))

    def assert_admissible(self, problem, force):
        self.assertTrue(np.isfinite(force).all())
        self.assertLessEqual(np.max(np.abs(problem["root"] @ force - problem["root_bias"])), 1e-8)
        for index, (rotation, mu) in problem["foot_constraints"].items():
            local = np.asarray(rotation).T @ force[3 * index:3 * index + 3]
            self.assertGreater(local[2], 5.)
            self.assertLessEqual(np.abs(local[:2]).sum(), mu * local[2])
        for index, capacity in problem["hand_capacities"].items():
            self.assertLessEqual(np.linalg.norm(force[3 * index:3 * index + 3]), capacity)
        torque = problem["motor_bias"] - problem["motor_rows"] @ force
        self.assertTrue(np.all(np.abs(torque) <= problem["motor_limits"]))


class AllocationTests(StaticOnlyTests):
    def test_raw_historical_counterexamples_and_independent_witnesses(self):
        for name, frozen in HISTORICAL.items():
            with self.subTest(name=name):
                problem = historical_problem(name)
                original = legacy_force(problem)
                self.assertEqual(np.linalg.matrix_rank(problem["root"]), 6)
                self.assertAlmostEqual(np.linalg.norm(original[6:]), frozen["legacy_right_load"], places=11)
                self.assertGreater(np.linalg.norm(original[6:]), problem["hand_capacities"][2])
                witness = np.array(frozen["witness"])
                self.assert_admissible(problem, witness)
                self.assertGreaterEqual(problem["hand_capacities"][2] - np.linalg.norm(witness[6:]), 4.)
                force, diagnostics = allocate_support_forces(**problem)
                self.assert_admissible(problem, force)
                self.assertEqual(diagnostics["status"], "CONSTRAINED_CANDIDATE_ADMITTED")
                self.assertLessEqual(diagnostics["iterations"], 2000)
                self.assertLess(np.linalg.norm(force - problem["nominal"]),
                                np.linalg.norm(witness - problem["nominal"]))
                self.assertFalse(diagnostics["native_feasibility_certified"])
                self.assertFalse(diagnostics["predictor_feedback_headroom_certified"])
                np.testing.assert_array_equal(force, allocate_support_forces(**problem)[0])

    def test_bounded_capacity_sweeps_are_continuous_and_fresh(self):
        for name in HISTORICAL:
            problem = historical_problem(name)
            original = legacy_force(problem)
            capacities = np.linspace(np.linalg.norm(original[6:]) + .5, problem["hand_capacities"][2] * .9, 17)
            forces = []
            for capacity in capacities:
                problem["hand_capacities"][2] = capacity
                force, _ = allocate_support_forces(**problem)
                self.assert_admissible(problem, force)
                forces.append(force)
            for i in range(1, len(forces)):
                self.assertLess(np.linalg.norm(forces[i] - forces[i - 1]), 5. * abs(capacities[i] - capacities[i - 1]))
            for capacity, expected in zip(reversed(capacities), reversed(forces)):
                problem["hand_capacities"][2] = capacity
                np.testing.assert_array_equal(allocate_support_forces(**problem)[0], expected)
            np.testing.assert_array_equal(forces[0], original)
            near = []
            for delta in (1e-4, -1e-4):
                problem["hand_capacities"][2] = np.linalg.norm(original[6:]) + delta
                near.append(allocate_support_forces(**problem)[0])
            self.assertLess(np.linalg.norm(near[1] - near[0]), 1e-3)

    def test_both_hand_balls_and_asymmetric_bounds(self):
        for capacities in ({1: 1.5, 2: 1.5}, {1: .75, 2: 1.5}):
            problem = synthetic_problem()
            problem["hand_capacities"] = capacities
            force, _ = allocate_support_forces(**problem)
            self.assert_admissible(problem, force)
            for index, capacity in capacities.items():
                self.assertAlmostEqual(np.linalg.norm(force[3 * index:3 * index + 3]), capacity, places=7)

    def test_zero_capacities_are_exact_zero_balls(self):
        problem = synthetic_problem()
        problem["hand_capacities"] = {1: 0., 2: 0.}
        force, _ = allocate_support_forces(**problem)
        self.assert_admissible(problem, force)
        np.testing.assert_array_equal(force[3:], np.zeros(6))

    def test_extreme_finite_foot_arithmetic_never_admits_inf_or_nan_margins(self):
        rotation = np.array(((2.**-.5, -2.**-.5, 0.), (2.**-.5, 2.**-.5, 0.), (0., 0., 1.)))
        for vector, frame, mu in (((1e308, 1e308, 1e308), np.eye(3), 1.8),
                                  ((1e308, 0., 1.1e308), np.eye(3), 1.8),
                                  ((1e308, 1e308, 1e307), np.eye(3), 1.),
                                  ((1.5e308, 1.5e308, 10.), rotation, 1.)):
            with self.subTest(vector=vector, mu=mu), np.errstate(all="raise"):
                problem = synthetic_problem()
                problem["root"][:] = 0.; problem["root_bias"][:] = 0.
                problem["nominal"][:] = (*vector, 0., 0., 0., 0., 0., 0.)
                problem["foot_constraints"] = {0: (frame, mu)}
                self.assertTrue(np.isfinite(problem["nominal"]).all())
                with self.assertRaisesRegex(ValueError, "ALLOCATION_UNRESOLVED.*nonfinite"):
                    allocate_support_forces(**problem)

    def test_extreme_finite_root_torque_and_hand_norm_fail_closed(self):
        for field in ("root", "motor_force", "motor_utilization", "hand_norm"):
            with self.subTest(field=field), np.errstate(all="raise"):
                problem = synthetic_problem()
                problem["root"][:] = 0.; problem["root_bias"][:] = 0.
                problem["nominal"][:] = (0., 0., 10., 0., 0., 0., 0., 0., 0.)
                if field == "root": problem["root"][0, 2] = 1e308
                elif field == "motor_force": problem["motor_rows"][0, 2] = 1e308
                elif field == "motor_utilization":
                    problem["motor_bias"][:] = 1e308; problem["motor_limits"][:] = 1e-200
                else:
                    problem["nominal"][3:6] = (1.7e308, 1.7e308, 0.)
                    problem["hand_capacities"][1] = 1.7e308
                with self.assertRaisesRegex(ValueError, "ALLOCATION_UNRESOLVED.*nonfinite"):
                    allocate_support_forces(**problem)

    def test_large_finite_hypot_is_not_rejected_due_to_squaring_overflow(self):
        problem = synthetic_problem()
        problem["root"][:] = 0.; problem["root_bias"][:] = 0.
        problem["nominal"][:] = (0., 0., 10., 1e308, 1e308, 1e308, 0., 0., 0.)
        problem["hand_capacities"][1] = 1.79e308
        with np.errstate(all="raise"):
            force, diagnostics = allocate_support_forces(**problem)
        np.testing.assert_array_equal(force, problem["nominal"])
        self.assertEqual(diagnostics["iterations"], 0)
        self.assertTrue(math.isfinite(diagnostics["hands"][1]["load_N"]))
        self.assertEqual(diagnostics["hands"][1]["load_N"], math.hypot(1e308, 1e308, 1e308))

    def test_tiny_hand_blocks_cannot_disappear_in_zero_capacity_assessment(self):
        for capacity in (0., 1e-210):
            with self.subTest(capacity=capacity), np.errstate(all="raise"):
                problem = synthetic_problem()
                problem["root"][:] = 0.; problem["root_bias"][:] = 0.
                problem["nominal"][:] = (0., 0., 10., 1e-200, 0., 0., 0., 0., 0.)
                problem["hand_capacities"][1] = capacity
                force, diagnostics = allocate_support_forces(**problem)
                self.assertEqual(diagnostics["status"], "CONSTRAINED_CANDIDATE_ADMITTED")
                self.assertLessEqual(math.hypot(*force[3:6]), capacity)
                self.assertGreater(diagnostics["distance_from_nominal_N"], 0.)
                if capacity == 0.:
                    np.testing.assert_array_equal(force[3:6], np.zeros(3))
                else:
                    self.assertGreater(math.hypot(*force[3:6]), 0.)

    def test_tiny_positive_ball_projection_does_not_underflow_its_scale_to_zero(self):
        problem = synthetic_problem()
        problem["root"][:] = 0.; problem["root_bias"][:] = 0.
        problem["nominal"][:] = (0., 0., 10., 1e308, 0., 0., 0., 0., 0.)
        problem["hand_capacities"][1] = 1e-200
        with np.errstate(all="raise"):
            force, diagnostics = allocate_support_forces(**problem)
        self.assertGreater(math.hypot(*force[3:6]), 0.)
        self.assertLessEqual(math.hypot(*force[3:6]), 1e-200)
        self.assertTrue(math.isfinite(diagnostics["distance_from_nominal_N"]))

    def test_nonfinite_distance_norm_is_unresolved_not_a_feasibility_claim(self):
        problem = synthetic_problem()
        problem["root"][:] = 0.; problem["root_bias"][:] = 0.
        problem["nominal"][:] = (0., 0., 10., 0., 0., 0., 0., 0., 0.)
        problem["hand_capacities"] = {1: 1.7e308, 2: 1.7e308}
        delta = np.array((0., 0., 0., 1e308, 1e308, 0., 1e308, 1e308, 0.))
        with patch("numpy.linalg.lstsq", new=lambda *a, **kw: (delta.copy(), None, None, None)):
            with self.assertRaisesRegex(ValueError, "ALLOCATION_UNRESOLVED.*nonfinite"):
                allocate_support_forces(**problem)

    def test_compression_bound_is_strict_and_inward(self):
        problem = synthetic_problem()
        force, _ = allocate_support_forces(**problem)
        self.assert_admissible(problem, force)
        self.assertGreater(force[2], 5.)
        self.assertLess(force[2], 5. + 1e-7)

    def test_foot_pyramid_is_not_relaxed_to_l2_and_rotates_with_surface(self):
        for angle in (0., .4):
            problem = synthetic_problem()
            nominal = np.array((6., 6., 10., -3., -3., 1., -3., -3., 1.))
            self.assertLess(np.linalg.norm(nominal[:2]), .9 * nominal[2])
            self.assertGreater(np.abs(nominal[:2]).sum(), .9 * nominal[2])
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array(((c, 0., s), (0., 1., 0.), (-s, 0., c)))
            blocks = np.kron(np.eye(3), rotation)
            problem["root_bias"] = problem["root"] @ nominal
            problem["root"] = problem["root"] @ blocks.T
            problem["nominal"] = blocks @ nominal
            problem["foot_constraints"] = {0: (rotation, .9)}
            force, diagnostics = allocate_support_forces(**problem)
            self.assert_admissible(problem, force)
            self.assertEqual(diagnostics["status"], "CONSTRAINED_CANDIDATE_ADMITTED")

    def test_motor_redistribution_is_balanced_not_torque_clipping(self):
        for sign in (-1., 1.):
            problem = synthetic_problem()
            problem["motor_rows"][0, 5] = sign
            problem["motor_bias"][:] = sign * .5
            problem["motor_limits"][:] = 1.
            self.assertGreater(abs((problem["motor_bias"] - problem["motor_rows"] @ legacy_force(problem))[0]), 1.)
            force, _ = allocate_support_forces(**problem)
            self.assert_admissible(problem, force)
            self.assertAlmostEqual(force[5], 1.5, places=7)

    def test_existing_admissible_candidate_is_exact_even_at_boundaries(self):
        problem = synthetic_problem()
        problem["nominal"][:] = (0., 0., 10., 0., 0., 1., 0., 0., 1.)
        problem["hand_capacities"] = {1: 1., 2: 1.}
        problem["motor_rows"][0, 5] = 1.
        problem["motor_limits"][:] = 1.
        force, diagnostics = allocate_support_forces(**problem)
        np.testing.assert_array_equal(force, legacy_force(problem))
        self.assertEqual(diagnostics["iterations"], 0)
        self.assertEqual(diagnostics["status"], "LEGACY_CANDIDATE_ADMITTED")
        # Preserve the legacy friction acceptance tolerance on its fast path.
        problem["nominal"][:3] = (4.5 + 5e-9, 4.5, 10.)
        problem["root_bias"] = problem["root"] @ problem["nominal"]
        force, diagnostics = allocate_support_forces(**problem)
        np.testing.assert_array_equal(force, problem["nominal"])
        self.assertEqual(diagnostics["iterations"], 0)

    def test_inconsistent_rows_and_budget_fail_closed_without_infeasibility_claim(self):
        problem = synthetic_problem()
        problem["root"][5] = 0.
        problem["root_bias"][5] = 1.
        with self.assertRaisesRegex(ValueError, "ALLOCATION_UNRESOLVED"):
            allocate_support_forces(**problem)
        problem = synthetic_problem()
        with self.assertRaisesRegex(ValueError, "ALLOCATION_UNRESOLVED.*exhausted 1 iterations"):
            allocate_support_forces(**problem, max_iterations=1)
        problem["hand_capacities"] = {1: 0., 2: 0.}
        problem["motor_rows"][0, 2] = 1.
        problem["motor_limits"][:] = 10.
        with self.assertRaisesRegex(ValueError, "ALLOCATION_UNRESOLVED.*not a global infeasibility certificate"):
            allocate_support_forces(**problem, max_iterations=100)
        problem["motor_rows"][:] = 0.
        problem["motor_bias"][:] = 11.
        with self.assertRaisesRegex(ValueError, "ALLOCATION_UNRESOLVED.*motor row"):
            allocate_support_forces(**problem)

    def test_arrays_bounds_and_frozen_evidence_are_not_mutated(self):
        frozen_before = deepcopy(HISTORICAL)
        for name in HISTORICAL:
            problem = historical_problem(name)
            before = deepcopy(problem)
            allocate_support_forces(**problem)
            for key in ("root", "root_bias", "nominal", "motor_rows", "motor_bias", "motor_limits"):
                np.testing.assert_array_equal(problem[key], before[key])
            np.testing.assert_array_equal(problem["foot_constraints"][0][0], before["foot_constraints"][0][0])
            self.assertEqual(problem["hand_capacities"], before["hand_capacities"])
        self.assertEqual(HISTORICAL, frozen_before)

    def test_invalid_arrays_bounds_and_budgets(self):
        for update in ({"root": np.zeros((5, 9))}, {"root_bias": np.full(6, np.nan)},
                       {"nominal": np.ones(8)}, {"motor_limits": np.array((-1.,))},
                       {"motor_rows": np.zeros((2, 9))}, {"hand_capacities": {1: -1., 2: 1.}},
                       {"hand_capacities": {1: np.inf, 2: 1.}}, {"hand_capacities": {True: 1., 2: 1.}},
                       {"hand_capacities": {1: 1.}}, {"foot_constraints": {0: (np.eye(3), 2.)}},
                       {"foot_constraints": {0: (np.ones((3, 3)), .9)}}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                allocate_support_forces(**(synthetic_problem() | update))
        for budget in (0, -1, True, 1.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                allocate_support_forces(**synthetic_problem(), max_iterations=budget)


class AllocationScopeTests(StaticOnlyTests):
    def test_nested_scopes_restore_on_error_and_reject_unknown_modes(self):
        self.assertEqual(current_allocation_mode(), "legacy")
        with self.assertRaisesRegex(RuntimeError, "test"):
            with support_allocation_scope("constrained"):
                self.assertEqual(current_allocation_mode(), "constrained")
                with support_allocation_scope("legacy"):
                    self.assertEqual(current_allocation_mode(), "legacy")
                self.assertEqual(current_allocation_mode(), "constrained")
                raise RuntimeError("test")
        self.assertEqual(current_allocation_mode(), "legacy")
        for mode in (None, "", "other", 1, []):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                with support_allocation_scope(mode):
                    self.fail("Invalid scope entered")
        self.assertEqual(current_allocation_mode(), "legacy")

    def test_threads_do_not_share_modes(self):
        barrier = Barrier(2)

        def scoped():
            with support_allocation_scope("constrained"):
                barrier.wait(timeout=5.)
                barrier.wait(timeout=5.)
                return current_allocation_mode()

        def unscoped():
            barrier.wait(timeout=5.)
            mode = current_allocation_mode()
            barrier.wait(timeout=5.)
            return mode

        with support_allocation_scope("constrained"), ThreadPoolExecutor(max_workers=2) as pool:
            one, two = pool.submit(scoped), pool.submit(unscoped)
            self.assertEqual(one.result(timeout=10.), "constrained")
            self.assertEqual(two.result(timeout=10.), "legacy")
        self.assertEqual(current_allocation_mode(), "legacy")


def scratch_fixture():
    """Compile/FK only: no capture, initialize_static_reference, or native owner."""
    profile = ClimberProfile("allocation_static_only")
    empty_scene = BoulderScene("MuJoCo x horizontal, y forward, z up", 1., (), ())
    empty = mujoco.MjModel.from_xml_string(build_mjcf(empty_scene, profile))
    seed = empty.qpos0.copy()
    for side in ("left", "right"):
        for name, value in (("shoulder_pitch", .4552166055870669), ("elbow", 1.7302576317772573),
                            ("wrist", -.6146779105694292), ("hip_pitch", np.pi / 6.),
                            ("knee", np.pi / 3.), ("ankle_pitch", np.pi / 6.)):
            seed[empty.joint(f"{side}_{name}").qposadr[0]] = value
    scratch = mujoco.MjData(empty)
    scratch.qpos[:] = seed
    mujoco.mj_forward(empty, scratch)
    regions = []
    for limb in Limb:
        point = scratch.site(f"{limb.value.lower()}_site").xpos.copy()
        point += (0., 0., -.041) if limb.is_foot else (0., .026, 0.)
        regions.append(ContactRegion(limb.value.lower(), SourceType.HOLD, tuple(point), (0., -1., 0.), .9,
            frozenset((Affordance.STEP if limb.is_foot else Affordance.GRASP,)),
            radius=.06 if limb.is_foot else .02, half_size=(.06, .05, .03) if limb.is_foot else None))
    intent = {limb: limb.value.lower() for limb in Limb}
    scene = BoulderScene(empty_scene.coordinate_system, 1., (), tuple(regions), intent)
    model = mujoco.MjModel.from_xml_string(build_mjcf(scene, profile))
    data = mujoco.MjData(model)
    data.qpos[:] = seed
    mujoco.mj_forward(model, data)
    residuals = tuple(_foot_residual(model, data, limb, scene.region(intent[limb]),
                                    canonical_geometry(scene.region(intent[limb])))
                      for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT))
    joints = model.actuator_trnid[:, 0]
    reference = StaticReference(tuple(seed), {model.joint(int(j)).name: float(seed[model.jnt_qposadr[j]])
                                             for j in joints}, intent, residuals)
    return model, data, scene, profile, reference


class EstimatorTests(StaticOnlyTests):
    def setUp(self):
        super().setUp()
        self.model, self.data, self.scene, self.profile, self.reference = scratch_fixture()

    def motion(self, **kwargs):
        return estimate_support_torques(self.model, self.scene, self.profile, self.reference.qpos,
                                        self.reference.contact_intent, **kwargs)

    def static(self, **kwargs):
        return estimate_static_feedforward(self.model, self.scene, self.profile, self.reference, **kwargs)

    def test_constrained_support_evidence_labels_unchanged_legacy_counterfactuals(self):
        from boulder_v1.transfer_feasibility import _support_evidence
        capacity = math.hypot(*self.motion()["forces_world_N"][-1]) * .9
        options = {"grip_capacities": {Limb.RIGHT_HAND: capacity}}
        args = (self.model, self.scene, self.profile, self.reference.qpos, self.reference.contact_intent)
        legacy = _support_evidence(*args, **options)
        self.assertFalse(legacy["admitted"])
        self.assertNotIn("proposed_allocation_scope", legacy)
        with support_allocation_scope("constrained"):
            constrained = _support_evidence(*args, **options)
        self.assertTrue(constrained["admitted"], constrained.get("reason"))
        self.assertIn("counterfactual", constrained["proposed_allocation_scope"])
        for name in ("proposed_forces_world_N", "points_world_m"):
            np.testing.assert_array_equal(constrained[name], legacy[name])
        for name in ("proposed_torques_Nm", "margins", "root_balance_residual", "motor_margin_min_Nm", "motor_utilization_max"):
            self.assertEqual(constrained[name], legacy[name])
        self.assertNotEqual(constrained["estimate"]["torques_Nm"], constrained["proposed_torques_Nm"])

    def test_only_patched_assessment_blend_uses_admitted_constrained_endpoints(self):
        """TEST_ONLY source/IK/admission callbacks, not a native source witness."""
        from boulder_v1 import transfer_feasibility as feasibility
        from boulder_v1.contact_geometry import ContactMode
        from boulder_v1.transfers import TransferRequest
        from boulder_v1.whole_body_motion import WholeBodyMotion, reference_frames
        intent = dict(self.reference.contact_intent)
        root, frames = reference_frames(self.model, self.reference.qpos)
        waist = {n: self.reference.target_pose[n] for n in ("waist_yaw", "waist_pitch", "waist_roll")}
        motion = WholeBodyMotion(root, waist)
        hands = {l: SimpleNamespace(active=True, valid=True, measurement_valid=True, capacity=850., load=0.,
                                   force_world=(0., 0., 0.), region_id=intent[l]) for l in Limb if l.is_hand}
        points = {r.limb: r.support_point_world for r in self.reference.residuals}
        feet = {l: SimpleNamespace(measurement_valid=True, supporting=True, slipping=False, normal_force=100.,
            tangential_speed=0., friction_utilization=0., contacts=(SimpleNamespace(surface_geom="geom_" + intent[l],
            admissible=True, normal_force=100., point=points[l]),)) for l in Limb if l.is_foot}
        snapshot = SimpleNamespace(configuration=intent, hands=hands, feet=feet)
        manager = SimpleNamespace(mode=ContactMode.PHYSICAL, profile=self.profile,
            require_session=lambda *a: None, contact_snapshot=lambda: snapshot, _reaction=lambda *a: (0., 0., 0.),
            registered_attachment=lambda *a: None, _capacity_kwargs=lambda *a: {})
        request = TransferRequest(Limb.RIGHT_HAND, intent[Limb.RIGHT_HAND], intent[Limb.LEFT_HAND], intent)
        names = tuple(self.model.joint(int(j)).name for j in self.model.actuator_trnid[:, 0])
        state = _integration_state(self.model, self.data)
        for mode, admitted, available in (("constrained", True, True), ("legacy", True, True),
                                          (None, True, True), ("constrained", False, True), ("constrained", True, False)):
            def evidence(model, scene, profile, qpos, contacts, **kwargs):
                proposed = {n: 1. if len(contacts) == 4 else 3. for n in names}
                row = {"admitted": admitted, "proposed_torques_Nm": proposed, "reason": "TEST_ONLY diagnostic refusal"}
                if available:
                    row["estimate"] = {"torques_Nm": {n: t + 4. for n, t in proposed.items()}}
                    if mode is not None: row["estimate"]["allocation_diagnostics"] = {"mode": mode}
                return row
            callbacks = {"_support_evidence": evidence, "_supported_hold_geometry": lambda *a: True,
                "_unexpected_loaded_contacts": lambda *a: (),
                "_candidate_motion": lambda *a: (motion, frames[Limb.RIGHT_HAND], root, frames),
                "solve_contact_pose": lambda *a, **kw: SimpleNamespace(admitted=True, reference=self.reference),
                "solve_whole_body_reference": lambda *a, **kw: SimpleNamespace(converged=True, qpos=self.reference.qpos),
                "initialize_static_reference": lambda *a, **kw: (self.reference, None),
                "_path_collision_certificate": lambda *a: {"static_geom": "TEST_ONLY_stop_after_blend_audit"}}
            with self.subTest(mode=mode, admitted=admitted, available=available), ExitStack() as stack:
                for name, callback in callbacks.items():
                    stack.enter_context(patch.object(feasibility, name, new=callback))
                result = feasibility.assess_hand_transfer(self.model, self.data, self.scene, self.profile,
                                                          self.reference, manager, request)
            self.assertEqual(result.classification, "COLLISION_INFEASIBLE", result.reason)
            plan = result.diagnostics["load_plan"]
            self.assertEqual((plan[0]["blend"], plan[-1]["blend"]), (0., 1.))
            constrained = mode == "constrained" and admitted and available
            for row in plan:
                expected = (1. - row["blend"]) * (5. if constrained else 1.) + row["blend"] * (7. if constrained else 3.)
                self.assertTrue(all(t == expected for t in row["torques_Nm"].values()))
                self.assertEqual(row["motor_margin_min_Nm"], 35. - abs(expected))
                if constrained:
                    self.assertEqual(row["torque_sources"], ("admitted_constrained_estimate",) * 2)
                else:
                    self.assertNotIn("torque_sources", row)
                    self.assertEqual(set(row), {"index", "blend", "moving_hand_nominal_weight_share", "torques_Nm", "motor_margin_min_Nm", "scope"})
            np.testing.assert_array_equal(_integration_state(self.model, self.data), state)

    def test_legacy_dict_keys_exact_projection_and_explicit_override(self):
        motion, static = self.motion(), self.static()
        self.assertEqual(set(motion), {"torques_Nm", "contacts", "forces_world_N", "points_world_m",
                                       "root_balance_residual", "scope"})
        self.assertEqual(set(static), {"torques_Nm", "planned_forces_world_N", "support_points_world_m",
                                       "max_root_balance_residual", "scope"})
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.reference.qpos
        data.eq_active[:] = False
        mujoco.mj_forward(self.model, data)
        jacobians = []
        for limb, point in zip((Limb.LEFT_FOOT, Limb.RIGHT_FOOT, Limb.LEFT_HAND, Limb.RIGHT_HAND), motion["points_world_m"]):
            body = (self.model.geom(limb.value.lower() + "_geom").bodyid[0] if limb.is_foot else
                    self.model.site_bodyid[data.site(limb.value.lower() + "_site").id])
            jac = np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, data, jac, None, np.array(point), int(body))
            jacobians.append(jac.T)
        jacobian = np.concatenate(jacobians, axis=1)
        weight = -self.model.body_subtreemass[self.model.body("climber_root").id] * self.model.opt.gravity
        nominal = np.concatenate([share * weight for share in (.45, .45, .05, .05)])
        force = nominal + np.linalg.lstsq(jacobian[:6], data.qfrc_bias[:6] - jacobian[:6] @ nominal, rcond=None)[0]
        dofs = self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]
        torque = data.qfrc_bias[dofs] - (jacobian @ force)[dofs]
        np.testing.assert_array_equal(motion["forces_world_N"], force.reshape(-1, 3))
        np.testing.assert_array_equal(static["planned_forces_world_N"], force.reshape(-1, 3))
        np.testing.assert_array_equal(list(motion["torques_Nm"].values()), torque)
        self.assertEqual(motion["torques_Nm"], static["torques_Nm"])
        for estimate, expected in ((self.motion, motion), (self.static, static)):
            self.assertEqual(estimate(allocation_mode="legacy"), expected)
            with support_allocation_scope("constrained"):
                constrained = estimate()
                self.assertEqual(estimate(allocation_mode="legacy"), expected)
            diagnostics = constrained.pop("allocation_diagnostics")
            self.assertEqual(constrained, expected)
            self.assertEqual(diagnostics["iterations"], 0)
            self.assertEqual(diagnostics["status"], "LEGACY_CANDIDATE_ADMITTED")

    def test_scoped_and_explicit_constrained_estimates_rescue_bounded_candidates(self):
        for estimate, forces_key, error in ((self.motion, "forces_world_N", "Support reference exceeds remaining-hand capacity"),
                                           (self.static, "planned_forces_world_N", "Static force estimate exceeds hand capacity")):
            legacy = estimate()
            capacity = np.linalg.norm(legacy[forces_key][-1]) * .9
            kwargs = {"grip_capacities": {Limb.RIGHT_HAND: capacity}}
            with self.assertRaisesRegex(ValueError, error):
                estimate(**kwargs)
            explicit = estimate(**kwargs, allocation_mode="constrained")
            with support_allocation_scope("constrained"):
                self.assertEqual(estimate(**kwargs), explicit)
                with self.assertRaisesRegex(ValueError, error):
                    estimate(**kwargs, allocation_mode="legacy")
            self.assertLessEqual(np.linalg.norm(explicit[forces_key][-1]), capacity)
            self.assertEqual(explicit["allocation_diagnostics"]["status"], "CONSTRAINED_CANDIDATE_ADMITTED")
            self.assertLessEqual(explicit["allocation_diagnostics"]["motor_utilization_max"], 1.)

    def test_exact_legacy_preservation_at_actual_motor_boundaries(self):
        for estimate in (self.motion, self.static):
            original = estimate()
            for index, torque in enumerate(original["torques_Nm"].values()):
                if abs(torque) < 1e-8:
                    continue
                gear = self.model.actuator_gear[index, 0]
                try:
                    self.model.actuator_gear[index, 0] = abs(torque)
                    legacy = estimate()
                    constrained = estimate(allocation_mode="constrained")
                    diagnostics = constrained.pop("allocation_diagnostics")
                    self.assertEqual(constrained, legacy)
                    self.assertEqual(diagnostics["iterations"], 0)
                finally:
                    self.model.actuator_gear[index, 0] = gear

    def test_original_rejection_messages_and_traceback_locals(self):
        for estimate, function, force_key, root_error, foot_error, hand_error, motor_error in (
                (self.motion, estimate_support_torques, "forces_world_N", "Support reference root balance failed",
                 "Support reference violates unilateral compression/friction", "Support reference exceeds remaining-hand capacity",
                 "Support reference exceeds original motor capability"),
                (self.static, estimate_static_feedforward, "planned_forces_world_N", "Static feedforward root balance did not converge",
                 "Static force estimate violates unilateral foot/friction bounds", "Static force estimate exceeds hand capacity",
                 "Static force estimate exceeds available motor torque")):
            original = estimate()
            # Capture the actual unmodified legacy locals on a capacity refusal.
            try:
                estimate(grip_capacities={Limb.RIGHT_HAND: 0.})
            except ValueError as error:
                self.assertEqual(str(error), hand_error)
                tb = error.__traceback__
                while tb.tb_frame.f_code is not function.__code__:
                    tb = tb.tb_next
                values = tb.tb_frame.f_locals
            else:
                self.fail("Legacy zero-capacity candidate admitted")
            jacobian, root = values["jacobian"], values["root"]
            base = values["nominal"] if function is estimate_support_torques else values["base"]
            np.testing.assert_array_equal(jacobian[:6], root)
            force = np.asarray(original[force_key]).ravel()
            for name in ("force", "jacobian", "limb", "root"):
                self.assertIn(name, values)
            with patch("numpy.linalg.lstsq", return_value=(np.full_like(force, np.nan), None, None, None)):
                with self.assertRaisesRegex(ValueError, root_error):
                    estimate()
            _, _, vh = np.linalg.svd(root, full_matrices=True)
            null = vh[6:].T
            direction = null @ null[2]
            tensile = force + direction * ((-6. - force[2]) / direction[2])
            self.assertLess(np.max(np.abs(root @ (tensile - force))), 1e-8)
            with patch("numpy.linalg.lstsq", return_value=(tensile - base, None, None, None)):
                with self.assertRaisesRegex(ValueError, foot_error):
                    estimate()
            gear = self.model.actuator_gear.copy()
            try:
                self.model.actuator_gear[:, 0] = 1e-6
                with self.assertRaisesRegex(ValueError, motor_error):
                    estimate()
            finally:
                self.model.actuator_gear[:] = gear

    def test_supported_contact_counts_and_actual_capacity_clamping(self):
        intent = dict(self.reference.contact_intent)
        for omitted in (None, Limb.RIGHT_FOOT, Limb.RIGHT_HAND):
            with self.subTest(omitted=omitted):
                contacts = {limb: hold for limb, hold in intent.items() if limb != omitted}
                try:
                    legacy = estimate_support_torques(self.model, self.scene, self.profile, self.reference.qpos, contacts)
                except ValueError as error:
                    self.assertEqual(str(error), "Support reference exceeds original motor capability")
                    legacy = None
                constrained = estimate_support_torques(self.model, self.scene, self.profile, self.reference.qpos, contacts,
                    grip_capacities={Limb.LEFT_HAND: self.profile.grip_capacity * 2.,
                                     Limb.RIGHT_HAND: self.profile.grip_capacity * 2.}, allocation_mode="constrained")
                diagnostics = constrained.pop("allocation_diagnostics")
                if legacy is not None:
                    self.assertEqual(constrained, legacy)
                self.assertLessEqual(constrained["root_balance_residual"], 1e-8)
                self.assertLessEqual(diagnostics["motor_utilization_max"], 1.)
                self.assertTrue(all(hand["capacity_N"] == self.profile.grip_capacity for hand in diagnostics["hands"].values()))

    def test_purity_legacy_exception_locals_and_geometry_admission(self):
        model_before = {name: value.copy() for name in dir(self.model) if not name.startswith("_")
                        and isinstance(value := getattr(self.model, name), np.ndarray)}
        state_before = _integration_state(self.model, self.data)
        for estimate, forces_key in ((self.motion, "forces_world_N"), (self.static, "planned_forces_world_N")):
            original = estimate()
            estimate(allocation_mode="constrained")
            estimate(grip_capacities={Limb.RIGHT_HAND: np.linalg.norm(original[forces_key][-1]) * .9},
                     allocation_mode="constrained")
            for mode in (None, "legacy", "constrained"):
                with self.assertRaises(ValueError):
                    estimate(grip_capacities={Limb.LEFT_HAND: -1.}, allocation_mode=mode)
            for mode in ("other", [], 1):
                with self.assertRaisesRegex(ValueError, "allocation_mode"):
                    estimate(allocation_mode=mode)
        try:
            self.motion(grip_capacities={Limb.RIGHT_HAND: 0.})
        except ValueError as error:
            self.assertEqual(str(error), "Support reference exceeds remaining-hand capacity")
            tb = error.__traceback__
            while tb.tb_frame.f_code is not estimate_support_torques.__code__:
                tb = tb.tb_next
            for name in ("force", "jacobian", "vector", "limb", "contacts", "nominal", "root", "data"):
                self.assertIn(name, tb.tb_frame.f_locals)
        else:
            self.fail("Legacy zero-capacity candidate admitted")
        with support_allocation_scope("constrained"), self.assertRaisesRegex(ValueError, "outside the real"):
            self.motion(foot_points={Limb.LEFT_FOOT: (100., 100., 100.)})
        np.testing.assert_array_equal(_integration_state(self.model, self.data), state_before)
        for name, value in model_before.items():
            np.testing.assert_array_equal(getattr(self.model, name), value, err_msg=name)
        self.assertFalse(np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied))


if __name__ == "__main__":
    unittest.main()
