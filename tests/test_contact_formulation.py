"""Non-stepping algebra/counterfactual tests, never controller qualification."""
from pathlib import Path
import unittest

import mujoco
import numpy as np

if "mj_step" not in getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install reliability guards before test/application imports")
GUARDS = mujoco._nonphysical_entries["mj_step"][1]

from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.contact_motion import reference_frames
from boulder_v1.foot_transfer import make_foot_transfer_fixture
from boulder_v1.reference_control import ReferenceTask
from boulder_v1.schema import Limb
from boulder_v1.static_state import _foot_residual
from scripts.assess_contact_formulation import position_box_bound, braking_witness, assess_endpoint
from scripts.functional_climbing_support import read_json


class ContactFormulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, cls.scene, cls.profile, cls.seed = make_foot_transfer_fixture(.001)
        cls.frames = reference_frames(cls.model, cls.seed)
        cls.qi = cls.model.jnt_qposadr[cls.model.actuator_trnid[:, 0]]

    def setUp(self):
        self.assertFalse(GUARDS.violations)

    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    def terminal(self):
        scratch = mujoco.MjData(self.model)
        scratch.eq_active[:] = False
        scratch.qpos[:] = self.seed
        mujoco.mj_forward(self.model, scratch)
        contacts = self.scene.start_configuration
        feet = {}
        for limb, hold in contacts.items():
            if limb.is_foot:
                point = _foot_residual(self.model, scratch, limb, self.scene.region(hold),
                    canonical_geometry(self.scene.region(hold))).support_point_world
                feet[limb.value] = dict(contacts=[dict(admissible=True, surface_geom="geom_" + hold, point=point)])
        return dict(qpos=self.seed.tolist(), qvel=[0.] * self.model.nv,
            declared_support_contacts={l.value: h for l, h in contacts.items()}, feet=feet,
            hands={l.value: dict(capacity=self.profile.grip_capacity) for l in contacts if l.is_hand})

    def test_directional_bound_covers_sampled_motor_box_without_moving_a_live_pose(self):
        frame = self.frames[Limb.LEFT_FOOT]
        task = ReferenceTask(Limb.LEFT_FOOT, Frame(tuple(np.asarray(frame.position) + (0., 1., 0.)), frame.rotation), .00025, .001)
        measured = self.seed.copy()
        measured[0] += .0001
        rate = np.zeros(self.model.nv)
        before = [value.copy() for value in (measured, self.seed, rate)]
        bound = position_box_bound(self.model, measured, self.seed, rate, task,
                                   dt=.001, remaining_s=.1)
        self.assertTrue(bound["certified_no_position_knot"])
        self.assertGreater(bound["nonlinear_projection_lower_bound_m"], .99)
        rng = np.random.default_rng(1234)
        for _ in range(24):
            delta = rng.uniform(bound["lower_motor_delta_rad"], bound["upper_motor_delta_rad"])
            pose = self.seed.copy()
            pose[:7] = measured[:7]
            pose[self.qi] += delta
            point = reference_frames(self.model, pose, (Limb.LEFT_FOOT,))[Limb.LEFT_FOOT].position
            projection = np.asarray(bound["direction_world"]) @ (np.asarray(point) - task.frame.position)
            self.assertGreaterEqual(projection, bound["nonlinear_projection_lower_bound_m"])
        for value, original in zip((measured, self.seed, rate), before):
            np.testing.assert_array_equal(value, original)

    def test_feasible_current_foot_is_not_declared_impossible_by_the_bound(self):
        task = ReferenceTask(Limb.LEFT_FOOT, self.frames[Limb.LEFT_FOOT], .00025, .001)
        bound = position_box_bound(self.model, self.seed, self.seed, np.zeros(self.model.nv), task,
                                   dt=.001, remaining_s=.1)
        self.assertFalse(bound["certified_no_position_knot"])
        self.assertLess(bound["nonlinear_projection_lower_bound_m"], task.position_limit_m)

    def test_instantaneous_static_witness_preserves_force_motor_and_unactuated_dynamics(self):
        witness = braking_witness(self.model, self.scene, self.profile, self.terminal(), .1)
        self.assertTrue(witness["feasible"], witness)
        self.assertLessEqual(witness["inverse_dynamics_residual"], 1e-8)
        self.assertLessEqual(witness["motor_utilization_max"], 1.)
        self.assertTrue(all(f["normal_N"] > 5. and f["l1_margin_N"] >= -1e-8 for f in witness["feet"].values()))
        self.assertTrue(all(h["margin_N"] >= 0. for h in witness["hands"].values()))
        self.assertFalse(witness["torque_applied"] or witness["root_wrench_injected"] or witness["native_verified"])

    def test_invalid_braking_horizons_do_not_become_trajectory_certificates(self):
        for horizon in (0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                braking_witness(self.model, self.scene, self.profile, self.terminal(), horizon)

    def test_recorded_failure_separates_the_reference_box_from_body_braking_witnesses(self):
        path = Path(__file__).resolve().parents[1] / "outputs/macro1-contact-control-qualification-plan-v1/jobs/LF-contact-1ms/functional-evidence.json"
        if not path.exists():
            self.skipTest("Read-only native contact-control endpoint evidence is not installed")
        result = assess_endpoint(read_json(path))
        actual, held = result["reference_probes"]
        self.assertTrue(actual["bound"]["certified_no_position_knot"])
        self.assertFalse(actual["feasible"])
        self.assertGreater(actual["bound"]["nonlinear_projection_lower_bound_m"], .00026)
        self.assertTrue(held["feasible"])
        self.assertFalse(held["bound"]["certified_no_position_knot"])
        witness = next(w for w in result["braking_witnesses"] if w["horizon_s"] == .1)
        self.assertTrue(witness["feasible"])
        self.assertLessEqual(witness["inverse_dynamics_residual"], 1e-8)
        self.assertLessEqual(witness["motor_acceleration_max_rad_s2"], 2.)
        self.assertEqual(result["native_steps"], 0)
