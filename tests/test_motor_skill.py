"""Guarded ABI/reference algebra only. No native interval or policy execution."""
from dataclasses import replace
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

if "mj_step" not in getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install nonphysical guards before importing motor-skill tests")

from boulder_v1.motor_skill import (ACTION_SIZE, OBSERVATION_SHAPES, MotorSkillSpec,
    capability_vector, motor_knot, observation, profile_group, reward_terms)
from boulder_v1.natural_climbing import make_natural_fixture
from boulder_v1.schema import ClimberProfile
from boulder_v1.static_state import _integration_state


class MotorSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data, _, _, cls.seed, _ = make_natural_fixture()

    def test_integer_clocks_and_partial_duration_discount(self):
        for dt, ticks in ((.001, 20), (.002, 10)):
            spec = MotorSkillSpec(timestep_s=dt)
            self.assertEqual(spec.frame_skip, ticks)
            self.assertEqual(spec.episode_ticks, round(60. / dt))
            self.assertAlmostEqual(spec.discount(.01) ** 2, spec.discount(.02))
        for kwargs in (dict(timestep_s=True), dict(timestep_s=.003), dict(policy_period_s=.019),
                       dict(episode_s=float("nan")), dict(discount_per_policy_step=0.), dict(episode_s=.002)):
            with self.assertRaises(ValueError):
                MotorSkillSpec(**kwargs)

    def test_rate_actions_preserve_root_history_and_live_state(self):
        model, data = self.model, self.data
        before = _integration_state(model, data).tobytes()
        seed = self.seed.copy()
        rates = np.zeros(model.nv)
        joints = model.actuator_trnid[:, 0]
        qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        nonmotor = np.ones(model.nq, dtype=bool)
        nonmotor[qi] = False
        for _ in range(50):
            knot = motor_knot(model, seed, rates, np.ones(ACTION_SIZE), dt=.002)
            next_pose, next_rates = np.array(knot.q_ref), np.array(knot.qd_ref)
            np.testing.assert_array_equal(next_pose[nonmotor], seed[nonmotor])
            self.assertLessEqual(np.max(np.abs(next_rates[vi])), .5 + 1e-10)
            self.assertLessEqual(np.max(np.abs(next_rates[vi] - rates[vi])), .004 + 1e-10)
            self.assertEqual(knot.grip_request, "capture")
            seed, rates = next_pose, next_rates
        self.assertEqual(_integration_state(model, data).tobytes(), before)
        np.testing.assert_array_equal(self.seed[:7], seed[:7])

    def test_zero_action_brakes_instead_of_resetting_accepted_rates(self):
        rates = np.zeros(self.model.nv)
        v = int(self.model.joint("right_elbow").dofadr[0])
        rates[v] = .1
        original = rates.copy()
        result = motor_knot(self.model, self.seed, rates, np.zeros(ACTION_SIZE), dt=.002)
        self.assertAlmostEqual(result.qd_ref[v], .096)
        np.testing.assert_array_equal(rates, original)
        self.assertEqual(result.grip_request, "hold")

    def test_one_ms_reference_uses_its_own_discrete_acceleration_bound(self):
        model, data, _, _, seed, _ = make_natural_fixture(timestep=.001)
        before = _integration_state(model, data).tobytes()
        rates = np.zeros(model.nv)
        vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        for _ in range(20):
            knot = motor_knot(model, seed, rates, np.ones(ACTION_SIZE), dt=.001)
            next_rates = np.asarray(knot.qd_ref)
            self.assertLessEqual(np.max(np.abs(next_rates[vi] - rates[vi])), .002 + 1e-10)
            seed, rates = np.asarray(knot.q_ref), next_rates
        self.assertEqual(_integration_state(model, data).tobytes(), before)

    def test_compiled_rom_braking_stays_inside_the_model(self):
        model = self.model
        previous = self.seed.copy()
        rates = np.zeros(model.nv)
        wrist = model.joint("left_wrist")
        previous[int(wrist.qposadr[0])] = wrist.range[1] - 1e-5
        for _ in range(20):
            knot = motor_knot(model, previous, rates, np.ones(ACTION_SIZE), dt=.002)
            previous, rates = np.array(knot.q_ref), np.array(knot.qd_ref)
            self.assertLessEqual(previous[wrist.qposadr[0]], wrist.range[1])
        self.assertLessEqual(abs(rates[wrist.dofadr[0]]), .004)

    def test_malformed_actions_do_not_get_silently_clipped(self):
        for value in (np.zeros(25), np.zeros(27), np.full(26, True), np.full(26, "0"),
                      np.full(26, float("nan")), np.full(26, 1.001), np.full(26, 1j)):
            with self.assertRaises(ValueError):
                motor_knot(self.model, self.seed, np.zeros(self.model.nv), value, dt=.002)
        release = np.zeros(26)
        release[-1] = -1.
        self.assertEqual(motor_knot(self.model, self.seed, np.zeros(self.model.nv), release, dt=.002).grip_request, "release")
        with self.assertRaisesRegex(ValueError, "compiled native clock"):
            motor_knot(self.model, self.seed, np.zeros(self.model.nv), release, dt=.001)

    def test_physical_groups_ignore_labels_and_reserved_power(self):
        base = ClimberProfile("base")
        alias = replace(base, name="not_a_new_morphology", power_scale=1.2)
        self.assertEqual(profile_group(base), profile_group(alias))
        np.testing.assert_array_equal(capability_vector(base), capability_vector(alias))
        self.assertNotEqual(profile_group(base), profile_group(replace(base, strength_scale=.9)))
        self.assertEqual(capability_vector(base).shape, (13,))
        with self.assertRaises(ValueError):
            capability_vector(replace(base, grip_capacity=1e100))

    def measured(self):
        value = {name: np.zeros(shape) for name, shape in OBSERVATION_SHAPES.items()}
        value["goal_limb"][0] = value["phase"][0] = 1.
        value["measurement_valid"][:] = 1.
        value["target_rotation"] = np.eye(3)
        value["contact_frames_relative"][:, 3:] = np.eye(3).ravel()
        value["motor_limits"][:] = 10.
        value["joint_ranges"][:, 1] = 1.
        return value

    def test_observations_copy_available_detached_state_without_fabrication(self):
        value = self.measured()
        result = observation(value)
        self.assertTrue(all(array.dtype == np.float32 for array in result.values()))
        value["joint_position"][:] = 10.
        self.assertEqual(result["joint_position"].sum(), 0.)
        self.assertTrue(np.all(result["measurement_valid"] == 1.))
        self.assertTrue(np.all(result["hand_state"] == 0.))
        self.assertEqual(result["previous_action"].shape, (26,))

    def test_observation_missing_invalid_or_unrepresentable_fields_reject(self):
        for field, bad in (("goal_limb", np.zeros(4)), ("phase", np.ones(6)),
                           ("motor_limits", np.zeros(25)), ("target_rotation", np.zeros((3, 3))),
                           ("joint_velocity", np.full(25, 1e100)), ("clocks", np.full(3, -1.)),
                           ("joint_velocity", np.full(25, np.finfo(np.longdouble).max, dtype=np.longdouble)),
                           ("measurement_valid", np.full(4, .5))):
            value = self.measured()
            value[field] = bad
            with self.assertRaises(ValueError):
                observation(value)
        value = self.measured()
        del value["hand_state"]
        with self.assertRaises(ValueError):
            observation(value)

    def test_distance_zero_does_not_create_native_success(self):
        result = reward_terms(MotorSkillSpec(), elapsed_s=.02, previous_distance_m=.1, distance_m=0.)
        self.assertEqual(result["outcome"], 0.)
        success = reward_terms(MotorSkillSpec(), elapsed_s=.02, previous_distance_m=.1,
            distance_m=0., physical_success=True)
        self.assertEqual(success["outcome"], 5.)

    def test_waiting_and_failure_are_not_positive_reward_shortcuts(self):
        for distance in (0., .1, 1., 2.):
            hold = reward_terms(MotorSkillSpec(), elapsed_s=.02,
                previous_distance_m=distance, distance_m=distance)
            self.assertLess(sum(hold.values()), 0.)
            failure = reward_terms(MotorSkillSpec(), elapsed_s=.002,
                previous_distance_m=distance, distance_m=distance, physical_failure=True)
            self.assertLess(sum(failure.values()), 0.)

    def test_reward_uses_actual_duration_and_rejects_invalid_measurements(self):
        base = dict(elapsed_s=.02, previous_distance_m=.1, distance_m=.09)
        for kwargs in (dict(elapsed_s=0.), dict(elapsed_s=.03), dict(work_absolute_J=-1.),
                       dict(fatigue_risk_integral=float("inf")), dict(distance_m=3.),
                       dict(fatigue_risk_integral=1e308, slip_exposure_s=1e308),
                       dict(physical_success=True, physical_failure=True)):
            with self.assertRaises(ValueError):
                reward_terms(MotorSkillSpec(), **{**base, **kwargs})
        result = reward_terms(MotorSkillSpec(), **base, work_absolute_J=10., acceleration_sq_integral=2.)
        self.assertAlmostEqual(result["work"], -.01)
        self.assertAlmostEqual(result["time"], -.001)

    def test_resource_proposal_is_not_execution_authority(self):
        root = Path(__file__).resolve().parents[1]
        proposal = json.loads((root / "configs/macro2_resource_proposal.json").read_text())
        self.assertEqual(proposal["status"], "proposed_not_authorized")
        for key in ("native_authorized", "training_authorized", "gpu_authorized", "paid_cloud_gpu_allowed"):
            self.assertIs(proposal[key], False)
        self.assertEqual(proposal["cost_ceiling_usd"], 0)
        limits = proposal["aggregate_ceilings"]
        self.assertEqual(sum(proposal["estimated_allocation_hours_not_extra_authority"].values()) * 3600,
            limits["supervised_process_group_wall_s"])
        self.assertLessEqual(limits["training_attempts_including_bc_and_ablations"], limits["supervised_job_attempts"])
        protocol = json.loads((root / "configs/macro2_experiment_protocol.json").read_text())
        allocation = protocol["evaluation_allocation"]
        self.assertLessEqual(sum(allocation["episode_start_caps"].values()), limits["evaluation_episode_starts"])
        self.assertEqual(allocation["heldout_matrix"]["deterministic_families"] * 12 * 2
            + allocation["heldout_matrix"]["selected_learned_seeds"] * 12
            + allocation["heldout_matrix"]["selected_learned_seeds"] * 4, 96)

    def test_profile_and_world_holdouts_are_not_renamed_training_cells(self):
        root = Path(__file__).resolve().parents[1]
        protocol = json.loads((root / "configs/macro2_experiment_protocol.json").read_text())
        base = ClimberProfile("base")
        profiles = {name: replace(base, name=name, **{field: getattr(base, field) * value for field, value in scales.items()})
            for name, scales in protocol["profile_scales_relative_to_ClimberProfile_defaults"].items()}
        groups = {name: profile_group(profile) for name, profile in profiles.items()}
        self.assertEqual(len(groups), len(set(groups.values())))
        worlds = protocol["worlds_fixed_independently_of_profile"]
        world_groups = {name: json.dumps(value, sort_keys=True) for name, value in worlds.items()}
        self.assertEqual(len(world_groups), len(set(world_groups.values())))
        train_profiles = {value for name, value in groups.items() if name.startswith("train_")}
        train_worlds = {value for name, value in world_groups.items() if name.startswith("train_")}
        self.assertEqual(set(protocol["heldout_banks"]), {"profile_only", "world_only", "joint"})
        for bank, cases in protocol["heldout_banks"].items():
            self.assertEqual(len(cases), 4)
            for profile, world in cases:
                self.assertEqual(groups[profile] in train_profiles, bank == "world_only")
                self.assertEqual(world_groups[world] in train_worlds, bank == "profile_only")
                self.assertNotEqual(profile, "known_longer_regression")
