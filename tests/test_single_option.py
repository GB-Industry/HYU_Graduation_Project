"""Guarded FK/math and synthetic source/contact lifecycle, NOT qualification.

No reset, source hold, native integration, GPU or training runs. Admitted-source
bits, elapsed clocks, attachment results and readiness below are explicit Fakes.
"""
from dataclasses import dataclass
import hashlib
import io
import json
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

if "mj_step" not in getattr(sys.modules.get("mujoco"), "_nonphysical_entries", {}):
    raise RuntimeError("Install nonphysical guards before importing single-option tests")

import mujoco
import numpy as np

from boulder_v1 import motor_env, single_option
from boulder_v1.motor_env import MotorEnv, ROUTE
from boulder_v1.motor_skill import motor_knot
from boulder_v1.motor_teacher import CommandGuide
from boulder_v1.native_skill_evidence import CAPABILITIES
from boulder_v1.natural_climbing import make_natural_fixture
from boulder_v1.schema import Limb
from boulder_v1.static_state import _integration_state


@dataclass
class Ready:
    ready: bool = False


class Tracker:
    def __init__(self, *args):
        self.evidence = Ready()

    def sample_after_step(self, before):
        return self.evidence


class Manager:
    def __init__(self, contacts):
        self.attached = {l: S(id=h) for l, h in contacts.items() if l.is_hand}
        self.calls, self.allow_capture = [], False
        self._fatigue_step_count = 1000
        feet = {l: S(contacts=(S(admissible=True, region_id=h, point=(0., 0., 0.)),))
            for l, h in contacts.items() if l.is_foot}
        self.foot_sensor = S(measure=lambda *a, **kw: feet)

    def active_attachment(self, limb):
        return self.attached.get(limb)

    def is_attached(self, limb):
        return limb in self.attached

    def detach(self, limb):
        self.calls.append(("detach", limb))
        return self.attached.pop(limb, None) is not None

    def attach(self, limb, region):
        self.calls.append(("attach", limb, region.id))
        if self.allow_capture:
            self.attached[limb] = S(id=region.id)
        return self.allow_capture

    def contact_configuration(self):
        return {l: a.id for l, a in self.attached.items()}

    def _capacity_kwargs(self, contacts):
        return {}


class SingleOptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("boulder_v1.contact_ik.solve_contact_pose", side_effect=lambda m, s, p, q, c:
                S(qpos=tuple(q), admitted=True)):
            cls.bundle = make_natural_fixture()

    def env(self, **kwargs):
        m, _, scene, profile, seed, inputs = self.bundle
        return MotorEnv(budget=S(charge=lambda *a: self.fail("Construction/guide must not charge execution")),
            fixture_factory=lambda *a, **kw: (m, mujoco.MjData(m), scene, profile, seed.copy(), inputs),
            mode="single", route=((Limb.RIGHT_HAND, "reach_target"),), **kwargs)

    def admit_fake(self, env):
        contacts = dict(env.scene.start_configuration)
        env.data.qpos[:] = env._seed
        env.data.time = 2.
        env.reference = S(qpos=tuple(env._seed), contact_intent=contacts)
        env.q_ref, env.qd_ref = tuple(env._seed), tuple(np.zeros(env.model.nv))
        env.manager = Manager(contacts)
        env._contacts, env._sources = contacts.copy(), contacts.copy()
        env._targets = {**contacts, **dict(env.route)}
        env._done = False
        env._move_index = env._ticks = env._decisions = 0
        env._released = env._separated = env._acquired = False
        env._release_time = env._touchdown_time = None
        env._separated_limbs = set()
        env._separation_times = {l: None for l in Limb}
        env._support_times = {l: None for l in Limb}
        env.events, env.phase = [], "SOURCE"
        env._tracker = Tracker()
        env._fatigue_start = 1000
        env.last_initialization = dict(success=True, status="SYNTHETIC", reason="Fake source; not qualification")
        env.initial_static = dict(steps=1000, duration_s=2.)
        env._initial_pelvis = np.array((0., 0., 100.))  # Single must not require global rise.
        env._boundary = _integration_state(env.model, env.data).tobytes()

    def guide(self, *, mapping=(1,), event_guidance=False):
        m, _, _, _, seed, _ = self.bundle
        times = np.arange(17, dtype=float)
        positions = seed[m.jnt_qposadr[m.actuator_trnid[:, 0]]][None, :] + .01 * times[:, None]
        poses = np.tile(seed, (17, 1))
        poses[:, m.jnt_qposadr[m.actuator_trnid[:, 0]]] = positions
        moves = [dict(initial_integration_state=[4. * i], final_integration_state=[4. * i + 4.],
            release_time_s=4. * i + 1. if limb.is_hand else None,
            capture_time_s=4. * i + 2. if limb.is_hand else None,
            events=[dict(phase=p, time_s=4. * i + t) for p, t in
                (("LOAD_TRANSFER", .2), ("RELEASE_CLEARANCE", .8), ("LIFT", 1.), ("LOAD", 2.))])
            for i, (limb, _) in enumerate(ROUTE)]
        content = b"Synthetic guide bytes, not Native evidence"
        digest = hashlib.sha256(content).hexdigest()
        with patch("boulder_v1.motor_teacher.Path.open", side_effect=lambda *a, **kw: io.BytesIO(content)), \
                patch("boulder_v1.motor_teacher.Path.read_text", return_value=json.dumps(dict(physical_success=True, moves=moves))), \
                patch.object(mujoco.MjModel, "from_xml_path", return_value=m), \
                patch("boulder_v1.motor_teacher.np.load") as arrays:
            arrays.return_value.__enter__.side_effect = [dict(time_s=times, target_position=positions,
                feedforward_Nm=np.zeros_like(positions)), dict(time_s=times, reference=poses)]
            return CommandGuide("synthetic", expected_sha256=digest,
                expected_bundle={name: digest for name in ("model.xml", "legacy_command_guide.npz", "result.json")},
                nominal_move_indices=mapping, nominal_target_ids=tuple(h for _, h in ROUTE),
                support_feedback=True, cartesian_feedback=True, landing_load=True, event_guidance=event_guidance)

    def test_single_requires_one_explicit_route_and_uses_actual_hand_distance(self):
        with patch.object(motor_env, "make_natural_fixture") as factory:
            for route in (None, ROUTE, ((Limb.RIGHT_HAND, "right_hand"),)):
                with self.assertRaises(ValueError):
                    MotorEnv(budget=S(charge=lambda *a: None), mode="single", route=route,
                        fixture_factory=lambda *a, **kw: self.bundle)
            factory.assert_not_called()
        env = self.env()
        self.assertEqual(env.goal, (Limb.RIGHT_HAND, "reach_target"))
        self.assertEqual(env._task_moves, 1)
        endpoint = mujoco.MjData(env.model)
        endpoint.qpos[:] = env._seed
        mujoco.mj_kinematics(env.model, endpoint)
        self.assertAlmostEqual(env._task_distance(endpoint), np.linalg.norm(
            endpoint.site("right_hand_site").xpos - endpoint.site("site_reach_target").xpos))

    def test_rebase_anchors_segment_start_deltas_without_adopting_root_or_motor_history(self):
        env, guide = self.env(), self.guide()
        with self.assertRaisesRegex(ValueError, "rebase_at_admitted_source"):
            guide.action(env)
        self.admit_fake(env)
        native, history = _integration_state(env.model, env.data).tobytes(), (env.q_ref, env.qd_ref)
        receipt = guide.rebase_at_admitted_source(env)
        self.assertEqual(guide.windows, [(4., 8.)])
        self.assertEqual(guide.releases, [5.])
        self.assertEqual(guide.captures, [6.])
        self.assertEqual(guide.nominal_target_ids, ("reach_target",))
        self.assertEqual(guide.time(env), 4.)
        target, _ = guide._target(env)
        np.testing.assert_allclose(target, np.asarray(env.q_ref)[env._qi], atol=1e-15)
        np.testing.assert_allclose(guide._source_offset, -.04, atol=1e-15)
        future, _ = guide._target(env, .5)
        np.testing.assert_allclose(future - target, .005, atol=1e-15)
        self.assertEqual(receipt["nominal_move_index"], 1)
        self.assertFalse(receipt["native_state_adoption"])
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), native)
        self.assertEqual((env.q_ref, env.qd_ref), history)

    def test_event_guidance_retains_rebase_and_uses_mapped_capture_gate(self):
        env, guide = self.env(), self.guide(event_guidance=True)
        self.admit_fake(env)
        guide.rebase_at_admitted_source(env)
        target, time = guide._target(env)
        np.testing.assert_allclose(target, np.asarray(env.q_ref)[env._qi], atol=1e-15)
        np.testing.assert_allclose(guide._source_offset, -.04, atol=1e-15)
        self.assertEqual(time, 4.)
        self.assertEqual(guide._gate, 6.)
        env._ticks = 1  # Fake progression; no native integration.
        env.data.time = 4.
        self.assertEqual(guide.time(env, .02), 6.)
        self.assertFalse(guide._gate_passed)
        self.assertFalse(env._acquired)

    def test_mapped_release_capture_and_single_readiness_keep_real_owner_lifecycle(self):
        env, guide = self.env(), self.guide()
        self.admit_fake(env)
        guide.rebase_at_admitted_source(env)
        self.assertEqual(guide.action(env)[-1], 0.)
        env._ticks = 1
        env.data.time = 3.
        self.assertEqual(guide.action(env)[-1], -1.)  # Nominal RH release at guide t=5, not LF.
        env._grip_intent("release")
        self.assertEqual(env.manager.calls, [("detach", Limb.RIGHT_HAND)])
        self.assertEqual(env.phase, "SOURCE_PEEL")
        self.assertTrue(env.manager.is_attached(Limb.LEFT_HAND))
        self.assertEqual(guide.action(env)[-1], 1.)
        env._grip_intent("capture")
        self.assertEqual(len(env.manager.calls), 1)  # Capture cannot bypass source separation.
        endpoint = mujoco.MjData(env.model)
        endpoint.qpos[:] = env._seed
        mujoco.mj_kinematics(env.model, endpoint)
        with patch.object(env, "_pair_count", return_value=0), \
                patch.object(env, "_gap", side_effect=lambda d, l, h: .01 if l == Limb.RIGHT_HAND else 0.), \
                patch.object(env, "_valid_foot", return_value=True), patch.object(motor_env, "ReadinessTracker", Tracker):
            env.data.time = 3.1
            self.assertFalse(env._sample_events(3.098, endpoint))
            self.assertTrue(env._separated)
            env._grip_intent("capture")
            self.assertFalse(env._acquired)  # Synthetic rejected gate stays rejected.
            env.manager.allow_capture = True
            env._grip_intent("capture")
            self.assertTrue(env._acquired)
            self.assertFalse(env._sample_events(3.098, endpoint))
            knot = motor_knot(env.model, env.q_ref, env.qd_ref, np.full(26, .1), dt=.002)
            env.q_ref, env.qd_ref = knot.q_ref, knot.qd_ref
            history = env.q_ref, env.qd_ref
            env._tracker.evidence.ready = True  # Fake readiness, never physical evidence.
            self.assertTrue(env._sample_events(3.098, endpoint))
            self.assertEqual(env._move_index, 1)
            self.assertEqual(env.phase, "READY")
            self.assertEqual(env.contact_intent[Limb.LEFT_FOOT], "left_foot")
            self.assertEqual(env.contact_intent[Limb.RIGHT_HAND], "reach_target")
            info = env._info(observation_valid=True, success=True)
            self.assertTrue(info["single_success"])
            self.assertFalse(info["climb_success"] or info["foot_success"])
            self.assertEqual((env.q_ref, env.qd_ref), history)
            with self.assertRaises(ValueError):
                guide.rebase_at_admitted_source(env)
            self.assertEqual((env.q_ref, env.qd_ref), history)

    def test_support_feedback_uses_RH_segment_phases_but_actual_C0_stance(self):
        env, guide = self.env(), self.guide()
        self.admit_fake(env)
        guide.rebase_at_admitted_source(env)
        env._ticks, env.data.time = 1, 2.5  # Nominal t=4.5, halfway through RH transfer/unload.
        calls = []
        def estimate(model, scene, profile, pose, contacts, **kwargs):
            calls.append(dict(contacts))
            return dict(torques_Nm=dict.fromkeys(env._names, 7. if len(contacts) == 4 else 2.))
        with patch.object(env, "_valid_foot", return_value=True), \
                patch("boulder_v1.motion_support.estimate_support_torques", side_effect=estimate):
            ff = guide.feedforward(env, mujoco.MjData(env.model))
        np.testing.assert_allclose(list(ff.values()), 4.5, atol=1e-12)
        self.assertTrue(all(c[Limb.LEFT_FOOT] == "left_foot" for c in calls))
        self.assertEqual({len(c) for c in calls}, {3, 4})

    def test_cartesian_world_path_samples_RH_segment_and_only_corrects_moving_arm(self):
        env, guide = self.env(), self.guide()
        self.admit_fake(env)
        guide.rebase_at_admitted_source(env)
        env._ticks, env.data.time = 1, 3.5
        env._released = env._separated = True
        env.manager.detach(Limb.RIGHT_HAND)
        target, time = guide._target(env)
        self.assertEqual(time, 5.5)
        before, history = _integration_state(env.model, env.data).tobytes(), (env.q_ref, env.qd_ref)
        with patch.object(guide, "sample", wraps=guide.sample) as sample:
            corrected = guide.correct_world_targets(env, target, time)
        self.assertTrue(any(c.args[0] is guide.full_pose and c.args[1] == 5.5 for c in sample.call_args_list))
        arm = np.array([n.startswith("right_") and any(p in n for p in ("shoulder", "elbow", "wrist")) for n in env._names])
        np.testing.assert_array_equal(corrected[~arm], target[~arm])
        self.assertLessEqual(np.max(np.abs(corrected - target)), .1000000001)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)
        self.assertEqual((env.q_ref, env.qd_ref), history)

    def test_mapping_rejects_malformed_input_before_guide_IO(self):
        for mapping in ((), (True,), (4,), (-1,), (0, 1), "1", (1.,)):
            with self.assertRaisesRegex(ValueError, "nominal_move_indices"):
                CommandGuide("never opened", expected_sha256="", nominal_move_indices=mapping)

    def test_rebase_rejects_nonzero_rate_late_source_and_history_replacement(self):
        for mutate in (lambda e: setattr(e, "qd_ref", tuple(np.ones(e.model.nv) * .001)),
                lambda e: setattr(e, "_ticks", 1), lambda e: setattr(e, "_decisions", 1),
                lambda e: setattr(e, "_released", True), lambda e: setattr(e, "phase", "READY")):
            env, guide = self.env(), self.guide()
            self.admit_fake(env)
            mutate(env)
            history = env.q_ref, env.qd_ref
            with self.assertRaises(ValueError):
                guide.rebase_at_admitted_source(env)
            self.assertEqual((env.q_ref, env.qd_ref), history)
        for mutate in (lambda e: setattr(e, "q_ref", tuple(np.asarray(e.q_ref) + .001)),
                lambda e: setattr(e, "reference", S(qpos=e.q_ref)), lambda e: setattr(e, "manager", object())):
            env, guide = self.env(), self.guide()
            self.admit_fake(env)
            guide.rebase_at_admitted_source(env)
            mutate(env)
            with self.assertRaisesRegex(ValueError, "reference history"):
                guide.time(env)
        env, guide = self.env(), self.guide(mapping=(0,))
        self.admit_fake(env)
        with self.assertRaisesRegex(ValueError, "moving limb"):
            guide.rebase_at_admitted_source(env)

    def test_factory_preserves_exact_eight_hold_model_and_static_source_without_reset(self):
        m, _, scene, profile, seed, inputs = self.bundle
        config = dict(profile="train_baseline", world="train_nominal", dt=.002, episode_s=60.,
            support_feedback=True, cartesian_feedback=True, landing_load=True, event_guidance=False,
            guide="synthetic", guide_sha256="a" * 64, guide_files={}, tempo=1., source_clearance=0.)
        witness = dict(config=config, capabilities=tuple(getattr(profile, k) for k in CAPABILITIES),
            model_sha256=inputs["model_xml_sha256"], source_pins={})
        library = S(witnesses={"test": witness})
        budget = S(native_guard_installed=True, charge=lambda *a: self.fail("No execution charges"))
        with patch.object(single_option, "case_fixture", return_value=self.bundle), \
                patch.object(single_option, "CommandGuide", side_effect=lambda *a, **kw: self.guide(mapping=kw["nominal_move_indices"])), \
                patch.object(MotorEnv, "reset", side_effect=AssertionError("reset forbidden")):
            env, guide, manifest = single_option.build_single_hybrid_owner(library, "test", budget)
            self.assertIs(env.model, m)
            self.assertIs(env.scene, scene)
            np.testing.assert_array_equal(env._seed, seed)
            self.assertEqual(env.fixture_inputs["mjcf_xml"], inputs["mjcf_xml"])
            self.assertEqual(len(env.scene.contact_regions), 8)
            self.assertIs(env.feedforward_provider.__self__, guide)
            self.assertIsNone(env.reference)
            self.assertIsNone(env.q_ref)
            self.assertEqual(env.data.time, 0.)
            self.assertTrue(manifest["rebase_required_after_reset"])
            self.assertEqual(manifest["recipe"]["nominal_move_indices"], [1])
            self.assertFalse(manifest["controller_qualified"] or manifest["physical_success"])
            json.dumps(manifest, allow_nan=False)
            witness["model_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "exact original"):
                single_option.build_single_hybrid_owner(library, "test", budget)
        with self.assertRaises(PermissionError):
            single_option.build_single_hybrid_owner(None, None, S(native_guard_installed=False))

    def test_no_native_execution_or_actor_imports(self):
        self.assertEqual(mujoco._nonphysical_entries["mj_step"][1].violations, [])
        self.assertFalse(set(sys.modules) & {"torch", "jax", "stable_baselines3", "sb3_contrib"})
