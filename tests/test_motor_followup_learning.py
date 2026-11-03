"""NONPHYSICAL NumPy/receipt tests, never an actor or native qualification.

Install reliability native/actor/IO/child guards BEFORE importing this module.
All successful route receipts here are invented fixtures, not physical evidence.
Torch policy, checkpoint roundtrip, gradients and optimizer code are deliberately
NOT executed; those checks belong inside a future approved training job.
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if ("mj_step" not in getattr(sys.modules.get("mujoco"), "_nonphysical_entries", {})
        or not any(type(f).__name__ == "ImportFence" and "torch" in f.find_spec.__globals__["BLOCKED_IMPORTS"]
                   for f in sys.meta_path if type(f).__name__ == "ImportFence")):
    raise RuntimeError("Install native and actor import guards BEFORE test/application imports")

import numpy as np

from boulder_v1 import motor_followup_learning as learning
from boulder_v1.motor_skill import CAPABILITY_FIELDS, OBSERVATION_SHAPES, reward_terms, MotorSkillSpec
from boulder_v1.schema import ClimberProfile


class FollowupLearningTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="followup-math-", dir="/tmp/opencode")
        self.addCleanup(self.scratch.cleanup)
        self.root, self.serial = Path(self.scratch.name), 0

    def obs(self, i=0, profile=None):
        values = {k: np.zeros(s, dtype=np.float32) for k, s in OBSERVATION_SHAPES.items()}
        values["joint_ranges"][:] = (-math.pi, math.pi)
        values["motor_limits"][:] = 100.
        values["goal_limb"][i % 4] = 1.
        values["phase"][0] = 1.
        values["measurement_valid"][:] = 1.
        values["contact_state"][:, 3] = 1.
        values["contact_timers"][:, 0] = .4
        values["target_rotation"][:] = np.eye(3)
        values["contact_frames_relative"][:, 3:] = np.eye(3).ravel()
        profile = profile or ClimberProfile("train_base")
        values["capabilities"][:] = [getattr(profile, k) for k in CAPABILITY_FIELDS]
        values["reference_position"][:] = i * .0001
        return values

    def test_authority_native_endpoints_survive_float32_observation_rounding(self):
        obs = self.obs(2)
        obs["contact_timers"][2, 0] = np.float32(.1)
        self.assertEqual(learning.phase_authority(obs), 0.)
        obs["contact_timers"][2, 0] = np.float32(.3)
        self.assertEqual(learning.phase_authority(obs), 1.)

    def fixture(self, *, name="train_baseline", scales=None, seed=101, world_name="train_nominal", friction=.9, alter=None):
        """Fabricate a provenance-consistent tiny route; no native/model operations."""
        self.serial += 1
        directory = self.root / f"episode-{self.serial}"
        directory.mkdir()
        scales = scales or {}
        base = ClimberProfile("baseline")
        physical = asdict(base)
        physical.update(name=name, **{k: getattr(base, k) * v for k, v in scales.items()})
        profile = ClimberProfile(**physical)
        world = dict(hand_target_delta_xyz_m=[0., 0., 0.], foot_target_delta_xyz_m=[0., 0., 0.],
                     foot_friction=friction, hand_quality=1.)
        case = dict(profile=name, world=world_name, seed=seed, profile_physical=physical, world_physical=world)
        config = dict(profile=name, profile_scales=scales, world=world_name, world_config=world,
                      seed=seed, mode="route", dt=.002, guide_files={"nominal.npz": "a" * 64})
        request = {k: "fixture" for k in learning.REQUEST_FIELDS}
        request.update(id=directory.name, output=str(directory), kind="teacher", config=config,
                       producer_git="b" * 40, sources={"producer.py": "c" * 64}, quota={}, pool="diagnostic",
                       cpus=[0, 1], proposal_sha256=learning.PROPOSAL_SHA256, state="reserved")
        elapsed = np.array([.02, .004, .02, .006])
        times = 2. + np.r_[0., np.cumsum(elapsed)[:-1]]
        observations = [self.obs(i, profile) for i in range(5)]
        actions = np.tile(np.linspace(-.4, .6, 26), (4, 1)).astype(np.float32)
        for i in range(4):
            observations[i + 1]["previous_action"] = actions[i].copy()
        arrays = {prefix + k: np.stack([observations[i + side][k] for i in range(4)])
                  for prefix, side in (("obs__", 0), ("next__", 1)) for k in learning.KEYS}
        issued = np.zeros((4, 32))
        issued[:, 3] = 1.
        issued[:, 7:] = arrays["next__reference_position"]
        offsets = np.tile(np.linspace(.01, .025, 25), (4, 1))
        intended = np.tile(np.linspace(-.8, .8, 25), (4, 1))
        arrays.update(actions=actions, rewards=np.array([-.1, .2, -.3, 5.]),
            terminated=np.array([False, False, False, True]), truncated=np.zeros(4, dtype=bool),
            elapsed_s=elapsed, preaction_time_s=times, move_id=np.arange(4), next_move_id=np.arange(1, 5),
            issued_q_ref=issued, issued_qd_ref=np.zeros((4, 31)), guide_time_s=np.array([1., 2., 3., 4.]),
            guide_anchor=issued[:, 7:] - offsets - learning.DECODER["offset_rad"] * intended, profile_offset=offsets)
        action_ticks = round(elapsed.sum() / .002)
        count = 1000 + action_ticks
        actual = dict(episodes=1, native_intervals=count, optimizer_updates=0, policy_decisions=4, teacher=1, evaluation=0)
        names = ["synthetic_joint_" + str(i) for i in range(25)]
        metrics = dict(available=True, errors=[], model=dict(joint_names=names, qpos_indices=list(range(7, 32)),
                       root_actuator_count=0, timestep_s=.002, motor_limits_Nm=[100.] * 25,
                       limits_rad=[[-math.pi, math.pi]] * 25))
        quality = dict(available=True, timestep_s=.002, actuator_joints=names)
        for phase, ticks, start in (("source", 1000, 0.), ("actions", action_ticks, 2.)):
            metrics[phase] = dict(native_intervals=ticks, finite_samples=ticks, compiled_limits_changed=False,
                start_time_s=start, end_time_s=start + ticks * .002,
                **{k: 0. for k in ("unavailable_intervals", "clock_errors", "warning_count_max", "external_force_max_abs",
                "root_actuation_max_abs", "motor_violation_max_Nm", "rom_violation_max_rad", "root_linear_speed_max_m_s",
                "root_angular_speed_max_rad_s", "hinge_speed_max_rad_s")})
            quality[phase] = dict(native_intervals=ticks, fatigue_updates=ticks,
                counts=dict(observed_unavailable_intervals=0, applied_hand_load_checked_intervals=ticks),
                contacts={epoch: dict(sampled_intervals=ticks,
                    required_stance_valid_fraction=1., feet_measurement_valid_fraction=1.,
                    attached_hands_valid_fraction=1. if epoch == "endpoint" else None)
                    for epoch in ("applied", "endpoint")})
            if phase == "source":
                quality[phase]["contacts"]["applied"].update(sampled_intervals=0,
                    required_stance_valid_fraction=None, feet_measurement_valid_fraction=None)
            quality[phase]["metrics"] = {field: dict(samples=ticks - int(phase == "source" and field in
                ("fd_jerk_rad_s3", "torque_variation_Nm", "torque_rate_Nm_s")), max_abs=[0.] * 25) for field in
                ("hinge_velocity_rad_s", "fd_acceleration_rad_s2", "applied_torque_Nm", "applied_native_qacc_rad_s2",
                 "work_absolute_J", "work_positive_J", "work_negative_J", "requested_torque_Nm", "commanded_torque_Nm",
                 "command_limits_Nm", "requested_clipped", "applied_at_limit", "fd_jerk_rad_s3", "torque_variation_Nm", "torque_rate_Nm_s")}
            quality[phase]["metrics"]["command_limits_Nm"].update(min=[100.] * 25, max=[100.] * 25)
        goals = [(limb, "target-" + str(i)) for i, limb in enumerate(("RIGHT_HAND", "LEFT_FOOT", "LEFT_HAND", "RIGHT_FOOT"))]
        result = dict(complete=True, physical_success=True, climb_success=True, sources_unchanged=True,
            training=False, native_state_adoption=False, producer_git=request["producer_git"], world=case["world"],
            world_variation_implemented=world_name != "train_nominal",
            profile=physical, error=None, problems=[], mode="route", causal_transition_count=4,
            actual_resources=actual, native_steps=count, fatigue_updates=count, recorder_steps=count,
            physical_metrics=metrics, quality=quality, final_info=dict(climb_success=True, completed_moves=4,
                observation_valid=True, fatigue_accounting_valid=True, readiness=dict(ready=True, duration=.5)),
            actual_pelvis_rise_m=.08, final_measurement=dict(contacts_valid=True, contacts=dict(goals)),
            events=[dict(event="MOVE_READY", limb=l, target=t) for l, t in goals], decisions=[])
        for i in range(4):
            result["decisions"].append(dict(index=i, move_id=i, reward=float(arrays["rewards"][i]),
                causal_transition_retained=True, guide_context={k: arrays[k][i].tolist() for k in
                    ("guide_time_s", "guide_anchor", "profile_offset")},
                info=dict(observation_valid=True, reward_measurement_valid=True, fatigue_accounting_valid=True,
                    elapsed_s=float(elapsed[i]), requested_action=actions[i].tolist(),
                    issued_q_ref=issued[i].tolist(), issued_qd_ref=[0.] * 31)))
        if alter is not None:
            alter(request, result, arrays)
        snapshot = dict(producer_git=request["producer_git"], sources=request["sources"], guide_files=config["guide_files"])
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        payload = {"causal_transitions.npz": buffer.getvalue()}
        for filename, value in (("request.json", request), ("result.json", result), ("source_snapshot.json", snapshot)):
            payload[filename] = json.dumps(value, allow_nan=False).encode()
        supervisor = dict(request, state="succeeded", actual_complete=True, actual=actual,
            details=dict(returncode=0, hard_limit=False, reason=None,
                         files={"result.json": hashlib.sha256(payload["result.json"]).hexdigest()}))
        payload["supervisor.json"] = json.dumps(supervisor, allow_nan=False).encode()
        for filename, raw in payload.items():
            (directory / filename).write_bytes(raw)
        files = {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}
        return str(directory), files, case

    def config(self, entries):
        bank = {case["profile"]: dict(split="known" if case["profile"].startswith("known_") else "train",
                                     physical=case["profile_physical"]) for _, _, case in entries}
        worlds = {case["world"]: dict(split="train", physical=case["world_physical"]) for _, _, case in entries}
        return dict(dataset=[p for p, _, _ in entries], dataset_files={p: files for p, files, _ in entries},
            physical_traincases={p: case for p, _, case in entries}, split_manifest=dict(profiles=bank, worlds=worlds))

    def test_import_has_no_actor_or_frozen_learning_dependency(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("boulder_v1.motor_learning", sys.modules)
        self.assertNotIn("boulder_v1.motor_teacher", learning.__dict__)

    def test_labels_subtract_nonzero_actual_profile_offset(self):
        offset = np.full((2, 25), .021)
        anchor = np.full((2, 25), -.13)
        expected = np.tile(np.linspace(-.9, .9, 25), (2, 1))
        bound = learning.DECODER["offset_rad"]
        labels, mask = learning.offset_labels(anchor + offset + bound * expected, anchor, offset, [.02, .02])
        np.testing.assert_allclose(labels, expected, atol=3e-8, rtol=0.)
        self.assertTrue(mask.all())
        self.assertFalse(np.allclose((anchor + offset + bound * expected - anchor) / bound, labels))

    def test_partial_windows_censored_not_removed_and_full_outliers_rejected(self):
        issued = np.zeros((3, 25))
        issued[1] = 2. * learning.DECODER["offset_rad"]
        labels, mask = learning.offset_labels(issued, np.zeros_like(issued), np.zeros_like(issued), [.02, .002, .02])
        np.testing.assert_array_equal(mask, [True, False, True])
        np.testing.assert_array_equal(labels[1], np.full(25, 2.))
        with self.assertRaisesRegex(ValueError, "exceed"):
            learning.offset_labels(issued, np.zeros_like(issued), np.zeros_like(issued), [.02] * 3)
        for dt in (0., -.002, .0201, float("nan")):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                learning.full_window_mask([dt])

    def test_episode_gae_never_crosses_real_episode_boundaries(self):
        adv, returns = learning.duration_gae([1., 2., 100., 3.], [0.] * 4, [0., 999., 0., 999.],
            [.02, .01, .02, .02], [False, True, False, True], [False] * 4, [0, 0, 1, 1], lam=1.)
        np.testing.assert_allclose(returns, [1. + .999 * 2., 2., 100. + .999 * 3., 3.], atol=1e-12, rtol=0.)
        np.testing.assert_array_equal(adv, returns)

    def test_truncation_and_normal_boundary_bootstrap_but_terminal_does_not(self):
        _, returns = learning.duration_gae([1., -2., 3.], [.5, .6, .7], [4., 1000., 5.],
            [.01, .02, .004], [False, True, False], [True, False, False], [0, 1, 2])
        np.testing.assert_allclose(returns, [1. + .999 ** .5 * 4., -2., 3. + .999 ** .2 * 5.], atol=1e-12, rtol=0.)

    def test_lambda_is_applied_in_actual_physical_time(self):
        adv, _ = learning.duration_gae([1., 2.], [.3, .4], [.4, 7.], [.01, .002],
            [False, False], [False, False], [0, 0])
        last = 2. + .999 ** .1 * 7. - .4
        first = 1. + .999 ** .5 * .4 - .3 + .999 ** .5 * .98 ** .5 * last
        np.testing.assert_allclose(adv, [first, last], atol=1e-12, rtol=0.)

    def test_gae_rejects_invented_boundaries_reused_episodes_and_nonfinite(self):
        for ids, terminals in (([0, 1], [False, True]), ([0, 0], [True, True])):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                learning.duration_gae([1., 2.], [0., 0.], [0., 0.], [.02, .02], terminals, [False, False], ids)
        with self.assertRaises(ValueError):
            learning.duration_gae([1., 2., 3.], [0.] * 3, [0.] * 3, [.02] * 3,
                                  [True] * 3, [False] * 3, [0, 1, 0])
        with self.assertRaises(ValueError):
            learning.duration_gae([float("nan")], [0.], [0.], [.02], [True], [False], [0])

    def test_reward_terminal_potential_and_outcome_masks(self):
        inputs = dict(elapsed_s=.01, previous_distance_m=.2, distance_m=.1)
        normal = reward_terms(MotorSkillSpec(), **inputs)
        success = reward_terms(MotorSkillSpec(), **inputs, physical_success=True)
        failure = reward_terms(MotorSkillSpec(), **inputs, physical_failure=True)
        self.assertAlmostEqual(normal["progress"], .25 * (.2 - .999 ** .5 * .1))
        self.assertEqual(success["progress"], .05)
        self.assertEqual(failure["progress"], .05)
        self.assertEqual((normal["outcome"], success["outcome"], failure["outcome"]), (0., 5., -5.))

    def test_segmentation_uses_elapsed_time_not_rows_or_move_ids(self):
        blocks = learning.elapsed_segments([.02, .002, .018, .02, .004, .02], [0, 0, 0, 0, 1, 1], .02)
        np.testing.assert_array_equal(blocks, [0, 1, 1, 2, 0, 0])

    def test_normalizer_frozen_train_only_and_masks_constant_features(self):
        x = np.stack([learning.flatten(self.obs()) for _ in range(4)])
        x[:, 0] = [0., 1., 2., 3.]
        normalizer = learning.Normalizer.fit(x)
        saved = normalizer.metadata()
        holdout = x[0].copy()
        holdout[1:] = 1e6
        transformed = normalizer.transform(holdout)
        self.assertEqual(normalizer.feature_mask[0], 1.)
        self.assertEqual(normalizer.feature_mask[1], 0.)
        self.assertEqual(transformed[1], 0.)
        self.assertEqual(saved, normalizer.metadata())
        self.assertFalse(normalizer.mean.flags.writeable)
        restored = learning.Normalizer(**saved)
        np.testing.assert_array_equal(restored.transform(x), normalizer.transform(x))
        with self.assertRaises(ValueError):
            learning.Normalizer.fit(np.full_like(x, np.nan))
        with self.assertRaises(ValueError):
            learning.Normalizer(normalizer.mean, np.zeros_like(normalizer.scale), normalizer.units, normalizer.feature_mask)

    def test_train_test_physical_profile_aliases_and_world_aliases_rejected(self):
        entry = self.fixture()
        config = self.config([entry])
        case = entry[2]
        learning.validate_fit_cases([case], config["split_manifest"])
        for kind, key in (("profiles", "profile"), ("worlds", "world")):
            altered = deepcopy(config["split_manifest"])
            physical = deepcopy(case[key + "_physical"])
            if kind == "profiles":
                physical.update(name="renamed_test", power_scale=.7)
            else:
                physical["hand_target_delta_xyz_m"] = [0, 0, 0]
            altered[kind]["test_alias"] = dict(split="test", physical=physical)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "physical"):
                learning.validate_fit_cases([case], altered)
        altered = deepcopy(config["split_manifest"])
        altered["profiles"][case["profile"]]["split"] = "validation"
        with self.assertRaises(ValueError):
            learning.validate_fit_cases([case], altered)

    def test_known_plus_five_allowed_explicitly_not_blind(self):
        entry = self.fixture(name="known_longer_regression", scales={k: 1.05 for k in
            ("upper_arm_length", "forearm_length", "thigh_length", "shin_length")})
        data = learning.load_dataset(self.config([entry]))
        self.assertEqual(data["provenance"][0]["physical_traincase"]["profile"], "known_longer_regression")
        self.assertFalse(data["imitation"][1])

    def test_multi_episode_dataset_preserves_actual_requests_rewards_and_offsets(self):
        entries = [self.fixture(), self.fixture(name="train_compact", scales=dict(thigh_length=.98), seed=202,
                                               world_name="train_lower", friction=.8)]
        data = learning.load_dataset(self.config(entries))
        np.testing.assert_array_equal(data["episode_ids"], [0] * 4 + [1] * 4)
        np.testing.assert_array_equal(data["imitation"], [True, False, True, False] * 2)
        np.testing.assert_allclose(data["labels"], np.tile(np.linspace(-.8, .8, 25), (8, 1)), atol=4e-8)
        np.testing.assert_array_equal(data["arrays"]["rewards"], [-.1, .2, -.3, 5.] * 2)
        self.assertEqual(data["arrays"]["actions"].shape, (8, 26))
        self.assertNotEqual(data["provenance"][0]["physical_traincase"]["profile"], data["provenance"][1]["physical_traincase"]["profile"])
        self.assertNotEqual(data["provenance"][0]["physical_traincase"]["world"], data["provenance"][1]["physical_traincase"]["world"])
        self.assertEqual(data["action_abi"]["actor_size"], 25)

    def test_hashes_are_exact_and_all_provenance_receipts_mandatory(self):
        entry = self.fixture()
        config = self.config([entry])
        config["dataset_files"][entry[0]]["causal_transitions.npz"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "identity"):
            learning.load_dataset(config)
        for missing in learning.REQUIRED_FILES:
            hashes = dict(entry[1])
            hashes.pop(missing)
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                learning._read_bundle(entry[0], hashes)

    def test_negative_incomplete_and_counterfactual_teacher_evidence_rejected(self):
        alterations = [lambda q, r, a: r.update(physical_success=False),
            lambda q, r, a: r.update(complete=False), lambda q, r, a: r.update(mode="first_foot"),
            lambda q, r, a: r.update(training=True), lambda q, r, a: r.update(native_state_adoption=True),
            lambda q, r, a: r.update(fatigue_updates=0), lambda q, r, a: r.update(events=[]),
            lambda q, r, a: r["physical_metrics"]["actions"].update(hinge_speed_max_rad_s=1.01),
            lambda q, r, a: r["quality"]["actions"]["contacts"]["applied"].update(sampled_intervals=0),
            lambda q, r, a: a.update(counterfactual=np.ones(4)),
            lambda q, r, a: a.pop("guide_anchor"), lambda q, r, a: a["terminated"].__setitem__(-1, False),
            lambda q, r, a: r["decisions"][1]["info"].update(reward_measurement_valid=False),
            lambda q, r, a: r["decisions"][1].update(causal_transition_retained=False),
            lambda q, r, a: r["decisions"][1]["info"].update(requested_action=[0.] * 26)]
        for alter in alterations:
            entry = self.fixture(alter=alter)
            with self.subTest(alter=alter), self.assertRaises((ValueError, KeyError)):
                learning.load_dataset(self.config([entry]))

    def test_applied_hand_load_counter_is_direct_complete_and_not_a_foot_fraction(self):
        for phase in ("source", "actions"):
            for count in (None, 0, -1, True, 999999):
                def alter(q, r, a):
                    counts = r["quality"][phase]["counts"]
                    if count is None:
                        counts.pop("applied_hand_load_checked_intervals")
                    else:
                        counts["applied_hand_load_checked_intervals"] = count
                    r["quality"][phase]["contacts"]["applied"]["attached_hands_valid_fraction"] = 1.
                entry = self.fixture(alter=alter)
                with self.subTest(phase=phase, count=count), self.assertRaisesRegex(ValueError, "hand load"):
                    learning.load_dataset(self.config([entry]))
            entry = self.fixture(alter=lambda q, r, a: r["quality"][phase]["counts"].update(
                applied_hand_load_checked_intervals=r["quality"][phase]["native_intervals"] - 1))
            with self.assertRaisesRegex(ValueError, "hand load"):
                learning.load_dataset(self.config([entry]))

    def test_source_applied_foot_query_coverage_can_be_reported_partial_not_invented(self):
        for sampled in (0, 500, 1000):
            def alter(q, r, a):
                r["quality"]["source"]["contacts"]["applied"].update(sampled_intervals=sampled,
                    required_stance_valid_fraction=1. if sampled else None,
                    feet_measurement_valid_fraction=1. if sampled else None)
            entry = self.fixture(alter=alter)
            self.assertEqual(len(learning.load_dataset(self.config([entry]))["x"]), 4)
        for phase, epoch in (("source", "endpoint"), ("actions", "applied"), ("actions", "endpoint")):
            entry = self.fixture(alter=lambda q, r, a: r["quality"][phase]["contacts"][epoch].update(sampled_intervals=0))
            with self.subTest(phase=phase, epoch=epoch), self.assertRaisesRegex(ValueError, "foot coverage"):
                learning.load_dataset(self.config([entry]))
        entry = self.fixture(alter=lambda q, r, a: r["quality"]["actions"]["contacts"]["endpoint"].update(attached_hands_valid_fraction=None))
        with self.assertRaisesRegex(ValueError, "endpoint attached hand"):
            learning.load_dataset(self.config([entry]))

    def test_missing_world_config_is_not_backfilled_from_manifest(self):
        entry = self.fixture(alter=lambda q, r, a: q["config"].pop("world_config"))
        with self.assertRaisesRegex(ValueError, "traincase"):
            learning.load_dataset(self.config([entry]))

    def test_versioned_decoder_covers_measured_success_bound_without_clipping(self):
        self.assertEqual(learning.DECODER["version"], "motor_followup_offset_v3")
        self.assertEqual(learning.DECODER["offset_rad"], .25)
        effects = np.full((1, 25), -.1952450372084203)
        labels, mask = learning.offset_labels(effects, np.zeros_like(effects), np.zeros_like(effects), [.02])
        np.testing.assert_allclose(labels * learning.DECODER["offset_rad"], effects, rtol=0., atol=6e-9)
        self.assertTrue(mask[0])
        self.assertTrue(np.all(np.abs(labels) < 1.))
        with self.assertRaisesRegex(ValueError, "exceed decoder"):
            learning.offset_labels(np.full((1, 25), learning.DECODER["offset_rad"] + .000001), np.zeros_like(effects), np.zeros_like(effects), [.02])

    def test_causal_continuity_and_actual_next_reference_must_match(self):
        for alter in (lambda q, r, a: a["preaction_time_s"].__setitem__(1, 4.),
                      lambda q, r, a: a["next_move_id"].__setitem__(1, 1),
                      lambda q, r, a: a["next__joint_position"].__setitem__((0, 0), .1),
                      lambda q, r, a: a["next__reference_position"].__setitem__((-1, 0), .1),
                      lambda q, r, a: a["profile_offset"].__setitem__((1, 0), .1)):
            entry = self.fixture(alter=alter)
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                learning.load_dataset(self.config([entry]))

    def test_request_case_world_profile_and_seed_binding(self):
        entry = self.fixture()
        for key, bad in (("seed", 202), ("world", "test_side"), ("profile", "test_arm_ratio"),
                         ("world_physical", dict(foot_friction=.7))):
            config = self.config([entry])
            config["physical_traincases"] = deepcopy(config["physical_traincases"])
            config["physical_traincases"][entry[0]][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                learning.load_dataset(config)

    def test_supervisor_and_source_provenance_cannot_be_silent_assertions(self):
        entry = self.fixture()
        for name, mutate in (("supervisor.json", lambda d: d.update(state="failed")),
                             ("supervisor.json", lambda d: d["details"]["files"].update({"result.json": "0" * 64})),
                             ("source_snapshot.json", lambda d: d.update(producer_git="different"))):
            directory, payload = learning._read_bundle(entry[0], entry[1])
            value = json.loads(payload[name])
            mutate(value)
            payload[name] = json.dumps(value).encode()
            with self.subTest(name=name), patch.object(learning, "_read_bundle", return_value=(directory, payload)), self.assertRaises(ValueError):
                learning._episode(entry[0], entry[1], entry[2])

    def test_decoder_all_joint_authority_and_arbitrary_goal_limbs(self):
        obs = self.obs()
        anchor, offset = np.full(25, -.015), np.full(25, .015)
        request = np.r_[np.linspace(-.8, -.1, 12), np.linspace(.1, .8, 13)]
        actions = []
        for i in range(4):
            obs["goal_limb"][:] = 0.
            obs["goal_limb"][i] = 1.
            actions.append(learning.decode_request(obs, request, anchor, offset, grip_request=-1., dt=.002, steps=10))
        for action in actions:
            np.testing.assert_array_equal(action, actions[0])
            self.assertEqual(action[-1], -1.)
            self.assertTrue(np.all(np.abs(action) <= 1.))
        self.assertTrue(np.all(np.abs(actions[0][:25]) > .001))
        with self.assertRaises(ValueError):
            learning.decode_request(obs, np.full(25, 1.01), anchor, offset, grip_request=0., dt=.002, steps=10)

    def test_guide_context_grip_matches_nonlearning_rule_without_teacher_action(self):
        positions = np.tile(np.arange(25), (2, 1))
        guide = SimpleNamespace(positions=positions, _source_offset=np.full(25, .012), releases=[1.] * 4,
            time=lambda env, future=0.: 2. + future, sample=lambda values, time: values[0],
            action=lambda *args: self.fail("Teacher action/Jacobian must not run"))
        for index, is_hand in enumerate((False, True, False, True)):
            env = SimpleNamespace(spec=SimpleNamespace(policy_period_s=.02), goal=(SimpleNamespace(is_hand=is_hand), "target"),
                                  _move_index=index, _task_moves=4, _released=False)
            context = learning.guide_context(env, guide)
            self.assertEqual(context["grip_request"], -1. if is_hand else 0.)
            env._released = True
            self.assertEqual(learning.guide_context(env, guide)["grip_request"], 1. if is_hand else 0.)
            np.testing.assert_array_equal(context["profile_offset"], np.full(25, .012))

    def test_tanh_density_jacobian_is_before_decoder_and_stable_at_large_latents(self):
        z = np.linspace(-1., 1., 25)
        log_std = np.full(25, math.log(.3))
        normal = (-.5 * (z / .3) ** 2 - log_std - .5 * math.log(2. * math.pi)).sum()
        expected = normal - np.log1p(-np.tanh(z) ** 2).sum()
        self.assertAlmostEqual(float(learning.tanh_gaussian_log_prob(z, np.zeros(25), log_std)), expected, places=11)
        self.assertTrue(np.isfinite(learning.tanh_gaussian_log_prob(np.full(25, 100.), np.zeros(25), log_std)))

    def collector(self):
        # Test only pure collection. Never invoke the lazy actor/optimizer constructor.
        collector = object.__new__(learning.PPOContinuation)
        collector.buffer, collector.history = [], []
        collector.collection_cases = [self.fixture()[2]]
        collector.episode, collector.last_next, collector.last_time = None, None, None
        collector.closed, collector.aborted = False, False
        return collector

    def record(self, collector, i=0, **kwargs):
        arguments = dict(obs=self.obs(i), latent=np.zeros(25), old_logp=-1., value=.1, reward=-.2,
            elapsed_s=.004, terminated=False, truncated=False, next_obs=self.obs(i + 1),
            episode_id=0, preaction_time_s=2. + .004 * i,
            physical_traincase=collector.collection_cases[0],
            info=dict(observation_valid=True, reward_measurement_valid=True, fatigue_accounting_valid=True, elapsed_s=.004))
        arguments.update(kwargs)
        if "info" not in kwargs:
            arguments["info"].update(cost_measurement_valid=True, reward_terms={"time": arguments["reward"]},
                bootstrap=not arguments["terminated"], physical_failure=False, physical_success=bool(arguments["terminated"]))
        collector.record(**arguments)

    def test_authority_is_actual_designated_limb_C2_and_all_joint_scalar(self):
        for limb in range(4):
            obs = self.obs(limb)
            for duration, expected in ((0., 0.), (.1, 0.), (.2, .5), (.3, 1.), (1., 1.)):
                obs["contact_timers"][limb, 0] = duration
                self.assertAlmostEqual(learning.phase_authority(obs), expected, places=6)
            obs["contact_state"][limb, 0] = 1.
            self.assertEqual(learning.phase_authority(obs), 0.)
            obs["contact_state"][limb, 0] = 0.
            obs["contact_state"][limb, 3] = 0.
            self.assertEqual(learning.phase_authority(obs), 0.)
        obs = self.obs()
        obs["contact_state"][:, 3] = 0.
        a = learning.decode_request(obs, np.ones(25), np.zeros(25), np.zeros(25), grip_request=0., dt=.002, steps=10)
        b = learning.decode_request(obs, -np.ones(25), np.zeros(25), np.zeros(25), grip_request=0., dt=.002, steps=10)
        np.testing.assert_array_equal(a, b)
        obs["goal_limb"][:] = 0.
        with self.assertRaises(ValueError):
            learning.phase_authority(obs)

    def test_previous_action_features_excluded_not_accepted_references_or_capacity(self):
        x = np.stack([learning.flatten(self.obs(i)) for i in range(4)])
        start = sum(np.prod(OBSERVATION_SHAPES[k]) for k in learning.KEYS[:learning.KEYS.index("previous_action")])
        x[:, int(start):int(start) + 26] = np.arange(4)[:, None]
        x[:, :25] += np.arange(4)[:, None]
        normalizer = learning.Normalizer.fit(x)
        self.assertFalse(normalizer.feature_mask[int(start):int(start) + 26].any())
        self.assertTrue(normalizer.feature_mask[:25].all())
        changed = x.copy()
        changed[:, int(start):int(start) + 26] = 999.
        np.testing.assert_array_equal(normalizer.transform(x), normalizer.transform(changed))

    def test_bc_mask_excludes_partial_source_and_ramp_without_dividing_effect(self):
        effects = np.full((4, 25), .12)
        effects[:2] = 10.  # Incompatible effects remain ignored evidence, not clipped labels.
        labels, mask = learning.offset_labels(effects, np.zeros_like(effects), np.zeros_like(effects),
            [.02, .02, .02, .002], authorities=[0., .001, 1., 1.])
        np.testing.assert_array_equal(mask, [False, False, True, False])
        np.testing.assert_allclose(labels, effects / learning.DECODER["offset_rad"], atol=3e-6)

    def test_active_kl_and_advantages_ignore_source_rows(self):
        np.testing.assert_array_equal(learning.active_advantages([999., 1., 3.], [False, True, True]), [0., -1., 1.])
        self.assertEqual(learning.active_kl([999.], [False]), 0.)
        expected = np.expm1(.1) - .1
        self.assertAlmostEqual(learning.active_kl([999., .1], [False, True]), expected)
        self.assertEqual(learning.LOGP_REPLAY_TOLERANCE, .002)

    def test_lazy_inactive_actor_graph_and_zero_initialization_contract(self):
        # Static contracts only. Real autograd/Adam invariance is checked inside
        # future flush(), not exercised or claimed by these guarded tests.
        import ast
        tree = ast.parse(Path(learning.__file__).read_text())
        policy = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_policy_type")
        source = ast.unparse(policy)
        self.assertIn("nn.init.zeros_(self.actor[-1].weight)", source)
        self.assertIn("nn.init.zeros_(self.actor[-1].bias)", source)
        self.assertIn("math.log(0.005)", source)
        ppo = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PPOContinuation")
        flush = next(n for n in ppo.body if isinstance(n, ast.FunctionDef) and n.name == "flush")
        guarded = next(n for n in ast.walk(flush) if isinstance(n, ast.If) and ast.unparse(n.test) == "len(actor_idx)")
        self.assertIn("self.policy.log_prob", ast.unparse(guarded))
        self.assertIn("frozen_actor", ast.unparse(flush))
        adam = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CPUAdam")
        self.assertIn("if grad is None:", ast.unparse(adam))
        self.assertIn("p.grad = None", ast.unparse(adam))

    def test_terminal_outcome_only_is_returned_payoff_not_measured_zero_cost(self):
        collector = self.collector()
        info = dict(observation_valid=True, fatigue_accounting_valid=True, elapsed_s=.004, bootstrap=False,
            physical_failure=True, physical_success=False, reward_measurement_valid=False,
            cost_measurement_valid=False, reward_terms={"outcome": -5.}, measured_costs={"work_absolute_J": .17})
        self.record(collector, terminated=True, reward=-5., info=info)
        row = collector.buffer[-1]
        self.assertTrue(row["outcome_only"])
        self.assertFalse(row["cost_measurement_valid"])
        self.assertEqual(row["measured_costs"], info["measured_costs"])
        self.assertIn("unmeasured costs not zero/measured", row["reward_scope"])
        for change in (dict(physical_failure=False), dict(physical_success=True), dict(bootstrap=True),
                       dict(observation_valid=False), dict(fatigue_accounting_valid=False), dict(resource_abort=True),
                       dict(operational_abort=True), dict(cost_measurement_valid=True), dict(reward_terms={"outcome": -4.}),
                       dict(reward_terms={"outcome": -5., "work": 0.})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                learning.transition_reward_scope(-5., .004, True, False, dict(info, **change))
        for reward, elapsed, terminal, truncation in ((-4., .004, True, False), (-5., 0., True, False),
                                                     (-5., .004, False, False), (-5., .004, False, True)):
            with self.assertRaises(ValueError):
                learning.transition_reward_scope(reward, elapsed, terminal, truncation, info)

    def test_collection_preserves_nonterminal_tail_and_refuses_abort_as_terminal(self):
        collector = self.collector()
        self.record(collector)
        self.record(collector, 1)
        self.assertEqual(len(collector.buffer), 2)
        self.assertFalse(collector.buffer[-1]["terminated"])
        with self.assertRaises(ValueError):
            self.record(collector, 2, episode_id=1)
        with self.assertRaises(ValueError):
            self.record(collector, 2, info=dict(resource_abort=True, elapsed_s=.004))
        receipt = collector.discard_abort()
        self.assertEqual(receipt["discarded_transitions"], 2)
        self.assertFalse(receipt["fabricated_terminal"])
        with self.assertRaises(ValueError):
            self.record(collector, 2)

    def test_collection_real_terminal_and_truncation_can_start_new_episode(self):
        collector = self.collector()
        self.record(collector, terminated=True)
        self.record(collector, episode_id=1, truncated=True, preaction_time_s=0.)
        self.assertEqual(len(collector.buffer), 2)
        self.assertTrue(collector.buffer[-1]["truncated"])

    def test_collection_rejects_unregistered_holdout_and_physical_profile_mismatch(self):
        collector = self.collector()
        case = deepcopy(collector.collection_cases[0])
        case["profile"] = "test_alias"
        with self.assertRaisesRegex(ValueError, "heldout"):
            self.record(collector, physical_traincase=case)
        obs = self.obs()
        obs["capabilities"][0] *= 1.05
        with self.assertRaisesRegex(ValueError, "physical profile"):
            self.record(collector, obs=obs)

    def test_training_authorization_fails_before_any_actor_import(self):
        with self.assertRaisesRegex(ValueError, "approved"):
            learning._approved_job(dict(kind="bc", pool="training", proposal_sha256="old"), SimpleNamespace())
        self.assertNotIn("torch", sys.modules)

    def test_missing_or_negative_whole_route_gate_fails_without_torch(self):
        entry = self.fixture()
        job = json.loads((Path(entry[0]) / "request.json").read_text())
        job.update(kind="training", pool="training")
        job["config"]["algorithm"] = "bc"
        rules = dict(proposal_sha256=learning.PROPOSAL_SHA256, native_episode_starts=160, optimizer_updates=100000,
                     evaluation_escrow=dict(episodes=48), learner_gpu_authorized=False)
        supervisor = SimpleNamespace(rules=rules, get=lambda identity: dict(job, state="running", actual_complete=False))
        budget = SimpleNamespace(job=job, supervisor=supervisor, charge=lambda *a: self.fail("No resource charges in pure tests"))
        with self.assertRaisesRegex(ValueError, "qualification"):
            learning._approved_job(job, budget)
        job["config"]["whole_route_gate"] = dict(directory=entry[0], files=entry[1], physical_traincase=entry[2])
        learning._approved_job(job, budget)
        for alias in ("bc", "ppo"):
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "approved"):
                learning._approved_job(dict(job, kind=alias), budget)
        negative = self.fixture(alter=lambda q, r, a: r.update(climb_success=False))
        job["config"]["whole_route_gate"] = dict(directory=negative[0], files=negative[1], physical_traincase=negative[2])
        with self.assertRaisesRegex(ValueError, "Negative"):
            learning._approved_job(job, budget)
        self.assertNotIn("torch", sys.modules)

    def test_optimizer_path_does_not_import_torch_optim_or_dynamo(self):
        import ast
        tree = ast.parse(Path(learning.__file__).read_text())
        imports = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
        attributes = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
        self.assertFalse(any("torch.optim" in n or "torch._dynamo" in n for n in imports + attributes))
        self.assertNotIn("torch", sys.modules)

    def test_ppo_authority_uses_persisted_training_kind_and_algorithm_without_alias(self):
        entry = self.fixture()
        job = json.loads((Path(entry[0]) / "request.json").read_text())
        job.update(kind="training", pool="training")
        job["config"].update(algorithm="ppo", collection_cases=[entry[2]],
            split_manifest=self.config([entry])["split_manifest"],
            whole_route_gate=dict(directory=entry[0], files=entry[1], physical_traincase=entry[2]))
        live = dict(deepcopy(job), state="running", actual_complete=False)
        rules = dict(proposal_sha256=learning.PROPOSAL_SHA256, native_episode_starts=160, optimizer_updates=100000,
                     evaluation_escrow=dict(episodes=48), learner_gpu_authorized=False)
        budget = SimpleNamespace(job=deepcopy(job), supervisor=SimpleNamespace(rules=rules, get=lambda identity: live),
                                 charge=lambda *a: self.fail("No resource charges in pure tests"))
        learning._approved_job(job, budget)
        forged = deepcopy(job)
        forged["config"]["algorithm"] = "bc"
        with self.assertRaisesRegex(ValueError, "approved"):
            learning._approved_job(forged, budget)
        live["config"]["algorithm"] = "bc"
        with self.assertRaisesRegex(ValueError, "request-bound"):
            learning._approved_job(job, budget)
        self.assertNotIn("torch", sys.modules)

    def test_action_abi_rejects_missing_or_reordered_velocity_mapping(self):
        entry = self.fixture()
        abi = learning.load_dataset(self.config([entry]))["action_abi"]
        self.assertEqual(learning._action_abi(abi), abi)
        for bad in (dict(abi, actor_size=6), dict(abi, qvel_indices=list(reversed(abi["qvel_indices"]))),
                    dict(abi, joint_names=["same"] * 25)):
            with self.assertRaises(ValueError):
                learning._action_abi(bad)

    def test_lazy_training_source_keeps_charge_immediately_before_actual_step(self):
        # Static inspection is not execution coverage of real actor/optimizer code.
        import ast
        tree = ast.parse(Path(learning.__file__).read_text())
        step = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_step")
        calls = [ast.unparse(n.value) for n in step.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)]
        index = calls.index("optimizer.step()")
        self.assertEqual(calls[index - 1], "budget.charge('optimizer_updates')")
        top_imports = [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        self.assertFalse(any("torch" in n or "motor_learning" in n for n in top_imports))
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
