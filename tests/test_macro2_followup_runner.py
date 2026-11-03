"""NONPHYSICAL dispatcher contracts. Install reliability guards BEFORE importing.

All worker/native operations below are mocks. Synthetic success evidence tests
validation logic only, never contact feasibility or route qualification.
"""
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if "mj_step" not in getattr(sys.modules.get("mujoco"), "_nonphysical_entries", {}):
    raise RuntimeError("Install nonphysical guards before importing follow-up runner tests")

from scripts import run_macro2_followup as runner
from boulder_v1.schema import ClimberProfile


class FollowupRunnerTests(unittest.TestCase):
    def config(self, *arguments):
        return runner.configuration(runner.parser().parse_args(list(arguments) or ["--kind", "native"]),
            json.loads(runner.PROTOCOL.read_text()))

    def evidence(self, mode="hold"):
        """Invented small value fixture, deliberately NOT native evidence."""
        config = self.config("--kind", "native", "--mode", mode)
        limits = [100.] * 25
        metrics = dict(available=True, errors=[], model=dict(motor_limits_Nm=limits,
            joint_names=["fake" + str(i) for i in range(25)], qpos_indices=list(range(7, 32)),
            root_actuator_count=0, timestep_s=.002, limits_rad=[[-1., 1.]] * 25))
        quality = dict(available=True, timestep_s=.002, actuator_joints=["fake" + str(i) for i in range(25)])
        for phase in ("source", "actions"):
            metrics[phase] = dict(native_intervals=10, finite_samples=10, compiled_limits_changed=False,
                start_time_s=0., end_time_s=.02, unavailable_intervals=0, clock_errors=0, warning_count_max=0,
                external_force_max_abs=0., root_actuation_max_abs=0., motor_violation_max_Nm=0.,
                rom_violation_max_rad=0., root_linear_speed_max_m_s=0., root_angular_speed_max_rad_s=0.,
                hinge_speed_max_rad_s=0.)
            samples = {}
            for field in ("hinge_velocity_rad_s", "fd_acceleration_rad_s2", "applied_torque_Nm",
                    "applied_native_qacc_rad_s2", "work_absolute_J", "work_positive_J", "work_negative_J",
                    "requested_torque_Nm", "commanded_torque_Nm", "command_limits_Nm", "requested_clipped",
                    "applied_at_limit", "fd_jerk_rad_s3", "torque_variation_Nm", "torque_rate_Nm_s"):
                count = 9 if phase == "source" and field in ("fd_jerk_rad_s3", "torque_variation_Nm", "torque_rate_Nm_s") else 10
                samples[field] = dict(samples=count, max_abs=[0.] * 25)
            samples["command_limits_Nm"].update(min=limits.copy(), max=limits.copy())
            quality[phase] = dict(native_intervals=10, fatigue_updates=10, counts=dict(observed_unavailable_intervals=0),
                metrics=samples, contacts={epoch: dict(sampled_intervals=10, required_stance_valid_fraction=1.,
                    feet_measurement_valid_fraction=1., attached_hands_valid_fraction=1.) for epoch in ("applied", "endpoint")})
        final_info = dict(hold_success=mode == "hold", foot_success=mode == "first_foot", climb_success=mode == "route",
            observation_valid=True, fatigue_accounting_valid=True, readiness=dict(ready=True, duration=.5),
            completed_moves=4 if mode == "route" else int(mode == "first_foot"))
        result = dict(complete=True, physical_success=True, error=None, native_steps=20, fatigue_updates=20,
            recorder_steps=20, physical_metrics=metrics, quality=quality, final_info=final_info, decisions=[],
            events=[dict(event="MOVE_READY", limb=l, target=h) for l, h in
                (runner.GOALS if mode == "route" else runner.GOALS[:1] if mode == "first_foot" else [])],
            actual_pelvis_rise_m=.08, final_measurement=dict(contacts=dict(runner.GOALS), contacts_valid=True))
        return config, result

    def test_parser_has_no_training_render_or_actor_interface(self):
        for kind in ("training", "bc", "ppo", "evaluation", "render"):
            with self.subTest(kind=kind), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parser().parse_args(["--kind", kind])
        for flag in ("--policy", "--checkpoint", "--updates", "--longer"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parser().parse_args(["--kind", "native", flag, "anything"])
        for argv in ([], ["--status", "--kind", "native"], ["--status", "--recover"],
                     ["--kind", "native", "--dt", ".003"], ["--kind", "native", "--world", "test_side"]):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parser().parse_args(argv)

    def test_defaults_and_clock_seed_selection(self):
        config = self.config()
        self.assertEqual((config["pool"], config["profile"], config["world"], config["seed"]),
            ("diagnostic", "train_baseline", "train_nominal", 101))
        self.assertFalse(config["heldout_claim"])
        self.assertFalse(config["refine_hand"])
        self.assertFalse(config["refine_tail"])
        self.assertEqual(self.config("--kind", "native", "--dt", ".001", "--seed", "303")["seed"], 303)
        self.assertEqual(self.config("--kind", "baseline")["mode"], "route")

    def test_finite_bounded_cli_controls(self):
        for flag, values in (("--tempo", ("nan", "inf", ".49", "1.51")),
                             ("--source-clearance", ("nan", "inf", "-.001", ".011")),
                             ("--decisions", ("0", "-1", "805")), ("--seed", ("-1", str(2**32)))):
            for value in values:
                with self.subTest(flag=flag, value=value), self.assertRaises(ValueError):
                    self.config("--kind", "native", flag, value)
        self.assertEqual(self.config("--kind", "native", "--mode", "route", "--decisions", "3004")["decisions"], 3004)
        with self.assertRaises(ValueError):
            self.config("--kind", "native", "--mode", "route", "--decisions", "3005")

    def test_guide_options_and_frozen_baseline_are_not_silently_ignored(self):
        for arguments in (("--support-feedback",), ("--event-guidance",), ("--tempo", "1.2"),
                ("--guide", "unused"), ("--mode", "route", "--guide", "unused", "--landing-load"),
                ("--mode", "route", "--guide", "unused", "--source-clearance", ".001")):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.config("--kind", "native", *arguments)
        for arguments in (("--mode", "hold"), ("--profile", "known_longer_regression"), ("--seed", "202")):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.config("--kind", "baseline", *arguments)
        with self.assertRaisesRegex(ValueError, "requires a pinned guide"):
            self.config("--kind", "teacher", "--mode", "route")
        with self.assertRaises(ValueError):
            self.config("--kind", "check", "--profile-cpu")
        guided = self.config("--kind", "teacher", "--mode", "route", "--guide", "unused", "--event-guidance",
            "--support-feedback", "--cartesian-feedback", "--landing-load", "--source-clearance", ".01")
        self.assertTrue(guided["event_guidance"])

    def test_real_dataclass_profile_transform_does_not_modify_base(self):
        base = ClimberProfile("baseline")
        protocol = json.loads(runner.PROTOCOL.read_text())
        for name in protocol["profile_scales_relative_to_ClimberProfile_defaults"]:
            scales = runner.profile_scales(name, protocol)
            actual = runner.scaled_profile(base, name, scales)
            self.assertIsInstance(actual, ClimberProfile)
            self.assertEqual(actual.name, name)
            for field in base.__dataclass_fields__:
                if field != "name":
                    self.assertEqual(getattr(actual, field), getattr(base, field) * scales.get(field, 1.))
        self.assertEqual(base, ClimberProfile("baseline"))
        longer = self.config("--kind", "native", "--profile", "known_longer_regression")
        actual = runner.scaled_profile(base, longer["profile"], longer["profile_scales"])
        self.assertAlmostEqual(actual.thigh_length, .42 * 1.05)
        self.assertEqual(actual.strength_scale, 1.)

    def test_unknown_malformed_or_limit_expanding_profiles_rejected(self):
        for bank in (None, [], {}, {"bad": None}, {"bad": []}, {"bad": {"name": 1.}},
                {"bad": {"rom_scale": 1.1}}, {"bad": {"power_scale": 2.}},
                *({"bad": {"strength_scale": v}} for v in (True, 0., -1., "1", float("nan"), float("inf")))):
            with self.subTest(bank=bank), self.assertRaises(ValueError):
                runner.profile_scales("bad", {"profile_scales_relative_to_ClimberProfile_defaults": bank})
        with self.assertRaises(ValueError):
            self.config("--kind", "native", "--profile", "not_declared")

    def test_training_worlds_are_explicit_and_do_not_enable_heldout_profiles(self):
        world = self.config("--kind", "native", "--world", "train_bias")
        self.assertEqual(world["world_config"]["hand_target_delta_xyz_m"], [.01, 0, 0])
        with self.assertRaises(ValueError):
            self.config("--kind", "native", "--profile", "test_arm_ratio")
        with self.assertRaises(ValueError):
            self.config("--kind", "baseline", "--world", "train_bias")

    def test_hand_refinement_is_an_explicit_teacher_option(self):
        with self.assertRaises(ValueError):
            self.config("--kind", "teacher", "--mode", "route", "--guide", "unused", "--refine-hand")
        config = self.config("--kind", "teacher", "--mode", "route", "--guide", "unused",
            "--refine-hand", "--cartesian-feedback")
        self.assertTrue(config["refine_hand"])

    def test_tail_refinement_requires_pinned_guide_and_cartesian_feedback_independently_of_hand(self):
        for arguments in (("--refine-tail",), ("--refine-tail", "--cartesian-feedback"),
                ("--guide", "unused", "--refine-tail")):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.config("--kind", "native", "--mode", "route", *arguments)
        for kind in ("native", "teacher"):
            config = self.config("--kind", kind, "--mode", "route", "--guide", "unused",
                "--refine-tail", "--cartesian-feedback")
            self.assertIs(config["refine_tail"], True)
            self.assertIs(config["refine_hand"], False)
            self.assertIs(json.loads(json.dumps(config))["refine_tail"], True)
            base = self.config("--kind", kind, "--mode", "route", "--guide", "unused", "--cartesian-feedback")
            self.assertEqual(config, base | {"refine_tail": True})

    def test_resource_quotas_include_source_and_separate_tags_from_pools(self):
        for dt in (.001, .002):
            for mode, horizon in (("hold", 16), ("first_foot", 16), ("route", 60)):
                for kind in ("native", "teacher"):
                    if mode == "hold" and kind == "teacher":
                        continue
                    options = ("--guide", "unused") if kind == "teacher" else ()
                    config = self.config("--kind", kind, "--mode", mode, "--dt", str(dt), *options)
                    for pool in ("diagnostic", "evaluation"):
                        config["pool"] = pool
                        quota, cap, envs = runner.resources(kind, config)
                        self.assertEqual(set(quota), set(runner.account.COUNTERS))
                        self.assertEqual(quota["native_intervals"], round((horizon + 2) / dt))
                        self.assertEqual((quota["episodes"], cap, envs), (1, 1800, 1))
                        self.assertEqual((quota["teacher"], quota["evaluation"]), (1, 0) if kind == "teacher" else (0, 1))
                        self.assertEqual(quota["optimizer_updates"], 0)
        self.assertEqual(runner.resources("check", self.config("--kind", "check")),
            (dict.fromkeys(runner.account.COUNTERS, 0), 120, 0))
        self.assertEqual(runner.resources("baseline", self.config("--kind", "baseline"))[0]["policy_decisions"], 0)
        with self.assertRaisesRegex(ValueError, "Training pool"):
            self.config("--kind", "native", "--pool", "training")

    def test_malformed_resource_quota_inputs_fail_closed(self):
        for change in ({"episode_s": 120}, {"decisions": True}, {"decisions": 0}, {"decisions": 9000},
                {"dt": float("nan")}, {"dt": True}, {"pool": "training"}, {"mode": "fake"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.resources("native", self.config() | change)

    def test_missing_metrics_cannot_be_complete_or_physical_success(self):
        self.assertTrue(runner.physical_problems(dict(complete=True, physical_success=True), self.config()))
        for key in ("physical_metrics", "quality", "native_steps", "fatigue_updates", "final_info"):
            config, evidence = self.evidence()
            evidence.pop(key)
            with self.subTest(key=key):
                self.assertTrue(runner.physical_problems(evidence, config))

    def test_value_validator_rejects_missing_limits_and_per_native_quality(self):
        config, evidence = self.evidence()
        self.assertEqual(runner.physical_problems(evidence, config), [])
        for change in (lambda r: r["physical_metrics"]["actions"].update(compiled_limits_changed=True),
                lambda r: r["physical_metrics"]["source"].update(rom_violation_max_rad=None),
                lambda r: r["physical_metrics"]["actions"].update(hinge_speed_max_rad_s=1.01),
                lambda r: r["physical_metrics"]["actions"].update(finite_samples=9),
                lambda r: r["physical_metrics"]["actions"].update(start_time_s=None),
                lambda r: r["quality"]["actions"]["metrics"].pop("commanded_torque_Nm"),
                lambda r: r["quality"]["actions"]["metrics"]["command_limits_Nm"].update(max=[101.] * 25),
                lambda r: r["quality"]["actions"]["contacts"]["endpoint"].update(required_stance_valid_fraction=.9),
                lambda r: r["quality"]["source"].update(fatigue_updates=9),
                lambda r: r.update(native_steps=21)):
            altered = deepcopy(evidence)
            change(altered)
            self.assertTrue(runner.physical_problems(altered, config))

    def test_route_requires_four_ordered_goals_and_actual_pelvis_rise(self):
        config, evidence = self.evidence("route")
        self.assertEqual(runner.physical_problems(evidence, config), [])
        for events in ([], evidence["events"][:1], list(reversed(evidence["events"])), evidence["events"] * 2):
            self.assertIn("missing ordered four route goals", runner.physical_problems(evidence | {"events": events}, config))
        for rise in (None, float("nan"), .07999):
            self.assertIn("missing actual pelvis rise >= 0.08 m",
                runner.physical_problems(evidence | {"actual_pelvis_rise_m": rise}, config))
        foot_config, foot = self.evidence("first_foot")
        self.assertEqual(runner.physical_problems(foot, foot_config), [])
        self.assertTrue(runner.physical_problems(foot, config))
        baseline = evidence | {"moves": [dict(moving_limb=l, target=h, success=True) for l, h in runner.GOALS]}
        self.assertEqual(runner.physical_problems(baseline, config, baseline=True), [])
        baseline["moves"].reverse()
        self.assertIn("missing ordered four route goals", runner.physical_problems(baseline, config, baseline=True))

    def test_profile_transform_uses_wall_and_process_names_without_cumulative_partition(self):
        stats = {("slow.py", 3, "native_operation"): (2, 4, .1, .8, {}),
                 ("fast.py", 7, "control"): (1, 1, .2, .4, {})}
        result = runner.profile_summary(stats, 1.2, .9)
        self.assertEqual(result["operation_wall_s"], 1.2)
        self.assertEqual(result["operation_process_cpu_s"], .9)
        self.assertEqual(result["top_cumulative"][0]["total_calls"], 4)
        self.assertIn("overlap", result["scope"])
        self.assertNotIn("category_total_s", result)

    def test_status_and_recover_never_reserve_or_launch(self):
        for flag, method in (("--status", "status"), ("--recover", "recover")):
            supervisor = Mock()
            getattr(supervisor, method).return_value = {"jobs": []}
            with patch.object(runner.account, "Supervisor", return_value=supervisor), \
                    patch.object(runner, "source_identity") as identity, redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main([flag]), 0)
            supervisor.reserve.assert_not_called()
            supervisor.execute.assert_not_called()
            identity.assert_not_called()
            getattr(supervisor, method).assert_called_once_with()

    def test_clean_committed_source_gate_applies_to_all_nonchecks(self):
        for kind in ("native", "baseline", "teacher"):
            with patch.object(runner.subprocess, "check_output", return_value=" M src/changed.py\n") as git, \
                    self.assertRaisesRegex(ValueError, "clean committed"):
                runner.source_identity(kind)
            self.assertEqual(git.call_count, 1)
        with patch.object(runner.subprocess, "check_output", return_value="commit\n") as git, \
                patch.object(runner.account.base, "sources", return_value={"source.py": "digest"}):
            self.assertEqual(runner.source_identity("check"), ("commit", {"source.py": "digest"}))
        self.assertEqual(git.call_count, 1)

    def test_prelaunch_snapshot_and_guide_hashes_are_request_bound(self):
        job = dict(producer_git="commit", sources={"source.py": "digest"}, output="/unused",
            config=dict(guide="/unused/guide", guide_sha256="dense", guide_files={"dense": "digest"}, guide_producer_git="old"))
        snapshot = runner.snapshot(job)
        binding = {k: v for k, v in job["config"].items()}
        with patch.object(runner.account.base, "sources", return_value=job["sources"]), \
                patch.object(Path, "read_text", return_value=json.dumps(snapshot)), \
                patch.object(runner, "guide_binding", return_value=binding) as guide:
            runner.verify_inputs(job)
            guide.return_value = binding | {"guide_sha256": "changed"}
            with self.assertRaisesRegex(ValueError, "guide files"):
                runner.verify_inputs(job)
        with patch.object(runner.account.base, "sources", return_value={}), self.assertRaisesRegex(ValueError, "source inventory"):
            runner.verify_inputs(job)
        with patch.object(runner.account.base, "sources", return_value=job["sources"]), \
                patch.object(Path, "read_text", return_value="{}"), self.assertRaisesRegex(ValueError, "source snapshot"):
            runner.verify_inputs(job)

    def test_dispatch_freezes_exact_sources_and_guide_before_mock_launch(self):
        supervisor = Mock()
        events = []
        sources = {"scripts/run_macro2_followup.py": "digest"}
        binding = dict(guide=str(runner.OLD_GUIDE), guide_files=runner.OLD_GUIDE_HASHES,
            guide_sha256=runner.OLD_GUIDE_HASHES["dense_command_guide.npz"], guide_producer_git="old")

        def reserve(kind, config, quota, cap, **kwargs):
            return dict(id="fake", kind=kind, config=config, quota=quota, runtime_cap_s=cap,
                output="/unused/job", producer_git=kwargs["producer"], sources=kwargs["frozen_sources"])

        def execute(job, command):
            events.append("mock-launch")
            return dict(id="fake", state="succeeded", charged_runtime_s=0., output="/unused/job", details={})

        supervisor.reserve.side_effect = reserve
        supervisor.execute.side_effect = execute
        with patch.object(runner.account, "Supervisor", return_value=supervisor), \
                patch.object(runner, "source_identity", return_value=("commit", sources)), \
                patch.object(runner, "guide_binding", return_value=binding), \
                patch.object(runner, "verify_inputs", side_effect=lambda job: events.append("verify")), \
                patch.object(runner.account.base, "write", side_effect=lambda *args: events.append("snapshot")) as write, \
                redirect_stdout(io.StringIO()):
            code = runner.main(["--kind", "native", "--mode", "route", "--pool", "evaluation", "--guide", str(runner.OLD_GUIDE),
                "--cartesian-feedback", "--refine-hand", "--refine-tail"])
        self.assertEqual(code, 0)
        self.assertEqual(events, ["snapshot", "verify", "mock-launch"])
        self.assertEqual(supervisor.reserve.call_args.kwargs,
            dict(pool="evaluation", envs=1, frozen_sources=sources, producer="commit"))
        self.assertEqual(supervisor.reserve.call_args.args[2]["evaluation"], 1)
        self.assertIs(supervisor.reserve.call_args.args[1]["refine_tail"], True)
        self.assertIs(supervisor.reserve.call_args.args[1]["refine_hand"], True)
        self.assertEqual(write.call_args.args[1], dict(producer_git="commit", sources=sources, guide_files=runner.OLD_GUIDE_HASHES))
        self.assertEqual(supervisor.execute.call_args.args[1][0], str(runner.RUNTIME))

    def test_historical_guide_full_bundle_is_exact_and_read_only(self):
        binding = runner.guide_binding(runner.OLD_GUIDE)
        self.assertEqual(binding["guide_files"], runner.OLD_GUIDE_HASHES)
        for directory in (runner.OLD_GUIDE.parent / "other", runner.ROOT / "outputs/foreign"):
            with self.assertRaisesRegex(ValueError, "exact read-only"):
                runner.guide_binding(directory)
        with patch.object(runner.account.base, "sha", return_value="changed"), self.assertRaisesRegex(ValueError, "historical guide bytes"):
            runner.guide_binding(runner.OLD_GUIDE)

    def test_historical_baseline_keeps_honest_absent_applied_query_coverage(self):
        # Read-only existing values, not a reproduction or new qualification.
        result = json.loads((runner.OLD_GUIDE / "result.json").read_text())
        self.assertEqual(runner.physical_problems(result, self.config("--kind", "baseline"), baseline=True), [])

    def test_native_loop_records_all_hinge_requests_and_real_partial_move_epochs(self):
        import numpy as np
        from boulder_v1 import motor_env, motor_teacher
        from scripts import evaluation_support, functional_climbing_support, ppo_pilot_support
        from scripts import validate_climbing_skills
        config = self.config("--kind", "teacher", "--mode", "route", "--guide", "unused",
            "--profile", "known_longer_regression", "--event-guidance", "--seed", "303", "--decisions", "2",
            "--cartesian-feedback", "--refine-hand", "--refine-tail")
        config.update(guide="unused", guide_files={}, guide_sha256="digest")
        budget = SimpleNamespace(actual=dict.fromkeys(runner.account.COUNTERS, 0))

        def charge(name):
            budget.actual[name] += 1

        budget.charge = charge
        obs = lambda: dict(joint_position=np.arange(25, dtype=np.float32), previous_action=np.zeros(26, dtype=np.float32))

        class FakeEnv:
            def __init__(self):
                self.data = SimpleNamespace(time=0.)
                self.model = SimpleNamespace(nq=32, nv=31)
                self.spec = SimpleNamespace(policy_period_s=.02)
                self._move_index, self._task_moves = 0, 4
                self.observation_space = SimpleNamespace(contains=lambda o: True)
                self.events, self.reset_seeds = [], []
                self.profile = runner.scaled_profile(ClimberProfile("baseline"), config["profile"], config["profile_scales"])

            @property
            def goal(self):
                limb, target = runner.GOALS[min(self._move_index, 3)]
                return SimpleNamespace(value=limb), target

            def reset(self, *, seed):
                self.reset_seeds.append(seed)
                budget.charge("episodes")
                self.data.time = 2.
                return obs(), {}

            def step(self, action):
                budget.charge("policy_decisions")
                self.data.time += .002  # Synthetic clock only; never calls native physics.
                self._move_index += 1
                return obs(), .25, False, False, dict(observation_valid=True, reward_measurement_valid=True,
                    elapsed_s=.002, issued_q_ref=tuple(range(32)), issued_qd_ref=tuple(range(31)),
                    requested_action=tuple(action), physical_success=False)

        class Recorder:
            def __init__(self):
                self.index, self.step_calls, self.boundaries = -1, 0, []

            def capture(self):
                pass

            def tap(self, original):
                return original

            def boundary(self, index, **metadata):
                self.index = index
                self.boundaries.append((index, metadata))

            def physical_summary(self):
                return {}

        env, recorder = FakeEnv(), Recorder()
        action = np.linspace(-1., 1., 26, dtype=np.float32)
        guide = SimpleNamespace(action=lambda env: action.copy(), _source_offset=np.ones(25),
            time=lambda env, future: env.data.time + future, sample=lambda values, time: np.arange(25) + time,
            positions=np.zeros((2, 25)), feedforward=lambda *args: {}, scope="NONPHYSICAL mock guide")
        meter = SimpleNamespace(observe=lambda *args, **kwargs: nullcontext(), summary=lambda: {})
        audit = SimpleNamespace(_native_steps=0, _updates=0)
        with patch.object(motor_env, "MotorEnv", return_value=env) as constructor, \
                patch.object(motor_teacher, "CommandGuide", return_value=guide) as guide_constructor, \
                patch.object(functional_climbing_support, "SparseRecorder", return_value=recorder), \
                patch.object(validate_climbing_skills, "_AuditSession", return_value=audit), \
                patch.object(evaluation_support, "QualityMeter", return_value=meter), \
                patch.object(ppo_pilot_support.PilotEnv, "_audit_native", return_value=nullcontext()), \
                patch.object(ppo_pilot_support.PilotEnv, "_measure", return_value=dict(pelvis_world_m=[0., 0., 0.])), \
                patch.object(runner, "save_recording"), patch.object(Path, "open", return_value=io.BytesIO()), \
                patch.object(runner, "partial_recording", return_value=lambda: None), \
                patch.object(np, "savez_compressed") as save:
            result = runner.probe(dict(kind="teacher", config=config, output="/unused"), budget)
        self.assertEqual(env.reset_seeds, [303])
        self.assertEqual(budget.actual["teacher"], 1)
        self.assertEqual(budget.actual["episodes"], 1)
        self.assertTrue(constructor.call_args.kwargs["interrupt_on_move"])
        self.assertFalse(constructor.call_args.kwargs["record_intervals"])
        self.assertAlmostEqual(constructor.call_args.kwargs["profile"].thigh_length, .42 * 1.05)
        self.assertTrue(guide_constructor.call_args.kwargs["event_guidance"])
        self.assertIs(guide_constructor.call_args.kwargs["refine_hand"], True)
        self.assertIs(guide_constructor.call_args.kwargs["refine_tail"], True)
        self.assertEqual([index for index, metadata in recorder.boundaries], [0, 1, 2])
        arrays = save.call_args.kwargs
        self.assertEqual(arrays["obs__joint_position"].shape, (2, 25))
        self.assertEqual(arrays["next__joint_position"].shape, (2, 25))
        np.testing.assert_array_equal(arrays["actions"], np.stack([action, action]))
        np.testing.assert_array_equal(arrays["issued_q_ref"], [range(32), range(32)])
        np.testing.assert_array_equal(arrays["move_id"], [0, 1])
        np.testing.assert_array_equal(arrays["next_move_id"], [1, 2])
        np.testing.assert_array_equal(arrays["elapsed_s"], [.002, .002])
        self.assertEqual(arrays["guide_anchor"].shape, (2, 25))
        self.assertFalse(result["complete"])
        self.assertFalse(result["physical_success"])
        self.assertFalse(result["climb_success"])
        self.assertNotIn("boulder_v1.motor_learning", sys.modules)

    def test_partial_sparse_trace_is_bounded_literal_and_never_a_success_receipt(self):
        import numpy as np
        from tempfile import TemporaryDirectory
        data = SimpleNamespace(qpos=np.array([.1234567890123456]), qvel=np.array([.2]),
            ctrl=np.array([.3]), eq_active=np.array([True]))
        env = SimpleNamespace(data=data, fixture_inputs=dict(mjcf_xml="<mujoco/>"))
        rows = []
        recorder = SimpleNamespace(rows=rows, capture=lambda: rows.append(dict(time_s=.02 * len(rows),
            move_index=0, **{k: getattr(data, k).copy() for k in ("qpos", "qvel", "ctrl", "eq_active")})))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            flush = runner.partial_recording(env, recorder, directory, max_rows=2)
            recorder.capture()
            data.qpos[0] = -.1234567890123456
            recorder.capture()
            flush()
            array = np.load(directory / "partial_trajectory.npy", allow_pickle=False)
            np.testing.assert_array_equal(array[:, 0], [1., 2.])
            np.testing.assert_array_equal(array[:, 3], [.1234567890123456, -.1234567890123456])
            metadata = json.loads((directory / "partial_record.json").read_text())
            self.assertFalse(metadata["complete"])
            self.assertFalse(metadata["physical_success"])
            self.assertFalse(metadata["full_dynamics_checkpoint"])
            with self.assertRaisesRegex(RuntimeError, "cap exhausted"):
                recorder.capture()

    def run_mock_worker(self, *, kind="check", result=None, error=None, drift=False, malformed=False, finish_error=False, profiling=False):
        config = self.config("--kind", kind)
        config["profile_cpu"] = profiling
        quota, cap, envs = runner.resources(kind, config)
        job = dict(kind=kind, config=config, quota=quota, runtime_cap_s=cap, envs=envs,
            output="/unused/job", sources={}, producer_git="commit")
        if malformed:
            job["quota"] = quota | {"native_intervals": quota["native_intervals"] + 1}
        events, written = [], []

        class Budget:
            def __init__(self, job, supervisor):
                events.append("limits-installed")
                self.actual = dict.fromkeys(runner.account.COUNTERS, 0)

            @contextmanager
            def native_guard(self):
                events.append("native-guard")
                yield
                events.append("guard-exit")

            def finish(self):
                events.append("finish")
                runner.account.valid_counts(self.actual, job["quota"])
                if finish_error:
                    raise RuntimeError("test finalization error")

        def work(*args):
            events.append("operation")
            if error:
                raise error
            return deepcopy(result if result is not None else dict(complete=True))

        def write(path, payload):
            events.append("receipt")
            written.append((Path(path).name, payload))

        with patch.object(Path, "read_text", return_value=json.dumps(job)), \
                patch.object(Path, "open", return_value=io.BytesIO()), \
                patch.object(runner.account, "Supervisor", side_effect=lambda: events.append("supervisor")), \
                patch.object(runner.account, "WorkerBudget", Budget), patch.object(runner, "runtime_smoke", side_effect=work), \
                patch.object(runner, "probe", side_effect=work), patch.object(runner.account.base, "write", side_effect=write), \
                patch.object(runner, "verify_inputs", side_effect=[None, ValueError("source drift")] if drift else None):
            code = runner.worker(Path("/unused/request.json"))
        return code, events, written

    def test_worker_installs_limits_before_work_and_finishes_before_final_receipt(self):
        code, events, written = self.run_mock_worker()
        self.assertEqual(code, 0)
        self.assertEqual(events, ["supervisor", "limits-installed", "operation", "finish", "receipt"])
        self.assertEqual(written[0][0], "result.json")
        self.assertIn("worker_elapsed_wall_s", written[0][1])
        self.assertFalse(written[0][1]["heldout_claim"])

    def test_worker_does_not_accept_fake_complete_or_missing_physics(self):
        code, events, written = self.run_mock_worker(kind="native", result=dict(complete=True, physical_success=True))
        self.assertEqual(code, 1)
        self.assertFalse(written[0][1]["complete"])
        self.assertFalse(written[0][1]["physical_success"])
        self.assertIn("actual counters differ from observed execution", written[0][1]["problems"])
        self.assertLess(events.index("guard-exit"), events.index("finish"))
        config, evidence = self.evidence()
        code, events, written = self.run_mock_worker(kind="native", result=evidence)
        self.assertEqual(code, 1)
        self.assertEqual(written[0][1]["problems"], ["actual counters differ from observed execution"])

    def test_handled_failures_and_source_drift_finalize_without_retry(self):
        for kwargs in (dict(error=RuntimeError("explicit negative")), dict(drift=True), dict(malformed=True),
                dict(finish_error=True), dict(result=dict(complete=True, bad=float("nan")))):
            with self.subTest(kwargs=kwargs):
                code, events, written = self.run_mock_worker(**kwargs)
                self.assertEqual(code, 1)
                self.assertEqual(events[-2:], ["finish", "receipt"])
                self.assertEqual(events.count("finish"), 1)
                self.assertLessEqual(events.count("operation"), 1)
                self.assertEqual(written[0][0], "failure.json")
                self.assertFalse(written[0][1]["physical_success"])

    def test_cpu_profile_wraps_the_actual_operation_even_when_it_raises(self):
        code, events, written = self.run_mock_worker(kind="native", error=RuntimeError("operation failed"), profiling=True)
        self.assertEqual(code, 1)
        self.assertEqual([name for name, payload in written], ["profile.json", "failure.json"])
        profile = written[0][1]
        self.assertGreaterEqual(profile["operation_wall_s"], 0.)
        self.assertGreaterEqual(profile["operation_process_cpu_s"], 0.)
        self.assertIn("work", [row["function"] for row in profile["top_cumulative"]])
        self.assertEqual(events[-2:], ["finish", "receipt"])

    def test_baseline_delegates_unchanged_job_and_new_budget(self):
        from scripts import run_macro2_resume
        job, budget = {"output": "/unused"}, object()
        with patch.object(run_macro2_resume, "reproduce", return_value={"marker": "unchanged"}) as frozen:
            result = runner.reproduce(job, budget)
        self.assertEqual(result, {"marker": "unchanged"})
        frozen.assert_called_once_with(job, budget)


if __name__ == "__main__":
    unittest.main()
