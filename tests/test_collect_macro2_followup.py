"""Guarded pure/mocked PPO pilot contracts, NOT native or actor numerical tests."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if ("mj_step" not in getattr(sys.modules.get("mujoco"), "_nonphysical_entries", {})
        or not any(type(f).__name__ == "ImportFence" for f in sys.meta_path)):
    raise RuntimeError("Install native/actor/IO/child guards BEFORE test/application imports")

import numpy as np
from boulder_v1 import motor_followup_learning as learning
from scripts import collect_macro2_followup as collector
from tests import test_train_macro2_followup as training_fixtures


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = training_fixtures.TrainingDriverTests()
        self.fixtures.setUp()
        self.addCleanup(self.fixtures.doCleanups)
        self.root = self.fixtures.fixtures.root
        self.guide = dict(guide="/unused/pinned-guide", guide_sha256="a" * 64, guide_producer_git="b" * 40,
            guide_files={n: "a" * 64 for n in ("dense_command_guide.npz", "legacy_command_guide.npz", "model.xml",
                                               "request.json", "result.json", "supervisor.json")})
        self.shared = dict(tempo=1., support_feedback=True, landing_load=True, event_guidance=False)

    def episode(self, **kwargs):
        alter = kwargs.pop("alter", None)
        def pinned(q, r, a):
            q["config"].update(self.guide, **self.shared)
            if alter:
                alter(q, r, a)
        return self.fixtures.episode(alter=pinned, **kwargs)

    def config(self, *, episodes=2, gate=None, entries=None, seed=101):
        entries = entries or [self.episode()]
        gate = gate or entries[0]
        args = collector.parser().parse_args(["--dataset", *[e[0] for e in entries], "--gate", gate[0],
            "--seed", str(seed), "--episodes", str(episodes)])
        from scripts import run_macro2_followup as native
        with patch.object(native, "guide_binding", return_value=self.guide):
            return collector.configuration(args)

    def job(self, config=None):
        config = config or self.config()
        self.fixtures.fixtures.serial += 1
        directory = self.root / f"ppo-job-{self.fixtures.fixtures.serial}"
        directory.mkdir()
        quota, cap, envs = collector.resources(config)
        return dict(id=directory.name, kind="training", pool="training", config=config, output=str(directory),
            quota=quota, runtime_cap_s=cap, envs=envs, file_limit_bytes=32 * 1024 ** 2,
            producer_git="f" * 40, sources={"owned.py": "a" * 64}, proposal_sha256=collector.account.PROPOSAL_SHA256)

    def test_cli_base_only_caps_and_exact_training_resources(self):
        args = collector.parser().parse_args(["--dataset", "unused", "--gate", "unused", "--seed", "101"])
        self.assertEqual((args.episodes, args.runtime_cap_s), (4, 7200))
        config = self.config()
        for n in range(1, 7):
            quota, cap, envs = collector.resources(dict(config, episodes=n))
            self.assertEqual((quota["episodes"], quota["native_intervals"], quota["policy_decisions"], quota["optimizer_updates"]),
                             (n, n * 31000, n * 3004, n * 200))
            self.assertEqual((quota["evaluation"], quota["teacher"], envs, cap), (0, 0, 1, 7200))
        for change in (dict(episodes=7), dict(episodes=0), dict(episodes=True), dict(dt=.001), dict(profile="known_longer_regression"),
                       dict(world="test_side"), dict(pool="evaluation"), dict(algorithm="bc"), dict(runtime_cap_s=10800)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                collector.resources(dict(config, **change))
        for extra in (["--dt", ".001"], ["--profile", "train_compact"], ["--episodes", "7"], ["--gpu"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                collector.parser().parse_args(["--dataset", "unused", "--gate", "unused", "--seed", "101", *extra])

    def test_preflight_cases_seeds_full_manifest_and_v3_without_actor(self):
        config = self.config(episodes=4, seed=202)
        self.assertEqual([c["seed"] for c in config["collection_cases"]], [202, 203, 204, 205])
        self.assertTrue(all(c["profile"] == "train_baseline" and c["world"] == "train_nominal" for c in config["collection_cases"]))
        self.assertIsNone(config["initial_policy_proof"])
        self.assertEqual(config["decoder"]["version"], "motor_followup_offset_v3")
        self.assertFalse(config["heldout_claim"])
        self.assertEqual(config["input_manifest_sha256"], collector.training.manifest_sha(collector.training.input_manifest(config)))
        gate = self.episode(name="known_longer_regression", scales={k: 1.05 for k in
            ("upper_arm_length", "forearm_length", "thigh_length", "shin_length")})
        with self.assertRaisesRegex(ValueError, "BASE"):
            self.config(gate=gate)
        self.assertNotIn("torch", sys.modules)

    def test_guide_provenance_is_exact_and_teacher_jacobian_settings_not_copied(self):
        config = self.config()
        self.assertNotIn("cartesian_feedback", config["shared_guide"])
        bad = self.episode(alter=lambda q, r, a: q["config"].update(tempo=1.1))
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.config(entries=[self.episode(), bad])

    def test_initial_bc_binding_rejects_v2_and_mismatched_frozen_normalization(self):
        from scripts import evaluate_macro2_followup as evaluation
        config = self.config()
        proof = dict(policy=str(self.root / "bc" / "policy.pt"), policy_sha256="c" * 64,
            decoder=dict(learning.DECODER, version="motor_followup_offset_v2"), guide_binding=self.guide, shared_guide=self.shared)
        with patch.object(evaluation, "policy_binding", return_value=proof), self.assertRaisesRegex(ValueError, "decoder"):
            collector.policy_binding(Path(proof["policy"]), config)
        proof["decoder"] = learning.DECODER.copy()
        path = Path(proof["policy"]).parent
        path.mkdir()
        norm = learning.Normalizer.fit(learning.load_dataset(config)["x"]).metadata()
        (path / "result.json").write_text(json.dumps(dict(metadata=dict(normalization=norm))))
        with patch.object(evaluation, "policy_binding", return_value=proof):
            self.assertEqual(collector.policy_binding(Path(proof["policy"]), config), proof)
        norm["mean"][0] += 1.
        (path / "result.json").write_text(json.dumps(dict(metadata=dict(normalization=norm))))
        with patch.object(evaluation, "policy_binding", return_value=proof), self.assertRaisesRegex(ValueError, "normalization"):
            collector.policy_binding(Path(proof["policy"]), config)
        self.assertNotIn("torch", sys.modules)

    def bc_job(self):
        from scripts import evaluate_macro2_followup as evaluation
        from tests.test_evaluate_macro2_followup import EvaluationDriverTests
        fixture = EvaluationDriverTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.fixture.root = self.root
        fixture.fixture.serial = self.fixtures.fixtures.serial
        self.enterContext(patch.object(collector.account, "RUNS", self.root))
        policy = fixture.policy()
        self.fixtures.fixtures.serial = fixture.fixture.serial
        source = json.loads((policy.parent / "request.json").read_text())["config"]
        args = SimpleNamespace(dataset=[Path(p) for p in source["dataset"]],
            gate=Path(source["whole_route_gate"]["directory"]), initial_policy=policy,
            seed=202, episodes=4, runtime_cap_s=7200)
        with patch.object(evaluation, "archived_sources", wraps=evaluation.archived_sources) as archived:
            config = collector.configuration(args)
        archived.assert_called_once_with("b" * 40, {"producer.py": "c" * 64})
        job = self.job(config)
        for name, payload in (("source_snapshot.json", collector.training.snapshot(job)),
                ("input_manifest.json", collector.training.input_manifest(config))):
            collector.account.base.write(Path(job["output"]) / name, payload)
        return job

    def test_worker_revalidates_initial_bc_without_git_helpers_before_and_after_collection(self):
        from scripts import evaluate_macro2_followup as evaluation
        job, calls = self.bc_job(), []
        validate = collector.verify_inputs
        def verify(actual_job, **kwargs):
            calls.append(kwargs)
            validate(actual_job, **kwargs)
        with patch.object(collector.account.base, "sources", return_value=job["sources"]), \
                patch.object(evaluation, "archived_sources", side_effect=AssertionError("Worker must not rearchive Git")) as archived, \
                patch.object(collector.training, "source_identity", side_effect=AssertionError("Parent-only Git identity")), \
                patch("subprocess.Popen", side_effect=AssertionError("No worker validation helper")) as child:
            code, events, receipts = self.mock_worker(job=job, verify=verify)
        self.assertEqual(code, 0, receipts)
        self.assertEqual(calls, [dict(archived_git=False), dict(archived_git=False)])
        self.assertEqual(events[-2:], ["finish", "receipt"])
        archived.assert_not_called()
        child.assert_not_called()
        self.assertNotIn("torch", sys.modules)

    def test_local_worker_proof_still_rejects_source_manifest_checkpoint_and_metadata_drift(self):
        from scripts import evaluate_macro2_followup as evaluation
        for field in ("sources", "source_snapshot", "input_manifest", "checkpoint_hash", "metadata", "guide"):
            with self.subTest(field=field):
                job, calls = self.bc_job(), []
                validate = collector.verify_inputs
                sources = deepcopy(job["sources"])
                proof = job["config"]["initial_policy_proof"]
                original_sha = collector.account.base.sha
                def sha(path):
                    if field == "checkpoint_hash" and len(calls) == 2 and str(path) == proof["policy"]:
                        return "f" * 64
                    return original_sha(path)
                def verify(actual_job, **kwargs):
                    calls.append(kwargs)
                    if len(calls) == 2:
                        if field == "sources":
                            sources["owned.py"] = "b" * 64
                        elif field in ("source_snapshot", "input_manifest"):
                            (Path(job["output"]) / (field + ".json")).write_text("{}")
                        elif field == "metadata":
                            path = Path(proof["policy"]).parent / "result.json"
                            result = json.loads(path.read_text())
                            result["metadata"]["normalization"]["mean"][0] += 1.
                            path.write_text(json.dumps(result))
                        elif field == "guide":
                            evaluation.native.guide_binding.return_value = dict(proof["guide_binding"], guide_sha256="f" * 64)
                    validate(actual_job, **kwargs)
                with patch.object(collector.account.base, "sources", return_value=sources), \
                        patch.object(collector.account.base, "sha", side_effect=sha), \
                        patch.object(evaluation, "archived_sources", side_effect=AssertionError("No worker Git archive")) as archived:
                    code, events, receipts = self.mock_worker(job=job, verify=verify)
                self.assertEqual(code, 1)
                self.assertEqual(calls, [dict(archived_git=False), dict(archived_git=False)])
                self.assertIn("mock-collection", events)
                self.assertEqual(receipts[0][0], "failure.json")
                self.assertEqual(events[-2:], ["finish", "receipt"])
                archived.assert_not_called()
        self.assertNotIn("torch", sys.modules)

    def test_bad_preflight_and_status_never_admit(self):
        bad = self.episode(alter=lambda q, r, a: q["config"].pop("world_config"))
        with patch.object(collector.account, "Supervisor") as supervisor, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            collector.main(["--dataset", bad[0], "--gate", bad[0], "--seed", "101"])
        supervisor.assert_not_called()
        sup = Mock()
        sup.status.return_value = dict(jobs=[])
        with patch.object(collector.account, "Supervisor", return_value=sup), redirect_stdout(io.StringIO()):
            self.assertEqual(collector.main(["--status"]), 0)
        sup.reserve.assert_not_called()
        sup.execute.assert_not_called()

    def harness(self, job, *, steps=1, operational_at=None, source_error=False, construction_error=False, inactive=False, success=False, invalid_terminal=False):
        """Synthetic clocks/counters only. No engine, Torch, actor or optimizer."""
        budget = SimpleNamespace(job=job, actual=dict.fromkeys(collector.account.COUNTERS, 0))
        def charge(name, amount=1):
            budget.actual[name] += amount
        budget.charge = charge
        data = learning.load_dataset(job["config"])
        policy = SimpleNamespace(action_abi=data["action_abi"], request=Mock(return_value=(np.zeros(25), np.zeros(25), 0., .1)))
        learner = object.__new__(learning.PPOContinuation)
        learner.policy, learner.budget, learner.buffer, learner.history = policy, budget, [], []
        learner.collection_cases = job["config"]["collection_cases"]
        learner.episode, learner.last_next, learner.last_time, learner.closed, learner.aborted = None, None, None, False, False
        learner.optimizer_calls_completed = 0
        def flush():
            if learner.buffer:
                learner.history.append(dict(transitions=len(learner.buffer),
                    actor_active_rows=sum(r["actor_active"] for r in learner.buffer),
                    outcome_only_rows=sum(r["outcome_only"] for r in learner.buffer), nonterminal_boundary=not learner.closed))
                learner.buffer.clear()
        learner.flush = Mock(side_effect=flush)
        components = []
        def make_episode(config, actual_budget):
            self.assertIs(actual_budget, budget)
            if construction_error:
                raise ValueError("Synthetic case construction failure before episode start")
            native = SimpleNamespace(time=0., qpos=np.r_[np.zeros(3), 1., np.zeros(28)], qvel=np.zeros(31),
                                     ctrl=np.zeros(25), eq_active=np.zeros(8))
            xml = "<mujoco/>"
            env = SimpleNamespace(data=native, fixture_inputs=dict(mjcf_xml=xml, model_xml_sha256=hashlib.sha256(xml.encode()).hexdigest()),
                spec=SimpleNamespace(frame_skip=10, timestep_s=.002, policy_period_s=.02), _names=data["action_abi"]["joint_names"],
                _qi=np.arange(7, 32), _vi=np.arange(6, 31), _move_index=0, _task_moves=4,
                reference=SimpleNamespace(qpos=native.qpos.copy()), events=[], goal=(SimpleNamespace(is_hand=False), "target"), _released=False)
            guide = SimpleNamespace(_source_offset=None, _owner=None, _source_reference=None, positions=np.zeros((2, 25)), releases=[None] * 4,
                time=lambda env, future=0.: float(env.data.time) + future, sample=lambda values, time: values[0],
                action=lambda *a: self.fail("Teacher action must not run"), correct_world_targets=lambda *a: self.fail("Teacher Jacobian must not run"))
            recorder = SimpleNamespace(rows=[], index=-1, step_calls=0, boundaries=[])
            def capture():
                recorder.rows.append(dict(time_s=native.time, move_index=recorder.index,
                    **{k: getattr(native, k).copy() for k in ("qpos", "qvel", "ctrl", "eq_active")}))
            recorder.capture = capture
            def boundary(index):
                recorder.index = index
                recorder.capture()
            recorder.boundary = boundary
            recorder.physical_summary = lambda: dict(available=True, scope="SYNTHETIC nonphysical fixture")
            audit = SimpleNamespace(_native_steps=0, _updates=0)
            state = dict(count=0, previous=np.zeros(26))
            def obs():
                result = self.fixtures.fixtures.obs()
                result["previous_action"] = state["previous"].copy()
                result["clocks"][0] = native.time
                if inactive:
                    result["contact_state"][:] = 0.
                    result["contact_timers"][:] = 0.
                return result
            def advance(ticks):
                charge("native_intervals", ticks)
                audit._native_steps += ticks
                audit._updates += ticks
                recorder.step_calls += ticks
                native.time += ticks * .002
                recorder.capture()
            def reset(*, seed):
                charge("episodes")
                advance(10)
                if source_error:
                    raise RuntimeError("Synthetic source admission failure")
                return obs(), dict(observation_valid=True, fatigue_accounting_valid=True)
            env.reset = Mock(side_effect=reset)
            def step(action):
                state["count"] += 1
                charge("policy_decisions")
                advance(1)
                if operational_at == state["count"]:
                    raise RuntimeError("Synthetic operational/resource abort")
                state["previous"] = action.copy()
                terminal = state["count"] >= steps
                if terminal and success:
                    env._move_index = 4
                reward = 5. if terminal and success else -5. if terminal else -.1
                info = dict(observation_valid=not (terminal and invalid_terminal), fatigue_accounting_valid=True,
                    elapsed_s=.002, reward_measurement_valid=not terminal or success, cost_measurement_valid=not terminal or success,
                    physical_success=terminal and success, physical_failure=terminal and not success, climb_success=terminal and success,
                    bootstrap=not terminal, reward_terms={"outcome" if terminal else "time": reward},
                    measured_costs={"work_absolute_J": .17}, requested_action=action.tolist(), issued_q_ref=native.qpos.tolist(),
                    issued_qd_ref=native.qvel.tolist(), native_time_s=native.time, completed_moves=env._move_index)
                return obs(), reward, terminal, False, info
            env.step = Mock(side_effect=step)
            component = SimpleNamespace(env=env, guide=guide, recorder=recorder, audit=audit,
                meter=SimpleNamespace(observe=lambda *a, **kw: nullcontext(), summary=lambda: dict(available=True, scope="SYNTHETIC")),
                native_context=nullcontext, measure=lambda: dict(pelvis_world_m=[0., 0., .1 if success and state["count"] else 0.]),
                value=lambda value: json.loads(json.dumps(value, default=lambda a: a.tolist())), validate_success=Mock(return_value=[]))
            components.append(component)
            return component
        return budget, policy, learner, components, make_episode

    def run_mock_collection(self, job, **kwargs):
        budget, policy, learner, components, factory = self.harness(job, **kwargs)
        patches = [patch.object(learning, "_approved_job"), patch.object(collector, "initialize_policy", return_value=(policy, np.zeros((1, 1)), np.zeros((1, 25)))),
            patch.object(learning, "PPOContinuation", return_value=learner), patch.object(collector, "make_episode", side_effect=factory),
            patch.object(collector, "finish_policy", return_value=dict(checkpoint=str(Path(job["output"]) / "policy.pt"), policy_sha256="c" * 64,
                checkpoint_output_change_rms=0., metadata=dict(synthetic=True)))]
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            try:
                result = collector.run_collection(job, budget)
            except Exception as exc:
                result = exc
        return result, budget, learner, components

    def test_four_scheduled_physical_failures_continue_not_qualification_or_fake_costs(self):
        job = self.job(self.config(episodes=4))
        result, budget, learner, components = self.run_mock_collection(job, inactive=True)
        self.assertIsInstance(result, dict)
        self.assertTrue(result["complete"])
        self.assertFalse(result["native_qualified"])
        self.assertFalse(result["physical_success"])
        self.assertEqual((budget.actual["episodes"], result["training_episode_successes"], len(components)), (4, 0, 4))
        self.assertEqual([c.env.reset.call_args.kwargs["seed"] for c in components], [101, 102, 103, 104])
        self.assertEqual([h["outcome_only_rows"] for h in learner.history], [1] * 4)
        self.assertTrue(all(h["actor_active_rows"] == 0 for h in learner.history))
        with np.load(Path(job["output"]) / "episode-000-replay.npz", allow_pickle=False) as replay:
            self.assertFalse(replay["cost_measurement_valid"][0])
            self.assertIn("unmeasured costs not zero/measured", replay["reward_scope"][0])
            self.assertEqual(json.loads(replay["measured_costs__json"][0]), {"work_absolute_J": .17})
            self.assertEqual(replay["authority"][0], 0.)
            self.assertTrue(replay["retained"][0])
        files = list(Path(job["output"]).iterdir())
        self.assertLessEqual(len(files) + 6, 29)  # request/snapshots/log/supervisor/final receipt headroom.
        self.assertTrue(all(p.stat().st_size < 32 * 1024 ** 2 for p in files))

    def test_nonterminal_buffer_boundary_flushes_and_preserves_terminal_tail(self):
        job = self.job(self.config(episodes=1))
        result, budget, learner, components = self.run_mock_collection(job, steps=129)
        self.assertIsInstance(result, dict)
        self.assertEqual([h["transitions"] for h in learner.history], [128, 1])
        self.assertEqual([h["nonterminal_boundary"] for h in learner.history], [True, False])
        self.assertEqual(components[0].env.reset.call_count, 1)

    def test_operational_abort_is_sticky_no_next_reset_no_made_up_terminal(self):
        job = self.job(self.config(episodes=4))
        result, budget, learner, components = self.run_mock_collection(job, steps=10, operational_at=3)
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(len(components), 1)
        self.assertEqual(budget.actual["episodes"], 1)
        self.assertTrue(learner.aborted)
        self.assertEqual(learner.buffer, [])
        self.assertEqual(learner.history, [])
        with np.load(Path(job["output"]) / "episode-000-replay.npz", allow_pickle=False) as replay:
            self.assertEqual(len(replay["reward"]), 2)
            self.assertFalse(replay["terminated"].any())
        history = json.loads((Path(job["output"]) / "numerical_history.json").read_text())
        self.assertTrue(history["operational_abort"])
        self.assertEqual(history["unstarted_scheduled_episodes"], 3)

    def test_source_failure_aborts_whole_scheduled_batch(self):
        job = self.job(self.config(episodes=4))
        result, budget, learner, components = self.run_mock_collection(job, source_error=True)
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual((len(components), budget.actual["episodes"]), (1, 1))
        summary = json.loads((Path(job["output"]) / "episode-000-summary.json").read_text())
        self.assertFalse(summary["source_admitted"])
        self.assertEqual(summary["transitions"], 0)
        self.assertFalse(summary["complete"])

    def test_constructor_failure_retains_all_unstarted_reservations_in_denominator(self):
        job = self.job(self.config(episodes=4))
        result, budget, learner, components = self.run_mock_collection(job, construction_error=True)
        self.assertIsInstance(result, ValueError)
        self.assertEqual(budget.actual["episodes"], 0)
        history = json.loads((Path(job["output"]) / "numerical_history.json").read_text())
        self.assertEqual(history["unstarted_scheduled_episodes"], 4)
        self.assertEqual(history["completed_episodes"], 0)
        self.assertTrue(history["operational_abort"])

    def test_unavailable_terminal_observation_aborts_not_admitted_as_payoff_only(self):
        job = self.job(self.config(episodes=2))
        result, budget, learner, components = self.run_mock_collection(job, invalid_terminal=True)
        self.assertIsInstance(result, ValueError)
        self.assertEqual(len(components), 1)
        with np.load(Path(job["output"]) / "episode-000-replay.npz", allow_pickle=False) as replay:
            self.assertFalse(replay["retained"][0])
            self.assertEqual(replay["reward"][0], -5.)

    def test_training_episode_success_is_not_global_frozen_policy_qualification(self):
        job = self.job(self.config(episodes=1))
        result, budget, learner, components = self.run_mock_collection(job, success=True)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["training_episode_successes"], 1)
        self.assertFalse(result["physical_success"])
        self.assertFalse(result["native_qualified"])
        components[0].validate_success.assert_called_once()

    def test_trace_is_append_only_committed_and_envelope_bounded(self):
        job = self.job(self.config(episodes=1))
        budget, policy, learner, components, factory = self.harness(job)
        component = factory(job["config"], budget)
        trace = collector.LiteralTrace(component.env, job["output"], 1, job["file_limit_bytes"])
        trace.bind(component.env, component.recorder, 0)
        component.recorder.capture()
        component.recorder.capture()
        trace.flush()
        self.assertEqual(trace.count, 2)
        np.testing.assert_array_equal(trace.frames[:2, 0], [1., 2.])
        self.assertEqual(trace.frames[0, 2], trace.frames[1, 2])
        with self.assertRaises(FileExistsError):
            collector.LiteralTrace(component.env, job["output"], 1, job["file_limit_bytes"])

    def test_main_pins_inputs_and_reserves_real_training_kind_without_alias(self):
        config, sup, events = self.config(episodes=4), Mock(), []
        def reserve(kind, pinned, quota, cap, **kwargs):
            events.append("reserve")
            return dict(id="mock", kind=kind, pool="training", config=pinned, quota=quota, runtime_cap_s=cap,
                envs=1, output="/unused/mock", sources=kwargs["frozen_sources"], producer_git=kwargs["producer"])
        sup.reserve.side_effect = reserve
        sup.execute.side_effect = lambda *a: events.append("execute") or dict(id="mock", state="succeeded", output="/unused/mock", charged_runtime_s=0., details={})
        with patch.object(collector, "configuration", side_effect=lambda a: events.append("preflight") or config), \
                patch.object(collector.training, "source_identity", return_value=("f" * 40, {"owned.py": "a" * 64})), \
                patch.object(collector.account, "Supervisor", return_value=sup), \
                patch.object(collector.account.base, "write", side_effect=lambda p, v: events.append(Path(p).name)), \
                patch.object(collector, "verify_inputs", side_effect=lambda j: events.append("verify")), redirect_stdout(io.StringIO()):
            self.assertEqual(collector.main(["--dataset", "unused", "--gate", "unused", "--seed", "101"]), 0)
        self.assertEqual(events, ["preflight", "reserve", "source_snapshot.json", "input_manifest.json", "verify", "execute"])
        self.assertEqual(sup.reserve.call_args.args[0], "training")
        quota = sup.reserve.call_args.args[2]
        self.assertEqual((quota["episodes"], quota["native_intervals"], quota["optimizer_updates"]), (4, 124000, 800))
        self.assertEqual(sup.reserve.call_args.kwargs["envs"], 1)
        self.assertEqual(sup.execute.call_args.args[0]["config"]["algorithm"], "ppo")

    def mock_worker(self, *, error=False, drift=False, finish_error=False, kind="training", job=None, verify=None):
        job = job or self.job(self.config(episodes=4))
        job["kind"] = kind
        request = Path(job["output"]) / "request.json"
        collector.account.base.write(request, job)
        events, receipts = [], []
        class Budget:
            verify_request = staticmethod(collector.account.WorkerBudget.verify_request)
            def __init__(self, actual_job, supervisor):
                events.append("limits-installed")
                self.job, self.actual = actual_job, dict.fromkeys(collector.account.COUNTERS, 0)
            def native_guard(self):
                events.append("native-guard")
                return nullcontext()
            def finish(self):
                events.append("finish")
                if finish_error:
                    raise RuntimeError("synthetic ledger finalization error")
        def collect(actual_job, budget):
            events.append("mock-collection")
            self.assertEqual(actual_job, budget.job)
            self.assertEqual(actual_job["kind"], "training")
            budget.actual.update(episodes=1 if error else 4, native_intervals=11 if error else 44,
                                 policy_decisions=1 if error else 4, optimizer_updates=2)
            if error:
                raise RuntimeError("synthetic operational error, batch aborted")
            return dict(complete=True, training=True, physical_success=False, phys_success=False, native_qualified=False,
                native_steps=44, actual_episode_starts=4, optimizer_updates=2, optimizer_calls_completed=2,
                episodes=[dict(synthetic=True, complete=True)] * 4, checkpoint=str(request.parent / "policy.pt"),
                policy_sha256=collector.account.base.sha(request.parent / "policy.pt"))
        def write(path, payload):
            events.append("receipt")
            receipts.append((Path(path).name, payload))
        with patch.object(collector.account, "Supervisor", return_value=Mock()), patch.object(collector.account, "WorkerBudget", Budget), \
                patch.object(collector, "verify_inputs", side_effect=[None, ValueError("input drift")] if drift else verify), \
                patch.object(collector, "run_collection", side_effect=collect), \
                (nullcontext() if verify else patch.object(collector.account.base, "sha", return_value="c" * 64)), \
                patch.object(collector.account.base, "write", side_effect=write):
            code = collector.worker(request)
        return code, events, receipts

    def test_worker_installs_limits_then_finishes_before_exclusive_final_receipt(self):
        code, events, receipts = self.mock_worker()
        self.assertEqual(code, 0)
        self.assertEqual(events, ["limits-installed", "native-guard", "mock-collection", "finish", "receipt"])
        self.assertEqual(receipts[0][0], "result.json")
        self.assertFalse(receipts[0][1]["native_qualified"])

    def test_worker_handled_abort_preserves_partial_actual_counts_and_denominator(self):
        code, events, receipts = self.mock_worker(error=True)
        self.assertEqual(code, 1)
        self.assertEqual(events[-2:], ["finish", "receipt"])
        result = receipts[0][1]
        self.assertEqual(receipts[0][0], "failure.json")
        self.assertEqual((result["scheduled_episodes"], result["actual_episode_starts"]), (4, 1))
        self.assertEqual(result["actual_resources"]["optimizer_updates"], 2)
        self.assertFalse(result["physical_success"])

    def test_worker_drift_finalization_failure_and_kind_alias_are_not_success(self):
        for kwargs in (dict(drift=True), dict(finish_error=True), dict(kind="ppo")):
            with self.subTest(kwargs=kwargs):
                code, events, receipts = self.mock_worker(**kwargs)
                self.assertEqual(code, 1)
                self.assertEqual(receipts[0][0], "failure.json")
                self.assertEqual(events[-2:], ["finish", "receipt"])
                if kwargs.get("kind"):
                    self.assertNotIn("mock-collection", events)
                if kwargs.get("finish_error"):
                    self.assertFalse(receipts[0][1]["actual_complete"])

    def test_no_actor_or_native_imports_at_driver_import(self):
        import ast
        tree = ast.parse(Path(collector.__file__).read_text())
        imports = [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        self.assertFalse(any("torch" in n or "mujoco" in n or "boulder_v1" in n for n in imports))
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
