"""Guarded pure contracts/mocks only. No native run, actor import or checkpoint read."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if ("mj_step" not in getattr(sys.modules.get("mujoco"), "_nonphysical_entries", {})
        or not any(type(f).__name__ == "ImportFence" for f in sys.meta_path)):
    raise RuntimeError("Install native/actor/IO/child guards before test/application imports")

import numpy as np
from scripts import evaluate_macro2_followup as driver
from tests import test_motor_followup_learning as fixtures
from tests import test_macro2_followup_runner as runner_fixtures

NATIVE_GUIDE_BINDING = driver.native.guide_binding


class EvaluationDriverTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.FollowupLearningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.enterContext(patch.object(driver.account, "RUNS", self.fixture.root))
        self.guide = dict(guide=str(driver.native.OLD_GUIDE), guide_files=driver.native.OLD_GUIDE_HASHES.copy(),
            guide_sha256=driver.native.OLD_GUIDE_HASHES["dense_command_guide.npz"], guide_producer_git="d" * 40)
        self.enterContext(patch.object(driver.native, "guide_binding", return_value=self.guide))
        self.enterContext(patch.object(driver, "git_sources", return_value={"producer.py": "c" * 64}))
        original_sha = driver.account.base.sha
        # The IO fence forbids even hashing checkpoint files in these tests.
        self.hashes = self.enterContext(patch.object(driver.account.base, "sha", side_effect=lambda path:
            "e" * 64 if Path(path).suffix == ".pt" else original_sha(path)))

    def policy(self, *, alter=None, alter_request=None, alter_receipt=None, episode_alter=None, gate_alter=None):
        def teacher(q, r, a):
            q["authorization_sha256"] = driver.account.base.sha(driver.account.AUTH)
            q["config"].update(self.guide, tempo=1., support_feedback=True, landing_load=True, event_guidance=False)
            if episode_alter:
                episode_alter(q, r, a)
        entry = self.fixture.fixture(alter=teacher)
        gate = entry
        if gate_alter:
            def other_gate(q, r, a):
                teacher(q, r, a)
                gate_alter(q, r, a)
            gate = self.fixture.fixture(alter=other_gate)
        args = driver.training.parser().parse_args(["--dataset", entry[0], "--gate", gate[0], "--updates", "3", "--seed", "101"])
        config = driver.training.configuration(args)
        self.fixture.serial += 1
        directory = self.fixture.root / ("training-" + str(self.fixture.serial))
        directory.mkdir()
        quota, cap, envs = driver.training.resources(config)
        job = {k: "synthetic" for k in fixtures.learning.REQUEST_FIELDS}
        job.update(id=directory.name, output=str(directory), kind="training", pool="training", config=config,
            quota=quota, runtime_cap_s=cap, envs=envs, producer_git="b" * 40, sources={"producer.py": "c" * 64},
            authorization_sha256=driver.account.base.sha(driver.account.AUTH), proposal_sha256=driver.account.PROPOSAL_SHA256)
        normalizer = fixtures.learning.Normalizer.fit(fixtures.learning.load_dataset(config)["x"])
        metadata = dict(training="causal_route_BC", physical_generalization_verified=False,
            optimizer_updates=3, seed=101, producer_git=job["producer_git"], sources=job["sources"],
            proposal_sha256=driver.account.PROPOSAL_SHA256, decoder=fixtures.learning.DECODER.copy(),
            split_manifest=config["split_manifest"], whole_route_gate=config["whole_route_gate"],
            dataset=[dict(directory=entry[0], files=entry[1], physical_traincase=entry[2], producer_git="b" * 40)],
            action_abi=dict(joint_names=["synthetic_joint_" + str(i) for i in range(25)], qpos_indices=list(range(7, 32)),
                qvel_indices=list(range(6, 31)), actor_size=25, native_size=26), normalization=normalizer.metadata(),
            observation_abi={k: list(s) for k, s in fixtures.learning.OBSERVATION_SHAPES.items()},
            source_prep_learning_claim=False, excluded_features=["previous_action"], partial_windows_retained_for_returns=True,
            full_authority_imitation_rows=config["preflight"]["imitation_rows"],
            source_or_ramp_rows_excluded_from_imitation=config["preflight"]["ignored_source_or_ramp_rows"],
            partial_windows_excluded_from_imitation=config["preflight"]["partial_windows"])
        result = dict(complete=True, training=True, sources_unchanged=True, native_qualified=False, physical_success=False,
            phys_success=False, native_steps=0, kind="training", algorithm="bc", producer_git=job["producer_git"],
            checkpoint=str(directory / "policy.pt"), policy_sha256="e" * 64, optimizer_updates=3,
            actual_resources=quota.copy(), input_manifest_sha256=config["input_manifest_sha256"], metadata=metadata)
        if alter:
            alter(result)
        if alter_request:
            alter_request(job)
        for name, value in (("request.json", job), ("source_snapshot.json", driver.training.snapshot(job)),
                ("input_manifest.json", driver.training.input_manifest(config)), ("result.json", result)):
            driver.account.base.write(directory / name, value)
        (directory / "policy.pt").write_bytes(b"NEVER DESERIALIZE: synthetic checkpoint placeholder")
        receipt = dict(job, state="succeeded", actual_complete=True, actual=quota.copy(), charged_counts=quota.copy(),
            details=dict(returncode=0, hard_limit=False, reason=None,
                files={"policy.pt": "e" * 64, "result.json": driver.account.base.sha(directory / "result.json")}))
        if alter_receipt:
            alter_receipt(receipt)
        driver.account.base.write(directory / "supervisor.json", receipt)
        return directory / "policy.pt"

    def config(self, path=None, *flags):
        return driver.configuration(driver.parser().parse_args(["--policy", str(path or self.policy()), *flags]))

    def ppo_policy(self, *, initial_policy=None, success=False, inactive=False, alter=None, alter_config=None,
                   alter_history=None, alter_receipt=None, updates=2):
        """Invent sealed v3 PPO evidence in scratch; NEVER a real policy/native receipt."""
        from scripts import collect_macro2_followup as collector
        bc = self.policy()
        base_job = json.loads((bc.parent / "request.json").read_text())
        source = base_job["config"]
        config = collector.configuration(SimpleNamespace(dataset=[Path(p) for p in source["dataset"]],
            gate=Path(source["whole_route_gate"]["directory"]), seed=101, episodes=2, runtime_cap_s=7200,
            initial_policy=initial_policy))
        if alter_config:
            alter_config(config)
        config["input_manifest_sha256"] = driver.training.manifest_sha(driver.training.input_manifest(config))
        self.fixture.serial += 1
        directory = self.fixture.root / ("ppo-training-" + str(self.fixture.serial))
        directory.mkdir()
        quota, cap, envs = collector.resources(config)
        job = dict(base_job, id=directory.name, output=str(directory), config=config, quota=quota, runtime_cap_s=cap, envs=envs)
        saved_bc = json.loads((bc.parent / "result.json").read_text())["metadata"]
        abi = saved_bc["action_abi"]
        summaries, histories = [], []
        for i, case in enumerate(config["collection_cases"]):
            obs = self.fixture.obs()
            if inactive:
                obs["contact_state"][:] = 0.
                obs["contact_timers"][:] = 0.
            context = dict(guide_anchor=np.zeros(25), profile_offset=np.zeros(25), grip_request=0., guide_time_s=2.02)
            action = fixtures.learning.decode_request(obs, np.zeros(25), **{k: v for k, v in context.items()
                if k != "guide_time_s"}, dt=.002, steps=10)
            after = {k: v.copy() for k, v in obs.items()}
            after["previous_action"] = action.copy()
            issued = np.r_[np.zeros(3), 1., np.zeros(3), after["reference_position"]]
            info = dict(requested_action=action.tolist(), issued_q_ref=issued.tolist(), issued_qd_ref=[0.] * 31,
                elapsed_s=.02, observation_valid=True, fatigue_accounting_valid=True, bootstrap=False,
                physical_failure=not success, physical_success=success, climb_success=success,
                reward_measurement_valid=success, cost_measurement_valid=success,
                reward_terms={"outcome": 5. if success else -5.}, measured_costs={}, error=None)
            row = dict(before=obs, after=after, action=action, request=np.zeros(25), latent=np.zeros(25),
                old_logp=.7, old_value=.1, reward=5. if success else -5., elapsed_s=.02, terminated=True,
                truncated=False, preaction_time_s=2., move_id=0, next_move_id=4 if success else 0,
                authority=fixtures.learning.phase_authority(obs), retained=True, info=info, context=context)
            row.update(fixtures.learning.transition_reward_scope(row["reward"], .02, True, False, info))
            replay = directory / f"episode-{i:03d}-replay.npz"
            collector.save_replay(replay, [row], episode=i, physical_traincase=case)
            _, summary = runner_fixtures.FollowupRunnerTests().evidence("route")
            summary.pop("physical_success")
            summary["physical_metrics"]["model"].update(joint_names=abi["joint_names"], qpos_indices=abi["qpos_indices"])
            summary["quality"]["actuator_joints"] = abi["joint_names"]
            summary.update(episode=i, physical_traincase=case, training=True, native_qualified=False,
                source_admitted=True, source_prep_learning_claim=False, native_outcome_success=success,
                transitions=1, retained_transitions=1, outcome_only_transitions=int(not success), final_info=info,
                replay_sha256=driver.account.base.sha(replay),
                actual_resources=dict.fromkeys(driver.account.COUNTERS, 0) | dict(
                    episodes=1, native_intervals=20, policy_decisions=1, optimizer_updates=updates))
            summaries.append(summary)
            histories.append(dict(transitions=1, optimizer_updates=updates, old_logp_replay_max_error=.0001,
                logp_replay_tolerance=fixtures.learning.LOGP_REPLAY_TOLERANCE, actor_active_rows=int(not inactive),
                outcome_only_rows=int(not success), maximum_sampled_kl=.03, nonterminal_boundary=False,
                training=True, physical_success=False, native_qualified=False))
        actual = {k: sum(s["actual_resources"][k] for s in summaries) for k in driver.account.COUNTERS}
        outcomes = [dict(episode=s["episode"], native_outcome_success=s["native_outcome_success"]) for s in summaries]
        metadata = dict(training="PPO_pilot_not_independent_qualification", seed=101,
            producer_git=job["producer_git"], sources=job["sources"], proposal_sha256=driver.account.PROPOSAL_SHA256,
            input_manifest_sha256=config["input_manifest_sha256"], initial_policy_proof=config["initial_policy_proof"],
            optimizer_updates=actual["optimizer_updates"], collection_cases=config["collection_cases"],
            physical_generalization_verified=False, native_qualified=False, source_prep_learning_claim=False,
            training_episode_outcomes=outcomes, action_abi=abi, normalization=saved_bc["normalization"],
            decoder=deepcopy(fixtures.learning.DECODER), observation_abi=saved_bc["observation_abi"])
        result = dict(complete=True, training=True, kind="training", algorithm="ppo", sources_unchanged=True,
            physical_success=False, phys_success=False, native_qualified=False, native_steps=actual["native_intervals"],
            optimizer_updates=actual["optimizer_updates"], optimizer_calls_completed=actual["optimizer_updates"],
            actual_resources=actual.copy(),
            scheduled_episodes=2, actual_episode_starts=2, unstarted_reserved_starts=0, episodes=summaries,
            training_episode_successes=sum(s["native_outcome_success"] for s in summaries),
            checkpoint=str(directory / "policy.pt"), policy_sha256="e" * 64, metadata=metadata,
            checkpoint_output_change_rms=.001, producer_git=job["producer_git"], input_manifest_sha256=config["input_manifest_sha256"])
        history = dict(training=True, native_qualified=False, operational_abort=False, scheduled_episodes=2,
            written_episode_summaries=2, completed_episodes=2, unstarted_scheduled_episodes=0, actual_resources=actual.copy(),
            optimizer_calls_completed=actual["optimizer_updates"], history=histories)
        if alter:
            alter(result)
        if alter_history:
            alter_history(history)
        payloads = [("request.json", job), ("source_snapshot.json", driver.training.snapshot(job)),
            ("input_manifest.json", driver.training.input_manifest(config)), ("result.json", result), ("numerical_history.json", history)]
        payloads += [(f"episode-{i:03d}-summary.json", summary) for i, summary in enumerate(summaries)]
        for name, value in payloads:
            driver.account.base.write(directory / name, value)
        (directory / "policy.pt").write_bytes(b"NONPHYSICAL PPO placeholder; no actor weights")
        names = [*driver.POLICY_FILES[:1], *[name for name, _ in payloads],
                 *[f"episode-{i:03d}-replay.npz" for i in range(2)]]
        receipt = dict(job, state="succeeded", actual_complete=True, actual=actual.copy(), charged_counts=actual.copy(),
            details=dict(returncode=0, hard_limit=False, reason=None,
                files={name: driver.account.base.sha(directory / name) for name in names}))
        if alter_receipt:
            alter_receipt(receipt)
        driver.account.base.write(directory / "supervisor.json", receipt)
        return directory / "policy.pt"

    def job(self, config=None):
        config = config or self.config()
        self.fixture.serial += 1
        directory = self.fixture.root / ("evaluation-" + str(self.fixture.serial))
        directory.mkdir()
        quota, cap, envs = driver.resources(config)
        job = dict(id=directory.name, output=str(directory), kind="evaluation", pool="evaluation", config=config,
            quota=quota, runtime_cap_s=cap, envs=envs, producer_git="b" * 40, sources={"producer.py": "c" * 64},
            authorization_sha256=driver.account.base.sha(driver.account.AUTH), proposal_sha256=driver.account.PROPOSAL_SHA256)
        driver.account.base.write(directory / "source_snapshot.json", driver.native.snapshot(job))
        driver.account.base.write(directory / "input_manifest.json", driver.training.input_manifest(config))
        driver.account.base.write(directory / "request.json", job)
        return job

    def test_cli_validation_only_and_canonical_runtime(self):
        for flags in ([], ["--policy", "x", "--stage", "heldout"], ["--policy", "x", "--stage", "known"],
                ["--policy", "x", "--dt", ".004"], ["--policy", "x", "--seed", "404"], ["--render"], ["--recover"],
                ["--policy", "x", "--updates", "3"], ["--status", "--policy", "x"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                driver.parser().parse_args(flags)
        driver.training.runtime_identity()
        with patch.object(sys, "executable", "/usr/bin/python3"), self.assertRaisesRegex(ValueError, "Stage6"):
            driver.training.runtime_identity()

    def test_final_checkpoint_receipt_is_hashed_without_model_or_native_qualification(self):
        path = self.policy()
        proof = driver.policy_binding(path)
        self.assertEqual(proof["policy_sha256"], "e" * 64)
        self.assertEqual(proof["policy_producer_git"], "b" * 40)
        self.assertEqual(set(proof["training_files"]), set(driver.POLICY_FILES))
        self.assertFalse(proof["training_native_qualified"])
        self.assertEqual(proof["guide_binding"], self.guide)
        self.assertNotIn("torch", sys.modules)

    def test_ppo_final_scratch_and_bc_initialization_bind_actual_not_reserved_updates(self):
        initial = self.policy()
        for source in (None, initial):
            with self.subTest(source=source):
                path = self.ppo_policy(initial_policy=source, updates=1)
                proof = driver.policy_binding(path)
                self.assertEqual(proof["algorithm"], "ppo")
                self.assertEqual(proof["policy_source"], "scratch" if source is None else "initial_bc")
                self.assertEqual(proof["training_resources"]["quota"]["optimizer_updates"], 400)
                self.assertEqual(proof["training_resources"]["actual"]["optimizer_updates"], 2)
                self.assertEqual(proof["training_resources"]["actual"]["native_intervals"], 40)
                self.assertEqual(proof["training_resources"]["envs"], 1)
                self.assertEqual(proof["training_resources"]["runtime_cap_s"], 7200)
                self.assertIn("numerical_history.json", proof["training_files"])
                self.assertIn("episode-001-replay.npz", proof["training_files"])
                self.assertFalse(proof["training_native_qualified"])
                if source is not None:
                    self.assertEqual(proof["initial_policy_proof"]["algorithm"], "bc")
        self.assertNotIn("torch", sys.modules)

    def test_ppo_successes_and_inactive_physical_failures_do_not_qualify_checkpoint(self):
        for success, inactive in ((True, False), (False, True)):
            with self.subTest(success=success, inactive=inactive):
                proof = driver.policy_binding(self.ppo_policy(success=success, inactive=inactive))
                self.assertEqual([o["native_outcome_success"] for o in proof["training_episode_outcomes"]], [success] * 2)
                self.assertFalse(proof["training_native_qualified"])
                self.assertEqual(proof["training_resources"]["actual"]["episodes"], 2)

    def test_old_v2_checkpoint_versions_are_explicitly_rejected_not_relabelled(self):
        for path in (self.policy(alter_request=lambda j: j["config"]["decoder"].update(version="motor_followup_offset_v2")),
                     self.ppo_policy(alter_config=lambda c: c["decoder"].update(version="motor_followup_offset_v2"))):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "archived v2 is not v3"):
                driver.policy_binding(path)
        for path in (self.policy(alter=lambda r: r["metadata"]["decoder"].update(version="motor_followup_offset_v2")),
                     self.ppo_policy(alter=lambda r: r["metadata"]["decoder"].update(version="motor_followup_offset_v2"))):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "v3 decoder"):
                driver.policy_binding(path)

    def test_ppo_rejects_failed_partial_unsealed_counter_only_or_wrong_checkpoint(self):
        for change in (dict(complete=False), dict(algorithm="bc"), dict(native_qualified=True),
                dict(optimizer_calls_completed=1), dict(optimizer_updates=1), dict(actual_episode_starts=1),
                dict(unstarted_reserved_starts=1), dict(episodes=[]), dict(checkpoint="/foreign/policy.pt")):
            path = self.ppo_policy(alter=lambda r, c=change: r.update(c))
            with self.subTest(change=change), self.assertRaises(ValueError):
                driver.policy_binding(path)
        for alter in (lambda r: r.update(state="failed"), lambda r: r.update(actual_complete=False),
                lambda r: r["details"]["files"].update(**{"policy.pt": "0" * 64}),
                lambda r: r["charged_counts"].update(optimizer_updates=400),
                lambda r: r["actual"].update(optimizer_updates=True)):
            path = self.ppo_policy(alter_receipt=alter)
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                driver.policy_binding(path)
        path = self.ppo_policy(updates=0)
        with self.assertRaisesRegex(ValueError, "completion mismatch"):
            driver.policy_binding(path)
        with self.assertRaisesRegex(ValueError, "canonical"):
            driver.policy_binding(path.with_name("partial-policy-001.pt"))
        with patch.object(Path, "resolve", return_value=path.with_name("alias")), self.assertRaises(ValueError):
            driver.policy_binding(path)

    def test_ppo_requires_exact_collector_config_cases_guide_and_training_normalizer(self):
        for alter in (lambda c: c["collection_cases"][0].update(seed=303),
                      lambda c: c.update(heldout_claim=True),
                      lambda c: c.update(guide_sha256="0" * 64)):
            path = self.ppo_policy(alter_config=alter)
            with self.subTest(alter=alter), self.assertRaisesRegex(ValueError, "collector protocol"):
                driver.policy_binding(path)
        for alter in (lambda r: r["metadata"]["normalization"]["mean"].__setitem__(0, 1.),
                      lambda r: r["metadata"]["action_abi"]["joint_names"].reverse(),
                      lambda r: r["metadata"].update(collection_cases=[]),
                      lambda r: r["metadata"].update(source_prep_learning_claim=True),
                      lambda r: r["metadata"].update(initial_policy_proof={"policy": "/foreign/policy.pt"})):
            path = self.ppo_policy(alter=alter)
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                driver.policy_binding(path)
        path = self.ppo_policy()
        with self.assertRaisesRegex(ValueError, "expected training algorithm"):
            driver.policy_binding(path, expected_algorithm="bc")

    def test_ppo_numerical_and_episode_histories_are_mandatory_bound_and_finite(self):
        alterations = (
            lambda h: h.update(operational_abort=True), lambda h: h.update(history=[]),
            lambda h: h.update(optimizer_calls_completed=1),
            lambda h: h["history"][0].update(optimizer_updates=1),
            lambda h: h["history"][0].update(old_logp_replay_max_error=.1),
            lambda h: h["history"][0].update(maximum_sampled_kl=float("nan")),
            lambda h: h["history"][0].update(actor_active_rows=3),
        )
        # A nonfinite receipt cannot be produced by the exclusive JSON writer.
        for alter in alterations[:-2] + alterations[-1:]:
            path = self.ppo_policy(alter_history=alter)
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                driver.policy_binding(path)
        with self.assertRaises(ValueError):
            self.ppo_policy(alter_history=alterations[-2])
        for name in ("numerical_history.json", "episode-001-summary.json", "episode-000-replay.npz"):
            path = self.ppo_policy()
            (path.parent / name).unlink()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "complete numerical/episode/replay"):
                driver.policy_binding(path)
        path = self.ppo_policy(alter_receipt=lambda r: r["details"]["files"].update(**{"episode-000-replay.npz": "0" * 64}))
        with self.assertRaisesRegex(ValueError, "supervisor receipt"):
            driver.policy_binding(path)

    def test_ppo_outcome_counts_summary_abi_and_case_mismatches_rejected(self):
        for alter in (lambda r: r["metadata"]["training_episode_outcomes"][0].update(native_outcome_success=True),
                      lambda r: r.update(training_episode_successes=2),
                      lambda r: r["episodes"][0].update(retained_transitions=0),
                      lambda r: r["episodes"][0].update(operational_abort=True),
                      lambda r: r["episodes"][0]["physical_metrics"]["model"].update(root_actuator_count=1),
                      lambda r: r["episodes"][0]["actual_resources"].update(native_intervals=19)):
            path = self.ppo_policy(alter=alter)
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                driver.policy_binding(path)

    def test_ppo_configuration_stays_training_bank_validation_only(self):
        path = self.ppo_policy()
        config = self.config(path, "--dt", ".001", "--seed", "202")
        self.assertEqual(config["policy_algorithm"], "ppo")
        self.assertEqual(config["policy_source"], "scratch")
        self.assertEqual(config["evaluation_stage"], "validation")
        self.assertFalse(config["sample"])
        self.assertFalse(config["heldout_claim"])
        self.assertEqual(driver.resources(config)[0]["native_intervals"], 62000)
        job = self.job(config)
        with patch.object(driver.account.base, "sources", return_value=job["sources"]), \
                patch.object(driver, "git_sources", side_effect=AssertionError("worker child forbidden")):
            driver.verify_inputs(job, archived_git=False)

    def test_ppo_replay_bytes_and_v3_request_evidence_rechecked_not_just_counters(self):
        for field, replacement in (("format_version", np.asarray("motor_followup_ppo_replay_v2")),
                ("authority", np.zeros(1)), ("latent", np.full((1, 25), float("nan"))),
                ("retained", np.zeros(1, dtype=bool)), ("returned__requested_action", np.ones((1, 26)))):
            path = self.ppo_policy()
            replay = path.parent / "episode-000-replay.npz"
            with np.load(replay, allow_pickle=False) as saved:
                arrays = {k: saved[k] for k in saved.files}
            arrays[field] = replacement
            with replay.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            summary_path, result_path, receipt_path = [path.parent / n for n in
                ("episode-000-summary.json", "result.json", "supervisor.json")]
            summary, result, receipt = [json.loads(p.read_text()) for p in (summary_path, result_path, receipt_path)]
            summary["replay_sha256"] = driver.account.base.sha(replay)
            result["episodes"][0] = summary
            summary_path.write_text(json.dumps(summary))
            result_path.write_text(json.dumps(result))
            for artifact in (replay, summary_path, result_path):
                receipt["details"]["files"][artifact.name] = driver.account.base.sha(artifact)
            receipt_path.write_text(json.dumps(receipt))
            with self.subTest(field=field), self.assertRaises(ValueError):
                driver.policy_binding(path)

    def test_partial_missing_foreign_or_symlink_policy_is_rejected(self):
        path = self.policy()
        for bad in (path.with_name("partial-policy-01000.pt"), self.fixture.root / "policy.pt"):
            with self.assertRaisesRegex(ValueError, "canonical"):
                driver.policy_binding(bad)
        with patch.object(Path, "resolve", return_value=path.with_name("alias")), self.assertRaises(ValueError):
            driver.policy_binding(path)
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaisesRegex(ValueError, "canonical"):
            driver.policy_binding(path)
        (path.parent / "source_snapshot.json").unlink()
        with self.assertRaisesRegex(ValueError, "all canonical"):
            driver.policy_binding(path)

    def test_failed_partial_or_fake_qualified_training_rejected(self):
        alterations = []
        for field, value in (("complete", False), ("training", False), ("native_qualified", True),
                ("physical_success", True), ("phys_success", True), ("optimizer_updates", 2), ("native_steps", 1),
                ("sources_unchanged", False), ("policy_sha256", "0" * 64)):
            alterations.append(lambda r, k=field, v=value: r.update({k: v}))
        alterations += [lambda r: r["metadata"].update(training="causal_route_BC_partial", complete=False),
            lambda r: r["actual_resources"].update(optimizer_updates=2),
            lambda r: r["metadata"].update(optimizer_updates=2),
            lambda r: r["metadata"].update(native_qualified=True),
            lambda r: r["metadata"]["dataset"][0]["files"].update(**{"request.json": "0" * 64})]
        for alter in alterations:
            with self.subTest(alter=alter):
                path = self.policy(alter=alter)
                with self.assertRaises(ValueError):
                    driver.policy_binding(path)

    def test_authority_supervisor_and_exact_policy_receipt_hash_required(self):
        for alter in (lambda r: r.update(state="failed"), lambda r: r.update(actual_complete=False),
                lambda r: r["details"].update(returncode=1), lambda r: r["details"].update(hard_limit=True),
                lambda r: r["details"]["files"].update(**{"policy.pt": "0" * 64}),
                lambda r: r["details"]["files"].update(**{"result.json": "0" * 64}),
                lambda r: r["actual"].update(optimizer_updates=2)):
            path = self.policy(alter_receipt=alter)
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                driver.policy_binding(path)
        path = self.policy(alter_request=lambda j: j.update(authorization_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "authority"):
            driver.policy_binding(path)

    def test_training_manifest_and_archived_git_are_required(self):
        path = self.policy()
        (path.parent / "input_manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "manifest"):
            driver.policy_binding(path)
        path = self.policy()
        with patch.object(driver, "git_sources", return_value={}), self.assertRaisesRegex(ValueError, "archived Git"):
            driver.policy_binding(path)
        with self.assertRaisesRegex(ValueError, "archived Git"):
            driver.archived_sources("HEAD", {})

    def test_training_guide_bytes_and_schedule_not_interchangeable(self):
        path = self.policy()
        with patch.object(driver.native, "guide_binding", return_value=dict(self.guide, guide_sha256="0" * 64)), \
                self.assertRaisesRegex(ValueError, "guide provenance"):
            driver.policy_binding(path)
        with patch.object(driver.native, "guide_binding", side_effect=[self.guide, dict(self.guide, guide="/other")]), \
                self.assertRaisesRegex(ValueError, "guide differs"):
            self.config(path, "--guide", "/other")
        path = self.policy(episode_alter=lambda q, r, a: q["config"].update(event_guidance=True))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            driver.policy_binding(path)
        path = self.policy(gate_alter=lambda q, r, a: q["config"].update(guide_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "dataset/gate guide provenance"):
            driver.policy_binding(path)

    def test_historical_8059_full_binding_retains_native_hash_guard(self):
        binding = NATIVE_GUIDE_BINDING(driver.native.OLD_GUIDE)
        self.assertEqual(binding["guide_files"], driver.native.OLD_GUIDE_HASHES)
        with patch.object(driver.account.base, "sha", return_value="0" * 64), \
                self.assertRaisesRegex(ValueError, "historical guide bytes changed"):
            NATIVE_GUIDE_BINDING(driver.native.OLD_GUIDE)

    def test_profiles_worlds_and_known_regression_rejected_before_policy_binding(self):
        for flags in (("--profile", "test_arm_ratio"), ("--profile", "validation_proportion"),
                ("--profile", "known_longer_regression"), ("--profile", "train_unknown"),
                ("--world", "test_contact"), ("--world", "validation_offset"), ("--world", "known_alias")):
            args = driver.parser().parse_args(["--policy", "unread", *flags])
            with patch.object(driver, "policy_binding") as binding, self.subTest(flags=flags), self.assertRaises(ValueError):
                driver.configuration(args)
            binding.assert_not_called()

    def test_resources_and_stage_are_exact_and_not_teacher_or_training(self):
        path = self.policy()
        for dt in (.001, .002):
            config = self.config(path, "--dt", str(dt))
            quota, cap, envs = driver.resources(config)
            self.assertEqual(quota, dict.fromkeys(driver.account.COUNTERS, 0) | dict(
                episodes=1, native_intervals=round(62 / dt), policy_decisions=3004, evaluation=1))
            self.assertEqual((cap, envs), (1800, 1))
            self.assertFalse(config["heldout_claim"])
            self.assertFalse(config["sample"])
            self.assertEqual(config["evaluation_stage"], "validation")
            self.assertFalse(config["cartesian_feedback"])
        for change in (dict(pool="diagnostic"), dict(evaluation_stage="heldout"), dict(evaluation_stage="known"),
                dict(sample=True), dict(dt=True), dict(seed=True), dict(decisions=3005), dict(episode_s=62.),
                dict(cartesian_feedback=True), dict(support_feedback=False), dict(event_guidance=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                driver.resources(dict(config, **change))

    def test_native_snapshot_shape_request_hash_source_and_policy_evidence_rechecked(self):
        job = self.job()
        self.assertEqual(set(driver.native.snapshot(job)), {"producer_git", "sources", "guide_files"})
        with patch.object(driver.account.base, "sources", return_value=job["sources"]):
            driver.verify_inputs(job)
            changed = deepcopy(job)
            changed["config"]["seed"] = 202
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                driver.verify_inputs(changed)
            with patch.object(driver, "git_sources", return_value={}), self.assertRaisesRegex(ValueError, "archived Git"):
                driver.verify_inputs(job)
            changed_proof = dict(job["config"]["policy_proof"], training_job="different")
            with patch.object(driver, "policy_binding", return_value=changed_proof), self.assertRaisesRegex(ValueError, "policy/training"):
                driver.verify_inputs(job)
        with patch.object(driver.account.base, "sources", return_value={}), self.assertRaisesRegex(ValueError, "source inventory"):
            driver.verify_inputs(job)

    def test_worker_byte_rechecks_never_spawn_git_children(self):
        job = self.job()
        with patch.object(driver.account.base, "sources", return_value=job["sources"]), \
                patch.object(driver, "git_sources", side_effect=AssertionError("worker must not spawn Git")):
            driver.verify_inputs(job, archived_git=False)

    def test_action_adapter_decodes_all25_uses_reference_offset_once_and_actual_window(self):
        from boulder_v1.motor_teacher import CommandGuide
        env = SimpleNamespace(_names=["j" + str(i) for i in range(25)], _qi=np.arange(7, 32), _vi=np.arange(6, 31),
            reference=SimpleNamespace(qpos=np.r_[np.zeros(7), np.full(25, .03)]),
            data=SimpleNamespace(qpos=np.full(32, 99.), time=2.), spec=SimpleNamespace(timestep_s=.002, frame_skip=10, policy_period_s=.02),
            goal=None, _move_index=0, _task_moves=4, _last_observation=self.fixture.obs())
        guide = SimpleNamespace(_source_offset=None, positions=np.full((2, 25), .01),
            time=Mock(return_value=4.02), sample=Mock(return_value=np.full(25, .011)), _owner=None, _source_reference=None)
        abi = dict(joint_names=env._names, qpos_indices=env._qi.tolist(), qvel_indices=env._vi.tolist(), actor_size=25, native_size=26)
        request = np.linspace(-.8, .8, 25)
        policy = SimpleNamespace(action_abi=abi, request=Mock(return_value=(request, None, None, None)))
        with patch.object(CommandGuide, "action", side_effect=AssertionError("original action forbidden")), \
                patch.object(CommandGuide, "correct_world_targets", side_effect=AssertionError("Cartesian correction forbidden")), \
                patch.object(fixtures.learning, "decode_request", wraps=fixtures.learning.decode_request) as decode:
            action = driver.learned_action(policy, guide, env)
            np.testing.assert_allclose(guide._source_offset, .02, atol=1e-15)
            offset = guide._source_offset
            env.data.qpos[:] = -999.
            driver.learned_action(policy, guide, env)
            self.assertIs(guide._source_offset, offset)
            self.assertEqual(action.shape, (26,))
            self.assertEqual(action[-1], 0.)
            np.testing.assert_array_equal(decode.call_args.args[1], request)
            self.assertEqual(decode.call_args.kwargs["steps"], 10)
            self.assertEqual(decode.call_args.kwargs["dt"], .002)
            guide.time.assert_called_with(env, .02)
            policy.request.assert_called_with(env._last_observation, sample=False)
        bad = deepcopy(abi)
        bad["joint_names"].reverse()
        policy.action_abi = bad
        with self.assertRaisesRegex(ValueError, "ABI mismatch"):
            driver.learned_action(policy, guide, env)
        policy.action_abi = abi
        env.reference = SimpleNamespace(qpos=np.zeros(32))
        with self.assertRaisesRegex(ValueError, "rebind/reset"):
            driver.learned_action(policy, guide, env)

    def test_deterministic_hand_rule_not_actor_output_and_no_root_action(self):
        limb = SimpleNamespace(is_hand=True)
        env = SimpleNamespace(goal=(limb, "target"), _move_index=1, _task_moves=4, _released=False,
            _names=["j" + str(i) for i in range(25)], _qi=np.arange(7, 32), _vi=np.arange(6, 31),
            reference=SimpleNamespace(qpos=np.zeros(32)), spec=SimpleNamespace(timestep_s=.001, frame_skip=20, policy_period_s=.02),
            _last_observation=self.fixture.obs())
        guide = SimpleNamespace(_source_offset=None, positions=np.zeros((2, 25)), releases=[None, 3., None, None],
            time=lambda *a: 3., sample=lambda *a: np.zeros(25))
        abi = dict(joint_names=env._names, qpos_indices=env._qi.tolist(), qvel_indices=env._vi.tolist(), actor_size=25, native_size=26)
        policy = SimpleNamespace(action_abi=abi, request=lambda *a, **k: (np.zeros(25), None, None, None))
        self.assertEqual(driver.learned_action(policy, guide, env)[-1], -1.)
        env._released = True
        self.assertEqual(driver.learned_action(policy, guide, env)[-1], 1.)
        policy.request = lambda *a, **k: (np.zeros(26), None, None, None)
        with self.assertRaisesRegex(ValueError, "shape"):
            driver.learned_action(policy, guide, env)

    def test_action_adapter_leaves_v3_authority_and_previous_action_to_learning_module(self):
        obs = self.fixture.obs()
        obs["contact_state"][:] = 0.
        obs["previous_action"][:] = np.linspace(-.5, .5, 26)
        previous = obs["previous_action"].copy()
        env = SimpleNamespace(_names=["j" + str(i) for i in range(25)], _qi=np.arange(7, 32), _vi=np.arange(6, 31),
            reference=SimpleNamespace(qpos=np.zeros(32)), spec=SimpleNamespace(timestep_s=.002, frame_skip=10, policy_period_s=.02),
            _last_observation=obs, goal=None)
        guide = SimpleNamespace(_source_offset=None, positions=np.zeros((2, 25)), time=lambda *a: 2., sample=lambda *a: np.zeros(25))
        abi = dict(joint_names=env._names, qpos_indices=env._qi.tolist(), qvel_indices=env._vi.tolist(), actor_size=25, native_size=26)
        policy = SimpleNamespace(action_abi=abi, request=Mock(return_value=(np.full(25, .01), None, None, None)))
        source_action = driver.learned_action(policy, guide, env)
        expected_source = fixtures.learning.decode_request(obs, np.full(25, -.01), np.zeros(25), np.zeros(25),
            grip_request=0., dt=.002, steps=10)
        np.testing.assert_array_equal(source_action, expected_source)
        obs["contact_state"][:, 3] = 1.
        obs["contact_timers"][:, 0] = .4
        free_action = driver.learned_action(policy, guide, env)
        self.assertTrue(np.all(free_action[:25] > source_action[:25]))
        self.assertEqual(free_action[-1], 0.)
        self.assertEqual(guide.scope, driver.MODEL_SCOPE)
        np.testing.assert_array_equal(obs["previous_action"], previous)
        policy.request.assert_called_with(obs, sample=False)

    def mock_worker(self, *, config=None, change=None, error=None, negative=False, drift=False, finish_error=False):
        job = self.job(config)
        job.update(change or {})
        (Path(job["output"]) / "request.json").write_text(json.dumps(job))
        events, receipts = [], []
        class Budget:
            def __init__(self, job, supervisor):
                events.append("limits")
                self.job, self.actual = job, dict.fromkeys(driver.account.COUNTERS, 0)
            @contextmanager
            def native_guard(self):
                events.append("native-guard")
                yield
            def finish(self):
                events.append("finish")
                if finish_error:
                    raise RuntimeError("mock sealing failure")
        def probe(job, budget):
            events.append("mock-model-probe")
            _, result = runner_fixtures.FollowupRunnerTests().evidence("route")
            result.update(decisions=[{}])
            budget.actual.update(episodes=1, native_intervals=20, policy_decisions=1, evaluation=1)
            if error:
                raise error
            if negative:
                result.update(complete=False, physical_success=False, error="terminal physical evidence unavailable",
                    final_info=dict(physical_failure=True))
            return result
        def verify(job, **kwargs):
            events.append("verify")
            if drift and events.count("verify") == 2:
                raise ValueError("source drift")
        def write(path, payload):
            events.append("receipt")
            receipts.append((Path(path).name, payload))
        with patch.object(driver.account, "Supervisor"), patch.object(driver.account, "WorkerBudget", Budget), \
                patch.object(driver, "verify_inputs", side_effect=verify), patch.object(driver, "evaluate_probe", side_effect=probe), \
                patch.object(driver.account.base, "write", side_effect=write):
            code = driver.worker(Path(job["output"]) / "request.json")
        return code, events, receipts

    def test_limits_source_and_envelope_before_mock_model_finish_before_receipt(self):
        code, events, receipts = self.mock_worker()
        self.assertEqual(code, 0)
        self.assertEqual(events, ["limits", "verify", "native-guard", "mock-model-probe", "verify", "finish", "receipt"])
        result = receipts[0][1]
        self.assertEqual(receipts[0][0], "result.json")
        self.assertTrue(result["native_qualified"])
        self.assertFalse(result["heldout_claim"])
        self.assertEqual(result["evaluation_stage"], "validation")
        self.assertNotIn("torch", sys.modules)

    def test_physical_negative_remains_negative_result_not_exit_success(self):
        code, events, receipts = self.mock_worker(negative=True)
        self.assertEqual(code, 1)
        self.assertEqual(receipts[0][0], "result.json")
        result = receipts[0][1]
        for field in ("complete", "physical_success", "climb_success", "native_qualified"):
            self.assertFalse(result[field])
        self.assertTrue(result["problems"])
        self.assertEqual(result["actual_resources"]["episodes"], 1)
        self.assertEqual(events[-2:], ["finish", "receipt"])

    def test_ppo_training_success_never_overrides_negative_frozen_evaluation(self):
        config = self.config(self.ppo_policy(success=True))
        code, events, receipts = self.mock_worker(config=config, negative=True)
        self.assertEqual(code, 1)
        self.assertFalse(receipts[0][1]["native_qualified"])
        self.assertFalse(receipts[0][1]["physical_success"])
        self.assertFalse(receipts[0][1]["heldout_claim"])
        self.assertEqual(events[-2:], ["finish", "receipt"])

    def test_worker_handled_failure_drift_or_sealing_failure_never_success(self):
        for kwargs in (dict(error=ValueError("mock operation failure")), dict(drift=True), dict(finish_error=True)):
            with self.subTest(kwargs=kwargs):
                code, events, receipts = self.mock_worker(**kwargs)
                self.assertEqual(code, 1)
                self.assertEqual(receipts[0][0], "failure.json")
                self.assertFalse(receipts[0][1]["native_qualified"])
                self.assertEqual(receipts[0][1]["actual_resources"]["evaluation"], 1)
                self.assertEqual(events[-2:], ["finish", "receipt"])

    def test_resource_mismatch_fails_before_mock_model(self):
        for change in (dict(kind="native"), dict(pool="diagnostic"), dict(envs=0), dict(runtime_cap_s=1801), dict(quota={})):
            code, events, receipts = self.mock_worker(change=change)
            self.assertEqual(code, 1)
            self.assertNotIn("mock-model-probe", events)
            self.assertEqual(events[-2:], ["finish", "receipt"])

    def test_unguarded_or_unproved_evaluate_probe_fails_before_actor_import(self):
        job = self.job()
        with self.assertRaisesRegex(ValueError, "proved limited"):
            driver.evaluate_probe(job, SimpleNamespace(job=job))
        self.assertNotIn("torch", sys.modules)

    def test_proved_worker_checks_live_and_source_evidence_before_actor_import(self):
        job = self.job()
        budget = object.__new__(driver.account.WorkerBudget)
        budget.job, budget._finished = job, False
        budget.supervisor = Mock(rules={})
        budget.supervisor.get.return_value = dict(job, state="running", actual_complete=False, worker_budget_claimed=True)
        with patch.object(driver.account, "_WORKER_LIMITS", (job["id"], Path(job["output"]).parent, [0])), \
                patch.object(driver, "verify_inputs", side_effect=ValueError("frozen source drift")), \
                self.assertRaisesRegex(ValueError, "source drift"):
            driver.evaluate_probe(job, budget)
        budget.supervisor.get.return_value["actual_complete"] = True
        with patch.object(driver.account, "_WORKER_LIMITS", (job["id"], None, [0])), self.assertRaisesRegex(ValueError, "not live"):
            driver.evaluate_probe(job, budget)
        self.assertNotIn("torch", sys.modules)

    def test_model_loading_and_patch_are_lazy_scoped_and_cpu_exact(self):
        import ast
        tree = ast.parse(Path(driver.__file__).read_text())
        imports = [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        self.assertFalse(any("torch" in n or "boulder_v1" in n for n in imports))
        evaluate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate_probe")
        source = ast.unparse(evaluate)
        self.assertLess(source.index("verify_inputs(job, archived_git=False)"), source.index("import torch"))
        self.assertLess(source.index("configure_torch(torch)"), source.index("learning.load("))
        self.assertIn("patch.object(CommandGuide, 'action'", source)
        self.assertIn("native.probe(job, budget)", source)
        self.assertIn("requires_grad_(False)", source)
        self.assertIn("scope=MODEL_SCOPE", source)
        self.assertNotIn("correct_world_targets", source)
        self.assertNotIn("torch", sys.modules)

    def test_mock_model_load_configure_freeze_and_action_patch_are_scoped(self):
        from boulder_v1.motor_teacher import CommandGuide
        job = self.job()
        proof = job["config"]["policy_proof"]
        metadata = json.loads((Path(proof["policy"]).parent / "result.json").read_text())["metadata"]
        original_metadata = deepcopy(metadata)
        budget = object.__new__(driver.account.WorkerBudget)
        budget.job, budget._finished = job, False
        budget.supervisor = Mock(rules={})
        budget.supervisor.get.return_value = dict(job, state="running", worker_budget_claimed=True, actual_complete=False)
        policy, fake_torch, events = Mock(action_abi=proof["action_abi"]), SimpleNamespace(), []
        original_action = CommandGuide.action
        def probe(actual_job, actual_budget):
            events.append("probe")
            self.assertIs(actual_job, job)
            self.assertIs(actual_budget, budget)
            self.assertIsNot(CommandGuide.action, original_action)
            self.assertEqual(CommandGuide.action("guide", "env"), "decoded-mock-action")
            return dict(scope="Nonlearning inherited scope", guide_scope="Nonlearning", complete=False, physical_success=False)
        def load(path, digest):
            events.append("load")
            self.assertEqual((path, digest), (proof["policy"], proof["policy_sha256"]))
            return policy, metadata
        policy.requires_grad_.side_effect = lambda flag: events.append("freeze")
        with patch.object(driver.account, "_WORKER_LIMITS", (job["id"], None, [0])), \
                patch.object(driver, "verify_inputs", side_effect=lambda job, **kwargs: events.append("verify")), \
                patch.dict(sys.modules, {"torch": fake_torch}), \
                patch.object(driver.account, "configure_torch", side_effect=lambda module: events.append("configure")), \
                patch.object(fixtures.learning, "load", side_effect=load), patch.object(driver.native, "probe", side_effect=probe), \
                patch.object(driver, "learned_action", return_value="decoded-mock-action") as action:
            result = driver.evaluate_probe(job, budget)
        self.assertEqual(events, ["verify", "configure", "load", "freeze", "probe"])
        policy.requires_grad_.assert_called_once_with(False)
        action.assert_called_once_with(policy, "guide", "env")
        self.assertIs(CommandGuide.action, original_action)
        self.assertEqual(metadata, original_metadata)
        self.assertEqual(result["scope"], driver.MODEL_SCOPE)
        self.assertEqual(result["model_scope"], driver.MODEL_SCOPE)
        self.assertEqual(result["policy_sha256"], proof["policy_sha256"])
        self.assertFalse(result["training_native_qualified"])
        self.assertFalse(result["physical_success"])
        self.assertNotIn("torch", sys.modules)

    def test_ppo_frozen_probe_labels_keep_training_outcomes_separate_and_metadata_unchanged(self):
        job = self.job(self.config(self.ppo_policy(success=True)))
        proof = job["config"]["policy_proof"]
        metadata = json.loads((Path(proof["policy"]).parent / "result.json").read_text())["metadata"]
        unchanged = deepcopy(metadata)
        budget = object.__new__(driver.account.WorkerBudget)
        budget.job, budget._finished = job, False
        budget.supervisor = Mock(rules={})
        budget.supervisor.get.return_value = dict(job, state="running", actual_complete=False, worker_budget_claimed=True)
        policy = Mock(action_abi=proof["action_abi"])
        with patch.object(driver.account, "_WORKER_LIMITS", (job["id"], None, [0])), \
                patch.object(driver, "verify_inputs"), patch.dict(sys.modules, {"torch": SimpleNamespace()}), \
                patch.object(driver.account, "configure_torch"), patch.object(fixtures.learning, "load", return_value=(policy, metadata)), \
                patch.object(driver.native, "probe", return_value=dict(complete=False, physical_success=False)):
            result = driver.evaluate_probe(job, budget)
        self.assertEqual(result["policy_algorithm"], "ppo")
        self.assertEqual(result["policy_source"], "scratch")
        self.assertTrue(all(o["native_outcome_success"] for o in result["training_episode_outcomes"]))
        self.assertFalse(result["training_native_qualified"])
        self.assertFalse(result["physical_success"])
        self.assertFalse(result["sample"])
        self.assertFalse(result["source_prep_learning_claim"])
        self.assertEqual(result["request_decoder"]["version"], "motor_followup_offset_v3")
        self.assertEqual(result["model_scope"], driver.MODEL_SCOPE)
        self.assertEqual(metadata, unchanged)
        policy.requires_grad_.assert_called_once_with(False)
        self.assertNotIn("torch", sys.modules)

    def test_readonly_status_never_binds_reserves_or_executes(self):
        supervisor = Mock()
        supervisor.status.return_value = dict(jobs=[])
        with patch.object(driver.account, "Supervisor", return_value=supervisor), \
                patch.object(driver, "configuration") as config, redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--status"]), 0)
        config.assert_not_called()
        supervisor.reserve.assert_not_called()
        supervisor.execute.assert_not_called()

    def test_main_reserves_explicit_validation_then_snapshots_without_retry(self):
        config, supervisor, events = self.config(), Mock(), []
        def reserve(kind, pinned, quota, cap, **kwargs):
            events.append("reserve")
            return dict(id="mock", config=pinned, output="/unused/mock", sources=kwargs["frozen_sources"],
                producer_git=kwargs["producer"], kind=kind, pool="evaluation", quota=quota, runtime_cap_s=cap, envs=1)
        supervisor.reserve.side_effect = reserve
        supervisor.execute.return_value = dict(id="mock", state="failed", output="/unused/mock", charged_runtime_s=0., details={})
        with patch.object(driver, "configuration", return_value=config), \
                patch.object(driver.native, "source_identity", return_value=("b" * 40, {"producer.py": "c" * 64})), \
                patch.object(driver.account, "Supervisor", return_value=supervisor), \
                patch.object(driver.account.base, "write", side_effect=lambda p, v: events.append(Path(p).name)), \
                patch.object(driver, "verify_inputs", side_effect=lambda j: events.append("verify")), redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--policy", "unused"]), 1)
        self.assertEqual(events, ["reserve", "source_snapshot.json", "input_manifest.json", "verify"])
        self.assertEqual(supervisor.reserve.call_args.args[0], "evaluation")
        self.assertEqual(supervisor.reserve.call_args.kwargs["pool"], "evaluation")
        self.assertEqual(supervisor.reserve.call_args.args[1]["evaluation_stage"], "validation")
        supervisor.execute.assert_called_once()
        self.assertEqual(supervisor.execute.call_args.args[1][0], str(driver.RUNTIME))

    def test_prelaunch_drift_cancels_without_launch_or_retry(self):
        config, supervisor = self.config(), Mock()
        supervisor.reserve.return_value = dict(id="mock", config=config, output="/unused/mock", sources={}, producer_git="b" * 40)
        with patch.object(driver, "configuration", return_value=config), \
                patch.object(driver.native, "source_identity", return_value=("b" * 40, {"producer.py": "c" * 64})), \
                patch.object(driver.account, "Supervisor", return_value=supervisor), patch.object(driver.account.base, "write"), \
                patch.object(driver, "verify_inputs", side_effect=ValueError("drift")), self.assertRaisesRegex(ValueError, "drift"):
            driver.main(["--policy", "unused"])
        supervisor.cancel.assert_called_once_with("mock")
        supervisor.reserve.assert_called_once()
        supervisor.execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
