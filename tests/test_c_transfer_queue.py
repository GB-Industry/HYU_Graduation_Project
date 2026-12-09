import contextlib
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest

from scripts import run_c_transfer_queue as q


class FakeTrack:
    """Foreground CLI fixture: produces Runner and unified-worker artifacts, not console receipts."""

    def __init__(self):
        self.calls = []
        self.train = "complete"
        self.bad_eval = None
        self.stop = False
        self.feedback_passes = True
        self.frozen_passes = True

    def configure(self, cfg, contracts):
        pass

    def case_row(self, case_id, bank, stance, layout, release):
        return dict(case_id=case_id, family=stance["goal_family"], split=bank,
                    **({"layout": layout} if release else {}))

    def lanes(self, cases, n, seed):
        return (cases * n)[:n]

    def checkpoint_extra(self):
        return {}

    def __call__(self, argv, attempt, runner_root, _lock, _stopping):
        spec = q.read(attempt / "attempt.json")["spec"]
        self.calls.append((spec, argv))
        source, kind = spec["source"], spec["kind"]
        training = kind == "train"

        def arg(name):
            return argv[argv.index(name) + 1]

        run = runner_root / "20261207T000000Z-deadbeefcafe"
        run.mkdir(parents=True)
        (attempt / "cli.stdout.log").write_text("unrelated CLI output; not authoritative\n")
        (attempt / "cli.stderr.log").touch()
        n = int(arg("--worlds"))
        layout = arg("--unified-layout")
        release = layout == q.RELEASE_LAYOUT
        stance = dict(task="release" if release else "transfer", goal_family=arg("--stance-goal-family"),
                      distribution=arg("--stance-distribution"),
                      eval_bank=arg("--stance-eval-bank"))
        seed = (int(arg("--seed")) if "--seed" in argv else
                q.read(Path(source["path"]) / "manifest.json")["contracts"]["unified_worker"]["seed"])
        worker = dict(whole_body=stance, layout=layout, nworld=n, seed=seed)
        cfg = dict(operation="train" if training else "evaluate", seed=seed, nworld=n, whole_body=stance,
                   unified_layout=worker["layout"])
        identity = dict(q.pin_source(source), teacher_free=True)
        if source:
            cfg.update(checkpoint=source["path"], checkpoint_state_sha256=source["state_sha256"])
            if "--checkpoint-manifest-sha256" in argv:
                cfg["checkpoint_manifest_sha256"] = identity["manifest_sha256"] = arg("--checkpoint-manifest-sha256")
        elif not training:
            identity.update(mode="seeded_initial_policy", seed=seed)
        contracts = dict(unified_worker=worker, environment=dict(seed_sha256="1" * 64))
        preparation = dict(initial_state_admitted=True)
        if release:
            contracts["action"] = dict(id="release-v1", size=31, active=31)
            preparation["positive_action"] = [0.] * 31
            if self.bad_eval == "nonzero-feedback":
                preparation["positive_action"][30] = 1.

        def case_row(case_id, bank):
            return self.case_row(case_id, bank, stance, layout, release)

        counts = dict(training_interactions=0, optimizer_attempts=0, evaluation_interactions=0)
        result = dict(contracts=contracts, initial_checkpoint=identity, final_checkpoint=None, complete=True,
                      status="completed", teacher_free=True, counts=counts)
        if training:
            horizon = int(arg("--horizon"))
            batch = n * horizon
            worker["rollout_horizon"] = horizon
            requested = int(arg("--transitions"))
            cfg.update(rollout_horizon=horizon, max_transitions=requested, checkpoint_every=int(arg("--checkpoint-every")))
            self.configure(cfg, contracts)
            q.publish(run / "run.json", dict(config=cfg))
            catalog = [case_row(c, "train") for c in (1, 2)]
            q.publish(run / "environment.json", dict(contracts=contracts, preparation=dict(preparation,
                curriculum_report=dict(cases=catalog, initial_lane_cases=self.lanes([1, 2], n, seed), bank="train", layout=layout))))
            start = source["committed_decisions"] if source else 0
            delta = requested if self.train.startswith("complete") else 2 * batch
            counts["training_interactions"] = delta + (batch if self.train != "complete" else 0)
            result.update(complete=self.train not in ("partial_stop", "partial_crash"),
                          status="interrupted_checkpointed" if self.train == "partial_stop" else "completed",
                          cumulative_learner_counters=dict(environment_transitions=start + delta, rollouts=(start + delta) // batch),
                          fresh_learner_counter_deltas=dict(environment_transitions=delta))
            for committed in sorted({start + batch, start + delta}):
                cp = run / f"checkpoint-{committed // batch:010d}"
                cp.mkdir()
                (cp / "state.npz").write_bytes(f"fixture rollout {committed}".encode())
                q.publish(cp / "manifest.json", dict(schema="boulder_gpu_learner_v1", dynamics_state_saved=False,
                          resume_semantics="fresh_admitted_episode_resets_not_bit_exact_rollout", contracts=contracts,
                          curriculum=dict(teacher_free=True, initialization=identity),
                          external_cost_totals=counts, state_sha256=q.sha(cp / "state.npz"), **self.checkpoint_extra()))
                if committed == start + batch or self.train not in ("partial_crash", "complete_no_result"):
                    q.publish(run / "latest.json", dict(checkpoint=str(cp), state_sha256=q.sha(cp / "state.npz")))
            result["final_checkpoint"] = str(cp)
            # An uncommitted directory and interactions above the saved count cannot advance the budget.
            if self.train != "complete":
                (run / f"checkpoint-{(start + delta) // batch + 1:010d}").mkdir()
            if self.train in ("partial_crash", "complete_no_result"):
                return 1
            q.publish(run / "result.json", result)
            if self.train in ("partial_stop", "complete_stop"):
                self.stop = True
            return 0

        sampled = []
        if kind == "feedback":
            sampled = [dict(label="positive", mode="positive")]
        else:
            seeds = [int(x) for x in argv[argv.index("--seeds") + 1:argv.index("--random-seed")]]
            sampled = [dict(label=f"{mode}-{s}", mode=mode, seed=s) for mode in ("gaussian", "random") for s in seeds]
        cfg.update(profiles=sampled, **({"initial_policy": True} if source is None else {}))
        self.configure(cfg, contracts)
        q.publish(run / "run.json", dict(config=cfg))
        profiles = sampled if kind == "feedback" else [dict(label="mean", mode="mean"), *sampled]
        if self.bad_eval == "seed" and kind == "frozen":
            worker["seed"] += 1
        bank = stance["eval_bank"]
        case_ids = [1, 2] if bank == "train" else [11, 12]
        if self.bad_eval == "case-order" and kind == "frozen":
            case_ids.reverse()
        lanes = self.lanes(case_ids, n, seed)
        cases = [case_row(c, bank) for c in sorted(case_ids)]
        curriculum = dict(cases=cases, initial_lane_cases=lanes, bank=bank, layout=layout)
        q.publish(run / "environment.json", dict(contracts=contracts,
                  preparation=dict(preparation, curriculum_report=curriculum)))
        evaluations = []
        for profile in profiles:
            passed = (kind == "feedback" and self.feedback_passes) or (
                kind == "frozen" and self.frozen_passes and profile["mode"] != "random")
            rows = [dict(world=i, reset_case=c, failure=0, done=True, success=passed, terminated=passed,
                         decisions=1) for i, c in enumerate(lanes)]
            reset_cases = {str(c): dict(lanes=lanes.count(c), completed=lanes.count(c),
                success=lanes.count(c) if passed else 0, guard_failures=0) for c in case_ids}
            row = dict(profile=profile, checkpoint=identity, complete=True, stats_adaptation=False, optimizer_updates=0,
                       rows=rows, reset_cases=reset_cases, summary=dict(episodes=n, completed=n, failures=0,
                       successes=n if passed else 0, success_rate=float(passed)))
            if "seed" in profile:
                row["latent_std"] = [.12]
                if self.bad_eval == "sample-seed" and kind == "frozen":
                    row["profile"] = dict(profile, seed=999)
            evaluations.append(row)
            counts["evaluation_interactions"] += n
        q.publish(run / "evaluation.json", evaluations)
        q.publish(run / "result.json", dict(result, evaluations=evaluations, curriculum_report=curriculum))
        return 0


class QueueTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fake = FakeTrack()

    def invoke(self, *options):
        args = q.parse_args(["--queue-root", str(self.root), "--dev-worlds", "4", *options])
        with q.lock(self.root / ".queue.lock") as fd, contextlib.redirect_stdout(io.StringIO()):
            return q.Queue(args, fd, lambda: self.fake.stop, self.fake).run()

    def tier(self, tier="100k"):
        return self.root / "land_near" / tier

    def kinds(self):
        return [sp["kind"] for sp, _ in self.fake.calls]

    def budget(self, tier="100k"):
        return q.read(self.tier(tier) / "budget.json")

    def test_case_match_tolerates_only_measured_gap_jitter(self):
        case = dict(case_id=302, height_m=.0045, actual_gap_m=.0043)
        self.assertTrue(q.same_cases([case], [dict(case, actual_gap_m=.004301)]))
        self.assertFalse(q.same_cases([case], [dict(case, actual_gap_m=.00431)]))
        self.assertFalse(q.same_cases([case], [dict(case, height_m=.004501)]))

    def test_readiness_never_trains(self):
        self.assertEqual(self.invoke("--readiness-only"), 0)
        self.assertEqual(self.kinds(), ["feedback", "initial"])
        self.assertEqual(self.invoke("--readiness-only"), 0)
        self.assertEqual(self.kinds(), ["feedback", "initial"])

    def test_release_is_opt_in_and_uses_only_its_own_queue_root(self):
        self.assertEqual(self.invoke("--release", "--readiness-only"), 0)
        self.assertEqual(self.kinds(), ["feedback", "initial"])
        settings = q.read(self.root / "queue-manifest.json")
        self.assertEqual((settings["preset"], settings["layout"], settings["families"]),
                         ("unified_c_release_v1", "c_release_high_step", ["release_ready"]))
        with self.assertRaisesRegex(q.QueueError, "Pinned record changed"):
            self.invoke()
        self.assertEqual(self.invoke("--release"), 0)
        self.assertEqual(self.kinds(), ["feedback", "initial", "train", "frozen"])
        for spec, argv in self.fake.calls:
            self.assertEqual(spec["family"], "release_ready")
            self.assertEqual(argv[argv.index("--unified-layout") + 1], "c_release_high_step")
            bank = argv[argv.index("--stance-eval-bank") + 1]
            self.assertEqual(bank, "train" if spec["kind"] == "train" else "development")
        train, argv = self.fake.calls[-2]
        self.assertEqual(train["remaining_decisions"], 98_304)
        self.assertEqual(argv[argv.index("--preset") + 1], "unified_c_release_v1")
        self.assertNotIn("--initialize-from", argv)
        budget = q.read(self.root / "release_ready" / "100k" / "budget.json")
        self.assertEqual(self.fake.calls[-1][0]["source"], budget["checkpoint"])
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in (("--budget", "500k"), ("--include-land-approach",)):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    self.invoke("--release", *flags)
        self.assertEqual(len(self.fake.calls), 4)

    def test_release_all_zero_feedback_and_success_are_required(self):
        root = self.root
        for mode, error in (("nonzero-feedback", "all-zero action"), (None, "training blocked")):
            with self.subTest(mode=mode):
                self.root = root / str(mode)
                self.root.mkdir()
                self.fake = FakeTrack()
                self.fake.bad_eval = mode
                self.fake.feedback_passes = mode is not None
                with self.assertRaisesRegex(q.QueueError, error):
                    self.invoke("--release")
                self.assertEqual(self.kinds(), ["feedback"])

    def test_queue_rounds_and_never_reruns_completed_stages(self):
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.kinds(), ["feedback", "initial", "train", "frozen"])
        budget = self.budget()
        self.assertEqual((budget["requested_decisions"], budget["rounded_target_decisions"],
                          budget["committed_decisions"], budget["rounding_loss"]), (100000, 98304, 98304, 1696))
        frozen, argv = self.fake.calls[-1]
        self.assertEqual(frozen["source"], budget["checkpoint"])
        self.assertEqual(argv[argv.index("--checkpoint") + 1], frozen["source"]["path"])
        self.assertEqual(self.invoke("--runtime-s", "2200"), 0)
        self.assertEqual(len(self.fake.calls), 4)
        self.assertTrue((self.root / "queue.jsonl").is_file())

    def test_partial_graceful_stop_restarts_only_remaining_budget(self):
        self.fake.train = "partial_stop"
        self.assertEqual(self.invoke(), 130)
        self.assertEqual(self.kinds(), ["feedback", "initial", "train"])
        budget = self.budget()
        self.assertEqual(budget["budget_status"], "partial_budget_resume_needed")
        self.assertEqual(budget["committed_decisions"], 8192)
        self.fake.train, self.fake.stop = "complete", False
        self.assertEqual(self.invoke(), 0)
        resume, argv = self.fake.calls[-2]
        self.assertEqual(resume["source"], budget["checkpoint"])
        self.assertEqual(argv[argv.index("--resume") + 1], budget["checkpoint"]["path"])
        self.assertEqual(resume["remaining_decisions"], 90112)
        self.assertEqual(self.kinds(), ["feedback", "initial", "train", "train", "frozen"])

    def test_manifest_wins_over_stale_latest_and_missing_result(self):
        self.fake.train = "partial_crash"
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.budget()["committed_decisions"], 8192)
        self.fake.train = "complete_no_result"
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.kinds(), ["feedback", "initial", "train", "train", "frozen"])
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(len(self.fake.calls), 5)

    def test_claimed_completion_below_target_fails_closed(self):
        self.fake.train = "short_result"
        with self.assertRaisesRegex(q.QueueError, "claimed completion below budget"):
            self.invoke()
        self.assertEqual(self.kinds(), ["feedback", "initial", "train"])
        self.assertFalse((self.tier() / "completed.json").exists())

    def test_stop_at_full_commit_restarts_at_evaluation_not_training(self):
        self.fake.train = "complete_stop"
        self.assertEqual(self.invoke(), 130)
        self.assertEqual(self.budget()["budget_status"], "complete_rounded_budget")
        self.fake.stop = False
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.kinds(), ["feedback", "initial", "train", "frozen"])

    def test_no_train_when_feedback_fails(self):
        self.fake.feedback_passes = False
        with self.assertRaisesRegex(q.QueueError, "training blocked"):
            self.invoke("--include-land-approach")
        self.assertEqual(self.kinds(), ["feedback"])

    def test_opt_in_family_runs_as_a_separate_sequence(self):
        self.assertEqual(self.invoke("--include-land-approach"), 0)
        self.assertEqual(self.kinds(), ["feedback", "initial", "train", "frozen"] * 2)
        self.assertEqual([s["family"] for s, _ in self.fake.calls], ["land_near"] * 4 + ["land_approach"] * 4)

    def test_promotion_requires_prior_passing_development_and_is_cumulative(self):
        with self.assertRaisesRegex(q.QueueError, "No complete evaluation"):
            self.invoke("--budget", "500k")
        self.assertEqual(self.kinds(), [])
        self.assertEqual(self.invoke(), 0)
        with self.assertRaisesRegex(q.QueueError, "finish 500k"):
            self.invoke("--budget", "1M")
        self.assertEqual(self.invoke("--budget", "500k"), 0)
        spec, _ = self.fake.calls[-2]
        self.assertEqual(spec["remaining_decisions"], 499712 - 98304)
        self.assertEqual(spec["source"], self.budget()["checkpoint"])

    def test_no_promotion_on_tied_controls(self):
        self.fake.frozen_passes = False
        self.assertEqual(self.invoke(), 0)
        with self.assertRaisesRegex(q.QueueError, "did not pass .* promotion gate"):
            self.invoke("--budget", "500k")
        self.assertEqual(len(self.fake.calls), 4)

    def test_reject_seed_case_and_profile_drift(self):
        original = self.root
        for mode, error in [("seed", "reset seed"), ("case-order", "lane order"), ("sample-seed", "profile set")]:
            with self.subTest(mode=mode):
                self.root = original / mode
                self.root.mkdir()
                self.fake.bad_eval = mode
                with self.assertRaisesRegex(q.QueueError, error):
                    self.invoke()
                self.assertFalse((self.tier() / "completed.json").exists())

    def test_pin_corruption_and_plan_changes_fail_closed(self):
        self.assertEqual(self.invoke(), 0)
        with self.assertRaisesRegex(q.QueueError, "Pinned record changed"):
            self.invoke("--seed", "43")
        ckpt = Path(self.budget()["checkpoint"]["path"])
        (ckpt / "state.npz").write_bytes(b"not the pinned state")
        with self.assertRaisesRegex(q.QueueError, "Invalid committed checkpoint"):
            self.invoke()
        self.assertEqual(len(self.fake.calls), 4)

    def test_locks_survive_parent_close_and_block_orphan_recovery(self):
        path = self.root / ".queue.lock"
        with q.lock(path) as fd:
            child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                     stdin=subprocess.PIPE, pass_fds=(fd,))
        try:
            with self.assertRaisesRegex(q.QueueError, "still active"), q.lock(path):
                self.fail("lock unexpectedly acquired")
        finally:
            child.communicate(timeout=5)
        self.fake.train = "partial_crash"
        self.assertEqual(self.invoke(), 1)
        attempt = self.tier() / "train" / "000001"
        with q.lock(attempt / "cli" / ".account.lock"):
            with self.assertRaisesRegex(q.QueueError, "still active"):
                self.invoke()

    @unittest.skipUnless(hasattr(os, "pidfd_open"), "requires Linux pidfd")
    def test_real_stop_signal_only_after_worker_progress(self):
        output = self.root / "test-worker"
        output.mkdir()
        child = subprocess.Popen([sys.executable, "-c", "import signal; "
            "signal.signal(signal.SIGUSR1, lambda *_: exit(23)); print('ready', flush=True); signal.pause()",
            "scripts.local_gpu_worker", "--output", str(output)], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            self.assertFalse(q.request_worker_stop(self.root))
            (output / "progress.json").touch()
            self.assertFalse(q.request_worker_stop(output))
            self.assertTrue(q.request_worker_stop(self.root))
            self.assertEqual(child.wait(timeout=5), 23)
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGKILL)
            child.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
