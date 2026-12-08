import argparse
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_c_connected_queue as c
from scripts import run_c_transfer_queue as q
from test_c_transfer_queue import FakeTrack


MODEL = "c" * 64


class FakeConnected(FakeTrack):
    def configure(self, cfg, contracts):
        worker = contracts["unified_worker"]
        worker["model_sha256"] = MODEL
        if worker["layout"] == c.CONNECTED_LAYOUT:
            worker["whole_body"]["task"] = "connected"
            contracts.update(action=dict(id="connected_action", size=40, active=40),
                             observation=dict(id="connected_obs", size=200))

    def case_row(self, case_id, bank, stance, layout, release):
        return dict(case_id=case_id, split=bank, layout=layout, family=stance["goal_family"], admitted=True,
                    moving_limb="lf" if case_id % 2 else "rf", goal_id=f"goal-{case_id}")

    def lanes(self, cases, n, seed):
        return [cases[(i + seed % 2) % 2] for i in range(n)]

    def checkpoint_extra(self):
        return {"config": {"mode": "scratch"}}

    def archive(self):
        stance = dict(task="release", goal_family=c.RELEASE_FAMILY, distribution="fixed", eval_bank="train")
        common = dict(unified_layout=q.RELEASE_LAYOUT, seed=42, whole_body=stance)
        cfg = dict(common, operation="train", nworld=c.WORLDS, rollout_horizon=c.HORIZON,
                   max_transitions=c.TARGETS["replicate"], checkpoint_every=c.CHECKPOINT_EVERY)
        banks = {}
        for bank, ids in (("train", (1, 2)), ("development", (11, 12))):
            worker = dict(layout=q.RELEASE_LAYOUT, whole_body=dict(stance, eval_bank=bank), model_sha256=MODEL)
            contracts = dict(unified_worker=worker, environment=dict(seed_sha256="1" * 64),
                             action=dict(id="release-v1", size=31, active=31))
            cases = [self.case_row(i, bank, stance, q.RELEASE_LAYOUT, True) for i in ids]
            banks[bank] = dict(contracts=contracts, preparation=dict(curriculum_report=dict(cases=cases)))
        return dict(seed=42, train_config=cfg, learner_config={"mode": "scratch"}, environments=banks, pins={},
                    credibility={"model_sha256": MODEL}, implementation={p: q.sha(q.REPO / p) for p in c.RELEASE_FILES})

    def readiness(self, route):
        carrier = dict(preset=c.CONNECTED_PRESET, layout=c.CONNECTED_LAYOUT, task="connected", family="connected",
                       distribution="mixed" if route == "mixed-connected" else "fixed", model_sha256=MODEL,
                       action=dict(id="connected_action", size=40, active=40), observation=dict(id="connected_obs", size=200))
        banks = {}
        for bank, ids in (("train", (1, 2)), ("development", (11, 12))):
            cases = [self.case_row(i, bank, {"goal_family": "connected"}, c.CONNECTED_LAYOUT, False) for i in ids]
            common = dict(complete=True, guard_failures=0, phase_resets=0, full_reference_n=85, initial_source_n=82)
            positive = dict(common, success=True, source_separated=True, separated_dwell_s=.2, source_gap_m=.002,
                            source_normal_n=0, source_manifolds=0, destination_normal_n=90, destination_dwell_s=1.)
            hold = dict(common, success=False, source_separated=False, source_normal_n=80, source_manifolds=1,
                        destination_normal_n=0, destination_dwell_s=0)
            banks[bank] = dict(cases=cases, positive=[dict(positive, case_id=i) for i in ids],
                               hold=[dict(hold, case_id=i) for i in ids])
        return dict(schema=1, route=route, backend="warp", training_interactions=0, optimizer_updates=0, carrier=carrier,
                     implementation={p: q.sha(q.REPO / p) for p in (*c.SOURCE_FILES,*c.CONNECTED_FILES)}, banks=banks)


class ConnectedQueueTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeConnected()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.readiness = self.base / "readiness"
        self.readiness.mkdir()
        stub = patch.object(c, "release_archive", self.fake.archive)
        stub.start()
        self.addCleanup(stub.stop)

    def queue(self, route="replicate", seed=43, readiness_only=False):
        root = self.base / route / f"seed-{seed}"
        args = argparse.Namespace(route=route, queue_root=root, seed=seed, runtime_s=5,
                                  readiness_dir=self.readiness, readiness_only=readiness_only)
        queue = c.ConnectedQueue(args, None, lambda: self.fake.stop, execute=self.fake)
        root.mkdir(parents=True, exist_ok=True)
        if queue.archive:
            queue.scratch_config = dict(queue.archive["train_config"], seed=seed)
        else:
            queue.scratch_config = dict(operation="train", seed=seed, nworld=c.WORLDS, unified_layout=c.CONNECTED_LAYOUT,
                                        whole_body=dict(task="connected", distribution=queue.distribution,
                                                        eval_bank="train", goal_family="connected"),
                                        rollout_horizon=c.HORIZON, max_transitions=c.TARGETS[route],
                                        checkpoint_every=c.CHECKPOINT_EVERY)
        return queue

    def run_fake(self, **kwargs):
        queue = self.queue(**kwargs)
        with q.lock(queue.root / ".queue.lock") as queue.lock_fd, contextlib.redirect_stdout(io.StringIO()):
            return queue.run(), queue.root

    def command(self, *args):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = c.main(["--seed", "43", "--queue-root", str(self.base / "out"),
                           "--readiness-dir", str(self.readiness), *args])
        return code, err.getvalue()

    def test_readiness_reuse_and_independent_scratch_seeds(self):
        self.assertEqual(self.run_fake(readiness_only=True)[0], 0)
        self.assertEqual([s["kind"] for s, _ in self.fake.calls], ["feedback", "feedback", "initial"])
        for seed in (43, 44):
            result, root = self.run_fake(seed=seed)
            self.assertEqual(result, 0)
            train, argv = self.fake.calls[-2]
            self.assertIsNone(train["source"])
            self.assertEqual(train["remaining_decisions"], 32768)
            self.assertEqual(argv[argv.index("--seed") + 1], str(seed))
            self.assertNotIn("--resume", argv)
            self.assertNotIn("--initialize-from", argv)
            self.assertEqual(q.read(root / "budget.json")["checkpoint"], self.fake.calls[-1][0]["source"])
            self.assertNotIn("eligible", q.read(root / "completed.json")["development_comparison"])
            n = len(self.fake.calls)
            self.assertEqual(self.run_fake(seed=seed)[0], 0)
            self.assertEqual(len(self.fake.calls), n)
        with self.assertRaisesRegex(q.QueueError, "archived seed"):
            self.run_fake(seed=42)

    def test_stop_resumes_only_remaining_cap_and_rejects_tampered_checkpoint(self):
        self.fake.train = "partial_stop"
        result, root = self.run_fake()
        self.assertEqual(result, 130)
        part = q.read(root / "budget.json")
        self.assertEqual(part["committed_decisions"], 16384)
        self.assertFalse((root / "frozen-dev").exists())
        self.fake.train, self.fake.stop = "complete", False
        self.assertEqual(self.run_fake()[0], 0)
        train, argv = self.fake.calls[-2]
        self.assertEqual(train["source"], part["checkpoint"])
        self.assertEqual(train["remaining_decisions"], 16384)
        self.assertEqual(argv[argv.index("--resume") + 1], part["checkpoint"]["path"])
        (Path(part["checkpoint"]["path"]) / "state.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(q.QueueError, "Invalid committed checkpoint"):
            self.run_fake()

    def test_larger_routes_are_separate_and_pinned(self):
        for route, cap in (("improved-release", 98304), ("mixed-connected", 524288)):
            with self.subTest(route=route):
                file = self.readiness / c.RECEIPTS[route]
                report = self.fake.readiness(route)
                q.publish(file, report)
                result, root = self.run_fake(route=route)
                self.assertEqual(result, 0)
                self.assertEqual(self.fake.calls[-2][0]["remaining_decisions"], cap)
                self.assertIsNone(self.fake.calls[-2][0]["source"])
                self.assertEqual(q.read(root / "budget.json")["committed_decisions"], cap)
                self.assertEqual(len(self.fake.calls), 5 if route == "improved-release" else 10)
                report["notes"] = "changed after sealing"
                q.publish(file, report)
                with self.assertRaisesRegex(q.QueueError, "Pinned record changed"):
                    self.run_fake(route=route)

    def test_receipt_failures_block_before_output_creation(self):
        route = "mixed-connected"
        path = self.readiness / c.RECEIPTS[route]
        args = ("--route", route, "--run")
        self.assertIn("Missing or unsafe", self.command(*args)[1])
        for field, value, error in (("phase_resets", 1, "clean continuous"),
                                    ("destination_dwell_s", .19, "loaded destination"),
                                    ("source_normal_n", .001, "physical source"),
                                    ("full_reference_n", True, "finite physical")):
            report = self.fake.readiness(route)
            report["banks"]["train"]["positive"][0][field] = value
            q.publish(path, report)
            self.assertIn(error, self.command(*args)[1])
        report = self.fake.readiness(route)
        report["banks"]["development"]["hold"].reverse()
        q.publish(path, report)
        self.assertIn("cover each case exactly once", self.command(*args)[1])
        path.write_text('{"schema":1,"schema":1}')
        self.assertIn("Duplicate JSON field", self.command(*args)[1])
        self.assertFalse((self.base / "out").exists())

    def test_valid_receipt_cannot_substitute_for_carrier_or_live_model(self):
        from scripts import train_track_a

        route = "improved-release"
        file = self.readiness / c.RECEIPTS[route]
        report = self.fake.readiness(route)
        q.publish(file, report)
        with patch.object(train_track_a, "PRESETS", {}):
            self.assertIn("is not registered", self.command("--route", route, "--run")[1])
        self.assertFalse((self.base / "out").exists())
        report["carrier"]["model_sha256"] = "f" * 64
        q.publish(file, report)
        with self.assertRaisesRegex(q.QueueError, "model or ABI differs"):
            self.run_fake(route=route)
        self.assertEqual([s["kind"] for s, _ in self.fake.calls], ["feedback"])

    def test_archive_and_output_links_block_before_writing(self):
        archive = self.base / "archive"
        archive.mkdir()
        root = self.base / "out" / "replicate"
        root.mkdir(parents=True)
        seed_root = root / "seed-43"
        seed_root.symlink_to(archive, target_is_directory=True)
        with patch.object(c, "ARCHIVE", archive):
            self.assertIn("symlink", self.command("--run")[1])
            self.assertIn("overlaps", self.command("--queue-root", str(archive), "--run")[1])
            self.assertEqual(list(archive.iterdir()), [])
        seed_root.unlink()
        seed_root.mkdir()
        (seed_root / "queue.jsonl").symlink_to(archive / "queue.jsonl")
        self.assertIn("Unsafe queue artifact", self.command("--run")[1])
        self.assertFalse((archive / "queue.jsonl").exists())
