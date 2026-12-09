import argparse
import contextlib
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_c_connected_queue as c
from scripts import run_c_transfer_queue as q
from scripts import c_connected_evidence as e
from scripts import seal_c_connected_readiness as sealer
from scripts import train_track_a
from test_c_transfer_queue import FakeTrack


_REAL_RELEASE_ARCHIVE = c.release_archive


MODEL_XML = b"<mujoco/>"
MODEL = sha256(MODEL_XML).hexdigest()
RUNTIME = dict(python="test python", packages={p: "test version" for p in e.PACKAGES})


class FakeConnected(FakeTrack):
    def __init__(self):
        super().__init__()
        self.model = MODEL
        self.model_xml = MODEL_XML
        self.live_metrics = {}
        self.live_runtime = RUNTIME
        self.missing_measurement_schema = False
        self.missing_live_abort = False
        self.live_normalization = dict(e.NORMALIZATION)
        self.live_acceptance = e.PHYSICAL_ACCEPTANCE
        self.live_observation = dict(e.OBSERVATION)
        self.bad_cap = False

    def configure(self, cfg, contracts):
        worker = contracts["unified_worker"]
        worker["model_sha256"] = self.model
        if worker["layout"] == c.CONNECTED_LAYOUT:
            worker["whole_body"]["task"] = e.CORE_TASK
            worker["variant"] = cfg["unified_variant"] = "directional-v1"
            cfg["task"] = e.CORE_TASK
            contracts.update(action=dict(e.ACTION), observation=self.live_observation, normalization=self.live_normalization)
            contracts["environment"].update(backend="mjx-warp", clearance_control=True,
                physical_acceptance=self.live_acceptance,
                connected=worker["whole_body"]["goal_family"] == "connected")
            if not self.missing_measurement_schema:
                contracts["environment"]["measurement_schema"] = e.MEASUREMENT_SCHEMA

    def __call__(self, argv, attempt, run_root, *args):
        code = super().__call__(argv, attempt, run_root, *args)
        run, = (p for p in run_root.iterdir() if p.is_dir())
        (run / "model.xml").write_bytes(self.model_xml)
        record = q.read(run / "run.json")
        spec, _ = self.calls[-1]
        core = record["config"]["unified_layout"] == c.CONNECTED_LAYOUT
        if spec["kind"] == "train" and core:
            record["config"] = train_track_a.build_worker_config(train_track_a.build_parser().parse_args(argv[3:]))
        if spec["kind"] == "train" and self.bad_cap:
            record["config"]["max_transitions"] = float(record["config"]["max_transitions"])
        record.update(source=dict(sha256=e.project_sources(q.REPO)), python=self.live_runtime["python"],
                      dependencies=self.live_runtime["packages"])
        q.publish(run / "run.json", record)
        if spec["kind"] == "feedback" and core:
            env = q.read(run / "environment.json")
            env["preparation"]["positive_action"] = [0.] * 40
            q.publish(run / "environment.json", env)
            result = q.read(run / "result.json")
            for i, row in enumerate(result["evaluations"][0]["rows"]):
                metrics = self.metrics(spec["family"] == "connected", True)
                if i == 0:  # One bad lane must not be hidden by the per-case summary.
                    metrics.update(self.live_metrics)
                row.update(episode_metrics=metrics, simulated_seconds=6.2)
                if not self.missing_live_abort:
                    row["operational_abort"] = False
            q.publish(run / "result.json", result)
            q.publish(run / "evaluation.json", result["evaluations"])
        return code

    def case_row(self, case_id, bank, stance, layout, release):
        return dict(case_id=case_id, split=bank, layout=layout, family=stance["goal_family"], admitted=True,
                    moving_limb="lf" if case_id % 2 else "rf", goal_id=f"goal-{case_id}")

    def lanes(self, cases, n, seed):
        return [cases[(i + seed % 2) % 2] for i in range(n)]

    def checkpoint_extra(self):
        cfg = {"mode": "scratch"}
        if c.CONNECTED_LAYOUT in self.calls[-1][1]:
            cfg["normalization"] = e.NORMALIZATION["id"]
        return {"config": cfg}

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
        return dict(seed=42, train_config=cfg, learner_config={"mode": "scratch"}, environments=banks, pins={}, runtime=RUNTIME,
                    credibility={"model_sha256": MODEL}, implementation={p: q.sha(q.REPO / p) for p in c.RELEASE_FILES})

    @staticmethod
    def metrics(connected, positive):
        landing = connected and positive
        return dict(phase_resets=0, full_reference_n=85, initial_source_n=82,
                    source_separated=int(positive), source_gap_m=.002 if positive else -.0001,
                    separated_dwell_s=.2 if positive else 0., source_normal_n=0 if positive else 80,
                    source_manifolds=0 if positive else 1, destination_normal_n=90 if landing else 0,
                    destination_dwell_s=1. if landing else 0., destination_loaded_latch=int(landing),
                    evaluated_phase=4 if landing else 1 if positive else 0, peak_touch_closing_mps=.007 if landing else 0.)

    def report(self, route, bank, model=MODEL):
        carrier = e.carrier_for(route, model)
        ids = (1, 2) if bank == "train" else (11, 12)
        cases = [self.case_row(i, bank, {"goal_family": carrier["family"]}, c.CONNECTED_LAYOUT, False) for i in ids]
        episodes = []
        for positive in (True, False):
            action = [0.] * 40
            action[30] = 0. if positive else -1.
            for i in ids:
                episodes.append(dict(case=i, mode="feedback" if positive else "hold", action=action,
                    done=True, operational_abort=False, success=positive, terminated=positive, failure=0,
                    elapsed_s=6.2 if positive else 8.3, metrics=self.metrics(route == "connected-pilot", positive)))
        admission = dict(bank=bank, layout=c.CONNECTED_LAYOUT, family=carrier["family"], distribution="fixed",
                         model_sha256=model, cases=cases)
        return dict(schema=sealer.REPORT_SCHEMA, measurement_schema=e.MEASUREMENT_SCHEMA,
                    backend="warp", route=route, training_interactions=0, optimizer_updates=0,
                    implementation=e.project_sources(q.REPO), runtime=RUNTIME, carrier=carrier, admission=admission,
                    clearance_control=True, return_attempt=None, episodes=episodes)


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
        stub = patch.object(e, "runtime_versions", return_value=RUNTIME)
        stub.start()
        self.addCleanup(stub.stop)

    def bundle(self, route, edit=None, *, cap=None):
        paths = [self.readiness / f"{route}-{bank}.json" for bank in c.BANKS]
        for bank, path in zip(c.BANKS, paths, strict=True):
            report = self.fake.report(route, bank)
            if edit is not None:
                edit(report, bank)
            q.publish(path, report)
        evidence = {bank: dict(path=p.name, sha256=q.sha(p)) for bank, p in zip(c.BANKS, paths, strict=True)}
        handoff = self.readiness / f"{route}-handoff.json"
        q.publish(handoff, dict(schema=sealer.HANDOFF_SCHEMA, route=route, evidence=evidence,
                               max_transitions=e.TARGETS[route] if cap is None else cap,
                               measurement_schema=e.MEASUREMENT_SCHEMA))
        receipt = self.readiness / c.RECEIPTS[route]
        return (*paths, receipt, route), handoff

    def seal(self, route, **kwargs):
        args, handoff = self.bundle(route, **kwargs)
        return sealer.seal(*args, handoff=handoff)

    def queue(self, route="replicate", seed=43, readiness_only=False):
        root = self.base / route / f"seed-{seed}"
        args = argparse.Namespace(route=route, queue_root=root, seed=seed, runtime_s=5,
                                  readiness_dir=self.readiness, readiness_only=readiness_only)
        queue = c.ConnectedQueue(args, None, lambda: self.fake.stop, execute=self.fake)
        root.mkdir(parents=True, exist_ok=True)
        if queue.archive:
            queue.scratch_config = dict(queue.archive["train_config"], seed=seed)
        else:
            queue.check_cli()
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
            self.assertIn("historical_release_whole_pipeline", q.read(root / "queue-manifest.json")["protocol"])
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

    def test_core_contract_matches_current_policy_abi(self):
        from boulder_v1.c_contact_acceptance import VERSION
        from boulder_v1.gpu_learning import frozen_identity_contract

        self.assertEqual(e.PHYSICAL_ACCEPTANCE, VERSION)
        self.assertEqual(e.NORMALIZATION, frozen_identity_contract(e.OBSERVATION["size"]))

    def test_corrected_routes_are_separate_and_pinned(self):
        for route, cap in (("improved-release", 98304), ("connected-pilot", 32768)):
            with self.subTest(route=route):
                receipt = self.seal(route)
                self.assertEqual(self.command("--route", route), (0, ""))  # Real Track A config, no dispatch.
                result, root = self.run_fake(route=route)
                self.assertEqual(result, 0)
                self.assertEqual(self.fake.calls[-2][0]["remaining_decisions"], cap)
                self.assertIsNone(self.fake.calls[-2][0]["source"])
                manifest = q.read(root / "queue-manifest.json")
                self.assertEqual(manifest["preset"], "unified_c_core_connected_v1")
                self.assertEqual(manifest["task"], "core_connected")
                self.assertEqual(manifest["distribution"], "fixed")
                self.assertEqual(q.read(root / "budget.json")["committed_decisions"], cap)
                self.assertEqual(len(self.fake.calls), 5 if route == "improved-release" else 10)
                self.assertEqual(q.read(root / "feedback-train" / "completed.json")["physical_feedback"]["passed"], 24)
                file = self.readiness / c.RECEIPTS[route]
                file.write_text(json.dumps(receipt))  # Same parsed data, different bytes.
                with self.assertRaisesRegex(q.QueueError, "Pinned record changed"):
                    self.run_fake(route=route)

    def test_core_resume_and_frozen_eval_use_both_checkpoint_pins(self):
        route = "connected-pilot"
        self.seal(route)
        self.fake.train = "partial_stop"
        code, root = self.run_fake(route=route)
        self.assertEqual(code, 130)
        source = q.read(root / "budget.json")["checkpoint"]
        self.fake.train, self.fake.stop = "complete", False
        self.assertEqual(self.run_fake(route=route)[0], 0)
        (train, train_argv), (frozen, eval_argv) = self.fake.calls[-2:]
        self.assertEqual(train["source"], source)
        self.assertEqual(train["remaining_decisions"], 16384)
        self.assertEqual(frozen["source"], q.read(root / "budget.json")["checkpoint"])
        for spec, argv in ((train, train_argv), (frozen, eval_argv)):
            for name in ("state", "manifest"):
                self.assertEqual(argv[argv.index(f"--checkpoint-{name}-sha256") + 1], spec["source"][f"{name}_sha256"])

    def test_mixed_route_is_blocked_in_every_mode_even_with_a_receipt(self):
        route = "mixed-connected"
        path = self.readiness / "mixed-connected-readiness.json"
        path.write_text('{"schema":2,"max_transitions":524288}')
        for mode in ((), ("--run",), ("--readiness-only",)):
            self.assertIn("524288-decision mixed-connected route is blocked", self.command("--route", route, *mode)[1])
        with self.assertRaisesRegex(q.QueueError, "524288"):
            self.queue(route)
        with self.assertRaisesRegex(q.QueueError, "524288"):
            sealer.seal(path, path, path, route, handoff=path)
        self.assertFalse((self.base / "out").exists())

    def test_receipt_failures_block_before_output_creation(self):
        route = "connected-pilot"
        path = self.readiness / c.RECEIPTS[route]
        args = ("--route", route, "--run")
        self.assertIn("Missing or unsafe", self.command(*args)[1])
        q.publish(path, {"schema": 1})
        self.assertIn("historical only", self.command(*args)[1])
        q.publish(path, {"schema": 2, "route": route})
        self.assertIn("reports or handoff", self.command(*args)[1])
        path.write_text('{"schema":2,"schema":2}')
        self.assertIn("Duplicate JSON field", self.command(*args)[1])
        path.unlink()
        receipt = self.seal(route)
        for bad in (dict(receipt, max_transitions=32769), dict(receipt, max_transitions=32768.0),
                    dict(receipt, carrier=dict(receipt["carrier"], family="improved_release"))):
            q.publish(path, bad)
            self.assertIn("differs from the linked reports", self.command(*args)[1])
        receipt["banks"]["train"]["positive"][0]["destination_normal_n"] = 105
        q.publish(path, receipt)
        self.assertIn("differs from the linked reports", self.command(*args)[1])
        self.assertFalse((self.base / "out").exists())

    def test_core_preset_alone_opens_no_conditional_route(self):
        self.assertIn(e.CONNECTED_PRESET, train_track_a.PRESETS)
        with patch.object(c, "isolated_cli", side_effect=AssertionError("no dispatch without receipts")):
            for route in e.FAMILIES:
                for mode in ((), ("--readiness-only",), ("--run",)):
                    code, error = self.command("--route", route, *mode)
                    self.assertEqual(code, 1)
                    self.assertIn("Missing or unsafe", error)
        self.assertFalse((self.base / "out").exists())

    def test_queue_reopens_reports_and_handoff_without_trusting_the_summary(self):
        route = "connected-pilot"
        receipt = self.seal(route)
        path = self.readiness / c.RECEIPTS[route]
        train = self.readiness / receipt["evidence"]["train"]["path"]
        args = ("--route", route, "--run")
        report = q.read(train)
        train.unlink()
        self.assertIn("Missing or unsafe", self.command(*args)[1])
        q.publish(train, dict(report, added="valid JSON with changed bytes"))
        self.assertIn("Evidence digest mismatch", self.command(*args)[1])
        (self.readiness / receipt["handoff"]["path"]).unlink()
        self.assertIn("Missing or unsafe", self.command(*args)[1])
        # Even internally consistent new digests do not make a wrong report valid.
        for edit, message in ((lambda r: r["admission"].update(family="improved_release"), "family"),
                              (lambda r: r["episodes"][0]["metrics"].update(destination_dwell_s=.99), "loaded destination")):
            with self.subTest(message=message):
                _, handoff = self.bundle(route, lambda r, _: edit(r))
                fresh = q.read(handoff)
                q.publish(path, dict(receipt, evidence=fresh["evidence"], handoff=dict(path=handoff.name, sha256=q.sha(handoff))))
                self.assertIn(message, self.command(*args)[1])
        self.assertFalse((self.base / "out").exists())

    def test_sealer_rejects_unqualified_reports_and_does_not_overwrite(self):
        route = "connected-pilot"
        for edit, message in (
            (lambda r: r.pop("measurement_schema"), "not corrected"),
            (lambda r: r["carrier"].update(preset="unified_c_connected_v1", task="connected"), "core carrier"),
            (lambda r: r["carrier"]["observation"].update(id="c_contact_aware_transfer_obs_v1"), "core carrier"),
            (lambda r: r["carrier"].pop("physical_acceptance"), "core carrier"),
            (lambda r: r["carrier"]["normalization"].update(stats_sha256="0" * 64), "core carrier"),
            (lambda r: r["episodes"][0].update(done=False), "complete"),
            (lambda r: r["episodes"][0].update(failure=False), "failure code"),
            (lambda r: r["episodes"][0]["metrics"].update(phase_resets=.1), "continuous"),
            (lambda r: r["episodes"][0]["metrics"].update(full_reference_n=True), "finite physical"),
            (lambda r: r["episodes"][0]["metrics"].update(source_normal_n=.001), "physical source"),
            (lambda r: r["episodes"][0]["metrics"].pop("destination_loaded_latch"), "core physical measurements"),
            (lambda r: r["episodes"][0]["metrics"].update(destination_loaded_latch=0), "destination latch"),
            (lambda r: r["episodes"][0]["metrics"].update(peak_touch_closing_mps=.011), "touch speed"),
            (lambda r: r["episodes"][2]["metrics"].update(evaluated_phase=4), "terminal phase"),
            (lambda r: r["episodes"][2].update(action=[0.] * 40), "controller action"),
            (lambda r: r["episodes"][2].update(elapsed_s=.1), "hold horizon"),
            (lambda r: r["episodes"].reverse(), "order or case coverage"),
            (lambda r: r["episodes"].append(dict(r["episodes"][0], mode="strategy")), "exactly one"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(q.QueueError, message):
                self.seal(route, edit=lambda r, _: edit(r))
        with self.assertRaisesRegex(q.QueueError, "exact budget"):
            self.seal(route, cap=524288)
        path = self.readiness / c.RECEIPTS[route]
        self.assertFalse(path.exists())
        document = self.seal(route)
        with self.assertRaises(FileExistsError):
            self.seal(route)
        self.assertEqual(q.read(path), document)

    def test_sources_runtime_and_links_are_pinned(self):
        route = "connected-pilot"
        receipt = self.seal(route)
        self.assertIn("src/boulder_v1/unified_gpu.py", receipt["implementation"])
        self.assertIn("src/boulder_v1/c_release_env.py", receipt["implementation"])
        args = ("--route", route, "--run")
        changed = dict(receipt["implementation"], **{"src/boulder_v1/unified_gpu.py": "f" * 64})
        with patch.object(e, "project_sources", return_value=changed):
            self.assertIn("not corrected", self.command(*args)[1])
        with patch.object(e, "runtime_versions", return_value=dict(RUNTIME, python="changed")):
            self.assertIn("not corrected", self.command(*args)[1])
        train = self.readiness / receipt["evidence"]["train"]["path"]
        real = train.rename(train.with_suffix(".real"))
        train.symlink_to(real)
        self.assertIn("Missing or unsafe", self.command(*args)[1])

    def test_whole_source_inventory_sees_actual_added_modified_and_deleted_bytes(self):
        repo = self.base / "repo"
        for name in ("src", "scripts", "configs"):
            (repo / name).mkdir(parents=True)
        script = repo / "src" / "base.py"
        script.write_text("x = 0\n")
        first = e.project_sources(repo)
        script.write_text("x = 1\n")
        self.assertNotEqual(first, e.project_sources(repo))
        untracked = repo / "scripts" / "helper.py"
        untracked.write_text("y = 2\n")
        self.assertIn("scripts/helper.py", e.project_sources(repo))
        script.unlink()
        self.assertNotIn("src/base.py", e.project_sources(repo))

    def test_existing_legacy_queue_root_is_not_rewritten(self):
        queue = self.queue()
        path = queue.root / "queue-manifest.json"
        path.write_text('{"schema":"c-connected-queue-v1"}\n')
        with self.assertRaisesRegex(q.QueueError, "cannot be upgraded in place"):
            self.run_fake()
        self.assertEqual(path.read_text(), '{"schema":"c-connected-queue-v1"}\n')
        self.assertEqual(self.fake.calls, [])

    def test_revalidation_detects_changes_after_preflight(self):
        route = "connected-pilot"
        receipt = self.seal(route)
        queue = self.queue(route)
        link = self.readiness / receipt["evidence"]["development"]["path"]
        link.write_bytes(link.read_bytes() + b"\n")
        with self.assertRaisesRegex(q.QueueError, "Evidence digest mismatch"):
            queue.run()
        self.assertEqual(self.fake.calls, [])
        self.assertFalse((queue.root / "queue-manifest.json").exists())

    def test_valid_receipt_cannot_substitute_for_carrier_or_live_model(self):
        route = "improved-release"
        self.seal(route)
        with patch.object(train_track_a, "PRESETS", {}):
            self.assertIn("is not registered", self.command("--route", route, "--run")[1])
        self.assertFalse((self.base / "out").exists())
        self.fake.model = "f" * 64
        with self.assertRaisesRegex(q.QueueError, "model or ABI differs"):
            self.run_fake(route=route)
        self.assertEqual([s["kind"] for s, _ in self.fake.calls], ["feedback"])

    def test_live_core_contract_and_corrected_rows_are_required(self):
        route = "connected-pilot"
        self.seal(route)
        for seed, attr, changed, match in (
            (43, "live_observation", dict(e.OBSERVATION, id="c_contact_aware_transfer_obs_v1"), "model or ABI"),
            (44, "live_acceptance", None, "Live core acceptance"),
            (45, "live_normalization", dict(e.NORMALIZATION, stats_sha256="f" * 64), "frozen identity"),
            (46, "live_metrics", {"evaluated_phase": 3}, "terminal phase"),
            (47, "missing_live_abort", True, "guard-clean"),
            (48, "feedback_passes", False, "guard-clean"),
        ):
            with self.subTest(match=match), patch.object(self.fake, attr, changed):
                with self.assertRaisesRegex(q.QueueError, match):
                    self.run_fake(route=route, seed=seed)
                root = self.base / route / f"seed-{seed}"
                for path in ("feedback-train/completed.json", "plan.json", "train", "budget.json"):
                    self.assertFalse((root / path).exists())
        self.assertEqual([s["kind"] for s, _ in self.fake.calls], ["feedback"] * 6)

    def test_live_gate_rejects_worker_and_each_lane_before_training(self):
        route = "connected-pilot"
        self.seal(route)
        for seed, updates, match in (
            (43, dict(live_metrics={"destination_dwell_s": .99}), "loaded destination"),
            (44, dict(live_metrics={"source_manifolds": 1}), "physical source"),
            (45, dict(live_metrics={"initial_source_n": 101}), "comparable source"),
            (46, dict(live_metrics={}, missing_measurement_schema=True), "corrected Warp physical handoff"),
            (47, dict(missing_measurement_schema=False, live_runtime=dict(RUNTIME, python="mismatch")), "Runner runtime"),
            (48, dict(live_runtime=RUNTIME, model_xml=b"<different/>"), "model or ABI differs"),
        ):
            with self.subTest(seed=seed):
                for key, value in updates.items():
                    setattr(self.fake, key, value)
                with self.assertRaisesRegex(q.QueueError, match):
                    self.run_fake(route=route, seed=seed)
                root = self.base / route / f"seed-{seed}"
                self.assertFalse((root / "feedback-train" / "completed.json").exists())
                self.assertFalse((root / "train").exists())
        self.assertEqual([s["kind"] for s, _ in self.fake.calls], ["feedback"] * 6)

    def test_training_budget_requires_exact_integer_and_remaining_batch(self):
        queue = self.queue()
        spec = queue.spec(queue.family_name, "train", remaining=524288)
        with self.assertRaisesRegex(q.QueueError, "exact remaining route budget"):
            queue.launch(queue.root, spec)
        with self.assertRaisesRegex(q.QueueError, "verified feedback and baseline"):
            queue.launch(queue.root, dict(spec, remaining_decisions=32768))
        self.assertEqual(self.fake.calls, [])
        self.fake.bad_cap = True
        with self.assertRaisesRegex(q.QueueError, "Invalid worker max_transitions"):
            self.run_fake()
        self.assertFalse((queue.root / "completed.json").exists())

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

    def test_relocated_release_archive_resolves_recorded_paths_and_verifies_digests(self):
        archive = self.base / "relocated-c-release"
        queue_root = archive / c.ARCHIVE_QUEUE
        stage_root = queue_root / c.ARCHIVE_STAGE
        train_run_dir = stage_root / "train/000001/cli/run-train"
        ckpt_dir = train_run_dir / "checkpoint-0000000004"
        ckpt_dir.mkdir(parents=True)
        foreign = "/nonexistent/host/boulder_prototype-c-release"

        state_path = ckpt_dir / "state.npz"
        state_path.write_bytes(b"synthetic-state-bytes")
        state_sha = q.sha(state_path)
        manifest_path = ckpt_dir / "manifest.json"
        q.publish(manifest_path, {"config": {"mode": "scratch"}, "state_sha256": state_sha})
        manifest_sha = q.sha(manifest_path)

        train_run_path = train_run_dir / "run.json"
        q.publish(train_run_path, {
            "config": {"seed": 42, "max_transitions": c.TARGETS["replicate"]},
            "python": RUNTIME["python"],
            "dependencies": RUNTIME["packages"],
            "source": {"sha256": {p: q.sha(q.REPO / p) for p in c.RELEASE_FILES}},
        })
        train_env_path = train_run_dir / "environment.json"
        q.publish(train_env_path, {"contracts": {"kind": "train"}})

        pin = {
            "path": f"{foreign}/{ckpt_dir.relative_to(archive).as_posix()}",
            "committed_decisions": c.TARGETS["replicate"],
            "manifest_sha256": manifest_sha,
            "state_sha256": state_sha,
        }
        commits_path = stage_root / "train/000001/commits.json"
        q.publish(commits_path, {
            "checkpoints": [pin],
            "run_sha256": q.sha(train_run_path),
            "environment_sha256": q.sha(train_env_path),
        })

        eval_entries = {}
        for kind in ("feedback", "initial", "frozen"):
            run_dir = stage_root / f"eval-{kind}"
            run_dir.mkdir(parents=True)
            rec = {"run": f"{foreign}/{run_dir.relative_to(archive).as_posix()}"}
            for name in ("run", "environment", "result", "evaluation"):
                p = run_dir / f"{name}.json"
                q.publish(p, {"kind": kind, "name": name})
                rec[f"{name}_sha256"] = q.sha(p)
            eval_entries[kind] = rec

        completed_path = stage_root / "completed.json"
        q.publish(completed_path, {"budget": {"checkpoint": pin}, **eval_entries})

        ev_dir = archive / "outputs/c-release-verification"
        ev_dir.mkdir(parents=True)
        ev_refs = []
        for stem in ("native", "warp"):
            ev_path = ev_dir / f"{stem}.json"
            q.publish(ev_path, {"evidence": stem})
            ev_refs.append({
                "path": f"{foreign}/{ev_path.relative_to(archive).as_posix()}",
                "sha256": q.sha(ev_path),
            })

        qm_path = queue_root / "queue-manifest.json"
        q.publish(qm_path, {"seed": 42, "release_evidence": ev_refs})

        digests = {
            Path("queue-manifest.json"): q.sha(qm_path),
            c.ARCHIVE_STAGE / "completed.json": q.sha(completed_path),
            c.ARCHIVE_STAGE / "train/000001/commits.json": q.sha(commits_path),
        }
        with patch.object(c, "ARCHIVE_DIGESTS", digests), \
                patch.object(q.Queue, "validate_release_evidence", return_value={"model_sha256": MODEL}) as check_ev:
            loaded = _REAL_RELEASE_ARCHIVE(archive)
            self.assertEqual(loaded["seed"], 42)
            self.assertEqual(loaded["environments"]["train"], {"contracts": {"kind": "train"}})
            self.assertEqual(loaded["environments"]["development"], {"kind": "feedback", "name": "environment"})
            self.assertEqual(loaded["runtime"], RUNTIME)
            check_ev.assert_called_once_with({"evidence": "native"}, {"evidence": "warp"})

            state_path.write_bytes(b"tampered-state")
            with self.assertRaisesRegex(q.QueueError, "state digest mismatch"):
                _REAL_RELEASE_ARCHIVE(archive)

    def test_isolated_cli_uses_portable_scratch_dir_without_tmp_opencode(self):
        with tempfile.TemporaryDirectory(prefix="bs-", dir="/tmp") as custom_scratch:
            captured = {}

            def fake_run_cli(argv, attempt, run_root, lock_fd, stopping, *, env=None):
                captured["env"] = dict(env)
                captured["scratch_exists"] = Path(env["TMPDIR"]).is_dir()
                return 0

            with patch.dict(os.environ, {"BOULDER_SCRATCH_DIR": custom_scratch}), \
                    patch.object(q, "run_cli", side_effect=fake_run_cli):
                code = c.isolated_cli(["python", "-V"], self.base, self.base, None, lambda: False)
            self.assertEqual(code, 0)
            self.assertTrue(captured["scratch_exists"])
            self.assertTrue(Path(captured["env"]["TMPDIR"]).is_relative_to(Path(custom_scratch).resolve()))
            self.assertEqual(captured["env"]["CUDA_CACHE_PATH"], captured["env"]["TMPDIR"])

        long_dir = self.base / ("x" * 60)
        long_dir.mkdir(parents=True)
        with patch.dict(os.environ, {"BOULDER_SCRATCH_DIR": str(long_dir)}):
            with self.assertRaisesRegex(q.QueueError, "too long for NVRTC"):
                c.isolated_cli(["python", "-V"], self.base, self.base, None, lambda: False)
