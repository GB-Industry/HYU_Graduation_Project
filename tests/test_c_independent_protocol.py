"""CPU-only protocol tests: numeric bundle fixtures and a fake learner/carrier."""

from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import c_independent_demonstrations as demos
from scripts import render_unified_learning as renderer
from scripts import train_c_independent as driver


MODEL = "a" * 64
IDENTITY = dict(source_sha256="b" * 64, runtime_sha256="c" * 64)
COUNTERS = ("step", "accepted", "rejected", "rollouts", "environment_transitions", "bc_attempts", "bc_accepted", "bc_samples")


def write_json(path, data):
    raw = driver.json_bytes(data)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def bundle(root, bank, first_outcome="success"):
    shape = (2, 4)
    masks = {"present", "valid", "representable", "previous_representable", "snapshot__bad",
             "snapshot__separated", "snapshot__destination_loaded", "teacher__support_updated",
             "trace__done", "trace__success", "trace__operational_abort", "trace__terminated",
             *(f"stage__{s}" for s in demos.STAGES)}
    integers = {"trace__failure", "trace__phase", "trace__phase_after", "snapshot__unload_ticks",
                "snapshot__separated_ticks", "snapshot__stable_ticks"}
    a = {k: np.zeros(shape, bool if k in masks else np.int32 if k in integers else np.float32)
         for k in demos.REQUIRED}
    for key, width in dict(obs=3, action=56, snapshot__qpos=34, snapshot__qvel=33, teacher__reference=27,
                           teacher__rate=27, teacher__feedforward_nm=27, teacher__control=27,
                           teacher__grip=2, snapshot__previous_action=56).items():
        a[key] = np.zeros((*shape, width), np.float32)
    a["obs"][..., 0] = np.arange(8).reshape(shape)
    a["snapshot__qpos"][..., 0] = a["obs"][..., 0]
    a["snapshot__full_reference_n"][:] = 100
    a["snapshot__initial_source_n"][:] = 90
    a["snapshot__time"][:] = 4. + np.arange(4) * demos.DT
    a["present"][:] = True
    a["teacher__support_updated"][:, ::5] = True
    a["representable"][:] = True
    a["representable"][0, 1] = False
    a["previous_representable"][:, 0] = True
    a["previous_representable"][:, 1:] = a["representable"][:, :-1]
    a["trace__done"][:, -1] = True
    a["trace__failure"][1, -1] = 9
    if first_outcome == "success":
        a["valid"][0] = a["representable"][0] & a["previous_representable"][0]
        a["stage__source"][0, 0] = True
        a["stage__unloaded"][0, 1] = True  # Current label is inexact; prior command is exact.
        a["stage__above"][0, 3] = True
        a["trace__success"][0, -1] = True
    elif first_outcome == "failure":
        a["trace__failure"][0, -1] = 9
    elif first_outcome == "operational_abort":
        a["trace__operational_abort"][0, -1] = True
    cases = []
    for i, press in enumerate(demos.PRESS_N[bank]):
        outcome = first_outcome if i == 0 else "failure"
        condition = dict(layout=demos.LAYOUT, moving_limb="RIGHT_FOOT", source_hold="rf-source",
                         destination_hold="rf-dest", retained_holds=["lh", "rh", "lf"], prep_press_n=press)
        cases.append(dict(lane=i, case_id=2 * demos.BANKS.index(bank) + i, condition=condition,
                          physical_key=demos.case_key(MODEL, condition), ticks=4, qualified=outcome == "success",
                          outcome=outcome, failure_code=9 if outcome == "failure" else 0,
                          success_time_s=4 * demos.DT if outcome == "success" else None,
                          stage_ticks={stage: (int(np.flatnonzero(a[f"stage__{stage}"][i])[0])
                                              if a[f"stage__{stage}"][i].any() else None) for stage in demos.STAGES}))
    path = root / bank
    pin = demos.write_bundle(path, dict(bank=bank, family="connected", model_sha256=MODEL, cases=cases), a,
                             allow_final=bank == "final")
    return dict(path=str(path), sha256=pin)


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.config = SimpleNamespace(epochs=4, minibatches=4)
        self.jax = SimpleNamespace(default_matmul_precision=lambda precision: nullcontext())
        self.g = SimpleNamespace(init_learner=self.init, save_checkpoint=self.save_checkpoint,
                                 checkpoint_manifest_sha256=lambda m: sha256(driver.json_bytes(m)).hexdigest(),
                                 read_checkpoint=self.read_checkpoint)

    def init(self, size, *, seed, config):
        self.calls.append(("init", seed))
        return dict.fromkeys(COUNTERS, 0)

    def environment(self, plan, bank, split, *, seed, rsi=False):
        self.calls.append(("env", split, seed, rsi, tuple(bank.source["qpos"][:, 0])))
        return SimpleNamespace(observation_size=3, horizon_steps=4150, decision_dt=.002)

    def contracts(self, plan, pin, env):
        return dict(plan=pin, width=56)

    def counters(self, learner):
        return learner.copy()

    def bc(self, learner, bank, updates):
        self.calls.append(("bc", updates))
        return dict(learner, bc_attempts=updates, bc_accepted=updates, bc_samples=updates * len(bank.bc_obs))

    def ppo(self, plan, env, learner):
        self.calls.append(("ppo", learner["bc_attempts"]))
        n = plan["commit_rollouts"]
        return dict(learner, environment_transitions=learner["environment_transitions"] + driver.segment_decisions(plan),
                    rollouts=learner["rollouts"] + n, step=learner["step"] + n * 16,
                    accepted=learner["accepted"] + n * 16), {}

    def save_checkpoint(self, path, learner, *, config, contracts, curriculum, external_cost_totals):
        path.mkdir()
        state_pin = write_json(path / "fake-state.json", learner)
        manifest = dict(state_sha256=state_pin, contracts=contracts, curriculum=curriculum, policy_sha256=state_pin)
        write_json(path / "manifest.json", manifest)
        return manifest

    def read_checkpoint(self, path, *, expected_manifest_sha256, expected_state_sha256):
        return (driver.read_json(path / "manifest.json", expected_manifest_sha256),
                driver.read_json(path / "fake-state.json", expected_state_sha256))

    def restore(self, root, receipt, contracts):
        self.calls.append(("restore", receipt["arm"], receipt["seed"]))
        m, state = self.read_checkpoint(root / receipt["checkpoint"],
                                       expected_manifest_sha256=receipt["manifest_sha256"],
                                       expected_state_sha256=receipt["state_sha256"])
        if m["contracts"] != contracts or m["curriculum"] != receipt["identity"] or state != receipt["counters"]:
            raise ValueError("Fake checkpoint contract drift")
        return state

    def evaluate(self, env, bank, learner, *, action_seeds, capture_trace):
        self.calls.append(("eval", bank.cases, learner["step"], action_seeds, capture_trace))
        return [(seed, [dict(case_id=case, action_seed=seed, decisions=2, success=False) for case in bank.cases], None)
                for seed in action_seeds or (None,)]


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan_path = self.root / "plan.json"
        self.session = self.root / "session"
        self.identity = Mock(return_value=IDENTITY)
        identity_patch = patch.object(driver, "execution_identity", self.identity)
        identity_patch.start()
        self.addCleanup(identity_patch.stop)
        train, dev = (bundle(self.root, split) for split in ("train", "development"))
        path = self.root / "arm-a.json"
        self.baseline = dict(schema=driver.BASELINE, arm="A", bank="development", family="connected",
                             model_sha256=MODEL, development_sha256=dev["sha256"], start_kind="full_loaded",
                             duration_s=8.3, rows=[dict(case_id=i, success=True) for i in (2, 3)])
        baseline = dict(path=str(path), sha256=write_json(path, self.baseline))
        self.runtime = FakeRuntime()
        self.repin(dict(schema=driver.PLAN, session=str(self.session), family="connected", model_sha256=MODEL,
                        seeds=[7, 8], worlds=2, horizon=2, substeps=1, commit_rollouts=1,
                        stage_ppo_decisions=[4, 8], ppo_cap=64, bc_updates=2, train=train, development=dev,
                        baseline=baseline, **IDENTITY))

    def repin(self, plan):
        self.pin = write_json(self.plan_path, plan)
        self.plan = driver.read_plan(self.plan_path, self.pin)
        self.approvals = {("D", 0): self.approval("D", 0)}
        self.approvals.update({(arm, stage): self.approval(arm, stage) for arm in driver.PPO_ARMS
                               for stage in range(1, len(plan["stage_ppo_decisions"]) + 1)})

    def approval(self, selected_arm, stage, **overrides):
        path = self.root / f"approval-{selected_arm}-{stage}.json"
        val = driver.approval_body(self.plan, self.pin, selected_arm, stage)
        pin = write_json(path, val | overrides)
        return path, pin

    def args(self, arm, seed, stage, origin=None):
        path, pin = self.approvals[arm, stage]
        m, s = driver.checkpoint_pins(origin) if origin is not None else (None, None)
        return SimpleNamespace(arm=arm, seed=seed, stage=stage, approval=path, approval_sha256=pin,
                               manifest_sha256=m, state_sha256=s, stochastic_seed=[], trace_dir=None)

    def run_arm(self, arm, seed, stage, origin=None, **options):
        return driver.run_segment(self.plan, self.pin, self.args(arm, seed, stage, origin),
                                  runtime_factory=lambda: self.runtime, **options)

    def bc_cohort(self):
        return {seed: self.run_arm("D", seed, 0) for seed in self.plan["seeds"]}

    def test_plan_and_approval_are_exact(self):
        with self.assertRaisesRegex(ValueError, "pin mismatch"):
            driver.read_plan(self.plan_path, "0" * 64)
        for edit, message in ((dict(stage_ppo_decisions=[5, 8]), "exact multiples"), (dict(ppo_cap=63), "cap"),
                              (dict(seeds=[7, 7]), "distinct"), (dict(ppo_cap=True), "invalid budget"),
                              (dict(substeps=5), "one 2 ms tick"), (dict(runtime_sha256="unpinned"), "execution pins")):
            with self.subTest(edit=edit):
                pin = write_json(self.plan_path, self.plan | edit)
                with self.assertRaisesRegex(ValueError, f"(?i){message}"):
                    driver.read_plan(self.plan_path, pin)
        for arm, stage, overrides in (("D", 0, dict(ppo_cap=65)), ("B", 1, dict(arm="C")),
                                      ("B", 1, dict(requires=[]))):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "exact arm, stage, conditions"):
                self.approvals[arm, stage] = self.approval(arm, stage, **overrides)
                self.run_arm(arm, 7, stage)
        self.assertFalse(self.session.exists())
        self.assertFalse(self.runtime.calls)

    def test_execution_pin_drift_blocks_run_and_eval_before_backend(self):
        for key in IDENTITY:
            self.identity.return_value = dict(IDENTITY, **{key: "0" * 64})
            with self.subTest(pin=key), self.assertRaisesRegex(ValueError, key):
                self.run_arm("B", 7, 1)
            with self.subTest(pin=key), self.assertRaisesRegex(ValueError, key):
                driver.evaluate_stage(self.plan, self.pin, self.args("B", 7, 1), runtime_factory=lambda: self.runtime)
        self.assertFalse(self.session.exists())
        self.assertFalse(self.runtime.calls)

    def test_dataset_adapter_retains_unqualified_starts_but_not_training_labels(self):
        train = driver.load_bank(self.plan, "train", bc=True, rsi=True)
        dev = driver.load_bank(self.plan, "development")
        driver.check_cases(self.baseline, train=train, development=dev)
        np.testing.assert_array_equal(train.source["qpos"][:, 0], [0, 4])
        np.testing.assert_array_equal(train.bc_obs[:, 0], [0, 3])
        np.testing.assert_array_equal(train.rsi["qpos"][:, 0], [1, 3])
        self.assertEqual(train.capture_ticks, 8)
        self.assertEqual(dev.cases, (2, 3))
        self.assertIsNone(dev.bc_obs)
        self.assertEqual(dict(dev.rsi), {})
        with self.assertRaises(ValueError):
            train.source["qpos"].setflags(write=True)
        with self.assertRaisesRegex(ValueError, "case order"):
            driver.check_cases(dict(self.baseline, rows=self.baseline["rows"][::-1]), development=dev)
        with self.assertRaisesRegex(ValueError, "Final"):
            driver.load_bank(self.plan | {"train": bundle(self.root, "final")}, "train")
        with self.assertRaisesRegex(ValueError, "bank/family/model"):
            driver.load_bank(self.plan | {"train": self.plan["development"]}, "train")

    def test_reject_unloaded_source_without_consulting_qualification(self):
        train = self.plan["train"]
        m, arrays = demos.load_bundle(train["path"], expected_sha256=train["sha256"])
        low = deepcopy(arrays)
        low["snapshot__initial_source_n"][1, 0] = 50
        with self.assertRaisesRegex(ValueError, "intact full loaded"):
            driver.load_bank(self.plan, "train", lambda *args, **kw: (m, low))

    def test_rsi_samples_each_qualified_lane_stage_without_leakage(self):
        ref = self.plan["train"]
        manifest, arrays = demos.load_bundle(ref["path"], expected_sha256=ref["sha256"])
        arrays = {k: np.repeat(v[:, :1], 12, axis=1) for k, v in arrays.items()}
        arrays["snapshot__qpos"][..., 0] = np.arange(24).reshape(2, 12)
        arrays["previous_representable"][0, 4] = False
        arrays["snapshot__bad"][0, 6] = True
        arrays["stage__separated"][0, [0, 1, 2, 3, 5, 7, 8, 10]] = True
        arrays["stage__above"][0, [5, 7, 10]] = True  # Overlap: 7 and 10 are not duplicated.
        arrays["stage__destination_touch"][0, 11] = True
        load = lambda *a, **kw: (manifest, arrays)
        bank = driver.load_bank(self.plan, "train", load, rsi=True)
        self.assertEqual(bank.rsi_selection, ((0, "separated", (1, 5, 10)), (0, "above", (5, 7, 10)),
                                              (0, "destination_touch", (11,))))
        self.assertEqual(bank.rsi_count, 5)
        np.testing.assert_array_equal(bank.rsi["qpos"][:, 0], [1, 5, 7, 10, 11])
        self.assertIsNone(bank.bc_obs)
        for lane, tick in ((0, 4), (0, 6), (1, 7)):
            with self.subTest(lane=lane, tick=tick):
                arrays["stage__separated"][lane, tick] = True
                with self.assertRaisesRegex(ValueError, "Invalid RSI stage masks"):
                    driver.load_bank(self.plan, "train", load, rsi=True)
                arrays["stage__separated"][lane, tick] = False
        with self.assertRaisesRegex(ValueError, "train-only"):
            driver.load_bank(self.plan, "development", load, rsi=True)

    def test_inspect_counts_available_inputs_without_building_training_banks(self):
        real_load = driver.load_bank
        loaded = {}

        def inspect(*, sources_only=False):
            def source_loader(path, *, expected_sha256):
                m, a = demos.load_bundle(path, expected_sha256=expected_sha256)
                if sources_only:
                    a = {k: v for k, v in a.items() if k in ("present", "obs") or k.startswith("snapshot__")}
                return m, a

            def load(plan, split, **kw):
                loaded[split] = real_load(plan, split, source_loader, **kw)
                return loaded[split]

            output = StringIO()
            with patch.object(driver, "load_bank", side_effect=load), redirect_stdout(output):
                driver.main(["inspect", "--plan", str(self.plan_path), "--plan-sha256", self.pin])
            self.assertIsNone(loaded["train"].bc_obs)
            self.assertEqual(dict(loaded["train"].rsi), {})
            self.assertFalse(self.session.exists())
            return json.loads(output.getvalue())

        report = inspect()
        self.assertEqual((report["qualified_bc_rows"], report["qualified_rsi_rows"]), (2, 2))
        self.assertEqual(report["rsi_selection"], [dict(case_id=0, stage="unloaded", ticks=[1]),
                                                  dict(case_id=0, stage="above", ticks=[3])])
        report = inspect(sources_only=True)
        self.assertEqual((report["qualified_bc_rows"], report["qualified_rsi_rows"]), (None, None))
        self.assertEqual(report["rsi_selection"], [])
        failed = self.root / "inspect-failed"
        failed.mkdir()
        self.repin(dict(self.plan, train=bundle(failed, "train", "failure")))
        report = inspect()
        self.assertEqual((report["qualified_bc_rows"], report["qualified_rsi_rows"]), (0, 0))

    def test_phase_specific_fields_are_only_required_on_their_path(self):
        ref = self.plan["train"]
        manifest, arrays = demos.load_bundle(ref["path"], expected_sha256=ref["sha256"])
        bc_keys = {"valid", "action", "representable"}
        rsi_keys = {f"stage__{s}" for s in driver.RSI_STAGES}
        missing_bc = {k: a for k, a in arrays.items() if k not in bc_keys}
        missing_rsi = {k: a for k, a in arrays.items() if k not in rsi_keys}
        self.run_arm("C", 7, 1, loader=lambda *a, **kw: (manifest, missing_bc))  # No D and no BC fields.
        self.run_arm("D", 7, 0, loader=lambda *a, **kw: (manifest, missing_rsi))
        with self.assertRaisesRegex(ValueError, "Missing BC label fields"):
            self.run_arm("D", 8, 0, loader=lambda *a, **kw: (manifest, missing_bc))
        with self.assertRaisesRegex(ValueError, "Missing RSI stage masks"):
            self.run_arm("C", 8, 1, loader=lambda *a, **kw: (manifest, missing_rsi))

        def sources_only(path, *, expected_sha256):
            m, a = demos.load_bundle(path, expected_sha256=expected_sha256)
            m["cases"] = [{k: v for k, v in c.items() if k != "qualified"} for c in m["cases"]]
            return m, {k: v for k, v in a.items() if k in ("obs", "present") or k.startswith("snapshot__")}

        b = self.run_arm("B", 7, 1, loader=sources_only)
        report = driver.evaluate_stage(self.plan, self.pin, self.args("B", 7, 1, b),
                                       runtime_factory=lambda: self.runtime, loader=sources_only)
        self.assertEqual([r["case_id"] for r in report["rows"]], [2, 3])

    def test_teacher_failure_still_allows_b_and_full_loaded_eval(self):
        root = self.root / "failed"
        root.mkdir()
        train, dev = (bundle(root, bank, "failure") for bank in ("train", "development"))
        report = driver.baseline_from_demo(MODEL, dev)
        self.assertEqual([(r["case_id"], r["success"]) for r in report["rows"]], [(2, False), (3, False)])
        path = root / "baseline.json"
        self.repin(dict(self.plan, train=train, development=dev, baseline=dict(path=str(path), sha256=write_json(path, report))))
        for arm, stage, reason in (("D", 0, "No qualified train BC"), ("C", 1, "No qualified nonzero train RSI"),
                                   ("E", 1, "Previous matched"), ("F", 1, "Previous matched")):
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, reason):
                self.run_arm(arm, 7, stage)
        self.assertFalse(self.runtime.calls)
        self.assertIsNone(driver.read_json(self.session / "journal.json")["pending"])
        b = self.run_arm("B", 7, 1)
        self.assertEqual(b["counters"]["bc_attempts"], 0)
        self.assertEqual(b["ppo_decisions"], 4)
        with self.assertRaisesRegex(ValueError, "Previous matched"):
            self.run_arm("B", 7, 2, b)
        report = driver.evaluate_stage(self.plan, self.pin, self.args("B", 7, 1, b), runtime_factory=lambda: self.runtime)
        self.assertEqual(report["optimizer_updates"], 0)

    def test_baseline_is_not_generated_for_an_operational_abort(self):
        root = self.root / "aborted"
        root.mkdir()
        dev = bundle(root, "development", "operational_abort")
        with self.assertRaisesRegex(ValueError, "no physical result.*operational_abort"):
            driver.baseline_from_demo(MODEL, dev)

    def test_matched_ancestry_exact_stage_progress_and_frozen_eval(self):
        with self.assertRaisesRegex(ValueError, "Previous matched stage"):
            self.run_arm("E", 7, 1)
        d = self.bc_cohort()
        self.assertEqual(d[7]["counters"]["bc_samples"], 4)
        self.assertEqual(d[7]["counters"]["step"], 0)
        self.assertEqual(d[7]["offline_train_bundle_capture_ticks"], 8)
        with self.assertRaisesRegex(ValueError, "both exact"):
            self.run_arm("E", 7, 1)
        b = self.run_arm("B", 7, 1)
        with self.assertRaisesRegex(ValueError, "Previous matched stage"):
            self.run_arm("B", 7, 2, b)
        endpoints = {("B", 7): b}
        for seed in self.plan["seeds"]:
            for arm in driver.PPO_ARMS:
                if (arm, seed) not in endpoints:
                    parent = d[seed] if arm in ("E", "F") else None
                    endpoints[arm, seed] = self.run_arm(arm, seed, 1, parent)
        self.assertEqual(endpoints["E", 7]["identity"]["parent"], endpoints["F", 7]["identity"]["parent"])
        self.assertEqual([c[3] for c in self.runtime.calls if c[:3] == ("env", "train", 7)],
                         [False, False, True, False, True])
        evaluate = self.args("F", 7, 1, endpoints["F", 7])
        calls_before = len(self.runtime.calls)
        report = driver.evaluate_stage(self.plan, self.pin, evaluate, runtime_factory=lambda: self.runtime)
        self.assertEqual(self.runtime.calls[calls_before:], [("env", "development", 0, False, (0., 4.)),
                         ("restore", "F", 7), ("eval", (2, 3), 16, (), False)])
        self.assertEqual(report["mode"], "deterministic_mean_no_reset")
        self.assertEqual(report["evaluation_decisions"], 4)
        self.assertEqual(report["optimizer_updates"], 0)
        self.assertEqual([r["case_id"] for r in report["rows"]], [2, 3])
        for (arm, seed), parent in endpoints.items():
            c = self.run_arm(arm, seed, 2, parent)
            self.assertEqual(c["ppo_decisions"], 8)
            self.assertEqual(c["identity"]["reset_seed"], seed + 1)
            self.assertEqual(c["counters"]["step"], 32)
        record = driver.read_json(self.session / "journal.json")
        self.assertEqual(sum(c["ppo_delta"] for c in record["commits"]), self.plan["ppo_cap"])
        with self.assertRaisesRegex(ValueError, "Stage already complete"):
            self.run_arm("F", 7, 2)

    def test_paired_action_seed_order_is_shared_across_pinned_endpoints(self):
        for arm in ("B", "C"):
            receipt = self.run_arm(arm, 7, 1)
            args = self.args(arm, 7, 1, receipt)
            journal = self.session / "journal.json"
            before = journal.read_bytes()
            args.stochastic_seed = [81, 0]
            report = driver.evaluate_stage(self.plan, self.pin, args, runtime_factory=lambda: self.runtime)
            self.assertEqual(report["mode"], "paired_stochastic_no_reset")
            self.assertEqual(report["stochastic_seeds"], [81, 0])
            self.assertEqual([(r["action_seed"], r["case_id"]) for r in report["rows"]],
                             [(81, 2), (81, 3), (0, 2), (0, 3)])
            self.assertEqual(report["evaluation_decisions"], 8)
            self.assertEqual(report["optimizer_updates"], 0)
            self.assertEqual(journal.read_bytes(), before)
            for bad in ([81, 81], [-1], [True], [1 << 31]):
                args.stochastic_seed = bad
                with self.assertRaisesRegex(ValueError, "distinct stochastic action seeds"):
                    driver.evaluate_stage(self.plan, self.pin, args, runtime_factory=Mock(side_effect=AssertionError))

    def test_resume_rejects_modified_bytes_plan_or_pins_and_stop(self):
        self.bc_cohort()
        b = self.run_arm("B", 7, 1)
        retry = self.args("B", 7, 1, b)
        (self.session / "STOP").touch()
        with self.assertRaisesRegex(ValueError, "STOP present"):
            driver.run_segment(self.plan, self.pin, retry, runtime_factory=lambda: self.runtime)
        (self.session / "STOP").unlink()
        with self.assertRaisesRegex(ValueError, "immutable"):
            with driver.session(dict(self.plan, ppo_cap=65), "b" * 64, create=True):
                self.fail("opened existing session with a changed plan")
        (self.session / b["checkpoint"] / "fake-state.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "pin mismatch"):
            driver.evaluate_stage(self.plan, self.pin, retry, runtime_factory=lambda: self.runtime)
        retry.state_sha256 = "0" * 64
        with self.assertRaisesRegex(ValueError, "both exact"):
            driver.evaluate_stage(self.plan, self.pin, retry, runtime_factory=lambda: self.runtime)

    def test_one_commit_per_call_even_within_one_approved_stage(self):
        self.repin(dict(self.plan, stage_ppo_decisions=[8, 12], ppo_cap=96))
        self.bc_cohort()
        first = self.run_arm("B", 7, 1)
        self.assertEqual(first["ppo_decisions"], 4)
        with self.assertRaisesRegex(ValueError, "No complete checkpoint"):
            driver.evaluate_stage(self.plan, self.pin, self.args("B", 7, 1, first),
                                  runtime_factory=lambda: self.runtime)
        with self.assertRaisesRegex(ValueError, "both exact"):
            self.run_arm("B", 7, 1)
        path, old_pin = self.approvals["B", 1]
        with path.open("ab") as stream:
            stream.write(b"\n")  # Semantically identical, but not the used approval bytes.
        self.approvals["B", 1] = path, sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "Arm/stage approval is immutable"):
            self.run_arm("B", 7, 1, first)
        path.write_bytes(path.read_bytes()[:-1])
        self.approvals["B", 1] = path, old_pin
        second = self.run_arm("B", 7, 1, first)
        self.assertEqual(second["ppo_decisions"], 8)
        self.assertEqual(second["identity"]["parent"], dict(zip(driver.PIN_KEYS, driver.checkpoint_pins(first))))

    def test_interrupted_reservation_is_not_retried(self):
        self.bc_cohort()
        self.runtime.ppo = Mock(side_effect=RuntimeError("simulated interruption"))
        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
            self.run_arm("B", 7, 1)
        record = driver.read_json(self.session / "journal.json")
        self.assertEqual(record["pending"]["ppo_reserved"], 4)
        self.assertFalse(driver.receipts(record, "B", 7))
        with self.assertRaisesRegex(ValueError, "no retry"):
            self.run_arm("C", 7, 1)
        self.runtime.ppo.assert_called_once()

    @unittest.skipUnless(os.environ.get("JAX_PLATFORMS") == "cpu", "Set JAX_PLATFORMS=cpu for the optional JAX toy test")
    def test_frozen_adapter_samples_and_exports_measured_endpoints_without_resets(self):
        try:
            import jax
            import jax.numpy as jp
            from jax._src import xla_bridge
            from boulder_v1 import gpu_learning as g
        except ImportError as exc:
            self.skipTest(str(exc))

        Data = NamedTuple("Data", [(k, object) for k in ("qpos", "time", "eq_active")])
        Dynamics = NamedTuple("Dynamics", [(k, object) for k in ("data", "anchors")])
        State = NamedTuple("State", [(k, object) for k in ("obs", "ticks", "done", "success", "failure", "terminated",
                           "operational_abort", "elapsed", "dynamics", "episode_metrics", "action")])
        bank = driver.load_bank(self.plan, "development")
        adapter = driver.LocalLearner.__new__(driver.LocalLearner)
        adapter.np, adapter.g, adapter.jax = np, g, jax
        adapter.config = g.PPOConfig(action_size=56, active_actions=56, normalization=g.FROZEN_IDENTITY)
        xml = '<mujoco model="toy"/>'
        model = SimpleNamespace(nq=1, neq=1)

        def frame(ep):
            return dict(qpos=ep.dynamics.data.qpos, time=ep.dynamics.data.time, action=ep.action,
                        episode_metrics=ep.episode_metrics)

        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None), jax.default_device(jax.devices("cpu")[0]):
            b, i = jp.zeros(2, bool), jp.zeros(2, jp.int32)
            state = State(jp.asarray(bank.start_obs), i, b, b, i, b, b, jp.zeros(2),
                          Dynamics(Data(jp.zeros((2, 1)), jp.array([4., 5.]), jp.ones((2, 1), bool)), jp.zeros((2, 1, 11))),
                          jp.zeros((2, 1)), jp.zeros((2, 56)))
            env = SimpleNamespace(n=2, observation_size=3, action_size=56, active_actions=56, horizon_steps=4,
                                  metric_names=("absolute_work_j",), trace_fields=frame, initial=lambda: state,
                                  reset_done=Mock(side_effect=AssertionError("frozen evaluation must not reset")))

            def step(ep, action):
                active = ~ep.done
                ticks = ep.ticks + active
                elapsed = jp.where(active, dt, 0.)
                success = (ticks == 2) & (jp.arange(2) == 0)
                failure = jp.where((ticks == 4) & (jp.arange(2) == 1), failure_code, 0)
                terminated = success | (failure != 0)
                action = jp.where(active[:, None], action, ep.action)
                data = ep.dynamics.data._replace(time=ep.dynamics.data.time + elapsed, qpos=ticks[:, None] * .1,
                                                 eq_active=(ticks < 2)[:, None])
                return ep._replace(ticks=ticks, elapsed=elapsed, success=success, failure=failure, terminated=terminated,
                                   done=terminated | (ticks == 4), operational_abort=(ticks == 1) & abort,
                                   episode_metrics=ep.episode_metrics + jp.abs(action[:, :1]) * active[:, None],
                                   dynamics=ep.dynamics._replace(data=data), action=action)

            env.step = step
            dt, failure_code, abort = driver.DT, 3, False
            learner = g.init_learner(3, seed=5, config=adapter.config)
            [(seed, rows, no_trace)] = adapter.evaluate(env, bank, learner)
            self.assertIsNone(seed)
            self.assertIsNone(no_trace)
            self.assertEqual([(r["case_id"], r["outcome"], r["decisions"], r["failure"]) for r in rows],
                             [(2, "success", 2, 0), (3, "failure", 4, 3)])
            self.assertAlmostEqual(rows[0]["success_time_s"], .004)
            self.assertIsNone(rows[1]["success_time_s"])
            self.assertNotIn("return_sum", rows[0])

            runs = adapter.evaluate(env, bank, learner, action_seeds=(23, 7), capture_trace=True)
            _, rows, trace = runs[0]
            _, _, repeated = adapter.evaluate(env, bank, learner, action_seeds=(23,), capture_trace=True)[0]
            np.testing.assert_array_equal(trace["action"], repeated["action"])
            self.assertFalse(np.array_equal(trace["action"], runs[1][2]["action"]))
            for lane, row in enumerate(rows):
                expected = np.asarray([g.infer(learner, state.obs, config=adapter.config,
                                       key=jax.random.fold_in(jax.random.PRNGKey(23), tick))[lane]
                                       for tick in range(row["decisions"])])
                np.testing.assert_allclose(trace["action"][1:1+len(expected), lane], expected, rtol=1e-6, atol=1e-7)
                self.assertAlmostEqual(row["metrics"]["absolute_work_j"], np.abs(expected[:, 0]).sum(), places=6)

            output = self.root / "traces"
            pin = sha256(xml.encode()).hexdigest()
            driver.export_evaluation_traces(output, SimpleNamespace(xml=xml, native=model), pin, runs)
            for lane, row in enumerate(rows):
                source = output / row["trace_dir"]
                path = source / "unified-trace.npz"
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), row["trace_sha256"])
                self.assertEqual((source / "model.xml").read_text(), xml)
                qpos, times, anchors, active = renderer._load_trace(np, model, path)
                self.assertEqual(len(times), row["decisions"] + 1)
                self.assertEqual(times[0], 4. + lane)
                np.testing.assert_allclose(qpos[:, 0], np.arange(len(times)) * .1)
                np.testing.assert_array_equal(active[:, 0], np.arange(len(times)) < 2)
                self.assertEqual(anchors.shape, (len(times), 1, 11))
                renderer.playback_indices(times, 1., 50)

            failure_code = 0
            self.assertEqual(adapter.evaluate(env, bank, learner)[0][1][1]["outcome"], "timeout")
            abort = True  # A transient abort still invalidates the entire draw.
            with self.assertRaisesRegex(ValueError, "operational abort"):
                adapter.evaluate(env, bank, learner)
            abort, dt = False, .004
            with self.assertRaisesRegex(ValueError, "2 ms clock"):
                adapter.evaluate(env, bank, learner)
            state = state._replace(obs=state.obs.at[1, 0].set(-2))
            with self.assertRaisesRegex(ValueError, "ordered full loaded starts"):
                adapter.evaluate(env, bank, learner)
            env.reset_done.assert_not_called()


class TimingAndIdentity(unittest.TestCase):
    def test_2ms_decisions_share_one_20ms_discount_reference(self):
        timing = driver.PPO_TIMING
        ticks = .02 / driver.DT
        self.assertEqual(timing["discount_dt"], .02)
        for key, reference in (("gamma", .99), ("gae_lambda", .95)):
            self.assertAlmostEqual((timing[key] ** (driver.DT / timing["discount_dt"])) ** ticks, reference)
        baseline = dict(duration_s=8.3)
        driver.check_duration(SimpleNamespace(horizon_steps=4150, decision_dt=.002), baseline)
        with self.assertRaisesRegex(ValueError, "2 ms decisions"):
            driver.check_duration(SimpleNamespace(horizon_steps=830, decision_dt=.01), baseline)

    def test_identity_reads_metadata_without_loading_backend(self):
        fake_jax = SimpleNamespace(metadata={"Name": "jax"}, version="test-a")
        with patch.object(driver.metadata, "distributions", return_value=[fake_jax]):
            before = driver.execution_identity()
            self.assertEqual(before, driver.execution_identity())
            fake_jax.version = "test-b"
            after = driver.execution_identity()
        self.assertEqual(before["source_sha256"], after["source_sha256"])
        self.assertNotEqual(before["runtime_sha256"], after["runtime_sha256"])
        self.assertEqual(before["runtime"]["packages"]["jax"], "test-a")


if __name__ == "__main__":
    unittest.main()
