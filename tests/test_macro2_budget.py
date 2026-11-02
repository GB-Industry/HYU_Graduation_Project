"""Isolated stdlib budget fixtures; no native, training, or child execution."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch, sentinel


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("macro2_budget_under_test", ROOT / "scripts/macro2_budget.py")
budget = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(budget)


def quota(**counts):
    return dict.fromkeys(budget.COUNTERS, 0) | counts


class LedgerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="macro2-budget-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runs = self.root / "outputs/macro2"
        (self.root / "outputs").mkdir()
        (self.root / "configs").mkdir()
        self.rules = json.loads((ROOT / "configs/macro2_resource_proposal.json").read_text())
        self.rules["aggregate_ceilings"].update(dict.fromkeys(budget.COUNTERS.values(), 10))
        self.rules["aggregate_ceilings"].update(supervised_job_attempts=4,
            training_attempts_including_bc_and_ablations=1, supervised_process_group_wall_s=1000,
            summed_cpu_process_time_s=3000, new_artifact_bytes=1_000_000)
        self.proposal_path = self.root / "configs/macro2_resource_proposal.json"
        self.authorization_path = self.root / "configs/macro2_authorization.json"
        self.authorization = dict(native_authorized=True, training_authorized=True,
            accounting_started_utc="2000-01-01T00:00:00+00:00")
        self.seal_proposal()
        self.enterContext(patch.multiple(budget, ROOT=self.root, RUNS=self.runs))
        self.wall = self.enterContext(patch.object(budget, "wall_used", return_value=0.))
        self.processes = self.enterContext(patch.object(budget, "subprocess"))
        self.processes.Popen.side_effect = AssertionError("No worker dispatch in budget unit tests")
        self.git_status = ""
        self.processes.check_output.side_effect = self.git
        self.enterContext(patch.object(budget.resource, "getrusage",
            side_effect=AssertionError("No real CPU sampling in budget unit tests")))
        self.sequence = 0

    def seal_proposal(self):
        self.proposal_path.write_text(json.dumps(self.rules), encoding="ascii")
        self.authorization["proposal_sha256"] = budget.sha(self.proposal_path)
        self.authorization_path.write_text(json.dumps(self.authorization), encoding="ascii")

    def git(self, command, *, cwd, text):
        self.assertEqual(cwd, self.root)
        self.assertTrue(text)
        if command == ["git", "status", "--porcelain"]:
            return self.git_status
        self.assertEqual(command, ["git", "rev-parse", "HEAD"])
        return "a" * 40 + "\n"

    def reserve(self, counts=None, *, kind="check", wall_cap=1):
        self.sequence += 1
        return budget.reserve(kind, {"fixture": self.sequence}, quota() if counts is None else counts, wall_cap)

    def status(self):
        with budget.database() as connection:
            return budget.summary(connection)

    def finish(self, job, *, failed=False):
        return budget.finish(job, dict(returncode=1 if failed else 0, wall_s=1., cpu_s_charged=6.),
            None if failed else {"actual": quota()})

    def tearDown(self):
        self.processes.Popen.assert_not_called()

    def test_reservation_is_written_ahead_and_bound_to_proposal(self):
        counts = quota(episodes=2, teacher=1, evaluation=1, native_intervals=3, optimizer_updates=1)
        job = self.reserve(counts)
        self.assertEqual(job["state"], "running")
        self.assertEqual(job["quota"], counts)
        self.assertEqual(job["producer_git"], "a" * 40)
        self.assertEqual(job["proposal_sha256"], budget.sha(self.proposal_path))
        self.assertEqual(job["authorization_sha256"], budget.sha(self.authorization_path))
        self.assertEqual(json.loads((Path(job["output"]) / "request.json").read_text()), job)
        state = self.status()
        self.assertEqual(state["jobs"], [job])
        self.assertEqual(state["spent_quota"], counts)
        self.assertEqual(state["attempts"], 1)

    def test_missing_extra_and_invalid_counters_fail_before_reservation(self):
        invalid = [{}, quota(unrecognized=0)]
        for counter in budget.COUNTERS:
            missing = quota()
            missing.pop(counter)
            invalid.append(missing)
            invalid.extend(quota(**{counter: value}) for value in (-1, True, 1.0, "1", None))
        for counts in invalid:
            with self.subTest(counts=counts), self.assertRaisesRegex(ValueError, "explicit nonnegative integer"):
                self.reserve(counts)
        self.processes.check_output.assert_not_called()
        self.assertFalse(self.runs.exists())

    def test_proposal_requires_native_approval_and_exact_hash(self):
        for changes in ({"native_authorized": False}, {"proposal_sha256": "0" * 64}):
            with self.subTest(changes=changes):
                self.authorization_path.write_text(json.dumps(self.authorization | changes), encoding="ascii")
                with self.assertRaisesRegex(ValueError, "proposal identity"):
                    self.reserve()
        self.seal_proposal()
        self.proposal_path.write_bytes(self.proposal_path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "proposal identity"):
            self.reserve()
        self.proposal_path.unlink()
        with self.assertRaises(OSError):
            self.reserve()
        self.processes.check_output.assert_not_called()
        self.assertFalse(self.runs.exists())

    def test_gpu_and_unknown_dispatch_are_rejected(self):
        for kind in ("gpu", "gpu_pilot", "unknown"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "GPU backend is not dispatched"):
                self.reserve(kind=kind)
        self.processes.check_output.assert_not_called()
        self.assertFalse(self.runs.exists())

    def test_dirty_native_sources_cannot_reserve(self):
        self.git_status = " M src/synthetic.py\n"
        with self.assertRaisesRegex(ValueError, "Commit execution sources"):
            self.reserve(kind="native")
        self.assertFalse(self.runs.exists())

    def test_teacher_and_evaluation_share_episode_total(self):
        for counts in (quota(teacher=1), quota(evaluation=1), quota(episodes=1, teacher=1, evaluation=1)):
            with self.subTest(counts=counts), self.assertRaisesRegex(ValueError, "same episode total"):
                self.reserve(counts)
        job = self.reserve(quota(episodes=2, teacher=1, evaluation=1))
        self.assertEqual(job["quota"]["episodes"], 2)

    def test_success_and_failure_never_refund_reserved_counts(self):
        counts = quota(episodes=1, native_intervals=3, optimizer_updates=1)
        for index, failed in enumerate((False, True), 1):
            with self.subTest(failed=failed):
                job = self.reserve(counts)
                finished = self.finish(job, failed=failed)
                self.assertEqual(finished["state"], "failed_or_incomplete" if failed else "finished")
                self.assertEqual(finished["quota"], counts)
                self.assertEqual(self.status()["spent_quota"], {key: value * index for key, value in counts.items()})
                with self.assertRaisesRegex(ValueError, "already reconciled"):
                    self.finish(job)
                self.assertEqual(self.status()["attempts"], index)

    def test_each_cumulative_counter_includes_failed_job_quota(self):
        counts = quota(episodes=2, teacher=1, evaluation=1, policy_decisions=1, native_intervals=1, optimizer_updates=1)
        self.finish(self.reserve(counts), failed=True)
        for counter, key in budget.COUNTERS.items():
            with self.subTest(counter=counter):
                self.rules["aggregate_ceilings"][key] = counts[counter]
                self.seal_proposal()
                requested = quota(**{counter: 1})
                if counter in ("teacher", "evaluation"):
                    requested["episodes"] = 1
                with self.assertRaisesRegex(ValueError, "exceeds " + counter):
                    self.reserve(requested)
                self.assertEqual(self.status()["spent_quota"], counts)
                self.assertEqual(self.status()["attempts"], 1)
                self.rules["aggregate_ceilings"][key] = 10

    def test_job_attempt_cap_is_cumulative_across_kinds_and_failures(self):
        self.rules["aggregate_ceilings"]["supervised_job_attempts"] = 2
        self.seal_proposal()
        self.finish(self.reserve(kind="check"), failed=True)
        self.finish(self.reserve(kind="render"))
        with self.assertRaisesRegex(ValueError, "Attempt limit"):
            self.reserve(kind="baseline")
        self.assertEqual(self.status()["attempts"], 2)

    def test_training_attempt_count_includes_failed_training_only(self):
        self.finish(self.reserve(kind="training"), failed=True)
        self.finish(self.reserve(kind="evaluation"))
        self.assertEqual(self.status()["training_attempts"], 1)
        with self.assertRaisesRegex(ValueError, "Training attempt limit"):
            self.reserve(kind="training")
        self.assertEqual(self.status()["attempts"], 2)
        self.reserve(kind="check")

    def test_active_job_stays_blocking_even_after_its_time_cap(self):
        job = self.reserve(quota(native_intervals=2))
        self.wall.return_value = 10_000.
        with self.assertRaisesRegex(ValueError, "Unreconciled active job"):
            self.reserve(kind="training")
        self.assertEqual(self.status()["jobs"], [job])
        self.assertEqual(self.status()["spent_quota"], job["quota"])
        self.wall.return_value = 0.
        self.finish(job, failed=True)
        self.reserve()
        self.assertEqual(self.status()["attempts"], 2)

    def test_wall_cpu_and_artifact_ceilings_reject_new_jobs(self):
        for function, used, message in (("wall_used", 1000., "remaining wall"),
                ("wall_used", 500., "remaining CPU"), ("artifact_bytes", 1_000_000, "Artifact limit")):
            with self.subTest(function=function, used=used), patch.object(budget, function, return_value=used):
                with self.assertRaisesRegex(ValueError, message):
                    self.reserve()
                self.assertEqual(self.status()["attempts"], 0)


class WorkerBudgetTests(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch.object(budget.time, "monotonic", return_value=100.))
        self.worker = budget.WorkerBudget(dict(quota=dict.fromkeys(budget.COUNTERS, 1), wall_cap_s=10.))
        self.native = Mock(name="synthetic_mj_step", return_value=sentinel.native_result)
        self.mujoco = ModuleType("mujoco")
        self.mujoco.mj_step = self.native
        self.enterContext(patch.dict("sys.modules", mujoco=self.mujoco))

    def test_invalid_and_exhausted_charges_never_decrease_or_change_counts(self):
        for counter in budget.COUNTERS:
            with self.subTest(counter=counter):
                self.worker.charge(counter, 0)
                self.worker.charge(counter)
                for amount in (-1, True, 1.0, "1", None):
                    with self.assertRaisesRegex(ValueError, "Invalid worker resource charge"):
                        self.worker.charge(counter, amount)
                with self.assertRaisesRegex(RuntimeError, "quota exhausted"):
                    self.worker.charge(counter)
                self.assertEqual(self.worker.actual[counter], 1)
        with self.assertRaisesRegex(ValueError, "Invalid worker resource charge"):
            self.worker.charge("unknown")
        self.assertEqual(self.worker.actual, dict.fromkeys(budget.COUNTERS, 1))
        self.native.assert_not_called()

    def test_native_interval_is_precharged_and_exhaustion_blocks_native(self):
        def step(model, data):
            self.assertEqual(self.worker.actual["native_intervals"], 1)
            return sentinel.native_result
        self.native.side_effect = step
        self.assertFalse(self.worker.native_guard_installed)
        with self.worker.native_guard():
            self.assertTrue(self.worker.native_guard_installed)
            self.assertIs(self.mujoco.mj_step(sentinel.model, sentinel.data), sentinel.native_result)
            with self.assertRaisesRegex(RuntimeError, "quota exhausted"):
                self.mujoco.mj_step(sentinel.model, sentinel.data)
        self.native.assert_called_once_with(sentinel.model, sentinel.data)
        self.assertEqual(self.worker.actual["native_intervals"], 1)
        self.assertFalse(self.worker.native_guard_installed)
        self.assertIs(self.mujoco.mj_step, self.native)

    def test_batching_is_rejected_before_charging_or_calling_native(self):
        with self.worker.native_guard():
            for args, kwargs in (((2,), {}), ((), {"nstep": 2}), ((), {"other": 1})):
                with self.subTest(args=args, kwargs=kwargs), self.assertRaisesRegex(ValueError, "no nstep/rollout batching"):
                    self.mujoco.mj_step(sentinel.model, sentinel.data, *args, **kwargs)
        self.assertEqual(self.worker.actual, quota())
        self.native.assert_not_called()
        self.assertFalse(self.worker.native_guard_installed)

    def test_wall_exhaustion_blocks_native_before_charge_and_restores_guard(self):
        self.clock.return_value = 110.
        with self.assertRaisesRegex(RuntimeError, "time cap exhausted"), self.worker.native_guard():
            self.mujoco.mj_step(sentinel.model, sentinel.data)
        self.assertEqual(self.worker.actual, quota())
        self.native.assert_not_called()
        self.assertFalse(self.worker.native_guard_installed)
        self.assertIs(self.mujoco.mj_step, self.native)

    def test_native_failure_does_not_refund_precharged_interval(self):
        self.native.side_effect = RuntimeError("synthetic native failure")
        with self.assertRaisesRegex(RuntimeError, "synthetic native failure"), self.worker.native_guard():
            self.mujoco.mj_step(sentinel.model, sentinel.data)
        self.assertEqual(self.worker.actual["native_intervals"], 1)
        self.native.assert_called_once_with(sentinel.model, sentinel.data)
        self.assertFalse(self.worker.native_guard_installed)
        self.assertIs(self.mujoco.mj_step, self.native)


if __name__ == "__main__":
    unittest.main()
