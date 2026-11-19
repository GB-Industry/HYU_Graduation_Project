#!/usr/bin/env python3
"""Fresh Track A Research V3 account. No historical review or STOP-clear API.

The V2 RAM protocol/quota/accounting are retained, not V2 authority or producers.
Main integrates scientific worker routing for the explicit V3 authority pair.
SharedExecutionLock is the cross-worktree Track A/B execution-lock API; all V3
jobs (including CPU Native/rendering) take it before any workload is started.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import research_v2_campaign as v2

archive, monitor, safety = v2.archive, v2.monitor, v2.safety
SharedExecutionLock = safety.SharedExecutionLock
AUTH_ID = "macro2-research-mode-v3"
AUTH = ROOT / "configs/macro2_research_mode_authorization_v3.json"
RUNS = ROOT / "outputs/macro2-research-mode-v3"
SCRIPT = Path(__file__).resolve()
POLICY = v2.POLICY | dict(schema="research_local_v3", execution_lock="gpu_uuid_flock_v1",
    exclusive_gpu_compute=True, automatic_checkpoint_continuation=True)


class Supervisor(v2.Supervisor):
    authorization_id = AUTH_ID
    canonical_authorization, canonical_directory, worker_script = AUTH, RUNS, SCRIPT
    policy = POLICY

    def validate_config(self, config):
        from scripts import track_a_science as science
        from scripts.contact_task_worker import _policy_sampling, _policy_sampling_std_scale
        if not isinstance(config, dict):
            raise ValueError("Require a Research V3 config object")
        imported = config.get("operation") == "import"
        if imported:
            science.import_request(config)
        elif "import_key" in config or config.get("operation") in (
                "import_checkpoint", "initialize_brake", "initialize_stance", "initialize_value",
                "initialize_target", "initialize_reach", "adopt_contact"):
            raise ValueError("V3 historical evidence uses only explicit data-only import")
        _policy_sampling(config)
        _policy_sampling_std_scale(config)
        science.random_control_request(config)
        fields = ("import_key", "policy_sampling_std_scale", "release_random_control")
        c = super().validate_config({k: v for k, v in config.items() if k not in fields})
        c.update({k: config[k] for k in fields if k in config})
        if imported:
            science.import_request(c)
        _policy_sampling(c)
        _policy_sampling_std_scale(c)
        science.random_control_request(c)
        return c

    @property
    def gpu_device(self):
        return safety.gpu_uuid_key(self.rules["gpu_monitor"]["gpu_uuid"])

    def halt_reason(self):
        """Every V3 hard event is sticky, regardless of any review files."""
        for path in [self.directory / "STOP.json", *sorted((self.directory / "hard-events").glob("*.json"))]:
            if os.path.lexists(path):
                try:
                    reason = monitor.read_json(path)["reason"]
                    if isinstance(reason, str) and reason:
                        return reason
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                return "Invalid persistent V3 hard STOP"
        return None

    def record_hard_stop(self, identity, error):
        if getattr(self, "_active_budget", None) is not None:
            return super().record_hard_stop(identity, error)
        path = self.directory / "STOP.json"
        if not os.path.lexists(path):
            try:
                archive.write_json(path, dict(schema="research_v3_hard_stop", job=identity,
                    reason=str(error), at_utc=time.time()), readonly=True)
            except FileExistsError:
                pass

    def review_cleanup_failure(self, identity):
        raise RuntimeError("V3 hard stops are permanent; no review/clear operation")

    def review_cooperative_reader_incident(self, identity):
        raise RuntimeError("V3 hard stops are permanent; no historical review operation")

    def execute(self, identity, *, diagnostic_delay_s=0):
        job = self.get(identity)
        if job["state"] != "reserved":
            raise ValueError("A V3 job cannot launch twice")
        if self.halt_reason() or (self.directory / "CLOSED.json").exists():
            raise RuntimeError("V3 account permanently stopped/closed")
        if getattr(self, "_execution_lock", None) is not None:
            raise RuntimeError("Previous execution containment is unresolved; keep shared lock")
        self.verify_history()
        lock = SharedExecutionLock.acquire(self.rules["gpu_monitor"]["gpu_uuid"])
        try:
            safety.idle_gpu(self.rules["gpu_monitor"]["gpu_uuid"])
        except BaseException:
            lock.release(containment_verified=True)  # No worker has been started.
            raise
        self._execution_lock, self.execution_fds = lock, (lock.fd,)
        # Unexpected closeout exceptions retain the lock, never assume containment.
        result = super().execute(identity, diagnostic_delay_s=diagnostic_delay_s)
        if result["details"].get("cleanup_verified") is True:
            lock.release(containment_verified=True)
            self._execution_lock, self.execution_fds = None, ()
        return result

    def run(self, config, runtime_cap_s, *, jobs=1, diagnostic_delay_s=0):
        """Bounded automatic same-account continuation after normal completion.

        Never adopt an old producer, continue a failed job, refund time, or clear
        STOP. A rollover failure retains its checkpoint for Main's causal review.
        Each next job is independently reserved, sealed and fully charged.
        """
        if type(jobs) is not int or jobs < 1:
            raise ValueError("Require a positive bounded job count")
        results, request = [], dict(config)
        for index in range(jobs):
            job = self.execute(self.reserve(request, runtime_cap_s)["id"], diagnostic_delay_s=diagnostic_delay_s)
            results.append(job)
            if job["state"] != "succeeded" or index + 1 == jobs:
                break
            result_path = Path(job["output"]) / "result.json"
            if v2.base.sha(result_path) != job["details"]["files"].get("result.json"):
                self.record_hard_stop(job["id"], "Checkpoint continuation result seal changed")
                raise archive.HardViolation("Checkpoint continuation result seal changed")
            receipt = monitor.read_json(result_path)
            checkpoint = receipt.get("final_checkpoint")
            if (checkpoint is None or receipt.get("status") == "SCIENTIFIC_FAILURE"
                    or type(receipt.get("completed_updates")) is not int or receipt["completed_updates"] <= 0
                    or not receipt.get("RL_transitions", 0) > 0):
                break
            if (job["config"].get("operation") != "train" or job["config"].get("mode") != "gpu_train"
                    or not isinstance(checkpoint, str) or re.fullmatch(r"checkpoint-[0-9]{10}", checkpoint) is None):
                raise v2.base.JobFailure("Only normal training checkpoints support automatic continuation")
            for name in (checkpoint + "/manifest.json", checkpoint + "/state.npz"):
                if v2.base.sha(Path(job["output"]) / name) != job["details"]["files"].get(name):
                    self.record_hard_stop(job["id"], "Checkpoint continuation source seal changed")
                    raise archive.HardViolation("Checkpoint continuation source seal changed")
            request = job["config"] | dict(checkpoint_job=job["id"], checkpoint=checkpoint)
        return results


WorkerBudget = v2.WorkerBudget


def dispatch(args):
    return v2.dispatch(args, supervisor_type=Supervisor, budget_type=WorkerBudget)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    for name in ("sample", "control", "progress"):
        parser.add_argument("--" + name + "-fd", type=int)
    parser.add_argument("--run", type=json.loads)
    parser.add_argument("--runtime-cap-s", type=float, default=3600)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--diagnostic-delay-s", type=float, default=0)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        return dispatch(args)
    supervisor = Supervisor()
    if args.status:
        print(json.dumps({k: v for k, v in supervisor.status().items() if k != "jobs"}))
        return 0
    jobs = supervisor.run(args.run, args.runtime_cap_s, jobs=args.jobs, diagnostic_delay_s=args.diagnostic_delay_s)
    return int(jobs[-1]["state"] != "succeeded")


if __name__ == "__main__":
    raise SystemExit(main())
