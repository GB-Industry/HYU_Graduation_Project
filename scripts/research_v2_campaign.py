#!/usr/bin/env python3
"""Research V2: RAM-only safety signals, independent optional disk diagnostics."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import research_campaign as base
from scripts import research_safety as safety

archive, monitor = base.archive, base.monitor
AUTH_ID = "macro2-research-mode-v2"
AUTH = ROOT / "configs/macro2_research_mode_authorization_v2.json"
RUNS = ROOT / "outputs/macro2-research-mode-v2"
SCRIPT = Path(__file__).resolve()
POLICY = base.POLICY | dict(schema="research_local_v2", safety_transport="memfd_flock_v1",
    mandatory_sample_period_s=.5, independent_diagnostics=True)


def valid_start(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


class Supervisor(base.Supervisor):
    authorization_id = AUTH_ID
    canonical_authorization, canonical_directory, worker_script = AUTH, RUNS, SCRIPT
    policy = POLICY
    execution_fds = ()  # Subclasses may keep a pre-acquired execution lock in W/G.
    gpu_device = "0"

    def halt_reason(self):
        later = sorted((self.directory / "hard-events").glob("*.json"))
        if later:
            return monitor.read_json(later[0])["reason"]
        path = self.directory / "STOP.json"
        if not path.exists():
            return None
        stop = monitor.read_json(path)
        review_path = self.directory / "worker-observation-review.json"
        if not review_path.exists():
            return stop["reason"]
        stamp = (base.sha(path), base.sha(review_path))
        if self._review_cache == stamp:
            return None
        review = monitor.read_json(review_path)
        job = self.get(stop["job"])
        output = Path(job["output"])
        summary = monitor.read_json(output / "safety-summary.json")
        observations = summary["observations"]
        valid = (stop["reason"] == "HardViolation: Mandatory V2 observation unavailable beyond 12 seconds"
            and review.get("classification") == "recoverable_cooperative_reader_false_positive"
            and review.get("incident_sha256") == stamp[0] and review.get("authorization_sha256") == self._authorization_sha256
            and review.get("job") == job["id"] and review.get("unchanged_charged_runtime_s") == job["charged_runtime_s"]
            and base.sha(output / "supervisor.json") == review.get("terminal_receipt_sha256")
            and summary["maximum_sample_age_ns"] < safety.LEASE_NS
            and summary["maximum_watchdog_gap_ns"] < safety.LEASE_NS and summary["cleanup"]["verified"] is True
            and bool(observations) and observations[0]["good_sequence"] == 1
            and observations[-1]["good_sequence"] == summary["samples_seen"]
            and all(r["good_sequence"] == i+1 and 0 <= r["age_ns"] < safety.LEASE_NS
                and r["sample_begin_ns"] <= r["sample_end_ns"] <= r["publish_ns"] <= r["observer_ns"]
                for i, r in enumerate(observations))
            and all(b["sample_begin_ns"]-a["sample_begin_ns"] < safety.LEASE_NS for a, b in zip(observations, observations[1:]))
            and not summary["last_sample"].get("unsafe_resources")
            and not (summary["last_sample"].get("event") or {}).get("hard"))
        for name, digest in job["details"]["files"].items():
            valid &= base.sha(output / name) == digest
        census = monitor.snapshot(job)
        valid &= census["ownership_complete"] and not any(r["role"] in ("member", "aux") for r in census["processes"])
        if not valid:
            return stop["reason"]
        self._review_cache = stamp
        return None

    def record_hard_stop(self, identity, error):
        budget = getattr(self, "_active_budget", None)
        if budget is not None:
            try:
                budget.progress.write(dict(hard_violation=str(error), at_ns=safety.clock_ns()))
            except (safety.BusyError, OSError):
                pass  # Preserve the fence's original hard exception/classification.
            return
        path = self.directory / "STOP.json"
        if path.exists() and self.halt_reason() is None:
            folder = self.directory / "hard-events"
            folder.mkdir(exist_ok=True)
            path = folder / (uuid.uuid4().hex + ".json")
        if not path.exists():
            archive.write_json(path, dict(schema="research_v2_hard_stop", job=identity,
                reason=str(error), at_utc=time.time()), readonly=True)

    def review_cleanup_failure(self, identity):
        raise RuntimeError("V2 hard stops have no review/clear operation")

    def review_cooperative_reader_incident(self, identity):
        """Adjudicate only a current W-cache false positive with continuous P/G proof."""
        stop = self.directory / "STOP.json"
        original = monitor.read_json(stop)
        if original["job"] != identity or list((self.directory / "hard-events").glob("*.json")):
            raise ValueError("Not the current cooperative-reader incident")
        job = self.get(identity)
        review = dict(schema="research_worker_reader_review_v2", job=identity,
            classification="recoverable_cooperative_reader_false_positive", incident_sha256=base.sha(stop),
            authorization_sha256=self._authorization_sha256, terminal_receipt_sha256=base.sha(Path(job["output"])/"supervisor.json"),
            unchanged_charged_runtime_s=job["charged_runtime_s"], at_utc=time.time(),
            evidence="Independent P/G samples remained complete and fresh. The cooperative worker retained an old local cache "
                "across JAX and rejected a transient read. Its exact rejected frame was not recorded. Original STOP, failed job, "
                "charge and all historical stops remain unchanged. A real mandatory timeout or unsafe sample cannot use this path.")
        archive.write_json(self.directory/"worker-observation-review.json", review, readonly=True)
        if self.halt_reason() is not None:
            raise ValueError("Continuous independent mandatory supervision was not proved")
        return review

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("Require a Research V2 config object")
        imported = config.get("operation") == "import_checkpoint"
        stance_initialize = config.get("operation") == "initialize_stance"
        value_initialize = config.get("operation") == "initialize_value"
        target_initialize = config.get("operation") == "initialize_target"
        reach_initialize = config.get("operation") == "initialize_reach"
        initialize = config.get("operation") in ("initialize_brake", "initialize_stance", "initialize_value", "initialize_target", "initialize_reach")
        adopt = config.get("operation") == "adopt_contact"
        diagnostic = config.get("phase") == "contact_diagnostic"
        physical = config.get("phase") == "contact_physical"
        impratio = config.get("contact_impratio")
        if ("contact_impratio" in config and (not (diagnostic or physical) or type(impratio) is not int
                    or impratio not in ((100,) if physical else (10, 100)))
                or diagnostic and config.get("operation") not in ("author", "native", "validate")):
            raise ValueError("Contact diagnostics allow only author/native/validate and explicit impratio 10/100")
        brake = config.get("controller") in ("task_space_brake", "task_space_stance", "task_space_target", "task_space_reach")
        reach = config.get("controller") == "task_space_reach"
        target_export = (config.get("operation") == "export" and config.get("controller") in ("task_space_target", "task_space_reach")
            and config.get("native_control") == "closed_loop")
        if config.get("controller") in ("task_space_target", "task_space_reach") and not physical:
            raise ValueError("Target support requires explicit contact_physical mode")
        if brake and config.get("operation") == "runtime_probe":
            raise ValueError("Runtime readiness is legacy nine-action task_space only, not task_space_brake")
        key = config.get("import_key")
        from scripts.contact_task_worker import _policy_sampling
        _policy_sampling(config)
        inherited = {k: v for k, v in config.items() if k not in
            ("import_key", "contact_impratio", "policy_sampling", "policy_sampling_seed")}
        if reach:
            from scripts.contact_task_worker import _task_horizon
            _task_horizon(config)
            inherited["horizon_s"] = 12.  # Legacy normalizer; restored only for scoped Reach20 below.
        if diagnostic or physical:
            inherited["phase"] = "anchor"
        if brake:
            inherited["controller"] = "task_space"
        if initialize:
            expected_controller = ("task_space_reach" if reach_initialize else "task_space_target" if target_initialize else
                "task_space_stance" if stance_initialize or value_initialize else "task_space_brake")
            source_name = ("checkpoint-0000000032" if reach_initialize else "checkpoint-0000000094" if value_initialize else
                "checkpoint-0000000000" if stance_initialize or target_initialize else "checkpoint-0000000169")
            if (config.get("controller") != expected_controller or config.get("mode", "pose_opt") != "pose_opt"
                    or type(config.get("updates")) is not int or config["updates"] != 0
                    or type(config.get("decisions")) is not int or config["decisions"] != 0
                    or config.get("task_list") is not None
                    or not config.get("checkpoint_job") or config.get("checkpoint") != source_name
                    or stance_initialize and (not physical or config["checkpoint_job"] != "02ec1ffff78a47c0879f2538cba31028")
                    or value_initialize and (not physical or config["checkpoint_job"] != "46d1ad0546ac49b9a9062895adbb2bef")
                    or target_initialize and (not physical or config["checkpoint_job"] != "78a5e929bbb14547a94c2b11cf45541f")
                    or reach_initialize and (not physical or config["checkpoint_job"] != "9b0307fc56c54b3aafb95a1c0d154d72")):
                raise ValueError("Initialization requires the explicit source checkpoint/controller and zero work")
        if adopt and (not physical or config.get("mode", "pose_opt") != "pose_opt"
                or type(config.get("updates")) is not int or config["updates"] != 0
                or type(config.get("decisions")) is not int or config["decisions"] != 0):
            raise ValueError("Contact adoption requires explicit contact_physical POSE_OPT and zero work")
        if imported or initialize or adopt:
            inherited.update(operation="author", mode="pose_opt", task_list=None)
        c = super().validate_config(inherited)
        if diagnostic:
            from scripts.contact_task_worker import _pure
            contact = _pure().contact
            if (not c.get("bank_job") or c["updates"] != 0 or c["perturb"]
                    or any(c.get(k) is not None for k in ("checkpoint_job", "checkpoint", "prior_job", "prior_checkpoint", "trace_job"))
                    or c["native_control"] not in ("zero", "positive")):
                raise ValueError("Contact diagnostics cannot train, resume, infer or export an actor")
            if c["operation"] == "author" and (impratio is None or c["bank_job"] != contact.PARENT_JOB
                    or c["decisions"] != 0 or c["nworld"] != 1 or c["candidate"] != 0 or c["task_list"] is not None):
                raise ValueError("Contact author requires the pinned original author, explicit impratio and zero work")
            c["phase"] = contact.PHASE
            if "contact_impratio" in config:
                c["contact_impratio"] = impratio
        if brake:
            c["controller"] = config["controller"]
        if reach:
            c["horizon_s"] = 20.
        if physical:
            from scripts.contact_task_worker import _pure
            contact = _pure().contact
            if config.get("operation") not in ("adopt_contact", "initialize_stance", "initialize_value", "initialize_target", "initialize_reach", "native", "validate", "train", "evaluate", "edge_author", "edge_native", "edge_gpu", "video") and not target_export:
                raise ValueError("Contact physical requires explicit adoption, initialization or standard qualification/train/evaluate")
            c["phase"] = contact.PHYSICAL_PHASE
            if "contact_impratio" in config:
                c["contact_impratio"] = impratio
            if adopt:
                if ((c["bank_job"] != contact.DIAGNOSTIC_AUTHOR and c["layout_id"] not in ("hand_lateral", "validation_support")) or c["trace_job"] != contact.DIAGNOSTIC_GPU
                        or impratio != 100 or c["nworld"] != 1 or c["candidate"] != 0
                        or c["controller"] != "task_space_stance" or config.get("task_list") is not None
                        or c["perturb"] or any(c.get(k) is not None for k in
                            ("checkpoint_job", "checkpoint", "prior_job", "prior_checkpoint"))):
                    raise ValueError("Require pinned diagnostic author/GPU, stance controller, impratio100 and no actor")
                c["operation"] = "adopt_contact"
        if imported:
            if brake or key not in ("prepare169", "prior41") or c["updates"] or c["decisions"] or c["nworld"] != 1:
                raise ValueError("Require approved zero-work checkpoint import")
            c.update(operation="import_checkpoint", import_key=key)
        elif key is not None:
            raise ValueError("import_key is confined to the data importer")
        if initialize:
            if c["nworld"] != 1 or c["phase"] == "research_nominal" or any(c.get(k) is not None
                    for k in ("bank_job", "trace_job", "prior_job", "prior_checkpoint")) or c["perturb"]:
                raise ValueError("Brake initialization is numeric-only, not bank/trajectory/prior promotion")
            c["operation"] = config["operation"]
        for field in ("policy_sampling", "policy_sampling_seed"):
            if field in config:
                c[field] = config[field]
        _policy_sampling(c)
        if target_export:
            from scripts.contact_task_target_policy import _request
            _request(c)
            if c["nworld"] != 1:
                raise ValueError("Target portable export is one CPU worker")
        return c

    def execute(self, identity, *, diagnostic_delay_s=0):
        job = self.get(identity)
        if job["state"] != "reserved":
            raise ValueError("A V2 job cannot launch twice")
        output = Path(job["output"])
        sample_writer, control, progress_writer, diag_writer = [safety.Channel.create() for _ in range(4)]
        sample_ro, control_ro, progress_ro, diag_ro = [c.readonly_fd() for c in
            (sample_writer, control, progress_writer, diag_writer)]
        reader, progress, diagnostic = [safety.Channel(fd) for fd in (sample_ro, progress_ro, diag_ro)]
        worker = guardian = logger = None
        hard, reason, clean, returncode = False, None, False, None
        latest, sequence, last_good, history, owned = {}, 0, 0, [], {}
        final_sample = {}
        active_exit_ns = 0
        max_age_ns, loop_gap_ns, previous_tick, diag_warned = 0, 0, 0, False
        command = None
        launch_clock = monitor.clock()
        original_affinity = set(os.sched_getaffinity(0))

        def tick(state=None):
            nonlocal command
            if state:
                command["state"] = state
            command["owner_tick_ns"] = safety.clock_ns()
            control.write(command)

        def observe(observation, now):
            nonlocal latest, sequence, last_good, max_age_ns
            for r in observation.get("owned", []):
                if r["role"] in ("member", "aux"):
                    owned[(r["pid"], r["process_start"])] = r
            if observation.get("unsafe_resources") or (observation.get("event") or {}).get("hard"):
                raise archive.HardViolation(str(observation.get("event") or "Unsafe mandatory resource sample"))
            if safety.validate_sample(observation, job, now_ns=now, after_sequence=sequence):
                latest, sequence = observation, observation["good_sequence"]
                last_good = observation["sample_begin_ns"]
                command.update(verified_sample_sequence=sequence, verified_sample_begin_ns=last_good)
                history.append({k: observation.get(k) for k in
                    ("good_sequence", "sample_begin_ns", "sample_end_ns", "publish_ns", "phase", "peaks")}
                    | dict(observer_ns=now, age_ns=now-last_good))
                if len(history) > 8192:
                    history.pop(0)
            if last_good:
                max_age_ns = max(max_age_ns, now-last_good)
                if now-last_good >= safety.LEASE_NS:
                    raise archive.HardViolation("Mandatory RAM sample expired beyond 12 seconds")

        try:
            self.integrity(job)
            job.update(nonce=uuid.uuid4().hex, authorization_id=self.authorization_id,
                owner_pid=os.getpid(), owner_start=monitor.process_start(os.getpid()),
                temp_dir=tempfile.mkdtemp(prefix="m2-", dir="/tmp/opencode"))
            env = dict(os.environ, **{monitor.TOKEN: identity}, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
            python = base.NATIVE if job["config"]["mode"] in ("native_qual", "video_export") else base.RUNTIME
            log = (output / "worker.log").open("x")
            worker = subprocess.Popen([str(python), "-B", str(self.worker_script), "--worker", str(output / "request.json"),
                "--sample-fd", str(sample_ro), "--control-fd", str(control_ro), "--progress-fd", str(progress_writer.fd)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                pass_fds=(sample_ro, control_ro, progress_writer.fd, *self.execution_fds))
            job.update(state="running", pid=worker.pid, process_start=monitor.process_start(worker.pid))
            if not valid_start(job["process_start"]):
                raise base.JobFailure("Gated worker start identity unavailable")
            job["started_clock"] = job["process_start"]
            # Stop before the reservation ends, retaining the original cleanup reserve.
            job["deadline_ns"] = int((job["started_clock"] + job["runtime_cap_s"] - 15) * 1e9)
            command = {k: job[k] for k in safety.IDENTITY}
            command.update(schema="research_control_v2", state="GATED", owner_tick_ns=safety.clock_ns(),
                deadline_ns=job["deadline_ns"], diag_pid=0, diag_start=0, temp_dir=job["temp_dir"],
                diagnostic_delay_s=diagnostic_delay_s)
            control.write(command)
            control_job = {k: job[k] for k in (*safety.IDENTITY, "deadline_ns", "output", "runtime_cap_s", "started_clock", "config", "temp_dir")}
            args = [str(base.RUNTIME), "-B", "-m", "scripts.research_safety"]
            shared = ["--job-json", json.dumps(control_job), "--rules-json", json.dumps(
                {k: self.rules[k] for k in (*self.policy, "authorization_id", "gpu_monitor")})]
            guard_env = dict(env)
            guard_env.pop(monitor.TOKEN, None)
            guardian = subprocess.Popen([*args, "sampler", "--sample-fd", str(sample_writer.fd),
                "--control-fd", str(control_ro), *shared], cwd=ROOT, env=guard_env, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True, pass_fds=(sample_writer.fd, control_ro, *self.execution_fds))
            job.update(guardian_pid=guardian.pid, guardian_start=monitor.process_start(guardian.pid))
            command.update(guardian_pid=job["guardian_pid"], guardian_start=job["guardian_start"])
            logger = subprocess.Popen([*args, "diagnostics", "--sample-fd", str(sample_ro), "--control-fd", str(control_ro),
                "--progress-fd", str(progress_ro), "--event-fd", str(diag_writer.fd), *shared], cwd=ROOT,
                env=guard_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                pass_fds=(sample_ro, control_ro, progress_ro, diag_writer.fd))
            job.update(diag_pid=logger.pid, diag_start=monitor.process_start(logger.pid))
            command.update(diag_pid=job["diag_pid"], diag_start=job["diag_start"])
            tick()
            self._put(job)  # W is still gated; no regular I/O below while it runs.
            if len(original_affinity) > 5:
                os.sched_setaffinity(0, {sorted(original_affinity)[-2]})
            sample_writer.close()
            progress_writer.close()
            diag_writer.close()
            start_wait = safety.clock_ns()
            while worker.poll() is None:
                now = safety.clock_ns()
                if previous_tick:
                    loop_gap_ns = max(loop_gap_ns, now-previous_tick)
                previous_tick = now
                try:
                    tick()
                    observation = reader.read()
                except (safety.BusyError, ValueError):
                    observation = {}
                now = safety.clock_ns()
                observe(observation, now)
                if last_good and command["state"] == "GATED":
                    tick("RUN")
                if not last_good and now-start_wait >= int(self.rules["startup_s"] * 1e9):
                    raise base.JobFailure("No complete mandatory sample before gated startup deadline")
                if guardian.poll() is not None:
                    if (observation.get("event") or {}).get("hard"):
                        raise archive.HardViolation(str(observation["event"]))
                    if worker.poll() is not None:
                        returncode = worker.returncode
                        break  # G may observe/reap normal W termination first.
                    raise base.JobFailure("Sampler exited; terminate affected job before recovery")
                try:
                    p = progress.read()
                    if p.get("hard_violation"):
                        raise archive.HardViolation(p["hard_violation"])
                except (safety.BusyError, ValueError):
                    pass
                try:
                    d = diagnostic.read()
                    if d.get("diag_pid") == job["diag_pid"]:
                        for event in d.get("events", []):
                            if event.get("hard"):
                                raise archive.HardViolation(str(event))
                            raise base.JobFailure(str(event))
                        if now-d.get("diag_tick_ns", 0) > safety.LEASE_NS:
                            diag_warned = True  # Optional publication cannot renew or block safety.
                except (safety.BusyError, ValueError):
                    pass
                if now >= job["deadline_ns"]:
                    raise base.JobFailure("Normal checkpoint rollover/deadline")
                time.sleep(.05)
            returncode = worker.returncode
            if returncode:
                reason = "Recoverable worker exit " + str(returncode)
        except archive.HardViolation as exc:
            hard, reason = True, str(exc)
        except Exception as exc:
            reason = type(exc).__name__ + ": " + str(exc)
        finally:
            if command is not None:
                # Adjudicate at active exit, never after cleanup or optional D waits.
                try:
                    observation = reader.read()
                except (safety.BusyError, ValueError):
                    observation = {}
                active_exit_ns = safety.clock_ns()
                try:
                    observe(observation, active_exit_ns)
                except archive.HardViolation as exc:
                    if not hard:
                        hard, reason = True, str(exc)
                command["active_exit_ns"] = active_exit_ns
                try:
                    tick("STOP")
                except (safety.BusyError, OSError):
                    pass
            if worker is not None:
                if not valid_start(job.get("process_start")):
                    # An unreaped Popen child cannot have its PID reused. It was
                    # never admitted to RUN, so terminate that startup directly.
                    if worker.poll() is None:
                        worker.terminate()
                    try:
                        worker.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait(timeout=1)
                    clean, cleanup = True, dict(verified=True, never_admitted=True)
                else:
                    clean, cleanup = safety.stop_owned(job, list(owned.values()), self.rules["cleanup_timeout_s"])
                try:
                    worker.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    clean = False
                if returncode is None:
                    returncode = worker.returncode
                forced_guardian = False
                for child in (logger, guardian):
                    if child is not None:
                        try:
                            child.wait(timeout=2 if child is logger else self.rules["cleanup_timeout_s"])
                        except subprocess.TimeoutExpired:
                            forced_guardian |= child is guardian
                            child.kill()
                            child.wait(timeout=1)
                # Mandatory events remain meaningful even if they arrive during shutdown.
                try:
                    final_sample = reader.read()
                    if final_sample.get("unsafe_resources") or (final_sample.get("event") or {}).get("hard"):
                        hard, reason = True, str(final_sample.get("event") or "Unsafe mandatory sample")
                    if forced_guardian and returncode == 0 and final_sample.get("phase") != "stopped":
                        hard, reason = True, "Mandatory sampler terminated without terminal acknowledgement"
                except (safety.BusyError, ValueError):
                    if forced_guardian and returncode == 0:
                        hard, reason = True, "Mandatory sampler terminal acknowledgement unavailable"
                for channel in (progress, diagnostic):
                    try:
                        late = channel.read()
                        if late.get("hard_violation"):
                            hard, reason = True, late["hard_violation"]
                        for event in late.get("events", []):
                            if event.get("hard"):
                                hard, reason = True, str(event)
                    except (safety.BusyError, ValueError):
                        pass
                if valid_start(job.get("process_start")):
                    clean, cleanup = safety.stop_owned(job, list(owned.values()), 1)
            else:
                clean, cleanup = True, dict(verified=True, never_launched=True)
            for c in (sample_writer, control, progress_writer, diag_writer, reader, progress, diagnostic):
                c.close()
            for fd in (sample_ro, control_ro, progress_ro, diag_ro):
                os.close(fd)
            if "log" in locals():
                log.close()
            os.sched_setaffinity(0, original_affinity)
        # Compute is stopped. Durable storage, JSON, hashing and SQL are now safe.
        if (reason == "JobFailure: Sampler exited; terminate affected job before recovery" and returncode == 0
                and guardian is not None and guardian.returncode == 0 and final_sample.get("phase") == "stopped"
                and final_sample.get("cleanup_complete") is True and not final_sample.get("event") and not hard):
            reason = None  # Independently acknowledged normal-exit interleaving.
        try:
            self.integrity(job)
        except archive.HardViolation as exc:
            hard, reason = True, str(exc)
        except base.JobFailure as exc:
            reason = str(exc)
        if not clean:
            hard, reason = True, (reason or "Job failed") + "; containment unresolved"
        if hard:
            self.record_hard_stop(identity, reason)
        elapsed = max(0., monitor.clock()-(job.get("started_clock") or launch_clock))
        try:
            report = monitor.read_json(output/"result.json") if (output/"result.json").exists() else None
            failure = monitor.read_json(output/"failure.json") if (output/"failure.json").exists() else None
        except (OSError, ValueError) as exc:
            report, failure = None, None
            reason = "Recoverable output serialization/publication failure: " + str(exc)
        if failure and failure.get("category") == "hard_stop":
            hard, reason = True, failure["error"]
            self.record_hard_stop(identity, reason)
        succeeded = not hard and reason is None and returncode == 0 and report is not None and report.get("complete") is True
        actual = report.get("actual_resources") if report else failure.get("actual_resources") if failure else None
        if actual is not None and (set(actual) != set(base.ZERO) or any(type(v) is not int or not 0 <= v <= job["quota"][k] for k, v in actual.items())):
            hard, succeeded, reason = True, False, "Confirmed counter corruption"
            self.record_hard_stop(identity, reason)
        archive.write_json(output/"safety-summary.json", dict(schema="research_safety_validation_v2", samples_seen=sequence,
            maximum_sample_age_ns=max_age_ns, maximum_watchdog_gap_ns=loop_gap_ns, optional_diagnostics_stale=diag_warned,
            diagnostic_delay_s=diagnostic_delay_s, last_sample=latest, observations=history, cleanup=cleanup,
            active_exit_ns=active_exit_ns,
            sampler_returncode=guardian.returncode if guardian else None, terminal_sample=final_sample,
            worker_returncode=returncode, diagnostic_returncode=logger.returncode if logger else None,
            mandatory_transport="size_sealed_memfd_kernel_flock", no_disk_in_active_watchdog=True), readonly=True)
        files = {}
        for p in output.rglob("*"):
            if p.is_file() and not any(k in p.relative_to(output).parts for k in ("warp-cache", "jax-cache", "compiler-tmp")):
                archive.checked(p)
                files[str(p.relative_to(output))] = base.sha(p)
        job.update(state="succeeded" if succeeded else "failed", actual_resources=actual,
            charged_runtime_s=elapsed if clean else max(elapsed, job["runtime_cap_s"]), ended_at_utc=time.time(),
            details=dict(files=files, actual_resources=actual, hard_limit=hard, returncode=returncode,
                cleanup_verified=clean, reason=reason, failure_category="hard_stop" if hard else None if succeeded else "recoverable_job_failure"))
        self._put(job)
        archive.write_json(output/"supervisor.json", job, readonly=True)
        print(json.dumps(dict(job=identity, state=job["state"], hard_limit=hard,
            status=report.get("status") if report else None, checkpoint=report.get("final_checkpoint") if report else None)), flush=True)
        return job


class WorkerBudget(base.WorkerBudget):
    def __init__(self, job, supervisor, sample_fd, control_fd, progress_fd):
        self.job, self.supervisor, self.actual = job, supervisor, base.ZERO.copy()
        self.native_guard_installed = False
        self.samples, self.control = safety.Channel(sample_fd), safety.Channel(control_fd)
        self.progress = safety.Channel(progress_fd, writable=True)
        for fd in (sample_fd, control_fd, progress_fd):
            os.set_inheritable(fd, False)
        self.sequence, self.last_good, self._last_progress = 0, 0, 0
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)
        deadline = safety.clock_ns() + int(supervisor.rules["startup_s"]*1e9)
        while True:
            try:
                live, observation = self.control.read(), self.samples.read()
                if (live["id"] != job["id"] or live["authorization_id"] != supervisor.authorization_id or live["pid"] != os.getpid()
                        or live["process_start"] != monitor.process_start(os.getpid()) or live["boot_id"] != job["boot_id"]
                        or live["owner_pid"] != os.getppid() or not monitor.alive(live["owner_pid"], live["owner_start"])):
                    raise base.JobFailure("V2 worker ownership proof mismatch")
                if live["state"] == "RUN" and safety.validate_sample(observation, live):
                    self.live, self.sequence, self.last_good = live, observation["good_sequence"], observation["sample_begin_ns"]
                    self.live.update(guardian_pid=observation["guardian_pid"], guardian_start=observation["guardian_start"])
                    self._started_clock = live["deadline_ns"]/1e9-job["runtime_cap_s"]+15
                    break
            except (safety.BusyError, ValueError, KeyError):
                pass
            if safety.clock_ns() >= deadline:
                raise base.JobFailure("Gated V2 worker startup deadline")
            time.sleep(.02)
        supervisor.integrity(job)
        self.check()

    def check(self):
        try:
            control = self.control.read()
        except (safety.BusyError, ValueError):
            control = None
        try:
            observation = self.samples.read()
        except (safety.BusyError, ValueError):
            observation = {}
        now = safety.clock_ns()  # Publication may occur during either read.
        if observation.get("unsafe_resources") or (observation.get("event") or {}).get("hard"):
            raise archive.HardViolation("Unsafe mandatory V2 observation")
        if safety.validate_sample(observation, self.live, now_ns=now, after_sequence=self.sequence):
            self.sequence, self.last_good = observation["good_sequence"], observation["sample_begin_ns"]
        if control is not None:
            if any(control[k] != self.live[k] for k in safety.IDENTITY):
                raise archive.HardViolation("V2 RAM control identity changed")
            if control["state"] == "STOP":
                raise base.JobFailure("V2 control requested affected-job shutdown")
            forwarded = control.get("verified_sample_begin_ns", 0)
            if (type(forwarded) is int and self.last_good <= forwarded <= now
                    and now-forwarded < safety.LEASE_NS and 0 <= now-control["owner_tick_ns"] < safety.LEASE_NS
                    and type(control.get("verified_sample_sequence")) is int
                    and control["verified_sample_sequence"] >= self.sequence):
                # This is P's accepted mandatory observation, not a liveness tick.
                # It remains valid while G publishes a new in-progress census.
                self.last_good = forwarded
            if not monitor.alive(control["owner_pid"], control["owner_start"]):
                raise base.JobFailure("V2 launcher lost")
        now = safety.clock_ns()
        if now-self.last_good >= safety.LEASE_NS:
            # P/G independently enforce the absolute ceiling. A cooperative
            # reader failure safely ends this job, not a fabricated global loss.
            raise base.JobFailure("Cooperative V2 observation refresh unavailable; independent watchdog decides safety")
        if now >= self.live["deadline_ns"]:
            raise base.JobFailure("Checkpoint rollover deadline")

    def charge(self, counter, amount=1):
        self.check()
        if counter not in self.actual or type(amount) is not int or amount < 0 or self.actual[counter]+amount > self.job["quota"][counter]:
            raise base.JobFailure("Prevented invalid/quota-exceeding charge")
        self.actual[counter] += amount
        if safety.clock_ns()-self._last_progress > 1_000_000_000:
            try:
                self.progress.write({k: self.live[k] for k in safety.IDENTITY} |
                    dict(actual_resources=self.actual, at_ns=safety.clock_ns()))
                self._last_progress = safety.clock_ns()
            except safety.BusyError:
                pass


def dispatch(args, *, supervisor_type=Supervisor, budget_type=WorkerBudget):
    supervisor = supervisor_type()
    job = monitor.read_json(args.worker)
    output, budget = Path(job["output"]), None
    try:
        budget = budget_type(job, supervisor, args.sample_fd, args.control_fd, args.progress_fd)
        supervisor._active_budget = budget
        gpu = job["config"]["mode"] in ("gpu_validate", "gpu_train", "gpu_eval")
        os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES=supervisor.gpu_device if gpu else "",
            JAX_PLATFORMS="cuda" if gpu else "cpu", WARP_CACHE_PATH=str(output/"warp-cache"),
            JAX_COMPILATION_CACHE_DIR=str(output/"jax-cache"), TMPDIR=budget.live["temp_dir"],
            JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="xla_gpu_per_fusion_autotune_cache_dir")
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(allowed[:4]))
        from scripts import contact_task_worker as w
        with archive.integration_fence(budget):
            c = job["config"]
            if c["operation"] == "import_checkpoint":
                from scripts.research_import import import_checkpoint
                report = import_checkpoint(c, budget, output, supervisor)
            elif c["operation"] in ("initialize_brake", "initialize_stance", "initialize_value", "initialize_target"):
                from scripts import research_import
                report = getattr(research_import, c["operation"])(c, budget, output, supervisor)
            elif c["operation"] == "initialize_reach":
                from scripts.research_reach import initialize
                report = initialize(c, budget, output, supervisor)
            elif c["operation"] == "runtime_probe":
                report = base.runtime_probe(c, budget, output, supervisor)
            elif c["operation"] == "author" and c.get("phase") == "research_nominal":
                report = base.derive_nominal(c, budget, output, supervisor)
            else:
                report = w.run(c, budget, output, supervisor)
        supervisor.integrity(job)
        budget.check()
        archive.write_json(output/"result.json", report | dict(schema="stage1_result_v1", actual_resources=budget.actual), readonly=True)
        return int(not report["complete"])
    except BaseException as exc:
        archive.write_json(output/"failure.json", dict(error=type(exc).__name__+": "+str(exc),
            category="hard_stop" if isinstance(exc, archive.HardViolation) else "recoverable_job_failure",
            actual_resources=budget.actual if budget else None), readonly=True)
        traceback.print_exc()
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--sample-fd", type=int)
    parser.add_argument("--control-fd", type=int)
    parser.add_argument("--progress-fd", type=int)
    parser.add_argument("--run", type=json.loads)
    parser.add_argument("--runtime-cap-s", type=float, default=3600)
    parser.add_argument("--diagnostic-delay-s", type=float, default=0)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        return dispatch(args)
    supervisor = Supervisor()
    if args.status:
        print(json.dumps({k: v for k, v in supervisor.status().items() if k != "jobs"}))
        return 0
    job = supervisor.execute(supervisor.reserve(args.run, args.runtime_cap_s)["id"], diagnostic_delay_s=args.diagnostic_delay_s)
    return int(job["state"] != "succeeded")


if __name__ == "__main__":
    raise SystemExit(main())
